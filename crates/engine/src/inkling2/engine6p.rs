//! Phase 6's batched prefill for [`Inkling2CudaEngine`]: a prompt runs up to
//! [`EngineOptions::prefill`] tokens a step through every visit of the
//! turbo plan, with the turbo step's weights, caches, states and cursor.
//!
//! - The layer inputs, the router, the KV appends and the post stage are
//!   the decode kernels' batched forms (one token a `ctaid.z`); each short
//!   convolution reads its state and then the batch's own earlier rows, and
//!   [`Inkling2P6pKernels::conv_advance`] moves the state past the batch
//!   afterwards, as the batch's decode steps would leave it.
//! - The projections, the output projection and the router are tiled GEMMs
//!   over the batch (each weight chunk read once for 64 tokens); the routed
//!   experts are grouped by expert (`moe_bucket_u32`) and run as grouped
//!   GEMMs over each expert's tokens.
//! - The attention appends the batch first, then attends causally over the
//!   cache (the sliding-window rings hold the window and one batch more).
//! - The last token's arena is copied into the decode arena and the turbo
//!   step's own tail (the final mix, the head and its argmax) gives the
//!   first generated token.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "offsets and row counts summed from shapes check_layer and validate bound first"
)]

use super::super::super::p6::{ConvResidual, GateOperands, InputStage, ProjRef, QkvPost};
use super::super::super::p6p::Inkling2P6pKernels;
use super::super::super::p7::{TapSource, TapStep};
use super::super::super::p10::{Inkling2P10Kernels, attn_parts_len};
use super::super::{
    AfterAttn, AttnIn, Bf16Matrix, Context, CursorAttention, DeviceSlice, EmbedDev, EngineKernels,
    EngineOptions, GatesDev, HEAD_DIM, Inkling2ArchConfig, Inkling2CudaEngine,
    Inkling2DeviceWeights, LayerForm, RESIDUAL_EPSILON, Refusal, StepOutput, Stream, bad, no_mark,
};
use super::{SLOT_GATE, SLOT_K, SLOT_KT, SLOT_Q, SLOT_R, SLOT_SINK, SLOT_V, SLOT_VT, TurboScratch};
use crate::ffi::cuda::{Event, GraphExec};
use crate::inkling2::p12::Inkling2P12Kernels;
use std::rc::Rc;

/// A prefill stage mark: called with each stage's name as its launches
/// begin.
type PrefillMark<'a> = dyn FnMut(&'static str) -> Result<(), Refusal> + 'a;

/// A profiled prefill's last step and its stages' device milliseconds.
type ProfiledStep = (StepOutput, Vec<(&'static str, f64)>);

#[path = "engine7.rs"]
pub(in super::super) mod engine7;

/// The batched prefill's buffers: `n` tokens of every intermediate.
#[derive(Debug)]
pub(in super::super) struct PrefillScratch {
    n: usize,
    arena_len: usize,
    proj_ts: usize,
    /// Token ids (a device embedding) or `0..n` (a host one).
    ids: DeviceSlice<u32>,
    /// A host embedding's rows for the batch.
    rows: Option<Bf16Matrix>,
    embed: DeviceSlice<f32>,
    arena: DeviceSlice<f32>,
    in3: DeviceSlice<f32>,
    /// The gated inputs' rows (input stages), the tensor-core attention's
    /// split partials (attention to its merge, with the Phase 10 module)
    /// and the experts' activations (gate-and-up to down rows): one buffer,
    /// never two live.
    xm_act: DeviceSlice<f32>,
    c: DeviceSlice<f32>,
    proj: DeviceSlice<f32>,
    q: DeviceSlice<f32>,
    k: DeviceSlice<f32>,
    v: DeviceSlice<f32>,
    /// The relative tables (post stage to attention) and, later in each
    /// visit, the experts' weighted down rows (down rows to route sum): one
    /// buffer, never both live.
    rel_partial: DeviceSlice<f32>,
    sink: DeviceSlice<f32>,
    attn: DeviceSlice<f32>,
    y: DeviceSlice<f32>,
    ffn_h: DeviceSlice<f32>,
    logits: DeviceSlice<f32>,
    idx: DeviceSlice<u32>,
    w: DeviceSlice<f32>,
    offs: DeviceSlice<u32>,
    list: DeviceSlice<u32>,
    ysum: DeviceSlice<f32>,
}

/// One image's rows for the language model: `count` rows of the hidden
/// width (the vision tower's projected output,
/// [`crate::inkling2::vision_cuda::VisionCuda::encode`]) taking positions
/// `start .. start + count` of a prompt in place of its tokens' embedded
/// rows. As llama.cpp's Inkling 2 graph feeds an image's embeddings, they
/// enter layer 0 as they are: the embedding norm is a token row's only.
#[derive(Debug)]
pub struct ImageRows {
    /// The first position the rows take.
    pub start: usize,
    /// The rows (token-major, `count * hidden` values).
    pub rows: DeviceSlice<f32>,
    /// How many.
    pub count: usize,
}

/// The images a prefill writes, with the kernel that copies their rows.
#[derive(Debug)]
pub(in super::super) struct PrefillImages {
    kernels: Rc<Inkling2P12Kernels>,
    images: Vec<ImageRows>,
}

/// Splits of a global visit's keys in the tensor-core prefill attention.
const TC_GLOBAL_SPLITS: usize = 8;
/// Splits of a sliding-window visit's keys (the window and the batch).
const TC_LOCAL_SPLITS: usize = 2;

impl PrefillScratch {
    /// The prefill's buffers for `opts.prefill` tokens (none when 0).
    pub(in super::super) fn for_engine(
        ctx: &Context,
        cfg: &Inkling2ArchConfig,
        weights: &Inkling2DeviceWeights,
        kernels: &EngineKernels,
        (opts, arena_len): (EngineOptions, usize),
        turbo: Option<&TurboScratch>,
    ) -> Result<Option<PrefillScratch>, Refusal> {
        let n = opts.prefill;
        if n == 0 {
            return Ok(None);
        }
        let Some(t) = turbo else {
            return Err(bad("the batched prefill runs the turbo plan only"));
        };
        if kernels.kp.is_none() {
            return Err(bad("the batched prefill needs the Phase 6 prefill kernels"));
        }
        let h = cfg.hidden;
        let (heads, kvh) = (cfg.num_q_heads, cfg.num_kv_heads);
        let (k, f, e) = (cfg.top_k, cfg.expert_ffn, cfg.num_experts);
        let range = cfg.rel_range(true).max(cfg.rel_range(false)).max(1);
        let proj_ts = t.proj.len().div_ceil(4) * 4;
        let z = |len: usize| DeviceSlice::<f32>::zeroed(ctx, len.max(1));
        let host = matches!(weights.embed, EmbedDev::Host(_));
        let parts = if kernels.k10.is_some() {
            attn_parts_len(n, heads, TC_GLOBAL_SPLITS.max(TC_LOCAL_SPLITS)).ok_or(Refusal::Size)?
        } else {
            0
        };
        let ids: Vec<u32> = (0..n)
            .map(|i| u32::try_from(i).map_err(|_| Refusal::Size))
            .collect::<Result<_, _>>()?;
        Ok(Some(PrefillScratch {
            n,
            arena_len,
            proj_ts,
            ids: if host {
                DeviceSlice::upload(ctx, &ids)?
            } else {
                DeviceSlice::zeroed(ctx, n)?
            },
            rows: if host {
                Some(Bf16Matrix::upload(ctx, n, h, &vec![0; n * h])?)
            } else {
                None
            },
            embed: z(n * h)?,
            arena: z(n * arena_len)?,
            in3: z(n * 3 * h)?,
            xm_act: z((n * 3 * 4 * h).max(n * k * f).max(parts))?,
            c: z(n * 3 * cfg.gate_rank)?,
            proj: z(n * proj_ts)?,
            q: z(n * heads * HEAD_DIM)?,
            k: z(n * kvh * HEAD_DIM)?,
            v: z(n * kvh * HEAD_DIM)?,
            rel_partial: z((n * heads * range).max(n * k * h))?,
            sink: z(n * heads)?,
            attn: z(n * heads * HEAD_DIM)?,
            y: z(n * h)?,
            ffn_h: z(n * h)?,
            logits: z(n * e)?,
            idx: DeviceSlice::zeroed(ctx, n * k)?,
            w: z(n * k)?,
            offs: DeviceSlice::zeroed(ctx, e + 1)?,
            list: DeviceSlice::zeroed(ctx, n * k)?,
            ysum: z(n * h)?,
        }))
    }
}

impl Inkling2CudaEngine {
    /// Tokens a batched prefill step takes (0: the prompt runs as decode
    /// steps).
    #[must_use]
    pub fn prefill_tokens(&self) -> usize {
        self.prefill.as_ref().map_or(0, |p| p.n)
    }

    /// Hand the next prefills `images` (positions of the prompt from 0,
    /// no two overlapping): a batched step over any of their positions
    /// runs eagerly and copies their rows into the arena after the
    /// embedding's norm, in place of those positions' token rows. They stay
    /// until [`Self::clear_images`].
    ///
    /// # Errors
    ///
    /// `Shape` without the batched prefill, for rows of another width or
    /// count, no rows, overlapping images or one past the global capacity.
    pub fn set_images(
        &mut self,
        kernels: Rc<Inkling2P12Kernels>,
        mut images: Vec<ImageRows>,
    ) -> Result<(), Refusal> {
        if self.prefill.is_none() {
            return Err(bad("images need the batched prefill"));
        }
        let h = self.cfg.hidden;
        images.sort_by_key(|i| i.start);
        let mut end = 0;
        for i in &images {
            if i.count == 0 || i.count.checked_mul(h) != Some(i.rows.len()) {
                return Err(bad(format!(
                    "an image of {} values for {} rows of {h}",
                    i.rows.len(),
                    i.count
                )));
            }
            if i.start < end {
                return Err(bad("overlapping images"));
            }
            end = i
                .start
                .checked_add(i.count)
                .ok_or_else(|| bad("an image past the positions"))?;
            if self
                .visits
                .iter()
                .any(|v| v.window == 0 && end > v.capacity)
            {
                return Err(bad(format!(
                    "an image to {end} past the global KV capacity"
                )));
            }
        }
        self.images = if images.is_empty() {
            None
        } else {
            Some(PrefillImages { kernels, images })
        };
        Ok(())
    }

    /// Drop the images [`Self::set_images`] handed over (their device rows
    /// freed once nothing queued reads them: the stream is synchronised
    /// first).
    ///
    /// # Errors
    ///
    /// As [`Stream::synchronize`] (the images are dropped either way).
    pub fn clear_images(&mut self, stream: &Stream) -> Result<(), Refusal> {
        let synced = if self.images.is_some() {
            stream.synchronize()
        } else {
            Ok(())
        };
        self.images = None;
        synced
    }

    /// Whether a step of `m` tokens at the engine's position covers an
    /// image's position.
    fn step_has_image(&self, m: usize) -> bool {
        self.images.as_ref().is_some_and(|im| {
            im.images
                .iter()
                .any(|i| i.start < self.pos + m && self.pos < i.start + i.count)
        })
    }

    /// Queue the copies of every image row in the step of `n` tokens at
    /// `pos` into the arena (after the embedding's norm).
    fn inject_images(&self, stream: &Stream, pos: usize, n: usize) -> Result<(), Refusal> {
        let (Some(im), Some(p)) = (&self.images, &self.prefill) else {
            return Ok(());
        };
        let h = self.cfg.hidden;
        for i in &im.images {
            let lo = i.start.max(pos);
            let hi = (i.start + i.count).min(pos + n);
            if lo < hi {
                im.kernels.rows_scatter(
                    stream,
                    (&i.rows, lo - i.start),
                    (&p.arena, lo - pos, p.arena_len),
                    (hi - lo, h),
                )?;
            }
        }
        Ok(())
    }

    /// Capture one whole batched prefill step of [`Self::prefill_tokens`]
    /// tokens into a graph (the cursor mode's: no position in any launch).
    /// Nothing runs.
    ///
    /// # Errors
    ///
    /// `Shape` without the batched prefill; as [`Stream::capture`].
    pub fn capture_prefill(&self, stream: &Stream) -> Result<GraphExec, Refusal> {
        let p = self
            .prefill
            .as_ref()
            .ok_or_else(|| bad("an engine without the batched prefill"))?;
        stream.capture(|st| self.record_prefill(st, p.n))
    }

    /// Prefill `tokens` (the prompt) at the next positions in batched steps
    /// of [`Self::prefill_tokens`] (a full step by one launch of `graph`
    /// from [`Self::capture_prefill`] when given, else eagerly), then read
    /// the last token's greedy choice and its logit (and the logit row when
    /// `logits` is set), as the prompt's decode steps would.
    ///
    /// # Errors
    ///
    /// `Shape` without the batched prefill, for no tokens, a token past the
    /// vocabulary or a prompt past the global capacity; as the launches.
    pub fn prefill(
        &mut self,
        stream: &Stream,
        graph: Option<&GraphExec>,
        tokens: &[u32],
        logits: bool,
    ) -> Result<StepOutput, Refusal> {
        let n = self.prefill_tokens();
        if n == 0 {
            return Err(bad("an engine without the batched prefill"));
        }
        if tokens.is_empty() {
            return Err(bad("an empty prompt"));
        }
        let end = self.pos + tokens.len();
        if self
            .visits
            .iter()
            .any(|v| v.window == 0 && end > v.capacity)
        {
            return Err(bad(format!(
                "a prompt to {end} past the global KV capacity"
            )));
        }
        for chunk in tokens.chunks(n) {
            self.prefill_step(stream, graph, chunk)?;
            self.pos += chunk.len();
        }
        // finish() counts the last token's position.
        self.pos -= 1;
        self.finish(stream, logits)
    }

    /// [`Self::prefill`], handing each batched step's taps to `on_step` once
    /// the step has run: `on_step(stream, taps, position, n)` sees the
    /// step's `n` tokens from `position` on, their arenas (the tap rows at
    /// `rows`, [`Self::tap_rows`]) and their final normed hidden rows (the
    /// final mix and norm of every token, one launch more a step), so a
    /// drafter can flush them before the next step reuses the buffers.
    ///
    /// # Errors
    ///
    /// As [`Self::prefill`] and `on_step`.
    pub fn prefill_with_taps(
        &mut self,
        stream: &Stream,
        graph: Option<&GraphExec>,
        tokens: &[u32],
        logits: bool,
        rows: [usize; 3],
        on_step: &mut TapStep<'_>,
    ) -> Result<StepOutput, Refusal> {
        let n = self.prefill_tokens();
        if n == 0 {
            return Err(bad("an engine without the batched prefill"));
        }
        if tokens.is_empty() {
            return Err(bad("an empty prompt"));
        }
        let end = self.pos + tokens.len();
        if self
            .visits
            .iter()
            .any(|v| v.window == 0 && end > v.capacity)
        {
            return Err(bad(format!(
                "a prompt to {end} past the global KV capacity"
            )));
        }
        let kp = self
            .kernels
            .kp
            .as_ref()
            .ok_or_else(|| bad("the batched prefill needs the Phase 6 prefill kernels"))?;
        for chunk in tokens.chunks(n) {
            self.prefill_step(stream, graph, chunk)?;
            {
                let p = self
                    .prefill
                    .as_ref()
                    .ok_or_else(|| bad("an engine without the batched prefill"))?;
                let (w, cfg) = (&*self.weights, &self.cfg);
                let h = cfg.hidden;
                kp.input_stage_tok(
                    stream,
                    InputStage {
                        arena: &p.arena,
                        rows: &self.rows,
                        queries: &w.output_query,
                        q0: 0,
                        mix: (self.sched.final_mix.first, self.sched.final_mix.n),
                        part_row: 0,
                        norm: &w.output_norm,
                        out: &p.ffn_h,
                        blocks: 1,
                        hidden: h,
                        eps: cfg.norm_eps,
                        mix_eps: RESIDUAL_EPSILON,
                        normalize: cfg.normalize_residual_values,
                    },
                    chunk.len(),
                    p.arena_len,
                    h,
                )?;
                let taps = TapSource {
                    arena: &p.arena,
                    a_ts: p.arena_len,
                    rows,
                    hid: &p.ffn_h,
                    hid_ts: h,
                    hid_off: 0,
                };
                on_step(stream, taps, self.pos, chunk.len())?;
            }
            self.pos += chunk.len();
        }
        self.pos -= 1;
        self.finish(stream, logits)
    }

    /// [`Self::prefill`] with its last step run eagerly between CUDA events
    /// at each stage: the output and each stage's device milliseconds in
    /// that step (summed over the visits), in first-seen order.
    ///
    /// # Errors
    ///
    /// As [`Self::prefill`] and the events.
    pub fn prefill_profiled(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        graph: Option<&GraphExec>,
        tokens: &[u32],
    ) -> Result<ProfiledStep, Refusal> {
        let n = self.prefill_tokens();
        if n == 0 {
            return Err(bad("an engine without the batched prefill"));
        }
        if tokens.is_empty() {
            return Err(bad("an empty prompt"));
        }
        let end = self.pos + tokens.len();
        if self
            .visits
            .iter()
            .any(|v| v.window == 0 && end > v.capacity)
        {
            return Err(bad(format!(
                "a prompt to {end} past the global KV capacity"
            )));
        }
        let last = (tokens.len() - 1) / n * n;
        for chunk in tokens[..last].chunks(n) {
            self.prefill_step(stream, graph, chunk)?;
            self.pos += chunk.len();
        }
        let chunk = &tokens[last..];
        let mut marks: Vec<(&'static str, Event)> = Vec::new();
        self.prefill_step_by(stream, None, chunk, &mut |stage| {
            let ev = ctx.event()?;
            ev.record_on(stream)?;
            marks.push((stage, ev));
            Ok(())
        })?;
        stream.synchronize()?;
        self.pos += chunk.len();
        let mut out: Vec<(&'static str, f64)> = Vec::new();
        for pair in marks.windows(2) {
            let ms = f64::from(pair[0].1.elapsed_ms(&pair[1].1)?);
            match out.iter_mut().find(|(s, _)| *s == pair[0].0) {
                Some((_, acc)) => *acc += ms,
                None => out.push((pair[0].0, ms)),
            }
        }
        self.pos -= 1;
        Ok((self.finish(stream, false)?, out))
    }

    /// One batched step of `chunk` at the engine's position: the ids (or a
    /// host embedding's rows) and the cursor written once the previous step
    /// has ended, then the graph (a full step) or the eager launches.
    fn prefill_step(
        &self,
        stream: &Stream,
        graph: Option<&GraphExec>,
        chunk: &[u32],
    ) -> Result<(), Refusal> {
        self.prefill_step_by(stream, graph, chunk, &mut |_| Ok(()))
    }

    /// [`Self::prefill_step`], marking each stage of an eager step.
    fn prefill_step_by(
        &self,
        stream: &Stream,
        graph: Option<&GraphExec>,
        chunk: &[u32],
        mark: &mut PrefillMark<'_>,
    ) -> Result<(), Refusal> {
        let p = self
            .prefill
            .as_ref()
            .ok_or_else(|| bad("an engine without the batched prefill"))?;
        let Some((cur, _)) = &self.cursor else {
            return Err(bad("the batched prefill runs in the cursor mode only"));
        };
        let (h, n, m) = (self.cfg.hidden, p.n, chunk.len());
        if m == 0 || m > n {
            return Err(bad(format!("{m} tokens in a prefill step of {n}")));
        }
        if chunk.iter().any(|&t| t as usize >= self.cfg.vocab_size) {
            return Err(bad("a prompt token past the vocabulary"));
        }
        // The previous step reads its ids and cursor until it ends.
        stream.synchronize()?;
        if let (EmbedDev::Host(table), Some(rows)) = (&self.weights.embed, &p.rows) {
            let mut bits = vec![0_u16; n * h];
            for (i, &t) in chunk.iter().enumerate() {
                let t = t as usize;
                let src = table
                    .get(t * h..(t + 1) * h)
                    .ok_or_else(|| bad("the host embedding is shorter than its vocabulary"))?;
                bits[i * h..(i + 1) * h].copy_from_slice(src);
            }
            rows.write_bits(&bits)?;
        } else {
            let mut ids = vec![0_u32; n];
            ids[..m].copy_from_slice(chunk);
            p.ids.write(&ids)?;
        }
        cur.set(self.pos)?;
        if self.step_has_image(m) {
            return self.record_prefill_at(stream, m, Some(self.pos), mark);
        }
        match graph {
            Some(g) if m == n => g.launch(stream),
            _ => self.record_prefill_by(stream, m, mark),
        }
    }

    /// Queue one batched prefill step of `n` tokens at the cursor's
    /// position: no allocation, copy or synchronisation, so it records into
    /// a graph as it runs eagerly.
    fn record_prefill(&self, stream: &Stream, n: usize) -> Result<(), Refusal> {
        self.record_prefill_by(stream, n, &mut |_| Ok(()))
    }

    /// [`Self::record_prefill`], `mark` called as each stage's launches
    /// begin (and once at the end). With the Phase 10 module the `q8`
    /// projections and the routed experts run on the tensor cores.
    fn record_prefill_by(
        &self,
        stream: &Stream,
        n: usize,
        mark: &mut PrefillMark<'_>,
    ) -> Result<(), Refusal> {
        self.record_prefill_at(stream, n, None, mark)
    }

    /// [`Self::record_prefill_by`], with the images' rows at `images`' step
    /// position copied in after the embedding's norm (eager only: the
    /// copies name the position).
    #[allow(
        clippy::too_many_lines,
        reason = "one visit's launches in the turbo step's order, kept in one place"
    )]
    fn record_prefill_at(
        &self,
        stream: &Stream,
        n: usize,
        images: Option<usize>,
        mark: &mut PrefillMark<'_>,
    ) -> Result<(), Refusal> {
        let p = self
            .prefill
            .as_ref()
            .ok_or_else(|| bad("an engine without the batched prefill"))?;
        let t = self
            .turbo
            .as_ref()
            .ok_or_else(|| bad("the batched prefill runs the turbo plan only"))?;
        let kp: &Inkling2P6pKernels = self
            .kernels
            .kp
            .as_ref()
            .ok_or_else(|| bad("the batched prefill needs the Phase 6 prefill kernels"))?;
        let k4 = &self.kernels.k4;
        let tc: Option<&Inkling2P10Kernels> = self.kernels.k10.as_ref();
        let gemm = |m: ProjRef<'_>,
                    rows: (usize, usize),
                    x: (&DeviceSlice<f32>, usize, usize),
                    y: (&DeviceSlice<f32>, usize, usize)| match tc {
            Some(k10) if Inkling2P10Kernels::takes(m) => k10.gemm(stream, m, rows, x, y, n),
            _ => kp.gemm(stream, m, rows, x, y, n),
        };
        let (cur, taus) = self
            .cursor
            .as_ref()
            .map(|(c, t)| (c, t))
            .ok_or_else(|| bad("the batched prefill runs in the cursor mode only"))?;
        if n == 0 || n > p.n {
            return Err(bad(format!("{n} tokens in a prefill step of {}", p.n)));
        }
        let (w, cfg) = (&*self.weights, &self.cfg);
        let h = cfg.hidden;
        let (heads, kvh) = (cfg.num_q_heads, cfg.num_kv_heads);
        let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
        let norm = cfg.normalize_residual_values;
        let taps = cfg.conv_taps;
        let (al, pw) = (p.arena_len, p.proj_ts);
        let (top_k, experts) = (cfg.top_k, cfg.num_experts);
        let scale = (1.0 / (HEAD_DIM as f64).sqrt()) as f32;
        mark("embed")?;
        match (&w.embed, &p.rows) {
            (EmbedDev::Device(table), _) => kp.embed_tok(stream, table, &p.ids, &p.embed, n)?,
            (EmbedDev::Host(_), Some(rows)) => kp.embed_tok(stream, rows, &p.ids, &p.embed, n)?,
            (EmbedDev::Host(_), None) => return Err(bad("a host embedding without its rows")),
        }
        kp.rmsnorm_tok(
            stream,
            (&p.embed, h),
            &w.embed_norm,
            (&p.arena, al),
            cfg.norm_eps,
            n,
        )?;
        if let Some(pos) = images {
            self.inject_images(stream, pos, n)?;
        }
        for (op, vs) in self.sched.visits.iter().zip(&self.visits) {
            let l = &w.layers[op.visit.layer];
            let LayerForm::Turbo(td) = &l.form else {
                return Err(bad("separate (Phase 4) weights run Phase 5's step"));
            };
            let gates = match (op.messages, &l.messages) {
                (Some(span), Some((queries, GatesDev::Stacked { down, gain, forget }))) => {
                    Some((span, queries, down, gain, forget))
                }
                (None, _) => None,
                (Some(_), _) => return Err(bad("a loop pass on a layer with no stacked gates")),
            };
            let gate_at = |g0: usize| {
                gates.map(|(span, queries, down, gain, forget)| GateOperands {
                    queries,
                    mix: (span.first, span.n),
                    g0,
                    down,
                    gain,
                    forget,
                    gates: 4,
                    rank: cfg.gate_rank,
                })
            };
            let uniform = td.uniform && gates.is_none();
            let (mix, part_row) = match op.attn_in {
                AttnIn::Partial(r) => ((0, 0), r),
                AttnIn::Mix(span) => ((span.first, span.n), 0),
            };
            let input = InputStage {
                arena: &p.arena,
                rows: &self.rows,
                queries: l.attn_query.as_ref().unwrap_or(&td.norm3),
                q0: 0,
                mix,
                part_row,
                norm: &td.norm3,
                out: &p.in3,
                blocks: if uniform { 1 } else { 3 },
                hidden: h,
                eps: cfg.norm_eps,
                mix_eps: RESIDUAL_EPSILON,
                normalize: norm,
            };
            let gate_scratch = ((&p.xm_act, 12 * h), (&p.c, 3 * cfg.gate_rank));
            mark("attn input")?;
            if let Some(g) = gate_at(0) {
                kp.gated_input_tok(
                    stream,
                    input,
                    g,
                    gate_scratch.0,
                    gate_scratch.1,
                    n,
                    al,
                    3 * h,
                )?;
            } else {
                kp.input_stage_tok(stream, input, n, al, 3 * h)?;
            }
            let offsets = if uniform { [0, 0, 0] } else { [0, h, 2 * h] };
            for g in &td.groups {
                let rows = ProjRef::from(&g.m).dims().0 as usize;
                mark("qkv projections")?;
                let e0 = g.ends[0].min(rows);
                let e1 = g.ends[1].min(rows).max(e0);
                for (i, (a, b)) in [(0, e0), (e0, e1), (e1, rows)].into_iter().enumerate() {
                    if b > a {
                        gemm(
                            ProjRef::from(&g.m),
                            (a, b - a),
                            (&p.in3, 3 * h, offsets[i]),
                            (&p.proj, pw, g.yoff + a),
                        )?;
                    }
                }
            }
            mark("qkv post, kv append")?;
            let local = op.visit.local;
            let range = cfg.rel_range(local);
            let o = td.offsets;
            kp.qkv_post_tok(
                stream,
                QkvPost {
                    proj: &p.proj,
                    offsets: [
                        o[SLOT_Q],
                        o[SLOT_K],
                        o[SLOT_V],
                        o[SLOT_R],
                        o[SLOT_KT],
                        o[SLOT_VT],
                        o[SLOT_SINK],
                    ],
                    q_scale: &l.q_scale,
                    k_conv: &l.k_conv,
                    v_conv: &l.v_conv,
                    k_state: &vs.k_state,
                    v_state: &vs.v_state,
                    rel_scale: &l.rel_scale,
                    rel_proj: &l.rel_proj,
                    q_out: &p.q,
                    k_out: &p.k,
                    v_out: &p.v,
                    rel_out: &p.rel_partial,
                    sink_out: &p.sink,
                    tau: (!local).then_some((taus, cur)),
                    cursor: cur,
                    taus,
                    heads,
                    kv_heads: kvh,
                    taps,
                    dynamic: td.dynamic,
                    range,
                    d_rel: cfg.rel_dim,
                    qk_clip: cfg.qk_clip,
                    rel_clip: cfg.rel_clip,
                    eps: cfg.norm_eps,
                },
                n,
                pw,
            )?;
            kp.conv_advance(stream, (&p.proj, pw, o[SLOT_K]), &vs.k_state, kvw, taps, n)?;
            kp.conv_advance(stream, (&p.proj, pw, o[SLOT_V]), &vs.v_state, kvw, taps, n)?;
            let cache = vs.cache.as_ref();
            kp.kv_append_tok(stream, &p.k, &p.v, cache, cur, n)?;
            let cs = CursorAttention {
                heads,
                kv_heads: kvh,
                capacity: vs.capacity,
                distances: range,
                scale,
                window: vs.window,
            };
            mark("attention")?;
            let rs = (&p.rel_partial, &p.sink);
            let gate = (&p.proj, pw, o[SLOT_GATE]);
            if let Some(k10) = tc {
                let splits = if vs.window == 0 {
                    TC_GLOBAL_SPLITS
                } else {
                    TC_LOCAL_SPLITS
                };
                let parts = &p.xm_act;
                k10.attn_prefill(
                    stream,
                    &p.q,
                    cache,
                    rs,
                    gate,
                    &p.attn,
                    cs,
                    (cur, n, splits),
                    parts,
                )?;
            } else {
                kp.attn_prefill(stream, &p.q, cache, rs, gate, &p.attn, cs, cur, n)?;
            }
            let (part, new, add) = match op.after {
                AfterAttn::Boundary { new } => (new, new, false),
                AfterAttn::Add { partial, new } => (partial, new, true),
            };
            mark("wo")?;
            gemm(l.wo.r(), (0, h), (&p.attn, qw, 0), (&p.y, h, 0))?;
            mark("attn residual, ffn input")?;
            let attn_res = ConvResidual {
                conv: &l.attn_conv,
                state: &vs.attn_state,
                arena: &p.arena,
                taps,
                part,
                new,
                add,
            };
            kp.conv_res_tok(stream, (&p.y, h), attn_res, h, n, al)?;
            kp.conv_advance(stream, (&p.y, h, 0), &vs.attn_state, h, taps, n)?;
            let input = InputStage {
                arena: &p.arena,
                rows: &self.rows,
                queries: &l.ffn_query,
                q0: 0,
                mix: (op.ffn_mix.first, op.ffn_mix.n),
                part_row: 0,
                norm: &l.ffn_norm,
                out: &p.ffn_h,
                blocks: 1,
                hidden: h,
                eps: cfg.norm_eps,
                mix_eps: RESIDUAL_EPSILON,
                normalize: norm,
            };
            if let Some(g) = gate_at(3) {
                kp.gated_input_tok(stream, input, g, gate_scratch.0, gate_scratch.1, n, al, h)?;
            } else {
                kp.input_stage_tok(stream, input, n, al, h)?;
            }
            mark("router")?;
            gemm(
                ProjRef::from(&l.router),
                (0, experts),
                (&p.ffn_h, h, 0),
                (&p.logits, experts, 0),
            )?;
            mark("top-k, bucket")?;
            kp.topk_tok(
                stream,
                (&p.logits, experts),
                l.router_bias.as_ref(),
                (&p.idx, &p.w, top_k),
                cfg.route_scale,
                n,
            )?;
            kp.bucket(stream, &p.idx, n * top_k, experts, (&p.offs, &p.list))?;
            mark("experts gate-up")?;
            let caps = (top_k, cfg.gate_cap, cfg.up_cap);
            let lists = (&p.offs, &p.list);
            match tc {
                Some(k10) => k10.w13_gemm(stream, &td.w13, lists, &p.ffn_h, &p.xm_act, caps, n)?,
                None => kp.w13_gemm(stream, &td.w13, lists, &p.ffn_h, &p.xm_act, caps, n)?,
            }
            mark("experts down")?;
            let down = (&p.w, &p.xm_act, &p.rel_partial);
            match tc {
                Some(k10) => {
                    k10.w2_gemm(stream, &td.w2, lists, down.0, down.1, down.2, n * top_k)?;
                }
                None => kp.w2_gemm(stream, &td.w2, lists, down.0, down.1, down.2, n * top_k)?,
            }
            mark("route sum, ffn residual")?;
            kp.route_sum(
                stream,
                (&p.rel_partial, &p.idx),
                &p.ysum,
                (h, top_k, experts),
                n,
            )?;
            let ffn_res = ConvResidual {
                conv: &l.ffn_conv,
                state: &vs.ffn_state,
                arena: &p.arena,
                taps,
                part: op.ffn_partial,
                new: op.ffn_new,
                add: true,
            };
            kp.conv_res_tok(stream, (&p.ysum, h), ffn_res, h, n, al)?;
            kp.conv_advance(stream, (&p.ysum, h, 0), &vs.ffn_state, h, taps, n)?;
        }
        // The last token's arena becomes the decode arena; then the turbo tail.
        mark("tail")?;
        k4.row_copy(stream, &p.arena, n - 1, &self.arena, 0, al)?;
        self.record_turbo_tail(stream, &mut no_mark, t)?;
        mark("end")
    }
}
