//! Phase 7's batched verification for [`Inkling2CudaEngine`]: up to eight
//! tokens (an anchor and its drafts) run through every visit of the turbo
//! plan in one step whose every row is, bit for bit, the decode step that
//! token would have had, so a speculative round's accepted tokens are the
//! greedy tokens exactly.
//!
//! - The layer inputs, the post stage, the KV appends, the convolutions'
//!   residuals and the route sums are Phase 6's prefill `_tok` kernels (the
//!   decode texts, one token a `ctaid.z`); the projections, the output
//!   projection and the router are [`Inkling2P7Kernels::gemv3b`] (the decode
//!   GEMV's own per-lane order, each weight chunk read once for the batch);
//!   the experts are grouped by expert and each group's weights read once
//!   ([`Inkling2P7Kernels::moe_w13_g`], [`Inkling2P7Kernels::moe_w2_g`]); the
//!   attention is the decode split-K at each row's own causal length and
//!   the decode merge and gate; the head is [`Inkling2P7Kernels::head_b`]
//!   (the decode head's value for each row) and each row's decode argmax.
//! - Nothing moves a convolution state: each of a visit's four (the K and
//!   V convolutions, the attention's and the feed-forward's) records its
//!   state and the batch's raw rows ([`Inkling2P7Kernels::conv_record`]),
//!   and [`Verifier::commit`] sets each state as the accepted rows leave it
//!   ([`Inkling2P7Kernels::conv_commit4`], one captured graph). The KV
//!   caches roll back by the cursor alone: a rejected row is past the next
//!   position and is overwritten before any step attends it (the rings hold
//!   the window and a prefill step more, [`Verifier::new`] checks it).
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "offsets and row counts summed from shapes the engine bounds first"
)]

use std::collections::HashMap;

use super::super::super::super::p6::{
    ConvResidual, GateOperands, InputStage, ProjRef, QkvPost, Segments,
};
use super::super::super::super::p6p::Inkling2P6pKernels;
use super::super::super::super::p7::{
    BatchParts, BatchSplit, Inkling2P7Kernels, MAX_BATCH_ROWS, TapSource,
};
use super::super::super::super::p8::{ACTIVE_WORDS, ConvRows, Inkling2P8Kernels};
use super::super::super::super::p9::{Inkling2P9Kernels, LanesCopy, lanes_copy_len};
use super::super::super::super::p10::{Inkling2P10Kernels, TOK_MAX_GROUP};
use super::super::super::super::p11::{
    MOVE_WORDS, TREE_WORDS, is_chain, is_prefix, move_words, tail_words, tree_words,
};
use super::super::super::super::tree::{CONV_TAPS, DraftTree, STATE_TAPS, TreeCommit};
use super::super::super::super::{stage, staged, u32_of};
use super::super::super::{
    AfterAttn, AttnIn, Bf16Matrix, Context, CursorAttention, DeviceSlice, EmbedDev, GatesDev,
    HEAD_DIM, Inkling2CudaEngine, LayerForm, RESIDUAL_EPSILON, Refusal, Stream, bad,
};
use super::super::{SLOT_GATE, SLOT_K, SLOT_KT, SLOT_Q, SLOT_R, SLOT_SINK, SLOT_V, SLOT_VT};
use crate::ffi::cuda::{Event, GraphExec, PinnedBytes};

/// A stage mark: called with each stage's name as its launches begin.
type Mark<'a> = dyn FnMut(&'static str) -> Result<(), Refusal> + 'a;

/// A visit's own copies of the batch's rows its convolutions advance by
/// (Phase 8: the projections, the attention output and the experts' sum),
/// kept until the commit reads them.
#[derive(Debug)]
struct VisitRows {
    proj: DeviceSlice<f32>,
    y: DeviceSlice<f32>,
    ysum: DeviceSlice<f32>,
}

/// A visit's four convolution histories (K, V, attention, feed-forward).
#[derive(Debug)]
struct Hist {
    k: DeviceSlice<f32>,
    v: DeviceSlice<f32>,
    attn: DeviceSlice<f32>,
    ffn: DeviceSlice<f32>,
}

/// The batched verification's own buffers beside an engine's prefill
/// scratch, and its graphs (one a batch size, captured on first use, and
/// the commit's).
#[derive(Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "four independent A/B switches of the verification"
)]
pub struct Verifier {
    split: BatchSplit,
    split_global: BatchSplit,
    hist: Vec<Hist>,
    rows8: Vec<VisitRows>,
    parts: BatchParts,
    logits: DeviceSlice<f32>,
    best_id: DeviceSlice<u32>,
    best_logit: DeviceSlice<f32>,
    accepted: DeviceSlice<u32>,
    ids: DeviceSlice<u32>,
    rows: Option<Bf16Matrix>,
    graphs: HashMap<(usize, bool), GraphExec>,
    commit: Option<GraphExec>,
    head_rows: usize,
    /// Tokens of the last verified batch (0: none since the last commit).
    pending: usize,
    /// The batch's active experts (Phase 8's bucket).
    active: DeviceSlice<u32>,
    /// Run Phase 7's verification experts even when Phase 8's are loaded
    /// (to compare them).
    p7_experts: bool,
    /// Run without Phase 9's kernels even when they are loaded (Phase 8's
    /// verification, to compare them).
    p8_only: bool,
    /// Run Phase 7's verification attention even when Phase 10's is loaded
    /// (to compare them).
    p7_attention: bool,
    /// The lanes copy of a projection's input (Phase 9's).
    xl: DeviceSlice<f32>,
    /// A round's host-side words (ids or embedding rows, the cursor and the
    /// commit's count in, the greedy tokens out), copied on the stream in
    /// order with the graphs (no host wait before a launch).
    staging: PinnedBytes,
    /// Copy them by `staging` (`true`, the default) or by Phase 7's
    /// synchronous uploads and reads (`false`, to compare).
    staged: bool,
    /// Recorded on the stream right after each verification's launches: a
    /// drafter round waiting on it runs beside the commit queued after it.
    verified: Event,
    /// Timing events around the last verification's launches and the
    /// commit's, and their device milliseconds.
    timers: [Event; 4],
    device_ms: (f32, f32),
    /// A staged commit was timed and not yet read.
    commit_timed: bool,
    /// The last tree's device layout ([`TREE_WORDS`]), its commit's moves
    /// ([`MOVE_WORDS`]) and convolution tail, and the tree commit's graph.
    layout: DeviceSlice<u32>,
    moves: DeviceSlice<u32>,
    tail: DeviceSlice<u32>,
    tree_commit: Option<GraphExec>,
}

/// [`Verifier`]'s staging offsets (bytes): the ids, the cursor, the
/// commit's count, the greedy tokens and their logits out, a tree's
/// layout, its commit's moves and tail, then the embedding rows.
const ST_IDS: usize = 0;
const ST_CUR: usize = 32;
const ST_ACC: usize = 48;
const ST_BEST: usize = 64;
const ST_BEST_LOGIT: usize = 96;
const ST_TREE: usize = 128;
const ST_MOVES: usize = ST_TREE + 4 * TREE_WORDS;
const ST_TAIL: usize = ST_MOVES + 4 * MOVE_WORDS;
const ST_ROWS: usize = ST_TAIL + 4 * STATE_TAPS + 4;

fn head_of(engine: &Inkling2CudaEngine) -> ProjRef<'_> {
    engine.weights.lm_head.r()
}

impl Verifier {
    /// The buffers for `engine` (a turbo engine in the cursor mode with the
    /// batched prefill of at least [`MAX_BATCH_ROWS`] tokens and the Phase 7
    /// kernels). Every sliding-window ring holds its window and a batch more.
    ///
    /// # Errors
    ///
    /// `Shape` for an engine without those, or a ring smaller than its window
    /// and a batch; as the allocations.
    pub fn new(ctx: &Context, engine: &Inkling2CudaEngine) -> Result<Verifier, Refusal> {
        let cfg = &engine.cfg;
        if engine.kernels.k7.is_none() || engine.kernels.kp.is_none() {
            return Err(bad(
                "verification needs the Phase 6 prefill and Phase 7 kernels",
            ));
        }
        if engine.turbo.is_none() || engine.cursor.is_none() {
            return Err(bad("verification runs the turbo plan in the cursor mode"));
        }
        if engine.prefill_tokens() < MAX_BATCH_ROWS {
            return Err(bad(format!(
                "verification needs a prefill step of at least {MAX_BATCH_ROWS} tokens"
            )));
        }
        for v in &engine.visits {
            if v.window > 0 && v.capacity < v.window + MAX_BATCH_ROWS {
                return Err(bad(format!(
                    "a ring of {} positions for a window of {} and a batch of {MAX_BATCH_ROWS}",
                    v.capacity, v.window
                )));
            }
        }
        let (h, heads) = (cfg.hidden, cfg.num_q_heads);
        let kvw = cfg.num_kv_heads * HEAD_DIM;
        let qw = heads * HEAD_DIM;
        let rows = MAX_BATCH_ROWS;
        let hist_rows = cfg.conv_taps.saturating_sub(1) + rows;
        let z = |n: usize| DeviceSlice::<f32>::zeroed(ctx, n.max(1));
        let hist = engine
            .visits
            .iter()
            .map(|_| {
                Ok(Hist {
                    k: z(hist_rows * kvw)?,
                    v: z(hist_rows * kvw)?,
                    attn: z(hist_rows * h)?,
                    ffn: z(hist_rows * h)?,
                })
            })
            .collect::<Result<Vec<_>, Refusal>>()?;
        let p = engine
            .prefill
            .as_ref()
            .ok_or_else(|| bad("an engine without the batched prefill"))?;
        let rows8 = engine
            .visits
            .iter()
            .map(|_| {
                Ok(VisitRows {
                    proj: z(rows * p.proj_ts)?,
                    y: z(rows * h)?,
                    ysum: z(rows * h)?,
                })
            })
            .collect::<Result<Vec<_>, Refusal>>()?;
        let head_rows = engine.weights.head_rows;
        let host = matches!(engine.weights.embed, EmbedDev::Host(_));
        let ids: Vec<u32> = (0..rows).map(|i| i as u32).collect();
        let global_splits = if engine.opts.global_splits == 0 {
            cfg.splits
        } else {
            engine.opts.global_splits
        };
        Ok(Verifier {
            split: BatchSplit::new(ctx, rows, heads, cfg.splits)?,
            split_global: BatchSplit::new(ctx, rows, heads, global_splits)?,
            hist,
            rows8,
            parts: BatchParts::new(ctx, head_rows, 8, rows)?,
            logits: z(rows * head_rows)?,
            best_id: DeviceSlice::zeroed(ctx, rows)?,
            best_logit: z(rows)?,
            accepted: DeviceSlice::zeroed(ctx, 1)?,
            ids: DeviceSlice::upload(ctx, &ids)?,
            rows: if host {
                Some(Bf16Matrix::upload(ctx, rows, h, &vec![0; rows * h])?)
            } else {
                None
            },
            graphs: HashMap::new(),
            commit: None,
            head_rows,
            pending: 0,
            active: DeviceSlice::zeroed(ctx, ACTIVE_WORDS)?,
            p7_experts: false,
            p8_only: false,
            p7_attention: false,
            xl: z(rows * lanes_copy_len(h, 3).max(lanes_copy_len(qw, 1)))?,
            staging: ctx.pinned(ST_ROWS + 2 * rows * h)?,
            staged: true,
            verified: ctx.event_untimed()?,
            timers: [ctx.event()?, ctx.event()?, ctx.event()?, ctx.event()?],
            device_ms: (0.0, 0.0),
            commit_timed: false,
            layout: DeviceSlice::zeroed(ctx, TREE_WORDS)?,
            moves: DeviceSlice::zeroed(ctx, MOVE_WORDS)?,
            tail: DeviceSlice::zeroed(ctx, STATE_TAPS)?,
            tree_commit: None,
        })
    }

    /// Phase 8's kernels when loaded and chosen.
    fn fast_kernels<'a>(&self, e: &'a Inkling2CudaEngine) -> Option<&'a Inkling2P8Kernels> {
        if self.p7_experts {
            None
        } else {
            e.kernels.k8.as_ref()
        }
    }

    /// Run the verification's experts by Phase 7's kernels (`true`) or by
    /// Phase 8's when loaded (`false`, the default); the captured graphs
    /// (the commit's too) are dropped and an uncommitted batch discarded
    /// when the choice changes. Every verified row is the decode step's bit
    /// for bit either way.
    pub fn use_p7_experts(&mut self, p7: bool) {
        if p7 != self.p7_experts {
            self.p7_experts = p7;
            self.graphs.clear();
            // The commit reads the rows the chosen experts' verification
            // keeps (Phase 8's own rows, Phase 7's history): recapture it,
            // and refuse to commit a batch the other choice verified (its
            // rows are not where the new commit reads).
            self.commit = None;
            self.tree_commit = None;
            self.pending = 0;
        }
    }

    /// Run the verification with Phase 9's kernels when loaded (`true`, the
    /// default: its projections and layer inputs) or without them (`false`:
    /// Phase 8's, to compare); the captured verification graphs are dropped
    /// when the choice changes (the commit reads neither's scratch). Every
    /// verified row is the decode step's bit for bit either way.
    pub fn use_p9(&mut self, on: bool) {
        if on == self.p8_only {
            self.p8_only = !on;
            self.graphs.clear();
        }
    }

    /// Run the verification's attention with Phase 10's kernels when
    /// loaded (`true`, the default: a block a KV head reads its cache once
    /// for the query heads) or Phase 7's (`false`, to compare); the captured
    /// verification graphs are dropped when the choice changes. The
    /// partials are Phase 7's bit for bit either way.
    pub fn use_p10_attention(&mut self, on: bool) {
        if on == self.p7_attention {
            self.p7_attention = !on;
            self.graphs.clear();
        }
    }

    /// Phase 10's kernels when loaded, chosen and of the model's group.
    fn p10<'a>(&self, e: &'a Inkling2CudaEngine) -> Option<&'a Inkling2P10Kernels> {
        let group = e.cfg.num_q_heads / e.cfg.num_kv_heads.max(1);
        if self.p7_attention || group > TOK_MAX_GROUP {
            None
        } else {
            e.kernels.k10.as_ref()
        }
    }

    /// Phase 9's kernels when loaded and chosen.
    fn p9<'a>(&self, e: &'a Inkling2CudaEngine) -> Option<&'a Inkling2P9Kernels> {
        if self.p8_only {
            None
        } else {
            e.kernels.k9.as_ref()
        }
    }

    /// The lanes copy of a batched projection input (`x` at `x_ts`, its
    /// segments at `offsets`, `k` wide) for Phase 9's `q8` GEMVs: when Phase
    /// 9 is loaded and chosen, the batch is of two tokens or more (one token
    /// runs `gemv3b`: the copy's launch costs more than it saves) and a
    /// matrix of `ms` is `q8` and narrow enough.
    #[allow(
        clippy::too_many_arguments,
        reason = "the input's operands and the batch's"
    )]
    fn lanes<'a>(
        &'a self,
        e: &Inkling2CudaEngine,
        stream: &Stream,
        ms: &[ProjRef<'_>],
        (x, x_ts): (&DeviceSlice<f32>, usize),
        offsets: [usize; 3],
        k: usize,
        n: usize,
    ) -> Result<Option<LanesCopy<'a>>, Refusal> {
        let Some(k9) = self.p9(e) else {
            return Ok(None);
        };
        let wanted = ms
            .iter()
            .any(|&m| matches!(m, ProjRef::Q8(_)) && Inkling2P9Kernels::takes(m));
        if n < 2 || !wanted {
            return Ok(None);
        }
        k9.x_lanes(stream, (x, x_ts), offsets, k, &self.xl, n)
            .map(Some)
    }

    /// One batched projection: Phase 9's GEMV when loaded, chosen and wide
    /// enough (a `q8` matrix by its lanes copy), else Phase 7's (the same
    /// bits).
    #[allow(
        clippy::too_many_arguments,
        reason = "the GEMV's operands and the batch's"
    )]
    fn project(
        &self,
        e: &Inkling2CudaEngine,
        k7: &Inkling2P7Kernels,
        stream: &Stream,
        (m, lanes): (ProjRef<'_>, Option<&LanesCopy<'_>>),
        x: (&DeviceSlice<f32>, usize),
        seg: Segments,
        y: (&DeviceSlice<f32>, usize, usize),
        n: usize,
    ) -> Result<(), Refusal> {
        let k9 = self.p9(e).filter(|_| Inkling2P9Kernels::takes(m));
        match (k9, m, lanes) {
            (Some(k9), ProjRef::Q8(_), Some(xl)) => k9.gemv9_lanes(stream, m, xl, seg.ends, y, n),
            (Some(k9), ProjRef::Bf16(_), _) => k9.gemv9(stream, m, x, seg, y, n),
            _ => k7.gemv3b(stream, m, x, seg, y, n),
        }
    }

    /// Whether the verification runs Phase 8's experts on `e`.
    #[must_use]
    pub fn runs_p8_experts(&self, e: &Inkling2CudaEngine) -> bool {
        self.fast_kernels(e).is_some()
    }

    /// Queue the verification of `n` tokens at the engine's cursor (the ids
    /// or a host embedding's rows written first): every row's greedy token
    /// into `best_id[t]`, nothing moved.
    #[allow(
        clippy::too_many_lines,
        reason = "one step's launches, in the decode step's order"
    )]
    fn record(
        &self,
        e: &Inkling2CudaEngine,
        stream: &Stream,
        (n, tree): (usize, bool),
        mark: &mut Mark<'_>,
    ) -> Result<(), Refusal> {
        let p = e
            .prefill
            .as_ref()
            .ok_or_else(|| bad("an engine without the batched prefill"))?;
        // A tree's rows (Phase 11): each at its depth, its convolutions and
        // attention along its own ancestors (the layout in `self.layout`).
        let k11 = if tree {
            let k11 = e
                .kernels
                .k11
                .as_ref()
                .ok_or_else(|| bad("a tree verification needs the Phase 11 kernels"))?;
            if self.fast_kernels(e).is_none() || self.p10(e).is_none() {
                return Err(bad(
                    "a tree verification runs Phase 8's experts and Phase 10's attention",
                ));
            }
            Some(k11)
        } else {
            None
        };
        let kp: &Inkling2P6pKernels = e
            .kernels
            .kp
            .as_ref()
            .ok_or_else(|| bad("verification needs the Phase 6 prefill kernels"))?;
        let k7: &Inkling2P7Kernels = e
            .kernels
            .k7
            .as_ref()
            .ok_or_else(|| bad("verification needs the Phase 7 kernels"))?;
        let (cur, taus) = e
            .cursor
            .as_ref()
            .map(|(c, t)| (c, t))
            .ok_or_else(|| bad("verification runs in the cursor mode only"))?;
        if n == 0 || n > MAX_BATCH_ROWS {
            return Err(bad(format!("a verification of {n} tokens")));
        }
        let (w, cfg) = (&*e.weights, &e.cfg);
        let h = cfg.hidden;
        let (heads, kvh) = (cfg.num_q_heads, cfg.num_kv_heads);
        let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
        let norm = cfg.normalize_residual_values;
        let taps = cfg.conv_taps;
        let (al, pw) = (p.arena_len, p.proj_ts);
        let (top_k, experts) = (cfg.top_k, cfg.num_experts);
        let scale = (1.0 / (HEAD_DIM as f64).sqrt()) as f32;
        // Phase 9's layer inputs when on (each output Phase 6's).
        let i9 = self.p9(e).map(Inkling2P9Kernels::input_stage9);
        let g9 = self.p9(e).map(Inkling2P9Kernels::gate_mix9);
        mark("embed")?;
        match (&w.embed, &self.rows) {
            (EmbedDev::Device(table), _) => kp.embed_tok(stream, table, &self.ids, &p.embed, n)?,
            (EmbedDev::Host(_), Some(rows)) => {
                kp.embed_tok(stream, rows, &self.ids, &p.embed, n)?;
            }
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
        let fast = self.fast_kernels(e);
        for (((op, vs), hist), own) in e
            .sched
            .visits
            .iter()
            .zip(&e.visits)
            .zip(&self.hist)
            .zip(&self.rows8)
        {
            // Phase 8 keeps each visit's rows for the commit (no records);
            // Phase 7 records the states and rows into the history.
            let (proj, y, ysum) = if fast.is_some() {
                (&own.proj, &own.y, &own.ysum)
            } else {
                (&p.proj, &p.y, &p.ysum)
            };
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
                rows: &e.rows,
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
            mark("attn input")?;
            let gate_scratch = ((&p.xm_act, 12 * h), (&p.c, 3 * cfg.gate_rank));
            if let Some(g) = gate_at(0) {
                kp.gated_input_tok_by(
                    g9,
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
                kp.input_stage_tok_by(i9, stream, input, n, al, 3 * h)?;
            }
            mark("qkv projections")?;
            let offsets = if uniform { [0, 0, 0] } else { [0, h, 2 * h] };
            let ms: Vec<ProjRef<'_>> = td.groups.iter().map(|g| ProjRef::from(&g.m)).collect();
            let xl3 = self.lanes(e, stream, &ms, (&p.in3, 3 * h), offsets, h, n)?;
            for g in &td.groups {
                let seg = Segments {
                    ends: g.ends,
                    offsets,
                };
                self.project(
                    e,
                    k7,
                    stream,
                    (ProjRef::from(&g.m), xl3.as_ref()),
                    (&p.in3, 3 * h),
                    seg,
                    (proj, pw, g.yoff),
                    n,
                )?;
            }
            mark("qkv post, conv record, kv append")?;
            let local = op.visit.local;
            let range = cfg.rel_range(local);
            let o = td.offsets;
            let post = QkvPost {
                proj,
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
            };
            match k11 {
                Some(k11) => k11.qkv_post_tree(stream, post, n, pw, &self.layout)?,
                None => kp.qkv_post_tok(stream, post, n, pw)?,
            }
            if fast.is_none() {
                k7.conv_record(
                    stream,
                    (proj, pw, o[SLOT_K]),
                    (&vs.k_state, &hist.k),
                    (kvw, taps, n),
                )?;
                k7.conv_record(
                    stream,
                    (proj, pw, o[SLOT_V]),
                    (&vs.v_state, &hist.v),
                    (kvw, taps, n),
                )?;
            }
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
            mark(if local {
                "attention (window)"
            } else {
                "attention (global)"
            })?;
            let split = if local {
                &self.split
            } else {
                &self.split_global
            };
            if let Some(k11) = k11 {
                k11.attn_tree(
                    stream,
                    (&p.q, qw),
                    cache,
                    (&p.rel_partial, heads * range),
                    split,
                    cs,
                    (cur, n),
                    &self.layout,
                )?;
            } else if let Some(k10) = self.p10(e) {
                k10.attn_tok(
                    stream,
                    (&p.q, qw),
                    cache,
                    (&p.rel_partial, heads * range),
                    split,
                    cs,
                    (cur, n, 1),
                )?;
            } else {
                k7.attn_tok(
                    stream,
                    (&p.q, qw),
                    cache,
                    (&p.rel_partial, heads * range),
                    split,
                    cs,
                    (cur, n, 1),
                )?;
            }
            k7.merge_gate_tok(stream, split, &p.sink, (proj, pw, o[SLOT_GATE]), &p.attn, n)?;
            mark("merge")?;
            let (part, new, add) = match op.after {
                AfterAttn::Boundary { new } => (new, new, false),
                AfterAttn::Add { partial, new } => (partial, new, true),
            };
            let xlo = self.lanes(e, stream, &[l.wo.r()], (&p.attn, qw), [0; 3], qw, n)?;
            self.project(
                e,
                k7,
                stream,
                (l.wo.r(), xlo.as_ref()),
                (&p.attn, qw),
                Segments::one(),
                (y, h, 0),
                n,
            )?;
            mark("attn residual")?;
            let attn_res = ConvResidual {
                conv: &l.attn_conv,
                state: &vs.attn_state,
                arena: &p.arena,
                taps,
                part,
                new,
                add,
            };
            match k11 {
                Some(k11) => {
                    k11.conv_res_tree(stream, (y, h), attn_res, (h, n, al), &self.layout)?;
                }
                None => kp.conv_res_tok(stream, (y, h), attn_res, h, n, al)?,
            }
            if fast.is_none() {
                k7.conv_record(
                    stream,
                    (y, h, 0),
                    (&vs.attn_state, &hist.attn),
                    (h, taps, n),
                )?;
            }
            mark("ffn input")?;
            let input = InputStage {
                arena: &p.arena,
                rows: &e.rows,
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
                let (xm, c) = gate_scratch;
                kp.gated_input_tok_by(g9, stream, input, g, xm, c, n, al, h)?;
            } else {
                kp.input_stage_tok_by(i9, stream, input, n, al, h)?;
            }
            mark("router, top-k, bucket")?;
            let router = ProjRef::from(&l.router);
            let xlr = self.lanes(e, stream, &[router], (&p.ffn_h, h), [0; 3], h, n)?;
            self.project(
                e,
                k7,
                stream,
                (router, xlr.as_ref()),
                (&p.ffn_h, h),
                Segments::one(),
                (&p.logits, experts, 0),
                n,
            )?;
            kp.topk_tok(
                stream,
                (&p.logits, experts),
                l.router_bias.as_ref(),
                (&p.idx, &p.w, top_k),
                cfg.route_scale,
                n,
            )?;
            if let Some(k8) = self.fast_kernels(e) {
                k8.bucket_act(
                    stream,
                    &p.idx,
                    (n * top_k, experts),
                    (&p.offs, &p.list, &self.active),
                )?;
                mark("experts gate-up")?;
                k8.moe_w13_v(
                    stream,
                    &td.w13,
                    (&p.list, &self.active),
                    (&p.ffn_h, h),
                    &p.xm_act,
                    (top_k, n),
                    (cfg.gate_cap, cfg.up_cap),
                )?;
                mark("experts down")?;
                k8.moe_w2_v_by(
                    self.p9(e).map(Inkling2P9Kernels::moe_w2_v9),
                    stream,
                    &td.w2,
                    (&p.list, &self.active),
                    (&p.w, &p.xm_act),
                    &p.rel_partial,
                    n * top_k,
                )?;
            } else {
                kp.bucket(stream, &p.idx, n * top_k, experts, (&p.offs, &p.list))?;
                mark("experts gate-up")?;
                k7.moe_w13_g(
                    stream,
                    &td.w13,
                    (&p.offs, &p.list),
                    (&p.ffn_h, h),
                    &p.xm_act,
                    (top_k, n),
                    (cfg.gate_cap, cfg.up_cap),
                )?;
                mark("experts down")?;
                k7.moe_w2_g(
                    stream,
                    &td.w2,
                    (&p.offs, &p.list),
                    (&p.w, &p.xm_act),
                    &p.rel_partial,
                    n * top_k,
                )?;
            }
            mark("route sum, ffn residual")?;
            kp.route_sum(
                stream,
                (&p.rel_partial, &p.idx),
                ysum,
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
            match k11 {
                Some(k11) => {
                    k11.conv_res_tree(stream, (ysum, h), ffn_res, (h, n, al), &self.layout)?;
                }
                None => kp.conv_res_tok(stream, (ysum, h), ffn_res, h, n, al)?,
            }
            if fast.is_none() {
                k7.conv_record(
                    stream,
                    (ysum, h, 0),
                    (&vs.ffn_state, &hist.ffn),
                    (h, taps, n),
                )?;
            }
        }
        mark("final mix")?;
        kp.input_stage_tok_by(
            i9,
            stream,
            InputStage {
                arena: &p.arena,
                rows: &e.rows,
                queries: &w.output_query,
                q0: 0,
                mix: (e.sched.final_mix.first, e.sched.final_mix.n),
                part_row: 0,
                norm: &w.output_norm,
                out: &p.ffn_h,
                blocks: 1,
                hidden: h,
                eps: cfg.norm_eps,
                mix_eps: RESIDUAL_EPSILON,
                normalize: norm,
            },
            n,
            al,
            h,
        )?;
        mark("head")?;
        // Phase 9's head when loaded and chosen (a q8 head: every batch in one
        // pass, every logit and part Phase 7's), else Phase 7's.
        match (self.p9(e), head_of(e)) {
            (Some(k9), m @ ProjRef::Q8(_)) => {
                let xl = k9.x_lanes(stream, (&p.ffn_h, h), [0; 3], h, &self.xl, n)?;
                k9.head9(
                    stream,
                    m,
                    &xl,
                    (&self.logits, self.head_rows),
                    (&self.parts, n),
                    cfg.final_logit_softcapping,
                )?;
            }
            _ => k7.head_b(
                stream,
                head_of(e),
                (&p.ffn_h, h),
                (&self.logits, self.head_rows),
                &self.parts,
                n,
                cfg.final_logit_softcapping,
            )?,
        }
        mark("argmax")?;
        k7.argmax_tok(stream, &self.parts, (&self.best_id, &self.best_logit), n)?;
        mark("end")
    }

    /// Queue the commit of the last verified batch's first `accepted[0]`
    /// tokens: every visit's four convolution states set from their records.
    fn record_commit(&self, e: &Inkling2CudaEngine, stream: &Stream) -> Result<(), Refusal> {
        let k7 = e
            .kernels
            .k7
            .as_ref()
            .ok_or_else(|| bad("verification needs the Phase 7 kernels"))?;
        let (h, kvw) = (e.cfg.hidden, e.cfg.num_kv_heads * HEAD_DIM);
        if let Some(k8) = self.fast_kernels(e) {
            let p = e
                .prefill
                .as_ref()
                .ok_or_else(|| bad("an engine without the batched prefill"))?;
            let pw = p.proj_ts;
            for ((op, vs), own) in e.sched.visits.iter().zip(&e.visits).zip(&self.rows8) {
                let LayerForm::Turbo(td) = &e.weights.layers[op.visit.layer].form else {
                    return Err(bad("separate (Phase 4) weights run Phase 5's step"));
                };
                let o = td.offsets;
                let rows = |src, src_ts, src_off, state, width| ConvRows {
                    src,
                    src_ts,
                    src_off,
                    state,
                    width,
                };
                k8.conv_commit_src4(
                    stream,
                    [
                        rows(&own.proj, pw, o[SLOT_K], &vs.k_state, kvw),
                        rows(&own.proj, pw, o[SLOT_V], &vs.v_state, kvw),
                        rows(&own.y, h, 0, &vs.attn_state, h),
                        rows(&own.ysum, h, 0, &vs.ffn_state, h),
                    ],
                    (e.cfg.conv_taps, MAX_BATCH_ROWS),
                    &self.accepted,
                )?;
            }
            return Ok(());
        }
        for (vs, hist) in e.visits.iter().zip(&self.hist) {
            k7.conv_commit4(
                stream,
                [
                    (&hist.k, &vs.k_state, kvw),
                    (&hist.v, &vs.v_state, kvw),
                    (&hist.attn, &vs.attn_state, h),
                    (&hist.ffn, &vs.ffn_state, h),
                ],
                (e.cfg.conv_taps, MAX_BATCH_ROWS),
                &self.accepted,
            )?;
        }
        Ok(())
    }

    /// Verify `ids` (an anchor and its drafts, at most eight) at the
    /// engine's next positions: each row's greedy token, the decode step's
    /// for that row exactly. By one launch of the batch size's graph
    /// (captured on first use) or eagerly. The engine's position and states
    /// do not move until [`Self::commit`].
    ///
    /// # Errors
    ///
    /// `Shape` for no ids or more than eight, a token past the vocabulary, an
    /// uncommitted batch or a batch past the global capacity; as the launches.
    pub fn verify(
        &mut self,
        e: &Inkling2CudaEngine,
        stream: &Stream,
        ids: &[u32],
        graph: bool,
    ) -> Result<Vec<u32>, Refusal> {
        self.verify_inner(e, stream, ids, graph, None, None)
    }

    /// [`Self::verify`], each row's greedy token with its logit (the row's
    /// largest, soft-capped; a NaN ranked as `-inf`, ties to the lower id,
    /// `+0.0` and `-0.0` equal): a structured round's check of whether the
    /// device's choice is the host reference's
    /// ([`super::super::super::speculate::gpu_greedy_is_reference`]).
    ///
    /// # Errors
    ///
    /// As [`Self::verify`].
    pub fn verify_scored(
        &mut self,
        e: &Inkling2CudaEngine,
        stream: &Stream,
        ids: &[u32],
        graph: bool,
    ) -> Result<(Vec<u32>, Vec<f32>), Refusal> {
        let mut scores = Vec::with_capacity(ids.len());
        let best = self.verify_inner(e, stream, ids, graph, None, Some(&mut scores))?;
        Ok((best, scores))
    }

    /// Row `row`'s logits (the head's rows, soft-capped) of the batch
    /// verified and not yet committed: one row read back, not the batch.
    ///
    /// # Errors
    ///
    /// `Shape` for a row past that batch (or none); as
    /// [`Stream::synchronize`] and the copy.
    pub fn row_logits(&self, stream: &Stream, row: usize) -> Result<Vec<f32>, Refusal> {
        if row >= self.pending {
            return Err(bad(format!(
                "logits of row {row} of a batch of {}",
                self.pending
            )));
        }
        let off = row
            .checked_mul(self.head_rows)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| bad("a logit row past the offsets"))?;
        stream.synchronize()?;
        let mut out = vec![0.0_f32; self.head_rows];
        self.logits.buffer().download_words(off, &mut out)?;
        Ok(out)
    }

    /// Verify a drafted tree's nodes (the anchor and its drafts, at most
    /// eight) at the engine's next positions: each row's greedy token, the
    /// decode step's for the node at its depth exactly (its convolutions
    /// and attention along its own ancestors, Phase 11's kernels). A chain
    /// in row order is a linear batch ([`Self::verify`]'s). Staged rounds
    /// only. The engine does not move until [`Self::commit_tree`].
    ///
    /// # Errors
    ///
    /// `Shape` for a tree on an engine without the Phase 11 kernels or with
    /// short convolutions of other than four taps, or with the synchronous
    /// copies; as [`Self::verify`].
    pub fn verify_tree(
        &mut self,
        e: &Inkling2CudaEngine,
        stream: &Stream,
        tree: &DraftTree,
        graph: bool,
    ) -> Result<Vec<u32>, Refusal> {
        if is_chain(tree) {
            return self.verify_inner(e, stream, tree.tokens(), graph, None, None);
        }
        if !self.staged {
            return Err(bad("a tree verification copies by the staging"));
        }
        if e.cfg.conv_taps != CONV_TAPS {
            return Err(bad(format!(
                "a tree over convolutions of {} taps (its layout's {CONV_TAPS})",
                e.cfg.conv_taps
            )));
        }
        let words = tree_words(&tree.layout());
        self.verify_inner(e, stream, tree.tokens(), graph, Some(&words), None)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the batch, its tree and its logits out"
    )]
    fn verify_inner(
        &mut self,
        e: &Inkling2CudaEngine,
        stream: &Stream,
        ids: &[u32],
        graph: bool,
        tree: Option<&[u32; TREE_WORDS]>,
        scores: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>, Refusal> {
        let n = ids.len();
        if n == 0 || n > MAX_BATCH_ROWS {
            return Err(bad(format!("a verification of {n} tokens")));
        }
        if self.pending > 0 {
            return Err(bad("a verification before the last one's commit"));
        }
        if ids.iter().any(|&t| t as usize >= e.cfg.vocab_size) {
            return Err(bad("a token past the vocabulary"));
        }
        let end = e.pos + n;
        if e.visits.iter().any(|v| v.window == 0 && end > v.capacity) {
            return Err(bad(format!("a batch to {end} past the global KV capacity")));
        }
        let Some((cur, _)) = &e.cursor else {
            return Err(bad("verification runs in the cursor mode only"));
        };
        let h = e.cfg.hidden;
        if !self.staged {
            stream.synchronize()?;
            if let (EmbedDev::Host(table), Some(rows)) = (&e.weights.embed, &self.rows) {
                let mut bits = vec![0_u16; MAX_BATCH_ROWS * h];
                for (i, &t) in ids.iter().enumerate() {
                    let t = t as usize;
                    let src = table
                        .get(t * h..(t + 1) * h)
                        .ok_or_else(|| bad("the host embedding is shorter than its vocabulary"))?;
                    bits[i * h..(i + 1) * h].copy_from_slice(src);
                }
                rows.write_bits(&bits)?;
            } else {
                let mut v = vec![0_u32; MAX_BATCH_ROWS];
                v[..n].copy_from_slice(ids);
                self.ids.write(&v)?;
            }
            cur.set(e.pos)?;
            self.launch_verify(e, stream, (n, false), graph)?;
            self.pending = n;
            let best = self.best_id.read_on(stream)?;
            if let Some(out) = scores {
                out.clear();
                out.extend_from_slice(&self.best_logit.read_on(stream)?[..n]);
            }
            return Ok(best[..n].to_vec());
        }
        // Every word staged before any copy is queued (a staging write waits
        // for the copies in flight).
        let host_rows = if let (EmbedDev::Host(table), Some(rows)) = (&e.weights.embed, &self.rows)
        {
            let mut bits = vec![0_u16; n * h];
            for (i, &t) in ids.iter().enumerate() {
                let t = t as usize;
                let src = table
                    .get(t * h..(t + 1) * h)
                    .ok_or_else(|| bad("the host embedding is shorter than its vocabulary"))?;
                bits[i * h..(i + 1) * h].copy_from_slice(src);
            }
            stage(&self.staging, ST_ROWS, &bits)?;
            Some(rows)
        } else {
            stage(&self.staging, ST_IDS, ids)?;
            None
        };
        let p = u32_of(e.pos)?;
        stage(&self.staging, ST_CUR, &[p, p + 1])?;
        if let Some(words) = tree {
            stage(&self.staging, ST_TREE, words)?;
        }
        match host_rows {
            Some(rows) => rows
                .bits()
                .upload_from(stream, (&self.staging, ST_ROWS), n * h)?,
            None => self.ids.upload_from(stream, (&self.staging, ST_IDS), n)?,
        }
        cur.words()
            .upload_from(stream, (&self.staging, ST_CUR), 2)?;
        if tree.is_some() {
            self.layout
                .upload_from(stream, (&self.staging, ST_TREE), TREE_WORDS)?;
        }
        if self.commit_timed {
            // The last commit has run (or runs first on this stream).
            self.timers[3].synchronize()?;
            self.device_ms.1 = self.timers[2].elapsed_ms(&self.timers[3])?;
            self.commit_timed = false;
        }
        self.timers[0].record_on(stream)?;
        self.launch_verify(e, stream, (n, tree.is_some()), graph)?;
        self.timers[1].record_on(stream)?;
        self.verified.record_on(stream)?;
        self.best_id
            .download_into(stream, (&self.staging, ST_BEST), n)?;
        if scores.is_some() {
            self.best_logit
                .download_into(stream, (&self.staging, ST_BEST_LOGIT), n)?;
        }
        self.pending = n;
        let best = staged(&self.staging, ST_BEST, n)?;
        if let Some(out) = scores {
            *out = staged(&self.staging, ST_BEST_LOGIT, n)?;
        }
        self.device_ms.0 = self.timers[0].elapsed_ms(&self.timers[1])?;
        Ok(best)
    }

    /// The last staged verification's device milliseconds (its launches,
    /// by events), and the last commit's read before it (its graph, while
    /// a drafter round ran beside it).
    #[must_use]
    pub const fn last_device_ms(&self) -> (f32, f32) {
        self.device_ms
    }

    /// The batch's launches: its size's graph (captured on first use) or
    /// eagerly.
    fn launch_verify(
        &mut self,
        e: &Inkling2CudaEngine,
        stream: &Stream,
        key: (usize, bool),
        graph: bool,
    ) -> Result<(), Refusal> {
        if graph {
            if !self.graphs.contains_key(&key) {
                let g = stream.capture(|s| self.record(e, s, key, &mut |_| Ok(())))?;
                self.graphs.insert(key, g);
            }
            self.graphs
                .get(&key)
                .ok_or_else(|| bad("a lost graph"))?
                .launch(stream)
        } else {
            self.record(e, stream, key, &mut |_| Ok(()))
        }
    }

    /// Keep a verified tree's accepted path ([`verify_tree`]'s commit of
    /// the last [`Self::verify_tree`]): the linear commit when the path is
    /// the batch's first rows, else the path's tap rows moved down to rows
    /// `0..` (then [`Self::verified`] recorded again, so a drafter round
    /// waiting on it reads them), and every visit's KV rows moved down to
    /// contiguous positions and its convolution states set from the path
    /// ([`TreeCommit::conv_tail`]), by one captured graph.
    ///
    /// [`verify_tree`]: super::super::super::super::tree::verify_tree
    ///
    /// # Errors
    ///
    /// `Shape` for a path past the batch or no batch, a tree on an engine
    /// without the Phase 11 kernels, or the synchronous copies; as the
    /// launches.
    pub fn commit_tree(
        &mut self,
        e: &mut Inkling2CudaEngine,
        stream: &Stream,
        c: &TreeCommit,
    ) -> Result<(), Refusal> {
        let m = c.kept();
        if m == 0 || m > self.pending || c.accepted_rows.iter().any(|&r| r >= self.pending) {
            return Err(bad(format!(
                "a commit of rows {:?} of a batch of {}",
                c.accepted_rows, self.pending
            )));
        }
        if is_prefix(c) {
            return self.commit(e, stream, m);
        }
        if !self.staged {
            return Err(bad("a tree commit copies by the staging"));
        }
        let k11 = e
            .kernels
            .k11
            .as_ref()
            .ok_or_else(|| bad("a tree commit needs the Phase 11 kernels"))?;
        let p = e
            .prefill
            .as_ref()
            .ok_or_else(|| bad("an engine without the batched prefill"))?;
        stage(&self.staging, ST_MOVES, &move_words(e.pos, c)?)?;
        stage(&self.staging, ST_TAIL, &tail_words(c))?;
        self.moves
            .upload_from(stream, (&self.staging, ST_MOVES), MOVE_WORDS)?;
        self.tail
            .upload_from(stream, (&self.staging, ST_TAIL), STATE_TAPS)?;
        // The taps first (every arena row of each kept token, and its final
        // hidden row): the drafter's next round waits for these alone.
        let h = e.cfg.hidden;
        k11.rows_relocate(stream, (&p.arena, p.arena_len, 0, p.arena_len), &self.moves)?;
        k11.rows_relocate(stream, (&p.ffn_h, h, 0, h), &self.moves)?;
        self.verified.record_on(stream)?;
        if self.tree_commit.is_none() {
            let g = stream.capture(|s| self.record_tree_commit(e, s))?;
            self.tree_commit = Some(g);
        }
        self.timers[2].record_on(stream)?;
        self.tree_commit
            .as_ref()
            .ok_or_else(|| bad("a lost graph"))?
            .launch(stream)?;
        self.timers[3].record_on(stream)?;
        self.commit_timed = true;
        e.pos += m;
        self.pending = 0;
        Ok(())
    }

    /// Queue a verified tree's commit (its moves and tail in `self.moves`
    /// and `self.tail`): every visit's KV rows moved down, then its four
    /// convolution states set from the accepted path's own rows.
    fn record_tree_commit(&self, e: &Inkling2CudaEngine, stream: &Stream) -> Result<(), Refusal> {
        let k11 = e
            .kernels
            .k11
            .as_ref()
            .ok_or_else(|| bad("a tree commit needs the Phase 11 kernels"))?;
        if self.fast_kernels(e).is_none() {
            return Err(bad("a tree commit reads Phase 8's own rows"));
        }
        let p = e
            .prefill
            .as_ref()
            .ok_or_else(|| bad("an engine without the batched prefill"))?;
        let (h, kvw, pw) = (e.cfg.hidden, e.cfg.num_kv_heads * HEAD_DIM, p.proj_ts);
        for ((op, vs), own) in e.sched.visits.iter().zip(&e.visits).zip(&self.rows8) {
            let LayerForm::Turbo(td) = &e.weights.layers[op.visit.layer].form else {
                return Err(bad("separate (Phase 4) weights run Phase 5's step"));
            };
            k11.kv_relocate(stream, vs.cache.as_ref(), &self.moves)?;
            let o = td.offsets;
            let rows = |src, src_ts, src_off, state, width| ConvRows {
                src,
                src_ts,
                src_off,
                state,
                width,
            };
            k11.conv_commit_tree4(
                stream,
                [
                    rows(&own.proj, pw, o[SLOT_K], &vs.k_state, kvw),
                    rows(&own.proj, pw, o[SLOT_V], &vs.v_state, kvw),
                    rows(&own.y, h, 0, &vs.attn_state, h),
                    rows(&own.ysum, h, 0, &vs.ffn_state, h),
                ],
                (e.cfg.conv_taps, MAX_BATCH_ROWS),
                &self.tail,
            )?;
        }
        Ok(())
    }

    /// Whether the verification runs trees on `e`: the Phase 11 kernels,
    /// Phase 8's experts and Phase 10's attention chosen, four-tap
    /// convolutions, and the staged copies.
    #[must_use]
    pub fn runs_trees(&self, e: &Inkling2CudaEngine) -> bool {
        e.kernels.k11.is_some()
            && self.fast_kernels(e).is_some()
            && self.p10(e).is_some()
            && e.cfg.conv_taps == CONV_TAPS
            && self.staged
    }

    /// The event recorded right after the last verification's launches
    /// (before its commit): [`super::super::super::dspark::DsparkDrafter::round_after`]
    /// waits on it.
    #[must_use]
    pub const fn verified(&self) -> &Event {
        &self.verified
    }

    /// Copy a round's words by pinned staging on the stream (`true`, the
    /// default) or by Phase 7's synchronous uploads and reads (`false`).
    pub const fn use_staging(&mut self, on: bool) {
        self.staged = on;
    }

    /// Keep the last verified batch's first `m` tokens: every convolution
    /// state as `m` decode steps would leave it, and the engine `m`
    /// positions on (the rest of the batch's KV rows are past the position
    /// and overwritten before any step attends them).
    ///
    /// # Errors
    ///
    /// `Shape` for `m` of 0 or past the batch, or no batch; as the launches.
    pub fn commit(
        &mut self,
        e: &mut Inkling2CudaEngine,
        stream: &Stream,
        m: usize,
    ) -> Result<(), Refusal> {
        if m == 0 || m > self.pending {
            return Err(bad(format!(
                "a commit of {m} tokens of a batch of {}",
                self.pending
            )));
        }
        if self.staged {
            stage(&self.staging, ST_ACC, &[u32_of(m)?])?;
            self.accepted
                .upload_from(stream, (&self.staging, ST_ACC), 1)?;
        } else {
            stream.synchronize()?;
            self.accepted.write(&[u32_of(m)?])?;
        }
        if self.commit.is_none() {
            let g = stream.capture(|s| self.record_commit(e, s))?;
            self.commit = Some(g);
        }
        if self.staged {
            self.timers[2].record_on(stream)?;
        }
        self.commit
            .as_ref()
            .ok_or_else(|| bad("a lost graph"))?
            .launch(stream)?;
        if self.staged {
            self.timers[3].record_on(stream)?;
            self.commit_timed = true;
        }
        e.pos += m;
        self.pending = 0;
        Ok(())
    }

    /// The last verified batch's taps (its arenas at `rows` and final normed
    /// hidden rows), for a drafter's flush of its accepted rows.
    #[must_use]
    pub fn taps<'a>(&self, e: &'a Inkling2CudaEngine, rows: [usize; 3]) -> Option<TapSource<'a>> {
        e.prefill.as_ref().map(|p| TapSource {
            arena: &p.arena,
            a_ts: p.arena_len,
            rows,
            hid: &p.ffn_h,
            hid_ts: e.cfg.hidden,
            hid_off: 0,
        })
    }

    /// The last verified batch's logit rows (`[8, head rows]`, soft-capped),
    /// read after a sync (for tests).
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::read_on`].
    pub fn logits(&self, stream: &Stream) -> Result<Vec<f32>, Refusal> {
        self.logits.read_on(stream)
    }

    /// A verification's device milliseconds by stage (summed over the
    /// visits): `ids` at the engine's next positions, eagerly, an event at
    /// every stage change. Nothing moves (as an uncommitted verification
    /// discarded).
    ///
    /// # Errors
    ///
    /// As [`Self::verify`] and the events.
    pub fn profile(
        &mut self,
        ctx: &Context,
        e: &Inkling2CudaEngine,
        stream: &Stream,
        ids: &[u32],
    ) -> Result<Vec<(&'static str, f64)>, Refusal> {
        self.verify(e, stream, ids, false)?;
        self.pending = 0;
        let mut marks: Vec<(&'static str, Event)> = Vec::new();
        self.record(e, stream, (ids.len(), false), &mut |stage| {
            let ev = ctx.event()?;
            ev.record_on(stream)?;
            marks.push((stage, ev));
            Ok(())
        })?;
        stream.synchronize()?;
        let mut out: Vec<(&'static str, f64)> = Vec::new();
        for pair in marks.windows(2) {
            let ms = f64::from(pair[0].1.elapsed_ms(&pair[1].1)?);
            match out.iter_mut().find(|(s, _)| *s == pair[0].0) {
                Some((_, acc)) => *acc += ms,
                None => out.push((pair[0].0, ms)),
            }
        }
        Ok(out)
    }

    /// A verification graph's mean device milliseconds: `ids` at the
    /// engine's next positions, its graph (captured on first use) replayed
    /// `reps` times between two events. Nothing moves.
    ///
    /// # Errors
    ///
    /// As [`Self::verify`] and the events.
    pub fn time_graph(
        &mut self,
        ctx: &Context,
        e: &Inkling2CudaEngine,
        stream: &Stream,
        ids: &[u32],
        reps: usize,
    ) -> Result<f64, Refusal> {
        self.verify(e, stream, ids, true)?;
        self.pending = 0;
        let g = self
            .graphs
            .get(&(ids.len(), false))
            .ok_or_else(|| bad("a lost graph"))?;
        let (a, b) = (ctx.event()?, ctx.event()?);
        a.record_on(stream)?;
        for _ in 0..reps {
            g.launch(stream)?;
        }
        b.record_on(stream)?;
        b.synchronize()?;
        Ok(f64::from(a.elapsed_ms(&b)?) / reps.max(1) as f64)
    }

    /// Drop the captured graphs (after the engine's buffers are replaced).
    pub fn drop_graphs(&mut self) {
        self.graphs.clear();
        self.commit = None;
        self.tree_commit = None;
    }

    /// Forget an uncommitted batch (its KV rows are past the position, its
    /// states unmoved), as after [`Inkling2CudaEngine::reset`].
    pub const fn discard(&mut self) {
        self.pending = 0;
    }
}

#[cfg(test)]
#[path = "tests_engine7.rs"]
mod tests;
