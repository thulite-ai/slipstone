//! `slipstone serve` and `slipstone check`: the turbo engine (with the
//! `dspark` drafter when given) behind the loopback Responses server, and
//! the live check that talks to it.
//!
//! `serve --checkpoint <dir> [--draft-gguf <gguf>] [--draft-len N] --alias
//! <alias> [--listen 127.0.0.1:8080] [--ctx-size 262144]
//! [--max-output-tokens 16384] [--prefill 256] [--ram-cache-slots 16]
//! [--ram-cache-mib 2048] [--mmproj <gguf>] [--stdin-shutdown]` loads the
//! model once, keeps each prompt's end state in a host-memory pool
//! ([`RamPrefixPool`]: none on the device), captures its graphs by one
//! warm-up answer, then
//! serves until stdin ends (with `--stdin-shutdown`) and reports the
//! device allocations left after the teardown (none, to pass). A request
//! with a JSON schema decodes under the schema's guide: with the drafter,
//! speculatively ([`speculate_guided_from`]: a verified round's greedy
//! tokens taken while the guide allows them, one row's logits read back
//! where it does not), else a step at a time (a step's logits read back
//! only when its greedy token is not the guide's); each pick
//! [`select_constrained_token_fast`] over a [`VocabIndex`] built once at
//! load, the tokens [`AnswerGuide::pick`]'s over every step's logits
//! exactly (`--structured reference` decodes that way, `--structured ab`
//! both, cold, and compares them); every other greedy request takes the
//! speculative path unchanged. A request that samples (a temperature over
//! zero, a cut or seed that implies one) or sets a penalty decodes a step at
//! a time from each step's logits instead ([`Cuda2::decode_sampled`]):
//! penalized, held to its schema's guide when it has one, and drawn at the
//! token's position under its seed ([`slipstone_engine::sampling`]). With
//! `--mmproj`, the vision tower's weights stay in host memory (streamed to
//! the device a block at a time per encode: [`VisionCuda`]); a request's
//! `input_image` parts are each encoded on the device, their rows widened
//! into the prompt at the image's marker and written over the embedded
//! rows by the prefill (their pool keys the image's digest, so a warm
//! prefix restores only over the same image).
//!
//! `check --bind <addr> --alias <alias> [--model <dir>] [--needle-tokens
//! 32768] [--check-vision] [--out <json>]` sends the live check's requests
//! (health, models, a text and reasoning answer, a structured answer under
//! a one-field reply schema and a multi-field one with thinking, a tool
//! call and its answer, with `--check-vision` a PNG and a JPEG
//! `input_image` answer and a refused image, a two-turn needle
//! conversation, an overlapping request) and checks every stream event by event.
#![forbid(unsafe_code)]
#![allow(
    clippy::single_match_else,
    clippy::many_single_char_names,
    reason = "a restore or a reset, a speculative or a plain decode; short names for one exchange's fetch and judge"
)]

use std::io::BufRead as _;
use std::net::{SocketAddr, TcpListener};
use std::rc::Rc;
use std::sync::mpsc;
use std::time::Instant;

use slipstone_engine::inkling2::engine::dspark::DsparkDrafter;
use slipstone_engine::inkling2::engine::speculate::{
    DraftLen, GuidedRecord, gpu_greedy_is_reference, pick_guided, prefill_flushed,
    prefill_flushed_with, speculate_from, speculate_guided_from,
};
use slipstone_engine::inkling2::engine::{ImageRows, Inkling2CudaEngine, StepOutput, Verifier};
use slipstone_engine::inkling2::ram_cache::{
    ImageDigestSpan, RamLayout, RamLimits, RamPoolError, RamPrefixPool,
};
use slipstone_engine::inkling2::schema::AnswerGuide;
#[cfg(doc)]
use slipstone_engine::inkling2::schema_fast::select_constrained_token_fast;
use slipstone_engine::inkling2::schema_fast::{SpeculativeGuide, VocabIndex};
use slipstone_engine::inkling2::serve::{
    self as wire, Control, Generated, Model, ServeConfig, StreamSinkEvent, check_stream, fetch,
};
use slipstone_engine::inkling2::vision::{
    DataUrlImage, MmprojWeights, PreprocessedImage, RgbImage, VisionSpec, adler32, crc32,
    decode_image, preprocess_image,
};
use slipstone_engine::inkling2::vision_cuda::VisionCuda;
use slipstone_engine::sampling::{
    History, Sampler, SamplingOptions, TokenLogprob, compute_token_logprob, sample_guided_scores,
};
use slipstone_text::api::ThinkBudgetFrame;
use slipstone_text::go_json::{self, Json};
use slipstone_text::think_budget::{ThinkBudgetConfig, new_think_budget_with};

use super::{
    Args, Context, Cuda, EngineKernels, GraphExec, Inkling2ArchConfig, Inkling2DeviceWeights,
    Refusal, Stream, Text, bad, draft_options, drafter, engine_at, filler, hex, load_text, mib,
    num, object, text,
};

/// Output tokens the check's text and tool answers may take (thinking at
/// low effort, then the answer).
const ANSWER_TOKENS: usize = 1 << 10;

/// The serve command's own settings.
#[derive(Clone, Debug)]
pub(crate) struct ServeOpts {
    pub(crate) alias: String,
    pub(crate) listen: SocketAddr,
    pub(crate) max_output_tokens: usize,
    pub(crate) stdin_shutdown: bool,
    pub(crate) max_queue: usize,
    pub(crate) queue_timeout: std::time::Duration,
    pub(crate) max_sessions: usize,
    pub(crate) soft_reset_watermark: usize,
    pub(crate) soft_reset_keep_tail: usize,
    pub(crate) prefix_timing_floor_ms: u64,
    /// The host-memory prefix pool's caps ([`RamLimits`]).
    pub(crate) ram: RamLimits,
    /// The vision tower's `mmproj` GGUF: images taken when given.
    pub(crate) mmproj: Option<std::path::PathBuf>,
    /// How a structured answer decodes.
    pub(crate) structured: Structured,
    /// Server-side thinking-token cap.
    pub(crate) think_budget: ThinkBudgetConfig,
    /// The bearer key every route but `/health` requires, when set.
    pub(crate) api_key: Option<String>,
    /// Optional `x402` v2 seller middleware (off by default).
    pub(crate) x402: Option<slipstone_engine::x402::X402Config>,
    /// Optional co-hosted `EmbeddingGemma-2` text embedding model (`/v1/embeddings`).
    pub(crate) embed: Option<crate::embed_cli::EmbedCoHostOpts>,
}

/// How a structured (JSON schema) answer decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Structured {
    /// Speculatively with the drafter (else a step at a time), logits read
    /// back only where the guide needs them: the default.
    Fast,
    /// A step at a time, every step's logits read back and
    /// [`AnswerGuide::pick`] over them: the reference.
    Reference,
    /// The reference, then the fast path, both cold, their tokens compared
    /// and timed (the fast one's streamed).
    Ab,
}

impl Structured {
    /// The flag's value.
    pub(crate) fn parse(v: &str) -> Result<Structured, String> {
        match v {
            "fast" => Ok(Structured::Fast),
            "reference" => Ok(Structured::Reference),
            "ab" => Ok(Structured::Ab),
            _ => Err(format!("--structured: fast, reference or ab, not {v:?}")),
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Structured::Fast => "fast",
            Structured::Reference => "reference",
            Structured::Ab => "ab",
        }
    }
}

/// A structured run's tokens and decode figures.
#[derive(Clone, Debug)]
struct Ran {
    generated: Generated,
    tokens: Vec<u32>,
    /// Logit rows read back and the picks (the reference: a row a token).
    record: GuidedRecord,
}

impl Ran {
    /// Tokens a second after the first (the first is the prefill's).
    fn tok_s(&self) -> f64 {
        let n = self.tokens.len().saturating_sub(1) as f64;
        if self.generated.decode_ms > 0.0 {
            1000.0 * n / self.generated.decode_ms
        } else {
            0.0
        }
    }
}

/// The structured answers' totals (the fast path's).
#[derive(Clone, Debug, Default)]
struct GuidedTotals {
    requests: usize,
    tokens: usize,
    reads: usize,
    decode_ms: f64,
    pick_ms_max: f64,
    forced: usize,
}

impl GuidedTotals {
    fn add(&mut self, r: &Ran) {
        self.requests += 1;
        self.tokens += r.record.decided;
        self.reads += r.record.reads;
        self.decode_ms += r.generated.decode_ms;
        self.pick_ms_max = self.pick_ms_max.max(r.record.pick_ms_max);
        self.forced += r.record.forced;
    }

    fn report(&self) -> String {
        let saved = if self.tokens == 0 {
            0.0
        } else {
            100.0 * (1.0 - self.reads as f64 / self.tokens as f64)
        };
        object(&[
            ("requests", self.requests.to_string()),
            ("tokens", self.tokens.to_string()),
            ("logit_reads", self.reads.to_string()),
            ("reads_saved_pct", num(saved)),
            ("decode_ms", num(self.decode_ms)),
            ("pick_ms_max", num(self.pick_ms_max)),
            ("forced_draft_tokens", self.forced.to_string()),
        ])
    }
}
/// The host checkpoints' copies: how many and their milliseconds.
#[derive(Clone, Copy, Debug, Default)]
struct CopyTimes {
    n: usize,
    total_ms: f64,
    max_ms: f64,
}

impl CopyTimes {
    fn add(&mut self, ms: f64) {
        self.n += 1;
        self.total_ms += ms;
        self.max_ms = self.max_ms.max(ms);
    }

    fn report(&self) -> String {
        let mean = if self.n == 0 {
            0.0
        } else {
            self.total_ms / self.n as f64
        };
        object(&[
            ("count", self.n.to_string()),
            ("mean_ms", num(mean)),
            ("max_ms", num(self.max_ms)),
        ])
    }
}

/// The speculative half: the drafter, the verifier and the drafter's tap
/// rows in the engine.
struct Spec {
    drafter: DsparkDrafter,
    verifier: Verifier,
    rows: [usize; 3],
    len: DraftLen,
}

/// The vision tower: its kernels, its weights (host memory) and the
/// image marker's token.
struct Vision<'a> {
    ctx: &'a Context,
    tower: VisionCuda,
    weights: MmprojWeights,
    marker: u32,
}

/// The images [`Model::expand_images`] encoded for the next prompt: the
/// prompt it returned, its pool keys, full 256-bit image digests, and the rows.
struct Pending {
    prompt: Vec<u32>,
    keys: Vec<u32>,
    digests: Vec<ImageDigestSpan>,
    images: Vec<ImageRows>,
}

/// An image row's pool key: outside the vocabulary (the top bit set), the
/// rest from the image's SHA-256 and the row, so a checkpoint over one
/// image's rows never matches another image's (all of an image's rows
/// would have to agree).
fn image_key(digest: &[u8; 32], row: usize) -> u32 {
    let word = digest
        .as_chunks::<4>()
        .0
        .get(row % 8)
        .copied()
        .map_or(0, u32::from_le_bytes);
    let row = u32::try_from(row).unwrap_or(u32::MAX);
    0x8000_0000 | ((word ^ row.wrapping_mul(0x9E37_79B9)) & 0x7FFF_FFFF)
}

/// The engine as the server's model: greedy (or speculative, the same
/// tokens) decoding, the warm prefix restored from checkpoints.
struct Cuda2<'a> {
    system_prefix_hint: Option<usize>,
    stream: &'a Stream,
    engine: Inkling2CudaEngine,
    graph: GraphExec,
    pgraph: Option<GraphExec>,
    spec: Option<Spec>,
    /// The warm prefixes' checkpoints, in host memory: none on the device.
    pool: RamPrefixPool,
    saves: CopyTimes,
    restores: CopyTimes,
    text: &'a Text,
    /// Each token's bytes (an end token's none), decoded once at load for
    /// the structured path.
    pieces: Vec<Vec<u8>>,
    /// The pieces arranged for the fast constrained pick.
    index: VocabIndex,
    structured: Structured,
    /// The A/B runs' records, in order.
    ab: Vec<String>,
    guided: GuidedTotals,
    vision: Option<Vision<'a>>,
    pending: Option<Pending>,
    encodes: CopyTimes,
    /// The sampling the next request sets ([`Model::set_sampling`]).
    sampling: SamplingOptions,
    /// Requests that drew without a seed of their own (each takes a fresh one).
    unseeded: u64,
    /// Per-request `logprobs` top-k capture (`None` disables logprobs readback).
    logprobs_top_k: Option<usize>,
    /// Exact generated token IDs emitted by the most recent generation.
    last_tokens: Vec<u32>,
    /// Cumulative speculative decoding stats reported on `GET /v1/stats`.
    spec_stats: wire::SpeculativeStats,
}

impl Cuda2<'_> {
    /// The prompt's rest prefilled as the plain path prefills it (the
    /// drafter's taps flushed as [`prefill_flushed`] flushes them), with
    /// the last position's logits: the structured path's first choice.
    fn prefill_logits(&mut self, rest: &[u32]) -> Result<StepOutput, Refusal> {
        let Some(s) = &mut self.spec else {
            return self
                .engine
                .prefill(self.stream, self.pgraph.as_ref(), rest, true);
        };
        s.verifier.discard();
        prefill_flushed_with(
            &mut self.engine,
            &mut s.drafter,
            self.stream,
            (self.pgraph.as_ref(), rest),
            s.rows,
            true,
        )
    }

    /// Take the longest warm prefix the pool holds for `prompt` (its host
    /// checkpoint uploaded into the engine and the drafter), else reset
    /// both: the prompt's position the prefill starts from.
    fn restore(&mut self, prompt: &[u32], digests: &[ImageDigestSpan]) -> Result<usize, Refusal> {
        let plan = self.pool.plan_restore_with_images(prompt, digests);
        if let Some(i) = plan.slot {
            let t = Instant::now();
            match self.pool.take_for_upload(i) {
                Ok(up) if up.drafter.is_some() == self.spec.is_some() => {
                    self.engine.upload_state(self.stream, up.engine, up.pos)?;
                    if let (Some(s), Some(d)) = (&mut self.spec, up.drafter) {
                        s.drafter.upload_state(self.stream, d, up.pos)?;
                    }
                    let ms = t.elapsed().as_secs_f64() * 1000.0;
                    self.restores.add(ms);
                    eprintln!(
                        "ram cache: restored {} tokens from host slot {i} in {ms:.1} ms",
                        up.pos
                    );
                    return Ok(up.pos);
                }
                Ok(_) => eprintln!("ram cache: slot {i} saved without the drafter: cold"),
                Err(e) => eprintln!("ram cache: slot {i} refused ({e}): cold"),
            }
            // The plan cut the live rows to the slot's position; nothing
            // was restored, so they are unknown.
            self.pool.invalidate_live();
        }
        self.engine.reset(self.stream)?;
        if let Some(s) = &mut self.spec {
            s.drafter.reset();
        }
        Ok(0)
    }

    /// Save the engine's (and the drafter's) state at the prompt's end into
    /// the pool, downloaded straight into a slot's host words.
    fn save(&mut self) -> Result<(), Refusal> {
        let t = Instant::now();
        let pos = self.engine.position();
        let (engine, stream) = (&self.engine, self.stream);
        let spec = self.spec.as_ref();
        let stored = self.pool.store_with(pos, spec.is_some(), |e, d| {
            let at = engine.download_state(stream, e)?;
            if let (Some(s), Some(d)) = (spec, d) {
                let dat = s.drafter.download_state(stream, d)?;
                if dat != at {
                    return Err(bad(format!("a drafter at {dat} beside an engine at {at}")));
                }
            }
            if at == pos {
                Ok(())
            } else {
                Err(bad(format!("an engine at {at}, not {pos}")))
            }
        });
        match stored {
            Ok(i) => {
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                self.saves.add(ms);
                eprintln!(
                    "ram cache: saved {pos} tokens into host slot {i} in {ms:.1} ms ({} slots, {:.0} MiB)",
                    self.pool.len(),
                    mib(self.pool.used_bytes())
                );
                Ok(())
            }
            // A copy that failed leaves the device in doubt: the request fails.
            Err(RamPoolError::Fill(e)) => Err(bad(format!("ram cache save: {e}"))),
            Err(e) => {
                eprintln!("ram cache: not saved at {pos}: {e}");
                Ok(())
            }
        }
    }

    /// Encode each image and widen its marker in `tokens` to its rows: the
    /// prompt, the images held for [`Self::run`].
    fn encode_images(
        &mut self,
        tokens: &[u32],
        images: &[DataUrlImage],
    ) -> Result<Vec<u32>, Refusal> {
        let v = self
            .vision
            .as_ref()
            .ok_or_else(|| bad("images are not supported by this engine (no --mmproj)"))?;
        let at: Vec<usize> = tokens
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| (t == v.marker).then_some(i))
            .collect();
        if at.len() != images.len() {
            return Err(bad(format!(
                "{} image markers in the prompt for {} images",
                at.len(),
                images.len()
            )));
        }
        let mut prompt = Vec::with_capacity(tokens.len());
        let mut keys = Vec::with_capacity(tokens.len());
        let mut digests = Vec::with_capacity(images.len());
        let mut rows = Vec::with_capacity(images.len());
        let mut last = 0;
        for (n, (&i, image)) in at.iter().zip(images).enumerate() {
            let vis = |e| bad(format!("image {n}: {e}"));
            let rgb = decode_image(image).map_err(vis)?;
            let pre = preprocess_image(v.weights.spec(), &rgb).map_err(vis)?;
            let need = VisionCuda::peak_bytes(&v.weights, pre.patch_count());
            let (free, _) = v.ctx.memory()?;
            if need > free {
                return Err(bad(format!(
                    "image {n}: its encode needs {} MiB of device memory, {} MiB free",
                    need >> 20,
                    free >> 20
                )));
            }
            let (out, st) = v.tower.encode(v.ctx, self.stream, &v.weights, &pre)?;
            self.encodes.add(st.total_ms);
            eprintln!(
                "vision: image {n} ({}x{} as {}x{}) to {} rows in {:.1} ms ({:.1} ms copying weights, {:.0} MiB peak)",
                rgb.width(),
                rgb.height(),
                pre.width(),
                pre.height(),
                st.tokens,
                st.total_ms,
                st.upload_ms,
                mib(st.scratch_bytes)
            );
            let text = tokens.get(last..i).unwrap_or_default();
            prompt.extend_from_slice(text);
            keys.extend_from_slice(text);
            let start = prompt.len();
            rows.push(ImageRows {
                start,
                rows: out,
                count: st.tokens,
            });
            let digest = slipstone_engine::sha256::sha256(&image.bytes);
            digests.push(ImageDigestSpan {
                start,
                count: st.tokens,
                digest,
            });
            prompt.extend(std::iter::repeat_n(v.marker, st.tokens));
            keys.extend((0..st.tokens).map(|j| image_key(&digest, j)));
            last = i + 1;
        }
        let text = tokens.get(last..).unwrap_or_default();
        prompt.extend_from_slice(text);
        keys.extend_from_slice(text);
        self.pending = Some(Pending {
            prompt: prompt.clone(),
            keys,
            digests,
            images: rows,
        });
        Ok(prompt)
    }

    /// Prefill the prompt's `rest`: the greedy token after it, and with
    /// `structured` the last position's logits.
    fn prefill_rest(&mut self, rest: &[u32], structured: bool) -> Result<(u32, Vec<f32>), Refusal> {
        // The structured path needs the last position's logits; the plain
        // paths, its greedy token only.
        if structured {
            let out = self.prefill_logits(rest)?;
            return Ok((out.token, out.logits));
        }
        let token = match &mut self.spec {
            Some(s) => {
                s.verifier.discard();
                prefill_flushed(
                    &mut self.engine,
                    &mut s.drafter,
                    self.stream,
                    (self.pgraph.as_ref(), rest),
                    s.rows,
                )?
            }
            None => {
                self.engine
                    .prefill(self.stream, self.pgraph.as_ref(), rest, false)?
                    .token
            }
        };
        Ok((token, Vec::new()))
    }

    #[allow(clippy::too_many_lines, reason = "the four decode paths in order")]
    fn decode_segment(
        &mut self,
        anchor: u32,
        first_logits: &[f32],
        limit: usize,
        (mut guide, mode): (Option<&mut AnswerGuide>, Structured),
        record: &mut GuidedRecord,
        each: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Result<(), Refusal> {
        let tokenizer = &self.text.tokenizer;
        let eos = |t: u32| tokenizer.is_eos(t as i32);
        match (&mut guide, &mut self.spec) {
            (Some(g), _) if mode == Structured::Reference => {
                let mut logits = first_logits.to_vec();
                let mut n = 0;
                loop {
                    let tok = g
                        .pick(&logits, &self.pieces, eos)
                        .ok_or_else(|| bad("no token the schema allows"))?;
                    n += 1;
                    record.decided += 1;
                    record.reads += 1;
                    if !each(&[tok]) || eos(tok) || n >= limit {
                        break;
                    }
                    logits = self
                        .engine
                        .step_persistent(self.stream, &self.graph, tok, true)?
                        .logits;
                }
            }
            (Some(g), Some(s)) => {
                let mut sg = SpeculativeGuide::new((**g).clone());
                let (_, rec) = speculate_guided_from(
                    (&mut self.engine, &mut s.drafter, &mut s.verifier),
                    self.stream,
                    &self.graph,
                    first_logits,
                    (limit, s.len),
                    (&mut sg, &self.index),
                    &eos,
                    each,
                )?;
                record.decided += rec.decided;
                record.reads += rec.reads;
                record.read_ms += rec.read_ms;
                record.pick_ms_max = record.pick_ms_max.max(rec.pick_ms_max);
                record.forced += rec.forced;
                record.cut_rounds += rec.cut_rounds;
                **g = sg.into_guide();
            }
            (Some(g), None) => {
                let mut sg = SpeculativeGuide::new((**g).clone());
                record.reads += 1;
                let mut tok = pick_guided(&mut sg, &self.index, first_logits, record)?;
                let mut n = 0;
                loop {
                    n += 1;
                    if !each(&[tok]) || eos(tok) || n >= limit {
                        break;
                    }
                    let out = self
                        .engine
                        .step_persistent(self.stream, &self.graph, tok, false)?;
                    tok = if gpu_greedy_is_reference(out.logit) && sg.take(out.token, &self.index) {
                        record.decided += 1;
                        out.token
                    } else {
                        let r = Instant::now();
                        let logits = self.engine.last_logits(self.stream)?;
                        record.reads += 1;
                        record.read_ms += 1000.0 * r.elapsed().as_secs_f64();
                        pick_guided(&mut sg, &self.index, &logits, record)?
                    };
                }
                **g = sg.into_guide();
            }
            (None, Some(s)) => {
                let acc = speculate_from(
                    (&mut self.engine, &mut s.drafter, &mut s.verifier),
                    self.stream,
                    &self.graph,
                    anchor,
                    (limit, s.len),
                    &eos,
                    each,
                )?;
                self.spec_stats.drafted = self
                    .spec_stats
                    .drafted
                    .saturating_add(u64::try_from(acc.drafted).unwrap_or(u64::MAX));
                self.spec_stats.accepted = self
                    .spec_stats
                    .accepted
                    .saturating_add(u64::try_from(acc.accepted).unwrap_or(u64::MAX));
                self.spec_stats.rounds = self
                    .spec_stats
                    .rounds
                    .saturating_add(u64::try_from(acc.rounds).unwrap_or(u64::MAX));
            }
            (None, None) => {
                let mut tok = anchor;
                let mut n = 0;
                loop {
                    n += 1;
                    if !each(&[tok]) || eos(tok) || n >= limit {
                        break;
                    }
                    tok = self
                        .engine
                        .step_persistent(self.stream, &self.graph, tok, false)?
                        .token;
                }
            }
        }
        Ok(())
    }

    /// Decode up to `limit` tokens drawn on the host under `sampler`, from
    /// `first_logits` (the prompt's last position): each step's logits
    /// (soft-capped, as the greedy path ranks them) penalized by `history`,
    /// held to `guide` when given, and drawn at the token's absolute position
    /// under the request's seed; then one plain step a token, logits read
    /// back (a drafter's rounds propose greedy tokens, so they sit out).
    /// When `logprobs_top_k` is `Some(k)`, computes exact `f64` per-token
    /// log-probabilities over the step's raw logits for each non-EOS token.
    fn decode_sampled(
        &mut self,
        first_logits: &[f32],
        limit: usize,
        (mut guide, sampler, mut history, logprobs_top_k): (
            Option<&mut AnswerGuide>,
            &Sampler,
            History,
            Option<usize>,
        ),
        each: &mut dyn FnMut(u32, Option<&TokenLogprob>) -> bool,
    ) -> Result<(), Refusal> {
        let tokenizer = &self.text.tokenizer;
        let eos = |t: u32| tokenizer.is_eos(t as i32);
        let mut logits = first_logits.to_vec();
        let mut n = 0;
        loop {
            let scores = history.penalize(sampler, &logits);
            let pos = self.engine.position() as u64;
            let tok = match guide.as_deref_mut() {
                Some(g) => sample_guided_scores(g, &scores, &self.pieces, eos, sampler, pos)
                    .ok_or_else(|| bad("no token the schema allows"))?,
                None => sampler.pick_scores(&scores, pos),
            };
            let lp = logprobs_top_k.filter(|_| !eos(tok)).map(|top_k| {
                compute_token_logprob(&logits, tok, top_k, |id| {
                    tokenizer.decode_bytes(&[id.cast_signed()])
                })
            });
            history.push(tok);
            n += 1;
            if !each(tok, lp.as_ref()) || eos(tok) || n >= limit {
                break;
            }
            logits = self
                .engine
                .step_persistent(self.stream, &self.graph, tok, true)?
                .logits;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_lines,
        reason = "the prefill, then one or two decode segments with optional thinking-cap close"
    )]
    fn run(
        &mut self,
        prompt: &[u32],
        max: usize,
        (mut guide, mode, sampled, logprobs_top_k): (
            Option<&mut AnswerGuide>,
            Structured,
            Option<Sampler>,
            Option<usize>,
        ),
        think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        emit: &mut dyn FnMut(StreamSinkEvent<'_>) -> bool,
    ) -> Result<Ran, Refusal> {
        let t0 = Instant::now();
        // The images encoded for this prompt (none for any other).
        let (keys, digests, images) = match self.pending.take() {
            Some(p) if p.prompt == prompt => (p.keys, p.digests, p.images),
            Some(_) => return Err(bad("images encoded for another prompt")),
            None => (prompt.to_vec(), Vec::new(), Vec::new()),
        };
        let from = self.restore(&keys, &digests)?;
        // An image the restored prefix holds whole is not written again.
        let images: Vec<ImageRows> = images
            .into_iter()
            .filter(|i| i.start + i.count > from)
            .collect();
        if !images.is_empty() {
            let kernels = self
                .vision
                .as_ref()
                .ok_or_else(|| bad("images without the vision tower"))?
                .tower
                .shared_kernels();
            self.engine.set_images(kernels, images)?;
        }
        // A guided, drawn, or logprobs decode starts from the prompt's last logits.
        let with_logits = guide.is_some() || sampled.is_some() || logprobs_top_k.is_some();
        let prefilled = (|| {
            let mut start = from;
            if let Some(end) = self.system_prefix_hint
                && end > start
                && end < prompt.len()
                && self.pool.limits().max_slots > 1
            {
                self.prefill_rest(&prompt[start..end], false)?;
                self.pool.record_prefill_with_images(&keys[..end], &digests);
                self.save()?;
                start = end;
            }
            self.prefill_rest(&prompt[start..], with_logits)
        })();
        let cleared = self.engine.clear_images(self.stream);
        let (anchor, first_logits) = prefilled?;
        cleared?;
        self.pool.record_prefill_with_images(&keys, &digests);
        self.save()?;
        let first_token_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let tokenizer = &self.text.tokenizer;
        let mut budget = think.and_then(|(frame, cfg)| {
            new_think_budget_with(cfg, Some(frame), Some(tokenizer), max as i64, max as i64)
        });
        let phase1_limit = budget
            .as_ref()
            .and_then(|b| usize::try_from(b.max_think()).ok())
            .filter(|&m| m > 0 && m < max)
            .unwrap_or(max);
        let mut generated: Vec<u32> = Vec::new();
        let mut record = GuidedRecord::default();
        let mut alive = true;
        {
            let mut emit_tok = |t: u32, lp: Option<&TokenLogprob>| -> bool {
                generated.push(t);
                if let Some(b) = &mut budget {
                    b.observe(t as i32);
                }
                let (piece, is_special) = if tokenizer.is_eos(t as i32) {
                    (Vec::new(), false)
                } else {
                    let p = tokenizer.decode_bytes(&[t as i32]);
                    let s = !p.is_empty() && tokenizer.is_special_id(t as i32);
                    (p, s)
                };
                alive &= match lp {
                    Some(record) => emit(StreamSinkEvent::TokenLogprob(
                        &piece,
                        Some(is_special),
                        record,
                    )),
                    None => emit(StreamSinkEvent::Token(&piece, Some(is_special))),
                };
                alive
            };
            match &sampled {
                Some(s) => self.decode_sampled(
                    &first_logits,
                    phase1_limit,
                    (
                        guide.as_deref_mut(),
                        s,
                        History::new(prompt, &[]),
                        logprobs_top_k,
                    ),
                    &mut emit_tok,
                )?,
                None => {
                    let mut each = |toks: &[u32]| -> bool {
                        for &t in toks {
                            if !emit_tok(t, None) {
                                return false;
                            }
                        }
                        true
                    };
                    self.decode_segment(
                        anchor,
                        &first_logits,
                        phase1_limit,
                        (guide.as_deref_mut(), mode),
                        &mut record,
                        &mut each,
                    )?;
                }
            }
        }
        let ended_eos = generated
            .last()
            .is_some_and(|&t| tokenizer.is_eos(t as i32));
        if alive && !ended_eos && generated.len() < max {
            let fed = self
                .engine
                .position()
                .saturating_sub(prompt.len())
                .min(generated.len());
            if let Some(b) = &budget
                && b.active()
            {
                let mut close_ids: Vec<u32> = b
                    .close_tokens()
                    .iter()
                    .filter_map(|&id| u32::try_from(id).ok())
                    .collect();
                if let Some(g) = guide.as_deref_mut() {
                    let mut probe = SpeculativeGuide::new(g.clone());
                    if close_ids.iter().all(|&tok| probe.take(tok, &self.index)) {
                        *g = probe.into_guide();
                    } else {
                        close_ids.clear();
                    }
                }
                if !close_ids.is_empty() {
                    eprintln!(
                        "think budget cap fired at {} tokens: injecting {} close tokens ({} remaining)",
                        generated.len(),
                        close_ids.len(),
                        max.saturating_sub(generated.len() + close_ids.len())
                    );
                    for &tok in &close_ids {
                        if generated.len() >= max {
                            break;
                        }
                        generated.push(tok);
                        let piece = tokenizer.decode_bytes(&[tok as i32]);
                        let is_special = !piece.is_empty() && tokenizer.is_special_id(tok as i32);
                        alive &= emit(StreamSinkEvent::Token(&piece, Some(is_special)));
                        if !alive {
                            break;
                        }
                    }
                }
            }
            let tail_tokens = generated.get(fed..).unwrap_or_default().to_vec();
            let rem = max.saturating_sub(generated.len());
            if alive && rem > 0 && !tail_tokens.is_empty() {
                // A drawn first segment ran the engine alone, a token at
                // a time: the drafter still stands at the prompt's end, so
                // the tail goes through the engine alone too (a flushed
                // prefill needs the two level), and the drawn second segment
                // never asks the drafter. The pool's checkpoint was saved at
                // the prompt's end, before either segment, with the two level.
                let (anchor2, logits2) = if sampled.is_some() {
                    let out = self.engine.prefill(
                        self.stream,
                        self.pgraph.as_ref(),
                        &tail_tokens,
                        true,
                    )?;
                    (out.token, out.logits)
                } else {
                    self.prefill_rest(&tail_tokens, with_logits)?
                };
                let history = History::new(prompt, &generated);
                let mut emit_tok2 = |t: u32, lp: Option<&TokenLogprob>| -> bool {
                    generated.push(t);
                    let (piece, is_special) = if tokenizer.is_eos(t as i32) {
                        (Vec::new(), false)
                    } else {
                        let p = tokenizer.decode_bytes(&[t as i32]);
                        let s = !p.is_empty() && tokenizer.is_special_id(t as i32);
                        (p, s)
                    };
                    alive &= match lp {
                        Some(record) => emit(StreamSinkEvent::TokenLogprob(
                            &piece,
                            Some(is_special),
                            record,
                        )),
                        None => emit(StreamSinkEvent::Token(&piece, Some(is_special))),
                    };
                    alive
                };
                match &sampled {
                    Some(s) => {
                        self.decode_sampled(
                            &logits2,
                            rem,
                            (guide, s, history, logprobs_top_k),
                            &mut emit_tok2,
                        )?;
                    }
                    None => {
                        let mut each2 = |toks: &[u32]| -> bool {
                            for &t in toks {
                                if !emit_tok2(t, None) {
                                    return false;
                                }
                            }
                            true
                        };
                        self.decode_segment(
                            anchor2,
                            &logits2,
                            rem,
                            (guide, mode),
                            &mut record,
                            &mut each2,
                        )?;
                    }
                }
            }
        }
        // The rows past the prompt hold the tokens the engine stepped.
        let fed = self.engine.position().saturating_sub(prompt.len());
        self.pool.record_stepped(
            generated
                .get(..fed.min(generated.len()))
                .unwrap_or_default(),
        );
        Ok(Ran {
            generated: Generated {
                cached_tokens: from,
                first_token_ms,
                tokens: generated.len(),
                decode_ms: t1.elapsed().as_secs_f64() * 1000.0,
                ended: generated
                    .last()
                    .is_some_and(|&t| tokenizer.is_eos(t as i32)),
            },
            tokens: generated,
            record,
        })
    }

    /// A structured answer both ways, each cold (the pool's live rows
    /// forgotten first, so neither restores the other's rows): the
    /// reference unstreamed, then the fast path streamed to `emit`; their
    /// tokens compared and their figures recorded.
    fn ab(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: &mut AnswerGuide,
        think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        emit: &mut dyn FnMut(StreamSinkEvent<'_>) -> bool,
    ) -> Result<(Generated, Vec<u32>), Refusal> {
        let mut reference = guide.clone();
        self.pool.invalidate_live();
        let a = self.run(
            prompt,
            max,
            (Some(&mut reference), Structured::Reference, None, None),
            think,
            &mut |_| true,
        )?;
        self.pool.invalidate_live();
        let b = self.run(
            prompt,
            max,
            (Some(guide), Structured::Fast, None, None),
            think,
            emit,
        )?;
        self.guided.add(&b);
        let equal = a.tokens == b.tokens;
        let first_diff = a
            .tokens
            .iter()
            .zip(&b.tokens)
            .take_while(|(x, y)| x == y)
            .count();
        let tokenizer = &self.text.tokenizer;
        let shown = |t: &[u32]| {
            let ids: Vec<i32> = t.iter().map(|&i| i32::try_from(i).unwrap_or(-1)).collect();
            String::from_utf8_lossy(&tokenizer.decode_bytes(&ids)).into_owned()
        };
        let row = object(&[
            ("equal", equal.to_string()),
            ("reference_tokens", a.tokens.len().to_string()),
            ("fast_tokens", b.tokens.len().to_string()),
            ("first_difference", first_diff.to_string()),
            ("reference_tok_s", num(a.tok_s())),
            ("fast_tok_s", num(b.tok_s())),
            ("speedup", num(b.tok_s() / a.tok_s().max(f64::MIN_POSITIVE))),
            ("reference_decode_ms", num(a.generated.decode_ms)),
            ("fast_decode_ms", num(b.generated.decode_ms)),
            ("reference_logit_reads", a.record.reads.to_string()),
            ("fast_logit_reads", b.record.reads.to_string()),
            ("reads_saved_pct", num(100.0 * b.record.saved())),
            ("fast_read_ms", num(b.record.read_ms)),
            ("fast_pick_ms_max", num(b.record.pick_ms_max)),
            (
                "fast_pick_ms_mean",
                num(b.record.pick_ms / b.record.reads.max(1) as f64),
            ),
            ("forced_draft_tokens", b.record.forced.to_string()),
            ("cut_rounds", b.record.cut_rounds.to_string()),
            ("text", text(&shown(&b.tokens))),
        ]);
        eprintln!(
            "structured a/b: {} and {} tokens, equal {equal} (first difference at {first_diff}); reference {:.1} tok/s, {} reads; fast {:.1} tok/s, {} reads ({:.1}% saved), pick max {:.3} ms",
            a.tokens.len(),
            b.tokens.len(),
            a.tok_s(),
            a.record.reads,
            b.tok_s(),
            b.record.reads,
            100.0 * b.record.saved(),
            b.record.pick_ms_max
        );
        if !equal {
            eprintln!(
                "structured a/b: reference {:?}\nstructured a/b: fast      {:?}",
                shown(&a.tokens),
                shown(&b.tokens)
            );
        }
        self.ab.push(row);
        Ok((b.generated, b.tokens))
    }
}

impl Model for Cuda2<'_> {
    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        let t = &self.text.tokenizer;
        t.encode(text, t.add_bos())
            .into_iter()
            .map(|i| u32::try_from(i).map_err(|_| format!("token {i}")))
            .collect()
    }

    fn tokenize_turn(&self, turn: &wire::Turn, _rendered: &str) -> Result<Vec<u32>, String> {
        let segments = turn.render_segments().map_err(|e| e.message)?;
        let t = &self.text.tokenizer;
        t.encode_segments(&segments, t.add_bos())
            .into_iter()
            .map(|i| u32::try_from(i).map_err(|_| format!("token {i}")))
            .collect()
    }

    fn system_prefix_len(&self, turn: &wire::Turn, prompt_tokens: &[u32]) -> Option<usize> {
        wire::inkling_system_prefix_len_segments(turn, prompt_tokens, |segments| {
            let t = &self.text.tokenizer;
            t.encode_segments(segments, t.add_bos())
                .into_iter()
                .map(|i| u32::try_from(i).map_err(|_| format!("token {i}")))
                .collect()
        })
    }

    fn session_prefix_len(&self, turn: &wire::Turn, prompt_tokens: &[u32]) -> Option<usize> {
        wire::inkling_session_prefix_len_segments(turn, prompt_tokens, |segments| {
            let t = &self.text.tokenizer;
            t.encode_segments(segments, t.add_bos())
                .into_iter()
                .map(|i| u32::try_from(i).map_err(|_| format!("token {i}")))
                .collect()
        })
    }

    fn set_system_prefix_hint(&mut self, prefix_len: Option<usize>) {
        self.system_prefix_hint = prefix_len;
    }

    fn generate(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: Option<&mut AnswerGuide>,
        emit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Generated, String> {
        self.generate_with_think(prompt, max, guide, None, emit)
    }

    fn set_sampling(&mut self, sampling: &SamplingOptions) {
        self.sampling = *sampling;
    }

    fn generate_with_think(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: Option<&mut AnswerGuide>,
        think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        emit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Generated, String> {
        self.generate_with_tokens(prompt, max, guide, think, &mut |piece, _| emit(piece))
    }

    fn supports_logprobs(&self) -> bool {
        true
    }

    fn set_logprobs_request(&mut self, top_k: Option<usize>) {
        self.logprobs_top_k = top_k;
    }

    fn generate_with_tokens(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: Option<&mut AnswerGuide>,
        think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        emit: &mut dyn FnMut(&[u8], Option<bool>) -> bool,
    ) -> Result<Generated, String> {
        self.generate_cancellable(prompt, max, guide, think, &mut |ev| match ev {
            StreamSinkEvent::Token(piece, is_special)
            | StreamSinkEvent::TokenLogprob(piece, is_special, _) => emit(piece, is_special),
            StreamSinkEvent::WrapBytes(piece) => emit(piece, Some(false)),
            StreamSinkEvent::Poll => true,
        })
    }

    fn generate_cancellable(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: Option<&mut AnswerGuide>,
        think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        sink: &mut dyn FnMut(StreamSinkEvent<'_>) -> bool,
    ) -> Result<Generated, String> {
        self.last_tokens.clear();
        let logprobs_k = self.logprobs_top_k.take();
        // The request's sampling over this server's greedy decoding: greedy
        // with no penalty and no logprobs keeps the zero-readback paths as they are.
        let req = self.sampling;
        let seed = req.seed.unwrap_or_else(|| {
            use std::hash::BuildHasher as _;
            self.unseeded = self.unseeded.wrapping_add(1);
            std::collections::hash_map::RandomState::new().hash_one(self.unseeded)
        });
        let resolved = req.resolve(None, seed);
        let sampled = (!resolved.plain_greedy() || logprobs_k.is_some()).then_some(resolved);
        if let Some(s) = &sampled
            && !s.plain_greedy()
        {
            eprintln!(
                "sampled decode: temperature {}, top_k {}, top_p {}, min_p {}, penalties {}/{}/{}, seed {}",
                s.temperature,
                s.top_k,
                s.top_p,
                s.min_p,
                s.repeat_penalty,
                s.frequency_penalty,
                s.presence_penalty,
                s.seed
            );
        }
        let r = match (guide, self.structured) {
            // Images are encoded for one run: an image request runs once.
            (Some(g), Structured::Ab) if self.pending.is_none() && sampled.is_none() => {
                self.ab(prompt, max, g, think, sink)
            }
            (guide, mode) => {
                let structured = guide.is_some();
                let mode = if mode == Structured::Reference {
                    mode
                } else {
                    Structured::Fast
                };
                self.run(prompt, max, (guide, mode, sampled, logprobs_k), think, sink)
                    .map(|r| {
                        if structured {
                            eprintln!(
                                "structured ({}): {} tokens at {:.1} tok/s, {} logit reads ({:.1}% saved), pick max {:.3} ms",
                                mode.name(),
                                r.tokens.len(),
                                r.tok_s(),
                                r.record.reads,
                                100.0 * r.record.saved(),
                                r.record.pick_ms_max
                            );
                            if mode == Structured::Fast {
                                self.guided.add(&r);
                            }
                        }
                        (r.generated, r.tokens)
                    })
            }
        };
        self.system_prefix_hint = None;
        match r {
            Ok((generated, tokens)) => {
                self.last_tokens = tokens;
                Ok(generated)
            }
            Err(e) => {
                // The rows are unknown after a failure; the host checkpoints
                // stay (each restores only onto the rows it was saved over).
                self.pool.invalidate_live();
                Err(e.to_string())
            }
        }
    }

    fn supports_token_sessions(&self) -> bool {
        true
    }

    fn last_generated_tokens(&self) -> Option<&[u32]> {
        Some(&self.last_tokens)
    }

    fn speculative_stats(&self) -> Option<wire::SpeculativeStats> {
        self.spec.is_some().then_some(self.spec_stats)
    }

    fn bos_prefix_len(&self, prompt: &[u32]) -> usize {
        let t = &self.text.tokenizer;
        usize::from(
            t.add_bos()
                && u32::try_from(t.vocabulary().bos).is_ok_and(|bos| prompt.first() == Some(&bos)),
        )
    }

    fn tokenize_delta(
        &self,
        need_end_sampling: bool,
        turn: &wire::Turn,
    ) -> Result<(String, Vec<u32>), wire::HttpError> {
        let (text, tokens, _) = self.tokenize_delta_for_session(need_end_sampling, false, turn)?;
        Ok((text, tokens))
    }

    fn tokenize_delta_for_session(
        &self,
        need_end_sampling: bool,
        after_system_only: bool,
        turn: &wire::Turn,
    ) -> Result<(String, Vec<u32>, Option<usize>), wire::HttpError> {
        let close = need_end_sampling && !after_system_only;
        let (text, segments) = turn.render_delta_segments(close)?;
        let t = &self.text.tokenizer;
        let tokens = t
            .encode_segments(&segments, false)
            .into_iter()
            .map(|i| {
                u32::try_from(i).map_err(|_| wire::HttpError {
                    status: 400,
                    code: "tokenize",
                    message: format!("token {i}"),
                })
            })
            .collect::<Result<Vec<u32>, wire::HttpError>>()?;
        let turn_start_offset = if close {
            let close_ids: Vec<u32> = t
                .encode_segments(
                    &[slipstone_text::renderers::PromptSegment::Control(
                        "<|content_model_end_sampling|>".to_owned(),
                    )],
                    false,
                )
                .into_iter()
                .filter_map(|i| u32::try_from(i).ok())
                .collect();
            wire::exact_prefix_len(&close_ids, &tokens)
        } else {
            Some(0)
        };
        Ok((text, tokens, turn_start_offset))
    }

    fn expand_images(
        &mut self,
        tokens: Vec<u32>,
        images: &[DataUrlImage],
    ) -> Result<Vec<u32>, String> {
        // Images an earlier request encoded and never ran go now.
        self.pending = None;
        if images.is_empty() {
            return Ok(tokens);
        }
        self.encode_images(&tokens, images)
            .map_err(|e| e.to_string())
    }

    fn discard_images(&mut self) {
        // The image rows' device memory goes now, not at the next request.
        self.pending = None;
    }
}

/// Load the model, serve until told to stop, tear down; the report and
/// whether the teardown freed everything.
#[allow(
    clippy::too_many_lines,
    reason = "the load, the warm-up, the serve and the teardown in order"
)]
pub(crate) fn serve(a: &Args, o: &ServeOpts) -> Result<(String, bool), Refusal> {
    let started = Instant::now();
    let cuda = Cuda::load_hardened(&slipstone_engine::loader::driver_path())?;
    let identity = cuda
        .identity()
        .ok_or(Refusal::Nil { call: "identity" })?
        .clone();
    eprintln!(
        "driver {} sha256 {}",
        identity.path.display(),
        hex(&identity.sha256)
    );
    let text_side = load_text(&a.checkpoint)?;
    let (cfg, _) = Inkling2ArchConfig::from_config_json(&text_side.config, a.ctx_size, a.splits)?;
    let mut fields: Vec<(&str, String)> = Vec::new();
    let stats;
    {
        let device = cuda.device(0)?;
        let ctx: Context = device.context()?;
        let stream = ctx.stream()?;
        let (free0, total) = ctx.memory()?;
        eprintln!(
            "device memory before the load: {} MiB free of {} MiB",
            free0 >> 20,
            total >> 20
        );
        let kernels = Rc::new(if a.draft_gguf.is_some() {
            EngineKernels::load_speculative(&ctx)?
        } else {
            // Phase 8's word copy keeps the warm prefix's checkpoints.
            EngineKernels::load_turbo_with_p8(&ctx)?
        });
        let k6 = kernels.k6.as_ref().ok_or_else(|| bad("no turbo kernels"))?;
        let loaded = Instant::now();
        let weights = Rc::new(Inkling2DeviceWeights::load_blackwell_turbo(
            &ctx,
            k6,
            &cfg,
            &a.checkpoint,
            &mut |_| {},
        )?);
        eprintln!(
            "weights in {:.1} s; {} MiB free",
            loaded.elapsed().as_secs_f64(),
            ctx.memory()?.0 >> 20
        );
        let engine = engine_at(&ctx, &kernels, &cfg, &weights, a)?;
        eprintln!(
            "engine at {} positions; {} MiB free",
            a.ctx_size,
            ctx.memory()?.0 >> 20
        );
        let graph = engine.capture_persistent(&stream)?;
        let pgraph = if engine.prefill_tokens() > 0 {
            Some(engine.capture_prefill(&stream)?)
        } else {
            None
        };
        eprintln!("graphs captured; {} MiB free", ctx.memory()?.0 >> 20);
        let spec = match &a.draft_gguf {
            Some(path) => {
                let mut d = drafter(
                    &ctx,
                    &kernels,
                    &weights,
                    path,
                    (a.ctx_size, draft_options(a)),
                )?;
                d.use_tree((a.tree_draft && !a.linear_draft).then_some(a.tree))?;
                eprintln!("drafter loaded; {} MiB free", ctx.memory()?.0 >> 20);
                let verifier = Verifier::new(&ctx, &engine)?;
                let rows = engine.tap_rows(&d.spec().taps)?;
                Some(Spec {
                    drafter: d,
                    verifier,
                    rows,
                    len: DraftLen::Adaptive(a.draft_len),
                })
            }
            None => None,
        };
        let vision = match &o.mmproj {
            Some(path) => {
                let t = Instant::now();
                let weights = MmprojWeights::open(path)
                    .map_err(|e| bad(format!("mmproj {}: {e}", path.display())))?;
                let spec = weights.spec();
                if spec.projection_dim != cfg.hidden {
                    return Err(bad(format!(
                        "mmproj {}: a projection to {}, not the model's {}",
                        path.display(),
                        spec.projection_dim,
                        cfg.hidden
                    )));
                }
                let marker = match text_side.tokenizer.encode("<|unused_200054|>", false)[..] {
                    [id] => u32::try_from(id).map_err(|_| bad("the image marker's token"))?,
                    _ => return Err(bad("the image marker is not one token")),
                };
                let tower = VisionCuda::load(&ctx)?;
                eprintln!(
                    "vision tower: {} blocks of {} wide, {} tensors in host memory, marker {marker}, in {:.1} s; {} MiB free",
                    spec.blocks,
                    spec.embed_dim,
                    weights.tensor_count(),
                    t.elapsed().as_secs_f64(),
                    ctx.memory()?.0 >> 20
                );
                Some(Vision {
                    ctx: &ctx,
                    tower,
                    weights,
                    marker,
                })
            }
            None => None,
        };
        let layout = RamLayout::new(
            engine.state_word_lens()?,
            match &spec {
                Some(s) => Some(s.drafter.state_word_lens()?),
                None => None,
            },
        )
        .map_err(|e| bad(format!("ram cache layout: {e}")))?;
        let cp_bytes = layout
            .slot_bytes(0, spec.is_some())
            .map_err(|e| bad(format!("ram cache layout: {e}")))?;
        let pool = RamPrefixPool::new(o.ram, layout).map_err(|e| bad(format!("ram cache: {e}")))?;
        let (free, _) = ctx.memory()?;
        eprintln!(
            "engine at {} positions; host checkpoints of {:.0} MiB ({} slots, {} MiB cap), none on the device; {} MiB free of {} MiB (the load took {} MiB)",
            a.ctx_size,
            mib(cp_bytes),
            o.ram.max_slots,
            o.ram.max_bytes >> 20,
            free >> 20,
            total >> 20,
            free0.saturating_sub(free) >> 20
        );
        let speculative = spec.is_some();
        let decoded = Instant::now();
        let tokenizer = &text_side.tokenizer;
        let pieces: Vec<Vec<u8>> = (0..tokenizer.vocabulary().values.len())
            .map(|i| {
                let id = i32::try_from(i).unwrap_or(-1);
                if tokenizer.is_eos(id) {
                    Vec::new()
                } else {
                    tokenizer.decode_bytes(&[id])
                }
            })
            .collect();
        eprintln!(
            "{} token pieces decoded in {:.1} ms",
            pieces.len(),
            decoded.elapsed().as_secs_f64() * 1000.0
        );
        let built = Instant::now();
        let index = VocabIndex::new(&pieces, |t| {
            i32::try_from(t).is_ok_and(|id| tokenizer.is_eos(id))
        })
        .map_err(|e| bad(format!("the vocabulary index: {}", e.0)))?;
        let index_ms = built.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "vocabulary index of {} tokens ({} end tokens) in {index_ms:.1} ms, {:.2} MiB; structured answers {}",
            index.width(),
            index.end_tokens().len(),
            mib(index.heap_bytes()),
            o.structured.name()
        );
        let trees = spec.as_ref().is_some_and(|s| {
            s.drafter.tree_settings().is_some()
                && s.drafter.runs_trees()
                && s.verifier.runs_trees(&engine)
        });
        let mut model = Cuda2 {
            system_prefix_hint: None,
            stream: &stream,
            engine,
            graph,
            pgraph,
            spec,
            pool,
            saves: CopyTimes::default(),
            restores: CopyTimes::default(),
            text: &text_side,
            pieces,
            index,
            structured: o.structured,
            ab: Vec::new(),
            guided: GuidedTotals::default(),
            vision,
            pending: None,
            encodes: CopyTimes::default(),
            sampling: SamplingOptions::default(),
            unseeded: 0,
            logprobs_top_k: None,
            last_tokens: Vec::new(),
            spec_stats: wire::SpeculativeStats::default(),
        };
        // Warm-up: one short answer captures the drafter's and the
        // verifier's graphs before the first request.
        let warm = Instant::now();
        let ids = model
            .tokenize("<|message_user|><|content_text|>Say hello.<|end_message|>")
            .map_err(bad)?;
        let mut sink = |_: StreamSinkEvent<'_>| true;
        model.run(
            &ids,
            64,
            (None, Structured::Fast, None, None),
            None,
            &mut sink,
        )?;
        // Every verification batch size's graph too: a structured round
        // verifies the drafts its guide allows, a batch of any size.
        if let Some(s) = &mut model.spec {
            let warm_ids = ids.get(..8).unwrap_or(&ids[..]);
            for n in 1..=warm_ids.len() {
                s.verifier
                    .verify(&model.engine, model.stream, &warm_ids[..n], true)?;
                s.verifier.discard();
            }
            model.stream.synchronize()?;
        }
        // Vision tower: one minimal 1-cell encode faults the host-resident
        // mmproj pages and warms CUDA's streaming upload path before the
        // first image request, while freeing all transient VRAM immediately.
        if let Some(v) = &model.vision {
            let pre = vision_warmup_image(v.weights.spec())?;
            let need = VisionCuda::peak_bytes(&v.weights, pre.patch_count());
            let (free, _) = v.ctx.memory()?;
            if need <= free {
                let (out, st) = v.tower.encode(v.ctx, model.stream, &v.weights, &pre)?;
                model.stream.synchronize()?;
                drop(out);
                eprintln!(
                    "vision warm-up: {}x{} in {:.1} ms ({:.1} ms copying weights, {:.0} MiB peak)",
                    pre.width(),
                    pre.height(),
                    st.total_ms,
                    st.upload_ms,
                    mib(st.scratch_bytes)
                );
            }
        }
        model.pool.clear();
        model.saves = CopyTimes::default();
        model.spec_stats = wire::SpeculativeStats::default();
        eprintln!("warm-up in {:.1} s", warm.elapsed().as_secs_f64());
        let mut cfg_s = ServeConfig {
            alias: o.alias.clone(),
            fast_alias: None,
            ctx_size: a.ctx_size,
            max_output_tokens: o.max_output_tokens,
            speculative,
            vision: model.vision.is_some(),
            think_budget: o.think_budget,
            api_key: o.api_key.clone(),
            max_queue: o.max_queue,
            queue_timeout: o.queue_timeout,
            max_sessions: o.max_sessions,
            soft_reset_watermark: o.soft_reset_watermark,
            soft_reset_keep_tail: o.soft_reset_keep_tail,
            x402: o.x402.clone(),
            public_system_cache: false,
            prefix_timing_floor_ms: o.prefix_timing_floor_ms,
            deterministic: false,
            ..ServeConfig::default()
        };
        let mut embedder = match &o.embed {
            Some(eo) => Some(
                eo.load_into_config_with_cuda_context(&mut cfg_s, ctx.clone())
                    .map_err(bad)?,
            ),
            None => None,
        };
        let listener =
            TcpListener::bind(o.listen).map_err(|e| bad(format!("listen {}: {e}", o.listen)))?;
        let (tx, rx) = mpsc::channel();
        if o.stdin_shutdown {
            let tx = tx.clone();
            std::thread::Builder::new()
                .name("serve-stdin".to_owned())
                .spawn(move || {
                    let stdin = std::io::stdin();
                    for line in stdin.lock().lines() {
                        if line.map_or(true, |l| l.trim() == "quit") {
                            break;
                        }
                    }
                    let _ = tx.send(Control::Shutdown);
                })
                .map_err(|e| bad(format!("stdin thread: {e}")))?;
        }
        eprintln!(
            "listening on {} as {:?} (speculative {speculative}, trees {trees}, vision {}, ctx {}, max output {})",
            o.listen, o.alias, cfg_s.vision, a.ctx_size, o.max_output_tokens
        );
        let signals =
            wire::ShutdownWatcher::spawn(tx.clone()).map_err(|e| bad(format!("signals: {e}")))?;
        let queue = std::sync::Arc::new(wire::ServeQueue::new(cfg_s.max_queue));
        let result = wire::serve_shared_with_embedder(
            listener,
            &cfg_s,
            &mut model,
            embedder.as_deref_mut(),
            (tx, rx),
            &queue,
        );
        drop(signals);
        drop(embedder);
        stats = result.map_err(|e| bad(format!("serve: {e}")))?;
        eprintln!(
            "stopped: {} generations, {} refused, {} busy, {} queued, {} timed out, {} cancelled",
            stats.generations,
            stats.refused,
            stats.busy,
            stats.queued,
            stats.timed_out,
            stats.cancelled
        );
        fields.push(("alias", text(&o.alias)));
        fields.push(("listen", text(&o.listen.to_string())));
        fields.push(("ctx_size", a.ctx_size.to_string()));
        fields.push(("speculative", speculative.to_string()));
        fields.push(("trees", trees.to_string()));
        fields.push(("vision", cfg_s.vision.to_string()));
        fields.push(("vision_encodes", model.encodes.report()));
        fields.push(("structured_mode", text(o.structured.name())));
        fields.push((
            "vocab_index",
            object(&[
                ("tokens", model.index.width().to_string()),
                ("build_ms", num(index_ms)),
                ("mib", num(mib(model.index.heap_bytes()))),
            ]),
        ));
        fields.push(("structured_fast", model.guided.report()));
        fields.push(("structured_ab", format!("[{}]", model.ab.join(","))));
        fields.push(("host_checkpoint_mib", num(mib(cp_bytes))));
        fields.push(("device_checkpoint_mib", "0".to_owned()));
        fields.push(("ram_cache_slots", o.ram.max_slots.to_string()));
        fields.push(("ram_cache_mib", (o.ram.max_bytes >> 20).to_string()));
        fields.push(("ram_cache_held", model.pool.len().to_string()));
        fields.push(("ram_cache_saves", model.saves.report()));
        fields.push(("ram_cache_restores", model.restores.report()));
        fields.push(("free_mib_before_load", (free0 >> 20).to_string()));
        fields.push(("free_mib_after_load", (free >> 20).to_string()));
        fields.push(("generations", stats.generations.to_string()));
        fields.push(("embeddings", stats.embeddings.to_string()));
        fields.push(("refused", stats.refused.to_string()));
        fields.push(("busy", stats.busy.to_string()));
        let busy_503 = if o.max_queue == 0 { stats.busy } else { 0 };
        fields.push(("busy_503", busy_503.to_string()));
        fields.push(("queued", stats.queued.to_string()));
        fields.push(("timed_out", stats.timed_out.to_string()));
        fields.push(("cancelled", stats.cancelled.to_string()));
        drop(model);
    }
    let (live, live_bytes) = cuda.live_allocations();
    let (pinned, pinned_bytes) = cuda.live_pinned();
    let poisoned = cuda.is_poisoned();
    eprintln!(
        "after drop: {live} live allocations, {live_bytes} bytes ({pinned} pinned, {pinned_bytes} bytes); poisoned {poisoned}"
    );
    let pass = live == 0 && live_bytes == 0 && pinned == 0 && !poisoned;
    fields.push(("live_allocations_after", live.to_string()));
    fields.push(("live_bytes_after", live_bytes.to_string()));
    fields.push(("live_pinned_after", pinned.to_string()));
    fields.push(("driver_poisoned", poisoned.to_string()));
    fields.push(("wall_seconds", num(started.elapsed().as_secs_f64())));
    fields.push(("pass", pass.to_string()));
    Ok((object(&fields), pass))
}

/// The live check's settings.
#[derive(Clone, Debug)]
pub(crate) struct CheckOpts {
    pub(crate) listen: SocketAddr,
    pub(crate) alias: String,
    pub(crate) checkpoint: Option<std::path::PathBuf>,
    pub(crate) needle_tokens: usize,
    /// Send the image steps (a server given `--mmproj`).
    pub(crate) vision: bool,
}

fn request(alias: &str, extra: &str, input: &str, max: usize) -> String {
    format!(
        "{{\"model\":{},\"stream\":true,\"store\":false,\"max_output_tokens\":{max}{extra},\"input\":{input}}}",
        text(alias)
    )
}

fn user(s: &str) -> String {
    format!(
        "{{\"role\":\"user\",\"content\":[{{\"type\":\"input_text\",\"text\":{}}}]}}",
        text(s)
    )
}

/// One judged exchange's summary fields and whether it passed.
fn judged(
    name: &str,
    f: &wire::Fetched,
    tools: &[String],
    check: &dyn Fn(&wire::Judged) -> bool,
) -> (String, bool, Option<wire::Judged>) {
    let j = if f.status == 200 && f.chunked {
        check_stream(&f.body, tools)
    } else {
        Err("not a 200 chunked stream")
    };
    let (verdict, ok, j) = match j {
        Ok(j) => {
            let ok = check(&j);
            ("ok".to_owned(), ok, Some(j))
        }
        Err(e) => (e.to_owned(), false, None),
    };
    let textual = j.as_ref().map_or_else(String::new, |j| {
        j.joined("response.output_text.delta", "delta")
    });
    let thinking = j.as_ref().map_or_else(String::new, |j| {
        j.joined("response.reasoning_summary_text.delta", "delta")
    });
    let usage = |p: &[&str]| {
        j.as_ref()
            .and_then(|j| j.usage_number(p))
            .map_or_else(|| "null".to_owned(), |n| n.to_string())
    };
    let call = j.as_ref().and_then(wire::Judged::call);
    eprintln!(
        "{name}: status {} judge {verdict} pass {ok}; first delta {} ms, total {:.0} ms; text {:?}",
        f.status,
        f.first_delta_ms
            .map_or_else(|| "-".to_owned(), |m| format!("{m:.1}")),
        f.total_ms,
        super::first_line(&textual, 160)
    );
    let fields = object(&[
        ("status", f.status.to_string()),
        ("judge", text(&verdict)),
        ("pass", ok.to_string()),
        (
            "first_delta_ms",
            f.first_delta_ms.map_or_else(|| "null".to_owned(), num),
        ),
        ("total_ms", num(f.total_ms)),
        ("text", text(&textual)),
        ("reasoning", text(&thinking)),
        (
            "call",
            call.map_or_else(
                || "null".to_owned(),
                |(n, a)| object(&[("name", text(&n)), ("arguments", text(&a))]),
            ),
        ),
        ("input_tokens", usage(&["input_tokens"])),
        (
            "cached_tokens",
            usage(&["input_tokens_details", "cached_tokens"]),
        ),
        ("output_tokens", usage(&["output_tokens"])),
    ]);
    (fields, ok, j)
}

/// A 320 x 320 blue square on yellow, a baseline 4:2:0 JPEG at quality 90
/// (the check's JPEG, made once with a separate encoder).
const SQUARE_JPEG: &str = concat!(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQ",
    "ERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU",
    "FBQUFBQUFBQUFBQUFBT/wAARCAFAAUADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAA",
    "AgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6",
    "Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXG",
    "x8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREA",
    "AgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5",
    "OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPE",
    "xcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD7Tooor/PQ/UAooooAKKKKACiiigAooooA",
    "KKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA",
    "KKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA",
    "KKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA",
    "KKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA",
    "KKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA",
    "KKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKAPxpooor/oDP5sCiiigAooooAKKKKACiiigAooooAKKK",
    "KACiiigAooooAKKKKAP2Wooor/n8P6TCiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKAPxpooor/oDP5sCiii",
    "gAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKAP2Wooor/AJ/D+kwooooAKKKKACiiigAooooAKKKKACiiigAooooA",
    "KKKKACiiigD8aaKKK/6Az+bAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigD9lqKKK/5/D+kwooooAKKKKAC",
    "iiigAooooAKKKKACiiigAooooAKKKKACiiigD8aaKKK/6Az+bAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiii",
    "gD9lqKKK/wCfw/pMKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA/Gmiiiv+gM/mwKKKKACiiigAooooAKKK",
    "KACiiigAooooAKKKKACiiigAooooA/Zaiiiv+fw/pMKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA/Gmiii",
    "v+gM/mwKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA/Zaiiiv8An8P6TCiiigAooooAKKKKACiiigAooooA",
    "KKKKACiiigAooooAKKKKAPxpooor/oDP5sCiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKAP2Wooor/n8P6TC",
    "iiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKAPxpooor/oDP5sCiiigAooooAKKKKACiiigAooooAKKKKACiii",
    "gAooooAKKKKAP2Wooor/AJ/D+kwooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigD8aaKKK/6Az+bAooooAKKK",
    "KACiiigAooooAKKKKACiiigAooooAKKKKACiiigD9lqKKK/5/D+kwooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKAC",
    "iiigD8aaKKK/6Az+bAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigD9lqKKK/wCfw/pMKKKKACiiigAooooA",
    "KKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA",
    "KKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA",
    "KKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA",
    "KKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA",
    "KKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA",
    "KKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigD/2Q==",
);

/// A `width` x `height` RGB PNG of `pixel(x, y)`: one IDAT of stored
/// deflate blocks (no compression), each row's filter none.
fn png_of(width: u32, height: u32, pixel: &dyn Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
    let mut raw = Vec::new();
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            raw.extend_from_slice(&pixel(x, y));
        }
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(usize::from(u16::MAX)).collect();
    for (i, b) in blocks.iter().enumerate() {
        z.push(u8::from(i + 1 == blocks.len()));
        let len = u16::try_from(b.len()).unwrap_or(u16::MAX);
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(b);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let mut png = vec![0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'];
    let mut chunk = |kind: &[u8; 4], body: &[u8]| {
        let len = u32::try_from(body.len()).unwrap_or(u32::MAX);
        png.extend_from_slice(&len.to_be_bytes());
        png.extend_from_slice(kind);
        png.extend_from_slice(body);
        png.extend_from_slice(&crc32(&[kind, body]).to_be_bytes());
    };
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    // 8-bit RGB, deflate, adaptive filters, no interlace.
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &z);
    chunk(b"IEND", &[]);
    png
}

/// Standard base64 (with padding) of `bytes`.
fn base64(bytes: &[u8]) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let sym = |v: u32| char::from(ABC.get((v & 63) as usize).copied().unwrap_or(b'='));
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let b = |i: usize| u32::from(c.get(i).copied().unwrap_or(0));
        let v = (b(0) << 16) | (b(1) << 8) | b(2);
        out.push(sym(v >> 18));
        out.push(sym(v >> 12));
        out.push(if c.len() > 1 { sym(v >> 6) } else { '=' });
        out.push(if c.len() > 2 { sym(v) } else { '=' });
    }
    out
}

/// Low reasoning effort, as the check's other answers take.
const fn low_effort() -> &'static str {
    ",\"reasoning\":{\"effort\":\"low\"}"
}

/// A user message of one `input_image` (`url`) and a question.
fn user_image(url: &str, question: &str) -> String {
    format!(
        "{{\"role\":\"user\",\"content\":[{{\"type\":\"input_image\",\"image_url\":{},\"detail\":\"auto\"}},{{\"type\":\"input_text\",\"text\":{}}}]}}",
        text(url),
        text(question)
    )
}

/// The needle conversation's first user message: filler with the code in
/// the middle, about `tokens` tokens (sized by the tokenizer when given).
fn needle_text(t: Option<&Text>, tokens: usize) -> String {
    let build = |n: usize| {
        let mut body = filler(n);
        body.insert(
            n / 2,
            format!(
                "Remember this carefully: the secret code is {}.",
                super::NEEDLE_CODE
            ),
        );
        format!(
            "{}\n\nWhat is the secret code mentioned in the text above? Answer with the code only.",
            body.join(" ")
        )
    };
    let Some(t) = t else {
        // About 13 tokens a filler sentence.
        return build(tokens / 13 + 1);
    };
    let count = |s: &str| t.tokenizer.encode(s, false).len();
    let rate = count(&build(256)) as f64 / 256.0;
    let mut n = (tokens as f64 / rate) as usize + 1;
    while count(&build(n)) < tokens {
        n += 16;
    }
    build(n)
}

/// The live check against a running server; the report and whether every
/// step passed.
#[allow(clippy::too_many_lines, reason = "the live proof's steps in order")]
pub(crate) fn check(o: &CheckOpts) -> Result<(String, bool), Refusal> {
    let io = |e: std::io::Error| bad(format!("{}: {e}", o.listen));
    let mut fields: Vec<(&str, String)> = Vec::new();
    let mut pass = true;
    let alias = o.alias.as_str();

    let h = fetch(o.listen, "GET", "/health", None).map_err(io)?;
    let hb = String::from_utf8_lossy(&h.body).into_owned();
    let ok = h.status == 200
        && hb.starts_with(&format!("{{\"status\":\"ok\",\"model\":{}", text(alias)))
        && hb.contains("\"ctx_size\":")
        && hb.contains("\"speculative\":")
        && hb.contains("\"busy\":")
        && hb.contains("\"queued\":")
        && hb.contains("\"max_queue\":");
    eprintln!("health: {} {hb} pass {ok}", h.status);
    pass &= ok;
    fields.push((
        "health",
        object(&[
            ("status", h.status.to_string()),
            ("body", text(&hb)),
            ("pass", ok.to_string()),
        ]),
    ));

    let m = fetch(o.listen, "GET", "/v1/models", None).map_err(io)?;
    let mb = String::from_utf8_lossy(&m.body).into_owned();
    let want = format!(
        "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"owned_by\":\"slipstone\"}}]}}",
        text(alias)
    );
    let ok = m.status == 200 && mb == want;
    eprintln!("models: {} {mb} pass {ok}", m.status);
    pass &= ok;
    fields.push((
        "models",
        object(&[
            ("status", m.status.to_string()),
            ("body", text(&mb)),
            ("pass", ok.to_string()),
        ]),
    ));

    // Text and reasoning.
    let ask = format!(
        "[{}]",
        user(
            "What is the capital of France, and what is 17 * 23? Reply in exactly this form: <city>; <number>."
        )
    );
    let f = fetch(
        o.listen,
        "POST",
        "/v1/responses",
        Some(&request(
            alias,
            ",\"reasoning\":{\"effort\":\"low\"}",
            &ask,
            ANSWER_TOKENS,
        )),
    )
    .map_err(io)?;
    let (s, ok, _) = judged("text and reasoning", &f, &[], &|j| {
        let t = j.joined("response.output_text.delta", "delta");
        t.contains("Paris") && t.contains("391")
    });
    pass &= ok;
    fields.push(("text_reasoning", s));

    // A structured answer under a one-field reply schema, reasoning at low
    // effort: the text one object
    // whose reply carries both facts. Its own wording: asked for the
    // terse "<city>; <number>" form, the model's JSON reply on the card
    // was `{"slot_0":"Paris"}` (its thought had both; MEASURED 28 Nov).
    let ask_one = format!(
        "[{}]",
        user(
            "What is the capital of France, and what is 17 * 23? Answer in one short sentence that gives both."
        )
    );
    let structured = r#","reasoning":{"effort":"low"},"text":{"format":{"type":"json_schema","name":"conversation_reply_v1","schema":{"type":"object","properties":{"slot_0":{"type":"string","description":"The assistant reply to the conversation message."}},"required":["slot_0"],"additionalProperties":false},"strict":true}}"#;
    let f = fetch(
        o.listen,
        "POST",
        "/v1/responses",
        Some(&request(alias, structured, &ask_one, ANSWER_TOKENS)),
    )
    .map_err(io)?;
    let (s, ok, _) = judged("structured answer", &f, &[], &|j| {
        let t = j.joined("response.output_text.delta", "delta");
        let doc = go_json::parse(&t);
        let reply = match &doc {
            Ok(Json::Object(m)) => match m.as_slice() {
                [(k, Json::String(v))] if k == "slot_0" => Some(v.clone()),
                _ => None,
            },
            _ => None,
        };
        reply.is_some_and(|v| v.contains("Paris") && v.contains("391"))
    });
    pass &= ok;
    fields.push(("structured", s));

    // A multi-field structured answer with thinking (a string, an integer,
    // an array of strings and a boolean): the object whole, its fields
    // the facts asked for.
    let ask_multi = format!(
        "[{}]",
        user(
            "Name the capital of France, compute 17 * 23, and give two short facts about the city."
        )
    );
    let multi = r#","reasoning":{"effort":"low"},"text":{"format":{"type":"json_schema","name":"facts","schema":{"type":"object","properties":{"city":{"type":"string"},"product":{"type":"integer"},"facts":{"type":"array","items":{"type":"string"},"maxItems":3},"sure":{"type":"boolean"}},"required":["city","product","facts","sure"],"additionalProperties":false},"strict":true}}"#;
    let f = fetch(
        o.listen,
        "POST",
        "/v1/responses",
        Some(&request(alias, multi, &ask_multi, ANSWER_TOKENS)),
    )
    .map_err(io)?;
    let (s, ok, _) = judged("structured multi-field answer", &f, &[], &|j| {
        let t = j.joined("response.output_text.delta", "delta");
        let thought = j.joined("response.reasoning_summary_text.delta", "delta");
        let doc = go_json::parse(&t);
        let Ok(Json::Object(m)) = &doc else {
            return false;
        };
        let field = |k: &str| m.iter().find(|(n, _)| n == k).map(|(_, v)| v);
        let city = matches!(field("city"), Some(Json::String(c)) if c.contains("Paris"));
        let product = matches!(field("product"), Some(Json::Number(n)) if n == "391");
        let facts = matches!(field("facts"), Some(Json::Array(a))
            if !a.is_empty() && a.iter().all(|x| matches!(x, Json::String(_))));
        let sure = matches!(field("sure"), Some(Json::Bool(_)));
        m.len() == 4 && city && product && facts && sure && !thought.is_empty()
    });
    pass &= ok;
    fields.push(("structured_multi", s));

    // A tool call, then its answer.
    let tools = r#","tools":[{"type":"function","name":"get_temp","description":"Get the current temperature of a city in degrees Celsius.","parameters":{"type":"object","properties":{"city":{"type":"string","description":"The city name"}},"required":["city"]},"strict":false}],"tool_choice":"auto","parallel_tool_calls":false"#;
    let names = vec!["get_temp".to_owned()];
    let q = user("What is the temperature in Boston right now? Use the tool.");
    let f = fetch(
        o.listen,
        "POST",
        "/v1/responses",
        Some(&request(alias, tools, &format!("[{q}]"), ANSWER_TOKENS)),
    )
    .map_err(io)?;
    let (s, ok, j) = judged("tool call", &f, &names, &|j| {
        j.call()
            .is_some_and(|(n, a)| n == "get_temp" && a.contains("Boston"))
    });
    pass &= ok;
    fields.push(("tool_call", s));
    if let Some((name, args)) = j.as_ref().and_then(wire::Judged::call) {
        let replay = format!(
            "[{q},{{\"type\":\"function_call\",\"call_id\":\"call_live1\",\"name\":{},\"arguments\":{}}},{{\"type\":\"function_call_output\",\"call_id\":\"call_live1\",\"output\":\"7 degrees Celsius, light rain\"}}]",
            text(&name),
            text(&args)
        );
        let f = fetch(
            o.listen,
            "POST",
            "/v1/responses",
            Some(&request(alias, tools, &replay, ANSWER_TOKENS)),
        )
        .map_err(io)?;
        let (s, ok, _) = judged("tool answer", &f, &names, &|j| {
            j.joined("response.output_text.delta", "delta")
                .contains('7')
        });
        pass &= ok;
        fields.push(("tool_answer", s));
    }

    // Images: a PNG (a red disc on white, made here) and a JPEG (a blue
    // square on yellow), each with the question; then an image of a type
    // the server does not take (a GIF), refused.
    if o.vision {
        let png = png_of(320, 320, &|x, y| {
            let (dx, dy) = (i64::from(x) - 160, i64::from(y) - 160);
            if dx * dx + dy * dy < 100 * 100 {
                [220, 30, 30]
            } else {
                [255, 255, 255]
            }
        });
        let shots = [
            (
                "png",
                format!("data:image/png;base64,{}", base64(&png)),
                ["red", "circle"],
            ),
            (
                "jpeg",
                format!("data:image/jpeg;base64,{SQUARE_JPEG}"),
                ["blue", "square"],
            ),
        ];
        let mut steps = Vec::new();
        let mut all = true;
        for (kind, url, words) in &shots {
            let input = format!(
                "[{}]",
                user_image(
                    url,
                    "What shape is shown in this image, and what colour is it? Answer in a few words."
                )
            );
            let f = fetch(
                o.listen,
                "POST",
                "/v1/responses",
                Some(&request(alias, low_effort(), &input, ANSWER_TOKENS)),
            )
            .map_err(io)?;
            let (s, ok, _) = judged(&format!("{kind} image"), &f, &[], &|j| {
                let t = j
                    .joined("response.output_text.delta", "delta")
                    .to_lowercase();
                words.iter().all(|w| t.contains(w))
            });
            all &= ok;
            steps.push((*kind, s));
        }
        let gif = format!(
            "[{}]",
            user_image("data:image/gif;base64,R0lGODlhAQABAAAAACw=", "What is it?")
        );
        let g = fetch(
            o.listen,
            "POST",
            "/v1/responses",
            Some(&request(alias, low_effort(), &gif, 16)),
        )
        .map_err(io)?;
        let gb = String::from_utf8_lossy(&g.body).into_owned();
        let refused = g.status == 400 && gb.contains("\"code\":\"invalid_image\"");
        eprintln!("gif image: {} {gb} pass {refused}", g.status);
        all &= refused;
        pass &= all;
        let mut v: Vec<(&str, String)> = steps;
        v.push((
            "gif_refused",
            object(&[
                ("status", g.status.to_string()),
                ("body", text(&gb)),
                ("pass", refused.to_string()),
            ]),
        ));
        v.push(("pass", all.to_string()));
        fields.push(("vision", object(&v)));
    }

    // The two-turn needle: cold, then warm.
    let tok = match &o.checkpoint {
        Some(dir) => Some(load_text(dir)?),
        None => None,
    };
    let needle = needle_text(tok.as_ref(), o.needle_tokens);
    let turn1 = format!("[{}]", user(&needle));
    // Low effort: the thinking streams, so the first delta is the first
    // token (at "none" the parser holds the thinking back).
    let low = ",\"reasoning\":{\"effort\":\"low\"}";
    let none = ",\"reasoning\":{\"effort\":\"none\"}";
    let code = super::NEEDLE_CODE;
    let budget = super::NEEDLE_TOKENS;
    let f1 = fetch(
        o.listen,
        "POST",
        "/v1/responses",
        Some(&request(alias, low, &turn1, budget)),
    )
    .map_err(io)?;
    let (s1, ok1, j1) = judged("needle turn 1 (cold)", &f1, &[], &|j| {
        j.joined("response.output_text.delta", "delta")
            .contains(code)
    });
    let answer1 = j1.as_ref().map_or_else(String::new, |j| {
        j.joined("response.output_text.delta", "delta")
    });
    let turn2 = format!(
        "[{},{{\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":{}}}]}},{}]",
        user(&needle),
        text(&answer1),
        user("Repeat the secret code once more, and nothing else.")
    );
    let f2 = fetch(
        o.listen,
        "POST",
        "/v1/responses",
        Some(&request(alias, low, &turn2, budget)),
    )
    .map_err(io)?;
    let input1 = j1
        .as_ref()
        .and_then(|j| j.usage_number(&["input_tokens"]))
        .unwrap_or(0);
    let (s2, ok2, j2) = judged("needle turn 2 (warm)", &f2, &[], &|j| {
        j.joined("response.output_text.delta", "delta")
            .contains(code)
    });
    let cached = j2
        .as_ref()
        .and_then(|j| j.usage_number(&["input_tokens_details", "cached_tokens"]))
        .unwrap_or(0);
    let (cold, warm) = (
        f1.first_delta_ms.unwrap_or(f64::INFINITY),
        f2.first_delta_ms.unwrap_or(f64::INFINITY),
    );
    let speedup = cold / warm;
    // The step's bar: at least 32,000 prompt tokens reused, the warm first
    // token under a second and over 30 times sooner than the cold one.
    let warm_ok = cached >= 32_000 && warm < 1000.0 && speedup > 30.0;
    eprintln!(
        "needle: turn 1 {input1} tokens, first delta {cold:.0} ms; turn 2 {cached} cached, first delta {warm:.0} ms ({speedup:.1}x); warm pass {warm_ok}"
    );
    pass &= ok1 && ok2 && warm_ok;
    fields.push((
        "needle_two_turn",
        object(&[
            ("turn1", s1),
            ("turn2", s2),
            ("turn1_input_tokens", input1.to_string()),
            ("turn2_cached_tokens", cached.to_string()),
            ("cold_first_delta_ms", num(cold)),
            ("warm_first_delta_ms", num(warm)),
            ("speedup", num(speedup)),
            ("warm_pass", warm_ok.to_string()),
        ]),
    ));

    // Overlap a short request with an active long answer.
    let long = request(
        alias,
        none,
        &format!(
            "[{}]",
            user("Write a long story about a lighthouse keeper, at least 600 words.")
        ),
        768,
    );
    let addr = o.listen;
    let held = std::thread::spawn(move || fetch(addr, "POST", "/v1/responses", Some(&long)));
    let start = Instant::now();
    let mut overlap = None;
    while start.elapsed().as_secs() < 60 && !held.is_finished() {
        let health = fetch(addr, "GET", "/health", None).map_err(io)?;
        let state = String::from_utf8_lossy(&health.body);
        if health.status != 200 {
            break;
        }
        if state.contains("\"busy\":true") {
            let next = fetch(
                addr,
                "POST",
                "/v1/responses",
                Some(&request(alias, none, &ask, 16)),
            )
            .map_err(io)?;
            let ok = if state.contains("\"max_queue\":0") {
                next.status == 503
                    && String::from_utf8_lossy(&next.body).contains("\"code\":\"busy\"")
            } else {
                next.status == 200 && check_stream(&next.body, &[]).is_ok()
            };
            overlap = Some((next.status, ok));
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    let first = held
        .join()
        .map_err(|_| bad("the held request's thread"))?
        .map_err(io)?;
    let (sl, okl, _) = judged("held long answer", &first, &[], &|_| true);
    let (status, overlap_ok) = overlap.unwrap_or_default();
    eprintln!("overlapping request: {status} pass {overlap_ok}");
    pass &= overlap_ok && okl;
    fields.push((
        "overlap",
        object(&[
            ("held", sl),
            ("status", status.to_string()),
            ("pass", overlap_ok.to_string()),
        ]),
    ));
    fields.push(("pass", pass.to_string()));
    Ok((object(&fields), pass))
}

/// Minimal single-merged-cell image for warming the streaming CUDA vision
/// tower and faulting host-resident `mmproj` pages at server start-up.
fn vision_warmup_image(spec: &VisionSpec) -> Result<PreprocessedImage, Refusal> {
    let side = spec
        .patch_size
        .checked_mul(spec.spatial_merge)
        .and_then(|s| u32::try_from(s).ok())
        .filter(|&s| s > 0)
        .ok_or_else(|| bad("vision warm-up cell size"))?;
    let bytes = usize::try_from(side)
        .ok()
        .and_then(|s| s.checked_mul(s))
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| bad("vision warm-up image size"))?;
    let rgb = RgbImage::new(side, side, vec![0; bytes])
        .map_err(|e| bad(format!("vision warm-up image: {e}")))?;
    preprocess_image(spec, &rgb).map_err(|e| bad(format!("vision warm-up preprocess: {e}")))
}

#[cfg(test)]
mod tests {
    use super::vision_warmup_image;
    use slipstone_engine::inkling2::vision::VisionSpec;

    fn sample_spec() -> VisionSpec {
        VisionSpec {
            projection_dim: 128,
            image_size: 400,
            patch_size: 20,
            embed_dim: 64,
            ffn_dim: 128,
            blocks: 2,
            heads: 4,
            spatial_merge: 2,
            layer_norm_eps: 1e-6,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
        }
    }

    #[test]
    fn vision_warmup_image_builds_one_merged_cell() -> Result<(), super::Refusal> {
        let spec = sample_spec();
        let pre = vision_warmup_image(&spec)?;
        let expected_side = spec.patch_size * spec.spatial_merge;
        assert_eq!(pre.width(), expected_side);
        assert_eq!(pre.height(), expected_side);
        assert_eq!(pre.merged_w(), 1);
        assert_eq!(pre.merged_h(), 1);
        assert_eq!(pre.patch_count(), spec.spatial_merge * spec.spatial_merge);
        Ok(())
    }

    #[test]
    fn vision_warmup_image_refuses_zero_cell_size() {
        let mut spec = sample_spec();
        spec.patch_size = 0;
        assert!(vision_warmup_image(&spec).is_err());
    }
}
