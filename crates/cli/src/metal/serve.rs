//! `slipstone serve` and `slipstone check` on Metal: the engine behind the
//! OpenAI-style server (`inkling2::serve`, the same one the CUDA runner
//! serves), and the live check that talks to it.
//!
//! `serve --model <dir> [--bind 127.0.0.1:8080] [--allow-remote] [--api-key
//! <key>] [--alias inkling-2-mini]
//! [--ctx-size 262144] [--max-rows 512] [--max-output-tokens 16384]
//! [--max-queue 8] [--queue-timeout-s 60]
//! [--draft-gguf <dspark.gguf>] [--draft dspark|lookup|none] [--draft-len
//! N|auto] [--mmproj <mmproj.gguf>] [--image-rows 16384] [--cache-slots 4]
//! [--guided speculative|steps|check] [--stdin-shutdown] [--out <json>]`
//! loads the model once, warms it with
//! one short answer, then serves until SIGINT, SIGTERM, or stdin ending/reading
//! `quit` (with `--stdin-shutdown`), and reports what it served. Both the leading
//! system/tool prefix boundary (when multi-slot) and each prompt's end are
//! kept as checkpoints (the convolution states and the sliding-window
//! rings, and the drafter's rings and feature; the global rows stay in
//! place), up to `--cache-slots`, so both multi-turn continuations and new
//! conversations sharing a system prompt prefill only their new tokens. With `--mmproj` the server takes PNG and
//! JPEG `input_image` parts (`images`: a front on the listen address
//! rewrites them for the wire; the Metal `inkling2v` tower encodes each
//! image once into the engine's `--image-rows` image rows). With `--draft-gguf` (the default then
//! `--draft dspark`) the decode runs by the `dspark` drafter's rounds,
//! verified as one pass each; with `--draft lookup` by verified blocks of
//! prompt-lookup guesses: either way the same tokens as greedy decoding,
//! the drafts only proposing. A `text.format: json_schema` request decodes
//! by the same verified rounds held to its schema's guide
//! (`speculate_guided`: the schema's forced tokens or the drafter's guess as
//! the draft, each row's GPU greedy token taken when the guide allows it, a
//! row's logits read back only where it does not; the vocabulary indexed
//! once at start, `schema_fast::VocabIndex`): the tokens of one
//! `AnswerGuide::pick` a pass, which `--guided steps` decodes instead, and
//! `--guided check` decodes both ways and compares token for token. A request
//! that samples (a temperature over zero, a cut or seed that implies one),
//! sets a penalty, or requests `logprobs` decodes one pass a token from each
//! pass's logits instead (`Metal2::decode_sampled`): plain greedy with
//! `logprobs` ranks raw finite logits before softcapping to match device
//! `argmax_chunks` and `guided_steps`, while sampled/penalized requests
//! soft-cap, penalize, hold to the schema's guide when present, and draw at
//! the token's position under its seed (`slipstone_engine::sampling`).
//!
//! `check --bind <addr> [--alias <alias>] [--model <dir>] [--needle-tokens
//! 32768] [--image-png <png>] [--image-jpeg <jpg>] [--out <json>]` sends
//! the live check's requests (health, models, a text and reasoning answer,
//! a structured answer under a one-field reply schema and one of several
//! typed fields, a PNG of a blue square on yellow and a second turn about
//! it (warm), the same as a JPEG, a tool call and its answer, a two-turn
//! needle conversation cold then warm, an overlapping request) and checks every
//! stream event by event.
#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::io::BufRead as _;
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, mpsc};
use std::time::Instant;

use slipstone_engine::Refusal;
use slipstone_engine::inkling2::metal::IMAGE_BASE;
use slipstone_engine::inkling2::metal::dflash2::{
    DFlash2MetalCheckpoint, MetalDFlash2Drafter, prefill_dflash2, speculate_dflash2,
    speculate_guided_dflash2,
};
use slipstone_engine::inkling2::metal::dspark::{DsparkMetal, DsparkMetalCheckpoint};
use slipstone_engine::inkling2::metal::engine::{Inkling2MetalEngine, MetalCheckpoint};
use slipstone_engine::inkling2::metal::speculate::{
    DraftLen, DraftModel, GuidedStats, guided_steps, prefill_flushed, speculate, speculate_guided,
};
use slipstone_engine::inkling2::metal::vision::MetalVision;
use slipstone_engine::inkling2::schema::AnswerGuide;
use slipstone_engine::inkling2::schema_fast::{SpeculativeGuide, VocabIndex};
use slipstone_engine::inkling2::serve::{
    self as wire, Control, Generated, Model, PrefixCache, ServeConfig, StreamSinkEvent,
    check_stream, fetch,
};
use slipstone_engine::sampling::{
    History, Sampler, SamplingOptions, TokenLogprob, compute_token_logprob, sample_guided_scores,
};
use slipstone_text::api::ThinkBudgetFrame;
use slipstone_text::go_json::{self, Json};
use slipstone_text::renderers::PromptSegment;
use slipstone_text::think_budget::{ThinkBudgetConfig, new_think_budget_with};
use slipstone_text::tokenizer::Tokenizer;

use super::images::{self, Images, Segment};
use super::{
    Args, NEEDLE_CODE, NEEDLE_TOKENS, Text, bad, filler, load, load_text, lookup_draft, num, obj,
    report, rss_bytes, swap_used, text,
};

/// Checkpoints kept for the warm prefix by default (`--cache-slots`): the
/// last four prompts' ends (a conversation's turn and the one before, for
/// two conversations taking turns).
const SLOTS: usize = 4;

/// Image rows kept on the GPU by default (`--image-rows`): four images of
/// the tower's largest (`INKLING2V_TOKENS_MAX` rows each).
const IMAGE_ROWS: usize = 4 * 4096; // four of llama.cpp's inkling2v image-token limit

/// Output tokens the check's text and tool answers may take (thinking at
/// low effort, then the answer).
const ANSWER_TOKENS: usize = 1 << 10;

/// Output tokens an image answer may take (its hidden thinking, then the
/// two colours).
const IMAGE_TOKENS: usize = 256;

/// How the server's model decodes a plain (unguided) answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decode {
    /// One greedy step a pass.
    Plain,
    /// Verified blocks of prompt-lookup guesses, this many a round.
    Lookup(usize),
    /// The `dspark` drafter's rounds, verified.
    Dspark(DraftLen),
    /// The NVFP4 `DFlash2` drafter's rounds, verified.
    DFlash2(DraftLen),
}

enum DrafterCheckpoint {
    Dspark(DsparkMetalCheckpoint),
    DFlash2(DFlash2MetalCheckpoint),
}

/// How a structured (`json_schema`) answer decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Guided {
    /// One `AnswerGuide::pick` a pass, its logits read back (the first
    /// guided decoder).
    Steps,
    /// Verified rounds held to the guide (`speculate_guided`).
    Speculative,
    /// Both, compared token for token; the steps' answer is served.
    Check,
}

/// The structured answers' figures, by way.
#[derive(Clone, Debug, Default)]
struct GuidedTally {
    answers: usize,
    /// Per way (speculative, steps): tokens, decode seconds, logit
    /// readbacks, verify passes.
    tokens: [usize; 2],
    decode_s: [f64; 2],
    readbacks: [usize; 2],
    rounds: [usize; 2],
    /// `--guided check`: answers compared, and those token for token the
    /// same.
    checked: usize,
    same: usize,
}

/// The engine as the server's model: greedy decoding (or verified blocks
/// of prompt-lookup or `dspark` drafts, the same tokens; or, under a JSON
/// schema's guide, a token a step from the step's logits), the warm prefix
/// restored from checkpoints of the engine and the drafter.
struct Metal2<'a> {
    system_prefix_hint: Option<usize>,
    engine: Inkling2MetalEngine,
    drafter: Option<DsparkMetal>,
    dflash2: Option<MetalDFlash2Drafter>,
    /// The adaptive draft length's measurements, kept across requests.
    model: DraftModel,
    cps: Vec<Option<(MetalCheckpoint, Option<DrafterCheckpoint>)>>,
    cache: PrefixCache,
    text: &'a Text,
    decode: Decode,
    /// Every token's bytes (an end token's none), for the guide.
    pieces: Vec<Vec<u8>>,
    /// The pieces indexed for the guide's fast choice (built once).
    vocab: VocabIndex,
    guided: Guided,
    tally: GuidedTally,
    /// The vision tower and the images' state (`--mmproj`).
    vision: Option<(MetalVision, Arc<Images>)>,
    /// Images encoded, and their wall seconds.
    encoded: (usize, f64),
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

impl Metal2<'_> {
    fn restore(&mut self, prompt: &[u32]) -> Result<usize, Refusal> {
        let plan = self.cache.plan(prompt);
        match plan
            .slot
            .and_then(|i| self.cps.get(i))
            .and_then(Option::as_ref)
        {
            Some((cp, dcp)) => {
                self.engine.restore(cp)?;
                match (&mut self.drafter, &mut self.dflash2, dcp) {
                    (Some(d), _, Some(DrafterCheckpoint::Dspark(c))) => d.restore(c)?,
                    (_, Some(df), Some(DrafterCheckpoint::DFlash2(c))) => df.restore(c)?,
                    (None, None, None) => {}
                    _ => return Err(bad("a checkpoint without the drafter's")),
                }
            }
            None if plan.from == 0 => {
                self.engine.reset()?;
                if let Some(d) = &mut self.drafter {
                    d.reset();
                }
                if let Some(df) = &mut self.dflash2 {
                    df.reset();
                }
            }
            None => return Err(bad("a warm prefix without its checkpoint")),
        }
        Ok(plan.from)
    }

    /// Encode the images whose rows `rows` holds and the GPU does not yet
    /// (each by the tower, into the engine's image rows).
    fn encode_images(&mut self, rows: &[u32]) -> Result<(), Refusal> {
        let Some((tower, images)) = &mut self.vision else {
            return Ok(());
        };
        let serials: HashSet<u64> = rows
            .iter()
            .filter(|&&t| t >= IMAGE_BASE)
            .map(|&t| u64::from(t - IMAGE_BASE))
            .collect();
        if serials.is_empty() {
            return Ok(());
        }
        let kept = self.engine.image_rows() as u64;
        let mut pending = images.pending(&serials).into_iter();
        while let Some((serial, img)) = pending.next() {
            let t = Instant::now();
            let done = tower.encode(self.engine.device(), &img).and_then(|e| {
                if e.dim == self.engine.config().hidden {
                    self.engine
                        .write_image_rows((serial % kept.max(1)) as usize, &e.values)
                } else {
                    Err(bad(format!(
                        "image rows of {} for a model of {}",
                        e.dim,
                        self.engine.config().hidden
                    )))
                }
            });
            if let Err(e) = done {
                images.unencoded(serial, img);
                for (rem_serial, rem_img) in pending {
                    images.unencoded(rem_serial, rem_img);
                }
                return Err(e);
            }
            self.encoded.0 += 1;
            self.encoded.1 += t.elapsed().as_secs_f64();
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines, reason = "one decode segment's paths in order")]
    fn decode_segment(
        &mut self,
        prompt: &[u32],
        first: u32,
        limit: usize,
        (mut guide, way): (Option<&mut AnswerGuide>, Guided),
        generated_prefix: &[u32],
        each: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Result<Option<(GuidedStats, usize)>, Refusal> {
        let tokenizer = &self.text.tokenizer;
        let eos = |t: u32| tokenizer.is_eos(t.cast_signed());
        let mut count = 0_usize;
        let mut give = |toks: &[u32]| -> bool {
            count += toks.len();
            each(toks)
        };
        match (
            &mut guide,
            self.decode,
            &mut self.drafter,
            &mut self.dflash2,
        ) {
            (Some(g), Decode::DFlash2(len), _, Some(df)) if way != Guided::Steps => {
                let st = speculate_guided_dflash2(
                    (&mut self.engine, df),
                    first,
                    (limit, len),
                    (g, &self.vocab),
                    &mut self.model,
                    &eos,
                    &mut give,
                )?
                .1;
                Ok(Some((st, count)))
            }
            (Some(g), decode, drafter, _) => {
                let st: GuidedStats = if way == Guided::Steps {
                    guided_steps(&mut self.engine, (g, &self.pieces), limit, &eos, &mut give)?.1
                } else {
                    let (d, len) = match (drafter, decode) {
                        (Some(d), Decode::Dspark(len)) => (Some(d), len),
                        _ => (None, DraftLen::Fixed(1)),
                    };
                    speculate_guided(
                        (&mut self.engine, d),
                        (first, g, &self.vocab),
                        (limit, len),
                        &mut self.model,
                        &eos,
                        &mut give,
                    )?
                    .1
                };
                self.spec_stats.drafted = self
                    .spec_stats
                    .drafted
                    .saturating_add(u64::try_from(st.drafted).unwrap_or(u64::MAX));
                self.spec_stats.accepted = self
                    .spec_stats
                    .accepted
                    .saturating_add(u64::try_from(st.accepted).unwrap_or(u64::MAX));
                self.spec_stats.rounds = self
                    .spec_stats
                    .rounds
                    .saturating_add(u64::try_from(st.rounds).unwrap_or(u64::MAX));
                Ok(Some((st, count)))
            }
            (None, Decode::DFlash2(len), _, Some(df)) => {
                let (_, st) = speculate_dflash2(
                    (&mut self.engine, df),
                    first,
                    (limit, len),
                    &mut self.model,
                    &eos,
                    &mut give,
                )?;
                self.spec_stats.drafted = self
                    .spec_stats
                    .drafted
                    .saturating_add(u64::try_from(st.drafted).unwrap_or(u64::MAX));
                self.spec_stats.accepted = self
                    .spec_stats
                    .accepted
                    .saturating_add(u64::try_from(st.accepted).unwrap_or(u64::MAX));
                self.spec_stats.rounds = self
                    .spec_stats
                    .rounds
                    .saturating_add(u64::try_from(st.rounds).unwrap_or(u64::MAX));
                Ok(None)
            }
            (None, Decode::Dspark(len), Some(d), _) => {
                let (_, st) = speculate(
                    (&mut self.engine, d),
                    first,
                    (limit, len),
                    &mut self.model,
                    &eos,
                    &mut give,
                )?;
                self.spec_stats.drafted = self
                    .spec_stats
                    .drafted
                    .saturating_add(u64::try_from(st.drafted).unwrap_or(u64::MAX));
                self.spec_stats.accepted = self
                    .spec_stats
                    .accepted
                    .saturating_add(u64::try_from(st.accepted).unwrap_or(u64::MAX));
                self.spec_stats.rounds = self
                    .spec_stats
                    .rounds
                    .saturating_add(u64::try_from(st.rounds).unwrap_or(u64::MAX));
                Ok(None)
            }
            (None, decode, _, _) => {
                let k = match decode {
                    Decode::Lookup(k) => k,
                    _ => 0,
                };
                let mut history: Vec<u32> =
                    Vec::with_capacity(prompt.len() + generated_prefix.len() + limit);
                history.extend_from_slice(prompt);
                history.extend_from_slice(generated_prefix);
                let mut next = first;
                'decode: loop {
                    history.push(next);
                    count += 1;
                    if !each(&[next]) || eos(next) || count >= limit {
                        break;
                    }
                    let room = (limit - count).saturating_sub(1).min(k);
                    let guess = if room > 0 {
                        lookup_draft(&history, room)
                    } else {
                        Vec::new()
                    };
                    let mut rows = vec![next];
                    rows.extend_from_slice(&guess);
                    let s = self.engine.forward(&rows, true)?;
                    let mut j = 0;
                    while j < guess.len() && guess.get(j) == s.tokens.get(j) {
                        j += 1;
                    }
                    if !guess.is_empty() {
                        self.engine.rewind(1 + j)?;
                    }
                    for &t in guess.get(..j).unwrap_or_default() {
                        history.push(t);
                        count += 1;
                        if !each(&[t]) || eos(t) || count >= limit {
                            break 'decode;
                        }
                    }
                    next = *s
                        .tokens
                        .get(j)
                        .ok_or_else(|| bad("a pass without its token"))?;
                }
                Ok(None)
            }
        }
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Option<u32>, Refusal> {
        match (&mut self.drafter, &mut self.dflash2) {
            (Some(d), _) => prefill_flushed(&mut self.engine, d, tokens),
            (None, Some(df)) => prefill_dflash2(&mut self.engine, df, tokens),
            (None, None) => self.engine.prefill(tokens),
        }
    }

    fn save_checkpoint(&mut self, prefix: &[u32]) -> Result<(), Refusal> {
        if let Some(i) = self.cache.checkpoint_at(prefix) {
            let cp = self.engine.checkpoint()?;
            let dcp = match (&self.drafter, &self.dflash2) {
                (Some(d), _) => Some(DrafterCheckpoint::Dspark(d.checkpoint()?)),
                (None, Some(df)) => Some(DrafterCheckpoint::DFlash2(df.checkpoint()?)),
                (None, None) => None,
            };
            if let Some(slot) = self.cps.get_mut(i) {
                *slot = Some((cp, dcp));
            }
        }
        Ok(())
    }

    fn softcap_in_place(logits: &mut [f32], cap: f32) {
        if cap > 0.0 {
            for l in logits {
                *l = cap * (*l / cap).tanh();
            }
        }
    }

    /// Match Metal device `argmax_chunks`/`argmax_final` (`msl.rs:3192-3266`):
    /// consider finite logits only (`x.is_finite()`), higher value wins,
    /// `+0.0` beats `-0.0`, then lower token ID wins; fallback `0` if none finite.
    fn finite_raw_argmax(logits: &[f32]) -> u32 {
        let mut best: Option<(u32, f32)> = None;
        for (idx, &x) in logits.iter().enumerate() {
            if !x.is_finite() {
                continue;
            }
            let Ok(id) = u32::try_from(idx) else {
                break;
            };
            let ahead = match best {
                None => true,
                Some((bi, v)) => {
                    if x > v {
                        true
                    } else if x < v {
                        false
                    } else if x.is_sign_negative() != v.is_sign_negative() {
                        v.is_sign_negative()
                    } else {
                        id < bi
                    }
                }
            };
            if ahead {
                best = Some((id, x));
            }
        }
        best.map_or(0, |(id, _)| id)
    }

    /// Pick the next token for Metal host-readback decoding and leave `logits`
    /// soft-capped in place for exact `f64` log-probability computation.
    ///
    /// For plain greedy requests (`sampler.plain_greedy()`), ranks **raw**
    /// finite logits before softcapping so enabling `logprobs` preserves the
    /// exact greedy winner of Metal's device `argmax_chunks`/`argmax_final`
    /// kernel and `guided_steps` (which both rank raw logits prior to softcapping).
    #[allow(clippy::too_many_arguments, reason = "explicit step decode state")]
    fn select_metal_token_and_cap(
        logits: &mut [f32],
        cap: f32,
        guide: Option<&mut AnswerGuide>,
        pieces: &[Vec<u8>],
        eos: &dyn Fn(u32) -> bool,
        sampler: &Sampler,
        history: &History,
        pos: u64,
    ) -> Result<u32, Refusal> {
        if sampler.plain_greedy() {
            let tok = match guide {
                Some(g) => g
                    .pick(logits, pieces, eos)
                    .ok_or_else(|| bad("no token the schema allows"))?,
                None => Self::finite_raw_argmax(logits),
            };
            Self::softcap_in_place(logits, cap);
            return Ok(tok);
        }
        Self::softcap_in_place(logits, cap);
        let scores = history.penalize(sampler, logits);
        match guide {
            Some(g) => sample_guided_scores(g, &scores, pieces, eos, sampler, pos)
                .ok_or_else(|| bad("no token the schema allows")),
            None => Ok(sampler.pick_scores(&scores, pos)),
        }
    }

    /// Decode up to `limit` tokens drawn on the host under `sampler`, after
    /// the last pass (the prompt's, or the previous token's): for plain greedy
    /// requests with `logprobs`, ranks raw head logits before softcapping to
    /// match device greedy argmax identically; for sampled/penalized requests,
    /// soft-caps logits, applies `history` penalties, holds to `guide` when
    /// given, and draws at the token's absolute position under the request's
    /// seed; then one plain pass a token (a drafter's rounds propose greedy
    /// tokens, so they sit out). When `logprobs_top_k` is `Some(k)`, computes
    /// exact `f64` per-token log-probabilities over the step's soft-capped logits.
    fn decode_sampled(
        &mut self,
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
        let eos = |t: u32| tokenizer.is_eos(t.cast_signed());
        let cap = self.engine.config().final_logit_softcapping;
        let mut count = 0_usize;
        loop {
            let mut logits = self.engine.logits(0)?;
            let pos = u64::try_from(self.engine.pos()).map_err(|_| bad("a position past u64"))?;
            let tok = Self::select_metal_token_and_cap(
                &mut logits,
                cap,
                guide.as_deref_mut(),
                &self.pieces,
                &eos,
                sampler,
                &history,
                pos,
            )?;
            let lp = logprobs_top_k.filter(|_| !eos(tok)).map(|top_k| {
                compute_token_logprob(&logits, tok, top_k, |id| {
                    tokenizer.decode_bytes(&[id.cast_signed()])
                })
            });
            history.push(tok);
            count += 1;
            if !each(tok, lp.as_ref()) || eos(tok) || count >= limit {
                break;
            }
            self.engine.forward(&[tok], false)?;
        }
        Ok(())
    }

    /// Decode an answer after `prompt` (a structured one the `way` given,
    /// [`Guided::Steps`] or [`Guided::Speculative`]; a drawn or logprobs one by
    /// host draws under `sampled`): the wire's figures and the tokens.
    #[allow(
        clippy::too_many_lines,
        reason = "one request's decode in order with optional thinking-cap close"
    )]
    fn run(
        &mut self,
        prompt: &[u32],
        max: usize,
        (mut guide, way, sampled, logprobs_top_k): (
            Option<&mut AnswerGuide>,
            Guided,
            Option<Sampler>,
            Option<usize>,
        ),
        think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        emit: &mut dyn FnMut(StreamSinkEvent<'_>) -> bool,
    ) -> Result<(Generated, Vec<u32>), Refusal> {
        let t0 = Instant::now();
        let from = self.restore(prompt)?;
        self.encode_images(prompt.get(from..).unwrap_or_default())?;
        let mut start = from;
        if let Some(end) = self.system_prefix_hint
            && end > start
            && end < prompt.len()
            && self.cps.len() > 1
        {
            self.prefill(&prompt[start..end])?;
            self.save_checkpoint(&prompt[..end])?;
            start = end;
        }
        let first = self
            .prefill(&prompt[start..])?
            .ok_or_else(|| bad("a prompt with nothing to prefill"))?;
        self.save_checkpoint(prompt)?;
        let first_token_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let tokenizer = &self.text.tokenizer;
        let mut budget = think.and_then(|(frame, cfg)| {
            let max_i64 = i64::try_from(max).unwrap_or(i64::MAX);
            new_think_budget_with(cfg, Some(frame), Some(tokenizer), max_i64, max_i64)
        });
        let phase1_limit = budget
            .as_ref()
            .and_then(|b| usize::try_from(b.max_think()).ok())
            .filter(|&m| m > 0 && m < max)
            .unwrap_or(max);
        let mut generated: Vec<u32> = Vec::new();
        let mut alive = true;
        let mut guided_st: Option<GuidedStats> = None;
        {
            let mut emit_tok = |t: u32, lp: Option<&TokenLogprob>| -> bool {
                generated.push(t);
                if let Some(b) = &mut budget {
                    b.observe(t.cast_signed());
                }
                let (piece, is_special) = if tokenizer.is_eos(t.cast_signed()) {
                    (Vec::new(), false)
                } else {
                    let p = tokenizer.decode_bytes(&[t.cast_signed()]);
                    let s = !p.is_empty() && tokenizer.is_special_id(t.cast_signed());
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
            if let Some(s) = &sampled {
                self.decode_sampled(
                    phase1_limit,
                    (
                        guide.as_deref_mut(),
                        s,
                        History::new(prompt, &[]),
                        logprobs_top_k,
                    ),
                    &mut emit_tok,
                )?;
            } else {
                let mut each = |toks: &[u32]| -> bool {
                    for &t in toks {
                        if !emit_tok(t, None) {
                            return false;
                        }
                    }
                    true
                };
                if let Some((st, _)) = self.decode_segment(
                    prompt,
                    first,
                    phase1_limit,
                    (guide.as_deref_mut(), way),
                    &[],
                    &mut each,
                )? {
                    guided_st = Some(st);
                }
            }
        }
        let ended_eos = generated
            .last()
            .is_some_and(|&t| tokenizer.is_eos(t.cast_signed()));
        if alive && !ended_eos && generated.len() < max {
            let fed = self
                .engine
                .pos()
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
                    if close_ids.iter().all(|&tok| probe.take(tok, &self.vocab)) {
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
                        let piece = tokenizer.decode_bytes(&[tok.cast_signed()]);
                        let is_special =
                            !piece.is_empty() && tokenizer.is_special_id(tok.cast_signed());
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
                // A drawn first segment ran the engine alone, a pass a token:
                // the drafter still stands at the prompt's end, so the tail
                // goes through the engine alone too (a flushed prefill needs
                // the two level), its last row's logits kept for the drawn
                // second segment, which never asks the drafter. The
                // checkpoint was taken at the prompt's end, before either
                // segment, with the two level.
                let first2 = if sampled.is_some() {
                    self.engine.prefill(&tail_tokens)?
                } else {
                    match (&mut self.drafter, &mut self.dflash2) {
                        (Some(d), _) => prefill_flushed(&mut self.engine, d, &tail_tokens)?,
                        (None, Some(df)) => prefill_dflash2(&mut self.engine, df, &tail_tokens)?,
                        (None, None) => self.engine.prefill(&tail_tokens)?,
                    }
                }
                .ok_or_else(|| bad("think-cap close with nothing to prefill"))?;
                let prefix_snap = generated.clone();
                let history = History::new(prompt, &generated);
                let mut emit_tok2 = |t: u32, lp: Option<&TokenLogprob>| -> bool {
                    generated.push(t);
                    let (piece, is_special) = if tokenizer.is_eos(t.cast_signed()) {
                        (Vec::new(), false)
                    } else {
                        let p = tokenizer.decode_bytes(&[t.cast_signed()]);
                        let s = !p.is_empty() && tokenizer.is_special_id(t.cast_signed());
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
                if let Some(s) = &sampled {
                    self.decode_sampled(rem, (guide, s, history, logprobs_top_k), &mut emit_tok2)?;
                } else {
                    let mut each2 = |toks: &[u32]| -> bool {
                        for &t in toks {
                            if !emit_tok2(t, None) {
                                return false;
                            }
                        }
                        true
                    };
                    if let Some((st2, _)) = self.decode_segment(
                        prompt,
                        first2,
                        rem,
                        (guide, way),
                        &prefix_snap,
                        &mut each2,
                    )? {
                        if let Some(st) = &mut guided_st {
                            st.rounds += st2.rounds;
                            st.forced_rounds += st2.forced_rounds;
                            st.plain += st2.plain;
                            st.drafted += st2.drafted;
                            st.accepted += st2.accepted;
                            st.readbacks += st2.readbacks;
                            st.draft_s += st2.draft_s;
                            st.verify_s += st2.verify_s;
                        } else {
                            guided_st = Some(st2);
                        }
                    }
                }
            }
        }
        if let Some(st) = guided_st {
            let w = usize::from(way == Guided::Steps);
            self.tally.answers += 1;
            self.tally.tokens[w] += generated.len();
            self.tally.decode_s[w] += t1.elapsed().as_secs_f64();
            self.tally.readbacks[w] += st.readbacks;
            self.tally.rounds[w] += st.rounds;
            eprintln!(
                "guided {}: {} tokens in {} passes ({} forced drafts, {} of {} drafted kept), {} logit readbacks, {:.1} ms",
                if way == Guided::Steps {
                    "steps"
                } else {
                    "speculative"
                },
                generated.len(),
                st.rounds,
                st.forced_rounds,
                st.accepted,
                st.drafted,
                st.readbacks,
                t1.elapsed().as_secs_f64() * 1000.0
            );
        }
        // The rows past the prompt hold the tokens the engine stepped.
        let fed = self.engine.pos().saturating_sub(prompt.len());
        self.cache.stepped(
            generated
                .get(..fed.min(generated.len()))
                .unwrap_or_default(),
        );
        let ended = generated
            .last()
            .is_some_and(|&t| tokenizer.is_eos(t.cast_signed()));
        Ok((
            Generated {
                cached_tokens: from,
                first_token_ms,
                tokens: generated.len(),
                decode_ms: t1.elapsed().as_secs_f64() * 1000.0,
                ended,
            },
            generated,
        ))
    }

    /// A structured answer both ways ([`Guided::Check`]): the speculative
    /// decode first (unsent), then the steps' (sent); whether the tokens
    /// are the same is counted and logged.
    fn checked(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: &mut AnswerGuide,
        think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        emit: &mut dyn FnMut(StreamSinkEvent<'_>) -> bool,
    ) -> Result<(Generated, Vec<u32>), Refusal> {
        let mut spec_guide = guide.clone();
        let (a, spec) = self.run(
            prompt,
            max,
            (Some(&mut spec_guide), Guided::Speculative, None, None),
            think,
            &mut |_| true,
        )?;
        let (b, steps) = self.run(
            prompt,
            max,
            (Some(guide), Guided::Steps, None, None),
            think,
            emit,
        )?;
        let same = spec == steps;
        self.tally.checked += 1;
        self.tally.same += usize::from(same);
        eprintln!(
            "guided check: {} tokens speculative in {:.1} ms, {} by steps in {:.1} ms; same {same}",
            spec.len(),
            a.decode_ms,
            steps.len(),
            b.decode_ms
        );
        Ok((b, steps))
    }
}

impl Metal2<'_> {
    fn encode_metal_segments(t: &Tokenizer, segments: &[Segment]) -> Result<Vec<u32>, String> {
        let mut out = Vec::new();
        if t.add_bos() && t.vocabulary().bos >= 0 {
            let bos = u32::try_from(t.vocabulary().bos)
                .map_err(|_| format!("token {}", t.vocabulary().bos))?;
            out.push(bos);
        }
        for seg in segments {
            match seg {
                Segment::Control(s) => {
                    for id in t.encode(s, false) {
                        out.push(u32::try_from(id).map_err(|_| format!("token {id}"))?);
                    }
                }
                Segment::Text(s) => {
                    for id in t.encode_as_text(s, false) {
                        out.push(u32::try_from(id).map_err(|_| format!("token {id}"))?);
                    }
                }
                Segment::Image { serial, tokens } => out.extend(Images::ids(*serial, *tokens)),
            }
        }
        Ok(out)
    }
}

impl Model for Metal2<'_> {
    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        let t = &self.text.tokenizer;
        let segments = match &self.vision {
            Some((_, images)) => images.split(text)?,
            None => vec![Segment::Control(text.to_owned())],
        };
        Self::encode_metal_segments(t, &segments)
    }

    fn tokenize_turn(&self, turn: &wire::Turn, _rendered: &str) -> Result<Vec<u32>, String> {
        let t = &self.text.tokenizer;
        let prompt_segments = turn.render_segments().map_err(|e| e.message)?;
        let segments = match &self.vision {
            Some((_, images)) => images.split_segments(&prompt_segments)?,
            None => prompt_segments
                .into_iter()
                .map(|seg| match seg {
                    PromptSegment::Control(s) => Segment::Control(s),
                    PromptSegment::Text(s) => Segment::Text(s),
                })
                .collect(),
        };
        Self::encode_metal_segments(t, &segments)
    }

    fn system_prefix_len(&self, turn: &wire::Turn, prompt_tokens: &[u32]) -> Option<usize> {
        wire::inkling_system_prefix_len_segments(turn, prompt_tokens, |segments| {
            let t = &self.text.tokenizer;
            t.encode_segments(segments, t.add_bos())
                .into_iter()
                .map(|id| u32::try_from(id).map_err(|_| format!("token {id}")))
                .collect()
        })
    }

    fn session_prefix_len(&self, turn: &wire::Turn, prompt_tokens: &[u32]) -> Option<usize> {
        wire::inkling_session_prefix_len_segments(turn, prompt_tokens, |segments| {
            let t = &self.text.tokenizer;
            t.encode_segments(segments, t.add_bos())
                .into_iter()
                .map(|id| u32::try_from(id).map_err(|_| format!("token {id}")))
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

    fn set_fast_mode(&mut self, fast: bool) {
        if self.engine.fast_mode() != fast {
            let now = self.engine.set_fast_mode(fast);
            self.cache.forget();
            self.cps.fill_with(|| None);
            eprintln!(
                "switched weight mode -> {}",
                if now { "fast" } else { "standard" }
            );
        }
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
        let r = match (guide, self.guided) {
            (Some(g), Guided::Check) if sampled.is_none() => {
                self.checked(prompt, max, g, think, sink)
            }
            (guide, way) => self.run(prompt, max, (guide, way, sampled, logprobs_k), think, sink),
        };
        self.system_prefix_hint = None;
        match r {
            Ok((generated, tokens)) => {
                self.last_tokens = tokens;
                Ok(generated)
            }
            Err(e) => {
                // The rows and checkpoints are unknown after a failure.
                self.cache.forget();
                self.cps.fill_with(|| None);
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
        (self.decode != Decode::Plain).then_some(self.spec_stats)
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
            .map(|id| {
                u32::try_from(id).map_err(|_| wire::HttpError {
                    status: 400,
                    code: "tokenize",
                    message: format!("token {id}"),
                })
            })
            .collect::<Result<Vec<u32>, wire::HttpError>>()?;
        let turn_start_offset = if close {
            let close_ids: Vec<u32> = t
                .encode_segments(
                    &[PromptSegment::Control(
                        "<|content_model_end_sampling|>".to_owned(),
                    )],
                    false,
                )
                .into_iter()
                .filter_map(|id| u32::try_from(id).ok())
                .collect();
            wire::exact_prefix_len(&close_ids, &tokens)
        } else {
            Some(0)
        };
        Ok((text, tokens, turn_start_offset))
    }
}

/// The serve command's settings.
struct ServeOpts {
    alias: String,
    /// Optional alternate checkpoint whose differing `attn.wo_ud` projections
    /// load alongside the base weights for 0 ms per-request Fast Mode.
    concise_delta: Option<PathBuf>,
    /// Second alias served when `concise_delta` is set (defaults to `<alias>-fast`).
    fast_alias: Option<String>,
    listen: SocketAddr,
    max_output_tokens: usize,
    stdin_shutdown: bool,
    max_queue: usize,
    queue_timeout: std::time::Duration,
    max_sessions: usize,
    soft_reset_watermark: usize,
    soft_reset_keep_tail: usize,
    prefix_timing_floor_ms: u64,
    decode: Decode,
    /// The vision tower's `mmproj` GGUF.
    mmproj: Option<PathBuf>,
    image_rows: usize,
    cache_slots: usize,
    guided: Guided,
    think_budget: ThinkBudgetConfig,
    /// The bearer key every route but `/health` requires, when set.
    api_key: Option<String>,
    /// Optional `x402` v2 seller middleware (off by default).
    x402: Option<slipstone_engine::x402::X402Config>,
    /// Optional co-hosted `EmbeddingGemma-2` text embedding model (`/v1/embeddings`).
    embed: Option<crate::embed_cli::EmbedCoHostOpts>,
}

fn serve(a: &Args, o: &ServeOpts) -> Result<(String, bool), Refusal> {
    let started = Instant::now();
    let swap0 = swap_used();
    let l = load(a)?;
    let mut fields: Vec<(&str, String)> = vec![
        ("device", text(&l.engine.device().name()?)),
        ("load_s", num(l.load_s)),
        ("weight_bytes", l.engine.weight_bytes().to_string()),
        ("kv_bytes", l.engine.kv_bytes().to_string()),
    ];
    let text_side = l.text;
    if matches!(o.decode, Decode::Dspark(_)) != l.drafter.is_some() {
        return Err(bad(
            "--draft dspark needs --draft-gguf, and --draft-gguf --draft dspark",
        ));
    }
    if matches!(o.decode, Decode::DFlash2(_)) != l.dflash2.is_some() {
        return Err(bad(
            "--draft dflash2 needs --dflash2-dir, and --dflash2-dir --draft dflash2",
        ));
    }
    let mut engine = l.engine;
    if let Some(delta_dir) = &o.concise_delta {
        let t = Instant::now();
        let (delta_layers, delta_bytes) = engine.load_wo_delta(&a.checkpoint, delta_dir)?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "concise delta {}: {} wo layers ({:.1} MiB) loaded in {:.1} ms (alias {:?})",
            delta_dir.display(),
            delta_layers,
            delta_bytes as f64 / f64::from(1 << 20),
            ms,
            o.fast_alias.as_deref().unwrap_or("")
        );
        fields.push(("concise_delta", text(&delta_dir.display().to_string())));
        fields.push(("concise_delta_layers", delta_layers.to_string()));
        fields.push(("concise_delta_bytes", delta_bytes.to_string()));
        if let Some(fa) = &o.fast_alias {
            fields.push(("fast_alias", text(fa)));
        }
    }
    let vision = match &o.mmproj {
        Some(path) => {
            let t = Instant::now();
            let tower = MetalVision::open(engine.device(), path)?;
            engine.set_image_rows(o.image_rows)?;
            eprintln!(
                "mmproj {}: {} blocks, {:.0} MiB uploaded in {:.1} s; {} image rows kept",
                path.display(),
                tower.spec().blocks,
                tower.uploaded() as f64 / f64::from(1 << 20),
                t.elapsed().as_secs_f64(),
                o.image_rows
            );
            fields.push(("mmproj", text(&path.display().to_string())));
            fields.push(("image_rows", o.image_rows.to_string()));
            Some((tower, Arc::new(Images::new(o.image_rows))))
        }
        None => None,
    };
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
    let indexed = Instant::now();
    let vocab = VocabIndex::with_width(&pieces, engine.head_rows(), |t| {
        tokenizer.is_eos(t.cast_signed())
    })
    .map_err(|e| bad(format!("the vocabulary's index: {}", e.0)))?;
    let index_ms = indexed.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "vocabulary indexed for structured answers in {index_ms:.1} ms ({:.2} MiB, {} end tokens)",
        vocab.heap_bytes() as f64 / f64::from(1 << 20),
        vocab.end_tokens().len()
    );
    fields.push(("vocab_index_ms", num(index_ms)));
    fields.push(("vocab_index_bytes", vocab.heap_bytes().to_string()));
    let mut model = Metal2 {
        system_prefix_hint: None,
        engine,
        drafter: l.drafter,
        dflash2: l.dflash2,
        model: DraftModel::default(),
        cps: (0..o.cache_slots).map(|_| None).collect(),
        cache: PrefixCache::new(o.cache_slots),
        text: &text_side,
        decode: o.decode,
        pieces,
        vocab,
        guided: o.guided,
        tally: GuidedTally::default(),
        vision,
        encoded: (0, 0.0),
        sampling: SamplingOptions::default(),
        unseeded: 0,
        logprobs_top_k: None,
        last_tokens: Vec::new(),
        spec_stats: wire::SpeculativeStats::default(),
    };
    // Warm-up: one short answer before the first request.
    let warm = Instant::now();
    let ids = model
        .tokenize("<|message_user|><|content_text|>Say hello.<|end_message|>")
        .map_err(bad)?;
    let mut sink = |_: StreamSinkEvent<'_>| true;
    model.run(
        &ids,
        16,
        (None, Guided::Speculative, None, None),
        None,
        &mut sink,
    )?;
    model.cache.forget();
    model.cps.fill_with(|| None);
    model.spec_stats = wire::SpeculativeStats::default();
    eprintln!("warm-up in {:.1} s", warm.elapsed().as_secs_f64());
    let speculative = o.decode != Decode::Plain;
    let mut cfg_s = ServeConfig {
        alias: o.alias.clone(),
        fast_alias: o.fast_alias.clone(),
        ctx_size: a.ctx,
        max_output_tokens: o.max_output_tokens,
        speculative,
        // Metal handles `input_image` parts in `images::front` before the inner wire.
        vision: false,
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
        Some(eo) => Some(eo.load_into_config(&mut cfg_s).map_err(bad)?),
        None => None,
    };
    let queue = Arc::new(wire::ServeQueue::new(cfg_s.max_queue));
    let public =
        TcpListener::bind(o.listen).map_err(|e| bad(format!("listen {}: {e}", o.listen)))?;
    // With images, the wire listens on a loopback port of its own behind
    // the front (`images`), which takes the public address.
    let (listener, front) = match &model.vision {
        Some((tower, images)) => {
            let inner = TcpListener::bind(("127.0.0.1", 0))
                .map_err(|e| bad(format!("listen for the wire: {e}")))?;
            let at = inner
                .local_addr()
                .map_err(|e| bad(format!("the wire's address: {e}")))?;
            let f = images::front(
                public,
                at,
                Arc::clone(images),
                tower.spec().clone(),
                o.api_key.clone(),
                Arc::clone(&queue),
                cfg_s.queue_timeout,
            )
            .map_err(|e| bad(format!("the image front: {e}")))?;
            (inner, Some(f))
        }
        None => (public, None),
    };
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
        "listening on {} as {:?}{} (speculative {speculative}, ctx {}, max output {})",
        o.listen,
        o.alias,
        o.fast_alias
            .as_deref()
            .map_or_else(String::new, |fa| format!(" + {fa:?}")),
        a.ctx,
        o.max_output_tokens
    );
    let signals =
        wire::ShutdownWatcher::spawn(tx.clone()).map_err(|e| bad(format!("signals: {e}")))?;
    let stats = wire::serve_shared_with_embedder(
        listener,
        &cfg_s,
        &mut model,
        embedder.as_deref_mut(),
        (tx, rx),
        &queue,
    );
    drop(signals);
    drop(embedder);
    drop(front);
    let stats = stats.map_err(|e| bad(format!("serve: {e}")))?;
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
    fields.push(("ctx_size", a.ctx.to_string()));
    fields.push(("max_rows", a.max_rows.to_string()));
    fields.push(("speculative", speculative.to_string()));
    fields.push((
        "draft",
        text(match o.decode {
            Decode::Plain => "none",
            Decode::Lookup(_) => "lookup",
            Decode::Dspark(_) => "dspark",
            Decode::DFlash2(_) => "dflash2",
        }),
    ));
    fields.push(("cache_slots", o.cache_slots.to_string()));
    let t = &model.tally;
    fields.push((
        "guided",
        text(match o.guided {
            Guided::Steps => "steps",
            Guided::Speculative => "speculative",
            Guided::Check => "check",
        }),
    ));
    fields.push(("guided_answers", t.answers.to_string()));
    for (w, name) in [(0, "speculative"), (1, "steps")] {
        fields.push((
            if w == 0 {
                "guided_speculative"
            } else {
                "guided_steps"
            },
            obj(&[
                ("way", text(name)),
                ("tokens", t.tokens[w].to_string()),
                ("decode_s", num(t.decode_s[w])),
                ("tok_s", num(t.tokens[w] as f64 / t.decode_s[w].max(1e-9))),
                ("logit_readbacks", t.readbacks[w].to_string()),
                ("passes", t.rounds[w].to_string()),
            ]),
        ));
    }
    fields.push(("guided_checked", t.checked.to_string()));
    fields.push(("guided_same", t.same.to_string()));
    fields.push(("images_encoded", model.encoded.0.to_string()));
    fields.push(("image_encode_s", num(model.encoded.1)));
    fields.push(("generations", stats.generations.to_string()));
    fields.push(("embeddings", stats.embeddings.to_string()));
    fields.push(("refused", stats.refused.to_string()));
    fields.push(("busy", stats.busy.to_string()));
    let busy_503 = if o.max_queue == 0 { stats.busy } else { 0 };
    fields.push(("busy_503", busy_503.to_string()));
    fields.push(("queued", stats.queued.to_string()));
    fields.push(("timed_out", stats.timed_out.to_string()));
    fields.push(("cancelled", stats.cancelled.to_string()));
    fields.push(("rss_bytes", rss_bytes().to_string()));
    fields.push((
        "swap_delta_bytes",
        (i128::from(swap_used()) - i128::from(swap0)).to_string(),
    ));
    drop(model);
    fields.push(("wall_seconds", num(started.elapsed().as_secs_f64())));
    fields.push(("pass", "true".to_owned()));
    Ok((obj(&fields), true))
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

fn first_line(s: &str, n: usize) -> String {
    s.lines().next().unwrap_or("").chars().take(n).collect()
}

/// One judged exchange's summary fields, whether it passed, and the judge.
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
        first_line(&textual, 160)
    );
    let fields = obj(&[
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
                |(n, a)| obj(&[("name", text(&n)), ("arguments", text(&a))]),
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

/// The needle conversation's first user message: filler with the code in
/// the middle, about `tokens` tokens (sized by the tokenizer when given).
fn needle_text(t: Option<&Text>, tokens: usize) -> String {
    let build = |n: usize| {
        let mut body = filler(n);
        body.insert(
            n / 2,
            format!("Remember this carefully: the secret code is {NEEDLE_CODE}."),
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

struct CheckOpts {
    listen: SocketAddr,
    alias: String,
    checkpoint: Option<PathBuf>,
    needle_tokens: usize,
    /// A PNG and a JPEG of a blue square on yellow (the image steps).
    image_png: Option<PathBuf>,
    image_jpeg: Option<PathBuf>,
}

/// Standard base64 with padding.
fn base64(bytes: &[u8]) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(c.get(1).copied().unwrap_or(0)) << 8)
            | u32::from(c.get(2).copied().unwrap_or(0));
        for i in 0..4 {
            if i <= c.len() {
                out.push(char::from(ABC[((n >> (18 - 6 * i)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// A user message of one image (a `data:` URL of `media`) and a question.
fn image_turn(media: &str, bytes: &[u8], ask: &str) -> String {
    format!(
        "{{\"role\":\"user\",\"content\":[{{\"type\":\"input_image\",\"image_url\":{}}},{{\"type\":\"input_text\",\"text\":{}}}]}}",
        text(&format!("data:{media};base64,{}", base64(bytes))),
        text(ask)
    )
}

/// The live check against a running server; the report and whether every
/// step passed.
fn check(o: &CheckOpts) -> Result<(String, bool), Refusal> {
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
        obj(&[
            ("status", h.status.to_string()),
            ("body", text(&hb)),
            ("pass", ok.to_string()),
        ]),
    ));

    let m = fetch(o.listen, "GET", "/v1/models", None).map_err(io)?;
    let mb = String::from_utf8_lossy(&m.body).into_owned();
    let ok = m.status == 200 && mb.contains(&format!("\"id\":{}", text(alias)));
    eprintln!("models: {} {mb} pass {ok}", m.status);
    pass &= ok;
    fields.push((
        "models",
        obj(&[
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
    let low = ",\"reasoning\":{\"effort\":\"low\"}";
    let none = ",\"reasoning\":{\"effort\":\"none\"}";
    let f = fetch(
        o.listen,
        "POST",
        "/v1/responses",
        Some(&request(alias, low, &ask, ANSWER_TOKENS)),
    )
    .map_err(io)?;
    let (s, ok, _) = judged("text and reasoning", &f, &[], &|j| {
        let t = j.joined("response.output_text.delta", "delta");
        t.contains("Paris") && t.contains("391")
    });
    pass &= ok;
    fields.push(("text_reasoning", s));

    // A structured answer under a one-field reply schema, reasoning at low
    // effort: the text one object, asked for one sentence (as the CUDA
    // runner's check asks).
    let one_sentence = format!(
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
        Some(&request(alias, structured, &one_sentence, ANSWER_TOKENS)),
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

    // A structured answer of several typed fields (a string, an integer,
    // an array of integers), reasoning at low effort.
    let facts = format!(
        "[{}]",
        user("Give the capital of France, the product 17 * 23, and the first three prime numbers.")
    );
    let multi = r#","reasoning":{"effort":"low"},"text":{"format":{"type":"json_schema","name":"facts_v1","schema":{"type":"object","properties":{"city":{"type":"string"},"product":{"type":"integer"},"primes":{"type":"array","items":{"type":"integer"}}},"required":["city","product","primes"],"additionalProperties":false},"strict":true}}"#;
    let f = fetch(
        o.listen,
        "POST",
        "/v1/responses",
        Some(&request(alias, multi, &facts, ANSWER_TOKENS)),
    )
    .map_err(io)?;
    let (s, ok, _) = judged("structured fields", &f, &[], &|j| {
        let t = j.joined("response.output_text.delta", "delta");
        let num = |v: &Json| match v {
            Json::Number(n) => n.parse::<i64>().ok(),
            _ => None,
        };
        match &go_json::parse(&t) {
            Ok(Json::Object(m)) => match m.as_slice() {
                [
                    (c, Json::String(city)),
                    (p, product),
                    (q, Json::Array(primes)),
                ] if c == "city" && p == "product" && q == "primes" => {
                    city.contains("Paris")
                        && num(product) == Some(391)
                        && primes.iter().map(num).collect::<Vec<_>>() == [Some(2), Some(3), Some(5)]
                }
                _ => false,
            },
            _ => false,
        }
    });
    pass &= ok;
    fields.push(("structured_fields", s));

    // Images, each a blue square on yellow: the PNG; a second turn about
    // it (the image's ids and the first turn's prefix reused: its prompt
    // all cached); the JPEG.
    let look = "What color is the square in the middle of this picture, and what color is the background? Reply in exactly this form: <square color>; <background color>.";
    let colours = |j: &wire::Judged| {
        let t = j
            .joined("response.output_text.delta", "delta")
            .to_lowercase();
        t.contains("blue") && t.contains("yellow")
    };
    let read = |p: &Option<PathBuf>| -> Result<Option<Vec<u8>>, Refusal> {
        p.as_ref()
            .map(|p| std::fs::read(p).map_err(|e| bad(format!("{}: {e}", p.display()))))
            .transpose()
    };
    let (png, jpeg) = (read(&o.image_png)?, read(&o.image_jpeg)?);
    let usage = |j: &Option<wire::Judged>, p: &[&str]| {
        j.as_ref().and_then(|j| j.usage_number(p)).unwrap_or(0)
    };
    if let Some(png) = &png {
        let first = image_turn("image/png", png, look);
        let f = fetch(
            o.listen,
            "POST",
            "/v1/responses",
            Some(&request(alias, none, &format!("[{first}]"), IMAGE_TOKENS)),
        )
        .map_err(io)?;
        let (s, ok, j) = judged("image png", &f, &[], &colours);
        pass &= ok;
        fields.push(("image_png", s));
        let answer = j.as_ref().map_or_else(String::new, |j| {
            j.joined("response.output_text.delta", "delta")
        });
        let input1 = usage(&j, &["input_tokens"]);
        let turn2 = format!(
            "[{first},{{\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":{}}}]}},{}]",
            text(&answer),
            user("Name the color of the square once more, in one word.")
        );
        let f = fetch(
            o.listen,
            "POST",
            "/v1/responses",
            Some(&request(alias, none, &turn2, IMAGE_TOKENS)),
        )
        .map_err(io)?;
        let (s, ok, j) = judged("image png, second turn", &f, &[], &|j| {
            j.joined("response.output_text.delta", "delta")
                .to_lowercase()
                .contains("blue")
        });
        let cached = usage(&j, &["input_tokens_details", "cached_tokens"]);
        let warm_ok = input1 > 0 && cached >= input1;
        eprintln!(
            "image png: turn 1 {input1} input tokens; turn 2 {cached} cached, warm {warm_ok}"
        );
        pass &= ok && warm_ok;
        fields.push((
            "image_png_turn2",
            obj(&[
                ("turn", s),
                ("turn1_input_tokens", input1.to_string()),
                ("cached_tokens", cached.to_string()),
                ("warm_pass", warm_ok.to_string()),
            ]),
        ));
    } else {
        eprintln!("image png: no --image-png");
        pass = false;
        fields.push(("image_png", "null".to_owned()));
    }
    if let Some(jpeg) = &jpeg {
        let f = fetch(
            o.listen,
            "POST",
            "/v1/responses",
            Some(&request(
                alias,
                none,
                &format!("[{}]", image_turn("image/jpeg", jpeg, look)),
                IMAGE_TOKENS,
            )),
        )
        .map_err(io)?;
        let (s, ok, _) = judged("image jpeg", &f, &[], &colours);
        pass &= ok;
        fields.push(("image_jpeg", s));
    } else {
        eprintln!("image jpeg: no --image-jpeg");
        pass = false;
        fields.push(("image_jpeg", "null".to_owned()));
    }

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
    } else {
        pass = false;
        fields.push(("tool_answer", "null".to_owned()));
    }

    // The two-turn needle: cold, then warm.
    let tok = match &o.checkpoint {
        Some(dir) => Some(load_text(dir)?),
        None => None,
    };
    let needle = needle_text(tok.as_ref(), o.needle_tokens);
    let turn1 = format!("[{}]", user(&needle));
    let f1 = fetch(
        o.listen,
        "POST",
        "/v1/responses",
        Some(&request(alias, low, &turn1, NEEDLE_TOKENS)),
    )
    .map_err(io)?;
    let (s1, ok1, j1) = judged("needle turn 1 (cold)", &f1, &[], &|j| {
        j.joined("response.output_text.delta", "delta")
            .contains(NEEDLE_CODE)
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
        Some(&request(alias, low, &turn2, NEEDLE_TOKENS)),
    )
    .map_err(io)?;
    let input1 = j1
        .as_ref()
        .and_then(|j| j.usage_number(&["input_tokens"]))
        .unwrap_or(0);
    let (s2, ok2, j2) = judged("needle turn 2 (warm)", &f2, &[], &|j| {
        j.joined("response.output_text.delta", "delta")
            .contains(NEEDLE_CODE)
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
    // The CUDA step's bar: at least 32,000 prompt tokens reused, the warm
    // first token under a second and over 30 times sooner than the cold.
    let warm_ok = cached >= 32_000 && warm < 1000.0 && speedup > 30.0;
    eprintln!(
        "needle: turn 1 {input1} tokens, first delta {cold:.0} ms; turn 2 {cached} cached, first delta {warm:.0} ms ({speedup:.1}x); warm pass {warm_ok}"
    );
    pass &= ok1 && ok2 && warm_ok;
    fields.push((
        "needle_two_turn",
        obj(&[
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
        obj(&[
            ("held", sl),
            ("status", status.to_string()),
            ("pass", overlap_ok.to_string()),
        ]),
    ));
    fields.push(("pass", pass.to_string()));
    Ok((obj(&fields), pass))
}

fn addr(v: &str) -> Result<SocketAddr, String> {
    let a: SocketAddr = v.parse().map_err(|e| format!("{v}: {e}"))?;
    if a.ip().is_loopback() {
        Ok(a)
    } else {
        Err(format!("{v}: a loopback address only"))
    }
}

const USAGE_SERVE: &str = "slipstone serve --model <dir> [--bind 127.0.0.1:8080] [--allow-remote] [--api-key <key>] [--alias inkling-2-mini] [--ctx-size 262144] [--max-output-tokens 16384] [--max-rows 128] [--dflash2-dir <dir> [--dflash2-softcap 30.0]] [--draft-gguf <gguf>] [--draft dflash2|dspark|lookup|none] [--draft-len 1..7|auto] [--mmproj <gguf>] [--cache-slots N] [--think-max-fraction F] [--think-reserve-tokens N] [--max-queue 8] [--queue-timeout-s 60] [--max-sessions 0] [--soft-reset-watermark 0] [--soft-reset-keep-tail 0] [--x402-facilitator <url> --x402-network <id> --x402-asset <addr> --x402-pay-to <addr> [--x402-asset-name <name>] [--x402-asset-version <ver>] [--x402-amount N] [--x402-amount-per-1k-tokens N] [--x402-scheme exact] [--x402-timeout-s 5] [--x402-settle-timeout-s 30] [--x402-max-timeout-s 120]] [--stdin-shutdown]";

/// `serve`: the runner's own flags (`--checkpoint`, `--ctx-size`,
/// `--max-rows`, `--exact-prefill`, `--out`) and the server's.
pub(crate) fn serve_main(args: &[String]) -> ExitCode {
    let mut own = Vec::new();
    let mut o = ServeOpts {
        alias: String::new(),
        concise_delta: None,
        fast_alias: None,
        listen: SocketAddr::from(([127, 0, 0, 1], 8_080)),
        max_output_tokens: 1 << 14,
        stdin_shutdown: false,
        max_queue: wire::DEFAULT_MAX_QUEUE,
        queue_timeout: wire::DEFAULT_QUEUE_TIMEOUT,
        max_sessions: 0,
        soft_reset_watermark: 0,
        soft_reset_keep_tail: 0,
        prefix_timing_floor_ms: 0,
        decode: Decode::Plain,
        mmproj: None,
        image_rows: IMAGE_ROWS,
        cache_slots: SLOTS,
        guided: Guided::Speculative,
        think_budget: wire::default_think_budget(),
        api_key: None,
        x402: None,
        embed: None,
    };
    let mut listen = "127.0.0.1:8080".to_owned();
    let mut allow_remote = false;
    let mut x402 = slipstone_engine::x402::X402CliBuilder::default();
    let mut embed = crate::embed_cli::EmbedCoHostBuilder::default();
    let mut draft = String::new();
    let mut think_max_fraction: Option<String> = None;
    let mut think_reserve_tokens: Option<String> = None;
    let mut it = args.iter();
    let mut err = None;
    while let Some(flag) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        let r: Result<(), String> = match flag.as_str() {
            "--alias" => value().map(|v| o.alias = v),
            "--concise-delta" => value().map(|v| o.concise_delta = Some(PathBuf::from(v))),
            "--fast-alias" => value().map(|v| o.fast_alias = Some(v)),
            "--listen" => value().map(|v| listen = v),
            "--allow-remote" => {
                allow_remote = true;
                Ok(())
            }
            "--api-key" => value()
                .and_then(|v| wire::api_key(&v))
                .map(|k| o.api_key = Some(k)),
            "--max-output-tokens" => value()
                .and_then(|v| v.parse().map_err(|e| format!("{flag}: {e}")))
                .map(|n| o.max_output_tokens = n),
            "--draft" => value().map(|v| draft = v),
            "--mmproj" => value().map(|v| o.mmproj = Some(PathBuf::from(v))),
            "--image-rows" => value()
                .and_then(|v| v.parse().map_err(|e| format!("{flag}: {e}")))
                .and_then(|n: usize| {
                    if n > 0 {
                        Ok(n)
                    } else {
                        Err(format!("{flag}: at least 1"))
                    }
                })
                .map(|n| o.image_rows = n),
            "--cache-slots" => value()
                .and_then(|v| v.parse().map_err(|e| format!("{flag}: {e}")))
                .and_then(|n: usize| {
                    if n > 0 {
                        Ok(n)
                    } else {
                        Err(format!("{flag}: at least 1"))
                    }
                })
                .map(|n| o.cache_slots = n),
            "--max-queue" => value()
                .and_then(|v| wire::parse_max_queue(&v))
                .map(|n| o.max_queue = n),
            "--queue-timeout-s" => value()
                .and_then(|v| wire::parse_queue_timeout(&v))
                .map(|d| o.queue_timeout = d),
            "--max-sessions" => value()
                .and_then(|v| wire::parse_max_sessions(&v))
                .map(|n| o.max_sessions = n),
            "--soft-reset-watermark" => value()
                .and_then(|v| wire::parse_soft_reset_watermark(&v))
                .map(|n| o.soft_reset_watermark = n),
            "--soft-reset-keep-tail" => value()
                .and_then(|v| wire::parse_soft_reset_keep_tail(&v))
                .map(|n| o.soft_reset_keep_tail = n),
            "--public-system-cache" => {
                Err("serve: --public-system-cache is only supported on Bonsai models".to_owned())
            }
            "--prefix-timing-floor-ms" => value()
                .and_then(|v| wire::parse_prefix_timing_floor_ms(&v))
                .map(|n| o.prefix_timing_floor_ms = n),
            "--deterministic" => {
                Err("serve: --deterministic is only supported on Bonsai models".to_owned())
            }
            "--stdin-shutdown" => {
                o.stdin_shutdown = true;
                Ok(())
            }
            "--guided" => value().and_then(|v| {
                o.guided = match v.as_str() {
                    "speculative" => Guided::Speculative,
                    "steps" => Guided::Steps,
                    "check" => Guided::Check,
                    other => return Err(format!("--guided {other}: speculative, steps or check")),
                };
                Ok(())
            }),
            "--think-max-fraction" => value().map(|v| think_max_fraction = Some(v)),
            "--think-reserve-tokens" => value().map(|v| think_reserve_tokens = Some(v)),
            "--draft-len" => value().map(|v| {
                own.push(flag.clone());
                own.push(v);
            }),
            _ if flag == "--exact-prefill" => {
                own.push(flag.clone());
                Ok(())
            }
            _ => match x402.take_flag(flag.as_str(), &mut value) {
                Ok(true) => Ok(()),
                Ok(false) => match embed.take_flag(flag.as_str(), &mut value) {
                    Ok(true) => Ok(()),
                    Ok(false) => value().map(|v| {
                        own.push(flag.clone());
                        own.push(v);
                    }),
                    Err(e) => Err(e),
                },
                Err(e) => Err(e),
            },
        };
        if let Err(e) = r {
            err = Some(e);
            break;
        }
    }
    if err.is_none() {
        let env_key = std::env::var_os(wire::API_KEY_ENV);
        match wire::listen_address(&listen, allow_remote).and_then(|a| {
            o.api_key = wire::resolve_api_key(o.api_key.take(), env_key.as_deref())?;
            wire::remote_needs_key(a, o.api_key.as_deref())?;
            o.x402 = x402.build_from_env()?;
            o.embed = embed.build()?;
            Ok(a)
        }) {
            Ok(a) => o.listen = a,
            Err(e) => err = Some(e),
        }
    }
    let parsed = match err {
        Some(e) => Err(e),
        None if o.alias.is_empty() => Err("serve needs --alias".to_owned()),
        None if o.fast_alias.is_some() && o.concise_delta.is_none() => {
            Err("--fast-alias needs --concise-delta".to_owned())
        }
        None => {
            if o.concise_delta.is_some() && o.fast_alias.is_none() {
                o.fast_alias = Some(format!("{}-fast", o.alias));
            }
            if o.fast_alias.as_deref() == Some(o.alias.as_str()) {
                Err("--fast-alias must differ from --alias".to_owned())
            } else {
                wire::resolve_think_budget(
                    think_max_fraction.as_deref(),
                    think_reserve_tokens.as_deref(),
                )
                .and_then(|tb| {
                    o.think_budget = tb;
                    let a = super::parse(&own)?;
                    wire::validate_soft_reset(
                        o.soft_reset_watermark,
                        o.soft_reset_keep_tail,
                        a.ctx,
                        o.max_sessions,
                        false,
                    )?;
                    Ok(a)
                })
            }
        }
    };
    let a = match parsed {
        Ok(a) => a,
        Err(e) => {
            eprintln!("slipstone serve: {e}\nusage: {USAGE_SERVE}");
            return ExitCode::from(2);
        }
    };
    if draft.is_empty() {
        draft.push_str(if a.dflash2_dir.is_some() {
            "dflash2"
        } else if a.draft_gguf.is_some() {
            "dspark"
        } else {
            "none"
        });
    }
    o.decode = match draft.as_str() {
        "none" => Decode::Plain,
        "lookup" => Decode::Lookup(a.draft_len),
        "dspark" => Decode::Dspark(super::draft_len(&a)),
        "dflash2" => Decode::DFlash2(super::draft_len(&a)),
        other => {
            eprintln!("--draft {other}: dflash2, dspark, lookup or none");
            return ExitCode::from(2);
        }
    };
    report(serve(&a, &o), a.out.as_deref())
}

/// `check`.
pub(crate) fn check_main(args: &[String]) -> ExitCode {
    let mut o = CheckOpts {
        listen: SocketAddr::from(([127, 0, 0, 1], 8_080)),
        alias: String::new(),
        checkpoint: None,
        needle_tokens: 32_768,
        image_png: None,
        image_jpeg: None,
    };
    let mut out = None;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let Some(v) = it.next().cloned() else {
            eprintln!("{flag} needs a value");
            return ExitCode::from(2);
        };
        let r = match flag.as_str() {
            "--listen" => addr(&v).map(|a| o.listen = a),
            "--alias" => {
                o.alias = v;
                Ok(())
            }
            "--checkpoint" => {
                o.checkpoint = Some(PathBuf::from(v));
                Ok(())
            }
            "--image-png" => {
                o.image_png = Some(PathBuf::from(v));
                Ok(())
            }
            "--image-jpeg" => {
                o.image_jpeg = Some(PathBuf::from(v));
                Ok(())
            }
            "--needle-tokens" => v
                .parse()
                .map(|n| o.needle_tokens = n)
                .map_err(|e| format!("{flag}: {e}")),
            "--out" => {
                out = Some(v);
                Ok(())
            }
            other => Err(format!("unknown flag {other}")),
        };
        if let Err(e) = r {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    }
    if o.alias.is_empty() {
        eprintln!("slipstone check: --alias is required");
        return ExitCode::from(2);
    }
    report(check(&o), out.as_deref())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    #[test]
    fn metal_greedy_logprobs_ranks_raw_logits_before_softcap() {
        // Adjacent FP32 logits around 30.0 divide to the exact same FP32 value
        // under `x / 30.0`, so softcapping before argmax ties them and picks
        // token 0, whereas Metal device `argmax_chunks` ranks raw logits and
        // picks token 1.
        let lo = f32::from_bits(0x41f0_0001);
        let hi = f32::from_bits(0x41f0_0002);
        let cap = 30.0_f32;
        assert!(hi > lo);
        assert_eq!((lo / cap).to_bits(), (hi / cap).to_bits());

        let mut logits = vec![lo, hi];
        let sampler = SamplingOptions::default().resolve(None, 0);
        assert!(sampler.plain_greedy());
        let history = History::default();
        let eos = |_t: u32| false;
        let tok = Metal2::select_metal_token_and_cap(
            &mut logits,
            cap,
            None,
            &[],
            &eos,
            &sampler,
            &history,
            0,
        )
        .unwrap();
        assert_eq!(
            tok, 1,
            "plain greedy with logprobs must preserve device raw-logit winner"
        );
        // Logits are soft-capped in place afterward for exact logprob scoring.
        let expected_cap = cap * (hi / cap).tanh();
        assert!((logits[1] - expected_cap).abs() < 1e-6);

        // Non-finite +inf must be excluded just like Metal `argmax_chunks` (`isfinite`).
        let mut inf_logits = vec![f32::INFINITY, 1.5_f32, f32::NAN];
        let tok_inf = Metal2::select_metal_token_and_cap(
            &mut inf_logits,
            cap,
            None,
            &[],
            &eos,
            &sampler,
            &history,
            0,
        )
        .unwrap();
        assert_eq!(tok_inf, 1, "Metal device argmax skips +inf and NaN");
    }
}
