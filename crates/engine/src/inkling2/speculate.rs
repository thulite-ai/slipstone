//! The `dspark` drafter beside the target's greedy decode: a prompt
//! prefilled with its taps flushed into the drafter, then rounds of one
//! drafted block each, checked against the target's own greedy tokens.
//!
//! [`shadow`] measures what speculation would accept without changing a
//! token: the target decodes one step a token exactly as plain greedy
//! decoding does, and each round's drafts are compared with the tokens it
//! then chooses. A round at anchor `a` (position `p`) drafts `n` tokens;
//! the target steps `a` and each matching draft, flushing every step's
//! taps; the first mismatch (or the `n`-th match's next token) is the next
//! round's anchor. So a round commits its accepted drafts and one token of
//! the target's, the count a batched verification of `1 + n` rows commits.
//!
//! [`speculate`] is the speculative decode itself: a round drafts `n`
//! tokens, the target verifies the anchor and the drafts in one batched
//! step ([`Verifier::verify`], every row the decode step's bit for bit),
//! keeps the anchor and the drafts its own choices match
//! ([`Verifier::commit`]), and the next round flushes the kept rows' taps
//! into the drafter before it drafts. The tokens are the greedy tokens
//! exactly; [`DraftLen`] picks `n` each round.
//!
//! [`speculate_guided_from`] is the same decode under a structured
//! answer's guide ([`SpeculativeGuide`]): a round's greedy tokens are taken
//! while the guide allows them and the device's argmax is the host
//! reference's ([`gpu_greedy_is_reference`]); at the first that is not,
//! that one row's logits are read back and the guide's token picked from
//! them ([`select_constrained_token_fast`]), the rows after it dropped as
//! any rejected draft. Drafts the guide refuses are cut, and the bytes it
//! forces drafted instead ([`guided_drafts`]). The tokens are the
//! reference's (a step at a time, every row's logits read) exactly.
//!
//! [`select_constrained_token_fast`]: super::super::schema_fast::select_constrained_token_fast
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "counts over a round's at most eight rows"
)]

use std::time::Instant;

use super::super::p11::{is_chain, is_prefix, plan_main_first};
use super::super::schema_fast::{SpecBatchOutcome, SpeculativeGuide, VocabIndex};
use super::super::tree::{SplitPolicy, verify_tree};
use super::dspark::DsparkDrafter;
use super::{Inkling2CudaEngine, Refusal, StepOutput, Stream, Verifier, bad};
use crate::ffi::cuda::GraphExec;

/// What a shadowed generation drafted and the target accepted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Acceptance {
    /// The generated tokens (the target's greedy choices).
    pub tokens: Vec<u32>,
    /// Rounds drafted.
    pub rounds: usize,
    /// Tokens drafted (rounds times the draft length, the last round's
    /// unchecked tail left out).
    pub drafted: usize,
    /// Drafted tokens the target chose.
    pub accepted: usize,
    /// Rounds by tokens accepted (`[0]` none accepted, ...).
    pub histogram: [usize; 8],
    /// Seconds in the drafter's rounds (sync to drafted tokens read).
    pub draft_s: f64,
    /// Device milliseconds of the drafter's rounds (by events).
    pub draft_device_ms: f64,
    /// Seconds in the target's steps and the drafter's flushes (a shadowed
    /// run), or in its verifications and commits (a speculative one).
    pub target_s: f64,
    /// Seconds from the prefill's end to the last token (a speculative
    /// run's decode time).
    pub decode_s: f64,
    /// Seconds in an adaptive run's plain steps (their flushes included).
    pub plain_s: f64,
    /// Rounds by draft length (`[n]`: rounds that drafted `n`; `[0]`: plain
    /// decode steps an adaptive run took instead of a draft).
    pub lengths: [usize; 8],
    /// Seconds prefilling the prompt (its taps flushed).
    pub prefill_s: f64,
    /// Device milliseconds of the verifications (by events; staged rounds).
    pub verify_device_ms: f64,
    /// Device milliseconds of the commits (by events; staged rounds).
    pub commit_device_ms: f64,
    /// Rounds whose drafted tree branched (not a chain).
    pub tree_rounds: usize,
    /// Rounds whose accepted path left the main path (a branch won).
    pub branch_wins: usize,
    /// Drafted tokens accepted on a branch.
    pub branch_tokens: usize,
}

impl Acceptance {
    /// Accepted drafts over the drafts checked.
    #[must_use]
    pub fn rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }

    /// Tokens a round commits on average (its accepted drafts and one of
    /// the target's).
    #[must_use]
    pub fn per_round(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            (self.accepted + self.rounds) as f64 / self.rounds as f64
        }
    }

    /// A round's mean device milliseconds drafting.
    #[must_use]
    pub fn draft_device_ms(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.draft_device_ms / self.rounds as f64
        }
    }

    /// A round's mean device milliseconds verifying and committing (by
    /// events; 0 for rounds copied synchronously).
    #[must_use]
    pub fn target_device_ms(&self) -> (f64, f64) {
        if self.rounds == 0 {
            (0.0, 0.0)
        } else {
            let r = self.rounds as f64;
            (self.verify_device_ms / r, self.commit_device_ms / r)
        }
    }

    /// A round's mean drafting milliseconds.
    #[must_use]
    pub fn draft_ms(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            1000.0 * self.draft_s / self.rounds as f64
        }
    }

    /// A round's mean milliseconds in the target (verification and commit).
    #[must_use]
    pub fn target_ms(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            1000.0 * self.target_s / self.rounds as f64
        }
    }

    /// Tokens a second after the first (the first is the prefill's).
    #[must_use]
    pub fn decode_tok_s(&self) -> f64 {
        let n = self.tokens.len().saturating_sub(1);
        if n == 0 || self.decode_s <= 0.0 {
            0.0
        } else {
            n as f64 / self.decode_s
        }
    }
}

/// How a speculative round picks its draft length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftLen {
    /// Always `n` (1 to 7).
    Fixed(usize),
    /// At most `n`: the length with the most tokens a millisecond by the
    /// run's own record (each depth's acceptance, given the one before
    /// accepted, and each batch size's verification time), or a plain decode
    /// step when that is faster still (a draft again at least every
    /// [`EXPLORE`] steps, so the record follows the text).
    Adaptive(usize),
}

impl DraftLen {
    /// The longest draft this asks for.
    #[must_use]
    pub const fn max(self) -> usize {
        match self {
            DraftLen::Fixed(n) | DraftLen::Adaptive(n) => n,
        }
    }
}

/// Plain decode steps an adaptive run takes at most between drafts.
pub const EXPLORE: usize = 8;

/// Warm rounds an adaptive run records before it times a plain step.
const WARM_ROUNDS: usize = 3;

/// How much faster (by expected tokens a millisecond) a plain step must be
/// before an adaptive run takes one: a round within this of a plain step
/// drafts, so timing jitter between the two does not flip the choice.
const PLAIN_MARGIN: f64 = 1.05;

/// The most a timed sample moves a record above itself: a sample past this
/// many times the record counts as this many (one round slowed by the host
/// moves the record a fifth of the way at most, not past it).
const SAMPLE_CAP: f64 = 1.25;

/// A verification's cost a row past the first, as a fraction of a one-row
/// verification, for batch sizes not yet timed: the expert banks a row adds
/// dominate it. Inkling 2 Mini's verification graphs on the RTX 5070 Ti took
/// 8.53 ms at one row and 23.54 ms at eight, (23.54 / 8.53 - 1) / 7 = 0.25;
/// the timed sizes replace it as they are recorded.
const ROW_COST: f64 = 0.25;

/// The weight, in drafts, of a depth's prior acceptance: depth 1's prior is
/// [`FIRST_ACCEPT`], each deeper depth's the depth above's estimate, so a
/// run that accepts its first drafts well tries longer ones before it has
/// drafted that deep (a flat prior kept it short).
const PRIOR_DRAFTS: f64 = 10.0;

/// Depth 1's prior acceptance.
const FIRST_ACCEPT: f64 = 0.6;

/// The adaptive length's record: per depth, drafts reached and accepted,
/// and per batch size, the verification's mean milliseconds; the draft's,
/// and a plain step's (its flushes included).
#[derive(Debug)]
struct Chooser {
    reached: [f64; 8],
    taken: [f64; 8],
    verify_ms: [Option<f64>; 9],
    draft_ms: Option<f64>,
    step_ms: Option<f64>,
    warm: usize,
    plain_run: usize,
}

impl Chooser {
    fn new() -> Chooser {
        Chooser {
            reached: [0.0; 8],
            taken: [0.0; 8],
            verify_ms: [None; 9],
            draft_ms: None,
            step_ms: None,
            warm: 0,
            plain_run: 0,
        }
    }

    /// Record a plain step's milliseconds.
    fn record_step(&mut self, ms: f64) {
        Self::ema(&mut self.step_ms, ms);
        self.plain_run += 1;
    }

    /// The next round: a draft length, or 0 for a plain step (once the
    /// draft and verification are timed, when a step is faster, and never
    /// more than [`EXPLORE`] steps in a row).
    fn next(&self, max: usize) -> usize {
        let (n, rate) = self.choose(max);
        if self.warm < WARM_ROUNDS || self.plain_run >= EXPLORE {
            return n;
        }
        match self.step_ms {
            None => 0,
            Some(step) if 1.0 / step > PLAIN_MARGIN * rate => 0,
            Some(_) => n,
        }
    }

    /// The record's moving mean with `ms` (capped at [`SAMPLE_CAP`] times
    /// the record).
    fn ema(slot: &mut Option<f64>, ms: f64) {
        *slot = Some(slot.map_or(ms, |v| 0.8 * v + 0.2 * ms.min(SAMPLE_CAP * v)));
    }

    /// Record a round: `n` drafted, `k` accepted, its times (`None`: the
    /// round captured a graph, so its times are left out).
    fn record(&mut self, n: usize, k: usize, times: Option<(f64, f64)>) {
        for d in 1..=n.min(7) {
            if d <= k + 1 {
                self.reached[d] += 1.0;
                if d <= k {
                    self.taken[d] += 1.0;
                }
            }
        }
        if let Some((draft_ms, verify_ms)) = times {
            Self::ema(&mut self.draft_ms, draft_ms);
            Self::ema(&mut self.verify_ms[n + 1], verify_ms);
            self.warm += 1;
        }
        self.plain_run = 0;
    }

    /// A batch's verification time: its own record, else a line through the
    /// nearest recorded sizes on either side, else the nearest one scaled by
    /// [`ROW_COST`].
    fn verify_at(&self, b: usize) -> Option<f64> {
        if let Some(v) = self.verify_ms[b] {
            return Some(v);
        }
        let below = (1..b).rev().find_map(|i| self.verify_ms[i].map(|v| (i, v)));
        let above = (b + 1..9).find_map(|i| self.verify_ms[i].map(|v| (i, v)));
        let rows = |n: usize| 1.0 + ROW_COST * (n - 1) as f64;
        match (below, above) {
            (Some((i, vi)), Some((j, vj))) => {
                Some(vi + (vj - vi) * (b - i) as f64 / (j - i) as f64)
            }
            (Some((i, v)), None) | (None, Some((i, v))) => Some(v * rows(b) / rows(i)),
            (None, None) => None,
        }
    }

    /// The draft length with the most expected tokens a millisecond, at
    /// most `max` (`max` until anything is recorded), and that rate.
    fn choose(&self, max: usize) -> (usize, f64) {
        let Some(draft) = self.draft_ms else {
            return (max, f64::INFINITY);
        };
        let (mut best, mut best_rate) = (max, 0.0);
        let mut chain = 1.0;
        let mut expected = 1.0;
        let mut prior = FIRST_ACCEPT;
        for n in 1..=max {
            prior = (self.taken[n] + PRIOR_DRAFTS * prior) / (self.reached[n] + PRIOR_DRAFTS);
            chain *= prior;
            expected += chain;
            let Some(v) = self.verify_at(n + 1) else {
                continue;
            };
            let rate = expected / (draft + v);
            if rate > best_rate {
                (best, best_rate) = (n, rate);
            }
        }
        (best, best_rate)
    }
}

/// Prefill `prompt` on `engine` at its position (its batched prefill, by
/// `pgraph` when given) with every chunk's taps flushed into `drafter`
/// (only the last positions a drafter layer attends: the rest are
/// skipped). The drafter stands at the engine's position (both reset, or
/// both restored from one checkpoint).
///
/// # Errors
///
/// `Shape` when the drafter and engine stand at other positions; as
/// [`Inkling2CudaEngine::prefill_with_taps`] and the flushes.
pub fn prefill_flushed(
    engine: &mut Inkling2CudaEngine,
    drafter: &mut DsparkDrafter,
    stream: &Stream,
    (pgraph, prompt): (Option<&GraphExec>, &[u32]),
    rows: [usize; 3],
) -> Result<u32, Refusal> {
    Ok(prefill_flushed_with(engine, drafter, stream, (pgraph, prompt), rows, false)?.token)
}

/// [`prefill_flushed`], the last position's logits read back too when
/// `logits` is set (a structured answer's first choice).
///
/// # Errors
///
/// As [`prefill_flushed`].
pub fn prefill_flushed_with(
    engine: &mut Inkling2CudaEngine,
    drafter: &mut DsparkDrafter,
    stream: &Stream,
    (pgraph, prompt): (Option<&GraphExec>, &[u32]),
    rows: [usize; 3],
    logits: bool,
) -> Result<StepOutput, Refusal> {
    if drafter.position() != engine.position() {
        return Err(bad(format!(
            "a drafter at {} beside an engine at {}",
            drafter.position(),
            engine.position()
        )));
    }
    let keep_from = (engine.position() + prompt.len()).saturating_sub(drafter.context_rows());
    let mut on_step = |s: &Stream,
                       taps: super::super::p7::TapSource<'_>,
                       pos: usize,
                       len: usize|
     -> Result<(), Refusal> {
        let start = pos.max(keep_from).min(pos + len);
        drafter.skip(start - pos);
        let mut t = start - pos;
        while t < len {
            let m = (len - t).min(8);
            drafter.flush(s, taps.from_token(t), m)?;
            t += m;
        }
        Ok(())
    };
    engine.prefill_with_taps(stream, pgraph, prompt, logits, rows, &mut on_step)
}

/// Greedy decoding of `prompt` to `max` tokens (or `eos`), each step one
/// replay of `graph`, with `drafter` proposing `n` tokens a round beside
/// it ([`Acceptance`]). The drafter's rounds run by its graphs.
///
/// # Errors
///
/// `Shape` for `n` outside `1..block`; as the prefill, steps and rounds.
#[allow(
    clippy::too_many_arguments,
    reason = "the target's and drafter's parts"
)]
pub fn shadow(
    engine: &mut Inkling2CudaEngine,
    drafter: &mut DsparkDrafter,
    stream: &Stream,
    (graph, pgraph): (&GraphExec, Option<&GraphExec>),
    prompt: &[u32],
    max: usize,
    n: usize,
    eos: &dyn Fn(u32) -> bool,
) -> Result<Acceptance, Refusal> {
    if n == 0 || n >= drafter.spec().block {
        return Err(bad(format!("a draft length of {n}")));
    }
    engine.reset(stream)?;
    drafter.reset();
    let rows = engine.tap_rows(&drafter.spec().taps)?;
    let mut acc = Acceptance::default();
    let t0 = Instant::now();
    let mut anchor = prefill_flushed(engine, drafter, stream, (pgraph, prompt), rows)?;
    acc.prefill_s = t0.elapsed().as_secs_f64();
    'outer: while acc.tokens.len() < max {
        acc.tokens.push(anchor);
        if eos(anchor) || acc.tokens.len() == max {
            break;
        }
        let t = Instant::now();
        let drafted = drafter.round(stream, engine.decode_taps(rows), (0, anchor, n), true)?;
        acc.draft_s += t.elapsed().as_secs_f64();
        acc.draft_device_ms += f64::from(drafter.last_device_ms());
        acc.rounds += 1;
        let t = Instant::now();
        let mut j = 0;
        let mut cur = anchor;
        loop {
            let out = engine.step_persistent(stream, graph, cur, false)?;
            drafter.flush(stream, engine.decode_taps(rows), 1)?;
            let next = out.token;
            if j < n && next == drafted.tokens[j] {
                j += 1;
                acc.tokens.push(next);
                if eos(next) || acc.tokens.len() == max {
                    acc.target_s += t.elapsed().as_secs_f64();
                    acc.accepted += j;
                    acc.drafted += j;
                    acc.histogram[j] += 1;
                    break 'outer;
                }
                cur = next;
            } else {
                anchor = next;
                break;
            }
        }
        acc.target_s += t.elapsed().as_secs_f64();
        acc.accepted += j;
        acc.drafted += n;
        acc.histogram[j] += 1;
    }
    // The last flush ends before the drafter is handed back.
    stream.synchronize()?;
    Ok(acc)
}

/// Speculative greedy decoding of `prompt` to `max` tokens (or `eos`): the
/// prompt prefilled with its taps flushed into `drafter` (by `pgraph` when
/// given), then rounds of a drafted block verified by `verifier` in one
/// batched step and its matching prefix kept, or (an adaptive run's choice)
/// plain decode steps by `graph` with their taps flushed. The tokens are
/// plain greedy decoding's exactly. Every graph is captured on first use.
///
/// # Errors
///
/// `Shape` for a draft length outside `1..block` or past seven; as the
/// prefill, rounds, verifications and commits.
#[allow(
    clippy::too_many_arguments,
    reason = "the target's, verifier's and drafter's parts"
)]
pub fn speculate(
    engine: &mut Inkling2CudaEngine,
    drafter: &mut DsparkDrafter,
    verifier: &mut Verifier,
    stream: &Stream,
    (graph, pgraph): (&GraphExec, Option<&GraphExec>),
    prompt: &[u32],
    max: usize,
    len: DraftLen,
    eos: &dyn Fn(u32) -> bool,
) -> Result<Acceptance, Refusal> {
    let top = len.max();
    if top == 0 || top >= drafter.spec().block || top + 1 > super::super::p7::MAX_BATCH_ROWS {
        return Err(bad(format!("a draft length of {top}")));
    }
    engine.reset(stream)?;
    drafter.reset();
    verifier.discard();
    let rows = engine.tap_rows(&drafter.spec().taps)?;
    let t0 = Instant::now();
    let anchor = prefill_flushed(engine, drafter, stream, (pgraph, prompt), rows)?;
    let prefill_s = t0.elapsed().as_secs_f64();
    let mut acc = speculate_from(
        (engine, drafter, verifier),
        stream,
        graph,
        anchor,
        (max, len),
        eos,
        &mut |_| true,
    )?;
    acc.prefill_s = prefill_s;
    Ok(acc)
}

/// The decode half of [`speculate`]: from `anchor` (the prefill's greedy
/// token, the engine and drafter at the prompt's end with no rows kept),
/// to `max` tokens or `eos`, handing each token to `emit` as soon as it is
/// chosen (in order, each once; `emit` returning `false` stops the decode
/// after that token). The engine's position counts the tokens it has
/// stepped: the prompt and every emitted token but the last.
///
/// # Errors
///
/// `Shape` for a draft length outside `1..block` or past seven; as the
/// rounds, verifications and commits.
#[allow(
    clippy::too_many_lines,
    reason = "one round's plain or drafted branch, in order"
)]
pub fn speculate_from(
    (engine, drafter, verifier): (&mut Inkling2CudaEngine, &mut DsparkDrafter, &mut Verifier),
    stream: &Stream,
    graph: &GraphExec,
    mut anchor: u32,
    (max, len): (usize, DraftLen),
    eos: &dyn Fn(u32) -> bool,
    emit: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<Acceptance, Refusal> {
    let top = len.max();
    if top == 0 || top >= drafter.spec().block || top + 1 > super::super::p7::MAX_BATCH_ROWS {
        return Err(bad(format!("a draft length of {top}")));
    }
    verifier.discard();
    let rows = engine.tap_rows(&drafter.spec().taps)?;
    let mut acc = Acceptance::default();
    // Trees when the drafter asks for them and both sides run them.
    let tree = drafter
        .tree_settings()
        .filter(|_| drafter.runs_trees() && verifier.runs_trees(engine));
    let t1 = Instant::now();
    let mut chooser = Chooser::new();
    // Rows of the last verification kept and not yet flushed.
    let mut kept = 0;
    // The (flush, draft) rounds and batch sizes run before (their graphs
    // captured, so their times count).
    let mut ran = [[false; 8]; 9];
    let mut verified = [false; 9];
    let mut ids = Vec::with_capacity(8);
    while acc.tokens.len() < max {
        acc.tokens.push(anchor);
        if !emit(&[anchor]) || eos(anchor) || acc.tokens.len() == max {
            break;
        }
        let room = (max - acc.tokens.len()).saturating_sub(1);
        let want = match len {
            DraftLen::Fixed(n) => n,
            DraftLen::Adaptive(n) => chooser.next(n),
        };
        if want == 0 || room == 0 {
            // A plain step: the kept rows flushed, the anchor stepped and
            // its taps flushed.
            let t = Instant::now();
            if kept > 0 {
                let taps = verifier
                    .taps(engine, rows)
                    .ok_or_else(|| bad("an engine without the batched prefill"))?;
                drafter.flush(stream, taps, kept)?;
                kept = 0;
            }
            let out = engine.step_persistent(stream, graph, anchor, false)?;
            drafter.flush(stream, engine.decode_taps(rows), 1)?;
            stream.synchronize()?;
            let step_s = t.elapsed().as_secs_f64();
            acc.plain_s += step_s;
            acc.lengths[0] += 1;
            chooser.record_step(1000.0 * step_s);
            anchor = out.token;
            continue;
        }
        let n = want.min(room).max(1);
        let t = Instant::now();
        let taps = if kept > 0 {
            verifier
                .taps(engine, rows)
                .ok_or_else(|| bad("an engine without the batched prefill"))?
        } else {
            engine.decode_taps(rows)
        };
        // After a verification the round waits on its end alone, so the
        // commit queued since runs beside it (on the drafter's lane).
        let after = (kept > 0).then(|| verifier.verified());
        let drafted = if tree.is_some() {
            drafter.round_tree(stream, after, taps, (kept, anchor, n))?
        } else {
            drafter.round_after(stream, after, taps, (kept, anchor, n), true)?
        };
        let draft_s = t.elapsed().as_secs_f64();
        acc.draft_s += draft_s;
        acc.draft_device_ms += f64::from(drafter.last_device_ms());
        acc.rounds += 1;
        acc.lengths[n] += 1;
        let t = Instant::now();
        // The round's emitted drafts (the target's own choices) and its
        // bonus token.
        let (k, bonus) = if let Some(ts) = tree {
            // A tree of the round's rows (the anchor and n): the main path
            // first, a branch where the drafter is unsure.
            let policy = SplitPolicy {
                nodes: n + 1,
                min_ratio: ts.min_ratio,
                max_split_depth: ts.max_split_depth,
            };
            let (plan, _) = plan_main_first(anchor, &drafted.steps, &drafted.branches, policy)?;
            let best = verifier.verify_tree(engine, stream, &plan, true)?;
            let c = verify_tree(&plan, &best)?;
            verifier.commit_tree(engine, stream, &c)?;
            let k = c.accepted_drafts();
            acc.tree_rounds += usize::from(!is_chain(&plan));
            if !is_prefix(&c) {
                acc.branch_wins += 1;
                acc.branch_tokens += k;
            }
            ids.clear();
            ids.extend_from_slice(&c.emitted_tokens);
            (
                k,
                c.bonus()
                    .ok_or_else(|| bad("a tree commit without its bonus"))?,
            )
        } else {
            ids.clear();
            ids.push(anchor);
            ids.extend_from_slice(&drafted.tokens);
            let best = verifier.verify(engine, stream, &ids, true)?;
            let k = drafted
                .tokens
                .iter()
                .zip(&best)
                .take_while(|(d, b)| d == b)
                .count();
            verifier.commit(engine, stream, k + 1)?;
            ids.clear();
            ids.extend_from_slice(&drafted.tokens[..k]);
            ids.push(best[k]);
            (k, best[k])
        };
        let (vms, cms) = verifier.last_device_ms();
        acc.verify_device_ms += f64::from(vms);
        acc.commit_device_ms += f64::from(cms);
        let verify_s = t.elapsed().as_secs_f64();
        acc.target_s += verify_s;
        acc.accepted += k;
        acc.drafted += n;
        acc.histogram[k] += 1;
        let warm = ran[kept][n] && verified[n + 1];
        ran[kept][n] = true;
        verified[n + 1] = true;
        chooser.record(n, k, warm.then_some((1000.0 * draft_s, 1000.0 * verify_s)));
        kept = k + 1;
        let mut ended = false;
        for &d in &ids[..k] {
            acc.tokens.push(d);
            if !emit(&[d]) || eos(d) || acc.tokens.len() == max {
                ended = true;
                break;
            }
        }
        if ended {
            break;
        }
        anchor = bonus;
    }
    // Flush any remaining verified rows so the drafter stays aligned with the
    // engine if the caller resumes generation (e.g. after a thinking-cap close).
    if kept > 0 {
        let taps = verifier
            .taps(engine, rows)
            .ok_or_else(|| bad("an engine without the batched prefill"))?;
        drafter.flush(stream, taps, kept)?;
    }
    // The last commit ends before the engine is handed back: its states
    // are the next reset's or checkpoint's to overwrite or copy.
    stream.synchronize()?;
    acc.decode_s = t1.elapsed().as_secs_f64();
    Ok(acc)
}

/// Whether the device's greedy token over a row, whose largest logit
/// (NaN ranked as `-inf`, ties to the lower id) is `best`, is the host
/// reference's ([`super::super::schema_fast::greedy_token`]: the highest
/// finite logit by [`f32::total_cmp`], ties to the lower id). It is when
/// `best` is finite and not zero: no `+inf` beats it, NaNs and `-inf` rank
/// below it on both sides, and the logits equal to it are its bits, so
/// both take the lowest such id. A zero (where the device ties `+0.0` with
/// `-0.0`) or a non-finite best needs the row itself.
#[must_use]
pub fn gpu_greedy_is_reference(best: f32) -> bool {
    best.is_finite() && best != 0.0
}

/// What a verified batch under a guide keeps ([`guided_round`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuidedRound {
    /// The batch's greedy tokens the guide took (`best[..taken]`).
    pub taken: usize,
    /// Whether the last taken is an end token (the answer whole).
    pub finished: bool,
    /// The row whose logits choose the next token: the first greedy token
    /// the guide refused, or whose device choice may not be the
    /// reference's (`None`: the last taken is the next anchor).
    pub need_row: Option<usize>,
    /// Rows to commit (the anchor and the drafts kept).
    pub commit: usize,
}

/// A verified batch under `guide`: `drafts` the batch's rows after its
/// anchor, `best` and `scores` each row's greedy token and its logit
/// ([`super::Verifier::verify_scored`]). The drafts matching the greedy
/// tokens, and the greedy token after them, are taken in turn while each
/// row's choice is the reference's ([`gpu_greedy_is_reference`]) and the
/// guide allows it ([`SpeculativeGuide::verify_greedy_batch`]); the guide
/// is stepped by every token taken.
pub fn guided_round(
    guide: &mut SpeculativeGuide,
    index: &VocabIndex,
    drafts: &[u32],
    (best, scores): (&[u32], &[f32]),
) -> GuidedRound {
    let k = drafts.iter().zip(best).take_while(|(d, b)| d == b).count();
    let rows = (k + 1).min(best.len());
    let exact = scores
        .iter()
        .take(rows)
        .take_while(|&&l| gpu_greedy_is_reference(l))
        .count();
    let batch = best.get(..exact).unwrap_or_default();
    match guide.verify_greedy_batch(batch, index) {
        SpecBatchOutcome::AllAccepted {
            count,
            finished: true,
        } => GuidedRound {
            taken: count,
            finished: true,
            need_row: None,
            commit: count,
        },
        SpecBatchOutcome::AllAccepted { count, .. } if count == k + 1 => GuidedRound {
            taken: count,
            finished: false,
            need_row: None,
            commit: count,
        },
        SpecBatchOutcome::AllAccepted { count: j, .. }
        | SpecBatchOutcome::NeedConstrained { accepted_prefix: j } => GuidedRound {
            taken: j,
            finished: false,
            need_row: Some(j),
            commit: j + 1,
        },
    }
}

/// A round's drafts under `guide`, appended to `out`: the drafter's
/// `drafted` (at most `n`) while the guide allows them in turn, then, when
/// it refused one, the tokens of the bytes it forces after those
/// ([`SpeculativeGuide::forced_draft_tokens`]) up to `n` in all. The forced
/// tokens' count.
pub fn guided_drafts(
    guide: &SpeculativeGuide,
    index: &VocabIndex,
    drafted: &[u32],
    n: usize,
    out: &mut Vec<u32>,
) -> usize {
    let drafted = drafted.get(..n.min(drafted.len())).unwrap_or_default();
    let m = guide.check_draft_tokens(drafted, index);
    let kept = drafted.get(..m).unwrap_or_default();
    out.extend_from_slice(kept);
    if m == drafted.len() || kept.last().is_some_and(|&t| index.is_eos(t)) {
        return 0;
    }
    let mut after = guide.clone();
    for &t in kept {
        after.take(t, index);
    }
    let forced = after.forced_draft_tokens(index, n - m);
    out.extend_from_slice(&forced);
    forced.len()
}

/// A guided decode's logit reads and picks ([`speculate_guided_from`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GuidedRecord {
    /// Tokens chosen (a logit row each on the reference path).
    pub decided: usize,
    /// Logit rows read back (the prefill's first among them).
    pub reads: usize,
    /// Milliseconds reading them back.
    pub read_ms: f64,
    /// Milliseconds of the constrained picks over them, in all and the
    /// longest.
    pub pick_ms: f64,
    /// The longest pick.
    pub pick_ms_max: f64,
    /// Rounds whose drafts the guide cut.
    pub cut_rounds: usize,
    /// Forced tokens drafted in their place.
    pub forced: usize,
}

impl GuidedRecord {
    /// The share of the reference's logit reads (one a token) not made.
    #[must_use]
    pub fn saved(&self) -> f64 {
        if self.decided == 0 {
            0.0
        } else {
            1.0 - self.reads as f64 / self.decided as f64
        }
    }
}

/// The guide's token from a row's logits ([`SpeculativeGuide::pick_fast`]),
/// counted and timed into `rec`.
///
/// # Errors
///
/// `Shape` when the schema allows no token.
pub fn pick_guided(
    guide: &mut SpeculativeGuide,
    index: &VocabIndex,
    logits: &[f32],
    rec: &mut GuidedRecord,
) -> Result<u32, Refusal> {
    let t = Instant::now();
    let tok = guide
        .pick_fast(logits, index)
        .ok_or_else(|| bad("no token the schema allows"))?;
    let ms = 1000.0 * t.elapsed().as_secs_f64();
    rec.decided += 1;
    rec.pick_ms += ms;
    rec.pick_ms_max = rec.pick_ms_max.max(ms);
    Ok(tok)
}

/// [`speculate_from`] under a structured answer's guide: from the
/// prefill's last logits (`first`, the engine and drafter at the prompt's
/// end with no rows kept), to `max` tokens or `eos`, every token the one
/// [`super::super::schema::AnswerGuide::pick`] takes a step at a time over
/// every step's logits, handed to `emit` as it is chosen. Linear rounds
/// only (a drafter's tree setting is not used here). The engine's position
/// counts the tokens it has stepped (the prompt and every emitted token but
/// the last, when the answer ends whole).
///
/// # Errors
///
/// `Shape` for a draft length outside `1..block` or past seven, or no token
/// the schema allows; as the rounds, verifications, reads and commits.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "one round's plain or drafted branch, in order"
)]
pub fn speculate_guided_from(
    (engine, drafter, verifier): (&mut Inkling2CudaEngine, &mut DsparkDrafter, &mut Verifier),
    stream: &Stream,
    graph: &GraphExec,
    first: &[f32],
    (max, len): (usize, DraftLen),
    (guide, index): (&mut SpeculativeGuide, &VocabIndex),
    eos: &dyn Fn(u32) -> bool,
    emit: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<(Acceptance, GuidedRecord), Refusal> {
    let top = len.max();
    if top == 0 || top >= drafter.spec().block || top + 1 > super::super::p7::MAX_BATCH_ROWS {
        return Err(bad(format!("a draft length of {top}")));
    }
    verifier.discard();
    let rows = engine.tap_rows(&drafter.spec().taps)?;
    let mut acc = Acceptance::default();
    let mut rec = GuidedRecord {
        reads: 1,
        ..GuidedRecord::default()
    };
    let t1 = Instant::now();
    let mut chooser = Chooser::new();
    let mut kept = 0;
    let mut ran = [[false; 8]; 9];
    let mut verified = [false; 9];
    let mut ids = Vec::with_capacity(8);
    let mut anchor = pick_guided(guide, index, first, &mut rec)?;
    while acc.tokens.len() < max {
        acc.tokens.push(anchor);
        if !emit(&[anchor]) || eos(anchor) || acc.tokens.len() == max {
            break;
        }
        let room = (max - acc.tokens.len()).saturating_sub(1);
        let want = match len {
            DraftLen::Fixed(n) => n,
            DraftLen::Adaptive(n) => chooser.next(n),
        };
        if want == 0 || room == 0 {
            // A plain step: its greedy token when the guide takes it and it
            // is the reference's, else its logits read back.
            let t = Instant::now();
            if kept > 0 {
                let taps = verifier
                    .taps(engine, rows)
                    .ok_or_else(|| bad("an engine without the batched prefill"))?;
                drafter.flush(stream, taps, kept)?;
                kept = 0;
            }
            let out = engine.step_persistent(stream, graph, anchor, false)?;
            drafter.flush(stream, engine.decode_taps(rows), 1)?;
            stream.synchronize()?;
            anchor = if gpu_greedy_is_reference(out.logit) && guide.take(out.token, index) {
                rec.decided += 1;
                out.token
            } else {
                let r = Instant::now();
                let logits = engine.last_logits(stream)?;
                rec.reads += 1;
                rec.read_ms += 1000.0 * r.elapsed().as_secs_f64();
                pick_guided(guide, index, &logits, &mut rec)?
            };
            let step_s = t.elapsed().as_secs_f64();
            acc.plain_s += step_s;
            acc.lengths[0] += 1;
            chooser.record_step(1000.0 * step_s);
            continue;
        }
        let n = want.min(room).max(1);
        let t = Instant::now();
        let taps = if kept > 0 {
            verifier
                .taps(engine, rows)
                .ok_or_else(|| bad("an engine without the batched prefill"))?
        } else {
            engine.decode_taps(rows)
        };
        let after = (kept > 0).then(|| verifier.verified());
        let drafted = drafter.round_after(stream, after, taps, (kept, anchor, n), true)?;
        let draft_s = t.elapsed().as_secs_f64();
        acc.draft_s += draft_s;
        acc.draft_device_ms += f64::from(drafter.last_device_ms());
        acc.rounds += 1;
        acc.lengths[n] += 1;
        let t = Instant::now();
        ids.clear();
        ids.push(anchor);
        let forced = guided_drafts(guide, index, &drafted.tokens, n, &mut ids);
        let v = ids.len() - 1;
        rec.cut_rounds += usize::from(v < n || forced > 0);
        rec.forced += forced;
        let (best, scores) = verifier.verify_scored(engine, stream, &ids, true)?;
        let round = guided_round(guide, index, &ids[1..], (&best, &scores));
        rec.decided += round.taken;
        let next = match round.need_row {
            Some(j) => {
                let r = Instant::now();
                let logits = verifier.row_logits(stream, j)?;
                rec.reads += 1;
                rec.read_ms += 1000.0 * r.elapsed().as_secs_f64();
                Some(pick_guided(guide, index, &logits, &mut rec)?)
            }
            None => None,
        };
        verifier.commit(engine, stream, round.commit)?;
        let (vms, cms) = verifier.last_device_ms();
        acc.verify_device_ms += f64::from(vms);
        acc.commit_device_ms += f64::from(cms);
        let verify_s = t.elapsed().as_secs_f64();
        acc.target_s += verify_s;
        let k = round.commit - 1;
        acc.accepted += k;
        acc.drafted += v;
        acc.histogram[k] += 1;
        let warm = ran[kept][n] && verified[v + 1];
        ran[kept][n] = true;
        verified[v + 1] = true;
        chooser.record(v, k, warm.then_some((1000.0 * draft_s, 1000.0 * verify_s)));
        kept = round.commit;
        // The tokens this round emits: every one taken, but a last taken
        // that is the next anchor.
        let shown = if round.finished || next.is_some() {
            round.taken
        } else {
            round.taken - 1
        };
        let mut ended = round.finished;
        for &d in &best[..shown] {
            acc.tokens.push(d);
            if !emit(&[d]) || eos(d) || acc.tokens.len() == max {
                ended = true;
                break;
            }
        }
        if ended {
            break;
        }
        anchor = match next {
            Some(c) => c,
            None => best[round.taken - 1],
        };
    }
    if kept > 0 {
        let taps = verifier
            .taps(engine, rows)
            .ok_or_else(|| bad("an engine without the batched prefill"))?;
        drafter.flush(stream, taps, kept)?;
    }
    stream.synchronize()?;
    acc.decode_s = t1.elapsed().as_secs_f64();
    Ok((acc, rec))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp, reason = "exact records of exact samples")]
    use super::{Chooser, EXPLORE, WARM_ROUNDS};

    /// A chooser warmed by rounds of draft 3 (`k` accepted each, `ms` a
    /// round's verification) and a plain step of `step` milliseconds.
    fn warmed(k: usize, verify: f64, step: f64) -> Chooser {
        let mut c = Chooser::new();
        for _ in 0..=WARM_ROUNDS {
            c.record(3, k, Some((2.0, verify)));
        }
        c.record_step(step);
        c
    }

    /// One round slowed by the host (four times its verification) does not
    /// send a run whose rounds beat a plain step to plain steps; the record
    /// moves a fifth of the way to a quarter above itself at most.
    #[test]
    fn one_slow_round_does_not_flip_to_plain_steps() {
        let mut c = warmed(2, 14.0, 7.5);
        assert_ne!(c.next(3), 0);
        c.record(3, 2, Some((2.0, 56.0)));
        assert!(c.verify_ms[4].is_some_and(|v| v <= 0.8 * 14.0 + 0.2 * 1.25 * 14.0 + 1e-9));
        assert_ne!(c.next(3), 0);
    }

    /// Rounds that lose to a plain step by more than the margin take plain
    /// steps (and draft again after EXPLORE of them); rounds within it draft.
    #[test]
    fn plain_steps_only_past_the_margin() {
        // At best (a draft of 1, its 10 ms by the row cost) 1.43 expected
        // tokens in 12 ms (0.119 a millisecond) against 1 in 7.5 ms (0.133):
        // plain.
        let mut c = warmed(0, 14.0, 7.5);
        assert_eq!(c.next(3), 0);
        for _ in 0..EXPLORE {
            c.record_step(7.5);
        }
        assert_ne!(c.next(3), 0, "a draft again after EXPLORE plain steps");
        // Rounds of 3, 2.77 expected tokens in 16 ms (0.173 a millisecond)
        // against a plain step of 5.6 ms (0.179): faster, but within the
        // margin, a draft; against one of 5 ms (0.2), past it, a plain step.
        let c = warmed(3, 14.0, 5.6);
        assert_eq!(c.next(3), 3);
        let c = warmed(3, 14.0, 5.0);
        assert_eq!(c.next(3), 0);
    }

    /// Untimed batch sizes: the nearest timed size scaled by the row cost
    /// on one side, a line between the nearest timed sizes on both.
    #[test]
    fn untimed_batches_scale_by_the_row_cost() {
        let mut c = Chooser::new();
        assert_eq!(c.verify_at(4), None);
        c.verify_ms[8] = Some(23.5);
        let near = |v: Option<f64>, want: f64| v.is_some_and(|v| (v - want).abs() < 1e-9);
        assert!(near(c.verify_at(4), 23.5 * 1.75 / 2.75));
        assert!(near(c.verify_at(1), 23.5 / 2.75));
        c.verify_ms[4] = Some(14.0);
        assert!(near(c.verify_at(5), 14.0 + 9.5 / 4.0));
        assert!(near(c.verify_at(2), 14.0 * 1.25 / 1.75));
        // Timed at eight rows only (the first rounds, at 23.54 ms), with
        // depths accepted 75, 65, 55 and then 45 in 100: the graphs' measured
        // times (8.53, 10.21, 12.03, 14.10 ms at one to four rows) make a
        // draft of 2 the most tokens a millisecond, and so does the estimate
        // (8% a row below the timed size made it 3).
        let mut c = Chooser::new();
        c.draft_ms = Some(1.8);
        c.verify_ms[8] = Some(23.54);
        for (d, t) in [75.0, 65.0, 55.0, 45.0, 45.0, 45.0, 45.0]
            .into_iter()
            .enumerate()
        {
            c.reached[d + 1] = 100.0;
            c.taken[d + 1] = t;
        }
        assert_eq!(c.choose(7).0, 2);
        // Ten drafts of 2, both accepted, and nothing deeper yet: the
        // deeper depths' priors follow the first two, so a draft of 5.
        let mut c = Chooser::new();
        c.draft_ms = Some(1.8);
        c.verify_ms[3] = Some(11.92);
        c.verify_ms[8] = Some(23.39);
        for _ in 0..10 {
            c.record(2, 2, None);
        }
        assert_eq!(c.choose(7).0, 5);
    }
}
