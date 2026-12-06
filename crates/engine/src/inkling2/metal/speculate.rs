//! Speculative decoding on Metal with the `dspark` drafter: each round
//! flushes the last verified pass's kept rows into the drafter, drafts `n`
//! tokens after the round's anchor (one command buffer), verifies the
//! anchor and the draft as ONE forward pass of the target (every row's
//! greedy token), keeps the agreeing prefix and its next token, and
//! rewinds the rest. The tokens are greedy decoding's whatever the
//! drafter proposes: a drafted token is kept only when the target's own
//! greedy choice at its row is that token.
//!
//! The draft length is chosen a round at a time ([`DraftLen`]): fixed, or
//! adaptive, the `n` that maximises the expected tokens a second from the
//! acceptance measured at each depth so far and the measured wall time of
//! a verify pass of each row count and of a draft of each length.
//!
//! A structured answer (a JSON schema's [`AnswerGuide`]) decodes the same
//! way ([`speculate_guided`]): each round's draft is the bytes the schema
//! forces next ([`SpeculativeGuide::forced_draft_tokens`]) or else the
//! drafter's guess cut at the first token the guide refuses; each verified
//! row's GPU greedy token is the guide's choice when the guide allows it
//! (the head ranks as [`super::super::schema_fast::greedy_token`] does), and
//! only a row whose greedy token breaks the schema has its logits read back
//! for [`SpeculativeGuide::pick_fast`]. The tokens are those of one
//! [`AnswerGuide::pick`] a pass ([`guided_steps`]), whatever is drafted.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    reason = "counts bounded by the block (8) and the pass's rows (16)"
)]

use std::time::Instant;

use super::super::schema::AnswerGuide;
use super::super::schema_fast::{SpeculativeGuide, VocabIndex};
use super::MAX_LOGIT_ROWS;
use super::dspark::DsparkMetal;
use super::engine::Inkling2MetalEngine;
use crate::Refusal;

fn bad(detail: impl Into<String>) -> Refusal {
    super::super::shape("metal speculate", detail)
}

/// How a round's draft length is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftLen {
    /// Always this many (at most the block less one).
    Fixed(usize),
    /// The expected-speed best of `1 ..= max`, from the measured
    /// acceptance and times (a plain step when none pays).
    Adaptive {
        /// The longest draft.
        max: usize,
    },
}

/// Measured acceptance by depth and wall times by size, the adaptive
/// choice's inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftModel {
    /// Per depth `d` (1-based, index `d - 1`): drafts that reached it and
    /// those of them kept, with a prior of 7 kept of 10.
    reached: [f64; 8],
    kept: [f64; 8],
    /// Per verify row count (index `rows - 1`): an EMA of wall seconds.
    verify_s: [f64; MAX_LOGIT_ROWS],
    /// Which row counts have been measured (the rest are estimated from
    /// them: [`DraftModel::verify_estimate`]).
    seen: [bool; MAX_LOGIT_ROWS],
    /// Per draft length (index `n - 1`): an EMA of wall seconds.
    draft_s: [f64; 8],
}

/// The prior's verify pass: a decode step's wall seconds, and each further
/// row's (the M6's Wave 8d/9 measured profile at 64 positions: ~27–29 ms a
/// step, ~71–73 ms eight rows -> ~6.5 ms per extra row).
const PRIOR_STEP_S: f64 = 0.028;
const PRIOR_ROW_S: f64 = 0.0065;

impl Default for DraftModel {
    fn default() -> Self {
        let mut verify_s = [0.0; MAX_LOGIT_ROWS];
        for (i, v) in verify_s.iter_mut().enumerate() {
            *v = PRIOR_STEP_S + PRIOR_ROW_S * i as f64;
        }
        DraftModel {
            reached: [10.0; 8],
            kept: [7.0; 8],
            verify_s,
            seen: [false; MAX_LOGIT_ROWS],
            draft_s: [0.005; 8],
        }
    }
}

impl DraftModel {
    const EMA: f64 = 0.2;

    /// Record a round: `n` drafted, `kept` of them kept, its wall times.
    pub fn record(&mut self, n: usize, kept: usize, draft_s: f64, verify_s: f64) {
        self.record_verified((n, n), kept, draft_s, verify_s);
    }

    /// Record a round whose pass verified `verified` drafted rows of the
    /// `n` drafted (a structured answer's guide cuts a guess at the first
    /// token it refuses, which greedy decoding could not have kept either;
    /// a forced draft has `n` 0): the pass's time is that size's.
    pub fn record_verified(
        &mut self,
        (n, verified): (usize, usize),
        kept: usize,
        draft_s: f64,
        verify_s: f64,
    ) {
        for d in 0..n.min(8) {
            if d > kept {
                break;
            }
            self.reached[d] += 1.0;
            if d < kept {
                self.kept[d] += 1.0;
            }
        }
        if n > 0 && n <= 8 {
            let e = &mut self.draft_s[n - 1];
            *e += Self::EMA * (draft_s - *e);
        }
        if verified < MAX_LOGIT_ROWS {
            self.record_verify(verified, verify_s);
        }
    }

    /// Record a plain step's wall time.
    pub fn record_step(&mut self, s: f64) {
        self.record_verify(0, s);
    }

    /// A verify pass of `i + 1` rows took `s`: the first measurement
    /// replaces the prior, later ones move the EMA.
    fn record_verify(&mut self, i: usize, s: f64) {
        let (Some(e), Some(seen)) = (self.verify_s.get_mut(i), self.seen.get_mut(i)) else {
            return;
        };
        if *seen {
            *e += Self::EMA * (s - *e);
        } else {
            *e = s;
            *seen = true;
        }
    }

    /// The expected wall seconds of a verify pass of `i + 1` rows: its own
    /// measurement once there is one; else the least-squares line through
    /// the measured sizes (two or more, its slope at least 0), or the
    /// prior's slope through the one measured, or the prior. So a context
    /// whose passes cost more than the prior's (a long prompt's attention)
    /// moves every size's estimate, not only the sizes tried.
    #[must_use]
    pub fn verify_estimate(&self, i: usize) -> f64 {
        let i = i.min(MAX_LOGIT_ROWS - 1);
        if self.seen[i] {
            return self.verify_s[i];
        }
        let pts: Vec<(f64, f64)> = (0..MAX_LOGIT_ROWS)
            .filter(|&j| self.seen[j])
            .map(|j| (j as f64, self.verify_s[j]))
            .collect();
        let x = i as f64;
        match pts.as_slice() {
            [] => self.verify_s[i],
            [(xj, vj)] => (vj + PRIOR_ROW_S * (x - xj)).max(0.0),
            _ => {
                let m = pts.len() as f64;
                let (sx, sy) = pts.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
                let (mx, my) = (sx / m, sy / m);
                let (sxy, sxx) = pts.iter().fold((0.0, 0.0), |a, p| {
                    (a.0 + (p.0 - mx) * (p.1 - my), a.1 + (p.0 - mx) * (p.0 - mx))
                });
                let slope = if sxx > 0.0 {
                    (sxy / sxx).max(0.0)
                } else {
                    PRIOR_ROW_S
                };
                (my + slope * (x - mx)).max(0.0)
            }
        }
    }

    /// The acceptance at depth `d` (1-based) given depth `d - 1` kept.
    #[must_use]
    pub fn acceptance(&self, d: usize) -> f64 {
        let i = d.saturating_sub(1).min(7);
        self.kept[i] / self.reached[i].max(1.0)
    }

    /// The draft length of `1 ..= max` with the most expected tokens a
    /// second, or 0 when a plain step beats every draft.
    #[must_use]
    pub fn choose(&self, max: usize) -> usize {
        let mut best = (1.0 / self.verify_estimate(0).max(1e-6), 0);
        let mut reach = 1.0;
        let mut expect = 1.0;
        for n in 1..=max.min(7).min(MAX_LOGIT_ROWS - 1) {
            reach *= self.acceptance(n);
            expect += reach;
            let t = self.verify_estimate(n) + self.draft_s[n - 1];
            let rate = expect / t.max(1e-6);
            if rate > best.0 {
                best = (rate, n);
            }
        }
        best.1
    }
}

/// What a speculative decode did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpecStats {
    /// Verify passes (rounds), plain steps among them.
    pub rounds: usize,
    /// Plain steps (rounds with no draft).
    pub plain: usize,
    /// Tokens drafted, and kept.
    pub drafted: usize,
    /// Drafted tokens the target kept.
    pub accepted: usize,
    /// Wall seconds drafting (the rounds' command buffers, read back).
    pub draft_s: f64,
    /// Wall seconds verifying.
    pub verify_s: f64,
    /// Wall seconds flushing alone (before plain steps).
    pub flush_s: f64,
    /// Rounds by draft length (index `n`).
    pub by_len: [usize; 8],
}

impl SpecStats {
    /// Kept drafted tokens a drafted token.
    #[must_use]
    pub fn acceptance(&self) -> f64 {
        self.accepted as f64 / (self.drafted.max(1)) as f64
    }
}

/// Prefill `prompt` at the engine's position (the drafter at the same
/// one), flushing into the drafter the rows of every chunk within its
/// widest window of the prompt's end and skipping the rest; the greedy
/// token after the prompt (none for an empty prompt).
///
/// # Errors
///
/// `Shape` when the two positions differ; as the passes and flushes.
pub fn prefill_flushed(
    engine: &mut Inkling2MetalEngine,
    drafter: &mut DsparkMetal,
    prompt: &[u32],
) -> Result<Option<u32>, Refusal> {
    if engine.pos() != drafter.position() {
        return Err(bad(format!(
            "the engine at {} and the drafter at {}",
            engine.pos(),
            drafter.position()
        )));
    }
    let end = engine.pos() + prompt.len();
    let keep_from = end.saturating_sub(drafter.context_rows());
    let mut next = None;
    for chunk in prompt.chunks(engine.max_rows()) {
        let p0 = engine.pos();
        next = engine.forward(chunk, false)?.tokens.first().copied();
        let lo = keep_from.max(p0);
        let hi = p0 + chunk.len();
        if drafter.position() < lo {
            drafter.skip(lo - drafter.position());
        }
        if lo < hi {
            drafter.flush(engine, lo - p0, hi - lo)?;
        }
    }
    Ok(next)
}

/// Decode after `anchor` (the prompt's greedy token, not yet run) by
/// drafted and verified rounds, to `max` tokens or an end token, each
/// round's tokens handed to `each` (which returns whether to go on): the
/// generated tokens, `anchor` first, and the figures.
///
/// # Errors
///
/// As the passes and the drafter's rounds.
pub fn speculate(
    (engine, drafter): (&mut Inkling2MetalEngine, &mut DsparkMetal),
    anchor: u32,
    (max, len): (usize, DraftLen),
    model: &mut DraftModel,
    eos: &dyn Fn(u32) -> bool,
    each: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<(Vec<u32>, SpecStats), Refusal> {
    let mut st = SpecStats::default();
    let mut out: Vec<u32> = Vec::new();
    let block = drafter.spec().block;
    let mut next = anchor;
    // Rows of the last pass still to flush.
    let mut pending = 0_usize;
    loop {
        out.push(next);
        if !each(&[next]) || eos(next) || out.len() >= max {
            break;
        }
        let room = (max - out.len()).saturating_sub(1);
        let n = match len {
            DraftLen::Fixed(n) => n,
            DraftLen::Adaptive { max: m } => model.choose(m),
        }
        .min(room)
        .min(block - 1);
        let (guess, draft_s) = if n == 0 {
            if pending > 0 {
                let t = Instant::now();
                drafter.flush(engine, 0, pending)?;
                st.flush_s += t.elapsed().as_secs_f64();
            }
            (Vec::new(), 0.0)
        } else {
            let t = Instant::now();
            let r = drafter.round(engine, (pending, next, n))?;
            (r.tokens, t.elapsed().as_secs_f64())
        };
        let mut rows = Vec::with_capacity(1 + guess.len());
        rows.push(next);
        rows.extend_from_slice(&guess);
        let t = Instant::now();
        let s = engine.forward(&rows, true)?;
        let verify_s = t.elapsed().as_secs_f64();
        let mut j = 0;
        while j < guess.len() && guess[j] == s.tokens[j] {
            j += 1;
        }
        engine.rewind(1 + j)?;
        pending = 1 + j;
        st.rounds += 1;
        st.by_len[n] += 1;
        if n == 0 {
            st.plain += 1;
            model.record_step(verify_s);
        } else {
            model.record(n, j, draft_s, verify_s);
        }
        st.drafted += guess.len();
        st.accepted += j;
        st.draft_s += draft_s;
        st.verify_s += verify_s;
        let mut stop = false;
        for &t in &guess[..j] {
            out.push(t);
            if !each(&[t]) || eos(t) || out.len() >= max {
                stop = true;
                break;
            }
        }
        if stop {
            break;
        }
        next = *s
            .tokens
            .get(j)
            .ok_or_else(|| bad("a pass without its token"))?;
    }
    if pending > 0 {
        drafter.flush(engine, 0, pending)?;
    }
    Ok((out, st))
}

/// What a structured decode did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GuidedStats {
    /// Verify passes (rounds).
    pub rounds: usize,
    /// Rounds whose draft was the schema's forced bytes.
    pub forced_rounds: usize,
    /// Rounds with no draft.
    pub plain: usize,
    /// Tokens drafted (forced or by the drafter).
    pub drafted: usize,
    /// Drafted tokens kept.
    pub accepted: usize,
    /// Positions whose logits were read back (a greedy token the guide
    /// refused, or [`guided_steps`]' every position).
    pub readbacks: usize,
    /// Wall seconds drafting.
    pub draft_s: f64,
    /// Wall seconds verifying.
    pub verify_s: f64,
}

/// One [`AnswerGuide::pick`] a pass from the pass's logits (read back each
/// step), the first from the prompt's last pass: the reference for
/// [`speculate_guided`], and the generated tokens.
///
/// # Errors
///
/// `Shape` when the schema allows no token; as the passes.
pub fn guided_steps(
    engine: &mut Inkling2MetalEngine,
    (guide, pieces): (&mut AnswerGuide, &[Vec<u8>]),
    max: usize,
    eos: &dyn Fn(u32) -> bool,
    each: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<(Vec<u32>, GuidedStats), Refusal> {
    let mut st = GuidedStats::default();
    let mut out = Vec::new();
    loop {
        let t = Instant::now();
        let logits = engine.logits(0)?;
        st.readbacks += 1;
        let tok = guide
            .pick(&logits, pieces, eos)
            .ok_or_else(|| bad("no token the schema allows"))?;
        out.push(tok);
        if !each(&[tok]) || eos(tok) || out.len() >= max {
            break;
        }
        engine.forward(&[tok], false)?;
        st.rounds += 1;
        st.plain += 1;
        st.verify_s += t.elapsed().as_secs_f64();
    }
    Ok((out, st))
}

/// Decode a structured answer after the prompt (its last pass run; `first`
/// that pass's greedy token) by verified rounds held to `guide` (see the
/// module): drafts of the schema's forced tokens, else of the drafter
/// (`drafter` with `len`, whose rows are flushed as [`speculate`]'s), each
/// row's token the guide's choice. The tokens are [`guided_steps`]'.
///
/// # Errors
///
/// `Shape` when the schema allows no token; as the passes and rounds.
#[allow(clippy::too_many_lines, reason = "one round's steps in order")]
pub fn speculate_guided(
    (engine, mut drafter): (&mut Inkling2MetalEngine, Option<&mut DsparkMetal>),
    (first, guide, index): (u32, &mut AnswerGuide, &VocabIndex),
    (max, len): (usize, DraftLen),
    model: &mut DraftModel,
    eos: &dyn Fn(u32) -> bool,
    each: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<(Vec<u32>, GuidedStats), Refusal> {
    let mut st = GuidedStats::default();
    let mut sg = SpeculativeGuide::new(guide.clone());
    let none = || bad("no token the schema allows");
    let mut out: Vec<u32> = Vec::new();
    let mut next = if sg.take(first, index) {
        first
    } else {
        st.readbacks += 1;
        sg.pick_fast(&engine.logits(0)?, index).ok_or_else(none)?
    };
    let block = drafter
        .as_ref()
        .map_or(MAX_LOGIT_ROWS, |d| d.spec().block.min(MAX_LOGIT_ROWS));
    // Rows of the last pass the drafter has not yet taken.
    let mut pending = 0_usize;
    loop {
        out.push(next);
        if !each(&[next]) || eos(next) || out.len() >= max {
            break;
        }
        let room = (max - out.len()).saturating_sub(1).min(block - 1);
        let forced = sg.forced_draft_tokens(index, room);
        let mut drafted_n = 0;
        let (draft, draft_s) = if forced.is_empty() {
            let n = match (&drafter, len) {
                (None, _) => 0,
                (Some(_), DraftLen::Fixed(n)) => n,
                (Some(_), DraftLen::Adaptive { max: m }) => model.choose(m),
            }
            .min(room);
            match drafter.as_deref_mut() {
                Some(d) if n > 0 => {
                    let t = Instant::now();
                    let r = d.round(engine, (pending, next, n))?;
                    let mut guess = r.tokens;
                    guess.truncate(sg.check_draft_tokens(&guess, index));
                    drafted_n = n;
                    (guess, t.elapsed().as_secs_f64())
                }
                Some(d) if pending > 0 => {
                    d.flush(engine, 0, pending)?;
                    (Vec::new(), 0.0)
                }
                _ => (Vec::new(), 0.0),
            }
        } else {
            if let Some(d) = drafter.as_deref_mut()
                && pending > 0
            {
                d.flush(engine, 0, pending)?;
            }
            st.forced_rounds += 1;
            (forced, 0.0)
        };
        let mut rows = Vec::with_capacity(1 + draft.len());
        rows.push(next);
        rows.extend_from_slice(&draft);
        let verified = Instant::now();
        let pass = engine.forward(&rows, true)?;
        let verify_s = verified.elapsed().as_secs_f64();
        // Each row's choice: its greedy token when the guide takes it, else
        // the guide's pick from that row's logits; kept while it is the
        // draft's token.
        let mut j = 0;
        let mut stop = false;
        let chosen = loop {
            let g = *pass
                .tokens
                .get(j)
                .ok_or_else(|| bad("a pass without its token"))?;
            let c = if sg.take(g, index) {
                g
            } else {
                st.readbacks += 1;
                sg.pick_fast(&engine.logits(j)?, index).ok_or_else(none)?
            };
            if draft.get(j) == Some(&c) {
                j += 1;
                out.push(c);
                if !each(&[c]) || eos(c) || out.len() >= max {
                    stop = true;
                    break c;
                }
                continue;
            }
            break c;
        };
        engine.rewind(1 + j)?;
        pending = 1 + j;
        st.rounds += 1;
        st.drafted += draft.len();
        st.accepted += j;
        st.draft_s += draft_s;
        st.verify_s += verify_s;
        if draft.is_empty() {
            st.plain += 1;
        }
        model.record_verified((drafted_n, draft.len()), j, draft_s, verify_s);
        if stop {
            break;
        }
        next = chosen;
    }
    if let Some(d) = drafter
        && pending > 0
    {
        d.flush(engine, 0, pending)?;
    }
    *guide = sg.into_guide();
    Ok((out, st))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp, reason = "exact values set by the tests")]

    use super::{DraftModel, PRIOR_ROW_S, PRIOR_STEP_S};

    #[test]
    fn unmeasured_sizes_follow_the_measured_line() {
        let mut m = DraftModel::default();
        assert!((m.verify_estimate(3) - (PRIOR_STEP_S + 3.0 * PRIOR_ROW_S)).abs() < 1e-12);
        // One measured size: the prior's slope through it.
        m.record_step(0.060);
        assert_eq!(m.verify_estimate(0), 0.060);
        assert!((m.verify_estimate(2) - (0.060 + 2.0 * PRIOR_ROW_S)).abs() < 1e-12);
        // Two: their line, for every size not yet tried.
        m.record(2, 2, 0.008, 0.070);
        assert!((m.verify_estimate(1) - 0.065).abs() < 1e-12);
        assert!((m.verify_estimate(6) - 0.090).abs() < 1e-12);
        // A size measured is its own EMA from then on.
        m.record(2, 2, 0.008, 0.080);
        assert!((m.verify_estimate(2) - 0.072).abs() < 1e-12);
    }

    #[test]
    fn a_flat_verify_cost_buys_longer_drafts() {
        // Every draft kept: with each row nearly free the longest pays,
        // with each row as dear as a step none does.
        let mut flat = DraftModel::default();
        let mut dear = DraftModel::default();
        for _ in 0..50 {
            flat.record(7, 7, 0.010, 0.100);
            flat.record_step(0.090);
            dear.record(1, 1, 0.010, 0.200);
            dear.record_step(0.100);
        }
        assert_eq!(flat.choose(7), 7);
        assert_eq!(dear.choose(7), 0);
    }

    #[test]
    fn a_cut_guess_times_the_rows_verified() {
        // Six drafted, the guide cut the guess to two, both kept: the pass
        // is a three-row pass's time, and depth 2 was reached, not kept.
        let mut m = DraftModel::default();
        m.record_verified((6, 2), 2, 0.008, 0.050);
        assert_eq!(m.verify_estimate(2), 0.050);
        assert!((m.verify_estimate(6) - (0.050 + 4.0 * PRIOR_ROW_S)).abs() < 1e-12);
        // Over the prior's 10 reached and 7 kept at every depth.
        assert_eq!((m.reached[2], m.kept[2], m.kept[1]), (11.0, 7.0, 8.0));
        assert_eq!(m.reached[3], 10.0);
    }
}
