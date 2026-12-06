//! Structured output at speculative speed: the token
//! [`select_constrained_token`] picks, found without sorting the
//! vocabulary ([`select_constrained_token_fast`] over a [`VocabIndex`]
//! built once per model), the bytes a schema forces next
//! ([`forced_prefix_bytes`]) and the tokens that spell them
//! ([`VocabIndex::encode_forced_prefix`]), and [`SpeculativeGuide`]: a
//! verified batch's greedy tokens held to an [`AnswerGuide`], so logits are
//! read back only at the one position where the model's greedy token breaks
//! the schema.
//!
//! - Exact: [`select_constrained_token_fast`] returns what
//!   [`select_constrained_token`] returns for every constraint, logits and
//!   vocabulary (end tokens below the index's width), non-finite logits and
//!   ties included. It rests on the [`Constraint`] contract: a token is
//!   legal only if its first byte is (true of [`SchemaStepper`] and
//!   [`AnswerGuide`], which step a byte at a time).
//! - No allocation per step: the legal first bytes (a 256-bit mask), then
//!   passes over only those bytes' tokens (and the end tokens once the text
//!   is whole), each keeping the [`PASS_ROWS`] best ranked after the last
//!   pass on the stack. A token is asked of the constraint only when every
//!   token ranked before it is known illegal, so no token is checked while
//!   a better legal one exists.
//! - Speculation stays exact: a greedy token the guide allows is the token
//!   [`AnswerGuide::pick`] takes (it checks the argmax first), so a batch of
//!   greedy tokens is committed up to the first one the guide refuses, and
//!   only that position's logits are needed ([`SpecBatchOutcome`]).
//!   Forced bytes become draft tokens, never committed unverified: the
//!   reference still picks by logits among every legal token.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    reason = "offsets and counts bounded by the vocabulary's own sizes, checked into u32 when built"
)]

use std::cmp::Ordering;
use std::fmt;

#[cfg(doc)]
use super::schema::select_constrained_token;
use super::schema::{AnswerGuide, Constraint, SchemaError, SchemaStepper};

/// Most bytes [`forced_prefix_bytes`] follows in one call.
pub const MAX_FORCED_BYTES: usize = 64;

/// Candidates one selection pass keeps on the stack, best first.
pub const PASS_ROWS: usize = 32;

/// A model's vocabulary arranged for constrained selection: every token
/// with bytes (end tokens aside) bucketed by its first byte, the end tokens
/// apart, the pieces in one buffer.
#[derive(Clone)]
pub struct VocabIndex {
    width: usize,
    bytes: Vec<u8>,
    starts: Vec<u32>,
    order: Vec<u32>,
    bucket: [u32; 257],
    eos: Vec<u32>,
    eos_bits: Vec<u64>,
    present: [u64; 4],
}

impl fmt::Debug for VocabIndex {
    /// Counts only: the pieces are the model's text.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VocabIndex")
            .field("width", &self.width)
            .field("bucketed", &self.order.len())
            .field("end_tokens", &self.eos.len())
            .finish_non_exhaustive()
    }
}

const fn has(mask: &[u64; 4], b: u8) -> bool {
    let w = match b >> 6 {
        0 => mask[0],
        1 => mask[1],
        2 => mask[2],
        _ => mask[3],
    };
    (w >> (b & 63)) & 1 == 1
}

fn put(mask: &mut [u64; 4], b: u8) {
    if let Some(w) = mask.get_mut(usize::from(b >> 6)) {
        *w |= 1 << (b & 63);
    }
}

/// Whether `a` ranks before `b` in the reference's order: the higher logit
/// ([`f32::total_cmp`], so `+0.0` before `-0.0`), ties by the lower id.
fn ahead(a: (usize, f32), b: (usize, f32)) -> bool {
    match a.1.total_cmp(&b.1) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => a.0 < b.0,
    }
}

fn too_big(what: &str) -> SchemaError {
    SchemaError(format!("vocabulary {what} past u32"))
}

impl VocabIndex {
    /// The index of `pieces` (token `t`'s bytes at `t`), `is_eos` asked of
    /// every id below `pieces.len()`.
    ///
    /// # Errors
    ///
    /// When the ids or the pieces' bytes do not fit `u32`.
    pub fn new(pieces: &[Vec<u8>], is_eos: impl Fn(u32) -> bool) -> Result<Self, SchemaError> {
        Self::with_width(pieces, pieces.len(), is_eos)
    }

    /// As [`VocabIndex::new`], `is_eos` asked of every id below `width`
    /// too (logits wider than the pieces: an id past them is legal only as
    /// an end token, as in [`select_constrained_token`]).
    ///
    /// # Errors
    ///
    /// When the ids or the pieces' bytes do not fit `u32`.
    pub fn with_width(
        pieces: &[Vec<u8>],
        width: usize,
        is_eos: impl Fn(u32) -> bool,
    ) -> Result<Self, SchemaError> {
        let width = width.max(pieces.len());
        u32::try_from(width).map_err(|_| too_big("ids"))?;
        let total: usize = pieces.iter().map(Vec::len).sum();
        u32::try_from(total).map_err(|_| too_big("bytes"))?;
        let mut eos = Vec::new();
        let mut eos_bits = vec![0_u64; width.div_ceil(64)];
        for id in 0..width {
            let t = u32::try_from(id).map_err(|_| too_big("ids"))?;
            if is_eos(t) {
                eos.push(t);
                if let Some(w) = eos_bits.get_mut(id >> 6) {
                    *w |= 1 << (id & 63);
                }
            }
        }
        let mut bytes = Vec::with_capacity(total);
        let mut starts = Vec::with_capacity(pieces.len() + 1);
        let mut count = [0_u32; 257];
        let mut present = [0_u64; 4];
        let mut first = Vec::with_capacity(pieces.len());
        for (id, p) in pieces.iter().enumerate() {
            starts.push(u32::try_from(bytes.len()).map_err(|_| too_big("bytes"))?);
            bytes.extend_from_slice(p);
            let lead = match p.first() {
                Some(&b) if !bit(&eos_bits, id) => Some(b),
                _ => None,
            };
            if let Some(b) = lead
                && let Some(n) = count.get_mut(usize::from(b) + 1)
            {
                *n += 1;
                put(&mut present, b);
            }
            first.push(lead);
        }
        starts.push(u32::try_from(bytes.len()).map_err(|_| too_big("bytes"))?);
        let mut bucket = [0_u32; 257];
        let mut run = 0_u32;
        for (slot, n) in bucket.iter_mut().zip(count) {
            run += n;
            *slot = run;
        }
        let mut fill = bucket;
        let mut order = vec![0_u32; usize::try_from(run).map_err(|_| too_big("ids"))?];
        for (id, lead) in first.iter().enumerate() {
            if let Some(b) = lead
                && let Some(at) = fill.get_mut(usize::from(*b))
            {
                if let (Some(o), Ok(t)) = (order.get_mut(*at as usize), u32::try_from(id)) {
                    *o = t;
                }
                *at += 1;
            }
        }
        Ok(VocabIndex {
            width,
            bytes,
            starts,
            order,
            bucket,
            eos,
            eos_bits,
            present,
        })
    }

    /// Ids the index answers for (the logits' width it was built for).
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// The end tokens, ascending.
    #[must_use]
    pub fn end_tokens(&self) -> &[u32] {
        &self.eos
    }

    /// Whether `t` is an end token.
    #[must_use]
    pub fn is_eos(&self, t: u32) -> bool {
        usize::try_from(t).is_ok_and(|i| bit(&self.eos_bits, i))
    }

    /// Token `t`'s bytes (`None` past the pieces).
    #[must_use]
    pub fn piece(&self, t: u32) -> Option<&[u8]> {
        self.piece_at(usize::try_from(t).ok()?)
    }

    fn piece_at(&self, t: usize) -> Option<&[u8]> {
        let lo = *self.starts.get(t)? as usize;
        let hi = *self.starts.get(t + 1)? as usize;
        self.bytes.get(lo..hi)
    }

    /// The ids whose bytes start with `b` (end tokens and empty pieces
    /// never), ascending.
    #[must_use]
    pub fn bucket(&self, b: u8) -> &[u32] {
        let i = usize::from(b);
        match (self.bucket.get(i), self.bucket.get(i + 1)) {
            (Some(&lo), Some(&hi)) => self.order.get(lo as usize..hi as usize).unwrap_or_default(),
            _ => &[],
        }
    }

    /// The first bytes some token starts with (bit `b` of word `b / 64`).
    #[must_use]
    pub const fn first_bytes(&self) -> [u64; 4] {
        self.present
    }

    /// Bytes the index holds on the heap (its footprint).
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.bytes.capacity()
            + 4 * (self.starts.capacity() + self.order.capacity() + self.eos.capacity())
            + 8 * self.eos_bits.capacity()
    }

    /// The reference's rule for token `t`: an end token once `c` is
    /// complete, else a non-empty piece `c` takes.
    fn legal<C: Constraint + ?Sized>(&self, c: &C, t: usize) -> bool {
        if t < self.width && bit(&self.eos_bits, t) {
            return c.is_complete();
        }
        self.piece_at(t)
            .is_some_and(|p| !p.is_empty() && c.can_advance_bytes(p))
    }

    /// The legal first bytes among those a token starts with.
    fn allowed<C: Constraint + ?Sized>(&self, c: &C) -> [u64; 4] {
        let mut m = [0_u64; 4];
        for b in 0..=u8::MAX {
            if has(&self.present, b) && c.can_advance_bytes(&[b]) {
                put(&mut m, b);
            }
        }
        m
    }

    /// Every candidate below `n`: the end tokens when `complete` (no first
    /// byte), then the tokens of each byte in `mask` (with that byte).
    fn each(
        &self,
        mask: &[u64; 4],
        complete: bool,
        n: usize,
        mut f: impl FnMut(usize, Option<u8>),
    ) {
        if complete {
            for &t in &self.eos {
                let t = t as usize;
                if t < n {
                    f(t, None);
                }
            }
        }
        for b in 0..=u8::MAX {
            if has(mask, b) {
                for &t in self.bucket(b) {
                    let t = t as usize;
                    if t < n {
                        f(t, Some(b));
                    }
                }
            }
        }
    }

    /// Token `t`'s second byte.
    fn second(&self, t: usize) -> Option<u8> {
        let lo = *self.starts.get(t)? as usize;
        let hi = *self.starts.get(t + 1)? as usize;
        if hi - lo < 2 {
            return None;
        }
        self.bytes.get(lo + 1).copied()
    }

    /// The longest token whose bytes begin `bytes` (the lowest id among
    /// equal pieces), with its length.
    #[must_use]
    pub fn longest_prefix_token(&self, bytes: &[u8]) -> Option<(u32, usize)> {
        let mut best: Option<(u32, usize)> = None;
        for &t in self.bucket(*bytes.first()?) {
            if let Some(p) = self.piece(t)
                && bytes.starts_with(p)
                && best.is_none_or(|(_, n)| p.len() > n)
            {
                best = Some((t, p.len()));
            }
        }
        best
    }

    /// `forced` spelled greedily by the longest token at each point, at
    /// most `max_tokens` (stopping where no token begins the rest). Each
    /// token's bytes are an exact prefix of what is left.
    #[must_use]
    pub fn encode_forced_prefix(&self, forced: &[u8], max_tokens: usize) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = forced;
        while out.len() < max_tokens {
            let Some((t, n)) = self.longest_prefix_token(rest) else {
                break;
            };
            out.push(t);
            rest = rest.get(n..).unwrap_or_default();
        }
        out
    }
}

fn bit(bits: &[u64], i: usize) -> bool {
    bits.get(i >> 6).is_some_and(|w| (w >> (i & 63)) & 1 == 1)
}

/// The greedy token of `logits` as the reference ranks it: the highest
/// finite logit ([`f32::total_cmp`]), ties by the lower id. A speculative
/// engine's verify argmax must follow this rule for [`SpeculativeGuide`]
/// to stay exact.
#[must_use]
pub fn greedy_token(logits: &[f32]) -> Option<u32> {
    finite_argmax(logits).and_then(|(i, _)| u32::try_from(i).ok())
}

/// Logits a chunk of [`finite_argmax`] spans.
const CHUNK: usize = 16;

/// The reference's argmax: a chunk's largest finite logit first (non-finite
/// read as `-inf`, a loop the compiler can vectorise), and the chunk walked
/// exactly ([`f32::total_cmp`], first wins) only when that could beat or
/// tie the best so far (a tie of zeros may hide `+0.0` after `-0.0`).
fn finite_argmax(logits: &[f32]) -> Option<(usize, f32)> {
    let mut best: Option<(usize, f32)> = None;
    for (k, chunk) in logits.chunks(CHUNK).enumerate() {
        let m = chunk.iter().fold(f32::NEG_INFINITY, |m, &l| {
            let l = if l.is_finite() { l } else { f32::NEG_INFINITY };
            if l > m { l } else { m }
        });
        if m == f32::NEG_INFINITY {
            continue;
        }
        if let Some((_, b)) = best
            && !(m > b || (m == 0.0 && b == 0.0 && b.is_sign_negative()))
        {
            continue;
        }
        for (j, &l) in chunk.iter().enumerate() {
            if l.is_finite() && best.is_none_or(|b| l.total_cmp(&b.1) == Ordering::Greater) {
                best = Some((k * CHUNK + j, l));
            }
        }
    }
    best
}

/// The single bytes `c` takes next (bit `b` of word `b / 64`).
#[must_use]
pub fn allowed_first_bytes<C: Constraint + ?Sized>(c: &C) -> [u64; 4] {
    let mut m = [0_u64; 4];
    for b in 0..=u8::MAX {
        if c.can_advance_bytes(&[b]) {
            put(&mut m, b);
        }
    }
    m
}

/// The one byte `c` takes next, if exactly one (stops at a second).
fn sole_byte<C: Constraint + ?Sized>(c: &C) -> Option<u8> {
    let mut one = None;
    for b in 0..=u8::MAX {
        if c.can_advance_bytes(&[b]) {
            if one.is_some() {
                return None;
            }
            one = Some(b);
        }
    }
    one
}

/// Failed checks in one first byte's tokens before its legal second bytes
/// are worked out (256 two-byte checks, then a bit test a token).
pub const SECOND_BYTES_AFTER: u8 = 8;

/// Legal second bytes, worked out per first byte once its tokens keep
/// failing: a token whose first two bytes are refused is refused (the
/// constraint's prefix rule), with no check of its own.
struct Seconds {
    known: [u64; 4],
    masks: [[u64; 4]; 256],
    fails: [u8; 256],
}

impl Seconds {
    const fn new() -> Self {
        Seconds {
            known: [0; 4],
            masks: [[0; 4]; 256],
            fails: [0; 256],
        }
    }

    /// Whether token `t` (first byte `b`) is known illegal.
    fn refuses(&self, index: &VocabIndex, b: u8, t: usize) -> bool {
        has(&self.known, b)
            && index
                .second(t)
                .is_some_and(|x| self.masks.get(usize::from(b)).is_some_and(|m| !has(m, x)))
    }

    /// Note a failed check of token `t` (first byte `b`).
    fn failed<C: Constraint + ?Sized>(&mut self, c: &C, index: &VocabIndex, b: u8, t: usize) {
        if has(&self.known, b) || index.second(t).is_none() {
            return;
        }
        let Some(f) = self.fails.get_mut(usize::from(b)) else {
            return;
        };
        *f = f.saturating_add(1);
        if *f < SECOND_BYTES_AFTER {
            return;
        }
        if let Some(m) = self.masks.get_mut(usize::from(b)) {
            for x in 0..=u8::MAX {
                if c.can_advance_bytes(&[b, x]) {
                    put(m, x);
                }
            }
            put(&mut self.known, b);
        }
    }
}

/// The token [`select_constrained_token`] picks, found faster: the
/// argmax first (one check); else only tokens whose first byte `c` takes
/// (and the end tokens once complete), in passes of [`PASS_ROWS`] best
/// ranked after the last pass, a first byte's dead second bytes skipped once
/// its tokens keep failing ([`SECOND_BYTES_AFTER`]); else the lowest-id
/// legal token with a non-finite logit. `None` when nothing is allowed. No
/// heap allocation.
pub fn select_constrained_token_fast<C: Constraint + ?Sized>(
    c: &C,
    logits: &[f32],
    index: &VocabIndex,
) -> Option<u32> {
    let top = finite_argmax(logits);
    if let Some((i, _)) = top
        && index.legal(c, i)
    {
        return u32::try_from(i).ok();
    }
    let skip = top.map(|t| t.0);
    let complete = c.is_complete();
    let mask = index.allowed(c);
    let n = logits.len();
    let mut seconds = Seconds::new();
    let mut above: Option<(usize, f32)> = None;
    loop {
        let mut rows = [(0_usize, 0.0_f32, None::<u8>); PASS_ROWS];
        let mut len = 0_usize;
        index.each(&mask, complete, n, |i, lead| {
            let Some(&l) = logits.get(i) else {
                return;
            };
            if !l.is_finite() || Some(i) == skip {
                return;
            }
            if lead.is_some_and(|b| seconds.refuses(index, b, i)) {
                return;
            }
            let row = (i, l);
            if above.is_some_and(|a| !ahead(a, row)) {
                return;
            }
            if len == PASS_ROWS
                && rows
                    .last()
                    .is_some_and(|&last| !ahead(row, (last.0, last.1)))
            {
                return;
            }
            let row = (i, l, lead);
            let mut at = len.min(PASS_ROWS - 1);
            while at > 0 && rows.get(at - 1).is_some_and(|&r| ahead((i, l), (r.0, r.1))) {
                rows.swap(at - 1, at);
                at -= 1;
            }
            if let Some(dst) = rows.get_mut(at) {
                *dst = row;
            }
            len = (len + 1).min(PASS_ROWS);
        });
        for &(i, _, lead) in rows.get(..len).unwrap_or_default() {
            if lead.is_some_and(|b| seconds.refuses(index, b, i)) {
                continue;
            }
            if index.legal(c, i) {
                return u32::try_from(i).ok();
            }
            if let Some(b) = lead {
                seconds.failed(c, index, b, i);
            }
        }
        if len < PASS_ROWS {
            break;
        }
        above = rows.last().map(|r| (r.0, r.1));
    }
    let mut low: Option<usize> = None;
    index.each(&mask, complete, n, |i, lead| {
        if logits.get(i).is_none_or(|l| l.is_finite()) || low.is_some_and(|m| i >= m) {
            return;
        }
        if lead.is_some_and(|b| seconds.refuses(index, b, i)) {
            return;
        }
        if index.legal(c, i) {
            low = Some(i);
        }
    });
    low.and_then(|i| u32::try_from(i).ok())
}

/// A constraint that can take bytes: what [`forced_prefix_bytes`] steps.
pub trait Advance: Constraint + Clone {
    /// Take `bytes` when allowed (nothing taken otherwise); whether taken.
    fn advance(&mut self, bytes: &[u8]) -> bool;
}

impl Advance for SchemaStepper {
    fn advance(&mut self, bytes: &[u8]) -> bool {
        self.advance_bytes(bytes).is_ok()
    }
}

impl Advance for AnswerGuide {
    /// Through [`AnswerGuide::pick`] over a one-token vocabulary of
    /// `bytes`: the reference's own check, then its own feed.
    fn advance(&mut self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return true;
        }
        self.pick(&[0.0], &[bytes.to_vec()], |_| false).is_some()
    }
}

/// The bytes `c` must take next: while it is not complete and exactly one
/// byte is legal, that byte (at most [`MAX_FORCED_BYTES`]).
#[must_use]
pub fn forced_prefix_bytes<S: Advance>(c: &S) -> Vec<u8> {
    let mut s = c.clone();
    let mut out = Vec::new();
    while out.len() < MAX_FORCED_BYTES && !s.is_complete() {
        let Some(b) = sole_byte(&s) else {
            break;
        };
        if !s.advance(&[b]) {
            break;
        }
        out.push(b);
    }
    out
}

/// How a batch of greedy tokens met the guide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecBatchOutcome {
    /// Every token was legal and is taken.
    AllAccepted {
        /// Tokens taken (through the end token when `finished`).
        count: usize,
        /// Whether an end token ended the answer (later tokens dropped).
        finished: bool,
    },
    /// Token `accepted_prefix` broke the schema: the ones before it are
    /// taken, and that position's logits choose the next token
    /// ([`SpeculativeGuide::pick_fast`]).
    NeedConstrained {
        /// Tokens taken before the refused one.
        accepted_prefix: usize,
    },
}

/// An [`AnswerGuide`] stepped by whole verified batches.
#[derive(Clone)]
pub struct SpeculativeGuide {
    guide: AnswerGuide,
    one: [Vec<u8>; 1],
}

impl fmt::Debug for SpeculativeGuide {
    /// The guide's phase only.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpeculativeGuide")
            .field("guide", &self.guide)
            .finish_non_exhaustive()
    }
}

impl SpeculativeGuide {
    /// Batches over `guide`.
    #[must_use]
    pub const fn new(guide: AnswerGuide) -> Self {
        SpeculativeGuide {
            guide,
            one: [Vec::new()],
        }
    }

    /// The guide as stepped so far.
    #[must_use]
    pub const fn guide(&self) -> &AnswerGuide {
        &self.guide
    }

    /// The guide back.
    #[must_use]
    pub fn into_guide(self) -> AnswerGuide {
        self.guide
    }

    /// Take token `t` if the guide allows it ([`AnswerGuide::pick`]'s rule
    /// and feed, over a one-token vocabulary); whether taken.
    pub fn take(&mut self, t: u32, index: &VocabIndex) -> bool {
        let eos = index.is_eos(t);
        let [one] = &mut self.one;
        one.clear();
        if !eos {
            match index.piece(t) {
                Some(p) => one.extend_from_slice(p),
                None => return false,
            }
        }
        self.guide.pick(&[0.0], &self.one, |_| eos).is_some()
    }

    /// [`AnswerGuide::pick`] by [`select_constrained_token_fast`]: the same
    /// token, taken.
    pub fn pick_fast(&mut self, logits: &[f32], index: &VocabIndex) -> Option<u32> {
        let t = select_constrained_token_fast(&self.guide, logits, index)?;
        self.take(t, index).then_some(t)
    }

    /// How many leading `draft` tokens the guide allows in turn (through
    /// an end token, which ends the count).
    #[must_use]
    pub fn check_draft_tokens(&self, draft: &[u32], index: &VocabIndex) -> usize {
        let mut s = self.clone();
        let mut n = 0;
        for &t in draft {
            if !s.take(t, index) {
                break;
            }
            n += 1;
            if index.is_eos(t) {
                break;
            }
        }
        n
    }

    /// Take a verified batch's greedy tokens ([`greedy_token`] at each
    /// position) up to the first the guide refuses, or through an end
    /// token.
    pub fn verify_greedy_batch(&mut self, greedy: &[u32], index: &VocabIndex) -> SpecBatchOutcome {
        for (k, &t) in greedy.iter().enumerate() {
            if !self.take(t, index) {
                return SpecBatchOutcome::NeedConstrained { accepted_prefix: k };
            }
            if index.is_eos(t) {
                return SpecBatchOutcome::AllAccepted {
                    count: k + 1,
                    finished: true,
                };
            }
        }
        SpecBatchOutcome::AllAccepted {
            count: greedy.len(),
            finished: false,
        }
    }

    /// Draft tokens for the bytes the guide forces next
    /// ([`forced_prefix_bytes`], [`VocabIndex::encode_forced_prefix`]), at
    /// most `max_tokens`, each checked against the guide in turn. A draft
    /// to verify, not to commit: the reference may pick a longer legal
    /// token.
    #[must_use]
    pub fn forced_draft_tokens(&self, index: &VocabIndex, max_tokens: usize) -> Vec<u32> {
        let forced = forced_prefix_bytes(&self.guide);
        let mut draft = index.encode_forced_prefix(&forced, max_tokens);
        let n = self.check_draft_tokens(&draft, index);
        draft.truncate(n);
        draft
    }
}

impl Constraint for SpeculativeGuide {
    fn can_advance_bytes(&self, bytes: &[u8]) -> bool {
        self.guide.can_advance_bytes(bytes)
    }

    fn is_complete(&self) -> bool {
        self.guide.is_complete()
    }
}
