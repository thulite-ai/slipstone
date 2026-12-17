//! Per-request sampling, shared by every backend.
//!
//! - [`SamplingOptions`]: what a request may set (`temperature`, `top_p`,
//!   `top_k`, `min_p`, `repeat_penalty`, `frequency_penalty`,
//!   `presence_penalty`, `seed`), each checked against its range
//!   ([`SamplingOptions::check`]), and merged over a server's own settings
//!   into one [`Sampler`] ([`SamplingOptions::resolve`]).
//! - [`apply_penalties`]: llama.cpp's repeat penalty over the last
//!   [`REPEAT_WINDOW`] tokens of the prompt and the output (a positive logit
//!   divided by it, any other multiplied, once a distinct token), then
//!   OpenAI's frequency and presence penalties over the tokens generated
//!   (`l -= frequency * count + presence`). [`History`] keeps both.
//! - [`sample_from_logits`]: the chain of
//!   [`bonsai_sample`](crate::gdn::bonsai_sample) over the whole
//!   vocabulary: keep the `top_k` largest logits (`0` keeps all), of those the
//!   shortest leading run whose probability reaches `top_p`, of those the ones
//!   at least `min_p` times as likely as the first, then divide by the
//!   temperature and draw with [`uniform`]`(seed, position)`. Temperature `0`
//!   takes the largest logit (ties to the lower id). Over the same candidates
//!   it picks exactly what
//!   [`bonsai_sample::pick`](crate::gdn::bonsai_sample::pick) picks over a
//!   device's top-k list, so Bonsai's fast top-k path and this one write the
//!   same tokens.
//! - [`sample_guided`]: the same chain over only the tokens an [`AnswerGuide`]
//!   allows (masked first, then cut). The vocabulary is ranked lazily and a
//!   token's legality is asked only while it can still change the draw, so a
//!   step costs a few checks where the model is sure, never a pass over every
//!   token's bytes.
//!
//! Candidates are the finite logits (`+inf` counts as the largest finite
//! value, `-inf` and NaN are never drawn), ranked by value then by the lower
//! id, the order [`crate::inkling2::schema::select_constrained_token`] uses.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    reason = "counts and offsets bounded by the vocabulary; float sums of finite weights"
)]

use std::cmp::Ordering;
use std::collections::HashMap;
use std::hash::BuildHasher;

use crate::gdn::bonsai_sample::{SampleParams, pick, uniform};
use crate::inkling2::schema::{AnswerGuide, Constraint};

/// Tokens the repeat penalty looks back over (prompt and output together).
pub const REPEAT_WINDOW: usize = 64;

/// The largest `top_k` a request may name (`0` turns the cut off).
pub const TOP_K_MAX: usize = 1_000_000;

/// Most stop sequences a request may name.
pub const STOP_MAX: usize = 4;

/// Maximum `top_logprobs` alternatives returned per token (OpenAI Chat Completions cap).
pub const TOP_LOGPROBS_MAX: usize = 20;

/// One vocabulary candidate and its `f64`-computed natural log-probability.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprobEntry {
    /// Vocabulary token ID.
    pub token_id: u32,
    /// Raw decoded token bytes (may be a partial UTF-8 sequence).
    pub bytes: Vec<u8>,
    /// Natural log-probability `ln(P(token))` computed in `f64` (clamped finite for JSON).
    pub logprob: f64,
}

/// Per-token log-probability record for OpenAI `choices[0].logprobs.content`.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    /// Chosen token and its log-probability.
    pub chosen: TokenLogprobEntry,
    /// Up to `top_logprobs` highest-probability tokens sorted descending by logit
    /// (ties broken by ascending token ID).
    pub top: Vec<TokenLogprobEntry>,
}

/// Compute exact `f64` log-softmax for `chosen_id` and the `top_k` largest-logit
/// vocabulary tokens in two linear passes without allocating a full-vocab sort.
/// Non-finite logits (`NaN` / `-inf`) never produce non-finite JSON values.
pub fn compute_token_logprob<F>(
    logits: &[f32],
    chosen_id: u32,
    top_k: usize,
    mut piece_of: F,
) -> TokenLogprob
where
    F: FnMut(u32) -> Vec<u8>,
{
    let k = top_k.min(TOP_LOGPROBS_MAX);
    // Unify `+inf` handling with `sampling::value(l)` (`+inf -> f32::MAX`) so
    // ranking and log-softmax agree across every candidate token.
    let norm_val = |v: f32| -> Option<f64> {
        if v.is_nan() || v == f32::NEG_INFINITY {
            None
        } else {
            Some(f64::from(value(v)))
        }
    };
    let mut max_logit = f64::NEG_INFINITY;
    for &v in logits {
        if let Some(f) = norm_val(v)
            && f > max_logit
        {
            max_logit = f;
        }
    }
    let mut sum_exp = 0.0_f64;
    let mut top: Vec<(u32, f64)> = Vec::with_capacity(k.saturating_add(1));

    for (idx, &v) in logits.iter().enumerate() {
        let Some(f) = norm_val(v) else {
            continue;
        };
        if max_logit.is_finite() {
            sum_exp += (f - max_logit).exp();
        }
        if k > 0
            && let Ok(tid) = u32::try_from(idx)
        {
            let worst_ok = top.len() < k
                || top.last().is_some_and(|&(w_id, w_val)| {
                    f > w_val || (f.to_bits() == w_val.to_bits() && tid < w_id)
                });
            if worst_ok {
                let pos = top
                    .binary_search_by(|&(o_id, o_val)| {
                        f.total_cmp(&o_val).then_with(|| o_id.cmp(&tid))
                    })
                    .unwrap_or_else(|e| e);
                top.insert(pos, (tid, f));
                if top.len() > k {
                    top.pop();
                }
            }
        }
    }

    // Subtract `max_logit` BEFORE subtracting `sum_exp.ln()` so extreme finite
    // magnitudes (e.g. `2^80`) never absorb `ln(sum_exp)` into floating rounding.
    let ln_sum_exp = if max_logit.is_finite() && sum_exp > 0.0 {
        sum_exp.ln()
    } else {
        0.0
    };
    let to_lp = |val: Option<f64>| -> f64 {
        match val {
            Some(v) if max_logit.is_finite() && sum_exp > 0.0 => {
                ((v - max_logit) - ln_sum_exp).min(0.0)
            }
            _ => -9999.0,
        }
    };

    let chosen_val = usize::try_from(chosen_id)
        .ok()
        .and_then(|i| logits.get(i).copied())
        .and_then(norm_val);
    let chosen = TokenLogprobEntry {
        token_id: chosen_id,
        bytes: piece_of(chosen_id),
        logprob: to_lp(chosen_val),
    };
    let top_entries = top
        .into_iter()
        .map(|(tid, val)| TokenLogprobEntry {
            token_id: tid,
            bytes: piece_of(tid),
            logprob: to_lp(Some(val)),
        })
        .collect();

    TokenLogprob {
        chosen,
        top: top_entries,
    }
}

/// Compare two top-K log-probability lists on their shared token IDs, returning
/// `(symmetric_kl_nats, probability_cosine)` for differential parity checks.
#[must_use]
pub fn logprob_kl_and_cosine(
    ref_top: &[TokenLogprobEntry],
    cand_top: &[TokenLogprobEntry],
) -> (f64, f64) {
    let eps = 1e-12_f64;
    let mut keys: Vec<u32> = Vec::with_capacity(ref_top.len().saturating_add(cand_top.len()));
    for e in ref_top.iter().chain(cand_top.iter()) {
        if !keys.contains(&e.token_id) {
            keys.push(e.token_id);
        }
    }
    if keys.is_empty() {
        return (0.0, 1.0);
    }
    let prob = |list: &[TokenLogprobEntry], id: u32| -> f64 {
        list.iter()
            .find(|e| e.token_id == id)
            .map_or(eps, |e| e.logprob.exp().max(eps))
    };
    let mut p_vec: Vec<f64> = keys.iter().map(|&id| prob(ref_top, id)).collect();
    let mut q_vec: Vec<f64> = keys.iter().map(|&id| prob(cand_top, id)).collect();
    let ps: f64 = p_vec.iter().sum();
    let qs: f64 = q_vec.iter().sum();
    if ps > 0.0 {
        for x in &mut p_vec {
            *x /= ps;
        }
    }
    if qs > 0.0 {
        for x in &mut q_vec {
            *x /= qs;
        }
    }
    let mut sym_kl = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut np = 0.0_f64;
    let mut nq = 0.0_f64;
    for (p, q) in p_vec.iter().zip(q_vec.iter()) {
        sym_kl += f64::midpoint(p * (p / q).ln(), q * (q / p).ln());
        dot += p * q;
        np += p * p;
        nq += q * q;
    }
    let cos = if np > 0.0 && nq > 0.0 {
        (dot / (np.sqrt() * nq.sqrt())).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    (sym_kl.max(0.0), cos)
}

/// The sampling settings one request sent: `None` for a field it left out
/// (the server's own setting stands).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SamplingOptions {
    /// Logits are divided by this before the draw; `0` takes the largest
    /// logit (finite, `0` to `2`).
    pub temperature: Option<f32>,
    /// The probability the kept leading run must reach (finite, over `0`, at
    /// most `1`).
    pub top_p: Option<f32>,
    /// Candidates kept, largest logit first (`0` keeps all; at most
    /// [`TOP_K_MAX`]).
    pub top_k: Option<usize>,
    /// A candidate under this share of the first one's probability is dropped
    /// (finite, `0` to `1`).
    pub min_p: Option<f32>,
    /// llama.cpp's repeat penalty over the last [`REPEAT_WINDOW`] tokens
    /// (finite, [`REPEAT_PENALTY_MIN`] to `10`; `1` is off).
    pub repeat_penalty: Option<f32>,
    /// OpenAI's frequency penalty over the tokens generated (finite, `-2` to
    /// `2`; `0` is off).
    pub frequency_penalty: Option<f32>,
    /// OpenAI's presence penalty over the tokens generated (finite, `-2` to
    /// `2`; `0` is off).
    pub presence_penalty: Option<f32>,
    /// The seed of the request's draws (any `u64`); without one the server
    /// takes its own.
    pub seed: Option<u64>,
}

/// The smallest `repeat_penalty` a request may name: a logit grows at most a
/// hundredfold under it.
pub const REPEAT_PENALTY_MIN: f64 = 0.01;

/// A float field's range (finite, `lo..=hi`, over `lo` when `open`) and what a
/// request is told when its value is not in it.
#[derive(Clone, Copy, Debug)]
struct FloatRange {
    key: &'static str,
    lo: f64,
    hi: f64,
    open: bool,
    why: &'static str,
}

impl FloatRange {
    /// Whether `v`, as the request sent it (before any narrowing), is in the
    /// range.
    fn holds(&self, v: f64) -> bool {
        v.is_finite() && v <= self.hi && if self.open { v > self.lo } else { v >= self.lo }
    }

    /// Whether `v` is in the range as an `f32` holds it (each bound narrowed
    /// as the value is). Narrowing keeps order, so whatever [`Self::holds`]
    /// passes narrows into it, but for a value just over an open bound that
    /// narrows onto it.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the bounds narrowed as the values are"
    )]
    fn holds_f32(&self, v: f32) -> bool {
        let (lo, hi) = (self.lo as f32, self.hi as f32);
        v.is_finite() && v <= hi && if self.open { v > lo } else { v >= lo }
    }
}

const TEMPERATURE: FloatRange = FloatRange {
    key: "temperature",
    lo: 0.0,
    hi: 2.0,
    open: false,
    why: "temperature: a number from 0 to 2",
};
const TOP_P: FloatRange = FloatRange {
    key: "top_p",
    lo: 0.0,
    hi: 1.0,
    open: true,
    why: "top_p: a number over 0, at most 1",
};
const MIN_P: FloatRange = FloatRange {
    key: "min_p",
    lo: 0.0,
    hi: 1.0,
    open: false,
    why: "min_p: a number from 0 to 1",
};
const REPEAT_PENALTY: FloatRange = FloatRange {
    key: "repeat_penalty",
    lo: REPEAT_PENALTY_MIN,
    hi: 10.0,
    open: false,
    why: "repeat_penalty: a number from 0.01 to 10",
};
const FREQUENCY_PENALTY: FloatRange = FloatRange {
    key: "frequency_penalty",
    lo: -2.0,
    hi: 2.0,
    open: false,
    why: "frequency_penalty: a number from -2 to 2",
};
const PRESENCE_PENALTY: FloatRange = FloatRange {
    key: "presence_penalty",
    lo: -2.0,
    hi: 2.0,
    open: false,
    why: "presence_penalty: a number from -2 to 2",
};

/// Every float field a request may set.
const FLOAT_RANGES: [FloatRange; 6] = [
    TEMPERATURE,
    TOP_P,
    MIN_P,
    REPEAT_PENALTY,
    FREQUENCY_PENALTY,
    PRESENCE_PENALTY,
];

/// A request's float field `key` (`temperature`, `top_p`, `min_p`,
/// `repeat_penalty`, `frequency_penalty` or `presence_penalty`) with the value
/// `v` it sent, read as an `f64`: checked against the field's range before it
/// is narrowed to the `f32` the sampler draws with (so `2.00000001` is out of
/// a range that ends at `2`, not rounded into it), then checked again as
/// narrowed (`1e-50` narrows to `0`, which is not over `0`).
///
/// # Errors
///
/// The field's range, as `name: the range` (or that `key` names no float
/// field).
pub fn narrow_field(key: &str, v: f64) -> Result<f32, String> {
    let range = FLOAT_RANGES
        .iter()
        .find(|r| r.key == key)
        .ok_or_else(|| format!("{key}: not a sampling number"))?;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "checked against the range first; the sampler draws in f32"
    )]
    let narrowed = v as f32;
    if range.holds(v) && range.holds_f32(narrowed) {
        Ok(narrowed)
    } else {
        Err(range.why.to_owned())
    }
}

impl SamplingOptions {
    /// Whether no field was set.
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Whether every field set is in its range (as an `f32` holds it; a
    /// request's values are checked before they are narrowed, by
    /// [`narrow_field`]).
    ///
    /// # Errors
    ///
    /// The first field out of range, as `name: the range`.
    pub fn check(&self) -> Result<(), String> {
        let float = |r: &FloatRange, v: Option<f32>| (v.is_none_or(|v| r.holds_f32(v)), r.why);
        let checks: [(bool, &str); 7] = [
            float(&TEMPERATURE, self.temperature),
            float(&TOP_P, self.top_p),
            (
                self.top_k.is_none_or(|k| k <= TOP_K_MAX),
                "top_k: an integer from 0 to 1000000",
            ),
            float(&MIN_P, self.min_p),
            float(&REPEAT_PENALTY, self.repeat_penalty),
            float(&FREQUENCY_PENALTY, self.frequency_penalty),
            float(&PRESENCE_PENALTY, self.presence_penalty),
        ];
        match checks.iter().find(|(ok, _)| !ok) {
            Some((_, why)) => Err((*why).to_owned()),
            None => Ok(()),
        }
    }

    /// Whether the request names a setting that only a draw uses (`top_p`,
    /// `top_k`, `min_p` or `seed`): with no temperature of its own and a
    /// greedy server, it is drawn at temperature `1`.
    #[must_use]
    pub const fn names_a_draw(&self) -> bool {
        self.top_p.is_some() || self.top_k.is_some() || self.min_p.is_some() || self.seed.is_some()
    }

    /// The sampler for this request over the server's own settings `base`
    /// (`None`: a greedy server), drawing with `seed`. Each field the request
    /// set replaces the server's. On a greedy server a request that names a
    /// draw ([`Self::names_a_draw`]) and no temperature is drawn at
    /// temperature `1` from the whole vocabulary (no cut it did not name);
    /// one that names only penalties stays greedy, over the penalized logits.
    #[must_use]
    pub fn resolve(&self, base: Option<SampleParams>, seed: u64) -> Sampler {
        let (temperature, top_k, top_p, min_p) = match base {
            Some(b) => (b.temp, b.top_k, b.top_p, b.min_p),
            None => (if self.names_a_draw() { 1.0 } else { 0.0 }, 0, 1.0, 0.0),
        };
        Sampler {
            temperature: self.temperature.unwrap_or(temperature),
            top_k: self.top_k.unwrap_or(top_k),
            top_p: self.top_p.unwrap_or(top_p),
            min_p: self.min_p.unwrap_or(min_p),
            repeat_penalty: self.repeat_penalty.unwrap_or(1.0),
            frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
            presence_penalty: self.presence_penalty.unwrap_or(0.0),
            seed,
        }
    }
}

/// One request's sampling, every field decided ([`SamplingOptions::resolve`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampler {
    /// `0` takes the largest logit; else the draw's temperature.
    pub temperature: f32,
    /// Candidates kept (`0`: all).
    pub top_k: usize,
    /// The leading run's probability (`1`: no cut).
    pub top_p: f32,
    /// The share of the first one's probability a candidate needs (`0`: no cut).
    pub min_p: f32,
    /// The repeat penalty (`1`: off).
    pub repeat_penalty: f32,
    /// The frequency penalty (`0`: off).
    pub frequency_penalty: f32,
    /// The presence penalty (`0`: off).
    pub presence_penalty: f32,
    /// The seed of every draw.
    pub seed: u64,
}

impl Sampler {
    /// The largest logit every step, no penalty.
    pub const GREEDY: Sampler = Sampler {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repeat_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        seed: 0,
    };

    /// Whether each token is the largest (penalized) logit's.
    #[must_use]
    pub fn greedy(&self) -> bool {
        self.temperature.is_nan() || self.temperature <= 0.0
    }

    /// Whether any penalty changes the logits.
    #[must_use]
    #[allow(clippy::float_cmp, reason = "the off values are exact")]
    pub fn penalized(&self) -> bool {
        self.repeat_penalty != 1.0 || self.frequency_penalty != 0.0 || self.presence_penalty != 0.0
    }

    /// Greedy with no penalty: a backend's own decoding (speculative or not,
    /// no logits read back) writes exactly these tokens.
    #[must_use]
    pub fn plain_greedy(&self) -> bool {
        self.greedy() && !self.penalized()
    }

    /// The device chain a top-k sampler runs ([`SampleParams`]), when this
    /// sampler is one: a draw, no penalty and `1..=`[`MAX_TOP_K`](crate::gdn::bonsai_sample::MAX_TOP_K)
    /// candidates.
    /// Its tokens are the ones [`Sampler::pick`] writes over the same logits.
    #[must_use]
    pub fn device_params(&self) -> Option<SampleParams> {
        let p = SampleParams {
            temp: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
        };
        (!self.greedy() && !self.penalized() && p.valid()).then_some(p)
    }

    /// The token for absolute position `pos` from `logits` (penalized
    /// already, when penalties apply): [`sample_from_logits`] under this
    /// sampler.
    #[must_use]
    pub fn pick(&self, logits: &[f32], pos: u64) -> u32 {
        sample_from_logits(
            logits,
            if self.greedy() { 0.0 } else { self.temperature },
            self.top_k,
            self.top_p,
            self.min_p,
            self.seed,
            pos,
        )
    }

    /// The token for absolute position `pos` from `scores` (keeping penalized
    /// values in `f64` through ranking and sampling differences).
    #[must_use]
    pub fn pick_scores(&self, scores: &PenalizedLogits<'_>, pos: u64) -> u32 {
        if scores.is_raw() {
            return self.pick(scores.raw, pos);
        }
        if self.greedy() {
            return argmax_f64(scores).unwrap_or(0);
        }
        let cfg = Chain {
            temp: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
        };
        chain_f64(scores, cfg, uniform(self.seed, pos), true, &mut |_| true).unwrap_or(0)
    }
    /// Compute exact `f64` normalized sampling probabilities over already-sorted
    /// (descending) finite logits `vals` under this sampler's `(temperature, top_k,
    /// top_p, min_p)`.
    #[must_use]
    pub fn probs_over_sorted_f64(&self, vals: &[f64]) -> Vec<f64> {
        if vals.is_empty() {
            return Vec::new();
        }
        if self.greedy() {
            let mut out = vec![0.0_f64; vals.len()];
            if let Some(first) = out.first_mut() {
                *first = 1.0;
            }
            return out;
        }
        let cfg = Chain {
            temp: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
        };
        probs_f64(cfg, vals)
    }

    /// Compute the exact filtered, normalized `f64` target distribution `P`
    /// `(token_id, probability)` over `scores` matching [`Self::pick_scores`].
    #[must_use]
    pub fn distribution_f64(&self, scores: &PenalizedLogits<'_>) -> Vec<(u32, f64)> {
        if self.greedy() {
            return argmax_f64(scores).map_or_else(Vec::new, |id| vec![(id, 1.0)]);
        }
        let cfg = Chain {
            temp: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
        };
        distribution_f64_inner(scores, cfg)
    }

    /// Exact lossless full-vocabulary Leviathan/Chen speculative verification for
    /// one draft position `pos`.
    ///
    /// Accepts `draft_tok` (drawn from normalized `Q = (draft_probs, draft_ids)`)
    /// with probability `min(1, P(draft_tok) / Q(draft_tok))`, and on rejection
    /// samples from the exact normalized full-vocabulary residual
    /// `max(0, P(v) - Q(v))`. For every token `v` in the vocabulary, the marginal
    /// output distribution equals `P(v)` identically.
    #[must_use]
    #[allow(
        clippy::too_many_lines,
        reason = "exact O(V + K log K) Leviathan/Chen acceptance and residual draw"
    )]
    pub fn verify_speculative_scores(
        &self,
        scores: &PenalizedLogits<'_>,
        draft_tok: u32,
        draft: (&[f64], &[u32]),
        pos: u64,
    ) -> (u32, bool) {
        const ACCEPT_MASK: u64 = 0xA5A5_A5A5_A5A5_A5A5;
        const RESIDUAL_MASK: u64 = 0x5A5A_5A5A_5A5A_5A5A;

        if self.greedy() {
            let best = argmax_f64(scores).unwrap_or(0);
            return (best, best == draft_tok);
        }

        let dist = self.distribution_f64(scores);
        if dist.is_empty() {
            return (0, draft_tok == 0);
        }

        let (draft_probs, draft_ids) = draft;
        let mut q_pairs: Vec<(u32, f64)> =
            Vec::with_capacity(draft_ids.len().min(draft_probs.len()));
        let mut q_sum = 0.0_f64;
        for (&id, &qp) in draft_ids.iter().zip(draft_probs.iter()) {
            if qp.is_finite() && qp > 0.0 {
                q_pairs.push((id, qp));
                q_sum += qp;
            }
        }
        q_pairs.sort_unstable_by_key(|&(id, _)| id);
        let mut q_sorted: Vec<(u32, f64)> = Vec::with_capacity(q_pairs.len());
        if q_sum > 0.0 {
            for (id, qp) in q_pairs {
                let norm = qp / q_sum;
                if let Some(last) = q_sorted.last_mut()
                    && last.0 == id
                {
                    last.1 += norm;
                } else {
                    q_sorted.push((id, norm));
                }
            }
        }
        let q_lookup = |tok: u32| -> f64 {
            q_sorted
                .binary_search_by_key(&tok, |&(id, _)| id)
                .ok()
                .and_then(|i| q_sorted.get(i).map(|&(_, q)| q))
                .unwrap_or(0.0)
        };

        let p_d = dist
            .iter()
            .find(|&&(id, _)| id == draft_tok)
            .map_or(0.0, |&(_, p)| p);
        let q_d = q_lookup(draft_tok);
        let r = uniform(self.seed ^ ACCEPT_MASK, pos);
        if q_d > 0.0 && (p_d >= q_d || r * q_d < p_d) {
            return (draft_tok, true);
        }

        let mut resid = Vec::with_capacity(dist.len());
        let mut rsum = 0.0_f64;
        if self.top_k == 0 && self.top_p >= 1.0 && self.min_p <= 0.0 {
            // `distribution_f64_inner` fast path emits `dist` in strictly ascending `id` order;
            // merge-walk `q_sorted` in O(V + K) with zero binary searches.
            let mut qi = 0_usize;
            for &(id, p) in &dist {
                while qi < q_sorted.len() && q_sorted.get(qi).is_some_and(|&(qid, _)| qid < id) {
                    qi += 1;
                }
                let q = if let Some(&(qid, qp)) = q_sorted.get(qi)
                    && qid == id
                {
                    qi += 1;
                    qp
                } else {
                    0.0
                };
                let diff = (p - q).max(0.0);
                if diff > 0.0 {
                    resid.push((id, diff));
                    rsum += diff;
                }
            }
        } else {
            for &(id, p) in &dist {
                let diff = (p - q_lookup(id)).max(0.0);
                if diff > 0.0 {
                    resid.push((id, diff));
                    rsum += diff;
                }
            }
        }
        let u_res = uniform(self.seed ^ RESIDUAL_MASK, pos);
        if rsum > 0.0 {
            let aim = u_res * rsum;
            let mut run = 0.0_f64;
            for &(id, w) in &resid {
                run += w;
                if aim < run {
                    return (id, false);
                }
            }
            if let Some(&(id, _)) = resid.last() {
                return (id, false);
            }
        }
        let p_sum: f64 = dist.iter().map(|&(_, p)| p).sum();
        let aim = u_res * p_sum;
        let mut run = 0.0_f64;
        let mut fallback_id = dist.first().map_or(0, |&(id, _)| id);
        for &(id, p) in &dist {
            if p > 0.0 {
                fallback_id = id;
            }
            run += p;
            if aim < run {
                return (id, false);
            }
        }
        (fallback_id, false)
    }
}
/// The tokens penalties look at: the last [`REPEAT_WINDOW`] of the prompt and
/// the output, and how often each token was generated.
#[derive(Clone, Debug, Default)]
pub struct History {
    recent: Vec<u32>,
    counts: HashMap<u32, u32>,
}

impl History {
    /// The history after `prompt` and the `generated` tokens so far.
    #[must_use]
    pub fn new(prompt: &[u32], generated: &[u32]) -> Self {
        let mut h = History::default();
        let tail = prompt
            .len()
            .saturating_sub(REPEAT_WINDOW.saturating_sub(generated.len()));
        h.recent
            .extend_from_slice(prompt.get(tail..).unwrap_or_default());
        for &t in generated {
            h.push(t);
        }
        h
    }

    /// Note a generated token.
    pub fn push(&mut self, token: u32) {
        if self.recent.len() >= REPEAT_WINDOW {
            self.recent.remove(0);
        }
        self.recent.push(token);
        *self.counts.entry(token).or_insert(0) += 1;
    }

    /// The window the repeat penalty reads, oldest first.
    #[must_use]
    pub fn recent(&self) -> &[u32] {
        &self.recent
    }

    /// How often each token was generated.
    #[must_use]
    pub const fn counts(&self) -> &HashMap<u32, u32> {
        &self.counts
    }

    /// Penalize `logits` under `sampler` ([`apply_penalties`]); nothing when
    /// no penalty is set.
    pub fn apply(&self, sampler: &Sampler, logits: &mut [f32]) {
        if sampler.penalized() {
            apply_penalties(
                logits,
                sampler.repeat_penalty,
                sampler.frequency_penalty,
                sampler.presence_penalty,
                &self.recent,
                &self.counts,
            );
        }
    }

    /// Build exact `f64` penalized scores over `logits` under `sampler` without
    /// mutating `logits`, clamping, or shifting unrelated tokens.
    #[must_use]
    pub fn penalize<'a>(&self, sampler: &Sampler, logits: &'a [f32]) -> PenalizedLogits<'a> {
        if !sampler.penalized() {
            return PenalizedLogits::raw(logits);
        }
        PenalizedLogits::new(
            logits,
            sampler.repeat_penalty,
            sampler.frequency_penalty,
            sampler.presence_penalty,
            &self.recent,
            &self.counts,
        )
    }
}

/// Finite stand-in for `+inf` in `f64` scoring: strictly above any penalized
/// finite `f32` logit (`<= 1e80`), while keeping `top - top == 0.0`.
const POS_INF_SCORE: f64 = 1e300;

/// Raw `f32` logits paired with sparse `f64` penalized overrides for touched
/// finite tokens. Keeping penalized scores in `f64` preserves exact ranking
/// and softmax differences across both unguided and grammar-guided decoding
/// even when penalties carry logits past `±f32::MAX`.
#[derive(Clone, Debug)]
pub struct PenalizedLogits<'a> {
    raw: &'a [f32],
    overrides: Vec<(usize, f64)>,
}

impl<'a> PenalizedLogits<'a> {
    /// Wrap `raw` logits with no penalty overrides.
    #[must_use]
    pub const fn raw(raw: &'a [f32]) -> Self {
        Self {
            raw,
            overrides: Vec::new(),
        }
    }

    /// Compute exact `f64` penalized overrides for `raw` under the given
    /// repeat, frequency, and presence penalties. Non-finite logits (`±inf`,
    /// `NaN`) are never overridden.
    #[must_use]
    pub fn new<S: BuildHasher>(
        raw: &'a [f32],
        repeat_penalty: f32,
        freq_penalty: f32,
        pres_penalty: f32,
        recent_window: &[u32],
        gen_counts: &HashMap<u32, u32, S>,
    ) -> Self {
        let mut overrides = compute_penalized_overrides(
            raw,
            repeat_penalty,
            freq_penalty,
            pres_penalty,
            recent_window,
            gen_counts,
        );
        overrides.sort_unstable_by_key(|&(i, _)| i);
        Self { raw, overrides }
    }

    /// Whether no penalty overrode any token.
    #[must_use]
    pub fn is_raw(&self) -> bool {
        self.overrides.is_empty()
    }

    fn raw_f64(&self, idx: usize) -> f64 {
        if let Ok(pos) = self.overrides.binary_search_by_key(&idx, |&(i, _)| i)
            && let Some(&(_, v)) = self.overrides.get(pos)
        {
            return v;
        }
        self.raw.get(idx).map_or(f64::NEG_INFINITY, |&l| {
            if l == f32::INFINITY {
                POS_INF_SCORE
            } else {
                f64::from(l)
            }
        })
    }

    fn is_candidate(&self, idx: usize) -> bool {
        self.raw.get(idx).is_some_and(|&l| candidate(l))
    }

    fn is_finite_raw(&self, idx: usize) -> bool {
        self.raw.get(idx).is_some_and(|&l| l.is_finite())
    }

    fn value(&self, id: u32) -> f64 {
        usize::try_from(id).map_or(f64::NEG_INFINITY, |i| self.raw_f64(i))
    }
}

#[allow(clippy::float_cmp, reason = "the off values (1.0 and 0.0) are exact")]
fn compute_penalized_overrides<S: BuildHasher>(
    logits: &[f32],
    repeat_penalty: f32,
    freq_penalty: f32,
    pres_penalty: f32,
    recent_window: &[u32],
    gen_counts: &HashMap<u32, u32, S>,
) -> Vec<(usize, f64)> {
    let do_repeat = repeat_penalty != 1.0;
    let do_freq = freq_penalty != 0.0 || pres_penalty != 0.0;
    if !do_repeat && !do_freq {
        return Vec::new();
    }
    let rp = f64::from(repeat_penalty);
    let fp = f64::from(freq_penalty);
    let pp = f64::from(pres_penalty);

    let seen: Vec<usize> = if do_repeat {
        let mut s: Vec<usize> = recent_window
            .iter()
            .filter_map(|&t| usize::try_from(t).ok().filter(|&i| i < logits.len()))
            .collect();
        s.sort_unstable();
        s.dedup();
        s
    } else {
        Vec::new()
    };

    let mut touched: Vec<(usize, f64)> = Vec::new();
    if do_repeat {
        for &i in &seen {
            if let Some(&raw) = logits.get(i)
                && raw.is_finite()
            {
                let mut v = f64::from(raw);
                v = if v > 0.0 { v / rp } else { v * rp };
                if do_freq
                    && let Ok(tid) = u32::try_from(i)
                    && let Some(&count) = gen_counts.get(&tid)
                    && count > 0
                {
                    v -= fp * f64::from(count) + pp;
                }
                touched.push((i, v));
            }
        }
    }
    if do_freq {
        for (&tid, &count) in gen_counts {
            if count == 0 {
                continue;
            }
            let Ok(i) = usize::try_from(tid) else {
                continue;
            };
            if do_repeat && seen.binary_search(&i).is_ok() {
                continue;
            }
            if let Some(&raw) = logits.get(i)
                && raw.is_finite()
            {
                let v = f64::from(raw) - (fp * f64::from(count) + pp);
                touched.push((i, v));
            }
        }
    }
    touched
}

/// `v` as the nearest finite `f32`: a magnitude past `f32::MAX` becomes it.
#[allow(
    clippy::cast_possible_truncation,
    reason = "clamped into the f32 range first"
)]
fn finite_f32(v: f64) -> f32 {
    let max = f64::from(f32::MAX);
    v.clamp(-max, max) as f32
}

/// Penalize `logits` in place: each distinct token of `recent_window` once by
/// llama.cpp's repeat penalty (`l / repeat_penalty` for a positive logit, else
/// `l * repeat_penalty`), then each generated token by OpenAI's penalties
/// (`l -= freq_penalty * count + pres_penalty`, `count` from `gen_counts`).
/// Token ids past `logits` are skipped. Only finite logits change, and they
/// stay finite: a `-inf` mask stays `-inf` and `+inf`/`NaN` are untouched.
/// All penalty arithmetic runs in `f64` and narrows via clamp into
/// `[-f32::MAX, f32::MAX]`. Callers that need overflow-free ranking across
/// `±f32::MAX` (including grammar-guided decoding) should use
/// [`History::penalize`] with [`Sampler::pick_scores`] /
/// [`sample_guided_scores`].
pub fn apply_penalties<S: BuildHasher>(
    logits: &mut [f32],
    repeat_penalty: f32,
    freq_penalty: f32,
    pres_penalty: f32,
    recent_window: &[u32],
    gen_counts: &HashMap<u32, u32, S>,
) {
    let touched = compute_penalized_overrides(
        logits,
        repeat_penalty,
        freq_penalty,
        pres_penalty,
        recent_window,
        gen_counts,
    );
    for (i, v) in touched {
        if let Some(slot) = logits.get_mut(i) {
            *slot = finite_f32(v);
        }
    }
}

/// Whether a logit may be drawn (finite, or `+inf`).
fn candidate(l: f32) -> bool {
    !l.is_nan() && l > f32::NEG_INFINITY
}

/// A candidate's value: `+inf` as the largest finite one.
fn value(l: f32) -> f32 {
    if l == f32::INFINITY { f32::MAX } else { l }
}

/// The largest logit's token (ties to the lower id), `-inf` and NaN skipped.
fn argmax(logits: &[f32]) -> Option<u32> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &l) in logits.iter().enumerate() {
        if candidate(l) && best.is_none_or(|(_, b)| value(l).total_cmp(&b) == Ordering::Greater) {
            best = Some((i, value(l)));
        }
    }
    best.and_then(|(i, _)| u32::try_from(i).ok())
}

/// The candidates of `logits` in rank order (value, then the lower id),
/// sorted only as far as asked.
struct Ranked<'a> {
    logits: &'a [f32],
    /// Every candidate's id: the first `sorted` in rank order, every later one
    /// ranked after all of them.
    ids: Vec<u32>,
    sorted: usize,
}

impl<'a> Ranked<'a> {
    fn new(logits: &'a [f32]) -> Self {
        let ids = logits
            .iter()
            .enumerate()
            .filter(|(_, l)| candidate(**l))
            .filter_map(|(i, _)| u32::try_from(i).ok())
            .collect();
        Ranked {
            logits,
            ids,
            sorted: 0,
        }
    }

    fn len(&self) -> usize {
        self.ids.len()
    }

    fn value(&self, id: u32) -> f32 {
        usize::try_from(id)
            .ok()
            .and_then(|i| self.logits.get(i))
            .map_or(f32::NEG_INFINITY, |&l| value(l))
    }

    /// Sort until the first `k` (at most all) are the best `k` in order.
    fn ensure(&mut self, k: usize) {
        let k = k.min(self.ids.len());
        if k <= self.sorted {
            return;
        }
        let logits = self.logits;
        let at = |id: u32| {
            usize::try_from(id)
                .ok()
                .and_then(|i| logits.get(i))
                .map_or(f32::NEG_INFINITY, |&l| value(l))
        };
        let order = |a: &u32, b: &u32| at(*b).total_cmp(&at(*a)).then(a.cmp(b));
        let need = k - self.sorted;
        let rest = self.ids.get_mut(self.sorted..).unwrap_or_default();
        if need < rest.len() {
            rest.select_nth_unstable_by(need - 1, order);
        }
        if let Some(head) = rest.get_mut(..need) {
            head.sort_unstable_by(order);
        }
        self.sorted = k;
    }

    /// The id at rank `i` (sorting as far as needed), `None` past the end.
    fn at(&mut self, i: usize) -> Option<u32> {
        if i >= self.sorted {
            self.ensure((i + 1).max(self.sorted.saturating_mul(2)).max(64));
        }
        self.ids.get(i).copied()
    }

    /// `f` of every candidate ranked after rank `i`, summed.
    fn sum_after(&self, i: usize, f: impl Fn(f32) -> f64) -> f64 {
        self.ids
            .get(i + 1..)
            .unwrap_or_default()
            .iter()
            .map(|&id| f(self.value(id)))
            .sum()
    }
}

/// The chain's settings for one draw.
#[derive(Clone, Copy, Debug)]
struct Chain {
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
}

/// The weights the chain cuts by (temperature one) and draws by
/// (temperature `temp`), as [`crate::gdn::bonsai_sample::probs`] computes
/// them.
fn weight(v: f32, top: f32, heat: f64) -> f64 {
    (f64::from(v - top) / heat).exp()
}

/// Of the cumulative weights `cum`, how many [`crate::gdn::bonsai_sample::probs`]'
/// `top_p` stage keeps for `goal`: one past the leading run that stays under
/// it, or `None` when every known weight stays under it and more may follow.
fn top_p_cut(cum: &[f64], goal: f64, exhausted: bool) -> Option<usize> {
    let under = cum.iter().take_while(|&&c| c < goal).count();
    if under < cum.len() {
        Some(under + 1)
    } else if exhausted {
        Some(cum.len())
    } else {
        None
    }
}

/// Of the cumulative weights `cum`, the index a draw at `aim` lands on (the
/// first whose run passes it), or `None` when no known one does.
fn draw_at(cum: &[f64], aim: f64) -> Option<usize> {
    let before = cum.iter().take_while(|&&c| aim >= c).count();
    (before < cum.len()).then_some(before)
}

/// The relative slack over `n` candidates' weights: well past the rounding
/// that summing them in any order leaves (at most half an `f64` epsilon of
/// the sum a term, `n` terms), so a bound widened by it holds the sum
/// [`crate::gdn::bonsai_sample::probs`] makes, in its own order, and each
/// comparison it makes against that sum.
#[allow(
    clippy::cast_precision_loss,
    reason = "a count of candidates; any rounding of it is far under the slack's margin"
)]
fn slack(n: usize) -> f64 {
    8.0 * f64::EPSILON * (n as f64 + 2.0)
}

/// The chain over the candidates `legal` allows, drawn at `point` (in
/// `[0, 1)`): the token, or `None` when no finite candidate is allowed.
///
/// Its result is [`crate::gdn::bonsai_sample::pick`]'s over the allowed
/// candidates fully sorted, bit for bit: the same sums in the same order
/// decide every cut and the draw. Ranking is lazy, so the mass of the
/// unranked rest is known only as a bound: with `all_legal` (no mask) its sum
/// in another order, within [`slack`] of the sum in rank order; under a mask,
/// anything from none of it to all of it. A cut or a draw is taken early only
/// where both ends of the bound give the same answer; otherwise ranking (and
/// asking `legal`) goes on, to the end if need be, where the sums are the
/// sorted chain's own.
#[allow(
    clippy::too_many_lines,
    reason = "the chain's stages over a lazily ranked vocabulary, in order"
)]
fn chain(
    logits: &[f32],
    cfg: Chain,
    point: f64,
    all_legal: bool,
    legal: &mut dyn FnMut(u32) -> bool,
) -> Option<u32> {
    let mut ranked = Ranked::new(logits);
    let total = ranked.len();
    let mut ids: Vec<u32> = Vec::new();
    let mut vals: Vec<f32> = Vec::new();
    let mut seen = 0_usize;

    // A bounded top-k: the first `top_k` allowed candidates decide all, and
    // the device chain's own code draws over them.
    if cfg.top_k > 0 && cfg.top_k < total {
        ranked.ensure(cfg.top_k);
        while ids.len() < cfg.top_k {
            let Some(id) = ranked.at(seen) else {
                break;
            };
            seen += 1;
            if legal(id) {
                ids.push(id);
                vals.push(ranked.value(id));
            }
        }
        if ids.is_empty() {
            return None;
        }
        let params = SampleParams {
            temp: cfg.temp,
            top_k: ids.len(),
            top_p: cfg.top_p,
            min_p: cfg.min_p,
        };
        return ids.get(pick(&params, &vals, point)).copied();
    }

    // The whole vocabulary: rank in growing batches until the cut and the draw
    // are settled.
    let heat = f64::from(cfg.temp);
    let cut_p = cfg.top_p < 1.0;
    let cut_min = cfg.min_p > 0.0;
    // The first allowed candidate's value and the relative `min_p` gap in f64
    // (promoted before subtraction so large finite logits keep sub-ULP precision).
    let mut first: Option<(f32, f64)> = None;
    // Mass (temperature one, and `temp`) ranked after the first allowed one,
    // and how much of it is examined so far.
    let (mut rest1, mut rest_t, mut seen1, mut seen_t) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut cum1, mut cum_t): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut batch = 64_usize;
    loop {
        let goal = (seen + batch).min(total);
        while seen < goal {
            let Some(id) = ranked.at(seen) else {
                break;
            };
            let value = ranked.value(id);
            if let Some((top, _)) = first {
                seen1 += weight(value, top, 1.0);
                seen_t += weight(value, top, heat);
            }
            if legal(id) {
                if first.is_none() {
                    let min_gap = if cut_min {
                        f64::from(cfg.min_p).ln()
                    } else {
                        f64::NEG_INFINITY
                    };
                    first = Some((value, min_gap));
                    rest1 = ranked.sum_after(seen, |x| weight(x, value, 1.0));
                    if !cut_p && !cut_min {
                        rest_t = ranked.sum_after(seen, |x| weight(x, value, heat));
                    }
                }
                let top = first.map_or(value, |(top, _)| top);
                let w1 = weight(value, top, 1.0);
                let wt = weight(value, top, heat);
                cum1.push(cum1.last().copied().unwrap_or(0.0) + w1);
                cum_t.push(cum_t.last().copied().unwrap_or(0.0) + wt);
                ids.push(id);
                vals.push(value);
            }
            seen += 1;
        }
        batch = batch.saturating_mul(2);
        let exhausted = seen >= total;
        let Some((top, min_gap)) = first else {
            if exhausted {
                return None;
            }
            continue;
        };
        let below_min_p = |x: f32| cut_min && (f64::from(x) - f64::from(top)) < min_gap;
        // What is left unexamined may hold this much allowed mass: all of it
        // without a mask, from none to all of it under one; widened by the
        // slack either way, since the rest was summed in another order than
        // the sorted chain sums it (and its own sum rounds too).
        let tol = slack(total);
        let left = |rest: f64, examined: f64| -> (f64, f64) {
            if exhausted {
                return (0.0, 0.0);
            }
            let left = (rest - examined).max(0.0);
            let pad = tol * (1.0 + rest);
            if all_legal {
                ((left - pad).max(0.0), left + pad)
            } else {
                (0.0, left + pad)
            }
        };
        let next_below_floor = exhausted
            || ranked
                .at(seen)
                .is_some_and(|id| below_min_p(ranked.value(id)));
        // Allowed candidates at or over the floor, among those known; all of
        // them once the floor is passed.
        let over_floor = vals.iter().take_while(|&&x| !below_min_p(x)).count();
        let kept: Option<usize> = if cut_p {
            let (lo, hi) = left(rest1, seen1);
            let mass = cum1.last().copied().unwrap_or(0.0);
            let goal_lo = f64::from(cfg.top_p) * (mass + lo);
            let goal_hi = f64::from(cfg.top_p) * (mass + hi);
            let cut_lo = top_p_cut(&cum1, goal_lo, exhausted);
            let cut_hi = top_p_cut(&cum1, goal_hi, exhausted);
            match (cut_lo, cut_hi) {
                (Some(lo), Some(hi)) if lo == hi => {
                    // Every known candidate is over the floor until it is passed.
                    Some(if next_below_floor {
                        lo.min(over_floor)
                    } else {
                        lo
                    })
                }
                // The cut lies at or past the floor's end: the floor decides.
                _ if cut_min && next_below_floor && cut_lo.is_none_or(|lo| lo >= over_floor) => {
                    Some(over_floor)
                }
                _ => None,
            }
        } else if cut_min {
            next_below_floor.then_some(over_floor)
        } else if exhausted {
            // Every allowed candidate stays, all of them known: the sorted
            // chain's own draw over them.
            Some(vals.len())
        } else {
            // Every allowed candidate stays: the draw itself must settle. The
            // sorted chain normalizes the weights before it draws, so its aim
            // and runs differ from these by rounding too: the aim is widened
            // by the slack again.
            let (lo, hi) = left(rest_t, seen_t);
            let mass = cum_t.last().copied().unwrap_or(0.0);
            let at_lo = draw_at(&cum_t, point * (mass + lo) * (1.0 - tol));
            let at_hi = draw_at(&cum_t, point * (mass + hi) * (1.0 + tol));
            if let (Some(lo), Some(hi)) = (at_lo, at_hi)
                && lo == hi
            {
                return ids.get(lo).copied();
            }
            None
        };
        if let Some(keep) = kept {
            let keep = if keep == 0 { 1 } else { keep.min(vals.len()) };
            let params = SampleParams {
                temp: cfg.temp,
                top_k: keep,
                top_p: 1.0,
                min_p: 0.0,
            };
            let kept_vals = vals.get(..keep).unwrap_or_default();
            return ids.get(pick(&params, kept_vals, point)).copied();
        }
        if exhausted {
            // Unreachable: with nothing left every bound is exact and settles.
            return ids.first().copied();
        }
    }
}

/// The token for absolute position `pos` from `logits` (penalized already):
/// the largest logit at `temp` `0` (ties to the lower id), else the chain
/// `top_k` (`0`: all) -> `top_p` -> `min_p` -> `temp` over every finite
/// logit, drawn with [`uniform`]`(seed, pos)`. `-inf` (a mask) and NaN are
/// never drawn; with no finite logit at all, token `0`.
#[must_use]
pub fn sample_from_logits(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    seed: u64,
    pos: u64,
) -> u32 {
    if temp.is_nan() || temp <= 0.0 {
        return argmax(logits).unwrap_or(0);
    }
    let cfg = Chain {
        temp,
        top_k,
        top_p,
        min_p,
    };
    chain(logits, cfg, uniform(seed, pos), true, &mut |_| true).unwrap_or(0)
}

/// Whether `guide` takes token `t` now: an end token once the answer is whole,
/// else a token with bytes the guide allows (the rule of
/// [`crate::inkling2::schema::select_constrained_token`]).
fn allowed(guide: &AnswerGuide, t: u32, pieces: &[Vec<u8>], eos: bool) -> bool {
    if eos {
        return guide.is_complete();
    }
    usize::try_from(t)
        .ok()
        .and_then(|i| pieces.get(i))
        .is_some_and(|p| !p.is_empty() && guide.can_advance_bytes(p))
}

/// Feed token `t` to `guide` ([`AnswerGuide::pick`] over a one-token
/// vocabulary: its own check, then its own feed); whether it was taken.
fn take(guide: &mut AnswerGuide, t: u32, pieces: &[Vec<u8>], eos: bool) -> bool {
    let one = if eos {
        Vec::new()
    } else {
        match usize::try_from(t).ok().and_then(|i| pieces.get(i)) {
            Some(p) => p.clone(),
            None => return false,
        }
    };
    guide.pick(&[0.0], &[one], |_| eos).is_some()
}

/// The token for absolute position `pos` under `guide` (taken by it): at
/// temperature `0` [`AnswerGuide::pick`] over `logits`; else `sampler`'s
/// chain over the tokens the guide allows, drawn as [`sample_from_logits`]
/// draws (so with every token allowed the two agree). `pieces[t]` is token
/// `t`'s bytes, `is_eos` the end tokens (allowed once the answer is whole). A
/// legal token whose logit is not finite is taken only when no finite one is
/// (the lowest id). `None` when the guide allows nothing.
pub fn sample_guided(
    guide: &mut AnswerGuide,
    logits: &[f32],
    pieces: &[Vec<u8>],
    is_eos: impl Fn(u32) -> bool,
    sampler: &Sampler,
    pos: u64,
) -> Option<u32> {
    if sampler.greedy() {
        return guide.pick(logits, pieces, is_eos);
    }
    let cfg = Chain {
        temp: sampler.temperature,
        top_k: sampler.top_k,
        top_p: sampler.top_p,
        min_p: sampler.min_p,
    };
    let chosen = {
        let g: &AnswerGuide = guide;
        let mut legal = |t: u32| allowed(g, t, pieces, is_eos(t));
        chain(logits, cfg, uniform(sampler.seed, pos), false, &mut legal).or_else(|| {
            (0..logits.len())
                .filter(|&i| logits.get(i).is_some_and(|&l| !candidate(l)))
                .filter_map(|i| u32::try_from(i).ok())
                .find(|&t| legal(t))
        })
    }?;
    take(guide, chosen, pieces, is_eos(chosen)).then_some(chosen)
}

/// Like [`sample_guided`], over exact `f64` [`PenalizedLogits`] so penalized
/// scores never collapse at `±f32::MAX` or shift unrelated tokens before the
/// guide filters legal candidates.
pub fn sample_guided_scores(
    guide: &mut AnswerGuide,
    scores: &PenalizedLogits<'_>,
    pieces: &[Vec<u8>],
    is_eos: impl Fn(u32) -> bool,
    sampler: &Sampler,
    pos: u64,
) -> Option<u32> {
    if scores.is_raw() {
        return sample_guided(guide, scores.raw, pieces, is_eos, sampler, pos);
    }
    let chosen = {
        let g: &AnswerGuide = guide;
        let mut legal = |t: u32| allowed(g, t, pieces, is_eos(t));
        if sampler.greedy() {
            let mut ranked = RankedF64::new(scores);
            let mut found = None;
            for i in 0..ranked.len() {
                let Some(id) = ranked.at(i) else {
                    break;
                };
                // Match AnswerGuide::pick: pass over non-finite scores (+inf,
                // -inf, NaN) while any finite legal token exists.
                if usize::try_from(id).is_ok_and(|idx| scores.is_finite_raw(idx)) && legal(id) {
                    found = Some(id);
                    break;
                }
            }
            found.or_else(|| {
                (0..scores.raw.len())
                    .filter(|&i| !scores.is_finite_raw(i))
                    .filter_map(|i| u32::try_from(i).ok())
                    .find(|&t| legal(t))
            })
        } else {
            let cfg = Chain {
                temp: sampler.temperature,
                top_k: sampler.top_k,
                top_p: sampler.top_p,
                min_p: sampler.min_p,
            };
            chain_f64(scores, cfg, uniform(sampler.seed, pos), false, &mut legal).or_else(|| {
                (0..scores.raw.len())
                    .filter(|&i| !scores.is_candidate(i))
                    .filter_map(|i| u32::try_from(i).ok())
                    .find(|&t| legal(t))
            })
        }
    }?;
    take(guide, chosen, pieces, is_eos(chosen)).then_some(chosen)
}

fn argmax_f64(scores: &PenalizedLogits<'_>) -> Option<u32> {
    let mut best: Option<(usize, f64)> = None;
    for i in 0..scores.raw.len() {
        if scores.is_candidate(i) {
            let v = scores.raw_f64(i);
            if best.is_none_or(|(_, b)| v.total_cmp(&b) == Ordering::Greater) {
                best = Some((i, v));
            }
        }
    }
    best.and_then(|(i, _)| u32::try_from(i).ok())
}

struct RankedF64<'a> {
    scores: &'a PenalizedLogits<'a>,
    ids: Vec<u32>,
    sorted: usize,
}

impl<'a> RankedF64<'a> {
    fn new(scores: &'a PenalizedLogits<'a>) -> Self {
        let ids = (0..scores.raw.len())
            .filter(|&i| scores.is_candidate(i))
            .filter_map(|i| u32::try_from(i).ok())
            .collect();
        Self {
            scores,
            ids,
            sorted: 0,
        }
    }

    fn len(&self) -> usize {
        self.ids.len()
    }

    fn value(&self, id: u32) -> f64 {
        self.scores.value(id)
    }

    fn ensure(&mut self, k: usize) {
        let k = k.min(self.ids.len());
        if k <= self.sorted {
            return;
        }
        let scores = self.scores;
        let order = |a: &u32, b: &u32| scores.value(*b).total_cmp(&scores.value(*a)).then(a.cmp(b));
        let need = k - self.sorted;
        let rest = self.ids.get_mut(self.sorted..).unwrap_or_default();
        if need < rest.len() {
            rest.select_nth_unstable_by(need - 1, order);
        }
        if let Some(head) = rest.get_mut(..need) {
            head.sort_unstable_by(order);
        }
        self.sorted = k;
    }

    fn at(&mut self, i: usize) -> Option<u32> {
        if i >= self.sorted {
            self.ensure((i + 1).max(self.sorted.saturating_mul(2)).max(64));
        }
        self.ids.get(i).copied()
    }

    fn sum_after(&self, i: usize, f: impl Fn(f64) -> f64) -> f64 {
        self.ids
            .get(i + 1..)
            .unwrap_or_default()
            .iter()
            .map(|&id| f(self.value(id)))
            .sum()
    }
}

fn weight_f64(v: f64, top: f64, heat: f64) -> f64 {
    ((v - top) / heat).exp()
}

fn probs_f64(cfg: Chain, vals: &[f64]) -> Vec<f64> {
    let Some(&top) = vals.first() else {
        return Vec::new();
    };
    let mut kept = if cfg.top_k > 0 {
        vals.len().min(cfg.top_k)
    } else {
        vals.len()
    };
    if cfg.top_p < 1.0 {
        let w1: Vec<f64> = vals
            .iter()
            .take(kept)
            .map(|&v| weight_f64(v, top, 1.0))
            .collect();
        let goal = f64::from(cfg.top_p) * w1.iter().sum::<f64>();
        let mut run = 0.0_f64;
        let short = w1.iter().take_while(|&&x| {
            run += x;
            run < goal
        });
        kept = short.count().saturating_add(1).min(kept);
    }
    if cfg.min_p > 0.0 {
        let log_min_p = f64::from(cfg.min_p).ln();
        kept = vals
            .iter()
            .take(kept)
            .take_while(|&&v| v - top >= log_min_p)
            .count()
            .max(1);
    }
    let heat = f64::from(cfg.temp);
    let mut wt: Vec<f64> = vals
        .iter()
        .take(kept)
        .map(|&v| weight_f64(v, top, heat))
        .collect();
    let sum: f64 = wt.iter().sum();
    if sum > 0.0 {
        for x in &mut wt {
            *x /= sum;
        }
    } else if let Some(first) = wt.first_mut() {
        *first = 1.0;
    }
    wt
}

#[allow(
    clippy::too_many_lines,
    reason = "exact f64 distribution matching chain_f64 over full vocabulary"
)]
fn distribution_f64_inner(scores: &PenalizedLogits<'_>, cfg: Chain) -> Vec<(u32, f64)> {
    let heat = f64::from(cfg.temp);
    // Fast O(V) zero-sort path when no top_k/top_p/min_p cut is active.
    if cfg.top_k == 0 && cfg.top_p >= 1.0 && cfg.min_p <= 0.0 {
        let mut max_v = f64::NEG_INFINITY;
        let mut any = false;
        for i in 0..scores.raw.len() {
            if scores.is_candidate(i) {
                let v = scores.raw_f64(i);
                if !any || v > max_v {
                    max_v = v;
                    any = true;
                }
            }
        }
        if !any {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(scores.raw.len());
        let mut sum = 0.0_f64;
        for i in 0..scores.raw.len() {
            if scores.is_candidate(i)
                && let Ok(id) = u32::try_from(i)
            {
                let v = scores.raw_f64(i);
                let w = weight_f64(v, max_v, heat);
                if w > 0.0 {
                    sum += w;
                    out.push((id, w));
                }
            }
        }
        if sum > 0.0 {
            for &mut (_, ref mut p) in &mut out {
                *p /= sum;
            }
        }
        return out;
    }

    let mut ranked = RankedF64::new(scores);
    let total = ranked.len();
    if total == 0 {
        return Vec::new();
    }
    if cfg.top_k > 0 && cfg.top_k < total {
        ranked.ensure(cfg.top_k);
        let mut ids = Vec::with_capacity(cfg.top_k);
        let mut vals = Vec::with_capacity(cfg.top_k);
        for i in 0..cfg.top_k {
            if let Some(id) = ranked.at(i) {
                ids.push(id);
                vals.push(ranked.value(id));
            }
        }
        let ps = probs_f64(cfg, &vals);
        return ids.into_iter().zip(ps).collect();
    }

    let cut_p = cfg.top_p < 1.0;
    let cut_min = cfg.min_p > 0.0;
    let log_min_p = if cut_min {
        f64::from(cfg.min_p).ln()
    } else {
        f64::NEG_INFINITY
    };
    let mut ids = Vec::new();
    let mut vals = Vec::new();
    let mut seen = 0_usize;
    let mut first: Option<f64> = None;
    let mut rest1 = 0.0_f64;
    let mut seen1 = 0.0_f64;
    let mut cum1: Vec<f64> = Vec::new();
    let mut batch = 64_usize;
    let kept = loop {
        let goal = (seen + batch).min(total);
        while seen < goal {
            let Some(id) = ranked.at(seen) else {
                break;
            };
            let v = ranked.value(id);
            if let Some(top) = first {
                seen1 += weight_f64(v, top, 1.0);
            } else {
                first = Some(v);
                rest1 = ranked.sum_after(seen, |x| weight_f64(x, v, 1.0));
            }
            let top = first.unwrap_or(v);
            cum1.push(cum1.last().copied().unwrap_or(0.0) + weight_f64(v, top, 1.0));
            ids.push(id);
            vals.push(v);
            seen += 1;
        }
        batch = batch.saturating_mul(2);
        let exhausted = seen >= total;
        let Some(top) = first else {
            return Vec::new();
        };
        let over_floor = vals
            .iter()
            .take_while(|&&v| !cut_min || (v - top) >= log_min_p)
            .count()
            .max(1);
        let next_below_floor = cut_min && (over_floor < vals.len() || exhausted);
        let tol = slack(total);
        if cut_p {
            let (lo, hi) = if exhausted {
                (0.0, 0.0)
            } else {
                let rem = (rest1 - seen1).max(0.0);
                let pad = tol * (1.0 + rest1);
                ((rem - pad).max(0.0), rem + pad)
            };
            let mass = cum1.last().copied().unwrap_or(0.0);
            let cut_lo = top_p_cut(&cum1, f64::from(cfg.top_p) * (mass + lo), exhausted);
            let cut_hi = top_p_cut(&cum1, f64::from(cfg.top_p) * (mass + hi), exhausted);
            match (cut_lo, cut_hi) {
                (Some(lo), Some(hi)) if lo == hi => {
                    break if next_below_floor {
                        lo.min(over_floor)
                    } else {
                        lo
                    };
                }
                _ if cut_min && next_below_floor && cut_lo.is_none_or(|lo| lo >= over_floor) => {
                    break over_floor;
                }
                _ if exhausted => break vals.len(),
                _ => {}
            }
        } else if cut_min {
            if next_below_floor || exhausted {
                break over_floor;
            }
        } else if exhausted {
            break vals.len();
        }
    };
    let keep = kept.clamp(1, vals.len());
    let draw_cfg = Chain {
        temp: cfg.temp,
        top_k: keep,
        top_p: 1.0,
        min_p: 0.0,
    };
    let ps = probs_f64(draw_cfg, vals.get(..keep).unwrap_or_default());
    ids.into_iter().take(keep).zip(ps).collect()
}

fn pick_f64(cfg: Chain, vals: &[f64], point: f64) -> usize {
    let Some(&top) = vals.first() else {
        return 0;
    };
    let mut kept = if cfg.top_k > 0 {
        vals.len().min(cfg.top_k)
    } else {
        vals.len()
    };
    if cfg.top_p < 1.0 {
        let w1: Vec<f64> = vals
            .iter()
            .take(kept)
            .map(|&v| weight_f64(v, top, 1.0))
            .collect();
        let goal = f64::from(cfg.top_p) * w1.iter().sum::<f64>();
        let mut run = 0.0_f64;
        let short = w1.iter().take_while(|&&x| {
            run += x;
            run < goal
        });
        kept = short.count().saturating_add(1).min(kept);
    }
    if cfg.min_p > 0.0 {
        let log_min_p = f64::from(cfg.min_p).ln();
        kept = vals
            .iter()
            .take(kept)
            .take_while(|&&v| v - top >= log_min_p)
            .count()
            .max(1);
    }
    let heat = f64::from(cfg.temp);
    let wt: Vec<f64> = vals
        .iter()
        .take(kept)
        .map(|&v| weight_f64(v, top, heat))
        .collect();
    let sum: f64 = wt.iter().sum();
    if sum <= 0.0 {
        return 0;
    }
    let aim = point * sum;
    let mut run = 0.0_f64;
    let before = wt.iter().take_while(|&&x| {
        run += x;
        aim >= run
    });
    before.count().min(wt.len().saturating_sub(1))
}

#[allow(
    clippy::too_many_lines,
    reason = "exact f64 mirror of chain() for penalized scores"
)]
fn chain_f64(
    scores: &PenalizedLogits<'_>,
    cfg: Chain,
    point: f64,
    all_legal: bool,
    legal: &mut dyn FnMut(u32) -> bool,
) -> Option<u32> {
    let mut ranked = RankedF64::new(scores);
    let total = ranked.len();
    let mut ids: Vec<u32> = Vec::new();
    let mut vals: Vec<f64> = Vec::new();
    let mut seen = 0_usize;

    if cfg.top_k > 0 && cfg.top_k < total {
        ranked.ensure(cfg.top_k);
        while ids.len() < cfg.top_k {
            let Some(id) = ranked.at(seen) else {
                break;
            };
            seen += 1;
            if legal(id) {
                ids.push(id);
                vals.push(ranked.value(id));
            }
        }
        if ids.is_empty() {
            return None;
        }
        return ids.get(pick_f64(cfg, &vals, point)).copied();
    }

    let heat = f64::from(cfg.temp);
    let cut_p = cfg.top_p < 1.0;
    let cut_min = cfg.min_p > 0.0;
    let log_min_p = if cut_min {
        f64::from(cfg.min_p).ln()
    } else {
        f64::NEG_INFINITY
    };
    let mut first: Option<f64> = None;
    let (mut rest1, mut rest_t, mut seen1, mut seen_t) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut cum1, mut cum_t): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut batch = 64_usize;
    loop {
        let goal = (seen + batch).min(total);
        while seen < goal {
            let Some(id) = ranked.at(seen) else {
                break;
            };
            let value = ranked.value(id);
            if let Some(top) = first {
                seen1 += weight_f64(value, top, 1.0);
                seen_t += weight_f64(value, top, heat);
            }
            if legal(id) {
                if first.is_none() {
                    first = Some(value);
                    rest1 = ranked.sum_after(seen, |x| weight_f64(x, value, 1.0));
                    if !cut_p && !cut_min {
                        rest_t = ranked.sum_after(seen, |x| weight_f64(x, value, heat));
                    }
                }
                let top = first.unwrap_or(value);
                let w1 = weight_f64(value, top, 1.0);
                let wt = weight_f64(value, top, heat);
                cum1.push(cum1.last().copied().unwrap_or(0.0) + w1);
                cum_t.push(cum_t.last().copied().unwrap_or(0.0) + wt);
                ids.push(id);
                vals.push(value);
            }
            seen += 1;
        }
        batch = batch.saturating_mul(2);
        let exhausted = seen >= total;
        let Some(top) = first else {
            if exhausted {
                return None;
            }
            continue;
        };
        let tol = slack(total);
        let left = |rest: f64, examined: f64| -> (f64, f64) {
            if exhausted {
                return (0.0, 0.0);
            }
            let left = (rest - examined).max(0.0);
            let pad = tol * (1.0 + rest);
            if all_legal {
                ((left - pad).max(0.0), left + pad)
            } else {
                (0.0, left + pad)
            }
        };
        let next_below_floor = exhausted
            || ranked
                .at(seen)
                .is_some_and(|id| ranked.value(id) - top < log_min_p);
        let over_floor = vals.iter().take_while(|&&x| x - top >= log_min_p).count();
        let kept: Option<usize> = if cut_p {
            let (lo, hi) = left(rest1, seen1);
            let mass = cum1.last().copied().unwrap_or(0.0);
            let goal_lo = f64::from(cfg.top_p) * (mass + lo);
            let goal_hi = f64::from(cfg.top_p) * (mass + hi);
            let cut_lo = top_p_cut(&cum1, goal_lo, exhausted);
            let cut_hi = top_p_cut(&cum1, goal_hi, exhausted);
            match (cut_lo, cut_hi) {
                (Some(lo), Some(hi)) if lo == hi => Some(if next_below_floor {
                    lo.min(over_floor)
                } else {
                    lo
                }),
                _ if cut_min && next_below_floor && cut_lo.is_none_or(|lo| lo >= over_floor) => {
                    Some(over_floor)
                }
                _ => None,
            }
        } else if cut_min {
            next_below_floor.then_some(over_floor)
        } else if exhausted {
            Some(vals.len())
        } else {
            let (lo, hi) = left(rest_t, seen_t);
            let mass = cum_t.last().copied().unwrap_or(0.0);
            let at_lo = draw_at(&cum_t, point * (mass + lo) * (1.0 - tol));
            let at_hi = draw_at(&cum_t, point * (mass + hi) * (1.0 + tol));
            if let (Some(lo), Some(hi)) = (at_lo, at_hi)
                && lo == hi
            {
                return ids.get(lo).copied();
            }
            None
        };
        if let Some(keep) = kept {
            let keep = if keep == 0 { 1 } else { keep.min(vals.len()) };
            let draw_cfg = Chain {
                temp: cfg.temp,
                top_k: keep,
                top_p: 1.0,
                min_p: 0.0,
            };
            let kept_vals = vals.get(..keep).unwrap_or_default();
            return ids.get(pick_f64(draw_cfg, kept_vals, point)).copied();
        }
        if exhausted {
            return ids.first().copied();
        }
    }
}

#[cfg(test)]
#[path = "tests_sampling.rs"]
mod tests;
