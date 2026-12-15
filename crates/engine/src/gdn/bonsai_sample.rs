//! Token sampling for the Bonsai decode.
//!
//! The model file names its own settings (`general.sampling.*`: temperature,
//! top-k, top-p, min-p), and this model family answers worse when the largest
//! logit is always taken. The chain here is the one those settings are written
//! for, in its usual order: keep the `top_k` largest logits, of those the
//! smallest leading run whose probability reaches `top_p`, of those the ones at
//! least `min_p` times as likely as the first, then divide by the temperature
//! and draw.
//!
//! The number a plain/greedy-drafted draw uses comes from the request's seed
//! and the token's absolute position alone ([`uniform`]), so greedy-drafted
//! verification matches plain sampling for the same `(seed, pos)`. Under
//! Leviathan/Chen sampled verification ([`verify_speculative_step`]), each
//! position preserves the exact marginal target distribution `P` (while the
//! concrete realization for a fixed seed depends on the proposal stream `Q`).
#![forbid(unsafe_code)]

/// The most candidates a draw may weigh (the device lists this many a row at most).
pub const MAX_TOP_K: usize = 64;

/// The settings of one sampling chain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleParams {
    /// Logits are divided by this before the draw (over `0`).
    pub temp: f32,
    /// Candidates kept, largest logit first (`1..=MAX_TOP_K`).
    pub top_k: usize,
    /// Probability the kept leading run must reach (`(0, 1]`; `1` keeps all).
    pub top_p: f32,
    /// A candidate under this share of the first one's probability is dropped
    /// (`[0, 1]`; `0` drops none).
    pub min_p: f32,
}

impl SampleParams {
    /// What the Bonsai 2.5 model file recommends (`general.sampling.*`).
    pub const MODEL: Self = Self {
        temp: 1.0,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.05,
    };

    /// Whether every setting is in its range.
    #[must_use]
    pub fn valid(&self) -> bool {
        self.temp.is_finite()
            && self.temp > 0.0
            && (1..=MAX_TOP_K).contains(&self.top_k)
            && self.top_p > 0.0
            && self.top_p <= 1.0
            && (0.0..=1.0).contains(&self.min_p)
    }
}

/// A number in `[0, 1)` fixed by `seed` and `pos` (a SplitMix64 round over both).
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "the top 53 bits fit an f64 exactly"
)]
pub fn uniform(seed: u64, pos: u64) -> f64 {
    let mut z = seed ^ pos.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z >> 11) as f64 / 9_007_199_254_740_992.0
}

/// Normalized probabilities of the kept leading slice of `vals` (sorted largest
/// logit first) under `params`, following the exact `top_k -> top_p -> min_p -> temp`
/// filter chain of [`pick`]. Returns an empty slice only when `vals` is empty.
#[must_use]
pub fn probs(params: &SampleParams, vals: &[f32]) -> Vec<f64> {
    let mut kept = vals.len().min(params.top_k);
    let Some(&top) = vals.first() else {
        return Vec::new();
    };
    if top.is_infinite() && top.is_sign_positive() {
        let mut pos_inf: Vec<f64> = vals
            .iter()
            .take(kept)
            .map(|&v| {
                if v.is_infinite() && v.is_sign_positive() {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let sum: f64 = pos_inf.iter().sum();
        if params.top_p < 1.0 {
            let goal = f64::from(params.top_p) * sum;
            let mut run = 0.0_f64;
            let short = pos_inf.iter().take_while(|&&x| {
                run += x;
                run < goal
            });
            kept = short.count().saturating_add(1).min(kept);
            pos_inf.truncate(kept);
        }
        let kept_sum: f64 = pos_inf.iter().sum();
        return pos_inf.into_iter().map(|x| x / kept_sum).collect();
    }
    if !top.is_finite() {
        #[allow(
            clippy::cast_precision_loss,
            reason = "kept <= MAX_TOP_K (64), exact in f64"
        )]
        let inv = 1.0 / (kept as f64);
        return vec![inv; kept];
    }
    let top_f64 = f64::from(top);
    let weights = |n: usize, heat: f64| -> Vec<f64> {
        vals.iter()
            .take(n)
            .map(|&v| {
                if v.is_finite() {
                    ((f64::from(v) - top_f64) / heat).exp()
                } else {
                    0.0
                }
            })
            .collect()
    };
    if params.top_p < 1.0 {
        let w = weights(kept, 1.0);
        let goal = f64::from(params.top_p) * w.iter().sum::<f64>();
        let mut run = 0.0_f64;
        let short = w.iter().take_while(|&&x| {
            run += x;
            run < goal
        });
        kept = short.count().saturating_add(1).min(kept);
    }
    if params.min_p > 0.0 {
        let min_gap = f64::from(params.min_p).ln();
        kept = vals
            .iter()
            .take(kept)
            .take_while(|&&v| v.is_finite() && (f64::from(v) - top_f64) >= min_gap)
            .count()
            .max(1);
    }
    let w = weights(kept, f64::from(params.temp));
    let sum: f64 = w.iter().sum();
    if sum > 0.0 {
        w.into_iter().map(|x| x / sum).collect()
    } else {
        vec![1.0]
    }
}

/// Draw an index in `0..p.len()` from normalized probabilities `p` using `u` in `[0, 1)`.
fn draw_probs(p: &[f64], u: f64) -> usize {
    let aim = u * p.iter().sum::<f64>();
    let mut run = 0.0_f64;
    let before = p.iter().take_while(|&&x| {
        run += x;
        aim >= run
    });
    before.count().min(p.len().saturating_sub(1))
}

/// Domain separation masks so draft, accept, and residual draws at the same `(seed, pos)`
/// use statistically independent SplitMix64 streams.
pub const DRAFT_SEED_MASK: u64 = 0x1111_2222_3333_4444;
const ACCEPT_SEED_MASK: u64 = 0xA5A5_A5A5_A5A5_A5A5;
const RESIDUAL_SEED_MASK: u64 = 0x5A5A_5A5A_5A5A_5A5A;

/// Exact lossless Leviathan/Chen speculative verification for one draft position.
///
/// Given target top-`k` sorted logits `target_vals` and token ids `target_ids`,
/// a proposed `draft_tok` drawn from `Q` (`draft_probs`, `draft_ids`, where
/// `draft_probs[i]` is the exact probability with which `draft_ids[i]` was drawn),
/// and `(seed, pos)`:
/// - Computes exact target probabilities `P` over `target_vals` under `params`.
/// - Accepts `draft_tok` with probability `min(1, P(draft_tok) / Q(draft_tok))`.
/// - On rejection, samples from the exact normalized residual `max(0, P(x) - Q(x))`.
///
/// For EVERY token `x` in the full vocabulary (even tokens omitted from the draft's
/// shortlist, where `Q(x) = 0`), the marginal probability of emitting `x` equals `P(x)`
/// identically. Returns `(emitted_tok, accepted)`.
#[must_use]
pub fn verify_speculative_step(
    params: &SampleParams,
    target: (&[f32], &[u32]),
    draft_tok: u32,
    draft: (&[f32], &[u32]),
    seed: u64,
    pos: u64,
) -> (u32, bool) {
    let (target_vals, target_ids) = target;
    let (draft_probs, draft_ids) = draft;
    let p = probs(params, target_vals);
    let n_p = p.len().min(target_ids.len());
    if n_p == 0 {
        return (draft_tok, true);
    }
    let q_sum: f64 = draft_probs
        .iter()
        .take(draft_ids.len())
        .map(|&v| f64::from(v.max(0.0)))
        .sum();
    let q_norm = |tok: u32| -> f64 {
        if q_sum <= 0.0 {
            return 0.0;
        }
        draft_ids
            .iter()
            .zip(draft_probs.iter())
            .filter(|&(&id, _)| id == tok)
            .map(|(_, &qp)| f64::from(qp.max(0.0)))
            .sum::<f64>()
            / q_sum
    };
    let p_d = target_ids
        .iter()
        .take(n_p)
        .position(|&id| id == draft_tok)
        .and_then(|i| p.get(i).copied())
        .unwrap_or(0.0);
    let q_d = q_norm(draft_tok);
    let r = uniform(seed ^ ACCEPT_SEED_MASK, pos);
    if q_d > 0.0 && r * q_d < p_d {
        return (draft_tok, true);
    }
    let mut resid = Vec::with_capacity(n_p);
    let mut rsum = 0.0_f64;
    for (&tid, &pp) in target_ids.iter().zip(p.iter()).take(n_p) {
        let diff = (pp - q_norm(tid)).max(0.0);
        resid.push(diff);
        rsum += diff;
    }
    let u_res = uniform(seed ^ RESIDUAL_SEED_MASK, pos);
    let idx = if rsum > 0.0 {
        draw_probs(&resid, u_res)
    } else {
        draw_probs(p.get(..n_p).unwrap_or(&[]), u_res)
    };
    (target_ids.get(idx).copied().unwrap_or(draft_tok), false)
}

/// Which of `vals` (a row's largest logits, largest first) the number `u` in
/// `[0, 1)` picks under `params`: an index into `vals`, `0` when it is empty.
#[must_use]
pub fn pick(params: &SampleParams, vals: &[f32], u: f64) -> usize {
    let p = probs(params, vals);
    draw_probs(&p, u)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::float_cmp,
    clippy::decimal_bitwise_operands,
    clippy::expect_used,
    reason = "unit tests over small fixed tables"
)]
mod tests {
    use super::{MAX_TOP_K, SampleParams, pick, uniform};

    /// Every stage open: all candidates, no cut, temperature one.
    const OPEN: SampleParams = SampleParams {
        temp: 1.0,
        top_k: MAX_TOP_K,
        top_p: 1.0,
        min_p: 0.0,
    };

    /// Logits whose probabilities are `shares` (each over the first).
    fn logits(shares: &[f64]) -> Vec<f32> {
        shares.iter().map(|s| (s / shares[0]).ln() as f32).collect()
    }

    /// The chain written again from its definition, sharing no code or
    /// arithmetic with [`super::probs`]: over `vals` (largest first) keep the
    /// `top_k` largest; normalize them (a softmax at temperature one, shifted
    /// by the largest of them); keep the shortest leading run whose
    /// normalized probability reaches `top_p`; of those keep the ones whose
    /// probability is at least `min_p` times the first's (a ratio of
    /// probabilities, not a floor of logits); then a softmax at the
    /// temperature over what is kept. With the margin each cut was decided
    /// by (how near a run came to `top_p`, a ratio's log to `min_p`'s), so a table
    /// that sits on a tie, where any two summing orders may part, is told
    /// apart from one where the chain is not in doubt.
    fn oracle(params: &SampleParams, vals: &[f32]) -> (Vec<f64>, f64) {
        let k = params.top_k.min(vals.len());
        let top = vals[..k]
            .iter()
            .map(|&v| f64::from(v))
            .fold(f64::NEG_INFINITY, f64::max);
        let soft = |n: usize, t: f64| -> Vec<f64> {
            let e: Vec<f64> = vals[..n]
                .iter()
                .map(|&v| ((f64::from(v) - top) / t).exp())
                .collect();
            let z: f64 = e.iter().rev().sum();
            e.into_iter().map(|x| x / z).collect()
        };
        let p = soft(k, 1.0);
        let mut margin = f64::INFINITY;
        let mut kept = k;
        if params.top_p < 1.0 {
            let goal = f64::from(params.top_p);
            let mut run = 0.0_f64;
            for (i, &x) in p.iter().enumerate() {
                run += x;
                margin = margin.min((run - goal).abs());
                if run >= goal {
                    kept = i.saturating_add(1);
                    break;
                }
            }
        }
        if params.min_p > 0.0 {
            let share = f64::from(params.min_p);
            // Measured in log units: the chain's floor is an f32 sum.
            for &x in &p[..kept] {
                margin = margin.min(((x / p[0]).ln() - share.ln()).abs());
            }
            kept = p[..kept]
                .iter()
                .take_while(|&&x| x / p[0] >= share)
                .count()
                .max(1);
        }
        (soft(kept, f64::from(params.temp)), margin)
    }

    #[test]
    fn the_oracle_and_the_chain_agree_wherever_the_chain_is_not_at_a_tie() {
        use super::probs;
        let mut checked = 0_u32;
        for seed in 0..40_u64 {
            // A device row of up to 64, largest first, steep or flat.
            let n = 2 + (uniform(seed, 999) * 62.0) as usize;
            let steep = 0.05 + 2.0 * uniform(seed, 998) as f32;
            let mut vals: Vec<f32> = (0..n)
                .map(|i| 3.0 - steep * i as f32 * (0.5 + uniform(seed, i as u64) as f32))
                .collect();
            vals.sort_by(|a, b| b.total_cmp(a));
            for temp in [0.3_f32, 1.0, 1.7] {
                for top_k in [1, 5, 20, MAX_TOP_K] {
                    for top_p in [0.3_f32, 0.8, 0.95, 1.0] {
                        for min_p in [0.0_f32, 0.02, 0.2] {
                            let params = SampleParams {
                                temp,
                                top_k,
                                top_p,
                                min_p,
                            };
                            let (want, margin) = oracle(&params, &vals);
                            if margin < 1e-6 {
                                continue;
                            }
                            let got = probs(&params, &vals);
                            assert_eq!(got.len(), want.len(), "{params:?} over {vals:?}");
                            for (g, w) in got.iter().zip(&want) {
                                assert!((g - w).abs() < 1e-12, "{params:?}: {got:?} vs {want:?}");
                            }
                            checked = checked.saturating_add(1);
                        }
                    }
                }
            }
        }
        assert!(checked > 5_000, "{checked}");
    }

    #[test]
    fn the_draw_follows_the_probabilities() {
        // 0.5, 0.3, 0.15, 0.05: each index owns its own stretch of [0, 1).
        let v = logits(&[0.5, 0.3, 0.15, 0.05]);
        for (u, want) in [
            (0.0, 0),
            (0.49, 0),
            (0.51, 1),
            (0.79, 1),
            (0.81, 2),
            (0.94, 2),
            (0.96, 3),
            (0.999_999, 3),
        ] {
            assert_eq!(pick(&OPEN, &v, u), want, "u {u}");
        }
        assert_eq!(pick(&OPEN, &[], 0.5), 0);
        assert_eq!(pick(&OPEN, &[3.0], 0.999), 0);
    }

    #[test]
    fn top_k_keeps_the_first_candidates_only() {
        let v = [0.0_f32; 6];
        let two = SampleParams { top_k: 2, ..OPEN };
        assert_eq!(pick(&two, &v, 0.49), 0);
        assert_eq!(pick(&two, &v, 0.51), 1);
        assert_eq!(pick(&two, &v, 0.999), 1);
        assert_eq!(pick(&SampleParams { top_k: 1, ..OPEN }, &v, 0.999), 0);
        assert_eq!(pick(&OPEN, &v, 0.999), 5);
    }

    #[test]
    fn top_p_keeps_the_shortest_run_that_reaches_it() {
        let v = logits(&[0.5, 0.3, 0.15, 0.05]);
        // 0.5 + 0.3 reaches 0.79 but not 0.81.
        assert_eq!(
            pick(
                &SampleParams {
                    top_p: 0.79,
                    ..OPEN
                },
                &v,
                0.999
            ),
            1
        );
        assert_eq!(
            pick(
                &SampleParams {
                    top_p: 0.81,
                    ..OPEN
                },
                &v,
                0.999
            ),
            2
        );
        assert_eq!(pick(&SampleParams { top_p: 0.4, ..OPEN }, &v, 0.999), 0);
        // What is kept is weighed afresh: 0.5 and 0.3 share the draw 5 to 3.
        let p = SampleParams {
            top_p: 0.79,
            ..OPEN
        };
        assert_eq!(pick(&p, &v, 0.62), 0);
        assert_eq!(pick(&p, &v, 0.63), 1);
    }

    #[test]
    fn min_p_drops_what_is_too_unlikely_beside_the_first() {
        // Beside 0.6: 0.3 is half as likely, 0.07 about a ninth, 0.03 a twentieth.
        let v = logits(&[0.6, 0.3, 0.07, 0.03]);
        assert_eq!(pick(&SampleParams { min_p: 0.2, ..OPEN }, &v, 0.999), 1);
        assert_eq!(pick(&SampleParams { min_p: 0.1, ..OPEN }, &v, 0.999), 2);
        assert_eq!(
            pick(
                &SampleParams {
                    min_p: 0.04,
                    ..OPEN
                },
                &v,
                0.999
            ),
            3
        );
        assert_eq!(pick(&SampleParams { min_p: 1.0, ..OPEN }, &v, 0.999), 0);
        // A candidate exactly at the floor stays: two alike pass a min_p of one.
        assert_eq!(
            pick(
                &SampleParams { min_p: 1.0, ..OPEN },
                &[2.0, 2.0, 1.0],
                0.999
            ),
            1
        );
    }

    #[test]
    fn temperature_sharpens_and_flattens_the_draw() {
        // 0.8 and 0.2 at temperature one; 16 to 1 at a half; 2 to 1 at two.
        let v = logits(&[0.8, 0.2]);
        assert_eq!(pick(&OPEN, &v, 0.79), 0);
        assert_eq!(pick(&OPEN, &v, 0.81), 1);
        let cold = SampleParams { temp: 0.5, ..OPEN };
        assert_eq!(pick(&cold, &v, 0.93), 0);
        assert_eq!(pick(&cold, &v, 0.95), 1);
        let warm = SampleParams { temp: 2.0, ..OPEN };
        assert_eq!(pick(&warm, &v, 0.65), 0);
        assert_eq!(pick(&warm, &v, 0.68), 1);
    }

    #[test]
    fn the_cuts_are_made_before_the_temperature() {
        // 0.8 and 0.2. Cut first, 0.8 falls short of top_p 0.9 and both stay, to
        // be drawn 256 to 1 at a quarter. Cooled first, the one alone would do.
        let v = logits(&[0.8, 0.2]);
        let p = SampleParams {
            temp: 0.25,
            top_p: 0.9,
            ..OPEN
        };
        assert_eq!(pick(&p, &v, 0.999), 1);
        assert_eq!(pick(&p, &v, 0.99), 0);
        // min_p likewise: 0.25 of the first's share stays at 0.2 however hot.
        let q = SampleParams {
            temp: 4.0,
            min_p: 0.3,
            ..OPEN
        };
        assert_eq!(pick(&q, &v, 0.999), 0);
        // And top_p is cut before min_p: of 0.5, 0.3, 0.2 a top_p of 0.6 keeps
        // two, both past a min_p of a half. With min_p first the third would go
        // and the first, then 0.625 of what is left, would reach top_p alone.
        let w = logits(&[0.5, 0.3, 0.2]);
        let r = SampleParams {
            top_p: 0.6,
            min_p: 0.5,
            ..OPEN
        };
        assert_eq!(pick(&r, &w, 0.999), 1);
    }

    #[test]
    fn the_models_own_settings_are_valid_and_bad_ones_are_not() {
        assert!(SampleParams::MODEL.valid());
        assert!(OPEN.valid());
        for bad in [
            SampleParams { temp: 0.0, ..OPEN },
            SampleParams {
                temp: f32::NAN,
                ..OPEN
            },
            SampleParams {
                temp: f32::INFINITY,
                ..OPEN
            },
            SampleParams { top_k: 0, ..OPEN },
            SampleParams {
                top_k: MAX_TOP_K + 1,
                ..OPEN
            },
            SampleParams { top_p: 0.0, ..OPEN },
            SampleParams {
                top_p: 1.01,
                ..OPEN
            },
            SampleParams {
                min_p: -0.01,
                ..OPEN
            },
            SampleParams {
                min_p: 1.01,
                ..OPEN
            },
        ] {
            assert!(!bad.valid(), "{bad:?}");
        }
    }

    #[test]
    fn a_seed_and_a_position_fix_an_even_number() {
        assert_eq!(uniform(7, 100), uniform(7, 100));
        assert_ne!(uniform(7, 100), uniform(7, 101));
        assert_ne!(uniform(7, 100), uniform(8, 100));
        // Seed zero at position zero must not be the fixed point zero.
        assert!(uniform(0, 0) > 0.0);
        // Even over [0, 1): ten bins of 100,000 draws, each within 4% of its share.
        for seed in [0_u64, 1, 0xdead_beef] {
            let mut bins = [0_u32; 10];
            for pos in 0..100_000_u64 {
                let u = uniform(seed, pos);
                assert!((0.0..1.0).contains(&u));
                bins[(u * 10.0) as usize] += 1;
            }
            assert!(
                bins.iter().all(|&b| (9_600..=10_400).contains(&b)),
                "seed {seed}: {bins:?}"
            );
        }
        // Neighbouring positions are not alike: the mean step is a third.
        let mean: f64 = (0..10_000_u64)
            .map(|p| (uniform(3, p) - uniform(3, p + 1)).abs())
            .sum::<f64>()
            / 10_000.0;
        assert!((0.32..0.35).contains(&mean), "{mean}");
    }

    #[test]
    fn many_draws_land_as_often_as_the_chain_says() {
        // The model's settings over 0.5, 0.3, 0.16, 0.03, 0.01: top_p 0.95 keeps
        // three (0.96), min_p 0.05 keeps all three, drawn 50 to 30 to 16.
        let v = logits(&[0.5, 0.3, 0.16, 0.03, 0.01]);
        let mut seen = [0_u32; 5];
        let n = 200_000_u64;
        for pos in 0..n {
            seen[pick(&SampleParams::MODEL, &v, uniform(42, pos))] += 1;
        }
        let share = |i: usize| f64::from(seen[i]) / n as f64;
        assert!((share(0) - 50.0 / 96.0).abs() < 0.005, "{seen:?}");
        assert!((share(1) - 30.0 / 96.0).abs() < 0.005, "{seen:?}");
        assert!((share(2) - 16.0 / 96.0).abs() < 0.005, "{seen:?}");
        assert_eq!(seen[3] + seen[4], 0);
    }

    #[test]
    fn speculative_verification_matches_target_distribution_exactly() {
        use super::{DRAFT_SEED_MASK, probs, verify_speculative_step};

        // Target P over tokens [10, 20, 30, 40]: shares 0.45, 0.30, 0.15, 0.10,
        // from the oracle (the chain's own arithmetic agrees).
        let p_ids = [10_u32, 20, 30, 40];
        let p_vals = logits(&[0.45, 0.30, 0.15, 0.10]);
        let (p_exact, _) = oracle(&OPEN, &p_vals);
        assert_eq!(p_exact.len(), probs(&OPEN, &p_vals).len());
        for (x, want) in p_exact.iter().zip([0.45, 0.30, 0.15, 0.10]) {
            assert!((x - want).abs() < 1e-6, "{p_exact:?}");
        }

        // Adversarial mismatched draft Q: swaps rank-1/rank-2 (20 > 10), includes
        // out-of-support decoy token 99, and COMPLETELY OMITS target token 40.
        let q_ids = [20_u32, 10, 99, 30];
        let q_probs = [0.50_f32, 0.20, 0.20, 0.10];

        let mut counts = [0_u32; 4];
        let mut accepted = 0_u64;
        let n = 250_000_u64;
        for pos in 0..n {
            // Draw d ~ Q using the exact draft RNG stream.
            let u_d = uniform(77 ^ DRAFT_SEED_MASK, pos);
            let mut run = 0.0_f64;
            let mut d_idx = q_probs.len() - 1;
            for (i, &qp) in q_probs.iter().enumerate() {
                run += f64::from(qp);
                if u_d < run {
                    d_idx = i;
                    break;
                }
            }
            let (tok, acc) = verify_speculative_step(
                &OPEN,
                (&p_vals, &p_ids),
                q_ids[d_idx],
                (&q_probs, &q_ids),
                77,
                pos,
            );
            accepted += u64::from(acc);
            let slot = p_ids
                .iter()
                .position(|&x| x == tok)
                .expect("decoy token 99 must NEVER be emitted");
            counts[slot] += 1;
        }
        // Expected acceptance = sum min(P, Q) = min(0.45,0.20) + min(0.30,0.50) + min(0.15,0.10) + 0 = 0.60
        let acc_rate = accepted as f64 / n as f64;
        assert!(
            (acc_rate - 0.60).abs() < 0.005,
            "expected accept rate 0.60, got {acc_rate:.4}"
        );
        for (i, &want) in p_exact.iter().enumerate() {
            let got = f64::from(counts[i]) / n as f64;
            assert!(
                (got - want).abs() < 0.004,
                "token {}: got {got:.4}, want {want:.4} (counts {counts:?})",
                p_ids[i]
            );
        }

        // Perfect drafter (Q == P) must accept 100.0% of all draws.
        let q_perf: Vec<f32> = p_exact.iter().map(|&x| x as f32).collect();
        for pos in 0..5_000_u64 {
            let u_d = uniform(99 ^ DRAFT_SEED_MASK, pos);
            let d_idx = pick(&OPEN, &p_vals, u_d);
            let (tok, acc) = verify_speculative_step(
                &OPEN,
                (&p_vals, &p_ids),
                p_ids[d_idx],
                (&q_perf, &p_ids),
                99,
                pos,
            );
            assert!(acc, "perfect drafter must accept at pos {pos}");
            assert_eq!(tok, p_ids[d_idx]);
        }
    }

    /// Draw an index of `q` (probabilities, not necessarily summing to one)
    /// at `u`, as a drafter draws its proposal.
    fn draw_q(q: &[f32], u: f64) -> usize {
        let total: f64 = q.iter().map(|&x| f64::from(x)).sum();
        let aim = u * total;
        let mut run = 0.0_f64;
        for (i, &x) in q.iter().enumerate() {
            run += f64::from(x);
            if aim < run {
                return i;
            }
        }
        q.len().saturating_sub(1)
    }

    /// Exact speculative sampling keeps the target distribution whatever the
    /// chain and whatever the draft: across temperatures, top-k, top-p and
    /// min-p cuts, with a draft equal to the target, a calibrated open-support
    /// one (cooler, uncut, over perturbed logits: the MTP head's proposal) and
    /// an adversarial one (wrong order, decoy ids, target ids missing), 200,000
    /// draws each land on the target's probabilities as the oracle computes
    /// them apart from the chain's code (chi-squared within six standard
    /// deviations of its degrees of freedom, total variation under 0.006),
    /// never outside its kept support, and accept as often as `sum min(P, Q)`
    /// says.
    #[test]
    #[allow(clippy::too_many_lines, reason = "one table of chains by drafts")]
    fn speculative_verification_preserves_the_target_across_chains_and_drafts() {
        use super::{DRAFT_SEED_MASK, probs, verify_speculative_step};

        // A device top-k list of twelve: largest logit first.
        let ids: Vec<u32> = (0..12).map(|i| 500 + 7 * i).collect();
        let vals: Vec<f32> = (0..12)
            .map(|i| 2.0 - 0.42 * i as f32 + 0.05 * ((i * 37) % 11) as f32 / 11.0)
            .collect();
        let configs = [
            (1.0, 12, 1.0, 0.0),
            (0.7, 8, 0.9, 0.0),
            (1.3, 12, 0.95, 0.05),
            (0.5, 5, 1.0, 0.1),
        ];
        let n = 200_000_u64;
        for (ci, &(temp, top_k, top_p, min_p)) in configs.iter().enumerate() {
            let params = SampleParams {
                temp,
                top_k,
                top_p,
                min_p,
            };
            // The target from the oracle, which no cut here leaves in doubt;
            // the chain keeps the same support.
            let (p, margin) = oracle(&params, &vals);
            assert!(margin > 1e-6, "config {ci} sits on a tie: {margin:e}");
            assert_eq!(p.len(), probs(&params, &vals).len(), "config {ci}");
            // The draft proposals: the target itself, a calibrated open one
            // over perturbed logits, and an adversarial one.
            let matched: (Vec<f32>, Vec<u32>) = (
                p.iter().map(|&x| x as f32).collect(),
                ids[..p.len()].to_vec(),
            );
            let open = SampleParams {
                temp: 0.8 * temp,
                top_k: 12,
                top_p: 1.0,
                min_p: 0.0,
            };
            let bent: Vec<f32> = vals
                .iter()
                .enumerate()
                .map(|(i, &v)| v + 0.3 * (uniform(5, i as u64) as f32 - 0.5))
                .collect();
            let mut order: Vec<usize> = (0..12).collect();
            order.sort_by(|&a, &b| bent[b].total_cmp(&bent[a]));
            let sorted: Vec<f32> = order.iter().map(|&i| bent[i]).collect();
            let calibrated: (Vec<f32>, Vec<u32>) = (
                probs(&open, &sorted).iter().map(|&x| x as f32).collect(),
                order.iter().map(|&i| ids[i]).collect(),
            );
            let adversarial: (Vec<f32>, Vec<u32>) = (
                vec![0.35, 0.05, 0.25, 0.1, 0.15, 0.1],
                vec![ids[1], ids[0], 9_999, ids[3], 8_888, ids[2]],
            );
            for (qi, (q, q_ids)) in [matched, calibrated, adversarial].iter().enumerate() {
                let seed = 1_000 + 10 * ci as u64 + qi as u64;
                let q_sum: f64 = q.iter().map(|&x| f64::from(x)).sum();
                let q_of = |tok: u32| -> f64 {
                    q_ids
                        .iter()
                        .zip(q)
                        .filter(|&(&id, _)| id == tok)
                        .map(|(_, &x)| f64::from(x))
                        .sum::<f64>()
                        / q_sum
                };
                let want_accept: f64 = ids.iter().zip(&p).map(|(&id, &pp)| pp.min(q_of(id))).sum();
                let mut landed = vec![0_u64; p.len()];
                let mut accepted = 0_u64;
                for pos in 0..n {
                    let d = q_ids[draw_q(q, uniform(seed ^ DRAFT_SEED_MASK, pos))];
                    let (tok, acc) =
                        verify_speculative_step(&params, (&vals, &ids), d, (q, q_ids), seed, pos);
                    accepted += u64::from(acc);
                    let at = ids
                        .iter()
                        .position(|&x| x == tok)
                        .filter(|&i| i < p.len())
                        .expect("a token outside the kept support");
                    landed[at] += 1;
                }
                let df = (p.iter().filter(|&&x| x > 0.0).count() - 1) as f64;
                let mut chi2 = 0.0_f64;
                let mut tv = 0.0_f64;
                for (i, &pp) in p.iter().enumerate() {
                    let got = landed[i] as f64;
                    if pp > 0.0 {
                        let want = pp * n as f64;
                        chi2 += (got - want) * (got - want) / want;
                    } else {
                        assert_eq!(landed[i], 0, "config {ci} draft {qi}: a cut token drawn");
                    }
                    tv += (got / n as f64 - pp).abs() / 2.0;
                }
                let bound = df + 6.0 * (2.0 * df).sqrt() + 10.0;
                let rate = accepted as f64 / n as f64;
                eprintln!(
                    "config {ci} draft {qi}: chi2 {chi2:.2} (df {df}, bound {bound:.1}), total variation {tv:.5}, accepted {rate:.4} (sum min(P, Q) {want_accept:.4})"
                );
                assert!(
                    chi2 < bound,
                    "config {ci} draft {qi}: chi2 {chi2:.2} over {bound:.2} (df {df}): {landed:?} vs {p:?}"
                );
                assert!(
                    tv < 0.006,
                    "config {ci} draft {qi}: total variation {tv:.4}"
                );
                assert!(
                    (rate - want_accept).abs() < 0.005,
                    "config {ci} draft {qi}: accepted {rate:.4}, sum min(P, Q) {want_accept:.4}"
                );
                if qi == 0 {
                    assert!(
                        rate > 0.9999,
                        "config {ci}: a matched draft accepted {rate:.5}"
                    );
                }
            }
        }
    }

    #[test]
    fn non_finite_rows_and_large_logit_min_p_stay_accurate() {
        let p_inf = super::probs(
            &SampleParams::MODEL,
            &[f32::INFINITY, f32::INFINITY, 5.0, -1.0],
        );
        assert_eq!(p_inf, vec![0.5, 0.5]);

        let p_inf_open = super::probs(
            &SampleParams {
                temp: 1.0,
                top_k: 4,
                top_p: 1.0,
                min_p: 0.0,
            },
            &[f32::INFINITY, f32::INFINITY, 5.0, -1.0],
        );
        assert_eq!(p_inf_open, vec![0.5, 0.5, 0.0, 0.0]);

        // top_p < 1.0 truncates tied +INF rows before renormalizing.
        let p_inf_cut = super::probs(
            &SampleParams {
                temp: 1.0,
                top_k: 4,
                top_p: 0.4,
                min_p: 0.0,
            },
            &[f32::INFINITY, f32::INFINITY, 1.0, 0.0],
        );
        assert_eq!(p_inf_cut, vec![1.0]);

        let p_neg = super::probs(&SampleParams::MODEL, &[f32::NEG_INFINITY; 4]);
        assert_eq!(p_neg, vec![0.25, 0.25, 0.25, 0.25]);

        // Huge logits whose relative gap is -2.0 (e^-2 ~ 0.135 < 0.2) must drop
        // the second token under min_p = 0.2 rather than rounding in f32.
        let p_huge = super::probs(
            &SampleParams {
                temp: 1.0,
                top_k: 4,
                top_p: 1.0,
                min_p: 0.2,
            },
            &[16_777_218.0_f32, 16_777_216.0_f32],
        );
        assert_eq!(p_huge, vec![1.0]);
    }
}
