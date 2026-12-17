//! The host sampler without a GPU: the greedy pick, the chain against the
//! device chain's own code over the same candidates (bounded `top_k` exactly,
//! the whole vocabulary exactly against a full sort, the unmasked and the
//! masked path alike where a cut or a draw falls within rounding of a bound),
//! the draw frequencies, the mask against masked logits (and how few tokens
//! it asks about), a real schema guide, the penalties (finite, in order) and
//! their history, the merge over a server's settings and the range checks
//! (made before a request's numbers are narrowed to `f32`).
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::panic,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "unit tests over small fixed tables"
)]

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

use super::{
    Chain, History, PenalizedLogits, REPEAT_WINDOW, Sampler, SamplingOptions, TOP_K_MAX,
    apply_penalties, chain, narrow_field, sample_from_logits, sample_guided, sample_guided_scores,
};
use crate::gdn::bonsai_sample::{MAX_TOP_K, SampleParams, pick, probs, uniform};
use crate::inkling2::schema::{AnswerGuide, CompiledSchema, Constraint};
use slipstone_text::go_json;

/// A candidate's value as the sampler ranks it.
fn val(l: f32) -> f32 {
    if l == f32::INFINITY { f32::MAX } else { l }
}

/// Every drawable id, largest value first, ties to the lower id.
fn ranked(logits: &[f32]) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..logits.len() as u32)
        .filter(|&i| {
            let l = logits[i as usize];
            !l.is_nan() && l > f32::NEG_INFINITY
        })
        .collect();
    ids.sort_by(|&a, &b| {
        val(logits[b as usize])
            .total_cmp(&val(logits[a as usize]))
            .then(a.cmp(&b))
    });
    ids
}

/// The device chain ([`pick`]) over the fully sorted candidates `ids`
/// ([`ranked`]): the reference every host draw must equal.
fn reference(logits: &[f32], ids: &[u32], c: (f32, usize, f32, f32), seed: u64, pos: u64) -> u32 {
    let (temp, top_k, top_p, min_p) = c;
    let k = if top_k == 0 {
        ids.len()
    } else {
        top_k.min(ids.len())
    };
    let vals: Vec<f32> = ids[..k].iter().map(|&i| val(logits[i as usize])).collect();
    let p = SampleParams {
        temp,
        top_k: k,
        top_p,
        min_p,
    };
    ids[pick(&p, &vals, uniform(seed, pos))]
}

/// Logits of `n` tokens: a few strong ones over a wide flat tail (`sharp`
/// raises the peaks).
fn logits(seed: u64, n: usize, sharp: f32) -> Vec<f32> {
    (0..n as u64)
        .map(|i| {
            let x = uniform(seed, i) as f32;
            let jitter = uniform(seed ^ 0x55, i) as f32 - 0.5;
            sharp * x.powi(12) + jitter
        })
        .collect()
}

const CONFIGS: [(f32, f32, f32); 7] = [
    (1.0, 1.0, 0.0),
    (0.7, 0.95, 0.05),
    (1.3, 0.9, 0.0),
    (0.5, 1.0, 0.1),
    (1.0, 0.5, 0.0),
    (2.0, 0.99, 0.01),
    (0.2, 0.8, 0.3),
];

#[test]
fn temperature_zero_takes_the_largest_logit() {
    let ninf = f32::NEG_INFINITY;
    let l = [1.0, 3.0, 3.0, ninf, f32::NAN, 2.0];
    for seed in 0..5 {
        assert_eq!(sample_from_logits(&l, 0.0, 0, 1.0, 0.0, seed, 9), 1);
        assert_eq!(sample_from_logits(&l, 0.0, 3, 0.2, 0.9, seed, 9), 1);
    }
    assert_eq!(
        sample_from_logits(&[0.0, f32::INFINITY, 5.0], 0.0, 0, 1.0, 0.0, 0, 0),
        1
    );
    assert_eq!(sample_from_logits(&[ninf, ninf], 0.0, 0, 1.0, 0.0, 0, 0), 0);
    assert_eq!(sample_from_logits(&[], 1.0, 0, 1.0, 0.0, 0, 0), 0);
    // `-0.0` ranks under `+0.0`, as the engines' argmax ranks them.
    assert_eq!(sample_from_logits(&[-0.0, 0.0], 0.0, 0, 1.0, 0.0, 0, 0), 1);
    assert_eq!(Sampler::GREEDY.pick(&l, 3), 1);
    // A draw never lands on a masked or NaN logit.
    for pos in 0..2_000 {
        let t = sample_from_logits(&l, 2.0, 0, 1.0, 0.0, 7, pos);
        assert!(matches!(t, 0 | 1 | 2 | 5), "{t}");
    }
}

#[test]
fn a_bounded_top_k_draws_what_the_device_chain_draws() {
    for seed in [1_u64, 2, 3] {
        let l = logits(seed, 5_000, 9.0);
        let ids = ranked(&l);
        for top_k in [1, 2, 7, 20, 40, MAX_TOP_K] {
            for (temp, top_p, min_p) in CONFIGS {
                for pos in 0..120 {
                    let want = reference(&l, &ids, (temp, top_k, top_p, min_p), seed, pos);
                    let got = sample_from_logits(&l, temp, top_k, top_p, min_p, seed, pos);
                    assert_eq!(
                        got, want,
                        "seed {seed} top_k {top_k} {temp} {top_p} {min_p} pos {pos}"
                    );
                }
            }
        }
    }
    // Past the device's list too: a host top-k of any size is the same chain.
    let l = logits(9, 3_000, 6.0);
    let ids = ranked(&l);
    for top_k in [65, 500, 2_999] {
        for pos in 0..60 {
            let want = reference(&l, &ids, (0.8, top_k, 0.97, 0.0), 4, pos);
            assert_eq!(sample_from_logits(&l, 0.8, top_k, 0.97, 0.0, 4, pos), want);
        }
    }
}

#[test]
fn the_whole_vocabulary_draws_what_a_full_sort_draws() {
    for (seed, sharp) in [(11_u64, 4.0_f32), (12, 12.0), (13, 30.0)] {
        let l = logits(seed, 4_000, sharp);
        let ids = ranked(&l);
        for (temp, top_p, min_p) in CONFIGS {
            for top_k in [0, 4_000, TOP_K_MAX] {
                for pos in 0..80 {
                    let want = reference(&l, &ids, (temp, 0, top_p, min_p), seed, pos);
                    let got = sample_from_logits(&l, temp, top_k, top_p, min_p, seed, pos);
                    assert_eq!(got, want, "sharp {sharp} {temp} {top_p} {min_p} pos {pos}");
                }
            }
        }
    }
}

#[test]
fn draws_land_as_often_as_the_chain_says() {
    // 0.4, 0.25, 0.15, 0.1, 0.06, 0.04 over the whole vocabulary.
    let shares = [0.4_f64, 0.25, 0.15, 0.1, 0.06, 0.04];
    let l: Vec<f32> = shares.iter().map(|s| s.ln() as f32).collect();
    let n = 200_000_u64;
    for (temp, top_p, min_p) in [
        (1.0, 1.0, 0.0),
        (0.6, 0.9, 0.0),
        (1.5, 1.0, 0.2),
        (1.0, 0.8, 0.3),
    ] {
        let p = probs(
            &SampleParams {
                temp,
                top_k: shares.len(),
                top_p,
                min_p,
            },
            &l,
        );
        let mut seen = [0_u64; 6];
        for pos in 0..n {
            seen[sample_from_logits(&l, temp, 0, top_p, min_p, 99, pos) as usize] += 1;
        }
        for (i, &c) in seen.iter().enumerate() {
            let want = p.get(i).copied().unwrap_or(0.0);
            let got = c as f64 / n as f64;
            assert!(
                (got - want).abs() < 0.004,
                "{temp} {top_p} {min_p}: {seen:?} vs {p:?}"
            );
        }
    }
}

#[test]
fn a_seed_and_a_position_fix_the_draw() {
    let l = logits(21, 2_000, 5.0);
    let s = |seed| Sampler {
        temperature: 1.0,
        seed,
        ..Sampler::GREEDY
    };
    let run = |seed| {
        (0..200)
            .map(|pos| s(seed).pick(&l, pos))
            .collect::<Vec<_>>()
    };
    assert_eq!(run(5), run(5));
    assert_ne!(run(5), run(6));
    assert_eq!(s(5).pick(&l, 77), s(5).pick(&l, 77));
}

/// Two even leaders over `n` tokens of `tail` each: summed in rank order the
/// tail may vanish into the leaders' sum, where summed apart it adds up.
fn leaders_over(tail: f32, n: usize) -> Vec<f32> {
    let mut l = vec![0.0_f32, 0.0];
    l.extend(std::iter::repeat_n(tail, n));
    l
}

#[test]
fn the_top_p_cut_is_the_sorted_chains_whatever_order_the_rest_is_summed_in() {
    // 126 tokens each worth e^-36.5 (about 1.4e-16) of a leader. In rank
    // order each adds nothing to 2.0 (under half its last place), so the sum
    // is 2.0 and top_p 0.5 is reached by the first leader alone: one token.
    // Summed apart, each rounds up against 1.0 and the sum passes 2.0, so a
    // cut taken from that sum keeps both leaders.
    let l = leaders_over(-36.5, 126);
    let w = (-36.5_f64).exp();
    let sorted: f64 = [1.0, 1.0]
        .into_iter()
        .chain(std::iter::repeat_n(w, 126))
        .sum();
    let apart: f64 = 1.0
        + [1.0]
            .into_iter()
            .chain(std::iter::repeat_n(w, 126))
            .sum::<f64>();
    assert_eq!(0.5 * sorted, 1.0);
    assert!(0.5 * apart > 1.0, "the premise: {apart}");
    let ids = ranked(&l);
    let vals: Vec<f32> = ids.iter().map(|&i| l[i as usize]).collect();
    let cut = SampleParams {
        temp: 1.0,
        top_k: vals.len(),
        top_p: 0.5,
        min_p: 0.0,
    };
    assert_eq!(probs(&cut, &vals).len(), 1, "the sorted chain keeps one");
    let c = Chain {
        temp: 1.0,
        top_k: 0,
        top_p: 0.5,
        min_p: 0.0,
    };
    for seed in 0..8 {
        for pos in 0..500 {
            let u = uniform(seed, pos);
            let want = reference(&l, &ids, (1.0, 0, 0.5, 0.0), seed, pos);
            assert_eq!(want, 0);
            // The unmasked draw, the guided one with every token allowed, and
            // the whole path: the same token every time.
            assert_eq!(chain(&l, c, u, true, &mut |_| true), Some(want));
            assert_eq!(chain(&l, c, u, false, &mut |_| true), Some(want));
            assert_eq!(sample_from_logits(&l, 1.0, 0, 0.5, 0.0, seed, pos), want);
        }
    }
}

#[test]
fn cuts_and_draws_at_a_rounding_boundary_are_the_sorted_chains() {
    // Tails that vanish, or nearly, into the leaders' sum; cuts at and around
    // the leaders' share; draws at and next to the points where one token's
    // stretch ends. The unmasked path, the masked one with every token
    // allowed and the fully sorted chain land on the same token each time.
    let next = |x: f64, k: i64| f64::from_bits(x.to_bits().wrapping_add_signed(k));
    for (tail, n) in [
        (-36.5_f32, 126_usize),
        (-36.0, 62),
        (-37.0, 254),
        (-35.5, 1_000),
        (-40.0, 5_000),
        (-20.0, 300),
    ] {
        let l = leaders_over(tail, n);
        let ids = ranked(&l);
        let vals: Vec<f32> = ids.iter().map(|&i| l[i as usize]).collect();
        for (temp, top_p, min_p) in [
            (1.0, 0.5, 0.0),
            (1.0, 0.25, 0.0),
            (0.7, 0.5, 0.0),
            (1.0, 1.0, 0.0),
            (1.6, 1.0, 0.0),
            (1.0, 0.5, 1e-20),
            (1.0, 1.0, 1e-20),
        ] {
            let c = Chain {
                temp,
                top_k: 0,
                top_p,
                min_p,
            };
            let full = SampleParams {
                temp,
                top_k: vals.len(),
                top_p,
                min_p,
            };
            let mut points: Vec<f64> = vec![0.0, 0.25, 0.75, 0.999_999_999_999];
            for k in -3..=3 {
                points.push(next(0.5, k));
                points.push(next(1.0 - 1e-15, k));
            }
            for u in points {
                let want = ids[pick(&full, &vals, u)];
                assert_eq!(
                    chain(&l, c, u, true, &mut |_| true),
                    Some(want),
                    "tail {tail} x {n}, {temp} {top_p} {min_p}, unmasked at {u:e}"
                );
                assert_eq!(
                    chain(&l, c, u, false, &mut |_| true),
                    Some(want),
                    "tail {tail} x {n}, {temp} {top_p} {min_p}, masked at {u:e}"
                );
            }
        }
    }
}

/// Mask `logits` where `legal` refuses.
fn masked(logits: &[f32], legal: impl Fn(u32) -> bool) -> Vec<f32> {
    logits
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            if legal(i as u32) {
                l
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect()
}

#[test]
fn a_mask_draws_what_the_masked_logits_draw() {
    for (seed, sharp) in [(31_u64, 3.0_f32), (32, 10.0), (33, 25.0)] {
        let l = logits(seed, 3_000, sharp);
        let top = ranked(&l);
        // Refuse the three best and every third id: the chain must look past them.
        let legal = |t: u32| !t.is_multiple_of(3) && !top[..3].contains(&t);
        let m = masked(&l, legal);
        for (temp, top_p, min_p) in CONFIGS {
            for top_k in [0, 1, 5, 64, 900] {
                let c = Chain {
                    temp,
                    top_k,
                    top_p,
                    min_p,
                };
                for pos in 0..60 {
                    let u = uniform(seed, pos);
                    let got = chain(&l, c, u, false, &mut |t| legal(t));
                    let want = sample_from_logits(&m, temp, top_k, top_p, min_p, seed, pos);
                    assert_eq!(
                        got,
                        Some(want),
                        "sharp {sharp} top_k {top_k} {temp} {top_p} {min_p}"
                    );
                }
            }
        }
    }
    // Nothing allowed: no token.
    let l = logits(40, 100, 3.0);
    let c = Chain {
        temp: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
    };
    assert_eq!(chain(&l, c, 0.5, false, &mut |_| false), None);
}

#[test]
fn a_mask_asks_about_few_tokens_where_the_model_is_sure() {
    // One token far ahead of 50,000: each cut settles within the first batch.
    let mut l = logits(50, 50_000, 2.0);
    l[777] = 30.0;
    l[778] = 28.0;
    for (top_k, top_p, min_p) in [
        (0, 0.9, 0.0),
        (0, 1.0, 0.05),
        (40, 0.95, 0.0),
        (0, 1.0, 0.0),
    ] {
        let asked = Cell::new(0_usize);
        let c = Chain {
            temp: 1.0,
            top_k,
            top_p,
            min_p,
        };
        let got = chain(&l, c, 0.3, false, &mut |_| {
            asked.set(asked.get() + 1);
            true
        });
        assert!(matches!(got, Some(777 | 778)), "{got:?}");
        assert!(
            asked.get() <= 200,
            "{top_k} {top_p} {min_p}: asked {}",
            asked.get()
        );
    }
}

/// A byte a token, and the end token (no bytes) last.
fn byte_pieces() -> Vec<Vec<u8>> {
    let mut p: Vec<Vec<u8>> = (0..=255_u8).map(|b| vec![b]).collect();
    p.push(Vec::new());
    p
}

const EOS: u32 = 256;

#[test]
fn a_guided_draw_takes_only_what_the_schema_allows() {
    let schema = Arc::new(
        CompiledSchema::compile(&go_json::parse(r#"{"enum":["yes","no","maybe"]}"#).unwrap())
            .unwrap(),
    );
    let pieces = byte_pieces();
    // The model favours bytes the schema never takes.
    let mut l = vec![-20.0_f32; 257];
    for b in b"xyz{" {
        l[usize::from(*b)] = 8.0;
    }
    for b in b"ynm\"aeosb" {
        l[usize::from(*b)] = 2.0;
    }
    l[EOS as usize] = 1.0;
    let sampler = Sampler {
        temperature: 1.0,
        top_k: 0,
        top_p: 0.95,
        seed: 3,
        ..Sampler::GREEDY
    };
    let mut answers = std::collections::BTreeSet::new();
    for seed in 0..64 {
        let s = Sampler { seed, ..sampler };
        let mut g = AnswerGuide::new(&schema, &[], false, "").unwrap();
        let mut text = Vec::new();
        for pos in 0..20 {
            let t = sample_guided(&mut g, &l, &pieces, |t| t == EOS, &s, pos).unwrap();
            if t == EOS {
                break;
            }
            text.push(t as u8);
        }
        assert!(g.is_complete(), "{}", String::from_utf8_lossy(&text));
        let text = String::from_utf8(text).unwrap();
        assert!(
            ["\"yes\"", "\"no\"", "\"maybe\""].contains(&text.as_str()),
            "{text}"
        );
        answers.insert(text);
    }
    assert!(
        answers.len() >= 2,
        "a draw, not one fixed answer: {answers:?}"
    );
    // At temperature zero the guided draw is the guide's own pick.
    let mut a = AnswerGuide::new(&schema, &[], false, "").unwrap();
    let mut b = a.clone();
    let greedy = Sampler::GREEDY;
    for pos in 0..8 {
        let x = sample_guided(&mut a, &l, &pieces, |t| t == EOS, &greedy, pos);
        let y = b.pick(&l, &pieces, |t| t == EOS);
        assert_eq!(x, y);
        if x == Some(EOS) {
            break;
        }
    }
}

#[test]
fn penalties_follow_llama_cpp_and_openai() {
    let ninf = f32::NEG_INFINITY;
    // Repeat: a positive logit divided, any other multiplied, once a token.
    let mut l = vec![2.0, -1.0, 0.5, 3.0, ninf, 0.0];
    apply_penalties(
        &mut l,
        2.0,
        0.0,
        0.0,
        &[0, 1, 1, 1, 4, 5, 999],
        &HashMap::new(),
    );
    assert_eq!(l, [1.0, -2.0, 0.5, 3.0, ninf, 0.0]);
    // Frequency by count, presence once, over generated tokens only.
    let counts = HashMap::from([(0_u32, 3_u32), (2, 1), (9, 5), (1, 0)]);
    let mut l = vec![1.0, 1.0, 1.0];
    apply_penalties(&mut l, 1.0, 0.5, 0.25, &[], &counts);
    assert_eq!(l, [1.0 - 1.5 - 0.25, 1.0, 1.0 - 0.5 - 0.25]);
    // Negative values reward repeats.
    let mut l = vec![1.0];
    apply_penalties(&mut l, 1.0, -1.0, -0.5, &[], &HashMap::from([(0, 2)]));
    assert_eq!(l, [3.5]);
    // Repeat first, then the subtraction.
    let mut l = vec![4.0];
    apply_penalties(&mut l, 2.0, 1.0, 0.0, &[0], &HashMap::from([(0, 1)]));
    assert_eq!(l, [1.0]);
    // Off values leave the logits bit for bit.
    let mut l = vec![1.5, -2.5];
    apply_penalties(&mut l, 1.0, 0.0, 0.0, &[0, 1], &HashMap::from([(0, 4)]));
    assert_eq!(l, [1.5, -2.5]);
    // Worked in f64, the repeat penalty rounds to what f32 arithmetic gives.
    let base = [2.0_f32, -1.0, 0.5, 3.0, 7.3, -0.001];
    for rp in [1.1_f32, 0.01, 0.37, 9.99, 10.0] {
        let mut l = base.to_vec();
        apply_penalties(&mut l, rp, 0.0, 0.0, &[0, 1, 2, 3, 4, 5], &HashMap::new());
        let f32_way: Vec<f32> = base
            .iter()
            .map(|&x| if x > 0.0 { x / rp } else { x * rp })
            .collect();
        assert_eq!(l, f32_way, "{rp}");
    }
}

#[test]
fn penalized_logits_stay_finite_and_in_order() {
    let all = |n: usize| (0..n as u32).collect::<Vec<_>>();
    // The smallest repeat penalty a request may name, the largest, and some
    // between, over logits from f32's most negative to its largest: none
    // becomes infinite, and none passes another.
    let wide = [
        -f32::MAX,
        -3.0e38,
        -1.0e30,
        -7.5,
        -1e-30,
        -0.0,
        0.0,
        1e-30,
        0.5,
        7.25,
        1e30,
        3.0e36,
        3.4e36,
        3.0e38,
        f32::MAX,
    ];
    for rp in [
        narrow_field("repeat_penalty", 0.01).unwrap(),
        narrow_field("repeat_penalty", 10.0).unwrap(),
        0.05,
        0.9,
        1.1,
        3.0,
    ] {
        let mut l = wide.to_vec();
        let n = l.len();
        apply_penalties(&mut l, rp, 0.0, 0.0, &all(n), &HashMap::new());
        assert!(l.iter().all(|x| x.is_finite()), "{rp}: {l:?}");
        for w in l.windows(2) {
            assert!(w[0] <= w[1], "{rp}: {l:?}");
        }
    }
    // Logits of a model's size stay strictly in order, a hundredfold apart
    // at the smallest penalty.
    let model: Vec<f32> = (0..2_000).map(|i| -40.0 + 0.04 * i as f32).collect();
    let mut l = model.clone();
    let rp = narrow_field("repeat_penalty", 0.01).unwrap();
    let n = l.len();
    apply_penalties(&mut l, rp, 0.0, 0.0, &all(n), &HashMap::new());
    for w in l.windows(2) {
        assert!(w[0] < w[1], "{w:?}");
    }
    assert_eq!(l[1_999], model[1_999] / rp);
    // Past the largest finite f32 value, apply_penalties clamps to ±f32::MAX
    // while leaving ±inf and NaN untouched; PenalizedLogits keeps full f64
    // precision for ranking and guided decoding.
    let edge = [
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let mut l = edge.to_vec();
    apply_penalties(&mut l, 0.5, 0.0, 0.0, &all(5), &HashMap::new());
    assert_eq!(
        &l[..4],
        [f32::MAX, -f32::MAX / 2.0, f32::INFINITY, f32::NEG_INFINITY]
    );
    assert!(l[4].is_nan());
    let mut l = edge.to_vec();
    apply_penalties(&mut l, 2.0, 0.0, 0.0, &all(5), &HashMap::new());
    assert_eq!(
        &l[..4],
        [f32::MAX / 2.0, -f32::MAX, f32::INFINITY, f32::NEG_INFINITY]
    );
    // Ranking preservation at f32::MAX under minimum repeat_penalty via f64
    // PenalizedLogits: f32::MAX / 2 vs f32::MAX both exceed f32::MAX after
    // / 0.01, yet token 1 still wins greedy and sampled decoding.
    let raw = [f32::MAX / 2.0, f32::MAX];
    let scores = PenalizedLogits::new(&raw, 0.01, 0.0, 0.0, &[0, 1], &HashMap::new());
    assert_eq!(Sampler::GREEDY.pick_scores(&scores, 0), 1);
    let s_stoch = Sampler {
        temperature: 1.0,
        repeat_penalty: 0.01,
        ..Sampler::GREEDY
    };
    assert_eq!(s_stoch.pick_scores(&scores, 0), 1);
    // Frequency + presence penalty arithmetic runs in f64:
    // 2.0 - (2.0 * 1 + 1e-8) = -1e-8 < -5e-9, so token 1 beats token 0.
    let raw_fp = [2.0_f32, -5e-9_f32];
    let mut l = raw_fp.to_vec();
    apply_penalties(&mut l, 1.0, 2.0, 1e-8, &[], &HashMap::from([(0, 1)]));
    assert!(l[1] > l[0], "{l:?}");
    assert_eq!(sample_from_logits(&l, 0.0, 0, 1.0, 0.0, 1, 0), 1);
    let scores_fp = PenalizedLogits::new(&raw_fp, 1.0, 2.0, 1e-8, &[], &HashMap::from([(0, 1)]));
    assert_eq!(Sampler::GREEDY.pick_scores(&scores_fp, 0), 1);
    // Guided decoding with a disallowed overflowing token must NEVER create an
    // artificial tie between allowed tokens: [1.0, 2.0, f32::MAX] with rp=0.01
    // on token 2 only; guide allows tokens 0 ("\"a\"") and 1 ("\"b\"") and
    // forbids token 2 ("X"). Token 1 must beat token 0 greedily AND in f64
    // softmax sampling.
    let schema = Arc::new(
        CompiledSchema::compile(&go_json::parse(r#"{"type":"string","enum":["a","b"]}"#).unwrap())
            .unwrap(),
    );
    let pieces = vec![
        b"\"a\"".to_vec(),
        b"\"b\"".to_vec(),
        b"X".to_vec(),
        Vec::new(),
    ];
    let raw_guided = [1.0_f32, 2.0, f32::MAX, -10.0];
    let scores_g = PenalizedLogits::new(&raw_guided, 0.01, 0.0, 0.0, &[2], &HashMap::new());
    let mut g = AnswerGuide::new(&schema, &[], true, "").unwrap();
    let greedy_pen = Sampler {
        repeat_penalty: 0.01,
        ..Sampler::GREEDY
    };
    assert_eq!(
        sample_guided_scores(&mut g, &scores_g, &pieces, |t| t == 3, &greedy_pen, 0),
        Some(1)
    );
    let mut counts = [0_usize; 2];
    for pos in 0..400_u64 {
        let mut g2 = AnswerGuide::new(&schema, &[], true, "").unwrap();
        let chosen =
            sample_guided_scores(&mut g2, &scores_g, &pieces, |t| t == 3, &s_stoch, pos).unwrap();
        assert!(chosen == 0 || chosen == 1, "unexpected {chosen}");
        counts[chosen as usize] += 1;
    }
    assert!(
        counts[1] > counts[0] && counts[0] > 40,
        "expected ~73%/27% softmax split between 2.0 and 1.0, got {counts:?}"
    );
    // Greedy guided decoding must pass over +inf while a legal finite score
    // exists (matching AnswerGuide::pick).
    let raw_inf = [2.0_f32, f32::INFINITY, -10.0, -10.0];
    let scores_inf = PenalizedLogits::new(&raw_inf, 2.0, 0.0, 0.0, &[0], &HashMap::new());
    let mut g_inf = AnswerGuide::new(&schema, &[], true, "").unwrap();
    let greedy_rp2 = Sampler {
        repeat_penalty: 2.0,
        ..Sampler::GREEDY
    };
    assert_eq!(
        sample_guided_scores(&mut g_inf, &scores_inf, &pieces, |t| t == 3, &greedy_rp2, 0),
        Some(0)
    );
    // Relative min_p cutoff on large f64 penalized scores (2^54 vs 2^54 - 2):
    // comparing (v - top) >= ln(0.2) excludes token 1 across both bounded top_k
    // and full-vocab paths instead of absorbing ln(0.2) into 2^54.
    let big = 2.0_f32.powi(53); // / 0.5 => 2^54 in f64
    let raw_minp = [big, big, -100.0];
    let scores_minp =
        PenalizedLogits::new(&raw_minp, 0.5, 2.0, 0.0, &[0, 1], &HashMap::from([(1, 1)]));
    for top_k in [0_usize, 2] {
        let s_minp = Sampler {
            temperature: 2.0,
            top_k,
            top_p: 1.0,
            min_p: 0.2,
            repeat_penalty: 0.5,
            frequency_penalty: 2.0,
            seed: 0,
            ..Sampler::GREEDY
        };
        for pos in 0..32_u64 {
            assert_eq!(
                s_minp.pick_scores(&scores_minp, pos),
                0,
                "top_k={top_k} pos={pos} admitted candidate below min_p cutoff"
            );
        }
    }
    // A penalty far under the range (the wire refuses it) still keeps finite
    // logits finite in apply_penalties and preserves exact ordering in f64.
    let raw_tiny = [1.0_f32, 2.0, -1.0];
    let mut l = raw_tiny.to_vec();
    apply_penalties(&mut l, 1e-40, 0.0, 0.0, &all(3), &HashMap::new());
    assert!(l.iter().all(|x| x.is_finite()), "{l:?}");
    let scores_tiny = PenalizedLogits::new(&raw_tiny, 1e-40, 0.0, 0.0, &all(3), &HashMap::new());
    assert_eq!(Sampler::GREEDY.pick_scores(&scores_tiny, 0), 1);
    // The frequency penalty, at f32's edge, stays finite and keeps -inf masked.
    let mut l = vec![-f32::MAX, f32::NEG_INFINITY];
    apply_penalties(
        &mut l,
        1.0,
        2.0,
        2.0,
        &[],
        &HashMap::from([(0, 1_000_000), (1, 3)]),
    );
    assert_eq!(l, [-f32::MAX, f32::NEG_INFINITY]);
}

#[test]
fn a_requests_numbers_are_checked_before_they_are_narrowed() {
    // Narrowed first, 2.00000001 would be 2, in range.
    assert_eq!(2.000_000_01_f64 as f32, 2.0);
    assert!(narrow_field("temperature", 2.000_000_01).is_err());
    assert_eq!(narrow_field("temperature", 2.0), Ok(2.0));
    assert_eq!(narrow_field("temperature", 1.999_999_999_99), Ok(2.0));
    assert_eq!(narrow_field("temperature", 0.0), Ok(0.0));
    assert!(narrow_field("temperature", -1e-300).is_err());
    assert!(narrow_field("temperature", f64::NAN).is_err());
    assert!(narrow_field("temperature", f64::INFINITY).is_err());
    assert!(narrow_field("top_p", 1.000_000_01).is_err());
    assert_eq!(narrow_field("top_p", 1.0), Ok(1.0));
    assert!(narrow_field("top_p", 1e-30).is_ok());
    // Over 0 as sent, but it narrows to 0: not over 0.
    assert!(narrow_field("top_p", 1e-50).is_err());
    assert!(narrow_field("min_p", 1.000_000_000_1).is_err());
    assert_eq!(narrow_field("min_p", 1e-300), Ok(0.0));
    assert!(narrow_field("repeat_penalty", 1e-40).is_err());
    assert!(narrow_field("repeat_penalty", 0.0099).is_err());
    assert!(narrow_field("repeat_penalty", 0.0).is_err());
    assert_eq!(narrow_field("repeat_penalty", 0.01), Ok(0.01));
    assert_eq!(narrow_field("repeat_penalty", 10.0), Ok(10.0));
    assert!(narrow_field("repeat_penalty", 10.000_000_1).is_err());
    assert!(narrow_field("frequency_penalty", 2.000_000_01).is_err());
    assert!(narrow_field("presence_penalty", -2.000_000_01).is_err());
    assert_eq!(narrow_field("presence_penalty", -2.0), Ok(-2.0));
    let e = narrow_field("repeat_penalty", 1e-40).unwrap_err();
    assert!(
        e.starts_with("repeat_penalty: a number from 0.01 to 10"),
        "{e}"
    );
    assert!(narrow_field("top_k", 1.0).is_err(), "not a float field");
    // Whatever is taken passes the f32 check too.
    for (key, v) in [
        ("temperature", 1.999_999_999_99),
        ("top_p", 1e-30),
        ("min_p", 1e-300),
        ("repeat_penalty", 0.01),
        ("frequency_penalty", -2.0),
    ] {
        let x = narrow_field(key, v).unwrap();
        let mut o = SamplingOptions::default();
        match key {
            "temperature" => o.temperature = Some(x),
            "top_p" => o.top_p = Some(x),
            "min_p" => o.min_p = Some(x),
            "repeat_penalty" => o.repeat_penalty = Some(x),
            _ => o.frequency_penalty = Some(x),
        }
        assert!(o.check().is_ok(), "{key} {v}: {o:?}");
    }
}

#[test]
fn the_history_keeps_the_window_and_the_counts() {
    let prompt: Vec<u32> = (0..100).collect();
    let h = History::new(&prompt, &[]);
    assert_eq!(h.recent(), &prompt[100 - REPEAT_WINDOW..]);
    assert!(
        h.counts().is_empty(),
        "prompt tokens are not generated ones"
    );
    let mut h = History::new(&prompt, &[7, 7, 8]);
    assert_eq!(h.recent().len(), REPEAT_WINDOW);
    assert_eq!(&h.recent()[REPEAT_WINDOW - 3..], [7, 7, 8]);
    assert_eq!(h.recent()[0], 100 - REPEAT_WINDOW as u32 + 3);
    assert_eq!(h.counts().get(&7), Some(&2));
    h.push(9);
    assert_eq!(h.recent().last(), Some(&9));
    assert_eq!(h.recent().len(), REPEAT_WINDOW);
    let short = History::new(&[1, 2], &[3]);
    assert_eq!(short.recent(), [1, 2, 3]);
    // Greedy over penalized logits: the repeated token loses its lead.
    let s = Sampler {
        repeat_penalty: 4.0,
        ..Sampler::GREEDY
    };
    assert!(s.penalized() && s.greedy() && !s.plain_greedy());
    let mut l = vec![3.0, 2.0];
    History::new(&[0], &[]).apply(&s, &mut l);
    assert_eq!(s.pick(&l, 0), 1);
    let mut l = vec![3.0, 2.0];
    History::new(&[0], &[]).apply(&Sampler::GREEDY, &mut l);
    assert_eq!(l, [3.0, 2.0]);
}

#[test]
fn a_request_merges_over_the_servers_settings() {
    let none = SamplingOptions::default();
    assert!(none.is_default());
    let s = none.resolve(None, 5);
    assert!(s.plain_greedy() && s.device_params().is_none());
    assert_eq!(s.seed, 5);
    // A draw named with no temperature: temperature one, nothing cut unasked.
    let top_p = SamplingOptions {
        top_p: Some(0.9),
        ..none
    };
    let s = top_p.resolve(None, 1);
    assert_eq!(
        (s.temperature, s.top_k, s.top_p, s.min_p),
        (1.0, 0, 0.9, 0.0)
    );
    assert!(!s.greedy() && s.device_params().is_none());
    let seed_only = SamplingOptions {
        seed: Some(4),
        ..none
    };
    assert_eq!(seed_only.resolve(None, 4).temperature, 1.0);
    // Penalties alone stay greedy, over penalized logits.
    let pen = SamplingOptions {
        presence_penalty: Some(0.5),
        ..none
    };
    let s = pen.resolve(None, 0);
    assert!(s.greedy() && s.penalized() && !s.plain_greedy());
    // Over a sampling server each field set replaces the server's.
    let model = SampleParams::MODEL;
    let s = none.resolve(Some(model), 8);
    assert_eq!(s.device_params(), Some(model));
    let cold = SamplingOptions {
        temperature: Some(0.0),
        ..none
    };
    assert!(cold.resolve(Some(model), 8).plain_greedy());
    let wide = SamplingOptions {
        top_k: Some(0),
        temperature: Some(0.6),
        ..none
    };
    let s = wide.resolve(Some(model), 8);
    assert_eq!(
        (s.temperature, s.top_k, s.top_p, s.min_p),
        (0.6, 0, model.top_p, model.min_p)
    );
    assert!(
        s.device_params().is_none(),
        "the whole vocabulary is the host's"
    );
    let k = SamplingOptions {
        top_k: Some(40),
        ..none
    };
    assert_eq!(
        k.resolve(Some(model), 8).device_params(),
        Some(SampleParams { top_k: 40, ..model })
    );
    let penalized = SamplingOptions {
        repeat_penalty: Some(1.1),
        ..none
    };
    assert!(penalized.resolve(Some(model), 8).device_params().is_none());
}

#[test]
fn every_range_is_checked() {
    let ok = SamplingOptions {
        temperature: Some(2.0),
        top_p: Some(1.0),
        top_k: Some(TOP_K_MAX),
        min_p: Some(1.0),
        repeat_penalty: Some(10.0),
        frequency_penalty: Some(-2.0),
        presence_penalty: Some(2.0),
        seed: Some(u64::MAX),
    };
    assert!(ok.check().is_ok());
    let zero = SamplingOptions {
        temperature: Some(0.0),
        top_k: Some(0),
        min_p: Some(0.0),
        repeat_penalty: Some(0.01),
        frequency_penalty: Some(0.0),
        seed: Some(0),
        ..SamplingOptions::default()
    };
    assert!(zero.check().is_ok());
    let none = SamplingOptions::default();
    for (bad, name) in [
        (
            SamplingOptions {
                temperature: Some(2.01),
                ..none
            },
            "temperature",
        ),
        (
            SamplingOptions {
                temperature: Some(-0.1),
                ..none
            },
            "temperature",
        ),
        (
            SamplingOptions {
                temperature: Some(f32::NAN),
                ..none
            },
            "temperature",
        ),
        (
            SamplingOptions {
                top_p: Some(0.0),
                ..none
            },
            "top_p",
        ),
        (
            SamplingOptions {
                top_p: Some(1.01),
                ..none
            },
            "top_p",
        ),
        (
            SamplingOptions {
                top_k: Some(TOP_K_MAX + 1),
                ..none
            },
            "top_k",
        ),
        (
            SamplingOptions {
                min_p: Some(-0.01),
                ..none
            },
            "min_p",
        ),
        (
            SamplingOptions {
                min_p: Some(f32::INFINITY),
                ..none
            },
            "min_p",
        ),
        (
            SamplingOptions {
                repeat_penalty: Some(0.0),
                ..none
            },
            "repeat_penalty",
        ),
        (
            SamplingOptions {
                repeat_penalty: Some(0.005),
                ..none
            },
            "repeat_penalty",
        ),
        (
            SamplingOptions {
                repeat_penalty: Some(1e-40),
                ..none
            },
            "repeat_penalty",
        ),
        (
            SamplingOptions {
                repeat_penalty: Some(10.5),
                ..none
            },
            "repeat_penalty",
        ),
        (
            SamplingOptions {
                frequency_penalty: Some(2.5),
                ..none
            },
            "frequency_penalty",
        ),
        (
            SamplingOptions {
                presence_penalty: Some(-2.5),
                ..none
            },
            "presence_penalty",
        ),
    ] {
        let e = bad.check().unwrap_err();
        assert!(e.starts_with(name), "{bad:?}: {e}");
    }
}

#[test]
fn full_vocab_min_p_uses_f64_gap_on_large_finite_logits() {
    let sampler = Sampler {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.2,
        repeat_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        seed: 7,
    };
    let logits = [16_777_218.0_f32, 16_777_216.0_f32];
    for pos in 0..32 {
        assert_eq!(
            sampler.pick(&logits, pos),
            0,
            "logit gap of -2.0 is below ln(0.2) even when f32 addition would collapse it"
        );
    }
}

#[test]
fn compute_token_logprob_exact_f64_ordering_and_tiebreak() {
    let logits = [
        1.0_f32,
        3.0_f32,
        3.0_f32,
        f32::NEG_INFINITY,
        f32::NAN,
        2.0_f32,
    ];
    let rec =
        crate::sampling::compute_token_logprob(&logits, 1, 4, |id| format!("t{id}").into_bytes());
    assert_eq!(rec.chosen.token_id, 1);
    assert_eq!(rec.chosen.bytes, b"t1");
    // Expected descending order: id=1 (3.0), id=2 (3.0), id=5 (2.0), id=0 (1.0).
    let ids: Vec<u32> = rec.top.iter().map(|e| e.token_id).collect();
    assert_eq!(ids, vec![1, 2, 5, 0]);
    let prob_sum: f64 = rec.top.iter().map(|e| e.logprob.exp()).sum();
    assert!(
        (prob_sum - 1.0).abs() < 1e-12,
        "exact f64 log-softmax probabilities must sum to 1, got {prob_sum}"
    );
    assert!((rec.chosen.logprob - rec.top[0].logprob).abs() < 1e-15);

    // top_k == 0 returns empty top list while keeping exact chosen logprob.
    let zero_k =
        crate::sampling::compute_token_logprob(&logits, 5, 0, |id| format!("t{id}").into_bytes());
    assert_eq!(zero_k.top.len(), 0);
    assert!((zero_k.chosen.logprob - rec.top[2].logprob).abs() < 1e-15);

    // Non-finite chosen logit maps to finite floor, never NaN/inf.
    let nonfinite =
        crate::sampling::compute_token_logprob(&logits, 3, 2, |id| format!("t{id}").into_bytes());
    assert!(nonfinite.chosen.logprob.is_finite());
    assert!(nonfinite.chosen.logprob <= -9999.0);

    // Extreme finite magnitudes (`2^80`) preserve exact `-ln(2)` normalization.
    let huge = f32::from_bits(0x6780_0000); // 2^80
    let ext = crate::sampling::compute_token_logprob(&[huge, huge], 0, 2, |id| vec![id as u8]);
    let want = -(2.0_f64.ln());
    assert!(
        (ext.chosen.logprob - want).abs() < 1e-12,
        "expected {want}, got {}",
        ext.chosen.logprob
    );
    assert!((ext.top[1].logprob - want).abs() < 1e-12);
}

#[test]
fn logprob_kl_and_cosine_identity_and_divergence() {
    let logits_a = [0.5_f32, 3.0_f32, 2.0_f32, 1.0_f32];
    let logits_b = [0.5_f32, 1.0_f32, 3.0_f32, 2.0_f32];
    let rec_a = crate::sampling::compute_token_logprob(&logits_a, 1, 4, |id| vec![id as u8]);
    let rec_b = crate::sampling::compute_token_logprob(&logits_b, 2, 4, |id| vec![id as u8]);
    let (kl_same, cos_same) = crate::sampling::logprob_kl_and_cosine(&rec_a.top, &rec_a.top);
    assert!(
        kl_same < 1e-12,
        "identical distributions must have ~0 KL, got {kl_same}"
    );
    assert!(
        (cos_same - 1.0).abs() < 1e-12,
        "identical distributions must have cos=1, got {cos_same}"
    );

    let (kl_diff, cos_diff) = crate::sampling::logprob_kl_and_cosine(&rec_a.top, &rec_b.top);
    assert!(
        kl_diff > 0.1,
        "shifted distributions must have positive KL, got {kl_diff}"
    );
    assert!(
        cos_diff < 0.9,
        "shifted distributions must have cosine < 0.9, got {cos_diff}"
    );
}

#[test]
fn verify_speculative_scores_exact_marginal_parity() {
    use crate::gdn::bonsai_sample::uniform;

    // Include tokens with positive probability in P that are completely ABSENT
    // from the draft shortlist Q (indices 4 and 5) to prove full-vocabulary
    // lossless residual sampling.
    let raw_logits = [2.4_f32, 1.9, 1.3, 0.7, 1.1, 0.4, -5.0, 0.2];
    let draft_ids: [u32; 4] = [0, 1, 2, 3];
    let draft_probs: [f64; 4] = [0.55, 0.20, 0.15, 0.10];

    let configs: &[(&str, Sampler, History)] = &[
        (
            "full_vocab_no_cuts",
            Sampler {
                temperature: 0.85,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                repeat_penalty: 1.0,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                seed: 0xDEAD_BEEF_1234_5678,
            },
            History::default(),
        ),
        (
            "top_k_top_p_min_p_with_penalties",
            Sampler {
                temperature: 0.9,
                top_k: 6,
                top_p: 0.95,
                min_p: 0.05,
                repeat_penalty: 1.15,
                frequency_penalty: 0.2,
                presence_penalty: 0.6,
                seed: 0xCAFE_BABE_8765_4321,
            },
            History::new(&[0, 1], &[0, 0, 2]),
        ),
    ];

    let trials: usize = 60_000;
    for (label, sampler, history) in configs {
        let scores = history.penalize(sampler, &raw_logits);
        let target_dist = sampler.distribution_f64(&scores);
        let p_sum: f64 = target_dist.iter().map(|&(_, p)| p).sum();
        assert!(
            (p_sum - 1.0).abs() < 1e-12,
            "{label}: target distribution must sum to 1, got {p_sum}"
        );

        let mut target_map = vec![0.0_f64; raw_logits.len()];
        for &(id, p) in &target_dist {
            target_map[id as usize] = p;
        }
        // Confirm at least one omitted-from-Q token has non-trivial target mass.
        assert!(
            target_map[4] > 0.03,
            "{label}: expected omitted token 4 to carry >3% mass, got {}",
            target_map[4]
        );

        let mut counts = vec![0_usize; raw_logits.len()];
        for t in 0..trials {
            let pos = t as u64;
            // Draw draft_tok from Q using an independent SplitMix64 stream.
            let u = uniform(sampler.seed ^ 0x1111_2222_3333_4444, pos);
            let mut run = 0.0_f64;
            let mut d_tok = draft_ids[draft_ids.len() - 1];
            for (&id, &qp) in draft_ids.iter().zip(draft_probs.iter()) {
                run += qp;
                if u < run {
                    d_tok = id;
                    break;
                }
            }
            let (emitted, _accepted) =
                sampler.verify_speculative_scores(&scores, d_tok, (&draft_probs, &draft_ids), pos);
            counts[emitted as usize] += 1;
        }

        for (tok, &p) in target_map.iter().enumerate() {
            let emp = counts[tok] as f64 / trials as f64;
            if p == 0.0 {
                assert_eq!(
                    counts[tok], 0,
                    "{label}: zero-prob token {tok} must never be emitted"
                );
            } else {
                let se = (p * (1.0 - p) / trials as f64).sqrt();
                let diff = (emp - p).abs();
                assert!(
                    diff <= 4.5 * se + 1e-4,
                    "{label}: token {tok} empirical={emp:.5} vs exact P={p:.5} (diff={diff:.5}, 4.5*se={:.5})",
                    4.5 * se
                );
            }
        }
    }

    // Empty Q shortlist must always reject and sample cleanly from P.
    let s = &configs[0].1;
    let scores = History::default().penalize(s, &raw_logits);
    let (tok, ok) = s.verify_speculative_scores(&scores, 0, (&[], &[]), 99);
    assert!(!ok);
    assert!((tok as usize) < raw_logits.len());

    // Greedy mode verifies exact argmax with penalties.
    let greedy = Sampler {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repeat_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 2.0,
        seed: 0,
    };
    let hist = History::new(&[], &[0]);
    let g_scores = hist.penalize(&greedy, &raw_logits);
    let (greedy_tok, greedy_accepted) =
        greedy.verify_speculative_scores(&g_scores, 0, (&draft_probs, &draft_ids), 7);
    assert_eq!(greedy_tok, 1, "penalizing token 0 must make token 1 argmax");
    assert!(!greedy_accepted);
}
