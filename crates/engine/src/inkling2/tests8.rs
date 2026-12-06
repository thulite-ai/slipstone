//! The Phase 8 kernels on the device: the module's form (its entries, ISA,
//! target, exponentials and single returns, the Phase 7 text untouched); the
//! bucket's grouping and active list against the host's; the verification
//! experts bit for bit Phase 7's grouped kernels (themselves the decode
//! kernels' bit for bit) for q3 and q2 banks at the real shape and at the
//! widest rows they take; the top-K select against a host sort (ties, NaN
//! and infinities included); the shortlist selector bit for bit Phase 7's
//! folded head whenever the shortlist holds its choice, and against `f64`;
//! the biased select against the sum's sort; the word copy; and the commit
//! from the batch's rows bit for bit Phase 7's record and commit for every
//! accepted count. Skips on a host without CUDA.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::integer_division,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::manual_is_multiple_of,
    reason = "test fixtures over small constant shapes"
)]

use super::engine::Noise;
use super::{
    BatchParts, ConvRows, DeviceSlice, GgmlQ8HostMatrix, GgmlQ8Matrix, INKLING2_P7_PTX,
    INKLING2_P8_PTX, Inkling2P6Kernels, Inkling2P6pKernels, Inkling2P7Kernels, Inkling2P8Kernels,
    LowBitBank6, LowBits, P8_ENTRIES, f16_to_f32, f32_to_bf16,
};
use crate::ffi::cuda::{Context, Stream};

fn hex(bytes: &[u8]) -> String {
    use core::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

fn device() -> Option<(Context, Stream)> {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return None;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return None;
    };
    let ctx = dev.context().unwrap();
    let s = ctx.stream().unwrap();
    Some((ctx, s))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The module's form: its entries, ISA 7.8 for `sm_80`, the base-2
/// exponential its only approximate instruction, one `ret` an entry; and
/// the Phase 7 text exactly as the speculative commit left it.
#[test]
fn p8_ptx_is_isa_7_8_sm_80_with_only_ex2_approx() {
    let text = INKLING2_P8_PTX.text();
    assert!(text.contains("\n.version 7.8\n.target sm_80\n.address_size 64\n"));
    assert_eq!(text.matches(".visible .entry ").count(), P8_ENTRIES.len());
    assert_eq!(text.matches("\tret;").count(), P8_ENTRIES.len());
    assert!(!text.contains("\texit;"));
    for e in &P8_ENTRIES {
        assert!(
            text.contains(&format!(".visible .entry {}(", e.name)),
            "{}",
            e.name
        );
    }
    for l in text.lines().filter(|l| !l.trim_start().starts_with("//")) {
        if l.contains(".approx") {
            assert!(l.contains("ex2.approx.ftz.f32"), "{l}");
        }
    }
    let p7 = INKLING2_P7_PTX.text();
    assert_eq!(p7.len(), 712_377);
    assert_eq!(
        hex(&crate::sha256::sha256(p7.as_bytes())),
        "21424b52092c729d629b9553a512bde504cffa9ee52614cede52ed7a08976db5"
    );
}

/// `n` tokens' routes: `top_k` distinct experts each (some tokens sharing
/// experts), as the router's top-k writes them.
fn routes(noise: &mut Noise, n: usize, top_k: usize, experts: usize) -> Vec<u32> {
    let mut out = Vec::new();
    for _ in 0..n {
        let mut picked: Vec<u32> = Vec::new();
        while picked.len() < top_k {
            // A narrow range half the time, so experts repeat across tokens.
            let span = if noise.next_u64() % 2 == 0 {
                experts.min(top_k + 3)
            } else {
                experts
            };
            let e = (noise.next_u64() % span as u64) as u32;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        out.extend(picked);
    }
    out
}

/// The bucket: counts, the entries in increasing order an expert, and the
/// active list (indices past the experts left out).
#[test]
fn bucket_groups_routes_and_compacts_active_experts() {
    let Some((ctx, s)) = device() else { return };
    let k8 = Inkling2P8Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0008_b0c7);
    for (entries, experts) in [(1, 1), (8, 128), (32, 128), (64, 128), (64, 256), (13, 7)] {
        let mut idx: Vec<u32> = (0..entries)
            .map(|_| (noise.next_u64() % (experts as u64 + 2)) as u32)
            .collect();
        idx[0] = 0;
        let id = DeviceSlice::upload(&ctx, &idx).unwrap();
        let offs = DeviceSlice::<u32>::zeroed(&ctx, experts + 1).unwrap();
        let list = DeviceSlice::<u32>::zeroed(&ctx, entries).unwrap();
        let active = DeviceSlice::<u32>::zeroed(&ctx, experts + 1).unwrap();
        k8.bucket_act(&s, &id, (entries, experts), (&offs, &list, &active))
            .unwrap();
        let (o, l, a) = (
            offs.read_on(&s).unwrap(),
            list.read_on(&s).unwrap(),
            active.read_on(&s).unwrap(),
        );
        let mut want_offs = vec![0_u32; experts + 1];
        let mut want_list = Vec::new();
        let mut want_active = vec![0_u32];
        for e in 0..experts {
            want_offs[e] = want_list.len() as u32;
            let mine: Vec<u32> = (0..entries as u32)
                .filter(|&i| idx[i as usize] as usize == e)
                .collect();
            if !mine.is_empty() {
                want_active
                    .push(e as u32 | (want_list.len() as u32) << 8 | (mine.len() as u32) << 16);
            }
            want_list.extend(mine);
        }
        want_offs[experts] = want_list.len() as u32;
        want_active[0] = want_active.len() as u32 - 1;
        assert_eq!(o, want_offs, "offs, {entries} entries of {experts}");
        assert_eq!(&l[..want_list.len()], &want_list[..], "list");
        assert_eq!(&a[..want_active.len()], &want_active[..], "active");
    }
    let id = DeviceSlice::<u32>::zeroed(&ctx, 65).unwrap();
    let o = DeviceSlice::<u32>::zeroed(&ctx, 257).unwrap();
    let l = DeviceSlice::<u32>::zeroed(&ctx, 65).unwrap();
    let a = DeviceSlice::<u32>::zeroed(&ctx, 257).unwrap();
    assert!(k8.bucket_act(&s, &id, (65, 128), (&o, &l, &a)).is_err());
    assert!(k8.bucket_act(&s, &id, (8, 257), (&o, &l, &a)).is_err());
    assert!(k8.bucket_act(&s, &id, (0, 128), (&o, &l, &a)).is_err());
    assert!(k8.bucket_act(&s, &id, (8, 128), (&o, &o, &a)).is_err());
}

/// A drawn bank in Phase 6's layout: arbitrary low-bit words and scale
/// words of a bf16 scale near 2^-5 and a small bias.
fn bank(
    ctx: &Context,
    k6: &Inkling2P6Kernels,
    s: &Stream,
    noise: &mut Noise,
    bits_: LowBits,
    (experts, rows, k): (usize, usize, usize),
) -> LowBitBank6 {
    let groups = experts * rows * (k / 128);
    let qw: Vec<u32> = (0..groups * bits_.words())
        .map(|_| noise.next_u64() as u32)
        .collect();
    let sb: Vec<u32> = (0..groups)
        .map(|_| {
            let sc = f32_to_bf16(0.03 * (0.5 + noise.uniform(0.5).abs()));
            let bi = f32_to_bf16(noise.uniform(0.02));
            u32::from(sc) | u32::from(bi) << 16
        })
        .collect();
    LowBitBank6::upload(ctx, k6, s, bits_, (experts, rows, k), &qw, &sb).unwrap()
}

/// The verification experts, gate-up and down, for 1 to 8 tokens of drawn
/// routes, bit for bit Phase 7's grouped kernels; at the real shape (k
/// 2,304, ffn 1,152) and the widest the kernels take (k 2,560, ffn 1,536),
/// q3 and q2.
#[test]
fn verify_experts_are_phase_7s_bit_for_bit() {
    let Some((ctx, s)) = device() else { return };
    let k6 = Inkling2P6Kernels::load(&ctx).unwrap();
    let kp = Inkling2P6pKernels::load(&ctx).unwrap();
    let k7 = Inkling2P7Kernels::load(&ctx).unwrap();
    let k8 = Inkling2P8Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0008_e7e7);
    let top_k = 8;
    for (bits_, experts, h, f) in [
        (LowBits::Q3, 24, 2304, 1152),
        (LowBits::Q2, 24, 2304, 1152),
        (LowBits::Q3, 12, 2560, 1536),
        (LowBits::Q2, 12, 2560, 1536),
    ] {
        let w13 = bank(&ctx, &k6, &s, &mut noise, bits_, (experts, 2 * f, h));
        let w2 = bank(&ctx, &k6, &s, &mut noise, bits_, (experts, h, f));
        for n in [1, 2, 4, 5, 8] {
            let entries = n * top_k;
            let idx = routes(&mut noise, n, top_k, experts);
            let x_ts = h + 64;
            let x = noise.vec(n * x_ts, 1.0);
            let wts: Vec<f32> = (0..entries).map(|_| noise.uniform(1.0)).collect();
            let (id, xd, wd) = (
                DeviceSlice::upload(&ctx, &idx).unwrap(),
                DeviceSlice::upload(&ctx, &x).unwrap(),
                DeviceSlice::upload(&ctx, &wts).unwrap(),
            );
            let offs = DeviceSlice::<u32>::zeroed(&ctx, experts + 1).unwrap();
            let list = DeviceSlice::<u32>::zeroed(&ctx, entries).unwrap();
            let offs8 = DeviceSlice::<u32>::zeroed(&ctx, experts + 1).unwrap();
            let list8 = DeviceSlice::<u32>::zeroed(&ctx, entries).unwrap();
            let active = DeviceSlice::<u32>::zeroed(&ctx, experts + 1).unwrap();
            let act7 = DeviceSlice::<f32>::zeroed(&ctx, entries * f).unwrap();
            let act8 = DeviceSlice::<f32>::zeroed(&ctx, entries * f).unwrap();
            let part7 = DeviceSlice::<f32>::zeroed(&ctx, entries * h).unwrap();
            let part8 = DeviceSlice::<f32>::zeroed(&ctx, entries * h).unwrap();
            kp.bucket(&s, &id, entries, experts, (&offs, &list))
                .unwrap();
            k7.moe_w13_g(
                &s,
                &w13,
                (&offs, &list),
                (&xd, x_ts),
                &act7,
                (top_k, n),
                (8.0, 9.0),
            )
            .unwrap();
            k8.bucket_act(&s, &id, (entries, experts), (&offs8, &list8, &active))
                .unwrap();
            k8.moe_w13_v(
                &s,
                &w13,
                (&list8, &active),
                (&xd, x_ts),
                &act8,
                (top_k, n),
                (8.0, 9.0),
            )
            .unwrap();
            let (a7, a8) = (act7.read_on(&s).unwrap(), act8.read_on(&s).unwrap());
            assert!(a7.iter().any(|&v| v != 0.0));
            assert_eq!(bits(&a7), bits(&a8), "w13 {bits_:?} k {h} n {n}");
            k7.moe_w2_g(&s, &w2, (&offs, &list), (&wd, &act7), &part7, entries)
                .unwrap();
            k8.moe_w2_v(&s, &w2, (&list8, &active), (&wd, &act7), &part8, entries)
                .unwrap();
            let (p7, p8) = (part7.read_on(&s).unwrap(), part8.read_on(&s).unwrap());
            assert!(p7.iter().any(|&v| v != 0.0));
            assert_eq!(bits(&p7), bits(&p8), "w2 {bits_:?} ffn {f} n {n}");
        }
        // Rows past the widest the kernels take are refused.
        let wide = bank(&ctx, &k6, &s, &mut noise, bits_, (2, 2 * 128, 2688));
        let wide2 = bank(&ctx, &k6, &s, &mut noise, bits_, (2, 128, 1664));
        let z = |n| DeviceSlice::<u32>::zeroed(&ctx, n).unwrap();
        let zf = |n| DeviceSlice::<f32>::zeroed(&ctx, n).unwrap();
        let (l, a) = (z(64), z(257));
        let (x, act) = (zf(2688), zf(64 * 1664));
        assert!(
            k8.moe_w13_v(&s, &wide, (&l, &a), (&x, 2688), &act, (1, 1), (8.0, 9.0))
                .is_err()
        );
        let (w, out) = (zf(64), zf(64 * 128));
        assert!(
            k8.moe_w2_v(&s, &wide2, (&l, &a), (&w, &act), &out, 1)
                .is_err()
        );
        assert!(
            k8.moe_w13_v(&s, &w13, (&l, &a), (&x, 2688), &x, (8, 1), (8.0, 9.0))
                .is_err()
        );
    }
}

/// An order key of a logit, as the select's (NaN lowest).
fn key(v: f32) -> u32 {
    if v.is_nan() {
        0
    } else {
        let u = v.to_bits();
        if u & 0x8000_0000 != 0 {
            !u
        } else {
            u | 0x8000_0000
        }
    }
}

/// The top-K select: each row's `kk` returned ids distinct and in range,
/// their keys the `kk` largest (ties at the threshold any of the equal ones).
#[test]
fn head_topk_is_the_k_largest() {
    let Some((ctx, s)) = device() else { return };
    let k8 = Inkling2P8Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0008_70b4);
    for (rows, kk, ntok) in [
        (200_058, 64, 4),
        (200_058, 128, 7),
        (1000, 1000, 1),
        (5000, 1, 8),
    ] {
        let l_ts = rows + 3;
        let c_ts = kk + 5;
        let mut logits: Vec<f32> = (0..ntok * l_ts).map(|_| noise.uniform(20.0)).collect();
        for t in 0..ntok {
            let row = &mut logits[t * l_ts..t * l_ts + rows];
            // Ties, NaN, infinities and signed zeros.
            for i in 0..rows.min(40) {
                row[(i * 977) % rows] = 7.25;
            }
            row[rows / 2] = f32::NAN;
            row[rows / 3] = f32::INFINITY;
            row[rows / 5] = f32::NEG_INFINITY;
            row[rows / 7] = -0.0;
        }
        let ld = DeviceSlice::upload(&ctx, &logits).unwrap();
        let cand = DeviceSlice::<u32>::zeroed(&ctx, ntok * c_ts).unwrap();
        k8.head_topk(&s, (&ld, l_ts), (rows, None), (&cand, c_ts), kk, ntok)
            .unwrap();
        let c = cand.read_on(&s).unwrap();
        for t in 0..ntok {
            let row = &logits[t * l_ts..t * l_ts + rows];
            let got = &c[t * c_ts..t * c_ts + kk];
            let mut ids: Vec<u32> = got.to_vec();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), kk, "distinct ids, row {t}");
            assert!(ids.iter().all(|&i| (i as usize) < rows));
            let mut want: Vec<u32> = row.iter().map(|&v| key(v)).collect();
            want.sort_unstable_by(|a, b| b.cmp(a));
            want.truncate(kk);
            let mut have: Vec<u32> = got.iter().map(|&i| key(row[i as usize])).collect();
            have.sort_unstable_by(|a, b| b.cmp(a));
            assert_eq!(have, want, "keys, {rows} rows, top {kk}, row {t}");
        }
    }
    let ld = DeviceSlice::<f32>::zeroed(&ctx, 100).unwrap();
    let cand = DeviceSlice::<u32>::zeroed(&ctx, 100).unwrap();
    assert!(
        k8.head_topk(&s, (&ld, 100), (100, None), (&cand, 10), 11, 1)
            .is_err()
    );
    assert!(
        k8.head_topk(&s, (&ld, 50), (50, None), (&cand, 50), 0, 2)
            .is_err()
    );
    assert!(
        k8.head_topk(&s, (&ld, 50), (51, None), (&cand, 50), 5, 1)
            .is_err()
    );
    assert!(
        k8.head_topk(&s, (&ld, 50), (50, None), (&cand, 50), 5, 3)
            .is_err()
    );
    assert!(
        k8.head_topk(&s, (&ld, 50), (50, Some(&ld)), (&cand, 50), 5, 1)
            .is_err()
    );
}

/// The biased select: the `kk` largest of each row's `logit + bias` (the
/// sum in `f32`, as the selector's head adds it).
#[test]
fn head_topk_biased_is_the_k_largest_sums() {
    let Some((ctx, s)) = device() else { return };
    let k8 = Inkling2P8Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0008_b1a5);
    for (rows, kk, ntok) in [(200_058, 128, 5), (3000, 64, 2)] {
        let l_ts = rows + 1;
        let logits: Vec<f32> = (0..ntok * l_ts).map(|_| noise.uniform(8.0)).collect();
        let mut bias: Vec<f32> = (0..rows).map(|_| noise.uniform(8.0)).collect();
        bias[rows / 4] = f32::NAN;
        bias[rows / 6] = 1.0e30;
        let ld = DeviceSlice::upload(&ctx, &logits).unwrap();
        let bd = DeviceSlice::upload(&ctx, &bias).unwrap();
        let cand = DeviceSlice::<u32>::zeroed(&ctx, ntok * kk).unwrap();
        k8.head_topk(&s, (&ld, l_ts), (rows, Some(&bd)), (&cand, kk), kk, ntok)
            .unwrap();
        let c = cand.read_on(&s).unwrap();
        for t in 0..ntok {
            let sum: Vec<f32> = (0..rows).map(|i| logits[t * l_ts + i] + bias[i]).collect();
            let got = &c[t * kk..(t + 1) * kk];
            let mut ids = got.to_vec();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), kk, "distinct ids, row {t}");
            assert!(got.contains(&((rows / 6) as u32)), "the huge bias kept");
            let mut want: Vec<u32> = sum.iter().map(|&v| key(v)).collect();
            want.sort_unstable_by(|a, b| b.cmp(a));
            want.truncate(kk);
            let mut have: Vec<u32> = got.iter().map(|&i| key(sum[i as usize])).collect();
            have.sort_unstable_by(|a, b| b.cmp(a));
            assert_eq!(have, want, "biased keys, {rows} rows, top {kk}, row {t}");
        }
    }
}

/// A drawn GGML `Q8_0` matrix (as Phase 7's tests draw one).
fn ggml_q8(n: &mut Noise, rows: usize, k: usize) -> GgmlQ8HostMatrix {
    let mut bytes = Vec::with_capacity(rows * k / 32 * 34);
    for _ in 0..rows * k / 32 {
        let d = 0x2000_u16 + (n.next_u64() % 0x400) as u16;
        bytes.extend_from_slice(&d.to_le_bytes());
        for _ in 0..32 {
            bytes.push((n.next_u64() % 255) as u8 ^ 0x80);
        }
    }
    GgmlQ8HostMatrix::from_ggml_bytes(rows, k, &bytes).unwrap()
}

/// The shortlist step: with the full head's choice among the candidates,
/// its id and score bit for bit Phase 7's folded head and argmax; without
/// it, the shortlist's best by `f64`.
#[test]
fn markov_shortlist_is_the_folded_heads_choice() {
    let Some((ctx, s)) = device() else { return };
    let k7 = Inkling2P7Kernels::load(&ctx).unwrap();
    let k8 = Inkling2P8Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0008_3a4c);
    let (vocab, rank) = (6000, 256);
    let w2 = ggml_q8(&mut noise, vocab, rank);
    let bias = noise.vec(vocab, 0.5);
    let lat: Vec<f32> = (0..rank).map(|_| noise.uniform(1.0)).collect();
    let base_off = 2 * vocab + 3;
    let base = noise.vec(base_off + vocab, 3.0);
    let (w2d, bd, bb, ld) = (
        GgmlQ8Matrix::upload(&ctx, &w2).unwrap(),
        DeviceSlice::upload(&ctx, &bias).unwrap(),
        DeviceSlice::upload(&ctx, &base).unwrap(),
        DeviceSlice::upload(&ctx, &lat).unwrap(),
    );
    let parts = BatchParts::new(&ctx, vocab, 16, 1).unwrap();
    let (best, best_logit) = (
        DeviceSlice::<u32>::zeroed(&ctx, 8).unwrap(),
        DeviceSlice::<f32>::zeroed(&ctx, 8).unwrap(),
    );
    k7.markov_head(&s, (&w2d, &bd), (&bb, base_off), &ld, &parts)
        .unwrap();
    k7.argmax_at(&s, &parts, (&best, &best_logit), 3).unwrap();
    let full = (
        best.read_on(&s).unwrap()[3],
        best_logit.read_on(&s).unwrap()[3],
    );
    let score = |r: usize| -> f64 {
        let row: f64 = (0..rank)
            .map(|c| {
                f64::from(f16_to_f32(w2.d()[(r * rank + c) / 32]))
                    * f64::from(w2.qs()[r * rank + c] as i8)
                    * f64::from(lat[c])
            })
            .sum();
        f64::from(base[base_off + r]) + f64::from(bias[r]) + row
    };
    let (toks, tl) = (
        DeviceSlice::<u32>::zeroed(&ctx, 8).unwrap(),
        DeviceSlice::<f32>::zeroed(&ctx, 8).unwrap(),
    );
    for (ncand, with_best) in [
        (64, true),
        (1, true),
        (33, true),
        (128, false),
        // the widest shortlist, MAX_SHORTLIST
        (1024, false),
    ] {
        let mut cand: Vec<u32> = Vec::new();
        while cand.len() < ncand {
            let r = (noise.next_u64() % vocab as u64) as u32;
            if !cand.contains(&r) && r != full.0 {
                cand.push(r);
            }
        }
        if with_best {
            let at = ncand / 2;
            cand[at] = full.0;
        }
        let off = 7;
        let mut buf = vec![0_u32; off];
        buf.extend(&cand);
        let cd = DeviceSlice::upload(&ctx, &buf).unwrap();
        k8.markov_short(
            &s,
            (&w2d, &bd),
            (&bb, base_off),
            &ld,
            (&cd, off, ncand),
            (&toks, &tl),
            5,
        )
        .unwrap();
        let (id, val) = (toks.read_on(&s).unwrap()[5], tl.read_on(&s).unwrap()[5]);
        if with_best {
            assert_eq!((id, val.to_bits()), (full.0, full.1.to_bits()), "{ncand}");
        } else {
            assert!(cand.contains(&id));
            let top = cand
                .iter()
                .map(|&r| score(r as usize))
                .fold(f64::MIN, f64::max);
            assert!(top - score(id as usize) <= 1e-3, "{ncand}");
            assert!((f64::from(val) - score(id as usize)).abs() <= 1e-3 * (1.0 + top.abs()));
        }
    }
    let cd = DeviceSlice::<u32>::zeroed(&ctx, 8).unwrap();
    let short = |n: usize, at: usize| {
        k8.markov_short(
            &s,
            (&w2d, &bd),
            (&bb, base_off),
            &ld,
            (&cd, 0, n),
            (&toks, &tl),
            at,
        )
    };
    assert!(short(0, 0).is_err());
    assert!(short(9, 0).is_err());
    assert!(short(8, 8).is_err());
}

/// The word copy: offsets within and across buffers, overlaps refused.
#[test]
fn copy_words_copies_and_refuses_overlaps() {
    let Some((ctx, s)) = device() else { return };
    let k8 = Inkling2P8Kernels::load(&ctx).unwrap();
    let n = 300_001;
    let src: Vec<u32> = (0..n as u32)
        .map(|i| i.wrapping_mul(2_654_435_761))
        .collect();
    let a = DeviceSlice::upload(&ctx, &src).unwrap();
    let b = DeviceSlice::<u32>::zeroed(&ctx, n + 9).unwrap();
    k8.copy_words(&s, (a.buffer(), 0), (b.buffer(), 9), n)
        .unwrap();
    let got = b.read_on(&s).unwrap();
    assert_eq!(&got[9..], &src[..]);
    assert!(got[..9].iter().all(|&v| v == 0));
    k8.copy_words(&s, (b.buffer(), 9), (b.buffer(), 0), 9)
        .unwrap();
    assert_eq!(&b.read_on(&s).unwrap()[..9], &src[..9]);
    assert!(
        k8.copy_words(&s, (b.buffer(), 0), (b.buffer(), 5), 9)
            .is_err()
    );
    assert!(
        k8.copy_words(&s, (a.buffer(), 1), (b.buffer(), 0), n)
            .is_err()
    );
    assert!(
        k8.copy_words(&s, (a.buffer(), 0), (b.buffer(), 10), n)
            .is_err()
    );
}

/// The commit from the batch's rows: for every accepted count 0 ..= nmax
/// (and one past it, which leaves the states alone) the four states bit for
/// bit Phase 7's `conv_record` then `conv_commit4`, at strided and offset
/// rows of the real widths.
#[test]
fn conv_commit_from_rows_is_phase_7s_record_and_commit() {
    let Some((ctx, s)) = device() else { return };
    let k7 = Inkling2P7Kernels::load(&ctx).unwrap();
    let k8 = Inkling2P8Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0008_c0c4);
    let (taps, nmax) = (3, 8);
    // (width, row stride, offset): K and V share one projection's rows.
    let shapes = [
        (512, 3000, 7),
        (512, 3000, 1500),
        (2304, 2304, 0),
        (2304, 2305, 1),
    ];
    for n in [1, 3, 8] {
        for m in 0..=nmax + 1 {
            let srcs: Vec<DeviceSlice<f32>> = shapes
                .iter()
                .map(|&(_, ts, _)| {
                    let v: Vec<f32> = (0..nmax * ts).map(|_| noise.uniform(3.0)).collect();
                    DeviceSlice::upload(&ctx, &v).unwrap()
                })
                .collect();
            let init: Vec<Vec<f32>> = shapes
                .iter()
                .map(|&(w, _, _)| (0..(taps - 1) * w).map(|_| noise.uniform(3.0)).collect())
                .collect();
            let st7: Vec<DeviceSlice<f32>> = init
                .iter()
                .map(|v| DeviceSlice::upload(&ctx, v).unwrap())
                .collect();
            let st8: Vec<DeviceSlice<f32>> = init
                .iter()
                .map(|v| DeviceSlice::upload(&ctx, v).unwrap())
                .collect();
            let hist: Vec<DeviceSlice<f32>> = shapes
                .iter()
                .map(|&(w, _, _)| DeviceSlice::zeroed(&ctx, (taps - 1 + nmax) * w).unwrap())
                .collect();
            for (j, &(w, ts, off)) in shapes.iter().enumerate() {
                k7.conv_record(&s, (&srcs[j], ts, off), (&st7[j], &hist[j]), (w, taps, n))
                    .unwrap();
            }
            let acc = DeviceSlice::upload(&ctx, &[m as u32]).unwrap();
            if m <= n || m > nmax {
                k7.conv_commit4(
                    &s,
                    [0, 1, 2, 3].map(|j| (&hist[j], &st7[j], shapes[j].0)),
                    (taps, nmax),
                    &acc,
                )
                .unwrap();
                k8.conv_commit_src4(
                    &s,
                    [0, 1, 2, 3].map(|j| ConvRows {
                        src: &srcs[j],
                        src_ts: shapes[j].1,
                        src_off: shapes[j].2,
                        state: &st8[j],
                        width: shapes[j].0,
                    }),
                    (taps, nmax),
                    &acc,
                )
                .unwrap();
                for j in 0..4 {
                    let a = st7[j].read_on(&s).unwrap();
                    let b = st8[j].read_on(&s).unwrap();
                    assert_eq!(bits(&a), bits(&b), "state {j}, n {n}, m {m}");
                    if m > nmax {
                        assert_eq!(bits(&b), bits(&init[j]), "m past nmax moves nothing");
                    }
                }
            }
        }
    }
    let st = DeviceSlice::<f32>::zeroed(&ctx, 2 * 64).unwrap();
    let src = DeviceSlice::<f32>::zeroed(&ctx, 8 * 64).unwrap();
    let acc = DeviceSlice::upload(&ctx, &[1_u32]).unwrap();
    let ok = |src_off, width| ConvRows {
        src: &src,
        src_ts: 64,
        src_off,
        state: &st,
        width,
    };
    assert!(
        k8.conv_commit_src4(
            &s,
            [ok(0, 64), ok(0, 64), ok(0, 64), ok(0, 64)],
            (3, 8),
            &acc
        )
        .is_ok()
    );
    assert!(
        k8.conv_commit_src4(
            &s,
            [ok(1, 64), ok(0, 64), ok(0, 64), ok(0, 64)],
            (3, 8),
            &acc
        )
        .is_err()
    );
    assert!(
        k8.conv_commit_src4(
            &s,
            [ok(0, 32), ok(0, 64), ok(0, 64), ok(0, 64)],
            (3, 8),
            &acc
        )
        .is_err()
    );
    assert!(
        k8.conv_commit_src4(
            &s,
            [ok(0, 64), ok(0, 64), ok(0, 64), ok(0, 64)],
            (3, 9),
            &acc
        )
        .is_err()
    );
}
