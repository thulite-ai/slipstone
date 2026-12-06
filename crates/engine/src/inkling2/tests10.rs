//! The Phase 10 kernels on the device: the module's form (its entries, ISA,
//! target, the base-2 exponential its only approximate instruction, single
//! returns, the earlier prefill and verification texts untouched); the
//! tensor-core prefill GEMMs and attention against Phase 6's f32 kernels
//! over the same weights and inputs (the projections over the affine `q8`, the
//! experts' gate-and-up and down rows over q3 and q2 banks at the real
//! shape and the small test model's, drawn routes; the attention over q4 and
//! `q8_0` caches) within the f16 rounding of the inputs; the verification
//! attention (a block a KV head) bit for bit Phase 7's; and their refusals.
//! Skips on a host without CUDA.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::integer_division,
    clippy::many_single_char_names,
    reason = "test fixtures over small constant shapes"
)]

use super::engine::Noise;
use super::p7::BatchSplit;
use super::{
    Bf16Matrix, CursorAttention, DecodeCursor, DeviceSlice, INKLING2_P6P_PTX, INKLING2_P7_PTX,
    INKLING2_P9_PTX, INKLING2_P10_PTX, Inkling2P6Kernels, Inkling2P6pKernels, Inkling2P7Kernels,
    Inkling2P10Kernels, KvRef, LowBitBank6, LowBits, P10_ENTRIES, Q4KvCache, Q8HostMatrix,
    Q8KvCache, Q8Matrix, attn_parts_len, f32_to_bf16,
};
use crate::ffi::cuda::{Context, Stream};

// a test window and relative-table length
const SPAN: usize = 1024;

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

/// `got` against `want`: the largest difference over the reference's root
/// mean square, and the cosine of the two.
fn closeness(got: &[f32], want: &[f32]) -> (f64, f64) {
    let (mut dd, mut gg, mut ww, mut gw, mut worst) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (&g, &w) in got.iter().zip(want) {
        let (g, w) = (f64::from(g), f64::from(w));
        worst = worst.max((g - w).abs());
        dd += (g - w) * (g - w);
        gg += g * g;
        ww += w * w;
        gw += g * w;
    }
    let _ = dd;
    let rms = (ww / want.len().max(1) as f64).sqrt();
    (
        worst / rms.max(1e-30),
        gw / (gg.sqrt() * ww.sqrt()).max(1e-30),
    )
}

/// The module's form: its entries, ISA 7.8 for `sm_80`, the base-2
/// exponential its only approximate instruction, one `ret` an entry, the
/// m16n8k16 f16 MMA with f32 sums its only tensor-core instruction; and the
/// Phase 6 prefill, Phase 7 and Phase 9 texts exactly as Step G left them.
#[test]
fn p10_ptx_is_isa_7_8_sm_80_with_only_ex2_approx() {
    let text = INKLING2_P10_PTX.text();
    assert!(text.contains("\n.version 7.8\n.target sm_80\n.address_size 64\n"));
    assert_eq!(text.matches(".visible .entry ").count(), P10_ENTRIES.len());
    assert_eq!(text.matches("\tret;").count(), P10_ENTRIES.len());
    assert!(!text.contains("\texit;"));
    for e in &P10_ENTRIES {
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
        if l.contains("mma.") {
            assert!(
                l.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"),
                "{l}"
            );
        }
    }
    for (t, len, sha) in [
        (
            INKLING2_P6P_PTX.text(),
            766_623,
            "758327d6cb749d9b29f11110fc38e4381c9172a06b796e4f0b5e98c21985a40b",
        ),
        (
            INKLING2_P7_PTX.text(),
            712_377,
            "21424b52092c729d629b9553a512bde504cffa9ee52614cede52ed7a08976db5",
        ),
        (
            INKLING2_P9_PTX.text(),
            852_882,
            "f9a81458846ff27d35a0e63f3d589bea1688ad857a1b26ce52a911aac7620bb8",
        ),
    ] {
        assert_eq!(t.len(), len);
        assert_eq!(hex(&crate::sha256::sha256(t.as_bytes())), sha);
    }
}

/// The tensor-core projection GEMM against Phase 6's f32 GEMM over the same
/// `q8` matrix and inputs: rows past a tile, tokens past a tile, strided
/// and offset inputs and outputs, the real widths (2,304 and 3,072) at a
/// whole prefill step of 256 tokens and at 1, 5 and 70 tokens; within the
/// f16 rounding of every weight and input (largest difference under 1/250
/// of the outputs' root mean square, cosine above 0.99999); nothing written
/// outside the rows; and the refusals.
#[test]
fn tc_gemm_matches_the_phase6_gemm() {
    let Some((ctx, s)) = device() else {
        return;
    };
    {
        let kp = Inkling2P6pKernels::load(&ctx).unwrap();
        let k10 = Inkling2P10Kernels::load(&ctx).unwrap();
        let mut noise = Noise(0x0010_0001);
        for (rows, k, ntok, row0) in [
            (300, 256, 70, 17),
            (300, 256, 1, 0),
            (129, 2304, 5, 3),
            (2310, 2304, 256, 0),
            (2304, 3072, 256, 0),
            (1000, 3072, 77, 24),
        ] {
            let (x_ts, x_off, y_ts, y_off) = (k + 8, 4, rows + 13, 5);
            let x: Vec<f32> = noise.vec(ntok * x_ts, 1.0);
            let xd = DeviceSlice::upload(&ctx, &x).unwrap();
            let w = noise.dense(rows, k, 2.0);
            let q8 = Q8HostMatrix::quantize(rows, k, &w).unwrap();
            let dq = Q8Matrix::upload(&ctx, &q8).unwrap();
            let nrows = rows - row0;
            let want = DeviceSlice::<f32>::zeroed(&ctx, ntok * y_ts).unwrap();
            let got = DeviceSlice::<f32>::zeroed(&ctx, ntok * y_ts).unwrap();
            kp.gemm(
                &s,
                &dq,
                (row0, nrows),
                (&xd, x_ts, x_off),
                (&want, y_ts, y_off),
                ntok,
            )
            .unwrap();
            k10.gemm(
                &s,
                &dq,
                (row0, nrows),
                (&xd, x_ts, x_off),
                (&got, y_ts, y_off),
                ntok,
            )
            .unwrap();
            let (want, got) = (want.read_on(&s).unwrap(), got.read_on(&s).unwrap());
            for t in 0..ntok {
                let row = t * y_ts;
                assert!(got[row..row + y_off].iter().all(|&v| v == 0.0));
                assert!(
                    got[row + y_off + nrows..row + y_ts]
                        .iter()
                        .all(|&v| v == 0.0)
                );
            }
            let (worst, cos) = closeness(&got, &want);
            eprintln!("gemm_tc {rows}x{k}, {ntok} tokens: worst/rms {worst:e}, cosine {cos}");
            assert!(worst < 4e-3, "{rows}x{k} {ntok}: {worst:e}");
            assert!(cos > 0.99999, "{rows}x{k} {ntok}: {cos}");
            // The same weights as BF16 (inputs split in two f16 parts): f32-accurate.
            if k.is_multiple_of(64) {
                let bits: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
                let db = Bf16Matrix::upload(&ctx, rows, k, &bits).unwrap();
                assert!(Inkling2P10Kernels::takes((&db).into()));
                let want = DeviceSlice::<f32>::zeroed(&ctx, ntok * y_ts).unwrap();
                let got = DeviceSlice::<f32>::zeroed(&ctx, ntok * y_ts).unwrap();
                kp.gemm(
                    &s,
                    &db,
                    (row0, nrows),
                    (&xd, x_ts, x_off),
                    (&want, y_ts, y_off),
                    ntok,
                )
                .unwrap();
                k10.gemm(
                    &s,
                    &db,
                    (row0, nrows),
                    (&xd, x_ts, x_off),
                    (&got, y_ts, y_off),
                    ntok,
                )
                .unwrap();
                let (want, got) = (want.read_on(&s).unwrap(), got.read_on(&s).unwrap());
                for t in 0..ntok {
                    let row = t * y_ts;
                    assert!(got[row..row + y_off].iter().all(|&v| v == 0.0));
                }
                let (worst, cos) = closeness(&got, &want);
                eprintln!(
                    "gemm_tc bf16 {rows}x{k}, {ntok} tokens: worst/rms {worst:e}, cosine {cos}"
                );
                assert!(worst < 1e-4, "bf16 {rows}x{k} {ntok}: {worst:e}");
                assert!(cos > 0.999_999_99, "bf16 {rows}x{k} {ntok}: {cos}");
            }
        }
        // The router's shape (128 BF16 rows over 2,304) at a whole step.
        {
            let (rows, k, ntok) = (128, 2304, 256);
            let x: Vec<f32> = noise.vec(ntok * k, 3.0);
            let xd = DeviceSlice::upload(&ctx, &x).unwrap();
            let bits: Vec<u16> = noise
                .dense(rows, k, 3.0)
                .iter()
                .map(|&v| f32_to_bf16(v))
                .collect();
            let db = Bf16Matrix::upload(&ctx, rows, k, &bits).unwrap();
            let want = DeviceSlice::<f32>::zeroed(&ctx, ntok * rows).unwrap();
            let got = DeviceSlice::<f32>::zeroed(&ctx, ntok * rows).unwrap();
            kp.gemm(&s, &db, (0, rows), (&xd, k, 0), (&want, rows, 0), ntok)
                .unwrap();
            k10.gemm(&s, &db, (0, rows), (&xd, k, 0), (&got, rows, 0), ntok)
                .unwrap();
            let (want, got) = (want.read_on(&s).unwrap(), got.read_on(&s).unwrap());
            let (worst, cos) = closeness(&got, &want);
            eprintln!("gemm_tc bf16 router: worst/rms {worst:e}, cosine {cos}");
            assert!(worst < 1e-4, "router: {worst:e}");
            // A BF16 width not a multiple of 64 is Phase 6's.
            let db = Bf16Matrix::upload(&ctx, 4, 96, &[0; 4 * 96]).unwrap();
            assert!(!Inkling2P10Kernels::takes((&db).into()));
            let y = DeviceSlice::<f32>::zeroed(&ctx, 4).unwrap();
            assert!(
                k10.gemm(&s, &db, (0, 4), (&xd, 96, 0), (&y, 4, 0), 1)
                    .is_err()
            );
        }
        // A tile past the matrix, a stride not a multiple of 4, tokens past
        // x, y aliasing x: refused.
        let (rows, k, ntok) = (130, 128, 9);
        let w = noise.dense(rows, k, 2.0);
        let dq = Q8Matrix::upload(&ctx, &Q8HostMatrix::quantize(rows, k, &w).unwrap()).unwrap();
        let xd = DeviceSlice::<f32>::zeroed(&ctx, ntok * k).unwrap();
        let y = DeviceSlice::<f32>::zeroed(&ctx, ntok * rows).unwrap();
        assert!(
            k10.gemm(&s, &dq, (0, rows + 1), (&xd, k, 0), (&y, rows, 0), ntok)
                .is_err()
        );
        assert!(
            k10.gemm(&s, &dq, (0, rows), (&xd, k + 1, 0), (&y, rows, 0), ntok - 1)
                .is_err()
        );
        assert!(
            k10.gemm(&s, &dq, (0, rows), (&xd, k, 0), (&y, rows, 0), ntok + 1)
                .is_err()
        );
        assert!(
            k10.gemm(&s, &dq, (0, rows), (&xd, k, 0), (&xd, rows, 0), 1)
                .is_err()
        );
    }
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
            let bi = f32_to_bf16(noise.uniform(0.02) - 0.1);
            u32::from(sc) | u32::from(bi) << 16
        })
        .collect();
    LowBitBank6::upload(ctx, k6, s, bits_, (experts, rows, k), &qw, &sb).unwrap()
}

/// Drawn routes for `n` tokens: `top_k` distinct experts each, a narrow
/// range half the time (so experts repeat, past 32 entries for some).
fn routes(noise: &mut Noise, n: usize, top_k: usize, experts: usize) -> Vec<u32> {
    let mut idx = Vec::new();
    for _ in 0..n {
        let mut picked: Vec<u32> = Vec::new();
        while picked.len() < top_k {
            let span = if noise.next_u64().is_multiple_of(2) {
                12
            } else {
                experts
            };
            let e = (noise.next_u64() % span as u64) as u32;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        idx.extend(picked);
    }
    idx
}

/// The tensor-core experts against Phase 6's grouped GEMMs at the real
/// shape (2,304 hidden, 1,152 expert rows, 128 experts, top 8), q3 and q2,
/// for 1, 3, 37 and 256 tokens of drawn routes (experts with no entries,
/// with fewer than 8 and with past 32): the gate-and-up activations, and
/// the down rows times the route weight from the same activations, each
/// within the f16 rounding of every weight and input; and the refusals.
#[test]
fn tc_experts_match_the_phase6_experts() {
    let Some((ctx, s)) = device() else {
        return;
    };
    {
        let k6 = Inkling2P6Kernels::load(&ctx).unwrap();
        let kp = Inkling2P6pKernels::load(&ctx).unwrap();
        let k10 = Inkling2P10Kernels::load(&ctx).unwrap();
        let mut noise = Noise(0x0010_0002);
        let (gate_cap, up_cap) = (4.0_f32, 25.0_f32);
        // The real shape, and the small test model's (two and four 128-groups).
        for (experts, top_k, h, f) in [(128, 8, 2304, 1152), (16, 4, 512, 256)] {
            for bits_ in [LowBits::Q3, LowBits::Q2] {
                let w13 = bank(&ctx, &k6, &s, &mut noise, bits_, (experts, 2 * f, h));
                let w2 = bank(&ctx, &k6, &s, &mut noise, bits_, (experts, h, f));
                for n in [1, 3, 37, 256] {
                    let entries = n * top_k;
                    let idx = routes(&mut noise, n, top_k, experts);
                    let idx_d = DeviceSlice::upload(&ctx, &idx).unwrap();
                    let wts: Vec<f32> = (0..entries).map(|_| 0.5 + noise.uniform(0.4)).collect();
                    let wts_d = DeviceSlice::upload(&ctx, &wts).unwrap();
                    let offs = DeviceSlice::<u32>::zeroed(&ctx, experts + 1).unwrap();
                    let list = DeviceSlice::<u32>::zeroed(&ctx, entries).unwrap();
                    kp.bucket(&s, &idx_d, entries, experts, (&offs, &list))
                        .unwrap();
                    let x = DeviceSlice::upload(&ctx, &noise.vec(n * h, 2.0)).unwrap();
                    let act_want = DeviceSlice::<f32>::zeroed(&ctx, entries * f).unwrap();
                    let act_got = DeviceSlice::<f32>::zeroed(&ctx, entries * f).unwrap();
                    let caps = (top_k, gate_cap, up_cap);
                    kp.w13_gemm(&s, &w13, (&offs, &list), &x, &act_want, caps, n)
                        .unwrap();
                    k10.w13_gemm(&s, &w13, (&offs, &list), &x, &act_got, caps, n)
                        .unwrap();
                    let (a_want, a_got) =
                        (act_want.read_on(&s).unwrap(), act_got.read_on(&s).unwrap());
                    let (worst, cos) = closeness(&a_got, &a_want);
                    eprintln!(
                        "w13_tc {bits_:?} {h}x{f}, {n} tokens: worst/rms {worst:e}, cosine {cos}"
                    );
                    assert!(worst < 2e-2, "w13 {bits_:?} {n}: {worst:e}");
                    assert!(cos > 0.99999, "w13 {bits_:?} {n}: {cos}");
                    let out_want = DeviceSlice::<f32>::zeroed(&ctx, entries * h).unwrap();
                    let out_got = DeviceSlice::<f32>::zeroed(&ctx, entries * h).unwrap();
                    kp.w2_gemm(
                        &s,
                        &w2,
                        (&offs, &list),
                        &wts_d,
                        &act_want,
                        &out_want,
                        entries,
                    )
                    .unwrap();
                    k10.w2_gemm(
                        &s,
                        &w2,
                        (&offs, &list),
                        &wts_d,
                        &act_want,
                        &out_got,
                        entries,
                    )
                    .unwrap();
                    let (o_want, o_got) =
                        (out_want.read_on(&s).unwrap(), out_got.read_on(&s).unwrap());
                    let (worst, cos) = closeness(&o_got, &o_want);
                    eprintln!(
                        "w2_tc {bits_:?} {h}x{f}, {n} tokens: worst/rms {worst:e}, cosine {cos}"
                    );
                    assert!(worst < 4e-3, "w2 {bits_:?} {n}: {worst:e}");
                    assert!(cos > 0.99999, "w2 {bits_:?} {n}: {cos}");
                }
                // Operands past their buffers: refused.
                let offs = DeviceSlice::<u32>::zeroed(&ctx, experts + 1).unwrap();
                let list = DeviceSlice::<u32>::zeroed(&ctx, 8).unwrap();
                let x = DeviceSlice::<f32>::zeroed(&ctx, h).unwrap();
                let act = DeviceSlice::<f32>::zeroed(&ctx, 8 * f).unwrap();
                let caps = (top_k, gate_cap, up_cap);
                assert!(
                    k10.w13_gemm(&s, &w13, (&offs, &list), &x, &act, caps, 2)
                        .is_err()
                );
                assert!(
                    k10.w13_gemm(&s, &w13, (&offs, &list), &x, &x, caps, 1)
                        .is_err()
                );
                let wts = DeviceSlice::<f32>::zeroed(&ctx, 8).unwrap();
                let out = DeviceSlice::<f32>::zeroed(&ctx, 8 * h).unwrap();
                assert!(
                    k10.w2_gemm(&s, &w2, (&offs, &list), &wts, &act, &out, 9)
                        .is_err()
                );
                assert!(
                    k10.w2_gemm(&s, &w2, (&offs, &list), &wts, &act, &act, 8)
                        .is_err()
                );
            }
        }
    }
}

/// The tensor-core prefill attention (and its merge) against Phase 6's f32
/// prefill attention over the same cache, queries, relative tables, sinks
/// and gates: q4 global caches and `q8_0` sliding-window rings, a batch at
/// the start, mid-sequence and past a ring's wrap, whole and partial token
/// blocks, a relative table shorter and longer than the batch, one split and
/// several; within the f16 rounding of every key, value, query and
/// probability; and the refusals.
#[test]
fn tc_attention_matches_the_phase6_attention() {
    let Some((ctx, s)) = device() else {
        return;
    };
    {
        let kp = Inkling2P6pKernels::load(&ctx).unwrap();
        let k10 = Inkling2P10Kernels::load(&ctx).unwrap();
        let mut noise = Noise(0x0010_0003);
        let (heads, kvh) = (24, 8);
        let qw = heads * 128;
        let cursor = DecodeCursor::new(&ctx).unwrap();
        let parts =
            DeviceSlice::<f32>::zeroed(&ctx, attn_parts_len(256, heads, 8).unwrap()).unwrap();
        // (heads, kv heads, q4, window, p0, n, distances, splits): the real
        // model's group of 3, then the small test model's (group 2, a window of 4,
        // a ring of window + 5, steps of 5).
        for (heads, kvh, q4, window, p0, n, distances, splits) in [
            (heads, kvh, true, 0, 0, 256, SPAN, 8),
            (heads, kvh, true, 0, 5000, 256, SPAN, 8),
            (heads, kvh, true, 0, 3001, 37, SPAN, 8),
            (heads, kvh, true, 0, 700, 77, 40, 3),
            (heads, kvh, true, 0, 1500, 16, SPAN, 1),
            (heads, kvh, false, SPAN, 3000, 256, SPAN, 2),
            (heads, kvh, false, 64, 500, 100, 40, 2),
            (heads, kvh, false, 0, 100, 5, SPAN, 8),
            (4, 2, false, 4, 0, 5, 8, 2),
            (4, 2, false, 4, 5, 5, 8, 2),
            (4, 2, false, 4, 10, 3, 8, 2),
            (4, 2, true, 0, 0, 5, 8, 8),
            (4, 2, true, 0, 5, 5, 8, 8),
            (4, 2, true, 0, 10, 3, 8, 8),
        ] {
            let qw = heads * 128;
            let capacity = if window == 0 { p0 + n + 3 } else { window + n };
            let c4 = Q4KvCache::zeroed(&ctx, kvh, capacity).unwrap();
            let c8 = Q8KvCache::zeroed(&ctx, kvh, capacity).unwrap();
            let cache = if q4 { KvRef::Q4(&c4) } else { KvRef::Q8(&c8) };
            // every position up to the batch's last, in chunks the cache holds.
            let mut at = 0;
            while at < p0 + n {
                let m = (p0 + n - at).min(256).min(capacity);
                let k = DeviceSlice::upload(&ctx, &noise.vec(m * kvh * 128, 1.5)).unwrap();
                let v = DeviceSlice::upload(&ctx, &noise.vec(m * kvh * 128, 1.0)).unwrap();
                cursor.set(at).unwrap();
                kp.kv_append_tok(&s, &k, &v, cache, &cursor, m).unwrap();
                at += m;
            }
            cursor.set(p0).unwrap();
            let q = DeviceSlice::upload(&ctx, &noise.vec(n * qw, 2.0)).unwrap();
            let rel = DeviceSlice::upload(&ctx, &noise.vec(n * heads * distances, 1.0)).unwrap();
            let sink = DeviceSlice::upload(&ctx, &noise.vec(n * heads, 2.0)).unwrap();
            let (gate_ts, gate_off) = (qw + 8, 4);
            let gate = DeviceSlice::upload(&ctx, &noise.vec(n * gate_ts, 2.0)).unwrap();
            let cs = CursorAttention {
                heads,
                kv_heads: kvh,
                capacity,
                distances,
                scale: (1.0 / 128.0_f64.sqrt()) as f32,
                window,
            };
            let want = DeviceSlice::<f32>::zeroed(&ctx, n * qw).unwrap();
            let got = DeviceSlice::<f32>::zeroed(&ctx, n * qw).unwrap();
            let g = (&gate, gate_ts, gate_off);
            kp.attn_prefill(&s, &q, cache, (&rel, &sink), g, &want, cs, &cursor, n)
                .unwrap();
            k10.attn_prefill(
                &s,
                &q,
                cache,
                (&rel, &sink),
                g,
                &got,
                cs,
                (&cursor, n, splits),
                &parts,
            )
            .unwrap();
            let (want, got) = (want.read_on(&s).unwrap(), got.read_on(&s).unwrap());
            assert!(got.iter().all(|v| v.is_finite()));
            let (worst, cos) = closeness(&got, &want);
            eprintln!(
                "attn_tc {heads}/{kvh} q4 {q4}, window {window}, at {p0}, {n} tokens, distances {distances}, {splits} splits: worst/rms {worst:e}, cosine {cos}"
            );
            assert!(worst < 2e-2, "{worst:e}");
            assert!(cos > 0.99999, "{cos}");
        }
        // A group past 4, no splits, out aliasing the partials, the partials
        // aliasing q, out aliasing q, partials one float short: refused.
        let c4 = Q4KvCache::zeroed(&ctx, 4, 64).unwrap();
        let cs = CursorAttention {
            heads: 24,
            kv_heads: 4,
            capacity: 64,
            distances: 8,
            scale: 0.1,
            window: 0,
        };
        let q = DeviceSlice::<f32>::zeroed(&ctx, 8 * qw).unwrap();
        let rel = DeviceSlice::<f32>::zeroed(&ctx, 8 * heads * 8).unwrap();
        let sink = DeviceSlice::<f32>::zeroed(&ctx, 8 * heads).unwrap();
        let out = DeviceSlice::<f32>::zeroed(&ctx, 8 * qw).unwrap();
        let g = (&q, qw, 0);
        assert!(
            k10.attn_prefill(
                &s,
                &q,
                KvRef::Q4(&c4),
                (&rel, &sink),
                g,
                &out,
                cs,
                (&cursor, 8, 1),
                &parts
            )
            .is_err()
        );
        let c4 = Q4KvCache::zeroed(&ctx, 8, 64).unwrap();
        let cs = CursorAttention { kv_heads: 8, ..cs };
        let ok = k10.attn_prefill(
            &s,
            &q,
            KvRef::Q4(&c4),
            (&rel, &sink),
            g,
            &out,
            cs,
            (&cursor, 8, 1),
            &parts,
        );
        assert!(ok.is_ok());
        assert!(
            k10.attn_prefill(
                &s,
                &q,
                KvRef::Q4(&c4),
                (&rel, &sink),
                g,
                &out,
                cs,
                (&cursor, 8, 0),
                &parts
            )
            .is_err()
        );
        assert!(
            k10.attn_prefill(
                &s,
                &q,
                KvRef::Q4(&c4),
                (&rel, &sink),
                g,
                &parts,
                cs,
                (&cursor, 8, 1),
                &parts
            )
            .is_err()
        );
        assert!(
            k10.attn_prefill(
                &s,
                &q,
                KvRef::Q4(&c4),
                (&rel, &sink),
                g,
                &out,
                cs,
                (&cursor, 8, 1),
                &q
            )
            .is_err()
        );
        assert!(
            k10.attn_prefill(
                &s,
                &q,
                KvRef::Q4(&c4),
                (&rel, &sink),
                g,
                &q,
                cs,
                (&cursor, 8, 1),
                &parts
            )
            .is_err()
        );
        let small =
            DeviceSlice::<f32>::zeroed(&ctx, attn_parts_len(8, heads, 1).unwrap() - 1).unwrap();
        assert!(
            k10.attn_prefill(
                &s,
                &q,
                KvRef::Q4(&c4),
                (&rel, &sink),
                g,
                &out,
                cs,
                (&cursor, 8, 1),
                &small
            )
            .is_err()
        );
    }
}

/// The verification attention's stage one (a block a KV head, split and
/// [`super::TOK_ROWS`] rows) against Phase 7's (a block a query head, split and row): every
/// piece's maximum, sum and 128 partial sums bit for bit, and the gated
/// merges of the two bit for bit, for 1 to 8 rows at one length (zstep 0)
/// and at causal lengths (zstep 1), over q4 global caches and `q8_0`
/// sliding-window rings (wrapped), groups of 1, 3 and 4 query heads, one
/// split and several (pieces empty for some rows), relative tables shorter
/// and longer than the attended range; and the refusals.
#[test]
fn tok10_attention_is_phase7s_bit_for_bit() {
    let Some((ctx, s)) = device() else {
        return;
    };
    {
        let kp = Inkling2P6pKernels::load(&ctx).unwrap();
        let k7 = Inkling2P7Kernels::load(&ctx).unwrap();
        let k10 = Inkling2P10Kernels::load(&ctx).unwrap();
        let mut noise = Noise(0x0010_0010);
        let cursor = DecodeCursor::new(&ctx).unwrap();
        // (q4, heads, kv heads, window, length, distances, splits)
        for (q4, heads, kvh, window, total, distances, splits) in [
            (true, 24, 8, 0, 3001, SPAN, 8),
            (true, 24, 8, 0, 37, SPAN, 8),
            (true, 32, 8, 0, 700, 40, 3),
            (true, 8, 8, 0, 129, 64, 1),
            (false, 24, 8, SPAN, 2900, SPAN, 2),
            (false, 24, 8, 64, 500, 40, 4),
            (false, 12, 4, 0, 11, 16, 8),
        ] {
            let qw = heads * 128;
            let capacity = if window == 0 { total + 8 } else { window + 8 };
            let c4 = Q4KvCache::zeroed(&ctx, kvh, capacity).unwrap();
            let c8 = Q8KvCache::zeroed(&ctx, kvh, capacity).unwrap();
            let cache = if q4 { KvRef::Q4(&c4) } else { KvRef::Q8(&c8) };
            let mut at = 0;
            while at < total + 7 {
                let m = (total + 7 - at).min(256).min(capacity);
                let k = DeviceSlice::upload(&ctx, &noise.vec(m * kvh * 128, 1.5)).unwrap();
                let v = DeviceSlice::upload(&ctx, &noise.vec(m * kvh * 128, 1.0)).unwrap();
                cursor.set(at).unwrap();
                kp.kv_append_tok(&s, &k, &v, cache, &cursor, m).unwrap();
                at += m;
            }
            let cs = CursorAttention {
                heads,
                kv_heads: kvh,
                capacity,
                distances,
                scale: (1.0 / 128.0_f64.sqrt()) as f32,
                window,
            };
            let (gate_ts, gate_off) = (qw + 8, 4);
            for n in 1..=8 {
                let q = DeviceSlice::upload(&ctx, &noise.vec(n * qw, 2.0)).unwrap();
                let rel_ts = heads * distances + 3;
                let rel = DeviceSlice::upload(&ctx, &noise.vec(n * rel_ts, 1.0)).unwrap();
                let sink = DeviceSlice::upload(&ctx, &noise.vec(n * heads, 2.0)).unwrap();
                let gate = DeviceSlice::upload(&ctx, &noise.vec(n * gate_ts, 2.0)).unwrap();
                for zstep in [0_u32, 1] {
                    cursor.set(total - 1).unwrap();
                    let want = BatchSplit::new(&ctx, 8, heads, splits).unwrap();
                    let got = BatchSplit::new(&ctx, 8, heads, splits).unwrap();
                    k7.attn_tok(
                        &s,
                        (&q, qw),
                        cache,
                        (&rel, rel_ts),
                        &want,
                        cs,
                        (&cursor, n, zstep),
                    )
                    .unwrap();
                    k10.attn_tok(
                        &s,
                        (&q, qw),
                        cache,
                        (&rel, rel_ts),
                        &got,
                        cs,
                        (&cursor, n, zstep),
                    )
                    .unwrap();
                    let (_, _, wm, wl, wa) = want.buffers();
                    let (_, _, gm, gl, ga) = got.buffers();
                    for (what, w, g) in [("m", wm, gm), ("l", wl, gl), ("acc", wa, ga)] {
                        let (w, g) = (w.read_on(&s).unwrap(), g.read_on(&s).unwrap());
                        let diff = w
                            .iter()
                            .zip(&g)
                            .position(|(a, b)| a.to_bits() != b.to_bits());
                        assert!(
                            diff.is_none(),
                            "{what} at {diff:?}: q4 {q4}, heads {heads}/{kvh}, window {window}, length {total}, {n} rows, zstep {zstep}, {splits} splits"
                        );
                    }
                    let ow = DeviceSlice::<f32>::zeroed(&ctx, n * qw).unwrap();
                    let og = DeviceSlice::<f32>::zeroed(&ctx, n * qw).unwrap();
                    k7.merge_gate_tok(&s, &want, &sink, (&gate, gate_ts, gate_off), &ow, n)
                        .unwrap();
                    k7.merge_gate_tok(&s, &got, &sink, (&gate, gate_ts, gate_off), &og, n)
                        .unwrap();
                    let (ow, og) = (ow.read_on(&s).unwrap(), og.read_on(&s).unwrap());
                    assert!(ow.iter().all(|v| v.is_finite()));
                    assert!(ow.iter().zip(&og).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
            eprintln!(
                "tok10 q4 {q4}, heads {heads}/{kvh}, window {window}, length {total}, distances {distances}, {splits} splits: rows 1-8, zstep 0 and 1 bit for bit"
            );
        }
        // A group past 4, more rows than the split holds, nine rows, a
        // split of other heads, a window past the capacity: refused.
        let c4 = Q4KvCache::zeroed(&ctx, 4, 64).unwrap();
        let heads = 24;
        let qw = heads * 128;
        let cs = CursorAttention {
            heads,
            kv_heads: 4,
            capacity: 64,
            distances: 8,
            scale: 0.1,
            window: 0,
        };
        let q = DeviceSlice::<f32>::zeroed(&ctx, 9 * qw).unwrap();
        let rel = DeviceSlice::<f32>::zeroed(&ctx, 9 * heads * 8).unwrap();
        let split = BatchSplit::new(&ctx, 8, heads, 4).unwrap();
        let r = (&rel, heads * 8);
        let go = |cache: KvRef<'_>, split: &BatchSplit, cs: CursorAttention, n: usize| {
            k10.attn_tok(&s, (&q, qw), cache, r, split, cs, (&cursor, n, 1))
        };
        assert!(go(KvRef::Q4(&c4), &split, cs, 8).is_err());
        let c4 = Q4KvCache::zeroed(&ctx, 8, 64).unwrap();
        let cs = CursorAttention { kv_heads: 8, ..cs };
        assert!(go(KvRef::Q4(&c4), &split, cs, 8).is_ok());
        assert!(go(KvRef::Q4(&c4), &split, cs, 9).is_err());
        assert!(go(KvRef::Q4(&c4), &split, cs, 0).is_err());
        let few = BatchSplit::new(&ctx, 4, heads, 4).unwrap();
        assert!(go(KvRef::Q4(&c4), &few, cs, 5).is_err());
        let other = BatchSplit::new(&ctx, 8, heads / 2, 4).unwrap();
        assert!(go(KvRef::Q4(&c4), &other, cs, 8).is_err());
        assert!(
            go(
                KvRef::Q4(&c4),
                &split,
                CursorAttention { window: 65, ..cs },
                8
            )
            .is_err()
        );
        s.synchronize().unwrap();
    }
}
