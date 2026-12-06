//! The Phase 9 kernels on the device: the module's form (its entries, ISA,
//! target, the base-2 exponential its only approximate instruction, single
//! returns, the Phase 8 text untouched); the batched GEMVs bit for bit Phase
//! 7's `gemv3b` (itself the decode GEMV bit for bit) for the affine `q8` and BF16
//! matrices at every token count, at the real widths and at each kernel's
//! widest, over three input segments, and their refusals; and the layer
//! inputs bit for bit Phase 6's. Skips on a host without CUDA.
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
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    reason = "test fixtures over small constant shapes"
)]

use super::engine::Noise;
use super::{
    BatchParts, Bf16Matrix, DeviceSlice, GateOperands, GgmlKHostMatrix, GgmlKMatrix, GgufFile,
    INKLING2_P8_PTX, INKLING2_P9_PTX, Inkling2P6Kernels, Inkling2P6pKernels, Inkling2P7Kernels,
    Inkling2P8Kernels, Inkling2P9Kernels, InputStage, KQ_BLOCK, KQuant, LowBitBank6, LowBits,
    MAX_MIX_SOURCES, P9_ENTRIES, ProjRef, Q8HostMatrix, Q8Matrix, RESIDUAL_EPSILON, RowList,
    Segments, f16_to_f32, f32_to_bf16, lanes_copy_len, topk9_scratch_len,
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

/// The module's form: its entries, ISA 7.8 for `sm_80`, the base-2
/// exponential its only approximate instruction, one `ret` an entry; and the
/// Phase 8 text exactly as the speculative commits left it.
#[test]
fn p9_ptx_is_isa_7_8_sm_80_with_only_ex2_approx() {
    let text = INKLING2_P9_PTX.text();
    assert!(text.contains("\n.version 7.8\n.target sm_80\n.address_size 64\n"));
    assert_eq!(text.matches(".visible .entry ").count(), P9_ENTRIES.len());
    assert_eq!(text.matches("\tret;").count(), P9_ENTRIES.len());
    assert!(!text.contains("\texit;"));
    for e in &P9_ENTRIES {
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
    let p8 = INKLING2_P8_PTX.text();
    assert_eq!(p8.len(), 245_382);
    assert_eq!(
        hex(&crate::sha256::sha256(p8.as_bytes())),
        "9fb522c4f08ba1b24190fda4d014efe626a7c07b3db46939a606c06055c49d1e"
    );
}

/// Every batched GEMV bit for bit `gemv3b`: BF16 at the real widths (2,304
/// and 3,072) and at 2,560 and 3,008 (each kernel's), `q8` at the widths it
/// takes (past 2,560 to 3,072), rows odd and even, one segment and three
/// (each its own input offset), every token count; and the refusals.
#[test]
fn gemv9_is_gemv3b_bit_for_bit() {
    let Some((ctx, s)) = device() else {
        return;
    };
    let k7 = Inkling2P7Kernels::load(&ctx).unwrap();
    let k9 = Inkling2P9Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0009_0001);
    for (rows, k, three) in [
        (2310, 2304, true),
        (129, 2304, true),
        (2304, 3072, false),
        (130, 3072, true),
        (130, 2560, true),
        (66, 3008, false),
    ] {
        let w = noise.dense(rows, k, 3.0);
        let q8 = Q8Matrix::upload(&ctx, &Q8HostMatrix::quantize(rows, k, &w).unwrap()).unwrap();
        let bits: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
        let bf = Bf16Matrix::upload(&ctx, rows, k, &bits).unwrap();
        let (seg, x_ts) = if three {
            let e0 = (rows / 3) & !1;
            let e1 = (2 * rows / 3) & !1;
            (
                Segments {
                    ends: [e0, e1],
                    offsets: [0, k + 4, 2 * k + 8],
                },
                3 * k + 12,
            )
        } else {
            (Segments::one(), k + 4)
        };
        let x = DeviceSlice::upload(&ctx, &noise.vec(8 * x_ts, 2.0)).unwrap();
        let y_ts = rows + 3;
        let (ya, yb) = (
            DeviceSlice::<f32>::zeroed(&ctx, 8 * y_ts + 5).unwrap(),
            DeviceSlice::<f32>::zeroed(&ctx, 8 * y_ts + 5).unwrap(),
        );
        let xl = DeviceSlice::<f32>::zeroed(&ctx, 8 * 3 * (k + k / 16)).unwrap();
        for (m, fmt) in [(ProjRef::Q8(&q8), "q8"), (ProjRef::Bf16(&bf), "bf16")] {
            // q8 matrices of five steps or fewer stay on gemv3b.
            assert_eq!(
                Inkling2P9Kernels::takes(m),
                fmt == "bf16" || k > 2560,
                "{fmt} k {k}"
            );
            if !Inkling2P9Kernels::takes(m) {
                continue;
            }
            for n in 1..=8 {
                k7.gemv3b(&s, m, (&x, x_ts), seg, (&ya, y_ts, 2), n)
                    .unwrap();
                if fmt == "q8" {
                    let lc = k9.x_lanes(&s, (&x, x_ts), seg.offsets, k, &xl, n).unwrap();
                    k9.gemv9_lanes(&s, m, &lc, seg.ends, (&yb, y_ts, 2), n)
                        .unwrap();
                    // A BF16 call refuses a q8 matrix, and a copy of fewer
                    // tokens refuses more.
                    assert!(k9.gemv9(&s, m, (&x, x_ts), seg, (&yb, y_ts, 2), n).is_err());
                    if n < 8 {
                        assert!(
                            k9.gemv9_lanes(&s, m, &lc, seg.ends, (&yb, y_ts, 2), n + 1)
                                .is_err()
                        );
                    }
                } else {
                    k9.gemv9(&s, m, (&x, x_ts), seg, (&yb, y_ts, 2), n).unwrap();
                }
                let (a, b) = (ya.read_on(&s).unwrap(), yb.read_on(&s).unwrap());
                for (i, (p, q)) in a.iter().zip(&b).enumerate() {
                    assert_eq!(
                        p.to_bits(),
                        q.to_bits(),
                        "{fmt} rows {rows} k {k} n {n}: index {i}"
                    );
                }
            }
        }
    }
    // A q8 lanes GEMV refuses a BF16 matrix.
    {
        let (rows, k) = (64, 3072);
        let w = noise.dense(rows, k, 1.0);
        let bits: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
        let bfm = Bf16Matrix::upload(&ctx, rows, k, &bits).unwrap();
        let x = DeviceSlice::upload(&ctx, &noise.vec(k, 1.0)).unwrap();
        let xl = DeviceSlice::<f32>::zeroed(&ctx, 8 * 3 * k).unwrap();
        let y = DeviceSlice::<f32>::zeroed(&ctx, rows).unwrap();
        let lc = k9.x_lanes(&s, (&x, k), [0; 3], k, &xl, 1).unwrap();
        assert!(
            k9.gemv9_lanes(&s, ProjRef::Bf16(&bfm), &lc, [rows; 2], (&y, rows, 0), 1)
                .is_err()
        );
    }
    // Refused: a matrix wider than the widest kernel, no tokens and nine, an
    // odd segment end, y past its buffer, y aliasing x.
    let (rows, k) = (64, 3136);
    let w = noise.dense(rows, k, 1.0);
    let wide = Q8Matrix::upload(&ctx, &Q8HostMatrix::quantize(rows, k, &w).unwrap()).unwrap();
    let x = DeviceSlice::upload(&ctx, &noise.vec(8 * k, 1.0)).unwrap();
    let y = DeviceSlice::<f32>::zeroed(&ctx, 8 * rows).unwrap();
    assert!(!Inkling2P9Kernels::takes(ProjRef::Q8(&wide)));
    let xl = DeviceSlice::<f32>::zeroed(&ctx, 8 * 3 * (k + k / 16)).unwrap();
    let lc = k9.x_lanes(&s, (&x, k), [0; 3], k, &xl, 1).unwrap();
    assert!(
        k9.gemv9_lanes(&s, ProjRef::Q8(&wide), &lc, [rows; 2], (&y, rows, 0), 1)
            .is_err()
    );
    // The copy refuses k not a multiple of 64, a stride or offset not a
    // multiple of 4 (its 16-byte loads), an aliased or short copy.
    assert!(k9.x_lanes(&s, (&x, k), [0; 3], 100, &xl, 1).is_err());
    assert!(k9.x_lanes(&s, (&x, k - 2), [0; 3], 64, &xl, 2).is_err());
    assert!(k9.x_lanes(&s, (&x, k), [0, 2, 4], 64, &xl, 1).is_err());
    assert!(k9.x_lanes(&s, (&x, k), [0; 3], k, &x, 1).is_err());
    let short = DeviceSlice::<f32>::zeroed(&ctx, k).unwrap();
    assert!(k9.x_lanes(&s, (&x, k), [0; 3], k, &short, 2).is_err());
    let (rows, k) = (64, 2304);
    let w = noise.dense(rows, k, 1.0);
    let bits: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
    let bfm = Bf16Matrix::upload(&ctx, rows, k, &bits).unwrap();
    let m = ProjRef::Bf16(&bfm);
    for n in [0, 9] {
        assert!(
            k9.gemv9(&s, m, (&x, k), Segments::one(), (&y, rows, 0), n)
                .is_err()
        );
    }
    let odd = Segments {
        ends: [31, 40],
        offsets: [0, 0, 0],
    };
    assert!(k9.gemv9(&s, m, (&x, k), odd, (&y, rows, 0), 1).is_err());
    assert!(
        k9.gemv9(&s, m, (&x, k), Segments::one(), (&y, rows, 1), 8)
            .is_err()
    );
    assert!(
        k9.gemv9(&s, m, (&x, k), Segments::one(), (&x, rows, 0), 1)
            .is_err()
    );
}

/// Phase 9's head bit for bit Phase 7's `head_b` (itself the decode head
/// bit for bit): every token count 1 to 8 in one launch, soft-capped and
/// not, past 640 blocks of rows and below, at the head's width and a narrow
/// one; each logit, each first-stage part and the final argmax; x read from
/// rows at an offset of their buffer (the drafter's rows 1 to n); and the
/// refusals.
#[test]
fn head9_is_head_b_bit_for_bit() {
    let Some((ctx, s)) = device() else {
        return;
    };
    let k7 = Inkling2P7Kernels::load(&ctx).unwrap();
    let k9 = Inkling2P9Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0009_0009);
    for (rows, k) in [(12_011, 2304), (999, 576)] {
        let w = noise.dense(rows, k, 3.0);
        let q8 = Q8Matrix::upload(&ctx, &Q8HostMatrix::quantize(rows, k, &w).unwrap()).unwrap();
        let head = ProjRef::Q8(&q8);
        let x_ts = k + 4;
        // Token t's row at (t + 1) x_ts: the copy reads an offset.
        let x = DeviceSlice::upload(&ctx, &noise.vec(9 * x_ts, 2.0)).unwrap();
        let l_ts = rows + 5;
        let (la, lb) = (
            DeviceSlice::<f32>::zeroed(&ctx, 8 * l_ts).unwrap(),
            DeviceSlice::<f32>::zeroed(&ctx, 8 * l_ts).unwrap(),
        );
        let (pa, pb) = (
            BatchParts::new(&ctx, rows, 8, 8).unwrap(),
            BatchParts::new(&ctx, rows, 8, 8).unwrap(),
        );
        let xl = DeviceSlice::<f32>::zeroed(&ctx, 8 * lanes_copy_len(k, 1)).unwrap();
        let best = |p: &BatchParts, n: usize| {
            let (id, lg) = (
                DeviceSlice::<u32>::zeroed(&ctx, 8).unwrap(),
                DeviceSlice::<f32>::zeroed(&ctx, 8).unwrap(),
            );
            k7.argmax_tok(&s, p, (&id, &lg), n).unwrap();
            (
                id.read_on(&s).unwrap()[..n].to_vec(),
                bits(&lg.read_on(&s).unwrap()[..n]),
            )
        };
        for cap in [0.0_f32, 30.0] {
            for n in 1..=8 {
                // Phase 7's head of the rows at x_ts, x_ts + x_ts, ...: its x
                // at an offset of one row.
                let sub =
                    DeviceSlice::upload(&ctx, &x.read_on(&s).unwrap()[x_ts..9 * x_ts]).unwrap();
                k7.head_b(&s, head, (&sub, x_ts), (&la, l_ts), &pa, n, cap)
                    .unwrap();
                let lc = k9.x_lanes(&s, (&x, x_ts), [x_ts; 3], k, &xl, n).unwrap();
                k9.head9(&s, head, &lc, (&lb, l_ts), (&pb, n), cap).unwrap();
                let (a, b) = (la.read_on(&s).unwrap(), lb.read_on(&s).unwrap());
                for t in 0..n {
                    for r in 0..rows {
                        let i = t * l_ts + r;
                        assert_eq!(
                            a[i].to_bits(),
                            b[i].to_bits(),
                            "rows {rows} k {k} cap {cap} n {n}: token {t}, row {r}"
                        );
                    }
                }
                let ((va, ia), (vb, ib)) = (pa.slices(), pb.slices());
                let per = pa.per_token() as usize * n;
                assert_eq!(
                    bits(&va.read_on(&s).unwrap()[..per]),
                    bits(&vb.read_on(&s).unwrap()[..per])
                );
                assert_eq!(
                    ia.read_on(&s).unwrap()[..per],
                    ib.read_on(&s).unwrap()[..per]
                );
                assert_eq!(best(&pa, n), best(&pb, n), "rows {rows} cap {cap} n {n}");
            }
        }
        // Refused: a copy of fewer tokens, of three segments or of another
        // width, parts of another head or of fewer tokens, logits past their
        // buffer or aliasing the copy, a BF16 head, no tokens and nine.
        let lc2 = k9.x_lanes(&s, (&x, x_ts), [0; 3], k, &xl, 2).unwrap();
        assert!(
            k9.head9(&s, head, &lc2, (&lb, l_ts), (&pb, 3), 0.0)
                .is_err()
        );
        let xl3 = DeviceSlice::<f32>::zeroed(&ctx, 8 * lanes_copy_len(k, 3)).unwrap();
        let lc3 = k9.x_lanes(&s, (&x, x_ts), [0, 4, 8], k, &xl3, 1).unwrap();
        assert!(
            k9.head9(&s, head, &lc3, (&lb, l_ts), (&pb, 1), 0.0)
                .is_err()
        );
        let lc1 = k9.x_lanes(&s, (&x, x_ts), [0; 3], k - 64, &xl, 1).unwrap();
        assert!(
            k9.head9(&s, head, &lc1, (&lb, l_ts), (&pb, 1), 0.0)
                .is_err()
        );
        let lc8 = k9.x_lanes(&s, (&x, x_ts), [0; 3], k, &xl, 8).unwrap();
        let other = BatchParts::new(&ctx, 800, 8, 8).unwrap();
        assert!(
            k9.head9(&s, head, &lc8, (&lb, l_ts), (&other, 1), 0.0)
                .is_err()
        );
        let few = BatchParts::new(&ctx, rows, 8, 2).unwrap();
        assert!(
            k9.head9(&s, head, &lc8, (&lb, l_ts), (&few, 3), 0.0)
                .is_err()
        );
        assert!(
            k9.head9(&s, head, &lc8, (&lb, l_ts + 1), (&pb, 8), 0.0)
                .is_err()
        );
        assert!(
            k9.head9(&s, head, &lc8, (&xl, l_ts), (&pb, 1), 0.0)
                .is_err()
        );
        for n in [0, 9] {
            assert!(
                k9.head9(&s, head, &lc8, (&lb, l_ts), (&pb, n), 0.0)
                    .is_err()
            );
        }
        let bits16: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
        let bf = Bf16Matrix::upload(&ctx, rows, k, &bits16).unwrap();
        assert!(
            k9.head9(&s, ProjRef::Bf16(&bf), &lc8, (&lb, l_ts), (&pb, 1), 0.0)
                .is_err()
        );
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A token's arena of `ROWS` rows, the mixes' source rows drawn over it.
const ROWS: usize = 24;

/// Phase 9's layer inputs bit for bit Phase 6's (`input_stage_tok_f32`,
/// and `gate_mix_tok_f32` under the gated input's other three launches):
/// each output and each gated scratch row, mixes of 0 to 64 sources (every
/// load batch's edges), widths 512, 2,304 and 4,096, one to eight tokens,
/// one and three blocks.
#[test]
fn input_stages_are_phase_6s_bit_for_bit() {
    let Some((ctx, s)) = device() else {
        return;
    };
    let kp = Inkling2P6pKernels::load(&ctx).unwrap();
    let k9 = Inkling2P9Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0009_0003);
    let up = |v: &[f32]| DeviceSlice::upload(&ctx, v).unwrap();
    let rank = 64;
    // hidden widths up to the input stage's (INPUT_MAX_HIDDEN)
    for h in [512_usize, 2304, 4096] {
        let n = 8;
        let ts = ROWS * h;
        let arena = up(&noise.vec(n * ts, 2.0));
        let list: Vec<u32> = (0..2 * MAX_MIX_SOURCES)
            .map(|_| (noise.next_u64() % ROWS as u64) as u32)
            .collect();
        let rows = RowList::upload(&ctx, &list).unwrap();
        let queries = up(&noise.vec(3 * h, 1.0));
        let msgq = up(&noise.vec(4 * h, 1.0));
        let norm: Vec<f32> = noise.vec(3 * h, 0.2).iter().map(|v| 1.0 + v).collect();
        let norm = up(&norm);
        let gates = 4;
        let bf = |noise: &mut Noise, len: usize, scale: f32| {
            let v: Vec<u16> = noise
                .vec(len, scale)
                .iter()
                .map(|&v| f32_to_bf16(v))
                .collect();
            DeviceSlice::upload(&ctx, &v).unwrap()
        };
        let down = bf(&mut noise, gates * rank * 2 * h, 0.2);
        let gain = bf(&mut noise, gates * h * rank, 0.5);
        let forget = bf(&mut noise, gates * h * rank, 0.5);
        let outs = [0, 1].map(|_| DeviceSlice::<f32>::zeroed(&ctx, n * 3 * h).unwrap());
        let xms = [0, 1].map(|_| DeviceSlice::<f32>::zeroed(&ctx, n * 12 * h).unwrap());
        let cs = [0, 1].map(|_| DeviceSlice::<f32>::zeroed(&ctx, n * 3 * rank).unwrap());
        for (m, gm, nt, blocks) in [
            (0, 0, 1, 1),
            (0, 4, 2, 3),
            (1, 0, 3, 3),
            (3, 2, 8, 3),
            (5, 3, 2, 1),
            (7, 8, 4, 3),
            (8, 9, 5, 1),
            (9, 16, 8, 3),
            (17, 1, 3, 1),
            (40, 33, 2, 3),
            (MAX_MIX_SOURCES, MAX_MIX_SOURCES, 8, 3),
        ] {
            let mut got = Vec::new();
            for side in 0..2 {
                let input = InputStage {
                    arena: &arena,
                    rows: &rows,
                    queries: &queries,
                    q0: 0,
                    mix: (MAX_MIX_SOURCES - m.min(MAX_MIX_SOURCES), m),
                    part_row: 5,
                    norm: &norm,
                    out: &outs[side],
                    blocks,
                    hidden: h,
                    eps: 1e-6,
                    mix_eps: RESIDUAL_EPSILON,
                    normalize: true,
                };
                let by = (side == 1).then(|| k9.input_stage9());
                kp.input_stage_tok_by(by, &s, input, nt, ts, 3 * h).unwrap();
                let plain = outs[side].read_on(&s).unwrap();
                let (xm, c) = ((&xms[side], 12 * h), (&cs[side], 3 * rank));
                if gm == 0 {
                    got.push((plain, Vec::new(), Vec::new(), Vec::new()));
                    continue;
                }
                let g = GateOperands {
                    queries: &msgq,
                    mix: (MAX_MIX_SOURCES, gm),
                    g0: 4 - blocks,
                    down: &down,
                    gain: &gain,
                    forget: &forget,
                    gates,
                    rank,
                };
                let by = (side == 1).then(|| k9.gate_mix9());
                kp.gated_input_tok_by(by, &s, input, g, xm, c, nt, ts, 3 * h)
                    .unwrap();
                got.push((
                    plain,
                    outs[side].read_on(&s).unwrap(),
                    xms[side].read_on(&s).unwrap(),
                    cs[side].read_on(&s).unwrap(),
                ));
            }
            let what = format!("h {h} mix {m} gate {gm} tokens {nt} blocks {blocks}");
            assert_eq!(bits(&got[0].0), bits(&got[1].0), "input stage {what}");
            assert_eq!(bits(&got[0].1), bits(&got[1].1), "gated output {what}");
            assert_eq!(bits(&got[0].2), bits(&got[1].2), "gated x and m {what}");
            assert_eq!(bits(&got[0].3), bits(&got[1].3), "gated c {what}");
        }
    }
}

/// Device times of `gemv3b` and `gemv9` at the real model's shapes (a
/// measurement, not a check: run with `--ignored --nocapture`).
#[test]
#[ignore = "a timing run, not a check"]
fn gemv9_times() {
    let Some((ctx, s)) = device() else {
        return;
    };
    let k7 = Inkling2P7Kernels::load(&ctx).unwrap();
    let k9 = Inkling2P9Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0009_0002);
    for (rows, k, q8) in [(2304, 3072, true), (128, 2304, false), (1600, 2304, false)] {
        let w = noise.dense(rows, k, 3.0);
        let qm = Q8Matrix::upload(&ctx, &Q8HostMatrix::quantize(rows, k, &w).unwrap()).unwrap();
        let bits: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
        let bf = Bf16Matrix::upload(&ctx, rows, k, &bits).unwrap();
        let m = if q8 {
            ProjRef::Q8(&qm)
        } else {
            ProjRef::Bf16(&bf)
        };
        let x = DeviceSlice::upload(&ctx, &noise.vec(8 * k, 2.0)).unwrap();
        let xl = DeviceSlice::<f32>::zeroed(&ctx, 8 * (k + k / 16)).unwrap();
        let y = DeviceSlice::<f32>::zeroed(&ctx, 8 * rows).unwrap();
        for n in [1, 4, 8] {
            let mut ms = [f32::INFINITY; 2];
            for (i, slot) in [0, 1, 0, 1, 0, 1].into_iter().map(|i| (i, i)) {
                let slot = &mut ms[slot];
                let (a, b) = (ctx.event().unwrap(), ctx.event().unwrap());
                let reps = 300;
                for pass in 0..4 {
                    if pass == 3 {
                        a.record_on(&s).unwrap();
                    }
                    for _ in 0..reps {
                        if i == 0 {
                            k7.gemv3b(&s, m, (&x, k), Segments::one(), (&y, rows, 0), n)
                                .unwrap();
                        } else if q8 {
                            let lc = k9.x_lanes(&s, (&x, k), [0; 3], k, &xl, n).unwrap();
                            k9.gemv9_lanes(&s, m, &lc, [rows; 2], (&y, rows, 0), n)
                                .unwrap();
                        } else {
                            k9.gemv9(&s, m, (&x, k), Segments::one(), (&y, rows, 0), n)
                                .unwrap();
                        }
                    }
                }
                b.record_on(&s).unwrap();
                b.synchronize().unwrap();
                *slot = slot.min(1000.0 * a.elapsed_ms(&b).unwrap() / reps as f32);
            }
            eprintln!(
                "gemv rows {rows} k {k} q8 {q8} n {n}: gemv3b {:.2} us, gemv9 {:.2} us",
                ms[0], ms[1]
            );
        }
    }
}

/// Device times of Phase 7's batched head and Phase 9's (its lanes copy
/// included) over a `q8` head of 100,000 rows at the real width (a
/// measurement, not a check: run with `--ignored --nocapture`).
#[test]
#[ignore = "a timing run, not a check"]
fn head9_times() {
    let Some((ctx, s)) = device() else {
        return;
    };
    let k7 = Inkling2P7Kernels::load(&ctx).unwrap();
    let k9 = Inkling2P9Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0009_000a);
    // a head-sized timing matrix (100,000 rows at the hidden width)
    let (rows, k) = (100_000, 2304);
    let w = noise.dense(rows, k, 3.0);
    let qm = Q8Matrix::upload(&ctx, &Q8HostMatrix::quantize(rows, k, &w).unwrap()).unwrap();
    drop(w);
    let m = ProjRef::Q8(&qm);
    let x = DeviceSlice::upload(&ctx, &noise.vec(8 * k, 2.0)).unwrap();
    let xl = DeviceSlice::<f32>::zeroed(&ctx, 8 * lanes_copy_len(k, 1)).unwrap();
    let logits = DeviceSlice::<f32>::zeroed(&ctx, 8 * rows).unwrap();
    let parts = BatchParts::new(&ctx, rows, 8, 8).unwrap();
    for n in [1, 3, 4, 5, 8] {
        let mut ms = [f32::INFINITY; 2];
        for i in [0, 1, 0, 1, 0, 1] {
            let (a, b) = (ctx.event().unwrap(), ctx.event().unwrap());
            let reps = 50;
            for pass in 0..3 {
                if pass == 2 {
                    a.record_on(&s).unwrap();
                }
                for _ in 0..reps {
                    if i == 0 {
                        k7.head_b(&s, m, (&x, k), (&logits, rows), &parts, n, 30.0)
                            .unwrap();
                    } else {
                        let lc = k9.x_lanes(&s, (&x, k), [0; 3], k, &xl, n).unwrap();
                        k9.head9(&s, m, &lc, (&logits, rows), (&parts, n), 30.0)
                            .unwrap();
                    }
                }
            }
            b.record_on(&s).unwrap();
            b.synchronize().unwrap();
            ms[i] = ms[i].min(1000.0 * a.elapsed_ms(&b).unwrap() / reps as f32);
        }
        eprintln!(
            "head rows {rows} k {k} n {n}: head_b {:.1} us, head9 {:.1} us ({:.0} and {:.0} GB/s)",
            ms[0],
            ms[1],
            qm_bytes(rows, k) / f64::from(ms[0]) / 1e3,
            qm_bytes(rows, k) / f64::from(ms[1]) / 1e3
        );
    }
}

/// Phase 9's 80-register w2 bit for bit Phase 8's (the same instructions):
/// the real shape (hidden 2,304, ffn 1,152) and the widest (ffn 1,536), 1 to
/// 8 tokens of drawn routes over 128 experts, a `q3` bank; a `q2` bank runs
/// Phase 8's kernel either way.
#[test]
fn w2_v9_is_phase_8s_bit_for_bit() {
    let Some((ctx, s)) = device() else {
        return;
    };
    let k6 = Inkling2P6Kernels::load(&ctx).unwrap();
    let k8 = Inkling2P8Kernels::load(&ctx).unwrap();
    let k9 = Inkling2P9Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0009_000c);
    let (experts, top_k) = (128, 8);
    for (bits_, h, f) in [
        (LowBits::Q3, 2304, 1152),
        (LowBits::Q3, 2560, 1536),
        (LowBits::Q2, 2304, 1152),
    ] {
        let groups = experts * h * (f / 128);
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
        let w2 = LowBitBank6::upload(&ctx, &k6, &s, bits_, (experts, h, f), &qw, &sb).unwrap();
        for n in 1..=8 {
            let entries = n * top_k;
            let mut idx: Vec<u32> = Vec::new();
            for _ in 0..n {
                let mut picked: Vec<u32> = Vec::new();
                while picked.len() < top_k {
                    // a narrow range half the time, so experts repeat across tokens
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
            let id = DeviceSlice::upload(&ctx, &idx).unwrap();
            let act = DeviceSlice::upload(&ctx, &noise.vec(entries * f, 1.0)).unwrap();
            let wts = DeviceSlice::upload(&ctx, &noise.vec(entries, 1.0)).unwrap();
            let offs = DeviceSlice::<u32>::zeroed(&ctx, experts + 1).unwrap();
            let list = DeviceSlice::<u32>::zeroed(&ctx, entries).unwrap();
            let active = DeviceSlice::<u32>::zeroed(&ctx, experts + 1).unwrap();
            let (pa, pb) = (
                DeviceSlice::<f32>::zeroed(&ctx, entries * h).unwrap(),
                DeviceSlice::<f32>::zeroed(&ctx, entries * h).unwrap(),
            );
            k8.bucket_act(&s, &id, (entries, experts), (&offs, &list, &active))
                .unwrap();
            k8.moe_w2_v(&s, &w2, (&list, &active), (&wts, &act), &pa, entries)
                .unwrap();
            k8.moe_w2_v_by(
                Some(k9.moe_w2_v9()),
                &s,
                &w2,
                (&list, &active),
                (&wts, &act),
                &pb,
                entries,
            )
            .unwrap();
            let (a, b) = (pa.read_on(&s).unwrap(), pb.read_on(&s).unwrap());
            assert!(a.iter().any(|&v| v != 0.0));
            assert_eq!(bits(&a), bits(&b), "{bits_:?} ffn {f} n {n}");
        }
    }
}

/// Phase 9's two-phase shortlist against Phase 8's one-block select: each
/// row's chosen values (logit plus bias) the same multiset and every chosen
/// row in range, at the drafter's vocabulary and shortlist and at the
/// chunk edges (a row of one chunk, of a remainder chunk, of many), with
/// and without a bias, 1 to 7 rows; with many equal values at the edge the
/// same values (which of the equal ones is either select's choice); and
/// the refusals.
#[test]
fn head_topk9_selects_phase_8s_set() {
    let Some((ctx, s)) = device() else {
        return;
    };
    let k8 = Inkling2P8Kernels::load(&ctx).unwrap();
    let k9 = Inkling2P9Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0009_000d);
    for (rows, kk, ties) in [
        (200_058, 64, false),
        (1500, 64, false),
        (4097, 200, false),
        // a shortlist of the most candidates (MAX_SHORTLIST)
        (6143, 1024, false),
        (9000, 64, true),
    ] {
        let l_ts = rows + 3;
        let mut lv = noise.vec(7 * l_ts, 4.0);
        if ties {
            // every value one of 40 levels: many equal at the 64th
            for v in &mut lv {
                *v = (*v * 4.0).round();
            }
        }
        let logits = DeviceSlice::upload(&ctx, &lv).unwrap();
        let bh = if ties {
            vec![0.0; rows]
        } else {
            noise.vec(rows, 1.0)
        };
        let bias = DeviceSlice::upload(&ctx, &bh).unwrap();
        let c_ts = kk + 5;
        let (ca, cb) = (
            DeviceSlice::<u32>::zeroed(&ctx, 7 * c_ts).unwrap(),
            DeviceSlice::<u32>::zeroed(&ctx, 7 * c_ts).unwrap(),
        );
        let len = topk9_scratch_len(rows, kk, 7);
        let (sv, si) = (
            DeviceSlice::<f32>::zeroed(&ctx, len).unwrap(),
            DeviceSlice::<u32>::zeroed(&ctx, len).unwrap(),
        );
        for with_bias in [false, true] {
            let b = with_bias.then_some(&bias);
            for n in [1, 3, 7] {
                k8.head_topk(&s, (&logits, l_ts), (rows, b), (&ca, c_ts), kk, n)
                    .unwrap();
                k9.head_topk9(
                    &s,
                    (&logits, l_ts),
                    (rows, b),
                    (&cb, c_ts),
                    kk,
                    n,
                    (&sv, &si),
                )
                .unwrap();
                let (a, c) = (ca.read_on(&s).unwrap(), cb.read_on(&s).unwrap());
                for t in 0..n {
                    let vals = |cand: &[u32]| {
                        let mut v: Vec<u32> = cand[t * c_ts..t * c_ts + kk]
                            .iter()
                            .map(|&r| {
                                let r = r as usize;
                                assert!(r < rows, "rows {rows}: row {r}");
                                let x = lv[t * l_ts + r] + if with_bias { bh[r] } else { 0.0 };
                                x.to_bits()
                            })
                            .collect();
                        v.sort_unstable();
                        v
                    };
                    assert_eq!(vals(&a), vals(&c), "rows {rows} kk {kk} n {n} t {t}");
                    if !ties {
                        let mut x: Vec<u32> = a[t * c_ts..t * c_ts + kk].to_vec();
                        let mut y: Vec<u32> = c[t * c_ts..t * c_ts + kk].to_vec();
                        x.sort_unstable();
                        y.sort_unstable();
                        assert_eq!(x, y, "rows {rows} kk {kk} n {n} t {t}: rows");
                    }
                }
            }
        }
        // Refused: scratch too short, no rows and nine, kk past the rows.
        let short = DeviceSlice::<f32>::zeroed(&ctx, len - 1).unwrap();
        assert!(
            k9.head_topk9(
                &s,
                (&logits, l_ts),
                (rows, None),
                (&cb, c_ts),
                kk,
                7,
                (&short, &si)
            )
            .is_err()
        );
        for n in [0, 9] {
            assert!(
                k9.head_topk9(
                    &s,
                    (&logits, l_ts),
                    (rows, None),
                    (&cb, c_ts),
                    kk,
                    n,
                    (&sv, &si)
                )
                .is_err()
            );
        }
        assert!(
            k9.head_topk9(
                &s,
                (&logits, l_ts),
                (rows, None),
                (&cb, rows + 1),
                rows + 1,
                1,
                (&sv, &si)
            )
            .is_err()
        );
    }
}

/// Device times of the drafter's `Q4_K` GEMVs, the one-row kernel and
/// Phase 9's two-row one, at the drafter's shapes and eight rows (a
/// measurement, not a check: run with `--ignored --nocapture`).
#[test]
#[ignore = "a timing run, not a check"]
fn q4k_gemv9_times() {
    let Some((ctx, s)) = device() else {
        return;
    };
    let k9 = Inkling2P9Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0009_000b);
    // the drafter's widths (hidden 2,304, its FFN, a narrow 1,024 rows)
    for (rows, k) in [(9216, 2304), (2304, 9216), (3072, 2304), (1024, 2304)] {
        let m = GgmlKMatrix::upload(&ctx, &kq_matrix(&mut noise, KQuant::Q4K, rows, k)).unwrap();
        let x = DeviceSlice::upload(&ctx, &noise.vec(8 * k, 1.0)).unwrap();
        let y = DeviceSlice::<f32>::zeroed(&ctx, 8 * rows).unwrap();
        let mut ms = [f32::INFINITY; 2];
        for i in [0, 1, 0, 1, 0, 1] {
            k9.use_one_row_q4k(i == 0);
            let (a, b) = (ctx.event().unwrap(), ctx.event().unwrap());
            let reps = 100;
            for pass in 0..3 {
                if pass == 2 {
                    a.record_on(&s).unwrap();
                }
                for _ in 0..reps {
                    k9.kq_gemvb(&s, &m, (&x, k, 0), (&y, rows, 0), None, 8)
                        .unwrap();
                }
            }
            b.record_on(&s).unwrap();
            b.synchronize().unwrap();
            ms[i] = ms[i].min(1000.0 * a.elapsed_ms(&b).unwrap() / reps as f32);
        }
        let mb = (rows * k / 256 * 144) as f64 / 1e6;
        eprintln!(
            "q4k {rows} x {k} n 8: one row {:.1} us, two rows {:.1} us ({:.0} and {:.0} GB/s of {mb:.1} MB)",
            ms[0],
            ms[1],
            mb * 1e3 / f64::from(ms[0]),
            mb * 1e3 / f64::from(ms[1])
        );
    }
}

/// Bytes a `q8` matrix of `rows x k` holds (its quants, scales and biases).
fn qm_bytes(rows: usize, k: usize) -> f64 {
    (rows * k + rows * k / 64 * 4) as f64
}

/// Device times of Phase 6's batched layer inputs and Phase 9's at the real
/// width (a measurement, not a check: run with `--ignored --nocapture`).
#[test]
#[ignore = "a timing run, not a check"]
fn input_stages_times() {
    let Some((ctx, s)) = device() else {
        return;
    };
    let kp = Inkling2P6pKernels::load(&ctx).unwrap();
    let k9 = Inkling2P9Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0009_0004);
    let up = |v: &[f32]| DeviceSlice::upload(&ctx, v).unwrap();
    let (h, rank, n) = (2304, 64, 8);
    let ts = ROWS * h;
    let arena = up(&noise.vec(n * ts, 2.0));
    let list: Vec<u32> = (0..2 * MAX_MIX_SOURCES)
        .map(|_| (noise.next_u64() % ROWS as u64) as u32)
        .collect();
    let rows = RowList::upload(&ctx, &list).unwrap();
    let queries = up(&noise.vec(3 * h, 1.0));
    let msgq = up(&noise.vec(4 * h, 1.0));
    let norm = up(&noise.vec(3 * h, 1.0));
    let bf = |noise: &mut Noise, len: usize| {
        let v: Vec<u16> = noise
            .vec(len, 0.3)
            .iter()
            .map(|&v| f32_to_bf16(v))
            .collect();
        DeviceSlice::upload(&ctx, &v).unwrap()
    };
    let down = bf(&mut noise, 4 * rank * 2 * h);
    let gain = bf(&mut noise, 4 * h * rank);
    let forget = bf(&mut noise, 4 * h * rank);
    let out = DeviceSlice::<f32>::zeroed(&ctx, n * 3 * h).unwrap();
    let xm = DeviceSlice::<f32>::zeroed(&ctx, n * 12 * h).unwrap();
    let c = DeviceSlice::<f32>::zeroed(&ctx, n * 3 * rank).unwrap();
    for (m, gm, blocks) in [(3, 0, 3), (5, 0, 1), (3, 2, 3), (5, 3, 1)] {
        for nt in [1, 4, 8] {
            let mut us = [f32::INFINITY; 2];
            for side in [0, 1, 0, 1, 0, 1] {
                let input = InputStage {
                    arena: &arena,
                    rows: &rows,
                    queries: &queries,
                    q0: 0,
                    mix: (0, m),
                    part_row: 5,
                    norm: &norm,
                    out: &out,
                    blocks,
                    hidden: h,
                    eps: 1e-6,
                    mix_eps: RESIDUAL_EPSILON,
                    normalize: true,
                };
                let g = GateOperands {
                    queries: &msgq,
                    mix: (MAX_MIX_SOURCES, gm.max(1)),
                    g0: 4 - blocks,
                    down: &down,
                    gain: &gain,
                    forget: &forget,
                    gates: 4,
                    rank,
                };
                let (a, b) = (ctx.event().unwrap(), ctx.event().unwrap());
                let reps = 300;
                for pass in 0..4 {
                    if pass == 3 {
                        a.record_on(&s).unwrap();
                    }
                    for _ in 0..reps {
                        if gm == 0 {
                            let by = (side == 1).then(|| k9.input_stage9());
                            kp.input_stage_tok_by(by, &s, input, nt, ts, 3 * h).unwrap();
                        } else {
                            let by = (side == 1).then(|| k9.gate_mix9());
                            let (xm, c) = ((&xm, 12 * h), (&c, 3 * rank));
                            kp.gated_input_tok_by(by, &s, input, g, xm, c, nt, ts, 3 * h)
                                .unwrap();
                        }
                    }
                }
                b.record_on(&s).unwrap();
                b.synchronize().unwrap();
                us[side] = us[side].min(1000.0 * a.elapsed_ms(&b).unwrap() / reps as f32);
            }
            eprintln!(
                "input mix {m} gate {gm} blocks {blocks} tokens {nt}: phase 6 {:.2} us, phase 9 {:.2} us",
                us[0], us[1]
            );
        }
    }
}

/// A drawn k-quant matrix: arbitrary quant and sub-scale bytes, block
/// scales near 2^-6 (and a small minimum for `Q4_K`).
fn kq_matrix(noise: &mut Noise, kind: KQuant, rows: usize, k: usize) -> GgmlKHostMatrix {
    let bb = kind.block_bytes();
    let blocks = rows * k / KQ_BLOCK;
    let mut bytes: Vec<u8> = (0..blocks * bb).map(|_| noise.next_u64() as u8).collect();
    for b in bytes.chunks_exact_mut(bb) {
        // binary16 0x2000 + m: 2^-7 (1 + m / 1024), and 0x1c00 + m: 2^-8 (...)
        // binary16's 1,024 mantissas
        let d = 0x2000_u16 + (noise.next_u64() % 1024) as u16;
        // binary16's 1,024 mantissas
        let dmin = 0x1c00_u16 + (noise.next_u64() % 1024) as u16;
        match kind {
            KQuant::Q4K => {
                b[0..2].copy_from_slice(&d.to_le_bytes());
                b[2..4].copy_from_slice(&dmin.to_le_bytes());
            }
            KQuant::Q6K => b[208..210].copy_from_slice(&d.to_le_bytes()),
        }
    }
    GgmlKHostMatrix::from_ggml_bytes(kind, rows, k, bytes).unwrap()
}

/// GGML's own block layouts, decoded by hand for single values: `Q4_K`
/// value `64 j + l` (low nibble) and `64 j + 32 + l` (high), sub-blocks 0
/// to 3 and 4 to 7's scale packing; `Q6_K` values at each of the four
/// quarter offsets of both halves.
#[test]
fn kq_rows_decode_ggml_layouts() {
    // Q4_K: d 1, dmin 0.5, sub-scales s_j = j + 1, minimums m_j = 2 j.
    let mut b = vec![0_u8; 144];
    b[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    b[2..4].copy_from_slice(&0x3800_u16.to_le_bytes());
    let (sc, mn): (Vec<u8>, Vec<u8>) = ((1..=8).collect(), (0..8).map(|j| 2 * j).collect());
    b[4..8].copy_from_slice(&sc[..4]);
    b[8..12].copy_from_slice(&mn[..4]);
    for j in 4..8 {
        b[12 + j - 4] = (sc[j] & 0xF) | ((mn[j] & 0xF) << 4);
        b[4 + j - 4] |= (sc[j] >> 4) << 6;
        b[8 + j - 4] |= (mn[j] >> 4) << 6;
    }
    for (i, q) in b[16..].iter_mut().enumerate() {
        *q = ((i % 16) as u8) | ((((i + 3) % 16) as u8) << 4);
    }
    let m = GgmlKHostMatrix::from_ggml_bytes(KQuant::Q4K, 1, 256, b).unwrap();
    let r = m.row(0);
    for j in 0..4 {
        for l in 0..32 {
            let i = 32 * j + l;
            let lo = (i % 16) as f32;
            let hi = ((i + 3) % 16) as f32;
            assert_eq!(
                r[64 * j + l],
                f32::from(sc[2 * j]) * lo - 0.5 * f32::from(mn[2 * j])
            );
            assert_eq!(
                r[64 * j + 32 + l],
                f32::from(sc[2 * j + 1]) * hi - 0.5 * f32::from(mn[2 * j + 1])
            );
        }
    }
    // Q6_K: d 0.5, scales sc_i = i - 8, quant q = (value index % 64).
    let mut b = vec![0_u8; 210];
    b[208..210].copy_from_slice(&0x3800_u16.to_le_bytes());
    for i in 0..16 {
        b[192 + i] = ((i as i8) - 8).cast_unsigned();
    }
    let want_q = |w: usize| (w % 64) as u8;
    for n in 0..2 {
        for l in 0..32 {
            let w = |g: usize| want_q(128 * n + l + 32 * g);
            b[64 * n + l] = (w(0) & 0xF) | ((w(2) & 0xF) << 4);
            b[64 * n + l + 32] = (w(1) & 0xF) | ((w(3) & 0xF) << 4);
            b[128 + 32 * n + l] =
                (w(0) >> 4) | ((w(1) >> 4) << 2) | ((w(2) >> 4) << 4) | ((w(3) >> 4) << 6);
        }
    }
    let m = GgmlKHostMatrix::from_ggml_bytes(KQuant::Q6K, 1, 256, b).unwrap();
    let r = m.row(0);
    for (w, &v) in r.iter().enumerate() {
        let (n, l, g) = (w / 128, w % 32, (w % 128) / 32);
        let s = (8 * n + l / 16 + 2 * g) as f32 - 8.0;
        assert_eq!(v, 0.5 * s * (f32::from(want_q(w)) - 32.0), "q6_k value {w}");
    }
    assert!(GgmlKHostMatrix::from_ggml_bytes(KQuant::Q6K, 1, 128, vec![0; 105]).is_err());
    assert!(GgmlKHostMatrix::from_ggml_bytes(KQuant::Q4K, 1, 256, vec![0; 143]).is_err());
}

/// The k-quant GEMVs against an `f64` product of the decoded rows, `Q4_K`
/// and `Q6_K`, the drafter's widths, one to eight tokens at an offset and a
/// stride, with and without a bias; the `Q8_0` re-blocking within half a
/// step of each value; and the refusals.
#[test]
fn kq_gemvb_matches_the_decoded_rows() {
    let Some((ctx, s)) = device() else {
        return;
    };
    let k9 = Inkling2P9Kernels::load(&ctx).unwrap();
    let mut noise = Noise(0x0009_0005);
    for kind in [KQuant::Q4K, KQuant::Q6K] {
        // the drafter's matrix shapes (and odd row counts)
        for (rows, k) in [(37, 256), (1024, 2304), (61, 9216), (13, 5120)] {
            let host = kq_matrix(&mut noise, kind, rows, k);
            let m = GgmlKMatrix::upload(&ctx, &host).unwrap();
            let (x_ts, xoff) = (k + 8, 4);
            let xh = noise.vec(8 * x_ts, 1.0);
            let x = DeviceSlice::upload(&ctx, &xh).unwrap();
            let bh = noise.vec(rows, 1.0);
            let bias = DeviceSlice::upload(&ctx, &bh).unwrap();
            let y_ts = rows + 3;
            let y = DeviceSlice::<f32>::zeroed(&ctx, 8 * y_ts + 2).unwrap();
            let w: Vec<Vec<f32>> = (0..rows).map(|r| host.row(r)).collect();
            for (n, one_row) in [1, 3, 8].into_iter().flat_map(|n| [(n, false), (n, true)]) {
                k9.use_one_row_q4k(one_row);
                for with_bias in [false, true] {
                    let b = with_bias.then_some(&bias);
                    k9.kq_gemvb(&s, &m, (&x, x_ts, xoff), (&y, y_ts, 2), b, n)
                        .unwrap();
                    let got = y.read_on(&s).unwrap();
                    for t in 0..n {
                        for r in 0..rows {
                            let xr = &xh[t * x_ts + xoff..t * x_ts + xoff + k];
                            let (dot, mag) =
                                w[r].iter().zip(xr).fold((0.0, 0.0), |(d, a), (&w, &x)| {
                                    (
                                        d + f64::from(w) * f64::from(x),
                                        a + (f64::from(w) * f64::from(x)).abs(),
                                    )
                                });
                            let want = dot + if with_bias { f64::from(bh[r]) } else { 0.0 };
                            let e = (f64::from(got[t * y_ts + 2 + r]) - want).abs();
                            assert!(
                                e <= 1e-5 * (mag + 1.0),
                                "{kind:?} {rows} x {k} n {n} one row {one_row} t {t} r {r}: {e:e} of {mag:e}"
                            );
                        }
                    }
                }
            }
            if rows <= 64 {
                let q8 = host.to_q8_0().unwrap();
                for (r, wr) in w.iter().enumerate() {
                    for (c, &v) in wr.iter().enumerate() {
                        let d = f16_to_f32(q8.d()[(r * k + c) / 32]);
                        let q = f32::from(q8.qs()[r * k + c].cast_signed());
                        assert!(
                            (d * q - v).abs() <= 0.5 * d * 1.0001,
                            "{kind:?} q8_0 {r} {c}"
                        );
                    }
                }
            }
            assert!(
                k9.kq_gemvb(&s, &m, (&x, x_ts, xoff), (&y, y_ts, 2), None, 9)
                    .is_err()
            );
            assert!(
                k9.kq_gemvb(&s, &m, (&x, x_ts, 2), (&y, y_ts, 2), None, 1)
                    .is_err()
            );
            assert!(
                k9.kq_gemvb(&s, &m, (&x, x_ts, xoff), (&x, y_ts, 2), None, 1)
                    .is_err()
            );
            assert!(
                k9.kq_gemvb(&s, &m, (&x, x_ts, xoff), (&y, 9 * y_ts, 0), None, 8)
                    .is_err()
            );
            let short = DeviceSlice::upload(&ctx, &bh[1..]).unwrap();
            let b = Some(&short);
            assert!(
                k9.kq_gemvb(&s, &m, (&x, x_ts, xoff), (&y, y_ts, 2), b, 1)
                    .is_err()
            );
        }
    }
}

/// The real drafter's `Q4_K_M` file (when `SLIPSTONE_TEST_DSPARK_Q4_GGUF` and
/// `SLIPSTONE_TEST_DSPARK_GGUF` name it and the `Q8_0` one): every `Q4_K` and `Q6_K`
/// matrix the drafter reads decodes to its `Q8_0` twin's values within the
/// two quantizations' error (a misread layout is uncorrelated noise).
#[test]
fn real_q4_k_m_drafter_decodes_to_its_q8_0_twin() {
    let (Some(q4), Some(q8)) = (
        std::env::var_os("SLIPSTONE_TEST_DSPARK_Q4_GGUF"),
        std::env::var_os("SLIPSTONE_TEST_DSPARK_GGUF"),
    ) else {
        eprintln!("SLIPSTONE_TEST_DSPARK_Q4_GGUF or SLIPSTONE_TEST_DSPARK_GGUF unset: skipped");
        return;
    };
    let mut f4 = GgufFile::open(std::path::Path::new(&q4)).unwrap();
    let mut f8 = GgufFile::open(std::path::Path::new(&q8)).unwrap();
    let names: Vec<String> = f4
        .tensors()
        .iter()
        .filter(|t| KQuant::of(t.ggml_type()).is_some())
        .map(|t| t.name().to_owned())
        .collect();
    let mut kinds = Vec::new();
    for name in &names {
        let m4 = GgmlKHostMatrix::read(&mut f4, name).unwrap();
        kinds.push(m4.kind());
        let m8 = f8.read_q8_0(name).unwrap();
        assert_eq!((m4.rows(), m4.k()), (m8.rows(), m8.k()), "{name}");
        let k = m4.k();
        let rows = m4.rows();
        let (mut err, mut sig) = (0.0_f64, 0.0_f64);
        for r in (0..rows).step_by((rows / 16).max(1)) {
            let a = m4.row(r);
            for (c, &v) in a.iter().enumerate() {
                let i = r * k + c;
                let w = f64::from(f16_to_f32(m8.d()[i / 32])) * f64::from(m8.qs()[i].cast_signed());
                err += (f64::from(v) - w).powi(2);
                sig += w * w;
            }
        }
        let rel = (err / sig).sqrt();
        eprintln!("{name} {:?}: relative rms difference {rel:.4}", m4.kind());
        let bound = match m4.kind() {
            KQuant::Q4K => 0.15,
            KQuant::Q6K => 0.05,
        };
        assert!(rel < bound, "{name}: {rel}");
    }
    assert!(kinds.contains(&KQuant::Q4K) && kinds.contains(&KQuant::Q6K));
}
