//! The Phase 6 suite: the PTX text's structure and exact `.entry`
//! signatures, its approximate-instruction budget and guards, the Phase 2
//! to 5 texts pinned unchanged, the low-bit relayout's host form, and (on a
//! host with CUDA) every kernel against the `f64` composition of the
//! operations it fuses.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "test fixtures over small constant shapes"
)]

use super::p5::{LowBitHostMatrix, LowBits, P5_ENTRIES};
use super::p6::{
    ConvResidual, GateOperands, GateScratch, HeadParts, INKLING2_P6_PTX, Inkling2P6Kernels,
    InputStage, LowBitBank6, P6_ENTRIES, ProjMatrix, QkvPost, Segments, relayout_words,
};
use super::{reference, reference4, reference5, reference6, *};

/// A deterministic pseudo-random stream in `[-1, 1)` (xorshift32).
fn noise(seed: u32, n: usize) -> Vec<f32> {
    let mut state = seed.max(1);
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (f64::from(state) / f64::from(u32::MAX) * 2.0 - 1.0) as f32
        })
        .collect()
}

fn body(name: &str) -> &'static str {
    let text = INKLING2_P6_PTX.text();
    let start = text.find(&format!(".entry {name}(")).unwrap();
    let rest = &text[start..];
    &rest[..rest.find("\n}\n").unwrap()]
}

fn hex(bytes: &[u8]) -> String {
    use core::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

fn max_rel(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() / (1.0 + f64::from(b).abs()))
        .fold(0.0, f64::max)
}

/// The largest error against the largest value: for long sums whose terms
/// cancel, where `f32` accumulation error scales with the terms, not the
/// result.
fn max_scaled(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let top = want.iter().map(|&v| f64::from(v).abs()).fold(0.0, f64::max);
    got.iter()
        .zip(want)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .fold(0.0, f64::max)
        / (1.0 + top)
}

#[test]
fn p6_ptx_declares_the_twenty_entries_with_their_exact_signatures() {
    let text = INKLING2_P6_PTX.text();
    assert!(text.is_ascii());
    assert!(text.contains(".version 7.8\n.target sm_80\n.address_size 64\n"));
    let entries = parse_entries(text).unwrap();
    let expected: Vec<(String, Vec<KernelParam>)> = P6_ENTRIES
        .iter()
        .map(|e| (e.name.to_owned(), e.params.to_vec()))
        .collect();
    assert_eq!(entries, expected);
    for e in &P6_ENTRIES {
        assert!(
            !P5_ENTRIES.iter().any(|p| p.name == e.name),
            "{} repeats a Phase 5 entry",
            e.name
        );
    }
}

#[test]
fn p2_to_p5_texts_are_byte_for_byte_as_reviewed() {
    for (text, len, sha) in [
        (
            INKLING2_PTX.text(),
            32_046,
            "2f369f48cb55d3b9dcde4e455395b46f24d87b7a551b3cb2bcd988fe94e1acba",
        ),
        (
            INKLING2_P3_PTX.text(),
            27_034,
            "a23fd75b301f44a526d53e3c00b4eae48f6011e3665bd37d01e2bbdc581c9050",
        ),
        (
            INKLING2_P4_PTX.text(),
            37_325,
            "954a25904c1a030883d092e3ee41808364aa2ac0f56f435d36a444d115ecc51b",
        ),
        (INKLING2_P5_PTX.text(), P5_LEN, P5_SHA),
    ] {
        assert_eq!(text.len(), len);
        assert_eq!(hex(&crate::sha256::sha256(text.as_bytes())), sha);
    }
    for other in [
        &INKLING2_PTX,
        &INKLING2_P3_PTX,
        &INKLING2_P4_PTX,
        &INKLING2_P5_PTX,
    ] {
        assert_ne!(INKLING2_P6_PTX.label(), other.label());
    }
}

/// Phase 5's text as reviewed at `63e4c38a6a`.
const P5_LEN: usize = 68_886;
/// Its SHA-256.
const P5_SHA: &str = "cf4f632398f5d19a273769f501bb398c54c859b98c3870a07d5454d4e2af24ff";

#[test]
fn p6_ptx_uses_only_ex2_approx_and_pins_its_count() {
    let text = INKLING2_P6_PTX.text();
    for banned in [
        "tanh.approx",
        "rsqrt.approx",
        "rcp.approx",
        "div.approx",
        "div.full",
        "sqrt.approx",
        "lg2.approx",
        "sin.approx",
        "cos.approx",
        ".f64",
        "atom.",
        "red.global",
        "red.shared",
    ] {
        assert!(!text.contains(banned), "{banned}");
    }
    assert_eq!(
        text.matches(".approx").count(),
        text.matches("ex2.approx.ftz.f32").count()
    );
    for (name, ex2) in [
        ("q8_gemv3_f32", 0),
        ("bf16_gemv3_f32", 0),
        ("q8_gemv_conv_res_f32", 0),
        ("bf16_gemv_conv_res_f32", 0),
        ("moe_q3_w13_situ_f32", 3),
        ("moe_q2_w13_situ_f32", 3),
        ("moe_q3_w2_part_f32", 0),
        ("moe_q2_w2_part_f32", 0),
        ("moe_w2_sum_conv_res_f32", 0),
        ("lowbit_relayout_u32", 0),
        ("input_stage_f32", 1),
        ("gate_mix_f32", 2),
        ("gate_down_f32", 0),
        ("gate_apply_f32", 2),
        ("rows_rmsnorm_f32", 0),
        ("qkv_post_f32", 0),
        ("attn_merge_gate_f32", 3),
        ("q8_head_argmax_f32", 1),
        ("bf16_head_argmax_f32", 1),
        ("argmax_final_f32", 0),
    ] {
        assert_eq!(
            body(name).matches("ex2.approx.ftz.f32").count(),
            ex2,
            "{name}"
        );
    }
    assert_eq!(text.matches("ex2.approx.ftz.f32").count(), 16);
    // The weight GEMVs reduce by shuffles alone: no shared memory, no barrier.
    for name in [
        "q8_gemv3_f32",
        "bf16_gemv3_f32",
        "q8_gemv_conv_res_f32",
        "bf16_gemv_conv_res_f32",
        "moe_q3_w13_situ_f32",
        "moe_q2_w13_situ_f32",
        "moe_q3_w2_part_f32",
        "moe_q2_w2_part_f32",
        "q8_head_argmax_f32",
        "bf16_head_argmax_f32",
    ] {
        let b = body(name);
        assert!(!b.contains("bar.sync") && !b.contains(".shared"), "{name}");
        assert!(b.contains("shfl.sync.bfly.b32"), "{name}");
    }
    // 128-bit weight loads where a lane reads a contiguous chunk.
    for name in [
        "q8_gemv3_f32",
        "bf16_gemv3_f32",
        "q8_head_argmax_f32",
        "bf16_head_argmax_f32",
    ] {
        assert!(body(name).contains("ld.global.nc.v4.u32"), "{name}");
    }
    // No integer-to-float conversion inside the low-bit dot products.
    for name in ["moe_q3_w13_situ_f32", "moe_q3_w2_part_f32"] {
        let b = body(name);
        assert!(!b.contains("cvt.rn.f32.u32 \t%f_"), "{name}");
        assert_eq!(
            b.matches("prmt.b32").count(),
            if name.contains("w13") { 32 } else { 64 }
        );
    }
}

#[test]
fn p6_every_block_index_is_guarded_and_each_kernel_returns_once() {
    for (name, guard) in [
        (
            "q8_gemv3_f32",
            "setp.ge.u32 \t%p1, %r10, %r1;\n\t@%p1 bra \tQ8G3_END;",
        ),
        (
            "bf16_gemv3_f32",
            "setp.ge.u32 \t%p1, %r10, %r1;\n\t@%p1 bra \tBF16G3_END;",
        ),
        (
            "q8_gemv_conv_res_f32",
            "setp.ge.u32 \t%p1, %r10, %r1;\n\t@%p1 bra \tQ8CR_END;",
        ),
        (
            "bf16_gemv_conv_res_f32",
            "setp.ge.u32 \t%p1, %r10, %r1;\n\t@%p1 bra \tBF16CR_END;",
        ),
        (
            "moe_q3_w13_situ_f32",
            "setp.ge.u32 \t%p1, %r6, %r4;\n\t@%p1 bra \tM3W13_END;",
        ),
        (
            "moe_q3_w13_situ_f32",
            "setp.ge.u32 \t%p1, %r10, %r2;\n\t@%p1 bra \tM3W13_END;",
        ),
        (
            "moe_q3_w13_situ_f32",
            "setp.ge.u32 \t%p2, %r11, %r1;\n\t@%p2 bra \tM3W13_REDUCE;",
        ),
        (
            "moe_q2_w13_situ_f32",
            "setp.ge.u32 \t%p1, %r10, %r2;\n\t@%p1 bra \tM2W13_END;",
        ),
        (
            "moe_q3_w2_part_f32",
            "setp.ge.u32 \t%p1, %r_c0, %r2;\n\t@%p1 bra \tM3W2P_END;",
        ),
        (
            "moe_q3_w2_part_f32",
            "setp.ge.u32 \t%p4, %r24, %r1;\n\t// each channel's row",
        ),
        ("moe_q3_w2_part_f32", "\t@%p4 bra \tM3W2P_REDUCE;"),
        (
            "moe_q2_w2_part_f32",
            "setp.ge.u32 \t%p1, %r_c0, %r2;\n\t@%p1 bra \tM2W2P_END;",
        ),
        (
            "moe_w2_sum_conv_res_f32",
            "setp.ge.u32 \t%p1, %r12, %r2;\n\t@%p1 bra \tW2S_END;",
        ),
        (
            "lowbit_relayout_u32",
            "setp.ge.u32 \t%p1, %r6, %r1;\n\t@%p1 bra \tLR_END;",
        ),
        (
            "input_stage_f32",
            // the input stage's shared-memory hidden width (INPUT_MAX_HIDDEN)
            "setp.gt.u32 \t%p1, %r_h, 4096;\n\t@%p1 bra \tIS_END;",
        ),
        (
            "gate_mix_f32",
            "setp.eq.u32 \t%p1, %r6, 0;\n\t@%p1 bra \tGM_END;",
        ),
        (
            "gate_down_f32",
            "setp.ge.u32 \t%p1, %r9, %r2;\n\t@%p1 bra \tGD_END;",
        ),
        (
            "gate_apply_f32",
            "or.pred \t%p3, %p3, !%p1;\n\t@%p3 bra \tGA_END;",
        ),
        (
            "rows_rmsnorm_f32",
            "setp.ge.u32 \t%p5, %r16, %r_h;\n\t@%p5 bra \tRN_END;",
        ),
        (
            "qkv_post_f32",
            "setp.lt.u32 \t%p1, %r_hb, %r8;\n\t@%p1 bra \tQP_REL;\n\tbra \tQP_END;",
        ),
        (
            "attn_merge_gate_f32",
            "setp.ge.u32 \t%p1, %r3, %r1;\n\t@%p1 bra \tMG6_END;",
        ),
        (
            "q8_head_argmax_f32",
            "setp.ge.u32 \t%p1, %r10, %r1;\n\t@%p1 bra \tQ8H_PART;",
        ),
        (
            "argmax_final_f32",
            "setp.ne.u32 \t%p1, %r2, 0;\n\t@%p1 bra \tAF_END;",
        ),
    ] {
        assert!(body(name).contains(guard), "{name}: {guard}");
    }
    for e in &P6_ENTRIES {
        assert_eq!(body(e.name).matches("\tret;").count(), 1, "{}", e.name);
    }
}

#[test]
fn the_relayout_puts_four_weights_one_a_byte_at_one_offset() {
    let mut q = [0_u8; 128];
    for (i, v) in q.iter_mut().enumerate() {
        *v = ((i * 5 + 3) % 8) as u8;
    }
    for bits in [LowBits::Q3, LowBits::Q2] {
        let mut words = Vec::new();
        let top = bits.top();
        let qq: Vec<u8> = q.iter().map(|&v| v.min(top)).collect();
        let arr: [u8; 128] = qq.clone().try_into().unwrap();
        p5::pack_group(bits, &arr, &mut words);
        let r = relayout_words(bits, &words);
        // Weight w = 16 m + 4 s + b: low bits at byte b, bits 2 s of word m;
        // q3's third bit at byte b, bit (w % 32) / 4 of word 8 + w / 32.
        for (w, &level) in qq.iter().enumerate() {
            let (m, s, b) = (w / 16, (w % 16) / 4, w % 4);
            let lo = (r[m] >> (8 * b + 2 * s)) & 3;
            let hi = if bits == LowBits::Q3 {
                (r[8 + w / 32] >> (8 * b + (w % 32) / 4)) & 1
            } else {
                0
            };
            assert_eq!(u32::from(level), lo | (hi << 2), "{bits:?} weight {w}");
        }
    }
}

fn bank(bits: LowBits, experts: usize, rows: usize, k: usize, seed: u32) -> Vec<LowBitHostMatrix> {
    (0..experts)
        .map(|e| {
            let w = noise(seed + e as u32 * 7, rows * k);
            LowBitHostMatrix::quantize_rtn(bits, rows, k, &w).unwrap()
        })
        .collect()
}

fn stacked(b: &[LowBitHostMatrix]) -> (Vec<u32>, Vec<u32>) {
    (
        b.iter().flat_map(|m| m.words().iter().copied()).collect(),
        b.iter()
            .flat_map(|m| m.scale_words().iter().copied())
            .collect(),
    )
}

/// Every Phase 6 kernel against the `f64` composition of what it fuses.
/// Skips on a host without CUDA.
#[test]
fn p6_kernels_match_their_references_on_the_device() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    {
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let k6 = Inkling2P6Kernels::load(&ctx).unwrap();
        for f in k6.functions() {
            assert_eq!(f.local_bytes().unwrap(), 0, "{}", f.name());
        }
        let up = |v: &[f32]| DeviceSlice::upload(&ctx, v).unwrap();
        let zeros = |n: usize| DeviceSlice::<f32>::zeroed(&ctx, n).unwrap();

        // The relayout on the device against its host form.
        for bits in [LowBits::Q3, LowBits::Q2] {
            let b = bank(bits, 3, 5, 256, 77);
            let (qw, sb) = stacked(&b);
            let d = LowBitBank6::upload(&ctx, &k6, &s, bits, (3, 5, 256), &qw, &sb).unwrap();
            assert_eq!(d.words().unwrap(), relayout_words(bits, &qw), "{bits:?}");
        }

        // The segmented GEMVs: 3 segments of 19, 7 and 13 rows (a partial
        // warp block) over one stacked input, at offsets, into y at 5.
        for k in [64_usize, 192, 2304] {
            let rows = 39;
            let w = noise(k as u32, rows * k);
            let q8 = Q8HostMatrix::quantize(rows, k, &w).unwrap();
            let bf: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
            let x = noise(3 + k as u32, 3 * k + 8);
            let seg = Segments {
                ends: [19, 26],
                offsets: [8, 8 + k, 8 + 2 * k],
            };
            let dx = up(&x);
            for m in [
                ProjMatrix::Q8(Q8Matrix::upload(&ctx, &q8).unwrap()),
                ProjMatrix::Bf16(Bf16Matrix::upload(&ctx, rows, k, &bf).unwrap()),
            ] {
                let y = zeros(rows + 9);
                k6.gemv3(&s, &m, &dx, seg, &y, 5).unwrap();
                let got = y.read_on(&s).unwrap();
                for r in 0..rows {
                    let off = if r < 19 {
                        8
                    } else if r < 26 {
                        8 + k
                    } else {
                        8 + 2 * k
                    };
                    let xs = &x[off..off + k];
                    let want = match &m {
                        ProjMatrix::Q8(_) => {
                            let row = Q8HostMatrix::new(
                                1,
                                k,
                                q8.q()[r * k..(r + 1) * k].to_vec(),
                                q8.scales()[r * k / 64..(r + 1) * k / 64].to_vec(),
                                q8.biases()[r * k / 64..(r + 1) * k / 64].to_vec(),
                            )
                            .unwrap();
                            reference::q8_0_gemv(&row, xs).unwrap()[0]
                        }
                        ProjMatrix::Bf16(_) => {
                            reference::bf16_gemv(&bf[r * k..(r + 1) * k], 1, k, xs).unwrap()[0]
                        }
                    };
                    assert!(
                        max_rel(&[got[5 + r]], &[want]) < 1e-5,
                        "k {k} row {r}: {} vs {want}",
                        got[5 + r]
                    );
                }
                assert!(got[..5].iter().chain(&got[5 + rows..]).all(|&v| v == 0.0));
            }
        }

        // The output projection with its convolution and residual, both
        // ends (boundary and add), on a q8 and a BF16 matrix.
        let (h, kq, taps) = (72, 128, 4);
        let w = noise(41, h * kq);
        let q8 = Q8HostMatrix::quantize(h, kq, &w).unwrap();
        let bf: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
        let x = noise(42, kq);
        let conv = noise(43, taps * h);
        let arena0 = noise(44, 5 * h);
        for m in [
            ProjMatrix::Q8(Q8Matrix::upload(&ctx, &q8).unwrap()),
            ProjMatrix::Bf16(Bf16Matrix::upload(&ctx, h, kq, &bf).unwrap()),
        ] {
            for add in [false, true] {
                let mut state = noise(45, (taps - 1) * h);
                let (dconv, dstate, arena) = (up(&conv), up(&state), up(&arena0));
                let c = ConvResidual {
                    conv: &dconv,
                    state: &dstate,
                    arena: &arena,
                    taps,
                    part: 1,
                    new: 3,
                    add,
                };
                k6.gemv_conv_res(&s, &m, &up(&x), c).unwrap();
                let y = match &m {
                    ProjMatrix::Q8(_) => reference::q8_0_gemv(&q8, &x).unwrap(),
                    ProjMatrix::Bf16(_) => reference::bf16_gemv(&bf, h, kq, &x).unwrap(),
                };
                let part = add.then(|| &arena0[h..2 * h]);
                let want = reference6::conv_residual(&y, &conv, &mut state, taps, part).unwrap();
                let got = arena.read_on(&s).unwrap();
                assert!(max_rel(&got[3 * h..4 * h], &want) < 1e-5, "add {add}");
                assert_eq!(&got[..3 * h], &arena0[..3 * h]);
                assert_eq!(&got[4 * h..], &arena0[4 * h..]);
                assert!(max_rel(&dstate.read_on(&s).unwrap(), &state) < 1e-5);
            }
        }

        // The routed experts: w13 gate, up and activation; then w2, the
        // weighted sum, the convolution and the residual. A route past the
        // experts; one row block partial; the real model's k and ffn too.
        for bits in [LowBits::Q3, LowBits::Q2] {
            for (k, f, experts) in [(512_usize, 40_usize, 5_usize), (2304, 1152, 3)] {
                let w13 = bank(bits, experts, 2 * f, k, 5 + k as u32);
                let (qw, sb) = stacked(&w13);
                let d13 = LowBitBank6::upload(&ctx, &k6, &s, bits, (experts, 2 * f, k), &qw, &sb)
                    .unwrap();
                let idx = [2_u32, 0, 9, 1];
                let d_idx = DeviceSlice::upload(&ctx, &idx).unwrap();
                let x = noise(7, k);
                let act = zeros(idx.len() * f);
                k6.moe_w13_situ(&s, &d13, &d_idx, &up(&x), &act, 4.0, 25.0)
                    .unwrap();
                let want = reference6::moe_w13_situ(&w13, &idx, &x, 4.0, 25.0).unwrap();
                let got = act.read_on(&s).unwrap();
                let e = max_scaled(&got, &want);
                assert!(e < 2e-5, "{bits:?} {k} w13: {e:e}");
                assert!(got[2 * f..3 * f].iter().all(|&v| v == 0.0));
                // w2 over the same routes: rows = hidden k, columns f.
                if !f.is_multiple_of(128) {
                    continue;
                }
                let w2 = bank(bits, experts, k, f, 9 + k as u32);
                let (qw, sb) = stacked(&w2);
                let d2 =
                    LowBitBank6::upload(&ctx, &k6, &s, bits, (experts, k, f), &qw, &sb).unwrap();
                let wts = [0.7_f32, -1.25, 3.0, 0.5];
                let conv = noise(12, taps * k);
                let mut state = noise(13, (taps - 1) * k);
                let arena0 = noise(14, 3 * k);
                let (dconv, dstate, arena) = (up(&conv), up(&state), up(&arena0));
                let c = ConvResidual {
                    conv: &dconv,
                    state: &dstate,
                    arena: &arena,
                    taps,
                    part: 0,
                    new: 2,
                    add: true,
                };
                let partial = zeros(idx.len() * k);
                k6.moe_w2_conv_res(&s, &d2, (&d_idx, &up(&wts)), &up(&want), &partial, c)
                    .unwrap();
                let sum = reference6::moe_w2_sum(&w2, &idx, &wts, &want).unwrap();
                let want2 =
                    reference6::conv_residual(&sum, &conv, &mut state, taps, Some(&arena0[..k]))
                        .unwrap();
                let got = arena.read_on(&s).unwrap();
                let e = max_scaled(&got[2 * k..], &want2);
                assert!(e < 1e-5, "{bits:?} {k} w2: {e:e}");
                assert_eq!(&got[..2 * k], &arena0[..2 * k]);
            }
        }

        // The input stage: a mix of three sources, the partial row alone,
        // and a mix with the loop controller's gate (rank 16 and 64).
        for (h, rank) in [(512_usize, 16_usize), (2304, 64)] {
            let rows_n = 6;
            let arena_host = noise(21 + h as u32, rows_n * h)
                .iter()
                .map(|v| v * 2.0)
                .collect::<Vec<_>>();
            let arena = up(&arena_host);
            let list = RowList::upload(&ctx, &[4, 1, 5, 0, 2, 3]).unwrap();
            let queries = noise(22, 3 * h);
            let msgq = noise(23, 4 * h);
            let norm = noise(24, 3 * h)
                .iter()
                .map(|v| 1.0 + 0.2 * v)
                .collect::<Vec<_>>();
            let gates = 4;
            let down: Vec<u16> = noise(25, gates * rank * 2 * h)
                .iter()
                .map(|&v| f32_to_bf16(v * 0.2))
                .collect();
            let gain: Vec<u16> = noise(26, gates * h * rank)
                .iter()
                .map(|&v| f32_to_bf16(v * 0.5))
                .collect();
            let forget: Vec<u16> = noise(27, gates * h * rank)
                .iter()
                .map(|&v| f32_to_bf16(v * 0.5))
                .collect();
            let (dq, dmq, dn) = (up(&queries), up(&msgq), up(&norm));
            let (dd, dg, df) = (
                DeviceSlice::upload(&ctx, &down).unwrap(),
                DeviceSlice::upload(&ctx, &gain).unwrap(),
                DeviceSlice::upload(&ctx, &forget).unwrap(),
            );
            let row = |r: usize| &arena_host[r * h..(r + 1) * h];
            let scratch = GateScratch::new(&ctx, 3, h, rank).unwrap();
            // Cases: a mix; the partial row; a mix and the gate; the
            // partial row and the gate.
            for case in 0..4 {
                let gated = case >= 2;
                let out = zeros(3 * h);
                let gate = gated.then_some(GateOperands {
                    queries: &dmq,
                    mix: (3, 3),
                    g0: 1,
                    down: &dd,
                    gain: &dg,
                    forget: &df,
                    gates,
                    rank,
                });
                let mix = if case % 2 == 1 { (0, 0) } else { (0, 3) };
                let input = InputStage {
                    arena: &arena,
                    rows: &list,
                    queries: &dq,
                    q0: 0,
                    mix,
                    part_row: 2,
                    norm: &dn,
                    out: &out,
                    blocks: 3,
                    hidden: h,
                    eps: 1e-6,
                    mix_eps: RESIDUAL_EPSILON,
                    normalize: true,
                };
                match gate {
                    Some(g) => {
                        k6.gated_input(&s, input, g, &scratch).unwrap();
                        // An unnormalized mix cannot carry the gate.
                        let plain = InputStage {
                            normalize: false,
                            ..input
                        };
                        assert!(k6.gated_input(&s, plain, g, &scratch).is_err());
                    }
                    None => k6.input_stage(&s, input).unwrap(),
                }
                let got = out.read_on(&s).unwrap();
                for b in 0..3 {
                    let srcs: Vec<&[f32]> = if case % 2 == 1 {
                        Vec::new()
                    } else {
                        vec![row(4), row(1), row(5)]
                    };
                    let g = b + 1;
                    let gate_ref = gated.then(|| {
                        (
                            vec![row(0), row(2), row(3)],
                            &msgq[g * h..(g + 1) * h],
                            (
                                &down[g * rank * 2 * h..(g + 1) * rank * 2 * h],
                                &gain[g * h * rank..(g + 1) * h * rank],
                                &forget[g * h * rank..(g + 1) * h * rank],
                            ),
                        )
                    });
                    let want = reference6::input_stage(
                        &srcs,
                        row(2),
                        &queries[b * h..(b + 1) * h],
                        true,
                        gate_ref
                            .as_ref()
                            .map(|(ms, mq, mats)| (ms.as_slice(), *mq, *mats, rank)),
                        &norm[b * h..(b + 1) * h],
                        1e-6,
                    )
                    .unwrap();
                    let e = max_rel(&got[b * h..(b + 1) * h], &want);
                    assert!(e < 1e-4, "h {h} case {case} row {b}: {e:e}");
                }
            }
        }

        // The query, K, V, relative-table and sink post-processing: a local
        // layer (fixed taps, tau 1) and a global one (projected taps, the
        // cursor's tau).
        let (heads, kvh, taps, d_rel) = (4_usize, 2_usize, 4_usize, 16_usize);
        let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
        let taus = TauTable::new(&ctx, 0.5, 4.0, 64).unwrap();
        let cursor = DecodeCursor::new(&ctx).unwrap();
        cursor.set(37).unwrap();
        for (dynamic, range) in [(false, 6_usize), (true, 10)] {
            let total = qw + 2 * kvw + heads * d_rel + 2 * kvh * taps + heads + 3;
            let proj = noise(31, total).iter().map(|v| v * 3.0).collect::<Vec<_>>();
            let offs = [
                3,
                3 + qw,
                3 + qw + kvw,
                3 + qw + 2 * kvw,
                3 + qw + 2 * kvw + heads * d_rel,
                3 + qw + 2 * kvw + heads * d_rel + kvh * taps,
                3 + qw + 2 * kvw + heads * d_rel + 2 * kvh * taps,
            ];
            let q_scale = noise(32, qw)
                .iter()
                .map(|v| 1.0 + 0.3 * v)
                .collect::<Vec<_>>();
            let k_conv = noise(33, taps * kvw);
            let v_conv = noise(34, taps * kvw);
            let mut ks = noise(35, (taps - 1) * kvw);
            let mut vs = noise(36, (taps - 1) * kvw);
            let rel_scale = noise(37, heads * d_rel)
                .iter()
                .map(|v| 1.0 + 0.5 * v)
                .collect::<Vec<_>>();
            let rel_proj = noise(38, d_rel * range);
            let (dks, dvs) = (up(&ks), up(&vs));
            let (qo, ko, vo, ro, so) = (
                zeros(qw),
                zeros(kvw),
                zeros(kvw),
                zeros(heads * range),
                zeros(heads),
            );
            let (dproj, dqs, dkc, dvc, drs, drp) = (
                up(&proj),
                up(&q_scale),
                up(&k_conv),
                up(&v_conv),
                up(&rel_scale),
                up(&rel_proj),
            );
            k6.qkv_post(
                &s,
                QkvPost {
                    proj: &dproj,
                    offsets: offs,
                    q_scale: &dqs,
                    k_conv: &dkc,
                    v_conv: &dvc,
                    k_state: &dks,
                    v_state: &dvs,
                    rel_scale: &drs,
                    rel_proj: &drp,
                    q_out: &qo,
                    k_out: &ko,
                    v_out: &vo,
                    rel_out: &ro,
                    sink_out: &so,
                    tau: dynamic.then_some((&taus, &cursor)),
                    cursor: &cursor,
                    taus: &taus,
                    heads,
                    kv_heads: kvh,
                    taps,
                    dynamic,
                    range,
                    d_rel,
                    qk_clip: 5.0,
                    rel_clip: 2.0,
                    eps: 1e-6,
                },
            )
            .unwrap();
            let tau = if dynamic {
                f64::from(log_scale_tau(0.5, 4.0, 37))
            } else {
                1.0
            };
            let sl = |o: usize, n: usize| &proj[o..o + n];
            let want = reference6::qkv_post(
                (
                    sl(offs[0], qw),
                    sl(offs[1], kvw),
                    sl(offs[2], kvw),
                    sl(offs[3], heads * d_rel),
                    dynamic.then(|| sl(offs[4], kvh * taps)),
                    dynamic.then(|| sl(offs[5], kvh * taps)),
                    sl(offs[6], heads),
                ),
                &q_scale,
                (&k_conv, &v_conv),
                (&mut ks, &mut vs),
                (&rel_scale, &rel_proj),
                (heads, kvh, taps, range, d_rel),
                (5.0, 2.0, 1e-6),
                tau,
            )
            .unwrap();
            for (what, d, w) in [
                ("q", &qo, &want.0),
                ("k", &ko, &want.1),
                ("v", &vo, &want.2),
                ("rel", &ro, &want.3),
                ("sink", &so, &want.4),
            ] {
                let e = max_rel(&d.read_on(&s).unwrap(), w);
                assert!(e < 1e-5, "dynamic {dynamic} {what}: {e:e}");
            }
            assert_eq!(dks.read_on(&s).unwrap(), ks);
            assert_eq!(dvs.read_on(&s).unwrap(), vs);
        }

        // Split-K stage two and the gate, bit for bit against Phase 3's
        // merge then Phase 4's sigmoid gate.
        let k3 = Inkling2P3Kernels::load(&ctx).unwrap();
        let k4 = Inkling2P4Kernels::load(&ctx).unwrap();
        let k5 = Inkling2P5Kernels::load(&ctx).unwrap();
        let cache = Q8KvCache::zeroed(&ctx, kvh, 16).unwrap();
        for pos in 0..9_u32 {
            let kn = up(&noise(50 + pos, kvw));
            let vn = up(&noise(60 + pos, kvw));
            k3.kv_append(&s, &kn, &vn, &cache, pos).unwrap();
        }
        cursor.set(8).unwrap();
        let scratch = SplitKScratch::new(&ctx, heads, 3).unwrap();
        let (q, rel, sink) = (
            up(&noise(70, qw)),
            up(&noise(71, heads * 5)),
            up(&noise(72, heads)),
        );
        let shape = CursorAttention {
            heads,
            kv_heads: kvh,
            capacity: 16,
            distances: 5,
            scale: (1.0 / (HEAD_DIM as f64).sqrt()) as f32,
            window: 0,
        };
        let (merged, gated, fused) = (zeros(qw), zeros(qw), zeros(qw));
        let gate_buf = up(&noise(73, qw + 11));
        let gate_only = up(&noise(73, qw + 11)[11..]);
        k5.rel_attn_decode_splitk_cursor(
            &s,
            &k3,
            &q,
            KvRef::Q8(&cache),
            &rel,
            &sink,
            &merged,
            &scratch,
            shape,
            &cursor,
        )
        .unwrap();
        k4.swiglu(&s, &gate_only, &merged, &gated, true).unwrap();
        k6.attn_merge_gate(&s, &scratch, &sink, &gate_buf, 11, &fused)
            .unwrap();
        let (a, b) = (gated.read_on(&s).unwrap(), fused.read_on(&s).unwrap());
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));

        // The head, its soft cap and the greedy token (a tie, a NaN).
        let (rows, kh) = (5_000_usize, 128_usize);
        let mut w = noise(80, rows * kh);
        for v in &mut w[1234 * kh..1235 * kh] {
            *v = 1.0;
        }
        for v in &mut w[4321 * kh..4322 * kh] {
            *v = 1.0;
        }
        let x = noise(81, kh)
            .iter()
            .map(|v| v.abs() * 4.0)
            .collect::<Vec<_>>();
        let q8 = Q8HostMatrix::quantize(rows, kh, &w).unwrap();
        let bf: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
        for m in [
            ProjMatrix::Q8(Q8Matrix::upload(&ctx, &q8).unwrap()),
            ProjMatrix::Bf16(Bf16Matrix::upload(&ctx, rows, kh, &bf).unwrap()),
        ] {
            let parts = HeadParts::new(&ctx, rows).unwrap();
            let logits = zeros(rows);
            let (id, best) = (DeviceSlice::<u32>::zeroed(&ctx, 1).unwrap(), zeros(1));
            k6.head_argmax(&s, &m, &up(&x), &logits, &parts, (&id, &best), 30.0)
                .unwrap();
            let raw = match &m {
                ProjMatrix::Q8(_) => reference::q8_0_gemv(&q8, &x).unwrap(),
                ProjMatrix::Bf16(_) => reference::bf16_gemv(&bf, rows, kh, &x).unwrap(),
            };
            let (capped, want_id, _) = reference4::logit_softcap_argmax(&raw, 30.0);
            let got = logits.read_on(&s).unwrap();
            // Phase 4's soft cap tolerance (the same ex2 tanh): 1e-4 absolute.
            let e = got
                .iter()
                .zip(&capped)
                .map(|(&g, &w)| (f64::from(g) - f64::from(w)).abs())
                .fold(0.0, f64::max);
            assert!(e <= 1e-4, "head {e:e}");
            // The device's own capped row ranks its own way: first maximum.
            let mut dev_best = (0_usize, f32::NEG_INFINITY);
            for (i, &v) in got.iter().enumerate() {
                if v > dev_best.1 {
                    dev_best = (i, v);
                }
            }
            assert_eq!(id.read_on(&s).unwrap()[0] as usize, dev_best.0);
            assert_eq!(best.read_on(&s).unwrap()[0], dev_best.1);
            assert!(want_id == 1234 || want_id == 4321);
        }
        let _ = reference5::lowbit_gemv;
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

#[test]
fn the_q8_attention_repack_quantizes_exactly_the_six_projections() {
    use super::repack::{ATTN_Q8_STEMS, AttnQuant, layer_tensor_out};
    let (rows, k) = (5_usize, 128_usize);
    let w = noise(90, rows * k);
    let raw: Vec<u8> = w
        .iter()
        .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
        .collect();
    let widened: Vec<f32> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
        .collect();
    for stem in ATTN_Q8_STEMS {
        let name = format!("model.llm.layers.3.attn.{stem}.weight");
        let (out, rel) = layer_tensor_out(
            &name,
            SafeDtype::BF16,
            vec![rows, k],
            raw.clone(),
            AttnQuant::Q8,
        )
        .unwrap();
        let names: Vec<&str> = out.iter().map(|t| t.name.as_str()).collect();
        let base = format!("model.llm.layers.3.attn.{stem}.q8");
        assert_eq!(
            names,
            [
                format!("{base}.q"),
                format!("{base}.scales"),
                format!("{base}.biases")
            ]
        );
        assert_eq!(
            out[0].data,
            Q8HostMatrix::quantize(rows, k, &widened).unwrap().q()
        );
        assert_eq!(out[1].shape, [rows, k / 64]);
        let rel = rel.unwrap();
        assert!(rel > 0.0 && rel < 1e-4, "{stem}: {rel}");
        // BF16 attention keeps it verbatim.
        let (same, none) = layer_tensor_out(
            &name,
            SafeDtype::BF16,
            vec![rows, k],
            raw.clone(),
            AttnQuant::Bf16,
        )
        .unwrap();
        assert!(none.is_none() && same.len() == 1 && same[0].data == raw);
        // A listed projection of another dtype is refused, not copied.
        assert!(
            layer_tensor_out(
                &name,
                SafeDtype::F32,
                vec![rows, k / 2],
                raw.clone(),
                AttnQuant::Q8
            )
            .is_err()
        );
    }
    // Other tensors pass through: the sink and taps, norms, the experts.
    for name in [
        "model.llm.layers.3.attn.attn_sink_proj.weight",
        "model.llm.layers.3.attn.k_sconv.weight_proj",
        "model.llm.layers.3.mlp.gate.weight",
        "model.llm.unembed.weight",
        "model.llm.layers.3.attn.wq_du.bias",
    ] {
        let (out, rel) = layer_tensor_out(
            name,
            SafeDtype::BF16,
            vec![rows, k],
            raw.clone(),
            AttnQuant::Q8,
        )
        .unwrap();
        assert!(
            rel.is_none() && out.len() == 1 && out[0].name == name,
            "{name}"
        );
    }
}
