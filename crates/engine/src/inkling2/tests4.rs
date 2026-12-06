//! The Phase 4 suite: the PTX text's structure, header and exact `.entry`
//! signatures, its approximate-instruction budget and guards, the Phase 2
//! and Phase 3 texts pinned unchanged, known answers for every `f64`
//! reference, and (on a host with CUDA) every kernel against its reference.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "test fixtures over small constant shapes"
)]

use super::host::Nvfp4HostMatrix;
use super::p4::{
    HeadNorm, HeadRope, HeadWeight, INKLING2_P4_PTX, Inkling2P4Kernels, MixSources, Nvfp4Bank,
    P4_ENTRIES, RelTable, RopeTable, RowList, log_scale_tau,
};
use super::reference4::{self, HeadNormRef};
use super::*;

fn close(a: f32, b: f64, tol: f64) -> bool {
    (f64::from(a) - b).abs() <= tol
}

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
    let text = INKLING2_P4_PTX.text();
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

#[test]
fn p4_ptx_declares_the_ten_entries_with_their_exact_signatures() {
    let text = INKLING2_P4_PTX.text();
    assert!(text.is_ascii());
    assert!(text.contains(".version 7.8\n.target sm_80\n.address_size 64\n"));
    let entries = parse_entries(text).unwrap();
    let expected: Vec<(String, Vec<KernelParam>)> = P4_ENTRIES
        .iter()
        .map(|e| (e.name.to_owned(), e.params.to_vec()))
        .collect();
    assert_eq!(entries, expected);
    // Spelled out once more, independently of P4_ENTRIES.
    assert_eq!(
        entries.iter().map(|e| e.0.as_str()).collect::<Vec<_>>(),
        [
            "bf16_embed_lookup_f32",
            "attn_res_mix_f32",
            "head_rmsnorm_rope_f32",
            "moe_nvfp4_gemv_f32",
            "moe_weighted_accum_f32",
            "swiglu_f32",
            "logit_softcap_argmax_f32",
            "row_copy_f32",
            "message_gate_f32",
            "rel_clip_table_f32",
        ]
    );
    assert_eq!(
        entries[1].1,
        [P, P, P, P, U32, U32, U32, U32, F32, F32, U32]
    );
    assert_eq!(
        entries[2].1,
        [P, P, P, P, U32, U32, U32, U32, U32, F32, F32, F32]
    );
    assert_eq!(entries[3].1, [P, P, P, P, P, P, U32, U32, U32, U32, U32]);
    assert_eq!(entries[6].1, [P, P, P, U32, F32]);
    assert_eq!(entries[9].1, [P, P, P, P, U32, U32, U32, F32, F32]);
}

#[test]
fn p2_and_p3_texts_are_byte_for_byte_as_reviewed() {
    let p2 = INKLING2_PTX.text();
    let p3 = INKLING2_P3_PTX.text();
    assert_eq!(p2.len(), 32_046);
    assert_eq!(p3.len(), 27_034);
    assert_eq!(
        hex(&crate::sha256::sha256(p2.as_bytes())),
        "2f369f48cb55d3b9dcde4e455395b46f24d87b7a551b3cb2bcd988fe94e1acba"
    );
    assert_eq!(
        hex(&crate::sha256::sha256(p3.as_bytes())),
        "a23fd75b301f44a526d53e3c00b4eae48f6011e3665bd37d01e2bbdc581c9050"
    );
    assert_ne!(INKLING2_P4_PTX.label(), INKLING2_P3_PTX.label());
    assert_ne!(INKLING2_P4_PTX.label(), INKLING2_PTX.label());
}

#[test]
fn p4_ptx_uses_only_ex2_approx_and_pins_its_count() {
    let text = INKLING2_P4_PTX.text();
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
    // Every approximate instruction is an ex2.approx.ftz.f32.
    assert_eq!(
        text.matches(".approx").count(),
        text.matches("ex2.approx.ftz.f32").count()
    );
    for (name, ex2) in [
        ("bf16_embed_lookup_f32", 0),
        ("attn_res_mix_f32", 1),
        ("head_rmsnorm_rope_f32", 0),
        ("moe_nvfp4_gemv_f32", 0),
        ("moe_weighted_accum_f32", 0),
        ("swiglu_f32", 1),
        ("logit_softcap_argmax_f32", 1),
        ("row_copy_f32", 0),
        ("message_gate_f32", 2),
        ("rel_clip_table_f32", 0),
    ] {
        assert_eq!(
            body(name).matches("ex2.approx.ftz.f32").count(),
            ex2,
            "{name}"
        );
    }
    assert_eq!(text.matches("ex2.approx.ftz.f32").count(), 5);
    // The roots, reciprocals and divisions are round-to-nearest.
    assert!(body("attn_res_mix_f32").contains("sqrt.rn.f32"));
    assert!(body("attn_res_mix_f32").contains("rcp.rn.f32"));
    assert!(body("head_rmsnorm_rope_f32").contains("sqrt.rn.f32"));
    assert!(body("logit_softcap_argmax_f32").contains("div.rn.f32"));
    assert!(body("swiglu_f32").contains("div.rn.f32"));
    assert!(body("rel_clip_table_f32").contains("sqrt.rn.f32"));
    assert!(body("rel_clip_table_f32").contains("div.rn.f32"));
}

#[test]
fn p4_every_block_or_thread_index_is_bounds_guarded() {
    for (name, guard) in [
        (
            "bf16_embed_lookup_f32",
            "mad.lo.u32 \t%r7, %r4, %r5, %r6;\n\tsetp.ge.u32 \t%p1, %r7, %r2;\n\t@%p1 bra \tEMB_END;",
        ),
        (
            "attn_res_mix_f32",
            "mov.u32 \t%r6, %ctaid.x;\n\tsetp.ne.u32 \t%p1, %r6, 0;\n\t@%p1 bra \tMIX_END;",
        ),
        (
            "head_rmsnorm_rope_f32",
            "mov.u32 \t%r6, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r6, %r1;\n\t@%p1 bra \tHN_END;",
        ),
        (
            "moe_nvfp4_gemv_f32",
            "mov.u32 \t%r4, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r4, %r2;\n\t@%p1 bra \tMF_END;",
        ),
        (
            "moe_nvfp4_gemv_f32",
            "mov.u32 \t%r32, %ctaid.y;\n\tsetp.ge.u32 \t%p1, %r32, %r30;\n\t@%p1 bra \tMF_END;",
        ),
        (
            "moe_nvfp4_gemv_f32",
            "setp.ge.u32 \t%p1, %r33, %r1;\n\t@%p1 bra \tMF_ZERO;",
        ),
        (
            "moe_weighted_accum_f32",
            "mad.lo.u32 \t%r6, %r3, %r4, %r5;\n\tsetp.ge.u32 \t%p1, %r6, %r2;\n\t@%p1 bra \tMW_END;",
        ),
        (
            "swiglu_f32",
            "mad.lo.u32 \t%r6, %r3, %r4, %r5;\n\tsetp.ge.u32 \t%p1, %r6, %r1;\n\t@%p1 bra \tSW_END;",
        ),
        (
            "logit_softcap_argmax_f32",
            "mov.u32 \t%r2, %ctaid.x;\n\tsetp.ne.u32 \t%p1, %r2, 0;\n\t@%p1 bra \tLC_END;",
        ),
        (
            "row_copy_f32",
            "mad.lo.u32 \t%r7, %r4, %r5, %r6;\n\tsetp.ge.u32 \t%p1, %r7, %r1;\n\t@%p1 bra \tRC_END;",
        ),
        (
            "message_gate_f32",
            "mad.lo.u32 \t%r5, %r2, %r3, %r4;\n\tsetp.ge.u32 \t%p1, %r5, %r1;\n\t@%p1 bra \tMG_END;",
        ),
        (
            "rel_clip_table_f32",
            "mov.u32 \t%r4, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r4, %r1;\n\t@%p1 bra \tRT_END;",
        ),
        (
            "rel_clip_table_f32",
            "setp.ge.u32 \t%p2, %r8, %r3;\n\t@%p2 bra \tRT_END;",
        ),
        (
            "bf16_embed_lookup_f32",
            "setp.ge.u32 \t%p2, %r8, %r1;\n\t@%p2 bra \tEMB_STORE;",
        ),
        (
            "attn_res_mix_f32",
            "setp.gt.u32 \t%p1, %r2, 64;\n\t@%p1 bra \tMIX_END;",
        ),
    ] {
        assert!(body(name).contains(guard), "{name}: {guard}");
    }
    for e in P4_ENTRIES {
        assert_eq!(body(e.name).matches("ret;").count(), 1, "{}", e.name);
    }
    // The kernels with a barrier never return before it except uniformly
    // (a block guard or a parameter test): no %tid.x guard precedes a
    // bar.sync.
    for name in ["attn_res_mix_f32", "head_rmsnorm_rope_f32"] {
        let b = body(name);
        let first_bar = b.find("bar.sync").unwrap();
        assert!(!b[..first_bar].contains("setp.ge.u32 \t%p1, %r7"), "{name}");
    }
}

#[test]
fn p4_references_known_answers() {
    // The embedding row, and zeros past the vocabulary.
    let table = [f32_to_bf16(1.5), f32_to_bf16(-2.0), f32_to_bf16(0.25), 0];
    assert_eq!(
        reference4::embed_lookup(&table, 2, 2, 1).unwrap(),
        [0.25, 0.0]
    );
    assert_eq!(
        reference4::embed_lookup(&table, 2, 2, 9).unwrap(),
        [0.0, 0.0]
    );

    // Go TestResidualMixUnnormalizedValues: two constant blocks (2 and 8)
    // and a zero query give equal weights, so the raw mix is 5.
    let a = vec![2.0_f32; 64];
    let b = vec![8.0_f32; 64];
    let q = vec![0.0_f32; 64];
    let raw = reference4::attn_res_mix(&[&a, &b], &q, false).unwrap();
    assert!(raw.iter().all(|&v| close(v, 5.0, 1e-6)));
    // Normalized, both blocks are all ones (up to the epsilon).
    let normed = reference4::attn_res_mix(&[&a, &b], &q, true).unwrap();
    assert!(normed.iter().all(|&v| close(v, 1.0, 1e-6)));
    // Go TestResidualMixPreservesIndependentQueries, width 2: blocks (3, 0)
    // and (0, 4), query (1, 0): logits sqrt(2) / sqrt(2) = 1 and 0, so the
    // normed mix is (sqrt 2 sigmoid(1), sqrt 2 (1 - sigmoid(1))).
    let mixed = reference4::attn_res_mix(&[&[3.0, 0.0], &[0.0, 4.0]], &[1.0, 0.0], true).unwrap();
    let high = std::f64::consts::SQRT_2 / (1.0 + (-1.0f64).exp());
    assert!(close(mixed[0], high, 1e-5));
    assert!(close(mixed[1], std::f64::consts::SQRT_2 - high, 1e-5));
    assert!(reference4::attn_res_mix(&[], &q, true).is_err());

    // Head norm: an RMS-normed constant head is all ones; a clip of 2 on
    // that head (norm sqrt(128)) scales it by 2 / sqrt(128); a 90 degree
    // rotation swaps the halves.
    let head = vec![3.0_f32; 128];
    let base = HeadNormRef {
        rmsnorm: true,
        eps: 0.0,
        weight: None,
        clip: 0.0,
        tau: 1.0,
        rope: None,
    };
    let y = reference4::head_norm(&head, base).unwrap();
    assert!(y.iter().all(|&v| close(v, 1.0, 1e-7)));
    let clipped = reference4::head_norm(&head, HeadNormRef { clip: 2.0, ..base }).unwrap();
    assert!(close(clipped[0], 2.0 / (128.0_f64.sqrt() + 1e-6), 1e-7));
    let unclipped = reference4::head_norm(
        &head,
        HeadNormRef {
            clip: 100.0,
            ..base
        },
    )
    .unwrap();
    assert!(close(unclipped[5], 1.0, 1e-7));
    let mut x = vec![0.0_f32; 128];
    x[0] = 1.0;
    // pos 1, rope_dim 2: angle 1 radian on the pair (0, 1).
    let r = reference4::head_norm(
        &x,
        HeadNormRef {
            rmsnorm: false,
            rope: Some((2, 1, 10_000.0)),
            ..base
        },
    )
    .unwrap();
    assert!(close(r[0], 1.0_f64.cos(), 1e-7));
    assert!(close(r[1], 1.0_f64.sin(), 1e-7));
    assert_eq!(r[2], 0.0);
    // The per-head weight and tau.
    let w: Vec<f32> = (0..256).map(|i| if i < 128 { 1.0 } else { 0.5 }).collect();
    let two = vec![1.0_f32; 256];
    let y = reference4::head_norm(
        &two,
        HeadNormRef {
            rmsnorm: false,
            weight: Some((&w, true)),
            tau: 3.0,
            ..base
        },
    )
    .unwrap();
    assert_eq!((y[0], y[200]), (3.0, 1.5));
    assert!(reference4::head_norm(&[1.0; 100], base).is_err());

    // Log scaling: 1 off, 1 below the floor, 1 + ln 2 at twice it.
    assert_eq!(log_scale_tau(0.0, 128.0, 1000), 1.0);
    assert_eq!(log_scale_tau(0.5, 128.0, 10), 1.0);
    assert!(close(
        log_scale_tau(1.0, 128.0, 255),
        1.0 + 2.0_f64.ln(),
        1e-7
    ));
    assert_eq!(reference4::log_scale(1.0, 128.0, 255), 1.0 + 2.0_f64.ln());

    // The RoPE table: position 0 is (1, 0); position 2, pair 0 is angle 2.
    let t = RopeTable::values(3, 4, 10_000.0).unwrap();
    assert_eq!(t.len(), 3 * 2 * 2);
    assert_eq!((t[0], t[1]), (1.0, 0.0));
    assert!(close(t[8], 2.0_f64.cos(), 1e-7));
    assert!(close(t[11], (2.0 * 0.01_f64).sin(), 1e-7));
    assert!(RopeTable::values(3, 3, 10_000.0).is_err());
    assert!(RopeTable::values(3, 130, 10_000.0).is_err());

    // SwiGLU and the attention gate.
    let y = reference4::swiglu(&[2.0, 0.0], &[3.0, 7.0], false).unwrap();
    assert!(close(y[0], 6.0 / (1.0 + (-2.0f64).exp()), 1e-6));
    assert_eq!(y[1], 0.0);
    let y = reference4::swiglu(&[0.0], &[7.0], true).unwrap();
    assert_eq!(y[0], 3.5);

    // The soft cap and the argmax: ties to the lower id, NaN lowest.
    let (capped, id, best) = reference4::logit_softcap_argmax(&[1.0, 90.0, f32::NAN, 90.0], 30.0);
    assert!(close(capped[0], 30.0 * (1.0_f64 / 30.0).tanh(), 1e-7));
    assert_eq!((id, best), (1, capped[1]));
    let (_, id, best) = reference4::logit_softcap_argmax(&[f32::NAN, f32::NAN], 0.0);
    assert_eq!((id, best), (0, f32::NEG_INFINITY));

    // The weighted sum and the message gate.
    let y = reference4::moe_weighted_accum(&[1.0, 2.0, 10.0, 20.0], &[0.5, 0.25], 2).unwrap();
    assert_eq!(y, [3.0, 6.0]);
    let y = reference4::message_gate(&[2.0], &[3.0], &[0.0], &[0.0]).unwrap();
    assert_eq!(y, [2.0]);
    let y = reference4::message_gate(&[2.0], &[3.0], &[50.0], &[50.0]).unwrap();
    assert!(close(y[0], 3.0, 1e-6));

    // The relative table: head 0's v = (3, 4) * (1, 1) has norm 5, clipped
    // to 1 gives (0.6, 0.8), times tau 2 gives (1.2, 1.6); head 1's v =
    // (0.3, 0.4) * (2, 0.5) = (0.6, 0.2) is under the clip. proj [2, 3].
    let r = [3.0, 4.0, 0.3, 0.4];
    let scale = [1.0, 1.0, 2.0, 0.5];
    let proj = [1.0, 0.0, 2.0, 0.0, 1.0, -1.0];
    let y = reference4::rel_clip_table(&r, &scale, &proj, (2, 2, 3), 1.0, 2.0).unwrap();
    let want = [1.2, 1.6, 2.4 - 1.6, 1.2, 0.4, 2.4 - 0.4];
    for (g, w) in y.iter().zip(want) {
        assert!(close(*g, w, 1e-6), "{g} {w}");
    }
    // No clip at 0.
    let y = reference4::rel_clip_table(&r, &scale, &proj, (2, 2, 3), 0.0, 1.0).unwrap();
    assert!(close(y[0], 3.0, 1e-6) && close(y[1], 4.0, 1e-6));
    assert!(reference4::rel_clip_table(&r, &scale, &proj, (2, 2, 4), 1.0, 1.0).is_err());
}

fn max_err(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(&g, &w)| {
            if g.is_nan() || w.is_nan() {
                f64::INFINITY
            } else {
                (f64::from(g) - f64::from(w)).abs()
            }
        })
        .fold(0.0, f64::max)
}

/// Every Phase 4 kernel against its `f64` reference on the device, within
/// 1e-4 (the moves bit for bit). Skips on a host without CUDA.
#[test]
fn p4_kernels_match_their_references_on_the_device() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let tol = 1e-4;
    {
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let k4 = Inkling2P4Kernels::load(&ctx).unwrap();
        for f in k4.functions() {
            assert_eq!(f.local_bytes().unwrap(), 0, "{}", f.name());
        }
        let up = |v: &[f32]| DeviceSlice::upload(&ctx, v).unwrap();
        let zeros = |n: usize| DeviceSlice::<f32>::zeroed(&ctx, n).unwrap();

        // Embedding: an id on the device, and one past the vocabulary.
        let (vocab, hidden) = (40, 264);
        let bits: Vec<u16> = noise(3, vocab * hidden)
            .iter()
            .map(|&v| f32_to_bf16(v * 4.0))
            .collect();
        let table = Bf16Matrix::upload(&ctx, vocab, hidden, &bits).unwrap();
        let ids = DeviceSlice::upload(&ctx, &[7_u32, 41]).unwrap();
        let out = zeros(hidden);
        for (slot, id) in [(0, 7), (1, 41)] {
            k4.embed_lookup(&s, &table, &ids, slot, &out).unwrap();
            s.synchronize().unwrap();
            let want = reference4::embed_lookup(&bits, vocab, hidden, id).unwrap();
            assert_eq!(out.read().unwrap(), want, "embed id {id}");
        }

        // The residual mix over rows of an arena, out of order, both value
        // modes, one to five sources.
        let hidden = 520;
        let arena_v: Vec<f32> = noise(5, 6 * hidden).iter().map(|v| v * 3.0).collect();
        let arena = up(&arena_v);
        let rows = RowList::upload(&ctx, &[4, 0, 5, 2, 1, 3]).unwrap();
        let queries_v = noise(9, 2 * hidden);
        let queries = up(&queries_v);
        let out = zeros(hidden);
        for n in [1, 2, 5] {
            for normalize in [false, true] {
                k4.attn_res_mix(
                    &s,
                    MixSources {
                        arena: &arena,
                        rows: &rows,
                        first: 1,
                        n,
                    },
                    &queries,
                    1,
                    &out,
                    normalize,
                )
                .unwrap();
                s.synchronize().unwrap();
                let srcs: Vec<&[f32]> = rows.rows()[1..=n]
                    .iter()
                    .map(|&r| &arena_v[r as usize * hidden..(r as usize + 1) * hidden])
                    .collect();
                let want =
                    reference4::attn_res_mix(&srcs, &queries_v[hidden..], normalize).unwrap();
                let e = max_err(&out.read().unwrap(), &want);
                assert!(e <= tol, "mix n {n} normalize {normalize}: {e}");
            }
        }
        assert!(
            k4.attn_res_mix(
                &s,
                MixSources {
                    arena: &arena,
                    rows: &RowList::upload(&ctx, &[6]).unwrap(),
                    first: 0,
                    n: 1
                },
                &queries,
                0,
                &out,
                true
            )
            .is_err()
        );

        // Head norms: Inkling2's query (per-head weight, clip, tau), key
        // (clip), value (RMS norm), and dspark's Q with RoPE, in place.
        let heads = 6;
        let x_v: Vec<f32> = noise(11, heads * 128).iter().map(|v| v * 2.5).collect();
        let w_v: Vec<f32> = noise(12, heads * 128)
            .iter()
            .map(|v| 1.0 + v * 0.5)
            .collect();
        let w1_v: Vec<f32> = noise(13, 128).iter().map(|v| 1.0 + v * 0.5).collect();
        let w = up(&w_v);
        let w1 = up(&w1_v);
        let table = RopeTable::upload(&ctx, 40, 128, 1_000_000.0).unwrap();
        let table64 = RopeTable::upload(&ctx, 40, 64, 10_000.0).unwrap();
        let tau = log_scale_tau(0.7, 4.0, 37);
        let cases: Vec<(HeadNorm<'_>, HeadNormRef<'_>)> = vec![
            (
                HeadNorm {
                    rmsnorm: false,
                    eps: 0.0,
                    weight: Some(HeadWeight {
                        values: &w,
                        per_head: true,
                    }),
                    clip: 4.0,
                    tau,
                    rope: None,
                },
                HeadNormRef {
                    rmsnorm: false,
                    eps: 0.0,
                    weight: Some((&w_v, true)),
                    clip: 4.0,
                    tau: reference4::log_scale(0.7, 4.0, 37),
                    rope: None,
                },
            ),
            (
                HeadNorm {
                    clip: 4.0,
                    ..HeadNorm::none()
                },
                HeadNormRef {
                    rmsnorm: false,
                    eps: 0.0,
                    weight: None,
                    clip: 4.0,
                    tau: 1.0,
                    rope: None,
                },
            ),
            (
                HeadNorm {
                    rmsnorm: true,
                    eps: 1e-6,
                    ..HeadNorm::none()
                },
                HeadNormRef {
                    rmsnorm: true,
                    eps: 1e-6,
                    weight: None,
                    clip: 0.0,
                    tau: 1.0,
                    rope: None,
                },
            ),
            (
                HeadNorm {
                    rmsnorm: true,
                    eps: 1e-6,
                    weight: Some(HeadWeight {
                        values: &w1,
                        per_head: false,
                    }),
                    rope: Some(HeadRope {
                        table: &table,
                        pos: 37,
                    }),
                    ..HeadNorm::none()
                },
                HeadNormRef {
                    rmsnorm: true,
                    eps: 1e-6,
                    weight: Some((&w1_v, false)),
                    clip: 0.0,
                    tau: 1.0,
                    rope: Some((128, 37, 1_000_000.0)),
                },
            ),
            (
                HeadNorm {
                    rope: Some(HeadRope {
                        table: &table64,
                        pos: 29,
                    }),
                    ..HeadNorm::none()
                },
                HeadNormRef {
                    rmsnorm: false,
                    eps: 0.0,
                    weight: None,
                    clip: 0.0,
                    tau: 1.0,
                    rope: Some((64, 29, 10_000.0)),
                },
            ),
        ];
        for (i, (gpu, cpu)) in cases.into_iter().enumerate() {
            let x = up(&x_v);
            k4.head_norm(&s, &x, &x, heads, gpu).unwrap();
            s.synchronize().unwrap();
            let want = reference4::head_norm(&x_v, cpu).unwrap();
            let e = max_err(&x.read().unwrap(), &want);
            assert!(e <= tol, "head norm case {i}: {e}");
        }

        // MoE: 6 experts of 48 x 64, routes 4, 0, 4 (repeated) and 9 (past
        // the experts: zeros); a shared input then per-route inputs.
        let (experts, rows_e, cols) = (6, 48, 64);
        let banks: Vec<Nvfp4HostMatrix> = (0..experts)
            .map(|e| {
                Nvfp4HostMatrix::quantize(rows_e, cols, &noise(20 + e, rows_e * cols)).unwrap()
            })
            .collect();
        let bank = Nvfp4Bank::upload(&ctx, &banks).unwrap();
        let idx_v = [4_u32, 0, 4, 9];
        let idx = DeviceSlice::upload(&ctx, &idx_v).unwrap();
        let xs_v = noise(30, cols);
        let xr_v = noise(31, 4 * cols);
        let y = zeros(4 * rows_e);
        for (per_route, xv) in [(false, &xs_v), (true, &xr_v)] {
            let x = up(xv);
            k4.moe_nvfp4_gemv(&s, &bank, &idx, &x, &y, per_route)
                .unwrap();
            s.synchronize().unwrap();
            let want = reference4::moe_nvfp4_gemv(&banks, &idx_v, xv, per_route).unwrap();
            let e = max_err(&y.read().unwrap(), &want);
            assert!(e <= tol, "moe per_route {per_route}: {e}");
        }

        // The weighted sum.
        let n = 700;
        let down_v = noise(40, 3 * n);
        let wts_v = [0.5_f32, 0.3, 0.2];
        let out = zeros(n);
        k4.moe_weighted_accum(&s, &up(&down_v), &up(&wts_v), &out)
            .unwrap();
        s.synchronize().unwrap();
        let want = reference4::moe_weighted_accum(&down_v, &wts_v, n).unwrap();
        assert!(max_err(&out.read().unwrap(), &want) <= tol);

        // SwiGLU and the gate, over a wide range (overflowing e^-g too).
        let g_v: Vec<f32> = noise(50, 1000).iter().map(|v| v * 120.0).collect();
        let u_v = noise(51, 1000);
        for sigmoid_only in [false, true] {
            let out = zeros(1000);
            k4.swiglu(&s, &up(&g_v), &up(&u_v), &out, sigmoid_only)
                .unwrap();
            s.synchronize().unwrap();
            let want = reference4::swiglu(&g_v, &u_v, sigmoid_only).unwrap();
            let e = max_err(&out.read().unwrap(), &want);
            assert!(e <= tol, "swiglu {sigmoid_only}: {e}");
        }

        // Soft cap and argmax: 5000 logits, two equal maxima (the lower
        // wins), a NaN and infinities; and the cap off.
        let mut l_v: Vec<f32> = noise(60, 5000).iter().map(|v| v * 200.0).collect();
        l_v[17] = f32::NAN;
        l_v[3000] = f32::NEG_INFINITY;
        // Capped, 400 and +inf both become exactly 30 (past |u| = 10): a
        // three-way tie the lowest id (200) wins. Uncapped, the two equal
        // 1e9 tie and 1234 wins.
        for (cap, top, inf_at, want_id) in [(30.0, 400.0_f32, 200, 200), (0.0, 1e9, 4999, 1234)] {
            let mut v = l_v.clone();
            v[4321] = top;
            v[1234] = top;
            v[inf_at] = if cap > 0.0 {
                f32::INFINITY
            } else {
                f32::NEG_INFINITY
            };
            let logits = up(&v);
            let best_id = DeviceSlice::<u32>::zeroed(&ctx, 1).unwrap();
            let best = zeros(1);
            k4.logit_softcap_argmax(&s, &logits, &best_id, &best, cap)
                .unwrap();
            s.synchronize().unwrap();
            let (capped, id, logit) = reference4::logit_softcap_argmax(&v, cap);
            let got = logits.read().unwrap();
            let finite_err = got
                .iter()
                .zip(&capped)
                .filter(|(g, w)| !(g.is_nan() && w.is_nan()))
                .map(|(&g, &w)| {
                    if g == w {
                        0.0
                    } else {
                        (f64::from(g) - f64::from(w)).abs()
                    }
                })
                .fold(0.0, f64::max);
            assert!(finite_err <= tol, "softcap {cap}: {finite_err}");
            assert_eq!(id, want_id);
            assert_eq!(best_id.read().unwrap()[0], id, "argmax cap {cap}");
            assert!(close(best.read().unwrap()[0], f64::from(logit), tol));
        }

        // A row copy between arenas, bit for bit.
        let src_v = noise(70, 3 * 300);
        let dst = zeros(4 * 300);
        k4.row_copy(&s, &up(&src_v), 2, &dst, 3, 300).unwrap();
        s.synchronize().unwrap();
        let got = dst.read().unwrap();
        assert_eq!(got[900..], src_v[600..]);
        assert!(got[..900].iter().all(|&v| v == 0.0));
        assert!(k4.row_copy(&s, &up(&src_v), 3, &dst, 0, 300).is_err());

        // The message gate over a wide range.
        let a = noise(80, 900);
        let m = noise(81, 900);
        let gn: Vec<f32> = noise(82, 900).iter().map(|v| v * 30.0).collect();
        let fg: Vec<f32> = noise(83, 900).iter().map(|v| v * 30.0).collect();
        let out = zeros(900);
        k4.message_gate(&s, &up(&a), &up(&m), &up(&gn), &up(&fg), &out)
            .unwrap();
        s.synchronize().unwrap();
        let want = reference4::message_gate(&a, &m, &gn, &fg).unwrap();
        assert!(max_err(&out.read().unwrap(), &want) <= tol);

        // The relative table at Inkling 2 Mini's shape (24 heads, d_rel 16,
        // 1,024 distances, clip 8), with a clipped and an unclipped scale,
        // and the log scaling.
        // Inkling 2 Mini's rel_extent, a model width
        let (heads, d_rel, range) = (24, 16, 1024);
        let rr: Vec<f32> = noise(90, heads * d_rel).iter().map(|v| v * 6.0).collect();
        let proj_v = noise(91, d_rel * range);
        for (seed, gain, tau) in [(92_u32, 1.0_f32, 1.0_f32), (93, 0.05, 1.37)] {
            let sc: Vec<f32> = noise(seed, heads * d_rel)
                .iter()
                .map(|v| (1.0 + v) * gain)
                .collect();
            let (rd, sd, pd) = (up(&rr), up(&sc), up(&proj_v));
            let out = zeros(heads * range);
            let t = RelTable {
                r: &rd,
                scale: &sd,
                proj: &pd,
                heads,
                d_rel,
                range,
                clip: 8.0,
                tau,
            };
            k4.rel_clip_table(&s, t, &out).unwrap();
            s.synchronize().unwrap();
            let want = reference4::rel_clip_table(
                &rr,
                &sc,
                &proj_v,
                (heads, d_rel, range),
                8.0,
                f64::from(tau),
            )
            .unwrap();
            assert!(max_err(&out.read().unwrap(), &want) <= tol, "seed {seed}");
            let bad = RelTable { range: 1000, ..t };
            assert!(k4.rel_clip_table(&s, bad, &out).is_err());
            let bad = RelTable { tau: f32::NAN, ..t };
            assert!(k4.rel_clip_table(&s, bad, &out).is_err());
        }
    }
    let (live, bytes) = cuda.live_allocations();
    assert_eq!((live, bytes), (0, 0));
    assert!(!cuda.is_poisoned());
}
