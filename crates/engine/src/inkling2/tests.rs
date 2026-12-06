//! The Inkling2 suite without a GPU: the PTX text's structure, header and
//! exact `.entry` signatures, the decoders, and known answers for every
//! `f64` reference.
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
    reason = "test fixtures over small constant shapes"
)]

use super::host::{Nvfp4HostMatrix, Q8HostMatrix};
use super::reference::{self, AttentionShape};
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

/// The body of `.entry name`, from its name to the closing brace.
fn body(name: &str) -> &'static str {
    let text = INKLING2_PTX.text();
    let start = text.find(&format!(".entry {name}(")).unwrap();
    let rest = &text[start..];
    &rest[..rest.find("\n}\n").unwrap()]
}

#[test]
fn ptx_declares_the_seven_entries_with_their_exact_signatures() {
    let text = INKLING2_PTX.text();
    assert!(text.is_ascii());
    assert!(text.contains(".version 7.8\n.target sm_80\n.address_size 64\n"));
    let entries = parse_entries(text).unwrap();
    let expected: Vec<(String, Vec<KernelParam>)> = ENTRIES
        .iter()
        .map(|e| (e.name.to_owned(), e.params.to_vec()))
        .collect();
    assert_eq!(entries, expected);
    // Spelled out once more, independently of ENTRIES.
    assert_eq!(entries[4].1, [P, P, P, P, P, U32, U32, U32, U32]);
    assert_eq!(entries[5].1, [P, P, P, P, U32, U32, U32, F32]);
    assert_eq!(entries[6].1.len(), 16);
    assert_eq!(entries[6].1[..10], [P; 10]);
    assert_eq!(entries[6].1[10..], [U32, U32, U32, U32, U32, F32]);
    assert_eq!(
        entries.iter().map(|e| e.0.as_str()).collect::<Vec<_>>(),
        [
            "rmsnorm_f32",
            "situ_act_f32",
            "q8_0_gemv_f32",
            "nvfp4_e2m1_gemv_f32",
            "short_conv_f32",
            "moe_router_topk_f32",
            "rel_attn_decode_q8_f32",
        ]
    );
}

#[test]
fn ptx_uses_no_approximate_division_root_or_tanh() {
    let text = INKLING2_PTX.text();
    for approx in [
        "tanh.approx",
        "rsqrt.approx",
        "rcp.approx",
        "div.approx",
        "div.full",
        "sqrt.approx",
        "lg2.approx",
        ".f64",
        "atom.",
        "red.global",
        "red.shared",
    ] {
        assert!(!text.contains(approx), "{approx}");
    }
    // e^v is ex2(v log2 e) everywhere: exactly the activation's three, the
    // router's one, and the attention's four.
    assert_eq!(
        body("situ_act_f32").matches("ex2.approx.ftz.f32").count(),
        3
    );
    assert_eq!(
        body("moe_router_topk_f32")
            .matches("ex2.approx.ftz.f32")
            .count(),
        1
    );
    assert_eq!(
        body("rel_attn_decode_q8_f32")
            .matches("ex2.approx.ftz.f32")
            .count(),
        4
    );
    assert!(body("rmsnorm_f32").contains("sqrt.rn.f32"));
    assert!(body("rmsnorm_f32").contains("rcp.rn.f32"));
    assert!(body("short_conv_f32").contains("sqrt.rn.f32"));
}

#[test]
fn every_block_or_thread_index_is_bounds_guarded() {
    // The block guards, right after the block index is read.
    for (name, guard) in [
        (
            "q8_0_gemv_f32",
            "mov.u32 \t%r3, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r3, %r1;\n\t@%p1 bra \tQ8_END;",
        ),
        (
            "nvfp4_e2m1_gemv_f32",
            "mov.u32 \t%r3, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r3, %r1;\n\t@%p1 bra \tFP4_END;",
        ),
        (
            "rel_attn_decode_q8_f32",
            "mov.u32 \t%r6, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r6, %r1;\n\t@%p1 bra \tRA_END;",
        ),
        (
            "moe_router_topk_f32",
            "mov.u32 \t%r4, %ctaid.x;\n\tsetp.ne.u32 \t%p1, %r4, 0;\n\t@%p1 bra \tMR_END;",
        ),
        (
            "short_conv_f32",
            "mad.lo.u32 \t%r8, %r5, %r6, %r7;\n\tsetp.ge.u32 \t%p1, %r8, %r1;\n\t@%p1 bra \tSC_END;",
        ),
        (
            "situ_act_f32",
            "mad.lo.u32 \t%r5, %r2, %r3, %r4;\n\tsetp.ge.u32 \t%p1, %r5, %r1;\n\t@%p1 bra \tSITU_END;",
        ),
    ] {
        assert!(body(name).contains(guard), "{name}");
    }
    // Each loop over a length compares with setp.ge.u32 before it reads.
    for (name, loops) in [
        ("short_conv_f32", 2),
        ("moe_router_topk_f32", 2),
        ("rel_attn_decode_q8_f32", 3),
    ] {
        assert!(
            body(name).matches("setp.ge.u32").count() > loops,
            "{name} loop guards"
        );
    }
    // Every kernel returns from one place.
    for e in ENTRIES {
        assert_eq!(body(e.name).matches("ret;").count(), 1, "{}", e.name);
    }
}

#[test]
fn parse_entries_refuses_bad_text() {
    let head = ".version 7.8\n.target sm_80\n.address_size 64\n";
    let ok = format!("{head}.visible .entry k(\n.param .u64 a,\n.param .f32 b\n)\n{{ ret; }}");
    assert_eq!(
        parse_entries(&ok).unwrap(),
        [(String::from("k"), vec![P, F32])]
    );
    for bad in [
        String::from(".version 7.8\n.target sm_90\n.address_size 64\n"),
        format!("{head}.entry k(.param .f64 a) {{}}"),
        format!("{head}.entry k(.param .u64 a {{}}"),
        format!("{head}.entry k(.param .u64 a) {{}} .entry k(.param .u64 a) {{}}"),
        format!("{head}.entry (.param .u64 a) {{}}"),
    ] {
        assert!(parse_entries(&bad).is_err(), "{bad}");
    }
    // A commented-out entry is not an entry.
    let commented = format!("{ok}\n// .entry ghost(.param .u64 a)\n");
    assert_eq!(parse_entries(&commented).unwrap().len(), 1);
}

#[test]
fn e2m1_e4m3_and_bf16_decode_known_answers() {
    let e2m1: Vec<f32> = (0..16).map(e2m1_to_f32).collect();
    assert_eq!(
        e2m1,
        [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
        ]
    );
    assert_eq!(e4m3_to_f32(0x38), 1.0);
    assert_eq!(e4m3_to_f32(0xb8), -1.0);
    assert_eq!(e4m3_to_f32(0x7e), 448.0);
    assert_eq!(e4m3_to_f32(0x01), 2.0_f32.powi(-9));
    assert_eq!(e4m3_to_f32(0x08), 2.0_f32.powi(-6));
    assert!(e4m3_to_f32(0x7f).is_nan() && e4m3_to_f32(0xff).is_nan());
    assert_eq!(f32_to_bf16(1.0), 0x3f80);
    assert_eq!(bf16_to_f32(0xbf80), -1.0);
    assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
    assert_eq!(f32_to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
    assert_eq!(f32_to_bf16(f32::NAN), 0x7fc0);
}

#[test]
fn rmsnorm_situ_and_gemv_references_known_answers() {
    let y = reference::rmsnorm(&[3.0, 4.0], &[1.0, 2.0], 2, 0.0).unwrap();
    assert!(close(y[0], 0.848_528_137_423_857, 3e-7));
    assert!(close(y[1], 2.262_741_699_796_952, 3e-7));
    assert!(reference::rmsnorm(&[1.0, 2.0, 3.0], &[1.0, 2.0], 2, 0.0).is_err());

    let y = reference::situ_act(&[2.0, 0.0], &[3.0, 7.0], SituParams::default()).unwrap();
    assert!(close(y[0], 5.284_782_467_867_294, 1e-6));
    assert_eq!(y[1], 0.0);
    let capped = SituParams {
        gate_cap: 1.0,
        up_cap: 2.0,
        score: 0.25,
    };
    let y = reference::situ_act(&[2.0], &[3.0], capped).unwrap();
    assert!(close(y[0], 0.384_286_427_742_974_5, 1e-7));

    let m = Q8HostMatrix::new(
        1,
        64,
        vec![4; 64],
        vec![f32_to_bf16(0.5)],
        vec![f32_to_bf16(-1.0)],
    )
    .unwrap();
    let x: Vec<f32> = (0..64).map(|i| i as f32).collect();
    assert_eq!(reference::q8_0_gemv(&m, &x).unwrap(), vec![2016.0]);
    assert!(Q8HostMatrix::new(1, 63, vec![0; 63], vec![0], vec![0]).is_err());

    let m = Nvfp4HostMatrix::new(1, 16, vec![0x7777_7777; 2], vec![0x38], 0.5).unwrap();
    assert_eq!(reference::nvfp4_gemv(&m, &[1.0; 16]).unwrap(), vec![48.0]);
    let m = Nvfp4HostMatrix::new(1, 16, vec![0x0000_00f2, 0x9000_0000], vec![0x30], 1.0).unwrap();
    let mut x = vec![0.0; 16];
    x[1] = 2.0;
    x[15] = 4.0;
    assert_eq!(reference::nvfp4_gemv(&m, &x).unwrap(), vec![-7.0]);
}

#[test]
fn short_conv_reference_matches_go_decode_known_answers() {
    // Go TestDynamicShortConvolutionRetainsHistoryAcrossDecode: weight [1, 2]
    // (two taps, one channel), the tap projection [0, 1] so this token's taps
    // are [0, x]; decoding 1, 2, 3 gives 2, 8, 16 over sqrt(5).
    let mut state = vec![0.0_f32];
    for (x, want) in [(1.0_f32, 2.0_f64), (2.0, 8.0), (3.0, 16.0)] {
        let taps = [0.0, x];
        let y = reference::short_conv(&[x], &[1.0, 2.0], Some((&taps, 1)), &mut state, 2).unwrap();
        assert!(close(y[0], want / 5.0_f64.sqrt(), 1e-6), "{x}: {}", y[0]);
        assert_eq!(state, [x]);
    }
    // Fixed taps pair weights with the window in time order: out_t =
    // (1 * x_{t-1} + 2 * x_t + x_t) / sqrt(3).
    let mut state = vec![0.0_f32];
    for (x, want) in [(1.0_f32, 3.0_f64), (2.0, 7.0), (3.0, 11.0)] {
        let y = reference::short_conv(&[x], &[1.0, 2.0], None, &mut state, 2).unwrap();
        assert!(close(y[0], want / 3.0_f64.sqrt(), 1e-6), "{x}: {}", y[0]);
    }
    // Four taps, two channels: the history shifts one row and takes x.
    let mut state = vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
    let weight = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let y = reference::short_conv(&[4.0, 40.0], &weight, None, &mut state, 4).unwrap();
    assert!(close(y[0], (1.0 + 4.0) / 5.0_f64.sqrt(), 1e-6));
    assert!(close(y[1], (20.0 + 40.0) / 5.0_f64.sqrt(), 1e-5));
    assert_eq!(state, [2.0, 20.0, 3.0, 30.0, 4.0, 40.0]);
    // Two heads of one channel each: each channel takes its own head's taps.
    let mut state = vec![0.0, 0.0];
    let taps = [1.0, 0.0, 3.0, 0.0];
    let y = reference::short_conv(&[1.0, 1.0], &[0.0; 4], Some((&taps, 2)), &mut state, 2).unwrap();
    assert!(close(y[0], 2.0 / 5.0_f64.sqrt(), 1e-6));
    assert!(close(y[1], 4.0 / 5.0_f64.sqrt(), 1e-6));
    assert!(reference::short_conv(&[1.0], &[1.0], None, &mut [0.0], 2).is_err());
}

#[test]
fn router_reference_picks_by_biased_selection_and_weights_raw_sigmoids() {
    let logits = [0.0_f32, 2.0, -1.0, 1.0];
    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    // No bias: 1 (2.0) then 3 (1.0).
    let (idx, w) = reference::moe_router_topk(&logits, None, 2, 1.0).unwrap();
    assert_eq!(idx, [1, 3]);
    let total = sig(2.0) + sig(1.0);
    assert!(close(w[0], sig(2.0) / total, 1e-7) && close(w[1], sig(1.0) / total, 1e-7));
    // A bias on expert 2 moves it first, but its weight is still its raw
    // sigmoid's share, times the scale.
    let bias = [0.0_f32, 0.0, 1.0, 0.0];
    let (idx, w) = reference::moe_router_topk(&logits, Some(&bias), 2, 2.5).unwrap();
    assert_eq!(idx, [2, 1]);
    let total = sig(-1.0) + sig(2.0);
    assert!(close(w[0], 2.5 * sig(-1.0) / total, 1e-6));
    assert!(close(w[1], 2.5 * sig(2.0) / total, 1e-6));
    // Ties go to the lower index; NaN ranks last.
    let (idx, _) = reference::moe_router_topk(&[1.0, 1.0, f32::NAN, 1.0], None, 3, 1.0).unwrap();
    assert_eq!(idx, [0, 1, 3]);
    let (idx, w) = reference::moe_router_topk(&[f32::NAN, 0.5], None, 1, 1.0).unwrap();
    assert_eq!((idx[0], w[0]), (1, 1.0));
    assert!(reference::moe_router_topk(&logits, None, 0, 1.0).is_err());
    assert!(reference::moe_router_topk(&logits, None, 5, 1.0).is_err());
}

fn cache_of(rows: &[f32], kv_heads: usize, capacity: usize) -> Q8HostMatrix {
    Q8HostMatrix::quantize(kv_heads * capacity, HEAD_DIM, rows).unwrap()
}

#[test]
fn attention_reference_matches_a_shifted_sink_softmax_and_known_answers() {
    // One head, two keys, constant rows exactly representable in q8_0: k_j
    // and v_j all-equal rows (scale 0 path: max == min) dequantize exactly.
    let shape = AttentionShape {
        heads: 1,
        kv_heads: 1,
        seq_len: 2,
        capacity: 2,
        distances: 1,
        scale: 0.5,
    };
    let mut k = vec![0.0_f32; 2 * HEAD_DIM];
    let mut v = vec![0.0_f32; 2 * HEAD_DIM];
    for d in 0..HEAD_DIM {
        k[d] = 0.0;
        k[HEAD_DIM + d] = 0.0;
        v[d] = 1.0;
        v[HEAD_DIM + d] = 3.0;
    }
    let (kq, vq) = (cache_of(&k, 1, 2), cache_of(&v, 1, 2));
    let q = vec![1.0_f32; HEAD_DIM];
    // Scores: key 0 (distance 1, past the table): 0; key 1 (distance 0): ln 2.
    // Sink ln 3. Weights 1 : 2 : 3 over keys 0, 1 and the sink.
    let rel = [2.0_f32.ln()];
    let sink = [3.0_f32.ln()];
    let out = reference::rel_attn_decode(&q, &kq, &vq, &rel, &sink, shape).unwrap();
    let v0 = kq.dequantize()[0];
    assert_eq!(v0, 0.0);
    let (a, b) = (vq.dequantize()[0], vq.dequantize()[HEAD_DIM]);
    for o in &out {
        assert!(close(*o, (a + 2.0 * b) / 6.0, 1e-6), "{o}");
    }
    // Against the Metal form: logits shifted by -sink, one zero-logit sink.
    let (heads, kv_heads, capacity, seq) = (4, 2, 9, 7);
    let shape = AttentionShape {
        heads,
        kv_heads,
        seq_len: seq,
        capacity,
        distances: 5,
        scale: 1.0 / (HEAD_DIM as f32).sqrt(),
    };
    let k = noise(3, kv_heads * capacity * HEAD_DIM);
    let v = noise(5, kv_heads * capacity * HEAD_DIM);
    let (kq, vq) = (
        cache_of(&k, kv_heads, capacity),
        cache_of(&v, kv_heads, capacity),
    );
    let q = noise(7, heads * HEAD_DIM);
    let rel: Vec<f32> = noise(9, heads * 5).iter().map(|r| 3.0 * r).collect();
    let sink: Vec<f32> = noise(11, heads).iter().map(|s| 2.0 * s).collect();
    let out = reference::rel_attn_decode(&q, &kq, &vq, &rel, &sink, shape).unwrap();
    let (kd, vd) = (kq.dequantize(), vq.dequantize());
    for h in 0..heads {
        let row0 = (h / (heads / kv_heads)) * capacity;
        let shifted: Vec<f64> = (0..seq)
            .map(|j| {
                let dot: f64 = (0..HEAD_DIM)
                    .map(|d| f64::from(q[h * HEAD_DIM + d]) * kd[(row0 + j) * HEAD_DIM + d])
                    .sum();
                let dist = seq - 1 - j;
                let bias = if dist < 5 {
                    f64::from(rel[h * 5 + dist])
                } else {
                    0.0
                };
                f64::from(shape.scale) * dot + bias - f64::from(sink[h])
            })
            .collect();
        let z: f64 = 1.0 + shifted.iter().map(|s| s.exp()).sum::<f64>();
        for d in 0..HEAD_DIM {
            let num: f64 = (0..seq)
                .map(|j| shifted[j].exp() * vd[(row0 + j) * HEAD_DIM + d])
                .sum();
            assert!(close(out[h * HEAD_DIM + d], num / z, 1e-6), "{h} {d}");
        }
    }
    // Positions past seq_len are never read: changing them changes nothing.
    let mut k2 = k.clone();
    for x in &mut k2[(capacity - 1) * HEAD_DIM..capacity * HEAD_DIM] {
        *x = 100.0;
    }
    let out2 = reference::rel_attn_decode(
        &q,
        &cache_of(&k2, kv_heads, capacity),
        &vq,
        &rel,
        &sink,
        shape,
    )
    .unwrap();
    assert_eq!(out, out2);
}

/// The body of the Phase 3 module's `.entry name`.
fn body_p3(name: &str) -> &'static str {
    let text = INKLING2_P3_PTX.text();
    let start = text.find(&format!(".entry {name}(")).unwrap();
    let rest = &text[start..];
    &rest[..rest.find("\n}\n").unwrap()]
}

#[test]
fn p3_ptx_declares_the_six_entries_with_their_exact_signatures() {
    let text = INKLING2_P3_PTX.text();
    assert!(text.is_ascii());
    assert!(text.contains(".version 7.8\n.target sm_80\n.address_size 64\n"));
    let entries = parse_entries(text).unwrap();
    let expected: Vec<(String, Vec<KernelParam>)> = P3_ENTRIES
        .iter()
        .map(|e| (e.name.to_owned(), e.params.to_vec()))
        .collect();
    assert_eq!(entries, expected);
    assert_eq!(
        entries.iter().map(|e| e.0.as_str()).collect::<Vec<_>>(),
        [
            "ggml_q8_0_gemv_f32",
            "bf16_gemv_f32",
            "residual_add_f32",
            "kv_append_q8_f32",
            "rel_attn_decode_q8_splitk_f32",
            "rel_attn_splitk_merge_f32",
        ]
    );
    // Spelled out once more, independently of P3_ENTRIES.
    assert_eq!(entries[0].1, [P, P, P, P, U32, U32]);
    assert_eq!(entries[2].1, [P, P, P, U32, F32]);
    assert_eq!(entries[3].1[..8], [P; 8]);
    assert_eq!(entries[3].1[8..], [U32, U32, U32]);
    assert_eq!(entries[4].1.len(), 19);
    assert_eq!(entries[4].1[..11], [P; 11]);
    assert_eq!(entries[4].1[11..18], [U32; 7]);
    assert_eq!(entries[4].1[18], F32);
    assert_eq!(entries[5].1, [P, P, P, P, P, U32, U32]);
    // No entry name is shared with the Phase 2 module.
    for e in P3_ENTRIES {
        assert!(ENTRIES.iter().all(|p2| p2.name != e.name), "{}", e.name);
    }
}

#[test]
fn p3_ptx_uses_no_approximate_division_root_or_tanh() {
    let text = INKLING2_P3_PTX.text();
    for approx in [
        "tanh.approx",
        "rsqrt.approx",
        "rcp.approx",
        "div.approx",
        "div.full",
        "sqrt.approx",
        "lg2.approx",
        ".f64",
        "atom.",
        "red.global",
        "red.shared",
    ] {
        assert!(!text.contains(approx), "{approx}");
    }
    // e^v is ex2(v log2 e): the split stage's online softmax (two) and its
    // warp merge (one), and the merge's sink and splits (two). Nothing else.
    for (name, count) in [
        ("ggml_q8_0_gemv_f32", 0),
        ("bf16_gemv_f32", 0),
        ("residual_add_f32", 0),
        ("kv_append_q8_f32", 0),
        ("rel_attn_decode_q8_splitk_f32", 3),
        ("rel_attn_splitk_merge_f32", 2),
    ] {
        assert_eq!(
            body_p3(name).matches("ex2.approx.ftz.f32").count(),
            count,
            "{name}"
        );
    }
    assert_eq!(text.matches("ex2.approx").count(), 5);
    // The quantizer divides exactly, as Q8HostMatrix::quantize does.
    assert_eq!(body_p3("kv_append_q8_f32").matches("div.rn.f32").count(), 2);
}

#[test]
fn p3_every_block_or_thread_index_is_bounds_guarded() {
    for (name, guard) in [
        (
            "ggml_q8_0_gemv_f32",
            "mov.u32 \t%r3, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r3, %r1;\n\t@%p1 bra \tGQ_END;",
        ),
        (
            "bf16_gemv_f32",
            "mov.u32 \t%r3, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r3, %r1;\n\t@%p1 bra \tBF_END;",
        ),
        (
            "residual_add_f32",
            "mad.lo.u32 \t%r5, %r2, %r3, %r4;\n\tsetp.ge.u32 \t%p1, %r5, %r1;\n\t@%p1 bra \tRS_END;",
        ),
        (
            "kv_append_q8_f32",
            "mov.u32 \t%r4, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r4, %r1;\n\t@%p1 bra \tKV_END;\n\tmov.u32 \t%r5, %ctaid.y;\n\tsetp.gt.u32 \t%p1, %r5, 1;\n\t@%p1 bra \tKV_END;",
        ),
        (
            "rel_attn_decode_q8_splitk_f32",
            "mov.u32 \t%r6, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r6, %r1;\n\t@%p1 bra \tSK_END;\n\tmov.u32 \t%r42, %ctaid.y;\n\tsetp.ge.u32 \t%p1, %r42, %r41;\n\t@%p1 bra \tSK_END;",
        ),
        (
            "rel_attn_splitk_merge_f32",
            "mov.u32 \t%r3, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r3, %r1;\n\t@%p1 bra \tSM_END;\n\tmov.u32 \t%r4, %tid.x;\n\tsetp.ge.u32 \t%p1, %r4, 128;\n\t@%p1 bra \tSM_END;",
        ),
    ] {
        assert!(body_p3(name).contains(guard), "{name}");
    }
    // The window's lower bound: start is 0 for a global layer or a short
    // sequence, else seq_len - window; each piece ends at seq_len at most.
    let sk = body_p3("rel_attn_decode_q8_splitk_f32");
    assert!(sk.contains("setp.eq.u32 \t%p7, %r40, 0;\n\tsetp.le.u32 \t%p8, %r3, %r40;"));
    assert!(sk.contains("min.u32 \t%r47, %r47, %r3;"));
    assert!(sk.contains("rem.u32 \t%r48, %r14, %r4;"));
    for e in P3_ENTRIES {
        assert_eq!(body_p3(e.name).matches("ret;").count(), 1, "{}", e.name);
    }
}

#[test]
fn p3_references_known_answers() {
    // GGML Q8_0: d = 0.5 over quants -16..15, d = -2 over all 3s.
    let mut raw = 0x3800_u16.to_le_bytes().to_vec();
    raw.extend((0..32).map(|i: i32| (i - 16).to_le_bytes()[0]));
    raw.extend(0xc000_u16.to_le_bytes());
    raw.extend([3_u8; 32]);
    let x = vec![1.0_f32; 64];
    let y = reference::ggml_q8_0_gemv(&raw, 1, 64, &x).unwrap();
    assert_eq!(y, [0.5 * -16.0 + -2.0 * 96.0]);
    let y = reference::ggml_q8_0_gemv(&raw, 2, 32, &x[..32]).unwrap();
    assert_eq!(y, [-8.0, -192.0]);
    assert!(reference::ggml_q8_0_gemv(&raw, 1, 48, &x[..48]).is_err());
    assert!(reference::ggml_q8_0_gemv(&raw[1..], 1, 64, &x).is_err());
    // The planes hold the same values.
    let planes = GgmlQ8HostMatrix::from_ggml_bytes(2, 32, &raw).unwrap();
    assert_eq!(planes.d(), [0x3800, 0xc000]);
    assert_eq!(f16_to_f32(planes.d()[1]), -2.0);

    // BF16: 1, -2, 0.5, 3 against x = 1, 2, 3, 4 (and 4 zeros).
    let bits = [0x3f80, 0xc000, 0x3f00, 0x4040, 0, 0, 0, 0];
    let y = reference::bf16_gemv(&bits, 1, 8, &[1.0, 2.0, 3.0, 4.0, 9.0, 9.0, 9.0, 9.0]).unwrap();
    assert_eq!(y, [1.0 - 4.0 + 1.5 + 12.0]);
    assert!(reference::bf16_gemv(&bits, 2, 8, &[0.0; 8]).is_err());

    assert_eq!(
        reference::residual_add(&[1.0, 2.0], &[4.0, -8.0], 0.25).unwrap(),
        [2.0, 0.0]
    );
    assert!(reference::residual_add(&[1.0], &[1.0, 2.0], 1.0).is_err());

    assert_eq!(attended(10, 0), 10);
    assert_eq!(attended(10, 4), 4);
    assert_eq!(attended(3, 4), 3);
}

#[test]
fn kv_append_reference_writes_one_quantized_row_per_head_at_the_ring_slot() {
    let (kv_heads, capacity) = (2, 3);
    let rows = kv_heads * capacity;
    let k0 = Q8HostMatrix::quantize(rows, HEAD_DIM, &noise(1, rows * HEAD_DIM)).unwrap();
    let v0 = Q8HostMatrix::quantize(rows, HEAD_DIM, &noise(2, rows * HEAD_DIM)).unwrap();
    let k_new = noise(3, kv_heads * HEAD_DIM);
    let v_new = noise(4, kv_heads * HEAD_DIM);
    // Position 7 of a capacity-3 ring is slot 1.
    let (k1, v1) = reference::kv_append(&k0, &v0, &k_new, &v_new, kv_heads, capacity, 7).unwrap();
    for (before, after, new) in [(&k0, &k1, &k_new), (&v0, &v1, &v_new)] {
        for head in 0..kv_heads {
            let one =
                Q8HostMatrix::quantize(1, HEAD_DIM, &new[head * HEAD_DIM..][..HEAD_DIM]).unwrap();
            for row in 0..capacity {
                let r = head * capacity + row;
                let q = &after.q()[r * HEAD_DIM..][..HEAD_DIM];
                let s = &after.scales()[r * 2..][..2];
                let b = &after.biases()[r * 2..][..2];
                if row == 1 {
                    assert_eq!((q, s, b), (one.q(), one.scales(), one.biases()));
                } else {
                    assert_eq!(q, &before.q()[r * HEAD_DIM..][..HEAD_DIM]);
                    assert_eq!(s, &before.scales()[r * 2..][..2]);
                    assert_eq!(b, &before.biases()[r * 2..][..2]);
                }
            }
        }
    }
    // The quantized row is within half a step of what was written.
    let row = &k_new[..HEAD_DIM];
    let deq = Q8HostMatrix::quantize(1, HEAD_DIM, row)
        .unwrap()
        .dequantize();
    let step = f64::from(bf16_to_f32(
        Q8HostMatrix::quantize(1, HEAD_DIM, row).unwrap().scales()[0],
    ));
    for (d, w) in deq.iter().zip(row).take(64) {
        assert!((d - f64::from(*w)).abs() <= step + 1e-2, "{d} {w}");
    }
    assert!(reference::kv_append(&k0, &v0, &k_new, &v_new, kv_heads, 0, 7).is_err());
    assert!(reference::kv_append(&k0, &v0, &k_new[1..], &v_new, kv_heads, capacity, 7).is_err());
}

#[test]
fn windowed_attention_reference_matches_global_and_a_linearised_ring() {
    let (heads, kv_heads) = (4, 2);
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let q = noise(21, heads * HEAD_DIM);
    let rel: Vec<f32> = noise(22, heads * 6).iter().map(|r| 2.0 * r).collect();
    let sink: Vec<f32> = noise(23, heads).iter().map(|s| 3.0 * s).collect();
    // Window 0 (global) is rel_attn_decode exactly.
    let capacity = 9;
    let global = AttentionShape {
        heads,
        kv_heads,
        seq_len: 7,
        capacity,
        distances: 6,
        scale,
    };
    let k = Q8HostMatrix::quantize(
        kv_heads * capacity,
        HEAD_DIM,
        &noise(24, kv_heads * capacity * HEAD_DIM),
    )
    .unwrap();
    let v = Q8HostMatrix::quantize(
        kv_heads * capacity,
        HEAD_DIM,
        &noise(25, kv_heads * capacity * HEAD_DIM),
    )
    .unwrap();
    assert_eq!(
        reference::rel_attn_decode_window(&q, &k, &v, &rel, &sink, global, 0).unwrap(),
        reference::rel_attn_decode(&q, &k, &v, &rel, &sink, global).unwrap()
    );
    // A window past the sequence is global too.
    assert_eq!(
        reference::rel_attn_decode_window(&q, &k, &v, &rel, &sink, global, 50).unwrap(),
        reference::rel_attn_decode(&q, &k, &v, &rel, &sink, global).unwrap()
    );
    // Window 4 over a capacity-4 ring at seq_len 10: positions 6..10 sit
    // in slots 2, 3, 0, 1. Laid out in order, they are a plain cache of 4.
    let ring_cap = 4;
    let kr = noise(26, kv_heads * ring_cap * HEAD_DIM);
    let vr = noise(27, kv_heads * ring_cap * HEAD_DIM);
    let linear = |src: &[f32]| -> Vec<f32> {
        let mut out = Vec::new();
        for h in 0..kv_heads {
            for p in 6..10 {
                let slot = p % ring_cap;
                out.extend_from_slice(&src[(h * ring_cap + slot) * HEAD_DIM..][..HEAD_DIM]);
            }
        }
        out
    };
    let rows = kv_heads * ring_cap;
    let quant = |w: &[f32]| Q8HostMatrix::quantize(rows, HEAD_DIM, w).unwrap();
    let ring = AttentionShape {
        heads,
        kv_heads,
        seq_len: 10,
        capacity: ring_cap,
        distances: 6,
        scale,
    };
    let plain = AttentionShape { seq_len: 4, ..ring };
    let got = reference::rel_attn_decode_window(&q, &quant(&kr), &quant(&vr), &rel, &sink, ring, 4)
        .unwrap();
    let want = reference::rel_attn_decode(
        &q,
        &quant(&linear(&kr)),
        &quant(&linear(&vr)),
        &rel,
        &sink,
        plain,
    )
    .unwrap();
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1e-6, "{g} {w}");
    }
    // More attended positions than the ring holds is refused.
    assert!(
        reference::rel_attn_decode_window(&q, &quant(&kr), &quant(&vr), &rel, &sink, ring, 5)
            .is_err()
    );
    assert!(
        reference::rel_attn_decode_window(&q, &quant(&kr), &quant(&vr), &rel, &sink, ring, 0)
            .is_err()
    );
}

/// An upload is in device memory before anything queued after it runs, on
/// any stream: a pageable copy may return before its DMA lands, and the
/// kernels' non-blocking streams do not wait for the legacy stream. Each
/// round uploads 16 MiB of zeros and at once launches a kernel that writes
/// every element; the kernel's values must be what is read back. (Skips on
/// a host without CUDA.)
#[test]
fn an_upload_lands_before_a_launch_on_a_non_blocking_stream() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let ctx = dev.context().unwrap();
    let stream = ctx.stream().unwrap();
    let k3 = Inkling2P3Kernels::load(&ctx).unwrap();
    let mut stale = 0;
    for n in [24_581, 1 << 16, 4 << 20] {
        let ones = DeviceSlice::upload(&ctx, &vec![1.0_f32; n]).unwrap();
        for round in 0..32 {
            let out = DeviceSlice::<f32>::zeroed(&ctx, n).unwrap();
            k3.residual_add(&stream, &ones, &ones, &out, 2.0).unwrap();
            stream.synchronize().unwrap();
            let got = out.read().unwrap();
            let wrong = got.iter().filter(|&&v| v != 3.0).count();
            if wrong > 0 {
                eprintln!("{n} elements, round {round}: {wrong} kept the upload's zeros");
            }
            stale += wrong;
        }
    }
    assert_eq!(stale, 0);
    assert!(!cuda.is_poisoned());
}
