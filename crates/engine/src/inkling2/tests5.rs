//! The Phase 5 suite: the PTX text's structure and exact `.entry`
//! signatures, its approximate-instruction budget and guards, the Phase 2,
//! 3 and 4 texts pinned unchanged, known answers for the host forms, the
//! repacker's decoders and quantizer, and (on a host with CUDA) every
//! kernel against its reference, each cursor kernel bit for bit against
//! its parameter twin, and one captured graph replayed at every position.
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

use super::p5::{
    CursorAttention, DecodeCursor, INKLING2_P5_PTX, Inkling2P5Kernels, KvRef, LOWBIT_GROUP,
    LowBitBank, LowBitHostMatrix, LowBitOut, LowBits, P5_ENTRIES, Q4HostRows, Q4KvCache, TauTable,
    pack_group, quantize_group_rtn, unpack_group,
};
use super::repack::{AttnQuant, JSON_BYTES_MAX, Staging, upgrade_checkpoint};
use super::repack::{
    SourceBank, SourceStore, TensorOut, decode_mxfp8_row, decode_nvfp4_row, e8m0_to_f32,
    quantize_group_search, repack_bank, write_safetensors,
};
use super::{reference5, *};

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
    let text = INKLING2_P5_PTX.text();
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
fn p5_ptx_declares_the_ten_entries_with_their_exact_signatures() {
    let text = INKLING2_P5_PTX.text();
    assert!(text.is_ascii());
    assert!(text.contains(".version 7.8\n.target sm_80\n.address_size 64\n"));
    let entries = parse_entries(text).unwrap();
    let expected: Vec<(String, Vec<KernelParam>)> = P5_ENTRIES
        .iter()
        .map(|e| (e.name.to_owned(), e.params.to_vec()))
        .collect();
    assert_eq!(entries, expected);
    assert_eq!(
        entries.iter().map(|e| e.0.as_str()).collect::<Vec<_>>(),
        [
            "moe_q3_g128_gemv_f32",
            "moe_q2_g128_gemv_f32",
            "kv_append_q4_f32",
            "rel_attn_decode_q4_splitk_f32",
            "kv_append_q8_cursor_f32",
            "kv_append_q4_cursor_f32",
            "rel_clip_table_cursor_f32",
            "rel_attn_decode_q8_splitk_cursor_f32",
            "rel_attn_decode_q4_splitk_cursor_f32",
            "tau_scale_cursor_f32",
        ]
    );
}

#[test]
fn p2_p3_and_p4_texts_are_byte_for_byte_as_reviewed() {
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
    ] {
        assert_eq!(text.len(), len);
        assert_eq!(hex(&crate::sha256::sha256(text.as_bytes())), sha);
    }
    for other in [&INKLING2_PTX, &INKLING2_P3_PTX, &INKLING2_P4_PTX] {
        assert_ne!(INKLING2_P5_PTX.label(), other.label());
    }
}

#[test]
fn p5_ptx_uses_only_ex2_approx_and_pins_its_count() {
    let text = INKLING2_P5_PTX.text();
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
        ("moe_q3_g128_gemv_f32", 0),
        ("moe_q2_g128_gemv_f32", 0),
        ("kv_append_q4_f32", 0),
        ("rel_attn_decode_q4_splitk_f32", 3),
        ("kv_append_q8_cursor_f32", 0),
        ("kv_append_q4_cursor_f32", 0),
        ("rel_clip_table_cursor_f32", 0),
        ("rel_attn_decode_q8_splitk_cursor_f32", 3),
        ("rel_attn_decode_q4_splitk_cursor_f32", 3),
        ("tau_scale_cursor_f32", 0),
    ] {
        assert_eq!(
            body(name).matches("ex2.approx.ftz.f32").count(),
            ex2,
            "{name}"
        );
    }
    assert_eq!(text.matches("ex2.approx.ftz.f32").count(), 9);
    for name in [
        "kv_append_q4_f32",
        "kv_append_q4_cursor_f32",
        "kv_append_q8_cursor_f32",
    ] {
        assert_eq!(body(name).matches("div.rn.f32").count(), 2, "{name}");
    }
}

#[test]
fn p5_every_block_index_is_guarded_and_each_kernel_returns_once() {
    for (name, guard) in [
        (
            "moe_q3_g128_gemv_f32",
            "mov.u32 \t%r7, %ctaid.x;\n\tshl.b32 \t%r8, %r7, 3;\n\tsetp.ge.u32 \t%p1, %r8, %r2;\n\t@%p1 bra \tMQ3_END;",
        ),
        (
            "moe_q3_g128_gemv_f32",
            "mov.u32 \t%r9, %ctaid.y;\n\tsetp.ge.u32 \t%p1, %r9, %r4;\n\t@%p1 bra \tMQ3_END;",
        ),
        (
            "moe_q3_g128_gemv_f32",
            "add.u32 \t%r13, %r8, %r12;\n\tsetp.ge.u32 \t%p1, %r13, %r2;\n\t@%p1 bra \tMQ3_END;",
        ),
        (
            "moe_q3_g128_gemv_f32",
            "setp.ge.u32 \t%p3, %r18, %r1;\n\t@%p3 bra \tMQ3_STORE;",
        ),
        (
            "moe_q2_g128_gemv_f32",
            "setp.ge.u32 \t%p1, %r8, %r2;\n\t@%p1 bra \tMQ2_END;",
        ),
        (
            "moe_q2_g128_gemv_f32",
            "setp.ge.u32 \t%p1, %r9, %r4;\n\t@%p1 bra \tMQ2_END;",
        ),
        (
            "kv_append_q4_f32",
            "mov.u32 \t%r4, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r4, %r1;\n\t@%p1 bra \tK4A_END;",
        ),
        (
            "kv_append_q4_f32",
            "mov.u32 \t%r5, %ctaid.y;\n\tsetp.gt.u32 \t%p1, %r5, 1;\n\t@%p1 bra \tK4A_END;",
        ),
        (
            "kv_append_q4_cursor_f32",
            "setp.ge.u32 \t%p1, %r4, %r1;\n\t@%p1 bra \tKC4_END;",
        ),
        (
            "kv_append_q8_cursor_f32",
            "setp.ge.u32 \t%p1, %r4, %r1;\n\t@%p1 bra \tKQ_END;",
        ),
        (
            "rel_attn_decode_q4_splitk_f32",
            "mov.u32 \t%r6, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r6, %r1;\n\t@%p1 bra \tS4_END;",
        ),
        (
            "rel_attn_decode_q4_splitk_f32",
            "mov.u32 \t%r42, %ctaid.y;\n\tsetp.ge.u32 \t%p1, %r42, %r41;\n\t@%p1 bra \tS4_END;",
        ),
        (
            "rel_attn_decode_q8_splitk_cursor_f32",
            "setp.ge.u32 \t%p1, %r42, %r41;\n\t@%p1 bra \tC8_END;",
        ),
        (
            "rel_attn_decode_q4_splitk_cursor_f32",
            "setp.ge.u32 \t%p1, %r42, %r41;\n\t@%p1 bra \tC4_END;",
        ),
        (
            "rel_clip_table_cursor_f32",
            "mov.u32 \t%r4, %ctaid.x;\n\tsetp.ge.u32 \t%p1, %r4, %r1;\n\t@%p1 bra \tRC_END;",
        ),
        (
            "tau_scale_cursor_f32",
            "mad.lo.u32 \t%r6, %r3, %r4, %r5;\n\tsetp.ge.u32 \t%p1, %r6, %r1;\n\t@%p1 bra \tTS_END;",
        ),
    ] {
        assert!(body(name).contains(guard), "{name}: {guard}");
    }
    for e in P5_ENTRIES {
        assert_eq!(body(e.name).matches("ret;").count(), 1, "{}", e.name);
    }
    // The low-bit kernels use no barrier, so a warp past the rows may leave
    // alone; the kernels with a barrier guard only on block indices before it.
    for name in ["moe_q3_g128_gemv_f32", "moe_q2_g128_gemv_f32"] {
        assert!(!body(name).contains("bar.sync"), "{name}");
        assert!(!body(name).contains(".shared"), "{name}");
    }
    for name in ["kv_append_q4_f32", "kv_append_q4_cursor_f32"] {
        let b = body(name);
        let first_bar = b.find("bar.sync").unwrap();
        assert!(!b[..first_bar].contains("%tid.x;\n\tsetp"), "{name}");
    }
    // The cursor kernels read the position from the cursor, never a
    // parameter.
    for (name, read) in [
        ("kv_append_q8_cursor_f32", "ld.global.u32 \t%r3, [%rd24];"),
        ("kv_append_q4_cursor_f32", "ld.global.u32 \t%r3, [%rd20];"),
        (
            "rel_attn_decode_q8_splitk_cursor_f32",
            "ld.global.u32 \t%r3, [%rd40+4];",
        ),
        (
            "rel_attn_decode_q4_splitk_cursor_f32",
            "ld.global.u32 \t%r3, [%rd40+4];",
        ),
        (
            "rel_clip_table_cursor_f32",
            "ld.global.u32 \t%r10, [%rd15];",
        ),
        ("tau_scale_cursor_f32", "ld.global.u32 \t%r7, [%rd3];"),
    ] {
        assert!(body(name).contains(read), "{name}");
        assert!(!body(name).contains("_pos]"), "{name}");
        assert!(!body(name).contains("_seq_len]"), "{name}");
    }
}

#[test]
fn lowbit_groups_pack_their_planes_and_round_trip() {
    for bits in [LowBits::Q3, LowBits::Q2] {
        let mut q = [0_u8; LOWBIT_GROUP];
        for (i, l) in q.iter_mut().enumerate() {
            *l = u8::try_from((i * 5 + 3) % (usize::from(bits.top()) + 1)).unwrap();
        }
        let mut words = Vec::new();
        pack_group(bits, &q, &mut words);
        assert_eq!(words.len(), bits.words());
        assert_eq!(unpack_group(bits, &words), q);
        // Weight 17's low bits at word 1, bits 2; its third bit at word 8,
        // bit 17.
        assert_eq!((words[1] >> 2) & 3, u32::from(q[17] & 3));
        if bits == LowBits::Q3 {
            assert_eq!((words[8] >> 17) & 1, u32::from(q[17] >> 2));
            assert_eq!((words[11] >> 31) & 1, u32::from(q[127] >> 2));
        }
    }
    // 3.25 and 2.25 bits a weight.
    assert_eq!((LowBits::Q3.words() + 1) * 32 * 4, 13 * 128);
    assert_eq!((LowBits::Q2.words() + 1) * 32 * 4, 9 * 128);
    // Round to nearest over the range: a ramp 0..7 is exact in q3.
    let ramp: [f32; LOWBIT_GROUP] = core::array::from_fn(|i| (i % 8) as f32);
    let (q, s, b) = quantize_group_rtn(LowBits::Q3, &ramp);
    assert_eq!((bf16_to_f32(s), bf16_to_f32(b)), (1.0, 0.0));
    assert!(q.iter().enumerate().all(|(i, &l)| usize::from(l) == i % 8));
    let m = LowBitHostMatrix::quantize_rtn(LowBits::Q3, 1, 128, &ramp).unwrap();
    assert_eq!(
        m.dequantize(),
        ramp.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()
    );
}

#[test]
fn the_search_quantizer_is_never_worse_than_round_to_nearest() {
    let err = |w: &[f32; LOWBIT_GROUP], (q, s, b): ([u8; LOWBIT_GROUP], u16, u16)| -> f64 {
        let (s, b) = (f64::from(bf16_to_f32(s)), f64::from(bf16_to_f32(b)));
        w.iter()
            .zip(q)
            .map(|(&x, l)| (s * f64::from(l) + b - f64::from(x)).powi(2))
            .sum()
    };
    let mut better = 0;
    for seed in 1..40_u32 {
        // Heavy-tailed groups (cubed noise), as real weights are.
        let v = noise(seed, LOWBIT_GROUP);
        let w: [f32; LOWBIT_GROUP] = core::array::from_fn(|i| v[i] * v[i] * v[i]);
        for bits in [LowBits::Q3, LowBits::Q2] {
            let rtn = err(&w, quantize_group_rtn(bits, &w));
            let search = err(&w, quantize_group_search(bits, &w));
            assert!(search <= rtn, "{seed} {bits:?}: {search} > {rtn}");
            if search < 0.8 * rtn {
                better += 1;
            }
        }
    }
    assert!(
        better > 40,
        "the search helped on only {better} of 78 groups"
    );
}

#[test]
fn q4_rows_quantize_as_the_kernel_does() {
    let mut row = noise(5, HEAD_DIM);
    row[3] = f32::NAN;
    let r = Q4HostRows::quantize(1, &row).unwrap();
    assert_eq!(r.words().len(), 16);
    assert_eq!(r.scale_words().len(), 2);
    let d = r.dequantize();
    // A NaN counts as neither min nor max and quantizes to level 0.
    let lo = row[..64]
        .iter()
        .copied()
        .filter(|v| !v.is_nan())
        .fold(f32::INFINITY, f32::min);
    assert_eq!(r.words()[0] >> 12 & 15, 0);
    assert_eq!(d[3], f64::from(bf16_to_f32(f32_to_bf16(lo))));
    for (i, (&x, &y)) in row.iter().zip(&d).enumerate() {
        if i != 3 {
            assert!((f64::from(x) - y).abs() < 0.08, "{i}: {x} vs {y}");
        }
    }
}

#[test]
fn the_repack_decoders_follow_nvfp4_and_mxfp8() {
    // NVFP4: code 0x7 is 6.0, 0xa is -1.0; E4M3 0x38 is 1.0, 0x40 is 2.0.
    let words = [0x0000_00a7_u32, 0];
    let scales = [0x38_u8, 0x40];
    let mut out = [0.0_f32; 16];
    decode_nvfp4_row(&words, &scales, 0.5, &mut out);
    assert_eq!(&out[..3], &[3.0, -0.5, 0.0]);
    // MXFP8: E4M3FN 0x38 is 1.0, 0xc0 is -2.0, 0x7e is 448; E8M0 127 is
    // 1, 130 is 8, 0 is 2^-127.
    assert_eq!(e8m0_to_f32(127), 1.0);
    assert_eq!(e8m0_to_f32(130), 8.0);
    assert_eq!(e8m0_to_f32(0), 2.0_f32.powi(-127));
    assert!(e8m0_to_f32(255).is_nan());
    let words = [u32::from_le_bytes([0x38, 0xc0, 0x7e, 0x00]); 16];
    let scales = [130_u8, 127];
    let mut out = [0.0_f32; 64];
    decode_mxfp8_row(&words, &scales, &mut out);
    assert_eq!(&out[..4], &[8.0, -16.0, 3584.0, 0.0]);
    assert_eq!(&out[32..36], &[1.0, -2.0, 448.0, 0.0]);
}

#[test]
fn written_safetensors_read_back_strictly() {
    let dir = std::env::temp_dir().join(format!("slipstone-p5-st-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.safetensors");
    let tensors = vec![
        TensorOut {
            name: "b".to_owned(),
            dtype: SafeDtype::BF16,
            shape: vec![3],
            data: vec![1, 2, 3, 4, 5, 6],
        },
        TensorOut::words("a".to_owned(), vec![2], &[7, 0xdead_beef]),
        TensorOut {
            name: "c".to_owned(),
            dtype: SafeDtype::U8,
            shape: vec![1],
            data: vec![9],
        },
    ];
    let bytes = write_safetensors(&path, tensors, &[("k".to_owned(), "v".to_owned())]).unwrap();
    assert_eq!(bytes, std::fs::metadata(&path).unwrap().len());
    let mut shard = SafetensorsShard::open(&path).unwrap();
    assert_eq!(
        shard.header().metadata(),
        [("k".to_owned(), "v".to_owned())]
    );
    assert_eq!(
        shard.read_tensor_bytes("a").unwrap(),
        [7, 0, 0, 0, 0xef, 0xbe, 0xad, 0xde]
    );
    assert_eq!(shard.read_tensor_bytes("b").unwrap(), [1, 2, 3, 4, 5, 6]);
    assert_eq!(shard.read_tensor_bytes("c").unwrap(), [9]);
    assert_eq!(shard.header().tensor("a").unwrap().dtype(), SafeDtype::U32);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A Hugging Face download (two shards and their index, `config.json`)
/// lists and reads as the Ollama store does: a bank's `_scale` beside its
/// weight is no tensor of its own, every tensor is found by its own name,
/// and an index naming a shard outside the directory is refused.
#[test]
fn a_hugging_face_download_reads_like_the_store() {
    let dir = std::env::temp_dir().join(format!("slipstone-hf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bank = "model.llm.layers.0.mlp.experts.w13_weight";
    let small = |name: &str, data: Vec<u8>| TensorOut {
        name: name.to_owned(),
        dtype: SafeDtype::U8,
        shape: vec![data.len()],
        data,
    };
    write_safetensors(
        &dir.join("model-00001-of-00002.safetensors"),
        vec![
            TensorOut::words(bank.to_owned(), vec![2], &[1, 2]),
            small(&format!("{bank}_scale"), vec![3, 4]),
        ],
        &[],
    )
    .unwrap();
    write_safetensors(
        &dir.join("model-00002-of-00002.safetensors"),
        vec![
            small(&format!("{bank}_amax"), vec![5]),
            small("model.llm.norm.weight", vec![6, 7]),
        ],
        &[],
    )
    .unwrap();
    let index = format!(
        r#"{{"metadata":{{"total_size":9}},"weight_map":{{"{bank}":"model-00001-of-00002.safetensors","{bank}_scale":"model-00001-of-00002.safetensors","{bank}_amax":"model-00002-of-00002.safetensors","model.llm.norm.weight":"model-00002-of-00002.safetensors"}}}}"#
    );
    std::fs::write(dir.join("model.safetensors.index.json"), &index).unwrap();
    std::fs::write(dir.join("config.json"), b"{}").unwrap();

    let src = SourceStore::open_hf(&dir).unwrap();
    let mut names: Vec<&str> = src.tensor_names().collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [bank, &format!("{bank}_amax"), "model.llm.norm.weight"]
    );
    assert_eq!(
        src.tensor(bank, &format!("{bank}_scale")).unwrap().2,
        [3, 4]
    );
    assert_eq!(src.own(bank).unwrap().2, [1, 0, 0, 0, 2, 0, 0, 0]);
    assert_eq!(src.own("model.llm.norm.weight").unwrap().2, [6, 7]);
    assert!(src.own("model.llm.embed.weight").is_err());
    assert_eq!(src.file("config.json").unwrap(), b"{}");
    assert!(src.file("tokenizer.json").is_err());

    // Without the index every shard in the directory is read.
    std::fs::remove_file(dir.join("model.safetensors.index.json")).unwrap();
    assert_eq!(
        SourceStore::open_hf(&dir).unwrap().tensor_names().count(),
        3
    );

    for shard in [
        "../model.safetensors",
        "sub/model.safetensors",
        "model.bin",
        ".hidden.safetensors",
    ] {
        let bad = index.replace("model-00002-of-00002.safetensors", shard);
        std::fs::write(dir.join("model.safetensors.index.json"), bad).unwrap();
        assert!(SourceStore::open_hf(&dir).is_err(), "{shard} taken");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Bytes from a seeded xorshift32 stream, each mapped by `pick`.
fn bytes_of(seed: u32, n: usize, pick: impl Fn(u8) -> u8) -> Vec<u8> {
    let mut state = seed.max(1);
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            pick((state >> 11) as u8)
        })
        .collect()
}

/// One NVFP4 layer and one MXFP8 layer of expert banks, shaped as the
/// release's are scaled down (`hidden` 2304 to 256, `intermediate` 1152
/// to 128, 128 experts to 2: the w13 code bytes `[2, 256, 128]` and w2
/// `[2, 256, 64]` stand for `[128, 2304, 1152]` and `[128, 2304, 576]`),
/// the codes written as `U32` words (the Ollama store), as the release
/// spells them (`U8` for NVFP4, `F8_E4M3` for MXFP8), or as `U8` for both.
fn byte_packed_download(dir: &std::path::Path, layout: &str) {
    let (e, h, f) = (2_usize, 256_usize, 128_usize);
    std::fs::create_dir_all(dir).unwrap();
    let mut tensors = Vec::new();
    for (layer, nvfp4) in [(0_usize, true), (1, false)] {
        for (stem, rows, k) in [("w13", 2 * f, h), ("w2", h, f)] {
            let name = format!("model.llm.layers.{layer}.mlp.experts.{stem}_weight");
            let seed = (layer * 10 + rows) as u32;
            let (per_word, per_scale) = if nvfp4 { (8, 16) } else { (4, 32) };
            let words = k / per_word;
            // Any nibble is an E2M1 code; e4m3fn bytes skip their NaNs.
            let codes = if nvfp4 {
                bytes_of(seed, e * rows * words * 4, |b| b)
            } else {
                bytes_of(seed, e * rows * words * 4, |b| {
                    if b & 0x7f == 0x7f { 0x3e } else { b }
                })
            };
            let (dtype, shape) = match (layout, nvfp4) {
                ("words", _) => (SafeDtype::U32, vec![e, rows, words]),
                ("release", true) | ("bytes", _) => (SafeDtype::U8, vec![e, rows, words * 4]),
                ("release", false) => (SafeDtype::F8E4M3, vec![e, rows, words * 4]),
                _ => unreachable!(),
            };
            tensors.push(TensorOut {
                name: name.clone(),
                dtype,
                shape,
                data: codes,
            });
            let scales = if nvfp4 {
                // e4m3 block scales from 0.5 to 2.
                bytes_of(seed + 1, e * rows * (k / per_scale), |b| 0x30 + (b & 0x0f))
            } else {
                // E8M0 from 2^-7 to 2^7, never the NaN 255.
                bytes_of(seed + 1, e * rows * (k / per_scale), |b| 120 + (b % 15))
            };
            tensors.push(TensorOut {
                name: format!("{name}_scale"),
                dtype: if nvfp4 {
                    SafeDtype::F8E4M3
                } else {
                    SafeDtype::U8
                },
                shape: vec![e, rows, k / per_scale],
                data: scales,
            });
            if nvfp4 {
                let amax: Vec<u8> = [2.5_f32, 3.75]
                    .iter()
                    .flat_map(|a| a.to_le_bytes())
                    .collect();
                tensors.push(TensorOut {
                    name: format!("{name}_amax"),
                    dtype: SafeDtype::F32,
                    shape: vec![e],
                    data: amax,
                });
                tensors.push(TensorOut {
                    name: format!("{name}_outer_scale_denominator"),
                    dtype: SafeDtype::F32,
                    shape: vec![1],
                    data: 2688.0_f32.to_le_bytes().to_vec(),
                });
            }
        }
    }
    write_safetensors(&dir.join("model-00001-of-00001.safetensors"), tensors, &[]).unwrap();
}

/// The release's byte-packed banks (`U8` NVFP4 codes, `F8_E4M3` MXFP8
/// codes, the last dimension four times the store's `U32` word count) are
/// the store's words byte for byte: each layout repacks to the same
/// words and scales, and a byte bank of any other width is refused.
#[test]
fn byte_packed_banks_repack_exactly_as_their_words() {
    let root = std::env::temp_dir().join(format!("slipstone-bytebanks-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let mut outs = Vec::new();
    for layout in ["words", "release", "bytes"] {
        let dir = root.join(layout);
        byte_packed_download(&dir, layout);
        let src = SourceStore::open_hf(&dir).unwrap();
        let mut banks = Vec::new();
        for layer in 0..2 {
            for (stem, dims, deinterleave) in
                [("w13", (2, 256, 256), true), ("w2", (2, 256, 128), false)]
            {
                let name = format!("model.llm.layers.{layer}.mlp.experts.{stem}_weight");
                let b = repack_bank(&src, &name, dims, LowBits::Q3, deinterleave, 2).unwrap();
                assert!(
                    b.rel_mse > 0.0 && b.rel_mse < 0.5,
                    "{layout} {name}: {}",
                    b.rel_mse
                );
                banks.push((b.source, b.qw, b.sb, b.max_abs));
            }
        }
        outs.push(banks);
    }
    assert_eq!(
        outs[0], outs[1],
        "the release's layout repacks as the words"
    );
    assert_eq!(outs[0], outs[2], "U8 codes repack as the words");
    let sources: Vec<_> = outs[0].iter().map(|b| b.0).collect();
    assert_eq!(
        sources,
        [
            SourceBank::Nvfp4,
            SourceBank::Nvfp4,
            SourceBank::Mxfp8,
            SourceBank::Mxfp8
        ]
    );

    // A byte bank whose width is not four times the words is refused, and
    // NVFP4 codes are never read as e4m3 values.
    let dir = root.join("odd");
    std::fs::create_dir_all(&dir).unwrap();
    let w = "model.llm.layers.0.mlp.experts.w2_weight";
    let mut shard =
        SafetensorsShard::open(&root.join("release/model-00001-of-00001.safetensors")).unwrap();
    let names: Vec<String> = shard
        .header()
        .tensors()
        .iter()
        .map(|t| t.name().to_owned())
        .filter(|n| n.starts_with("model.llm.layers.0.mlp.experts.w2"))
        .collect();
    for (case, dtype, width) in [
        ("width", SafeDtype::U8, 63),
        ("e4m3", SafeDtype::F8E4M3, 64),
    ] {
        let mut tensors = Vec::new();
        for n in &names {
            let t = shard.header().tensor(n).unwrap().clone();
            let mut data = shard.read_tensor_bytes(n).unwrap();
            let (dtype, shape) = if n == w {
                data.truncate(2 * 256 * width);
                (dtype, vec![2, 256, width])
            } else {
                (t.dtype(), t.shape().to_vec())
            };
            tensors.push(TensorOut {
                name: n.clone(),
                dtype,
                shape,
                data,
            });
        }
        let path = dir.join("model-00001-of-00001.safetensors");
        let _ = std::fs::remove_file(&path);
        write_safetensors(&path, tensors, &[]).unwrap();
        let src = SourceStore::open_hf(&dir).unwrap();
        let e = repack_bank(&src, w, (2, 256, 128), LowBits::Q3, false, 1).unwrap_err();
        assert!(
            e.to_string().contains("want U32 [2, 256, 16]"),
            "{case}: {e}"
        );
    }
    std::fs::remove_dir_all(&root).unwrap();
}

fn max_rel(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() / (1.0 + f64::from(b).abs()))
        .fold(0.0, f64::max)
}

fn random_bank(
    bits: LowBits,
    experts: usize,
    rows: usize,
    k: usize,
    seed: u32,
) -> Vec<LowBitHostMatrix> {
    (0..experts)
        .map(|e| {
            let w = noise(seed + e as u32 * 7, rows * k);
            LowBitHostMatrix::quantize_rtn(bits, rows, k, &w).unwrap()
        })
        .collect()
}

/// Every Phase 5 kernel against its reference on the device; each cursor
/// kernel bit for bit against its parameter twin; one captured graph
/// replayed at nine positions bit for bit against the eager launches.
/// Skips on a host without CUDA.
#[test]
fn p5_kernels_match_their_references_on_the_device() {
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
        let k3 = Inkling2P3Kernels::load(&ctx).unwrap();
        let k4 = Inkling2P4Kernels::load(&ctx).unwrap();
        let k5 = Inkling2P5Kernels::load(&ctx).unwrap();
        for f in k5.functions() {
            assert_eq!(f.local_bytes().unwrap(), 0, "{}", f.name());
        }
        let up = |v: &[f32]| DeviceSlice::upload(&ctx, v).unwrap();
        let zeros = |n: usize| DeviceSlice::<f32>::zeroed(&ctx, n).unwrap();

        // The low-bit banks: 40 rows (a partial block of warps), k of 3
        // groups (the three-group loop) and of 4 (plus the one-group tail);
        // a route past the experts; shared, per-route and split outputs.
        for bits in [LowBits::Q3, LowBits::Q2] {
            for k in [384, 512] {
                let (experts, rows) = (5, 40);
                let bank = random_bank(bits, experts, rows, k, 11 + k as u32);
                let dev_bank = LowBitBank::upload(&ctx, &bank).unwrap();
                let idx = [3_u32, 0, 7, 4];
                let d_idx = DeviceSlice::upload(&ctx, &idx).unwrap();
                let x = noise(9, k);
                let y = zeros(idx.len() * rows);
                k5.moe_lowbit_gemv(&s, &dev_bank, &d_idx, &up(&x), LowBitOut::Whole(&y), false)
                    .unwrap();
                let want = reference5::moe_lowbit_gemv(&bank, &idx, &x, false).unwrap();
                let got = y.read_on(&s).unwrap();
                assert!(max_rel(&got, &want) < 1e-5, "{bits:?} {k} shared");
                assert!(got[2 * rows..3 * rows].iter().all(|&v| v == 0.0));
                let xr = noise(10, idx.len() * k);
                k5.moe_lowbit_gemv(&s, &dev_bank, &d_idx, &up(&xr), LowBitOut::Whole(&y), true)
                    .unwrap();
                let want = reference5::moe_lowbit_gemv(&bank, &idx, &xr, true).unwrap();
                assert!(
                    max_rel(&y.read_on(&s).unwrap(), &want) < 1e-5,
                    "{bits:?} {k} per-route"
                );
                let (a, b) = (zeros(idx.len() * 16), zeros(idx.len() * 24));
                let split = LowBitOut::Split {
                    first: &a,
                    second: &b,
                    split: 16,
                };
                k5.moe_lowbit_gemv(&s, &dev_bank, &d_idx, &up(&x), split, false)
                    .unwrap();
                let want = reference5::moe_lowbit_gemv(&bank, &idx, &x, false).unwrap();
                let (ga, gb) = (a.read_on(&s).unwrap(), b.read_on(&s).unwrap());
                for r in 0..idx.len() {
                    assert!(
                        max_rel(&ga[r * 16..(r + 1) * 16], &want[r * rows..r * rows + 16]) < 1e-5
                    );
                    assert!(
                        max_rel(
                            &gb[r * 24..(r + 1) * 24],
                            &want[r * rows + 16..(r + 1) * rows]
                        ) < 1e-5
                    );
                }
            }
        }

        // The q4 cache: appends at positions 0..9 into a ring of 6, each
        // checked byte for byte against the host quantizer, the cursor
        // append against the parameter one.
        let (kvh, heads, cap) = (2, 4, 6);
        let width = kvh * HEAD_DIM;
        let c_param = Q4KvCache::zeroed(&ctx, kvh, cap).unwrap();
        let c_cursor = Q4KvCache::zeroed(&ctx, kvh, cap).unwrap();
        let c_global = Q4KvCache::zeroed(&ctx, kvh, 16).unwrap();
        let q8_global = Q8KvCache::zeroed(&ctx, kvh, 16).unwrap();
        let cursor = DecodeCursor::new(&ctx).unwrap();
        let rows = kvh * cap;
        let mut host_k = Q4HostRows::new(rows, vec![0; rows * 16], vec![0; rows * 2]).unwrap();
        let mut host_v = host_k.clone();
        let mut host_gk =
            Q4HostRows::new(kvh * 16, vec![0; kvh * 16 * 16], vec![0; kvh * 32]).unwrap();
        let mut host_gv = host_gk.clone();
        let scratch = SplitKScratch::new(&ctx, heads, 3).unwrap();
        let distances = 5;
        let scale = (1.0 / (HEAD_DIM as f64).sqrt()) as f32;
        for pos in 0..9_usize {
            let kn = noise(100 + pos as u32, width)
                .iter()
                .map(|v| v * 3.0)
                .collect::<Vec<_>>();
            let vn = noise(200 + pos as u32, width);
            let (dk, dv) = (up(&kn), up(&vn));
            k5.kv_append_q4(&s, &dk, &dv, &c_param, pos as u32).unwrap();
            k5.kv_append_q4(&s, &dk, &dv, &c_global, pos as u32)
                .unwrap();
            k3.kv_append(&s, &dk, &dv, &q8_global, pos as u32).unwrap();
            cursor.set(pos).unwrap();
            k5.kv_append_cursor(&s, &dk, &dv, KvRef::Q4(&c_cursor), &cursor)
                .unwrap();
            (host_k, host_v) =
                reference5::kv_append_q4(&host_k, &host_v, &kn, &vn, kvh, cap, pos).unwrap();
            (host_gk, host_gv) =
                reference5::kv_append_q4(&host_gk, &host_gv, &kn, &vn, kvh, 16, pos).unwrap();
            let (gk, gv) = c_param.download(&s).unwrap();
            assert_eq!((&gk, &gv), (&host_k, &host_v), "q4 append at {pos}");
            assert_eq!(
                c_cursor.download(&s).unwrap(),
                (gk, gv),
                "cursor append at {pos}"
            );
            // Attention at seq_len pos + 1: the ring (window 6) and the
            // global cache, against f64 over the dequantized rows, and the
            // cursor kernels bit for bit against the parameter ones.
            let q = up(&noise(300 + pos as u32, heads * HEAD_DIM));
            let rel = up(&noise(400 + pos as u32, heads * distances));
            let sink = up(&noise(500 + pos as u32, heads));
            let (o1, o2) = (zeros(heads * HEAD_DIM), zeros(heads * HEAD_DIM));
            for (cache, host, window, capacity) in [
                (&c_param, (&host_k, &host_v), cap, cap),
                (&c_global, (&host_gk, &host_gv), 0, 16),
            ] {
                let shape = AttentionShape {
                    heads,
                    kv_heads: kvh,
                    seq_len: pos + 1,
                    capacity,
                    distances,
                    scale,
                };
                k5.rel_attn_decode_q4_splitk(
                    &s, &k3, &q, cache, &rel, &sink, &o1, &scratch, shape, window,
                )
                .unwrap();
                let want = reference5::rel_attn_decode_rows(
                    &q.read_on(&s).unwrap(),
                    &host.0.dequantize(),
                    &host.1.dequantize(),
                    &rel.read_on(&s).unwrap(),
                    &sink.read_on(&s).unwrap(),
                    shape,
                    window,
                )
                .unwrap();
                let got = o1.read_on(&s).unwrap();
                assert!(
                    max_rel(&got, &want) < 1e-5,
                    "q4 attention at {pos}, window {window}"
                );
                let cs = CursorAttention {
                    heads,
                    kv_heads: kvh,
                    capacity,
                    distances,
                    scale,
                    window,
                };
                k5.rel_attn_decode_splitk_cursor(
                    &s,
                    &k3,
                    &q,
                    KvRef::Q4(cache),
                    &rel,
                    &sink,
                    &o2,
                    &scratch,
                    cs,
                    &cursor,
                )
                .unwrap();
                assert_eq!(o2.read_on(&s).unwrap(), got, "q4 cursor attention at {pos}");
            }
            // The q8 cursor attention against Phase 3's.
            let shape = AttentionShape {
                heads,
                kv_heads: kvh,
                seq_len: pos + 1,
                capacity: 16,
                distances,
                scale,
            };
            k3.rel_attn_decode_splitk(&s, &q, &q8_global, &rel, &sink, &o1, &scratch, shape, 0)
                .unwrap();
            let cs = CursorAttention {
                heads,
                kv_heads: kvh,
                capacity: 16,
                distances,
                scale,
                window: 0,
            };
            k5.rel_attn_decode_splitk_cursor(
                &s,
                &k3,
                &q,
                KvRef::Q8(&q8_global),
                &rel,
                &sink,
                &o2,
                &scratch,
                cs,
                &cursor,
            )
            .unwrap();
            assert_eq!(
                o2.read_on(&s).unwrap(),
                o1.read_on(&s).unwrap(),
                "q8 cursor attention at {pos}"
            );
        }
        // The q8 cursor append against Phase 3's.
        let a = Q8KvCache::zeroed(&ctx, kvh, 4).unwrap();
        let b = Q8KvCache::zeroed(&ctx, kvh, 4).unwrap();
        for pos in 0..6_usize {
            let (dk, dv) = (
                up(&noise(700 + pos as u32, width)),
                up(&noise(800 + pos as u32, width)),
            );
            k3.kv_append(&s, &dk, &dv, &a, pos as u32).unwrap();
            cursor.set(pos).unwrap();
            k5.kv_append_cursor(&s, &dk, &dv, KvRef::Q8(&b), &cursor)
                .unwrap();
            s.synchronize().unwrap();
            assert_eq!(
                a.download().unwrap(),
                b.download().unwrap(),
                "q8 cursor append at {pos}"
            );
        }

        // The relative table and the query's tau at positions on both sides
        // of the log floor (8), and past the table's end (clamped).
        let taus = TauTable::new(&ctx, 0.5, 8.0, 40).unwrap();
        let (h, d_rel, range) = (3, 16, 37);
        let r = up(&noise(900, h * d_rel));
        let sc = up(&noise(901, h * d_rel));
        let proj = up(&noise(902, d_rel * range));
        let (t1, t2) = (zeros(h * range), zeros(h * range));
        for pos in [0_usize, 7, 8, 20, 39, 100] {
            cursor.set(pos).unwrap();
            let tau = log_scale_tau(0.5, 8.0, pos.min(39));
            let t = RelTable {
                r: &r,
                scale: &sc,
                proj: &proj,
                heads: h,
                d_rel,
                range,
                clip: 2.0,
                tau,
            };
            k4.rel_clip_table(&s, t, &t1).unwrap();
            k5.rel_clip_table_cursor(&s, RelTable { tau: 1.0, ..t }, &taus, &cursor, &t2)
                .unwrap();
            assert_eq!(
                t2.read_on(&s).unwrap(),
                t1.read_on(&s).unwrap(),
                "rel table at {pos}"
            );
            let x = noise(903, 300);
            let dx = up(&x);
            k5.tau_scale_cursor(&s, &dx, &taus, &cursor).unwrap();
            let want: Vec<f32> = x.iter().map(|v| v * tau).collect();
            assert_eq!(dx.read_on(&s).unwrap(), want, "tau at {pos}");
        }
        assert!(
            k5.rel_clip_table_cursor(
                &s,
                RelTable {
                    r: &r,
                    scale: &sc,
                    proj: &proj,
                    heads: h,
                    d_rel,
                    range,
                    clip: 2.0,
                    tau: 1.5
                },
                &taus,
                &cursor,
                &t2
            )
            .is_err()
        );

        // One graph, captured once, replayed at nine positions: append and
        // attend over a q4 ring, bit for bit against eager launches.
        let ring_g = Q4KvCache::zeroed(&ctx, kvh, cap).unwrap();
        let ring_e = Q4KvCache::zeroed(&ctx, kvh, cap).unwrap();
        let (dk, dv) = (zeros(width), zeros(width));
        let q = zeros(heads * HEAD_DIM);
        let rel = up(&noise(1000, heads * distances));
        let sink = up(&noise(1001, heads));
        let (og, oe) = (zeros(heads * HEAD_DIM), zeros(heads * HEAD_DIM));
        let cs = CursorAttention {
            heads,
            kv_heads: kvh,
            capacity: cap,
            distances,
            scale,
            window: cap,
        };
        let graph = s
            .capture(|st| {
                k5.kv_append_cursor(st, &dk, &dv, KvRef::Q4(&ring_g), &cursor)?;
                k5.rel_attn_decode_splitk_cursor(
                    st,
                    &k3,
                    &q,
                    KvRef::Q4(&ring_g),
                    &rel,
                    &sink,
                    &og,
                    &scratch,
                    cs,
                    &cursor,
                )
            })
            .unwrap();
        for pos in 0..9_usize {
            dk.write(&noise(1100 + pos as u32, width)).unwrap();
            dv.write(&noise(1200 + pos as u32, width)).unwrap();
            q.write(&noise(1300 + pos as u32, heads * HEAD_DIM))
                .unwrap();
            cursor.set(pos).unwrap();
            graph.launch(&s).unwrap();
            let g = og.read_on(&s).unwrap();
            k5.kv_append_q4(&s, &dk, &dv, &ring_e, pos as u32).unwrap();
            let shape = AttentionShape {
                heads,
                kv_heads: kvh,
                seq_len: pos + 1,
                capacity: cap,
                distances,
                scale,
            };
            k5.rel_attn_decode_q4_splitk(
                &s, &k3, &q, &ring_e, &rel, &sink, &oe, &scratch, shape, cap,
            )
            .unwrap();
            assert_eq!(g, oe.read_on(&s).unwrap(), "graph replay at {pos}");
            assert_eq!(ring_g.download(&s).unwrap(), ring_e.download(&s).unwrap());
        }
        drop(graph);
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
    assert!(!cuda.is_poisoned());
}

/// `--upgrade-from` never copies companion JSON past the bound, and a
/// directory that appears at the destination before publication is not
/// replaced.
#[test]
fn upgrade_caps_companion_json_and_publication_claims_the_name() {
    let root = std::env::temp_dir().join(format!("slipstone-upcap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let src = root.join("src");
    std::fs::create_dir_all(&src).unwrap();
    // A sparse companion one byte past the bound: refused before a byte
    // is copied.
    let big = std::fs::File::create(src.join("config.json")).unwrap();
    big.set_len(JSON_BYTES_MAX + 1).unwrap();
    drop(big);
    let dst = root.join("dst");
    let e = upgrade_checkpoint(&src, &dst, 1, AttnQuant::Q8, &mut |_| {}).unwrap_err();
    assert!(e.to_string().contains("past the bound"), "{e}");
    assert_eq!(
        std::fs::metadata(dst.join("config.json")).map_or(0, |m| m.len()),
        0
    );

    // A destination created after staging began (empty, so a bare rename
    // would take it) is refused.
    let out = root.join("out");
    let staging = Staging::new(&out).unwrap();
    std::fs::write(staging.path().join("f"), b"x").unwrap();
    std::fs::create_dir(&out).unwrap();
    let e = staging.publish().unwrap_err();
    assert!(e.to_string().contains("already exists"), "{e}");
    assert!(
        std::fs::read_dir(&out).unwrap().next().is_none(),
        "untouched"
    );
    std::fs::remove_dir(&out).unwrap();
    let staging = Staging::new(&out).unwrap();
    std::fs::write(staging.path().join("f"), b"x").unwrap();
    staging.publish().unwrap();
    assert!(out.join("f").is_file());
    let _ = std::fs::remove_dir_all(&root);
}
