// Ported from Ollama's mlxrunner/tokenizer/tokenizer_reference_test.go (MIT licence), see
// LICENSE-ollama. Go reads the tokenizer from installed MLX models; here the vocabulary comes from
// a path in an environment variable and the tests are ignored by default:
//
//   SLIPSTONE_TEST_REFERENCE_TOKENIZER=<tokenizer.json> SLIPSTONE_TEST_REFERENCE_MODEL=<model, e.g. qwen3.8:27b-nvfp4>
//   SLIPSTONE_TEST_INKLING_TOKENIZER_DIR=<folder holding Inkling 2 Mini's tokenizer.json and companions>
//
// Go's VERIFY_TOKENIZERS mode (Hugging Face tokenizers in Python) is not ported: it runs Python.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "test code: a failed expectation panics"
)]

#[rustfmt::skip] // kept byte for byte as the generator writes it (reference/cases.rs)
mod cases;

// The engine's SHA-256, shared by path so the text crate needs no dependency.
#[allow(
    unreachable_pub,
    dead_code,
    reason = "a shared module; these tests use the hasher only"
)]
#[path = "../../../../engine/src/sha256.rs"]
mod sha256;

use super::super::{TokenizerConfig, load_from_bytes, load_from_bytes_with_config};

fn env_path(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

#[test]
#[ignore = "needs SLIPSTONE_TEST_REFERENCE_TOKENIZER and SLIPSTONE_TEST_REFERENCE_MODEL"]
fn test_tokenizer_reference() {
    let (Some(path), Some(model)) = (
        env_path("SLIPSTONE_TEST_REFERENCE_TOKENIZER"),
        env_path("SLIPSTONE_TEST_REFERENCE_MODEL"),
    ) else {
        panic!("set SLIPSTONE_TEST_REFERENCE_TOKENIZER and SLIPSTONE_TEST_REFERENCE_MODEL");
    };
    let Some((family, _, model_cases)) = cases::MODELS.iter().find(|(_, m, _)| *m == model) else {
        panic!("unknown model {model}");
    };
    let doc = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let tok = load_from_bytes(&doc).unwrap_or_else(|e| panic!("load {path}: {e}"));
    let mut all: Vec<(&str, &str, &[i32])> = Vec::new();
    for (name, input, wants) in cases::CASES {
        let want = wants
            .iter()
            .find(|(f, _)| f == family)
            .map_or_else(|| panic!("{name}: no want for {family}"), |(_, ids)| *ids);
        all.push((name, input, want));
    }
    all.extend(model_cases.iter().copied());
    let mut failed = Vec::new();
    for (name, input, want) in &all {
        let got = tok.encode(input, false);
        if got != *want {
            failed.push(format!(
                "{name}: token IDs for {input:?}\n got: {got:?}\nwant: {want:?}"
            ));
        }
    }
    eprintln!("{model}: {} cases, {} failed", all.len(), failed.len());
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
#[ignore = "needs SLIPSTONE_TEST_INKLING_TOKENIZER_DIR (Inkling 2 Mini's tokenizer.json is not on Linux)"]
fn inkling2_tokenizer_frames() {
    let dir = env_path("SLIPSTONE_TEST_INKLING_TOKENIZER_DIR")
        .expect("set SLIPSTONE_TEST_INKLING_TOKENIZER_DIR");
    let read = |name: &str| std::fs::read(format!("{dir}/{name}")).unwrap_or_default();
    let config = TokenizerConfig {
        tokenizer_config_json: read("tokenizer_config.json"),
        generation_config_json: read("generation_config.json"),
        // Inkling 2's loader (mlxrunner/model/inkling2/model.go:87) passes no special_tokens_map.
        special_tokens_map_json: Vec::new(),
        config_json: read("config.json"),
    };
    let doc = std::fs::read(format!("{dir}/tokenizer.json")).expect("tokenizer.json");
    let tok = load_from_bytes_with_config(&doc, Some(&config)).unwrap();
    // Ids from Inkling 2 Mini's tokenizer_config.json and generation_config.json.
    assert_eq!(tok.eos_tokens(), &[200_006]);
    assert_eq!(tok.pad(), 199_999);
    for (text, id) in [
        ("<|message_user|>", 200_000),
        ("<|message_model|>", 200_001),
        ("<|message_system|>", 200_002),
        ("<|message_tool|>", 200_003),
        ("<|content_text|>", 200_004),
        ("<|content_model_end_sampling|>", 200_006),
        ("<|content_thinking|>", 200_008),
        ("<|end_message|>", 200_010),
        ("<|content_tool_error|>", 200_022),
    ] {
        assert_eq!(tok.encode(text, false), vec![id], "{text}");
        assert_eq!(tok.decode(&[id]), text, "{text}");
    }
    let text = "<|message_user|><|content_text|>héllo wörld 中文 🌍\n\n  1234<|end_message|>";
    let ids = tok.encode(text, false);
    assert_eq!(tok.decode(&ids), text);
}

/// The SHA-256 of Inkling 2 Mini's tokenizer.json (26,178,678 bytes), as published with the
/// NVFP4 release.
const INKLING_TOKENIZER_JSON_SHA256: &str =
    "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6";

/// on Inkling 2 Mini's REAL tokenizer.json, pinned by its SHA-256, the streamed
/// reader takes the file and yields the SAME tokenizer as the document reader: every field, and
/// the encode and decode of every reference case's text and of Inkling 2's frames. Prints both
/// readers' times.
#[test]
#[ignore = "needs SLIPSTONE_TEST_INKLING_TOKENIZER_DIR (Inkling 2 Mini's tokenizer.json, pinned by its SHA-256)"]
fn inkling2_streamed_reader_equals_document_reader() {
    use std::fmt::Write as _;
    use std::time::Instant;

    use super::super::load::{load_from_tokenizer_document, streamed};

    let dir = env_path("SLIPSTONE_TEST_INKLING_TOKENIZER_DIR")
        .expect("set SLIPSTONE_TEST_INKLING_TOKENIZER_DIR");
    let doc = std::fs::read(format!("{dir}/tokenizer.json")).expect("tokenizer.json");
    let mut hasher = sha256::Sha256::new();
    hasher.update(&doc);
    let mut hex = String::new();
    for b in hasher.finalize() {
        write!(hex, "{b:02x}").unwrap();
    }
    assert_eq!(
        hex, INKLING_TOKENIZER_JSON_SHA256,
        "the pinned tokenizer.json"
    );

    let started = Instant::now();
    let document = load_from_tokenizer_document(&doc).expect("the document reader");
    let document_ms = started.elapsed().as_secs_f64() * 1000.0;
    let started = Instant::now();
    let taken = streamed::load(&doc).expect("the streamed reader takes the real file");
    let streamed_ms = started.elapsed().as_secs_f64() * 1000.0;

    let frames = "<|message_user|><|content_text|>héllo wörld 中文 🌍\n\n  1234<|end_message|>";
    let mut texts: Vec<&str> = cases::CASES.iter().map(|(_, input, _)| *input).collect();
    texts.extend([
        frames,
        "<|message_model|><|content_thinking|>a<|content_model_end_sampling|>",
        "<|content_tool_error|> x",
    ]);
    super::assert_same_tokenizer(&taken, &document, &texts, "inkling2");
    assert_eq!(taken.vocab.values.len(), document.vocab.values.len());
    assert_eq!(taken.vocab.merges.len(), 424_413, "every merge pair");
    println!(
        "inkling2 tokenizer.json bytes={} sha256={hex} document_ms={document_ms:.1} streamed_ms={streamed_ms:.1} values={} merges={} special_tokens={}",
        doc.len(),
        taken.vocab.values.len(),
        taken.vocab.merges.len(),
        taken.special_tokens.len()
    );
}

/// TOKENIZER-1: differential parity and Linux release timing measurement on the pinned Inkling 2
/// Mini `tokenizer.json` (16K and 48K A1-shaped prompts, median of 9 repeats after 1 warmup).
/// Reports baseline vs new single-threaded vs candidate parallel encode, merge-path share, regex
/// window overflow spill count, and `/proc/loadavg` before and after.
#[test]
#[ignore = "Linux timing measurement: needs SLIPSTONE_TEST_INKLING_TOKENIZER_DIR"]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "ignored Linux timing benchmark reporting medians and ratios"
)]
fn inkling2_differential_and_linux_timing_16k_48k() {
    use std::fmt::Write as _;
    use std::time::Instant;

    const REPEATS: usize = 9;

    let read_loadavg = || -> String {
        std::fs::read_to_string("/proc/loadavg")
            .unwrap_or_else(|_| "unavailable".to_owned())
            .trim()
            .to_owned()
    };

    let dir = env_path("SLIPSTONE_TEST_INKLING_TOKENIZER_DIR")
        .expect("set SLIPSTONE_TEST_INKLING_TOKENIZER_DIR");
    let doc = std::fs::read(format!("{dir}/tokenizer.json")).expect("tokenizer.json");
    let mut hasher = sha256::Sha256::new();
    hasher.update(&doc);
    let mut hex = String::new();
    for b in hasher.finalize() {
        write!(hex, "{b:02x}").unwrap();
    }
    assert_eq!(
        hex, INKLING_TOKENIZER_JSON_SHA256,
        "the pinned tokenizer.json"
    );

    let load_before = read_loadavg();
    let t_load = Instant::now();
    let tok = load_from_bytes(&doc).expect("load tokenizer.json");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    // 1. Exact differential parity on every reference case, Inkling frames, CJK, emoji, empty, 1-byte.
    let mut parity_texts: Vec<&str> = cases::CASES.iter().map(|(_, input, _)| *input).collect();
    parity_texts.extend([
        "",
        "a",
        " ",
        "\n",
        "<|message_user|><|content_text|>héllo wörld 中文 🌍\n\n  1234<|end_message|>",
        "<|message_model|><|content_thinking|>step 1: check 1234567890<|content_model_end_sampling|>",
        "<|content_tool_error|>{\"error\":\"timeout\",\"ms\":42}",
    ]);
    for text in parity_texts {
        for bos in [false, true] {
            let got = tok.encode(text, bos);
            let want = super::reference_encode(&tok, text, bos);
            assert_eq!(
                got,
                want,
                "inkling2 parity mismatch for len={} bos={bos}",
                text.len()
            );
        }
    }

    // 2. Build realistic A1-shaped prompts targeting ~16,384 and ~48,128 tokens.
    let paragraph = concat!(
        "fn verify_manifest(path: &str, expected: &[u8; 32]) -> Result<usize, Error> {\n",
        "    // Check the pinned digest before binding 1,250 safetensors layers (20.16 GB).\n",
        "    let payload = {\"model\": \"inkling-2-mini:26b-a5b-nvfp4\", \"ctx\": 65536, \"ok\": true};\n",
        "    let note = \"Summary: don't skip per-request checks; 中文测试 & emoji 🌍✨ 987654321.\";\n",
        "    Ok(payload.len() + note.len())\n",
        "}\n\n",
    );
    let build_prompt = |target_tokens: usize| -> String {
        let header = "<|message_system|><|content_text|>You are a careful systems engineer.<|end_message|><|message_user|><|content_text|>";
        let footer = "<|end_message|><|message_model|><|content_thinking|>";
        let unit_tokens = tok.encode(paragraph, false).len().max(1);
        let reps = target_tokens / unit_tokens;
        let mut s =
            String::with_capacity(header.len() + paragraph.len() * (reps + 1) + footer.len());
        s.push_str(header);
        for _ in 0..reps {
            s.push_str(paragraph);
        }
        s.push_str(footer);
        s
    };

    let median = |vals: &mut [f64]| -> (f64, f64, f64) {
        vals.sort_by(f64::total_cmp);
        (vals[vals.len() / 2], vals[0], vals[vals.len() - 1])
    };

    // F3.2: measure byte_level_ids construction alone (9 trials after 1 warmup) on a cloned
    // vocabulary so the measured tokenizer stays untouched.
    let mut vocab_for_init = tok.vocab.clone();
    super::super::load::init_byte_level_ids(std::hint::black_box(&mut vocab_for_init));
    let mut bl_us = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        let t0 = Instant::now();
        super::super::load::init_byte_level_ids(std::hint::black_box(&mut vocab_for_init));
        bl_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let (bl_med, bl_min, bl_max) = median(&mut bl_us);
    drop(vocab_for_init);

    println!("loadavg_before={load_before}");
    println!("inkling2 load_from_bytes_ms={load_ms:.2}");
    println!("inkling2 byte_level_ids_init_us={bl_med:.2} (min={bl_min:.2} max={bl_max:.2})");

    for (label, target) in [("16K", 16_384_usize), ("48K", 48_128_usize)] {
        let prompt = build_prompt(target);
        let ref_ids = super::reference_encode(&tok, &prompt, false);
        let (new_ids, stats) = tok.encode_with_stats(&prompt, false, true);
        let par_ids = tok.encode_parallel_candidate(&prompt, false);
        assert_eq!(new_ids, ref_ids, "{label}: new != reference");
        assert_eq!(par_ids, ref_ids, "{label}: parallel != reference");

        // Warmup
        let _ = super::reference_encode(&tok, &prompt, false);
        let _ = tok.encode(&prompt, false);
        let _ = tok.encode_parallel_candidate(&prompt, false);

        let mut ref_ms = Vec::with_capacity(REPEATS);
        let mut serial_ms = Vec::with_capacity(REPEATS);
        let mut parallel_ms = Vec::with_capacity(REPEATS);
        for _ in 0..REPEATS {
            let t0 = Instant::now();
            let r = super::reference_encode(&tok, &prompt, false);
            ref_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(r.len(), ref_ids.len());

            let t1 = Instant::now();
            let n = tok.encode(&prompt, false);
            serial_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(n.len(), new_ids.len());

            let t2 = Instant::now();
            let p = tok.encode_parallel_candidate(&prompt, false);
            parallel_ms.push(t2.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(p.len(), par_ids.len());
        }

        let (ref_med, ref_min, ref_max) = median(&mut ref_ms);
        let (serial_med, serial_min, serial_max) = median(&mut serial_ms);
        let (parallel_med, parallel_min, parallel_max) = median(&mut parallel_ms);
        let merge_piece_pct = if stats.total_pieces == 0 {
            0.0
        } else {
            (stats.merge_pieces as f64) * 100.0 / (stats.total_pieces as f64)
        };
        let merge_ms = (stats.merge_ns as f64) / 1_000_000.0;
        let merge_time_pct = if serial_med > 0.0 {
            merge_ms * 100.0 / serial_med
        } else {
            0.0
        };
        println!(
            "prompt={label} bytes={} tokens={} ref_med_ms={ref_med:.2} (min={ref_min:.2} max={ref_max:.2}) new_serial_med_ms={serial_med:.2} (min={serial_min:.2} max={serial_max:.2}) new_parallel_med_ms={parallel_med:.2} (min={parallel_min:.2} max={parallel_max:.2}) speedup_serial={:.2}x total_pieces={} merge_pieces={} ({merge_piece_pct:.1}%) merge_ms={merge_ms:.2} ({merge_time_pct:.1}% of serial) regex_overflow_spills={}",
            prompt.len(),
            new_ids.len(),
            ref_med / serial_med,
            stats.total_pieces,
            stats.merge_pieces,
            stats.overflow_spills
        );
    }

    // 3. F1 spill-shape bench: [a-z]+|[0-9]+ Isolated Split on one 32,768-byte letter run
    //    followed by 512 alternating 65-byte digit and letter runs (9 trials after 1 warmup).
    let spill_doc = r#"{"model":{"type":"BPE","vocab":{"a":0,"0":1},"merges":[]},"pre_tokenizer":{"type":"Split","pattern":{"Regex":"[a-z]+|[0-9]+"},"behavior":"Isolated","invert":false}}"#;
    let spill_tok = load_from_bytes(spill_doc.as_bytes()).expect("load spill tokenizer");
    let spill_stage = &spill_tok.pretokenizer.as_ref().unwrap()[0];
    let mut spill_text = String::with_capacity(32_768 + 512 * 65);
    spill_text.extend(std::iter::repeat_n('a', 32_768));
    for i in 0..512 {
        let ch = if i % 2 == 0 { '0' } else { 'a' };
        spill_text.extend(std::iter::repeat_n(ch, 65));
    }
    let ref_spill_pieces = super::reference_pretokenizer_split(spill_stage, &spill_text);
    let mut got_spill_pieces = Vec::new();
    let mut check_scratch = super::super::regex::RegexScratch::new();
    spill_stage.split_for_each(&spill_text, &mut check_scratch, |p| {
        got_spill_pieces.push(p.to_owned());
    });
    assert_eq!(
        got_spill_pieces, ref_spill_pieces,
        "spill_split parity mismatch"
    );
    assert_eq!(got_spill_pieces.len(), 513);
    assert!(
        check_scratch.overflow_reset_work <= check_scratch.overflow_spills,
        "reset_work={} > spills={}",
        check_scratch.overflow_reset_work,
        check_scratch.overflow_spills
    );

    // Warmup
    let _ = super::reference_pretokenizer_split(spill_stage, &spill_text);
    let mut warm_scratch = super::super::regex::RegexScratch::new();
    spill_stage.split_for_each(&spill_text, &mut warm_scratch, |p| {
        let _ = std::hint::black_box(p.len());
    });

    let mut spill_ref_ms = Vec::with_capacity(REPEATS);
    let mut spill_new_ms = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        let t0 = Instant::now();
        let r = super::reference_pretokenizer_split(spill_stage, &spill_text);
        spill_ref_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(r.len(), ref_spill_pieces.len());

        let t1 = Instant::now();
        let mut sc = super::super::regex::RegexScratch::new();
        let mut n_pieces = 0usize;
        let mut n_bytes = 0usize;
        spill_stage.split_for_each(&spill_text, &mut sc, |p| {
            n_pieces += 1;
            n_bytes += p.len();
        });
        spill_new_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(n_pieces, ref_spill_pieces.len());
        assert_eq!(n_bytes, spill_text.len());
    }
    let (sref_med, sref_min, sref_max) = median(&mut spill_ref_ms);
    let (snew_med, snew_min, snew_max) = median(&mut spill_new_ms);
    println!(
        "spill_split=N32768_k512 bytes={} pieces={} ref_med_ms={sref_med:.2} (min={sref_min:.2} max={sref_max:.2}) new_serial_med_ms={snew_med:.2} (min={snew_min:.2} max={snew_max:.2}) speedup_serial={:.2}x overflow_spills={} overflow_reset_work={}",
        spill_text.len(),
        ref_spill_pieces.len(),
        sref_med / snew_med,
        check_scratch.overflow_spills,
        check_scratch.overflow_reset_work
    );

    println!("loadavg_after={}", read_loadavg());
}
