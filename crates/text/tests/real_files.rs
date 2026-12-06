//! Ignored-by-default integration test exercising `slipstone-text`'s tokenizer reader over
//! real `tokenizer.json`, `tokenizer_config.json`, and `special_tokens_map.json` supplied via
//! `SLIPSTONE_TEST_JSON_DIR`.
//!
//! The existing reference test (`tokenizer::tests::reference::inkling2_tokenizer_frames`) passes
//! an empty `special_tokens_map_json`; this test covers all three files directly, including a pass
//! with `special_tokens_map.json` alone so Priority 4 in `apply_special_token_config` is reached.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "real-file integration test panics on missing env var, I/O error, or reader refusal"
)]

use std::fs;
use std::path::{Path, PathBuf};

use slipstone_text::tokenizer::{
    Tokenizer, TokenizerConfig, TokenizerType, load_from_bytes_with_config,
};

const TOKENIZER_IGNORED_SUMMARY: &str = "\
tokenizer.json:top=[padding,post_processor,truncation,version],\
model=[byte_fallback,continuing_subword_prefix,dropout,end_of_word_suffix,fuse_unk,unk_token],\
added_tokens=[lstrip,rstrip,single_word],\
pre_tokenizer.ByteLevel=[trim_offsets],\
decoder=[add_prefix_space,trim_offsets,use_regex]; \
tokenizer_config.json:[added_tokens_decoder,clean_up_tokenization_spaces,extra_special_tokens,fix_mistral_regex,model_max_length,response_template,tokenizer_class]; \
special_tokens_map.json:[additional_special_tokens]; \
generation_config.json:[do_sample,pad_token_id,temperature]; \
config.json:[architectures,model_type,mtp_config,text_config,vision_config]";

fn require_json_dir() -> PathBuf {
    match std::env::var_os("SLIPSTONE_TEST_JSON_DIR") {
        Some(raw_path) if !raw_path.is_empty() => PathBuf::from(raw_path),
        _ => panic!(
            "SLIPSTONE_TEST_JSON_DIR is not set (or empty); set SLIPSTONE_TEST_JSON_DIR to run this test"
        ),
    }
}

fn read_bytes(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()))
}

fn load_or_refuse(tokenizer_json: &[u8], cfg: &TokenizerConfig, label: &str) -> Tokenizer {
    match load_from_bytes_with_config(tokenizer_json, Some(cfg)) {
        Ok(tok) => tok,
        Err(err) => {
            println!("text::tokenizer::load_from_bytes_with_config ({label}): REFUSES: {err}");
            panic!("text::tokenizer::load_from_bytes_with_config ({label}) REFUSES: {err}");
        }
    }
}

#[test]
#[ignore = "needs SLIPSTONE_TEST_JSON_DIR"]
fn text_tokenizer_real_files_with_special_tokens_map() {
    let dir = require_json_dir();
    let tokenizer_json = read_bytes(&dir.join("tokenizer.json"));
    let tokenizer_config_json = read_bytes(&dir.join("tokenizer_config.json"));
    let special_tokens_map_json = read_bytes(&dir.join("special_tokens_map.json"));
    let generation_config_json = read_bytes(&dir.join("generation_config.json"));
    let config_json = read_bytes(&dir.join("config.json"));

    // 1. Exact three files requested: tokenizer.json + tokenizer_config.json + special_tokens_map.json.
    let cfg_three = TokenizerConfig {
        tokenizer_config_json: tokenizer_config_json.clone(),
        generation_config_json: Vec::new(),
        special_tokens_map_json: special_tokens_map_json.clone(),
        config_json: Vec::new(),
    };
    let tok_three = load_or_refuse(
        &tokenizer_json,
        &cfg_three,
        "tokenizer.json + tokenizer_config.json + special_tokens_map.json",
    );

    assert_eq!(tok_three.tokenizer_type(), TokenizerType::Bpe);
    assert_eq!(tok_three.vocab_size(), 200_058);
    assert_eq!(tok_three.vocabulary().merges.len(), 424_413);
    assert_eq!(tok_three.eos_tokens(), &[200_006]);
    assert_eq!(tok_three.pad(), 199_999);
    assert_eq!(tok_three.bos(), -1);
    assert!(!tok_three.add_bos());
    assert!(!tok_three.vocabulary().add_eos);
    assert_eq!(
        tok_three.get_special_token("<|unused_200054|>"),
        Some(200_054)
    );

    // 2. special_tokens_map.json alone with tokenizer.json: exercises Priority 4 directly.
    let cfg_map_only = TokenizerConfig {
        tokenizer_config_json: Vec::new(),
        generation_config_json: Vec::new(),
        special_tokens_map_json: special_tokens_map_json.clone(),
        config_json: Vec::new(),
    };
    let tok_map_only = load_or_refuse(
        &tokenizer_json,
        &cfg_map_only,
        "tokenizer.json + special_tokens_map.json",
    );
    assert_eq!(tok_map_only.vocab_size(), 200_058);
    assert_eq!(tok_map_only.vocabulary().merges.len(), 424_413);
    assert_eq!(tok_map_only.eos_tokens(), &[200_006]);
    assert_eq!(tok_map_only.pad(), 199_999);
    assert_eq!(tok_map_only.bos(), -1);

    // 3. Full companion stack (including generation_config.json and config.json).
    let cfg_all = TokenizerConfig {
        tokenizer_config_json,
        generation_config_json,
        special_tokens_map_json,
        config_json,
    };
    let tok_all = load_or_refuse(&tokenizer_json, &cfg_all, "all companions");
    assert_eq!(tok_all.vocab_size(), 200_058);
    assert_eq!(tok_all.vocabulary().merges.len(), 424_413);
    assert_eq!(tok_all.eos_tokens(), &[200_006]);
    assert_eq!(tok_all.pad(), 199_999);
    assert_eq!(tok_all.bos(), -1);

    let sample = "<|message_user|><|content_text|>héllo wörld 中文 🌍\n\n  1234<|end_message|>";
    let ids = tok_three.encode(sample, false);
    assert_eq!(tok_three.decode(&ids), sample);
    assert_eq!(tok_map_only.encode(sample, false), ids);
    assert_eq!(tok_all.encode(sample, false), ids);

    println!(
        "text::tokenizer::load_from_bytes_with_config \
         (tokenizer.json + tokenizer_config.json + special_tokens_map.json): PARSES \
         bytes={} vocab_size={} merges={} eos={:?} pad={} bos={} add_bos={} add_eos={} \
         special_tokens_map_only_eos={:?} special_tokens_map_only_pad={} \
         ignored(READ)={TOKENIZER_IGNORED_SUMMARY}",
        tokenizer_json.len(),
        tok_three.vocab_size(),
        tok_three.vocabulary().merges.len(),
        tok_three.eos_tokens(),
        tok_three.pad(),
        tok_three.bos(),
        tok_three.add_bos(),
        tok_three.vocabulary().add_eos,
        tok_map_only.eos_tokens(),
        tok_map_only.pad(),
    );
}
