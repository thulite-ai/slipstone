//! The device layer on any host: the driver code table, refusal names, and
//! an absent runtime refused by name rather than by a panic.
#![allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "fixtures")]

use std::path::Path;

use slipstone_engine::Refusal;
use slipstone_engine::codes::{CODES, name};
use slipstone_engine::inkling2::serve::chat::parse_chat;
use slipstone_engine::inkling2::serve::{ServeConfig, parse_turn_for};

#[test]
fn every_named_code_is_found_and_the_table_ascends() {
    assert!(CODES.windows(2).all(|p| p[0].0 < p[1].0));
    assert_eq!(name(0), "CUDA_SUCCESS");
    assert_eq!(name(2), "CUDA_ERROR_OUT_OF_MEMORY");
    assert_eq!(name(218), "CUDA_ERROR_INVALID_PTX");
    assert_eq!(name(222), "CUDA_ERROR_UNSUPPORTED_PTX_VERSION");
    assert_eq!(name(700), "CUDA_ERROR_ILLEGAL_ADDRESS");
    assert_eq!(name(999), "CUDA_ERROR_UNKNOWN");
    assert_eq!(name(12_345), "CUDA_ERROR_UNNAMED");
    for (code, n) in CODES {
        assert_eq!(name(code), n);
    }
}

#[test]
fn refusals_print_their_call_and_code() {
    let r = Refusal::Driver {
        call: "cuMemAlloc_v2",
        code: 2,
        name: name(2),
    };
    assert_eq!(r.to_string(), "cuMemAlloc_v2: CUDA_ERROR_OUT_OF_MEMORY (2)");
}

fn example_json(file: &str, model: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples")
        .join(file);
    let src = std::fs::read_to_string(&path).unwrap();
    let start = src.find("<<EOF\n").unwrap().saturating_add("<<EOF\n".len());
    let end = src[start..].find("\nEOF").unwrap().saturating_add(start);
    let b64 = src
        .lines()
        .find_map(|l| {
            l.trim()
                .strip_prefix("B64=\"")
                .filter(|rest| rest.starts_with("iVBOR"))
                .and_then(|rest| rest.strip_suffix('"'))
        })
        .unwrap_or("");
    src[start..end]
        .replace("$MODEL", model)
        .replace("${MIME}", "image/png")
        .replace("${B64}", b64)
}

#[test]
fn example_request_bodies_parse_cleanly() {
    let cfg = ServeConfig {
        alias: "bonsai-2.5-27b".to_owned(),
        vision: true,
        ..ServeConfig::default()
    };
    let (turn, opts) = parse_chat(example_json("chat.sh", &cfg.alias).as_bytes(), &cfg).unwrap();
    assert!(!opts.stream);
    assert!(opts.ignored.is_empty(), "ignored: {:?}", opts.ignored);
    assert_eq!(turn.stop.len(), 1);

    let (_, opts) = parse_chat(example_json("stream.sh", &cfg.alias).as_bytes(), &cfg).unwrap();
    assert!(opts.stream);
    assert!(opts.include_usage);
    assert!(opts.ignored.is_empty(), "ignored: {:?}", opts.ignored);

    let turn = parse_turn_for(example_json("responses.sh", &cfg.alias).as_bytes(), &cfg).unwrap();
    assert_eq!(turn.max_output_tokens, 128);

    let (turn, opts) = parse_chat(example_json("tools.sh", &cfg.alias).as_bytes(), &cfg).unwrap();
    assert!(opts.ignored.is_empty(), "ignored: {:?}", opts.ignored);
    assert_eq!(turn.tools.len(), 1);

    let (turn, opts) =
        parse_chat(example_json("json-schema.sh", &cfg.alias).as_bytes(), &cfg).unwrap();
    assert!(opts.ignored.is_empty(), "ignored: {:?}", opts.ignored);
    assert!(turn.schema.is_some());

    let inkling = ServeConfig {
        alias: "inkling-2-mini".to_owned(),
        vision: true,
        ..ServeConfig::default()
    };
    let (turn, opts) = parse_chat(
        example_json("vision.sh", &inkling.alias).as_bytes(),
        &inkling,
    )
    .unwrap();
    assert!(opts.ignored.is_empty(), "ignored: {:?}", opts.ignored);
    assert_eq!(turn.images.len(), 1);
}
