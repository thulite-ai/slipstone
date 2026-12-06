//! The device layer on any host: the driver code table, refusal names, and
//! an absent runtime refused by name rather than by a panic.
#![allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "fixtures")]

use slipstone_engine::Refusal;
use slipstone_engine::codes::{CODES, name};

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
