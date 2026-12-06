//! The hardened CUDA open refuses before `dlopen`: a relative or dotted
//! path, or a missing file, is refused with `Loader` and leaves no
//! `libcuda` mapped in this process. (Its own test binary, so no other test
//! has opened the driver first.)
#![forbid(unsafe_code)]
#![cfg(target_os = "linux")]
#![allow(clippy::unwrap_used, clippy::panic, reason = "fixtures")]

use std::path::Path;

use slipstone_engine::Refusal;
use slipstone_engine::ffi::cuda::Cuda;

fn libcuda_mapped() -> bool {
    std::fs::read_to_string("/proc/self/maps")
        .unwrap()
        .lines()
        .any(|l| l.contains("/libcuda.so"))
}

#[test]
fn refused_hardened_opens_map_nothing() {
    for path in [
        "libcuda.so.1",
        "/usr/lib/./libcuda.so.1",
        "/usr/lib/../lib/libcuda.so.1",
        "/nonexistent-slipstone-engine/libcuda.so.1",
    ] {
        match Cuda::load_hardened(Path::new(path)) {
            Err(Refusal::Loader { check, detail }) => {
                assert!(!check.is_empty() && !detail.is_empty(), "{path}");
            }
            other => panic!("{path}: not a loader refusal: {other:?}"),
        }
        assert!(!libcuda_mapped(), "{path} mapped libcuda");
    }
}
