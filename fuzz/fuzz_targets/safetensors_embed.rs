#![no_main]

use libfuzzer_sys::fuzz_target;
use slipstone_engine::embed::gemma2::parse_config;
use slipstone_engine::inkling2::weights::SafetensorsHeader;
use slipstone_engine::scan::{ScanBufferKind, scan_bytes};

fuzz_target!(|data: &[u8]| {
    let _ = SafetensorsHeader::parse(data, 64 * 1024);
    let _ = scan_bytes(ScanBufferKind::Safetensors, data);
    let _ = parse_config(data);
});
