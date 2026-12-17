#![no_main]

use libfuzzer_sys::fuzz_target;
use slipstone_engine::scan::{ScanBufferKind, parse_hex_sha256, sanitize_display, scan_bytes};

fuzz_target!(|data: &[u8]| {
    for kind in [
        ScanBufferKind::Gguf,
        ScanBufferKind::Safetensors,
        ScanBufferKind::Modelfile,
        ScanBufferKind::Template,
        ScanBufferKind::JsonMetadata,
    ] {
        let _ = scan_bytes(kind, data);
    }
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = sanitize_display(s, 128);
        let _ = parse_hex_sha256(s);
    }
});
