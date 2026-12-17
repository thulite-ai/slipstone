#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use slipstone_engine::inkling2::weights::GgufFile;
use slipstone_engine::scan::{ScanBufferKind, scan_bytes};

fuzz_target!(|data: &[u8]| {
    let _ = GgufFile::parse_with(Cursor::new(data), 1 << 20);
    let _ = scan_bytes(ScanBufferKind::Gguf, data);
});
