#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use slipstone_engine::trace::{ComparePolicy, TraceReader, compare_readers, escape_markdown_cell};

fuzz_target!(|data: &[u8]| {
    if let Ok(mut reader) = TraceReader::open(Cursor::new(data)) {
        for _ in 0..64 {
            match reader.next_record() {
                Ok(Some(_)) => {}
                Ok(None) | Err(_) => break,
            }
        }
    }
    let mid = data.len() / 2;
    let (a, b) = data.split_at(mid);
    let _ = compare_readers(Cursor::new(a), Cursor::new(b), &ComparePolicy::default());
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = escape_markdown_cell(s);
    }
});
