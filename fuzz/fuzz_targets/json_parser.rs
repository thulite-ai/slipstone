#![no_main]

use libfuzzer_sys::fuzz_target;
use slipstone_text::go_json;
use slipstone_text::parsers::Inkling2Parser;

fuzz_target!(|data: &[u8]| {
    let Ok(s) = std::str::from_utf8(data) else {
        return;
    };
    let _ = go_json::parse_bounded(s, 4_096);
    let _ = go_json::decode_first(s);
    let _ = go_json::valid(s);
    let _ = go_json::compact(s, true);
    let _ = go_json::unmarshal_any(s, true);
    let _ = go_json::parse_float64(s);
    let _ = go_json::number_float64_lossy(s);

    let mut p = Inkling2Parser::default();
    let _ = p.add(s, true);
});
