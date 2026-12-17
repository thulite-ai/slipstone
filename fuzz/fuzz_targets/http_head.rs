#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use slipstone_engine::inkling2::serve::{
    self, CachePolicy, ServeConfig, chat, dechunk, parse_embed_request, parse_turn_for,
    read_request,
};

fuzz_target!(|data: &[u8]| {
    let mut cfg = ServeConfig::default();
    cfg.alias = "bonsai-2.5-27b".to_owned();
    cfg.embed_alias = Some("embeddinggemma-2".to_owned());
    cfg.embed_dim = Some(768);
    cfg.max_sessions = 4;
    cfg.vision = true;

    let mut cur = Cursor::new(data);
    let _ = read_request(&mut cur);
    let _ = dechunk(data);
    let _ = parse_turn_for(data, &cfg);
    let _ = chat::parse_chat(data, &cfg);
    let _ = parse_embed_request(data, &cfg);
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = CachePolicy::parse_header(s);
        let _ = serve::parse_max_queue(s);
        let _ = serve::parse_max_sessions(s);
        let _ = serve::parse_soft_reset_watermark(s);
        let _ = serve::parse_soft_reset_keep_tail(s);
    }
});
