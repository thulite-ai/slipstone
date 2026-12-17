#![no_main]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::time::Duration;

use libfuzzer_sys::fuzz_target;
use slipstone_engine::x402::{
    X402Config, decode_base64_strict, encode_base64, parse_facilitator_url, parse_payment_signature,
};

fuzz_target!(|data: &[u8]| {
    let cfg = X402Config::new(
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8402),
        String::new(),
        "exact".to_owned(),
        "eip155:8453".to_owned(),
        "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913".to_owned(),
        "0x1111111111111111111111111111111111111111".to_owned(),
        1_000,
        0,
        120,
        Duration::from_secs(5),
    );
    let wrapped = encode_base64(data);
    let _ = parse_payment_signature(&wrapped, &cfg, 1_000);
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = decode_base64_strict(s, 8_192);
        let _ = parse_payment_signature(s, &cfg, 1_000);
        let _ = parse_facilitator_url(s);
    }
});
