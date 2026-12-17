#![no_main]

use libfuzzer_sys::fuzz_target;
use slipstone_engine::sha256::sha256;
use slipstone_engine::snapshot::{
    KV_DTYPE_Q4_0, SLIPSNAP_FOOTER_LEN, SLIPSNAP_HEADER_LEN, SnapshotLayout, decode_slipsnap,
    parse_header, parse_hex_32, verify_slipsnap,
};

fuzz_target!(|data: &[u8]| {
    let layout = SnapshotLayout {
        hidden: 64,
        num_gdn_layers: 1,
        gdn_conv_dim: 16,
        gdn_conv_keep: 3,
        gdn_num_v_heads: 2,
        gdn_head_dim: 8,
        num_attn_layers: 1,
        num_kv_heads: 2,
        attn_head_dim: 32,
        kv_dtype: KV_DTYPE_Q4_0,
        has_mtp: false,
    };
    let fp = [0_u8; 32];
    let scope = [0_u8; 32];

    if let Ok(hdr) = parse_header(data) {
        let _ = decode_slipsnap(data, &hdr.model_fingerprint_sha256, hdr.layout, &hdr.scope_digest);
    }
    let _ = verify_slipsnap(data);
    let _ = decode_slipsnap(data, &fp, layout, &scope);

    // Re-sign payload length and SHA-256 footer so libFuzzer reaches LZ / SinkState / KVTC decoders.
    let hdr_len = SLIPSNAP_HEADER_LEN as usize;
    if data.len() >= hdr_len + SLIPSNAP_FOOTER_LEN {
        let mut buf = data.to_vec();
        let body_end = buf.len() - SLIPSNAP_FOOTER_LEN;
        let payload_len = (body_end - hdr_len) as u64;
        buf[hdr_len - 8..hdr_len].copy_from_slice(&payload_len.to_le_bytes());
        let digest = sha256(&buf[..body_end]);
        buf[body_end..].copy_from_slice(&digest);
        if let Ok(hdr) = parse_header(&buf) {
            let _ = decode_slipsnap(
                &buf,
                &hdr.model_fingerprint_sha256,
                hdr.layout,
                &hdr.scope_digest,
            );
        }
    }

    if let Ok(s) = std::str::from_utf8(data) {
        let _ = parse_hex_32(s);
    }
});
