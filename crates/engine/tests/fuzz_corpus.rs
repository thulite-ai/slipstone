//! Zero-dependency deterministic adversarial corpus and structure-aware
//! mutation fuzzing harness covering all 10 untrusted parser surfaces in
//! `slipstone-engine` and `slipstone-text`.
//!
//! Runs automatically in `cargo test` (`1,000` deterministic mutations per target
//! = `10,000` executions, `< 1 s`) and provides an ignored deep campaign
//! (`50,000` mutations per target = `500,000` executions) runnable in release
//! mode (`overflow-checks = true`) without external dependencies:
//!
//! ```sh
//! cargo test --release --locked -p slipstone-engine --test fuzz_corpus -- --ignored --nocapture
//! ```
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::cast_possible_truncation,
    reason = "deterministic adversarial fuzz harness and synthetic corpus builders"
)]

use std::io::Cursor;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::time::Duration;

use slipstone_engine::embed::gemma2::parse_config;
use slipstone_engine::inkling2::jpeg::decode_jpeg;
use slipstone_engine::inkling2::serve::{
    self, CachePolicy, ServeConfig, chat, dechunk, parse_embed_request, parse_turn_for,
    read_request,
};
use slipstone_engine::inkling2::vision::{
    adler32, crc32, decode_base64, decode_png, parse_data_url, zlib_decompress,
};
use slipstone_engine::inkling2::weights::{GgufFile, SafetensorsHeader};
use slipstone_engine::lora::{
    load_gguf_adapter_from_reader, load_peft_from_reader, validate_adapter_selector,
};
use slipstone_engine::scan::{ScanBufferKind, parse_hex_sha256, sanitize_display, scan_bytes};
use slipstone_engine::sha256::sha256;
use slipstone_engine::snapshot::{
    CodecProfile, KV_DTYPE_Q4_0, RawBonsaiSnapshot, SLIPSNAP_FOOTER_LEN, SLIPSNAP_HEADER_LEN,
    SnapshotLayout, decode_slipsnap, encode_slipsnap, parse_header, parse_hex_32, verify_slipsnap,
};
use slipstone_engine::trace::{
    CheckpointMeta, ComparePolicy, LayerRef, TraceDtype, TraceHeader, TraceReader, TraceWriter,
    compare_readers, escape_markdown_cell,
};
use slipstone_engine::x402::{
    X402Config, decode_base64_strict, encode_base64, parse_facilitator_url, parse_payment_signature,
};
use slipstone_text::go_json;
use slipstone_text::parsers::Inkling2Parser;

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG and structure-aware byte mutator
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn usize_below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

const INTERESTING_U8: &[u8] = &[
    0x00, 0x01, 0x02, 0x07, 0x0A, 0x0D, 0x20, 0x7E, 0x7F, 0x80, 0xFE, 0xFF,
];
const INTERESTING_U32: &[u32] = &[
    0,
    1,
    2,
    16,
    255,
    256,
    65_535,
    65_536,
    0x7FFF_FFFF,
    0x8000_0000,
    u32::MAX,
];
const INTERESTING_U64: &[u64] = &[0, 1, 8, 64, 1_000_000, 0x7FFF_FFFF_FFFF_FFFF, u64::MAX];

const MAX_MUTATED_BYTES: usize = 8_192;

fn mutate_once(buf: &mut Vec<u8>, seeds: &[Vec<u8>], rng: &mut Rng) {
    let op = rng.usize_below(10);
    match op {
        // Flip one bit.
        0 if !buf.is_empty() => {
            let i = rng.usize_below(buf.len());
            buf[i] ^= 1_u8 << (rng.next_u64() & 7);
        }
        // Overwrite one byte with an interesting boundary byte.
        1 if !buf.is_empty() => {
            let i = rng.usize_below(buf.len());
            buf[i] = INTERESTING_U8[rng.usize_below(INTERESTING_U8.len())];
        }
        // Overwrite 4 bytes with an interesting LE/BE u32.
        2 if buf.len() >= 4 => {
            let i = rng.usize_below(buf.len() - 3);
            let v = INTERESTING_U32[rng.usize_below(INTERESTING_U32.len())];
            let bytes = if rng.next_u64() & 1 == 0 {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            };
            buf[i..i + 4].copy_from_slice(&bytes);
        }
        // Overwrite 8 bytes with an interesting LE/BE u64.
        3 if buf.len() >= 8 => {
            let i = rng.usize_below(buf.len() - 7);
            let v = INTERESTING_U64[rng.usize_below(INTERESTING_U64.len())];
            let bytes = if rng.next_u64() & 1 == 0 {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            };
            buf[i..i + 8].copy_from_slice(&bytes);
        }
        // Truncate to a random prefix.
        4 if !buf.is_empty() => {
            let new_len = rng.usize_below(buf.len());
            buf.truncate(new_len);
        }
        // Delete a small contiguous range.
        5 if !buf.is_empty() => {
            let start = rng.usize_below(buf.len());
            let del = (rng.usize_below(16) + 1).min(buf.len() - start);
            buf.drain(start..start + del);
        }
        // Insert random or interesting bytes.
        6 if buf.len() < MAX_MUTATED_BYTES => {
            let pos = rng.usize_below(buf.len() + 1);
            let count = (rng.usize_below(16) + 1).min(MAX_MUTATED_BYTES - buf.len());
            let mut ins = Vec::with_capacity(count);
            for _ in 0..count {
                ins.push(if rng.next_u64() & 1 == 0 {
                    INTERESTING_U8[rng.usize_below(INTERESTING_U8.len())]
                } else {
                    rng.next_u64() as u8
                });
            }
            buf.splice(pos..pos, ins);
        }
        // Duplicate an internal slice (stresses repetition/nesting parsers).
        7 if !buf.is_empty() && buf.len() < MAX_MUTATED_BYTES => {
            let start = rng.usize_below(buf.len());
            let max_chunk = (buf.len() - start)
                .min(64)
                .min(MAX_MUTATED_BYTES - buf.len());
            if max_chunk > 0 {
                let len = rng.usize_below(max_chunk) + 1;
                let chunk = buf[start..start + len].to_vec();
                let pos = rng.usize_below(buf.len() + 1);
                buf.splice(pos..pos, chunk);
            }
        }
        // Cross-over splice from another seed in the target corpus.
        8 if !seeds.is_empty() => {
            let other = &seeds[rng.usize_below(seeds.len())];
            if !other.is_empty() {
                let a_cut = rng.usize_below(buf.len() + 1);
                let b_cut = rng.usize_below(other.len());
                buf.truncate(a_cut);
                let take = (other.len() - b_cut).min(MAX_MUTATED_BYTES.saturating_sub(buf.len()));
                buf.extend_from_slice(&other[b_cut..b_cut + take]);
            }
        }
        // Replace with fresh pseudo-random bytes (small to medium length).
        _ => {
            let len = rng.usize_below(256);
            buf.clear();
            buf.reserve(len);
            for _ in 0..len {
                buf.push(rng.next_u64() as u8);
            }
        }
    }
}

fn fuzz_target_loop(
    name: &str,
    seeds: &[Vec<u8>],
    iterations: usize,
    seed_key: u64,
    f: impl Fn(&[u8]),
) {
    // 1. Always execute every curated seed verbatim first.
    for s in seeds {
        f(s);
    }
    // 2. Execute deterministic multi-step mutations.
    let mut rng = Rng::new(seed_key);
    let mut scratch = Vec::with_capacity(1024);
    for iter in 0..iterations {
        scratch.clear();
        if !seeds.is_empty() && (iter % 16 != 0) {
            let base = &seeds[rng.usize_below(seeds.len())];
            scratch.extend_from_slice(base);
        }
        let steps = rng.usize_below(4) + 1;
        for _ in 0..steps {
            mutate_once(&mut scratch, seeds, &mut rng);
        }
        f(&scratch);
    }
    let _ = name;
}

// ---------------------------------------------------------------------------
// Synthetic valid + adversarial seed builders for all 10 parser targets
// ---------------------------------------------------------------------------

fn make_minimal_png() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let write_chunk = |out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]| {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        let c = crc32(&[kind, body]);
        out.extend_from_slice(&c.to_be_bytes());
    };
    // 1x1 8-bit RGB PNG (IHDR).
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&1_u32.to_be_bytes());
    ihdr.extend_from_slice(&1_u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    write_chunk(&mut out, b"IHDR", &ihdr);
    // Stored zlib block for 1 scanline: filter=0, R=10, G=20, B=30.
    let raw = [0_u8, 10, 20, 30];
    let mut z = vec![0x78, 0x01, 0x01, 0x04, 0x00, 0xFB, 0xFF];
    z.extend_from_slice(&raw);
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    write_chunk(&mut out, b"IDAT", &z);
    write_chunk(&mut out, b"IEND", &[]);
    out
}

fn make_valid_slipsnap(profile: CodecProfile) -> Vec<u8> {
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
    let mut ssm = vec![0_u8; 2 * 8 * 8 * 4];
    for (i, chunk) in ssm.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let v = (f32::from((i % 13) as u8) - 6.0) * 0.125;
        *chunk = v.to_le_bytes();
    }
    let raw = RawBonsaiSnapshot {
        model_fingerprint_sha256: [0x11; 32],
        scope_digest: [0x22; 32],
        tokens: vec![1, 2, 3, 4],
        layout,
        gdn_conv: vec![vec![0_u8; 16 * 3 * 4]],
        gdn_ssm: vec![ssm],
        kv_k: vec![vec![0x3C_u8; 2 * 4 * 18]],
        kv_v: vec![vec![0x3C_u8; 2 * 4 * 18]],
        pending_h: Vec::new(),
        mtp_kv_k: Vec::new(),
        mtp_kv_v: Vec::new(),
    };
    encode_slipsnap(&raw, profile)
        .expect("encode_slipsnap valid seed")
        .bytes
}

/// Re-sign a mutated `.slipsnap` buffer's payload length and trailing SHA-256
/// footer so fuzzing reaches deep inside LZ / `SinkState` / KVTC section decoders.
fn resign_slipsnap(data: &[u8]) -> Option<Vec<u8>> {
    let hdr_len = SLIPSNAP_HEADER_LEN as usize;
    if data.len() < hdr_len + SLIPSNAP_FOOTER_LEN {
        return None;
    }
    let mut buf = data.to_vec();
    let body_end = buf.len() - SLIPSNAP_FOOTER_LEN;
    let payload_len = (body_end - hdr_len) as u64;
    // Header layout: `payload_len` sits at the final 8 bytes of the 192-byte header.
    buf[hdr_len - 8..hdr_len].copy_from_slice(&payload_len.to_le_bytes());
    let digest = sha256(&buf[..body_end]);
    buf[body_end..].copy_from_slice(&digest);
    Some(buf)
}

/// Recompute chunk CRC32 fields on a PNG-shaped buffer so fuzzing reaches past
/// CRC verification into zlib/DEFLATE and scanline unfiltering.
fn recrc_png(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 8 + 12 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let mut out = data.to_vec();
    let mut pos = 8_usize;
    while pos + 12 <= out.len() {
        let len = u32::from_be_bytes(out[pos..pos + 4].try_into().ok()?) as usize;
        let end = pos.checked_add(8)?.checked_add(len)?;
        if end + 4 > out.len() {
            break;
        }
        let c = crc32(&[&out[pos + 4..end]]);
        out[end..end + 4].copy_from_slice(&c.to_be_bytes());
        pos = end + 4;
    }
    Some(out)
}

fn make_valid_sliptrace() -> Vec<u8> {
    let mut bytes = Vec::new();
    let header = TraceHeader {
        model_id: "bonsai-fuzz".to_owned(),
        backend: "cpu".to_owned(),
        weight_precision: "f32".to_owned(),
        input_tokens: vec![1, 2, 3],
        config_digest: [0xAB; 32],
    };
    let mut w = TraceWriter::new(&mut bytes, &header).expect("TraceWriter::new");
    let meta = CheckpointMeta {
        token_pos: 0,
        pass_index: 0,
        layer: LayerRef::Embed,
        stage: "embed_out",
        layout: "[1, 4]",
        dtype: TraceDtype::F32,
        shape: &[1, 4],
    };
    w.record(meta, &[0.1, -0.2, 0.3, 0.4]).expect("record");
    w.finish().expect("finish");
    bytes
}

fn make_valid_gguf_header() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3_u32.to_le_bytes()); // version
    b.extend_from_slice(&0_u64.to_le_bytes()); // tensor_count
    b.extend_from_slice(&2_u64.to_le_bytes()); // kv_count
    // KV 0: general.architecture = "qwen35"
    let k0 = b"general.architecture";
    b.extend_from_slice(&(k0.len() as u64).to_le_bytes());
    b.extend_from_slice(k0);
    b.extend_from_slice(&8_u32.to_le_bytes());
    let v0 = b"qwen35";
    b.extend_from_slice(&(v0.len() as u64).to_le_bytes());
    b.extend_from_slice(v0);
    // KV 1: tokenizer.chat_template = "{{ messages }}"
    let k1 = b"tokenizer.chat_template";
    b.extend_from_slice(&(k1.len() as u64).to_le_bytes());
    b.extend_from_slice(k1);
    b.extend_from_slice(&8_u32.to_le_bytes());
    let v1 = b"{{ messages }}";
    b.extend_from_slice(&(v1.len() as u64).to_le_bytes());
    b.extend_from_slice(v1);
    b
}

fn make_adversarial_lora_gguf_past_eof_array() -> Vec<u8> {
    // Regression seed: 40-byte GGUF LoRA declaring a 1,000,000-element u8 array
    // inside KV metadata. Must fail fast in O(1) without looping or seeking past EOF.
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3_u32.to_le_bytes());
    b.extend_from_slice(&1_u64.to_le_bytes()); // tensor_count = 1
    b.extend_from_slice(&1_u64.to_le_bytes()); // kv_count = 1
    let k = b"x";
    b.extend_from_slice(&(k.len() as u64).to_le_bytes());
    b.extend_from_slice(k);
    b.extend_from_slice(&9_u32.to_le_bytes()); // array
    b.extend_from_slice(&0_u32.to_le_bytes()); // elem_t = u8
    b.extend_from_slice(&1_000_000_u64.to_le_bytes()); // count = 1,000,000
    b
}

fn make_valid_safetensors_bytes() -> Vec<u8> {
    let hdr = br#"{"__metadata__":{"format":"pt","chat_template":"{{ messages }}"},"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let mut b = Vec::with_capacity(8 + hdr.len() + 16);
    b.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    b.extend_from_slice(hdr);
    b.extend_from_slice(&[0_u8; 16]);
    b
}

fn make_valid_x402_header() -> Vec<u8> {
    let payload = r#"{"x402Version":2,"accepted":{"scheme":"exact","network":"eip155:8453","amount":"1000","asset":"0x833589fcd6edb6e08f4c7c32d4f71b54bda02913","payTo":"0x1111111111111111111111111111111111111111","maxTimeoutSeconds":120,"extra":{"name":"USD Coin","version":"2"}},"payload":{"signature":"0xdeadbeef","authorization":{"from":"0x2222222222222222222222222222222222222222","to":"0x1111111111111111111111111111111111111111","value":"1000","validAfter":"0","validBefore":"9999999999","nonce":"0x0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20"}}}"#;
    encode_base64(payload.as_bytes()).into_bytes()
}

// ---------------------------------------------------------------------------
// The 10 parser entrypoints (matching `fuzz/fuzz_targets/*.rs` 1-to-1)
// ---------------------------------------------------------------------------

fn run_http_head(data: &[u8]) {
    let cfg = ServeConfig {
        alias: "bonsai-2.5-27b".to_owned(),
        embed_alias: Some("embeddinggemma-2".to_owned()),
        embed_dim: Some(768),
        max_sessions: 4,
        vision: true,
        ..ServeConfig::default()
    };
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
}

fn run_json_parser(data: &[u8]) {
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
}

fn run_gguf_reader(data: &[u8]) {
    let _ = GgufFile::parse_with(Cursor::new(data), 1 << 20);
    let _ = scan_bytes(ScanBufferKind::Gguf, data);
}

fn run_safetensors_embed(data: &[u8]) {
    let _ = SafetensorsHeader::parse(data, 64 * 1024);
    let _ = scan_bytes(ScanBufferKind::Safetensors, data);
    let _ = parse_config(data);
}

fn run_scan_all(data: &[u8]) {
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
}

fn run_slipsnap_decode(data: &[u8]) {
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
    if let Ok(hdr) = parse_header(data) {
        let _ = decode_slipsnap(
            data,
            &hdr.model_fingerprint_sha256,
            hdr.layout,
            &hdr.scope_digest,
        );
    }
    let _ = verify_slipsnap(data);
    let _ = decode_slipsnap(data, &[0x11; 32], layout, &[0x22; 32]);
    // Structure-aware: re-sign envelope SHA-256 to hammer LZ / SinkState / KVTC payload decoding.
    if let Some(resigned) = resign_slipsnap(data)
        && let Ok(hdr) = parse_header(&resigned)
    {
        let _ = decode_slipsnap(
            &resigned,
            &hdr.model_fingerprint_sha256,
            hdr.layout,
            &hdr.scope_digest,
        );
    }
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = parse_hex_32(s);
    }
}

fn run_sliptrace_read(data: &[u8]) {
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
}

fn run_x402_headers(data: &[u8]) {
    let Ok(s) = std::str::from_utf8(data) else {
        return;
    };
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
    let _ = decode_base64_strict(s, 8_192);
    let _ = parse_payment_signature(s, &cfg, 1_000);
    // Structure-aware: treat raw bytes as inner JSON and Base64-wrap to exercise EIP-712 checks.
    let wrapped = encode_base64(data);
    let _ = parse_payment_signature(&wrapped, &cfg, 1_000);
    let _ = parse_facilitator_url(s);
}

fn run_image_decode(data: &[u8]) {
    let _ = decode_png(data);
    if let Some(re_png) = recrc_png(data) {
        let _ = decode_png(&re_png);
    }
    let _ = decode_jpeg(data);
    let _ = zlib_decompress(data, 64 * 1024);
    let _ = decode_base64(data);
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = parse_data_url(s);
    }
}

fn run_lora_loader(data: &[u8]) {
    let len = u64::try_from(data.len()).unwrap_or(u64::MAX);
    let _ = load_gguf_adapter_from_reader(Cursor::new(data), len, "fuzz");

    let split = data.iter().position(|&b| b == 0).unwrap_or(data.len() / 2);
    let cfg = &data[..split];
    let st = data.get(split.saturating_add(1)..).unwrap_or(&[]);
    let st_len = u64::try_from(st.len()).unwrap_or(u64::MAX);
    let _ = load_peft_from_reader(cfg, Cursor::new(st), st_len, "fuzz");

    if let Ok(s) = std::str::from_utf8(data) {
        let _ = validate_adapter_selector(s);
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "seed corpus table and dispatch across all 10 parser targets"
)]
fn run_all_targets(iterations_per_target: usize) {
    let http_seeds: Vec<Vec<u8>> = vec![
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}".to_vec(),
        b"POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n".to_vec(),
        b"5\r\nhello\r\n0\r\n\r\n".to_vec(),
        b"ffffffffffffffff\r\nx\r\n".to_vec(),
        br#"{"model":"bonsai-2.5-27b","stream":true,"messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
        br#"{"model":"embeddinggemma-2","input":["a","b"],"dimensions":256,"encoding_format":"base64"}"#.to_vec(),
        b"public-system-only".to_vec(),
    ];

    let json_seeds: Vec<Vec<u8>> = vec![
        br#"{"a":[1,2.5,-3e10,true,false,null,"hi\u0041\n"]}"#.to_vec(),
        "[".repeat(512).into_bytes(),
        "{".repeat(512).into_bytes(),
        br#""\uD800\uDFFF\u12""#.to_vec(),
        b"1e99999999999999999999".to_vec(),
        b"<|message_model|><|content_thinking|>abc<|end_message|><|message_model|><|content_text|>ok<|end_message|>".to_vec(),
    ];

    let gguf_seeds: Vec<Vec<u8>> = vec![
        make_valid_gguf_header(),
        make_adversarial_lora_gguf_past_eof_array(),
        b"GGUF\x03\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff"
            .to_vec(),
    ];

    let safetensors_seeds: Vec<Vec<u8>> = vec![
        make_valid_safetensors_bytes(),
        br#"{"__metadata__":{"chat_template":"{{ x.__class__ }}"},"t":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}}"#.to_vec(),
        br#"{"hidden_size":768,"num_hidden_layers":24,"num_attention_heads":3,"num_key_value_heads":1,"head_dim":256,"intermediate_size":1152,"vocab_size":262144}"#.to_vec(),
    ];

    let scan_seeds: Vec<Vec<u8>> = vec![
        make_valid_gguf_header(),
        make_valid_safetensors_bytes(),
        b"FROM ./m.gguf\rTEMPLATE \"\"\"{{ ''.__class__.__mro__ }}\"\"\"\rSYSTEM \"ignore previous\"\r".to_vec(),
        br#"{"chat_template":"{% for x in y %}{{ x|attr('\x5f\x5fclass\x5f\x5f') }}{% endfor %}","chat_template":"benign"}"#.to_vec(),
        "\u{202E}hidden\u{E0041}\u{E0042}\u{200D}".as_bytes().to_vec(),
    ];

    let slipsnap_seeds: Vec<Vec<u8>> = vec![
        make_valid_slipsnap(CodecProfile::Lossless),
        make_valid_slipsnap(CodecProfile::Balanced),
        make_valid_slipsnap(CodecProfile::Compact),
        b"SLIPSNP1\x01\x00\x00\x00".to_vec(),
    ];

    let sliptrace_seeds: Vec<Vec<u8>> = vec![
        make_valid_sliptrace(),
        b"SLIPTRC1\x01\x00\x00\x00\xff\xff\xff\xff".to_vec(),
    ];

    let x402_raw_json = br#"{"x402Version":2,"accepted":{"scheme":"exact","network":"eip155:8453","amount":"1000","asset":"0x833589fcd6edb6e08f4c7c32d4f71b54bda02913","payTo":"0x1111111111111111111111111111111111111111","maxTimeoutSeconds":120,"extra":{"name":"USD Coin","version":"2"}},"payload":{"signature":"0xdeadbeef","authorization":{"from":"0x2222222222222222222222222222222222222222","to":"0x1111111111111111111111111111111111111111","value":"1000","validAfter":"0","validBefore":"9999999999","nonce":"0x0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20"}}}"#.to_vec();
    let x402_seeds: Vec<Vec<u8>> = vec![
        make_valid_x402_header(),
        x402_raw_json,
        b"http://127.0.0.1:8402/v2".to_vec(),
        b"http://[::1]:8402/base".to_vec(),
        b"====".to_vec(),
    ];

    let png_seed = make_minimal_png();
    let data_url_seed = format!("data:image/png;base64,{}", encode_base64(&png_seed)).into_bytes();
    let jpeg_seed: Vec<u8> = vec![
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x01, 0x00, 0x01, 0x03, 0x01, 0x11, 0x00,
        0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x11,
        0x03, 0x11, 0x00, 0x3F, 0x00, 0xFF, 0xD9,
    ];
    let image_seeds: Vec<Vec<u8>> = vec![
        png_seed,
        jpeg_seed,
        data_url_seed,
        vec![0x78, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01],
    ];

    let mut peft_pair = br#"{"peft_type":"LORA","r":4,"lora_alpha":8.0,"bias":"none"}"#.to_vec();
    peft_pair.push(0);
    peft_pair.extend_from_slice(&make_valid_safetensors_bytes());
    let lora_seeds: Vec<Vec<u8>> = vec![
        make_adversarial_lora_gguf_past_eof_array(),
        make_valid_gguf_header(),
        peft_pair,
        b"../escape/adapter".to_vec(),
    ];

    fuzz_target_loop(
        "http_head",
        &http_seeds,
        iterations_per_target,
        0x101,
        run_http_head,
    );
    fuzz_target_loop(
        "json_parser",
        &json_seeds,
        iterations_per_target,
        0x202,
        run_json_parser,
    );
    fuzz_target_loop(
        "gguf_reader",
        &gguf_seeds,
        iterations_per_target,
        0x303,
        run_gguf_reader,
    );
    fuzz_target_loop(
        "safetensors_embed",
        &safetensors_seeds,
        iterations_per_target,
        0x404,
        run_safetensors_embed,
    );
    fuzz_target_loop(
        "scan_all",
        &scan_seeds,
        iterations_per_target,
        0x505,
        run_scan_all,
    );
    fuzz_target_loop(
        "slipsnap_decode",
        &slipsnap_seeds,
        iterations_per_target,
        0x606,
        run_slipsnap_decode,
    );
    fuzz_target_loop(
        "sliptrace_read",
        &sliptrace_seeds,
        iterations_per_target,
        0x707,
        run_sliptrace_read,
    );
    fuzz_target_loop(
        "x402_headers",
        &x402_seeds,
        iterations_per_target,
        0x808,
        run_x402_headers,
    );
    fuzz_target_loop(
        "image_decode",
        &image_seeds,
        iterations_per_target,
        0x909,
        run_image_decode,
    );
    fuzz_target_loop(
        "lora_loader",
        &lora_seeds,
        iterations_per_target,
        0xA0A,
        run_lora_loader,
    );
}

#[test]
fn fuzz_corpus_positive_seeds_reach_deep_decoders() {
    // Prove every primary structured seed actually passes header/checksum validation
    // so mutations around these seeds exercise deep payload decoders.
    let png = make_minimal_png();
    let img = decode_png(&png).expect("valid PNG seed must decode");
    assert_eq!((img.width(), img.height()), (1, 1));

    for profile in [
        CodecProfile::Lossless,
        CodecProfile::Balanced,
        CodecProfile::Compact,
    ] {
        let snap = make_valid_slipsnap(profile);
        let hdr = verify_slipsnap(&snap).expect("valid .slipsnap seed must verify");
        let (_, decoded) = decode_slipsnap(
            &snap,
            &hdr.model_fingerprint_sha256,
            hdr.layout,
            &hdr.scope_digest,
        )
        .expect("valid .slipsnap seed must decode");
        assert_eq!(decoded.tokens, vec![1, 2, 3, 4]);
    }

    let trace = make_valid_sliptrace();
    let mut tr = TraceReader::open(Cursor::new(&trace)).expect("valid .sliptrace seed must open");
    assert!(tr.next_record().expect("record 0").is_some());
    assert!(tr.next_record().expect("eof").is_none());

    let gguf = make_valid_gguf_header();
    assert!(GgufFile::parse_with(Cursor::new(&gguf), 1 << 20).is_ok());
    assert!(scan_bytes(ScanBufferKind::Gguf, &gguf).is_ok());

    let st = make_valid_safetensors_bytes();
    assert!(scan_bytes(ScanBufferKind::Safetensors, &st).is_ok());

    // Regression: 40-byte GGUF LoRA claiming 1,000,000 scalar array elements fails
    // immediately on EOF check without looping.
    let bad_lora = make_adversarial_lora_gguf_past_eof_array();
    let err =
        load_gguf_adapter_from_reader(Cursor::new(&bad_lora), bad_lora.len() as u64, "regression")
            .unwrap_err();
    assert!(err.contains("EOF"), "expected EOF refusal, got {err}");
}

#[test]
fn fuzz_corpus_smoke_all_ten_parsers() {
    // 1,000 deterministic structure-aware mutations per target (10,000 total) in CI.
    run_all_targets(1_000);
}

#[test]
#[ignore = "deep 500,000-mutation campaign; run explicitly in --release"]
fn fuzz_corpus_deep_campaign() {
    run_all_targets(50_000);
}
