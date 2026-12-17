#![no_main]

use libfuzzer_sys::fuzz_target;
use slipstone_engine::inkling2::jpeg::decode_jpeg;
use slipstone_engine::inkling2::vision::{
    crc32, decode_base64, decode_png, parse_data_url, zlib_decompress,
};

fuzz_target!(|data: &[u8]| {
    let _ = decode_png(data);
    if data.len() >= 20 && &data[..8] == b"\x89PNG\r\n\x1a\n" {
        let mut out = data.to_vec();
        let mut pos = 8_usize;
        while pos + 12 <= out.len() {
            let len = u32::from_be_bytes([out[pos], out[pos + 1], out[pos + 2], out[pos + 3]]) as usize;
            let Some(end) = pos.checked_add(8).and_then(|v| v.checked_add(len)) else {
                break;
            };
            if end + 4 > out.len() {
                break;
            }
            let c = crc32(&[&out[pos + 4..end]]);
            out[end..end + 4].copy_from_slice(&c.to_be_bytes());
            pos = end + 4;
        }
        let _ = decode_png(&out);
    }
    let _ = decode_jpeg(data);
    let _ = zlib_decompress(data, 64 * 1024);
    let _ = decode_base64(data);
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = parse_data_url(s);
    }
});
