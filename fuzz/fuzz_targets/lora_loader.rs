#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use slipstone_engine::lora::{
    load_gguf_adapter_from_reader, load_peft_from_reader, validate_adapter_selector,
};

fuzz_target!(|data: &[u8]| {
    let len = u64::try_from(data.len()).unwrap_or(u64::MAX);
    let _ = load_gguf_adapter_from_reader(Cursor::new(data), len, "fuzz");

    // Split the buffer into (adapter_config.json, adapter_model.safetensors)
    // along the first NUL separator (or midpoint) to exercise both PEFT stages.
    let split = data
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(data.len() / 2);
    let cfg = &data[..split];
    let st = data.get(split.saturating_add(1)..).unwrap_or(&[]);
    let st_len = u64::try_from(st.len()).unwrap_or(u64::MAX);
    let _ = load_peft_from_reader(cfg, Cursor::new(st), st_len, "fuzz");

    if let Ok(s) = std::str::from_utf8(data) {
        let _ = validate_adapter_selector(s);
    }
});
