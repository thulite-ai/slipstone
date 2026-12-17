# Slipstone Parser Fuzzing Suite

This directory holds Slipstone's standalone `cargo-fuzz` / `libfuzzer-sys`
harness covering every untrusted binary, HTTP, JSON, image, snapshot, trace,
payment, supply-chain metadata, and LoRA adapter parser in `slipstone-engine`
and `slipstone-text`.

## Zero-Dependency Isolation

`fuzz/` is explicitly excluded from the root Cargo workspace
(`exclude = ["fuzz"]` in [`../Cargo.toml`](../Cargo.toml)) and declares its
own `[workspace]` table. Running `cargo build`, `cargo test`, or
`sh scripts/check-zero-deps.sh` at the repository root never resolves
`libfuzzer-sys` and keeps the root `Cargo.lock` strictly at **0 external
crates**.

## Targets (10 Untrusted Parsers)

| Target | Parser surface exercised |
| --- | --- |
| `http_head` | HTTP/1.1 head framing (`read_request`), strict chunked decoding (`dechunk`), `/v1/responses`, `/v1/chat/completions`, `/v1/embeddings` JSON request parsers, `CachePolicy::parse_header` |
| `json_parser` | Bounded JSON parser (`parse_bounded`), `decode_first`, `valid`, `compact`, `unmarshal_any`, float parsing, and `Inkling2Parser` streaming output framing |
| `gguf_reader` | `GgufFile::parse_with` binary container parser and `scan_bytes(Gguf)` |
| `safetensors_embed` | `SafetensorsHeader::parse`, `scan_bytes(Safetensors)`, and `EmbeddingGemma-2` `parse_config` |
| `scan_all` | All 5 `slipstone scan` parsers (`Gguf`, `Safetensors`, `Modelfile`, `Template`, `JsonMetadata`), `sanitize_display`, and `parse_hex_sha256` |
| `slipsnap_decode` | `.slipsnap` (`SLIPSNP1`) header parser, integrity verifier, full payload decoder (including SinkState/KVTC bounds), and hex digest parser |
| `sliptrace_read` | `.sliptrace` (`SLIPTRC1`) streaming reader, bounded record decode, differential `compare_readers`, and Markdown cell escaping |
| `x402_headers` | Strict Base64 decoder, `PAYMENT-SIGNATURE` EIP-712/ERC-3009 payload validator, and loopback facilitator URL parser |
| `image_decode` | Pure-Rust PNG decoder, JPEG decoder, bounded zlib/DEFLATE inflater, `data:` URL parser, and Base64 decoder |
| `lora_loader` | Adapter selector validator, GGUF LoRA binary loader, and PEFT `adapter_config.json` + `adapter_model.safetensors` loader |

## Running Locally

### 1. Zero-Dependency Adversarial Corpus + Mutation Suite (Runs in CI)

No nightly toolchain or external crates required:

```sh
# Fast deterministic corpus + 10,000 mutations (< 1 s; runs in CI)
cargo test --locked -p slipstone-engine --test fuzz_corpus

# Deep 500,000-mutation campaign (release mode with overflow-checks = true)
cargo test --release --locked -p slipstone-engine --test fuzz_corpus -- --ignored --nocapture
```

### 2. Coverage-Guided `cargo-fuzz` / `libFuzzer`

Requires a nightly Rust toolchain and `cargo-fuzz`:

```sh
cargo +nightly fuzz run --fuzz-dir fuzz http_head -- -max_total_time=300
cargo +nightly fuzz run --fuzz-dir fuzz image_decode -- -max_total_time=300
```
