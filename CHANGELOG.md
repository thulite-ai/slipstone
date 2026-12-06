# Changelog

All notable changes to **slipstone** are documented in this file.

## [0.2.1] - 2026-12-09

First public release of **slipstone**: a standalone, zero-dependency, pure-Rust GPU inference engine for NVIDIA CUDA (Linux x86_64, `sm_80+`) and Apple Silicon Metal 4 (macOS arm64).

### Added
- **Models & GPU backends (kernels authored directly as PTX and Metal 4 MSL text, no `nvcc` or Xcode):**
  - **Ternary-Bonsai-2.5-27B** (NVIDIA CUDA): direct `PTQ1_0` GGUF loader, `q4_0` KV cache up to 262,144 tokens, whole-model CUDA graph replay, and lossless greedy and Leviathan/Chen sampled MTP drafting (`blk.64`).
  - **Inkling 2 Mini** (Apple Silicon Metal 4 and NVIDIA CUDA): repacker (`slipstone repack`, defaulting to `q3` experts and `q8` attention so both backends work out of the box, with `--attn-quant bf16` optional for CUDA), up to 1,048,576-token context window, lossless DFlash2 (Metal) and dspark (CUDA) drafters, and inline PNG/JPEG multimodal vision (`--mmproj`).
  - **Recurloop synthetic reference architecture** (CPU FP32, CUDA PTX, Metal 4 MSL): two-stream recurrent transformer supporting `bf16`, `q8_0`, `LoopCD-Hidden` (`--loopcd-omega`), and `Prompt-Split` (`--schedule prompt-split --prompt-len N`) schedules with Byte-Level BPE pretokenization.
- **OpenAI-compatible HTTP serving (`slipstone serve`):**
  - `/v1/chat/completions`, `/v1/responses` (`stream: true`, `store: false`), `/v1/models`, and `/health`.
  - Full per-request sampling (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`, `seed`) validated in `f64`, with sparse `f64` scores preserved through grammar-constrained `json_schema` decoding.
  - Multi-pattern UTF-8 streaming `stop` sequences (chunk-boundary safe, never leaks stop bytes or cuts reasoning/tool calls).
  - Bounded FIFO request queue (`--max-queue`, `--queue-timeout-s`, `429`/`503`), non-consuming `MSG_PEEK` client disconnect cancellation, independent-turn system-prompt KV prefix cache reuse, and graceful `SIGINT`/`SIGTERM` shutdown.
- **Cross-engine numerical divergence tracer (`slipstone trace`):**
  - Streaming, fail-closed `.sliptrace` (`SLIPTRC1`) format (`64 MiB` per-tensor bound) with `record`, `inspect`, and offline CPU `compare` (`0` pass, `1` divergence/mismatch, `2` usage/I/O error).
- **Reproducible public benchmark harness (`benchmarks/`):**
  - Stdlib-only `run_public_bench.py` measuring equal client wall-clock throughput, multi-depth needle recall (`4K` / `16K` / `64K`), system-prompt KV prefix cache speedup, schema-validated JSON output, `stop` enforcement, continuous `0.5 s` GPU peak VRAM polling, and per-prompt `output_sha256` parity, with sanitized `0.2.1` reports checked into `benchmarks/results/`.
- **Security & release hygiene:**
  - Single `#[allow(unsafe_code)]` boundary in `crates/engine/src/ffi/` enforced across every workspace `.rs` file by `crates/engine/tests/lints.rs`.
  - Hardened `libcuda.so.1` loader (`loader.rs`), zero-dependency lockfile gate (`scripts/check-zero-deps.sh`), path-remapping release build script (`scripts/build-release.sh`), and leak scanner (`scripts/leak-scan.sh`).
