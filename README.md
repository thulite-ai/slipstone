<h1 align="center"><img src="docs/assets/readme-hero-slipstone-1600x500.png" alt="slipstone: standalone pure-Rust GPU inference for NVIDIA CUDA and Apple Metal 4" width="800"></h1>

**slipstone** is a standalone GPU inference engine written in pure Rust for **NVIDIA CUDA** (Linux x86_64, `sm_80+`, driver CUDA 11.8+) and **Apple Silicon Metal 4** (macOS arm64). One `cargo build --release` produces a single binary with zero crates.io dependencies, zero `build.rs` scripts, no Python runtime, no C/C++ wrapper, and no CUDA toolkit or Xcode project.

`slipstone serve` exposes a local OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/models`, `/v1/stats`, and `/health`) with per-request sampling, bounded `logprobs` (`top_logprobs: 0..=20` across NemoChonk-Nano-95B-A7B, Qwen4-35B-A3B, Bonsai, Loyal 6GB, Nanbeige4.3-3B, and Inkling 2 Mini on CUDA & Metal 4), token-ID control framing, UTF-8 streaming `stop` sequences, grammar-constrained JSON Schema decoding, function tool calling, standalone or co-hosted packed-varlen GPU `EmbeddingGemma-2` embeddings (CUDA Tensor Core & Metal 4 MPP BF16 GEMM, Matryoshka `dimensions`, `float`/`base64`), a bounded FIFO queue with client disconnect cancellation (between prefill chunks on Metal and Nanbeige and between decode steps), prefix-preserving inline `<think>` multi-turn & post-generation full-turn KV/GDN prefix caching with optional `.slipsnap` (`SinkState` + `KVTC`) compression, disk hibernation (`--snapshot-dir`), `X-Slipstone-Scope` isolation, SafeKV cache policies (`X-Slipstone-Cache-Policy`, `--public-system-cache`, `--prefix-timing-floor-ms`), per-request hot-swap LoRA adapters (`X-Slipstone-Adapter`, `--adapter-dir`), opt-in zero-weight pipelined early-loop self-speculation (`--early-loop-draft` on 2-loop Nanbeige), `--deterministic` (`SamePath`) serving on NemoChonk-Nano-95B-A7B, Qwen4-35B-A3B, Bonsai, Loyal 6GB, and Nanbeige4.3-3B, opt-in supply-chain metadata scanning (`slipstone scan`, `--scan-policy`), opt-in token-ID session resume (`--max-sessions`) with optional watermark soft context rollover (`--soft-reset-watermark`, `--soft-reset-keep-tail`), `X-Slipstone-Usage` metering headers, optional off-by-default `x402` v2 payment middleware (`--x402-*`), and graceful `SIGINT`/`SIGTERM` shutdown.

## 1. Install and verify (no GPU required)

### Download a prebuilt release binary

Download the Linux x86_64 (`glibc 2.35+`) or Apple Silicon macOS arm64 archive and `SHA256SUMS` from [GitHub Releases](https://github.com/thulite-ai/slipstone/releases/latest):

```sh
# Example (Linux x86_64; substitute aarch64-macos on Apple Silicon)
curl -fLO https://github.com/thulite-ai/slipstone/releases/download/v0.14.0/slipstone-v0.14.0-x86_64-linux.tar.gz
curl -fLO https://github.com/thulite-ai/slipstone/releases/download/v0.14.0/SHA256SUMS
sha256sum --ignore-missing -c SHA256SUMS
tar -xzf slipstone-v0.14.0-x86_64-linux.tar.gz
cd slipstone-v0.14.0-x86_64-linux
./slipstone --version
```

On macOS, verify with `shasum -a 256 --ignore-missing -c SHA256SUMS`, `cd slipstone-v0.14.0-aarch64-macos`, and clear Gatekeeper quarantine on the extracted binary (`xattr -dr com.apple.quarantine ./slipstone`).

### Or build from source

Prerequisites: `rustup` and a C linker (`cc`). `rust-toolchain.toml` pins the Rust version used by CI (MSRV in `Cargo.toml` is `1.96`).

```sh
git clone https://github.com/thulite-ai/slipstone
cd slipstone
cargo build --release
sh scripts/smoke.sh ./target/release/slipstone
```

`scripts/smoke.sh` runs the CPU-only numerical tracer on the built-in synthetic Recurloop fixture and exits `0` on any Linux or macOS machine. For distributable binaries with local source/home paths remapped out and scanned (requires `strings`), run `sh scripts/build-release.sh`.

### Check your GPU

```sh
./target/release/slipstone doctor
```

Exits `0` when a supported NVIDIA (`sm_80+`) or Apple Metal 4 GPU is usable, or `1` with a row-by-row report if not (see [docs/troubleshooting.md](docs/troubleshooting.md) for `LD_LIBRARY_PATH`, NixOS/custom driver paths, and common fixes).

---

## 2. Pick a model for your hardware

| Model | Backends | Download | Disk | Recommended `--ctx-size` | Measured memory |
|---|---|---:|---:|---:|---:|
| **NemoChonk-Nano-95B-A7B** (Mistral 5 Preview, MXFP4 Shortcut LatentMoE + Gated DeltaProduct `H=3` + NoPE MQA-1 DSA + Wide Residual) | NVIDIA CUDA (`sm_80+`) & Apple Metal 4 | `58.94 GiB` sharded safetensors (`params.json` + `tekken.json`) | `58.94 GiB` (direct; MXFP4 experts streamed via GPU LRU) | `4096` `run`/`bench`, `16384` `serve` (`1024` measured live on 16 GB CUDA) | `~6.85 GiB` MXFP8 spine + auto-sized GPU MXFP4 Expert LRU (`2,003` slots / `6.23 GiB` on 16 GB RTX 5070 Ti: **`9.42 tok/s`** decode, **`7.47 tok/s`** prefill, `65.4%` LRU hit rate); Metal 4 parity-verified vs CPU oracle |
| **Qwen4-35B-A3B** (Alibaba Cloud, hybrid GDN + QSA Sparse MoE + zero-VRAM PLE Engram) | NVIDIA CUDA (`sm_80+`) & Apple Metal 4 | `22.7 GiB` split GGUF (`UD-IQ2_XS`, 2 shards) | `22.7 GiB` (direct) | `2048`–`4096` measured (`serve` default `16384`; `blk.1` PLE streamed via host `pread`, `0` VRAM) | `11.60 GiB` trunk / `12.05 GiB` `--mtp` CUDA (`91.1` / `105.8 tok/s`, `163–174 tok/s` prefill RTX 5070 Ti); `11.72 GiB` / `12.43 GiB` Metal 4 (`32.0–32.2 tok/s` trunk, `35.2–41.7 tok/s` prefill Apple M6) |
| **Ternary-Bonsai-2.5-27B** (Prism ML, Gated DeltaNet) | NVIDIA CUDA (`sm_80+`) & Apple Metal 4 | `5.8 GiB` GGUF | `5.8 GiB` | `262144` CUDA / `65536` Metal | `13.46 GiB` CUDA (262K) / `7.36 GiB` Metal GPU buffers (64K, MTP) |
| **Loyal 6GB** (LoyalAI, `TQ1_0` + `explicit-post` Gated DeltaNet) | NVIDIA CUDA (`sm_80+`) & Apple Metal 4 | `5.74 GiB` GGUF (`6.16 GB`) | `5.74 GiB` | `4096` measured (`18.0 KiB/tok` KV) | `6.26 GiB` (640 ctx) / `6.32 GiB` (4K ctx) CUDA / `6.16 GiB` Metal GPU buffers (4K ctx) |
| **Nanbeige4.3-3B** (Nanbeige, `22×2` Looped Transformer + optional `DFlash2`) | NVIDIA CUDA (`sm_80+`) & Apple Metal 4 | `2.7 GiB` `Q4_K_M` GGUF (+ `491 MiB` `DFlash2`) | `2.7–3.2 GiB` | `32768` serve default (`65536` fits 16 GB CUDA via `--kv-quant q8_0`) | `3.85 GiB` FP16 / `3.53 GiB` `q8_0` CUDA (`8.48 GiB` @ 64K `q8_0`) / `3.81 GiB` FP16 / `3.49 GiB` `q8_0` Metal (4K + `DFlash2`) |
| **Inkling 2 Mini** (Thinking Machines, 26B-A5B MoE) | NVIDIA CUDA (`sm_80+`) | `18.8 GiB` raw | `~12 GiB` repacked | `196608` on 16 GB GPU | `15.02 GiB` peak VRAM (with `dspark`) |
| **Inkling 2 Mini** (Thinking Machines, 26B-A5B MoE) | Apple Silicon Metal 4 | `18.8 GiB` raw | `~12 GiB` repacked | `262144` default / `1048576` on 32 GiB | `~21 GiB` GPU buffers, no swap growth |
| **EmbeddingGemma-2** (Google DeepMind, 768-D text encoder) | NVIDIA CUDA (`sm_80+`), Apple Metal (MSL 3.2), & CPU SIMD (`AVX-512` / `AVX2` / `NEON`) | `~1.5 GiB` HF | `~1.5 GiB` (direct) | `--embed-max-tokens 8192` (`<=32768`) | `~265 MiB` GPU weights + `256 MiB` host table + lazy scratch (`~0.7 GiB` @ `8K` tok) |

See [docs/models.md](docs/models.md) for `hf` installation, `curl` alternatives, and exact download commands for optional drafters (`dspark`, `DFlash2`) and vision (`--mmproj`), and [docs/hardware.md](docs/hardware.md) for full memory and platform details.

---

## 3. Start a server and send your first request

### NemoChonk-Nano-95B-A7B (`Mistral 5 Preview`, MXFP4 Shortcut MoE on 16 GB CUDA or Apple Metal 4)

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir models/nemochonk-nano-95b

# Auto-detects params.json + tekken.json + consolidated.safetensors.index.json;
# streams 262K token embeddings via host pread (0 GPU VRAM), loads the spine in MXFP8
# (~6.85 GiB), and auto-sizes a bounded GPU MXFP4 Expert LRU cache (2,003 slots on 16 GB CUDA)
# with async PCIe DMA overlapped behind GDP/SDSA execution (~9.42 tok/s decode on RTX 5070 Ti).
# Optional: --expert-vram-mib <N>, --no-mxfp8, --mtp (lossless sequential-verify Depth-3 MTP).
./target/release/slipstone serve \
  --model models/nemochonk-nano-95b \
  --ctx-size 4096 --prefix-slots 4
```

### Qwen4-35B-A3B (hybrid GDN + QSA Sparse MoE + zero-VRAM PLE Engram, CUDA or Metal 4)

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ2_XS/*" --local-dir models/qwen4-35b-a3b

# Auto-detects general.architecture = "qwen4exp" and split GGUF shards (00001-of-00002, ...);
# streams the 20.48B blk.1 PLE Engram table from disk/page cache (0 GPU VRAM).
# RAM prefix cache (--prefix-slots 4) is on by default; add --mtp [--draft-len 0..=4] for
# bit-exact embedded blk.40 MTP speculation (recommended on CUDA, default d=1: 105.8 tok/s),
# --engram-overlay <0700-file.slipengr>, or --adapter-dir <0700-dir> (hot-swap QSA LoRA).
./target/release/slipstone serve \
  --model models/qwen4-35b-a3b/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --ctx-size 8192 --prefix-slots 4
```

### Ternary-Bonsai-2.5-27B (NVIDIA CUDA or Apple Metal 4)

```sh
hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF \
  Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --local-dir models

# Linux NVIDIA CUDA (16 GB VRAM, 262K ctx, MTP d=7)
./target/release/slipstone serve \
  --model models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --sample --sampled-draft --prefix-slots 4

# Apple Silicon Metal 4 (native PTQ1_0 + Metal 4 MPP + blk.64 MTP d=7, 64K default)
./target/release/slipstone serve \
  --model models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --sample --sampled-draft --prefix-slots 4
```

### Loyal 6GB (`LoyalAI/loyal-6gb`, zero-patch `TQ1_0` + `explicit-post`, CUDA or Metal 4)

```sh
hf download LoyalAI/loyal-6gb loyal-6gb.gguf --local-dir models

# Works identically on NVIDIA CUDA and Apple Silicon Metal 4 (no runtime patches needed;
# --presence-penalty 1.5 uses host-side penalty sampling and --sample applies Bonsai's default
# sampling profile including min_p=0.05 — pass per-request sampling fields or omit either flag)
./target/release/slipstone serve \
  --model models/loyal-6gb.gguf \
  --alias loyal-6gb \
  --sample --presence-penalty 1.5 --prefix-slots 4
```

### Nanbeige4.3-3B (`22×2` Looped Transformer + optional `DFlash2`, CUDA or Metal 4)

```sh
hf download Nanbeige/Nanbeige4.3-3B-GGUF Nanbeige4.3-3B-Q4_K_M.gguf --local-dir models
hf download Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf --local-dir models

# Works identically on NVIDIA CUDA and Apple Silicon Metal 4 (auto-detects architecture = "nanbeige";
# add --kv-quant q8_0 for ~47% smaller KV cache, --sampled-draft for f64-exact sampled DFlash2,
# and --adapter-dir <0700-dir> for per-request hot-swap LoRA via X-Slipstone-Adapter)
./target/release/slipstone serve \
  --model models/Nanbeige4.3-3B-Q4_K_M.gguf \
  --draft-gguf models/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
  --kv-quant q8_0 --sampled-draft --prefix-slots 4 --max-sessions 16
```

### Inkling 2 Mini (Apple Metal 4 or Linux CUDA)

One-time CPU repack (`~31 GiB` peak disk until `models/inkling-hf` is removed; `--local-dir` avoids symlinks, which `repack` refuses; defaults to `q3` experts + `q8` attention so both Metal 4 and CUDA work out of the box):

```sh
hf download thinkingmachines/Inkling-2-Mini --local-dir models/inkling-hf
./target/release/slipstone repack --hf models/inkling-hf --out models/inkling

# Apple Silicon Metal 4 (262K default; add --ctx-size 1048576 on 32 GiB Macs)
./target/release/slipstone serve --model models/inkling

# Linux 16 GB CUDA GPU (explicit 196K window so KV + optional drafter fit in 16 GB)
./target/release/slipstone serve --model models/inkling --ctx-size 196608
```

### Send a request (in a second terminal)

Wait for `/health` to return `{"status":"ok",...}`, then call `/v1/chat/completions` (set `"model"` to `bonsai-2.5-27b` or `inkling-2-mini` matching your server's `--alias`):

```sh
curl -fsS http://127.0.0.1:8080/health && echo

curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "bonsai-2.5-27b",
    "max_tokens": 256,
    "temperature": 0.7,
    "top_p": 0.95,
    "seed": 42,
    "reasoning_effort": "none",
    "stop": ["###END###"],
    "messages": [{"role": "user", "content": "Write a safe Rust ring buffer without external crates."}]
  }'
```

Runnable scripts for **streaming**, **`/v1/responses`**, **tool calling**, **JSON Schema**, **vision (`--mmproj`)**, and **embeddings (`/v1/embeddings`)** are in [examples/](examples/) (`sh examples/chat.sh`, `sh examples/stream.sh`, `sh examples/responses.sh`, `sh examples/tools.sh`, `sh examples/json-schema.sh`, `sh examples/vision.sh`, `sh examples/embeddings.sh`).

### EmbeddingGemma-2 (standalone CLI, standalone HTTP, or co-hosted on one GPU)

```sh
hf download google/embeddinggemma-2 --local-dir models/embeddinggemma-2

# Single-shot CLI (auto-selects CUDA PTX / Metal 4 MSL / CPU SIMD)
./target/release/slipstone embed --model models/embeddinggemma-2 \
  --dimensions 256 --input "pure Rust GPU inference engine"

# Standalone /v1/embeddings server (or pass --embed-model alongside --model to co-host)
./target/release/slipstone serve --embed-model models/embeddinggemma-2
```

---

## Documentation

| Guide | What it covers |
|---|---|
| [docs/models.md](docs/models.md) | Model, `dspark`, `DFlash2`, and `mmproj` download URLs, disk budgets, and repack options |
| [docs/hardware.md](docs/hardware.md) | Minimum GPU/driver/Metal 4 specs, measured memory footprints, and `--ctx-size` table |
| [docs/api.md](docs/api.md) | Strict `/v1/responses` vs lenient `/v1/chat/completions`, sampling, `logprobs`, `SafeKV`, hot-swap LoRA, `--deterministic`, `X-Slipstone-Scope`, `X-Slipstone-Usage`, optional `x402` v2, errors, and OpenAI SDK snippet |
| [examples/](examples/) | Seven zero-dependency runnable `curl` scripts covering every server feature |
| [docs/troubleshooting.md](docs/troubleshooting.md) | Symptom-to-fix table keyed to `slipstone doctor`, repack, auth, `.slipsnap`, `x402`, OOM, and API errors |
| [docs/deploy.md](docs/deploy.md) | Loopback TLS proxy ([contrib/Caddyfile](contrib/Caddyfile)), `systemd`, `launchd`, `.slipsnap` / `x402` ops, and `--stdin-shutdown` |
| [docs/benchmarks.md](docs/benchmarks.md) | Full equal-client-clock benchmark tables, `diff_parity.py`, and [reproduction guide](benchmarks/README.md) |
| [SECURITY.md](SECURITY.md) | Threat model, `slipstone scan`, SafeKV timing floor, hardened `libcuda.so.1` loader, fail-closed readers, vulnerability reporting |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Zero-dep rules, `unsafe` boundary lint, cross-platform checks, and GPU test env vars |

---

## Architecture

<p align="center"><img src="docs/assets/architecture-schematic-1600x1080.png" alt="slipstone 0.14.0 single-binary Rust architecture: safe Rust HTTP/FIFO/embeddings/SafeKV/rollover/metering/optional x402, text/f64 sampling/.slipsnap/hot-swap LoRA/supply-chain scan/vision, direct PTX and Metal 4 MSL engines (NemoChonk-Nano-95B-A7B MXFP4+GDP+DSA+ShortcutMoE, Qwen4-35B-A3B MoE+PLE+MTP+PrefixCache, Bonsai, Loyal 6GB PTQ1/TQ1, Nanbeige4.3-3B + Q8 KV + LoRA + DFlash2 + Early-Loop, Inkling, EmbeddingGemma-2, Recurloop), isolated ffi/ unsafe boundary (CUDA, Metal, POSIX, CPU SIMD) with static kernel verifier, runtime GPU drivers, and offline slipstone trace channel" width="800"></p>

| Property | How it is enforced |
|---|---|
| **No vendor SDK at build time** | Kernels are authored directly as PTX (ISA 7.8, `sm_80`) and Metal Shading Language text in `.rs` files and compiled by the vendor driver at load (`0` `build.rs`, no `nvcc`, no Xcode). Every PTX and MSL module is statically checked by `crates/engine/src/kernel_audit.rs` (`tests/kernel_verify.rs`). |
| **Minimal link surface (`0.14.0`)** | macOS arm64 binary (`5.51 MiB` Mach-O) links only `/usr/lib/libSystem.B.dylib`; Linux x86_64 (`11.57 MiB` unstripped ELF PIE) links only `libc`, `libm`, and `libgcc_s`. `libcuda.so.1` and `Metal.framework` are opened at run time. |
| **Zero external dependencies** | Three workspace crates (`slipstone`, `slipstone-engine`, `slipstone-text`), verified by `sh scripts/check-zero-deps.sh`. |
| **Isolated `unsafe` boundary** | Workspace lints set `unsafe_code = "forbid"`; `crates/engine/Cargo.toml` sets `unsafe_code = "deny"` so `crates/engine/src/ffi/mod.rs` holds the sole `#[allow(unsafe_code)]`, with `// SAFETY:` comments on every block, verified across all `.rs` files by `crates/engine/tests/lints.rs`. |
| **Hardened driver load & fuzz-tested readers** | `crates/engine/src/loader.rs` refuses `LD_PRELOAD`/`LD_LIBRARY_PATH`/`LD_AUDIT`, refuses group- or world-writable paths (`mode & 0o022 != 0`), checks `/proc/self/maps`, and records the driver SHA-256 (does not pin it). All 10 untrusted binary/HTTP/JSON/image/adapter parser readers check bounds before allocating and are exercised by both a zero-dependency CI adversarial mutation suite (`crates/engine/tests/fuzz_corpus.rs`) and an isolated out-of-workspace 10-target `cargo-fuzz` harness ([fuzz/](fuzz/), [SECURITY.md](SECURITY.md)); stateful session orchestration is verified by dedicated HTTP unit/integration tests. |

## Commands

| Command | Purpose |
|---|---|
| `slipstone serve --model <path>` | Serve `/v1/chat/completions` (with `logprobs`), `/v1/responses`, `/v1/embeddings` (standalone or co-hosted via `--embed-model`), `/v1/models`, `/v1/stats`, and `/health` with bounded FIFO queueing, `.slipsnap` prefix compression/hibernation (`--prefix-codec`, `--snapshot-dir`), SafeKV (`X-Slipstone-Cache-Policy`, `--public-system-cache`, `--prefix-timing-floor-ms`), per-request hot-swap LoRA (`--adapter-dir`, `X-Slipstone-Adapter`), `--deterministic`, `--scan-policy`, `--tree-draft` (Metal Bonsai), `--max-sessions`, `--soft-reset-watermark` / `--soft-reset-keep-tail`, `X-Slipstone-Scope`, `X-Slipstone-Usage`, optional `--x402-*`, `--bind`, `--allow-remote`, and `--api-key` (`SLIPSTONE_API_KEY`). |
| `slipstone embed --model <dir> --input "..."` | Compute L2-normalized `EmbeddingGemma-2` text embeddings on CUDA PTX, Apple Metal 4 MSL, or runtime-dispatched CPU SIMD (`--dimensions 1..=768`, `--encoding-format float\|base64`, `--device auto\|cpu\|cuda\|metal`, `--stdin`, `--out`). |
| `slipstone scan <path>` | Audit `.gguf`, `.safetensors`, `tokenizer_config.json`, `chat_template.jinja`, `additional_chat_templates/`, Ollama `Modelfile`, or model directories for prompt-injection, SSTI, NUL-key smuggling, Unicode spoofing, and unexpected code artifacts (`--json`, `--out`, `--strict`, `--expect-template-sha256`). |
| `slipstone run --model <path> --prompt "..."` | Single-shot inference; answer to stdout, thinking and timings to stderr. |
| `slipstone bench --model <path> [--out r.json]` | Built-in prefill, decode, speculative parity, and needle recall benchmark. |
| `slipstone check --model <dir>` | End-to-end HTTP, streaming, tool-call, structured-output, and needle check against an unauthenticated local Inkling server. |
| `slipstone repack (--hf <dir> \| --src <path>) --out <dir>` | Repack Inkling 2 Mini weights (`q3` experts and `q8` attention by default; `--attn-quant bf16` optional for CUDA). |
| `slipstone trace <record\|inspect\|compare>` | Record bounded `.sliptrace` checkpoints on CPU, CUDA, or Metal 4 and localize the first divergence offline on CPU. |
| `slipstone doctor [--cuda-driver <path>]` | Verify CPU SIMD tier (`AVX-512`/`AVX2`/`NEON`/`DotProd`/`I8MM`/`SME2`), NVIDIA driver/GPU compute capability and live smoke kernel (CUDA), or Metal 4 device/family/memory/math mode (macOS). |

Run `slipstone help <command>` for flags (passing an unknown flag prints the backend's full usage line).

---

## Benchmarks & numerical parity

All throughput numbers use the identical client wall clock via [benchmarks/run_public_bench.py](benchmarks/run_public_bench.py) (CUDA and Inkling reports from `0.2.1`; Bonsai Metal 4 measured on Apple M6). Full tables, caveats, and raw JSON reports live in [docs/benchmarks.md](docs/benchmarks.md) and [benchmarks/results/](benchmarks/results/).

- **Qwen4-35B-A3B (`qwen4exp`, 4-stream Hyper-Connections + 30 GDN + 10 QSA + 256E-top8 Sparse MoE + zero-VRAM host `pread` PLE Engram):** On real 24 GB (`22.7 GiB`) two-shard `Qwen4-35B-A3B-UD-IQ2_XS` on **NVIDIA RTX 5070 Ti CUDA** (`ctx = 2048`): loads in `17.9–18.5 s` (`11.60 GiB` VRAM trunk / `12.05 GiB` with preloaded `blk.40` MTP, `0` VRAM for the 20.48B `blk.1` PLE table, `307 MiB` host RSS), prefill **`96.8–98.8 tok/s`**, greedy decode **`93.5–99.0 tok/s`**, exact step-0 top-5 and exact output parity vs `llama.cpp-qwen4`, and 2-for-2 exact token match from the `blk.40` MTP engine API (`mtp_draft_step`). Both NVIDIA CUDA PTX and Apple M6 Metal 4 MSL are additionally verified end-to-end against the `f64` CPU reference oracle on a synthetic 4-layer + `blk.4` MTP `TQ1_0` + `explicit-post` Hadamard + `SLIPENGR` overlay + sparse QSA (with tail) + rank-4 hot-swap QSA LoRA checkpoint (`0` errors under `compute-sanitizer --tool memcheck`).

- **Ternary-Bonsai-2.5-27B on RTX 5070 Ti 16 GB (CUDA, 262K ctx, `q4_0` KV, sampled):** **298.3 tok/s** median decode with MTP (`d=7`) vs **103.2 tok/s** slipstone plain (`d=0`) vs **99.1 tok/s** Prism ML `llama-server` (`prism-b12232`, no MTP); `3,081 tok/s` 4K prefill (`1.50x`); `3/3` needles to 66K; **`793 MiB` less peak VRAM** (`13.46` vs `14.23 GiB`).

<p align="center"><img src="docs/assets/bench-bonsai-5070ti-1600x900.png" alt="slipstone 0.2.1 Bonsai-2.5-27B on RTX 5070 Ti CUDA (equal client wall clock): 298.3 tok/s MTP median vs 103.2 plain vs 99.1 llama.cpp, 3,081 tok/s 4K prefill, 793 MiB less peak VRAM" width="760"></p>

- **Ternary-Bonsai-2.5-27B on Apple M6 32 GiB (Metal 4, 64K ctx, `q4_0` KV):** **30.3 tok/s** median sampled decode (`T=1.0`, peak `41.7`) with MTP (`d=7`) vs **16.3 tok/s** plain (`--no-mtp`, `1.86x`) on the 12-prompt public suite (`110.1x` system-prompt prefix cache speedup `75.6 s -> 686 ms`, `2/2` needles to 16K, `7.36 GiB` GPU buffers / `7.82–7.96 GiB` `phys_footprint`); **`55.7 tok/s`** greedy MTP on 64K `slipstone bench` (`50.2 tok/s` / `3.06x` / `123/123` parity in `0.3.0`, `44.6 tok/s` sampled). In `0.4.0` on the same M6 (`0` extra GPU bytes): Metal 4 MPP Flash-SDPA lifts 16K needle prefill to **`158.3 tok/s`** (`4.40x` over `36.0 tok/s`) and 4K prefill to **`167.2 tok/s`** (`1.96x`); `.slipsnap` (`SinkState` + `KVTC`) compresses a 5.9K-token prefix **`3.91x`–`4.29x`** (`260.4 -> 66.7 / 60.7 MiB`, `79x`–`92x` faster than cold prefill); and opt-in `--tree-draft` (`Twig`) adds **`+8.3%`** greedy (`25.1` vs `23.1 tok/s`) / **`+5.3%`** sampled (`26.4` vs `25.1 tok/s`) on harder 192-token reasoning decode.

<p align="center"><img src="docs/assets/bench-bonsai-metal-1600x900.png" alt="slipstone Bonsai-2.5-27B on Apple M6 Metal 4: 30.3 tok/s MTP median vs 16.3 plain (1.86x) on 12-prompt suite, plus 0.4.0 158.3 tok/s 16K MPP Flash-SDPA prefill (4.40x), 3.91x-4.29x .slipsnap compression, and Twig +8.3% greedy / +5.3% sampled reasoning" width="760"></p>

- **Loyal 6GB (`LoyalAI/loyal-6gb`, native `TQ1_0 -> PTQ1_0_PACK16` + `Q2_K` + `Q3_K` + fused `explicit-post` Hadamard):** Runs out of the box with zero runtime patches on both **NVIDIA CUDA** (`6.26 GiB` VRAM at `ctx = 640`, **`6.32 GiB`** at `ctx = 4096` — still fits on `8 GB` GPUs; **`96.1 tok/s`** greedy decode, **`1,177.9 tok/s`** 34-tok prefill, and **`2,432.2 tok/s`** 512-tok `m16n8k32` Tensor Core prefill, `2.34×` decode / `10.1×` 512-tok prefill over `0.9.0`, `parity = true`) and **Apple M6 Metal 4** (**`6.16 GiB`** GPU buffers at `4K` ctx, **`15.90 tok/s`** greedy decode `1.49×` over `0.9.0`, **`92.97 tok/s`** 28-tok Metal 4 `MPP32` prefill, `pass = true`). Trunk weights repack bit-exactly (`0` weight-repack loss); CUDA quantizes trunk activations to per-128 symmetric INT8 (`Q8_PTQ`) while Metal 4 uses FP32/MPP32 activations (near-ties may differ in principle; on the live mutex prompt both backends emit `26/26` identical tokens).

- **Nanbeige4.3-3B (`22×2` Looped Transformer, native GGML `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`F16`/`BF16`, hot-swap LoRA, optional `--kv-quant q8_0`, and greedy/sampled `DFlash2`):** On `Nanbeige4.3-3B-Q4_K_M.gguf` + `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` (`ctx = 4096`, `slipstone bench --max-tokens 128 --sampled-draft`): **NVIDIA RTX 5070 Ti CUDA** (`3.85 GiB` FP16 / `3.53 GiB` `q8_0`) reaches **`437.6 tok/s`** 45-tok prefill (`832.4 tok/s` at 532 tok), **`117.1 tok/s`** standalone decode (`1.38×` over `0.9.0`), **`150.0 tok/s`** greedy `DFlash2` (`1.40×` over `0.9.0`, `48.8%` accept, `PASS` parity), and **`134.6 tok/s`** `f64`-exact sampled `DFlash2` (`50.5%` accept); `--kv-quant q8_0` fits **`65,536`-token context in `8.48 GiB` VRAM** at **`117.3 tok/s`** (`f16` OOMs on 16 GB). **Apple M6 Metal 4** (`3.81 GiB` FP16 / `3.49 GiB` `q8_0`) reaches **`104.4 tok/s`** prefill, **`28.5 tok/s`** standalone, **`47.2 tok/s`** greedy `DFlash2` (`1.66×`, `PASS`), and **`44.6 tok/s`** `f64`-exact sampled `DFlash2` (`1.57×`, `49.3%` accept; `46.0 / 43.6 tok/s` with `q8_0` KV).

- **Inkling 2 Mini on Apple M6 32 GiB (Metal 4, 1M window allocated, needles tested to 67K):** **56.1 tok/s** median decode with DFlash2 (peak `68.8`) vs **34.6 tok/s** plain (`1.62x`); **12/12 identical `output_sha256`**; `53.5x` system-prompt KV prefix cache speedup (`13.58 s -> 254 ms`); no swap growth.
- **Inkling 2 Mini on RTX 5070 Ti 16 GB (CUDA, 196K ctx, `dspark Q8_0`):** **165.4 tok/s** median decode (peak `194.6`), `3/3` needles to 67K (`1,971–2,231 tok/s` prefill), `24.1x` prefix cache speedup, `15.02 GiB` peak VRAM.

<p align="center"><img src="docs/assets/bench-inkling-metal-1600x900.png" alt="slipstone 0.2.1 Inkling 2 Mini on Apple M6 Metal 4: 56.1 tok/s median DFlash2 vs 34.6 plain (1.62x), 12/12 exact SHA-256 greedy parity, 53.5x KV prefix cache speedup, 3/3 needles up to 67K" width="760"></p>

- **Cross-backend numerical verification (`Recurloop` synthetic fixture + `slipstone trace`):** Recurloop is an internal synthetic-weight two-stream recurrent reference (not an external downloadable model) implemented across CPU FP32, CUDA PTX, and Metal 4 MSL (`bf16`, `q8_0`, `LoopCD-Hidden`, and `Prompt-Split`). Across all 9 backend pairs, **792/792** `.sliptrace` checkpoints pass (`--abs 1e-4 --rel 1e-3 --min-cosine 0.999999`, worst `max_abs = 1.192e-6`, `0` NaN/Inf); with `--abs 0 --rel 0`, offline CPU compare pinpoints a single 1-ULP cross-ISA difference down to `(token_pos, stage, coords)`.

<p align="center"><img src="docs/assets/bench-trace-parity-1600x900.png" alt="slipstone trace 0.2.1 3-way parity: 792/792 synthetic Recurloop checkpoints pass across Linux x86_64 CPU, RTX 5070 Ti CUDA PTX, and Apple M6 Metal 4 MSL, plus exact 1-ULP cross-ISA localization demo" width="760"></p>

---

## Limitations

- **Six open model families:** Qwen4-35B-A3B (CUDA verified on live `UD-IQ2_XS` + synthetic `TQ1_0`/MTP; Metal 4 verified on synthetic 4-layer + MTP fixture), Ternary-Bonsai-2.5-27B (CUDA and Metal 4), Loyal 6GB (`LoyalAI/loyal-6gb`, CUDA and Metal 4), Nanbeige4.3-3B (`22×2` Looped Transformer + `DFlash2`, CUDA and Metal 4), Inkling 2 Mini (Metal 4 and CUDA), and EmbeddingGemma-2 (CUDA, Metal 4, and CPU SIMD). Adding a new architecture means writing its PTX/MSL kernels and forward pass in Rust; there is no generic graph interpreter.
- **Platforms:** Linux x86_64 with NVIDIA `sm_80+` and macOS arm64 with Apple Silicon Metal 4. No native Windows, AMD ROCm, Intel, Vulkan, or multi-GPU tensor parallelism.
- **Concurrency:** one generation runs on the GPU at a time (no continuous batching); concurrent requests wait in the bounded FIFO queue.
- **Parsers & network:** HTTP, JSON, GGUF, safetensors, `Modelfile`, LoRA, PNG, JPEG, `.sliptrace`, and `.slipsnap` readers are safe Rust, fail closed with unit tests, and run a 10,000-mutation CI adversarial harness (`tests/fuzz_corpus.rs`) plus standalone `cargo-fuzz` targets (`fuzz/`), though continuous 24/7 cloud fuzzing (OSS-Fuzz) is not yet enabled. Plain HTTP only; put TLS in front off loopback ([docs/deploy.md](docs/deploy.md)).

## Repository layout

```text
crates/
  text/          slipstone-text: SentencePiece & Byte-Level BPE tokenizers,
                 chat templates, output parsers, Go-compatible JSON
  engine/        slipstone-engine:
    ffi/         dlopen, CUDA driver API, Metal ObjC runtime, runtime CPU SIMD micro-kernels,
                 and POSIX socket/signal helpers (sole #[allow(unsafe_code)] module in the workspace)
    loader.rs    hardened libcuda.so.1 opener (refuses 0o022 paths, records SHA-256)
    scan.rs      zero-dep supply-chain metadata scanner (GGUF, safetensors, Jinja, Modelfile)
    lora.rs      dual-format PEFT / GGUF LoRA loader, canonical SHA-256 digests, f64 oracle
    kernel_audit.rs  static PTX & MSL kernel invariant verifier (100% engine manifest coverage)
    sampling.rs  f64-validated sampling, penalties, logprobs, and guided draw
    trace.rs     streaming .sliptrace (SLIPTRC1) writer, reader, and CPU comparator
    snapshot/    .slipsnap (SLIPSNP1) SinkState + KVTC prefix codec and 0600 disk store
    x402.rs      optional x402 v2 ERC-3009 payment middleware and X-Slipstone-Usage metering
    embed/       EmbeddingGemma-2 text encoder (CPU SIMD, CUDA PTX, Metal 4 MSL, Matryoshka)
    gdn/         Ternary-Bonsai-2.5-27B & Loyal 6GB (GGUF PTQ1_0/TQ1_0/Q2_K/Q3_K/F16,
                 prism.hadamard explicit & explicit-post, Gated DeltaNet, CUDA graphs +
                 VRAM arena + MTP + LoRA, parallel BPE, native Metal 4 engine, Twig tree
                 speculation, 57 base + 7 optional MPP MSL kernels)
    inkling2/    Inkling 2 Mini (CUDA + metal/ Metal 4, PNG/JPEG vision, dspark/DFlash2,
                 repacker, JSON-schema grammar guide, shared HTTP/FIFO/SafeKV/stop server)
    nanbeige/    Nanbeige4.3-3B / Thulite 3B parameter-free looped Transformer (22x2 KV layers,
                 native GGML Q4_K/Q5_K/Q6_K/Q8_0/F16/BF16, optional Q8_0 KV, hot-swap LoRA,
                 greedy & f64-exact sampled DFlash2, 38 CUDA PTX + 37 Metal 4 MSL kernels)
    recurloop/   Synthetic-weight two-stream recurrent reference (CPU FP32, CUDA PTX, Metal 4 MSL)
  cli/           slipstone: serve, embed, run, bench, scan, check, repack, trace, doctor
docs/            models, hardware, API, troubleshooting, deploy, benchmarks, and assets
examples/        runnable zero-dependency curl scripts for every HTTP feature
contrib/         Caddy TLS proxy, systemd service, and macOS launchd plist templates
benchmarks/      stdlib-only benchmark harness, diff_parity.py, guide, and sanitized JSON reports
scripts/         smoke.sh, check-zero-deps.sh, leak-scan.sh, build-release.sh
```

Note on source layout: `crates/engine/src/inkling2/` retains numbered kernel stage files from iterative optimization; see the file map in [crates/engine/src/inkling2/mod.rs](crates/engine/src/inkling2/mod.rs).

## Development & credits

Built with AI coding agents under human architecture, review, and hardware verification.

Built to run **Ternary-Bonsai-2.5-27B** by Prism ML, **Loyal 6GB** by LoyalAI, **Inkling 2 Mini** by Thinking Machines, and **EmbeddingGemma-2** by Google DeepMind. The dspark GGUF conversion is by Unsloth; DFlash2 is by INCO AI (NVFP4 build by grant-ai). `slipstone-text` ports parts of Ollama's Go tokenizer, template, and JSON packages. Full attributions and paper citations are in [NOTICE](NOTICE).

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option. Model weights carry their own licenses.
