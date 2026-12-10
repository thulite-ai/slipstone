<h1 align="center"><img src="docs/assets/readme-hero-slipstone-1600x500.png" alt="slipstone: standalone pure-Rust GPU inference for NVIDIA CUDA and Apple Metal 4" width="800"></h1>

**slipstone** is a standalone GPU inference engine written in pure Rust for **NVIDIA CUDA** (Linux x86_64, `sm_80+`) and **Apple Silicon Metal 4** (macOS arm64). It compiles with a plain `cargo build --release` into one binary with zero crates.io dependencies, zero `build.rs` scripts, no Python runtime, no C/C++ wrapper, and no CUDA toolkit or Xcode project.

`slipstone serve` exposes a local OpenAI-compatible HTTP API (`/v1/chat/completions` and `/v1/responses`) with per-request sampling, UTF-8 streaming `stop` sequences, grammar-constrained JSON Schema decoding, tool calling, a bounded FIFO request queue with immediate disconnect cancellation, independent-turn system-prompt KV prefix caching, and graceful `SIGINT`/`SIGTERM` shutdown.

## Try it in 60 seconds (no GPU or weights required)

You need [rustup](https://rustup.rs), a C linker (`cc`) and `strings` (binutils, or the Xcode command line tools on macOS). `rust-toolchain.toml` pins the Rust version (currently `1.99.1`) and rustup downloads it the first time you run `cargo` in this checkout; a system `rustc` older than the workspace's `rust-version` (`1.96`) is refused with "rustc ... is not supported". The build takes about a minute on 8 cores.

Build the binary and run the built-in CPU numerical tracer on the synthetic Recurloop fixture:

```sh
sh scripts/build-release.sh
./target/release/slipstone doctor
./target/release/slipstone trace record --model recurloop-synthetic --backend cpu --precision bf16 --out /tmp/a.sliptrace
./target/release/slipstone trace record --model recurloop-synthetic --backend cpu --precision bf16 --out /tmp/b.sliptrace
./target/release/slipstone trace compare /tmp/a.sliptrace /tmp/b.sliptrace --abs 0 --rel 0
```

`slipstone doctor` checks for a GPU, so on a machine without a supported NVIDIA or Apple GPU it prints `not ready` and exits `1`. That is expected here: the `trace` commands above run on the CPU and need no GPU. The last command prints `**PASS**` and exits `0`.

`scripts/build-release.sh` remaps local source, `CARGO_HOME`, `HOME`, and sysroot paths out of panic strings and scans the binary with `strings` so no personal paths leak into release artifacts.

## Supported models

| Model | Backends | Quantization & KV | Speculation & extras |
|---|---|---|---|
| **Ternary-Bonsai-2.5-27B** (Prism ML, Gated DeltaNet hybrid) | NVIDIA CUDA (`sm_80+`, PTX) | Direct GGUF `PTQ1_0` weights, `q4_0` KV up to 262K ctx | Lossless greedy and sampled MTP drafting (`blk.64`), whole-model CUDA graphs |
| **Inkling 2 Mini** (Thinking Machines, 26B-A5B looped MoE) | Apple Silicon Metal 4 (MSL) & NVIDIA CUDA (PTX) | Repacked `q3` experts / `q8` attention (`--attn-quant bf16` optional for CUDA), up to 1,048,576-token window | Lossless DFlash2 (Metal) and dspark (CUDA) drafters, multimodal vision (`--mmproj`) |

### Quickstart: Ternary-Bonsai-2.5-27B (Linux CUDA, 16 GB VRAM for 262K ctx)

```sh
hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --local-dir models
./target/release/slipstone serve \
  --model models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --draft-len 7 --draft-adapt --sample --sampled-draft --prefix-slots 4
```

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "bonsai-2.5-27b",
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.05,
    "seed": 42,
    "messages": [{"role": "user", "content": "Write a safe Rust ring buffer without external crates."}]
  }'
```

### Quickstart: Inkling 2 Mini (Apple Metal 4 or Linux CUDA)

`slipstone repack` runs on CPU (no GPU needed, ~12 GB written) and defaults to `q3` experts with `q8` attention so the resulting checkpoint runs on both Metal 4 and CUDA out of the box (pass `--attn-quant bf16` if you want BF16 attention on CUDA):

```sh
hf download thinkingmachines/Inkling-2-Mini --local-dir models/inkling-hf
./target/release/slipstone repack --hf models/inkling-hf --out models/inkling
./target/release/slipstone serve --model models/inkling
```

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "inkling-2-mini",
    "temperature": 0.7,
    "top_p": 0.95,
    "seed": 42,
    "stop": ["###END###"],
    "messages": [{"role": "user", "content": "Write a safe Rust ring buffer without external crates."}]
  }'
```

`repack` also accepts an Ollama store (`--src <store>`), refuses symbolic links, stages into a hidden directory, and publishes atomically. Add `--dflash2-dir <dir> --dflash2-softcap 30.0 --draft-len auto` on Metal 4 or `--draft-gguf <dspark.gguf>` on CUDA for lossless greedy speculative decoding.

## Architecture

<p align="center"><img src="docs/assets/architecture-schematic-1600x1080.png" alt="slipstone 0.2.1 single-binary Rust architecture: safe Rust HTTP, text/sampling/KV, direct PTX and Metal 4 MSL engines, isolated ffi/ unsafe boundary, runtime GPU drivers, and offline slipstone trace channel" width="800"></p>

| Property | How it is enforced |
|---|---|
| **No vendor SDK at build time** | Kernels are authored directly as PTX (ISA 7.8, `sm_80`) and Metal Shading Language text in `.rs` files and compiled by the vendor driver at load. `cargo build --release` is the entire build (`0` `build.rs`, no `nvcc`, no Xcode project). |
| **Minimal link surface (`0.2.1`)** | macOS arm64 binary (`3,016,816` bytes / `2.88 MiB` Mach-O) links only `/usr/lib/libSystem.B.dylib`; Linux x86_64 (`8,909,832` bytes / `8.50 MiB` unstripped ELF PIE) links only `libc`, `libm`, and `libgcc_s`. `libcuda.so.1` and `Metal.framework` are opened at run time. |
| **Zero external dependencies** | Three workspace crates (`slipstone`, `slipstone-engine`, `slipstone-text`), verified by `sh scripts/check-zero-deps.sh`. |
| **Isolated `unsafe` boundary** | Workspace lints set `unsafe_code = "forbid"`; `crates/engine/Cargo.toml` sets `unsafe_code = "deny"` so `crates/engine/src/ffi/mod.rs` can carry the single `#[allow(unsafe_code)]` for `ffi/{dl,cuda,metal,sys}.rs`, where every `unsafe` block has a `// SAFETY:` comment. `crates/engine/tests/lints.rs` lexes every `.rs` file across all three crates to enforce this. |
| **Hardened driver load & fail-closed readers** | `crates/engine/src/loader.rs` refuses `LD_PRELOAD`/`LD_LIBRARY_PATH`/`LD_AUDIT`, refuses group- or world-writable files and ancestor directories (`mode & 0o022 != 0`), checks `/proc/self/maps`, and records the driver SHA-256 (does not pin it). GGUF, safetensors, PNG/JPEG (`crates/engine/src/inkling2/jpeg.rs`), HTTP, and `.sliptrace` readers check bounds before allocating ([SECURITY.md](SECURITY.md)). |

## Commands

| Command | Purpose |
|---|---|
| `slipstone serve --model <path>` | Serve `/v1/chat/completions`, `/v1/responses`, `/v1/models`, and `/health` with bounded FIFO queueing (`--max-queue`, `--queue-timeout-s`), `--bind`, `--allow-remote`, and `--api-key` (`SLIPSTONE_API_KEY`). |
| `slipstone run --model <path> --prompt "..."` | Single-shot inference; answer to stdout, thinking and timings to stderr. |
| `slipstone bench --model <path> [--out r.json]` | Built-in prefill, decode, speculative parity, and needle recall benchmark. |
| `slipstone check --model <dir>` | End-to-end HTTP, streaming, tool-call, structured-output, and needle check against a running Inkling server. |
| `slipstone repack (--hf <dir> \| --src <path>) --out <dir>` | Repack Inkling 2 Mini weights (`q3` experts and `q8` attention by default; `--attn-quant bf16` optional). |
| `slipstone trace <record\|inspect\|compare>` | Record bounded `.sliptrace` numerical checkpoints on CPU, CUDA, or Metal 4 and localize the first divergence on CPU. |
| `slipstone doctor [--cuda-driver <path>]` | Verify GPU driver, compute capability or Metal 4 family, working set, and live kernel launch. |

Run `slipstone help <command>` for all flags.

## Reference architecture & numerical tracing (`slipstone trace`)

In addition to Bonsai and Inkling, slipstone includes **Recurloop**: a small synthetic-weight two-stream recurrent transformer implemented identically across **CPU FP32**, **NVIDIA CUDA PTX**, and **Apple Silicon Metal 4 MSL** (including `bf16`, `q8_0`, and `0.2.1` `LoopCD-Hidden` and `Prompt-Split` schedules). Recurloop is not an external pretrained model; it is an internal reference architecture and numerical verification fixture that runs without downloading weights.

`slipstone trace` streams compact `.sliptrace` (`SLIPTRC1`) binary checkpoints (64 MiB max per tensor, fail-closed EOF/length validation) and diffs any two runs offline on CPU with exit codes `0` (pass), `1` (numeric or structural mismatch), and `2` (usage or I/O error):

<p align="center"><img src="docs/assets/bench-trace-parity-1600x900.png" alt="slipstone trace 0.2.1 3-way parity: 792/792 synthetic Recurloop checkpoints pass across Linux x86_64 CPU, RTX 5070 Ti CUDA PTX, and Apple M6 Metal 4 MSL, plus exact 1-ULP cross-ISA localization demo" width="760"></p>

```sh
slipstone trace record --model recurloop-synthetic --backend cpu   --precision bf16 --out cpu.sliptrace
slipstone trace record --model recurloop-synthetic --backend cuda  --precision bf16 --out cuda.sliptrace
slipstone trace record --model recurloop-synthetic --backend metal --precision bf16 --out metal.sliptrace
slipstone trace compare cuda.sliptrace metal.sliptrace --abs 1e-4 --rel 1e-3 --min-cosine 0.999999
```

**Measured on exact `0.2.1` release binaries** (`--abs 1e-4 --rel 1e-3 --min-cosine 0.999999`, **792/792 checkpoints PASS**, `0` failed, `0` NaN/Inf, `min_cosine = 1.000000` across all 9 pairs):

| Pair | Mode / Precision | Checkpoints | Failed | Worst `max_abs` (`final_hidden`) | Min cosine |
|---|---|---:|---:|---:|---:|
| x86_64 CPU ↔ Apple M6 Metal 4 | `bf16` | 102 | **0** | `7.153e-7` | `1.000000` |
| x86_64 CPU ↔ RTX 5070 Ti CUDA | `bf16` | 102 | **0** | `1.192e-6` | `1.000000` |
| RTX 5070 Ti CUDA ↔ Apple M6 Metal 4 | `bf16` | 102 | **0** | `1.013e-6` | `1.000000` |
| x86_64 CPU ↔ Apple M6 Metal 4 | `q8_0` | 102 | **0** | `7.655e-7` | `1.000000` |
| x86_64 CPU ↔ RTX 5070 Ti CUDA | `q8_0` | 102 | **0** | `8.345e-7` | `1.000000` |
| RTX 5070 Ti CUDA ↔ Apple M6 Metal 4 | `q8_0` | 102 | **0** | `1.073e-6` | `1.000000` |
| x86_64 CPU ↔ RTX 5070 Ti CUDA | `0.2.1` LoopCD + Prompt-Split (`bf16`) | 60 | **0** | `1.073e-6` | `1.000000` |
| x86_64 CPU ↔ Apple M6 Metal 4 | `0.2.1` LoopCD + Prompt-Split (`bf16`) | 60 | **0** | `6.557e-7` | `1.000000` |
| RTX 5070 Ti CUDA ↔ Apple M6 Metal 4 | `0.2.1` LoopCD + Prompt-Split (`bf16`) | 60 | **0** | `1.192e-6` | `1.000000` |

With deliberate zero tolerance (`--abs 0 --rel 0`) comparing Linux `x86_64` CPU against Apple `arm64` CPU, `slipstone trace compare` exits `1` and pinpoints the exact first 1-ULP rounding difference (`token_pos 1`, `stage "core_drive_s0"`, `coords [18]`, `abs_err = 1.86e-9`).

## Benchmarks

All numbers below were measured on the exact `0.2.1` release binaries using the stdlib-only runner checked into this repository ([benchmarks/run_public_bench.py](benchmarks/run_public_bench.py), [benchmarks/public_prompts.json](benchmarks/public_prompts.json)). Every primary metric (`decode_tps`, `prefill_tps`, `wall_tps`, `ttft_ms`) uses the **identical client wall clock** across every server (server-internal `timings`, if any, are stored separately and never mixed). Raw sanitized JSON reports are checked into [benchmarks/results/](benchmarks/results/).

### Inkling 2 Mini on Apple M6 (32 GiB), Metal 4, 1M-token window

Measured on the `3,016,816`-byte (`2.88 MiB`) macOS arm64 release binary (`q3` experts / `q8` attention, `--ctx-size 1048576`, default `--max-rows 128`, `--dflash2-dir ... --dflash2-softcap 30.0 --draft-len auto`). Full reports: [slipstone-inkling-m6-dflash2.json](benchmarks/results/slipstone-inkling-m6-dflash2.json), [slipstone-inkling-m6-plain.json](benchmarks/results/slipstone-inkling-m6-plain.json).

<p align="center"><img src="docs/assets/bench-inkling-metal-1600x900.png" alt="slipstone 0.2.1 Inkling 2 Mini on Apple M6 Metal 4: 56.1 tok/s median DFlash2 vs 34.6 plain (1.62x), 12/12 exact SHA-256 greedy parity, 53.5x KV prefix cache speedup, 3/3 needles up to 67K" width="760"></p>

| Measurement (`0.2.1`, client wall clock) | DFlash2 speculative | Plain greedy | Notes |
|---|---|---|---|
| Median decode (12 public prompts) | **56.11 tok/s** | 34.60 tok/s | **1.62×** speedup; wall `80.9 s` vs `121.8 s` (`4,106` tok each) |
| Mean / peak decode | **56.32 / 68.75 tok/s** | 34.79 / 36.08 tok/s | Up to **1.99×** (`algo_binary_search`); **12/12 identical `output_sha256`** |
| Needles tested (`4,152` / `16,753` / `67,216` tok) | **436.3 / 435.4 / 382.0 tok/s** prefill | — | Decode `42.6 / 44.7 / 39.8 tok/s`; **3/3 needles found** (1M window allocated, tested to 67K) |
| Shared system-prompt KV prefix cache (`5,613` tok) | `13,581.4 ms` → **`253.9 ms`** | — | **53.49× TTFT speedup** (`5,587 / 5,613` tokens reused) |
| Serving, swap & checks | **All pass** | — | `12/12` visible answers, schema-valid JSON, clean `stop`, `seed` deterministic & diverges, `3/3` FIFO `200 OK`, **no swap growth** (`566.62 MiB` before & after) |

### Ternary-Bonsai-2.5-27B on NVIDIA RTX 5070 Ti 16 GB, CUDA, 262K ctx (`q4_0` KV)

Measured on the `8,909,832`-byte (`8.50 MiB`) Linux x86_64 release binary (driver `620.85.02`, `--ctx-size 262144 --prefill-batch 256 --sample --prefix-slots 4`, both with MTP `--draft-len 7 --draft-adapt --sampled-draft` and plain `--draft-len 0`) against Prism ML's `llama-server` (`prism-b12232`, `-c 262144 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -np 1 --reasoning off --reasoning-budget 0`) on the exact same `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` and sampled suite (`temp=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05`, `seed=42`, `reasoning_effort=none` so all 12 prompts emit visible answers and schema-valid JSON). Peak VRAM is sampled continuously every `0.5 s` via `nvidia-smi`. Full reports: [slipstone-bonsai-mtp-sampled.json](benchmarks/results/slipstone-bonsai-mtp-sampled.json), [slipstone-bonsai-plain-sampled.json](benchmarks/results/slipstone-bonsai-plain-sampled.json), [llama-bonsai-sampled.json](benchmarks/results/llama-bonsai-sampled.json).

<p align="center"><img src="docs/assets/bench-bonsai-5070ti-1600x900.png" alt="slipstone 0.2.1 Bonsai-2.5-27B on RTX 5070 Ti CUDA (equal client wall clock): 298.3 tok/s MTP median vs 103.2 plain vs 99.1 llama.cpp, 3,081 tok/s 4K prefill, 793 MiB less peak VRAM" width="760"></p>

| Measurement (`0.2.1`, equal client wall clock) | slipstone MTP (`d=7`) | slipstone plain (`d=0`) | `llama-server` (`prism-b12232`) |
|---|---|---|---|
| Median decode (12 prompts, `≥16` tok) | **298.27 tok/s** (`3.01×`) | **103.19 tok/s** (`1.04×`) | 99.11 tok/s |
| Aggregate end-to-end wall (`tok / total_s`) | **229.98 tok/s** (`3,433` tok / `14.93 s`) | **97.66 tok/s** (`3,407` tok / `34.89 s`) | 93.66 tok/s (`3,455` tok / `36.89 s`) |
| Range (`min – max` decode across `≥16` tok) | `34.27 – 365.63 tok/s` | `39.62 – 105.67 tok/s` | `86.76 – 100.75 tok/s` |
| Median TTFT (short prompts) | **95.4 ms** | 127.4 ms | 161.2 ms |
| Prefill & needle @ `4,073` tok | **3,080.8 tok/s** (`1.32 s`, found) | 2,964.9 tok/s (`1.37 s`, found) | 2,057.7 tok/s (`1.98 s`, found) |
| Prefill & needle @ `16,499` tok | **2,933.2 tok/s** (`5.62 s`, found) | 2,926.1 tok/s (`5.64 s`, found) | 1,999.3 tok/s (`8.25 s`, found) |
| Prefill & needle @ `66,243` tok | **2,213.8 tok/s** (`29.92 s`, found) | 2,198.3 tok/s (`30.13 s`, found) | 1,589.2 tok/s (`41.68 s`, found) |
| System-prompt KV prefix cache (`5,869` tok) | `1,955.9 ms` → **`136.9 ms`** (`14.29×`) | `1,969.3 ms` → `192.8 ms` (`10.21×`) | `3,242.8 ms` → **`122.1 ms`** (`26.56×`) |
| Observed peak GPU VRAM (`0.5 s` poll) | **`13,783 MiB`** (`13.46 GiB`) | `13,855 MiB` (`13.53 GiB`) | `14,576 MiB` (`14.23 GiB`) |
| Checks (`12/12` visible, JSON schema, `stop`, `3/3` needles) | **All pass** | **All pass** | **All pass** |

Notes on the Bonsai comparison:
- Stock `llama.cpp` does not yet load `PTQ1_0`, so the comparison uses Prism ML's fork (`prism-b12232`), which does not draft with Bonsai's `blk.64` MTP head. The **slipstone plain (`--draft-len 0`)** column isolates non-speculative engine speed (`103.2` vs `99.1 tok/s` decode, `1.38×–1.46×` faster prefill).
- `json_schema_extract` (`57` tokens) is the slowest prompt on Slipstone Bonsai (`34.3` MTP / `39.6` plain vs `86.8 tok/s` on `llama-server`) because grammar-guided JSON masking evaluates the vocabulary mask on CPU per token.
- Under `--draft-len 0`, `seed` is strictly deterministic across repeated requests (`seed42_deterministic: true`). Under `--draft-adapt --sampled-draft`, adaptive draft-length updates persist across requests and shift per-step rejection-sampling RNG draws, so repeat requests with the same seed preserve the exact target distribution without guaranteeing identical token sequences across requests.
- Sampled MTP preserves the exact target distribution (1,000-seed audit on the real model: χ² = 5.73, df = 4, p ≈ 0.22).

### Inkling 2 Mini on NVIDIA RTX 5070 Ti 16 GB, CUDA, 196K ctx (`dspark Q8_0`)

Measured on the exact `0.2.1` Linux binary (`--ctx-size 196608 --draft-gguf dspark-Inkling-2-Mini-Q8_0.gguf`, greedy, `--reasoning-effort low`). Full report: [slipstone-inkling-cuda.json](benchmarks/results/slipstone-inkling-cuda.json).

| Measurement (`0.2.1`, client wall clock) | Result | Notes |
|---|---|---|
| Median / mean / peak decode (12 prompts) | **165.41 / 164.00 / 194.60 tok/s** | Range `123.5 – 194.6 tok/s`; wall `26.77 s` (`4,062` tok); median TTFT `123.5 ms` |
| Needles (`4,152` / `16,753` / `67,216` tok) | **2,206.9 / 2,230.9 / 1,970.7 tok/s** prefill | Decode `141.5 / 140.1 / 110.4 tok/s`; **3/3 needles found** |
| System-prompt KV prefix cache (`5,613` tok) | `2,605.3 ms` → **`108.2 ms`** (**24.07×**) | `5,587 / 5,613` tokens reused across independent turns |
| Peak GPU VRAM & checks | **`15,376 MiB`** (`15.02 GiB`) | `12/12` visible answers, schema-valid JSON (`185.8 tok/s`), clean `stop`, `seed` deterministic & diverges, `3/3` FIFO `200 OK` |

## API, sampling, queueing & prefix cache

- **Routes:** `GET /health` (always open), `GET /v1/models`, `POST /v1/chat/completions` (SSE streaming with `delta.reasoning_content` or single JSON object), and `POST /v1/responses` (`stream: true`, `store: false`).
- **Per-request sampling (`0` ignored sampling fields):** `temperature` (`0..=2`, `0` = greedy), `top_p` (`(0, 1]`), `top_k` (`0..=1_000_000`), `min_p` (`0..=1`), `repeat_penalty` (`0.01..=10.0`, last 64 tokens), `frequency_penalty` and `presence_penalty` (`-2..=2`), and `seed` (`u64`), validated in `f64` before `f32` conversion (`temperature: 2.00000001` returns `400`). Cuts follow llama.cpp order (top-k → top-p → min-p → temperature). Sparse `f64` penalized scores stay exact through grammar-guided `json_schema` ranking.
- **UTF-8 streaming `stop` sequences:** accepts a string or up to 4 sequences, cuts visible output at the earliest completing match across chunk boundaries without leaking stop bytes or cutting reasoning/tool calls, and sets `finish_reason: "stop"` even on the token ceiling.
- **Bounded FIFO queue & cancellation:** one active GPU generation at a time behind a FIFO queue (`--max-queue 0..=32`, default `8`; `429 queue_full` with `Retry-After: 1`; `--queue-timeout-s 1..=3600`, default `60`, returns `503 queue_timeout`). Disconnected clients are detected via non-consuming `MSG_PEEK` checks and cancelled immediately. `SIGINT`/`SIGTERM` closes admission, returns `503 shutting_down` to waiters, and drains the active request.
- **Prefix caching:** all three engines checkpoint the verified system-prompt boundary independently of the conversation tail so independent turns sharing a system prompt or tool list reuse KV state automatically.
- **Transport security:** binds `127.0.0.1` by default and refuses non-loopback `--bind` without `--allow-remote` and an API key (`--api-key` or `SLIPSTONE_API_KEY`). There is no TLS; put a TLS proxy in front off loopback ([SECURITY.md](SECURITY.md)).

## Limitations

- **Two open models only:** Ternary-Bonsai-2.5-27B (CUDA) and Inkling 2 Mini (Metal 4 and CUDA). Adding a new model architecture means writing its PTX/MSL kernels and forward pass in Rust; there is no generic graph interpreter.
- **Platforms:** Linux x86_64 with NVIDIA compute capability `8.0+` and macOS arm64 with Apple Silicon Metal 4. No Windows, AMD ROCm, Vulkan, or multi-GPU tensor parallelism.
- **Concurrency:** one generation runs on the GPU at a time (continuous batching is not implemented); concurrent requests wait in the bounded FIFO queue.
- **Parsers & network:** HTTP, JSON, GGUF, safetensors, PNG, JPEG, and `.sliptrace` readers are written in safe Rust and fail closed on invalid bounds, with unit tests, but have not been continuously fuzz-tested. Plain HTTP only.
- **CUDA Inkling module layout:** `crates/engine/src/inkling2/` keeps one numbered file per kernel phase (`p3`–`p12` with their `ptx*`, `reference*` and `tests*` files, plus `engine6`, `engine6p`, `engine7` and `engine8`). Each phase adds a PTX module of its own so the text of every earlier phase stays exactly as reviewed. Every kernel and engine file is compiled in and reached from the decode, prefill, speculation and serving paths. The `reference*.rs` and `engine_ref.rs` files are the `f64` oracles the tests check the kernels against. The map is in the `inkling2` module docs (`cargo doc --open`).

## Repository layout

```text
crates/
  text/          slipstone-text: SentencePiece & Byte-Level BPE tokenizers,
                 chat templates, output parsers, Go-compatible JSON
  engine/        slipstone-engine:
    ffi/         dlopen, CUDA driver API, Metal ObjC runtime, POSIX socket/signal helpers
                 (sole #[allow(unsafe_code)] module in the workspace)
    loader.rs    hardened libcuda.so.1 opener (refuses 0o022 paths, records SHA-256)
    sampling.rs  f64-validated sampling, penalties, and guided draw
    trace.rs     streaming .sliptrace (SLIPTRC1) writer, reader, and CPU comparator
    gdn/         Ternary-Bonsai-2.5-27B (GGUF/PTQ1_0, Gated DeltaNet, CUDA graphs, MTP)
    inkling2/    Inkling 2 Mini (CUDA + metal/ Metal 4, PNG/JPEG vision, dspark/DFlash2,
                 repacker, JSON-schema grammar guide, shared HTTP/FIFO/stop server)
    recurloop/   Synthetic-weight two-stream recurrent reference (CPU FP32, CUDA PTX, Metal 4 MSL)
  cli/           slipstone: serve, run, bench, check, repack, trace, doctor
benchmarks/      stdlib-only public benchmark harness and sanitized 0.2.1 JSON reports
scripts/         check-zero-deps.sh, leak-scan.sh, build-release.sh
```

## Development & credits

Built with AI coding agents under human architecture, review, and hardware verification.

Built to run **Ternary-Bonsai-2.5-27B** by Prism ML and **Inkling 2 Mini** by Thinking Machines. The dspark GGUF conversion is by Unsloth; DFlash2 is by INCO AI (NVFP4 build by grant-ai). `slipstone-text` ports parts of Ollama's Go tokenizer, template, and JSON packages. Full attributions and paper citations are in [NOTICE](NOTICE).

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option. Model weights carry their own licenses.
