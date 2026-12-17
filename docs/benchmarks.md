# Benchmarks

All numbers below were measured using the stdlib-only runner in [benchmarks/run_public_bench.py](../benchmarks/run_public_bench.py) and [benchmarks/public_prompts.json](../benchmarks/public_prompts.json). Every primary metric (`decode_tps`, `prefill_tps`, `wall_tps`, `ttft_ms`) uses the **identical client wall clock** across every server. Server-internal `timings`, when present, are stored separately and never mixed into comparisons. Raw sanitized reports are checked into [benchmarks/results/](../benchmarks/results/).

CUDA and Inkling reports are from `0.2.1`; Ternary-Bonsai-2.5-27B Metal 4 reports were measured on the `0.3.0` release-candidate (`3.41 MiB`) macOS arm64 binary. See [benchmarks/README.md](../benchmarks/README.md) for the exact paired server and client commands to reproduce each run.

---

## Inkling 2 Mini on Apple M6 (32 GiB), Metal 4, 1M-token window

Measured on the `3,016,816`-byte (`2.88 MiB`) macOS arm64 release binary (`q3` experts / `q8` attention, `--ctx-size 1048576`, default `--max-rows 128`, `--dflash2-dir ... --dflash2-softcap 30.0 --draft-len auto`). Full reports: [slipstone-inkling-m6-dflash2.json](../benchmarks/results/slipstone-inkling-m6-dflash2.json), [slipstone-inkling-m6-plain.json](../benchmarks/results/slipstone-inkling-m6-plain.json).

<p align="center"><img src="assets/bench-inkling-metal-1600x900.png" alt="slipstone 0.2.1 Inkling 2 Mini on Apple M6 Metal 4: 56.1 tok/s median DFlash2 vs 34.6 plain (1.62x), 12/12 exact SHA-256 greedy parity, 53.5x KV prefix cache speedup, 3/3 needles up to 67K" width="760"></p>

| Measurement (`0.2.1`, client wall clock) | DFlash2 speculative | Plain greedy | Notes |
|---|---|---|---|
| Median decode (12 public prompts) | **56.11 tok/s** | 34.60 tok/s | **1.62x** speedup; wall `80.9 s` vs `121.8 s` (`4,106` tok each) |
| Mean / peak decode | **56.32 / 68.75 tok/s** | 34.79 / 36.08 tok/s | Up to **1.99x** (`algo_binary_search`); **12/12 identical `output_sha256`** |
| Needles tested (`4,152` / `16,753` / `67,216` tok) | **436.3 / 435.4 / 382.0 tok/s** prefill | — | Decode `42.6 / 44.7 / 39.8 tok/s`; **3/3 needles found** (1M window allocated, tested to 67K) |
| Shared system-prompt KV prefix cache (`5,613` tok) | `13,581.4 ms` → **`253.9 ms`** | — | **53.49x TTFT speedup** (`5,587 / 5,613` tokens reused) |
| Serving, swap & checks | **All pass** | — | `12/12` visible answers, schema-valid JSON, clean `stop`, `seed` deterministic & diverges, `3/3` FIFO `200 OK`, **no swap growth** (`566.62 MiB` before & after) |

---

## Ternary-Bonsai-2.5-27B on NVIDIA RTX 5070 Ti 16 GB, CUDA, 262K ctx (`q4_0` KV)

Measured on the `8,909,832`-byte (`8.50 MiB`) Linux x86_64 release binary (driver `620.85.02`, `--ctx-size 262144 --prefill-batch 256 --sample --prefix-slots 4`, both with MTP `--draft-len 7 --draft-adapt --sampled-draft` and plain `--draft-len 0`) against Prism ML's `llama-server` (`prism-b12232`, `-c 262144 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -np 1 --reasoning off --reasoning-budget 0`) on the exact same `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` and sampled suite (`temp=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05`, `seed=42`, `reasoning_effort=none` so all 12 prompts emit visible answers and schema-valid JSON). Peak VRAM is sampled continuously every `0.5 s` via `nvidia-smi`. Full reports: [slipstone-bonsai-mtp-sampled.json](../benchmarks/results/slipstone-bonsai-mtp-sampled.json), [slipstone-bonsai-plain-sampled.json](../benchmarks/results/slipstone-bonsai-plain-sampled.json), [llama-bonsai-sampled.json](../benchmarks/results/llama-bonsai-sampled.json).

<p align="center"><img src="assets/bench-bonsai-5070ti-1600x900.png" alt="slipstone 0.2.1 Bonsai-2.5-27B on RTX 5070 Ti CUDA (equal client wall clock): 298.3 tok/s MTP median vs 103.2 plain vs 99.1 llama.cpp, 3,081 tok/s 4K prefill, 793 MiB less peak VRAM" width="760"></p>

| Measurement (`0.2.1`, equal client wall clock) | slipstone MTP (`d=7`) | slipstone plain (`d=0`) | `llama-server` (`prism-b12232`) |
|---|---|---|---|
| Median decode (12 prompts, `>=16` tok) | **298.27 tok/s** (`3.01x`) | **103.19 tok/s** (`1.04x`) | 99.11 tok/s |
| Aggregate end-to-end wall (`tok / total_s`) | **229.98 tok/s** (`3,433` tok / `14.93 s`) | **97.66 tok/s** (`3,407` tok / `34.89 s`) | 93.66 tok/s (`3,455` tok / `36.89 s`) |
| Range (`min - max` decode across `>=16` tok) | `34.27 - 365.63 tok/s` | `39.62 - 105.67 tok/s` | `86.76 - 100.75 tok/s` |
| Median TTFT (short prompts) | **95.4 ms** | 127.4 ms | 161.2 ms |
| Prefill & needle @ `4,073` tok | **3,080.8 tok/s** (`1.32 s`, found) | 2,964.9 tok/s (`1.37 s`, found) | 2,057.7 tok/s (`1.98 s`, found) |
| Prefill & needle @ `16,499` tok | **2,933.2 tok/s** (`5.62 s`, found) | 2,926.1 tok/s (`5.64 s`, found) | 1,999.3 tok/s (`8.25 s`, found) |
| Prefill & needle @ `66,243` tok | **2,213.8 tok/s** (`29.92 s`, found) | 2,198.3 tok/s (`30.13 s`, found) | 1,589.2 tok/s (`41.68 s`, found) |
| System-prompt KV prefix cache (`5,869` tok) | `1,955.9 ms` → **`136.9 ms`** (`14.29x`) | `1,969.3 ms` → `192.8 ms` (`10.21x`) | `3,242.8 ms` → **`122.1 ms`** (`26.56x`) |
| Observed peak GPU VRAM (`0.5 s` poll) | **`13,783 MiB`** (`13.46 GiB`) | `13,855 MiB` (`13.53 GiB`) | `14,576 MiB` (`14.23 GiB`) |
| Checks (`12/12` visible, JSON schema, `stop`, `3/3` needles) | **All pass** | **All pass** | **All pass** |

Notes on the Bonsai comparison:
- Stock `llama.cpp` does not yet load `PTQ1_0`, so the comparison uses Prism ML's fork (`prism-b12232`), which does not draft with Bonsai's `blk.64` MTP head. The **slipstone plain (`--draft-len 0`)** column isolates non-speculative engine speed (`103.2` vs `99.1 tok/s` decode, `1.39x-1.46x` faster prefill).
- `json_schema_extract` (`57` tokens) is the slowest prompt on slipstone Bonsai (`34.3` MTP / `39.6` plain vs `86.8 tok/s` on `llama-server`) because grammar-guided JSON masking evaluates the vocabulary mask on CPU per token.
- Under `--draft-len 0`, `seed` is strictly deterministic across repeated requests (`seed42_deterministic: true`); in `0.5.0`, `--deterministic` (`SamePath`) additionally enforces batch-size-invariant single-token prefill, disables speculation, fixes default `seed = 0`, and emits `X-Slipstone-Deterministic: tier=family`. Under `--draft-adapt --sampled-draft`, adaptive draft-length updates persist across requests and shift per-step rejection-sampling RNG draws, so repeat requests preserve the exact target distribution without guaranteeing identical token sequences across requests.
- Sampled MTP preserves the exact target distribution (1,000-seed audit on the real model: chi-squared = 5.73, df = 4, p approx 0.22).

---

## Ternary-Bonsai-2.5-27B on Apple M6 (32 GiB), Metal 4, 64K ctx (`q4_0` KV)

<p align="center"><img src="assets/bench-bonsai-metal-1600x900.png" alt="slipstone Bonsai-2.5-27B on Apple M6 Metal 4: 30.3 tok/s MTP median vs 16.3 plain (1.86x) on 12-prompt suite, plus 0.4.0 158.3 tok/s 16K MPP Flash-SDPA prefill (4.40x), 3.91x-4.29x .slipsnap compression, and Twig +8.3% greedy / +5.3% sampled reasoning" width="760"></p>

Measured on the `3,578,992`-byte (`3.41 MiB`) macOS arm64 release-candidate binary on an Apple M6 Mac mini (`32 GiB` unified memory, `Apple 11, Metal 4`, `working set: 28,672 MiB`, running alongside a live local server so `--ctx-size 65536 --prefix-ram-mib 512` was used) on `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` using the same sampled public suite (`temp=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.05`, `seed=42`, `reasoning_effort=none`). Full reports: [slipstone-bonsai-metal-mtp-sampled.json](../benchmarks/results/slipstone-bonsai-metal-mtp-sampled.json), [slipstone-bonsai-metal-plain-sampled.json](../benchmarks/results/slipstone-bonsai-metal-plain-sampled.json).

| Measurement (equal client wall clock) | slipstone Metal 4 MTP (`d=7`) | slipstone Metal 4 plain (`--no-mtp`) | Notes |
|---|---|---|---|
| Median decode (12 prompts, `>=16` tok) | **30.30 tok/s** (`1.86x`) | **16.29 tok/s** | Mean `30.05` vs `16.07 tok/s` across diverse `T=1.0` sampled prompts |
| Aggregate end-to-end wall (`tok / total_s`) | **27.31 tok/s** (`3,416` tok / `125.09 s`) | **15.78 tok/s** (`3,430` tok / `217.35 s`) | **1.73x** wall-clock speedup; `/v1/stats` `51.65%` accept (`3.53 tok/rd`) |
| Range (`min - max` decode across `>=16` tok) | `13.72 - 41.67 tok/s` | `14.03 - 16.44 tok/s` | Slowest is CPU grammar-guided `json_schema_extract` (`13.72` / `14.03 tok/s`) |
| Median TTFT (short prompts) | `529.2 ms` | `524.3 ms` | `B=32` Metal 4 MPP prefill |
| Prefill & needle @ `4,073` tok | **85.5 tok/s** (`47.65 s`, found) | — | Exact needle recall (`found: true`) |
| Prefill & needle @ `16,499` tok | **36.0 tok/s** (`458.99 s`, found) | — | Exact needle recall (`found: true`; 64K needle omitted since `66,243 > 65,536` ctx) |
| System-prompt prefix cache (`5,869` tok) | `75,573.3 ms` → **`686.2 ms`** (**110.14x**) | — | `5,844 / 5,869` tokens reused across independent turns (`--prefix-ram-mib 512`) |
| GPU buffers (`gpu_bytes`) & process footprint | **`7.36 GiB`** buffers / `7.82–7.96 GiB` `phys_footprint` | **`7.04 GiB`** buffers / `7.40 GiB` initial `phys_footprint` | `--no-mtp` skips `blk.64` weights & KV (`335 MiB` saved) |
| Checks (`12/12` visible, JSON schema, `stop`, FIFO) | **All pass** (`seed` deterministic under `--no-mtp`) | **All pass** | `3/3` FIFO `200 OK`; `0` `X-Slipstone-Ignored`; adaptive MTP shifts per-seed draws as noted below |

Built-in 64K `slipstone bench` (`slipstone bench --model Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --ctx-size 65536 --max-tokens 128 --draft-len 7 --sampled-draft`, `123` generated tokens on Apple M6):
- **Greedy MTP (`d=7`):** **`50.18 tok/s`** (`6.58 tok/rd`, `79.70%` accept, `123/123` empirical greedy parity) vs **`16.38 tok/s`** plain (**`3.06x`**).
- **Sampled MTP (`T=1.0`, Leviathan/Chen 24-bit integer CDF):** **`44.59 tok/s`** (`5.77 tok/rd`, `69.54%` accept, **`2.72x`**).
- **Plain `--no-mtp` (`--ctx-size 65536 --max-tokens 32 --no-mtp`):** **`16.49 tok/s`**, `gpu_bytes = 7,556,568,640` (`7.04 GiB`).
- Note: on Metal 4, the batched MPP verification pass stages activations in FP16 whereas plain single-token decode accumulates in FP32, so greedy MTP matches plain decode empirically on the 123-token benchmark while sampled MTP preserves the batched verifier's target distribution (and like CUDA, `--draft-adapt --sampled-draft` updates adaptive draft depth across requests, so strict per-seed replay determinism requires `--no-mtp` or `0.5.0`'s `--deterministic` `SamePath` mode).

`0.4.0` Metal 4 follow-up measurements on the same Apple M6 (32 GiB, `64K` ctx, `Q4_0` KV):
- **Fused compressed-domain `Q4_0` GQA & Metal 4 MPP Flash-SDPA (`0` extra GPU bytes):** 16K needle prefill improved from `36.0 tok/s` (`459.0 s`) to **`158.3 tok/s` (`104.2 s`, `4.40x` faster)**, and 4K needle prefill from `85.5 tok/s` (`47.7 s`) to **`167.2 tok/s` (`24.4 s`, `1.96x` faster)** with `2/2` needle recall and `64/64` greedy MTP parity (`55.70 tok/s` on 64K `slipstone bench`).
- **`.slipsnap` (`SinkState` + `KVTC`) prefix compression (`pos = 5,932`, `260.44 MiB` raw, `35.06 s` cold prefill):** `Lossless` `244.26 MiB` (`1.07x`, `logit_cos = 1.000000`, `636 ms` decode), `Balanced` **`66.69 MiB` (`3.91x`, `444 ms` decode / `79x` faster than cold prefill, `logit_cos = 0.9882`)**, `Compact` **`60.65 MiB` (`4.29x`, `381 ms` decode / `92x` faster than cold prefill, `logit_cos = 0.9868`)**, all with exact 1-turn and 2-turn chained needle recall.
- **`Twig` (`--tree-draft`, `0` extra GPU bytes):** on harder 192-token lock-free SPSC reasoning decode, `--tree-draft` reached **`25.06 tok/s`** greedy vs `23.13 tok/s` linear (**`+8.3%`**, `96/96` parity) and **`26.41 tok/s`** sampled `T=1.0` vs `25.08 tok/s` linear (**`+5.3%`**); default linear `d=7` remains faster on high-acceptance boilerplate (`51.0` vs `37.9 tok/s` greedy on 4K `slipstone bench`).

---

## Loyal 6GB (`TQ1_0` + `explicit-post` Hadamard) on NVIDIA RTX 5070 Ti CUDA & Apple M6 Metal 4

Measured directly on the upstream Apache-2.0 `LoyalAI/loyal-6gb` GGUF (`loyal-6gb.gguf`, `6,163,839,520` bytes / `5.74 GiB`, SHA-256 `fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079`: `TQ1_0` ternary decoder + `Q2_K` embeddings + `Q3_K` LM head + `F16` `ssm_alpha`/`ssm_beta` + `prism.hadamard explicit-post` + `gdn_v_grouped = true`, no MTP head) via the release-mode integration tests (`cuda_loyal_6gb_real_gguf_loads_generates_and_snapshots` and `metal4_loyal_6gb_real_gguf_loads_generates_and_snapshots`):

| Backend & Hardware | `--ctx-size` | Load memory | 512-tok prefill | Greedy decode | Lossless `.slipsnap` (64-tok replay) | Cross-backend parity |
|---|---:|---:|---:|---:|---|---|
| **NVIDIA CUDA PTX** (RTX 5070 Ti 16 GB, BF16 Tensor Core `tq1_0_gemm_tc_f32` + `DeviceArena`) | `640` | **`5.94 GiB`** VRAM (`9.54 s` load) | **`204.1 tok/s`**\* | **`36.5 tok/s`**\* (`greedy`, `presence_penalty=0`) | **`142.0 MiB`** (`145,370 KiB`), bit-exact `64/64` | **16/16 exact greedy token match** vs Metal 4\*\* |
| **Apple Silicon Metal 4** (Apple M6 32 GiB, MPP `tq1_0_gemm_mpp32`) | `4,096` | **`5.98 GiB`** GPU buffers | **`151.4 tok/s`** | **`10.67 tok/s`** (`greedy`, `presence_penalty=0`) | **`142.16 MiB`**, bit-exact full-vocab FP32 logits | **16/16 exact greedy token match** vs CUDA PTX\*\* |

\* Note on CUDA RTX 5070 Ti numbers: the live RTX 5070 Ti measurement above ran while the GPU was simultaneously occupied by an unrelated `9.4 GiB` (`~88%` utilization) BF16 training workload; dedicated idle RTX 5070 Ti throughput will be higher, and `DeviceArena` slab packing saved `~440 MiB` of NVIDIA `2 MiB` `cuMemAlloc_v2` page-rounding overhead so the full 27B checkpoint fit inside the remaining `~6.4 GiB` free VRAM. Both quoted decode speeds are greedy with `presence_penalty = 0` (enabling `--presence-penalty` uses host-side logit readback/sampling).

\*\* Note on cross-backend prefill vs decode numerics: wide prefill rounds activations to BF16 (CUDA Tensor Core `tq1_0_gemm_tc_f32`) or FP16 (Metal 4 MPP `tq1_0_gemm_mpp32`) while single-token decode accumulates in FP32, so cold vs warm-cache runs outside `--deterministic` can differ slightly even when greedy trajectories match.

---

## Nanbeige4.3-3B (`22×2` Looped Transformer + `DFlash2`) on NVIDIA RTX 5070 Ti CUDA & Apple M6 Metal 4

Measured on the exact `0.9.0` distributable release binaries (`10.24 MiB` Linux x86_64 ELF PIE and `4.66 MiB` macOS arm64 Mach-O) directly on the official Apache-2.0 GGUFs (`Nanbeige4.3-3B-Q4_K_M.gguf`, `2.7 GiB`, SHA-256 `13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8`, and `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf`, `491 MiB`, SHA-256 `f6973fb3f00262bf5af11c53a8883038ceecdef25dcd275970edb272fdd00b85`) via `slipstone bench --ctx-size 4096 --max-tokens 128`:

| Backend & Hardware (`0.9.0`) | Load time | GPU memory | 45-tok prefill | Standalone decode | `DFlash2` decode | `DFlash2` parity (128 tok) | KV snapshot parity |
|---|---:|---:|---:|---:|---|---|---|
| **NVIDIA CUDA PTX** (RTX 5070 Ti 16 GB, `DeviceArena` + CUDA graphs) | **`3.97 s`** | **`3.83 GiB`** VRAM | **`309.4 tok/s`**\* | **`77.6 tok/s`**\* | **`96.0 tok/s`**\* (**`1.24×`**, `46.7%` accept) | **PASS** (batch-invariant bit-identical) | **PASS** |
| **Apple Silicon Metal 4** (Apple M6 32 GiB, `B=1` GEMV + pure-FP32 `simdgroup_float8x8`) | **`0.42 s`** | **`3.81 GiB`** buffers | **`103.1 tok/s`** | **`28.0 tok/s`** | **`47.2 tok/s`** (**`1.68×`**, `46.7%` accept) | **PASS** (`128/128` pure-FP32 empirical parity)\*\* | **PASS** |

\* Note on CUDA RTX 5070 Ti numbers: measured while an unrelated background process held `~3.7 GiB` VRAM and `~14%` GPU utilization; idle RTX 5070 Ti throughput will be higher.

\*\* Cross-silicon & numerics note: both CUDA PTX and Metal 4 MSL produce identical `128/128` greedy tokens and identical `46.7%` `DFlash2` acceptance rates matching `llama.cpp` CUDA, as well as bit-identical `X-Slipstone-Base-Digest` (`998155d1...433da4`) and character-identical HTTP `/v1/responses` multi-turn recall and strict JSON-schema replies. CUDA uses the same GEMM and 16-split attention path for `B = 1..=16` (strictly batch-invariant); Metal uses vectorized `B = 1` FP32 GEMV for single-token decode and pure-FP32 `simdgroup_float8x8` tiled GEMM for `B = 2..=8` with uniform 16-split attention (matching `128/128` empirically on `slipstone bench`, while rare FP32 reduction-order near-ties can theoretically differ outside `--deterministic`).

---

## Inkling 2 Mini on NVIDIA RTX 5070 Ti 16 GB, CUDA, 196K ctx (`dspark Q8_0`)

Measured on the exact `0.2.1` Linux binary (`--ctx-size 196608 --draft-gguf dspark-Inkling-2-Mini-Q8_0.gguf`, greedy, `--reasoning-effort low`). Full report: [slipstone-inkling-cuda.json](../benchmarks/results/slipstone-inkling-cuda.json).

| Measurement (`0.2.1`, client wall clock) | Result | Notes |
|---|---|---|
| Median / mean / peak decode (12 prompts) | **165.41 / 164.00 / 194.60 tok/s** | Range `123.5 - 194.6 tok/s`; wall `26.77 s` (`4,062` tok); median TTFT `123.5 ms` |
| Needles (`4,152` / `16,753` / `67,216` tok) | **2,206.9 / 2,230.9 / 1,970.7 tok/s** prefill | Decode `141.5 / 140.1 / 110.4 tok/s`; **3/3 needles found** |
| System-prompt KV prefix cache (`5,613` tok) | `2,605.3 ms` → **`108.2 ms`** (**24.07x**) | `5,587 / 5,613` tokens reused across independent turns |
| Peak GPU VRAM & checks | **`15,376 MiB`** (`15.02 GiB`) | `12/12` visible answers, schema-valid JSON (`185.8 tok/s`), clean `stop`, `seed` deterministic & diverges, `3/3` FIFO `200 OK` |

---

## Cross-backend numerical parity (`slipstone trace`)

Measured on exact `0.2.1` release binaries (`--abs 1e-4 --rel 1e-3 --min-cosine 0.999999`, **792/792 checkpoints PASS**, `0` failed, `0` NaN/Inf, `min_cosine = 1.000000` across all 9 pairs):

<p align="center"><img src="assets/bench-trace-parity-1600x900.png" alt="slipstone trace 0.2.1 3-way parity: 792/792 synthetic Recurloop checkpoints pass across Linux x86_64 CPU, RTX 5070 Ti CUDA PTX, and Apple M6 Metal 4 MSL, plus exact 1-ULP cross-ISA localization demo" width="760"></p>

| Pair | Mode / Precision | Checkpoints | Failed | Worst `max_abs` (`final_hidden`) | Min cosine |
|---|---|---:|---:|---:|---:|
| x86_64 CPU <-> Apple M6 Metal 4 | `bf16` | 102 | **0** | `7.153e-7` | `1.000000` |
| x86_64 CPU <-> RTX 5070 Ti CUDA | `bf16` | 102 | **0** | `1.192e-6` | `1.000000` |
| RTX 5070 Ti CUDA <-> Apple M6 Metal 4 | `bf16` | 102 | **0** | `1.013e-6` | `1.000000` |
| x86_64 CPU <-> Apple M6 Metal 4 | `q8_0` | 102 | **0** | `7.655e-7` | `1.000000` |
| x86_64 CPU <-> RTX 5070 Ti CUDA | `q8_0` | 102 | **0** | `8.345e-7` | `1.000000` |
| RTX 5070 Ti CUDA <-> Apple M6 Metal 4 | `q8_0` | 102 | **0** | `1.073e-6` | `1.000000` |
| x86_64 CPU <-> RTX 5070 Ti CUDA | `0.2.1` LoopCD + Prompt-Split (`bf16`) | 60 | **0** | `1.073e-6` | `1.000000` |
| x86_64 CPU <-> Apple M6 Metal 4 | `0.2.1` LoopCD + Prompt-Split (`bf16`) | 60 | **0** | `6.557e-7` | `1.000000` |
| RTX 5070 Ti CUDA <-> Apple M6 Metal 4 | `0.2.1` LoopCD + Prompt-Split (`bf16`) | 60 | **0** | `1.192e-6` | `1.000000` |

With deliberate zero tolerance (`--abs 0 --rel 0`) comparing Linux `x86_64` CPU against Apple `arm64` CPU, `slipstone trace compare` exits `1` and pinpoints the exact first 1-ULP rounding difference (`token_pos 1`, `stage "core_drive_s0"`, `coords [18]`, `abs_err = 1.86e-9`).

In `0.5.0`, `benchmarks/diff_parity.py` adds HTTP-level `logprobs` (`top_logprobs: 0..=20`), schema, and prefix-cache differential verification; on real Ternary-Bonsai-2.5-27B (`--deterministic` on RTX 5070 Ti), `diff_parity.py prefix --max-tokens 64 --top-logprobs 5` passes `3/3` prompts (up to `1,129` cached tokens) with `worst_mean_sym_kl_nats = 0.0`, `worst_max_abs_chosen_logprob_diff = 0.0`, `worst_min_prob_cosine = 1.0`, and `100%` exact token match.

Single-GPU two-pass cross-engine baseline (`diff_parity.py record` + `compare --ref-file`, checked into [benchmarks/results/diff-parity-bonsai-cuda-vs-llama.json](../benchmarks/results/diff-parity-bonsai-cuda-vs-llama.json)) comparing `slipstone 0.5.0` (`--ctx-size 8192 --deterministic`) against Prism ML `llama-server` (`prism-b12232`, `-c 8192 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 --reasoning off --reasoning-budget 0`) on Ternary-Bonsai-2.5-27B (RTX 5070 Ti, `temp=0`, `seed=42`, `top_logprobs=10`):
- **`long_prefix_recall` (`1,129` tokens):** **`97.9%`** exact token match (`47/48`), `mean_sym_kl = 0.00079 nats`, `min_prob_cosine = 0.9976`, `text_identical = true`.
- **`deterministic_arithmetic` (`64` tokens):** **`95.3%`** exact token match (`61/64`), `mean_sym_kl = 0.01761 nats`, `min_prob_cosine = 0.9942`.
- **`json_schema_strict`:** both engines emit schema-valid JSON (`json_valid = true`, `min_prob_cosine = 0.9958`, `mean_sym_kl = 0.00496 nats` before divergence at token 4 due to grammar-mask formatting differences).

---

## `EmbeddingGemma-2` parity and latency (CUDA PTX, Metal 4 MSL, CPU SIMD)

Verified against `transformers 5.22.2` (`PyTorch float32` oracle) on real `google/embeddinggemma-2` weights across 4 prompts spanning `14`, `26`, `15`, and `1,178` tokens (exercising inclusive bidirectional local sliding-window `|i - j| <= 512` + full global attention, Per-Layer Embeddings, and Matryoshka `256`-D re-normalization):
- **Tokenizer parity:** `slipstone-text` matches `AutoTokenizer` **100% bit-exact** across all 4 prompts (`14`, `26`, `15`, `1,178` tokens).
- **Numerical parity vs PyTorch `float32`:** CPU SIMD (`AVX-512` on x86_64 and `NEON` on Apple M6) matches PyTorch to **`max_diff < 5e-5`** (observed `2e-6`, cosine difference `<= 2e-6`); both RTX 5070 Ti CUDA PTX and Apple M6 Metal 4 MSL match CPU SIMD & PyTorch to **`cosine > 0.99999`** across all 4 prompts including the `1,178`-token sequence.

| Backend & Hardware | Workload | Load | Embed latency | Notes |
|---|---|---:|---:|---|
| **CUDA PTX Tensor Core** (RTX 5070 Ti 16 GB) | `slipstone embed`, 2 inputs (`40` tok, `256d`) | `2,151.8 ms` | **`14.1 ms`** | Down from `18.3 ms` (`0.6.0`); **`5.7x`** faster than AVX-512; `cos(cpu, cuda) > 0.99999` |
| **CUDA PTX Packed Varlen** (RTX 5070 Ti 16 GB) | `slipstone embed`, 16-input batch (`524` tok) | — | **`19.9 ms`** | **`1.24 ms`/doc** (`~26.3K tok/s`, `~7.3x` vs serial); zero cross-sequence bleed |
| **CPU AVX-512F + VNNI** (Ryzen 7 9850X3D) | `slipstone embed`, 2 inputs (`40` tok, `256d`) | `2,095.1 ms` | `80.7 ms` | Zero GPU required (`--device cpu`) |
| **Metal 4 MPP `bfloat`** (Apple M6 32 GiB) | `slipstone embed`, 2 inputs (`40` tok, `768d`) | `1,537.1 ms` | **`18.4 ms`** | **`3.41x`** faster than `0.6.0` (`62.7 ms`); `cos(cpu, metal) > 0.99999` |
| **Metal 4 Packed Varlen** (Apple M6 32 GiB) | `slipstone embed`, 16-input batch (`508` tok) | — | **`48.5 ms`** | **`3.03 ms`/doc** (`10.5K tok/s`, `> 10x` vs serial); zero cross-sequence bleed |
| **CPU NEON + DotProd + I8MM** (Apple M6) | `slipstone embed`, 2 inputs (`40` tok, `768d`) | `1,393.1 ms` | `84.8 ms` | Zero GPU required (`--device cpu`) |
| **Co-hosted CUDA HTTP** (Bonsai `32K` + EmbeddingGemma-2, RTX 5070 Ti) | `POST /v1/embeddings`, 3 inputs (`63` tok, `256d`) | — | **`28.3 ms`** | Alongside live `POST /v1/chat/completions` (`85.5 ms`), `10.64 GiB` VRAM used (`5.1 GiB` free), `0` leaked allocations |
