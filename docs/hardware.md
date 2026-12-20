# Hardware and Context Sizing

Run `slipstone doctor` first to verify whether your GPU and driver meet the minimums below. CPU-only `slipstone trace` works on any Linux or macOS machine with no GPU.

## Minimum requirements

| Platform | Minimum requirement | Notes |
|---|---|---|
| **Linux x86_64 (NVIDIA CUDA)** | Compute capability `8.0+` (Ampere / Ada / Blackwell) and NVIDIA driver supporting CUDA `11.8+` (PTX ISA 7.8) | No CUDA toolkit or `nvcc` needed; `libcuda.so.1` is loaded at run time. Runtime CPU SIMD (`AVX-512F/VNNI`, `AVX2+FMA`) accelerates `.slipsnap` and CPU `EmbeddingGemma-2`. |
| **macOS arm64 (Apple Silicon)** | Apple GPU family supporting **Metal 4** | Check `GPU family` in `slipstone doctor`. No Xcode needed. Runtime CPU SIMD (`NEON`, `DotProd`, `I8MM`, `SME2` probe) accelerates `.slipsnap` and CPU `EmbeddingGemma-2`. |

### Other platforms

- **WSL 2 and Linux aarch64 (e.g. Jetson / Grace Hopper):** `crates/engine/src/loader.rs` includes their `libcuda.so.1` search paths (see [SECURITY.md](../SECURITY.md)), but these targets are not continuously tested in CI or on hardware.
- **Not supported:** native Windows, AMD ROCm, Intel GPUs, Vulkan, and multi-GPU tensor parallelism.

---

## Verified memory footprints

Always size `--ctx-size` to your available memory. CUDA `serve` and Inkling Metal `serve` default to `--ctx-size 262144` (Bonsai Metal `serve` defaults to `65536`), which fits Bonsai on 16 GB VRAM and Inkling on 24–32 GiB unified memory; **Inkling on a 16 GB CUDA GPU should pass `--ctx-size 196608` (or lower)**. CUDA and Inkling measurements below are from `0.2.1`; Bonsai Metal 4 measurements are from Apple M6 (32 GiB).

| Model | Backend | `--ctx-size` | Extras | Observed memory | Tested hardware |
|---|---|---:|---|---:|---|
| **NemoChonk-Nano-95B-A7B** (`58.94 GiB` safetensors, `mistral_large5`) | CUDA (`MXFP8` spine + `MXFP4` GPU Expert LRU + `0`-VRAM `pread` embeddings) | `1,024` measured (`serve` default `16,384`) | `2,003`-slot auto-sized VRAM Expert LRU + async PCIe DMA (`--expert-vram-mib 0`) | **`~6.85 GiB`** spine + **`~6.4 GiB`** Expert LRU (`~13.8 GiB` total on 16 GB card) | RTX 5070 Ti 16 GB (`9.42 tok/s` decode, `7.47 tok/s` prefill, `65.4%` LRU hit rate, `85.25 s` load) |
| **NemoChonk-Nano-95B-A7B** (`58.94 GiB` safetensors, `mistral_large5`) | Metal 4 (`MXFP8` spine + unified-memory `MXFP4` Expert LRU) | `4,096` / `16,384` | Bounded unified-memory Expert LRU (`--expert-vram-mib 0` auto-sizes from working set) | Scales to `recommendedMaxWorkingSetSize` (`~6.85 GiB` spine + LRU) | Apple M6 Mac mini 32 GiB (all 20 MSL kernels parity-verified `< 5e-4` vs CPU oracle + bit-exact `snapshot()`/`rewind()`) |
| **Qwen4-35B-A3B** (`UD-IQ2_XS` split GGUF, `qwen4exp`) | CUDA (`f16` QSA KV + `0`-VRAM `pread` PLE) | `2,048` (`serve` default `16,384`) | Arena-packed Sparse MoE trunk; live `--mtp` (`blk.40` `+464 MiB`) + `--prefix-slots 4` | **`11.60 GiB`** trunk (`11,879 MiB`) / **`12.05 GiB`** with `--mtp` (`12,344 MiB`) | RTX 5070 Ti 16 GB (`163–174 tok/s` prefill, `91.1` trunk / `105.8 tok/s` `--mtp d=1`) |
| **Qwen4-35B-A3B** (`UD-IQ2_XS` split GGUF, `qwen4exp`) | Metal 4 (`f16` QSA KV + `0`-VRAM `pread` PLE) | `2,048` (`serve` default `16,384`) | Bit-exact batched quantized prefill; live `--mtp` (`blk.40` `+722 MiB`) + `--prefix-slots 4` | **`11.72 GiB`** trunk (`12,003 MiB`) / **`12.43 GiB`** with `--mtp` (`12,726 MiB`) | Apple M6 Mac mini 32 GiB (`35.2–41.7 tok/s` prefill, `32.0–32.2` trunk / `30.6 tok/s` `--mtp d=1`) |
| **Ternary-Bonsai-2.5-27B** | CUDA (`q4_0` KV) | `262,144` | MTP `d=7`, `--prefix-slots 4` | **`13.46 GiB`** peak VRAM (`13,783 MiB`) | RTX 5070 Ti 16 GB, driver `620.85.02` |
| **Ternary-Bonsai-2.5-27B** | CUDA (`q4_0` KV) | `262,144` | Plain (`--draft-len 0`), `--prefix-slots 4` | **`13.53 GiB`** peak VRAM (`13,855 MiB`) | RTX 5070 Ti 16 GB |
| **Ternary-Bonsai-2.5-27B** | Metal 4 (`q4_0` KV) | `65,536` | Native `PTQ1_0` + Metal 4 MPP + `blk.64` MTP (`d=7`), `--prefix-ram-mib 512` | **`7.36 GiB`** GPU buffers (`7.82–7.96 GiB` `phys_footprint`; `19,584 B/tok` KV) | Apple M6 Mac mini 32 GiB (pre-M5 `Apple 7–9` Macs fall back to MSL 3.2 `simdgroup_half8x8`, unbenchmarked) |
| **Ternary-Bonsai-2.5-27B** | Metal 4 (`q4_0` KV) | `65,536` | Plain (`--no-mtp`, skips `blk.64` weights & KV) | **`7.04 GiB`** GPU buffers (`7.40 GiB` initial `phys_footprint`) | Apple M6 Mac mini 32 GiB |
| **Loyal 6GB** (`TQ1_0 -> PTQ1_0_PACK16` / `Q2_K` / `Q3_K`) | CUDA (`q4_0` KV) | `4,096` | Arena-packed `PTQ1_0_PACK16` slabs, fused `explicit-post` FWHT/SwiGLU, CUDA graphs, non-MTP | **`6.32 GiB`** VRAM (`6,471 MiB`; **`6.26 GiB`** @ `ctx=640`) | RTX 5070 Ti 16 GB (fits on 8 GB VRAM) |
| **Loyal 6GB** (`TQ1_0 -> PTQ1_0_PACK16` / `Q2_K` / `Q3_K`) | Metal 4 (`q4_0` KV) | `4,096` | Bit-exact `PTQ1_0_PACK16` + Metal 4 `MPP32` + `explicit-post` FWHT, single-bank non-MTP | **`6.16 GiB`** GPU buffers | Apple M6 Mac mini 32 GiB |
| **Nanbeige4.3-3B** (`22×2` Looped, `Q4_K_M`) | CUDA (`f16` / `q8_0` KV) | `4,096` / `65,536` | Optional `DFlash2` (`491 MiB`) + `--kv-quant q8_0` (`~47%` smaller KV) | **`3.85 GiB`** FP16 / **`3.53 GiB`** `q8_0` (4K + `DFlash2`); **`8.48 GiB`** @ 64K `q8_0` (`f16` OOMs on 16 GB) | RTX 5070 Ti 16 GB |
| **Nanbeige4.3-3B** (`22×2` Looped, `Q4_K_M`) | Metal 4 (`f16` / `q8_0` KV) | `4,096` | Optional `DFlash2` (`491 MiB`) + `--kv-quant q8_0` | **`3.81 GiB`** FP16 / **`3.49 GiB`** `q8_0` GPU buffers | Apple M6 Mac mini 32 GiB |
| **Inkling 2 Mini** (`q3`/`q8`) | CUDA | `196,608` | `dspark Q8_0` drafter | **`15.02 GiB`** peak VRAM (`15,376 MiB`) | RTX 5070 Ti 16 GB |
| **Inkling 2 Mini** (`q3`/`q8`) | Metal 4 | `1,048,576` | `DFlash2` drafter (`--max-rows 128`) | `~21 GiB` GPU buffers, **no swap growth** | Apple M6 Mac mini 32 GiB |
| **EmbeddingGemma-2** (768-D) | CUDA / Metal (MSL 3.2) / CPU SIMD | `8,192` (`<=32,768`) | Standalone or co-hosted (`--embed-model`) | **`~265 MiB`** GPU weights + `256 MiB` host table + lazy scratch (`~0.7 GiB` @ `8K` tok, `~3.1 GiB` @ `32K` tok; `10.64 GiB` co-hosted with Bonsai `32K` on short inputs) | RTX 5070 Ti 16 GB / Apple M6 32 GiB / Ryzen 7 9850X3D |

In `0.4.0` on Apple M6, Metal 4 MPP Flash-SDPA and opt-in `--tree-draft` (`Twig`) add `0` extra GPU bytes (`6,705,328,192` bytes at 4K ctx; `7.36 GiB` at 64K ctx), while `.slipsnap` (`--prefix-codec balanced` or `compact`) compresses RAM and disk prefix snapshots `3.91x`–`4.29x`. On CUDA, `DeviceArena` packs `qwen35` Bonsai/Loyal and Nanbeige model tensors into 256-byte-aligned `<= 1 GiB` slabs, eliminating `~440 MiB` of NVIDIA `2 MiB` `cuMemAlloc_v2` page-rounding overhead so `Loyal 6GB` (with bit-exact `PTQ1_0_PACK16` repacking and `B = 256` prefill scratch) fits in `6.26 GiB` at `ctx = 640` / `6.32 GiB` at `ctx = 4096` (leaving headroom on `8 GB`–`16 GB` NVIDIA GPUs), and Nanbeige `--kv-quant q8_0` cuts KV cache bytes by `~47%` so `65,536`-token context fits in `8.48 GiB` VRAM on 16 GB cards.

### Recommended starting `--ctx-size` by memory tier

| Hardware | Bonsai 2.5-27B (CUDA) | Bonsai 2.5-27B (Metal 4) | Inkling 2 Mini (CUDA) | Inkling 2 Mini (Metal 4) |
|---|---|---|---|---|
| **16 GB NVIDIA GPU** | `262144` (measured) | — | `196608` (measured; use `131072` if sharing GPU with a desktop) | — |
| **24 GB+ NVIDIA GPU** | `262144` | — | `262144` (default) | — |
| **16 GiB Apple Silicon** | — | `32768`–`65536` (`~6.8`–`7.4 GiB` GPU buffers; estimated, plus up to `--prefix-ram-mib 2048`) | — | — |
| **24 GiB Apple Silicon** | — | `65536`–`131072` (`~7.4`–`8.5 GiB` GPU buffers; estimated) | — | `131072`–`262144` (conservative) |
| **32 GiB+ Apple Silicon** | — | `65536` default (`7.36 GiB` measured) / `262144` (`~10.9 GiB` estimated) | — | `1048576` (measured, needles tested to 67K) |

### CLI default context windows (when `--ctx-size` is omitted)

| Command | NemoChonk-Nano-95B (CUDA / Metal 4) | Qwen4-35B-A3B (CUDA / Metal 4) | Bonsai (CUDA) | Bonsai (Metal 4) | Inkling (CUDA) | Inkling (Metal 4) |
|---|---:|---:|---:|---:|---:|---:|
| `slipstone serve` | `16,384` | `16,384` | `262,144` | `65,536` | `262,144` | `262,144` |
| `slipstone run` | `4,096` | `4,096` | `32,768` | `32,768` | `131,072` | `262,144` |
| `slipstone bench` | `4,096` | `4,096` | `262,144` | `32,768` | `131,072` | `262,144` |

See [docs/benchmarks.md](benchmarks.md) for full throughput, prefill, needle, and prefix-cache numbers.
