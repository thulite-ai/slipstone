# Hardware and Context Sizing

Run `slipstone doctor` first to verify whether your GPU and driver meet the minimums below. CPU-only `slipstone trace` works on any Linux or macOS machine with no GPU.

## Minimum requirements

| Platform | Minimum requirement | Notes |
|---|---|---|
| **Linux x86_64 (NVIDIA CUDA)** | Compute capability `8.0+` (Ampere / Ada / Blackwell) and NVIDIA driver supporting CUDA `11.8+` (PTX ISA 7.8) | No CUDA toolkit or `nvcc` needed; `libcuda.so.1` is loaded at run time. |
| **macOS arm64 (Apple Silicon)** | Apple GPU family supporting **Metal 4** | Check `GPU family` in `slipstone doctor`. No Xcode needed. |

### Other platforms

- **WSL 2 and Linux aarch64 (e.g. Jetson / Grace Hopper):** `crates/engine/src/loader.rs` includes their `libcuda.so.1` search paths (see [SECURITY.md](../SECURITY.md)), but these targets are not continuously tested in CI or on hardware.
- **Not supported:** native Windows, AMD ROCm, Intel GPUs, Vulkan, and multi-GPU tensor parallelism.

---

## Verified memory footprints (measured on `0.2.1`)

Always size `--ctx-size` to your available memory. CUDA `serve` and Inkling Metal `serve` default to `--ctx-size 262144` (Bonsai Metal `serve` defaults to `65536`), which fits Bonsai on 16 GB VRAM and Inkling on 24–32 GiB unified memory; **Inkling on a 16 GB CUDA GPU should pass `--ctx-size 196608` (or lower)**.

| Model | Backend | `--ctx-size` | Extras | Observed memory | Tested hardware |
|---|---|---:|---|---:|---|
| **Ternary-Bonsai-2.5-27B** | CUDA (`q4_0` KV) | `262,144` | MTP `d=7`, `--prefix-slots 4` | **`13.46 GiB`** peak VRAM (`13,783 MiB`) | RTX 5070 Ti 16 GB, driver `620.85.02` |
| **Ternary-Bonsai-2.5-27B** | CUDA (`q4_0` KV) | `262,144` | Plain (`--draft-len 0`), `--prefix-slots 4` | **`13.53 GiB`** peak VRAM (`13,855 MiB`) | RTX 5070 Ti 16 GB |
| **Ternary-Bonsai-2.5-27B** | Metal 4 (`q4_0` KV) | `4,096`–`65,536` | Native `PTQ1_0` + Metal 4 MPP + `blk.64` MTP (`d=7`) | **`6.24 GiB`** GPU buffers at 4K (`~7.4 GiB` at 64K) | Apple M6 Mac mini 32 GiB (`50.16 tok/s` greedy MTP, `45.50 tok/s` Leviathan/Chen sampled MTP preserving the batched verifier distribution, `16.38 tok/s` plain, `149.8 tok/s` `B=32` prefill; exact greedy match on the 123-token benchmark vs plain Metal & CUDA) |
| **Inkling 2 Mini** (`q3`/`q8`) | CUDA | `196,608` | `dspark Q8_0` drafter | **`15.02 GiB`** peak VRAM (`15,376 MiB`) | RTX 5070 Ti 16 GB |
| **Inkling 2 Mini** (`q3`/`q8`) | Metal 4 | `1,048,576` | `DFlash2` drafter (`--max-rows 128`) | `~21 GiB` GPU buffers, **no swap growth** | Apple M6 Mac mini 32 GiB |

### Recommended starting `--ctx-size` by memory tier

| Hardware | Bonsai 2.5-27B (CUDA) | Bonsai 2.5-27B (Metal 4) | Inkling 2 Mini (CUDA) | Inkling 2 Mini (Metal 4) |
|---|---|---|---|---|
| **16 GB NVIDIA GPU** | `262144` (measured) | — | `196608` (measured; use `131072` if sharing GPU with a desktop) | — |
| **24 GB+ NVIDIA GPU** | `262144` | — | `262144` (default) | — |
| **16 GiB Apple Silicon** | — | `32768`–`65536` (`~6.3`–`6.9 GiB`) | — | — |
| **24 GiB Apple Silicon** | — | `65536`–`131072` | — | `131072`–`262144` (conservative) |
| **32 GiB+ Apple Silicon** | — | `65536` default / `262144` (`~10.5 GiB`) | — | `1048576` (measured, needles tested to 67K) |

### CLI default context windows (when `--ctx-size` is omitted)

| Command | Bonsai (CUDA) | Bonsai (Metal 4) | Inkling (CUDA) | Inkling (Metal 4) |
|---|---:|---:|---:|---:|
| `slipstone serve` | `262,144` | `65,536` | `262,144` | `262,144` |
| `slipstone run` | `32,768` | `32,768` | `131,072` | `262,144` |
| `slipstone bench` | `262,144` | `32,768` | `131,072` | `262,144` |

See [docs/benchmarks.md](benchmarks.md) for full throughput, prefill, needle, and prefix-cache numbers.
