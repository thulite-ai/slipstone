# Models, Drafters, and Vision Weights

slipstone does not bundle model weights. This page lists the exact upstream files, disk requirements, and download commands for every supported model and optional add-on.

## Getting the Hugging Face CLI (`hf`)

Most commands below use the `hf` CLI (`huggingface_hub`):

```sh
# Using uv (fast, isolated)
uv tool install huggingface_hub

# Or pipx / pip
pipx install huggingface_hub
```

If you prefer not to install Python tooling, single-file GGUF downloads work with plain `curl`:

```sh
curl -fL --retry 3 -o models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
```

## Summary of download and disk sizes

| Artifact | Upstream repo | Filename / folder | Download | Disk after repack | Required? |
|---|---|---|---:|---:|---|
| **NemoChonk-Nano-95B-A7B** (safetensors dir, `mistral_large5`) | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | `params.json`, `tekken.json`, `consolidated.safetensors.index.json` + shards | `58.94 GiB` | `58.94 GiB` (direct; MXFP4 experts cached in GPU LRU) | Live CUDA 16 GB verified; Metal 4 CPU-oracle parity verified |
| **Qwen4-35B-A3B** (split GGUF, `qwen4exp`) | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf` (+ shard 2) | `22.7 GiB` | `22.7 GiB` (direct; PLE streamed via `pread`) | CUDA & Apple Metal 4 verified live |
| **Ternary-Bonsai-2.5-27B** (MTP) | `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` | `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` | `5.8 GiB` | `5.8 GiB` (direct) | CUDA / Metal 4 Bonsai |
| **Ternary-Bonsai-2.5-27B** (no MTP) | `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` | `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` | `5.6 GiB` | `5.6 GiB` (direct) | Optional (CUDA / Metal 4 non-MTP) |
| **Loyal 6GB** (`TQ1_0` + `explicit-post`) | `LoyalAI/loyal-6gb` | `loyal-6gb.gguf` | `5.74 GiB` (`6.16 GB`) | `5.74 GiB` (direct) | CUDA / Metal 4 Loyal 6GB |
| **Nanbeige4.3-3B** (`22×2` Looped) | `Nanbeige/Nanbeige4.3-3B-GGUF` | `Nanbeige4.3-3B-Q4_K_M.gguf` | `2.7 GiB` | `2.7 GiB` (direct) | CUDA / Metal 4 Nanbeige |
| **Nanbeige `DFlash2`** drafter | `Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF` | `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` | `491 MiB` | `491 MiB` (direct) | Optional (Nanbeige CUDA / Metal 4) |
| **Inkling 2 Mini** (raw HF) | `thinkingmachines/Inkling-2-Mini` | Full repo (15 files) | `18.8 GiB` | `~12 GiB` (`~31 GiB` peak) | Metal 4 / CUDA Inkling |
| **dspark** drafter (CUDA) | `unsloth/Inkling-2-Mini-GGUF` | `dspark-Inkling-2-Mini-Q8_0.gguf` | `481 MiB` | `481 MiB` | Optional (Inkling CUDA) |
| **DFlash2** drafter (Metal 4) | `grant-ai/Inkling-2-Mini-EXL3` | `dflash2/*` (3 files) | `~284 MiB` | `~284 MiB` | Optional (Inkling Metal) |
| **Vision tower** (`mmproj`) | `unsloth/Inkling-2-Mini-GGUF` | `mmproj-BF16.gguf` | `612 MiB` | `612 MiB` | Optional (Inkling vision) |
| **EmbeddingGemma-2** (text encoder) | `google/embeddinggemma-2` | Full repo (`config.json`, `tokenizer.json`, `model.safetensors`) | `~1.5 GiB` | `~1.5 GiB` (direct) | Optional (`slipstone embed` / `--embed-model`) |

---

## 0a. NemoChonk-Nano-95B-A7B (`Mistral 5 Preview`, NVIDIA CUDA and Apple Metal 4)

`NemoChonk-Nano-95B-A7B` (`95.2B` total / `7B` active parameters, *Mistral 5 Ecosystem Open-Weight License*) loads directly from its sharded safetensors directory (`params.json` + `tekken.json` + `consolidated.safetensors.index.json` + shards, opened with `O_NOFOLLOW` fail-closed validation — use `hf download --local-dir` so files are regular files, not symlinks). Token embeddings (`262,144 × 3,072` BF16) stay on disk/OS page cache (`0` GPU VRAM), the non-routed spine quantizes in parallel on CPU to **MXFP8** (`~6.85 GiB`), and routed **MXFP4** experts (`3.1875 MiB` each) stream on demand through an auto-sized bounded GPU **Expert LRU Cache** (`2,003` resident slots on a 16 GB RTX 5070 Ti: `85.25 s` load, **`9.42 tok/s`** decode, **`7.47 tok/s`** prefill, `65.4%` VRAM LRU hit rate). Both NVIDIA CUDA PTX (20 kernels) and Apple Silicon Metal 4 MSL (20 kernels) pass full CPU-reference numerical parity (`< 5e-4`) and bit-exact GPU `snapshot()`/`rewind()` verification.

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir models/nemochonk-nano-95b

# Verify checkpoint metadata before loading
slipstone scan --strict models/nemochonk-nano-95b

# Serve on 16 GB NVIDIA CUDA or Apple Silicon Metal 4
slipstone serve \
  --model models/nemochonk-nano-95b \
  --ctx-size 4096 --prefix-slots 4
```

Optional NemoChonk flags (`run`, `serve`, `bench` across CUDA and Metal 4):
- `--expert-vram-mib <N>` (default `0` = auto-size from free VRAM / `recommendedMaxWorkingSetSize`): explicit MiB budget for the bounded GPU MXFP4 Expert LRU cache.
- `--no-mxfp8`: keeps non-routed spine projections in BF16 instead of MXFP8 (`~9.61 GiB` spine; useful on >=24 GB GPUs).
- `--mtp` and `--draft-len <0..=3>` (default off; `3` when `--mtp` is set): enables opt-in lossless Depth-3 MoE+SDSA MTP greedy verification (`mtp_layers.0`). Currently verifies drafts sequentially via `B = 1` trunk passes for 100% bit-exact greedy parity — single-token decode speedup awaits batched `B = K+1` verification in a future release, so leave `--mtp` off for maximum speed today.
- `--prefix-slots <N>` (default `4`), `--prefix-ram-mib <N>` (default `1024`), and `--public-system-cache` (`serve` only): scope-isolated RAM prefix snapshot cache (`X-Slipstone-Scope`, `X-Slipstone-Cache-Policy`).
- `--deterministic`: enables single-token `SamePath` deterministic execution (disables speculation, fixes default `seed = 0` when unspecified, emits `X-Slipstone-Deterministic: tier=family`).
- `--thinking-cap <N>` (`serve`, default `14336`, `0` = unlimited) and `--max-output-tokens <N>` (`serve`, default `4096`): requests that omit `reasoning_effort` default to `"high"` thinking in Mistral v15; pass `"reasoning_effort": "none"` (or raise `--max-output-tokens` / lower `--thinking-cap`) for short direct answers.
- `--scan-policy <off|warn|strict>`: runs `slipstone scan` on `params.json` before loading weights.

---

## 0. Qwen4-35B-A3B (NVIDIA CUDA and Apple Metal 4)

`Qwen4-35B-A3B` (`general.architecture = "qwen4exp"`) loads directly from multi-shard split GGUFs (`...-00001-of-00002.gguf`, automatically discovering sibling shards with `O_NOFOLLOW` fail-closed validation). The `20.48B`-parameter `blk.1` Per-Layer Embedding (PLE / Engram) table stays on disk/OS page cache and streams via positional host `pread` (`0` GPU VRAM). Both NVIDIA CUDA (`11.60 GiB` trunk / `12.05 GiB` `--mtp` at `ctx = 2048` on RTX 5070 Ti: `163.0–174.1 tok/s` bit-exact prefill, `91.1 tok/s` trunk / `105.8 tok/s` `--mtp` `d=1` decode at `96.9%` accept) and Apple Silicon Metal 4 (`11.72 GiB` trunk / `12.43 GiB` `--mtp` GPU buffers on Apple M6: `35.2–41.7 tok/s` bit-exact prefill, `32.0–32.2 tok/s` trunk / `30.6 tok/s` `--mtp` `d=1` with bit-exact quantized verification) are verified live on `UD-IQ2_XS` as well as against the `f64` CPU oracle on synthetic `TQ1_0` + `prism.hadamard explicit-post` + `SLIPENGR` overlay + `blk.4` MTP checkpoints.

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ2_XS/*" \
  --local-dir models/qwen4-35b-a3b

# Add --mtp on NVIDIA CUDA for +16% faster greedy decode (105.8 tok/s at d=1, +464 MiB VRAM);
# on Apple Silicon Metal 4, trunk-only is fastest (32.0-32.2 tok/s) and saves 722 MiB.
slipstone serve \
  --model models/qwen4-35b-a3b/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --ctx-size 8192 --prefix-slots 4
```

Optional Qwen4 flags (`run`, `serve`, `bench` across CUDA and Metal 4):
- `--mtp` and `--draft-len <0..=4>` (default `1` when `--mtp` is set): enables live bit-exact greedy speculative decoding via the embedded `blk.40` MTP layer (`+464 MiB` CUDA / `+722 MiB` Metal 4 at `ctx = 2048` on `UD-IQ2_XS`), automatically skipping MTP weight loading under `serve --deterministic` and falling back to single-token decode under `logprobs`, non-greedy sampling, or JSON Schema guidance.
- `--prefix-slots <N>` (default `4`), `--prefix-ram-mib <N>` (default `1024`), and `--public-system-cache` (`serve` only): scope-isolated in-RAM prefix snapshot cache (`X-Slipstone-Scope`, `X-Slipstone-Cache-Policy`, adapter-digest and `--deterministic` scope folding, post-generation full-turn snapshot upgrades).
- `--engram-overlay <file.slipengr>`: optional owner-only (`0700`/`0600`) `SLIPENGR` Sovereign Engram Overlay applying sparse additive row deltas to `blk.1` PLE embeddings (`<= 256 MiB`, fail-closed single-fd read).
- `--adapter-dir <dir>` and `--max-adapters <1..=64>` (`serve` only): per-request hot-swap QSA LoRA (`X-Slipstone-Adapter`, owner-only `0700` PEFT safetensors or GGUF LoRA, rank `1..=64`, physically zeroized on clear/drop).
- `--deterministic`: enables single-token `SamePath` deterministic execution (disables speculation, fixes default `seed = 0` when unspecified, emits `X-Slipstone-Deterministic: tier=family`).
- `--scan-policy <off|warn|strict>`: runs `slipstone scan` pre-flight metadata auditing before opening weights.

---

## 1. Ternary-Bonsai-2.5-27B & Loyal 6GB (NVIDIA CUDA and Apple Metal 4)

Both `Ternary-Bonsai-2.5-27B` (`PTQ1_0`, `prism.hadamard explicit`) and `Loyal 6GB` (`TQ1_0` ternary decoder + `Q2_K` embeddings + `Q3_K` LM head + `F16` `ssm_alpha`/`ssm_beta` + `prism.hadamard explicit-post`) load directly from GGUF on both NVIDIA CUDA and Apple Silicon Metal 4 with zero repack step and zero runtime patches. For Bonsai, download the `-mtp` build for speculative MTP decoding (non-MTP `qwen35` GGUFs such as `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` and `loyal-6gb.gguf` also load directly on both CUDA and Metal 4 with `--draft-len` clamped automatically to `0`):

```sh
hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF \
  Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --local-dir models

# Or Loyal 6GB (Apache-2.0, 5.74 GiB / 6.16 GB, SHA-256 fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079)
hf download LoyalAI/loyal-6gb loyal-6gb.gguf --local-dir models
```

Then serve Bonsai on CUDA or Apple Silicon Metal 4 (with native MTP speculation):

```sh
slipstone serve \
  --model models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --sample --sampled-draft --prefix-slots 4
```

(`--draft-len 7` and `--draft-adapt` are already on by default for Bonsai on both CUDA and Metal 4.)

Or serve **Loyal 6GB** on CUDA or Apple Silicon Metal 4 (matching its model-card `presence_penalty = 1.5` default; note that setting a non-zero `--presence-penalty` reads logits back for host-side penalty sampling instead of device-only argmax/top-k, and `--sample` applies Bonsai's default sampling profile including `min_p = 0.05` which `loyal-6gb.gguf` does not specify, so pass explicit per-request sampling fields or omit either flag as needed):

```sh
slipstone serve \
  --model models/loyal-6gb.gguf \
  --alias loyal-6gb \
  --sample --presence-penalty 1.5 --prefix-slots 4
```

Optional Bonsai / Loyal `serve` flags (CUDA and Metal 4):
- `--presence-penalty <f32>` (`-2.0..=2.0`, default `0.0`) sets a server-default `presence_penalty` for requests that omit `presence_penalty` (explicit per-request `presence_penalty: 0.0` still overrides it; non-zero penalties run on the host sampler rather than the device sampler).
- `--prefix-codec <none|lossless|balanced|compact>` compresses RAM and disk prefix snapshots with `.slipsnap` (`SinkState` + `KVTC`, `3.91x`–`4.29x` on long prefixes; `none` keeps raw uncompressed RAM snapshots).
- `--snapshot-dir <dir>` (and `--snapshot-dir-mib <N>`) persists `.slipsnap` prefix snapshots across restarts in an owner-only `0700` directory (`0600` atomic files, full-file GGUF SHA-256 bound, scope-isolated via `X-Slipstone-Scope`).
- `--public-system-cache` and `--prefix-timing-floor-ms <0..=60000>` enable `SafeKV` (`X-Slipstone-Cache-Policy: public-system-only`) and uniform TTFT floor padding (redacting client-visible `cached_tokens` to `0` while active).
- `--adapter-dir <dir>` (owner-only `0700`, PEFT safetensors and GGUF LoRA, rank `1..=64`) and `--max-adapters <1..=64>` enable per-request hot-swap LoRA via `X-Slipstone-Adapter`.
- `--deterministic` enables single-token `SamePath` batch-invariant prefill, disables speculation, fixes default `seed = 0`, and emits `X-Slipstone-Deterministic: tier=family` (incompatible with lossy `--prefix-codec balanced|compact`).
- `--scan-policy <off|warn|strict>` runs `slipstone scan` pre-flight metadata auditing before loading weights (`strict` blocks High/Critical; default `off`).
- `--tree-draft` (Metal 4 only, default off) enables `Twig` factorized token-level tree speculation over Gated DeltaNet (`0` extra GPU bytes); prefer `--tree-draft` for lower-acceptance reasoning and `T=1.0` sampled decode, and default linear `d=7` for high-acceptance boilerplate.

### Nanbeige4.3-3B (`22×2` Looped Transformer + `DFlash2` + `Q8_0` KV + LoRA)

```sh
hf download Nanbeige/Nanbeige4.3-3B-GGUF Nanbeige4.3-3B-Q4_K_M.gguf --local-dir models
hf download Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf --local-dir models

slipstone serve \
  --model models/Nanbeige4.3-3B-Q4_K_M.gguf \
  --draft-gguf models/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
  --kv-quant q8_0 --sampled-draft --prefix-slots 4 --max-sessions 16
```

Optional Nanbeige flags (`run`, `serve`, `bench` across both CUDA and Metal 4):
- `--kv-quant <f16|q8_0>` (default `f16`): per-32 symmetric `Q8_0` KV cache (`34 B / 32 elems`, `~47%` smaller KV cache; fits `65,536`-token context in `8.48 GiB` VRAM on 16 GB CUDA GPUs).
- `--sampled-draft`: enables full-vocabulary `f64` Leviathan/Chen sampled `DFlash2` speculative decoding (lossless with respect to the `f64` target distribution chain).
- `--early-loop-draft` (default off): opt-in zero-weight pipelined early-loop self-speculation (`arXiv:2612.25599`, `B = 2` Loop-1 verify + Loop-0 draft in one weight pass, compatible with `f16`/`q8_0` KV and hot-swap LoRA; intended for Loop-0 self-distilled 2-loop checkpoints with `> 65%` Loop-0->Loop-1 agreement, automatically disabled when `--draft-gguf`, `--deterministic`, `logprobs`, sampling, or JSON Schema guidance is active).
- `--adapter-dir <dir>` and `--max-adapters <1..=64>` (`serve` only): per-request hot-swap PEFT/GGUF LoRA (`X-Slipstone-Adapter`) with strict prefix-cache isolation and automatic `DFlash2` disable while active.

---

## 2. Inkling 2 Mini (Apple Metal 4 and NVIDIA CUDA)

Inkling 2 Mini requires a one-time CPU repack (`slipstone repack`) that converts the published NVFP4/MXFP8 safetensors into slipstone's checkpoint layout (`q3` experts and `q8` attention by default, which works on both Metal 4 and CUDA).

> **Important:** `slipstone repack` refuses symbolic links. Always pass `--local-dir` to `hf download` (which writes regular files rather than symlinks into the HF cache). Plan for **~31 GiB free disk space** during repack (`18.8 GiB` download + `~12 GiB` repacked output); you can delete `models/inkling-hf` after repack finishes.

```sh
hf download thinkingmachines/Inkling-2-Mini --local-dir models/inkling-hf
slipstone repack --hf models/inkling-hf --out models/inkling
```

A finished `models/inkling` checkpoint directory contains:
- `globals.safetensors` (~1.4 GiB)
- `layer-00.safetensors` through `layer-23.safetensors` (~423–428 MiB each)
- `config.json`, `generation_config.json`, `tokenizer.json`, `blackwell_manifest.json`

Optional repack flags:
- `--attn-quant bf16` keeps BF16 attention projections (CUDA only; Metal 4 requires the default `q8`).
- `--src <ollama-manifest-or-blob>` repacks from an existing local Ollama store of the NVFP4 release instead of `--hf`.
- `--upgrade-from <old-dir>` reuses unchanged files when upgrading an older checkpoint.
- `--out` must not already exist; repack stages into a hidden sibling directory and renames atomically only on success.

---

## 3. Optional speculative drafters and vision tower (Inkling 2 Mini)

Drafters preserve exact greedy output while increasing decode speed. Vision (`--mmproj`) enables inline PNG and JPEG `data:` URLs on `/v1/chat/completions` and `/v1/responses`.

### CUDA drafter (`dspark`)

```sh
hf download unsloth/Inkling-2-Mini-GGUF \
  dspark-Inkling-2-Mini-Q8_0.gguf \
  --local-dir models
```

Serve on a 16 GB CUDA GPU:

```sh
slipstone serve \
  --model models/inkling \
  --ctx-size 196608 \
  --draft-gguf models/dspark-Inkling-2-Mini-Q8_0.gguf
```

slipstone expects the mainline `dspark` layout (containing `markov_w2.weight`) and fails closed with the missing tensor name if given a different format.

### Apple Metal 4 drafter (`DFlash2`)

```sh
hf download grant-ai/Inkling-2-Mini-EXL3 \
  --include "dflash2/*" \
  --local-dir models/inkling-dflash2
```

Verify the folder contains `config.json`, `model.safetensors`, and `df2-vocab-32k.u32`, then serve:

```sh
slipstone serve \
  --model models/inkling \
  --ctx-size 1048576 \
  --dflash2-dir models/inkling-dflash2/dflash2 \
  --dflash2-softcap 30.0 \
  --draft-len auto
```

(`--ctx-size 1048576` is verified on 32 GiB unified memory; omit it to use the `262144` default on smaller machines.)

### Vision tower (`--mmproj`, CUDA and Metal 4)

```sh
hf download unsloth/Inkling-2-Mini-GGUF \
  mmproj-BF16.gguf \
  --local-dir models
```

Pass `--mmproj models/mmproj-BF16.gguf` alongside `slipstone serve --model models/inkling ...`. On CUDA, the vision tower weights stay in host RAM and stream on demand so they do not crowd VRAM.

---

## 4. EmbeddingGemma-2 (NVIDIA CUDA, Apple Metal, and CPU SIMD)

`EmbeddingGemma-2` loads directly from the upstream Hugging Face `safetensors` directory (no repack step, `O_NOFOLLOW` fail-closed reader — always use `hf download --local-dir` so weights are regular files rather than HF cache symlinks). The `256 MiB` token embedding table stays in host RAM while `~265 MiB` of active BF16 transformer/PLE/projection weights upload to GPU, plus lazy GPU activation scratch sized to the longest sequence seen (`~0.7 GiB` at `8K` tokens, up to `~3.1 GiB` at `32K` tokens). For tight 16 GB co-hosting alongside Bonsai at `262K` ctx, either cap `--embed-max-tokens` (e.g. `2048`–`4096`) or pass `--embed-device cpu` (`0 MiB` GPU VRAM, noting that very long CPU batches share the single FIFO worker).

```sh
hf download google/embeddinggemma-2 --local-dir models/embeddinggemma-2
```

Run single-shot embeddings via CLI (`--device auto` prefers CUDA PTX on Linux or Metal 4 MSL on macOS and falls back to runtime-dispatched CPU SIMD):

```sh
slipstone embed \
  --model models/embeddinggemma-2 \
  --dimensions 256 \
  --input "task: search result | query: pure Rust GPU inference engine" \
  --input "title: none | text: slipstone is a standalone pure-Rust GPU inference engine for CUDA and Metal 4."
```

Serve `POST /v1/embeddings` standalone:

```sh
slipstone serve --embed-model models/embeddinggemma-2 --bind 127.0.0.1:8080
```

Or co-host `/v1/embeddings` alongside a generation model on the same server and port (pass `--embed-device cpu` to keep `0 MiB` GPU overhead when VRAM is tight):

```sh
slipstone serve \
  --model models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --ctx-size 32768 \
  --embed-model models/embeddinggemma-2 \
  --embed-device cuda
```

---

## Model licenses

Model weights carry their own upstream licenses (Apache-2.0 for Qwen4-35B-A3B, Apache-2.0 for Bonsai-2.5-27B, Apache-2.0 for Loyal 6GB, Apache-2.0 for Nanbeige4.3-3B and its DFlash2 drafter, Inkling 2 Mini with Thinking Machines' Model Acceptable Use Policy, Apache-2.0 for dspark and DFlash2, and Apache-2.0 for EmbeddingGemma-2). See [NOTICE](../NOTICE) for full attributions.
