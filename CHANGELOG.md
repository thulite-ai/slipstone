# Changelog

All notable changes to **slipstone** are documented in this file.

## [Unreleased]

### Added
- **`.slipsnap` (`SLIPSNP1`) compressed prefix snapshots with `SinkState` + `KVTC` (`snapshot`, `gdn::bonsai_metal`, `gdn::bonsai_serve`, `inkling2::serve`):**
  - Added a zero-dependency, `#![forbid(unsafe_code)]`, fail-closed `.slipsnap` (`SLIPSNP1`) snapshot codec combining **`SinkState`** adaptive low-rank SVD (`f64` deterministic normalized HMT subspace iteration + exact cyclic Jacobi eigendecomposition, `f32` singular values + `f16` unit vectors with `f32`-scaled per-row `INT8` fallback) on Gated DeltaNet recurrent states with **`KVTC`** (ICLR 2026) transform coding (exact 4-sink + 32-recent `Q4_0` protection, outlier-aware strided PCA basis, K/V-asymmetric basis-aware 1D DP optimal bit allocation over Max-Lloyd distortion constants, bit-packing, and pure-Rust fail-closed LZ entropy coding) across multi-threaded encode and decode.
  - Hardened the 168-byte `SLIPSNP1` header + 32-byte full-file SHA-256 footer with canonical GGUF `model_fingerprint_sha256` (shared across Metal and CUDA), layout tuple validation, domain-separated `prefix_tokens_sha256` (`SHA-256("SLIPSNP1-TOK\0" || le_u32(pos) || tokens)`), opaque 32-byte `scope_digest`, zero raw prompt text, strict pre-allocation ceilings, and `0600` atomic symlink-safe `--snapshot-dir` persistence with LRU `--snapshot-dir-mib` eviction.
  - Wired `--prefix-codec <none|lossless|balanced|compact>`, `--snapshot-dir <dir>`, and `--snapshot-dir-mib <N>` on both Bonsai Metal and CUDA `serve`, optional `X-Slipstone-Scope: <64-hex>` HTTP header isolating live GPU continuation, RAM prefix cache, disk `.slipsnap` hydration, and `/v1/responses` `previous_response_id` sessions, and `"snapshot_cache"` telemetry in `GET /v1/stats`.
  - Verified on real Ternary-Bonsai-2.5-27B on Apple M6 (`pos = 5,932`, `35.1 s` cold prefill, `260.44 MiB` uncompressed): `Lossless` restored bit-exact (`logit_cos = 1.000000`, `244.26 MiB`, `620 ms` decode), `Balanced` compressed **`4.02×`** (`64.76 MiB`: `5.37×` GDN with `1,202/2,304` heads low-rank avg `15.4/128`, `3.40×` KVTC over `Q4_0`, `482 ms` decode / `73×` faster than cold prefill, `logit_cos = 0.9925`, exact needle recall), and `Compact` compressed **`4.59×`** (`56.79 MiB`: `6.07×` GDN, `3.99×` KVTC over `Q4_0`, `389 ms` decode / `90×` faster than cold prefill, `logit_cos = 0.9876`, exact needle recall).

### Performance
- **Fused compressed-domain `Q4_0` GQA & Metal 4 Dual Neural Accelerator Flash-SDPA (`gdn::msl`, `gdn::metal`):**
  - Added `bonsai_gqa_q4_grouped` (`B = 1` decode: GQA-grouped `TK = 16` compressed `Q4_0` staging with in-register INT4 nibble unpacking and zero-barrier `simd_sum`, cutting KV load `6×` on Bonsai's group-6 geometry and barriers `8×` per threadgroup on full tiles), `bonsai_gqa_q4_flash_b` (`B = 1..=32` exact-FP32 MSL 3.2 compressed-domain Flash-SDPA with causal tile early exit), and `bonsai_gqa_q4_mpp_b` (`B = 2..=32` Metal 4 `mpp::tensor_ops::matmul2d` Flash-SDPA with overflow-safe `1/8`-scaled FP16 K/V tiles, `relaxed_precision = false`, FP32 softmax/accumulation, and 2×2 simdgroup splitting over `head_dim = 256` in `29.4 KiB` SRAM); widened split-K boundary products to 64-bit across all five GQA kernels.
  - Measured on Apple M6 (32 GiB, 64K ctx, `Q4_0` KV): 16K needle prefill jumped from `36.0 tok/s` (`459.0 s`) to **`158.3 tok/s` (`104.2 s`, `4.40×` faster)** and 4K needle prefill from `85.5 tok/s` (`47.7 s`) to **`167.2 tok/s` (`24.4 s`, `1.96×` faster)** with `2/2` needle recall, `64/64` greedy MTP parity (`55.70 tok/s` on 64K `slipstone bench`), and zero extra GPU memory.

## [0.3.0] - 2026-12-14

### Added
- **Release notes automation (`.github/workflows/release.yml`):** Tag-triggered releases extract the matching `CHANGELOG.md` section into GitHub Release notes alongside the Linux x86_64 and macOS arm64 archives and `SHA256SUMS`.
- **Native Apple Silicon Metal 4 engine for Ternary-Bonsai-2.5-27B (`BonsaiMetalEngine`, `BonsaiMetalServeModel`):**
  - Expanded `gdn::msl` / `gdn::metal` with zero-divergence simdgroup-split Metal 4 Neural Accelerator (`mpp::tensor_ops::matmul2d`) `PTQ1_0` (`mpp8` `BN=64`, `mpp32`) and `Q4_0` GEMM/SwiGLU kernels (`B=1..=32`) with automatic MSL 3.2 `simdgroup_half8x8` fallback, bandwidth-saturated `q4_0_gemv` / `q4_0_gemv_swiglu`, fused `ptq1_0_gemv_swiglu` and `bonsai_residual_rmsnorm`, register-resident single-pass `gdn_step` / `gdn_step_b`, double-buffered split-K `Q4_0` GQA (`bonsai_gqa_q4_splitk`), `f64`-precomputed RoPE cos/sin, batched deterministic 2-stage `bonsai_argmax`, and exact 2-stage `bonsai_top_k` + `bonsai_draft_topk_sample_chain`.
  - Native `blk.64` `Q4_0` MTP speculative decoding on Metal 4 with compact 32K-row unified-memory `DraftHead`, GPU-chained drafting + `B = 1 + k` MPP verification in a single `CommandBatch`, ping-pong GDN recurrent state rollback, MTP KV prefix snapshot/restore, calibrated adaptive `MetalDraftPolicy`, and Leviathan/Chen sampled verification (`--sampled-draft`) using an exact 24-bit integer CDF proposal that preserves the batched verifier's target distribution.
  - Full 64-layer hybrid Gated DeltaNet + Output-Gated Full Attention + `PTQ1_0` ternary + `FWHT_1024` Hadamard forward pass, system/conversation-boundary prefix snapshots + live continuation, cancellable `B = 32` prefill, sampling/JSON Schema guidance with tool-call escape, token-ID control framing, `--max-sessions` session resume, and `GET /v1/stats` speculative telemetry.
  - Wired `slipstone run`, `slipstone bench`, and `slipstone serve` for Bonsai `.gguf` files directly on macOS arm64 (`crates/cli/src/metal/bonsai.rs`), measured at 64K ctx on Apple M6 at `50.18 tok/s` greedy MTP (`6.58 tok/rd`, `79.70%` accept, `3.06×` over `16.38 tok/s` plain, `123/123` empirical greedy parity) and `44.59 tok/s` Leviathan/Chen sampled MTP (`5.77 tok/rd`, `69.54%` accept, `2.72×` at `temperature=1.0`) in `7.36 GiB` GPU buffers (`7.04 GiB` under `--no-mtp`), and on the 12-prompt sampled public HTTP suite (`benchmarks/results/slipstone-bonsai-metal-{mtp,plain}-sampled.json`) at `30.30 tok/s` median MTP vs `16.29 tok/s` plain (`1.86×`, `110.14×` system-prompt prefix-cache TTFT speedup, `2/2` needles to 16K, `7.82–7.96 GiB` `phys_footprint`).
- **CUDA GPU VRAM reporting in `GET /v1/stats`:** `memory.vram_used_bytes` and `memory.vram_total_bytes` via `cuMemGetInfo_v2` on Bonsai CUDA servers.

### Fixed
- **Metal guided JSON & tool calls:** Fixed double `AnswerGuide` advancement on Metal, aligned tool-call escape before schema masking with CUDA, excluded non-EOS special/control tokens from schema guidance on both Metal and CUDA, rewound MTP accepted chunks immediately on `<think>`/`</think>` mode transitions, unified `\n</think>` thinking-cap injection and ceiling reservation, and matched `SlotWrap` gating.
- **Metal prefill cancellation, snapshot safety & sampling numerics:** Replaced empty-chunk prefill disconnect polling with a dedicated `StreamSinkEvent::Poll` signal and excluded zero-token cancelled prefills from generation latency stats so `usage.output_tokens`, `/v1/stats`, and `store: true` session persistence stay exact; validated snapshot model metadata, payload byte lengths, and MTP presence before uploading in `restore_prefix` (keeping the engine dirty on partial upload faults and rejecting dirty snapshots or stale `read_logits_row` reads); protected same-turn system-prompt prefix snapshots from self-eviction when saving conversation boundaries under tight `--prefix-ram-mib` budgets; fixed exact 24-bit integer CDF sampling in `bonsai_draft_topk_sample_chain`, `NaN`/`+INF` handling and `f64` `min_p` margins in top-k/sampling, and Apple 10+ / SIMD width / max-thread checks at Metal pipeline compile; skipped loading `blk.64` MTP weights/KV under `--no-mtp`.
- **Plain-reply wrapping & session hygiene:** Emitted `--plain-reply` `SlotWrap::finish` closing bytes via `StreamSinkEvent::WrapBytes` so synthetic framing never inflates `usage.output_tokens` or writes after cancellation, and disqualified wrapped turns (including immediate-EOS empty wraps) explicitly from `--max-sessions` storage; rejected non-object JSON tool `arguments`, unconsumed XML `<function>`/`<parameter>` fragments, and truncated Qwen `<tool_call>` frames from executing or persisting in sessions.
- **Metal GQA synchronization & GPU input validation:** Double-buffered `sm_dot` in `bonsai_gqa_q4_splitk` to eliminate a threadgroup read/write hazard across split positions; hardened GGUF header/alignment/range checks (`gdn::ptq1`), exact tensor dimension verification at Metal load, and buffer bounds checks across all `encode_*` Metal wrappers; guarded `read_argmax` against all-NaN `u32::MAX`.
- **Serving & tokenizer hardening:** Truncated Qwen `<tool_call>` / `<function>` / `<parameter>` frames no longer become executable tool calls; duplicate tool outputs on the same session branch return HTTP 400; `store: true` refuses if OS CSPRNG fails instead of falling back to `RandomState`; `/v1/stats` speculative counters accumulate monotonic deltas across engine resets; parallel BPE falls back inline if a worker unwinds and avoids artificial 4 KiB splits; shutdown signal installation preserves prior handlers and rolls back partial failures.

## [0.2.3] - 2026-12-14

### Added
- **Live operational telemetry (`GET /v1/stats`):** Lock-free snapshot of server version, uptime, queue state and cumulative counters, active sessions, prompt/cached/generated token totals and cache-hit ratio, mean TTFT and decode tok/s, speculative acceptance stats across CUDA (Inkling 2 + Bonsai 2.5) and Metal 4, and live process memory (`rss_bytes` via `/proc/self/status` on Linux; `rss_bytes` + `phys_footprint_bytes` via `proc_pid_rusage` on macOS). Protected by `Authorization: Bearer` when `--api-key` / `SLIPSTONE_API_KEY` is set.
- **Opt-in token-ID session resume (`--max-sessions <0..=256>`):** Bounded in-memory LRU session store on `/v1/responses` (`"store": true`, `"previous_response_id"`) across both Inkling 2 Mini and Ternary-Bonsai-2.5-27B, resuming follow-up turns directly from exact emitted token IDs with zero re-tokenization (default `0`, stateless).
- **Token-ID control framing & parallel cut-point BPE (Inkling 2 & Bonsai 2.5):**
  - Cut-point parallel Byte-Level BPE in `slipstone-text` (with static NFA soundness verifier) and `gdn::bonsai_tok`, matching sequential tokenization bit-for-bit while accelerating long-prompt encoding.
  - Reasoning and tool-call frame transitions (`Inkling2Parser::add_token`, `Qwen35Parser::add_token`) driven strictly by real special token IDs (`is_special_id`) rather than plain substring scanning, preventing untrusted text from spoofing tool calls or closing thinking prematurely.
- **Metal 4 GDN & Ternary-Bonsai kernel suite (`gdn::msl`, `gdn::metal`):** 11 exact-FP32 Metal 4 MSL kernels (`gdn_conv_silu`, `gdn_qk_l2norm`, `gdn_step`, `gdn_norm_gate`, `gated_q_split_norm_rope`, `moe_router_topk_softmax`, tiled 32-row/TG `ptq1_0_gemv`, `q4_0_gemv`, `fwht_1024_hadamard`, `bonsai_rmsnorm`, `bonsai_swiglu`) with safe `#![forbid(unsafe_code)]` Rust wrappers verified against `f64` oracles on Apple Silicon.

### Changed
- Removed the hardcoded version number from the hero and architecture README artwork so release bumps no longer leave stale header badges (measured benchmark cards retain their `0.2.1` provenance).
- Skipped Metal GPU dispatch tests in `gdn::metal::tests::` on GPU-less macOS CI runners (while keeping host MSL source checks running).

## [0.2.2] - 2026-12-14

### Added
- Tag-triggered GitHub Release workflow (`.github/workflows/release.yml`) packaging Linux x86_64 (`ubuntu-22.04` glibc 2.35+) and macOS arm64 archives with required `NOTICE` licenses and `SHA256SUMS`.
- Self-cleaning CPU smoke script (`scripts/smoke.sh`), runnable zero-dependency API examples (`examples/`), deployment templates (`contrib/` + `docs/deploy.md`), newcomer documentation (`docs/models.md`, `docs/hardware.md`, `docs/api.md`, `docs/troubleshooting.md`, `docs/benchmarks.md`, `benchmarks/README.md`), and GitHub bug-report and PR templates.
- Parser regression tests covering documented `slipstone serve` command lines and CLI help accuracy.

### Changed
- Reorganized `README.md` into a newcomer path (install, GPU-free smoke test, hardware sizing, model quickstart, API examples, and doc map).
- Fixed `slipstone help serve` to remove the non-existent `--reasoning-effort` CLI flag, document Metal flags (`--dflash2-softcap`, `--draft`, `--max-rows`), document the 16-to-512-byte `--api-key` rule, and clarify `--sample`; added `SLIPSTONE_CUDA_DRIVER` to `slipstone help doctor` and usage output to Metal `serve` parse errors.
- Added troubleshooting pointers to `slipstone doctor` failure rows and `not ready` output.
- Hardened `.github/workflows/ci.yml` with commit-SHA-pinned `actions/checkout` and `cargo fmt` + `leak-scan` checks on macOS.
- From PR `#1`: toolchain and doctor docs notes, clearer `inkling2` file map, `--queue-timeout-s` full range (`1 to 3600`) in help, quiet exit `0` on `slipstone trace inspect | head` broken pipe, and rustdoc link fixes.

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
