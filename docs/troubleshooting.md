# Troubleshooting

Most environment issues show up directly in `slipstone doctor`. Run it first and match any row marked `**no**` below.

---

## `slipstone doctor` issues

### `doctor` exits `1` (`not ready`) on a laptop with no supported GPU
This is expected when no NVIDIA `sm_80+` GPU or Apple Metal 4 device is present. You can still build slipstone and run the CPU-only tracer (`sh scripts/smoke.sh ./target/release/slipstone` or `slipstone trace ...`).

### `loader variables: LD_LIBRARY_PATH set` (or `LD_PRELOAD` / `LD_AUDIT`)
slipstone's hardened CUDA loader refuses to open `libcuda.so.1` while dynamic-linker override variables are set (see [SECURITY.md](../SECURITY.md)). Unset them for the command:

```sh
env -u LD_LIBRARY_PATH -u LD_PRELOAD -u LD_AUDIT slipstone doctor
```

### `driver library: .../libcuda.so.1 (searched): No such file or directory`
Without an override, slipstone checks these paths in order and stops at the first existing file:
1. `/usr/lib/libcuda.so.1` (Arch)
2. `/usr/lib/x86_64-linux-gnu/libcuda.so.1` (Debian, Ubuntu)
3. `/usr/lib64/libcuda.so.1` (Fedora, RHEL)
4. `/usr/lib/aarch64-linux-gnu/libcuda.so.1` (Arm64 Ubuntu)
5. `/usr/lib/wsl/lib/libcuda.so.1` (WSL 2)
6. `/run/opengl-driver/lib/libcuda.so.1` (NixOS)

If your driver lives elsewhere, pass `--cuda-driver /abs/path/to/libcuda.so.1` to `doctor` or set `SLIPSTONE_CUDA_DRIVER=/abs/path/to/libcuda.so.1` for `serve`/`run`/`bench`.

### `driver library` refused as writable by group or others (`mode & 0o022`)
The loader refuses `libcuda.so.1` if the file or any ancestor directory is group- or world-writable. Check permissions along the path (`namei -l /path/to/libcuda.so.1`) and fix ownership/permissions rather than bypassing the check.

### `driver CUDA version: ... (PTX 7.8 needs 11.8 or newer)`
Update your NVIDIA driver to one supporting CUDA 11.8 or newer.

### `GPU 0: ..., compute capability X.Y (8.0 or newer)`
slipstone's PTX kernels target `sm_80` (NVIDIA Ampere RTX 30-series / A100 and newer). Older Turing/Volta/Pascal GPUs are not supported.

### `GPU family: Apple ..., Metal 3 (Metal 4 needed)`
Inkling's Metal backend requires Metal 4 (supported Apple Silicon + macOS with Metal 4). Bonsai's Metal backend enables Metal 4 MPP matrix-unit kernels on Apple 10+ / Metal 4 GPUs (M5/M6+) and falls back to MSL 3.2 `simdgroup_half8x8` on earlier Apple Silicon GPUs (pre-M5 hardware has not yet been continuously benchmarked).

---

## Download and build issues

### macOS says `"slipstone" cannot be opened` / Gatekeeper quarantine
When running a downloaded release archive on macOS, clear the quarantine attribute after verifying `SHA256SUMS`:

```sh
xattr -dr com.apple.quarantine ./slipstone
```

### `rustup` downloads a toolchain or fails offline
`rust-toolchain.toml` pins the exact Rust version used by CI (MSRV in `Cargo.toml` is `1.96`). For local builds you only need `cargo build --release`; `scripts/build-release.sh` additionally requires `strings` (`binutils` on Linux, Command Line Tools on macOS) to verify no home paths are embedded.

---

## `slipstone repack` issues

### `repack` refuses symbolic links
`hf download` without `--local-dir` (or older cache setups) can produce symlinks into `~/.cache/huggingface/hub`. Re-download with `--local-dir`:

```sh
hf download thinkingmachines/Inkling-2-Mini --local-dir models/inkling-hf
```

### `repack` says `--out` already exists
`slipstone repack` never writes into an existing output directory. Remove the old directory or choose a fresh `--out` path (or pass `--upgrade-from <old-dir>` with a new `--out`).

### `--model ...: no globals.safetensors here`
You pointed `serve`/`run` at the raw Hugging Face folder instead of the repacked checkpoint. Run `slipstone repack --hf models/inkling-hf --out models/inkling` first, then pass `--model models/inkling`.

---

## `slipstone serve`, `check`, and API issues

### Out of memory starting Inkling 2 Mini on a 16 GB CUDA GPU
`slipstone serve` defaults to `--ctx-size 262144`. On a 16 GB GPU, pass `--ctx-size 196608` (measured at `15,376 MiB` peak VRAM with `dspark`), or `--ctx-size 131072` if another process shares the GPU. See [docs/hardware.md](hardware.md).

### `--api-key` or `SLIPSTONE_API_KEY` rejected
Keys must be **16 to 512 bytes of printable ASCII with no spaces**. A set-but-empty `SLIPSTONE_API_KEY=""` is refused rather than treated as unset.

### Non-loopback `--bind` refused
Binding outside `127.0.0.1` / `[::1]` requires both `--allow-remote` and an API key (`--api-key` or `SLIPSTONE_API_KEY`). Prefer keeping slipstone on `127.0.0.1:8080` behind TLS ([docs/deploy.md](deploy.md)).

### `slipstone check` fails with `401`
`slipstone check` expects an unauthenticated local Inkling server (start `serve` without `--api-key` and with `SLIPSTONE_API_KEY` unset when running `check`).

### `404 model_not_found` from an OpenAI client
Set `"model"` to the exact alias returned by `GET /v1/models` (`bonsai-2.5-27b` or `inkling-2-mini` by default).

### `400 bad_request` on `/v1/responses` (`stream: only true`, `store: only false`, or unknown field)
`/v1/responses` enforces a strict 21-field allowlist and requires `stream: true`, `max_output_tokens`, and an explicit boolean `store` (`false`, or `true` only when the server starts with `--max-sessions <1..=256>`). On Metal `--mmproj`, requests that combine inline images with `store: true` or `previous_response_id` are also rejected with `400`. See [docs/api.md](api.md) and [examples/responses.sh](../examples/responses.sh), or use `/v1/chat/completions` for non-streaming / general OpenAI clients.

### `--snapshot-dir` refused at startup (`0700`, symlink, or non-owner)
`--snapshot-dir` requires a regular directory owned by the server UID with no group/other permissions (`mode & 0o077 == 0`) and refuses symlinks. Create or fix it with `install -d -m 700 /path/to/snaps` (or `chmod 700 /path/to/snaps`).

### `501 scope_unsupported` when sending `X-Slipstone-Scope`
Scope-isolated prefix caching and session partitioning are implemented on Ternary-Bonsai-2.5-27B (CUDA and Metal 4). Non-zero `X-Slipstone-Scope` headers fail closed with `501 scope_unsupported` on Inkling 2 Mini servers so scopes are never silently merged.

### `x402` startup refusal, `402 payment_required`, `502 x402_facilitator_error`, or `503 x402_verify_busy`
- `--x402-facilitator` accepts loopback URLs only (`http://127.0.0.1:<port>[/base]` or `http://[::1]:<port>[/base]`; put a local loopback TLS proxy in front of remote facilitators).
- `--x402-max-timeout-s` must be at least `queue_timeout + verify_timeout + settle_timeout + 10s` so payment authorizations do not expire while queued.
- `402` indicates a missing, malformed, out-of-window, replayed, or rejected `PAYMENT-SIGNATURE` header (decode `PAYMENT-REQUIRED` for the exact requirement).
- `502 x402_facilitator_error` means the local facilitator was unreachable, timed out, or returned a malformed/mismatched response; `503 x402_verify_busy` (`Retry-After: 1`) means all 16 concurrent `/verify` slots or 128 in-flight payment reservations are saturated. See [docs/api.md](api.md).

### `--scan-policy strict` refuses to load a model
Pre-flight scanning detected at least one High or Critical finding (or failed to parse a container/template). Run `slipstone scan --json <path>` to inspect every finding and rule ID, or pass `--expect-template-sha256 <64-hex>` to verify chat-template integrity explicitly.

### `--adapter-dir` refused at startup, `404 adapter_not_found`, or `400 bad_adapter`
- `--adapter-dir` enforces owner-only `0700` permissions (`mode & 0o077 == 0`) and refuses symlinks (`install -d -m 700 /path/to/adapters`).
- `404 adapter_not_found` means the requested `X-Slipstone-Adapter` name or 64-hex digest was not found in `--adapter-dir` (restart or wait for refresh if newly added).
- `400 bad_adapter` means the adapter failed validation (rank outside `1..=64`, non-finite weights, unsupported PEFT options such as Activated LoRA `aLoRA`, `use_dora`, `fan_in_fan_out`, non-`none` `bias`, `rank_pattern`/`alpha_pattern`, `modules_to_save`, duplicate JSON keys, or unrecognized/`mtp`/`visual` tensors). Combining `X-Slipstone-Cache-Policy: public-system-only` with `X-Slipstone-Adapter` also returns `400`.

### `403 public_system_cache_disabled` or `501 *_unsupported`
- `403 public_system_cache_disabled`: start Bonsai `serve` with `--public-system-cache` to opt into `X-Slipstone-Cache-Policy: public-system-only`.
- `501 cache_policy_unsupported` / `adapter_unsupported` / `scope_unsupported`: these features are implemented on Ternary-Bonsai-2.5-27B (CUDA and Metal 4) and fail closed on Inkling 2 Mini servers (`logprobs: true` is supported on both Bonsai and Inkling 2 Mini on CUDA & Metal 4).

### `--deterministic` refused at startup
`--deterministic` (`SamePath`) is supported on Ternary-Bonsai-2.5-27B (CUDA and Metal 4) and refused at startup on Inkling 2 Mini or when combined with lossy `--prefix-codec balanced` or `compact` (use `none` or `lossless`).

### Collecting a safe bug report
Run `slipstone doctor --out doctor.json` and review `doctor.json` before attaching it to an issue. Never include `SLIPSTONE_API_KEY`, private prompts, or local credentials.
