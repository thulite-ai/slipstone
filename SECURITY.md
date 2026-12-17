# Security

## Reporting a problem

Email contact@thulite.ca with "SECURITY" in the subject. Please don't open a
public issue for something that could hurt people running slipstone. Tell us
what you found, how to reproduce it, and what version or commit you used.
We'll answer within a week and keep you posted until it's fixed.

Only the latest release gets fixes.

## What slipstone defends, and what it doesn't

- **The server is plain HTTP.** `slipstone serve` listens on 127.0.0.1 unless
  you pass `--allow-remote`, and it refuses to listen on any address other
  than loopback without an API key. With `--api-key` (or
  `SLIPSTONE_API_KEY`, 16 to 512 bytes of printable ASCII without spaces)
  every route but `/health` needs `Authorization: Bearer <key>`, compared in
  time that doesn't depend on where a wrong key differs. A
  `SLIPSTONE_API_KEY` that is set but empty, shorter than 16 bytes, not
  Unicode or not printable ASCII stops the server from starting; it is never
  read as unset. There is no TLS. If anything off your own machine can reach
  the port, put a TLS proxy in front of it (see [docs/deploy.md](docs/deploy.md)
  and [contrib/Caddyfile](contrib/Caddyfile)).
- **Requests are authenticated before their bodies are read.** Each
  connection gets its own thread, at most 64 at once globally and at most 8
  pre-head connections per non-loopback peer IP (IPv6 peers are bucketed by
  `/64`; more get `503` without being read). Loopback peers are exempt from
  the per-peer pre-auth cap so local clients, loopback TLS proxies, and the
  Metal front's loopback hop share the full 64-slot pool; a reverse proxy in
  front must enforce per-client connection limits itself. The request head
  (at most 16 KiB) must arrive within 10 seconds (5 seconds when an API key
  is configured) in all, not per byte; its route and key are checked on the
  head, a valid bearer key is never locked out, and a missing or wrong key
  gets `401` (or `429` after 8 failed attempts from one peer IP or IPv6
  `/64` within 60 seconds) without the server waiting for its body or holding
  more of it than arrived inside the 16 KiB head read. A body must then
  arrive within 120 seconds, its buffer grows only as bytes arrive, JSON
  trees are bounded to 131,072 values, and at most 8 request bodies are
  parsed concurrently. The Metal vision front (`--mmproj`) applies the same
  head-first key check, per-peer pre-auth cap, failed-auth rate limit,
  deadlines, JSON parse bounds, image-count/row caps, and process-wide
  decoded-image byte cap.
- **Single-tenant caches and sessions (with opt-in `X-Slipstone-Scope`).**
  `slipstone serve` is designed as a single-tenant inference server (one
  operator key). Warm KV/SSM prefix caches, the Metal decoded-image byte
  cache, and opt-in `--max-sessions` in-memory `/v1/responses` token-ID
  sessions (disabled by default at `0`, IDs drawn from the OS CSPRNG) are
  scoped to the server instance; do not share a single `slipstone serve`
  instance across mutually untrusted tenants whose prompt prefixes, sessions,
  or image presence must remain hidden from one another. When opt-in
  `--soft-reset-watermark` / `--soft-reset-keep-tail` rollover is enabled
  (off by default), resumed `/v1/responses` sessions that cross the watermark
  discard older turns past the verified immutable system/BOS/effort prefix
  (failing closed if that boundary cannot be verified, and never severing
  active or delayed tool-call/output pairs); operators who require full
  untruncated session history should leave rollover disabled (`0`). On Bonsai, the
  optional `X-Slipstone-Scope: <64-hex>` header isolates live GPU
  continuation, RAM/disk `.slipsnap` prefix hydration, and `/v1/responses`
  sessions by exact scope digest (Inkling 2 fails closed with `501`).
- **`.slipsnap` disk snapshots are untrusted input.** Opt-in `--snapshot-dir`
  enforces an owner-only (`0700`) directory preflight, reads with `O_NOFOLLOW`
  + `fstat` pre-allocation bounds, validates the 168-byte `SLIPSNP1` header,
  full-file GGUF Merkle-SHA-256 fingerprint, layout tuple, codec profile,
  token-ID SHA-256, `scope_digest`, and 32-byte full-file SHA-256 footer
  before hydrating, and writes atomically with `0600` permissions + `fsync`.
- **Optional `x402` v2 payment middleware (`--x402-*`).** Strictly off by
  default. When enabled, the facilitator URL is restricted to exact loopback
  literals (`127.0.0.1` or `[::1]`, port `1..=65535`, no DNS, no redirects, no
  remote plaintext hops; run on a single-tenant host or bind a root-owned port
  `< 1024` on default Linux). Incoming `PAYMENT-SIGNATURE` headers enforce
  canonical RFC 4648 base64, depth `<= 8`, zero duplicate JSON keys, mandatory
  exact EIP-712 `accepted.extra.{name, version}`, Permit2/approval/prepaid
  refusal, wall-clock `validAfter`/`validBefore` checks, zero logging or echo
  of raw payment authority or facilitator diagnostics, a bounded 16-way
  `/verify` gate (`503 x402_verify_busy`), and a split-capacity atomic
  dual-key replay ledger (`128` in-flight, `4,096` terminal evicting `Settled`
  before `Ambiguous`).
- **One active generation with a bounded FIFO queue.** One request runs on
  the GPU at a time; waiting requests queue in FIFO order up to
  `--max-queue` (default 8, maximum 32; `--max-queue 0` restores immediate
  `503 busy`). Requests beyond the queue cap receive `429 queue_full` with
  `Retry-After: 1`; waiting requests that exceed `--queue-timeout-s`
  (default 60, range 1..=3600) or arrive during graceful `SIGINT`/`SIGTERM`
  shutdown receive `503`. Disconnected clients are detected and evicted
  while queued or mid-generation so abandoned work does not occupy the GPU.
  Request heads, bodies, JSON objects (at most 256 members each), tool
  lists, images and output lengths all have fixed bounds, and anything past
  them is refused before the model sees it. The `X-Slipstone-Ignored`
  response header is built only from a fixed list of public parameter names
  (and `other`), never from request text, and every extra header line is
  checked for control bytes before it is written.
- **Numerical traces are untrusted input.** `slipstone trace compare` and
  `slipstone trace inspect` stream `.sliptrace` files with hard limits on
  string length, rank, token count, and tensor payload size (64 MiB),
  growing buffers incrementally as bytes arrive and failing closed on
  truncation, overflow, or trailing garbage.
- **`slipstone repack` reads untrusted downloads.** It opens only regular
  files (symbolic links are refused, and each file is checked again once
  open), bounds the JSON it reads (64 MiB for the index, the manifest and
  each companion file, including those `--upgrade-from` copies), writes
  into a fresh hidden directory beside `--out` and renames it into place
  only when the checkpoint is complete. It never writes into an existing
  `--out`: `--out` is checked absent before staging, and again at
  publication by an exclusive `mkdir` of the name, so a directory created
  in between is refused. The final step is a plain `rename` onto that
  empty directory of ours (safe Rust has no `RENAME_NOREPLACE`, and the
  crate forbids `unsafe` outside its GPU bindings); `rename` replaces an
  empty directory but never one holding files, so only a process with
  permission to remove and recreate the claimed directory in that instant
  could still be replaced.
- **Model files are untrusted input (with built-in supply-chain metadata scanning).**
  The GGUF and safetensors readers (including the `EmbeddingGemma-2` directory
  loader, which opens files with `O_NOFOLLOW`, checks pre/post file identity,
  rejects duplicate keys, overlapping tensor ranges, and non-finite post-narrowing
  BF16 weights, and computes a streaming canonical SHA-256) check every length
  and offset against the file before they allocate or read, and refuse rather
  than guess. Run
  `slipstone scan <path>` (`--json`, `--out <json>`, `--strict`, opt-in
  `--follow-symlinks`) or pass opt-in `--scan-policy warn|strict` (default
  `off`; `strict` blocks High/Critical) on `serve`, `run`, and `bench` to audit
  `.gguf`, `.safetensors`, `tokenizer_config.json`, `chat_template.jinja`,
  Ollama `Modelfile`, and model directories for Jinja SSTI/code-execution
  patterns, GGUF NUL-key truncation smuggling, hidden system-prompt overrides,
  forced tool calls, bidirectional/tag/variation-selector spoofing, and
  `.pkl`/`.pt`/`.py` artifacts before loading weights.
- **Selective KV prefix caching & timing-channel floor (`X-Slipstone-Cache-Policy`).**
  On Bonsai backends, callers can pass `X-Slipstone-Cache-Policy: bypass` to
  skip all prefix cache reads/writes and clear live host prefix-token tracking
  so the request's live state is never reused, or `public-system-only` (only
  when the operator explicitly opts in with `--public-system-cache`; otherwise
  `403`) to restrict sharing strictly to the domain-separated system-prompt
  prefix. Operators can also configure `--prefix-timing-floor-ms <0..=60000>`
  to pad fast cache-hit TTFT (including immediate-EOS replies) to a uniform
  floor and redact client-visible `cached_tokens` to `0` while active (aborting
  promptly if the client disconnects; note that padding holds the single
  generation slot while waiting).
- **Hot-swap LoRA adapters are isolated and zero-filled on eviction.**
  Opt-in `--adapter-dir` enforces `0700` owner-only permissions, validates
  adapter rank (`1..=64`), supported PEFT config options, and finite weights
  across both HF PEFT safetensors and GGUF adapter files (rejecting Activated
  LoRA `aLoRA` metadata and unknown or unsupported tensors fail-closed), hashes
  every adapter canonically, folds the adapter digest into the effective
  prefix-cache and `/v1/responses` session scope, emits unsigned content-digest
  receipt headers (`X-Slipstone-Base-Digest` and, when active,
  `X-Slipstone-Adapter-Digest`), and performs best-effort zero-fill of evicted
  or unbound host and GPU adapter weight buffers.
- **Static PTX & MSL kernel invariant linting.** Every embedded CUDA PTX (17
  modules) and Metal MSL (11 libraries) source in `crates/engine` is statically
  checked by `crates/engine/tests/kernel_verify.rs` (with a file-manifest test
  ensuring 100% coverage of `*msl*.rs` and `*ptx*.rs`) for balanced delimiters,
  entry-table parity, absence of fast-math intrinsics (noting intentional
  `ex2.approx.f32` approximations in PTX softmax/GQA), barrier safety (no
  thread-divergent MSL barriers or predicated PTX `bar.sync`), 64-bit
  addressing/split-K/LoRA index widening, explicit `ret;`, and shared-memory
  synchronization. This is a source-level structural lint, not a formal proof.
- **Parser fuzzing and adversarial corpus regression (`fuzz/`, `tests/fuzz_corpus.rs`).**
  All 10 untrusted input surfaces (HTTP head/chunking, JSON/Inkling framing,
  GGUF, safetensors/EmbeddingGemma-2 config, `slipstone scan`, `.slipsnap`,
  `.sliptrace`, `x402` headers, PNG/JPEG/zlib, and PEFT/GGUF LoRA loaders) have
  both standalone out-of-workspace `libfuzzer-sys` targets in `fuzz/` (excluded
  from the root workspace so root `Cargo.lock` stays at `0` external crates)
  and a zero-dependency deterministic structure-aware mutation test in
  `crates/engine/tests/fuzz_corpus.rs` (`10,000` CI smoke mutations +
  `500,000`-mutation release campaign with `overflow-checks = true`).
- **Images are untrusted input.** Only inline `data:` PNG and JPEG URLs are
  taken, never a URL that would be fetched. The PNG reader checks every
  CRC and Adler-32 and stops inflating at the size the header implies.
- **The CUDA driver open is hardened.** slipstone refuses to load
  `libcuda.so.1` when `LD_PRELOAD`, `LD_LIBRARY_PATH` or `LD_AUDIT` is set,
  when the file or any directory above it is writable by another user, or
  when a different `libcuda` is mapped after the open. It records the
  driver's SHA-256 (`slipstone doctor` prints it) but doesn't pin it, since
  driver updates change it.
- **Which driver it opens.** Without an override, slipstone takes the first
  of these that exists: `/usr/lib/libcuda.so.1` (Arch),
  `/usr/lib/x86_64-linux-gnu/libcuda.so.1` (Debian, Ubuntu),
  `/usr/lib64/libcuda.so.1` (Fedora, RHEL),
  `/usr/lib/aarch64-linux-gnu/libcuda.so.1` (64-bit Arm Ubuntu),
  `/usr/lib/wsl/lib/libcuda.so.1` (WSL 2) and
  `/run/opengl-driver/lib/libcuda.so.1` (NixOS). Only that first file is
  verified: if it fails a check (a stale or badly owned copy, say), the
  open is refused rather than tried again at a later path. A non-empty
  `SLIPSTONE_CUDA_DRIVER` replaces the search with the path it names, which
  must be absolute and passes the same checks; `slipstone doctor
  --cuda-driver <path>` overrides both for the doctor's own check.
- **Unsafe code lives in one place**, `crates/engine/src/ffi` (driver FFI,
  POSIX socket/signal wrappers, and runtime-dispatched CPU SIMD micro-kernels),
  where every block has a `// SAFETY:` comment. Every other file forbids
  `unsafe`, and a test checks that.

Out of scope: someone who can already write files as your user or as root,
and anything a model says. slipstone runs the model you give it; it doesn't
judge the output.
