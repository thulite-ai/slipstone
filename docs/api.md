# HTTP API Reference

`slipstone serve` listens on `127.0.0.1:8080` by default and speaks plain HTTP. For runnable curl scripts covering every route below, see [examples/](../examples/).

## Important differences from permissive OpenAI proxies

Three strict rules catch OpenAI SDK users on their first request:

1. **Exact model name match:** `model` must match the server's `--alias` (`nemochonk-nano-95b`, `qwen4-35b-a3b`, `bonsai-2.5-27b`, `nanbeige4.3-3b`, or `inkling-2-mini` by default). Any other string returns `404 model_not_found`. Query `GET /v1/models` to confirm the live alias.
2. **`/v1/responses` is strict:** It accepts only the 21 top-level fields listed below, requires `"stream": true` and `"max_output_tokens"` (`1..=ceiling`), rejects `"store": true` / `"previous_response_id"` unless `--max-sessions <1..=256>` is enabled, and rejects unknown fields (`instructions`, `metadata`, `user`, etc.) with `400 bad_request`.
3. **`/v1/chat/completions` is the lenient route:** It accepts both `"stream": true` and `"stream": false`, makes `max_tokens` / `max_completion_tokens` optional, and accepts non-sampling metadata fields while reporting them in the `X-Slipstone-Ignored` response header.

---

## Routes

| Method & Path | Auth (`--api-key`) | Description |
|---|---|---|
| `GET /health` | Always open | Returns `{"status":"ok","model":"<alias>","ctx_size":...,"speculative":...,"busy":...,"queued":...,"max_queue":...}` (plus `"embed_model"` / `"embed_dim"` when `--embed-model` is loaded, and `"deterministic":true` when started with `--deterministic`). |
| `GET /v1/stats` | Required if key set | Returns a live telemetry snapshot without acquiring the generation lock: uptime, queue/request/session counters, prompt cache hit ratio, mean TTFT / decode tok/s, speculative acceptance stats, optional `.slipsnap` `snapshot_cache`, `cache_policy`, `adapters`, `deterministic`, `embeddings`, and `x402` counters, plus process/GPU memory (`rss_bytes`, `phys_footprint_bytes` on macOS, `vram_used_bytes` / `vram_total_bytes` on Bonsai CUDA). |
| `GET /v1/models` | Required if key set | Lists the active model alias (optional `--fast-alias`, and `--embed-alias` when `--embed-model` is loaded). |
| `POST /v1/chat/completions` | Required if key set | OpenAI Chat Completions (`stream: false` JSON or `stream: true` SSE, optional `logprobs` + `top_logprobs: 0..=20`; returns `501 generation_unsupported` on standalone `--embed-model` servers). |
| `POST /v1/responses` | Required if key set | OpenAI Responses API (`stream: true`, `max_output_tokens` required; `store: true` / `previous_response_id` require `--max-sessions`; returns `501 generation_unsupported` on standalone `--embed-model` servers). |
| `POST /v1/embeddings` | Required if key set | OpenAI Embeddings API (`EmbeddingGemma-2` standalone or co-hosted via `--embed-model`, batch `1..=64`, Matryoshka `dimensions: 1..=768`, `encoding_format: "float" \| "base64"`; returns `501 embeddings_unsupported` unless `--embed-model` is configured). |

When `--api-key` or `SLIPSTONE_API_KEY` is configured (`16` to `512` bytes of printable ASCII, no spaces), send `Authorization: Bearer <key>`. Auth is checked on the request head before reading the body.

Optional isolation, cache-policy, adapter, and determinism headers (NemoChonk-Nano-95B-A7B, Qwen4-35B-A3B, Ternary-Bonsai-2.5-27B, Loyal 6GB, and Nanbeige4.3-3B on both NVIDIA CUDA and Apple Silicon Metal 4; hot-swap LoRA adapters supported on Qwen4, Bonsai, Loyal 6GB, and Nanbeige):
- `X-Slipstone-Scope: <64-hex-chars>` (an opaque 32-byte digest; defaults to all-zero when omitted) strictly isolates live GPU prefix reuse, in-RAM prefix snapshots, `.slipsnap` disk hibernation (`--snapshot-dir`, which enforces `0700` owner-only directory permissions, `0600` atomic files, full-file GGUF SHA-256 binding, and codec-profile isolation so lossless mode never restores lossy snapshots), and `/v1/responses` `previous_response_id` sessions across caller scopes. Inject `X-Slipstone-Scope` from a trusted gateway or use an unguessable 256-bit scope digest (callers sending the same scope share its cache/sessions). Malformed or repeated `X-Slipstone-Scope` headers return `400 bad_head`, non-zero scopes on scope-unaware backends (such as Inkling 2 Mini) fail closed with `501 scope_unsupported`, and cross-scope `previous_response_id` lookups return `404 previous_response_id_not_found`.
- `X-Slipstone-Cache-Policy: private | public-system-only | bypass` (`SafeKV` / `PromptPeek` control): `private` (default) uses normal scope-isolated caching; `public-system-only` (requires server flag `--public-system-cache` on Bonsai, else `403 public_system_cache_disabled`; cannot be combined with `X-Slipstone-Adapter`, else `400 bad_request`) caches and reuses strictly up to the system-prompt boundary under a domain-separated key and clears live host prefix-token tracking after the request; `bypass` skips all prefix cache reads/writes and clears live host prefix-token tracking. Combine with `--prefix-timing-floor-ms <0..=60000>` to pad fast cache-hit TTFT (including immediate-EOS replies) to a uniform floor and redact client-visible `cached_tokens` to `0` in response JSON and `X-Slipstone-Usage` (note: padding holds the single generation slot until the floor elapses or the client disconnects). Malformed/duplicate headers return `400 bad_head`; unsupported backends fail closed with `501 cache_policy_unsupported`.
- `X-Slipstone-Adapter: <name|64-hex-digest>` (hot-swap LoRA): lazily resolves and caches a LoRA adapter from `--adapter-dir <dir>` (which enforces `0700` owner-only permissions and supports both HF PEFT safetensors and GGUF adapters, validating every pair before device upload and zeroizing GPU buffers on clear/drop). Supported across Ternary-Bonsai-2.5-27B, Loyal 6GB, and Nanbeige4.3-3B on both CUDA and Metal 4. Folded strictly into the effective cache/session scope (`SHA-256(scope || adapter_digest)`) so different adapters never share KV caches or `/v1/responses` sessions; active adapters disable MTP / `DFlash2` speculation (and wide prefill on CUDA Bonsai). `200 OK` responses emit unsigned content-digest receipt headers: `X-Slipstone-Base-Digest` (base model SHA-256) and, when an adapter is active, `X-Slipstone-Adapter-Digest`. Unknown names/digests return `404 adapter_not_found`; malformed/incompatible adapters return `400 bad_adapter`; unsupported backends return `501 adapter_unsupported`.
- `X-Slipstone-Deterministic: tier=family`: emitted on every `200 OK` generation response when Bonsai is started with `--deterministic` (refused at startup on Inkling 2 or when combined with lossy `--prefix-codec balanced|compact`). Disables speculation and adaptive drafting, fixes `seed = 0` when unspecified, isolates deterministic prefix snapshots from wide-prefill snapshots, and runs `SamePath` single-token batch-invariant prefill for repeatability across identical GPU family/driver/backend runs (at lower prefill/decode throughput).

---

## `POST /v1/chat/completions`

### Accepted and applied fields

| Field | Notes |
|---|---|
| `model` | Required. Exact match to `--alias` (`404 model_not_found` otherwise). |
| `messages` | Required. Roles: `system`, `developer` (mapped to `system`), `user`, `assistant` (text, `reasoning_content`, `tool_calls`), `tool` (`tool_call_id`). User content accepts a string or text + inline `image_url` `data:` PNG/JPEG parts (requires `--mmproj`). |
| `stream` | Optional bool (default `false`). Streaming emits `chat.completion.chunk` SSE events (`delta.reasoning_content`, `delta.content`, `delta.tool_calls`), optional usage chunk, and `data: [DONE]`. |
| `stream_options` | Optional `{"include_usage": true}` to include token usage and cached-token counts before `[DONE]`. |
| `max_completion_tokens` / `max_tokens` | Optional integer `1..=ceiling` (defaults to server ceiling fitted to remaining context). |
| `reasoning_effort` | Optional: `"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`. |
| `chat_template_kwargs` | Optional object with only `"enable_thinking"` (`bool` or `null`). `false` disables thinking (equivalent to `reasoning_effort: "none"`); `true` keeps thinking enabled. Duplicate keys, unknown keys, non-booleans, and contradictory pairs with `reasoning_effort` (including pairing `"minimal"` with either `true` or `false`, since `"minimal"` enables minimal thinking on Inkling 2 and disables thinking on Bonsai/Loyal) return `400 bad_request`. |
| `tools`, `tool_choice` | Function tools (up to `128`), `tool_choice: "auto"`. |
| `response_format` | `{"type": "text"}` or `{"type": "json_schema", "json_schema": {"name": "...", "strict": true, "schema": {...}}}` (decoded under a compiled grammar mask). |
| `temperature` | `0..=2` (`0` = greedy), validated in `f64`. |
| `top_p` | `(0, 1]`. |
| `top_k` | `0..=1_000_000`. |
| `min_p` | `0..=1`. |
| `repeat_penalty` | `0.01..=10.0` (last 64 tokens). |
| `frequency_penalty`, `presence_penalty` | `-2..=2` (over generated tokens). On Bonsai/Loyal `serve`, `--presence-penalty <f32>` sets the server default when a request omits `presence_penalty` (explicit `0.0` overrides it). |
| `seed` | Unsigned 64-bit integer (`u64`). |
| `logprobs` | Optional bool (default `false`). When `true`, returns exact `f64`-computed token log-probabilities across NemoChonk-Nano-95B-A7B, Qwen4-35B-A3B, Ternary-Bonsai-2.5-27B, Loyal 6GB, Nanbeige4.3-3B, and Inkling 2 Mini (CUDA & Metal 4; disables speculation for that request to capture per-token logits, excludes hidden reasoning/control tokens from `logprobs.content`, and returns `501 logprobs_unsupported` on backends without logprobs support). |
| `top_logprobs` | Optional integer `0..=20` (requires `logprobs: true`). Emits up to `k` highest-probability candidate tokens per generated token in both JSON and streaming SSE responses. |
| `stop` | A single string or array of up to `4` UTF-8 stop sequences. Cuts visible content cleanly across chunk boundaries without leaking stop bytes or cutting thinking/tool calls. |
| `n` | Must be `1` (or omitted). |

### Refused vs ignored fields

- **Refused (`400 bad_request`):** `top_logprobs` without `logprobs: true` or outside `0..=20`, malformed/unknown/duplicate `chat_template_kwargs` keys or contradictory `chat_template_kwargs.enable_thinking` + `reasoning_effort` pairs, `logit_bias` (unless `null`/`{}`), `response_format.type = "json_object"` (use `"json_schema"` instead), and `tool_choice` values other than `"auto"`. Sampling parameters are never silently ignored.
- **Accepted and reported in `X-Slipstone-Ignored`:** `user`, `store`, `metadata`, `service_tier`, `prediction`, `modalities`, `audio`, `web_search_options`, `parallel_tool_calls`, `functions`, `function_call`, `safety_identifier`, `prompt_cache_key`, `prompt_cache_retention`, `verbosity`, and `other` (for any unrecognized top-level field).

---

## `POST /v1/responses`

Strict 21-field top-level allowlist:
`model`, `input`, `text`, `reasoning`, `max_output_tokens`, `store`, `previous_response_id`, `stream`, `tools`, `tool_choice`, `parallel_tool_calls`, `include`, `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`, `seed`, `stop`.

Required fields on every `/v1/responses` call:
- `"model": "<alias>"`
- `"stream": true`
- `"store"`: required boolean (`false` unless the server starts with `--max-sessions <1..=256>`, which allows `true`)
- `"max_output_tokens": <1..=ceiling>`
- `"input"`: non-empty JSON array of message / function-call / function-call-output items (bare string `"input"` is rejected; inline `input_image` `data:` URLs are accepted when `--mmproj` is loaded).

Optional nested objects & session resume:
- `"reasoning": {"effort": "none" | "minimal" | "low" | "medium" | "high" | "xhigh"}`
- `"text": {"format": {"type": "text"}}` or `{"format": {"type": "json_schema", "name": "...", "strict": true, "schema": {...}}}`
- `"previous_response_id"`: when `--max-sessions <1..=256>` is configured (default `0`, disabled), passing `"store": true` caches the exact emitted token IDs in a bounded in-memory LRU table; a subsequent request with `"previous_response_id": "<resp_...>"` and follow-up `user` / `function_call_output` items resumes directly from those cached token IDs without re-tokenizing the prior assistant turn (supported on Inkling 2 Mini, Ternary-Bonsai-2.5-27B, Loyal 6GB, and Nanbeige4.3-3B). When opt-in `--soft-reset-watermark <tokens>` (and optional `--soft-reset-keep-tail <tokens>`, default `watermark / 2`) is configured, resumed sessions that cross the watermark or would overflow `ctx_size` automatically drop older complete turns past the verified immutable prefix (system prompt of any length, tools, BOS, and Inkling 2's reasoning effort frame — failing closed if unverified) along exact verified turn boundaries without duplicating closing tags or severing active/delayed tool-call/tool-output pairs, emitting `X-Slipstone-Soft-Reset: dropped_tokens=<u64>, kept_tokens=<u64>` and incrementing `/v1/stats` `soft_resets` counters only on completed generations.

Both `/v1/chat/completions` and `/v1/responses` use **token-ID control framing**: reasoning and tool-call boundaries are driven by real special token IDs emitted by the model rather than plain text substrings, so literal control strings inside user prompts or tool outputs cannot spoof tool calls or close thinking blocks prematurely.

---

## `POST /v1/embeddings`

Available when `slipstone serve` starts with `--embed-model <dir>` (either standalone without `--model`, or co-hosted alongside Bonsai / Inkling on one GPU). Requests share the server's bounded FIFO queue and disconnect probe.

Strict 5-field top-level allowlist (duplicate JSON keys and unrecognized fields return `400 invalid_request_error`):

| Field | Notes |
|---|---|
| `model` | Required. Exact match to `--embed-alias` (defaults to the `--embed-model` directory name, e.g. `embeddinggemma-2`; returns `404 model_not_found` otherwise). |
| `input` | Required. Either a single UTF-8 string or a non-empty array of up to `64` strings (pre-tokenized integer-ID arrays are not accepted and return `400 invalid_request_error`; max `256 KiB` per string; per-input token cap `--embed-max-tokens` defaults to `8,192`, hard ceiling `32,768`; max `32,768` total tokens per batch). |
| `dimensions` | Optional integer `1..=768` (Matryoshka truncation followed by L2 re-normalization; defaults to native `768`). |
| `encoding_format` | Optional `"float"` (default, JSON array of finite IEEE 754 floats) or `"base64"` (RFC 4648 base64 of packed little-endian `f32` bytes). |
| `user` | Optional opaque string accepted for OpenAI SDK compatibility (ignored by inference). |

Every `200 OK` embedding response returns L2-normalized vectors in input order (`object: "list"`, `data[i].embedding`, `model`, `usage: {prompt_tokens, total_tokens}`) and emits `X-Slipstone-Usage: prompt_tokens=<u64>, total_tokens=<u64>, inputs=<usize>, dimensions=<usize>`. Calling `/v1/embeddings` without `--embed-model` fails closed with `501 embeddings_unsupported`; calling `/v1/chat/completions` or `/v1/responses` on a standalone `--embed-model` server fails closed with `501 generation_unsupported`.

---

## `GET /v1/stats`

Returns a JSON operational snapshot without acquiring the generation lock (protected by `Authorization: Bearer <key>` whenever `--api-key` / `SLIPSTONE_API_KEY` is set):

```json
{
  "version": "0.14.0",
  "model": "bonsai-2.5-27b",
  "ctx_size": 262144,
  "speculative": true,
  "uptime_s": 3600,
  "queue": {
    "busy": false,
    "queued": 0,
    "max_queue": 16,
    "queued_total": 42,
    "queue_full": 0,
    "timed_out": 0,
    "cancelled": 0
  },
  "requests": { "generations": 42, "refused": 0 },
  "sessions": { "active": 0, "max": 0 },
  "tokens": {
    "prompt": 128000,
    "cached_prompt": 96000,
    "generated": 18400,
    "cache_hit_ratio": 0.7500
  },
  "latency": { "mean_ttft_ms": 142.50, "decode_tok_s": 284.10 },
  "speculative_stats": {
    "drafted": 14000,
    "accepted": 10500,
    "rounds": 2000,
    "accept_rate": 0.7500,
    "tokens_per_round": 6.25
  },
  "memory": { "rss_bytes": 1245184000 }
}
```

`speculative_stats` is omitted when no speculative drafting rounds have run. `/v1/stats` also includes `"deterministic"` (boolean), `"soft_resets"` (`enabled`, `watermark`, `keep_tail`, `count`, `dropped_tokens`), `"cache_policy"` (`bypass`, `public_system_only`, `timing_padded_requests`, `public_system_cache_enabled`, `prefix_timing_floor_ms`), and `"adapters"` (`requests`, `loaded`) telemetry objects. When `--embed-model` is loaded, `/v1/stats` includes an `"embeddings"` object (`model`, `dim`, `backend`, `requests`, `inputs`, `tokens`). When `--prefix-codec` (other than `none`) or `--snapshot-dir` is enabled on Bonsai, `/v1/stats` also includes a `"snapshot_cache"` object (`codec`, `ram_entries`, `ram_bytes`, `ram_uncompressed_bytes`, `compression_ratio`, `ram_hits`, `disk_entries`, `disk_bytes`, `disk_hits`, `disk_write_errors`). When optional `x402` v2 payment middleware is enabled (`--x402-*`), `/v1/stats` also includes an `"x402"` object (`enabled`, `scheme`, `network`, `asset`, `pay_to`, `challenges`, `verified`, `settled`, `rejected`, `facilitator_errors`, `settled_amount` — with `settled` and `settled_amount` read atomically together and never exposing facilitator URLs or credentials). All `/v1/stats` counters are server-wide aggregates across scopes (and expose aggregate `x402` revenue totals when enabled); protect `/v1/stats` with `--api-key` or reverse-proxy ACLs. On macOS, `memory` also includes `phys_footprint_bytes` (from `proc_pid_rusage`); on Bonsai CUDA, `memory` includes `vram_used_bytes` and `vram_total_bytes`.

---

## Response metering (`X-Slipstone-Usage`) and optional `x402` v2 payment hook

Every `200 OK` generation or embedding response includes an `X-Slipstone-Usage` HTTP header (integers only; zero prompt text or scope data):
- Non-streaming (`POST /v1/chat/completions` with `"stream": false`): `X-Slipstone-Usage: prompt_tokens=<u64>, completion_tokens=<u64>, cached_tokens=<u64>, total_tokens=<u64>`
- Streaming SSE (`POST /v1/responses` and streaming `/v1/chat/completions`): `X-Slipstone-Usage: prompt_tokens=<u64>, max_completion_tokens=<u64>`. Terminal token counts appear in `response.completed` on `/v1/responses`, and in the final SSE chunk on `/v1/chat/completions` when `"stream_options": {"include_usage": true}` is set.
- Embeddings (`POST /v1/embeddings`): `X-Slipstone-Usage: prompt_tokens=<u64>, total_tokens=<u64>, inputs=<usize>, dimensions=<usize>`

To gate `POST /v1/responses`, `POST /v1/chat/completions`, and `POST /v1/embeddings` behind **x402 v2** ERC-3009 (`exact`) HTTP micropayments (strictly **off by default**; `GET /health`, `/v1/models`, and `/v1/stats` remain free), pass:

- `--x402-facilitator http://127.0.0.1:<port>[/base]` (or `[::1]`; strictly loopback, port `1..=65535`, no DNS or remote cleartext hops — use a local loopback TLS sidecar proxy for remote facilitators; set `SLIPSTONE_X402_FACILITATOR_TOKEN` to send `Authorization: Bearer <token>` to the facilitator; deploy on a single-tenant host or, on default Linux where `net.ipv4.ip_unprivileged_port_start >= 1024`, bind the local facilitator to a root-owned privileged port `< 1024` so unprivileged local users cannot squat the port or intercept the token; on macOS, ordinary users can bind low ports, so run on a single-tenant host)
- `--x402-network eip155:<chain-id>` (e.g. `eip155:8453`), `--x402-asset 0x<40-hex>`, `--x402-pay-to 0x<40-hex>`
- Optional `--x402-asset-name <name>` (default `"USD Coin"`) and `--x402-asset-version <ver>` (default `"2"`) for the mandatory ERC-3009 EIP-712 `extra: { name, version }` tuple
- `--x402-amount <atomic_units>` and/or `--x402-amount-per-1k-tokens <atomic_units>` (exact `u128` ceiling pricing on the request's parsed `max_output_tokens` / `max_tokens` ceiling; total price must be `> 0`; omitting `max_tokens` on `/v1/chat/completions` prices at the server's `--max-output-tokens` ceiling even if context fitting later narrows the output budget; `POST /v1/embeddings` has `0` output tokens and prices strictly at `--x402-amount`, so `--embed-model` with `--x402-*` requires `--x402-amount > 0` at startup; prompt and image tokens are not priced)
- Optional `--x402-scheme exact`, `--x402-timeout-s <1..=60>` (default `5`, `/verify` wall-clock timeout), `--x402-settle-timeout-s <1..=120>` (default `30`, `/settle` wall-clock timeout), `--x402-max-timeout-s <5..=3600>` (default `120`; startup fails closed if `< queue_timeout + verify_timeout + settle_timeout + 10s`)

Unpaid or invalid requests receive `402 Payment Required` with a canonical RFC 4648 base64-encoded `PAYMENT-REQUIRED` JSON header (`x402Version: 2`, `<= 8,192 B` encoded / `<= 6,144 B` decoded, depth `<= 8`). Paid retries supply `PAYMENT-SIGNATURE: <base64(PaymentPayload)>`; Slipstone enforces:

- **Strict validation & zero echo:** canonical base64, duplicate-key-free JSON (`depth <= 8`), exact required `accepted.extra.{name, version}` match, ERC-3009 `authorization` fields (refusing Permit2, approvals, and prepaid extensions; supporting smart-wallet signatures up to 4,096 hex chars), and wall-clock `validAfter <= now` / `validBefore` window checks before `/verify` (`>= now + queue_timeout + verify_timeout + settle_timeout + 10s`) and again before `/settle` (`>= now + settle_timeout + 10s`). Raw `PAYMENT-SIGNATURE` values and facilitator diagnostic strings are never logged or echoed to clients.
- **In-memory replay ledger & verification:** atomically reserves both canonical payload SHA-256 and `(network, asset, payer, nonce)` in a process-local bounded ledger (up to 4,096 terminal `Settled`/`Ambiguous` records — evicting `Settled` before `Ambiguous` — plus a separate cap of 128 concurrent `InFlight` reservations so rejected `/verify` probes never evict terminal records; across process restarts or beyond 4,096 settlements, replay protection relies on the facilitator and on-chain ERC-3009 nonce uniqueness). Calls `POST {base}/verify` (capped at 16 concurrent calls, returning `503 x402_verify_busy` with `Retry-After: 1` when saturated to preserve connection slots for operational routes) before FIFO queue admission.
- **Settlement commitment boundary & failure semantics:** `POST {base}/settle` runs only after prompt, session, scope, context-window, and expiry checks pass. Pre-settlement refusals (`400`, `404`, `501`, `503`) and observable client disconnects or shutdown occurring **before** the first byte of `/settle` is transmitted abort cleanly and release the ledger reservation before writing any refusal response (zero charge). Slipstone's built-in Metal `--mmproj` vision front forwards live public-client socket liveness directly into this check; where an **external** reverse proxy sits in front of Slipstone, disconnect detection is necessarily bounded by how quickly that proxy propagates client closure to its upstream connection. Once `/settle` transmission has started, settlement cannot be cancelled on-chain: graceful shutdown waits up to `--x402-settle-timeout-s` for the facilitator response, while a transport/timeout/protocol failure after transmission starts (or a `{"success":false}` reply carrying a non-empty `transaction` hash) returns `502 x402_facilitator_error` and locks the authorization as `Ambiguous` in the ledger (the buyer may have been charged). Structured HTTP `200`/`4xx` `{"success":false}` responses without a transaction hash return `402` and release the reservation cleanly.
- **Receipts & open selling:** successful settlements verify that any returned `payer` matches `authorization.from` and emit `PAYMENT-RESPONSE: <base64(SettleResponse)>` (`success`, `transaction: 0x<64-hex>`, `network`, optional `payer: 0x<40-hex>`) on `200 OK` (and also include `PAYMENT-RESPONSE` on a non-streaming `500` if generation fails after settlement so the buyer retains the on-chain receipt for reconciliation; on streaming, `200 OK` + `PAYMENT-RESPONSE` is flushed before generation begins). Because `--allow-remote` requires `--api-key`, open pay-per-request deployments should bind Slipstone to loopback behind a reverse proxy that forwards `/v1/responses` and `/v1/chat/completions` while restricting `/v1/stats`.

---

## Error codes

| HTTP status | Error code | Meaning |
|---|---|---|
| `400` | `bad_request` / `bad_head` / `bad_adapter` / `invalid_json_schema` / `invalid_request_error` / `context_length_exceeded` | Malformed JSON or headers (`X-Slipstone-Scope`, `X-Slipstone-Cache-Policy`, `X-Slipstone-Adapter`), unknown/duplicate field on `/v1/responses` or `/v1/embeddings`, invalid sampling range, invalid `top_logprobs` (`> 20` or without `logprobs: true`), invalid embedding `input`/`dimensions`/`encoding_format`, embedding sequence/batch exceeding `--embed-max-tokens` or `32,768` batch tokens, malformed/incompatible LoRA adapter, combining `public-system-only` with `X-Slipstone-Adapter`, or unsupported JSON Schema construct. |
| `401` | `unauthorized` | Missing or wrong `Authorization: Bearer <key>`. |
| `402` | `payment_required` | Missing, malformed, replayed, or facilitator-rejected `PAYMENT-SIGNATURE` when `--x402-*` is enabled (includes base64 `PAYMENT-REQUIRED` header). |
| `403` | `public_system_cache_disabled` | `X-Slipstone-Cache-Policy: public-system-only` requested without starting the server with `--public-system-cache`. |
| `404` | `model_not_found` / `adapter_not_found` / `previous_response_id_not_found` | `model` does not match `--alias` (or `--fast-alias`), `X-Slipstone-Adapter` is not found in `--adapter-dir`, or `previous_response_id` does not exist in the caller's effective scope. |
| `429` | `queue_full` / rate limit | All `--max-queue` waiting slots are occupied (`Retry-After: 1`), or 8 failed auth attempts from one peer IP within 60 seconds. |
| `500` | `embed_error` / `x402_config_error` | Embedding backend execution/normalization failure (carries `PAYMENT-RESPONSE` if `x402` settlement already succeeded) or invalid `x402` pricing configuration. |
| `501` | `scope_unsupported` / `logprobs_unsupported` / `cache_policy_unsupported` / `adapter_unsupported` / `embeddings_unsupported` / `generation_unsupported` | Feature header, `logprobs: true`, `/v1/embeddings` (without `--embed-model`), or generation route (on standalone `--embed-model`) requested on a backend or configuration that does not support it (fails closed). |
| `502` | `x402_facilitator_error` | Local `x402` facilitator unreachable, timed out, or returned an unexpected / malformed / mismatched response. If emitted after `/settle` transmission began, the settlement outcome may be ambiguous and the authorization stays locked in the in-memory ledger. |
| `503` | `busy` / `queue_timeout` / `x402_verify_busy` / `shutting_down` | `--max-queue 0` busy, waited longer than `--queue-timeout-s`, 16 concurrent `x402` `/verify` calls or 128 in-flight payment reservations saturated (`Retry-After: 1`), connection cap reached (64), or server draining on `SIGINT`/`SIGTERM`. |

---

## Using the OpenAI Python or Node SDK

Point `base_url` at `http://127.0.0.1:8080/v1` and set `model` to the server's alias (`bonsai-2.5-27b` or `inkling-2-mini`):

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="local-unused",  # or your --api-key value
)

resp = client.chat.completions.create(
    model="bonsai-2.5-27b",
    max_tokens=256,
    messages=[{"role": "user", "content": "Write a safe Rust ring buffer."}],
)
print(resp.choices[0].message.content)
```

For streaming, pass `stream=True` and inspect both `delta.content` and (when reasoning is enabled) `getattr(delta, "reasoning_content", None)`.

For embeddings (when started with `--embed-model`):

```python
emb = client.embeddings.create(
    model="embeddinggemma-2",
    input=["pure Rust GPU inference engine"],
    dimensions=256,
)
print(len(emb.data[0].embedding), emb.usage.prompt_tokens)
```
