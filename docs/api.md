# HTTP API Reference

`slipstone serve` listens on `127.0.0.1:8080` by default and speaks plain HTTP. For runnable curl scripts covering every route below, see [examples/](../examples/).

## Important differences from permissive OpenAI proxies

Three strict rules catch OpenAI SDK users on their first request:

1. **Exact model name match:** `model` must match the server's `--alias` (`bonsai-2.5-27b` or `inkling-2-mini` by default). Any other string returns `404 model_not_found`. Query `GET /v1/models` to confirm the live alias.
2. **`/v1/responses` is strict:** It accepts only the 21 top-level fields listed below, requires `"stream": true` and `"max_output_tokens"` (`1..=ceiling`), rejects `"store": true` / `"previous_response_id"` unless `--max-sessions <1..=256>` is enabled, and rejects unknown fields (`instructions`, `metadata`, `user`, etc.) with `400 bad_request`.
3. **`/v1/chat/completions` is the lenient route:** It accepts both `"stream": true` and `"stream": false`, makes `max_tokens` / `max_completion_tokens` optional, and accepts non-sampling metadata fields while reporting them in the `X-Slipstone-Ignored` response header.

---

## Routes

| Method & Path | Auth (`--api-key`) | Description |
|---|---|---|
| `GET /health` | Always open | Returns `{"status":"ok","model":"<alias>","ctx_size":...,"speculative":...,"busy":...,"queued":...,"max_queue":...}`. |
| `GET /v1/stats` | Required if key set | Returns a live telemetry snapshot without acquiring the generation lock: uptime, queue/request/session counters, prompt cache hit ratio, mean TTFT / decode tok/s, speculative acceptance stats, optional `.slipsnap` `snapshot_cache` compression/disk counters, and process/GPU memory (`rss_bytes`, `phys_footprint_bytes` on macOS, `vram_used_bytes` / `vram_total_bytes` on Bonsai CUDA). |
| `GET /v1/models` | Required if key set | Lists the active model alias (and optional `--fast-alias`). |
| `POST /v1/chat/completions` | Required if key set | OpenAI Chat Completions (`stream: false` JSON or `stream: true` SSE). |
| `POST /v1/responses` | Required if key set | OpenAI Responses API (`stream: true`, `max_output_tokens` required; `store: true` / `previous_response_id` require `--max-sessions`). |

When `--api-key` or `SLIPSTONE_API_KEY` is configured (`16` to `512` bytes of printable ASCII, no spaces), send `Authorization: Bearer <key>`. Auth is checked on the request head before reading the body.

Optional isolation header (Ternary-Bonsai-2.5-27B CUDA and Metal): send `X-Slipstone-Scope: <64-hex-chars>` (an opaque 32-byte digest; defaults to all-zero when omitted) to strictly isolate live GPU prefix reuse, in-RAM prefix snapshots, `.slipsnap` disk hibernation (`--snapshot-dir`, which enforces `0700` owner-only directory permissions, `0600` atomic files, full-file GGUF SHA-256 binding, and codec-profile isolation so lossless mode never restores lossy snapshots), and `/v1/responses` `previous_response_id` sessions across caller scopes. Inject `X-Slipstone-Scope` from a trusted gateway or use an unguessable 256-bit scope digest (callers sending the same scope share its cache/sessions). Malformed or repeated `X-Slipstone-Scope` headers return `400 bad_head`, non-zero scopes on scope-unaware backends (such as Inkling 2 Mini) fail closed with `501 scope_unsupported`, and cross-scope `previous_response_id` lookups return `404 previous_response_id_not_found`.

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
| `tools`, `tool_choice` | Function tools (up to `128`), `tool_choice: "auto"`. |
| `response_format` | `{"type": "text"}` or `{"type": "json_schema", "json_schema": {"name": "...", "strict": true, "schema": {...}}}` (decoded under a compiled grammar mask). |
| `temperature` | `0..=2` (`0` = greedy), validated in `f64`. |
| `top_p` | `(0, 1]`. |
| `top_k` | `0..=1_000_000`. |
| `min_p` | `0..=1`. |
| `repeat_penalty` | `0.01..=10.0` (last 64 tokens). |
| `frequency_penalty`, `presence_penalty` | `-2..=2` (over generated tokens). |
| `seed` | Unsigned 64-bit integer (`u64`). |
| `stop` | A single string or array of up to `4` UTF-8 stop sequences. Cuts visible content cleanly across chunk boundaries without leaking stop bytes or cutting thinking/tool calls. |
| `n` | Must be `1` (or omitted). |

### Refused vs ignored fields

- **Refused (`400 bad_request`):** `logprobs` (unless `null`/`false`), `top_logprobs` (unless `null`), `logit_bias` (unless `null`/`{}`), `response_format.type = "json_object"` (use `"json_schema"` instead), and `tool_choice` values other than `"auto"`. Sampling parameters are never silently ignored.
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
- `"previous_response_id"`: when `--max-sessions <1..=256>` is configured (default `0`, disabled), passing `"store": true` caches the exact emitted token IDs in a bounded in-memory LRU table; a subsequent request with `"previous_response_id": "<resp_...>"` and follow-up `user` / `function_call_output` items resumes directly from those cached token IDs without re-tokenizing the prior assistant turn (supported on both Inkling 2 Mini and Ternary-Bonsai-2.5-27B).

Both `/v1/chat/completions` and `/v1/responses` use **token-ID control framing**: reasoning and tool-call boundaries are driven by real special token IDs emitted by the model rather than plain text substrings, so literal control strings inside user prompts or tool outputs cannot spoof tool calls or close thinking blocks prematurely.

---

## `GET /v1/stats`

Returns a JSON operational snapshot without acquiring the generation lock (protected by `Authorization: Bearer <key>` whenever `--api-key` / `SLIPSTONE_API_KEY` is set):

```json
{
  "version": "0.3.0",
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

`speculative_stats` is omitted when no speculative drafting rounds have run. When `--prefix-codec` (other than `none`) or `--snapshot-dir` is enabled on Bonsai, `/v1/stats` also includes a `"snapshot_cache"` object (`codec`, `ram_entries`, `ram_bytes`, `ram_uncompressed_bytes`, `compression_ratio`, `ram_hits`, `disk_entries`, `disk_bytes`, `disk_hits`, `disk_write_errors`). All `/v1/stats` counters are server-wide aggregates across scopes; protect `/v1/stats` with `--api-key` in multi-scope deployments. On macOS, `memory` also includes `phys_footprint_bytes` (from `proc_pid_rusage`); on Bonsai CUDA, `memory` includes `vram_used_bytes` and `vram_total_bytes`.

---

## Error codes

| HTTP status | Error code | Meaning |
|---|---|---|
| `400` | `bad_request` / `invalid_json_schema` | Malformed JSON, unknown field on `/v1/responses`, invalid sampling range, unsupported `logprobs`, or unsupported JSON Schema construct. |
| `401` | `unauthorized` | Missing or wrong `Authorization: Bearer <key>`. |
| `404` | `model_not_found` | `model` does not match the server's `--alias` (or `--fast-alias`). |
| `429` | `queue_full` / rate limit | All `--max-queue` waiting slots are occupied (`Retry-After: 1`), or 8 failed auth attempts from one peer IP within 60 seconds. |
| `501` | `scope_unsupported` | Non-zero `X-Slipstone-Scope` sent to a backend that does not implement scope-isolated prefix caching (such as Inkling 2 Mini). |
| `503` | `busy` / `queue_timeout` / `shutting_down` | `--max-queue 0` busy, waited longer than `--queue-timeout-s`, connection cap reached (64), or server draining on `SIGINT`/`SIGTERM`. |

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
