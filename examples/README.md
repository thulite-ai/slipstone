# API Examples

Zero-dependency shell scripts demonstrating the core HTTP API routes of `slipstone serve`. Each script verifies `GET /health` first and uses `curl -fsS` so errors are never hidden silently.

## Common environment variables

| Variable | Default | Notes |
|---|---|---|
| `SLIPSTONE_URL` | `http://127.0.0.1:8080` | Base URL of a running `slipstone serve`. |
| `SLIPSTONE_MODEL` | `bonsai-2.5-27b` (`inkling-2-mini` in `vision.sh`) | Must match the server's `--alias` (check `GET /v1/models`). |
| `SLIPSTONE_EMBED_MODEL` | `embeddinggemma-2` (in `embeddings.sh`) | Must match the server's `--embed-alias` (set `SLIPSTONE_EMBED_DIMENSIONS` to override `256`). |
| `SLIPSTONE_API_KEY` | unset | Sent as `Authorization: Bearer <key>` when set. |

## Scripts

| Script | What it demonstrates |
|---|---|
| `sh examples/chat.sh` | Non-streaming `/v1/chat/completions` with sampling, `stop`, and `max_tokens`. |
| `sh examples/stream.sh` | SSE streaming `/v1/chat/completions` (`curl -fsSN`) with `stream_options.include_usage`. |
| `sh examples/responses.sh` | Valid `/v1/responses` SSE call (`stream: true`, `store: false`, `max_output_tokens`). |
| `sh examples/tools.sh` | Function tool declaration (`tool_choice: "auto"`) on `/v1/chat/completions`. |
| `sh examples/json-schema.sh` | Grammar-constrained `response_format.json_schema` decoding. |
| `sh examples/vision.sh [image.png]` | Inline `data:` PNG/JPEG vision on `/v1/chat/completions` (requires Inkling `--mmproj`). |
| `sh examples/embeddings.sh` | Batched `POST /v1/embeddings` with Matryoshka `dimensions` (requires `--embed-model`). |

Example targeting an Inkling server on another port:

```sh
SLIPSTONE_URL=http://127.0.0.1:8080 SLIPSTONE_MODEL=inkling-2-mini sh examples/stream.sh
```

See [docs/api.md](../docs/api.md) for the full parameter reference, bounded `logprobs` (`top_logprobs: 0..=20`), `GET /v1/stats` telemetry, `X-Slipstone-Usage` response metering, `X-Slipstone-Scope` cache/session isolation, `X-Slipstone-Cache-Policy` (`SafeKV`), `X-Slipstone-Adapter` hot-swap LoRA, `--deterministic`, optional `x402` v2 payment headers, opt-in `--max-sessions` (`store: true` / `previous_response_id`) session resume, and the OpenAI Python SDK snippet.
