# Running slipstone as a Service (TLS, systemd, launchd)

`slipstone serve` speaks plain HTTP, runs one active GPU generation behind a bounded FIFO queue (up to 64 concurrent sockets), and is designed for single-tenant or trusted-LAN use behind a TLS reverse proxy (see [SECURITY.md](../SECURITY.md)).

Keep `slipstone serve` bound to `127.0.0.1:8080`, set `SLIPSTONE_API_KEY` via an environment file (never on the command line), and terminate TLS in a reverse proxy on the same host.

## 1. TLS reverse proxy (Caddy)

See [contrib/Caddyfile](../contrib/Caddyfile). Set `flush_interval -1` so SSE streaming chunks are forwarded immediately without buffering, and rely on your proxy for TLS and per-client connection limits:

```caddyfile
llm.example.com {
    reverse_proxy 127.0.0.1:8080 {
        flush_interval -1
    }
}
```

## 2. Linux (`systemd`)

1. Generate a bearer key (16 to 512 bytes of printable ASCII, no spaces):
   ```sh
   install -d -m 700 /etc/slipstone
   printf 'SLIPSTONE_API_KEY=%s\n' "$(openssl rand -hex 24)" | sudo tee /etc/slipstone/env >/dev/null
   sudo chmod 600 /etc/slipstone/env
   ```
2. Copy [contrib/slipstone.service](../contrib/slipstone.service) to `/etc/systemd/system/slipstone.service`, edit `User=`, `ExecStart=`, and `--model`, then enable it:
   ```sh
   sudo systemctl daemon-reload
   sudo systemctl enable --now slipstone.service
   ```

`slipstone serve` installs its `SIGINT`/`SIGTERM` handler after model load: on `systemctl stop`, new requests receive `503 shutting_down`, waiting clients disconnect cleanly, and the in-flight request finishes before exit.

## 3. macOS (`launchd`)

Copy [contrib/ai.thulite.slipstone.plist](../contrib/ai.thulite.slipstone.plist) to `~/Library/LaunchAgents/ai.thulite.slipstone.plist`, adjust the binary, model, and log paths, then load it:

```sh
launchctl bootstrap "gui/$(id -u)" ~/Library/LaunchAgents/ai.thulite.slipstone.plist
```

## 4. Embedding under a parent supervisor (`--stdin-shutdown`)

If another local process launches `slipstone serve` as a managed child, pass `--stdin-shutdown`. slipstone exits cleanly as soon as its stdin pipe closes, even if the parent terminates unexpectedly.

## 5. Monitoring, snapshots, adapters, sessions, and optional `x402` v2

- **Health vs telemetry:** `GET /health` stays unauthenticated for reverse-proxy and supervisor liveness probes (and includes `"deterministic": true` when `--deterministic` is active). `GET /v1/stats` returns operational metrics without waiting on the active generation lock (queue depth, request/token/prefix-cache counters, `deterministic`, `cache_policy`, `adapters`, optional `.slipsnap` `snapshot_cache` and `x402` counters, mean TTFT, decode tok/s, speculative acceptance rate, active sessions, and process RSS / macOS `phys_footprint` / CUDA VRAM) and requires `Authorization: Bearer <key>` whenever `SLIPSTONE_API_KEY` is configured. Every `200 OK` generation response also emits an integer-only `X-Slipstone-Usage` header for gateway metering.
- **Pre-flight supply-chain scanning (`--scan-policy`):** Pass `--scan-policy strict` (or run `slipstone scan --strict <model>` in CI/deployment scripts) to audit model metadata, chat templates, and bundled files before loading weights.
- **Opt-in session resume & watermark rollover (`--max-sessions`, `--soft-reset-watermark`, `--soft-reset-keep-tail`):** Stateless by default (`--max-sessions 0`). Pass `--max-sessions <1..=256>` to allow `/v1/responses` clients to use `"store": true` and `"previous_response_id"` for bounded in-memory token-ID continuation without re-tokenizing prior assistant turns. For long-running agent loops, optionally add `--soft-reset-watermark <tokens>` (and `--soft-reset-keep-tail <tokens>`, default `watermark / 2`) so sessions crossing the watermark discard older complete turns past the preserved system/BOS/effort prefix without severing tool-call pairs (`0` = off by default).
- **`.slipsnap` disk hibernation, `SafeKV`, & `X-Slipstone-Scope` (Bonsai):** Create an owner-only `0700` directory (e.g. `install -d -m 700 /var/lib/slipstone/snaps`, writable via `ReadWritePaths=` under `systemd`'s `ProtectSystem=strict`) and pass `--prefix-codec balanced --snapshot-dir /var/lib/slipstone/snaps --snapshot-dir-mib 2048`. When serving multiple caller scopes behind a trusted gateway, inject `X-Slipstone-Scope: <64-hex>` at the proxy so live GPU reuse, RAM/disk `.slipsnap` caches, and `/v1/responses` sessions stay isolated per scope; optionally enable `--public-system-cache` and `--prefix-timing-floor-ms <N>` to control shared system-prompt caching and cache-hit TTFT timing floors.
- **Hot-swap LoRA adapters (`--adapter-dir`, Bonsai):** Store PEFT or GGUF adapters in an owner-only `0700` directory (e.g. `install -d -m 700 /var/lib/slipstone/adapters`) and pass `--adapter-dir /var/lib/slipstone/adapters --max-adapters 8`. Adapter digests are folded into the effective prefix-cache and session scope automatically, and `200 OK` responses emit unsigned `X-Slipstone-Base-Digest` / `X-Slipstone-Adapter-Digest` receipt headers.
- **Optional `x402` v2 payments (`--x402-*`):** Strictly off by default. Keep the local facilitator adapter on loopback (`127.0.0.1` / `[::1]`), supply any `SLIPSTONE_X402_FACILITATOR_TOKEN` via the `0600` environment file (never on the command line), and for open pay-per-request endpoints put a TLS reverse proxy in front of loopback Slipstone that forwards `POST /v1/responses` and `POST /v1/chat/completions` while restricting `GET /v1/stats` (see [docs/api.md](api.md) and [SECURITY.md](../SECURITY.md)).
