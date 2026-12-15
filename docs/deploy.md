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

## 5. Monitoring and stateful sessions

- **Health vs telemetry:** `GET /health` stays unauthenticated for reverse-proxy and supervisor liveness probes. `GET /v1/stats` returns operational metrics without waiting on the active generation lock (queue depth, request/token/prefix-cache counters, mean TTFT, decode tok/s, speculative acceptance rate, active sessions, and process RSS / macOS `phys_footprint` / CUDA VRAM) and requires `Authorization: Bearer <key>` whenever `SLIPSTONE_API_KEY` is configured.
- **Opt-in session resume (`--max-sessions`):** Stateless by default (`--max-sessions 0`). Pass `--max-sessions <1..=256>` to allow `/v1/responses` clients to use `"store": true` and `"previous_response_id"` for bounded in-memory token-ID continuation without re-tokenizing prior assistant turns.
