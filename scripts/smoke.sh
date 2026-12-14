#!/bin/sh
# Self-cleaning CPU-only smoke test: records two synthetic Recurloop traces
# into a temporary directory, inspects the first as JSON, and checks bit-exact
# equality. Requires no GPU and no model weights.
set -eu

BIN="${1:-./target/release/slipstone}"
if [ ! -x "$BIN" ]; then
  echo "smoke: executable not found at $BIN (build first with: cargo build --release)" >&2
  exit 2
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/slipstone-smoke.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT INT TERM

"$BIN" --help >/dev/null
"$BIN" trace record --model recurloop-synthetic --backend cpu --precision bf16 --out "$TMP/a.sliptrace"
"$BIN" trace record --model recurloop-synthetic --backend cpu --precision bf16 --out "$TMP/b.sliptrace"
"$BIN" trace inspect "$TMP/a.sliptrace" --json >/dev/null
"$BIN" trace compare "$TMP/a.sliptrace" "$TMP/b.sliptrace" --abs 0 --rel 0
echo "smoke: ok ($BIN)"
