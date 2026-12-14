#!/bin/sh
# Streaming POST /v1/responses (requires stream: true, store: false, max_output_tokens).
set -eu

URL="${SLIPSTONE_URL:-http://127.0.0.1:8080}"
MODEL="${SLIPSTONE_MODEL:-bonsai-2.5-27b}"

curl -fsS "$URL/health" >/dev/null

set -- curl -fsSN "$URL/v1/responses" -H "Content-Type: application/json"
if [ -n "${SLIPSTONE_API_KEY:-}" ]; then
  set -- "$@" -H "Authorization: Bearer $SLIPSTONE_API_KEY"
fi

"$@" -d "$(cat <<EOF
{
  "model": "$MODEL",
  "stream": true,
  "store": false,
  "max_output_tokens": 128,
  "temperature": 0.0,
  "reasoning": {"effort": "none"},
  "input": [
    {"role": "user", "content": "Reply with one concise sentence defining PTX."}
  ]
}
EOF
)"
printf '\n'
