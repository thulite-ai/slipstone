#!/bin/sh
# Non-streaming POST /v1/chat/completions with bounded output, sampling, and stop.
set -eu

URL="${SLIPSTONE_URL:-http://127.0.0.1:8080}"
MODEL="${SLIPSTONE_MODEL:-bonsai-2.5-27b}"

curl -fsS "$URL/health" >/dev/null

set -- curl -fsS "$URL/v1/chat/completions" -H "Content-Type: application/json"
if [ -n "${SLIPSTONE_API_KEY:-}" ]; then
  set -- "$@" -H "Authorization: Bearer $SLIPSTONE_API_KEY"
fi

"$@" -d "$(cat <<EOF
{
  "model": "$MODEL",
  "max_tokens": 128,
  "temperature": 0.7,
  "top_p": 0.95,
  "seed": 42,
  "reasoning_effort": "none",
  "stop": ["###END###"],
  "messages": [
    {"role": "user", "content": "Give a two-sentence summary of why Rust forbids data races, then write ###END###."}
  ]
}
EOF
)"
printf '\n'
