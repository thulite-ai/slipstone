#!/bin/sh
# Streaming SSE POST /v1/chat/completions with usage chunk before [DONE].
set -eu

URL="${SLIPSTONE_URL:-http://127.0.0.1:8080}"
MODEL="${SLIPSTONE_MODEL:-bonsai-2.5-27b}"

curl -fsS "$URL/health" >/dev/null

set -- curl -fsSN "$URL/v1/chat/completions" -H "Content-Type: application/json"
if [ -n "${SLIPSTONE_API_KEY:-}" ]; then
  set -- "$@" -H "Authorization: Bearer $SLIPSTONE_API_KEY"
fi

"$@" -d "$(cat <<EOF
{
  "model": "$MODEL",
  "stream": true,
  "stream_options": {"include_usage": true},
  "max_tokens": 128,
  "temperature": 0.0,
  "reasoning_effort": "none",
  "messages": [
    {"role": "user", "content": "Count from 1 to 10 separated by commas."}
  ]
}
EOF
)"
printf '\n'
