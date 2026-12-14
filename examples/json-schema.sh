#!/bin/sh
# Grammar-constrained JSON Schema decoding on POST /v1/chat/completions.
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
  "temperature": 0.0,
  "reasoning_effort": "none",
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "gpu_summary",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "backend": {"type": "string"},
          "zero_deps": {"type": "boolean"},
          "crates": {"type": "integer"}
        },
        "required": ["backend", "zero_deps", "crates"],
        "additionalProperties": false
      }
    }
  },
  "messages": [
    {"role": "user", "content": "Return JSON with backend=\"cuda\", zero_deps=true, and crates=3."}
  ]
}
EOF
)"
printf '\n'
