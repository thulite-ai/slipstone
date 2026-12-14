#!/bin/sh
# Function tool calling on POST /v1/chat/completions.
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
  "tool_choice": "auto",
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Return the current weather for a city.",
        "parameters": {
          "type": "object",
          "properties": {
            "city": {"type": "string"}
          },
          "required": ["city"],
          "additionalProperties": false
        }
      }
    }
  ],
  "messages": [
    {"role": "user", "content": "What is the weather in Montreal right now?"}
  ]
}
EOF
)"
printf '\n'
