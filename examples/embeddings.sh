#!/bin/sh
# OpenAI-compatible POST /v1/embeddings (batch inputs + Matryoshka dimensions).
set -eu

URL="${SLIPSTONE_URL:-http://127.0.0.1:8080}"
MODEL="${SLIPSTONE_EMBED_MODEL:-embeddinggemma-2}"
DIM="${SLIPSTONE_EMBED_DIMENSIONS:-256}"

curl -fsS "$URL/health" >/dev/null

set -- curl -fsS "$URL/v1/embeddings" -H "Content-Type: application/json"
if [ -n "${SLIPSTONE_API_KEY:-}" ]; then
  set -- "$@" -H "Authorization: Bearer $SLIPSTONE_API_KEY"
fi

"$@" -d "$(cat <<EOF
{
  "model": "$MODEL",
  "dimensions": $DIM,
  "input": [
    "task: search result | query: pure Rust GPU inference engine",
    "title: none | text: slipstone is a standalone pure-Rust GPU inference engine for CUDA and Metal 4."
  ]
}
EOF
)"
printf '\n'
