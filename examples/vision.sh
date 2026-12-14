#!/bin/sh
# Inline data: URL vision on POST /v1/chat/completions (requires Inkling serve --mmproj).
# Usage: sh examples/vision.sh [path/to/image.png|image.jpg]
set -eu

URL="${SLIPSTONE_URL:-http://127.0.0.1:8080}"
MODEL="${SLIPSTONE_MODEL:-inkling-2-mini}"

curl -fsS "$URL/health" >/dev/null

if [ $# -ge 1 ]; then
  IMG_PATH="$1"
  case "$IMG_PATH" in
    *.jpg|*.JPG|*.jpeg|*.JPEG) MIME="image/jpeg" ;;
    *) MIME="image/png" ;;
  esac
  B64="$(base64 < "$IMG_PATH" | tr -d '\r\n')"
else
  # Built-in 16x16 blue-left / yellow-right test PNG.
  MIME="image/png"
  B64="iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAG0lEQVR4nGNgiHqGFX29xIAVMYxqGNUwfDUAAF8ig5DSivJvAAAAAElFTkSuQmCC"
fi

set -- curl -fsS "$URL/v1/chat/completions" -H "Content-Type: application/json"
if [ -n "${SLIPSTONE_API_KEY:-}" ]; then
  set -- "$@" -H "Authorization: Bearer $SLIPSTONE_API_KEY"
fi

"$@" -d "$(cat <<EOF
{
  "model": "$MODEL",
  "max_tokens": 128,
  "temperature": 0.0,
  "reasoning_effort": "low",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Name the main colors visible in this image in a few words."},
        {"type": "image_url", "image_url": {"url": "data:${MIME};base64,${B64}"}}
      ]
    }
  ]
}
EOF
)"
printf '\n'
