#!/bin/sh
# check-zero-deps.sh: fail unless the workspace builds from its own three
# crates alone, with no crates.io (or git) dependency of any kind.
#
#   sh scripts/check-zero-deps.sh
#
# Two independent checks: what `cargo tree` resolves for normal and build
# dependencies, and every [[package]] in Cargo.lock (which also covers
# dev-dependencies and every target).
set -eu

cd "$(dirname "$0")/.."

want='slipstone
slipstone-engine
slipstone-text'

tree=$(cargo tree --locked --offline --workspace -e normal,build \
    --prefix none --format '{p}' | sed -e 's/ .*//' -e '/^$/d' | sort -u)
if [ "$tree" != "$want" ]; then
    echo "check-zero-deps: cargo tree resolves more than the workspace:" >&2
    printf '%s\n' "$tree" >&2
    exit 1
fi

lock=$(sed -n 's/^name = "\(.*\)"$/\1/p' Cargo.lock | sort -u)
if [ "$lock" != "$want" ]; then
    echo "check-zero-deps: Cargo.lock lists packages beyond the workspace:" >&2
    printf '%s\n' "$lock" >&2
    exit 1
fi
if grep -q '^source = ' Cargo.lock; then
    echo "check-zero-deps: Cargo.lock names a registry or git source" >&2
    exit 1
fi

echo "check-zero-deps: 0 external crates (slipstone, slipstone-engine, slipstone-text)"
