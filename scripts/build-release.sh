#!/bin/sh
# build-release.sh: build the release binary with local paths mapped out of
# it, then fail if its strings still hold an absolute home path.
#
#   sh scripts/build-release.sh           build and scan target/release/slipstone
#   SLIPSTONE_LEAK_EXTRA=FILE sh ...      also scan the binary for the extended
#                                         regexes in FILE (one per line,
#                                         case-insensitive; keep FILE outside
#                                         the repository)
#
# rustc writes source paths into panic locations. With the rust-src
# component installed it writes the standard library's as the local copy
# under the toolchain directory (in the user's home) rather than as
# /rustc/<commit>/...; the remaps below put them back, and map the
# checkout, CARGO_HOME and HOME too. They replace any rustflags from Cargo
# configuration or RUSTFLAGS for this build (CARGO_ENCODED_RUSTFLAGS).
# Exit 0: built and clean. Exit 1: a hit (each printed) or a failed build/scan.
set -eu

cd "$(dirname "$0")/.."

sysroot=$(rustc --print sysroot)
commit=$(rustc -vV | sed -n 's/^commit-hash: //p')
if [ -z "$commit" ]; then
    echo "build-release: rustc reports no commit hash" >&2
    exit 1
fi
root=$(pwd -P)
sep=$(printf '\037')
flags=""
add() { flags="${flags:+$flags$sep}--remap-path-prefix=$1=$2"; }
# When several prefixes match, rustc applies the last: general ones first.
if [ -n "${HOME:-}" ]; then
    add "$HOME" "~"
    add "${CARGO_HOME:-$HOME/.cargo}" "/cargo"
elif [ -n "${CARGO_HOME:-}" ]; then
    add "$CARGO_HOME" "/cargo"
fi
add "$root" "."
add "$sysroot" "/rustc/$commit"
add "$sysroot/lib/rustlib/src/rust" "/rustc/$commit"

CARGO_ENCODED_RUSTFLAGS=$flags cargo build --release --locked

bin=${CARGO_TARGET_DIR:-target}/release/slipstone
if [ ! -f "$bin" ]; then
    echo "build-release: no binary at $bin" >&2
    exit 1
fi

tmp_strings=$(mktemp "${TMPDIR:-/tmp}/slipstone-strings.XXXXXX")
trap 'rm -f "$tmp_strings"' EXIT
strings -a -n 4 "$bin" > "$tmp_strings"

scan_strings() { # $1: grep flags, $2: pattern
    rc=0
    out=$(grep $1 -e "$2" -- "$tmp_strings") || rc=$?
    if [ "$rc" -eq 0 ]; then
        printf '%s\n' "$out" | sort -u
    elif [ "$rc" -ne 1 ]; then
        echo "build-release: grep failed (exit $rc) for pattern: $2" >&2
        exit 1
    fi
}

hits=$(scan_strings -E '/home/|/Users/')
if [ -n "${SLIPSTONE_LEAK_EXTRA:-}" ]; then
    while IFS= read -r p; do
        [ -n "$p" ] || continue
        more=$(scan_strings -iE "$p")
        if [ -n "$more" ]; then
            hits="${hits:+$hits
}$more"
        fi
    done < "$SLIPSTONE_LEAK_EXTRA"
fi
if [ -n "$hits" ]; then
    printf '%s\n' "$hits"
    echo "build-release: $(printf '%s\n' "$hits" | wc -l | tr -d ' ') hit(s) in $bin" >&2
    exit 1
fi
echo "build-release: $bin ($(wc -c < "$bin" | tr -d ' ') bytes), no home paths"
