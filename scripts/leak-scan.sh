#!/bin/sh
# leak-scan.sh: fail if the tree holds things a public checkout should not:
# absolute home-directory paths, private keys and access tokens, closed-licence
# markers and email addresses other than the project's own and documentation
# examples.
#
#   sh scripts/leak-scan.sh               scan the repository
#   SLIPSTONE_LEAK_EXTRA=FILE sh ...      also scan for the extended regexes in
#                                         FILE, one per line: case-insensitive,
#                                         or case-sensitive with the prefix
#                                         "case:". Keep FILE outside the
#                                         repository; it is where a private
#                                         list of internal names belongs.
#
# The character classes below (`[A-Z ]*`, `reserve[d]`) keep each pattern from
# matching this script's own text.
# Exit 0: no hits. Exit 1: hits or scanner error (each printed as file:line:text).
set -eu

cd "$(dirname "$0")/.."

# Case-insensitive patterns.
CI_PATTERNS='proprietar[y]|all rights reserve[d]'

# Case-sensitive patterns: home directories, private keys, access tokens.
CS_PATTERNS='/(home|Users|Volumes)/[A-Za-z]
-----BEGIN [A-Z ]*PRIVATE KEY-----
\bgh[pousr]_[A-Za-z0-9]{36,}
\bgithub_pat_[A-Za-z0-9_]{22,}
\bAKIA[0-9A-Z]{16}\b
\bxox[abprs]-[A-Za-z0-9-]{10,}
\bsk-(ant-|proj-)?[A-Za-z0-9_-]{32,}
\bhf_[A-Za-z0-9]{30,}
\bAIza[0-9A-Za-z_-]{35}'

# Email addresses, except the project's own and documentation examples.
EMAIL='[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b'
EMAIL_OK='@(thulite\.ca|example\.(com|org))'

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    files=$(git ls-files -co --exclude-standard)
else
    files=$(find . -path ./target -prune -o -path ./.git -prune -o -type f -print | sed 's|^\./||')
fi

hits=0
scan() { # $1: grep flags, $2: pattern
    out=""
    while IFS= read -r f; do
        [ -f "$f" ] || continue
        rc=0
        match=$(grep -I -n -H $1 -e "$2" -- "$f") || rc=$?
        if [ "$rc" -eq 0 ]; then
            out="${out:+$out
}$match"
        elif [ "$rc" -ne 1 ]; then
            echo "leak-scan: grep failed (exit $rc) on $f for pattern: $2" >&2
            exit 1
        fi
    done <<EOF
$files
EOF
    if [ -n "$out" ]; then
        printf '%s\n' "$out"
        hits=$((hits + $(printf '%s\n' "$out" | wc -l)))
    fi
}

old_ifs=$IFS
IFS='
'
for p in $CI_PATTERNS; do scan -iE "$p"; done
for p in $CS_PATTERNS; do scan -E "$p"; done
IFS=$old_ifs

emails=""
while IFS= read -r f; do
    [ -f "$f" ] || continue
    rc=0
    found=$(grep -I -n -H -E -o -e "$EMAIL" -- "$f") || rc=$?
    if [ "$rc" -eq 0 ]; then
        erc=0
        bad=$(printf '%s\n' "$found" | grep -v -E -e "$EMAIL_OK") || erc=$?
        if [ "$erc" -eq 0 ] && [ -n "$bad" ]; then
            emails="${emails:+$emails
}$bad"
        elif [ "$erc" -ne 1 ] && [ "$erc" -ne 0 ]; then
            echo "leak-scan: email allowlist grep failed (exit $erc)" >&2
            exit 1
        fi
    elif [ "$rc" -ne 1 ]; then
        echo "leak-scan: email grep failed (exit $rc) on $f" >&2
        exit 1
    fi
done <<EOF
$files
EOF
if [ -n "$emails" ]; then
    printf '%s\n' "$emails"
    hits=$((hits + $(printf '%s\n' "$emails" | wc -l)))
fi

if [ -n "${SLIPSTONE_LEAK_EXTRA:-}" ]; then
    while IFS= read -r p; do
        case "$p" in
            '') ;;
            case:*) scan -E "${p#case:}" ;;
            *) scan -iE "$p" ;;
        esac
    done < "$SLIPSTONE_LEAK_EXTRA"
fi

if [ "$hits" -ne 0 ]; then
    echo "leak-scan: $hits hit(s)" >&2
    exit 1
fi
echo "leak-scan: 0 hits in $(printf '%s\n' "$files" | wc -l | tr -d ' ') files"
