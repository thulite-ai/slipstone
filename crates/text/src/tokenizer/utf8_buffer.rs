// Ported from Ollama's mlxrunner/utf8_buffer.go (MIT licence), see LICENSE-ollama: the rule the
// Go engine streams decoded token bytes by, so a scalar split across tokens waits for its end.
//
// Go hands an invalid byte on inside its string; a Rust string cannot hold one, so each such
// byte is U+FFFD here, which is what Go's JSON writer shows a client for it.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "a one-to-one port of Go's scan: offsets stay within the buffer"
)]

use super::decode::{go_lossy, utf8_len};

/// `flushValidUTF8Prefix`: returns and consumes the longest valid UTF-8 prefix currently
/// buffered, leaving any incomplete trailing bytes in place.
pub fn flush_valid_utf8_prefix(b: &mut Vec<u8>) -> String {
    if b.is_empty() {
        return String::new();
    }

    let prefix = valid_utf8_prefix_len(b);
    if prefix == 0 {
        return String::new();
    }

    let text = go_lossy(&b[..prefix]);
    b.drain(..prefix);
    text
}

/// `validUTF8PrefixLen`.
fn valid_utf8_prefix_len(bytes: &[u8]) -> usize {
    let mut i = 0;
    let mut prefix = 0;
    while i < bytes.len() {
        let size = utf8_len(&bytes[i..]);
        if size == 0 {
            if !full_rune(&bytes[i..]) {
                break;
            }

            // Invalid UTF-8 byte; consume one byte to guarantee forward progress.
            i += 1;
            prefix = i;
            continue;
        }

        i += size;
        prefix = i;
    }

    prefix
}

/// `utf8.FullRune`: whether `p` begins with a full encoding of a rune (an invalid encoding counts
/// as full: it decodes as one error rune of width 1).
fn full_rune(p: &[u8]) -> bool {
    let Some(&lead) = p.first() else {
        return false;
    };
    let need = match lead {
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => return true,
    };
    if p.len() >= need {
        return true;
    }
    // Short: it is full only if a byte present already shows the encoding invalid.
    let (lo, hi) = match lead {
        0xe0 => (0xa0, 0xbf),
        0xed => (0x80, 0x9f),
        0xf0 => (0x90, 0xbf),
        0xf4 => (0x80, 0x8f),
        _ => (0x80, 0xbf),
    };
    if let Some(&b1) = p.get(1)
        && !(lo..=hi).contains(&b1)
    {
        return true;
    }
    if let Some(&b2) = p.get(2)
        && !(0x80..=0xbf).contains(&b2)
    {
        return true;
    }
    false
}
