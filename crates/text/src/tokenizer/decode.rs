// Ported from Ollama's mlxrunner/tokenizer/tokenizer_decode.go (MIT licence), see LICENSE-ollama.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "a one-to-one port of Go's byte checks on a six-byte token, and rune offsets within the byte alphabet"
)]

use super::{Tokenizer, TokenizerType};

impl Tokenizer {
    /// `Decode`: token ids back to bytes. A single token's bytes need not be whole UTF-8 (a
    /// byte-level token can hold part of a scalar), so this returns bytes as Go's string does.
    /// An id past the vocabulary is skipped, as in Go; so is a negative one (Go panics).
    #[must_use]
    pub fn decode_bytes(&self, ids: &[i32]) -> Vec<u8> {
        let mut sb: Vec<u8> = Vec::new();

        for &id in ids {
            let Some(token) = usize::try_from(id)
                .ok()
                .and_then(|i| self.vocab.values.get(i))
            else {
                continue;
            };

            match self.typ {
                TokenizerType::SentencePiece => {
                    // SentencePiece style: replace ▁ with space, decode byte tokens
                    let token = token.replace('▁', " ");
                    let t = token.as_bytes();
                    // Handle byte fallback tokens like <0x0D>
                    if t.len() == 6
                        && t[0] == b'<'
                        && t[1] == b'0'
                        && t[2] == b'x'
                        && t[5] == b'>'
                        && let Some(v) = std::str::from_utf8(&t[3..5])
                            .ok()
                            .filter(|h| h.bytes().all(|b| b.is_ascii_hexdigit()))
                            .and_then(|h| u8::from_str_radix(h, 16).ok())
                    {
                        sb.push(v);
                        continue;
                    }
                    sb.extend_from_slice(t);
                }
                TokenizerType::Bpe => {
                    // GPT-2 BPE style: decode byte-level encoding
                    for r in token.chars() {
                        let mut r = r as u32;
                        match r {
                            // Mirror GGML tokenizer behavior for NULL byte.
                            // 0x00 is omitted during decode.
                            0x0100 => continue,
                            0x0143 => r = 0x00ad,
                            0x0101..=0x0120 => r -= 0x0100,
                            0x0121..=0x0142 => r -= 0x00a2,
                            _ => {}
                        }
                        // Write as byte, not UTF-8 encoded rune
                        sb.push((r & 0xff) as u8);
                    }
                }
            }
        }

        sb
    }

    /// `Decode` as text: each byte that is not part of whole UTF-8 becomes U+FFFD, which is
    /// what Go's JSON writer shows for the same bytes.
    #[must_use]
    pub fn decode(&self, ids: &[i32]) -> String {
        go_lossy(&self.decode_bytes(ids))
    }
}

/// `string(b)` read scalar by scalar as Go does: each invalid byte is one U+FFFD.
#[must_use]
pub fn go_lossy(b: &[u8]) -> String {
    let mut out = String::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let len = utf8_len(&b[i..]);
        if len == 0 {
            out.push('\u{fffd}');
            i += 1;
        } else {
            // utf8_len only reports a whole, valid scalar.
            out.push_str(std::str::from_utf8(&b[i..i + len]).unwrap_or("\u{fffd}"));
            i += len;
        }
    }
    out
}

/// The length of the valid UTF-8 scalar at the start of `b`, or 0 (Go's `RuneError`, size 1).
pub(crate) fn utf8_len(b: &[u8]) -> usize {
    let Some(&lead) = b.first() else {
        return 0;
    };
    let len = match lead {
        0x00..=0x7f => return 1,
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => return 0,
    };
    match b.get(..len) {
        Some(s) if std::str::from_utf8(s).is_ok() => len,
        _ => 0,
    }
}
