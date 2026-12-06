// Ported from Ollama's mlxrunner/tokenizer/tokenizer_added.go (MIT licence), see LICENSE-ollama.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "a one-to-one port of Go's trie walk: indices stay below the input's length, as in the Go code"
)]

use std::collections::HashMap;

/// `encodeChunk`.
#[derive(Clone, Default, PartialEq, Eq)]
pub(crate) struct EncodeChunk {
    pub(crate) text: String,
    pub(crate) is_special: bool,
}

impl std::fmt::Debug for EncodeChunk {
    /// The length only: a chunk is a piece of the text being encoded.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncodeChunk")
            .field("text", &crate::go_json::ByteCount(self.text.len()))
            .field("is_special", &self.is_special)
            .finish()
    }
}

/// `addedTokenMatcher`: a byte trie, built at load time and read-only during encoding.
/// Matching walks token prefixes rather than rescanning the remaining input for every added
/// token after each match.
///
/// One level per byte of the longest added token, which a tokenizer file sets: cloned and
/// dropped with a heap stack, not recursion, and its `Debug` prints only a count.
#[derive(Default)]
pub(crate) struct AddedTokenMatcher {
    pub(crate) children: HashMap<u8, AddedTokenMatcher>,
    /// Original content, even when the matching spelling is normalized.
    token: String,
}

impl Clone for AddedTokenMatcher {
    /// Copied level by level with a heap stack of (source, place) pairs, not recursion.
    fn clone(&self) -> Self {
        let mut out = Self::default();
        {
            let mut stack: Vec<(&Self, &mut Self)> = vec![(self, &mut out)];
            while let Some((src, place)) = stack.pop() {
                place.token.clone_from(&src.token);
                place.children = src.children.keys().map(|&b| (b, Self::default())).collect();
                for (b, child) in &mut place.children {
                    if let Some(from) = src.children.get(b) {
                        stack.push((from, child));
                    }
                }
            }
        }
        out
    }
}

impl Drop for AddedTokenMatcher {
    /// Dropped with a heap stack, not recursion.
    fn drop(&mut self) {
        let mut stack: Vec<Self> = self.children.drain().map(|(_, m)| m).collect();
        while let Some(mut m) = stack.pop() {
            stack.extend(m.children.drain().map(|(_, c)| c));
        }
    }
}

impl std::fmt::Debug for AddedTokenMatcher {
    /// The number of first bytes only, never recursion.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AddedTokenMatcher({} first bytes)", self.children.len())
    }
}

impl AddedTokenMatcher {
    /// `add`.
    pub(crate) fn add(&mut self, pattern: &str, token: &str) {
        if pattern.is_empty() {
            return;
        }
        let mut m = self;
        for &b in pattern.as_bytes() {
            m = m.children.entry(b).or_default();
        }
        if m.token.is_empty() {
            token.clone_into(&mut m.token);
        }
    }

    /// `split`: the longest match at the earliest position, repeatedly.
    pub(crate) fn split(&self, s: &str) -> Vec<EncodeChunk> {
        if s.is_empty() {
            return Vec::new();
        }
        if self.children.is_empty() {
            return vec![EncodeChunk {
                text: s.to_owned(),
                is_special: false,
            }];
        }

        let b = s.as_bytes();
        let mut result = Vec::new();
        let mut start = 0;
        let mut i = 0;
        while i < b.len() {
            let (mut end, mut token) = (i, "");
            let mut node = self;
            for (j, byte) in b.iter().enumerate().skip(i) {
                match node.children.get(byte) {
                    None => break,
                    Some(next) => node = next,
                }
                if !node.token.is_empty() {
                    (end, token) = (j + 1, node.token.as_str());
                }
            }
            if token.is_empty() {
                i += 1;
                continue;
            }
            // Keep the longest match at the earliest position.
            if start < i {
                result.push(EncodeChunk {
                    text: lossy(&b[start..i]),
                    is_special: false,
                });
            }
            result.push(EncodeChunk {
                text: token.to_owned(),
                is_special: true,
            });
            (i, start) = (end, end);
        }
        if start < b.len() {
            result.push(EncodeChunk {
                text: lossy(&b[start..]),
                is_special: false,
            });
        }
        result
    }
}

/// The pieces between matches start and end at a matched token's edges, and every added token
/// is whole UTF-8, so each piece is too; the conversion never replaces anything.
fn lossy(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}
