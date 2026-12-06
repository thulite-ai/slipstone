// Ported from Ollama's mlxrunner/tokenizer/tokenizer_bpe.go (MIT licence), see LICENSE-ollama.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    reason = "a one-to-one port of Go's heap and linked nodes: every index is a node or heap slot below its vector's length, as in the Go code"
)]

#[cfg(test)]
use super::decode::go_lossy;
use super::{Tokenizer, TokenizerType};

/// Initial capacity of the reusable node and candidate-pair vectors in [`BpeMergeScratch`],
/// matching Go's `make(..., 0, 32)` (`tokenizer_bpe.go:71,110`).
const BPE_INITIAL_CAP: usize = 32;

/// `bpeMergeNode`: byte span `[start..end)` into the encoded piece (`end == start` once merged
/// away). `prev` is -1 before the first node and `next` the node count after the last, as in Go.
#[derive(Clone, Copy)]
struct BpeMergeNode {
    start: usize,
    end: usize,
    prev: isize,
    next: usize,
}

/// `bpePair`: a candidate merge of adjacent nodes `left` (`[..mid)`) and `right` (`[mid..end)`).
#[derive(Clone, Copy, Default)]
struct BpePair {
    left: usize,
    right: usize,
    mid: usize,
    end: usize,
    rank: usize,
}

/// `bpePairHeap`: pairs by value, the lowest rank first and, at equal rank, the leftmost.
#[derive(Default)]
struct BpePairHeap(Vec<BpePair>);

impl BpePairHeap {
    fn less(&self, i: usize, j: usize) -> bool {
        let (a, b) = (self.0[i], self.0[j]);
        a.rank < b.rank || (a.rank == b.rank && a.left < b.left)
    }

    fn push(&mut self, pair: BpePair) {
        self.0.push(pair);
        let mut i = self.0.len() - 1;
        while i > 0 {
            let parent = (i - 1) / 2;
            if !self.less(i, parent) {
                break;
            }
            self.0.swap(i, parent);
            i = parent;
        }
    }

    fn pop(&mut self) -> BpePair {
        let last = self.0.len() - 1;
        self.0.swap(0, last);
        let pair = self.0.pop().unwrap_or_default();
        let mut i = 0;
        while 2 * i + 1 < self.0.len() {
            let mut child = 2 * i + 1;
            if child + 1 < self.0.len() && self.less(child + 1, child) {
                child += 1;
            }
            if !self.less(child, i) {
                break;
            }
            self.0.swap(i, child);
            i = child;
        }
        pair
    }
}

/// Reusable scratch buffers for [`Tokenizer::encode_bpe_merge_str`]: keeps the node vector, pair
/// heap, and `"left right"` lookup key across pieces so BPE performs zero heap allocations per
/// rune, per candidate pair, or per merge.
pub(crate) struct BpeMergeScratch {
    nodes: Vec<BpeMergeNode>,
    pairs: BpePairHeap,
    key_buf: String,
    #[cfg(test)]
    pub(crate) total_pieces: u64,
    #[cfg(test)]
    pub(crate) merge_pieces: u64,
    #[cfg(test)]
    pub(crate) merge_ns: u64,
    #[cfg(test)]
    pub(crate) track_merge_time: bool,
}

impl BpeMergeScratch {
    pub(crate) fn new() -> Self {
        Self {
            nodes: Vec::new(),
            pairs: BpePairHeap::default(),
            key_buf: String::new(),
            #[cfg(test)]
            total_pieces: 0,
            #[cfg(test)]
            merge_pieces: 0,
            #[cfg(test)]
            merge_ns: 0,
            #[cfg(test)]
            track_merge_time: false,
        }
    }

    fn reserve_initial(&mut self) {
        if self.nodes.capacity() == 0 {
            self.nodes.reserve(BPE_INITIAL_CAP);
        }
        if self.pairs.0.capacity() == 0 {
            self.pairs.0.reserve(BPE_INITIAL_CAP);
        }
        if self.key_buf.capacity() == 0 {
            self.key_buf.reserve(BPE_INITIAL_CAP);
        }
    }
}

/// Reusable scratch buffers for `encode_chunk_into_with_scratch` and `encode_bpe_merge_str`.
pub(crate) struct BpeScratch {
    pub(crate) encoded_buf: String,
    pub(crate) merge: BpeMergeScratch,
}

impl BpeScratch {
    pub(crate) fn new() -> Self {
        Self {
            encoded_buf: String::new(),
            merge: BpeMergeScratch::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn capacities(&self) -> [usize; 4] {
        [
            self.encoded_buf.capacity(),
            self.merge.nodes.capacity(),
            self.merge.pairs.0.capacity(),
            self.merge.key_buf.capacity(),
        ]
    }
}

impl Tokenizer {
    /// `encodeBPEMerge`: merges the lowest-rank valid pair, breaking ties left to right. Only
    /// neighboring pairs need to be rechecked after each merge.
    #[cfg(test)]
    pub(crate) fn encode_bpe_merge(&self, encoded: &[u8], ids: &mut Vec<i32>) {
        if encoded.is_empty() {
            return;
        }

        let mut scratch = BpeMergeScratch::new();
        // Normalize malformed UTF-8 to replacement runes before using byte offsets.
        if let Ok(s) = std::str::from_utf8(encoded) {
            self.encode_bpe_merge_str(s, ids, &mut scratch);
        } else {
            let lossy = go_lossy(encoded);
            self.encode_bpe_merge_str(&lossy, ids, &mut scratch);
        }
    }

    fn bpe_pairwise(
        &self,
        encoded: &str,
        nodes: &[BpeMergeNode],
        key_buf: &mut String,
        left: isize,
        right: usize,
    ) -> Option<BpePair> {
        let left = usize::try_from(left).ok()?;
        if right >= nodes.len() {
            return None;
        }
        let (ln, rn) = (nodes[left], nodes[right]);
        if ln.end == ln.start || rn.end == rn.start {
            return None;
        }

        let left_token = &encoded[ln.start..ln.end];
        let right_token = &encoded[rn.start..rn.end];
        key_buf.clear();
        key_buf.push_str(left_token);
        key_buf.push(' ');
        key_buf.push_str(right_token);
        let rank = *self.vocab.merges.get(key_buf.as_str())?;

        // Merged tokens remain contiguous spans of the encoded input.
        let value = &encoded[ln.start..rn.end];
        if !self.vocab.reverse.contains_key(value) {
            return None;
        }

        Some(BpePair {
            left,
            right,
            mid: ln.end,
            end: rn.end,
            rank,
        })
    }

    fn emit_single_token(&self, token: &str, ids: &mut Vec<i32>) {
        if let Some(&id) = self.vocab.reverse.get(token) {
            ids.push(id);
        } else {
            self.append_byte_fallback(ids, token);
        }
    }

    /// `encodeBPEMerge` over already-valid UTF-8 text, reusing `scratch` across pieces.
    pub(crate) fn encode_bpe_merge_str(
        &self,
        encoded: &str,
        ids: &mut Vec<i32>,
        scratch: &mut BpeMergeScratch,
    ) {
        let mut chars = encoded.chars();
        if chars.next().is_none() {
            return;
        }
        // A single-scalar piece has zero candidate pairs: skip the merge buffers and go straight
        // to the reverse-map / byte-fallback lookup the survivor loop would perform.
        if chars.next().is_none() {
            self.emit_single_token(encoded, ids);
            return;
        }

        #[cfg(test)]
        let started = {
            scratch.merge_pieces = scratch.merge_pieces.saturating_add(1);
            scratch.track_merge_time.then(std::time::Instant::now)
        };

        scratch.reserve_initial();
        scratch.nodes.clear();
        scratch.pairs.0.clear();
        for (offset, r) in encoded.char_indices() {
            let i = scratch.nodes.len();
            scratch.nodes.push(BpeMergeNode {
                start: offset,
                end: offset + r.len_utf8(),
                prev: isize::try_from(i).unwrap_or(isize::MAX) - 1,
                next: i + 1,
            });
        }

        for i in 0..scratch.nodes.len().saturating_sub(1) {
            if let Some(pair) = self.bpe_pairwise(
                encoded,
                &scratch.nodes,
                &mut scratch.key_buf,
                isize::try_from(i).unwrap_or(-1),
                i + 1,
            ) {
                scratch.pairs.push(pair);
            }
        }

        while !scratch.pairs.0.is_empty() {
            let pair = scratch.pairs.pop();
            let (left, right) = (scratch.nodes[pair.left], scratch.nodes[pair.right]);
            if left.end == left.start || right.end == right.start {
                continue;
            }
            if left.next != pair.right || usize::try_from(right.prev).ok() != Some(pair.left) {
                continue;
            }
            if left.end != pair.mid || right.end != pair.end {
                continue;
            }

            let right_next = right.next;
            scratch.nodes[pair.left].end = right.end;
            scratch.nodes[pair.right].end = right.start;
            scratch.nodes[pair.left].next = right_next;
            if right_next < scratch.nodes.len() {
                scratch.nodes[right_next].prev = isize::try_from(pair.left).unwrap_or(-1);
            }

            if let Some(p) = self.bpe_pairwise(
                encoded,
                &scratch.nodes,
                &mut scratch.key_buf,
                scratch.nodes[pair.left].prev,
                pair.left,
            ) {
                scratch.pairs.push(p);
            }
            if let Some(p) = self.bpe_pairwise(
                encoded,
                &scratch.nodes,
                &mut scratch.key_buf,
                isize::try_from(pair.left).unwrap_or(-1),
                scratch.nodes[pair.left].next,
            ) {
                scratch.pairs.push(p);
            }
        }

        for &node in &scratch.nodes {
            if node.end == node.start {
                continue;
            }
            self.emit_single_token(&encoded[node.start..node.end], ids);
        }

        #[cfg(test)]
        if let Some(t0) = started {
            let elapsed = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            scratch.merge_ns = scratch.merge_ns.saturating_add(elapsed);
        }
    }

    /// `appendByteFallback`.
    pub(crate) fn append_byte_fallback(&self, ids: &mut Vec<i32>, token: &str) {
        if self.typ == TokenizerType::Bpe {
            for r in token.chars() {
                if let Some(b) = decode_byte_level_rune(r) {
                    let id = self.vocab.byte_tokens[usize::from(b)];
                    if id >= 0 {
                        ids.push(id);
                    }
                }
            }
            return;
        }

        // SentencePiece fallback uses the UTF-8 bytes for <0xNN> tokens.
        for &b in token.as_bytes() {
            let id = self.vocab.byte_tokens[usize::from(b)];
            if id >= 0 {
                ids.push(id);
            }
        }
    }
}

/// `decodeByteLevelRune`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "Go's byte(r) on a rune this match has bounded to one byte's range"
)]
pub(crate) fn decode_byte_level_rune(r: char) -> Option<u8> {
    let r = r as u32;
    match r {
        0x00..=0xff => Some(r as u8),
        0x0100 => Some(0x00),
        0x0143 => Some(0xad),
        0x0101..=0x0120 => Some((r - 0x0100) as u8),
        0x0121..=0x0142 => Some((r - 0x00a2) as u8),
        _ => None,
    }
}
