// Ported from Ollama's mlxrunner/tokenizer/tokenizer_encode.go (MIT licence), see LICENSE-ollama.
//
// Go encodes inputs from 4 KiB with enough chunks on several goroutines and joins the results
// in order; the ids are the same either way (Go's TestEncodeDeterministicAcrossGOMAXPROCS), and
// this port keeps the sequential path only.

use std::sync::OnceLock;

use super::added::EncodeChunk;
use super::bpe::BpeScratch;
use super::regex::RegexScratch;
use super::{BYTE_TO_RUNE, ParallelCutMode, Tokenizer, TokenizerType, unicode};

const PARALLEL_CUT_MIN_BYTES: usize = 16_384;
const PARALLEL_CUT_MAX_WORKERS: usize = 8;

fn cached_parallel_workers() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(PARALLEL_CUT_MAX_WORKERS)
    })
}

/// Finds up to `num_workers - 1` zero-copy safe byte cut offsets inside `text`.
/// Returns strictly increasing offsets starting with `0` and ending with `text.len()`.
fn find_safe_cuts(text: &str, mode: ParallelCutMode, num_workers: usize) -> Vec<usize> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut cuts = Vec::with_capacity(num_workers.saturating_add(1));
    cuts.push(0);
    if mode == ParallelCutMode::None || num_workers < 2 || len < PARALLEL_CUT_MIN_BYTES {
        cuts.push(len);
        return cuts;
    }
    let is_safe_cut = |idx: usize| -> bool {
        if idx == 0 || idx >= len {
            return false;
        }
        let Some(&prev) = bytes.get(idx.saturating_sub(1)) else {
            return false;
        };
        let Some(&next) = bytes.get(idx) else {
            return false;
        };
        if prev != b'\n' || !next.is_ascii_alphabetic() {
            return false;
        }
        match mode {
            ParallelCutMode::None => false,
            ParallelCutMode::AnyNewlineLetter => true,
            ParallelCutMode::NonWsNewlineLetter => {
                idx >= 2
                    && bytes
                        .get(idx.saturating_sub(2))
                        .is_some_and(|&b| (0x21..=0x7e).contains(&b))
            }
        }
    };

    let slice_len = len.checked_div(num_workers).unwrap_or(0);
    let min_gap = slice_len >> 2;
    let mut last_cut = 0_usize;
    for k in 1..num_workers {
        let target = len.saturating_mul(k).checked_div(num_workers).unwrap_or(0);
        let lo = last_cut.saturating_add(min_gap).max(1);
        let hi = len.saturating_sub(min_gap.max(1));
        if target < lo || target > hi {
            continue;
        }
        let max_radius = target.saturating_sub(lo).max(hi.saturating_sub(target));
        let mut found = None;
        for d in 0..=max_radius {
            if let Some(right) = target.checked_add(d)
                && right <= hi
                && is_safe_cut(right)
            {
                found = Some(right);
                break;
            }
            if d > 0
                && let Some(left) = target.checked_sub(d)
                && left >= lo
                && is_safe_cut(left)
            {
                found = Some(left);
                break;
            }
        }
        if let Some(cut) = found {
            cuts.push(cut);
            last_cut = cut;
        }
    }
    cuts.push(len);
    cuts
}

/// Test-only counters reported by the Linux bench (`RULINGS-1` sections 1 and 2) and allocation
/// guards (`RULINGS-2` F2).
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EncodeStats {
    pub(crate) total_pieces: u64,
    pub(crate) merge_pieces: u64,
    pub(crate) merge_ns: u64,
    pub(crate) overflow_spills: u64,
    pub(crate) bpe_capacities: [usize; 4],
}

enum SliceWork<'s> {
    Spawned(std::thread::ScopedJoinHandle<'s, Vec<i32>>),
    Inline(&'s str),
}

impl Tokenizer {
    /// `normalize`.
    pub(crate) fn normalize(&self, s: &str) -> String {
        let mut s = if self.normalize_nfc {
            unicode::nfc(s)
        } else {
            s.to_owned()
        };
        if self.normalize_spaces {
            s = s.replace(' ', "▁");
        }
        s
    }

    /// Streams each pretokenized `&str` piece of `part` without allocating a `String` per piece,
    /// reusing `regex_scratch` across matches.
    pub(crate) fn for_each_part_piece(
        &self,
        part: &str,
        regex_scratch: &mut RegexScratch,
        mut f: impl FnMut(&str),
    ) {
        let Some(stages) = &self.pretokenizer else {
            if let Some(m) = &self.metaspace
                && m.split
            {
                let mut start = 0;
                for (i, r) in part.char_indices() {
                    if i > 0 && r == '▁' {
                        if let Some(piece) = part.get(start..i) {
                            f(piece);
                        }
                        start = i;
                    }
                }
                if let Some(piece) = part.get(start..) {
                    f(piece);
                }
                return;
            }
            f(part);
            return;
        };

        match stages.as_slice() {
            [] => f(part),
            [only] => only.split_for_each(part, regex_scratch, f),
            stages => {
                if stages.iter().any(|s| s.prefix_space) {
                    let mut parts = vec![part.to_owned()];
                    let mut next = Vec::new();
                    for stage in stages {
                        next.clear();
                        for text in &parts {
                            stage.split_for_each(text, regex_scratch, |p| next.push(p.to_owned()));
                        }
                        std::mem::swap(&mut parts, &mut next);
                    }
                    for text in &parts {
                        f(text);
                    }
                } else if let Some((last, head)) = stages.split_last() {
                    let mut pieces: Vec<&str> = vec![part];
                    let mut next: Vec<&str> = Vec::new();
                    for stage in head {
                        next.clear();
                        for text in &pieces {
                            stage.split_borrowed_into(text, regex_scratch, &mut next);
                        }
                        std::mem::swap(&mut pieces, &mut next);
                    }
                    for text in &pieces {
                        last.split_for_each(text, regex_scratch, &mut f);
                    }
                }
            }
        }
    }

    /// `forEachPartChunk` (test helper preserving `Vec<EncodeChunk>` shape for existing fixtures).
    #[cfg(test)]
    pub(crate) fn for_each_part_chunk(&self, part: &str, mut f: impl FnMut(EncodeChunk)) {
        let mut scratch = RegexScratch::new();
        self.for_each_part_piece(part, &mut scratch, |piece| f(chunk(piece)));
    }

    fn prepare_parts(&self, s: &str, match_added: bool) -> Vec<EncodeChunk> {
        // Match normalized=false tokens first so normalization cannot change their
        // identity. Normalized tokens match anywhere in the remaining text, before
        // pretokenizer prefixes are inserted.
        let mut parts = if match_added {
            self.special_token_matcher.split(s)
        } else if s.is_empty() {
            Vec::new()
        } else {
            vec![chunk(s)]
        };
        for part in &mut parts {
            if !part.is_special {
                part.text = self.normalize(&part.text);
            }
        }
        if match_added && !self.normalized_token_matcher.children.is_empty() {
            let mut normalized = Vec::new();
            for part in parts {
                if part.is_special {
                    normalized.push(part);
                } else {
                    normalized.extend(self.normalized_token_matcher.split(&part.text));
                }
            }
            parts = normalized;
        }
        if let Some(m) = &self.metaspace {
            for (i, part) in parts.iter_mut().enumerate() {
                if part.is_special {
                    continue;
                }
                part.text = part.text.replace(' ', "▁");
                if (m.prepend_scheme == "always" || (m.prepend_scheme == "first" && i == 0))
                    && !part.text.starts_with('▁')
                {
                    part.text.insert(0, '▁');
                }
            }
        }
        parts
    }

    /// `Encode`: text to token ids, with the BOS token first when `add_bos` and one is set.
    #[must_use]
    pub fn encode(&self, s: &str, add_bos: bool) -> Vec<i32> {
        self.encode_with_added_matching(s, add_bos, true)
    }

    /// Encode through normalization, splitting, and BPE with added-token matching
    /// disabled. Added-token spellings follow the same vocabulary and merge rules
    /// as the surrounding text.
    #[must_use]
    pub fn encode_as_text(&self, s: &str, add_bos: bool) -> Vec<i32> {
        self.encode_with_added_matching(s, add_bos, false)
    }

    fn encode_part_into(
        &self,
        part: &str,
        ids: &mut Vec<i32>,
        regex_scratch: &mut RegexScratch,
        bpe_scratch: &mut BpeScratch,
    ) {
        if part.len() >= PARALLEL_CUT_MIN_BYTES && self.parallel_cut_mode != ParallelCutMode::None {
            let num_workers = cached_parallel_workers();
            if num_workers >= 2 {
                let cuts = find_safe_cuts(part, self.parallel_cut_mode, num_workers);
                let num_slices = cuts.len().saturating_sub(1);
                if num_slices >= 2 {
                    let results: Vec<Vec<i32>> = std::thread::scope(|scope| {
                        let mut slices: Vec<&str> = Vec::with_capacity(num_slices);
                        for pair in cuts.windows(2) {
                            if let Some(&[start, end]) = <[usize; 2]>::try_from(pair).ok().as_ref()
                                && let Some(slice) = part.get(start..end)
                            {
                                slices.push(slice);
                            }
                        }
                        let mut work: Vec<SliceWork<'_>> = Vec::with_capacity(slices.len());
                        let mut iter = slices.into_iter();
                        let first = iter.next();
                        if let Some(slice) = first {
                            work.push(SliceWork::Inline(slice));
                        }
                        for slice in iter {
                            match std::thread::Builder::new().spawn_scoped(scope, move || {
                                let mut r_scratch = RegexScratch::new();
                                let mut b_scratch = BpeScratch::new();
                                let mut out = Vec::with_capacity(slice.len() >> 2);
                                self.for_each_part_piece(slice, &mut r_scratch, |piece| {
                                    self.encode_chunk_into_with_scratch(
                                        piece,
                                        &mut out,
                                        &mut b_scratch,
                                    );
                                });
                                out
                            }) {
                                Ok(handle) => work.push(SliceWork::Spawned(handle)),
                                Err(_) => work.push(SliceWork::Inline(slice)),
                            }
                        }
                        let mut outputs: Vec<Vec<i32>> = Vec::with_capacity(work.len());
                        for item in work {
                            match item {
                                SliceWork::Inline(slice) => {
                                    let mut out = Vec::with_capacity(slice.len() >> 2);
                                    self.for_each_part_piece(slice, regex_scratch, |piece| {
                                        self.encode_chunk_into_with_scratch(
                                            piece,
                                            &mut out,
                                            bpe_scratch,
                                        );
                                    });
                                    outputs.push(out);
                                }
                                SliceWork::Spawned(handle) => match handle.join() {
                                    Ok(out) => outputs.push(out),
                                    Err(payload) => std::panic::resume_unwind(payload),
                                },
                            }
                        }
                        outputs
                    });
                    let extra: usize = results.iter().map(Vec::len).sum();
                    ids.reserve(extra);
                    for r in results {
                        ids.extend(r);
                    }
                    return;
                }
            }
        }
        self.for_each_part_piece(part, regex_scratch, |piece| {
            self.encode_chunk_into_with_scratch(piece, ids, bpe_scratch);
        });
    }

    /// Encode a sequence of template/content [`crate::renderers::PromptSegment`]s,
    /// matching special/added tokens only inside `Control` segments and encoding
    /// `Text` segments with added-token matching disabled.
    #[must_use]
    pub fn encode_segments(
        &self,
        segments: &[crate::renderers::PromptSegment],
        add_bos: bool,
    ) -> Vec<i32> {
        let mut ids = Vec::new();
        if add_bos && self.vocab.bos >= 0 {
            ids.push(self.vocab.bos);
        }
        let mut regex_scratch = RegexScratch::new();
        let mut bpe_scratch = BpeScratch::new();
        for seg in segments {
            let (s, match_added) = match seg {
                crate::renderers::PromptSegment::Control(s) => (s.as_str(), true),
                crate::renderers::PromptSegment::Text(s) => (s.as_str(), false),
            };
            let parts = self.prepare_parts(s, match_added);
            for part in &parts {
                if part.is_special {
                    if let Some(&id) = self.special_tokens.get(&part.text) {
                        ids.push(id);
                    }
                    continue;
                }
                self.encode_part_into(&part.text, &mut ids, &mut regex_scratch, &mut bpe_scratch);
            }
        }
        ids
    }

    fn encode_with_added_matching(&self, s: &str, add_bos: bool, match_added: bool) -> Vec<i32> {
        let parts = self.prepare_parts(s, match_added);
        let mut ids = Vec::new();
        let mut regex_scratch = RegexScratch::new();
        let mut bpe_scratch = BpeScratch::new();
        for part in &parts {
            if part.is_special {
                if let Some(&id) = self.special_tokens.get(&part.text) {
                    ids.push(id);
                }
                continue;
            }
            self.encode_part_into(&part.text, &mut ids, &mut regex_scratch, &mut bpe_scratch);
        }

        if add_bos && self.vocab.bos >= 0 {
            ids.insert(0, self.vocab.bos);
        }
        ids
    }

    /// Test-only strictly sequential encoder for exact differential parity against parallel
    /// cut-point encoding.
    #[cfg(test)]
    pub(crate) fn encode_serial_for_test(&self, s: &str, add_bos: bool) -> Vec<i32> {
        let parts = self.prepare_parts(s, true);
        let mut ids = Vec::new();
        let mut regex_scratch = RegexScratch::new();
        let mut bpe_scratch = BpeScratch::new();
        for part in &parts {
            if part.is_special {
                if let Some(&id) = self.special_tokens.get(&part.text) {
                    ids.push(id);
                }
                continue;
            }
            self.for_each_part_piece(&part.text, &mut regex_scratch, |piece| {
                self.encode_chunk_into_with_scratch(piece, &mut ids, &mut bpe_scratch);
            });
        }
        if add_bos && self.vocab.bos >= 0 {
            ids.insert(0, self.vocab.bos);
        }
        ids
    }

    /// Test-only helper running the exact production `encode` path while returning merge-loop
    /// share and regex window-spill statistics.
    #[cfg(test)]
    pub(crate) fn encode_with_stats(
        &self,
        s: &str,
        add_bos: bool,
        track_merge_time: bool,
    ) -> (Vec<i32>, EncodeStats) {
        let parts = self.prepare_parts(s, true);
        let mut ids = Vec::new();
        let mut regex_scratch = RegexScratch::new();
        let mut bpe_scratch = BpeScratch::new();
        bpe_scratch.merge.track_merge_time = track_merge_time;
        for part in &parts {
            if part.is_special {
                if let Some(&id) = self.special_tokens.get(&part.text) {
                    ids.push(id);
                }
                continue;
            }
            self.for_each_part_piece(&part.text, &mut regex_scratch, |piece| {
                self.encode_chunk_into_with_scratch(piece, &mut ids, &mut bpe_scratch);
            });
        }
        if add_bos && self.vocab.bos >= 0 {
            ids.insert(0, self.vocab.bos);
        }
        let stats = EncodeStats {
            total_pieces: bpe_scratch.merge.total_pieces,
            merge_pieces: bpe_scratch.merge.merge_pieces,
            merge_ns: bpe_scratch.merge.merge_ns,
            overflow_spills: regex_scratch.overflow_spills,
            bpe_capacities: bpe_scratch.capacities(),
        };
        (ids, stats)
    }

    /// Test-only candidate parallel piece encoder (matching Go `tokenizer_encode.go:110-186`:
    /// splits only the collected pretokenized pieces slice, never inside a piece, and joins worker
    /// results in order) used by the Linux bench to measure whether threading beats serial encode.
    #[cfg(test)]
    pub(crate) fn encode_parallel_candidate(&self, s: &str, add_bos: bool) -> Vec<i32> {
        const MAX_ENCODE_WORKERS: usize = 8;
        const ENCODE_PARALLEL_MIN_INPUT_BYTES: usize = 4_096;
        const ENCODE_PARALLEL_MIN_CHUNKS_PER_WORKER: usize = 256;

        if s.len() < ENCODE_PARALLEL_MIN_INPUT_BYTES {
            return self.encode(s, add_bos);
        }
        let parts = self.prepare_parts(s, true);
        let mut regex_scratch = RegexScratch::new();
        let mut all_chunks: Vec<(String, bool)> = Vec::new();
        for part in &parts {
            if part.is_special {
                all_chunks.push((part.text.clone(), true));
                continue;
            }
            self.for_each_part_piece(&part.text, &mut regex_scratch, |piece| {
                all_chunks.push((piece.to_owned(), false));
            });
        }
        let avail = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_ENCODE_WORKERS);
        let num_workers = avail.min(all_chunks.len());
        if num_workers < 2
            || all_chunks.len() < num_workers.saturating_mul(ENCODE_PARALLEL_MIN_CHUNKS_PER_WORKER)
        {
            let mut ids = Vec::new();
            let mut bpe_scratch = BpeScratch::new();
            for (text, is_special) in &all_chunks {
                if *is_special {
                    if let Some(&id) = self.special_tokens.get(text) {
                        ids.push(id);
                    }
                } else {
                    self.encode_chunk_into_with_scratch(text, &mut ids, &mut bpe_scratch);
                }
            }
            if add_bos && self.vocab.bos >= 0 {
                ids.insert(0, self.vocab.bos);
            }
            return ids;
        }
        let chunks_per = all_chunks.len().div_ceil(num_workers);
        let mut results: Vec<Vec<i32>> = vec![Vec::new(); num_workers];
        std::thread::scope(|scope| {
            for (slot, slice) in results.iter_mut().zip(all_chunks.chunks(chunks_per)) {
                scope.spawn(move || {
                    let mut bpe_scratch = BpeScratch::new();
                    for (text, is_special) in slice {
                        if *is_special {
                            if let Some(&id) = self.special_tokens.get(text) {
                                slot.push(id);
                            }
                        } else {
                            self.encode_chunk_into_with_scratch(text, slot, &mut bpe_scratch);
                        }
                    }
                });
            }
        });
        let total_ids: usize = results.iter().map(Vec::len).sum();
        let mut ids = Vec::with_capacity(total_ids.saturating_add(usize::from(add_bos)));
        if add_bos && self.vocab.bos >= 0 {
            ids.push(self.vocab.bos);
        }
        for r in results {
            ids.extend(r);
        }
        ids
    }

    /// `encodeChunkInto`: appends a chunk's tokens, by the BPE merge algorithm for both BPE and
    /// `SentencePiece` tokenization, reusing `scratch` across pieces.
    #[allow(
        clippy::indexing_slicing,
        reason = "256-entry tables indexed by a byte"
    )]
    pub(crate) fn encode_chunk_into_with_scratch(
        &self,
        s: &str,
        ids: &mut Vec<i32>,
        scratch: &mut BpeScratch,
    ) {
        if s.is_empty() {
            return;
        }

        #[cfg(test)]
        {
            scratch.merge.total_pieces = scratch.merge.total_pieces.saturating_add(1);
        }

        // Apply encoding transformation
        // SentencePiece: replace space with ▁
        // BPE: convert bytes using precomputed table (GPT-2 byte-level encoding)
        let encoded: &str = if self.typ == TokenizerType::SentencePiece {
            let encoded = if s == " " {
                "▁"
            } else if s.contains(' ') {
                scratch.encoded_buf.clear();
                scratch.encoded_buf.reserve(s.len());
                for ch in s.chars() {
                    if ch == ' ' {
                        scratch.encoded_buf.push('▁');
                    } else {
                        scratch.encoded_buf.push(ch);
                    }
                }
                scratch.encoded_buf.as_str()
            } else {
                s
            };
            // A whole-vocabulary match can bypass ranked merges only when the model
            // requests it. Otherwise a higher-priority pair may split that same word.
            if (self.ignore_merges || encoded.chars().count() == 1)
                && let Some(&id) = self.vocab.reverse.get(encoded)
            {
                ids.push(id);
                return;
            }
            encoded
        } else {
            let bytes = s.as_bytes();
            if let [b] = bytes {
                let id = self.vocab.byte_level_ids[usize::from(*b)];
                if id >= 0 {
                    ids.push(id);
                    return;
                }
                // Single-byte miss: transform into a 4-byte stack buffer so neither `encoded_buf`
                // nor the BPE merge buffers allocate.
                let mut utf8 = [0u8; 4];
                let encoded = BYTE_TO_RUNE[usize::from(*b)].encode_utf8(&mut utf8);
                self.encode_bpe_merge_str(encoded, ids, &mut scratch.merge);
                return;
            }
            // Printable non-space ASCII bytes (0x21..=0x7E) map to themselves in BYTE_TO_RUNE,
            // so whole-piece hits and BPE inputs in that range need no encoded_buf allocation.
            let encoded = if bytes.iter().all(|&b| (0x21..=0x7e).contains(&b)) {
                s
            } else {
                scratch.encoded_buf.clear();
                scratch.encoded_buf.reserve(bytes.len().saturating_mul(2));
                for &b in bytes {
                    scratch.encoded_buf.push(BYTE_TO_RUNE[usize::from(b)]);
                }
                scratch.encoded_buf.as_str()
            };
            // In BPE byte-level encoding every input byte maps to one scalar, so
            // `encoded.chars().count() == 1` iff `bytes.len() == 1`.
            if (self.ignore_merges || bytes.len() == 1)
                && let Some(&id) = self.vocab.reverse.get(encoded)
            {
                ids.push(id);
                return;
            }
            encoded
        };

        self.encode_bpe_merge_str(encoded, ids, &mut scratch.merge);
    }
}

fn chunk(text: &str) -> EncodeChunk {
    EncodeChunk {
        text: text.to_owned(),
        is_special: false,
    }
}
