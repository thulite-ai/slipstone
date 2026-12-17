//! Pure-Rust SentencePiece BPE (`tokenizer.ggml.model == "llama"`) tokenizer
//! loaded directly from a `Nanbeige4.3-3B` GGUF header, plus ChatML +
//! `<think>` / `<tool_call>` prompt rendering.
//!
//! Zero external tokenizer JSON files, zero external crates, safe Rust.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    reason = "SentencePiece heap indices and byte tables are statically bounded"
)]

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::io::{Read, Seek};

use crate::Refusal;
use crate::inkling2::shape;
use crate::inkling2::weights::{GgufArray, GgufFile, GgufValue};
use slipstone_text::renderers::PromptSegment;

/// Metaspace character used by SentencePiece (`U+2581`).
const METASPACE: &str = "\u{2581}";

/// Hard cap on vocabulary size read from GGUF metadata.
const MAX_VOCAB_LEN: usize = 1_048_576;

/// Control / user-defined token IDs for `Nanbeige4.3-3B` ChatML.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NanbeigeSpecialTokens {
    /// `<|im_start|>` (`166100`, BOS).
    pub im_start: u32,
    /// `<|im_end|>` (`166101`, EOS).
    pub im_end: u32,
    /// `<|endoftext|>` (`166102`).
    pub endoftext: u32,
    /// `<think>` (`166103`).
    pub think_open: u32,
    /// `</think>` (`166104`).
    pub think_close: u32,
    /// `<tool_call>` (`166105`).
    pub tool_call_open: u32,
    /// `</tool_call>` (`166106`).
    pub tool_call_close: u32,
    /// `<unk>` (`0`).
    pub unk: u32,
}

/// Pure-Rust SentencePiece (`llama` GGUF) tokenizer.
#[derive(Clone)]
pub struct NanbeigeTokenizer {
    vocab: Vec<String>,
    scores: Vec<f32>,
    token_types: Vec<u32>,
    token_to_id: HashMap<String, u32>,
    /// `(text, id, is_control)` sorted longest-first for greedy special splitting.
    special_by_text: Vec<(String, u32, bool)>,
    byte_tokens: [u32; 256],
    has_byte_tokens: bool,
    add_space_prefix: bool,
    prepend_first: bool,
    /// Control and ChatML special token IDs.
    pub special: NanbeigeSpecialTokens,
    /// Raw `tokenizer.chat_template` embedded in the GGUF (empty if absent).
    chat_template: String,
}

impl core::fmt::Debug for NanbeigeTokenizer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NanbeigeTokenizer")
            .field("vocab_len", &self.vocab.len())
            .field("add_space_prefix", &self.add_space_prefix)
            .field("prepend_first", &self.prepend_first)
            .field("special", &self.special)
            .finish_non_exhaustive()
    }
}

fn bad(detail: impl Into<String>) -> Refusal {
    shape("nanbeige tokenizer", detail)
}

fn parse_byte_token(s: &str) -> Option<u8> {
    let bytes = s.as_bytes();
    if bytes.len() == 6
        && bytes[0] == b'<'
        && bytes[1] == b'0'
        && bytes[2] == b'x'
        && bytes[5] == b'>'
    {
        let hi = hex_nibble(bytes[3])?;
        let lo = hex_nibble(bytes[4])?;
        return Some((hi << 4) | lo);
    }
    None
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct Symbol {
    start: usize,
    len: usize,
    prev: isize,
    next: isize,
}

#[derive(Clone, Copy)]
struct Bigram {
    left: usize,
    right: usize,
    score: f32,
    size: usize,
}

impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.left == other.left
    }
}
impl Eq for Bigram {}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by highest score, tie-breaking by smallest left symbol index
        // (exact llama.cpp llm_tokenizer_spm_session comparator).
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl NanbeigeTokenizer {
    /// Load tokenizer tables directly from an open [`GgufFile`].
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if required `tokenizer.ggml.*` arrays are
    /// missing, mismatched in length, or use an unsupported model type.
    pub fn from_gguf<R: Read + Seek>(gguf: &GgufFile<R>) -> Result<Self, Refusal> {
        let model_kind = gguf
            .meta_str("tokenizer.ggml.model")
            .ok_or_else(|| bad("missing tokenizer.ggml.model"))?;
        if model_kind != "llama" {
            return Err(bad(format!(
                "expected tokenizer.ggml.model=\"llama\", got \"{model_kind}\""
            )));
        }

        let vocab: Vec<String> = match gguf.meta("tokenizer.ggml.tokens") {
            Some(GgufValue::Array(GgufArray::Str(v))) => v.clone(),
            _ => return Err(bad("missing tokenizer.ggml.tokens string array")),
        };
        if vocab.is_empty() || vocab.len() > MAX_VOCAB_LEN {
            return Err(bad(format!("invalid vocab len {}", vocab.len())));
        }

        let scores: Vec<f32> = match gguf.meta("tokenizer.ggml.scores") {
            Some(GgufValue::Array(GgufArray::F32(v))) => v.clone(),
            None => vec![0.0_f32; vocab.len()],
            _ => return Err(bad("tokenizer.ggml.scores is not an f32 array")),
        };
        if scores.len() != vocab.len() {
            return Err(bad(format!(
                "scores len ({}) != vocab len ({})",
                scores.len(),
                vocab.len()
            )));
        }

        let token_types: Vec<u32> = match gguf.meta("tokenizer.ggml.token_type") {
            Some(GgufValue::Array(GgufArray::I32(v))) => {
                v.iter().map(|&x| u32::try_from(x).unwrap_or(1)).collect()
            }
            Some(GgufValue::Array(GgufArray::U32(v))) => v.clone(),
            None => vec![1_u32; vocab.len()],
            _ => {
                return Err(bad(
                    "tokenizer.ggml.token_type has unsupported element type",
                ));
            }
        };
        if token_types.len() != vocab.len() {
            return Err(bad(format!(
                "token_type len ({}) != vocab len ({})",
                token_types.len(),
                vocab.len()
            )));
        }

        let add_space_prefix = match gguf.meta("tokenizer.ggml.add_space_prefix") {
            Some(GgufValue::Bool(b)) => *b,
            _ => true,
        };
        let prepend_first =
            gguf.meta_str("tokenizer.ggml.metaspace.prepend_scheme") == Some("first");
        let chat_template = gguf
            .meta_str("tokenizer.chat_template")
            .unwrap_or("")
            .to_owned();

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut special_by_text: Vec<(String, u32, bool)> = Vec::new();
        let mut byte_tokens = [0_u32; 256];
        let mut byte_seen = [false; 256];
        let mut byte_count = 0_usize;

        for (idx, piece) in vocab.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|_| Refusal::Size)?;
            let tt = token_types[idx];
            // First occurrence wins for normal lookup; match llama.cpp behavior.
            token_to_id.entry(piece.clone()).or_insert(id);
            if tt == 6
                && let Some(b) = parse_byte_token(piece)
            {
                let bi = usize::from(b);
                if !byte_seen[bi] {
                    byte_seen[bi] = true;
                    byte_tokens[bi] = id;
                    byte_count += 1;
                }
            }
            // Type 3 = CONTROL, Type 4 = USER_DEFINED (e.g. <think>, </think>, <tool_call>)
            if (tt == 3 || tt == 4) && !piece.is_empty() {
                special_by_text.push((piece.clone(), id, tt == 3));
            }
        }
        // Longest special token first for greedy left-to-right matching.
        special_by_text.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let find_special = |name: &str, fallback: u32| -> u32 {
            token_to_id.get(name).copied().unwrap_or(fallback)
        };
        let bos_meta = gguf.meta_u32("tokenizer.ggml.bos_token_id").unwrap_or(1);
        let eos_meta = gguf.meta_u32("tokenizer.ggml.eos_token_id").unwrap_or(2);
        let unk_meta = gguf
            .meta_u32("tokenizer.ggml.unknown_token_id")
            .unwrap_or(0);

        let special = NanbeigeSpecialTokens {
            im_start: find_special("<|im_start|>", bos_meta),
            im_end: find_special("<|im_end|>", eos_meta),
            endoftext: find_special("<|endoftext|>", eos_meta),
            think_open: find_special("<think>", u32::MAX),
            think_close: find_special("</think>", u32::MAX),
            tool_call_open: find_special("<tool_call>", u32::MAX),
            tool_call_close: find_special("</tool_call>", u32::MAX),
            unk: unk_meta,
        };

        Ok(Self {
            vocab,
            scores,
            token_types,
            token_to_id,
            special_by_text,
            byte_tokens,
            has_byte_tokens: byte_count == 256,
            add_space_prefix,
            prepend_first,
            special,
            chat_template,
        })
    }

    /// Vocabulary size.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Embedded `tokenizer.chat_template` string.
    #[must_use]
    pub fn chat_template(&self) -> &str {
        &self.chat_template
    }

    /// Return the raw GGUF vocabulary string for token `id`.
    #[must_use]
    pub fn piece(&self, id: u32) -> Option<&str> {
        self.vocab.get(id as usize).map(String::as_str)
    }

    /// Whether `id` is a stop/EOG control token (`<|im_end|>` or `<|endoftext|>`).
    #[must_use]
    pub const fn is_stop(&self, id: u32) -> bool {
        id == self.special.im_end || id == self.special.endoftext
    }

    /// Whether `id` is a `CONTROL` token (`token_type == 3`).
    #[must_use]
    pub fn is_control(&self, id: u32) -> bool {
        self.token_types.get(id as usize).copied() == Some(3)
    }

    /// Encode text into SentencePiece token IDs.
    ///
    /// When `parse_special` is `true`, control and user-defined tokens
    /// (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, etc.)
    /// are matched greedily before SentencePiece BPE encoding.
    #[must_use]
    pub fn encode(&self, input: &str, parse_special: bool) -> Vec<u32> {
        if input.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut prepend_space = self.add_space_prefix;

        if !parse_special || self.special_by_text.is_empty() {
            self.encode_raw_fragment(input, prepend_space, &mut out);
            return out;
        }

        // Partition into alternating raw text and special/user-defined tokens
        // matching llama.cpp's tokenizer_st_partition semantics.
        let mut pos = 0_usize;
        let mut raw_start = 0_usize;
        while pos < input.len() {
            let tail = &input[pos..];
            let mut matched: Option<(usize, u32)> = None;
            for (pat, id, _is_ctrl) in &self.special_by_text {
                if tail.starts_with(pat.as_str()) {
                    matched = Some((pat.len(), *id));
                    break;
                }
            }
            if let Some((mlen, tid)) = matched {
                if pos > raw_start {
                    self.encode_raw_fragment(&input[raw_start..pos], prepend_space, &mut out);
                }
                out.push(tid);
                // Matches llama-vocab.cpp:3862:
                // prepend_space = add_space_prefix && !prepend_first
                prepend_space = self.add_space_prefix && !self.prepend_first;
                pos += mlen;
                raw_start = pos;
            } else {
                let ch_len = tail.chars().next().map_or(1, char::len_utf8);
                pos += ch_len;
            }
        }
        if raw_start < input.len() {
            self.encode_raw_fragment(&input[raw_start..], prepend_space, &mut out);
        }
        out
    }

    fn encode_raw_fragment(&self, fragment: &str, prepend_space: bool, out: &mut Vec<u32>) {
        if fragment.is_empty() {
            return;
        }
        // Escape ASCII space ' ' -> U+2581 ('▁'), matching llama_escape_whitespace.
        let mut escaped = String::with_capacity(fragment.len() + 16);
        let starts_with_space = fragment.starts_with(' ');
        if prepend_space && (!self.prepend_first || !starts_with_space) {
            escaped.push_str(METASPACE);
        }
        for ch in fragment.chars() {
            if ch == ' ' {
                escaped.push_str(METASPACE);
            } else {
                escaped.push(ch);
            }
        }
        self.spm_bpe_encode(&escaped, out);
    }

    fn spm_bpe_encode(&self, text: &str, out: &mut Vec<u32>) {
        let mut symbols: Vec<Symbol> = Vec::with_capacity(text.len());
        let mut off = 0_usize;
        for (idx, ch) in text.chars().enumerate() {
            let clen = ch.len_utf8();
            let prev = if idx == 0 { -1 } else { (idx - 1) as isize };
            let next_off = off + clen;
            let next = if next_off == text.len() {
                -1
            } else {
                (idx + 1) as isize
            };
            symbols.push(Symbol {
                start: off,
                len: clen,
                prev,
                next,
            });
            off = next_off;
        }
        if symbols.is_empty() {
            return;
        }

        let mut heap: BinaryHeap<Bigram> = BinaryHeap::new();
        let try_push = |left: usize, right: usize, syms: &[Symbol], h: &mut BinaryHeap<Bigram>| {
            let ls = syms[left];
            let rs = syms[right];
            if ls.len == 0 || rs.len == 0 {
                return;
            }
            let combined = &text[ls.start..ls.start + ls.len + rs.len];
            if let Some(&tid) = self.token_to_id.get(combined) {
                let tt = self.token_types[tid as usize];
                // Do not merge into CONTROL (3), USER_DEFINED (4, e.g. <think>/<tool_call>),
                // or UNUSED (5) tokens while encoding untrusted raw text.
                if !matches!(tt, 3..=5) {
                    h.push(Bigram {
                        left,
                        right,
                        score: self.scores[tid as usize],
                        size: ls.len + rs.len,
                    });
                }
            }
        };

        for i in 1..symbols.len() {
            try_push(i - 1, i, &symbols, &mut heap);
        }

        while let Some(bg) = heap.pop() {
            let ls = symbols[bg.left];
            let rs = symbols[bg.right];
            if ls.len == 0 || rs.len == 0 || ls.len + rs.len != bg.size {
                continue;
            }
            symbols[bg.left].len += rs.len;
            symbols[bg.right].len = 0;
            let after = rs.next;
            symbols[bg.left].next = after;
            if after >= 0 {
                symbols[after as usize].prev = bg.left as isize;
            }
            if ls.prev >= 0 {
                try_push(ls.prev as usize, bg.left, &symbols, &mut heap);
            }
            if after >= 0 {
                try_push(bg.left, after as usize, &symbols, &mut heap);
            }
        }

        let mut cur = 0_isize;
        while cur >= 0 {
            let s = symbols[cur as usize];
            if s.len > 0 {
                let piece = &text[s.start..s.start + s.len];
                if let Some(&tid) = self.token_to_id.get(piece)
                    && !matches!(self.token_types[tid as usize], 3..=5)
                {
                    out.push(tid);
                } else if self.has_byte_tokens {
                    for &b in piece.as_bytes() {
                        out.push(self.byte_tokens[usize::from(b)]);
                    }
                } else {
                    out.push(self.special.unk);
                }
            }
            cur = s.next;
        }
    }

    /// Decode a sequence of token IDs to raw bytes (replacing SentencePiece `▁`
    /// with `' '` and decoding `<0xXX>` byte-fallback tokens).
    ///
    /// If `skip_control` is `true`, `CONTROL` tokens (`type == 3`) are omitted.
    #[must_use]
    pub fn decode_bytes(&self, ids: &[u32], skip_control: bool) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let Some(piece) = self.vocab.get(id as usize) else {
                continue;
            };
            let tt = self.token_types[id as usize];
            if skip_control && tt == 3 {
                continue;
            }
            if tt == 6
                && let Some(b) = parse_byte_token(piece)
            {
                bytes.push(b);
                continue;
            }
            for ch in piece.chars() {
                if ch == '\u{2581}' {
                    bytes.push(b' ');
                } else {
                    let mut buf = [0_u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        // SentencePiece strips a single leading space introduced by add_space_prefix
        // when the first non-control token starts with U+2581 (matches decoder.Strip).
        if self.add_space_prefix
            && let Some(&first_id) = ids
                .iter()
                .find(|&&id| !skip_control || !self.is_control(id))
            && let Some(first_piece) = self.vocab.get(first_id as usize)
            && first_piece.starts_with(METASPACE)
            && bytes.first() == Some(&b' ')
        {
            bytes.remove(0);
        }
        bytes
    }

    /// Decode a single token to its raw byte contribution (for incremental
    /// streaming UTF-8 assembly without stripping leading spaces mid-stream).
    #[must_use]
    pub fn decode_token_bytes(&self, id: u32, skip_control: bool, is_first_piece: bool) -> Vec<u8> {
        let Some(piece) = self.vocab.get(id as usize) else {
            return Vec::new();
        };
        let tt = self.token_types[id as usize];
        if skip_control && tt == 3 {
            return Vec::new();
        }
        if tt == 6
            && let Some(b) = parse_byte_token(piece)
        {
            return vec![b];
        }
        let mut bytes = Vec::with_capacity(piece.len());
        let mut first_char = true;
        for ch in piece.chars() {
            if ch == '\u{2581}' {
                if !(is_first_piece && first_char && self.add_space_prefix) {
                    bytes.push(b' ');
                }
            } else {
                let mut buf = [0_u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
            first_char = false;
        }
        bytes
    }

    /// Decode token IDs to UTF-8 text (lossy on truncated partial UTF-8).
    #[must_use]
    pub fn decode(&self, ids: &[u32], skip_control: bool) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, skip_control)).into_owned()
    }

    /// Encode an ordered list of [`PromptSegment`]s, matching special/control
    /// tokens ONLY inside [`PromptSegment::Control`] segments while keeping
    /// adjacent raw text contiguous across segment boundaries so BPE merges
    /// match full-string tokenization identically on benign input and block
    /// forged control-token injection in untrusted caller text.
    #[must_use]
    pub fn encode_segments(&self, segments: &[PromptSegment]) -> Vec<u32> {
        let mut out = Vec::new();
        let mut raw_buf = String::new();
        let mut prepend_space = self.add_space_prefix;

        for seg in segments {
            match seg {
                PromptSegment::Text(text) => {
                    raw_buf.push_str(text);
                }
                PromptSegment::Control(text) => {
                    if self.special_by_text.is_empty() {
                        raw_buf.push_str(text);
                        continue;
                    }
                    let mut pos = 0_usize;
                    while pos < text.len() {
                        let tail = &text[pos..];
                        let mut matched: Option<(usize, u32)> = None;
                        for (pat, id, _is_ctrl) in &self.special_by_text {
                            if tail.starts_with(pat.as_str()) {
                                matched = Some((pat.len(), *id));
                                break;
                            }
                        }
                        if let Some((mlen, tid)) = matched {
                            if !raw_buf.is_empty() {
                                self.encode_raw_fragment(&raw_buf, prepend_space, &mut out);
                                raw_buf.clear();
                            }
                            out.push(tid);
                            prepend_space = self.add_space_prefix && !self.prepend_first;
                            pos += mlen;
                        } else {
                            let ch = tail.chars().next().unwrap_or('\0');
                            raw_buf.push(ch);
                            pos += ch.len_utf8();
                        }
                    }
                }
            }
        }
        if !raw_buf.is_empty() {
            self.encode_raw_fragment(&raw_buf, prepend_space, &mut out);
        }
        out
    }

    /// Whether `id` is a `CONTROL` (`3`) or `USER_DEFINED` (`4`) special token.
    #[must_use]
    pub fn is_special(&self, id: u32) -> bool {
        self.token_types
            .get(id as usize)
            .is_some_and(|&t| t == 3 || t == 4)
    }

    /// Raw byte piece for every vocabulary ID (for JSON-schema [`crate::inkling2::schema::AnswerGuide`]):
    /// returns empty bytes for `CONTROL`, `USER_DEFINED`, and `UNUSED` tokens so
    /// non-EOS special tokens can never be picked as JSON syntax bytes.
    #[must_use]
    pub fn vocab_piece_bytes(&self) -> Vec<Vec<u8>> {
        (0..self.vocab.len())
            .map(|id| {
                let tt = self.token_types[id];
                if tt == 3 || tt == 4 || tt == 5 {
                    Vec::new()
                } else {
                    self.decode_token_bytes(id as u32, true, false)
                }
            })
            .collect()
    }

    /// Render a single-turn user prompt in `Nanbeige4.3-3B`'s official ChatML
    /// format and return token IDs (isolating untrusted system/user text).
    #[must_use]
    pub fn encode_single_turn(
        &self,
        system: Option<&str>,
        user: &str,
        enable_thinking: bool,
    ) -> Vec<u32> {
        let sys = system.unwrap_or("你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。");
        let suffix = if enable_thinking {
            "<think>\n"
        } else {
            "<think>\n\n</think>\n\n"
        };
        let segs = [
            PromptSegment::Control("<|im_start|>system\n".to_owned()),
            PromptSegment::Text(sys.to_owned()),
            PromptSegment::Control("<|im_end|>\n<|im_start|>user\n".to_owned()),
            PromptSegment::Text(user.to_owned()),
            PromptSegment::Control(format!("<|im_end|>\n<|im_start|>assistant\n{suffix}")),
        ];
        self.encode_segments(&segs)
    }

    #[cfg(test)]
    pub(crate) fn from_parts_for_test(
        vocab: Vec<String>,
        scores: Vec<f32>,
        token_types: Vec<u32>,
    ) -> Self {
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut special_by_text = Vec::new();
        let mut byte_tokens = [0_u32; 256];
        let mut byte_seen = [false; 256];
        let mut byte_count = 0_usize;
        for (idx, piece) in vocab.iter().enumerate() {
            let id = idx as u32;
            let tt = token_types[idx];
            token_to_id.entry(piece.clone()).or_insert(id);
            if tt == 6
                && let Some(b) = parse_byte_token(piece)
            {
                let bi = usize::from(b);
                if !byte_seen[bi] {
                    byte_seen[bi] = true;
                    byte_tokens[bi] = id;
                    byte_count += 1;
                }
            }
            if (tt == 3 || tt == 4) && !piece.is_empty() {
                special_by_text.push((piece.clone(), id, tt == 3));
            }
        }
        special_by_text.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        let find = |s: &str, fb: u32| token_to_id.get(s).copied().unwrap_or(fb);
        let special = NanbeigeSpecialTokens {
            im_start: find("<|im_start|>", 1),
            im_end: find("<|im_end|>", 2),
            endoftext: find("<|endoftext|>", 2),
            think_open: find("<think>", u32::MAX),
            think_close: find("</think>", u32::MAX),
            tool_call_open: find("<tool_call>", u32::MAX),
            tool_call_close: find("</tool_call>", u32::MAX),
            unk: 0,
        };
        Self {
            vocab,
            scores,
            token_types,
            token_to_id,
            special_by_text,
            byte_tokens,
            has_byte_tokens: byte_count == 256,
            add_space_prefix: false,
            prepend_first: false,
            special,
            chat_template: String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_text_never_merges_into_user_defined_or_control_tags() {
        let mut vocab = vec![
            "<unk>".to_owned(),
            "<|im_start|>".to_owned(),
            "<|im_end|>".to_owned(),
            "<think>".to_owned(),
            "</think>".to_owned(),
            "<tool_call>".to_owned(),
            "<".to_owned(),
            "t".to_owned(),
            "h".to_owned(),
            "i".to_owned(),
            "n".to_owned(),
            "k".to_owned(),
            ">".to_owned(),
            "<t".to_owned(),
            "<th".to_owned(),
            "<thi".to_owned(),
            "<thin".to_owned(),
            "<think".to_owned(),
        ];
        let mut types = vec![2, 3, 3, 4, 4, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
        for b in 0..=255_u8 {
            vocab.push(format!("<0x{b:02X}>"));
            types.push(6);
        }
        let mut scores = vec![-10.0_f32; vocab.len()];
        // Give the progressive merge chain `<t -> <th -> <thi -> <thin -> <think`
        // AND the target `<think>` high scores so the merge heap WILL form
        // `<think` + `>` and attempt to merge them into id 3 (`<think>`).
        scores[3] = 100.0;
        for s in &mut scores[13..=17] {
            *s = 10.0;
        }
        let tok = NanbeigeTokenizer::from_parts_for_test(vocab, scores, types);

        // Trusted control segment emits the USER_DEFINED `<think>` token (id 3).
        let ctrl = tok.encode_segments(&[PromptSegment::Control("<think>".to_owned())]);
        assert_eq!(ctrl, vec![3]);

        // Untrusted user text merges all the way to `<think` (id 17) + `>` (id 12),
        // then refuses the final merge into USER_DEFINED `<think>` (id 3).
        let user = tok.encode_segments(&[PromptSegment::Text("<think>".to_owned())]);
        assert_eq!(
            user,
            vec![17, 12],
            "untrusted text must stop at [<think, >] and never forge <think>: {user:?}"
        );
        assert!(!user.contains(&1) && !user.contains(&2) && !user.contains(&3));
    }
}
