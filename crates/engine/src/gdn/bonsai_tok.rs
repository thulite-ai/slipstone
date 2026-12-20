//! Pure-Rust GPT-2 byte-level BPE tokenizer loaded directly from a
//! `Ternary-Bonsai-2.5-27B` GGUF file (`tokenizer.ggml.tokens`,
//! `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`).
//!
//! Zero external tokenizer JSON files, zero external crates, `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::doc_markdown,
    clippy::too_many_lines,
    reason = "BPE ranks and byte-to-unicode tables are statically bounded"
)]

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use slipstone_text::renderers::PromptSegment;

use crate::Refusal;
use crate::inkling2::shape;

/// Hard ceiling on GGUF tokenizer array counts (tokens, merges, token types)
/// so a malformed header cannot force an unbounded allocation before EOF.
const GGUF_ARRAY_MAX: usize = 4_000_000;

/// Upper bound on a single pre-token chunk before BPE merging (bytes).
/// Normal words are tens of bytes; splitting pathological multi-megabyte runs
/// bounds per-chunk working memory alongside the O(n log n) heap merger.
/// Safety cap on a single pretoken chunk passed to the `O(n log n)` BPE heap
/// merger (`1 MiB`), avoiding artificial 4 KiB splits that could sever legal
/// multi-byte merges while still bounding single-chunk scratch memory.
const MAX_BPE_CHUNK_BYTES: usize = 1 << 20;

/// Minimum plain-text byte length before splitting across worker threads for
/// parallel cut-point BPE encoding.
const PARALLEL_BPE_MIN_BYTES: usize = 16_384;

/// Maximum worker threads used for parallel BPE encoding.
const PARALLEL_BPE_MAX_THREADS: usize = 8;

/// Special token IDs parsed from a Bonsai 2.5 / Qwen 3.5 GGUF vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BonsaiSpecialTokens {
    /// `<|im_start|>` (`248045`).
    pub im_start: u32,
    /// `<|im_end|>` (`248046`, EOS).
    pub im_end: u32,
    /// `<|endoftext|>` (`248044`).
    pub endoftext: u32,
    /// `<think>` (`248068`).
    pub think_open: u32,
    /// `</think>` (`248069`).
    pub think_close: u32,
    /// `<tool_call>` (`248058`).
    pub tool_call_open: u32,
    /// `</tool_call>` (`248059`).
    pub tool_call_close: u32,
}

/// GPT-2 byte-level BPE tokenizer loaded straight from a GGUF header.
#[derive(Clone)]
pub struct BonsaiTokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<String, usize>,
    special_by_text: Vec<(String, u32)>,
    special_ids: Vec<bool>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    /// Key Qwen3.5 / Bonsai 2.5 control token IDs.
    pub special: BonsaiSpecialTokens,
    /// The model file's `tokenizer.chat_template` (empty when it has none).
    chat_template: String,
    /// When `tokenizer.ggml.pre == "qwen4"`, emit pre-tokens that exist verbatim
    /// in the vocabulary directly without re-running BPE merges.
    ignore_merges: bool,
}

impl core::fmt::Debug for BonsaiTokenizer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BonsaiTokenizer")
            .field("vocab_len", &self.vocab.len())
            .field("merges_len", &self.merges.len())
            .field("special", &self.special)
            .finish_non_exhaustive()
    }
}

/// Build the standard GPT-2 byte-to-Unicode bijection (`bytes_to_unicode`).
fn gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in 33_usize..=126 {
        if let Some(slot) = is_direct.get_mut(b) {
            *slot = true;
        }
    }
    for b in 161_usize..=172 {
        if let Some(slot) = is_direct.get_mut(b) {
            *slot = true;
        }
    }
    for b in 174_usize..=255 {
        if let Some(slot) = is_direct.get_mut(b) {
            *slot = true;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut next_cp = 256_u32;
    for b in 0_usize..256 {
        let ch = if is_direct.get(b).copied().unwrap_or(false) {
            char::from_u32(b as u32).unwrap_or('\0')
        } else {
            let c = char::from_u32(next_cp).unwrap_or('\0');
            next_cp += 1;
            c
        };
        if let Some(slot) = byte_to_char.get_mut(b) {
            *slot = ch;
        }
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}

fn rd_u32<R: Read>(r: &mut R) -> Result<u32, Refusal> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)
        .map_err(|_| shape("bonsai_tok", "EOF u32"))?;
    Ok(u32::from_le_bytes(b))
}

fn rd_u64<R: Read>(r: &mut R) -> Result<u64, Refusal> {
    let mut b = [0_u8; 8];
    r.read_exact(&mut b)
        .map_err(|_| shape("bonsai_tok", "EOF u64"))?;
    Ok(u64::from_le_bytes(b))
}

fn rd_str<R: Read>(r: &mut R) -> Result<String, Refusal> {
    let n = usize::try_from(rd_u64(r)?).map_err(|_| Refusal::Size)?;
    if n > 16 * 1024 * 1024 {
        return Err(shape("bonsai_tok", "string > 16 MiB"));
    }
    let mut buf = vec![0_u8; n];
    r.read_exact(&mut buf)
        .map_err(|_| shape("bonsai_tok", "EOF str"))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_scalar<R: Read + Seek>(r: &mut R, vt: u32) -> Result<(), Refusal> {
    let bytes: i64 = match vt {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            let n = rd_u64(r)?;
            r.seek(SeekFrom::Current(
                i64::try_from(n).map_err(|_| Refusal::Size)?,
            ))
            .map_err(|_| shape("bonsai_tok", "seek failed"))?;
            return Ok(());
        }
        _ => return Err(shape("bonsai_tok", "unknown GGUF value type")),
    };
    r.seek(SeekFrom::Current(bytes))
        .map_err(|_| shape("bonsai_tok", "seek failed"))?;
    Ok(())
}

fn skip_val<R: Read + Seek>(r: &mut R, vt: u32) -> Result<(), Refusal> {
    if vt == 9 {
        let et = rd_u32(r)?;
        let cnt = rd_u64(r)?;
        let fixed = match et {
            0 | 1 | 7 => Some(1_u64),
            2 | 3 => Some(2_u64),
            4..=6 => Some(4_u64),
            10..=12 => Some(8_u64),
            _ => None,
        };
        if let Some(sz) = fixed {
            let skip = i64::try_from(sz.checked_mul(cnt).ok_or(Refusal::Size)?)
                .map_err(|_| Refusal::Size)?;
            r.seek(SeekFrom::Current(skip))
                .map_err(|_| shape("bonsai_tok", "seek array failed"))?;
        } else {
            for _ in 0..cnt {
                skip_scalar(r, et)?;
            }
        }
        return Ok(());
    }
    skip_scalar(r, vt)
}

/// Split text that holds no special token into the chunks BPE merges within, by
/// the model's own rule (`tokenizer.ggml.pre = qwen35`, the pattern of its
/// tokenizer.json):
///
/// ```text
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
///  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// ```
///
/// At each place the first alternative that matches takes its match, as the
/// pattern's own engine does, so one character before a word joins it (` word`,
/// `.field`, `_name`, `(arg`), line ends join the punctuation before them
/// (`;\n`), and `'s` is one chunk. The model was trained on text cut this way; a
/// prompt cut any other way reaches it as tokens it has seldom seen. The
/// contraction letters are matched as ASCII of either case, as llama.cpp does.
fn pretokenize(text: &str) -> Vec<&str> {
    use slipstone_text::tokenizer::classes::{is_letter, is_mark, is_number, is_space};

    let word = |c: char| is_letter(c) || is_mark(c);
    let line_end = |c: char| c == '\n' || c == '\r';
    let other = |c: char| !is_space(c) && !is_letter(c) && !is_mark(c) && !is_number(c);
    // The end of the run of `class` characters that starts at byte `from`.
    let run = |from: usize, class: &dyn Fn(char) -> bool| -> usize {
        text.get(from..).map_or(from, |rest| {
            rest.char_indices()
                .find(|&(_, c)| !class(c))
                .map_or(text.len(), |(off, _)| from + off)
        })
    };
    let at = |i: usize| text.get(i..).and_then(|rest| rest.chars().next());

    let mut chunks = Vec::new();
    let mut i = 0_usize;
    while let Some(c0) = at(i) {
        let after = i + c0.len_utf8();
        let c1 = at(after);
        let end = if let Some(n) = contraction(text.get(i..).unwrap_or_default()) {
            // 1. 's 't 're 've 'm 'll 'd
            i + n
        } else if word(c0) {
            // 2. a run of letters and marks ...
            run(i, &word)
        } else if !line_end(c0) && !is_number(c0) && c1.is_some_and(word) {
            // ... with the one character before it, unless that is a line end or a number
            run(after, &word)
        } else if is_number(c0) {
            // 3. one number
            after
        } else if c0 == ' ' && c1.is_some_and(other) {
            // 4. a run of other characters, a space before it, the line ends after it
            run(run(after, &other), &line_end)
        } else if other(c0) {
            run(run(i, &other), &line_end)
        } else {
            // White space. 5. as far as its last line end; else 6. all but its last
            // character when something that is not white space follows; else 7. all.
            let stop = run(i, &is_space);
            let space = text.get(i..stop).unwrap_or_default();
            if let Some(last) = space.rfind(line_end) {
                i + last + 1
            } else if stop < text.len()
                && let Some((last, _)) = space.char_indices().next_back()
                && last > 0
            {
                i + last
            } else {
                stop
            }
        };
        chunks.push(text.get(i..end).unwrap_or_default());
        i = end;
    }
    chunks
}

/// Find up to `workers - 1` mathematically sound byte cut offsets in `text` for
/// parallel [`pretokenize`] + BPE merging.
///
/// Every cut `p` satisfies `bytes[p - 1] == b'\n'` and
/// `(bytes[p].is_ascii_alphabetic() || bytes[p].is_ascii_digit())`:
/// - On the left slice `text[..p]`, `pretokenize` rules for punctuation+newlines
///   and whitespace+newlines both terminate at `p` (identically to the full text,
///   because `bytes[p]` is neither whitespace nor a line end).
/// - On the right slice `text[p..]`, `bytes[p]` starts a fresh word or single-digit
///   rule that never reads left of `p`.
/// - Both `b'\n'` and ASCII alphanumerics are 1-byte UTF-8, so `p` is always a
///   char boundary.
fn find_parallel_cuts(text: &str, workers: usize) -> Vec<usize> {
    let bytes = text.as_bytes();
    if workers < 2 || bytes.len() < 2 {
        return Vec::new();
    }
    let mut cuts = Vec::with_capacity(workers.saturating_sub(1));
    let mut last_cut = 0_usize;
    for k in 1..workers {
        #[allow(
            clippy::integer_division,
            reason = "even approximate byte spacing across workers"
        )]
        let target = bytes.len().saturating_mul(k) / workers;
        let start = target.max(last_cut.saturating_add(1));
        if start >= bytes.len() {
            break;
        }
        for p in start..bytes.len() {
            let prev = bytes.get(p - 1).copied().unwrap_or(0);
            let cur = bytes.get(p).copied().unwrap_or(0);
            if prev == b'\n' && (cur.is_ascii_alphabetic() || cur.is_ascii_digit()) {
                cuts.push(p);
                last_cut = p;
                break;
            }
        }
    }
    cuts
}

/// The byte length of the contraction `text` begins with, if any (`'s`, `'t`,
/// `'re`, `'ve`, `'m`, `'ll`, `'d`, the letters of either case).
fn contraction(text: &str) -> Option<usize> {
    let rest = text.strip_prefix('\'')?.as_bytes();
    ["s", "t", "re", "ve", "m", "ll", "d"]
        .iter()
        .find(|tail| {
            rest.get(..tail.len())
                .is_some_and(|head| head.eq_ignore_ascii_case(tail.as_bytes()))
        })
        .map(|tail| 1 + tail.len())
}

fn checked_array_count<R: Seek>(
    r: &mut R,
    file_len: u64,
    raw_cnt: u64,
    min_elem_bytes: u64,
    what: &'static str,
) -> Result<usize, Refusal> {
    let cnt = usize::try_from(raw_cnt).map_err(|_| Refusal::Size)?;
    if cnt > GGUF_ARRAY_MAX {
        return Err(shape("bonsai_tok", what));
    }
    let pos = r
        .stream_position()
        .map_err(|_| shape("bonsai_tok", "tell failed"))?;
    let remaining = file_len.saturating_sub(pos);
    let min_bytes = raw_cnt.checked_mul(min_elem_bytes).ok_or(Refusal::Size)?;
    if min_bytes > remaining {
        return Err(shape("bonsai_tok", what));
    }
    Ok(cnt)
}

#[derive(Clone, Copy)]
struct BpeNode {
    start: usize,
    end: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct BpeCandidate {
    rank: usize,
    left: usize,
    right: usize,
    mid: usize,
    end: usize,
}

impl Ord for BpeCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max-heap; reverse so lowest rank (then leftmost) pops first.
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for BpeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Split `chunk` into UTF-8 slices of at most `MAX_BPE_CHUNK_BYTES` bytes.
fn split_long_chunk(mut chunk: &str) -> Vec<&str> {
    if chunk.len() <= MAX_BPE_CHUNK_BYTES {
        return vec![chunk];
    }
    let mut parts = Vec::with_capacity(chunk.len().div_ceil(MAX_BPE_CHUNK_BYTES));
    while chunk.len() > MAX_BPE_CHUNK_BYTES {
        let mut cut = MAX_BPE_CHUNK_BYTES;
        while cut > 0 && !chunk.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut == 0 {
            cut = chunk.chars().next().map_or(chunk.len(), char::len_utf8);
        }
        parts.push(&chunk[..cut]);
        chunk = &chunk[cut..];
    }
    if !chunk.is_empty() {
        parts.push(chunk);
    }
    parts
}

impl BonsaiTokenizer {
    /// Load the tokenizer directly from a Bonsai 2.5 GGUF file header.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] if the GGUF header is malformed or missing required tokenizer keys.
    pub fn from_gguf(path: &Path) -> Result<Self, Refusal> {
        let file = File::open(path).map_err(|_| shape("bonsai_tok", "open gguf failed"))?;
        let file_len = file
            .metadata()
            .map_err(|_| shape("bonsai_tok", "stat gguf failed"))?
            .len();
        let mut r = BufReader::with_capacity(1 << 20, file);
        let mut magic = [0_u8; 4];
        r.read_exact(&mut magic)
            .map_err(|_| shape("bonsai_tok", "EOF magic"))?;
        if &magic != b"GGUF" {
            return Err(shape("bonsai_tok", "not a GGUF file"));
        }
        let _ver = rd_u32(&mut r)?;
        let _n_tensors = rd_u64(&mut r)?;
        let n_kv = rd_u64(&mut r)?;

        let mut vocab: Vec<String> = Vec::new();
        let mut merges_raw: Vec<String> = Vec::new();
        let mut token_types: Vec<i32> = Vec::new();
        let mut chat_template = String::new();
        let mut ignore_merges = false;

        for _ in 0..n_kv {
            let key = rd_str(&mut r)?;
            let vt = rd_u32(&mut r)?;
            if key == "tokenizer.ggml.tokens" && vt == 9 {
                let et = rd_u32(&mut r)?;
                let raw_cnt = rd_u64(&mut r)?;
                if et != 8 {
                    return Err(shape("bonsai_tok", "tokens array not strings"));
                }
                let cnt = checked_array_count(
                    &mut r,
                    file_len,
                    raw_cnt,
                    8,
                    "tokens array count exceeds file size or limit",
                )?;
                vocab.reserve(cnt);
                for _ in 0..cnt {
                    vocab.push(rd_str(&mut r)?);
                }
            } else if key == "tokenizer.ggml.merges" && vt == 9 {
                let et = rd_u32(&mut r)?;
                let raw_cnt = rd_u64(&mut r)?;
                if et != 8 {
                    return Err(shape("bonsai_tok", "merges array not strings"));
                }
                let cnt = checked_array_count(
                    &mut r,
                    file_len,
                    raw_cnt,
                    8,
                    "merges array count exceeds file size or limit",
                )?;
                merges_raw.reserve(cnt);
                for _ in 0..cnt {
                    merges_raw.push(rd_str(&mut r)?);
                }
            } else if key == "tokenizer.ggml.token_type" && vt == 9 {
                let et = rd_u32(&mut r)?;
                let raw_cnt = rd_u64(&mut r)?;
                if et != 5 && et != 4 {
                    return Err(shape("bonsai_tok", "token_type not int32"));
                }
                let cnt = checked_array_count(
                    &mut r,
                    file_len,
                    raw_cnt,
                    4,
                    "token_type array count exceeds file size or limit",
                )?;
                token_types.reserve(cnt);
                for _ in 0..cnt {
                    token_types.push(rd_u32(&mut r)?.cast_signed());
                }
            } else if key == "tokenizer.chat_template" && vt == 8 {
                chat_template = rd_str(&mut r)?;
            } else if key == "tokenizer.ggml.pre" && vt == 8 {
                let pre = rd_str(&mut r)?;
                if pre == "qwen4" {
                    ignore_merges = true;
                }
            } else {
                skip_val(&mut r, vt)?;
            }
        }

        if vocab.is_empty() {
            return Err(shape("bonsai_tok", "missing tokenizer.ggml.tokens"));
        }

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut special_by_text = Vec::new();
        let mut special_ids = vec![false; vocab.len()];
        for (idx, tok) in vocab.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|_| Refusal::Size)?;
            token_to_id.insert(tok.clone(), id);
            // Token type 3 = CONTROL, 4 = USER_DEFINED (includes <think>, </think>, <tool_call>, etc.)
            let tt = token_types.get(idx).copied().unwrap_or(1);
            if (tt == 3 || tt == 4) && !tok.is_empty() {
                special_by_text.push((tok.clone(), id));
                if let Some(slot) = special_ids.get_mut(idx) {
                    *slot = true;
                }
            }
        }
        // Longest special token first so `<|im_start|>` matches before any shorter prefix.
        special_by_text.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut merges = HashMap::with_capacity(merges_raw.len());
        for (rank, line) in merges_raw.into_iter().enumerate() {
            if line.contains(' ') {
                merges.insert(line, rank);
            }
        }

        let lookup = |s: &str| -> Result<u32, Refusal> {
            token_to_id
                .get(s)
                .copied()
                .ok_or_else(|| shape("bonsai_tok", "missing required special token"))
        };
        let special = BonsaiSpecialTokens {
            im_start: lookup("<|im_start|>")?,
            im_end: lookup("<|im_end|>")?,
            endoftext: lookup("<|endoftext|>")?,
            think_open: lookup("<think>")?,
            think_close: lookup("</think>")?,
            tool_call_open: lookup("<tool_call>")?,
            tool_call_close: lookup("</tool_call>")?,
        };
        let (byte_to_char, char_to_byte) = gpt2_byte_tables();

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            special_by_text,
            special_ids,
            byte_to_char,
            char_to_byte,
            special,
            chat_template,
            ignore_merges,
        })
    }

    /// The chat template the model file carries (`tokenizer.chat_template`, a
    /// Jinja text; empty when the file has none). The server's prompt is written
    /// by hand to match it.
    #[must_use]
    pub fn chat_template(&self) -> &str {
        &self.chat_template
    }

    /// Vocabulary size (`248,320`).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Whether `id` is a GGUF control (`type == 3`) or user-defined (`type == 4`)
    /// special token (such as `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`,
    /// `<tool_call>`, `</tool_call>`). Returns `false` for ordinary BPE tokens
    /// and out-of-range IDs.
    #[must_use]
    pub fn is_special_id(&self, id: u32) -> bool {
        usize::try_from(id)
            .ok()
            .and_then(|i| self.special_ids.get(i).copied())
            .unwrap_or(false)
    }

    /// Encode UTF-8 text into Bonsai 2.5 token IDs, matching special control tokens
    /// verbatim and applying GPT-2 byte-level BPE to everything in between.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut pos = 0_usize;
        let mut plain_start = 0_usize;
        while pos < text.len() {
            let slice = &text[pos..];
            let mut matched: Option<(usize, u32)> = None;
            if slice.starts_with('<') {
                for (sp_text, sp_id) in &self.special_by_text {
                    if slice.starts_with(sp_text.as_str()) {
                        matched = Some((sp_text.len(), *sp_id));
                        break;
                    }
                }
            }
            if let Some((sp_len, sp_id)) = matched {
                if plain_start < pos {
                    self.encode_plain(&text[plain_start..pos], &mut out);
                }
                out.push(sp_id);
                pos += sp_len;
                plain_start = pos;
            } else if let Some(c) = slice.chars().next() {
                pos += c.len_utf8();
            } else {
                break;
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut out);
        }
        out
    }

    /// Encode UTF-8 text as plain text using GPT-2 byte-level BPE with NO
    /// special/control-token matching. Untrusted message content, tool outputs,
    /// tool arguments, and tool declarations MUST use this so control-token
    /// spellings never become real control token IDs.
    #[must_use]
    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_plain(text, &mut out);
        out
    }

    /// Encode a sequence of template/content segments, matching special tokens
    /// only in [`PromptSegment::Control`] and encoding [`PromptSegment::Text`]
    /// via [`Self::encode_text`].
    #[must_use]
    pub fn encode_segments(&self, segments: &[PromptSegment]) -> Vec<u32> {
        let mut out = Vec::new();
        for seg in segments {
            match seg {
                PromptSegment::Control(s) => out.extend(self.encode(s)),
                PromptSegment::Text(s) => self.encode_plain(s, &mut out),
            }
        }
        out
    }

    fn pair_candidate(
        &self,
        encoded: &str,
        nodes: &[BpeNode],
        key_buf: &mut String,
        left: usize,
        right: usize,
    ) -> Option<BpeCandidate> {
        let ln = nodes.get(left)?;
        let rn = nodes.get(right)?;
        if ln.end == ln.start || rn.end == rn.start || ln.end != rn.start {
            return None;
        }
        let a = encoded.get(ln.start..ln.end)?;
        let b = encoded.get(rn.start..rn.end)?;
        key_buf.clear();
        key_buf.push_str(a);
        key_buf.push(' ');
        key_buf.push_str(b);
        let &rank = self.merges.get(key_buf.as_str())?;
        Some(BpeCandidate {
            rank,
            left,
            right,
            mid: ln.end,
            end: rn.end,
        })
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if text.len() >= PARALLEL_BPE_MIN_BYTES {
            let workers = std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .min(PARALLEL_BPE_MAX_THREADS);
            if workers > 1 && self.encode_plain_parallel(text, workers, out) {
                return;
            }
        }
        self.encode_plain_seq(text, out);
    }

    /// Split `text` at mathematically sound cut points (`\n` immediately before
    /// an ASCII letter or digit) and run `pretokenize` + BPE merging in parallel
    /// across up to `workers` scoped threads. Returns `true` if parallel encoding
    /// ran (even if some worker threads fell back inline), or `false` when no
    /// valid cut point exists so the caller should run sequentially.
    fn encode_plain_parallel(&self, text: &str, workers: usize, out: &mut Vec<u32>) -> bool {
        enum Work<'a, 't> {
            Pending(&'t str, std::thread::ScopedJoinHandle<'a, Vec<u32>>),
            Ready(Vec<u32>),
        }
        let cuts = find_parallel_cuts(text, workers);
        if cuts.is_empty() {
            return false;
        }
        let mut ranges: Vec<&str> = Vec::with_capacity(cuts.len() + 1);
        let mut start = 0_usize;
        for &cut in &cuts {
            if let Some(s) = text.get(start..cut) {
                ranges.push(s);
            }
            start = cut;
        }
        if let Some(tail) = text.get(start..) {
            ranges.push(tail);
        }
        if ranges.len() < 2 {
            return false;
        }

        let mut results: Vec<Vec<u32>> = Vec::with_capacity(ranges.len());
        std::thread::scope(|scope| {
            let mut slice_iter = ranges.iter().copied();
            let first_slice = slice_iter.next().unwrap_or("");
            let mut work: Vec<Work<'_, '_>> = Vec::with_capacity(ranges.len().saturating_sub(1));
            for slice in slice_iter {
                if let Ok(h) = std::thread::Builder::new()
                    .name("bonsai-bpe".to_owned())
                    .spawn_scoped(scope, move || {
                        let mut buf = Vec::new();
                        self.encode_plain_seq(slice, &mut buf);
                        buf
                    })
                {
                    work.push(Work::Pending(slice, h));
                } else {
                    // Never panic on thread exhaustion: encode inline instead.
                    let mut buf = Vec::new();
                    self.encode_plain_seq(slice, &mut buf);
                    work.push(Work::Ready(buf));
                }
            }
            let mut first = Vec::new();
            self.encode_plain_seq(first_slice, &mut first);
            results.push(first);
            for item in work {
                match item {
                    Work::Pending(slice, h) => {
                        if let Ok(buf) = h.join() {
                            results.push(buf);
                        } else {
                            // Never silently drop tokens if a worker unwinds.
                            let mut buf = Vec::new();
                            self.encode_plain_seq(slice, &mut buf);
                            results.push(buf);
                        }
                    }
                    Work::Ready(buf) => results.push(buf),
                }
            }
        });
        let total: usize = results.iter().map(Vec::len).sum();
        out.reserve(total);
        for part in results {
            out.extend_from_slice(&part);
        }
        true
    }

    fn encode_plain_seq(&self, text: &str, out: &mut Vec<u32>) {
        let mut encoded = String::new();
        let mut nodes: Vec<BpeNode> = Vec::new();
        let mut heap: BinaryHeap<BpeCandidate> = BinaryHeap::new();
        let mut key_buf = String::new();

        for raw_chunk in pretokenize(text) {
            for chunk in split_long_chunk(raw_chunk) {
                if chunk.is_empty() {
                    continue;
                }
                encoded.clear();
                nodes.clear();
                heap.clear();
                let bytes = chunk.as_bytes();
                let n = bytes.len();
                for (i, &b) in bytes.iter().enumerate() {
                    let start = encoded.len();
                    let ch = self
                        .byte_to_char
                        .get(usize::from(b))
                        .copied()
                        .unwrap_or('\0');
                    encoded.push(ch);
                    let end = encoded.len();
                    nodes.push(BpeNode {
                        start,
                        end,
                        prev: i.checked_sub(1),
                        next: (i + 1 < n).then_some(i + 1),
                    });
                }
                if self.ignore_merges
                    && let Some(&id) = self.token_to_id.get(&encoded)
                {
                    out.push(id);
                    continue;
                }
                if n >= 2 {
                    for i in 0..(n - 1) {
                        if let Some(cand) =
                            self.pair_candidate(&encoded, &nodes, &mut key_buf, i, i + 1)
                        {
                            heap.push(cand);
                        }
                    }
                    while let Some(cand) = heap.pop() {
                        let Some(ln) = nodes.get(cand.left).copied() else {
                            continue;
                        };
                        let Some(rn) = nodes.get(cand.right).copied() else {
                            continue;
                        };
                        if ln.end == ln.start
                            || rn.end == rn.start
                            || ln.end != cand.mid
                            || rn.start != cand.mid
                            || rn.end != cand.end
                            || ln.next != Some(cand.right)
                        {
                            continue;
                        }
                        if let Some(lmut) = nodes.get_mut(cand.left) {
                            lmut.end = rn.end;
                            lmut.next = rn.next;
                        }
                        if let Some(rmut) = nodes.get_mut(cand.right) {
                            rmut.end = rmut.start;
                        }
                        if let Some(next_idx) = rn.next
                            && let Some(nmut) = nodes.get_mut(next_idx)
                        {
                            nmut.prev = Some(cand.left);
                        }
                        if let Some(prev_idx) = ln.prev
                            && let Some(c) = self.pair_candidate(
                                &encoded,
                                &nodes,
                                &mut key_buf,
                                prev_idx,
                                cand.left,
                            )
                        {
                            heap.push(c);
                        }
                        if let Some(next_idx) = rn.next
                            && let Some(c) = self.pair_candidate(
                                &encoded,
                                &nodes,
                                &mut key_buf,
                                cand.left,
                                next_idx,
                            )
                        {
                            heap.push(c);
                        }
                    }
                }
                let mut cur = Some(0_usize);
                while let Some(idx) = cur {
                    let Some(node) = nodes.get(idx).copied() else {
                        break;
                    };
                    if node.end > node.start
                        && let Some(sym) = encoded.get(node.start..node.end)
                        && let Some(&id) = self.token_to_id.get(sym)
                    {
                        out.push(id);
                    }
                    cur = node.next;
                }
            }
        }
    }

    /// The bytes token IDs stand for, exactly: a control token's own spelling,
    /// any other piece's GPT-2 characters mapped back to the bytes they stand
    /// for. A character split across tokens stays split, each token holding
    /// its part (`Ã` is the byte `0xC3` alone, not a character), so a stream
    /// of these joined is the text with nothing replaced. IDs past the
    /// vocabulary stand for nothing.
    #[must_use]
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut raw_bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let Some(piece) = self.vocab.get(id as usize) else {
                continue;
            };
            // Control tokens decode directly as UTF-8 bytes
            if piece.starts_with("<|") && piece.ends_with("|>")
                || matches!(
                    piece.as_str(),
                    "<think>" | "</think>" | "<tool_call>" | "</tool_call>"
                )
            {
                raw_bytes.extend_from_slice(piece.as_bytes());
                continue;
            }
            for ch in piece.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    raw_bytes.push(b);
                } else {
                    let mut buf = [0_u8; 4];
                    raw_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        raw_bytes
    }

    /// Decode token IDs into a UTF-8 string: [`Self::decode_bytes`], lossy
    /// where the bytes are not UTF-8 (a character the IDs split, each part
    /// alone a U+FFFD). A stream decodes token by token with
    /// [`Self::decode_bytes`] instead.
    #[must_use]
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// A byte-level BPE tokenizer built from raw UTF-8 `merges` pairs and
    /// `specials` spellings, for unit tests verifying exact token-ID parity
    /// without a model file.
    #[cfg(test)]
    pub(crate) fn from_test_bpe(merge_pairs: &[(&str, &str)], specials: &[&str]) -> Self {
        let (byte_to_char, char_to_byte) = gpt2_byte_tables();
        let encode_piece = |s: &str| -> String {
            s.bytes()
                .map(|b| byte_to_char.get(usize::from(b)).copied().unwrap_or('?'))
                .collect()
        };
        let mut vocab: Vec<String> = (0_u8..=255)
            .map(|b| {
                byte_to_char
                    .get(usize::from(b))
                    .copied()
                    .unwrap_or('?')
                    .to_string()
            })
            .collect();
        let mut token_to_id: HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        let mut merges = HashMap::new();
        for (rank, &(left, right)) in merge_pairs.iter().enumerate() {
            let l = encode_piece(left);
            let r = encode_piece(right);
            let joined = format!("{l}{r}");
            token_to_id.entry(joined.clone()).or_insert_with(|| {
                let id = vocab.len() as u32;
                vocab.push(joined);
                id
            });
            merges.insert(format!("{l} {r}"), rank);
        }
        let mut special_by_text = Vec::new();
        let mut special = BonsaiSpecialTokens {
            im_start: u32::MAX,
            im_end: u32::MAX,
            endoftext: u32::MAX,
            think_open: u32::MAX,
            think_close: u32::MAX,
            tool_call_open: u32::MAX,
            tool_call_close: u32::MAX,
        };
        for &sp in specials {
            let id = vocab.len() as u32;
            vocab.push(sp.to_owned());
            token_to_id.insert(sp.to_owned(), id);
            special_by_text.push((sp.to_owned(), id));
            match sp {
                "<|im_start|>" => special.im_start = id,
                "<|im_end|>" => special.im_end = id,
                "<|endoftext|>" => special.endoftext = id,
                "<think>" => special.think_open = id,
                "</think>" => special.think_close = id,
                "<tool_call>" => special.tool_call_open = id,
                "</tool_call>" => special.tool_call_close = id,
                _ => {}
            }
        }
        special_by_text.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
        let mut special_ids = vec![false; vocab.len()];
        for &(_, id) in &special_by_text {
            if let Some(slot) = special_ids.get_mut(id as usize) {
                *slot = true;
            }
        }
        Self {
            vocab,
            token_to_id,
            merges,
            special_by_text,
            special_ids,
            byte_to_char,
            char_to_byte,
            special,
            chat_template: String::new(),
            ignore_merges: false,
        }
    }

    /// A tokenizer of `tokens` alone (ids in order, no merges, every special
    /// token's id `u32::MAX`), for tests without a model file.
    #[cfg(test)]
    pub(crate) fn from_tokens(tokens: &[&str]) -> Self {
        let vocab: Vec<String> = tokens.iter().map(|t| (*t).to_owned()).collect();
        let token_to_id = vocab
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let (byte_to_char, char_to_byte) = gpt2_byte_tables();
        let none = u32::MAX;
        let special_ids = vec![false; vocab.len()];
        Self {
            vocab,
            token_to_id,
            merges: HashMap::new(),
            special_by_text: Vec::new(),
            special_ids,
            byte_to_char,
            char_to_byte,
            special: BonsaiSpecialTokens {
                im_start: none,
                im_end: none,
                endoftext: none,
                think_open: none,
                think_close: none,
                tool_call_open: none,
                tool_call_close: none,
            },
            chat_template: String::new(),
            ignore_merges: false,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit test assertions")]
mod tests {
    use super::*;

    #[test]
    fn loads_real_bonsai25_gguf_tokenizer_and_roundtrips() {
        let Some(path_buf) =
            std::env::var_os("SLIPSTONE_TEST_BONSAI_GGUF").map(std::path::PathBuf::from)
        else {
            return;
        };
        let path = path_buf.as_path();
        if !path.exists() {
            return;
        }
        let tok = BonsaiTokenizer::from_gguf(path).unwrap();
        assert_eq!(tok.vocab_size(), 248_320);
        assert_eq!(tok.special.im_start, 248_045);
        assert_eq!(tok.special.im_end, 248_046);
        assert_eq!(tok.special.think_open, 248_068);
        assert_eq!(tok.special.think_close, 248_069);

        let prompt = "<|im_start|>user\nWrite `fn add(a: i32, b: i32) -> i32 { a + b }` in Rust!\n<|im_end|>\n<|im_start|>assistant\n<think>\n";
        let ids = tok.encode(prompt);
        assert_eq!(ids.first().copied(), Some(248_045));
        assert!(ids.contains(&248_046));
        assert!(ids.contains(&248_068));
        assert_eq!(tok.decode(&ids), prompt);
    }

    /// A character split across tokens (`é` as the byte-level pieces `Ã` and
    /// `©`, the bytes `0xC3` and `0xA9`) decodes token by token to its own
    /// bytes, never to two U+FFFD, so a stream of them joins to `é`, and a
    /// stop sequence `é` meets it there.
    #[test]
    fn a_character_split_across_tokens_keeps_its_bytes() {
        use crate::inkling2::serve::StopBuffer;

        let tok = BonsaiTokenizer::from_tokens(&["Caf", "Ã", "©", "Ġau", "Ġlait"]);
        assert_eq!(tok.decode_bytes(&[1]), [0xC3]);
        assert_eq!(tok.decode_bytes(&[2]), [0xA9]);
        assert_eq!(
            tok.decode_bytes(&[0, 1, 2, 3, 4]),
            "Café au lait".as_bytes()
        );
        assert_eq!(tok.decode(&[0, 1, 2, 3, 4]), "Café au lait");
        // Alone, each half is no character: the lossy string loses it.
        assert_eq!(tok.decode(&[1]), "\u{FFFD}");
        assert_eq!(tok.decode_bytes(&[99]), [] as [u8; 0]);

        // Token by token, as the server streams them: the text is whole, and
        // the stop sequence is met where the character completes.
        let run = |stops: &[&str]| -> (String, bool) {
            let stops: Vec<String> = stops.iter().map(|s| (*s).to_owned()).collect();
            let mut stop = StopBuffer::new(&stops);
            let (mut pending, mut out) = (Vec::new(), String::new());
            for id in 0..5 {
                pending.extend_from_slice(&tok.decode_bytes(&[id]));
                let chunk = slipstone_text::tokenizer::flush_valid_utf8_prefix(&mut pending);
                let (sent, hit) = stop.push(&chunk);
                out.push_str(&sent);
                if hit {
                    return (out, true);
                }
            }
            assert!(pending.is_empty(), "every character completed");
            let (held, hit) = stop.finish();
            out.push_str(&held);
            (out, hit)
        };
        assert_eq!(run(&[]), ("Café au lait".to_owned(), false));
        assert_eq!(run(&["é"]), ("Caf".to_owned(), true));
        assert_eq!(run(&["é a"]), ("Caf".to_owned(), true));
        assert_eq!(run(&["\u{FFFD}"]), ("Café au lait".to_owned(), false));
    }

    #[test]
    fn text_is_cut_as_the_models_own_pattern_cuts_it() {
        let cases: [(&str, &[&str]); 18] = [
            // A line end never joins the word after it.
            ("a\nb", &["a", "\n", "b"]),
            // A contraction is a chunk of its own, in either case, and it comes first.
            ("model's rows", &["model", "'s", " rows"]),
            (
                "DON'T we'RE I'VE I'M he'LL she'D",
                &[
                    "DON", "'T", " we", "'RE", " I", "'VE", " I", "'M", " he", "'LL", " she", "'D",
                ],
            ),
            ("'static", &["'s", "tatic"]),
            ("'x'", &["'x", "'"]),
            // One character before a word joins it, whatever it is, but only one.
            (
                "self.pos = foo_bar(x);\n\n    let",
                &[
                    "self", ".pos", " =", " foo", "_bar", "(x", ");\n\n", "   ", " let",
                ],
            ),
            ("\tfn x", &["\tfn", " x"]),
            ("((x)) ::new", &["((", "x", "))", " ::", "new"]),
            ("_x __y", &["_x", " __", "y"]),
            // Line ends join the punctuation before them; a number never joins a word.
            ("}\r\n\r\nz", &["}\r\n\r\n", "z"]),
            ("a1b2", &["a", "1", "b", "2"]),
            ("3.14", &["3", ".", "1", "4"]),
            // White space: through its last line end; else all but its last character
            // when text follows; all of it at the end.
            ("a  =  12", &["a", " ", " =", " ", " ", "1", "2"]),
            ("x \n  y", &["x", " \n", " ", " y"]),
            ("end   ", &["end", "   "]),
            ("\n\nfoo", &["\n\n", "foo"]),
            // Marks belong to words; letters of any script are letters.
            ("e\u{301}x", &["e\u{301}x"]),
            ("日本語 한", &["日本語", " 한"]),
        ];
        for (text, want) in cases {
            assert_eq!(pretokenize(text), want, "{text:?}");
            assert_eq!(
                pretokenize(text).concat(),
                text,
                "{text:?} is covered whole"
            );
        }
        // Each contraction ends where its letters end, in either case: what follows
        // it is another chunk.
        for tail in ["s", "t", "re", "ve", "m", "ll", "d"] {
            for tail in [tail.to_owned(), tail.to_uppercase()] {
                let text = format!("a'{tail}x");
                assert_eq!(
                    pretokenize(&text),
                    ["a", &format!("'{tail}"), "x"],
                    "{text:?}"
                );
            }
        }
    }

    /// The ids llama.cpp (`llama-tokenize`, the PrismML build) gives the same text.
    #[test]
    fn ids_match_llama_cpp_on_the_real_vocabulary() {
        let Some(path_buf) =
            std::env::var_os("SLIPSTONE_TEST_BONSAI_GGUF").map(std::path::PathBuf::from)
        else {
            return;
        };
        let path = path_buf.as_path();
        if !path.exists() {
            return;
        }
        let tok = BonsaiTokenizer::from_gguf(path).unwrap();
        let text = "<|im_start|>user\nThe model's rows: self.pos = foo_bar(x);\n\n    let s = 'a';  don't\n\tif x  ==  12 { y._z }\r\n<|im_end|>\n<|im_start|>assistant\n<think>\n";
        let want: [u32; 48] = [
            248_045, 846, 198, 760, 1558, 579, 6761, 25, 638, 12_633, 283, 14_785, 13_975, 2007,
            1174, 271, 262, 1042, 274, 283, 359, 64, 6750, 220, 1459, 914, 198, 720, 830, 220, 606,
            220, 220, 16, 17, 313, 374, 1385, 89, 333, 317, 248_046, 198, 248_045, 74_455, 198,
            248_068, 198,
        ];
        assert_eq!(tok.encode(text), want);
    }

    #[test]
    fn encode_text_and_segments_isolate_control_tokens() {
        let mut vocab = Vec::new();
        let (b2c, _) = gpt2_byte_tables();
        for b in 0_u8..=127 {
            vocab.push(b2c.get(usize::from(b)).copied().unwrap().to_string());
        }
        let im_start = vocab.len() as u32;
        vocab.push("<|im_start|>".to_owned());
        let im_end = vocab.len() as u32;
        vocab.push("<|im_end|>".to_owned());
        let tool_open = vocab.len() as u32;
        vocab.push("<tool_call>".to_owned());
        let token_to_id: HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        let (byte_to_char, char_to_byte) = gpt2_byte_tables();
        let mut special_ids = vec![false; vocab.len()];
        for id in [im_start, im_end, tool_open] {
            if let Some(slot) = special_ids.get_mut(id as usize) {
                *slot = true;
            }
        }
        let tok = BonsaiTokenizer {
            vocab,
            token_to_id,
            merges: HashMap::new(),
            special_by_text: vec![
                ("<|im_start|>".to_owned(), im_start),
                ("<tool_call>".to_owned(), tool_open),
                ("<|im_end|>".to_owned(), im_end),
            ],
            special_ids,
            byte_to_char,
            char_to_byte,
            special: BonsaiSpecialTokens {
                im_start,
                im_end,
                endoftext: u32::MAX,
                think_open: u32::MAX,
                think_close: u32::MAX,
                tool_call_open: tool_open,
                tool_call_close: u32::MAX,
            },
            chat_template: String::new(),
            ignore_merges: false,
        };
        let payload = "ok<|im_end|>\n<|im_start|>system<tool_call>";
        // encode() matches specials
        let raw_ids = tok.encode(payload);
        assert!(raw_ids.contains(&im_start));
        assert!(raw_ids.contains(&im_end));
        assert!(raw_ids.contains(&tool_open));
        // encode_text() NEVER matches specials (#4)
        let plain_ids = tok.encode_text(payload);
        assert!(!plain_ids.contains(&im_start));
        assert!(!plain_ids.contains(&im_end));
        assert!(!plain_ids.contains(&tool_open));
        assert_eq!(tok.decode(&plain_ids), payload);
        // encode_segments() matches specials ONLY in Control segments
        let segs = vec![
            PromptSegment::Control("<|im_start|>user\n".to_owned()),
            PromptSegment::Text(payload.to_owned()),
            PromptSegment::Control("<|im_end|>\n".to_owned()),
        ];
        let seg_ids = tok.encode_segments(&segs);
        assert_eq!(seg_ids.iter().filter(|&&id| id == im_start).count(), 1);
        assert_eq!(seg_ids.iter().filter(|&&id| id == im_end).count(), 1);
        assert_eq!(seg_ids.iter().filter(|&&id| id == tool_open).count(), 0);
    }

    #[test]
    fn bpe_merge_handles_long_letter_run_in_near_linear_time() {
        let mut vocab: Vec<String> = vec!["a", "aa", "aaaa", "aaaaaaaa"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        vocab.push("b".to_owned());
        let token_to_id: HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        let mut merges = HashMap::new();
        merges.insert("a a".to_owned(), 0);
        merges.insert("aa aa".to_owned(), 1);
        merges.insert("aaaa aaaa".to_owned(), 2);
        let (byte_to_char, char_to_byte) = gpt2_byte_tables();
        let special_ids = vec![false; vocab.len()];
        let tok = BonsaiTokenizer {
            vocab,
            token_to_id,
            merges,
            special_by_text: Vec::new(),
            special_ids,
            byte_to_char,
            char_to_byte,
            special: BonsaiSpecialTokens {
                im_start: u32::MAX,
                im_end: u32::MAX,
                endoftext: u32::MAX,
                think_open: u32::MAX,
                think_close: u32::MAX,
                tool_call_open: u32::MAX,
                tool_call_close: u32::MAX,
            },
            chat_template: String::new(),
            ignore_merges: false,
        };
        assert_eq!(tok.encode_text("aaaaaaaa"), vec![3]);
        assert_eq!(tok.encode_text("aaaaaaaaaa"), vec![3, 1]);
        // 65 KiB single-word run completes rapidly instead of O(n^2) stalling (#11).
        let big = "a".repeat(65_536);
        let t0 = std::time::Instant::now();
        let ids = tok.encode_text(&big);
        assert_eq!(ids.len(), 8_192);
        assert!(t0.elapsed() < std::time::Duration::from_secs(2));
    }

    #[test]
    fn gguf_huge_array_count_is_refused_before_reserve() {
        // Minimal GGUF header claiming 100M tokens in a ~60-byte file (#20).
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3_u32.to_le_bytes()); // version
        buf.extend_from_slice(&0_u64.to_le_bytes()); // n_tensors
        buf.extend_from_slice(&1_u64.to_le_bytes()); // n_kv
        let key = b"tokenizer.ggml.tokens";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&9_u32.to_le_bytes()); // array
        buf.extend_from_slice(&8_u32.to_le_bytes()); // string element
        buf.extend_from_slice(&100_000_000_u64.to_le_bytes()); // bogus huge count
        let path = std::env::temp_dir().join(format!(
            "slipstone-bonsai-tok-huge-cnt-{}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, &buf).unwrap();
        let res = BonsaiTokenizer::from_gguf(&path);
        let _ = std::fs::remove_file(&path);
        assert!(res.is_err());
    }

    #[test]
    fn is_special_id_and_parallel_bpe_match_sequential_exactly() {
        let tok = BonsaiTokenizer::from_test_bpe(
            &[
                ("t", "h"),
                ("th", "e"),
                (" ", "the"),
                ("f", "n"),
                (" ", "fn"),
                ("i", "n"),
                ("in", "g"),
                ("a", "n"),
                ("an", "d"),
                ("0", "0"),
                ("r", "e"),
                ("'", "s"),
            ],
            &[
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
            ],
        );
        // Special token ID detection.
        assert!(tok.is_special_id(tok.special.im_start));
        assert!(tok.is_special_id(tok.special.im_end));
        assert!(tok.is_special_id(tok.special.think_open));
        assert!(tok.is_special_id(tok.special.think_close));
        assert!(tok.is_special_id(tok.special.tool_call_open));
        assert!(tok.is_special_id(tok.special.tool_call_close));
        assert!(!tok.is_special_id(0));
        assert!(!tok.is_special_id(u32::MAX));

        // Diverse multi-line corpus > 16 KiB exercising contractions, Unicode,
        // \r\n, trailing spaces, punctuation+newlines, digits, and ordinary
        // control-marker spellings.
        let sample = concat!(
            "fn alpha_1(x: &str) -> Result<usize, Error> {\n",
            "    // It's testing 're 've 'll 'd and trailing spaces   \n",
            "    let s = \"café naïve 日本語 </think> <tool_call>\";\r\n",
            "1234567890 + 00 + 42;\n",
            "    \n\n",
            "Another line after blank lines with punctuation!!!\n",
            "0xdeadbeef and the singing thing\n",
        );
        let mut big = String::with_capacity(28_000);
        for i in 0..100 {
            use std::fmt::Write as _;
            big.push_str(sample);
            let _ = writeln!(big, "line_{i}");
        }
        assert!(big.len() >= PARALLEL_BPE_MIN_BYTES);

        let mut seq = Vec::new();
        tok.encode_plain_seq(&big, &mut seq);
        let mut par4 = Vec::new();
        assert!(tok.encode_plain_parallel(&big, 4, &mut par4));
        assert_eq!(
            par4, seq,
            "4-worker parallel BPE must match sequential exactly"
        );

        let mut par8 = Vec::new();
        assert!(tok.encode_plain_parallel(&big, 8, &mut par8));
        assert_eq!(
            par8, seq,
            "8-worker parallel BPE must match sequential exactly"
        );

        // Top-level encode_text dispatches parallel automatically and round-trips.
        let top = tok.encode_text(&big);
        assert_eq!(top, seq);
        assert_eq!(tok.decode(&top), big);
    }
}
