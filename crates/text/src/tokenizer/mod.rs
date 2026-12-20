// Ported from Ollama's mlxrunner/tokenizer/tokenizer.go (MIT licence), see LICENSE-ollama:
// BPE and SentencePiece tokenizer for HuggingFace models.
//
// Based on standard BPE algorithm (Sennrich et al. 2015) with:
// - GPT-2 byte-level encoding (OpenAI tiktoken)
// - HuggingFace tokenizer.json pretokenizer patterns
// - SentencePiece ▁-style space handling

mod added;
mod bpe;
mod decode;
mod encode;
mod load;
mod pretokenizer;
#[allow(
    clippy::unreadable_literal,
    reason = "generated tables of scalar values, written in hex as the generator wrote them"
)]
#[rustfmt::skip] // kept byte for byte as the generator writes it
mod norm_tables;
mod regex;
pub(crate) mod unicode;
#[allow(
    clippy::unreadable_literal,
    clippy::type_complexity,
    reason = "generated tables of scalar values, written in hex and in Go's own shapes as the generator wrote them"
)]
#[rustfmt::skip] // kept byte for byte as the generator writes it
mod unicode_tables;
mod utf8_buffer;

use std::collections::HashMap;

pub use decode::go_lossy;
#[cfg(test)]
pub(crate) use load::load_uncovered;
pub use load::{TokenizerConfig, load_from_bytes, load_from_bytes_with_config};
pub use unicode::is_go_print;
pub use utf8_buffer::flush_valid_utf8_prefix;

use added::AddedTokenMatcher;
use pretokenizer::Pretokenizer;

/// Go's `unicode.Version` for the tables the pretokenizer classes and case folding use:
/// "15.0.0", read from Go 1.26.10's own unicode/tables.go.
pub const UNICODE_VERSION: &str = unicode::UNICODE_VERSION;

/// Where those tables come from: "15.0.0, generated from Go 1.26.10 unicode/tables.go".
pub const UNICODE_TABLES: &str = unicode::UNICODE_TABLES;

/// The Unicode version of the NFC tables (Python's unicodedata; Inkling 2 has no normalizer).
pub const NORM_VERSION: &str = unicode::NORM_VERSION;

/// Unicode classes by the tables the pre-tokenizer patterns use, for a caller that holds one
/// model's fixed pre-tokenizer pattern in code instead of compiling it from tokenizer.json.
pub mod classes {
    use super::unicode;

    /// `\p{L}`: a letter.
    #[must_use]
    pub fn is_letter(c: char) -> bool {
        unicode::is_letter(c)
    }

    /// `\p{M}`: a mark.
    #[must_use]
    pub fn is_mark(c: char) -> bool {
        unicode::is_mark(c)
    }

    /// `\p{N}`: a number.
    #[must_use]
    pub fn is_number(c: char) -> bool {
        unicode::is_number(c)
    }

    /// `\s`: white space.
    #[must_use]
    pub fn is_space(c: char) -> bool {
        unicode::is_space(c)
    }

    /// Tekken v15 upper/title/modifier/other letter or mark (`[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`).
    #[must_use]
    pub fn is_tekken_upper_like(c: char) -> bool {
        unicode::is_tekken_upper_like(c)
    }

    /// Tekken v15 lower/modifier/other letter or mark (`[\p{Ll}\p{Lm}\p{Lo}\p{M}]`).
    #[must_use]
    pub fn is_tekken_lower_like(c: char) -> bool {
        unicode::is_tekken_lower_like(c)
    }
}

/// `TokenizerType`: the tokenization algorithm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TokenizerType {
    /// `TokenizerBPE`: GPT-2 style byte-level BPE.
    #[default]
    Bpe,
    /// `TokenizerSentencePiece`: `SentencePiece` with ▁ for spaces.
    SentencePiece,
}

/// `Vocabulary`: the tokenizer vocabulary and merges.
#[derive(Clone)]
pub struct Vocabulary {
    /// `Values`: the token text of each id.
    pub values: Vec<String>,
    /// `Reverse`: each token text's id.
    pub reverse: HashMap<String, i32>,
    /// `Merges`: each `"left right"` merge's rank.
    pub merges: HashMap<String, usize>,
    /// `BOS`, -1 when unset.
    pub bos: i32,
    /// `EOS`: several end of sequence tokens are supported.
    pub eos: Vec<i32>,
    /// `PAD`, -1 when unset.
    pub pad: i32,
    /// `AddBOS`.
    pub add_bos: bool,
    /// `AddEOS`.
    pub add_eos: bool,
    /// Precomputed byte token ids for `<0xNN>` fallback (-1 if not found).
    byte_tokens: [i32; 256],
    /// Precomputed token ids for each GPT-2 byte-level single byte (`BYTE_TO_RUNE[b]`), -1 if absent.
    byte_level_ids: [i32; 256],
}

impl Default for Vocabulary {
    fn default() -> Self {
        Self {
            values: Vec::new(),
            reverse: HashMap::new(),
            merges: HashMap::new(),
            bos: 0,
            eos: Vec::new(),
            pad: 0,
            add_bos: false,
            add_eos: false,
            byte_tokens: [0; 256],
            byte_level_ids: [-1; 256],
        }
    }
}

/// Static cut-point mode proven safe at tokenizer load time for zero-copy parallel BPE.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ParallelCutMode {
    /// Fall back to sequential pretokenization + BPE.
    #[default]
    None,
    /// Safe to cut right after `'\n'` when preceded by ASCII non-whitespace (`0x21..=0x7E`)
    /// and followed by an ASCII letter (`A-Z`/`a-z`).
    NonWsNewlineLetter,
    /// Safe to cut right after any `'\n'` followed by an ASCII letter (`A-Z`/`a-z`).
    AnyNewlineLetter,
}

/// `Tokenizer`: BPE and `SentencePiece` tokenization.
#[derive(Clone, Default)]
pub struct Tokenizer {
    vocab: Vocabulary,
    /// `None` for Go's nil stage list.
    pretokenizer: Option<Vec<Pretokenizer>>,
    special_tokens: HashMap<String, i32>,
    /// Sorted, deduplicated token ids marked `special: true` in `added_tokens`.
    special_token_ids: Vec<i32>,
    special_token_matcher: AddedTokenMatcher,
    normalized_token_matcher: AddedTokenMatcher,
    typ: TokenizerType,
    normalize_nfc: bool,
    normalize_spaces: bool,
    ignore_merges: bool,
    metaspace: Option<Metaspace>,
    parallel_cut_mode: ParallelCutMode,
}

/// Counts and flags only: no `Debug` prints a token's text or id. bos and pad are "set" when not
/// -1; `byte_tokens` is the number of the 256 bytes that have a `<0xNN>` token.
impl std::fmt::Debug for Vocabulary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vocabulary")
            .field("size", &self.values.len())
            .field("reverse_entries", &self.reverse.len())
            .field("merges", &self.merges.len())
            .field("bos_set", &(self.bos >= 0))
            .field("eos_count", &self.eos.len())
            .field("pad_set", &(self.pad >= 0))
            .field("add_bos", &self.add_bos)
            .field("add_eos", &self.add_eos)
            .field(
                "byte_tokens",
                &self.byte_tokens.iter().filter(|&&id| id >= 0).count(),
            )
            .finish_non_exhaustive()
    }
}

/// Counts and flags only, as `Vocabulary`'s: the special tokens and the pre-tokenizer stages are
/// counted, the matchers print their own counts, and the Metaspace settings are a flag.
impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab", &self.vocab)
            .field(
                "pretokenizer_stages",
                &self.pretokenizer.as_ref().map(Vec::len),
            )
            .field("special_tokens", &self.special_tokens.len())
            .field("special_token_ids", &self.special_token_ids.len())
            .field("special_token_matcher", &self.special_token_matcher)
            .field("normalized_token_matcher", &self.normalized_token_matcher)
            .field("typ", &self.typ)
            .field("normalize_nfc", &self.normalize_nfc)
            .field("normalize_spaces", &self.normalize_spaces)
            .field("ignore_merges", &self.ignore_merges)
            .field("metaspace", &self.metaspace.is_some())
            .field("parallel_cut_mode", &self.parallel_cut_mode)
            .finish()
    }
}

/// `metaspace`: the Metaspace pre-tokenizer's settings.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Metaspace {
    pub(crate) replacement: String,
    pub(crate) prepend_scheme: String,
    pub(crate) split: bool,
}

/// `byteToRune`: the GPT-2 byte-level encoding, each byte's scalar.
pub(crate) const BYTE_TO_RUNE: [char; 256] = byte_to_rune();

#[allow(
    clippy::cast_possible_truncation,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "Go's init(): b below 256, each rune at most U+0143"
)]
const fn byte_to_rune() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut b = 0u32;
    while b < 256 {
        let mut r = b;
        if r == 0x00ad {
            r = 0x0143;
        } else if r <= 0x0020 {
            r += 0x0100;
        } else if r >= 0x007f && r <= 0x00a0 {
            r += 0x00a2;
        }
        table[b as usize] = match char::from_u32(r) {
            Some(c) => c,
            None => '\0',
        };
        b += 1;
    }
    table
}

impl Tokenizer {
    /// `VocabSize`.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.values.len()
    }

    /// Whether `id` is an admitted `special: true` added token id.
    #[must_use]
    pub fn is_special_id(&self, id: i32) -> bool {
        self.special_token_ids.binary_search(&id).is_ok()
    }

    /// Computes the static cut-point eligibility once at tokenizer load time.
    pub(crate) fn compute_parallel_cut_mode(&self) -> ParallelCutMode {
        if self.metaspace.is_some() {
            return ParallelCutMode::None;
        }
        let Some(stages) = &self.pretokenizer else {
            return ParallelCutMode::None;
        };
        let [pt] = stages.as_slice() else {
            return ParallelCutMode::None;
        };
        if pt.prefix_space || pt.invert || pt.right_digits || pt.behavior != "Isolated" {
            return ParallelCutMode::None;
        }
        let Some(re) = &pt.re else {
            return ParallelCutMode::None;
        };
        if !re.safe_newline_letter_cut() {
            return ParallelCutMode::None;
        }
        if pt.whitespace_group <= 0 {
            ParallelCutMode::AnyNewlineLetter
        } else {
            // When `\s+(?!\S)` is present, requiring an ASCII non-whitespace byte before `\n`
            // guarantees any whitespace-group match ending at the cut is a lone `"\n"`, which is
            // never trimmed at EOF or before a letter.
            ParallelCutMode::NonWsNewlineLetter
        }
    }

    /// `BOS`.
    #[must_use]
    pub fn bos(&self) -> i32 {
        self.vocab.bos
    }

    /// `AddBOS`: whether a BOS token should be prepended during encoding.
    #[must_use]
    pub fn add_bos(&self) -> bool {
        self.vocab.add_bos
    }

    /// `EOS`: the first end of sequence token id, -1 when there is none.
    #[must_use]
    pub fn eos(&self) -> i32 {
        self.vocab.eos.first().copied().unwrap_or(-1)
    }

    /// `EOSTokens`.
    #[must_use]
    pub fn eos_tokens(&self) -> &[i32] {
        &self.vocab.eos
    }

    /// `PAD`, -1 when unset.
    #[must_use]
    pub fn pad(&self) -> i32 {
        self.vocab.pad
    }

    /// `IsEOS`.
    #[must_use]
    pub fn is_eos(&self, id: i32) -> bool {
        self.vocab.eos.contains(&id)
    }

    /// `GetSpecialToken`.
    #[must_use]
    pub fn get_special_token(&self, name: &str) -> Option<i32> {
        self.special_tokens.get(name).copied()
    }

    /// The vocabulary (`vocab`).
    #[must_use]
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocab
    }

    /// The algorithm (`typ`).
    #[must_use]
    pub fn tokenizer_type(&self) -> TokenizerType {
        self.typ
    }
}

#[cfg(test)]
mod tests;
