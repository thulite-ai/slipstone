// Ported from Ollama's mlxrunner/tokenizer/tokenizer_load.go (MIT licence), see LICENSE-ollama.
//
// Go reads tokenizer.json with `json.Unmarshal` into structs; the readers here follow the same
// rules: a field name matched exactly or else case-insensitively (the last such key winning),
// unknown keys ignored, `null` leaving a field as it was.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    reason = "a one-to-one port of Go's loader, its long functions kept whole for the side-by-side read: indices below lengths grown on the line before, and a non-negative i32 id plus one fits in usize"
)]

use std::collections::HashMap;

use crate::api::equal_fold;
use crate::go_json::{self, Any, Error, Json};

use super::pretokenizer::load_pretokenizers;
use super::{Metaspace, Tokenizer, TokenizerType, Vocabulary};

/// Hard ceiling on dense vocabulary size in `tokenizer.json` (1M tokens) so a
/// single crafted id near `i32::MAX` returns an error instead of OOM-aborting
/// on `Vec::resize` (#24).
const MAX_VOCAB_ID: usize = 1_048_576;

/// `TokenizerConfig`: the optional companion files (empty when absent).
#[derive(Clone, Debug, Default)]
pub struct TokenizerConfig {
    /// `tokenizer_config.json` content.
    pub tokenizer_config_json: Vec<u8>,
    /// `generation_config.json` content.
    pub generation_config_json: Vec<u8>,
    /// `special_tokens_map.json` content.
    pub special_tokens_map_json: Vec<u8>,
    /// `config.json` content.
    pub config_json: Vec<u8>,
}

/// `LoadFromBytes`: a tokenizer from tokenizer.json bytes, without the companion files' special
/// token settings.
///
/// # Errors
/// As [`load_from_bytes_with_config`].
pub fn load_from_bytes(bytes: &[u8]) -> Result<Tokenizer, Error> {
    let t = load_from_tokenizer_json(bytes)?;
    check_coverage(&t)?;
    Ok(t)
}

/// Go's loader without the coverage refusal, for the ported table tests whose small
/// vocabularies exercise other mechanisms (Go's own fixtures drop what they cannot encode).
#[cfg(test)]
pub(crate) fn load_uncovered(
    bytes: &[u8],
    config: Option<&TokenizerConfig>,
) -> Result<Tokenizer, Error> {
    let mut t = load_from_tokenizer_json(bytes)?;
    if let Some(config) = config {
        apply_special_token_config(&mut t, config);
    }
    Ok(t)
}

/// `LoadFromBytesWithConfig`: a tokenizer from tokenizer.json bytes with the companion files'
/// BOS, EOS and PAD settings.
///
/// # Errors
/// tokenizer.json that is not JSON, not a BPE model, or holds merges, a pre-tokenizer or a
/// pattern Go refuses or this port does not hold; and a vocabulary that cannot encode every
/// input, which Go would load and then drop input with (audit M-F6, [`check_coverage`]).
pub fn load_from_bytes_with_config(
    bytes: &[u8],
    config: Option<&TokenizerConfig>,
) -> Result<Tokenizer, Error> {
    let mut t = load_from_tokenizer_json(bytes)?;
    check_coverage(&t)?;
    let Some(config) = config else {
        return Ok(t);
    };
    // Apply special token configs from provided data
    apply_special_token_config(&mut t, config);
    Ok(t)
}

/// The last member whose key matches `name` as Go's decoder matches a struct field.
pub(crate) fn field<'a>(members: &'a [(String, Json)], name: &str) -> Option<&'a Json> {
    members
        .iter()
        .rev()
        .find(|(k, _)| equal_fold(name, k))
        .map(|(_, v)| v)
}

fn members(v: Option<&Json>) -> Result<&[(String, Json)], Error> {
    match v {
        None | Some(Json::Null) => Ok(&[]),
        Some(Json::Object(m)) => Ok(m),
        Some(_) => Err(Error("json: cannot unmarshal into Go struct".to_owned())),
    }
}

fn string_field(v: Option<&Json>) -> Result<String, Error> {
    match v {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::String(s)) => Ok(s.clone()),
        Some(_) => Err(Error(
            "json: cannot unmarshal into Go value of type string".to_owned(),
        )),
    }
}

fn bool_field(v: Option<&Json>) -> Result<bool, Error> {
    match v {
        None | Some(Json::Null) => Ok(false),
        Some(Json::Bool(b)) => Ok(*b),
        Some(_) => Err(Error(
            "json: cannot unmarshal into Go value of type bool".to_owned(),
        )),
    }
}

fn int32_field(v: &Json) -> Result<i32, Error> {
    match v {
        Json::Null => Ok(0),
        Json::Number(n) => n.parse::<i32>().map_err(|_| {
            Error(format!(
                "json: cannot unmarshal number {n} into Go value of type int32"
            ))
        }),
        _ => Err(Error(
            "json: cannot unmarshal into Go value of type int32".to_owned(),
        )),
    }
}

/// One `added_tokens` entry.
struct AddedToken {
    id: i32,
    content: String,
    special: bool,
    normalized: bool,
}

/// `loadFromTokenizerJSON`. The streamed reader ([`streamed::load`]) takes the usual
/// tokenizer.json in one pass without first building its vocabulary and merges as a document;
/// whatever it does not take exactly as the document reader would, it declines, and the document
/// reader reads it, so every error keeps today's words and today's order.
fn load_from_tokenizer_json(bytes: &[u8]) -> Result<Tokenizer, Error> {
    if let Some(t) = streamed::load(bytes) {
        return Ok(t);
    }
    load_from_tokenizer_document(bytes)
}

/// The document reader: tokenizer.json parsed whole as one document, then read (today's reader).
pub(super) fn load_from_tokenizer_document(bytes: &[u8]) -> Result<Tokenizer, Error> {
    let fail = |e: Error| Error(format!("failed to parse tokenizer: {e}"));
    let text = std::str::from_utf8(bytes).map_err(|e| fail(Error(e.to_string())))?;
    let doc = go_json::parse(text).map_err(fail)?;
    let root = members(Some(&doc)).map_err(fail)?;
    build_tokenizer(root, None)
}

/// The vocabulary entries, in document order with repeated keys kept, and the merges that the
/// streamed reader read itself.
struct StreamedParts {
    vocab: Vec<(String, i32)>,
    merges: Vec<String>,
}

/// Go's loader over the document's root members; the vocabulary and merges come from
/// `streamed` when the streamed reader took them, else from the document as before.
fn build_tokenizer(
    root: &[(String, Json)],
    streamed: Option<StreamedParts>,
) -> Result<Tokenizer, Error> {
    let fail = |e: Error| Error(format!("failed to parse tokenizer: {e}"));
    let model = members(field(root, "model")).map_err(fail)?;
    let model_type = string_field(field(model, "type")).map_err(fail)?;
    let ignore_merges = bool_field(field(model, "ignore_merges")).map_err(fail)?;
    let (vocab_entries, streamed_merges) = if let Some(parts) = streamed {
        (parts.vocab, Some(parts.merges))
    } else {
        let mut vocab_entries: Vec<(String, i32)> = Vec::new();
        match field(model, "vocab") {
            None | Some(Json::Null) => {}
            Some(Json::Object(m)) => {
                for (k, v) in m {
                    vocab_entries.push((k.clone(), int32_field(v).map_err(fail)?));
                }
            }
            Some(_) => return Err(fail(Error("json: cannot unmarshal vocab".to_owned()))),
        }
        (vocab_entries, None)
    };
    let merges_raw = field(model, "merges");
    let pre_tokenizer = field(root, "pre_tokenizer");
    let normalizer = members(field(root, "normalizer")).map_err(fail)?;
    let normalizer_type = string_field(field(normalizer, "type")).map_err(fail)?;
    let normalizer_pattern = members(field(normalizer, "pattern")).map_err(fail)?;
    let normalizer_pattern_string = match field(normalizer_pattern, "String") {
        None | Some(Json::Null) => None,
        Some(Json::String(s)) => Some(s.clone()),
        Some(_) => return Err(fail(Error("json: cannot unmarshal String".to_owned()))),
    };
    let normalizer_content = string_field(field(normalizer, "content")).map_err(fail)?;
    let decoder = field(root, "decoder");
    let mut added_tokens: Vec<AddedToken> = Vec::new();
    match field(root, "added_tokens") {
        None | Some(Json::Null) => {}
        Some(Json::Array(items)) => {
            for item in items {
                let m = members(Some(item)).map_err(fail)?;
                added_tokens.push(AddedToken {
                    id: field(m, "id").map_or(Ok(0), int32_field).map_err(fail)?,
                    content: string_field(field(m, "content")).map_err(fail)?,
                    special: bool_field(field(m, "special")).map_err(fail)?,
                    normalized: bool_field(field(m, "normalized")).map_err(fail)?,
                });
            }
        }
        Some(_) => {
            return Err(fail(Error(
                "json: cannot unmarshal added_tokens".to_owned(),
            )));
        }
    }

    // Covers SentencePiece and BPE models
    if model_type != "BPE" {
        return Err(Error(format!("unsupported tokenizer type: {model_type}")));
    }

    // Parse merges - can be []string (Llama) or [][]string (GPT-OSS).
    let merges_strings = match streamed_merges {
        Some(merges) => merges,
        None => parse_merges(merges_raw)?,
    };

    // The vocabulary map keeps the last of a repeated key, as a Go map does.
    let mut reverse: HashMap<String, i32> = HashMap::with_capacity(vocab_entries.len());
    for (k, id) in &vocab_entries {
        reverse.insert(k.clone(), *id);
    }

    // Build tokenizer
    let mut t = Tokenizer {
        vocab: Vocabulary {
            values: vec![String::new(); reverse.len()],
            reverse,
            merges: HashMap::with_capacity(merges_strings.len()),
            bos: -1,
            pad: -1,
            ..Vocabulary::default()
        },
        ..Tokenizer::default()
    };

    // Build values array (Go ranges over its map, so which of two tokens sharing an id wins is
    // not fixed there; here the later in the document wins).
    for (token, &id) in &t.vocab.reverse {
        let Ok(id) = usize::try_from(id) else {
            return Err(Error(format!("negative token id {id} for {token:?}")));
        };
        if id > MAX_VOCAB_ID {
            return Err(Error(format!(
                "token id {id} for {token:?} exceeds maximum {MAX_VOCAB_ID}"
            )));
        }
        if id >= t.vocab.values.len() {
            t.vocab.values.resize(id + 1, String::new());
        }
    }
    for (token, id) in &vocab_entries {
        if t.vocab.reverse.get(token) == Some(id)
            && let Ok(id) = usize::try_from(*id)
        {
            t.vocab.values[id].clone_from(token);
        }
    }

    // Build merges map
    for (i, merge) in merges_strings.into_iter().enumerate() {
        t.vocab.merges.insert(merge, i);
    }

    // Add all added_tokens to vocabulary and special tokens map.
    // HuggingFace treats ALL added_tokens as special for tokenization purposes -
    // they bypass BPE and get their own token ID. The "special" flag just indicates
    // if it's a "truly special" token like BOS/EOS/PAD, but for tokenization we need
    // to treat all added_tokens as special to match HuggingFace behavior.
    for tok in &added_tokens {
        // Hugging Face ignores empty added tokens; they cannot consume input.
        if tok.content.is_empty() {
            continue;
        }
        let Ok(id) = usize::try_from(tok.id) else {
            return Err(Error(format!("negative added token id {}", tok.id)));
        };
        if id > MAX_VOCAB_ID {
            return Err(Error(format!(
                "added token id {id} exceeds maximum {MAX_VOCAB_ID}"
            )));
        }
        if id >= t.vocab.values.len() {
            t.vocab.values.resize(id + 1, String::new());
        }
        t.vocab.values[id].clone_from(&tok.content);
        t.special_tokens.insert(tok.content.clone(), tok.id); // Add ALL added_tokens to special tokens
    }

    // Precompute byte token IDs for <0xNN> fallback
    init_byte_tokens(&mut t);

    // Determine tokenizer type
    t.typ = if detect_sentence_piece(decoder) {
        TokenizerType::SentencePiece
    } else {
        TokenizerType::Bpe
    };

    t.normalize_nfc = normalizer_type == "NFC";
    t.normalize_spaces = normalizer_type == "Replace"
        && normalizer_pattern_string.as_deref() == Some(" ")
        && normalizer_content == "▁";
    t.ignore_merges = ignore_merges;
    let pre_fail = |e: Error| Error(format!("failed to parse pre_tokenizer: {e}"));
    let pre = members(pre_tokenizer).map_err(pre_fail)?;
    let pre_type = string_field(field(pre, "type")).map_err(pre_fail)?;
    if pre_type == "Metaspace" {
        let m = Metaspace {
            replacement: string_field(field(pre, "replacement")).map_err(pre_fail)?,
            prepend_scheme: string_field(field(pre, "prepend_scheme")).map_err(pre_fail)?,
            split: bool_field(field(pre, "split")).map_err(pre_fail)?,
        };
        if m.replacement != "▁"
            || (m.prepend_scheme != "always"
                && m.prepend_scheme != "first"
                && m.prepend_scheme != "never")
        {
            return Err(Error(format!(
                "unsupported Metaspace pretokenizer: {}",
                pre_tokenizer.map(go_json::write_json).unwrap_or_default()
            )));
        }
        t.metaspace = Some(m);
        t.typ = TokenizerType::SentencePiece;
    }
    if t.typ == TokenizerType::Bpe {
        t.pretokenizer = Some(load_pretokenizers(pre_tokenizer)?);
    }

    // Hugging Face ignores empty added_tokens entries and uses last-entry-wins per id.
    let mut special_by_id: HashMap<i32, bool> = HashMap::new();
    for tok in &added_tokens {
        if tok.content.is_empty() {
            continue;
        }
        special_by_id.insert(tok.id, tok.special);
    }
    t.special_token_ids = special_by_id
        .into_iter()
        .filter_map(|(id, is_special)| is_special.then_some(id))
        .collect();
    t.special_token_ids.sort_unstable();

    // Hugging Face gives special tokens precedence when normalization maps
    // different added-token spellings to the same pattern.
    for special in [true, false] {
        for tok in &added_tokens {
            if tok.special != special {
                continue;
            }
            if tok.normalized {
                let pattern = t.normalize(&tok.content);
                t.normalized_token_matcher.add(&pattern, &tok.content);
            } else {
                t.special_token_matcher.add(&tok.content, &tok.content);
            }
        }
    }
    t.parallel_cut_mode = t.compute_parallel_cut_mode();

    Ok(t)
}

/// The merges as `[]string` or, failing that, as `[][]string` pairs joined by a space.
fn parse_merges(raw: Option<&Json>) -> Result<Vec<String>, Error> {
    let items = match raw {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(Json::Array(items)) => items,
        Some(_) => {
            return Err(Error(
                "failed to parse merges: json: cannot unmarshal into [][]string".to_owned(),
            ));
        }
    };
    let as_strings: Option<Vec<String>> = items
        .iter()
        .map(|i| match i {
            Json::String(s) => Some(s.clone()),
            Json::Null => Some(String::new()),
            _ => None,
        })
        .collect();
    if let Some(strings) = as_strings {
        return Ok(strings);
    }
    // Try array of arrays format
    let mut out = Vec::with_capacity(items.len());
    for i in items {
        let pair: Vec<String> = match i {
            Json::Null => Vec::new(),
            Json::Array(p) => p
                .iter()
                .map(|s| match s {
                    Json::String(s) => Ok(s.clone()),
                    Json::Null => Ok(String::new()),
                    _ => Err(Error(
                        "failed to parse merges: json: cannot unmarshal into string".to_owned(),
                    )),
                })
                .collect::<Result<_, _>>()?,
            _ => {
                return Err(Error(
                    "failed to parse merges: json: cannot unmarshal into []string".to_owned(),
                ));
            }
        };
        if pair.len() != 2 {
            return Err(Error(format!(
                "failed to parse merges: expected merge pair of length 2, got {}",
                pair.len()
            )));
        }
        out.push(format!("{} {}", pair[0], pair[1]));
    }
    Ok(out)
}

/// `parseTokenIDs`: a number, or the numbers of an array, as int32 (truncated, as Go converts).
#[allow(
    clippy::cast_possible_truncation,
    reason = "Go's int32(float64) for a token id"
)]
fn parse_token_ids(v: Option<&Any>) -> Vec<i32> {
    match v {
        Some(Any::Float(f)) => vec![*f as i32],
        Some(Any::Array(items)) => items
            .iter()
            .filter_map(|i| match i {
                Any::Float(f) => Some(*f as i32),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// `extractTokenString`: a token as a string or as an object's `content`.
fn extract_token_string(v: Option<&Any>) -> String {
    match v {
        Some(Any::String(s)) => s.clone(),
        Some(Any::Map(m)) => match m.get("content") {
            Some(Any::String(s)) => s.clone(),
            _ => String::new(),
        },
        _ => String::new(),
    }
}

/// A companion file read as Go reads it into a struct of `interface{}` fields: `None` when Go's
/// `json.Unmarshal` would fail (then Go skips that file).
fn config_object(bytes: &[u8]) -> Option<Vec<(String, Any)>> {
    let doc = go_json::parse(std::str::from_utf8(bytes).ok()?).ok()?;
    match &doc {
        Json::Null => Some(Vec::new()),
        Json::Object(m) => m
            .iter()
            .map(|(k, v)| go_json::to_any(v, false).ok().map(|a| (k.clone(), a)))
            .collect(),
        _ => None,
    }
}

fn any_field<'a>(m: &'a [(String, Any)], name: &str) -> Option<&'a Any> {
    m.iter()
        .rev()
        .find(|(k, _)| equal_fold(name, k))
        .map(|(_, v)| v)
}

/// `applySpecialTokenConfig`.
fn apply_special_token_config(t: &mut Tokenizer, config: &TokenizerConfig) {
    // Priority 1: generation_config.json
    if !config.generation_config_json.is_empty()
        && let Some(gen_config) = config_object(&config.generation_config_json)
    {
        let ids = parse_token_ids(any_field(&gen_config, "eos_token_id"));
        if !ids.is_empty() {
            t.vocab.eos = ids;
        }
        let ids = parse_token_ids(any_field(&gen_config, "bos_token_id"));
        if let Some(&first) = ids.first() {
            t.vocab.bos = first;
        }
    }

    // Priority 2: config.json
    if !config.config_json.is_empty()
        && (t.vocab.eos.is_empty() || t.vocab.bos < 0)
        && let Some(model_config) = config_object(&config.config_json)
    {
        if t.vocab.eos.is_empty() {
            let ids = parse_token_ids(any_field(&model_config, "eos_token_id"));
            if !ids.is_empty() {
                t.vocab.eos = ids;
            }
        }
        if t.vocab.bos < 0 {
            let ids = parse_token_ids(any_field(&model_config, "bos_token_id"));
            if let Some(&first) = ids.first() {
                t.vocab.bos = first;
            }
        }
    }

    // Priority 3: tokenizer_config.json
    if !config.tokenizer_config_json.is_empty()
        && let Some(tok_config) = config_object(&config.tokenizer_config_json)
        // AddBOSToken and AddEOSToken are *bool: another JSON type fails Go's whole Unmarshal.
        && ["add_bos_token", "add_eos_token"].iter().all(|k| {
            matches!(any_field(&tok_config, k), None | Some(Any::Null | Any::Bool(_)))
        })
    {
        if t.vocab.bos < 0 {
            let bos_str = extract_token_string(any_field(&tok_config, "bos_token"));
            if !bos_str.is_empty()
                && let Some(&id) = t.special_tokens.get(&bos_str)
            {
                t.vocab.bos = id;
            }
        }
        if t.vocab.eos.is_empty() {
            let eos_str = extract_token_string(any_field(&tok_config, "eos_token"));
            if !eos_str.is_empty()
                && let Some(&id) = t.special_tokens.get(&eos_str)
            {
                t.vocab.eos = vec![id];
            }
        }
        if t.vocab.pad < 0 {
            let pad_str = extract_token_string(any_field(&tok_config, "pad_token"));
            if !pad_str.is_empty()
                && let Some(&id) = t.special_tokens.get(&pad_str)
            {
                t.vocab.pad = id;
            }
        }
        if let Some(Any::Bool(b)) = any_field(&tok_config, "add_bos_token") {
            t.vocab.add_bos = *b;
        }
        if let Some(Any::Bool(b)) = any_field(&tok_config, "add_eos_token") {
            t.vocab.add_eos = *b;
        }
    }

    // Priority 4: special_tokens_map.json (a Go map: exact keys)
    if !config.special_tokens_map_json.is_empty()
        && let Some(tokens_map) = config_object(&config.special_tokens_map_json)
    {
        let get = |name: &str| {
            tokens_map
                .iter()
                .rev()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v)
        };
        if t.vocab.bos < 0 {
            let bos_str = extract_token_string(get("bos_token"));
            if !bos_str.is_empty()
                && let Some(&id) = t.special_tokens.get(&bos_str)
            {
                t.vocab.bos = id;
            }
        }
        if t.vocab.eos.is_empty() {
            let eos_str = extract_token_string(get("eos_token"));
            if !eos_str.is_empty()
                && let Some(&id) = t.special_tokens.get(&eos_str)
            {
                t.vocab.eos = vec![id];
            }
        }
        if t.vocab.pad < 0 {
            let pad_str = extract_token_string(get("pad_token"));
            if !pad_str.is_empty()
                && let Some(&id) = t.special_tokens.get(&pad_str)
            {
                t.vocab.pad = id;
            }
        }
    }
}

/// `detectSentencePiece`: a `Sequence` decoder with a `Replace` of `▁` (`SentencePiece` style),
/// as opposed to GPT-2 byte-level encoding.
fn detect_sentence_piece(doc: Option<&Json>) -> bool {
    let Some(Json::Object(seq)) = doc else {
        return false;
    };
    // Check for Sequence decoder with Replace step (SentencePiece style)
    if matches!(field(seq, "type"), Some(Json::String(s)) if s == "Sequence")
        && let Some(Json::Array(decoders)) = field(seq, "decoders")
    {
        for dec in decoders {
            let Json::Object(dec) = dec else { continue };
            let is_replace = matches!(field(dec, "type"), Some(Json::String(s)) if s == "Replace");
            let pattern = match field(dec, "pattern") {
                Some(Json::Object(p)) => field(p, "String"),
                _ => None,
            };
            // Look for Replace decoder that converts ▁ to space
            if is_replace && matches!(pattern, Some(Json::String(s)) if s == "▁") {
                return true;
            }
        }
    }
    false
}

/// `initByteTokens`: precomputes byte token ids for `<0xNN>` fallback encoding and single-byte
/// GPT-2 byte-level ids (`BYTE_TO_RUNE[b]`) for the `encode_chunk_into` fast path.
pub(crate) fn init_byte_tokens(t: &mut Tokenizer) {
    for (b, slot) in t.vocab.byte_tokens.iter_mut().enumerate() {
        *slot = t
            .vocab
            .reverse
            .get(&format!("<0x{b:02X}>"))
            .copied()
            .unwrap_or(-1);
    }
    init_byte_level_ids(&mut t.vocab);
}

/// Refuse a vocabulary that cannot encode every input (audit M-F6), as `native-tokenizer` refuses
/// uncovered input: the byte fallback would otherwise drop the bytes it has no token for, and the
/// encoded prompt (and the guard's count of it) would silently lose text.
///
/// A BPE tokenizer byte-level encodes every piece before its merges ([`super::BYTE_TO_RUNE`]), and
/// a merge only joins pieces into a vocabulary token, so a piece left unknown is one byte's scalar:
/// each of the 256 bytes needs its own byte-level token. A `<0xNN>` token does not stand in for it
/// there, because the byte-level decoder writes such a token back as its six characters, not as
/// the byte (`decode(encode("z"))` would be `<0x7A>`); only the `SentencePiece` decoder reads
/// `<0xNN>` back to its byte. A `SentencePiece` tokenizer merges Unicode scalars, so a piece left
/// unknown is any one scalar no token spells: every byte a multi-byte UTF-8 scalar can hold needs
/// its `<0xNN>` token, and every ASCII byte its own token or its `<0xNN>` one. It spells every
/// space `▁`, so it needs a standalone `▁` token too: the marker's own three `<0xNN>` bytes would
/// decode as the marker, not as a space (`a z` as `a▁z`).
///
/// Each of those tokens counts only where its id's decode slot, after the added tokens are
/// applied, spells that same token: two bytes whose tokens share an id would decode as one of them
/// (`yz` as `zz`). The read of 7d052d64b4 found both of those. A `SentencePiece` ASCII byte that
/// has its own token is judged by that token alone, since the encoder takes it before the
/// fallback: a valid `<0xNN>` beside a broken direct token does not excuse it (the read of
/// 4ed50289bc).
fn check_coverage(t: &Tokenizer) -> Result<(), Error> {
    // The token spelled `text` exists, and its id decodes as `text`.
    let decodes_as = |id: Option<i32>, text: &str| {
        id.and_then(|id| usize::try_from(id).ok())
            .and_then(|id| t.vocab.values.get(id))
            .is_some_and(|slot| slot == text)
    };
    let fallback = |b: usize| {
        decodes_as(
            t.vocab.byte_tokens.get(b).copied().filter(|&id| id >= 0),
            &format!("<0x{b:02X}>"),
        )
    };
    let uncovered = (0..256_usize).find(|&b| match t.typ {
        TokenizerType::Bpe => !super::BYTE_TO_RUNE.get(b).is_some_and(|&scalar| {
            let scalar = scalar.encode_utf8(&mut [0; 4]).to_owned();
            decodes_as(
                t.vocab.byte_level_ids.get(b).copied().filter(|&id| id >= 0),
                &scalar,
            )
        }),
        TokenizerType::SentencePiece => match u8::try_from(b) {
            // Never in UTF-8 (0xC0, 0xC1 and 0xF5..=0xFF), or a space, which is spelled `▁`.
            Ok(0xc0 | 0xc1 | 0xf5..=0xff | b' ') | Err(_) => false,
            // The encoder takes the byte's own token before its fallback, so where the
            // vocabulary has one it must decode as itself; the fallback counts only where it
            // has none (the read of 4ed50289bc).
            Ok(ascii @ 0x00..=0x7f) => {
                let own = char::from(ascii).encode_utf8(&mut [0; 4]).to_owned();
                match t.vocab.reverse.get(own.as_str()) {
                    Some(&id) => !decodes_as(Some(id), &own),
                    None => !fallback(b),
                }
            }
            Ok(_) => !fallback(b),
        },
    });
    if let Some(b) = uncovered {
        return Err(Error(format!(
            "the vocabulary cannot encode byte 0x{b:02X}: it has no token that decodes back to it \
             (its own byte-level token in BPE, its token or <0x{b:02X}> in SentencePiece, at an id \
             no other token shares), so input holding it would be dropped or misread"
        )));
    }
    if t.typ == TokenizerType::SentencePiece && !decodes_as(t.vocab.reverse.get("▁").copied(), "▁")
    {
        return Err(Error(
            "the SentencePiece vocabulary has no standalone ▁ token, so a space, which it spells \
             ▁, would decode as the marker itself"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Precomputes `vocab.byte_level_ids` from `vocab.reverse` for all 256 byte values.
pub(crate) fn init_byte_level_ids(vocab: &mut Vocabulary) {
    let mut utf8 = [0u8; 4];
    for (b, slot) in vocab.byte_level_ids.iter_mut().enumerate() {
        let s = super::BYTE_TO_RUNE[b].encode_utf8(&mut utf8);
        *slot = vocab.reverse.get(s).copied().unwrap_or(-1);
    }
}

/// tokenizer.json in one pass. The vocabulary (about 200,000 members) and the merges
/// (about 424,000 pairs) are read straight into the loader's vectors instead of being built as a
/// document first; every other member is still read by the document reader ([`go_json::parse`]
/// over that member's own text), so those members are the same values as before.
///
/// It takes only input it reads exactly as the document reader does, and DECLINES (`None`) the
/// rest: text that is not UTF-8 or not one JSON object, any syntax it does not expect, a key that
/// matches `model`, `vocab` or `merges` only case-insensitively or a repeated one, a vocabulary
/// or merges value of another shape (`null`, a non-integer id, a mixed or `null` merge), nesting
/// deeper than [`MAX_DEPTH`], and any error of the build. [`load_from_tokenizer_json`] then reads
/// the input with the document reader, so every error keeps today's words and today's order.
pub(super) mod streamed {
    use super::{Json, StreamedParts, Tokenizer, build_tokenizer, go_json};
    use crate::api::equal_fold;

    /// Deeper than this, decline: a member re-read alone starts at depth 0, where the document
    /// counts from the root (its limit is 10,000).
    const MAX_DEPTH: usize = 1_000;

    /// The tokenizer, or `None` when the document reader must read this input.
    pub(in crate::tokenizer) fn load(bytes: &[u8]) -> Option<Tokenizer> {
        let text = std::str::from_utf8(bytes).ok()?;
        let mut r = Reader {
            text,
            s: text.as_bytes(),
            i: 0,
        };
        r.space();
        let mut root: Vec<(String, Json)> = Vec::new();
        let mut parts: Option<StreamedParts> = None;
        r.object(|r, key| {
            if key == "model" {
                if parts.is_some() {
                    return None;
                }
                let (model, streamed) = r.model()?;
                root.push((key, Json::Object(model)));
                parts = Some(streamed);
            } else {
                if equal_fold(&key, "model") {
                    return None;
                }
                let value = r.member_document()?;
                root.push((key, value));
            }
            Some(())
        })?;
        r.space();
        if r.i != r.s.len() {
            return None;
        }
        build_tokenizer(&root, Some(parts?)).ok()
    }

    struct Reader<'a> {
        text: &'a str,
        s: &'a [u8],
        i: usize,
    }

    impl Reader<'_> {
        fn space(&mut self) {
            while matches!(self.s.get(self.i), Some(b' ' | b'\t' | b'\n' | b'\r')) {
                self.i += 1;
            }
        }

        fn peek(&self) -> Option<u8> {
            self.s.get(self.i).copied()
        }

        fn expect(&mut self, c: u8) -> Option<()> {
            (self.peek()? == c).then(|| self.i += 1)
        }

        /// An object, calling `member` with each key and the reader at the start of its value.
        fn object(
            &mut self,
            mut member: impl FnMut(&mut Self, String) -> Option<()>,
        ) -> Option<()> {
            self.expect(b'{')?;
            self.space();
            if self.peek()? == b'}' {
                self.i += 1;
                return Some(());
            }
            loop {
                self.space();
                if self.peek()? != b'"' {
                    return None;
                }
                let key = self.string()?;
                self.space();
                self.expect(b':')?;
                self.space();
                member(self, key)?;
                self.space();
                match self.peek()? {
                    b',' => self.i += 1,
                    b'}' => {
                        self.i += 1;
                        return Some(());
                    }
                    _ => return None,
                }
            }
        }

        /// The `model` object: its vocabulary and merges read here, every other member by the
        /// document reader.
        fn model(&mut self) -> Option<(Vec<(String, Json)>, StreamedParts)> {
            let mut members: Vec<(String, Json)> = Vec::new();
            let mut vocab: Option<Vec<(String, i32)>> = None;
            let mut merges: Option<Vec<String>> = None;
            self.object(|r, key| {
                match key.as_str() {
                    "vocab" => {
                        if vocab.is_some() {
                            return None;
                        }
                        vocab = Some(r.vocab()?);
                    }
                    "merges" => {
                        if merges.is_some() {
                            return None;
                        }
                        merges = Some(r.merges()?);
                    }
                    _ => {
                        if equal_fold(&key, "vocab") || equal_fold(&key, "merges") {
                            return None;
                        }
                        let value = r.member_document()?;
                        members.push((key, value));
                    }
                }
                Some(())
            })?;
            Some((
                members,
                StreamedParts {
                    vocab: vocab.unwrap_or_default(),
                    merges: merges.unwrap_or_default(),
                },
            ))
        }

        /// `{"token": id, ...}` in document order, repeated keys kept, as the document reader's
        /// `int32_field` takes each id: `null` as 0, a number by `i32`'s parse of its text.
        fn vocab(&mut self) -> Option<Vec<(String, i32)>> {
            if self.peek()? != b'{' {
                return None;
            }
            let mut out: Vec<(String, i32)> = Vec::new();
            self.object(|r, key| {
                let id = if r.s.get(r.i..r.i + 4) == Some(b"null") {
                    r.i += 4;
                    0
                } else {
                    r.number()?.parse::<i32>().ok()?
                };
                out.push((key, id));
                Some(())
            })?;
            Some(out)
        }

        /// `["a b", ...]` as it is, or `[["a", "b"], ...]` as `"a b"`; one form throughout.
        fn merges(&mut self) -> Option<Vec<String>> {
            self.expect(b'[')?;
            self.space();
            let mut out: Vec<String> = Vec::new();
            if self.peek()? == b']' {
                self.i += 1;
                return Some(out);
            }
            let mut pairs: Option<bool> = None;
            loop {
                self.space();
                match self.peek()? {
                    b'"' => {
                        if pairs == Some(true) {
                            return None;
                        }
                        pairs = Some(false);
                        out.push(self.string()?);
                    }
                    b'[' => {
                        if pairs == Some(false) {
                            return None;
                        }
                        pairs = Some(true);
                        self.i += 1;
                        self.space();
                        if self.peek()? != b'"' {
                            return None;
                        }
                        let mut pair = String::new();
                        self.string_into(&mut pair)?;
                        self.space();
                        self.expect(b',')?;
                        self.space();
                        if self.peek()? != b'"' {
                            return None;
                        }
                        pair.push(' ');
                        self.string_into(&mut pair)?;
                        self.space();
                        self.expect(b']')?;
                        out.push(pair);
                    }
                    _ => return None,
                }
                self.space();
                match self.peek()? {
                    b',' => self.i += 1,
                    b']' => {
                        self.i += 1;
                        return Some(out);
                    }
                    _ => return None,
                }
            }
        }

        /// One member's value read by the document reader over its own text.
        fn member_document(&mut self) -> Option<Json> {
            let start = self.i;
            self.skip_value()?;
            go_json::parse(self.text.get(start..self.i)?).ok()
        }

        /// To the end of one value, brackets balanced and strings skipped; the document reader
        /// then checks every byte of it.
        fn skip_value(&mut self) -> Option<()> {
            let mut depth: usize = 0;
            loop {
                self.space();
                match self.peek()? {
                    b'{' | b'[' => {
                        depth += 1;
                        if depth > MAX_DEPTH {
                            return None;
                        }
                        self.i += 1;
                    }
                    b'}' | b']' => {
                        depth = depth.checked_sub(1)?;
                        self.i += 1;
                    }
                    b'"' => self.skip_string()?,
                    b',' | b':' => {
                        if depth == 0 {
                            return None;
                        }
                        self.i += 1;
                    }
                    _ => {
                        let start = self.i;
                        while matches!(
                            self.peek(),
                            Some(b'0'..=b'9' | b'a'..=b'z' | b'A'..=b'Z' | b'-' | b'+' | b'.')
                        ) {
                            self.i += 1;
                        }
                        if self.i == start {
                            return None;
                        }
                    }
                }
                if depth == 0 {
                    return Some(());
                }
            }
        }

        fn skip_string(&mut self) -> Option<()> {
            self.i += 1;
            loop {
                match self.peek()? {
                    b'"' => {
                        self.i += 1;
                        return Some(());
                    }
                    b'\\' => self.i += 2,
                    0x00..=0x1f => return None,
                    _ => self.i += 1,
                }
            }
        }

        /// A JSON number's text, by Go's grammar (as the document reader's `number`).
        fn number(&mut self) -> Option<&str> {
            let start = self.i;
            if self.peek() == Some(b'-') {
                self.i += 1;
            }
            match self.peek()? {
                b'0' => self.i += 1,
                b'1'..=b'9' => {
                    while matches!(self.peek(), Some(b'0'..=b'9')) {
                        self.i += 1;
                    }
                }
                _ => return None,
            }
            if self.peek() == Some(b'.') {
                self.i += 1;
                if !self.peek()?.is_ascii_digit() {
                    return None;
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.i += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.i += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.i += 1;
                }
                if !self.peek()?.is_ascii_digit() {
                    return None;
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.i += 1;
                }
            }
            self.text.get(start..self.i)
        }

        fn string(&mut self) -> Option<String> {
            let mut out = String::new();
            self.string_into(&mut out)?;
            Some(out)
        }

        fn hex4(&self, at: usize) -> Option<u32> {
            let digits = self.s.get(at..at + 4)?;
            let mut r = 0u32;
            for &d in digits {
                let v = match d {
                    b'0'..=b'9' => d - b'0',
                    b'a'..=b'f' => d - b'a' + 10,
                    b'A'..=b'F' => d - b'A' + 10,
                    _ => return None,
                };
                r = r * 16 + u32::from(v);
            }
            Some(r)
        }

        /// The string at the reader, unescaped onto `out` exactly as the document reader's
        /// `string` unescapes it (a lone or broken surrogate escape becomes U+FFFD); `None` where
        /// that reader refuses.
        fn string_into(&mut self, out: &mut String) -> Option<()> {
            self.i += 1;
            let mut run = self.i;
            loop {
                let c = self.peek()?;
                match c {
                    b'"' => {
                        out.push_str(self.text.get(run..self.i)?);
                        self.i += 1;
                        return Some(());
                    }
                    b'\\' => {
                        out.push_str(self.text.get(run..self.i)?);
                        let e = *self.s.get(self.i + 1)?;
                        self.i += 2;
                        let simple = match e {
                            b'"' => Some('"'),
                            b'\\' => Some('\\'),
                            b'/' => Some('/'),
                            b'b' => Some('\u{8}'),
                            b'f' => Some('\u{c}'),
                            b'n' => Some('\n'),
                            b'r' => Some('\r'),
                            b't' => Some('\t'),
                            b'u' => None,
                            _ => return None,
                        };
                        if let Some(ch) = simple {
                            out.push(ch);
                        } else {
                            let rr = self.hex4(self.i)?;
                            self.i += 4;
                            let mut scalar = rr;
                            if (0xd800..0xe000).contains(&rr) {
                                let pair = if self.s.get(self.i) == Some(&b'\\')
                                    && self.s.get(self.i + 1) == Some(&b'u')
                                {
                                    self.hex4(self.i + 2)
                                } else {
                                    None
                                };
                                match pair {
                                    Some(rr1)
                                        if (0xd800..0xdc00).contains(&rr)
                                            && (0xdc00..0xe000).contains(&rr1) =>
                                    {
                                        scalar = ((rr - 0xd800) << 10 | (rr1 - 0xdc00)) + 0x10000;
                                        self.i += 6;
                                    }
                                    _ => scalar = 0xfffd,
                                }
                            }
                            out.push(char::from_u32(scalar).unwrap_or('\u{fffd}'));
                        }
                        run = self.i;
                    }
                    0x00..=0x1f => return None,
                    _ => self.i += 1,
                }
            }
        }
    }
}
