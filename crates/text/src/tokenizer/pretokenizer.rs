// Ported from Ollama's mlxrunner/tokenizer/tokenizer_pretokenizer.go (MIT licence), see
// LICENSE-ollama. Go compiles each rewritten pattern with its RE2 `regexp`; this port compiles
// it with `super::regex`, which has the same leftmost-first semantics for what it admits and
// refuses the rest at load.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::items_after_statements,
    reason = "a one-to-one port of Go's byte walk over the pattern and of its match offsets: every index is below a length checked on the line before, as in the Go code"
)]

use crate::go_json::{Error, Json};

use super::load::field;
use super::regex::{self, Regex, RegexScratch};
use super::unicode;

const DEFAULT_BPE_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// `pretokenizer`.
#[derive(Clone, Debug, Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "Go's pretokenizer struct, field for field"
)]
pub(crate) struct Pretokenizer {
    pub(crate) re: Option<Regex>,
    pub(crate) whitespace_group: isize,
    pub(crate) right_digits: bool,
    pub(crate) behavior: String,
    pub(crate) invert: bool,
    pub(crate) prefix_space: bool,
    pub(crate) byte_level: bool,
}

fn str_field(m: &[(String, Json)], name: &str) -> Result<String, Error> {
    match field(m, name) {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::String(s)) => Ok(s.clone()),
        Some(_) => Err(Error(format!(
            "invalid pretokenizer: json: cannot unmarshal into Go struct field .{name} of type string"
        ))),
    }
}

fn bool_field(m: &[(String, Json)], name: &str) -> Result<Option<bool>, Error> {
    match field(m, name) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(Error(format!(
            "invalid pretokenizer: json: cannot unmarshal into Go struct field .{name} of type bool"
        ))),
    }
}

/// `loadPretokenizers`: the stages of the pre-tokenizer, a `Sequence` flattened in order.
pub(crate) fn load_pretokenizers(doc: Option<&Json>) -> Result<Vec<Pretokenizer>, Error> {
    let Some(doc) = doc.filter(|d| !d.is_null()) else {
        let pt = compile_split(DEFAULT_BPE_PATTERN, "Isolated", false)?;
        return Ok(vec![pt]);
    };
    let mut all: Vec<Pretokenizer> = Vec::new();
    let mut pending: Vec<&Json> = vec![doc];
    while let Some(doc) = pending.pop() {
        let members: &[(String, Json)] = match doc {
            Json::Object(m) => m,
            Json::Null => &[],
            _ => {
                return Err(Error(
                    "invalid pretokenizer: json: cannot unmarshal into Go value of type struct"
                        .to_owned(),
                ));
            }
        };
        let kind = str_field(members, "type")?;
        let children: Vec<&Json> = match field(members, "pretokenizers") {
            None | Some(Json::Null) => Vec::new(),
            Some(Json::Array(items)) => items.iter().collect(),
            Some(_) => {
                return Err(Error(
                    "invalid pretokenizer: json: cannot unmarshal into []json.RawMessage"
                        .to_owned(),
                ));
            }
        };
        let pattern: &[(String, Json)] = match field(members, "pattern") {
            None | Some(Json::Null) => &[],
            Some(Json::Object(p)) => p,
            Some(_) => {
                return Err(Error(
                    "invalid pretokenizer: json: cannot unmarshal into Go struct field .pattern"
                        .to_owned(),
                ));
            }
        };
        let regex_pattern = str_field(pattern, "Regex")?;
        let string_pattern = match field(pattern, "String") {
            None | Some(Json::Null) => None,
            Some(Json::String(s)) => Some(s.clone()),
            Some(_) => {
                return Err(Error(
                    "invalid pretokenizer: json: cannot unmarshal into Go struct field .String"
                        .to_owned(),
                ));
            }
        };
        let behavior = str_field(members, "behavior")?;
        let invert = bool_field(members, "invert")?.unwrap_or(false);
        let use_regex = bool_field(members, "use_regex")?;
        let add_prefix_space = bool_field(members, "add_prefix_space")?.unwrap_or(false);
        let mut pt = match kind.as_str() {
            "Sequence" => {
                // Stack children in reverse to retain their published execution order.
                pending.extend(children.into_iter().rev());
                continue;
            }
            "Split" => {
                let pattern = match &string_pattern {
                    Some(s) => quote_meta(s),
                    None => regex_pattern,
                };
                compile_split(&pattern, &behavior, invert)?
            }
            "ByteLevel" => {
                let mut pt = if use_regex.unwrap_or(true) {
                    compile_split(DEFAULT_BPE_PATTERN, "Isolated", false)?
                } else {
                    Pretokenizer::default()
                };
                pt.prefix_space = add_prefix_space;
                pt.byte_level = true;
                pt
            }
            other => {
                return Err(Error(format!("unsupported pretokenizer {}", go_q(other))));
            }
        };
        pt.behavior.shrink_to_fit();
        all.push(pt);
    }
    let n = all.len();
    let mut keep = n;
    for (i, pt) in all.iter().enumerate() {
        // Byte mapping happens in encodeChunkInto, after the splitting pipeline.
        if pt.byte_level {
            if i != n - 1 {
                return Err(Error("ByteLevel must be the final pretokenizer".to_owned()));
            }
            if pt.re.is_none() && !pt.prefix_space {
                keep = i;
            }
        }
    }
    all.truncate(keep);
    Ok(all)
}

/// Go's `%q` for the names in these errors.
fn go_q(s: &str) -> String {
    format!("{s:?}")
}

/// `regexp.QuoteMeta`.
fn quote_meta(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for c in s.chars() {
        if r"\.+*?()|[]{}^$".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// The seven contraction literals, with an optional common apostrophe prefix.
fn is_contraction_group(group: &str) -> bool {
    let Some((body, tail)) = group.strip_prefix("(?i:").and_then(|s| s.split_once(')')) else {
        return false;
    };
    let factored = body.strip_prefix("'(?:").filter(|_| tail.starts_with(')'));
    let (body, prefix) = factored.map_or((body, "'"), |body| (body, ""));
    let mut remaining = ["s", "t", "re", "ve", "m", "ll", "d"];
    for branch in body.split('|') {
        let Some(suffix) = branch.strip_prefix(prefix) else {
            return false;
        };
        let Some(found) = remaining
            .iter_mut()
            .find(|r| !r.is_empty() && **r == suffix)
        else {
            return false;
        };
        *found = "";
    }
    remaining.iter().all(|r| r.is_empty())
}

/// `compileSplit`: rewrites a Hugging Face (Oniguruma) split pattern into RE2 terms and
/// compiles it.
pub(crate) fn compile_split(
    pattern: &str,
    behavior: &str,
    invert: bool,
) -> Result<Pretokenizer, Error> {
    let mut pt = Pretokenizer {
        behavior: behavior.to_owned(),
        invert,
        whitespace_group: -1,
        ..Pretokenizer::default()
    };
    match behavior {
        "" | "Isolated" | "Removed" | "MergedWithPrevious" | "MergedWithNext" | "Contiguous" => {}
        _ => {
            return Err(Error(format!(
                "unsupported split behavior {}",
                go_q(behavior)
            )));
        }
    }
    let mut pattern = pattern.to_owned();
    // RE2 cannot express these lookaheads. Decimal groups are matched from
    // the right at a Unicode word boundary; a maximal newline run already
    // satisfies the negative newline lookahead.
    if pattern == r"\d{1,3}(?=(?:\d{3})*\b)" {
        pt.right_digits = true;
        r"\p{Nd}+".clone_into(&mut pattern);
    } else if pattern == r"(?:\r?\n)+(?!\r?\n)" {
        r"(?:\r?\n)+".clone_into(&mut pattern);
    }
    // A possessive run either succeeds at end of input or passes the same
    // maximal run to the fallback. Only a greedy run can give back a scalar.
    let whitespace_suffix = [
        (r"\s+(?!\S)|\s++", true),
        (r"\s+(?!\S)|\s+", true),
        (r"\s++(?!\S)|\s++", false),
        (r"\s++(?!\S)|\s+", false),
    ]
    .into_iter()
    .find_map(|(suffix, backtracks)| {
        let prefix = pattern.strip_suffix(suffix)?;
        let after_alternative = prefix.strip_suffix('|').is_some_and(|before_pipe| {
            before_pipe
                .bytes()
                .rev()
                .take_while(|&b| b == b'\\')
                .count()
                % 2
                == 0
        });
        (prefix.is_empty() || after_alternative).then_some((prefix, backtracks))
    });
    let mut trailing_whitespace = false;
    if let Some((prefix, backtracks)) = whitespace_suffix {
        pattern = if backtracks {
            format!(r"{prefix}(\s+)|\s+")
        } else {
            format!(r"{prefix}\s++")
        };
        trailing_whitespace = backtracks;
    }
    // Only noncapturing groups and the publisher contraction groups are
    // supported here. Oniguruma's other flag groups can differ from RE2:
    // full case folding matches ss to ß, and m changes dot/newline behavior.
    if pattern.match_indices("(?").any(|(i, _)| {
        let group = &pattern[i..];
        !group.starts_with("(?:") && !is_contraction_group(group)
    }) {
        return Err(Error(format!(
            "unsupported pretokenizer group in {}",
            go_q(&pattern)
        )));
    }
    // Oniguruma's whitespace class is Unicode; Go's \s is ASCII only.
    const SPACES: &str = r"\p{Z}\x{85}\x{9}-\x{D}";
    let p = pattern.as_bytes();
    let mut rewritten: Vec<u8> = Vec::with_capacity(p.len() * 2);
    let mut in_class = false;
    let mut i = 0;
    while i < p.len() {
        match p[i] {
            b'[' => {
                if in_class {
                    return Err(Error(format!(
                        "unsupported nested character class in {}",
                        go_q(&pattern)
                    )));
                }
                in_class = true;
            }
            b']' => in_class = false,
            b'&' => {
                if in_class && i + 1 < p.len() && p[i + 1] == b'&' {
                    return Err(Error(format!(
                        "unsupported character-class intersection in {}",
                        go_q(&pattern)
                    )));
                }
            }
            b'^' | b'$' => {
                if !in_class {
                    return Err(Error(format!(
                        "unsupported pretokenizer anchor in {}",
                        go_q(&pattern)
                    )));
                }
            }
            b'\\' if i + 1 < p.len() => {
                let next = p[i + 1];
                if matches!(next, b's' | b'd' | b'w' | b'S' | b'D' | b'W') {
                    let class = match next {
                        b'd' | b'D' => r"\p{Nd}",
                        b'w' | b'W' => r"\p{L}\p{M}\p{N}\p{Pc}",
                        _ => SPACES,
                    };
                    let negated = next.is_ascii_uppercase();
                    if negated && in_class {
                        return Err(Error(format!(
                            "unsupported negated Unicode class in {}",
                            go_q(&pattern)
                        )));
                    }
                    if !in_class {
                        rewritten.push(b'[');
                        if negated {
                            rewritten.push(b'^');
                        }
                    }
                    rewritten.extend_from_slice(class.as_bytes());
                    if !in_class {
                        rewritten.push(b']');
                    }
                    i += 2;
                    continue;
                }
                if matches!(next, b'b' | b'B' | b'A' | b'z') {
                    return Err(Error(format!(
                        "unsupported pretokenizer boundary in {}",
                        go_q(&pattern)
                    )));
                }
                rewritten.push(p[i]);
                rewritten.push(next);
                i += 2;
                continue;
            }
            _ => {}
        }
        rewritten.push(p[i]);
        i += 1;
    }
    // Only ASCII was inserted, at ASCII positions, so the rewrite is still UTF-8.
    let rewritten = String::from_utf8_lossy(&rewritten).into_owned();
    let re = regex::compile(&rewritten).map_err(|e| {
        Error(format!(
            "unsupported pretokenizer regex {}: {e}",
            go_q(&pattern)
        ))
    })?;
    if re.match_string("") {
        return Err(Error(format!(
            "pretokenizer regex {} matches empty input",
            go_q(&pattern)
        )));
    }
    if trailing_whitespace {
        pt.whitespace_group = isize::try_from(re.num_subexp()).unwrap_or(-1);
    }
    pt.re = Some(re);
    Ok(pt)
}

impl Pretokenizer {
    /// Streams the delimiter spans `(start, end)` of `text` without allocating a `Vec`, reusing
    /// `scratch` across matches.
    fn matches_for_each(
        &self,
        text: &str,
        scratch: &mut RegexScratch,
        mut emit: impl FnMut(usize, usize),
    ) {
        let Some(re) = &self.re else {
            return;
        };
        let mut offset = 0;
        while offset < text.len() {
            if !re.find_submatch_index_in(&text[offset..], scratch) {
                break;
            }
            let (Some(s0), Some(e0)) = (scratch.caps[0], scratch.caps[1]) else {
                break;
            };
            let (start, mut end) = (offset + s0, offset + e0);
            if self.right_digits {
                let next = text[end..].chars().next();
                let at_word = next.is_some_and(|r| {
                    unicode::is_letter(r)
                        || unicode::is_mark(r)
                        || unicode::is_number(r)
                        || unicode::is_pc(r)
                });
                if end == text.len() || !at_word {
                    let count = text[start..end].chars().count();
                    let mut size = count % 3;
                    if size == 0 {
                        size = 3;
                    }
                    let mut cursor = start;
                    for (i, r) in text[start..end].char_indices() {
                        size -= 1;
                        if size == 0 {
                            let next = start + i + r.len_utf8();
                            emit(cursor, next);
                            cursor = next;
                            size = 3;
                        }
                    }
                }
                offset = end;
                continue;
            }
            if let Ok(group) = usize::try_from(self.whitespace_group)
                && group > 0
                && scratch.caps.get(2 * group).copied().flatten().is_some()
                && end < text.len()
            {
                let size = text[start..end]
                    .chars()
                    .next_back()
                    .map_or(1, char::len_utf8);
                if end - start > size {
                    end -= size;
                }
            }
            emit(start, end);
            offset = end;
            if end == start {
                // A pattern that matches empty is refused at load; this keeps a loop bound.
                break;
            }
        }
    }

    /// Streams each split piece's byte range `(start, end)` within `text` (after any
    /// `prefix_space` has already been applied), with zero per-piece allocations.
    fn split_spans_for_each(
        &self,
        text: &str,
        scratch: &mut RegexScratch,
        mut emit: impl FnMut(usize, usize),
    ) {
        if self.re.is_none() {
            emit(0, text.len());
            return;
        }
        let mut st = SplitSpanState {
            behavior: &self.behavior,
            held: None,
            previous_delimiter: false,
        };
        let mut offset = 0;
        self.matches_for_each(text, scratch, |start, end| {
            if start > offset {
                st.push(offset, start, self.invert, &mut emit);
            }
            st.push(start, end, !self.invert, &mut emit);
            offset = end;
        });
        if offset < text.len() {
            st.push(offset, text.len(), self.invert, &mut emit);
        }
        st.finish(&mut emit);
    }

    /// Streams each split piece of `text` as a `&str` slice without allocating a `String` per
    /// piece (allocates only when `prefix_space` prepends a leading `' '`).
    pub(crate) fn split_for_each(
        &self,
        text: &str,
        scratch: &mut RegexScratch,
        mut emit: impl FnMut(&str),
    ) {
        if text.is_empty() {
            return;
        }
        let owned;
        let text = if self.prefix_space && !text.starts_with(' ') {
            owned = format!(" {text}");
            owned.as_str()
        } else {
            text
        };
        self.split_spans_for_each(text, scratch, |a, b| emit(&text[a..b]));
    }

    /// Appends borrowed `&'a str` subslices of `text` into `out`. Caller must ensure
    /// `!self.prefix_space`.
    pub(crate) fn split_borrowed_into<'a>(
        &self,
        text: &'a str,
        scratch: &mut RegexScratch,
        out: &mut Vec<&'a str>,
    ) {
        if text.is_empty() {
            return;
        }
        self.split_spans_for_each(text, scratch, |a, b| out.push(&text[a..b]));
    }
}

/// Streaming state for `split_spans_for_each`: holds at most one pending/extensible byte span
/// because every span fed into `push` is non-empty and strictly contiguous with the previous span.
struct SplitSpanState<'a> {
    behavior: &'a str,
    held: Option<(usize, usize)>,
    previous_delimiter: bool,
}

impl SplitSpanState<'_> {
    fn push(&mut self, a: usize, b: usize, delimiter: bool, emit: &mut impl FnMut(usize, usize)) {
        match self.behavior {
            "Removed" => {
                if !delimiter {
                    emit(a, b);
                }
            }
            "MergedWithPrevious" => {
                if delimiter
                    && !self.previous_delimiter
                    && let Some((_, end)) = &mut self.held
                {
                    *end = b;
                } else if let Some((ha, hb)) = self.held.replace((a, b)) {
                    emit(ha, hb);
                }
            }
            "MergedWithNext" => {
                if delimiter {
                    if let Some((ha, hb)) = self.held.replace((a, b)) {
                        emit(ha, hb);
                    }
                } else if let Some((ha, _)) = self.held.take() {
                    emit(ha, b);
                } else {
                    emit(a, b);
                }
            }
            "Contiguous" => {
                if delimiter == self.previous_delimiter
                    && let Some((_, end)) = &mut self.held
                {
                    *end = b;
                } else if let Some((ha, hb)) = self.held.replace((a, b)) {
                    emit(ha, hb);
                }
            }
            _ => emit(a, b),
        }
        self.previous_delimiter = delimiter;
    }

    fn finish(&mut self, emit: &mut impl FnMut(usize, usize)) {
        if let Some((ha, hb)) = self.held.take() {
            emit(ha, hb);
        }
    }
}
