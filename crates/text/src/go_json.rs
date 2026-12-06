// The parts of Go's encoding/json that these ported files depend on, and Ollama's
// model/renderers/json.go (`PythonJSON`, `PythonJSONCompact`, `pythonJSON`, `pythonScalar`).
// Ported from Ollama (MIT licence), see LICENSE-ollama.
//
// Go keeps a JSON number either as a float64 (`json.Unmarshal` into `any`) or as its own text
// (`json.Number`, `json.RawMessage`); it writes a `map[string]any` with its keys sorted and a
// `json.RawMessage` or an ordered map in its own order. The renderer's bytes depend on every one
// of those choices, so this module keeps them apart in [`Any`] and writes them as Go does.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "a one-to-one port of Go's byte walks: every index is below a length checked on the line before, as in the Go code, and offsets only grow within the input"
)]

use std::collections::BTreeMap;
use std::fmt;
use std::fmt::Write as _;

/// Go's `encoding/json` refusal, with a message in Go's words where it matters.
#[derive(Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Debug for Error {
    /// The length only: an error's words may quote a request (a name, a value), and no
    /// `Debug` prints request text. `Display` gives the words.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Error({} bytes)", self.0.len())
    }
}

/// A text's length for a hand-written `Debug`, which never prints the text itself.
pub(crate) struct ByteCount(pub(crate) usize);

impl fmt::Debug for ByteCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} bytes", self.0)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

fn err<T>(message: impl Into<String>) -> Result<T, Error> {
    Err(Error(message.into()))
}

/// One parsed JSON document as `json.RawMessage` holds it: number text, member order and repeated
/// keys all kept.
///
/// Cloned and dropped with a heap stack, not recursion. Its `Debug` prints only the kind and a
/// count (never a request's text); its `PartialEq` exists in test builds only, iterative too.
pub enum Json {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// A number, as its text.
    Number(String),
    /// A string, unescaped.
    String(String),
    /// An array.
    Array(Vec<Json>),
    /// An object: every member in document order, repeated keys included.
    Object(Vec<(String, Json)>),
}

impl Json {
    /// Whether this is `null`.
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// A copy of `self` whose containers hold `Null` in place of each member, keys kept.
    fn shallow(&self) -> Self {
        match self {
            Self::Null => Self::Null,
            Self::Bool(b) => Self::Bool(*b),
            Self::Number(n) => Self::Number(n.clone()),
            Self::String(s) => Self::String(s.clone()),
            Self::Array(items) => Self::Array(
                std::iter::repeat_with(|| Self::Null)
                    .take(items.len())
                    .collect(),
            ),
            Self::Object(members) => Self::Object(
                members
                    .iter()
                    .map(|(k, _)| (k.clone(), Self::Null))
                    .collect(),
            ),
        }
    }
}

impl Clone for Json {
    /// Copied level by level with a heap stack of (source, place) pairs, not recursion.
    fn clone(&self) -> Self {
        let mut out = Self::Null;
        {
            let mut stack: Vec<(&Self, &mut Self)> = vec![(self, &mut out)];
            while let Some((src, place)) = stack.pop() {
                *place = src.shallow();
                match (src, place) {
                    (Self::Array(s), Self::Array(d)) => stack.extend(s.iter().zip(d.iter_mut())),
                    (Self::Object(s), Self::Object(d)) => {
                        stack.extend(s.iter().map(|(_, v)| v).zip(d.iter_mut().map(|(_, v)| v)));
                    }
                    _ => {}
                }
            }
        }
        out
    }
}

impl fmt::Debug for Json {
    /// The kind and a count only: never the text, never recursion.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => f.write_str("Json::Null"),
            Self::Bool(_) => f.write_str("Json::Bool"),
            Self::Number(n) => write!(f, "Json::Number({} bytes)", n.len()),
            Self::String(s) => write!(f, "Json::String({} bytes)", s.len()),
            Self::Array(items) => write!(f, "Json::Array({} items)", items.len()),
            Self::Object(members) => write!(f, "Json::Object({} members)", members.len()),
        }
    }
}

#[cfg(test)]
impl PartialEq for Json {
    /// Test builds only: compared level by level with a heap stack, not recursion.
    fn eq(&self, other: &Self) -> bool {
        let mut stack = vec![(self, other)];
        while let Some(pair) = stack.pop() {
            match pair {
                (Self::Null, Self::Null) => {}
                (Self::Bool(a), Self::Bool(b)) if a == b => {}
                (Self::Number(a), Self::Number(b)) | (Self::String(a), Self::String(b))
                    if a == b => {}
                (Self::Array(a), Self::Array(b)) if a.len() == b.len() => {
                    stack.extend(a.iter().zip(b));
                }
                (Self::Object(a), Self::Object(b)) if a.len() == b.len() => {
                    for ((ka, va), (kb, vb)) in a.iter().zip(b) {
                        if ka != kb {
                            return false;
                        }
                        stack.push((va, vb));
                    }
                }
                _ => return false,
            }
        }
        true
    }
}

impl Drop for Json {
    /// Dropped with a heap stack, not recursion, so that a value nested 10,000 deep (Go's limit)
    /// does not run a small thread out of stack.
    fn drop(&mut self) {
        let nested = |v: &Json| matches!(v, Json::Array(_) | Json::Object(_));
        let mut stack: Vec<Json> = Vec::new();
        match self {
            Json::Array(items) if items.iter().any(nested) => stack.append(items),
            Json::Object(members) if members.iter().any(|(_, v)| nested(v)) => {
                stack.extend(members.drain(..).map(|(_, v)| v));
            }
            _ => return,
        }
        while let Some(mut v) = stack.pop() {
            match &mut v {
                Json::Array(items) => stack.append(items),
                Json::Object(members) => stack.extend(members.drain(..).map(|(_, v)| v)),
                _ => {}
            }
        }
    }
}

/// A Go `any` value as these files hold one.
///
/// Cloned and dropped with a heap stack, not recursion (see [`Json`]'s `Drop`). Its `Debug`
/// prints only the kind and a count; its `PartialEq` exists in test builds only, iterative too.
#[derive(Default)]
pub enum Any {
    /// `nil`.
    #[default]
    Null,
    /// `bool`.
    Bool(bool),
    /// `float64`: what `json.Unmarshal` stores for a number in an `any`.
    Float(f64),
    /// `json.Number` (or a Go integer): written as its own text.
    Number(String),
    /// `string`.
    String(String),
    /// `[]any` (or any Go slice of these).
    Array(Vec<Any>),
    /// `map[string]any`: `json.Marshal` writes its keys sorted.
    Map(BTreeMap<String, Any>),
    /// An insertion-ordered map (`orderedmap.Map`): written in its own order.
    Ordered(Vec<(String, Any)>),
    /// `json.RawMessage`: written as its own text, compacted (an empty one is refused, as Go's is).
    Raw(String),
}

impl Any {
    /// Whether this is `nil`.
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// A copy of `self` whose containers hold `Null` in place of each member, keys kept.
    fn shallow(&self) -> Self {
        let nulls = |n: usize| std::iter::repeat_with(|| Self::Null).take(n).collect();
        match self {
            Self::Null => Self::Null,
            Self::Bool(b) => Self::Bool(*b),
            Self::Float(f) => Self::Float(*f),
            Self::Number(n) => Self::Number(n.clone()),
            Self::String(s) => Self::String(s.clone()),
            Self::Array(items) => Self::Array(nulls(items.len())),
            Self::Map(members) => {
                Self::Map(members.keys().map(|k| (k.clone(), Self::Null)).collect())
            }
            Self::Ordered(members) => Self::Ordered(
                members
                    .iter()
                    .map(|(k, _)| (k.clone(), Self::Null))
                    .collect(),
            ),
            Self::Raw(raw) => Self::Raw(raw.clone()),
        }
    }
}

impl Clone for Any {
    /// Copied level by level with a heap stack of (source, place) pairs, not recursion.
    fn clone(&self) -> Self {
        let mut out = Self::Null;
        {
            let mut stack: Vec<(&Self, &mut Self)> = vec![(self, &mut out)];
            while let Some((src, place)) = stack.pop() {
                *place = src.shallow();
                match (src, place) {
                    (Self::Array(s), Self::Array(d)) => stack.extend(s.iter().zip(d.iter_mut())),
                    (Self::Map(s), Self::Map(d)) => stack.extend(s.values().zip(d.values_mut())),
                    (Self::Ordered(s), Self::Ordered(d)) => {
                        stack.extend(s.iter().map(|(_, v)| v).zip(d.iter_mut().map(|(_, v)| v)));
                    }
                    _ => {}
                }
            }
        }
        out
    }
}

impl fmt::Debug for Any {
    /// The kind and a count only: never the text, never recursion.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => f.write_str("Any::Null"),
            Self::Bool(_) => f.write_str("Any::Bool"),
            Self::Float(_) => f.write_str("Any::Float"),
            Self::Number(n) => write!(f, "Any::Number({} bytes)", n.len()),
            Self::String(s) => write!(f, "Any::String({} bytes)", s.len()),
            Self::Array(items) => write!(f, "Any::Array({} items)", items.len()),
            Self::Map(members) => write!(f, "Any::Map({} members)", members.len()),
            Self::Ordered(members) => write!(f, "Any::Ordered({} members)", members.len()),
            Self::Raw(raw) => write!(f, "Any::Raw({} bytes)", raw.len()),
        }
    }
}

#[cfg(test)]
impl PartialEq for Any {
    /// Test builds only: compared level by level with a heap stack, not recursion (a float as
    /// `==` compares it, as the derived comparison did).
    fn eq(&self, other: &Self) -> bool {
        let mut stack = vec![(self, other)];
        while let Some(pair) = stack.pop() {
            match pair {
                (Self::Null, Self::Null) => {}
                (Self::Bool(a), Self::Bool(b)) if a == b => {}
                #[allow(clippy::float_cmp, reason = "the derived comparison's own float ==")]
                (Self::Float(a), Self::Float(b)) if a == b => {}
                (Self::Number(a), Self::Number(b))
                | (Self::String(a), Self::String(b))
                | (Self::Raw(a), Self::Raw(b))
                    if a == b => {}
                (Self::Array(a), Self::Array(b)) if a.len() == b.len() => {
                    stack.extend(a.iter().zip(b));
                }
                (Self::Map(a), Self::Map(b)) if a.len() == b.len() => {
                    for ((ka, va), (kb, vb)) in a.iter().zip(b) {
                        if ka != kb {
                            return false;
                        }
                        stack.push((va, vb));
                    }
                }
                (Self::Ordered(a), Self::Ordered(b)) if a.len() == b.len() => {
                    for ((ka, va), (kb, vb)) in a.iter().zip(b) {
                        if ka != kb {
                            return false;
                        }
                        stack.push((va, vb));
                    }
                }
                _ => return false,
            }
        }
        true
    }
}

impl Drop for Any {
    /// Dropped with a heap stack, not recursion, as [`Json`] is.
    fn drop(&mut self) {
        let nested = |v: &Self| matches!(v, Self::Array(_) | Self::Map(_) | Self::Ordered(_));
        let mut stack: Vec<Self> = Vec::new();
        let take_members = |v: &mut Self, stack: &mut Vec<Self>| match v {
            Self::Array(items) => stack.append(items),
            Self::Map(members) => stack.extend(std::mem::take(members).into_values()),
            Self::Ordered(members) => stack.extend(members.drain(..).map(|(_, v)| v)),
            _ => {}
        };
        let deep = match &*self {
            Self::Array(items) => items.iter().any(nested),
            Self::Map(members) => members.values().any(nested),
            Self::Ordered(members) => members.iter().any(|(_, v)| nested(v)),
            _ => false,
        };
        if !deep {
            return;
        }
        take_members(self, &mut stack);
        while let Some(mut v) = stack.pop() {
            take_members(&mut v, &mut stack);
        }
    }
}

const MAX_NESTING_DEPTH: usize = 10_000;

/// Default ceiling on total JSON values parsed by [`parse`] (large enough for
/// multi-hundred-thousand-entry `tokenizer.json` files while preventing
/// multi-gigabyte tree blowup from dense 32 MiB arrays).
pub const MAX_JSON_NODES: usize = 4_000_000;

/// `json.Valid` and the document grammar of Go's decoder: whitespace of space, tab, newline and
/// carriage return around one value.
///
/// # Errors
/// The first byte Go's scanner refuses, or a document exceeding [`MAX_JSON_NODES`] values.
pub fn parse(text: &str) -> Result<Json, Error> {
    parse_bounded(text, MAX_JSON_NODES)
}

/// Like [`parse`], refusing any document containing more than `max_nodes` JSON values.
///
/// # Errors
/// The first byte Go's scanner refuses, or a document exceeding `max_nodes` values.
pub fn parse_bounded(text: &str, max_nodes: usize) -> Result<Json, Error> {
    let mut p = Parser {
        s: text.as_bytes(),
        i: 0,
        depth: 0,
        nodes: 0,
        max_nodes,
        ended: false,
    };
    p.space();
    let v = p.value()?;
    p.space();
    if p.i < p.s.len() {
        return err(format!(
            "invalid character {} after top-level value",
            quote_char(p.s[p.i])
        ));
    }
    Ok(v)
}

/// What `json.NewDecoder(strings.NewReader(s)).Decode(&raw)` returns for the first value of `s`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeFirst {
    /// A whole value was read (anything after it is not looked at).
    Value,
    /// `io.EOF`: nothing but whitespace.
    Eof,
    /// `io.ErrUnexpectedEOF`: the input ends inside the value.
    UnexpectedEof,
    /// A `SyntaxError`.
    Syntax,
}

/// The first value of a stream, as Go's `json.Decoder.Decode` classifies it.
#[must_use]
pub fn decode_first(s: &str) -> DecodeFirst {
    let mut p = Parser {
        s: s.as_bytes(),
        i: 0,
        depth: 0,
        nodes: 0,
        max_nodes: MAX_JSON_NODES,
        ended: false,
    };
    p.space();
    if p.i >= p.s.len() {
        return DecodeFirst::Eof;
    }
    match p.value() {
        Ok(_) => DecodeFirst::Value,
        Err(_) if p.ended => DecodeFirst::UnexpectedEof,
        Err(_) => DecodeFirst::Syntax,
    }
}

/// Whether `text` is one valid JSON document (`json.Valid`).
#[must_use]
pub fn valid(text: &str) -> bool {
    parse(text).is_ok()
}

/// Go's `quoteChar` (scanner.go:600-612): `'` and `"` by hand, every other byte as
/// `strconv.Quote(string(c))` writes the scalar U+0000..U+00FF it converts to (quote.go:64-114,
/// `IsPrint` at quote.go:518-530): printable ones as themselves, a backslash doubled, the seven
/// C escapes, `\xNN` below a space and for DEL, `\u00NN` for U+0080..U+00A0 and U+00AD.
fn quote_char(b: u8) -> String {
    match b {
        b'\'' => "'\\''".to_owned(),
        b'"' => "'\"'".to_owned(),
        b'\\' => "'\\\\'".to_owned(),
        0x20..=0x7e | 0xa1..=0xac | 0xae..=0xff => format!("'{}'", char::from(b)),
        0x07 => "'\\a'".to_owned(),
        0x08 => "'\\b'".to_owned(),
        0x0c => "'\\f'".to_owned(),
        b'\n' => "'\\n'".to_owned(),
        b'\r' => "'\\r'".to_owned(),
        b'\t' => "'\\t'".to_owned(),
        0x0b => "'\\v'".to_owned(),
        0x00..=0x1f | 0x7f => format!("'\\x{b:02x}'"),
        _ => format!("'\\u{b:04x}'"),
    }
}

/// An array or object the decoder has opened and not yet closed (an object with the key of the
/// member whose value is being read).
enum Frame {
    Array(Vec<Json>),
    Object(Vec<(String, Json)>, String),
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
    nodes: usize,
    max_nodes: usize,
    /// Whether the error was the end of the input (see `eof`).
    ended: bool,
}

impl Parser<'_> {
    fn space(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    /// The end of the input inside a value. Go's `scanner.eof` (scanner.go:168-174) steps a
    /// space through the state it is in: where that state refuses a space (`context` names it,
    /// as the state's own `s.error` does), the error is "invalid character ' ' <context>";
    /// elsewhere "unexpected end of JSON input". Either way `json.Decoder` says
    /// `io.ErrUnexpectedEOF` (stream.go `readValue`), which [`decode_first`] reads from `ended`.
    fn eof<T>(&mut self, context: &str) -> Result<T, Error> {
        self.ended = true;
        if context.is_empty() {
            return err("unexpected end of JSON input");
        }
        err(format!("invalid character {} {context}", quote_char(b' ')))
    }

    /// One value, with an explicit stack of the arrays and objects still open (no recursion: the
    /// 10,000 levels Go allows fit any thread).
    #[allow(
        clippy::too_many_lines,
        reason = "one state machine: the opening and the closing halves read best side by side"
    )]
    fn value(&mut self) -> Result<Json, Error> {
        let mut stack: Vec<Frame> = Vec::new();
        'value: loop {
            let Some(&c) = self.s.get(self.i) else {
                return self.eof("");
            };
            self.nodes = self.nodes.saturating_add(1);
            if self.nodes > self.max_nodes {
                return err(format!("JSON document exceeds {} values", self.max_nodes));
            }
            let mut v = match c {
                b'{' => {
                    self.enter(c)?;
                    self.i += 1;
                    self.space();
                    if self.s.get(self.i) == Some(&b'}') {
                        self.i += 1;
                        self.depth -= 1;
                        Json::Object(Vec::new())
                    } else {
                        let key = self.object_key()?;
                        stack.push(Frame::Object(Vec::new(), key));
                        continue 'value;
                    }
                }
                b'[' => {
                    self.enter(c)?;
                    self.i += 1;
                    self.space();
                    if self.s.get(self.i) == Some(&b']') {
                        self.i += 1;
                        self.depth -= 1;
                        Json::Array(Vec::new())
                    } else {
                        self.space();
                        stack.push(Frame::Array(Vec::new()));
                        continue 'value;
                    }
                }
                b'"' => Json::String(self.string()?),
                b't' => self.literal("true", Json::Bool(true))?,
                b'f' => self.literal("false", Json::Bool(false))?,
                b'n' => self.literal("null", Json::Null)?,
                b'-' | b'0'..=b'9' => Json::Number(self.number()?),
                _ => {
                    return err(format!(
                        "invalid character {} looking for beginning of value",
                        quote_char(c)
                    ));
                }
            };
            // A whole value: it goes into the innermost open array or object, which may close.
            loop {
                match stack.last_mut() {
                    None => return Ok(v),
                    Some(Frame::Array(items)) => {
                        items.push(v);
                        self.space();
                        match self.s.get(self.i) {
                            None => return self.eof(""),
                            Some(b',') => {
                                self.i += 1;
                                self.space();
                                continue 'value;
                            }
                            Some(b']') => {
                                self.i += 1;
                                self.depth -= 1;
                                let Some(Frame::Array(items)) = stack.pop() else {
                                    return err("decoder stack out of step");
                                };
                                v = Json::Array(items);
                            }
                            Some(&c) => {
                                return err(format!(
                                    "invalid character {} after array element",
                                    quote_char(c)
                                ));
                            }
                        }
                    }
                    Some(Frame::Object(members, key)) => {
                        members.push((std::mem::take(key), v));
                        self.space();
                        match self.s.get(self.i) {
                            None => return self.eof(""),
                            Some(b',') => {
                                self.i += 1;
                                *key = self.object_key()?;
                                continue 'value;
                            }
                            Some(b'}') => {
                                self.i += 1;
                                self.depth -= 1;
                                let Some(Frame::Object(members, _)) = stack.pop() else {
                                    return err("decoder stack out of step");
                                };
                                v = Json::Object(members);
                            }
                            Some(&c) => {
                                return err(format!(
                                    "invalid character {} after object key:value pair",
                                    quote_char(c)
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    fn literal(&mut self, word: &str, v: Json) -> Result<Json, Error> {
        for &b in word.as_bytes() {
            match self.s.get(self.i) {
                None => {
                    return self.eof(&format!("in literal {word} (expecting '{}')", b as char));
                }
                Some(&c) if c == b => self.i += 1,
                Some(&c) => {
                    return err(format!(
                        "invalid character {} in literal {word} (expecting '{}')",
                        quote_char(c),
                        b as char
                    ));
                }
            }
        }
        Ok(v)
    }

    /// Go's `pushParseState` (scanner.go:180-186): more than `maxNestingDepth` (scanner.go:148)
    /// open arrays and objects is refused at the bracket that opens one too many.
    fn enter(&mut self, c: u8) -> Result<(), Error> {
        self.depth += 1;
        if self.depth > MAX_NESTING_DEPTH {
            return err(format!(
                "invalid character {} exceeded max depth",
                quote_char(c)
            ));
        }
        Ok(())
    }

    /// From before an object key to after its colon and the whitespace that follows.
    fn object_key(&mut self) -> Result<String, Error> {
        self.space();
        match self.s.get(self.i) {
            None => return self.eof(""),
            Some(b'"') => {}
            Some(&c) => {
                return err(format!(
                    "invalid character {} looking for beginning of object key string",
                    quote_char(c)
                ));
            }
        }
        let key = self.string()?;
        self.space();
        match self.s.get(self.i) {
            None => return self.eof(""),
            Some(b':') => self.i += 1,
            Some(&c) => {
                return err(format!(
                    "invalid character {} after object key",
                    quote_char(c)
                ));
            }
        }
        self.space();
        Ok(key)
    }

    fn number(&mut self) -> Result<String, Error> {
        let start = self.i;
        if self.s.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        match self.s.get(self.i) {
            None => return self.eof("in numeric literal"),
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.s.get(self.i), Some(b'0'..=b'9')) {
                    self.i += 1;
                }
            }
            Some(&c) => {
                return err(format!(
                    "invalid character {} in numeric literal",
                    quote_char(c)
                ));
            }
        }
        if self.s.get(self.i) == Some(&b'.') {
            self.i += 1;
            match self.s.get(self.i) {
                None => return self.eof("after decimal point in numeric literal"),
                Some(b'0'..=b'9') => {}
                Some(&c) => {
                    return err(format!(
                        "invalid character {} after decimal point in numeric literal",
                        quote_char(c)
                    ));
                }
            }
            while matches!(self.s.get(self.i), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        if matches!(self.s.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.s.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            match self.s.get(self.i) {
                None => return self.eof("in exponent of numeric literal"),
                Some(b'0'..=b'9') => {}
                Some(&c) => {
                    return err(format!(
                        "invalid character {} in exponent of numeric literal",
                        quote_char(c)
                    ));
                }
            }
            while matches!(self.s.get(self.i), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        // The input is a &str and the number is ASCII.
        Ok(String::from_utf8_lossy(&self.s[start..self.i]).into_owned())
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

    /// Go's `unquote`: a lone or broken surrogate escape becomes U+FFFD.
    fn string(&mut self) -> Result<String, Error> {
        self.i += 1;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(&c) = self.s.get(self.i) else {
                return self.eof("");
            };
            match c {
                b'"' => {
                    self.i += 1;
                    // Only whole scalars of a &str and encoded scalars were pushed.
                    return Ok(String::from_utf8_lossy(&out).into_owned());
                }
                b'\\' => {
                    let Some(&e) = self.s.get(self.i + 1) else {
                        return self.eof("in string escape code");
                    };
                    self.i += 2;
                    let simple = match e {
                        b'"' => Some(b'"'),
                        b'\\' => Some(b'\\'),
                        b'/' => Some(b'/'),
                        b'b' => Some(0x08),
                        b'f' => Some(0x0c),
                        b'n' => Some(b'\n'),
                        b'r' => Some(b'\r'),
                        b't' => Some(b'\t'),
                        b'u' => None,
                        _ => {
                            return err(format!(
                                "invalid character {} in string escape code",
                                quote_char(e)
                            ));
                        }
                    };
                    if let Some(b) = simple {
                        out.push(b);
                        continue;
                    }
                    // scanner.go:368-406 (stateInStringEscU and the three states after it): each
                    // of the four bytes must be a hex digit, and the first that is not is the
                    // error, before any end of input after it.
                    for k in 0..4 {
                        match self.s.get(self.i + k) {
                            None => return self.eof("in \\u hexadecimal character escape"),
                            Some(d) if d.is_ascii_hexdigit() => {}
                            Some(&d) => {
                                return err(format!(
                                    "invalid character {} in \\u hexadecimal character escape",
                                    quote_char(d)
                                ));
                            }
                        }
                    }
                    let Some(rr) = self.hex4(self.i) else {
                        return err("invalid character in \\u hexadecimal character escape");
                    };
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
                    let ch = char::from_u32(scalar).unwrap_or('\u{fffd}');
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                0x00..=0x1f => {
                    return err(format!(
                        "invalid character {} in string literal",
                        quote_char(c)
                    ));
                }
                _ => {
                    out.push(c);
                    self.i += 1;
                }
            }
        }
    }
}

/// Go's number grammar (`isValidNumber`).
#[must_use]
pub fn is_valid_number(s: &str) -> bool {
    let mut p = Parser {
        s: s.as_bytes(),
        i: 0,
        depth: 0,
        nodes: 0,
        max_nodes: MAX_JSON_NODES,
        ended: false,
    };
    if s.is_empty() || !matches!(s.as_bytes()[0], b'-' | b'0'..=b'9') {
        return false;
    }
    p.number().is_ok() && p.i == s.len()
}

/// Go's `encodeState.string`: `"`, `\`, `\b \f \n \r \t` by name, other controls as `\u00xx`,
/// U+2028 and U+2029 always escaped, and `< > &` escaped when `escape_html`.
#[must_use]
pub fn quote(s: &str, escape_html: bool) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '<' | '>' | '&' if escape_html => {
                let b = ch as u8;
                out.push_str("\\u00");
                out.push(HEX[usize::from(b >> 4)] as char);
                out.push(HEX[usize::from(b & 0xf)] as char);
            }
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => {
                let b = c as u8;
                out.push_str("\\u00");
                out.push(HEX[usize::from(b >> 4)] as char);
                out.push(HEX[usize::from(b & 0xf)] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// `strconv.FormatFloat(f, 'f', -1, 64)`: the shortest digits that read back, without exponent.
#[must_use]
pub fn format_float_f(f: f64) -> String {
    format!("{f}")
}

/// `strconv.FormatFloat(f, 'e', -1, 64)`: the shortest digits, `d.ddde±XX` with two exponent
/// digits at least.
#[must_use]
pub fn format_float_e(f: f64) -> String {
    let s = format!("{f:e}");
    let (mantissa, exp) = s.split_once('e').unwrap_or((s.as_str(), "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let sign = if exp < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exp.unsigned_abs())
}

/// `strconv.FormatFloat(f, 'g', -1, 64)` for the non-finite values Go's refusal names.
fn format_nonfinite(f: f64) -> String {
    if f.is_nan() {
        "NaN".to_owned()
    } else if f > 0.0 {
        "+Inf".to_owned()
    } else {
        "-Inf".to_owned()
    }
}

/// Go's `floatEncoder` for a float64: `'e'` below 1e-6 or from 1e21, `e-09` cleaned to `e-9`.
///
/// # Errors
/// NaN and the infinities, as Go's `UnsupportedValueError`.
pub fn marshal_float(f: f64) -> Result<String, Error> {
    if !f.is_finite() {
        return err(format!("json: unsupported value: {}", format_nonfinite(f)));
    }
    let abs = f.abs();
    if abs != 0.0 && (abs < 1e-6 || abs >= 1e21) {
        let mut b = format_float_e(f).into_bytes();
        let n = b.len();
        if n >= 4 && b[n - 4] == b'e' && b[n - 3] == b'-' && b[n - 2] == b'0' {
            b[n - 2] = b[n - 1];
            b.truncate(n - 1);
        }
        return Ok(String::from_utf8_lossy(&b).into_owned());
    }
    Ok(format_float_f(f))
}

/// Go's `appendCompact`: drops insignificant whitespace and keeps every other byte, escaping
/// `< > &` and U+2028/U+2029 inside strings when `escape_html`.
///
/// # Errors
/// Text that is not one valid JSON document.
pub fn compact(raw: &str, escape_html: bool) -> Result<String, Error> {
    parse(raw)?;
    let mut out = String::with_capacity(raw.len());
    let mut in_string = false;
    let mut escaped = false;
    for ch in raw.chars() {
        if in_string {
            if escaped {
                escaped = false;
                out.push(ch);
                continue;
            }
            match ch {
                '\\' => {
                    escaped = true;
                    out.push(ch);
                }
                '"' => {
                    in_string = false;
                    out.push(ch);
                }
                '<' if escape_html => out.push_str("\\u003c"),
                '>' if escape_html => out.push_str("\\u003e"),
                '&' if escape_html => out.push_str("\\u0026"),
                '\u{2028}' if escape_html => out.push_str("\\u2028"),
                '\u{2029}' if escape_html => out.push_str("\\u2029"),
                _ => out.push(ch),
            }
            continue;
        }
        match ch {
            ' ' | '\t' | '\n' | '\r' => {}
            '"' => {
                in_string = true;
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    Ok(out)
}

/// `json.Marshal(v)` (`escape_html` true) or an encoder with `SetEscapeHTML(false)`.
///
/// # Errors
/// A non-finite float, an invalid `json.Number` or an invalid raw message, as Go refuses them.
pub fn marshal(v: &Any, escape_html: bool) -> Result<String, Error> {
    let mut out = String::new();
    marshal_into(&mut out, v, escape_html)?;
    Ok(out)
}

/// One open container while [`marshal_into`] or [`write_json_into`] writes: its members still to
/// write (with their keys for an object), its closing byte and whether one was written yet.
struct OpenContainer<'a, T> {
    members: Box<dyn Iterator<Item = (Option<&'a str>, &'a T)> + 'a>,
    close: char,
    first: bool,
}

impl<'a, T> OpenContainer<'a, T> {
    fn new(members: impl Iterator<Item = (Option<&'a str>, &'a T)> + 'a, close: char) -> Self {
        Self {
            members: Box::new(members),
            close,
            first: true,
        }
    }

    /// The next member to write after its comma and key, or `None` after the closing byte.
    fn next_member(&mut self, out: &mut String, escape_html: bool) -> Option<&'a T> {
        let Some((key, v)) = self.members.next() else {
            out.push(self.close);
            return None;
        };
        if !self.first {
            out.push(',');
        }
        self.first = false;
        if let Some(k) = key {
            out.push_str(&quote(k, escape_html));
            out.push(':');
        }
        Some(v)
    }
}

/// Written with a heap stack of open containers, not recursion, so that a value nested 10,000
/// deep does not run a small thread out of stack.
fn marshal_into(out: &mut String, v: &Any, escape_html: bool) -> Result<(), Error> {
    let mut open: Vec<OpenContainer<'_, Any>> = Vec::new();
    let mut next = Some(v);
    loop {
        if let Some(v) = next.take() {
            match v {
                Any::Null => out.push_str("null"),
                Any::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
                Any::Float(f) => out.push_str(&marshal_float(*f)?),
                Any::Number(n) => {
                    let n = if n.is_empty() { "0" } else { n.as_str() };
                    if !is_valid_number(n) {
                        return err(format!("json: invalid number literal {}", quote(n, false)));
                    }
                    out.push_str(n);
                }
                Any::String(s) => out.push_str(&quote(s, escape_html)),
                Any::Array(items) => {
                    out.push('[');
                    open.push(OpenContainer::new(items.iter().map(|i| (None, i)), ']'));
                }
                Any::Map(members) => {
                    out.push('{');
                    let members = members.iter().map(|(k, i)| (Some(k.as_str()), i));
                    open.push(OpenContainer::new(members, '}'));
                }
                Any::Ordered(members) => {
                    out.push('{');
                    let members = members.iter().map(|(k, i)| (Some(k.as_str()), i));
                    open.push(OpenContainer::new(members, '}'));
                }
                Any::Raw(raw) => match compact(raw, escape_html) {
                    Ok(c) => out.push_str(&c),
                    Err(e) => {
                        return err(format!(
                            "json: error calling MarshalJSON for type json.RawMessage: {e}"
                        ));
                    }
                },
            }
        }
        let Some(top) = open.last_mut() else {
            return Ok(());
        };
        next = top.next_member(out, escape_html);
        if next.is_none() {
            open.pop();
        }
    }
}

/// `json.Unmarshal` into an `any`: numbers become float64 (or stay `json.Number` when
/// `use_number`), objects become `map[string]any`, a repeated key keeping its last value.
///
/// # Errors
/// A number past the finite float64 range, as Go's `UnmarshalTypeError`.
pub fn to_any(v: &Json, use_number: bool) -> Result<Any, Error> {
    /// A container being built: the members still to read, and what is built so far.
    enum Building<'a> {
        Array(std::slice::Iter<'a, Json>, Vec<Any>),
        Map(
            std::slice::Iter<'a, (String, Json)>,
            BTreeMap<String, Any>,
            &'a str,
        ),
    }
    // Built with a heap stack, not recursion, members in document order (so the first error is
    // the one the recursive walk met first).
    let mut open: Vec<Building<'_>> = Vec::new();
    let mut next = Some(v);
    loop {
        let mut done = match next.take() {
            None => None,
            Some(Json::Null) => Some(Any::Null),
            Some(Json::Bool(b)) => Some(Any::Bool(*b)),
            Some(Json::Number(n)) => Some(if use_number {
                Any::Number(n.clone())
            } else {
                Any::Float(parse_float64(n)?)
            }),
            Some(Json::String(s)) => Some(Any::String(s.clone())),
            Some(Json::Array(items)) => {
                open.push(Building::Array(
                    items.iter(),
                    Vec::with_capacity(items.len()),
                ));
                None
            }
            Some(Json::Object(members)) => {
                open.push(Building::Map(members.iter(), BTreeMap::new(), ""));
                None
            }
        };
        // Hand each finished value to its container, and finish every container that is full.
        loop {
            let Some(top) = open.last_mut() else {
                return Ok(done.unwrap_or_default());
            };
            match top {
                Building::Array(items, built) => {
                    if let Some(value) = done.take() {
                        built.push(value);
                    }
                    if let Some(item) = items.next() {
                        next = Some(item);
                        break;
                    }
                    done = Some(Any::Array(std::mem::take(built)));
                }
                Building::Map(members, built, key) => {
                    if let Some(value) = done.take() {
                        built.insert((*key).to_owned(), value);
                    }
                    if let Some((k, item)) = members.next() {
                        *key = k.as_str();
                        next = Some(item);
                        break;
                    }
                    done = Some(Any::Map(std::mem::take(built)));
                }
            }
            open.pop();
        }
    }
}

/// `json.Unmarshal` of `text` into an `any`.
///
/// # Errors
/// Invalid JSON, or a number past the float64 range.
pub fn unmarshal_any(text: &str, use_number: bool) -> Result<Any, Error> {
    to_any(&parse(text)?, use_number)
}

/// A JSON number's text as Go's decoder stores it in a float64 (`strconv.ParseFloat`, correctly
/// rounded, like Rust's).
///
/// # Errors
/// A value past the finite range.
pub fn parse_float64(n: &str) -> Result<f64, Error> {
    match n.parse::<f64>() {
        Ok(f) if f.is_finite() => Ok(f),
        _ => err(format!(
            "json: cannot unmarshal number {n} into Go value of type float64"
        )),
    }
}

/// `f, _ := v.Float64()` on a `json.Number` (encoding/json/decode.go:197-198): the value Go's
/// `strconv.ParseFloat(s, 64)` returns, with its error dropped, for every spelling it takes, not
/// only for a JSON number. Ported from Go 1.26.10 internal/strconv: `special` atof.go:37-67,
/// `readFloat` :171-306, `atofHex` :496-559, `atof64` :614-663, `ParseFloat` :692-698 and
/// `underscoreOK` atoi.go:251-296.
/// - Text that does not parse whole gives 0 (:620-621, :694-695). So "-NaN" and "+nan" give 0,
///   because `special` lets a sign fall through to the inf arm only (:44-60).
/// - An overflow keeps its ±Inf (:684-686, :544-548, :657-660).
/// - Hexadecimal is rounded by `atofHex`, ported line for line.
/// - A decimal is rounded by Rust's parser from the digits and decimal point that `readFloat`
///   records, its exponent cap included (:286-288). Both round to nearest, ties to even.
#[must_use]
pub fn number_float64_lossy(s: &str) -> f64 {
    let b = s.as_bytes();
    if let Some((f, n)) = go_special(b) {
        return if n == b.len() { f } else { 0.0 };
    }
    let Some(r) = go_read_float(b) else {
        return 0.0;
    };
    if r.consumed != b.len() {
        return 0.0;
    }
    if r.hex {
        return go_atof_hex(r.mantissa, r.exp, r.neg, r.trunc);
    }
    if r.digits.is_empty() {
        return if r.neg { -0.0 } else { 0.0 };
    }
    // 0.<digits> x 10^dp: the value readFloat read, in a form Rust's parser takes whole.
    let sign = if r.neg { "-" } else { "" };
    format!("{sign}0.{}e{}", r.digits, r.dp)
        .parse::<f64>()
        .unwrap_or(0.0)
}

/// `lower`: ASCII letters to lower case, Go's `c | ('x' - 'X')`.
fn go_lower(c: u8) -> u8 {
    c | (b'x' - b'X')
}

/// `commonPrefixLenIgnoreCase` (atof.go:18-30); `prefix` is lower case.
fn go_common_prefix_len_ignore_case(s: &[u8], prefix: &[u8]) -> usize {
    s.iter()
        .zip(prefix)
        .take_while(|(c, p)| c.to_ascii_lowercase() == **p)
        .count()
}

/// `special` (atof.go:37-67): the value and the bytes it took, for a prefix of `s` that is
/// "inf" or "infinity" (signed or not) or an unsigned "nan", case ignored.
fn go_special(s: &[u8]) -> Option<(f64, usize)> {
    let (neg, nsign) = match *s.first()? {
        b'+' => (false, 1),
        b'-' => (true, 1),
        b'i' | b'I' => (false, 0),
        b'n' | b'N' => {
            return (go_common_prefix_len_ignore_case(s, b"nan") == 3).then_some((f64::NAN, 3));
        }
        _ => return None,
    };
    let mut n = go_common_prefix_len_ignore_case(&s[nsign..], b"infinity");
    if 3 < n && n < 8 {
        n = 3;
    }
    if n == 3 || n == 8 {
        let inf = if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        return Some((inf, nsign + n));
    }
    None
}

/// What `readFloat` read: the bytes it took, the sign, and for hexadecimal the mantissa and
/// binary exponent, or for a decimal its significant digits and decimal point.
struct GoFloatText {
    consumed: usize,
    neg: bool,
    hex: bool,
    mantissa: u64,
    exp: i64,
    trunc: bool,
    /// The decimal's digits after its leading zeros: the value is 0.<digits> x 10^dp.
    digits: String,
    dp: i64,
}

/// `readFloat` (atof.go:171-306), line for line; `None` where Go's `ok` is false.
#[allow(
    clippy::too_many_lines,
    reason = "readFloat line for line, in Go's order, so that the two read side by side"
)]
fn go_read_float(s: &[u8]) -> Option<GoFloatText> {
    let mut i = 0;
    let mut underscores = false;
    let mut neg = false;
    // optional sign
    match *s.first()? {
        b'+' => i += 1,
        b'-' => {
            i += 1;
            neg = true;
        }
        _ => {}
    }
    // digits
    let mut base = 10u64;
    let mut max_mant_digits = 19;
    let mut exp_char = b'e';
    let mut hex = false;
    if i + 2 < s.len() && s[i] == b'0' && go_lower(s[i + 1]) == b'x' {
        base = 16;
        max_mant_digits = 16;
        i += 2;
        exp_char = b'p';
        hex = true;
    }
    let (mut sawdot, mut sawdigits) = (false, false);
    let (mut nd, mut nd_mant, mut dp) = (0i64, 0i64, 0i64);
    let (mut mantissa, mut trunc) = (0u64, false);
    let mut digits = String::new();
    while i < s.len() {
        let c = s[i];
        if c == b'_' {
            underscores = true;
        } else if c == b'.' {
            if sawdot {
                break;
            }
            sawdot = true;
            dp = nd;
        } else if c.is_ascii_digit() {
            sawdigits = true;
            if c == b'0' && nd == 0 {
                // ignore leading zeros
                dp -= 1;
            } else {
                nd += 1;
                if !hex {
                    digits.push(char::from(c));
                }
                if nd_mant < max_mant_digits {
                    mantissa = mantissa * base + u64::from(c - b'0');
                    nd_mant += 1;
                } else if c != b'0' {
                    trunc = true;
                }
            }
        } else if hex && (b'a'..=b'f').contains(&go_lower(c)) {
            sawdigits = true;
            nd += 1;
            if nd_mant < max_mant_digits {
                mantissa = mantissa * 16 + u64::from(go_lower(c) - b'a' + 10);
                nd_mant += 1;
            } else {
                trunc = true;
            }
        } else {
            break;
        }
        i += 1;
    }
    if !sawdigits {
        return None;
    }
    if !sawdot {
        dp = nd;
    }
    if hex {
        dp *= 4;
        nd_mant *= 4;
    }
    // optional exponent moves decimal point
    if i < s.len() && go_lower(s[i]) == exp_char {
        i += 1;
        let mut esign = 1i64;
        match *s.get(i)? {
            b'+' => i += 1,
            b'-' => {
                i += 1;
                esign = -1;
            }
            _ => {}
        }
        if !s.get(i)?.is_ascii_digit() {
            return None;
        }
        let mut e = 0i64;
        while i < s.len() && (s[i].is_ascii_digit() || s[i] == b'_') {
            if s[i] == b'_' {
                underscores = true;
            } else if e < 10_000 {
                e = e * 10 + i64::from(s[i] - b'0');
            }
            i += 1;
        }
        dp += e * esign;
    } else if hex {
        // Must have exponent.
        return None;
    }
    let exp = if mantissa == 0 { 0 } else { dp - nd_mant };
    if underscores && !go_underscore_ok(&s[..i]) {
        return None;
    }
    Some(GoFloatText {
        consumed: i,
        neg,
        hex,
        mantissa,
        exp,
        trunc,
        digits,
        dp,
    })
}

/// `underscoreOK` (atoi.go:251-296): an underscore only between digits, or between a base
/// prefix and a digit.
fn go_underscore_ok(s: &[u8]) -> bool {
    // saw: b'^' the start, b'0' a digit or base prefix, b'_' an underscore, b'!' anything else
    let mut saw = b'^';
    let mut i = 0;
    let s = match s.first() {
        Some(b'-' | b'+') => &s[1..],
        _ => s,
    };
    let mut hex = false;
    if s.len() >= 2 && s[0] == b'0' && matches!(go_lower(s[1]), b'b' | b'o' | b'x') {
        i = 2;
        saw = b'0';
        hex = go_lower(s[1]) == b'x';
    }
    while i < s.len() {
        let c = s[i];
        if c.is_ascii_digit() || hex && (b'a'..=b'f').contains(&go_lower(c)) {
            saw = b'0';
        } else if c == b'_' {
            if saw != b'0' {
                return false;
            }
            saw = b'_';
        } else {
            if saw == b'_' {
                return false;
            }
            saw = b'!';
        }
        i += 1;
    }
    saw != b'_'
}

/// `atofHex` for float64 (atof.go:496-559): `mantissa` x 2^`exp`, rounded to nearest, ties to
/// even; `trunc` says nonzero bits were dropped from the mantissa. An overflow gives ±Inf.
fn go_atof_hex(mut mantissa: u64, mut exp: i64, neg: bool, trunc: bool) -> f64 {
    const MANTBITS: u32 = 52;
    const EXPBITS: u32 = 11;
    const BIAS: i64 = -1023;
    let max_exp = (1i64 << EXPBITS) + BIAS - 2;
    let min_exp = BIAS + 1;
    exp += i64::from(MANTBITS); // mantissa now implicitly divided by 2^mantbits.

    // Shift mantissa and exponent to bring representation into float range: a leading 1-bit,
    // then mantbits other bits, then two rounding bits, the bottom one sticky.
    while mantissa != 0 && mantissa >> (MANTBITS + 2) == 0 {
        mantissa <<= 1;
        exp -= 1;
    }
    if trunc {
        mantissa |= 1;
    }
    while mantissa >> (1 + MANTBITS + 2) != 0 {
        mantissa = (mantissa >> 1) | (mantissa & 1);
        exp += 1;
    }
    // If exponent is too negative, denormalize in hopes of making it representable.
    while mantissa > 1 && exp < min_exp - 2 {
        mantissa = (mantissa >> 1) | (mantissa & 1);
        exp += 1;
    }
    // Round using two bottom bits.
    let mut round = mantissa & 3;
    mantissa >>= 2;
    round |= mantissa & 1; // round to even (round up if mantissa is odd)
    exp += 2;
    if round == 3 {
        mantissa += 1;
        if mantissa == 1 << (1 + MANTBITS) {
            mantissa >>= 1;
            exp += 1;
        }
    }
    if mantissa >> MANTBITS == 0 {
        // Denormal or zero.
        exp = BIAS;
    }
    if exp > max_exp {
        // infinity (Go's range error)
        mantissa = 1 << MANTBITS;
        exp = max_exp + 1;
    }
    let mut bits = mantissa & ((1 << MANTBITS) - 1);
    // The mask leaves 0..=2047, so the conversion cannot fail.
    bits |= u64::try_from((exp - BIAS) & ((1 << EXPBITS) - 1)).unwrap_or(0) << MANTBITS;
    if neg {
        bits |= 1 << MANTBITS << EXPBITS;
    }
    f64::from_bits(bits)
}

/// Writes `v` back as its own JSON text (`json.RawMessage` of a parsed value).
#[must_use]
pub fn write_json(v: &Json) -> String {
    let mut out = String::new();
    write_json_into(&mut out, v);
    out
}

/// Written with a heap stack of open containers, not recursion, as [`marshal_into`] is.
fn write_json_into(out: &mut String, v: &Json) {
    let mut open: Vec<OpenContainer<'_, Json>> = Vec::new();
    let mut next = Some(v);
    loop {
        match next.take() {
            None => {}
            Some(Json::Null) => out.push_str("null"),
            Some(Json::Bool(b)) => out.push_str(if *b { "true" } else { "false" }),
            Some(Json::Number(n)) => out.push_str(n),
            Some(Json::String(s)) => out.push_str(&quote(s, false)),
            Some(Json::Array(items)) => {
                out.push('[');
                open.push(OpenContainer::new(items.iter().map(|i| (None, i)), ']'));
            }
            Some(Json::Object(members)) => {
                out.push('{');
                let members = members.iter().map(|(k, i)| (Some(k.as_str()), i));
                open.push(OpenContainer::new(members, '}'));
            }
        }
        let Some(top) = open.last_mut() else {
            return;
        };
        next = top.next_member(out, false);
        if next.is_none() {
            open.pop();
        }
    }
}

// ---- model/renderers/json.go ----

const MAX_PYTHON_JSON_DEPTH: usize = 64;

/// `PythonJSON`: Python's `json.dumps(v, ensure_ascii=False)`, indented by `indent` spaces when
/// `indent > 0`.
///
/// # Errors
/// As [`marshal`], or nesting past 64 levels.
pub fn python_json(v: &Any, indent: usize) -> Result<String, Error> {
    let sep = if indent > 0 { "," } else { ", " };
    python_json_with(v, indent, sep, ": ")
}

/// `PythonJSONCompact`: `json.dumps(v, ensure_ascii=False, separators=(",", ":"))`.
///
/// # Errors
/// As [`marshal`], or nesting past 64 levels.
pub fn python_json_compact(v: &Any) -> Result<String, Error> {
    python_json_with(v, 0, ",", ":")
}

fn python_json_with(v: &Any, indent: usize, sep: &str, colon: &str) -> Result<String, Error> {
    let b = marshal(v, true)?;
    // The decoder reads back what Marshal wrote, token by token, with UseNumber.
    let doc = parse(&b)?;
    python_render(&doc, 0, indent, sep, colon)
}

fn python_render(
    v: &Json,
    depth: usize,
    indent: usize,
    sep: &str,
    colon: &str,
) -> Result<String, Error> {
    if depth > MAX_PYTHON_JSON_DEPTH {
        return err(format!(
            "JSON nesting exceeds {MAX_PYTHON_JSON_DEPTH} levels"
        ));
    }
    let (open, close, parts) = match v {
        Json::Array(items) => {
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                let mut part = String::new();
                if indent > 0 {
                    part.push('\n');
                    part.push_str(&" ".repeat(indent * (depth + 1)));
                }
                part.push_str(&python_render(item, depth + 1, indent, sep, colon)?);
                parts.push(part);
            }
            ('[', ']', parts)
        }
        Json::Object(members) => {
            let mut parts = Vec::with_capacity(members.len());
            for (k, item) in members {
                let mut part = String::new();
                if indent > 0 {
                    part.push('\n');
                    part.push_str(&" ".repeat(indent * (depth + 1)));
                }
                part.push_str(&python_string(k));
                part.push_str(colon);
                part.push_str(&python_render(item, depth + 1, indent, sep, colon)?);
                parts.push(part);
            }
            ('{', '}', parts)
        }
        Json::Null => return Ok("null".to_owned()),
        Json::Bool(b) => return Ok(if *b { "true" } else { "false" }.to_owned()),
        Json::String(s) => return Ok(python_string(s)),
        Json::Number(n) => return python_number(n),
    };
    let mut closing = close.to_string();
    if indent > 0 && !parts.is_empty() {
        closing = format!("\n{}{close}", " ".repeat(indent * depth));
    }
    Ok(format!("{open}{}{closing}", parts.join(sep)))
}

/// `pythonScalar` for a string token: Python's `json.dumps` with `ensure_ascii=False`.
#[must_use]
pub fn python_string(v: &str) -> String {
    let mut b = String::with_capacity(v.len() + 2);
    b.push('"');
    for r in v.chars() {
        match r {
            '"' | '\\' => {
                b.push('\\');
                b.push(r);
            }
            '\u{8}' => b.push_str("\\b"),
            '\u{c}' => b.push_str("\\f"),
            '\n' => b.push_str("\\n"),
            '\r' => b.push_str("\\r"),
            '\t' => b.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(b, "\\u{:04x}", c as u32);
            }
            c => b.push(c),
        }
    }
    b.push('"');
    b
}

/// `pythonScalar` for a `json.Number` token.
///
/// # Errors
/// Never for the text of a valid JSON number; kept for Go's `Float64` error path.
pub fn python_number(v: &str) -> Result<String, Error> {
    if !v.contains(['.', 'e', 'E']) {
        if v == "-0" {
            return Ok("0".to_owned());
        }
        return Ok(v.to_owned());
    }
    let n = v.parse::<f64>().map_err(|e| {
        Error(format!(
            "strconv.ParseFloat: parsing {}: {e}",
            quote(v, false)
        ))
    })?;
    if n.is_infinite() {
        if n < 0.0 {
            return Ok("-Infinity".to_owned());
        }
        return Ok("Infinity".to_owned());
    }
    let a = n.abs();
    if a >= 1e16 || (a != 0.0 && a < 1e-4) {
        return Ok(format_float_e(n));
    }
    let mut s = format_float_f(n);
    if !s.contains('.') {
        s.push_str(".0");
    }
    Ok(s)
}

#[cfg(test)]
mod tests;
