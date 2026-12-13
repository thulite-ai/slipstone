// Ported from Ollama's model/parsers/inkling2.go (MIT licence), see LICENSE-ollama, with our
// fixes in that file as built (the single tool call framing, `ToolOutputFrames`).
//
// Go's `Add` takes any bytes; this one takes `&str`, so a caller hands it whole UTF-8 scalars
// (every marker is ASCII, so no split the parser makes falls inside one).
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "a one-to-one port of Go's slicing: every index comes from a search over the same buffer and lands on an ASCII marker's edge, as in the Go code"
)]

use std::collections::BTreeMap;
use std::collections::HashSet;
use std::fmt::Write as _;

use crate::api::{
    StructuredOutputFrames, StructuredOutputToolCall, ThinkBudgetFrame, ThinkSetting, ThinkValue,
    Tool, ToolCall, ToolCallFunction, ToolCallFunctionArguments,
};
use crate::go_json::{self, Any, DecodeFirst, Error, Json};
use crate::parsers::{find_json_end, overlap};

/// `<|message_model|>`.
pub const INKLING_MODEL: &str = "<|message_model|>";
/// `<|content_text|>`.
pub const INKLING_TEXT: &str = "<|content_text|>";
/// `<|content_thinking|>`.
pub const INKLING_THOUGHT: &str = "<|content_thinking|>";
/// `<|content_invoke_tool_json|>`.
pub const INKLING_TOOL: &str = "<|content_invoke_tool_json|>";
/// `<|content_invoke_tool_text|>`.
pub const INKLING_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
/// `<|content_tool_error|>`.
pub const INKLING_TOOL_ERROR: &str = "<|content_tool_error|>";
/// `<|end_message|>`.
pub const INKLING_END: &str = "<|end_message|>";
/// `<|content_model_end_sampling|>`.
pub const INKLING_END_SAMPLE: &str = "<|content_model_end_sampling|>";
/// The mode after text outside any frame.
pub const INKLING_UNFRAMED: &str = "unframed";

/// `inkling2ToolArguments.UnmarshalJSON`: the arguments as the native decoder reads them, then
/// each value read again with `UseNumber` so that an integer from 2^53 up keeps its exact text.
///
/// # Errors
/// As `ToolCallFunctionArguments.UnmarshalJSON`.
pub fn inkling2_tool_arguments(doc: &Json) -> Result<ToolCallFunctionArguments, Error> {
    let mut a = ToolCallFunctionArguments::from_parsed(doc)?;
    // The native argument decoder stores numbers as float64. Keep exact IDs
    // in generated tool calls, including IDs in nested objects and arrays.
    let fields: BTreeMap<String, Any> = match &mut go_json::to_any(doc, true)? {
        Any::Map(m) => std::mem::take(m),
        _ => BTreeMap::new(),
    };
    let keys: Vec<String> = a.all().map(|(k, _)| k.clone()).collect();
    for key in keys {
        let value = fields.get(&key).cloned().unwrap_or(Any::Null);
        a.set(&key, inkling2_tool_value(value));
    }
    Ok(a)
}

/// `inkling2ToolValue`.
#[must_use]
pub fn inkling2_tool_value(mut value: Any) -> Any {
    // Rewritten in place with a heap stack, not recursion, so that a value nested 10,000 deep
    // does not run a small thread out of stack.
    {
        let mut stack: Vec<&mut Any> = vec![&mut value];
        while let Some(v) = stack.pop() {
            match v {
                Any::Number(n) => {
                    // `f, _ := v.Float64()`: ParseFloat's value, its error dropped, for every
                    // spelling ("-NaN" gives 0, an unsigned "NaN" a NaN).
                    let f = go_json::number_float64_lossy(n);
                    // Go's own test, kept whole (inkling2.go:47-51): a NaN is no "keep the text"
                    // case, so it becomes a float as Go's does.
                    let keep_text =
                        f.abs() >= 9_007_199_254_740_992.0 && !n.contains(['.', 'e', 'E']);
                    if !keep_text {
                        *v = Any::Float(f);
                    }
                }
                Any::Array(items) => stack.extend(items.iter_mut()),
                Any::Map(members) => stack.extend(members.values_mut()),
                _ => {}
            }
        }
    }
    value
}

/// `inkling2Parser`.
#[derive(Clone, Default)]
pub struct Inkling2Parser {
    buffer: String,
    mode: &'static str,
    name: String,
    call_index: i64,
    tools: Vec<Tool>,
    suppress_thinking: bool,
    structured: bool,
}

impl std::fmt::Debug for Inkling2Parser {
    /// Kinds and counts only: the buffer holds the model's text and `tools` the request's.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Inkling2Parser")
            .field("buffer", &go_json::ByteCount(self.buffer.len()))
            .field("mode", &self.mode)
            .field("name", &go_json::ByteCount(self.name.len()))
            .field("call_index", &self.call_index)
            .field("tools", &self.tools.len())
            .field("suppress_thinking", &self.suppress_thinking)
            .field("structured", &self.structured)
            .finish()
    }
}

/// Go's `%q` for the parser's error texts: Go-syntax quoting of ASCII controls, quotes and
/// backslashes (other scalars as they are).
fn go_quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{7}' => out.push_str("\\a"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{b}' => out.push_str("\\v"),
            c if (c as u32) < 0x20 || c == '\u{7f}' => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// What `Add` returns: the visible content, the thinking and the tool calls of this chunk.
pub type AddResult = (String, String, Vec<ToolCall>);

impl Inkling2Parser {
    /// `Init`: a fresh parser for `tools` and the thinking setting; returns the tools unchanged.
    pub fn init(&mut self, tools: &[Tool], think: Option<&ThinkValue>) -> Vec<Tool> {
        *self = Self::default();
        self.tools = tools.to_vec();
        self.suppress_thinking = think.is_some_and(|t| match &t.value {
            Some(ThinkSetting::Bool(false)) => true,
            Some(ThinkSetting::String(s)) => s == "none",
            _ => false,
        });
        tools.to_vec()
    }

    /// `HasToolSupport`.
    #[must_use]
    pub fn has_tool_support(&self) -> bool {
        true
    }

    /// `HasThinkingSupport`.
    #[must_use]
    pub fn has_thinking_support(&self) -> bool {
        true
    }

    /// `ThinkingClose`.
    #[must_use]
    pub fn thinking_close(&self) -> Vec<String> {
        if self.mode == INKLING_TEXT || (self.suppress_thinking && self.mode != INKLING_THOUGHT) {
            return Vec::new();
        }
        // A thought frame ends before the model opens the visible text frame.
        // Structured output starts inside that text frame.
        vec![format!("{INKLING_MODEL}{INKLING_TEXT}")]
    }

    /// `StructuredOutputFrames`: aligns the stream parser and the grammar with the last frame in
    /// the rendered prompt. A custom template can open either frame.
    pub fn structured_output_frames(&mut self, prompt: &str) -> Option<StructuredOutputFrames> {
        self.structured = true;
        self.output_frames(prompt, true)
    }

    /// `ToolOutputFrames`: single-tool-call framing without entering structured text mode, so
    /// plain text answers remain marker-delimited and the thinking-cap close keeps its
    /// three-token form.
    pub fn tool_output_frames(&mut self, prompt: &str) -> Option<StructuredOutputFrames> {
        if self.tools.is_empty() {
            return None;
        }
        let mut frames = self.output_frames(prompt, false)?;
        INKLING_END.clone_into(&mut frames.content_close);
        frames.content_excludes = self.preserved_tokens();
        frames.single_tool_call = true;
        Some(frames)
    }

    fn output_frames(&mut self, prompt: &str, structured: bool) -> Option<StructuredOutputFrames> {
        let answer = format!("{INKLING_MODEL}{INKLING_TEXT}");
        let thought = format!("{INKLING_MODEL}{INKLING_THOUGHT}");
        let prompt = prompt.trim_end_matches([' ', '\t', '\r', '\n']);
        let mut frames = StructuredOutputFrames {
            content_open: answer.clone(),
            tool_calls: self.structured_tool_calls(),
            ..StructuredOutputFrames::default()
        };
        if prompt.ends_with(&answer) {
            if structured {
                self.mode = INKLING_TEXT;
            }
            return None;
        } else if prompt.ends_with(&thought) {
            self.mode = INKLING_THOUGHT;
        } else if prompt.ends_with(INKLING_END) || prompt.ends_with(INKLING_END_SAMPLE) {
            // The publisher template ends at a message boundary.
            if self.suppress_thinking {
                return Some(frames);
            }
            frames.thinking_open = thought;
        } else {
            // An unframed custom prompt uses the ordinary format grammar.
            if structured && self.suppress_thinking {
                self.mode = INKLING_TEXT;
            }
            return None;
        }
        INKLING_END.clone_into(&mut frames.thinking_close);
        frames.thinking_excludes = self.preserved_tokens();
        Some(frames)
    }

    fn structured_tool_calls(&self) -> Vec<StructuredOutputToolCall> {
        if self.tools.is_empty() {
            return Vec::new();
        }
        let mut seen: HashSet<&str> = HashSet::with_capacity(self.tools.len());
        let mut calls = Vec::with_capacity(self.tools.len());
        for tool in &self.tools {
            let name = tool.function.name.as_str();
            if !seen.insert(name) {
                continue;
            }
            let quoted_name = go_json::quote(name, false);
            // Match Inkling 2's native key order ("name" before "args") and keep
            // "args" open as any JSON object so non-strict tool parameter schemas
            // (e.g. strict:false) and large tool catalogs stay fast to compile.
            let schema = format!(
                "{{\"type\":\"object\",\"properties\":{{\"name\":{{\"type\":\"string\",\"enum\":[{quoted_name}]}},\"args\":{{\"type\":\"object\"}}}},\"required\":[\"name\",\"args\"],\"additionalProperties\":false}}"
            );
            calls.push(StructuredOutputToolCall {
                open: format!("{INKLING_MODEL}{name}{INKLING_TOOL}"),
                schema,
                close: INKLING_END.to_owned(),
            });
        }
        calls
    }

    /// `PreservedTokens`.
    #[must_use]
    pub fn preserved_tokens(&self) -> Vec<String> {
        [
            INKLING_MODEL,
            INKLING_TEXT,
            INKLING_THOUGHT,
            INKLING_TOOL,
            INKLING_TOOL_TEXT,
            INKLING_TOOL_ERROR,
            INKLING_END,
            INKLING_END_SAMPLE,
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
    }

    /// Token-ID-aware frame parser: recognizes Inkling 2 control markers ONLY when `is_special` is
    /// `true`, preventing ordinary text tokens whose spelling happens to match a control marker
    /// from forging tool calls or breaking out of a content/thinking frame.
    ///
    /// # Errors
    /// Same as [`Self::add`] when closing a malformed tool-call frame.
    pub fn add_token(
        &mut self,
        piece: &str,
        is_special: bool,
        done: bool,
    ) -> Result<AddResult, (AddResult, Error)> {
        const MARKERS: [&str; 8] = [
            INKLING_MODEL,
            INKLING_TEXT,
            INKLING_THOUGHT,
            INKLING_TOOL,
            INKLING_TOOL_TEXT,
            INKLING_TOOL_ERROR,
            INKLING_END,
            INKLING_END_SAMPLE,
        ];
        let mut content = String::new();
        let mut thinking = String::new();
        let mut calls: Vec<ToolCall> = Vec::new();
        let at_boundary =
            self.mode.is_empty() || self.mode == INKLING_END || self.mode == INKLING_END_SAMPLE;

        let special_marker = if is_special {
            MARKERS.into_iter().find(|&m| m == piece).filter(|&token| {
                if self.structured && self.mode == INKLING_TEXT {
                    return false;
                }
                if self.mode == INKLING_TOOL {
                    // Match `add()`: allow literal control tokens inside JSON
                    // string values even when emitted as their special IDs, and
                    // terminate only once the JSON object has closed.
                    return (token == INKLING_END || token == INKLING_END_SAMPLE)
                        && find_json_end(&self.buffer).is_some();
                }
                if (token == INKLING_TOOL_TEXT || token == INKLING_TOOL_ERROR)
                    && self.mode != INKLING_MODEL
                    && !at_boundary
                {
                    return false;
                }
                true
            })
        } else {
            None
        };

        if let Some(marker) = special_marker {
            let body = std::mem::take(&mut self.buffer);
            match self.mode {
                INKLING_MODEL => self.name = body,
                INKLING_THOUGHT => {
                    if !self.suppress_thinking {
                        thinking.push_str(&body);
                    }
                }
                INKLING_TOOL_ERROR => {}
                INKLING_TOOL => match self.invocation(&body) {
                    Ok(call) => {
                        calls.push(call);
                        self.call_index += 1;
                    }
                    Err(e) => return Err(((content, thinking, calls), e)),
                },
                _ => content.push_str(&body),
            }
            if marker != INKLING_TOOL {
                self.name.clear();
            }
            self.mode = marker;
            return Ok((content, thinking, calls));
        }

        if !piece.is_empty() {
            match self.mode {
                INKLING_MODEL | INKLING_TOOL => self.buffer.push_str(piece),
                INKLING_THOUGHT => {
                    if !self.suppress_thinking {
                        thinking.push_str(piece);
                    }
                }
                INKLING_TOOL_ERROR => {}
                _ => {
                    if at_boundary {
                        self.mode = INKLING_UNFRAMED;
                    }
                    content.push_str(piece);
                }
            }
        }

        if done && !self.buffer.is_empty() {
            let body = std::mem::take(&mut self.buffer);
            match self.mode {
                INKLING_MODEL => self.name = body,
                INKLING_TOOL => {
                    let decoded = go_json::decode_first(&body);
                    if decoded != DecodeFirst::Eof
                        && !(decoded == DecodeFirst::UnexpectedEof && body.trim().starts_with('{'))
                    {
                        match self.invocation(&body) {
                            Ok(call) => {
                                calls.push(call);
                                self.call_index += 1;
                            }
                            Err(e) => return Err(((content, thinking, calls), e)),
                        }
                    }
                }
                _ => content.push_str(&body),
            }
        }
        Ok((content, thinking, calls))
    }

    /// `Add`: one streamed chunk; `done` on the last.
    ///
    /// # Errors
    /// A tool call body that is not an Inkling 2 invocation, or whose name does not match its
    /// header. The content, thinking and calls parsed before the error are returned with it.
    pub fn add(&mut self, s: &str, done: bool) -> Result<AddResult, (AddResult, Error)> {
        const TOKENS: [&str; 8] = [
            INKLING_MODEL,
            INKLING_TEXT,
            INKLING_THOUGHT,
            INKLING_TOOL,
            INKLING_TOOL_TEXT,
            INKLING_TOOL_ERROR,
            INKLING_END,
            INKLING_END_SAMPLE,
        ];
        self.buffer.push_str(s);
        let mut content = String::new();
        let mut thinking = String::new();
        let mut calls: Vec<ToolCall> = Vec::new();
        while !self.buffer.is_empty() {
            if self.structured && self.mode == INKLING_TEXT {
                // The grammar owns the JSON boundary. Marker spellings inside
                // string values are part of the visible JSON.
                content.push_str(&self.buffer);
                self.buffer.clear();
                break;
            }
            let mut tokens: &[&str] = &TOKENS;
            let at_boundary =
                self.mode.is_empty() || self.mode == INKLING_END || self.mode == INKLING_END_SAMPLE;
            let mut search_from = 0;
            if self.mode == INKLING_TOOL {
                // The template allows literal control tokens in JSON strings.
                // Only search for a terminator after the tool call object.
                tokens = &[INKLING_END, INKLING_END_SAMPLE];
                search_from = find_json_end(&self.buffer).map_or(0, |i| i + 1);
                if search_from == 0 {
                    if !done {
                        break;
                    }
                    // A token limit can end the stream inside a valid tool call.
                    let decoded = go_json::decode_first(&self.buffer);
                    if decoded == DecodeFirst::Eof
                        || (decoded == DecodeFirst::UnexpectedEof
                            && self.buffer.trim().starts_with('{'))
                    {
                        self.buffer.clear();
                        break;
                    }
                }
            }
            let mut marker = "";
            let mut index = self.buffer.len();
            let mut keep = 0;
            for &token in tokens {
                // A raw tool-text or error opener may follow a named header or
                // start a frame by itself. Its spelling inside a body is text.
                if (token == INKLING_TOOL_TEXT || token == INKLING_TOOL_ERROR)
                    && self.mode != INKLING_MODEL
                    && (!at_boundary
                        || !(self.buffer.starts_with(token) || token.starts_with(&self.buffer)))
                {
                    continue;
                }
                if let Some(i) = self.buffer[search_from..].find(token)
                    && search_from + i < index
                {
                    marker = token;
                    index = search_from + i;
                }
                keep = keep.max(overlap(&self.buffer, token));
            }
            if marker.is_empty() && !done {
                if self.mode == INKLING_TOOL || self.mode == INKLING_MODEL {
                    break;
                }
                index -= keep;
            }
            let body = self.buffer[..index].to_owned();
            self.buffer = self.buffer[index + marker.len()..].to_owned();
            match self.mode {
                INKLING_MODEL => self.name.clone_from(&body),
                INKLING_THOUGHT => {
                    if !self.suppress_thinking {
                        thinking.push_str(&body);
                    }
                }
                INKLING_TOOL_ERROR => {
                    // The model's tool-error frame is suppressed in Ollama responses.
                }
                INKLING_TOOL => match self.invocation(&body) {
                    Ok(call) => {
                        calls.push(call);
                        self.call_index += 1;
                    }
                    Err(e) => return Err(((content, thinking, calls), e)),
                },
                _ => content.push_str(&body),
            }
            if marker.is_empty() {
                if at_boundary && !body.is_empty() {
                    self.mode = INKLING_UNFRAMED;
                }
                break;
            }
            if marker != INKLING_TOOL {
                self.name.clear();
            }
            self.mode = marker;
        }
        Ok((content, thinking, calls))
    }

    /// The `json.Unmarshal` of a tool frame into `{Name *string; Args inkling2ToolArguments}`.
    fn invocation(&self, body: &str) -> Result<ToolCall, Error> {
        let invalid = |e: Error| Error(format!("invalid Inkling2 tool call: {e}"));
        let doc = go_json::parse(body).map_err(invalid)?;
        let mut name: Option<String> = None;
        let mut args = ToolCallFunctionArguments::default();
        match &doc {
            Json::Null => {}
            Json::Object(members) => {
                for (key, v) in members {
                    let field = if key == "name" || key == "args" {
                        key.as_str()
                    } else if crate::api::equal_fold("name", key) {
                        "name"
                    } else if crate::api::equal_fold("args", key) {
                        "args"
                    } else {
                        continue;
                    };
                    if field == "name" {
                        match v {
                            Json::Null => name = None,
                            Json::String(s) => name = Some(s.clone()),
                            _ => {
                                return Err(invalid(Error(
                                    "json: cannot unmarshal value into Go struct field .name of type string"
                                        .to_owned(),
                                )));
                            }
                        }
                    } else {
                        args = inkling2_tool_arguments(v).map_err(invalid)?;
                    }
                }
            }
            _ => {
                return Err(invalid(Error(
                    "json: cannot unmarshal value into Go value of type struct".to_owned(),
                )));
            }
        }
        let Some(name) = name else {
            return Err(Error(format!(
                "missing Inkling2 tool name for header {}",
                go_quote(&self.name)
            )));
        };
        if !self.name.is_empty() && self.name != name {
            return Err(Error(format!(
                "invalid Inkling2 tool name {} for header {}",
                go_quote(&name),
                go_quote(&self.name)
            )));
        }
        Ok(ToolCall {
            id: String::new(),
            function: ToolCallFunction {
                index: self.call_index,
                name,
                arguments: args,
            },
        })
    }

    /// `ThinkBudgetFrame`: Inkling 2's thinking markers relative to the rendered prompt, so the
    /// runner's opt-in thinking-budget cap can close a runaway thought cleanly into the visible
    /// text frame.
    #[must_use]
    pub fn think_budget_frame(&self, prompt: &str) -> Option<ThinkBudgetFrame> {
        if self.suppress_thinking {
            return None;
        }
        let answer = format!("{INKLING_MODEL}{INKLING_TEXT}");
        let thought = format!("{INKLING_MODEL}{INKLING_THOUGHT}");
        let mut force = format!("{INKLING_END}{answer}");
        if self.structured {
            // The structured grammar already requires the answer-or-tool branch
            // after the thought and rejects a second thought.
            INKLING_END.clone_into(&mut force);
        }
        let prompt = prompt.trim_end_matches([' ', '\t', '\r', '\n']);
        if prompt.ends_with(&answer) {
            None
        } else if prompt.ends_with(&thought) {
            Some(ThinkBudgetFrame {
                starts_in_thinking: true,
                open: String::new(),
                natural_close: vec![INKLING_END.to_owned()],
                force_close: force,
            })
        } else if prompt.ends_with(INKLING_END) || prompt.ends_with(INKLING_END_SAMPLE) {
            Some(ThinkBudgetFrame {
                starts_in_thinking: false,
                open: thought,
                natural_close: vec![INKLING_END.to_owned()],
                force_close: force,
            })
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests;
