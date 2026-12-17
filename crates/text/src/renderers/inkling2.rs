// Ported from Ollama's model/renderers/inkling2.go (MIT licence), see LICENSE-ollama.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "a one-to-one port of Go's slicing: every range comes from a search over the same string, as in the Go code"
)]

use std::collections::{BTreeMap, HashMap};

use crate::api::{Message, ThinkSetting, ThinkValue, Thinking, Tool};
use crate::go_json::{self, Any, Error};

/// One segment of a rendered prompt: trusted template framing vs caller-supplied
/// text. Tokenizers MUST match special/added tokens only inside
/// [`PromptSegment::Control`] and encode [`PromptSegment::Text`] as plain text
/// so control-token spellings in untrusted content, thinking, tool declarations,
/// or tool-call arguments cannot forge turn boundaries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptSegment {
    /// Template-owned framing and control markers (encode with special matching).
    Control(String),
    /// Caller-supplied text, tool declarations, or arguments (encode as plain text).
    Text(String),
}

impl PromptSegment {
    /// The underlying text slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Control(s) | Self::Text(s) => s.as_str(),
        }
    }
}

#[derive(Default)]
struct PromptBuilder {
    segments: Vec<PromptSegment>,
    byte_len: usize,
}

impl PromptBuilder {
    fn push_control(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        self.byte_len += s.len();
        if let Some(PromptSegment::Control(last)) = self.segments.last_mut() {
            last.push_str(s);
        } else {
            self.segments.push(PromptSegment::Control(s.to_owned()));
        }
    }

    fn push_text(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        self.byte_len += s.len();
        if let Some(PromptSegment::Text(last)) = self.segments.last_mut() {
            last.push_str(s);
        } else {
            self.segments.push(PromptSegment::Text(s.to_owned()));
        }
    }

    fn join(segments: &[PromptSegment]) -> String {
        let cap: usize = segments.iter().map(|s| s.as_str().len()).sum();
        let mut out = String::with_capacity(cap);
        for seg in segments {
            out.push_str(seg.as_str());
        }
        out
    }
}

/// `inkling2Renderer`.
#[derive(Clone, Debug, Default)]
pub struct Inkling2Renderer {
    use_img_tags: bool,
    image_offsets: Option<BTreeMap<usize, Vec<usize>>>,
}

impl Inkling2Renderer {
    /// `&inkling2Renderer{useImgTags: RenderImgTags}`.
    #[must_use]
    pub fn new(use_img_tags: bool) -> Self {
        Self {
            use_img_tags,
            image_offsets: None,
        }
    }

    /// `LeadingBOS`.
    #[must_use]
    pub fn leading_bos(&self) -> &'static str {
        ""
    }

    /// `Thinking`.
    #[must_use]
    pub fn thinking(&self) -> Thinking {
        let named = |s: &str| ThinkSetting::String(s.to_owned());
        Thinking {
            values: vec![
                ThinkSetting::Bool(false),
                ThinkSetting::Bool(true),
                named("none"),
                named("minimal"),
                named("low"),
                named("medium"),
                named("high"),
                named("xhigh"),
                named("max"),
            ],
            default: named("high"),
        }
    }
}

/// `inkling2Audio`: native messages carry attachment bytes without a MIME type. MP3 can start
/// directly with a frame sync when it has no ID3 tag for the MIME sniffer.
///
/// Go asks `http.DetectContentType` for `audio/wave` or `audio/mpeg`. Of its signatures only
/// `RIFF....WAVE` (masked, 12 bytes) and `ID3` give those two, and no signature before them in
/// its table can match bytes that start `RIFF` or `ID3` (they need other leading bytes, `RIFF`
/// with `WEBPVP` or `AVI ` in place of `WAVE`, or an MP4 box size those bytes cannot spell), so
/// the two prefixes are tested here directly.
#[must_use]
pub fn inkling2_audio(bytes: &[u8]) -> bool {
    let sniffed = bytes.starts_with(b"ID3")
        || (bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE");
    if sniffed {
        return true;
    }
    bytes.len() >= 2 && bytes[0] == 0xff && bytes[1] & 0xe0 == 0xe0
}

/// Go's `unicode.IsSpace`, over Go 1.26.10's own `White_Space` table (not Rust's edition).
fn is_space(r: char) -> bool {
    crate::tokenizer::unicode::is_space(r)
}

/// The opening of the "Thinking effort level" line [`Inkling2Renderer::render`] writes once, after
/// the tool declaration and the leading system messages and before any other message.
pub const EFFORT_LINE_OPEN: &str = "<|message_system|><|content_text|>Thinking effort level: ";

/// Not in Go: the renderer's shared prefix in a prompt it rendered, as a byte length. It is
/// the tool declaration and the leading system messages, everything [`Inkling2Renderer::render`]
/// writes before its "Thinking effort level" line ([`EFFORT_LINE_OPEN`]); every request with the
/// same tools and system text starts with the same prefix. `None` when the prompt starts with
/// that line (no tools and no system text) or holds no such line. Tool or system text that itself
/// holds the line's exact words moves the boundary earlier, to that copy, never later.
#[must_use]
pub fn inkling2_shared_prefix_end(prompt: &str) -> Option<usize> {
    match prompt.find(EFFORT_LINE_OPEN) {
        None | Some(0) => None,
        Some(end) => Some(end),
    }
}

/// `inkling2Effort`.
///
/// # Errors
/// `Unknown reasoning_effort: ...` for any other value.
pub fn inkling2_effort(think: Option<&ThinkValue>) -> Result<&'static str, Error> {
    let Some(value) = think.and_then(|t| t.value.as_ref()) else {
        return Ok("0.9");
    };
    let trimmed;
    let name = match value {
        ThinkSetting::Bool(false) => return Ok("0"),
        ThinkSetting::Bool(true) => return Ok("0.9"),
        // Python str.strip also removes the four ASCII information separators.
        ThinkSetting::String(name) => {
            trimmed =
                name.trim_matches(|r: char| is_space(r) || ('\u{1c}'..='\u{1f}').contains(&r));
            trimmed
        }
    };
    match name {
        "none" => Ok("0"),
        "minimal" => Ok("0.1"),
        "low" => Ok("0.2"),
        "medium" => Ok("0.7"),
        "high" => Ok("0.9"),
        "xhigh" | "max" => Ok("0.99"),
        _ => {
            let shown = match value {
                ThinkSetting::String(s) => s.clone(),
                ThinkSetting::Bool(b) => b.to_string(),
            };
            Err(Error(format!("Unknown reasoning_effort: {shown}")))
        }
    }
}

/// `inkling2Tools`: the declaration Jinja writes, every key sorted.
///
/// # Errors
/// A parameter schema `json.Marshal` refuses.
pub fn inkling2_tools(tools: &[Tool]) -> Result<String, Error> {
    let mut specs = Vec::with_capacity(tools.len());
    for tool in tools {
        let raw = tool.function.parameters.marshal_json()?;
        // Jinja sorts keys recursively for tool declarations. UseNumber
        // retains JSON number types when canonicalizing schema fields.
        let mut parameters = match &mut go_json::unmarshal_any(&raw, true)? {
            Any::Map(m) => std::mem::take(m),
            _ => BTreeMap::new(),
        };
        if tool.function.parameters.type_.is_empty() {
            parameters.remove("type");
        }
        if matches!(parameters.get("properties"), None | Some(Any::Null)) {
            parameters.remove("properties");
        }
        let kind = if tool.type_.is_empty() {
            "function"
        } else {
            tool.type_.as_str()
        };
        let mut spec = BTreeMap::new();
        spec.insert(
            "description".to_owned(),
            Any::String(tool.function.description.clone()),
        );
        spec.insert("name".to_owned(), Any::String(tool.function.name.clone()));
        spec.insert("parameters".to_owned(), Any::Map(parameters));
        spec.insert("type".to_owned(), Any::String(kind.to_owned()));
        specs.push(Any::Map(spec));
    }
    go_json::python_json_compact(&Any::Array(specs))
}

/// `inkling2ImageMarker.FindAllStringIndex(s, -1)` for `\[img-[0-9]+\]`.
fn image_markers(s: &str) -> Vec<(usize, usize)> {
    let b = s.as_bytes();
    let mut spans = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i..].starts_with(b"[img-") {
            let mut j = i + 5;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 5 && j < b.len() && b[j] == b']' {
                spans.push((i, j + 1));
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    spans
}

/// `RenderInkling2WithImages`: records each attachment tag's byte offset in the prompt. Text
/// may contain identical tags, including an entire image frame.
///
/// # Errors
/// As [`Inkling2Renderer::render`].
pub fn render_inkling2_with_images(
    messages: &[Message],
    tools: &[Tool],
    think: Option<&ThinkValue>,
) -> Result<(String, BTreeMap<usize, Vec<usize>>), Error> {
    let mut r = Inkling2Renderer {
        use_img_tags: true,
        image_offsets: Some(BTreeMap::new()),
    };
    let prompt = r.render(messages, tools, think);
    let offsets = r.image_offsets.take().unwrap_or_default();
    prompt.map(|p| (p, offsets))
}

impl Inkling2Renderer {
    fn push_role(out: &mut PromptBuilder, role_marker: &str, role_name: &str) {
        out.push_control(role_marker);
        if !role_name.is_empty() {
            out.push_text(role_name);
        }
    }

    fn write_content_segments(
        &mut self,
        out: &mut PromptBuilder,
        role_marker: &str,
        role_name: &str,
        message: &Message,
        image_offset: usize,
    ) -> Result<(), Error> {
        let write_text = |out: &mut PromptBuilder, text: &str| {
            Self::push_role(out, role_marker, role_name);
            out.push_control("<|content_text|>");
            out.push_text(text);
            out.push_control("<|end_message|>");
        };
        if message.images.is_empty() {
            write_text(out, &message.content);
            return Ok(());
        }

        let mut content = message.content.clone();
        let mut prefix = String::new();
        let mut tags: HashMap<String, usize> = HashMap::with_capacity(message.images.len());
        for i in 0..message.images.len() {
            let tag = format!("[img-{}]", image_offset + i);
            if !content.contains(&tag) {
                if let Some((before, after)) = content.split_once("[img]") {
                    content = format!("{before}{tag}{after}");
                } else {
                    prefix.push_str(&tag);
                }
            }
            tags.insert(tag, i);
        }
        content = prefix + &content;
        let mut previous = 0;
        for (start, end) in image_markers(&content) {
            let mut marker = &content[start..end];
            let Some(&i) = tags.get(marker) else {
                continue;
            };
            if inkling2_audio(&message.images[i]) {
                return Err(Error("Inkling 2 does not accept audio input".to_owned()));
            }
            if message.role != "user" && message.role != "tool" {
                return Err(Error(
                    "Image content is only supported for user and tool messages".to_owned(),
                ));
            }
            if start > previous {
                write_text(out, &content[previous..start]);
            }
            Self::push_role(out, role_marker, role_name);
            out.push_control("<|content_image|>");
            if let Some(offsets) = self.image_offsets.as_mut() {
                let id = image_offset + i;
                offsets.entry(id).or_default().push(out.byte_len);
            }
            if !self.use_img_tags {
                marker = "<|unused_200054|>";
            }
            out.push_control(marker);
            out.push_control("<|end_message|>");
            previous = end;
        }
        if previous < content.len() {
            write_text(out, &content[previous..]);
        }
        Ok(())
    }

    /// Render the tool declarations and leading system messages before the
    /// per-request reasoning effort frame as control/text segments.
    ///
    /// # Errors
    ///
    /// A tool schema or a leading system message cannot be rendered.
    pub fn render_system_prefix_segments(
        &mut self,
        messages: &[Message],
        tools: &[Tool],
    ) -> Result<(Vec<PromptSegment>, usize), Error> {
        let mut out = PromptBuilder::default();
        let count = self.append_system_prefix_segments(&mut out, messages, tools)?;
        Ok((out.segments, count))
    }

    fn append_system_prefix_segments(
        &mut self,
        out: &mut PromptBuilder,
        messages: &[Message],
        tools: &[Tool],
    ) -> Result<usize, Error> {
        if !tools.is_empty() {
            let declaration = inkling2_tools(tools)?;
            out.push_control("<|message_system|>tool_declare<|content_xml|>");
            out.push_text(&declaration);
            out.push_control("<|end_message|>");
        }

        let mut count = 0;
        for message in messages.iter().take_while(|m| m.role == "system") {
            self.write_content_segments(out, "<|message_system|>", "", message, 0)?;
            count += 1;
        }
        Ok(count)
    }

    /// Render the complete immutable session prefix for Inkling 2: tool
    /// declarations, leading system messages, AND the per-session reasoning
    /// effort frame (`EFFORT_LINE_OPEN + effort + <|end_message|>`), which
    /// [`Self::render_delta_segments`] does not re-emit on resumed turns.
    ///
    /// # Errors
    ///
    /// A tool schema, leading system message, or reasoning effort cannot be rendered.
    pub fn render_session_prefix_segments(
        &mut self,
        messages: &[Message],
        tools: &[Tool],
        think: Option<&ThinkValue>,
    ) -> Result<Vec<PromptSegment>, Error> {
        let mut out = PromptBuilder::default();
        let _ = self.append_system_prefix_segments(&mut out, messages, tools)?;
        let effort = inkling2_effort(think)?;
        out.push_control(EFFORT_LINE_OPEN);
        out.push_control(effort);
        out.push_control("<|end_message|>");
        Ok(out.segments)
    }

    /// Render the tool declarations and leading system messages before the
    /// per-request reasoning effort frame.
    ///
    /// # Errors
    ///
    /// A tool schema or a leading system message cannot be rendered.
    pub fn render_system_prefix(
        &mut self,
        messages: &[Message],
        tools: &[Tool],
    ) -> Result<(String, usize), Error> {
        let (segments, count) = self.render_system_prefix_segments(messages, tools)?;
        Ok((PromptBuilder::join(&segments), count))
    }

    /// `Render` as control/text segments so the tokenizer never matches
    /// special/added control tokens inside caller-supplied content, thinking,
    /// tool declarations, tool names, or tool-call arguments.
    ///
    /// # Errors
    /// As [`Self::render`].
    pub fn render_segments(
        &mut self,
        messages: &[Message],
        tools: &[Tool],
        think: Option<&ThinkValue>,
    ) -> Result<Vec<PromptSegment>, Error> {
        let mut out = PromptBuilder::default();
        let system_count = self.append_system_prefix_segments(&mut out, messages, tools)?;
        let messages = &messages[system_count..];

        let write_effort = |out: &mut PromptBuilder| -> Result<(), Error> {
            let effort = inkling2_effort(think)?;
            out.push_control(EFFORT_LINE_OPEN);
            out.push_control(effort);
            out.push_control("<|end_message|>");
            Ok(())
        };

        let mut effort_emitted = false;
        let mut image_offset = 0;
        let mut tool_call_names: HashMap<&str, String> = HashMap::new();
        for message in messages {
            if message.role != "assistant" {
                continue;
            }
            for call in &message.tool_calls {
                if !call.id.is_empty() {
                    tool_call_names
                        .entry(call.id.as_str())
                        .or_default()
                        .push_str(&call.function.name);
                }
            }
        }
        for message in messages {
            let (role_marker, role_name): (&str, &str) = match message.role.as_str() {
                "user" => ("<|message_user|>", ""),
                "assistant" => ("<|message_model|>", message.tool_name.as_str()),
                "system" => ("<|message_system|>", ""),
                "tool" => {
                    let mut name = message.tool_name.as_str();
                    if name.is_empty() {
                        name = tool_call_names
                            .get(message.tool_call_id.as_str())
                            .map_or("", String::as_str);
                    }
                    ("<|message_tool|>", name)
                }
                other => return Err(Error(format!("Unknown message role: {other}"))),
            };
            if !effort_emitted && message.role != "system" {
                write_effort(&mut out)?;
                effort_emitted = true;
            }
            if message.role == "assistant" && !message.thinking.is_empty() {
                Self::push_role(&mut out, role_marker, role_name);
                out.push_control("<|content_thinking|>");
                out.push_text(&message.thinking);
                out.push_control("<|end_message|>");
            }
            if !message.images.is_empty()
                || !message.content.is_empty()
                || !(message.role == "assistant"
                    && (!message.tool_calls.is_empty() || !message.thinking.is_empty()))
            {
                self.write_content_segments(
                    &mut out,
                    role_marker,
                    role_name,
                    message,
                    image_offset,
                )?;
                image_offset += message.images.len();
            }
            if message.role == "assistant" {
                for call in &message.tool_calls {
                    if !message.tool_name.is_empty() && message.tool_name != call.function.name {
                        return Err(Error(format!(
                            "assistant name {} does not match its tool call {}",
                            message.tool_name, call.function.name
                        )));
                    }
                    // The template sorts argument names; values retain the object
                    // order present in their JSON representation.
                    let arguments = call.function.arguments.to_map().unwrap_or_default();
                    let args = go_json::python_json_compact(&Any::Map(arguments)).map_err(|e| {
                        Error(format!("Inkling 2 tool call {}: {e}", call.function.name))
                    })?;
                    let name = go_json::python_string(&call.function.name);
                    out.push_control("<|message_model|>");
                    out.push_text(&call.function.name);
                    out.push_control("<|content_invoke_tool_json|>");
                    let payload = format!("{{\"name\":{name},\"args\":{args}}}");
                    out.push_text(&payload);
                    out.push_control("<|end_message|>");
                }
                out.push_control("<|content_model_end_sampling|>");
            }
        }
        if !effort_emitted {
            write_effort(&mut out)?;
        }
        Ok(out.segments)
    }

    /// Render only follow-up `user` and `tool` messages as control/text
    /// segments to append directly onto a session's existing token-ID prefix
    /// without re-rendering or re-tokenizing earlier turns.
    ///
    /// When `need_end_sampling` is `true` (e.g. the stored turn stopped right
    /// after a tool-call `<|end_message|>` without emitting EOS
    /// `<|content_model_end_sampling|>`), the closing sampling marker is
    /// prepended before the follow-up messages so the token stream matches
    /// [`Self::render_segments`] exactly.
    ///
    /// # Errors
    /// If `messages` is empty, contains a role other than `"user"` or `"tool"`,
    /// carries images, or a message fails content-segment rendering.
    pub fn render_delta_segments(
        &mut self,
        messages: &[Message],
        need_end_sampling: bool,
    ) -> Result<Vec<PromptSegment>, Error> {
        if messages.is_empty() {
            return Err(Error("delta messages cannot be empty".to_owned()));
        }
        let mut out = PromptBuilder::default();
        if need_end_sampling {
            out.push_control("<|content_model_end_sampling|>");
        }
        for message in messages {
            if !message.images.is_empty() {
                return Err(Error(
                    "delta token sessions do not support images".to_owned(),
                ));
            }
            let (role_marker, role_name): (&str, &str) = match message.role.as_str() {
                "user" => ("<|message_user|>", ""),
                "tool" => ("<|message_tool|>", message.tool_name.as_str()),
                other => {
                    return Err(Error(format!(
                        "delta messages must be user or tool, got {other:?}"
                    )));
                }
            };
            self.write_content_segments(&mut out, role_marker, role_name, message, 0)?;
        }
        Ok(out.segments)
    }

    /// `Render`: messages, tools and the thinking setting to the exact prompt.
    ///
    /// # Errors
    /// An unknown role or effort, an image where the template refuses one, audio, an assistant
    /// name that does not match its tool call, or a tool schema or call `json.Marshal` refuses.
    pub fn render(
        &mut self,
        messages: &[Message],
        tools: &[Tool],
        think: Option<&ThinkValue>,
    ) -> Result<String, Error> {
        let segments = self.render_segments(messages, tools, think)?;
        Ok(PromptBuilder::join(&segments))
    }
}

#[cfg(test)]
mod tests;
