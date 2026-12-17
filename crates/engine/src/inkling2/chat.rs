//! `POST /v1/chat/completions`: the OpenAI Chat Completions request mapped
//! onto the same checked [`Turn`] the Responses route makes, and its answer
//! written back as `chat.completion.chunk` server-sent events (`stream:
//! true`) or one `chat.completion` object (`stream: false`).
//!
//! - `messages`: `system`, `developer` (as `system`), `user`, `assistant`
//!   (text, `reasoning_content` replayed as its thinking, `tool_calls`) and
//!   `tool` (its `tool_call_id` naming an earlier call). Content is a
//!   string, `null` (an assistant's call alone) or text parts; a user's
//!   `image_url` parts take inline PNG or JPEG `data:` URLs on a server with
//!   the vision tower.
//! - `tools` (functions only), `tool_choice` (`auto`), `response_format`
//!   (`text` or `json_schema`, decoded under the schema's guide),
//!   `reasoning_effort`, `max_completion_tokens` or `max_tokens` (without
//!   either: the server's ceiling, fitted to the context left after the
//!   prompt), `stream` and `stream_options.include_usage`.
//! - Sampling (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`,
//!   `frequency_penalty`, `presence_penalty`, `seed`) and `stop` (a string
//!   or up to four), checked and applied as on the Responses route
//!   ([`super::sampling_fields`]); a `logit_bias` other than `null` or `{}`
//!   is refused, never dropped.
//! - Fields taken and not applied (none of them sampling: `user`, `store`,
//!   `metadata` and the like) are named by the answer's `X-Slipstone-Ignored`
//!   header from a fixed list of public Chat Completions parameters
//!   ([`IGNORED_KNOWN`]), and any other top-level field as the one token
//!   `other`: no byte of a request's own key names ever reaches the response
//!   head.
//! - Structure is bounded: an object of more than [`super::OBJECT_MEMBERS_MAX`]
//!   members is refused before its keys are compared, so the repeated-key
//!   check and the field lookups stay small however large the body.
//! - The thinking streams as `delta.reasoning_content`, the answer as
//!   `delta.content`, a call as one `delta.tool_calls` entry; the last chunk
//!   carries `finish_reason` (`stop`, `length` or `tool_calls`), then the
//!   usage chunk when asked for, then `data: [DONE]`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use slipstone_text::api::{Message, Tool, ToolCall, ToolCallFunction, ToolCallFunctionArguments};
use slipstone_text::go_json::{self, Json};

use super::super::schema::CompiledSchema;
use super::super::vision::parse_data_url;
use super::{
    EFFORTS, Finish, HttpError, IMAGES_MAX, Ids, REQUEST_JSON_NODES_MAX, ServeConfig, TOOLS_MAX,
    Turn, Usage, arguments_ok, get, http_err, members, only, optional_string, q, sampling_fields,
    string,
};
use crate::sampling::{TOP_LOGPROBS_MAX, TokenLogprob, TokenLogprobEntry};

/// What a chat request asks of the answer beyond its [`Turn`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChatOptions {
    /// Server-sent chunks (`true`) or one JSON object (`false`).
    pub stream: bool,
    /// Send the usage chunk before `[DONE]` (`stream_options.include_usage`).
    pub include_usage: bool,
    /// Emit per-token log-probabilities in `choices[0].logprobs`.
    pub logprobs: bool,
    /// Optional count of top alternative tokens (`0..=20`) per emitted token.
    pub top_logprobs: Option<u8>,
    /// Fields the request set that the server takes but does not apply:
    /// names from [`IGNORED_KNOWN`], and [`IGNORED_OTHER`] once for every
    /// other field. Only these static tokens are ever kept, never a
    /// request's own key text.
    pub ignored: Vec<&'static str>,
}

impl ChatOptions {
    /// The `X-Slipstone-Ignored` header line (with its CRLF), or nothing.
    /// Every name is a static HTTP token ([`header_token`]); a name that is
    /// not one drops the whole line rather than reaching the head.
    #[must_use]
    pub fn header(&self) -> String {
        if self.ignored.is_empty() || !self.ignored.iter().all(|n| header_token(n)) {
            String::new()
        } else {
            format!("X-Slipstone-Ignored: {}\r\n", self.ignored.join(", "))
        }
    }

    /// Note `name` as ignored once.
    fn ignore(&mut self, name: &'static str) {
        if !self.ignored.contains(&name) {
            self.ignored.push(name);
        }
    }
}

/// Whether `name` is a non-empty HTTP token (RFC 9110 `tchar`s only): no
/// space, comma, colon, CR, LF or other separator.
#[must_use]
pub fn header_token(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}

/// The public Chat Completions parameters taken and not applied, as the
/// `X-Slipstone-Ignored` header names them. No sampling parameter is among
/// them: those are applied ([`APPLIED`]) or refused.
pub const IGNORED_KNOWN: [&str; 15] = [
    "user",
    "store",
    "metadata",
    "service_tier",
    "prediction",
    "modalities",
    "audio",
    "web_search_options",
    "parallel_tool_calls",
    "functions",
    "function_call",
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "verbosity",
];

/// The one token the header uses for every other top-level field (one
/// neither applied, refused nor in [`IGNORED_KNOWN`]).
pub const IGNORED_OTHER: &str = "other";

/// Top-level fields taken and applied.
pub const APPLIED: [&str; 25] = [
    "model",
    "messages",
    "stream",
    "stream_options",
    "max_tokens",
    "max_completion_tokens",
    "reasoning_effort",
    "chat_template_kwargs",
    "response_format",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "n",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "frequency_penalty",
    "presence_penalty",
    "seed",
    "stop",
    "logit_bias",
    "logprobs",
    "top_logprobs",
];

fn bad(m: impl Into<String>) -> HttpError {
    http_err(400, "bad_request", m)
}

/// The output ceiling a request names (`max_completion_tokens`, else
/// `max_tokens`), or `None` for the server's own.
fn ceiling_of(top: &[(String, Json)], ceiling: usize) -> Result<Option<usize>, HttpError> {
    let named = match get(top, "max_completion_tokens") {
        None | Some(Json::Null) => get(top, "max_tokens"),
        some => some,
    };
    match named {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Number(n)) => n
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=ceiling).contains(n))
            .map(Some)
            .ok_or_else(|| bad(format!("max_completion_tokens: 1 to {ceiling}"))),
        Some(_) => Err(bad("max_completion_tokens: not a number")),
    }
}

fn response_format(top: &[(String, Json)], turn: &mut Turn) -> Result<(), HttpError> {
    let Some(format) = get(top, "response_format") else {
        return Ok(());
    };
    if matches!(format, Json::Null) {
        return Ok(());
    }
    let f = members(format, "response_format")?;
    match string(get(f, "type"), "response_format type")? {
        "text" => Ok(()),
        "json_schema" => {
            let Some(js) = get(f, "json_schema") else {
                return Err(bad("response_format: no json_schema"));
            };
            let js = members(js, "response_format json_schema")?;
            only(
                js,
                &["name", "description", "schema", "strict"],
                "response_format json_schema",
            )?;
            let name = string(get(js, "name"), "json_schema name")?;
            let strict = match get(js, "strict") {
                None | Some(Json::Null) => false,
                Some(Json::Bool(b)) => *b,
                Some(_) => return Err(bad("json_schema strict: not a boolean")),
            };
            let Some(schema @ Json::Object(_)) = get(js, "schema") else {
                return Err(bad("json_schema schema: not an object"));
            };
            let compiled = CompiledSchema::compile(schema).map_err(|e| {
                http_err(
                    400,
                    "invalid_json_schema",
                    format!("response_format schema: {e}"),
                )
            })?;
            turn.schema = Some(Arc::new(compiled));
            turn.format = Some(go_json::write_json(&Json::Object(vec![
                ("type".to_owned(), Json::String("json_schema".to_owned())),
                ("name".to_owned(), Json::String(name.to_owned())),
                ("schema".to_owned(), schema.clone()),
                ("strict".to_owned(), Json::Bool(strict)),
            ])));
            Ok(())
        }
        "json_object" => Err(http_err(
            400,
            "unsupported",
            "response_format json_object: send a json_schema instead",
        )),
        other => Err(http_err(
            400,
            "unsupported",
            format!("response_format type {other:?}"),
        )),
    }
}

fn declare_chat_tools(top: &[(String, Json)], turn: &mut Turn) -> Result<(), HttpError> {
    let bad_tools = |m: String| http_err(400, "bad_tools", m);
    match get(top, "tool_choice") {
        None | Some(Json::Null) => {}
        Some(Json::String(s)) if s == "auto" => {}
        Some(_) => return Err(bad_tools("tool_choice: only \"auto\"".to_owned())),
    }
    let tools = match get(top, "tools") {
        None | Some(Json::Null) => return Ok(()),
        Some(Json::Array(t)) => t,
        Some(_) => return Err(bad_tools("tools: not an array".to_owned())),
    };
    if tools.len() > TOOLS_MAX {
        return Err(bad_tools(format!("tools: at most {TOOLS_MAX}")));
    }
    for tool in tools {
        let t = members(tool, "tool")?;
        only(t, &["type", "function"], "tool")?;
        if string(get(t, "type"), "tool type")? != "function" {
            return Err(bad_tools("tool: only functions".to_owned()));
        }
        let Some(f) = get(t, "function") else {
            return Err(bad_tools("tool: no function".to_owned()));
        };
        let f = members(f, "tool function")?;
        only(
            f,
            &["name", "description", "parameters", "strict"],
            "tool function",
        )?;
        let name = string(get(f, "name"), "tool name")?;
        if !(1..=64).contains(&name.len())
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            || turn.tool_names.iter().any(|n| n == name)
        {
            return Err(bad_tools(
                "tool: a name of 1 to 64 letters, digits, _ or -, once".to_owned(),
            ));
        }
        let description = optional_string(get(f, "description"), "tool description")?;
        let parameters = get(f, "parameters").filter(|p| !matches!(p, Json::Null));
        if parameters.is_some_and(|p| !matches!(p, Json::Object(_))) {
            return Err(bad_tools("tool parameters: not an object".to_owned()));
        }
        let mut function = vec![("name".to_owned(), Json::String(name.to_owned()))];
        if let Some(d) = description {
            function.push(("description".to_owned(), Json::String(d.to_owned())));
        }
        if let Some(p) = parameters {
            function.push(("parameters".to_owned(), p.clone()));
        }
        let doc = Json::Object(vec![
            ("type".to_owned(), Json::String("function".to_owned())),
            ("function".to_owned(), Json::Object(function)),
        ]);
        let tool = Tool::from_json(&doc).map_err(|e| bad_tools(format!("tool {name}: {}", e.0)))?;
        turn.tool_docs.push(go_json::write_json(&doc));
        turn.tools.push(tool);
        turn.tool_names.push(name.to_owned());
    }
    Ok(())
}

/// A message's text, its images taken into `turn` (a user's, on a vision
/// server) and tagged where they stood. `None` for `content: null`.
fn content_text(
    m: &[(String, Json)],
    role: &str,
    turn: &mut Turn,
    vision: bool,
) -> Result<(Option<String>, Vec<Vec<u8>>), HttpError> {
    let parts = match get(m, "content") {
        None | Some(Json::Null) => return Ok((None, Vec::new())),
        Some(Json::String(s)) => return Ok((Some(s.clone()), Vec::new())),
        Some(Json::Array(parts)) => parts,
        Some(_) => return Err(bad(format!("a {role} message's content"))),
    };
    let mut text = String::new();
    let mut images = Vec::new();
    for part in parts {
        let p = members(part, "content part")?;
        match string(get(p, "type"), "content part type")? {
            "text" => {
                only(p, &["type", "text"], "text part")?;
                text.push_str(string(get(p, "text"), "text part text")?);
            }
            "image_url" => {
                only(p, &["type", "image_url"], "image_url part")?;
                if !vision {
                    return Err(http_err(
                        400,
                        "unsupported",
                        "images are not supported by this engine (no --mmproj)",
                    ));
                }
                if role != "user" {
                    return Err(bad(format!("an image in a {role} message")));
                }
                if turn.images.len() >= IMAGES_MAX {
                    return Err(http_err(
                        400,
                        "invalid_image",
                        format!("more than {IMAGES_MAX} images"),
                    ));
                }
                let url = match get(p, "image_url") {
                    Some(Json::String(u)) => u.as_str(),
                    Some(obj @ Json::Object(_)) => {
                        let o = members(obj, "image_url")?;
                        only(o, &["url", "detail"], "image_url")?;
                        string(get(o, "url"), "image_url url")?
                    }
                    _ => return Err(bad("image_url: a URL or {\"url\": ...}")),
                };
                let image = parse_data_url(url)
                    .map_err(|e| http_err(400, "invalid_image", format!("image_url: {e}")))?;
                let _ = write!(text, "[img-{}]", turn.images.len());
                images.push(image.bytes.clone());
                turn.images.push(image);
            }
            other => return Err(bad(format!("a {other:?} content part"))),
        }
    }
    Ok((Some(text), images))
}

fn assistant_calls(
    m: &[(String, Json)],
    turn: &Turn,
    names: &mut HashMap<String, String>,
) -> Result<Vec<ToolCall>, HttpError> {
    let calls = match get(m, "tool_calls") {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(Json::Array(c)) => c,
        Some(_) => return Err(bad("tool_calls: not an array")),
    };
    let mut out = Vec::with_capacity(calls.len());
    for (index, call) in calls.iter().enumerate() {
        let c = members(call, "tool call")?;
        only(c, &["id", "type", "function", "index"], "tool call")?;
        if string(get(c, "type"), "tool call type")? != "function" {
            return Err(bad("tool call: only functions"));
        }
        let id = string(get(c, "id"), "tool call id")?;
        if id.is_empty() {
            return Err(bad("an empty tool call id"));
        }
        let Some(f) = get(c, "function") else {
            return Err(bad("tool call: no function"));
        };
        let f = members(f, "tool call function")?;
        only(f, &["name", "arguments"], "tool call function")?;
        let name = string(get(f, "name"), "tool call name")?;
        if !turn.tool_names.iter().any(|n| n == name) {
            return Err(bad(format!("a call of the undeclared {name:?}")));
        }
        let raw = string(get(f, "arguments"), "tool call arguments")?;
        if !arguments_ok(raw) {
            return Err(bad("tool call arguments: not a JSON object"));
        }
        let arguments = ToolCallFunctionArguments::unmarshal_json(raw)
            .map_err(|e| bad(format!("tool call arguments: {}", e.0)))?;
        names.insert(id.to_owned(), name.to_owned());
        out.push(ToolCall {
            id: id.to_owned(),
            function: ToolCallFunction {
                index: i64::try_from(index).unwrap_or(0),
                name: name.to_owned(),
                arguments,
            },
        });
    }
    Ok(out)
}

/// Check a `POST /v1/chat/completions` body and turn it into the
/// renderer's conversation (see the module docs for what is taken).
///
/// # Errors
///
/// `404` for another model; `400` with the reason for anything refused.
#[allow(clippy::too_many_lines, reason = "one arm a field and a message role")]
pub fn parse_chat(body: &[u8], cfg: &ServeConfig) -> Result<(Turn, ChatOptions), HttpError> {
    let text = core::str::from_utf8(body).map_err(|_| bad("the body is not UTF-8"))?;
    let doc = go_json::parse_bounded(text, REQUEST_JSON_NODES_MAX)
        .map_err(|e| bad(format!("the body is not JSON: {}", e.0)))?;
    let top = members(&doc, "the request")?;
    let model = string(get(top, "model"), "model")?;
    let fast_mode = if model == cfg.alias {
        false
    } else if cfg.fast_alias.as_deref() == Some(model) {
        true
    } else {
        return Err(http_err(
            404,
            "model_not_found",
            format!("no model {model:?} here"),
        ));
    };
    let mut opts = ChatOptions {
        stream: match get(top, "stream") {
            None | Some(Json::Null | Json::Bool(false)) => false,
            Some(Json::Bool(true)) => true,
            Some(_) => return Err(bad("stream: not a boolean")),
        },
        ..ChatOptions::default()
    };
    match get(top, "stream_options") {
        None | Some(Json::Null) => {}
        Some(so @ Json::Object(_)) => {
            let so = members(so, "stream_options")?;
            only(
                so,
                &["include_usage", "include_obfuscation"],
                "stream_options",
            )?;
            for key in ["include_usage", "include_obfuscation"] {
                if !matches!(get(so, key), None | Some(Json::Null | Json::Bool(_))) {
                    return Err(bad(format!("stream_options {key}: not a boolean")));
                }
            }
            opts.include_usage = matches!(get(so, "include_usage"), Some(Json::Bool(true)));
        }
        Some(_) => return Err(bad("stream_options: not an object")),
    }
    match get(top, "n") {
        None | Some(Json::Null) => {}
        Some(Json::Number(n)) if n == "1" => {}
        Some(_) => return Err(bad("n: only 1")),
    }
    opts.logprobs = match get(top, "logprobs") {
        None | Some(Json::Null | Json::Bool(false)) => false,
        Some(Json::Bool(true)) => true,
        Some(_) => return Err(bad("logprobs: not a boolean")),
    };
    opts.top_logprobs = match get(top, "top_logprobs") {
        None | Some(Json::Null) => None,
        Some(Json::Number(n)) => {
            if !opts.logprobs {
                return Err(bad("top_logprobs requires logprobs: true"));
            }
            let k = n
                .parse::<usize>()
                .ok()
                .filter(|v| *v <= TOP_LOGPROBS_MAX)
                .ok_or_else(|| bad(format!("top_logprobs: 0 to {TOP_LOGPROBS_MAX}")))?;
            u8::try_from(k).ok()
        }
        Some(_) => {
            return Err(bad(format!(
                "top_logprobs: integer 0 to {TOP_LOGPROBS_MAX}"
            )));
        }
    };
    let (max, fit) = match ceiling_of(top, cfg.max_output_tokens)? {
        Some(n) => (n, false),
        None => (cfg.max_output_tokens, true),
    };
    let mut turn = Turn {
        max_output_tokens: max,
        fit_output_to_context: fit,
        fast_mode,
        ..Turn::default()
    };
    sampling_fields(top, &mut turn)?;
    // A bias per token id is a sampling setting no engine here applies: an
    // empty one changes nothing, any other is refused rather than dropped.
    match get(top, "logit_bias") {
        None | Some(Json::Null) => {}
        Some(Json::Object(m)) if m.is_empty() => {}
        Some(_) => {
            return Err(http_err(
                400,
                "unsupported",
                "logit_bias: not supported (send null or {})",
            ));
        }
    }
    match get(top, "reasoning_effort") {
        None | Some(Json::Null) => {}
        Some(Json::String(e)) if EFFORTS.contains(&e.as_str()) => turn.effort = Some(e.clone()),
        Some(_) => return Err(bad(format!("reasoning_effort: one of {EFFORTS:?}"))),
    }
    match get(top, "chat_template_kwargs") {
        None | Some(Json::Null) => {}
        Some(Json::Object(m)) => {
            only(m, &["enable_thinking"], "chat_template_kwargs")?;
            match get(m, "enable_thinking") {
                None | Some(Json::Null) => {}
                Some(Json::Bool(false)) => {
                    if let Some(eff) = turn.effort.as_deref()
                        && eff != "none"
                    {
                        return Err(bad(
                            "chat_template_kwargs.enable_thinking=false conflicts with reasoning_effort",
                        ));
                    }
                    turn.effort = Some("none".to_owned());
                }
                Some(Json::Bool(true)) => {
                    if turn.effort.as_deref() == Some("none") {
                        return Err(bad(
                            "chat_template_kwargs.enable_thinking=true conflicts with reasoning_effort=\"none\"",
                        ));
                    }
                }
                Some(_) => return Err(bad("chat_template_kwargs.enable_thinking: not a boolean")),
            }
        }
        Some(_) => return Err(bad("chat_template_kwargs: not an object")),
    }
    response_format(top, &mut turn)?;
    declare_chat_tools(top, &mut turn)?;
    match get(top, "parallel_tool_calls") {
        None | Some(Json::Null | Json::Bool(false)) => {}
        // At most one call is made a reply; the flag is noted, not refused.
        Some(Json::Bool(true)) => opts.ignore("parallel_tool_calls"),
        Some(_) => return Err(bad("parallel_tool_calls: not a boolean")),
    }
    // Only static names reach the header: a known parameter by its own
    // spelling, anything else as `other`. `members` bounded the count.
    for (k, v) in top {
        let k = k.as_str();
        if APPLIED.contains(&k) || matches!(v, Json::Null) {
            continue;
        }
        match IGNORED_KNOWN.iter().find(|n| **n == k) {
            Some(known) => opts.ignore(known),
            None => opts.ignore(IGNORED_OTHER),
        }
    }
    let Some(Json::Array(messages)) = get(top, "messages") else {
        return Err(bad("messages: not an array"));
    };
    if messages.is_empty() {
        return Err(bad("messages: at least one"));
    }
    // Each call's id and name, for the tool messages that answer them.
    let mut calls: HashMap<String, String> = HashMap::new();
    for message in messages {
        let m = members(message, "message")?;
        let role = string(get(m, "role"), "message role")?;
        match role {
            "system" | "developer" | "user" => {
                only(m, &["role", "content", "name"], "message")?;
                let (text, images) = content_text(m, role, &mut turn, cfg.vision)?;
                turn.messages.push(Message {
                    role: if role == "user" { "user" } else { "system" }.to_owned(),
                    content: text.unwrap_or_default(),
                    images,
                    ..Message::default()
                });
            }
            "assistant" => {
                only(
                    m,
                    &[
                        "role",
                        "content",
                        "name",
                        "tool_calls",
                        "reasoning_content",
                        "refusal",
                    ],
                    "assistant message",
                )?;
                let (text, _) = content_text(m, role, &mut turn, false)?;
                let thinking = optional_string(get(m, "reasoning_content"), "reasoning_content")?;
                let tool_calls = assistant_calls(m, &turn, &mut calls)?;
                if text.is_none() && tool_calls.is_empty() {
                    return Err(bad("an assistant message with no content and no calls"));
                }
                turn.messages.push(Message {
                    role: "assistant".to_owned(),
                    content: text.unwrap_or_default(),
                    thinking: thinking.unwrap_or_default().to_owned(),
                    tool_calls,
                    ..Message::default()
                });
            }
            "tool" => {
                only(
                    m,
                    &["role", "content", "tool_call_id", "name"],
                    "tool message",
                )?;
                let id = string(get(m, "tool_call_id"), "tool_call_id")?;
                let Some(name) = calls.get(id) else {
                    return Err(bad(format!(
                        "a tool message for {id:?}, which no assistant call made"
                    )));
                };
                let name = name.clone();
                let (text, _) = content_text(m, role, &mut turn, false)?;
                turn.messages.push(Message {
                    role: "tool".to_owned(),
                    content: text.unwrap_or_default(),
                    tool_name: name,
                    tool_call_id: id.to_owned(),
                    ..Message::default()
                });
            }
            other => return Err(bad(format!("message role {other:?}"))),
        }
    }
    Ok((turn, opts))
}

/// One chat answer's output: chunks as it goes (streaming) or the whole
/// object at the end.
#[derive(Debug)]
pub struct ChatStream {
    id: String,
    model: String,
    created: u64,
    opts: ChatOptions,
    content: String,
    reasoning: String,
    content_logprobs: Vec<TokenLogprob>,
    call: Option<(String, String, String)>,
    finish: Option<(&'static str, Usage)>,
    ended: bool,
}

fn format_logprob_entry(entry: &TokenLogprobEntry) -> String {
    let tok_text = String::from_utf8_lossy(&entry.bytes);
    let lp = if entry.logprob.is_finite() {
        entry.logprob
    } else {
        -9999.0
    };
    let mut bytes_json = String::from("[");
    for (i, &b) in entry.bytes.iter().enumerate() {
        if i > 0 {
            bytes_json.push(',');
        }
        let _ = write!(bytes_json, "{b}");
    }
    bytes_json.push(']');
    format!(
        "{{\"token\":{},\"logprob\":{lp:.6},\"bytes\":{bytes_json}}}",
        q(&tok_text)
    )
}

fn format_token_logprob(lp: &TokenLogprob) -> String {
    let tok_text = String::from_utf8_lossy(&lp.chosen.bytes);
    let score = if lp.chosen.logprob.is_finite() {
        lp.chosen.logprob
    } else {
        -9999.0
    };
    let mut bytes_json = String::from("[");
    for (i, &b) in lp.chosen.bytes.iter().enumerate() {
        if i > 0 {
            bytes_json.push(',');
        }
        let _ = write!(bytes_json, "{b}");
    }
    bytes_json.push(']');
    let mut tops = String::from("[");
    for (i, e) in lp.top.iter().enumerate() {
        if i > 0 {
            tops.push(',');
        }
        tops.push_str(&format_logprob_entry(e));
    }
    tops.push(']');
    format!(
        "{{\"token\":{},\"logprob\":{score:.6},\"bytes\":{bytes_json},\"top_logprobs\":{tops}}}",
        q(&tok_text)
    )
}

fn format_logprobs_object(entries: &[TokenLogprob]) -> String {
    let mut out = String::from("{\"content\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format_token_logprob(e));
    }
    out.push_str("]}");
    out
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn usage_json(u: Usage) -> String {
    format!(
        "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}}}",
        u.input_tokens,
        u.output_tokens,
        u.input_tokens.saturating_add(u.output_tokens),
        u.cached_tokens,
        u.reasoning_tokens
    )
}

impl ChatStream {
    /// An answer `id` from `model`.
    #[must_use]
    pub fn new(id: String, model: &str, opts: ChatOptions) -> Self {
        ChatStream {
            id,
            model: model.to_owned(),
            created: now(),
            opts,
            content: String::new(),
            reasoning: String::new(),
            content_logprobs: Vec::new(),
            call: None,
            finish: None,
            ended: false,
        }
    }

    fn data(out: &mut Vec<u8>, json: &str) {
        out.extend_from_slice(b"data: ");
        out.extend_from_slice(json.as_bytes());
        out.extend_from_slice(b"\n\n");
    }

    fn chunk(&self, delta: &str, finish: Option<&str>, out: &mut Vec<u8>) {
        self.chunk_with_logprobs(delta, &[], finish, out);
    }

    fn chunk_with_logprobs(
        &self,
        delta: &str,
        logprobs: &[TokenLogprob],
        finish: Option<&str>,
        out: &mut Vec<u8>,
    ) {
        if !self.opts.stream {
            return;
        }
        let finish = finish.map_or_else(|| "null".to_owned(), q);
        let lp_json = if self.opts.logprobs && !logprobs.is_empty() {
            format_logprobs_object(logprobs)
        } else {
            "null".to_owned()
        };
        let json = format!(
            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"system_fingerprint\":null,\"choices\":[{{\"index\":0,\"delta\":{delta},\"logprobs\":{lp_json},\"finish_reason\":{finish}}}]}}",
            q(&self.id),
            self.created,
            q(&self.model)
        );
        Self::data(out, &json);
    }

    /// Whether a tool call was sent (nothing may follow it).
    #[must_use]
    pub const fn called(&self) -> bool {
        self.call.is_some()
    }

    /// The opening chunk: the assistant role.
    pub fn start(&mut self, out: &mut Vec<u8>) {
        self.chunk("{\"role\":\"assistant\",\"content\":\"\"}", None, out);
    }

    /// Thinking text, as `delta.reasoning_content`.
    pub fn thinking(&mut self, delta: &str, out: &mut Vec<u8>) {
        if delta.is_empty() || self.called() || self.ended {
            return;
        }
        self.reasoning.push_str(delta);
        self.chunk(
            &format!("{{\"reasoning_content\":{}}}", q(delta)),
            None,
            out,
        );
    }

    /// Answer text, as `delta.content`.
    pub fn text(&mut self, delta: &str, out: &mut Vec<u8>) {
        self.text_with_logprobs(delta, &[], out);
    }

    /// Answer text with zero or more per-token log-probability records
    /// corresponding to the newly released visible bytes (supporting multi-token
    /// UTF-8 assembly and stop-prefix buffering).
    pub fn text_with_logprobs(
        &mut self,
        delta: &str,
        logprobs: &[TokenLogprob],
        out: &mut Vec<u8>,
    ) {
        if delta.is_empty() || self.called() || self.ended {
            return;
        }
        self.content.push_str(delta);
        if self.opts.stream {
            self.chunk_with_logprobs(
                &format!("{{\"content\":{}}}", q(delta)),
                logprobs,
                None,
                out,
            );
        } else if self.opts.logprobs && !logprobs.is_empty() {
            self.content_logprobs.extend_from_slice(logprobs);
        }
    }

    /// The one tool call, whole, as `delta.tool_calls[0]`.
    ///
    /// # Errors
    ///
    /// The reason, for arguments that are not a JSON object or a second
    /// call.
    pub fn call(
        &mut self,
        name: &str,
        arguments: &str,
        ids: &Ids,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        if self.called() || self.ended {
            return Err("a second tool call".to_owned());
        }
        if !arguments_ok(arguments) {
            return Err("the call's arguments are not a JSON object".to_owned());
        }
        let id = ids.id("call");
        self.chunk(
            &format!(
                "{{\"tool_calls\":[{{\"index\":0,\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}}",
                q(&id),
                q(name),
                q(arguments)
            ),
            None,
            out,
        );
        self.call = Some((id, name.to_owned(), arguments.to_owned()));
        Ok(())
    }

    /// The last chunk with its `finish_reason`, the usage chunk when asked
    /// for, and `[DONE]`.
    pub fn finish(&mut self, how: Finish, usage: Usage, out: &mut Vec<u8>) {
        if self.ended {
            return;
        }
        let reason = if self.called() {
            "tool_calls"
        } else if how == Finish::Incomplete {
            "length"
        } else {
            "stop"
        };
        self.chunk("{}", Some(reason), out);
        if self.opts.stream {
            if self.opts.include_usage {
                let json = format!(
                    "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"system_fingerprint\":null,\"choices\":[],\"usage\":{}}}",
                    q(&self.id),
                    self.created,
                    q(&self.model),
                    usage_json(usage)
                );
                Self::data(out, &json);
            }
            Self::data(out, "[DONE]");
        }
        self.finish = Some((reason, usage));
        self.ended = true;
    }

    /// An error ending the stream: an `error` object, then `[DONE]`.
    pub fn error(&mut self, message: &str, out: &mut Vec<u8>) {
        if self.ended {
            return;
        }
        if self.opts.stream {
            Self::data(
                out,
                &format!(
                    "{{\"error\":{{\"message\":{},\"type\":\"server_error\",\"code\":\"server_error\"}}}}",
                    q(message)
                ),
            );
            Self::data(out, "[DONE]");
        }
        self.ended = true;
    }

    /// The whole `chat.completion` object (`stream: false`), once finished.
    #[must_use]
    pub fn whole(&self) -> Option<String> {
        let (reason, usage) = self.finish?;
        let content = if self.content.is_empty() && self.called() {
            "null".to_owned()
        } else {
            q(&self.content)
        };
        let mut message = format!("{{\"role\":\"assistant\",\"content\":{content}");
        if !self.reasoning.is_empty() {
            let _ = write!(message, ",\"reasoning_content\":{}", q(&self.reasoning));
        }
        if let Some((id, name, args)) = &self.call {
            let _ = write!(
                message,
                ",\"tool_calls\":[{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]",
                q(id),
                q(name),
                q(args)
            );
        }
        message.push('}');
        let lp_json = if self.opts.logprobs {
            format_logprobs_object(&self.content_logprobs)
        } else {
            "null".to_owned()
        };
        Some(format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"system_fingerprint\":null,\"choices\":[{{\"index\":0,\"message\":{message},\"logprobs\":{lp_json},\"finish_reason\":{}}}],\"usage\":{}}}",
            q(&self.id),
            self.created,
            q(&self.model),
            q(reason),
            usage_json(usage)
        ))
    }
}
