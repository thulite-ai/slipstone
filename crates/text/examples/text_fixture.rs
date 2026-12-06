//! `text_fixture CASES.json [TOKENIZER_DIR_OR_JSON] [--show]`, `text_fixture --corpus CORPUS.jsonl
//! TOKENIZER_DIR_OR_JSON` and `text_fixture --versions`: the comparison fixture for the text side.
//!
//! For each case in the case file it prints one line, so the same file run through the Go engine's
//! renderer, tokenizer and parser can be compared line by line:
//!
//! * `render NAME prompt=<sha256> bytes=<n> ids=<sha256> count=<n>`: the sha256 of the rendered
//!   prompt's UTF-8 bytes, and of its token ids (Go's `Encode(prompt, false)`) written as
//!   decimal numbers joined by commas with no spaces (`1,2,3`). Without a tokenizer, `ids=-`.
//!   A refusal prints `render NAME error=<sha256> <quoted error>`.
//! * `parse NAME whole=<sha256> scalars=<sha256> tokens=<sha256>`: the parser's result for the
//!   case's `output`, fed whole (then `Add("", true)`), one Unicode scalar per `Add` call, and,
//!   with a tokenizer, as the token ids of `output` decoded one id at a time through the runner's
//!   UTF-8 hold-back buffer. Each result is hashed in this canonical form (strings quoted as
//!   Go's `json.Marshal` with HTML escaping off, arguments as Go's `json.Marshal` of the
//!   ordered map):
//!   `{"content":Q,"thinking":Q,"tool_calls":[{"id":Q,"index":N,"name":Q,"arguments":A}],"error":Q|null}`
//!
//! `--show` after the paths also prints the prompt or the canonical result under each line.
//!
//! `--corpus` reads one JSON string per line and prints, for line N (from 1),
//! `corpus N ids=<sha256> count=<n> text=<sha256>`: the token ids of `Encode(s, false)` as above,
//! and the bytes of `Decode(ids)` (Go's string, which may hold invalid UTF-8). `--versions` prints
//! the Unicode version of the tables this crate was built with.
//!
//! A tokenizer folder is read as Inkling 2's loader reads its model's files
//! (mlxrunner/model/inkling2/model.go:72-89): `tokenizer.json`, with `config.json`,
//! `generation_config.json` (if present) and `tokenizer_config.json`; `special_tokens_map.json` is
//! not passed.
//!
//! A case is `{"name", "kind": "render"|"parse", "messages", "tools", "think", "render_img_tags",
//! "output"}`; `think` absent means no setting, as a request without `think`. `messages`,
//! `tools` and `think` are decoded with the same rules as Ollama's api types.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::indexing_slicing,
    reason = "a command-line fixture: it prints its findings"
)]

use std::fmt::Write as _;
use std::process::ExitCode;

// The engine's SHA-256, shared by path so this example needs no dependency.
#[allow(
    unreachable_pub,
    dead_code,
    reason = "a shared module; this example uses one function"
)]
#[path = "../../engine/src/sha256.rs"]
mod sha256;

use slipstone_text::api::{Message, ThinkValue, Tool, ToolCall};
use slipstone_text::go_json::{self, Json, quote};
use slipstone_text::parsers::Inkling2Parser;
use slipstone_text::renderers::render_with_renderer;
use slipstone_text::tokenizer::{
    Tokenizer, TokenizerConfig, flush_valid_utf8_prefix, go_lossy, load_from_bytes_with_config,
};

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len().saturating_mul(2));
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn sha(bytes: &[u8]) -> String {
    hex(&sha256::sha256(bytes))
}

fn field<'a>(members: &'a [(String, Json)], name: &str) -> Option<&'a Json> {
    members
        .iter()
        .rev()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v)
}

fn load_tokenizer(path: &str) -> Result<Tokenizer, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{path}: {e}"))?;
    let (json_path, dir) = if meta.is_dir() {
        (format!("{path}/tokenizer.json"), Some(path.to_owned()))
    } else {
        (path.to_owned(), None)
    };
    let read = |name: &str| {
        dir.as_ref()
            .and_then(|d| std::fs::read(format!("{d}/{name}")).ok())
            .unwrap_or_default()
    };
    let config = TokenizerConfig {
        tokenizer_config_json: read("tokenizer_config.json"),
        generation_config_json: read("generation_config.json"),
        special_tokens_map_json: Vec::new(),
        config_json: read("config.json"),
    };
    let vocabulary = std::fs::read(&json_path).map_err(|e| format!("{json_path}: {e}"))?;
    load_from_bytes_with_config(&vocabulary, Some(&config)).map_err(|e| format!("{json_path}: {e}"))
}

fn ids_text(ids: &[i32]) -> String {
    let mut s = String::new();
    for (i, id) in ids.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{id}");
    }
    s
}

#[derive(Default)]
struct Parsed {
    content: String,
    thinking: String,
    calls: Vec<ToolCall>,
    error: Option<String>,
}

impl Parsed {
    fn take(&mut self, (content, thinking, calls): (String, String, Vec<ToolCall>)) {
        self.content.push_str(&content);
        self.thinking.push_str(&thinking);
        self.calls.extend(calls);
    }

    /// Feeds one chunk; false once the parser has refused.
    fn add(&mut self, parser: &mut Inkling2Parser, chunk: &str, done: bool) -> bool {
        if self.error.is_some() {
            return false;
        }
        match parser.add(chunk, done) {
            Ok(r) => {
                self.take(r);
                true
            }
            Err((r, e)) => {
                self.take(r);
                self.error = Some(e.0);
                false
            }
        }
    }

    fn canonical(&self) -> String {
        let mut s = format!(
            "{{\"content\":{},\"thinking\":{},\"tool_calls\":[",
            quote(&self.content, false),
            quote(&self.thinking, false)
        );
        for (i, c) in self.calls.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let args = c
                .function
                .arguments
                .marshal_json()
                .unwrap_or_else(|e| format!("<{}>", e.0));
            let _ = write!(
                s,
                "{{\"id\":{},\"index\":{},\"name\":{},\"arguments\":{args}}}",
                quote(&c.id, false),
                c.function.index,
                quote(&c.function.name, false)
            );
        }
        s.push_str("],\"error\":");
        match &self.error {
            Some(e) => s.push_str(&quote(e, false)),
            None => s.push_str("null"),
        }
        s.push('}');
        s
    }
}

struct Case {
    name: String,
    kind: String,
    messages: Vec<Message>,
    tools: Vec<Tool>,
    think: Option<ThinkValue>,
    render_img_tags: bool,
    output: String,
}

fn read_case(doc: &Json) -> Result<Case, String> {
    let Json::Object(m) = doc else {
        return Err("a case is not an object".to_owned());
    };
    let text = |name: &str| match field(m, name) {
        Some(Json::String(s)) => s.clone(),
        _ => String::new(),
    };
    let name = text("name");
    let e = |what: &str, err: go_json::Error| format!("{name}: {what}: {}", err.0);
    let mut messages = Vec::new();
    if let Some(Json::Array(items)) = field(m, "messages") {
        for item in items {
            messages.push(Message::from_json(item).map_err(|err| e("messages", err))?);
        }
    }
    let mut tools = Vec::new();
    if let Some(Json::Array(items)) = field(m, "tools") {
        for item in items {
            tools.push(Tool::from_json(item).map_err(|err| e("tools", err))?);
        }
    }
    let think = match field(m, "think") {
        None => None,
        Some(v) => Some(ThinkValue::from_json(v).map_err(|err| e("think", err))?),
    };
    Ok(Case {
        kind: text("kind"),
        messages,
        tools,
        think,
        render_img_tags: matches!(field(m, "render_img_tags"), Some(Json::Bool(true))),
        output: text("output"),
        name,
    })
}

fn parse_with(case: &Case, chunks: &[String]) -> Parsed {
    let mut parser = Inkling2Parser::default();
    parser.init(&case.tools, case.think.as_ref());
    let mut out = Parsed::default();
    for chunk in chunks {
        if !out.add(&mut parser, chunk, false) {
            return out;
        }
    }
    out.add(&mut parser, "", true);
    out
}

fn parse_by_tokens(case: &Case, tok: &Tokenizer) -> Parsed {
    let mut parser = Inkling2Parser::default();
    parser.init(&case.tools, case.think.as_ref());
    let mut out = Parsed::default();
    let mut pending: Vec<u8> = Vec::new();
    for id in tok.encode(&case.output, false) {
        pending.extend(tok.decode_bytes(&[id]));
        let chunk = flush_valid_utf8_prefix(&mut pending);
        if !chunk.is_empty() && !out.add(&mut parser, &chunk, false) {
            return out;
        }
    }
    // Go's string(bytes) of the remainder, as the other modes convert (one U+FFFD per bad byte).
    let rest = go_lossy(&pending);
    out.add(&mut parser, &rest, true);
    out
}

fn run_case(case: &Case, tok: Option<&Tokenizer>, show: bool) -> Result<(), String> {
    match case.kind.as_str() {
        "render" => {
            match render_with_renderer(
                "inkling2",
                &case.messages,
                &case.tools,
                case.think.as_ref(),
                case.render_img_tags,
            ) {
                Ok(prompt) => {
                    let (ids, count) = tok.map_or(("-".to_owned(), "-".to_owned()), |t| {
                        let ids = t.encode(&prompt, false);
                        (sha(ids_text(&ids).as_bytes()), ids.len().to_string())
                    });
                    println!(
                        "render {} prompt={} bytes={} ids={ids} count={count}",
                        case.name,
                        sha(prompt.as_bytes()),
                        prompt.len()
                    );
                    if show {
                        println!("{prompt}");
                    }
                }
                Err(e) => println!(
                    "render {} error={} {}",
                    case.name,
                    sha(e.0.as_bytes()),
                    quote(&e.0, false)
                ),
            }
            Ok(())
        }
        "parse" => {
            let whole = parse_with(case, std::slice::from_ref(&case.output));
            let scalars: Vec<String> = case.output.chars().map(String::from).collect();
            let by_scalar = parse_with(case, &scalars);
            let by_token = tok.map(|t| parse_by_tokens(case, t));
            println!(
                "parse {} whole={} scalars={} tokens={}",
                case.name,
                sha(whole.canonical().as_bytes()),
                sha(by_scalar.canonical().as_bytes()),
                by_token
                    .as_ref()
                    .map_or_else(|| "-".to_owned(), |p| sha(p.canonical().as_bytes()))
            );
            if show {
                println!("{}", whole.canonical());
                if by_scalar.canonical() != whole.canonical() {
                    println!("scalars: {}", by_scalar.canonical());
                }
                if let Some(p) = by_token.filter(|p| p.canonical() != whole.canonical()) {
                    println!("tokens: {}", p.canonical());
                }
            }
            Ok(())
        }
        other => Err(format!("{}: unknown kind {other:?}", case.name)),
    }
}

fn run_corpus(path: &str, tok: &Tokenizer) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut n = 0usize;
    for line in text.lines() {
        n = n.saturating_add(1);
        let doc = go_json::parse(line);
        let Ok(Json::String(s)) = &doc else {
            return Err(format!("{path}:{n}: not a JSON string"));
        };
        let ids = tok.encode(s, false);
        println!(
            "corpus {n} ids={} count={} text={}",
            sha(ids_text(&ids).as_bytes()),
            ids.len(),
            sha(&tok.decode_bytes(&ids))
        );
    }
    eprintln!("{n} corpus strings");
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "--versions") {
        println!("unicode {}", slipstone_text::tokenizer::UNICODE_VERSION);
        println!("norm {}", slipstone_text::tokenizer::NORM_VERSION);
        return Ok(());
    }
    if args.first().is_some_and(|a| a == "--corpus") {
        let (Some(corpus), Some(tok)) = (args.get(1), args.get(2)) else {
            return Err(
                "usage: text_fixture --corpus CORPUS.jsonl TOKENIZER_DIR_OR_JSON".to_owned(),
            );
        };
        return run_corpus(corpus, &load_tokenizer(tok)?);
    }
    let show = args.iter().any(|a| a == "--show");
    let paths: Vec<&String> = args.iter().filter(|a| *a != "--show").collect();
    let Some(cases_path) = paths.first() else {
        return Err("usage: text_fixture CASES.json [TOKENIZER_DIR_OR_JSON] [--show]".to_owned());
    };
    let tok = match paths.get(1) {
        Some(p) => Some(load_tokenizer(p)?),
        None => None,
    };
    let text = std::fs::read_to_string(cases_path).map_err(|e| format!("{cases_path}: {e}"))?;
    let doc = go_json::parse(&text).map_err(|e| format!("{cases_path}: {}", e.0))?;
    let cases = match &doc {
        Json::Object(m) => match field(m, "cases") {
            Some(Json::Array(items)) => items.clone(),
            _ => return Err(format!("{cases_path}: no \"cases\" array")),
        },
        _ => return Err(format!("{cases_path}: not an object")),
    };
    for item in &cases {
        let case = read_case(item)?;
        run_case(&case, tok.as_ref(), show)?;
    }
    eprintln!("{} cases", cases.len());
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("text_fixture: {e}");
            ExitCode::FAILURE
        }
    }
}
