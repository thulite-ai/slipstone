//! The HTTP server both engines share: one model, one generation at a time,
//! OpenAI-compatible routes over HTTP/1.1 on `std::net` alone.
//!
//! - Listens on `127.0.0.1:<port>` or `[::1]:<port>` (port 1,024 and up,
//!   the address spelled exactly so); any other address is refused before a
//!   socket opens unless the operator passes `--allow-remote`
//!   ([`listen_address`]), and a non-loopback address needs an API key
//!   ([`remote_needs_key`]). With an API key set ([`ServeConfig::api_key`])
//!   every route but `GET /health` wants `Authorization: Bearer <key>`.
//! - Reads one request a connection, `Connection: close`, each connection
//!   on its own thread, at most [`CONNECTIONS_MAX`] at once (past that,
//!   `503` at once): the head first ([`read_head`]: at most
//!   [`HEAD_BYTES_MAX`], within the wall-clock [`HEAD_DEADLINE`]), its
//!   route and key checked before any body byte is read, then a body
//!   framed by one `Content-Length` of at most [`BODY_BYTES_MAX`] within
//!   [`BODY_DEADLINE`] ([`read_body`]); `Transfer-Encoding`, a repeated or
//!   malformed length and a body without a length are refused.
//! - `GET /health` and `GET /v1/models` answer at once, busy or not.
//!   Generation requests are validated before taking the single model lease
//!   or joining the bounded FIFO ([`ServeQueue`]). The model runs on the
//!   caller's thread ([`serve`]), so a CUDA context never leaves it.
//! - `/v1/responses` takes a strict subset of the OpenAI Responses API
//!   ([`parse_turn`]): the alias, `stream: true`, `store: false`, an output
//!   ceiling, messages, function calls and their outputs, replayed
//!   reasoning, tools, a reasoning effort, sampling and stop sequences
//!   ([`sampling_fields`]: handed to the model by [`Model::set_sampling`], the
//!   stops applied to the visible answer by [`StopBuffer`]) and a `text`
//!   format: plain, or a
//!   JSON schema ([`super::schema`]) the answer is decoded under, token by
//!   token, with the reasoning left free. Its answer streams as chunked
//!   server-sent events ([`ChunkedSse`], [`ResponseStream`]):
//!   `response.created`, `response.in_progress`, reasoning items, message
//!   items, at most one function call (last), and `response.completed` (or
//!   `incomplete` at the output ceiling) with the usage and cached tokens.
//! - `/v1/chat/completions` ([`chat`]) maps the Chat Completions request onto
//!   the same turn and answers as `chat.completion.chunk` events or, with
//!   `stream: false`, one `chat.completion` object.
//! - [`check_stream`] checks a whole Responses event stream (framing,
//!   events, sequence numbers, item grammar, the call's exact envelopes and
//!   arguments), for the tests and the live check.
//! - [`PrefixCache`] plans the warm reuse: the tokens the model's global
//!   rows hold, checkpoints at system boundaries and prompt ends, and per request the longest
//!   checkpoint below both the shared prefix and the prompt's end.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    reason = "counters and offsets over buffers this module bounds first (heads, bodies, events)"
)]

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use slipstone_text::api::{
    Message, ThinkBudgetFrame, ThinkSetting, ThinkValue, Tool, ToolCall, ToolCallFunction,
    ToolCallFunctionArguments,
};
use slipstone_text::go_json::{self, Json};
use slipstone_text::parsers::Inkling2Parser;
use slipstone_text::renderers::{Inkling2Renderer, PromptSegment, render_with_renderer};
use slipstone_text::think_budget::{ThinkBudgetConfig, think_budget_config_from};

use crate::ffi::sys;

use super::schema::{AnswerGuide, CompiledSchema};
use super::vision::{DataUrlImage, parse_data_url};
use crate::sampling::{STOP_MAX, SamplingOptions, TokenLogprob, narrow_field};

#[path = "chat.rs"]
pub mod chat;

use chat::{ChatOptions, ChatStream};

/// The lowest port served: the ports below are the system's own
/// (privileged), never a user service's.
pub const MIN_PORT: u16 = 1 << 10;

/// The longest request head read (16 KiB): the server's only headers are a
/// handful of short fields, and the bound keeps an unended head from
/// growing without limit.
pub const HEAD_BYTES_MAX: usize = 16 << 10;

/// The longest request body read (32 MiB): a 262,144-token conversation's
/// text with its JSON escaping (about 4 bytes a token, 1 MiB of tokens) and
/// room to spare.
pub const BODY_BYTES_MAX: usize = 32 << 20;

/// The reasoning efforts a request may name.
pub const EFFORTS: [&str; 6] = ["none", "minimal", "low", "medium", "high", "xhigh"];

/// The top-level `/v1/responses` fields taken.
const REQUEST_FIELDS: [&str; 21] = [
    "model",
    "input",
    "text",
    "reasoning",
    "max_output_tokens",
    "store",
    "previous_response_id",
    "stream",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "include",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "frequency_penalty",
    "presence_penalty",
    "seed",
    "stop",
];

/// Most declared tools.
const TOOLS_MAX: usize = 128;

/// Most input items with tools declared (128 tool-call/output rounds).
const TOOL_INPUT_MAX: usize = 256;

/// Default maximum fraction of `max_output_tokens` spent in thinking before
/// the engine force-closes thinking so at least 25% remains for the visible
/// answer or tool call.
pub const DEFAULT_THINK_MAX_FRACTION: f64 = 0.75;

/// Default server-side thinking-token cap: at most 75% of `max_output_tokens`
/// spent thinking, leaving at least 25% for the visible answer on every limit.
#[must_use]
pub const fn default_think_budget() -> ThinkBudgetConfig {
    ThinkBudgetConfig {
        enabled: true,
        has_fraction: true,
        max_fraction: DEFAULT_THINK_MAX_FRACTION,
        reserve_tokens: 0,
    }
}

/// Resolve the server's thinking-budget configuration from optional CLI flags
/// (`--think-max-fraction`, `--think-reserve-tokens`), falling back to
/// `SLIPSTONE_THINK_MAX_FRACTION` / `SLIPSTONE_THINK_RESERVE_TOKENS`, and finally to
/// [`default_think_budget`]. Passing fraction `"0"` (with no positive reserve)
/// explicitly disables the cap.
///
/// # Errors
///
/// A malformed fraction or reserve value.
pub fn resolve_think_budget(
    cli_fraction: Option<&str>,
    cli_reserve: Option<&str>,
) -> Result<ThinkBudgetConfig, String> {
    let env_fraction = std::env::var("SLIPSTONE_THINK_MAX_FRACTION").ok();
    let env_reserve = std::env::var("SLIPSTONE_THINK_RESERVE_TOKENS").ok();
    let frac = cli_fraction.or(env_fraction.as_deref());
    let res = cli_reserve.or(env_reserve.as_deref());
    if frac.is_none() && res.is_none() {
        return Ok(default_think_budget());
    }
    let frac_s = frac.unwrap_or("").trim();
    let res_s = res.unwrap_or("").trim();
    if !frac_s.is_empty() {
        let parsed = frac_s
            .parse::<f64>()
            .map_err(|e| format!("think-max-fraction {frac_s:?}: {e}"))?;
        if !parsed.is_finite() || parsed < 0.0 || parsed >= 1.0 {
            return Err(format!(
                "think-max-fraction {frac_s:?}: must be 0 (disable) or strictly between 0 and 1"
            ));
        }
    }
    if !res_s.is_empty() {
        let parsed = res_s
            .parse::<i64>()
            .map_err(|e| format!("think-reserve-tokens {res_s:?}: {e}"))?;
        if parsed < 0 {
            return Err(format!(
                "think-reserve-tokens {res_s:?}: must be non-negative"
            ));
        }
    }
    think_budget_config_from(frac_s, res_s).map_err(|e| e.0)
}

/// Nesting a function call's arguments may reach.
const ARGUMENT_DEPTH_MAX: usize = 32;

/// Seconds a write may stall before the client counts as gone.
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);

// ---- the listen address ----

/// The listen address `text` names, when it is a loopback address spelled
/// exactly (`127.0.0.1:<port>` or `[::1]:<port>`) with a port of
/// [`MIN_PORT`] or more.
///
/// # Errors
///
/// The reason, for any other text: a name (`localhost`), an unspecified or
/// routable address, another spelling of a loopback address, a low port.
pub fn loopback_listen(text: &str) -> Result<SocketAddr, String> {
    let addr: SocketAddr = text
        .parse()
        .map_err(|_| format!("--listen {text:?}: not an address and port"))?;
    let loopback = match addr.ip() {
        IpAddr::V4(ip) => ip == Ipv4Addr::LOCALHOST,
        IpAddr::V6(ip) => ip == Ipv6Addr::LOCALHOST,
    };
    if !loopback {
        return Err(format!(
            "--listen {text:?}: only 127.0.0.1 or [::1] (this server is loopback only)"
        ));
    }
    if addr.to_string() != text {
        return Err(format!("--listen {text:?}: spell it {addr}"));
    }
    if addr.port() < MIN_PORT {
        return Err(format!("--listen {text:?}: a port of {MIN_PORT} or more"));
    }
    Ok(addr)
}

/// The listen address `text` names. Without `allow_remote` it must be a
/// loopback address ([`loopback_listen`]); with it, any IP address spelled
/// exactly (`0.0.0.0:8080`, `192.168.1.5:8080`, `[::]:8080`) with a port of
/// [`MIN_PORT`] or more. A host name is never taken: the operator names the
/// interface.
///
/// # Errors
///
/// The reason, for text that is not such an address.
pub fn listen_address(text: &str, allow_remote: bool) -> Result<SocketAddr, String> {
    if !allow_remote {
        return loopback_listen(text)
            .map_err(|e| format!("{e}; pass --allow-remote to listen on another address"));
    }
    let addr: SocketAddr = text
        .parse()
        .map_err(|_| format!("--bind {text:?}: not an IP address and port"))?;
    if addr.to_string() != text {
        return Err(format!("--bind {text:?}: spell it {addr}"));
    }
    if addr.port() < MIN_PORT {
        return Err(format!("--bind {text:?}: a port of {MIN_PORT} or more"));
    }
    Ok(addr)
}

/// Shortest `--api-key`, bytes.
pub const API_KEY_MIN_BYTES: usize = 16;

/// Longest `--api-key`, bytes.
pub const API_KEY_BYTES_MAX: usize = 512;

/// `text` as the server's bearer key: [`API_KEY_MIN_BYTES`] to
/// [`API_KEY_BYTES_MAX`] bytes of printable ASCII without spaces, which is
/// what an `Authorization: Bearer` header can carry unchanged.
///
/// # Errors
///
/// The reason, for a short, long or unprintable key.
pub fn api_key(text: &str) -> Result<String, String> {
    if text.len() < API_KEY_MIN_BYTES || text.len() > API_KEY_BYTES_MAX {
        return Err(format!(
            "--api-key: {API_KEY_MIN_BYTES} to {API_KEY_BYTES_MAX} bytes"
        ));
    }
    if !text.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("--api-key: printable ASCII without spaces".to_owned());
    }
    Ok(text.to_owned())
}

/// The environment variable a server takes its key from when the command
/// line names none.
pub const API_KEY_ENV: &str = "SLIPSTONE_API_KEY";

/// The server's key: `flag` (an `--api-key` already checked by
/// [`api_key`]) when given, else `env` ([`API_KEY_ENV`]'s value, `None`
/// when unset). A set variable must hold a valid key even when the flag
/// wins: an empty or non-Unicode value is refused, never read as unset.
///
/// # Errors
///
/// The reason, for a set variable that is empty, not Unicode or not a key
/// [`api_key`] takes.
pub fn resolve_api_key(
    flag: Option<String>,
    env: Option<&std::ffi::OsStr>,
) -> Result<Option<String>, String> {
    let from_env = match env {
        None => None,
        Some(v) => {
            let text = v
                .to_str()
                .ok_or_else(|| format!("{API_KEY_ENV}: not Unicode"))?;
            if text.is_empty() {
                return Err(format!(
                    "{API_KEY_ENV} is set but empty; unset it or give a key"
                ));
            }
            Some(api_key(text).map_err(|e| e.replacen("--api-key", API_KEY_ENV, 1))?)
        }
    };
    Ok(flag.or(from_env))
}

/// Whether a server may listen on `addr` with `key`: a loopback address
/// always, any other address only with a key (`--allow-remote` alone
/// would hand the model to anyone who can reach the port).
///
/// # Errors
///
/// The reason, for a non-loopback address without a key.
pub fn remote_needs_key(addr: SocketAddr, key: Option<&str>) -> Result<(), String> {
    if addr.ip().is_loopback() || key.is_some() {
        Ok(())
    } else {
        Err(format!(
            "--bind {addr}: a non-loopback address needs --api-key or {API_KEY_ENV}"
        ))
    }
}

// ---- HTTP ----

/// A refused request: its status and a short reason (sent as the error's
/// message).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpError {
    /// The status sent.
    pub status: u16,
    /// The error's code.
    pub code: &'static str,
    /// The reason.
    pub message: String,
}

fn http_err(status: u16, code: &'static str, message: impl Into<String>) -> HttpError {
    HttpError {
        status,
        code,
        message: message.into(),
    }
}

/// Maximum allowed TTFT timing-channel floor (`--prefix-timing-floor-ms`, 60 seconds).
pub const MAX_PREFIX_TIMING_FLOOR_MS: u64 = 60_000;

/// Per-request prefix-cache isolation and reuse policy parsed from
/// `X-Slipstone-Cache-Policy` (`SafeKV` / `CachePrune` / `PromptPeek` defense).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CachePolicy {
    /// Strict per-scope isolation (`X-Slipstone-Scope`, default).
    #[default]
    Private,
    /// Opt-in public system-prompt-only prefix cache tier (requires server
    /// `--public-system-cache`); never caches or reuses user/tool/assistant turns.
    PublicSystemOnly,
    /// Never read from or write to RAM/disk prefix caches or live device KV/GDN
    /// state; always prefills from scratch and clears residual state afterward.
    Bypass,
}

impl CachePolicy {
    /// Parse the trimmed ASCII header value of `X-Slipstone-Cache-Policy`.
    #[must_use]
    pub fn parse_header(raw: &str) -> Option<Self> {
        if raw.eq_ignore_ascii_case("private") {
            Some(Self::Private)
        } else if raw.eq_ignore_ascii_case("public-system-only") {
            Some(Self::PublicSystemOnly)
        } else if raw.eq_ignore_ascii_case("bypass") {
            Some(Self::Bypass)
        } else {
            None
        }
    }

    /// Canonical lowercase header value for proxy forwarding and telemetry.
    #[must_use]
    pub const fn as_header_str(self) -> &'static str {
        match self {
            Self::Private => "private",
            Self::PublicSystemOnly => "public-system-only",
            Self::Bypass => "bypass",
        }
    }
}

/// Domain-separated 32-byte scope digest for the opt-in `public-system-only`
/// prefix cache tier (`SHA-256("SLIPSNP1-PUBLIC-SYSTEM-V1\0")`).
#[must_use]
pub fn public_system_scope_digest() -> [u8; 32] {
    crate::sha256::sha256(b"SLIPSNP1-PUBLIC-SYSTEM-V1\0")
}

/// Fold `deterministic` (`SamePath` single-token execution) into a 32-byte
/// scope digest so deterministic snapshots never cross-hydrate non-deterministic
/// wide-prefill snapshots (and vice versa). When `deterministic == false`,
/// returns `scope_digest` unchanged for full backward compatibility.
#[must_use]
pub fn effective_execution_scope(scope_digest: [u8; 32], deterministic: bool) -> [u8; 32] {
    if !deterministic {
        return scope_digest;
    }
    let mut h = crate::sha256::Sha256::new();
    h.update(b"SLIPSNP1-DET-SAMEPATH-V1\0");
    h.update(&scope_digest);
    h.finalize()
}

/// One request's head, body, and parsed slipstone headers.
#[derive(Clone, PartialEq, Eq)]
pub struct Request {
    /// The method (`GET`, `POST`, ...).
    pub method: String,
    /// The request target, as sent.
    pub target: String,
    /// The body (empty without one).
    pub body: Vec<u8>,
    /// The `Authorization` field's value, if sent (redacted in `Debug`).
    pub authorization: Option<String>,
    /// Opaque 32-byte isolation scope digest parsed from `X-Slipstone-Scope`
    /// (`[0; 32]` when absent).
    pub scope_digest: [u8; 32],
    /// Prefix-cache isolation policy parsed from `X-Slipstone-Cache-Policy`.
    pub cache_policy: CachePolicy,
    /// Optional hot-swap `LoRA` adapter name or 64-hex digest parsed from
    /// `X-Slipstone-Adapter`.
    pub adapter: Option<String>,
    /// The `PAYMENT-SIGNATURE` header value, if sent (used only when
    /// [`ServeConfig::x402`] is enabled; redacted in `Debug`).
    pub payment_signature: Option<String>,
}

impl std::fmt::Debug for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Request")
            .field("method", &self.method)
            .field("target", &self.target)
            .field("body_len", &self.body.len())
            .field(
                "authorization",
                &self.authorization.as_ref().map(|_| "<redacted>"),
            )
            .field("scope_digest", &self.scope_digest)
            .field("cache_policy", &self.cache_policy)
            .field("adapter", &self.adapter)
            .field(
                "payment_signature",
                &self.payment_signature.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

/// One request's head, read and checked before any byte of its body is
/// waited for or kept: a server routes and authenticates on it first
/// ([`read_head`], then [`read_body`]).
#[derive(Clone, PartialEq, Eq)]
pub struct RequestHead {
    /// The method (`GET`, `POST`, ...).
    pub method: String,
    /// The request target, as sent.
    pub target: String,
    /// The `Authorization` field's value, if sent (redacted in `Debug`).
    pub authorization: Option<String>,
    /// Opaque 32-byte isolation scope digest parsed from `X-Slipstone-Scope`
    /// (`[0; 32]` when absent).
    pub scope_digest: [u8; 32],
    /// Prefix-cache isolation policy parsed from `X-Slipstone-Cache-Policy`.
    pub cache_policy: CachePolicy,
    /// Optional hot-swap `LoRA` adapter name or 64-hex digest parsed from
    /// `X-Slipstone-Adapter`.
    pub adapter: Option<String>,
    /// The `PAYMENT-SIGNATURE` header value, if sent (redacted in `Debug`).
    pub payment_signature: Option<String>,
    /// The body's length (`Content-Length`, 0 without one), at most
    /// [`BODY_BYTES_MAX`].
    pub content_length: usize,
    /// Body bytes that arrived with the head (at most `content_length`).
    early: Vec<u8>,
}

impl std::fmt::Debug for RequestHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestHead")
            .field("method", &self.method)
            .field("target", &self.target)
            .field(
                "authorization",
                &self.authorization.as_ref().map(|_| "<redacted>"),
            )
            .field("scope_digest", &self.scope_digest)
            .field("cache_policy", &self.cache_policy)
            .field("adapter", &self.adapter)
            .field(
                "payment_signature",
                &self.payment_signature.as_ref().map(|_| "<redacted>"),
            )
            .field("content_length", &self.content_length)
            .finish_non_exhaustive()
    }
}

impl RequestHead {
    /// The target's path, its query string aside.
    #[must_use]
    pub fn path(&self) -> &str {
        self.target.split('?').next().unwrap_or_default()
    }
}

fn token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)
}

/// Wall-clock bound on a request head, from the connection's accept to its
/// blank line. It is one deadline, not a wait per read: a client that
/// trickles a byte at a time is cut off when it passes.
pub const HEAD_DEADLINE: Duration = Duration::from_secs(10);

/// Wall-clock bound on a request body, from the end of its head (read only
/// once the head's route and key passed).
pub const BODY_DEADLINE: Duration = Duration::from_secs(120);

/// Most connections a server reads and answers at once. A connection past
/// it is answered `503` and closed at once, without a byte of it read.
pub const CONNECTIONS_MAX: usize = 64;

/// Most concurrent pre-head / unauthenticated connections one peer IP may hold
/// simultaneously, strictly below [`CONNECTIONS_MAX`] so one peer cannot starve
/// the global connection pool before authentication.
pub const PRE_AUTH_PER_PEER_MAX: usize = 8;

/// Shorter wall-clock head deadline used when the server enforces an API key,
/// limiting how long an unauthenticated peer can hold a pre-auth slot.
pub const PRE_AUTH_HEAD_DEADLINE: Duration = Duration::from_secs(5);

/// Maximum failed bearer-key attempts from one peer IP within [`AUTH_FAIL_WINDOW`]
/// before further attempts from that peer receive `429 rate_limited`.
pub const AUTH_FAIL_MAX: u32 = 8;

/// Fixed window duration for per-peer failed-auth rate limiting.
pub const AUTH_FAIL_WINDOW: Duration = Duration::from_secs(60);

/// Maximum peer entries retained in the auth failure table to bound memory.
const AUTH_PEERS_MAX: usize = 4_096;

/// Maximum JSON values allowed in a single HTTP API request body or argument
/// payload, preventing multi-gigabyte tree expansion from dense arrays.
pub const REQUEST_JSON_NODES_MAX: usize = 131_072;

/// Maximum concurrent JSON request body parses across all connections.
pub const CONCURRENT_BODY_PARSES_MAX: usize = 8;

/// A stream read under one wall-clock deadline ([`HEAD_DEADLINE`],
/// [`BODY_DEADLINE`]): each read waits at most the time left, so the whole
/// read ends by `until` however the bytes are spaced.
#[derive(Debug)]
pub struct Deadline<'s> {
    stream: &'s TcpStream,
    until: Instant,
    queue: Option<&'s ServeQueue>,
}

impl<'s> Deadline<'s> {
    /// Reads of `stream` that end within `within` from now.
    #[must_use]
    pub fn new(stream: &'s TcpStream, within: Duration) -> Self {
        Deadline {
            stream,
            until: Instant::now() + within,
            queue: None,
        }
    }

    /// End a pending read when the server shuts down.
    #[must_use]
    pub fn while_serving(mut self, queue: &'s ServeQueue) -> Self {
        self.queue = Some(queue);
        self
    }
}

impl Read for Deadline<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            if self.queue.is_some_and(ServeQueue::is_shutting_down) {
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "the server is shutting down",
                ));
            }
            let left = self.until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "the request's deadline passed",
                ));
            }
            let wait = if self.queue.is_some() {
                left.min(QUEUE_POLL)
            } else {
                left
            };
            self.stream.set_read_timeout(Some(wait))?;
            let mut stream = self.stream;
            match stream.read(buf) {
                Err(e)
                    if self.queue.is_some()
                        && matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) => {}
                result => return result,
            }
        }
    }
}

/// One of a server's [`CONNECTIONS_MAX`] connection places, given back
/// when dropped.
#[derive(Debug)]
pub struct ConnectionSlot(Arc<AtomicUsize>);

impl ConnectionSlot {
    /// A place, when fewer than `max` of `active` are taken.
    #[must_use]
    pub fn take(active: &Arc<AtomicUsize>, max: usize) -> Option<ConnectionSlot> {
        let mut n = active.load(Ordering::Acquire);
        loop {
            if n >= max {
                return None;
            }
            match active.compare_exchange_weak(
                n,
                n.saturating_add(1),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(ConnectionSlot(Arc::clone(active))),
                Err(now) => n = now,
            }
        }
    }
}

impl Drop for ConnectionSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Canonicalize a peer address for per-peer connection and auth-failure
/// accounting: unmap IPv4-mapped IPv6 (`::ffff:a.b.c.d`) to IPv4, preserve
/// IPv6 loopback (`::1`), and bucket non-loopback IPv6 peers by their `/64`
/// network prefix so rotating host addresses inside one `/64` cannot bypass
/// per-peer limits.
#[must_use]
pub fn peer_bucket(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(v4) => IpAddr::V4(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                IpAddr::V4(v4)
            } else if v6.is_loopback() {
                IpAddr::V6(v6)
            } else {
                let [a, b, c, d, ..] = v6.segments();
                IpAddr::V6(Ipv6Addr::new(a, b, c, d, 0, 0, 0, 0))
            }
        }
    }
}

type PeerCounts = Arc<Mutex<HashMap<IpAddr, usize>>>;

/// One peer's pre-head / unauthenticated connection slot, returned as soon as
/// the request head is read and authenticated (or when the connection ends).
/// Loopback peers are exempt from per-peer pre-auth capping and carry `None`.
#[derive(Debug)]
pub struct PreAuthSlot(Option<(IpAddr, PeerCounts)>);

impl Drop for PreAuthSlot {
    fn drop(&mut self) {
        let Some((peer, counts)) = self.0.take() else {
            return;
        };
        let mut map = counts.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(n) = map.get_mut(&peer) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                map.remove(&peer);
            }
        }
    }
}

/// Shared connection, per-peer pre-auth, and failed-auth rate limiter used by
/// both the main wire ([`serve`]) and the Metal vision front.
#[derive(Debug, Default)]
pub struct ConnectionGate {
    active: Arc<AtomicUsize>,
    pre_auth: PeerCounts,
    auth_fails: Mutex<HashMap<IpAddr, (u32, Instant)>>,
}

impl ConnectionGate {
    /// Create a fresh connection and auth gate.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Take a global [`ConnectionSlot`] and a per-peer [`PreAuthSlot`].
    /// Returns `None` when the global pool ([`CONNECTIONS_MAX`]) is full or a
    /// non-loopback `peer` bucket already holds [`PRE_AUTH_PER_PEER_MAX`]
    /// pre-head connections. Loopback peers (`127.0.0.0/8`, `::1`,
    /// `::ffff:127.0.0.0/8`) share the full global pool without a per-peer cap.
    #[must_use]
    pub fn take(&self, peer: IpAddr) -> Option<(ConnectionSlot, PreAuthSlot)> {
        let conn = ConnectionSlot::take(&self.active, CONNECTIONS_MAX)?;
        let bucket = peer_bucket(peer);
        if bucket.is_loopback() {
            return Some((conn, PreAuthSlot(None)));
        }
        let mut map = self.pre_auth.lock().unwrap_or_else(PoisonError::into_inner);
        let entry = map.entry(bucket).or_insert(0);
        if *entry >= PRE_AUTH_PER_PEER_MAX {
            drop(map);
            drop(conn);
            return None;
        }
        *entry = entry.saturating_add(1);
        drop(map);
        Some((
            conn,
            PreAuthSlot(Some((bucket, Arc::clone(&self.pre_auth)))),
        ))
    }

    /// Head read deadline for this server (`PRE_AUTH_HEAD_DEADLINE` when an API
    /// key is configured, else `HEAD_DEADLINE`).
    #[must_use]
    pub const fn head_deadline(key: Option<&str>) -> Duration {
        if key.is_some() {
            PRE_AUTH_HEAD_DEADLINE
        } else {
            HEAD_DEADLINE
        }
    }

    /// Check bearer authorization for `peer`, enforcing per-peer rate limiting
    /// on repeated failed attempts without ever locking out a valid key.
    ///
    /// # Errors
    ///
    /// `429 rate_limited` on a wrong or missing key once `peer`'s bucket has
    /// already recorded [`AUTH_FAIL_MAX`] failed attempts inside
    /// [`AUTH_FAIL_WINDOW`]; `401 invalid_api_key` on earlier wrong or missing
    /// keys.
    pub fn check_auth(
        &self,
        peer: IpAddr,
        key: Option<&str>,
        path: &str,
        sent: Option<&str>,
    ) -> Result<(), HttpError> {
        if key.is_none() || path == "/health" {
            return Ok(());
        }
        let bucket = peer_bucket(peer);
        match authorized(key, path, sent) {
            Ok(()) => {
                let mut fails = self
                    .auth_fails
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                fails.remove(&bucket);
                Ok(())
            }
            Err(e) => {
                let now = Instant::now();
                let mut fails = self
                    .auth_fails
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if fails.len() >= AUTH_PEERS_MAX && !fails.contains_key(&bucket) {
                    fails.retain(|_, &mut (_, since)| {
                        now.saturating_duration_since(since) < AUTH_FAIL_WINDOW
                    });
                    if fails.len() >= AUTH_PEERS_MAX
                        && let Some((&oldest, _)) = fails.iter().min_by_key(|(_, (_, t))| *t)
                    {
                        fails.remove(&oldest);
                    }
                }
                let entry = fails.entry(bucket).or_insert((0, now));
                if now.saturating_duration_since(entry.1) >= AUTH_FAIL_WINDOW {
                    *entry = (1, now);
                    return Err(e);
                }
                let prior = entry.0;
                entry.0 = entry.0.saturating_add(1);
                if prior >= AUTH_FAIL_MAX {
                    Err(http_err(
                        429,
                        "rate_limited",
                        "too many failed authentication attempts; try again later",
                    ))
                } else {
                    Err(e)
                }
            }
        }
    }
}

/// Bounds concurrent JSON request body parses to [`CONCURRENT_BODY_PARSES_MAX`].
#[derive(Debug)]
pub struct ParseGate {
    active: Mutex<usize>,
    ready: Condvar,
    max: usize,
}

/// A permit to parse one HTTP request body; released when dropped.
#[derive(Debug)]
pub struct ParsePermit<'a>(&'a ParseGate);

impl Drop for ParsePermit<'_> {
    fn drop(&mut self) {
        let mut active = self.0.active.lock().unwrap_or_else(PoisonError::into_inner);
        *active = active.saturating_sub(1);
        self.0.ready.notify_one();
    }
}

impl Default for ParseGate {
    fn default() -> Self {
        Self::new(CONCURRENT_BODY_PARSES_MAX)
    }
}

impl ParseGate {
    /// Create a parse concurrency gate with capacity `max`.
    #[must_use]
    pub fn new(max: usize) -> Self {
        Self {
            active: Mutex::new(0),
            ready: Condvar::new(),
            max: max.max(1),
        }
    }

    /// Wait until a parse slot is available, returning `None` if `queue` begins
    /// shutting down while waiting.
    #[must_use]
    pub fn acquire(&self, queue: &ServeQueue) -> Option<ParsePermit<'_>> {
        let mut active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        while *active >= self.max {
            if queue.is_shutting_down() {
                return None;
            }
            let (guard, _) = self
                .ready
                .wait_timeout(active, QUEUE_POLL)
                .unwrap_or_else(PoisonError::into_inner);
            active = guard;
        }
        *active += 1;
        Some(ParsePermit(self))
    }
}

/// Maximum concurrent in-flight `x402` facilitator `/verify` calls so slow
/// verification probes can never exhaust all connection slots and starve
/// operational routes (`/health`, `/v1/models`, `/v1/stats`).
const CONCURRENT_X402_VERIFIES_MAX: usize = 16;

/// Non-blocking concurrency cap for outbound `x402` `/verify` calls.
#[derive(Debug)]
struct VerifyGate {
    active: AtomicUsize,
    max: usize,
}

#[derive(Debug)]
struct VerifyPermit<'a>(&'a VerifyGate);

impl Drop for VerifyPermit<'_> {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::AcqRel);
    }
}

impl VerifyGate {
    const fn new(max: usize) -> Self {
        Self {
            active: AtomicUsize::new(0),
            max,
        }
    }

    fn try_acquire(&self) -> Option<VerifyPermit<'_>> {
        let mut cur = self.active.load(Ordering::Acquire);
        loop {
            if cur >= self.max {
                return None;
            }
            match self.active.compare_exchange_weak(
                cur,
                cur.saturating_add(1),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(VerifyPermit(self)),
                Err(next) => cur = next,
            }
        }
    }
}

/// Answer a connection that found every place taken: `503` with a short
/// write wait, nothing read.
pub fn answer_overloaded(mut stream: TcpStream) {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
    let e = http_err(503, "overloaded", "too many connections; try again");
    let _ = write_json(&mut stream, e.status, &error_json(&e));
    let _ = stream.shutdown(Shutdown::Both);
}

/// Read one request from `r`: [`read_head`], then [`read_body`].
///
/// # Errors
///
/// As [`read_head`] and [`read_body`].
pub fn read_request<R: Read>(r: &mut R) -> Result<Request, HttpError> {
    let head = read_head(r)?;
    read_body(r, head)
}

/// Read one request head from `r`: the bytes through its blank line (at
/// most [`HEAD_BYTES_MAX`]), the request line `METHOD SP TARGET SP
/// HTTP/1.1`, the fields (token names, no folded lines) and the framing.
/// No body byte is waited for; any that came with the head are kept for
/// [`read_body`].
///
/// # Errors
///
/// `400` for a malformed head, a repeated or malformed `Content-Length`, a
/// `Transfer-Encoding` or a body on a `GET`; `411` for a `POST` with no
/// length; `413` for a body past [`BODY_BYTES_MAX`]; `431` for a head past
/// its bound; `505` for another HTTP version; `408` for a connection that
/// ends or stalls first.
#[allow(
    clippy::too_many_lines,
    reason = "one pass over the head, a check a header"
)]
pub fn read_head<R: Read>(r: &mut R) -> Result<RequestHead, HttpError> {
    let mut buf: Vec<u8> = Vec::with_capacity(2048);
    let mut chunk = [0_u8; 2048];
    let head_end = loop {
        if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break at;
        }
        if buf.len() >= HEAD_BYTES_MAX {
            return Err(http_err(
                431,
                "head_too_large",
                "the request head is too long",
            ));
        }
        let room = (HEAD_BYTES_MAX + 4 - buf.len()).min(chunk.len());
        let n = r
            .read(chunk.get_mut(..room).unwrap_or_default())
            .map_err(|_| http_err(408, "timeout", "the request did not arrive"))?;
        if n == 0 {
            return Err(http_err(408, "timeout", "the connection ended in the head"));
        }
        buf.extend_from_slice(chunk.get(..n).unwrap_or_default());
    };
    if head_end + 4 > HEAD_BYTES_MAX {
        return Err(http_err(
            431,
            "head_too_large",
            "the request head is too long",
        ));
    }
    let head = core::str::from_utf8(buf.get(..head_end).unwrap_or_default())
        .map_err(|_| http_err(400, "bad_head", "the head is not UTF-8"))?;
    let mut lines = head.split("\r\n");
    let line = lines.next().unwrap_or_default();
    let mut parts = line.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(http_err(400, "bad_head", "a malformed request line"));
    };
    if method.is_empty() || !method.bytes().all(token_byte) || !target.starts_with('/') {
        return Err(http_err(400, "bad_head", "a malformed request line"));
    }
    if version != "HTTP/1.1" {
        return Err(http_err(505, "http_version", "only HTTP/1.1"));
    }
    let mut length: Option<usize> = None;
    let mut authorization: Option<String> = None;
    let mut scope_digest: Option<[u8; 32]> = None;
    let mut cache_policy: Option<CachePolicy> = None;
    let mut adapter: Option<String> = None;
    let mut payment_signature: Option<String> = None;
    for field in lines {
        let Some((name, value)) = field.split_once(':') else {
            return Err(http_err(400, "bad_head", "a field with no colon"));
        };
        if name.is_empty() || !name.bytes().all(token_byte) {
            return Err(http_err(400, "bad_head", "a malformed field name"));
        }
        if value.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            return Err(http_err(400, "bad_head", "a malformed field value"));
        }
        let value = value.trim_matches([' ', '\t']);
        if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(http_err(400, "framing", "Transfer-Encoding is refused"));
        }
        if name.eq_ignore_ascii_case("authorization") {
            if authorization.is_some() {
                return Err(http_err(400, "bad_head", "a repeated Authorization"));
            }
            authorization = Some(value.to_owned());
        }
        if name.eq_ignore_ascii_case("x-slipstone-scope") {
            if scope_digest.is_some() {
                return Err(http_err(400, "bad_head", "a repeated X-Slipstone-Scope"));
            }
            let parsed = crate::snapshot::parse_hex_32(value).ok_or_else(|| {
                http_err(
                    400,
                    "bad_head",
                    "X-Slipstone-Scope must be 64 hexadecimal characters",
                )
            })?;
            scope_digest = Some(parsed);
        }
        if name.eq_ignore_ascii_case("x-slipstone-cache-policy") {
            if cache_policy.is_some() {
                return Err(http_err(
                    400,
                    "bad_head",
                    "a repeated X-Slipstone-Cache-Policy",
                ));
            }
            let parsed = CachePolicy::parse_header(value).ok_or_else(|| {
                http_err(
                    400,
                    "bad_head",
                    "X-Slipstone-Cache-Policy must be private, public-system-only, or bypass",
                )
            })?;
            cache_policy = Some(parsed);
        }
        if name.eq_ignore_ascii_case("x-slipstone-adapter") {
            if adapter.is_some() {
                return Err(http_err(400, "bad_head", "a repeated X-Slipstone-Adapter"));
            }
            if !crate::lora::validate_adapter_selector(value) {
                return Err(http_err(
                    400,
                    "bad_head",
                    "X-Slipstone-Adapter must be 1..=128 safe ASCII characters ([A-Za-z0-9._-], no ..)",
                ));
            }
            adapter = Some(value.to_owned());
        }
        if name.eq_ignore_ascii_case(crate::x402::HEADER_PAYMENT_SIGNATURE) {
            if payment_signature.is_some() {
                return Err(http_err(400, "bad_head", "a repeated PAYMENT-SIGNATURE"));
            }
            payment_signature = Some(value.to_owned());
        }
        if name.eq_ignore_ascii_case("content-length") {
            if length.is_some() {
                return Err(http_err(400, "framing", "a repeated Content-Length"));
            }
            if value.is_empty() || value.len() > 12 || !value.bytes().all(|b| b.is_ascii_digit()) {
                return Err(http_err(400, "framing", "a malformed Content-Length"));
            }
            let n: usize = value
                .parse()
                .map_err(|_| http_err(400, "framing", "a malformed Content-Length"))?;
            length = Some(n);
        }
    }
    let n = match (method, length) {
        ("POST", None) => return Err(http_err(411, "length_required", "a body needs its length")),
        (_, Some(n)) if n > BODY_BYTES_MAX => {
            return Err(http_err(413, "body_too_large", "the body is too long"));
        }
        ("GET", Some(n)) if n > 0 => return Err(http_err(400, "framing", "a GET with a body")),
        (_, n) => n.unwrap_or(0),
    };
    let mut early: Vec<u8> = buf.get(head_end + 4..).unwrap_or_default().to_vec();
    early.truncate(n);
    Ok(RequestHead {
        method: method.to_owned(),
        target: target.to_owned(),
        authorization,
        scope_digest: scope_digest.unwrap_or([0_u8; 32]),
        cache_policy: cache_policy.unwrap_or(CachePolicy::Private),
        adapter,
        payment_signature,
        content_length: n,
        early,
    })
}

/// Read the rest of `head`'s body from `r`: exactly its `Content-Length`
/// bytes, the buffer growing only as bytes arrive (nothing is reserved
/// for a length merely declared).
///
/// # Errors
///
/// `408` for a connection that ends or stalls before the last byte.
pub fn read_body<R: Read>(r: &mut R, head: RequestHead) -> Result<Request, HttpError> {
    let RequestHead {
        method,
        target,
        authorization,
        scope_digest,
        cache_policy,
        adapter,
        payment_signature,
        content_length: n,
        early: mut body,
    } = head;
    if body.len() < n {
        let mut rest = r.take((n - body.len()) as u64);
        rest.read_to_end(&mut body)
            .map_err(|_| http_err(408, "timeout", "the body did not arrive"))?;
        if body.len() < n {
            return Err(http_err(408, "timeout", "the connection ended in the body"));
        }
    }
    Ok(Request {
        method,
        target,
        body,
        authorization,
        scope_digest,
        cache_policy,
        adapter,
        payment_signature,
    })
}

const fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        402 => "Payment Required",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Content Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Error",
    }
}

/// Longest set of extra header lines a writer sends (16 KiB, matching
/// [`HEAD_BYTES_MAX`] so base64 `PAYMENT-REQUIRED` / `PAYMENT-RESPONSE` and
/// `X-Slipstone-Usage` headers fit with room to spare).
const EXTRA_HEAD_BYTES_MAX: usize = 16 << 10;

/// Whether `extra` is header lines a response head may carry: empty, or
/// at most [`EXTRA_HEAD_BYTES_MAX`] bytes of `Name: value` lines each
/// ending in CRLF, the name an HTTP token and the value visible ASCII,
/// space and tab only (no CR, LF, NUL or other control byte). A writer
/// handed anything else sends no extra lines at all.
#[must_use]
pub fn header_lines_ok(extra: &str) -> bool {
    if extra.is_empty() {
        return true;
    }
    if extra.len() > EXTRA_HEAD_BYTES_MAX {
        return false;
    }
    let Some(body) = extra.strip_suffix("\r\n") else {
        return false;
    };
    body.split("\r\n").all(|line| {
        let Some((name, value)) = line.split_once(": ") else {
            return false;
        };
        !name.is_empty()
            && name.bytes().all(token_byte)
            && value.bytes().all(|b| b == b' ' || b.is_ascii_graphic())
    })
}

/// Write a whole JSON answer: the status, `Content-Type`,
/// `Content-Length`, `Connection: close`, then `body`.
///
/// # Errors
///
/// As the writes.
pub fn write_json<W: Write>(w: &mut W, status: u16, body: &str) -> io::Result<()> {
    write_json_with(w, status, body, "")
}

/// [`write_json`] with `extra` header lines (each ending in CRLF) after the
/// standard ones.
///
/// # Errors
///
/// As the writes.
pub fn write_json_with<W: Write>(
    w: &mut W,
    status: u16,
    body: &str,
    extra: &str,
) -> io::Result<()> {
    let extra = if header_lines_ok(extra) { extra } else { "" };
    let auth = if status == 401 {
        "WWW-Authenticate: Bearer\r\n"
    } else {
        ""
    };
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nCache-Control: no-store\r\n{auth}{extra}Connection: close\r\n\r\n",
        reason(status),
        body.len()
    );
    w.write_all(head.as_bytes())?;
    w.write_all(body.as_bytes())?;
    w.flush()
}

/// An error answer's JSON (`{"error":{"message","type","code"}}`).
#[must_use]
pub fn error_json(e: &HttpError) -> String {
    let kind = if e.status >= 500 {
        "server_error"
    } else {
        "invalid_request_error"
    };
    format!(
        "{{\"error\":{{\"message\":{},\"type\":\"{kind}\",\"code\":\"{}\"}}}}",
        q(&e.message),
        e.code
    )
}

/// A chunked event stream: the `200` head, one chunk a write (its size in
/// hexadecimal digits only), and the last chunk with no trailers.
#[derive(Debug)]
pub struct ChunkedSse<W: Write> {
    w: W,
    bytes: usize,
}

impl<W: Write> ChunkedSse<W> {
    /// Write the head on `w`.
    ///
    /// # Errors
    ///
    /// As the write.
    pub fn start(w: W) -> io::Result<Self> {
        Self::start_with(w, "")
    }

    /// [`ChunkedSse::start`] with `extra` header lines (each ending in CRLF).
    ///
    /// # Errors
    ///
    /// As the write.
    pub fn start_with(mut w: W, extra: &str) -> io::Result<Self> {
        let extra = if header_lines_ok(extra) { extra } else { "" };
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nTransfer-Encoding: chunked\r\n{extra}Connection: close\r\n\r\n"
        );
        w.write_all(head.as_bytes())?;
        w.flush()?;
        Ok(ChunkedSse { w, bytes: 0 })
    }

    /// Write `bytes` as one chunk (nothing for none) and flush it.
    ///
    /// # Errors
    ///
    /// As the writes.
    pub fn chunk(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let mut out = format!("{:x}\r\n", bytes.len()).into_bytes();
        out.extend_from_slice(bytes);
        out.extend_from_slice(b"\r\n");
        self.w.write_all(&out)?;
        self.bytes += bytes.len();
        self.w.flush()
    }

    /// Write the last chunk and hand back the writer.
    ///
    /// # Errors
    ///
    /// As the write.
    pub fn finish(mut self) -> io::Result<W> {
        self.w.write_all(b"0\r\n\r\n")?;
        self.w.flush()?;
        Ok(self.w)
    }

    /// Event bytes written so far.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }
}

// ---- JSON writing ----

/// `s` as a JSON string.
fn q(s: &str) -> String {
    go_json::quote(s, false)
}

/// Most members a request object may have. Every object the routes read
/// (the request, a message, a part, a tool) names a few fields; the bound
/// keeps the repeated-key check and the lookups small however large the
/// body.
pub const OBJECT_MEMBERS_MAX: usize = 256;

fn members<'j>(doc: &'j Json, what: &str) -> Result<&'j [(String, Json)], HttpError> {
    match doc {
        Json::Object(m) => {
            if m.len() > OBJECT_MEMBERS_MAX {
                return Err(http_err(
                    400,
                    "bad_request",
                    format!("{what}: more than {OBJECT_MEMBERS_MAX} members"),
                ));
            }
            // Sorted, a repeat sits beside its twin: n log n, n bounded.
            let mut keys: Vec<&str> = m.iter().map(|(k, _)| k.as_str()).collect();
            keys.sort_unstable();
            if let Some(k) = keys.windows(2).find_map(|w| match w {
                [a, b] if a == b => Some(*a),
                _ => None,
            }) {
                return Err(http_err(
                    400,
                    "bad_request",
                    format!("{what}: a repeated {k:?}"),
                ));
            }
            Ok(m)
        }
        _ => Err(http_err(
            400,
            "bad_request",
            format!("{what}: not an object"),
        )),
    }
}

fn get<'j>(m: &'j [(String, Json)], key: &str) -> Option<&'j Json> {
    m.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn only(m: &[(String, Json)], keys: &[&str], what: &str) -> Result<(), HttpError> {
    match m.iter().find(|(k, _)| !keys.contains(&k.as_str())) {
        Some((k, _)) => Err(http_err(
            400,
            "bad_request",
            format!("{what}: an unknown {k:?}"),
        )),
        None => Ok(()),
    }
}

fn string<'j>(v: Option<&'j Json>, what: &str) -> Result<&'j str, HttpError> {
    match v {
        Some(Json::String(s)) => Ok(s),
        _ => Err(http_err(
            400,
            "bad_request",
            format!("{what}: not a string"),
        )),
    }
}

fn optional_string<'j>(v: Option<&'j Json>, what: &str) -> Result<Option<&'j str>, HttpError> {
    match v {
        None => Ok(None),
        some => string(some, what).map(Some),
    }
}

/// Whether `v` is JSON a call's arguments may hold: finite numbers, nesting
/// below [`ARGUMENT_DEPTH_MAX`].
fn guarded(v: &Json) -> bool {
    let mut stack = vec![(v, 0_usize)];
    while let Some((v, depth)) = stack.pop() {
        if depth >= ARGUMENT_DEPTH_MAX {
            return false;
        }
        match v {
            Json::Number(n) => {
                if !n.parse::<f64>().is_ok_and(f64::is_finite) {
                    return false;
                }
            }
            Json::Array(a) => stack.extend(a.iter().map(|c| (c, depth + 1))),
            Json::Object(o) => stack.extend(o.iter().map(|(_, c)| (c, depth + 1))),
            _ => {}
        }
    }
    true
}

/// Whether `raw` is a call's arguments: a JSON object, [`guarded`].
fn arguments_ok(raw: &str) -> bool {
    go_json::parse_bounded(raw, REQUEST_JSON_NODES_MAX)
        .is_ok_and(|v| matches!(v, Json::Object(_)) && guarded(&v))
}

/// Read a request's sampling fields and stop sequences (both routes) into
/// `turn`: `temperature`, `top_p`, `min_p`, `repeat_penalty`,
/// `frequency_penalty` and `presence_penalty` finite numbers, each read as
/// an `f64` and checked against its range before it is narrowed to `f32`
/// ([`narrow_field`]: `2.00000001` is no temperature, not `2`), `top_k` and
/// `seed` non-negative integers, every field in its range
/// ([`SamplingOptions::check`]); `stop` a non-empty string or an array of at
/// most [`STOP_MAX`] of them. `null` is the field left out.
///
/// # Errors
///
/// `400` naming the field and what it takes.
fn sampling_fields(top: &[(String, Json)], turn: &mut Turn) -> Result<(), HttpError> {
    let bad = |m: String| http_err(400, "bad_request", m);
    let number = |key: &str| -> Result<Option<f32>, HttpError> {
        match get(top, key) {
            None | Some(Json::Null) => Ok(None),
            Some(Json::Number(n)) => {
                let v = n
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| bad(format!("{key}: not a finite number")))?;
                narrow_field(key, v).map(Some).map_err(bad)
            }
            Some(_) => Err(bad(format!("{key}: not a number"))),
        }
    };
    let integer = |key: &str| -> Result<Option<u64>, HttpError> {
        match get(top, key) {
            None | Some(Json::Null) => Ok(None),
            Some(Json::Number(n)) => n
                .parse::<u64>()
                .map(Some)
                .map_err(|_| bad(format!("{key}: not a non-negative integer"))),
            Some(_) => Err(bad(format!("{key}: not a number"))),
        }
    };
    let sampling = SamplingOptions {
        temperature: number("temperature")?,
        top_p: number("top_p")?,
        top_k: integer("top_k")?.map(|k| usize::try_from(k).unwrap_or(usize::MAX)),
        min_p: number("min_p")?,
        repeat_penalty: number("repeat_penalty")?,
        frequency_penalty: number("frequency_penalty")?,
        presence_penalty: number("presence_penalty")?,
        seed: integer("seed")?,
    };
    sampling.check().map_err(bad)?;
    turn.sampling = sampling;
    turn.stop = stop_sequences(get(top, "stop"))?;
    Ok(())
}

/// A request's `stop`: `null` or absent for none, one string, or an array
/// of at most [`STOP_MAX`] strings (`[]` for none); every string non-empty.
///
/// # Errors
///
/// `400` for anything else.
fn stop_sequences(v: Option<&Json>) -> Result<Vec<String>, HttpError> {
    let bad = |m: &str| http_err(400, "bad_request", m);
    let items: Vec<&Json> = match v {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(one @ Json::String(_)) => vec![one],
        Some(Json::Array(all)) => all.iter().collect(),
        Some(_) => return Err(bad("stop: a string or an array of strings")),
    };
    if items.len() > STOP_MAX {
        return Err(bad("stop: at most 4 sequences"));
    }
    items
        .into_iter()
        .map(|item| match item {
            Json::String(s) if !s.is_empty() => Ok(s.clone()),
            Json::String(_) => Err(bad("stop: an empty sequence")),
            _ => Err(bad("stop: a string or an array of strings")),
        })
        .collect()
}

// ---- the request ----

/// One checked request: the conversation as the renderer takes it.
#[derive(Clone, Debug, Default)]
pub struct Turn {
    /// The messages, in order.
    pub messages: Vec<Message>,
    /// The declared tools (Ollama's shape).
    pub tools: Vec<Tool>,
    /// Their names.
    pub tool_names: Vec<String>,
    /// Each tool's declaration as the request gave it (`{"type":"function",
    /// "function":{...}}`, members in the request's order, every schema keyword
    /// kept), for a renderer that shows the model the declaration itself.
    pub tool_docs: Vec<String>,
    /// The reasoning effort named, if any.
    pub effort: Option<String>,
    /// The output ceiling the request asks for.
    pub max_output_tokens: usize,
    /// The `text.format` JSON schema the answer must match, compiled.
    pub schema: Option<Arc<CompiledSchema>>,
    /// The `text.format` as sent, when a schema (the response echoes it).
    pub format: Option<String>,
    /// The `input_image` parts' images in prompt order (a vision server's
    /// only: [`parse_turn_with`]); each is one `<|unused_200054|>` marker
    /// in the rendered prompt.
    pub images: Vec<DataUrlImage>,
    /// Whether the request targeted [`ServeConfig::fast_alias`] (alternate
    /// fast/concise delta weights) rather than [`ServeConfig::alias`].
    pub fast_mode: bool,
    /// Whether the request named no output ceiling, so
    /// [`Turn::max_output_tokens`] is the server's and is cut to the context
    /// the prompt leaves (a chat request without `max_tokens`).
    pub fit_output_to_context: bool,
    /// The sampling the request sets ([`sampling_fields`]); every field
    /// left out keeps the server's own decoding.
    pub sampling: SamplingOptions,
    /// The stop sequences (at most [`STOP_MAX`], none empty): the visible
    /// answer ends before the first one met, and the reply is complete.
    pub stop: Vec<String>,
    /// Whether the `/v1/responses` caller asked to store this completed turn's
    /// exact token-ID prefix for subsequent [`Self::previous_response_id`]
    /// resumption (requires [`ServeConfig::max_sessions`] > 0).
    pub store: bool,
    /// Optional stored response ID whose exact token-ID prefix this
    /// `/v1/responses` turn resumes by appending only its delta input
    /// (requires [`ServeConfig::max_sessions`] > 0).
    pub previous_response_id: Option<String>,
}

/// The images a request may carry.
pub const IMAGES_MAX: usize = 4;

impl Turn {
    /// The thinking setting the effort names (none: the model's default).
    #[must_use]
    pub fn think(&self) -> Option<ThinkValue> {
        self.effort.as_ref().map(|e| ThinkValue {
            value: Some(ThinkSetting::String(e.clone())),
        })
    }

    /// Whether the effort turns thinking off (the parser's
    /// `suppress_thinking`).
    #[must_use]
    pub fn suppress_thinking(&self) -> bool {
        self.effort.as_deref() == Some("none")
    }

    /// The prompt Ollama's Inkling 2 renderer makes of the turn.
    ///
    /// # Errors
    ///
    /// `400` with the renderer's reason.
    pub fn render(&self) -> Result<String, HttpError> {
        render_with_renderer(
            "inkling2",
            &self.messages,
            &self.tools,
            self.think().as_ref(),
            false,
        )
        .map_err(|e| http_err(400, "render", format!("render: {}", e.0)))
    }

    /// The prompt Ollama's Inkling 2 renderer makes of the turn as control/text
    /// segments, keeping trusted template markers separate from caller text.
    ///
    /// # Errors
    ///
    /// `400` with the renderer's reason.
    pub fn render_segments(&self) -> Result<Vec<PromptSegment>, HttpError> {
        Inkling2Renderer::new(false)
            .render_segments(&self.messages, &self.tools, self.think().as_ref())
            .map_err(|e| http_err(400, "render", format!("render: {}", e.0)))
    }

    /// Render only this turn's follow-up `user`/`tool` messages as Inkling 2
    /// `(joined_text, control/text segments)` to append onto a stored token-ID
    /// session prefix.
    ///
    /// # Errors
    ///
    /// `400` with the renderer's reason.
    pub fn render_delta_segments(
        &self,
        need_end_sampling: bool,
    ) -> Result<(String, Vec<PromptSegment>), HttpError> {
        let segments = Inkling2Renderer::new(false)
            .render_delta_segments(&self.messages, need_end_sampling)
            .map_err(|e| http_err(400, "render", format!("render: {}", e.0)))?;
        let mut text = String::new();
        for seg in &segments {
            match seg {
                PromptSegment::Control(s) | PromptSegment::Text(s) => text.push_str(s),
            }
        }
        Ok((text, segments))
    }
}

/// A user message's `input_image` part (`type`, `image_url` and an
/// optional `detail` of `auto`, `low` or `high`): its
/// inline image.
fn input_image(p: &[(String, Json)]) -> Result<DataUrlImage, HttpError> {
    let bad = |m: String| http_err(400, "invalid_image", m);
    only(p, &["type", "image_url", "detail"], "input_image part")?;
    match get(p, "detail") {
        None => {}
        Some(Json::String(d)) if matches!(d.as_str(), "auto" | "low" | "high") => {}
        Some(_) => return Err(bad("input_image detail: auto, low or high".to_owned())),
    }
    let url = string(get(p, "image_url"), "input_image image_url")?;
    parse_data_url(url).map_err(|e| bad(format!("input_image: {e}")))
}

/// A message's text, and with `images` (a vision server) each
/// `input_image` part's image appended there and marked in the text by the
/// renderer's tag (`[img-N]`, `N` the request's image count before it),
/// so the renderer writes its image frame where the part stood.
fn message_text(
    item: &[(String, Json)],
    role: &str,
    mut images: Option<&mut Vec<DataUrlImage>>,
) -> Result<(String, usize), HttpError> {
    let what = "input message";
    match get(item, "content") {
        Some(Json::String(s)) => Ok((s.clone(), 0)),
        Some(Json::Array(parts)) => {
            let want = if role == "assistant" {
                "output_text"
            } else {
                "input_text"
            };
            let mut text = String::new();
            let mut added = 0;
            for part in parts {
                let p = members(part, "content part")?;
                let kind = string(get(p, "type"), "content part type")?;
                if kind == "input_image" {
                    let Some(list) = images.as_deref_mut() else {
                        return Err(http_err(
                            400,
                            "unsupported",
                            "images are not supported by this engine (no --mmproj)",
                        ));
                    };
                    if role != "user" {
                        return Err(http_err(
                            400,
                            "bad_request",
                            format!("{what}: an image in a {role} message"),
                        ));
                    }
                    if list.len() >= IMAGES_MAX {
                        return Err(http_err(
                            400,
                            "invalid_image",
                            format!("more than {IMAGES_MAX} images"),
                        ));
                    }
                    let image = input_image(p)?;
                    let _ = write!(text, "[img-{}]", list.len());
                    list.push(image);
                    added += 1;
                    continue;
                }
                if kind != want {
                    return Err(http_err(
                        400,
                        "bad_request",
                        format!("{what}: a {kind:?} part in a {role} message"),
                    ));
                }
                for (k, v) in p {
                    let fits = match k.as_str() {
                        "type" | "text" => true,
                        "annotations" | "logprobs" => {
                            want == "output_text" && matches!(v, Json::Array(a) if a.is_empty())
                        }
                        _ => false,
                    };
                    if !fits {
                        return Err(http_err(
                            400,
                            "bad_request",
                            format!("{what}: part field {k:?}"),
                        ));
                    }
                }
                text.push_str(string(get(p, "text"), "content part text")?);
            }
            Ok((text, added))
        }
        _ => Err(http_err(400, "bad_request", format!("{what}: no content"))),
    }
}

fn declare_tools(top: &[(String, Json)], turn: &mut Turn) -> Result<(), HttpError> {
    let bad = |m: &str| http_err(400, "bad_tools", m.to_owned());
    let Some(Json::Array(tools)) = get(top, "tools") else {
        return Err(bad("tools: not an array"));
    };
    if tools.is_empty() || tools.len() > TOOLS_MAX {
        return Err(bad("tools: 1 to 128"));
    }
    match get(top, "tool_choice") {
        None => {}
        Some(Json::String(s)) if s == "auto" => {}
        Some(_) => return Err(bad("tool_choice: only \"auto\"")),
    }
    if !matches!(
        get(top, "parallel_tool_calls"),
        None | Some(Json::Bool(false))
    ) {
        return Err(bad("parallel_tool_calls: only false"));
    }
    match get(top, "include") {
        None => {}
        Some(Json::Array(a))
            if a.is_empty()
                || matches!(a.as_slice(), [Json::String(s)] if s == "reasoning.encrypted_content") =>
            {}
        Some(_) => return Err(bad("include: [] or [\"reasoning.encrypted_content\"]")),
    }
    for tool in tools {
        let t = members(tool, "tool")?;
        only(
            t,
            &["type", "name", "description", "parameters", "strict"],
            "tool",
        )?;
        if string(get(t, "type"), "tool type")? != "function" {
            return Err(bad("tool: only functions"));
        }
        let name = string(get(t, "name"), "tool name")?;
        if !(1..=64).contains(&name.len())
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            || turn.tool_names.iter().any(|n| n == name)
        {
            return Err(bad("tool: a name of 1 to 64 letters, digits, _ or -, once"));
        }
        let description = optional_string(get(t, "description"), "tool description")?;
        let parameters = get(t, "parameters");
        if parameters.is_some_and(|p| !matches!(p, Json::Object(_))) {
            return Err(bad("tool parameters: not an object"));
        }
        if !matches!(get(t, "strict"), None | Some(Json::Bool(false))) {
            return Err(bad("tool strict: only false"));
        }
        let mut function = vec![("name".to_owned(), Json::String(name.to_owned()))];
        if let Some(d) = description {
            function.push(("description".to_owned(), Json::String(d.to_owned())));
        }
        if let Some(p) = parameters {
            function.push(("parameters".to_owned(), p.clone()));
        }
        let ollama = Json::Object(vec![
            ("type".to_owned(), Json::String("function".to_owned())),
            ("function".to_owned(), Json::Object(function)),
        ]);
        let tool = Tool::from_json(&ollama).map_err(|e| bad(&format!("tool {name}: {}", e.0)))?;
        turn.tool_docs.push(go_json::write_json(&ollama));
        turn.tools.push(tool);
        turn.tool_names.push(name.to_owned());
    }
    Ok(())
}

/// The assistant message the next replayed item joins (a new one unless
/// the last message is an assistant's without calls).
fn assistant<'t>(turn: &'t mut Turn, thinking: &mut Option<String>) -> &'t mut Message {
    let reuse = turn
        .messages
        .last()
        .is_some_and(|m| m.role == "assistant" && m.tool_calls.is_empty() && thinking.is_none());
    if !reuse {
        turn.messages.push(Message {
            role: "assistant".to_owned(),
            thinking: thinking.take().unwrap_or_default(),
            ..Message::default()
        });
    }
    let last = turn.messages.len() - 1;
    let Some(m) = turn.messages.get_mut(last) else {
        unreachable!("a message was just pushed or found")
    };
    m
}

/// Check a `POST /v1/responses` body against the Responses subset and
/// turn it into the renderer's conversation: `model` the alias, `stream`
/// true, `store` false, `max_output_tokens` from 1 to `ceiling`, `input`
/// items (system, developer, user and assistant messages of text parts;
/// function calls of declared tools with their outputs; replayed reasoning
/// summaries, which become the thinking of an assistant message right
/// after them and are dropped before any other message),
/// optional `tools`, `reasoning.effort` and a `text` format: plain, or
/// a `json_schema` (exactly `type`, `name`, `schema` and `strict`),
/// the schema compiled here ([`CompiledSchema::compile`]).
///
/// # Errors
///
/// `404` for another model; `400` with the reason for anything else
/// refused (images among them: this call takes none, [`parse_turn_with`]
/// does; and a schema [`CompiledSchema::compile`] refuses,
/// `invalid_json_schema`).
pub fn parse_turn(body: &[u8], alias: &str, ceiling: usize) -> Result<Turn, HttpError> {
    parse_turn_with(body, alias, ceiling, false)
}

/// [`parse_turn`], and with `vision` (a server with the vision tower) a
/// user message's `input_image` parts taken: inline PNG or JPEG `data:`
/// URLs (`type`, `image_url`, an optional `detail`), at
/// most [`IMAGES_MAX`], each into [`Turn::images`] and its message's
/// images, tagged in its text where it stood.
///
/// # Errors
///
/// As [`parse_turn`]; `400` `invalid_image` for an image URL
/// [`parse_data_url`] refuses or one image too many.
pub fn parse_turn_with(
    body: &[u8],
    alias: &str,
    ceiling: usize,
    vision: bool,
) -> Result<Turn, HttpError> {
    parse_turn_inner(body, alias, None, ceiling, vision, false)
}

/// [`parse_turn_with`], also accepting [`ServeConfig::fast_alias`] (setting
/// [`Turn::fast_mode`] when matched) and, when [`ServeConfig::max_sessions`]
/// is non-zero, `store: true` and `previous_response_id`.
///
/// # Errors
///
/// As [`parse_turn_with`].
pub fn parse_turn_for(body: &[u8], cfg: &ServeConfig) -> Result<Turn, HttpError> {
    parse_turn_inner(
        body,
        &cfg.alias,
        cfg.fast_alias.as_deref(),
        cfg.max_output_tokens,
        cfg.vision,
        cfg.max_sessions > 0,
    )
}

#[allow(
    clippy::too_many_lines,
    reason = "one arm a field and an input item kind"
)]
fn parse_turn_inner(
    body: &[u8],
    alias: &str,
    fast_alias: Option<&str>,
    ceiling: usize,
    vision: bool,
    sessions: bool,
) -> Result<Turn, HttpError> {
    let bad = |m: String| http_err(400, "bad_request", m);
    let text = core::str::from_utf8(body).map_err(|_| bad("the body is not UTF-8".to_owned()))?;
    let doc = go_json::parse_bounded(text, REQUEST_JSON_NODES_MAX)
        .map_err(|e| bad(format!("the body is not JSON: {}", e.0)))?;
    let top = members(&doc, "the request")?;
    only(top, &REQUEST_FIELDS, "the request")?;
    let model = string(get(top, "model"), "model")?;
    let fast_mode = if model == alias {
        false
    } else if fast_alias.is_some_and(|fa| model == fa) {
        true
    } else {
        return Err(http_err(
            404,
            "model_not_found",
            format!("no model {model:?} here"),
        ));
    };
    if !matches!(get(top, "stream"), Some(Json::Bool(true))) {
        return Err(bad("stream: only true".to_owned()));
    }
    let store = match get(top, "store") {
        Some(Json::Bool(false)) => false,
        Some(Json::Bool(true)) if sessions => true,
        _ => return Err(bad("store: only false".to_owned())),
    };
    let previous_response_id = match get(top, "previous_response_id") {
        None | Some(Json::Null) => None,
        Some(Json::String(s)) if sessions && !s.is_empty() => Some(s.clone()),
        Some(Json::String(_)) if sessions => {
            return Err(bad("previous_response_id: empty string".to_owned()));
        }
        Some(_) if !sessions => {
            return Err(bad("previous_response_id: sessions are disabled".to_owned()));
        }
        Some(_) => {
            return Err(bad("previous_response_id: not a string".to_owned()));
        }
    };
    let max = match get(top, "max_output_tokens") {
        Some(Json::Number(n)) => n
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=ceiling).contains(n)),
        _ => None,
    }
    .ok_or_else(|| bad(format!("max_output_tokens: 1 to {ceiling}")))?;
    let mut turn = Turn {
        max_output_tokens: max,
        fast_mode,
        store,
        previous_response_id,
        ..Turn::default()
    };
    sampling_fields(top, &mut turn)?;
    if let Some(r) = get(top, "reasoning") {
        let r = members(r, "reasoning")?;
        only(r, &["effort"], "reasoning")?;
        let effort = string(get(r, "effort"), "reasoning effort")?;
        if !EFFORTS.contains(&effort) {
            return Err(bad(format!("reasoning effort {effort:?}")));
        }
        turn.effort = Some(effort.to_owned());
    }
    if let Some(t) = get(top, "text") {
        let t = members(t, "text")?;
        only(t, &["format"], "text")?;
        let Some(format) = get(t, "format") else {
            return Err(bad("text: no format".to_owned()));
        };
        let f = members(format, "text format")?;
        match string(get(f, "type"), "text format type")? {
            "text" if f.len() == 1 => {}
            "json_schema" => {
                only(f, &["type", "name", "schema", "strict"], "text format")?;
                string(get(f, "name"), "text format name")?;
                if !matches!(get(f, "strict"), Some(Json::Bool(_))) {
                    return Err(bad("text format strict: not a boolean".to_owned()));
                }
                let Some(schema @ Json::Object(_)) = get(f, "schema") else {
                    return Err(bad("text format schema: not an object".to_owned()));
                };
                let compiled = CompiledSchema::compile(schema).map_err(|e| {
                    http_err(
                        400,
                        "invalid_json_schema",
                        format!("text.format schema: {e}"),
                    )
                })?;
                turn.schema = Some(Arc::new(compiled));
                turn.format = Some(go_json::write_json(format));
            }
            _ => {
                return Err(http_err(
                    400,
                    "unsupported",
                    "text.format: {\"type\":\"text\"} or a json_schema",
                ));
            }
        }
    }
    let stepping = get(top, "tools").is_some();
    if stepping {
        declare_tools(top, &mut turn)?;
    } else if ["tool_choice", "parallel_tool_calls", "include"]
        .iter()
        .any(|k| get(top, k).is_some())
    {
        return Err(http_err(400, "bad_tools", "a tool field with no tools"));
    }
    let Some(Json::Array(input)) = get(top, "input") else {
        return Err(bad("input: not an array".to_owned()));
    };
    let resuming = turn.previous_response_id.is_some();
    if input.is_empty() || ((stepping || resuming) && input.len() > TOOL_INPUT_MAX) {
        return Err(bad(
            "input: 1 item or more (64 at most with tools)".to_owned()
        ));
    }
    let mut thinking: Option<String> = None;
    let mut items = input.iter().peekable();
    while let Some(item) = items.next() {
        let m = members(item, "input item")?;
        let kind = optional_string(get(m, "type"), "input item type")?;
        match kind {
            None | Some("message") => {
                only(
                    m,
                    &["id", "type", "status", "role", "content"],
                    "input message",
                )?;
                let role = string(get(m, "role"), "input role")?;
                let role = match role {
                    "user" | "system" | "assistant" => role,
                    "developer" => "system",
                    other => return Err(bad(format!("input role {other:?}"))),
                };
                if resuming && role != "user" {
                    return Err(bad(
                        "previous_response_id input accepts only user messages and function_call_output items"
                            .to_owned(),
                    ));
                }
                if role != "assistant" && (get(m, "id").is_some() || get(m, "status").is_some()) {
                    return Err(bad(format!("a {role} message with an id or status")));
                }
                if !get(m, "status")
                    .is_none_or(|v| matches!(v, Json::String(s) if s == "completed"))
                {
                    return Err(bad("input status: only \"completed\"".to_owned()));
                }
                optional_string(get(m, "id"), "input id")?;
                let before = turn.images.len();
                let (content, added) = message_text(m, role, vision.then_some(&mut turn.images))?;
                if role == "assistant" {
                    let msg = assistant(&mut turn, &mut thinking);
                    msg.content.push_str(&content);
                } else {
                    // Replayed reasoning belongs to the assistant message
                    // right after it; another message drops it.
                    thinking = None;
                    let images = turn
                        .images
                        .get(before..before + added)
                        .unwrap_or_default()
                        .iter()
                        .map(|i| i.bytes.clone())
                        .collect();
                    turn.messages.push(Message {
                        role: role.to_owned(),
                        content,
                        images,
                        ..Message::default()
                    });
                }
            }
            Some("reasoning") => {
                if resuming {
                    return Err(bad(
                        "previous_response_id input accepts only user messages and function_call_output items"
                            .to_owned(),
                    ));
                }
                only(
                    m,
                    &["id", "type", "summary", "encrypted_content"],
                    "reasoning",
                )?;
                optional_string(get(m, "id"), "reasoning id")?;
                optional_string(get(m, "encrypted_content"), "reasoning encrypted_content")?;
                let mut text = String::new();
                match get(m, "summary") {
                    None => {}
                    Some(Json::Array(parts)) => {
                        for part in parts {
                            let p = members(part, "summary part")?;
                            only(p, &["type", "text"], "summary part")?;
                            if string(get(p, "type"), "summary type")? != "summary_text" {
                                return Err(bad("summary part: only summary_text".to_owned()));
                            }
                            if p.len() != 2 {
                                return Err(bad("summary part: type and text".to_owned()));
                            }
                            text.push_str(string(get(p, "text"), "summary text")?);
                        }
                    }
                    Some(_) => return Err(bad("reasoning summary: not an array".to_owned())),
                }
                thinking.get_or_insert_with(String::new).push_str(&text);
            }
            Some("function_call") => {
                if resuming {
                    return Err(bad(
                        "previous_response_id input accepts only user messages and function_call_output items"
                            .to_owned(),
                    ));
                }
                if !stepping {
                    return Err(bad("a function call with no tools".to_owned()));
                }
                only(
                    m,
                    &["id", "type", "status", "call_id", "name", "arguments"],
                    "function call",
                )?;
                optional_string(get(m, "id"), "function call id")?;
                if !get(m, "status")
                    .is_none_or(|v| matches!(v, Json::String(s) if s == "completed"))
                {
                    return Err(bad("function call status: only \"completed\"".to_owned()));
                }
                let name = string(get(m, "name"), "function call name")?;
                if !turn.tool_names.iter().any(|n| n == name) {
                    return Err(bad(format!("a call of the undeclared {name:?}")));
                }
                let call_id = string(get(m, "call_id"), "function call call_id")?;
                if call_id.is_empty() {
                    return Err(bad("an empty call_id".to_owned()));
                }
                let raw = string(get(m, "arguments"), "function call arguments")?;
                if !arguments_ok(raw) {
                    return Err(bad("function call arguments: not a JSON object".to_owned()));
                }
                let arguments = ToolCallFunctionArguments::unmarshal_json(raw)
                    .map_err(|e| bad(format!("function call arguments: {}", e.0)))?;
                // The call's output must follow it at once.
                let answer = items
                    .next()
                    .ok_or_else(|| bad("a function call with no output after it".to_owned()))?;
                let a = members(answer, "function call output")?;
                if a.len() != 3
                    || string(get(a, "type"), "output type")? != "function_call_output"
                    || string(get(a, "call_id"), "output call_id")? != call_id
                {
                    return Err(bad(
                        "a function call's output: type, call_id, output".to_owned()
                    ));
                }
                let output = string(get(a, "output"), "function call output")?;
                let msg = assistant(&mut turn, &mut thinking);
                msg.tool_calls.push(ToolCall {
                    id: call_id.to_owned(),
                    function: ToolCallFunction {
                        index: 0,
                        name: name.to_owned(),
                        arguments,
                    },
                });
                turn.messages.push(Message {
                    role: "tool".to_owned(),
                    content: output.to_owned(),
                    tool_name: name.to_owned(),
                    tool_call_id: call_id.to_owned(),
                    ..Message::default()
                });
            }
            Some("function_call_output") if resuming => {
                only(m, &["type", "call_id", "output"], "function call output")?;
                let call_id = string(get(m, "call_id"), "output call_id")?;
                if call_id.is_empty() {
                    return Err(bad("an empty call_id".to_owned()));
                }
                let output = string(get(m, "output"), "function call output")?;
                thinking = None;
                turn.messages.push(Message {
                    role: "tool".to_owned(),
                    content: output.to_owned(),
                    tool_call_id: call_id.to_owned(),
                    ..Message::default()
                });
            }
            Some(other) => return Err(bad(format!("an input item of type {other:?}"))),
        }
    }
    if turn.messages.is_empty() {
        return Err(bad("input: no messages".to_owned()));
    }
    if (turn.store || resuming) && !turn.images.is_empty() {
        return Err(bad("token sessions do not support input_image".to_owned()));
    }
    Ok(turn)
}

// ---- the event stream ----

/// Fresh ids for one server: a time stamp and a counter.
#[derive(Debug)]
pub struct Ids {
    base: u64,
    next: AtomicU64,
}

impl Default for Ids {
    fn default() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        Ids {
            base: u64::try_from(nanos & u128::from(u64::MAX)).unwrap_or(0),
            next: AtomicU64::new(1),
        }
    }
}

impl Ids {
    /// A new id with `prefix` (`resp`, `rs`, `msg`, `fc`, `call`).
    pub fn id(&self, prefix: &str) -> String {
        let n = self.next.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}_{:016x}{n:08x}", self.base)
    }

    /// An unguessable 128-bit random identifier for stored sessions whose ID
    /// acts as a capability token (`previous_response_id`). Refuses instead of
    /// falling back to a weak hash if the OS CSPRNG is unavailable.
    ///
    /// # Errors
    ///
    /// Returns `500` if `/dev/urandom` cannot supply 16 random bytes.
    pub fn try_session_id(&self, prefix: &str) -> Result<String, HttpError> {
        let mut bytes = [0_u8; 16];
        std::fs::File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut bytes))
            .map_err(|_| {
                http_err(
                    500,
                    "server_error",
                    "cannot generate cryptographically random session ID",
                )
            })?;
        Ok(format!("{prefix}_{:032x}", u128::from_be_bytes(bytes)))
    }
}

/// How a response ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// The model ended its answer (or made its call).
    Completed,
    /// The output ceiling was reached first.
    Incomplete,
}

/// A response's token counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// The prompt's tokens.
    pub input_tokens: usize,
    /// The prompt's tokens taken from the warm prefix.
    pub cached_tokens: usize,
    /// The tokens generated.
    pub output_tokens: usize,
    /// Of those, the tokens that went to thinking.
    pub reasoning_tokens: usize,
}

#[derive(Debug)]
enum Item {
    Reasoning { id: String, text: String },
    Message { id: String, text: String },
}

/// One response's events, in the Responses stream grammar, each with
/// a sequence number one past the last from 0.
#[derive(Debug)]
pub struct ResponseStream {
    seq: u64,
    id: String,
    model: String,
    created_at: u64,
    max_output_tokens: usize,
    effort: Option<String>,
    format: String,
    store: bool,
    previous_response_id: Option<String>,
    output: Vec<String>,
    open: Option<Item>,
    last_call: Option<(String, String)>,
    called: bool,
    ended: bool,
}

impl ResponseStream {
    /// A response `id` from `model` for a request with `turn`'s ceiling and
    /// effort.
    #[must_use]
    pub fn new(id: String, model: &str, turn: &Turn) -> Self {
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        ResponseStream {
            seq: 0,
            id,
            model: model.to_owned(),
            created_at,
            max_output_tokens: turn.max_output_tokens,
            effort: turn.effort.clone(),
            format: turn
                .format
                .clone()
                .unwrap_or_else(|| "{\"type\":\"text\"}".to_owned()),
            store: turn.store,
            previous_response_id: turn.previous_response_id.clone(),
            output: Vec::new(),
            open: None,
            last_call: None,
            called: false,
            ended: false,
        }
    }

    /// The response's identifier (`resp_...`).
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The `(call_id, tool_name)` emitted if a function call completed.
    #[must_use]
    pub fn last_call(&self) -> Option<&(String, String)> {
        self.last_call.as_ref()
    }

    /// Whether a function call was sent (nothing may follow it).
    #[must_use]
    pub const fn called(&self) -> bool {
        self.called
    }

    fn event(&mut self, out: &mut Vec<u8>, name: &str, fields: &str) {
        let mut json = format!("{{\"type\":\"{name}\",\"sequence_number\":{}", self.seq);
        if !fields.is_empty() {
            json.push(',');
            json.push_str(fields);
        }
        json.push('}');
        self.seq += 1;
        out.extend_from_slice(b"event: ");
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(b"\ndata: ");
        out.extend_from_slice(json.as_bytes());
        out.extend_from_slice(b"\n\n");
    }

    fn whole(&self, status: &str, usage: Option<Usage>) -> String {
        let usage = usage.map_or_else(
            || "null".to_owned(),
            |u| {
                format!(
                    "{{\"input_tokens\":{},\"input_tokens_details\":{{\"cached_tokens\":{}}},\"output_tokens\":{},\"output_tokens_details\":{{\"reasoning_tokens\":{}}},\"total_tokens\":{}}}",
                    u.input_tokens,
                    u.cached_tokens,
                    u.output_tokens,
                    u.reasoning_tokens,
                    u.input_tokens + u.output_tokens
                )
            },
        );
        let incomplete = if status == "incomplete" {
            "{\"reason\":\"max_output_tokens\"}"
        } else {
            "null"
        };
        let effort = self.effort.as_deref().map_or_else(|| "null".to_owned(), q);
        let completed_at = if status == "in_progress" {
            "null".to_owned()
        } else {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs())
                .to_string()
        };
        let prev = self
            .previous_response_id
            .as_deref()
            .map_or_else(|| "null".to_owned(), q);
        let store = if self.store { "true" } else { "false" };
        format!(
            "{{\"id\":{},\"object\":\"response\",\"created_at\":{},\"completed_at\":{completed_at},\"status\":\"{status}\",\"model\":{},\"output\":[{}],\"usage\":{usage},\"error\":null,\"incomplete_details\":{incomplete},\"instructions\":null,\"max_output_tokens\":{},\"parallel_tool_calls\":false,\"previous_response_id\":{prev},\"reasoning\":{{\"effort\":{effort},\"summary\":null}},\"store\":{store},\"text\":{{\"format\":{}}},\"tool_choice\":\"auto\",\"tools\":[],\"truncation\":\"disabled\"}}",
            q(&self.id),
            self.created_at,
            q(&self.model),
            self.output.join(","),
            self.max_output_tokens,
            self.format
        )
    }

    /// `response.created` and `response.in_progress`.
    pub fn start(&mut self, out: &mut Vec<u8>) {
        let r = self.whole("in_progress", None);
        self.event(out, "response.created", &format!("\"response\":{r}"));
        self.event(out, "response.in_progress", &format!("\"response\":{r}"));
    }

    fn index(&self) -> usize {
        self.output.len()
    }

    fn close(&mut self, out: &mut Vec<u8>) {
        let at = self.index();
        match self.open.take() {
            None => {}
            Some(Item::Reasoning { id, text }) => {
                self.event(
                    out,
                    "response.reasoning_summary_text.done",
                    &format!(
                        "\"item_id\":{},\"output_index\":{at},\"summary_index\":0,\"text\":{}",
                        q(&id),
                        q(&text)
                    ),
                );
                let item = format!(
                    "{{\"id\":{},\"type\":\"reasoning\",\"summary\":[{{\"type\":\"summary_text\",\"text\":{}}}]}}",
                    q(&id),
                    q(&text)
                );
                self.event(
                    out,
                    "response.output_item.done",
                    &format!("\"output_index\":{at},\"item\":{item}"),
                );
                self.output.push(item);
            }
            Some(Item::Message { id, text }) => {
                let part = format!(
                    "{{\"type\":\"output_text\",\"text\":{},\"annotations\":[],\"logprobs\":[]}}",
                    q(&text)
                );
                self.event(
                    out,
                    "response.output_text.done",
                    &format!(
                        "\"item_id\":{},\"output_index\":{at},\"content_index\":0,\"text\":{},\"logprobs\":[]",
                        q(&id),
                        q(&text)
                    ),
                );
                self.event(
                    out,
                    "response.content_part.done",
                    &format!(
                        "\"item_id\":{},\"output_index\":{at},\"content_index\":0,\"part\":{part}",
                        q(&id)
                    ),
                );
                let item = format!(
                    "{{\"id\":{},\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{part}]}}",
                    q(&id)
                );
                self.event(
                    out,
                    "response.output_item.done",
                    &format!("\"output_index\":{at},\"item\":{item}"),
                );
                self.output.push(item);
            }
        }
    }

    /// Thinking text: a reasoning item opened (the open message closed)
    /// when none is, then its delta.
    pub fn thinking(&mut self, delta: &str, ids: &Ids, out: &mut Vec<u8>) {
        if delta.is_empty() || self.called || self.ended {
            return;
        }
        if !matches!(self.open, Some(Item::Reasoning { .. })) {
            self.close(out);
            let id = ids.id("rs");
            let at = self.index();
            self.event(
                out,
                "response.output_item.added",
                &format!(
                    "\"output_index\":{at},\"item\":{{\"id\":{},\"type\":\"reasoning\",\"summary\":[]}}",
                    q(&id)
                ),
            );
            self.open = Some(Item::Reasoning {
                id,
                text: String::new(),
            });
        }
        let at = self.index();
        if let Some(Item::Reasoning { id, text }) = &mut self.open {
            text.push_str(delta);
            let fields = format!(
                "\"item_id\":{},\"output_index\":{at},\"summary_index\":0,\"delta\":{}",
                q(id),
                q(delta)
            );
            self.event(out, "response.reasoning_summary_text.delta", &fields);
        }
    }

    /// Answer text: a message item and its text part opened (the open
    /// reasoning closed) when none is, then its delta.
    pub fn text(&mut self, delta: &str, ids: &Ids, out: &mut Vec<u8>) {
        if delta.is_empty() || self.called || self.ended {
            return;
        }
        if !matches!(self.open, Some(Item::Message { .. })) {
            self.close(out);
            let id = ids.id("msg");
            let at = self.index();
            self.event(
                out,
                "response.output_item.added",
                &format!(
                    "\"output_index\":{at},\"item\":{{\"id\":{},\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}",
                    q(&id)
                ),
            );
            self.event(
                out,
                "response.content_part.added",
                &format!(
                    "\"item_id\":{},\"output_index\":{at},\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[],\"logprobs\":[]}}",
                    q(&id)
                ),
            );
            self.open = Some(Item::Message {
                id,
                text: String::new(),
            });
        }
        let at = self.index();
        if let Some(Item::Message { id, text }) = &mut self.open {
            text.push_str(delta);
            let fields = format!(
                "\"item_id\":{},\"output_index\":{at},\"content_index\":0,\"delta\":{},\"logprobs\":[]",
                q(id),
                q(delta)
            );
            self.event(out, "response.output_text.delta", &fields);
        }
    }

    /// The one function call (the open item closed first): its item added,
    /// its arguments in one delta, done, and the item done. Nothing after
    /// it is sent.
    ///
    /// # Errors
    ///
    /// The reason, for arguments that are not a guarded JSON object or a
    /// second call.
    pub fn call(
        &mut self,
        name: &str,
        arguments: &str,
        ids: &Ids,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        if self.called || self.ended {
            return Err("a second function call".to_owned());
        }
        if !arguments_ok(arguments) {
            return Err("the call's arguments are not a JSON object".to_owned());
        }
        self.close(out);
        let (id, call_id, at) = (ids.id("fc"), ids.id("call"), self.index());
        let item = |status: &str, args: &str| {
            format!(
                "{{\"type\":\"function_call\",\"id\":{},\"status\":\"{status}\",\"call_id\":{},\"name\":{},\"arguments\":{}}}",
                q(&id),
                q(&call_id),
                q(name),
                q(args)
            )
        };
        let added = item("in_progress", "");
        self.event(
            out,
            "response.output_item.added",
            &format!("\"output_index\":{at},\"item\":{added}"),
        );
        let fields = |key: &str| {
            format!(
                "\"output_index\":{at},\"item_id\":{},\"{key}\":{}",
                q(&id),
                q(arguments)
            )
        };
        self.event(
            out,
            "response.function_call_arguments.delta",
            &fields("delta"),
        );
        self.event(
            out,
            "response.function_call_arguments.done",
            &fields("arguments"),
        );
        let done = item("completed", arguments);
        self.event(
            out,
            "response.output_item.done",
            &format!("\"output_index\":{at},\"item\":{done}"),
        );
        self.output.push(done);
        self.last_call = Some((call_id, name.to_owned()));
        self.called = true;
        Ok(())
    }

    /// The open item closed and the terminal event with `usage`.
    pub fn finish(&mut self, how: Finish, usage: Usage, out: &mut Vec<u8>) {
        if self.ended {
            return;
        }
        self.close(out);
        let (name, status) = match how {
            Finish::Completed => ("response.completed", "completed"),
            Finish::Incomplete => ("response.incomplete", "incomplete"),
        };
        let r = self.whole(status, Some(usage));
        self.event(out, name, &format!("\"response\":{r}"));
        self.ended = true;
    }

    /// An `error` event ending the stream (the open item left open, as the
    /// grammar allows only for an error).
    pub fn error(&mut self, message: &str, out: &mut Vec<u8>) {
        if self.ended {
            return;
        }
        self.event(
            out,
            "error",
            &format!("\"code\":\"server_error\",\"message\":{}", q(message)),
        );
        self.ended = true;
    }
}

// ---- the stream check ----

/// De-frame a whole chunked body strictly: hexadecimal
/// sizes only (no extensions), each chunk's data then CRLF, the zero chunk
/// then CRLF (no trailers), nothing after.
///
/// # Errors
///
/// The refusal's name.
pub fn dechunk(mut b: &[u8]) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::new();
    loop {
        let end = b
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or("ENGINE_CHUNK")?;
        let (line, rest) = b.split_at(end);
        if line.is_empty() || !line.iter().all(u8::is_ascii_hexdigit) || line.len() > 16 {
            return Err("ENGINE_CHUNK");
        }
        let n = usize::from_str_radix(core::str::from_utf8(line).map_err(|_| "ENGINE_CHUNK")?, 16)
            .map_err(|_| "ENGINE_CHUNK")?;
        let rest = rest.get(2..).ok_or("ENGINE_CHUNK")?;
        if n == 0 {
            return if rest == b"\r\n" {
                Ok(out)
            } else {
                Err("ENGINE_CHUNK")
            };
        }
        let piece = rest.get(..n).ok_or("ENGINE_CHUNK")?;
        out.extend_from_slice(piece);
        if rest.get(n..n + 2) != Some(b"\r\n") {
            return Err("ENGINE_CHUNK");
        }
        b = rest.get(n + 2..).ok_or("ENGINE_CHUNK")?;
    }
}

/// A judged stream's events: each one's name and parsed data.
#[derive(Debug)]
pub struct Judged {
    /// The events, in order.
    pub events: Vec<(String, Json)>,
}

impl Judged {
    /// The text of every event named `name` with a string `key`, joined.
    #[must_use]
    pub fn joined(&self, name: &str, key: &str) -> String {
        let mut s = String::new();
        for (n, v) in &self.events {
            if n == name
                && let Json::Object(m) = v
                && let Some(Json::String(t)) = get(m, key)
            {
                s.push_str(t);
            }
        }
        s
    }

    /// The terminal event's `response.usage`, if any.
    #[must_use]
    pub fn usage(&self) -> Option<&Json> {
        let (_, last) = self.events.last()?;
        let Json::Object(m) = last else { return None };
        let Json::Object(r) = get(m, "response")? else {
            return None;
        };
        get(r, "usage")
    }

    /// A number in the usage, by its path (`input_tokens_details`,
    /// `cached_tokens`).
    #[must_use]
    pub fn usage_number(&self, path: &[&str]) -> Option<u64> {
        let mut v = self.usage()?;
        for key in path {
            let Json::Object(m) = v else { return None };
            v = get(m, key)?;
        }
        match v {
            Json::Number(n) => n.parse().ok(),
            _ => None,
        }
    }

    /// The function call made, if any: (name, arguments).
    #[must_use]
    pub fn call(&self) -> Option<(String, String)> {
        for (n, v) in &self.events {
            if n != "response.output_item.done" {
                continue;
            }
            let Json::Object(m) = v else { continue };
            let Some(Json::Object(item)) = get(m, "item") else {
                continue;
            };
            if let (Some(Json::String(t)), Some(Json::String(name)), Some(Json::String(args))) =
                (get(item, "type"), get(item, "name"), get(item, "arguments"))
                && t == "function_call"
            {
                return Some((name.clone(), args.clone()));
            }
        }
        None
    }
}

#[derive(Debug)]
enum JOpen {
    Reasoning {
        id: String,
        text: String,
        direct: Option<bool>,
        summary: Option<String>,
    },
    Message {
        part: Option<String>,
    },
    Call {
        id: String,
        call_id: String,
        name: String,
        arguments: String,
        done: bool,
    },
}

fn has_exactly(m: &[(String, Json)], keys: &[&str]) -> bool {
    m.len() == keys.len() && keys.iter().all(|k| get(m, k).is_some())
}

fn jstr<'j>(m: &'j [(String, Json)], key: &str) -> Result<&'j str, &'static str> {
    match get(m, key) {
        Some(Json::String(s)) => Ok(s),
        _ => Err("STREAM_SSE"),
    }
}

fn jint(m: &[(String, Json)], key: &str) -> Result<u64, &'static str> {
    match get(m, key) {
        Some(Json::Number(n)) => n.parse().map_err(|_| "STREAM_SSE"),
        _ => Err("STREAM_SSE"),
    }
}

fn jobj<'j>(m: &'j [(String, Json)], key: &str) -> Result<&'j [(String, Json)], &'static str> {
    match get(m, key) {
        Some(Json::Object(o)) => Ok(o),
        _ => Err("STREAM_SSE"),
    }
}

/// Check a whole Responses event stream (its
/// `Sse`, `Judge` and the tools checks, ported): every event `event: <a
/// known type>` then `data: <JSON with that type>`, sequence numbers
/// rising, `response.created` first with an id and model, items opened
/// and closed in order (a reasoning item's summary sent directly or in a
/// part; a message's one text part; a function call of a declared tool
/// with its exact envelopes and arguments, nothing after it), deltas
/// adding to what each done repeats, and one terminal event whose output
/// holds the call last.
///
/// # Errors
///
/// The refusal's name.
#[allow(clippy::too_many_lines, reason = "one arm an event type")]
pub fn check_stream(body: &[u8], tool_names: &[String]) -> Result<Judged, &'static str> {
    const TYPES: [&str; 22] = [
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.output_item.done",
        "response.content_part.added",
        "response.content_part.done",
        "response.output_text.delta",
        "response.output_text.done",
        "response.refusal.delta",
        "response.refusal.done",
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_part.done",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.done",
        "response.completed",
        "response.incomplete",
        "response.failed",
        "error",
    ];
    let text = core::str::from_utf8(body).map_err(|_| "STREAM_SSE")?;
    if !text.is_empty() && !text.ends_with("\n\n") {
        return Err("STREAM_TERMINAL");
    }
    let mut judged = Judged { events: Vec::new() };
    let mut seq: Option<u64> = None;
    let mut created = false;
    let mut terminal = false;
    let mut open: Option<(u64, JOpen)> = None;
    let mut call: Option<(u64, String)> = None;
    for raw in text.split_terminator("\n\n") {
        if terminal {
            return Err("STREAM_TERMINAL");
        }
        let (first, second) = raw.split_once('\n').ok_or("STREAM_SSE")?;
        let name = first.strip_prefix("event: ").ok_or("STREAM_SSE")?;
        let json = second.strip_prefix("data: ").ok_or("STREAM_SSE")?;
        if name.is_empty() || json.contains('\n') || json.contains('\r') {
            return Err("STREAM_SSE");
        }
        if !TYPES.contains(&name) {
            return Err("STREAM_EVENT_TYPE");
        }
        let value = go_json::parse(json).map_err(|_| "STREAM_SSE")?;
        let Json::Object(m) = &value else {
            return Err("STREAM_SSE");
        };
        for (i, (k, _)) in m.iter().enumerate() {
            if m.iter().take(i).any(|(j, _)| j == k) {
                return Err("STREAM_SSE");
            }
        }
        if jstr(m, "type")? != name {
            return Err("STREAM_SSE");
        }
        let s = jint(m, "sequence_number").map_err(|_| "STREAM_SEQUENCE")?;
        if seq.is_some_and(|last| s <= last) {
            return Err("STREAM_SEQUENCE");
        }
        seq = Some(s);
        if !created {
            let r = jobj(m, "response").map_err(|_| "STREAM_CREATED")?;
            if name != "response.created" || jstr(r, "id").is_err() || jstr(r, "model").is_err() {
                return Err("STREAM_CREATED");
            }
            created = true;
            judged.events.push((name.to_owned(), value));
            continue;
        }
        match name {
            "response.created" => return Err("STREAM_ORDER"),
            "response.in_progress" => {
                if matches!(open, Some((_, JOpen::Call { .. }))) {
                    return Err("STREAM_ORDER");
                }
            }
            "response.output_item.added" => {
                if open.is_some() || call.is_some() {
                    return Err("STREAM_ORDER");
                }
                let item = jobj(m, "item")?;
                let at = jint(m, "output_index")?;
                let o = match jstr(item, "type")? {
                    "function_call" if !tool_names.is_empty() => {
                        if !has_exactly(m, &["type", "sequence_number", "output_index", "item"])
                            || !has_exactly(
                                item,
                                &["type", "id", "status", "call_id", "name", "arguments"],
                            )
                        {
                            return Err("STREAM_SSE");
                        }
                        let (id, call_id, nm) = (
                            jstr(item, "id")?,
                            jstr(item, "call_id")?,
                            jstr(item, "name")?,
                        );
                        if id.is_empty()
                            || call_id.is_empty()
                            || !tool_names.iter().any(|n| n == nm)
                            || jstr(item, "status")? != "in_progress"
                            || !jstr(item, "arguments")?.is_empty()
                        {
                            return Err("STREAM_PART");
                        }
                        JOpen::Call {
                            id: id.to_owned(),
                            call_id: call_id.to_owned(),
                            name: nm.to_owned(),
                            arguments: String::new(),
                            done: false,
                        }
                    }
                    "message" => JOpen::Message { part: None },
                    "reasoning" => {
                        let direct = match get(item, "summary") {
                            Some(Json::Array(a))
                                if a.is_empty()
                                    && jstr(item, "id").is_ok_and(|i| !i.is_empty()) =>
                            {
                                None
                            }
                            _ => Some(false),
                        };
                        JOpen::Reasoning {
                            id: jstr(item, "id").unwrap_or_default().to_owned(),
                            text: String::new(),
                            direct,
                            summary: None,
                        }
                    }
                    _ => return Err("STREAM_PART"),
                };
                open = Some((at, o));
            }
            "response.output_item.done" => {
                let (at, o) = open.take().ok_or("STREAM_ORDER")?;
                let item = jobj(m, "item")?;
                let kind = jstr(item, "type")?;
                let closed = match &o {
                    JOpen::Call {
                        id,
                        call_id,
                        name: nm,
                        arguments,
                        done,
                    } => {
                        if !has_exactly(m, &["type", "sequence_number", "output_index", "item"])
                            || !has_exactly(
                                item,
                                &["type", "id", "status", "call_id", "name", "arguments"],
                            )
                        {
                            return Err("STREAM_SSE");
                        }
                        *done
                            && kind == "function_call"
                            && jstr(item, "id")? == id
                            && jstr(item, "call_id")? == call_id
                            && jstr(item, "name")? == nm
                            && jstr(item, "status")? == "completed"
                            && jstr(item, "arguments")? == arguments
                    }
                    JOpen::Message { part } => kind == "message" && part.is_none(),
                    JOpen::Reasoning {
                        id,
                        text,
                        direct,
                        summary,
                    } => {
                        if *direct == Some(true) {
                            let Some(Json::Array(parts)) = get(item, "summary") else {
                                return Err("STREAM_ORDER");
                            };
                            let [Json::Object(p)] = parts.as_slice() else {
                                return Err("STREAM_ORDER");
                            };
                            if jstr(item, "id")? != id || jstr(p, "type")? != "summary_text" {
                                return Err("STREAM_ORDER");
                            }
                            if jstr(p, "text")? != text {
                                return Err("STREAM_DONE_DIFFERS");
                            }
                        }
                        kind == "reasoning" && summary.is_none()
                    }
                };
                if at != jint(m, "output_index")? || !closed {
                    return Err("STREAM_ORDER");
                }
                if let JOpen::Call { arguments, .. } = o {
                    call = Some((at, arguments));
                }
            }
            "response.content_part.added" | "response.content_part.done" => {
                let adding = name.ends_with("added");
                let kind = jstr(jobj(m, "part")?, "type")?;
                match &mut open {
                    Some((_, JOpen::Message { part })) => {
                        if !matches!(kind, "output_text" | "refusal") {
                            return Err("STREAM_PART");
                        }
                        match (adding, part.as_ref()) {
                            (true, None) => *part = Some(kind.to_owned()),
                            (false, Some(k)) if k == kind => *part = None,
                            _ => return Err("STREAM_ORDER"),
                        }
                    }
                    Some((_, JOpen::Reasoning { .. })) if kind == "reasoning_text" => {}
                    Some((_, JOpen::Reasoning { .. })) => return Err("STREAM_PART"),
                    _ => return Err("STREAM_ORDER"),
                }
            }
            "response.function_call_arguments.delta" | "response.function_call_arguments.done" => {
                if tool_names.is_empty() {
                    return Err("STREAM_EVENT_TYPE");
                }
                let Some((
                    at,
                    JOpen::Call {
                        id,
                        arguments,
                        done,
                        ..
                    },
                )) = &mut open
                else {
                    return Err("STREAM_ORDER");
                };
                if jint(m, "output_index")? != *at {
                    return Err("STREAM_ORDER");
                }
                let delta = name.ends_with("delta");
                let key = if delta { "delta" } else { "arguments" };
                if !has_exactly(
                    m,
                    &["type", "sequence_number", "output_index", "item_id", key],
                ) {
                    return Err("STREAM_SSE");
                }
                if *done || jstr(m, "item_id")? != id {
                    return Err("STREAM_ORDER");
                }
                let piece = jstr(m, key)?;
                if delta {
                    arguments.push_str(piece);
                } else {
                    if piece != arguments {
                        return Err("STREAM_DONE_DIFFERS");
                    }
                    if !arguments_ok(piece) {
                        return Err("STREAM_PART");
                    }
                    *done = true;
                }
            }
            "response.output_text.delta" | "response.output_text.done" => {
                let Some((_, JOpen::Message { part: Some(k) })) = &open else {
                    return Err("STREAM_ORDER");
                };
                if k != "output_text" {
                    return Err("STREAM_ORDER");
                }
                // Text lives in the part: joined below by the caller.
                if name.ends_with("done") {
                    let want = joined_since(&judged, "response.output_text.delta");
                    if jstr(m, "text")? != want {
                        return Err("STREAM_DONE_DIFFERS");
                    }
                } else {
                    jstr(m, "delta")?;
                }
            }
            "response.refusal.delta" | "response.refusal.done" => return Err("STREAM_PART"),
            "response.reasoning_text.delta" | "response.reasoning_text.done" => {
                let Some((_, JOpen::Reasoning { .. })) = &open else {
                    return Err("STREAM_ORDER");
                };
            }
            "response.reasoning_summary_part.added" | "response.reasoning_summary_part.done" => {
                let Some((
                    _,
                    JOpen::Reasoning {
                        summary, direct, ..
                    },
                )) = &mut open
                else {
                    return Err("STREAM_ORDER");
                };
                if *direct == Some(true) {
                    return Err("STREAM_ORDER");
                }
                *direct = Some(false);
                let adding = name.ends_with("added");
                if summary.is_some() == adding {
                    return Err("STREAM_ORDER");
                }
                *summary = adding.then(String::new);
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_summary_text.done" => {
                let Some((
                    at,
                    JOpen::Reasoning {
                        id,
                        text,
                        direct,
                        summary,
                    },
                )) = &mut open
                else {
                    return Err("STREAM_ORDER");
                };
                let delta = name.ends_with("delta");
                let target = if direct.is_none() && delta || *direct == Some(true) {
                    *direct = Some(true);
                    if jint(m, "output_index")? != *at
                        || jstr(m, "item_id")? != id
                        || jint(m, "summary_index")? != 0
                    {
                        return Err("STREAM_ORDER");
                    }
                    text
                } else if let Some(t) = summary {
                    t
                } else {
                    return Err("STREAM_ORDER");
                };
                if delta {
                    target.push_str(jstr(m, "delta")?);
                } else if jstr(m, "text")? != target {
                    return Err("STREAM_DONE_DIFFERS");
                }
            }
            _ => {
                if open.is_some() && name != "error" {
                    return Err("STREAM_ORDER");
                }
                if name != "error" {
                    let r = jobj(m, "response")?;
                    let mut expected = call.take();
                    if let Some(Json::Array(items)) = get(r, "output") {
                        for (at, item) in items.iter().enumerate() {
                            let Json::Object(it) = item else {
                                return Err("STREAM_SSE");
                            };
                            match jstr(it, "type")? {
                                "function_call" => {
                                    let (index, args) = expected.take().ok_or("STREAM_ORDER")?;
                                    if usize::try_from(index).ok() != Some(at)
                                        || at + 1 != items.len()
                                        || jstr(it, "arguments")? != args
                                    {
                                        return Err("STREAM_ORDER");
                                    }
                                }
                                "message" | "reasoning" => {}
                                _ if !tool_names.is_empty() => return Err("STREAM_PART"),
                                _ => {}
                            }
                        }
                    }
                    if expected.is_some() {
                        return Err("STREAM_ORDER");
                    }
                }
                terminal = true;
            }
        }
        judged.events.push((name.to_owned(), value));
    }
    if !terminal {
        return Err("STREAM_TERMINAL");
    }
    Ok(judged)
}

/// The deltas of `name` since the last `response.content_part.added`.
fn joined_since(j: &Judged, name: &str) -> String {
    let mut s = String::new();
    for (n, v) in j.events.iter().rev() {
        if n == "response.content_part.added" {
            break;
        }
        if n == name
            && let Json::Object(m) = v
            && let Some(Json::String(t)) = get(m, "delta")
        {
            s.insert_str(0, t);
        }
    }
    s
}

// ---- the warm prefix ----

/// The warm-prefix plan for one prompt: restore checkpoint `slot` (none:
/// start from position 0) and prefill the prompt from `from`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixPlan {
    /// The checkpoint to restore.
    pub slot: Option<usize>,
    /// The prompt's tokens taken from the warm prefix.
    pub from: usize,
}

/// The tokens a model's global rows hold (`live`: rows `0..live.len()`)
/// and the positions of checkpoints taken on those rows.
#[derive(Clone, Debug, Default)]
pub struct PrefixCache {
    live: Vec<u32>,
    slots: Vec<Option<(usize, u64)>>,
    clock: u64,
}

impl PrefixCache {
    /// No rows held, `slots` empty checkpoints.
    #[must_use]
    pub fn new(slots: usize) -> Self {
        PrefixCache {
            live: Vec::new(),
            slots: vec![None; slots],
            clock: 0,
        }
    }

    /// The tokens the rows hold.
    #[must_use]
    pub fn live(&self) -> &[u32] {
        &self.live
    }

    /// Each checkpoint's position (`None`: empty).
    #[must_use]
    pub fn positions(&self) -> Vec<Option<usize>> {
        self.slots.iter().map(|s| s.map(|(at, _)| at)).collect()
    }

    /// The plan for `prompt`: the checkpoint at the longest position at
    /// most the prompt's shared prefix with the live tokens and below the
    /// prompt's end (its last token must run for its logits). Checkpoints
    /// past the shared prefix no longer match the rows and are dropped; the
    /// live tokens are cut to the plan's start (the prefill overwrites the
    /// rows from there).
    pub fn plan(&mut self, prompt: &[u32]) -> PrefixPlan {
        let lcp = self
            .live
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        for s in &mut self.slots {
            if s.is_some_and(|(at, _)| at > lcp) {
                *s = None;
            }
        }
        let best = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.map(|(at, _)| (i, at)))
            .filter(|&(_, at)| at < prompt.len())
            .max_by_key(|&(_, at)| at);
        self.clock += 1;
        let plan = match best {
            Some((i, at)) => {
                if let Some(Some((_, used))) = self.slots.get_mut(i) {
                    *used = self.clock;
                }
                PrefixPlan {
                    slot: Some(i),
                    from: at,
                }
            }
            None => PrefixPlan {
                slot: None,
                from: 0,
            },
        };
        self.live.truncate(plan.from);
        plan
    }

    /// `prompt` prefilled: the rows hold it. The checkpoint to save the
    /// prompt's end into (one at that position already, else an empty one,
    /// else the least recently used), now at that position; `None` with no
    /// checkpoints.
    pub fn prefilled(&mut self, prompt: &[u32]) -> Option<usize> {
        self.checkpoint_at(prompt)
    }

    /// Save the state at the current prefill boundary, retaining earlier
    /// checkpoints until a later prompt diverges or the slot limit evicts one.
    pub fn checkpoint_at(&mut self, prefix: &[u32]) -> Option<usize> {
        prefix.clone_into(&mut self.live);
        let at = prefix.len();
        self.clock += 1;
        let i = self
            .slots
            .iter()
            .position(|s| s.is_some_and(|(p, _)| p == at))
            .or_else(|| self.slots.iter().position(Option::is_none))
            .or_else(|| {
                self.slots
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, s)| s.map_or(0, |(_, used)| used))
                    .map(|(i, _)| i)
            })?;
        if let Some(s) = self.slots.get_mut(i) {
            *s = Some((at, self.clock));
        }
        Some(i)
    }

    /// The decode stepped `tokens` (the rows hold them after the prompt).
    pub fn stepped(&mut self, tokens: &[u32]) {
        self.live.extend_from_slice(tokens);
    }

    /// Forget everything (after a failure: the rows are unknown).
    pub fn forget(&mut self) {
        self.live.clear();
        self.slots.fill(None);
    }
}

// ---- the model and the server ----

/// What a generation reports.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Generated {
    /// The prompt's tokens taken from the warm prefix.
    pub cached_tokens: usize,
    /// Milliseconds from the call to the first token.
    pub first_token_ms: f64,
    /// Tokens generated.
    pub tokens: usize,
    /// Milliseconds decoding after the first token.
    pub decode_ms: f64,
    /// Whether an end token stopped it (the last token handed out).
    pub ended: bool,
}

/// Prompt & output streaming dialect spoken by a [`Model`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PromptDialect {
    /// Inkling 2 (`<|thought|>...<|/thought|>`, Ollama's `Inkling2Parser`).
    #[default]
    Inkling2,
    /// Qwen 3.5 / Bonsai 2.5 (`<think>...</think>`, `<tool_call>...</tool_call>`).
    Qwen35,
    /// Mistral v15 / `NemoChonk` (`[THINK]...[/THINK]`, `[TOOL_CALLS]name[ARGS]{...}`).
    MistralV15,
}

/// Cumulative speculative decoding counters reported by a serving engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    /// Total draft tokens proposed across speculative rounds.
    pub drafted: u64,
    /// Total draft tokens accepted losslessly by the target model.
    pub accepted: u64,
    /// Total speculative verification rounds executed.
    pub rounds: u64,
}

/// Events delivered to the HTTP streaming sink by [`Model::generate_cancellable`].
#[derive(Clone, Copy, Debug)]
pub enum StreamSinkEvent<'a> {
    /// Liveness / client-disconnect poll during prefill (not counted as a token).
    Poll,
    /// One generated token's bytes plus optional vocabulary special-token flag.
    Token(&'a [u8], Option<bool>),
    /// One generated token's bytes, optional special-token flag, and its
    /// exact `f64` log-probability record (`logprobs: true`).
    TokenLogprob(&'a [u8], Option<bool>, &'a TokenLogprob),
    /// Synthetic framing bytes appended by a reply wrapper (e.g. `--plain-reply`
    /// closing JSON) streamed without counting as an extra generated token.
    WrapBytes(&'a [u8]),
}

/// A model the server runs.
pub trait Model {
    /// Which prompt/output dialect this model speaks (default: [`PromptDialect::Inkling2`]).
    fn dialect(&self) -> PromptDialect {
        PromptDialect::Inkling2
    }

    /// Render a checked [`Turn`] into the model's prompt text. Defaults to
    /// [`Turn::render`] (Inkling 2).
    ///
    /// # Errors
    ///
    /// An [`HttpError`] if the turn cannot be rendered.
    fn render_turn(&self, turn: &Turn) -> Result<String, HttpError> {
        turn.render()
    }

    /// The prompt's token ids.
    ///
    /// # Errors
    ///
    /// The reason.
    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String>;

    /// Tokenize a checked [`Turn`] while isolating trusted template framing from
    /// untrusted message content, tool declarations, and tool-call arguments.
    /// Models with real tokenizers MUST override this to encode caller text with
    /// special/added-token matching disabled. Defaults to [`Self::tokenize`].
    ///
    /// # Errors
    ///
    /// The reason.
    fn tokenize_turn(&self, _turn: &Turn, rendered: &str) -> Result<Vec<u32>, String> {
        self.tokenize(rendered)
    }

    /// Verified system/tool prefix of the tokens passed to generation.
    fn system_prefix_len(&self, _turn: &Turn, _prompt_tokens: &[u32]) -> Option<usize> {
        None
    }

    /// Set the system prefix boundary for the upcoming generation.
    fn set_system_prefix_hint(&mut self, _prefix_len: Option<usize>) {}

    /// Whether this backend enforces strict prefix-cache isolation for non-zero
    /// `X-Slipstone-Scope` digests. Backends returning `false` fail closed with
    /// HTTP `501 Not Implemented` when a caller supplies a non-zero scope header.
    fn supports_scope_isolation(&self) -> bool {
        false
    }

    /// Set the caller's opaque 32-byte isolation scope digest (`X-Slipstone-Scope`)
    /// for prefix-cache and `.slipsnap` isolation on the upcoming generation.
    fn set_scope_digest(&mut self, _scope_digest: [u8; 32]) {}

    /// Whether this backend enforces per-request `X-Slipstone-Cache-Policy`
    /// (`private` / `public-system-only` / `bypass`). Backends returning `false`
    /// fail closed with HTTP `501 cache_policy_unsupported` for non-default policies.
    fn supports_cache_policy(&self) -> bool {
        false
    }

    /// Set the caller's prefix-cache isolation policy for the upcoming generation.
    fn set_cache_policy(&mut self, _policy: CachePolicy) {}

    /// Whether this backend supports per-request hot-swap `LoRA` adapters via
    /// `X-Slipstone-Adapter`. Backends returning `false` fail closed with HTTP
    /// `501 adapter_unsupported`.
    fn supports_adapters(&self) -> bool {
        false
    }

    /// Optional content-addressed SHA-256 fingerprint of the immutable base
    /// model checkpoint, emitted on `X-Slipstone-Base-Digest` response headers.
    fn base_digest(&self) -> Option<[u8; 32]> {
        None
    }

    /// Resolve and bind (or clear when `None`) the active `LoRA` adapter for the
    /// upcoming generation. Returns `Ok(Some(adapter_digest))` when an adapter
    /// is bound, or `Ok(None)` when running pure base weights.
    ///
    /// # Errors
    ///
    /// Returns [`HttpError`] (`501` if unsupported, `404` if not found, `400`
    /// if malformed/incompatible).
    fn resolve_adapter(&mut self, selector: Option<&str>) -> Result<Option<[u8; 32]>, HttpError> {
        match selector {
            None => Ok(None),
            Some(_) => Err(http_err(
                501,
                "adapter_unsupported",
                "X-Slipstone-Adapter is not supported by this backend",
            )),
        }
    }

    /// Count of `LoRA` adapters currently cached in memory (for `GET /v1/stats`).
    fn loaded_adapters(&self) -> usize {
        0
    }

    /// Whether this backend enforces `Vosti` / `SamePath` deterministic execution
    /// (single-token prefill, disabled speculation, fixed default seed, and
    /// deterministic tie-breaking). Backends returning `false` refuse startup
    /// when [`ServeConfig::deterministic`] is enabled.
    fn supports_deterministic(&self) -> bool {
        false
    }

    /// Enable or disable `Vosti` / `SamePath` deterministic execution (fixed
    /// single-path reduction order, no cross-request adaptive draft state, fixed
    /// default seed, deterministic ascending-ID tie-breaking).
    fn set_deterministic(&mut self, _enabled: bool) {}

    /// Whether this backend computes exact per-token log-probabilities
    /// (`logprobs: true`, `top_logprobs: 0..=20`) for `/v1/chat/completions`.
    fn supports_logprobs(&self) -> bool {
        false
    }

    /// Configure per-token log-probability capture for the upcoming generation.
    /// `None` disables logprobs; `Some(k)` captures the chosen token's logprob
    /// and the top `k` (`0..=20`) vocabulary alternatives.
    fn set_logprobs_request(&mut self, _top_k: Option<usize>) {}

    /// Greedy generation after `prompt`, to `max` tokens or an end token,
    /// each token handed to `emit` once as it is chosen, with its bytes (an
    /// end token's none); `emit` returning `false` stops it. With a
    /// `guide` (a structured answer), each token is instead the
    /// highest-scoring one the guide allows ([`AnswerGuide::pick`] over the
    /// step's logits), a step at a time; without one, the model's own
    /// path (speculative or not) is unchanged.
    ///
    /// # Errors
    ///
    /// The reason (a guide that allows no token among them).
    fn generate(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: Option<&mut AnswerGuide>,
        emit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Generated, String>;

    /// Like [`Model::generate`], with an optional thinking-token budget frame
    /// and configuration so the engine can cleanly force-close runaway
    /// thinking without re-prefilling the prompt. The default delegates to
    /// [`Model::generate`].
    ///
    /// # Errors
    ///
    /// As [`Model::generate`].
    fn generate_with_think(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: Option<&mut AnswerGuide>,
        _think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        emit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Generated, String> {
        self.generate(prompt, max, guide, emit)
    }

    /// Like [`Model::generate_with_think`], with an optional per-token
    /// special-token flag (`Some(true)` for a vocabulary special/control
    /// token, `Some(false)` for an ordinary text token, `None` when the
    /// backend does not distinguish them). The default delegates to
    /// [`Model::generate_with_think`] with `None`.
    ///
    /// # Errors
    ///
    /// As [`Model::generate`].
    fn generate_with_tokens(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: Option<&mut AnswerGuide>,
        think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        emit: &mut dyn FnMut(&[u8], Option<bool>) -> bool,
    ) -> Result<Generated, String> {
        self.generate_with_think(prompt, max, guide, think, &mut |piece| emit(piece, None))
    }

    /// Like [`Model::generate_with_tokens`], receiving [`StreamSinkEvent`] so
    /// long prefills can poll client disconnect ([`StreamSinkEvent::Poll`])
    /// without counting as emitted output tokens or disturbing session storage.
    ///
    /// # Errors
    ///
    /// As [`Model::generate`].
    fn generate_cancellable(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: Option<&mut AnswerGuide>,
        think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        sink: &mut dyn FnMut(StreamSinkEvent<'_>) -> bool,
    ) -> Result<Generated, String> {
        self.generate_with_tokens(prompt, max, guide, think, &mut |piece, is_special| {
            sink(StreamSinkEvent::Token(piece, is_special))
        })
    }

    /// The prompt for the next [`Model::generate`], each of `images`'
    /// markers (one `<|unused_200054|>` token an image, in order) widened
    /// to that image's rows, the images made ready for it. Every request
    /// calls it (with none, a model drops what an earlier one left). The
    /// default: no vision, so any image is refused.
    ///
    /// # Errors
    ///
    /// The reason (an image this model cannot take).
    fn expand_images(
        &mut self,
        tokens: Vec<u32>,
        images: &[DataUrlImage],
    ) -> Result<Vec<u32>, String> {
        if images.is_empty() {
            Ok(tokens)
        } else {
            Err("images are not supported by this engine".to_owned())
        }
    }

    /// Drop what [`Model::expand_images`] made ready for a request refused
    /// after it (its context, its stream), so nothing it encoded waits for
    /// the next request. The default holds nothing.
    fn discard_images(&mut self) {}

    /// Select standard (`false`) or fast-mode (`true`, e.g. concise delta)
    /// weights for the upcoming generation. The default ignores it.
    fn set_fast_mode(&mut self, _fast: bool) {}

    /// The request's sampling ([`Turn::sampling`]) for the generations that
    /// follow, until the next call (every request makes one, right before
    /// its generation). Fields left out keep the model's own decoding. Every
    /// serving engine takes it; the default (a stand-in that writes scripted
    /// tokens) keeps nothing.
    fn set_sampling(&mut self, _sampling: &SamplingOptions) {}

    /// Whether this model records exact generated token IDs and can tokenize
    /// follow-up delta messages for `/v1/responses` `store: true` /
    /// `previous_response_id` token-ID session resumption. Defaults to `false`.
    fn supports_token_sessions(&self) -> bool {
        false
    }

    /// Exact generated token IDs emitted by the most recent generation (in
    /// emission order, excluding any un-emitted speculative overshoot).
    /// Defaults to `None`.
    fn last_generated_tokens(&self) -> Option<&[u32]> {
        None
    }

    /// Exact token boundary of the immutable session prefix (leading BOS,
    /// tool declarations, system messages of any length, and dialect-specific
    /// session headers such as Inkling 2's reasoning effort frame) that must
    /// never be dropped by watermark soft context rollover. Unlike
    /// [`Self::system_prefix_len`], this has no 16-token cache-eligibility floor.
    ///
    /// Returns `None` when a required immutable prefix cannot be verified
    /// against `prompt_tokens`; soft context rollover fails closed in that case.
    fn session_prefix_len(&self, turn: &Turn, prompt_tokens: &[u32]) -> Option<usize> {
        let has_prefix = !turn.tools.is_empty()
            || turn
                .messages
                .iter()
                .any(|m| matches!(m.role.as_str(), "system" | "developer"))
            || self.dialect() == PromptDialect::Inkling2;
        match self.system_prefix_len(turn, prompt_tokens) {
            Some(n) => Some(n),
            None if !has_prefix => Some(self.bos_prefix_len(prompt_tokens)),
            None => None,
        }
    }

    /// Number of leading BOS tokens prepended to every prompt when no explicit
    /// system/tools prefix exists (default `0`). Used by watermark soft context
    /// rollover so leading BOS framing is preserved when `system_prefix_len` is `None`.
    fn bos_prefix_len(&self, _prompt: &[u32]) -> usize {
        0
    }

    /// Render and tokenize ONLY the delta follow-up messages of `turn` (with
    /// NO BOS token and with trusted control framing isolated from untrusted
    /// text) to append onto a stored session's token-ID prefix. Returns
    /// `(delta_prompt_text, delta_tokens)`.
    ///
    /// # Errors
    ///
    /// `400` if token-ID delta resumption is unsupported or rendering fails.
    fn tokenize_delta(
        &self,
        _need_end_sampling: bool,
        _turn: &Turn,
    ) -> Result<(String, Vec<u32>), HttpError> {
        Err(http_err(
            400,
            "unsupported",
            "token-ID session resumption is not supported by this model",
        ))
    }

    /// Tokenize a follow-up `/v1/responses` turn (`previous_response_id`) and
    /// return `(delta_text, delta_tokens, turn_start_offset)`:
    /// - When `after_system_only` is `false`, `need_end_sampling` closes the
    ///   preceding assistant turn if needed and `turn_start_offset` is
    ///   `Some(offset)` giving the exact verified start of the new user/tool
    ///   turn inside `delta_tokens`, or `None` if a closing prefix could not
    ///   be verified (failing closed by not recording a rollover cut).
    /// - When `after_system_only` is `true` (soft context rollover dropped all
    ///   prior non-system turns and starts directly after the closed system
    ///   prefix or BOS), omit leading assistant-closing tokens and return
    ///   `Some(0)`.
    ///
    /// # Errors
    ///
    /// `400` if token-ID delta resumption is unsupported or rendering fails.
    fn tokenize_delta_for_session(
        &self,
        need_end_sampling: bool,
        after_system_only: bool,
        turn: &Turn,
    ) -> Result<(String, Vec<u32>, Option<usize>), HttpError> {
        let close = need_end_sampling && !after_system_only;
        let (text, tokens) = self.tokenize_delta(close, turn)?;
        Ok((text, tokens, (!close).then_some(0)))
    }

    /// Optional cumulative speculative decoding counters for `GET /v1/stats`.
    fn speculative_stats(&self) -> Option<SpeculativeStats> {
        None
    }

    /// Optional GPU VRAM telemetry `(used_bytes, total_bytes)` for `GET /v1/stats`.
    fn gpu_memory(&self) -> Option<(u64, u64)> {
        None
    }

    /// Optional prefix-snapshot cache / `.slipsnap` telemetry for `GET /v1/stats`.
    fn snapshot_stats(&self) -> Option<crate::snapshot::SnapshotCacheStats> {
        None
    }
}

/// Waiting requests allowed by default.
pub const DEFAULT_MAX_QUEUE: usize = 8;

/// Maximum waiting requests, leaving connection slots for health and models.
pub const MAX_QUEUE_LIMIT: usize = 32;

/// Default time a request may spend waiting for the model.
pub const DEFAULT_QUEUE_TIMEOUT: Duration = Duration::from_secs(60);

/// Maximum interval between TCP disconnect checks while waiting.
const QUEUE_POLL: Duration = Duration::from_millis(50);

/// Parse the CLI's maximum waiting queue size.
///
/// # Errors
///
/// The value is outside the supported range.
pub fn parse_max_queue(value: &str) -> Result<usize, String> {
    value
        .parse()
        .ok()
        .filter(|&n| n <= MAX_QUEUE_LIMIT)
        .ok_or_else(|| format!("--max-queue: expected 0..={MAX_QUEUE_LIMIT}"))
}

/// Maximum queue wait timeout accepted on the command line (one hour).
pub const MAX_QUEUE_TIMEOUT_SECS: u64 = 3_600;

/// Maximum stored token-ID sessions accepted on the command line.
pub const MAX_SESSIONS_LIMIT: usize = 256;

/// Parse the CLI's maximum stored token-ID session count (`0` keeps the server
/// strictly stateless).
///
/// # Errors
///
/// The value is outside `0..=MAX_SESSIONS_LIMIT`.
pub fn parse_max_sessions(value: &str) -> Result<usize, String> {
    value
        .parse()
        .ok()
        .filter(|&n| n <= MAX_SESSIONS_LIMIT)
        .ok_or_else(|| format!("--max-sessions: expected 0..={MAX_SESSIONS_LIMIT}"))
}

/// Maximum soft-reset watermark / keep-tail token count accepted on the CLI.
pub const MAX_SOFT_RESET_TOKENS: usize = 4_194_304;

/// Parse `--soft-reset-watermark <tokens>` (`0` disables soft context rollover).
///
/// # Errors
///
/// The value is outside `0..=MAX_SOFT_RESET_TOKENS`.
pub fn parse_soft_reset_watermark(value: &str) -> Result<usize, String> {
    value
        .parse()
        .ok()
        .filter(|&n| n <= MAX_SOFT_RESET_TOKENS)
        .ok_or_else(|| format!("--soft-reset-watermark: expected 0..={MAX_SOFT_RESET_TOKENS}"))
}

/// Parse `--soft-reset-keep-tail <tokens>` (`0` uses half the watermark when
/// rollover is enabled).
///
/// # Errors
///
/// The value is outside `0..=MAX_SOFT_RESET_TOKENS`.
pub fn parse_soft_reset_keep_tail(value: &str) -> Result<usize, String> {
    value
        .parse()
        .ok()
        .filter(|&n| n <= MAX_SOFT_RESET_TOKENS)
        .ok_or_else(|| format!("--soft-reset-keep-tail: expected 0..={MAX_SOFT_RESET_TOKENS}"))
}

/// Effective tail token budget retained after the preserved system/BOS prefix
/// when watermark soft context rollover triggers (`0` when disabled).
#[must_use]
pub const fn effective_soft_reset_keep_tail(watermark: usize, keep_tail: usize) -> usize {
    if watermark == 0 {
        0
    } else if keep_tail > 0 {
        keep_tail
    } else if watermark >= 2 {
        watermark >> 1
    } else {
        1
    }
}

/// Validate `--soft-reset-watermark` / `--soft-reset-keep-tail` against context
/// and session limits, failing closed on any contradictory configuration.
///
/// # Errors
///
/// Returns a descriptive error if the soft-reset parameters are inconsistent.
pub fn validate_soft_reset(
    watermark: usize,
    keep_tail: usize,
    ctx_size: usize,
    max_sessions: usize,
    embed_only: bool,
) -> Result<(), String> {
    if watermark == 0 {
        if keep_tail > 0 {
            return Err("--soft-reset-keep-tail requires --soft-reset-watermark > 0".to_owned());
        }
        return Ok(());
    }
    if embed_only {
        return Err("--soft-reset-watermark is not supported in embedding-only mode".to_owned());
    }
    if max_sessions == 0 {
        return Err("--soft-reset-watermark requires --max-sessions > 0".to_owned());
    }
    if watermark >= ctx_size {
        return Err(format!(
            "--soft-reset-watermark ({watermark}) must be less than --ctx-size ({ctx_size})"
        ));
    }
    if keep_tail >= watermark {
        return Err(format!(
            "--soft-reset-keep-tail ({keep_tail}) must be less than --soft-reset-watermark ({watermark})"
        ));
    }
    Ok(())
}

/// Parse the CLI's TTFT timing-channel floor in whole milliseconds.
///
/// # Errors
///
/// The value is outside `0..=MAX_PREFIX_TIMING_FLOOR_MS`.
pub fn parse_prefix_timing_floor_ms(value: &str) -> Result<u64, String> {
    value
        .parse()
        .ok()
        .filter(|&n| n <= MAX_PREFIX_TIMING_FLOOR_MS)
        .ok_or_else(|| {
            format!("--prefix-timing-floor-ms: expected 0..={MAX_PREFIX_TIMING_FLOOR_MS}")
        })
}

/// Parse the CLI's queue timeout in whole seconds.
///
/// # Errors
///
/// The value is outside `1..=MAX_QUEUE_TIMEOUT_SECS`.
pub fn parse_queue_timeout(value: &str) -> Result<Duration, String> {
    value
        .parse()
        .ok()
        .filter(|&n| (1..=MAX_QUEUE_TIMEOUT_SECS).contains(&n))
        .map(Duration::from_secs)
        .ok_or_else(|| format!("--queue-timeout-s: expected 1..={MAX_QUEUE_TIMEOUT_SECS} seconds"))
}

/// Exact token-prefix boundary verification with no cache-eligibility minimum
/// length. Used for short assistant-closing markers (`<|im_end|>\n`,
/// `<|content_model_end_sampling|>`) and short immutable session prefixes.
#[must_use]
pub fn exact_prefix_len(prefix: &[u32], prompt: &[u32]) -> Option<usize> {
    (!prefix.is_empty() && prefix.len() <= prompt.len() && prompt.starts_with(prefix))
        .then_some(prefix.len())
}

/// Token boundary of a rendered system frame, verified against the actual
/// prompt. Tokenization may merge across a boundary, so a text match alone
/// is insufficient.
#[must_use]
pub fn verified_prefix_len(prefix: &[u32], prompt: &[u32]) -> Option<usize> {
    (prefix.len() >= 16 && prefix.len() < prompt.len() && prompt.starts_with(prefix))
        .then_some(prefix.len())
}

/// Verify the complete immutable session prefix (BOS + tools + leading system
/// messages of any length + reasoning effort frame) for an Inkling 2 model.
#[must_use]
pub fn inkling_session_prefix_len_segments(
    turn: &Turn,
    prompt: &[u32],
    tokenize: impl FnOnce(&[PromptSegment]) -> Result<Vec<u32>, String>,
) -> Option<usize> {
    let segments = Inkling2Renderer::new(false)
        .render_session_prefix_segments(&turn.messages, &turn.tools, turn.think().as_ref())
        .ok()?;
    let ids = tokenize(&segments).ok()?;
    exact_prefix_len(&ids, prompt).filter(|&n| n < prompt.len())
}

/// Verify the leading system/tool boundary for an Inkling 2 model.
#[must_use]
pub fn inkling_system_prefix_len(
    turn: &Turn,
    prompt: &[u32],
    tokenize: impl FnOnce(&str) -> Result<Vec<u32>, String>,
) -> Option<usize> {
    let (system, _) = Inkling2Renderer::default()
        .render_system_prefix(&turn.messages, &turn.tools)
        .ok()?;
    if system.is_empty() {
        return None;
    }
    verified_prefix_len(&tokenize(&system).ok()?, prompt)
}

/// Verify the leading system/tool boundary for an Inkling 2 model using
/// control/text segments so the prefix matches segment-tokenized prompts.
#[must_use]
pub fn inkling_system_prefix_len_segments(
    turn: &Turn,
    prompt: &[u32],
    tokenize: impl FnOnce(&[PromptSegment]) -> Result<Vec<u32>, String>,
) -> Option<usize> {
    let (system, _) = Inkling2Renderer::default()
        .render_system_prefix_segments(&turn.messages, &turn.tools)
        .ok()?;
    if system.is_empty() {
        return None;
    }
    verified_prefix_len(&tokenize(&system).ok()?, prompt)
}

/// The server's settings.
#[derive(Clone, Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent orthogonal server capability flags (speculative, vision, public_system_cache, deterministic)"
)]
pub struct ServeConfig {
    /// The model's alias (requests name it).
    pub alias: String,
    /// Optional second alias backed by zero-reload delta weights (e.g.
    /// `inkling-2-mini-concise` `wo_ud` layers); requests naming it set
    /// [`Turn::fast_mode`].
    pub fast_alias: Option<String>,
    /// The context the prompt and its output must fit.
    pub ctx_size: usize,
    /// The highest `max_output_tokens` taken.
    pub max_output_tokens: usize,
    /// Whether the model decodes speculatively (reported by `/health`).
    pub speculative: bool,
    /// Whether requests may carry images ([`parse_turn_with`]): the model
    /// has its vision tower.
    pub vision: bool,
    /// Server-side thinking-token cap (when enabled, force-closes runaway
    /// thinking so room remains for the visible answer).
    pub think_budget: ThinkBudgetConfig,
    /// The bearer token every route but `GET /health` wants, when set.
    pub api_key: Option<String>,
    /// Waiting requests allowed. Zero refuses overlap immediately.
    pub max_queue: usize,
    /// Time allowed to wait after the request is validated.
    pub queue_timeout: Duration,
    /// Maximum stored `/v1/responses` token-ID sessions for `store: true` and
    /// `previous_response_id` resumption (LRU-evicted). Zero (the default)
    /// keeps the server strictly stateless and refuses `store: true`.
    pub max_sessions: usize,
    /// Opt-in prompt-token watermark for `/v1/responses` soft context rollover
    /// (`--soft-reset-watermark`, `0` = off). When a resumed session exceeds
    /// this token count (or would overflow `ctx_size`), older complete turns
    /// past the preserved system/BOS prefix are dropped cleanly along recorded
    /// turn boundaries while keeping active tool-call turns intact.
    pub soft_reset_watermark: usize,
    /// Target recent-turn tail token budget retained after the preserved
    /// system/BOS prefix during a soft context rollover (`--soft-reset-keep-tail`,
    /// `0` defaults to `soft_reset_watermark / 2` when rollover is enabled).
    pub soft_reset_keep_tail: usize,
    /// Optional `x402` v2 payment seller middleware (strictly off by default).
    pub x402: Option<crate::x402::X402Config>,
    /// Opt-in public system-prompt-only prefix cache tier for callers passing
    /// `X-Slipstone-Cache-Policy: public-system-only` (default `false`).
    pub public_system_cache: bool,
    /// Optional minimum TTFT floor in milliseconds (`--prefix-timing-floor-ms`,
    /// `0..=60000`) to pad fast prefix-cache hits against timing-channel probes.
    pub prefix_timing_floor_ms: u64,
    /// Full-stack `SamePath` deterministic execution mode
    /// (`--deterministic`, Bonsai CUDA & Metal, default `false`).
    pub deterministic: bool,
    /// Optional public alias of a co-hosted or standalone embedding model
    /// (`--embed-model`), exposed on `GET /v1/models` and `POST /v1/embeddings`.
    pub embed_alias: Option<String>,
    /// Native output dimensionality of the configured embedding model (e.g. `768`).
    pub embed_dim: Option<usize>,
    /// Active execution backend label of the configured embedding model.
    pub embed_backend: Option<String>,
    /// True when serving `--embed-model` standalone without a generation `--model`
    /// (`/v1/responses` and `/v1/chat/completions` return `501 generation_unsupported`).
    pub embed_only: bool,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            alias: String::new(),
            fast_alias: None,
            ctx_size: 262_144,
            max_output_tokens: 16_384,
            speculative: false,
            vision: false,
            think_budget: default_think_budget(),
            api_key: None,
            max_queue: DEFAULT_MAX_QUEUE,
            queue_timeout: DEFAULT_QUEUE_TIMEOUT,
            max_sessions: 0,
            soft_reset_watermark: 0,
            soft_reset_keep_tail: 0,
            x402: None,
            public_system_cache: false,
            prefix_timing_floor_ms: 0,
            deterministic: false,
            embed_alias: None,
            embed_dim: None,
            embed_backend: None,
            embed_only: false,
        }
    }
}

/// Placeholder [`Model`] implementation used when running `slipstone serve` in
/// standalone embedding-only mode (`--embed-model` without `--model`).
#[derive(Clone, Copy, Debug, Default)]
pub struct EmbedOnlyModel;

impl Model for EmbedOnlyModel {
    fn tokenize(&self, _text: &str) -> Result<Vec<u32>, String> {
        Err("server is running in embedding-only mode without --model".to_owned())
    }

    fn generate(
        &mut self,
        _prompt: &[u32],
        _max: usize,
        _guide: Option<&mut AnswerGuide>,
        _emit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Generated, String> {
        Err("server is running in embedding-only mode without --model".to_owned())
    }
}

/// One completed `/v1/responses` turn stored as its exact token-ID sequence so
/// follow-up turns resume with zero re-tokenization and zero BPE drift.
#[derive(Clone, Debug)]
struct SessionEntry {
    id: String,
    scope_digest: [u8; 32],
    fast_mode: bool,
    dialect: PromptDialect,
    tokens: Vec<u32>,
    ended_eos: bool,
    tools: Vec<Tool>,
    tool_names: Vec<String>,
    tool_docs: Vec<String>,
    effort: Option<String>,
    system_prefix_len: Option<usize>,
    /// Leading prefix tokens always preserved across soft context rollovers
    /// (`session_prefix_len` if present, otherwise leading BOS length).
    preserved_prefix_len: usize,
    /// Whether this session has a verified immutable prefix boundary safe for
    /// watermark soft context rollover (fails closed to `false` if a turn had
    /// system/tools/effort framing whose token boundary could not be verified).
    can_soft_reset: bool,
    /// Strictly ascending token offsets (`preserved_prefix_len < b < tokens.len()`)
    /// marking clean user-turn starts safe for soft context rollover without
    /// tearing framing or severing tool calls from tool outputs.
    turn_boundaries: Vec<usize>,
    /// `(call_id, tool_name, token_offset)` recorded for each emitted/replayed
    /// tool call so soft rollover never severs an active call from its output
    /// and prunes unanswered calls from evicted turns.
    call_names: Vec<(String, String, usize)>,
    answered_call_ids: Vec<String>,
    last_used: u64,
}

/// Bounded LRU store of token-ID sessions owned on the model thread.
#[derive(Debug, Default)]
struct SessionStore {
    cap: usize,
    clock: u64,
    entries: Vec<SessionEntry>,
}

impl SessionStore {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            clock: 0,
            entries: Vec::new(),
        }
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn get(&self, id: &str) -> Option<&SessionEntry> {
        self.entries.iter().find(|e| e.id == id)
    }

    fn touch(&mut self, id: &str) {
        let now = self.tick();
        if let Some(entry) = self.entries.iter_mut().find(|e| e.id == id) {
            entry.last_used = now;
        }
    }

    fn insert(&mut self, mut entry: SessionEntry) {
        if self.cap == 0 {
            return;
        }
        entry.last_used = self.tick();
        if let Some(existing) = self.entries.iter_mut().find(|e| e.id == entry.id) {
            *existing = entry;
            return;
        }
        if self.entries.len() >= self.cap
            && let Some((lru_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
        {
            self.entries.swap_remove(lru_idx);
        }
        self.entries.push(entry);
    }
}

/// Per-generation telemetry returned by [`stream_generation`].
struct GenMetrics {
    cached_tokens: usize,
    emitted: usize,
    first_token_ms: f64,
    decode_ms: f64,
}

/// Output of [`stream_generation`]: liveness, optional completed session, and
/// telemetry counters.
struct StreamOutcome {
    alive: bool,
    parser_failed: bool,
    completed_session: Option<CompletedSession>,
    metrics: Option<GenMetrics>,
    timing_padded: bool,
}

struct CompletedSession {
    id: String,
    gen_tokens: Vec<u32>,
    ended_eos: bool,
    system_prefix_len: Option<usize>,
    last_call: Option<(String, String)>,
}

#[derive(Debug, Default)]
struct QueueState {
    running: bool,
    waiting: VecDeque<u64>,
    shutting_down: bool,
    next_id: u64,
    max_queue: usize,
}

impl QueueState {
    fn is_full(&self) -> bool {
        (self.running || !self.waiting.is_empty()) && self.waiting.len() >= self.max_queue
    }
}

#[derive(Debug)]
struct ProxyClientProbe {
    public_client: TcpStream,
    disconnected: AtomicBool,
}

/// Retained liveness probe for one generation connection, combining the direct
/// TCP socket with any in-process front-proxy public client probe so
/// pre-settlement disconnect checks remain valid across proxy teardown.
#[derive(Clone, Debug, Default)]
pub struct PeerProbe {
    proxy: Option<Arc<ProxyClientProbe>>,
}

impl PeerProbe {
    /// Whether `stream` or its retained front-proxy public client probe has
    /// disconnected (including latched proxy teardown).
    #[must_use]
    pub fn disconnected(&self, stream: &TcpStream) -> bool {
        if sys::peer_disconnected(stream) {
            return true;
        }
        self.proxy.as_ref().is_some_and(|p| {
            p.disconnected.load(Ordering::Acquire) || sys::peer_disconnected(&p.public_client)
        })
    }
}

/// One model lease and a bounded FIFO of validated requests, plus optional
/// in-process front-proxy public-client liveness probes (used by the Metal
/// `--mmproj` vision front so pre-settlement disconnect checks observe the
/// public client socket directly with zero polling delay).
#[derive(Debug)]
pub struct ServeQueue {
    state: Mutex<QueueState>,
    ready: Condvar,
    proxy_clients: Mutex<HashMap<SocketAddr, (u64, Arc<ProxyClientProbe>)>>,
    proxy_client_count: AtomicUsize,
    proxy_next_id: AtomicU64,
}

/// RAII registration of an in-process front proxy's public client socket
/// keyed by the loopback upstream socket's local address and monotonic id.
#[derive(Debug)]
pub struct ProxyClientGuard<'a> {
    queue: &'a ServeQueue,
    upstream_local: SocketAddr,
    id: u64,
    probe: Arc<ProxyClientProbe>,
}

impl ProxyClientGuard<'_> {
    /// Permanently latch public-client disconnection on the shared probe so any
    /// inner wire connection that retained a [`PeerProbe`] observes cancellation
    /// immediately across relay teardown.
    pub fn mark_disconnected(&self) {
        self.probe.disconnected.store(true, Ordering::Release);
    }
}

impl Drop for ProxyClientGuard<'_> {
    fn drop(&mut self) {
        self.probe.disconnected.store(true, Ordering::Release);
        let mut map = self
            .queue
            .proxy_clients
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if map
            .get(&self.upstream_local)
            .is_some_and(|(cur_id, _)| *cur_id == self.id)
        {
            map.remove(&self.upstream_local);
            self.queue
                .proxy_client_count
                .fetch_sub(1, Ordering::Release);
        }
    }
}

enum QueueOutcome {
    Acquired(Lease),
    Queued(u64, Instant),
    Refused(AdmissionRefusal),
}

#[derive(Clone, Copy)]
enum AdmissionRefusal {
    Full,
    ShuttingDown,
}

enum WaitError {
    Disconnected,
    TimedOut,
    ShuttingDown,
}

impl ServeQueue {
    /// A queue with room for up to `max_queue` waiting requests.
    #[must_use]
    pub fn new(max_queue: usize) -> Self {
        Self {
            state: Mutex::new(QueueState {
                max_queue: max_queue.min(MAX_QUEUE_LIMIT),
                ..QueueState::default()
            }),
            ready: Condvar::new(),
            proxy_clients: Mutex::new(HashMap::new()),
            proxy_client_count: AtomicUsize::new(0),
            proxy_next_id: AtomicU64::new(1),
        }
    }

    /// Register the public client socket behind an in-process loopback front
    /// proxy so [`Self::peer_probe`] attaches a shared [`PeerProbe`] to the
    /// inner wire connection (retained across proxy teardown until the wire job
    /// finishes).
    #[must_use]
    pub fn register_proxy_client(
        &self,
        upstream_local: SocketAddr,
        public_client: TcpStream,
    ) -> ProxyClientGuard<'_> {
        let id = self.proxy_next_id.fetch_add(1, Ordering::Relaxed);
        let probe = Arc::new(ProxyClientProbe {
            public_client,
            disconnected: AtomicBool::new(false),
        });
        let mut map = self
            .proxy_clients
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if map
            .insert(upstream_local, (id, Arc::clone(&probe)))
            .is_none()
        {
            self.proxy_client_count.fetch_add(1, Ordering::Release);
        }
        drop(map);
        ProxyClientGuard {
            queue: self,
            upstream_local,
            id,
            probe,
        }
    }

    /// Snapshot and retain any registered in-process front-proxy probe for
    /// `stream`'s peer address. Zero-lock fast path when no proxy is active.
    #[must_use]
    pub fn peer_probe(&self, stream: &TcpStream) -> PeerProbe {
        if self.proxy_client_count.load(Ordering::Acquire) == 0 {
            return PeerProbe::default();
        }
        let Ok(peer) = stream.peer_addr() else {
            return PeerProbe::default();
        };
        let map = self
            .proxy_clients
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let proxy = map.get(&peer).map(|(_, p)| Arc::clone(p));
        PeerProbe { proxy }
    }

    fn lock(&self) -> MutexGuard<'_, QueueState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether another request can neither start nor wait.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.lock().is_full()
    }

    /// Whether the listener and queue are shutting down.
    #[must_use]
    pub fn is_shutting_down(&self) -> bool {
        self.lock().shutting_down
    }

    /// Take the generation lease immediately if idle with no waiters.
    #[must_use]
    pub fn try_acquire(self: &Arc<Self>) -> Option<Lease> {
        let mut state = self.lock();
        if state.shutting_down || state.running || !state.waiting.is_empty() {
            return None;
        }
        state.running = true;
        Some(Lease(Arc::clone(self)))
    }

    /// Stop admission and wake all waiters so they can answer 503.
    pub fn begin_shutdown(&self) {
        self.lock().shutting_down = true;
        self.ready.notify_all();
    }

    fn admit(self: &Arc<Self>) -> QueueOutcome {
        let mut state = self.lock();
        if state.shutting_down {
            return QueueOutcome::Refused(AdmissionRefusal::ShuttingDown);
        }
        if !state.running && state.waiting.is_empty() {
            state.running = true;
            return QueueOutcome::Acquired(Lease(Arc::clone(self)));
        }
        if state.is_full() {
            return QueueOutcome::Refused(AdmissionRefusal::Full);
        }
        let ticket = state.next_id;
        state.next_id = ticket.wrapping_add(1);
        state.waiting.push_back(ticket);
        QueueOutcome::Queued(ticket, Instant::now())
    }

    fn wait(
        self: &Arc<Self>,
        ticket: u64,
        enqueued_at: Instant,
        timeout: Duration,
        stream: &TcpStream,
        peer_probe: &PeerProbe,
    ) -> Result<Lease, WaitError> {
        let mut state = self.lock();
        let error = loop {
            if state.shutting_down {
                break WaitError::ShuttingDown;
            }
            if peer_probe.disconnected(stream) {
                break WaitError::Disconnected;
            }
            let left = timeout.saturating_sub(enqueued_at.elapsed());
            if left.is_zero() {
                break WaitError::TimedOut;
            }
            if !state.running && state.waiting.front() == Some(&ticket) {
                state.waiting.pop_front();
                state.running = true;
                return Ok(Lease(Arc::clone(self)));
            }
            (state, _) = self
                .ready
                .wait_timeout(state, QUEUE_POLL.min(left))
                .unwrap_or_else(PoisonError::into_inner);
        };
        state.waiting.retain(|&waiting| waiting != ticket);
        self.ready.notify_all();
        Err(error)
    }

    /// Answer a generation refusal if the queue is closed or full.
    /// Returns whether a response was sent.
    pub fn refuse_unavailable(&self, stream: &mut TcpStream) -> bool {
        if let Some(reason) = self.unavailable() {
            self.answer_unavailable(stream, reason);
            true
        } else {
            false
        }
    }

    fn unavailable(&self) -> Option<AdmissionRefusal> {
        let state = self.lock();
        if state.shutting_down {
            Some(AdmissionRefusal::ShuttingDown)
        } else {
            state.is_full().then_some(AdmissionRefusal::Full)
        }
    }

    fn answer_unavailable(&self, stream: &mut TcpStream, reason: AdmissionRefusal) {
        match reason {
            AdmissionRefusal::Full => self.answer_full(stream),
            AdmissionRefusal::ShuttingDown => answer_error(stream, &shutting_down_error()),
        }
    }

    fn answer_full(&self, stream: &mut TcpStream) {
        if self.lock().max_queue == 0 {
            answer_error(
                stream,
                &http_err(503, "busy", "a generation is running; try again"),
            );
        } else {
            let e = http_err(429, "queue_full", "the generation queue is full; try again");
            let _ = write_json_with(stream, e.status, &error_json(&e), "Retry-After: 1\r\n");
            linger_close(stream);
        }
    }
}

/// The one generation lease. Dropping it wakes the next FIFO waiter.
#[derive(Debug)]
pub struct Lease(Arc<ServeQueue>);

impl Drop for Lease {
    fn drop(&mut self) {
        self.0.lock().running = false;
        self.0.ready.notify_all();
    }
}

/// Which API a generation answers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Wire {
    /// `POST /v1/responses`: Responses events, streamed.
    Responses,
    /// `POST /v1/chat/completions`: chat chunks, or one object.
    Chat(ChatOptions),
}

/// One generation the acceptor hands the model's thread: the checked
/// request and the lease it took.
#[derive(Debug)]
pub struct Job {
    stream: TcpStream,
    peer_probe: PeerProbe,
    turn: Turn,
    wire: Wire,
    scope_digest: [u8; 32],
    cache_policy: CachePolicy,
    adapter: Option<String>,
    payment: Option<crate::x402::VerifiedPayment>,
    lease: Lease,
    /// The connection's place, kept until the generating connection
    /// closes, so admitted connections never pass [`CONNECTIONS_MAX`].
    slot: ConnectionSlot,
}

/// Validated `POST /v1/embeddings` request payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedEmbedRequest {
    /// Requested model alias (matched against `ServeConfig::embed_alias`).
    pub model: String,
    /// Input strings (`1..=MAX_EMBED_BATCH`).
    pub inputs: Vec<String>,
    /// Optional Matryoshka output dimensionality (`1..=embed_dim`).
    pub dimensions: Option<usize>,
    /// Requested output encoding (`float` or `base64`).
    pub encoding_format: crate::embed::EmbedEncodingFormat,
}

/// An accepted `POST /v1/embeddings` request waiting for the worker thread.
#[derive(Debug)]
pub struct EmbedJob {
    stream: TcpStream,
    peer_probe: PeerProbe,
    request: ParsedEmbedRequest,
    payment: Option<crate::x402::VerifiedPayment>,
    lease: Lease,
    slot: ConnectionSlot,
}

/// Work dispatched on the server's FIFO worker thread.
#[derive(Debug)]
enum QueuedWork {
    Generate(Box<Job>),
    Embed(Box<EmbedJob>),
}

/// What the model's thread receives.
#[derive(Debug)]
pub enum Control {
    /// A request to generate.
    Job(Box<Job>),
    /// A request to compute text embeddings.
    Embed(Box<EmbedJob>),
    /// Stop serving.
    Shutdown,
}

/// What a server did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServeStats {
    /// Generations that sent their terminal response.
    pub generations: usize,
    /// Embedding requests that sent their `200 OK` response.
    pub embeddings: usize,
    /// Requests refused before a stream.
    pub refused: usize,
    /// Requests refused for lack of queue capacity.
    pub busy: usize,
    /// Requests admitted to the waiting queue.
    pub queued: usize,
    /// Queued requests whose wait expired.
    pub timed_out: usize,
    /// Requests abandoned when their client disconnected.
    pub cancelled: usize,
}

/// `/health`'s answer, with one snapshot of the queue.
#[must_use]
pub fn health_json(cfg: &ServeConfig, queue: &ServeQueue) -> String {
    let state = queue.lock();
    let (busy, queued, max_queue) = (state.running, state.waiting.len(), state.max_queue);
    drop(state);
    let primary_model = if cfg.embed_only {
        cfg.embed_alias.as_deref().unwrap_or(&cfg.alias)
    } else {
        &cfg.alias
    };
    let det_field = if cfg.deterministic {
        ",\"deterministic\":true"
    } else {
        ""
    };
    let embed_field = match (cfg.embed_alias.as_deref(), cfg.embed_dim) {
        (Some(ea), Some(dim)) => format!(",\"embed_model\":{},\"embed_dim\":{dim}", q(ea)),
        (Some(ea), None) => format!(",\"embed_model\":{}", q(ea)),
        _ => String::new(),
    };
    format!(
        "{{\"status\":\"ok\",\"model\":{},\"ctx_size\":{},\"speculative\":{}{det_field}{embed_field},\"busy\":{busy},\"queued\":{queued},\"max_queue\":{max_queue}}}",
        q(primary_model),
        cfg.ctx_size,
        cfg.speculative
    )
}

/// `/v1/models`' answer.
#[must_use]
pub fn models_json(cfg: &ServeConfig) -> String {
    let mut entries = Vec::with_capacity(3);
    if !cfg.embed_only && !cfg.alias.is_empty() {
        entries.push(format!(
            "{{\"id\":{},\"object\":\"model\",\"owned_by\":\"slipstone\"}}",
            q(&cfg.alias)
        ));
    }
    if let Some(fast) = cfg.fast_alias.as_deref() {
        entries.push(format!(
            "{{\"id\":{},\"object\":\"model\",\"owned_by\":\"slipstone\"}}",
            q(fast)
        ));
    }
    if let Some(embed) = cfg.embed_alias.as_deref() {
        entries.push(format!(
            "{{\"id\":{},\"object\":\"model\",\"owned_by\":\"slipstone\"}}",
            q(embed)
        ));
    }
    format!("{{\"object\":\"list\",\"data\":[{}]}}", entries.join(","))
}

fn snapshot_stats_field(counts: &Counts) -> String {
    counts
        .snapshot_stats
        .lock()
        .ok()
        .and_then(|g| *g)
        .map_or_else(String::new, |s| {
            #[allow(clippy::cast_precision_loss, reason = "telemetry ratio display")]
            let ratio = if s.ram_bytes > 0 {
                s.ram_uncompressed_bytes as f64 / s.ram_bytes as f64
            } else {
                1.0
            };
            format!(
                ",\"snapshot_cache\":{{\"codec\":{},\"ram_entries\":{},\"ram_bytes\":{},\"ram_uncompressed_bytes\":{},\"compression_ratio\":{ratio:.2},\"ram_hits\":{},\"disk_entries\":{},\"disk_bytes\":{},\"disk_hits\":{},\"disk_write_errors\":{}}}",
                q(s.codec.as_str()),
                s.ram_entries,
                s.ram_bytes,
                s.ram_uncompressed_bytes,
                s.ram_hits,
                s.disk_entries,
                s.disk_bytes,
                s.disk_hits,
                s.disk_write_errors
            )
        })
}

/// `/v1/stats`' operational telemetry snapshot (served without acquiring the
/// generation lock): uptime, queue depth, cumulative request and token
/// counters, prefix-cache hit ratio, mean TTFT / decode throughput,
/// speculative acceptance counters, active sessions, and live process/GPU
/// memory.
#[allow(clippy::too_many_lines, reason = "flat telemetry JSON formatter")]
fn stats_json(cfg: &ServeConfig, queue: &ServeQueue, counts: &Counts) -> String {
    let state = queue.lock();
    let (busy, queued, max_queue) = (state.running, state.waiting.len(), state.max_queue);
    drop(state);

    let uptime_s = counts.started.elapsed().as_secs();
    let generations = counts.generations.load(Ordering::Relaxed);
    let refused = counts.refused.load(Ordering::Relaxed);
    let queue_full = counts.busy.load(Ordering::Relaxed);
    let queued_total = counts.queued.load(Ordering::Relaxed);
    let timed_out = counts.timed_out.load(Ordering::Relaxed);
    let cancelled = counts.cancelled.load(Ordering::Relaxed);
    let active_sessions = counts.active_sessions.load(Ordering::Relaxed);

    let prompt_tokens = counts.prompt_tokens.load(Ordering::Relaxed);
    let cached_prompt_tokens = counts.cached_prompt_tokens.load(Ordering::Relaxed);
    let generated_tokens = counts.generated_tokens.load(Ordering::Relaxed);
    #[allow(clippy::cast_precision_loss, reason = "telemetry ratio display")]
    let cache_hit_ratio = if prompt_tokens > 0 {
        cached_prompt_tokens as f64 / prompt_tokens as f64
    } else {
        0.0
    };

    let ttft_us = counts.ttft_us_total.load(Ordering::Relaxed);
    let decode_us = counts.decode_us_total.load(Ordering::Relaxed);
    #[allow(clippy::cast_precision_loss, reason = "telemetry latency display")]
    let mean_ttft_ms = if generations > 0 {
        (ttft_us as f64 / generations as f64) / 1_000.0
    } else {
        0.0
    };
    #[allow(clippy::cast_precision_loss, reason = "telemetry throughput display")]
    let decode_tok_s = if decode_us > 0 {
        generated_tokens as f64 / (decode_us as f64 / 1_000_000.0)
    } else {
        0.0
    };

    let spec_drafted = counts.spec_drafted.load(Ordering::Relaxed);
    let spec_accepted = counts.spec_accepted.load(Ordering::Relaxed);
    let spec_rounds = counts.spec_rounds.load(Ordering::Relaxed);
    let spec_field = if spec_rounds > 0 {
        #[allow(clippy::cast_precision_loss, reason = "telemetry acceptance ratio")]
        let accept_rate = if spec_drafted > 0 {
            spec_accepted as f64 / spec_drafted as f64
        } else {
            0.0
        };
        #[allow(clippy::cast_precision_loss, reason = "telemetry tokens per round")]
        let tokens_per_round = (spec_accepted + spec_rounds) as f64 / spec_rounds as f64;
        format!(
            ",\"speculative_stats\":{{\"drafted\":{spec_drafted},\"accepted\":{spec_accepted},\"rounds\":{spec_rounds},\"accept_rate\":{accept_rate:.4},\"tokens_per_round\":{tokens_per_round:.2}}}"
        )
    } else {
        String::new()
    };

    let mem = sys::process_memory();
    let mut mem_parts = Vec::with_capacity(4);
    if let Some(rss) = mem.rss_bytes {
        mem_parts.push(format!("\"rss_bytes\":{rss}"));
    }
    if let Some(phys) = mem.phys_footprint_bytes {
        mem_parts.push(format!("\"phys_footprint_bytes\":{phys}"));
    }
    let vram_total = counts.vram_total_bytes.load(Ordering::Relaxed);
    if vram_total > 0 {
        let vram_used = counts.vram_used_bytes.load(Ordering::Relaxed);
        mem_parts.push(format!("\"vram_used_bytes\":{vram_used}"));
        mem_parts.push(format!("\"vram_total_bytes\":{vram_total}"));
    }
    let fast_field = cfg
        .fast_alias
        .as_deref()
        .map_or_else(String::new, |fa| format!(",\"fast_model\":{}", q(fa)));

    let snap_field = snapshot_stats_field(counts);
    let x402_field = cfg.x402.as_ref().map_or_else(String::new, |xcfg| {
        format!(",\"x402\":{}", counts.x402.stats_json(xcfg))
    });
    let cache_policy_field = format!(
        ",\"cache_policy\":{{\"bypass\":{},\"public_system_only\":{},\"timing_padded_requests\":{},\"public_system_cache_enabled\":{},\"prefix_timing_floor_ms\":{}}}",
        counts.cache_policy_bypass.load(Ordering::Relaxed),
        counts.cache_policy_public_system.load(Ordering::Relaxed),
        counts.timing_padded_requests.load(Ordering::Relaxed),
        cfg.public_system_cache,
        cfg.prefix_timing_floor_ms,
    );
    let adapters_field = format!(
        ",\"adapters\":{{\"requests\":{},\"loaded\":{}}}",
        counts.adapter_requests.load(Ordering::Relaxed),
        counts.adapters_loaded.load(Ordering::Relaxed),
    );
    let embeddings_field = cfg.embed_alias.as_deref().map_or_else(String::new, |ea| {
        format!(
            ",\"embeddings\":{{\"model\":{},\"dim\":{},\"backend\":{},\"requests\":{},\"inputs\":{},\"tokens\":{}}}",
            q(ea),
            cfg.embed_dim.unwrap_or(0),
            q(cfg.embed_backend.as_deref().unwrap_or("unknown")),
            counts.embed_requests.load(Ordering::Relaxed),
            counts.embed_inputs.load(Ordering::Relaxed),
            counts.embed_tokens.load(Ordering::Relaxed),
        )
    });
    let soft_reset_enabled = cfg.soft_reset_watermark > 0;
    let soft_reset_keep_tail =
        effective_soft_reset_keep_tail(cfg.soft_reset_watermark, cfg.soft_reset_keep_tail);
    let soft_resets_field = format!(
        ",\"soft_resets\":{{\"enabled\":{soft_reset_enabled},\"watermark\":{},\"keep_tail\":{soft_reset_keep_tail},\"count\":{},\"dropped_tokens\":{}}}",
        cfg.soft_reset_watermark,
        counts.soft_resets.load(Ordering::Relaxed),
        counts.soft_reset_dropped_tokens.load(Ordering::Relaxed),
    );
    let primary_model = if cfg.embed_only {
        cfg.embed_alias.as_deref().unwrap_or(&cfg.alias)
    } else {
        &cfg.alias
    };

    format!(
        "{{\"version\":{},\"model\":{}{fast_field},\"ctx_size\":{},\"speculative\":{},\"deterministic\":{},\"uptime_s\":{uptime_s},\"queue\":{{\"busy\":{busy},\"queued\":{queued},\"max_queue\":{max_queue},\"queued_total\":{queued_total},\"queue_full\":{queue_full},\"timed_out\":{timed_out},\"cancelled\":{cancelled}}},\"requests\":{{\"generations\":{generations},\"refused\":{refused}}},\"sessions\":{{\"active\":{active_sessions},\"max\":{}}},\"tokens\":{{\"prompt\":{prompt_tokens},\"cached_prompt\":{cached_prompt_tokens},\"generated\":{generated_tokens},\"cache_hit_ratio\":{cache_hit_ratio:.4}}},\"latency\":{{\"mean_ttft_ms\":{mean_ttft_ms:.2},\"decode_tok_s\":{decode_tok_s:.2}}}{spec_field}{snap_field}{soft_resets_field}{cache_policy_field}{adapters_field}{embeddings_field}{x402_field},\"memory\":{{{}}}}}",
        q(env!("CARGO_PKG_VERSION")),
        q(primary_model),
        cfg.ctx_size,
        cfg.speculative,
        cfg.deterministic,
        cfg.max_sessions,
        mem_parts.join(",")
    )
}

/// Answer an `x402` v2 `402 Payment Required` challenge with its base64
/// `PAYMENT-REQUIRED` header and close the connection cleanly.
#[allow(clippy::too_many_arguments, reason = "x402 challenge response fields")]
fn answer_payment_required(
    stream: &mut TcpStream,
    xcfg: &crate::x402::X402Config,
    resource_path: &str,
    mime_type: &str,
    model_alias: &str,
    amount: u128,
    reason: &str,
) {
    let (extra_hdr, body) = crate::x402::build_payment_required(
        xcfg,
        resource_path,
        mime_type,
        model_alias,
        amount,
        reason,
    );
    let _ = write_json_with(stream, 402, &body, &extra_hdr);
    linger_close(stream);
}

/// Answer a refusal on `stream` ([`error_json`] with its status) and close
/// it, draining for a moment what the client still sends so it sees the
/// answer (a refusal may come before its body was read).
pub fn answer_error(stream: &mut TcpStream, e: &HttpError) {
    let _ = write_json(stream, e.status, &error_json(e));
    linger_close(stream);
}

/// Close after an answer sent before the request was read whole: end the
/// write side, then read and drop what the client still sends for a
/// moment (at most 256 KiB, a quarter second), so its stack sees the
/// answer before a reset.
fn linger_close(stream: &mut TcpStream) {
    let _ = stream.shutdown(Shutdown::Write);
    let mut drain = Deadline::new(stream, Duration::from_millis(250));
    let mut sink = [0_u8; 4096];
    let mut left: usize = 256 << 10;
    while left > 0 {
        match drain.read(&mut sink) {
            Ok(0) | Err(_) => break,
            Ok(n) => left = left.saturating_sub(n),
        }
    }
    let _ = stream.shutdown(Shutdown::Both);
}

/// Whether `method` on `path` is a queued model-execution request (`POST` to
/// `/v1/responses`, `/v1/chat/completions`, or `/v1/embeddings`).
#[must_use]
pub fn is_generation(method: &str, path: &str) -> bool {
    method == "POST"
        && matches!(
            path,
            "/v1/responses" | "/v1/chat/completions" | "/v1/embeddings"
        )
}

/// The refusal for a request no route answers: `404` for an unknown
/// `path`, `405` for a known one with the wrong `method`; `None` when
/// the route exists. It needs only the head, so a front can refuse
/// before reading any body.
#[must_use]
pub fn route_refusal(method: &str, path: &str) -> Option<HttpError> {
    match (method, path) {
        ("GET", "/health" | "/v1/models" | "/v1/stats")
        | ("POST", "/v1/responses" | "/v1/chat/completions" | "/v1/embeddings") => None,
        (
            _,
            "/health"
            | "/v1/models"
            | "/v1/stats"
            | "/v1/responses"
            | "/v1/chat/completions"
            | "/v1/embeddings",
        ) => Some(http_err(405, "method", "method not allowed")),
        _ => Some(http_err(404, "not_found", "no such path")),
    }
}

fn shutting_down_error() -> HttpError {
    http_err(503, "shutting_down", "the server is shutting down")
}

/// Read the head and validate the route and key before reading a body.
/// Generation requests join the FIFO only after their body is validated.
#[allow(clippy::too_many_arguments, reason = "connection handler state")]
fn accept_one(
    mut stream: TcpStream,
    peer: IpAddr,
    slot: ConnectionSlot,
    pre_auth: PreAuthSlot,
    gate: &ConnectionGate,
    parse_gate: &ParseGate,
    verify_gate: &VerifyGate,
    cfg: &ServeConfig,
    queue: &Arc<ServeQueue>,
    tx: &mpsc::Sender<Control>,
    counts: &Counts,
) {
    let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));
    let _ = stream.set_nodelay(true);
    let refuse = |stream: &mut TcpStream, e: &HttpError| {
        counts.refused.fetch_add(1, Ordering::Relaxed);
        answer_error(stream, e);
    };
    let head_deadline = ConnectionGate::head_deadline(cfg.api_key.as_deref());
    let head = match read_head(&mut Deadline::new(&stream, head_deadline).while_serving(queue)) {
        Ok(h) => h,
        Err(e) => return refuse(&mut stream, &e),
    };
    // Retain any front-proxy public-client liveness probe immediately after
    // `read_head` (happens-after `register_proxy_client` on the proxy thread).
    let peer_probe = queue.peer_probe(&stream);
    let path = head.path().to_owned();
    if let Err(e) = gate.check_auth(
        peer,
        cfg.api_key.as_deref(),
        &path,
        head.authorization.as_deref(),
    ) {
        return refuse(&mut stream, &e);
    }
    // Head read and authentication succeeded: release the per-peer pre-auth slot.
    drop(pre_auth);
    if let Some(e) = route_refusal(&head.method, &path) {
        return refuse(&mut stream, &e);
    }
    match path.as_str() {
        "/health" => {
            let _ = write_json(&mut stream, 200, &health_json(cfg, queue));
        }
        "/v1/models" => {
            let _ = write_json(&mut stream, 200, &models_json(cfg));
        }
        "/v1/stats" => {
            let _ = write_json(&mut stream, 200, &stats_json(cfg, queue, counts));
        }
        "/v1/embeddings" => {
            if cfg.embed_alias.is_none() {
                return refuse(
                    &mut stream,
                    &http_err(
                        501,
                        "embeddings_unsupported",
                        "embeddings are not enabled; start slipstone serve with --embed-model <dir>",
                    ),
                );
            }
            return submit_embed_job(
                stream,
                peer_probe,
                slot,
                parse_gate,
                verify_gate,
                head,
                cfg,
                queue,
                tx,
                counts,
            );
        }
        _ => {
            if cfg.embed_only {
                return refuse(
                    &mut stream,
                    &http_err(
                        501,
                        "generation_unsupported",
                        "server is running in embedding-only mode without --model",
                    ),
                );
            }
            return submit_job(
                stream,
                peer_probe,
                slot,
                parse_gate,
                verify_gate,
                head,
                cfg,
                queue,
                tx,
                counts,
            );
        }
    }
    let _ = stream.shutdown(Shutdown::Both);
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "job body read, validation, optional x402 verification, and FIFO queue admission"
)]
fn submit_job(
    mut stream: TcpStream,
    peer_probe: PeerProbe,
    slot: ConnectionSlot,
    parse_gate: &ParseGate,
    verify_gate: &VerifyGate,
    head: RequestHead,
    cfg: &ServeConfig,
    queue: &Arc<ServeQueue>,
    tx: &mpsc::Sender<Control>,
    counts: &Counts,
) {
    let refuse = |stream: &mut TcpStream, e: &HttpError| {
        counts.refused.fetch_add(1, Ordering::Relaxed);
        answer_error(stream, e);
    };
    let unavailable = |stream: &mut TcpStream, reason| {
        match reason {
            AdmissionRefusal::Full => &counts.busy,
            AdmissionRefusal::ShuttingDown => &counts.refused,
        }
        .fetch_add(1, Ordering::Relaxed);
        queue.answer_unavailable(stream, reason);
    };
    let refuse_verify_busy = |stream: &mut TcpStream| {
        counts.refused.fetch_add(1, Ordering::Relaxed);
        let e = http_err(
            503,
            "x402_verify_busy",
            "too many concurrent x402 payment verifications; try again",
        );
        let _ = write_json_with(stream, e.status, &error_json(&e), "Retry-After: 1\r\n");
        linger_close(stream);
    };
    if let Some(reason) = queue.unavailable() {
        return unavailable(&mut stream, reason);
    }
    let responses = head.path() == "/v1/responses";
    let req = match read_body(
        &mut Deadline::new(&stream, BODY_DEADLINE).while_serving(queue),
        head,
    ) {
        Ok(r) => r,
        Err(_) if queue.is_shutting_down() => return refuse(&mut stream, &shutting_down_error()),
        Err(e) => return refuse(&mut stream, &e),
    };
    let Some(parse_permit) = parse_gate.acquire(queue) else {
        return refuse(&mut stream, &shutting_down_error());
    };
    let scope_digest = req.scope_digest;
    let cache_policy = req.cache_policy;
    let adapter = req.adapter.clone();
    let payment_signature = req.payment_signature.clone();
    let parsed = if responses {
        parse_turn_for(&req.body, cfg).map(|t| (t, Wire::Responses))
    } else {
        chat::parse_chat(&req.body, cfg).map(|(t, o)| (t, Wire::Chat(o)))
    };
    drop(req);
    drop(parse_permit);
    let (turn, wire) = match parsed {
        Ok(p) => p,
        Err(e) => return refuse(&mut stream, &e),
    };
    if peer_probe.disconnected(&stream) {
        counts.cancelled.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let payment = if let Some(ref xcfg) = cfg.x402 {
        let resource_path = if responses {
            "/v1/responses"
        } else {
            "/v1/chat/completions"
        };
        let mime_type = if matches!(&wire, Wire::Chat(o) if !o.stream) {
            "application/json"
        } else {
            "text/event-stream"
        };
        let served_alias = if turn.fast_mode {
            cfg.fast_alias.as_deref().unwrap_or(&cfg.alias)
        } else {
            &cfg.alias
        };
        let priced_max = turn.max_output_tokens;
        let required_amount = match xcfg.required_amount(priced_max) {
            Ok(a) => a,
            Err(e) => return refuse(&mut stream, &http_err(500, "x402_config_error", e)),
        };
        let Some(raw_sig) = payment_signature.as_deref() else {
            counts.x402.record_challenge();
            counts.refused.fetch_add(1, Ordering::Relaxed);
            answer_payment_required(
                &mut stream,
                xcfg,
                resource_path,
                mime_type,
                served_alias,
                required_amount,
                "PAYMENT-SIGNATURE header is required",
            );
            return;
        };
        let parsed_pay = match crate::x402::parse_payment_signature(raw_sig, xcfg, required_amount)
        {
            Ok(p) => p,
            Err(reason) => {
                counts.x402.record_rejected();
                counts.x402.record_challenge();
                counts.refused.fetch_add(1, Ordering::Relaxed);
                answer_payment_required(
                    &mut stream,
                    xcfg,
                    resource_path,
                    mime_type,
                    served_alias,
                    required_amount,
                    reason,
                );
                return;
            }
        };
        let admission_budget_s = xcfg.admission_expiry_budget_s(cfg.queue_timeout);
        if let Err(reason) = parsed_pay
            .check_validity_window(crate::x402::current_unix_seconds(), admission_budget_s)
        {
            counts.x402.record_rejected();
            counts.x402.record_challenge();
            counts.refused.fetch_add(1, Ordering::Relaxed);
            answer_payment_required(
                &mut stream,
                xcfg,
                resource_path,
                mime_type,
                served_alias,
                required_amount,
                reason,
            );
            return;
        }
        let Some(verify_permit) = verify_gate.try_acquire() else {
            return refuse_verify_busy(&mut stream);
        };
        let reservation = match counts
            .x402_ledger
            .try_reserve(parsed_pay.payload_digest, parsed_pay.auth_claim_key)
        {
            Ok(r) => r,
            Err(crate::x402::ReserveError::Duplicate(reason)) => {
                drop(verify_permit);
                counts.x402.record_rejected();
                counts.x402.record_challenge();
                counts.refused.fetch_add(1, Ordering::Relaxed);
                answer_payment_required(
                    &mut stream,
                    xcfg,
                    resource_path,
                    mime_type,
                    served_alias,
                    required_amount,
                    reason,
                );
                return;
            }
            Err(crate::x402::ReserveError::CapacityExceeded) => {
                drop(verify_permit);
                return refuse_verify_busy(&mut stream);
            }
        };
        let verify_res = crate::x402::verify_with_facilitator(
            xcfg,
            &parsed_pay,
            &|| queue.is_shutting_down(),
            &|| peer_probe.disconnected(&stream),
        );
        drop(verify_permit);
        match verify_res {
            Ok(crate::x402::VerifyOutcome::Valid) => {
                counts.x402.record_verified();
                Some(crate::x402::VerifiedPayment {
                    parsed: parsed_pay,
                    resource_path: resource_path.to_owned(),
                    mime_type: mime_type.to_owned(),
                    model_alias: served_alias.to_owned(),
                    reservation,
                })
            }
            Ok(crate::x402::VerifyOutcome::Invalid) => {
                reservation.release();
                counts.x402.record_rejected();
                counts.x402.record_challenge();
                counts.refused.fetch_add(1, Ordering::Relaxed);
                answer_payment_required(
                    &mut stream,
                    xcfg,
                    resource_path,
                    mime_type,
                    served_alias,
                    required_amount,
                    crate::x402::REASON_VERIFY_REJECTED,
                );
                return;
            }
            Err(crate::x402::FacilitatorError::ClientDisconnected) => {
                reservation.release();
                counts.cancelled.fetch_add(1, Ordering::Relaxed);
                return;
            }
            Err(crate::x402::FacilitatorError::ShuttingDown) => {
                reservation.release();
                return refuse(&mut stream, &shutting_down_error());
            }
            Err(e) => {
                reservation.release();
                counts.x402.record_facilitator_error();
                eprintln!("x402 /verify failed: {e}");
                return refuse(
                    &mut stream,
                    &http_err(
                        502,
                        "x402_facilitator_error",
                        "local x402 facilitator unavailable or returned an invalid response",
                    ),
                );
            }
        }
    } else {
        None
    };
    if peer_probe.disconnected(&stream) {
        drop(payment);
        counts.cancelled.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let lease = match queue.admit() {
        QueueOutcome::Acquired(lease) => lease,
        QueueOutcome::Refused(reason) => {
            drop(payment);
            return unavailable(&mut stream, reason);
        }
        QueueOutcome::Queued(ticket, enqueued_at) => {
            counts.queued.fetch_add(1, Ordering::Relaxed);
            match queue.wait(ticket, enqueued_at, cfg.queue_timeout, &stream, &peer_probe) {
                Ok(lease) => lease,
                Err(WaitError::ShuttingDown) => {
                    drop(payment);
                    return refuse(&mut stream, &shutting_down_error());
                }
                Err(WaitError::Disconnected) => {
                    drop(payment);
                    counts.cancelled.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                Err(WaitError::TimedOut) => {
                    drop(payment);
                    counts.timed_out.fetch_add(1, Ordering::Relaxed);
                    return refuse(
                        &mut stream,
                        &http_err(503, "queue_timeout", "timed out waiting for the model"),
                    );
                }
            }
        }
    };
    let job = Box::new(Job {
        stream,
        peer_probe,
        turn,
        wire,
        scope_digest,
        cache_policy,
        adapter,
        payment,
        lease,
        slot,
    });
    if let Err(mpsc::SendError(Control::Job(job))) = tx.send(Control::Job(job)) {
        refuse_job(*job, counts);
    }
}

/// Parse and validate an OpenAI-compatible `POST /v1/embeddings` JSON body.
///
/// # Errors
///
/// Returns `501` if no embedding model is configured, `404` if `model` does not
/// match `cfg.embed_alias`, or `400` on malformed JSON, duplicate keys, unknown
/// parameters, or out-of-range `input` / `dimensions` / `encoding_format`.
#[allow(
    clippy::too_many_lines,
    reason = "strict OpenAI /v1/embeddings schema validation"
)]
pub fn parse_embed_request(
    body: &[u8],
    cfg: &ServeConfig,
) -> Result<ParsedEmbedRequest, HttpError> {
    let Some(expected_alias) = cfg.embed_alias.as_deref() else {
        return Err(http_err(
            501,
            "embeddings_unsupported",
            "embeddings are not enabled; start slipstone serve with --embed-model <dir>",
        ));
    };
    let text = std::str::from_utf8(body)
        .map_err(|_| http_err(400, "invalid_request_error", "request body is not UTF-8"))?;
    let doc = go_json::parse(text)
        .map_err(|e| http_err(400, "invalid_request_error", format!("invalid JSON: {e}")))?;
    let Json::Object(members) = &doc else {
        return Err(http_err(
            400,
            "invalid_request_error",
            "request body must be a JSON object",
        ));
    };
    let mut seen: std::collections::HashSet<&str> =
        std::collections::HashSet::with_capacity(members.len());
    for (k, _) in members {
        if !seen.insert(k.as_str()) {
            return Err(http_err(
                400,
                "invalid_request_error",
                format!("duplicate JSON key {k:?}"),
            ));
        }
        if !matches!(
            k.as_str(),
            "model" | "input" | "dimensions" | "encoding_format" | "user"
        ) {
            return Err(http_err(
                400,
                "invalid_request_error",
                format!("unsupported parameter {k:?}"),
            ));
        }
    }
    let get = |key: &str| members.iter().find(|(k, _)| k == key).map(|(_, v)| v);

    let model = match get("model") {
        Some(Json::String(s)) if !s.is_empty() => s.clone(),
        _ => {
            return Err(http_err(
                400,
                "invalid_request_error",
                "model must be a non-empty string",
            ));
        }
    };
    if model != expected_alias {
        return Err(http_err(
            404,
            "model_not_found",
            format!("model {model:?} not found (expected {expected_alias:?})"),
        ));
    }

    let inputs: Vec<String> = match get("input") {
        Some(Json::String(s)) => {
            if s.len() > crate::embed::MAX_EMBED_INPUT_BYTES {
                return Err(http_err(
                    400,
                    "invalid_request_error",
                    format!(
                        "input byte length {} exceeds maximum {}",
                        s.len(),
                        crate::embed::MAX_EMBED_INPUT_BYTES
                    ),
                ));
            }
            vec![s.clone()]
        }
        Some(Json::Array(arr)) => {
            if arr.is_empty() {
                return Err(http_err(
                    400,
                    "invalid_request_error",
                    "input array must contain at least 1 string",
                ));
            }
            if arr.len() > crate::embed::MAX_EMBED_BATCH {
                return Err(http_err(
                    400,
                    "invalid_request_error",
                    format!(
                        "input batch size {} exceeds maximum {}",
                        arr.len(),
                        crate::embed::MAX_EMBED_BATCH
                    ),
                ));
            }
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let Json::String(s) = item else {
                    return Err(http_err(
                        400,
                        "invalid_request_error",
                        format!("input[{idx}] must be a string"),
                    ));
                };
                if s.len() > crate::embed::MAX_EMBED_INPUT_BYTES {
                    return Err(http_err(
                        400,
                        "invalid_request_error",
                        format!(
                            "input[{idx}] byte length {} exceeds maximum {}",
                            s.len(),
                            crate::embed::MAX_EMBED_INPUT_BYTES
                        ),
                    ));
                }
                out.push(s.clone());
            }
            out
        }
        _ => {
            return Err(http_err(
                400,
                "invalid_request_error",
                "input must be a string or a non-empty array of strings",
            ));
        }
    };

    let dimensions = match get("dimensions") {
        None | Some(Json::Null) => None,
        Some(Json::Number(n)) => {
            let d = n.parse::<usize>().map_err(|_| {
                http_err(
                    400,
                    "invalid_request_error",
                    "dimensions must be a positive integer",
                )
            })?;
            let max_d = cfg.embed_dim.unwrap_or(usize::MAX);
            if d == 0 || d > max_d {
                return Err(http_err(
                    400,
                    "invalid_request_error",
                    format!("dimensions {d} out of range 1..={max_d}"),
                ));
            }
            Some(d)
        }
        Some(_) => {
            return Err(http_err(
                400,
                "invalid_request_error",
                "dimensions must be a positive integer",
            ));
        }
    };

    let encoding_format = match get("encoding_format") {
        None | Some(Json::Null) => crate::embed::EmbedEncodingFormat::Float,
        Some(Json::String(s)) if s == "float" => crate::embed::EmbedEncodingFormat::Float,
        Some(Json::String(s)) if s == "base64" => crate::embed::EmbedEncodingFormat::Base64,
        Some(_) => {
            return Err(http_err(
                400,
                "invalid_request_error",
                "encoding_format must be \"float\" or \"base64\"",
            ));
        }
    };

    if let Some(u) = get("user")
        && !matches!(u, Json::Null | Json::String(_))
    {
        return Err(http_err(
            400,
            "invalid_request_error",
            "user must be a string",
        ));
    }

    Ok(ParsedEmbedRequest {
        model,
        inputs,
        dimensions,
        encoding_format,
    })
}

/// Format an OpenAI-compatible `POST /v1/embeddings` JSON response body.
#[must_use]
pub fn format_embed_response_json(
    model: &str,
    out: &crate::embed::EmbedOutput,
    format: crate::embed::EmbedEncodingFormat,
) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(
        out.embeddings
            .len()
            .saturating_mul(out.embedding_dim.saturating_mul(12)),
    );
    s.push_str("{\"object\":\"list\",\"data\":[");
    for (idx, vec) in out.embeddings.iter().enumerate() {
        if idx > 0 {
            s.push(',');
        }
        let _ = write!(
            s,
            "{{\"object\":\"embedding\",\"index\":{idx},\"embedding\":"
        );
        match format {
            crate::embed::EmbedEncodingFormat::Float => {
                s.push('[');
                for (j, &v) in vec.iter().enumerate() {
                    if j > 0 {
                        s.push(',');
                    }
                    let _ = write!(s, "{v}");
                }
                s.push(']');
            }
            crate::embed::EmbedEncodingFormat::Base64 => {
                let b64 = crate::embed::encode_f32_base64(vec);
                s.push_str(&q(&b64));
            }
        }
        s.push('}');
    }
    let _ = write!(
        s,
        "],\"model\":{},\"usage\":{{\"prompt_tokens\":{},\"total_tokens\":{}}}}}",
        q(model),
        out.prompt_tokens,
        out.prompt_tokens
    );
    s
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "embedding body read, validation, optional x402 verification, and FIFO queue admission"
)]
fn submit_embed_job(
    mut stream: TcpStream,
    peer_probe: PeerProbe,
    slot: ConnectionSlot,
    parse_gate: &ParseGate,
    verify_gate: &VerifyGate,
    head: RequestHead,
    cfg: &ServeConfig,
    queue: &Arc<ServeQueue>,
    tx: &mpsc::Sender<Control>,
    counts: &Counts,
) {
    let refuse = |stream: &mut TcpStream, e: &HttpError| {
        counts.refused.fetch_add(1, Ordering::Relaxed);
        answer_error(stream, e);
    };
    let unavailable = |stream: &mut TcpStream, reason| {
        match reason {
            AdmissionRefusal::Full => &counts.busy,
            AdmissionRefusal::ShuttingDown => &counts.refused,
        }
        .fetch_add(1, Ordering::Relaxed);
        queue.answer_unavailable(stream, reason);
    };
    let refuse_verify_busy = |stream: &mut TcpStream| {
        counts.refused.fetch_add(1, Ordering::Relaxed);
        let e = http_err(
            503,
            "x402_verify_busy",
            "too many concurrent x402 payment verifications; try again",
        );
        let _ = write_json_with(stream, e.status, &error_json(&e), "Retry-After: 1\r\n");
        linger_close(stream);
    };
    if let Some(reason) = queue.unavailable() {
        return unavailable(&mut stream, reason);
    }
    let req = match read_body(
        &mut Deadline::new(&stream, BODY_DEADLINE).while_serving(queue),
        head,
    ) {
        Ok(r) => r,
        Err(_) if queue.is_shutting_down() => return refuse(&mut stream, &shutting_down_error()),
        Err(e) => return refuse(&mut stream, &e),
    };
    let Some(parse_permit) = parse_gate.acquire(queue) else {
        return refuse(&mut stream, &shutting_down_error());
    };
    let payment_signature = req.payment_signature.clone();
    let parsed = parse_embed_request(&req.body, cfg);
    drop(req);
    drop(parse_permit);
    let request = match parsed {
        Ok(r) => r,
        Err(e) => return refuse(&mut stream, &e),
    };
    if peer_probe.disconnected(&stream) {
        counts.cancelled.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let payment = if let Some(ref xcfg) = cfg.x402 {
        let resource_path = "/v1/embeddings";
        let mime_type = "application/json";
        let required_amount = match xcfg.required_amount(0) {
            Ok(a) => a,
            Err(e) => return refuse(&mut stream, &http_err(500, "x402_config_error", e)),
        };
        let Some(raw_sig) = payment_signature.as_deref() else {
            counts.x402.record_challenge();
            counts.refused.fetch_add(1, Ordering::Relaxed);
            answer_payment_required(
                &mut stream,
                xcfg,
                resource_path,
                mime_type,
                &request.model,
                required_amount,
                "PAYMENT-SIGNATURE header is required",
            );
            return;
        };
        let parsed_pay = match crate::x402::parse_payment_signature(raw_sig, xcfg, required_amount)
        {
            Ok(p) => p,
            Err(reason) => {
                counts.x402.record_rejected();
                counts.x402.record_challenge();
                counts.refused.fetch_add(1, Ordering::Relaxed);
                answer_payment_required(
                    &mut stream,
                    xcfg,
                    resource_path,
                    mime_type,
                    &request.model,
                    required_amount,
                    reason,
                );
                return;
            }
        };
        let admission_budget_s = xcfg.admission_expiry_budget_s(cfg.queue_timeout);
        if let Err(reason) = parsed_pay
            .check_validity_window(crate::x402::current_unix_seconds(), admission_budget_s)
        {
            counts.x402.record_rejected();
            counts.x402.record_challenge();
            counts.refused.fetch_add(1, Ordering::Relaxed);
            answer_payment_required(
                &mut stream,
                xcfg,
                resource_path,
                mime_type,
                &request.model,
                required_amount,
                reason,
            );
            return;
        }
        let Some(verify_permit) = verify_gate.try_acquire() else {
            return refuse_verify_busy(&mut stream);
        };
        let reservation = match counts
            .x402_ledger
            .try_reserve(parsed_pay.payload_digest, parsed_pay.auth_claim_key)
        {
            Ok(r) => r,
            Err(crate::x402::ReserveError::Duplicate(reason)) => {
                drop(verify_permit);
                counts.x402.record_rejected();
                counts.x402.record_challenge();
                counts.refused.fetch_add(1, Ordering::Relaxed);
                answer_payment_required(
                    &mut stream,
                    xcfg,
                    resource_path,
                    mime_type,
                    &request.model,
                    required_amount,
                    reason,
                );
                return;
            }
            Err(crate::x402::ReserveError::CapacityExceeded) => {
                drop(verify_permit);
                return refuse_verify_busy(&mut stream);
            }
        };
        let verify_res = crate::x402::verify_with_facilitator(
            xcfg,
            &parsed_pay,
            &|| queue.is_shutting_down(),
            &|| peer_probe.disconnected(&stream),
        );
        drop(verify_permit);
        match verify_res {
            Ok(crate::x402::VerifyOutcome::Valid) => {
                counts.x402.record_verified();
                Some(crate::x402::VerifiedPayment {
                    parsed: parsed_pay,
                    resource_path: resource_path.to_owned(),
                    mime_type: mime_type.to_owned(),
                    model_alias: request.model.clone(),
                    reservation,
                })
            }
            Ok(crate::x402::VerifyOutcome::Invalid) => {
                reservation.release();
                counts.x402.record_rejected();
                counts.x402.record_challenge();
                counts.refused.fetch_add(1, Ordering::Relaxed);
                answer_payment_required(
                    &mut stream,
                    xcfg,
                    resource_path,
                    mime_type,
                    &request.model,
                    required_amount,
                    crate::x402::REASON_VERIFY_REJECTED,
                );
                return;
            }
            Err(crate::x402::FacilitatorError::ClientDisconnected) => {
                reservation.release();
                counts.cancelled.fetch_add(1, Ordering::Relaxed);
                return;
            }
            Err(crate::x402::FacilitatorError::ShuttingDown) => {
                reservation.release();
                return refuse(&mut stream, &shutting_down_error());
            }
            Err(e) => {
                reservation.release();
                counts.x402.record_facilitator_error();
                eprintln!("x402 /verify failed: {e}");
                return refuse(
                    &mut stream,
                    &http_err(
                        502,
                        "x402_facilitator_error",
                        "local x402 facilitator unavailable or returned an invalid response",
                    ),
                );
            }
        }
    } else {
        None
    };
    if peer_probe.disconnected(&stream) {
        drop(payment);
        counts.cancelled.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let lease = match queue.admit() {
        QueueOutcome::Acquired(lease) => lease,
        QueueOutcome::Refused(reason) => {
            drop(payment);
            return unavailable(&mut stream, reason);
        }
        QueueOutcome::Queued(ticket, enqueued_at) => {
            counts.queued.fetch_add(1, Ordering::Relaxed);
            match queue.wait(ticket, enqueued_at, cfg.queue_timeout, &stream, &peer_probe) {
                Ok(lease) => lease,
                Err(WaitError::ShuttingDown) => {
                    drop(payment);
                    return refuse(&mut stream, &shutting_down_error());
                }
                Err(WaitError::Disconnected) => {
                    drop(payment);
                    counts.cancelled.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                Err(WaitError::TimedOut) => {
                    drop(payment);
                    counts.timed_out.fetch_add(1, Ordering::Relaxed);
                    return refuse(
                        &mut stream,
                        &http_err(503, "queue_timeout", "timed out waiting for the model"),
                    );
                }
            }
        }
    };
    let job = Box::new(EmbedJob {
        stream,
        peer_probe,
        request,
        payment,
        lease,
        slot,
    });
    if let Err(mpsc::SendError(Control::Embed(job))) = tx.send(Control::Embed(job)) {
        refuse_embed_job(*job, counts);
    }
}

/// Whether a request for `path` with the `Authorization` value `sent` may
/// go on: always without a `key`, and always for `/health`; else only with
/// `Bearer <key>`.
///
/// # Errors
///
/// 401 `invalid_api_key` for a missing or wrong key.
pub fn authorized(key: Option<&str>, path: &str, sent: Option<&str>) -> Result<(), HttpError> {
    match key {
        Some(key) if path != "/health" && !bearer_matches(sent, key) => Err(http_err(
            401,
            "invalid_api_key",
            "a missing or wrong API key",
        )),
        _ => Ok(()),
    }
}

/// Whether an `Authorization` value is `Bearer <key>`, compared in time
/// that does not depend on where the bytes differ.
fn bearer_matches(sent: Option<&str>, key: &str) -> bool {
    let Some(token) = sent.and_then(|s| s.strip_prefix("Bearer ")) else {
        return false;
    };
    let (a, b) = (token.as_bytes(), key.as_bytes());
    let mut diff = u8::from(a.len() != b.len());
    for (i, &kb) in b.iter().enumerate() {
        diff |= a.get(i).copied().unwrap_or(0) ^ kb;
    }
    diff == 0
}

#[derive(Debug)]
struct Counts {
    started: Instant,
    generations: AtomicU64,
    refused: AtomicUsize,
    busy: AtomicUsize,
    queued: AtomicUsize,
    timed_out: AtomicUsize,
    cancelled: AtomicUsize,
    active_sessions: AtomicUsize,
    prompt_tokens: AtomicU64,
    cached_prompt_tokens: AtomicU64,
    generated_tokens: AtomicU64,
    ttft_us_total: AtomicU64,
    decode_us_total: AtomicU64,
    spec_drafted: AtomicU64,
    spec_accepted: AtomicU64,
    spec_rounds: AtomicU64,
    spec_prev_drafted: AtomicU64,
    spec_prev_accepted: AtomicU64,
    spec_prev_rounds: AtomicU64,
    vram_used_bytes: AtomicU64,
    vram_total_bytes: AtomicU64,
    snapshot_stats: Mutex<Option<crate::snapshot::SnapshotCacheStats>>,
    cache_policy_bypass: AtomicU64,
    cache_policy_public_system: AtomicU64,
    timing_padded_requests: AtomicU64,
    adapter_requests: AtomicU64,
    adapters_loaded: AtomicUsize,
    embed_requests: AtomicU64,
    embed_inputs: AtomicU64,
    embed_tokens: AtomicU64,
    soft_resets: AtomicU64,
    soft_reset_dropped_tokens: AtomicU64,
    x402: crate::x402::X402Stats,
    x402_ledger: Arc<crate::x402::PaymentLedger>,
}

impl Counts {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            generations: AtomicU64::new(0),
            refused: AtomicUsize::new(0),
            busy: AtomicUsize::new(0),
            queued: AtomicUsize::new(0),
            timed_out: AtomicUsize::new(0),
            cancelled: AtomicUsize::new(0),
            active_sessions: AtomicUsize::new(0),
            prompt_tokens: AtomicU64::new(0),
            cached_prompt_tokens: AtomicU64::new(0),
            generated_tokens: AtomicU64::new(0),
            ttft_us_total: AtomicU64::new(0),
            decode_us_total: AtomicU64::new(0),
            spec_drafted: AtomicU64::new(0),
            spec_accepted: AtomicU64::new(0),
            spec_rounds: AtomicU64::new(0),
            spec_prev_drafted: AtomicU64::new(0),
            spec_prev_accepted: AtomicU64::new(0),
            spec_prev_rounds: AtomicU64::new(0),
            vram_used_bytes: AtomicU64::new(0),
            vram_total_bytes: AtomicU64::new(0),
            snapshot_stats: Mutex::new(None),
            cache_policy_bypass: AtomicU64::new(0),
            cache_policy_public_system: AtomicU64::new(0),
            timing_padded_requests: AtomicU64::new(0),
            adapter_requests: AtomicU64::new(0),
            adapters_loaded: AtomicUsize::new(0),
            embed_requests: AtomicU64::new(0),
            embed_inputs: AtomicU64::new(0),
            embed_tokens: AtomicU64::new(0),
            soft_resets: AtomicU64::new(0),
            soft_reset_dropped_tokens: AtomicU64::new(0),
            x402: crate::x402::X402Stats::default(),
            x402_ledger: Arc::new(crate::x402::PaymentLedger::new()),
        }
    }

    fn update_gpu_memory(&self, vram: Option<(u64, u64)>) {
        if let Some((used, total)) = vram {
            self.vram_used_bytes.store(used, Ordering::Relaxed);
            self.vram_total_bytes.store(total, Ordering::Relaxed);
        }
    }

    fn update_snapshot_stats(&self, snap: Option<crate::snapshot::SnapshotCacheStats>) {
        if let Ok(mut guard) = self.snapshot_stats.lock() {
            *guard = snap;
        }
    }

    fn record_generation(
        &self,
        prompt_tokens: usize,
        cached_prompt_tokens: usize,
        generated_tokens: usize,
        first_token_ms: f64,
        decode_ms: f64,
        spec: Option<SpeculativeStats>,
    ) {
        self.generations.fetch_add(1, Ordering::Relaxed);
        self.prompt_tokens.fetch_add(
            u64::try_from(prompt_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.cached_prompt_tokens.fetch_add(
            u64::try_from(cached_prompt_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.generated_tokens.fetch_add(
            u64::try_from(generated_tokens).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "non-negative clamped microsecond duration"
        )]
        let to_us = |ms: f64| -> u64 {
            if ms.is_finite() && ms > 0.0 {
                (ms * 1_000.0).min(1e15) as u64
            } else {
                0
            }
        };
        self.ttft_us_total
            .fetch_add(to_us(first_token_ms), Ordering::Relaxed);
        self.decode_us_total
            .fetch_add(to_us(decode_ms), Ordering::Relaxed);
        if let Some(s) = spec {
            // Accumulate monotonic deltas even if the underlying engine resets
            // its internal speculative counters on a cold context reset.
            let prev_d = self.spec_prev_drafted.swap(s.drafted, Ordering::Relaxed);
            let prev_a = self.spec_prev_accepted.swap(s.accepted, Ordering::Relaxed);
            let prev_r = self.spec_prev_rounds.swap(s.rounds, Ordering::Relaxed);
            let (dd, da, dr) = if s.rounds >= prev_r && s.drafted >= prev_d && s.accepted >= prev_a
            {
                (s.drafted - prev_d, s.accepted - prev_a, s.rounds - prev_r)
            } else {
                (s.drafted, s.accepted, s.rounds)
            };
            self.spec_drafted.fetch_add(dd, Ordering::Relaxed);
            self.spec_accepted.fetch_add(da, Ordering::Relaxed);
            self.spec_rounds.fetch_add(dr, Ordering::Relaxed);
        }
    }
}

/// Forward process signals to the server, joining the watcher on drop.
#[derive(Debug)]
pub struct ShutdownWatcher {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ShutdownWatcher {
    /// Install SIGINT/SIGTERM graceful-shutdown handlers and start forwarding
    /// them to `tx`. Restores default OS handlers when dropped.
    ///
    /// # Errors
    ///
    /// Signal handler installation failed or the watcher thread could not start.
    pub fn spawn(tx: mpsc::Sender<Control>) -> io::Result<Self> {
        sys::install_shutdown_signals().map_err(io::Error::other)?;
        let stop = Arc::new(AtomicBool::new(false));
        let watching = Arc::clone(&stop);
        let thread = match thread::Builder::new()
            .name("serve-signals".to_owned())
            .spawn(move || {
                while !watching.load(Ordering::Acquire) {
                    if sys::shutdown_requested() {
                        let _ = tx.send(Control::Shutdown);
                        break;
                    }
                    thread::park_timeout(Duration::from_millis(25));
                }
            }) {
            Ok(thread) => thread,
            Err(e) => {
                sys::restore_default_shutdown_signals();
                return Err(e);
            }
        };
        Ok(Self {
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for ShutdownWatcher {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            let _ = thread.join();
        }
        sys::restore_default_shutdown_signals();
    }
}

/// Serve on `listener` until a [`Control::Shutdown`] arrives on `control`.
/// A listener thread starts bounded connection handlers, and this thread
/// runs the model. Shutdown rejects the waiting queue immediately and
/// lets the active generation finish before the model is dropped.
///
/// # Errors
///
/// The listener could not be configured or a server thread could not start.
pub fn serve<M: Model>(
    listener: TcpListener,
    cfg: &ServeConfig,
    model: &mut M,
    control: (mpsc::Sender<Control>, mpsc::Receiver<Control>),
) -> io::Result<ServeStats> {
    serve_shared(
        listener,
        cfg,
        model,
        control,
        &Arc::new(ServeQueue::new(cfg.max_queue)),
    )
}

/// [`serve`] with the caller's queue, so a front can check capacity before
/// reading a body or decoding an image.
///
/// # Errors
///
/// As [`serve`].
pub fn serve_shared<M: Model>(
    listener: TcpListener,
    cfg: &ServeConfig,
    model: &mut M,
    control: (mpsc::Sender<Control>, mpsc::Receiver<Control>),
    queue: &Arc<ServeQueue>,
) -> io::Result<ServeStats> {
    serve_shared_with_embedder(listener, cfg, model, None, control, queue)
}

/// [`serve_shared`] with an optional co-hosted or standalone text embedding
/// model (`POST /v1/embeddings`) running on the same FIFO worker thread.
///
/// # Errors
///
/// As [`serve`].
#[allow(
    clippy::too_many_lines,
    reason = "server accept, control, and FIFO generation/embedding worker loop"
)]
pub fn serve_shared_with_embedder<'a, 'e, M: Model>(
    listener: TcpListener,
    cfg: &ServeConfig,
    model: &mut M,
    mut embedder: Option<&'a mut (dyn crate::embed::EmbedModel + 'e)>,
    (tx, control): (mpsc::Sender<Control>, mpsc::Receiver<Control>),
    queue: &Arc<ServeQueue>,
) -> io::Result<ServeStats> {
    if let Some(ref xcfg) = cfg.x402 {
        xcfg.validate_with_queue_timeout(cfg.queue_timeout)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    }
    if cfg.deterministic && !cfg.embed_only && !model.supports_deterministic() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--deterministic is not supported by this backend",
        ));
    }
    validate_soft_reset(
        cfg.soft_reset_watermark,
        cfg.soft_reset_keep_tail,
        cfg.ctx_size,
        cfg.max_sessions,
        cfg.embed_only,
    )
    .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    listener.set_nonblocking(true)?;
    let counts = Counts::new();
    thread::scope(|scope| {
        let (jobs, ready) = mpsc::channel::<QueuedWork>();
        let counts = &counts;
        let acceptor = thread::Builder::new()
            .name("serve-accept".to_owned())
            .spawn_scoped(scope, move || {
                accept_connections(listener, cfg, queue, &tx, counts);
            })?;
        let dispatch = thread::Builder::new()
            .name("serve-control".to_owned())
            .spawn_scoped(scope, move || {
                while let Ok(msg) = control.recv() {
                    let work = match msg {
                        Control::Job(job) => QueuedWork::Generate(job),
                        Control::Embed(ejob) => QueuedWork::Embed(ejob),
                        Control::Shutdown => break,
                    };
                    if let Err(mpsc::SendError(work)) = jobs.send(work) {
                        refuse_work(work, counts);
                        break;
                    }
                }
                queue.begin_shutdown();
                drop(jobs);
                // Drain handoffs that raced shutdown after all senders in
                // the connection handlers have returned.
                let accept_result = acceptor
                    .join()
                    .map_err(|_| io::Error::other("the acceptor thread panicked"));
                for msg in control.try_iter() {
                    match msg {
                        Control::Job(job) => refuse_job(*job, counts),
                        Control::Embed(ejob) => refuse_embed_job(*ejob, counts),
                        Control::Shutdown => {}
                    }
                }
                accept_result
            })
            .inspect_err(|_| queue.begin_shutdown())?;

        let ids = Ids::default();
        let mut sessions = SessionStore::new(cfg.max_sessions);
        counts.update_gpu_memory(model.gpu_memory());
        counts.update_snapshot_stats(model.snapshot_stats());
        let mut generations = 0;
        let mut embeddings = 0;
        for work in ready {
            if queue.is_shutting_down() {
                refuse_work(work, counts);
                continue;
            }
            match work {
                QueuedWork::Generate(job) => {
                    match run_job(*job, cfg, model, &ids, &mut sessions, queue, counts) {
                        JobOutcome::Generated => generations += 1,
                        JobOutcome::Embedded => embeddings += 1,
                        JobOutcome::Refused => {
                            counts.refused.fetch_add(1, Ordering::Relaxed);
                        }
                        JobOutcome::Cancelled => {
                            counts.cancelled.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    counts
                        .active_sessions
                        .store(sessions.len(), Ordering::Relaxed);
                }
                QueuedWork::Embed(ejob) => {
                    let emb_ref: Option<&mut (dyn crate::embed::EmbedModel + '_)> =
                        match embedder.as_mut() {
                            Some(e) => Some(&mut **e),
                            None => None,
                        };
                    match run_embed_job(*ejob, cfg, emb_ref, queue, counts) {
                        JobOutcome::Generated => generations += 1,
                        JobOutcome::Embedded => embeddings += 1,
                        JobOutcome::Refused => {
                            counts.refused.fetch_add(1, Ordering::Relaxed);
                        }
                        JobOutcome::Cancelled => {
                            counts.cancelled.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
        dispatch
            .join()
            .map_err(|_| io::Error::other("the control thread panicked"))??;
        Ok(ServeStats {
            generations,
            embeddings,
            refused: counts.refused.load(Ordering::Relaxed),
            busy: counts.busy.load(Ordering::Relaxed),
            queued: counts.queued.load(Ordering::Relaxed),
            timed_out: counts.timed_out.load(Ordering::Relaxed),
            cancelled: counts.cancelled.load(Ordering::Relaxed),
        })
    })
}

fn accept_connections(
    listener: TcpListener,
    cfg: &ServeConfig,
    queue: &Arc<ServeQueue>,
    tx: &mpsc::Sender<Control>,
    counts: &Counts,
) {
    let gate = ConnectionGate::new();
    let parse_gate = ParseGate::default();
    let verify_gate = VerifyGate::new(CONCURRENT_X402_VERIFIES_MAX);
    let gate = &gate;
    let parse_gate = &parse_gate;
    let verify_gate = &verify_gate;
    thread::scope(|scope| {
        while !queue.is_shutting_down() {
            let (stream, peer_addr) = match listener.accept() {
                Ok(pair) => pair,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => {
                    thread::park_timeout(Duration::from_millis(10));
                    continue;
                }
            };
            // Accepted sockets inherit listener flags on some platforms.
            if stream.set_nonblocking(false).is_err() {
                continue;
            }
            let peer = peer_addr.ip();
            let Some((slot, pre_auth)) = gate.take(peer) else {
                counts.refused.fetch_add(1, Ordering::Relaxed);
                answer_overloaded(stream);
                continue;
            };
            let _ = thread::Builder::new()
                .name("serve-conn".to_owned())
                .spawn_scoped(scope, move || {
                    accept_one(
                        stream,
                        peer,
                        slot,
                        pre_auth,
                        gate,
                        parse_gate,
                        verify_gate,
                        cfg,
                        queue,
                        tx,
                        counts,
                    );
                });
        }
        drop(listener);
    });
}

fn refuse_work(work: QueuedWork, counts: &Counts) {
    match work {
        QueuedWork::Generate(job) => refuse_job(*job, counts),
        QueuedWork::Embed(ejob) => refuse_embed_job(*ejob, counts),
    }
}

fn refuse_embed_job(job: EmbedJob, counts: &Counts) {
    counts.refused.fetch_add(1, Ordering::Relaxed);
    let EmbedJob {
        mut stream,
        payment,
        lease,
        slot: _slot,
        ..
    } = job;
    drop(payment);
    drop(lease);
    let e = shutting_down_error();
    let _ = write_json(&mut stream, e.status, &error_json(&e));
}

#[allow(
    clippy::too_many_lines,
    reason = "embedding execution, disconnect guard, optional x402 settlement, and OpenAI JSON reply"
)]
fn run_embed_job(
    job: EmbedJob,
    cfg: &ServeConfig,
    embedder: Option<&mut (dyn crate::embed::EmbedModel + '_)>,
    queue: &Arc<ServeQueue>,
    counts: &Counts,
) -> JobOutcome {
    let EmbedJob {
        slot: _slot,
        mut stream,
        peer_probe,
        request,
        mut payment,
        lease,
    } = job;
    if peer_probe.disconnected(&stream) {
        drop(payment);
        drop(lease);
        return JobOutcome::Cancelled;
    }
    let Some(embedder) = embedder else {
        drop(payment);
        drop(lease);
        answer_error(
            &mut stream,
            &http_err(
                501,
                "embeddings_unsupported",
                "embeddings are not enabled on this server",
            ),
        );
        return JobOutcome::Refused;
    };
    // 1. Tokenize and validate sequence/batch bounds BEFORE x402 settlement so
    //    invalid or over-context batches never incur a charge and compute never
    //    races the settlement expiry budget (matching `run_job`'s boundary).
    let prepared = match embedder.prepare_batch(&request.inputs, request.dimensions) {
        Ok(p) => p,
        Err(crate::embed::EmbedError::InvalidInput(msg)) => {
            drop(payment);
            drop(lease);
            answer_error(&mut stream, &http_err(400, "invalid_request_error", msg));
            return JobOutcome::Refused;
        }
        Err(crate::embed::EmbedError::ContextLengthExceeded(msg)) => {
            drop(payment);
            drop(lease);
            answer_error(&mut stream, &http_err(400, "context_length_exceeded", msg));
            return JobOutcome::Refused;
        }
        Err(crate::embed::EmbedError::Cancelled) => {
            drop(payment);
            drop(lease);
            return JobOutcome::Cancelled;
        }
        Err(crate::embed::EmbedError::Internal(msg)) => {
            drop(payment);
            drop(lease);
            answer_error(&mut stream, &http_err(500, "embed_error", msg));
            return JobOutcome::Refused;
        }
    };
    if peer_probe.disconnected(&stream) {
        drop(payment);
        drop(lease);
        return JobOutcome::Cancelled;
    }

    // 2. Settle x402 BEFORE forward compute (identical commitment boundary to
    //    `/v1/chat/completions` and `/v1/responses`).
    let payment_header = if let (Some(xcfg), Some(vp)) = (cfg.x402.as_ref(), payment.take()) {
        if let Err(reason) = vp.parsed.check_validity_window(
            crate::x402::current_unix_seconds(),
            xcfg.settle_expiry_budget_s(),
        ) {
            vp.reservation.release();
            counts.x402.record_rejected();
            counts.x402.record_challenge();
            drop(lease);
            answer_payment_required(
                &mut stream,
                xcfg,
                &vp.resource_path,
                &vp.mime_type,
                &vp.model_alias,
                vp.parsed.amount,
                reason,
            );
            return JobOutcome::Refused;
        }
        match crate::x402::settle_with_facilitator(
            xcfg,
            &vp.parsed,
            &|| queue.is_shutting_down(),
            &|| peer_probe.disconnected(&stream),
        ) {
            Ok(crate::x402::SettleOutcome::Settled(receipt)) => {
                vp.reservation.mark_settled();
                counts.x402.record_settled(vp.parsed.amount);
                if peer_probe.disconnected(&stream) {
                    drop(lease);
                    return JobOutcome::Cancelled;
                }
                receipt.response_header_line
            }
            Ok(crate::x402::SettleOutcome::Rejected) => {
                vp.reservation.release();
                counts.x402.record_rejected();
                counts.x402.record_challenge();
                drop(lease);
                answer_payment_required(
                    &mut stream,
                    xcfg,
                    &vp.resource_path,
                    &vp.mime_type,
                    &vp.model_alias,
                    vp.parsed.amount,
                    crate::x402::REASON_SETTLE_REJECTED,
                );
                return JobOutcome::Refused;
            }
            Err((crate::x402::FacilitatorError::ClientDisconnected, sent)) => {
                if sent {
                    vp.reservation.mark_ambiguous();
                } else {
                    vp.reservation.release();
                }
                drop(lease);
                return JobOutcome::Cancelled;
            }
            Err((crate::x402::FacilitatorError::ShuttingDown, sent)) => {
                if sent {
                    vp.reservation.mark_ambiguous();
                } else {
                    vp.reservation.release();
                }
                drop(lease);
                answer_error(&mut stream, &shutting_down_error());
                return JobOutcome::Refused;
            }
            Err((e, sent)) => {
                if sent {
                    vp.reservation.mark_ambiguous();
                } else {
                    vp.reservation.release();
                }
                counts.x402.record_facilitator_error();
                eprintln!("x402 /settle failed on /v1/embeddings (sent={sent}): {e}");
                drop(lease);
                let msg = if sent {
                    "local x402 facilitator settlement failed after transmission; payment outcome may be ambiguous"
                } else {
                    "local x402 facilitator unavailable before settlement"
                };
                answer_error(&mut stream, &http_err(502, "x402_facilitator_error", msg));
                return JobOutcome::Refused;
            }
        }
    } else {
        String::new()
    };

    // 3. Execute forward pass with between-sequence disconnect polling.
    //    Once x402 settlement has succeeded (`!payment_header.is_empty()`),
    //    drain the paid request to completion even if graceful shutdown begins
    //    so a connected buyer is never charged without receiving their response
    //    and `PAYMENT-RESPONSE` receipt (matching `run_job`). Unpaid requests
    //    still abort promptly on shutdown with `503 shutting_down`.
    //    If inference fails after settlement, attach `payment_header` to the 500
    //    response so the buyer retains the on-chain receipt for reconciliation.
    let settled = !payment_header.is_empty();
    let out = match embedder.embed_prepared(&prepared, &|| {
        peer_probe.disconnected(&stream) || (!settled && queue.is_shutting_down())
    }) {
        Ok(o) => o,
        Err(crate::embed::EmbedError::Cancelled) => {
            drop(lease);
            if !settled && queue.is_shutting_down() && !peer_probe.disconnected(&stream) {
                answer_error(&mut stream, &shutting_down_error());
                return JobOutcome::Refused;
            }
            return JobOutcome::Cancelled;
        }
        Err(e) => {
            let err = http_err(500, "embed_error", e.to_string());
            drop(lease);
            let _ = write_json_with(&mut stream, err.status, &error_json(&err), &payment_header);
            linger_close(&mut stream);
            return JobOutcome::Refused;
        }
    };
    if peer_probe.disconnected(&stream) {
        drop(lease);
        return JobOutcome::Cancelled;
    }

    let body = format_embed_response_json(&request.model, &out, request.encoding_format);
    let usage_hdr = format!(
        "X-Slipstone-Usage: prompt_tokens={}, total_tokens={}, inputs={}, dimensions={}\r\n{payment_header}",
        out.prompt_tokens,
        out.prompt_tokens,
        out.embeddings.len(),
        out.embedding_dim
    );
    let wrote_ok = write_json_with(&mut stream, 200, &body, &usage_hdr).is_ok();
    let _ = stream.shutdown(Shutdown::Both);
    drop(lease);
    if !wrote_ok {
        return JobOutcome::Cancelled;
    }
    counts.embed_requests.fetch_add(1, Ordering::Relaxed);
    counts
        .embed_inputs
        .fetch_add(out.embeddings.len() as u64, Ordering::Relaxed);
    counts
        .embed_tokens
        .fetch_add(out.prompt_tokens as u64, Ordering::Relaxed);
    JobOutcome::Embedded
}

fn refuse_job(job: Job, counts: &Counts) {
    counts.refused.fetch_add(1, Ordering::Relaxed);
    let Job {
        mut stream,
        payment,
        lease,
        slot: _slot,
        ..
    } = job;
    // Release any unsettled x402 reservation before writing the refusal so an
    // immediate client retry never sees a transient duplicate-payment 402.
    drop(payment);
    drop(lease);
    let e = shutting_down_error();
    let _ = write_json(&mut stream, e.status, &error_json(&e));
}

enum JobOutcome {
    Generated,
    Embedded,
    Refused,
    Cancelled,
}

/// Check the context window and build any response-schema guide for `turn`.
fn finish_turn_preparation(
    turn: &mut Turn,
    cfg: &ServeConfig,
    text: String,
    tokens: Vec<u32>,
) -> Result<(String, Vec<u32>, Option<AnswerGuide>), HttpError> {
    if turn.fit_output_to_context {
        let room = cfg.ctx_size.saturating_sub(tokens.len());
        turn.max_output_tokens = turn.max_output_tokens.min(room);
        if turn.max_output_tokens == 0 {
            return Err(http_err(
                400,
                "context_length_exceeded",
                format!(
                    "{} prompt tokens leave no room in the context of {}",
                    tokens.len(),
                    cfg.ctx_size
                ),
            ));
        }
    }
    if tokens.len() + turn.max_output_tokens > cfg.ctx_size {
        return Err(http_err(
            400,
            "context_length_exceeded",
            format!(
                "{} prompt tokens and {} output tokens pass the context of {}",
                tokens.len(),
                turn.max_output_tokens,
                cfg.ctx_size
            ),
        ));
    }
    let guide = match &turn.schema {
        Some(schema) => Some(
            AnswerGuide::new(schema, &turn.tool_names, turn.suppress_thinking(), &text)
                .map_err(|e| http_err(400, "invalid_json_schema", e.0))?,
        ),
        None => None,
    };
    Ok((text, tokens, guide))
}

/// Render and tokenize the checked request and run its generation.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "session lookup, prompt preparation, optional x402 settlement, generation, and session commit"
)]
fn run_job<M: Model>(
    job: Job,
    cfg: &ServeConfig,
    model: &mut M,
    ids: &Ids,
    sessions: &mut SessionStore,
    queue: &Arc<ServeQueue>,
    counts: &Counts,
) -> JobOutcome {
    // `_slot` binds first, so it drops last: the connection's place is
    // given back only after its socket is closed.
    let Job {
        slot: _slot,
        mut stream,
        peer_probe,
        mut turn,
        wire,
        scope_digest,
        cache_policy,
        adapter,
        payment,
        lease,
    } = job;
    if peer_probe.disconnected(&stream) {
        drop(payment);
        return JobOutcome::Cancelled;
    }
    let t0 = Instant::now();
    let max_prompt_bytes = cfg.ctx_size.saturating_mul(256).max(4096);
    let mut prior_call_names: Vec<(String, String, usize)> = Vec::new();
    let mut answered_call_ids: Vec<String> = Vec::new();
    let mut session_turn_boundaries: Vec<usize> = Vec::new();
    let mut resumed_preserved_prefix: Option<(usize, bool)> = None;
    let mut soft_reset_info: Option<(usize, usize)> = None;
    let mut prefix_hint = PrefixHint::Compute;
    let mut resumed_id: Option<String> = None;
    let logprobs_k = match &wire {
        Wire::Chat(o) if o.logprobs => Some(usize::from(o.top_logprobs.unwrap_or(0))),
        _ => None,
    };
    let mut active_adapter_digest: Option<[u8; 32]> = None;
    let mut effective_scope = scope_digest;
    let prepared = (|| {
        if scope_digest != [0_u8; 32] && !model.supports_scope_isolation() {
            return Err(http_err(
                501,
                "scope_unsupported",
                "X-Slipstone-Scope isolation is not supported by this backend",
            ));
        }
        if cache_policy != CachePolicy::Private && !model.supports_cache_policy() {
            return Err(http_err(
                501,
                "cache_policy_unsupported",
                "X-Slipstone-Cache-Policy is not supported by this backend",
            ));
        }
        if cache_policy == CachePolicy::PublicSystemOnly && !cfg.public_system_cache {
            return Err(http_err(
                403,
                "public_system_cache_disabled",
                "X-Slipstone-Cache-Policy: public-system-only requires --public-system-cache",
            ));
        }
        if adapter.is_some() && !model.supports_adapters() {
            return Err(http_err(
                501,
                "adapter_unsupported",
                "X-Slipstone-Adapter is not supported by this backend",
            ));
        }
        if adapter.is_some() && cache_policy == CachePolicy::PublicSystemOnly {
            return Err(http_err(
                400,
                "bad_request",
                "X-Slipstone-Cache-Policy: public-system-only cannot be combined with X-Slipstone-Adapter",
            ));
        }
        active_adapter_digest = model.resolve_adapter(adapter.as_deref())?;
        effective_scope = crate::lora::effective_adapter_scope(scope_digest, active_adapter_digest);
        if logprobs_k.is_some() && !model.supports_logprobs() {
            return Err(http_err(
                501,
                "logprobs_unsupported",
                "logprobs is not supported by this backend",
            ));
        }
        let uses_session = turn.store || turn.previous_response_id.is_some();
        if uses_session && !model.supports_token_sessions() {
            return Err(http_err(
                400,
                "unsupported",
                "token-ID sessions are not supported by this model",
            ));
        }
        if let Some(prev_id) = turn.previous_response_id.clone() {
            let Some(prev) = sessions
                .get(&prev_id)
                .filter(|e| e.scope_digest == effective_scope)
                .cloned()
            else {
                return Err(http_err(
                    404,
                    "previous_response_id_not_found",
                    format!("no stored response {prev_id:?}"),
                ));
            };
            if prev.fast_mode != turn.fast_mode || prev.dialect != model.dialect() {
                return Err(http_err(
                    400,
                    "bad_request",
                    "previous_response_id: model mismatch",
                ));
            }
            if turn.tools.is_empty() {
                turn.tools.clone_from(&prev.tools);
                turn.tool_names.clone_from(&prev.tool_names);
                turn.tool_docs.clone_from(&prev.tool_docs);
            } else if turn.tool_docs != prev.tool_docs {
                return Err(http_err(
                    400,
                    "bad_request",
                    "previous_response_id: tools must match the stored response",
                ));
            }
            if turn.effort.is_none() {
                turn.effort.clone_from(&prev.effort);
            } else if turn.effort != prev.effort {
                return Err(http_err(
                    400,
                    "bad_request",
                    "previous_response_id: reasoning.effort must match the stored response",
                ));
            }
            answered_call_ids.clone_from(&prev.answered_call_ids);
            let p = prev.preserved_prefix_len.min(prev.tokens.len());
            let mut has_tool_output = false;
            let mut must_keep_from: Option<usize> = None;
            for msg in &mut turn.messages {
                if msg.role == "tool" {
                    has_tool_output = true;
                    if answered_call_ids.iter().any(|cid| cid == &msg.tool_call_id) {
                        return Err(http_err(
                            400,
                            "bad_request",
                            format!(
                                "duplicate tool output for call_id {:?} on previous_response_id",
                                msg.tool_call_id
                            ),
                        ));
                    }
                    let Some((_, name, call_pos)) = prev
                        .call_names
                        .iter()
                        .rev()
                        .find(|(cid, _, _)| cid == &msg.tool_call_id)
                    else {
                        return Err(http_err(
                            400,
                            "bad_request",
                            format!(
                                "unknown call_id {:?} for previous_response_id",
                                msg.tool_call_id
                            ),
                        ));
                    };
                    let call_turn_start = prev
                        .turn_boundaries
                        .iter()
                        .copied()
                        .rev()
                        .find(|&b| b <= *call_pos)
                        .unwrap_or(p);
                    must_keep_from = Some(
                        must_keep_from.map_or(call_turn_start, |cur| cur.min(call_turn_start)),
                    );
                    msg.tool_name = name.clone();
                    answered_call_ids.push(msg.tool_call_id.clone());
                }
            }
            let (mut delta_text, delta_tokens, turn_start_offset) =
                model.tokenize_delta_for_session(!prev.ended_eos, false, &turn)?;
            if delta_text.len() > max_prompt_bytes {
                return Err(http_err(
                    400,
                    "context_length_exceeded",
                    format!(
                        "rendered delta ({} bytes) exceeds the context of {} tokens",
                        delta_text.len(),
                        cfg.ctx_size
                    ),
                ));
            }
            let candidate_len = prev.tokens.len().saturating_add(delta_tokens.len());
            let effective_min_out = if turn.fit_output_to_context {
                1
            } else {
                turn.max_output_tokens
            };
            let needs_soft_reset = cfg.soft_reset_watermark > 0
                && prev.can_soft_reset
                && (candidate_len > cfg.soft_reset_watermark
                    || candidate_len.saturating_add(effective_min_out) > cfg.ctx_size);

            let tokens = if needs_soft_reset {
                let keep_tail = effective_soft_reset_keep_tail(
                    cfg.soft_reset_watermark,
                    cfg.soft_reset_keep_tail,
                );
                let max_fit = cfg.ctx_size.saturating_sub(effective_min_out);
                let target_prompt = p.saturating_add(keep_tail).min(max_fit);
                let eligible_cut = |&b: &usize| -> bool {
                    b > p && b < prev.tokens.len() && must_keep_from.is_none_or(|mk| b <= mk)
                };
                if let Some(cut) = prev.turn_boundaries.iter().copied().find(|b| {
                    eligible_cut(b)
                        && p.saturating_add(prev.tokens.len().saturating_sub(*b))
                            .saturating_add(delta_tokens.len())
                            <= target_prompt
                }) {
                    let dropped = cut.saturating_sub(p);
                    let prefix = prev.tokens.get(..p).unwrap_or_default();
                    let tail = prev.tokens.get(cut..).unwrap_or_default();
                    let mut compacted = Vec::with_capacity(
                        prefix
                            .len()
                            .saturating_add(tail.len())
                            .saturating_add(delta_tokens.len()),
                    );
                    compacted.extend_from_slice(prefix);
                    compacted.extend_from_slice(tail);
                    let new_turn_b = turn_start_offset
                        .filter(|&off| off < delta_tokens.len())
                        .map(|off| compacted.len().saturating_add(off));
                    compacted.extend_from_slice(&delta_tokens);
                    session_turn_boundaries = prev
                        .turn_boundaries
                        .iter()
                        .copied()
                        .filter(|&b| b > cut && b < prev.tokens.len())
                        .map(|b| p.saturating_add(b.saturating_sub(cut)))
                        .collect();
                    if let Some(mk) = must_keep_from {
                        let mk_rebased = p.saturating_add(mk.saturating_sub(cut));
                        session_turn_boundaries.retain(|&b| b <= mk_rebased);
                    }
                    if !has_tool_output
                        && let Some(b) = new_turn_b
                        && b > p
                        && b < compacted.len()
                    {
                        session_turn_boundaries.push(b);
                    }
                    prior_call_names = prev
                        .call_names
                        .into_iter()
                        .filter(|(_, _, pos)| *pos >= cut)
                        .map(|(cid, name, pos)| {
                            (cid, name, p.saturating_add(pos.saturating_sub(cut)))
                        })
                        .collect();
                    if dropped > 0 {
                        soft_reset_info = Some((dropped, compacted.len()));
                    }
                    compacted
                } else if must_keep_from.is_none() && prev.tokens.len() > p {
                    // Drop all prior non-system turns cleanly and start directly
                    // after the closed system/BOS prefix with zero duplicate closing tags.
                    let (fresh_text, fresh_tokens, _) =
                        model.tokenize_delta_for_session(false, true, &turn)?;
                    if fresh_text.len() > max_prompt_bytes {
                        return Err(http_err(
                            400,
                            "context_length_exceeded",
                            format!(
                                "rendered delta ({} bytes) exceeds the context of {} tokens",
                                fresh_text.len(),
                                cfg.ctx_size
                            ),
                        ));
                    }
                    delta_text = fresh_text;
                    let dropped = prev.tokens.len().saturating_sub(p);
                    let prefix = prev.tokens.get(..p).unwrap_or_default();
                    let mut compacted =
                        Vec::with_capacity(prefix.len().saturating_add(fresh_tokens.len()));
                    compacted.extend_from_slice(prefix);
                    compacted.extend_from_slice(&fresh_tokens);
                    session_turn_boundaries.clear();
                    prior_call_names.clear();
                    if dropped > 0 {
                        soft_reset_info = Some((dropped, compacted.len()));
                    }
                    compacted
                } else if let Some(cut) = prev
                    .turn_boundaries
                    .iter()
                    .copied()
                    .rev()
                    .find(eligible_cut)
                {
                    // Preserve active tool-call turn(s) while dropping all earlier turns.
                    let dropped = cut.saturating_sub(p);
                    let prefix = prev.tokens.get(..p).unwrap_or_default();
                    let tail = prev.tokens.get(cut..).unwrap_or_default();
                    let mut compacted = Vec::with_capacity(
                        prefix
                            .len()
                            .saturating_add(tail.len())
                            .saturating_add(delta_tokens.len()),
                    );
                    compacted.extend_from_slice(prefix);
                    compacted.extend_from_slice(tail);
                    let new_turn_b = turn_start_offset
                        .filter(|&off| off < delta_tokens.len())
                        .map(|off| compacted.len().saturating_add(off));
                    compacted.extend_from_slice(&delta_tokens);
                    session_turn_boundaries = prev
                        .turn_boundaries
                        .iter()
                        .copied()
                        .filter(|&b| b > cut && b < prev.tokens.len())
                        .map(|b| p.saturating_add(b.saturating_sub(cut)))
                        .collect();
                    if let Some(mk) = must_keep_from {
                        let mk_rebased = p.saturating_add(mk.saturating_sub(cut));
                        session_turn_boundaries.retain(|&b| b <= mk_rebased);
                    }
                    if !has_tool_output
                        && let Some(b) = new_turn_b
                        && b > p
                        && b < compacted.len()
                    {
                        session_turn_boundaries.push(b);
                    }
                    prior_call_names = prev
                        .call_names
                        .into_iter()
                        .filter(|(_, _, pos)| *pos >= cut)
                        .map(|(cid, name, pos)| {
                            (cid, name, p.saturating_add(pos.saturating_sub(cut)))
                        })
                        .collect();
                    if dropped > 0 {
                        soft_reset_info = Some((dropped, compacted.len()));
                    }
                    compacted
                } else {
                    let mut full = Vec::with_capacity(candidate_len);
                    full.extend_from_slice(&prev.tokens);
                    let new_turn_b = turn_start_offset
                        .filter(|&off| off < delta_tokens.len())
                        .map(|off| full.len().saturating_add(off));
                    full.extend_from_slice(&delta_tokens);
                    session_turn_boundaries = prev.turn_boundaries;
                    if let Some(mk) = must_keep_from {
                        session_turn_boundaries.retain(|&b| b <= mk);
                    }
                    if !has_tool_output
                        && let Some(b) = new_turn_b
                        && b > p
                        && b < full.len()
                    {
                        session_turn_boundaries.push(b);
                    }
                    prior_call_names = prev.call_names;
                    full
                }
            } else {
                let mut full = Vec::with_capacity(candidate_len);
                full.extend_from_slice(&prev.tokens);
                let new_turn_b = turn_start_offset
                    .filter(|&off| off < delta_tokens.len())
                    .map(|off| full.len().saturating_add(off));
                full.extend_from_slice(&delta_tokens);
                session_turn_boundaries = prev.turn_boundaries;
                if let Some(mk) = must_keep_from {
                    session_turn_boundaries.retain(|&b| b <= mk);
                }
                if !has_tool_output
                    && let Some(b) = new_turn_b
                    && b > p
                    && b < full.len()
                {
                    session_turn_boundaries.push(b);
                }
                prior_call_names = prev.call_names;
                full
            };
            resumed_preserved_prefix = Some((p, prev.can_soft_reset));
            prefix_hint = PrefixHint::Inherit(prev.system_prefix_len);
            resumed_id = Some(prev_id);
            return Ok((delta_text, tokens));
        }

        let text = model.render_turn(&turn)?;
        // Refuse prompts whose raw UTF-8 byte length cannot possibly fit in the
        // context window before spending CPU in the tokenizer (#11, #32).
        if text.len() > max_prompt_bytes {
            return Err(http_err(
                400,
                "context_length_exceeded",
                format!(
                    "rendered prompt ({} bytes) exceeds the context of {} tokens",
                    text.len(),
                    cfg.ctx_size
                ),
            ));
        }
        let tokens = model
            .tokenize_turn(&turn, &text)
            .map_err(|e| http_err(400, "tokenize", e))?;
        let tokens = model
            .expand_images(tokens, &turn.images)
            .map_err(|e| http_err(400, "invalid_image", e))?;
        for msg in &turn.messages {
            for call in &msg.tool_calls {
                if !call.id.is_empty() {
                    prior_call_names.push((call.id.clone(), call.function.name.clone(), 0));
                }
            }
            if msg.role == "tool" && !msg.tool_call_id.is_empty() {
                answered_call_ids.push(msg.tool_call_id.clone());
            }
        }
        Ok((text, tokens))
    })();
    if peer_probe.disconnected(&stream) {
        drop(payment);
        model.discard_images();
        return JobOutcome::Cancelled;
    }
    let session_resp_id = if matches!(&wire, Wire::Responses) && turn.store && cfg.max_sessions > 0
    {
        match ids.try_session_id("resp") {
            Ok(id) => Some(id),
            Err(e) => {
                drop(payment);
                model.discard_images();
                drop(lease);
                answer_error(&mut stream, &e);
                return JobOutcome::Refused;
            }
        }
    } else {
        None
    };
    let prepared =
        prepared.and_then(|(text, tokens)| finish_turn_preparation(&mut turn, cfg, text, tokens));
    let (text, tokens, guide) = match prepared {
        Ok(p) => p,
        Err(e) => {
            drop(payment);
            model.discard_images();
            drop(lease);
            answer_error(&mut stream, &e);
            return JobOutcome::Refused;
        }
    };
    if peer_probe.disconnected(&stream) {
        drop(payment);
        model.discard_images();
        return JobOutcome::Cancelled;
    }
    let payment_header = if let (Some(vp), Some(xcfg)) = (payment, cfg.x402.as_ref()) {
        if let Err(reason) = vp.parsed.check_validity_window(
            crate::x402::current_unix_seconds(),
            xcfg.settle_expiry_budget_s(),
        ) {
            vp.reservation.release();
            counts.x402.record_rejected();
            counts.x402.record_challenge();
            model.discard_images();
            drop(lease);
            answer_payment_required(
                &mut stream,
                xcfg,
                &vp.resource_path,
                &vp.mime_type,
                &vp.model_alias,
                vp.parsed.amount,
                reason,
            );
            return JobOutcome::Refused;
        }
        match crate::x402::settle_with_facilitator(
            xcfg,
            &vp.parsed,
            &|| queue.is_shutting_down(),
            &|| peer_probe.disconnected(&stream),
        ) {
            Ok(crate::x402::SettleOutcome::Settled(receipt)) => {
                vp.reservation.mark_settled();
                counts.x402.record_settled(vp.parsed.amount);
                if peer_probe.disconnected(&stream) {
                    model.discard_images();
                    return JobOutcome::Cancelled;
                }
                receipt.response_header_line
            }
            Ok(crate::x402::SettleOutcome::Rejected) => {
                vp.reservation.release();
                counts.x402.record_rejected();
                counts.x402.record_challenge();
                model.discard_images();
                drop(lease);
                answer_payment_required(
                    &mut stream,
                    xcfg,
                    &vp.resource_path,
                    &vp.mime_type,
                    &vp.model_alias,
                    vp.parsed.amount,
                    crate::x402::REASON_SETTLE_REJECTED,
                );
                return JobOutcome::Refused;
            }
            Err((crate::x402::FacilitatorError::ClientDisconnected, sent)) => {
                if sent {
                    vp.reservation.mark_ambiguous();
                } else {
                    vp.reservation.release();
                }
                model.discard_images();
                drop(lease);
                return JobOutcome::Cancelled;
            }
            Err((crate::x402::FacilitatorError::ShuttingDown, sent)) => {
                if sent {
                    vp.reservation.mark_ambiguous();
                } else {
                    vp.reservation.release();
                }
                model.discard_images();
                drop(lease);
                answer_error(&mut stream, &shutting_down_error());
                return JobOutcome::Refused;
            }
            Err((e, sent)) => {
                if sent {
                    vp.reservation.mark_ambiguous();
                } else {
                    vp.reservation.release();
                }
                counts.x402.record_facilitator_error();
                eprintln!("x402 /settle failed (sent={sent}): {e}");
                model.discard_images();
                drop(lease);
                let msg = if sent {
                    "local x402 facilitator settlement failed after transmission; payment outcome may be ambiguous"
                } else {
                    "local x402 facilitator unavailable before settlement"
                };
                answer_error(&mut stream, &http_err(502, "x402_facilitator_error", msg));
                return JobOutcome::Refused;
            }
        }
    } else {
        String::new()
    };
    if let Some(prev_id) = resumed_id {
        sessions.touch(&prev_id);
    }
    let streamed = !matches!(&wire, Wire::Chat(o) if !o.stream);
    let mut extra = match &wire {
        Wire::Chat(o) => o.header(),
        Wire::Responses => String::new(),
    };
    if let Some(base) = model.base_digest() {
        let _ = write!(
            extra,
            "X-Slipstone-Base-Digest: {}\r\n",
            crate::snapshot::format_hex_32(&base)
        );
    }
    if let Some(ad) = active_adapter_digest {
        let _ = write!(
            extra,
            "X-Slipstone-Adapter-Digest: {}\r\n",
            crate::snapshot::format_hex_32(&ad)
        );
        counts.adapter_requests.fetch_add(1, Ordering::Relaxed);
    }
    if cfg.deterministic && model.supports_deterministic() {
        extra.push_str("X-Slipstone-Deterministic: tier=family\r\n");
    }
    if let Some((dropped, kept)) = soft_reset_info {
        let _ = write!(
            extra,
            "X-Slipstone-Soft-Reset: dropped_tokens={dropped}, kept_tokens={kept}\r\n"
        );
    }
    counts
        .adapters_loaded
        .store(model.loaded_adapters(), Ordering::Relaxed);
    extra.push_str(&payment_header);
    let out = if streamed {
        extra.push_str(&crate::x402::format_usage_header_stream(
            tokens.len(),
            turn.max_output_tokens,
        ));
        let Ok(sse) = ChunkedSse::start_with(&stream, &extra) else {
            model.discard_images();
            return JobOutcome::Cancelled;
        };
        Out::Sse(sse)
    } else {
        Out::Whole(&stream, extra)
    };
    model.set_fast_mode(turn.fast_mode);
    model.set_sampling(&turn.sampling);
    model.set_scope_digest(effective_scope);
    model.set_cache_policy(cache_policy);
    model.set_logprobs_request(logprobs_k);
    model.set_deterministic(cfg.deterministic);
    match cache_policy {
        CachePolicy::Bypass => {
            counts.cache_policy_bypass.fetch_add(1, Ordering::Relaxed);
        }
        CachePolicy::PublicSystemOnly => {
            counts
                .cache_policy_public_system
                .fetch_add(1, Ordering::Relaxed);
        }
        CachePolicy::Private => {}
    }
    let StreamOutcome {
        alive,
        parser_failed,
        completed_session,
        metrics,
        timing_padded,
    } = stream_generation(
        out,
        StreamInput {
            turn: &turn,
            wire: &wire,
            tokens: &tokens,
            prompt: &text,
            guide,
            prefix_hint,
            cache_policy,
            session_resp_id,
        },
        cfg,
        (model, lease),
        ids,
        t0,
    );
    if timing_padded {
        counts
            .timing_padded_requests
            .fetch_add(1, Ordering::Relaxed);
    }
    counts.update_gpu_memory(model.gpu_memory());
    counts.update_snapshot_stats(model.snapshot_stats());
    if let Some(m) = metrics {
        if alive
            && !parser_failed
            && let Some((dropped, _)) = soft_reset_info
        {
            counts.soft_resets.fetch_add(1, Ordering::Relaxed);
            counts
                .soft_reset_dropped_tokens
                .fetch_add(dropped as u64, Ordering::Relaxed);
        }
        counts.record_generation(
            tokens.len(),
            m.cached_tokens,
            m.emitted,
            m.first_token_ms,
            m.decode_ms,
            model.speculative_stats(),
        );
    }
    if alive
        && turn.store
        && cfg.max_sessions > 0
        && let Some(done) = completed_session
    {
        let total = tokens.len().saturating_add(done.gen_tokens.len());
        if total <= cfg.ctx_size {
            let mut full = Vec::with_capacity(total);
            full.extend_from_slice(&tokens);
            full.extend_from_slice(&done.gen_tokens);
            if let Some((cid, name)) = done.last_call {
                prior_call_names.push((cid, name, tokens.len()));
            }
            if prior_call_names.len() > TOOL_INPUT_MAX {
                let drop_n = prior_call_names.len().saturating_sub(TOOL_INPUT_MAX);
                prior_call_names.drain(..drop_n);
            }
            if answered_call_ids.len() > TOOL_INPUT_MAX {
                let drop_n = answered_call_ids.len().saturating_sub(TOOL_INPUT_MAX);
                answered_call_ids.drain(..drop_n);
            }
            let (preserved_prefix_len, can_soft_reset) = match resumed_preserved_prefix {
                Some((p, ok)) => (p.min(full.len()), ok),
                None => match model.session_prefix_len(&turn, &tokens) {
                    Some(n) if n < tokens.len() => (n.min(full.len()), true),
                    // Fail closed: never drop unverified system/tools/effort framing.
                    _ => (0, false),
                },
            };
            sessions.insert(SessionEntry {
                id: done.id,
                scope_digest: effective_scope,
                fast_mode: turn.fast_mode,
                dialect: model.dialect(),
                tokens: full,
                ended_eos: done.ended_eos,
                tools: turn.tools,
                tool_names: turn.tool_names,
                tool_docs: turn.tool_docs,
                effort: turn.effort,
                system_prefix_len: done.system_prefix_len,
                preserved_prefix_len,
                can_soft_reset,
                turn_boundaries: session_turn_boundaries,
                call_names: prior_call_names,
                answered_call_ids,
                last_used: 0,
            });
        }
    }
    let _ = stream.shutdown(Shutdown::Both);
    if alive {
        JobOutcome::Generated
    } else {
        JobOutcome::Cancelled
    }
}

/// Streaming parser for Qwen 3.5 / Bonsai 2.5 (`<think>...</think>` and `<tool_call>...</tool_call>`).
#[derive(Default)]
struct Qwen35Parser {
    in_think: bool,
    in_tool: bool,
    dropped_tool_frame: bool,
    buf: String,
    tool_buf: String,
    /// The declared tools: a parameter declared as a string is read as text.
    tools: Vec<Tool>,
}

impl Qwen35Parser {
    fn new(starts_in_think: bool, tools: &[Tool]) -> Self {
        Self {
            in_think: starts_in_think,
            in_tool: false,
            dropped_tool_frame: false,
            buf: String::new(),
            tool_buf: String::new(),
            tools: tools.to_vec(),
        }
    }

    /// Whether `tool` declares its parameter `key` as a string and nothing else.
    fn is_text(&self, tool: &str, key: &str) -> bool {
        self.tools
            .iter()
            .find(|t| t.function.name == tool)
            .and_then(|t| t.function.parameters.properties.as_ref())
            .and_then(|p| p.get(key))
            .is_some_and(|p| matches!(p.type_.0.as_slice(), [only] if only == "string"))
    }

    fn parse_tool_call(&self, raw: &str) -> Option<ToolCall> {
        let trimmed = raw.trim();
        // Support both JSON `{"name": "...", "arguments": {...}}` and Qwen3.5 XML
        // `<function=name><parameter=k>v</parameter></function>`.
        if trimmed.starts_with('{') {
            if let Ok(Json::Object(ref map)) = go_json::parse(trimmed) {
                let name = map.iter().find(|(k, _)| k == "name").and_then(|(_, v)| {
                    if let Json::String(s) = v
                        && !s.trim().is_empty()
                    {
                        Some(s.clone())
                    } else {
                        None
                    }
                })?;
                let mut args = ToolCallFunctionArguments::new();
                if let Some((_, val)) = map.iter().find(|(k, _)| k == "arguments") {
                    let Json::Object(am) = val else {
                        return None;
                    };
                    for (k, v) in am {
                        let a = go_json::to_any(v, false).ok()?;
                        args.set(k, a);
                    }
                }
                return Some(ToolCall {
                    id: String::new(),
                    function: ToolCallFunction {
                        index: 0,
                        name,
                        arguments: args,
                    },
                });
            }
            return None;
        }
        let fn_start = trimmed.find("<function=")?;
        if !trimmed[..fn_start].trim().is_empty() {
            return None;
        }
        let after_eq = &trimmed[fn_start + "<function=".len()..];
        let fn_end = after_eq.find('>')?;
        let name = after_eq[..fn_end].trim().to_owned();
        if name.is_empty()
            || name.contains('<')
            || name.contains('>')
            || name.chars().any(char::is_whitespace)
        {
            return None;
        }
        let after_open = &after_eq[fn_end + 1..];
        // Require a complete closing `</function>` tag with no unconsumed trailing
        // framing so a truncated or malformed call never executes or enters sessions.
        let close = after_open.find("</function>")?;
        if !after_open[close + "</function>".len()..].trim().is_empty() {
            return None;
        }
        let mut body = &after_open[..close];
        let mut args = ToolCallFunctionArguments::new();
        while let Some(ps) = body.find("<parameter=") {
            if !body[..ps].trim().is_empty() {
                return None;
            }
            let after_p = &body[ps + "<parameter=".len()..];
            let pe = after_p.find('>')?;
            let key = after_p[..pe].trim().to_owned();
            if key.is_empty()
                || key.contains('<')
                || key.contains('>')
                || key.chars().any(char::is_whitespace)
            {
                return None;
            }
            let val_rest = &after_p[pe + 1..];
            let vc = val_rest.find("</parameter>")?;
            // The model writes a value bare, on lines of its own. So a declared
            // string is the text between those two line ends, whatever it spells
            // (`123`, `null`, a JSON document, text that ends in spaces); any
            // other value is JSON, or failing that its text.
            let written = &val_rest[..vc];
            let json_val = if self.is_text(&name, &key) {
                let text = written.strip_prefix('\n').unwrap_or(written);
                Json::String(text.strip_suffix('\n').unwrap_or(text).to_owned())
            } else {
                let raw_val = written.trim();
                go_json::parse(raw_val).unwrap_or_else(|_| Json::String(raw_val.to_owned()))
            };
            let a = go_json::to_any(&json_val, false).ok()?;
            args.set(&key, a);
            body = &val_rest[vc + "</parameter>".len()..];
        }
        if !body.trim().is_empty() {
            return None;
        }
        Some(ToolCall {
            id: String::new(),
            function: ToolCallFunction {
                index: 0,
                name,
                arguments: args,
            },
        })
    }

    /// Parse `chunk` (`done` on the last): the answer text and the thinking
    /// it closes, and the calls. A completed call ends the parse: what
    /// follows it stays unread, so the text returned is only ever the text
    /// before the call, and nothing after a call can end the answer before
    /// it (the caller makes the call and stops).
    fn add(&mut self, chunk: &str, done: bool) -> (String, String, Vec<ToolCall>) {
        self.buf.push_str(chunk);
        let mut content = String::new();
        let mut thinking = String::new();
        let mut calls = Vec::new();
        loop {
            if self.in_tool {
                if let Some(end) = self.buf.find("</tool_call>") {
                    self.tool_buf.push_str(&self.buf[..end]);
                    self.buf.drain(..end + "</tool_call>".len());
                    self.in_tool = false;
                    let call = self.parse_tool_call(&self.tool_buf);
                    self.tool_buf.clear();
                    if let Some(tc) = call {
                        calls.push(tc);
                        break;
                    }
                    self.dropped_tool_frame = true;
                    continue;
                }
                if done {
                    // Never promote an unclosed `<tool_call>` frame into an executable call.
                    self.in_tool = false;
                    self.dropped_tool_frame = true;
                    self.buf.clear();
                    self.tool_buf.clear();
                } else if self.buf.len() > 16 {
                    let keep = 15;
                    let mut split = self.buf.len() - keep;
                    while split > 0 && !self.buf.is_char_boundary(split) {
                        split -= 1;
                    }
                    self.tool_buf.push_str(&self.buf[..split]);
                    self.buf.drain(..split);
                }
                break;
            }
            if self.in_think {
                if let Some(end) = self.buf.find("</think>") {
                    thinking.push_str(&self.buf[..end]);
                    self.buf.drain(..end + "</think>".len());
                    self.in_think = false;
                    continue;
                }
                if done {
                    thinking.push_str(&self.buf);
                    self.buf.clear();
                } else if self.buf.len() > 12 {
                    let mut split = self.buf.len() - 10;
                    while split > 0 && !self.buf.is_char_boundary(split) {
                        split -= 1;
                    }
                    thinking.push_str(&self.buf[..split]);
                    self.buf.drain(..split);
                }
                break;
            }
            if let Some(ts) = self.buf.find("<think>") {
                let tc_pos = self.buf.find("<tool_call>");
                if tc_pos.is_none_or(|p| ts < p) {
                    content.push_str(&self.buf[..ts]);
                    self.buf.drain(..ts + "<think>".len());
                    self.in_think = true;
                    continue;
                }
            }
            if let Some(tc) = self.buf.find("<tool_call>") {
                content.push_str(&self.buf[..tc]);
                self.buf.drain(..tc + "<tool_call>".len());
                self.in_tool = true;
                continue;
            }
            if done {
                content.push_str(&self.buf);
                self.buf.clear();
            } else if self.buf.len() > 16 {
                let mut split = self.buf.len() - 14;
                while split > 0 && !self.buf.is_char_boundary(split) {
                    split -= 1;
                }
                content.push_str(&self.buf[..split]);
                self.buf.drain(..split);
            }
            break;
        }
        (content, thinking, calls)
    }

    /// Token-ID-gated streaming parse for Bonsai 2.5 / Qwen 3.5: frame
    /// transitions (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`)
    /// occur ONLY when `is_special` is `true` (a real GGUF control/user-defined
    /// token ID). Ordinary text tokens (`is_special == false`) never forge a
    /// tool call, close thinking prematurely, or suffer lookback buffering delay.
    fn add_token(
        &mut self,
        piece: &str,
        is_special: bool,
        done: bool,
    ) -> (String, String, Vec<ToolCall>) {
        let mut content = String::new();
        let mut thinking = String::new();
        let mut calls = Vec::new();

        if is_special {
            // Flush any lingering text buffer (defensive if mixed with `add`).
            if !self.buf.is_empty() {
                if self.in_tool {
                    self.tool_buf.push_str(&self.buf);
                } else if self.in_think {
                    thinking.push_str(&self.buf);
                } else {
                    content.push_str(&self.buf);
                }
                self.buf.clear();
            }
            match piece {
                "</tool_call>" if self.in_tool => {
                    self.in_tool = false;
                    let call = self.parse_tool_call(&self.tool_buf);
                    self.tool_buf.clear();
                    if let Some(tc) = call {
                        calls.push(tc);
                    } else {
                        self.dropped_tool_frame = true;
                    }
                }
                "</think>" if self.in_think => {
                    self.in_think = false;
                }
                "<think>" if !self.in_think && !self.in_tool => {
                    self.in_think = true;
                }
                "<tool_call>" if !self.in_think && !self.in_tool => {
                    self.in_tool = true;
                }
                _ if self.in_tool => {
                    self.tool_buf.push_str(piece);
                }
                // Ignore redundant or out-of-state framing control tokens.
                "<think>" | "</think>" | "<tool_call>" | "</tool_call>" => {}
                _ if self.in_think => {
                    thinking.push_str(piece);
                }
                _ => {
                    content.push_str(piece);
                }
            }
        } else if !piece.is_empty() {
            if self.in_tool {
                self.tool_buf.push_str(piece);
            } else if self.in_think {
                thinking.push_str(piece);
            } else {
                content.push_str(piece);
            }
        }

        if done {
            if !self.buf.is_empty() {
                if self.in_tool {
                    self.tool_buf.push_str(&self.buf);
                } else if self.in_think {
                    thinking.push_str(&self.buf);
                } else {
                    content.push_str(&self.buf);
                }
                self.buf.clear();
            }
            if self.in_tool {
                // Unclosed `<tool_call>` frame at EOF/truncation: never emit a callable tool.
                self.in_tool = false;
                self.dropped_tool_frame = true;
                self.tool_buf.clear();
            }
        }

        (content, thinking, calls)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MistralV15Mode {
    Content,
    Think,
    ToolName,
    ToolArgs,
    DropTool,
}

/// Streaming parser for Mistral v15 / `NemoChonk` output:
/// `[THINK]...[/THINK]` for reasoning and `[TOOL_CALLS]<name>[ARGS]<json_obj>`
/// for tool calls, strictly gated on Tekken v15 special-token IDs when `is_special`
/// is supplied so plain text can never forge control frames.
struct MistralV15Parser {
    declared_tools: Vec<String>,
    mode: MistralV15Mode,
    tool_name: String,
    tool_args: String,
    dropped_tool_frame: bool,
}

impl MistralV15Parser {
    fn new(tools: &[Tool]) -> Self {
        let declared_tools = tools.iter().map(|t| t.function.name.clone()).collect();
        Self {
            declared_tools,
            mode: MistralV15Mode::Content,
            tool_name: String::new(),
            tool_args: String::new(),
            dropped_tool_frame: false,
        }
    }

    fn finish_tool(&mut self) -> Option<ToolCall> {
        let name = self.tool_name.trim().to_owned();
        let raw_args = self.tool_args.trim().to_owned();
        self.tool_name.clear();
        self.tool_args.clear();
        self.mode = MistralV15Mode::Content;
        if name.is_empty() || !self.declared_tools.iter().any(|d| d == &name) {
            self.dropped_tool_frame = true;
            return None;
        }
        let Ok(doc) = go_json::parse(&raw_args) else {
            self.dropped_tool_frame = true;
            return None;
        };
        let Json::Object(ref entries) = doc else {
            self.dropped_tool_frame = true;
            return None;
        };
        let mut args = ToolCallFunctionArguments::default();
        for (k, v) in entries {
            let Ok(a) = go_json::to_any(v, false) else {
                self.dropped_tool_frame = true;
                return None;
            };
            args.set(k, a);
        }
        Some(ToolCall {
            id: String::new(),
            function: ToolCallFunction {
                index: 0,
                name,
                arguments: args,
            },
        })
    }

    fn add_token(
        &mut self,
        piece: &str,
        is_special: bool,
        done: bool,
        ended_eos: bool,
    ) -> (String, String, Vec<ToolCall>) {
        let mut content = String::new();
        let mut thinking = String::new();
        let mut calls = Vec::new();
        let in_tool = matches!(
            self.mode,
            MistralV15Mode::ToolName | MistralV15Mode::ToolArgs | MistralV15Mode::DropTool
        );

        if is_special {
            match piece {
                "[THINK]" if !in_tool => {
                    self.mode = MistralV15Mode::Think;
                }
                "[/THINK]" if self.mode == MistralV15Mode::Think => {
                    self.mode = MistralV15Mode::Content;
                }
                "[TOOL_CALLS]" => {
                    if self.declared_tools.is_empty() {
                        self.dropped_tool_frame = true;
                        self.mode = MistralV15Mode::DropTool;
                    } else {
                        if matches!(
                            self.mode,
                            MistralV15Mode::ToolName | MistralV15Mode::ToolArgs
                        ) && let Some(tc) = self.finish_tool()
                        {
                            calls.push(tc);
                        }
                        self.mode = MistralV15Mode::ToolName;
                    }
                }
                "[ARGS]" if self.mode == MistralV15Mode::ToolName => {
                    self.mode = MistralV15Mode::ToolArgs;
                }
                // Never leak raw Tekken control tokens into user text.
                _ => {}
            }
        } else if !piece.is_empty() {
            match self.mode {
                MistralV15Mode::ToolName => self.tool_name.push_str(piece),
                MistralV15Mode::ToolArgs => self.tool_args.push_str(piece),
                MistralV15Mode::DropTool => {}
                MistralV15Mode::Think => thinking.push_str(piece),
                MistralV15Mode::Content => content.push_str(piece),
            }
        }

        if done {
            match self.mode {
                MistralV15Mode::ToolName | MistralV15Mode::ToolArgs => {
                    if ended_eos {
                        if let Some(tc) = self.finish_tool() {
                            calls.push(tc);
                        }
                    } else {
                        // Truncated before `</s>`: drop unclosed Mistral v15 tool frame.
                        self.tool_name.clear();
                        self.tool_args.clear();
                        self.mode = MistralV15Mode::Content;
                        self.dropped_tool_frame = true;
                    }
                }
                MistralV15Mode::DropTool => {
                    self.mode = MistralV15Mode::Content;
                }
                MistralV15Mode::Content | MistralV15Mode::Think => {}
            }
        }

        (content, thinking, calls)
    }
}

enum StreamParser {
    Inkling2(Inkling2Parser),
    Qwen35(Qwen35Parser),
    MistralV15(MistralV15Parser),
}

impl StreamParser {
    /// Whether the parser discarded a truncated or malformed tool-call frame
    /// during this turn (disqualifying the turn from resumable session storage).
    const fn had_dropped_tool_frame(&self) -> bool {
        match self {
            Self::Inkling2(_) => false,
            Self::Qwen35(p) => p.dropped_tool_frame,
            Self::MistralV15(p) => p.dropped_tool_frame,
        }
    }
    /// The thinking-budget frame for `prompt`: Inkling 2's own. The Qwen 3.5
    /// and Mistral v15 dialects cap thinking via `--thinking-cap`.
    fn think_budget_frame(&self, prompt: &str) -> Option<ThinkBudgetFrame> {
        match self {
            Self::Inkling2(p) => p.think_budget_frame(prompt),
            Self::Qwen35(_) | Self::MistralV15(_) => None,
        }
    }
}

/// Where an answer's bytes go: chunked events as they come, or one JSON
/// body at the end (a chat request with `stream: false`) with its extra
/// header lines.
enum Out<'a> {
    Sse(ChunkedSse<&'a TcpStream>),
    Whole(&'a TcpStream, String),
}

impl Out<'_> {
    fn disconnected(&self) -> bool {
        sys::peer_disconnected(match self {
            Out::Sse(s) => s.w,
            Out::Whole(w, _) => w,
        })
    }

    /// Send `bytes` now (events); a whole answer sends nothing yet.
    fn send(&mut self, bytes: &[u8]) -> io::Result<()> {
        match self {
            Out::Sse(s) => s.chunk(bytes),
            Out::Whole(..) => Ok(()),
        }
    }
}

/// An answer's events in the API its request came by.
#[derive(Debug)]
enum Events {
    Responses(ResponseStream),
    Chat(ChatStream),
}

impl Events {
    fn start(&mut self, out: &mut Vec<u8>) {
        match self {
            Events::Responses(r) => r.start(out),
            Events::Chat(c) => c.start(out),
        }
    }

    fn called(&self) -> bool {
        match self {
            Events::Responses(r) => r.called(),
            Events::Chat(c) => c.called(),
        }
    }

    fn thinking(&mut self, delta: &str, ids: &Ids, out: &mut Vec<u8>) {
        match self {
            Events::Responses(r) => r.thinking(delta, ids, out),
            Events::Chat(c) => c.thinking(delta, out),
        }
    }

    fn text_with_logprobs(
        &mut self,
        delta: &str,
        logprobs: &[TokenLogprob],
        ids: &Ids,
        out: &mut Vec<u8>,
    ) {
        match self {
            Events::Responses(r) => r.text(delta, ids, out),
            Events::Chat(c) => c.text_with_logprobs(delta, logprobs, out),
        }
    }

    fn call(&mut self, name: &str, args: &str, ids: &Ids, out: &mut Vec<u8>) -> Result<(), String> {
        match self {
            Events::Responses(r) => r.call(name, args, ids, out),
            Events::Chat(c) => c.call(name, args, ids, out),
        }
    }

    fn finish(&mut self, how: Finish, usage: Usage, out: &mut Vec<u8>) {
        match self {
            Events::Responses(r) => r.finish(how, usage, out),
            Events::Chat(c) => c.finish(how, usage, out),
        }
    }

    fn error(&mut self, message: &str, out: &mut Vec<u8>) {
        match self {
            Events::Responses(r) => r.error(message, out),
            Events::Chat(c) => c.error(message, out),
        }
    }

    fn response_id(&self) -> Option<&str> {
        match self {
            Events::Responses(r) => Some(r.id()),
            Events::Chat(_) => None,
        }
    }

    fn last_call(&self) -> Option<(String, String)> {
        match self {
            Events::Responses(r) => r.last_call().cloned(),
            Events::Chat(_) => None,
        }
    }
}

/// The stop sequences over a stream of visible answer text. The answer ends
/// before the stop sequence that starts first in the whole text, whichever
/// completes first and however the text is cut into chunks: text is let
/// through as soon as no stop sequence can begin in it, and held back while
/// one may (the longest tail of the text that begins a stop sequence, never
/// as much as the longest one). A sequence that completes while a longer one
/// that starts before it may still complete is held too, with all from that
/// earlier start: the text to come decides between them, and the end of the
/// answer ([`StopBuffer::finish`]) decides for the one found. Each sequence is
/// followed by its own Knuth-Morris-Pratt automaton, so every byte is looked
/// at once whatever the sequences' length. Held text always starts on a
/// character boundary: it begins a stop sequence, which begins with one.
#[derive(Clone, Debug, Default)]
pub struct StopBuffer {
    /// Each sequence's bytes, its failure table and how much of it the text
    /// so far ends with.
    stops: Vec<(Vec<u8>, Vec<usize>, usize)>,
    held: String,
    /// Where in `held` the earliest stop sequence completed so far starts,
    /// while one that starts before it may still complete.
    found: Option<usize>,
}

impl StopBuffer {
    /// A buffer over `stops` (empty strings are never matched).
    #[must_use]
    pub fn new(stops: &[String]) -> Self {
        let stops = stops
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| {
                let b = s.as_bytes().to_vec();
                let mut fail = vec![0_usize; b.len()];
                let mut k = 0_usize;
                for i in 1..b.len() {
                    while k > 0 && b.get(i) != b.get(k) {
                        k = fail.get(k - 1).copied().unwrap_or(0);
                    }
                    if b.get(i) == b.get(k) {
                        k += 1;
                    }
                    if let Some(f) = fail.get_mut(i) {
                        *f = k;
                    }
                }
                (b, fail, 0)
            })
            .collect();
        StopBuffer {
            stops,
            held: String::new(),
            found: None,
        }
    }

    /// Whether any stop sequence is followed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stops.is_empty()
    }

    /// Take `text`: what may be sent now, and whether a stop sequence ended
    /// the answer (the text before it sent, the sequence and all after it
    /// dropped). The one that starts first wins, and a stop sequence found
    /// ends the answer only once no stop sequence that starts before it can
    /// still complete; until then it is held.
    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_owned(), false);
        }
        let mut buf = core::mem::take(&mut self.held);
        let base = buf.len();
        buf.push_str(text);
        let mut first: Option<usize> = self.found.take();
        for (j, &byte) in text.as_bytes().iter().enumerate() {
            for (stop, fail, k) in &mut self.stops {
                while *k > 0 && stop.get(*k) != Some(&byte) {
                    *k = fail.get(*k - 1).copied().unwrap_or(0);
                }
                if stop.get(*k) == Some(&byte) {
                    *k += 1;
                }
                if *k == stop.len() {
                    // Ends at `base + j`: it began within what is held or new.
                    let start = (base + j + 1).saturating_sub(stop.len());
                    first = Some(first.map_or(start, |f| f.min(start)));
                    *k = fail.get(*k - 1).copied().unwrap_or(0);
                }
            }
        }
        // The earliest start of a stop sequence that may still complete: the
        // longest tail of the text that begins one.
        let partial = self.stops.iter().map(|s| s.2).max().unwrap_or(0);
        let open = buf.len().saturating_sub(partial);
        match first {
            Some(start) if start <= open => {
                for (_, _, k) in &mut self.stops {
                    *k = 0;
                }
                buf.truncate(start);
                (buf, true)
            }
            _ => {
                // Held from `open`, a stop sequence found after it with it.
                self.held = buf.split_off(open);
                self.found = first.map(|start| start - open);
                (buf, false)
            }
        }
    }

    /// The answer is over: the text held back, and whether a stop sequence
    /// ended it (one found while an earlier one could still complete, which
    /// now never will: the text before it, the rest dropped).
    pub fn finish(&mut self) -> (String, bool) {
        for (_, _, k) in &mut self.stops {
            *k = 0;
        }
        let mut held = core::mem::take(&mut self.held);
        match self.found.take() {
            Some(start) => {
                held.truncate(start);
                (held, true)
            }
            None => (held, false),
        }
    }
}

/// What the parser made of the output so far, sent as events.
struct Answer<'a> {
    rs: Events,
    parser: StreamParser,
    bytes: Vec<u8>,
    /// Logprob records for tokens currently buffered in `bytes` awaiting
    /// completion of a multi-byte UTF-8 sequence: `(remaining_bytes, record)`.
    pending_utf8_lps: VecDeque<(usize, TokenLogprob)>,
    /// Logprob records associated with visible text chunks currently buffered
    /// inside `stop` (`(byte_len, records)`).
    stop_held_lps: VecDeque<(usize, Vec<TokenLogprob>)>,
    out: Vec<u8>,
    turn: &'a Turn,
    ids: &'a Ids,
    usage: Usage,
    failed: Option<String>,
    /// The request's stop sequences over the visible answer.
    stop: StopBuffer,
    /// Whether a stop sequence ended the answer.
    stopped: bool,
}

impl Answer<'_> {
    /// Drain logprob records whose entire token falls within the next
    /// `released_bytes` bytes released from `self.stop`. A token split across
    /// a stop boundary stays held until its remaining bytes release (or is
    /// discarded if a stop sequence cuts it), preventing stop-sequence text
    /// from leaking via `logprobs.content`.
    fn drain_stop_lps(&mut self, mut released_bytes: usize) -> Vec<TokenLogprob> {
        let mut out = Vec::new();
        while released_bytes > 0 {
            let Some((front_len, _)) = self.stop_held_lps.front() else {
                break;
            };
            if *front_len <= released_bytes {
                if let Some((n, mut lps)) = self.stop_held_lps.pop_front() {
                    released_bytes = released_bytes.saturating_sub(n);
                    out.append(&mut lps);
                }
            } else {
                if let Some((n, _)) = self.stop_held_lps.front_mut() {
                    *n = n.saturating_sub(released_bytes);
                }
                released_bytes = 0;
            }
        }
        out
    }

    /// Parse `chunk` (`done` on the last) into events; whether to go on
    /// (no call made, no stop sequence met, no failure). The answer text
    /// passes the stop sequences (the thinking does not): what may begin
    /// one is held until it cannot, or until the answer ends or calls.
    fn add_with_logprobs(
        &mut self,
        chunk: &str,
        is_special: Option<bool>,
        logprobs: Vec<TokenLogprob>,
        done: bool,
        ended_eos: bool,
    ) -> bool {
        if self.stopped {
            return false;
        }
        let (content, thinking, calls) = match &mut self.parser {
            StreamParser::Inkling2(p) => {
                let res = match is_special {
                    Some(flag) => p.add_token(chunk, flag, done),
                    None => p.add(chunk, done),
                };
                match res {
                    Ok(out) => out,
                    Err((out, e)) => {
                        self.failed = Some(format!("the model's output: {}", e.0));
                        out
                    }
                }
            }
            StreamParser::Qwen35(p) => match is_special {
                Some(flag) => p.add_token(chunk, flag, done),
                None => p.add(chunk, done),
            },
            StreamParser::MistralV15(p) => {
                p.add_token(chunk, is_special.unwrap_or(false), done, ended_eos)
            }
        };
        self.rs.thinking(&thinking, self.ids, &mut self.out);
        // The text is all from before any call: the Qwen 3.5 parser stops at
        // a completed call, and an Inkling 2 call completes on its end
        // marker, a token of its own, so no later text shares its chunk. A
        // stop sequence in the text ends the answer before the call was
        // written, and the call's end, like the answer's, decides a held one.
        if !content.is_empty() && !logprobs.is_empty() {
            self.stop_held_lps.push_back((content.len(), logprobs));
        }
        let (visible, mut hit) = self.stop.push(&content);
        let vis_lps = self.drain_stop_lps(visible.len());
        self.rs
            .text_with_logprobs(&visible, &vis_lps, self.ids, &mut self.out);
        if hit {
            self.stop_held_lps.clear();
        }
        if !hit && (done || !calls.is_empty()) {
            let (held, ended) = self.stop.finish();
            let held_lps = self.drain_stop_lps(held.len());
            self.rs
                .text_with_logprobs(&held, &held_lps, self.ids, &mut self.out);
            self.stop_held_lps.clear();
            hit = ended;
        }
        if hit {
            self.stopped = true;
            if !thinking.is_empty() {
                self.usage.reasoning_tokens += 1;
            }
            return false;
        }
        if let Some(c) = calls.first() {
            let name = &c.function.name;
            if !self.turn.tool_names.iter().any(|n| n == name) {
                self.failed = Some(format!("a call of the undeclared {name:?}"));
                return false;
            }
            let args = c
                .function
                .arguments
                .marshal_json()
                .unwrap_or_else(|_| "{}".to_owned());
            if let Err(e) = self.rs.call(name, &args, self.ids, &mut self.out) {
                self.failed = Some(e);
            }
            return false;
        }
        if !thinking.is_empty() {
            self.usage.reasoning_tokens += 1;
        }
        self.failed.is_none()
    }
}

/// Generate `tokens`' answer onto `sse`: parsed into thinking, text and a
/// call as Ollama's Inkling 2 parser does (its structured frames under a
/// `guide`: the answer frame's bytes are the JSON whole, marker spellings
/// in its strings included), each token's events sent as it comes; the
/// terminal event (or an error event) last. The lease is given
/// back once the model is done, before the last bytes go out, so a client
/// that sends its next request on seeing the end never finds it held (one
/// that arrives sooner waits its turn on the model's thread).
enum PrefixHint {
    Compute,
    Inherit(Option<usize>),
}

struct StreamInput<'a> {
    turn: &'a Turn,
    wire: &'a Wire,
    tokens: &'a [u32],
    prompt: &'a str,
    guide: Option<AnswerGuide>,
    prefix_hint: PrefixHint,
    cache_policy: CachePolicy,
    session_resp_id: Option<String>,
}

#[allow(
    clippy::too_many_lines,
    reason = "one generation from first token to last event, both wires"
)]
fn stream_generation<M: Model>(
    mut sse: Out<'_>,
    StreamInput {
        turn,
        wire,
        tokens,
        prompt,
        mut guide,
        prefix_hint,
        cache_policy,
        session_resp_id,
    }: StreamInput<'_>,
    cfg: &ServeConfig,
    (model, lease): (&mut M, Lease),
    ids: &Ids,
    t0: Instant,
) -> StreamOutcome {
    let parser = match model.dialect() {
        PromptDialect::Inkling2 => {
            let mut p = Inkling2Parser::default();
            p.init(&turn.tools, turn.think().as_ref());
            if guide.is_some() {
                p.structured_output_frames(prompt);
            }
            StreamParser::Inkling2(p)
        }
        PromptDialect::Qwen35 => {
            let starts_in_think = prompt.ends_with("<think>\n") || prompt.ends_with("<think>");
            StreamParser::Qwen35(Qwen35Parser::new(starts_in_think, &turn.tools))
        }
        PromptDialect::MistralV15 => StreamParser::MistralV15(MistralV15Parser::new(&turn.tools)),
    };
    let served_alias = if turn.fast_mode {
        cfg.fast_alias.as_deref().unwrap_or(&cfg.alias)
    } else {
        &cfg.alias
    };
    let events = match wire {
        Wire::Responses => {
            let resp_id = session_resp_id.unwrap_or_else(|| ids.id("resp"));
            Events::Responses(ResponseStream::new(resp_id, served_alias, turn))
        }
        Wire::Chat(o) => Events::Chat(ChatStream::new(ids.id("chatcmpl"), served_alias, o.clone())),
    };
    let mut a = Answer {
        rs: events,
        parser,
        bytes: Vec::new(),
        pending_utf8_lps: VecDeque::new(),
        stop_held_lps: VecDeque::new(),
        out: Vec::new(),
        turn,
        ids,
        usage: Usage {
            input_tokens: tokens.len(),
            ..Usage::default()
        },
        failed: None,
        stop: StopBuffer::new(&turn.stop),
        stopped: false,
    };
    a.rs.start(&mut a.out);
    if sse.disconnected() || sse.send(&a.out).is_err() {
        model.discard_images();
        return StreamOutcome {
            alive: false,
            parser_failed: false,
            completed_session: None,
            metrics: None,
            timing_padded: false,
        };
    }
    let mut alive = true;
    a.out.clear();
    let mut emitted = 0_usize;
    let think_frame = cfg
        .think_budget
        .enabled
        .then(|| a.parser.think_budget_frame(prompt))
        .flatten();
    let think = think_frame.as_ref().map(|frame| (frame, cfg.think_budget));
    let hint = match prefix_hint {
        PrefixHint::Compute => model.system_prefix_len(turn, tokens),
        PrefixHint::Inherit(inherited) => inherited,
    };
    if sse.disconnected() {
        model.discard_images();
        return StreamOutcome {
            alive: false,
            parser_failed: false,
            completed_session: None,
            metrics: None,
            timing_padded: false,
        };
    }
    model.set_system_prefix_hint(hint);
    let mut saw_token_flags = false;
    let mut first_token_checked = false;
    let mut timing_padded = false;
    let mut timing_pad_ms = 0.0_f64;
    let result = model.generate_cancellable(
        tokens,
        turn.max_output_tokens,
        guide.as_mut(),
        think,
        &mut |event| {
            alive = alive && !sse.disconnected();
            // After a stop sequence nothing more is counted or sent (a
            // model's closing bytes included).
            if !alive || a.stopped {
                return false;
            }
            let (piece, is_special, count_token, logprob) = match event {
                StreamSinkEvent::Poll => return true,
                StreamSinkEvent::Token(piece, is_special) => (piece, is_special, true, None),
                StreamSinkEvent::TokenLogprob(piece, is_special, lp) => {
                    (piece, is_special, true, Some(lp.clone()))
                }
                StreamSinkEvent::WrapBytes(piece) => (piece, Some(false), false, None),
            };
            if !first_token_checked {
                first_token_checked = true;
                if cfg.prefix_timing_floor_ms > 0 && cache_policy != CachePolicy::Bypass {
                    let floor = Duration::from_millis(cfg.prefix_timing_floor_ms);
                    if t0.elapsed() < floor {
                        let pad_start = Instant::now();
                        while let Some(rem) = floor.checked_sub(t0.elapsed()) {
                            if rem.is_zero() {
                                break;
                            }
                            if sse.disconnected() {
                                alive = false;
                                return false;
                            }
                            thread::sleep(rem.min(Duration::from_millis(5)));
                        }
                        timing_pad_ms = pad_start.elapsed().as_secs_f64() * 1000.0;
                        timing_padded = true;
                    }
                }
            }
            if is_special.is_some() {
                saw_token_flags = true;
            }
            if count_token {
                emitted += 1;
            }
            let go = if is_special == Some(true) {
                let mut cont = true;
                if !a.bytes.is_empty() {
                    let dangling = String::from_utf8_lossy(&a.bytes).into_owned();
                    a.bytes.clear();
                    let dangling_lps: Vec<TokenLogprob> =
                        a.pending_utf8_lps.drain(..).map(|(_, lp)| lp).collect();
                    cont = a.add_with_logprobs(&dangling, Some(false), dangling_lps, false, false);
                    if !a.out.is_empty() {
                        alive = alive && sse.send(&a.out).is_ok();
                        a.out.clear();
                    }
                }
                if cont && alive && !a.stopped {
                    let special = String::from_utf8_lossy(piece);
                    let sp_lps = logprob.into_iter().collect();
                    cont = a.add_with_logprobs(&special, Some(true), sp_lps, false, false);
                }
                cont
            } else {
                a.bytes.extend_from_slice(piece);
                if let Some(lp) = logprob {
                    a.pending_utf8_lps.push_back((piece.len(), lp));
                }
                let before_len = a.bytes.len();
                let chunk = slipstone_text::tokenizer::flush_valid_utf8_prefix(&mut a.bytes);
                let consumed_raw = before_len.saturating_sub(a.bytes.len());
                if chunk.is_empty() {
                    true
                } else {
                    let mut ready_lps = Vec::new();
                    if a.bytes.is_empty() {
                        ready_lps.extend(a.pending_utf8_lps.drain(..).map(|(_, lp)| lp));
                    } else {
                        let mut rem = consumed_raw;
                        while rem > 0 {
                            let Some(&(n, _)) = a.pending_utf8_lps.front() else {
                                break;
                            };
                            if n <= rem {
                                rem = rem.saturating_sub(n);
                                if let Some((_, lp)) = a.pending_utf8_lps.pop_front() {
                                    ready_lps.push(lp);
                                }
                            } else {
                                if let Some((front_n, _)) = a.pending_utf8_lps.front_mut() {
                                    *front_n = front_n.saturating_sub(rem);
                                }
                                rem = 0;
                            }
                        }
                    }
                    a.add_with_logprobs(&chunk, is_special, ready_lps, false, false)
                }
            };
            if !a.out.is_empty() {
                alive = alive && sse.send(&a.out).is_ok();
                a.out.clear();
            }
            go && alive
        },
    );
    alive = alive && !sse.disconnected();
    // Immediate-EOS replies never triggered the first-token callback; still pad
    // them to the timing floor before releasing the generation lease or returning
    // so `/health` / queue admission stays consistent while the worker sleeps.
    if alive
        && !first_token_checked
        && result.is_ok()
        && cfg.prefix_timing_floor_ms > 0
        && cache_policy != CachePolicy::Bypass
    {
        let floor = Duration::from_millis(cfg.prefix_timing_floor_ms);
        if t0.elapsed() < floor {
            while let Some(rem) = floor.checked_sub(t0.elapsed()) {
                if rem.is_zero() {
                    break;
                }
                if sse.disconnected() {
                    alive = false;
                    break;
                }
                thread::sleep(rem.min(Duration::from_millis(5)));
            }
            if alive {
                timing_padded = true;
            }
        }
    }
    drop(lease);
    let mut completed_session: Option<CompletedSession> = None;
    if alive {
        let ended_eos = result.as_ref().is_ok_and(|g| g.ended);
        let called_in_stream = a.rs.called();
        if !a.rs.called() && a.failed.is_none() && !a.stopped {
            let mut tail = slipstone_text::tokenizer::flush_valid_utf8_prefix(&mut a.bytes);
            if !a.bytes.is_empty() {
                tail.push_str(&String::from_utf8_lossy(&a.bytes));
                a.bytes.clear();
            }
            let tail_lps: Vec<TokenLogprob> =
                a.pending_utf8_lps.drain(..).map(|(_, lp)| lp).collect();
            a.add_with_logprobs(
                &tail,
                saw_token_flags.then_some(false),
                tail_lps,
                true,
                ended_eos,
            );
        }
        a.usage.output_tokens = emitted;
        match (&result, &a.failed) {
            (Err(e), _) | (Ok(_), Some(e)) => a.rs.error(e, &mut a.out),
            (Ok(g), None) => {
                // Redact client-visible `cached_tokens` while the TTFT timing floor
                // is enabled so response bodies and `X-Slipstone-Usage` cannot act
                // as a direct cache-hit oracle (`PromptPeek` / `SafeKV`).
                a.usage.cached_tokens = if cfg.prefix_timing_floor_ms > 0 {
                    0
                } else {
                    g.cached_tokens
                };
                // An end token as the ceiling's last token is a finished answer,
                // and so is one a stop sequence ended (on the ceiling's last
                // token too).
                let how = if !a.stopped
                    && !a.rs.called()
                    && !g.ended
                    && emitted >= turn.max_output_tokens
                {
                    Finish::Incomplete
                } else {
                    Finish::Completed
                };
                a.rs.finish(how, a.usage, &mut a.out);
                // Store only turns that ended at a clean dialect frame boundary:
                // - Mistral v15 tool calls close on `</s>` (flushed at `done` when
                //   `g.ended`), so both plain and single-call turns are clean iff
                //   `g.ended && !had_dropped_tool_frame()` (rejecting truncated
                //   calls and mid-second-call early stops).
                // - Inkling 2 / Qwen 3.5 tool calls close on their own end marker
                //   during the stream (`called_in_stream`), or non-call turns end
                //   on EOS (`g.ended && !a.rs.called()`).
                let clean_boundary = if matches!(a.parser, StreamParser::MistralV15(_)) {
                    !a.parser.had_dropped_tool_frame() && g.ended
                } else {
                    !a.parser.had_dropped_tool_frame()
                        && (called_in_stream || (g.ended && !a.rs.called()))
                };
                if turn.store
                    && cfg.max_sessions > 0
                    && matches!(how, Finish::Completed)
                    && !a.stopped
                    && clean_boundary
                    && let Some(resp_id) = a.rs.response_id()
                    && let Some(gen_tokens) = model.last_generated_tokens()
                    && gen_tokens.len() == emitted
                {
                    completed_session = Some(CompletedSession {
                        id: resp_id.to_owned(),
                        gen_tokens: gen_tokens.to_vec(),
                        ended_eos: g.ended,
                        system_prefix_len: hint,
                        last_call: a.rs.last_call(),
                    });
                }
            }
        }
        match sse {
            Out::Sse(mut s) => {
                alive = s.chunk(&a.out).and_then(|()| s.finish()).is_ok();
            }
            Out::Whole(mut w, extra) => {
                if sys::peer_disconnected(w) {
                    alive = false;
                } else {
                    let whole = match &a.rs {
                        Events::Chat(c) => c.whole(),
                        Events::Responses(_) => None,
                    };
                    let written = match (whole, &result, &a.failed) {
                        (Some(body), Ok(_), None) => {
                            let mut full_extra = extra;
                            full_extra.push_str(&crate::x402::format_usage_header_whole(
                                a.usage.input_tokens,
                                a.usage.output_tokens,
                                a.usage.cached_tokens,
                            ));
                            write_json_with(&mut w, 200, &body, &full_extra)
                        }
                        (_, Err(e), _) | (_, Ok(_), Some(e)) => write_json_with(
                            &mut w,
                            500,
                            &error_json(&http_err(500, "server_error", e.clone())),
                            &extra,
                        ),
                        (None, Ok(_), None) => write_json_with(
                            &mut w,
                            500,
                            &error_json(&http_err(500, "server_error", "no answer")),
                            &extra,
                        ),
                    };
                    alive = written.is_ok();
                }
            }
        }
    }
    let metrics = match result {
        Ok(g) => {
            let pure_decode_ms = (g.decode_ms - timing_pad_ms).max(0.0);
            eprintln!(
                "served {} prompt tokens ({} cached): first token {:.1} ms, {} tokens, {:.1} ms decoding, {:.1} ms in all{}",
                tokens.len(),
                g.cached_tokens,
                g.first_token_ms,
                emitted,
                pure_decode_ms,
                t0.elapsed().as_secs_f64() * 1000.0,
                if alive { "" } else { " (client gone)" }
            );
            // Cancelled before producing a first token: count as cancellation only
            // rather than polluting TTFT and generation totals.
            if !alive && emitted == 0 {
                None
            } else {
                Some(GenMetrics {
                    cached_tokens: g.cached_tokens,
                    emitted,
                    first_token_ms: g.first_token_ms,
                    decode_ms: pure_decode_ms,
                })
            }
        }
        Err(e) => {
            eprintln!(
                "generation failed{}: {e}",
                if alive { "" } else { " (client gone)" }
            );
            None
        }
    };
    StreamOutcome {
        alive,
        parser_failed: a.failed.is_some(),
        completed_session,
        metrics,
        timing_padded,
    }
}

// ---- a client (the tests' and the live check's) ----

/// One answer as [`fetch`] read it.
#[derive(Clone, Debug, Default)]
pub struct Fetched {
    /// The status.
    pub status: u16,
    /// The head, as sent.
    pub head: String,
    /// The body, de-chunked when chunked (raw when the framing is bad).
    pub body: Vec<u8>,
    /// Whether the body was chunked and de-framed cleanly.
    pub chunked: bool,
    /// Milliseconds from the request's last byte to the first text or
    /// reasoning delta (none: no delta came).
    pub first_delta_ms: Option<f64>,
    /// Milliseconds to the answer's end.
    pub total_ms: f64,
}

/// Send one request to `addr` (`body` as JSON when given) and read the
/// whole answer, timing the first delta event.
///
/// # Errors
///
/// As the connection, writes and reads.
pub fn fetch(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> io::Result<Fetched> {
    fetch_with(addr, method, path, body, None)
}

/// [`fetch`] with an optional bearer token sent as `Authorization`.
///
/// # Errors
///
/// As the connection, writes and reads.
pub fn fetch_with(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
    bearer: Option<&str>,
) -> io::Result<Fetched> {
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(5))?;
    s.set_read_timeout(Some(Duration::from_secs(600)))?;
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    if let Some(t) = bearer {
        let _ = write!(req, "Authorization: Bearer {t}\r\n");
    }
    if let Some(b) = body {
        let _ = write!(
            req,
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            b.len()
        );
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes())?;
    if let Some(b) = body {
        s.write_all(b.as_bytes())?;
    }
    let t0 = Instant::now();
    let mut raw = Vec::new();
    let mut buf = [0_u8; 8192];
    let mut first = None;
    loop {
        let n = s.read(&mut buf)?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(buf.get(..n).unwrap_or_default());
        if first.is_none() {
            let seen = |needle: &[u8]| raw.windows(needle.len()).any(|w| w == needle);
            if seen(b"event: response.output_text.delta")
                || seen(b"event: response.reasoning_summary_text.delta")
                || seen(b"event: response.function_call_arguments.delta")
                || seen(b"\"delta\":{\"content\":")
                || seen(b"\"delta\":{\"reasoning_content\":")
            {
                first = Some(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "no head"))?;
    let head = String::from_utf8_lossy(raw.get(..end).unwrap_or_default()).into_owned();
    let status = head.get(9..12).and_then(|c| c.parse().ok()).unwrap_or(0);
    let rest = raw.get(end + 4..).unwrap_or_default();
    let is_chunked = head
        .lines()
        .any(|l| l.eq_ignore_ascii_case("transfer-encoding: chunked"));
    let (body, chunked) = if is_chunked {
        match dechunk(rest) {
            Ok(b) => (b, true),
            Err(_) => (rest.to_vec(), false),
        }
    } else {
        (rest.to_vec(), false)
    };
    Ok(Fetched {
        status,
        head,
        body,
        chunked,
        first_delta_ms: first,
        total_ms,
    })
}

#[cfg(test)]
#[path = "tests_serve.rs"]
mod tests;
