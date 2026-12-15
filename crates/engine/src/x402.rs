//! Optional, off-by-default `x402` v2 HTTP payment seller middleware and
//! `X-Slipstone-Usage` metering headers for [`crate::inkling2::serve`].
//!
//! - Zero third-party dependencies, `#![forbid(unsafe_code)]`.
//! - Strictly off by default (`ServeConfig::x402 == None`).
//! - Implements the `x402` v2 ERC-3009 (`exact`) wire contract on paid
//!   generation routes (`POST /v1/responses` and `POST /v1/chat/completions`),
//!   leaving operational routes (`GET /health`, `GET /v1/models`,
//!   `GET /v1/stats`) free:
//!   - `402 Payment Required` with canonical RFC 4648 base64 `PAYMENT-REQUIRED`
//!     JSON (`x402Version: 2`, `<= 8,192 B` encoded / `<= 6,144 B` decoded,
//!     JSON depth `<= 8`, `eip155:<positive-chain-id>`, `0x<40-hex>` `asset` and
//!     `payTo`, ERC-3009 EIP-712 `extra: { name, version }`).
//!   - Strict base64 + duplicate-key-rejecting + depth-bounded (`<= 8`) JSON
//!     validation of incoming `PAYMENT-SIGNATURE` headers, refusing Permit2,
//!     approvals, and prepaid extensions, and never logging or echoing the raw
//!     payment authority.
//!   - Bounded in-process [`PaymentLedger`] atomically claiming both the
//!     canonical payload digest and `(network, asset, payer, nonce)` before
//!     verification/settlement to prevent concurrent TOCTOU races and nonce
//!     reuse across changed requests or customers, with separate caps for
//!     in-flight reservations and terminal (`Settled` / `Ambiguous`) records so
//!     rejected `/verify` probes can never evict settled or ambiguous entries.
//!   - Loopback-only (`127.0.0.1` or `[::1]`, port `1..=65535`) HTTP/1.1 client
//!     for external local facilitator / Portage adapters (`POST /verify` and
//!     `POST /settle`, with independent wall-clock timeouts) with shutdown and
//!     client-disconnect polling, bounded response reads, and HTTP
//!     response-smuggling refusal (no redirects, no DNS, no remote plaintext
//!     hops).
//!   - `200 OK` with canonical base64 `PAYMENT-RESPONSE` (`success`,
//!     `transaction: 0x<64-hex>`, `network`, optional `payer: 0x<40-hex>`) and
//!     `X-Slipstone-Usage` integer metering header.
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::{self, Write as _};
use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use slipstone_text::go_json::{self, Json};

use crate::sha256::Sha256;

/// Supported `x402` protocol major version.
pub const X402_VERSION: u64 = 2;

/// HTTP header emitted on `402 Payment Required` responses (base64 JSON `PaymentRequired`).
pub const HEADER_PAYMENT_REQUIRED: &str = "PAYMENT-REQUIRED";

/// HTTP header supplied by clients on paid retries (base64 JSON `PaymentPayload`).
pub const HEADER_PAYMENT_SIGNATURE: &str = "PAYMENT-SIGNATURE";

/// HTTP header emitted on settled `200 OK` responses (base64 JSON `SettleResponse`).
pub const HEADER_PAYMENT_RESPONSE: &str = "PAYMENT-RESPONSE";

/// Token metering HTTP response header emitted on `200 OK` generation responses.
pub const HEADER_SLIPSTONE_USAGE: &str = "X-Slipstone-Usage";

/// Optional environment variable holding a bearer token sent to the local facilitator.
pub const FACILITATOR_TOKEN_ENV: &str = "SLIPSTONE_X402_FACILITATOR_TOKEN";

/// Longest `PAYMENT-SIGNATURE` / `PAYMENT-REQUIRED` base64 header value (8,192 B encoded / 6,144 B decoded).
pub const MAX_PAYMENT_HEADER_BYTES: usize = 8 << 10;

/// Maximum decoded JSON bytes for `PAYMENT-REQUIRED` / `PAYMENT-SIGNATURE` (6,144 B).
pub const MAX_PAYMENT_DECODED_BYTES: usize = 6 << 10;

/// Maximum JSON AST nodes accepted in `PAYMENT-SIGNATURE` or facilitator responses.
pub const MAX_PAYMENT_JSON_NODES: usize = 512;

/// Maximum JSON nesting depth accepted in `PAYMENT-SIGNATURE` or facilitator responses.
pub const MAX_PAYMENT_JSON_DEPTH: usize = 8;

/// Longest HTTP response head read from the local facilitator (16 KiB).
pub const MAX_FACILITATOR_HEAD_BYTES: usize = 16 << 10;

/// Longest HTTP response body read from the local facilitator (64 KiB).
pub const MAX_FACILITATOR_BODY_BYTES: usize = 64 << 10;

/// Minimum loopback facilitator port (port `0` is refused; privileged ports
/// `< 1024` are allowed so multi-user hosts can bind a root-owned facilitator).
pub const MIN_FACILITATOR_PORT: u16 = 1;

/// Default wall-clock timeout for facilitator `/verify` HTTP calls (seconds).
pub const DEFAULT_FACILITATOR_TIMEOUT_S: u64 = 5;

/// Maximum allowed wall-clock timeout for facilitator `/verify` HTTP calls (seconds).
pub const MAX_FACILITATOR_TIMEOUT_S: u64 = 60;

/// Default wall-clock timeout for facilitator `/settle` HTTP calls (seconds).
/// Sized for on-chain transaction confirmation on slower L1/L2 RPCs.
pub const DEFAULT_SETTLE_TIMEOUT_S: u64 = 30;

/// Maximum allowed wall-clock timeout for facilitator `/settle` HTTP calls (seconds).
pub const MAX_SETTLE_TIMEOUT_S: u64 = 120;

/// Default advertised `maxTimeoutSeconds` in `PAYMENT-REQUIRED` requirements.
/// Sized to cover default `queue_timeout` (60s) + verify (5s) + settle (30s) + margin (10s).
pub const DEFAULT_MAX_TIMEOUT_S: u32 = 120;

/// Minimum advertised `maxTimeoutSeconds`.
pub const MIN_MAX_TIMEOUT_S: u32 = 5;

/// Maximum advertised `maxTimeoutSeconds`.
pub const MAX_MAX_TIMEOUT_S: u32 = 3600;

/// Safety margin (seconds) added to authorization `validBefore` window checks.
pub const EXPIRY_MARGIN_S: u64 = 10;

/// Default EIP-712 token domain name for ERC-3009 USDC (`extra.name`).
pub const DEFAULT_ASSET_NAME: &str = "USD Coin";

/// Default EIP-712 token domain version for ERC-3009 USDC (`extra.version`).
pub const DEFAULT_ASSET_VERSION: &str = "2";

/// Maximum terminal (`Settled` / `Ambiguous`) reservations retained in [`PaymentLedger`].
pub const LEDGER_MAX_ENTRIES: usize = 4096;

/// Maximum concurrent `InFlight` reservations tracked in [`PaymentLedger`].
/// Kept separate from terminal records so rejected `/verify` probes never evict
/// `Settled` or `Ambiguous` entries.
pub const LEDGER_MAX_INFLIGHT: usize = 128;

/// Maximum hex characters accepted in `payload.signature` (2,048 raw bytes,
/// covering EOA ECDSA as well as ERC-6492 / EIP-1271 / `WebAuthn` smart wallets).
const MAX_SIGNATURE_HEX_LEN: usize = 4096;

/// Shortest accepted facilitator bearer token (bytes).
const TOKEN_MIN_BYTES: usize = 16;

/// Longest accepted facilitator bearer token (bytes).
const TOKEN_MAX_BYTES: usize = 512;

/// Per-poll socket I/O slice so shutdown and client disconnects are noticed promptly.
const IO_POLL_SLICE: Duration = Duration::from_millis(250);

/// Maximum sanitized diagnostic string length for locally formatted labels.
const MAX_REASON_BYTES: usize = 256;

/// Forbidden transfer-method or extension substrings (Permit2 / approvals / prepaid).
const FORBIDDEN_EXTENSIONS: [&str; 4] = ["permit2", "approval", "approvals", "prepaid"];

/// Configuration for the optional `x402` v2 payment seller middleware.
#[derive(Clone, PartialEq, Eq)]
pub struct X402Config {
    /// Loopback facilitator address (`127.0.0.1:<port>` or `[::1]:<port>`, port `1..=65535`).
    pub facilitator: SocketAddr,
    /// Optional base path prefix (empty or `/segment...`, no trailing `/`).
    pub facilitator_base_path: String,
    /// Payment scheme (`"exact"`).
    pub scheme: String,
    /// CAIP-2 EVM network identifier (`"eip155:<canonical-positive-chain-id>"`).
    pub network: String,
    /// ERC-3009 asset contract address (`"0x<40-hex>"`).
    pub asset: String,
    /// EIP-712 domain `name` advertised in `accepts[0].extra.name` (default `"USD Coin"`).
    pub asset_name: String,
    /// EIP-712 domain `version` advertised in `accepts[0].extra.version` (default `"2"`).
    pub asset_version: String,
    /// Seller recipient EVM address (`"0x<40-hex>"`).
    pub pay_to: String,
    /// Flat base price per request in smallest atomic asset units.
    pub amount: u64,
    /// Optional surcharge per 1,000 `max_output_tokens` (rounded up) in atomic units.
    pub amount_per_1k_tokens: u64,
    /// Advertised `maxTimeoutSeconds` in `PAYMENT-REQUIRED`.
    pub max_timeout_seconds: u32,
    /// Hard wall-clock deadline for local facilitator `/verify` HTTP calls.
    pub facilitator_timeout: Duration,
    /// Hard wall-clock deadline for local facilitator `/settle` HTTP calls.
    pub settle_timeout: Duration,
    /// Optional bearer token sent to the local facilitator (redacted in `Debug`).
    facilitator_token: Option<String>,
}

impl fmt::Debug for X402Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("X402Config")
            .field("facilitator", &self.facilitator)
            .field("facilitator_base_path", &self.facilitator_base_path)
            .field("scheme", &self.scheme)
            .field("network", &self.network)
            .field("asset", &self.asset)
            .field("asset_name", &self.asset_name)
            .field("asset_version", &self.asset_version)
            .field("pay_to", &self.pay_to)
            .field("amount", &self.amount)
            .field("amount_per_1k_tokens", &self.amount_per_1k_tokens)
            .field("max_timeout_seconds", &self.max_timeout_seconds)
            .field("facilitator_timeout", &self.facilitator_timeout)
            .field("settle_timeout", &self.settle_timeout)
            .field(
                "facilitator_token",
                &self.facilitator_token.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

impl X402Config {
    /// Construct an unvalidated `X402Config` with default ERC-3009 EIP-712
    /// `extra` metadata (`USD Coin` / `2`) and default settlement timeout
    /// ([`DEFAULT_SETTLE_TIMEOUT_S`]). Call [`Self::validate`] or pass to
    /// `serve`, which validates fail-closed at startup.
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        reason = "explicit x402 configuration fields"
    )]
    pub fn new(
        facilitator: SocketAddr,
        facilitator_base_path: String,
        scheme: String,
        network: String,
        asset: String,
        pay_to: String,
        amount: u64,
        amount_per_1k_tokens: u64,
        max_timeout_seconds: u32,
        facilitator_timeout: Duration,
    ) -> Self {
        Self {
            facilitator,
            facilitator_base_path,
            scheme,
            network,
            asset,
            asset_name: DEFAULT_ASSET_NAME.to_owned(),
            asset_version: DEFAULT_ASSET_VERSION.to_owned(),
            pay_to,
            amount,
            amount_per_1k_tokens,
            max_timeout_seconds,
            facilitator_timeout,
            settle_timeout: Duration::from_secs(DEFAULT_SETTLE_TIMEOUT_S),
            facilitator_token: None,
        }
    }

    /// Override the wall-clock timeout for facilitator `/settle` HTTP calls.
    #[must_use]
    pub const fn with_settle_timeout(mut self, timeout: Duration) -> Self {
        self.settle_timeout = timeout;
        self
    }

    /// Override the EIP-712 domain `extra` tuple (`name`, `version`).
    #[must_use]
    pub fn with_asset_domain(mut self, name: String, version: String) -> Self {
        self.asset_name = name;
        self.asset_version = version;
        self
    }

    /// Attach an optional bearer token for the local facilitator after validation.
    ///
    /// # Errors
    ///
    /// Returns a reason string if the token is outside 16..=512 printable ASCII
    /// bytes without spaces.
    pub fn with_facilitator_token(mut self, token: Option<String>) -> Result<Self, String> {
        if let Some(ref t) = token {
            validate_bearer_token(t, FACILITATOR_TOKEN_ENV)?;
        }
        self.facilitator_token = token;
        Ok(self)
    }

    /// Borrow the optional facilitator bearer token.
    #[must_use]
    pub fn facilitator_token(&self) -> Option<&str> {
        self.facilitator_token.as_deref()
    }

    /// Minimum remaining authorization validity (seconds) required at request
    /// admission so a request can survive `/verify`, up to `queue_timeout`, and
    /// `/settle` (matching [`Self::validate_with_queue_timeout`]).
    #[must_use]
    pub const fn admission_expiry_budget_s(&self, queue_timeout: Duration) -> u64 {
        ceil_secs(queue_timeout)
            .saturating_add(ceil_secs(self.facilitator_timeout))
            .saturating_add(ceil_secs(self.settle_timeout))
            .saturating_add(EXPIRY_MARGIN_S)
    }

    /// Minimum remaining authorization validity (seconds) required immediately
    /// before transmitting `/settle`.
    #[must_use]
    pub const fn settle_expiry_budget_s(&self) -> u64 {
        ceil_secs(self.settle_timeout).saturating_add(EXPIRY_MARGIN_S)
    }

    /// Validate every field of this configuration (fail-closed before serving).
    ///
    /// # Errors
    ///
    /// Returns a descriptive refusal string when any field is invalid or unsafe.
    pub fn validate(&self) -> Result<(), String> {
        if !is_loopback(self.facilitator.ip()) {
            return Err(format!(
                "--x402-facilitator {}: only loopback 127.0.0.1 or [::1] is allowed (use a local TLS/Portage sidecar proxy for remote facilitators)",
                self.facilitator
            ));
        }
        if self.facilitator.port() < MIN_FACILITATOR_PORT {
            return Err(format!(
                "--x402-facilitator {}: port must be >= {MIN_FACILITATOR_PORT}",
                self.facilitator
            ));
        }
        validate_base_path(&self.facilitator_base_path)?;
        if self.scheme != "exact" {
            return Err(format!(
                "--x402-scheme {:?}: only \"exact\" is supported",
                self.scheme
            ));
        }
        validate_eip155_network(&self.network)?;
        if !is_evm_address(&self.asset) {
            return Err("--x402-asset: must be a 42-byte EVM address 0x<40-hex>".to_owned());
        }
        if !is_evm_address(&self.pay_to) {
            return Err("--x402-pay-to: must be a 42-byte EVM address 0x<40-hex>".to_owned());
        }
        validate_printable_label("--x402-asset-name", &self.asset_name, 64)?;
        validate_printable_label("--x402-asset-version", &self.asset_version, 32)?;
        if self.amount == 0 && self.amount_per_1k_tokens == 0 {
            return Err(
                "x402 requires a positive price: set --x402-amount and/or --x402-amount-per-1k-tokens"
                    .to_owned(),
            );
        }
        if !(MIN_MAX_TIMEOUT_S..=MAX_MAX_TIMEOUT_S).contains(&self.max_timeout_seconds) {
            return Err(format!(
                "--x402-max-timeout-s {}: must be {MIN_MAX_TIMEOUT_S}..={MAX_MAX_TIMEOUT_S}",
                self.max_timeout_seconds
            ));
        }
        if self.facilitator_timeout < Duration::from_secs(1)
            || self.facilitator_timeout > Duration::from_secs(MAX_FACILITATOR_TIMEOUT_S)
        {
            return Err(format!(
                "--x402-timeout-s: must be 1..={MAX_FACILITATOR_TIMEOUT_S} seconds"
            ));
        }
        if self.settle_timeout < Duration::from_secs(1)
            || self.settle_timeout > Duration::from_secs(MAX_SETTLE_TIMEOUT_S)
        {
            return Err(format!(
                "--x402-settle-timeout-s: must be 1..={MAX_SETTLE_TIMEOUT_S} seconds"
            ));
        }
        if let Some(ref tok) = self.facilitator_token {
            validate_bearer_token(tok, FACILITATOR_TOKEN_ENV)?;
        }
        Ok(())
    }

    /// Validate [`Self::validate`] and ensure advertised `max_timeout_seconds`
    /// is large enough to cover `queue_timeout + facilitator_timeout +
    /// settle_timeout + EXPIRY_MARGIN_S` so queued paid authorizations do not
    /// expire before settlement.
    ///
    /// # Errors
    ///
    /// Returns a descriptive refusal string when any field is invalid or
    /// `max_timeout_seconds` is shorter than the queue + facilitator budget.
    pub fn validate_with_queue_timeout(&self, queue_timeout: Duration) -> Result<(), String> {
        self.validate()?;
        let min_window = ceil_secs(queue_timeout)
            .saturating_add(ceil_secs(self.facilitator_timeout))
            .saturating_add(ceil_secs(self.settle_timeout))
            .saturating_add(EXPIRY_MARGIN_S);
        if u64::from(self.max_timeout_seconds) < min_window {
            return Err(format!(
                "--x402-max-timeout-s {} is shorter than --queue-timeout-s + --x402-timeout-s + --x402-settle-timeout-s + {EXPIRY_MARGIN_S}s margin (need >= {min_window})",
                self.max_timeout_seconds
            ));
        }
        Ok(())
    }

    /// Compute the exact required integer atomic amount for a parsed request's
    /// `max_output_tokens` ceiling (overflow-safe `u128`, exact ceiling division).
    ///
    /// # Errors
    ///
    /// Returns an error if the calculation overflows `u128` or evaluates to `0`.
    pub fn required_amount(&self, max_output_tokens: usize) -> Result<u128, String> {
        let base = u128::from(self.amount);
        let rate = u128::from(self.amount_per_1k_tokens);
        let tokens = u128::try_from(max_output_tokens).unwrap_or(u128::MAX);
        let scaled = if rate == 0 || tokens == 0 {
            0_u128
        } else {
            tokens
                .checked_mul(rate)
                .and_then(|p| p.checked_add(999))
                .and_then(|p| p.checked_div(1000))
                .ok_or_else(|| "x402 price overflow".to_owned())?
        };
        let total = base
            .checked_add(scaled)
            .ok_or_else(|| "x402 price overflow".to_owned())?;
        if total == 0 {
            return Err("x402 required amount must be > 0".to_owned());
        }
        Ok(total)
    }
}

/// Shared CLI flag accumulator for all `slipstone serve` frontends.
#[derive(Clone, Debug, Default)]
pub struct X402CliBuilder {
    facilitator: Option<String>,
    network: Option<String>,
    asset: Option<String>,
    asset_name: Option<String>,
    asset_version: Option<String>,
    pay_to: Option<String>,
    amount: Option<u64>,
    amount_per_1k_tokens: Option<u64>,
    scheme: Option<String>,
    timeout_s: Option<u64>,
    settle_timeout_s: Option<u64>,
    max_timeout_s: Option<u32>,
}

impl X402CliBuilder {
    /// Consume one `--x402-*` CLI flag if recognized; returns `Ok(false)` for
    /// any unrelated flag so callers can fall through cleanly.
    ///
    /// # Errors
    ///
    /// Missing flag value or malformed numeric/string value.
    pub fn take_flag(
        &mut self,
        flag: &str,
        next: &mut dyn FnMut() -> Result<String, String>,
    ) -> Result<bool, String> {
        match flag {
            "--x402-facilitator" => self.facilitator = Some(next()?),
            "--x402-network" => self.network = Some(next()?),
            "--x402-asset" => self.asset = Some(next()?),
            "--x402-asset-name" => self.asset_name = Some(next()?),
            "--x402-asset-version" => self.asset_version = Some(next()?),
            "--x402-pay-to" => self.pay_to = Some(next()?),
            "--x402-amount" => {
                let raw = next()?;
                let v = raw
                    .parse::<u64>()
                    .map_err(|_| format!("--x402-amount {raw:?}: expected an unsigned integer"))?;
                self.amount = Some(v);
            }
            "--x402-amount-per-1k-tokens" => {
                let raw = next()?;
                let v = raw.parse::<u64>().map_err(|_| {
                    format!("--x402-amount-per-1k-tokens {raw:?}: expected an unsigned integer")
                })?;
                self.amount_per_1k_tokens = Some(v);
            }
            "--x402-scheme" => self.scheme = Some(next()?),
            "--x402-timeout-s" => {
                let raw = next()?;
                let v = raw.parse::<u64>().map_err(|_| {
                    format!("--x402-timeout-s {raw:?}: expected 1..={MAX_FACILITATOR_TIMEOUT_S}")
                })?;
                self.timeout_s = Some(v);
            }
            "--x402-settle-timeout-s" => {
                let raw = next()?;
                let v = raw.parse::<u64>().map_err(|_| {
                    format!("--x402-settle-timeout-s {raw:?}: expected 1..={MAX_SETTLE_TIMEOUT_S}")
                })?;
                self.settle_timeout_s = Some(v);
            }
            "--x402-max-timeout-s" => {
                let raw = next()?;
                let v = raw.parse::<u32>().map_err(|_| {
                    format!(
                        "--x402-max-timeout-s {raw:?}: expected {MIN_MAX_TIMEOUT_S}..={MAX_MAX_TIMEOUT_S}"
                    )
                })?;
                self.max_timeout_s = Some(v);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Whether any `--x402-*` flag was supplied.
    #[must_use]
    pub const fn any_set(&self) -> bool {
        self.facilitator.is_some()
            || self.network.is_some()
            || self.asset.is_some()
            || self.asset_name.is_some()
            || self.asset_version.is_some()
            || self.pay_to.is_some()
            || self.amount.is_some()
            || self.amount_per_1k_tokens.is_some()
            || self.scheme.is_some()
            || self.timeout_s.is_some()
            || self.settle_timeout_s.is_some()
            || self.max_timeout_s.is_some()
    }

    /// Build and validate [`X402Config`] if any `--x402-*` flag was set, or
    /// return `Ok(None)` when x402 is disabled.
    ///
    /// # Errors
    ///
    /// Refuses partial configurations or invalid URLs/fields/tokens.
    pub fn build(self, env_token: Option<&str>) -> Result<Option<X402Config>, String> {
        if !self.any_set() {
            return Ok(None);
        }
        let raw_fac = self.facilitator.ok_or_else(|| {
            "x402 enabled: --x402-facilitator <http://127.0.0.1:port> is required".to_owned()
        })?;
        let (facilitator, facilitator_base_path) = parse_facilitator_url(&raw_fac)?;
        let network = self.network.ok_or_else(|| {
            "x402 enabled: --x402-network <eip155:chain-id> is required".to_owned()
        })?;
        let asset = self
            .asset
            .ok_or_else(|| "x402 enabled: --x402-asset <0x40hex> is required".to_owned())?;
        let pay_to = self
            .pay_to
            .ok_or_else(|| "x402 enabled: --x402-pay-to <0x40hex> is required".to_owned())?;
        let timeout_s = self.timeout_s.unwrap_or(DEFAULT_FACILITATOR_TIMEOUT_S);
        if !(1..=MAX_FACILITATOR_TIMEOUT_S).contains(&timeout_s) {
            return Err(format!(
                "--x402-timeout-s {timeout_s}: must be 1..={MAX_FACILITATOR_TIMEOUT_S}"
            ));
        }
        let settle_timeout_s = self.settle_timeout_s.unwrap_or(DEFAULT_SETTLE_TIMEOUT_S);
        if !(1..=MAX_SETTLE_TIMEOUT_S).contains(&settle_timeout_s) {
            return Err(format!(
                "--x402-settle-timeout-s {settle_timeout_s}: must be 1..={MAX_SETTLE_TIMEOUT_S}"
            ));
        }
        let token = env_token.filter(|s| !s.is_empty()).map(str::to_owned);
        let cfg = X402Config::new(
            facilitator,
            facilitator_base_path,
            self.scheme.unwrap_or_else(|| "exact".to_owned()),
            network,
            asset,
            pay_to,
            self.amount.unwrap_or(0),
            self.amount_per_1k_tokens.unwrap_or(0),
            self.max_timeout_s.unwrap_or(DEFAULT_MAX_TIMEOUT_S),
            Duration::from_secs(timeout_s),
        )
        .with_settle_timeout(Duration::from_secs(settle_timeout_s))
        .with_asset_domain(
            self.asset_name
                .unwrap_or_else(|| DEFAULT_ASSET_NAME.to_owned()),
            self.asset_version
                .unwrap_or_else(|| DEFAULT_ASSET_VERSION.to_owned()),
        )
        .with_facilitator_token(token)?;
        cfg.validate()?;
        Ok(Some(cfg))
    }

    /// Convenience wrapper reading [`FACILITATOR_TOKEN_ENV`] from the process environment.
    ///
    /// # Errors
    ///
    /// As [`Self::build`].
    pub fn build_from_env(self) -> Result<Option<X402Config>, String> {
        let env_tok = std::env::var(FACILITATOR_TOKEN_ENV).ok();
        self.build(env_tok.as_deref())
    }
}

/// Parse a strict loopback facilitator HTTP URL:
/// `http://127.0.0.1:<port>[/base]` or `http://[::1]:<port>[/base]`.
///
/// Refuses hostnames, remote IPs, `https://` (no TLS stack; use a local loopback
/// proxy), port `0`, userinfo, queries, fragments, `..` traversal, and
/// non-ASCII/control characters. Privileged ports (`< 1024`) are permitted so
/// multi-user hosts can run a root-owned facilitator that unprivileged users
/// cannot squat.
///
/// # Errors
///
/// Returns a descriptive reason string on any invalid URL.
pub fn parse_facilitator_url(raw: &str) -> Result<(SocketAddr, String), String> {
    let rest = raw.strip_prefix("http://").ok_or_else(|| {
        format!(
            "--x402-facilitator {raw:?}: must start with http://127.0.0.1:<port> or http://[::1]:<port> (for remote HTTPS facilitators, run a local loopback Portage/TLS sidecar proxy)"
        )
    })?;
    if rest.is_empty() || rest.contains('@') || rest.contains('?') || rest.contains('#') {
        return Err(format!(
            "--x402-facilitator {raw:?}: must not include userinfo, query, or fragment"
        ));
    }
    let (authority, path_raw) = match rest.find('/') {
        Some(idx) => rest.split_at(idx),
        None => (rest, ""),
    };
    let addr: SocketAddr = authority.parse().map_err(|_| {
        format!(
            "--x402-facilitator {raw:?}: host must be an exact loopback literal 127.0.0.1:<port> or [::1]:<port>"
        )
    })?;
    if !is_loopback(addr.ip()) {
        return Err(format!(
            "--x402-facilitator {raw:?}: only loopback 127.0.0.1 or [::1] is allowed"
        ));
    }
    if addr.to_string() != authority {
        return Err(format!(
            "--x402-facilitator {raw:?}: spell the address exactly as {addr}"
        ));
    }
    if addr.port() < MIN_FACILITATOR_PORT {
        return Err(format!(
            "--x402-facilitator {raw:?}: port must be >= {MIN_FACILITATOR_PORT}"
        ));
    }
    if path_raw.contains("//") {
        return Err(format!(
            "--x402-facilitator {raw:?}: base path must not contain empty segments"
        ));
    }
    let trimmed = path_raw.strip_suffix('/').unwrap_or(path_raw);
    validate_base_path(trimmed)?;
    Ok((addr, trimmed.to_owned()))
}

const fn ceil_secs(d: Duration) -> u64 {
    if d.subsec_nanos() > 0 {
        d.as_secs().saturating_add(1)
    } else {
        d.as_secs()
    }
}

/// Current wall-clock UNIX epoch timestamp in whole seconds.
#[must_use]
pub fn current_unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn is_loopback(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4 == Ipv4Addr::LOCALHOST,
        IpAddr::V6(v6) => v6 == Ipv6Addr::LOCALHOST,
    }
}

fn validate_eip155_network(net: &str) -> Result<(), String> {
    let Some(chain_str) = net.strip_prefix("eip155:") else {
        return Err(format!(
            "--x402-network {net:?}: must use CAIP-2 format eip155:<positive-chain-id>"
        ));
    };
    if chain_str.is_empty()
        || chain_str.len() > 20
        || chain_str.starts_with('0')
        || !chain_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(format!(
            "--x402-network {net:?}: chain ID must be a canonical positive decimal integer"
        ));
    }
    let chain_id = chain_str
        .parse::<u64>()
        .map_err(|_| format!("--x402-network {net:?}: chain ID overflows u64"))?;
    if chain_id == 0 {
        return Err(format!("--x402-network {net:?}: chain ID must be > 0"));
    }
    Ok(())
}

fn is_evm_address(s: &str) -> bool {
    s.strip_prefix("0x")
        .is_some_and(|hex| hex.len() == 40 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn is_hex32_prefixed(s: &str) -> bool {
    s.strip_prefix("0x")
        .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn validate_base_path(path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Ok(());
    }
    if !path.starts_with('/') || path.ends_with('/') {
        return Err(format!(
            "--x402-facilitator base path {path:?}: must start with '/' and not end with '/'"
        ));
    }
    if path.len() > 256
        || path.contains("//")
        || path.contains('?')
        || path.contains('#')
        || !path.bytes().all(|b| b.is_ascii_graphic() && b != b'\\')
    {
        return Err(format!(
            "--x402-facilitator base path {path:?}: invalid path characters"
        ));
    }
    for seg in path.split('/').skip(1) {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(format!(
                "--x402-facilitator base path {path:?}: dot segments are refused"
            ));
        }
    }
    Ok(())
}

fn validate_printable_label(flag: &str, value: &str, max_len: usize) -> Result<(), String> {
    if value.is_empty() || value.len() > max_len {
        return Err(format!("{flag}: length must be 1..={max_len} bytes"));
    }
    if value.trim() != value || !value.bytes().all(|b| (0x20..=0x7E).contains(&b)) {
        return Err(format!(
            "{flag}: must be trimmed printable ASCII without control characters"
        ));
    }
    Ok(())
}

fn validate_bearer_token(token: &str, label: &str) -> Result<(), String> {
    if !(TOKEN_MIN_BYTES..=TOKEN_MAX_BYTES).contains(&token.len()) {
        return Err(format!(
            "{label}: length must be {TOKEN_MIN_BYTES}..={TOKEN_MAX_BYTES} bytes"
        ));
    }
    if !token.bytes().all(|b| (0x21..=0x7E).contains(&b)) {
        return Err(format!(
            "{label}: must contain printable ASCII without spaces"
        ));
    }
    Ok(())
}

// ---- RFC 4648 canonical standard base64 ----

const B64_ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encode `bytes` as canonical padded RFC 4648 standard base64.
#[must_use]
pub fn encode_base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3).saturating_mul(4));
    let sym = |idx: u32| -> char {
        char::from(
            B64_ALPHA
                .get((idx & 0x3F) as usize)
                .copied()
                .unwrap_or(b'A'),
        )
    };
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk.first().copied().unwrap_or(0));
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(sym(triple >> 18));
        out.push(sym(triple >> 12));
        if chunk.len() > 1 {
            out.push(sym(triple >> 6));
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(sym(triple));
        } else {
            out.push('=');
        }
    }
    out
}

const fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b.wrapping_sub(b'A')),
        b'a'..=b'z' => Some(b.wrapping_sub(b'a').wrapping_add(26)),
        b'0'..=b'9' => Some(b.wrapping_sub(b'0').wrapping_add(52)),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Decode canonical padded RFC 4648 standard base64, refusing whitespace, non-zero
/// trailing pad bits, illegal characters, or inputs exceeding `max_input_bytes`.
///
/// # Errors
///
/// Returns a static diagnostic string on invalid or oversized base64.
pub fn decode_base64_strict(text: &str, max_input_bytes: usize) -> Result<Vec<u8>, &'static str> {
    let bytes = text.as_bytes();
    if bytes.is_empty() || bytes.len() > max_input_bytes || !bytes.len().is_multiple_of(4) {
        return Err("PAYMENT-SIGNATURE must be canonical non-empty padded base64");
    }
    let (groups, _) = bytes.as_chunks::<4>();
    let n_groups = groups.len();
    let mut out = Vec::with_capacity(n_groups.saturating_mul(3));
    for (gi, &[c0, c1, c2, c3]) in groups.iter().enumerate() {
        let a = b64_val(c0).ok_or("illegal base64 character")?;
        let b = b64_val(c1).ok_or("illegal base64 character")?;
        let is_last = gi.saturating_add(1) == n_groups;
        if c2 == b'=' {
            if !is_last || c3 != b'=' || (b & 0x0F) != 0 {
                return Err("non-canonical base64 padding");
            }
            out.push((a << 2) | (b >> 4));
        } else if c3 == b'=' {
            if !is_last {
                return Err("non-canonical base64 padding");
            }
            let c = b64_val(c2).ok_or("illegal base64 character")?;
            if (c & 0x03) != 0 {
                return Err("non-canonical base64 trailing bits");
            }
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c = b64_val(c2).ok_or("illegal base64 character")?;
            let d = b64_val(c3).ok_or("illegal base64 character")?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}

// ---- Strict JSON helpers (bounded depth + zero duplicate object keys) ----

fn parse_strict_json_object(
    bytes: &[u8],
    max_nodes: usize,
    max_depth: usize,
) -> Result<Json, &'static str> {
    let text = std::str::from_utf8(bytes).map_err(|_| "payload is not valid UTF-8")?;
    let root = go_json::parse_bounded(text, max_nodes).map_err(|_| "malformed JSON payload")?;
    if !matches!(root, Json::Object(_)) {
        return Err("JSON payload must be an object");
    }
    let mut stack: Vec<(&Json, usize)> = vec![(&root, 1)];
    while let Some((node, depth)) = stack.pop() {
        if depth > max_depth {
            return Err("JSON payload exceeds maximum nesting depth");
        }
        match node {
            Json::Array(items) => {
                for item in items {
                    stack.push((item, depth.saturating_add(1)));
                }
            }
            Json::Object(members) => {
                let mut seen: HashSet<&str> = HashSet::with_capacity(members.len());
                for (k, v) in members {
                    if !seen.insert(k.as_str()) {
                        return Err("JSON payload contains duplicate object keys");
                    }
                    stack.push((v, depth.saturating_add(1)));
                }
            }
            Json::Null | Json::Bool(_) | Json::Number(_) | Json::String(_) => {}
        }
    }
    Ok(root)
}

fn obj_get<'a>(obj: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
    obj.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn obj_str<'a>(obj: &'a [(String, Json)], key: &str) -> Option<&'a str> {
    match obj_get(obj, key) {
        Some(Json::String(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn obj_bool(obj: &[(String, Json)], key: &str) -> Option<bool> {
    match obj_get(obj, key) {
        Some(Json::Bool(b)) => Some(*b),
        _ => None,
    }
}

fn has_forbidden_extension_key(v: &Json) -> bool {
    let mut stack = vec![v];
    while let Some(node) = stack.pop() {
        match node {
            Json::Array(items) => stack.extend(items.iter()),
            Json::Object(members) => {
                for (k, val) in members {
                    let kl = k.to_ascii_lowercase();
                    if FORBIDDEN_EXTENSIONS.iter().any(|bad| kl.contains(bad)) {
                        return true;
                    }
                    if kl == "assettransfermethod"
                        && let Json::String(s) = val
                        && !s.eq_ignore_ascii_case("eip3009")
                    {
                        return true;
                    }
                    stack.push(val);
                }
            }
            Json::Null | Json::Bool(_) | Json::Number(_) | Json::String(_) => {}
        }
    }
    false
}

/// Write canonical compact JSON with object keys sorted lexicographically by
/// UTF-8 bytes so whitespace or member-order mutations produce identical digests.
/// Caller must ensure nesting depth is already bounded (`<= MAX_PAYMENT_JSON_DEPTH`).
fn write_canonical_sorted_json(v: &Json, out: &mut String) {
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(true) => out.push_str("true"),
        Json::Bool(false) => out.push_str("false"),
        Json::Number(n) => out.push_str(n),
        Json::String(s) => out.push_str(&go_json::quote(s, false)),
        Json::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_sorted_json(item, out);
            }
            out.push(']');
        }
        Json::Object(members) => {
            let mut sorted: Vec<(&str, &Json)> =
                members.iter().map(|(k, val)| (k.as_str(), val)).collect();
            sorted.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
            out.push('{');
            for (i, (k, val)) in sorted.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&go_json::quote(k, false));
                out.push(':');
                write_canonical_sorted_json(val, out);
            }
            out.push('}');
        }
    }
}

fn parse_strict_u128_decimal(raw: &str) -> Option<u128> {
    if raw.is_empty() || raw.len() > 39 || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if raw.len() > 1 && raw.starts_with('0') {
        return None;
    }
    raw.parse::<u128>().ok()
}

fn sanitize_ascii(raw: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_len));
    for ch in raw.chars() {
        if out.len() >= max_len {
            break;
        }
        if ch.is_ascii() && (0x20..=0x7E).contains(&(ch as u8)) {
            out.push(ch);
        }
    }
    out.trim().to_owned()
}

// ---- Wire builders (`PAYMENT-REQUIRED`, `PAYMENT-RESPONSE`, `X-Slipstone-Usage`) ----

/// Build the canonical x402 v2 ERC-3009 `PaymentRequirements` JSON object (`accepts[0]`).
#[must_use]
pub fn requirements_json(cfg: &X402Config, amount: u128) -> String {
    format!(
        "{{\"scheme\":{},\"network\":{},\"amount\":\"{amount}\",\"asset\":{},\"payTo\":{},\"maxTimeoutSeconds\":{},\"extra\":{{\"name\":{},\"version\":{}}}}}",
        go_json::quote(&cfg.scheme, false),
        go_json::quote(&cfg.network, false),
        go_json::quote(&cfg.asset, false),
        go_json::quote(&cfg.pay_to, false),
        cfg.max_timeout_seconds,
        go_json::quote(&cfg.asset_name, false),
        go_json::quote(&cfg.asset_version, false),
    )
}

/// Build the HTTP `402 Payment Required` extra header (`PAYMENT-REQUIRED: ...`)
/// and JSON response body for one unpaid or rejected generation request.
#[must_use]
pub fn build_payment_required(
    cfg: &X402Config,
    resource_path: &str,
    mime_type: &str,
    model_alias: &str,
    amount: u128,
    reason: &str,
) -> (String, String) {
    let clean_reason = {
        let s = sanitize_ascii(reason, MAX_REASON_BYTES);
        if s.is_empty() {
            "PAYMENT-SIGNATURE header is required".to_owned()
        } else {
            s
        }
    };
    let req_obj = requirements_json(cfg, amount);
    let description = format!("Slipstone inference ({})", sanitize_ascii(model_alias, 128));
    let payment_required_json = format!(
        "{{\"x402Version\":{X402_VERSION},\"error\":{},\"resource\":{{\"url\":{},\"description\":{},\"mimeType\":{}}},\"accepts\":[{req_obj}]}}",
        go_json::quote(&clean_reason, false),
        go_json::quote(resource_path, false),
        go_json::quote(&description, false),
        go_json::quote(mime_type, false),
    );
    let header_b64 = encode_base64(payment_required_json.as_bytes());
    let extra_header = format!("{HEADER_PAYMENT_REQUIRED}: {header_b64}\r\n");
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":\"payment_required\",\"code\":\"payment_required\"}},\"x402Version\":{X402_VERSION},\"accepts\":[{req_obj}]}}",
        go_json::quote(&clean_reason, false),
    );
    (extra_header, body)
}

/// Format `X-Slipstone-Usage` for a completed non-streaming (`stream: false`) response
/// using canonical ASCII integer fields (`prompt_tokens`, `completion_tokens`,
/// `cached_tokens`, `total_tokens`).
#[must_use]
pub fn format_usage_header_whole(
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
) -> String {
    let total_tokens = prompt_tokens.saturating_add(completion_tokens);
    format!(
        "{HEADER_SLIPSTONE_USAGE}: prompt_tokens={prompt_tokens}, completion_tokens={completion_tokens}, cached_tokens={cached_tokens}, total_tokens={total_tokens}\r\n"
    )
}

/// Format `X-Slipstone-Usage` for the HTTP `200 OK` head of a streaming SSE response.
#[must_use]
pub fn format_usage_header_stream(prompt_tokens: usize, max_completion_tokens: usize) -> String {
    format!(
        "{HEADER_SLIPSTONE_USAGE}: prompt_tokens={prompt_tokens}, max_completion_tokens={max_completion_tokens}\r\n"
    )
}

// ---- Parsed `PAYMENT-SIGNATURE` ----

/// Validated `PAYMENT-SIGNATURE` header paired with its atomic replay-claim keys.
/// Custom `Debug` omits `payload_json` so payment authority is never logged.
#[derive(Clone)]
pub struct ParsedPayment {
    /// Canonical compact JSON of the full `PaymentPayload` (zero duplicate keys).
    pub payload_json: String,
    /// Canonical `PaymentRequirements` JSON object that matched `accepted`.
    pub requirements_json: String,
    /// Exact required atomic amount verified against `accepted.amount` and `authorization.value`.
    pub amount: u128,
    /// Validated `payload.authorization.from` EVM address (`0x<40-hex>`).
    pub payer: String,
    /// ERC-3009 `payload.authorization.validAfter` UNIX timestamp (seconds).
    pub valid_after: u128,
    /// ERC-3009 `payload.authorization.validBefore` UNIX timestamp (seconds).
    pub valid_before: u128,
    /// Domain-separated SHA-256 over canonical sorted `payload` + `accepted` terms.
    pub payload_digest: [u8; 32],
    /// Domain-separated SHA-256 over normalized `(network, asset, payer, nonce)`.
    pub auth_claim_key: [u8; 32],
}

impl ParsedPayment {
    /// Verify the authorization is already active at `now_unix_s` and has at
    /// least `required_remaining_s` seconds left before `validBefore`.
    ///
    /// # Errors
    ///
    /// Returns a client-safe static diagnostic string (`402 Payment Required`).
    pub fn check_validity_window(
        &self,
        now_unix_s: u64,
        required_remaining_s: u64,
    ) -> Result<(), &'static str> {
        let now = u128::from(now_unix_s);
        if self.valid_after > now {
            return Err("PAYMENT-SIGNATURE authorization is not yet valid");
        }
        let min_before = now.saturating_add(u128::from(required_remaining_s));
        if self.valid_before < min_before {
            return Err(
                "PAYMENT-SIGNATURE authorization expires too soon for queue and settlement window",
            );
        }
        Ok(())
    }
}

impl fmt::Debug for ParsedPayment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParsedPayment")
            .field("amount", &self.amount)
            .field("payer", &self.payer)
            .field("valid_after", &self.valid_after)
            .field("valid_before", &self.valid_before)
            .field("payload_json", &"<redacted>")
            .finish_non_exhaustive()
    }
}

/// Decode and strictly validate an incoming `PAYMENT-SIGNATURE` header against
/// `cfg` and `required_amount`.
///
/// Enforces:
/// - Canonical padded RFC 4648 base64 (`<= 8,192 B` encoded / `<= 6,144 B` decoded).
/// - Strict UTF-8 JSON object, depth `<= 8`, zero duplicate keys, zero Permit2 /
///   approval / prepaid extensions.
/// - `x402Version == 2`, exact `accepted` terms (`scheme`, `network`, `asset`,
///   `payTo`, exact `amount`, and exact required EIP-712 `extra: { name, version }`).
/// - ERC-3009 `payload.signature` and `payload.authorization.{from, to, value,
///   validAfter, validBefore, nonce}` matching `cfg.pay_to` and `required_amount`.
///
/// # Errors
///
/// Returns a client-safe static diagnostic string (`402 Payment Required`).
pub fn parse_payment_signature(
    raw_header: &str,
    cfg: &X402Config,
    required_amount: u128,
) -> Result<ParsedPayment, &'static str> {
    let decoded = decode_base64_strict(raw_header, MAX_PAYMENT_HEADER_BYTES)?;
    if decoded.len() > MAX_PAYMENT_DECODED_BYTES {
        return Err("PAYMENT-SIGNATURE decoded payload exceeds 6,144-byte limit");
    }
    let root = parse_strict_json_object(&decoded, MAX_PAYMENT_JSON_NODES, MAX_PAYMENT_JSON_DEPTH)?;
    let Json::Object(ref top) = root else {
        return Err("PAYMENT-SIGNATURE must decode to a JSON object");
    };
    if let Some(ext) = obj_get(top, "extensions") {
        match ext {
            Json::Null => {}
            Json::Object(m) if m.is_empty() => {}
            _ => return Err("PAYMENT-SIGNATURE extensions are refused"),
        }
    }
    if has_forbidden_extension_key(&root) {
        return Err("PAYMENT-SIGNATURE Permit2, approval, and prepaid extensions are refused");
    }
    match obj_get(top, "x402Version") {
        Some(Json::Number(n)) if n == "2" => {}
        _ => return Err("PAYMENT-SIGNATURE must set x402Version to 2"),
    }
    let Some(Json::Object(accepted)) = obj_get(top, "accepted") else {
        return Err("PAYMENT-SIGNATURE must include an accepted requirements object");
    };
    if obj_str(accepted, "scheme") != Some(cfg.scheme.as_str()) {
        return Err("PAYMENT-SIGNATURE accepted.scheme does not match server requirements");
    }
    if obj_str(accepted, "network") != Some(cfg.network.as_str()) {
        return Err("PAYMENT-SIGNATURE accepted.network does not match server requirements");
    }
    if !obj_str(accepted, "asset").is_some_and(|s| s.eq_ignore_ascii_case(&cfg.asset)) {
        return Err("PAYMENT-SIGNATURE accepted.asset does not match server requirements");
    }
    if !obj_str(accepted, "payTo").is_some_and(|s| s.eq_ignore_ascii_case(&cfg.pay_to)) {
        return Err("PAYMENT-SIGNATURE accepted.payTo does not match server requirements");
    }
    let Some(amount_str) = obj_str(accepted, "amount") else {
        return Err("PAYMENT-SIGNATURE accepted.amount must be a decimal string");
    };
    let Some(paid_amount) = parse_strict_u128_decimal(amount_str) else {
        return Err("PAYMENT-SIGNATURE accepted.amount must be a canonical decimal integer");
    };
    if paid_amount != required_amount {
        return Err("PAYMENT-SIGNATURE accepted.amount does not match required exact amount");
    }
    let Some(Json::Object(extra_obj)) = obj_get(accepted, "extra") else {
        return Err("PAYMENT-SIGNATURE accepted.extra object with name and version is required");
    };
    let Some(name) = obj_str(extra_obj, "name") else {
        return Err("PAYMENT-SIGNATURE accepted.extra.name string is required");
    };
    if name != cfg.asset_name {
        return Err("PAYMENT-SIGNATURE accepted.extra.name mismatch");
    }
    let Some(ver) = obj_str(extra_obj, "version") else {
        return Err("PAYMENT-SIGNATURE accepted.extra.version string is required");
    };
    if ver != cfg.asset_version {
        return Err("PAYMENT-SIGNATURE accepted.extra.version mismatch");
    }
    if extra_obj.len() != 2 {
        return Err("PAYMENT-SIGNATURE accepted.extra contains unexpected fields");
    }

    let Some(payload_val) = obj_get(top, "payload") else {
        return Err("PAYMENT-SIGNATURE must include a payload object");
    };
    let (from_addr, nonce_hex, valid_after, valid_before) =
        validate_erc3009_payload(payload_val, cfg, required_amount)?;
    let (payload_digest, auth_claim_key) =
        compute_claim_keys(payload_val, cfg, required_amount, from_addr, nonce_hex);

    Ok(ParsedPayment {
        payload_json: go_json::write_json(&root),
        requirements_json: requirements_json(cfg, required_amount),
        amount: required_amount,
        payer: from_addr.to_owned(),
        valid_after,
        valid_before,
        payload_digest,
        auth_claim_key,
    })
}

fn validate_erc3009_payload<'a>(
    payload_val: &'a Json,
    cfg: &X402Config,
    required_amount: u128,
) -> Result<(&'a str, &'a str, u128, u128), &'static str> {
    let Json::Object(payload_obj) = payload_val else {
        return Err("PAYMENT-SIGNATURE payload must be a JSON object");
    };
    let Some(sig) = obj_str(payload_obj, "signature") else {
        return Err("PAYMENT-SIGNATURE payload.signature is required");
    };
    if !sig.strip_prefix("0x").is_some_and(|h| {
        !h.is_empty()
            && h.len() <= MAX_SIGNATURE_HEX_LEN
            && h.len().is_multiple_of(2)
            && h.bytes().all(|b| b.is_ascii_hexdigit())
    }) {
        return Err("PAYMENT-SIGNATURE payload.signature must be valid 0x hex");
    }
    let Some(Json::Object(auth_obj)) = obj_get(payload_obj, "authorization") else {
        return Err("PAYMENT-SIGNATURE payload.authorization object is required");
    };
    let Some(from_addr) = obj_str(auth_obj, "from") else {
        return Err("PAYMENT-SIGNATURE authorization.from is required");
    };
    if !is_evm_address(from_addr) {
        return Err("PAYMENT-SIGNATURE authorization.from must be 0x<40-hex>");
    }
    let Some(to_addr) = obj_str(auth_obj, "to") else {
        return Err("PAYMENT-SIGNATURE authorization.to is required");
    };
    if !is_evm_address(to_addr) || !to_addr.eq_ignore_ascii_case(&cfg.pay_to) {
        return Err("PAYMENT-SIGNATURE authorization.to does not match payTo");
    }
    let Some(val_str) = obj_str(auth_obj, "value") else {
        return Err("PAYMENT-SIGNATURE authorization.value is required");
    };
    if parse_strict_u128_decimal(val_str) != Some(required_amount) {
        return Err("PAYMENT-SIGNATURE authorization.value does not match required exact amount");
    }
    let Some(valid_after) = obj_str(auth_obj, "validAfter").and_then(parse_strict_u128_decimal)
    else {
        return Err(
            "PAYMENT-SIGNATURE authorization.validAfter must be a canonical decimal integer",
        );
    };
    let Some(valid_before) = obj_str(auth_obj, "validBefore").and_then(parse_strict_u128_decimal)
    else {
        return Err(
            "PAYMENT-SIGNATURE authorization.validBefore must be a canonical decimal integer",
        );
    };
    if valid_after >= valid_before {
        return Err("PAYMENT-SIGNATURE authorization validity window is empty");
    }
    let Some(nonce_hex) = obj_str(auth_obj, "nonce") else {
        return Err("PAYMENT-SIGNATURE authorization.nonce is required");
    };
    if !is_hex32_prefixed(nonce_hex) {
        return Err("PAYMENT-SIGNATURE authorization.nonce must be 0x<64-hex>");
    }
    Ok((from_addr, nonce_hex, valid_after, valid_before))
}

fn compute_claim_keys(
    payload_val: &Json,
    cfg: &X402Config,
    required_amount: u128,
    from_addr: &str,
    nonce_hex: &str,
) -> ([u8; 32], [u8; 32]) {
    let mut canon_payload = String::new();
    write_canonical_sorted_json(payload_val, &mut canon_payload);
    let mut h_pay = Sha256::new();
    h_pay.update(b"SLIPSTONE-X402-V2-PAYLOAD\0");
    h_pay.update(canon_payload.as_bytes());
    h_pay.update(b"\0");
    h_pay.update(cfg.scheme.as_bytes());
    h_pay.update(b"\0");
    h_pay.update(cfg.network.as_bytes());
    h_pay.update(b"\0");
    h_pay.update(cfg.asset.to_ascii_lowercase().as_bytes());
    h_pay.update(b"\0");
    h_pay.update(cfg.pay_to.to_ascii_lowercase().as_bytes());
    h_pay.update(b"\0");
    h_pay.update(required_amount.to_string().as_bytes());
    let payload_digest = h_pay.finalize();

    let mut h_auth = Sha256::new();
    h_auth.update(b"SLIPSTONE-X402-V2-AUTH\0");
    h_auth.update(cfg.network.as_bytes());
    h_auth.update(b"\0");
    h_auth.update(cfg.asset.to_ascii_lowercase().as_bytes());
    h_auth.update(b"\0");
    h_auth.update(from_addr.to_ascii_lowercase().as_bytes());
    h_auth.update(b"\0");
    h_auth.update(nonce_hex.to_ascii_lowercase().as_bytes());
    let auth_claim_key = h_auth.finalize();
    (payload_digest, auth_claim_key)
}

// ---- Bounded atomic replay-protection ledger ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TerminalState {
    Settled,
    Ambiguous,
}

/// Refusal reason returned by [`PaymentLedger::try_reserve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReserveError {
    /// Either `payload_digest` or `auth_claim_key` is already in flight,
    /// settled, or marked ambiguous (`402 Payment Required`).
    Duplicate(&'static str),
    /// Concurrent `InFlight` capacity ([`LEDGER_MAX_INFLIGHT`]) is exhausted (`503 busy`).
    CapacityExceeded,
}

#[derive(Debug, Default)]
struct LedgerInner {
    /// Active unsettled reservations (strictly capped at `LEDGER_MAX_INFLIGHT * 2` keys).
    in_flight: HashSet<[u8; 32]>,
    /// Terminal settled / ambiguous records (strictly capped at `LEDGER_MAX_ENTRIES * 2` keys).
    terminal: HashMap<[u8; 32], TerminalState>,
    settled_order: VecDeque<[[u8; 32]; 2]>,
    ambiguous_order: VecDeque<[[u8; 32]; 2]>,
}

/// Bounded in-process replay-protection ledger atomically claiming both
/// `payload_digest` and normalized `(network, asset, payer, nonce)` across
/// concurrent connections.
///
/// `InFlight` reservations and terminal (`Settled` / `Ambiguous`) records are
/// bounded separately so unverified or rejected probes can never evict settled
/// or ambiguous entries, and `Settled` entries are evicted before `Ambiguous`
/// entries when the 4,096-entry terminal ring wraps.
#[derive(Debug, Default)]
pub struct PaymentLedger {
    inner: Mutex<LedgerInner>,
}

fn lock_ledger(m: &Mutex<LedgerInner>) -> MutexGuard<'_, LedgerInner> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl PaymentLedger {
    /// Construct an empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Atomically reserve both `payload_digest` and `auth_claim_key` as
    /// `InFlight`. Fails closed if either key is already in flight, settled, or
    /// ambiguous (blocking concurrent TOCTOU races and nonce reuse across
    /// changed requests or customers), or if [`LEDGER_MAX_INFLIGHT`] concurrent
    /// reservations are already active.
    ///
    /// # Errors
    ///
    /// Returns [`ReserveError::Duplicate`] on replay/conflict or
    /// [`ReserveError::CapacityExceeded`] when in-flight capacity is full.
    pub fn try_reserve(
        self: &Arc<Self>,
        payload_digest: [u8; 32],
        auth_claim_key: [u8; 32],
    ) -> Result<PaymentReservation, ReserveError> {
        let mut g = lock_ledger(&self.inner);
        if g.in_flight.contains(&payload_digest)
            || g.in_flight.contains(&auth_claim_key)
            || g.terminal.contains_key(&payload_digest)
            || g.terminal.contains_key(&auth_claim_key)
        {
            return Err(ReserveError::Duplicate(
                "payment authorization or nonce has already been used or is in flight",
            ));
        }
        let max_inflight_keys = LEDGER_MAX_INFLIGHT.saturating_mul(2);
        if g.in_flight.len().saturating_add(2) > max_inflight_keys {
            return Err(ReserveError::CapacityExceeded);
        }
        g.in_flight.insert(payload_digest);
        g.in_flight.insert(auth_claim_key);
        drop(g);
        Ok(PaymentReservation {
            ledger: Arc::clone(self),
            keys: [payload_digest, auth_claim_key],
            armed: true,
        })
    }

    fn finish_terminal(&self, keys: [[u8; 32]; 2], state: TerminalState) {
        let mut g = lock_ledger(&self.inner);
        for key in keys {
            g.in_flight.remove(&key);
        }
        let max_terminal_keys = LEDGER_MAX_ENTRIES.saturating_mul(2);
        while g.terminal.len().saturating_add(2) > max_terminal_keys {
            if let Some(pair) = g.settled_order.pop_front() {
                for key in pair {
                    if matches!(g.terminal.get(&key), Some(TerminalState::Settled)) {
                        g.terminal.remove(&key);
                    }
                }
            } else if let Some(pair) = g.ambiguous_order.pop_front() {
                for key in pair {
                    if matches!(g.terminal.get(&key), Some(TerminalState::Ambiguous)) {
                        g.terminal.remove(&key);
                    }
                }
            } else {
                break;
            }
        }
        for key in keys {
            g.terminal.insert(key, state);
        }
        match state {
            TerminalState::Settled => g.settled_order.push_back(keys),
            TerminalState::Ambiguous => g.ambiguous_order.push_back(keys),
        }
    }

    fn release_in_flight(&self, keys: [[u8; 32]; 2]) {
        let mut g = lock_ledger(&self.inner);
        for key in keys {
            g.in_flight.remove(&key);
        }
    }
}

/// RAII reservation guard for one in-flight payment authorization.
/// Dropping without calling [`Self::mark_settled`] or [`Self::mark_ambiguous`]
/// releases both `InFlight` keys cleanly.
#[derive(Debug)]
pub struct PaymentReservation {
    ledger: Arc<PaymentLedger>,
    keys: [[u8; 32]; 2],
    armed: bool,
}

impl PaymentReservation {
    /// Record definitive settlement; prevents future replay of payload or nonce.
    pub fn mark_settled(mut self) {
        self.armed = false;
        self.ledger
            .finish_terminal(self.keys, TerminalState::Settled);
    }

    /// Record an ambiguous settlement attempt (network error / timeout after
    /// transmitting `/settle`) so immediate replay cannot trigger double-spend
    /// or free inference.
    pub fn mark_ambiguous(mut self) {
        self.armed = false;
        self.ledger
            .finish_terminal(self.keys, TerminalState::Ambiguous);
    }

    /// Explicitly release an unsettled `InFlight` reservation.
    pub fn release(mut self) {
        self.armed = false;
        self.ledger.release_in_flight(self.keys);
    }
}

impl Drop for PaymentReservation {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            self.ledger.release_in_flight(self.keys);
        }
    }
}

/// Verified payment carried from connection admission into `run_job` for settlement.
#[derive(Debug)]
pub struct VerifiedPayment {
    /// Parsed, validated payment payload & matched requirements.
    pub parsed: ParsedPayment,
    /// Resource path (`"/v1/responses"` or `"/v1/chat/completions"`).
    pub resource_path: String,
    /// Resource MIME type (`"text/event-stream"` or `"application/json"`).
    pub mime_type: String,
    /// Served model alias (for consistent `402` challenges if `/settle` declines).
    pub model_alias: String,
    /// Active replay-protection reservation in [`PaymentLedger`].
    pub reservation: PaymentReservation,
}

// ---- Telemetry counters ----

/// Atomic counters exposed under `"x402"` in `GET /v1/stats` when enabled.
/// `settled` and `settled_amount` are updated and read under a single lock so
/// concurrent `/v1/stats` snapshots never disagree between count and volume.
#[derive(Debug, Default)]
pub struct X402Stats {
    challenges: AtomicU64,
    verified: AtomicU64,
    rejected: AtomicU64,
    facilitator_errors: AtomicU64,
    settled_totals: Mutex<(u64, u128)>,
}

impl X402Stats {
    /// Record one `402 Payment Required` challenge emitted.
    pub fn record_challenge(&self) {
        self.challenges.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one successful facilitator `/verify`.
    pub fn record_verified(&self) {
        self.verified.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one successful facilitator `/settle` for `amount` atomic units.
    pub fn record_settled(&self, amount: u128) {
        let mut g = self
            .settled_totals
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        g.0 = g.0.saturating_add(1);
        g.1 = g.1.saturating_add(amount);
    }

    /// Record one client payment rejection (`402` on malformed/invalid/replayed payload).
    pub fn record_rejected(&self) {
        self.rejected.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one facilitator transport/protocol/HTTP error (`502`).
    pub fn record_facilitator_error(&self) {
        self.facilitator_errors.fetch_add(1, Ordering::Relaxed);
    }

    /// Serialize the `"x402"` JSON object for `GET /v1/stats` (never exposes
    /// facilitator URL or bearer credentials).
    #[must_use]
    pub fn stats_json(&self, cfg: &X402Config) -> String {
        let (settled, settled_amount) = *self
            .settled_totals
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        format!(
            "{{\"enabled\":true,\"scheme\":{},\"network\":{},\"asset\":{},\"pay_to\":{},\"challenges\":{},\"verified\":{},\"settled\":{settled},\"rejected\":{},\"facilitator_errors\":{},\"settled_amount\":\"{settled_amount}\"}}",
            go_json::quote(&cfg.scheme, false),
            go_json::quote(&cfg.network, false),
            go_json::quote(&cfg.asset, false),
            go_json::quote(&cfg.pay_to, false),
            self.challenges.load(Ordering::Relaxed),
            self.verified.load(Ordering::Relaxed),
            self.rejected.load(Ordering::Relaxed),
            self.facilitator_errors.load(Ordering::Relaxed),
        )
    }
}

// ---- Loopback HTTP/1.1 facilitator client (`/verify` and `/settle`) ----

/// Fixed client-facing reason returned when facilitator `/verify` rejects a payment.
/// Slipstone never reflects arbitrary facilitator diagnostic strings back to clients.
pub const REASON_VERIFY_REJECTED: &str = "payment verification rejected by facilitator";

/// Fixed client-facing reason returned when facilitator `/settle` rejects a payment.
/// Slipstone never reflects arbitrary facilitator diagnostic strings back to clients.
pub const REASON_SETTLE_REJECTED: &str = "payment settlement rejected by facilitator";

/// Result of calling the local facilitator's `POST /verify` endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyOutcome {
    /// Facilitator returned HTTP `200` with `{"isValid": true}`.
    Valid,
    /// Facilitator returned HTTP `200` or `4xx` with `{"isValid": false}`.
    Invalid,
}

/// Verified settlement receipt returned by `POST /settle`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SettlementReceipt {
    /// On-chain settlement transaction hash (`0x<64-hex>`).
    pub transaction: String,
    /// Network identifier (verified equal to `cfg.network`).
    pub network: String,
    /// Optional resolved payer EVM address (`0x<40-hex>`, verified against `authorization.from`).
    pub payer: Option<String>,
    /// Sanitized `PAYMENT-RESPONSE: <base64>\r\n` header line ready for HTTP `200`.
    pub response_header_line: String,
}

/// Result of calling the local facilitator's `POST /settle` endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SettleOutcome {
    /// Facilitator returned HTTP `200` with `{"success": true, ...}`.
    Settled(SettlementReceipt),
    /// Facilitator returned HTTP `200` or `4xx` with `{"success": false, ...}`.
    Rejected,
}

/// Failure communicating with or validating a response from the local facilitator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FacilitatorError {
    /// Server is shutting down before the request was committed.
    ShuttingDown,
    /// Client disconnected before the request was committed.
    ClientDisconnected,
    /// Failed to connect to the loopback facilitator or timed out.
    Transport(String),
    /// Facilitator returned an unexpected HTTP status or malformed HTTP/JSON response.
    Protocol(String),
}

impl fmt::Display for FacilitatorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShuttingDown => f.write_str("server is shutting down"),
            Self::ClientDisconnected => f.write_str("client disconnected"),
            Self::Transport(s) | Self::Protocol(s) => f.write_str(s),
        }
    }
}

/// Call `POST {base_path}/verify` on the configured loopback facilitator using
/// `cfg.facilitator_timeout`. Aborts promptly if `is_shutting_down` or
/// `is_client_gone` becomes true.
///
/// # Errors
///
/// Returns [`FacilitatorError`] on transport, timeout, shutdown, client
/// disconnect, unexpected HTTP status, or malformed JSON response.
pub fn verify_with_facilitator(
    cfg: &X402Config,
    parsed: &ParsedPayment,
    is_shutting_down: &dyn Fn() -> bool,
    is_client_gone: &dyn Fn() -> bool,
) -> Result<VerifyOutcome, FacilitatorError> {
    let body = facilitator_request_body(parsed);
    let (status, resp_bytes) = http_post_loopback_json_tracked(
        cfg,
        "verify",
        &body,
        cfg.facilitator_timeout,
        true,
        is_shutting_down,
        is_client_gone,
    )
    .map_err(|(e, _)| e)?;
    parse_verify_response(status, &resp_bytes)
}

fn parse_verify_response(
    status: u16,
    resp_bytes: &[u8],
) -> Result<VerifyOutcome, FacilitatorError> {
    let is_4xx = (400..=499).contains(&status);
    if status != 200 && !is_4xx {
        return Err(FacilitatorError::Protocol(format!(
            "facilitator /verify returned HTTP {status}"
        )));
    }
    let root = parse_strict_json_object(resp_bytes, MAX_PAYMENT_JSON_NODES, MAX_PAYMENT_JSON_DEPTH)
        .map_err(|e| FacilitatorError::Protocol(format!("facilitator /verify response: {e}")))?;
    let Json::Object(ref obj) = root else {
        return Err(FacilitatorError::Protocol(
            "facilitator /verify response must be a JSON object".to_owned(),
        ));
    };
    match obj_bool(obj, "isValid") {
        Some(true) if status == 200 => Ok(VerifyOutcome::Valid),
        Some(false) => Ok(VerifyOutcome::Invalid),
        Some(true) => Err(FacilitatorError::Protocol(format!(
            "facilitator /verify returned HTTP {status} with isValid=true"
        ))),
        None => Err(FacilitatorError::Protocol(format!(
            "facilitator /verify HTTP {status} response missing boolean isValid"
        ))),
    }
}

/// Call `POST {base_path}/settle` on the configured loopback facilitator using
/// `cfg.settle_timeout`.
///
/// Checks `is_shutting_down` and `is_client_gone` while connecting and
/// immediately before transmitting the first byte (returning `sent_request =
/// false` so the reservation can be released with zero charge). Once the first
/// byte of `/settle` has been transmitted (`sent_request = true`), cancellation
/// and graceful shutdown drain wait up to `cfg.settle_timeout` for the
/// facilitator's definitive response rather than abandoning a live on-chain
/// settlement into an ambiguous state.
///
/// # Errors
///
/// Returns `(FacilitatorError, sent_request)` where `sent_request == true` means
/// bytes of `POST /settle` were written to the facilitator socket (so settlement
/// outcome is ambiguous and the caller must mark the ledger entry `Ambiguous`).
pub fn settle_with_facilitator(
    cfg: &X402Config,
    parsed: &ParsedPayment,
    is_shutting_down: &dyn Fn() -> bool,
    is_client_gone: &dyn Fn() -> bool,
) -> Result<SettleOutcome, (FacilitatorError, bool)> {
    let body = facilitator_request_body(parsed);
    let (status, resp_bytes) = http_post_loopback_json_tracked(
        cfg,
        "settle",
        &body,
        cfg.settle_timeout,
        false,
        is_shutting_down,
        is_client_gone,
    )?;
    parse_settle_response(cfg, &parsed.payer, status, &resp_bytes).map_err(|e| (e, true))
}

fn parse_settle_response(
    cfg: &X402Config,
    expected_payer: &str,
    status: u16,
    resp_bytes: &[u8],
) -> Result<SettleOutcome, FacilitatorError> {
    let is_4xx = (400..=499).contains(&status);
    if status != 200 && !is_4xx {
        return Err(FacilitatorError::Protocol(format!(
            "facilitator /settle returned HTTP {status}"
        )));
    }
    let root = parse_strict_json_object(resp_bytes, MAX_PAYMENT_JSON_NODES, MAX_PAYMENT_JSON_DEPTH)
        .map_err(|e| FacilitatorError::Protocol(format!("facilitator /settle response: {e}")))?;
    let Json::Object(ref obj) = root else {
        return Err(FacilitatorError::Protocol(
            "facilitator /settle response must be a JSON object".to_owned(),
        ));
    };
    match obj_bool(obj, "success") {
        Some(true) if status == 200 => {
            let tx_raw = obj_str(obj, "transaction").ok_or_else(|| {
                FacilitatorError::Protocol(
                    "facilitator /settle success missing transaction".to_owned(),
                )
            })?;
            if !is_hex32_prefixed(tx_raw) {
                return Err(FacilitatorError::Protocol(
                    "facilitator /settle transaction must be 0x<64-hex>".to_owned(),
                ));
            }
            let net_raw = obj_str(obj, "network").ok_or_else(|| {
                FacilitatorError::Protocol("facilitator /settle success missing network".to_owned())
            })?;
            if net_raw != cfg.network {
                return Err(FacilitatorError::Protocol(
                    "facilitator /settle network does not match configured network".to_owned(),
                ));
            }
            let payer = match obj_get(obj, "payer") {
                None | Some(Json::Null) => None,
                Some(Json::String(s)) => {
                    if !is_evm_address(s) {
                        return Err(FacilitatorError::Protocol(
                            "facilitator /settle payer must be 0x<40-hex>".to_owned(),
                        ));
                    }
                    if !s.eq_ignore_ascii_case(expected_payer) {
                        return Err(FacilitatorError::Protocol(
                            "facilitator /settle payer does not match authorization.from"
                                .to_owned(),
                        ));
                    }
                    Some(s.clone())
                }
                Some(_) => {
                    return Err(FacilitatorError::Protocol(
                        "facilitator /settle payer must be a string".to_owned(),
                    ));
                }
            };
            let mut receipt_json = format!(
                "{{\"success\":true,\"transaction\":{},\"network\":{}",
                go_json::quote(tx_raw, false),
                go_json::quote(&cfg.network, false),
            );
            if let Some(ref p) = payer {
                let _ = write!(receipt_json, ",\"payer\":{}", go_json::quote(p, false));
            }
            receipt_json.push('}');
            let response_header_line = format!(
                "{HEADER_PAYMENT_RESPONSE}: {}\r\n",
                encode_base64(receipt_json.as_bytes())
            );
            Ok(SettleOutcome::Settled(SettlementReceipt {
                transaction: tx_raw.to_owned(),
                network: cfg.network.clone(),
                payer,
                response_header_line,
            }))
        }
        Some(false) => {
            // If a facilitator reports `success: false` alongside a non-empty
            // transaction hash, treat the outcome as ambiguous rather than a
            // clean rejection so the authorization cannot be blindly replayed.
            let has_tx = match obj_get(obj, "transaction") {
                None | Some(Json::Null) => false,
                Some(Json::String(s)) => !s.trim().is_empty(),
                Some(_) => true,
            };
            if has_tx {
                Err(FacilitatorError::Protocol(
                    "facilitator /settle returned success=false with a transaction hash".to_owned(),
                ))
            } else {
                Ok(SettleOutcome::Rejected)
            }
        }
        Some(true) => Err(FacilitatorError::Protocol(format!(
            "facilitator /settle returned HTTP {status} with success=true"
        ))),
        None => Err(FacilitatorError::Protocol(format!(
            "facilitator /settle HTTP {status} response missing boolean success"
        ))),
    }
}

fn facilitator_request_body(parsed: &ParsedPayment) -> String {
    format!(
        "{{\"x402Version\":{X402_VERSION},\"paymentPayload\":{},\"paymentRequirements\":{}}}",
        parsed.payload_json, parsed.requirements_json
    )
}

fn check_pre_commit_cancel(
    is_shutting_down: &dyn Fn() -> bool,
    is_client_gone: &dyn Fn() -> bool,
) -> Result<(), FacilitatorError> {
    if is_shutting_down() {
        return Err(FacilitatorError::ShuttingDown);
    }
    if is_client_gone() {
        return Err(FacilitatorError::ClientDisconnected);
    }
    Ok(())
}

fn connect_loopback_deadline(
    addr: &SocketAddr,
    deadline: Instant,
    is_shutting_down: &dyn Fn() -> bool,
    is_client_gone: &dyn Fn() -> bool,
) -> Result<TcpStream, FacilitatorError> {
    loop {
        check_pre_commit_cancel(is_shutting_down, is_client_gone)?;
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(FacilitatorError::Transport(
                "facilitator connect timed out".to_owned(),
            ));
        }
        let slice = rem.min(IO_POLL_SLICE).max(Duration::from_millis(1));
        match TcpStream::connect_timeout(addr, slice) {
            Ok(stream) => {
                if Instant::now() > deadline {
                    return Err(FacilitatorError::Transport(
                        "facilitator connect timed out".to_owned(),
                    ));
                }
                return Ok(stream);
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::TimedOut
                        | io::ErrorKind::WouldBlock
                        | io::ErrorKind::Interrupted
                ) => {}
            Err(e) => {
                return Err(FacilitatorError::Transport(format!(
                    "facilitator connect failed: {e}"
                )));
            }
        }
    }
}

fn http_post_loopback_json_tracked(
    cfg: &X402Config,
    endpoint: &str,
    body: &str,
    timeout: Duration,
    abort_after_send: bool,
    is_shutting_down: &dyn Fn() -> bool,
    is_client_gone: &dyn Fn() -> bool,
) -> Result<(u16, Vec<u8>), (FacilitatorError, bool)> {
    check_pre_commit_cancel(is_shutting_down, is_client_gone).map_err(|e| (e, false))?;
    // Defense-in-depth: re-verify loopback + non-zero port right before dialing.
    if !is_loopback(cfg.facilitator.ip()) || cfg.facilitator.port() < MIN_FACILITATOR_PORT {
        return Err((
            FacilitatorError::Protocol("refusing non-loopback facilitator dial".to_owned()),
            false,
        ));
    }
    let deadline = Instant::now()
        .checked_add(timeout)
        .unwrap_or_else(Instant::now);
    let mut stream =
        connect_loopback_deadline(&cfg.facilitator, deadline, is_shutting_down, is_client_gone)
            .map_err(|e| (e, false))?;
    let _ = stream.set_nodelay(true);

    let mut req = String::with_capacity(body.len().saturating_add(256));
    let _ = write!(
        req,
        "POST {}/{endpoint} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\n",
        cfg.facilitator_base_path,
        cfg.facilitator,
        body.len(),
    );
    if let Some(tok) = cfg.facilitator_token() {
        let _ = write!(req, "Authorization: Bearer {tok}\r\n");
    }
    req.push_str("Connection: close\r\n\r\n");
    req.push_str(body);

    let mut sent_any = false;
    write_all_deadline(
        &mut stream,
        req.as_bytes(),
        deadline,
        abort_after_send,
        is_shutting_down,
        is_client_gone,
        &mut sent_any,
    )
    .map_err(|e| (e, sent_any))?;
    read_http_response_deadline(
        &mut stream,
        deadline,
        abort_after_send,
        is_shutting_down,
        is_client_gone,
    )
    .map_err(|e| (e, true))
}

fn write_all_deadline(
    stream: &mut TcpStream,
    mut buf: &[u8],
    deadline: Instant,
    abort_after_send: bool,
    is_shutting_down: &dyn Fn() -> bool,
    is_client_gone: &dyn Fn() -> bool,
    sent_any: &mut bool,
) -> Result<(), FacilitatorError> {
    while !buf.is_empty() {
        if !*sent_any || abort_after_send {
            check_pre_commit_cancel(is_shutting_down, is_client_gone)?;
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(FacilitatorError::Transport(
                "facilitator write timed out".to_owned(),
            ));
        }
        stream
            .set_write_timeout(Some(rem.min(IO_POLL_SLICE)))
            .map_err(|e| {
                FacilitatorError::Transport(format!("failed to set facilitator write timeout: {e}"))
            })?;
        match stream.write(buf) {
            Ok(0) => {
                return Err(FacilitatorError::Transport(
                    "facilitator closed connection during write".to_owned(),
                ));
            }
            Ok(n) => {
                *sent_any = true;
                buf = buf.get(n..).unwrap_or(&[]);
                if Instant::now() > deadline {
                    return Err(FacilitatorError::Transport(
                        "facilitator write timed out".to_owned(),
                    ));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) => {}
            Err(e) => {
                return Err(FacilitatorError::Transport(format!(
                    "facilitator write failed: {e}"
                )));
            }
        }
    }
    let _ = stream.flush();
    Ok(())
}

fn read_chunk_deadline(
    stream: &mut TcpStream,
    dst: &mut [u8],
    deadline: Instant,
    abort_on_cancel: bool,
    is_shutting_down: &dyn Fn() -> bool,
    is_client_gone: &dyn Fn() -> bool,
) -> Result<usize, FacilitatorError> {
    loop {
        if abort_on_cancel {
            check_pre_commit_cancel(is_shutting_down, is_client_gone)?;
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(FacilitatorError::Transport(
                "facilitator read timed out".to_owned(),
            ));
        }
        stream
            .set_read_timeout(Some(rem.min(IO_POLL_SLICE)))
            .map_err(|e| {
                FacilitatorError::Transport(format!("failed to set facilitator read timeout: {e}"))
            })?;
        match stream.read(dst) {
            Ok(n) => {
                if Instant::now() > deadline {
                    return Err(FacilitatorError::Transport(
                        "facilitator read timed out".to_owned(),
                    ));
                }
                return Ok(n);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) => {}
            Err(e) => {
                return Err(FacilitatorError::Transport(format!(
                    "facilitator read failed: {e}"
                )));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RespFraming {
    ContentLength(usize),
    Chunked,
    Eof,
}

fn read_http_response_deadline(
    stream: &mut TcpStream,
    deadline: Instant,
    abort_on_cancel: bool,
    is_shutting_down: &dyn Fn() -> bool,
    is_client_gone: &dyn Fn() -> bool,
) -> Result<(u16, Vec<u8>), FacilitatorError> {
    read_http_response_with(|dst| {
        read_chunk_deadline(
            stream,
            dst,
            deadline,
            abort_on_cancel,
            is_shutting_down,
            is_client_gone,
        )
    })
}

fn read_http_response_with<F>(mut read_chunk: F) -> Result<(u16, Vec<u8>), FacilitatorError>
where
    F: FnMut(&mut [u8]) -> Result<usize, FacilitatorError>,
{
    let mut raw: Vec<u8> = Vec::with_capacity(1024);
    let mut scratch = [0_u8; 4096];
    let head_end = loop {
        if let Some(pos) = find_crlfcrlf(&raw) {
            break pos;
        }
        if raw.len() >= MAX_FACILITATOR_HEAD_BYTES.saturating_add(4) {
            return Err(FacilitatorError::Protocol(
                "facilitator response headers exceed 16 KiB limit".to_owned(),
            ));
        }
        let n = read_chunk(&mut scratch)?;
        if n == 0 {
            return Err(FacilitatorError::Protocol(
                "facilitator closed connection before sending headers".to_owned(),
            ));
        }
        // Retain the entire read so valid body bytes coalesced with the end of
        // a large (<= 16 KiB) header block are never silently truncated.
        if let Some(slice) = scratch.get(..n) {
            raw.extend_from_slice(slice);
        }
    };
    if head_end > MAX_FACILITATOR_HEAD_BYTES {
        return Err(FacilitatorError::Protocol(
            "facilitator response headers exceed 16 KiB limit".to_owned(),
        ));
    }
    let body_start = head_end.saturating_add(4);
    let head_bytes = raw.get(..head_end).unwrap_or(&[]);
    let (status, framing) = parse_response_head(head_bytes)?;
    let rest = raw.get(body_start..).unwrap_or(&[]).to_vec();
    let body = read_http_body_with(framing, rest, &mut read_chunk)?;
    Ok((status, body))
}

fn read_http_body_with<F>(
    framing: RespFraming,
    mut rest: Vec<u8>,
    read_chunk: &mut F,
) -> Result<Vec<u8>, FacilitatorError>
where
    F: FnMut(&mut [u8]) -> Result<usize, FacilitatorError>,
{
    let mut scratch = [0_u8; 4096];
    match framing {
        RespFraming::ContentLength(len) => {
            if rest.len() > len {
                return Err(FacilitatorError::Protocol(
                    "facilitator sent more bytes than Content-Length".to_owned(),
                ));
            }
            while rest.len() < len {
                let need = len.saturating_sub(rest.len());
                let to_read = need.min(scratch.len());
                let buf = scratch.get_mut(..to_read).unwrap_or(&mut []);
                let n = read_chunk(buf)?;
                if n == 0 {
                    return Err(FacilitatorError::Protocol(
                        "facilitator truncated response body".to_owned(),
                    ));
                }
                if let Some(slice) = scratch.get(..n) {
                    rest.extend_from_slice(slice);
                }
            }
            Ok(rest)
        }
        RespFraming::Chunked => {
            let max_wire = MAX_FACILITATOR_BODY_BYTES.saturating_add(8192);
            loop {
                match decode_chunked_strict(&rest, MAX_FACILITATOR_BODY_BYTES) {
                    Ok(Some(decoded)) => return Ok(decoded),
                    Ok(None) => {
                        if rest.len() >= max_wire {
                            return Err(FacilitatorError::Protocol(
                                "facilitator chunked body exceeds limit".to_owned(),
                            ));
                        }
                        let n = read_chunk(&mut scratch)?;
                        if n == 0 {
                            return Err(FacilitatorError::Protocol(
                                "facilitator truncated chunked body".to_owned(),
                            ));
                        }
                        if rest.len().saturating_add(n) > max_wire {
                            return Err(FacilitatorError::Protocol(
                                "facilitator chunked body exceeds limit".to_owned(),
                            ));
                        }
                        if let Some(slice) = scratch.get(..n) {
                            rest.extend_from_slice(slice);
                        }
                    }
                    Err(e) => {
                        return Err(FacilitatorError::Protocol(format!(
                            "facilitator chunked body invalid: {e}"
                        )));
                    }
                }
            }
        }
        RespFraming::Eof => {
            if rest.len() > MAX_FACILITATOR_BODY_BYTES {
                return Err(FacilitatorError::Protocol(
                    "facilitator response body exceeds 64 KiB limit".to_owned(),
                ));
            }
            loop {
                let n = read_chunk(&mut scratch)?;
                if n == 0 {
                    return Ok(rest);
                }
                if rest.len().saturating_add(n) > MAX_FACILITATOR_BODY_BYTES {
                    return Err(FacilitatorError::Protocol(
                        "facilitator response body exceeds 64 KiB limit".to_owned(),
                    ));
                }
                if let Some(slice) = scratch.get(..n) {
                    rest.extend_from_slice(slice);
                }
            }
        }
    }
}

fn find_crlfcrlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn parse_response_head(head_bytes: &[u8]) -> Result<(u16, RespFraming), FacilitatorError> {
    let head = std::str::from_utf8(head_bytes).map_err(|_| {
        FacilitatorError::Protocol("facilitator response headers are not valid UTF-8".to_owned())
    })?;
    let mut lines = head.split("\r\n");
    let status_line = lines.next().ok_or_else(|| {
        FacilitatorError::Protocol("facilitator returned empty status line".to_owned())
    })?;
    let mut parts = status_line.splitn(3, ' ');
    let version = parts.next().unwrap_or("");
    let code_str = parts.next().unwrap_or("");
    if (version != "HTTP/1.1" && version != "HTTP/1.0")
        || code_str.len() != 3
        || !code_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(FacilitatorError::Protocol(
            "facilitator returned malformed HTTP status line".to_owned(),
        ));
    }
    let status: u16 = code_str.parse().map_err(|_| {
        FacilitatorError::Protocol("facilitator returned invalid HTTP status code".to_owned())
    })?;

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    for line in lines {
        let Some((name, val)) = line.split_once(':') else {
            return Err(FacilitatorError::Protocol(
                "facilitator returned malformed header line".to_owned(),
            ));
        };
        if name.is_empty()
            || !name.bytes().all(is_http_token_byte)
            || val.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
        {
            return Err(FacilitatorError::Protocol(
                "facilitator returned invalid header syntax".to_owned(),
            ));
        }
        let val = val.trim_matches([' ', '\t']);
        if name.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                return Err(FacilitatorError::Protocol(
                    "facilitator sent duplicate Content-Length".to_owned(),
                ));
            }
            if val.is_empty() || val.len() > 10 || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(FacilitatorError::Protocol(
                    "facilitator sent malformed Content-Length".to_owned(),
                ));
            }
            let len: usize = val.parse().map_err(|_| {
                FacilitatorError::Protocol("facilitator Content-Length overflow".to_owned())
            })?;
            if len > MAX_FACILITATOR_BODY_BYTES {
                return Err(FacilitatorError::Protocol(
                    "facilitator Content-Length exceeds 64 KiB limit".to_owned(),
                ));
            }
            content_length = Some(len);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            if chunked || !val.eq_ignore_ascii_case("chunked") {
                return Err(FacilitatorError::Protocol(
                    "facilitator sent unsupported Transfer-Encoding".to_owned(),
                ));
            }
            chunked = true;
        }
    }
    if chunked && content_length.is_some() {
        return Err(FacilitatorError::Protocol(
            "facilitator sent both Transfer-Encoding and Content-Length".to_owned(),
        ));
    }
    let framing = if chunked {
        RespFraming::Chunked
    } else if let Some(len) = content_length {
        RespFraming::ContentLength(len)
    } else {
        RespFraming::Eof
    };
    Ok((status, framing))
}

const fn is_http_token_byte(b: u8) -> bool {
    matches!(
        b,
        b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.' | b'^' | b'_'
            | b'`' | b'|' | b'~' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z'
    )
}

/// Strict bounded RFC 9112 chunked body decoder.
fn decode_chunked_strict(raw: &[u8], max_decoded: usize) -> Result<Option<Vec<u8>>, &'static str> {
    let mut out = Vec::new();
    let mut pos = 0_usize;
    loop {
        let rem = raw.get(pos..).unwrap_or(&[]);
        let Some(line_end) = rem.windows(2).position(|w| w == b"\r\n") else {
            return Ok(None);
        };
        let size_line = rem.get(..line_end).unwrap_or(&[]);
        if size_line
            .iter()
            .any(|&b| b == b'\r' || b == b'\n' || b == 0)
        {
            return Err("invalid byte in chunk size line");
        }
        let hex_part = match size_line.iter().position(|&b| b == b';') {
            Some(semi) => size_line.get(..semi).unwrap_or(&[]),
            None => size_line,
        };
        let hex_str = std::str::from_utf8(hex_part)
            .map_err(|_| "non-UTF-8 chunk size")?
            .trim_matches([' ', '\t']);
        if hex_str.is_empty()
            || hex_str.len() > 8
            || !hex_str.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err("malformed chunk size");
        }
        let chunk_len = usize::from_str_radix(hex_str, 16).map_err(|_| "chunk size overflow")?;
        pos = pos.saturating_add(line_end.saturating_add(2));
        if chunk_len == 0 {
            let tail = raw.get(pos..).unwrap_or(&[]);
            if tail.starts_with(b"\r\n") {
                if tail.len() > 2 {
                    return Err("trailing bytes after terminal chunk");
                }
                return Ok(Some(out));
            }
            let Some(end_trailers) = find_crlfcrlf(tail) else {
                return Ok(None);
            };
            if end_trailers.saturating_add(4) != tail.len() {
                return Err("trailing bytes after chunk trailers");
            }
            return Ok(Some(out));
        }
        if out.len().saturating_add(chunk_len) > max_decoded {
            return Err("decoded chunked body exceeds limit");
        }
        let data_end = pos.checked_add(chunk_len).ok_or("chunk offset overflow")?;
        let needed_end = data_end.checked_add(2).ok_or("chunk offset overflow")?;
        if raw.len() < needed_end {
            return Ok(None);
        }
        let data = raw.get(pos..data_end).ok_or("chunk bounds")?;
        if raw.get(data_end..needed_end) != Some(b"\r\n".as_slice()) {
            return Err("missing CRLF after chunk payload");
        }
        out.extend_from_slice(data);
        pos = needed_end;
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::arithmetic_side_effects,
    reason = "unit tests over local loopback mocks and protocol fixtures"
)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    const TEST_ASSET: &str = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913";
    const TEST_PAY_TO: &str = "0x1111111111111111111111111111111111111111";
    const TEST_PAYER: &str = "0x2222222222222222222222222222222222222222";
    const TEST_TX: &str = "0xabcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";

    fn nonce_hex(tag: u8) -> String {
        format!("0x{:02x}{}", tag, "00".repeat(31))
    }

    fn sample_cfg(addr: SocketAddr) -> X402Config {
        X402Config::new(
            addr,
            String::new(),
            "exact".to_owned(),
            "eip155:8453".to_owned(),
            TEST_ASSET.to_owned(),
            TEST_PAY_TO.to_owned(),
            1000,
            0,
            120,
            Duration::from_secs(2),
        )
        .with_settle_timeout(Duration::from_secs(3))
    }

    fn valid_payment_header(cfg: &X402Config, amount: u128, nonce: &str) -> String {
        let json = format!(
            "{{\"x402Version\":2,\"accepted\":{{\"scheme\":{},\"network\":{},\"amount\":\"{amount}\",\"asset\":{},\"payTo\":{},\"extra\":{{\"name\":{},\"version\":{}}}}},\"payload\":{{\"signature\":\"0xdeadbeef\",\"authorization\":{{\"from\":\"{TEST_PAYER}\",\"to\":{},\"value\":\"{amount}\",\"validAfter\":\"0\",\"validBefore\":\"9999999999\",\"nonce\":\"{nonce}\"}}}}}}",
            go_json::quote(&cfg.scheme, false),
            go_json::quote(&cfg.network, false),
            go_json::quote(&cfg.asset, false),
            go_json::quote(&cfg.pay_to, false),
            go_json::quote(&cfg.asset_name, false),
            go_json::quote(&cfg.asset_version, false),
            go_json::quote(&cfg.pay_to, false),
        );
        encode_base64(json.as_bytes())
    }

    #[test]
    fn facilitator_url_parser_enforces_strict_loopback_and_clean_paths() {
        let (addr, path) = parse_facilitator_url("http://127.0.0.1:4020").unwrap();
        assert_eq!(addr.to_string(), "127.0.0.1:4020");
        assert_eq!(path, "");

        let (addr_priv, _) = parse_facilitator_url("http://127.0.0.1:443").unwrap();
        assert_eq!(addr_priv.port(), 443);

        let (addr6, path6) = parse_facilitator_url("http://[::1]:4020/x402/v2/").unwrap();
        assert_eq!(addr6.to_string(), "[::1]:4020");
        assert_eq!(path6, "/x402/v2");

        for bad in [
            "https://127.0.0.1:4020",
            "http://localhost:4020",
            "http://192.168.1.10:4020",
            "http://127.0.0.2:4020",
            "http://0.0.0.0:4020",
            "http://127.0.0.1:0",
            "http://user:pass@127.0.0.1:4020",
            "http://127.0.0.1:4020/a/../b",
            "http://127.0.0.1:4020/x?foo=1",
            "http://127.0.0.1:4020/x#frag",
            "http://127.0.0.1:4020//double",
            "http://127.0.0.1:4020//",
        ] {
            assert!(
                parse_facilitator_url(bad).is_err(),
                "expected refusal for {bad:?}"
            );
        }
    }

    #[test]
    fn cli_builder_stays_off_by_default_validates_eip155_timeouts_and_redacts_secrets() {
        assert!(X402CliBuilder::default().build(None).unwrap().is_none());

        let mut b = X402CliBuilder::default();
        let mut vals = ["http://127.0.0.1:4020"].into_iter().map(str::to_owned);
        assert!(
            b.take_flag("--x402-facilitator", &mut || vals
                .next()
                .ok_or_else(|| "eof".to_owned()))
                .unwrap()
        );
        assert!(
            b.build(None).is_err(),
            "partial x402 flags must fail closed"
        );

        // Reject invalid chain IDs / non-EVM asset / non-EVM pay_to.
        for bad_net in ["base", "eip155:0", "eip155:08453", "eip155:abc"] {
            assert!(validate_eip155_network(bad_net).is_err(), "{bad_net}");
        }

        let mut b = X402CliBuilder::default();
        let pairs = [
            ("--x402-facilitator", "http://127.0.0.1:4020/portage"),
            ("--x402-network", "eip155:8453"),
            ("--x402-asset", TEST_ASSET),
            ("--x402-asset-name", "USD Coin"),
            ("--x402-asset-version", "2"),
            ("--x402-pay-to", TEST_PAY_TO),
            ("--x402-amount", "100"),
            ("--x402-amount-per-1k-tokens", "250"),
            ("--x402-timeout-s", "7"),
            ("--x402-settle-timeout-s", "45"),
            ("--x402-max-timeout-s", "150"),
        ];
        for (k, v) in pairs {
            let mut once = Some(v.to_owned());
            assert!(
                b.take_flag(k, &mut || once.take().ok_or_else(|| "eof".to_owned()))
                    .unwrap()
            );
        }
        let cfg = b.build(Some("0123456789abcdef")).unwrap().unwrap();
        assert_eq!(cfg.facilitator_base_path, "/portage");
        assert_eq!(cfg.asset_name, "USD Coin");
        assert_eq!(cfg.asset_version, "2");
        assert_eq!(cfg.facilitator_timeout, Duration::from_secs(7));
        assert_eq!(cfg.settle_timeout, Duration::from_secs(45));
        assert_eq!(cfg.max_timeout_seconds, 150);
        assert_eq!(cfg.required_amount(1).unwrap(), 101);
        assert_eq!(cfg.required_amount(1000).unwrap(), 350);
        assert_eq!(cfg.required_amount(1001).unwrap(), 351);
        assert!(!format!("{cfg:?}").contains("0123456789abcdef"));

        // Queue timeout budget validation fails closed when max_timeout_seconds is too short.
        // Need >= queue(60) + verify(7) + settle(45) + margin(10) = 122 <= 150 (ok).
        assert!(
            cfg.validate_with_queue_timeout(Duration::from_secs(60))
                .is_ok()
        );
        // queue(100) + 7 + 45 + 10 = 162 > 150 (refused).
        assert!(
            cfg.validate_with_queue_timeout(Duration::from_secs(100))
                .is_err()
        );
    }

    #[test]
    fn base64_is_canonical_and_rejects_malleable_trailing_bits() {
        for sample in [
            b"".as_slice(),
            b"f",
            b"fo",
            b"foo",
            b"foob",
            b"fooba",
            b"foobar",
        ] {
            let enc = encode_base64(sample);
            if sample.is_empty() {
                assert!(decode_base64_strict(&enc, 64).is_err());
            } else {
                assert_eq!(decode_base64_strict(&enc, 64).unwrap(), sample);
            }
        }
        assert_eq!(decode_base64_strict("Zg==", 64).unwrap(), b"f");
        assert!(decode_base64_strict("Zh==", 64).is_err());
        assert!(decode_base64_strict("Zm8=", 64).is_ok());
        assert!(decode_base64_strict("Zm9=", 64).is_err());
        assert!(decode_base64_strict("Zg", 64).is_err());
        assert!(decode_base64_strict(" Zg==", 64).is_err());
    }

    #[test]
    fn strict_json_enforces_exact_depth_8_and_escaped_duplicate_keys() {
        // Depth 8: root(1)->a(2)->b(3)->c(4)->d(5)->e(6)->f(7)->leaf(8) -> OK.
        let depth8 = br#"{"a":{"b":{"c":{"d":{"e":{"f":{"g":1}}}}}}}"#;
        assert!(parse_strict_json_object(depth8, 64, MAX_PAYMENT_JSON_DEPTH).is_ok());

        // Depth 9: one more nesting -> rejected.
        let depth9 = br#"{"a":{"b":{"c":{"d":{"e":{"f":{"g":{"h":1}}}}}}}}"#;
        assert!(parse_strict_json_object(depth9, 64, MAX_PAYMENT_JSON_DEPTH).is_err());

        // Escaped duplicate key (`\u0061mount` == `amount`) -> rejected.
        let esc_dup = br#"{"amount":"1000","\u0061mount":"1"}"#;
        assert!(parse_strict_json_object(esc_dup, 64, MAX_PAYMENT_JSON_DEPTH).is_err());
    }

    #[test]
    fn payment_signature_enforces_mandatory_extra_domain_smart_wallet_sigs_and_window() {
        let cfg = sample_cfg("127.0.0.1:4020".parse().unwrap());
        let n1 = nonce_hex(0x42);

        // Missing `extra`, wrong types, missing subfields, mismatches, and unexpected fields
        // in `accepted.extra` must all fail closed.
        for bad_extra in [
            String::new(),
            r#","extra":null"#.to_owned(),
            r#","extra":[]"#.to_owned(),
            r#","extra":{}"#.to_owned(),
            r#","extra":{"name":"USD Coin"}"#.to_owned(),
            r#","extra":{"version":"2"}"#.to_owned(),
            r#","extra":{"name":123,"version":"2"}"#.to_owned(),
            r#","extra":{"name":"USD Coin","version":2}"#.to_owned(),
            r#","extra":{"name":"Other Coin","version":"2"}"#.to_owned(),
            r#","extra":{"name":"USD Coin","version":"1"}"#.to_owned(),
            r#","extra":{"name":"USD Coin","version":"2","rogue":"x"}"#.to_owned(),
        ] {
            let j = format!(
                "{{\"x402Version\":2,\"accepted\":{{\"scheme\":\"exact\",\"network\":\"eip155:8453\",\"amount\":\"1000\",\"asset\":\"{TEST_ASSET}\",\"payTo\":\"{TEST_PAY_TO}\"{bad_extra}}},\"payload\":{{\"signature\":\"0xdeadbeef\",\"authorization\":{{\"from\":\"{TEST_PAYER}\",\"to\":\"{TEST_PAY_TO}\",\"value\":\"1000\",\"validAfter\":\"0\",\"validBefore\":\"9999999999\",\"nonce\":\"{n1}\"}}}}}}",
            );
            assert!(
                parse_payment_signature(&encode_base64(j.as_bytes()), &cfg, 1000).is_err(),
                "expected refusal for extra={bad_extra:?}"
            );
        }

        // Duplicate key differential attack (including unicode-escaped key) refused.
        let dup_json = format!(
            "{{\"x402Version\":2,\"accepted\":{{\"scheme\":\"exact\",\"network\":\"eip155:8453\",\"amount\":\"1000\",\"\\u0061mount\":\"1\",\"asset\":\"{TEST_ASSET}\",\"payTo\":\"{TEST_PAY_TO}\",\"extra\":{{\"name\":\"USD Coin\",\"version\":\"2\"}}}},\"payload\":{{\"signature\":\"0xdeadbeef\",\"authorization\":{{\"from\":\"{TEST_PAYER}\",\"to\":\"{TEST_PAY_TO}\",\"value\":\"1000\",\"validAfter\":\"0\",\"validBefore\":\"9999999999\",\"nonce\":\"{n1}\"}}}}}}",
        );
        assert!(parse_payment_signature(&encode_base64(dup_json.as_bytes()), &cfg, 1000).is_err());

        // Permit2 / approval / prepaid extensions refused.
        let permit2_json = format!(
            "{{\"x402Version\":2,\"accepted\":{{\"scheme\":\"exact\",\"network\":\"eip155:8453\",\"amount\":\"1000\",\"asset\":\"{TEST_ASSET}\",\"payTo\":\"{TEST_PAY_TO}\",\"extra\":{{\"name\":\"USD Coin\",\"version\":\"2\"}}}},\"payload\":{{\"signature\":\"0xdeadbeef\",\"permit2\":{{}},\"authorization\":{{\"from\":\"{TEST_PAYER}\",\"to\":\"{TEST_PAY_TO}\",\"value\":\"1000\",\"validAfter\":\"0\",\"validBefore\":\"9999999999\",\"nonce\":\"{n1}\"}}}}}}",
        );
        assert!(
            parse_payment_signature(&encode_base64(permit2_json.as_bytes()), &cfg, 1000).is_err()
        );

        // Wrong exact amount rejected.
        let wrong_amt = valid_payment_header(&cfg, 999, &n1);
        assert!(parse_payment_signature(&wrong_amt, &cfg, 1000).is_err());

        // Reordered keys + whitespace + identical commercial terms produce matching auth_claim_key,
        // and changing signature bytes while reusing (network, asset, payer, nonce) STILL collides!
        let h1 = valid_payment_header(&cfg, 1000, &n1);
        let reordered_json = format!(
            "  {{ \"extraJunk\": 123, \"payload\": {{ \"authorization\": {{ \"nonce\": \"0x{}\", \"validBefore\": \"9999999999\", \"validAfter\": \"0\", \"value\": \"1000\", \"to\": \"0x{}\", \"from\": \"0x{}\" }}, \"signature\": \"0xdeadbeef\" }}, \"accepted\": {{ \"extra\": {{ \"version\": \"2\", \"name\": \"USD Coin\" }}, \"payTo\": \"{TEST_PAY_TO}\", \"asset\": \"{TEST_ASSET}\", \"amount\": \"1000\", \"network\": \"eip155:8453\", \"scheme\": \"exact\" }}, \"x402Version\": 2 }} ",
            n1[2..].to_ascii_uppercase(),
            TEST_PAY_TO[2..].to_ascii_uppercase(),
            TEST_PAYER[2..].to_ascii_uppercase(),
        );
        let p1 = parse_payment_signature(&h1, &cfg, 1000).unwrap();
        let p2 =
            parse_payment_signature(&encode_base64(reordered_json.as_bytes()), &cfg, 1000).unwrap();
        assert_eq!(p1.auth_claim_key, p2.auth_claim_key);
        assert!(!format!("{p1:?}").contains("0xdeadbeef"));

        // Different signature bytes with same (network, asset, payer, nonce) -> same auth_claim_key!
        let malleated_sig = format!(
            "{{\"x402Version\":2,\"accepted\":{{\"scheme\":\"exact\",\"network\":\"eip155:8453\",\"amount\":\"1000\",\"asset\":\"{TEST_ASSET}\",\"payTo\":\"{TEST_PAY_TO}\",\"extra\":{{\"name\":\"USD Coin\",\"version\":\"2\"}}}},\"payload\":{{\"signature\":\"0xcafebabe\",\"authorization\":{{\"from\":\"{TEST_PAYER}\",\"to\":\"{TEST_PAY_TO}\",\"value\":\"1000\",\"validAfter\":\"0\",\"validBefore\":\"9999999999\",\"nonce\":\"{n1}\"}}}}}}",
        );
        let p3 =
            parse_payment_signature(&encode_base64(malleated_sig.as_bytes()), &cfg, 1000).unwrap();
        assert_ne!(p1.payload_digest, p3.payload_digest);
        assert_eq!(p1.auth_claim_key, p3.auth_claim_key);

        // Smart-wallet ERC-6492 / EIP-1271 signature > 512 hex chars (e.g. 1024 hex chars) accepted;
        // > MAX_SIGNATURE_HEX_LEN rejected.
        let long_sig_ok = format!("0x{}", "ab".repeat(512));
        let sw_json = format!(
            "{{\"x402Version\":2,\"accepted\":{{\"scheme\":\"exact\",\"network\":\"eip155:8453\",\"amount\":\"1000\",\"asset\":\"{TEST_ASSET}\",\"payTo\":\"{TEST_PAY_TO}\",\"extra\":{{\"name\":\"USD Coin\",\"version\":\"2\"}}}},\"payload\":{{\"signature\":\"{long_sig_ok}\",\"authorization\":{{\"from\":\"{TEST_PAYER}\",\"to\":\"{TEST_PAY_TO}\",\"value\":\"1000\",\"validAfter\":\"100\",\"validBefore\":\"200\",\"nonce\":\"{n1}\"}}}}}}",
        );
        let p_sw = parse_payment_signature(&encode_base64(sw_json.as_bytes()), &cfg, 1000).unwrap();
        assert!(p_sw.check_validity_window(99, 10).is_err()); // not yet valid
        assert!(p_sw.check_validity_window(100, 100).is_ok()); // exact boundary
        assert!(p_sw.check_validity_window(100, 101).is_err()); // expires too soon

        let too_long_sig = format!("0x{}", "ab".repeat((MAX_SIGNATURE_HEX_LEN >> 1) + 1));
        let sw_bad = format!(
            "{{\"x402Version\":2,\"accepted\":{{\"scheme\":\"exact\",\"network\":\"eip155:8453\",\"amount\":\"1000\",\"asset\":\"{TEST_ASSET}\",\"payTo\":\"{TEST_PAY_TO}\",\"extra\":{{\"name\":\"USD Coin\",\"version\":\"2\"}}}},\"payload\":{{\"signature\":\"{too_long_sig}\",\"authorization\":{{\"from\":\"{TEST_PAYER}\",\"to\":\"{TEST_PAY_TO}\",\"value\":\"1000\",\"validAfter\":\"0\",\"validBefore\":\"9999999999\",\"nonce\":\"{n1}\"}}}}}}",
        );
        assert!(parse_payment_signature(&encode_base64(sw_bad.as_bytes()), &cfg, 1000).is_err());
    }

    #[test]
    fn ledger_enforces_strict_bounds_protects_ambiguous_and_blocks_probe_eviction() {
        let ledger = Arc::new(PaymentLedger::new());
        let p1 = [1_u8; 32];
        let a1 = [11_u8; 32];
        let p2 = [2_u8; 32];
        let p3 = [3_u8; 32];
        let a3 = [13_u8; 32];

        {
            let r1 = ledger.try_reserve(p1, a1).unwrap();
            assert_eq!(
                ledger.try_reserve(p2, a1).unwrap_err(),
                ReserveError::Duplicate(
                    "payment authorization or nonce has already been used or is in flight"
                )
            );
            drop(r1);
        }
        // Mark an Ambiguous entry early — it must survive Settled evictions!
        ledger.try_reserve(p1, a1).unwrap().mark_ambiguous();
        assert!(matches!(
            ledger.try_reserve(p2, a1),
            Err(ReserveError::Duplicate(_))
        ));

        // Active InFlight reservation survives full terminal wrap.
        let _r3_live = ledger.try_reserve(p3, a3).unwrap();
        for i in 0..(LEDGER_MAX_ENTRIES + 32) {
            let mut dp = [0_u8; 32];
            let mut da = [0xFF_u8; 32];
            dp[..8].copy_from_slice(&(i as u64 + 10).to_le_bytes());
            da[..8].copy_from_slice(&(i as u64 + 10).to_le_bytes());
            ledger.try_reserve(dp, da).unwrap().mark_settled();
        }
        // InFlight still blocked AND Ambiguous (p1, a1) survived because Settled entries evicted first!
        assert!(matches!(
            ledger.try_reserve(p3, [0x99; 32]),
            Err(ReserveError::Duplicate(_))
        ));
        assert!(matches!(
            ledger.try_reserve([0x88; 32], a3),
            Err(ReserveError::Duplicate(_))
        ));
        assert!(matches!(
            ledger.try_reserve(p1, [0x77; 32]),
            Err(ReserveError::Duplicate(_))
        ));

        // Verify strict hard cap on terminal entries and that rejected/released InFlight probes
        // NEVER evict terminal entries.
        let g = lock_ledger(&ledger.inner);
        assert!(g.terminal.len() <= LEDGER_MAX_ENTRIES * 2);
        drop(g);

        // Exhaust InFlight capacity strictly at LEDGER_MAX_INFLIGHT (1 already held by `_r3_live`).
        let mut held = Vec::new();
        for i in 0..(LEDGER_MAX_INFLIGHT - 1) {
            let mut dp = [0x50_u8; 32];
            let mut da = [0x60_u8; 32];
            dp[..8].copy_from_slice(&(i as u64).to_le_bytes());
            da[..8].copy_from_slice(&(i as u64).to_le_bytes());
            held.push(ledger.try_reserve(dp, da).unwrap());
        }
        assert_eq!(
            ledger.try_reserve([0xAA; 32], [0xBB; 32]).unwrap_err(),
            ReserveError::CapacityExceeded
        );
        drop(held);
        // Dropping probes did not evict Ambiguous (p1, a1).
        assert!(matches!(
            ledger.try_reserve([0x66; 32], a1),
            Err(ReserveError::Duplicate(_))
        ));
    }

    #[test]
    fn http_response_parser_supports_chunked_trailers_and_refuses_smuggling() {
        assert_eq!(
            decode_chunked_strict(b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n", 1024).unwrap(),
            Some(b"hello world".to_vec())
        );
        assert_eq!(
            decode_chunked_strict(b"5\r\nhello\r\n0\r\nX-Trailer: ok\r\n\r\n", 1024).unwrap(),
            Some(b"hello".to_vec())
        );
        assert!(
            parse_response_head(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 5"
            )
            .is_err()
        );
        assert!(decode_chunked_strict(b"0\r\n\r\nextra", 1024).is_err());
        assert!(decode_chunked_strict(b"0\r\nX-T: 1\r\n\r\nextra", 1024).is_err());
    }

    #[test]
    fn facilitator_reader_preserves_coalesced_and_fragmented_bodies_near_16k_header_limit() {
        let receipt_body = format!(
            r#"{{"success":true,"transaction":"{TEST_TX}","network":"eip155:8453","payer":"{TEST_PAYER}"}}"#
        );

        // Test all 3 framing modes (Content-Length, Chunked+trailer, EOF) with:
        // (a) coalesced large header (~16,320 B) + body in single write, and
        // (b) 1-byte fragmented delivery across the header/body boundary.
        let modes = ["cl", "chunked", "eof"];
        for &mode in &modes {
            for &fragment_1b in &[false, true] {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let addr = listener.local_addr().unwrap();
                let cfg = sample_cfg(addr);
                let hdr = valid_payment_header(&cfg, 1000, &nonce_hex(7));
                let parsed = parse_payment_signature(&hdr, &cfg, 1000).unwrap();
                let body_clone = receipt_body.clone();

                let srv = thread::spawn(move || {
                    let (mut s, _) = listener.accept().unwrap();
                    let mut req_buf = [0_u8; 4096];
                    let _ = s.read(&mut req_buf).unwrap();

                    let mut head = String::from(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n",
                    );
                    match mode {
                        "cl" => {
                            let _ = write!(head, "Content-Length: {}\r\n", body_clone.len());
                        }
                        "chunked" => head.push_str("Transfer-Encoding: chunked\r\n"),
                        _ => {}
                    }
                    // Pad header close to 16,320 bytes so a 4,096-byte read crosses the 16 KiB mark
                    // while coalescing `\r\n\r\n` and the full JSON body.
                    let pad_prefix = "X-Pad: ";
                    let pad_len = 16_320_usize.saturating_sub(head.len() + pad_prefix.len());
                    head.push_str(pad_prefix);
                    for _ in 0..pad_len {
                        head.push('a');
                    }
                    assert!(head.len() <= MAX_FACILITATOR_HEAD_BYTES);
                    head.push_str("\r\n\r\n");

                    let mut resp = head.into_bytes();
                    match mode {
                        "cl" | "eof" => resp.extend_from_slice(body_clone.as_bytes()),
                        "chunked" => {
                            let chunk = format!(
                                "{:x}\r\n{body_clone}\r\n0\r\nX-Check: 1\r\n\r\n",
                                body_clone.len()
                            );
                            resp.extend_from_slice(chunk.as_bytes());
                        }
                        _ => unreachable!(),
                    }
                    if fragment_1b {
                        // Fragment the critical boundary region (last 20 header bytes + full body)
                        // 1 byte at a time after sending the bulk padding.
                        let split = resp.len().saturating_sub(body_clone.len() + 64);
                        s.write_all(&resp[..split]).unwrap();
                        s.flush().unwrap();
                        for b in &resp[split..] {
                            s.write_all(&[*b]).unwrap();
                        }
                    } else {
                        s.write_all(&resp).unwrap();
                    }
                    let _ = s.shutdown(std::net::Shutdown::Write);
                });

                let SettleOutcome::Settled(receipt) =
                    settle_with_facilitator(&cfg, &parsed, &|| false, &|| false).unwrap()
                else {
                    panic!("expected Settled for mode={mode} fragment={fragment_1b}");
                };
                assert_eq!(receipt.transaction, TEST_TX);
                assert_eq!(receipt.payer.as_deref(), Some(TEST_PAYER));
                srv.join().unwrap();
            }
        }

        // Oversized header (16,385 bytes before `\r\n\r\n`) must fail closed.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let cfg = sample_cfg(addr);
        let parsed =
            parse_payment_signature(&valid_payment_header(&cfg, 1000, &nonce_hex(8)), &cfg, 1000)
                .unwrap();
        let srv = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = [0_u8; 4096];
            let _ = s.read(&mut buf);
            let mut resp = String::from("HTTP/1.1 200 OK\r\nX-Big: ");
            while resp.len() < MAX_FACILITATOR_HEAD_BYTES + 1 {
                resp.push('z');
            }
            resp.push_str("\r\n\r\n{\"isValid\":true}");
            let _ = s.write_all(resp.as_bytes());
        });
        assert!(matches!(
            verify_with_facilitator(&cfg, &parsed, &|| false, &|| false),
            Err(FacilitatorError::Protocol(_))
        ));
        srv.join().unwrap();
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "multi-scenario mock facilitator roundtrip covering 4xx, payer checks, shutdown drain, and deadline"
    )]
    fn facilitator_handles_4xx_rejections_payer_mismatch_deadlines_and_cancel_boundaries() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let cfg = sample_cfg(addr)
            .with_facilitator_token(Some("secret-token-123456".to_owned()))
            .unwrap();
        let hdr = valid_payment_header(&cfg, 1000, &nonce_hex(1));
        let parsed = parse_payment_signature(&hdr, &cfg, 1000).unwrap();

        // 1. Pre-transmit cancellation (client gone before settle) -> (ClientDisconnected, sent=false)
        //    without ever connecting or sending bytes!
        let err_pre = settle_with_facilitator(&cfg, &parsed, &|| false, &|| true).unwrap_err();
        assert_eq!(err_pre, (FacilitatorError::ClientDisconnected, false));

        // 2. Roundtrip covering:
        //    - HTTP 200 chunked /verify -> Valid
        //    - HTTP 400 structured {"isValid":false} /verify -> Invalid (not Protocol!)
        //    - HTTP 400 structured {"success":false} /settle -> Rejected (not Ambiguous!)
        //    - HTTP 200 /settle with wrong payer -> Protocol error
        //    - HTTP 200 /settle that finishes even when shutdown flips AFTER request is received!
        let shut_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let shut_srv = Arc::clone(&shut_flag);
        let srv = thread::spawn(move || {
            for i in 0..5 {
                let (mut s, _) = listener.accept().unwrap();
                let mut buf = [0_u8; 4096];
                let n = s.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(req.contains("Authorization: Bearer secret-token-123456\r\n"));
                let resp = match i {
                    0 => {
                        let body = r#"{"isValid":true}"#;
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{body}\r\n0\r\n\r\n",
                            body.len()
                        )
                    }
                    1 => {
                        let body = r#"{"isValid":false,"invalidReason":"secret_internal_detail"}"#;
                        format!(
                            "HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    }
                    2 => {
                        let body = r#"{"success":false,"errorReason":"secret_settle_detail"}"#;
                        format!(
                            "HTTP/1.1 422 Unprocessable Entity\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    }
                    3 => {
                        let wrong_payer = "0x3333333333333333333333333333333333333333";
                        let body = format!(
                            r#"{{"success":true,"transaction":"{TEST_TX}","network":"eip155:8453","payer":"{wrong_payer}"}}"#
                        );
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    }
                    4 => {
                        // Signal shutdown AFTER the settle request has already arrived on the server:
                        // the client must wait out the live settlement rather than abandoning it.
                        shut_srv.store(true, Ordering::Release);
                        thread::sleep(Duration::from_millis(80));
                        let body = format!(
                            r#"{{"success":true,"transaction":"{TEST_TX}","network":"eip155:8453","payer":"{TEST_PAYER}"}}"#
                        );
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    }
                    _ => unreachable!(),
                };
                s.write_all(resp.as_bytes()).unwrap();
            }
        });

        assert_eq!(
            verify_with_facilitator(&cfg, &parsed, &|| false, &|| false).unwrap(),
            VerifyOutcome::Valid
        );
        assert_eq!(
            verify_with_facilitator(&cfg, &parsed, &|| false, &|| false).unwrap(),
            VerifyOutcome::Invalid
        );
        assert_eq!(
            settle_with_facilitator(&cfg, &parsed, &|| false, &|| false).unwrap(),
            SettleOutcome::Rejected
        );
        assert!(matches!(
            settle_with_facilitator(&cfg, &parsed, &|| false, &|| false),
            Err((FacilitatorError::Protocol(_), true))
        ));
        let SettleOutcome::Settled(receipt) = settle_with_facilitator(
            &cfg,
            &parsed,
            &|| shut_flag.load(Ordering::Acquire),
            &|| false,
        )
        .unwrap() else {
            panic!("post-transmit shutdown must still finish live settlement");
        };
        assert_eq!(receipt.transaction, TEST_TX);
        assert_eq!(receipt.network, "eip155:8453");
        assert_eq!(receipt.payer.as_deref(), Some(TEST_PAYER));
        let b64 = receipt
            .response_header_line
            .trim_start_matches("PAYMENT-RESPONSE: ")
            .trim_end_matches("\r\n");
        let decoded = String::from_utf8(decode_base64_strict(b64, 4096).unwrap()).unwrap();
        assert!(decoded.contains("\"success\":true"));
        assert!(decoded.contains(TEST_TX));
        srv.join().unwrap();

        // 3. Hard wall-clock deadline expiry returns Transport timeout with sent=true on settle.
        let slow_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let slow_addr = slow_listener.local_addr().unwrap();
        let slow_cfg = sample_cfg(slow_addr).with_settle_timeout(Duration::from_secs(1));
        let slow_srv = thread::spawn(move || {
            let (mut s, _) = slow_listener.accept().unwrap();
            let mut buf = [0_u8; 4096];
            let _ = s.read(&mut buf);
            thread::sleep(Duration::from_millis(1300));
        });
        let t0 = Instant::now();
        let res = settle_with_facilitator(&slow_cfg, &parsed, &|| false, &|| false);
        assert!(matches!(res, Err((FacilitatorError::Transport(_), true))));
        assert!(t0.elapsed() >= Duration::from_millis(900));
        slow_srv.join().unwrap();

        // 4. `success: false` carrying a non-empty `transaction` hash fails closed as
        //    Protocol (Ambiguous) rather than releasing the reservation cleanly.
        let ambig_body = format!(r#"{{"success":false,"transaction":"{TEST_TX}"}}"#);
        assert!(matches!(
            parse_settle_response(&cfg, TEST_PAYER, 200, ambig_body.as_bytes()),
            Err(FacilitatorError::Protocol(_))
        ));
        // Empty or null `transaction` on `success: false` remains a clean Rejected.
        assert_eq!(
            parse_settle_response(
                &cfg,
                TEST_PAYER,
                200,
                br#"{"success":false,"transaction":""}"#,
            )
            .unwrap(),
            SettleOutcome::Rejected
        );
    }

    #[test]
    fn scripted_read_schedule_reproduces_exact_16320_plus_coalesced_body_across_all_framings() {
        let receipt_body = format!(
            r#"{{"success":true,"transaction":"{TEST_TX}","network":"eip155:8453","payer":"{TEST_PAYER}"}}"#
        );
        for mode in ["cl", "chunked", "eof"] {
            let mut head = String::from(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n",
            );
            match mode {
                "cl" => {
                    let _ = write!(head, "Content-Length: {}\r\n", receipt_body.len());
                }
                "chunked" => head.push_str("Transfer-Encoding: chunked\r\n"),
                _ => {}
            }
            // Build an exact 16,384-byte head (`MAX_FACILITATOR_HEAD_BYTES`) so that:
            //   - 4 reads of 4,080 bytes deliver exactly 16,320 header bytes, and
            //   - Read 5 delivers the remaining 64 header bytes + `\r\n\r\n` (4 bytes)
            //     + the entire body in ONE single read crossing the 16 KiB boundary!
            let pad_prefix = "X-Pad: ";
            let pad_len = MAX_FACILITATOR_HEAD_BYTES - head.len() - pad_prefix.len();
            head.push_str(pad_prefix);
            for _ in 0..pad_len {
                head.push('a');
            }
            assert_eq!(head.len(), MAX_FACILITATOR_HEAD_BYTES);
            head.push_str("\r\n\r\n");

            let mut wire = head.into_bytes();
            match mode {
                "cl" | "eof" => wire.extend_from_slice(receipt_body.as_bytes()),
                "chunked" => {
                    let c = format!(
                        "{:x}\r\n{receipt_body}\r\n0\r\nX-Trailer: 1\r\n\r\n",
                        receipt_body.len()
                    );
                    wire.extend_from_slice(c.as_bytes());
                }
                _ => unreachable!(),
            }
            let schedule: &[usize] = &[4080, 4080, 4080, 4080, wire.len() - 16_320];
            let mut off = 0_usize;
            let mut step = 0_usize;
            let (status, got_body) = read_http_response_with(|dst| {
                if off >= wire.len() {
                    return Ok(0);
                }
                let want = schedule
                    .get(step)
                    .copied()
                    .unwrap_or(wire.len() - off)
                    .min(dst.len())
                    .min(wire.len() - off);
                dst[..want].copy_from_slice(&wire[off..off + want]);
                off += want;
                step += 1;
                Ok(want)
            })
            .unwrap();
            assert_eq!(status, 200, "mode={mode}");
            assert_eq!(got_body, receipt_body.as_bytes(), "mode={mode}");
        }

        // Exact 16,385-byte head + `\r\n\r\n` + body in a single crossing read must be refused.
        let mut over = String::from("HTTP/1.1 200 OK\r\nX-Pad: ");
        while over.len() < MAX_FACILITATOR_HEAD_BYTES + 1 {
            over.push('z');
        }
        over.push_str("\r\n\r\n{\"isValid\":true}");
        let over_bytes = over.into_bytes();
        let mut off = 0_usize;
        let err = read_http_response_with(|dst| {
            if off >= over_bytes.len() {
                return Ok(0);
            }
            let want = 4080_usize.min(dst.len()).min(over_bytes.len() - off);
            dst[..want].copy_from_slice(&over_bytes[off..off + want]);
            off += want;
            Ok(want)
        })
        .unwrap_err();
        assert!(matches!(err, FacilitatorError::Protocol(_)));
    }
}
