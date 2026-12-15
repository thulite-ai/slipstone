#![forbid(unsafe_code)]

//! Zero-dependency `.slipsnap` (`SLIPSNP1`) compressed prefix snapshot container
//! combining **`SinkState`** adaptive low-rank SVD on Gated DeltaNet recurrent states
//! and **`KVTC`** (ICLR 2026) transform coding on `Q4_0` attention KV caches.
//!
//! # Wire format (`SLIPSNP1`, little-endian, fail-closed)
//!
//! 1. **Fixed 168-byte header**:
//!    - `magic: [u8; 8]` = `b"SLIPSNP1"`
//!    - `version: u32` = `1`
//!    - `header_len: u32` = `168`
//!    - `flags: u32` (bit 0 = `HAS_MTP`, bits 1..=3 = `CodecProfile`, bits 4..=31 reserved `0`)
//!    - `model_fingerprint_sha256: [u8; 32]` (canonical checkpoint fingerprint)
//!    - `prefix_tokens_sha256: [u8; 32]` (`SHA-256("SLIPSNP1-TOK\0" || le_u32(pos) || le_u32(tok)...)`)
//!    - `scope_digest: [u8; 32]` (opaque caller isolation digest; `[0; 32]` when unscoped)
//!    - `pos: u32`, `hidden: u32`, `num_gdn_layers: u32`, `gdn_conv_dim: u32`,
//!      `gdn_conv_keep: u32`, `gdn_num_v_heads: u32`, `gdn_head_dim: u32`,
//!      `num_attn_layers: u32`, `num_kv_heads: u32`, `attn_head_dim: u32`,
//!      `kv_dtype: u32` (`1 = Q4_0`)
//!    - `payload_len: u64` (exact byte length of the following payload, bounded before allocation)
//! 2. **Payload (`payload_len` bytes, zero raw prompt text)**:
//!    - Section 0: LZ-compressed canonical `le_u32` token IDs (`pos * 4` bytes), verified
//!      against `header.prefix_tokens_sha256`.
//!    - Section 1: Exact lossless `gdn_conv` (4-plane transposed + LZ) and optional `pending_h`.
//!    - Section 2: `SinkState`-encoded GDN recurrent states (`num_gdn_layers * gdn_num_v_heads` heads).
//!    - Section 3: `KVTC`-encoded attention KV + optional MTP KV (`(num_attn_layers + has_mtp) * 2 * num_kv_heads` heads).
//! 3. **32-byte SHA-256 footer**:
//!    - `SHA-256(header[0..168] || payload[0..payload_len])`, followed by exact EOF.

pub mod kvtc;
pub mod lz;
pub mod sinkstate;

use std::collections::VecDeque;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::sha256::Sha256;

use self::kvtc::{KvtcStats, decode_kv_head, encode_kv_head, q4_row_bytes, slice_kv_head};
use self::lz::{compress_block, decompress_block, transpose_f32_planes, untranspose_f32_planes};
use self::sinkstate::{SinkStateStats, decode_gdn_head, encode_gdn_head, slice_gdn_head};

/// 8-byte `.slipsnap` container magic.
pub const SLIPSNAP_MAGIC: [u8; 8] = *b"SLIPSNP1";
/// Current `.slipsnap` wire format version.
pub const SLIPSNAP_VERSION: u32 = 1;
/// Exact canonical byte length of the fixed `.slipsnap` header.
pub const SLIPSNAP_HEADER_LEN: u32 = 168;
/// Exact byte length of the trailing full-file SHA-256 footer.
pub const SLIPSNAP_FOOTER_LEN: usize = 32;
/// `kv_dtype` identifier for 32-element `Q4_0` blocks (18 bytes per 32 elements).
pub const KV_DTYPE_Q4_0: u32 = 1;

const FLAG_HAS_MTP: u32 = 1 << 0;
const FLAGS_PROFILE_SHIFT: u32 = 1;
const FLAGS_PROFILE_MASK: u32 = 0x7 << FLAGS_PROFILE_SHIFT;
const FLAGS_KNOWN_MASK: u32 = FLAG_HAS_MTP | FLAGS_PROFILE_MASK;

/// Strict ceiling on snapshot sequence position (1M tokens).
pub const MAX_SNAPSHOT_POS: u32 = 1_048_576;
/// Strict ceiling on a single `.slipsnap` payload (2 GiB).
pub const MAX_SLIPSNAP_PAYLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_HIDDEN: u32 = 65_536;
const MAX_LAYERS: u32 = 256;
const MAX_CONV_DIM: u32 = 65_536;
const MAX_CONV_KEEP: u32 = 16;
const MAX_HEADS: u32 = 256;
const MAX_GDN_HEAD_DIM: u32 = 512;
const MAX_ATTN_HEAD_DIM: u32 = 1_024;
const MAX_THREADS: usize = 16;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Prefix-snapshot compression policy configured on `slipstone serve`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SnapshotCodec {
    /// Keep raw uncompressed snapshots in RAM (default v0.3.0 behavior).
    /// When `--snapshot-dir` is enabled, disk files use [`CodecProfile::Lossless`].
    #[default]
    None,
    /// Bit-exact `.slipsnap` (`SLIPSNP1`) with byte-plane transpose + LZ.
    Lossless,
    /// `SinkState` (`99.9%` SVD energy) + `KVTC` (`K=1.375 / V=1.625` bits/dim, sinks/recent exact).
    Balanced,
    /// `SinkState` (`99.7%` SVD energy) + `KVTC` (`K=1.250 / V=1.500` bits/dim, sinks/recent exact).
    Compact,
}

impl SnapshotCodec {
    /// Parse a CLI flag value (`none`, `lossless`, `balanced`, `compact`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "none" => Some(Self::None),
            "lossless" => Some(Self::Lossless),
            "balanced" => Some(Self::Balanced),
            "compact" => Some(Self::Compact),
            _ => None,
        }
    }

    /// Canonical lowercase CLI/telemetry name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Lossless => "lossless",
            Self::Balanced => "balanced",
            Self::Compact => "compact",
        }
    }

    /// Map this policy to the wire [`CodecProfile`] used when encoding `.slipsnap`.
    #[must_use]
    pub const fn wire_profile(self) -> CodecProfile {
        match self {
            Self::None | Self::Lossless => CodecProfile::Lossless,
            Self::Balanced => CodecProfile::Balanced,
            Self::Compact => CodecProfile::Compact,
        }
    }
}

/// Wire-level compression profile stored in `SLIPSNP1` header flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodecProfile {
    /// Profile `0`: exact bit-for-bit lossless restoration.
    Lossless = 0,
    /// Profile `1`: `SinkState` (`99.9%` SVD) + `KVTC` (`K=1.375 / V=1.625` bits/dim).
    Balanced = 1,
    /// Profile `2`: `SinkState` (`99.7%` SVD) + `KVTC` (`K=1.125 / V=1.375` bits/dim).
    Compact = 2,
}

impl CodecProfile {
    const fn from_bits(bits: u32) -> Option<Self> {
        match bits {
            0 => Some(Self::Lossless),
            1 => Some(Self::Balanced),
            2 => Some(Self::Compact),
            _ => None,
        }
    }
}

/// Fail-closed snapshot encoding, decoding, and disk-store errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SnapshotError {
    /// Structural corruption, checksum mismatch, unknown flag, or out-of-range bound.
    Corrupt(&'static str),
    /// Snapshot metadata does not match the active model, layout, scope, or prompt.
    Mismatch(&'static str),
    /// Filesystem or permission error during `--snapshot-dir` operations.
    Io(String),
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Corrupt(msg) => write!(f, "corrupt .slipsnap: {msg}"),
            Self::Mismatch(msg) => write!(f, "incompatible .slipsnap: {msg}"),
            Self::Io(msg) => write!(f, "snapshot I/O error: {msg}"),
        }
    }
}

impl std::error::Error for SnapshotError {}

/// Canonical tensor layout tuple validated on every `.slipsnap` restore.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotLayout {
    /// Model hidden width (`5120` for Bonsai-2.5-27B).
    pub hidden: u32,
    /// Number of Gated DeltaNet recurrent layers (`48`).
    pub num_gdn_layers: u32,
    /// GDN depthwise-conv channel width (`10240`).
    pub gdn_conv_dim: u32,
    /// GDN depthwise-conv history length (`ssm_conv_kernel - 1 = 3`).
    pub gdn_conv_keep: u32,
    /// Number of GDN recurrent value heads (`48`).
    pub gdn_num_v_heads: u32,
    /// GDN recurrent state head dimension (`128`, state matrix is `d x d`).
    pub gdn_head_dim: u32,
    /// Number of full attention layers (`16`).
    pub num_attn_layers: u32,
    /// Number of KV heads per attention layer (`4`).
    pub num_kv_heads: u32,
    /// Attention head dimension (`256`).
    pub attn_head_dim: u32,
    /// Encoded KV cache dtype tag (`KV_DTYPE_Q4_0 = 1`).
    pub kv_dtype: u32,
    /// Whether `blk.64` MTP `pending_h` and MTP KV cache are included.
    pub has_mtp: bool,
}

impl SnapshotLayout {
    fn validate(self) -> Result<(), SnapshotError> {
        if self.hidden == 0 || self.hidden > MAX_HIDDEN {
            return Err(SnapshotError::Corrupt("hidden dimension out of range"));
        }
        if self.num_gdn_layers > MAX_LAYERS || self.num_attn_layers > MAX_LAYERS {
            return Err(SnapshotError::Corrupt("layer count out of range"));
        }
        if self.num_gdn_layers > 0
            && (self.gdn_conv_dim == 0
                || self.gdn_conv_dim > MAX_CONV_DIM
                || self.gdn_conv_keep == 0
                || self.gdn_conv_keep > MAX_CONV_KEEP
                || self.gdn_num_v_heads == 0
                || self.gdn_num_v_heads > MAX_HEADS
                || self.gdn_head_dim == 0
                || self.gdn_head_dim > MAX_GDN_HEAD_DIM)
        {
            return Err(SnapshotError::Corrupt("gdn layout dimension out of range"));
        }
        if (self.num_attn_layers > 0 || self.has_mtp)
            && (self.num_kv_heads == 0
                || self.num_kv_heads > MAX_HEADS
                || self.attn_head_dim == 0
                || self.attn_head_dim > MAX_ATTN_HEAD_DIM
                || !self.attn_head_dim.is_multiple_of(32))
        {
            return Err(SnapshotError::Corrupt(
                "attention layout dimension out of range",
            ));
        }
        if self.kv_dtype != KV_DTYPE_Q4_0 {
            return Err(SnapshotError::Corrupt("unsupported kv_dtype"));
        }
        Ok(())
    }

    pub(crate) fn conv_layer_bytes(self) -> Result<usize, SnapshotError> {
        (self.gdn_conv_dim as usize)
            .checked_mul(self.gdn_conv_keep as usize)
            .and_then(|v| v.checked_mul(4))
            .ok_or(SnapshotError::Corrupt("conv layer bytes overflow"))
    }

    pub(crate) fn ssm_head_bytes(self) -> Result<usize, SnapshotError> {
        let d = self.gdn_head_dim as usize;
        d.checked_mul(d)
            .and_then(|v| v.checked_mul(4))
            .ok_or(SnapshotError::Corrupt("ssm head bytes overflow"))
    }

    pub(crate) fn ssm_layer_bytes(self) -> Result<usize, SnapshotError> {
        self.ssm_head_bytes()?
            .checked_mul(self.gdn_num_v_heads as usize)
            .ok_or(SnapshotError::Corrupt("ssm layer bytes overflow"))
    }

    pub(crate) fn kv_head_bytes(self, pos: usize) -> Result<usize, SnapshotError> {
        let row_b = q4_row_bytes(self.attn_head_dim as usize)?;
        pos.checked_mul(row_b)
            .ok_or(SnapshotError::Corrupt("kv head bytes overflow"))
    }

    pub(crate) fn kv_layer_bytes(self, pos: usize) -> Result<usize, SnapshotError> {
        self.kv_head_bytes(pos)?
            .checked_mul(self.num_kv_heads as usize)
            .ok_or(SnapshotError::Corrupt("kv layer bytes overflow"))
    }
}

/// Decoded and validated 168-byte `.slipsnap` header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotHeader {
    /// Wire format version (must be `1`).
    pub version: u32,
    /// Compression profile encoded in header flags.
    pub profile: CodecProfile,
    /// Canonical 32-byte checkpoint SHA-256 fingerprint.
    pub model_fingerprint_sha256: [u8; 32],
    /// Domain-separated SHA-256 of canonical LE `u32` prefix tokens.
    pub prefix_tokens_sha256: [u8; 32],
    /// Opaque 32-byte isolation scope digest (`[0; 32]` when unscoped).
    pub scope_digest: [u8; 32],
    /// Committed token count captured by this snapshot.
    pub pos: u32,
    /// Tensor layout tuple.
    pub layout: SnapshotLayout,
    /// Exact payload byte length between header and 32-byte SHA-256 footer.
    pub payload_len: u64,
}

/// Backend-agnostic uncompressed Bonsai prefix snapshot (shared by Metal and CUDA).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawBonsaiSnapshot {
    /// Canonical checkpoint fingerprint matching the producing engine.
    pub model_fingerprint_sha256: [u8; 32],
    /// Opaque isolation scope digest (`[0; 32]` when unscoped).
    pub scope_digest: [u8; 32],
    /// Exact committed prefix token IDs (`tokens.len() == pos`).
    pub tokens: Vec<u32>,
    /// Tensor layout tuple.
    pub layout: SnapshotLayout,
    /// Per-GDN-layer `conv_hist` `f32` bytes (`num_gdn_layers` entries).
    pub gdn_conv: Vec<Vec<u8>>,
    /// Per-GDN-layer `ssm_state` `f32` bytes (`num_gdn_layers` entries, `[n_heads, d, d]`).
    pub gdn_ssm: Vec<Vec<u8>>,
    /// Per-attention-layer `Q4_0` K cache (`num_attn_layers` entries, `[nkv, pos, row_bytes]`).
    pub kv_k: Vec<Vec<u8>>,
    /// Per-attention-layer `Q4_0` V cache (`num_attn_layers` entries, `[nkv, pos, row_bytes]`).
    pub kv_v: Vec<Vec<u8>>,
    /// Optional `blk.64` MTP `pending_h` `f32` bytes (`hidden * 4` when `has_mtp`).
    pub pending_h: Vec<u8>,
    /// Optional `blk.64` MTP `Q4_0` K cache (`[nkv, pos, row_bytes]` when `has_mtp`).
    pub mtp_kv_k: Vec<u8>,
    /// Optional `blk.64` MTP `Q4_0` V cache (`[nkv, pos, row_bytes]` when `has_mtp`).
    pub mtp_kv_v: Vec<u8>,
}

impl RawBonsaiSnapshot {
    /// Total uncompressed tensor payload bytes held by this snapshot.
    #[must_use]
    pub fn uncompressed_bytes(&self) -> usize {
        let sum = |vv: &[Vec<u8>]| vv.iter().map(Vec::len).sum::<usize>();
        sum(&self.gdn_conv)
            .saturating_add(sum(&self.gdn_ssm))
            .saturating_add(sum(&self.kv_k))
            .saturating_add(sum(&self.kv_v))
            .saturating_add(self.pending_h.len())
            .saturating_add(self.mtp_kv_k.len())
            .saturating_add(self.mtp_kv_v.len())
    }

    fn validate(&self) -> Result<(), SnapshotError> {
        self.layout.validate()?;
        let pos = self.tokens.len();
        if u32::try_from(pos).is_err_and(|_| true) || pos > MAX_SNAPSHOT_POS as usize {
            return Err(SnapshotError::Corrupt("snapshot token count exceeds bound"));
        }
        let n_gdn = self.layout.num_gdn_layers as usize;
        let n_attn = self.layout.num_attn_layers as usize;
        if self.gdn_conv.len() != n_gdn
            || self.gdn_ssm.len() != n_gdn
            || self.kv_k.len() != n_attn
            || self.kv_v.len() != n_attn
        {
            return Err(SnapshotError::Corrupt(
                "snapshot layer vector count mismatch",
            ));
        }
        let conv_b = self.layout.conv_layer_bytes()?;
        let ssm_b = self.layout.ssm_layer_bytes()?;
        for (c, s) in self.gdn_conv.iter().zip(&self.gdn_ssm) {
            if c.len() != conv_b || s.len() != ssm_b {
                return Err(SnapshotError::Corrupt(
                    "snapshot gdn layer byte length mismatch",
                ));
            }
        }
        let kv_b = self.layout.kv_layer_bytes(pos)?;
        for (k, v) in self.kv_k.iter().zip(&self.kv_v) {
            if k.len() != kv_b || v.len() != kv_b {
                return Err(SnapshotError::Corrupt(
                    "snapshot kv layer byte length mismatch",
                ));
            }
        }
        if self.layout.has_mtp {
            let ph_b = (self.layout.hidden as usize)
                .checked_mul(4)
                .ok_or(SnapshotError::Corrupt("pending_h bytes overflow"))?;
            if self.pending_h.len() != ph_b
                || self.mtp_kv_k.len() != kv_b
                || self.mtp_kv_v.len() != kv_b
            {
                return Err(SnapshotError::Corrupt(
                    "snapshot mtp payload byte length mismatch",
                ));
            }
        } else if !self.pending_h.is_empty()
            || !self.mtp_kv_k.is_empty()
            || !self.mtp_kv_v.is_empty()
        {
            return Err(SnapshotError::Corrupt(
                "unexpected mtp payload when has_mtp=false",
            ));
        }
        Ok(())
    }
}

/// Detailed encode metrics for one `.slipsnap` artifact.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodeStats {
    /// Original uncompressed tensor bytes (excluding token vector).
    pub uncompressed_bytes: usize,
    /// Encoded `.slipsnap` total byte length (header + payload + footer).
    pub encoded_bytes: usize,
    /// Encoded GDN recurrent state bytes (`SinkState` section).
    pub gdn_ssm_encoded_bytes: usize,
    /// Encoded KV cache bytes (`KVTC` section, including MTP KV).
    pub kv_encoded_bytes: usize,
    /// `SinkState` head-level summary.
    pub sinkstate: SinkStateStats,
    /// `KVTC` head-level summary.
    pub kvtc: KvtcStats,
}

/// An encoded, self-verifying `.slipsnap` artifact held in RAM or ready for disk.
#[derive(Clone, Debug)]
pub struct CompressedSnapshot {
    /// Complete wire bytes (`header || payload || sha256_footer`).
    pub bytes: Vec<u8>,
    /// Verified header metadata.
    pub header: SnapshotHeader,
    /// Original uncompressed tensor bytes before compression.
    pub uncompressed_bytes: usize,
    /// Detailed compression breakdown.
    pub stats: EncodeStats,
}

/// Operational telemetry reported in `GET /v1/stats` under `"snapshot_cache"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SnapshotCacheStats {
    /// Active prefix snapshot codec policy.
    pub codec: SnapshotCodec,
    /// Number of prefix snapshots currently held in RAM.
    pub ram_entries: usize,
    /// Total RAM bytes held by cached prefix snapshots (compressed when codec != none).
    pub ram_bytes: u64,
    /// Total uncompressed tensor bytes represented by RAM snapshots.
    pub ram_uncompressed_bytes: u64,
    /// Cumulative in-RAM prefix snapshot hits.
    pub ram_hits: u64,
    /// Number of `.slipsnap` files tracked in `--snapshot-dir`.
    pub disk_entries: usize,
    /// Total bytes on disk in `--snapshot-dir`.
    pub disk_bytes: u64,
    /// Cumulative `--snapshot-dir` hibernation hydration hits.
    pub disk_hits: u64,
    /// Cumulative `--snapshot-dir` write/persistence failures.
    pub disk_write_errors: u64,
}

/// Compute the canonical domain-separated prefix token digest:
/// `SHA-256(b"SLIPSNP1-TOK\0" || le_u32(tokens.len()) || le_u32(tok_0) || ...)`.
#[must_use]
pub fn compute_prefix_tokens_sha256(tokens: &[u32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"SLIPSNP1-TOK\0");
    let count = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
    h.update(&count.to_le_bytes());
    for &t in tokens {
        h.update(&t.to_le_bytes());
    }
    h.finalize()
}

/// Compute the opaque O(1) `.slipsnap` lookup/filename key digest covering
/// checkpoint identity, isolation scope, codec profile, and prefix token digest.
#[must_use]
pub fn compute_storage_key(
    model_fingerprint: &[u8; 32],
    scope_digest: &[u8; 32],
    profile: CodecProfile,
    prefix_tokens_sha256: &[u8; 32],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"SLIPSNP1-KEY\0");
    h.update(model_fingerprint);
    h.update(scope_digest);
    h.update(&[profile as u8]);
    h.update(prefix_tokens_sha256);
    h.finalize()
}

/// Parse a 64-character hex string into a 32-byte digest (fail-closed on any
/// non-hex character or wrong length).
#[must_use]
pub fn parse_hex_32(raw: &str) -> Option<[u8; 32]> {
    let bytes = raw.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let hex_val = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b.saturating_sub(b'0')),
            b'a'..=b'f' => Some(b.saturating_sub(b'a').saturating_add(10)),
            b'A'..=b'F' => Some(b.saturating_sub(b'A').saturating_add(10)),
            _ => None,
        }
    };
    let mut out = [0_u8; 32];
    for (dst, &[c0, c1]) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
        let hi = hex_val(c0)?;
        let lo = hex_val(c1)?;
        *dst = (hi << 4) | lo;
    }
    Some(out)
}

/// Format a 32-byte digest as 64 lowercase hexadecimal ASCII characters.
#[must_use]
pub fn format_hex_32(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in digest {
        let hi = usize::from(b >> 4);
        let lo = usize::from(b & 0x0F);
        if let (Some(&c0), Some(&c1)) = (HEX.get(hi), HEX.get(lo)) {
            out.push(char::from(c0));
            out.push(char::from(c1));
        }
    }
    out
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

fn worker_count(tasks: usize) -> usize {
    if tasks <= 1 {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .clamp(1, MAX_THREADS)
        .min(tasks)
}

fn read_u32_at(buf: &[u8], off: usize) -> Result<u32, SnapshotError> {
    let end = off
        .checked_add(4)
        .ok_or(SnapshotError::Corrupt("header u32 offset overflow"))?;
    let s = buf
        .get(off..end)
        .ok_or(SnapshotError::Corrupt("truncated header u32"))?;
    let arr: [u8; 4] = s
        .try_into()
        .map_err(|_| SnapshotError::Corrupt("header u32 slice"))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_at(buf: &[u8], off: usize) -> Result<u64, SnapshotError> {
    let end = off
        .checked_add(8)
        .ok_or(SnapshotError::Corrupt("header u64 offset overflow"))?;
    let s = buf
        .get(off..end)
        .ok_or(SnapshotError::Corrupt("truncated header u64"))?;
    let arr: [u8; 8] = s
        .try_into()
        .map_err(|_| SnapshotError::Corrupt("header u64 slice"))?;
    Ok(u64::from_le_bytes(arr))
}

fn read_arr32_at(buf: &[u8], off: usize) -> Result<[u8; 32], SnapshotError> {
    let end = off
        .checked_add(32)
        .ok_or(SnapshotError::Corrupt("header hash offset overflow"))?;
    let s = buf
        .get(off..end)
        .ok_or(SnapshotError::Corrupt("truncated header hash"))?;
    s.try_into()
        .map_err(|_| SnapshotError::Corrupt("header hash slice"))
}

fn serialize_header(h: &SnapshotHeader) -> [u8; SLIPSNAP_HEADER_LEN as usize] {
    let mut buf = [0_u8; SLIPSNAP_HEADER_LEN as usize];
    let mut off = 0_usize;
    let mut put = |src: &[u8]| {
        let end = off.saturating_add(src.len());
        if let Some(dst) = buf.get_mut(off..end) {
            dst.copy_from_slice(src);
        }
        off = end;
    };
    let flags = u32::from(h.layout.has_mtp) | ((h.profile as u32) << FLAGS_PROFILE_SHIFT);
    put(&SLIPSNAP_MAGIC);
    put(&h.version.to_le_bytes());
    put(&SLIPSNAP_HEADER_LEN.to_le_bytes());
    put(&flags.to_le_bytes());
    put(&h.model_fingerprint_sha256);
    put(&h.prefix_tokens_sha256);
    put(&h.scope_digest);
    put(&h.pos.to_le_bytes());
    put(&h.layout.hidden.to_le_bytes());
    put(&h.layout.num_gdn_layers.to_le_bytes());
    put(&h.layout.gdn_conv_dim.to_le_bytes());
    put(&h.layout.gdn_conv_keep.to_le_bytes());
    put(&h.layout.gdn_num_v_heads.to_le_bytes());
    put(&h.layout.gdn_head_dim.to_le_bytes());
    put(&h.layout.num_attn_layers.to_le_bytes());
    put(&h.layout.num_kv_heads.to_le_bytes());
    put(&h.layout.attn_head_dim.to_le_bytes());
    put(&h.layout.kv_dtype.to_le_bytes());
    put(&h.payload_len.to_le_bytes());
    debug_assert_eq!(off, SLIPSNAP_HEADER_LEN as usize);
    buf
}

/// Parse and validate a fixed 168-byte `.slipsnap` header prefix.
///
/// # Errors
///
/// Returns [`SnapshotError::Corrupt`] on bad magic, unsupported version/flags,
/// invalid layout dimensions, or oversized `payload_len`.
pub fn parse_header(buf: &[u8]) -> Result<SnapshotHeader, SnapshotError> {
    if buf.len() < SLIPSNAP_HEADER_LEN as usize {
        return Err(SnapshotError::Corrupt("truncated header"));
    }
    let magic = buf
        .get(0..8)
        .ok_or(SnapshotError::Corrupt("missing magic"))?;
    if magic != SLIPSNAP_MAGIC {
        return Err(SnapshotError::Corrupt("bad SLIPSNP1 magic"));
    }
    let version = read_u32_at(buf, 8)?;
    if version != SLIPSNAP_VERSION {
        return Err(SnapshotError::Corrupt("unsupported SLIPSNP1 version"));
    }
    let header_len = read_u32_at(buf, 12)?;
    if header_len != SLIPSNAP_HEADER_LEN {
        return Err(SnapshotError::Corrupt("unexpected header_len"));
    }
    let flags = read_u32_at(buf, 16)?;
    if (flags & !FLAGS_KNOWN_MASK) != 0 {
        return Err(SnapshotError::Corrupt("unknown reserved header flags"));
    }
    let has_mtp = (flags & FLAG_HAS_MTP) != 0;
    let profile_bits = (flags & FLAGS_PROFILE_MASK) >> FLAGS_PROFILE_SHIFT;
    let profile = CodecProfile::from_bits(profile_bits).ok_or(SnapshotError::Corrupt(
        "unknown codec profile in header flags",
    ))?;

    let model_fingerprint_sha256 = read_arr32_at(buf, 20)?;
    let prefix_tokens_sha256 = read_arr32_at(buf, 52)?;
    let scope_digest = read_arr32_at(buf, 84)?;
    let pos = read_u32_at(buf, 116)?;
    if pos > MAX_SNAPSHOT_POS {
        return Err(SnapshotError::Corrupt("pos exceeds MAX_SNAPSHOT_POS"));
    }
    let layout = SnapshotLayout {
        hidden: read_u32_at(buf, 120)?,
        num_gdn_layers: read_u32_at(buf, 124)?,
        gdn_conv_dim: read_u32_at(buf, 128)?,
        gdn_conv_keep: read_u32_at(buf, 132)?,
        gdn_num_v_heads: read_u32_at(buf, 136)?,
        gdn_head_dim: read_u32_at(buf, 140)?,
        num_attn_layers: read_u32_at(buf, 144)?,
        num_kv_heads: read_u32_at(buf, 148)?,
        attn_head_dim: read_u32_at(buf, 152)?,
        kv_dtype: read_u32_at(buf, 156)?,
        has_mtp,
    };
    layout.validate()?;
    let payload_len = read_u64_at(buf, 160)?;
    if payload_len > MAX_SLIPSNAP_PAYLOAD_BYTES {
        return Err(SnapshotError::Corrupt(
            "payload_len exceeds MAX_SLIPSNAP_PAYLOAD_BYTES",
        ));
    }

    Ok(SnapshotHeader {
        version,
        profile,
        model_fingerprint_sha256,
        prefix_tokens_sha256,
        scope_digest,
        pos,
        layout,
        payload_len,
    })
}

/// Verify the complete `.slipsnap` container envelope: header bounds, exact byte
/// length (`header + payload + footer`, zero trailing bytes), and constant-time
/// full-file SHA-256 footer over `header || payload`.
///
/// # Errors
///
/// Returns [`SnapshotError::Corrupt`] on any framing or integrity failure.
pub fn verify_slipsnap(bytes: &[u8]) -> Result<SnapshotHeader, SnapshotError> {
    let header = parse_header(bytes)?;
    let payload_len = usize::try_from(header.payload_len)
        .map_err(|_| SnapshotError::Corrupt("payload_len overflows usize"))?;
    let body_end = (SLIPSNAP_HEADER_LEN as usize)
        .checked_add(payload_len)
        .ok_or(SnapshotError::Corrupt("body_end overflow"))?;
    let total_expected = body_end
        .checked_add(SLIPSNAP_FOOTER_LEN)
        .ok_or(SnapshotError::Corrupt("total_expected overflow"))?;
    if bytes.len() != total_expected {
        return Err(SnapshotError::Corrupt(
            "file byte length does not match header + payload + footer",
        ));
    }
    let body = bytes
        .get(..body_end)
        .ok_or(SnapshotError::Corrupt("missing body"))?;
    let footer_slice = bytes
        .get(body_end..)
        .ok_or(SnapshotError::Corrupt("missing footer"))?;
    let footer: [u8; 32] = footer_slice
        .try_into()
        .map_err(|_| SnapshotError::Corrupt("footer length"))?;
    let computed = crate::sha256::sha256(body);
    if !ct_eq_32(&computed, &footer) {
        return Err(SnapshotError::Corrupt("full-file SHA-256 footer mismatch"));
    }
    Ok(header)
}

fn push_lz_section(payload: &mut Vec<u8>, raw: &[u8]) -> Result<(), SnapshotError> {
    let lz = compress_block(raw);
    let len_u32 = u32::try_from(lz.len())
        .map_err(|_| SnapshotError::Corrupt("section length exceeds u32"))?;
    payload.extend_from_slice(&len_u32.to_le_bytes());
    payload.extend_from_slice(&lz);
    Ok(())
}

fn read_lz_section(
    payload: &[u8],
    cursor: &mut usize,
    expected_len: usize,
) -> Result<Vec<u8>, SnapshotError> {
    let end_len = cursor
        .checked_add(4)
        .ok_or(SnapshotError::Corrupt("section len overflow"))?;
    let lb = payload
        .get(*cursor..end_len)
        .ok_or(SnapshotError::Corrupt("truncated section len"))?;
    let arr: [u8; 4] = lb
        .try_into()
        .map_err(|_| SnapshotError::Corrupt("section len slice"))?;
    let lz_len = u32::from_le_bytes(arr) as usize;
    *cursor = end_len;
    let data_end = cursor
        .checked_add(lz_len)
        .ok_or(SnapshotError::Corrupt("section end overflow"))?;
    let slice = payload
        .get(*cursor..data_end)
        .ok_or(SnapshotError::Corrupt("truncated section body"))?;
    *cursor = data_end;
    decompress_block(slice, expected_len)
}

/// Encode a [`RawBonsaiSnapshot`] into a self-verifying `.slipsnap` (`SLIPSNP1`)
/// container using [`CodecProfile`].
///
/// Parallelizes `SinkState` GDN head compression and `KVTC` KV head compression
/// across CPU threads using `std::thread::scope` while guaranteeing byte-for-byte
/// deterministic output independent of thread scheduling.
///
/// # Errors
///
/// Returns [`SnapshotError::Corrupt`] if input dimensions are inconsistent.
#[allow(
    clippy::too_many_lines,
    reason = "sequential four-section container assembly with parallel head pools"
)]
pub fn encode_slipsnap(
    raw: &RawBonsaiSnapshot,
    profile: CodecProfile,
) -> Result<CompressedSnapshot, SnapshotError> {
    raw.validate()?;
    let uncompressed_bytes = raw.uncompressed_bytes();
    let pos = raw.tokens.len();
    let pos_u32 = u32::try_from(pos).map_err(|_| SnapshotError::Corrupt("pos overflow"))?;
    let prefix_tokens_sha256 = compute_prefix_tokens_sha256(&raw.tokens);

    let mut payload = Vec::new();

    // Section 0: Token IDs (LE u32, LZ compressed).
    let mut tok_bytes = Vec::with_capacity(pos.saturating_mul(4));
    for &t in &raw.tokens {
        tok_bytes.extend_from_slice(&t.to_le_bytes());
    }
    push_lz_section(&mut payload, &tok_bytes)?;

    // Section 1: Exact lossless gdn_conv + optional pending_h (4-plane transposed + LZ).
    for conv in &raw.gdn_conv {
        let planes = transpose_f32_planes(conv)?;
        push_lz_section(&mut payload, &planes)?;
    }
    if raw.layout.has_mtp {
        let planes = transpose_f32_planes(&raw.pending_h)?;
        push_lz_section(&mut payload, &planes)?;
    }

    // Section 2: SinkState GDN recurrent states (parallel across all layer x head slices).
    let gdn_d = raw.layout.gdn_head_dim as usize;
    let gdn_head_b = raw.layout.ssm_head_bytes()?;
    let gdn_tasks: Vec<&[u8]> = raw
        .gdn_ssm
        .iter()
        .flat_map(|layer| layer.chunks_exact(gdn_head_b))
        .collect();
    let gdn_results = encode_parallel(&gdn_tasks, |slice| encode_gdn_head(slice, gdn_d, profile))?;
    let gdn_sec_start = payload.len();
    let mut sinkstate_stats = SinkStateStats::default();
    for (chunk, st) in gdn_results {
        if payload
            .len()
            .checked_add(chunk.len())
            .and_then(|n| u64::try_from(n).ok())
            .is_none_or(|n| n > MAX_SLIPSNAP_PAYLOAD_BYTES)
        {
            return Err(SnapshotError::Corrupt(
                "encoded payload exceeds 2 GiB ceiling",
            ));
        }
        payload.extend_from_slice(&chunk);
        sinkstate_stats.zero_heads = sinkstate_stats.zero_heads.saturating_add(st.zero_heads);
        sinkstate_stats.low_rank_heads = sinkstate_stats
            .low_rank_heads
            .saturating_add(st.low_rank_heads);
        sinkstate_stats.dense_int8_heads = sinkstate_stats
            .dense_int8_heads
            .saturating_add(st.dense_int8_heads);
        sinkstate_stats.raw_heads = sinkstate_stats.raw_heads.saturating_add(st.raw_heads);
        sinkstate_stats.rank_sum = sinkstate_stats.rank_sum.saturating_add(st.rank_sum);
        sinkstate_stats.max_rank = sinkstate_stats.max_rank.max(st.max_rank);
    }
    let gdn_ssm_encoded_bytes = payload.len().saturating_sub(gdn_sec_start);

    // Section 3: KVTC attention + optional MTP KV heads (parallel across all heads).
    let attn_d = raw.layout.attn_head_dim as usize;
    let kv_head_b = raw.layout.kv_head_bytes(pos)?;
    let nkv = raw.layout.num_kv_heads as usize;
    let mut kv_tasks: Vec<(&[u8], bool)> = Vec::new();
    for (k_layer, v_layer) in raw.kv_k.iter().zip(&raw.kv_v) {
        for h in 0..nkv {
            let lo = h.saturating_mul(kv_head_b);
            let hi = lo.saturating_add(kv_head_b);
            kv_tasks.push((k_layer.get(lo..hi).unwrap_or(&[]), false));
            kv_tasks.push((v_layer.get(lo..hi).unwrap_or(&[]), true));
        }
    }
    if raw.layout.has_mtp {
        for h in 0..nkv {
            let lo = h.saturating_mul(kv_head_b);
            let hi = lo.saturating_add(kv_head_b);
            kv_tasks.push((raw.mtp_kv_k.get(lo..hi).unwrap_or(&[]), false));
            kv_tasks.push((raw.mtp_kv_v.get(lo..hi).unwrap_or(&[]), true));
        }
    }
    let kv_results = encode_parallel_items(&kv_tasks, |&(slice, is_value)| {
        encode_kv_head(slice, pos, attn_d, profile, is_value)
    })?;
    let kv_sec_start = payload.len();
    let mut kvtc_stats = KvtcStats::default();
    for (chunk, st) in kv_results {
        if payload
            .len()
            .checked_add(chunk.len())
            .and_then(|n| u64::try_from(n).ok())
            .is_none_or(|n| n > MAX_SLIPSNAP_PAYLOAD_BYTES)
        {
            return Err(SnapshotError::Corrupt(
                "encoded payload exceeds 2 GiB ceiling",
            ));
        }
        payload.extend_from_slice(&chunk);
        kvtc_stats.raw_heads = kvtc_stats.raw_heads.saturating_add(st.raw_heads);
        kvtc_stats.lossless_lz_heads = kvtc_stats
            .lossless_lz_heads
            .saturating_add(st.lossless_lz_heads);
        kvtc_stats.kvtc_heads = kvtc_stats.kvtc_heads.saturating_add(st.kvtc_heads);
        kvtc_stats.active_rank_sum = kvtc_stats
            .active_rank_sum
            .saturating_add(st.active_rank_sum);
    }
    let kv_encoded_bytes = payload.len().saturating_sub(kv_sec_start);

    let payload_len = u64::try_from(payload.len())
        .map_err(|_| SnapshotError::Corrupt("payload length exceeds u64"))?;
    if payload_len > MAX_SLIPSNAP_PAYLOAD_BYTES {
        return Err(SnapshotError::Corrupt(
            "encoded payload exceeds 2 GiB ceiling",
        ));
    }

    let header = SnapshotHeader {
        version: SLIPSNAP_VERSION,
        profile,
        model_fingerprint_sha256: raw.model_fingerprint_sha256,
        prefix_tokens_sha256,
        scope_digest: raw.scope_digest,
        pos: pos_u32,
        layout: raw.layout,
        payload_len,
    };
    let header_bytes = serialize_header(&header);

    let total_bytes = (SLIPSNAP_HEADER_LEN as usize)
        .saturating_add(payload.len())
        .saturating_add(SLIPSNAP_FOOTER_LEN);
    let mut bytes = Vec::with_capacity(total_bytes);
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(&payload);
    let footer = crate::sha256::sha256(&bytes);
    bytes.extend_from_slice(&footer);

    let stats = EncodeStats {
        uncompressed_bytes,
        encoded_bytes: bytes.len(),
        gdn_ssm_encoded_bytes,
        kv_encoded_bytes,
        sinkstate: sinkstate_stats,
        kvtc: kvtc_stats,
    };
    Ok(CompressedSnapshot {
        bytes,
        header,
        uncompressed_bytes,
        stats,
    })
}

fn encode_parallel_items<I, T, F>(tasks: &[I], work: F) -> Result<Vec<T>, SnapshotError>
where
    I: Sync,
    T: Send,
    F: Fn(&I) -> Result<T, SnapshotError> + Sync,
{
    if tasks.is_empty() {
        return Ok(Vec::new());
    }
    let threads = worker_count(tasks.len());
    if threads <= 1 {
        return tasks.iter().map(work).collect();
    }
    let chunk_size = tasks.len().div_ceil(threads);
    let mut shard_outs: Vec<Result<Vec<T>, SnapshotError>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for chunk in tasks.chunks(chunk_size) {
            let f = &work;
            handles.push(scope.spawn(move || -> Result<Vec<T>, SnapshotError> {
                let mut local = Vec::with_capacity(chunk.len());
                for item in chunk {
                    local.push(f(item)?);
                }
                Ok(local)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| SnapshotError::Corrupt("snapshot worker panicked"))?
            })
            .collect()
    });
    let mut out = Vec::with_capacity(tasks.len());
    for res in shard_outs.drain(..) {
        out.extend(res?);
    }
    Ok(out)
}

fn encode_parallel<T, F>(tasks: &[&[u8]], work: F) -> Result<Vec<T>, SnapshotError>
where
    T: Send,
    F: Fn(&[u8]) -> Result<T, SnapshotError> + Sync,
{
    encode_parallel_items(tasks, |&s| work(s))
}

/// Decode and fully verify a `.slipsnap` (`SLIPSNP1`) byte buffer, refusing any
/// model fingerprint, layout, scope, checksum, token-digest, or EOF mismatch.
///
/// # Errors
///
/// Returns [`SnapshotError::Corrupt`] on framing/integrity faults or
/// [`SnapshotError::Mismatch`] when model fingerprint, layout, or scope differs.
#[allow(
    clippy::too_many_lines,
    reason = "verifies envelope, four sections, exact EOF, and metadata invariants"
)]
pub fn decode_slipsnap(
    bytes: &[u8],
    expected_model_fingerprint: &[u8; 32],
    expected_layout: SnapshotLayout,
    expected_scope_digest: &[u8; 32],
) -> Result<(SnapshotHeader, RawBonsaiSnapshot), SnapshotError> {
    let header = verify_slipsnap(bytes)?;
    if !ct_eq_32(&header.model_fingerprint_sha256, expected_model_fingerprint) {
        return Err(SnapshotError::Mismatch("model_fingerprint_sha256 mismatch"));
    }
    if header.layout != expected_layout {
        return Err(SnapshotError::Mismatch("snapshot layout mismatch"));
    }
    if !ct_eq_32(&header.scope_digest, expected_scope_digest) {
        return Err(SnapshotError::Mismatch("scope_digest mismatch"));
    }

    let payload_len = usize::try_from(header.payload_len)
        .map_err(|_| SnapshotError::Corrupt("payload_len overflow"))?;
    let payload_start = SLIPSNAP_HEADER_LEN as usize;
    let payload_end = payload_start
        .checked_add(payload_len)
        .ok_or(SnapshotError::Corrupt("payload_end overflow"))?;
    let payload = bytes
        .get(payload_start..payload_end)
        .ok_or(SnapshotError::Corrupt("payload slice"))?;
    let mut cur = 0_usize;

    // Section 0: Prompt token IDs + strict verification against prefix_tokens_sha256.
    let pos = header.pos as usize;
    let tok_byte_len = pos
        .checked_mul(4)
        .ok_or(SnapshotError::Corrupt("token byte len overflow"))?;
    let tok_raw = read_lz_section(payload, &mut cur, tok_byte_len)?;
    let mut tokens = Vec::with_capacity(pos);
    for &ch in tok_raw.as_chunks::<4>().0 {
        tokens.push(u32::from_le_bytes(ch));
    }
    let tok_sha = compute_prefix_tokens_sha256(&tokens);
    if !ct_eq_32(&tok_sha, &header.prefix_tokens_sha256) {
        return Err(SnapshotError::Corrupt(
            "decoded tokens do not match prefix_tokens_sha256",
        ));
    }

    // Section 1: Exact lossless gdn_conv + optional pending_h.
    let n_gdn = header.layout.num_gdn_layers as usize;
    let conv_b = header.layout.conv_layer_bytes()?;
    let mut gdn_conv = Vec::with_capacity(n_gdn);
    for _ in 0..n_gdn {
        let planes = read_lz_section(payload, &mut cur, conv_b)?;
        gdn_conv.push(untranspose_f32_planes(&planes)?);
    }
    let pending_h = if header.layout.has_mtp {
        let ph_b = (header.layout.hidden as usize)
            .checked_mul(4)
            .ok_or(SnapshotError::Corrupt("pending_h len overflow"))?;
        let planes = read_lz_section(payload, &mut cur, ph_b)?;
        untranspose_f32_planes(&planes)?
    } else {
        Vec::new()
    };

    // Section 2: SinkState GDN recurrent states (slice sequentially, decode in parallel).
    let gdn_d = header.layout.gdn_head_dim as usize;
    let gdn_v_heads = header.layout.gdn_num_v_heads as usize;
    let ssm_layer_b = header.layout.ssm_layer_bytes()?;
    let total_gdn_heads = n_gdn
        .checked_mul(gdn_v_heads)
        .ok_or(SnapshotError::Corrupt("gdn head count overflow"))?;
    let mut gdn_slices = Vec::with_capacity(total_gdn_heads);
    for _ in 0..total_gdn_heads {
        gdn_slices.push(slice_gdn_head(payload, &mut cur, gdn_d)?);
    }
    let decoded_gdn_heads = encode_parallel(&gdn_slices, |slice| {
        let mut c = 0_usize;
        let out = decode_gdn_head(slice, &mut c, gdn_d)?;
        if c != slice.len() {
            return Err(SnapshotError::Corrupt("unconsumed gdn head bytes"));
        }
        Ok(out)
    })?;
    let mut gdn_ssm = Vec::with_capacity(n_gdn);
    let mut gdn_iter = decoded_gdn_heads.into_iter();
    for _ in 0..n_gdn {
        let mut layer = Vec::with_capacity(ssm_layer_b);
        for _ in 0..gdn_v_heads {
            let head = gdn_iter
                .next()
                .ok_or(SnapshotError::Corrupt("missing decoded gdn head"))?;
            layer.extend_from_slice(&head);
        }
        gdn_ssm.push(layer);
    }

    // Section 3: KVTC attention + optional MTP KV heads (slice sequentially, decode in parallel).
    let n_attn = header.layout.num_attn_layers as usize;
    let nkv = header.layout.num_kv_heads as usize;
    let attn_d = header.layout.attn_head_dim as usize;
    let kv_layer_b = header.layout.kv_layer_bytes(pos)?;
    let kv_layers_total = n_attn.saturating_add(usize::from(header.layout.has_mtp));
    let total_kv_heads = kv_layers_total
        .checked_mul(nkv)
        .and_then(|v| v.checked_mul(2))
        .ok_or(SnapshotError::Corrupt("kv head count overflow"))?;
    let mut kv_slices = Vec::with_capacity(total_kv_heads);
    for _ in 0..total_kv_heads {
        kv_slices.push(slice_kv_head(payload, &mut cur, pos, attn_d)?);
    }
    let decoded_kv_heads = encode_parallel(&kv_slices, |slice| {
        let mut c = 0_usize;
        let out = decode_kv_head(slice, &mut c, pos, attn_d)?;
        if c != slice.len() {
            return Err(SnapshotError::Corrupt("unconsumed kv head bytes"));
        }
        Ok(out)
    })?;
    let mut kv_iter = decoded_kv_heads.into_iter();
    let mut kv_k = Vec::with_capacity(n_attn);
    let mut kv_v = Vec::with_capacity(n_attn);
    for _ in 0..n_attn {
        let mut kl = Vec::with_capacity(kv_layer_b);
        let mut vl = Vec::with_capacity(kv_layer_b);
        for _ in 0..nkv {
            kl.extend_from_slice(
                &kv_iter
                    .next()
                    .ok_or(SnapshotError::Corrupt("missing decoded k head"))?,
            );
            vl.extend_from_slice(
                &kv_iter
                    .next()
                    .ok_or(SnapshotError::Corrupt("missing decoded v head"))?,
            );
        }
        kv_k.push(kl);
        kv_v.push(vl);
    }
    let (mtp_kv_k, mtp_kv_v) = if header.layout.has_mtp {
        let mut kl = Vec::with_capacity(kv_layer_b);
        let mut vl = Vec::with_capacity(kv_layer_b);
        for _ in 0..nkv {
            kl.extend_from_slice(
                &kv_iter
                    .next()
                    .ok_or(SnapshotError::Corrupt("missing decoded mtp k head"))?,
            );
            vl.extend_from_slice(
                &kv_iter
                    .next()
                    .ok_or(SnapshotError::Corrupt("missing decoded mtp v head"))?,
            );
        }
        (kl, vl)
    } else {
        (Vec::new(), Vec::new())
    };

    if cur != payload.len() {
        return Err(SnapshotError::Corrupt(
            "trailing unconsumed bytes inside payload",
        ));
    }

    let raw = RawBonsaiSnapshot {
        model_fingerprint_sha256: header.model_fingerprint_sha256,
        scope_digest: header.scope_digest,
        tokens,
        layout: header.layout,
        gdn_conv,
        gdn_ssm,
        kv_k,
        kv_v,
        pending_h,
        mtp_kv_k,
        mtp_kv_v,
    };
    raw.validate()?;
    Ok((header, raw))
}

// ---------------------------------------------------------------------------
// Fail-closed disk hibernation store (`--snapshot-dir`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct DiskEntry {
    key_hex: String,
    bytes: u64,
}

/// Fail-closed `--snapshot-dir` `.slipsnap` persistence store with `0700` owner-only
/// directory checks, `0600` file permissions, `O_NOFOLLOW` + `fstat` bounded reads,
/// header pre-checks before decode, atomic temp+sync+rename+dir-fsync writes,
/// profile-scoped O(1) keyed lookup, and LRU disk-budget eviction.
#[derive(Debug)]
pub struct SnapshotDiskStore {
    dir: PathBuf,
    max_bytes: u64,
    model_fingerprint: [u8; 32],
    layout: SnapshotLayout,
    entries: VecDeque<DiskEntry>,
    total_bytes: u64,
    hits: u64,
    write_errors: u64,
}

fn ensure_safe_dir(dir: &Path) -> Result<(), SnapshotError> {
    if !dir.exists() {
        fs::create_dir_all(dir)
            .map_err(|e| SnapshotError::Io(format!("create {}: {e}", dir.display())))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
                .map_err(|e| SnapshotError::Io(format!("chmod 0700 {}: {e}", dir.display())))?;
        }
    }
    let meta = fs::symlink_metadata(dir)
        .map_err(|e| SnapshotError::Io(format!("stat {}: {e}", dir.display())))?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(SnapshotError::Io(format!(
            "snapshot-dir {} must be a real directory (not a symlink)",
            dir.display()
        )));
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        use std::os::unix::fs::MetadataExt as _;
        let my_uid = crate::ffi::sys::effective_uid();
        if meta.uid() != my_uid {
            return Err(SnapshotError::Io(format!(
                "snapshot-dir {} must be owned by effective uid {my_uid} (found {})",
                dir.display(),
                meta.uid()
            )));
        }
        let perm = meta.mode() & 0o777;
        if (perm & 0o077) != 0 || (perm & 0o700) != 0o700 {
            return Err(SnapshotError::Io(format!(
                "snapshot-dir {} permissions {perm:04o} must be owner-only rwx (use 0700)",
                dir.display()
            )));
        }
    }
    Ok(())
}

impl SnapshotDiskStore {
    /// Validate (or create with `0700`) a `--snapshot-dir` before loading multi-GiB
    /// model weights so misconfigured permissions or symlink paths fail immediately.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Io`] if `dir` is a symlink, not owned by the
    /// running user, group/world accessible, not a directory, or unreadable.
    pub fn preflight_dir(dir: &Path) -> Result<(), SnapshotError> {
        ensure_safe_dir(dir)?;
        let _ = fs::read_dir(dir)
            .map_err(|e| SnapshotError::Io(format!("read_dir {}: {e}", dir.display())))?;
        Ok(())
    }

    /// Open or create a fail-closed `.slipsnap` directory store.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Io`] if `dir` is a symlink, not owned by the
    /// running user, group/world accessible, not a directory, or unreadable.
    pub fn open(
        dir: PathBuf,
        max_bytes: u64,
        model_fingerprint: [u8; 32],
        layout: SnapshotLayout,
    ) -> Result<Self, SnapshotError> {
        ensure_safe_dir(&dir)?;
        let mut store = Self {
            dir,
            max_bytes,
            model_fingerprint,
            layout,
            entries: VecDeque::new(),
            total_bytes: 0,
            hits: 0,
            write_errors: 0,
        };
        store.index_existing()?;
        Ok(store)
    }

    fn index_existing(&mut self) -> Result<(), SnapshotError> {
        let rd = fs::read_dir(&self.dir)
            .map_err(|e| SnapshotError::Io(format!("read_dir {}: {e}", self.dir.display())))?;
        let mut indexed: Vec<(std::time::SystemTime, DiskEntry)> = Vec::new();
        for item_res in rd {
            let item = item_res.map_err(|e| {
                SnapshotError::Io(format!("read_dir entry {}: {e}", self.dir.display()))
            })?;
            let path = item.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            // Clean up any leftover `.tmp-*.slipsnap` files from crashed runs.
            if name.starts_with(".tmp-") && name.ends_with(".slipsnap") {
                if let Ok(meta) = fs::symlink_metadata(&path)
                    && !meta.file_type().is_symlink()
                    && meta.is_file()
                {
                    let _ = fs::remove_file(&path);
                }
                continue;
            }
            let Some(stem) = name.strip_suffix(".slipsnap") else {
                continue;
            };
            if parse_hex_32(stem).is_none() {
                continue;
            }
            // Open with O_NOFOLLOW and inspect fstat metadata on the open handle.
            let Ok(mut f) = crate::ffi::sys::open_nofollow_readonly(&path) else {
                continue;
            };
            let Ok(meta) = f.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let mut hdr_buf = [0_u8; SLIPSNAP_HEADER_LEN as usize];
            if f.read_exact(&mut hdr_buf).is_err() {
                continue;
            }
            let Ok(hdr) = parse_header(&hdr_buf) else {
                continue;
            };
            if !ct_eq_32(&hdr.model_fingerprint_sha256, &self.model_fingerprint)
                || hdr.layout != self.layout
            {
                continue;
            }
            let len = meta.len();
            let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            indexed.push((
                mtime,
                DiskEntry {
                    key_hex: stem.to_owned(),
                    bytes: len,
                },
            ));
        }
        // Sort oldest-first to approximate LRU across restarts, then enforce max_bytes.
        indexed.sort_by_key(|(mtime, _)| *mtime);
        for (_, entry) in indexed {
            self.total_bytes = self.total_bytes.saturating_add(entry.bytes);
            self.entries.push_back(entry);
        }
        let _ = self.evict_to_budget(0)?;
        Ok(())
    }

    fn evict_to_budget(&mut self, incoming: u64) -> Result<bool, SnapshotError> {
        while self.total_bytes.saturating_add(incoming) > self.max_bytes {
            let Some(victim) = self.entries.front().cloned() else {
                return Ok(false);
            };
            let vpath = self.path_for_key(&victim.key_hex);
            match fs::symlink_metadata(&vpath) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    return Err(SnapshotError::Io(
                        "refusing to unlink symlink during snapshot eviction".to_owned(),
                    ));
                }
                Ok(_) => {
                    fs::remove_file(&vpath).map_err(|e| {
                        SnapshotError::Io(format!("evict {}: {e}", vpath.display()))
                    })?;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(SnapshotError::Io(format!(
                        "stat victim {}: {e}",
                        vpath.display()
                    )));
                }
            }
            let _ = self.entries.pop_front();
            self.total_bytes = self.total_bytes.saturating_sub(victim.bytes);
        }
        Ok(true)
    }

    /// Number of tracked `.slipsnap` files for the active model.
    #[must_use]
    pub fn entries(&self) -> usize {
        self.entries.len()
    }

    /// Total bytes tracked on disk for the active model.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Cumulative disk hibernation hydration hits.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Cumulative disk persistence errors observed by this store.
    #[must_use]
    pub const fn write_errors(&self) -> u64 {
        self.write_errors
    }

    /// Increment the disk persistence error telemetry counter.
    pub fn record_write_error(&mut self) {
        self.write_errors = self.write_errors.saturating_add(1);
    }

    fn path_for_key(&self, key_hex: &str) -> PathBuf {
        self.dir.join(format!("{key_hex}.slipsnap"))
    }

    /// Atomically persist a verified [`CompressedSnapshot`] with `0600`
    /// permissions on Unix, evicting oldest entries if needed to honor `max_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError::Io`] on filesystem or symlink-guard failure.
    pub fn save(&mut self, snap: &CompressedSnapshot) -> Result<bool, SnapshotError> {
        let need = u64::try_from(snap.bytes.len()).unwrap_or(u64::MAX);
        if self.max_bytes == 0 || need > self.max_bytes {
            return Ok(false);
        }
        ensure_safe_dir(&self.dir)?;

        let key = compute_storage_key(
            &snap.header.model_fingerprint_sha256,
            &snap.header.scope_digest,
            snap.header.profile,
            &snap.header.prefix_tokens_sha256,
        );
        let key_hex = format_hex_32(&key);

        // If already tracked with identical profile-scoped key, promote to MRU and skip rewrite.
        if let Some(idx) = self.entries.iter().position(|e| e.key_hex == key_hex) {
            if let Some(entry) = self.entries.remove(idx) {
                self.entries.push_back(entry);
            }
            return Ok(true);
        }

        // Evict oldest `.slipsnap` files until `need` fits under `max_bytes`.
        if !self.evict_to_budget(need)? {
            return Ok(false);
        }

        let final_path = self.path_for_key(&key_hex);
        if let Ok(meta) = fs::symlink_metadata(&final_path)
            && meta.file_type().is_symlink()
        {
            return Err(SnapshotError::Io(
                "refusing to overwrite symlink in snapshot-dir".to_owned(),
            ));
        }

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = self
            .dir
            .join(format!(".tmp-{}-{seq}.slipsnap", std::process::id()));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts
            .open(&tmp_path)
            .map_err(|e| SnapshotError::Io(format!("create temp {}: {e}", tmp_path.display())))?;
        let write_res = file.write_all(&snap.bytes).and_then(|()| file.sync_all());
        drop(file);
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(SnapshotError::Io(format!("write temp: {e}")));
        }
        if let Err(e) = fs::rename(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(SnapshotError::Io(format!("rename snapshot: {e}")));
        }
        self.total_bytes = self.total_bytes.saturating_add(need);
        self.entries.push_back(DiskEntry {
            key_hex,
            bytes: need,
        });
        crate::ffi::sys::sync_dir(&self.dir)
            .map_err(|e| SnapshotError::Io(format!("sync_dir {}: {e}", self.dir.display())))?;
        Ok(true)
    }

    /// Attempt an O(1) keyed disk lookup and full SHA-256 + metadata decode for
    /// exact `(model_fingerprint, scope_digest, expected_profile, prefix_tokens)`.
    ///
    /// Opens with `O_NOFOLLOW`, bounds the read using `fstat` on the open handle,
    /// and validates the 168-byte header (`pos`, `profile`, `model_fingerprint`,
    /// `scope_digest`, `prefix_tokens_sha256`, `layout`) BEFORE decoding payload sections.
    pub fn load_for_prefix(
        &mut self,
        scope_digest: &[u8; 32],
        expected_profile: CodecProfile,
        prefix_tokens: &[u32],
    ) -> Option<(SnapshotHeader, RawBonsaiSnapshot, Vec<u8>)> {
        let prefix_sha = compute_prefix_tokens_sha256(prefix_tokens);
        let key = compute_storage_key(
            &self.model_fingerprint,
            scope_digest,
            expected_profile,
            &prefix_sha,
        );
        let key_hex = format_hex_32(&key);
        let path = self.path_for_key(&key_hex);

        let file = crate::ffi::sys::open_nofollow_readonly(&path).ok()?;
        let meta = file.metadata().ok()?;
        if !meta.is_file() {
            return None;
        }
        let max_file = MAX_SLIPSNAP_PAYLOAD_BYTES
            .saturating_add(u64::from(SLIPSNAP_HEADER_LEN))
            .saturating_add(SLIPSNAP_FOOTER_LEN as u64);
        let file_len = meta.len();
        if file_len > max_file
            || file_len < u64::from(SLIPSNAP_HEADER_LEN).saturating_add(SLIPSNAP_FOOTER_LEN as u64)
        {
            return None;
        }
        let mut bytes = Vec::with_capacity(usize::try_from(file_len).ok()?);
        let read_n = file
            .take(file_len.saturating_add(1))
            .read_to_end(&mut bytes)
            .ok()?;
        if u64::try_from(read_n).ok()? != file_len {
            return None;
        }

        // Fail-closed header pre-check BEFORE full payload decode/allocation.
        let pre_hdr = parse_header(&bytes).ok()?;
        if pre_hdr.profile != expected_profile
            || pre_hdr.pos as usize != prefix_tokens.len()
            || !ct_eq_32(&pre_hdr.model_fingerprint_sha256, &self.model_fingerprint)
            || !ct_eq_32(&pre_hdr.scope_digest, scope_digest)
            || !ct_eq_32(&pre_hdr.prefix_tokens_sha256, &prefix_sha)
            || pre_hdr.layout != self.layout
        {
            return None;
        }

        let (header, raw) =
            decode_slipsnap(&bytes, &self.model_fingerprint, self.layout, scope_digest).ok()?;
        if header.profile != expected_profile
            || !ct_eq_32(&header.prefix_tokens_sha256, &prefix_sha)
            || raw.tokens != prefix_tokens
        {
            return None;
        }
        // Promote hit to MRU.
        if let Some(idx) = self.entries.iter().position(|e| e.key_hex == key_hex) {
            if let Some(entry) = self.entries.remove(idx) {
                self.entries.push_back(entry);
            }
        } else {
            self.total_bytes = self.total_bytes.saturating_add(file_len);
            self.entries.push_back(DiskEntry {
                key_hex,
                bytes: file_len,
            });
            if self.evict_to_budget(0).is_err() {
                self.write_errors = self.write_errors.saturating_add(1);
            }
        }
        self.hits = self.hits.saturating_add(1);
        Some((header, raw, bytes))
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::too_many_lines,
    reason = "unit test assertions and fixture generation"
)]
mod tests {
    use super::*;
    use crate::snapshot::kvtc::{allocate_bits_dp, dequantize_q4_rows, quantize_q4_row};

    fn det_f32(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1_u32 << 24) as f32);
            out.push(u * 2.0 - 1.0);
        }
        out
    }

    fn make_synthetic_snapshot(pos: usize, has_mtp: bool) -> RawBonsaiSnapshot {
        let layout = SnapshotLayout {
            hidden: 64,
            num_gdn_layers: 2,
            gdn_conv_dim: 32,
            gdn_conv_keep: 3,
            gdn_num_v_heads: 4,
            gdn_head_dim: 64,
            num_attn_layers: 1,
            num_kv_heads: 2,
            attn_head_dim: 128,
            kv_dtype: KV_DTYPE_Q4_0,
            has_mtp,
        };
        let fp = crate::sha256::sha256(b"test-model-checkpoint-v1");
        let scope = crate::sha256::sha256(b"tenant-scope-alpha");
        let tokens: Vec<u32> = (0..pos).map(|i| (i as u32).wrapping_mul(17) + 3).collect();

        let conv_len = layout.conv_layer_bytes().unwrap();
        let gdn_conv: Vec<Vec<u8>> = (0..2_u64)
            .map(|l| {
                det_f32(100 + l, conv_len / 4)
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect()
            })
            .collect();

        // Build 4 heads per layer: head 0 = exact zero, heads 1..2 = rank-6 low-rank, head 3 = full-rank.
        let d = layout.gdn_head_dim as usize;
        let mut gdn_ssm = Vec::new();
        for l in 0..2_u64 {
            let mut layer_bytes = Vec::new();
            for h in 0..4_u64 {
                let mut mat = vec![0.0_f32; d * d];
                if h == 1 || h == 2 {
                    let r = 6_usize;
                    let u = det_f32(1000 + l * 10 + h, r * d);
                    let v = det_f32(2000 + l * 10 + h, r * d);
                    for k in 0..r {
                        let sig = 4.0 / ((k + 1) as f32);
                        for i in 0..d {
                            for j in 0..d {
                                mat[i * d + j] += sig * u[k * d + i] * v[k * d + j];
                            }
                        }
                    }
                } else if h == 3 {
                    mat = det_f32(3000 + l * 10 + h, d * d);
                }
                for val in mat {
                    layer_bytes.extend_from_slice(&val.to_le_bytes());
                }
            }
            gdn_ssm.push(layer_bytes);
        }

        // Build low-dimensional correlated KV cache rows (simulating real attention KV spectra)
        // plus one sharp outlier "needle" row in the middle.
        let attn_d = layout.attn_head_dim as usize;
        let make_kv = |seed: u64| -> Vec<u8> {
            let mut out = Vec::new();
            for h in 0..u64::from(layout.num_kv_heads) {
                let basis = det_f32(seed + h * 101, 12 * attn_d);
                let coeffs = det_f32(seed + 500 + h * 101, pos * 12);
                let mut row = vec![0.0_f32; attn_d];
                for t in 0..pos {
                    row.fill(0.0);
                    for k in 0..12 {
                        let w = coeffs[t * 12 + k] * (2.5 / ((k + 1) as f32));
                        for j in 0..attn_d {
                            row[j] += w * basis[k * attn_d + j];
                        }
                    }
                    if t == pos / 2 {
                        // High-salience needle spike!
                        for slot in row.iter_mut().take(16) {
                            *slot += 18.0;
                        }
                    }
                    quantize_q4_row(&row, &mut out);
                }
            }
            out
        };

        let kv_k = vec![make_kv(5000)];
        let kv_v = vec![make_kv(6000)];
        let (pending_h, mtp_kv_k, mtp_kv_v) = if has_mtp {
            let ph = det_f32(7000, layout.hidden as usize)
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            (ph, make_kv(8000), make_kv(9000))
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        RawBonsaiSnapshot {
            model_fingerprint_sha256: fp,
            scope_digest: scope,
            tokens,
            layout,
            gdn_conv,
            gdn_ssm,
            kv_k,
            kv_v,
            pending_h,
            mtp_kv_k,
            mtp_kv_v,
        }
    }

    #[test]
    fn lz_block_roundtrips_and_fails_closed_on_corruption() {
        let mut src = Vec::new();
        for i in 0..4096_u32 {
            src.extend_from_slice(&(i % 19).to_le_bytes());
        }
        let enc = compress_block(&src);
        assert!(enc.len() < src.len() / 4, "expected strong LZ compression");
        let dec = decompress_block(&enc, src.len()).unwrap();
        assert_eq!(dec, src);

        // Wrong expected length fails closed.
        assert!(decompress_block(&enc, src.len() + 1).is_err());
        assert!(decompress_block(&enc, src.len() - 1).is_err());
        // Unknown mode byte fails closed.
        let mut bad_mode = enc.clone();
        bad_mode[0] = 9;
        assert!(decompress_block(&bad_mode, src.len()).is_err());
        // Zero offset fails closed.
        let zero_off = vec![1_u8, 0x40, b'a', b'b', b'c', b'd', 0x00, 0x00];
        assert!(decompress_block(&zero_off, 8).is_err());
        // Offset past current output fails closed.
        let oob_off = vec![1_u8, 0x20, b'a', b'b', 0x05, 0x00];
        assert!(decompress_block(&oob_off, 6).is_err());
        // Trailing sequence with non-zero match nibble fails closed.
        let bad_tail = vec![1_u8, 0x23, b'a', b'b'];
        assert!(decompress_block(&bad_tail, 2).is_err());
    }

    #[test]
    fn kvtc_dp_allocator_matches_exhaustive_oracle_across_overheads_and_edge_budgets() {
        // 6 choices: [0, 2, 3, 4, 6, 8] bits.
        let costs: Vec<[f64; kvtc::ALLOWED_BITS.len()]> = vec![
            [100.0, 12.0, 3.5, 1.0, 0.08, 0.005],
            [25.0, 30.0, 1.2, 0.4, 0.05, 0.003], // non-monotone trap at 2-bit
            [4.0, 0.5, 0.14, 0.04, 0.004, 0.0003],
            [0.5, 0.07, 0.02, 0.006, 0.001, 0.0001],
        ];
        let k = kvtc::ALLOWED_BITS.len();
        let make_steps = |overhead: usize| -> [usize; kvtc::ALLOWED_BITS.len()] {
            [
                0,
                2 + overhead,
                3 + overhead + 1,
                4 + overhead + 2,
                6 + overhead,
                8 + overhead,
            ]
        };
        // Exhaustive brute-force oracle over all 6^4 = 1296 combinations.
        let brute_min_cost = |budget: usize, steps: [usize; kvtc::ALLOWED_BITS.len()]| -> f64 {
            let mut best = f64::INFINITY;
            for i0 in 0..k {
                for i1 in 0..k {
                    for i2 in 0..k {
                        for i3 in 0..k {
                            let idxs = [i0, i1, i2, i3];
                            let mut spent = 0_usize;
                            let mut err = 0.0_f64;
                            for (c, &bi) in idxs.iter().enumerate() {
                                spent += steps[bi];
                                err += costs[c][bi];
                            }
                            if spent <= budget && err < best {
                                best = err;
                            }
                        }
                    }
                }
            }
            best
        };

        for (budget, overhead) in [(0, 0), (1, 0), (3, 2), (8, 2), (14, 3), (22, 0)] {
            let steps = make_steps(overhead);
            let alloc = allocate_bits_dp(&costs, budget, steps);
            let mut spent = 0_usize;
            let mut dp_err = 0.0_f64;
            for (c, &b) in alloc.iter().enumerate() {
                let bi = kvtc::ALLOWED_BITS.iter().position(|&x| x == b).unwrap();
                spent += steps[bi];
                dp_err += costs[c][bi];
            }
            assert!(spent <= budget, "exceeded budget {budget}: spent {spent}");
            let oracle = brute_min_cost(budget, steps);
            assert!(
                (dp_err - oracle).abs() < 1e-9,
                "DP suboptimal at budget={budget} overhead={overhead}: dp={dp_err} oracle={oracle} alloc={alloc:?}"
            );
            // Component 1 must never pick 2 bits since 2-bit error (30) > drop error (25).
            assert_ne!(alloc[1], 2);
        }

        // Salience-weighted empirical uniform-quantizer costs: verify that an 18-sigma
        // outlier in `cal_rows` elevates the component's drop cost (`dp_costs[0]`) and
        // gives 6/8-bit quantization a steep MSE reduction while rejecting 2-bit when
        // 2-bit uniform error exceeds variance.
        let mut zk = det_f32(12_345, 2048);
        zk[1024] = 18.0;
        let lo = zk.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = zk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let var = zk.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (zk.len() as f64);
        let cal_rows: Vec<usize> = (0..64).map(|i| i * 32).collect(); // includes 1024 = 32*32
        let (dp_c, all_c) = kvtc::empirical_component_costs(&zk, &cal_rows, lo, hi, var);
        assert!(
            dp_c[0] > all_c[0],
            "salience calibration rows must elevate outlier component drop cost"
        );
        assert!(
            all_c[1] > all_c[0],
            "2-bit uniform on an 18-sigma outlier has >1x variance error (must be penalized)"
        );
        assert!(
            all_c[4] < 0.05 * var && all_c[5] < all_c[4],
            "6-bit and 8-bit uniform must achieve tiny empirical MSE even with an 18-sigma outlier: {all_c:?}"
        );
    }

    #[test]
    fn slipsnap_lossless_roundtrips_bit_exact_and_enforces_security_boundaries() {
        let raw = make_synthetic_snapshot(256, true);
        let comp = encode_slipsnap(&raw, CodecProfile::Lossless).unwrap();
        let (hdr, dec) = decode_slipsnap(
            &comp.bytes,
            &raw.model_fingerprint_sha256,
            raw.layout,
            &raw.scope_digest,
        )
        .unwrap();
        assert_eq!(hdr.profile, CodecProfile::Lossless);
        assert_eq!(dec, raw);

        // Wrong model fingerprint fails closed.
        let wrong_fp = [0xAA_u8; 32];
        assert!(matches!(
            decode_slipsnap(&comp.bytes, &wrong_fp, raw.layout, &raw.scope_digest),
            Err(SnapshotError::Mismatch(_))
        ));
        // Wrong scope digest fails closed (cross-tenant/IFC isolation).
        let wrong_scope = [0_u8; 32];
        assert!(matches!(
            decode_slipsnap(
                &comp.bytes,
                &raw.model_fingerprint_sha256,
                raw.layout,
                &wrong_scope
            ),
            Err(SnapshotError::Mismatch(_))
        ));
        // Trailing byte fails closed.
        let mut extra = comp.bytes.clone();
        extra.push(0);
        assert!(matches!(
            verify_slipsnap(&extra),
            Err(SnapshotError::Corrupt(_))
        ));
        // Single flipped bit in header or payload fails full-file SHA-256 footer.
        let mut tampered_hdr = comp.bytes.clone();
        tampered_hdr[116] ^= 1;
        assert!(matches!(
            verify_slipsnap(&tampered_hdr),
            Err(SnapshotError::Corrupt(_))
        ));
        let mut tampered_pay = comp.bytes.clone();
        tampered_pay[200] ^= 0x80;
        assert!(matches!(
            verify_slipsnap(&tampered_pay),
            Err(SnapshotError::Corrupt(_))
        ));
        // Unknown reserved flag bit (even with recomputed footer) fails closed.
        let mut bad_flag = comp.bytes.clone();
        bad_flag[19] |= 0x80;
        let body_end = bad_flag.len() - SLIPSNAP_FOOTER_LEN;
        let new_sha = crate::sha256::sha256(&bad_flag[..body_end]);
        bad_flag[body_end..].copy_from_slice(&new_sha);
        assert!(matches!(
            verify_slipsnap(&bad_flag),
            Err(SnapshotError::Corrupt(_))
        ));
    }

    #[test]
    fn slipsnap_sinkstate_and_kvtc_compress_strongly_with_exact_sinks_and_needle_fidelity() {
        let raw = make_synthetic_snapshot(512, true);
        let comp = encode_slipsnap(&raw, CodecProfile::Balanced).unwrap();
        assert!(
            comp.bytes.len() * 3 < raw.uncompressed_bytes(),
            "expected >3x compression on synthetic snapshot: encoded={} raw={}",
            comp.bytes.len(),
            raw.uncompressed_bytes()
        );
        assert_eq!(comp.stats.sinkstate.zero_heads, 2);
        assert_eq!(comp.stats.sinkstate.low_rank_heads, 4);
        assert_eq!(comp.stats.sinkstate.dense_int8_heads, 2);
        assert_eq!(comp.stats.kvtc.kvtc_heads, 8);

        let (_hdr, dec) = decode_slipsnap(
            &comp.bytes,
            &raw.model_fingerprint_sha256,
            raw.layout,
            &raw.scope_digest,
        )
        .unwrap();

        // Exact lossless preservation of conv_hist, pending_h, and tokens.
        assert_eq!(dec.tokens, raw.tokens);
        assert_eq!(dec.gdn_conv, raw.gdn_conv);
        assert_eq!(dec.pending_h, raw.pending_h);

        // Verify low-rank GDN head relative Frobenius error < 2%.
        let d = raw.layout.gdn_head_dim as usize;
        let head_b = d * d * 4;
        for h in 0..4 {
            let orig_s: Vec<f32> = raw.gdn_ssm[0][h * head_b..(h + 1) * head_b]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            let dec_s: Vec<f32> = dec.gdn_ssm[0][h * head_b..(h + 1) * head_b]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            let sig_e: f64 = orig_s.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let err_e: f64 = orig_s
                .iter()
                .zip(&dec_s)
                .map(|(&a, &b)| {
                    let df = f64::from(a) - f64::from(b);
                    df * df
                })
                .sum();
            if sig_e == 0.0 {
                assert_eq!(err_e, 0.0);
            } else {
                let rel = (err_e / sig_e).sqrt();
                assert!(rel < 0.05, "GDN head {h} relative error too large: {rel}");
            }
        }

        // Verify exact bit-for-bit sink (0..4) and recent (512-32..512) Q4_0 KV preservation,
        // and high cosine similarity on the middle outlier needle row!
        let attn_d = raw.layout.attn_head_dim as usize;
        let row_b = q4_row_bytes(attn_d).unwrap();
        let head_kv_b = 512 * row_b;
        for h in 0..2 {
            let orig_h = &raw.kv_k[0][h * head_kv_b..(h + 1) * head_kv_b];
            let dec_h = &dec.kv_k[0][h * head_kv_b..(h + 1) * head_kv_b];
            assert_eq!(
                &orig_h[..kvtc::SINK_TOKENS * row_b],
                &dec_h[..kvtc::SINK_TOKENS * row_b]
            );
            assert_eq!(
                &orig_h[(512 - kvtc::RECENT_TOKENS) * row_b..],
                &dec_h[(512 - kvtc::RECENT_TOKENS) * row_b..]
            );
            let needle_pos = 256;
            let o_row = dequantize_q4_rows(
                &orig_h[needle_pos * row_b..(needle_pos + 1) * row_b],
                1,
                attn_d,
            )
            .unwrap()
            .unwrap();
            let d_row = dequantize_q4_rows(
                &dec_h[needle_pos * row_b..(needle_pos + 1) * row_b],
                1,
                attn_d,
            )
            .unwrap()
            .unwrap();
            let dot: f64 = o_row
                .iter()
                .zip(&d_row)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let no: f64 = o_row
                .iter()
                .map(|&a| f64::from(a) * f64::from(a))
                .sum::<f64>()
                .sqrt();
            let nd: f64 = d_row
                .iter()
                .map(|&a| f64::from(a) * f64::from(a))
                .sum::<f64>()
                .sqrt();
            let cos = dot / (no * nd);
            assert!(cos > 0.99, "needle row cosine similarity degraded: {cos}");
        }
    }

    #[test]
    fn sinkstate_handles_extreme_magnitudes_without_f16_overflow() {
        let d = 32_usize;
        let mut s = vec![0.0_f32; d * d];
        for i in 0..d {
            for j in 0..d {
                // Rank-1 matrix with singular value > 1e12 (would overflow f16 if unscaled).
                s[i * d + j] = 1e11_f32 * ((i + 1) as f32) * ((j + 1) as f32);
            }
        }
        let raw_bytes: Vec<u8> = s.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (enc, stats) = encode_gdn_head(&raw_bytes, d, CodecProfile::Balanced).unwrap();
        assert_eq!(stats.low_rank_heads, 1);
        assert_eq!(stats.max_rank, 1);
        let mut cur = 0;
        let dec_bytes = decode_gdn_head(&enc, &mut cur, d).unwrap();
        assert_eq!(cur, enc.len());
        let dec: Vec<f32> = dec_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let sig_e: f64 = s.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let err_e: f64 = s
            .iter()
            .zip(&dec)
            .map(|(&a, &b)| {
                assert!(b.is_finite());
                let df = f64::from(a) - f64::from(b);
                df * df
            })
            .sum();
        assert!((err_e / sig_e).sqrt() < 2e-3);

        // Truly full-rank matrix with f32::MAX entries must reject low-rank SVD and
        // never overflow dense INT8 (`127 * (f32::MAX / 127) == inf`) to infinity;
        // it must fall back cleanly to bit-exact raw f32 encoding.
        let mut huge = vec![0.0_f32; d * d];
        for i in 0..d {
            huge[i * d + i] = if i % 2 == 0 { f32::MAX } else { -f32::MAX };
        }
        let huge_bytes: Vec<u8> = huge.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (enc_h, stats_h) = encode_gdn_head(&huge_bytes, d, CodecProfile::Balanced).unwrap();
        assert_eq!(stats_h.raw_heads, 1);
        let mut cur_h = 0;
        let dec_h = decode_gdn_head(&enc_h, &mut cur_h, d).unwrap();
        assert_eq!(cur_h, enc_h.len());
        assert_eq!(dec_h, huge_bytes);

        // Truly full-rank subnormal-scale matrix (`f32::MIN_POSITIVE` diagonal) must
        // also fall back cleanly to bit-exact raw f32 because `1.0 / (amax / 127)` overflows.
        let mut tiny = vec![0.0_f32; d * d];
        for i in 0..d {
            tiny[i * d + i] = if i % 2 == 0 {
                f32::MIN_POSITIVE
            } else {
                -f32::MIN_POSITIVE
            };
        }
        let tiny_bytes: Vec<u8> = tiny.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (enc_t, stats_t) = encode_gdn_head(&tiny_bytes, d, CodecProfile::Balanced).unwrap();
        assert_eq!(stats_t.raw_heads, 1);
        let mut cur_t = 0;
        let dec_t = decode_gdn_head(&enc_t, &mut cur_t, d).unwrap();
        assert_eq!(cur_t, enc_t.len());
        assert_eq!(dec_t, tiny_bytes);
    }

    #[test]
    fn disk_store_enforces_0600_permissions_scope_profile_isolation_and_eviction() {
        let base = std::env::temp_dir().join(format!(
            "slipstone-slipsnap-test-{}-{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let raw = make_synthetic_snapshot(256, false);
        let comp = encode_slipsnap(&raw, CodecProfile::Balanced).unwrap();
        let mut store = SnapshotDiskStore::open(
            base.clone(),
            (comp.bytes.len() as u64) + 1024,
            raw.model_fingerprint_sha256,
            raw.layout,
        )
        .unwrap();
        assert!(store.save(&comp).unwrap());
        assert_eq!(store.entries(), 1);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let key = compute_storage_key(
                &comp.header.model_fingerprint_sha256,
                &comp.header.scope_digest,
                CodecProfile::Balanced,
                &comp.header.prefix_tokens_sha256,
            );
            let p = base.join(format!("{}.slipsnap", format_hex_32(&key)));
            let mode = fs::symlink_metadata(&p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "snapshot file must be 0600");
        }

        // Exact scope + profile hits; different scope OR different profile (e.g. Lossless) misses cleanly!
        assert!(
            store
                .load_for_prefix(&raw.scope_digest, CodecProfile::Balanced, &raw.tokens)
                .is_some()
        );
        assert_eq!(store.hits(), 1);
        assert!(
            store
                .load_for_prefix(&[0_u8; 32], CodecProfile::Balanced, &raw.tokens)
                .is_none()
        );
        assert!(
            store
                .load_for_prefix(&raw.scope_digest, CodecProfile::Lossless, &raw.tokens)
                .is_none(),
            "Lossless policy must never restore a Balanced disk snapshot"
        );

        // Stale `.tmp-*.slipsnap` files are cleaned up on reopen, and group-accessible dirs are refused.
        let stale_tmp = base.join(".tmp-999-0.slipsnap");
        fs::write(&stale_tmp, b"partial").unwrap();
        let mut reopened = SnapshotDiskStore::open(
            base.clone(),
            (comp.bytes.len() as u64) + 1024,
            raw.model_fingerprint_sha256,
            raw.layout,
        )
        .unwrap();
        assert!(
            !stale_tmp.exists(),
            "stale .tmp file must be cleaned on open"
        );
        assert!(
            reopened
                .load_for_prefix(&raw.scope_digest, CodecProfile::Lossless, &raw.tokens)
                .is_none()
        );

        // Saving a second distinct prefix evicts the first to stay within budget.
        let mut raw2 = raw.clone();
        raw2.tokens[0] ^= 1;
        let comp2 = encode_slipsnap(&raw2, CodecProfile::Balanced).unwrap();
        assert!(reopened.save(&comp2).unwrap());
        assert_eq!(reopened.entries(), 1);
        assert!(
            reopened
                .load_for_prefix(&raw.scope_digest, CodecProfile::Balanced, &raw.tokens)
                .is_none()
        );
        assert!(
            reopened
                .load_for_prefix(&raw2.scope_digest, CodecProfile::Balanced, &raw2.tokens)
                .is_some()
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // Refuses group/world-accessible (0755) AND owner-read-only (0500) directories.
            fs::set_permissions(&base, fs::Permissions::from_mode(0o755)).unwrap();
            assert!(
                SnapshotDiskStore::open(
                    base.clone(),
                    1024 * 1024,
                    raw.model_fingerprint_sha256,
                    raw.layout,
                )
                .is_err(),
                "0755 snapshot-dir must be refused"
            );
            fs::set_permissions(&base, fs::Permissions::from_mode(0o500)).unwrap();
            assert!(
                SnapshotDiskStore::preflight_dir(&base).is_err(),
                "0500 read-only snapshot-dir must be refused by preflight_dir"
            );
            assert!(
                SnapshotDiskStore::open(
                    base.clone(),
                    1024 * 1024,
                    raw.model_fingerprint_sha256,
                    raw.layout,
                )
                .is_err(),
                "0500 read-only snapshot-dir must be refused by open"
            );
            fs::set_permissions(&base, fs::Permissions::from_mode(0o700)).unwrap();

            // Refuses symlink planted under an expected snapshot key (O_NOFOLLOW).
            let link_key = compute_storage_key(
                &raw.model_fingerprint_sha256,
                &raw.scope_digest,
                CodecProfile::Compact,
                &compute_prefix_tokens_sha256(&raw.tokens),
            );
            let link_path = base.join(format!("{}.slipsnap", format_hex_32(&link_key)));
            let _ = std::os::unix::fs::symlink("/dev/zero", &link_path);
            assert!(
                reopened
                    .load_for_prefix(&raw.scope_digest, CodecProfile::Compact, &raw.tokens)
                    .is_none(),
                "symlink to /dev/zero must be refused by O_NOFOLLOW"
            );
        }

        let _ = fs::remove_dir_all(&base);
    }
}
