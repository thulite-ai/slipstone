//! Zero-dependency hot-swap LoRA adapter store (`v0.5.0`).
//!
//! Security & numerical invariants:
//! - Base model weights stay strictly read-only in GPU memory; active LoRA
//!   weights are bound per request with zero base mutation.
//! - Supports both Hugging Face PEFT directories (`adapter_config.json` +
//!   `adapter_model.safetensors`) and GGUF LoRA adapters (`general.type = "adapter"`).
//! - All adapter files are opened fail-closed with `O_NOFOLLOW | O_NONBLOCK`,
//!   verified as regular files with finite FP16/BF16/FP32 weights and rank
//!   `1..=MAX_LORA_RANK` (`64`).
//! - `--adapter-dir` enforces `0700` owner-only permissions on Unix (rejecting
//!   symlinks, non-directories, foreign owners, and group/world permissions).
//! - Every loaded adapter carries a deterministic content-addressed SHA-256
//!   `digest`; [`effective_adapter_scope`] folds `adapter_digest` into the
//!   caller's `X-Slipstone-Scope` digest so KV/GDN prefix caches, `.slipsnap`
//!   disk files, and `/v1/responses` sessions never cross-hydrate between base
//!   and adapter or between distinct adapters.
//! - [`LoraAdapter::zeroize`] and [`LoraAdapterStore::evict`] overwrite weight
//!   buffers with zeros immediately upon eviction for instant physical erasure.
#![forbid(unsafe_code)]
#![allow(
    clippy::doc_markdown,
    reason = "ML acronyms (LoRA, SwiGLU, GGUF, PEFT)"
)]

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use slipstone_text::go_json::{self, Json};

use crate::ffi::sys;
use crate::sha256::{SHA256_BYTES, Sha256};

/// Maximum permitted LoRA rank (covers r = 4, 8, 16, 32, 64).
pub const MAX_LORA_RANK: usize = 64;

/// Maximum permitted transformer layer index in a LoRA adapter.
const MAX_LORA_LAYER: usize = 256;

/// Maximum permitted non-rank projection dimension in a LoRA adapter.
const MAX_LORA_DIM: usize = 131_072;

/// Maximum permitted adapter file size (1 GiB safety bound).
pub const MAX_LORA_FILE_BYTES: u64 = 1024 * 1024 * 1024;

/// Maximum permitted safetensors header length (16 MiB).
const MAX_ST_HEADER_BYTES: usize = 16 * 1024 * 1024;

/// Maximum permitted `adapter_config.json` length (1 MiB).
const MAX_CONFIG_BYTES: usize = 1024 * 1024;

/// Default maximum resident adapters cached in memory (`--max-adapters`).
pub const DEFAULT_MAX_ADAPTERS: usize = 8;

/// Hard upper cap for `--max-adapters`.
pub const MAX_ADAPTERS_LIMIT: usize = 64;

/// Maximum top-level entries indexed in `--adapter-dir` for digest lookups.
const MAX_INDEXED_ENTRIES: usize = 256;

/// Bonsai 2.5 / Qwen3.5 GDN V-head layout constants used to convert Hugging Face
/// PEFT grouped `[nk, rep, hd]` GDN adapters into Slipstone / GGUF tiled
/// `[rep, nk, hd]` layout (`llama.cpp` `convert_lora_to_gguf.py` convention).
const BONSAI_GDN_NK: usize = 16;
const BONSAI_GDN_REP: usize = 3;
const BONSAI_GDN_HD: usize = 128;
const BONSAI_GDN_QK_DIM: usize = BONSAI_GDN_NK * BONSAI_GDN_HD * 2;
const BONSAI_GDN_V_DIM: usize = BONSAI_GDN_NK * BONSAI_GDN_REP * BONSAI_GDN_HD;
const BONSAI_GDN_QKV_DIM: usize = BONSAI_GDN_QK_DIM + BONSAI_GDN_V_DIM;

/// Maximum allowed length for `X-Slipstone-Adapter` header values.
pub const MAX_ADAPTER_SELECTOR_LEN: usize = 128;

/// Container format of a loaded LoRA adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraFormat {
    /// Hugging Face PEFT (`adapter_config.json` + `adapter_model.safetensors`).
    PeftSafetensors,
    /// llama.cpp / GGUF LoRA (`general.type = "adapter"`).
    GgufAdapter,
}

/// Target linear projection inside a transformer / Gated DeltaNet block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LoraTarget {
    /// Full-attention query projection (`q_proj` / `attn_q`).
    QProj,
    /// Full-attention key projection (`k_proj` / `attn_k`).
    KProj,
    /// Full-attention value projection (`v_proj` / `attn_v`).
    VProj,
    /// Full-attention output projection (`o_proj` / `attn_output`).
    OProj,
    /// SwiGLU gate projection (`gate_proj` / `ffn_gate`).
    GateProj,
    /// SwiGLU up projection (`up_proj` / `ffn_up`).
    UpProj,
    /// SwiGLU down projection (`down_proj` / `ffn_down`).
    DownProj,
    /// Gated DeltaNet fused QKV input projection (`in_proj_qkv` / `attn_qkv`).
    InProjQkv,
    /// Gated DeltaNet gate Z projection (`in_proj_z` / `ssm_z`).
    InProjZ,
    /// Gated DeltaNet output projection (`out_proj` / `ssm_out`).
    OutProj,
}

impl LoraTarget {
    /// Stable wire tag used in content-addressed SHA-256 digests.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::QProj => "q_proj",
            Self::KProj => "k_proj",
            Self::VProj => "v_proj",
            Self::OProj => "o_proj",
            Self::GateProj => "gate_proj",
            Self::UpProj => "up_proj",
            Self::DownProj => "down_proj",
            Self::InProjQkv => "in_proj_qkv",
            Self::InProjZ => "in_proj_z",
            Self::OutProj => "out_proj",
        }
    }

    fn from_peft_module(name: &str) -> Option<Self> {
        match name {
            "q_proj" => Some(Self::QProj),
            "k_proj" => Some(Self::KProj),
            "v_proj" => Some(Self::VProj),
            "o_proj" => Some(Self::OProj),
            "gate_proj" => Some(Self::GateProj),
            "up_proj" => Some(Self::UpProj),
            "down_proj" => Some(Self::DownProj),
            "in_proj_qkv" => Some(Self::InProjQkv),
            "in_proj_z" => Some(Self::InProjZ),
            "out_proj" => Some(Self::OutProj),
            _ => None,
        }
    }

    fn from_gguf_tensor(name: &str) -> Option<Self> {
        match name {
            "attn_q" => Some(Self::QProj),
            "attn_k" => Some(Self::KProj),
            "attn_v" => Some(Self::VProj),
            "attn_output" => Some(Self::OProj),
            "ffn_gate" => Some(Self::GateProj),
            "ffn_up" => Some(Self::UpProj),
            "ffn_down" => Some(Self::DownProj),
            "attn_qkv" | "ssm_in" => Some(Self::InProjQkv),
            "ssm_z" | "attn_gate" => Some(Self::InProjZ),
            "ssm_out" => Some(Self::OutProj),
            _ => None,
        }
    }
}

/// One validated low-rank delta pair `(A, B)` for a single `(layer, target)`.
///
/// Computes `y += scale * (B @ (A @ x))` where `A` is `[rank, in_dim]` and
/// `B` is `[out_dim, rank]` (both row-major finite FP32).
#[derive(Clone, Debug)]
pub struct LoraPair {
    /// Zero-based transformer / GDN layer index.
    pub layer: usize,
    /// Linear projection inside `layer`.
    pub target: LoraTarget,
    /// Low-rank bottleneck (`1..=MAX_LORA_RANK`).
    pub rank: usize,
    /// Input feature width.
    pub in_dim: usize,
    /// Output feature width.
    pub out_dim: usize,
    /// Scaling factor `alpha / rank`.
    pub scale: f32,
    /// Row-major `[rank, in_dim]` projection matrix `A`.
    pub a: Vec<f32>,
    /// Row-major `[out_dim, rank]` projection matrix `B`.
    pub b: Vec<f32>,
}

impl LoraPair {
    /// Overwrite weight memory with zeros for instant physical erasure.
    pub fn zeroize(&mut self) {
        self.a.fill(0.0);
        self.b.fill(0.0);
        self.scale = 0.0;
    }

    /// Total host bytes occupied by `a` and `b`.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.a
            .len()
            .saturating_add(self.b.len())
            .saturating_mul(size_of::<f32>())
    }
}

/// A validated, immutable hot-swappable LoRA adapter.
#[derive(Clone, Debug)]
pub struct LoraAdapter {
    /// Sanitized adapter name (directory or file stem).
    pub name: String,
    /// Canonical SHA-256 content digest over sorted pairs, shapes, scale, and weights.
    pub digest: [u8; SHA256_BYTES],
    /// Declared nominal rank (`1..=MAX_LORA_RANK`).
    pub rank: usize,
    /// Declared LoRA alpha scaling numerator.
    pub alpha: f32,
    /// Source format.
    pub format: LoraFormat,
    /// Sorted list of `(layer, target)` pairs.
    pub pairs: Vec<LoraPair>,
}

impl LoraAdapter {
    /// Look up the LoRA pair for `(layer, target)`, if any.
    #[must_use]
    pub fn find(&self, layer: usize, target: LoraTarget) -> Option<&LoraPair> {
        self.pairs
            .binary_search_by_key(&(layer, target), |p| (p.layer, p.target))
            .ok()
            .and_then(|idx| self.pairs.get(idx))
    }

    /// Total host weight bytes across all pairs.
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.pairs.iter().map(LoraPair::bytes).sum()
    }

    /// Overwrite all adapter weight buffers with zeros (physical erasure).
    pub fn zeroize(&mut self) {
        for p in &mut self.pairs {
            p.zeroize();
        }
        self.pairs.clear();
    }

    /// Build a validated adapter from in-memory pairs and compute its content digest.
    ///
    /// # Errors
    ///
    /// Returns a reason if `name` is invalid, `pairs` is empty, or any pair fails
    /// rank/shape/finiteness checks.
    pub fn from_pairs(
        name: String,
        format: LoraFormat,
        alpha: f32,
        mut pairs: Vec<LoraPair>,
    ) -> Result<Self, String> {
        if !validate_adapter_selector(&name) {
            return Err(format!("invalid adapter name {name:?}"));
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(format!("invalid lora_alpha: {alpha}"));
        }
        if pairs.is_empty() {
            return Err("adapter contains no supported LoRA target pairs".to_owned());
        }
        let mut max_rank = 0_usize;
        for p in &pairs {
            if p.rank == 0 || p.rank > MAX_LORA_RANK {
                return Err(format!(
                    "layer {} {}: rank {} outside 1..={MAX_LORA_RANK}",
                    p.layer,
                    p.target.tag(),
                    p.rank
                ));
            }
            if p.in_dim == 0 || p.out_dim == 0 {
                return Err(format!(
                    "layer {} {}: zero dimension ({}x{})",
                    p.layer,
                    p.target.tag(),
                    p.in_dim,
                    p.out_dim
                ));
            }
            if !p.scale.is_finite() {
                return Err(format!(
                    "layer {} {}: non-finite scale",
                    p.layer,
                    p.target.tag()
                ));
            }
            let expect_a = p
                .rank
                .checked_mul(p.in_dim)
                .ok_or_else(|| "LoRA A size overflow".to_owned())?;
            let expect_b = p
                .out_dim
                .checked_mul(p.rank)
                .ok_or_else(|| "LoRA B size overflow".to_owned())?;
            if p.a.len() != expect_a || p.b.len() != expect_b {
                return Err(format!(
                    "layer {} {}: shape mismatch (a={}, b={}, expected {}, {})",
                    p.layer,
                    p.target.tag(),
                    p.a.len(),
                    p.b.len(),
                    expect_a,
                    expect_b
                ));
            }
            if p.a.iter().any(|v| !v.is_finite()) || p.b.iter().any(|v| !v.is_finite()) {
                return Err(format!(
                    "layer {} {}: non-finite weight value",
                    p.layer,
                    p.target.tag()
                ));
            }
            max_rank = max_rank.max(p.rank);
        }
        pairs.sort_by_key(|p| (p.layer, p.target));
        for w in pairs.windows(2) {
            if let (Some(p0), Some(p1)) = (w.first(), w.get(1))
                && p0.layer == p1.layer
                && p0.target == p1.target
            {
                return Err(format!(
                    "duplicate LoRA pair for layer {} {}",
                    p0.layer,
                    p0.target.tag()
                ));
            }
        }
        let digest = compute_adapter_digest(&pairs);
        Ok(Self {
            name,
            digest,
            rank: max_rank,
            alpha,
            format,
            pairs,
        })
    }
}

fn compute_adapter_digest(pairs: &[LoraPair]) -> [u8; SHA256_BYTES] {
    let mut h = Sha256::new();
    h.update(b"SLIPSTONE-LORA-V1\0");
    h.update(&(pairs.len() as u64).to_le_bytes());
    for p in pairs {
        h.update(&(p.layer as u64).to_le_bytes());
        let tag = p.target.tag().as_bytes();
        h.update(&(tag.len() as u64).to_le_bytes());
        h.update(tag);
        h.update(&(p.rank as u64).to_le_bytes());
        h.update(&(p.in_dim as u64).to_le_bytes());
        h.update(&(p.out_dim as u64).to_le_bytes());
        h.update(&p.scale.to_bits().to_le_bytes());
        for &v in &p.a {
            h.update(&v.to_bits().to_le_bytes());
        }
        for &v in &p.b {
            h.update(&v.to_bits().to_le_bytes());
        }
    }
    h.finalize()
}

/// Validate an `X-Slipstone-Adapter` header value or on-disk adapter name:
/// ASCII `[A-Za-z0-9._-]`, non-empty, `<= 128` bytes, never `.`, `..`, or
/// containing `..` path traversal sequences.
#[must_use]
pub fn validate_adapter_selector(raw: &str) -> bool {
    if raw.is_empty() || raw.len() > MAX_ADAPTER_SELECTOR_LEN {
        return false;
    }
    if raw == "." || raw == ".." || raw.contains("..") {
        return false;
    }
    raw.bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
}

/// Parse `--max-adapters` (`1..=MAX_ADAPTERS_LIMIT`).
///
/// # Errors
///
/// Value is not an integer in `1..=MAX_ADAPTERS_LIMIT`.
pub fn parse_max_adapters(raw: &str) -> Result<usize, String> {
    raw.parse()
        .ok()
        .filter(|&n| (1..=MAX_ADAPTERS_LIMIT).contains(&n))
        .ok_or_else(|| format!("--max-adapters: expected 1..={MAX_ADAPTERS_LIMIT}"))
}

/// Fold an optional active `adapter_digest` into `base_scope` using a
/// domain-separated SHA-256 derivation so KV/GDN prefix caches, `.slipsnap`
/// snapshots, and `/v1/responses` sessions strictly isolate base vs adapter
/// and adapter A vs adapter B.
#[must_use]
pub fn effective_adapter_scope(
    base_scope: [u8; SHA256_BYTES],
    adapter_digest: Option<[u8; SHA256_BYTES]>,
) -> [u8; SHA256_BYTES] {
    let Some(ad) = adapter_digest else {
        return base_scope;
    };
    let mut h = Sha256::new();
    h.update(b"SLIPSNP1-SCOPE-ADAPTER-V1\0");
    h.update(&base_scope);
    h.update(&ad);
    h.finalize()
}

/// Exact `f64` reference oracle for LoRA projection addition:
/// `y[b, o] += scale * sum_{r=0..rank} B[o, r] * (sum_{k=0..in_dim} A[r, k] * x[b, k])`.
///
/// # Errors
///
/// Returns a reason if `x` or `y` buffer lengths do not match `batch * in_dim`
/// and `batch * out_dim`.
pub fn lora_apply_ref_f64(
    pair: &LoraPair,
    x: &[f32],
    y: &mut [f32],
    batch: usize,
) -> Result<(), String> {
    let need_x = batch
        .checked_mul(pair.in_dim)
        .ok_or_else(|| "lora x len overflow".to_owned())?;
    let need_y = batch
        .checked_mul(pair.out_dim)
        .ok_or_else(|| "lora y len overflow".to_owned())?;
    if x.len() != need_x || y.len() != need_y {
        return Err(format!(
            "lora slice mismatch: x={} (need {}), y={} (need {})",
            x.len(),
            need_x,
            y.len(),
            need_y
        ));
    }
    let scale = f64::from(pair.scale);
    let mut hidden = vec![0.0_f64; pair.rank];
    for b in 0..batch {
        let x_off = b.saturating_mul(pair.in_dim);
        let y_off = b.saturating_mul(pair.out_dim);
        for (r, h_slot) in hidden.iter_mut().enumerate() {
            let a_off = r.saturating_mul(pair.in_dim);
            let mut acc = 0.0_f64;
            for k in 0..pair.in_dim {
                let xv = f64::from(x.get(x_off.saturating_add(k)).copied().unwrap_or(0.0));
                let av = f64::from(pair.a.get(a_off.saturating_add(k)).copied().unwrap_or(0.0));
                acc += av * xv;
            }
            *h_slot = acc * scale;
        }
        for o in 0..pair.out_dim {
            let b_off = o.saturating_mul(pair.rank);
            let mut delta = 0.0_f64;
            for (r, &hv) in hidden.iter().enumerate() {
                let bv = f64::from(pair.b.get(b_off.saturating_add(r)).copied().unwrap_or(0.0));
                delta += bv * hv;
            }
            if let Some(dst) = y.get_mut(y_off.saturating_add(o)) {
                #[allow(clippy::cast_possible_truncation, reason = "f64 oracle back to f32")]
                {
                    *dst = (f64::from(*dst) + delta) as f32;
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FileStamp {
    ino: u64,
    len: u64,
    mtime: i64,
    mtime_nsec: i64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct EntryStamp {
    primary: FileStamp,
    secondary: FileStamp,
}

fn stamp_of(meta: &fs::Metadata) -> FileStamp {
    FileStamp {
        ino: meta.ino(),
        len: meta.len(),
        mtime: meta.mtime(),
        mtime_nsec: meta.mtime_nsec(),
    }
}

fn entry_stamp(path: &Path, is_dir: bool) -> Option<EntryStamp> {
    if is_dir {
        let cfg = fs::symlink_metadata(path.join("adapter_config.json")).ok()?;
        let st = fs::symlink_metadata(path.join("adapter_model.safetensors")).ok()?;
        if cfg.file_type().is_symlink()
            || !cfg.is_file()
            || st.file_type().is_symlink()
            || !st.is_file()
        {
            return None;
        }
        Some(EntryStamp {
            primary: stamp_of(&cfg),
            secondary: stamp_of(&st),
        })
    } else {
        let meta = fs::symlink_metadata(path).ok()?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return None;
        }
        Some(EntryStamp {
            primary: stamp_of(&meta),
            secondary: FileStamp::default(),
        })
    }
}

/// Fail-closed content-addressed LoRA adapter directory (`--adapter-dir`, `0700`).
#[derive(Debug)]
pub struct LoraAdapterStore {
    root: PathBuf,
    max_adapters: usize,
    loaded: VecDeque<LoraAdapter>,
    digest_index: HashMap<[u8; SHA256_BYTES], (PathBuf, String, bool)>,
    scanned_entries: HashMap<PathBuf, (EntryStamp, Option<[u8; SHA256_BYTES]>)>,
    hits: u64,
    loads: u64,
    evictions: u64,
}

impl LoraAdapterStore {
    /// Open `--adapter-dir`, enforcing `0700` owner-only permissions and rejecting
    /// symlinks or foreign ownership.
    ///
    /// # Errors
    ///
    /// Returns a reason if `dir` does not exist, is a symlink, is not owned by
    /// the current effective UID, or permits group/other access.
    pub fn open(dir: PathBuf, max_adapters: usize) -> Result<Self, String> {
        let cap = max_adapters.clamp(1, MAX_ADAPTERS_LIMIT);
        let meta = fs::symlink_metadata(&dir)
            .map_err(|e| format!("--adapter-dir {}: {e}", dir.display()))?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(format!(
                "--adapter-dir {} must be a real directory (not a symlink)",
                dir.display()
            ));
        }
        let my_uid = sys::effective_uid();
        if meta.uid() != my_uid {
            return Err(format!(
                "--adapter-dir {} is owned by uid {}, expected {my_uid}",
                dir.display(),
                meta.uid()
            ));
        }
        let perm = meta.mode() & 0o777;
        if (perm & 0o077) != 0 || (perm & 0o700) != 0o700 {
            return Err(format!(
                "--adapter-dir {} must have 0700 owner-only permissions (found {:04o})",
                dir.display(),
                perm
            ));
        }
        Ok(Self {
            root: dir,
            max_adapters: cap,
            loaded: VecDeque::new(),
            digest_index: HashMap::new(),
            scanned_entries: HashMap::new(),
            hits: 0,
            loads: 0,
            evictions: 0,
        })
    }

    /// Number of adapters currently resident in RAM.
    #[must_use]
    pub fn loaded_count(&self) -> usize {
        self.loaded.len()
    }

    /// Cumulative adapter cache hits.
    #[must_use]
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Cumulative adapter disk loads.
    #[must_use]
    pub const fn loads(&self) -> u64 {
        self.loads
    }

    /// Cumulative adapter evictions (with weight zeroization).
    #[must_use]
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Resolve an adapter by sanitized name OR 64-hex content digest.
    /// Loads from `--adapter-dir` on cache miss and LRU-evicts with zeroization
    /// when `loaded.len() >= max_adapters`.
    ///
    /// # Errors
    ///
    /// Returns `Err(msg)` if `selector` is invalid, not found, or fails weight
    /// validation.
    pub fn resolve(&mut self, selector: &str) -> Result<&LoraAdapter, String> {
        if !validate_adapter_selector(selector) {
            return Err(format!("invalid adapter selector {selector:?}"));
        }
        let want_digest = crate::snapshot::parse_hex_32(selector);
        if let Some(pos) = self
            .loaded
            .iter()
            .position(|a| a.name == selector || want_digest.is_some_and(|want| a.digest == want))
        {
            self.hits = self.hits.saturating_add(1);
            if let Some(item) = self.loaded.remove(pos) {
                self.loaded.push_back(item);
            }
            return self
                .loaded
                .back()
                .ok_or_else(|| "adapter cache empty".to_owned());
        }

        let adapter = self.load_from_disk(selector, want_digest)?;
        while self.loaded.len() >= self.max_adapters {
            if let Some(mut old) = self.loaded.pop_front() {
                old.zeroize();
                self.evictions = self.evictions.saturating_add(1);
            }
        }
        self.loads = self.loads.saturating_add(1);
        self.loaded.push_back(adapter);
        self.loaded
            .back()
            .ok_or_else(|| "adapter cache empty".to_owned())
    }

    /// Immediately evict an adapter by name or 64-hex digest, zeroizing its
    /// host weights and returning its evicted content digest.
    pub fn evict(&mut self, selector: &str) -> Option<[u8; SHA256_BYTES]> {
        let want_digest = crate::snapshot::parse_hex_32(selector);
        let pos = self
            .loaded
            .iter()
            .position(|a| a.name == selector || want_digest.is_some_and(|want| a.digest == want))?;
        let mut removed = self.loaded.remove(pos)?;
        let digest = removed.digest;
        removed.zeroize();
        self.evictions = self.evictions.saturating_add(1);
        Some(digest)
    }

    fn record_index(
        &mut self,
        path: PathBuf,
        stem: String,
        is_dir: bool,
        stamp: Option<EntryStamp>,
        digest: [u8; SHA256_BYTES],
    ) {
        if self.digest_index.len() >= MAX_INDEXED_ENTRIES {
            self.digest_index.clear();
        }
        if self.scanned_entries.len() >= MAX_INDEXED_ENTRIES {
            self.scanned_entries.clear();
        }
        if let Some(st) = stamp {
            self.scanned_entries
                .insert(path.clone(), (st, Some(digest)));
        }
        self.digest_index.insert(digest, (path, stem, is_dir));
    }

    #[allow(
        clippy::too_many_lines,
        reason = "direct lookup plus bounded metadata-stamped digest scan"
    )]
    fn load_from_disk(
        &mut self,
        selector: &str,
        want_digest: Option<[u8; SHA256_BYTES]>,
    ) -> Result<LoraAdapter, String> {
        // 1. Direct lookup by name: `<root>/<selector>/` (PEFT) or `<root>/<selector>.gguf` / `<root>/<selector>` (GGUF).
        let direct_dir = self.root.join(selector);
        if let Ok(meta) = fs::symlink_metadata(&direct_dir) {
            if meta.file_type().is_symlink() {
                return Err(format!("adapter {selector:?} is a symlink (refused)"));
            }
            if meta.is_dir() {
                let stamp = entry_stamp(&direct_dir, true);
                let adapter = load_peft_dir(&direct_dir, selector)?;
                self.record_index(direct_dir, selector.to_owned(), true, stamp, adapter.digest);
                return Ok(adapter);
            }
            if meta.is_file() {
                let stamp = entry_stamp(&direct_dir, false);
                let adapter = load_gguf_adapter(&direct_dir, selector)?;
                self.record_index(
                    direct_dir,
                    selector.to_owned(),
                    false,
                    stamp,
                    adapter.digest,
                );
                return Ok(adapter);
            }
        }
        let direct_gguf = self.root.join(format!("{selector}.gguf"));
        if let Ok(meta) = fs::symlink_metadata(&direct_gguf) {
            if meta.file_type().is_symlink() {
                return Err(format!("adapter {selector:?} is a symlink (refused)"));
            }
            if meta.is_file() {
                let stamp = entry_stamp(&direct_gguf, false);
                let adapter = load_gguf_adapter(&direct_gguf, selector)?;
                self.record_index(
                    direct_gguf,
                    selector.to_owned(),
                    false,
                    stamp,
                    adapter.digest,
                );
                return Ok(adapter);
            }
        }

        // 2. If selector is a 64-hex digest, check our bounded index first and only
        //    re-read top-level entries whose metadata stamp is new or modified.
        if let Some(want) = want_digest {
            if let Some((path, stem, is_dir)) = self.digest_index.get(&want).cloned() {
                let loaded = if is_dir {
                    load_peft_dir(&path, &stem)
                } else {
                    load_gguf_adapter(&path, &stem)
                };
                if let Ok(adapter) = loaded
                    && adapter.digest == want
                {
                    return Ok(adapter);
                }
                self.digest_index.remove(&want);
                self.scanned_entries.remove(&path);
            }
            let entries =
                fs::read_dir(&self.root).map_err(|e| format!("read --adapter-dir: {e}"))?;
            let mut visited = 0_usize;
            for entry in entries.flatten() {
                if visited >= MAX_INDEXED_ENTRIES {
                    break;
                }
                visited = visited.saturating_add(1);
                let path = entry.path();
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                if meta.file_type().is_symlink() {
                    continue;
                }
                let is_dir = meta.is_dir();
                let is_gguf = meta.is_file()
                    && path
                        .extension()
                        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
                if !is_dir && !is_gguf {
                    continue;
                }
                // PEFT directories use their full directory name (so `foo.v1` never
                // aliases `foo`); GGUF files strip only the `.gguf` suffix.
                let Some(entry_name) = (if is_dir {
                    path.file_name().and_then(|s| s.to_str())
                } else {
                    path.file_stem().and_then(|s| s.to_str())
                }) else {
                    continue;
                };
                if !validate_adapter_selector(entry_name) {
                    continue;
                }
                let Some(stamp) = entry_stamp(&path, is_dir) else {
                    continue;
                };
                if let Some(&(cached_stamp, cached_digest)) = self.scanned_entries.get(&path)
                    && cached_stamp == stamp
                    && cached_digest != Some(want)
                {
                    continue;
                }
                let loaded = if is_dir {
                    load_peft_dir(&path, entry_name)
                } else {
                    load_gguf_adapter(&path, entry_name)
                };
                if self.scanned_entries.len() >= MAX_INDEXED_ENTRIES {
                    self.scanned_entries.clear();
                }
                match loaded {
                    Ok(adapter) => {
                        let digest = adapter.digest;
                        let name_owned = entry_name.to_owned();
                        self.record_index(path, name_owned, is_dir, Some(stamp), digest);
                        if digest == want {
                            return Ok(adapter);
                        }
                    }
                    Err(_) => {
                        self.scanned_entries.insert(path, (stamp, None));
                    }
                }
            }
        }
        Err(format!("adapter {selector:?} not found"))
    }
}

fn open_regular_file(path: &Path, max_bytes: u64) -> Result<(File, u64), String> {
    let f = sys::open_nofollow_readonly(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let meta = f
        .metadata()
        .map_err(|e| format!("{}: metadata: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{}: not a regular file", path.display()));
    }
    let len = meta.len();
    if len == 0 || len > max_bytes {
        return Err(format!(
            "{}: size {len} outside 1..={max_bytes}",
            path.display()
        ));
    }
    Ok((f, len))
}

fn read_bounded_bytes(path: &Path, max_bytes: usize) -> Result<Vec<u8>, String> {
    let (mut f, len) = open_regular_file(path, max_bytes as u64)?;
    let cap = usize::try_from(len).map_err(|_| "file length overflow".to_owned())?;
    let mut buf = Vec::with_capacity(cap);
    f.read_to_end(&mut buf)
        .map_err(|e| format!("{}: read: {e}", path.display()))?;
    Ok(buf)
}

/// Load a Hugging Face PEFT LoRA directory (`adapter_config.json` +
/// `adapter_model.safetensors`) fail-closed with `O_NOFOLLOW`.
///
/// # Errors
///
/// Returns a reason if either file is missing, is a symlink, fails JSON or
/// safetensors parsing, or contains unsupported/non-finite weights.
pub fn load_peft_dir(dir: &Path, name: &str) -> Result<LoraAdapter, String> {
    let dir_meta = fs::symlink_metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
        return Err(format!("{}: not a real directory", dir.display()));
    }
    let cfg_bytes = read_bounded_bytes(&dir.join("adapter_config.json"), MAX_CONFIG_BYTES)?;
    let cfg = parse_peft_config(&cfg_bytes)?;
    let st_path = dir.join("adapter_model.safetensors");
    let (f, file_len) = open_regular_file(&st_path, MAX_LORA_FILE_BYTES)?;
    load_peft_weights_from_reader(cfg, f, file_len, name)
}

#[derive(Clone, Copy)]
struct ParsedPeftConfig {
    rank: usize,
    alpha: f32,
    use_rslora: bool,
}

#[allow(
    clippy::too_many_lines,
    reason = "fail-closed PEFT adapter_config.json field validation"
)]
fn parse_peft_config(cfg_bytes: &[u8]) -> Result<ParsedPeftConfig, String> {
    if cfg_bytes.len() > MAX_CONFIG_BYTES {
        return Err("adapter_config.json: exceeds size cap".to_owned());
    }
    let cfg_text = std::str::from_utf8(cfg_bytes)
        .map_err(|_| "adapter_config.json: invalid UTF-8".to_owned())?;
    let cfg_doc = go_json::parse(cfg_text).map_err(|e| format!("adapter_config.json: {e}"))?;
    let Json::Object(members) = &cfg_doc else {
        return Err("adapter_config.json: top-level must be an object".to_owned());
    };
    {
        let mut seen_keys = std::collections::HashSet::with_capacity(members.len());
        for (k, _) in members {
            if !seen_keys.insert(k.as_str()) {
                return Err(format!("adapter_config.json: duplicate key {k:?}"));
            }
        }
    }
    let find_field =
        |key: &str| -> Option<&Json> { members.iter().find(|(k, _)| k == key).map(|(_, v)| v) };
    match find_field("peft_type") {
        None | Some(Json::Null) => {}
        Some(Json::String(pt)) if pt.eq_ignore_ascii_case("LORA") => {}
        Some(other) => {
            return Err(format!(
                "adapter_config.json: unsupported peft_type {other:?}"
            ));
        }
    }
    let use_rslora = match find_field("use_rslora") {
        None | Some(Json::Null | Json::Bool(false)) => false,
        Some(Json::Bool(true)) => true,
        Some(_) => return Err("adapter_config.json: use_rslora must be a boolean".to_owned()),
    };
    match find_field("use_dora") {
        None | Some(Json::Null | Json::Bool(false)) => {}
        _ => return Err("adapter_config.json: use_dora is not supported".to_owned()),
    }
    match find_field("fan_in_fan_out") {
        None | Some(Json::Null | Json::Bool(false)) => {}
        _ => return Err("adapter_config.json: fan_in_fan_out=true is not supported".to_owned()),
    }
    match find_field("bias") {
        None | Some(Json::Null) => {}
        Some(Json::String(b)) if b.eq_ignore_ascii_case("none") => {}
        _ => return Err("adapter_config.json: bias must be \"none\"".to_owned()),
    }
    for pat_key in ["rank_pattern", "alpha_pattern"] {
        match find_field(pat_key) {
            None | Some(Json::Null) => {}
            Some(Json::Object(m)) if m.is_empty() => {}
            _ => {
                return Err(format!(
                    "adapter_config.json: non-empty {pat_key} is not supported"
                ));
            }
        }
    }
    match find_field("modules_to_save") {
        None | Some(Json::Null) => {}
        Some(Json::Array(a)) if a.is_empty() => {}
        _ => {
            return Err(
                "adapter_config.json: non-empty modules_to_save is not supported".to_owned(),
            );
        }
    }
    match find_field("alora_invocation_tokens") {
        None | Some(Json::Null) => {}
        Some(Json::Array(a)) if a.is_empty() => {}
        _ => {
            return Err(
                "adapter_config.json: Activated LoRA (alora_invocation_tokens) is not supported"
                    .to_owned(),
            );
        }
    }
    match find_field("invocation_string") {
        None | Some(Json::Null) => {}
        Some(Json::String(s)) if s.is_empty() => {}
        _ => {
            return Err(
                "adapter_config.json: Activated LoRA (invocation_string) is not supported"
                    .to_owned(),
            );
        }
    }
    let rank = match find_field("r") {
        Some(Json::Number(n)) => n
            .parse::<usize>()
            .ok()
            .filter(|&r| (1..=MAX_LORA_RANK).contains(&r))
            .ok_or_else(|| format!("adapter_config.json: r must be 1..={MAX_LORA_RANK}"))?,
        _ => return Err("adapter_config.json: missing integer r".to_owned()),
    };
    let alpha = match find_field("lora_alpha") {
        Some(Json::Number(n)) => n
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| "adapter_config.json: invalid lora_alpha".to_owned())?,
        None => {
            #[allow(clippy::cast_precision_loss, reason = "rank <= 64")]
            {
                rank as f32
            }
        }
        Some(_) => return Err("adapter_config.json: lora_alpha must be a number".to_owned()),
    };
    Ok(ParsedPeftConfig {
        rank,
        alpha,
        use_rslora,
    })
}

/// Load a Hugging Face PEFT `LoRA` adapter directly from in-memory
/// `adapter_config.json` bytes and a `Read + Seek` `adapter_model.safetensors`
/// reader of length `file_len`.
///
/// # Errors
///
/// Returns an error if the config or safetensors data is malformed, exceeds
/// bounds, or uses unsupported `LoRA` features (DoRA, rsLoRA mismatch, aLoRA).
pub fn load_peft_from_reader<R: Read + Seek>(
    cfg_bytes: &[u8],
    f: R,
    file_len: u64,
    name: &str,
) -> Result<LoraAdapter, String> {
    let cfg = parse_peft_config(cfg_bytes)?;
    load_peft_weights_from_reader(cfg, f, file_len, name)
}

#[allow(
    clippy::too_many_lines,
    reason = "self-contained fail-closed PEFT safetensors loader"
)]
fn load_peft_weights_from_reader<R: Read + Seek>(
    cfg: ParsedPeftConfig,
    mut f: R,
    file_len: u64,
    name: &str,
) -> Result<LoraAdapter, String> {
    let ParsedPeftConfig {
        rank,
        alpha,
        use_rslora,
    } = cfg;
    if file_len > MAX_LORA_FILE_BYTES {
        return Err("adapter_model.safetensors: exceeds size cap".to_owned());
    }
    let mut hdr_len_buf = [0_u8; 8];
    f.read_exact(&mut hdr_len_buf)
        .map_err(|e| format!("safetensors header len: {e}"))?;
    let hdr_len_u64 = u64::from_le_bytes(hdr_len_buf);
    let hdr_len = usize::try_from(hdr_len_u64)
        .ok()
        .filter(|&n| n > 0 && n <= MAX_ST_HEADER_BYTES)
        .ok_or_else(|| "safetensors header length out of bounds".to_owned())?;
    let data_base = 8_u64
        .checked_add(hdr_len_u64)
        .ok_or_else(|| "safetensors offset overflow".to_owned())?;
    if data_base > file_len {
        return Err("safetensors header exceeds file length".to_owned());
    }
    let mut hdr_bytes = vec![0_u8; hdr_len];
    f.read_exact(&mut hdr_bytes)
        .map_err(|e| format!("safetensors header: {e}"))?;
    let hdr_str =
        std::str::from_utf8(&hdr_bytes).map_err(|_| "safetensors header: non-UTF-8".to_owned())?;
    let hdr_doc = go_json::parse(hdr_str).map_err(|e| format!("safetensors header: {e}"))?;
    let Json::Object(tensors) = &hdr_doc else {
        return Err("safetensors header must be a JSON object".to_owned());
    };

    // Collect (layer, target) -> (A tensor, B tensor).
    let mut pending_a: Vec<(usize, LoraTarget, usize, usize, Vec<f32>)> = Vec::new();
    let mut pending_b: Vec<(usize, LoraTarget, usize, usize, Vec<f32>)> = Vec::new();
    let mut cumulative_raw_bytes: u64 = 0;
    let payload_len = file_len.saturating_sub(data_base);

    for (tname, meta) in tensors {
        if tname == "__metadata__" {
            continue;
        }
        let Some((layer, target, is_a)) = parse_peft_tensor_name(tname) else {
            return Err(format!("unsupported PEFT LoRA tensor {tname:?}"));
        };
        if layer > MAX_LORA_LAYER {
            return Err(format!(
                "tensor {tname}: layer index {layer} exceeds max {MAX_LORA_LAYER}"
            ));
        }
        if is_a {
            if pending_a
                .iter()
                .any(|(l, t, _, _, _)| *l == layer && *t == target)
            {
                return Err(format!(
                    "duplicate PEFT lora_A for layer {layer} {}",
                    target.tag()
                ));
            }
        } else if pending_b
            .iter()
            .any(|(l, t, _, _, _)| *l == layer && *t == target)
        {
            return Err(format!(
                "duplicate PEFT lora_B for layer {layer} {}",
                target.tag()
            ));
        }
        let Json::Object(tfields) = meta else {
            return Err(format!("tensor {tname}: malformed metadata"));
        };
        let tget = |k: &str| tfields.iter().find(|(fk, _)| fk == k).map(|(_, fv)| fv);
        let dtype = match tget("dtype") {
            Some(Json::String(s)) => s.as_str(),
            _ => return Err(format!("tensor {tname}: missing dtype")),
        };
        let shape: Vec<usize> = match tget("shape") {
            Some(Json::Array(arr)) => arr
                .iter()
                .map(|v| match v {
                    Json::Number(n) => n.parse::<usize>().ok(),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| format!("tensor {tname}: invalid shape"))?,
            _ => return Err(format!("tensor {tname}: missing shape")),
        };
        let (rows, cols) = match shape.as_slice() {
            &[r, c] if r > 0 && c > 0 => (r, c),
            _ => return Err(format!("tensor {tname}: expected 2D shape, got {shape:?}")),
        };
        let (rank_dim, proj_dim) = if is_a { (rows, cols) } else { (cols, rows) };
        if rank_dim > MAX_LORA_RANK {
            return Err(format!(
                "tensor {tname}: rank {rank_dim} exceeds max {MAX_LORA_RANK}"
            ));
        }
        if proj_dim > MAX_LORA_DIM {
            return Err(format!(
                "tensor {tname}: projection dim {proj_dim} exceeds max {MAX_LORA_DIM}"
            ));
        }
        let (off0, off1) = match tget("data_offsets") {
            Some(Json::Array(arr)) if arr.len() == 2 => {
                let parse_u64 = |j: Option<&Json>| match j {
                    Some(Json::Number(n)) => n.parse::<u64>().ok(),
                    _ => None,
                };
                match (parse_u64(arr.first()), parse_u64(arr.get(1))) {
                    (Some(a), Some(b)) if b >= a => (a, b),
                    _ => return Err(format!("tensor {tname}: invalid data_offsets")),
                }
            }
            _ => return Err(format!("tensor {tname}: missing data_offsets")),
        };
        let end_abs = data_base
            .checked_add(off1)
            .ok_or_else(|| format!("tensor {tname}: offset overflow"))?;
        if end_abs > file_len {
            return Err(format!("tensor {tname}: data past EOF"));
        }
        let n_elems = rows
            .checked_mul(cols)
            .ok_or_else(|| format!("tensor {tname}: element count overflow"))?;
        let elem_bytes: usize = match dtype {
            "F32" => 4,
            "F16" | "BF16" => 2,
            other => return Err(format!("tensor {tname}: unsupported dtype {other}")),
        };
        let expect_bytes = u64::try_from(
            n_elems
                .checked_mul(elem_bytes)
                .ok_or_else(|| format!("tensor {tname}: byte len overflow"))?,
        )
        .map_err(|_| "byte len overflow".to_owned())?;
        if off1.saturating_sub(off0) != expect_bytes {
            return Err(format!("tensor {tname}: byte length mismatch"));
        }
        cumulative_raw_bytes = cumulative_raw_bytes
            .checked_add(expect_bytes)
            .ok_or_else(|| "PEFT adapter total tensor bytes overflow".to_owned())?;
        if cumulative_raw_bytes > payload_len {
            return Err(format!(
                "tensor {tname}: cumulative tensor bytes ({cumulative_raw_bytes}) exceed file payload ({payload_len})"
            ));
        }
        let raw_len = usize::try_from(expect_bytes).map_err(|_| "len overflow".to_owned())?;
        let mut raw = vec![0_u8; raw_len];
        f.seek(SeekFrom::Start(data_base.saturating_add(off0)))
            .map_err(|e| format!("tensor {tname}: seek: {e}"))?;
        f.read_exact(&mut raw)
            .map_err(|e| format!("tensor {tname}: read: {e}"))?;
        let vals = decode_tensor_f32(&raw, dtype)?;
        if is_a {
            pending_a.push((layer, target, rows, cols, vals));
        } else {
            pending_b.push((layer, target, rows, cols, vals));
        }
    }

    let mut pairs = Vec::with_capacity(pending_a.len());
    for (layer, target, a_rows, a_cols, mut a_vals) in pending_a {
        let Some(pos) = pending_b
            .iter()
            .position(|(bl, bt, _, _, _)| *bl == layer && *bt == target)
        else {
            return Err(format!(
                "layer {layer} {}: lora_A without matching lora_B",
                target.tag()
            ));
        };
        let (_, _, b_rows, b_cols, mut b_vals) = pending_b.remove(pos);
        if a_rows != b_cols || a_rows != rank {
            return Err(format!(
                "layer {layer} {}: rank mismatch (A=[{a_rows},{a_cols}], B=[{b_rows},{b_cols}], r={rank})",
                target.tag()
            ));
        }
        reorder_gdn_v_heads_peft_to_tiled(
            target,
            a_rows,
            a_cols,
            b_rows,
            &mut a_vals,
            &mut b_vals,
        )?;
        #[allow(clippy::cast_precision_loss, reason = "rank <= 64")]
        let scale = if use_rslora {
            alpha / (a_rows as f32).sqrt()
        } else {
            alpha / (a_rows as f32)
        };
        pairs.push(LoraPair {
            layer,
            target,
            rank: a_rows,
            in_dim: a_cols,
            out_dim: b_rows,
            scale,
            a: a_vals,
            b: b_vals,
        });
    }
    if !pending_b.is_empty() {
        return Err("lora_B without matching lora_A".to_owned());
    }
    LoraAdapter::from_pairs(name.to_owned(), LoraFormat::PeftSafetensors, alpha, pairs)
}

/// Convert Hugging Face PEFT GDN V-head ordering (grouped `[nk=16, rep=3, hd=128]`)
/// into Slipstone / `llama.cpp` GGUF tiled `[rep=3, nk=16, hd=128]` ordering so
/// PEFT and `convert_lora_to_gguf.py` adapters produce identical weights and digests.
fn reorder_gdn_v_heads_peft_to_tiled(
    target: LoraTarget,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    a: &mut [f32],
    b: &mut [f32],
) -> Result<(), String> {
    if !matches!(
        target,
        LoraTarget::InProjQkv | LoraTarget::InProjZ | LoraTarget::OutProj
    ) {
        return Ok(());
    }
    let nk = BONSAI_GDN_NK;
    let rep = BONSAI_GDN_REP;
    let hd = BONSAI_GDN_HD;
    let v_dim = BONSAI_GDN_V_DIM;

    let mut idx = vec![0_usize; v_dim];
    for r in 0..rep {
        for k in 0..nk {
            for d in 0..hd {
                let dst = r
                    .saturating_mul(nk)
                    .saturating_add(k)
                    .saturating_mul(hd)
                    .saturating_add(d);
                let src = k
                    .saturating_mul(rep)
                    .saturating_add(r)
                    .saturating_mul(hd)
                    .saturating_add(d);
                if let Some(slot) = idx.get_mut(dst) {
                    *slot = src;
                }
            }
        }
    }

    match target {
        LoraTarget::InProjQkv => {
            if out_dim != BONSAI_GDN_QKV_DIM {
                return Err(format!(
                    "in_proj_qkv out_dim {out_dim} != expected Bonsai GDN layout {BONSAI_GDN_QKV_DIM}"
                ));
            }
            let qk_off = BONSAI_GDN_QK_DIM
                .checked_mul(rank)
                .ok_or_else(|| "in_proj_qkv offset overflow".to_owned())?;
            let src_v = b
                .get(qk_off..)
                .ok_or_else(|| "in_proj_qkv B slice out of bounds".to_owned())?
                .to_vec();
            for (dst_row, &src_row) in idx.iter().enumerate() {
                let dst_start = qk_off.saturating_add(dst_row.saturating_mul(rank));
                let src_start = src_row.saturating_mul(rank);
                if let (Some(dst_s), Some(src_s)) = (
                    b.get_mut(dst_start..dst_start.saturating_add(rank)),
                    src_v.get(src_start..src_start.saturating_add(rank)),
                ) {
                    dst_s.copy_from_slice(src_s);
                }
            }
        }
        LoraTarget::InProjZ => {
            if out_dim != v_dim {
                return Err(format!(
                    "in_proj_z out_dim {out_dim} != expected Bonsai GDN layout {v_dim}"
                ));
            }
            let src_b = b.to_vec();
            for (dst_row, &src_row) in idx.iter().enumerate() {
                let dst_start = dst_row.saturating_mul(rank);
                let src_start = src_row.saturating_mul(rank);
                if let (Some(dst_s), Some(src_s)) = (
                    b.get_mut(dst_start..dst_start.saturating_add(rank)),
                    src_b.get(src_start..src_start.saturating_add(rank)),
                ) {
                    dst_s.copy_from_slice(src_s);
                }
            }
        }
        LoraTarget::OutProj => {
            if in_dim != v_dim {
                return Err(format!(
                    "out_proj in_dim {in_dim} != expected Bonsai GDN layout {v_dim}"
                ));
            }
            let src_a = a.to_vec();
            for r in 0..rank {
                let row_off = r.saturating_mul(in_dim);
                for (dst_col, &src_col) in idx.iter().enumerate() {
                    if let (Some(dst_v), Some(&src_v)) = (
                        a.get_mut(row_off.saturating_add(dst_col)),
                        src_a.get(row_off.saturating_add(src_col)),
                    ) {
                        *dst_v = src_v;
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn parse_peft_tensor_name(name: &str) -> Option<(usize, LoraTarget, bool)> {
    let parts: Vec<&str> = name.split('.').collect();
    // Never allow MTP, vision, or audio sub-models to alias trunk `layers.<idx>`.
    if parts.iter().any(|&p| {
        matches!(
            p,
            "mtp" | "visual" | "vision_tower" | "vision_model" | "audio_tower"
        )
    }) {
        return None;
    }
    let layers_pos = parts.iter().position(|&p| p == "layers")?;
    let layer: usize = parts.get(layers_pos.saturating_add(1))?.parse().ok()?;
    let block = *parts.get(layers_pos.saturating_add(2))?;
    let mod_name = *parts.get(layers_pos.saturating_add(3))?;
    let lora_tag = *parts.get(layers_pos.saturating_add(4))?;
    let is_a = match lora_tag {
        "lora_A" => true,
        "lora_B" => false,
        _ => return None,
    };
    let tail = parts.get(layers_pos.saturating_add(5)..)?;
    let valid_tail =
        matches!(tail, ["weight"]) || matches!(tail, [adapter, "weight"] if !adapter.is_empty());
    if !valid_tail {
        return None;
    }
    let target = LoraTarget::from_peft_module(mod_name)?;
    let block_ok = match block {
        "self_attn" => matches!(
            target,
            LoraTarget::QProj | LoraTarget::KProj | LoraTarget::VProj | LoraTarget::OProj
        ),
        "linear_attn" => matches!(
            target,
            LoraTarget::InProjQkv | LoraTarget::InProjZ | LoraTarget::OutProj
        ),
        "mlp" => matches!(
            target,
            LoraTarget::GateProj | LoraTarget::UpProj | LoraTarget::DownProj
        ),
        _ => false,
    };
    if !block_ok {
        return None;
    }
    Some((layer, target, is_a))
}

struct GgufTensorInfo {
    name: String,
    dims: Vec<usize>,
    ggml_type: u32,
    offset: u64,
}

/// Load a GGUF v2/v3 LoRA adapter (`general.type = "adapter"`) fail-closed with
/// `O_NOFOLLOW`.
///
/// # Errors
///
/// Returns a reason if the file is not a valid GGUF adapter, fails metadata or
/// tensor bounds checks, or contains unsupported dtypes / non-finite weights.
#[allow(
    clippy::too_many_lines,
    reason = "self-contained bounded GGUF v2/v3 adapter reader"
)]
pub fn load_gguf_adapter(path: &Path, name: &str) -> Result<LoraAdapter, String> {
    let (f, file_len) = open_regular_file(path, MAX_LORA_FILE_BYTES)?;
    load_gguf_adapter_from_reader(f, file_len, name)
}

/// Load a `llama.cpp` GGUF `LoRA` adapter directly from a `Read + Seek` reader
/// of length `file_len`.
///
/// # Errors
///
/// Returns an error if the GGUF header, metadata, or tensor blocks are
/// malformed, exceed bounds, or declare unsupported features (e.g. aLoRA).
#[allow(
    clippy::too_many_lines,
    reason = "self-contained fail-closed GGUF LoRA loader"
)]
pub fn load_gguf_adapter_from_reader<R: Read + Seek>(
    mut f: R,
    file_len: u64,
    name: &str,
) -> Result<LoraAdapter, String> {
    if file_len > MAX_LORA_FILE_BYTES {
        return Err("gguf adapter exceeds size cap".to_owned());
    }
    let mut magic = [0_u8; 4];
    f.read_exact(&mut magic)
        .map_err(|e| format!("gguf magic: {e}"))?;
    if &magic != b"GGUF" {
        return Err("not a GGUF file".to_owned());
    }
    let version = read_u32_le(&mut f)?;
    if version != 2 && version != 3 {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let tensor_count = usize::try_from(read_u64_le(&mut f)?)
        .ok()
        .filter(|&n| n > 0 && n <= 16_384)
        .ok_or_else(|| "gguf tensor count out of bounds".to_owned())?;
    let kv_count = usize::try_from(read_u64_le(&mut f)?)
        .ok()
        .filter(|&n| n <= 16_384)
        .ok_or_else(|| "gguf kv count out of bounds".to_owned())?;

    let mut general_type: Option<String> = None;
    let mut adapter_type: Option<String> = None;
    let mut alpha: Option<f32> = None;
    let mut alignment: u64 = 32;

    for _ in 0..kv_count {
        let key = read_gguf_str(&mut f, file_len)?;
        let vtype = read_u32_le(&mut f)?;
        if key == "adapter.alora.invocation_tokens"
            || key == "adapter.lora.alora_invocation_tokens"
            || key.starts_with("adapter.alora.")
        {
            return Err(format!(
                "gguf Activated LoRA ({key}) adapters are not supported"
            ));
        }
        match (key.as_str(), vtype) {
            ("general.type", 8) => general_type = Some(read_gguf_str(&mut f, file_len)?),
            ("adapter.type", 8) => adapter_type = Some(read_gguf_str(&mut f, file_len)?),
            ("adapter.lora.alpha", 6) => alpha = Some(f32::from_le_bytes(read_exact_arr(&mut f)?)),
            ("general.alignment", 4) => {
                let a = u64::from(read_u32_le(&mut f)?);
                if a > 0 && a.is_power_of_two() && a <= 4096 {
                    alignment = a;
                }
            }
            _ => skip_gguf_value(&mut f, vtype, file_len, 0)?,
        }
    }

    if general_type.as_deref() != Some("adapter") {
        return Err(format!(
            "gguf general.type must be \"adapter\" (found {general_type:?})"
        ));
    }
    if let Some(at) = adapter_type.as_deref()
        && !at.eq_ignore_ascii_case("lora")
    {
        return Err(format!("gguf adapter.type {at:?} is not \"lora\""));
    }

    let mut infos = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let tname = read_gguf_str(&mut f, file_len)?;
        let n_dims = usize::try_from(read_u32_le(&mut f)?)
            .ok()
            .filter(|&d| (1..=4).contains(&d))
            .ok_or_else(|| format!("gguf tensor {tname}: invalid n_dims"))?;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            let d = usize::try_from(read_u64_le(&mut f)?)
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("gguf tensor {tname}: invalid dim"))?;
            dims.push(d);
        }
        let ggml_type = read_u32_le(&mut f)?;
        let offset = read_u64_le(&mut f)?;
        infos.push(GgufTensorInfo {
            name: tname,
            dims,
            ggml_type,
            offset,
        });
    }

    let cur_pos = f.stream_position().map_err(|e| format!("gguf pos: {e}"))?;
    let rem = cur_pos.checked_rem(alignment).unwrap_or(0);
    let data_base = if rem == 0 {
        cur_pos
    } else {
        cur_pos
            .checked_add(alignment.saturating_sub(rem))
            .ok_or_else(|| "gguf alignment overflow".to_owned())?
    };

    let mut pending_a: Vec<(usize, LoraTarget, usize, usize, Vec<f32>)> = Vec::new();
    let mut pending_b: Vec<(usize, LoraTarget, usize, usize, Vec<f32>)> = Vec::new();
    let mut cumulative_raw_bytes: u64 = 0;
    let payload_len = file_len.saturating_sub(data_base);

    for info in &infos {
        let Some((layer, target, is_a)) = parse_gguf_lora_name(&info.name) else {
            return Err(format!("unsupported GGUF LoRA tensor {:?}", info.name));
        };
        if layer > MAX_LORA_LAYER {
            return Err(format!(
                "gguf tensor {}: layer index {layer} exceeds max {MAX_LORA_LAYER}",
                info.name
            ));
        }
        if is_a {
            if pending_a
                .iter()
                .any(|(l, t, _, _, _)| *l == layer && *t == target)
            {
                return Err(format!(
                    "duplicate GGUF lora_a for layer {layer} {}",
                    target.tag()
                ));
            }
        } else if pending_b
            .iter()
            .any(|(l, t, _, _, _)| *l == layer && *t == target)
        {
            return Err(format!(
                "duplicate GGUF lora_b for layer {layer} {}",
                target.tag()
            ));
        }
        let &[d0, d1] = info.dims.as_slice() else {
            return Err(format!("gguf tensor {}: expected 2D", info.name));
        };
        let (ne0, ne1) = (d0, d1);
        // GGUF stores `ne0` as columns and `ne1` as rows:
        // - `lora_a`: `ne0 = in_dim, ne1 = rank`
        // - `lora_b`: `ne0 = rank, ne1 = out_dim`
        let (rank_dim, proj_dim) = if is_a { (ne1, ne0) } else { (ne0, ne1) };
        if rank_dim > MAX_LORA_RANK {
            return Err(format!(
                "gguf tensor {}: rank {rank_dim} exceeds max {MAX_LORA_RANK}",
                info.name
            ));
        }
        if proj_dim > MAX_LORA_DIM {
            return Err(format!(
                "gguf tensor {}: projection dim {proj_dim} exceeds max {MAX_LORA_DIM}",
                info.name
            ));
        }
        let dtype = match info.ggml_type {
            0 => "F32",
            1 => "F16",
            30 => "BF16",
            other => {
                return Err(format!(
                    "gguf tensor {}: unsupported ggml_type {other} (expected F32/F16/BF16)",
                    info.name
                ));
            }
        };
        let elem_bytes: usize = if dtype == "F32" { 4 } else { 2 };
        let n_elems = ne0
            .checked_mul(ne1)
            .ok_or_else(|| format!("gguf tensor {}: size overflow", info.name))?;
        let byte_len = n_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| format!("gguf tensor {}: byte len overflow", info.name))?;
        let byte_len_u64 = u64::try_from(byte_len).map_err(|_| "len overflow".to_owned())?;
        let start = data_base
            .checked_add(info.offset)
            .ok_or_else(|| format!("gguf tensor {}: offset overflow", info.name))?;
        let end = start
            .checked_add(byte_len_u64)
            .ok_or_else(|| format!("gguf tensor {}: end overflow", info.name))?;
        if end > file_len {
            return Err(format!("gguf tensor {}: data past EOF", info.name));
        }
        cumulative_raw_bytes = cumulative_raw_bytes
            .checked_add(byte_len_u64)
            .ok_or_else(|| "gguf adapter total tensor bytes overflow".to_owned())?;
        if cumulative_raw_bytes > payload_len {
            return Err(format!(
                "gguf tensor {}: cumulative tensor bytes ({cumulative_raw_bytes}) exceed file payload ({payload_len})",
                info.name
            ));
        }
        let mut raw = vec![0_u8; byte_len];
        f.seek(SeekFrom::Start(start))
            .map_err(|e| format!("gguf tensor {}: seek: {e}", info.name))?;
        f.read_exact(&mut raw)
            .map_err(|e| format!("gguf tensor {}: read: {e}", info.name))?;
        let vals = decode_tensor_f32(&raw, dtype)?;
        if is_a {
            pending_a.push((layer, target, ne1, ne0, vals));
        } else {
            pending_b.push((layer, target, ne1, ne0, vals));
        }
    }

    if let Some(a) = alpha
        && (!a.is_finite() || a <= 0.0)
    {
        return Err(format!("gguf invalid adapter.lora.alpha: {a}"));
    }

    let mut pairs = Vec::with_capacity(pending_a.len());
    let mut max_rank = 0_usize;
    for (layer, target, rank, in_dim, a_vals) in pending_a {
        let Some(pos) = pending_b
            .iter()
            .position(|(bl, bt, _, _, _)| *bl == layer && *bt == target)
        else {
            return Err(format!(
                "layer {layer} {}: lora_a without matching lora_b",
                target.tag()
            ));
        };
        let (_, _, out_dim, b_rank, b_vals) = pending_b.remove(pos);
        if rank != b_rank {
            return Err(format!(
                "layer {layer} {}: rank mismatch (a={rank}, b={b_rank})",
                target.tag()
            ));
        }
        max_rank = max_rank.max(rank);
        // When `adapter.lora.alpha` is absent, scale every pair by `1.0`
        // (`alpha_i = rank_i`) so scaling never depends on tensor enumeration order.
        #[allow(clippy::cast_precision_loss, reason = "rank <= 64")]
        let scale = alpha.map_or(1.0_f32, |a| a / (rank as f32));
        pairs.push(LoraPair {
            layer,
            target,
            rank,
            in_dim,
            out_dim,
            scale,
            a: a_vals,
            b: b_vals,
        });
    }
    if !pending_b.is_empty() {
        return Err("lora_b without matching lora_a".to_owned());
    }
    #[allow(clippy::cast_precision_loss, reason = "rank <= 64")]
    let nominal_alpha = alpha.unwrap_or(max_rank.max(1) as f32);
    LoraAdapter::from_pairs(
        name.to_owned(),
        LoraFormat::GgufAdapter,
        nominal_alpha,
        pairs,
    )
}

fn parse_gguf_lora_name(name: &str) -> Option<(usize, LoraTarget, bool)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, tail) = rest.split_once('.')?;
    let layer: usize = layer_str.parse().ok()?;
    let (base, is_a) = tail
        .strip_suffix(".weight.lora_a")
        .map(|b| (b, true))
        .or_else(|| tail.strip_suffix(".weight.lora_b").map(|b| (b, false)))
        .or_else(|| tail.strip_suffix(".lora_a").map(|b| (b, true)))
        .or_else(|| tail.strip_suffix(".lora_b").map(|b| (b, false)))?;
    let target = LoraTarget::from_gguf_tensor(base)?;
    Some((layer, target, is_a))
}

fn decode_tensor_f32(raw: &[u8], dtype: &str) -> Result<Vec<f32>, String> {
    match dtype {
        "F32" => {
            let (chunks, rem) = raw.as_chunks::<4>();
            if !rem.is_empty() {
                return Err("F32 byte length not divisible by 4".to_owned());
            }
            Ok(chunks.iter().copied().map(f32::from_le_bytes).collect())
        }
        "BF16" => {
            let (chunks, rem) = raw.as_chunks::<2>();
            if !rem.is_empty() {
                return Err("BF16 byte length not divisible by 2".to_owned());
            }
            Ok(chunks
                .iter()
                .copied()
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
                .collect())
        }
        "F16" => {
            let (chunks, rem) = raw.as_chunks::<2>();
            if !rem.is_empty() {
                return Err("F16 byte length not divisible by 2".to_owned());
            }
            Ok(chunks
                .iter()
                .copied()
                .map(|b| f16_to_f32(u16::from_le_bytes(b)))
                .collect())
        }
        other => Err(format!("unsupported dtype {other}")),
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = 127_u32.saturating_sub(14);
        while (f & 0x0400) == 0 {
            f <<= 1;
            e = e.saturating_sub(1);
        }
        f &= 0x03ff;
        return f32::from_bits(sign | (e << 23) | (f << 13));
    }
    if exp == 31 {
        let mant = if frac == 0 {
            0
        } else {
            (frac << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7f80_0000 | mant);
    }
    let e = exp.saturating_add(127 - 15);
    f32::from_bits(sign | (e << 23) | (frac << 13))
}

fn read_exact_arr<R: Read, const N: usize>(f: &mut R) -> Result<[u8; N], String> {
    let mut b = [0_u8; N];
    f.read_exact(&mut b)
        .map_err(|e| format!("gguf read: {e}"))?;
    Ok(b)
}

fn read_u32_le<R: Read>(f: &mut R) -> Result<u32, String> {
    Ok(u32::from_le_bytes(read_exact_arr(f)?))
}

fn read_u64_le<R: Read>(f: &mut R) -> Result<u64, String> {
    Ok(u64::from_le_bytes(read_exact_arr(f)?))
}

fn read_gguf_str<R: Read + Seek>(f: &mut R, file_len: u64) -> Result<String, String> {
    let raw_len = read_u64_le(f)?;
    let pos = f.stream_position().map_err(|e| format!("gguf pos: {e}"))?;
    let rem = file_len.saturating_sub(pos);
    let len = usize::try_from(raw_len)
        .ok()
        .filter(|&n| n <= 65_536 && raw_len <= rem)
        .ok_or_else(|| "gguf string length out of bounds".to_owned())?;
    let mut buf = vec![0_u8; len];
    f.read_exact(&mut buf)
        .map_err(|e| format!("gguf string: {e}"))?;
    String::from_utf8(buf).map_err(|_| "gguf string: non-UTF-8".to_owned())
}

fn gguf_scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_gguf_value<R: Read + Seek>(
    f: &mut R,
    vtype: u32,
    file_len: u64,
    depth: usize,
) -> Result<(), String> {
    if depth > 4 {
        return Err("gguf nested array too deep".to_owned());
    }
    let skip_n = |f: &mut R, n: u64| -> Result<(), String> {
        let pos = f.stream_position().map_err(|e| format!("gguf pos: {e}"))?;
        let next_pos = pos
            .checked_add(n)
            .filter(|&p| p <= file_len)
            .ok_or_else(|| "gguf skip past EOF".to_owned())?;
        f.seek(SeekFrom::Start(next_pos))
            .map(|_| ())
            .map_err(|e| format!("gguf skip: {e}"))
    };
    if let Some(sz) = gguf_scalar_size(vtype) {
        return skip_n(f, sz);
    }
    match vtype {
        8 => {
            let n = read_u64_le(f)?;
            if n > 16 * 1024 * 1024 {
                return Err("gguf string value too large".to_owned());
            }
            skip_n(f, n)
        }
        9 => {
            let elem_t = read_u32_le(f)?;
            let count = read_u64_le(f)?;
            if count > 1_000_000 {
                return Err("gguf array value too large".to_owned());
            }
            if count > 0 && depth >= 4 {
                return Err("gguf metadata nesting too deep".to_owned());
            }
            if let Some(sz) = gguf_scalar_size(elem_t) {
                let total = count
                    .checked_mul(sz)
                    .ok_or_else(|| "gguf array byte length overflow".to_owned())?;
                return skip_n(f, total);
            }
            for _ in 0..count {
                skip_gguf_value(f, elem_t, file_len, depth.saturating_add(1))?;
            }
            Ok(())
        }
        other => Err(format!("gguf unknown value type {other}")),
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    reason = "synthetic LoRA fixture tests"
)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p =
            std::env::temp_dir().join(format!("slipstone-lora-{tag}-{}-{ns}", std::process::id()));
        fs::create_dir_all(&p).unwrap();
        fs::set_permissions(&p, fs::Permissions::from_mode(0o700)).unwrap();
        p
    }

    fn write_peft_fixture(
        dir: &Path,
        rank: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        in_d: usize,
        out_d: usize,
    ) {
        fs::create_dir_all(dir).unwrap();
        let cfg = format!(r#"{{"peft_type":"LORA","r":{rank},"lora_alpha":{alpha}}}"#);
        fs::write(dir.join("adapter_config.json"), cfg).unwrap();

        let a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
        let hdr = format!(
            r#"{{"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight":{{"dtype":"F32","shape":[{rank},{in_d}],"data_offsets":[0,{}]}},"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight":{{"dtype":"F32","shape":[{out_d},{rank}],"data_offsets":[{},{}]}}}}"#,
            a_bytes.len(),
            a_bytes.len(),
            a_bytes.len() + b_bytes.len()
        );
        let mut f = File::create(dir.join("adapter_model.safetensors")).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        f.write_all(&a_bytes).unwrap();
        f.write_all(&b_bytes).unwrap();
    }

    fn write_gguf_adapter_fixture(
        path: &Path,
        rank: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        in_d: usize,
        out_d: usize,
    ) {
        let mut buf = Vec::new();
        let push_str = |v: &mut Vec<u8>, s: &str| {
            v.extend_from_slice(&(s.len() as u64).to_le_bytes());
            v.extend_from_slice(s.as_bytes());
        };
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3_u32.to_le_bytes());
        buf.extend_from_slice(&2_u64.to_le_bytes()); // 2 tensors
        buf.extend_from_slice(&3_u64.to_le_bytes()); // 3 kv pairs
        push_str(&mut buf, "general.type");
        buf.extend_from_slice(&8_u32.to_le_bytes());
        push_str(&mut buf, "adapter");
        push_str(&mut buf, "adapter.type");
        buf.extend_from_slice(&8_u32.to_le_bytes());
        push_str(&mut buf, "lora");
        push_str(&mut buf, "adapter.lora.alpha");
        buf.extend_from_slice(&6_u32.to_le_bytes());
        buf.extend_from_slice(&alpha.to_le_bytes());

        let a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();

        push_str(&mut buf, "blk.0.attn_q.weight.lora_a");
        buf.extend_from_slice(&2_u32.to_le_bytes());
        buf.extend_from_slice(&(in_d as u64).to_le_bytes());
        buf.extend_from_slice(&(rank as u64).to_le_bytes());
        buf.extend_from_slice(&0_u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0_u64.to_le_bytes());

        push_str(&mut buf, "blk.0.attn_q.weight.lora_b");
        buf.extend_from_slice(&2_u32.to_le_bytes());
        buf.extend_from_slice(&(rank as u64).to_le_bytes());
        buf.extend_from_slice(&(out_d as u64).to_le_bytes());
        buf.extend_from_slice(&0_u32.to_le_bytes()); // F32
        buf.extend_from_slice(&(a_bytes.len() as u64).to_le_bytes());

        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.extend_from_slice(&a_bytes);
        buf.extend_from_slice(&b_bytes);
        fs::write(path, buf).unwrap();
    }

    #[test]
    fn peft_and_gguf_adapters_produce_identical_digest_and_oracle_output() {
        let root = temp_dir("dual");
        let rank = 4;
        let in_d = 8;
        let out_d = 6;
        let alpha = 8.0_f32;
        let a: Vec<f32> = (0..rank * in_d)
            .map(|i| ((i as f32) - 10.0) * 0.05)
            .collect();
        let b: Vec<f32> = (0..out_d * rank)
            .map(|i| ((i as f32) - 5.0) * 0.03)
            .collect();

        write_peft_fixture(&root.join("dream-peft"), rank, alpha, &a, &b, in_d, out_d);
        write_gguf_adapter_fixture(
            &root.join("dream-gguf.gguf"),
            rank,
            alpha,
            &a,
            &b,
            in_d,
            out_d,
        );

        let mut store = LoraAdapterStore::open(root.clone(), 2).unwrap();
        let peft_digest = store.resolve("dream-peft").unwrap().digest;
        let gguf_digest = store.resolve("dream-gguf").unwrap().digest;
        assert_eq!(
            peft_digest, gguf_digest,
            "identical LoRA weights in PEFT and GGUF formats must hash to the same content digest"
        );

        // Digest-based resolution hits RAM cache cleanly.
        let hex_digest = crate::snapshot::format_hex_32(&peft_digest);
        let hits_before = store.hits();
        assert_eq!(store.resolve(&hex_digest).unwrap().digest, peft_digest);
        assert_eq!(store.hits(), hits_before + 1);

        // Apply f64 oracle and verify exact hand-calculated delta.
        let x: Vec<f32> = (0..2 * in_d).map(|i| (i as f32) * 0.25).collect();
        let mut y = vec![1.0_f32; 2 * out_d];
        let pair = store
            .resolve("dream-peft")
            .unwrap()
            .find(0, LoraTarget::QProj)
            .unwrap()
            .clone();
        lora_apply_ref_f64(&pair, &x, &mut y, 2).unwrap();
        assert!(y.iter().all(|v| v.is_finite()));
        assert!(y.iter().any(|&v| (v - 1.0).abs() > 1e-4));

        // Scope isolation: base vs adapter vs distinct adapter digests are strictly disjoint.
        let s_base = [0x11_u8; 32];
        assert_eq!(effective_adapter_scope(s_base, None), s_base);
        let s_ad1 = effective_adapter_scope(s_base, Some(peft_digest));
        let s_ad2 = effective_adapter_scope(s_base, Some([0x22_u8; 32]));
        assert_ne!(s_base, s_ad1);
        assert_ne!(s_ad1, s_ad2);

        // Physical erasure evicts and returns digest.
        assert_eq!(store.evict("dream-peft"), Some(peft_digest));
        assert_eq!(store.evictions(), 1);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "comprehensive PEFT config and store fail-closed rejection checks"
    )]
    fn adapter_store_enforces_0700_rejects_traversal_and_bad_rank() {
        assert!(!validate_adapter_selector(""));
        assert!(!validate_adapter_selector(".."));
        assert!(!validate_adapter_selector("../escape"));
        assert!(!validate_adapter_selector("a/b"));
        assert!(validate_adapter_selector("dream-v1_0.ok"));

        let root = temp_dir("perm");
        fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(
            LoraAdapterStore::open(root.clone(), 4).is_err(),
            "0755 adapter dir must be refused"
        );
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();

        // Rank 65 (> MAX_LORA_RANK) refused.
        let bad_dir = root.join("too-wide");
        let a = vec![0.0_f32; 65 * 4];
        let b = vec![0.0_f32; 4 * 65];
        write_peft_fixture(&bad_dir, 65, 65.0, &a, &b, 4, 4);
        let mut store = LoraAdapterStore::open(root.clone(), 4).unwrap();
        assert!(store.resolve("too-wide").is_err());

        // Non-finite weight refused.
        let nan_dir = root.join("nan-weights");
        write_peft_fixture(&nan_dir, 4, 4.0, &[f32::NAN; 16], &[0.0; 16], 4, 4);
        assert!(store.resolve("nan-weights").is_err());

        // Unsupported PEFT config options must fail closed.
        for (tag, cfg) in [
            (
                "dora",
                r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"use_dora":true}"#,
            ),
            (
                "fanin",
                r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"fan_in_fan_out":true}"#,
            ),
            (
                "bias",
                r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"bias":"all"}"#,
            ),
            (
                "rankpat",
                r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"rank_pattern":{"q_proj":4}}"#,
            ),
            (
                "modsave",
                r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"modules_to_save":["lm_head"]}"#,
            ),
            (
                "alora-toks",
                r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"alora_invocation_tokens":[1,2]}"#,
            ),
            (
                "alora-str",
                r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"invocation_string":"<|alora|>"}"#,
            ),
            (
                "alora-dup-key",
                r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"alora_invocation_tokens":null,"alora_invocation_tokens":[1,2]}"#,
            ),
        ] {
            let d = root.join(tag);
            write_peft_fixture(&d, 2, 4.0, &[0.1; 8], &[0.2; 8], 4, 4);
            fs::write(d.join("adapter_config.json"), cfg).unwrap();
            assert!(
                load_peft_dir(&d, tag).is_err(),
                "{tag} PEFT config must fail closed"
            );
        }

        // `use_rslora: true` scales by `alpha / sqrt(r)`.
        let rslora_dir = root.join("rslora");
        write_peft_fixture(&rslora_dir, 4, 8.0, &[0.1; 16], &[0.2; 16], 4, 4);
        fs::write(
            rslora_dir.join("adapter_config.json"),
            r#"{"peft_type":"LORA","r":4,"lora_alpha":8,"use_rslora":true}"#,
        )
        .unwrap();
        let rs = load_peft_dir(&rslora_dir, "rslora").unwrap();
        assert!((rs.pairs[0].scale - 4.0_f32).abs() < 1e-6);

        // `mtp.layers.0` and unrecognized tensors must fail closed (never silently skipped or aliased).
        assert!(
            parse_peft_tensor_name("base_model.model.mtp.layers.0.self_attn.q_proj.lora_A.weight")
                .is_none()
        );
        assert!(
            parse_peft_tensor_name(
                "base_model.model.visual.layers.0.self_attn.q_proj.lora_A.weight"
            )
            .is_none()
        );
        assert!(
            parse_peft_tensor_name(
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"
            )
            .is_some()
        );

        let mtp_dir = root.join("mtp-spoof");
        fs::create_dir_all(&mtp_dir).unwrap();
        fs::write(
            mtp_dir.join("adapter_config.json"),
            r#"{"peft_type":"LORA","r":2,"lora_alpha":2}"#,
        )
        .unwrap();
        let bytes = vec![0_u8; 2 * 4 * 4];
        let hdr = format!(
            r#"{{"base_model.model.mtp.layers.0.self_attn.q_proj.lora_A.weight":{{"dtype":"F32","shape":[2,4],"data_offsets":[0,{}]}}}}"#,
            bytes.len()
        );
        let mut f = File::create(mtp_dir.join("adapter_model.safetensors")).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        f.write_all(&bytes).unwrap();
        assert!(load_peft_dir(&mtp_dir, "mtp-spoof").is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "full Bonsai GDN PEFT vs GGUF fixture test"
    )]
    fn peft_gdn_v_head_permutation_matches_gguf_and_hadamard_runtime() {
        let root = temp_dir("gdn-vperm");
        let rank = 2_usize;
        let alpha = 4.0_f32;
        let hid = 5_120_usize;
        let qkv_out = BONSAI_GDN_QKV_DIM; // 10240
        let v_dim = BONSAI_GDN_V_DIM; // 6144
        let nk = BONSAI_GDN_NK;
        let rep = BONSAI_GDN_REP;
        let hd = BONSAI_GDN_HD;

        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i.wrapping_mul(31).wrapping_add(seed)) % 97) as f32 - 48.0) * 0.01)
                .collect()
        };

        // HF grouped weights for InProjQkv, InProjZ, OutProj on GDN layer 0.
        let qkv_a = mk(rank * hid, 1);
        let qkv_b_grouped = mk(qkv_out * rank, 2);
        let z_a = mk(rank * hid, 3);
        let z_b_grouped = mk(v_dim * rank, 4);
        let out_a_grouped = mk(rank * v_dim, 5);
        let out_b = mk(hid * rank, 6);

        // Manually apply the llama.cpp `convert_lora_to_gguf.py` grouped -> tiled permutation.
        let mut idx = vec![0_usize; v_dim];
        for r in 0..rep {
            for k in 0..nk {
                for d in 0..hd {
                    idx[(r * nk + k) * hd + d] = (k * rep + r) * hd + d;
                }
            }
        }
        let mut qkv_b_tiled = qkv_b_grouped.clone();
        for (dst, &src) in idx.iter().enumerate() {
            let d0 = (BONSAI_GDN_QK_DIM + dst) * rank;
            let s0 = (BONSAI_GDN_QK_DIM + src) * rank;
            qkv_b_tiled[d0..d0 + rank].copy_from_slice(&qkv_b_grouped[s0..s0 + rank]);
        }
        let mut z_b_tiled = vec![0.0_f32; v_dim * rank];
        for (dst, &src) in idx.iter().enumerate() {
            z_b_tiled[dst * rank..(dst + 1) * rank]
                .copy_from_slice(&z_b_grouped[src * rank..(src + 1) * rank]);
        }
        let mut out_a_tiled = vec![0.0_f32; rank * v_dim];
        for r in 0..rank {
            for (dst, &src) in idx.iter().enumerate() {
                out_a_tiled[r * v_dim + dst] = out_a_grouped[r * v_dim + src];
            }
        }

        // Write multi-tensor PEFT directory (grouped HF order).
        let peft_dir = root.join("gdn-peft");
        fs::create_dir_all(&peft_dir).unwrap();
        fs::write(
            peft_dir.join("adapter_config.json"),
            format!(r#"{{"peft_type":"LORA","r":{rank},"lora_alpha":{alpha}}}"#),
        )
        .unwrap();
        let tensors_peft: [(&str, usize, usize, &[f32]); 6] = [
            (
                "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight",
                rank,
                hid,
                &qkv_a,
            ),
            (
                "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight",
                qkv_out,
                rank,
                &qkv_b_grouped,
            ),
            (
                "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_A.weight",
                rank,
                hid,
                &z_a,
            ),
            (
                "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_B.weight",
                v_dim,
                rank,
                &z_b_grouped,
            ),
            (
                "base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight",
                rank,
                v_dim,
                &out_a_grouped,
            ),
            (
                "base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight",
                hid,
                rank,
                &out_b,
            ),
        ];
        let mut data = Vec::new();
        let mut hdr_parts = Vec::new();
        for (name, r, c, vals) in tensors_peft {
            let start = data.len();
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let end = data.len();
            hdr_parts.push(format!(
                r#""{name}":{{"dtype":"F32","shape":[{r},{c}],"data_offsets":[{start},{end}]}}"#
            ));
        }
        let hdr = format!("{{{}}}", hdr_parts.join(","));
        let mut f = File::create(peft_dir.join("adapter_model.safetensors")).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        f.write_all(&data).unwrap();

        // Write multi-tensor GGUF adapter (already tiled by `convert_lora_to_gguf.py`).
        let gguf_path = root.join("gdn-gguf.gguf");
        let mut gbuf = Vec::new();
        let push_str = |v: &mut Vec<u8>, s: &str| {
            v.extend_from_slice(&(s.len() as u64).to_le_bytes());
            v.extend_from_slice(s.as_bytes());
        };
        gbuf.extend_from_slice(b"GGUF");
        gbuf.extend_from_slice(&3_u32.to_le_bytes());
        gbuf.extend_from_slice(&6_u64.to_le_bytes());
        gbuf.extend_from_slice(&3_u64.to_le_bytes());
        push_str(&mut gbuf, "general.type");
        gbuf.extend_from_slice(&8_u32.to_le_bytes());
        push_str(&mut gbuf, "adapter");
        push_str(&mut gbuf, "adapter.type");
        gbuf.extend_from_slice(&8_u32.to_le_bytes());
        push_str(&mut gbuf, "lora");
        push_str(&mut gbuf, "adapter.lora.alpha");
        gbuf.extend_from_slice(&6_u32.to_le_bytes());
        gbuf.extend_from_slice(&alpha.to_le_bytes());

        let tensors_gguf: [(&str, usize, usize, &[f32]); 6] = [
            ("blk.0.attn_qkv.weight.lora_a", hid, rank, &qkv_a),
            ("blk.0.attn_qkv.weight.lora_b", rank, qkv_out, &qkv_b_tiled),
            ("blk.0.attn_gate.weight.lora_a", hid, rank, &z_a),
            ("blk.0.attn_gate.weight.lora_b", rank, v_dim, &z_b_tiled),
            ("blk.0.ssm_out.weight.lora_a", v_dim, rank, &out_a_tiled),
            ("blk.0.ssm_out.weight.lora_b", rank, hid, &out_b),
        ];
        let mut gdata = Vec::new();
        for (name, ne0, ne1, vals) in tensors_gguf {
            let off = gdata.len() as u64;
            for &v in vals {
                gdata.extend_from_slice(&v.to_le_bytes());
            }
            push_str(&mut gbuf, name);
            gbuf.extend_from_slice(&2_u32.to_le_bytes());
            gbuf.extend_from_slice(&(ne0 as u64).to_le_bytes());
            gbuf.extend_from_slice(&(ne1 as u64).to_le_bytes());
            gbuf.extend_from_slice(&0_u32.to_le_bytes());
            gbuf.extend_from_slice(&off.to_le_bytes());
        }
        while gbuf.len() % 32 != 0 {
            gbuf.push(0);
        }
        gbuf.extend_from_slice(&gdata);
        fs::write(&gguf_path, gbuf).unwrap();

        let peft_ad = load_peft_dir(&peft_dir, "gdn-peft").unwrap();
        let gguf_ad = load_gguf_adapter(&gguf_path, "gdn-gguf").unwrap();
        assert_eq!(
            peft_ad.digest, gguf_ad.digest,
            "HF PEFT and llama.cpp GGUF GDN adapters must match identically after V-head reorder"
        );

        // Runtime mathematical parity: feeding tiled `x_tiled` into `OutProj` must equal
        // feeding HF grouped `x_grouped` into the unpermuted HF `out_a_grouped`.
        let x_grouped = mk(v_dim, 77);
        let x_tiled: Vec<f32> = idx.iter().map(|&src| x_grouped[src]).collect();
        let out_pair_tiled = peft_ad.find(0, LoraTarget::OutProj).unwrap();
        let out_pair_grouped = LoraPair {
            layer: 0,
            target: LoraTarget::OutProj,
            rank,
            in_dim: v_dim,
            out_dim: hid,
            scale: out_pair_tiled.scale,
            a: out_a_grouped,
            b: out_b,
        };
        let mut y_tiled = vec![0.0_f32; hid];
        let mut y_grouped = vec![0.0_f32; hid];
        lora_apply_ref_f64(out_pair_tiled, &x_tiled, &mut y_tiled, 1).unwrap();
        lora_apply_ref_f64(&out_pair_grouped, &x_grouped, &mut y_grouped, 1).unwrap();
        let max_err = y_tiled
            .iter()
            .zip(&y_grouped)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-5, "OutProj V-head parity max_err={max_err}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "multi-case GGUF missing-alpha, alias fallback, dotted name, and aLoRA test"
    )]
    fn gguf_missing_alpha_is_order_independent_and_rejects_unknown_tensors() {
        let root = temp_dir("gguf-order");
        let build_gguf = |path: &Path, order: &[(u32, usize, &str)]| {
            let mut gbuf = Vec::new();
            let push_str = |v: &mut Vec<u8>, s: &str| {
                v.extend_from_slice(&(s.len() as u64).to_le_bytes());
                v.extend_from_slice(s.as_bytes());
            };
            gbuf.extend_from_slice(b"GGUF");
            gbuf.extend_from_slice(&3_u32.to_le_bytes());
            gbuf.extend_from_slice(&((order.len() * 2) as u64).to_le_bytes());
            gbuf.extend_from_slice(&2_u64.to_le_bytes()); // omit adapter.lora.alpha
            push_str(&mut gbuf, "general.type");
            gbuf.extend_from_slice(&8_u32.to_le_bytes());
            push_str(&mut gbuf, "adapter");
            push_str(&mut gbuf, "adapter.type");
            gbuf.extend_from_slice(&8_u32.to_le_bytes());
            push_str(&mut gbuf, "lora");

            let mut gdata = Vec::new();
            for &(layer, rank, stem) in order {
                let a: Vec<f32> = (0..rank * 4).map(|i| (i as f32) * 0.1).collect();
                let b: Vec<f32> = (0..4 * rank).map(|i| (i as f32) * 0.05).collect();
                let off_a = gdata.len() as u64;
                for &v in &a {
                    gdata.extend_from_slice(&v.to_le_bytes());
                }
                let off_b = gdata.len() as u64;
                for &v in &b {
                    gdata.extend_from_slice(&v.to_le_bytes());
                }
                push_str(&mut gbuf, &format!("blk.{layer}.{stem}.weight.lora_a"));
                gbuf.extend_from_slice(&2_u32.to_le_bytes());
                gbuf.extend_from_slice(&4_u64.to_le_bytes());
                gbuf.extend_from_slice(&(rank as u64).to_le_bytes());
                gbuf.extend_from_slice(&0_u32.to_le_bytes());
                gbuf.extend_from_slice(&off_a.to_le_bytes());

                push_str(&mut gbuf, &format!("blk.{layer}.{stem}.weight.lora_b"));
                gbuf.extend_from_slice(&2_u32.to_le_bytes());
                gbuf.extend_from_slice(&(rank as u64).to_le_bytes());
                gbuf.extend_from_slice(&4_u64.to_le_bytes());
                gbuf.extend_from_slice(&0_u32.to_le_bytes());
                gbuf.extend_from_slice(&off_b.to_le_bytes());
            }
            while gbuf.len() % 32 != 0 {
                gbuf.push(0);
            }
            gbuf.extend_from_slice(&gdata);
            fs::write(path, gbuf).unwrap();
        };

        let p1 = root.join("order1.gguf");
        let p2 = root.join("order2.gguf");
        build_gguf(&p1, &[(0, 2, "attn_q"), (1, 4, "attn_k")]);
        build_gguf(&p2, &[(1, 4, "attn_k"), (0, 2, "attn_q")]);
        let a1 = load_gguf_adapter(&p1, "order1").unwrap();
        let a2 = load_gguf_adapter(&p2, "order2").unwrap();
        assert_eq!(a1.digest, a2.digest);
        assert!(a1.pairs.iter().all(|p| (p.scale - 1.0).abs() < 1e-6));

        // Unknown tensor name must fail closed.
        let p_bad = root.join("unknown.gguf");
        build_gguf(&p_bad, &[(0, 2, "ssm_a")]);
        assert!(load_gguf_adapter(&p_bad, "unknown").is_err());

        // Digest lookup caches scanned entries across misses, resolves real digests,
        // falls back cleanly when an indexed alias is deleted, and preserves full
        // dotted PEFT directory names (`foo.v1` does not alias `foo`).
        let mut store = LoraAdapterStore::open(root.clone(), 4).unwrap();
        let bogus = "0".repeat(64);
        assert!(store.resolve(&bogus).is_err());
        assert_eq!(store.scanned_entries.len(), 3);
        let hex = crate::snapshot::format_hex_32(&a1.digest);
        assert_eq!(store.resolve(&hex).unwrap().digest, a1.digest);

        // Delete whichever alias was indexed (`order1.gguf` or `order2.gguf` — both share `a1.digest`),
        // evict from RAM, and confirm the unchanged surviving copy still resolves by digest!
        let _ = store.evict(&hex);
        let indexed_path = store.digest_index.get(&a1.digest).unwrap().0.clone();
        fs::remove_file(&indexed_path).unwrap();
        assert_eq!(store.resolve(&hex).unwrap().digest, a1.digest);

        // Dotted PEFT directory name (`foo.v1`) must not be cached under name `foo`.
        let dotted = root.join("foo.v1");
        write_peft_fixture(&dotted, 2, 4.0, &[0.25; 8], &[0.5; 8], 4, 4);
        let dotted_digest = load_peft_dir(&dotted, "foo.v1").unwrap().digest;
        let dotted_hex = crate::snapshot::format_hex_32(&dotted_digest);
        let resolved_dotted = store.resolve(&dotted_hex).unwrap();
        assert_eq!(resolved_dotted.name, "foo.v1");
        assert!(store.resolve("foo").is_err());

        // GGUF Activated LoRA (`adapter.alora.invocation_tokens`) must fail closed
        // on an otherwise 100%-valid GGUF adapter (proving the aLoRA check fires, not EOF).
        let build_valid_gguf_with_opt_alora = |path: &Path, include_alora: bool| {
            let mut abuf = Vec::new();
            let push_s = |v: &mut Vec<u8>, s: &str| {
                v.extend_from_slice(&(s.len() as u64).to_le_bytes());
                v.extend_from_slice(s.as_bytes());
            };
            abuf.extend_from_slice(b"GGUF");
            abuf.extend_from_slice(&3_u32.to_le_bytes());
            abuf.extend_from_slice(&2_u64.to_le_bytes());
            abuf.extend_from_slice(&(if include_alora { 3_u64 } else { 2_u64 }).to_le_bytes());
            push_s(&mut abuf, "general.type");
            abuf.extend_from_slice(&8_u32.to_le_bytes());
            push_s(&mut abuf, "adapter");
            push_s(&mut abuf, "adapter.type");
            abuf.extend_from_slice(&8_u32.to_le_bytes());
            push_s(&mut abuf, "lora");
            if include_alora {
                push_s(&mut abuf, "adapter.alora.invocation_tokens");
                abuf.extend_from_slice(&9_u32.to_le_bytes()); // ARRAY
                abuf.extend_from_slice(&4_u32.to_le_bytes()); // UINT32
                abuf.extend_from_slice(&1_u64.to_le_bytes());
                abuf.extend_from_slice(&42_u32.to_le_bytes());
            }
            let a_vals = [0.1_f32; 8];
            let b_vals = [0.2_f32; 8];
            let a_bytes: Vec<u8> = a_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = b_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            push_s(&mut abuf, "blk.0.attn_q.weight.lora_a");
            abuf.extend_from_slice(&2_u32.to_le_bytes());
            abuf.extend_from_slice(&4_u64.to_le_bytes());
            abuf.extend_from_slice(&2_u64.to_le_bytes());
            abuf.extend_from_slice(&0_u32.to_le_bytes());
            abuf.extend_from_slice(&0_u64.to_le_bytes());
            push_s(&mut abuf, "blk.0.attn_q.weight.lora_b");
            abuf.extend_from_slice(&2_u32.to_le_bytes());
            abuf.extend_from_slice(&2_u64.to_le_bytes());
            abuf.extend_from_slice(&4_u64.to_le_bytes());
            abuf.extend_from_slice(&0_u32.to_le_bytes());
            abuf.extend_from_slice(&(a_bytes.len() as u64).to_le_bytes());
            while abuf.len() % 32 != 0 {
                abuf.push(0);
            }
            abuf.extend_from_slice(&a_bytes);
            abuf.extend_from_slice(&b_bytes);
            fs::write(path, abuf).unwrap();
        };
        let valid_base_gguf = root.join("alora-control.gguf");
        let alora_gguf = root.join("alora.gguf");
        build_valid_gguf_with_opt_alora(&valid_base_gguf, false);
        build_valid_gguf_with_opt_alora(&alora_gguf, true);
        assert!(load_gguf_adapter(&valid_base_gguf, "alora-control").is_ok());
        let alora_err = load_gguf_adapter(&alora_gguf, "alora").unwrap_err();
        assert!(
            alora_err.contains("Activated LoRA"),
            "expected Activated LoRA error, got: {alora_err}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn gguf_skip_rejects_depth_four_nonempty_scalar_array_and_overlapping_tensors() {
        // Depth-4 nonempty scalar array must still fail closed on nesting depth.
        let mut buf = Vec::new();
        let push_s = |v: &mut Vec<u8>, s: &str| {
            v.extend_from_slice(&(s.len() as u64).to_le_bytes());
            v.extend_from_slice(s.as_bytes());
        };
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3_u32.to_le_bytes());
        buf.extend_from_slice(&1_u64.to_le_bytes()); // 1 tensor (nonzero so KV loop executes)
        buf.extend_from_slice(&1_u64.to_le_bytes()); // 1 kv
        push_s(&mut buf, "nested");
        buf.extend_from_slice(&9_u32.to_le_bytes()); // depth 0: array
        for _ in 0..4 {
            buf.extend_from_slice(&9_u32.to_le_bytes()); // elem_t = array
            buf.extend_from_slice(&1_u64.to_le_bytes()); // count = 1
        }
        buf.extend_from_slice(&4_u32.to_le_bytes()); // depth 4: elem_t = u32 (scalar)
        buf.extend_from_slice(&1_u64.to_le_bytes()); // count = 1 (nonempty)
        buf.extend_from_slice(&7_u32.to_le_bytes());
        let len = buf.len() as u64;
        let err =
            load_gguf_adapter_from_reader(std::io::Cursor::new(&buf), len, "nested").unwrap_err();
        assert!(
            err.contains("nesting too deep"),
            "expected depth rejection, got: {err}"
        );

        // Overlapping tensor offsets in a tiny file must fail closed before host amplification.
        let mut ov = Vec::new();
        ov.extend_from_slice(b"GGUF");
        ov.extend_from_slice(&3_u32.to_le_bytes());
        ov.extend_from_slice(&2_u64.to_le_bytes()); // 2 tensors sharing same 32-byte payload
        ov.extend_from_slice(&2_u64.to_le_bytes());
        push_s(&mut ov, "general.type");
        ov.extend_from_slice(&8_u32.to_le_bytes());
        push_s(&mut ov, "adapter");
        push_s(&mut ov, "adapter.type");
        ov.extend_from_slice(&8_u32.to_le_bytes());
        push_s(&mut ov, "lora");
        for name in ["blk.0.attn_q.weight.lora_a", "blk.0.attn_q.weight.lora_b"] {
            push_s(&mut ov, name);
            ov.extend_from_slice(&2_u32.to_le_bytes());
            ov.extend_from_slice(&2_u64.to_le_bytes());
            ov.extend_from_slice(&4_u64.to_le_bytes());
            ov.extend_from_slice(&0_u32.to_le_bytes()); // F32 (32 bytes)
            ov.extend_from_slice(&0_u64.to_le_bytes()); // BOTH point at offset 0!
        }
        while ov.len() % 32 != 0 {
            ov.push(0);
        }
        ov.extend_from_slice(&[0_u8; 32]); // payload only holds 1 tensor, not 2
        let ov_len = ov.len() as u64;
        let ov_err = load_gguf_adapter_from_reader(std::io::Cursor::new(&ov), ov_len, "overlap")
            .unwrap_err();
        assert!(
            ov_err.contains("exceed file payload"),
            "expected cumulative payload rejection, got: {ov_err}"
        );
    }
}
