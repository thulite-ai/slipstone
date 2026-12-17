//! Pure-Rust text embedding engines (`EmbeddingGemma-2`) for `slipstone embed`
//! and OpenAI-compatible `POST /v1/embeddings`.
//!
//! Zero external crate dependencies, safe-only Rust, fail-closed
//! safetensors loading via `O_NOFOLLOW`, Matryoshka dimension truncation with
//! L2 re-normalization, and CPU SIMD (`ffi::simd`) + optional GPU backends.
#![forbid(unsafe_code)]

#[cfg(target_os = "linux")]
pub mod cuda;
pub mod gemma2;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod metal;
pub mod msl;
pub mod ptx;

use std::fmt;
use std::path::Path;

/// Maximum number of input strings accepted in a single `/v1/embeddings` request.
pub const MAX_EMBED_BATCH: usize = 64;

/// Maximum UTF-8 byte length of a single input string (256 KiB).
pub const MAX_EMBED_INPUT_BYTES: usize = 256 * 1024;

/// Default maximum sequence length in tokens per input (including `<bos>` and `<eos>`).
pub const DEFAULT_EMBED_MAX_SEQ_LEN: usize = 8192;

/// Hard upper bound on configurable `--embed-max-tokens` per input.
pub const HARD_EMBED_MAX_SEQ_LEN: usize = 32_768;

/// Maximum total tokens across all inputs in a single batch request.
pub const MAX_EMBED_BATCH_TOKENS: usize = 32_768;

/// Maximum packed varlen tokens dispatched together in a single GPU forward pass.
///
/// Multiple shorter sequences in one `/v1/embeddings` batch are packed
/// contiguously without padding up to this ceiling (bounded by `max_seq_len`)
/// so weight matrices are read once across the batch while peak activation
/// memory stays bounded and between-chunk cancellation stays responsive.
/// A single sequence longer than this ceiling still runs alone up to `max_seq_len`.
pub const MAX_PACKED_CHUNK_TOKENS: usize = 4096;

/// Requested output encoding for `/v1/embeddings`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmbedEncodingFormat {
    /// JSON array of finite IEEE 754 `f32` numbers.
    #[default]
    Float,
    /// RFC 4648 standard base64 string of packed little-endian `f32` bytes.
    Base64,
}

/// Execution backend selection for embedding inference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmbedDevice {
    /// Automatically prefer CUDA (Linux) or Metal 4 (macOS) when available,
    /// falling back transparently to runtime-dispatched CPU SIMD.
    #[default]
    Auto,
    /// Force the runtime-dispatched CPU SIMD backend (`AVX-512` / `AVX2` / `NEON`).
    Cpu,
    /// Require the NVIDIA CUDA PTX backend (fails closed if unavailable).
    Cuda,
    /// Require the Apple Silicon Metal 4 MSL backend (fails closed if unavailable).
    Metal,
}

impl EmbedDevice {
    /// Parse a CLI `--embed-device` flag value.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if `value` is not `auto`, `cpu`, `cuda`, or `metal`.
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            "metal" => Ok(Self::Metal),
            other => Err(format!(
                "unknown --embed-device {other:?} (expected auto, cpu, cuda, or metal)"
            )),
        }
    }
}

/// Immutable metadata describing a loaded embedding model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbedModelInfo {
    /// Public model identifier exposed on `/v1/models` and matched on `/v1/embeddings`.
    pub alias: String,
    /// Architecture name (e.g. `"embedding_gemma2_text"`).
    pub arch: String,
    /// Native output embedding dimensionality before optional Matryoshka truncation.
    pub embedding_dim: usize,
    /// Maximum permitted token sequence length per input.
    pub max_seq_len: usize,
    /// Canonical SHA-256 fingerprint of the active model configuration and weights.
    pub model_digest: [u8; 32],
    /// Active execution backend description (e.g. `"cuda-ptx"`, `"metal-msl"`, `"cpu-simd (...)"`).
    pub backend: String,
}

/// Structured error returned by [`EmbedModel`] preparation and execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbedError {
    /// Client request violated batch, byte, dimension, or input constraints (`400 invalid_request_error`).
    InvalidInput(String),
    /// Tokenized input or batch exceeded sequence/batch token ceilings (`400 context_length_exceeded`).
    ContextLengthExceeded(String),
    /// Caller disconnected or server is shutting down before the batch finished.
    Cancelled,
    /// Backend execution, hardware, or numerical failure (`500 embed_error`).
    Internal(String),
}

impl fmt::Display for EmbedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) | Self::ContextLengthExceeded(msg) | Self::Internal(msg) => {
                f.write_str(msg)
            }
            Self::Cancelled => f.write_str("embedding request cancelled"),
        }
    }
}

impl std::error::Error for EmbedError {}

/// Pre-tokenized, validated embedding batch ready for GPU/CPU execution.
///
/// Separating preparation from forward execution lets HTTP servers reject
/// invalid or over-context batches before `x402` settlement without wasting
/// compute or charging buyers for invalid inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedEmbedBatch {
    pub(crate) sequences: Vec<Vec<u32>>,
    pub(crate) prompt_tokens: usize,
    pub(crate) dimensions: Option<usize>,
}

impl PreparedEmbedBatch {
    /// Construct a validated batch for custom downstream [`EmbedModel`]
    /// implementations.
    #[must_use]
    pub fn new(sequences: Vec<Vec<u32>>, prompt_tokens: usize, dimensions: Option<usize>) -> Self {
        Self {
            sequences,
            prompt_tokens,
            dimensions,
        }
    }

    /// Number of sequences in this batch.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sequences.len()
    }

    /// Whether the batch is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sequences.is_empty()
    }

    /// Tokenized input sequences in input order.
    #[must_use]
    pub fn sequences(&self) -> &[Vec<u32>] {
        &self.sequences
    }

    /// Total tokenized prompt tokens across all sequences in the batch.
    #[must_use]
    pub const fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    /// Optional Matryoshka output dimensionality requested for this batch.
    #[must_use]
    pub const fn dimensions(&self) -> Option<usize> {
        self.dimensions
    }
}

/// Output of one batched embedding call.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbedOutput {
    /// L2-normalized embedding vectors, one per input string in input order.
    pub embeddings: Vec<Vec<f32>>,
    /// Total tokenized prompt tokens processed across all inputs in the batch.
    pub prompt_tokens: usize,
    /// Dimensionality of each returned vector.
    pub embedding_dim: usize,
}

/// Engine-independent interface for text embedding models used by `slipstone embed`
/// and `POST /v1/embeddings`.
///
/// Mirrors [`crate::inkling2::serve::Model`]: intentionally does not require
/// `Send + Sync` so CUDA and Metal GPU contexts stay pinned to the worker thread.
pub trait EmbedModel: fmt::Debug {
    /// Static metadata for this loaded embedding model.
    fn info(&self) -> &EmbedModelInfo;

    /// Validate `inputs` and `dimensions` and tokenize every input before GPU/CPU
    /// inference runs.
    ///
    /// # Errors
    ///
    /// Returns [`EmbedError::InvalidInput`] or [`EmbedError::ContextLengthExceeded`]
    /// if the batch violates size, dimension, byte, or token limits.
    fn prepare_batch(
        &self,
        inputs: &[String],
        dimensions: Option<usize>,
    ) -> Result<PreparedEmbedBatch, EmbedError>;

    /// Run embedding inference for a previously validated [`PreparedEmbedBatch`],
    /// polling `cancelled` between sequences so long batches abort promptly on
    /// client disconnect or server shutdown.
    ///
    /// # Errors
    ///
    /// Returns [`EmbedError::Cancelled`] if `cancelled()` returns `true` before
    /// completion, or [`EmbedError::Internal`] on backend failure.
    fn embed_prepared(
        &mut self,
        batch: &PreparedEmbedBatch,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<EmbedOutput, EmbedError>;

    /// Convenience wrapper: prepare and compute L2-normalized embeddings for
    /// `inputs` with optional Matryoshka `dimensions` (`1..=info().embedding_dim`).
    ///
    /// # Errors
    ///
    /// Returns [`EmbedError`] if preparation or backend execution fails.
    fn embed(
        &mut self,
        inputs: &[String],
        dimensions: Option<usize>,
    ) -> Result<EmbedOutput, EmbedError> {
        let prepared = self.prepare_batch(inputs, dimensions)?;
        self.embed_prepared(&prepared, &|| false)
    }
}

/// Partition tokenized sequences into contiguous packed-varlen chunk ranges.
///
/// Consecutive sequences are packed into one chunk while their combined token
/// count stays `<= chunk_token_cap` and sequence count stays `<= max_batch`.
/// Any single sequence longer than `chunk_token_cap` occupies its own 1-element
/// chunk (still subject to `max_seq_len` validation).
#[must_use]
pub(crate) fn pack_varlen_chunks(
    sequences: &[Vec<u32>],
    chunk_token_cap: usize,
    max_batch: usize,
) -> Vec<std::ops::Range<usize>> {
    let cap_tok = chunk_token_cap.max(1);
    let cap_seq = max_batch.max(1);
    let mut chunks = Vec::new();
    let mut i = 0_usize;
    while i < sequences.len() {
        let start = i;
        let mut tok_sum = sequences.get(i).map_or(0, Vec::len);
        i = i.saturating_add(1);
        while i < sequences.len() && i.saturating_sub(start) < cap_seq {
            let next_len = sequences.get(i).map_or(0, Vec::len);
            if tok_sum.saturating_add(next_len) > cap_tok {
                break;
            }
            tok_sum = tok_sum.saturating_add(next_len);
            i = i.saturating_add(1);
        }
        chunks.push(start..i);
    }
    chunks
}

/// Load an `EmbeddingGemma-2` text embedding model from a local Hugging Face
/// directory (`config.json`, `tokenizer.json`, `model.safetensors`).
///
/// # Errors
///
/// Fails closed if the directory is missing required files, contains symlinks
/// or non-regular weight files, has malformed or unsupported config/tensors,
/// or if an explicitly requested GPU backend (`cuda`/`metal`) is unavailable.
pub fn load_embedding_model(
    dir: &Path,
    alias: Option<&str>,
    max_seq_len: usize,
    device: EmbedDevice,
) -> Result<Box<dyn EmbedModel>, String> {
    if !(4..=HARD_EMBED_MAX_SEQ_LEN).contains(&max_seq_len) {
        return Err(format!(
            "embed max_seq_len {max_seq_len} outside 4..={HARD_EMBED_MAX_SEQ_LEN}"
        ));
    }
    let cpu_engine = gemma2::EmbeddingGemma2Cpu::load(dir, alias, max_seq_len)?;
    match device {
        EmbedDevice::Cpu => Ok(Box::new(cpu_engine)),
        EmbedDevice::Cuda => load_cuda_backend(&cpu_engine),
        EmbedDevice::Metal => load_metal_backend(&cpu_engine),
        EmbedDevice::Auto => {
            #[cfg(target_os = "linux")]
            {
                match cuda::EmbeddingGemma2Cuda::try_from_cpu(&cpu_engine) {
                    Ok(gpu) => return Ok(Box::new(gpu)),
                    Err(e) => {
                        eprintln!(
                            "embed: CUDA unavailable ({e}); falling back to {}",
                            cpu_engine.info().backend
                        );
                    }
                }
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                match metal::EmbeddingGemma2Metal::try_from_cpu(&cpu_engine) {
                    Ok(gpu) => return Ok(Box::new(gpu)),
                    Err(e) => {
                        eprintln!(
                            "embed: Metal unavailable ({e}); falling back to {}",
                            cpu_engine.info().backend
                        );
                    }
                }
            }
            Ok(Box::new(cpu_engine))
        }
    }
}

/// Load an `EmbeddingGemma-2` model sharing an existing hardened CUDA
/// [`crate::ffi::cuda::Context`] (and its [`crate::latch::FaultLatch`] and live
/// allocation counter) when co-hosted with a CUDA generation engine.
///
/// # Errors
///
/// Fails closed on invalid `max_seq_len`, model loading errors, or GPU backend
/// errors when `device == EmbedDevice::Cuda`.
#[cfg(target_os = "linux")]
pub fn load_embedding_model_with_cuda_context(
    dir: &Path,
    alias: Option<&str>,
    max_seq_len: usize,
    device: EmbedDevice,
    ctx: crate::ffi::cuda::Context,
) -> Result<Box<dyn EmbedModel>, String> {
    if !(4..=HARD_EMBED_MAX_SEQ_LEN).contains(&max_seq_len) {
        return Err(format!(
            "embed max_seq_len {max_seq_len} outside 4..={HARD_EMBED_MAX_SEQ_LEN}"
        ));
    }
    let cpu_engine = gemma2::EmbeddingGemma2Cpu::load(dir, alias, max_seq_len)?;
    match device {
        EmbedDevice::Cpu => Ok(Box::new(cpu_engine)),
        EmbedDevice::Cuda => {
            let gpu = cuda::EmbeddingGemma2Cuda::try_from_cpu_with_context(&cpu_engine, ctx)?;
            Ok(Box::new(gpu))
        }
        EmbedDevice::Metal => Err("Metal embedding backend is only supported on macOS".to_owned()),
        EmbedDevice::Auto => {
            if ctx.is_poisoned() {
                return Err(
                    "shared CUDA context is already poisoned; refusing CPU fallback for embeddings"
                        .to_owned(),
                );
            }
            match cuda::EmbeddingGemma2Cuda::try_from_cpu_with_context(&cpu_engine, ctx.clone()) {
                Ok(gpu) => Ok(Box::new(gpu)),
                Err(e) => {
                    if ctx.is_poisoned() {
                        return Err(format!(
                            "CUDA embedding initialization poisoned shared GPU context: {e}"
                        ));
                    }
                    eprintln!(
                        "embed: CUDA unavailable ({e}); falling back to {}",
                        cpu_engine.info().backend
                    );
                    Ok(Box::new(cpu_engine))
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn load_cuda_backend(cpu: &gemma2::EmbeddingGemma2Cpu) -> Result<Box<dyn EmbedModel>, String> {
    let gpu = cuda::EmbeddingGemma2Cuda::try_from_cpu(cpu)?;
    Ok(Box::new(gpu))
}

#[cfg(not(target_os = "linux"))]
fn load_cuda_backend(_cpu: &gemma2::EmbeddingGemma2Cpu) -> Result<Box<dyn EmbedModel>, String> {
    Err("CUDA embedding backend is only supported on Linux".to_owned())
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn load_metal_backend(cpu: &gemma2::EmbeddingGemma2Cpu) -> Result<Box<dyn EmbedModel>, String> {
    let gpu = metal::EmbeddingGemma2Metal::try_from_cpu(cpu)?;
    Ok(Box::new(gpu))
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn load_metal_backend(_cpu: &gemma2::EmbeddingGemma2Cpu) -> Result<Box<dyn EmbedModel>, String> {
    Err("Metal embedding backend is only supported on Apple Silicon macOS".to_owned())
}

/// Apply optional Matryoshka truncation (`1..=raw.len()`) and L2 normalization in
/// `f64`, rejecting any non-finite coordinate (including discarded suffixes) and
/// rejecting zero-norm vectors that cannot be unit-normalized.
///
/// # Errors
///
/// Returns an error if `raw` is empty, `dimensions` is outside `1..=raw.len()`,
/// any element of `raw` is NaN/Inf, or the selected slice has zero L2 norm.
#[allow(
    clippy::cast_possible_truncation,
    reason = "intentional f64 -> f32 narrowing after high-precision L2 normalization"
)]
pub fn finalize_embedding(raw: &[f32], dimensions: Option<usize>) -> Result<Vec<f32>, String> {
    if raw.is_empty() {
        return Err("embedding output vector is empty".to_owned());
    }
    for &v in raw {
        if !v.is_finite() {
            return Err("embedding forward pass produced non-finite activation".to_owned());
        }
    }
    let dim = match dimensions {
        Some(d) if d == 0 || d > raw.len() => {
            return Err(format!("dimensions {d} out of range 1..={}", raw.len()));
        }
        Some(d) => d,
        None => raw.len(),
    };
    let slice = raw
        .get(..dim)
        .ok_or_else(|| format!("dimensions {dim} exceeds vector length {}", raw.len()))?;
    // Scale by max-abs in f64 before squaring so tiny nonzero prefixes (e.g. 1e-20)
    // and huge finite prefixes never underflow/overflow `sum_sq` in f64.
    let mut max_abs = 0.0_f64;
    for &v in slice {
        let a = f64::from(v).abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return Err("embedding output vector has zero L2 norm and cannot be normalized".to_owned());
    }
    let mut sum_sq = 0.0_f64;
    for &v in slice {
        let scaled = f64::from(v) / max_abs;
        sum_sq += scaled * scaled;
    }
    let norm = max_abs * sum_sq.sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return Err("embedding normalization produced invalid norm".to_owned());
    }
    let mut out = Vec::with_capacity(dim);
    for &v in slice {
        let unit = (f64::from(v) / norm) as f32;
        if !unit.is_finite() {
            return Err("embedding normalization produced non-finite value".to_owned());
        }
        out.push(unit);
    }
    Ok(out)
}

/// Encode a slice of `f32` embedding values as RFC 4648 standard base64 over
/// their packed little-endian IEEE 754 byte representation (OpenAI
/// `encoding_format: "base64"`).
#[must_use]
#[allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    reason = "6-bit indices are masked to 0..64 into the 64-byte alphabet and chunk lengths are bounded to 1..=3"
)]
pub fn encode_f32_base64(values: &[f32]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::with_capacity(values.len().saturating_mul(4));
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3).saturating_mul(4));
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(char::from(TABLE[((triple >> 18) & 0x3f) as usize]));
        out.push(char::from(TABLE[((triple >> 12) & 0x3f) as usize]));
        if chunk.len() > 1 {
            out.push(char::from(TABLE[((triple >> 6) & 0x3f) as usize]));
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(char::from(TABLE[(triple & 0x3f) as usize]));
        } else {
            out.push('=');
        }
    }
    out
}

/// Cosine similarity between two equal-length vectors in `f64`.
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut max_a = 0.0_f64;
    let mut max_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return 0.0;
        }
        max_a = max_a.max(f64::from(x).abs());
        max_b = max_b.max(f64::from(y).abs());
    }
    if max_a == 0.0 || max_b == 0.0 {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x) / max_a;
        let yf = f64::from(y) / max_b;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return 0.0;
    }
    dot / denom
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "unit tests")]
    use super::*;

    #[test]
    fn finalize_embedding_normalizes_and_truncates_matryoshka() {
        let raw = [3.0_f32, 4.0, 12.0, 0.0];
        let full = finalize_embedding(&raw, None).unwrap();
        let full_norm: f64 = full
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        assert!((full_norm - 1.0).abs() < 1e-6);

        let m2 = finalize_embedding(&raw, Some(2)).unwrap();
        assert_eq!(m2.len(), 2);
        assert!((m2[0] - 0.6).abs() < 1e-6);
        assert!((m2[1] - 0.8).abs() < 1e-6);

        assert!(finalize_embedding(&raw, Some(0)).is_err());
        assert!(finalize_embedding(&raw, Some(5)).is_err());
        assert!(finalize_embedding(&[f32::NAN, 1.0], None).is_err());
        // Discarded suffix NaN/Inf must still fail closed.
        assert!(finalize_embedding(&[1.0, f32::NAN], Some(1)).is_err());
        assert!(finalize_embedding(&[1.0, f32::INFINITY], Some(1)).is_err());
        // Zero-norm prefix cannot be unit-normalized and must fail closed.
        assert!(finalize_embedding(&[0.0, 1.0], Some(1)).is_err());
        assert!(finalize_embedding(&[0.0, 0.0], None).is_err());
        // Tiny nonzero prefix normalizes accurately to unit norm in f64.
        let tiny = finalize_embedding(&[3e-20_f32, 4e-20_f32], None).unwrap();
        assert!((tiny[0] - 0.6).abs() < 1e-6);
        assert!((tiny[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn encode_f32_base64_matches_standard_le_bytes() {
        // 1.0_f32 LE = [0x00, 0x00, 0x80, 0x3f] -> base64 "AACAPw=="
        assert_eq!(encode_f32_base64(&[1.0_f32]), "AACAPw==");
        // [0.0, -1.0, 0.5] = 12 bytes (multiple of 3, no padding):
        // bytes: 00 00 00 | 00 00 00 | 80 bf 00 | 00 00 3f
        let b64 = encode_f32_base64(&[0.0_f32, -1.0_f32, 0.5_f32]);
        assert_eq!(b64.len(), 16);
        assert!(!b64.ends_with('='));
        assert_eq!(b64, "AAAAAAAAgL8AAAA/");
    }

    #[test]
    fn embed_device_parses_known_values_and_rejects_unknown() {
        assert_eq!(EmbedDevice::parse("auto").unwrap(), EmbedDevice::Auto);
        assert_eq!(EmbedDevice::parse("CPU").unwrap(), EmbedDevice::Cpu);
        assert_eq!(EmbedDevice::parse("cuda").unwrap(), EmbedDevice::Cuda);
        assert_eq!(EmbedDevice::parse("metal").unwrap(), EmbedDevice::Metal);
        assert!(EmbedDevice::parse("vulkan").is_err());
    }

    #[test]
    fn pack_varlen_chunks_respects_token_and_batch_ceilings() {
        let seqs = vec![
            vec![1_u32; 100],
            vec![1_u32; 150],
            vec![1_u32; 200],
            vec![1_u32; 600],
            vec![1_u32; 50],
            vec![1_u32; 50],
            vec![1_u32; 50],
        ];
        assert_eq!(
            pack_varlen_chunks(&seqs, 300, 64),
            vec![0..2, 2..3, 3..4, 4..7]
        );
        assert_eq!(
            pack_varlen_chunks(&seqs, 10_000, 2),
            vec![0..2, 2..4, 4..6, 6..7]
        );
        assert_eq!(
            pack_varlen_chunks(&[], 4096, 64),
            Vec::<std::ops::Range<usize>>::new()
        );
    }
}
