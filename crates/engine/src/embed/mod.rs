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
#[cfg(target_os = "macos")]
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

    /// Compute L2-normalized embeddings for `inputs`, optionally truncating to
    /// `dimensions` (`1..=info().embedding_dim`) and re-normalizing (Matryoshka).
    ///
    /// # Errors
    ///
    /// Returns a descriptive error if inputs violate batch/length bounds,
    /// `dimensions` is outside `1..=embedding_dim`, or backend execution fails.
    fn embed(
        &mut self,
        inputs: &[String],
        dimensions: Option<usize>,
    ) -> Result<EmbedOutput, String>;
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
                if let Ok(gpu) = cuda::EmbeddingGemma2Cuda::try_from_cpu(&cpu_engine) {
                    return Ok(Box::new(gpu));
                }
            }
            #[cfg(target_os = "macos")]
            {
                if let Ok(gpu) = metal::EmbeddingGemma2Metal::try_from_cpu(&cpu_engine) {
                    return Ok(Box::new(gpu));
                }
            }
            Ok(Box::new(cpu_engine))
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

#[cfg(target_os = "macos")]
fn load_metal_backend(cpu: &gemma2::EmbeddingGemma2Cpu) -> Result<Box<dyn EmbedModel>, String> {
    let gpu = metal::EmbeddingGemma2Metal::try_from_cpu(cpu)?;
    Ok(Box::new(gpu))
}

#[cfg(not(target_os = "macos"))]
fn load_metal_backend(_cpu: &gemma2::EmbeddingGemma2Cpu) -> Result<Box<dyn EmbedModel>, String> {
    Err("Metal embedding backend is only supported on macOS".to_owned())
}

/// Apply optional Matryoshka truncation (`1..=raw.len()`) and L2 normalization in
/// `f64`, rejecting non-finite outputs.
///
/// # Errors
///
/// Returns an error if `raw` is empty, `dimensions` is outside `1..=raw.len()`,
/// or any element is NaN/Inf.
#[allow(
    clippy::cast_possible_truncation,
    reason = "intentional f64 -> f32 narrowing after high-precision L2 normalization"
)]
pub fn finalize_embedding(raw: &[f32], dimensions: Option<usize>) -> Result<Vec<f32>, String> {
    if raw.is_empty() {
        return Err("embedding output vector is empty".to_owned());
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
    let mut sum_sq = 0.0_f64;
    for &v in slice {
        if !v.is_finite() {
            return Err("embedding forward pass produced non-finite activation".to_owned());
        }
        let vf = f64::from(v);
        sum_sq += vf * vf;
    }
    let inv_norm = 1.0_f64 / sum_sq.sqrt().max(1e-12_f64);
    let mut out = Vec::with_capacity(dim);
    for &v in slice {
        let scaled = (f64::from(v) * inv_norm) as f32;
        if !scaled.is_finite() {
            return Err("embedding normalization produced non-finite value".to_owned());
        }
        out.push(scaled);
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
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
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
}
