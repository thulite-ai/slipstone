//! Compact Platonic JEPA representation encoder and orthogonal rotation bridge (`v0.5.0`).
//!
//! Grounded in Balestriero & LeCun's Platonic Representation / JEPA geometry:
//! - Compact transformer encoder (`33M–109M` parameter class: learned token &
//!   position embeddings, pre-LayerNorm multi-head self-attention, GELU MLP,
//!   mean or CLS pooling, L2 normalization) running cleanly with zero crates.io
//!   dependencies and exact `f64` attention/norm accumulation.
//! - Optional orthogonality-verified linear rotation bridge `Q`
//!   (`OrthogonalBridge`) enforcing `||Q^T Q - I||_F < tol` (or `||Q Q^T - I||_F`
//!   for wide-to-narrow projections) fail-closed at load time so cross-model
//!   representation transfers preserve Euclidean norms and cosine geometry.
//! - Fail-closed safetensors loader (`O_NOFOLLOW | O_NONBLOCK`, regular files,
//!   strict shape and finiteness validation) backing `POST /v1/embeddings`.
#![forbid(unsafe_code)]
#![allow(
    clippy::doc_markdown,
    reason = "ML acronyms (JEPA, GELU, CLS, MHA, L2, RoPE)"
)]

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use slipstone_text::go_json::{self, Json};

use crate::ffi::sys;

/// Maximum permitted JEPA safetensors model file size (2 GiB safety bound).
pub const MAX_JEPA_FILE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Maximum permitted `jepa_config.json` length (1 MiB).
const MAX_JEPA_CONFIG_BYTES: usize = 1024 * 1024;

/// Maximum permitted safetensors header length (16 MiB).
const MAX_ST_HEADER_BYTES: usize = 16 * 1024 * 1024;

/// Default Frobenius orthogonality tolerance `||Q^T Q - I||_F` for [`OrthogonalBridge`].
pub const DEFAULT_ORTHOGONALITY_TOL: f64 = 1e-3;

/// Sequence pooling mode producing one embedding vector per input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PoolingMode {
    /// Mean pool over all non-empty sequence tokens.
    #[default]
    Mean,
    /// Take token position `0` (`[CLS]`).
    Cls,
}

/// Architecture hyperparameters for a compact Platonic JEPA encoder.
#[derive(Clone, Debug, PartialEq)]
pub struct JepaConfig {
    /// Vocabulary size (`>= 256` for byte-level fallback, or custom vocab).
    pub vocab_size: usize,
    /// Transformer hidden dimension (`hidden_dim = num_heads * head_dim`).
    pub hidden_dim: usize,
    /// Number of transformer encoder layers.
    pub num_layers: usize,
    /// Number of self-attention heads.
    pub num_heads: usize,
    /// Intermediate MLP width (typically `4 * hidden_dim`).
    pub ffn_dim: usize,
    /// Maximum supported token sequence length.
    pub max_seq_len: usize,
    /// LayerNorm epsilon (typically `1e-5` or `1e-6`).
    pub layer_norm_eps: f32,
    /// Sequence pooling mode (`Mean` or `Cls`).
    pub pooling: PoolingMode,
    /// Whether to L2-normalize the final embedding vector.
    pub l2_normalize: bool,
    /// Optional orthogonality tolerance for [`OrthogonalBridge`] validation.
    pub bridge_orthogonality_tol: f64,
}

impl JepaConfig {
    /// Validate architectural consistency before allocating or loading weights.
    ///
    /// # Errors
    ///
    /// Returns a reason if any dimension is zero, `hidden_dim` is not divisible
    /// by `num_heads`, or `layer_norm_eps` is non-positive/non-finite.
    pub fn validate(&self) -> Result<usize, String> {
        if self.vocab_size == 0
            || self.hidden_dim == 0
            || self.num_layers == 0
            || self.num_heads == 0
            || self.ffn_dim == 0
            || self.max_seq_len == 0
        {
            return Err("JEPA config has zero dimension".to_owned());
        }
        if !self.hidden_dim.is_multiple_of(self.num_heads) {
            return Err(format!(
                "hidden_dim ({}) must be divisible by num_heads ({})",
                self.hidden_dim, self.num_heads
            ));
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps <= 0.0 {
            return Err("layer_norm_eps must be finite and positive".to_owned());
        }
        if !self.bridge_orthogonality_tol.is_finite() || self.bridge_orthogonality_tol <= 0.0 {
            return Err("bridge_orthogonality_tol must be finite and positive".to_owned());
        }
        self.hidden_dim
            .checked_div(self.num_heads)
            .ok_or_else(|| "num_heads must be non-zero".to_owned())
    }
}

/// Orthonormality-verified linear rotation bridge `Q` (`[out_dim, in_dim]` row-major).
///
/// Enforces `||Q^T Q - I||_F < tol` (when `out_dim >= in_dim`) or
/// `||Q Q^T - I||_F < tol` (when `out_dim < in_dim`) so geometry, norms, and
/// cosine similarities remain invariant across representation spaces.
#[derive(Clone, Debug)]
pub struct OrthogonalBridge {
    /// Input representation width.
    pub in_dim: usize,
    /// Output representation width.
    pub out_dim: usize,
    /// Row-major `[out_dim, in_dim]` orthonormal matrix `Q`.
    pub q: Vec<f32>,
    /// Verified Frobenius orthogonality residual at construction time.
    pub frobenius_error: f64,
}

impl OrthogonalBridge {
    /// Validate finiteness, shape, and Frobenius orthogonality `<= tol`, returning
    /// the verified bridge.
    ///
    /// # Errors
    ///
    /// Returns a reason if `q` has wrong length, non-finite entries, or exceeds `tol`.
    pub fn try_new(in_dim: usize, out_dim: usize, q: Vec<f32>, tol: f64) -> Result<Self, String> {
        if in_dim == 0 || out_dim == 0 {
            return Err("bridge dimensions must be non-zero".to_owned());
        }
        let need = out_dim
            .checked_mul(in_dim)
            .ok_or_else(|| "bridge matrix size overflow".to_owned())?;
        if q.len() != need {
            return Err(format!("bridge Q length {} != {out_dim}*{in_dim}", q.len()));
        }
        if q.iter().any(|v| !v.is_finite()) {
            return Err("bridge Q contains non-finite value".to_owned());
        }
        let err = frobenius_orthogonality_error(&q, out_dim, in_dim);
        if !err.is_finite() || err > tol {
            return Err(format!(
                "bridge Q failed orthogonality check: ||Q^T Q - I||_F = {err:.6e} > tol {tol:.6e}"
            ));
        }
        Ok(Self {
            in_dim,
            out_dim,
            q,
            frobenius_error: err,
        })
    }

    /// Apply exact `f64`-accumulated orthogonal rotation `y = Q x`.
    ///
    /// # Errors
    ///
    /// Returns a reason if `x.len() != self.in_dim`.
    pub fn apply(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        if x.len() != self.in_dim {
            return Err(format!(
                "bridge input len {} != expected {}",
                x.len(),
                self.in_dim
            ));
        }
        let mut out = Vec::with_capacity(self.out_dim);
        for r in 0..self.out_dim {
            let row_off = r.saturating_mul(self.in_dim);
            let mut acc = 0.0_f64;
            for (c, &xv) in x.iter().enumerate() {
                let qv = f64::from(
                    self.q
                        .get(row_off.saturating_add(c))
                        .copied()
                        .unwrap_or(0.0),
                );
                acc += qv * f64::from(xv);
            }
            #[allow(clippy::cast_possible_truncation, reason = "f64 accumulation to f32")]
            out.push(acc as f32);
        }
        Ok(out)
    }
}

/// Compute Frobenius orthogonality residual in exact `f64`:
/// - `out_dim >= in_dim`: `||Q^T Q - I_{in_dim}||_F`
/// - `out_dim < in_dim`:  `||Q Q^T - I_{out_dim}||_F`
#[must_use]
pub fn frobenius_orthogonality_error(q: &[f32], out_dim: usize, in_dim: usize) -> f64 {
    let mut sum_sq = 0.0_f64;
    if out_dim >= in_dim {
        for i in 0..in_dim {
            for j in 0..in_dim {
                let mut dot = 0.0_f64;
                for r in 0..out_dim {
                    let base = r.saturating_mul(in_dim);
                    let a = f64::from(q.get(base.saturating_add(i)).copied().unwrap_or(0.0));
                    let b = f64::from(q.get(base.saturating_add(j)).copied().unwrap_or(0.0));
                    dot += a * b;
                }
                let target = if i == j { 1.0 } else { 0.0 };
                let diff = dot - target;
                sum_sq += diff * diff;
            }
        }
    } else {
        for i in 0..out_dim {
            let ri = i.saturating_mul(in_dim);
            for j in 0..out_dim {
                let rj = j.saturating_mul(in_dim);
                let mut dot = 0.0_f64;
                for c in 0..in_dim {
                    let a = f64::from(q.get(ri.saturating_add(c)).copied().unwrap_or(0.0));
                    let b = f64::from(q.get(rj.saturating_add(c)).copied().unwrap_or(0.0));
                    dot += a * b;
                }
                let target = if i == j { 1.0 } else { 0.0 };
                let diff = dot - target;
                sum_sq += diff * diff;
            }
        }
    }
    sum_sq.sqrt()
}

/// Weights for one pre-LayerNorm JEPA transformer encoder block.
#[derive(Clone, Debug)]
pub struct JepaBlock {
    /// Pre-attention LayerNorm weight `[hidden_dim]` and bias `[hidden_dim]`.
    pub norm1_w: Vec<f32>,
    /// Pre-attention LayerNorm bias `[hidden_dim]`.
    pub norm1_b: Vec<f32>,
    /// Q projection `[hidden_dim, hidden_dim]` (row-major).
    pub wq: Vec<f32>,
    /// K projection `[hidden_dim, hidden_dim]` (row-major).
    pub wk: Vec<f32>,
    /// V projection `[hidden_dim, hidden_dim]` (row-major).
    pub wv: Vec<f32>,
    /// O projection `[hidden_dim, hidden_dim]` (row-major).
    pub wo: Vec<f32>,
    /// Pre-MLP LayerNorm weight `[hidden_dim]`.
    pub norm2_w: Vec<f32>,
    /// Pre-MLP LayerNorm bias `[hidden_dim]`.
    pub norm2_b: Vec<f32>,
    /// MLP input projection `[ffn_dim, hidden_dim]` (row-major).
    pub fc1_w: Vec<f32>,
    /// MLP input bias `[ffn_dim]`.
    pub fc1_b: Vec<f32>,
    /// MLP output projection `[hidden_dim, ffn_dim]` (row-major).
    pub fc2_w: Vec<f32>,
    /// MLP output bias `[hidden_dim]`.
    pub fc2_b: Vec<f32>,
}

/// Loaded compact Platonic JEPA representation encoder.
#[derive(Clone, Debug)]
pub struct JepaEncoder {
    /// Model alias reported by `/v1/embeddings`.
    pub name: String,
    /// Validated architecture configuration.
    pub cfg: JepaConfig,
    /// Token embedding table `[vocab_size, hidden_dim]`.
    pub token_embd: Vec<f32>,
    /// Learned positional embedding table `[max_seq_len, hidden_dim]`.
    pub pos_embd: Vec<f32>,
    /// Encoder transformer layers.
    pub layers: Vec<JepaBlock>,
    /// Final LayerNorm weight `[hidden_dim]`.
    pub final_norm_w: Vec<f32>,
    /// Final LayerNorm bias `[hidden_dim]`.
    pub final_norm_b: Vec<f32>,
    /// Optional orthogonality-verified rotation bridge `Q`.
    pub bridge: Option<OrthogonalBridge>,
}

impl JepaEncoder {
    /// Output embedding dimension (accounts for optional [`OrthogonalBridge`]).
    #[must_use]
    pub fn output_dim(&self) -> usize {
        self.bridge
            .as_ref()
            .map_or(self.cfg.hidden_dim, |b| b.out_dim)
    }

    /// Construct and validate an in-memory JEPA encoder.
    ///
    /// # Errors
    ///
    /// Returns a reason if any tensor shape is inconsistent or contains non-finite values.
    #[allow(
        clippy::too_many_arguments,
        reason = "explicit checked weight constructor"
    )]
    pub fn try_new(
        name: String,
        cfg: JepaConfig,
        token_embd: Vec<f32>,
        pos_embd: Vec<f32>,
        layers: Vec<JepaBlock>,
        final_norm_w: Vec<f32>,
        final_norm_b: Vec<f32>,
        bridge: Option<OrthogonalBridge>,
    ) -> Result<Self, String> {
        let _ = cfg.validate()?;
        let h = cfg.hidden_dim;
        let f = cfg.ffn_dim;
        let check = |label: &str, v: &[f32], need: usize| -> Result<(), String> {
            if v.len() != need {
                return Err(format!("{label}: len {} != expected {need}", v.len()));
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(format!("{label}: contains non-finite value"));
            }
            Ok(())
        };
        check(
            "token_embd",
            &token_embd,
            cfg.vocab_size
                .checked_mul(h)
                .ok_or_else(|| "token_embd overflow".to_owned())?,
        )?;
        check(
            "pos_embd",
            &pos_embd,
            cfg.max_seq_len
                .checked_mul(h)
                .ok_or_else(|| "pos_embd overflow".to_owned())?,
        )?;
        if layers.len() != cfg.num_layers {
            return Err(format!(
                "layer count {} != num_layers {}",
                layers.len(),
                cfg.num_layers
            ));
        }
        let hh = h.checked_mul(h).ok_or_else(|| "h*h overflow".to_owned())?;
        let fh = f.checked_mul(h).ok_or_else(|| "f*h overflow".to_owned())?;
        for (i, blk) in layers.iter().enumerate() {
            check(&format!("layers.{i}.norm1_w"), &blk.norm1_w, h)?;
            check(&format!("layers.{i}.norm1_b"), &blk.norm1_b, h)?;
            check(&format!("layers.{i}.wq"), &blk.wq, hh)?;
            check(&format!("layers.{i}.wk"), &blk.wk, hh)?;
            check(&format!("layers.{i}.wv"), &blk.wv, hh)?;
            check(&format!("layers.{i}.wo"), &blk.wo, hh)?;
            check(&format!("layers.{i}.norm2_w"), &blk.norm2_w, h)?;
            check(&format!("layers.{i}.norm2_b"), &blk.norm2_b, h)?;
            check(&format!("layers.{i}.fc1_w"), &blk.fc1_w, fh)?;
            check(&format!("layers.{i}.fc1_b"), &blk.fc1_b, f)?;
            check(&format!("layers.{i}.fc2_w"), &blk.fc2_w, fh)?;
            check(&format!("layers.{i}.fc2_b"), &blk.fc2_b, h)?;
        }
        check("final_norm_w", &final_norm_w, h)?;
        check("final_norm_b", &final_norm_b, h)?;
        if let Some(b) = &bridge
            && b.in_dim != h
        {
            return Err(format!("bridge in_dim {} != hidden_dim {h}", b.in_dim));
        }
        Ok(Self {
            name,
            cfg,
            token_embd,
            pos_embd,
            layers,
            final_norm_w,
            final_norm_b,
            bridge,
        })
    }

    /// Deterministic byte-level tokenizer (maps UTF-8 bytes to `0..vocab_size`,
    /// clamped to `max_seq_len`; empty input encodes as single token `0`).
    #[must_use]
    pub fn tokenize_bytes(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len().clamp(1, self.cfg.max_seq_len));
        if text.is_empty() {
            ids.push(0);
            return ids;
        }
        let v = self.cfg.vocab_size;
        for &b in text.as_bytes().iter().take(self.cfg.max_seq_len) {
            let mapped = usize::from(b).checked_rem(v).unwrap_or(0);
            ids.push(u32::try_from(mapped).unwrap_or(0));
        }
        ids
    }

    /// Encode UTF-8 text into its final representation vector plus token count.
    ///
    /// # Errors
    ///
    /// Returns a reason if forward inference fails.
    pub fn encode_text(&self, text: &str) -> Result<(Vec<f32>, usize), String> {
        let tokens = self.tokenize_bytes(text);
        let n_tok = tokens.len();
        let emb = self.encode_tokens(&tokens)?;
        Ok((emb, n_tok))
    }

    /// Encode token IDs `[t_0, ..., t_{S-1}]` into one pooled representation vector.
    ///
    /// # Errors
    ///
    /// Returns a reason if `tokens` is empty, exceeds `max_seq_len`, or contains
    /// an out-of-range token ID.
    pub fn encode_tokens(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        jepa_forward_ref_f64(self, tokens)
    }

    /// Load a compact JEPA checkpoint directory (`jepa_config.json` +
    /// `model.safetensors`) fail-closed with `O_NOFOLLOW | O_NONBLOCK`.
    ///
    /// # Errors
    ///
    /// Returns a reason if any file is a symlink, exceeds size caps, fails JSON
    /// or safetensors validation, or fails `OrthogonalBridge` orthogonality.
    #[allow(
        clippy::too_many_lines,
        reason = "self-contained fail-closed JEPA checkpoint loader"
    )]
    pub fn load_safetensors(dir: &Path) -> Result<Self, String> {
        let dir_meta = fs::symlink_metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
            return Err(format!("{}: not a real directory", dir.display()));
        }
        let name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("jepa")
            .to_owned();
        let cfg_raw = read_bounded(&dir.join("jepa_config.json"), MAX_JEPA_CONFIG_BYTES)?;
        let cfg_str = std::str::from_utf8(&cfg_raw)
            .map_err(|_| "jepa_config.json: invalid UTF-8".to_owned())?;
        let cfg_doc = go_json::parse(cfg_str).map_err(|e| format!("jepa_config.json: {e}"))?;
        let Json::Object(members) = &cfg_doc else {
            return Err("jepa_config.json: top-level must be an object".to_owned());
        };
        let get_usize = |k: &str| -> Result<usize, String> {
            match members.iter().find(|(mk, _)| mk == k).map(|(_, v)| v) {
                Some(Json::Number(n)) => n
                    .parse::<usize>()
                    .map_err(|_| format!("jepa_config.json: invalid {k}")),
                _ => Err(format!("jepa_config.json: missing {k}")),
            }
        };
        let get_f64 = |k: &str, def: f64| -> Result<f64, String> {
            match members.iter().find(|(mk, _)| mk == k).map(|(_, v)| v) {
                None | Some(Json::Null) => Ok(def),
                Some(Json::Number(n)) => n
                    .parse::<f64>()
                    .map_err(|_| format!("jepa_config.json: invalid {k}")),
                _ => Err(format!("jepa_config.json: invalid {k}")),
            }
        };
        let pooling = match members.iter().find(|(k, _)| k == "pooling").map(|(_, v)| v) {
            Some(Json::String(s)) if s.eq_ignore_ascii_case("cls") => PoolingMode::Cls,
            None | Some(Json::Null) => PoolingMode::Mean,
            Some(Json::String(s)) if s.eq_ignore_ascii_case("mean") => PoolingMode::Mean,
            _ => return Err("jepa_config.json: pooling must be mean or cls".to_owned()),
        };
        let l2_normalize = match members
            .iter()
            .find(|(k, _)| k == "l2_normalize")
            .map(|(_, v)| v)
        {
            Some(Json::Bool(b)) => *b,
            None | Some(Json::Null) => true,
            _ => return Err("jepa_config.json: l2_normalize must be bool".to_owned()),
        };
        #[allow(clippy::cast_possible_truncation, reason = "LayerNorm eps fits in f32")]
        let layer_norm_eps = get_f64("layer_norm_eps", 1e-5)? as f32;
        let cfg = JepaConfig {
            vocab_size: get_usize("vocab_size")?,
            hidden_dim: get_usize("hidden_dim")?,
            num_layers: get_usize("num_layers")?,
            num_heads: get_usize("num_heads")?,
            ffn_dim: get_usize("ffn_dim")?,
            max_seq_len: get_usize("max_seq_len")?,
            layer_norm_eps,
            pooling,
            l2_normalize,
            bridge_orthogonality_tol: get_f64(
                "bridge_orthogonality_tol",
                DEFAULT_ORTHOGONALITY_TOL,
            )?,
        };
        let _ = cfg.validate()?;

        let st_path = dir.join("model.safetensors");
        let (mut f, file_len) = open_regular(&st_path, MAX_JEPA_FILE_BYTES)?;
        let mut hlen = [0_u8; 8];
        f.read_exact(&mut hlen)
            .map_err(|e| format!("safetensors header len: {e}"))?;
        let hdr_len_u64 = u64::from_le_bytes(hlen);
        let hdr_len = usize::try_from(hdr_len_u64)
            .ok()
            .filter(|&n| n > 0 && n <= MAX_ST_HEADER_BYTES)
            .ok_or_else(|| "safetensors header len out of bounds".to_owned())?;
        let data_base = 8_u64
            .checked_add(hdr_len_u64)
            .ok_or_else(|| "safetensors offset overflow".to_owned())?;
        if data_base > file_len {
            return Err("safetensors header exceeds file length".to_owned());
        }
        let mut hdr_bytes = vec![0_u8; hdr_len];
        f.read_exact(&mut hdr_bytes)
            .map_err(|e| format!("safetensors header: {e}"))?;
        let hdr_str = std::str::from_utf8(&hdr_bytes)
            .map_err(|_| "safetensors header: invalid UTF-8".to_owned())?;
        let hdr_doc = go_json::parse(hdr_str).map_err(|e| format!("safetensors header: {e}"))?;
        let Json::Object(tensors) = &hdr_doc else {
            return Err("safetensors header must be a JSON object".to_owned());
        };

        let mut load_t = |tname: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
            let Some((_, Json::Object(fields))) = tensors.iter().find(|(k, _)| k == tname) else {
                return Err(format!("missing tensor {tname}"));
            };
            let tget = |k: &str| fields.iter().find(|(fk, _)| fk == k).map(|(_, v)| v);
            let dtype = match tget("dtype") {
                Some(Json::String(s)) => s.as_str(),
                _ => return Err(format!("{tname}: missing dtype")),
            };
            let shape: Vec<usize> = match tget("shape") {
                Some(Json::Array(arr)) => arr
                    .iter()
                    .map(|v| match v {
                        Json::Number(n) => n.parse::<usize>().ok(),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| format!("{tname}: invalid shape"))?,
                _ => return Err(format!("{tname}: missing shape")),
            };
            let (off0, off1) = match tget("data_offsets") {
                Some(Json::Array(arr)) if arr.len() == 2 => {
                    let p = |j: Option<&Json>| match j {
                        Some(Json::Number(n)) => n.parse::<u64>().ok(),
                        _ => None,
                    };
                    match (p(arr.first()), p(arr.get(1))) {
                        (Some(a), Some(b)) if b >= a => (a, b),
                        _ => return Err(format!("{tname}: invalid data_offsets")),
                    }
                }
                _ => return Err(format!("{tname}: missing data_offsets")),
            };
            let end_abs = data_base
                .checked_add(off1)
                .ok_or_else(|| format!("{tname}: offset overflow"))?;
            if end_abs > file_len {
                return Err(format!("{tname}: data past EOF"));
            }
            let n_elems: usize = shape
                .iter()
                .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| format!("{tname}: shape overflow"))?;
            let elem_bytes: usize = match dtype {
                "F32" => 4,
                "BF16" => 2,
                other => return Err(format!("{tname}: unsupported dtype {other}")),
            };
            let expect = u64::try_from(
                n_elems
                    .checked_mul(elem_bytes)
                    .ok_or_else(|| format!("{tname}: len overflow"))?,
            )
            .map_err(|_| "len overflow".to_owned())?;
            if off1.saturating_sub(off0) != expect {
                return Err(format!("{tname}: byte length mismatch"));
            }
            let mut raw = vec![0_u8; usize::try_from(expect).map_err(|_| "len".to_owned())?];
            f.seek(SeekFrom::Start(data_base.saturating_add(off0)))
                .map_err(|e| format!("{tname}: seek: {e}"))?;
            f.read_exact(&mut raw)
                .map_err(|e| format!("{tname}: read: {e}"))?;
            let vals = match dtype {
                "F32" => {
                    let (chunks, rem) = raw.as_chunks::<4>();
                    if !rem.is_empty() {
                        return Err(format!("{tname}: misaligned F32"));
                    }
                    chunks.iter().copied().map(f32::from_le_bytes).collect()
                }
                "BF16" => {
                    let (chunks, rem) = raw.as_chunks::<2>();
                    if !rem.is_empty() {
                        return Err(format!("{tname}: misaligned BF16"));
                    }
                    chunks
                        .iter()
                        .copied()
                        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
                        .collect()
                }
                _ => return Err(format!("{tname}: unsupported dtype")),
            };
            Ok((shape, vals))
        };

        let (_, token_embd) = load_t("token_embd.weight")?;
        let (_, pos_embd) = load_t("pos_embd.weight")?;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            layers.push(JepaBlock {
                norm1_w: load_t(&format!("layers.{i}.norm1.weight"))?.1,
                norm1_b: load_t(&format!("layers.{i}.norm1.bias"))?.1,
                wq: load_t(&format!("layers.{i}.attn.q.weight"))?.1,
                wk: load_t(&format!("layers.{i}.attn.k.weight"))?.1,
                wv: load_t(&format!("layers.{i}.attn.v.weight"))?.1,
                wo: load_t(&format!("layers.{i}.attn.o.weight"))?.1,
                norm2_w: load_t(&format!("layers.{i}.norm2.weight"))?.1,
                norm2_b: load_t(&format!("layers.{i}.norm2.bias"))?.1,
                fc1_w: load_t(&format!("layers.{i}.mlp.fc1.weight"))?.1,
                fc1_b: load_t(&format!("layers.{i}.mlp.fc1.bias"))?.1,
                fc2_w: load_t(&format!("layers.{i}.mlp.fc2.weight"))?.1,
                fc2_b: load_t(&format!("layers.{i}.mlp.fc2.bias"))?.1,
            });
        }
        let (_, final_norm_w) = load_t("final_norm.weight")?;
        let (_, final_norm_b) = load_t("final_norm.bias")?;

        let bridge = if tensors.iter().any(|(k, _)| k == "bridge.q") {
            let (bshape, bvals) = load_t("bridge.q")?;
            let &[out_d, in_d] = bshape.as_slice() else {
                return Err("bridge.q must be 2D [out_dim, in_dim]".to_owned());
            };
            Some(OrthogonalBridge::try_new(
                in_d,
                out_d,
                bvals,
                cfg.bridge_orthogonality_tol,
            )?)
        } else {
            None
        };

        Self::try_new(
            name,
            cfg,
            token_embd,
            pos_embd,
            layers,
            final_norm_w,
            final_norm_b,
            bridge,
        )
    }
}

/// Exact `f64`-accumulated reference forward pass for [`JepaEncoder`].
///
/// # Errors
///
/// Returns a reason if `tokens` is empty, exceeds `max_seq_len`, or has an
/// out-of-range token ID.
#[allow(
    clippy::too_many_lines,
    reason = "explicit f64 transformer encoder forward pass"
)]
pub fn jepa_forward_ref_f64(enc: &JepaEncoder, tokens: &[u32]) -> Result<Vec<f32>, String> {
    let head_dim = enc.cfg.validate()?;
    let seq = tokens.len();
    if seq == 0 || seq > enc.cfg.max_seq_len {
        return Err(format!(
            "token sequence len {seq} outside 1..={}",
            enc.cfg.max_seq_len
        ));
    }
    let h = enc.cfg.hidden_dim;
    let f = enc.cfg.ffn_dim;
    let n_heads = enc.cfg.num_heads;
    let eps = f64::from(enc.cfg.layer_norm_eps);

    // 1. Token + learned positional embeddings.
    let mut x = vec![0.0_f64; seq.saturating_mul(h)];
    for (pos, &tid) in tokens.iter().enumerate() {
        let t_idx = usize::try_from(tid).map_err(|_| "token id overflow".to_owned())?;
        if t_idx >= enc.cfg.vocab_size {
            return Err(format!(
                "token id {t_idx} >= vocab_size {}",
                enc.cfg.vocab_size
            ));
        }
        let t_off = t_idx.saturating_mul(h);
        let p_off = pos.saturating_mul(h);
        for d in 0..h {
            let te = f64::from(
                enc.token_embd
                    .get(t_off.saturating_add(d))
                    .copied()
                    .unwrap_or(0.0),
            );
            let pe = f64::from(
                enc.pos_embd
                    .get(p_off.saturating_add(d))
                    .copied()
                    .unwrap_or(0.0),
            );
            if let Some(dst) = x.get_mut(p_off.saturating_add(d)) {
                *dst = te + pe;
            }
        }
    }

    let mut norm_buf = vec![0.0_f64; seq.saturating_mul(h)];
    let mut q_buf = vec![0.0_f64; seq.saturating_mul(h)];
    let mut k_buf = vec![0.0_f64; seq.saturating_mul(h)];
    let mut v_buf = vec![0.0_f64; seq.saturating_mul(h)];
    let mut ctx_buf = vec![0.0_f64; seq.saturating_mul(h)];
    let mut mlp_hid = vec![0.0_f64; seq.saturating_mul(f)];

    #[allow(clippy::cast_precision_loss, reason = "head_dim fits cleanly in f64")]
    let inv_sqrt_hd = 1.0_f64 / (head_dim as f64).sqrt();

    // 2. Encoder layers.
    for blk in &enc.layers {
        layer_norm_rows(&x, &blk.norm1_w, &blk.norm1_b, &mut norm_buf, seq, h, eps);
        mat_mul_rows(&norm_buf, &blk.wq, &mut q_buf, seq, h, h);
        mat_mul_rows(&norm_buf, &blk.wk, &mut k_buf, seq, h, h);
        mat_mul_rows(&norm_buf, &blk.wv, &mut v_buf, seq, h, h);

        ctx_buf.fill(0.0);
        let mut scores = vec![0.0_f64; seq];
        for head in 0..n_heads {
            let h_off = head.saturating_mul(head_dim);
            for qi in 0..seq {
                let q_row = qi.saturating_mul(h).saturating_add(h_off);
                let mut max_s = f64::NEG_INFINITY;
                for (ki, slot) in scores.iter_mut().enumerate() {
                    let k_row = ki.saturating_mul(h).saturating_add(h_off);
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += q_buf.get(q_row.saturating_add(d)).copied().unwrap_or(0.0)
                            * k_buf.get(k_row.saturating_add(d)).copied().unwrap_or(0.0);
                    }
                    let s = dot * inv_sqrt_hd;
                    *slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0_f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                for (ki, &w_attn) in scores.iter().enumerate() {
                    let prob = w_attn * inv_sum;
                    let v_row = ki.saturating_mul(h).saturating_add(h_off);
                    for d in 0..head_dim {
                        if let Some(dst) = ctx_buf.get_mut(q_row.saturating_add(d)) {
                            *dst +=
                                prob * v_buf.get(v_row.saturating_add(d)).copied().unwrap_or(0.0);
                        }
                    }
                }
            }
        }
        // Output projection + residual.
        mat_mul_rows(&ctx_buf, &blk.wo, &mut norm_buf, seq, h, h);
        for (dst, &delta) in x.iter_mut().zip(norm_buf.iter()) {
            *dst += delta;
        }

        // Pre-MLP LayerNorm -> GELU MLP -> residual.
        layer_norm_rows(&x, &blk.norm2_w, &blk.norm2_b, &mut norm_buf, seq, h, eps);
        mat_mul_rows(&norm_buf, &blk.fc1_w, &mut mlp_hid, seq, h, f);
        for s in 0..seq {
            let base = s.saturating_mul(f);
            for j in 0..f {
                if let Some(slot) = mlp_hid.get_mut(base.saturating_add(j)) {
                    let v = *slot + f64::from(blk.fc1_b.get(j).copied().unwrap_or(0.0));
                    *slot = gelu_tanh_f64(v);
                }
            }
        }
        mat_mul_rows(&mlp_hid, &blk.fc2_w, &mut norm_buf, seq, f, h);
        for s in 0..seq {
            let base = s.saturating_mul(h);
            for j in 0..h {
                if let Some(dst) = x.get_mut(base.saturating_add(j)) {
                    let proj = norm_buf.get(base.saturating_add(j)).copied().unwrap_or(0.0);
                    let bias = f64::from(blk.fc2_b.get(j).copied().unwrap_or(0.0));
                    *dst += proj + bias;
                }
            }
        }
    }

    // 3. Final LayerNorm + pooling.
    layer_norm_rows(
        &x,
        &enc.final_norm_w,
        &enc.final_norm_b,
        &mut norm_buf,
        seq,
        h,
        eps,
    );
    let mut pooled = vec![0.0_f32; h];
    match enc.cfg.pooling {
        PoolingMode::Cls => {
            for (d, dst) in pooled.iter_mut().enumerate() {
                #[allow(clippy::cast_possible_truncation, reason = "f64 to f32")]
                {
                    *dst = norm_buf.get(d).copied().unwrap_or(0.0) as f32;
                }
            }
        }
        PoolingMode::Mean => {
            #[allow(clippy::cast_precision_loss, reason = "seq fits cleanly in f64")]
            let inv_seq = 1.0_f64 / (seq as f64);
            for (d, dst) in pooled.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for s in 0..seq {
                    acc += norm_buf
                        .get(s.saturating_mul(h).saturating_add(d))
                        .copied()
                        .unwrap_or(0.0);
                }
                #[allow(clippy::cast_possible_truncation, reason = "f64 to f32")]
                {
                    *dst = (acc * inv_seq) as f32;
                }
            }
        }
    }

    // 4. Optional Platonic orthogonal rotation bridge Q.
    let mut out = match &enc.bridge {
        Some(b) => b.apply(&pooled)?,
        None => pooled,
    };

    // 5. Optional L2 normalization.
    if enc.cfg.l2_normalize {
        let norm_sq: f64 = out.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm = norm_sq.sqrt();
        if norm > 0.0 {
            for v in &mut out {
                #[allow(clippy::cast_possible_truncation, reason = "f64 normalization to f32")]
                {
                    *v = (f64::from(*v) / norm) as f32;
                }
            }
        }
    }
    Ok(out)
}

fn layer_norm_rows(
    x: &[f64],
    w: &[f32],
    b: &[f32],
    out: &mut [f64],
    seq: usize,
    h: usize,
    eps: f64,
) {
    #[allow(clippy::cast_precision_loss, reason = "hidden_dim fits cleanly in f64")]
    let inv_h = 1.0_f64 / (h as f64);
    for s in 0..seq {
        let base = s.saturating_mul(h);
        let mut mean = 0.0_f64;
        for d in 0..h {
            mean += x.get(base.saturating_add(d)).copied().unwrap_or(0.0);
        }
        mean *= inv_h;
        let mut var = 0.0_f64;
        for d in 0..h {
            let diff = x.get(base.saturating_add(d)).copied().unwrap_or(0.0) - mean;
            var += diff * diff;
        }
        let inv_std = 1.0_f64 / (var * inv_h + eps).sqrt();
        for d in 0..h {
            let xv = x.get(base.saturating_add(d)).copied().unwrap_or(0.0);
            let wv = f64::from(w.get(d).copied().unwrap_or(1.0));
            let bv = f64::from(b.get(d).copied().unwrap_or(0.0));
            if let Some(dst) = out.get_mut(base.saturating_add(d)) {
                *dst = ((xv - mean) * inv_std) * wv + bv;
            }
        }
    }
}

fn mat_mul_rows(x: &[f64], w: &[f32], out: &mut [f64], seq: usize, in_d: usize, out_d: usize) {
    for s in 0..seq {
        let x_base = s.saturating_mul(in_d);
        let y_base = s.saturating_mul(out_d);
        for o in 0..out_d {
            let w_base = o.saturating_mul(in_d);
            let mut acc = 0.0_f64;
            for k in 0..in_d {
                acc += f64::from(w.get(w_base.saturating_add(k)).copied().unwrap_or(0.0))
                    * x.get(x_base.saturating_add(k)).copied().unwrap_or(0.0);
            }
            if let Some(dst) = out.get_mut(y_base.saturating_add(o)) {
                *dst = acc;
            }
        }
    }
}

fn gelu_tanh_f64(x: f64) -> f64 {
    let k = (2.0_f64 / core::f64::consts::PI).sqrt();
    0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh())
}

fn open_regular(path: &Path, max_bytes: u64) -> Result<(File, u64), String> {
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

fn read_bounded(path: &Path, max_bytes: usize) -> Result<Vec<u8>, String> {
    let (mut f, len) = open_regular(path, max_bytes as u64)?;
    let mut buf = Vec::with_capacity(usize::try_from(len).map_err(|_| "len overflow".to_owned())?);
    f.read_to_end(&mut buf)
        .map_err(|e| format!("{}: read: {e}", path.display()))?;
    Ok(buf)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "synthetic JEPA + Householder orthogonal bridge fixture tests"
)]
mod tests {
    use super::*;
    use std::fmt::Write as _;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn householder_orthogonal(dim: usize) -> Vec<f32> {
        // Construct exact symmetric orthogonal reflection Q = I - 2 u u^T / ||u||^2.
        let u: Vec<f64> = (0..dim).map(|i| ((i as f64) + 1.0).sin()).collect();
        let norm_sq: f64 = u.iter().map(|v| v * v).sum();
        let mut q = vec![0.0_f32; dim * dim];
        for r in 0..dim {
            for c in 0..dim {
                let delta = if r == c { 1.0 } else { 0.0 };
                q[r * dim + c] = (delta - 2.0 * u[r] * u[c] / norm_sq) as f32;
            }
        }
        q
    }

    fn write_jepa_fixture(dir: &Path, with_valid_bridge: bool) {
        fs::create_dir_all(dir).unwrap();
        let cfg = r#"{"vocab_size":256,"hidden_dim":16,"num_layers":2,"num_heads":4,"ffn_dim":32,"max_seq_len":32,"layer_norm_eps":1e-5,"pooling":"mean","l2_normalize":true}"#;
        fs::write(dir.join("jepa_config.json"), cfg).unwrap();

        let det = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((((i * 31 + seed * 17) % 97) as f32) - 48.0) * scale)
                .collect()
        };
        let ones = |n: usize| vec![1.0_f32; n];
        let zeros = |n: usize| vec![0.0_f32; n];

        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "token_embd.weight".to_owned(),
                vec![256, 16],
                det(256 * 16, 1, 0.02),
            ),
            (
                "pos_embd.weight".to_owned(),
                vec![32, 16],
                det(32 * 16, 2, 0.01),
            ),
        ];
        for l in 0..2 {
            tensors.push((format!("layers.{l}.norm1.weight"), vec![16], ones(16)));
            tensors.push((format!("layers.{l}.norm1.bias"), vec![16], zeros(16)));
            tensors.push((
                format!("layers.{l}.attn.q.weight"),
                vec![16, 16],
                det(256, 10 + l, 0.03),
            ));
            tensors.push((
                format!("layers.{l}.attn.k.weight"),
                vec![16, 16],
                det(256, 20 + l, 0.03),
            ));
            tensors.push((
                format!("layers.{l}.attn.v.weight"),
                vec![16, 16],
                det(256, 30 + l, 0.03),
            ));
            tensors.push((
                format!("layers.{l}.attn.o.weight"),
                vec![16, 16],
                det(256, 40 + l, 0.03),
            ));
            tensors.push((format!("layers.{l}.norm2.weight"), vec![16], ones(16)));
            tensors.push((format!("layers.{l}.norm2.bias"), vec![16], zeros(16)));
            tensors.push((
                format!("layers.{l}.mlp.fc1.weight"),
                vec![32, 16],
                det(512, 50 + l, 0.03),
            ));
            tensors.push((format!("layers.{l}.mlp.fc1.bias"), vec![32], zeros(32)));
            tensors.push((
                format!("layers.{l}.mlp.fc2.weight"),
                vec![16, 32],
                det(512, 60 + l, 0.03),
            ));
            tensors.push((format!("layers.{l}.mlp.fc2.bias"), vec![16], zeros(16)));
        }
        tensors.push(("final_norm.weight".to_owned(), vec![16], ones(16)));
        tensors.push(("final_norm.bias".to_owned(), vec![16], zeros(16)));
        let mut q = householder_orthogonal(16);
        if !with_valid_bridge {
            q[0] += 0.25; // Break orthogonality deliberately.
        }
        tensors.push(("bridge.q".to_owned(), vec![16, 16], q));

        let mut hdr = String::from("{");
        let mut blob = Vec::new();
        for (i, (name, shape, vals)) in tensors.iter().enumerate() {
            if i > 0 {
                hdr.push(',');
            }
            let off0 = blob.len();
            for &v in vals {
                blob.extend_from_slice(&v.to_le_bytes());
            }
            let off1 = blob.len();
            let shape_str = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let _ = write!(
                hdr,
                r#""{name}":{{"dtype":"F32","shape":[{shape_str}],"data_offsets":[{off0},{off1}]}}"#
            );
        }
        hdr.push('}');
        let mut f = File::create(dir.join("model.safetensors")).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        f.write_all(&blob).unwrap();
    }

    #[test]
    fn jepa_safetensors_roundtrip_orthogonality_and_geometry_invariance() {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let good_dir =
            std::env::temp_dir().join(format!("slipstone-jepa-ok-{}-{ns}", std::process::id()));
        let bad_dir =
            std::env::temp_dir().join(format!("slipstone-jepa-bad-{}-{ns}", std::process::id()));
        write_jepa_fixture(&good_dir, true);
        write_jepa_fixture(&bad_dir, false);

        // Non-orthogonal bridge MUST fail closed at load time.
        let err = JepaEncoder::load_safetensors(&bad_dir).unwrap_err();
        assert!(err.contains("orthogonality"), "{err}");

        // Valid JEPA + Householder orthogonal bridge loads cleanly and preserves cosine geometry.
        let enc = JepaEncoder::load_safetensors(&good_dir).unwrap();
        let bridge = enc.bridge.as_ref().unwrap();
        assert!(
            bridge.frobenius_error < 1e-5,
            "Householder residual {}",
            bridge.frobenius_error
        );
        let (e1, n1) = enc.encode_text("slipstone platonic jepa").unwrap();
        let (e2, n2) = enc.encode_text("slipstone platonic jepa").unwrap();
        let (e3, _) = enc.encode_text("completely different prompt text").unwrap();
        assert_eq!(e1.len(), 16);
        assert_eq!(n1, 23);
        assert_eq!(n2, 23);
        assert_eq!(e1, e2, "JEPA encoding must be bit-identical across repeats");
        let norm1: f64 = e1
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        assert!(
            (norm1 - 1.0).abs() < 1e-5,
            "L2 norm must be 1.0, got {norm1}"
        );

        // Verify bridge preserves exact Euclidean inner product <Q u, Q v> == <u, v>.
        let mut no_bridge = enc.clone();
        no_bridge.bridge = None;
        let (u1, _) = no_bridge.encode_text("slipstone platonic jepa").unwrap();
        let (u3, _) = no_bridge
            .encode_text("completely different prompt text")
            .unwrap();
        let cos_rot: f64 = e1
            .iter()
            .zip(e3.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let cos_raw: f64 = u1
            .iter()
            .zip(u3.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        assert!(
            (cos_rot - cos_raw).abs() < 1e-5,
            "orthogonal bridge must preserve cosine geometry: rot={cos_rot} raw={cos_raw}"
        );

        let _ = fs::remove_dir_all(&good_dir);
        let _ = fs::remove_dir_all(&bad_dir);
    }
}
