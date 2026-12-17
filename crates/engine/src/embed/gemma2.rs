//! Pure-Rust `EmbeddingGemma-2` text encoder: fail-closed safetensors loader,
//! tokenizer wrapper, and runtime-dispatched CPU SIMD (`ffi::simd`) engine.
//!
//! Implements the exact `EmbeddingGemma2TextModel` architecture:
//! - Scaled BF16 token embedding (`sqrt(hidden_size)` rounded to BF16)
//! - Projection-only Per-Layer Embeddings (`ple`)
//! - Bidirectional hybrid encoder layers (sliding window `|i - j| <= window`
//!   plus periodic full attention) with Q/K/V `RMSNorm` (`v_norm` unscaled),
//!   `rotate_half` RoPE, unit-scale (`1.0`) GQA attention, `GeGLU` MLP
//!   (`gelu_pytorch_tanh`), PLE residual gate block, and per-layer scalar
//! - Final `RMSNorm` -> `embedding_projection` -> mean pooling -> optional
//!   Matryoshka truncation + L2 normalization.
#![forbid(unsafe_code)]
#![allow(
    clippy::doc_markdown,
    reason = "ML architecture identifiers (RMSNorm, GeGLU, RoPE, BF16, PLE)"
)]

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::OnceLock;

use slipstone_text::go_json::{self, Json};
use slipstone_text::tokenizer::{self, Tokenizer, TokenizerConfig};

use super::{
    EmbedError, EmbedModel, EmbedModelInfo, EmbedOutput, HARD_EMBED_MAX_SEQ_LEN, MAX_EMBED_BATCH,
    MAX_EMBED_BATCH_TOKENS, MAX_EMBED_INPUT_BYTES, PreparedEmbedBatch, finalize_embedding,
};
use crate::ffi::{simd, sys};
use crate::sha256::Sha256;

/// Maximum permitted `config.json` size (4 MiB).
const MAX_CONFIG_BYTES: u64 = 4 * 1024 * 1024;

/// Maximum permitted `tokenizer.json` size (128 MiB).
const MAX_TOKENIZER_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum permitted safetensors header length (32 MiB).
const MAX_ST_HEADER_BYTES: usize = 32 * 1024 * 1024;

/// Maximum permitted `model.safetensors` size (16 GiB).
const MAX_WEIGHTS_FILE_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Hard cap on total text-encoder tensor bytes loaded into RAM (4 GiB).
const MAX_LOADED_TENSOR_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// Maximum CPU worker threads spawned for token-parallel projections.
const MAX_CPU_THREADS: usize = 8;

/// Attention topology for one encoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerAttentionKind {
    /// Bidirectional sliding window (`|q_pos - kv_pos| <= sliding_window`).
    Sliding,
    /// Full bidirectional self-attention over all sequence positions.
    Full,
}

/// Per-layer architectural hyperparameters resolved from `config.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerConfig {
    /// Sliding vs full bidirectional attention.
    pub kind: LayerAttentionKind,
    /// Number of query heads (`num_attention_heads`).
    pub num_heads: usize,
    /// Number of key/value heads (per-layer override or default).
    pub num_kv_heads: usize,
    /// Per-head dimension (`256` sliding / `512` full in EmbeddingGemma-2).
    pub head_dim: usize,
    /// RoPE base theta (`10_000.0` sliding / `1_000_000.0` full).
    pub rope_theta: f64,
}

/// Validated `EmbeddingGemma-2` text backbone configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddingGemma2Config {
    /// Vocabulary size (`262_144`).
    pub vocab_size: usize,
    /// Residual stream width (`512`).
    pub hidden_size: usize,
    /// Per-layer embedding width (`512`).
    pub hidden_size_per_layer_input: usize,
    /// MLP intermediate width (`2048`).
    pub intermediate_size: usize,
    /// Output embedding projection width (`768`).
    pub embedding_dim: usize,
    /// Bidirectional sliding window half-radius (inclusive `|i - j| <= sliding_window`).
    pub sliding_window: usize,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// BOS token ID prepended to every input (`2`).
    pub bos_token_id: i32,
    /// EOS token ID appended to every input (`1`).
    pub eos_token_id: i32,
    /// Maximum supported position index from config.
    pub max_position_embeddings: usize,
    /// Per-layer configuration (length = `num_hidden_layers`, e.g. `24`).
    pub layers: Vec<LayerConfig>,
}

/// BF16 matrix (`[rows, cols]` row-major packed `u16` bits).
#[derive(Clone)]
pub struct Bf16Matrix {
    /// Output rows.
    pub rows: usize,
    /// Input columns.
    pub cols: usize,
    /// Row-major BF16 raw bits (`len == rows * cols`).
    pub data: Vec<u16>,
}

impl fmt::Debug for Bf16Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Bf16Matrix")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish_non_exhaustive()
    }
}

/// Weights for one `EmbeddingGemma2EncoderLayer`.
#[derive(Clone, Debug)]
pub struct LayerWeights {
    /// Pre-attention RMSNorm weight `[hidden_size]`.
    pub input_layernorm: Vec<f32>,
    /// Attention Q projection `[num_heads * head_dim, hidden_size]`.
    pub q_proj: Bf16Matrix,
    /// Attention K projection `[num_kv_heads * head_dim, hidden_size]`.
    pub k_proj: Bf16Matrix,
    /// Attention V projection `[num_kv_heads * head_dim, hidden_size]`.
    pub v_proj: Bf16Matrix,
    /// Attention O projection `[hidden_size, num_heads * head_dim]`.
    pub o_proj: Bf16Matrix,
    /// Per-head Q RMSNorm weight `[head_dim]`.
    pub q_norm: Vec<f32>,
    /// Per-head K RMSNorm weight `[head_dim]`.
    pub k_norm: Vec<f32>,
    /// Post-attention RMSNorm weight `[hidden_size]`.
    pub post_attention_layernorm: Vec<f32>,
    /// Pre-FFN RMSNorm weight `[hidden_size]`.
    pub pre_feedforward_layernorm: Vec<f32>,
    /// MLP gate projection `[intermediate_size, hidden_size]`.
    pub gate_proj: Bf16Matrix,
    /// MLP up projection `[intermediate_size, hidden_size]`.
    pub up_proj: Bf16Matrix,
    /// MLP down projection `[hidden_size, intermediate_size]`.
    pub down_proj: Bf16Matrix,
    /// Post-FFN RMSNorm weight `[hidden_size]`.
    pub post_feedforward_layernorm: Vec<f32>,
    /// PLE gate projection `[hidden_size_per_layer_input, hidden_size]`.
    pub ple_input_gate: Bf16Matrix,
    /// PLE output projection `[hidden_size, hidden_size_per_layer_input]`.
    pub ple_projection: Bf16Matrix,
    /// Post-PLE RMSNorm weight `[hidden_size]`.
    pub post_ple_norm: Vec<f32>,
    /// Residual stream multiplier at end of layer.
    pub layer_scalar: f32,
}

/// Complete text-encoder weights for `EmbeddingGemma-2`.
#[derive(Clone, Debug)]
pub struct EmbeddingGemma2Weights {
    /// Token embedding table `[vocab_size, hidden_size]`.
    pub embed_tokens: Bf16Matrix,
    /// PLE global projection `[n_layers * hidden_size_per_layer_input, hidden_size]`.
    pub ple_model_projection: Bf16Matrix,
    /// PLE projection RMSNorm weight `[hidden_size_per_layer_input]`.
    pub ple_projection_norm: Vec<f32>,
    /// Encoder layers `0..n_layers`.
    pub layers: Vec<LayerWeights>,
    /// Final RMSNorm weight `[hidden_size]`.
    pub final_norm: Vec<f32>,
    /// Output embedding projection `[embedding_dim, hidden_size]`.
    pub embedding_projection: Bf16Matrix,
}

/// CPU SIMD `EmbeddingGemma-2` embedding engine.
pub struct EmbeddingGemma2Cpu {
    info: EmbedModelInfo,
    config: EmbeddingGemma2Config,
    weights: EmbeddingGemma2Weights,
    tokenizer: Tokenizer,
}

impl fmt::Debug for EmbeddingGemma2Cpu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmbeddingGemma2Cpu")
            .field("info", &self.info)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// File identity tuple used for pre/post read TOCTOU detection.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
}

fn file_identity(f: &File) -> Result<FileIdentity, String> {
    let meta = f
        .metadata()
        .map_err(|e| format!("stat model file failed: {e}"))?;
    if !meta.file_type().is_file() {
        return Err("refusing non-regular file (FIFO, device, or directory)".to_owned());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        Ok(FileIdentity {
            len: meta.len(),
            dev: meta.dev(),
            ino: meta.ino(),
        })
    }
    #[cfg(not(unix))]
    {
        Ok(FileIdentity { len: meta.len() })
    }
}

fn open_regular_file(path: &Path, max_bytes: u64) -> Result<(File, FileIdentity), String> {
    let f = sys::open_nofollow_readonly(path)
        .map_err(|e| format!("open {} (O_NOFOLLOW): {e}", path.display()))?;
    let id = file_identity(&f)?;
    if id.len == 0 || id.len > max_bytes {
        return Err(format!(
            "{}: file size {} outside 1..={max_bytes}",
            path.display(),
            id.len
        ));
    }
    Ok((f, id))
}

fn read_regular_file_bytes(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let (mut f, id_before) = open_regular_file(path, max_bytes)?;
    let cap = usize::try_from(id_before.len).map_err(|_| "file size overflow".to_owned())?;
    let mut buf = Vec::with_capacity(cap);
    f.read_to_end(&mut buf)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    let id_after = file_identity(&f)?;
    if id_before != id_after || buf.len() as u64 != id_before.len {
        return Err(format!(
            "{}: file changed concurrently while reading",
            path.display()
        ));
    }
    Ok(buf)
}

fn check_no_duplicate_keys(members: &[(String, Json)], ctx: &str) -> Result<(), String> {
    let mut seen: HashSet<&str> = HashSet::with_capacity(members.len());
    for (k, _) in members {
        if !seen.insert(k.as_str()) {
            return Err(format!("{ctx}: duplicate JSON key {k:?}"));
        }
    }
    Ok(())
}

fn json_field<'a>(members: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
    members.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn json_usize(members: &[(String, Json)], key: &str, ctx: &str) -> Result<usize, String> {
    match json_field(members, key) {
        Some(Json::Number(n)) => n
            .parse::<usize>()
            .map_err(|_| format!("{ctx}: invalid integer for {key:?}: {n:?}")),
        Some(_) => Err(format!("{ctx}: {key:?} must be an integer")),
        None => Err(format!("{ctx}: missing required key {key:?}")),
    }
}

fn json_i32(members: &[(String, Json)], key: &str, ctx: &str) -> Result<i32, String> {
    match json_field(members, key) {
        Some(Json::Number(n)) => n
            .parse::<i32>()
            .map_err(|_| format!("{ctx}: invalid i32 for {key:?}: {n:?}")),
        Some(_) => Err(format!("{ctx}: {key:?} must be an integer")),
        None => Err(format!("{ctx}: missing required key {key:?}")),
    }
}

fn json_f64(members: &[(String, Json)], key: &str, ctx: &str) -> Result<f64, String> {
    match json_field(members, key) {
        Some(Json::Number(n)) => {
            let v = n
                .parse::<f64>()
                .map_err(|_| format!("{ctx}: invalid float for {key:?}: {n:?}"))?;
            if !v.is_finite() {
                return Err(format!("{ctx}: non-finite float for {key:?}"));
            }
            Ok(v)
        }
        Some(_) => Err(format!("{ctx}: {key:?} must be a number")),
        None => Err(format!("{ctx}: missing required key {key:?}")),
    }
}

/// Parse `EmbeddingGemma-2` text configuration from `config.json` bytes.
///
/// # Errors
///
/// Returns an error if the JSON is malformed, has duplicate keys, or describes
/// an unsupported architecture or invalid dimensions.
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "strict schema validation of every EmbeddingGemma-2 config field"
)]
pub fn parse_config(bytes: &[u8]) -> Result<EmbeddingGemma2Config, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "config.json: non-UTF-8".to_owned())?;
    let doc = go_json::parse(text).map_err(|e| format!("config.json: {e}"))?;
    let Json::Object(root) = &doc else {
        return Err("config.json: root must be a JSON object".to_owned());
    };
    check_no_duplicate_keys(root, "config.json")?;
    let tc = match json_field(root, "text_config") {
        Some(Json::Object(sub)) => {
            check_no_duplicate_keys(sub, "config.json.text_config")?;
            sub.as_slice()
        }
        Some(_) => return Err("config.json: text_config must be an object".to_owned()),
        None => root.as_slice(),
    };

    let model_type = match json_field(tc, "model_type") {
        Some(Json::String(s)) => s.as_str(),
        _ => return Err("config.json: missing model_type".to_owned()),
    };
    if model_type != "embedding_gemma2_text" {
        return Err(format!(
            "unsupported embedding model_type {model_type:?} (expected \"embedding_gemma2_text\")"
        ));
    }
    if let Some(Json::String(act)) = json_field(tc, "hidden_activation")
        && act != "gelu_pytorch_tanh"
    {
        return Err(format!(
            "unsupported hidden_activation {act:?} (expected \"gelu_pytorch_tanh\")"
        ));
    }
    if let Some(Json::Bool(true)) = json_field(tc, "attention_bias") {
        return Err("unsupported attention_bias=true in EmbeddingGemma-2".to_owned());
    }

    let vocab_size = json_usize(tc, "vocab_size", "text_config")?;
    let hidden_size = json_usize(tc, "hidden_size", "text_config")?;
    let hidden_size_per_layer_input = json_usize(tc, "hidden_size_per_layer_input", "text_config")?;
    let intermediate_size = json_usize(tc, "intermediate_size", "text_config")?;
    let embedding_dim = json_usize(tc, "embedding_dim", "text_config")?;
    let num_hidden_layers = json_usize(tc, "num_hidden_layers", "text_config")?;
    let num_attention_heads = json_usize(tc, "num_attention_heads", "text_config")?;
    let default_kv_heads = json_usize(tc, "num_key_value_heads", "text_config")?;
    let default_head_dim = json_usize(tc, "head_dim", "text_config")?;
    let sliding_window = json_usize(tc, "sliding_window", "text_config")?;
    let rms_norm_eps = json_f64(tc, "rms_norm_eps", "text_config")? as f32;
    let bos_token_id = json_i32(tc, "bos_token_id", "text_config")?;
    let eos_token_id = json_i32(tc, "eos_token_id", "text_config")?;
    let max_position_embeddings = json_usize(tc, "max_position_embeddings", "text_config")?;

    if vocab_size == 0
        || hidden_size == 0
        || hidden_size_per_layer_input == 0
        || intermediate_size == 0
        || embedding_dim == 0
        || num_hidden_layers == 0
        || num_hidden_layers > 128
        || num_attention_heads == 0
        || default_kv_heads == 0
        || default_head_dim == 0
        || !default_head_dim.is_multiple_of(2)
        || max_position_embeddings < 4
        || !(rms_norm_eps.is_finite() && rms_norm_eps > 0.0)
    {
        return Err("config.json: invalid or zero EmbeddingGemma-2 dimensions".to_owned());
    }

    let rope_params = match json_field(tc, "rope_parameters") {
        Some(Json::Object(obj)) => {
            check_no_duplicate_keys(obj, "text_config.rope_parameters")?;
            obj.as_slice()
        }
        _ => return Err("config.json: missing rope_parameters object".to_owned()),
    };
    let read_rope_theta = |key: &str| -> Result<f64, String> {
        let Some(Json::Object(sub)) = json_field(rope_params, key) else {
            return Err(format!("config.json: missing rope_parameters.{key}"));
        };
        check_no_duplicate_keys(sub, key)?;
        if let Some(Json::String(rt)) = json_field(sub, "rope_type")
            && rt != "default"
        {
            return Err(format!(
                "config.json: unsupported rope_type {rt:?} for {key}"
            ));
        }
        let theta = json_f64(sub, "rope_theta", key)?;
        if theta <= 1.0 {
            return Err(format!("config.json: invalid rope_theta {theta} for {key}"));
        }
        Ok(theta)
    };
    let sliding_theta = read_rope_theta("sliding_attention")?;
    let full_theta = read_rope_theta("full_attention")?;

    let mut overrides: HashMap<usize, (Option<usize>, Option<usize>)> = HashMap::new();
    if let Some(plc_val) = json_field(tc, "per_layer_config") {
        let Json::Object(plc) = plc_val else {
            return Err("config.json: per_layer_config must be an object".to_owned());
        };
        check_no_duplicate_keys(plc, "text_config.per_layer_config")?;
        for (k, v) in plc {
            let idx = k
                .parse::<usize>()
                .map_err(|_| format!("config.json: invalid per_layer_config key {k:?}"))?;
            if idx >= num_hidden_layers {
                return Err(format!(
                    "config.json: per_layer_config index {idx} out of range 0..{num_hidden_layers}"
                ));
            }
            let Json::Object(ov) = v else {
                return Err(format!(
                    "config.json: per_layer_config[{k:?}] must be object"
                ));
            };
            check_no_duplicate_keys(ov, k)?;
            let hd = if json_field(ov, "head_dim").is_some() {
                Some(json_usize(ov, "head_dim", k)?)
            } else {
                None
            };
            let kvh = if json_field(ov, "num_key_value_heads").is_some() {
                Some(json_usize(ov, "num_key_value_heads", k)?)
            } else {
                None
            };
            if overrides.insert(idx, (hd, kvh)).is_some() {
                return Err(format!(
                    "config.json: duplicate per_layer_config index {idx}"
                ));
            }
        }
    }

    let Some(Json::Array(layer_types)) = json_field(tc, "layer_types") else {
        return Err("config.json: missing layer_types array".to_owned());
    };
    if layer_types.len() != num_hidden_layers {
        return Err(format!(
            "config.json: layer_types len {} != num_hidden_layers {num_hidden_layers}",
            layer_types.len()
        ));
    }
    let mut layers = Vec::with_capacity(num_hidden_layers);
    let mut has_sliding = false;
    for (idx, item) in layer_types.iter().enumerate() {
        let Json::String(lt) = item else {
            return Err(format!("config.json: layer_types[{idx}] must be a string"));
        };
        let (kind, rope_theta) = match lt.as_str() {
            "sliding_attention" => {
                has_sliding = true;
                (LayerAttentionKind::Sliding, sliding_theta)
            }
            "full_attention" => (LayerAttentionKind::Full, full_theta),
            other => {
                return Err(format!(
                    "config.json: unsupported layer_types[{idx}] = {other:?}"
                ));
            }
        };
        let (ov_hd, ov_kvh) = overrides.get(&idx).copied().unwrap_or((None, None));
        let head_dim = ov_hd.unwrap_or(default_head_dim);
        let num_kv_heads = ov_kvh.unwrap_or(default_kv_heads);
        if head_dim == 0
            || !head_dim.is_multiple_of(2)
            || num_kv_heads == 0
            || !num_attention_heads.is_multiple_of(num_kv_heads)
        {
            return Err(format!(
                "config.json: layer {idx} invalid head_dim={head_dim} / num_kv_heads={num_kv_heads}"
            ));
        }
        layers.push(LayerConfig {
            kind,
            num_heads: num_attention_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
        });
    }
    if has_sliding && !(1..=HARD_EMBED_MAX_SEQ_LEN).contains(&sliding_window) {
        return Err(format!(
            "config.json: sliding_window {sliding_window} out of range 1..={HARD_EMBED_MAX_SEQ_LEN}"
        ));
    }

    if bos_token_id < 0
        || eos_token_id < 0
        || usize::try_from(bos_token_id)
            .ok()
            .is_none_or(|id| id >= vocab_size)
        || usize::try_from(eos_token_id)
            .ok()
            .is_none_or(|id| id >= vocab_size)
    {
        return Err("config.json: bos_token_id / eos_token_id out of vocab bounds".to_owned());
    }

    Ok(EmbeddingGemma2Config {
        vocab_size,
        hidden_size,
        hidden_size_per_layer_input,
        intermediate_size,
        embedding_dim,
        sliding_window,
        rms_norm_eps,
        bos_token_id,
        eos_token_id,
        max_position_embeddings,
        layers,
    })
}

/// Metadata entry for one tensor in a safetensors header.
struct TensorEntry {
    dtype: String,
    shape: Vec<usize>,
    off0: u64,
    off1: u64,
}

struct SafetensorsReader {
    file: File,
    id_before: FileIdentity,
    data_base: u64,
    tensors: HashMap<String, TensorEntry>,
    loaded_bytes: usize,
    hasher: Sha256,
}

impl SafetensorsReader {
    #[allow(
        clippy::too_many_lines,
        reason = "fail-closed safetensors header validation, overlap check, and digest seeding"
    )]
    fn open(path: &Path, config_bytes: &[u8], tok_bytes: &[u8]) -> Result<Self, String> {
        let (mut file, id_before) = open_regular_file(path, MAX_WEIGHTS_FILE_BYTES)?;
        let mut hdr_len_buf = [0_u8; 8];
        file.read_exact(&mut hdr_len_buf)
            .map_err(|e| format!("safetensors header length: {e}"))?;
        let hdr_len_u64 = u64::from_le_bytes(hdr_len_buf);
        let hdr_len = usize::try_from(hdr_len_u64)
            .ok()
            .filter(|&n| n > 0 && n <= MAX_ST_HEADER_BYTES)
            .ok_or_else(|| "safetensors header length out of bounds".to_owned())?;
        let data_base = 8_u64
            .checked_add(hdr_len_u64)
            .ok_or_else(|| "safetensors header offset overflow".to_owned())?;
        if data_base > id_before.len {
            return Err("safetensors header exceeds file length".to_owned());
        }
        let mut hdr_bytes = vec![0_u8; hdr_len];
        file.read_exact(&mut hdr_bytes)
            .map_err(|e| format!("safetensors header read: {e}"))?;
        let hdr_str = std::str::from_utf8(&hdr_bytes)
            .map_err(|_| "safetensors header is not valid UTF-8".to_owned())?;
        let hdr_doc =
            go_json::parse(hdr_str).map_err(|e| format!("safetensors header JSON: {e}"))?;
        let Json::Object(entries) = &hdr_doc else {
            return Err("safetensors header must be a JSON object".to_owned());
        };
        check_no_duplicate_keys(entries, "safetensors header")?;

        let mut tensors = HashMap::with_capacity(entries.len());
        for (name, val) in entries {
            if name == "__metadata__" {
                continue;
            }
            let Json::Object(fields) = val else {
                return Err(format!("safetensors tensor {name:?}: expected object"));
            };
            check_no_duplicate_keys(fields, name)?;
            let dtype = match json_field(fields, "dtype") {
                Some(Json::String(s)) => s.clone(),
                _ => return Err(format!("safetensors tensor {name:?}: missing dtype")),
            };
            let shape = match json_field(fields, "shape") {
                Some(Json::Array(arr)) => arr
                    .iter()
                    .map(|v| match v {
                        Json::Number(n) => n.parse::<usize>().ok(),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| format!("safetensors tensor {name:?}: invalid shape"))?,
                _ => return Err(format!("safetensors tensor {name:?}: missing shape")),
            };
            let (off0, off1) = match json_field(fields, "data_offsets") {
                Some(Json::Array(arr)) if arr.len() == 2 => {
                    let parse_u64 = |j: Option<&Json>| match j {
                        Some(Json::Number(n)) => n.parse::<u64>().ok(),
                        _ => None,
                    };
                    match (parse_u64(arr.first()), parse_u64(arr.get(1))) {
                        (Some(a), Some(b)) if b >= a => (a, b),
                        _ => {
                            return Err(format!(
                                "safetensors tensor {name:?}: invalid data_offsets"
                            ));
                        }
                    }
                }
                _ => {
                    return Err(format!("safetensors tensor {name:?}: missing data_offsets"));
                }
            };
            let end_abs = data_base
                .checked_add(off1)
                .ok_or_else(|| format!("safetensors tensor {name:?}: offset overflow"))?;
            if end_abs > id_before.len {
                return Err(format!("safetensors tensor {name:?}: data past EOF"));
            }
            tensors.insert(
                name.clone(),
                TensorEntry {
                    dtype,
                    shape,
                    off0,
                    off1,
                },
            );
        }

        // Spec compliance: reject overlapping byte spans in safetensors data_offsets.
        let mut spans: Vec<(u64, u64, &str)> = tensors
            .iter()
            .map(|(n, e)| (e.off0, e.off1, n.as_str()))
            .collect();
        spans.sort_unstable_by_key(|&(a, b, _)| (a, b));
        for pair in spans.windows(2) {
            if let [(_, prev_end, prev_name), (next_start, _, next_name)] = *pair
                && prev_end > next_start
            {
                return Err(format!(
                    "safetensors tensors {prev_name:?} and {next_name:?} have overlapping data_offsets"
                ));
            }
        }

        let mut hasher = Sha256::new();
        hasher.update(b"SLIPSTONE-EMBED-GEMMA2-V1\0");
        hasher.update(&(config_bytes.len() as u64).to_le_bytes());
        hasher.update(config_bytes);
        hasher.update(&(tok_bytes.len() as u64).to_le_bytes());
        hasher.update(tok_bytes);

        Ok(Self {
            file,
            id_before,
            data_base,
            tensors,
            loaded_bytes: 0,
            hasher,
        })
    }

    fn read_raw_checked(
        &mut self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<(String, Vec<u8>), String> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("model.safetensors missing required tensor {name:?}"))?;
        if entry.shape != expected_shape {
            return Err(format!(
                "tensor {name:?}: shape {:?} != expected {expected_shape:?}",
                entry.shape
            ));
        }
        let elem_bytes: usize = match entry.dtype.as_str() {
            "BF16" => 2,
            "F32" => 4,
            other => {
                return Err(format!(
                    "tensor {name:?}: unsupported dtype {other:?} (expected BF16 or F32)"
                ));
            }
        };
        let mut n_elems: usize = 1;
        for &d in expected_shape {
            n_elems = n_elems
                .checked_mul(d)
                .ok_or_else(|| format!("tensor {name:?}: shape overflow"))?;
        }
        let expected_bytes = n_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| format!("tensor {name:?}: byte length overflow"))?;
        let actual_bytes = entry
            .off1
            .checked_sub(entry.off0)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("tensor {name:?}: invalid offset span"))?;
        if actual_bytes != expected_bytes {
            return Err(format!(
                "tensor {name:?}: byte length {actual_bytes} != expected {expected_bytes}"
            ));
        }
        let new_total = self
            .loaded_bytes
            .checked_add(actual_bytes)
            .ok_or_else(|| "loaded tensor byte count overflow".to_owned())?;
        if new_total > MAX_LOADED_TENSOR_BYTES {
            return Err(format!(
                "loaded embedding weights exceed ceiling {MAX_LOADED_TENSOR_BYTES} bytes"
            ));
        }
        self.loaded_bytes = new_total;

        let abs_off = self
            .data_base
            .checked_add(entry.off0)
            .ok_or_else(|| format!("tensor {name:?}: seek offset overflow"))?;
        let dtype = entry.dtype.clone();
        self.file
            .seek(SeekFrom::Start(abs_off))
            .map_err(|e| format!("tensor {name:?}: seek failed: {e}"))?;
        let mut raw = vec![0_u8; actual_bytes];
        self.file
            .read_exact(&mut raw)
            .map_err(|e| format!("tensor {name:?}: read failed: {e}"))?;

        self.hasher.update(&(name.len() as u64).to_le_bytes());
        self.hasher.update(name.as_bytes());
        self.hasher.update(dtype.as_bytes());
        self.hasher.update(&(raw.len() as u64).to_le_bytes());
        self.hasher.update(&raw);
        Ok((dtype, raw))
    }

    fn read_bf16_matrix(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Bf16Matrix, String> {
        let (dtype, raw) = self.read_raw_checked(name, &[rows, cols])?;
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| format!("tensor {name:?}: rows*cols overflow"))?;
        let mut data = Vec::with_capacity(n);
        match dtype.as_str() {
            "BF16" => {
                let (chunks, _) = raw.as_chunks::<2>();
                for &pair in chunks {
                    let bits = u16::from_le_bytes(pair);
                    if !bf16_to_f32(bits).is_finite() {
                        return Err(format!("tensor {name:?}: contains NaN or Inf"));
                    }
                    data.push(bits);
                }
            }
            "F32" => {
                let (chunks, _) = raw.as_chunks::<4>();
                for &bytes in chunks {
                    let v = f32::from_le_bytes(bytes);
                    if !v.is_finite() {
                        return Err(format!("tensor {name:?}: contains NaN or Inf"));
                    }
                    let bits = f32_to_bf16_rne(v);
                    if !bf16_to_f32(bits).is_finite() {
                        return Err(format!(
                            "tensor {name:?}: F32 value overflows to non-finite BF16"
                        ));
                    }
                    data.push(bits);
                }
            }
            other => return Err(format!("tensor {name:?}: unexpected dtype {other:?}")),
        }
        Ok(Bf16Matrix { rows, cols, data })
    }

    fn read_f32_vec(&mut self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        let (dtype, raw) = self.read_raw_checked(name, &[len])?;
        let mut out = Vec::with_capacity(len);
        match dtype.as_str() {
            "BF16" => {
                let (chunks, _) = raw.as_chunks::<2>();
                for &pair in chunks {
                    let v = bf16_to_f32(u16::from_le_bytes(pair));
                    if !v.is_finite() {
                        return Err(format!("tensor {name:?}: contains NaN or Inf"));
                    }
                    out.push(v);
                }
            }
            "F32" => {
                let (chunks, _) = raw.as_chunks::<4>();
                for &bytes in chunks {
                    let v = f32::from_le_bytes(bytes);
                    if !v.is_finite() {
                        return Err(format!("tensor {name:?}: contains NaN or Inf"));
                    }
                    out.push(v);
                }
            }
            other => return Err(format!("tensor {name:?}: unexpected dtype {other:?}")),
        }
        Ok(out)
    }

    fn finish(self) -> Result<[u8; 32], String> {
        let id_after = file_identity(&self.file)?;
        if self.id_before != id_after {
            return Err("model.safetensors changed concurrently while loading".to_owned());
        }
        Ok(self.hasher.finalize())
    }
}

/// Convert raw IEEE 754 BF16 bits to `f32`.
#[inline]
#[must_use]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round finite `f32` to IEEE 754 BF16 (round-to-nearest-even).
#[inline]
#[must_use]
pub const fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff_u32.wrapping_add(lsb);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Exact BF16-rounded embedding scale matching `torch.tensor(hidden_size**0.5).to(bfloat16)`.
#[inline]
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "hidden_size <= 65536 is exactly representable in f32"
)]
pub fn embed_scale_bf16(hidden_size: usize) -> f32 {
    bf16_to_f32(f32_to_bf16_rne((hidden_size as f32).sqrt()))
}

/// `gelu_pytorch_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
#[inline]
#[must_use]
fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044_715;
    let inner = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
    0.5_f32 * x * (1.0_f32 + inner.tanh())
}

/// RMSNorm in FP32 (`x * (mean(x^2) + eps)^(-0.5) * weight`), with optional scale.
#[allow(
    clippy::cast_precision_loss,
    reason = "vector width is at most a few thousand"
)]
fn rms_norm_row(x: &[f32], weight: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let mean_sq = simd::dot_f32(x, x) / (n as f32);
    let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();
    match weight {
        Some(w) => {
            for ((o, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
                *o = xv * inv_rms * wv;
            }
        }
        None => {
            for (o, &xv) in out.iter_mut().zip(x.iter()) {
                *o = xv * inv_rms;
            }
        }
    }
}

fn cpu_worker_count() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_CPU_THREADS)
    })
}

/// Batched BF16 linear projection: `out[t, r] = sum_k bf16(w[r, k]) * x[t, k]`.
/// Parallelizes across sequence positions `t` when `seq_len >= 8` and multiple
/// cores are available, using runtime-dispatched `ffi::simd::bf16_gemv_f32`.
fn linear_bf16_seq(w: &Bf16Matrix, x: &[f32], seq_len: usize, out: &mut [f32]) {
    let rows = w.rows;
    let cols = w.cols;
    let workers = cpu_worker_count();
    if seq_len < 8 || workers <= 1 {
        for t in 0..seq_len {
            if let (Some(x_row), Some(o_row)) = (
                x.get(t.saturating_mul(cols)..t.saturating_add(1).saturating_mul(cols)),
                out.get_mut(t.saturating_mul(rows)..t.saturating_add(1).saturating_mul(rows)),
            ) {
                simd::bf16_gemv_f32(&w.data, rows, cols, x_row, o_row);
            }
        }
        return;
    }
    let chunk_toks = seq_len.div_ceil(workers);
    let chunk_out_elems = chunk_toks.saturating_mul(rows);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (chunk_idx, out_chunk) in out.chunks_mut(chunk_out_elems).enumerate() {
            let t0 = chunk_idx.saturating_mul(chunk_toks);
            let n_toks = out_chunk.len().checked_div(rows).unwrap_or(0);
            let x_start = t0.saturating_mul(cols);
            let x_end = t0.saturating_add(n_toks).saturating_mul(cols);
            let Some(x_chunk) = x.get(x_start..x_end) else {
                continue;
            };
            let w_data = &w.data;
            handles.push(scope.spawn(move || {
                for local_t in 0..n_toks {
                    if let (Some(x_row), Some(o_row)) = (
                        x_chunk.get(
                            local_t.saturating_mul(cols)
                                ..local_t.saturating_add(1).saturating_mul(cols),
                        ),
                        out_chunk.get_mut(
                            local_t.saturating_mul(rows)
                                ..local_t.saturating_add(1).saturating_mul(rows),
                        ),
                    ) {
                        simd::bf16_gemv_f32(w_data, rows, cols, x_row, o_row);
                    }
                }
            }));
        }
        for h in handles {
            if let Err(payload) = h.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
}

/// Apply `rotate_half` RoPE in place to `[seq_len, n_heads, head_dim]`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "RoPE angles are computed in f64 then narrowed to f32"
)]
fn apply_rope_inplace(
    buf: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    theta: f64,
) {
    let half = head_dim >> 1;
    let mut inv_freq = Vec::with_capacity(half);
    for j in 0..half {
        let exp = (2_u64.saturating_mul(j as u64) as f64) / (head_dim as f64);
        inv_freq.push(1.0_f64 / theta.powf(exp));
    }
    let row_stride = n_heads.saturating_mul(head_dim);
    for pos in 0..seq_len {
        let pos_f = pos as f64;
        let mut cos_v = Vec::with_capacity(half);
        let mut sin_v = Vec::with_capacity(half);
        for &inv in &inv_freq {
            let angle = pos_f * inv;
            cos_v.push(angle.cos() as f32);
            sin_v.push(angle.sin() as f32);
        }
        for h in 0..n_heads {
            let base = pos
                .saturating_mul(row_stride)
                .saturating_add(h.saturating_mul(head_dim));
            let Some(head) = buf.get_mut(base..base.saturating_add(head_dim)) else {
                continue;
            };
            let (first, second) = head.split_at_mut(half);
            for (((a, b), &c), &s) in first
                .iter_mut()
                .zip(second.iter_mut())
                .zip(cos_v.iter())
                .zip(sin_v.iter())
            {
                let x0 = *a;
                let x1 = *b;
                *a = x0 * c - x1 * s;
                *b = x1 * c + x0 * s;
            }
        }
    }
}

/// Bidirectional GQA self-attention with unit scale (`1.0`) and optional
/// inclusive sliding window (`|q_pos - kv_pos| <= sliding_window`).
fn bidirectional_gqa_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    seq_len: usize,
    layer: LayerConfig,
    sliding_window: usize,
) {
    let n_heads = layer.num_heads;
    let n_kv = layer.num_kv_heads;
    let hd = layer.head_dim;
    let group = n_heads.checked_div(n_kv).unwrap_or(1);
    let q_stride = n_heads.saturating_mul(hd);
    let kv_stride = n_kv.saturating_mul(hd);
    let workers = cpu_worker_count();

    let run_q_range = |q_start: usize, q_end: usize, out_slice: &mut [f32]| {
        let mut scores = vec![0.0_f32; seq_len];
        for (local_i, q_pos) in (q_start..q_end).enumerate() {
            let (kv_lo, kv_hi_excl) = match layer.kind {
                LayerAttentionKind::Full => (0, seq_len),
                LayerAttentionKind::Sliding => (
                    q_pos.saturating_sub(sliding_window),
                    q_pos
                        .saturating_add(sliding_window)
                        .saturating_add(1)
                        .min(seq_len),
                ),
            };
            for h in 0..n_heads {
                let kvh = h.checked_div(group).unwrap_or(0);
                let q_off = q_pos
                    .saturating_mul(q_stride)
                    .saturating_add(h.saturating_mul(hd));
                let Some(q_vec) = q.get(q_off..q_off.saturating_add(hd)) else {
                    continue;
                };
                let mut max_s = f32::NEG_INFINITY;
                for kv_pos in kv_lo..kv_hi_excl {
                    let k_off = kv_pos
                        .saturating_mul(kv_stride)
                        .saturating_add(kvh.saturating_mul(hd));
                    let Some(k_vec) = k.get(k_off..k_off.saturating_add(hd)) else {
                        continue;
                    };
                    // EmbeddingGemma-2 uses explicit attention scaling = 1.0 (Q/K are RMSNormed).
                    let s = simd::dot_f32(q_vec, k_vec);
                    if let Some(slot) = scores.get_mut(kv_pos) {
                        *slot = s;
                    }
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0_f32;
                for kv_pos in kv_lo..kv_hi_excl {
                    if let Some(slot) = scores.get_mut(kv_pos) {
                        let e = (*slot - max_s).exp();
                        *slot = e;
                        sum_exp += e;
                    }
                }
                let inv_sum = if sum_exp > 0.0 {
                    1.0_f32 / sum_exp
                } else {
                    0.0
                };
                let o_off = local_i
                    .saturating_mul(q_stride)
                    .saturating_add(h.saturating_mul(hd));
                let Some(o_vec) = out_slice.get_mut(o_off..o_off.saturating_add(hd)) else {
                    continue;
                };
                o_vec.fill(0.0);
                for kv_pos in kv_lo..kv_hi_excl {
                    let w = scores.get(kv_pos).copied().unwrap_or(0.0) * inv_sum;
                    let v_off = kv_pos
                        .saturating_mul(kv_stride)
                        .saturating_add(kvh.saturating_mul(hd));
                    if let Some(v_vec) = v.get(v_off..v_off.saturating_add(hd)) {
                        simd::axpy_f32(o_vec, w, v_vec);
                    }
                }
            }
        }
    };

    if seq_len < 16 || workers <= 1 {
        run_q_range(0, seq_len, out);
        return;
    }
    let chunk_toks = seq_len.div_ceil(workers);
    let chunk_elems = chunk_toks.saturating_mul(q_stride);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (idx, out_chunk) in out.chunks_mut(chunk_elems).enumerate() {
            let q0 = idx.saturating_mul(chunk_toks);
            let n = out_chunk.len().checked_div(q_stride).unwrap_or(0);
            let q1 = q0.saturating_add(n).min(seq_len);
            handles.push(scope.spawn(move || run_q_range(q0, q1, out_chunk)));
        }
        for h in handles {
            if let Err(payload) = h.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
}

impl EmbeddingGemma2Cpu {
    /// Load `EmbeddingGemma-2` from a local model directory (`config.json`,
    /// `tokenizer.json`, `model.safetensors`).
    ///
    /// # Errors
    ///
    /// Fails closed if any required file is missing, symlinked, non-regular,
    /// malformed, or contains unsupported/non-finite weights.
    #[allow(
        clippy::too_many_lines,
        reason = "sequential fail-closed loading of every EmbeddingGemma-2 weight group"
    )]
    pub fn load(dir: &Path, alias: Option<&str>, max_seq_len: usize) -> Result<Self, String> {
        let config_bytes = read_regular_file_bytes(&dir.join("config.json"), MAX_CONFIG_BYTES)?;
        let config = parse_config(&config_bytes)?;

        let tok_bytes = read_regular_file_bytes(&dir.join("tokenizer.json"), MAX_TOKENIZER_BYTES)?;
        let tok_cfg_path = dir.join("tokenizer_config.json");
        let tok_cfg_bytes = if tok_cfg_path.exists() {
            read_regular_file_bytes(&tok_cfg_path, MAX_CONFIG_BYTES)?
        } else {
            Vec::new()
        };
        let tokenizer = tokenizer::load_from_bytes_with_config(
            &tok_bytes,
            Some(&TokenizerConfig {
                tokenizer_config_json: tok_cfg_bytes,
                config_json: config_bytes.clone(),
                ..TokenizerConfig::default()
            }),
        )
        .map_err(|e| format!("tokenizer.json: {e}"))?;

        let mut reader =
            SafetensorsReader::open(&dir.join("model.safetensors"), &config_bytes, &tok_bytes)?;
        let h = config.hidden_size;
        let ple_h = config.hidden_size_per_layer_input;
        let inter = config.intermediate_size;
        let n_layers = config.layers.len();

        let embed_tokens =
            reader.read_bf16_matrix("language_model.embed_tokens.weight", config.vocab_size, h)?;
        let ple_rows = n_layers
            .checked_mul(ple_h)
            .ok_or_else(|| "ple projection rows overflow".to_owned())?;
        let ple_model_projection = reader.read_bf16_matrix(
            "language_model.ple.per_layer_model_projection.weight",
            ple_rows,
            h,
        )?;
        let ple_projection_norm =
            reader.read_f32_vec("language_model.ple.per_layer_projection_norm.weight", ple_h)?;

        let mut layers = Vec::with_capacity(n_layers);
        for (i, lc) in config.layers.iter().enumerate() {
            let p = format!("language_model.layers.{i}");
            let q_dim = lc
                .num_heads
                .checked_mul(lc.head_dim)
                .ok_or_else(|| "q_dim overflow".to_owned())?;
            let kv_dim = lc
                .num_kv_heads
                .checked_mul(lc.head_dim)
                .ok_or_else(|| "kv_dim overflow".to_owned())?;

            let input_layernorm = reader.read_f32_vec(&format!("{p}.input_layernorm.weight"), h)?;
            let q_proj =
                reader.read_bf16_matrix(&format!("{p}.self_attn.q_proj.weight"), q_dim, h)?;
            let k_proj =
                reader.read_bf16_matrix(&format!("{p}.self_attn.k_proj.weight"), kv_dim, h)?;
            let v_proj =
                reader.read_bf16_matrix(&format!("{p}.self_attn.v_proj.weight"), kv_dim, h)?;
            let o_proj =
                reader.read_bf16_matrix(&format!("{p}.self_attn.o_proj.weight"), h, q_dim)?;
            let q_norm =
                reader.read_f32_vec(&format!("{p}.self_attn.q_norm.weight"), lc.head_dim)?;
            let k_norm =
                reader.read_f32_vec(&format!("{p}.self_attn.k_norm.weight"), lc.head_dim)?;
            let post_attention_layernorm =
                reader.read_f32_vec(&format!("{p}.post_attention_layernorm.weight"), h)?;
            let pre_feedforward_layernorm =
                reader.read_f32_vec(&format!("{p}.pre_feedforward_layernorm.weight"), h)?;
            let gate_proj =
                reader.read_bf16_matrix(&format!("{p}.mlp.gate_proj.weight"), inter, h)?;
            let up_proj = reader.read_bf16_matrix(&format!("{p}.mlp.up_proj.weight"), inter, h)?;
            let down_proj =
                reader.read_bf16_matrix(&format!("{p}.mlp.down_proj.weight"), h, inter)?;
            let post_feedforward_layernorm =
                reader.read_f32_vec(&format!("{p}.post_feedforward_layernorm.weight"), h)?;
            let ple_input_gate = reader.read_bf16_matrix(
                &format!("{p}.ple_block.per_layer_input_gate.weight"),
                ple_h,
                h,
            )?;
            let ple_projection = reader.read_bf16_matrix(
                &format!("{p}.ple_block.per_layer_projection.weight"),
                h,
                ple_h,
            )?;
            let post_ple_norm = reader.read_f32_vec(
                &format!("{p}.ple_block.post_per_layer_input_norm.weight"),
                h,
            )?;
            let scalar_vec = reader.read_f32_vec(&format!("{p}.layer_scalar"), 1)?;
            let layer_scalar = scalar_vec.first().copied().unwrap_or(1.0);

            layers.push(LayerWeights {
                input_layernorm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                gate_proj,
                up_proj,
                down_proj,
                post_feedforward_layernorm,
                ple_input_gate,
                ple_projection,
                post_ple_norm,
                layer_scalar,
            });
        }

        let final_norm = reader.read_f32_vec("language_model.norm.weight", h)?;
        let embedding_projection = reader.read_bf16_matrix(
            "language_model.embedding_projection.weight",
            config.embedding_dim,
            h,
        )?;
        let model_digest = reader.finish()?;

        let resolved_alias = alias
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| {
                dir.file_name()
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
            })
            .unwrap_or_else(|| "embeddinggemma-2".to_owned());

        let effective_max_seq = max_seq_len.min(config.max_position_embeddings);
        let info = EmbedModelInfo {
            alias: resolved_alias,
            arch: "embedding_gemma2_text".to_owned(),
            embedding_dim: config.embedding_dim,
            max_seq_len: effective_max_seq,
            model_digest,
            backend: format!("cpu-simd ({})", simd::caps().summary()),
        };

        Ok(Self {
            info,
            config,
            weights: EmbeddingGemma2Weights {
                embed_tokens,
                ple_model_projection,
                ple_projection_norm,
                layers,
                final_norm,
                embedding_projection,
            },
            tokenizer,
        })
    }

    /// Build an in-memory synthetic small model for cross-backend unit tests.
    #[cfg(test)]
    pub(crate) fn load_synthetic_for_test() -> Self {
        tests::synthetic_model()
    }

    /// Build an in-memory instance from explicit config, weights, and tokenizer
    /// (used by synthetic tests and GPU backend construction).
    #[cfg(test)]
    pub(crate) fn from_parts(
        info: EmbedModelInfo,
        config: EmbeddingGemma2Config,
        weights: EmbeddingGemma2Weights,
        tokenizer: Tokenizer,
    ) -> Self {
        Self {
            info,
            config,
            weights,
            tokenizer,
        }
    }

    /// Model architecture configuration.
    #[must_use]
    pub fn config(&self) -> &EmbeddingGemma2Config {
        &self.config
    }

    /// Loaded text-encoder weights (shared with CUDA/Metal backends).
    #[must_use]
    pub fn weights(&self) -> &EmbeddingGemma2Weights {
        &self.weights
    }

    /// Tokenize a batch of strings into `[bos, ...body..., eos]` token ID vectors,
    /// enforcing per-input byte limits, per-input `max_seq_len`, and total batch
    /// token limits.
    ///
    /// # Errors
    ///
    /// Returns an error if the batch is empty, exceeds [`MAX_EMBED_BATCH`],
    /// contains an oversized string, or exceeds token limits.
    pub fn tokenize_batch(&self, inputs: &[String]) -> Result<(Vec<Vec<u32>>, usize), String> {
        if inputs.is_empty() {
            return Err("embeddings input must contain at least 1 string".to_owned());
        }
        if inputs.len() > MAX_EMBED_BATCH {
            return Err(format!(
                "embeddings batch size {} exceeds maximum {MAX_EMBED_BATCH}",
                inputs.len()
            ));
        }
        let mut sequences = Vec::with_capacity(inputs.len());
        let mut total_tokens: usize = 0;
        for (idx, text) in inputs.iter().enumerate() {
            if text.len() > MAX_EMBED_INPUT_BYTES {
                return Err(format!(
                    "input[{idx}] byte length {} exceeds maximum {MAX_EMBED_INPUT_BYTES}",
                    text.len()
                ));
            }
            let body = self.tokenizer.encode_as_text(text, false);
            let seq_len = body
                .len()
                .checked_add(2)
                .ok_or_else(|| "token sequence length overflow".to_owned())?;
            if seq_len > self.info.max_seq_len {
                return Err(format!(
                    "input[{idx}] token length {seq_len} exceeds max_seq_len {}",
                    self.info.max_seq_len
                ));
            }
            total_tokens = total_tokens
                .checked_add(seq_len)
                .ok_or_else(|| "batch token count overflow".to_owned())?;
            if total_tokens > MAX_EMBED_BATCH_TOKENS {
                return Err(format!(
                    "batch total tokens {total_tokens} exceeds maximum {MAX_EMBED_BATCH_TOKENS}"
                ));
            }
            let mut ids = Vec::with_capacity(seq_len);
            let bos = u32::try_from(self.config.bos_token_id)
                .map_err(|_| "invalid bos_token_id".to_owned())?;
            let eos = u32::try_from(self.config.eos_token_id)
                .map_err(|_| "invalid eos_token_id".to_owned())?;
            ids.push(bos);
            for tok in body {
                let id = u32::try_from(tok)
                    .ok()
                    .filter(|&u| (u as usize) < self.config.vocab_size)
                    .ok_or_else(|| format!("tokenizer emitted out-of-range id {tok}"))?;
                ids.push(id);
            }
            ids.push(eos);
            sequences.push(ids);
        }
        Ok((sequences, total_tokens))
    }

    /// Look up scaled token embeddings `[seq_len, hidden_size]` on the host
    /// (shared across CPU SIMD, CUDA PTX, and Metal 4 MSL so the 256 MiB
    /// vocabulary table stays out of GPU VRAM).
    ///
    /// # Errors
    ///
    /// Returns an error if any token ID is out of vocabulary bounds.
    pub fn lookup_embeddings_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        let h = self.config.hidden_size;
        let scale = embed_scale_bf16(h);
        let mut out = Vec::with_capacity(token_ids.len().saturating_mul(h));
        for &tok in token_ids {
            let tid = tok as usize;
            let row_start = tid.saturating_mul(h);
            let row = self
                .weights
                .embed_tokens
                .data
                .get(row_start..row_start.saturating_add(h))
                .ok_or_else(|| format!("token id {tok} out of embed_tokens bounds"))?;
            for &bits in row {
                out.push(bf16_to_f32(bits) * scale);
            }
        }
        Ok(out)
    }

    /// Clone the underlying tokenizer for GPU backend wrappers.
    #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
    pub(crate) fn clone_tokenizer(&self) -> Tokenizer {
        self.tokenizer.clone()
    }

    /// Forward pass for a single tokenized sequence returning the unnormalized
    /// mean-pooled `[embedding_dim]` vector.
    ///
    /// # Errors
    ///
    /// Returns an error if `token_ids` is empty, exceeds `max_seq_len`, or
    /// contains invalid token IDs.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        reason = "complete 24-layer EmbeddingGemma-2 text encoder forward pass"
    )]
    pub fn forward_sequence_raw(&self, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err("cannot embed empty token sequence".to_owned());
        }
        if seq_len > self.info.max_seq_len {
            return Err(format!(
                "token sequence length {seq_len} exceeds max_seq_len {}",
                self.info.max_seq_len
            ));
        }
        let h = self.config.hidden_size;
        let ple_h = self.config.hidden_size_per_layer_input;
        let inter = self.config.intermediate_size;
        let n_layers = self.config.layers.len();
        let eps = self.config.rms_norm_eps;

        // 1. Token embeddings scaled by bf16(sqrt(hidden_size)).
        let mut hidden = self.lookup_embeddings_f32(token_ids)?;

        // 2. Projection-only Per-Layer Embeddings (PLE):
        //    ple_raw = per_layer_model_projection(inputs_embeds) * (hidden_size^-0.5)
        //    ple = rms_norm(ple_raw.reshape([seq, n_layers, ple_h]), ple_projection_norm)
        let ple_total = n_layers.saturating_mul(ple_h);
        let mut ple_buf = vec![0.0_f32; seq_len.saturating_mul(ple_total)];
        linear_bf16_seq(
            &self.weights.ple_model_projection,
            &hidden,
            seq_len,
            &mut ple_buf,
        );
        let ple_scale = (h as f32).powf(-0.5_f32);
        for v in &mut ple_buf {
            *v *= ple_scale;
        }
        let mut ple_tmp = vec![0.0_f32; ple_h];
        for slice in ple_buf.chunks_exact_mut(ple_h) {
            rms_norm_row(
                slice,
                Some(&self.weights.ple_projection_norm),
                eps,
                &mut ple_tmp,
            );
            slice.copy_from_slice(&ple_tmp);
        }

        // Reusable layer scratch buffers.
        let max_q_dim = self
            .config
            .layers
            .iter()
            .map(|l| l.num_heads.saturating_mul(l.head_dim))
            .max()
            .unwrap_or(h);
        let max_kv_dim = self
            .config
            .layers
            .iter()
            .map(|l| l.num_kv_heads.saturating_mul(l.head_dim))
            .max()
            .unwrap_or(h);

        let mut normed = vec![0.0_f32; seq_len.saturating_mul(h)];
        let mut q_buf = vec![0.0_f32; seq_len.saturating_mul(max_q_dim)];
        let mut k_buf = vec![0.0_f32; seq_len.saturating_mul(max_kv_dim)];
        let mut v_buf = vec![0.0_f32; seq_len.saturating_mul(max_kv_dim)];
        let mut attn_buf = vec![0.0_f32; seq_len.saturating_mul(max_q_dim)];
        let mut sub_out = vec![0.0_f32; seq_len.saturating_mul(h)];
        let mut gate_buf = vec![0.0_f32; seq_len.saturating_mul(inter)];
        let mut up_buf = vec![0.0_f32; seq_len.saturating_mul(inter)];
        let mut ple_gate_buf = vec![0.0_f32; seq_len.saturating_mul(ple_h)];
        let mut head_tmp = vec![0.0_f32; max_q_dim.max(h)];

        // 3. Encoder layers 0..n_layers.
        for (layer_idx, (lc, lw)) in self
            .config
            .layers
            .iter()
            .zip(self.weights.layers.iter())
            .enumerate()
        {
            let q_dim = lc.num_heads.saturating_mul(lc.head_dim);
            let kv_dim = lc.num_kv_heads.saturating_mul(lc.head_dim);
            let q_len = seq_len.saturating_mul(q_dim);
            let kv_len = seq_len.saturating_mul(kv_dim);

            // 3a. Pre-attention RMSNorm.
            for t in 0..seq_len {
                let r = t.saturating_mul(h)..t.saturating_add(1).saturating_mul(h);
                if let (Some(src), Some(dst)) = (hidden.get(r.clone()), normed.get_mut(r)) {
                    rms_norm_row(src, Some(&lw.input_layernorm), eps, dst);
                }
            }

            // 3b. Q, K, V projections.
            let q_slice = q_buf
                .get_mut(..q_len)
                .ok_or_else(|| "q_buf slice error".to_owned())?;
            let k_slice = k_buf
                .get_mut(..kv_len)
                .ok_or_else(|| "k_buf slice error".to_owned())?;
            let v_slice = v_buf
                .get_mut(..kv_len)
                .ok_or_else(|| "v_buf slice error".to_owned())?;
            linear_bf16_seq(&lw.q_proj, &normed, seq_len, q_slice);
            linear_bf16_seq(&lw.k_proj, &normed, seq_len, k_slice);
            linear_bf16_seq(&lw.v_proj, &normed, seq_len, v_slice);

            // 3c. Per-head Q/K/V RMSNorm (`v_norm` has no scale!).
            let hd_tmp = head_tmp
                .get_mut(..lc.head_dim)
                .ok_or_else(|| "head_tmp slice error".to_owned())?;
            for q_head in q_slice.chunks_exact_mut(lc.head_dim) {
                rms_norm_row(q_head, Some(&lw.q_norm), eps, hd_tmp);
                q_head.copy_from_slice(hd_tmp);
            }
            for k_head in k_slice.chunks_exact_mut(lc.head_dim) {
                rms_norm_row(k_head, Some(&lw.k_norm), eps, hd_tmp);
                k_head.copy_from_slice(hd_tmp);
            }
            for v_head in v_slice.chunks_exact_mut(lc.head_dim) {
                rms_norm_row(v_head, None, eps, hd_tmp);
                v_head.copy_from_slice(hd_tmp);
            }

            // 3d. RoPE (`rotate_half`).
            apply_rope_inplace(q_slice, seq_len, lc.num_heads, lc.head_dim, lc.rope_theta);
            apply_rope_inplace(
                k_slice,
                seq_len,
                lc.num_kv_heads,
                lc.head_dim,
                lc.rope_theta,
            );

            // 3e. Bidirectional GQA attention (scaling = 1.0).
            let attn_slice = attn_buf
                .get_mut(..q_len)
                .ok_or_else(|| "attn_buf slice error".to_owned())?;
            bidirectional_gqa_cpu(
                q_slice,
                k_slice,
                v_slice,
                attn_slice,
                seq_len,
                *lc,
                self.config.sliding_window,
            );

            // 3f. O projection + post_attention_layernorm + residual.
            linear_bf16_seq(&lw.o_proj, attn_slice, seq_len, &mut sub_out);
            let row_tmp = head_tmp
                .get_mut(..h)
                .ok_or_else(|| "row_tmp slice error".to_owned())?;
            for t in 0..seq_len {
                let r = t.saturating_mul(h)..t.saturating_add(1).saturating_mul(h);
                if let (Some(src), Some(dst)) = (sub_out.get(r.clone()), hidden.get_mut(r)) {
                    rms_norm_row(src, Some(&lw.post_attention_layernorm), eps, row_tmp);
                    for (acc, &add) in dst.iter_mut().zip(row_tmp.iter()) {
                        *acc += add;
                    }
                }
            }

            // 3g. Pre-FFN RMSNorm -> GeGLU MLP -> post_feedforward_layernorm + residual.
            for t in 0..seq_len {
                let r = t.saturating_mul(h)..t.saturating_add(1).saturating_mul(h);
                if let (Some(src), Some(dst)) = (hidden.get(r.clone()), normed.get_mut(r)) {
                    rms_norm_row(src, Some(&lw.pre_feedforward_layernorm), eps, dst);
                }
            }
            linear_bf16_seq(&lw.gate_proj, &normed, seq_len, &mut gate_buf);
            linear_bf16_seq(&lw.up_proj, &normed, seq_len, &mut up_buf);
            for (g, &u) in gate_buf.iter_mut().zip(up_buf.iter()) {
                *g = gelu_pytorch_tanh(*g) * u;
            }
            linear_bf16_seq(&lw.down_proj, &gate_buf, seq_len, &mut sub_out);
            for t in 0..seq_len {
                let r = t.saturating_mul(h)..t.saturating_add(1).saturating_mul(h);
                if let (Some(src), Some(dst)) = (sub_out.get(r.clone()), hidden.get_mut(r)) {
                    rms_norm_row(src, Some(&lw.post_feedforward_layernorm), eps, row_tmp);
                    for (acc, &add) in dst.iter_mut().zip(row_tmp.iter()) {
                        *acc += add;
                    }
                }
            }

            // 3h. PLE block:
            //     residual + post_ple_norm(ple_projection(gelu(ple_input_gate(hidden)) * ple[t, layer_idx]))
            linear_bf16_seq(&lw.ple_input_gate, &hidden, seq_len, &mut ple_gate_buf);
            for t in 0..seq_len {
                let g_off = t.saturating_mul(ple_h);
                let p_off = t
                    .saturating_mul(ple_total)
                    .saturating_add(layer_idx.saturating_mul(ple_h));
                if let (Some(g_row), Some(p_row)) = (
                    ple_gate_buf.get_mut(g_off..g_off.saturating_add(ple_h)),
                    ple_buf.get(p_off..p_off.saturating_add(ple_h)),
                ) {
                    for (gv, &pv) in g_row.iter_mut().zip(p_row.iter()) {
                        *gv = gelu_pytorch_tanh(*gv) * pv;
                    }
                }
            }
            linear_bf16_seq(&lw.ple_projection, &ple_gate_buf, seq_len, &mut sub_out);
            for t in 0..seq_len {
                let r = t.saturating_mul(h)..t.saturating_add(1).saturating_mul(h);
                if let (Some(src), Some(dst)) = (sub_out.get(r.clone()), hidden.get_mut(r)) {
                    rms_norm_row(src, Some(&lw.post_ple_norm), eps, row_tmp);
                    for (acc, &add) in dst.iter_mut().zip(row_tmp.iter()) {
                        *acc = (*acc + add) * lw.layer_scalar;
                    }
                }
            }
        }

        // 4. Final RMSNorm -> embedding_projection -> mean pool over sequence.
        for t in 0..seq_len {
            let r = t.saturating_mul(h)..t.saturating_add(1).saturating_mul(h);
            if let (Some(src), Some(dst)) = (hidden.get(r.clone()), normed.get_mut(r)) {
                rms_norm_row(src, Some(&self.weights.final_norm), eps, dst);
            }
        }
        let dim = self.config.embedding_dim;
        let mut proj = vec![0.0_f32; seq_len.saturating_mul(dim)];
        linear_bf16_seq(
            &self.weights.embedding_projection,
            &normed,
            seq_len,
            &mut proj,
        );

        let mut pooled = vec![0.0_f64; dim];
        for row in proj.chunks_exact(dim) {
            for (acc, &v) in pooled.iter_mut().zip(row.iter()) {
                *acc += f64::from(v);
            }
        }
        let inv_seq = 1.0_f64 / (seq_len as f64);
        #[allow(
            clippy::cast_possible_truncation,
            reason = "mean pool accumulated in f64 then narrowed to f32"
        )]
        let raw_out: Vec<f32> = pooled.into_iter().map(|v| (v * inv_seq) as f32).collect();
        Ok(raw_out)
    }
}

/// Shared fail-closed batch validation and tokenization across CPU, CUDA, and
/// Metal `EmbeddingGemma-2` engines.
pub(crate) fn prepare_gemma2_batch(
    tokenizer: &Tokenizer,
    config: &EmbeddingGemma2Config,
    info: &EmbedModelInfo,
    inputs: &[String],
    dimensions: Option<usize>,
) -> Result<PreparedEmbedBatch, EmbedError> {
    if let Some(d) = dimensions
        && (d == 0 || d > config.embedding_dim)
    {
        return Err(EmbedError::InvalidInput(format!(
            "dimensions {d} outside 1..={}",
            config.embedding_dim
        )));
    }
    if inputs.is_empty() {
        return Err(EmbedError::InvalidInput(
            "embeddings input must contain at least 1 string".to_owned(),
        ));
    }
    if inputs.len() > MAX_EMBED_BATCH {
        return Err(EmbedError::InvalidInput(format!(
            "embeddings batch size {} exceeds maximum {MAX_EMBED_BATCH}",
            inputs.len()
        )));
    }
    let bos = u32::try_from(config.bos_token_id)
        .map_err(|_| EmbedError::Internal("invalid bos_token_id".to_owned()))?;
    let eos = u32::try_from(config.eos_token_id)
        .map_err(|_| EmbedError::Internal("invalid eos_token_id".to_owned()))?;
    if (bos as usize) >= config.vocab_size || (eos as usize) >= config.vocab_size {
        return Err(EmbedError::Internal(
            "bos/eos token id exceeds vocab_size".to_owned(),
        ));
    }

    let mut sequences = Vec::with_capacity(inputs.len());
    let mut total_tokens: usize = 0;
    for (idx, text) in inputs.iter().enumerate() {
        if text.len() > MAX_EMBED_INPUT_BYTES {
            return Err(EmbedError::InvalidInput(format!(
                "input[{idx}] byte length {} exceeds maximum {MAX_EMBED_INPUT_BYTES}",
                text.len()
            )));
        }
        let body = tokenizer.encode_as_text(text, false);
        let seq_len = body
            .len()
            .checked_add(2)
            .ok_or_else(|| EmbedError::Internal("token sequence length overflow".to_owned()))?;
        if seq_len > info.max_seq_len {
            return Err(EmbedError::ContextLengthExceeded(format!(
                "input[{idx}] token length {seq_len} exceeds max_seq_len {}",
                info.max_seq_len
            )));
        }
        total_tokens = total_tokens
            .checked_add(seq_len)
            .ok_or_else(|| EmbedError::Internal("batch token count overflow".to_owned()))?;
        if total_tokens > MAX_EMBED_BATCH_TOKENS {
            return Err(EmbedError::ContextLengthExceeded(format!(
                "batch total tokens {total_tokens} exceeds maximum {MAX_EMBED_BATCH_TOKENS}"
            )));
        }
        let mut ids = Vec::with_capacity(seq_len);
        ids.push(bos);
        for tok in body {
            let id = u32::try_from(tok)
                .ok()
                .filter(|&u| (u as usize) < config.vocab_size)
                .ok_or_else(|| {
                    EmbedError::Internal(format!("tokenizer emitted out-of-range id {tok}"))
                })?;
            ids.push(id);
        }
        ids.push(eos);
        sequences.push(ids);
    }
    Ok(PreparedEmbedBatch {
        sequences,
        prompt_tokens: total_tokens,
        dimensions,
    })
}

impl EmbedModel for EmbeddingGemma2Cpu {
    fn info(&self) -> &EmbedModelInfo {
        &self.info
    }

    fn prepare_batch(
        &self,
        inputs: &[String],
        dimensions: Option<usize>,
    ) -> Result<PreparedEmbedBatch, EmbedError> {
        prepare_gemma2_batch(
            &self.tokenizer,
            &self.config,
            &self.info,
            inputs,
            dimensions,
        )
    }

    fn embed_prepared(
        &mut self,
        batch: &PreparedEmbedBatch,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<EmbedOutput, EmbedError> {
        let dim = match batch.dimensions {
            Some(d) if d == 0 || d > self.config.embedding_dim => {
                return Err(EmbedError::InvalidInput(format!(
                    "dimensions {d} outside 1..={}",
                    self.config.embedding_dim
                )));
            }
            Some(d) => d,
            None => self.config.embedding_dim,
        };
        let mut embeddings = Vec::with_capacity(batch.sequences.len());
        for seq in &batch.sequences {
            if cancelled() {
                return Err(EmbedError::Cancelled);
            }
            let raw = self
                .forward_sequence_raw(seq)
                .map_err(EmbedError::Internal)?;
            let normed = finalize_embedding(&raw, Some(dim)).map_err(EmbedError::Internal)?;
            embeddings.push(normed);
        }
        Ok(EmbedOutput {
            embeddings,
            prompt_tokens: batch.prompt_tokens,
            embedding_dim: dim,
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::arithmetic_side_effects,
        clippy::integer_division,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "unit tests and independent f64 reference oracle"
    )]
    use super::*;
    use crate::embed::cosine_similarity;

    fn make_bf16_matrix(rows: usize, cols: usize, seed: usize) -> Bf16Matrix {
        let mut data = Vec::with_capacity(rows * cols);
        for i in 0..rows * cols {
            let v = ((((i.wrapping_mul(37).wrapping_add(seed * 17)) % 97) as f32) - 48.0) * 0.015;
            data.push(f32_to_bf16_rne(v));
        }
        Bf16Matrix { rows, cols, data }
    }

    fn make_norm(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| 0.8 + ((((i * 13 + seed) % 29) as f32) * 0.015))
            .collect()
    }

    /// Independent naive f64 scalar reference for the entire EmbeddingGemma-2 forward pass.
    #[allow(
        clippy::many_single_char_names,
        clippy::similar_names,
        clippy::too_many_lines,
        clippy::needless_range_loop,
        reason = "math notation in independent test oracle"
    )]
    fn reference_forward_f64(
        cfg: &EmbeddingGemma2Config,
        w: &EmbeddingGemma2Weights,
        token_ids: &[u32],
    ) -> Vec<f32> {
        let seq = token_ids.len();
        let h = cfg.hidden_size;
        let ple_h = cfg.hidden_size_per_layer_input;
        let inter = cfg.intermediate_size;
        let n_layers = cfg.layers.len();
        let eps = f64::from(cfg.rms_norm_eps);

        let matvec = |m: &Bf16Matrix, x: &[f64]| -> Vec<f64> {
            (0..m.rows)
                .map(|r| {
                    let mut s = 0.0_f64;
                    for c in 0..m.cols {
                        s += f64::from(bf16_to_f32(m.data[r * m.cols + c])) * x[c];
                    }
                    s
                })
                .collect()
        };
        let rms = |x: &[f64], wt: Option<&[f32]>| -> Vec<f64> {
            let ms = x.iter().map(|&v| v * v).sum::<f64>() / (x.len() as f64);
            let inv = (ms + eps).powf(-0.5);
            match wt {
                Some(w) => x
                    .iter()
                    .zip(w.iter())
                    .map(|(&xv, &wv)| xv * inv * f64::from(wv))
                    .collect(),
                None => x.iter().map(|&xv| xv * inv).collect(),
            }
        };
        let gelu = |x: f64| -> f64 {
            let s = (2.0_f64 / std::f64::consts::PI).sqrt();
            0.5 * x * (1.0 + (s * (x + 0.044_715 * x * x * x)).tanh())
        };

        let scale = f64::from(embed_scale_bf16(h));
        let mut hidden: Vec<Vec<f64>> = token_ids
            .iter()
            .map(|&tid| {
                let row = &w.embed_tokens.data[(tid as usize) * h..(tid as usize + 1) * h];
                row.iter()
                    .map(|&b| f64::from(bf16_to_f32(b)) * scale)
                    .collect()
            })
            .collect();

        let ple_scale = (h as f64).powf(-0.5);
        let ple: Vec<Vec<Vec<f64>>> = hidden
            .iter()
            .map(|row| {
                let raw = matvec(&w.ple_model_projection, row);
                (0..n_layers)
                    .map(|l| {
                        let sl: Vec<f64> = raw[l * ple_h..(l + 1) * ple_h]
                            .iter()
                            .map(|&v| v * ple_scale)
                            .collect();
                        rms(&sl, Some(&w.ple_projection_norm))
                    })
                    .collect()
            })
            .collect();

        for (li, (lc, lw)) in cfg.layers.iter().zip(w.layers.iter()).enumerate() {
            let hd = lc.head_dim;
            let half = hd / 2;
            let group = lc.num_heads / lc.num_kv_heads;
            let mut qs = Vec::with_capacity(seq);
            let mut ks = Vec::with_capacity(seq);
            let mut vs = Vec::with_capacity(seq);
            for (pos, h_row) in hidden.iter().enumerate() {
                let xn = rms(h_row, Some(&lw.input_layernorm));
                let mut q = matvec(&lw.q_proj, &xn);
                let mut k = matvec(&lw.k_proj, &xn);
                let mut v = matvec(&lw.v_proj, &xn);
                for head in q.chunks_exact_mut(hd) {
                    let n = rms(head, Some(&lw.q_norm));
                    head.copy_from_slice(&n);
                    for j in 0..half {
                        let ang = (pos as f64) / lc.rope_theta.powf((2 * j) as f64 / (hd as f64));
                        let (x0, x1) = (head[j], head[j + half]);
                        head[j] = x0 * ang.cos() - x1 * ang.sin();
                        head[j + half] = x1 * ang.cos() + x0 * ang.sin();
                    }
                }
                for head in k.chunks_exact_mut(hd) {
                    let n = rms(head, Some(&lw.k_norm));
                    head.copy_from_slice(&n);
                    for j in 0..half {
                        let ang = (pos as f64) / lc.rope_theta.powf((2 * j) as f64 / (hd as f64));
                        let (x0, x1) = (head[j], head[j + half]);
                        head[j] = x0 * ang.cos() - x1 * ang.sin();
                        head[j + half] = x1 * ang.cos() + x0 * ang.sin();
                    }
                }
                for head in v.chunks_exact_mut(hd) {
                    let n = rms(head, None);
                    head.copy_from_slice(&n);
                }
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }
            for q_pos in 0..seq {
                let mut attn = vec![0.0_f64; lc.num_heads * hd];
                for head in 0..lc.num_heads {
                    let kvh = head / group;
                    let qv = &qs[q_pos][head * hd..(head + 1) * hd];
                    let mut sc = Vec::new();
                    let mut idxs = Vec::new();
                    for kv_pos in 0..seq {
                        if lc.kind == LayerAttentionKind::Sliding
                            && q_pos.abs_diff(kv_pos) > cfg.sliding_window
                        {
                            continue;
                        }
                        let kv = &ks[kv_pos][kvh * hd..(kvh + 1) * hd];
                        let s: f64 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum();
                        sc.push(s);
                        idxs.push(kv_pos);
                    }
                    let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = sc.iter().map(|&s| (s - mx).exp()).collect();
                    let se: f64 = exps.iter().sum();
                    for (&e, &kv_pos) in exps.iter().zip(idxs.iter()) {
                        let wv = e / se;
                        let vv = &vs[kv_pos][kvh * hd..(kvh + 1) * hd];
                        for d in 0..hd {
                            attn[head * hd + d] += wv * vv[d];
                        }
                    }
                }
                let ao = rms(
                    &matvec(&lw.o_proj, &attn),
                    Some(&lw.post_attention_layernorm),
                );
                for d in 0..h {
                    hidden[q_pos][d] += ao[d];
                }
                let xn = rms(&hidden[q_pos], Some(&lw.pre_feedforward_layernorm));
                let g = matvec(&lw.gate_proj, &xn);
                let u = matvec(&lw.up_proj, &xn);
                let act: Vec<f64> = (0..inter).map(|i| gelu(g[i]) * u[i]).collect();
                let mo = rms(
                    &matvec(&lw.down_proj, &act),
                    Some(&lw.post_feedforward_layernorm),
                );
                for d in 0..h {
                    hidden[q_pos][d] += mo[d];
                }
                let pg = matvec(&lw.ple_input_gate, &hidden[q_pos]);
                let p_act: Vec<f64> = (0..ple_h)
                    .map(|i| gelu(pg[i]) * ple[q_pos][li][i])
                    .collect();
                let po = rms(&matvec(&lw.ple_projection, &p_act), Some(&lw.post_ple_norm));
                for d in 0..h {
                    hidden[q_pos][d] = (hidden[q_pos][d] + po[d]) * f64::from(lw.layer_scalar);
                }
            }
        }

        let mut pooled = vec![0.0_f64; cfg.embedding_dim];
        for row in &hidden {
            let xn = rms(row, Some(&w.final_norm));
            let p = matvec(&w.embedding_projection, &xn);
            for (acc, &v) in pooled.iter_mut().zip(p.iter()) {
                *acc += v;
            }
        }
        pooled
            .into_iter()
            .map(|v| (v / (seq as f64)) as f32)
            .collect()
    }

    pub(crate) fn synthetic_model() -> EmbeddingGemma2Cpu {
        let cfg = EmbeddingGemma2Config {
            vocab_size: 32,
            hidden_size: 16,
            hidden_size_per_layer_input: 16,
            intermediate_size: 32,
            embedding_dim: 24,
            sliding_window: 2,
            rms_norm_eps: 1e-6,
            bos_token_id: 2,
            eos_token_id: 1,
            max_position_embeddings: 64,
            layers: vec![
                LayerConfig {
                    kind: LayerAttentionKind::Sliding,
                    num_heads: 4,
                    num_kv_heads: 2,
                    head_dim: 8,
                    rope_theta: 10_000.0,
                },
                LayerConfig {
                    kind: LayerAttentionKind::Full,
                    num_heads: 4,
                    num_kv_heads: 1,
                    head_dim: 16,
                    rope_theta: 1_000_000.0,
                },
            ],
        };
        let mut layers = Vec::new();
        for (i, lc) in cfg.layers.iter().enumerate() {
            let qd = lc.num_heads * lc.head_dim;
            let kvd = lc.num_kv_heads * lc.head_dim;
            layers.push(LayerWeights {
                input_layernorm: make_norm(cfg.hidden_size, i * 10 + 1),
                q_proj: make_bf16_matrix(qd, cfg.hidden_size, i * 10 + 2),
                k_proj: make_bf16_matrix(kvd, cfg.hidden_size, i * 10 + 3),
                v_proj: make_bf16_matrix(kvd, cfg.hidden_size, i * 10 + 4),
                o_proj: make_bf16_matrix(cfg.hidden_size, qd, i * 10 + 5),
                q_norm: make_norm(lc.head_dim, i * 10 + 6),
                k_norm: make_norm(lc.head_dim, i * 10 + 7),
                post_attention_layernorm: make_norm(cfg.hidden_size, i * 10 + 8),
                pre_feedforward_layernorm: make_norm(cfg.hidden_size, i * 10 + 9),
                gate_proj: make_bf16_matrix(cfg.intermediate_size, cfg.hidden_size, i * 10 + 10),
                up_proj: make_bf16_matrix(cfg.intermediate_size, cfg.hidden_size, i * 10 + 11),
                down_proj: make_bf16_matrix(cfg.hidden_size, cfg.intermediate_size, i * 10 + 12),
                post_feedforward_layernorm: make_norm(cfg.hidden_size, i * 10 + 13),
                ple_input_gate: make_bf16_matrix(
                    cfg.hidden_size_per_layer_input,
                    cfg.hidden_size,
                    i * 10 + 14,
                ),
                ple_projection: make_bf16_matrix(
                    cfg.hidden_size,
                    cfg.hidden_size_per_layer_input,
                    i * 10 + 15,
                ),
                post_ple_norm: make_norm(cfg.hidden_size, i * 10 + 16),
                layer_scalar: 0.93 + 0.05 * (i as f32),
            });
        }
        let weights = EmbeddingGemma2Weights {
            embed_tokens: make_bf16_matrix(cfg.vocab_size, cfg.hidden_size, 1),
            ple_model_projection: make_bf16_matrix(
                cfg.layers.len() * cfg.hidden_size_per_layer_input,
                cfg.hidden_size,
                2,
            ),
            ple_projection_norm: make_norm(cfg.hidden_size_per_layer_input, 3),
            layers,
            final_norm: make_norm(cfg.hidden_size, 4),
            embedding_projection: make_bf16_matrix(cfg.embedding_dim, cfg.hidden_size, 5),
        };
        let info = EmbedModelInfo {
            alias: "synthetic-embed".to_owned(),
            arch: "embedding_gemma2_text".to_owned(),
            embedding_dim: cfg.embedding_dim,
            max_seq_len: 64,
            model_digest: [0xAB; 32],
            backend: "cpu-simd (test)".to_owned(),
        };
        EmbeddingGemma2Cpu::from_parts(info, cfg, weights, Tokenizer::default())
    }

    #[test]
    fn cpu_simd_forward_matches_f64_reference_across_sliding_and_full_layers() {
        let model = synthetic_model();
        // Length 9 exceeds sliding_window=2, exercising both masked and full attention.
        let toks = [2_u32, 5, 11, 7, 19, 3, 29, 13, 1];
        let got = model.forward_sequence_raw(&toks).unwrap();
        let ref_v = reference_forward_f64(model.config(), model.weights(), &toks);
        let max_err = got
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-4,
            "CPU SIMD forward diverged from f64 reference: max_err={max_err}"
        );
        let got_n = finalize_embedding(&got, None).unwrap();
        let ref_n = finalize_embedding(&ref_v, None).unwrap();
        let cos = cosine_similarity(&got_n, &ref_n);
        assert!(cos > 0.999_999, "cosine={cos}");
    }

    #[test]
    fn parse_config_rejects_duplicate_keys_and_wrong_model_type() {
        let dup = br#"{"model_type":"embedding_gemma2_text","model_type":"embedding_gemma2_text"}"#;
        assert!(parse_config(dup).is_err());

        let wrong = br#"{"text_config":{"model_type":"bert"}}"#;
        assert!(parse_config(wrong).is_err());

        let base_cfg = |sw: usize, max_pos: usize, extra_plc: &str| {
            format!(
                r#"{{
                    "text_config": {{
                        "model_type": "embedding_gemma2_text",
                        "hidden_activation": "gelu_pytorch_tanh",
                        "vocab_size": 16,
                        "hidden_size": 8,
                        "hidden_size_per_layer_input": 4,
                        "intermediate_size": 16,
                        "embedding_dim": 8,
                        "num_hidden_layers": 2,
                        "num_attention_heads": 2,
                        "num_key_value_heads": 1,
                        "head_dim": 4,
                        "sliding_window": {sw},
                        "rms_norm_eps": 1e-6,
                        "bos_token_id": 2,
                        "eos_token_id": 1,
                        "max_position_embeddings": {max_pos},
                        "rope_parameters": {{
                            "sliding_attention": {{"rope_theta": 10000.0}},
                            "full_attention": {{"rope_theta": 1000000.0}}
                        }},
                        "layer_types": ["sliding_attention", "full_attention"]
                        {extra_plc}
                    }}
                }}"#
            )
        };
        assert!(parse_config(base_cfg(4, 128, "").as_bytes()).is_ok());
        // sliding_window=0 or huge sliding_window must fail closed.
        assert!(parse_config(base_cfg(0, 128, "").as_bytes()).is_err());
        assert!(parse_config(base_cfg(100_000, 128, "").as_bytes()).is_err());
        // max_position_embeddings < 4 must fail closed.
        assert!(parse_config(base_cfg(4, 3, "").as_bytes()).is_err());
        // Out-of-range per_layer_config index must fail closed.
        assert!(
            parse_config(
                base_cfg(4, 128, r#","per_layer_config":{"5":{"head_dim":4}}"#).as_bytes()
            )
            .is_err()
        );
    }

    #[test]
    fn raw_forward_enforces_max_seq_len_and_bf16_narrowing_overflow_detection() {
        let model = synthetic_model();
        let too_long = vec![1_u32; model.info().max_seq_len + 1];
        assert!(model.forward_sequence_raw(&too_long).is_err());

        // f32::MAX rounds to BF16 +Inf and must be flagged non-finite after narrowing.
        assert!(!bf16_to_f32(f32_to_bf16_rne(f32::MAX)).is_finite());
        assert!(bf16_to_f32(f32_to_bf16_rne(1.5_f32)).is_finite());
    }

    #[test]
    #[ignore = "requires local EmbeddingGemma-2 checkpoint via SLIPSTONE_TEST_EMBED_DIR"]
    fn real_embedding_gemma2_matches_pytorch_oracle() {
        let dir_str = std::env::var("SLIPSTONE_TEST_EMBED_DIR")
            .expect("set SLIPSTONE_TEST_EMBED_DIR to EmbeddingGemma-2 directory");
        let mut engine = EmbeddingGemma2Cpu::load(Path::new(&dir_str), None, 4096).unwrap();

        let long_text = format!(
            "title: none | text: {}",
            (0..160)
                .map(|i| format!("token{i} slipstone deterministic kernel"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let prompts = vec![
            "task: search result | query: pure Rust GPU inference engine".to_owned(),
            "title: none | text: slipstone is a standalone pure-Rust GPU inference engine for CUDA and Metal 4.".to_owned(),
            "title: none | text: Chocolate cake recipe with buttercream frosting.".to_owned(),
            long_text,
        ];

        // 1. Verify exact tokenization against transformers 5.22.2 AutoTokenizer.
        let (seqs, total_toks) = engine.tokenize_batch(&prompts).unwrap();
        assert_eq!(seqs[0].len(), 14);
        assert_eq!(&seqs[0][..6], &[2, 8071, 236_787, 3927, 1354, 1109]);
        assert_eq!(&seqs[0][11..], &[34_711, 3958, 1]);
        assert_eq!(seqs[1].len(), 26);
        assert_eq!(&seqs[1][..6], &[2, 3250, 236_787, 7293, 1109, 1816]);
        assert_eq!(&seqs[1][23..], &[236_812, 236_761, 1]);
        assert_eq!(seqs[2].len(), 15);
        assert_eq!(seqs[3].len(), 1178);
        assert_eq!(total_toks, 14 + 26 + 15 + 1178);

        // 2. Verify forward pass parity against PyTorch transformers 5.22.2 reference.
        let out = engine.embed(&prompts, None).unwrap();
        assert_eq!(out.embedding_dim, 768);
        assert_eq!(out.prompt_tokens, total_toks);

        // Exact PyTorch transformers 5.22.2 float32 reference prefixes across all 4 prompts
        // (including prompt[3] at 1,178 tokens exercising the 512-token sliding window).
        let expected_prefixes: [[f32; 8]; 4] = [
            [
                -0.005_954, 0.018_082, 0.040_344, 0.092_310, -0.001_613, 0.044_033, 0.003_979,
                -0.007_210,
            ],
            [
                -0.005_338, 0.023_890, 0.033_133, 0.055_301, -0.030_456, 0.033_864, 0.011_297,
                -0.012_956,
            ],
            [
                0.015_954, -0.031_713, 0.039_285, -0.025_124, 0.037_303, 0.032_737, -0.013_018,
                -0.012_155,
            ],
            [
                -0.010_042, 0.000_232, 0.038_290, 0.006_857, -0.025_199, 0.016_009, -0.025_074,
                -0.034_279,
            ],
        ];
        for (idx, exp) in expected_prefixes.iter().enumerate() {
            let max_diff = out.embeddings[idx][..8]
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 5e-5,
                "prompt[{idx}] diverged from PyTorch float32 reference: got={:?}, exp={:?}, max_diff={max_diff}",
                &out.embeddings[idx][..8],
                exp
            );
        }

        // 3. Semantic ranking & exact cosine scores vs PyTorch float32 reference.
        let cos_rust = cosine_similarity(&out.embeddings[0], &out.embeddings[1]);
        let cos_cake = cosine_similarity(&out.embeddings[0], &out.embeddings[2]);
        let cos_long = cosine_similarity(&out.embeddings[0], &out.embeddings[3]);
        assert!((cos_rust - 0.866_796).abs() < 1e-4, "cos_rust={cos_rust}");
        assert!((cos_cake - 0.495_143).abs() < 1e-4, "cos_cake={cos_cake}");
        assert!((cos_long - 0.695_245).abs() < 1e-4, "cos_long={cos_long}");
        assert!(cos_rust > cos_long && cos_long > cos_cake);

        // 4. Matryoshka 256-D truncation + L2 re-norm.
        let out256 = engine.embed(&prompts[..2], Some(256)).unwrap();
        assert_eq!(out256.embedding_dim, 256);
        let cos256 = cosine_similarity(&out256.embeddings[0], &out256.embeddings[1]);
        assert!((cos256 - 0.883_172).abs() < 1e-4, "cos256={cos256}");
    }
}
