//! Fail-closed GGUF hyperparameter parsers for **`nanbeige`** parameter-free
//! Looped Transformers and **`dflash`** (DFlash2) block-diffusion drafters.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::doc_markdown,
    clippy::integer_division,
    clippy::manual_checked_ops,
    reason = "model hyperparameters are validated against hard upper caps at GGUF load"
)]

use std::io::{Read, Seek};

use crate::Refusal;
use crate::inkling2::shape;
use crate::inkling2::weights::{GgufArray, GgufFile, GgufValue};

/// Maximum supported loop count (`num_loops`) for a looped transformer.
pub const MAX_NUM_LOOPS: usize = 16;

/// Maximum supported total logical KV layers (`n_layers * num_loops`).
pub const MAX_LOGICAL_LAYERS: usize = 512;

/// Maximum supported hidden dimension (`embedding_length`).
pub const MAX_HIDDEN_SIZE: usize = 65_536;

/// Maximum supported DFlash2 block size (anchor + draft slots).
pub const MAX_DFLASH_BLOCK_SIZE: usize = 32;

/// Maximum supported DFlash2 target feature taps.
pub const MAX_DFLASH_TAPS: usize = 16;

fn bad(detail: impl Into<String>) -> Refusal {
    shape("nanbeige config", detail)
}

fn bad_dflash(detail: impl Into<String>) -> Refusal {
    shape("dflash2 config", detail)
}

fn kv_u32<R: Read + Seek>(gguf: &GgufFile<R>, key: &str) -> Option<u32> {
    match gguf.meta(key)? {
        GgufValue::U32(v) => Some(*v),
        GgufValue::I32(v) => u32::try_from(*v).ok(),
        GgufValue::U64(v) => u32::try_from(*v).ok(),
        GgufValue::I64(v) => u32::try_from(*v).ok(),
        _ => None,
    }
}

fn kv_usize<R: Read + Seek>(gguf: &GgufFile<R>, key: &str) -> Option<usize> {
    kv_u32(gguf, key).and_then(|v| usize::try_from(v).ok())
}

fn kv_f32<R: Read + Seek>(gguf: &GgufFile<R>, key: &str) -> Option<f32> {
    match gguf.meta(key)? {
        GgufValue::F32(v) if v.is_finite() => Some(*v),
        #[allow(clippy::cast_possible_truncation, reason = "bounded metadata float")]
        GgufValue::F64(v) if v.is_finite() => Some(*v as f32),
        _ => None,
    }
}

fn kv_bool<R: Read + Seek>(gguf: &GgufFile<R>, key: &str) -> Option<bool> {
    match gguf.meta(key)? {
        GgufValue::Bool(v) => Some(*v),
        _ => None,
    }
}

fn kv_str<'a, R: Read + Seek>(gguf: &'a GgufFile<R>, key: &str) -> Option<&'a str> {
    gguf.meta_str(key)
}

fn kv_u32_array<R: Read + Seek>(gguf: &GgufFile<R>, key: &str) -> Option<Vec<u32>> {
    match gguf.meta(key)? {
        GgufValue::Array(GgufArray::U32(v)) => Some(v.clone()),
        GgufValue::Array(GgufArray::I32(v)) => v.iter().map(|&x| u32::try_from(x).ok()).collect(),
        GgufValue::Array(GgufArray::U64(v)) => v.iter().map(|&x| u32::try_from(x).ok()).collect(),
        GgufValue::Array(GgufArray::I64(v)) => v.iter().map(|&x| u32::try_from(x).ok()).collect(),
        _ => None,
    }
}

/// KV cache storage precision for `Nanbeige` target engines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NanbeigeKvQuant {
    /// Lossless IEEE-754 FP16 KV cache (`2 bytes/elem`; `176 KiB/tok` on Nanbeige4.3-3B).
    #[default]
    F16,
    /// Symmetric blockwise 8-bit `Q8_0` KV cache (`34 bytes / 32 elems`; `93.5 KiB/tok`
    /// on Nanbeige4.3-3B — `1.88x` smaller KV footprint).
    Q8_0,
}

impl NanbeigeKvQuant {
    /// Parse a CLI `--kv-quant` value (`f16` or `q8_0`).
    ///
    /// # Errors
    /// Returns a human-readable error for any unrecognized token.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Ok(Self::F16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            other => Err(format!(
                "invalid --kv-quant {other:?} (expected f16 or q8_0)"
            )),
        }
    }

    /// Stable wire/CLI name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }

    /// Byte size of one `(layer, pos)` K or V row of `kv_width` elements.
    #[must_use]
    pub const fn row_bytes(self, kv_width: usize) -> Option<usize> {
        match self {
            Self::F16 => kv_width.checked_mul(2),
            Self::Q8_0 => {
                if !kv_width.is_multiple_of(32) {
                    return None;
                }
                (kv_width / 32).checked_mul(34)
            }
        }
    }
}

/// Optional recommended sampling defaults embedded in the GGUF header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanbeigeSamplingDefaults {
    /// `general.sampling.temp` (default `0.6`).
    pub temperature: f32,
    /// `general.sampling.top_p` (default `0.95`).
    pub top_p: f32,
    /// `general.sampling.top_k` (default `20`).
    pub top_k: usize,
}

impl Default for NanbeigeSamplingDefaults {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
        }
    }
}

/// Validated architecture configuration for a **`nanbeige`** parameter-free
/// Looped Transformer GGUF.
#[derive(Clone, Debug, PartialEq)]
pub struct NanbeigeConfig {
    /// Physical transformer blocks stored in the GGUF (`22` for Nanbeige4.3-3B).
    pub n_layers: usize,
    /// Parameter-free vertical loop repetitions (`2` for Nanbeige4.3-3B).
    pub num_loops: usize,
    /// When `false` (default), applies `output_norm.weight` at the end of every
    /// loop pass before entering the next loop pass, in addition to the final
    /// norm before `lm_head`. When `true`, applies `output_norm.weight` only
    /// once after the last loop.
    pub skip_loop_final_norm: bool,
    /// Model width `hidden_size` (`3072`).
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate width (`10752`).
    pub ffn_size: usize,
    /// Query attention heads (`48`).
    pub n_heads: usize,
    /// Key/value GQA heads (`8`).
    pub n_kv_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// Rotary embedding dimension (`128`; must equal `head_dim`).
    pub rope_dim: usize,
    /// RoPE base frequency (`120_000_000.0`).
    pub rope_theta: f32,
    /// RMSNorm epsilon (`1e-5`).
    pub rms_norm_eps: f32,
    /// Vocabulary size (`166_144`).
    pub vocab_size: usize,
    /// Trained maximum context length (`524_288`).
    pub max_context_length: usize,
    /// Whether `output.weight` is absent and shares `token_embd.weight`.
    pub tie_word_embeddings: bool,
    /// Model display name from `general.name` (or `"nanbeige"`).
    pub model_name: String,
    /// Sampling defaults embedded in GGUF metadata.
    pub sampling: NanbeigeSamplingDefaults,
}

impl NanbeigeConfig {
    /// Parse and validate a `nanbeige` configuration from an opened [`GgufFile`].
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if `general.architecture != "nanbeige"` or
    /// any dimension, loop count, head ratio, or hyperparameter is invalid.
    pub fn from_gguf<R: Read + Seek>(gguf: &GgufFile<R>) -> Result<Self, Refusal> {
        let arch = kv_str(gguf, "general.architecture")
            .ok_or_else(|| bad("missing general.architecture"))?;
        if arch != "nanbeige" {
            return Err(bad(format!(
                "expected general.architecture=\"nanbeige\", got \"{arch}\""
            )));
        }

        let n_layers = kv_usize(gguf, "nanbeige.block_count")
            .ok_or_else(|| bad("missing nanbeige.block_count"))?;
        let num_loops = kv_usize(gguf, "nanbeige.num_loops").unwrap_or(1);
        let skip_loop_final_norm = kv_bool(gguf, "nanbeige.skip_loop_final_norm").unwrap_or(false);
        let hidden_size = kv_usize(gguf, "nanbeige.embedding_length")
            .ok_or_else(|| bad("missing nanbeige.embedding_length"))?;
        let ffn_size = kv_usize(gguf, "nanbeige.feed_forward_length")
            .ok_or_else(|| bad("missing nanbeige.feed_forward_length"))?;
        let n_heads = kv_usize(gguf, "nanbeige.attention.head_count")
            .ok_or_else(|| bad("missing nanbeige.attention.head_count"))?;
        let n_kv_heads = kv_usize(gguf, "nanbeige.attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = kv_usize(gguf, "nanbeige.attention.key_length").unwrap_or_else(|| {
            if n_heads > 0 {
                hidden_size / n_heads
            } else {
                0
            }
        });
        let value_dim = kv_usize(gguf, "nanbeige.attention.value_length").unwrap_or(head_dim);
        if value_dim != head_dim {
            return Err(bad(format!(
                "key_length ({head_dim}) != value_length ({value_dim}) is unsupported"
            )));
        }
        let rope_dim = kv_usize(gguf, "nanbeige.rope.dimension_count").unwrap_or(head_dim);
        let rope_theta = kv_f32(gguf, "nanbeige.rope.freq_base").unwrap_or(10_000.0);
        let rms_norm_eps =
            kv_f32(gguf, "nanbeige.attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let max_context_length = kv_usize(gguf, "nanbeige.context_length").unwrap_or(4096);

        let embd_tensor = gguf.tensor("token_embd.weight").map_err(Refusal::from)?;
        let (embd_rows, embd_cols) = embd_tensor.matrix();
        let vocab_from_tensor = usize::try_from(embd_rows).map_err(|_| Refusal::Size)?;
        let hidden_from_tensor = usize::try_from(embd_cols).map_err(|_| Refusal::Size)?;
        if hidden_from_tensor != hidden_size {
            return Err(bad(format!(
                "token_embd.weight cols ({hidden_from_tensor}) != embedding_length ({hidden_size})"
            )));
        }
        let vocab_size = kv_usize(gguf, "nanbeige.vocab_size").unwrap_or(vocab_from_tensor);
        if vocab_size != vocab_from_tensor {
            return Err(bad(format!(
                "nanbeige.vocab_size ({vocab_size}) != token_embd.weight rows ({vocab_from_tensor})"
            )));
        }
        let tie_word_embeddings = gguf.tensor("output.weight").is_err();

        let model_name = kv_str(gguf, "general.name")
            .unwrap_or("nanbeige")
            .to_owned();
        let mut sampling = NanbeigeSamplingDefaults::default();
        if let Some(t) = kv_f32(gguf, "general.sampling.temp")
            && (0.0..=5.0).contains(&t)
        {
            sampling.temperature = t;
        }
        if let Some(p) = kv_f32(gguf, "general.sampling.top_p")
            && p > 0.0
            && p <= 1.0
        {
            sampling.top_p = p;
        }
        if let Some(k) = kv_usize(gguf, "general.sampling.top_k") {
            sampling.top_k = k;
        }

        let cfg = Self {
            n_layers,
            num_loops,
            skip_loop_final_norm,
            hidden_size,
            ffn_size,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_theta,
            rms_norm_eps,
            vocab_size,
            max_context_length,
            tie_word_embeddings,
            model_name,
            sampling,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate all structural invariants and overflow bounds.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] on any out-of-range or inconsistent dimension.
    pub fn validate(&self) -> Result<(), Refusal> {
        if self.n_layers == 0 || self.n_layers > MAX_LOGICAL_LAYERS {
            return Err(bad(format!("invalid block_count {}", self.n_layers)));
        }
        if self.num_loops == 0 || self.num_loops > MAX_NUM_LOOPS {
            return Err(bad(format!(
                "invalid num_loops {} (expected 1..={MAX_NUM_LOOPS})",
                self.num_loops
            )));
        }
        let total = self
            .n_layers
            .checked_mul(self.num_loops)
            .ok_or_else(|| bad("total logical layers overflow"))?;
        if total > MAX_LOGICAL_LAYERS {
            return Err(bad(format!(
                "total logical layers {total} exceeds maximum {MAX_LOGICAL_LAYERS}"
            )));
        }
        if self.hidden_size == 0 || self.hidden_size > MAX_HIDDEN_SIZE {
            return Err(bad(format!("invalid hidden_size {}", self.hidden_size)));
        }
        if self.ffn_size == 0 || self.ffn_size > MAX_HIDDEN_SIZE.saturating_mul(8) {
            return Err(bad(format!("invalid ffn_size {}", self.ffn_size)));
        }
        if self.n_heads == 0
            || self.n_kv_heads == 0
            || !self.n_heads.is_multiple_of(self.n_kv_heads)
        {
            return Err(bad(format!(
                "invalid GQA head ratio n_heads={} n_kv_heads={}",
                self.n_heads, self.n_kv_heads
            )));
        }
        if self.head_dim != 128 {
            return Err(bad(format!(
                "unsupported head_dim {} (expected 128)",
                self.head_dim
            )));
        }
        if self.rope_dim != self.head_dim {
            return Err(bad(format!(
                "rope_dim ({}) != head_dim ({}) is unsupported",
                self.rope_dim, self.head_dim
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(bad(format!("invalid rope_theta {}", self.rope_theta)));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(bad(format!("invalid rms_norm_eps {}", self.rms_norm_eps)));
        }
        if self.vocab_size == 0 || self.vocab_size > 1_048_576 {
            return Err(bad(format!("invalid vocab_size {}", self.vocab_size)));
        }
        if self.max_context_length == 0 {
            return Err(bad("context_length must be non-zero"));
        }
        // Check Q and KV projection widths do not overflow.
        let _ = self
            .n_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| bad("q_width overflow"))?;
        let _ = self
            .n_kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| bad("kv_width overflow"))?;
        Ok(())
    }

    /// Total logical layers (`n_layers * num_loops`), equal to KV cache layer count.
    #[must_use]
    pub const fn total_layers(&self) -> usize {
        self.n_layers * self.num_loops
    }

    /// Total query projection output width (`n_heads * head_dim`).
    #[must_use]
    pub const fn q_width(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Total key/value projection output width (`n_kv_heads * head_dim`).
    #[must_use]
    pub const fn kv_width(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// GQA queries per KV head (`n_heads / n_kv_heads`).
    #[must_use]
    pub const fn gqa_group(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    /// Whether `output_norm` runs after logical layer `il` (`0..total_layers()`),
    /// strictly before entering the next loop pass.
    #[must_use]
    pub const fn has_inter_loop_norm(&self, il: usize) -> bool {
        self.num_loops > 1
            && !self.skip_loop_final_norm
            && (il + 1).is_multiple_of(self.n_layers)
            && (il + 1) < self.total_layers()
    }

    /// Checked FP16 KV cache byte footprint (both K and V across all
    /// `total_layers()`) for `ctx_len` positions.
    #[must_use]
    pub fn kv_cache_bytes(&self, ctx_len: usize) -> Option<usize> {
        self.kv_cache_bytes_for(ctx_len, NanbeigeKvQuant::F16)
    }

    /// Checked KV cache byte footprint (both K and V across all
    /// `total_layers()`) for `ctx_len` positions in storage format `kv_quant`.
    #[must_use]
    pub fn kv_cache_bytes_for(&self, ctx_len: usize, kv_quant: NanbeigeKvQuant) -> Option<usize> {
        let row_bytes = kv_quant.row_bytes(self.kv_width())?;
        self.total_layers()
            .checked_mul(ctx_len)?
            .checked_mul(row_bytes)?
            .checked_mul(2) // K + V
    }
}

/// Validated architecture configuration for an official **`DFlash2`** GGUF
/// speculative drafter (`general.architecture == "dflash"`).
#[derive(Clone, Debug, PartialEq)]
pub struct DFlash2GgufConfig {
    /// Number of bidirectional draft layers (`5` for Nanbeige4.3-3B-Dflash2).
    pub n_layers: usize,
    /// Hidden dimension (`3072`, must match target).
    pub hidden_size: usize,
    /// SwiGLU FFN intermediate width (`10752`).
    pub ffn_size: usize,
    /// Query heads (`48`).
    pub n_heads: usize,
    /// KV heads (`8`).
    pub n_kv_heads: usize,
    /// Per-head width (`128`).
    pub head_dim: usize,
    /// RoPE base frequency (`120_000_000.0`).
    pub rope_theta: f32,
    /// RMSNorm epsilon (`1e-5`).
    pub rms_norm_eps: f32,
    /// Block size including anchor (`8`, yielding `7` drafted tokens).
    pub block_size: usize,
    /// Dynamic conv kernel taps (`2`).
    pub conv_kernel_size: usize,
    /// Channels sharing each dynamic conv weight (`16`).
    pub conv_group_size: usize,
    /// Low-rank candidate selector rank (`256`).
    pub selector_rank: usize,
    /// Top-K unary candidates scored by the selector per draft slot (`16`).
    pub selector_top_k: usize,
    /// Target logical layer indices whose `inpL` states are tapped (`[2, 11, 23, 33, 41]`).
    pub target_layers: Vec<usize>,
    /// Mask token ID (`166143`).
    pub mask_token_id: u32,
    /// Optional logit scale (`0.0` disables).
    pub logit_scale: f32,
    /// Optional final logit softcap (`0.0` disables).
    pub final_logit_softcapping: f32,
    /// Whether softcap applies after selector pairwise correction.
    pub softcap_after_correction: bool,
}

impl DFlash2GgufConfig {
    /// Parse and validate a `dflash` (DFlash2) GGUF header.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if `general.architecture != "dflash"` or
    /// required DFlash2 metadata / tensors are missing or inconsistent.
    pub fn from_gguf<R: Read + Seek>(gguf: &GgufFile<R>) -> Result<Self, Refusal> {
        let arch = kv_str(gguf, "general.architecture")
            .ok_or_else(|| bad_dflash("missing general.architecture"))?;
        if arch != "dflash" {
            return Err(bad_dflash(format!(
                "expected general.architecture=\"dflash\", got \"{arch}\""
            )));
        }
        // Distinguish DFlash2 (selector_hidden.weight) from legacy DSpark / DFlash1.
        if gguf.tensor("selector_hidden.weight").is_err() {
            return Err(bad_dflash(
                "GGUF is not a DFlash2 drafter (missing selector_hidden.weight)",
            ));
        }
        let n_layers = kv_usize(gguf, "dflash.block_count")
            .ok_or_else(|| bad_dflash("missing dflash.block_count"))?;
        let hidden_size = kv_usize(gguf, "dflash.embedding_length")
            .ok_or_else(|| bad_dflash("missing dflash.embedding_length"))?;
        let ffn_size = kv_usize(gguf, "dflash.feed_forward_length")
            .ok_or_else(|| bad_dflash("missing dflash.feed_forward_length"))?;
        let n_heads = kv_usize(gguf, "dflash.attention.head_count")
            .ok_or_else(|| bad_dflash("missing dflash.attention.head_count"))?;
        let n_kv_heads = kv_usize(gguf, "dflash.attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = kv_usize(gguf, "dflash.attention.key_length").unwrap_or_else(|| {
            if n_heads > 0 {
                hidden_size / n_heads
            } else {
                0
            }
        });
        let value_dim = kv_usize(gguf, "dflash.attention.value_length").unwrap_or(head_dim);
        if value_dim != head_dim {
            return Err(bad_dflash(format!(
                "dflash key_length ({head_dim}) != value_length ({value_dim})"
            )));
        }
        let rope_theta = kv_f32(gguf, "dflash.rope.freq_base").unwrap_or(10_000.0);
        let rms_norm_eps = kv_f32(gguf, "dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let block_size = kv_usize(gguf, "dflash.block_size")
            .ok_or_else(|| bad_dflash("missing dflash.block_size"))?;
        let conv_kernel_size = kv_usize(gguf, "dflash.conv_kernel_size")
            .ok_or_else(|| bad_dflash("missing dflash.conv_kernel_size"))?;
        let conv_group_size = kv_usize(gguf, "dflash.conv_group_size")
            .ok_or_else(|| bad_dflash("missing dflash.conv_group_size"))?;
        let selector_rank = kv_usize(gguf, "dflash.selector_rank")
            .ok_or_else(|| bad_dflash("missing dflash.selector_rank"))?;
        let selector_top_k = kv_usize(gguf, "dflash.selector_top_k")
            .ok_or_else(|| bad_dflash("missing dflash.selector_top_k"))?;
        let target_layers_u32 = kv_u32_array(gguf, "dflash.target_layers")
            .ok_or_else(|| bad_dflash("missing dflash.target_layers"))?;
        let target_layers: Vec<usize> = target_layers_u32
            .into_iter()
            .map(|v| usize::try_from(v).map_err(|_| Refusal::Size))
            .collect::<Result<_, _>>()?;
        let mask_token_id = kv_u32(gguf, "tokenizer.ggml.mask_token_id")
            .ok_or_else(|| bad_dflash("missing tokenizer.ggml.mask_token_id"))?;
        let logit_scale = kv_f32(gguf, "dflash.logit_scale").unwrap_or(0.0);
        let final_logit_softcapping = kv_f32(gguf, "dflash.final_logit_softcapping").unwrap_or(0.0);
        let softcap_after_correction =
            kv_bool(gguf, "dflash.selector_softcap_after_correction").unwrap_or(false);

        let cfg = Self {
            n_layers,
            hidden_size,
            ffn_size,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_theta,
            rms_norm_eps,
            block_size,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            target_layers,
            mask_token_id,
            logit_scale,
            final_logit_softcapping,
            softcap_after_correction,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate DFlash2 self-consistency.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if any dimension or parameter is unsupported.
    pub fn validate(&self) -> Result<(), Refusal> {
        if self.n_layers == 0 || self.n_layers > 64 {
            return Err(bad_dflash(format!("invalid block_count {}", self.n_layers)));
        }
        if self.hidden_size == 0 || self.hidden_size > MAX_HIDDEN_SIZE {
            return Err(bad_dflash(format!(
                "invalid hidden_size {}",
                self.hidden_size
            )));
        }
        if self.ffn_size == 0 || self.ffn_size > MAX_HIDDEN_SIZE.saturating_mul(8) {
            return Err(bad_dflash(format!("invalid ffn_size {}", self.ffn_size)));
        }
        if self.n_heads == 0
            || self.n_kv_heads == 0
            || !self.n_heads.is_multiple_of(self.n_kv_heads)
        {
            return Err(bad_dflash(format!(
                "invalid GQA head ratio n_heads={} n_kv_heads={}",
                self.n_heads, self.n_kv_heads
            )));
        }
        if self.head_dim != 128 {
            return Err(bad_dflash(format!(
                "unsupported head_dim {} (expected 128)",
                self.head_dim
            )));
        }
        if self.block_size < 2 || self.block_size > MAX_DFLASH_BLOCK_SIZE {
            return Err(bad_dflash(format!(
                "invalid block_size {} (expected 2..={MAX_DFLASH_BLOCK_SIZE})",
                self.block_size
            )));
        }
        if self.conv_kernel_size != 2 {
            return Err(bad_dflash(format!(
                "unsupported conv_kernel_size {} (expected 2)",
                self.conv_kernel_size
            )));
        }
        if self.conv_group_size == 0 || !self.hidden_size.is_multiple_of(self.conv_group_size) {
            return Err(bad_dflash(format!(
                "hidden_size ({}) not divisible by conv_group_size ({})",
                self.hidden_size, self.conv_group_size
            )));
        }
        if self.selector_rank == 0 || self.selector_rank > 4096 {
            return Err(bad_dflash(format!(
                "invalid selector_rank {}",
                self.selector_rank
            )));
        }
        if self.selector_top_k == 0 || self.selector_top_k > 64 {
            return Err(bad_dflash(format!(
                "invalid selector_top_k {}",
                self.selector_top_k
            )));
        }
        if self.target_layers.is_empty() || self.target_layers.len() > MAX_DFLASH_TAPS {
            return Err(bad_dflash(format!(
                "invalid target_layers len {}",
                self.target_layers.len()
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(bad_dflash(format!(
                "invalid rope_theta {}",
                self.rope_theta
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(bad_dflash(format!(
                "invalid rms_norm_eps {}",
                self.rms_norm_eps
            )));
        }
        Ok(())
    }

    /// Check that this drafter is compatible with `target`.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if hidden width, mask token ID, or target
    /// tap layer indices disagree with `target`.
    pub fn check_compatible(&self, target: &NanbeigeConfig) -> Result<(), Refusal> {
        if self.hidden_size != target.hidden_size {
            return Err(bad_dflash(format!(
                "drafter hidden_size ({}) != target hidden_size ({})",
                self.hidden_size, target.hidden_size
            )));
        }
        if usize::try_from(self.mask_token_id).map_err(|_| Refusal::Size)? >= target.vocab_size {
            return Err(bad_dflash(format!(
                "mask_token_id ({}) >= target vocab_size ({})",
                self.mask_token_id, target.vocab_size
            )));
        }
        let total = target.total_layers();
        for &tap in &self.target_layers {
            if tap >= total {
                return Err(bad_dflash(format!(
                    "target tap layer {tap} >= target total_layers ({total})"
                )));
            }
        }
        Ok(())
    }

    /// Number of dynamic convolution channel groups (`hidden_size / conv_group_size`).
    #[must_use]
    pub const fn conv_groups(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }

    /// Dynamic convolution projection output width (`2 * conv_kernel_size * conv_groups()`).
    #[must_use]
    pub const fn conv_proj_width(&self) -> usize {
        2 * self.conv_kernel_size * self.conv_groups()
    }

    /// Total concatenated feature input width (`target_layers.len() * hidden_size`).
    #[must_use]
    pub fn fc_in_width(&self) -> usize {
        self.target_layers.len().saturating_mul(self.hidden_size)
    }

    /// Query projection width (`n_heads * head_dim`).
    #[must_use]
    pub const fn q_width(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// KV projection width (`n_kv_heads * head_dim`).
    #[must_use]
    pub const fn kv_width(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Maximum draft tokens proposed per block (`block_size - 1`).
    #[must_use]
    pub const fn max_draft_tokens(&self) -> usize {
        self.block_size.saturating_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_rejects_non_128_head_dim_on_target_and_drafter() {
        let mut cfg = NanbeigeConfig {
            model_name: "test".to_owned(),
            n_layers: 22,
            num_loops: 2,
            skip_loop_final_norm: false,
            hidden_size: 3072,
            ffn_size: 10_752,
            n_heads: 48,
            n_kv_heads: 8,
            head_dim: 128,
            rope_dim: 128,
            rope_theta: 120_000_000.0,
            rms_norm_eps: 1e-6,
            vocab_size: 166_144,
            max_context_length: 524_288,
            tie_word_embeddings: false,
            sampling: NanbeigeSamplingDefaults::default(),
        };
        assert!(cfg.validate().is_ok());
        cfg.head_dim = 256;
        cfg.rope_dim = 256;
        assert!(cfg.validate().is_err());

        let mut dcfg = DFlash2GgufConfig {
            n_layers: 5,
            hidden_size: 3072,
            ffn_size: 10_752,
            n_heads: 48,
            n_kv_heads: 8,
            head_dim: 128,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            block_size: 8,
            mask_token_id: 166_102,
            target_layers: vec![1, 9, 17, 25, 33, 41],
            conv_kernel_size: 2,
            conv_group_size: 128,
            selector_rank: 256,
            selector_top_k: 16,
            logit_scale: 0.0,
            final_logit_softcapping: 0.0,
            softcap_after_correction: false,
        };
        assert!(dcfg.validate().is_ok());
        dcfg.head_dim = 256;
        assert!(dcfg.validate().is_err());
    }
}
