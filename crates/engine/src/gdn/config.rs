//! Reusable hybrid Gated DeltaNet + Full-Attention + Sparse-MoE + Native-MTP
//! architecture configuration, parsed fail-closed from any compatible GGUF
//! (`qwen35moe` and future hybrid linear-attention families).
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::doc_markdown,
    clippy::cast_possible_truncation,
    reason = "validated bounded model dimensions (<= MAX_LAYERS, <= MAX_EXPERTS)"
)]

use std::io::{Read, Seek};

use crate::inkling2::weights::GgufFile;

/// Maximum layers supported in a single hybrid model config.
pub const MAX_LAYERS: usize = 128;
/// Maximum routed experts supported by the config validator.
pub const MAX_EXPERTS: usize = 512;
/// Maximum convolution taps supported by the causal depthwise conv1d.
pub const MAX_CONV_KERNEL: usize = 16;

/// Why a hybrid GDN/MoE configuration or GGUF tensor directory was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// Required metadata key was missing or had the wrong type.
    MissingMeta(&'static str),
    /// Unsupported `general.architecture` string.
    UnsupportedArch(String),
    /// A hyperparameter failed its range or divisibility invariant.
    InvalidParam(&'static str, String),
    /// A required tensor was missing from the GGUF directory.
    MissingTensor(String),
    /// A tensor's shape did not match the architecture's dimensions.
    TensorShape {
        /// Tensor name.
        name: String,
        /// Expected dimensions.
        expected: Vec<u64>,
        /// Actual dimensions in the file.
        actual: Vec<u64>,
    },
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingMeta(k) => write!(f, "missing or invalid GGUF metadata key {k}"),
            Self::UnsupportedArch(a) => write!(f, "unsupported hybrid architecture {a:?}"),
            Self::InvalidParam(k, d) => write!(f, "invalid parameter {k}: {d}"),
            Self::MissingTensor(n) => write!(f, "missing required tensor {n}"),
            Self::TensorShape {
                name,
                expected,
                actual,
            } => write!(
                f,
                "tensor {name} shape {actual:?} does not match expected {expected:?}"
            ),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Validated hyperparameters for a hybrid Gated DeltaNet + Full-Attention +
/// Sparse MoE (+ optional native MTP) model (such as `Qwen 3.6 35B-A3B-MTP`).
#[derive(Clone, Debug, PartialEq)]
pub struct HybridMoEConfig {
    /// Architecture name (`qwen35moe`, etc.).
    pub arch: String,
    /// Total trunk layers (excluding MTP `nextn` layers).
    pub trunk_layers: usize,
    /// Number of native Multi-Token Prediction (MTP) layers (`0` or `1`).
    pub mtp_layers: usize,
    /// Maximum context length declared by the checkpoint.
    pub context_length: usize,
    /// Model hidden dimension (`n_embd`).
    pub hidden_size: usize,
    /// Vocabulary size (from `token_embd.weight`).
    pub vocab_size: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,

    // -- Full attention parameters --
    /// Interval of full-attention layers (`(i + 1) % interval == 0`).
    pub full_attention_interval: usize,
    /// Full-attention query head count.
    pub attn_heads: usize,
    /// Full-attention KV head count (GQA).
    pub attn_kv_heads: usize,
    /// Full-attention head dimension (K and V).
    pub attn_head_dim: usize,
    /// Partial RoPE dimensions rotated per head (`<= attn_head_dim`).
    pub rope_dim: usize,
    /// RoPE base frequency (`theta`).
    pub rope_freq_base: f32,

    // -- Gated DeltaNet (linear attention) parameters --
    /// Causal depthwise 1D convolution kernel width (typically 4).
    pub ssm_conv_kernel: usize,
    /// Gated DeltaNet state size (`d_k = d_v`, typically 128).
    pub ssm_state_size: usize,
    /// Number of Q/K groups (`num_k_heads`, typically 16).
    pub ssm_num_k_heads: usize,
    /// Number of value / time-step heads (`num_v_heads`, typically 32).
    pub ssm_num_v_heads: usize,
    /// Inner value dimension (`ssm_num_v_heads * ssm_state_size`).
    pub ssm_inner_size: usize,

    // -- Sparse MoE + Shared Expert parameters --
    /// Number of routed experts per layer (e.g. 256).
    pub expert_count: usize,
    /// Active experts routed per token (e.g. 8).
    pub expert_used_count: usize,
    /// Routed expert FFN intermediate width (e.g. 512).
    pub expert_ffn_dim: usize,
    /// Shared expert FFN intermediate width (`0` if none).
    pub shared_expert_ffn_dim: usize,
}

impl HybridMoEConfig {
    /// Parse and validate a [`HybridMoEConfig`] from an open [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if any required key is missing, out of bounds,
    /// or violates divisibility invariants.
    pub fn from_gguf<R: Read + Seek>(gguf: &GgufFile<R>) -> Result<Self, ConfigError> {
        let arch = gguf
            .meta_str("general.architecture")
            .ok_or(ConfigError::MissingMeta("general.architecture"))?
            .to_owned();
        if arch != "qwen35moe" {
            return Err(ConfigError::UnsupportedArch(arch));
        }

        let u32_key = |suffix: &'static str| -> Result<usize, ConfigError> {
            let full = format!("{arch}.{suffix}");
            gguf.meta_u32(&full)
                .map(|v| v as usize)
                .ok_or(ConfigError::MissingMeta(suffix))
        };
        let f32_key = |suffix: &'static str| -> Result<f32, ConfigError> {
            let full = format!("{arch}.{suffix}");
            gguf.meta_f32(&full).ok_or(ConfigError::MissingMeta(suffix))
        };

        let block_count = u32_key("block_count")?;
        let mtp_layers = gguf
            .meta_u32(&format!("{arch}.nextn_predict_layers"))
            .unwrap_or(0) as usize;
        if mtp_layers > 1 || block_count <= mtp_layers {
            return Err(ConfigError::InvalidParam(
                "nextn_predict_layers",
                format!("block_count={block_count}, mtp_layers={mtp_layers}"),
            ));
        }
        let trunk_layers = block_count - mtp_layers;

        let emb = gguf
            .tensor("token_embd.weight")
            .map_err(|_| ConfigError::MissingTensor("token_embd.weight".to_owned()))?;
        let (vocab_size, emb_cols) = emb.matrix();
        let hidden_size = u32_key("embedding_length")?;
        if emb_cols as usize != hidden_size {
            return Err(ConfigError::InvalidParam(
                "embedding_length",
                format!("meta {hidden_size} != token_embd col {emb_cols}"),
            ));
        }

        let cfg = Self {
            arch: arch.clone(),
            trunk_layers,
            mtp_layers,
            context_length: u32_key("context_length")?,
            hidden_size,
            vocab_size: usize::try_from(vocab_size).map_err(|_| {
                ConfigError::InvalidParam("vocab_size", format!("overflow {vocab_size}"))
            })?,
            rms_norm_eps: f32_key("attention.layer_norm_rms_epsilon")?,
            full_attention_interval: gguf
                .meta_u32("qwen35moe.full_attention_interval")
                .unwrap_or(4) as usize,
            attn_heads: u32_key("attention.head_count")?,
            attn_kv_heads: u32_key("attention.head_count_kv")?,
            attn_head_dim: u32_key("attention.key_length")?,
            rope_dim: u32_key("rope.dimension_count")?,
            rope_freq_base: f32_key("rope.freq_base")?,
            ssm_conv_kernel: u32_key("ssm.conv_kernel")?,
            ssm_state_size: u32_key("ssm.state_size")?,
            ssm_num_k_heads: u32_key("ssm.group_count")?,
            ssm_num_v_heads: u32_key("ssm.time_step_rank")?,
            ssm_inner_size: u32_key("ssm.inner_size")?,
            expert_count: u32_key("expert_count")?,
            expert_used_count: u32_key("expert_used_count")?,
            expert_ffn_dim: u32_key("expert_feed_forward_length")?,
            shared_expert_ffn_dim: gguf
                .meta_u32("qwen35moe.expert_shared_feed_forward_length")
                .unwrap_or(0) as usize,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate all structural invariants fail-closed.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidParam`] on any invalid dimension or bound.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let bad = |k: &'static str, msg: String| Err(ConfigError::InvalidParam(k, msg));
        if self.trunk_layers == 0 || self.trunk_layers + self.mtp_layers > MAX_LAYERS {
            return bad(
                "trunk_layers",
                format!(
                    "{} + {} out of 1..={MAX_LAYERS}",
                    self.trunk_layers, self.mtp_layers
                ),
            );
        }
        if self.hidden_size == 0 || self.vocab_size == 0 || self.context_length == 0 {
            return bad("dimensions", "zero hidden/vocab/context".to_owned());
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return bad("rms_norm_eps", format!("{}", self.rms_norm_eps));
        }
        if self.full_attention_interval == 0 {
            return bad("full_attention_interval", "must be > 0".to_owned());
        }
        if self.attn_heads == 0
            || self.attn_kv_heads == 0
            || !self.attn_heads.is_multiple_of(self.attn_kv_heads)
        {
            return bad(
                "attn_heads",
                format!(
                    "heads {} not divisible by kv {}",
                    self.attn_heads, self.attn_kv_heads
                ),
            );
        }
        if self.attn_head_dim == 0
            || self.rope_dim > self.attn_head_dim
            || !self.rope_dim.is_multiple_of(2)
        {
            return bad(
                "rope_dim",
                format!("rope {} vs head_dim {}", self.rope_dim, self.attn_head_dim),
            );
        }
        if self.ssm_conv_kernel < 2 || self.ssm_conv_kernel > MAX_CONV_KERNEL {
            return bad("ssm_conv_kernel", format!("{}", self.ssm_conv_kernel));
        }
        if self.ssm_state_size == 0
            || self.ssm_num_k_heads == 0
            || self.ssm_num_v_heads == 0
            || !self.ssm_num_v_heads.is_multiple_of(self.ssm_num_k_heads)
        {
            return bad(
                "ssm_heads",
                format!(
                    "nv {} not divisible by nk {}",
                    self.ssm_num_v_heads, self.ssm_num_k_heads
                ),
            );
        }
        if self.ssm_inner_size != self.ssm_num_v_heads.saturating_mul(self.ssm_state_size) {
            return bad(
                "ssm_inner_size",
                format!(
                    "{} != {} * {}",
                    self.ssm_inner_size, self.ssm_num_v_heads, self.ssm_state_size
                ),
            );
        }
        if self.expert_count == 0
            || self.expert_count > MAX_EXPERTS
            || self.expert_used_count == 0
            || self.expert_used_count > self.expert_count
        {
            return bad(
                "experts",
                format!("{} of {}", self.expert_used_count, self.expert_count),
            );
        }
        if self.expert_ffn_dim == 0 {
            return bad("expert_ffn_dim", "must be > 0".to_owned());
        }
        Ok(())
    }

    /// Whether trunk layer `layer` uses Gated DeltaNet linear attention.
    /// Full-attention and MTP layers return `false`.
    #[must_use]
    pub const fn is_recurrent(&self, layer: usize) -> bool {
        layer < self.trunk_layers && !(layer + 1).is_multiple_of(self.full_attention_interval)
    }

    /// Count of Gated DeltaNet recurrent layers in the trunk.
    #[must_use]
    pub fn recurrent_layer_count(&self) -> usize {
        (0..self.trunk_layers)
            .filter(|&i| self.is_recurrent(i))
            .count()
    }

    /// Count of full-attention layers in the trunk (excluding MTP).
    #[must_use]
    pub fn full_attn_layer_count(&self) -> usize {
        self.trunk_layers
            .saturating_sub(self.recurrent_layer_count())
    }

    /// Total convolution channels in each Gated DeltaNet layer (`2*nk*dk + nv*dv`).
    #[must_use]
    pub const fn conv_channels(&self) -> usize {
        2 * self.ssm_num_k_heads * self.ssm_state_size + self.ssm_inner_size
    }

    /// Constant FP32 recurrent + conv state bytes across all Gated DeltaNet
    /// layers (independent of context length!).
    #[must_use]
    pub fn total_recurrent_state_bytes_f32(&self) -> usize {
        let per_layer_ssm = self
            .ssm_num_v_heads
            .saturating_mul(self.ssm_state_size)
            .saturating_mul(self.ssm_state_size)
            .saturating_mul(4);
        let per_layer_conv = self
            .ssm_conv_kernel
            .saturating_sub(1)
            .saturating_mul(self.conv_channels())
            .saturating_mul(4);
        self.recurrent_layer_count()
            .saturating_mul(per_layer_ssm.saturating_add(per_layer_conv))
    }

    /// Full-attention KV cache bytes per token across all trunk full-attention
    /// layers (plus optional MTP KV layer) for a given bytes-per-element rate
    /// (e.g. `2.0` for FP16/BF16, `1.0625` for Q8_0, `0.5625` for Q4_0).
    #[must_use]
    pub fn kv_elements_per_token(&self, include_mtp: bool) -> usize {
        let layers = self.full_attn_layer_count() + if include_mtp { self.mtp_layers } else { 0 };
        layers
            .saturating_mul(2) // K + V
            .saturating_mul(self.attn_kv_heads)
            .saturating_mul(self.attn_head_dim)
    }

    /// Verify that every tensor required by all trunk layers and the optional
    /// MTP layer exists in `gguf` with the exact expected dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::MissingTensor`] or [`ConfigError::TensorShape`].
    #[allow(
        clippy::too_many_lines,
        reason = "one tensor's check after another, in the model's order"
    )]
    pub fn validate_gguf<R: Read + Seek>(&self, gguf: &GgufFile<R>) -> Result<(), ConfigError> {
        let check = |name: String, expected: &[usize]| -> Result<(), ConfigError> {
            let t = gguf
                .tensor(&name)
                .map_err(|_| ConfigError::MissingTensor(name.clone()))?;
            let exp: Vec<u64> = expected.iter().map(|&d| d as u64).collect();
            if t.dims() != exp.as_slice() {
                return Err(ConfigError::TensorShape {
                    name,
                    expected: exp,
                    actual: t.dims().to_vec(),
                });
            }
            Ok(())
        };

        let h = self.hidden_size;
        let q_full = self.attn_heads * self.attn_head_dim * 2;
        let kv_dim = self.attn_kv_heads * self.attn_head_dim;
        let q_dim = self.attn_heads * self.attn_head_dim;
        let conv_c = self.conv_channels();

        check("token_embd.weight".to_owned(), &[h, self.vocab_size])?;
        check("output_norm.weight".to_owned(), &[h])?;
        check("output.weight".to_owned(), &[h, self.vocab_size])?;

        for il in 0..(self.trunk_layers + self.mtp_layers) {
            check(format!("blk.{il}.attn_norm.weight"), &[h])?;
            check(format!("blk.{il}.post_attention_norm.weight"), &[h])?;
            if self.is_recurrent(il) {
                check(format!("blk.{il}.attn_qkv.weight"), &[h, conv_c])?;
                check(
                    format!("blk.{il}.attn_gate.weight"),
                    &[h, self.ssm_inner_size],
                )?;
                check(
                    format!("blk.{il}.ssm_conv1d.weight"),
                    &[self.ssm_conv_kernel, conv_c],
                )?;
                check(format!("blk.{il}.ssm_dt.bias"), &[self.ssm_num_v_heads])?;
                check(format!("blk.{il}.ssm_a"), &[self.ssm_num_v_heads])?;
                check(
                    format!("blk.{il}.ssm_beta.weight"),
                    &[h, self.ssm_num_v_heads],
                )?;
                check(
                    format!("blk.{il}.ssm_alpha.weight"),
                    &[h, self.ssm_num_v_heads],
                )?;
                check(format!("blk.{il}.ssm_norm.weight"), &[self.ssm_state_size])?;
                check(
                    format!("blk.{il}.ssm_out.weight"),
                    &[self.ssm_inner_size, h],
                )?;
            } else {
                check(format!("blk.{il}.attn_q.weight"), &[h, q_full])?;
                check(format!("blk.{il}.attn_k.weight"), &[h, kv_dim])?;
                check(format!("blk.{il}.attn_v.weight"), &[h, kv_dim])?;
                check(format!("blk.{il}.attn_output.weight"), &[q_dim, h])?;
                check(
                    format!("blk.{il}.attn_q_norm.weight"),
                    &[self.attn_head_dim],
                )?;
                check(
                    format!("blk.{il}.attn_k_norm.weight"),
                    &[self.attn_head_dim],
                )?;
            }
            // Routed MoE
            check(
                format!("blk.{il}.ffn_gate_inp.weight"),
                &[h, self.expert_count],
            )?;
            check(
                format!("blk.{il}.ffn_gate_exps.weight"),
                &[h, self.expert_ffn_dim, self.expert_count],
            )?;
            check(
                format!("blk.{il}.ffn_up_exps.weight"),
                &[h, self.expert_ffn_dim, self.expert_count],
            )?;
            check(
                format!("blk.{il}.ffn_down_exps.weight"),
                &[self.expert_ffn_dim, h, self.expert_count],
            )?;
            // Shared expert
            if self.shared_expert_ffn_dim > 0 {
                check(format!("blk.{il}.ffn_gate_inp_shexp.weight"), &[h])?;
                check(
                    format!("blk.{il}.ffn_gate_shexp.weight"),
                    &[h, self.shared_expert_ffn_dim],
                )?;
                check(
                    format!("blk.{il}.ffn_up_shexp.weight"),
                    &[h, self.shared_expert_ffn_dim],
                )?;
                check(
                    format!("blk.{il}.ffn_down_shexp.weight"),
                    &[self.shared_expert_ffn_dim, h],
                )?;
            }
            // Native MTP projections on layer >= trunk_layers
            if il >= self.trunk_layers {
                check(format!("blk.{il}.nextn.eh_proj.weight"), &[2 * h, h])?;
                check(format!("blk.{il}.nextn.enorm.weight"), &[h])?;
                check(format!("blk.{il}.nextn.hnorm.weight"), &[h])?;
                check(format!("blk.{il}.nextn.shared_head_norm.weight"), &[h])?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "unit tests")]

    use super::*;

    #[test]
    fn qwen36_35b_a3b_gguf_header_and_all_753_tensors_validate() {
        let Some(path_buf) =
            std::env::var_os("SLIPSTONE_TEST_QWEN36_GGUF").map(std::path::PathBuf::from)
        else {
            return;
        };
        let path = path_buf.as_path();
        if !path.exists() {
            return;
        }
        let gguf = GgufFile::open(path).unwrap();
        let cfg = HybridMoEConfig::from_gguf(&gguf).unwrap();
        assert_eq!(cfg.trunk_layers, 40);
        assert_eq!(cfg.mtp_layers, 1);
        assert_eq!(cfg.recurrent_layer_count(), 30);
        assert_eq!(cfg.full_attn_layer_count(), 10);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.expert_count, 256);
        assert_eq!(cfg.expert_used_count, 8);
        assert_eq!(cfg.conv_channels(), 8192);
        // 30 GDN layers constant FP32 state = 63.0 MiB + 2.81 MiB conv = 65.81 MiB total.
        assert!(cfg.total_recurrent_state_bytes_f32() < 70 * (1 << 20));
        // 10 full-attn layers * 2 (K+V) * 2 kv_heads * 256 head_dim = 10,240 elems/tok
        assert_eq!(cfg.kv_elements_per_token(false), 10_240);
        // Every single one of the 41 layers' tensors validates fail-closed.
        cfg.validate_gguf(&gguf).unwrap();
    }
}
