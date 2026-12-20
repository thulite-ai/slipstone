//! Fail-closed configuration and sharded safetensors archive loader for
//! **`NemoChonk-Nano-95B-A7B`** (`Mistral 5 Preview` / `mistral_large5`).
//!
//! Opens `params.json`, `consolidated.safetensors.index.json`, and every
//! `consolidated-*.safetensors` shard via [`crate::ffi::sys::open_nofollow_readonly`],
//! validates the `hybrid_layer_pattern` (`72` sublayers -> `40` fused decoder
//! blocks in Nano: `32` GDP, `8` Sparse MQA, `28` Shortcut MoE), indexes all
//! `~60,861` tensors with checked offsets, and provides zero-OOM `pread`
//! (`FileExt::read_at`) reads for host-resident embeddings and on-demand MXFP4
//! routed experts.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::struct_excessive_bools,
    clippy::too_many_lines,
    reason = "Bounded safetensors header parsing and checked byte-range indexing"
)]

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::Read as _;
use std::os::unix::fs::FileExt as _;
use std::path::{Path, PathBuf};

use slipstone_text::go_json::{self, Json};

use crate::ffi::sys;

/// Maximum permitted `params.json` size (1 MiB).
const MAX_PARAMS_BYTES: u64 = 1024 * 1024;

/// Maximum permitted `consolidated.safetensors.index.json` size (32 MiB).
const MAX_INDEX_BYTES: u64 = 32 * 1024 * 1024;

/// Maximum permitted per-shard safetensors header length (16 MiB).
const MAX_SHARD_HEADER_BYTES: usize = 16 * 1024 * 1024;

/// Maximum permitted tensor count per safetensors shard (64k).
const MAX_TENSORS_PER_SHARD: usize = 65_536;

/// Maximum permitted shard count in one checkpoint directory.
const MAX_SHARDS: usize = 64;

/// Tensor storage data type supported by NemoChonk checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorDtype {
    /// IEEE 32-bit float (`F32`).
    F32,
    /// Brain 16-bit float (`BF16`).
    Bf16,
    /// Unsigned 8-bit integer (`U8`, used for packed MXFP4 weights & UE8M0 scales).
    U8,
    /// IEEE 16-bit float (`F16`).
    F16,
}

impl TensorDtype {
    /// Element width in bytes.
    #[must_use]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::U8 => 1,
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(Self::F32),
            "BF16" => Ok(Self::Bf16),
            "U8" => Ok(Self::U8),
            "F16" => Ok(Self::F16),
            other => Err(format!("unsupported safetensors dtype {other:?}")),
        }
    }
}

/// Mixer type for one fused NemoChonk decoder block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerKind {
    /// Gated DeltaProduct (`M` in `hybrid_layer_pattern`).
    Gdp,
    /// NoPE Sparse MQA-1 (`*` in `hybrid_layer_pattern`).
    SparseMqa,
}

/// Feed-forward type for one fused NemoChonk decoder block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    /// Mixer-only block (no trailing FFN sublayer).
    None,
    /// Dense Tanh-Clamped Squared-ReLU MLP (`-`).
    Dense,
    /// Shortcut LatentMoE with MXFP4 routed experts + shared expert (`E`).
    ShortcutMoE,
}

/// Router load-balancing bias application space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterBiasSpace {
    /// `keys = sigmoid(logits) + router_biases` (Nano).
    Score,
    /// `keys = logits + router_biases` (Flash).
    Logit,
}

/// Architectural specification of one fused NemoChonk decoder block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSpec {
    /// Fused decoder block index (`0..40` in Nano).
    pub block_idx: usize,
    /// Raw Mistral sublayer index for the mixer (`layers.{mixer_sublayer}.*`).
    pub mixer_sublayer: usize,
    /// Raw Mistral sublayer index for the FFN/MoE (`layers.{ffn_sublayer}.*`), if any.
    pub ffn_sublayer: Option<usize>,
    /// Mixer kind (`Gdp` or `SparseMqa`).
    pub mixer: MixerKind,
    /// FFN kind (`None`, `Dense`, or `ShortcutMoE`).
    pub ffn: FfnKind,
    /// Whether this `SparseMqa` block owns a DSA Lightning Indexer (`sharing == "full"`).
    pub has_indexer: bool,
    /// Dense-indexed GDP layer ordinal (`0..num_gdp_layers`) if `mixer == MixerKind::Gdp`.
    pub gdp_idx: Option<usize>,
    /// Dense-indexed Sparse MQA layer ordinal (`0..num_attn_layers`) if `mixer == MixerKind::SparseMqa`.
    pub attn_idx: Option<usize>,
    /// Dense-indexed MoE layer ordinal (`0..num_moe_layers`) if `ffn == FfnKind::ShortcutMoE`.
    pub moe_idx: Option<usize>,
}

impl BlockSpec {
    /// Sublayer index under `layers.{idx}.*` holding this block's FFN/MoE weights
    /// in Mistral consolidated checkpoints.
    ///
    /// Dense MLP blocks (`-`) store their weights under `ffn_sublayer`, while
    /// Shortcut MoE blocks (`E`) pack both mixer and MoE tensors under `mixer_sublayer`.
    #[must_use]
    pub const fn ffn_tensor_sublayer(self) -> Option<usize> {
        match self.ffn {
            FfnKind::None => None,
            FfnKind::Dense => self.ffn_sublayer,
            FfnKind::ShortcutMoE => Some(self.mixer_sublayer),
        }
    }
}

/// Validated `NemoChonk` / `Mistral 5 Preview` text model configuration parsed from `params.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkConfig {
    /// Model hidden dimension (`3072` in Nano).
    pub dim: usize,
    /// Raw sublayer count (`72` in Nano).
    pub n_sublayers: usize,
    /// Attention query head count (`16`).
    pub n_heads: usize,
    /// Attention KV head count (`1` MQA).
    pub n_kv_heads: usize,
    /// Attention head dimension (`256`).
    pub head_dim: usize,
    /// Dense MLP intermediate dimension (`12288`).
    pub hidden_dim: usize,
    /// RMSNorm epsilon (`1e-5`).
    pub norm_eps: f32,
    /// Vocabulary size (`262144`).
    pub vocab_size: usize,
    /// Tied input/output embeddings (`false`).
    pub tied_embeddings: bool,
    /// Maximum trained context (`1_048_576`).
    pub max_position_embeddings: usize,
    /// Clamped Squared ReLU tanh clamp scale (`16.0`).
    pub clamp_scale: f32,
    /// Number of parallel Wide Residual streams (`3`).
    pub num_residual_streams: usize,
    /// Maximum Wide Residual per-sublayer forget factor (`0.1`).
    pub wide_residual_max_forget: f32,
    /// GDP query/key head count (`24`).
    pub gdp_n_qk_heads: usize,
    /// GDP value head count (`24`).
    pub gdp_n_v_heads: usize,
    /// GDP query/key head dimension (`128`).
    pub gdp_qk_head_dim: usize,
    /// GDP value head dimension (`64`).
    pub gdp_v_head_dim: usize,
    /// GDP causal conv1d kernel size (`4`).
    pub gdp_conv_kernel: usize,
    /// GDP Householder rank per token (`3`).
    pub gdp_num_householder: usize,
    /// GDP optional log-decay lower bound (`None` in Nano).
    pub gdp_decay_lower_bound: Option<f32>,
    /// DSA top-k selected historical tokens (`2048`).
    pub dsa_topk: usize,
    /// DSA indexer head count (`4`).
    pub dsa_n_heads: usize,
    /// DSA indexer head dimension (`128`).
    pub dsa_head_dim: usize,
    /// DSA indexer LayerNorm epsilon (`1e-6`).
    pub dsa_norm_eps: f32,
    /// Whether the model uses FP8 KV cache for SDSA.
    pub dsa_fp8_kv_cache: bool,
    /// Routed expert count per MoE layer (`512`).
    pub moe_num_experts: usize,
    /// Active routed experts per token (`10`).
    pub moe_top_k: usize,
    /// Routed weight scaling multiplier (`3.16`).
    pub moe_routed_scale: f32,
    /// Latent space dimension for routed experts (`768`).
    pub moe_latent_dim: usize,
    /// Routed expert hidden width (`4096`).
    pub moe_expert_hidden_dim: usize,
    /// Shared expert count (`1`).
    pub moe_num_shared_experts: usize,
    /// Whether routed experts are pre-packed MXFP4 (`true`).
    pub moe_packed_mxfp4: bool,
    /// Whether routed MoE uses Shortcut MoE (`true`).
    pub moe_shortcut_pos1: bool,
    /// Router bias space (`Score` in Nano, `Logit` in Flash).
    pub router_bias_space: RouterBiasSpace,
    /// Whether load-balancing router biases are present (`true`).
    pub use_load_balancing_bias: bool,
    /// Whether MTP head weights are declared (`n_layers >= 1`).
    pub mtp_n_layers: usize,
    /// Trained MTP depth (`3`).
    pub mtp_depth: usize,
    /// Whether MTP block uses MoE (`true`).
    pub mtp_is_moe: bool,
    /// Whether MTP block uses Shortcut MoE (`true`).
    pub mtp_shortcut_moe: bool,
    /// Fused decoder block specs (`40` in Nano).
    pub blocks: Vec<BlockSpec>,
    /// Total GDP linear-attention blocks (`32` in Nano).
    pub num_gdp_layers: usize,
    /// Total Sparse MQA attention blocks (`8` in Nano).
    pub num_attn_layers: usize,
    /// Total Shortcut LatentMoE blocks (`28` in Nano).
    pub num_moe_layers: usize,
}

impl NemoChonkConfig {
    /// Parse and validate `params.json` bytes for a `NemoChonk` / `Mistral 5` model.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error if required fields are missing, inconsistent,
    /// or unsupported (e.g. non-NoPE attention, non-squared-ReLU FFN, or invalid
    /// `hybrid_layer_pattern`).
    pub fn from_params_json(bytes: &[u8]) -> Result<Self, String> {
        let text =
            std::str::from_utf8(bytes).map_err(|e| format!("params.json invalid UTF-8: {e}"))?;
        let root = go_json::parse(text).map_err(|e| format!("params.json parse error: {e}"))?;
        reject_duplicate_keys(&root)?;
        let obj =
            as_object(&root).ok_or_else(|| "params.json root must be a JSON object".to_owned())?;

        let dim = req_usize(obj, "dim")?;
        let n_sublayers = req_usize(obj, "n_layers")?;
        let head_dim = req_usize(obj, "head_dim")?;
        let hidden_dim = req_usize(obj, "hidden_dim")?;
        let n_heads = req_usize(obj, "n_heads")?;
        let n_kv_heads = req_usize(obj, "n_kv_heads")?;
        let norm_eps = req_f32(obj, "norm_eps")?;
        let vocab_size = req_usize(obj, "vocab_size")?;
        let tied_embeddings = opt_bool_strict(obj, "tied_embeddings")?.unwrap_or(false);
        let max_position_embeddings =
            opt_usize_strict(obj, "max_position_embeddings")?.unwrap_or(1_048_576);

        let ffn_type = req_str(obj, "ffn_type")?;
        if ffn_type != "squared_relu" {
            return Err(format!(
                "unsupported ffn_type {ffn_type:?} (expected \"squared_relu\")"
            ));
        }
        let clamp_scale = opt_f32_strict(obj, "squared_relu_tanh_clamp_scale")?.unwrap_or(16.0);
        if !(clamp_scale.is_finite() && clamp_scale > 0.0) {
            return Err(format!(
                "invalid squared_relu_tanh_clamp_scale {clamp_scale}"
            ));
        }

        let nope = req_str(obj, "nope")?;
        if nope != "nope" {
            return Err(format!(
                "unsupported nope mode {nope:?} (expected \"nope\")"
            ));
        }
        if n_kv_heads != 1 {
            return Err(format!(
                "NemoChonk SDSA requires n_kv_heads == 1 (MQA), got {n_kv_heads}"
            ));
        }

        // Wide residual config
        let residual = req_obj(obj, "residual")?;
        let wide = req_obj(residual, "wide_residual")?;
        let num_residual_streams = req_usize(wide, "num_residuals")?;
        if !(1..=8).contains(&num_residual_streams) {
            return Err(format!(
                "unsupported wide_residual.num_residuals={num_residual_streams}"
            ));
        }
        let retention = req_obj(wide, "retention")?;
        let wide_residual_max_forget = req_f32(retention, "max_forget")?;

        // GDP config
        let gdp = req_obj(obj, "gdp")?;
        let gdp_n_qk_heads = req_usize(gdp, "n_qk_heads")?;
        let gdp_n_v_heads = req_usize(gdp, "n_v_heads")?;
        let gdp_qk_head_dim = req_usize(gdp, "qk_head_dim")?;
        let gdp_v_head_dim = req_usize(gdp, "v_head_dim")?;
        let gdp_conv_kernel = req_usize(gdp, "conv_kernel_size")?;
        let gdp_num_householder = req_usize(gdp, "num_householder")?;
        if gdp_n_qk_heads != gdp_n_v_heads {
            return Err(format!(
                "GDP requires n_qk_heads == n_v_heads, got {gdp_n_qk_heads} vs {gdp_n_v_heads}"
            ));
        }
        if !(2..=8).contains(&gdp_conv_kernel) {
            return Err(format!("unsupported gdp_conv_kernel={gdp_conv_kernel}"));
        }
        if gdp_num_householder == 0 || gdp_num_householder > 8 {
            return Err(format!(
                "unsupported gdp_num_householder={gdp_num_householder}"
            ));
        }
        let gdp_decay_lower_bound = match opt_obj_strict(gdp, "decay")? {
            Some(d) => opt_f32_strict(d, "lower_bound")?,
            None => None,
        };

        // DSA config
        let dsa = req_obj(obj, "dsa")?;
        let dsa_topk = req_usize(dsa, "topk")?;
        let dsa_n_heads = req_usize(dsa, "n_heads")?;
        let dsa_head_dim = req_usize(dsa, "head_dim")?;
        let dsa_norm_eps = opt_f32_strict(dsa, "norm_eps")?.unwrap_or(1e-6);
        let dsa_fp8_kv_cache = opt_bool_strict(dsa, "fp8_kv_cache")?.unwrap_or(true);
        let dsa_sharing: Vec<&str> = match opt_str_strict(dsa, "sharing")? {
            Some(s) if !s.is_empty() => s.split(',').collect(),
            _ => Vec::new(),
        };

        // MoE config
        let moe = req_obj(obj, "moe")?;
        let moe_num_experts = req_usize(moe, "num_experts")?;
        let moe_top_k = req_usize(moe, "num_experts_per_tok")?;
        let moe_routed_scale = opt_f32_strict(moe, "routed_scale")?.unwrap_or(1.0);
        let moe_latent_dim = req_usize(moe, "expert_latent_dim")?;
        let moe_expert_hidden_dim = req_usize(moe, "expert_hidden_dim")?;
        let moe_num_shared_experts = opt_usize_strict(moe, "num_shared_experts")?.unwrap_or(1);
        let moe_shortcut_pos1 = opt_bool_strict(moe, "shortcut_moe_pos1")?.unwrap_or(true);
        if !moe_shortcut_pos1 {
            return Err(
                "unsupported moe.shortcut_moe_pos1=false (NemoChonk requires Shortcut MoE)"
                    .to_owned(),
            );
        }
        let use_load_balancing_bias =
            opt_bool_strict(moe, "use_load_balancing_bias")?.unwrap_or(true);
        let router_bias_space = match opt_str_strict(moe, "router_bias_space")?.unwrap_or("score") {
            "score" => RouterBiasSpace::Score,
            "logit" => RouterBiasSpace::Logit,
            other => {
                return Err(format!("unsupported router_bias_space {other:?}"));
            }
        };
        let moe_packed_mxfp4 = match opt_obj_strict(obj, "converted")? {
            Some(c) => opt_bool_strict(c, "PackMxfp4RoutedExperts")?.unwrap_or(false),
            None => false,
        };

        if moe_top_k == 0 || moe_top_k > moe_num_experts {
            return Err(format!(
                "invalid moe top_k={moe_top_k} for num_experts={moe_num_experts}"
            ));
        }
        if dim == 0
            || hidden_dim == 0
            || moe_latent_dim == 0
            || moe_expert_hidden_dim == 0
            || !dim.is_multiple_of(32)
            || !moe_latent_dim.is_multiple_of(32)
            || !moe_expert_hidden_dim.is_multiple_of(32)
            || !hidden_dim.is_multiple_of(32)
        {
            return Err("NemoChonk linear dimensions must be non-zero multiples of 32".to_owned());
        }
        if vocab_size == 0 || vocab_size > 4_194_304 || max_position_embeddings == 0 {
            return Err(format!(
                "invalid vocab_size={vocab_size} or max_position_embeddings={max_position_embeddings}"
            ));
        }
        if tied_embeddings {
            return Err("tied_embeddings=true is not supported for NemoChonk".to_owned());
        }
        if n_heads == 0
            || head_dim == 0
            || !head_dim.is_multiple_of(2)
            || gdp_n_v_heads == 0
            || gdp_qk_head_dim == 0
            || !gdp_qk_head_dim.is_multiple_of(2)
            || gdp_v_head_dim == 0
            || !gdp_v_head_dim.is_multiple_of(2)
            || dsa_n_heads == 0
            || dsa_head_dim == 0
            || !dsa_head_dim.is_multiple_of(2)
            || dsa_topk == 0
            || moe_num_shared_experts == 0
        {
            return Err(
                "NemoChonk head counts, head dimensions (even), dsa_topk, and shared experts must be positive"
                    .to_owned(),
            );
        }
        let floats_valid = norm_eps.is_finite()
            && norm_eps > 0.0
            && dsa_norm_eps.is_finite()
            && dsa_norm_eps > 0.0
            && moe_routed_scale.is_finite()
            && wide_residual_max_forget.is_finite()
            && (0.0..=1.0).contains(&wide_residual_max_forget)
            && gdp_decay_lower_bound.is_none_or(f32::is_finite);
        if !floats_valid {
            return Err("non-finite or out-of-range NemoChonk float hyperparameter".to_owned());
        }
        let checked_dims = [
            n_heads.checked_mul(head_dim),
            gdp_n_qk_heads.checked_mul(gdp_qk_head_dim),
            gdp_n_qk_heads
                .checked_mul(gdp_num_householder)
                .and_then(|v| v.checked_mul(gdp_qk_head_dim)),
            gdp_n_v_heads
                .checked_mul(gdp_num_householder)
                .and_then(|v| v.checked_mul(gdp_v_head_dim)),
            dsa_n_heads.checked_mul(dsa_head_dim),
            moe_expert_hidden_dim.checked_mul(moe_num_shared_experts),
            dim.checked_mul(2),
        ];
        if checked_dims
            .iter()
            .any(|v| v.is_none_or(|n| u32::try_from(n).is_err()))
            || u32::try_from(vocab_size).is_err()
            || u32::try_from(max_position_embeddings).is_err()
        {
            return Err("NemoChonk dimension product overflows u32 GPU kernel bounds".to_owned());
        }

        // MTP config (optional)
        let (mtp_n_layers, mtp_depth, mtp_is_moe, mtp_shortcut_moe) =
            match opt_obj_strict(obj, "mtp")? {
                Some(mtp) => (
                    opt_usize_strict(mtp, "n_layers")?.unwrap_or(0),
                    opt_usize_strict(mtp, "depth")?.unwrap_or(0),
                    opt_bool_strict(mtp, "is_moe")?.unwrap_or(false),
                    opt_bool_strict(mtp, "shortcut_moe")?.unwrap_or(false),
                ),
                None => (0, 0, false, false),
            };
        if mtp_n_layers > 1 || mtp_depth > 8 {
            return Err(format!(
                "unsupported MTP geometry: n_layers={mtp_n_layers}, depth={mtp_depth}"
            ));
        }
        if mtp_n_layers > 0 && (!mtp_is_moe || !mtp_shortcut_moe) {
            return Err(
                "unsupported MTP layout (NemoChonk MTP requires is_moe=true and shortcut_moe=true)"
                    .to_owned(),
            );
        }

        // Parse hybrid_layer_pattern into fused decoder blocks
        let pattern = req_str(obj, "hybrid_layer_pattern")?;
        if pattern.len() != n_sublayers {
            return Err(format!(
                "hybrid_layer_pattern length {} != n_layers {n_sublayers}",
                pattern.len()
            ));
        }
        if !dsa_sharing.is_empty() && dsa_sharing.len() != n_sublayers {
            return Err(format!(
                "dsa.sharing length {} != n_layers {n_sublayers}",
                dsa_sharing.len()
            ));
        }
        for (sub_idx, &entry) in dsa_sharing.iter().enumerate() {
            if !matches!(entry, "full" | "off") {
                return Err(format!(
                    "unsupported dsa.sharing[{sub_idx}]={entry:?} (expected \"full\" or \"off\")"
                ));
            }
        }

        let mut blocks: Vec<BlockSpec> = Vec::new();
        let mut num_gdp_layers = 0_usize;
        let mut num_attn_layers = 0_usize;
        let mut num_moe_layers = 0_usize;

        for (sub_idx, ch) in pattern.chars().enumerate() {
            match ch {
                'M' => {
                    let block_idx = blocks.len();
                    let gdp_idx = num_gdp_layers;
                    num_gdp_layers += 1;
                    blocks.push(BlockSpec {
                        block_idx,
                        mixer_sublayer: sub_idx,
                        ffn_sublayer: None,
                        mixer: MixerKind::Gdp,
                        ffn: FfnKind::None,
                        has_indexer: false,
                        gdp_idx: Some(gdp_idx),
                        attn_idx: None,
                        moe_idx: None,
                    });
                }
                '*' => {
                    let block_idx = blocks.len();
                    let attn_idx = num_attn_layers;
                    num_attn_layers += 1;
                    let has_indexer = if dsa_sharing.is_empty() {
                        true
                    } else {
                        match dsa_sharing[sub_idx] {
                            "full" => true,
                            "off" => false,
                            other => {
                                return Err(format!(
                                    "unsupported dsa.sharing[{sub_idx}]={other:?} (expected \"full\" or \"off\")"
                                ));
                            }
                        }
                    };
                    blocks.push(BlockSpec {
                        block_idx,
                        mixer_sublayer: sub_idx,
                        ffn_sublayer: None,
                        mixer: MixerKind::SparseMqa,
                        ffn: FfnKind::None,
                        has_indexer,
                        gdp_idx: None,
                        attn_idx: Some(attn_idx),
                        moe_idx: None,
                    });
                }
                '-' | 'E' => {
                    let Some(last) = blocks.last_mut() else {
                        return Err(format!(
                            "hybrid_layer_pattern cannot start with FFN symbol {ch:?}"
                        ));
                    };
                    if last.ffn != FfnKind::None {
                        return Err(format!(
                            "consecutive FFN symbols at sublayer {sub_idx} in hybrid_layer_pattern"
                        ));
                    }
                    last.ffn_sublayer = Some(sub_idx);
                    if ch == '-' {
                        last.ffn = FfnKind::Dense;
                    } else {
                        let moe_idx = num_moe_layers;
                        num_moe_layers += 1;
                        last.ffn = FfnKind::ShortcutMoE;
                        last.moe_idx = Some(moe_idx);
                    }
                }
                other => {
                    return Err(format!(
                        "unknown symbol {other:?} at index {sub_idx} of hybrid_layer_pattern"
                    ));
                }
            }
        }

        if blocks.is_empty() {
            return Err("hybrid_layer_pattern produced zero decoder blocks".to_owned());
        }

        let cfg = Self {
            dim,
            n_sublayers,
            n_heads,
            n_kv_heads,
            head_dim,
            hidden_dim,
            norm_eps,
            vocab_size,
            tied_embeddings,
            max_position_embeddings,
            clamp_scale,
            num_residual_streams,
            wide_residual_max_forget,
            gdp_n_qk_heads,
            gdp_n_v_heads,
            gdp_qk_head_dim,
            gdp_v_head_dim,
            gdp_conv_kernel,
            gdp_num_householder,
            gdp_decay_lower_bound,
            dsa_topk,
            dsa_n_heads,
            dsa_head_dim,
            dsa_norm_eps,
            dsa_fp8_kv_cache,
            moe_num_experts,
            moe_top_k,
            moe_routed_scale,
            moe_latent_dim,
            moe_expert_hidden_dim,
            moe_num_shared_experts,
            moe_packed_mxfp4,
            moe_shortcut_pos1,
            router_bias_space,
            use_load_balancing_bias,
            mtp_n_layers,
            mtp_depth,
            mtp_is_moe,
            mtp_shortcut_moe,
            blocks,
            num_gdp_layers,
            num_attn_layers,
            num_moe_layers,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate all structural, kernel-bound, floating-point, checked-sizing,
    /// and block-ordinal invariants of this configuration. Shared by both
    /// `params.json` parsing and in-memory `RefModel::validate()`.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error on any out-of-range dimension, unsupported
    /// head/residual geometry, non-finite float, overflowed derived size, or
    /// mismatched block/layer ordinal.
    pub fn validate(&self) -> Result<(), String> {
        if self.n_kv_heads != 1 {
            return Err(format!(
                "unsupported n_kv_heads={} (expected 1 for NoPE MQA-1)",
                self.n_kv_heads
            ));
        }
        if !(1..=8).contains(&self.num_residual_streams) {
            return Err(format!(
                "unsupported num_residual_streams={} (supported 1..=8)",
                self.num_residual_streams
            ));
        }
        if self.gdp_n_qk_heads == 0 || self.gdp_n_qk_heads != self.gdp_n_v_heads {
            return Err(format!(
                "unsupported GDP head ratio: qk={} vs v={}",
                self.gdp_n_qk_heads, self.gdp_n_v_heads
            ));
        }
        if !(2..=8).contains(&self.gdp_conv_kernel) {
            return Err(format!(
                "unsupported gdp_conv_kernel={}",
                self.gdp_conv_kernel
            ));
        }
        if self.gdp_num_householder == 0 || self.gdp_num_householder > 8 {
            return Err(format!(
                "unsupported gdp_num_householder={}",
                self.gdp_num_householder
            ));
        }
        if !self.moe_shortcut_pos1 {
            return Err(
                "unsupported moe.shortcut_moe_pos1=false (NemoChonk requires Shortcut MoE)"
                    .to_owned(),
            );
        }
        if self.moe_top_k == 0 || self.moe_top_k > self.moe_num_experts || self.moe_top_k > 32 {
            return Err(format!(
                "invalid moe top_k={} for num_experts={}",
                self.moe_top_k, self.moe_num_experts
            ));
        }
        if self.dim == 0
            || self.dim > 65_536
            || self.hidden_dim == 0
            || self.moe_latent_dim == 0
            || self.moe_expert_hidden_dim == 0
            || !self.dim.is_multiple_of(32)
            || !self.moe_latent_dim.is_multiple_of(32)
            || !self.moe_expert_hidden_dim.is_multiple_of(32)
            || !self.hidden_dim.is_multiple_of(32)
        {
            return Err("NemoChonk linear dimensions must be non-zero multiples of 32".to_owned());
        }
        if self.vocab_size == 0 || self.vocab_size > 4_194_304 || self.max_position_embeddings == 0
        {
            return Err(format!(
                "invalid vocab_size={} or max_position_embeddings={}",
                self.vocab_size, self.max_position_embeddings
            ));
        }
        if self.tied_embeddings {
            return Err("tied_embeddings=true is not supported for NemoChonk".to_owned());
        }
        if self.n_heads == 0
            || self.head_dim == 0
            || self.head_dim > 256
            || !self.head_dim.is_multiple_of(2)
            || self.gdp_n_v_heads == 0
            || self.gdp_qk_head_dim == 0
            || self.gdp_qk_head_dim > 256
            || !self.gdp_qk_head_dim.is_multiple_of(2)
            || self.gdp_v_head_dim == 0
            || self.gdp_v_head_dim > 256
            || !self.gdp_v_head_dim.is_multiple_of(2)
            || self.dsa_n_heads == 0
            || self.dsa_head_dim == 0
            || self.dsa_head_dim > 256
            || !self.dsa_head_dim.is_multiple_of(2)
            || self.dsa_topk == 0
            || self.moe_num_shared_experts == 0
        {
            return Err(
                "NemoChonk head counts, head dimensions (even, <= 256), dsa_topk, and shared experts must be valid"
                    .to_owned(),
            );
        }
        let floats_valid = self.norm_eps.is_finite()
            && self.norm_eps > 0.0
            && self.clamp_scale.is_finite()
            && self.clamp_scale > 0.0
            && self.dsa_norm_eps.is_finite()
            && self.dsa_norm_eps > 0.0
            && self.moe_routed_scale.is_finite()
            && self.wide_residual_max_forget.is_finite()
            && (0.0..=1.0).contains(&self.wide_residual_max_forget)
            && self.gdp_decay_lower_bound.is_none_or(f32::is_finite);
        if !floats_valid {
            return Err("non-finite or out-of-range NemoChonk float hyperparameter".to_owned());
        }
        if self.mtp_n_layers > 1 || self.mtp_depth > 8 {
            return Err(format!(
                "unsupported MTP geometry: n_layers={}, depth={}",
                self.mtp_n_layers, self.mtp_depth
            ));
        }
        if self.mtp_n_layers > 0 && (!self.mtp_is_moe || !self.mtp_shortcut_moe) {
            return Err(
                "unsupported MTP layout (NemoChonk MTP requires is_moe=true and shortcut_moe=true)"
                    .to_owned(),
            );
        }

        // Checked u32 GPU kernel bounds and derived sizing products.
        let gdp_q = self.gdp_n_qk_heads.checked_mul(self.gdp_qk_head_dim);
        let gdp_k = gdp_q.and_then(|q| q.checked_mul(self.gdp_num_householder));
        let gdp_o = self.gdp_n_v_heads.checked_mul(self.gdp_v_head_dim);
        let gdp_v = gdp_o.and_then(|o| o.checked_mul(self.gdp_num_householder));
        let conv_dim = gdp_q
            .and_then(|q| gdp_k.and_then(|k| q.checked_add(k)))
            .and_then(|qk| gdp_v.and_then(|v| qk.checked_add(v)));
        let conv_bytes = conv_dim
            .and_then(|cd| (self.gdp_conv_kernel - 1).checked_mul(cd))
            .and_then(|n| n.checked_mul(4));
        let ssm_bytes = gdp_o
            .and_then(|o| o.checked_mul(self.gdp_qk_head_dim))
            .and_then(|n| n.checked_mul(4));
        let exp_w1 = self
            .moe_expert_hidden_dim
            .checked_mul(self.moe_latent_dim / 2);
        let exp_w1s = self
            .moe_expert_hidden_dim
            .checked_mul(self.moe_latent_dim / 32);
        let exp_w2 = self
            .moe_latent_dim
            .checked_mul(self.moe_expert_hidden_dim / 2);
        let exp_w2s = self
            .moe_latent_dim
            .checked_mul(self.moe_expert_hidden_dim / 32);
        let exp_bytes = exp_w1
            .and_then(|a| exp_w1s.and_then(|b| a.checked_add(b)))
            .and_then(|ab| exp_w2.and_then(|c| ab.checked_add(c)))
            .and_then(|abc| exp_w2s.and_then(|d| abc.checked_add(d)));
        if self.dsa_topk > self.max_position_embeddings || self.dsa_topk > 65_536 {
            return Err(format!(
                "unsupported dsa.topk={} (must be <= max_position_embeddings {} and <= 65536)",
                self.dsa_topk, self.max_position_embeddings
            ));
        }
        if self.moe_num_experts > 65_536 {
            return Err(format!(
                "unsupported moe.num_experts={} (max 65536)",
                self.moe_num_experts
            ));
        }
        let checked_u32_dims = [
            Some(self.dim),
            Some(self.hidden_dim),
            Some(self.moe_latent_dim),
            Some(self.moe_expert_hidden_dim),
            Some(self.moe_num_experts),
            Some(self.dsa_topk),
            self.n_heads.checked_mul(self.head_dim),
            gdp_q,
            gdp_k,
            gdp_o,
            gdp_v,
            conv_dim,
            self.gdp_n_v_heads.checked_mul(self.gdp_num_householder),
            self.dsa_n_heads.checked_mul(self.dsa_head_dim),
            self.moe_expert_hidden_dim
                .checked_mul(self.moe_num_shared_experts),
            self.dim.checked_mul(2),
            self.num_residual_streams.checked_mul(self.dim),
        ];
        if checked_u32_dims
            .iter()
            .any(|v| v.is_none_or(|n| u32::try_from(n).is_err() || n.checked_mul(4).is_none()))
            || u32::try_from(self.vocab_size).is_err()
            || self.vocab_size.checked_mul(4).is_none()
            || u32::try_from(self.max_position_embeddings).is_err()
            || self
                .vocab_size
                .checked_mul(self.dim)
                .and_then(|n| n.checked_mul(4))
                .is_none()
            || self
                .hidden_dim
                .checked_mul(self.dim)
                .and_then(|n| n.checked_mul(4))
                .is_none()
            || conv_bytes.is_none()
            || ssm_bytes.is_none()
            || exp_bytes.is_none()
        {
            return Err(
                "NemoChonk dimension product overflows GPU kernel or byte bounds".to_owned(),
            );
        }

        // Validate block list and dense mixer/FFN ordinals.
        if self.blocks.is_empty() {
            return Err("NemoChonk config must contain at least one decoder block".to_owned());
        }
        let mut next_gdp = 0_usize;
        let mut next_attn = 0_usize;
        let mut next_moe = 0_usize;
        for (idx, blk) in self.blocks.iter().enumerate() {
            if blk.block_idx != idx {
                return Err(format!("block[{idx}].block_idx={} != {idx}", blk.block_idx));
            }
            match blk.mixer {
                MixerKind::Gdp => {
                    if blk.gdp_idx != Some(next_gdp) || blk.attn_idx.is_some() || blk.has_indexer {
                        return Err(format!(
                            "block[{idx}] GDP ordinal/indexer mismatch (expected gdp_idx=Some({next_gdp}))"
                        ));
                    }
                    next_gdp += 1;
                }
                MixerKind::SparseMqa => {
                    if blk.attn_idx != Some(next_attn) || blk.gdp_idx.is_some() {
                        return Err(format!(
                            "block[{idx}] SparseMqa ordinal mismatch (expected attn_idx=Some({next_attn}))"
                        ));
                    }
                    next_attn += 1;
                }
            }
            match blk.ffn {
                FfnKind::None | FfnKind::Dense => {
                    if blk.moe_idx.is_some() {
                        return Err(format!(
                            "block[{idx}] non-MoE FFN unexpectedly sets moe_idx"
                        ));
                    }
                }
                FfnKind::ShortcutMoE => {
                    if blk.moe_idx != Some(next_moe) {
                        return Err(format!(
                            "block[{idx}] MoE ordinal mismatch (expected moe_idx=Some({next_moe}))"
                        ));
                    }
                    next_moe += 1;
                }
            }
        }
        if next_gdp != self.num_gdp_layers
            || next_attn != self.num_attn_layers
            || next_moe != self.num_moe_layers
        {
            return Err(format!(
                "layer count mismatch: counted (gdp={next_gdp}, attn={next_attn}, moe={next_moe}) != declared (gdp={}, attn={}, moe={})",
                self.num_gdp_layers, self.num_attn_layers, self.num_moe_layers
            ));
        }
        Ok(())
    }

    /// Bytes per single packed MXFP4 routed expert (`w1 + w1_scale + w2 + w2_scale`).
    #[must_use]
    pub const fn bytes_per_mxfp4_expert(&self) -> usize {
        let w1 = self.moe_expert_hidden_dim * (self.moe_latent_dim / 2);
        let w1_s = self.moe_expert_hidden_dim * (self.moe_latent_dim / 32);
        let w2 = self.moe_latent_dim * (self.moe_expert_hidden_dim / 2);
        let w2_s = self.moe_latent_dim * (self.moe_expert_hidden_dim / 32);
        w1 + w1_s + w2 + w2_s
    }

    /// GDP `q` projection dimension (`n_qk_heads * qk_head_dim`).
    #[must_use]
    pub const fn gdp_q_dim(&self) -> usize {
        self.gdp_n_qk_heads * self.gdp_qk_head_dim
    }

    /// GDP `k` projection dimension (`n_qk_heads * num_householder * qk_head_dim`).
    #[must_use]
    pub const fn gdp_k_dim(&self) -> usize {
        self.gdp_n_qk_heads * self.gdp_num_householder * self.gdp_qk_head_dim
    }

    /// GDP `v` projection dimension (`n_v_heads * num_householder * v_head_dim`).
    #[must_use]
    pub const fn gdp_v_dim(&self) -> usize {
        self.gdp_n_v_heads * self.gdp_num_householder * self.gdp_v_head_dim
    }

    /// GDP output/gate dimension (`n_v_heads * v_head_dim`).
    #[must_use]
    pub const fn gdp_o_dim(&self) -> usize {
        self.gdp_n_v_heads * self.gdp_v_head_dim
    }
}

/// Byte location of one validated tensor inside an open safetensors shard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorLoc {
    /// Index into `NemoChonkArchive::shards`.
    pub shard_idx: usize,
    /// Absolute byte offset from the start of the shard file (`8 + header_len + data_offsets[0]`).
    pub file_offset: u64,
    /// Exact tensor payload length in bytes.
    pub nbytes: usize,
    /// Tensor element data type.
    pub dtype: TensorDtype,
    /// Tensor shape dimensions.
    pub shape: Vec<usize>,
}

/// Open, validated, zero-OOM sharded safetensors archive for a NemoChonk directory.
pub struct NemoChonkArchive {
    /// Model directory path.
    pub dir: PathBuf,
    /// Validated model hyperparameters from `params.json`.
    pub cfg: NemoChonkConfig,
    /// Open `O_NOFOLLOW` read-only file descriptors for each safetensors shard.
    shards: Vec<File>,
    /// Shard filenames parallel to `shards`.
    shard_names: Vec<String>,
    /// Full tensor table indexed by safetensors name.
    tensors: HashMap<String, TensorLoc>,
}

impl fmt::Debug for NemoChonkArchive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NemoChonkArchive")
            .field("dir", &self.dir)
            .field("shards", &self.shard_names)
            .field("tensor_count", &self.tensors.len())
            .finish_non_exhaustive()
    }
}

/// Fast directory probe returning `true` if `path` looks like a NemoChonk /
/// Mistral 5 directory (`params.json` containing `"hybrid_layer_pattern"` and
/// `"gdp"` + `tekken.json`).
#[must_use]
pub fn is_nemochonk_dir(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    let params_path = path.join("params.json");
    if !params_path.is_file() || !path.join("tekken.json").is_file() {
        return false;
    }
    let Ok(bytes) = read_bounded_nofollow(&params_path, MAX_PARAMS_BYTES) else {
        return false;
    };
    NemoChonkConfig::from_params_json(&bytes).is_ok()
}

impl NemoChonkArchive {
    /// Open and validate a NemoChonk checkpoint directory (`params.json`,
    /// `consolidated.safetensors.index.json` or `consolidated.safetensors`, and
    /// all referenced safetensors shard headers).
    ///
    /// # Errors
    ///
    /// Fails closed on symlinks, missing files, malformed JSON, header size
    /// overflow, invalid shard filenames (path traversal), out-of-bounds tensor
    /// byte offsets, or shape/dtype byte-size mismatches.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let params_bytes = read_bounded_nofollow(&dir.join("params.json"), MAX_PARAMS_BYTES)?;
        let cfg = NemoChonkConfig::from_params_json(&params_bytes)?;
        if cfg.num_moe_layers > 0 && !cfg.moe_packed_mxfp4 {
            return Err(
                "unsupported MoE checkpoint (converted.PackMxfp4RoutedExperts must be true)"
                    .to_owned(),
            );
        }

        // Determine shard list from index.json or single consolidated.safetensors
        let index_path = dir.join("consolidated.safetensors.index.json");
        let mut shard_names: Vec<String> = Vec::new();
        if index_path.is_file() {
            let idx_bytes = read_bounded_nofollow(&index_path, MAX_INDEX_BYTES)?;
            let idx_text = std::str::from_utf8(&idx_bytes)
                .map_err(|e| format!("consolidated.safetensors.index.json invalid UTF-8: {e}"))?;
            let idx_json = go_json::parse(idx_text)
                .map_err(|e| format!("consolidated.safetensors.index.json parse error: {e}"))?;
            let weight_map = as_object(&idx_json)
                .and_then(|o| obj_get(o, "weight_map"))
                .and_then(as_object)
                .ok_or_else(|| "index.json missing weight_map object".to_owned())?;
            let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
            for (_, val) in weight_map {
                let fname = as_str(val)
                    .ok_or_else(|| "index.json weight_map value must be a string".to_owned())?;
                validate_safe_filename(fname)?;
                if seen.insert(fname.to_owned()) {
                    shard_names.push(fname.to_owned());
                }
            }
            shard_names.sort();
        } else {
            shard_names.push("consolidated.safetensors".to_owned());
        }

        if shard_names.is_empty() || shard_names.len() > MAX_SHARDS {
            return Err(format!(
                "invalid safetensors shard count: {}",
                shard_names.len()
            ));
        }

        let mut shards: Vec<File> = Vec::with_capacity(shard_names.len());
        let mut tensors: HashMap<String, TensorLoc> = HashMap::new();

        for (shard_idx, fname) in shard_names.iter().enumerate() {
            let shard_path = dir.join(fname);
            let file = sys::open_nofollow_readonly(&shard_path)
                .map_err(|e| format!("open {}: {e}", shard_path.display()))?;
            let file_len = file
                .metadata()
                .map_err(|e| format!("stat {}: {e}", shard_path.display()))?
                .len();
            if file_len < 8 {
                return Err(format!("{fname}: file too short ({file_len} bytes)"));
            }
            let mut hlen_buf = [0_u8; 8];
            file.read_exact_at(&mut hlen_buf, 0)
                .map_err(|e| format!("{fname}: read header length: {e}"))?;
            let hlen_u64 = u64::from_le_bytes(hlen_buf);
            let hlen = usize::try_from(hlen_u64)
                .map_err(|_| format!("{fname}: header length overflow"))?;
            if hlen == 0 || hlen > MAX_SHARD_HEADER_BYTES {
                return Err(format!(
                    "{fname}: header length {hlen} outside 1..={MAX_SHARD_HEADER_BYTES}"
                ));
            }
            let data_base = 8_u64
                .checked_add(hlen_u64)
                .ok_or_else(|| format!("{fname}: data_base overflow"))?;
            if data_base > file_len {
                return Err(format!(
                    "{fname}: header end {data_base} exceeds file length {file_len}"
                ));
            }
            let mut hdr_bytes = vec![0_u8; hlen];
            file.read_exact_at(&mut hdr_bytes, 8)
                .map_err(|e| format!("{fname}: read header JSON: {e}"))?;
            let hdr_text = std::str::from_utf8(&hdr_bytes)
                .map_err(|e| format!("{fname}: header JSON invalid UTF-8: {e}"))?;
            let hdr_json = go_json::parse(hdr_text)
                .map_err(|e| format!("{fname}: header JSON parse error: {e}"))?;
            let hdr_obj = as_object(&hdr_json)
                .ok_or_else(|| format!("{fname}: safetensors header must be a JSON object"))?;
            if hdr_obj.len() > MAX_TENSORS_PER_SHARD {
                return Err(format!(
                    "{fname}: tensor count {} exceeds limit {MAX_TENSORS_PER_SHARD}",
                    hdr_obj.len()
                ));
            }

            for (name, meta) in hdr_obj {
                if name == "__metadata__" {
                    continue;
                }
                let mobj = as_object(meta)
                    .ok_or_else(|| format!("{fname}: tensor {name:?} metadata is not an object"))?;
                let dtype = TensorDtype::parse(req_str(mobj, "dtype")?)?;
                let shape_arr = obj_get(mobj, "shape")
                    .and_then(as_array)
                    .ok_or_else(|| format!("{fname}: tensor {name:?} missing shape array"))?;
                let mut shape = Vec::with_capacity(shape_arr.len());
                let mut elem_count = 1_usize;
                for dim_v in shape_arr {
                    let d = json_to_usize(dim_v)
                        .ok_or_else(|| format!("{fname}: tensor {name:?} invalid dim"))?;
                    elem_count = elem_count
                        .checked_mul(d)
                        .ok_or_else(|| format!("{fname}: tensor {name:?} shape overflow"))?;
                    shape.push(d);
                }
                let expected_bytes = elem_count
                    .checked_mul(dtype.elem_bytes())
                    .ok_or_else(|| format!("{fname}: tensor {name:?} byte length overflow"))?;

                let offs = obj_get(mobj, "data_offsets")
                    .and_then(as_array)
                    .ok_or_else(|| format!("{fname}: tensor {name:?} missing data_offsets"))?;
                if offs.len() != 2 {
                    return Err(format!(
                        "{fname}: tensor {name:?} data_offsets must have 2 elements"
                    ));
                }
                let start = json_to_u64(&offs[0])
                    .ok_or_else(|| format!("{fname}: tensor {name:?} invalid start offset"))?;
                let end = json_to_u64(&offs[1])
                    .ok_or_else(|| format!("{fname}: tensor {name:?} invalid end offset"))?;
                if end < start {
                    return Err(format!(
                        "{fname}: tensor {name:?} inverted offsets {start}..{end}"
                    ));
                }
                let span = usize::try_from(end - start)
                    .map_err(|_| format!("{fname}: tensor {name:?} span overflow"))?;
                if span != expected_bytes {
                    return Err(format!(
                        "{fname}: tensor {name:?} byte span {span} != expected {expected_bytes}"
                    ));
                }
                let abs_start = data_base
                    .checked_add(start)
                    .ok_or_else(|| format!("{fname}: tensor {name:?} abs_start overflow"))?;
                let abs_end = data_base
                    .checked_add(end)
                    .ok_or_else(|| format!("{fname}: tensor {name:?} abs_end overflow"))?;
                if abs_end > file_len {
                    return Err(format!(
                        "{fname}: tensor {name:?} range {abs_start}..{abs_end} exceeds file length {file_len}"
                    ));
                }
                if tensors
                    .insert(
                        name.clone(),
                        TensorLoc {
                            shard_idx,
                            file_offset: abs_start,
                            nbytes: span,
                            dtype,
                            shape,
                        },
                    )
                    .is_some()
                {
                    return Err(format!("duplicate tensor {name:?} across shards"));
                }
            }
            shards.push(file);
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            cfg,
            shards,
            shard_names,
            tensors,
        })
    }

    /// Number of indexed tensors across all shards.
    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Look up one tensor's location metadata.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&TensorLoc> {
        self.tensors.get(name)
    }

    /// Look up a required tensor and verify its dtype and exact shape.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing or its dtype/shape disagree.
    pub fn require(
        &self,
        name: &str,
        expected_dtype: TensorDtype,
        expected_shape: &[usize],
    ) -> Result<&TensorLoc, String> {
        let loc = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name:?}"))?;
        if loc.dtype != expected_dtype {
            return Err(format!(
                "tensor {name:?}: expected dtype {expected_dtype:?}, got {:?}",
                loc.dtype
            ));
        }
        if loc.shape != expected_shape {
            return Err(format!(
                "tensor {name:?}: expected shape {expected_shape:?}, got {:?}",
                loc.shape
            ));
        }
        Ok(loc)
    }

    /// Read a tensor's raw bytes via `pread` (`FileExt::read_exact_at`).
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing or the read fails.
    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let loc = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name:?}"))?;
        let mut buf = vec![0_u8; loc.nbytes];
        self.read_loc_into(loc, &mut buf)?;
        Ok(buf)
    }

    /// Read a validated [`TensorLoc`] directly into `dst` (must match `loc.nbytes`).
    ///
    /// # Errors
    ///
    /// Returns an error on length mismatch or OS `pread` failure.
    pub fn read_loc_into(&self, loc: &TensorLoc, dst: &mut [u8]) -> Result<(), String> {
        if dst.len() != loc.nbytes {
            return Err(format!(
                "read_loc_into length mismatch: dst {} != tensor {}",
                dst.len(),
                loc.nbytes
            ));
        }
        self.shards[loc.shard_idx]
            .read_exact_at(dst, loc.file_offset)
            .map_err(|e| format!("pread shard {}: {e}", self.shard_names[loc.shard_idx]))
    }

    /// Read a byte slice `[byte_off..byte_off + dst.len()]` inside a tensor
    /// (used for zero-VRAM single-row `tok_embeddings.weight` lookups!).
    ///
    /// # Errors
    ///
    /// Returns an error if the sub-range is out of bounds or `pread` fails.
    pub fn read_loc_slice(
        &self,
        loc: &TensorLoc,
        byte_off: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let end = byte_off
            .checked_add(dst.len())
            .ok_or_else(|| "tensor slice offset overflow".to_owned())?;
        if end > loc.nbytes {
            return Err(format!(
                "tensor slice {byte_off}..{end} out of bounds ({})",
                loc.nbytes
            ));
        }
        let abs = loc
            .file_offset
            .checked_add(byte_off as u64)
            .ok_or_else(|| "tensor file offset overflow".to_owned())?;
        self.shards[loc.shard_idx]
            .read_exact_at(dst, abs)
            .map_err(|e| format!("pread slice shard {}: {e}", self.shard_names[loc.shard_idx]))
    }

    /// Read a 1D or small BF16/F32 tensor and convert all elements to `Vec<f32>`.
    ///
    /// # Errors
    ///
    /// Returns an error if missing, unsupported dtype, or I/O failure.
    pub fn read_f32_vec(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>, String> {
        let loc = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name:?}"))?;
        if loc.shape != expected_shape {
            return Err(format!(
                "tensor {name:?}: expected shape {expected_shape:?}, got {:?}",
                loc.shape
            ));
        }
        let raw = self.read_bytes(name)?;
        match loc.dtype {
            TensorDtype::F32 => {
                let mut out = Vec::with_capacity(raw.len() / 4);
                for ch in raw.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(*ch));
                }
                Ok(out)
            }
            TensorDtype::Bf16 => {
                let mut out = Vec::with_capacity(raw.len() / 2);
                for ch in raw.as_chunks::<2>().0 {
                    out.push(super::quant::bf16_to_f32(u16::from_le_bytes(*ch)));
                }
                Ok(out)
            }
            other => Err(format!(
                "tensor {name:?}: expected F32 or BF16, got {other:?}"
            )),
        }
    }

    /// Verify every required text-spine, MXFP4 routed-expert, and optional MTP
    /// tensor name, dtype, and exact shape against this archive's indexed header
    /// (shared canonical manifest for both CUDA and Apple Silicon Metal 4).
    ///
    /// # Errors
    ///
    /// Returns the first missing tensor name, dtype mismatch, or shape mismatch.
    pub fn validate_checkpoint_tensors(&self, load_mtp: bool) -> Result<usize, String> {
        let cfg = &self.cfg;
        let ns = cfg.num_residual_streams;
        let checked = std::cell::Cell::new(0_usize);

        let req_f = |name: &str, expected: &[usize]| -> Result<(), String> {
            let loc = self
                .get(name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            if loc.shape != expected {
                return Err(format!(
                    "{name}: expected shape {expected:?}, got {:?}",
                    loc.shape
                ));
            }
            if !matches!(loc.dtype, TensorDtype::F32 | TensorDtype::Bf16) {
                return Err(format!("{name}: expected F32/BF16, got {:?}", loc.dtype));
            }
            checked.set(checked.get() + 1);
            Ok(())
        };
        let req_lin = |prefix: &str, rows: usize, cols: usize| -> Result<(), String> {
            let _ = self.require(
                &format!("{prefix}.weight"),
                TensorDtype::Bf16,
                &[rows, cols],
            )?;
            checked.set(checked.get() + 1);
            let qsc_name = format!("{prefix}.qscale_weight");
            if self.get(&qsc_name).is_some() {
                if !cols.is_multiple_of(32) {
                    return Err(format!(
                        "{qsc_name}: present on projection whose cols ({cols}) is not divisible by 32"
                    ));
                }
                let _ = self.require(&qsc_name, TensorDtype::F32, &[rows, cols / 32])?;
                checked.set(checked.get() + 1);
            }
            Ok(())
        };
        let req_experts = |prefix: &str| -> Result<(), String> {
            let h = cfg.moe_expert_hidden_dim;
            let l = cfg.moe_latent_dim;
            for e in 0..cfg.moe_num_experts {
                let _ = self.require(
                    &format!("{prefix}.experts.{e}.w1.weight"),
                    TensorDtype::U8,
                    &[h, l / 2],
                )?;
                let _ = self.require(
                    &format!("{prefix}.experts.{e}.w1.weight_scale"),
                    TensorDtype::U8,
                    &[h, l / 32],
                )?;
                let _ = self.require(
                    &format!("{prefix}.experts.{e}.w2.weight"),
                    TensorDtype::U8,
                    &[l, h / 2],
                )?;
                let _ = self.require(
                    &format!("{prefix}.experts.{e}.w2.weight_scale"),
                    TensorDtype::U8,
                    &[l, h / 32],
                )?;
                checked.set(checked.get() + 4);
            }
            Ok(())
        };

        let _ = self.require(
            "tok_embeddings.weight",
            TensorDtype::Bf16,
            &[cfg.vocab_size, cfg.dim],
        )?;
        checked.set(checked.get() + 1);
        req_f("wide_residual_readout.read_logit", &[ns])?;
        req_f("norm.weight", &[cfg.dim])?;
        req_lin("output", cfg.vocab_size, cfg.dim)?;

        let sh_h = cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts;
        for &spec in &cfg.blocks {
            let msub = spec.mixer_sublayer;
            req_f(&format!("layers.{msub}.attention_norm.weight"), &[cfg.dim])?;
            req_f(
                &format!("layers.{msub}.attention_connection.reader.read_logit"),
                &[ns],
            )?;
            req_f(
                &format!("layers.{msub}.attention_connection.writer.write_logit"),
                &[ns],
            )?;
            req_f(
                &format!("layers.{msub}.attention_connection.writer.discount.retention_logit"),
                &[ns],
            )?;
            match spec.mixer {
                MixerKind::Gdp => {
                    req_lin(
                        &format!("layers.{msub}.attention.wq"),
                        cfg.gdp_q_dim(),
                        cfg.dim,
                    )?;
                    req_lin(
                        &format!("layers.{msub}.attention.wk"),
                        cfg.gdp_k_dim(),
                        cfg.dim,
                    )?;
                    req_lin(
                        &format!("layers.{msub}.attention.wv"),
                        cfg.gdp_v_dim(),
                        cfg.dim,
                    )?;
                    req_lin(
                        &format!("layers.{msub}.attention.wo_gate"),
                        cfg.gdp_o_dim(),
                        cfg.dim,
                    )?;
                    req_lin(
                        &format!("layers.{msub}.attention.w_decay"),
                        cfg.gdp_n_v_heads,
                        cfg.dim,
                    )?;
                    req_lin(
                        &format!("layers.{msub}.attention.w_beta"),
                        cfg.gdp_n_v_heads * cfg.gdp_num_householder,
                        cfg.dim,
                    )?;
                    req_lin(
                        &format!("layers.{msub}.attention.wo"),
                        cfg.dim,
                        cfg.gdp_o_dim(),
                    )?;
                    req_f(
                        &format!("layers.{msub}.attention.q_conv1d.weight"),
                        &[cfg.gdp_q_dim(), cfg.gdp_conv_kernel],
                    )?;
                    req_f(
                        &format!("layers.{msub}.attention.k_conv1d.weight"),
                        &[cfg.gdp_k_dim(), cfg.gdp_conv_kernel],
                    )?;
                    req_f(
                        &format!("layers.{msub}.attention.v_conv1d.weight"),
                        &[cfg.gdp_v_dim(), cfg.gdp_conv_kernel],
                    )?;
                    req_f(
                        &format!("layers.{msub}.attention.decay.A_log"),
                        &[cfg.gdp_n_v_heads],
                    )?;
                    req_f(
                        &format!("layers.{msub}.attention.decay.dt_bias"),
                        &[cfg.gdp_n_v_heads],
                    )?;
                    req_f(
                        &format!("layers.{msub}.attention.o_norm.weight"),
                        &[cfg.gdp_o_dim()],
                    )?;
                }
                MixerKind::SparseMqa => {
                    req_lin(
                        &format!("layers.{msub}.attention.wq"),
                        cfg.n_heads * cfg.head_dim,
                        cfg.dim,
                    )?;
                    req_lin(
                        &format!("layers.{msub}.attention.wk"),
                        cfg.head_dim,
                        cfg.dim,
                    )?;
                    req_lin(
                        &format!("layers.{msub}.attention.wv"),
                        cfg.head_dim,
                        cfg.dim,
                    )?;
                    req_lin(
                        &format!("layers.{msub}.attention.wo"),
                        cfg.dim,
                        cfg.n_heads * cfg.head_dim,
                    )?;
                    if spec.has_indexer {
                        req_f(
                            &format!("layers.{msub}.attention.indexer.q_input_norm.weight"),
                            &[cfg.dim],
                        )?;
                        req_f(
                            &format!("layers.{msub}.attention.indexer.q_input_norm.bias"),
                            &[cfg.dim],
                        )?;
                        req_lin(
                            &format!("layers.{msub}.attention.indexer.wq_b"),
                            cfg.dsa_n_heads * cfg.dsa_head_dim,
                            cfg.dim,
                        )?;
                        req_lin(
                            &format!("layers.{msub}.attention.indexer.wk"),
                            cfg.dsa_head_dim,
                            cfg.dim,
                        )?;
                        req_lin(
                            &format!("layers.{msub}.attention.indexer.weights_proj"),
                            cfg.dsa_n_heads,
                            cfg.dim,
                        )?;
                        req_f(
                            &format!("layers.{msub}.attention.indexer.k_norm.weight"),
                            &[cfg.dsa_head_dim],
                        )?;
                        req_f(
                            &format!("layers.{msub}.attention.indexer.k_norm.bias"),
                            &[cfg.dsa_head_dim],
                        )?;
                    }
                }
            }
            match spec.ffn {
                FfnKind::None => {}
                FfnKind::Dense => {
                    let fsub = spec
                        .ffn_tensor_sublayer()
                        .ok_or_else(|| "missing dense ffn sublayer".to_owned())?;
                    req_f(&format!("layers.{fsub}.ffn_norm.weight"), &[cfg.dim])?;
                    req_f(
                        &format!("layers.{fsub}.ffn_connection.reader.read_logit"),
                        &[ns],
                    )?;
                    req_f(
                        &format!("layers.{fsub}.ffn_connection.writer.write_logit"),
                        &[ns],
                    )?;
                    req_f(
                        &format!("layers.{fsub}.ffn_connection.writer.discount.retention_logit"),
                        &[ns],
                    )?;
                    req_lin(
                        &format!("layers.{fsub}.ffn.ffn.w1"),
                        cfg.hidden_dim,
                        cfg.dim,
                    )?;
                    req_lin(
                        &format!("layers.{fsub}.ffn.ffn.w2"),
                        cfg.dim,
                        cfg.hidden_dim,
                    )?;
                }
                FfnKind::ShortcutMoE => {
                    let fsub = spec
                        .ffn_tensor_sublayer()
                        .ok_or_else(|| "missing moe ffn sublayer".to_owned())?;
                    req_f(&format!("layers.{fsub}.ffn_norm.weight"), &[cfg.dim])?;
                    req_f(
                        &format!("layers.{fsub}.ffn_connection.reader.read_logit"),
                        &[ns],
                    )?;
                    req_f(
                        &format!("layers.{fsub}.ffn_connection.writer.write_logit"),
                        &[ns],
                    )?;
                    req_f(
                        &format!("layers.{fsub}.ffn_connection.writer.discount.retention_logit"),
                        &[ns],
                    )?;
                    req_experts(&format!("layers.{fsub}"))?;
                    if cfg.use_load_balancing_bias {
                        req_f(
                            &format!("layers.{fsub}.router_biases"),
                            &[cfg.moe_num_experts],
                        )?;
                    }
                    req_f(
                        &format!("layers.{fsub}.shortcut_moe_reader.read_logit"),
                        &[ns],
                    )?;
                    req_f(
                        &format!("layers.{fsub}.shortcut_moe_pre_norm.weight"),
                        &[cfg.dim],
                    )?;
                    req_lin(&format!("layers.{fsub}.gate"), cfg.moe_num_experts, cfg.dim)?;
                    req_lin(
                        &format!("layers.{fsub}.routed_expert_down_proj"),
                        cfg.moe_latent_dim,
                        cfg.dim,
                    )?;
                    req_f(
                        &format!("layers.{fsub}.routed_expert_norm.weight"),
                        &[cfg.moe_latent_dim],
                    )?;
                    req_lin(
                        &format!("layers.{fsub}.routed_expert_up_proj"),
                        cfg.dim,
                        cfg.moe_latent_dim,
                    )?;
                    req_lin(&format!("layers.{fsub}.shared_experts.w1"), sh_h, cfg.dim)?;
                    req_lin(&format!("layers.{fsub}.shared_experts.w2"), cfg.dim, sh_h)?;
                }
            }
        }
        if load_mtp && cfg.mtp_n_layers > 0 && self.get("mtp_linear.weight").is_some() {
            req_experts("mtp_layers.0")?;
            if cfg.use_load_balancing_bias {
                req_f("mtp_layers.0.router_biases", &[cfg.moe_num_experts])?;
            }
            req_f("mtp_norm_e.weight", &[cfg.dim])?;
            req_f("mtp_norm_h.weight", &[cfg.dim])?;
            req_lin("mtp_linear", cfg.dim, cfg.dim * 2)?;
            req_f("mtp_layers.0.attention_norm.weight", &[cfg.dim])?;
            req_lin(
                "mtp_layers.0.attention.wq",
                cfg.n_heads * cfg.head_dim,
                cfg.dim,
            )?;
            req_lin("mtp_layers.0.attention.wk", cfg.head_dim, cfg.dim)?;
            req_lin("mtp_layers.0.attention.wv", cfg.head_dim, cfg.dim)?;
            req_lin(
                "mtp_layers.0.attention.wo",
                cfg.dim,
                cfg.n_heads * cfg.head_dim,
            )?;
            req_f(
                "mtp_layers.0.attention.indexer.q_input_norm.weight",
                &[cfg.dim],
            )?;
            req_f(
                "mtp_layers.0.attention.indexer.q_input_norm.bias",
                &[cfg.dim],
            )?;
            req_lin(
                "mtp_layers.0.attention.indexer.wq_b",
                cfg.dsa_n_heads * cfg.dsa_head_dim,
                cfg.dim,
            )?;
            req_lin(
                "mtp_layers.0.attention.indexer.wk",
                cfg.dsa_head_dim,
                cfg.dim,
            )?;
            req_lin(
                "mtp_layers.0.attention.indexer.weights_proj",
                cfg.dsa_n_heads,
                cfg.dim,
            )?;
            req_f(
                "mtp_layers.0.attention.indexer.k_norm.weight",
                &[cfg.dsa_head_dim],
            )?;
            req_f(
                "mtp_layers.0.attention.indexer.k_norm.bias",
                &[cfg.dsa_head_dim],
            )?;
            req_f("mtp_layers.0.ffn_norm.weight", &[cfg.dim])?;
            req_f("mtp_layers.0.shortcut_moe_pre_norm.weight", &[cfg.dim])?;
            req_lin("mtp_layers.0.gate", cfg.moe_num_experts, cfg.dim)?;
            req_lin(
                "mtp_layers.0.routed_expert_down_proj",
                cfg.moe_latent_dim,
                cfg.dim,
            )?;
            req_f(
                "mtp_layers.0.routed_expert_norm.weight",
                &[cfg.moe_latent_dim],
            )?;
            req_lin(
                "mtp_layers.0.routed_expert_up_proj",
                cfg.dim,
                cfg.moe_latent_dim,
            )?;
            req_lin("mtp_layers.0.shared_experts.w1", sh_h, cfg.dim)?;
            req_lin("mtp_layers.0.shared_experts.w2", cfg.dim, sh_h)?;
            req_f("mtp_norm.weight", &[cfg.dim])?;
        }
        Ok(checked.get())
    }
}

fn validate_safe_filename(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name == "."
        || name == ".."
    {
        return Err(format!("invalid shard filename {name:?}"));
    }
    Ok(())
}

fn read_bounded_nofollow(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let f =
        sys::open_nofollow_readonly(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let meta = f
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{}: not a regular file", path.display()));
    }
    if meta.len() > max_bytes {
        return Err(format!(
            "{}: size {} exceeds cap {max_bytes}",
            path.display(),
            meta.len()
        ));
    }
    let mut buf = Vec::with_capacity((meta.len().min(max_bytes)) as usize);
    f.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    if (buf.len() as u64) > max_bytes {
        return Err(format!(
            "{}: file grew past cap {max_bytes}",
            path.display()
        ));
    }
    Ok(buf)
}

fn reject_duplicate_keys(v: &Json) -> Result<(), String> {
    match v {
        Json::Object(entries) => {
            let mut seen = std::collections::HashSet::with_capacity(entries.len());
            for (k, val) in entries {
                if !seen.insert(k.as_str()) {
                    return Err(format!("params.json contains duplicate key {k:?}"));
                }
                reject_duplicate_keys(val)?;
            }
            Ok(())
        }
        Json::Array(items) => {
            for item in items {
                reject_duplicate_keys(item)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

pub(crate) fn as_object(v: &Json) -> Option<&[(String, Json)]> {
    match v {
        Json::Object(items) => Some(items.as_slice()),
        _ => None,
    }
}

pub(crate) fn as_array(v: &Json) -> Option<&[Json]> {
    match v {
        Json::Array(items) => Some(items.as_slice()),
        _ => None,
    }
}

pub(crate) fn as_str(v: &Json) -> Option<&str> {
    match v {
        Json::String(s) => Some(s.as_str()),
        _ => None,
    }
}

pub(crate) fn as_bool(v: &Json) -> Option<bool> {
    match v {
        Json::Bool(b) => Some(*b),
        _ => None,
    }
}

pub(crate) fn obj_get<'a>(obj: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
    obj.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn req_obj<'a>(obj: &'a [(String, Json)], key: &str) -> Result<&'a [(String, Json)], String> {
    obj_get(obj, key)
        .and_then(as_object)
        .ok_or_else(|| format!("params.json missing object field {key:?}"))
}

fn req_str<'a>(obj: &'a [(String, Json)], key: &str) -> Result<&'a str, String> {
    obj_get(obj, key)
        .and_then(as_str)
        .ok_or_else(|| format!("params.json missing string field {key:?}"))
}

fn opt_obj_strict<'a>(
    obj: &'a [(String, Json)],
    key: &str,
) -> Result<Option<&'a [(String, Json)]>, String> {
    match obj_get(obj, key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => as_object(v)
            .map(Some)
            .ok_or_else(|| format!("params.json field {key:?} must be an object")),
    }
}

fn opt_str_strict<'a>(obj: &'a [(String, Json)], key: &str) -> Result<Option<&'a str>, String> {
    match obj_get(obj, key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => as_str(v)
            .map(Some)
            .ok_or_else(|| format!("params.json field {key:?} must be a string")),
    }
}

fn opt_bool_strict(obj: &[(String, Json)], key: &str) -> Result<Option<bool>, String> {
    match obj_get(obj, key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => as_bool(v)
            .map(Some)
            .ok_or_else(|| format!("params.json field {key:?} must be a boolean")),
    }
}

pub(crate) fn json_to_u64(v: &Json) -> Option<u64> {
    match v {
        Json::Number(s) => s.parse::<u64>().ok(),
        _ => None,
    }
}

fn json_to_usize(v: &Json) -> Option<usize> {
    json_to_u64(v).and_then(|u| usize::try_from(u).ok())
}

fn req_usize(obj: &[(String, Json)], key: &str) -> Result<usize, String> {
    obj_get(obj, key)
        .and_then(json_to_usize)
        .ok_or_else(|| format!("params.json missing integer field {key:?}"))
}

fn opt_usize_strict(obj: &[(String, Json)], key: &str) -> Result<Option<usize>, String> {
    match obj_get(obj, key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => json_to_usize(v)
            .map(Some)
            .ok_or_else(|| format!("params.json field {key:?} must be a non-negative integer")),
    }
}

fn req_f32(obj: &[(String, Json)], key: &str) -> Result<f32, String> {
    opt_f32_strict(obj, key)?.ok_or_else(|| format!("params.json missing numeric field {key:?}"))
}

fn opt_f32_strict(obj: &[(String, Json)], key: &str) -> Result<Option<f32>, String> {
    match obj_get(obj, key) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Number(s)) => s
            .parse::<f64>()
            .ok()
            .map(|f| Some(f as f32))
            .ok_or_else(|| format!("params.json field {key:?} is not a valid number")),
        Some(_) => Err(format!("params.json field {key:?} must be a number")),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit test assertions")]
mod tests {
    use super::*;

    #[test]
    fn parses_nano_95b_pattern_into_40_fused_blocks() {
        let json = br#"{
            "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
            "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
            "tied_embeddings": false, "max_position_embeddings": 1048576,
            "nope": "nope", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
            "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
            "dsa": {
                "topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6, "fp8_kv_cache": true,
                "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off"
            },
            "moe": {
                "num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16,
                "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768,
                "shortcut_moe_pos1": true, "use_load_balancing_bias": true, "router_bias_space": "score"
            },
            "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true},
            "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
            "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
            "converted": {"PackMxfp4RoutedExperts": true}
        }"#;
        let cfg = NemoChonkConfig::from_params_json(json).unwrap();
        assert_eq!(cfg.blocks.len(), 40);
        assert_eq!(cfg.num_gdp_layers, 32);
        assert_eq!(cfg.num_attn_layers, 8);
        assert_eq!(cfg.num_moe_layers, 28);
        assert_eq!(cfg.bytes_per_mxfp4_expert(), 3_342_336);
        assert_eq!(cfg.blocks[0].mixer, MixerKind::Gdp);
        assert_eq!(cfg.blocks[0].ffn, FfnKind::Dense);
        assert_eq!(cfg.blocks[2].mixer, MixerKind::Gdp);
        assert_eq!(cfg.blocks[2].ffn, FfnKind::None);
        assert_eq!(cfg.blocks[3].mixer, MixerKind::SparseMqa);
        assert_eq!(cfg.blocks[3].ffn, FfnKind::ShortcutMoE);
        assert!(cfg.blocks[3].has_indexer);
    }

    #[test]
    fn rejects_out_of_bounds_and_invalid_params_fail_closed() {
        let base = r#"{
            "dim": 3072, "n_layers": 2, "head_dim": 256, "hidden_dim": 12288,
            "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
            "tied_embeddings": false, "max_position_embeddings": 1048576,
            "nope": "nope", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
            "hybrid_layer_pattern": "M-",
            "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6, "fp8_kv_cache": true},
            "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768, "shortcut_moe_pos1": true, "use_load_balancing_bias": true, "router_bias_space": "score"},
            "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true},
            "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
            "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
            "converted": {"PackMxfp4RoutedExperts": true}
        }"#;
        assert!(NemoChonkConfig::from_params_json(base.as_bytes()).is_ok());

        for bad in [
            base.replace("\"dim\": 3072", "\"dim\": 0"),
            base.replace("\"tied_embeddings\": false", "\"tied_embeddings\": true"),
            base.replace("\"num_residuals\": 3", "\"num_residuals\": 9"),
            base.replace("\"max_forget\": 0.1", "\"max_forget\": 1.5"),
            base.replace("\"head_dim\": 256", "\"head_dim\": 255"),
            base.replace(
                "\"n_layers\": 1, \"depth\": 3",
                "\"n_layers\": 2, \"depth\": 3",
            ),
            base.replace("\"routed_scale\": 3.16", "\"routed_scale\": \"3.16\""),
            base.replace(
                "\"shortcut_moe_pos1\": true",
                "\"shortcut_moe_pos1\": false",
            ),
            base.replace("\"dim\": 3072,", "\"dim\": 3072, \"dim\": 3072,"),
            base.replace(
                "\"fp8_kv_cache\": true",
                "\"fp8_kv_cache\": true, \"sharing\": \"bad,off\"",
            ),
            base.replace("\"topk\": 2048", "\"topk\": 4611686018427387904"),
            base.replace(
                "\"hidden_dim\": 12288",
                "\"hidden_dim\": 4611686018427387904",
            ),
            base.replace(
                "\"expert_latent_dim\": 768",
                "\"expert_latent_dim\": 4611686018427387904",
            ),
            base.replace(
                "\"num_experts\": 512",
                "\"num_experts\": 4611686018427387904",
            ),
        ] {
            assert!(
                NemoChonkConfig::from_params_json(bad.as_bytes()).is_err(),
                "expected invalid params.json to be rejected: {bad}"
            );
        }
    }

    #[test]
    #[ignore = "requires SLIPSTONE_TEST_NEMOCHONK_DIR pointing to NemoChonk-Nano-95B-A7B checkpoint"]
    fn real_local_nemochonk_archive_opens_cleanly_if_present() {
        let Some(dir_os) = std::env::var_os("SLIPSTONE_TEST_NEMOCHONK_DIR") else {
            return;
        };
        let dir = Path::new(&dir_os);
        assert!(is_nemochonk_dir(dir));
        let archive = NemoChonkArchive::open(dir).unwrap();
        assert_eq!(archive.cfg.blocks.len(), 40);
        assert_eq!(archive.cfg.num_gdp_layers, 32);
        assert_eq!(archive.cfg.num_attn_layers, 8);
        assert_eq!(archive.cfg.num_moe_layers, 28);
        assert_eq!(archive.tensor_count(), 60_861);
        let validated = archive.validate_checkpoint_tensors(true).unwrap();
        // 60,861 total indexed tensors = 60,585 text/MXFP4/MTP/qscale + 276 vision/multimodal tensors.
        assert_eq!(validated, 60_585);
        assert!(archive.get("tok_embeddings.weight").is_some());
        assert!(archive.get("layers.12.experts.0.w1.weight").is_some());
    }
}
