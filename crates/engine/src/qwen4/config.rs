//! Fail-closed `Qwen4-35B-A3B` (`general.architecture = "qwen4exp"`)
//! configuration parser and validator.
//!
//! Covers all architectural invariants of `qwen4exp`:
//! - 4-stream Hyper-Connections (`hyper_connection.count > 1`, `low_rank > 0`)
//! - 3:1 hybrid Gated DeltaNet (`is_recr`) + Qwen Sparse Attention (QSA)
//! - QSA block-pooled lightning indexer (`compress_ratio`, `indexer_top_k`)
//! - `blk.1` PLE N-gram Engram hash table (`ple.layers`, `ple.layer_multipliers`,
//!   `ple.head_offsets`, `ple.head_vocab_sizes`)
//! - 256-expert top-8 Sparse MoE + 1 shared expert
//! - Optional `blk.40` native MTP layer (`nextn_predict_layers`)
//! - Optional `prism.hadamard.*` (`explicit-post` / `explicit` / `identity`)
//!   for `Thulite 35B-A3B` `TQ1_0` ternary MoE exports.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "bounded validated model hyperparameters"
)]

use crate::Refusal;
use crate::gdn::ptq1::HadamardSignMode;
use crate::inkling2::shape;
use crate::inkling2::weights::{GgufArray, GgufValue};

use super::split::{SplitGguf, meta_uint};

/// Hard ceiling on total layers (trunk + MTP).
pub const MAX_QWEN4_LAYERS: usize = 128;
/// Hard ceiling on Hyper-Connection parallel residual streams.
pub const MAX_HC_STREAMS: usize = 16;
/// Hard ceiling on routed MoE experts.
pub const MAX_MOE_EXPERTS: usize = 512;
/// Hard ceiling on PLE n-gram width (`<= 8`).
pub const MAX_PLE_NGRAM: usize = 8;
/// Hard ceiling on PLE hash heads (`<= 64`).
pub const MAX_PLE_HEADS: usize = 64;

fn bad(detail: impl Into<String>) -> Refusal {
    shape("qwen4 config", detail)
}

/// Validated PLE (Per-Layer Embedding / Engram N-gram hash) hyperparameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4PleConfig {
    /// Layer index applying PLE (e.g. `1`; `qwen4exp` supports a single linear layer).
    pub layer: usize,
    /// Maximum n-gram length (`3` => bigrams + trigrams).
    pub ngram_size: usize,
    /// Hash heads per n-gram order (`8` => `16` total heads).
    pub heads_per_ngram: usize,
    /// Total hash heads `(ngram_size - 1) * heads_per_ngram`.
    pub n_heads: usize,
    /// Embedding dimension per head (`128`; flattened width `n_heads * ple_dim = 2048`).
    pub ple_dim: usize,
    /// Causal dilated depthwise conv1d kernel width (`4`, dilated by `ngram_size`).
    pub conv_kernel: usize,
    /// EOS token ID that resets predecessor n-gram context (`248044`).
    pub eos_token_id: u32,
    /// Stand-in token ID for vision/embedding batches (`248056`, or `eos_token_id`).
    pub image_token_id: u32,
    /// Polynomial hash multipliers (`len == ngram_size`).
    pub layer_multipliers: Vec<u64>,
    /// Table row base offset per head (`len == n_heads`).
    pub head_offsets: Vec<u32>,
    /// Prime bucket modulus per head (`len == n_heads`).
    pub head_vocab_sizes: Vec<u32>,
    /// Minimum table row count required by all `(offset + vocab_size)` ranges.
    pub min_table_rows: usize,
}

impl Qwen4PleConfig {
    /// Compute the `n_heads` table row indices for a token whose n-gram window
    /// ends at `tok` with immediate predecessors `prev_newest_first` (`[t-1, t-2, ...]`).
    ///
    /// Matches `llm_graph_input_qwen4exp_ple::set_input` exactly:
    /// - Any missing predecessor or predecessor equal to `eos_token_id` cuts
    ///   all earlier predecessors to `eos_token_id`.
    /// - The current token being `eos_token_id` does NOT cut its own predecessors.
    pub fn hash_rows(&self, tok: u32, prev_newest_first: &[u32], out: &mut [u32]) {
        debug_assert_eq!(out.len(), self.n_heads);
        let mut ctx = [0_u64; MAX_PLE_NGRAM];
        ctx[0] = u64::from(tok);
        let eos = self.eos_token_id;
        let mut cut = false;
        for s in 1..self.ngram_size {
            let t = if cut {
                None
            } else {
                prev_newest_first.get(s - 1).copied()
            };
            let is_cut = t.is_none_or(|v| v == eos);
            if is_cut {
                cut = true;
            }
            ctx[s] = u64::from(if cut { eos } else { t.unwrap_or(eos) });
        }
        for n in 2..=self.ngram_size {
            let mut mixed = ctx[0].wrapping_mul(self.layer_multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(self.layer_multipliers[j]);
            }
            let base = (n - 2) * self.heads_per_ngram;
            for g in 0..self.heads_per_ngram {
                let h = base + g;
                let modulo = u64::from(self.head_vocab_sizes[h]);
                let row = (mixed % modulo) + u64::from(self.head_offsets[h]);
                out[h] = row as u32;
            }
        }
    }
}

/// Optional `prism.hadamard.*` rotation metadata for `TQ1_0` ternary MoE exports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4HadamardConfig {
    /// Hadamard block size (must be `1024` or `512` when enabled).
    pub block_size: usize,
    /// Sign application convention (`ExplicitPost` for Loyal/Thulite `TQ1_0`).
    pub sign_mode: HadamardSignMode,
    /// Whether routed MoE weights (`ffn_*_exps.weight`) are Hadamard-rotated.
    pub rotated_moe: bool,
}

/// Validated `qwen4exp` model configuration (`Qwen4-35B-A3B` / `Thulite 35B-A3B`).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4Config {
    /// Total blocks declared (`41` = 40 trunk + 1 MTP, or `40` trunk-only).
    pub block_count: usize,
    /// Trunk layers (`40`).
    pub trunk_layers: usize,
    /// Native MTP layers (`0` or `1`).
    pub mtp_layers: usize,
    /// Maximum context length (`1_048_576`).
    pub context_length: usize,
    /// Model hidden dimension (`2048`).
    pub hidden_size: usize,
    /// Vocabulary size (`248_320`).
    pub vocab_size: usize,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f32,

    // -- Hyper-Connections --
    /// Parallel residual streams (`4`, must be `> 1`).
    pub hc_mult: usize,
    /// Low-rank HC gating bottleneck (`256`).
    pub hc_low_rank: usize,

    // -- Hybrid layer schedule --
    /// Per-layer recurrent flag (`true` = GDN, `false` = QSA full attention), `len == block_count`.
    pub is_recurrent: Vec<bool>,

    // -- QSA full attention --
    /// Query heads (`16`).
    pub attn_heads: usize,
    /// KV heads (`2`).
    pub attn_kv_heads: usize,
    /// Per-head dimension (`256`).
    pub attn_head_dim: usize,
    /// Partial IMRoPE rotary dimensions (`64`).
    pub rope_dim: usize,
    /// IMRoPE section split (`[11, 11, 10, 0]`).
    pub rope_sections: [u32; 4],
    /// RoPE base frequency (`10_000_000.0`).
    pub rope_freq_base: f32,

    // -- QSA block-pooled lightning indexer --
    /// Indexer query head count (`4`).
    pub indexer_n_head: usize,
    /// Indexer key/query head dimension (`128`).
    pub indexer_head_size: usize,
    /// Selected token budget (`2048`).
    pub indexer_top_k: usize,
    /// Block pooling ratio (`4`, divides `indexer_top_k`; `0` disables QSA sparsity).
    pub indexer_kpool: usize,
    /// Per-layer compress ratio (`0` for GDN, `4` for QSA), `len == block_count`.
    pub compress_ratios: Vec<usize>,

    // -- Gated DeltaNet (linear attention) --
    /// Causal conv1d kernel width (`4`).
    pub ssm_conv_kernel: usize,
    /// State head dimension (`128`).
    pub ssm_state_size: usize,
    /// Number of Q/K head groups (`16`).
    pub ssm_num_k_heads: usize,
    /// Number of V / time-step heads (`32`).
    pub ssm_num_v_heads: usize,
    /// Inner value width (`4096 == ssm_num_v_heads * ssm_state_size`).
    pub ssm_inner_size: usize,

    // -- Sparse MoE + Shared Expert --
    /// Total routed experts (`256`, or `0` for dense).
    pub expert_count: usize,
    /// Active routed experts per token (`8`).
    pub expert_used_count: usize,
    /// Per-expert FFN intermediate width (`512`).
    pub expert_ffn_dim: usize,
    /// Shared expert FFN intermediate width (`512`, `0` if none).
    pub shared_expert_ffn_dim: usize,
    /// Optional post-normalization expert weight scale (`0.0` or `1.0` = none).
    pub expert_weights_scale: f32,

    // -- PLE Engram N-gram table --
    /// Optional PLE N-gram Engram configuration (`blk.1` in `Qwen4-35B-A3B`).
    pub ple: Option<Qwen4PleConfig>,

    // -- Optional Prism Hadamard metadata (Thulite 35B-A3B TQ1_0) --
    /// Optional Hadamard rotation configuration.
    pub hadamard: Option<Qwen4HadamardConfig>,
}

fn meta_u64_vec(gguf: &SplitGguf, key: &str) -> Result<Vec<u64>, Refusal> {
    let Some(GgufValue::Array(arr)) = gguf.primary().meta(key) else {
        return Err(bad(format!("missing array metadata {key}")));
    };
    match arr {
        GgufArray::U8(v) => Ok(v.iter().map(|&n| u64::from(n)).collect()),
        GgufArray::U16(v) => Ok(v.iter().map(|&n| u64::from(n)).collect()),
        GgufArray::U32(v) => Ok(v.iter().map(|&n| u64::from(n)).collect()),
        GgufArray::U64(v) => Ok(v.clone()),
        GgufArray::I32(v) => v
            .iter()
            .map(|&n| u64::try_from(n).map_err(|_| bad(format!("negative element in {key}"))))
            .collect(),
        GgufArray::I64(v) => v
            .iter()
            .map(|&n| u64::try_from(n).map_err(|_| bad(format!("negative element in {key}"))))
            .collect(),
        _ => Err(bad(format!("non-unsigned array type in {key}"))),
    }
}

fn meta_bool_vec(gguf: &SplitGguf, key: &str) -> Option<Vec<bool>> {
    gguf.primary().meta_bool_array(key).map(<[bool]>::to_vec)
}

impl Qwen4Config {
    /// Parse and fail-closed validate a [`Qwen4Config`] from an opened [`SplitGguf`].
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if `general.architecture != "qwen4exp"` or any
    /// required hyperparameter or structural invariant fails.
    pub fn from_split_gguf(split: &SplitGguf) -> Result<Self, Refusal> {
        let g = split.primary();
        let arch = g
            .meta_str("general.architecture")
            .ok_or_else(|| bad("missing general.architecture"))?;
        if arch != "qwen4exp" {
            return Err(bad(format!("expected architecture qwen4exp, got {arch:?}")));
        }

        let req_usize = |suffix: &str| -> Result<usize, Refusal> {
            let key = format!("qwen4exp.{suffix}");
            let v = meta_uint(g, &key).ok_or_else(|| bad(format!("missing {key}")))?;
            usize::try_from(v).map_err(|_| bad(format!("{key} overflow: {v}")))
        };
        let req_f32 = |suffix: &str| -> Result<f32, Refusal> {
            let key = format!("qwen4exp.{suffix}");
            g.meta_f32(&key)
                .ok_or_else(|| bad(format!("missing f32 {key}")))
        };

        let block_count = req_usize("block_count")?;
        let mtp_layers = meta_uint(g, "qwen4exp.nextn_predict_layers").unwrap_or(0) as usize;
        if mtp_layers > 1 || block_count <= mtp_layers || block_count > MAX_QWEN4_LAYERS {
            return Err(bad(format!(
                "invalid block_count={block_count}, nextn_predict_layers={mtp_layers}"
            )));
        }
        let trunk_layers = block_count - mtp_layers;

        let hidden_size = req_usize("embedding_length")?;
        let emb = split
            .tensor("token_embd.weight")
            .ok_or_else(|| bad("missing token_embd.weight"))?;
        if emb.tensor.dims().len() != 2 || emb.tensor.dims()[0] as usize != hidden_size {
            return Err(bad(format!(
                "token_embd.weight dims {:?} disagree with hidden_size={hidden_size}",
                emb.tensor.dims()
            )));
        }
        let vocab_size = usize::try_from(emb.tensor.dims()[1]).map_err(|_| Refusal::Size)?;

        let hc_mult = req_usize("hyper_connection.count")?;
        let hc_low_rank = req_usize("hyper_connection.low_rank")?;
        if hc_mult <= 1 || hc_mult > MAX_HC_STREAMS || hc_low_rank == 0 {
            return Err(bad(format!(
                "invalid hyper_connection count={hc_mult}, low_rank={hc_low_rank}"
            )));
        }

        let is_recurrent = if let Some(v) = meta_bool_vec(split, "qwen4exp.attention.recurrent_layers") {
            if v.len() != block_count {
                return Err(bad(format!(
                    "attention.recurrent_layers len {} != block_count {block_count}",
                    v.len()
                )));
            }
            v
        } else {
            let interval = meta_uint(g, "qwen4exp.full_attention_interval").unwrap_or(4) as usize;
            if interval == 0 {
                return Err(bad("full_attention_interval must be > 0"));
            }
            (0..block_count)
                .map(|i| i < trunk_layers && !(i + 1).is_multiple_of(interval))
                .collect()
        };

        let rope_sec_raw = meta_u64_vec(split, "qwen4exp.rope.dimension_sections")
            .unwrap_or_else(|_| vec![11, 11, 10, 0]);
        if rope_sec_raw.len() < 4 {
            return Err(bad("rope.dimension_sections needs 4 entries"));
        }
        let rope_sections = [
            rope_sec_raw[0] as u32,
            rope_sec_raw[1] as u32,
            rope_sec_raw[2] as u32,
            rope_sec_raw[3] as u32,
        ];

        let indexer_n_head = req_usize("attention.indexer.head_count")?;
        let indexer_head_size = req_usize("attention.indexer.key_length")?;
        let indexer_top_k = req_usize("attention.indexer.top_k")?;
        if indexer_n_head == 0 || indexer_head_size == 0 || indexer_top_k == 0 {
            return Err(bad("QSA indexer parameters must be non-zero"));
        }

        let compress_ratios: Vec<usize> =
            if let Ok(arr) = meta_u64_vec(split, "qwen4exp.attention.compress_ratios") {
                if arr.len() != block_count {
                    return Err(bad(format!(
                        "attention.compress_ratios len {} != {block_count}",
                        arr.len()
                    )));
                }
                arr.into_iter().map(|v| v as usize).collect()
            } else {
                vec![0; block_count]
            };
        let mut indexer_kpool = 0_usize;
        for &r in &compress_ratios {
            if r == 0 {
                continue;
            }
            if indexer_kpool != 0 && r != indexer_kpool {
                return Err(bad(format!(
                    "QSA layers must share one compress_ratio (got {indexer_kpool} and {r})"
                )));
            }
            indexer_kpool = r;
        }
        if indexer_kpool == 1
            || (indexer_kpool > 0 && !indexer_top_k.is_multiple_of(indexer_kpool))
        {
            return Err(bad(format!(
                "invalid QSA compress_ratio={indexer_kpool} for top_k={indexer_top_k}"
            )));
        }

        let ple = if g.meta("qwen4exp.ple.layers").is_some() {
            let layers = meta_u64_vec(split, "qwen4exp.ple.layers")?;
            if layers.len() != 1 {
                return Err(bad(format!(
                    "qwen4exp.ple.layers must list exactly 1 layer, got {}",
                    layers.len()
                )));
            }
            let layer = layers[0] as usize;
            if layer >= trunk_layers || !is_recurrent[layer] {
                return Err(bad(format!(
                    "PLE layer {layer} must be a valid recurrent trunk layer"
                )));
            }
            let ngram_size = req_usize("ple.ngram_size")?;
            let heads_per_ngram = req_usize("ple.heads_per_ngram")?;
            let conv_kernel = req_usize("ple.conv_kernel")?;
            let ple_dim = req_usize("embedding_length_per_layer_input")?;
            let eos_token_id = req_usize("ple.eos_token_id")? as u32;
            let image_token_id = meta_uint(g, "qwen4exp.ple.image_token_id")
                .map(|v| v as u32)
                .filter(|&v| v != 0)
                .unwrap_or(eos_token_id);
            if !(2..=MAX_PLE_NGRAM).contains(&ngram_size) || conv_kernel == 0 || ple_dim == 0 {
                return Err(bad("invalid PLE ngram_size / conv_kernel / ple_dim"));
            }
            let n_heads = (ngram_size - 1) * heads_per_ngram;
            if n_heads == 0 || n_heads > MAX_PLE_HEADS || n_heads * ple_dim != hidden_size {
                return Err(bad(format!(
                    "PLE n_heads={n_heads} * ple_dim={ple_dim} != hidden_size={hidden_size}"
                )));
            }
            let layer_multipliers = meta_u64_vec(split, "qwen4exp.ple.layer_multipliers")?;
            let raw_offsets = meta_u64_vec(split, "qwen4exp.ple.head_offsets")?;
            let raw_vocabs = meta_u64_vec(split, "qwen4exp.ple.head_vocab_sizes")?;
            if layer_multipliers.len() < ngram_size
                || raw_offsets.len() < n_heads
                || raw_vocabs.len() < n_heads
            {
                return Err(bad("PLE hash parameter array too short"));
            }
            let mut head_offsets = Vec::with_capacity(n_heads);
            let mut head_vocab_sizes = Vec::with_capacity(n_heads);
            let mut min_table_rows = 0_usize;
            for h in 0..n_heads {
                let off = raw_offsets[h];
                let vs = raw_vocabs[h];
                if vs == 0 || off > i32::MAX as u64 || vs > i32::MAX as u64 || off + vs > i32::MAX as u64
                {
                    return Err(bad(format!("PLE head {h} range out of i32 bounds")));
                }
                head_offsets.push(off as u32);
                head_vocab_sizes.push(vs as u32);
                min_table_rows = min_table_rows.max((off + vs) as usize);
            }
            Some(Qwen4PleConfig {
                layer,
                ngram_size,
                heads_per_ngram,
                n_heads,
                ple_dim,
                conv_kernel,
                eos_token_id,
                image_token_id,
                layer_multipliers: layer_multipliers[..ngram_size].to_vec(),
                head_offsets,
                head_vocab_sizes,
                min_table_rows,
            })
        } else {
            None
        };

        let hadamard = if let Some(bs) = meta_uint(g, "prism.hadamard.block_size") {
            let mode = match g.meta_str("prism.hadamard.sign_mode").unwrap_or("explicit-post") {
                "identity" => HadamardSignMode::Identity,
                "explicit" => HadamardSignMode::Explicit,
                "explicit-post" => HadamardSignMode::ExplicitPost,
                other => return Err(bad(format!("unknown prism.hadamard.sign_mode {other:?}"))),
            };
            let bs = bs as usize;
            if bs != 512 && bs != 1024 {
                return Err(bad(format!("unsupported prism.hadamard.block_size {bs}")));
            }
            Some(Qwen4HadamardConfig {
                block_size: bs,
                sign_mode: mode,
                rotated_moe: true,
            })
        } else {
            None
        };

        let expert_count = meta_uint(g, "qwen4exp.expert_count").unwrap_or(0) as usize;
        let expert_used_count = meta_uint(g, "qwen4exp.expert_used_count").unwrap_or(0) as usize;
        let expert_ffn_dim = meta_uint(g, "qwen4exp.expert_feed_forward_length").unwrap_or(0) as usize;
        let shared_expert_ffn_dim =
            meta_uint(g, "qwen4exp.expert_shared_feed_forward_length").unwrap_or(0) as usize;
        let expert_weights_scale = g.meta_f32("qwen4exp.expert_weights_scale").unwrap_or(0.0);

        let cfg = Self {
            block_count,
            trunk_layers,
            mtp_layers,
            context_length: req_usize("context_length")?,
            hidden_size,
            vocab_size,
            rms_norm_eps: req_f32("attention.layer_norm_rms_epsilon")?,
            hc_mult,
            hc_low_rank,
            is_recurrent,
            attn_heads: req_usize("attention.head_count")?,
            attn_kv_heads: req_usize("attention.head_count_kv")?,
            attn_head_dim: req_usize("attention.key_length")?,
            rope_dim: req_usize("rope.dimension_count")?,
            rope_sections,
            rope_freq_base: req_f32("rope.freq_base")?,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            indexer_kpool,
            compress_ratios,
            ssm_conv_kernel: req_usize("ssm.conv_kernel")?,
            ssm_state_size: req_usize("ssm.state_size")?,
            ssm_num_k_heads: req_usize("ssm.group_count")?,
            ssm_num_v_heads: req_usize("ssm.time_step_rank")?,
            ssm_inner_size: req_usize("ssm.inner_size")?,
            expert_count,
            expert_used_count,
            expert_ffn_dim,
            shared_expert_ffn_dim,
            expert_weights_scale,
            ple,
            hadamard,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate all structural invariants fail-closed.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if any dimension or divisibility invariant fails.
    pub fn validate(&self) -> Result<(), Refusal> {
        if self.trunk_layers == 0 || self.trunk_layers + self.mtp_layers != self.block_count {
            return Err(bad("invalid trunk_layers / mtp_layers sum"));
        }
        if self.hidden_size == 0 || self.vocab_size == 0 || self.context_length == 0 {
            return Err(bad("zero hidden_size, vocab_size, or context_length"));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(bad("invalid rms_norm_eps"));
        }
        if self.hc_mult <= 1 || self.hc_mult > MAX_HC_STREAMS || self.hc_low_rank == 0 {
            return Err(bad("invalid HC streams or low_rank"));
        }
        if self.attn_heads == 0
            || self.attn_kv_heads == 0
            || !self.attn_heads.is_multiple_of(self.attn_kv_heads)
        {
            return Err(bad("attn_heads not divisible by attn_kv_heads"));
        }
        if self.attn_head_dim == 0
            || self.rope_dim == 0
            || self.rope_dim > self.attn_head_dim
            || !self.rope_dim.is_multiple_of(2)
        {
            return Err(bad("invalid attn_head_dim / rope_dim"));
        }
        if self.ssm_conv_kernel < 2
            || self.ssm_state_size == 0
            || self.ssm_num_k_heads == 0
            || self.ssm_num_v_heads == 0
            || !self.ssm_num_v_heads.is_multiple_of(self.ssm_num_k_heads)
            || self.ssm_inner_size != self.ssm_num_v_heads * self.ssm_state_size
        {
            return Err(bad("invalid GDN SSM dimensions"));
        }
        if self.expert_count > MAX_MOE_EXPERTS {
            return Err(bad("expert_count exceeds MAX_MOE_EXPERTS"));
        }
        if self.expert_count > 0
            && (self.expert_used_count == 0
                || self.expert_used_count > self.expert_count
                || self.expert_ffn_dim == 0)
        {
            return Err(bad("invalid MoE expert_used_count or expert_ffn_dim"));
        }
        Ok(())
    }

    /// Total flattened Hyper-Connection residual width (`hc_mult * hidden_size`, `8192`).
    #[must_use]
    pub const fn hc_dim(&self) -> usize {
        self.hc_mult * self.hidden_size
    }

    /// GDN conv1d channel width (`2 * nk * d + nv * d`, `8192`).
    #[must_use]
    pub const fn ssm_conv_channels(&self) -> usize {
        2 * self.ssm_num_k_heads * self.ssm_state_size + self.ssm_inner_size
    }

    /// Number of QSA full-attention trunk layers (`10`).
    #[must_use]
    pub fn qsa_trunk_count(&self) -> usize {
        self.is_recurrent
            .iter()
            .take(self.trunk_layers)
            .filter(|&&r| !r)
            .count()
    }

    /// Number of GDN recurrent trunk layers (`30`).
    #[must_use]
    pub fn gdn_trunk_count(&self) -> usize {
        self.is_recurrent
            .iter()
            .take(self.trunk_layers)
            .filter(|&&r| r)
            .count()
    }

    /// Map a trunk layer index to its dense QSA attention slot (`0..qsa_trunk_count()`).
    #[must_use]
    pub fn qsa_slot(&self, layer: usize) -> Option<usize> {
        if layer >= self.trunk_layers || self.is_recurrent[layer] {
            return None;
        }
        Some(
            self.is_recurrent[..layer]
                .iter()
                .filter(|&&r| !r)
                .count(),
        )
    }

    /// Map a trunk layer index to its dense GDN recurrent slot (`0..gdn_trunk_count()`).
    #[must_use]
    pub fn gdn_slot(&self, layer: usize) -> Option<usize> {
        if layer >= self.trunk_layers || !self.is_recurrent[layer] {
            return None;
        }
        Some(self.is_recurrent[..layer].iter().filter(|&&r| r).count())
    }
}
