//! Two whole decode engines in pure Rust over the Phase 2, 3 and 4 PTX
//! kernels, with no C++, no `nvcc` and no host copy between a step's
//! launches:
//!
//! - [`Inkling2CudaEngine`]: the looped Inkling2 decoder of
//!   the reference model code `graph/model.rs` (`TargetModel::forward`,
//!   `DecoderLayer::forward`) for one token at a time: the execution plan
//!   with its loop passes (`graph/config.rs` `execution_plan`), the
//!   residual-block history and its mixes (`graph/residual.rs`), the loop
//!   controller's message gates, per-visit `q8_0` KV caches (sliding-window
//!   rings and global caches, split-K attention with the relative bias and
//!   the sink), per-visit short-convolution states (fixed and projected
//!   taps), Q and K `clip_l2`, the global layers' log scaling, the value
//!   norm, the attention gate, the device-routed NVFP4 experts, the BF16
//!   embedding and head, the final soft cap and the greedy token.
//! - [`DsparkCudaEngine`]: Inkling 2 Mini's three-layer `dspark` (`dflash`)
//!   drafter read from its `Q8_0` GGUF (`decode/draft.rs`
//!   `DraftLayerWeights::forward`): RMS norm, GGML `Q8_0` projections, Q and
//!   K RMS norms with `NeoX` `RoPE`, the KV append, split-K attention
//!   (sliding-window or global by `sliding_window_pattern`), the output
//!   projection, the residual, `SwiGLU`, and the final `output_norm`.
//!
//! Their independent `f64` references are in [`super::engine_ref`].
//!
//! What the Inkling2 engine leaves out of `graph/model.rs`, each named so it
//! is not mistaken for parity: the vision embeddings, the prefill paths
//! (adapters, reconstruction), the packed controller and its bf16 roundings
//! between ops (every value here stays f32). The relative bias follows
//! `graph/attention.rs`: `r = wr_du x` per head, `clip_l2` by
//! `rel_l2_clip_scale` and the log scaling, times `rel_logits_proj`
//! (`rel_clip_table_f32`); local layers' tables span the window, global
//! layers' `rel_extent`.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::integer_division,
    reason = "index arithmetic over a configuration Inkling2ArchConfig::validate bounds first \
              (every width far below u32 and 2^52)"
)]

use std::collections::HashMap;
use std::io::{Read, Seek};
use std::path::Path;
use std::rc::Rc;

use super::p4::{
    HeadNorm, HeadRope, HeadWeight, MixSources, Nvfp4Bank, RelTable, RopeTable, RowList,
};
use super::p5::{
    CursorAttention, DecodeCursor, KvRef, LowBitBank, LowBitHostMatrix, LowBitOut, LowBits,
    Q4KvCache, TauTable,
};
use super::p6::Inkling2P6Kernels;
use super::p6p::Inkling2P6pKernels;
use super::p7::{Inkling2P7Kernels, TapSource};
use super::p8::Inkling2P8Kernels;
use super::p9::Inkling2P9Kernels;
use super::p10::Inkling2P10Kernels;
use super::p11::Inkling2P11Kernels;
use super::reference::AttentionShape;
use super::{
    Bf16Matrix, ConvShape, DeviceSlice, GgmlQ8Matrix, GgufFile, GpuTensor, HEAD_DIM,
    Inkling2Kernels, Inkling2P3Kernels, Inkling2P4Kernels, Inkling2P5Kernels, MAX_EXPERTS,
    MAX_MIX_SOURCES, MAX_SPLITS, Nvfp4HostMatrix, Q8HostMatrix, Q8KvCache, Q8Matrix,
    RESIDUAL_EPSILON, SafeDtype, SafetensorsShard, SituParams, SplitKScratch, f32_to_bf16,
    log_scale_tau, nvfp4_from_safetensors, shape, upload_gguf_tensor_to_gpu,
};
use crate::Refusal;
use crate::ffi::cuda::{Context, GraphExec, Stream};

#[path = "engine6.rs"]
mod engine6;

#[path = "dspark.rs"]
pub mod dspark;

#[path = "speculate.rs"]
pub mod speculate;

#[path = "engine8.rs"]
mod engine8;

pub use engine8::EngineCheckpoint;

pub use engine6::engine6p::ImageRows;
pub use engine6::engine6p::engine7::Verifier;

fn bad(detail: impl Into<String>) -> Refusal {
    shape("engine", detail)
}

/// An Inkling2 decoder's shape: Inkling 2 Mini's `text_config` fields the
/// decode step reads (`graph/config.rs` `TextConfig`), plus the cache
/// capacity and the split-K split count.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2ArchConfig {
    /// `hidden_size` (a multiple of 64).
    pub hidden: usize,
    /// `num_hidden_layers`.
    pub num_layers: usize,
    /// `loop_config.core_start`.
    pub loop_start: usize,
    /// `loop_config.core_end`.
    pub loop_end: usize,
    /// `loop_config.num_passes` (below 2: no loop).
    pub loop_count: usize,
    /// Query heads.
    pub num_q_heads: usize,
    /// KV heads (the query heads a multiple).
    pub num_kv_heads: usize,
    /// `head_dim` (128).
    pub head_dim: usize,
    /// The local layers' sliding window (and their ring's capacity).
    pub sliding_window: usize,
    /// Per physical layer: local (sliding-window) attention.
    pub sliding_window_pattern: Vec<bool>,
    /// `sconv_kernel_size`.
    pub conv_taps: usize,
    /// Routed experts (at most 256).
    pub num_experts: usize,
    /// `num_experts_per_tok`.
    pub top_k: usize,
    /// Each expert's hidden width (a multiple of 16).
    pub expert_ffn: usize,
    /// `residual_block_size`.
    pub attn_res_block_size: usize,
    /// `final_logit_softcapping` (0 is off).
    pub final_logit_softcapping: f32,
    /// The vocabulary.
    pub vocab_size: usize,
    /// Positions a global visit's cache holds.
    pub kv_capacity: usize,
    /// `rel_extent`: a global layer's relative table distances (a local
    /// layer's span its window, `graph/weights.rs` `attention`).
    pub rel_distances: usize,
    /// `d_rel`: the relative projection's width per head.
    pub rel_dim: usize,
    /// `rel_l2_clip_threshold` (0 is off).
    pub rel_clip: f32,
    /// `loop_config.gate_rank` (a multiple of 8).
    pub gate_rank: usize,
    /// `rms_norm_eps`.
    pub norm_eps: f32,
    /// `qk_l2_clip_threshold` (0 is off).
    pub qk_clip: f32,
    /// `log_scaling_n_floor`.
    pub log_floor: f32,
    /// `log_scaling_alpha` (0 is off).
    pub log_alpha: f32,
    /// `route_scale`.
    pub route_scale: f32,
    /// `mlp_gate_softcap`.
    pub gate_cap: f32,
    /// `mlp_up_softcap`.
    pub up_cap: f32,
    /// `normalize_residual_values` (required with a loop).
    pub normalize_residual_values: bool,
    /// Split-K splits per head.
    pub splits: u32,
}

/// One visit of the execution plan (`graph/config.rs` `LayerVisit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerVisit {
    /// The physical layer.
    pub layer: usize,
    /// The loop pass (0 outside the loop and on its first pass).
    pub pass: usize,
    /// Local (sliding-window) attention.
    pub local: bool,
}

impl Inkling2ArchConfig {
    /// The live gate's model: 6 layers looping 2..4 twice (8 visits),
    /// sliding window 4 on layers 0, 2 and 4, 512 wide, 4 query and 2 KV
    /// heads of 128, 16 experts (top 4) of 256, a 1,024 vocabulary, soft cap
    /// 30, and the Inkling 2 Mini switches on (clip, log scaling, routing
    /// scale, expert caps, normalized residual values).
    #[must_use]
    pub fn gate_model() -> Inkling2ArchConfig {
        Inkling2ArchConfig {
            hidden: 512,
            num_layers: 6,
            loop_start: 2,
            loop_end: 4,
            loop_count: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: HEAD_DIM,
            sliding_window: 4,
            sliding_window_pattern: vec![true, false, true, false, true, false],
            conv_taps: 4,
            num_experts: 16,
            top_k: 4,
            expert_ffn: 256,
            attn_res_block_size: 2,
            final_logit_softcapping: 30.0,
            vocab_size: 1024, // the synthetic model's vocabulary
            kv_capacity: 64,
            rel_distances: 8,
            rel_dim: 16,
            rel_clip: 2.0,
            gate_rank: 16,
            norm_eps: 1e-6,
            qk_clip: 5.0,
            log_floor: 4.0,
            log_alpha: 0.5,
            route_scale: 2.0,
            gate_cap: 8.0,
            up_cap: 8.0,
            normalize_residual_values: true,
            splits: 2,
        }
    }

    /// Whether the plan loops.
    #[must_use]
    pub const fn loops(&self) -> bool {
        self.loop_count >= 2
    }

    /// Whether `layer` takes the loop controller's messages (a loop layer).
    #[must_use]
    pub const fn loop_layer(&self, layer: usize) -> bool {
        self.loops() && layer >= self.loop_start && layer < self.loop_end
    }

    /// A visit's relative table distances: the window on a local layer,
    /// `rel_distances` on a global one.
    #[must_use]
    pub const fn rel_range(&self, local: bool) -> usize {
        if local {
            self.sliding_window
        } else {
            self.rel_distances
        }
    }

    /// Whether `layer` is a local (sliding-window) layer.
    #[must_use]
    pub fn local(&self, layer: usize) -> bool {
        self.sliding_window_pattern
            .get(layer)
            .copied()
            .unwrap_or(false)
    }

    /// Check every field the engines rely on.
    ///
    /// # Errors
    ///
    /// `Shape` naming the first field out of range.
    pub fn validate(&self) -> Result<(), Refusal> {
        let c = self;
        let checks: [(bool, &str); 20] = [
            (
                c.hidden > 0 && c.hidden.is_multiple_of(64),
                "hidden a nonzero multiple of 64",
            ),
            (c.head_dim == HEAD_DIM, "head_dim 128"),
            (c.num_layers > 0, "num_layers nonzero"),
            (
                c.num_kv_heads > 0 && c.num_q_heads.is_multiple_of(c.num_kv_heads),
                "query heads a multiple of the KV heads",
            ),
            (c.num_q_heads > 0, "query heads nonzero"),
            (
                c.sliding_window_pattern.len() == c.num_layers,
                "one sliding_window_pattern entry per layer",
            ),
            (c.conv_taps > 0, "conv_taps nonzero"),
            (
                c.num_experts > 0 && c.num_experts <= MAX_EXPERTS,
                "1..=256 experts",
            ),
            (
                c.top_k > 0 && c.top_k <= c.num_experts,
                "top_k in 1..=experts",
            ),
            (
                c.expert_ffn > 0 && c.expert_ffn.is_multiple_of(16),
                "expert_ffn a nonzero multiple of 16",
            ),
            (
                c.attn_res_block_size > 0 && c.attn_res_block_size <= c.num_layers,
                "residual block size in 1..=num_layers",
            ),
            (c.vocab_size > 0, "a vocabulary"),
            (c.kv_capacity > 0, "a KV capacity"),
            (c.rel_distances > 0, "relative distances nonzero"),
            (c.rel_dim > 0, "d_rel nonzero"),
            (
                c.rel_clip.is_finite() && c.rel_clip >= 0.0,
                "rel_clip finite and not negative",
            ),
            (
                c.gate_rank > 0 && c.gate_rank.is_multiple_of(8),
                "gate_rank a nonzero multiple of 8",
            ),
            (
                c.splits > 0 && c.splits <= MAX_SPLITS,
                "splits in 1..=65535",
            ),
            (
                !c.sliding_window_pattern.iter().any(|&l| l) || c.sliding_window > 0,
                "a sliding window for the local layers",
            ),
            (
                !c.loops()
                    || (c.loop_start < c.loop_end
                        && c.loop_end <= c.num_layers
                        && c.loop_start.is_multiple_of(c.attn_res_block_size)
                        && c.loop_end.is_multiple_of(c.attn_res_block_size)
                        && c.normalize_residual_values),
                "a loop on whole residual blocks with normalized values",
            ),
        ];
        if let Some((_, what)) = checks.iter().find(|(ok, _)| !ok) {
            return Err(bad(format!("Inkling2 config: {what}")));
        }
        // Every mix takes the blocks and the partial: at most visits + 1.
        if self.plan()?.len().saturating_add(1) > MAX_MIX_SOURCES {
            return Err(bad("Inkling2 config: more than 63 visits"));
        }
        Ok(())
    }

    /// The execution plan: layers `0..loop_end`, then passes `1..loop_count`
    /// of `loop_start..loop_end`, then `loop_end..num_layers`
    /// (`graph/config.rs` `execution_plan`).
    ///
    /// # Errors
    ///
    /// `Shape` for a loop outside the layers.
    pub fn plan(&self) -> Result<Vec<LayerVisit>, Refusal> {
        let local = |layer: usize| {
            self.sliding_window_pattern
                .get(layer)
                .copied()
                .unwrap_or(false)
        };
        let visit = |layer, pass| LayerVisit {
            layer,
            pass,
            local: local(layer),
        };
        if !self.loops() {
            return Ok((0..self.num_layers).map(|l| visit(l, 0)).collect());
        }
        if self.loop_start >= self.loop_end || self.loop_end > self.num_layers {
            return Err(bad("Inkling2 loop outside the layers"));
        }
        let mut plan: Vec<LayerVisit> = (0..self.loop_end).map(|l| visit(l, 0)).collect();
        for pass in 1..self.loop_count {
            plan.extend((self.loop_start..self.loop_end).map(|l| visit(l, pass)));
        }
        plan.extend((self.loop_end..self.num_layers).map(|l| visit(l, 0)));
        Ok(plan)
    }
}

/// A BF16 matrix on the host (`rows x k`, row-major bits).
#[derive(Clone, Debug, PartialEq)]
pub struct Bf16Host {
    /// Rows.
    pub rows: usize,
    /// Columns.
    pub k: usize,
    /// The bits.
    pub bits: Vec<u16>,
}

/// A projection's host weights: the affine `q8_0` or BF16.
#[derive(Clone, Debug, PartialEq)]
pub enum HostProj {
    /// MLX affine 8-bit, groups of 64.
    Q8(Q8HostMatrix),
    /// bfloat16.
    Bf16(Bf16Host),
}

impl HostProj {
    /// `(rows, k)`.
    #[must_use]
    pub fn dims(&self) -> (usize, usize) {
        match self {
            HostProj::Q8(m) => (m.rows(), m.k()),
            HostProj::Bf16(m) => (m.rows, m.k),
        }
    }
}

/// One loop-controller gate (`graph/residual.rs` `MessageGate`, the
/// separate projections): `down [rank, 2 hidden]`, `gain` and `forget`
/// `[hidden, rank]`.
#[derive(Clone, Debug, PartialEq)]
pub struct GateHost {
    /// `down_weight`.
    pub down: Bf16Host,
    /// `gain_weight`.
    pub gain: Bf16Host,
    /// `forget_weight`.
    pub forget: Bf16Host,
}

/// One physical layer's host weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2LayerHost {
    /// The q, k and v input norms (a local layer's one `attn_norm` three
    /// times).
    pub attn_norm: [Vec<f32>; 3],
    /// `attn_res.attn_queries.<index - 1>` `[3, hidden]` (none on layer 0; a
    /// local layer's `[hidden]` three times, so its three mixes are one).
    pub attn_query: Option<Vec<f32>>,
    /// `wq_du`, `wk_dv`, `wv_dv`, `wo_ud`.
    pub wq: HostProj,
    /// See `wq`.
    pub wk: HostProj,
    /// See `wq`.
    pub wv: HostProj,
    /// See `wq`.
    pub wo: HostProj,
    /// `wr_du` `[heads * d_rel, hidden]` (BF16, or `q8_0` in a checkpoint
    /// repacked with `--attn-quant q8`).
    pub wr: HostProj,
    /// `rel_l2_clip_scale` `[heads, d_rel]`.
    pub rel_scale: Vec<f32>,
    /// `rel_logits_proj.proj` `[d_rel, distances]` (the window's on a local
    /// layer).
    pub rel_proj: Vec<f32>,
    /// `attn_sink_proj` `[heads, hidden]`.
    pub w_sink: Bf16Host,
    /// `gate_attn` `[heads * 128, hidden]` (BF16 or `q8_0`, as `wr`).
    pub w_gate: HostProj,
    /// `q_l2_clip_scale` `[heads, 128]`.
    pub q_scale: Vec<f32>,
    /// `k_sconv.static_w` `[taps, kv_heads * 128]` (a global layer's), or
    /// `k_sconv.weight` `[kv_heads * 128, 1, taps]` transposed to `[taps,
    /// kv_heads * 128]` (a local layer's, fixed).
    pub k_conv: Vec<f32>,
    /// `k_sconv.weight_proj` `[kv_heads * taps, hidden]` (global layers
    /// only).
    pub k_taps: Option<Bf16Host>,
    /// `v_sconv.static_w`, or `v_sconv.weight` transposed.
    pub v_conv: Vec<f32>,
    /// `v_sconv.weight_proj` (global layers only).
    pub v_taps: Option<Bf16Host>,
    /// `attn_sconv` `[taps, hidden]`.
    pub attn_conv: Vec<f32>,
    /// `mlp_sconv` `[taps, hidden]`.
    pub ffn_conv: Vec<f32>,
    /// `attn_res.mlp_queries.<index>` `[hidden]`.
    pub ffn_query: Vec<f32>,
    /// `mlp_norm`.
    pub ffn_norm: Vec<f32>,
    /// `mlp.gate.weight` `[experts, hidden]`.
    pub router: Bf16Host,
    /// `mlp.gate.bias`.
    pub router_bias: Option<Vec<f32>>,
    /// The experts' gate projections (`[ffn, hidden]` each).
    pub gate_bank: Vec<Nvfp4HostMatrix>,
    /// The experts' up projections.
    pub up_bank: Vec<Nvfp4HostMatrix>,
    /// The experts' down projections (`[hidden, ffn]` each).
    pub down_bank: Vec<Nvfp4HostMatrix>,
    /// The routed experts as low-bit banks instead (the NVFP4 banks are then
    /// empty).
    pub lowbit: Option<LowBitLayerHost>,
    /// Loop layers: the controller's queries `[4, hidden]` and the attn, k,
    /// v and mlp gates.
    pub messages: Option<(Vec<f32>, [GateHost; 4])>,
}

/// One layer's routed experts as stacked low-bit banks (Phase 5): w13
/// `[experts, 2 ffn, hidden]` with each expert's gate rows first, then its
/// up rows (the checkpoint's interleaved rows taken apart by the repack),
/// and w2 `[experts, hidden, ffn]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowBitLayerHost {
    /// The precision of both banks.
    pub bits: LowBits,
    /// Experts.
    pub experts: usize,
    /// w13's words, `[experts, 2 ffn, hidden / 128, words]`.
    pub w13_qw: Vec<u32>,
    /// w13's scale words, `[experts, 2 ffn, hidden / 128]`.
    pub w13_sb: Vec<u32>,
    /// w2's words, `[experts, hidden, ffn / 128, words]`.
    pub w2_qw: Vec<u32>,
    /// w2's scale words, `[experts, hidden, ffn / 128]`.
    pub w2_sb: Vec<u32>,
}

impl LowBitLayerHost {
    /// Stack per-expert matrices (w13 each `[2 ffn, hidden]` gate rows
    /// first, w2 each `[hidden, ffn]`).
    ///
    /// # Errors
    ///
    /// `Shape` for no experts, banks of different lengths or precisions.
    pub fn stack(
        w13: &[LowBitHostMatrix],
        w2: &[LowBitHostMatrix],
    ) -> Result<LowBitLayerHost, Refusal> {
        let first = w13.first().ok_or_else(|| bad("no low-bit experts"))?;
        let bits = first.bits();
        if w13.len() != w2.len() || w13.iter().chain(w2).any(|m| m.bits() != bits) {
            return Err(bad("low-bit banks of different lengths or precisions"));
        }
        let cat = |ms: &[LowBitHostMatrix], f: fn(&LowBitHostMatrix) -> &[u32]| {
            ms.iter()
                .flat_map(|m| f(m).iter().copied())
                .collect::<Vec<u32>>()
        };
        Ok(LowBitLayerHost {
            bits,
            experts: w13.len(),
            w13_qw: cat(w13, LowBitHostMatrix::words),
            w13_sb: cat(w13, LowBitHostMatrix::scale_words),
            w2_qw: cat(w2, LowBitHostMatrix::words),
            w2_sb: cat(w2, LowBitHostMatrix::scale_words),
        })
    }

    /// Expert `e`'s w13 (`rows = 2 ffn`, `k = hidden`) or w2 (`rows =
    /// hidden`, `k = ffn`) as one matrix.
    ///
    /// # Errors
    ///
    /// `Shape` for an expert past the bank or a shape the bank does not hold.
    pub fn expert(
        &self,
        w13: bool,
        e: usize,
        rows: usize,
        k: usize,
    ) -> Result<LowBitHostMatrix, Refusal> {
        let groups = rows * (k / super::p5::LOWBIT_GROUP);
        let (qw, sb) = if w13 {
            (&self.w13_qw, &self.w13_sb)
        } else {
            (&self.w2_qw, &self.w2_sb)
        };
        let words = groups * self.bits.words();
        let q = qw
            .get(e * words..(e + 1) * words)
            .ok_or_else(|| bad("no such expert"))?;
        let s = sb
            .get(e * groups..(e + 1) * groups)
            .ok_or_else(|| bad("no such expert"))?;
        LowBitHostMatrix::new(self.bits, rows, k, q.to_vec(), s.to_vec())
    }
}

/// A whole Inkling2 decoder's host weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2HostWeights {
    /// `embed` `[vocab, hidden]`.
    pub embed: Bf16Host,
    /// `embed_norm`.
    pub embed_norm: Vec<f32>,
    /// The physical layers.
    pub layers: Vec<Inkling2LayerHost>,
    /// `attn_res.output_query`.
    pub output_query: Vec<f32>,
    /// `norm`.
    pub output_norm: Vec<f32>,
    /// `unembed` `[head rows, hidden]`: BF16, or affine `q8_0` (head rows at
    /// most the vocabulary: Inkling 2 Mini's head covers its unpadded part).
    pub lm_head: HostProj,
}

/// Appended K and V rows (`f32`), one pair a visit or layer.
pub type KvRows = Vec<(Vec<f32>, Vec<f32>)>;

/// A deterministic stream (splitmix64).
#[derive(Debug, Clone)]
pub struct Noise(pub u64);

impl Noise {
    /// The next 64 bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[-scale, scale)`.
    pub fn uniform(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64;
        ((u * 2.0 - 1.0) * f64::from(scale)) as f32
    }

    /// `n` values in `[-scale, scale)`.
    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform(scale)).collect()
    }

    /// `n` values in `[1 - spread, 1 + spread)` (a norm's weights).
    pub fn ones(&mut self, n: usize, spread: f32) -> Vec<f32> {
        (0..n).map(|_| 1.0 + self.uniform(spread)).collect()
    }

    /// A BF16 `rows x k` matrix of uniform values scaled by `gain / sqrt(k)`.
    pub fn bf16(&mut self, rows: usize, k: usize, gain: f32) -> Bf16Host {
        let s = gain / (k as f32).sqrt();
        Bf16Host {
            rows,
            k,
            bits: (0..rows * k)
                .map(|_| f32_to_bf16(self.uniform(s)))
                .collect(),
        }
    }

    /// An `f32` `rows x k` matrix scaled by `gain / sqrt(k)`.
    pub fn dense(&mut self, rows: usize, k: usize, gain: f32) -> Vec<f32> {
        self.vec(rows * k, gain / (k as f32).sqrt())
    }
}

impl Inkling2HostWeights {
    /// Deterministic weights of `cfg`'s shapes (attention projections
    /// `q8_0`, everything else BF16 or f32, experts NVFP4), scaled so each
    /// stage's values stay of order one and the soft cap bends the logits.
    ///
    /// # Errors
    ///
    /// As [`Inkling2ArchConfig::validate`] and the quantizers.
    pub fn synthetic(cfg: &Inkling2ArchConfig, seed: u64) -> Result<Inkling2HostWeights, Refusal> {
        cfg.validate()?;
        let mut n = Noise(seed);
        let h = cfg.hidden;
        let (heads, kvh) = (cfg.num_q_heads, cfg.num_kv_heads);
        let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
        let taps = cfg.conv_taps;
        let q8 = |n: &mut Noise, rows: usize, k: usize, gain: f32| -> Result<HostProj, Refusal> {
            Ok(HostProj::Q8(Q8HostMatrix::quantize(
                rows,
                k,
                &n.dense(rows, k, gain),
            )?))
        };
        let fp4 = |n: &mut Noise, rows: usize, k: usize, gain: f32| {
            Nvfp4HostMatrix::quantize(rows, k, &n.dense(rows, k, gain))
        };
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for layer in 0..cfg.num_layers {
            // Local layers as the checkpoint has them: one input norm and one
            // residual query for q, k and v, fixed K and V convolutions.
            let local = cfg.local(layer);
            let attn_norm = if local {
                let one = n.ones(h, 0.2);
                [one.clone(), one.clone(), one]
            } else {
                [n.ones(h, 0.2), n.ones(h, 0.2), n.ones(h, 0.2)]
            };
            let attn_query = (layer > 0).then(|| {
                if local {
                    n.vec(h, 2.0).repeat(3)
                } else {
                    n.vec(3 * h, 2.0)
                }
            });
            let wq = q8(&mut n, qw, h, 1.7)?;
            let wk = q8(&mut n, kvw, h, 1.7)?;
            let wv = q8(&mut n, kvw, h, 1.7)?;
            let wo = q8(&mut n, h, qw, 1.7)?;
            let wr = HostProj::Bf16(n.bf16(heads * cfg.rel_dim, h, 3.0));
            let rel_scale = n.ones(heads * cfg.rel_dim, 0.5);
            let rel_proj = n.vec(cfg.rel_dim * cfg.rel_range(local), 0.6);
            let w_sink = n.bf16(heads, h, 1.5);
            let w_gate = HostProj::Bf16(n.bf16(qw, h, 2.0));
            let q_scale = n.ones(qw, 0.3);
            let k_conv = n.vec(taps * kvw, 0.5);
            let k_taps = (!local).then(|| n.bf16(kvh * taps, h, 0.4));
            let v_conv = n.vec(taps * kvw, 0.5);
            let v_taps = (!local).then(|| n.bf16(kvh * taps, h, 0.4));
            let attn_conv = n.vec(taps * h, 0.5);
            let ffn_conv = n.vec(taps * h, 0.5);
            let ffn_query = n.vec(h, 2.0);
            let ffn_norm = n.ones(h, 0.2);
            let router = n.bf16(cfg.num_experts, h, 3.0);
            let router_bias = (layer % 2 == 1).then(|| n.vec(cfg.num_experts, 0.05));
            let mut gate_bank = Vec::with_capacity(cfg.num_experts);
            let mut up_bank = Vec::with_capacity(cfg.num_experts);
            let mut down_bank = Vec::with_capacity(cfg.num_experts);
            for _ in 0..cfg.num_experts {
                gate_bank.push(fp4(&mut n, cfg.expert_ffn, h, 2.5)?);
                up_bank.push(fp4(&mut n, cfg.expert_ffn, h, 2.5)?);
                down_bank.push(fp4(&mut n, h, cfg.expert_ffn, 1.5)?);
            }
            let messages = if cfg.loop_layer(layer) {
                let r = cfg.gate_rank;
                let mut gate = || GateHost {
                    down: n.bf16(r, 2 * h, 1.7),
                    gain: n.bf16(h, r, 2.0),
                    forget: n.bf16(h, r, 2.0),
                };
                let gates = [gate(), gate(), gate(), gate()];
                Some((n.vec(4 * h, 2.0), gates))
            } else {
                None
            };
            layers.push(Inkling2LayerHost {
                attn_norm,
                attn_query,
                wq,
                wk,
                wv,
                wo,
                wr,
                rel_scale,
                rel_proj,
                w_sink,
                w_gate,
                q_scale,
                k_conv,
                k_taps,
                v_conv,
                v_taps,
                attn_conv,
                ffn_conv,
                ffn_query,
                ffn_norm,
                router,
                router_bias,
                gate_bank,
                up_bank,
                down_bank,
                lowbit: None,
                messages,
            });
        }
        Ok(Inkling2HostWeights {
            embed: Bf16Host {
                rows: cfg.vocab_size,
                k: h,
                bits: n
                    .vec(cfg.vocab_size * h, 1.7)
                    .into_iter()
                    .map(f32_to_bf16)
                    .collect(),
            },
            embed_norm: n.ones(h, 0.2),
            layers,
            output_query: n.vec(h, 2.0),
            output_norm: n.ones(h, 0.2),
            lm_head: HostProj::Bf16(n.bf16(cfg.vocab_size, h, 14.0)),
        })
    }

    /// Bind an Inkling2 checkpoint's safetensors shards by the names
    /// `graph/weights.rs` reads (`model.llm.` prefix): BF16 and F32 tensors
    /// as stored; each NVFP4 expert bank (`U8` packed pairs, `F8_E4M3`
    /// block scales, per-expert `_amax` and the bank's
    /// `_outer_scale_denominator`, which must be finite and positive) split
    /// per expert with global scale `amax / denominator` (the weight half of
    /// Go's `nvfp4OuterScale`; its 1536 is the quantized activations' half,
    /// and the activations stay f32 here); `w13` split into gate (its even
    /// rows) and up (its odd rows: the checkpoint interleaves them,
    /// `graph/experts.rs` `split_gate_up`); fixed convolutions transposed
    /// from `[channels, 1, taps]`. Local layers bind `attn_norm`, a
    /// `[hidden]` residual query and fixed `k_sconv` / `v_sconv` weights,
    /// with a window-wide
    /// `rel_logits_proj`; global layers the three input norms, a `[3,
    /// hidden]` query, projected convolutions and a `rel_extent`-wide one
    /// (`graph/weights.rs` `layer`, `attention`, `short_conv`). Every layer
    /// binds `wr_du` and `rel_l2_clip_scale` as stored. NVFP4 banks only:
    /// the MXFP8 banks of some real layers are not read.
    ///
    /// Checked against shards written in that layout (the unit tests); no
    /// real Inkling 2 Mini NVFP4 checkpoint was at hand to run it on.
    ///
    /// # Errors
    ///
    /// `Shape` naming a tensor that is missing, of another dtype, or of
    /// another shape; as the readers.
    pub fn from_safetensors<R: Read + Seek>(
        cfg: &Inkling2ArchConfig,
        shards: &mut [SafetensorsShard<R>],
    ) -> Result<Inkling2HostWeights, Refusal> {
        cfg.validate()?;
        let mut st = Shards { shards };
        let h = cfg.hidden;
        let (heads, kvh) = (cfg.num_q_heads, cfg.num_kv_heads);
        let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
        let taps = cfg.conv_taps;
        let p = "model.llm.";
        let cross = if cfg.loops() {
            let rows = 2 * (cfg.loop_end - cfg.loop_start);
            Some((
                st.f32s(&format!("{p}middle_cycle_cross_pass_queries"), &[rows, h])?,
                st.f32s(
                    &format!("{p}middle_cycle_cross_pass_kv_queries"),
                    &[rows, h],
                )?,
            ))
        } else {
            None
        };
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let l = format!("{p}layers.{i}.");
            let a = format!("{l}attn.");
            // graph/weights.rs layer and attention: a local layer has one
            // input norm and a [hidden] residual query for q, k and v, and
            // fixed K and V convolutions; a global layer one of each and
            // projected convolutions.
            let local = cfg.local(i);
            let attn_norm = if local {
                let one = st.f32s(&format!("{l}attn_norm.weight"), &[h])?;
                [one.clone(), one.clone(), one]
            } else {
                let norm = |st: &mut Shards<'_, R>, which: &str| {
                    st.f32s(&format!("{l}{which}_input_norm.weight"), &[h])
                };
                [
                    norm(&mut st, "q")?,
                    norm(&mut st, "k")?,
                    norm(&mut st, "v")?,
                ]
            };
            let attn_query = if i == 0 {
                None
            } else if local {
                let q = st.f32s(&format!("{p}attn_res.attn_queries.{}", i - 1), &[h])?;
                Some(q.repeat(3))
            } else {
                Some(st.f32s(&format!("{p}attn_res.attn_queries.{}", i - 1), &[3, h])?)
            };
            let proj = |st: &mut Shards<'_, R>, name: &str, rows: usize, k: usize| {
                st.bf16(&format!("{a}{name}.weight"), rows, k)
                    .map(HostProj::Bf16)
            };
            let wq = proj(&mut st, "wq_du", qw, h)?;
            let wk = proj(&mut st, "wk_dv", kvw, h)?;
            let wv = proj(&mut st, "wv_dv", kvw, h)?;
            let wo = proj(&mut st, "wo_ud", h, qw)?;
            let d_rel = cfg.rel_dim;
            let wr = HostProj::Bf16(st.bf16(&format!("{a}wr_du.weight"), heads * d_rel, h)?);
            let rel_scale = st.f32s(&format!("{a}rel_l2_clip_scale"), &[heads, d_rel])?;
            let rel_proj = st.f32s(
                &format!("{a}rel_logits_proj.proj"),
                &[d_rel, cfg.rel_range(local)],
            )?;
            let w_sink = st.bf16(&format!("{a}attn_sink_proj.weight"), heads, h)?;
            let w_gate = HostProj::Bf16(st.bf16(&format!("{a}gate_attn.weight"), qw, h)?);
            let q_scale = st.f32s(&format!("{a}q_l2_clip_scale"), &[heads, HEAD_DIM])?;
            // A fixed convolution's [channels, 1, taps] as [taps, channels]
            // (graph/weights.rs short_conv: squeeze, transpose).
            let fixed = |st: &mut Shards<'_, R>,
                         name: &str,
                         channels: usize|
             -> Result<Vec<f32>, Refusal> {
                let w = st.f32s(&format!("{name}.weight"), &[channels, 1, taps])?;
                Ok((0..taps * channels)
                    .map(|i| w[(i % channels) * taps + i / channels])
                    .collect())
            };
            let (k_conv, k_taps, v_conv, v_taps) = if local {
                (
                    fixed(&mut st, &format!("{a}k_sconv"), kvw)?,
                    None,
                    fixed(&mut st, &format!("{a}v_sconv"), kvw)?,
                    None,
                )
            } else {
                (
                    st.f32s(&format!("{a}k_sconv.static_w"), &[taps, kvw])?,
                    Some(st.bf16(&format!("{a}k_sconv.weight_proj"), kvh * taps, h)?),
                    st.f32s(&format!("{a}v_sconv.static_w"), &[taps, kvw])?,
                    Some(st.bf16(&format!("{a}v_sconv.weight_proj"), kvh * taps, h)?),
                )
            };
            let attn_conv = fixed(&mut st, &format!("{l}attn_sconv"), h)?;
            let ffn_conv = fixed(&mut st, &format!("{l}mlp_sconv"), h)?;
            let ffn_query = st.f32s(&format!("{p}attn_res.mlp_queries.{i}"), &[h])?;
            let ffn_norm = st.f32s(&format!("{l}mlp_norm.weight"), &[h])?;
            let router = st.bf16(&format!("{l}mlp.gate.weight"), cfg.num_experts, h)?;
            let router_bias = st.f32s_optional(&format!("{l}mlp.gate.bias"), &[cfg.num_experts])?;
            let (e, f) = (cfg.num_experts, cfg.expert_ffn);
            let w13 = st.nvfp4_bank(&format!("{l}mlp.experts.w13_weight"), e, 2 * f, h)?;
            let mut gate_bank = Vec::with_capacity(e);
            let mut up_bank = Vec::with_capacity(e);
            for m in &w13 {
                let (g, u) = split_interleaved(m, f)?;
                gate_bank.push(g);
                up_bank.push(u);
            }
            let down_bank = st.nvfp4_bank(&format!("{l}mlp.experts.w2_weight"), e, h, f)?;
            let messages = if cfg.loop_layer(i) {
                let r = cfg.gate_rank;
                let mut gates = Vec::with_capacity(4);
                for name in ["attn", "k", "v", "mlp"] {
                    let stem = format!("{l}controllers.{name}.");
                    gates.push(GateHost {
                        down: st.bf16(&format!("{stem}down_weight"), r, 2 * h)?,
                        gain: st.bf16(&format!("{stem}gain_weight"), h, r)?,
                        forget: st.bf16(&format!("{stem}forget_weight"), h, r)?,
                    });
                }
                // graph/weights.rs: rows 2 (i - start) of the cross-pass
                // queries (attn), two of the kv queries (k, v), and the next
                // query row (mlp).
                let row = 2 * (i - cfg.loop_start);
                let (q, kv) = cross.as_ref().ok_or_else(|| bad("no cross-pass queries"))?;
                let mut queries = Vec::with_capacity(4 * h);
                queries.extend_from_slice(&q[row * h..(row + 1) * h]);
                queries.extend_from_slice(&kv[row * h..(row + 2) * h]);
                queries.extend_from_slice(&q[(row + 1) * h..(row + 2) * h]);
                let gates: [GateHost; 4] =
                    gates.try_into().map_err(|_| bad("four controller gates"))?;
                Some((queries, gates))
            } else {
                None
            };
            layers.push(Inkling2LayerHost {
                attn_norm,
                attn_query,
                wq,
                wk,
                wv,
                wo,
                wr,
                rel_scale,
                rel_proj,
                w_sink,
                w_gate,
                q_scale,
                k_conv,
                k_taps,
                v_conv,
                v_taps,
                attn_conv,
                ffn_conv,
                ffn_query,
                ffn_norm,
                router,
                router_bias,
                gate_bank,
                up_bank,
                down_bank,
                lowbit: None,
                messages,
            });
        }
        Ok(Inkling2HostWeights {
            embed: st.bf16(&format!("{p}embed.weight"), cfg.vocab_size, h)?,
            embed_norm: st.f32s(&format!("{p}embed_norm.weight"), &[h])?,
            layers,
            output_query: st.f32s(&format!("{p}attn_res.output_query"), &[h])?,
            output_norm: st.f32s(&format!("{p}norm.weight"), &[h])?,
            lm_head: HostProj::Bf16(st.bf16(&format!("{p}unembed.weight"), cfg.vocab_size, h)?),
        })
    }
}

/// An interleaved w13 matrix (`2 ffn` rows: gate row `j` at `2 j`, up row
/// `j` at `2 j + 1`, `graph/experts.rs` `split_gate_up`) taken apart into
/// its gate and up matrices (`ffn` rows each).
fn split_interleaved(
    m: &Nvfp4HostMatrix,
    ffn: usize,
) -> Result<(Nvfp4HostMatrix, Nvfp4HostMatrix), Refusal> {
    let k = m.k();
    if m.rows() != 2 * ffn {
        return Err(bad(format!("w13 of {} rows for ffn {ffn}", m.rows())));
    }
    let (words, blocks) = (k / 8, k / 16);
    let half = |parity: usize| {
        let mut packed = Vec::with_capacity(ffn * words);
        let mut scales = Vec::with_capacity(ffn * blocks);
        for r in (parity..2 * ffn).step_by(2) {
            packed.extend_from_slice(&m.packed()[r * words..(r + 1) * words]);
            scales.extend_from_slice(&m.scales()[r * blocks..(r + 1) * blocks]);
        }
        Nvfp4HostMatrix::new(ffn, k, packed, scales, m.global_scale())
    };
    Ok((half(0)?, half(1)?))
}

/// Tensors looked up by name across shards.
struct Shards<'a, R> {
    shards: &'a mut [SafetensorsShard<R>],
}

impl<R: Read + Seek> Shards<'_, R> {
    fn find(&mut self, name: &str) -> Option<(usize, SafeDtype, Vec<usize>)> {
        self.shards.iter().enumerate().find_map(|(i, s)| {
            s.header()
                .tensor(name)
                .ok()
                .map(|t| (i, t.dtype(), t.shape().to_vec()))
        })
    }

    fn bytes(
        &mut self,
        name: &str,
        dtype: SafeDtype,
        dims: &[usize],
    ) -> Result<Option<Vec<u8>>, Refusal> {
        let Some((i, d, s)) = self.find(name) else {
            return Ok(None);
        };
        if d != dtype || s != dims {
            return Err(bad(format!(
                "{name}: {} {s:?}, expected {} {dims:?}",
                d.name(),
                dtype.name()
            )));
        }
        let shard = self.shards.get_mut(i).ok_or(Refusal::Size)?;
        Ok(Some(shard.read_tensor_bytes(name)?))
    }

    fn need(&mut self, name: &str, dtype: SafeDtype, dims: &[usize]) -> Result<Vec<u8>, Refusal> {
        self.bytes(name, dtype, dims)?
            .ok_or_else(|| bad(format!("{name} is missing")))
    }

    fn f32s(&mut self, name: &str, dims: &[usize]) -> Result<Vec<f32>, Refusal> {
        let raw = self.need(name, SafeDtype::F32, dims)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    fn f32s_optional(&mut self, name: &str, dims: &[usize]) -> Result<Option<Vec<f32>>, Refusal> {
        Ok(self.bytes(name, SafeDtype::F32, dims)?.map(|raw| {
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        }))
    }

    fn bf16(&mut self, name: &str, rows: usize, k: usize) -> Result<Bf16Host, Refusal> {
        let raw = self.need(name, SafeDtype::BF16, &[rows, k])?;
        Ok(Bf16Host {
            rows,
            k,
            bits: raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect(),
        })
    }

    fn nvfp4_bank(
        &mut self,
        name: &str,
        experts: usize,
        rows: usize,
        k: usize,
    ) -> Result<Vec<Nvfp4HostMatrix>, Refusal> {
        let packed = self.need(name, SafeDtype::U8, &[experts, rows, k / 2])?;
        let scales = self.need(
            &format!("{name}_scale"),
            SafeDtype::F8E4M3,
            &[experts, rows, k / 16],
        )?;
        let amax = self.f32s(&format!("{name}_amax"), &[experts])?;
        let den = self.f32s(&format!("{name}_outer_scale_denominator"), &[1])?;
        let den = den
            .first()
            .copied()
            .filter(|d| d.is_finite() && *d > 0.0)
            .ok_or_else(|| {
                bad(format!(
                    "{name}_outer_scale_denominator: not finite and positive"
                ))
            })?;
        if let Some(e) = amax.iter().position(|a| !(a.is_finite() && *a >= 0.0)) {
            return Err(bad(format!(
                "{name}_amax[{e}]: not finite and non-negative"
            )));
        }
        let (pe, se) = (rows * k / 2, rows * k / 16);
        (0..experts)
            .map(|e| {
                // graph/weights.rs expert_bank: each expert's outer weight
                // scale is its amax over the bank's denominator (the 1536 of
                // experts.rs nvfp4_outer_scale_of belongs to the quantized
                // activations, which stay f32 here).
                let gs = (f64::from(amax[e]) / f64::from(den)) as f32;
                nvfp4_from_safetensors(
                    rows,
                    k,
                    &packed[e * pe..(e + 1) * pe],
                    &scales[e * se..(e + 1) * se],
                    gs,
                )
            })
            .collect()
    }
}

/// The three kernel modules every engine launches.
#[derive(Debug)]
pub struct EngineKernels {
    /// Phase 2.
    pub k2: Inkling2Kernels,
    /// Phase 3.
    pub k3: Inkling2P3Kernels,
    /// Phase 4.
    pub k4: Inkling2P4Kernels,
    /// Phase 5.
    pub k5: Inkling2P5Kernels,
    /// Phase 6 (the turbo step's), when loaded.
    pub k6: Option<Inkling2P6Kernels>,
    /// Phase 6's batched prefill, when loaded (with the turbo step's).
    pub kp: Option<Inkling2P6pKernels>,
    /// Phase 7's (the `dspark` drafter's), when loaded (with Phase 6's).
    pub k7: Option<Inkling2P7Kernels>,
    /// Phase 8's (faster drafting and verification, a device word copy),
    /// when loaded (with Phase 7's).
    pub k8: Option<Inkling2P8Kernels>,
    /// Phase 9's (faster verification projections and layer inputs, the
    /// drafter's k-quant GEMVs), when loaded (with Phase 8's).
    pub k9: Option<Inkling2P9Kernels>,
    /// Phase 10's (the batched prefill's tensor-core GEMMs), when loaded
    /// (with Phase 6's prefill).
    pub k10: Option<Inkling2P10Kernels>,
    /// Phase 11's (tree speculation's verification and commit, the
    /// drafter's runner-up), when loaded (with Phase 10's and 8's).
    pub k11: Option<Inkling2P11Kernels>,
}

impl EngineKernels {
    /// Load all four modules in `ctx`.
    ///
    /// # Errors
    ///
    /// As the four `load`s.
    pub fn load(ctx: &Context) -> Result<EngineKernels, Refusal> {
        Ok(EngineKernels {
            k2: Inkling2Kernels::load(ctx)?,
            k3: Inkling2P3Kernels::load(ctx)?,
            k4: Inkling2P4Kernels::load(ctx)?,
            k5: Inkling2P5Kernels::load(ctx)?,
            k6: None,
            kp: None,
            k7: None,
            k8: None,
            k9: None,
            k10: None,
            k11: None,
        })
    }

    /// [`EngineKernels::load`] and the Phase 6 modules (the turbo step's and
    /// its batched prefill's), with the Phase 10 module (the prefill's
    /// tensor-core GEMMs).
    ///
    /// # Errors
    ///
    /// As the seven `load`s.
    pub fn load_turbo(ctx: &Context) -> Result<EngineKernels, Refusal> {
        Ok(EngineKernels {
            k6: Some(Inkling2P6Kernels::load(ctx)?),
            kp: Some(Inkling2P6pKernels::load(ctx)?),
            k10: Some(Inkling2P10Kernels::load(ctx)?),
            ..EngineKernels::load(ctx)?
        })
    }

    /// [`EngineKernels::load_turbo`] and the Phase 8 module (its device word
    /// copy takes and restores an engine's checkpoints): plain decoding
    /// with a warm prefix, no drafter.
    ///
    /// # Errors
    ///
    /// As the seven `load`s.
    pub fn load_turbo_with_p8(ctx: &Context) -> Result<EngineKernels, Refusal> {
        Ok(EngineKernels {
            k8: Some(Inkling2P8Kernels::load(ctx)?),
            ..EngineKernels::load_turbo(ctx)?
        })
    }

    /// [`EngineKernels::load_turbo_with_p8`] and the Phase 7, 9 and 11
    /// modules (speculative decoding with the `dspark` drafter, linear or
    /// by trees).
    ///
    /// # Errors
    ///
    /// As the ten `load`s.
    pub fn load_speculative(ctx: &Context) -> Result<EngineKernels, Refusal> {
        Ok(EngineKernels {
            k7: Some(Inkling2P7Kernels::load(ctx)?),
            k9: Some(Inkling2P9Kernels::load(ctx)?),
            k11: Some(Inkling2P11Kernels::load(ctx)?),
            ..EngineKernels::load_turbo_with_p8(ctx)?
        })
    }
}

#[derive(Debug)]
enum DevProj {
    Q8(Q8Matrix),
    Bf16(Bf16Matrix),
}

impl DevProj {
    fn upload(ctx: &Context, p: &HostProj) -> Result<DevProj, Refusal> {
        Ok(match p {
            HostProj::Q8(m) => DevProj::Q8(Q8Matrix::upload(ctx, m)?),
            HostProj::Bf16(m) => DevProj::Bf16(bf16_up(ctx, m)?),
        })
    }
}

fn bf16_up(ctx: &Context, m: &Bf16Host) -> Result<Bf16Matrix, Refusal> {
    Bf16Matrix::upload(ctx, m.rows, m.k, &m.bits)
}

#[derive(Debug)]
struct GateDev {
    down: Bf16Matrix,
    gain: Bf16Matrix,
    forget: Bf16Matrix,
}

#[derive(Debug)]
struct LayerDev {
    attn_norm: [DeviceSlice<f32>; 3],
    attn_query: Option<DeviceSlice<f32>>,
    wo: DevProj,
    rel_scale: DeviceSlice<f32>,
    rel_proj: DeviceSlice<f32>,
    q_scale: DeviceSlice<f32>,
    k_conv: DeviceSlice<f32>,
    v_conv: DeviceSlice<f32>,
    attn_conv: DeviceSlice<f32>,
    ffn_conv: DeviceSlice<f32>,
    ffn_query: DeviceSlice<f32>,
    ffn_norm: DeviceSlice<f32>,
    router: Bf16Matrix,
    router_bias: Option<DeviceSlice<f32>>,
    form: LayerForm,
    messages: Option<(DeviceSlice<f32>, GatesDev)>,
}

/// A layer's projections and experts as one of the two steps reads them.
#[derive(Debug)]
enum LayerForm {
    /// Phases 4 and 5: each projection its own matrix, the experts in
    /// Phase 4 or 5's layout.
    Separate(Box<SeparateDev>),
    /// Phase 6 ([`engine6`]): the projections fused by format, the experts
    /// relaid out.
    Turbo(Box<engine6::TurboDev>),
}

#[derive(Debug)]
struct SeparateDev {
    wq: DevProj,
    wk: DevProj,
    wv: DevProj,
    wr: DevProj,
    w_sink: Bf16Matrix,
    w_gate: DevProj,
    k_taps: Option<Bf16Matrix>,
    v_taps: Option<Bf16Matrix>,
    experts: ExpertsDev,
}

/// A loop layer's four controller gates.
#[derive(Debug)]
enum GatesDev {
    /// Each gate's down, gain and forget matrices (Phases 4 and 5).
    Separate(Box<[GateDev; 4]>),
    /// The four stacked: down `[4, rank, 2 hidden]`, gain and forget `[4,
    /// hidden, rank]` (BF16 bits, Phase 6's input stage).
    Stacked {
        down: DeviceSlice<u16>,
        gain: DeviceSlice<u16>,
        forget: DeviceSlice<u16>,
    },
}

/// A layer's routed experts on the device.
#[derive(Debug)]
enum ExpertsDev {
    /// Phase 4's NVFP4 banks.
    Nvfp4 {
        gate: Nvfp4Bank,
        up: Nvfp4Bank,
        down: Nvfp4Bank,
    },
    /// Phase 5's low-bit banks (w13 gate rows first).
    LowBit { w13: LowBitBank, w2: LowBitBank },
}

/// Where the token embedding lives.
#[derive(Debug)]
enum EmbedDev {
    /// The whole BF16 table in device memory.
    Device(Bf16Matrix),
    /// The BF16 table in host memory (`[vocab, hidden]` bits): each step
    /// uploads its token's row (`hidden * 2` bytes) and nothing of it takes
    /// device memory.
    Host(Vec<u16>),
}

/// Device bytes by part, from each buffer's size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WeightBytes {
    /// The routed experts' banks.
    pub experts: usize,
    /// Every layer's other tensors (attention, convolutions, norms, router,
    /// controller), the residual queries and the final norm.
    pub shared: usize,
    /// The head.
    pub head: usize,
    /// The embedding in device memory (0 when it is kept on the host).
    pub embed_device: usize,
    /// The embedding kept in host memory.
    pub embed_host: usize,
}

/// An Inkling2 decoder's weights in device memory (shareable by engines).
#[derive(Debug)]
pub struct Inkling2DeviceWeights {
    embed: EmbedDev,
    embed_norm: DeviceSlice<f32>,
    layers: Vec<LayerDev>,
    output_query: DeviceSlice<f32>,
    output_norm: DeviceSlice<f32>,
    lm_head: DevProj,
    head_rows: usize,
    ones: DeviceSlice<f32>,
    bytes: usize,
    parts: WeightBytes,
}

impl Inkling2DeviceWeights {
    /// Upload `host` (checked against `cfg`'s shapes).
    ///
    /// # Errors
    ///
    /// `Shape` for weights of other shapes; as the uploads.
    pub fn upload(
        ctx: &Context,
        cfg: &Inkling2ArchConfig,
        host: &Inkling2HostWeights,
    ) -> Result<Inkling2DeviceWeights, Refusal> {
        Inkling2DeviceWeights::upload_as(ctx, cfg, host, false)
    }

    /// [`Inkling2DeviceWeights::upload`], keeping the embedding in host
    /// memory when `host_embedding` is set (as
    /// [`Inkling2DeviceWeights::load_blackwell`] does: each step uploads
    /// its token's row, so the engine needs the cursor mode).
    ///
    /// # Errors
    ///
    /// As [`Inkling2DeviceWeights::upload`].
    pub fn upload_as(
        ctx: &Context,
        cfg: &Inkling2ArchConfig,
        host: &Inkling2HostWeights,
        host_embedding: bool,
    ) -> Result<Inkling2DeviceWeights, Refusal> {
        Inkling2DeviceWeights::upload_form(ctx, cfg, host, host_embedding, None)
    }

    /// [`Inkling2DeviceWeights::upload_as`] in the turbo step's form: each
    /// layer's attention projections fused by format, the controller gates
    /// stacked, and the low-bit experts relaid out on the device by `k6`
    /// (an engine over these weights runs only the turbo step, and only in
    /// the cursor mode).
    ///
    /// # Errors
    ///
    /// `Shape` for NVFP4 experts; as [`Inkling2DeviceWeights::upload`].
    pub fn upload_turbo(
        ctx: &Context,
        k6: &Inkling2P6Kernels,
        cfg: &Inkling2ArchConfig,
        host: &Inkling2HostWeights,
        host_embedding: bool,
    ) -> Result<Inkling2DeviceWeights, Refusal> {
        Inkling2DeviceWeights::upload_form(ctx, cfg, host, host_embedding, Some(k6))
    }

    fn upload_form(
        ctx: &Context,
        cfg: &Inkling2ArchConfig,
        host: &Inkling2HostWeights,
        host_embedding: bool,
        turbo: Option<&Inkling2P6Kernels>,
    ) -> Result<Inkling2DeviceWeights, Refusal> {
        cfg.validate()?;
        check_shapes(cfg, host)?;
        let (free_before, _) = ctx.memory()?;
        let up = |v: &[f32]| DeviceSlice::upload(ctx, v);
        let stream = ctx.stream()?;
        let mut layers = Vec::with_capacity(host.layers.len());
        for l in &host.layers {
            layers.push(match turbo {
                None => layer_up(ctx, cfg, l)?,
                Some(k6) => engine6::layer_up_turbo(ctx, k6, &stream, cfg, l)?,
            });
        }
        let weights = Inkling2DeviceWeights {
            embed: if host_embedding {
                EmbedDev::Host(host.embed.bits.clone())
            } else {
                EmbedDev::Device(bf16_up(ctx, &host.embed)?)
            },
            embed_norm: up(&host.embed_norm)?,
            layers,
            output_query: up(&host.output_query)?,
            output_norm: up(&host.output_norm)?,
            lm_head: DevProj::upload(ctx, &host.lm_head)?,
            head_rows: host.lm_head.dims().0,
            ones: up(&vec![1.0; cfg.hidden])?,
            bytes: 0,
            parts: WeightBytes::default(),
        };
        let (free_after, _) = ctx.memory()?;
        Ok(Inkling2DeviceWeights {
            bytes: free_before.saturating_sub(free_after),
            ..weights
        })
    }

    /// Device memory the upload took (the driver's free-memory drop, so
    /// allocation granularity included).
    #[must_use]
    pub const fn device_bytes(&self) -> usize {
        self.bytes
    }

    /// Device bytes by part (each buffer's own size; the embedding kept on
    /// the host counted apart).
    #[must_use]
    pub const fn parts(&self) -> WeightBytes {
        self.parts
    }

    /// Rows the head projects (the logits a step produces).
    #[must_use]
    pub const fn head_rows(&self) -> usize {
        self.head_rows
    }

    /// Whether these are the turbo step's weights
    /// ([`Inkling2DeviceWeights::upload_turbo`]).
    #[must_use]
    pub fn is_turbo(&self) -> bool {
        self.layers
            .first()
            .is_some_and(|l| matches!(l.form, LayerForm::Turbo(_)))
    }
}

/// A safetensors file of a Blackwell checkpoint, read a tensor at a time.
pub(crate) type Shard = SafetensorsShard<std::io::BufReader<std::fs::File>>;

/// The tensor `name`'s dtype, shape and bytes, refused unless its shape is
/// `dims` and its dtype one of `dtypes`.
pub(crate) fn st_read(
    sh: &mut Shard,
    name: &str,
    dtypes: &[SafeDtype],
    dims: &[usize],
) -> Result<(SafeDtype, Vec<u8>), Refusal> {
    let t = sh
        .header()
        .tensor(name)
        .map_err(|_| bad(format!("{name} is missing")))?;
    let (d, s) = (t.dtype(), t.shape().to_vec());
    if !dtypes.contains(&d) || s != dims {
        let want: Vec<&str> = dtypes.iter().map(|d| d.name()).collect();
        return Err(bad(format!(
            "{name}: {} {s:?}, expected {} {dims:?}",
            d.name(),
            want.join(" or ")
        )));
    }
    Ok((d, sh.read_tensor_bytes(name)?))
}

/// An `F32` or `BF16` tensor widened to `f32` (the checkpoint stores its
/// norms, convolutions and clip scales as BF16, its queries as F32).
pub(crate) fn st_f32(sh: &mut Shard, name: &str, dims: &[usize]) -> Result<Vec<f32>, Refusal> {
    let (d, raw) = st_read(sh, name, &[SafeDtype::F32, SafeDtype::BF16], dims)?;
    Ok(if d == SafeDtype::F32 {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    } else {
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|b| super::bf16_to_f32(u16::from_le_bytes(*b)))
            .collect()
    })
}

/// A `BF16` matrix.
pub(crate) fn st_bf16(
    sh: &mut Shard,
    name: &str,
    rows: usize,
    k: usize,
) -> Result<Bf16Host, Refusal> {
    let (_, raw) = st_read(sh, name, &[SafeDtype::BF16], &[rows, k])?;
    Ok(Bf16Host {
        rows,
        k,
        bits: raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect(),
    })
}

/// A projection `stem` as stored: affine `q8_0` (`{stem}.q8.q` `U8 [rows,
/// k]`, `.q8.scales` and `.q8.biases` `BF16 [rows, k / 64]`, as the
/// repacker's `--attn-quant q8` writes it), else `{stem}.weight` BF16.
pub(crate) fn st_proj(
    sh: &mut Shard,
    stem: &str,
    rows: usize,
    k: usize,
) -> Result<HostProj, Refusal> {
    let q_name = format!("{stem}.q8.q");
    if sh.header().tensor(&q_name).is_err() {
        return st_bf16(sh, &format!("{stem}.weight"), rows, k).map(HostProj::Bf16);
    }
    if !k.is_multiple_of(64) {
        return Err(bad(format!("{stem}: q8_0 over {k} columns")));
    }
    let (_, q) = st_read(sh, &q_name, &[SafeDtype::U8], &[rows, k])?;
    let mut half = |part: &str| -> Result<Vec<u16>, Refusal> {
        let (_, raw) = st_read(
            sh,
            &format!("{stem}.q8.{part}"),
            &[SafeDtype::BF16],
            &[rows, k / 64],
        )?;
        Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect())
    };
    let scales = half("scales")?;
    let biases = half("biases")?;
    Q8HostMatrix::new(rows, k, q, scales, biases).map(HostProj::Q8)
}

/// A `U32` tensor's words.
fn st_words(sh: &mut Shard, name: &str, dims: &[usize]) -> Result<Vec<u32>, Refusal> {
    let (_, raw) = st_read(sh, name, &[SafeDtype::U32], dims)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect())
}

/// A fixed convolution's `[channels, 1, taps]` as `[taps, channels]`
/// (`graph/weights.rs` `short_conv`: squeeze, transpose).
fn st_fixed_conv(
    sh: &mut Shard,
    name: &str,
    channels: usize,
    taps: usize,
) -> Result<Vec<f32>, Refusal> {
    let w = st_f32(sh, name, &[channels, 1, taps])?;
    Ok((0..taps * channels)
        .map(|i| w[(i % channels) * taps + i / channels])
        .collect())
}

/// One layer of a slipstone checkpoint (`layer-NN.safetensors`, the
/// published names, `graph/weights.rs` `layer`, `attention`, `short_conv`,
/// `expert_bank`), with `globals` for its residual queries and the loop's
/// cross-pass query rows `cross`.
pub(crate) fn blackwell_layer(
    cfg: &Inkling2ArchConfig,
    i: usize,
    sh: &mut Shard,
    globals: &mut Shard,
    cross: Option<&(Vec<f32>, Vec<f32>)>,
) -> Result<Inkling2LayerHost, Refusal> {
    let h = cfg.hidden;
    let (heads, kvh) = (cfg.num_q_heads, cfg.num_kv_heads);
    let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
    let taps = cfg.conv_taps;
    let p = "model.llm.";
    let l = format!("{p}layers.{i}.");
    let a = format!("{l}attn.");
    let local = cfg.local(i);
    let attn_norm = if local {
        let one = st_f32(sh, &format!("{l}attn_norm.weight"), &[h])?;
        [one.clone(), one.clone(), one]
    } else {
        [
            st_f32(sh, &format!("{l}q_input_norm.weight"), &[h])?,
            st_f32(sh, &format!("{l}k_input_norm.weight"), &[h])?,
            st_f32(sh, &format!("{l}v_input_norm.weight"), &[h])?,
        ]
    };
    let attn_query = if i == 0 {
        None
    } else if local {
        Some(
            st_f32(
                globals,
                &format!("{p}attn_res.attn_queries.{}", i - 1),
                &[h],
            )?
            .repeat(3),
        )
    } else {
        Some(st_f32(
            globals,
            &format!("{p}attn_res.attn_queries.{}", i - 1),
            &[3, h],
        )?)
    };
    let proj = |sh: &mut Shard, name: &str, rows: usize, k: usize| {
        st_proj(sh, &format!("{a}{name}"), rows, k)
    };
    let d_rel = cfg.rel_dim;
    let (k_conv, k_taps, v_conv, v_taps) = if local {
        (
            st_fixed_conv(sh, &format!("{a}k_sconv.weight"), kvw, taps)?,
            None,
            st_fixed_conv(sh, &format!("{a}v_sconv.weight"), kvw, taps)?,
            None,
        )
    } else {
        (
            st_f32(sh, &format!("{a}k_sconv.static_w"), &[taps, kvw])?,
            Some(st_bf16(
                sh,
                &format!("{a}k_sconv.weight_proj"),
                kvh * taps,
                h,
            )?),
            st_f32(sh, &format!("{a}v_sconv.static_w"), &[taps, kvw])?,
            Some(st_bf16(
                sh,
                &format!("{a}v_sconv.weight_proj"),
                kvh * taps,
                h,
            )?),
        )
    };
    // graph/weights.rs: use_gate_bias makes the router bias required.
    let router_bias = Some(st_f32(
        sh,
        &format!("{l}mlp.gate.bias"),
        &[cfg.num_experts],
    )?);
    let (e, f) = (cfg.num_experts, cfg.expert_ffn);
    let g = super::p5::LOWBIT_GROUP;
    let scheme = sh
        .header()
        .metadata()
        .iter()
        .find(|(k, _)| k == "experts")
        .and_then(|(_, v)| LowBits::from_name(v))
        .ok_or_else(|| bad(format!("layer {i}: no experts precision in the metadata")))?;
    let rows_first = sh
        .header()
        .metadata()
        .iter()
        .any(|(k, v)| k == "w13_rows" && v == "gate_then_up");
    if !rows_first {
        return Err(bad(format!("layer {i}: w13 not stored gate rows first")));
    }
    let words = scheme.words();
    let lowbit = LowBitLayerHost {
        bits: scheme,
        experts: e,
        w13_qw: st_words(
            sh,
            &format!("{l}mlp.experts.w13.qw"),
            &[e, 2 * f, h / g * words],
        )?,
        w13_sb: st_words(sh, &format!("{l}mlp.experts.w13.sb"), &[e, 2 * f, h / g])?,
        w2_qw: st_words(sh, &format!("{l}mlp.experts.w2.qw"), &[e, h, f / g * words])?,
        w2_sb: st_words(sh, &format!("{l}mlp.experts.w2.sb"), &[e, h, f / g])?,
    };
    let messages = if cfg.loop_layer(i) {
        let r = cfg.gate_rank;
        let mut gates = Vec::with_capacity(4);
        for name in ["attn", "k", "v", "mlp"] {
            let stem = format!("{l}controllers.{name}.");
            gates.push(GateHost {
                down: st_bf16(sh, &format!("{stem}down_weight"), r, 2 * h)?,
                gain: st_bf16(sh, &format!("{stem}gain_weight"), h, r)?,
                forget: st_bf16(sh, &format!("{stem}forget_weight"), h, r)?,
            });
        }
        // graph/weights.rs: row 2 (i - start) of the cross-pass queries
        // (attn), two of the kv queries (k, v), and the next query row (mlp).
        let row = 2 * (i - cfg.loop_start);
        let (q, kv) = cross.ok_or_else(|| bad("no cross-pass queries"))?;
        let mut queries = Vec::with_capacity(4 * h);
        queries.extend_from_slice(&q[row * h..(row + 1) * h]);
        queries.extend_from_slice(&kv[row * h..(row + 2) * h]);
        queries.extend_from_slice(&q[(row + 1) * h..(row + 2) * h]);
        let gates: [GateHost; 4] = gates.try_into().map_err(|_| bad("four controller gates"))?;
        Some((queries, gates))
    } else {
        None
    };
    Ok(Inkling2LayerHost {
        attn_norm,
        attn_query,
        wq: proj(sh, "wq_du", qw, h)?,
        wk: proj(sh, "wk_dv", kvw, h)?,
        wv: proj(sh, "wv_dv", kvw, h)?,
        wo: proj(sh, "wo_ud", h, qw)?,
        wr: proj(sh, "wr_du", heads * d_rel, h)?,
        rel_scale: st_f32(sh, &format!("{a}rel_l2_clip.scale"), &[heads, d_rel])?,
        rel_proj: st_f32(
            sh,
            &format!("{a}rel_logits_proj.proj"),
            &[d_rel, cfg.rel_range(local)],
        )?,
        w_sink: st_bf16(sh, &format!("{a}attn_sink_proj.weight"), heads, h)?,
        w_gate: proj(sh, "gate_attn", qw, h)?,
        q_scale: st_f32(sh, &format!("{a}q_l2_clip.scale"), &[heads, HEAD_DIM])?,
        k_conv,
        k_taps,
        v_conv,
        v_taps,
        attn_conv: st_fixed_conv(sh, &format!("{l}attn_sconv.weight"), h, taps)?,
        ffn_conv: st_fixed_conv(sh, &format!("{l}mlp_sconv.weight"), h, taps)?,
        ffn_query: st_f32(globals, &format!("{p}attn_res.mlp_queries.{i}"), &[h])?,
        ffn_norm: st_f32(sh, &format!("{l}mlp_norm.weight"), &[h])?,
        router: st_bf16(sh, &format!("{l}mlp.gate.weight"), e, h)?,
        router_bias,
        gate_bank: Vec::new(),
        up_bank: Vec::new(),
        down_bank: Vec::new(),
        lowbit: Some(lowbit),
        messages,
    })
}

fn host_proj_bytes(p: &HostProj) -> usize {
    match p {
        HostProj::Q8(m) => m.q().len() + 2 * (m.scales().len() + m.biases().len()),
        HostProj::Bf16(m) => 2 * m.bits.len(),
    }
}

fn layer_shared_bytes(l: &Inkling2LayerHost) -> usize {
    let f = |v: &[f32]| 4 * v.len();
    let b = |m: &Bf16Host| 2 * m.bits.len();
    l.attn_norm.iter().map(|v| f(v)).sum::<usize>()
        + l.attn_query.as_deref().map_or(0, f)
        + [&l.wq, &l.wk, &l.wv, &l.wo]
            .iter()
            .map(|p| host_proj_bytes(p))
            .sum::<usize>()
        + host_proj_bytes(&l.wr)
        + f(&l.rel_scale)
        + f(&l.rel_proj)
        + b(&l.w_sink)
        + host_proj_bytes(&l.w_gate)
        + f(&l.q_scale)
        + f(&l.k_conv)
        + f(&l.v_conv)
        + l.k_taps.as_ref().map_or(0, b)
        + l.v_taps.as_ref().map_or(0, b)
        + f(&l.attn_conv)
        + f(&l.ffn_conv)
        + f(&l.ffn_query)
        + f(&l.ffn_norm)
        + b(&l.router)
        + l.router_bias.as_deref().map_or(0, f)
        + l.messages.as_ref().map_or(0, |(q, g)| {
            f(q) + g
                .iter()
                .map(|g| b(&g.down) + b(&g.gain) + b(&g.forget))
                .sum::<usize>()
        })
}

impl Inkling2DeviceWeights {
    /// Load a slipstone checkpoint directory (written by
    /// `slipstone repack`: `globals.safetensors` and one
    /// `layer-NN.safetensors` a layer) a layer at a time, each checked
    /// against `cfg` and uploaded before the next is read: the low-bit
    /// expert banks, every other layer tensor as stored (BF16 matrices, the
    /// rest widened to f32), the `q8_0` head over its rows, and the BF16
    /// embedding kept in host memory (each step uploads one row).
    ///
    /// # Errors
    ///
    /// `Shape` naming a missing tensor, one of another dtype or shape, a
    /// layer without its precision, or weights of other shapes than `cfg`;
    /// as the readers and the uploads.
    pub fn load_blackwell(
        ctx: &Context,
        cfg: &Inkling2ArchConfig,
        dir: &Path,
        progress: &mut dyn FnMut(usize),
    ) -> Result<Inkling2DeviceWeights, Refusal> {
        Inkling2DeviceWeights::load_blackwell_as(ctx, cfg, dir, None, progress)
    }

    /// [`Inkling2DeviceWeights::load_blackwell`] in the turbo step's form
    /// ([`Inkling2DeviceWeights::upload_turbo`]).
    ///
    /// # Errors
    ///
    /// As [`Inkling2DeviceWeights::load_blackwell`].
    pub fn load_blackwell_turbo(
        ctx: &Context,
        k6: &Inkling2P6Kernels,
        cfg: &Inkling2ArchConfig,
        dir: &Path,
        progress: &mut dyn FnMut(usize),
    ) -> Result<Inkling2DeviceWeights, Refusal> {
        Inkling2DeviceWeights::load_blackwell_as(ctx, cfg, dir, Some(k6), progress)
    }

    fn load_blackwell_as(
        ctx: &Context,
        cfg: &Inkling2ArchConfig,
        dir: &Path,
        turbo: Option<&Inkling2P6Kernels>,
        progress: &mut dyn FnMut(usize),
    ) -> Result<Inkling2DeviceWeights, Refusal> {
        cfg.validate()?;
        let stream = ctx.stream()?;
        let (free_before, _) = ctx.memory()?;
        let h = cfg.hidden;
        let p = "model.llm.";
        let mut globals = SafetensorsShard::open(&dir.join("globals.safetensors"))?;
        let cross = if cfg.loops() {
            let rows = 2 * (cfg.loop_end - cfg.loop_start);
            Some((
                st_f32(
                    &mut globals,
                    &format!("{p}middle_cycle_cross_pass_queries"),
                    &[rows, h],
                )?,
                st_f32(
                    &mut globals,
                    &format!("{p}middle_cycle_cross_pass_kv_queries"),
                    &[rows, h],
                )?,
            ))
        } else {
            None
        };
        let mut parts = WeightBytes::default();
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let mut sh = SafetensorsShard::open(&dir.join(format!("layer-{i:02}.safetensors")))?;
            let l = blackwell_layer(cfg, i, &mut sh, &mut globals, cross.as_ref())?;
            if !check_layer(cfg, i, &l) {
                return Err(bad(format!(
                    "layer {i}: weights of other shapes than the config's"
                )));
            }
            parts.shared += layer_shared_bytes(&l);
            if let Some(b) = &l.lowbit {
                parts.experts +=
                    4 * (b.w13_qw.len() + b.w13_sb.len() + b.w2_qw.len() + b.w2_sb.len());
            }
            layers.push(match turbo {
                None => layer_up(ctx, cfg, &l)?,
                Some(k6) => engine6::layer_up_turbo(ctx, k6, &stream, cfg, &l)?,
            });
            drop(l);
            progress(i);
        }
        let head_rows = globals
            .header()
            .tensor(&format!("{p}unembed.q8.q"))
            .map_err(|_| bad("unembed.q8.q is missing"))?
            .shape()
            .first()
            .copied()
            .unwrap_or(0);
        if head_rows == 0 || head_rows > cfg.vocab_size {
            return Err(bad(format!(
                "a head of {head_rows} rows over {} tokens",
                cfg.vocab_size
            )));
        }
        let groups = h / 64;
        let (_, q) = st_read(
            &mut globals,
            &format!("{p}unembed.q8.q"),
            &[SafeDtype::U8],
            &[head_rows, h],
        )?;
        let half = |sh: &mut Shard, name: &str| -> Result<Vec<u16>, Refusal> {
            let (_, raw) = st_read(sh, name, &[SafeDtype::BF16], &[head_rows, groups])?;
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect())
        };
        let scales = half(&mut globals, &format!("{p}unembed.q8.scales"))?;
        let biases = half(&mut globals, &format!("{p}unembed.q8.biases"))?;
        let head = Q8HostMatrix::new(head_rows, h, q, scales, biases)?;
        parts.head = head.q().len() + 2 * (head.scales().len() + head.biases().len());
        let lm_head = DevProj::Q8(Q8Matrix::upload(ctx, &head)?);
        drop(head);
        let embed = st_bf16(&mut globals, &format!("{p}embed.weight"), cfg.vocab_size, h)?;
        parts.embed_host = 2 * embed.bits.len();
        let small = |sh: &mut Shard, name: &str| st_f32(sh, &format!("{p}{name}"), &[h]);
        let embed_norm = small(&mut globals, "embed_norm.weight")?;
        let output_query = small(&mut globals, "attn_res.output_query")?;
        let output_norm = small(&mut globals, "norm.weight")?;
        parts.shared += 4 * 3 * h;
        let up = |v: &[f32]| DeviceSlice::upload(ctx, v);
        let weights = Inkling2DeviceWeights {
            embed: EmbedDev::Host(embed.bits),
            embed_norm: up(&embed_norm)?,
            layers,
            output_query: up(&output_query)?,
            output_norm: up(&output_norm)?,
            lm_head,
            head_rows,
            ones: up(&vec![1.0; h])?,
            bytes: 0,
            parts,
        };
        let (free_after, _) = ctx.memory()?;
        Ok(Inkling2DeviceWeights {
            bytes: free_before.saturating_sub(free_after),
            ..weights
        })
    }
}

/// A number field of a JSON object.
fn json_num(m: &[(String, slipstone_text::go_json::Json)], key: &str) -> Result<f64, Refusal> {
    use slipstone_text::go_json::Json;
    match m.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v) {
        Some(Json::Number(n)) => n
            .parse::<f64>()
            .map_err(|_| bad(format!("config: {key} = {n}"))),
        _ => Err(bad(format!("config: no number {key}"))),
    }
}

fn json_usize(m: &[(String, slipstone_text::go_json::Json)], key: &str) -> Result<usize, Refusal> {
    let v = json_num(m, key)?;
    if v >= 0.0 && v.fract() == 0.0 && v < 9.0e15 {
        #[allow(
            clippy::cast_sign_loss,
            reason = "checked non-negative and integral first"
        )]
        Ok(v as usize)
    } else {
        Err(bad(format!("config: {key} = {v}, not a count")))
    }
}

fn json_bool(m: &[(String, slipstone_text::go_json::Json)], key: &str) -> Result<bool, Refusal> {
    use slipstone_text::go_json::Json;
    match m.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v) {
        Some(Json::Bool(b)) => Ok(*b),
        _ => Err(bad(format!("config: no bool {key}"))),
    }
}

impl Inkling2ArchConfig {
    /// Inkling 2 Mini's decode shape from its `config.json` (`text_config`,
    /// `graph/config.rs` `TextConfig`), with `kv_capacity` positions per
    /// global cache and `splits` split-K pieces; also the unpadded
    /// vocabulary (the head's rows). Refuses what this engine does not
    /// build: shared experts, Q or O biases, a gate without its bias, a
    /// value norm with a weight, or sliding-window layers of another head
    /// shape (`swa_*`).
    ///
    /// # Errors
    ///
    /// `Shape` for text that is not JSON, a missing or bad field, or one of
    /// those refusals; as [`Inkling2ArchConfig::validate`].
    pub fn from_config_json(
        text: &str,
        kv_capacity: usize,
        splits: u32,
    ) -> Result<(Inkling2ArchConfig, usize), Refusal> {
        use slipstone_text::go_json::{Json, parse};
        let json = parse(text).map_err(|e| bad(format!("config.json: {}", e.0)))?;
        let Json::Object(top) = &json else {
            return Err(bad("config.json: not an object"));
        };
        let obj = |m: &[(String, Json)], key: &str| -> Result<Vec<(String, Json)>, Refusal> {
            match m.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v) {
                Some(Json::Object(o)) => Ok(o.clone()),
                _ => Err(bad(format!("config: no object {key}"))),
            }
        };
        let t = obj(top, "text_config")?;
        let lc = obj(&t, "loop_config")?;
        let layers = json_usize(&t, "num_hidden_layers")?;
        let Some(Json::Array(ids)) = t
            .iter()
            .rev()
            .find(|(k, _)| k == "local_layer_ids")
            .map(|(_, v)| v)
        else {
            return Err(bad("config: no local_layer_ids"));
        };
        let mut pattern = vec![false; layers];
        for id in ids {
            let Json::Number(n) = id else {
                return Err(bad("config: local_layer_ids holds a non-number"));
            };
            let i: usize = n
                .parse()
                .map_err(|_| bad(format!("config: local layer {n}")))?;
            *pattern
                .get_mut(i)
                .ok_or_else(|| bad(format!("config: local layer {i} past the layers")))? = true;
        }
        let refuse = [
            (json_usize(&t, "n_shared_experts")? != 0, "shared experts"),
            (
                json_bool(&t, "q_bias")? || json_bool(&t, "o_bias")?,
                "Q or O biases",
            ),
            (
                !json_bool(&t, "use_gate_bias")?,
                "a router without its bias",
            ),
            (
                !json_bool(&t, "use_value_norm_no_gamma")?,
                "a value norm with a weight",
            ),
            (json_bool(&lc, "is_varloop")?, "a variable loop"),
            (
                json_usize(&t, "swa_head_dim")? != json_usize(&t, "head_dim")?
                    || json_usize(&t, "swa_num_attention_heads")?
                        != json_usize(&t, "num_attention_heads")?
                    || json_usize(&t, "swa_num_key_value_heads")?
                        != json_usize(&t, "num_key_value_heads")?,
                "sliding-window layers of another head shape",
            ),
        ];
        if let Some((_, what)) = refuse.iter().find(|(r, _)| *r) {
            return Err(bad(format!("config: {what} (not built)")));
        }
        let f = |m: &[(String, Json)], k: &str| json_num(m, k).map(|v| v as f32);
        let cfg = Inkling2ArchConfig {
            hidden: json_usize(&t, "hidden_size")?,
            num_layers: layers,
            loop_start: json_usize(&lc, "core_start")?,
            loop_end: json_usize(&lc, "core_end")?,
            loop_count: json_usize(&lc, "num_passes")?,
            num_q_heads: json_usize(&t, "num_attention_heads")?,
            num_kv_heads: json_usize(&t, "num_key_value_heads")?,
            head_dim: json_usize(&t, "head_dim")?,
            sliding_window: json_usize(&t, "sliding_window_size")?,
            sliding_window_pattern: pattern,
            conv_taps: json_usize(&t, "sconv_kernel_size")?,
            num_experts: json_usize(&t, "n_routed_experts")?,
            top_k: json_usize(&t, "num_experts_per_tok")?,
            expert_ffn: json_usize(&t, "intermediate_size")?,
            attn_res_block_size: json_usize(&t, "n_layers_per_attn_res_block")?,
            final_logit_softcapping: f(&t, "final_logit_softcapping")?,
            vocab_size: json_usize(&t, "vocab_size")?,
            kv_capacity,
            rel_distances: json_usize(&t, "rel_extent")?,
            rel_dim: json_usize(&t, "d_rel")?,
            rel_clip: f(&t, "rel_l2_clip_threshold")?,
            gate_rank: json_usize(&lc, "gate_rank")?,
            norm_eps: f(&t, "rms_norm_eps")?,
            qk_clip: f(&t, "qk_l2_clip_threshold")?,
            log_floor: f(&t, "log_scaling_n_floor")?,
            log_alpha: f(&t, "log_scaling_alpha")?,
            route_scale: f(&t, "route_scale")?,
            gate_cap: f(&t, "mlp_gate_softcap")?,
            up_cap: f(&t, "mlp_up_softcap")?,
            normalize_residual_values: json_bool(&t, "attn_res_normalize_values")?,
            splits,
        };
        cfg.validate()?;
        let unpadded = json_usize(&t, "unpadded_vocab_size")?;
        if unpadded == 0 || unpadded > cfg.vocab_size {
            return Err(bad(format!("config: unpadded_vocab_size {unpadded}")));
        }
        Ok((cfg, unpadded))
    }
}

/// One layer's weights uploaded (its shapes checked first by the caller).
fn layer_up(
    ctx: &Context,
    cfg: &Inkling2ArchConfig,
    l: &Inkling2LayerHost,
) -> Result<LayerDev, Refusal> {
    let up = |v: &[f32]| DeviceSlice::upload(ctx, v);
    let messages = match &l.messages {
        Some((q, g)) => {
            let gate = |g: &GateHost| -> Result<GateDev, Refusal> {
                Ok(GateDev {
                    down: bf16_up(ctx, &g.down)?,
                    gain: bf16_up(ctx, &g.gain)?,
                    forget: bf16_up(ctx, &g.forget)?,
                })
            };
            Some((
                up(q)?,
                GatesDev::Separate(Box::new([
                    gate(&g[0])?,
                    gate(&g[1])?,
                    gate(&g[2])?,
                    gate(&g[3])?,
                ])),
            ))
        }
        None => None,
    };
    let form = LayerForm::Separate(Box::new(SeparateDev {
        wq: DevProj::upload(ctx, &l.wq)?,
        wk: DevProj::upload(ctx, &l.wk)?,
        wv: DevProj::upload(ctx, &l.wv)?,
        wr: DevProj::upload(ctx, &l.wr)?,
        w_sink: bf16_up(ctx, &l.w_sink)?,
        w_gate: DevProj::upload(ctx, &l.w_gate)?,
        k_taps: l.k_taps.as_ref().map(|m| bf16_up(ctx, m)).transpose()?,
        v_taps: l.v_taps.as_ref().map(|m| bf16_up(ctx, m)).transpose()?,
        experts: experts_up(ctx, cfg, l)?,
    }));
    layer_common(ctx, l, form, messages)
}

/// A layer's tensors both forms share, around its `form` and `messages`.
fn layer_common(
    ctx: &Context,
    l: &Inkling2LayerHost,
    form: LayerForm,
    messages: Option<(DeviceSlice<f32>, GatesDev)>,
) -> Result<LayerDev, Refusal> {
    let up = |v: &[f32]| DeviceSlice::upload(ctx, v);
    Ok(LayerDev {
        attn_norm: [
            up(&l.attn_norm[0])?,
            up(&l.attn_norm[1])?,
            up(&l.attn_norm[2])?,
        ],
        attn_query: l.attn_query.as_deref().map(up).transpose()?,
        wo: DevProj::upload(ctx, &l.wo)?,
        rel_scale: up(&l.rel_scale)?,
        rel_proj: up(&l.rel_proj)?,
        q_scale: up(&l.q_scale)?,
        k_conv: up(&l.k_conv)?,
        v_conv: up(&l.v_conv)?,
        attn_conv: up(&l.attn_conv)?,
        ffn_conv: up(&l.ffn_conv)?,
        ffn_query: up(&l.ffn_query)?,
        ffn_norm: up(&l.ffn_norm)?,
        router: bf16_up(ctx, &l.router)?,
        router_bias: l.router_bias.as_deref().map(up).transpose()?,
        form,
        messages,
    })
}

/// A layer's experts uploaded: its low-bit banks, or its NVFP4 ones.
fn experts_up(
    ctx: &Context,
    cfg: &Inkling2ArchConfig,
    l: &Inkling2LayerHost,
) -> Result<ExpertsDev, Refusal> {
    let (e, f, h) = (cfg.num_experts, cfg.expert_ffn, cfg.hidden);
    Ok(match &l.lowbit {
        Some(b) => ExpertsDev::LowBit {
            w13: LowBitBank::upload_raw(ctx, b.bits, (e, 2 * f, h), &b.w13_qw, &b.w13_sb)?,
            w2: LowBitBank::upload_raw(ctx, b.bits, (e, h, f), &b.w2_qw, &b.w2_sb)?,
        },
        None => ExpertsDev::Nvfp4 {
            gate: Nvfp4Bank::upload(ctx, &l.gate_bank)?,
            up: Nvfp4Bank::upload(ctx, &l.up_bank)?,
            down: Nvfp4Bank::upload(ctx, &l.down_bank)?,
        },
    })
}

fn check_shapes(cfg: &Inkling2ArchConfig, w: &Inkling2HostWeights) -> Result<(), Refusal> {
    let h = cfg.hidden;
    let mut ok = w.layers.len() == cfg.num_layers
        && (w.embed.rows, w.embed.k) == (cfg.vocab_size, h)
        && {
            let (rows, k) = w.lm_head.dims();
            rows > 0 && rows <= cfg.vocab_size && k == h
        }
        && w.embed_norm.len() == h
        && w.output_query.len() == h
        && w.output_norm.len() == h;
    for (i, l) in w.layers.iter().enumerate() {
        ok &= check_layer(cfg, i, l);
    }
    if ok {
        Ok(())
    } else {
        Err(bad("Inkling2 weights of other shapes than the config's"))
    }
}

/// Whether layer `i`'s weights have `cfg`'s shapes.
fn check_layer(cfg: &Inkling2ArchConfig, i: usize, l: &Inkling2LayerHost) -> bool {
    let h = cfg.hidden;
    let (heads, kvh) = (cfg.num_q_heads, cfg.num_kv_heads);
    let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
    let taps = cfg.conv_taps;
    let bank = |b: &[Nvfp4HostMatrix], rows: usize, k: usize| {
        b.len() == cfg.num_experts && b.iter().all(|m| (m.rows(), m.k()) == (rows, k))
    };
    let bf = |m: &Bf16Host, rows: usize, k: usize| (m.rows, m.k) == (rows, k);
    l.attn_norm.iter().all(|n| n.len() == h)
        && l.attn_query.as_ref().map(Vec::len) == (i > 0).then_some(3 * h)
        && l.wq.dims() == (qw, h)
        && l.wk.dims() == (kvw, h)
        && l.wv.dims() == (kvw, h)
        && l.wo.dims() == (h, qw)
        && l.wr.dims() == (heads * cfg.rel_dim, h)
        && l.rel_scale.len() == heads * cfg.rel_dim
        && l.rel_proj.len() == cfg.rel_dim * cfg.rel_range(cfg.local(i))
        && bf(&l.w_sink, heads, h)
        && l.w_gate.dims() == (qw, h)
        && l.q_scale.len() == qw
        && l.k_conv.len() == taps * kvw
        && l.v_conv.len() == taps * kvw
        && l.k_taps.is_some() != cfg.local(i)
        && l.v_taps.is_some() != cfg.local(i)
        && l.k_taps.as_ref().is_none_or(|m| bf(m, kvh * taps, h))
        && l.v_taps.as_ref().is_none_or(|m| bf(m, kvh * taps, h))
        && l.attn_conv.len() == taps * h
        && l.ffn_conv.len() == taps * h
        && l.ffn_query.len() == h
        && l.ffn_norm.len() == h
        && bf(&l.router, cfg.num_experts, h)
        && l.router_bias
            .as_ref()
            .is_none_or(|b| b.len() == cfg.num_experts)
        && match &l.lowbit {
            None => {
                bank(&l.gate_bank, cfg.expert_ffn, h)
                    && bank(&l.up_bank, cfg.expert_ffn, h)
                    && bank(&l.down_bank, h, cfg.expert_ffn)
            }
            Some(b) => lowbit_ok(cfg, b),
        }
        && l.messages.is_some() == cfg.loop_layer(i)
        && l.messages.as_ref().is_none_or(|(q, g)| {
            q.len() == 4 * h
                && g.iter().all(|g| {
                    bf(&g.down, cfg.gate_rank, 2 * h)
                        && bf(&g.gain, h, cfg.gate_rank)
                        && bf(&g.forget, h, cfg.gate_rank)
                })
        })
}

/// Whether a low-bit layer's banks have the config's shapes.
fn lowbit_ok(cfg: &Inkling2ArchConfig, b: &LowBitLayerHost) -> bool {
    let (e, f, h) = (cfg.num_experts, cfg.expert_ffn, cfg.hidden);
    let g = super::p5::LOWBIT_GROUP;
    let words = b.bits.words();
    b.experts == e
        && h.is_multiple_of(g)
        && f.is_multiple_of(g)
        && b.w13_qw.len() == e * 2 * f * (h / g) * words
        && b.w13_sb.len() == e * 2 * f * (h / g)
        && b.w2_qw.len() == e * h * (f / g) * words
        && b.w2_sb.len() == e * h * (f / g)
}

#[derive(Clone, Copy, Debug)]
struct Span {
    first: usize,
    n: usize,
}

#[derive(Clone, Copy, Debug)]
enum AttnIn {
    /// The partial row itself (no blocks yet, or layer 0).
    Partial(usize),
    /// A mix of the blocks and the partial.
    Mix(Span),
}

#[derive(Clone, Copy, Debug)]
enum AfterAttn {
    /// A block boundary: the partial becomes a block and the attention's
    /// output the new partial (row `new`).
    Boundary { new: usize },
    /// Within a block: `new = partial + attention`.
    Add { partial: usize, new: usize },
}

#[derive(Clone, Copy, Debug)]
struct VisitOps {
    visit: LayerVisit,
    /// The partial row as the visit begins (`graph/model.rs`'s draft tap
    /// `state.partial`, after a loop pass's reset).
    tap_in: usize,
    messages: Option<Span>,
    attn_in: AttnIn,
    after: AfterAttn,
    ffn_mix: Span,
    ffn_partial: usize,
    ffn_new: usize,
}

/// The decode step's residual bookkeeping, fixed by the plan: which arena
/// rows each mix reads and each stage writes. Built once (on the host, no
/// launch), so a step is the same launches every token.
#[derive(Debug)]
struct Schedule {
    visits: Vec<VisitOps>,
    final_mix: Span,
    arena_rows: usize,
    rows: Vec<u32>,
}

fn schedule(cfg: &Inkling2ArchConfig, plan: &[LayerVisit]) -> Result<Schedule, Refusal> {
    let mut rows: Vec<u32> = Vec::new();
    let mut span = |list: &[usize]| -> Result<Span, Refusal> {
        let first = rows.len();
        for &r in list {
            rows.push(u32::try_from(r).map_err(|_| Refusal::Size)?);
        }
        Ok(Span {
            first,
            n: list.len(),
        })
    };
    let with = |blocks: &[usize], partial: usize| {
        let mut v = blocks.to_vec();
        v.push(partial);
        v
    };
    // Row 0 is the embedding.
    let mut blocks: Vec<usize> = Vec::new();
    let mut partial = 0_usize;
    let mut next = 1_usize;
    let mut prelude: Option<(Vec<usize>, usize)> = None;
    let mut previous: Vec<usize> = Vec::new();
    let mut visits = Vec::with_capacity(plan.len());
    for &visit in plan {
        if cfg.loops() && visit.layer == cfg.loop_start {
            if visit.pass == 0 {
                prelude = Some((blocks.clone(), partial));
            } else {
                let (pb, pp) = prelude
                    .clone()
                    .ok_or_else(|| bad("a loop pass before its prelude"))?;
                let skip = pb.len() + 1;
                previous = blocks.get(skip..).unwrap_or_default().to_vec();
                previous.push(partial);
                blocks = pb;
                partial = pp;
            }
        }
        let tap_in = partial;
        let messages = if visit.pass > 0 {
            Some(span(&previous)?)
        } else {
            None
        };
        let attn_in = if !blocks.is_empty() && visit.layer > 0 {
            AttnIn::Mix(span(&with(&blocks, partial))?)
        } else {
            AttnIn::Partial(partial)
        };
        let after = if visit.layer.is_multiple_of(cfg.attn_res_block_size) {
            blocks.push(partial);
            partial = next;
            next += 1;
            AfterAttn::Boundary { new: partial }
        } else {
            let a = AfterAttn::Add { partial, new: next };
            partial = next;
            next += 1;
            a
        };
        let ffn_mix = span(&with(&blocks, partial))?;
        let ffn_partial = partial;
        partial = next;
        next += 1;
        visits.push(VisitOps {
            visit,
            tap_in,
            messages,
            attn_in,
            after,
            ffn_mix,
            ffn_partial,
            ffn_new: partial,
        });
    }
    let final_mix = span(&with(&blocks, partial))?;
    Ok(Schedule {
        visits,
        final_mix,
        arena_rows: next,
        rows,
    })
}

/// A visit's KV cache.
#[derive(Debug)]
enum VisitCache {
    Q8(Q8KvCache),
    Q4(Q4KvCache),
}

impl VisitCache {
    const fn as_ref(&self) -> KvRef<'_> {
        match self {
            VisitCache::Q8(c) => KvRef::Q8(c),
            VisitCache::Q4(c) => KvRef::Q4(c),
        }
    }

    fn device_bytes(&self) -> usize {
        match self {
            VisitCache::Q8(c) => c.device_bytes(),
            VisitCache::Q4(c) => c.device_bytes(),
        }
    }
}

/// A global visit's KV cache precision (sliding-window rings stay `q8_0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPrecision {
    /// affine `q8_0` (Phase 3).
    Q8,
    /// affine q4 (Phase 5): 72 bytes a head and position for K and for V.
    Q4,
}

/// How an engine runs beyond its weights and shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineOptions {
    /// The global visits' cache precision.
    pub global_kv: KvPrecision,
    /// Read the position from the device cursor (Phase 5's cursor kernels),
    /// so one captured graph serves every position.
    pub cursor: bool,
    /// Split-K splits for the global visits (0: the config's `splits`, which
    /// the sliding-window visits use).
    pub global_splits: u32,
    /// Tokens a batched prefill step takes (0: a prompt runs as decode
    /// steps). The turbo plan only; each sliding-window ring then holds its
    /// window and one step more.
    pub prefill: usize,
}

impl EngineOptions {
    /// Phase 4's engine: `q8_0` caches, the position a launch parameter.
    #[must_use]
    pub const fn p4() -> EngineOptions {
        EngineOptions {
            global_kv: KvPrecision::Q8,
            cursor: false,
            global_splits: 0,
            prefill: 0,
        }
    }

    /// Phase 5's persistent-graph engine with `global_kv` caches.
    #[must_use]
    pub const fn persistent(global_kv: KvPrecision, global_splits: u32) -> EngineOptions {
        EngineOptions {
            global_kv,
            cursor: true,
            global_splits,
            prefill: 0,
        }
    }

    /// These options with a batched prefill of `tokens` a step.
    #[must_use]
    pub const fn with_prefill(self, tokens: usize) -> EngineOptions {
        EngineOptions {
            prefill: tokens,
            ..self
        }
    }
}

#[derive(Debug)]
struct VisitState {
    cache: VisitCache,
    capacity: usize,
    window: usize,
    k_state: DeviceSlice<f32>,
    v_state: DeviceSlice<f32>,
    attn_state: DeviceSlice<f32>,
    ffn_state: DeviceSlice<f32>,
}

#[derive(Debug)]
struct Scratch {
    embed_raw: DeviceSlice<f32>,
    in_raw: [DeviceSlice<f32>; 3],
    in_gated: [DeviceSlice<f32>; 3],
    in_norm: [DeviceSlice<f32>; 3],
    msg: [DeviceSlice<f32>; 4],
    pair: DeviceSlice<f32>,
    pair_norm: DeviceSlice<f32>,
    compressed: DeviceSlice<f32>,
    gain: DeviceSlice<f32>,
    forget: DeviceSlice<f32>,
    q: DeviceSlice<f32>,
    k: DeviceSlice<f32>,
    v: DeviceSlice<f32>,
    k_conv: DeviceSlice<f32>,
    v_conv: DeviceSlice<f32>,
    taps_k: DeviceSlice<f32>,
    taps_v: DeviceSlice<f32>,
    rel_r: DeviceSlice<f32>,
    rel_local: DeviceSlice<f32>,
    rel_global: DeviceSlice<f32>,
    sink: DeviceSlice<f32>,
    attn: DeviceSlice<f32>,
    gate_raw: DeviceSlice<f32>,
    gated: DeviceSlice<f32>,
    o: DeviceSlice<f32>,
    o_conv: DeviceSlice<f32>,
    ffn_in: DeviceSlice<f32>,
    ffn_gated: DeviceSlice<f32>,
    ffn_h: DeviceSlice<f32>,
    router_logits: DeviceSlice<f32>,
    topk_idx: DeviceSlice<u32>,
    topk_w: DeviceSlice<f32>,
    gate_out: DeviceSlice<f32>,
    up_out: DeviceSlice<f32>,
    act: DeviceSlice<f32>,
    down_out: DeviceSlice<f32>,
    moe_out: DeviceSlice<f32>,
    ffn_conv: DeviceSlice<f32>,
    mixed: DeviceSlice<f32>,
    hid: DeviceSlice<f32>,
}

/// A part of the decode step, as [`Inkling2CudaEngine::step_profiled`]
/// times it with CUDA events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stage {
    /// The embedding row and its norm.
    Embed,
    /// The residual mixes and the arena's row copies.
    Mix,
    /// The loop controller's message gates.
    Controller,
    /// The RMS norms and the per-head norms (and the query's log scaling).
    Norm,
    /// The Q, K and V projections.
    ProjQkv,
    /// The projected convolution taps.
    Taps,
    /// The short convolutions.
    Conv,
    /// The relative table's projection and the sink's.
    ProjRel,
    /// The relative table, the KV append and the attention.
    Attention,
    /// The attention gate's projection.
    ProjGate,
    /// The output projection.
    ProjO,
    /// The router's projection and its top-k.
    Router,
    /// The experts' gate and up rows.
    MoeW13,
    /// The experts' activation.
    Situ,
    /// The experts' down rows.
    MoeW2,
    /// The gating product, the experts' weighted sum and the residual adds.
    Other,
    /// The head.
    Head,
    /// The soft cap and the greedy token.
    Argmax,
}

impl Stage {
    /// Every stage, in the order the step first reaches it.
    pub const ALL: [Stage; 18] = [
        Stage::Embed,
        Stage::Mix,
        Stage::Controller,
        Stage::Norm,
        Stage::ProjQkv,
        Stage::Taps,
        Stage::Conv,
        Stage::ProjRel,
        Stage::Attention,
        Stage::ProjGate,
        Stage::ProjO,
        Stage::Router,
        Stage::MoeW13,
        Stage::Situ,
        Stage::MoeW2,
        Stage::Other,
        Stage::Head,
        Stage::Argmax,
    ];

    /// A short name for reports.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Stage::Embed => "embed",
            Stage::Mix => "residual_mix",
            Stage::Controller => "loop_controller",
            Stage::Norm => "norms",
            Stage::ProjQkv => "proj_qkv",
            Stage::Taps => "proj_conv_taps",
            Stage::Conv => "short_conv",
            Stage::ProjRel => "proj_rel_and_sink",
            Stage::Attention => "attention",
            Stage::ProjGate => "proj_attn_gate",
            Stage::ProjO => "proj_o",
            Stage::Router => "moe_router",
            Stage::MoeW13 => "moe_w13",
            Stage::Situ => "moe_situ",
            Stage::MoeW2 => "moe_w2",
            Stage::Other => "gating_accum_residual",
            Stage::Head => "lm_head",
            Stage::Argmax => "softcap_argmax",
        }
    }
}

/// The mark of an unprofiled step: nothing.
#[allow(
    clippy::unnecessary_wraps,
    reason = "the profiler's mark is fallible, and this stands in for it"
)]
const fn no_mark(_: Stage) -> Result<(), Refusal> {
    Ok(())
}

/// One decode step's result: the greedy token and its (capped) logit, and
/// the whole capped logit row.
#[derive(Clone, Debug, PartialEq)]
pub struct StepOutput {
    /// The greedy token.
    pub token: u32,
    /// Its logit.
    pub logit: f32,
    /// Every logit (soft-capped).
    pub logits: Vec<f32>,
}

/// One visit's caches read back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostCaches {
    /// `q8_0` K and V.
    Q8(Q8HostMatrix, Q8HostMatrix),
    /// q4 K and V.
    Q4(super::p5::Q4HostRows, super::p5::Q4HostRows),
}

/// Where a step's input token comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenSource {
    /// The token buffer the host wrote.
    Host,
    /// The previous step's greedy token, on the device (no host copy).
    Previous,
}

/// The looped Inkling2 decoder on CUDA, one token per step: every launch
/// of a step on one stream, the routed experts and the next token's
/// embedding read on the device.
#[derive(Debug)]
pub struct Inkling2CudaEngine {
    kernels: Rc<EngineKernels>,
    weights: Rc<Inkling2DeviceWeights>,
    cfg: Inkling2ArchConfig,
    sched: Schedule,
    rows: RowList,
    arena: DeviceSlice<f32>,
    pool: Vec<DeviceSlice<f32>>,
    visits: Vec<VisitState>,
    split: SplitKScratch,
    split_global: SplitKScratch,
    s: Scratch,
    token: DeviceSlice<u32>,
    best_id: DeviceSlice<u32>,
    best_logit: DeviceSlice<f32>,
    logits: DeviceSlice<f32>,
    trace: Vec<(DeviceSlice<f32>, DeviceSlice<f32>)>,
    pos: usize,
    opts: EngineOptions,
    cursor: Option<(DecodeCursor, TauTable)>,
    host_row: Option<Bf16Matrix>,
    zero_id: DeviceSlice<u32>,
    turbo: Option<engine6::TurboScratch>,
    prefill: Option<engine6::engine6p::PrefillScratch>,
    /// Images' rows the batched prefill writes in place of their
    /// positions' embedded rows ([`Inkling2CudaEngine::set_images`]).
    images: Option<engine6::engine6p::PrefillImages>,
}

impl Inkling2CudaEngine {
    /// An engine at position 0 over `weights` (empty caches and states).
    ///
    /// # Errors
    ///
    /// As [`Inkling2ArchConfig::validate`] and the allocations.
    pub fn new(
        ctx: &Context,
        kernels: Rc<EngineKernels>,
        cfg: &Inkling2ArchConfig,
        weights: Rc<Inkling2DeviceWeights>,
    ) -> Result<Inkling2CudaEngine, Refusal> {
        Inkling2CudaEngine::with_options(ctx, kernels, cfg, weights, EngineOptions::p4())
    }

    /// An engine at position 0 over `weights`, run as `opts` says: global
    /// caches of `opts.global_kv`, and with `opts.cursor` the cursor kernels
    /// (one graph from [`Inkling2CudaEngine::capture_persistent`] replays at
    /// every position). Weights whose embedding stays on the host need the
    /// cursor mode's per-step row upload, and so the cursor mode.
    ///
    /// # Errors
    ///
    /// `Shape` for weights of another depth, or a host embedding without
    /// the cursor mode; as [`Inkling2ArchConfig::validate`] and the
    /// allocations.
    pub fn with_options(
        ctx: &Context,
        kernels: Rc<EngineKernels>,
        cfg: &Inkling2ArchConfig,
        weights: Rc<Inkling2DeviceWeights>,
        opts: EngineOptions,
    ) -> Result<Inkling2CudaEngine, Refusal> {
        cfg.validate()?;
        if weights.layers.len() != cfg.num_layers {
            return Err(bad("weights of another depth"));
        }
        let plan = cfg.plan()?;
        let sched = schedule(cfg, &plan)?;
        let h = cfg.hidden;
        let z = |n: usize| DeviceSlice::<f32>::zeroed(ctx, n);
        let tail = cfg.conv_taps - 1;
        let state = |channels: usize| z((tail * channels).max(1));
        let (heads, kvh) = (cfg.num_q_heads, cfg.num_kv_heads);
        let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
        let mut visits = Vec::with_capacity(plan.len());
        for v in &plan {
            let capacity = if v.local {
                cfg.sliding_window + opts.prefill
            } else {
                cfg.kv_capacity
            };
            let cache = if !v.local && opts.global_kv == KvPrecision::Q4 {
                VisitCache::Q4(Q4KvCache::zeroed(ctx, kvh, capacity)?)
            } else {
                VisitCache::Q8(Q8KvCache::zeroed(ctx, kvh, capacity)?)
            };
            visits.push(VisitState {
                cache,
                capacity,
                window: if v.local { cfg.sliding_window } else { 0 },
                k_state: state(kvw)?,
                v_state: state(kvw)?,
                attn_state: state(h)?,
                ffn_state: state(h)?,
            });
        }
        let (k, f) = (cfg.top_k, cfg.expert_ffn);
        let s = Scratch {
            embed_raw: z(h)?,
            in_raw: [z(h)?, z(h)?, z(h)?],
            in_gated: [z(h)?, z(h)?, z(h)?],
            in_norm: [z(h)?, z(h)?, z(h)?],
            msg: [z(h)?, z(h)?, z(h)?, z(h)?],
            pair: z(2 * h)?,
            pair_norm: z(2 * h)?,
            compressed: z(cfg.gate_rank)?,
            gain: z(h)?,
            forget: z(h)?,
            q: z(qw)?,
            k: z(kvw)?,
            v: z(kvw)?,
            k_conv: z(kvw)?,
            v_conv: z(kvw)?,
            taps_k: z(kvh * cfg.conv_taps)?,
            taps_v: z(kvh * cfg.conv_taps)?,
            rel_r: z(heads * cfg.rel_dim)?,
            rel_local: z(heads * cfg.rel_range(true).max(1))?,
            rel_global: z(heads * cfg.rel_range(false))?,
            sink: z(heads)?,
            attn: z(qw)?,
            gate_raw: z(qw)?,
            gated: z(qw)?,
            o: z(h)?,
            o_conv: z(h)?,
            ffn_in: z(h)?,
            ffn_gated: z(h)?,
            ffn_h: z(h)?,
            router_logits: z(cfg.num_experts)?,
            topk_idx: DeviceSlice::zeroed(ctx, k)?,
            topk_w: z(k)?,
            gate_out: z(k * f)?,
            up_out: z(k * f)?,
            act: z(k * f)?,
            down_out: z(k * h)?,
            moe_out: z(h)?,
            ffn_conv: z(h)?,
            mixed: z(h)?,
            hid: z(h)?,
        };
        let pool = (0..sched.arena_rows)
            .map(|_| z(h))
            .collect::<Result<Vec<_>, _>>()?;
        let turbo = engine6::TurboScratch::for_weights(ctx, cfg, &weights, &kernels, opts)?;
        let prefill = engine6::engine6p::PrefillScratch::for_engine(
            ctx,
            cfg,
            &weights,
            &kernels,
            (opts, sched.arena_rows * h),
            turbo.as_ref(),
        )?;
        Ok(Inkling2CudaEngine {
            rows: RowList::upload(ctx, &sched.rows)?,
            arena: z(sched.arena_rows * h)?,
            pool,
            visits,
            split: SplitKScratch::new(ctx, heads, cfg.splits)?,
            split_global: SplitKScratch::new(
                ctx,
                heads,
                if opts.global_splits == 0 {
                    cfg.splits
                } else {
                    opts.global_splits
                },
            )?,
            s,
            token: DeviceSlice::zeroed(ctx, 1)?,
            best_id: DeviceSlice::zeroed(ctx, 1)?,
            best_logit: z(1)?,
            logits: z(weights.head_rows)?,
            cursor: if opts.cursor {
                Some((
                    DecodeCursor::new(ctx)?,
                    TauTable::new(ctx, cfg.log_alpha, cfg.log_floor, cfg.kv_capacity)?,
                ))
            } else {
                None
            },
            host_row: match &weights.embed {
                EmbedDev::Host(_) if !opts.cursor => {
                    return Err(bad("a host embedding needs the cursor mode"));
                }
                EmbedDev::Host(_) => Some(Bf16Matrix::upload(ctx, 1, h, &vec![0; h])?),
                EmbedDev::Device(_) => None,
            },
            zero_id: DeviceSlice::zeroed(ctx, 1)?,
            turbo,
            prefill,
            images: None,
            opts,
            kernels,
            weights,
            cfg: cfg.clone(),
            sched,
            trace: Vec::new(),
            pos: 0,
        })
    }

    /// An engine over a checkpoint's safetensors shards
    /// ([`Inkling2HostWeights::from_safetensors`]).
    ///
    /// # Errors
    ///
    /// As [`Inkling2HostWeights::from_safetensors`],
    /// [`Inkling2DeviceWeights::upload`] and [`Inkling2CudaEngine::new`].
    pub fn load_from_safetensors<R: Read + Seek>(
        ctx: &Context,
        kernels: Rc<EngineKernels>,
        cfg: &Inkling2ArchConfig,
        shards: &mut [SafetensorsShard<R>],
    ) -> Result<Inkling2CudaEngine, Refusal> {
        let host = Inkling2HostWeights::from_safetensors(cfg, shards)?;
        let weights = Rc::new(Inkling2DeviceWeights::upload(ctx, cfg, &host)?);
        Inkling2CudaEngine::new(ctx, kernels, cfg, weights)
    }

    /// The next token's position.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Launches per step (counted by recording none: every visit's).
    #[must_use]
    pub fn visits(&self) -> usize {
        self.sched.visits.len()
    }

    /// The arena offsets (floats, in a token's arena) of a drafter's first
    /// three taps: the partial row as each of visits `taps[0..3]` begins
    /// (`graph/model.rs`'s `features`); the fourth tap must be the plan's
    /// length (the final normed hidden state).
    ///
    /// # Errors
    ///
    /// `Shape` for other than four ascending taps ending at the plan's
    /// length.
    pub fn tap_rows(&self, taps: &[usize]) -> Result<[usize; 3], Refusal> {
        let n = self.sched.visits.len();
        match taps {
            [a, b, c, d] if a < b && b < c && *c < n && *d == n => Ok([
                self.sched.visits[*a].tap_in * self.cfg.hidden,
                self.sched.visits[*b].tap_in * self.cfg.hidden,
                self.sched.visits[*c].tap_in * self.cfg.hidden,
            ]),
            _ => Err(bad(format!("draft taps {taps:?} for a plan of {n} visits"))),
        }
    }

    /// The last decode step's taps (its arena and final hidden row), at the
    /// arena offsets `rows` ([`Self::tap_rows`]).
    #[must_use]
    pub fn decode_taps(&self, rows: [usize; 3]) -> TapSource<'_> {
        TapSource {
            arena: &self.arena,
            a_ts: self.sched.arena_rows * self.cfg.hidden,
            rows,
            hid: &self.s.hid,
            hid_ts: self.cfg.hidden,
            hid_off: 0,
        }
    }

    fn check_room(&self) -> Result<(), Refusal> {
        let global_full = self
            .visits
            .iter()
            .any(|v| v.window == 0 && self.pos >= v.capacity);
        if global_full {
            return Err(bad(format!(
                "position {} past the global KV capacity",
                self.pos
            )));
        }
        Ok(())
    }

    fn proj(
        &self,
        stream: &Stream,
        p: &DevProj,
        x: &DeviceSlice<f32>,
        y: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        match p {
            DevProj::Q8(m) => self.kernels.k2.q8_0_gemv(stream, m, x, y),
            DevProj::Bf16(m) => self.kernels.k3.bf16_gemv(stream, m, x, y),
        }
    }

    fn src(&self, span: Span) -> MixSources<'_> {
        MixSources {
            arena: &self.arena,
            rows: &self.rows,
            first: span.first,
            n: span.n,
        }
    }

    /// `out = message gate (input, message)`: the pair's RMS norms (no
    /// weight), down, gain and forget, then the gate.
    fn gate(
        &self,
        stream: &Stream,
        g: &GateDev,
        input: &DeviceSlice<f32>,
        message: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let (k2, k3, k4, s) = (
            &self.kernels.k2,
            &self.kernels.k3,
            &self.kernels.k4,
            &self.s,
        );
        let h = self.cfg.hidden;
        k4.row_copy(stream, input, 0, &s.pair, 0, h)?;
        k4.row_copy(stream, message, 0, &s.pair, 1, h)?;
        k2.rmsnorm(
            stream,
            &s.pair,
            &self.weights.ones,
            &s.pair_norm,
            u32::try_from(h).map_err(|_| Refusal::Size)?,
            RESIDUAL_EPSILON,
        )?;
        k3.bf16_gemv(stream, &g.down, &s.pair_norm, &s.compressed)?;
        k3.bf16_gemv(stream, &g.gain, &s.compressed, &s.gain)?;
        k3.bf16_gemv(stream, &g.forget, &s.compressed, &s.forget)?;
        k4.message_gate(stream, input, message, &s.gain, &s.forget, out)
    }

    /// Queue one decode step at `pos` on `stream`: no allocation, copy or
    /// synchronisation, so it records into a graph as it runs eagerly.
    /// The embedding row and its norm into arena row 0 (both steps).
    fn record_embed(&self, stream: &Stream, from: TokenSource) -> Result<(), Refusal> {
        let (k2, k4, s, w) = (&self.kernels.k2, &self.kernels.k4, &self.s, &*self.weights);
        let cfg = &self.cfg;
        let h = cfg.hidden;
        let h32 = u32::try_from(h).map_err(|_| Refusal::Size)?;
        let ids = match from {
            TokenSource::Host => &self.token,
            TokenSource::Previous => &self.best_id,
        };
        match (&w.embed, &self.host_row, from) {
            (EmbedDev::Device(table), _, _) => {
                k4.embed_lookup(stream, table, ids, 0, &s.embed_raw)?;
            }
            (EmbedDev::Host(_), Some(row), TokenSource::Host) => {
                k4.embed_lookup(stream, row, &self.zero_id, 0, &s.embed_raw)?;
            }
            (EmbedDev::Host(_), _, _) => {
                return Err(bad("a host embedding reads the host's token only"));
            }
        }
        k2.rmsnorm(
            stream,
            &s.embed_raw,
            &w.embed_norm,
            &self.pool[0],
            h32,
            cfg.norm_eps,
        )?;
        k4.row_copy(stream, &self.pool[0], 0, &self.arena, 0, h)?;
        Ok(())
    }

    fn record_step(
        &self,
        stream: &Stream,
        pos: usize,
        from: TokenSource,
        mark: &mut dyn FnMut(Stage) -> Result<(), Refusal>,
    ) -> Result<(), Refusal> {
        if let Some(t) = &self.turbo {
            return self.record_turbo(stream, from, mark, t);
        }
        let (k2, k3, k4, s, w) = (
            &self.kernels.k2,
            &self.kernels.k3,
            &self.kernels.k4,
            &self.s,
            &*self.weights,
        );
        let cfg = &self.cfg;
        let h = cfg.hidden;
        let h32 = u32::try_from(h).map_err(|_| Refusal::Size)?;
        let norm = cfg.normalize_residual_values;
        let k5 = &self.kernels.k5;
        mark(Stage::Embed)?;
        self.record_embed(stream, from)?;
        let (heads, kvh) = (cfg.num_q_heads, cfg.num_kv_heads);
        let n_conv = u32::try_from(cfg.conv_taps).map_err(|_| Refusal::Size)?;
        let kvw = u32::try_from(kvh * HEAD_DIM).map_err(|_| Refusal::Size)?;
        let pos32 = u32::try_from(pos).map_err(|_| Refusal::Size)?;
        for (vi, (op, vs)) in self.sched.visits.iter().zip(&self.visits).enumerate() {
            let l = &w.layers[op.visit.layer];
            let LayerForm::Separate(sp) = &l.form else {
                return Err(bad("fused (Phase 6) weights run the turbo step only"));
            };
            mark(Stage::Mix)?;
            let messages = match (op.messages, &l.messages) {
                (Some(span), Some((queries, GatesDev::Separate(gates)))) => {
                    for m in 0..4 {
                        k4.attn_res_mix(stream, self.src(span), queries, m, &s.msg[m], true)?;
                    }
                    Some(gates)
                }
                (None, _) => None,
                (Some(_), None) => return Err(bad("a loop pass on a layer with no gates")),
                (Some(_), Some(_)) => return Err(bad("stacked gates run the turbo step only")),
            };
            for idx in 0..3 {
                let base = match op.attn_in {
                    AttnIn::Partial(r) => &self.pool[r],
                    AttnIn::Mix(span) => {
                        let q = l
                            .attn_query
                            .as_ref()
                            .ok_or_else(|| bad("a mix on a layer with no attention query"))?;
                        k4.attn_res_mix(stream, self.src(span), q, idx, &s.in_raw[idx], norm)?;
                        &s.in_raw[idx]
                    }
                };
                let x = match messages {
                    Some(gates) => {
                        mark(Stage::Controller)?;
                        self.gate(stream, &gates[idx], base, &s.msg[idx], &s.in_gated[idx])?;
                        &s.in_gated[idx]
                    }
                    None => base,
                };
                mark(Stage::Norm)?;
                k2.rmsnorm(
                    stream,
                    x,
                    &l.attn_norm[idx],
                    &s.in_norm[idx],
                    h32,
                    cfg.norm_eps,
                )?;
            }
            // Projections, the K and V convolutions (projected taps).
            mark(Stage::ProjQkv)?;
            self.proj(stream, &sp.wq, &s.in_norm[0], &s.q)?;
            self.proj(stream, &sp.wk, &s.in_norm[1], &s.k)?;
            self.proj(stream, &sp.wv, &s.in_norm[2], &s.v)?;
            let kv_shape = ConvShape {
                channels: kvw,
                n_conv,
                heads: u32::try_from(kvh).map_err(|_| Refusal::Size)?,
            };
            // A global layer's taps come from its input; a local layer's
            // convolution is fixed.
            let taps_k = match &sp.k_taps {
                Some(m) => {
                    mark(Stage::Taps)?;
                    k3.bf16_gemv(stream, m, &s.in_norm[1], &s.taps_k)?;
                    Some(&s.taps_k)
                }
                None => None,
            };
            mark(Stage::Conv)?;
            k2.short_conv(
                stream,
                &s.k,
                &l.k_conv,
                taps_k,
                &vs.k_state,
                &s.k_conv,
                kv_shape,
            )?;
            let taps_v = match &sp.v_taps {
                Some(m) => {
                    mark(Stage::Taps)?;
                    k3.bf16_gemv(stream, m, &s.in_norm[2], &s.taps_v)?;
                    Some(&s.taps_v)
                }
                None => None,
            };
            mark(Stage::Conv)?;
            k2.short_conv(
                stream,
                &s.v,
                &l.v_conv,
                taps_v,
                &vs.v_state,
                &s.v_conv,
                kv_shape,
            )?;
            // Q: q_l2_clip_scale, clip, log scaling (global visits only).
            // The log scaling: a parameter, or (cursor mode) the device
            // table at the cursor's position, applied after the norm and in
            // the relative table's cursor kernel.
            let cursor = self.cursor.as_ref();
            let tau = if op.visit.local || cursor.is_some() {
                1.0
            } else {
                log_scale_tau(cfg.log_alpha, cfg.log_floor, pos)
            };
            mark(Stage::Norm)?;
            let qn = HeadNorm {
                weight: Some(HeadWeight {
                    values: &l.q_scale,
                    per_head: true,
                }),
                clip: cfg.qk_clip,
                tau,
                ..HeadNorm::none()
            };
            k4.head_norm(stream, &s.q, &s.q, heads, qn)?;
            if let (Some((cur, taus)), false) = (cursor, op.visit.local) {
                k5.tau_scale_cursor(stream, &s.q, taus, cur)?;
            }
            let kn = HeadNorm {
                clip: cfg.qk_clip,
                ..HeadNorm::none()
            };
            k4.head_norm(stream, &s.k_conv, &s.k_conv, kvh, kn)?;
            let vn = HeadNorm {
                rmsnorm: true,
                eps: cfg.norm_eps,
                ..HeadNorm::none()
            };
            k4.head_norm(stream, &s.v_conv, &s.v_conv, kvh, vn)?;
            // The relative table: r = wr_du x, clip_l2 by rel_l2_clip_scale,
            // the log scaling, times rel_logits_proj.
            mark(Stage::ProjRel)?;
            self.proj(stream, &sp.wr, &s.in_norm[0], &s.rel_r)?;
            mark(Stage::Attention)?;
            let range = cfg.rel_range(op.visit.local);
            let rel = if op.visit.local {
                &s.rel_local
            } else {
                &s.rel_global
            };
            let table = RelTable {
                r: &s.rel_r,
                scale: &l.rel_scale,
                proj: &l.rel_proj,
                heads,
                d_rel: cfg.rel_dim,
                range,
                clip: cfg.rel_clip,
                tau,
            };
            match (cursor, op.visit.local) {
                (Some((cur, taus)), false) => {
                    k5.rel_clip_table_cursor(stream, table, taus, cur, rel)?;
                }
                _ => k4.rel_clip_table(stream, table, rel)?,
            }
            mark(Stage::ProjRel)?;
            k3.bf16_gemv(stream, &sp.w_sink, &s.in_norm[0], &s.sink)?;
            mark(Stage::Attention)?;
            match (cursor, &vs.cache) {
                (Some((cur, _)), c) => {
                    k5.kv_append_cursor(stream, &s.k_conv, &s.v_conv, c.as_ref(), cur)?;
                }
                (None, VisitCache::Q8(c)) => {
                    k3.kv_append(stream, &s.k_conv, &s.v_conv, c, pos32)?;
                }
                (None, VisitCache::Q4(c)) => {
                    k5.kv_append_q4(stream, &s.k_conv, &s.v_conv, c, pos32)?;
                }
            }
            if let Some((tk, tv)) = self.trace.get(vi) {
                k4.row_copy(stream, &s.k_conv, 0, tk, 0, kvh * HEAD_DIM)?;
                k4.row_copy(stream, &s.v_conv, 0, tv, 0, kvh * HEAD_DIM)?;
            }
            let shape = AttentionShape {
                heads,
                kv_heads: kvh,
                seq_len: pos + 1,
                capacity: vs.capacity,
                distances: range,
                scale: (1.0 / (HEAD_DIM as f64).sqrt()) as f32,
            };
            let split = if op.visit.local {
                &self.split
            } else {
                &self.split_global
            };
            match (cursor, &vs.cache) {
                (Some((cur, _)), c) => {
                    let cs = CursorAttention {
                        heads,
                        kv_heads: kvh,
                        capacity: vs.capacity,
                        distances: range,
                        scale: shape.scale,
                        window: vs.window,
                    };
                    k5.rel_attn_decode_splitk_cursor(
                        stream,
                        k3,
                        &s.q,
                        c.as_ref(),
                        rel,
                        &s.sink,
                        &s.attn,
                        split,
                        cs,
                        cur,
                    )?;
                }
                (None, VisitCache::Q8(c)) => {
                    k3.rel_attn_decode_splitk(
                        stream, &s.q, c, rel, &s.sink, &s.attn, split, shape, vs.window,
                    )?;
                }
                (None, VisitCache::Q4(c)) => {
                    k5.rel_attn_decode_q4_splitk(
                        stream, k3, &s.q, c, rel, &s.sink, &s.attn, split, shape, vs.window,
                    )?;
                }
            }
            mark(Stage::ProjGate)?;
            self.proj(stream, &sp.w_gate, &s.in_norm[0], &s.gate_raw)?;
            mark(Stage::Other)?;
            k4.swiglu(stream, &s.gate_raw, &s.attn, &s.gated, true)?;
            mark(Stage::ProjO)?;
            self.proj(stream, &l.wo, &s.gated, &s.o)?;
            mark(Stage::Conv)?;
            let hid_shape = ConvShape {
                channels: h32,
                n_conv,
                heads: 1,
            };
            let new = match op.after {
                AfterAttn::Boundary { new } => {
                    k2.short_conv(
                        stream,
                        &s.o,
                        &l.attn_conv,
                        None,
                        &vs.attn_state,
                        &self.pool[new],
                        hid_shape,
                    )?;
                    new
                }
                AfterAttn::Add { partial, new } => {
                    k2.short_conv(
                        stream,
                        &s.o,
                        &l.attn_conv,
                        None,
                        &vs.attn_state,
                        &s.o_conv,
                        hid_shape,
                    )?;
                    mark(Stage::Other)?;
                    k3.residual_add(stream, &self.pool[partial], &s.o_conv, &self.pool[new], 1.0)?;
                    new
                }
            };
            mark(Stage::Mix)?;
            k4.row_copy(stream, &self.pool[new], 0, &self.arena, new, h)?;
            // The feed-forward: its mix, the gate, the norm, the routed
            // experts (read on the device), the convolution, the residual.
            k4.attn_res_mix(
                stream,
                self.src(op.ffn_mix),
                &l.ffn_query,
                0,
                &s.ffn_in,
                norm,
            )?;
            let x = match messages {
                Some(gates) => {
                    mark(Stage::Controller)?;
                    self.gate(stream, &gates[3], &s.ffn_in, &s.msg[3], &s.ffn_gated)?;
                    &s.ffn_gated
                }
                None => &s.ffn_in,
            };
            mark(Stage::Norm)?;
            k2.rmsnorm(stream, x, &l.ffn_norm, &s.ffn_h, h32, cfg.norm_eps)?;
            mark(Stage::Router)?;
            k3.bf16_gemv(stream, &l.router, &s.ffn_h, &s.router_logits)?;
            k2.moe_router_topk(
                stream,
                &s.router_logits,
                l.router_bias.as_ref(),
                &s.topk_idx,
                &s.topk_w,
                cfg.route_scale,
            )?;
            mark(Stage::MoeW13)?;
            match &sp.experts {
                ExpertsDev::Nvfp4 { gate, up, .. } => {
                    k4.moe_nvfp4_gemv(stream, gate, &s.topk_idx, &s.ffn_h, &s.gate_out, false)?;
                    k4.moe_nvfp4_gemv(stream, up, &s.topk_idx, &s.ffn_h, &s.up_out, false)?;
                }
                ExpertsDev::LowBit { w13, .. } => {
                    let out = LowBitOut::Split {
                        first: &s.gate_out,
                        second: &s.up_out,
                        split: cfg.expert_ffn,
                    };
                    k5.moe_lowbit_gemv(stream, w13, &s.topk_idx, &s.ffn_h, out, false)?;
                }
            }
            mark(Stage::Situ)?;
            k2.situ_act(
                stream,
                &s.gate_out,
                &s.up_out,
                &s.act,
                SituParams {
                    gate_cap: cfg.gate_cap,
                    up_cap: cfg.up_cap,
                    score: 1.0,
                },
            )?;
            mark(Stage::MoeW2)?;
            match &sp.experts {
                ExpertsDev::Nvfp4 { down, .. } => {
                    k4.moe_nvfp4_gemv(stream, down, &s.topk_idx, &s.act, &s.down_out, true)?;
                }
                ExpertsDev::LowBit { w2, .. } => {
                    k5.moe_lowbit_gemv(
                        stream,
                        w2,
                        &s.topk_idx,
                        &s.act,
                        LowBitOut::Whole(&s.down_out),
                        true,
                    )?;
                }
            }
            mark(Stage::Other)?;
            k4.moe_weighted_accum(stream, &s.down_out, &s.topk_w, &s.moe_out)?;
            mark(Stage::Conv)?;
            k2.short_conv(
                stream,
                &s.moe_out,
                &l.ffn_conv,
                None,
                &vs.ffn_state,
                &s.ffn_conv,
                hid_shape,
            )?;
            mark(Stage::Other)?;
            k3.residual_add(
                stream,
                &self.pool[op.ffn_partial],
                &s.ffn_conv,
                &self.pool[op.ffn_new],
                1.0,
            )?;
            k4.row_copy(
                stream,
                &self.pool[op.ffn_new],
                0,
                &self.arena,
                op.ffn_new,
                h,
            )?;
        }
        mark(Stage::Mix)?;
        k4.attn_res_mix(
            stream,
            self.src(self.sched.final_mix),
            &w.output_query,
            0,
            &s.mixed,
            norm,
        )?;
        mark(Stage::Norm)?;
        k2.rmsnorm(stream, &s.mixed, &w.output_norm, &s.hid, h32, cfg.norm_eps)?;
        mark(Stage::Head)?;
        self.proj(stream, &w.lm_head, &s.hid, &self.logits)?;
        mark(Stage::Argmax)?;
        k4.logit_softcap_argmax(
            stream,
            &self.logits,
            &self.best_id,
            &self.best_logit,
            cfg.final_logit_softcapping,
        )
    }

    /// The last decode step's logits (soft-capped), read once everything
    /// queued on `stream` has run: a step taken without them
    /// ([`Self::step_persistent`] with `logits` unset) read back only when
    /// its greedy token is not enough.
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::read_on`].
    pub fn last_logits(&self, stream: &Stream) -> Result<Vec<f32>, Refusal> {
        self.logits.read_on(stream)
    }

    fn finish(&mut self, stream: &Stream, logits: bool) -> Result<StepOutput, Refusal> {
        let token = self.best_id.read_on(stream)?;
        let logit = self.best_logit.read_on(stream)?;
        let logits = if logits {
            self.logits.read_on(stream)?
        } else {
            Vec::new()
        };
        self.pos += 1;
        Ok(StepOutput {
            token: token.first().copied().unwrap_or(u32::MAX),
            logit: logit.first().copied().unwrap_or(f32::NAN),
            logits,
        })
    }

    fn set_token(&self, token: u32) -> Result<(), Refusal> {
        let Ok(t) = usize::try_from(token) else {
            return Err(bad(format!("token {token} past the vocabulary")));
        };
        if t >= self.cfg.vocab_size {
            return Err(bad(format!("token {token} past the vocabulary")));
        }
        if let (EmbedDev::Host(table), Some(row)) = (&self.weights.embed, &self.host_row) {
            let h = self.cfg.hidden;
            let bits = table
                .get(t * h..(t + 1) * h)
                .ok_or_else(|| bad("the host embedding is shorter than its vocabulary"))?;
            row.write_bits(bits)?;
        }
        self.token.write(&[token])
    }

    fn set_cursor(&self) -> Result<(), Refusal> {
        match &self.cursor {
            Some((cur, _)) => cur.set(self.pos),
            None => Ok(()),
        }
    }

    /// Decode `token` at the next position: one eager step (advances every
    /// KV cache and convolution state).
    ///
    /// # Errors
    ///
    /// `Shape` for a token past the vocabulary or a full global cache; as
    /// the launches and the reads.
    pub fn step_token(&mut self, stream: &Stream, token: u32) -> Result<StepOutput, Refusal> {
        self.step_eager(stream, token, true)
    }

    /// [`Inkling2CudaEngine::step_token`], reading the whole logit row only
    /// when `logits` is set (else `StepOutput::logits` is empty).
    ///
    /// # Errors
    ///
    /// As [`Inkling2CudaEngine::step_token`].
    pub fn step_eager(
        &mut self,
        stream: &Stream,
        token: u32,
        logits: bool,
    ) -> Result<StepOutput, Refusal> {
        self.check_room()?;
        stream.synchronize()?;
        self.set_token(token)?;
        self.set_cursor()?;
        self.record_step(stream, self.pos, TokenSource::Host, &mut no_mark)?;
        self.finish(stream, logits)
    }

    /// [`Inkling2CudaEngine::step_eager`] with a CUDA event recorded at
    /// every change of [`Stage`]: returns the step and the milliseconds the
    /// device spent in each stage (event to event, so the launch gaps
    /// inside a stage count to it). Profiling only: the events add a little
    /// time of their own.
    ///
    /// # Errors
    ///
    /// As [`Inkling2CudaEngine::step_token`] and the events.
    pub fn step_profiled(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        token: u32,
    ) -> Result<(StepOutput, Vec<(Stage, f64)>), Refusal> {
        self.check_room()?;
        stream.synchronize()?;
        self.set_token(token)?;
        self.set_cursor()?;
        let mut events: Vec<(Stage, crate::ffi::cuda::Event)> = Vec::new();
        let mut mark = |stage: Stage| -> Result<(), Refusal> {
            if events.last().is_some_and(|(s, _)| *s == stage) {
                return Ok(());
            }
            let e = ctx.event()?;
            e.record_on(stream)?;
            events.push((stage, e));
            Ok(())
        };
        self.record_step(stream, self.pos, TokenSource::Host, &mut mark)?;
        let end = ctx.event()?;
        end.record_on(stream)?;
        end.synchronize()?;
        let mut times: Vec<(Stage, f64)> = Stage::ALL.iter().map(|s| (*s, 0.0)).collect();
        for (i, (stage, e)) in events.iter().enumerate() {
            let next = events.get(i + 1).map_or(&end, |(_, n)| n);
            let ms = f64::from(e.elapsed_ms(next)?);
            if let Some(t) = times.iter_mut().find(|(s, _)| s == stage) {
                t.1 += ms;
            }
        }
        let out = self.finish(stream, false)?;
        Ok((out, times))
    }

    /// Decode the previous step's greedy token, read on the device (no host
    /// copy of the token between steps).
    ///
    /// # Errors
    ///
    /// As [`Inkling2CudaEngine::step_token`].
    pub fn step_previous(&mut self, stream: &Stream) -> Result<StepOutput, Refusal> {
        self.check_room()?;
        stream.synchronize()?;
        self.set_cursor()?;
        self.record_step(stream, self.pos, TokenSource::Previous, &mut no_mark)?;
        self.finish(stream, true)
    }

    /// Capture the whole decode step (every visit, the final mix, norm, head,
    /// soft cap and argmax) once into one graph that replays at every
    /// position: the cursor mode's launches name no position, so each
    /// replay needs only the token's row and the 8-byte cursor
    /// ([`Inkling2CudaEngine::step_persistent`]). Nothing runs.
    ///
    /// # Errors
    ///
    /// `Shape` outside the cursor mode; as [`Stream::capture`].
    pub fn capture_persistent(&self, stream: &Stream) -> Result<GraphExec, Refusal> {
        if self.cursor.is_none() {
            return Err(bad("a persistent graph needs the cursor mode"));
        }
        stream.capture(|st| self.record_step(st, 0, TokenSource::Host, &mut no_mark))
    }

    /// Decode `token` at the next position by one replay of `graph` (from
    /// [`Inkling2CudaEngine::capture_persistent`] on this engine): write the
    /// token (its embedding row, with a host embedding) and the cursor, one
    /// `cuGraphLaunch`, then read the greedy token and its logit, and the
    /// logits when `logits` is set (else `StepOutput::logits` is empty).
    ///
    /// # Errors
    ///
    /// As [`Inkling2CudaEngine::step_token`] and [`GraphExec::launch`].
    pub fn step_persistent(
        &mut self,
        stream: &Stream,
        graph: &GraphExec,
        token: u32,
        logits: bool,
    ) -> Result<StepOutput, Refusal> {
        if self.cursor.is_none() {
            return Err(bad("a persistent graph needs the cursor mode"));
        }
        self.check_room()?;
        // The token, its row and the cursor are copied on the legacy
        // stream: what is queued on `stream` (a commit, a flush) ends first.
        stream.synchronize()?;
        self.set_token(token)?;
        self.set_cursor()?;
        graph.launch(stream)?;
        self.finish(stream, logits)
    }

    /// Back to position 0: every convolution state zeroed (the KV caches
    /// need no clearing, since a step attends only positions written since).
    /// `stream` (the one the engine's work was queued on) is synchronized
    /// first: the zeros are copied on the legacy default stream, which the
    /// non-blocking streams do not wait for, so a commit or step still
    /// queued would write its states after the zeros (a speculative run's
    /// last commit did, and the next run began from its end states). Not
    /// the whole context: `cuCtxSynchronize` fails, and breaks the capture,
    /// while another thread captures a graph in the same context.
    ///
    /// # Errors
    ///
    /// As [`Stream::synchronize`] and [`DeviceSlice::write`].
    pub fn reset(&mut self, stream: &Stream) -> Result<(), Refusal> {
        stream.synchronize()?;
        for v in &self.visits {
            for st in [&v.k_state, &v.v_state, &v.attn_state, &v.ffn_state] {
                st.write(&vec![0.0; st.len()])?;
            }
        }
        self.pos = 0;
        Ok(())
    }

    /// Device bytes of every visit's KV cache: (sliding-window rings, global
    /// caches).
    #[must_use]
    pub fn kv_bytes(&self) -> (usize, usize) {
        let mut out = (0, 0);
        for v in &self.visits {
            if v.window == 0 {
                out.1 += v.cache.device_bytes();
            } else {
                out.0 += v.cache.device_bytes();
            }
        }
        out
    }

    /// The options the engine runs with.
    #[must_use]
    pub const fn options(&self) -> EngineOptions {
        self.opts
    }

    /// Keep a copy of every visit's appended K and V rows (after their
    /// norms, before the quantization) each step, for a reference to check
    /// the values the cache quantizes: two copies a visit per step.
    ///
    /// # Errors
    ///
    /// As the allocations.
    pub fn enable_trace(&mut self, ctx: &Context) -> Result<(), Refusal> {
        let n = self.cfg.num_kv_heads * HEAD_DIM;
        self.trace = (0..self.visits.len())
            .map(|_| Ok((DeviceSlice::zeroed(ctx, n)?, DeviceSlice::zeroed(ctx, n)?)))
            .collect::<Result<_, Refusal>>()?;
        Ok(())
    }

    /// The last step's traced K and V rows per visit (empty unless
    /// [`Inkling2CudaEngine::enable_trace`]).
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::read_on`].
    pub fn traced_kv(&self, stream: &Stream) -> Result<KvRows, Refusal> {
        self.trace
            .iter()
            .map(|(k, v)| Ok((k.read_on(stream)?, v.read_on(stream)?)))
            .collect()
    }

    /// Every visit's K and V caches, read back after everything queued on
    /// `stream`.
    ///
    /// # Errors
    ///
    /// As [`Q8KvCache::download`].
    pub fn caches(&self, stream: &Stream) -> Result<Vec<(Q8HostMatrix, Q8HostMatrix)>, Refusal> {
        stream.synchronize()?;
        self.visits
            .iter()
            .map(|v| match &v.cache {
                VisitCache::Q8(c) => c.download(),
                VisitCache::Q4(_) => Err(bad("a q4 cache: read it with caches_any")),
            })
            .collect()
    }

    /// Every visit's caches, `q8_0` or q4, read back after everything queued
    /// on `stream`.
    ///
    /// # Errors
    ///
    /// As the downloads.
    pub fn caches_any(&self, stream: &Stream) -> Result<Vec<HostCaches>, Refusal> {
        stream.synchronize()?;
        self.visits
            .iter()
            .map(|v| match &v.cache {
                VisitCache::Q8(c) => c.download().map(|(k, v)| HostCaches::Q8(k, v)),
                VisitCache::Q4(c) => c.download(stream).map(|(k, v)| HostCaches::Q4(k, v)),
            })
            .collect()
    }

    /// Visit `v`'s capacity (its ring's, for a sliding-window visit).
    #[must_use]
    pub fn capacity(&self, v: usize) -> Option<usize> {
        self.visits.get(v).map(|s| s.capacity)
    }

    /// Visit `v`'s K and V caches, read back after everything queued on
    /// `stream`.
    ///
    /// # Errors
    ///
    /// `Shape` for a visit past the last; as [`Q8KvCache::download`].
    pub fn cache(
        &self,
        stream: &Stream,
        v: usize,
    ) -> Result<(Q8HostMatrix, Q8HostMatrix), Refusal> {
        stream.synchronize()?;
        match &self
            .visits
            .get(v)
            .ok_or_else(|| bad(format!("no visit {v}")))?
            .cache
        {
            VisitCache::Q8(c) => c.download(),
            VisitCache::Q4(_) => Err(bad(format!("visit {v}'s cache is q4"))),
        }
    }

    /// Record the step at the next position into a CUDA graph (nothing
    /// runs; the position is fixed in the graph's launches).
    ///
    /// # Errors
    ///
    /// As [`Stream::capture`] and the recording.
    pub fn capture_step(&self, stream: &Stream, from: TokenSource) -> Result<GraphExec, Refusal> {
        self.check_room()?;
        let pos = self.pos;
        stream.capture(|s| self.record_step(s, pos, from, &mut no_mark))
    }

    /// Decode `token` by capturing the step into a graph and launching the
    /// graph; returns the step and the graph's kept allocations.
    ///
    /// # Errors
    ///
    /// As [`Inkling2CudaEngine::capture_step`] and [`GraphExec::launch`].
    pub fn step_token_graph(
        &mut self,
        stream: &Stream,
        token: u32,
    ) -> Result<(StepOutput, usize), Refusal> {
        self.set_token(token)?;
        let graph = self.capture_step(stream, TokenSource::Host)?;
        graph.launch(stream)?;
        let out = self.finish(stream, true)?;
        Ok((out, graph.kept()))
    }
}

/// The `dspark` (`dflash`) drafter's shape, read from its GGUF.
#[derive(Clone, Debug, PartialEq)]
pub struct DsparkConfig {
    /// `embedding_length`.
    pub hidden: usize,
    /// `block_count`.
    pub layers: usize,
    /// `attention.head_count`.
    pub heads: usize,
    /// `attention.head_count_kv`.
    pub kv_heads: usize,
    /// `feed_forward_length`.
    pub ffn: usize,
    /// `attention.layer_norm_rms_epsilon`.
    pub eps: f32,
    /// `rope.freq_base`.
    pub rope_base: f32,
    /// `rope.dimension_count`.
    pub rope_dim: usize,
    /// `attention.sliding_window` (the local layers' attended positions).
    pub window: usize,
    /// `attention.sliding_window_pattern`: per layer, local.
    pub local: Vec<bool>,
    /// Positions the global layers' caches hold.
    pub kv_capacity: usize,
}

impl DsparkConfig {
    /// Read the `dflash.*` keys.
    ///
    /// # Errors
    ///
    /// `Shape` naming a missing or inconsistent key.
    pub fn from_gguf<R>(f: &GgufFile<R>, kv_capacity: usize) -> Result<DsparkConfig, Refusal> {
        let arch = f
            .meta_str("general.architecture")
            .ok_or_else(|| bad("no general.architecture"))?
            .to_owned();
        let u = |key: &str| -> Result<usize, Refusal> {
            f.meta_u32(&format!("{arch}.{key}"))
                .map(|v| v as usize)
                .ok_or_else(|| bad(format!("no {arch}.{key}")))
        };
        let fl = |key: &str| -> Result<f32, Refusal> {
            f.meta_f32(&format!("{arch}.{key}"))
                .ok_or_else(|| bad(format!("no {arch}.{key}")))
        };
        let layers = u("block_count")?;
        let local = f
            .meta_bool_array(&format!("{arch}.attention.sliding_window_pattern"))
            .map_or_else(|| vec![false; layers], <[bool]>::to_vec);
        let cfg = DsparkConfig {
            hidden: u("embedding_length")?,
            layers,
            heads: u("attention.head_count")?,
            kv_heads: u("attention.head_count_kv")?,
            ffn: u("feed_forward_length")?,
            eps: fl("attention.layer_norm_rms_epsilon")?,
            rope_base: fl("rope.freq_base")?,
            rope_dim: u("rope.dimension_count")?,
            window: u("attention.sliding_window").unwrap_or(0),
            local,
            kv_capacity,
        };
        let ok = u("attention.key_length")? == HEAD_DIM
            && cfg.local.len() == cfg.layers
            && cfg.kv_heads > 0
            && cfg.heads.is_multiple_of(cfg.kv_heads)
            && cfg.rope_dim > 0
            && cfg.rope_dim <= HEAD_DIM
            && cfg.kv_capacity > 0
            && (!cfg.local.iter().any(|&l| l) || cfg.window > 0);
        if ok {
            Ok(cfg)
        } else {
            Err(bad(format!("dspark config {cfg:?}")))
        }
    }

    /// The cache capacity of layer `l`.
    #[must_use]
    pub fn capacity(&self, l: usize) -> usize {
        if self.local.get(l).copied().unwrap_or(false) {
            self.window
        } else {
            self.kv_capacity
        }
    }
}

#[derive(Debug)]
struct DsparkLayer {
    attn_norm: DeviceSlice<f32>,
    q_norm: DeviceSlice<f32>,
    k_norm: DeviceSlice<f32>,
    ffn_norm: DeviceSlice<f32>,
    wq: GgmlQ8Matrix,
    wk: GgmlQ8Matrix,
    wv: GgmlQ8Matrix,
    wo: GgmlQ8Matrix,
    wg: GgmlQ8Matrix,
    wu: GgmlQ8Matrix,
    wd: GgmlQ8Matrix,
    cache: Q8KvCache,
    capacity: usize,
    window: usize,
}

/// The `dspark` drafter's three layers on CUDA, one position per step, over
/// every tensor of its GGUF uploaded once.
#[derive(Debug)]
pub struct DsparkCudaEngine {
    kernels: Rc<EngineKernels>,
    cfg: DsparkConfig,
    layers: Vec<DsparkLayer>,
    output_norm: DeviceSlice<f32>,
    unused: Vec<(String, GpuTensor)>,
    rope: RopeTable,
    rel: DeviceSlice<f32>,
    sink: DeviceSlice<f32>,
    split: SplitKScratch,
    x_in: DeviceSlice<f32>,
    h: DeviceSlice<f32>,
    q: DeviceSlice<f32>,
    k: DeviceSlice<f32>,
    v: DeviceSlice<f32>,
    attn: DeviceSlice<f32>,
    o: DeviceSlice<f32>,
    r: DeviceSlice<f32>,
    g: DeviceSlice<f32>,
    u: DeviceSlice<f32>,
    a: DeviceSlice<f32>,
    d: DeviceSlice<f32>,
    outs: Vec<DeviceSlice<f32>>,
    tensors: usize,
    device_bytes: usize,
    trace: Vec<(DeviceSlice<f32>, DeviceSlice<f32>)>,
    pos: usize,
}

/// The sink logit that takes no weight: `e^(-1e30 - m)` is 0 (finite, so
/// the split-K merge's maximum stays finite).
const NO_SINK: f32 = -1e30;

impl DsparkCudaEngine {
    /// Upload every tensor of `file` and bind the drafter's: per layer
    /// `attn_norm`, `attn_q_norm`, `attn_k_norm`, `ffn_norm`, and the seven
    /// `Q8_0` matrices, then `output_norm`. The rest (the context taps'
    /// projections and the Markov head, which need the target model's
    /// hidden states) stay resident and unused.
    ///
    /// # Errors
    ///
    /// `Shape` for a tensor missing or of another type or shape; as the
    /// uploads.
    pub fn load_from_gguf<R: Read + Seek>(
        ctx: &Context,
        kernels: Rc<EngineKernels>,
        file: &mut GgufFile<R>,
        kv_capacity: usize,
    ) -> Result<DsparkCudaEngine, Refusal> {
        let cfg = DsparkConfig::from_gguf(file, kv_capacity)?;
        let names: Vec<String> = file.tensors().iter().map(|t| t.name().to_owned()).collect();
        let mut map: HashMap<String, GpuTensor> = HashMap::new();
        let mut device_bytes = 0_usize;
        for name in &names {
            let t = upload_gguf_tensor_to_gpu(ctx, file, name)?;
            device_bytes += t.device_bytes();
            map.insert(name.clone(), t);
        }
        let tensors = map.len();
        let (hd, kvw, qw) = (cfg.hidden, cfg.kv_heads * HEAD_DIM, cfg.heads * HEAD_DIM);
        let mut vector = |name: String, n: usize| -> Result<DeviceSlice<f32>, Refusal> {
            match map.remove(&name) {
                Some(GpuTensor::F32(s)) if s.len() == n => Ok(s),
                _ => Err(bad(format!("{name}: not an F32 tensor of {n}"))),
            }
        };
        let mut norms = Vec::new();
        for l in 0..cfg.layers {
            norms.push((
                vector(format!("blk.{l}.attn_norm.weight"), hd)?,
                vector(format!("blk.{l}.attn_q_norm.weight"), HEAD_DIM)?,
                vector(format!("blk.{l}.attn_k_norm.weight"), HEAD_DIM)?,
                vector(format!("blk.{l}.ffn_norm.weight"), hd)?,
            ));
        }
        let output_norm = vector(String::from("output_norm.weight"), hd)?;
        let mut matrix = |name: String, rows: usize, k: usize| -> Result<GgmlQ8Matrix, Refusal> {
            match map.remove(&name) {
                Some(GpuTensor::GgmlQ8(m)) if (m.rows() as usize, m.k() as usize) == (rows, k) => {
                    Ok(m)
                }
                _ => Err(bad(format!("{name}: not a Q8_0 {rows} x {k} matrix"))),
            }
        };
        let mut layers = Vec::with_capacity(cfg.layers);
        for (l, (attn_norm, q_norm, k_norm, ffn_norm)) in norms.into_iter().enumerate() {
            let capacity = cfg.capacity(l);
            let local = cfg.local.get(l).copied().unwrap_or(false);
            layers.push(DsparkLayer {
                attn_norm,
                q_norm,
                k_norm,
                ffn_norm,
                wq: matrix(format!("blk.{l}.attn_q.weight"), qw, hd)?,
                wk: matrix(format!("blk.{l}.attn_k.weight"), kvw, hd)?,
                wv: matrix(format!("blk.{l}.attn_v.weight"), kvw, hd)?,
                wo: matrix(format!("blk.{l}.attn_output.weight"), hd, qw)?,
                wg: matrix(format!("blk.{l}.ffn_gate.weight"), cfg.ffn, hd)?,
                wu: matrix(format!("blk.{l}.ffn_up.weight"), cfg.ffn, hd)?,
                wd: matrix(format!("blk.{l}.ffn_down.weight"), hd, cfg.ffn)?,
                cache: Q8KvCache::zeroed(ctx, cfg.kv_heads, capacity)?,
                capacity,
                window: if local { cfg.window } else { 0 },
            });
        }
        let mut unused: Vec<(String, GpuTensor)> = map.into_iter().collect();
        unused.sort_by(|a, b| a.0.cmp(&b.0));
        let z = |n: usize| DeviceSlice::<f32>::zeroed(ctx, n);
        let positions = cfg.kv_capacity.max(cfg.window);
        Ok(DsparkCudaEngine {
            rope: RopeTable::upload(ctx, positions, cfg.rope_dim, cfg.rope_base)?,
            rel: z(cfg.heads)?,
            sink: DeviceSlice::upload(ctx, &vec![NO_SINK; cfg.heads])?,
            split: SplitKScratch::new(ctx, cfg.heads, 1)?,
            x_in: z(hd)?,
            h: z(hd)?,
            q: z(qw)?,
            k: z(kvw)?,
            v: z(kvw)?,
            attn: z(qw)?,
            o: z(hd)?,
            r: z(hd)?,
            g: z(cfg.ffn)?,
            u: z(cfg.ffn)?,
            a: z(cfg.ffn)?,
            d: z(hd)?,
            outs: (0..=cfg.layers).map(|_| z(hd)).collect::<Result<_, _>>()?,
            kernels,
            layers,
            output_norm,
            unused,
            tensors,
            device_bytes,
            cfg,
            trace: Vec::new(),
            pos: 0,
        })
    }

    /// The configuration read from the file.
    #[must_use]
    pub const fn config(&self) -> &DsparkConfig {
        &self.cfg
    }

    /// Tensors uploaded, and their device bytes.
    #[must_use]
    pub const fn uploaded(&self) -> (usize, usize) {
        (self.tensors, self.device_bytes)
    }

    /// The tensors uploaded but not bound (names).
    #[must_use]
    pub fn unused(&self) -> Vec<&str> {
        self.unused.iter().map(|(n, _)| n.as_str()).collect()
    }

    /// The next position.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Queue the forward of the token in the input buffer at `pos`: each
    /// layer's output into its own buffer, then `output_norm` into the
    /// last. Idempotent at a fixed position (the KV append rewrites the same
    /// slot with the same rows), so a graph of it may be replayed.
    fn record(&self, stream: &Stream, pos: usize) -> Result<(), Refusal> {
        let (k2, k3, k4) = (&self.kernels.k2, &self.kernels.k3, &self.kernels.k4);
        let c = &self.cfg;
        let hd = u32::try_from(c.hidden).map_err(|_| Refusal::Size)?;
        let pos32 = u32::try_from(pos).map_err(|_| Refusal::Size)?;
        for (l, layer) in self.layers.iter().enumerate() {
            let x = if l == 0 {
                &self.x_in
            } else {
                &self.outs[l - 1]
            };
            k2.rmsnorm(stream, x, &layer.attn_norm, &self.h, hd, c.eps)?;
            k3.ggml_q8_0_gemv(stream, &layer.wq, &self.h, &self.q)?;
            k3.ggml_q8_0_gemv(stream, &layer.wk, &self.h, &self.k)?;
            k3.ggml_q8_0_gemv(stream, &layer.wv, &self.h, &self.v)?;
            let qk = |w| HeadNorm {
                rmsnorm: true,
                eps: c.eps,
                weight: Some(HeadWeight {
                    values: w,
                    per_head: false,
                }),
                rope: Some(HeadRope {
                    table: &self.rope,
                    pos: pos32,
                }),
                ..HeadNorm::none()
            };
            k4.head_norm(stream, &self.q, &self.q, c.heads, qk(&layer.q_norm))?;
            k4.head_norm(stream, &self.k, &self.k, c.kv_heads, qk(&layer.k_norm))?;
            k3.kv_append(stream, &self.k, &self.v, &layer.cache, pos32)?;
            if let Some((tk, tv)) = self.trace.get(l) {
                k4.row_copy(stream, &self.k, 0, tk, 0, self.k.len())?;
                k4.row_copy(stream, &self.v, 0, tv, 0, self.v.len())?;
            }
            let shape = AttentionShape {
                heads: c.heads,
                kv_heads: c.kv_heads,
                seq_len: pos + 1,
                capacity: layer.capacity,
                distances: 1,
                scale: (1.0 / (HEAD_DIM as f64).sqrt()) as f32,
            };
            k3.rel_attn_decode_splitk(
                stream,
                &self.q,
                &layer.cache,
                &self.rel,
                &self.sink,
                &self.attn,
                &self.split,
                shape,
                layer.window,
            )?;
            k3.ggml_q8_0_gemv(stream, &layer.wo, &self.attn, &self.o)?;
            k3.residual_add(stream, x, &self.o, &self.r, 1.0)?;
            k2.rmsnorm(stream, &self.r, &layer.ffn_norm, &self.h, hd, c.eps)?;
            k3.ggml_q8_0_gemv(stream, &layer.wg, &self.h, &self.g)?;
            k3.ggml_q8_0_gemv(stream, &layer.wu, &self.h, &self.u)?;
            k4.swiglu(stream, &self.g, &self.u, &self.a, false)?;
            k3.ggml_q8_0_gemv(stream, &layer.wd, &self.a, &self.d)?;
            k3.residual_add(stream, &self.r, &self.d, &self.outs[l], 1.0)?;
        }
        let last = self.layers.len();
        k2.rmsnorm(
            stream,
            &self.outs[last - 1],
            &self.output_norm,
            &self.outs[last],
            hd,
            c.eps,
        )
    }

    fn check_room(&self) -> Result<(), Refusal> {
        if self
            .layers
            .iter()
            .any(|l| l.window == 0 && self.pos >= l.capacity)
        {
            return Err(bad(format!("position {} past the KV capacity", self.pos)));
        }
        Ok(())
    }

    /// Write the input row for the next position.
    ///
    /// # Errors
    ///
    /// `Shape` for another width; as [`DeviceSlice::write`].
    pub fn set_input(&self, x: &[f32]) -> Result<(), Refusal> {
        self.x_in.write(x)
    }

    /// Run the next position eagerly on the input row `x`; every layer's
    /// output, then the normed hidden state.
    ///
    /// # Errors
    ///
    /// `Shape` for another width or a full cache; as the launches.
    pub fn step(&mut self, stream: &Stream, x: &[f32]) -> Result<Vec<Vec<f32>>, Refusal> {
        self.check_room()?;
        self.set_input(x)?;
        self.record(stream, self.pos)?;
        let outs = self
            .outs
            .iter()
            .map(|o| o.read_on(stream))
            .collect::<Result<Vec<_>, _>>()?;
        self.pos += 1;
        Ok(outs)
    }

    /// Queue the next position's forward without reading or advancing (for
    /// timing).
    ///
    /// # Errors
    ///
    /// As the launches.
    pub fn enqueue(&self, stream: &Stream) -> Result<(), Refusal> {
        self.check_room()?;
        self.record(stream, self.pos)
    }

    /// Advance past a position queued by [`DsparkCudaEngine::enqueue`] or a
    /// graph.
    pub const fn advance(&mut self) {
        self.pos += 1;
    }

    /// Record the next position's forward into a CUDA graph (replayable:
    /// see `record`).
    ///
    /// # Errors
    ///
    /// As [`Stream::capture`].
    pub fn capture_step(&self, stream: &Stream) -> Result<GraphExec, Refusal> {
        self.check_room()?;
        let pos = self.pos;
        stream.capture(|s| self.record(s, pos))
    }

    /// Keep a copy of every layer's appended K and V rows (after the norms
    /// and RoPE, before the quantization) each step.
    ///
    /// # Errors
    ///
    /// As the allocations.
    pub fn enable_trace(&mut self, ctx: &Context) -> Result<(), Refusal> {
        let n = self.cfg.kv_heads * HEAD_DIM;
        self.trace = (0..self.layers.len())
            .map(|_| Ok((DeviceSlice::zeroed(ctx, n)?, DeviceSlice::zeroed(ctx, n)?)))
            .collect::<Result<_, Refusal>>()?;
        Ok(())
    }

    /// The last step's traced K and V rows per layer.
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::read_on`].
    pub fn traced_kv(&self, stream: &Stream) -> Result<KvRows, Refusal> {
        self.trace
            .iter()
            .map(|(k, v)| Ok((k.read_on(stream)?, v.read_on(stream)?)))
            .collect()
    }

    /// Every layer's K and V caches.
    ///
    /// # Errors
    ///
    /// As [`Q8KvCache::download`].
    pub fn caches(&self, stream: &Stream) -> Result<Vec<(Q8HostMatrix, Q8HostMatrix)>, Refusal> {
        stream.synchronize()?;
        self.layers.iter().map(|l| l.cache.download()).collect()
    }

    /// Layer `l`'s K and V caches, read back after everything queued on
    /// `stream`.
    ///
    /// # Errors
    ///
    /// `Shape` for a layer past the last; as [`Q8KvCache::download`].
    pub fn cache(
        &self,
        stream: &Stream,
        l: usize,
    ) -> Result<(Q8HostMatrix, Q8HostMatrix), Refusal> {
        stream.synchronize()?;
        self.layers
            .get(l)
            .ok_or_else(|| bad(format!("no layer {l}")))?
            .cache
            .download()
    }

    /// The normed hidden state of the last step (read after a sync).
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::read_on`].
    pub fn hidden(&self, stream: &Stream) -> Result<Vec<f32>, Refusal> {
        self.outs
            .last()
            .ok_or_else(|| bad("no layers"))?
            .read_on(stream)
    }
}

#[cfg(test)]
#[path = "tests_engine.rs"]
mod tests;
