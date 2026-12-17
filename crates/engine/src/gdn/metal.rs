//! Safe, typed, length-checked Metal 4 launch wrappers for the reusable Gated
//! DeltaNet + Output-Gated Attention + Sparse MoE + Ternary Bonsai 2.5
//! (`PTQ1_0`, `Q4_0`, `FWHT_1024`) MSL module ([`super::msl::SOURCE`]).
//!
//! Zero `unsafe` code (`#![forbid(unsafe_code)]`), compiled at MSL 4.0 with
//! fast-math disabled, every buffer byte length and dimension checked before
//! dispatch.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    reason = "shapes are checked with checked arithmetic at entry; grids are rounded-up quotients"
)]

use super::msl;
use super::ptq1::{
    FWHT_BLOCK, HadamardSignMode, PTQ1_0_BLOCK_BYTES, Q2_K_BLOCK_BYTES, Q3_K_BLOCK_BYTES,
    Q4_0_BLOCK_BYTES, QK_K, QK_PTQ1_0, QK4_0, TQ1_0_BLOCK_BYTES,
};
use crate::Refusal;
use crate::ffi::metal::{Arg, Buffer, CommandBatch, Device, Pipeline, RawDispatch};
use crate::inkling2::shape;

/// Bytes per `(head, token)` slot in a `Q4_0` KV cache for `head_dim = 256`
/// (`8` blocks × `18` bytes).
pub const BONSAI_KV_Q4_ROW_BYTES: usize = 144;

/// Number of Stage-1 reduction blocks for `bonsai_argmax_stage1`.
pub const ARGMAX_STAGE1_BLOCKS: usize = 256;

/// Logit elements scanned per Stage-1 threadgroup in `bonsai_top_k_stage1`.
pub const TOPK_STAGE1_ELEMS: usize = 4096;

const CONV_SILU: usize = 0;
const QK_L2NORM: usize = 1;
const GDN_STEP: usize = 2;
const NORM_GATE: usize = 3;
const GATED_Q: usize = 4;
const MOE_ROUTER: usize = 5;
const PTQ1_GEMV: usize = 6;
const Q4_GEMV: usize = 7;
const FWHT_1024: usize = 8;
const RMSNORM: usize = 9;
const SWIGLU: usize = 10;
const EMBED_PTQ1_FWHT_INV: usize = 11;
const GDN_ALPHA_BETA_DECAY: usize = 12;
const BONSAI_Q_SPLIT_NORM_ROPE: usize = 13;
const KV_NORM_ROPE_Q4_WRITE: usize = 14;
const GQA_Q4_SPLITK: usize = 15;
const GQA_COMBINE_GATE: usize = 16;
const RESIDUAL_ADD: usize = 17;
const ARGMAX_STAGE1: usize = 18;
const ARGMAX_STAGE2: usize = 19;
const MTP_CONCAT_NORM: usize = 20;
const PTQ1_GEMV_SWIGLU: usize = 21;
const RESIDUAL_RMSNORM: usize = 22;
const EMBED_PTQ1_FWHT_INV_B: usize = 23;
const CONV_SILU_B: usize = 24;
const QK_L2NORM_PAIR_B: usize = 25;
const GDN_STEP_B: usize = 26;
const BONSAI_Q_SPLIT_NORM_ROPE_B: usize = 27;
const KV_NORM_ROPE_Q4_WRITE_B: usize = 28;
const GQA_Q4_SPLITK_B: usize = 29;
const GQA_COMBINE_GATE_B: usize = 30;
const Q4_GEMV_SWIGLU: usize = 31;
const PTQ1_GEMM_SGH: usize = 32;
const PTQ1_GEMM_SWIGLU_SGH: usize = 33;
const Q4_GEMM_SGH: usize = 34;
const ARGMAX_MAP_CHAIN: usize = 35;
const EMBED_PTQ1_FWHT_INV_DEV: usize = 36;
const COPY_F32: usize = 37;
const TOP_K_STAGE1: usize = 38;
const TOP_K_STAGE2: usize = 39;
const DRAFT_TOPK_SAMPLE_CHAIN: usize = 40;
const GQA_Q4_GROUPED: usize = 41;
const GQA_Q4_FLASH_B: usize = 42;
const CONV_SILU_TREE: usize = 43;
const GDN_STEP_TREE: usize = 44;
const CONV_SILU_PATH: usize = 45;
const GDN_STEP_PATH: usize = 46;
const GQA_Q4_TREE: usize = 47;
const KV_COMPACT_Q4: usize = 48;
const GATHER_ROWS_F32: usize = 49;
const DRAFT_TREE_SELECT_B: usize = 50;
const LORA_PROJECT_A_F32: usize = 51;
const LORA_PROJECT_B_ADD_F32: usize = 52;
const EMBED_Q2_K_B: usize = 53;
const Q3_K_GEMV_B: usize = 54;
const TQ1_0_GEMV_B: usize = 55;
const GDN_ALPHA_BETA_DECAY_F16: usize = 56;

/// Maximum batch width supported by batched Bonsai kernels (prefill up to 32).
pub const MAX_METAL_BATCH: usize = 32;

/// Compute exact IEEE-754 `f64` NeoX RoPE `(cos, sin)` pairs for position `pos`
/// packed as little-endian `float2` bytes (`rope_dim / 2 * 8` bytes).
#[must_use]
pub fn rope_cos_sin_bytes(rope_dim: usize, pos: usize, freq_base: f64) -> Vec<u8> {
    rope_cos_sin_batch_bytes(rope_dim, pos, 1, freq_base)
}

/// Compute exact IEEE-754 `f64` NeoX RoPE `(cos, sin)` pairs for `batch`
/// consecutive positions `pos0..pos0 + batch` packed as `[batch, rope_dim / 2]`
/// little-endian `float2` bytes.
#[must_use]
pub fn rope_cos_sin_batch_bytes(
    rope_dim: usize,
    pos0: usize,
    batch: usize,
    freq_base: f64,
) -> Vec<u8> {
    let half = rope_dim / 2;
    let mut invs = Vec::with_capacity(half);
    let rdim_f = rope_dim as f64;
    for i in 0..half {
        invs.push(freq_base.powf(-2.0 * (i as f64) / rdim_f));
    }
    let mut out = Vec::with_capacity(batch * half * 8);
    for bi in 0..batch {
        let pos_f = (pos0 + bi) as f64;
        for &inv in &invs {
            let (s, c) = (pos_f * inv).sin_cos();
            out.extend_from_slice(&(c as f32).to_le_bytes());
            out.extend_from_slice(&(s as f32).to_le_bytes());
        }
    }
    out
}

/// Compute exact IEEE-754 `f64` NeoX RoPE `(cos, sin)` pairs for arbitrary
/// per-row positions (e.g. token-level speculative tree depths) packed as
/// `[positions.len(), rope_dim / 2]` little-endian `float2` bytes.
#[must_use]
pub fn rope_cos_sin_positions_bytes(
    rope_dim: usize,
    positions: &[usize],
    freq_base: f64,
) -> Vec<u8> {
    let half = rope_dim / 2;
    let mut invs = Vec::with_capacity(half);
    let rdim_f = rope_dim as f64;
    for i in 0..half {
        invs.push(freq_base.powf(-2.0 * (i as f64) / rdim_f));
    }
    let mut out = Vec::with_capacity(positions.len() * half * 8);
    for &pos in positions {
        let pos_f = pos as f64;
        for &inv in &invs {
            let (s, c) = (pos_f * inv).sin_cos();
            out.extend_from_slice(&(c as f32).to_le_bytes());
            out.extend_from_slice(&(s as f32).to_le_bytes());
        }
    }
    out
}

fn u32_of(value: usize) -> Result<u32, Refusal> {
    u32::try_from(value).map_err(|_| Refusal::Size)
}

fn check_bytes(
    kn: &'static str,
    name: &'static str,
    need: Option<usize>,
    got: usize,
) -> Result<(), Refusal> {
    let want = need.ok_or(Refusal::Size)?;
    if got < want {
        return Err(shape(
            kn,
            format!("{name}: buffer has {got} bytes, need at least {want}"),
        ));
    }
    Ok(())
}

fn f32_bytes(elems: usize) -> Option<usize> {
    elems.checked_mul(4)
}

fn pack_u32s(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[derive(Debug)]
struct MppPipelines {
    ptq1_gemm_mpp8: Pipeline,
    ptq1_gemm_swiglu_mpp8: Pipeline,
    ptq1_gemm_mpp32: Pipeline,
    ptq1_gemm_swiglu_mpp32: Pipeline,
    q4_gemm_mpp8: Pipeline,
    gqa_q4_mpp_b: Option<Pipeline>,
    tq1_gemm_mpp32: Option<Pipeline>,
}

/// Compiled Metal compute pipelines for all GDN + Bonsai 2.5 ternary
/// kernels in [`msl::SOURCE`], plus optional Metal 4 matrix-unit
/// (`mpp::tensor_ops::matmul2d`) pipelines from [`msl::MPP_SOURCE`].
#[derive(Debug)]
pub struct GdnMetalKernels {
    pipes: Vec<Pipeline>,
    mpp: Option<MppPipelines>,
}

impl GdnMetalKernels {
    /// Compile [`msl::SOURCE`] + [`msl::MPP_SOURCE`] once at MSL 4.0 (safe math)
    /// when the device is Apple 10+ with Metal 4 Neural Accelerators (M5/M6+),
    /// falling back to [`msl::SOURCE`] at MSL 3.2 (`simdgroup_half8x8`) on
    /// earlier Apple Silicon GPUs.
    ///
    /// # Errors
    ///
    /// `Metal` if base compilation or pipeline creation fails.
    pub fn compile(device: &Device) -> Result<Self, Refusal> {
        let supports_mpp = device
            .words()
            .is_ok_and(|w| w.metal_family >= 4 && w.apple_family >= 10);
        let (lib, mpp) = if supports_mpp {
            let mpp_src = [msl::SOURCE, msl::MPP_SOURCE].concat();
            match device.library(&mpp_src, (4, 0)) {
                Ok(ml) => {
                    let mpp = (|| {
                        let p_mpp8 = ml.raw_pipeline("ptq1_0_gemm_mpp8").ok()?;
                        let p_sg8 = ml.raw_pipeline("ptq1_0_gemm_swiglu_mpp8").ok()?;
                        let p_mpp32 = ml.raw_pipeline("ptq1_0_gemm_mpp32").ok()?;
                        let p_sg32 = ml.raw_pipeline("ptq1_0_gemm_swiglu_mpp32").ok()?;
                        let p_q4 = ml.raw_pipeline("q4_0_gemm_mpp8").ok()?;
                        if [&p_mpp8, &p_sg8, &p_mpp32, &p_sg32]
                            .iter()
                            .any(|p| p.execution_width != 32 || p.max_threads < 256)
                            || p_q4.execution_width != 32
                            || p_q4.max_threads < 128
                        {
                            return None;
                        }
                        let gqa_q4_mpp_b = ml
                            .raw_pipeline("bonsai_gqa_q4_mpp_b")
                            .ok()
                            .filter(|p| p.execution_width == 32 && p.max_threads >= 128);
                        let tq1_gemm_mpp32 = ml
                            .raw_pipeline("tq1_0_gemm_mpp32")
                            .ok()
                            .filter(|p| p.execution_width == 32 && p.max_threads >= 256);
                        Some(MppPipelines {
                            ptq1_gemm_mpp8: p_mpp8,
                            ptq1_gemm_swiglu_mpp8: p_sg8,
                            ptq1_gemm_mpp32: p_mpp32,
                            ptq1_gemm_swiglu_mpp32: p_sg32,
                            q4_gemm_mpp8: p_q4,
                            gqa_q4_mpp_b,
                            tq1_gemm_mpp32,
                        })
                    })();
                    (ml, mpp)
                }
                Err(_) => (device.library(msl::SOURCE, (3, 2))?, None),
            }
        } else {
            (device.library(msl::SOURCE, (3, 2))?, None)
        };
        let pipes = msl::ENTRIES
            .iter()
            .map(|&name| {
                let p = lib.raw_pipeline(name)?;
                if p.execution_width != 32 {
                    return Err(shape(
                        "gdn_metal_compile",
                        format!(
                            "kernel {name} has threadExecutionWidth {}, expected 32",
                            p.execution_width
                        ),
                    ));
                }
                Ok(p)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { pipes, mpp })
    }

    /// Whether Metal 4 matrix-unit (`mpp::tensor_ops::matmul2d`) pipelines compiled.
    #[must_use]
    pub const fn has_mpp(&self) -> bool {
        self.mpp.is_some()
    }

    /// Whether the Metal 4 MPP Flash-SDPA (`bonsai_gqa_q4_mpp_b`) pipeline compiled.
    #[must_use]
    pub const fn has_gqa_mpp(&self) -> bool {
        matches!(&self.mpp, Some(m) if m.gqa_q4_mpp_b.is_some())
    }

    fn pipe(&self, idx: usize) -> Result<&Pipeline, Refusal> {
        self.pipes.get(idx).ok_or(Refusal::Size)
    }

    /// Causal depthwise 1D convolution (`kernel_size = keep + 1`) + SiLU,
    /// shifting `conv_hist` (`[keep, channels]`) in place.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension or buffer-length mismatch; Metal errors on dispatch.
    pub fn conv_silu(
        &self,
        device: &Device,
        qkv_in: &Buffer,
        conv_hist: &Buffer,
        weights: &Buffer,
        out: &Buffer,
        channels: usize,
        keep: usize,
    ) -> Result<f64, Refusal> {
        let kn = "gdn_conv_silu";
        if channels == 0 {
            return Err(shape(kn, "channels must be non-zero"));
        }
        let ksize = keep.checked_add(1).ok_or(Refusal::Size)?;
        check_bytes(kn, "qkv_in", f32_bytes(channels), qkv_in.bytes())?;
        if keep > 0 {
            check_bytes(
                kn,
                "conv_hist",
                keep.checked_mul(channels).and_then(f32_bytes),
                conv_hist.bytes(),
            )?;
        }
        check_bytes(
            kn,
            "weights",
            channels.checked_mul(ksize).and_then(f32_bytes),
            weights.bytes(),
        )?;
        check_bytes(kn, "out", f32_bytes(channels), out.bytes())?;

        let params = pack_u32s(&[u32_of(channels)?, u32_of(keep)?]);
        let groups = u32_of(channels.div_ceil(256))?;
        device.run_batch(&[RawDispatch {
            pipeline: self.pipe(CONV_SILU)?,
            grid: [groups, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(qkv_in),
                Arg::Buffer(conv_hist),
                Arg::Buffer(weights),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        }])
    }

    /// Per-head L2 normalization: `out[h, i] = x[h, i] * scale / sqrt(sum(x[h]^2) + eps)`.
    ///
    /// # Errors
    ///
    /// `Shape` on invalid dimensions or non-positive `eps`; Metal errors on dispatch.
    pub fn qk_l2norm(
        &self,
        device: &Device,
        x: &Buffer,
        out: &Buffer,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        scale: f32,
    ) -> Result<f64, Refusal> {
        let kn = "gdn_qk_l2norm";
        if num_heads == 0 || head_dim == 0 || !eps.is_finite() || eps <= 0.0 || !scale.is_finite() {
            return Err(shape(kn, "invalid head dimensions, eps, or scale"));
        }
        let need = num_heads.checked_mul(head_dim).and_then(f32_bytes);
        check_bytes(kn, "x", need, x.bytes())?;
        check_bytes(kn, "out", need, out.bytes())?;

        let params = pack_u32s(&[
            u32_of(num_heads)?,
            u32_of(head_dim)?,
            eps.to_bits(),
            scale.to_bits(),
        ]);
        device.run_batch(&[RawDispatch {
            pipeline: self.pipe(QK_L2NORM)?,
            grid: [u32_of(num_heads)?, 1, 1],
            block: [32, 1, 1],
            args: &[Arg::Buffer(x), Arg::Buffer(out), Arg::Bytes(&params)],
            threadgroup_mem: &[],
        }])
    }

    /// Gated DeltaNet recurrent state update and query readout (`y = S_new * q`).
    ///
    /// # Errors
    ///
    /// `Shape` on mismatched head counts or buffer sizes; Metal errors on dispatch.
    pub fn gdn_step(
        &self,
        device: &Device,
        state: &Buffer,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        decay: &Buffer,
        beta: &Buffer,
        y: &Buffer,
        nk: usize,
        nv: usize,
        head_dim: usize,
    ) -> Result<f64, Refusal> {
        let kn = "gdn_step";
        if nk == 0 || nv == 0 || head_dim == 0 || !nv.is_multiple_of(nk) {
            return Err(shape(kn, "invalid nk/nv/head_dim"));
        }
        let state_need = nv
            .checked_mul(head_dim)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(f32_bytes);
        let qk_need = nk.checked_mul(head_dim).and_then(f32_bytes);
        let vy_need = nv.checked_mul(head_dim).and_then(f32_bytes);
        let g_need = f32_bytes(nv);
        check_bytes(kn, "state", state_need, state.bytes())?;
        check_bytes(kn, "q", qk_need, q.bytes())?;
        check_bytes(kn, "k", qk_need, k.bytes())?;
        check_bytes(kn, "v", vy_need, v.bytes())?;
        check_bytes(kn, "decay", g_need, decay.bytes())?;
        check_bytes(kn, "beta", g_need, beta.bytes())?;
        check_bytes(kn, "y", vy_need, y.bytes())?;

        let params = pack_u32s(&[u32_of(nk)?, u32_of(nv)?, u32_of(head_dim)?, 0]);
        let row_groups = u32_of(head_dim.div_ceil(4))?;
        device.run_batch(&[RawDispatch {
            pipeline: self.pipe(GDN_STEP)?,
            grid: [row_groups, u32_of(nv)?, 1],
            block: [128, 1, 1],
            args: &[
                Arg::Buffer(state),
                Arg::Buffer(q),
                Arg::Buffer(k),
                Arg::Buffer(v),
                Arg::Buffer(decay),
                Arg::Buffer(beta),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        }])
    }

    /// Per-head RMSNorm + SiLU gate (`out = rmsnorm(y, w) * silu(z)`).
    ///
    /// # Errors
    ///
    /// `Shape` on dimension/buffer mismatch; Metal errors on dispatch.
    pub fn norm_gate(
        &self,
        device: &Device,
        y: &Buffer,
        z: &Buffer,
        w: &Buffer,
        out: &Buffer,
        nv: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<f64, Refusal> {
        let kn = "gdn_norm_gate";
        if nv == 0 || head_dim == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(shape(kn, "invalid nv, head_dim, or eps"));
        }
        let vy_need = nv.checked_mul(head_dim).and_then(f32_bytes);
        check_bytes(kn, "y", vy_need, y.bytes())?;
        check_bytes(kn, "z", vy_need, z.bytes())?;
        check_bytes(kn, "w", f32_bytes(head_dim), w.bytes())?;
        check_bytes(kn, "out", vy_need, out.bytes())?;

        let params = pack_u32s(&[u32_of(nv)?, u32_of(head_dim)?, eps.to_bits()]);
        device.run_batch(&[RawDispatch {
            pipeline: self.pipe(NORM_GATE)?,
            grid: [u32_of(nv)?, 1, 1],
            block: [32, 1, 1],
            args: &[
                Arg::Buffer(y),
                Arg::Buffer(z),
                Arg::Buffer(w),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        }])
    }

    /// Split packed `[Q, Gate]` heads, apply per-head Q RMSNorm, and apply
    /// partial RoPE to dimensions `0..rope_dim`.
    ///
    /// # Errors
    ///
    /// `Shape` on invalid dimensions or buffer sizes; Metal errors on dispatch.
    pub fn gated_q_split_norm_rope(
        &self,
        device: &Device,
        q_full: &Buffer,
        q_norm: &Buffer,
        q_out: &Buffer,
        gate_out: &Buffer,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: u32,
        freq_base: f32,
        eps: f32,
    ) -> Result<f64, Refusal> {
        let kn = "gated_q_split_norm_rope";
        if n_heads == 0
            || head_dim == 0
            || rope_dim > head_dim
            || !rope_dim.is_multiple_of(2)
            || !freq_base.is_finite()
            || freq_base <= 0.0
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err(shape(kn, "invalid gated-Q dimensions or parameters"));
        }
        let half_need = n_heads.checked_mul(head_dim).and_then(f32_bytes);
        let full_need = half_need.and_then(|b| b.checked_mul(2));
        check_bytes(kn, "q_full", full_need, q_full.bytes())?;
        check_bytes(kn, "q_norm", f32_bytes(head_dim), q_norm.bytes())?;
        check_bytes(kn, "q_out", half_need, q_out.bytes())?;
        check_bytes(kn, "gate_out", half_need, gate_out.bytes())?;

        let params = pack_u32s(&[
            u32_of(n_heads)?,
            u32_of(head_dim)?,
            u32_of(rope_dim)?,
            pos,
            freq_base.to_bits(),
            eps.to_bits(),
        ]);
        device.run_batch(&[RawDispatch {
            pipeline: self.pipe(GATED_Q)?,
            grid: [u32_of(n_heads)?, 1, 1],
            block: [32, 1, 1],
            args: &[
                Arg::Buffer(q_full),
                Arg::Buffer(q_norm),
                Arg::Buffer(q_out),
                Arg::Buffer(gate_out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        }])
    }

    /// Softmax top-k sparse MoE router across `rows` token rows.
    ///
    /// # Errors
    ///
    /// `Shape` if `n_experts` is outside `1..=512` or `top_k` outside `1..=n_experts`.
    pub fn moe_router_topk_softmax(
        &self,
        device: &Device,
        logits: &Buffer,
        out_ids: &Buffer,
        out_weights: &Buffer,
        rows: usize,
        n_experts: usize,
        top_k: usize,
    ) -> Result<f64, Refusal> {
        let kn = "moe_router_topk_softmax";
        if rows == 0 || n_experts == 0 || n_experts > 512 || top_k == 0 || top_k > n_experts {
            return Err(shape(kn, "invalid router dimensions"));
        }
        check_bytes(
            kn,
            "logits",
            rows.checked_mul(n_experts).and_then(f32_bytes),
            logits.bytes(),
        )?;
        let out_need = rows.checked_mul(top_k).and_then(f32_bytes);
        check_bytes(kn, "out_ids", out_need, out_ids.bytes())?;
        check_bytes(kn, "out_weights", out_need, out_weights.bytes())?;

        let params = pack_u32s(&[u32_of(n_experts)?, u32_of(top_k)?]);
        device.run_batch(&[RawDispatch {
            pipeline: self.pipe(MOE_ROUTER)?,
            grid: [u32_of(rows)?, 1, 1],
            block: [1, 1, 1],
            args: &[
                Arg::Buffer(logits),
                Arg::Buffer(out_ids),
                Arg::Buffer(out_weights),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        }])
    }

    /// Native 1.75-bpw ternary **`PTQ1_0`** (`QK=128`, `28 B/block`) GEMV:
    /// `y[r] = dot(W_ptq1[r, ..], x[..])`.
    ///
    /// # Errors
    ///
    /// `Shape` if `rows == 0`, `k` is not a positive multiple of `128`, or
    /// buffer sizes are insufficient.
    pub fn ptq1_0_gemv(
        &self,
        device: &Device,
        w: &Buffer,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
        k: usize,
    ) -> Result<f64, Refusal> {
        let kn = "ptq1_0_gemv";
        if rows == 0 || k == 0 || !k.is_multiple_of(QK_PTQ1_0) {
            return Err(shape(
                kn,
                "rows > 0 and k must be a positive multiple of 128",
            ));
        }
        let nb = k / QK_PTQ1_0;
        let row_bytes = nb.checked_mul(PTQ1_0_BLOCK_BYTES).ok_or(Refusal::Size)?;
        check_bytes(kn, "w", rows.checked_mul(row_bytes), w.bytes())?;
        check_bytes(kn, "x", f32_bytes(k), x.bytes())?;
        check_bytes(kn, "y", f32_bytes(rows), y.bytes())?;

        let params = pack_u32s(&[u32_of(rows)?, u32_of(k)?, u32_of(row_bytes)?, u32_of(nb)?]);
        let groups = u32_of(rows.div_ceil(32))?;
        device.run_batch(&[RawDispatch {
            pipeline: self.pipe(PTQ1_GEMV)?,
            grid: [groups, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(w),
                Arg::Buffer(x),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        }])
    }

    /// Native **`Q4_0`** (`QK=32`, `18 B/block`, Bonsai MTP layer `blk.64`) GEMV:
    /// `y[r] = dot(W_q4[r, ..], x[..])`.
    ///
    /// # Errors
    ///
    /// `Shape` if `rows == 0`, `k` is not a positive multiple of `32`, or
    /// buffer sizes are insufficient.
    pub fn q4_0_gemv(
        &self,
        device: &Device,
        w: &Buffer,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
        k: usize,
    ) -> Result<f64, Refusal> {
        let kn = "q4_0_gemv";
        if rows == 0 || k == 0 || !k.is_multiple_of(QK4_0) {
            return Err(shape(
                kn,
                "rows > 0 and k must be a positive multiple of 32",
            ));
        }
        let nb = k / QK4_0;
        let row_bytes = nb.checked_mul(Q4_0_BLOCK_BYTES).ok_or(Refusal::Size)?;
        check_bytes(kn, "w", rows.checked_mul(row_bytes), w.bytes())?;
        check_bytes(kn, "x", f32_bytes(k), x.bytes())?;
        check_bytes(kn, "y", f32_bytes(rows), y.bytes())?;

        let params = pack_u32s(&[u32_of(rows)?, u32_of(k)?, u32_of(row_bytes)?, u32_of(nb)?]);
        let groups = u32_of(rows.div_ceil(32))?;
        device.run_batch(&[RawDispatch {
            pipeline: self.pipe(Q4_GEMV)?,
            grid: [groups, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(w),
                Arg::Buffer(x),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        }])
    }

    /// Normalized Sylvester **`FWHT_1024`** (`scale = 1/32`) with optional
    /// Hadamard `signs` multiply (forward `signs -> FWHT` or inverse
    /// `FWHT -> signs`) and optional `gdn_v_perm` (`[rep, nk, hd] -> [nk, rep, hd]`).
    ///
    /// # Errors
    ///
    /// `Shape` if `n` is not a positive multiple of `1024`, permutation
    /// dimensions disagree with `n`, or buffer lengths are insufficient.
    pub fn fwht_1024_hadamard(
        &self,
        device: &Device,
        x: &Buffer,
        signs: Option<&Buffer>,
        out: &Buffer,
        n: usize,
        inverse: bool,
        gdn_v_perm: Option<(usize, usize, usize)>,
    ) -> Result<f64, Refusal> {
        let kn = "fwht_1024_hadamard";
        if n == 0 || !n.is_multiple_of(FWHT_BLOCK) {
            return Err(shape(kn, "n must be a positive multiple of 1024"));
        }
        let need = f32_bytes(n);
        check_bytes(kn, "x", need, x.bytes())?;
        check_bytes(kn, "out", need, out.bytes())?;
        if let Some(s) = signs {
            check_bytes(kn, "signs", need, s.bytes())?;
        }
        let (perm_hd, perm_nk, perm_rep, perm_bit) = if let Some((hd, nk, rep)) = gdn_v_perm {
            if inverse {
                return Err(shape(kn, "gdn_v_perm is only defined for forward Hadamard"));
            }
            if hd == 0
                || nk == 0
                || rep == 0
                || hd.checked_mul(nk).and_then(|v| v.checked_mul(rep)) != Some(n)
            {
                return Err(shape(kn, "gdn_v_perm product must equal n"));
            }
            (u32_of(hd)?, u32_of(nk)?, u32_of(rep)?, 4_u32)
        } else {
            (0, 0, 0, 0)
        };
        let flags = u32::from(signs.is_some()) | (u32::from(inverse) << 1) | perm_bit;
        let params = pack_u32s(&[u32_of(n)?, flags, perm_hd, perm_nk, perm_rep]);
        let groups = u32_of(n / FWHT_BLOCK)?;
        // Bind `x` as a harmless non-null stand-in when `signs` is None (never read).
        let signs_buf = signs.unwrap_or(x);
        device.run_batch(&[RawDispatch {
            pipeline: self.pipe(FWHT_1024)?,
            grid: [groups, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(x),
                Arg::Buffer(signs_buf),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        }])
    }

    /// Row-wise RMSNorm: `out[r, i] = x[r, i] * rsqrt(mean(x[r]^2) + eps) * w[i]`.
    ///
    /// # Errors
    ///
    /// `Shape` on invalid dimensions or buffer sizes; Metal errors on dispatch.
    pub fn rmsnorm(
        &self,
        device: &Device,
        x: &Buffer,
        w: &Buffer,
        out: &Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<f64, Refusal> {
        let kn = "bonsai_rmsnorm";
        if rows == 0 || dim == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(shape(kn, "invalid rows, dim, or eps"));
        }
        let mat_need = rows.checked_mul(dim).and_then(f32_bytes);
        check_bytes(kn, "x", mat_need, x.bytes())?;
        check_bytes(kn, "w", f32_bytes(dim), w.bytes())?;
        check_bytes(kn, "out", mat_need, out.bytes())?;

        let params = pack_u32s(&[u32_of(rows)?, u32_of(dim)?, eps.to_bits()]);
        device.run_batch(&[RawDispatch {
            pipeline: self.pipe(RMSNORM)?,
            grid: [u32_of(rows)?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(x),
                Arg::Buffer(w),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        }])
    }

    /// Elementwise fused SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
    ///
    /// # Errors
    ///
    /// `Shape` if `n == 0` or buffers are too small; Metal errors on dispatch.
    pub fn swiglu(
        &self,
        device: &Device,
        gate: &Buffer,
        up: &Buffer,
        out: &Buffer,
        n: usize,
    ) -> Result<f64, Refusal> {
        let kn = "bonsai_swiglu";
        if n == 0 {
            return Err(shape(kn, "n must be non-zero"));
        }
        let need = f32_bytes(n);
        check_bytes(kn, "gate", need, gate.bytes())?;
        check_bytes(kn, "up", need, up.bytes())?;
        check_bytes(kn, "out", need, out.bytes())?;

        let params = pack_u32s(&[u32_of(n)?]);
        let groups = u32_of(n.div_ceil(256))?;
        device.run_batch(&[RawDispatch {
            pipeline: self.pipe(SWIGLU)?,
            grid: [groups, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(gate),
                Arg::Buffer(up),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        }])
    }

    // -----------------------------------------------------------------------
    // Single-CommandBatch encoders for full 64-layer + MTP Bonsai 2.5 passes
    // -----------------------------------------------------------------------

    /// Encode `gdn_conv_silu` into `batch`.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_conv_silu(
        &self,
        batch: &mut CommandBatch<'_>,
        qkv_in: &Buffer,
        conv_hist: &Buffer,
        weights: &Buffer,
        out: &Buffer,
        channels: usize,
        keep: usize,
    ) -> Result<(), Refusal> {
        let kn = "gdn_conv_silu";
        let ksize = keep.checked_add(1).ok_or(Refusal::Size)?;
        check_bytes(kn, "qkv_in", f32_bytes(channels), qkv_in.bytes())?;
        if keep > 0 {
            check_bytes(
                kn,
                "conv_hist",
                keep.checked_mul(channels).and_then(f32_bytes),
                conv_hist.bytes(),
            )?;
        }
        check_bytes(
            kn,
            "weights",
            channels.checked_mul(ksize).and_then(f32_bytes),
            weights.bytes(),
        )?;
        check_bytes(kn, "out", f32_bytes(channels), out.bytes())?;
        let params = pack_u32s(&[u32_of(channels)?, u32_of(keep)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(CONV_SILU)?,
            grid: [u32_of(channels.div_ceil(256))?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(qkv_in),
                Arg::Buffer(conv_hist),
                Arg::Buffer(weights),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode `gdn_qk_l2norm` reading from `x` at `x_byte_offset` into `batch`.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_qk_l2norm_offset(
        &self,
        batch: &mut CommandBatch<'_>,
        x: &Buffer,
        x_byte_offset: usize,
        out: &Buffer,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        scale: f32,
    ) -> Result<(), Refusal> {
        let kn = "gdn_qk_l2norm";
        let need = num_heads
            .checked_mul(head_dim)
            .and_then(f32_bytes)
            .ok_or(Refusal::Size)?;
        check_bytes(kn, "x", x_byte_offset.checked_add(need), x.bytes())?;
        check_bytes(kn, "out", Some(need), out.bytes())?;
        let params = pack_u32s(&[
            u32_of(num_heads)?,
            u32_of(head_dim)?,
            eps.to_bits(),
            scale.to_bits(),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(QK_L2NORM)?,
            grid: [u32_of(num_heads)?, 1, 1],
            block: [32, 1, 1],
            args: &[
                Arg::BufferOffset(x, x_byte_offset),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode `gdn_step` reading `v` from `v_buf` at `v_byte_offset` into `batch`.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_gdn_step_v_offset(
        &self,
        batch: &mut CommandBatch<'_>,
        state: &Buffer,
        q: &Buffer,
        k: &Buffer,
        v_buf: &Buffer,
        v_byte_offset: usize,
        decay: &Buffer,
        beta: &Buffer,
        y: &Buffer,
        nk: usize,
        nv: usize,
        head_dim: usize,
        tiled_hk: bool,
    ) -> Result<(), Refusal> {
        let kn = "gdn_step";
        if nk == 0 || nv == 0 || head_dim == 0 || !nv.is_multiple_of(nk) {
            return Err(shape(kn, "invalid nk/nv/head_dim"));
        }
        let state_need = nv
            .checked_mul(head_dim)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(f32_bytes);
        let qk_need = nk.checked_mul(head_dim).and_then(f32_bytes);
        let vy_need = nv
            .checked_mul(head_dim)
            .and_then(f32_bytes)
            .ok_or(Refusal::Size)?;
        let g_need = f32_bytes(nv);
        check_bytes(kn, "state", state_need, state.bytes())?;
        check_bytes(kn, "q", qk_need, q.bytes())?;
        check_bytes(kn, "k", qk_need, k.bytes())?;
        check_bytes(kn, "v", v_byte_offset.checked_add(vy_need), v_buf.bytes())?;
        check_bytes(kn, "decay", g_need, decay.bytes())?;
        check_bytes(kn, "beta", g_need, beta.bytes())?;
        check_bytes(kn, "y", Some(vy_need), y.bytes())?;
        let params = pack_u32s(&[
            u32_of(nk)?,
            u32_of(nv)?,
            u32_of(head_dim)?,
            u32::from(tiled_hk),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(GDN_STEP)?,
            grid: [u32_of(head_dim.div_ceil(4))?, u32_of(nv)?, 1],
            block: [128, 1, 1],
            args: &[
                Arg::Buffer(state),
                Arg::Buffer(q),
                Arg::Buffer(k),
                Arg::BufferOffset(v_buf, v_byte_offset),
                Arg::Buffer(decay),
                Arg::Buffer(beta),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode `gdn_norm_gate` into `batch`.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_norm_gate(
        &self,
        batch: &mut CommandBatch<'_>,
        y: &Buffer,
        z: &Buffer,
        w: &Buffer,
        out: &Buffer,
        nv: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        self.encode_norm_gate_b(batch, y, z, w, out, nv, head_dim, 1, eps)
    }

    /// Encode batched `gdn_norm_gate` for `rows` tokens into `batch`.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_norm_gate_b(
        &self,
        batch: &mut CommandBatch<'_>,
        y: &Buffer,
        z: &Buffer,
        w: &Buffer,
        out: &Buffer,
        nv: usize,
        head_dim: usize,
        rows: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "gdn_norm_gate";
        if rows == 0 || nv == 0 || head_dim == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(shape(kn, "invalid rows, nv, head_dim, or eps"));
        }
        let vy_need = rows
            .checked_mul(nv)
            .and_then(|n| n.checked_mul(head_dim))
            .and_then(f32_bytes);
        check_bytes(kn, "y", vy_need, y.bytes())?;
        check_bytes(kn, "z", vy_need, z.bytes())?;
        check_bytes(kn, "w", f32_bytes(head_dim), w.bytes())?;
        check_bytes(kn, "out", vy_need, out.bytes())?;
        let params = pack_u32s(&[u32_of(nv)?, u32_of(head_dim)?, eps.to_bits()]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(NORM_GATE)?,
            grid: [u32_of(nv)?, u32_of(rows)?, 1],
            block: [32, 1, 1],
            args: &[
                Arg::Buffer(y),
                Arg::Buffer(z),
                Arg::Buffer(w),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode `ptq1_0_gemv` into `batch`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension mismatch; `Metal` on encode failure.
    pub fn encode_ptq1_0_gemv(
        &self,
        batch: &mut CommandBatch<'_>,
        w: &Buffer,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
        k: usize,
    ) -> Result<(), Refusal> {
        let kn = "ptq1_0_gemv";
        if rows == 0 || k == 0 || !k.is_multiple_of(QK_PTQ1_0) {
            return Err(shape(
                kn,
                "rows > 0 and k must be a positive multiple of 128",
            ));
        }
        let nb = k / QK_PTQ1_0;
        let row_bytes = nb.checked_mul(PTQ1_0_BLOCK_BYTES).ok_or(Refusal::Size)?;
        check_bytes(kn, "w", rows.checked_mul(row_bytes), w.bytes())?;
        check_bytes(kn, "x", f32_bytes(k), x.bytes())?;
        check_bytes(kn, "y", f32_bytes(rows), y.bytes())?;
        let params = pack_u32s(&[u32_of(rows)?, u32_of(k)?, u32_of(row_bytes)?, u32_of(nb)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(PTQ1_GEMV)?,
            grid: [u32_of(rows.div_ceil(32))?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(w),
                Arg::Buffer(x),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode `q4_0_gemv` into `batch`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension mismatch; `Metal` on encode failure.
    pub fn encode_q4_0_gemv(
        &self,
        batch: &mut CommandBatch<'_>,
        w: &Buffer,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
        k: usize,
    ) -> Result<(), Refusal> {
        let kn = "q4_0_gemv";
        if rows == 0 || k == 0 || !k.is_multiple_of(QK4_0) {
            return Err(shape(
                kn,
                "rows > 0 and k must be a positive multiple of 32",
            ));
        }
        let nb = k / QK4_0;
        let row_bytes = nb.checked_mul(Q4_0_BLOCK_BYTES).ok_or(Refusal::Size)?;
        check_bytes(kn, "w", rows.checked_mul(row_bytes), w.bytes())?;
        check_bytes(kn, "x", f32_bytes(k), x.bytes())?;
        check_bytes(kn, "y", f32_bytes(rows), y.bytes())?;
        let params = pack_u32s(&[u32_of(rows)?, u32_of(k)?, u32_of(row_bytes)?, u32_of(nb)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(Q4_GEMV)?,
            grid: [u32_of(rows.div_ceil(32))?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(w),
                Arg::Buffer(x),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode fused `Q4_0` FFN `gate` + `up` GEMV + `SwiGLU` for `B = 1`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension/buffer mismatch; `Metal` on encode failure.
    pub fn encode_q4_0_gemv_swiglu(
        &self,
        batch: &mut CommandBatch<'_>,
        w_gate: &Buffer,
        w_up: &Buffer,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        k: usize,
    ) -> Result<(), Refusal> {
        let kn = "q4_0_gemv_swiglu";
        if rows == 0 || k == 0 || !k.is_multiple_of(QK4_0) {
            return Err(shape(
                kn,
                "rows > 0 and k must be a positive multiple of 32",
            ));
        }
        let nb = k / QK4_0;
        let row_bytes = nb.checked_mul(Q4_0_BLOCK_BYTES).ok_or(Refusal::Size)?;
        let w_need = rows.checked_mul(row_bytes);
        check_bytes(kn, "w_gate", w_need, w_gate.bytes())?;
        check_bytes(kn, "w_up", w_need, w_up.bytes())?;
        check_bytes(kn, "x", f32_bytes(k), x.bytes())?;
        check_bytes(kn, "out", f32_bytes(rows), out.bytes())?;
        let params = pack_u32s(&[u32_of(rows)?, u32_of(k)?, u32_of(row_bytes)?, u32_of(nb)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(Q4_GEMV_SWIGLU)?,
            grid: [u32_of(rows.div_ceil(32))?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(w_gate),
                Arg::Buffer(w_up),
                Arg::Buffer(x),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode batched `Q4_0` GEMM for `batch_size >= 1` tokens using Metal 4 MPP
    /// when available, otherwise MSL 3.2 `simdgroup_half8x8 -> float8x8`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension/buffer mismatch; `Metal` on encode failure.
    pub fn encode_q4_0_gemm_b(
        &self,
        batch: &mut CommandBatch<'_>,
        w: &Buffer,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
        k: usize,
        batch_size: usize,
    ) -> Result<(), Refusal> {
        if batch_size == 1 {
            return self.encode_q4_0_gemv(batch, w, x, y, rows, k);
        }
        let kn = "q4_0_gemm_b";
        if rows == 0 || k == 0 || !k.is_multiple_of(QK4_0) || batch_size == 0 {
            return Err(shape(
                kn,
                "rows > 0, k positive multiple of 32, and batch > 0 required",
            ));
        }
        let nb = k / QK4_0;
        let row_bytes = nb.checked_mul(Q4_0_BLOCK_BYTES).ok_or(Refusal::Size)?;
        check_bytes(kn, "w", rows.checked_mul(row_bytes), w.bytes())?;
        check_bytes(
            kn,
            "x",
            batch_size.checked_mul(k).and_then(f32_bytes),
            x.bytes(),
        )?;
        check_bytes(
            kn,
            "y",
            batch_size.checked_mul(rows).and_then(f32_bytes),
            y.bytes(),
        )?;
        let params = pack_u32s(&[
            u32_of(rows)?,
            u32_of(k)?,
            u32_of(row_bytes)?,
            u32_of(nb)?,
            u32_of(batch_size)?,
        ]);
        let pipeline = match &self.mpp {
            Some(mpp) => &mpp.q4_gemm_mpp8,
            None => self.pipe(Q4_GEMM_SGH)?,
        };
        batch.dispatch(&RawDispatch {
            pipeline,
            grid: [u32_of(rows.div_ceil(64))?, 1, 1],
            block: [128, 1, 1],
            args: &[
                Arg::Buffer(w),
                Arg::Buffer(x),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode `fwht_1024_hadamard` into `batch`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension mismatch; `Metal` on encode failure.
    pub fn encode_fwht_1024_hadamard(
        &self,
        batch: &mut CommandBatch<'_>,
        x: &Buffer,
        signs: Option<&Buffer>,
        out: &Buffer,
        n: usize,
        inverse: bool,
        gdn_v_perm: Option<(usize, usize, usize)>,
    ) -> Result<(), Refusal> {
        self.encode_fwht_1024_hadamard_b(batch, x, signs, out, n, 1, inverse, gdn_v_perm)
    }

    /// Encode batched `fwht_1024_hadamard` across `rows` vectors into `batch`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension mismatch; `Metal` on encode failure.
    pub fn encode_fwht_1024_hadamard_b(
        &self,
        batch: &mut CommandBatch<'_>,
        x: &Buffer,
        signs: Option<&Buffer>,
        out: &Buffer,
        n: usize,
        rows: usize,
        inverse: bool,
        gdn_v_perm: Option<(usize, usize, usize)>,
    ) -> Result<(), Refusal> {
        let kn = "fwht_1024_hadamard";
        if rows == 0 || n == 0 || !n.is_multiple_of(FWHT_BLOCK) {
            return Err(shape(
                kn,
                "rows > 0 and n must be a positive multiple of 1024",
            ));
        }
        let mat_need = rows.checked_mul(n).and_then(f32_bytes);
        check_bytes(kn, "x", mat_need, x.bytes())?;
        check_bytes(kn, "out", mat_need, out.bytes())?;
        if let Some(s) = signs {
            check_bytes(kn, "signs", f32_bytes(n), s.bytes())?;
        }
        let (perm_hd, perm_nk, perm_rep, perm_bit) = if let Some((hd, nk, rep)) = gdn_v_perm {
            if inverse {
                return Err(shape(kn, "gdn_v_perm is only defined for forward Hadamard"));
            }
            if hd == 0
                || nk == 0
                || rep == 0
                || hd.checked_mul(nk).and_then(|v| v.checked_mul(rep)) != Some(n)
            {
                return Err(shape(kn, "gdn_v_perm product must equal n"));
            }
            (u32_of(hd)?, u32_of(nk)?, u32_of(rep)?, 4_u32)
        } else {
            (0, 0, 0, 0)
        };
        let flags = u32::from(signs.is_some()) | (u32::from(inverse) << 1) | perm_bit;
        let params = pack_u32s(&[u32_of(n)?, flags, perm_hd, perm_nk, perm_rep]);
        let signs_buf = signs.unwrap_or(x);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(FWHT_1024)?,
            grid: [u32_of(n / FWHT_BLOCK)?, u32_of(rows)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(x),
                Arg::Buffer(signs_buf),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode batched `fwht_1024_hadamard` with explicit `HadamardSignMode`
    /// (`Identity` / `Explicit` / `ExplicitPost`) and optional `gdn_v_perm`
    /// (`[3, 16, 128] -> [16, 3, 128]` applied before FWHT, matching `ExplicitPost`).
    ///
    /// # Errors
    ///
    /// `Shape` on dimension mismatch; `Metal` on encode failure.
    pub fn encode_fwht_1024_mode_b(
        &self,
        batch: &mut CommandBatch<'_>,
        x: &Buffer,
        signs: &Buffer,
        out: &Buffer,
        n: usize,
        rows: usize,
        sign_mode: HadamardSignMode,
        gdn_v_perm: Option<(usize, usize, usize)>,
    ) -> Result<(), Refusal> {
        let kn = "fwht_1024_mode_b";
        if rows == 0 || n == 0 || !n.is_multiple_of(FWHT_BLOCK) {
            return Err(shape(
                kn,
                "rows > 0 and n must be a positive multiple of 1024",
            ));
        }
        let mat_need = rows.checked_mul(n).and_then(f32_bytes);
        check_bytes(kn, "x", mat_need, x.bytes())?;
        check_bytes(kn, "out", mat_need, out.bytes())?;
        if sign_mode != HadamardSignMode::Identity {
            check_bytes(kn, "signs", f32_bytes(n), signs.bytes())?;
        }
        let (perm_hd, perm_nk, perm_rep, perm_bit) = if let Some((hd, nk, rep)) = gdn_v_perm {
            if hd == 0
                || nk == 0
                || rep == 0
                || hd.checked_mul(nk).and_then(|v| v.checked_mul(rep)) != Some(n)
            {
                return Err(shape(kn, "gdn_v_perm product must equal n"));
            }
            (u32_of(hd)?, u32_of(nk)?, u32_of(rep)?, 4_u32)
        } else {
            (0, 0, 0, 0)
        };
        let sign_bits = match sign_mode {
            HadamardSignMode::Identity => 0_u32,
            HadamardSignMode::Explicit => 1_u32,
            HadamardSignMode::ExplicitPost => 3_u32,
        };
        let flags = sign_bits | perm_bit;
        let params = pack_u32s(&[u32_of(n)?, flags, perm_hd, perm_nk, perm_rep]);
        let signs_buf = if sign_mode == HadamardSignMode::Identity {
            x
        } else {
            signs
        };
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(FWHT_1024)?,
            grid: [u32_of(n / FWHT_BLOCK)?, u32_of(rows)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(x),
                Arg::Buffer(signs_buf),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode `bonsai_rmsnorm` into `batch`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension mismatch; `Metal` on encode failure.
    pub fn encode_rmsnorm(
        &self,
        batch: &mut CommandBatch<'_>,
        x: &Buffer,
        w: &Buffer,
        out: &Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_rmsnorm";
        if rows == 0 || dim == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(shape(kn, "invalid rows, dim, or eps"));
        }
        let mat_need = rows.checked_mul(dim).and_then(f32_bytes);
        check_bytes(kn, "x", mat_need, x.bytes())?;
        check_bytes(kn, "w", f32_bytes(dim), w.bytes())?;
        check_bytes(kn, "out", mat_need, out.bytes())?;
        let params = pack_u32s(&[u32_of(rows)?, u32_of(dim)?, eps.to_bits()]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(RMSNORM)?,
            grid: [u32_of(rows)?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(x),
                Arg::Buffer(w),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode `bonsai_swiglu` into `batch`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension mismatch; `Metal` on encode failure.
    pub fn encode_swiglu(
        &self,
        batch: &mut CommandBatch<'_>,
        gate: &Buffer,
        up: &Buffer,
        out: &Buffer,
        n: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_swiglu";
        if n == 0 {
            return Err(shape(kn, "n must be non-zero"));
        }
        let need = f32_bytes(n);
        check_bytes(kn, "gate", need, gate.bytes())?;
        check_bytes(kn, "up", need, up.bytes())?;
        check_bytes(kn, "out", need, out.bytes())?;
        let params = pack_u32s(&[u32_of(n)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(SWIGLU)?,
            grid: [u32_of(n.div_ceil(256))?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(gate),
                Arg::Buffer(up),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode fused `PTQ1_0` token embedding unpack + inverse `FWHT_1024` + signs.
    ///
    /// # Errors
    ///
    /// `Shape` if `hidden` is not a positive multiple of `1024` or buffers are too small.
    pub fn encode_embed_ptq1_fwht_inv(
        &self,
        batch: &mut CommandBatch<'_>,
        token_embd: &Buffer,
        signs: &Buffer,
        out: &Buffer,
        tok_id: u32,
        vocab_size: usize,
        hidden: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_embed_ptq1_fwht_inv";
        if hidden == 0 || !hidden.is_multiple_of(FWHT_BLOCK) || (tok_id as usize) >= vocab_size {
            return Err(shape(kn, "invalid tok_id or hidden dimension"));
        }
        let row_bytes = (hidden / QK_PTQ1_0)
            .checked_mul(PTQ1_0_BLOCK_BYTES)
            .ok_or(Refusal::Size)?;
        check_bytes(
            kn,
            "token_embd",
            vocab_size.checked_mul(row_bytes),
            token_embd.bytes(),
        )?;
        check_bytes(kn, "signs", f32_bytes(hidden), signs.bytes())?;
        check_bytes(kn, "out", f32_bytes(hidden), out.bytes())?;
        let params = pack_u32s(&[tok_id, u32_of(hidden)?, u32_of(row_bytes)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(EMBED_PTQ1_FWHT_INV)?,
            grid: [u32_of(hidden / FWHT_BLOCK)?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(token_embd),
                Arg::Buffer(signs),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode fused F32 `alpha`/`beta` GEMV + GDN decay/beta gates.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_gdn_alpha_beta_decay(
        &self,
        batch: &mut CommandBatch<'_>,
        ssm_alpha: &Buffer,
        ssm_beta: &Buffer,
        norm_x: &Buffer,
        ssm_a: &Buffer,
        dt_bias: &Buffer,
        decay_out: &Buffer,
        beta_out: &Buffer,
        nv: usize,
        hidden: usize,
    ) -> Result<(), Refusal> {
        self.encode_gdn_alpha_beta_decay_b(
            batch, ssm_alpha, ssm_beta, norm_x, ssm_a, dt_bias, decay_out, beta_out, nv, hidden, 1,
        )
    }

    /// Encode batched fused F32 `alpha`/`beta` GEMM + GDN decay/beta gates for `rows` tokens.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_gdn_alpha_beta_decay_b(
        &self,
        batch: &mut CommandBatch<'_>,
        ssm_alpha: &Buffer,
        ssm_beta: &Buffer,
        norm_x: &Buffer,
        ssm_a: &Buffer,
        dt_bias: &Buffer,
        decay_out: &Buffer,
        beta_out: &Buffer,
        nv: usize,
        hidden: usize,
        rows: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gdn_alpha_beta_decay";
        if rows == 0 || nv == 0 || hidden == 0 {
            return Err(shape(kn, "invalid rows, nv, or hidden"));
        }
        let mat_need = nv.checked_mul(hidden).and_then(f32_bytes);
        let x_need = rows.checked_mul(hidden).and_then(f32_bytes);
        let out_need = rows.checked_mul(nv).and_then(f32_bytes);
        check_bytes(kn, "ssm_alpha", mat_need, ssm_alpha.bytes())?;
        check_bytes(kn, "ssm_beta", mat_need, ssm_beta.bytes())?;
        check_bytes(kn, "norm_x", x_need, norm_x.bytes())?;
        check_bytes(kn, "ssm_a", f32_bytes(nv), ssm_a.bytes())?;
        check_bytes(kn, "dt_bias", f32_bytes(nv), dt_bias.bytes())?;
        check_bytes(kn, "decay_out", out_need, decay_out.bytes())?;
        check_bytes(kn, "beta_out", out_need, beta_out.bytes())?;
        let params = pack_u32s(&[u32_of(nv)?, u32_of(hidden)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(GDN_ALPHA_BETA_DECAY)?,
            grid: [u32_of(nv)?, u32_of(rows)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(ssm_alpha),
                Arg::Buffer(ssm_beta),
                Arg::Buffer(norm_x),
                Arg::Buffer(ssm_a),
                Arg::Buffer(dt_bias),
                Arg::Buffer(decay_out),
                Arg::Buffer(beta_out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode Q/gate split + Q RMSNorm + `f64`-precomputed partial NeoX RoPE.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension/buffer mismatch; `Metal` on encode failure.
    pub fn encode_bonsai_q_split_norm_rope(
        &self,
        batch: &mut CommandBatch<'_>,
        q_full: &Buffer,
        q_norm: &Buffer,
        q_out: &Buffer,
        gate_out: &Buffer,
        rope_cs: &[u8],
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_q_split_norm_rope";
        if n_heads == 0
            || head_dim == 0
            || rope_dim > head_dim
            || !rope_dim.is_multiple_of(2)
            || !eps.is_finite()
            || eps <= 0.0
            || rope_cs.len() != (rope_dim / 2) * 8
        {
            return Err(shape(kn, "invalid Q split/norm/RoPE dimensions or rope_cs"));
        }
        let half_need = n_heads.checked_mul(head_dim).and_then(f32_bytes);
        let full_need = half_need.and_then(|b| b.checked_mul(2));
        check_bytes(kn, "q_full", full_need, q_full.bytes())?;
        check_bytes(kn, "q_norm", f32_bytes(head_dim), q_norm.bytes())?;
        check_bytes(kn, "q_out", half_need, q_out.bytes())?;
        check_bytes(kn, "gate_out", half_need, gate_out.bytes())?;
        let params = pack_u32s(&[
            u32_of(n_heads)?,
            u32_of(head_dim)?,
            u32_of(rope_dim)?,
            eps.to_bits(),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(BONSAI_Q_SPLIT_NORM_ROPE)?,
            grid: [u32_of(n_heads)?, 1, 1],
            block: [32, 1, 1],
            args: &[
                Arg::Buffer(q_full),
                Arg::Buffer(q_norm),
                Arg::Buffer(q_out),
                Arg::Buffer(gate_out),
                Arg::Bytes(rope_cs),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode K RMSNorm + partial NeoX RoPE + bit-exact `Q4_0` KV cache write.
    ///
    /// # Errors
    ///
    /// `Shape` if `head_dim != 256`, `pos >= max_seq`, or buffers are too small.
    pub fn encode_kv_norm_rope_q4_write(
        &self,
        batch: &mut CommandBatch<'_>,
        k_in: &Buffer,
        v_in: &Buffer,
        k_norm: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        rope_cs: &[u8],
        n_kv_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        max_seq: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_kv_norm_rope_q4_write";
        if n_kv_heads == 0
            || head_dim != 256
            || rope_dim > head_dim
            || !rope_dim.is_multiple_of(2)
            || !eps.is_finite()
            || eps <= 0.0
            || pos >= max_seq
            || rope_cs.len() != (rope_dim / 2) * 8
        {
            return Err(shape(
                kn,
                "requires n_kv_heads > 0, head_dim == 256, even rope_dim <= 256, pos < max_seq",
            ));
        }
        let kv_in_need = n_kv_heads.checked_mul(head_dim).and_then(f32_bytes);
        check_bytes(kn, "k_in", kv_in_need, k_in.bytes())?;
        check_bytes(kn, "v_in", kv_in_need, v_in.bytes())?;
        check_bytes(kn, "k_norm", f32_bytes(head_dim), k_norm.bytes())?;
        let cache_need = n_kv_heads
            .checked_mul(max_seq)
            .and_then(|n| n.checked_mul(BONSAI_KV_Q4_ROW_BYTES));
        check_bytes(kn, "k_cache", cache_need, k_cache.bytes())?;
        check_bytes(kn, "v_cache", cache_need, v_cache.bytes())?;
        let params = pack_u32s(&[
            u32_of(n_kv_heads)?,
            u32_of(head_dim)?,
            u32_of(rope_dim)?,
            u32_of(pos)?,
            u32_of(max_seq)?,
            eps.to_bits(),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(KV_NORM_ROPE_Q4_WRITE)?,
            grid: [u32_of(n_kv_heads)?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(k_in),
                Arg::Buffer(v_in),
                Arg::Buffer(k_norm),
                Arg::Buffer(k_cache),
                Arg::Buffer(v_cache),
                Arg::Bytes(rope_cs),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode split-K `Q4_0` GQA + gated combine (`out = gqa(q, k, v) * sigmoid(gate)`).
    ///
    /// # Errors
    ///
    /// `Shape` on invalid dimensions or buffer sizes; `Metal` on encode failure.
    pub fn encode_gqa_q4_gated(
        &self,
        batch: &mut CommandBatch<'_>,
        q: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        gate: &Buffer,
        part_m: &Buffer,
        part_l: &Buffer,
        part_o: &Buffer,
        out: &Buffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        max_seq: usize,
        n_splits: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gqa_q4_splitk";
        if n_heads == 0
            || n_kv_heads == 0
            || head_dim != 256
            || seq_len == 0
            || seq_len > max_seq
            || n_splits == 0
            || !n_heads.is_multiple_of(n_kv_heads)
        {
            return Err(shape(kn, "invalid GQA parameters"));
        }
        let q_need = n_heads.checked_mul(head_dim).and_then(f32_bytes);
        let cache_need = n_kv_heads
            .checked_mul(max_seq)
            .and_then(|n| n.checked_mul(BONSAI_KV_Q4_ROW_BYTES));
        let pm_need = n_heads.checked_mul(n_splits).and_then(f32_bytes);
        let po_need = n_heads
            .checked_mul(n_splits)
            .and_then(|n| n.checked_mul(head_dim))
            .and_then(f32_bytes);
        check_bytes(kn, "q", q_need, q.bytes())?;
        check_bytes(kn, "k_cache", cache_need, k_cache.bytes())?;
        check_bytes(kn, "v_cache", cache_need, v_cache.bytes())?;
        check_bytes(kn, "gate", q_need, gate.bytes())?;
        check_bytes(kn, "part_m", pm_need, part_m.bytes())?;
        check_bytes(kn, "part_l", pm_need, part_l.bytes())?;
        check_bytes(kn, "part_o", po_need, part_o.bytes())?;
        check_bytes(kn, "out", q_need, out.bytes())?;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let split_params = pack_u32s(&[
            u32_of(n_heads)?,
            u32_of(n_kv_heads)?,
            u32_of(head_dim)?,
            u32_of(seq_len)?,
            u32_of(max_seq)?,
            u32_of(n_splits)?,
            scale.to_bits(),
        ]);
        let group = n_heads / n_kv_heads;
        let use_grouped = (1..=8).contains(&group)
            && self
                .pipe(GQA_Q4_GROUPED)
                .is_ok_and(|p| p.max_threads >= (group * 32) as u64);
        if use_grouped {
            batch.dispatch(&RawDispatch {
                pipeline: self.pipe(GQA_Q4_GROUPED)?,
                grid: [u32_of(n_kv_heads)?, u32_of(n_splits)?, 1],
                block: [u32_of(group * 32)?, 1, 1],
                args: &[
                    Arg::Buffer(q),
                    Arg::Buffer(k_cache),
                    Arg::Buffer(v_cache),
                    Arg::Buffer(part_m),
                    Arg::Buffer(part_l),
                    Arg::Buffer(part_o),
                    Arg::Bytes(&split_params),
                ],
                threadgroup_mem: &[],
            })?;
        } else {
            batch.dispatch(&RawDispatch {
                pipeline: self.pipe(GQA_Q4_SPLITK)?,
                grid: [u32_of(n_heads)?, u32_of(n_splits)?, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(q),
                    Arg::Buffer(k_cache),
                    Arg::Buffer(v_cache),
                    Arg::Buffer(part_m),
                    Arg::Buffer(part_l),
                    Arg::Buffer(part_o),
                    Arg::Bytes(&split_params),
                ],
                threadgroup_mem: &[],
            })?;
        }
        let combine_params = pack_u32s(&[u32_of(n_heads)?, u32_of(head_dim)?, u32_of(n_splits)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(GQA_COMBINE_GATE)?,
            grid: [u32_of(n_heads)?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(part_m),
                Arg::Buffer(part_l),
                Arg::Buffer(part_o),
                Arg::Buffer(gate),
                Arg::Buffer(out),
                Arg::Bytes(&combine_params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode in-place residual add (`h[i] += delta[i]`).
    ///
    /// # Errors
    ///
    /// `Shape` on buffer mismatch; `Metal` on encode failure.
    pub fn encode_residual_add(
        &self,
        batch: &mut CommandBatch<'_>,
        h: &Buffer,
        delta: &Buffer,
        n: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_residual_add";
        if n == 0 {
            return Err(shape(kn, "n must be non-zero"));
        }
        let need = f32_bytes(n);
        check_bytes(kn, "h", need, h.bytes())?;
        check_bytes(kn, "delta", need, delta.bytes())?;
        let params = pack_u32s(&[u32_of(n)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(RESIDUAL_ADD)?,
            grid: [u32_of(n.div_ceil(256))?, 1, 1],
            block: [256, 1, 1],
            args: &[Arg::Buffer(h), Arg::Buffer(delta), Arg::Bytes(&params)],
            threadgroup_mem: &[],
        })
    }

    /// Encode two-stage deterministic `argmax` over `logits[..n]` into `out_id[0]`.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer mismatch; `Metal` on encode failure.
    pub fn encode_argmax(
        &self,
        batch: &mut CommandBatch<'_>,
        logits: &Buffer,
        am_val: &Buffer,
        am_idx: &Buffer,
        out_id: &Buffer,
        n: usize,
    ) -> Result<(), Refusal> {
        self.encode_argmax_b(batch, logits, am_val, am_idx, out_id, n, 1)
    }

    /// Encode batched two-stage deterministic `argmax` over `[batch_size, n]` logits
    /// into `out_id[0..batch_size]` (ties break to lowest index).
    ///
    /// # Errors
    ///
    /// `Shape` on buffer mismatch; `Metal` on encode failure.
    pub fn encode_argmax_b(
        &self,
        batch: &mut CommandBatch<'_>,
        logits: &Buffer,
        am_val: &Buffer,
        am_idx: &Buffer,
        out_id: &Buffer,
        n: usize,
        batch_size: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_argmax";
        if n == 0 || batch_size == 0 || batch_size > MAX_METAL_BATCH {
            return Err(shape(kn, "n > 0 and batch in 1..=MAX_METAL_BATCH required"));
        }
        check_bytes(
            kn,
            "logits",
            batch_size.checked_mul(n).and_then(f32_bytes),
            logits.bytes(),
        )?;
        let stage_need = batch_size
            .checked_mul(ARGMAX_STAGE1_BLOCKS)
            .and_then(f32_bytes);
        check_bytes(kn, "am_val", stage_need, am_val.bytes())?;
        check_bytes(kn, "am_idx", stage_need, am_idx.bytes())?;
        check_bytes(kn, "out_id", f32_bytes(batch_size), out_id.bytes())?;
        let p1 = pack_u32s(&[u32_of(n)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(ARGMAX_STAGE1)?,
            grid: [u32_of(ARGMAX_STAGE1_BLOCKS)?, u32_of(batch_size)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(logits),
                Arg::Buffer(am_val),
                Arg::Buffer(am_idx),
                Arg::Bytes(&p1),
            ],
            threadgroup_mem: &[],
        })?;
        let p2 = pack_u32s(&[u32_of(ARGMAX_STAGE1_BLOCKS)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(ARGMAX_STAGE2)?,
            grid: [1, u32_of(batch_size)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(am_val),
                Arg::Buffer(am_idx),
                Arg::Buffer(out_id),
                Arg::Bytes(&p2),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode two-stage `argmax` over a `DraftHead` row table (`n` rows), map the
    /// winning row through `id_map`, and store the resulting token ID into
    /// `tok_ids[slot]` on GPU (zero host sync between MTP drafts).
    ///
    /// # Errors
    ///
    /// `Shape` on buffer mismatch; `Metal` on encode failure.
    pub fn encode_argmax_map_chain(
        &self,
        batch: &mut CommandBatch<'_>,
        logits: &Buffer,
        am_val: &Buffer,
        am_idx: &Buffer,
        id_map: &Buffer,
        tok_ids: &Buffer,
        n: usize,
        slot: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_argmax_map_chain";
        if n == 0 {
            return Err(shape(kn, "n must be non-zero"));
        }
        check_bytes(kn, "logits", f32_bytes(n), logits.bytes())?;
        check_bytes(
            kn,
            "am_val",
            f32_bytes(ARGMAX_STAGE1_BLOCKS),
            am_val.bytes(),
        )?;
        check_bytes(
            kn,
            "am_idx",
            f32_bytes(ARGMAX_STAGE1_BLOCKS),
            am_idx.bytes(),
        )?;
        check_bytes(kn, "id_map", f32_bytes(n), id_map.bytes())?;
        check_bytes(
            kn,
            "tok_ids",
            slot.checked_add(1).and_then(f32_bytes),
            tok_ids.bytes(),
        )?;
        let p1 = pack_u32s(&[u32_of(n)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(ARGMAX_STAGE1)?,
            grid: [u32_of(ARGMAX_STAGE1_BLOCKS)?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(logits),
                Arg::Buffer(am_val),
                Arg::Buffer(am_idx),
                Arg::Bytes(&p1),
            ],
            threadgroup_mem: &[],
        })?;
        let p2 = pack_u32s(&[u32_of(ARGMAX_STAGE1_BLOCKS)?, u32_of(slot)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(ARGMAX_MAP_CHAIN)?,
            grid: [1, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(am_val),
                Arg::Buffer(am_idx),
                Arg::Buffer(id_map),
                Arg::Buffer(tok_ids),
                Arg::Bytes(&p2),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode MTP `[RMSNorm(embd, enorm), RMSNorm(h_prev, hnorm)]` concatenation.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer mismatch; `Metal` on encode failure.
    pub fn encode_mtp_concat_norm(
        &self,
        batch: &mut CommandBatch<'_>,
        embd: &Buffer,
        h_prev: &Buffer,
        enorm: &Buffer,
        hnorm: &Buffer,
        out: &Buffer,
        hidden: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        self.encode_mtp_concat_norm_b(batch, embd, h_prev, enorm, hnorm, out, hidden, 1, eps)
    }

    /// Encode batched MTP `[RMSNorm(embd, enorm), RMSNorm(h_prev, hnorm)]` concatenation
    /// for `batch_size` rows into `[batch_size, 2 * hidden]`.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer mismatch; `Metal` on encode failure.
    pub fn encode_mtp_concat_norm_b(
        &self,
        batch: &mut CommandBatch<'_>,
        embd: &Buffer,
        h_prev: &Buffer,
        enorm: &Buffer,
        hnorm: &Buffer,
        out: &Buffer,
        hidden: usize,
        batch_size: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_mtp_concat_norm";
        if hidden == 0
            || batch_size == 0
            || batch_size > MAX_METAL_BATCH
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err(shape(kn, "invalid hidden, batch_size, or eps"));
        }
        let in_need = batch_size.checked_mul(hidden).and_then(f32_bytes);
        let h_need = f32_bytes(hidden);
        check_bytes(kn, "embd", in_need, embd.bytes())?;
        check_bytes(kn, "h_prev", in_need, h_prev.bytes())?;
        check_bytes(kn, "enorm", h_need, enorm.bytes())?;
        check_bytes(kn, "hnorm", h_need, hnorm.bytes())?;
        check_bytes(
            kn,
            "out",
            batch_size
                .checked_mul(2)
                .and_then(|x| x.checked_mul(hidden))
                .and_then(f32_bytes),
            out.bytes(),
        )?;
        let params = pack_u32s(&[u32_of(hidden)?, eps.to_bits()]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(MTP_CONCAT_NORM)?,
            grid: [2, u32_of(batch_size)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(embd),
                Arg::Buffer(h_prev),
                Arg::Buffer(enorm),
                Arg::Buffer(hnorm),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode device-buffered `PTQ1_0` token embedding unpack + inverse `FWHT_1024` + signs
    /// reading `tok_ids[tok_off..tok_off + batch_size]` directly from GPU memory.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension/buffer mismatch; `Metal` on encode failure.
    pub fn encode_embed_ptq1_fwht_inv_dev(
        &self,
        batch: &mut CommandBatch<'_>,
        token_embd: &Buffer,
        signs: &Buffer,
        out: &Buffer,
        tok_ids: &Buffer,
        vocab: usize,
        hidden: usize,
        tok_off: usize,
        batch_size: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_embed_ptq1_fwht_inv_dev";
        if batch_size == 0
            || batch_size > MAX_METAL_BATCH
            || vocab == 0
            || hidden == 0
            || !hidden.is_multiple_of(FWHT_BLOCK)
        {
            return Err(shape(kn, "invalid device-buffered embed parameters"));
        }
        let nb = hidden / QK_PTQ1_0;
        let row_bytes = nb.checked_mul(PTQ1_0_BLOCK_BYTES).ok_or(Refusal::Size)?;
        check_bytes(
            kn,
            "token_embd",
            vocab.checked_mul(row_bytes),
            token_embd.bytes(),
        )?;
        check_bytes(kn, "signs", f32_bytes(hidden), signs.bytes())?;
        check_bytes(
            kn,
            "out",
            batch_size.checked_mul(hidden).and_then(f32_bytes),
            out.bytes(),
        )?;
        check_bytes(
            kn,
            "tok_ids",
            tok_off.checked_add(batch_size).and_then(f32_bytes),
            tok_ids.bytes(),
        )?;
        let params = pack_u32s(&[
            u32_of(hidden)?,
            u32_of(row_bytes)?,
            u32_of(vocab)?,
            u32_of(tok_off)?,
            u32_of(batch_size)?,
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(EMBED_PTQ1_FWHT_INV_DEV)?,
            grid: [u32_of(hidden / FWHT_BLOCK)?, u32_of(batch_size)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(token_embd),
                Arg::Buffer(signs),
                Arg::Buffer(out),
                Arg::Buffer(tok_ids),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode a device-to-device `f32` slice copy (`dst[dst_off..+count] = src[src_off..+count]`).
    ///
    /// # Errors
    ///
    /// `Shape` on out-of-bounds offset/count; `Metal` on encode failure.
    pub fn encode_copy_f32(
        &self,
        batch: &mut CommandBatch<'_>,
        dst: &Buffer,
        src: &Buffer,
        dst_off: usize,
        src_off: usize,
        count: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_copy_f32";
        if count == 0 {
            return Ok(());
        }
        check_bytes(
            kn,
            "dst",
            dst_off.checked_add(count).and_then(f32_bytes),
            dst.bytes(),
        )?;
        check_bytes(
            kn,
            "src",
            src_off.checked_add(count).and_then(f32_bytes),
            src.bytes(),
        )?;
        let params = pack_u32s(&[u32_of(dst_off)?, u32_of(src_off)?, u32_of(count)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(COPY_F32)?,
            grid: [u32_of(count.div_ceil(256))?, 1, 1],
            block: [256, 1, 1],
            args: &[Arg::Buffer(dst), Arg::Buffer(src), Arg::Bytes(&params)],
            threadgroup_mem: &[],
        })
    }

    /// Encode exact 2-stage batched top-`k` (`k` in `1..=64`) over `batch_size` rows of
    /// `vocab` logits, writing sorted `(out_val, out_idx)` and row argmaxes `am_out`.
    ///
    /// # Errors
    ///
    /// `Shape` on invalid dimensions or undersized buffers; `Metal` on encode failure.
    pub fn encode_top_k_b(
        &self,
        batch: &mut CommandBatch<'_>,
        logits: &Buffer,
        cand_val: &Buffer,
        cand_idx: &Buffer,
        out_val: &Buffer,
        out_idx: &Buffer,
        am_out: &Buffer,
        vocab: usize,
        batch_size: usize,
        k: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_top_k";
        if vocab == 0
            || batch_size == 0
            || batch_size > MAX_METAL_BATCH
            || k == 0
            || k > 64
            || k > vocab
        {
            return Err(shape(kn, "invalid vocab, batch_size, or k (1..=64)"));
        }
        let n_blocks = vocab.div_ceil(TOPK_STAGE1_ELEMS);
        let n_cand = n_blocks.checked_mul(k).ok_or(Refusal::Size)?;
        if n_cand > 4096 {
            return Err(shape(kn, "stage-2 candidate count exceeds 4096"));
        }
        check_bytes(
            kn,
            "logits",
            batch_size.checked_mul(vocab).and_then(f32_bytes),
            logits.bytes(),
        )?;
        let cand_need = batch_size.checked_mul(n_cand).and_then(f32_bytes);
        check_bytes(kn, "cand_val", cand_need, cand_val.bytes())?;
        check_bytes(kn, "cand_idx", cand_need, cand_idx.bytes())?;
        let out_need = batch_size.checked_mul(k).and_then(f32_bytes);
        check_bytes(kn, "out_val", out_need, out_val.bytes())?;
        check_bytes(kn, "out_idx", out_need, out_idx.bytes())?;
        check_bytes(kn, "am_out", f32_bytes(batch_size), am_out.bytes())?;

        let p1 = pack_u32s(&[
            u32_of(vocab)?,
            u32_of(batch_size)?,
            u32_of(k)?,
            u32_of(n_blocks)?,
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(TOP_K_STAGE1)?,
            grid: [u32_of(n_blocks)?, u32_of(batch_size)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(logits),
                Arg::Buffer(cand_val),
                Arg::Buffer(cand_idx),
                Arg::Bytes(&p1),
            ],
            threadgroup_mem: &[],
        })?;

        let p2 = pack_u32s(&[u32_of(n_cand)?, u32_of(batch_size)?, u32_of(k)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(TOP_K_STAGE2)?,
            grid: [1, u32_of(batch_size)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(cand_val),
                Arg::Buffer(cand_idx),
                Arg::Buffer(out_val),
                Arg::Buffer(out_idx),
                Arg::Buffer(am_out),
                Arg::Bytes(&p2),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode Stage-1 + Stage-2 draft top-`k` open-support proposal `Q` (exact 24-bit
    /// integer CDF), 64-bit SplitMix64 draw, `DraftHead` row-to-vocab map, and zero-sync
    /// chain write into `tok_ids[slot]` for Leviathan/Chen sampled MTP verification.
    ///
    /// # Errors
    ///
    /// `Shape` on invalid dimensions, temperature, or undersized buffers; `Metal` on encode failure.
    pub fn encode_draft_topk_sample_chain(
        &self,
        batch: &mut CommandBatch<'_>,
        logits: &Buffer,
        cand_val: &Buffer,
        cand_idx: &Buffer,
        id_map: &Buffer,
        out_prob: &Buffer,
        out_id: &Buffer,
        tok_ids: &Buffer,
        vocab: usize,
        k: usize,
        slot: usize,
        base_pos: usize,
        seed: u64,
        q_temp: f32,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_draft_topk_sample_chain";
        if vocab == 0
            || k == 0
            || k > 64
            || k > vocab
            || slot == 0
            || !q_temp.is_finite()
            || q_temp <= 0.0
        {
            return Err(shape(
                kn,
                "invalid vocab, k (1..=64), slot (>=1), or q_temp",
            ));
        }
        let n_blocks = vocab.div_ceil(TOPK_STAGE1_ELEMS);
        let n_cand = n_blocks.checked_mul(k).ok_or(Refusal::Size)?;
        if n_cand > 4096 {
            return Err(shape(kn, "stage-2 candidate count exceeds 4096"));
        }
        check_bytes(kn, "logits", f32_bytes(vocab), logits.bytes())?;
        check_bytes(kn, "cand_val", f32_bytes(n_cand), cand_val.bytes())?;
        check_bytes(kn, "cand_idx", f32_bytes(n_cand), cand_idx.bytes())?;
        check_bytes(kn, "id_map", f32_bytes(vocab), id_map.bytes())?;
        let out_need = slot.checked_mul(k).and_then(f32_bytes);
        check_bytes(kn, "out_prob", out_need, out_prob.bytes())?;
        check_bytes(kn, "out_id", out_need, out_id.bytes())?;
        check_bytes(
            kn,
            "tok_ids",
            slot.checked_add(1).and_then(f32_bytes),
            tok_ids.bytes(),
        )?;

        let p1 = pack_u32s(&[u32_of(vocab)?, 1, u32_of(k)?, u32_of(n_blocks)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(TOP_K_STAGE1)?,
            grid: [u32_of(n_blocks)?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(logits),
                Arg::Buffer(cand_val),
                Arg::Buffer(cand_idx),
                Arg::Bytes(&p1),
            ],
            threadgroup_mem: &[],
        })?;

        let p2 = pack_u32s(&[
            u32_of(n_cand)?,
            u32_of(k)?,
            u32_of(slot)?,
            u32_of(base_pos)?,
            seed as u32,
            (seed >> 32) as u32,
            q_temp.to_bits(),
            u32_of(vocab)?,
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(DRAFT_TOPK_SAMPLE_CHAIN)?,
            grid: [1, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(cand_val),
                Arg::Buffer(cand_idx),
                Arg::Buffer(id_map),
                Arg::Buffer(out_prob),
                Arg::Buffer(out_id),
                Arg::Buffer(tok_ids),
                Arg::Bytes(&p2),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode fused FFN `gate` + `up` `PTQ1_0` GEMV + `SwiGLU` for `B = 1`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension/buffer mismatch; `Metal` on encode failure.
    pub fn encode_ptq1_0_gemv_swiglu(
        &self,
        batch: &mut CommandBatch<'_>,
        w_gate: &Buffer,
        w_up: &Buffer,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        k: usize,
    ) -> Result<(), Refusal> {
        let kn = "ptq1_0_gemv_swiglu";
        if rows == 0 || k == 0 || !k.is_multiple_of(QK_PTQ1_0) {
            return Err(shape(
                kn,
                "rows > 0 and k must be a positive multiple of 128",
            ));
        }
        let nb = k / QK_PTQ1_0;
        let row_bytes = nb.checked_mul(PTQ1_0_BLOCK_BYTES).ok_or(Refusal::Size)?;
        let w_need = rows.checked_mul(row_bytes);
        check_bytes(kn, "w_gate", w_need, w_gate.bytes())?;
        check_bytes(kn, "w_up", w_need, w_up.bytes())?;
        check_bytes(kn, "x", f32_bytes(k), x.bytes())?;
        check_bytes(kn, "out", f32_bytes(rows), out.bytes())?;
        let params = pack_u32s(&[u32_of(rows)?, u32_of(k)?, u32_of(row_bytes)?, u32_of(nb)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(PTQ1_GEMV_SWIGLU)?,
            grid: [u32_of(rows.div_ceil(32))?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(w_gate),
                Arg::Buffer(w_up),
                Arg::Buffer(x),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode batched `PTQ1_0` GEMM for `batch_size >= 1` tokens.
    ///
    /// Dispatches exact FP32 `ptq1_0_gemv` for `B = 1`, Metal 4 matrix-unit
    /// `ptq1_0_gemm_mpp8` (`B <= 8`) / `ptq1_0_gemm_mpp32` (`B > 8`) on M5/M6,
    /// and MSL 3.2 `ptq1_0_gemm_sgh` (`simdgroup_half8x8 -> float8x8`) otherwise.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension/buffer mismatch; `Metal` on encode failure.
    pub fn encode_ptq1_0_gemm_b(
        &self,
        batch: &mut CommandBatch<'_>,
        w: &Buffer,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
        k: usize,
        batch_size: usize,
    ) -> Result<(), Refusal> {
        if batch_size == 1 {
            return self.encode_ptq1_0_gemv(batch, w, x, y, rows, k);
        }
        let kn = "ptq1_0_gemm_b";
        if rows == 0 || k == 0 || !k.is_multiple_of(QK_PTQ1_0) || batch_size == 0 {
            return Err(shape(
                kn,
                "rows > 0, k positive multiple of 128, and batch > 0 required",
            ));
        }
        let nb = k / QK_PTQ1_0;
        let row_bytes = nb.checked_mul(PTQ1_0_BLOCK_BYTES).ok_or(Refusal::Size)?;
        check_bytes(kn, "w", rows.checked_mul(row_bytes), w.bytes())?;
        check_bytes(
            kn,
            "x",
            batch_size.checked_mul(k).and_then(f32_bytes),
            x.bytes(),
        )?;
        check_bytes(
            kn,
            "y",
            batch_size.checked_mul(rows).and_then(f32_bytes),
            y.bytes(),
        )?;
        let params = pack_u32s(&[
            u32_of(rows)?,
            u32_of(k)?,
            u32_of(row_bytes)?,
            u32_of(nb)?,
            u32_of(batch_size)?,
        ]);
        let (pipeline, grid_x, block): (&Pipeline, usize, u32) = match &self.mpp {
            Some(mpp) if batch_size <= 8 => (&mpp.ptq1_gemm_mpp8, rows.div_ceil(64), 256),
            Some(mpp) => (&mpp.ptq1_gemm_mpp32, rows.div_ceil(64), 256),
            None => (self.pipe(PTQ1_GEMM_SGH)?, rows.div_ceil(64), 128),
        };
        batch.dispatch(&RawDispatch {
            pipeline,
            grid: [u32_of(grid_x)?, 1, 1],
            block: [block, 1, 1],
            args: &[
                Arg::Buffer(w),
                Arg::Buffer(x),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode batched fused FFN `gate` + `up` `PTQ1_0` GEMM + `SwiGLU` for `batch_size >= 1`.
    ///
    /// Dispatches exact FP32 `ptq1_0_gemv_swiglu` for `B = 1`, Metal 4 MPP
    /// (`mpp8` / `mpp32`) when available, and MSL 3.2 `ptq1_0_gemm_swiglu_sgh` otherwise.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension/buffer mismatch; `Metal` on encode failure.
    pub fn encode_ptq1_0_gemm_swiglu_b(
        &self,
        batch: &mut CommandBatch<'_>,
        w_gate: &Buffer,
        w_up: &Buffer,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        k: usize,
        batch_size: usize,
    ) -> Result<(), Refusal> {
        if batch_size == 1 {
            return self.encode_ptq1_0_gemv_swiglu(batch, w_gate, w_up, x, out, rows, k);
        }
        let kn = "ptq1_0_gemm_swiglu_b";
        if rows == 0 || k == 0 || !k.is_multiple_of(QK_PTQ1_0) || batch_size == 0 {
            return Err(shape(
                kn,
                "rows > 0, k positive multiple of 128, and batch > 0 required",
            ));
        }
        let nb = k / QK_PTQ1_0;
        let row_bytes = nb.checked_mul(PTQ1_0_BLOCK_BYTES).ok_or(Refusal::Size)?;
        let w_need = rows.checked_mul(row_bytes);
        check_bytes(kn, "w_gate", w_need, w_gate.bytes())?;
        check_bytes(kn, "w_up", w_need, w_up.bytes())?;
        check_bytes(
            kn,
            "x",
            batch_size.checked_mul(k).and_then(f32_bytes),
            x.bytes(),
        )?;
        check_bytes(
            kn,
            "out",
            batch_size.checked_mul(rows).and_then(f32_bytes),
            out.bytes(),
        )?;
        let params = pack_u32s(&[
            u32_of(rows)?,
            u32_of(k)?,
            u32_of(row_bytes)?,
            u32_of(nb)?,
            u32_of(batch_size)?,
        ]);
        let (pipeline, grid_x, block): (&Pipeline, usize, u32) = match &self.mpp {
            Some(mpp) if batch_size <= 8 => (&mpp.ptq1_gemm_swiglu_mpp8, rows.div_ceil(32), 256),
            Some(mpp) => (&mpp.ptq1_gemm_swiglu_mpp32, rows.div_ceil(32), 256),
            None => (self.pipe(PTQ1_GEMM_SWIGLU_SGH)?, rows.div_ceil(32), 128),
        };
        batch.dispatch(&RawDispatch {
            pipeline,
            grid: [u32_of(grid_x)?, 1, 1],
            block: [block, 1, 1],
            args: &[
                Arg::Buffer(w_gate),
                Arg::Buffer(w_up),
                Arg::Buffer(x),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode fused in-place residual add + RMSNorm (`h += delta; out = rmsnorm(h, w)`).
    ///
    /// # Errors
    ///
    /// `Shape` on dimension/buffer mismatch; `Metal` on encode failure.
    pub fn encode_residual_rmsnorm(
        &self,
        batch: &mut CommandBatch<'_>,
        h: &Buffer,
        delta: &Buffer,
        w: &Buffer,
        out: &Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_residual_rmsnorm";
        if rows == 0 || dim == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(shape(kn, "invalid rows, dim, or eps"));
        }
        let mat_need = rows.checked_mul(dim).and_then(f32_bytes);
        check_bytes(kn, "h", mat_need, h.bytes())?;
        check_bytes(kn, "delta", mat_need, delta.bytes())?;
        check_bytes(kn, "w", f32_bytes(dim), w.bytes())?;
        check_bytes(kn, "out", mat_need, out.bytes())?;
        let params = pack_u32s(&[u32_of(rows)?, u32_of(dim)?, eps.to_bits()]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(RESIDUAL_RMSNORM)?,
            grid: [u32_of(rows)?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(h),
                Arg::Buffer(delta),
                Arg::Buffer(w),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode batched `PTQ1_0` token embedding unpack + inverse `FWHT_1024` + signs.
    ///
    /// # Errors
    ///
    /// `Shape` on out-of-range token IDs, dimension mismatch, or short buffers.
    pub fn encode_embed_ptq1_fwht_inv_b(
        &self,
        batch: &mut CommandBatch<'_>,
        token_embd: &Buffer,
        signs: &Buffer,
        out: &Buffer,
        tok_ids: &[u32],
        vocab_size: usize,
        hidden: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_embed_ptq1_fwht_inv_b";
        let bs = tok_ids.len();
        if bs == 0 || bs > MAX_METAL_BATCH || hidden == 0 || !hidden.is_multiple_of(FWHT_BLOCK) {
            return Err(shape(kn, "invalid batch or hidden dimension"));
        }
        for &tok in tok_ids {
            if (tok as usize) >= vocab_size {
                return Err(shape(kn, "tok_id out of vocab"));
            }
        }
        let row_bytes = (hidden / QK_PTQ1_0)
            .checked_mul(PTQ1_0_BLOCK_BYTES)
            .ok_or(Refusal::Size)?;
        check_bytes(
            kn,
            "token_embd",
            vocab_size.checked_mul(row_bytes),
            token_embd.bytes(),
        )?;
        check_bytes(kn, "signs", f32_bytes(hidden), signs.bytes())?;
        check_bytes(
            kn,
            "out",
            bs.checked_mul(hidden).and_then(f32_bytes),
            out.bytes(),
        )?;
        let tok_bytes = pack_u32s(tok_ids);
        let params = pack_u32s(&[u32_of(hidden)?, u32_of(row_bytes)?, u32_of(bs)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(EMBED_PTQ1_FWHT_INV_B)?,
            grid: [u32_of(hidden / FWHT_BLOCK)?, u32_of(bs)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(token_embd),
                Arg::Buffer(signs),
                Arg::Buffer(out),
                Arg::Bytes(&tok_bytes),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode batched causal depthwise conv1d + SiLU with separate input/output history buffers.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_conv_silu_b(
        &self,
        batch: &mut CommandBatch<'_>,
        qkv_in: &Buffer,
        conv_hist_in: &Buffer,
        conv_hist_out: &Buffer,
        weights: &Buffer,
        out: &Buffer,
        channels: usize,
        keep: usize,
        batch_size: usize,
    ) -> Result<(), Refusal> {
        let kn = "gdn_conv_silu_b";
        if channels == 0 || keep > 3 || batch_size == 0 || batch_size > MAX_METAL_BATCH {
            return Err(shape(kn, "invalid channels, keep (<=3), or batch"));
        }
        let ksize = keep + 1;
        let io_need = batch_size.checked_mul(channels).and_then(f32_bytes);
        check_bytes(kn, "qkv_in", io_need, qkv_in.bytes())?;
        check_bytes(kn, "out", io_need, out.bytes())?;
        if keep > 0 {
            let h_need = keep.checked_mul(channels).and_then(f32_bytes);
            check_bytes(kn, "conv_hist_in", h_need, conv_hist_in.bytes())?;
            check_bytes(kn, "conv_hist_out", h_need, conv_hist_out.bytes())?;
        }
        check_bytes(
            kn,
            "weights",
            channels.checked_mul(ksize).and_then(f32_bytes),
            weights.bytes(),
        )?;
        let params = pack_u32s(&[u32_of(channels)?, u32_of(keep)?, u32_of(batch_size)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(CONV_SILU_B)?,
            grid: [u32_of(channels.div_ceil(256))?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(qkv_in),
                Arg::Buffer(conv_hist_in),
                Arg::Buffer(conv_hist_out),
                Arg::Buffer(weights),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode fused batched Q + K L2-norm reading from strided `conv_out[batch, conv_c]`.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_qk_l2norm_pair_b(
        &self,
        batch: &mut CommandBatch<'_>,
        conv_out: &Buffer,
        q_out: &Buffer,
        k_out: &Buffer,
        nk: usize,
        head_dim: usize,
        conv_c: usize,
        batch_size: usize,
        eps: f32,
        q_scale: f32,
    ) -> Result<(), Refusal> {
        let kn = "gdn_qk_l2norm_pair_b";
        let qk_dim = nk.checked_mul(head_dim).ok_or(Refusal::Size)?;
        let two_qk = qk_dim.checked_mul(2).ok_or(Refusal::Size)?;
        if nk == 0
            || head_dim == 0
            || batch_size == 0
            || batch_size > MAX_METAL_BATCH
            || conv_c < two_qk
            || !eps.is_finite()
            || eps <= 0.0
            || !q_scale.is_finite()
        {
            return Err(shape(kn, "invalid Q/K pair L2-norm dimensions or eps"));
        }
        check_bytes(
            kn,
            "conv_out",
            batch_size.checked_mul(conv_c).and_then(f32_bytes),
            conv_out.bytes(),
        )?;
        let qk_need = batch_size.checked_mul(qk_dim).and_then(f32_bytes);
        check_bytes(kn, "q_out", qk_need, q_out.bytes())?;
        check_bytes(kn, "k_out", qk_need, k_out.bytes())?;
        let params = pack_u32s(&[
            u32_of(nk)?,
            u32_of(head_dim)?,
            u32_of(conv_c)?,
            u32_of(batch_size)?,
            eps.to_bits(),
            q_scale.to_bits(),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(QK_L2NORM_PAIR_B)?,
            grid: [
                u32_of(nk.checked_mul(2).ok_or(Refusal::Size)?)?,
                u32_of(batch_size)?,
                1,
            ],
            block: [32, 1, 1],
            args: &[
                Arg::Buffer(conv_out),
                Arg::Buffer(q_out),
                Arg::Buffer(k_out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode register-resident batched GDN recurrence (`head_dim == 128`) with
    /// separate `state_in` and `state_out` (in-place or ping-pong).
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_gdn_step_b(
        &self,
        batch: &mut CommandBatch<'_>,
        state_in: &Buffer,
        state_out: &Buffer,
        q: &Buffer,
        k: &Buffer,
        conv_v: &Buffer,
        conv_c: usize,
        v_offset: usize,
        decay: &Buffer,
        beta: &Buffer,
        y: &Buffer,
        nk: usize,
        nv: usize,
        head_dim: usize,
        batch_size: usize,
        tiled_hk: bool,
        write_y: bool,
    ) -> Result<(), Refusal> {
        let kn = "gdn_step_b";
        let v_dim = nv.checked_mul(head_dim).ok_or(Refusal::Size)?;
        let v_end = v_offset.checked_add(v_dim).ok_or(Refusal::Size)?;
        if nk == 0
            || nv == 0
            || head_dim != 128
            || !nv.is_multiple_of(nk)
            || batch_size == 0
            || batch_size > MAX_METAL_BATCH
            || conv_c < v_end
        {
            return Err(shape(kn, "invalid gdn_step_b dimensions"));
        }
        let state_need = nv
            .checked_mul(head_dim)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(f32_bytes);
        let qk_need = batch_size
            .checked_mul(nk)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(f32_bytes);
        let conv_need = batch_size.checked_mul(conv_c).and_then(f32_bytes);
        let g_need = batch_size.checked_mul(nv).and_then(f32_bytes);
        let y_need = batch_size.checked_mul(v_dim).and_then(f32_bytes);
        check_bytes(kn, "state_in", state_need, state_in.bytes())?;
        check_bytes(kn, "state_out", state_need, state_out.bytes())?;
        check_bytes(kn, "q", qk_need, q.bytes())?;
        check_bytes(kn, "k", qk_need, k.bytes())?;
        check_bytes(kn, "conv_v", conv_need, conv_v.bytes())?;
        check_bytes(kn, "decay", g_need, decay.bytes())?;
        check_bytes(kn, "beta", g_need, beta.bytes())?;
        if write_y {
            check_bytes(kn, "y", y_need, y.bytes())?;
        }
        let params = pack_u32s(&[
            u32_of(nk)?,
            u32_of(nv)?,
            u32_of(head_dim)?,
            u32_of(conv_c)?,
            u32_of(v_offset)?,
            u32_of(batch_size)?,
            u32::from(tiled_hk),
            u32::from(write_y),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(GDN_STEP_B)?,
            grid: [u32_of(head_dim / 4)?, u32_of(nv)?, 1],
            block: [128, 1, 1],
            args: &[
                Arg::Buffer(state_in),
                Arg::Buffer(state_out),
                Arg::Buffer(q),
                Arg::Buffer(k),
                Arg::Buffer(conv_v),
                Arg::Buffer(decay),
                Arg::Buffer(beta),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode batched Q/gate split + Q RMSNorm + `f64`-precomputed partial NeoX RoPE.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_bonsai_q_split_norm_rope_b(
        &self,
        batch: &mut CommandBatch<'_>,
        q_full: &Buffer,
        q_norm: &Buffer,
        q_out: &Buffer,
        gate_out: &Buffer,
        rope_cs: &[u8],
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        batch_size: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_q_split_norm_rope_b";
        if n_heads == 0
            || head_dim == 0
            || rope_dim > head_dim
            || !rope_dim.is_multiple_of(2)
            || batch_size == 0
            || batch_size > MAX_METAL_BATCH
            || !eps.is_finite()
            || eps <= 0.0
            || rope_cs.len() != batch_size * (rope_dim / 2) * 8
            || rope_cs.len() > 4096
        {
            return Err(shape(kn, "invalid batched Q split/norm/RoPE parameters"));
        }
        let half_need = batch_size
            .checked_mul(n_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .and_then(f32_bytes);
        let full_need = half_need.and_then(|b| b.checked_mul(2));
        check_bytes(kn, "q_full", full_need, q_full.bytes())?;
        check_bytes(kn, "q_norm", f32_bytes(head_dim), q_norm.bytes())?;
        check_bytes(kn, "q_out", half_need, q_out.bytes())?;
        check_bytes(kn, "gate_out", half_need, gate_out.bytes())?;
        let params = pack_u32s(&[
            u32_of(n_heads)?,
            u32_of(head_dim)?,
            u32_of(rope_dim)?,
            u32_of(batch_size)?,
            eps.to_bits(),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(BONSAI_Q_SPLIT_NORM_ROPE_B)?,
            grid: [u32_of(n_heads)?, u32_of(batch_size)?, 1],
            block: [32, 1, 1],
            args: &[
                Arg::Buffer(q_full),
                Arg::Buffer(q_norm),
                Arg::Buffer(q_out),
                Arg::Buffer(gate_out),
                Arg::Bytes(rope_cs),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode batched Q/gate split + Q RMSNorm + partial NeoX RoPE reading
    /// `f64`-precomputed `(cos, sin)` pairs from GPU buffer `rope_cs` (`batch <= 32`).
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_bonsai_q_split_norm_rope_buf(
        &self,
        batch: &mut CommandBatch<'_>,
        q_full: &Buffer,
        q_norm: &Buffer,
        q_out: &Buffer,
        gate_out: &Buffer,
        rope_cs: &Buffer,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        batch_size: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_q_split_norm_rope_b";
        if n_heads == 0
            || head_dim == 0
            || rope_dim > head_dim
            || !rope_dim.is_multiple_of(2)
            || batch_size == 0
            || batch_size > MAX_METAL_BATCH
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err(shape(kn, "invalid batched Q split/norm/RoPE parameters"));
        }
        let half_need = batch_size
            .checked_mul(n_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .and_then(f32_bytes);
        let full_need = half_need.and_then(|b| b.checked_mul(2));
        let cs_need = batch_size
            .checked_mul(rope_dim / 2)
            .and_then(|n| n.checked_mul(8));
        check_bytes(kn, "q_full", full_need, q_full.bytes())?;
        check_bytes(kn, "q_norm", f32_bytes(head_dim), q_norm.bytes())?;
        check_bytes(kn, "q_out", half_need, q_out.bytes())?;
        check_bytes(kn, "gate_out", half_need, gate_out.bytes())?;
        check_bytes(kn, "rope_cs", cs_need, rope_cs.bytes())?;
        let params = pack_u32s(&[
            u32_of(n_heads)?,
            u32_of(head_dim)?,
            u32_of(rope_dim)?,
            u32_of(batch_size)?,
            eps.to_bits(),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(BONSAI_Q_SPLIT_NORM_ROPE_B)?,
            grid: [u32_of(n_heads)?, u32_of(batch_size)?, 1],
            block: [32, 1, 1],
            args: &[
                Arg::Buffer(q_full),
                Arg::Buffer(q_norm),
                Arg::Buffer(q_out),
                Arg::Buffer(gate_out),
                Arg::Buffer(rope_cs),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode batched K RMSNorm + partial NeoX RoPE + bit-exact `Q4_0` KV cache write.
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_kv_norm_rope_q4_write_b(
        &self,
        batch: &mut CommandBatch<'_>,
        k_in: &Buffer,
        v_in: &Buffer,
        k_norm: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        rope_cs: &[u8],
        n_kv_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos0: usize,
        max_seq: usize,
        batch_size: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_kv_norm_rope_q4_write_b";
        let end_pos = pos0.checked_add(batch_size).ok_or(Refusal::Size)?;
        if n_kv_heads == 0
            || head_dim != 256
            || rope_dim > head_dim
            || !rope_dim.is_multiple_of(2)
            || batch_size == 0
            || batch_size > MAX_METAL_BATCH
            || end_pos > max_seq
            || !eps.is_finite()
            || eps <= 0.0
            || rope_cs.len() != batch_size * (rope_dim / 2) * 8
            || rope_cs.len() > 4096
        {
            return Err(shape(kn, "invalid batched KV Q4 write parameters"));
        }
        let kv_need = batch_size
            .checked_mul(n_kv_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .and_then(f32_bytes);
        check_bytes(kn, "k_in", kv_need, k_in.bytes())?;
        check_bytes(kn, "v_in", kv_need, v_in.bytes())?;
        check_bytes(kn, "k_norm", f32_bytes(head_dim), k_norm.bytes())?;
        let cache_need = n_kv_heads
            .checked_mul(max_seq)
            .and_then(|n| n.checked_mul(BONSAI_KV_Q4_ROW_BYTES));
        check_bytes(kn, "k_cache", cache_need, k_cache.bytes())?;
        check_bytes(kn, "v_cache", cache_need, v_cache.bytes())?;
        let params = pack_u32s(&[
            u32_of(n_kv_heads)?,
            u32_of(head_dim)?,
            u32_of(rope_dim)?,
            u32_of(pos0)?,
            u32_of(max_seq)?,
            u32_of(batch_size)?,
            eps.to_bits(),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(KV_NORM_ROPE_Q4_WRITE_B)?,
            grid: [u32_of(n_kv_heads)?, u32_of(batch_size)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(k_in),
                Arg::Buffer(v_in),
                Arg::Buffer(k_norm),
                Arg::Buffer(k_cache),
                Arg::Buffer(v_cache),
                Arg::Bytes(rope_cs),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode batched K RMSNorm + partial NeoX RoPE + bit-exact `Q4_0` KV cache write
    /// reading `(cos, sin)` pairs from GPU buffer `rope_cs` (`batch <= 32`).
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_kv_norm_rope_q4_write_buf(
        &self,
        batch: &mut CommandBatch<'_>,
        k_in: &Buffer,
        v_in: &Buffer,
        k_norm: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        rope_cs: &Buffer,
        n_kv_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos0: usize,
        max_seq: usize,
        batch_size: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_kv_norm_rope_q4_write_b";
        let end_pos = pos0.checked_add(batch_size).ok_or(Refusal::Size)?;
        if n_kv_heads == 0
            || head_dim != 256
            || rope_dim > head_dim
            || !rope_dim.is_multiple_of(2)
            || batch_size == 0
            || batch_size > MAX_METAL_BATCH
            || end_pos > max_seq
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err(shape(kn, "invalid batched KV Q4 write parameters"));
        }
        let kv_need = batch_size
            .checked_mul(n_kv_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .and_then(f32_bytes);
        let cs_need = batch_size
            .checked_mul(rope_dim / 2)
            .and_then(|n| n.checked_mul(8));
        check_bytes(kn, "k_in", kv_need, k_in.bytes())?;
        check_bytes(kn, "v_in", kv_need, v_in.bytes())?;
        check_bytes(kn, "k_norm", f32_bytes(head_dim), k_norm.bytes())?;
        let cache_need = n_kv_heads
            .checked_mul(max_seq)
            .and_then(|n| n.checked_mul(BONSAI_KV_Q4_ROW_BYTES));
        check_bytes(kn, "k_cache", cache_need, k_cache.bytes())?;
        check_bytes(kn, "v_cache", cache_need, v_cache.bytes())?;
        check_bytes(kn, "rope_cs", cs_need, rope_cs.bytes())?;
        let params = pack_u32s(&[
            u32_of(n_kv_heads)?,
            u32_of(head_dim)?,
            u32_of(rope_dim)?,
            u32_of(pos0)?,
            u32_of(max_seq)?,
            u32_of(batch_size)?,
            eps.to_bits(),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(KV_NORM_ROPE_Q4_WRITE_B)?,
            grid: [u32_of(n_kv_heads)?, u32_of(batch_size)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(k_in),
                Arg::Buffer(v_in),
                Arg::Buffer(k_norm),
                Arg::Buffer(k_cache),
                Arg::Buffer(v_cache),
                Arg::Buffer(rope_cs),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    fn select_gqa_b_dispatch(
        &self,
        n_heads: usize,
        n_kv_heads: usize,
        n_splits: usize,
        batch_size: usize,
    ) -> Result<(&Pipeline, [u32; 3], [u32; 3]), Refusal> {
        let group = n_heads / n_kv_heads;
        let npairs = batch_size.checked_mul(group).ok_or(Refusal::Size)?;
        if batch_size >= 2
            && let Some(gqa_mpp) = self.mpp.as_ref().and_then(|m| m.gqa_q4_mpp_b.as_ref())
        {
            return Ok((
                gqa_mpp,
                [
                    u32_of(n_kv_heads)?,
                    u32_of(npairs.div_ceil(32))?,
                    u32_of(n_splits)?,
                ],
                [128, 1, 1],
            ));
        }
        if self
            .pipe(GQA_Q4_FLASH_B)
            .is_ok_and(|p| p.max_threads >= 256)
        {
            return Ok((
                self.pipe(GQA_Q4_FLASH_B)?,
                [
                    u32_of(n_kv_heads)?,
                    u32_of(npairs.div_ceil(16))?,
                    u32_of(n_splits)?,
                ],
                [256, 1, 1],
            ));
        }
        Ok((
            self.pipe(GQA_Q4_SPLITK_B)?,
            [u32_of(n_heads)?, u32_of(n_splits)?, u32_of(batch_size)?],
            [256, 1, 1],
        ))
    }

    /// Encode batched causal `Q4_0` GQA + gated combine (`1 <= batch_size <= MAX_METAL_BATCH`).
    ///
    /// On Metal 4 Apple 10+ devices (`has_gqa_mpp()`), `batch_size >= 2` runs on
    /// `bonsai_gqa_q4_mpp_b` (overflow-safe `1/8`-scaled FP16 K/V tiles + FP32
    /// softmax/accumulation with `relaxed_precision = false`); `batch_size == 1`
    /// and pre-M5 GPUs run exact-FP32 `bonsai_gqa_q4_flash_b` (or `bonsai_gqa_q4_splitk_b`).
    ///
    /// # Errors
    ///
    /// `Shape` on buffer/dimension mismatch; `Metal` on encode failure.
    pub fn encode_gqa_q4_gated_b(
        &self,
        batch: &mut CommandBatch<'_>,
        q: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        gate: &Buffer,
        part_m: &Buffer,
        part_l: &Buffer,
        part_o: &Buffer,
        out: &Buffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos0: usize,
        max_seq: usize,
        n_splits: usize,
        batch_size: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gqa_q4_gated_b";
        let end_pos = pos0.checked_add(batch_size).ok_or(Refusal::Size)?;
        if n_heads == 0
            || n_kv_heads == 0
            || head_dim != 256
            || batch_size == 0
            || batch_size > MAX_METAL_BATCH
            || end_pos > max_seq
            || n_splits == 0
            || !n_heads.is_multiple_of(n_kv_heads)
        {
            return Err(shape(kn, "invalid batched GQA parameters"));
        }
        let q_need = batch_size
            .checked_mul(n_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .and_then(f32_bytes);
        let cache_need = n_kv_heads
            .checked_mul(max_seq)
            .and_then(|n| n.checked_mul(BONSAI_KV_Q4_ROW_BYTES));
        let pm_need = batch_size
            .checked_mul(n_heads)
            .and_then(|n| n.checked_mul(n_splits))
            .and_then(f32_bytes);
        let po_need = batch_size
            .checked_mul(n_heads)
            .and_then(|n| n.checked_mul(n_splits))
            .and_then(|n| n.checked_mul(head_dim))
            .and_then(f32_bytes);
        check_bytes(kn, "q", q_need, q.bytes())?;
        check_bytes(kn, "k_cache", cache_need, k_cache.bytes())?;
        check_bytes(kn, "v_cache", cache_need, v_cache.bytes())?;
        check_bytes(kn, "gate", q_need, gate.bytes())?;
        check_bytes(kn, "part_m", pm_need, part_m.bytes())?;
        check_bytes(kn, "part_l", pm_need, part_l.bytes())?;
        check_bytes(kn, "part_o", po_need, part_o.bytes())?;
        check_bytes(kn, "out", q_need, out.bytes())?;

        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let split_params = pack_u32s(&[
            u32_of(n_heads)?,
            u32_of(n_kv_heads)?,
            u32_of(head_dim)?,
            u32_of(pos0)?,
            u32_of(max_seq)?,
            u32_of(n_splits)?,
            u32_of(batch_size)?,
            scale.to_bits(),
        ]);
        let (pipeline, grid, block) =
            self.select_gqa_b_dispatch(n_heads, n_kv_heads, n_splits, batch_size)?;
        batch.dispatch(&RawDispatch {
            pipeline,
            grid,
            block,
            args: &[
                Arg::Buffer(q),
                Arg::Buffer(k_cache),
                Arg::Buffer(v_cache),
                Arg::Buffer(part_m),
                Arg::Buffer(part_l),
                Arg::Buffer(part_o),
                Arg::Bytes(&split_params),
            ],
            threadgroup_mem: &[],
        })?;
        let combine_params = pack_u32s(&[
            u32_of(n_heads)?,
            u32_of(head_dim)?,
            u32_of(n_splits)?,
            u32_of(batch_size)?,
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(GQA_COMBINE_GATE_B)?,
            grid: [u32_of(n_heads)?, u32_of(batch_size)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(part_m),
                Arg::Buffer(part_l),
                Arg::Buffer(part_o),
                Arg::Buffer(gate),
                Arg::Buffer(out),
                Arg::Bytes(&combine_params),
            ],
            threadgroup_mem: &[],
        })
    }

    fn validate_tree_parents(kn: &'static str, parents: &[i32]) -> Result<[u32; 16], Refusal> {
        let n_nodes = parents.len();
        if n_nodes == 0 || n_nodes > 16 {
            return Err(shape(kn, "tree n_nodes must be in 1..=16"));
        }
        if parents.first().copied() != Some(-1) {
            return Err(shape(kn, "tree root parent must be -1"));
        }
        let mut out = [(-1_i32).cast_unsigned(); 16];
        for (i, (&par, slot)) in parents.iter().zip(out.iter_mut()).enumerate() {
            if i > 0 && !usize::try_from(par).is_ok_and(|pu| pu < i) {
                return Err(shape(
                    kn,
                    format!("tree parent[{i}]={par} violates topological order"),
                ));
            }
            *slot = par.cast_unsigned();
        }
        Ok(out)
    }

    fn validate_win_nodes(
        kn: &'static str,
        win_nodes: &[usize],
    ) -> Result<([u32; 16], usize), Refusal> {
        let path_len = win_nodes.len();
        if path_len == 0 || path_len > 16 {
            return Err(shape(kn, "winning path length must be in 1..=16"));
        }
        if win_nodes.first().copied() != Some(0) {
            return Err(shape(kn, "winning path must start at root node 0"));
        }
        let mut out = [0_u32; 16];
        let mut prev = 0_usize;
        for (k, (&node, slot)) in win_nodes.iter().zip(out.iter_mut()).enumerate() {
            if node >= 16 || (k > 0 && node <= prev) {
                return Err(shape(
                    kn,
                    format!("winning path node[{k}]={node} must be strictly increasing in 0..16"),
                ));
            }
            *slot = u32_of(node)?;
            prev = node;
        }
        Ok((out, prev))
    }

    /// Encode read-only tree causal depthwise conv1d + SiLU (`N <= 16` nodes).
    ///
    /// # Errors
    ///
    /// `Shape` on invalid tree topology, dimensions, or undersized buffers; `Metal` on encode failure.
    pub fn encode_conv_silu_tree(
        &self,
        batch: &mut CommandBatch<'_>,
        qkv_in: &Buffer,
        conv_hist_in: &Buffer,
        weights: &Buffer,
        out: &Buffer,
        channels: usize,
        keep: usize,
        parents: &[i32],
    ) -> Result<(), Refusal> {
        let kn = "gdn_conv_silu_tree";
        let par_words = Self::validate_tree_parents(kn, parents)?;
        let n_nodes = parents.len();
        if channels == 0 || keep > 3 {
            return Err(shape(kn, "invalid channels or keep (<=3)"));
        }
        let ksize = keep + 1;
        let io_need = n_nodes.checked_mul(channels).and_then(f32_bytes);
        check_bytes(kn, "qkv_in", io_need, qkv_in.bytes())?;
        check_bytes(kn, "out", io_need, out.bytes())?;
        if keep > 0 {
            check_bytes(
                kn,
                "conv_hist_in",
                keep.checked_mul(channels).and_then(f32_bytes),
                conv_hist_in.bytes(),
            )?;
        }
        check_bytes(
            kn,
            "weights",
            channels.checked_mul(ksize).and_then(f32_bytes),
            weights.bytes(),
        )?;
        let mut words = Vec::with_capacity(20);
        words.extend_from_slice(&[u32_of(channels)?, u32_of(keep)?, u32_of(n_nodes)?, 0]);
        words.extend_from_slice(&par_words);
        let params = pack_u32s(&words);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(CONV_SILU_TREE)?,
            grid: [u32_of(channels.div_ceil(256))?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(qkv_in),
                Arg::Buffer(conv_hist_in),
                Arg::Buffer(weights),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode `Twig` division-free factorized register-resident GDN tree recurrence
    /// (`head_dim == 128`, `N <= 16` nodes, reads `state_in` once with zero extra state copies).
    ///
    /// # Errors
    ///
    /// `Shape` on invalid tree topology, dimensions, or undersized buffers; `Metal` on encode failure.
    pub fn encode_gdn_step_tree(
        &self,
        batch: &mut CommandBatch<'_>,
        state_in: &Buffer,
        q: &Buffer,
        k: &Buffer,
        conv_v: &Buffer,
        conv_c: usize,
        v_offset: usize,
        decay: &Buffer,
        beta: &Buffer,
        y: &Buffer,
        nk: usize,
        nv: usize,
        head_dim: usize,
        parents: &[i32],
        tiled_hk: bool,
    ) -> Result<(), Refusal> {
        let kn = "gdn_step_tree";
        let par_words = Self::validate_tree_parents(kn, parents)?;
        let n_nodes = parents.len();
        let v_dim = nv.checked_mul(head_dim).ok_or(Refusal::Size)?;
        let v_end = v_offset.checked_add(v_dim).ok_or(Refusal::Size)?;
        if nk == 0 || nv == 0 || head_dim != 128 || !nv.is_multiple_of(nk) || conv_c < v_end {
            return Err(shape(kn, "invalid gdn_step_tree dimensions"));
        }
        let state_need = nv
            .checked_mul(head_dim)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(f32_bytes);
        let qk_need = n_nodes
            .checked_mul(nk)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(f32_bytes);
        let conv_need = n_nodes.checked_mul(conv_c).and_then(f32_bytes);
        let g_need = n_nodes.checked_mul(nv).and_then(f32_bytes);
        let y_need = n_nodes.checked_mul(v_dim).and_then(f32_bytes);
        check_bytes(kn, "state_in", state_need, state_in.bytes())?;
        check_bytes(kn, "q", qk_need, q.bytes())?;
        check_bytes(kn, "k", qk_need, k.bytes())?;
        check_bytes(kn, "conv_v", conv_need, conv_v.bytes())?;
        check_bytes(kn, "decay", g_need, decay.bytes())?;
        check_bytes(kn, "beta", g_need, beta.bytes())?;
        check_bytes(kn, "y", y_need, y.bytes())?;

        let mut words = Vec::with_capacity(24);
        words.extend_from_slice(&[
            u32_of(nk)?,
            u32_of(nv)?,
            u32_of(head_dim)?,
            u32_of(conv_c)?,
            u32_of(v_offset)?,
            u32_of(n_nodes)?,
            u32::from(tiled_hk),
            0,
        ]);
        words.extend_from_slice(&par_words);
        let params = pack_u32s(&words);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(GDN_STEP_TREE)?,
            grid: [u32_of(head_dim / 4)?, u32_of(nv)?, 1],
            block: [128, 1, 1],
            args: &[
                Arg::Buffer(state_in),
                Arg::Buffer(q),
                Arg::Buffer(k),
                Arg::Buffer(conv_v),
                Arg::Buffer(decay),
                Arg::Buffer(beta),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode winning-path causal depthwise conv1d + SiLU commit along `win_nodes[0..path_len]`.
    ///
    /// # Errors
    ///
    /// `Shape` on invalid winning path, dimensions, or undersized buffers; `Metal` on encode failure.
    pub fn encode_conv_silu_path(
        &self,
        batch: &mut CommandBatch<'_>,
        qkv_in: &Buffer,
        conv_hist_in: &Buffer,
        conv_hist_out: &Buffer,
        weights: &Buffer,
        out: &Buffer,
        channels: usize,
        keep: usize,
        win_nodes: &[usize],
    ) -> Result<(), Refusal> {
        let kn = "gdn_conv_silu_path";
        let (win_words, max_node) = Self::validate_win_nodes(kn, win_nodes)?;
        let path_len = win_nodes.len();
        if channels == 0 || keep > 3 {
            return Err(shape(kn, "invalid channels or keep (<=3)"));
        }
        let ksize = keep + 1;
        let qkv_need = (max_node + 1).checked_mul(channels).and_then(f32_bytes);
        let out_need = path_len.checked_mul(channels).and_then(f32_bytes);
        check_bytes(kn, "qkv_in", qkv_need, qkv_in.bytes())?;
        check_bytes(kn, "out", out_need, out.bytes())?;
        if keep > 0 {
            let h_need = keep.checked_mul(channels).and_then(f32_bytes);
            check_bytes(kn, "conv_hist_in", h_need, conv_hist_in.bytes())?;
            check_bytes(kn, "conv_hist_out", h_need, conv_hist_out.bytes())?;
        }
        check_bytes(
            kn,
            "weights",
            channels.checked_mul(ksize).and_then(f32_bytes),
            weights.bytes(),
        )?;
        let mut words = Vec::with_capacity(20);
        words.extend_from_slice(&[u32_of(channels)?, u32_of(keep)?, u32_of(path_len)?, 0]);
        words.extend_from_slice(&win_words);
        let params = pack_u32s(&words);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(CONV_SILU_PATH)?,
            grid: [u32_of(channels.div_ceil(256))?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(qkv_in),
                Arg::Buffer(conv_hist_in),
                Arg::Buffer(conv_hist_out),
                Arg::Buffer(weights),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode winning-path GDN recurrent state commit (`state_in -> state_out`, zero GEMVs)
    /// reading packed `k_packed`/`conv_v_packed[0..path_len]` and tree-indexed `decay`/`beta`.
    ///
    /// # Errors
    ///
    /// `Shape` on invalid winning path, dimensions, or undersized buffers; `Metal` on encode failure.
    pub fn encode_gdn_step_path(
        &self,
        batch: &mut CommandBatch<'_>,
        state_in: &Buffer,
        state_out: &Buffer,
        k_packed: &Buffer,
        conv_v_packed: &Buffer,
        conv_c: usize,
        v_offset: usize,
        decay_tree: &Buffer,
        beta_tree: &Buffer,
        nk: usize,
        nv: usize,
        head_dim: usize,
        win_nodes: &[usize],
        tiled_hk: bool,
    ) -> Result<(), Refusal> {
        let kn = "gdn_step_path";
        let (win_words, max_node) = Self::validate_win_nodes(kn, win_nodes)?;
        let path_len = win_nodes.len();
        let v_dim = nv.checked_mul(head_dim).ok_or(Refusal::Size)?;
        let v_end = v_offset.checked_add(v_dim).ok_or(Refusal::Size)?;
        if nk == 0 || nv == 0 || head_dim != 128 || !nv.is_multiple_of(nk) || conv_c < v_end {
            return Err(shape(kn, "invalid gdn_step_path dimensions"));
        }
        let state_need = nv
            .checked_mul(head_dim)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(f32_bytes);
        let k_need = path_len
            .checked_mul(nk)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(f32_bytes);
        let conv_need = path_len.checked_mul(conv_c).and_then(f32_bytes);
        let g_need = (max_node + 1).checked_mul(nv).and_then(f32_bytes);
        check_bytes(kn, "state_in", state_need, state_in.bytes())?;
        check_bytes(kn, "state_out", state_need, state_out.bytes())?;
        check_bytes(kn, "k_packed", k_need, k_packed.bytes())?;
        check_bytes(kn, "conv_v_packed", conv_need, conv_v_packed.bytes())?;
        check_bytes(kn, "decay_tree", g_need, decay_tree.bytes())?;
        check_bytes(kn, "beta_tree", g_need, beta_tree.bytes())?;

        let mut words = Vec::with_capacity(24);
        words.extend_from_slice(&[
            u32_of(nk)?,
            u32_of(nv)?,
            u32_of(head_dim)?,
            u32_of(conv_c)?,
            u32_of(v_offset)?,
            u32_of(path_len)?,
            u32::from(tiled_hk),
            0,
        ]);
        words.extend_from_slice(&win_words);
        let params = pack_u32s(&words);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(GDN_STEP_PATH)?,
            grid: [u32_of(head_dim / 4)?, u32_of(nv)?, 1],
            block: [128, 1, 1],
            args: &[
                Arg::Buffer(state_in),
                Arg::Buffer(state_out),
                Arg::Buffer(k_packed),
                Arg::Buffer(conv_v_packed),
                Arg::Buffer(decay_tree),
                Arg::Buffer(beta_tree),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode tree-masked exact-FP32 compressed-domain `Q4_0` Flash-SDPA + gated combine
    /// (`1 <= batch_size <= 16`, `head_dim == 256`).
    ///
    /// Prefix slots `pp < pos0` are always visible; tree slots `pos0 <= pp < kv_end`
    /// (`kv_end - pos0 <= 16`) are visible to query row `bi` iff
    /// `(anc_mask[bi] >> (pp - pos0)) & 1 != 0`.
    ///
    /// # Errors
    ///
    /// `Shape` on invalid mask, dimensions, or undersized buffers; `Metal` on encode failure.
    #[allow(
        clippy::too_many_lines,
        reason = "checks all tree GQA buffer lengths and encodes tree split + gated combine"
    )]
    pub fn encode_gqa_q4_tree_gated(
        &self,
        batch: &mut CommandBatch<'_>,
        q: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        gate: &Buffer,
        part_m: &Buffer,
        part_l: &Buffer,
        part_o: &Buffer,
        out: &Buffer,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos0: usize,
        kv_end: usize,
        max_seq: usize,
        n_splits: usize,
        anc_mask: &[u32],
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gqa_q4_tree";
        let batch_size = anc_mask.len();
        if n_heads == 0
            || n_kv_heads == 0
            || head_dim != 256
            || batch_size == 0
            || batch_size > 16
            || kv_end < pos0
            || kv_end > max_seq
            || kv_end - pos0 > 16
            || n_splits == 0
            || !n_heads.is_multiple_of(n_kv_heads)
        {
            return Err(shape(kn, "invalid tree GQA parameters"));
        }
        let tree_kv_len = kv_end - pos0;
        let valid_bits = if tree_kv_len == 0 {
            0_u32
        } else {
            (1_u32 << tree_kv_len) - 1
        };
        let mut mask_words = [0_u32; 16];
        for (bi, (&mask, slot)) in anc_mask.iter().zip(mask_words.iter_mut()).enumerate() {
            if pos0 == 0 && (mask & valid_bits) == 0 {
                return Err(shape(
                    kn,
                    format!("tree query row {bi} has empty visible attention set"),
                ));
            }
            *slot = mask;
        }
        let q_need = batch_size
            .checked_mul(n_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .and_then(f32_bytes);
        let cache_need = n_kv_heads
            .checked_mul(max_seq)
            .and_then(|n| n.checked_mul(BONSAI_KV_Q4_ROW_BYTES));
        let pm_need = batch_size
            .checked_mul(n_heads)
            .and_then(|n| n.checked_mul(n_splits))
            .and_then(f32_bytes);
        let po_need = batch_size
            .checked_mul(n_heads)
            .and_then(|n| n.checked_mul(n_splits))
            .and_then(|n| n.checked_mul(head_dim))
            .and_then(f32_bytes);
        check_bytes(kn, "q", q_need, q.bytes())?;
        check_bytes(kn, "k_cache", cache_need, k_cache.bytes())?;
        check_bytes(kn, "v_cache", cache_need, v_cache.bytes())?;
        check_bytes(kn, "gate", q_need, gate.bytes())?;
        check_bytes(kn, "part_m", pm_need, part_m.bytes())?;
        check_bytes(kn, "part_l", pm_need, part_l.bytes())?;
        check_bytes(kn, "part_o", po_need, part_o.bytes())?;
        check_bytes(kn, "out", q_need, out.bytes())?;

        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let mut words = Vec::with_capacity(28);
        words.extend_from_slice(&[
            u32_of(n_heads)?,
            u32_of(n_kv_heads)?,
            u32_of(head_dim)?,
            u32_of(pos0)?,
            u32_of(max_seq)?,
            u32_of(n_splits)?,
            u32_of(batch_size)?,
            u32_of(kv_end)?,
            scale.to_bits(),
            0,
            0,
            0,
        ]);
        words.extend_from_slice(&mask_words);
        let split_params = pack_u32s(&words);
        let group = n_heads / n_kv_heads;
        let npairs = batch_size.checked_mul(group).ok_or(Refusal::Size)?;
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(GQA_Q4_TREE)?,
            grid: [
                u32_of(n_kv_heads)?,
                u32_of(npairs.div_ceil(16))?,
                u32_of(n_splits)?,
            ],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(q),
                Arg::Buffer(k_cache),
                Arg::Buffer(v_cache),
                Arg::Buffer(part_m),
                Arg::Buffer(part_l),
                Arg::Buffer(part_o),
                Arg::Bytes(&split_params),
            ],
            threadgroup_mem: &[],
        })?;
        let combine_params = pack_u32s(&[
            u32_of(n_heads)?,
            u32_of(head_dim)?,
            u32_of(n_splits)?,
            u32_of(batch_size)?,
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(GQA_COMBINE_GATE_B)?,
            grid: [u32_of(n_heads)?, u32_of(batch_size)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(part_m),
                Arg::Buffer(part_l),
                Arg::Buffer(part_o),
                Arg::Buffer(gate),
                Arg::Buffer(out),
                Arg::Bytes(&combine_params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode overlap-safe in-place `Q4_0` K+V winning-path compaction, copying
    /// slot `pos0 + win_nodes[k]` down to `pos0 + k` for `k = 1..win_nodes.len()`.
    ///
    /// # Errors
    ///
    /// `Shape` on invalid winning path, bounds overflow, or undersized KV buffers;
    /// `Metal` on encode failure.
    pub fn encode_kv_compact_q4(
        &self,
        batch: &mut CommandBatch<'_>,
        k_cache: &Buffer,
        v_cache: &Buffer,
        n_kv_heads: usize,
        row_bytes: usize,
        pos0: usize,
        max_seq: usize,
        win_nodes: &[usize],
    ) -> Result<(), Refusal> {
        let kn = "bonsai_kv_compact_q4";
        let (win_words, max_node) = Self::validate_win_nodes(kn, win_nodes)?;
        let path_len = win_nodes.len();
        let end_slot = pos0.checked_add(max_node).ok_or(Refusal::Size)?;
        if n_kv_heads == 0 || row_bytes != BONSAI_KV_Q4_ROW_BYTES || end_slot >= max_seq {
            return Err(shape(
                kn,
                "invalid KV compaction bounds (requires 144-byte Q4_0 rows)",
            ));
        }
        let cache_need = n_kv_heads
            .checked_mul(max_seq)
            .and_then(|n| n.checked_mul(row_bytes));
        check_bytes(kn, "k_cache", cache_need, k_cache.bytes())?;
        check_bytes(kn, "v_cache", cache_need, v_cache.bytes())?;
        if path_len <= 1 || win_nodes.iter().enumerate().all(|(k, &node)| node == k) {
            return Ok(());
        }
        let mut words = Vec::with_capacity(24);
        words.extend_from_slice(&[
            u32_of(n_kv_heads)?,
            u32_of(row_bytes)?,
            u32_of(pos0)?,
            u32_of(max_seq)?,
            u32_of(path_len)?,
            0,
            0,
            0,
        ]);
        words.extend_from_slice(&win_words);
        let params = pack_u32s(&words);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(KV_COMPACT_Q4)?,
            grid: [u32_of(n_kv_heads)?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(k_cache),
                Arg::Buffer(v_cache),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode indexed `f32` row gather `dst[ri, :] = src[src_idx[ri], :]` (`src_idx.len() <= 16`).
    ///
    /// # Errors
    ///
    /// `Shape` on out-of-range source indices or undersized buffers; `Metal` on encode failure.
    pub fn encode_gather_rows_f32(
        &self,
        batch: &mut CommandBatch<'_>,
        dst: &Buffer,
        src: &Buffer,
        row_len: usize,
        max_src_rows: usize,
        src_idx: &[usize],
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gather_rows_f32";
        if core::ptr::eq(dst, src) {
            return Err(shape(kn, "dst and src buffers must not alias"));
        }
        let n_rows = src_idx.len();
        if row_len == 0 || n_rows == 0 || n_rows > 16 || max_src_rows == 0 {
            return Err(shape(kn, "invalid gather row parameters"));
        }
        let mut idx_words = [0_u32; 16];
        for (ri, (&si, slot)) in src_idx.iter().zip(idx_words.iter_mut()).enumerate() {
            if si >= max_src_rows {
                return Err(shape(
                    kn,
                    format!("gather src_idx[{ri}]={si} >= max_src_rows={max_src_rows}"),
                ));
            }
            *slot = u32_of(si)?;
        }
        check_bytes(
            kn,
            "dst",
            n_rows.checked_mul(row_len).and_then(f32_bytes),
            dst.bytes(),
        )?;
        check_bytes(
            kn,
            "src",
            max_src_rows.checked_mul(row_len).and_then(f32_bytes),
            src.bytes(),
        )?;
        let mut words = Vec::with_capacity(20);
        words.extend_from_slice(&[u32_of(row_len)?, u32_of(n_rows)?, u32_of(max_src_rows)?, 0]);
        words.extend_from_slice(&idx_words);
        let params = pack_u32s(&words);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(GATHER_ROWS_F32)?,
            grid: [u32_of(row_len.div_ceil(256))?, u32_of(n_rows)?, 1],
            block: [256, 1, 1],
            args: &[Arg::Buffer(dst), Arg::Buffer(src), Arg::Bytes(&params)],
            threadgroup_mem: &[],
        })
    }

    /// Encode Stage-1 + Stage-2 batched tree child selector for up to 4 concurrent
    /// `blk.64` parents (`children[bi] = (child1, Option<child2>)`).
    ///
    /// - When `sampled == false`: writes distinct top-1 into `tok_ids[child1]` and top-2
    ///   into `tok_ids[child2]`.
    /// - When `sampled == true`: builds exact 24-bit integer CDF `Q^(1)` at `out_prob[child1 * k..]`
    ///   and draws `t1`, then builds exact without-replacement 24-bit integer CDF `Q^(2)(. | t1)`
    ///   at `out_prob[child2 * k..]` and draws `t2 != t1` (or writes all-zero sentinel when no
    ///   remaining positive support exists).
    ///
    /// # Errors
    ///
    /// `Shape` on invalid child slots, duplicate destinations, temperature, or undersized buffers;
    /// `Metal` on encode failure.
    #[allow(
        clippy::too_many_lines,
        reason = "validates distinct child slots, buffer lengths, and encodes stage-1 + stage-2 tree select"
    )]
    pub fn encode_draft_tree_select_b(
        &self,
        batch: &mut CommandBatch<'_>,
        logits: &Buffer,
        cand_val: &Buffer,
        cand_idx: &Buffer,
        id_map: &Buffer,
        out_prob: &Buffer,
        out_id: &Buffer,
        tok_ids: &Buffer,
        vocab: usize,
        k: usize,
        children: &[(usize, Option<usize>)],
        base_pos: usize,
        seed: u64,
        sampled: bool,
        q_temp: f32,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_draft_tree_select_b";
        let batch_size = children.len();
        if vocab == 0
            || batch_size == 0
            || batch_size > 4
            || k == 0
            || k > 64
            || k > vocab
            || (sampled && (!q_temp.is_finite() || q_temp <= 0.0))
        {
            return Err(shape(
                kn,
                "invalid vocab, batch (1..=4), k (1..=64), or q_temp",
            ));
        }
        let mut child1_words = [u32::MAX; 4];
        let mut child2_words = [u32::MAX; 4];
        let mut seen_mask = 0_u32;
        let mut max_child = 0_usize;
        let mut any_second = false;
        for (bi, (&(c1, c2), (slot1, slot2))) in children
            .iter()
            .zip(child1_words.iter_mut().zip(child2_words.iter_mut()))
            .enumerate()
        {
            if c1 == 0 || c1 >= 16 {
                return Err(shape(kn, format!("child1[{bi}]={c1} must be in 1..16")));
            }
            if (seen_mask & (1_u32 << c1)) != 0 {
                return Err(shape(kn, format!("duplicate child target slot {c1}")));
            }
            seen_mask |= 1_u32 << c1;
            max_child = max_child.max(c1);
            *slot1 = u32_of(c1)?;
            if let Some(c2_id) = c2 {
                if c2_id == 0 || c2_id >= 16 {
                    return Err(shape(kn, format!("child2[{bi}]={c2_id} must be in 1..16")));
                }
                if (seen_mask & (1_u32 << c2_id)) != 0 {
                    return Err(shape(kn, format!("duplicate child target slot {c2_id}")));
                }
                seen_mask |= 1_u32 << c2_id;
                max_child = max_child.max(c2_id);
                *slot2 = u32_of(c2_id)?;
                any_second = true;
            }
        }
        if !sampled && any_second && k < 2 {
            return Err(shape(kn, "greedy dual-child selection requires k >= 2"));
        }

        let n_blocks = vocab.div_ceil(TOPK_STAGE1_ELEMS);
        let n_cand = n_blocks.checked_mul(k).ok_or(Refusal::Size)?;
        if n_cand > 4096 {
            return Err(shape(kn, "stage-2 candidate count exceeds 4096"));
        }
        check_bytes(
            kn,
            "logits",
            batch_size.checked_mul(vocab).and_then(f32_bytes),
            logits.bytes(),
        )?;
        let cand_need = batch_size.checked_mul(n_cand).and_then(f32_bytes);
        check_bytes(kn, "cand_val", cand_need, cand_val.bytes())?;
        check_bytes(kn, "cand_idx", cand_need, cand_idx.bytes())?;
        check_bytes(kn, "id_map", f32_bytes(vocab), id_map.bytes())?;
        check_bytes(
            kn,
            "tok_ids",
            (max_child + 1).checked_mul(4),
            tok_ids.bytes(),
        )?;
        if sampled {
            let out_need = (max_child + 1).checked_mul(k).and_then(f32_bytes);
            check_bytes(kn, "out_prob", out_need, out_prob.bytes())?;
            check_bytes(kn, "out_id", out_need, out_id.bytes())?;
        }

        let p1 = pack_u32s(&[
            u32_of(vocab)?,
            u32_of(batch_size)?,
            u32_of(k)?,
            u32_of(n_blocks)?,
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(TOP_K_STAGE1)?,
            grid: [u32_of(n_blocks)?, u32_of(batch_size)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(logits),
                Arg::Buffer(cand_val),
                Arg::Buffer(cand_idx),
                Arg::Bytes(&p1),
            ],
            threadgroup_mem: &[],
        })?;

        let temp_bits = if sampled {
            q_temp.to_bits()
        } else {
            1.0_f32.to_bits()
        };
        let mut words = Vec::with_capacity(20);
        words.extend_from_slice(&[
            u32_of(n_cand)?,
            u32_of(k)?,
            u32_of(vocab)?,
            u32_of(batch_size)?,
            u32_of(base_pos)?,
            seed as u32,
            (seed >> 32) as u32,
            u32::from(sampled),
            temp_bits,
            0,
            0,
            0,
        ]);
        words.extend_from_slice(&child1_words);
        words.extend_from_slice(&child2_words);
        let p2 = pack_u32s(&words);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(DRAFT_TREE_SELECT_B)?,
            grid: [1, u32_of(batch_size)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(cand_val),
                Arg::Buffer(cand_idx),
                Arg::Buffer(id_map),
                Arg::Buffer(out_prob),
                Arg::Buffer(out_id),
                Arg::Buffer(tok_ids),
                Arg::Bytes(&p2),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode hot-swap LoRA projection addition `y[b, o] += scale * sum_r B[o, r] * (sum_k A[r, k] * x[b, k])`
    /// in FP32 without touching read-only base weights.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal::Shape`] if dimensions, rank (`1..=64`), scale, or buffer lengths are invalid.
    pub fn encode_lora_add_f32(
        &self,
        batch: &mut CommandBatch<'_>,
        x: &Buffer,
        a_w: &Buffer,
        b_w: &Buffer,
        h_scratch: &Buffer,
        y: &Buffer,
        n_tokens: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        scale: f32,
    ) -> Result<(), Refusal> {
        let kn = "lora_add_f32";
        if n_tokens == 0
            || in_dim == 0
            || out_dim == 0
            || rank == 0
            || rank > crate::lora::MAX_LORA_RANK
            || !scale.is_finite()
        {
            return Err(shape(kn, "invalid batch, dims, rank, or scale"));
        }
        check_bytes(
            kn,
            "x",
            n_tokens.checked_mul(in_dim).and_then(f32_bytes),
            x.bytes(),
        )?;
        check_bytes(
            kn,
            "a_w",
            rank.checked_mul(in_dim).and_then(f32_bytes),
            a_w.bytes(),
        )?;
        check_bytes(
            kn,
            "b_w",
            out_dim.checked_mul(rank).and_then(f32_bytes),
            b_w.bytes(),
        )?;
        check_bytes(
            kn,
            "h_scratch",
            n_tokens.checked_mul(rank).and_then(f32_bytes),
            h_scratch.bytes(),
        )?;
        check_bytes(
            kn,
            "y",
            n_tokens.checked_mul(out_dim).and_then(f32_bytes),
            y.bytes(),
        )?;
        let params = pack_u32s(&[
            u32_of(n_tokens)?,
            u32_of(in_dim)?,
            u32_of(out_dim)?,
            u32_of(rank)?,
            scale.to_bits(),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(LORA_PROJECT_A_F32)?,
            grid: [u32_of(rank)?, u32_of(n_tokens)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(x),
                Arg::Buffer(a_w),
                Arg::Buffer(h_scratch),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })?;
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(LORA_PROJECT_B_ADD_F32)?,
            grid: [u32_of(out_dim.div_ceil(256))?, u32_of(n_tokens)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(h_scratch),
                Arg::Buffer(b_w),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode batched `Q2_K` (`84 B/256`) embedding lookup into `out[batch, hidden]`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension or buffer-length mismatch; `Metal` on encode failure.
    pub fn encode_embed_q2_k_b(
        &self,
        batch: &mut CommandBatch<'_>,
        w_q2k: &Buffer,
        out: &Buffer,
        tok_ids: &[u32],
        vocab: usize,
        hidden: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_embed_q2_k_b";
        let bs = tok_ids.len();
        if bs == 0
            || bs > MAX_METAL_BATCH
            || vocab == 0
            || hidden == 0
            || !hidden.is_multiple_of(QK_K)
        {
            return Err(shape(
                kn,
                "batch in 1..=32, vocab > 0, hidden positive multiple of 256",
            ));
        }
        let nb = hidden / QK_K;
        let row_bytes = nb.checked_mul(Q2_K_BLOCK_BYTES).ok_or(Refusal::Size)?;
        check_bytes(kn, "w_q2k", vocab.checked_mul(row_bytes), w_q2k.bytes())?;
        check_bytes(
            kn,
            "out",
            bs.checked_mul(hidden).and_then(f32_bytes),
            out.bytes(),
        )?;
        let mut words = [0_u32; 4 + MAX_METAL_BATCH];
        words[0] = u32_of(vocab)?;
        words[1] = u32_of(hidden)?;
        words[2] = u32_of(row_bytes)?;
        words[3] = u32_of(bs)?;
        for (i, &t) in tok_ids.iter().enumerate() {
            if let Some(slot) = words.get_mut(4 + i) {
                *slot = t;
            }
        }
        let params = pack_u32s(&words);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(EMBED_Q2_K_B)?,
            grid: [u32_of(nb)?, u32_of(bs)?, 1],
            block: [256, 1, 1],
            args: &[Arg::Buffer(w_q2k), Arg::Buffer(out), Arg::Bytes(&params)],
            threadgroup_mem: &[],
        })
    }

    /// Encode batched `Q3_K` (`110 B/256`) GEMV (`batch >= 1`).
    ///
    /// # Errors
    ///
    /// `Shape` on dimension or buffer-length mismatch; `Metal` on encode failure.
    pub fn encode_q3_k_gemv_b(
        &self,
        batch: &mut CommandBatch<'_>,
        w_q3k: &Buffer,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
        k: usize,
        bs: usize,
    ) -> Result<(), Refusal> {
        let kn = "q3_k_gemv_b";
        if rows == 0 || k == 0 || !k.is_multiple_of(QK_K) || bs == 0 {
            return Err(shape(kn, "rows > 0, k positive multiple of 256, batch > 0"));
        }
        let nb = k / QK_K;
        let row_bytes = nb.checked_mul(Q3_K_BLOCK_BYTES).ok_or(Refusal::Size)?;
        check_bytes(kn, "w_q3k", rows.checked_mul(row_bytes), w_q3k.bytes())?;
        check_bytes(kn, "x", bs.checked_mul(k).and_then(f32_bytes), x.bytes())?;
        check_bytes(kn, "y", bs.checked_mul(rows).and_then(f32_bytes), y.bytes())?;
        let params = pack_u32s(&[
            u32_of(rows)?,
            u32_of(k)?,
            u32_of(row_bytes)?,
            u32_of(nb)?,
            u32_of(bs)?,
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(Q3_K_GEMV_B)?,
            grid: [u32_of(rows.div_ceil(4))?, u32_of(bs)?, 1],
            block: [128, 1, 1],
            args: &[
                Arg::Buffer(w_q3k),
                Arg::Buffer(x),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode `TQ1_0` (`54 B/256`) FP32 simdgroup GEMV for `bs >= 1`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension or buffer-length mismatch; `Metal` on encode failure.
    pub fn encode_tq1_0_gemv_b(
        &self,
        batch: &mut CommandBatch<'_>,
        w_tq1: &Buffer,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
        k: usize,
        bs: usize,
    ) -> Result<(), Refusal> {
        let kn = "tq1_0_gemv_b";
        if rows == 0 || k == 0 || !k.is_multiple_of(QK_K) || bs == 0 {
            return Err(shape(kn, "rows > 0, k positive multiple of 256, batch > 0"));
        }
        let nb = k / QK_K;
        let row_bytes = nb.checked_mul(TQ1_0_BLOCK_BYTES).ok_or(Refusal::Size)?;
        check_bytes(kn, "w_tq1", rows.checked_mul(row_bytes), w_tq1.bytes())?;
        check_bytes(kn, "x", bs.checked_mul(k).and_then(f32_bytes), x.bytes())?;
        check_bytes(kn, "y", bs.checked_mul(rows).and_then(f32_bytes), y.bytes())?;
        let params = pack_u32s(&[
            u32_of(rows)?,
            u32_of(k)?,
            u32_of(row_bytes)?,
            u32_of(nb)?,
            u32_of(bs)?,
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(TQ1_0_GEMV_B)?,
            grid: [u32_of(rows.div_ceil(8))?, u32_of(bs)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(w_tq1),
                Arg::Buffer(x),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode `TQ1_0` linear projection: Metal 4 MPP `tq1_0_gemm_mpp32` for
    /// `bs >= 2` when compiled on Apple M5/M6+, else exact FP32 `tq1_0_gemv_b`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension or buffer-length mismatch; `Metal` on encode failure.
    pub fn encode_tq1_0_gemm_b(
        &self,
        batch: &mut CommandBatch<'_>,
        w_tq1: &Buffer,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
        k: usize,
        bs: usize,
    ) -> Result<(), Refusal> {
        if bs >= 2
            && let Some(pipe) = self.mpp.as_ref().and_then(|m| m.tq1_gemm_mpp32.as_ref())
        {
            let kn = "tq1_0_gemm_mpp32";
            if rows == 0 || k == 0 || !k.is_multiple_of(QK_K) {
                return Err(shape(kn, "rows > 0 and k positive multiple of 256"));
            }
            let nb = k / QK_K;
            let row_bytes = nb.checked_mul(TQ1_0_BLOCK_BYTES).ok_or(Refusal::Size)?;
            check_bytes(kn, "w_tq1", rows.checked_mul(row_bytes), w_tq1.bytes())?;
            check_bytes(kn, "x", bs.checked_mul(k).and_then(f32_bytes), x.bytes())?;
            check_bytes(kn, "y", bs.checked_mul(rows).and_then(f32_bytes), y.bytes())?;
            let params = pack_u32s(&[
                u32_of(rows)?,
                u32_of(k)?,
                u32_of(row_bytes)?,
                u32_of(nb)?,
                u32_of(bs)?,
            ]);
            return batch.dispatch(&RawDispatch {
                pipeline: pipe,
                grid: [u32_of(rows.div_ceil(64))?, 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(w_tq1),
                    Arg::Buffer(x),
                    Arg::Buffer(y),
                    Arg::Bytes(&params),
                ],
                threadgroup_mem: &[],
            });
        }
        self.encode_tq1_0_gemv_b(batch, w_tq1, x, y, rows, k, bs)
    }

    /// Encode fused native-`F16` `ssm_alpha`/`ssm_beta` GEMV + GDN decay/beta gates.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension or buffer-length mismatch; `Metal` on encode failure.
    pub fn encode_gdn_alpha_beta_decay_f16_b(
        &self,
        batch: &mut CommandBatch<'_>,
        ssm_alpha_f16: &Buffer,
        ssm_beta_f16: &Buffer,
        norm_x: &Buffer,
        ssm_a: &Buffer,
        dt_bias: &Buffer,
        decay_out: &Buffer,
        beta_out: &Buffer,
        nv: usize,
        hidden: usize,
        bs: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gdn_alpha_beta_decay_f16";
        if nv == 0 || hidden == 0 || bs == 0 {
            return Err(shape(kn, "nv, hidden, and batch must be non-zero"));
        }
        let w_bytes = nv.checked_mul(hidden).and_then(|v| v.checked_mul(2));
        check_bytes(kn, "ssm_alpha_f16", w_bytes, ssm_alpha_f16.bytes())?;
        check_bytes(kn, "ssm_beta_f16", w_bytes, ssm_beta_f16.bytes())?;
        check_bytes(
            kn,
            "norm_x",
            bs.checked_mul(hidden).and_then(f32_bytes),
            norm_x.bytes(),
        )?;
        check_bytes(kn, "ssm_a", f32_bytes(nv), ssm_a.bytes())?;
        check_bytes(kn, "dt_bias", f32_bytes(nv), dt_bias.bytes())?;
        check_bytes(
            kn,
            "decay_out",
            bs.checked_mul(nv).and_then(f32_bytes),
            decay_out.bytes(),
        )?;
        check_bytes(
            kn,
            "beta_out",
            bs.checked_mul(nv).and_then(f32_bytes),
            beta_out.bytes(),
        )?;
        let params = pack_u32s(&[u32_of(nv)?, u32_of(hidden)?]);
        batch.dispatch(&RawDispatch {
            pipeline: self.pipe(GDN_ALPHA_BETA_DECAY_F16)?,
            grid: [u32_of(nv)?, u32_of(bs)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(ssm_alpha_f16),
                Arg::Buffer(ssm_beta_f16),
                Arg::Buffer(norm_x),
                Arg::Buffer(ssm_a),
                Arg::Buffer(dt_bias),
                Arg::Buffer(decay_out),
                Arg::Buffer(beta_out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::indexing_slicing,
        clippy::cast_precision_loss,
        reason = "live Metal 4 numerical parity tests against f64 CPU oracles"
    )]

    use super::*;
    use crate::gdn::ptq1::{
        dequantize_block_ptq1_0, f32_to_f16, fwht_1024_inplace, hadamard_forward, hadamard_inverse,
        ptq1_0_gemv_ref, q4_0_gemv_ref, quantize_block_ptq1_0,
    };
    use crate::gdn::reference::{
        GdnState, gated_q_split_norm_rope, gdn_conv_silu_step, gdn_decay_gate, gdn_norm_gate,
        gdn_qk_l2norm, gdn_recurrence_step, moe_route_topk_softmax, mtp_concat_norm, rmsnorm_row,
        sigmoid_f64, silu_f64,
    };

    fn upload_f32(dev: &Device, xs: &[f32]) -> Buffer {
        let mut bytes = Vec::with_capacity(xs.len() * 4);
        for &v in xs {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let buf = dev.buffer(bytes.len().max(4)).unwrap();
        buf.upload(&bytes).unwrap();
        buf
    }

    fn download_f32(buf: &Buffer, n: usize) -> Vec<f32> {
        let mut raw = vec![0_u8; n * 4];
        buf.download(&mut raw).unwrap();
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn download_u32(buf: &Buffer, n: usize) -> Vec<u32> {
        let mut raw = vec![0_u8; n * 4];
        buf.download(&mut raw).unwrap();
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut mx = 0.0_f32;
        for (&x, &y) in a.iter().zip(b) {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite value: {x} vs {y}"
            );
            let d = (x - y).abs();
            if d > mx {
                mx = d;
            }
        }
        mx
    }

    fn det_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let bits = ((s >> 40) as f32) / ((1_u32 << 24) as f32);
                bits * 2.0 - 1.0
            })
            .collect()
    }

    fn open_or_skip() -> Option<(Device, GdnMetalKernels)> {
        let required =
            std::env::var_os("SLIPSTONE_REQUIRE_METAL").is_some_and(|value| value == "1");
        let dev = match Device::open() {
            Ok(d) => d,
            Err(err) => {
                assert!(
                    !required,
                    "SLIPSTONE_REQUIRE_METAL=1 but no Metal device ({err})"
                );
                return None;
            }
        };
        let kernels = GdnMetalKernels::compile(&dev).unwrap();
        Some((dev, kernels))
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "oracle verification across all 6 Metal 4 GDN/MoE primitives"
    )]
    fn metal4_gdn_and_moe_primitives_match_f64_reference() {
        let Some((dev, k)) = open_or_skip() else {
            return;
        };

        // 1. gdn_conv_silu
        let channels = 64_usize;
        let keep = 3_usize;
        let qkv = det_vec(channels, 11);
        let mut hist_ref = det_vec(keep * channels, 12);
        let w = det_vec(channels * (keep + 1), 13);
        let out_ref = gdn_conv_silu_step(&qkv, &mut hist_ref, &w, keep + 1);

        let hist_init = det_vec(keep * channels, 12);
        let b_qkv = upload_f32(&dev, &qkv);
        let b_hist = upload_f32(&dev, &hist_init);
        let b_w = upload_f32(&dev, &w);
        let b_out = dev.buffer(channels * 4).unwrap();
        k.conv_silu(&dev, &b_qkv, &b_hist, &b_w, &b_out, channels, keep)
            .unwrap();
        assert!(max_abs_diff(&download_f32(&b_out, channels), &out_ref) < 2e-6);
        assert!(max_abs_diff(&download_f32(&b_hist, keep * channels), &hist_ref) < 1e-7);

        // 2. gdn_qk_l2norm
        let (nh, hd) = (4_usize, 128_usize);
        let xq = det_vec(nh * hd, 21);
        let xk = det_vec(nh * hd, 22);
        let (q_l2_ref, k_l2_ref) = gdn_qk_l2norm(&xq, &xk, nh, hd, 1e-6);
        let bxq = upload_f32(&dev, &xq);
        let bxk = upload_f32(&dev, &xk);
        let boq = dev.buffer(nh * hd * 4).unwrap();
        let bok = dev.buffer(nh * hd * 4).unwrap();
        let q_scale = 1.0_f32 / (hd as f32).sqrt();
        k.qk_l2norm(&dev, &bxq, &boq, nh, hd, 1e-6, q_scale)
            .unwrap();
        k.qk_l2norm(&dev, &bxk, &bok, nh, hd, 1e-6, 1.0).unwrap();
        assert!(max_abs_diff(&download_f32(&boq, nh * hd), &q_l2_ref) < 2e-6);
        assert!(max_abs_diff(&download_f32(&bok, nh * hd), &k_l2_ref) < 2e-6);

        // 3. gdn_step
        let (nk, nv, sd) = (2_usize, 6_usize, 64_usize);
        let mut st_ref = GdnState::zeros(nk, nv, sd, 4);
        st_ref.ssm_state = det_vec(nv * sd * sd, 31);
        let q = det_vec(nk * sd, 32);
        let kk = det_vec(nk * sd, 33);
        let vv = det_vec(nv * sd, 34);
        let decay: Vec<f32> = (0..nv).map(|i| 0.85 + 0.02 * (i as f32)).collect();
        let beta: Vec<f32> = (0..nv).map(|i| 0.25 + 0.05 * (i as f32)).collect();
        let b_st = upload_f32(&dev, &st_ref.ssm_state);
        let y_ref = gdn_recurrence_step(
            &mut st_ref.ssm_state,
            &q,
            &kk,
            &vv,
            &decay,
            &beta,
            nk,
            nv,
            sd,
        );
        let b_q = upload_f32(&dev, &q);
        let b_k = upload_f32(&dev, &kk);
        let b_v = upload_f32(&dev, &vv);
        let b_dec = upload_f32(&dev, &decay);
        let b_beta = upload_f32(&dev, &beta);
        let b_y = dev.buffer(nv * sd * 4).unwrap();
        k.gdn_step(
            &dev, &b_st, &b_q, &b_k, &b_v, &b_dec, &b_beta, &b_y, nk, nv, sd,
        )
        .unwrap();
        assert!(max_abs_diff(&download_f32(&b_y, nv * sd), &y_ref) < 5e-5);
        assert!(max_abs_diff(&download_f32(&b_st, nv * sd * sd), &st_ref.ssm_state) < 5e-5);

        // 4. gdn_norm_gate
        let z = det_vec(nv * sd, 41);
        let nw = det_vec(sd, 42);
        let ng_ref = gdn_norm_gate(&y_ref, &z, &nw, nv, sd, 1e-6);
        let b_z = upload_f32(&dev, &z);
        let b_nw = upload_f32(&dev, &nw);
        let b_ng = dev.buffer(nv * sd * 4).unwrap();
        k.norm_gate(&dev, &b_y, &b_z, &b_nw, &b_ng, nv, sd, 1e-6)
            .unwrap();
        assert!(max_abs_diff(&download_f32(&b_ng, nv * sd), &ng_ref) < 5e-5);

        // 5. gated_q_split_norm_rope
        let (qh, qd, rd) = (4_usize, 128_usize, 64_usize);
        let qf = det_vec(qh * 2 * qd, 51);
        let qnw = det_vec(qd, 52);
        let (qo_ref, g_ref) =
            gated_q_split_norm_rope(&qf, &qnw, qh, qd, rd, 17, 10_000_000.0, 1e-6);
        let b_qf = upload_f32(&dev, &qf);
        let b_qnw = upload_f32(&dev, &qnw);
        let b_qo = dev.buffer(qh * qd * 4).unwrap();
        let b_go = dev.buffer(qh * qd * 4).unwrap();
        k.gated_q_split_norm_rope(
            &dev,
            &b_qf,
            &b_qnw,
            &b_qo,
            &b_go,
            qh,
            qd,
            rd,
            17,
            10_000_000.0,
            1e-6,
        )
        .unwrap();
        assert!(max_abs_diff(&download_f32(&b_qo, qh * qd), &qo_ref) < 5e-5);
        assert!(max_abs_diff(&download_f32(&b_go, qh * qd), &g_ref) < 1e-7);

        // 6. moe_router_topk_softmax
        let logits = det_vec(32, 61);
        let (ids_ref, w_ref) = moe_route_topk_softmax(&logits, 4);
        let b_log = upload_f32(&dev, &logits);
        let b_ids = dev.buffer(4 * 4).unwrap();
        let b_rw = dev.buffer(4 * 4).unwrap();
        k.moe_router_topk_softmax(&dev, &b_log, &b_ids, &b_rw, 1, 32, 4)
            .unwrap();
        assert_eq!(download_u32(&b_ids, 4), ids_ref);
        assert!(max_abs_diff(&download_f32(&b_rw, 4), &w_ref) < 2e-6);
    }

    #[test]
    fn metal4_ptq1_0_q4_0_fwht_rmsnorm_and_swiglu_match_f64_oracles() {
        let Some((dev, k)) = open_or_skip() else {
            return;
        };

        // 1. PTQ1_0 ternary GEMV: test both even nb (1024) and odd nb (384)
        //    with non-multiple-of-16 rows (131) to exercise all tail guards.
        for (rows, dim, seed) in [(131_usize, 1024_usize, 101_u64), (37, 384, 109)] {
            let nb = dim / QK_PTQ1_0;
            let mut raw_w = Vec::with_capacity(rows * nb * PTQ1_0_BLOCK_BYTES);
            let src_w = det_vec(rows * dim, seed);
            for chunk in src_w.as_chunks::<QK_PTQ1_0>().0 {
                raw_w.extend_from_slice(&quantize_block_ptq1_0(chunk));
            }
            let x = det_vec(dim, seed + 1);
            let y_ref = ptq1_0_gemv_ref(&raw_w, rows, dim, &x).unwrap();

            let b_w = dev.buffer(raw_w.len()).unwrap();
            b_w.upload(&raw_w).unwrap();
            let b_x = upload_f32(&dev, &x);
            let b_y = dev.buffer(rows * 4).unwrap();
            k.ptq1_0_gemv(&dev, &b_w, &b_x, &b_y, rows, dim).unwrap();
            let y_got = download_f32(&b_y, rows);
            let err = max_abs_diff(&y_got, &y_ref);
            assert!(
                err < 1e-4,
                "ptq1_0_gemv ({rows}x{dim}) max abs diff {err} >= 1e-4"
            );
        }

        // 2. Q4_0 MTP GEMV.
        let (q_rows, q_dim) = (67_usize, 512_usize);
        let q_nb = q_dim / QK4_0;
        let mut raw_q4 = Vec::with_capacity(q_rows * q_nb * Q4_0_BLOCK_BYTES);
        let mut rng = 201_u64;
        for _ in 0..(q_rows * q_nb) {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let scale = 0.05 + (((rng >> 48) as f32) / 65536.0) * 0.25;
            raw_q4.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
            for _ in 0..16 {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                raw_q4.push((rng >> 56) as u8);
            }
        }
        let qx = det_vec(q_dim, 202);
        let qy_ref = q4_0_gemv_ref(&raw_q4, q_rows, q_dim, &qx).unwrap();
        let b_qw = dev.buffer(raw_q4.len()).unwrap();
        b_qw.upload(&raw_q4).unwrap();
        let b_qx = upload_f32(&dev, &qx);
        let b_qy = dev.buffer(q_rows * 4).unwrap();
        k.q4_0_gemv(&dev, &b_qw, &b_qx, &b_qy, q_rows, q_dim)
            .unwrap();
        let q_err = max_abs_diff(&download_f32(&b_qy, q_rows), &qy_ref);
        assert!(q_err < 1e-4, "q4_0_gemv max abs diff {q_err} >= 1e-4");

        // 3. FWHT_1024 plain, forward+signs+gdn_v_perm, and inverse+signs.
        let n = 4096_usize; // 4 blocks of 1024 = 128 * 8 * 4
        let fx = det_vec(n, 301);
        let signs: Vec<f32> = det_vec(n, 302)
            .into_iter()
            .map(|v| if v >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        let mut plain_ref = fx.clone();
        fwht_1024_inplace(&mut plain_ref).unwrap();
        let fwd_perm_ref = hadamard_forward(&fx, &signs, Some((128, 8, 4))).unwrap();
        let inv_ref = hadamard_inverse(&fx, &signs).unwrap();

        let b_fx = upload_f32(&dev, &fx);
        let b_signs = upload_f32(&dev, &signs);
        let b_fout = dev.buffer(n * 4).unwrap();

        k.fwht_1024_hadamard(&dev, &b_fx, None, &b_fout, n, false, None)
            .unwrap();
        assert!(max_abs_diff(&download_f32(&b_fout, n), &plain_ref) < 2e-6);

        k.fwht_1024_hadamard(
            &dev,
            &b_fx,
            Some(&b_signs),
            &b_fout,
            n,
            false,
            Some((128, 8, 4)),
        )
        .unwrap();
        assert!(max_abs_diff(&download_f32(&b_fout, n), &fwd_perm_ref) < 2e-6);

        k.fwht_1024_hadamard(&dev, &b_fx, Some(&b_signs), &b_fout, n, true, None)
            .unwrap();
        assert!(max_abs_diff(&download_f32(&b_fout, n), &inv_ref) < 2e-6);

        // 4. RMSNorm + SwiGLU.
        let rdim = 512_usize;
        let rx = det_vec(rdim, 401);
        let rw = det_vec(rdim, 402);
        let r_ref = rmsnorm_row(&rx, &rw, 1e-6);
        let b_rx = upload_f32(&dev, &rx);
        let b_rw = upload_f32(&dev, &rw);
        let b_ro = dev.buffer(rdim * 4).unwrap();
        k.rmsnorm(&dev, &b_rx, &b_rw, &b_ro, 1, rdim, 1e-6).unwrap();
        assert!(max_abs_diff(&download_f32(&b_ro, rdim), &r_ref) < 2e-6);

        let sg_ref: Vec<f32> = rx
            .iter()
            .zip(&rw)
            .map(|(&g, &u)| (silu_f64(f64::from(g)) * f64::from(u)) as f32)
            .collect();
        k.swiglu(&dev, &b_rx, &b_rw, &b_ro, rdim).unwrap();
        assert!(max_abs_diff(&download_f32(&b_ro, rdim), &sg_ref) < 2e-6);
    }

    #[test]
    fn metal4_ptq1_0_gemv_bonsai_shape_throughput() {
        let Some((dev, k)) = open_or_skip() else {
            return;
        };
        // Real Bonsai 2.5 projection shapes: attention [5120, 5120] (5.5 MiB)
        // and FFN up/gate [17408, 5120] (18.6 MiB).
        for (rows, dim) in [(5120_usize, 5120_usize), (17408_usize, 5120_usize)] {
            let nb = dim / QK_PTQ1_0;
            let row_bytes = nb * PTQ1_0_BLOCK_BYTES;
            let total_bytes = rows * row_bytes;
            let mut raw_w = vec![0_u8; total_bytes];
            let mut st = 0x9E37_79B9_u32;
            for blk in raw_w.as_chunks_mut::<PTQ1_0_BLOCK_BYTES>().0 {
                for byte in &mut blk[..26] {
                    st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *byte = (st >> 24) as u8;
                }
                blk[26] = 0x00;
                blk[27] = 0x3C;
            }
            let x = vec![0.01_f32; dim];
            let b_w = dev.buffer(total_bytes).unwrap();
            b_w.upload(&raw_w).unwrap();
            let b_x = upload_f32(&dev, &x);
            let b_y = dev.buffer(rows * 4).unwrap();
            k.ptq1_0_gemv(&dev, &b_w, &b_x, &b_y, rows, dim).unwrap();
            let mut best_s = f64::INFINITY;
            for _ in 0..10 {
                let gpu_s = k.ptq1_0_gemv(&dev, &b_w, &b_x, &b_y, rows, dim).unwrap();
                if gpu_s > 0.0 && gpu_s < best_s {
                    best_s = gpu_s;
                }
            }
            let y = download_f32(&b_y, rows);
            assert!(y.iter().all(|v| v.is_finite()));
            let gbps = (total_bytes as f64 / 1e9) / best_s;
            eprintln!(
                "Metal 4 PTQ1_0 [{rows}x{dim}] ({:.2} MiB): best {:.3} ms ({gbps:.1} GB/s effective weight read)",
                total_bytes as f64 / (1024.0 * 1024.0),
                best_s * 1e3
            );
        }
    }

    #[test]
    #[ignore = "throughput microbenchmark; run explicitly with --ignored"]
    fn metal4_batched_ptq1_and_q4_throughput() {
        const REPS: usize = 32;
        let Some((dev, k)) = open_or_skip() else {
            return;
        };
        let (rows, dim) = (17408_usize, 5120_usize);
        let total_bytes = rows * (dim / QK_PTQ1_0) * PTQ1_0_BLOCK_BYTES;
        let mut raw_w = vec![0_u8; total_bytes];
        let mut st = 0x51A7_1234_u32;
        for blk in raw_w.as_chunks_mut::<PTQ1_0_BLOCK_BYTES>().0 {
            for byte in &mut blk[..26] {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *byte = (st >> 24) as u8;
            }
            blk[26] = 0x00;
            blk[27] = 0x3C;
        }
        let (b_wg, b_wu) = (
            dev.buffer(total_bytes).unwrap(),
            dev.buffer(total_bytes).unwrap(),
        );
        b_wg.upload(&raw_w).unwrap();
        b_wu.upload(&raw_w).unwrap();
        let b_x32 = upload_f32(&dev, &vec![0.01_f32; 32 * dim]);
        let b_y32 = dev.buffer(32 * rows * 4).unwrap();
        for _ in 0..4 {
            let mut batch = dev.batch().unwrap();
            for _ in 0..8 {
                k.encode_ptq1_0_gemm_b(&mut batch, &b_wg, &b_x32, &b_y32, rows, dim, 8)
                    .unwrap();
            }
            batch.finish().unwrap();
        }
        eprintln!("Metal 4 MPP active: {}", k.has_mpp());
        for bs in [1_usize, 4, 6, 8, 16, 32] {
            let mut best_ms = f64::INFINITY;
            let mut best_sg_ms = f64::INFINITY;
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                let mut batch = dev.batch().unwrap();
                for _ in 0..REPS {
                    k.encode_ptq1_0_gemm_b(&mut batch, &b_wg, &b_x32, &b_y32, rows, dim, bs)
                        .unwrap();
                }
                batch.finish().unwrap();
                best_ms = best_ms.min(t0.elapsed().as_secs_f64() * 1e3 / REPS as f64);

                let t1 = std::time::Instant::now();
                let mut batch = dev.batch().unwrap();
                for _ in 0..REPS {
                    k.encode_ptq1_0_gemm_swiglu_b(
                        &mut batch, &b_wg, &b_wu, &b_x32, &b_y32, rows, dim, bs,
                    )
                    .unwrap();
                }
                batch.finish().unwrap();
                best_sg_ms = best_sg_ms.min(t1.elapsed().as_secs_f64() * 1e3 / REPS as f64);
            }
            eprintln!(
                "Metal PTQ1_0 [{rows}x{dim}] B={bs:2}: gemm {best_ms:.3} ms ({:.1} GB/s), swiglu {best_sg_ms:.3} ms ({:.1} GB/s)",
                (total_bytes as f64 / 1e9) / (best_ms / 1e3),
                (2.0 * total_bytes as f64 / 1e9) / (best_sg_ms / 1e3),
            );
        }

        let q4_bytes = rows * (dim / QK4_0) * Q4_0_BLOCK_BYTES;
        let mut raw_q4 = vec![0_u8; q4_bytes];
        for blk in raw_q4.as_chunks_mut::<Q4_0_BLOCK_BYTES>().0 {
            blk[0] = 0x00;
            blk[1] = 0x3C;
            for byte in &mut blk[2..] {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *byte = (st >> 24) as u8;
            }
        }
        let (b_q4g, b_q4u) = (dev.buffer(q4_bytes).unwrap(), dev.buffer(q4_bytes).unwrap());
        b_q4g.upload(&raw_q4).unwrap();
        b_q4u.upload(&raw_q4).unwrap();
        let (mut best_q4, mut best_q4_sg) = (f64::INFINITY, f64::INFINITY);
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let mut batch = dev.batch().unwrap();
            for _ in 0..REPS {
                k.encode_q4_0_gemv(&mut batch, &b_q4g, &b_x32, &b_y32, rows, dim)
                    .unwrap();
            }
            batch.finish().unwrap();
            best_q4 = best_q4.min(t0.elapsed().as_secs_f64() * 1e3 / REPS as f64);

            let t1 = std::time::Instant::now();
            let mut batch = dev.batch().unwrap();
            for _ in 0..REPS {
                k.encode_q4_0_gemv_swiglu(&mut batch, &b_q4g, &b_q4u, &b_x32, &b_y32, rows, dim)
                    .unwrap();
            }
            batch.finish().unwrap();
            best_q4_sg = best_q4_sg.min(t1.elapsed().as_secs_f64() * 1e3 / REPS as f64);
        }
        eprintln!(
            "Metal Q4_0   [{rows}x{dim}] B= 1: gemv {best_q4:.3} ms ({:.1} GB/s), swiglu {best_q4_sg:.3} ms ({:.1} GB/s)",
            (q4_bytes as f64 / 1e9) / (best_q4 / 1e3),
            (2.0 * q4_bytes as f64 / 1e9) / (best_q4_sg / 1e3),
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "oracle verification across all 10 Bonsai 2.5 full-layer Metal 4 kernels"
    )]
    fn metal4_bonsai_full_layer_primitives_match_f64_oracles() {
        let Some((dev, k)) = open_or_skip() else {
            return;
        };

        // 1. bonsai_embed_ptq1_fwht_inv
        let vocab = 16_usize;
        let hid = 2048_usize;
        let tok_id = 11_u32;
        let src_emb = det_vec(vocab * hid, 501);
        let mut raw_emb = Vec::with_capacity(vocab * (hid / QK_PTQ1_0) * PTQ1_0_BLOCK_BYTES);
        for chunk in src_emb.as_chunks::<QK_PTQ1_0>().0 {
            raw_emb.extend_from_slice(&quantize_block_ptq1_0(chunk));
        }
        let signs: Vec<f32> = det_vec(hid, 502)
            .into_iter()
            .map(|v| if v >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        let row_bytes = (hid / QK_PTQ1_0) * PTQ1_0_BLOCK_BYTES;
        let row_raw = &raw_emb[(tok_id as usize) * row_bytes..(tok_id as usize + 1) * row_bytes];
        let mut deq_row = Vec::with_capacity(hid);
        for blk in row_raw.as_chunks::<PTQ1_0_BLOCK_BYTES>().0 {
            deq_row.extend_from_slice(&dequantize_block_ptq1_0(blk));
        }
        let emb_ref = hadamard_inverse(&deq_row, &signs).unwrap();

        let b_emb_w = dev.buffer(raw_emb.len()).unwrap();
        b_emb_w.upload(&raw_emb).unwrap();
        let b_signs = upload_f32(&dev, &signs);
        let b_emb_out = dev.buffer(hid * 4).unwrap();
        let mut batch = dev.batch().unwrap();
        k.encode_embed_ptq1_fwht_inv(
            &mut batch, &b_emb_w, &b_signs, &b_emb_out, tok_id, vocab, hid,
        )
        .unwrap();
        batch.finish().unwrap();
        assert!(max_abs_diff(&download_f32(&b_emb_out, hid), &emb_ref) < 2e-6);

        // 2. bonsai_gdn_alpha_beta_decay
        let nv = 48_usize;
        let d_hid = 512_usize;
        let ssm_a_w = det_vec(nv * d_hid, 511);
        let ssm_b_w = det_vec(nv * d_hid, 512);
        let norm_x = det_vec(d_hid, 513);
        let ssm_a: Vec<f32> = det_vec(nv, 514)
            .into_iter()
            .map(|v| -v.abs() - 0.1)
            .collect();
        let dt_bias = det_vec(nv, 515);
        let mut alpha_ref = vec![0.0_f32; nv];
        let mut beta_raw_ref = vec![0.0_f32; nv];
        for h in 0..nv {
            let mut sa = 0.0_f64;
            let mut sb = 0.0_f64;
            for i in 0..d_hid {
                let xv = f64::from(norm_x[i]);
                sa += f64::from(ssm_a_w[h * d_hid + i]) * xv;
                sb += f64::from(ssm_b_w[h * d_hid + i]) * xv;
            }
            alpha_ref[h] = sa as f32;
            beta_raw_ref[h] = sb as f32;
        }
        let (dec_ref, beta_ref) = gdn_decay_gate(&alpha_ref, &beta_raw_ref, &ssm_a, &dt_bias);
        let b_aw = upload_f32(&dev, &ssm_a_w);
        let b_bw = upload_f32(&dev, &ssm_b_w);
        let b_nx = upload_f32(&dev, &norm_x);
        let b_sa = upload_f32(&dev, &ssm_a);
        let b_dt = upload_f32(&dev, &dt_bias);
        let b_dec = dev.buffer(nv * 4).unwrap();
        let b_bet = dev.buffer(nv * 4).unwrap();
        let mut batch = dev.batch().unwrap();
        k.encode_gdn_alpha_beta_decay(
            &mut batch, &b_aw, &b_bw, &b_nx, &b_sa, &b_dt, &b_dec, &b_bet, nv, d_hid,
        )
        .unwrap();
        batch.finish().unwrap();
        assert!(max_abs_diff(&download_f32(&b_dec, nv), &dec_ref) < 2e-5);
        assert!(max_abs_diff(&download_f32(&b_bet, nv), &beta_ref) < 2e-5);

        // 3. bonsai_q_split_norm_rope + kv_norm_rope_q4_write + gqa_q4_splitk + gqa_combine_gate
        let (nh, nkv, hd, rdim, max_seq, seq_len) =
            (12_usize, 2_usize, 256_usize, 64_usize, 32_usize, 11_usize);
        let freq_base = 10_000_000.0_f64;
        let eps = 1e-6_f32;
        let q_norm = det_vec(hd, 521);
        let k_norm = det_vec(hd, 522);
        let b_qn = upload_f32(&dev, &q_norm);
        let b_kn = upload_f32(&dev, &k_norm);
        let kv_bytes = nkv * max_seq * BONSAI_KV_Q4_ROW_BYTES;
        let b_kc = dev.buffer(kv_bytes).unwrap();
        let b_vc = dev.buffer(kv_bytes).unwrap();

        let mut k_hist = Vec::with_capacity(seq_len);
        let mut v_hist = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let kr = det_vec(nkv * hd, 600 + t as u64 * 2);
            let vr = det_vec(nkv * hd, 601 + t as u64 * 2);
            let cs = rope_cos_sin_bytes(rdim, t, freq_base);
            let b_kr = upload_f32(&dev, &kr);
            let b_vr = upload_f32(&dev, &vr);
            let mut batch = dev.batch().unwrap();
            k.encode_kv_norm_rope_q4_write(
                &mut batch, &b_kr, &b_vr, &b_kn, &b_kc, &b_vc, &cs, nkv, hd, rdim, t, max_seq, eps,
            )
            .unwrap();
            batch.finish().unwrap();

            // CPU reference K (norm + RoPE, float) and V
            let mut k_ref_t = vec![0.0_f32; nkv * hd];
            for hkv in 0..nkv {
                let mut kh = rmsnorm_row(&kr[hkv * hd..(hkv + 1) * hd], &k_norm, eps);
                let half = rdim / 2;
                for i in 0..half {
                    let theta = (t as f64) * freq_base.powf(-2.0 * (i as f64) / (rdim as f64));
                    let (s, c) = theta.sin_cos();
                    let lo = f64::from(kh[i]);
                    let hi = f64::from(kh[i + half]);
                    kh[i] = (lo * c - hi * s) as f32;
                    kh[i + half] = (lo * s + hi * c) as f32;
                }
                k_ref_t[hkv * hd..(hkv + 1) * hd].copy_from_slice(&kh);
            }
            k_hist.push(k_ref_t);
            v_hist.push(vr);
        }

        let pos = seq_len - 1;
        let q_full = det_vec(nh * 2 * hd, 530);
        let (q_ref, g_ref) =
            gated_q_split_norm_rope(&q_full, &q_norm, nh, hd, rdim, pos, freq_base as f32, eps);
        let cs = rope_cos_sin_bytes(rdim, pos, freq_base);
        let b_qf = upload_f32(&dev, &q_full);
        let b_q = dev.buffer(nh * hd * 4).unwrap();
        let b_g = dev.buffer(nh * hd * 4).unwrap();
        let n_splits = 4_usize;
        let b_pm = dev.buffer(nh * n_splits * 4).unwrap();
        let b_pl = dev.buffer(nh * n_splits * 4).unwrap();
        let b_po = dev.buffer(nh * n_splits * hd * 4).unwrap();
        let b_ao = dev.buffer(nh * hd * 4).unwrap();
        let mut batch = dev.batch().unwrap();
        k.encode_bonsai_q_split_norm_rope(
            &mut batch, &b_qf, &b_qn, &b_q, &b_g, &cs, nh, hd, rdim, eps,
        )
        .unwrap();
        k.encode_gqa_q4_gated(
            &mut batch, &b_q, &b_kc, &b_vc, &b_g, &b_pm, &b_pl, &b_po, &b_ao, nh, nkv, hd, seq_len,
            max_seq, n_splits,
        )
        .unwrap();
        batch.finish().unwrap();

        assert!(max_abs_diff(&download_f32(&b_q, nh * hd), &q_ref) < 2e-5);
        assert!(max_abs_diff(&download_f32(&b_g, nh * hd), &g_ref) < 1e-7);

        // Compare Q4_0 GQA output against f64 attention (Q4_0 introduces small ~0.04 quantization noise)
        let ao_got = download_f32(&b_ao, nh * hd);
        let scale = 1.0_f64 / (hd as f64).sqrt();
        let mut ao_ref = vec![0.0_f32; nh * hd];
        for h in 0..nh {
            let hkv = h / (nh / nkv);
            let qh = &q_ref[h * hd..(h + 1) * hd];
            let mut scores = Vec::with_capacity(seq_len);
            let mut mx = f64::NEG_INFINITY;
            for kh_row in &k_hist {
                let kh = &kh_row[hkv * hd..(hkv + 1) * hd];
                let s: f64 = qh
                    .iter()
                    .zip(kh)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>()
                    * scale;
                mx = mx.max(s);
                scores.push(s);
            }
            let ws: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let lsum: f64 = ws.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0_f64;
                for t in 0..seq_len {
                    acc += ws[t] * f64::from(v_hist[t][hkv * hd + d]);
                }
                let g = sigmoid_f64(f64::from(g_ref[h * hd + d]));
                ao_ref[h * hd + d] = ((acc / lsum) * g) as f32;
            }
        }
        let gqa_err = max_abs_diff(&ao_got, &ao_ref);
        assert!(gqa_err < 0.08, "Q4_0 GQA error {gqa_err} unexpectedly high");

        // 4. residual_add + argmax + mtp_concat_norm
        let a = det_vec(512, 540);
        let b = det_vec(512, 541);
        let sum_ref: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let b_a = upload_f32(&dev, &a);
        let b_b = upload_f32(&dev, &b);

        let mut logits = det_vec(248_320, 550);
        logits[173_219] = 99.5;
        logits[200_000] = 99.5; // tie must pick lower index 173_219!
        let b_logits = upload_f32(&dev, &logits);
        let b_am_v = dev.buffer(ARGMAX_STAGE1_BLOCKS * 4).unwrap();
        let b_am_i = dev.buffer(ARGMAX_STAGE1_BLOCKS * 4).unwrap();
        let b_am_o = dev.buffer(4).unwrap();

        let emb_m = det_vec(512, 560);
        let hp_m = det_vec(512, 561);
        let en_w = det_vec(512, 562);
        let hn_w = det_vec(512, 563);
        let mtp_ref = mtp_concat_norm(&emb_m, &hp_m, &en_w, &hn_w, eps);
        let b_em = upload_f32(&dev, &emb_m);
        let b_hp = upload_f32(&dev, &hp_m);
        let b_en = upload_f32(&dev, &en_w);
        let b_hn = upload_f32(&dev, &hn_w);
        let b_mc = dev.buffer(1024 * 4).unwrap();

        let mut batch = dev.batch().unwrap();
        k.encode_residual_add(&mut batch, &b_a, &b_b, 512).unwrap();
        k.encode_argmax(
            &mut batch,
            &b_logits,
            &b_am_v,
            &b_am_i,
            &b_am_o,
            logits.len(),
        )
        .unwrap();
        k.encode_mtp_concat_norm(&mut batch, &b_em, &b_hp, &b_en, &b_hn, &b_mc, 512, eps)
            .unwrap();
        batch.finish().unwrap();

        assert!(max_abs_diff(&download_f32(&b_a, 512), &sum_ref) < 1e-6);
        assert_eq!(download_u32(&b_am_o, 1)[0], 173_219);
        assert!(max_abs_diff(&download_f32(&b_mc, 1024), &mtp_ref) < 2e-6);
    }

    fn dequant_q4_row_256(row_bytes: &[u8]) -> [f32; 256] {
        use crate::gdn::ptq1::f16_to_f32;
        let mut out = [0.0_f32; 256];
        for blk in 0..8 {
            let b = &row_bytes[blk * 18..(blk + 1) * 18];
            let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            for j in 0..16 {
                let byte = b[2 + j];
                out[blk * 32 + j] = (f32::from(byte & 0x0F) - 8.0) * d;
                out[blk * 32 + 16 + j] = (f32::from(byte >> 4) - 8.0) * d;
            }
        }
        out
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "quantized-KV GQA oracle across split boundaries and repeat runs"
    )]
    fn metal4_gqa_q4_splitk_matches_quantized_kv_oracle_across_split_boundaries() {
        let Some((dev, k)) = open_or_skip() else {
            return;
        };
        let (nh, nkv, hd, rdim, max_seq) = (6_usize, 2_usize, 256_usize, 64_usize, 2050_usize);
        let eps = 1e-6_f32;
        let freq_base = 10_000_000.0_f64;
        let k_norm = det_vec(hd, 701);
        let b_kn = upload_f32(&dev, &k_norm);
        let kv_bytes = nkv * max_seq * BONSAI_KV_Q4_ROW_BYTES;
        let b_kc = dev.buffer(kv_bytes).unwrap();
        let b_vc = dev.buffer(kv_bytes).unwrap();

        // Populate all 2049 KV positions in batched chunks of 8.
        let b_kr = dev.buffer(8 * nkv * hd * 4).unwrap();
        let b_vr = dev.buffer(8 * nkv * hd * 4).unwrap();
        let mut pos = 0_usize;
        while pos < 2049 {
            let bs = (2049 - pos).min(8);
            let kr = det_vec(bs * nkv * hd, 710 + pos as u64);
            let vr = det_vec(bs * nkv * hd, 711 + pos as u64);
            let mut k_bytes = Vec::with_capacity(kr.len() * 4);
            for &v in &kr {
                k_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let mut v_bytes = Vec::with_capacity(vr.len() * 4);
            for &v in &vr {
                v_bytes.extend_from_slice(&v.to_le_bytes());
            }
            b_kr.upload_at(0, &k_bytes).unwrap();
            b_vr.upload_at(0, &v_bytes).unwrap();
            let cs = rope_cos_sin_batch_bytes(rdim, pos, bs, freq_base);
            let mut batch = dev.batch().unwrap();
            k.encode_kv_norm_rope_q4_write_b(
                &mut batch, &b_kr, &b_vr, &b_kn, &b_kc, &b_vc, &cs, nkv, hd, rdim, pos, max_seq,
                bs, eps,
            )
            .unwrap();
            batch.finish().unwrap();
            pos += bs;
        }

        // Download actual quantized Q4_0 KV bytes once and build exact dequantized CPU oracle!
        let mut kc_raw = vec![0_u8; kv_bytes];
        let mut vc_raw = vec![0_u8; kv_bytes];
        b_kc.download(&mut kc_raw).unwrap();
        b_vc.download(&mut vc_raw).unwrap();
        let mut k_deq = vec![vec![[0.0_f32; 256]; 2049]; nkv];
        let mut v_deq = vec![vec![[0.0_f32; 256]; 2049]; nkv];
        for hkv in 0..nkv {
            for t in 0..2049 {
                let off = (hkv * max_seq + t) * BONSAI_KV_Q4_ROW_BYTES;
                k_deq[hkv][t] = dequant_q4_row_256(&kc_raw[off..off + BONSAI_KV_Q4_ROW_BYTES]);
                v_deq[hkv][t] = dequant_q4_row_256(&vc_raw[off..off + BONSAI_KV_Q4_ROW_BYTES]);
            }
        }

        let q = det_vec(nh * hd, 790);
        let gate = det_vec(nh * hd, 791);
        let b_q = upload_f32(&dev, &q);
        let b_g = upload_f32(&dev, &gate);
        let b_pm = dev.buffer(nh * 32 * 4).unwrap();
        let b_pl = dev.buffer(nh * 32 * 4).unwrap();
        let b_po = dev.buffer(nh * 32 * hd * 4).unwrap();
        let b_ao = dev.buffer(nh * hd * 4).unwrap();
        let scale = 1.0_f64 / (hd as f64).sqrt();

        for &(seq_len, n_splits) in &[
            (1_usize, 1_usize),
            (2, 8),
            (15, 1),
            (16, 1),
            (17, 2),
            (63, 1),
            (64, 1),
            (65, 2),
            (2048, 32),
            (2049, 32),
        ] {
            let mut ao_ref = vec![0.0_f32; nh * hd];
            for h in 0..nh {
                let hkv = h / (nh / nkv);
                let qh = &q[h * hd..(h + 1) * hd];
                let mut scores = Vec::with_capacity(seq_len);
                let mut mx = f64::NEG_INFINITY;
                for k_row in &k_deq[hkv][..seq_len] {
                    let s: f64 = qh
                        .iter()
                        .zip(k_row)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        * scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let ws: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let lsum: f64 = ws.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0_f64;
                    for t in 0..seq_len {
                        acc += ws[t] * f64::from(v_deq[hkv][t][d]);
                    }
                    ao_ref[h * hd + d] =
                        ((acc / lsum) * sigmoid_f64(f64::from(gate[h * hd + d]))) as f32;
                }
            }
            let poison_pm = vec![0xFF_u8; b_pm.bytes()];
            let poison_po = vec![0xFF_u8; b_po.bytes()];
            let poison_ao = vec![0xFF_u8; b_ao.bytes()];
            let mut prev_run: Option<Vec<f32>> = None;
            for rep in 0..4 {
                b_pm.upload(&poison_pm).unwrap();
                b_pl.upload(&poison_pm).unwrap();
                b_po.upload(&poison_po).unwrap();
                b_ao.upload(&poison_ao).unwrap();
                let mut batch = dev.batch().unwrap();
                k.encode_gqa_q4_gated(
                    &mut batch, &b_q, &b_kc, &b_vc, &b_g, &b_pm, &b_pl, &b_po, &b_ao, nh, nkv, hd,
                    seq_len, max_seq, n_splits,
                )
                .unwrap();
                batch.finish().unwrap();
                let got = download_f32(&b_ao, nh * hd);
                let err = max_abs_diff(&got, &ao_ref);
                assert!(
                    err < 5e-5,
                    "quantized-KV GQA mismatch at seq_len={seq_len} n_splits={n_splits} rep={rep}: {err}"
                );
                if let Some(prev) = &prev_run {
                    assert_eq!(
                        got, *prev,
                        "bonsai_gqa_q4_grouped must be deterministic across repeats"
                    );
                }
                prev_run = Some(got);
            }
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "oracle verification across batched PTQ1 GEMM, fused SwiGLU, residual RMSNorm, and batched GDN/GQA"
    )]
    fn metal4_batched_ptq1_and_fused_kernels_match_f64_oracles() {
        let Some((dev, k)) = open_or_skip() else {
            return;
        };

        // 1. PTQ1_0 GEMM + fused SwiGLU across B = 1, 2, 4, 7, 8, 13, 16, 32 (MPP + SGH fallback)
        //    plus Q4_0 GEMV, fused SwiGLU, and batched Q4_0 GEMM.
        let (rows, dim) = (131_usize, 640_usize); // non-multiple of 64 rows, 5 blocks (not multiple of 4!)
        let nb = dim / QK_PTQ1_0;
        let mut raw_wg = Vec::with_capacity(rows * nb * PTQ1_0_BLOCK_BYTES);
        let mut raw_wu = Vec::with_capacity(rows * nb * PTQ1_0_BLOCK_BYTES);
        for chunk in det_vec(rows * dim, 801).as_chunks::<QK_PTQ1_0>().0 {
            raw_wg.extend_from_slice(&quantize_block_ptq1_0(chunk));
        }
        for chunk in det_vec(rows * dim, 802).as_chunks::<QK_PTQ1_0>().0 {
            raw_wu.extend_from_slice(&quantize_block_ptq1_0(chunk));
        }
        let b_wg = dev.buffer(raw_wg.len()).unwrap();
        b_wg.upload(&raw_wg).unwrap();
        let b_wu = dev.buffer(raw_wu.len()).unwrap();
        b_wu.upload(&raw_wu).unwrap();

        let q4_nb = dim / QK4_0;
        let gen_q4 = |seed: u64| -> Vec<u8> {
            let mut out = Vec::with_capacity(rows * q4_nb * Q4_0_BLOCK_BYTES);
            let mut rng = seed;
            for _ in 0..(rows * q4_nb) {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let scale = 0.02 + (((rng >> 48) as f32) / 65536.0) * 0.1;
                out.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
                for _ in 0..16 {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    out.push((rng >> 56) as u8);
                }
            }
            out
        };
        let raw_q4g = gen_q4(803);
        let raw_q4u = gen_q4(804);
        let b_q4g = dev.buffer(raw_q4g.len()).unwrap();
        b_q4g.upload(&raw_q4g).unwrap();
        let b_q4u = dev.buffer(raw_q4u.len()).unwrap();
        b_q4u.upload(&raw_q4u).unwrap();

        let mut k_sgh = GdnMetalKernels::compile(&dev).unwrap();
        k_sgh.mpp = None;

        for bs in [1_usize, 2, 4, 7, 8, 13, 16, 32] {
            let x = det_vec(bs * dim, 810 + bs as u64);
            let x_f16: Vec<f32> = x
                .iter()
                .map(|&v| crate::gdn::ptq1::f16_to_f32(f32_to_f16(v)))
                .collect();
            let mut y_ref = Vec::with_capacity(bs * rows);
            let mut sg_ref = Vec::with_capacity(bs * rows);
            let mut y_f16_ref = Vec::with_capacity(bs * rows);
            let mut sg_f16_ref = Vec::with_capacity(bs * rows);
            let mut q4_ref = Vec::with_capacity(bs * rows);
            let mut q4_f16_ref = Vec::with_capacity(bs * rows);
            let mut q4_sg_ref = Vec::with_capacity(rows);
            for bi in 0..bs {
                let xi = &x[bi * dim..(bi + 1) * dim];
                let xi16 = &x_f16[bi * dim..(bi + 1) * dim];
                let g = ptq1_0_gemv_ref(&raw_wg, rows, dim, xi).unwrap();
                let u = ptq1_0_gemv_ref(&raw_wu, rows, dim, xi).unwrap();
                y_ref.extend_from_slice(&g);
                for (&gv, &uv) in g.iter().zip(&u) {
                    sg_ref.push((silu_f64(f64::from(gv)) * f64::from(uv)) as f32);
                }
                let g16 = ptq1_0_gemv_ref(&raw_wg, rows, dim, xi16).unwrap();
                let u16 = ptq1_0_gemv_ref(&raw_wu, rows, dim, xi16).unwrap();
                y_f16_ref.extend_from_slice(&g16);
                for (&gv, &uv) in g16.iter().zip(&u16) {
                    sg_f16_ref.push((silu_f64(f64::from(gv)) * f64::from(uv)) as f32);
                }
                let qg = q4_0_gemv_ref(&raw_q4g, rows, dim, xi).unwrap();
                q4_ref.extend_from_slice(&qg);
                q4_f16_ref.extend_from_slice(&q4_0_gemv_ref(&raw_q4g, rows, dim, xi16).unwrap());
                if bs == 1 {
                    let qu = q4_0_gemv_ref(&raw_q4u, rows, dim, xi).unwrap();
                    for (&gv, &uv) in qg.iter().zip(&qu) {
                        q4_sg_ref.push((silu_f64(f64::from(gv)) * f64::from(uv)) as f32);
                    }
                }
            }
            let b_x = upload_f32(&dev, &x);
            let b_y = dev.buffer(bs * rows * 4).unwrap();
            let b_sg = dev.buffer(bs * rows * 4).unwrap();
            let b_q4y = dev.buffer(bs * rows * 4).unwrap();
            let b_q4sg = dev.buffer(rows * 4).unwrap();
            let mut batch = dev.batch().unwrap();
            k.encode_ptq1_0_gemm_b(&mut batch, &b_wg, &b_x, &b_y, rows, dim, bs)
                .unwrap();
            k.encode_ptq1_0_gemm_swiglu_b(&mut batch, &b_wg, &b_wu, &b_x, &b_sg, rows, dim, bs)
                .unwrap();
            k.encode_q4_0_gemm_b(&mut batch, &b_q4g, &b_x, &b_q4y, rows, dim, bs)
                .unwrap();
            if bs == 1 {
                k.encode_q4_0_gemv_swiglu(&mut batch, &b_q4g, &b_q4u, &b_x, &b_q4sg, rows, dim)
                    .unwrap();
            }
            batch.finish().unwrap();
            // B == 1 uses exact FP32; B >= 2 stages FP16 activations and accumulates in FP32
            // (PTQ1_0 ternary weights {-d,0,+d} are exact in FP16 -> < 5e-4 vs FP16-input oracle;
            // Q4_0 weights (-8..7)*d round to FP16 -> < 5e-3 vs FP16-input oracle).
            let got_y = download_f32(&b_y, bs * rows);
            let got_sg = download_f32(&b_sg, bs * rows);
            let got_q4 = download_f32(&b_q4y, bs * rows);
            let y_oracle = if bs == 1 { &y_ref } else { &y_f16_ref };
            let sg_oracle = if bs == 1 { &sg_ref } else { &sg_f16_ref };
            let q4_oracle = if bs == 1 { &q4_ref } else { &q4_f16_ref };
            let q4_tol = if bs == 1 { 5e-4 } else { 8e-3 };
            assert!(
                max_abs_diff(&got_y, y_oracle) < 5e-4,
                "ptq1_0_gemm_b mismatch at B={bs}: {}",
                max_abs_diff(&got_y, y_oracle)
            );
            assert!(
                max_abs_diff(&got_sg, sg_oracle) < 5e-3,
                "ptq1_0_gemm_swiglu mismatch at B={bs}: {}",
                max_abs_diff(&got_sg, sg_oracle)
            );
            assert!(
                max_abs_diff(&got_q4, q4_oracle) < q4_tol,
                "q4_0_gemm_b mismatch at B={bs}: {}",
                max_abs_diff(&got_q4, q4_oracle)
            );
            if bs == 1 {
                let got_q4sg = download_f32(&b_q4sg, rows);
                assert!(
                    max_abs_diff(&got_q4sg, &q4_sg_ref) < 2e-4,
                    "q4_0_gemv_swiglu mismatch: {}",
                    max_abs_diff(&got_q4sg, &q4_sg_ref)
                );
            } else {
                // Also verify the MSL 3.2 simdgroup_half8x8 fallback directly.
                let b_ys = dev.buffer(bs * rows * 4).unwrap();
                let b_sgs = dev.buffer(bs * rows * 4).unwrap();
                let b_q4s = dev.buffer(bs * rows * 4).unwrap();
                let mut batch = dev.batch().unwrap();
                k_sgh
                    .encode_ptq1_0_gemm_b(&mut batch, &b_wg, &b_x, &b_ys, rows, dim, bs)
                    .unwrap();
                k_sgh
                    .encode_ptq1_0_gemm_swiglu_b(
                        &mut batch, &b_wg, &b_wu, &b_x, &b_sgs, rows, dim, bs,
                    )
                    .unwrap();
                k_sgh
                    .encode_q4_0_gemm_b(&mut batch, &b_q4g, &b_x, &b_q4s, rows, dim, bs)
                    .unwrap();
                batch.finish().unwrap();
                assert!(
                    max_abs_diff(&download_f32(&b_ys, bs * rows), &y_f16_ref) < 5e-4,
                    "ptq1_0_gemm_sgh mismatch at B={bs}"
                );
                assert!(
                    max_abs_diff(&download_f32(&b_sgs, bs * rows), &sg_f16_ref) < 5e-3,
                    "ptq1_0_gemm_swiglu_sgh mismatch at B={bs}"
                );
                assert!(
                    max_abs_diff(&download_f32(&b_q4s, bs * rows), &q4_f16_ref) < q4_tol,
                    "q4_0_gemm_sgh mismatch at B={bs}"
                );
            }
        }

        // 2. bonsai_residual_rmsnorm (B = 4)
        let (bs, rdim, eps) = (4_usize, 512_usize, 1e-6_f32);
        let mut h = det_vec(bs * rdim, 830);
        let delta = det_vec(bs * rdim, 831);
        let rw = det_vec(rdim, 832);
        let b_h = upload_f32(&dev, &h);
        let b_d = upload_f32(&dev, &delta);
        let b_rw = upload_f32(&dev, &rw);
        let b_out = dev.buffer(bs * rdim * 4).unwrap();
        let mut norm_ref = Vec::with_capacity(bs * rdim);
        for bi in 0..bs {
            for i in 0..rdim {
                h[bi * rdim + i] += delta[bi * rdim + i];
            }
            norm_ref.extend_from_slice(&rmsnorm_row(&h[bi * rdim..(bi + 1) * rdim], &rw, eps));
        }
        let mut batch = dev.batch().unwrap();
        k.encode_residual_rmsnorm(&mut batch, &b_h, &b_d, &b_rw, &b_out, bs, rdim, eps)
            .unwrap();
        batch.finish().unwrap();
        assert!(max_abs_diff(&download_f32(&b_h, bs * rdim), &h) < 1e-6);
        assert!(max_abs_diff(&download_f32(&b_out, bs * rdim), &norm_ref) < 2e-6);

        // 3. Batched GDN conv + QK pair L2-norm + ping-pong register-resident gdn_step_b (head_dim=128)
        let (nk, nv, hd, keep, g_bs) = (2_usize, 6_usize, 128_usize, 3_usize, 4_usize);
        let conv_c = 2 * nk * hd + nv * hd;
        let qkv = det_vec(g_bs * conv_c, 840);
        let hist_init = det_vec(keep * conv_c, 841);
        let conv_w = det_vec(conv_c * (keep + 1), 842);
        let state_init = det_vec(nv * hd * hd, 843);
        let decay: Vec<f32> = det_vec(g_bs * nv, 844)
            .into_iter()
            .map(|v| 0.7 + 0.2 * v.abs())
            .collect();
        let beta: Vec<f32> = det_vec(g_bs * nv, 845)
            .into_iter()
            .map(|v| 0.1 + 0.4 * v.abs())
            .collect();

        let mut hist_ref = hist_init.clone();
        let mut st_ref = state_init.clone();
        let mut y_ref = Vec::with_capacity(g_bs * nv * hd);
        for bi in 0..g_bs {
            let conv_out = gdn_conv_silu_step(
                &qkv[bi * conv_c..(bi + 1) * conv_c],
                &mut hist_ref,
                &conv_w,
                keep + 1,
            );
            let qk_dim = nk * hd;
            let (qn, kn) = gdn_qk_l2norm(
                &conv_out[..qk_dim],
                &conv_out[qk_dim..2 * qk_dim],
                nk,
                hd,
                eps,
            );
            let y_step = gdn_recurrence_step(
                &mut st_ref,
                &qn,
                &kn,
                &conv_out[2 * qk_dim..],
                &decay[bi * nv..(bi + 1) * nv],
                &beta[bi * nv..(bi + 1) * nv],
                nk,
                nv,
                hd,
            );
            y_ref.extend_from_slice(&y_step);
        }

        let b_qkv = upload_f32(&dev, &qkv);
        let b_hin = upload_f32(&dev, &hist_init);
        let b_hout = dev.buffer(hist_init.len() * 4).unwrap();
        let b_cw = upload_f32(&dev, &conv_w);
        let b_cout = dev.buffer(g_bs * conv_c * 4).unwrap();
        let b_qn = dev.buffer(g_bs * nk * hd * 4).unwrap();
        let b_kn = dev.buffer(g_bs * nk * hd * 4).unwrap();
        let b_sin = upload_f32(&dev, &state_init);
        let b_sout = dev.buffer(state_init.len() * 4).unwrap();
        let b_dec = upload_f32(&dev, &decay);
        let b_bet = upload_f32(&dev, &beta);
        let b_y = dev.buffer(g_bs * nv * hd * 4).unwrap();

        let mut batch = dev.batch().unwrap();
        k.encode_conv_silu_b(
            &mut batch, &b_qkv, &b_hin, &b_hout, &b_cw, &b_cout, conv_c, keep, g_bs,
        )
        .unwrap();
        k.encode_qk_l2norm_pair_b(
            &mut batch,
            &b_cout,
            &b_qn,
            &b_kn,
            nk,
            hd,
            conv_c,
            g_bs,
            eps,
            1.0 / (hd as f32).sqrt(),
        )
        .unwrap();
        k.encode_gdn_step_b(
            &mut batch,
            &b_sin,
            &b_sout,
            &b_qn,
            &b_kn,
            &b_cout,
            conv_c,
            2 * nk * hd,
            &b_dec,
            &b_bet,
            &b_y,
            nk,
            nv,
            hd,
            g_bs,
            false,
            true,
        )
        .unwrap();
        batch.finish().unwrap();

        // Ping-pong guarantee: input bank untouched, output bank matches f64 oracle!
        assert!(max_abs_diff(&download_f32(&b_hin, hist_init.len()), &hist_init) < 1e-7);
        assert!(max_abs_diff(&download_f32(&b_sin, state_init.len()), &state_init) < 1e-7);
        assert!(max_abs_diff(&download_f32(&b_hout, hist_ref.len()), &hist_ref) < 1e-6);
        assert!(max_abs_diff(&download_f32(&b_sout, st_ref.len()), &st_ref) < 1e-4);
        assert!(max_abs_diff(&download_f32(&b_y, y_ref.len()), &y_ref) < 1e-4);
    }

    #[test]
    fn metal4_mtp_chain_and_batched_helpers_match_cpu() {
        let Some((dev, k)) = open_or_skip() else {
            return;
        };
        // 1. Batched argmax (B=5) + device-side map_chain + copy_f32.
        let (bs, vocab) = (5_usize, 1024_usize);
        let mut logits = vec![-1.0_f32; bs * vocab];
        let expected_idx: [u32; 5] = [17, 511, 0, 1023, 600];
        for (bi, &idx) in expected_idx.iter().enumerate() {
            logits[bi * vocab + idx as usize] = 4.25;
        }
        let b_logits = upload_f32(&dev, &logits);
        let b_pv = dev.buffer(bs * ARGMAX_STAGE1_BLOCKS * 4).unwrap();
        let b_pi = dev.buffer(bs * ARGMAX_STAGE1_BLOCKS * 4).unwrap();
        let b_out = dev.buffer(bs * 4).unwrap();
        let tok_map: Vec<u32> = (0..vocab as u32).map(|i| 10_000 + i * 3).collect();
        let mut map_bytes = Vec::with_capacity(tok_map.len() * 4);
        for v in &tok_map {
            map_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let b_map = dev.buffer(map_bytes.len()).unwrap();
        b_map.upload(&map_bytes).unwrap();
        let b_chain = dev.buffer(bs * 4).unwrap();
        let mut batch = dev.batch().unwrap();
        k.encode_argmax_b(&mut batch, &b_logits, &b_pv, &b_pi, &b_out, vocab, bs)
            .unwrap();
        k.encode_argmax_map_chain(
            &mut batch, &b_logits, &b_pv, &b_pi, &b_map, &b_chain, vocab, 2,
        )
        .unwrap();
        batch.finish().unwrap();
        let mut raw_out = vec![0_u8; bs * 4];
        b_out.download(&mut raw_out).unwrap();
        let got: Vec<u32> = raw_out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(got, expected_idx);
        let mut raw_chain = vec![0_u8; bs * 4];
        b_chain.download(&mut raw_chain).unwrap();
        let slot2 = u32::from_le_bytes([raw_chain[8], raw_chain[9], raw_chain[10], raw_chain[11]]);
        assert_eq!(slot2, tok_map[expected_idx[0] as usize]);
    }

    #[test]
    fn metal4_dev_embed_copy_and_batched_mtp_concat_match_cpu() {
        let Some((dev, k)) = open_or_skip() else {
            return;
        };
        // 1. Device-indexed PTQ1_0 embedding lookup + inverse FWHT + copy_f32.
        let (rows, dim) = (16_usize, 1024_usize);
        let nb = dim / QK_PTQ1_0;
        let row_bytes = nb * PTQ1_0_BLOCK_BYTES;
        let mut raw_emb = vec![0_u8; rows * row_bytes];
        let mut st = 0x1234_5678_u32;
        for blk in raw_emb.as_chunks_mut::<PTQ1_0_BLOCK_BYTES>().0 {
            for byte in &mut blk[..26] {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *byte = (st >> 24) as u8;
            }
            blk[26] = 0x00;
            blk[27] = 0x3C;
        }
        let b_emb = dev.buffer(raw_emb.len()).unwrap();
        b_emb.upload(&raw_emb).unwrap();
        let signs: Vec<f32> = (0..dim)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let b_signs = upload_f32(&dev, &signs);
        let tok_ids: [u32; 3] = [1, 7, 13];
        let mut id_bytes = Vec::new();
        for id in tok_ids {
            id_bytes.extend_from_slice(&id.to_le_bytes());
        }
        let b_ids = dev.buffer(id_bytes.len()).unwrap();
        b_ids.upload(&id_bytes).unwrap();
        let b_e_ref = dev.buffer(dim * 4).unwrap();
        let b_e_dev = dev.buffer(dim * 4).unwrap();
        let b_copy = dev.buffer(dim * 4).unwrap();
        let mut batch = dev.batch().unwrap();
        k.encode_embed_ptq1_fwht_inv(
            &mut batch, &b_emb, &b_signs, &b_e_ref, tok_ids[1], rows, dim,
        )
        .unwrap();
        k.encode_embed_ptq1_fwht_inv_dev(
            &mut batch, &b_emb, &b_signs, &b_e_dev, &b_ids, rows, dim, 1, 1,
        )
        .unwrap();
        k.encode_copy_f32(&mut batch, &b_copy, &b_e_dev, 0, 0, dim)
            .unwrap();
        batch.finish().unwrap();
        let ref_e = download_f32(&b_e_ref, dim);
        assert!(max_abs_diff(&download_f32(&b_e_dev, dim), &ref_e) < 1e-6);
        assert!(max_abs_diff(&download_f32(&b_copy, dim), &ref_e) < 1e-7);

        // 3. Batched MTP concat-norm (B=4) matches B=1 reference row-for-row.
        let (m_bs, hdim, eps) = (4_usize, 512_usize, 1e-6_f32);
        let e = det_vec(m_bs * hdim, 901);
        let h = det_vec(m_bs * hdim, 902);
        let we = det_vec(hdim, 903);
        let wh = det_vec(hdim, 904);
        let b_e = upload_f32(&dev, &e);
        let b_h = upload_f32(&dev, &h);
        let b_we = upload_f32(&dev, &we);
        let b_wh = upload_f32(&dev, &wh);
        let b_cat = dev.buffer(m_bs * 2 * hdim * 4).unwrap();
        let mut batch = dev.batch().unwrap();
        k.encode_mtp_concat_norm_b(
            &mut batch, &b_e, &b_h, &b_we, &b_wh, &b_cat, hdim, m_bs, eps,
        )
        .unwrap();
        batch.finish().unwrap();
        let got_cat = download_f32(&b_cat, m_bs * 2 * hdim);
        for bi in 0..m_bs {
            let b_e1 = upload_f32(&dev, &e[bi * hdim..(bi + 1) * hdim]);
            let b_h1 = upload_f32(&dev, &h[bi * hdim..(bi + 1) * hdim]);
            let b_c1 = dev.buffer(2 * hdim * 4).unwrap();
            let mut b1 = dev.batch().unwrap();
            k.encode_mtp_concat_norm(&mut b1, &b_e1, &b_h1, &b_we, &b_wh, &b_c1, hdim, eps)
                .unwrap();
            b1.finish().unwrap();
            let ref_row = download_f32(&b_c1, 2 * hdim);
            assert!(max_abs_diff(&got_cat[bi * 2 * hdim..(bi + 1) * 2 * hdim], &ref_row) < 1e-6);
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        clippy::cast_sign_loss,
        reason = "end-to-end top-k + 24-bit integer CDF GPU verification"
    )]
    fn metal4_top_k_and_draft_sample_chain_match_cpu() {
        let Some((dev, k_ops)) = open_or_skip() else {
            return;
        };
        let (bs, vocab, topk) = (4_usize, 10_000_usize, 20_usize);
        let mut logits = det_vec(bs * vocab, 955);
        // Inject ties and a NaN to test exact tie-breaking & NaN safety.
        logits[42] = 5.0;
        logits[8192] = 5.0;
        logits[100] = f32::NAN;
        let b_logits = upload_f32(&dev, &logits);
        let n_cand = vocab.div_ceil(TOPK_STAGE1_ELEMS) * topk;
        let b_cv = dev.buffer(bs * n_cand * 4).unwrap();
        let b_ci = dev.buffer(bs * n_cand * 4).unwrap();
        let b_ov = dev.buffer(bs * topk * 4).unwrap();
        let b_oi = dev.buffer(bs * topk * 4).unwrap();
        let b_am = dev.buffer(bs * 4).unwrap();

        let mut batch = dev.batch().unwrap();
        k_ops
            .encode_top_k_b(
                &mut batch, &b_logits, &b_cv, &b_ci, &b_ov, &b_oi, &b_am, vocab, bs, topk,
            )
            .unwrap();
        batch.finish().unwrap();

        let got_v = download_f32(&b_ov, bs * topk);
        let mut raw_i = vec![0_u8; bs * topk * 4];
        b_oi.download(&mut raw_i).unwrap();
        let got_i: Vec<u32> = raw_i
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let mut raw_am = vec![0_u8; bs * 4];
        b_am.download(&mut raw_am).unwrap();
        let got_am: Vec<u32> = raw_am
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();

        for bi in 0..bs {
            let mut pairs: Vec<(f32, u32)> = logits[bi * vocab..(bi + 1) * vocab]
                .iter()
                .enumerate()
                .map(|(i, &v)| (if v.is_nan() { f32::NEG_INFINITY } else { v }, i as u32))
                .collect();
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for j in 0..topk {
                assert_eq!(got_i[bi * topk + j], pairs[j].1);
                assert_eq!(got_v[bi * topk + j].to_bits(), pairs[j].0.to_bits());
            }
            assert_eq!(got_am[bi], pairs[0].1);
        }

        // Verify draft_topk_sample_chain softmax + id_map + SplitMix64 chain write.
        let id_map: Vec<u32> = (0..vocab as u32).map(|i| 50_000 + i).collect();
        let b_map = dev.buffer(vocab * 4).unwrap();
        b_map.upload(&pack_u32s(&id_map)).unwrap();
        let b_qp = dev.buffer(3 * topk * 4).unwrap();
        let b_qi = dev.buffer(3 * topk * 4).unwrap();
        let b_tok = dev.buffer(4 * 4).unwrap();
        let (seed, base_pos, slot, q_temp) =
            (0x1234_5678_9ABC_DEF0_u64, 77_usize, 2_usize, 0.8_f32);
        let mut batch = dev.batch().unwrap();
        k_ops
            .encode_draft_topk_sample_chain(
                &mut batch, &b_logits, &b_cv, &b_ci, &b_map, &b_qp, &b_qi, &b_tok, vocab, topk,
                slot, base_pos, seed, q_temp,
            )
            .unwrap();
        batch.finish().unwrap();

        let got_qp = download_f32(&b_qp, 3 * topk);
        let qp_slice = &got_qp[(slot - 1) * topk..slot * topk];
        let mut raw_qi = vec![0_u8; 3 * topk * 4];
        b_qi.download(&mut raw_qi).unwrap();
        let qi_slice: Vec<u32> = raw_qi
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .skip((slot - 1) * topk)
            .take(topk)
            .collect();
        let mut raw_tok = vec![0_u8; 4 * 4];
        b_tok.download(&mut raw_tok).unwrap();
        let chosen = u32::from_le_bytes([raw_tok[8], raw_tok[9], raw_tok[10], raw_tok[11]]);

        let top0 = got_v[0];
        let exps: Vec<f32> = got_v[..topk]
            .iter()
            .map(|&v| ((v - top0) / q_temp).exp())
            .collect();
        let sum: f32 = exps.iter().sum();
        let ref_p: Vec<f32> = exps.iter().map(|&e| e / sum).collect();
        // Exact 24-bit integer CDF masses sum to 1.0 identically in f64 and match softmax to <= 1/2^24.
        let q_sum_f64: f64 = qp_slice.iter().map(|&x| f64::from(x)).sum();
        assert_eq!(q_sum_f64, 1.0);
        assert!(max_abs_diff(qp_slice, &ref_p) < 2e-6);
        assert_eq!(qi_slice[0], id_map[got_i[0] as usize]);
        // Reproduce exact SplitMix64 24-bit integer draw against the exported exact CDF masses.
        let mut z = (seed ^ 0x1111_2222_3333_4444_u64)
            ^ ((base_pos + slot) as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let u_int = (z >> 40) as u32;
        let mut acc_b = 0_u32;
        let mut expected_tok = qi_slice[topk - 1];
        for j in 0..topk {
            acc_b += (qp_slice[j] * 16_777_216.0_f32).round() as u32;
            if u_int < acc_b {
                expected_tok = qi_slice[j];
                break;
            }
        }
        assert_eq!(chosen, expected_tok);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "comprehensive causal f64-oracle test for compressed Q4 Flash-SDPA (MSL 3.2 + Metal 4 MPP)"
    )]
    fn metal4_compressed_gqa_flash_and_mpp_match_f64_causal_oracle() {
        let Some((dev, k)) = open_or_skip() else {
            return;
        };
        let (hd, rdim, max_seq) = (256_usize, 64_usize, 600_usize);
        let eps = 1e-6_f32;
        let freq_base = 10_000_000.0_f64;
        let scale = 1.0_f64 / (hd as f64).sqrt();

        // Test both Bonsai's native GQA shape (24/4, group=6) and an odd group (6/2, group=3)
        // to stress non-multiple-of-16/32 query tile boundaries and zero-divergence softmax.
        for &(nh, nkv) in &[(24_usize, 4_usize), (6_usize, 2_usize)] {
            let group = nh / nkv;
            let k_norm = det_vec(hd, 901 + nh as u64);
            let b_kn = upload_f32(&dev, &k_norm);
            let kv_bytes = nkv * max_seq * BONSAI_KV_Q4_ROW_BYTES;
            let b_kc = dev.buffer(kv_bytes).unwrap();
            let b_vc = dev.buffer(kv_bytes).unwrap();

            let b_kr = dev.buffer(16 * nkv * hd * 4).unwrap();
            let b_vr = dev.buffer(16 * nkv * hd * 4).unwrap();
            let mut pos = 0_usize;
            while pos < 560 {
                let bs = (560 - pos).min(16);
                let kr = det_vec(bs * nkv * hd, 910 + (nh * 1000 + pos) as u64);
                let vr = det_vec(bs * nkv * hd, 911 + (nh * 1000 + pos) as u64);
                let mut kb = Vec::with_capacity(kr.len() * 4);
                for &v in &kr {
                    kb.extend_from_slice(&v.to_le_bytes());
                }
                let mut vb = Vec::with_capacity(vr.len() * 4);
                for &v in &vr {
                    vb.extend_from_slice(&v.to_le_bytes());
                }
                b_kr.upload_at(0, &kb).unwrap();
                b_vr.upload_at(0, &vb).unwrap();
                let cs = rope_cos_sin_batch_bytes(rdim, pos, bs, freq_base);
                let mut batch = dev.batch().unwrap();
                k.encode_kv_norm_rope_q4_write_b(
                    &mut batch, &b_kr, &b_vr, &b_kn, &b_kc, &b_vc, &cs, nkv, hd, rdim, pos,
                    max_seq, bs, eps,
                )
                .unwrap();
                batch.finish().unwrap();
                pos += bs;
            }

            let mut kc_raw = vec![0_u8; kv_bytes];
            let mut vc_raw = vec![0_u8; kv_bytes];
            b_kc.download(&mut kc_raw).unwrap();
            b_vc.download(&mut vc_raw).unwrap();
            let mut k_deq = vec![vec![[0.0_f32; 256]; 560]; nkv];
            let mut v_deq = vec![vec![[0.0_f32; 256]; 560]; nkv];
            for hkv in 0..nkv {
                for t in 0..560 {
                    let off = (hkv * max_seq + t) * BONSAI_KV_Q4_ROW_BYTES;
                    k_deq[hkv][t] = dequant_q4_row_256(&kc_raw[off..off + BONSAI_KV_Q4_ROW_BYTES]);
                    v_deq[hkv][t] = dequant_q4_row_256(&vc_raw[off..off + BONSAI_KV_Q4_ROW_BYTES]);
                }
            }

            let b_pm = dev.buffer(32 * nh * 8 * 4).unwrap();
            let b_pl = dev.buffer(32 * nh * 8 * 4).unwrap();
            let b_po = dev.buffer(32 * nh * 8 * hd * 4).unwrap();
            let b_ao = dev.buffer(32 * nh * hd * 4).unwrap();

            for &(pos0, bs, n_splits) in &[
                (0_usize, 1_usize, 1_usize),
                (0, 2, 8),
                (0, 7, 1),
                (0, 8, 4),
                (15, 13, 4),
                (16, 32, 8),
                (513, 32, 8),
            ] {
                let q = det_vec(bs * nh * hd, 950 + (pos0 * 37 + bs * 7 + nh) as u64);
                let gate = det_vec(bs * nh * hd, 951 + (pos0 * 37 + bs * 7 + nh) as u64);
                let b_q = upload_f32(&dev, &q);
                let b_g = upload_f32(&dev, &gate);

                // Exact f64 causal oracle against the quantized Q4_0 K/V cache.
                let mut ao_ref = vec![0.0_f32; bs * nh * hd];
                for bi in 0..bs {
                    let seq_len = pos0 + bi + 1;
                    for h in 0..nh {
                        let hkv = h / group;
                        let qh = &q[(bi * nh + h) * hd..(bi * nh + h + 1) * hd];
                        let mut scores = Vec::with_capacity(seq_len);
                        let mut mx = f64::NEG_INFINITY;
                        for k_row in &k_deq[hkv][..seq_len] {
                            let s: f64 = qh
                                .iter()
                                .zip(k_row)
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum::<f64>()
                                * scale;
                            mx = mx.max(s);
                            scores.push(s);
                        }
                        let ws: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                        let lsum: f64 = ws.iter().sum();
                        let base = (bi * nh + h) * hd;
                        let mut acc = [0.0_f64; 256];
                        for (w, v_row) in ws.iter().zip(&v_deq[hkv][..seq_len]) {
                            for (a, &vv) in acc.iter_mut().zip(v_row) {
                                *a += w * f64::from(vv);
                            }
                        }
                        for (d, &a) in acc.iter().enumerate() {
                            let idx = base + d;
                            ao_ref[idx] = ((a / lsum) * sigmoid_f64(f64::from(gate[idx]))) as f32;
                        }
                    }
                }

                let poison_pm = vec![0xFF_u8; b_pm.bytes()];
                let poison_po = vec![0xFF_u8; b_po.bytes()];
                let poison_ao = vec![0xFF_u8; b_ao.bytes()];

                // 1. Verify MSL 3.2 compressed-domain `bonsai_gqa_q4_flash_b` directly (exact FP32)
                //    into freshly NaN-poisoned partial and output buffers.
                let flash_pipe = k.pipe(GQA_Q4_FLASH_B).unwrap();
                if flash_pipe.max_threads >= 256 {
                    b_pm.upload(&poison_pm).unwrap();
                    b_pl.upload(&poison_pm).unwrap();
                    b_po.upload(&poison_po).unwrap();
                    b_ao.upload(&poison_ao).unwrap();
                    let split_params = pack_u32s(&[
                        u32_of(nh).unwrap(),
                        u32_of(nkv).unwrap(),
                        u32_of(hd).unwrap(),
                        u32_of(pos0).unwrap(),
                        u32_of(max_seq).unwrap(),
                        u32_of(n_splits).unwrap(),
                        u32_of(bs).unwrap(),
                        (1.0_f32 / (hd as f32).sqrt()).to_bits(),
                    ]);
                    let combine_params = pack_u32s(&[
                        u32_of(nh).unwrap(),
                        u32_of(hd).unwrap(),
                        u32_of(n_splits).unwrap(),
                        u32_of(bs).unwrap(),
                    ]);
                    let mut batch = dev.batch().unwrap();
                    batch
                        .dispatch(&RawDispatch {
                            pipeline: flash_pipe,
                            grid: [
                                u32_of(nkv).unwrap(),
                                u32_of((bs * group).div_ceil(16)).unwrap(),
                                u32_of(n_splits).unwrap(),
                            ],
                            block: [256, 1, 1],
                            args: &[
                                Arg::Buffer(&b_q),
                                Arg::Buffer(&b_kc),
                                Arg::Buffer(&b_vc),
                                Arg::Buffer(&b_pm),
                                Arg::Buffer(&b_pl),
                                Arg::Buffer(&b_po),
                                Arg::Bytes(&split_params),
                            ],
                            threadgroup_mem: &[],
                        })
                        .unwrap();
                    batch
                        .dispatch(&RawDispatch {
                            pipeline: k.pipe(GQA_COMBINE_GATE_B).unwrap(),
                            grid: [u32_of(nh).unwrap(), u32_of(bs).unwrap(), 1],
                            block: [256, 1, 1],
                            args: &[
                                Arg::Buffer(&b_pm),
                                Arg::Buffer(&b_pl),
                                Arg::Buffer(&b_po),
                                Arg::Buffer(&b_g),
                                Arg::Buffer(&b_ao),
                                Arg::Bytes(&combine_params),
                            ],
                            threadgroup_mem: &[],
                        })
                        .unwrap();
                    batch.finish().unwrap();
                    let got_flash = download_f32(&b_ao, bs * nh * hd);
                    let err_flash = max_abs_diff(&got_flash, &ao_ref);
                    assert!(
                        err_flash < 5e-5,
                        "bonsai_gqa_q4_flash_b mismatch (nh={nh} nkv={nkv} pos0={pos0} bs={bs} splits={n_splits}): {err_flash}"
                    );
                }

                // 2. Verify `encode_gqa_q4_gated_b` (routes to Metal 4 MPP `bonsai_gqa_q4_mpp_b`
                //    when available for bs >= 2) into freshly NaN-poisoned buffers every repeat.
                if dev
                    .words()
                    .is_ok_and(|w| w.metal_family >= 4 && w.apple_family >= 10)
                {
                    assert!(
                        k.has_gqa_mpp(),
                        "expected bonsai_gqa_q4_mpp_b to compile on Apple 10+ Metal 4 GPU"
                    );
                }
                let mut prev_run: Option<Vec<f32>> = None;
                let tol = if k.has_gqa_mpp() && bs >= 2 {
                    2e-3
                } else {
                    5e-5
                };
                for rep in 0..3 {
                    b_pm.upload(&poison_pm).unwrap();
                    b_pl.upload(&poison_pm).unwrap();
                    b_po.upload(&poison_po).unwrap();
                    b_ao.upload(&poison_ao).unwrap();
                    let mut batch = dev.batch().unwrap();
                    k.encode_gqa_q4_gated_b(
                        &mut batch, &b_q, &b_kc, &b_vc, &b_g, &b_pm, &b_pl, &b_po, &b_ao, nh, nkv,
                        hd, pos0, max_seq, n_splits, bs,
                    )
                    .unwrap();
                    batch.finish().unwrap();
                    let got = download_f32(&b_ao, bs * nh * hd);
                    let err = max_abs_diff(&got, &ao_ref);
                    assert!(
                        err < tol,
                        "encode_gqa_q4_gated_b mismatch (nh={nh} nkv={nkv} pos0={pos0} bs={bs} splits={n_splits} mpp={} rep={rep}): {err}",
                        k.has_gqa_mpp()
                    );
                    if let Some(prev) = &prev_run {
                        assert_eq!(
                            got, *prev,
                            "encode_gqa_q4_gated_b must be deterministic across repeat runs"
                        );
                    }
                    prev_run = Some(got);
                }
            }
        }

        // 3. Large Q4_0 value overflow + causal-mask isolation regression:
        //    V_0 = 0, V_1 = 70000 (half scale d=10000, nibble 15 -> 7*10000 > HALF_MAX 65504)
        //    with Q=0, K=0, gate=0, B=2. Row 0 must be exact 0.0 (no 0*inf=NaN contamination)
        //    and Row 1 must be exact 17500.0 (0.5 * 70000 * sigmoid(0)).
        {
            let (nh, nkv, bs, n_splits, ms) = (6_usize, 2_usize, 2_usize, 1_usize, 4_usize);
            let b_q = upload_f32(&dev, &vec![0.0_f32; bs * nh * hd]);
            let b_g = upload_f32(&dev, &vec![0.0_f32; bs * nh * hd]);
            let b_kc = dev.buffer(nkv * ms * BONSAI_KV_Q4_ROW_BYTES).unwrap();
            let b_vc = dev.buffer(nkv * ms * BONSAI_KV_Q4_ROW_BYTES).unwrap();
            b_kc.upload(&vec![0_u8; b_kc.bytes()]).unwrap();
            let mut vc_bytes = vec![0_u8; b_vc.bytes()];
            // Half-precision 10000.0 = 0x70E2 (exp=28 -> 2^13 * (1 + 226/1024) = 8192 + 1808 = 10000).
            let d_10000 = 0x70E2_u16.to_le_bytes();
            for hkv in 0..nkv {
                let off1 = (hkv * ms + 1) * BONSAI_KV_Q4_ROW_BYTES;
                for blk in 0..8 {
                    let b_off = off1 + blk * 18;
                    vc_bytes[b_off] = d_10000[0];
                    vc_bytes[b_off + 1] = d_10000[1];
                    for j in 0..16 {
                        vc_bytes[b_off + 2 + j] = 0xFF; // nibbles 15 -> (15 - 8) * 10000 = 70000
                    }
                }
            }
            b_vc.upload(&vc_bytes).unwrap();
            let b_pm = dev.buffer(bs * nh * n_splits * 4).unwrap();
            let b_pl = dev.buffer(bs * nh * n_splits * 4).unwrap();
            let b_po = dev.buffer(bs * nh * n_splits * hd * 4).unwrap();
            let b_ao = dev.buffer(bs * nh * hd * 4).unwrap();
            b_pm.upload(&vec![0xFF_u8; b_pm.bytes()]).unwrap();
            b_pl.upload(&vec![0xFF_u8; b_pl.bytes()]).unwrap();
            b_po.upload(&vec![0xFF_u8; b_po.bytes()]).unwrap();
            b_ao.upload(&vec![0xFF_u8; b_ao.bytes()]).unwrap();
            let mut batch = dev.batch().unwrap();
            k.encode_gqa_q4_gated_b(
                &mut batch, &b_q, &b_kc, &b_vc, &b_g, &b_pm, &b_pl, &b_po, &b_ao, nh, nkv, hd, 0,
                ms, n_splits, bs,
            )
            .unwrap();
            batch.finish().unwrap();
            let got = download_f32(&b_ao, bs * nh * hd);
            for &v in &got[..nh * hd] {
                assert!(v.is_finite() && v == 0.0, "masked row 0 contaminated: {v}");
            }
            for &v in &got[nh * hd..] {
                // FP32 Flash yields exact 17500.0; MPP stages V/8 in half where
                // half(0.875 * 10000.0) = half(8750.0) rounds by 0.25 ULP to 8752.0 -> 17504.0
                // (rel_err = 2.3e-4). Unscaled FP16 unpacking overflows 70000 -> inf/NaN.
                assert!(
                    v.is_finite() && (v - 17_500.0).abs() <= 8.0,
                    "large V=70000 row 1 mismatch: got {v}, expected 17500.0 (+/- 8.0 for half rounding)"
                );
            }
        }

        // 4. Peaky multi-tile online-softmax rescaling regression (Q x16, single split, pos0=200):
        //    forces sharp late-tile softmax peaks across 13+ BK=16 tiles so any broken `acc0/acc1`
        //    rescaling fails both absolute and relative checks.
        {
            let (nh, nkv, pos0, bs, n_splits, ms) =
                (6_usize, 2_usize, 200_usize, 8_usize, 1_usize, 220_usize);
            let group = nh / nkv;
            let k_norm = det_vec(hd, 980);
            let b_kn = upload_f32(&dev, &k_norm);
            let kv_bytes = nkv * ms * BONSAI_KV_Q4_ROW_BYTES;
            let b_kc = dev.buffer(kv_bytes).unwrap();
            let b_vc = dev.buffer(kv_bytes).unwrap();
            let b_kr = dev.buffer(16 * nkv * hd * 4).unwrap();
            let b_vr = dev.buffer(16 * nkv * hd * 4).unwrap();
            let mut pos = 0_usize;
            while pos < pos0 + bs {
                let chunk = (pos0 + bs - pos).min(16);
                let kr = det_vec(chunk * nkv * hd, 981 + pos as u64);
                let vr = det_vec(chunk * nkv * hd, 982 + pos as u64);
                let mut kb = Vec::with_capacity(kr.len() * 4);
                for &v in &kr {
                    kb.extend_from_slice(&v.to_le_bytes());
                }
                let mut vb = Vec::with_capacity(vr.len() * 4);
                for &v in &vr {
                    vb.extend_from_slice(&v.to_le_bytes());
                }
                b_kr.upload_at(0, &kb).unwrap();
                b_vr.upload_at(0, &vb).unwrap();
                let cs = rope_cos_sin_batch_bytes(rdim, pos, chunk, freq_base);
                let mut batch = dev.batch().unwrap();
                k.encode_kv_norm_rope_q4_write_b(
                    &mut batch, &b_kr, &b_vr, &b_kn, &b_kc, &b_vc, &cs, nkv, hd, rdim, pos, ms,
                    chunk, eps,
                )
                .unwrap();
                batch.finish().unwrap();
                pos += chunk;
            }
            let mut kc_raw = vec![0_u8; kv_bytes];
            let mut vc_raw = vec![0_u8; kv_bytes];
            b_kc.download(&mut kc_raw).unwrap();
            b_vc.download(&mut vc_raw).unwrap();
            let mut k_deq = vec![vec![[0.0_f32; 256]; pos0 + bs]; nkv];
            let mut v_deq = vec![vec![[0.0_f32; 256]; pos0 + bs]; nkv];
            for hkv in 0..nkv {
                for t in 0..pos0 + bs {
                    let off = (hkv * ms + t) * BONSAI_KV_Q4_ROW_BYTES;
                    k_deq[hkv][t] = dequant_q4_row_256(&kc_raw[off..off + BONSAI_KV_Q4_ROW_BYTES]);
                    v_deq[hkv][t] = dequant_q4_row_256(&vc_raw[off..off + BONSAI_KV_Q4_ROW_BYTES]);
                }
            }
            // Align each query strongly (x16) with a late key (pos0 + bi) so the final tile dominates!
            let mut q = vec![0.0_f32; bs * nh * hd];
            for bi in 0..bs {
                for h in 0..nh {
                    let hkv = h / group;
                    let target_t = pos0 + bi;
                    for d in 0..hd {
                        q[(bi * nh + h) * hd + d] = k_deq[hkv][target_t][d] * 16.0;
                    }
                }
            }
            let gate = vec![2.0_f32; bs * nh * hd];
            let b_q = upload_f32(&dev, &q);
            let b_g = upload_f32(&dev, &gate);
            let b_pm = dev.buffer(bs * nh * n_splits * 4).unwrap();
            let b_pl = dev.buffer(bs * nh * n_splits * 4).unwrap();
            let b_po = dev.buffer(bs * nh * n_splits * hd * 4).unwrap();
            let b_ao = dev.buffer(bs * nh * hd * 4).unwrap();
            b_pm.upload(&vec![0xFF_u8; b_pm.bytes()]).unwrap();
            b_pl.upload(&vec![0xFF_u8; b_pl.bytes()]).unwrap();
            b_po.upload(&vec![0xFF_u8; b_po.bytes()]).unwrap();
            b_ao.upload(&vec![0xFF_u8; b_ao.bytes()]).unwrap();

            let mut ao_ref = vec![0.0_f32; bs * nh * hd];
            for bi in 0..bs {
                let seq_len = pos0 + bi + 1;
                for h in 0..nh {
                    let hkv = h / group;
                    let qh = &q[(bi * nh + h) * hd..(bi * nh + h + 1) * hd];
                    let mut scores = Vec::with_capacity(seq_len);
                    let mut mx = f64::NEG_INFINITY;
                    for k_row in &k_deq[hkv][..seq_len] {
                        let s: f64 = qh
                            .iter()
                            .zip(k_row)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum::<f64>()
                            * scale;
                        mx = mx.max(s);
                        scores.push(s);
                    }
                    let ws: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let lsum: f64 = ws.iter().sum();
                    let base = (bi * nh + h) * hd;
                    let mut acc = [0.0_f64; 256];
                    for (w, v_row) in ws.iter().zip(&v_deq[hkv][..seq_len]) {
                        for (a, &vv) in acc.iter_mut().zip(v_row) {
                            *a += w * f64::from(vv);
                        }
                    }
                    for (d, &a) in acc.iter().enumerate() {
                        let idx = base + d;
                        ao_ref[idx] = ((a / lsum) * sigmoid_f64(f64::from(gate[idx]))) as f32;
                    }
                }
            }
            let mut batch = dev.batch().unwrap();
            k.encode_gqa_q4_gated_b(
                &mut batch, &b_q, &b_kc, &b_vc, &b_g, &b_pm, &b_pl, &b_po, &b_ao, nh, nkv, hd,
                pos0, ms, n_splits, bs,
            )
            .unwrap();
            batch.finish().unwrap();
            let got = download_f32(&b_ao, bs * nh * hd);
            let abs_err = max_abs_diff(&got, &ao_ref);
            let ref_peak = ao_ref.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
            assert!(ref_peak > 0.2, "expected non-trivial peaky output signal");
            assert!(
                abs_err < 2e-3 && (abs_err / ref_peak) < 5e-3,
                "peaky multi-tile rescale mismatch: abs_err={abs_err} rel_err={} ref_peak={ref_peak}",
                abs_err / ref_peak
            );
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "f64 cloning-oracle verification for Twig GDN tree + winning-path commit"
    )]
    fn metal4_twig_gdn_tree_and_path_commit_match_f64_cloning_oracle() {
        use crate::gdn::twig::{TwigTree, reference_gdn_tree_cloning_f64};
        let Some((dev, k)) = open_or_skip() else {
            return;
        };

        let tree = TwigTree::bonsai_wide(7, 16);
        let n = tree.n_nodes();
        let (nk, nv, hd, keep) = (2_usize, 6_usize, 128_usize, 3_usize);
        let conv_c = 2 * nk * hd + nv * hd;
        let v_off = 2 * nk * hd;
        let eps = 1e-6_f32;
        let q_scale = 1.0_f32 / (hd as f32).sqrt();

        let mut init_state = GdnState::zeros(nk, nv, hd, keep + 1);
        init_state.conv_history = det_vec(keep * conv_c, 7101);
        init_state.ssm_state = det_vec(nv * hd * hd, 7102);

        let qkv_tree = det_vec(n * conv_c, 7103);
        let conv_w = det_vec(conv_c * (keep + 1), 7104);
        let mut decay_tree: Vec<f32> = det_vec(n * nv, 7105)
            .into_iter()
            .map(|v| 0.45 + 0.45 * v.abs())
            .collect();
        // Inject exact g == 0.0 hard resets on multiple nodes/heads to prove division-free stability.
        decay_tree[1] = 0.0;
        decay_tree[2 * nv + 3] = 0.0;
        decay_tree[5 * nv] = 0.0;
        decay_tree[11 * nv + 5] = 0.0;
        let beta_tree: Vec<f32> = det_vec(n * nv, 7106)
            .into_iter()
            .map(|v| 0.1 + 0.6 * v.abs())
            .collect();

        // CPU f64 cloning oracle (tiled_hk = true).
        let (ref_ys, ref_states) = reference_gdn_tree_cloning_f64(
            &tree,
            &init_state,
            &qkv_tree,
            &conv_w,
            &decay_tree,
            &beta_tree,
            nk,
            nv,
            hd,
            keep + 1,
            eps,
            true,
        );

        let b_qkv = upload_f32(&dev, &qkv_tree);
        let b_hist_in = upload_f32(&dev, &init_state.conv_history);
        let b_hist_out = dev.buffer(keep * conv_c * 4).unwrap();
        let b_w = upload_f32(&dev, &conv_w);
        let b_conv_out = dev.buffer(n * conv_c * 4).unwrap();
        let b_q = dev.buffer(n * nk * hd * 4).unwrap();
        let b_k = dev.buffer(n * nk * hd * 4).unwrap();
        let b_st_in = upload_f32(&dev, &init_state.ssm_state);
        let b_st_out = dev.buffer(nv * hd * hd * 4).unwrap();
        let b_dec = upload_f32(&dev, &decay_tree);
        let b_beta = upload_f32(&dev, &beta_tree);
        let b_y = dev.buffer(n * nv * hd * 4).unwrap();

        // Poison output buffers with NaN bytes before dispatch.
        b_conv_out
            .upload(&vec![0xFF_u8; b_conv_out.bytes()])
            .unwrap();
        b_y.upload(&vec![0xFF_u8; b_y.bytes()]).unwrap();

        let mut batch = dev.batch().unwrap();
        k.encode_conv_silu_tree(
            &mut batch,
            &b_qkv,
            &b_hist_in,
            &b_w,
            &b_conv_out,
            conv_c,
            keep,
            tree.parents(),
        )
        .unwrap();
        k.encode_qk_l2norm_pair_b(
            &mut batch,
            &b_conv_out,
            &b_q,
            &b_k,
            nk,
            hd,
            conv_c,
            n,
            eps,
            q_scale,
        )
        .unwrap();
        k.encode_gdn_step_tree(
            &mut batch,
            &b_st_in,
            &b_q,
            &b_k,
            &b_conv_out,
            conv_c,
            v_off,
            &b_dec,
            &b_beta,
            &b_y,
            nk,
            nv,
            hd,
            tree.parents(),
            true,
        )
        .unwrap();
        batch.finish().unwrap();

        let got_y = download_f32(&b_y, n * nv * hd);
        for node in 0..n {
            let ref_f32: Vec<f32> = ref_ys[node].iter().map(|&v| v as f32).collect();
            let err = max_abs_diff(&got_y[node * nv * hd..(node + 1) * nv * hd], &ref_f32);
            assert!(
                err < 2e-4,
                "gdn_step_tree node {node} max_abs_diff {err} >= 2e-4"
            );
        }
        // Verify read-only inputs were untouched.
        assert_eq!(
            download_f32(&b_hist_in, keep * conv_c),
            init_state.conv_history
        );
        assert_eq!(download_f32(&b_st_in, nv * hd * hd), init_state.ssm_state);

        // Verify winning-path commit for every node in the tree (depth 0..=7, both primary and alt paths).
        for (target_node, ref_state) in ref_states.iter().enumerate().take(n) {
            let path = tree.path_to(target_node);
            b_hist_out
                .upload(&vec![0xFF_u8; b_hist_out.bytes()])
                .unwrap();
            b_st_out.upload(&vec![0xFF_u8; b_st_out.bytes()]).unwrap();
            let mut batch = dev.batch().unwrap();
            k.encode_conv_silu_path(
                &mut batch,
                &b_qkv,
                &b_hist_in,
                &b_hist_out,
                &b_w,
                &b_conv_out,
                conv_c,
                keep,
                &path,
            )
            .unwrap();
            k.encode_qk_l2norm_pair_b(
                &mut batch,
                &b_conv_out,
                &b_q,
                &b_k,
                nk,
                hd,
                conv_c,
                path.len(),
                eps,
                q_scale,
            )
            .unwrap();
            k.encode_gdn_step_path(
                &mut batch,
                &b_st_in,
                &b_st_out,
                &b_k,
                &b_conv_out,
                conv_c,
                v_off,
                &b_dec,
                &b_beta,
                nk,
                nv,
                hd,
                &path,
                true,
            )
            .unwrap();
            batch.finish().unwrap();

            let h_err = max_abs_diff(
                &download_f32(&b_hist_out, keep * conv_c),
                &ref_state.conv_history,
            );
            let s_err = max_abs_diff(&download_f32(&b_st_out, nv * hd * hd), &ref_state.ssm_state);
            assert!(
                h_err < 1e-6,
                "gdn_conv_silu_path node {target_node} ({path:?}) hist err {h_err}"
            );
            assert!(
                s_err < 2e-4,
                "gdn_step_path node {target_node} ({path:?}) state err {s_err}"
            );
        }

        // Exact FP32 catastrophic-cancellation regressions (3-node chain 0 -> 1 -> 2):
        // Case A (unit decay): S_0 = 2^25, g = [1, 1, 1] -> sequential retains 1.0.
        // Case B (non-unit decay): S_0 = 33,554,436, g = [0.75, 1.0, 0.75] -> sequential
        // cancels root to 0 then decays 1.0 -> 0.75, whereas pre-multiplying cumulative
        // decays would round 0.5625 * S_0 and 0.75 * delta_0 differently to -1.25.
        for (s0_val, decays, expected) in [
            (33_554_432.0_f32, [1.0_f32, 1.0, 1.0], 1.0_f32),
            (33_554_436.0_f32, [0.75_f32, 1.0, 0.75], 0.75_f32),
        ] {
            let chain = TwigTree::linear(2);
            let cn = chain.n_nodes();
            let (cnk, cnv) = (1_usize, 1_usize);
            let c_conv_c = 2 * cnk * hd + cnv * hd;
            let c_v_off = 2 * cnk * hd;
            let mut s0 = vec![0.0_f32; cnv * hd * hd];
            s0[0] = s0_val;
            let mut q_c = vec![0.0_f32; cn * cnk * hd];
            let mut k_c = vec![0.0_f32; cn * cnk * hd];
            let mut cv_c = vec![0.0_f32; cn * c_conv_c];
            k_c[0] = 1.0;
            k_c[hd] = 1.0;
            q_c[2 * hd] = 1.0;
            cv_c[c_conv_c + c_v_off] = 1.0; // v_0 = 0, v_1 = 1, v_2 = 0
            let dec_c = decays.to_vec();
            let beta_c = vec![1.0_f32; cn * cnv];

            let b_s0 = upload_f32(&dev, &s0);
            let b_s_out = dev.buffer(s0.len() * 4).unwrap();
            let b_qc = upload_f32(&dev, &q_c);
            let b_kc = upload_f32(&dev, &k_c);
            let b_cvc = upload_f32(&dev, &cv_c);
            let b_dc = upload_f32(&dev, &dec_c);
            let b_bc = upload_f32(&dev, &beta_c);
            let b_yc = dev.buffer(cn * cnv * hd * 4).unwrap();
            b_yc.upload(&vec![0xFF_u8; b_yc.bytes()]).unwrap();

            let mut batch = dev.batch().unwrap();
            k.encode_gdn_step_tree(
                &mut batch,
                &b_s0,
                &b_qc,
                &b_kc,
                &b_cvc,
                c_conv_c,
                c_v_off,
                &b_dc,
                &b_bc,
                &b_yc,
                cnk,
                cnv,
                hd,
                chain.parents(),
                true,
            )
            .unwrap();
            k.encode_gdn_step_path(
                &mut batch,
                &b_s0,
                &b_s_out,
                &b_kc,
                &b_cvc,
                c_conv_c,
                c_v_off,
                &b_dc,
                &b_bc,
                cnk,
                cnv,
                hd,
                &[0, 1, 2],
                true,
            )
            .unwrap();
            batch.finish().unwrap();

            let y_c = download_f32(&b_yc, cn * cnv * hd);
            let s_c = download_f32(&b_s_out, cnv * hd * hd);
            assert_eq!(
                y_c[2 * hd].to_bits(),
                expected.to_bits(),
                "gdn_step_tree chronological replay must match sequential FP32 bit-for-bit (s0={s0_val}, decays={decays:?})"
            );
            assert_eq!(s_c[0].to_bits(), expected.to_bits());
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "f64 oracle for tree-masked Q4 Flash-SDPA, KV compaction, and row gather"
    )]
    fn metal4_twig_gqa_q4_tree_and_kv_compact_match_f64_oracle() {
        use crate::gdn::twig::TwigTree;
        let Some((dev, k)) = open_or_skip() else {
            return;
        };

        let tree = TwigTree::bonsai_wide(7, 16);
        let n = tree.n_nodes();
        let (nh, nkv, hd, rdim, pos0, max_seq, n_splits) = (
            24_usize, 4_usize, 256_usize, 64_usize, 37_usize, 80_usize, 4_usize,
        );
        let group = nh / nkv;
        let eps = 1e-6_f32;
        let freq_base = 10_000_000.0_f64;
        let scale = 1.0_f64 / (hd as f64).sqrt();

        let k_norm = det_vec(hd, 7201);
        let b_kn = upload_f32(&dev, &k_norm);
        let kv_bytes = nkv * max_seq * BONSAI_KV_Q4_ROW_BYTES;
        let b_kc = dev.buffer(kv_bytes).unwrap();
        let b_vc = dev.buffer(kv_bytes).unwrap();

        // Populate prefix [0..pos0] with standard consecutive RoPE positions.
        let kr_pre = det_vec(pos0 * nkv * hd, 7202);
        let vr_pre = det_vec(pos0 * nkv * hd, 7203);
        let b_kr = dev.buffer(32 * nkv * hd * 4).unwrap();
        let b_vr = dev.buffer(32 * nkv * hd * 4).unwrap();
        let mut p = 0_usize;
        while p < pos0 {
            let chunk = (pos0 - p).min(16);
            let mut kb = Vec::with_capacity(chunk * nkv * hd * 4);
            let mut vb = Vec::with_capacity(chunk * nkv * hd * 4);
            for &v in &kr_pre[p * nkv * hd..(p + chunk) * nkv * hd] {
                kb.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &vr_pre[p * nkv * hd..(p + chunk) * nkv * hd] {
                vb.extend_from_slice(&v.to_le_bytes());
            }
            b_kr.upload_at(0, &kb).unwrap();
            b_vr.upload_at(0, &vb).unwrap();
            let cs = rope_cos_sin_batch_bytes(rdim, p, chunk, freq_base);
            let mut batch = dev.batch().unwrap();
            k.encode_kv_norm_rope_q4_write_b(
                &mut batch, &b_kr, &b_vr, &b_kn, &b_kc, &b_vc, &cs, nkv, hd, rdim, p, max_seq,
                chunk, eps,
            )
            .unwrap();
            batch.finish().unwrap();
            p += chunk;
        }

        // Write 16 tree KV rows at slots [pos0..pos0+n] using per-node depth RoPE positions!
        let tree_positions: Vec<usize> = tree.depths().iter().map(|&d| pos0 + d as usize).collect();
        let tree_cs = rope_cos_sin_positions_bytes(rdim, &tree_positions, freq_base);
        let kr_tree = det_vec(n * nkv * hd, 7204);
        let vr_tree = det_vec(n * nkv * hd, 7205);
        let b_kr_t = upload_f32(&dev, &kr_tree);
        let b_vr_t = upload_f32(&dev, &vr_tree);
        let mut batch = dev.batch().unwrap();
        k.encode_kv_norm_rope_q4_write_b(
            &mut batch, &b_kr_t, &b_vr_t, &b_kn, &b_kc, &b_vc, &tree_cs, nkv, hd, rdim, pos0,
            max_seq, n, eps,
        )
        .unwrap();
        batch.finish().unwrap();

        let mut kc_raw = vec![0_u8; kv_bytes];
        let mut vc_raw = vec![0_u8; kv_bytes];
        b_kc.download(&mut kc_raw).unwrap();
        b_vc.download(&mut vc_raw).unwrap();
        let mut k_deq = vec![vec![[0.0_f32; 256]; pos0 + n]; nkv];
        let mut v_deq = vec![vec![[0.0_f32; 256]; pos0 + n]; nkv];
        for hkv in 0..nkv {
            for t in 0..pos0 + n {
                let off = (hkv * max_seq + t) * BONSAI_KV_Q4_ROW_BYTES;
                k_deq[hkv][t] = dequant_q4_row_256(&kc_raw[off..off + BONSAI_KV_Q4_ROW_BYTES]);
                v_deq[hkv][t] = dequant_q4_row_256(&vc_raw[off..off + BONSAI_KV_Q4_ROW_BYTES]);
            }
        }

        let q = det_vec(n * nh * hd, 7206);
        let gate = det_vec(n * nh * hd, 7207);
        let b_q = upload_f32(&dev, &q);
        let b_g = upload_f32(&dev, &gate);
        let b_pm = dev.buffer(n * nh * n_splits * 4).unwrap();
        let b_pl = dev.buffer(n * nh * n_splits * 4).unwrap();
        let b_po = dev.buffer(n * nh * n_splits * hd * 4).unwrap();
        let b_ao = dev.buffer(n * nh * hd * 4).unwrap();
        b_pm.upload(&vec![0xFF_u8; b_pm.bytes()]).unwrap();
        b_pl.upload(&vec![0xFF_u8; b_pl.bytes()]).unwrap();
        b_po.upload(&vec![0xFF_u8; b_po.bytes()]).unwrap();
        b_ao.upload(&vec![0xFF_u8; b_ao.bytes()]).unwrap();

        let anc_masks: Vec<u32> = tree.anc_masks().to_vec();
        let mut ao_ref = vec![0.0_f32; n * nh * hd];
        for bi in 0..n {
            let mask = anc_masks[bi];
            for h in 0..nh {
                let hkv = h / group;
                let qh = &q[(bi * nh + h) * hd..(bi * nh + h + 1) * hd];
                let mut scores = Vec::new();
                let mut rows = Vec::new();
                let mut mx = f64::NEG_INFINITY;
                for (pp, k_row) in k_deq[hkv].iter().enumerate().take(pos0 + n) {
                    let visible = pp < pos0 || ((mask >> (pp - pos0)) & 1) != 0;
                    if !visible {
                        continue;
                    }
                    let s: f64 = qh
                        .iter()
                        .zip(k_row)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        * scale;
                    mx = mx.max(s);
                    scores.push(s);
                    rows.push(pp);
                }
                let ws: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let lsum: f64 = ws.iter().sum();
                let mut acc = [0.0_f64; 256];
                for (w, &pp) in ws.iter().zip(&rows) {
                    for (a, &vv) in acc.iter_mut().zip(&v_deq[hkv][pp]) {
                        *a += w * f64::from(vv);
                    }
                }
                let base = (bi * nh + h) * hd;
                for (d, &a) in acc.iter().enumerate() {
                    let idx = base + d;
                    ao_ref[idx] = ((a / lsum) * sigmoid_f64(f64::from(gate[idx]))) as f32;
                }
            }
        }

        let mut batch = dev.batch().unwrap();
        k.encode_gqa_q4_tree_gated(
            &mut batch,
            &b_q,
            &b_kc,
            &b_vc,
            &b_g,
            &b_pm,
            &b_pl,
            &b_po,
            &b_ao,
            nh,
            nkv,
            hd,
            pos0,
            pos0 + n,
            max_seq,
            n_splits,
            &anc_masks,
        )
        .unwrap();
        batch.finish().unwrap();
        let got_ao = download_f32(&b_ao, n * nh * hd);
        let err = max_abs_diff(&got_ao, &ao_ref);
        assert!(err < 1e-4, "bonsai_gqa_q4_tree max_abs_diff {err} >= 1e-4");

        // Verify overlap-safe KV compaction along a non-trivial alt-branch path: 0 -> 2 -> 5 -> 7 -> 12.
        let win_path = tree.path_to(12);
        assert_eq!(win_path, vec![0, 2, 5, 7, 12]);
        let mut batch = dev.batch().unwrap();
        k.encode_kv_compact_q4(
            &mut batch,
            &b_kc,
            &b_vc,
            nkv,
            BONSAI_KV_Q4_ROW_BYTES,
            pos0,
            max_seq,
            &win_path,
        )
        .unwrap();
        batch.finish().unwrap();
        let mut kc_after = vec![0_u8; kv_bytes];
        let mut vc_after = vec![0_u8; kv_bytes];
        b_kc.download(&mut kc_after).unwrap();
        b_vc.download(&mut vc_after).unwrap();
        for hkv in 0..nkv {
            for (step, &node) in win_path.iter().enumerate() {
                let src_off = (hkv * max_seq + pos0 + node) * BONSAI_KV_Q4_ROW_BYTES;
                let dst_off = (hkv * max_seq + pos0 + step) * BONSAI_KV_Q4_ROW_BYTES;
                assert_eq!(
                    &kc_after[dst_off..dst_off + BONSAI_KV_Q4_ROW_BYTES],
                    &kc_raw[src_off..src_off + BONSAI_KV_Q4_ROW_BYTES],
                    "K compact mismatch head {hkv} step {step} (node {node})"
                );
                assert_eq!(
                    &vc_after[dst_off..dst_off + BONSAI_KV_Q4_ROW_BYTES],
                    &vc_raw[src_off..src_off + BONSAI_KV_Q4_ROW_BYTES],
                    "V compact mismatch head {hkv} step {step} (node {node})"
                );
            }
        }

        // Verify bonsai_gather_rows_f32 on arbitrary non-contiguous rows.
        let row_len = 513_usize;
        let src_rows = det_vec(16 * row_len, 7208);
        let b_src = upload_f32(&dev, &src_rows);
        let gather_idx = [0_usize, 2, 5, 9, 15, 7];
        let b_dst = dev.buffer(gather_idx.len() * row_len * 4).unwrap();
        b_dst.upload(&vec![0xFF_u8; b_dst.bytes()]).unwrap();
        let mut batch = dev.batch().unwrap();
        k.encode_gather_rows_f32(&mut batch, &b_dst, &b_src, row_len, 16, &gather_idx)
            .unwrap();
        batch.finish().unwrap();
        let got_g = download_f32(&b_dst, gather_idx.len() * row_len);
        for (ri, &si) in gather_idx.iter().enumerate() {
            assert_eq!(
                &got_g[ri * row_len..(ri + 1) * row_len],
                &src_rows[si * row_len..(si + 1) * row_len]
            );
        }

        // Verify wrapper fail-closed guards: aliased gather buffers & non-144 KV compact row_bytes.
        let mut guard_batch = dev.batch().unwrap();
        assert!(
            k.encode_gather_rows_f32(&mut guard_batch, &b_src, &b_src, row_len, 16, &[0, 1])
                .is_err(),
            "encode_gather_rows_f32 must reject aliased dst/src buffers"
        );
        // Use 140 (< BONSAI_KV_Q4_ROW_BYTES = 144) so the buffer-size check passes
        // and the dedicated `row_bytes == BONSAI_KV_Q4_ROW_BYTES` guard is isolated.
        assert!(
            k.encode_kv_compact_q4(
                &mut guard_batch,
                &b_kc,
                &b_vc,
                nkv,
                140,
                pos0,
                max_seq,
                &win_path
            )
            .is_err(),
            "encode_kv_compact_q4 must reject non-144-byte rows"
        );
        guard_batch.finish().unwrap();
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "tests greedy top-2, without-replacement 24-bit CDF Q^(1)/Q^(2), and degenerate zero-mass sentinel"
    )]
    fn metal4_twig_draft_tree_select_greedy_and_without_replacement_sampled() {
        let Some((dev, k)) = open_or_skip() else {
            return;
        };
        let vocab = 5000_usize;
        let topk = 16_usize;
        let batch_size = 3_usize;
        let n_blocks = vocab.div_ceil(TOPK_STAGE1_ELEMS);
        let n_cand = n_blocks * topk;

        let mut logits = det_vec(batch_size * vocab, 7301);
        // Row 0: clear distinct peaks so greedy top-1 / top-2 are unambiguous.
        logits[137] = 12.0;
        logits[4102] = 9.5;
        logits[2000] = 8.0;
        // Row 1: two close peaks so sampled child-2 has non-trivial support.
        logits[vocab + 512] = 6.0;
        logits[vocab + 4999] = 5.5;
        // Row 2: degenerate single huge peak so child-2 hits zero-remaining-mass sentinel!
        logits[2 * vocab + 77] = 1000.0;

        let id_map: Vec<u32> = (0..vocab).map(|i| 10_000 + (i as u32) * 3).collect();
        let b_logits = upload_f32(&dev, &logits);
        let b_cv = dev.buffer(batch_size * n_cand * 4).unwrap();
        let b_ci = dev.buffer(batch_size * n_cand * 4).unwrap();
        let mut id_bytes = Vec::with_capacity(vocab * 4);
        for &id in &id_map {
            id_bytes.extend_from_slice(&id.to_le_bytes());
        }
        let b_id_map = dev.buffer(vocab * 4).unwrap();
        b_id_map.upload(&id_bytes).unwrap();
        let b_out_p = dev.buffer(16 * topk * 4).unwrap();
        let b_out_i = dev.buffer(16 * topk * 4).unwrap();
        let b_toks = dev.buffer(16 * 4).unwrap();
        b_toks.upload(&[0xAA_u8; 16 * 4]).unwrap();

        let children = [(3_usize, Some(4_usize)), (5, Some(6)), (7, Some(8))];

        // 1. Greedy dual-child mode (`sampled = false`, `k = 2`): exact distinct top-1 & top-2.
        let mut batch = dev.batch().unwrap();
        k.encode_draft_tree_select_b(
            &mut batch,
            &b_logits,
            &b_cv,
            &b_ci,
            &b_id_map,
            &b_out_p,
            &b_out_i,
            &b_toks,
            vocab,
            2,
            &children,
            42,
            0xDEAD_BEEF,
            false,
            1.0,
        )
        .unwrap();
        batch.finish().unwrap();
        let g_toks = download_u32(&b_toks, 16);
        assert_eq!(g_toks[3], id_map[137]);
        assert_eq!(g_toks[4], id_map[4102]);
        assert_eq!(g_toks[5], id_map[512]);
        assert_eq!(g_toks[6], id_map[4999]);
        assert_eq!(g_toks[7], id_map[77]);
        assert_ne!(g_toks[8], g_toks[7]);

        // 2. Sampled without-replacement mode (`sampled = true`, `k = 16`):
        //    - Row 0 & Row 1: Q^(1) sums identically to 1.0, Q^(2) sums identically to 1.0,
        //      Q^(2)(chosen1) == 0.0, and chosen2 != chosen1!
        //    - Row 2: degenerate peak -> Q^(1) sums to 1.0, Q^(2) writes all-zero sentinel!
        b_out_p.upload(&vec![0xFF_u8; b_out_p.bytes()]).unwrap();
        b_out_i.upload(&vec![0xFF_u8; b_out_i.bytes()]).unwrap();
        let mut batch = dev.batch().unwrap();
        k.encode_draft_tree_select_b(
            &mut batch,
            &b_logits,
            &b_cv,
            &b_ci,
            &b_id_map,
            &b_out_p,
            &b_out_i,
            &b_toks,
            vocab,
            topk,
            &children,
            42,
            0x1234_5678_9ABC_DEF0,
            true,
            0.8,
        )
        .unwrap();
        batch.finish().unwrap();

        let s_toks = download_u32(&b_toks, 16);
        let s_probs = download_f32(&b_out_p, 16 * topk);
        let s_ids = download_u32(&b_out_i, 16 * topk);

        for (c1, c2) in [(3_usize, 4_usize), (5, 6)] {
            let p1 = &s_probs[c1 * topk..(c1 + 1) * topk];
            let i1 = &s_ids[c1 * topk..(c1 + 1) * topk];
            let p2 = &s_probs[c2 * topk..(c2 + 1) * topk];
            let i2 = &s_ids[c2 * topk..(c2 + 1) * topk];
            let sum1: f64 = p1.iter().map(|&x| f64::from(x)).sum();
            let sum2: f64 = p2.iter().map(|&x| f64::from(x)).sum();
            assert_eq!(sum1, 1.0, "Q^(1) at slot {c1} must sum identically to 1.0");
            assert_eq!(sum2, 1.0, "Q^(2) at slot {c2} must sum identically to 1.0");
            assert_ne!(
                s_toks[c1], s_toks[c2],
                "without-replacement children must differ"
            );
            // Verify chosen1 has zero probability in Q^(2) and both chosen tokens have >0 mass.
            let pos1 = i1.iter().position(|&id| id == s_toks[c1]).unwrap();
            assert!(p1[pos1] > 0.0);
            let pos1_in_2 = i2.iter().position(|&id| id == s_toks[c1]).unwrap();
            assert_eq!(p2[pos1_in_2], 0.0, "chosen1 must have 0 mass in Q^(2)");
            let pos2 = i2.iter().position(|&id| id == s_toks[c2]).unwrap();
            assert!(p2[pos2] > 0.0);
        }

        // Degenerate row 2 (slot 7 & 8): Q^(1) puts 1.0 on id_map[77], Q^(2) writes all zeros.
        let p7 = &s_probs[7 * topk..8 * topk];
        let p8 = &s_probs[8 * topk..9 * topk];
        assert_eq!(p7.iter().map(|&x| f64::from(x)).sum::<f64>(), 1.0);
        assert_eq!(s_toks[7], id_map[77]);
        assert!(
            p8.iter().all(|&x| x == 0.0),
            "degenerate child2 must write all-zero sentinel: {p8:?}"
        );
    }

    #[test]
    fn metal_msl32_base_library_compiles_all_entries() -> Result<(), String> {
        let Some((dev, _)) = open_or_skip() else {
            return Ok(());
        };
        let lib32 = dev
            .library(msl::SOURCE, (3, 2))
            .map_err(|e| format!("msl::SOURCE failed at MSL 3.2 (M1-M4 fallback): {e}"))?;
        for &name in msl::ENTRIES {
            let p = lib32
                .raw_pipeline(name)
                .map_err(|e| format!("MSL 3.2 pipeline {name} failed: {e}"))?;
            assert_eq!(p.execution_width, 32, "{name} execution_width");
        }
        Ok(())
    }

    #[test]
    fn metal_lora_matches_f64_oracle() {
        let Some((dev, ops)) = open_or_skip() else {
            return;
        };
        for &(batch_n, in_dim, out_dim, rank) in &[
            (1_usize, 512_usize, 384_usize, 4_usize),
            (1_usize, 1024, 512, 32),
            (16_usize, 768, 512, 64),
            // Odd `in_dim` + non-multiple-of-4 `out_dim` exercises the unaligned
            // scalar fallback path alongside the 128-bit `float4` fast path above.
            (2_usize, 259, 131, 8),
        ] {
            let scale = 16.0_f32 / (rank as f32);
            let x: Vec<f32> = (0..batch_n * in_dim)
                .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02)
                .collect();
            let a_w: Vec<f32> = (0..rank * in_dim)
                .map(|i| (((i * 19) % 89) as f32 - 44.0) * 0.015)
                .collect();
            let b_w: Vec<f32> = (0..out_dim * rank)
                .map(|i| (((i * 23) % 83) as f32 - 41.0) * 0.015)
                .collect();
            let y0: Vec<f32> = (0..batch_n * out_dim)
                .map(|i| (((i * 11) % 53) as f32 - 26.0) * 0.05)
                .collect();

            let pair = crate::lora::LoraPair {
                layer: 0,
                target: crate::lora::LoraTarget::QProj,
                rank,
                in_dim,
                out_dim,
                scale,
                a: a_w.clone(),
                b: b_w.clone(),
            };
            let mut y_ref = y0.clone();
            crate::lora::lora_apply_ref_f64(&pair, &x, &mut y_ref, batch_n).unwrap();

            let buf_x = upload_f32(&dev, &x);
            let buf_a = upload_f32(&dev, &a_w);
            let buf_b = upload_f32(&dev, &b_w);
            let buf_h = dev.buffer(batch_n * rank * 4).unwrap();
            let buf_y = upload_f32(&dev, &y0);

            let mut cmd = dev.batch().unwrap();
            ops.encode_lora_add_f32(
                &mut cmd, &buf_x, &buf_a, &buf_b, &buf_h, &buf_y, batch_n, in_dim, out_dim, rank,
                scale,
            )
            .unwrap();
            cmd.finish().unwrap();

            let y_gpu = download_f32(&buf_y, batch_n * out_dim);
            assert!(
                y_gpu.iter().all(|v| v.is_finite()),
                "Metal LoRA produced non-finite output for B={batch_n} in={in_dim} out={out_dim} r={rank}"
            );
            let max_err = y_gpu
                .iter()
                .zip(y_ref.iter())
                .map(|(g, r)| (g - r).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-4,
                "Metal LoRA mismatch for B={batch_n} in={in_dim} out={out_dim} r={rank}: max_err={max_err}"
            );

            // Zero-B identity: zero B weights must leave y bit-exact with y0.
            let buf_b_zero = upload_f32(&dev, &vec![0.0_f32; out_dim * rank]);
            let buf_y_zero = upload_f32(&dev, &y0);
            let mut cmd_z = dev.batch().unwrap();
            ops.encode_lora_add_f32(
                &mut cmd_z,
                &buf_x,
                &buf_a,
                &buf_b_zero,
                &buf_h,
                &buf_y_zero,
                batch_n,
                in_dim,
                out_dim,
                rank,
                scale,
            )
            .unwrap();
            cmd_z.finish().unwrap();
            let y_zero_gpu = download_f32(&buf_y_zero, batch_n * out_dim);
            assert!(
                y_zero_gpu
                    .iter()
                    .zip(y0.iter())
                    .all(|(g, orig)| g.to_bits() == orig.to_bits()),
                "Metal LoRA zero-B identity failed for B={batch_n} in={in_dim} out={out_dim} r={rank}"
            );
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "combined oracle check for FWHT modes, Q2_K, Q3_K, TQ1_0 GEMV/MPP32, and F16 GDN gates"
    )]
    fn metal_tq1_q2k_q3k_f16_and_explicit_post_fwht_match_cpu_f64_oracles() {
        use crate::gdn::ptq1::{
            dequantize_row_q2_k, f16_to_f32, hadamard_forward_with_mode, q3_k_gemv_ref,
            quantize_block_tq1_0, tq1_0_gemv_ref,
        };

        let Some((dev, ops)) = open_or_skip() else {
            return;
        };
        let mut seed = 0x71a4_0001_u64;
        let next_f32 = |s: &mut u64| -> f32 {
            *s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (((*s >> 40) as f32) / ((1_u32 << 24) as f32) - 0.5) * 2.0
        };
        let next_u8 = |s: &mut u64| -> u8 {
            *s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (*s >> 56) as u8
        };

        // 1. FWHT_1024 all 3 sign modes + gdn_v_perm (ExplicitPost + gdn_v_perm!)
        for (width, gdn_perm) in [(2048_usize, None), (6144, Some((128, 16, 3)))] {
            let bs = 3_usize;
            let x: Vec<f32> = (0..bs * width).map(|_| next_f32(&mut seed)).collect();
            let signs: Vec<f32> = (0..width)
                .map(|_| {
                    if next_u8(&mut seed) & 1 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                })
                .collect();
            let buf_x = upload_f32(&dev, &x);
            let buf_s = upload_f32(&dev, &signs);
            let buf_out = dev.buffer(bs * width * 4).unwrap();
            for mode in [
                HadamardSignMode::Identity,
                HadamardSignMode::Explicit,
                HadamardSignMode::ExplicitPost,
            ] {
                let mut cmd = dev.batch().unwrap();
                ops.encode_fwht_1024_mode_b(
                    &mut cmd, &buf_x, &buf_s, &buf_out, width, bs, mode, gdn_perm,
                )
                .unwrap();
                cmd.finish().unwrap();
                let got = download_f32(&buf_out, bs * width);
                for b in 0..bs {
                    let want = hadamard_forward_with_mode(
                        &x[b * width..(b + 1) * width],
                        &signs,
                        gdn_perm,
                        mode,
                    )
                    .unwrap();
                    let err = got[b * width..(b + 1) * width]
                        .iter()
                        .zip(&want)
                        .map(|(a, c)| (a - c).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(err < 1e-5, "metal fwht mode={mode:?} b={b} err={err}");
                }
            }
        }

        // 2. Q2_K batched embedding lookup (including OOB zero row)
        {
            let vocab = 17_usize;
            let hid = 1024_usize;
            let nb = hid / QK_K;
            let rb = nb * Q2_K_BLOCK_BYTES;
            let mut raw = vec![0_u8; vocab * rb];
            for r in 0..vocab {
                for b in 0..nb {
                    let off = r * rb + b * Q2_K_BLOCK_BYTES;
                    for byte in &mut raw[off..off + 80] {
                        *byte = next_u8(&mut seed);
                    }
                    let d_b = f32_to_f16(0.01 + next_f32(&mut seed).abs() * 0.2);
                    let dm_b = f32_to_f16(0.005 + next_f32(&mut seed).abs() * 0.1);
                    raw[off + 80..off + 82].copy_from_slice(&d_b.to_le_bytes());
                    raw[off + 82..off + 84].copy_from_slice(&dm_b.to_le_bytes());
                }
            }
            let toks = [0_u32, 5, 16, 999];
            let buf_w = dev.buffer(raw.len()).unwrap();
            buf_w.upload(&raw).unwrap();
            let buf_out = dev.buffer(toks.len() * hid * 4).unwrap();
            let mut cmd = dev.batch().unwrap();
            ops.encode_embed_q2_k_b(&mut cmd, &buf_w, &buf_out, &toks, vocab, hid)
                .unwrap();
            cmd.finish().unwrap();
            let got = download_f32(&buf_out, toks.len() * hid);
            for (bi, &t) in toks.iter().enumerate() {
                let row = &got[bi * hid..(bi + 1) * hid];
                if (t as usize) >= vocab {
                    assert!(row.iter().all(|&v| v == 0.0));
                } else {
                    let want =
                        dequantize_row_q2_k(&raw[t as usize * rb..(t as usize + 1) * rb], hid)
                            .unwrap();
                    let err = row
                        .iter()
                        .zip(&want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(err < 1e-6, "metal q2_k tid={t} err={err}");
                }
            }
        }

        // 3. Q3_K batched GEMV (non-multiple-of-4 rows)
        {
            let rows = 131_usize;
            let k = 1024_usize;
            let bs = 4_usize;
            let nb = k / QK_K;
            let rb = nb * Q3_K_BLOCK_BYTES;
            let mut raw = vec![0_u8; rows * rb];
            for r in 0..rows {
                for b in 0..nb {
                    let off = r * rb + b * Q3_K_BLOCK_BYTES;
                    for byte in &mut raw[off..off + 108] {
                        *byte = next_u8(&mut seed);
                    }
                    let d_b = f32_to_f16(0.002 + next_f32(&mut seed).abs() * 0.05);
                    raw[off + 108..off + 110].copy_from_slice(&d_b.to_le_bytes());
                }
            }
            let x: Vec<f32> = (0..bs * k).map(|_| next_f32(&mut seed)).collect();
            let buf_w = dev.buffer(raw.len()).unwrap();
            buf_w.upload(&raw).unwrap();
            let buf_x = upload_f32(&dev, &x);
            let buf_y = dev.buffer(bs * rows * 4).unwrap();
            let mut cmd = dev.batch().unwrap();
            ops.encode_q3_k_gemv_b(&mut cmd, &buf_w, &buf_x, &buf_y, rows, k, bs)
                .unwrap();
            cmd.finish().unwrap();
            let got = download_f32(&buf_y, bs * rows);
            for b in 0..bs {
                let want = q3_k_gemv_ref(&raw, rows, k, &x[b * k..(b + 1) * k]).unwrap();
                let err = got[b * rows..(b + 1) * rows]
                    .iter()
                    .zip(&want)
                    .map(|(a, c)| (a - c).abs())
                    .fold(0.0_f32, f32::max);
                let mag = want.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
                assert!(err / mag < 1e-5, "metal q3_k b={b} err={err} mag={mag}");
            }
        }

        // 4. TQ1_0 GEMV (FP32 exact) AND Metal 4 MPP GEMM (B = 1, 7, 17, 32)
        {
            let rows = 133_usize;
            let k = 1280_usize;
            let nb = k / QK_K;
            let mut raw = Vec::with_capacity(rows * nb * TQ1_0_BLOCK_BYTES);
            for _ in 0..rows * nb {
                let mut blk = [0.0_f32; QK_K];
                for v in &mut blk {
                    *v = next_f32(&mut seed);
                }
                raw.extend_from_slice(&quantize_block_tq1_0(&blk));
            }
            let buf_w = dev.buffer(raw.len()).unwrap();
            buf_w.upload(&raw).unwrap();
            for bs in [1_usize, 7, 17, 32] {
                let x: Vec<f32> = (0..bs * k).map(|_| next_f32(&mut seed)).collect();
                let buf_x = upload_f32(&dev, &x);
                let buf_y_v = dev.buffer(bs * rows * 4).unwrap();
                let buf_y_m = dev.buffer(bs * rows * 4).unwrap();
                let mut cmd = dev.batch().unwrap();
                ops.encode_tq1_0_gemv_b(&mut cmd, &buf_w, &buf_x, &buf_y_v, rows, k, bs)
                    .unwrap();
                ops.encode_tq1_0_gemm_b(&mut cmd, &buf_w, &buf_x, &buf_y_m, rows, k, bs)
                    .unwrap();
                cmd.finish().unwrap();
                let got_v = download_f32(&buf_y_v, bs * rows);
                let got_m = download_f32(&buf_y_m, bs * rows);
                for b in 0..bs {
                    let want = tq1_0_gemv_ref(&raw, rows, k, &x[b * k..(b + 1) * k]).unwrap();
                    let err_v = got_v[b * rows..(b + 1) * rows]
                        .iter()
                        .zip(&want)
                        .map(|(a, c)| (a - c).abs())
                        .fold(0.0_f32, f32::max);
                    let mag = want.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
                    assert!(
                        err_v / mag < 1e-5,
                        "metal tq1 gemv bs={bs} b={b} err={err_v}"
                    );
                    let err_m = got_m[b * rows..(b + 1) * rows]
                        .iter()
                        .zip(&want)
                        .map(|(a, c)| (a - c).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        err_m / mag < 2e-3,
                        "metal tq1 gemm bs={bs} b={b} err={err_m} mag={mag}"
                    );
                }
            }
        }

        // 5. Native-F16 ssm_alpha/ssm_beta decay & beta gates
        {
            let nv = 48_usize;
            let hid = 1024_usize;
            let bs = 4_usize;
            let mut wa_b = Vec::with_capacity(nv * hid * 2);
            let mut wb_b = Vec::with_capacity(nv * hid * 2);
            let mut wa_f = Vec::with_capacity(nv * hid);
            let mut wb_f = Vec::with_capacity(nv * hid);
            for _ in 0..nv * hid {
                let ab = f32_to_f16(next_f32(&mut seed) * 0.05);
                let bb = f32_to_f16(next_f32(&mut seed) * 0.05);
                wa_b.extend_from_slice(&ab.to_le_bytes());
                wb_b.extend_from_slice(&bb.to_le_bytes());
                wa_f.push(f16_to_f32(ab));
                wb_f.push(f16_to_f32(bb));
            }
            let x: Vec<f32> = (0..bs * hid).map(|_| next_f32(&mut seed)).collect();
            let ssm_a: Vec<f32> = (0..nv)
                .map(|_| -(0.1 + next_f32(&mut seed).abs()))
                .collect();
            let dt_b: Vec<f32> = (0..nv).map(|_| next_f32(&mut seed) * 0.5).collect();
            let b_wa = dev.buffer(wa_b.len()).unwrap();
            b_wa.upload(&wa_b).unwrap();
            let b_wb = dev.buffer(wb_b.len()).unwrap();
            b_wb.upload(&wb_b).unwrap();
            let b_x = upload_f32(&dev, &x);
            let b_a = upload_f32(&dev, &ssm_a);
            let b_dt = upload_f32(&dev, &dt_b);
            let b_dec = dev.buffer(bs * nv * 4).unwrap();
            let b_bet = dev.buffer(bs * nv * 4).unwrap();
            let mut cmd = dev.batch().unwrap();
            ops.encode_gdn_alpha_beta_decay_f16_b(
                &mut cmd, &b_wa, &b_wb, &b_x, &b_a, &b_dt, &b_dec, &b_bet, nv, hid, bs,
            )
            .unwrap();
            cmd.finish().unwrap();
            let got_d = download_f32(&b_dec, bs * nv);
            let got_b = download_f32(&b_bet, bs * nv);
            for b in 0..bs {
                for h in 0..nv {
                    let mut da = 0.0_f64;
                    let mut db = 0.0_f64;
                    for i in 0..hid {
                        let xv = f64::from(x[b * hid + i]);
                        da += f64::from(wa_f[h * hid + i]) * xv;
                        db += f64::from(wb_f[h * hid + i]) * xv;
                    }
                    let x_sp = da + f64::from(dt_b[h]);
                    let sp = x_sp.max(0.0) + (-x_sp.abs()).exp().ln_1p();
                    let want_d = (f64::from(ssm_a[h]) * sp).exp() as f32;
                    let want_b = sigmoid_f64(db) as f32;
                    assert!((got_d[b * nv + h] - want_d).abs() < 1e-5);
                    assert!((got_b[b * nv + h] - want_b).abs() < 1e-5);
                }
            }
        }
    }
}
