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
use super::ptq1::{FWHT_BLOCK, PTQ1_0_BLOCK_BYTES, Q4_0_BLOCK_BYTES, QK_PTQ1_0, QK4_0};
use crate::Refusal;
use crate::ffi::metal::{Arg, Buffer, Device, Pipeline, RawDispatch};
use crate::inkling2::shape;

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

/// Compiled Metal 4 compute pipelines for all 11 GDN + Bonsai 2.5 ternary
/// kernels in [`msl::SOURCE`].
#[derive(Debug)]
pub struct GdnMetalKernels {
    pipes: Vec<Pipeline>,
}

impl GdnMetalKernels {
    /// Compile [`msl::SOURCE`] at MSL 4.0 (fast-math disabled) and build every
    /// pipeline in [`msl::ENTRIES`].
    ///
    /// # Errors
    ///
    /// `Metal` if compilation or pipeline creation fails.
    pub fn compile(device: &Device) -> Result<Self, Refusal> {
        let lib = device.library(msl::SOURCE, (4, 0))?;
        let pipes = msl::ENTRIES
            .iter()
            .map(|&name| lib.raw_pipeline(name))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { pipes })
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

        let params = pack_u32s(&[u32_of(nk)?, u32_of(nv)?, u32_of(head_dim)?]);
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
        let groups = u32_of(rows.div_ceil(4))?;
        device.run_batch(&[RawDispatch {
            pipeline: self.pipe(Q4_GEMV)?,
            grid: [groups, 1, 1],
            block: [128, 1, 1],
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
            block: [32, 1, 1],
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
        f32_to_f16, fwht_1024_inplace, hadamard_forward, hadamard_inverse, ptq1_0_gemv_ref,
        q4_0_gemv_ref, quantize_block_ptq1_0,
    };
    use crate::gdn::reference::{
        GdnState, gated_q_split_norm_rope, gdn_conv_silu_step, gdn_norm_gate, gdn_qk_l2norm,
        gdn_recurrence_step, moe_route_topk_softmax, rmsnorm_row, silu_f64,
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
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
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
        let Ok(dev) = Device::open() else {
            return None;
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
}
