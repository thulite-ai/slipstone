//! Pure-Rust Apple Silicon Metal 4 MSL inference engine for **Nanbeige4.3-3B /
//! Thulite 3B** (parameter-free looped Transformer) and **DFlash2**
//! block-diffusion speculative drafter.
//!
//! Zero Xcode, zero external crates, zero build scripts, safe Rust.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::chunks_exact_to_as_chunks,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "tensor shapes are validated at GGUF load; layer dispatch follows Nanbeige/DFlash2 spec"
)]

use std::path::Path;

use super::config::{DFlash2GgufConfig, NanbeigeConfig, NanbeigeKvQuant};
use super::msl;
use super::quant::{
    GGML_Q4_K_BLOCK_BYTES, GGML_Q5_K_BLOCK_BYTES, GGML_Q6_K_BLOCK_BYTES, GGML_Q8_0_BLOCK_BYTES,
    GgmlQuantKind, GgmlQuantMatrix, QK_K, QK8_0, read_gguf_f32_vec,
};
use super::tok::NanbeigeTokenizer;
use super::{
    DraftSlotProposal, NanbeigeKvSnapshot, dflash2_selector_sample_host,
    dflash2_selector_walk_host, open_pinned_gguf, verify_and_fingerprint_pinned_gguf,
};
use crate::Refusal;
use crate::ffi::metal::{Arg, Buffer, CommandBatch, Device, Pipeline, RawDispatch};
use crate::gdn::metal::rope_cos_sin_batch_bytes;
use crate::inkling2::shape;

/// Maximum batch width for unified quantized GEMM kernels (`B = 1..=8`).
pub const MAX_METAL_BATCH: usize = 8;

/// Split-K partitions for single-token / small-batch decode attention.
const ATTN_SPLITS_DECODE: usize = 16;

/// Split-K partitions for batched prefill / verify attention.
const ATTN_SPLITS_PREFILL: usize = 4;

/// Number of Stage-1 reduction blocks for finite-only Argmax.
const ARGMAX_BLOCKS: usize = 256;

/// Number of Stage-1 reduction blocks for finite-only Top-16 per draft slot.
const TOPK16_BLOCKS: usize = 64;

// Pipeline index constants matching `msl::ENTRIES`.
const EMBED_Q4K: usize = 0;
const EMBED_Q5K: usize = 1;
const EMBED_Q6K: usize = 2;
const EMBED_Q8_0: usize = 3;
const EMBED_F16: usize = 4;
const EMBED_BF16: usize = 5;
const GEMV_Q4K: usize = 6;
const GEMV_Q5K: usize = 7;
const GEMV_Q6K: usize = 8;
const GEMV_Q8_0: usize = 9;
const GEMV_F16: usize = 10;
const GEMV_BF16: usize = 11;
const GEMM_Q4K_SGH: usize = 12;
const GEMM_Q5K_SGH: usize = 13;
const GEMM_Q6K_SGH: usize = 14;
const GEMM_Q8_0_SGH: usize = 15;
const GEMM_F16: usize = 16;
const GEMM_BF16: usize = 17;
const RMSNORM: usize = 18;
const ADD_RMSNORM: usize = 19;
const ADD: usize = 20;
const SWIGLU: usize = 21;
const ROPE_KV_NORM: usize = 22;
const HEAD_NORM_ROPE_NEOX_KV: usize = 23;
const GQA_SPLITK: usize = 24;
const GQA_COMBINE: usize = 25;
const COPY_TAP: usize = 26;
const COPY_ROWS: usize = 27;
const DFLASH2_CONV: usize = 28;
const ARGMAX_STAGE1: usize = 29;
const ARGMAX_STAGE2: usize = 30;
const TOPK16_STAGE1: usize = 31;
const TOPK16_STAGE2: usize = 32;
const LORA_PROJECT_A: usize = 33;
const LORA_PROJECT_B_ADD: usize = 34;
const ROPE_KV_NORM_Q8_0: usize = 35;
const GQA_SPLITK_Q8_0: usize = 36;

fn u32_of(v: usize) -> Result<u32, Refusal> {
    u32::try_from(v).map_err(|_| Refusal::Size)
}

fn pack_u32s(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn upload_f32_buf(dev: &Device, xs: &[f32], total_bytes: &mut usize) -> Result<Buffer, Refusal> {
    let mut bytes = Vec::with_capacity(xs.len().checked_mul(4).ok_or(Refusal::Size)?);
    for &v in xs {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let buf = dev.buffer(bytes.len())?;
    buf.upload(&bytes)?;
    *total_bytes = total_bytes.saturating_add(buf.bytes());
    Ok(buf)
}

fn alloc_buf(dev: &Device, bytes: usize, total_bytes: &mut usize) -> Result<Buffer, Refusal> {
    let buf = dev.buffer(bytes.max(4))?;
    *total_bytes = total_bytes.saturating_add(buf.bytes());
    Ok(buf)
}

fn alloc_zeroed(dev: &Device, bytes: usize, total_bytes: &mut usize) -> Result<Buffer, Refusal> {
    let buf = alloc_buf(dev, bytes, total_bytes)?;
    buf.zero()?;
    Ok(buf)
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

/// Device-resident quantized weight matrix in native GGML block layout on Metal.
#[derive(Debug)]
pub struct MetalQuantMatrix {
    /// GGML quantization type.
    pub kind: GgmlQuantKind,
    /// Output rows (`out_dim`).
    pub rows: usize,
    /// Input columns (`in_dim`).
    pub cols: usize,
    /// Packed Metal buffer containing raw GGML blocks.
    pub buf: Buffer,
}

impl MetalQuantMatrix {
    /// Upload a host [`GgmlQuantMatrix`] into a Metal device buffer.
    ///
    /// # Errors
    /// Returns [`Refusal`] on Metal allocation or upload failure.
    pub fn upload(
        dev: &Device,
        host: &GgmlQuantMatrix,
        total_bytes: &mut usize,
    ) -> Result<Self, Refusal> {
        if host.kind == GgmlQuantKind::F32 {
            return Err(shape(
                "nanbeige metal upload",
                "F32 matrix weights are unsupported on Metal",
            ));
        }
        let buf = dev.buffer(host.bytes.len())?;
        buf.upload(&host.bytes)?;
        *total_bytes = total_bytes.saturating_add(buf.bytes());
        Ok(Self {
            kind: host.kind,
            rows: host.rows,
            cols: host.cols,
            buf,
        })
    }

    fn expected_bytes(&self) -> Option<usize> {
        let row_bytes = match self.kind {
            GgmlQuantKind::Q4K => self
                .cols
                .checked_div(QK_K)?
                .checked_mul(GGML_Q4_K_BLOCK_BYTES)?,
            GgmlQuantKind::Q5K => self
                .cols
                .checked_div(QK_K)?
                .checked_mul(GGML_Q5_K_BLOCK_BYTES)?,
            GgmlQuantKind::Q6K => self
                .cols
                .checked_div(QK_K)?
                .checked_mul(GGML_Q6_K_BLOCK_BYTES)?,
            GgmlQuantKind::Q8_0 => self
                .cols
                .checked_div(QK8_0)?
                .checked_mul(GGML_Q8_0_BLOCK_BYTES)?,
            GgmlQuantKind::F16 | GgmlQuantKind::Bf16 => self.cols.checked_mul(2)?,
            GgmlQuantKind::F32 => self.cols.checked_mul(4)?,
        };
        self.rows.checked_mul(row_bytes)
    }
}

/// Compiled Metal compute pipelines for all 33 Nanbeige + DFlash2 MSL kernels.
#[derive(Debug)]
pub struct NanbeigeMetalKernels {
    pipes: Vec<Pipeline>,
}

impl NanbeigeMetalKernels {
    /// Compile [`msl::SOURCE`] once (MSL 4.0 on Apple 10+ / Metal 4, falling
    /// back to MSL 3.2 on earlier Apple Silicon) with fast-math disabled.
    ///
    /// # Errors
    /// Returns [`Refusal`] if library compilation or pipeline creation fails.
    pub fn compile(dev: &Device) -> Result<Self, Refusal> {
        let supports_m4 = dev
            .words()
            .is_ok_and(|w| w.metal_family >= 4 && w.apple_family >= 10);
        let lib = if supports_m4 {
            match dev.library(msl::SOURCE, (4, 0)) {
                Ok(l) => l,
                Err(_) => dev.library(msl::SOURCE, (3, 2))?,
            }
        } else {
            dev.library(msl::SOURCE, (3, 2))?
        };
        let pipes = msl::ENTRIES
            .iter()
            .map(|&name| {
                let p = lib.raw_pipeline(name)?;
                if p.execution_width != 32 {
                    return Err(shape(
                        "nanbeige_metal_compile",
                        format!(
                            "kernel {name} has threadExecutionWidth {}, expected 32",
                            p.execution_width
                        ),
                    ));
                }
                Ok(p)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { pipes })
    }

    fn pipe(&self, idx: usize) -> Result<&Pipeline, Refusal> {
        self.pipes.get(idx).ok_or(Refusal::Size)
    }

    /// Quantized embedding lookup into `out` starting at byte offset `out_off`.
    pub fn embed_lookup_at(
        &self,
        cb: &mut CommandBatch<'_>,
        table: &MetalQuantMatrix,
        toks: &Buffer,
        out: &Buffer,
        out_off: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "nb_embed";
        if batch == 0 || batch > MAX_METAL_BATCH {
            return Err(shape(kn, format!("invalid batch {batch}")));
        }
        check_bytes(kn, "table", table.expected_bytes(), table.buf.bytes())?;
        check_bytes(kn, "toks", batch.checked_mul(4), toks.bytes())?;
        check_bytes(
            kn,
            "out",
            batch
                .checked_mul(table.cols)
                .and_then(|v| v.checked_mul(4))
                .and_then(|v| v.checked_add(out_off)),
            out.bytes(),
        )?;
        let idx = match table.kind {
            GgmlQuantKind::Q4K => EMBED_Q4K,
            GgmlQuantKind::Q5K => EMBED_Q5K,
            GgmlQuantKind::Q6K => EMBED_Q6K,
            GgmlQuantKind::Q8_0 => EMBED_Q8_0,
            GgmlQuantKind::F16 => EMBED_F16,
            GgmlQuantKind::Bf16 => EMBED_BF16,
            GgmlQuantKind::F32 => {
                return Err(shape(kn, "F32 quantized embedding kernel not used"));
            }
        };
        let params = pack_u32s(&[u32_of(table.cols)?, u32_of(table.rows)?, u32_of(batch)?]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(idx)?,
            grid: [u32_of(table.cols.div_ceil(256))?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(&table.buf),
                Arg::Buffer(toks),
                Arg::BufferOffset(out, out_off),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Quantized embedding lookup (`[batch]` u32 token IDs -> `[batch, cols]` f32).
    pub fn embed_lookup(
        &self,
        cb: &mut CommandBatch<'_>,
        table: &MetalQuantMatrix,
        toks: &Buffer,
        out: &Buffer,
        batch: usize,
    ) -> Result<(), Refusal> {
        self.embed_lookup_at(cb, table, toks, out, 0, batch)
    }

    /// Unified 1..8-token batched quantized GEMM: `y[bi, r] = dot(W[r], x[bi])`.
    pub fn gemm(
        &self,
        cb: &mut CommandBatch<'_>,
        w: &MetalQuantMatrix,
        x: &Buffer,
        y: &Buffer,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "nb_gemm";
        if batch == 0 || batch > MAX_METAL_BATCH {
            return Err(shape(kn, format!("invalid batch {batch}")));
        }
        check_bytes(kn, "w", w.expected_bytes(), w.buf.bytes())?;
        check_bytes(
            kn,
            "x",
            batch.checked_mul(w.cols).and_then(|v| v.checked_mul(4)),
            x.bytes(),
        )?;
        check_bytes(
            kn,
            "y",
            batch.checked_mul(w.rows).and_then(|v| v.checked_mul(4)),
            y.bytes(),
        )?;
        let (idx, groups) = if batch == 1 {
            let i = match w.kind {
                GgmlQuantKind::Q4K => GEMV_Q4K,
                GgmlQuantKind::Q5K => GEMV_Q5K,
                GgmlQuantKind::Q6K => GEMV_Q6K,
                GgmlQuantKind::Q8_0 => GEMV_Q8_0,
                GgmlQuantKind::F16 => GEMV_F16,
                GgmlQuantKind::Bf16 => GEMV_BF16,
                GgmlQuantKind::F32 => {
                    return Err(shape(kn, "F32 quantized GEMM kernel not used"));
                }
            };
            (i, w.rows.div_ceil(4))
        } else {
            match w.kind {
                GgmlQuantKind::Q4K => (GEMM_Q4K_SGH, w.rows.div_ceil(64)),
                GgmlQuantKind::Q5K => (GEMM_Q5K_SGH, w.rows.div_ceil(64)),
                GgmlQuantKind::Q6K => (GEMM_Q6K_SGH, w.rows.div_ceil(64)),
                GgmlQuantKind::Q8_0 => (GEMM_Q8_0_SGH, w.rows.div_ceil(64)),
                GgmlQuantKind::F16 => (GEMM_F16, w.rows.div_ceil(4)),
                GgmlQuantKind::Bf16 => (GEMM_BF16, w.rows.div_ceil(4)),
                GgmlQuantKind::F32 => {
                    return Err(shape(kn, "F32 quantized GEMM kernel not used"));
                }
            }
        };
        let params = pack_u32s(&[u32_of(w.rows)?, u32_of(w.cols)?, u32_of(batch)?]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(idx)?,
            grid: [u32_of(groups)?, 1, 1],
            block: [128, 1, 1],
            args: &[
                Arg::Buffer(&w.buf),
                Arg::Buffer(x),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Row-wise RMSNorm: `y[bi] = x[bi] * rsqrt(mean(x[bi]^2) + eps) * w`.
    pub fn rmsnorm(
        &self,
        cb: &mut CommandBatch<'_>,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        dim: usize,
        batch: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "nb_rmsnorm";
        check_bytes(
            kn,
            "x",
            batch.checked_mul(dim).and_then(|v| v.checked_mul(4)),
            x.bytes(),
        )?;
        check_bytes(kn, "w", dim.checked_mul(4), w.bytes())?;
        check_bytes(
            kn,
            "y",
            batch.checked_mul(dim).and_then(|v| v.checked_mul(4)),
            y.bytes(),
        )?;
        let params = pack_u32s(&[u32_of(dim)?, u32_of(batch)?, eps.to_bits()]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(RMSNORM)?,
            grid: [u32_of(batch)?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(x),
                Arg::Buffer(w),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Fused `hidden += resid; normed = rmsnorm(hidden, w, eps)` with per-buffer byte offsets.
    pub fn add_rmsnorm_at(
        &self,
        cb: &mut CommandBatch<'_>,
        hidden: &Buffer,
        h_off: usize,
        resid: &Buffer,
        r_off: usize,
        w: &Buffer,
        normed: &Buffer,
        n_off: usize,
        dim: usize,
        batch: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "nb_add_rmsnorm";
        let need = batch.checked_mul(dim).and_then(|v| v.checked_mul(4));
        check_bytes(
            kn,
            "hidden",
            need.and_then(|v| v.checked_add(h_off)),
            hidden.bytes(),
        )?;
        check_bytes(
            kn,
            "resid",
            need.and_then(|v| v.checked_add(r_off)),
            resid.bytes(),
        )?;
        check_bytes(kn, "w", dim.checked_mul(4), w.bytes())?;
        check_bytes(
            kn,
            "normed",
            need.and_then(|v| v.checked_add(n_off)),
            normed.bytes(),
        )?;
        let params = pack_u32s(&[u32_of(dim)?, u32_of(batch)?, eps.to_bits()]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(ADD_RMSNORM)?,
            grid: [u32_of(batch)?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::BufferOffset(hidden, h_off),
                Arg::BufferOffset(resid, r_off),
                Arg::Buffer(w),
                Arg::BufferOffset(normed, n_off),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Fused `hidden += resid; normed = rmsnorm(hidden, w, eps)`.
    pub fn add_rmsnorm(
        &self,
        cb: &mut CommandBatch<'_>,
        hidden: &Buffer,
        resid: &Buffer,
        w: &Buffer,
        normed: &Buffer,
        dim: usize,
        batch: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        self.add_rmsnorm_at(cb, hidden, 0, resid, 0, w, normed, 0, dim, batch, eps)
    }

    /// Elementwise `dst[i] += src[i]`.
    pub fn add(
        &self,
        cb: &mut CommandBatch<'_>,
        dst: &Buffer,
        src: &Buffer,
        n: usize,
    ) -> Result<(), Refusal> {
        let kn = "nb_add";
        check_bytes(kn, "dst", n.checked_mul(4), dst.bytes())?;
        check_bytes(kn, "src", n.checked_mul(4), src.bytes())?;
        let params = pack_u32s(&[u32_of(n)?]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(ADD)?,
            grid: [u32_of(n.div_ceil(256))?, 1, 1],
            block: [256, 1, 1],
            args: &[Arg::Buffer(dst), Arg::Buffer(src), Arg::Bytes(&params)],
            threadgroup_mem: &[],
        })
    }

    /// SwiGLU: `out = silu(gate) * up`.
    pub fn swiglu(
        &self,
        cb: &mut CommandBatch<'_>,
        gate: &Buffer,
        up: &Buffer,
        out: &Buffer,
        ffn: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "nb_swiglu";
        let total = ffn.checked_mul(batch).ok_or(Refusal::Size)?;
        let need = total.checked_mul(4);
        check_bytes(kn, "gate", need, gate.bytes())?;
        check_bytes(kn, "up", need, up.bytes())?;
        check_bytes(kn, "out", need, out.bytes())?;
        let params = pack_u32s(&[u32_of(ffn)?, u32_of(batch)?]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(SWIGLU)?,
            grid: [u32_of(total.div_ceil(256))?, 1, 1],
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

    /// Target Nanbeige `NORM` interleaved RoPE `(2i, 2i+1)` + FP16 KV store with byte offsets.
    pub fn rope_kv_norm_at(
        &self,
        cb: &mut CommandBatch<'_>,
        q: &Buffer,
        q_off: usize,
        k: &Buffer,
        k_off: usize,
        v: &Buffer,
        v_off: usize,
        k_cache: &Buffer,
        v_cache: &Buffer,
        cos_sin: &Buffer,
        cs_off: usize,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_idx: usize,
        ctx_cap: usize,
        pos0: usize,
    ) -> Result<(), Refusal> {
        let kn = "nb_rope_kv_norm";
        let half_d = head_dim / 2;
        if head_dim == 0 || !head_dim.is_multiple_of(2) || half_d > 256 {
            return Err(shape(kn, format!("unsupported head_dim {head_dim}")));
        }
        let q_need = batch
            .checked_mul(n_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| v.checked_add(q_off));
        let kv_need = batch
            .checked_mul(n_kv_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .and_then(|v| v.checked_mul(4));
        check_bytes(kn, "q", q_need, q.bytes())?;
        check_bytes(
            kn,
            "k",
            kv_need.and_then(|x| x.checked_add(k_off)),
            k.bytes(),
        )?;
        check_bytes(
            kn,
            "v",
            kv_need.and_then(|x| x.checked_add(v_off)),
            v.bytes(),
        )?;
        check_bytes(
            kn,
            "cos_sin",
            batch
                .checked_mul(half_d)
                .and_then(|x| x.checked_mul(8))
                .and_then(|x| x.checked_add(cs_off)),
            cos_sin.bytes(),
        )?;
        let params = pack_u32s(&[
            u32_of(batch)?,
            u32_of(n_heads)?,
            u32_of(n_kv_heads)?,
            u32_of(head_dim)?,
            u32_of(layer_idx)?,
            u32_of(ctx_cap)?,
            u32_of(pos0)?,
        ]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(ROPE_KV_NORM)?,
            grid: [u32_of(n_heads + n_kv_heads)?, u32_of(batch)?, 1],
            block: [u32_of(half_d)?, 1, 1],
            args: &[
                Arg::BufferOffset(q, q_off),
                Arg::BufferOffset(k, k_off),
                Arg::BufferOffset(v, v_off),
                Arg::Buffer(k_cache),
                Arg::Buffer(v_cache),
                Arg::BufferOffset(cos_sin, cs_off),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Target Nanbeige `NORM` interleaved RoPE `(2i, 2i+1)` + FP16 KV store.
    pub fn rope_kv_norm(
        &self,
        cb: &mut CommandBatch<'_>,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        cos_sin: &Buffer,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_idx: usize,
        ctx_cap: usize,
        pos0: usize,
    ) -> Result<(), Refusal> {
        self.rope_kv_norm_at(
            cb, q, 0, k, 0, v, 0, k_cache, v_cache, cos_sin, 0, batch, n_heads, n_kv_heads,
            head_dim, layer_idx, ctx_cap, pos0,
        )
    }

    /// Interleaved `NORM` RoPE `(2i, 2i+1)` on Q/K + symmetric `Q8_0` KV cache store with byte offsets.
    pub fn rope_kv_norm_q8_0_at(
        &self,
        cb: &mut CommandBatch<'_>,
        q: &Buffer,
        q_off: usize,
        k: &Buffer,
        k_off: usize,
        v: &Buffer,
        v_off: usize,
        k_cache: &Buffer,
        v_cache: &Buffer,
        cos_sin: &Buffer,
        cs_off: usize,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_idx: usize,
        ctx_cap: usize,
        pos0: usize,
    ) -> Result<(), Refusal> {
        let kn = "nb_rope_kv_norm_q8_0";
        if head_dim != 128 {
            return Err(shape(
                kn,
                format!("unsupported head_dim {head_dim} for Q8_0 KV (expected 128)"),
            ));
        }
        let half_d = head_dim / 2;
        let q_need = batch
            .checked_mul(n_heads)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(|x| x.checked_mul(4))
            .and_then(|x| x.checked_add(q_off));
        let kv_need = batch
            .checked_mul(n_kv_heads)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(|x| x.checked_mul(4));
        check_bytes(kn, "q", q_need, q.bytes())?;
        check_bytes(
            kn,
            "k",
            kv_need.and_then(|x| x.checked_add(k_off)),
            k.bytes(),
        )?;
        check_bytes(
            kn,
            "v",
            kv_need.and_then(|x| x.checked_add(v_off)),
            v.bytes(),
        )?;
        check_bytes(
            kn,
            "cos_sin",
            batch
                .checked_mul(half_d)
                .and_then(|x| x.checked_mul(8))
                .and_then(|x| x.checked_add(cs_off)),
            cos_sin.bytes(),
        )?;
        let params = pack_u32s(&[
            u32_of(batch)?,
            u32_of(n_heads)?,
            u32_of(n_kv_heads)?,
            u32_of(head_dim)?,
            u32_of(layer_idx)?,
            u32_of(ctx_cap)?,
            u32_of(pos0)?,
        ]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(ROPE_KV_NORM_Q8_0)?,
            grid: [u32_of(n_heads + n_kv_heads)?, u32_of(batch)?, 1],
            block: [u32_of(half_d)?, 1, 1],
            args: &[
                Arg::BufferOffset(q, q_off),
                Arg::BufferOffset(k, k_off),
                Arg::BufferOffset(v, v_off),
                Arg::Buffer(k_cache),
                Arg::Buffer(v_cache),
                Arg::BufferOffset(cos_sin, cs_off),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Interleaved `NORM` RoPE `(2i, 2i+1)` on Q/K + symmetric `Q8_0` KV cache store.
    pub fn rope_kv_norm_q8_0(
        &self,
        cb: &mut CommandBatch<'_>,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        cos_sin: &Buffer,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_idx: usize,
        ctx_cap: usize,
        pos0: usize,
    ) -> Result<(), Refusal> {
        self.rope_kv_norm_q8_0_at(
            cb, q, 0, k, 0, v, 0, k_cache, v_cache, cos_sin, 0, batch, n_heads, n_kv_heads,
            head_dim, layer_idx, ctx_cap, pos0,
        )
    }

    /// DFlash2 per-head Q/K RMSNorm + `NEOX` half-split RoPE `(i, i + half)` + FP16 KV store.
    pub fn head_norm_rope_neox_kv(
        &self,
        cb: &mut CommandBatch<'_>,
        q: &Buffer,
        q_norm: &Buffer,
        k: &Buffer,
        k_norm: &Buffer,
        v: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        cos_sin: &Buffer,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_idx: usize,
        ctx_cap: usize,
        pos0: usize,
        eps: f32,
        has_q: bool,
    ) -> Result<(), Refusal> {
        let kn = "nb_head_norm_rope_neox_kv";
        let half_d = head_dim / 2;
        if head_dim != 128 {
            return Err(shape(kn, format!("expected head_dim 128, got {head_dim}")));
        }
        check_bytes(
            kn,
            "cos_sin",
            batch.checked_mul(half_d).and_then(|v| v.checked_mul(8)),
            cos_sin.bytes(),
        )?;
        let params = pack_u32s(&[
            u32_of(batch)?,
            u32_of(n_heads)?,
            u32_of(n_kv_heads)?,
            u32_of(head_dim)?,
            u32_of(layer_idx)?,
            u32_of(ctx_cap)?,
            u32_of(pos0)?,
            eps.to_bits(),
            u32::from(has_q),
        ]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(HEAD_NORM_ROPE_NEOX_KV)?,
            grid: [u32_of(n_heads + n_kv_heads)?, u32_of(batch)?, 1],
            block: [u32_of(half_d)?, 1, 1],
            args: &[
                Arg::Buffer(q),
                Arg::Buffer(q_norm),
                Arg::Buffer(k),
                Arg::Buffer(k_norm),
                Arg::Buffer(v),
                Arg::Buffer(k_cache),
                Arg::Buffer(v_cache),
                Arg::Buffer(cos_sin),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Split-K GQA FlashAttention with `q` and `out` byte offsets.
    pub fn gqa_attn_at(
        &self,
        cb: &mut CommandBatch<'_>,
        q: &Buffer,
        q_off: usize,
        k_cache: &Buffer,
        v_cache: &Buffer,
        part_o: &Buffer,
        part_m: &Buffer,
        part_l: &Buffer,
        out: &Buffer,
        out_off: usize,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_idx: usize,
        ctx_cap: usize,
        pos0: usize,
        n_splits: usize,
        causal: bool,
    ) -> Result<(), Refusal> {
        let kn = "nb_gqa_attn";
        if head_dim != 128 || n_splits == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(shape(kn, "invalid GQA geometry"));
        }
        let qo_need = batch
            .checked_mul(n_heads)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(|x| x.checked_mul(4));
        check_bytes(
            kn,
            "q",
            qo_need.and_then(|x| x.checked_add(q_off)),
            q.bytes(),
        )?;
        check_bytes(
            kn,
            "out",
            qo_need.and_then(|x| x.checked_add(out_off)),
            out.bytes(),
        )?;
        let total_kv_len = pos0.checked_add(batch).ok_or(Refusal::Size)?;
        let split_params = pack_u32s(&[
            u32_of(batch)?,
            u32_of(n_heads)?,
            u32_of(n_kv_heads)?,
            u32_of(head_dim)?,
            u32_of(layer_idx)?,
            u32_of(ctx_cap)?,
            u32_of(pos0)?,
            u32_of(n_splits)?,
            u32::from(causal),
            u32_of(total_kv_len)?,
        ]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(GQA_SPLITK)?,
            grid: [u32_of(n_splits)?, u32_of(n_heads)?, u32_of(batch)?],
            block: [128, 1, 1],
            args: &[
                Arg::BufferOffset(q, q_off),
                Arg::Buffer(k_cache),
                Arg::Buffer(v_cache),
                Arg::Buffer(part_o),
                Arg::Buffer(part_m),
                Arg::Buffer(part_l),
                Arg::Bytes(&split_params),
            ],
            threadgroup_mem: &[],
        })?;

        let comb_params = pack_u32s(&[
            u32_of(batch)?,
            u32_of(n_heads)?,
            u32_of(head_dim)?,
            u32_of(n_splits)?,
        ]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(GQA_COMBINE)?,
            grid: [u32_of(n_heads)?, u32_of(batch)?, 1],
            block: [128, 1, 1],
            args: &[
                Arg::Buffer(part_o),
                Arg::Buffer(part_m),
                Arg::Buffer(part_l),
                Arg::BufferOffset(out, out_off),
                Arg::Bytes(&comb_params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Split-K GQA FlashAttention (causal for Nanbeige, bidirectional for DFlash2).
    pub fn gqa_attn(
        &self,
        cb: &mut CommandBatch<'_>,
        q: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        part_o: &Buffer,
        part_m: &Buffer,
        part_l: &Buffer,
        out: &Buffer,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_idx: usize,
        ctx_cap: usize,
        pos0: usize,
        n_splits: usize,
        causal: bool,
    ) -> Result<(), Refusal> {
        self.gqa_attn_at(
            cb, q, 0, k_cache, v_cache, part_o, part_m, part_l, out, 0, batch, n_heads, n_kv_heads,
            head_dim, layer_idx, ctx_cap, pos0, n_splits, causal,
        )
    }

    /// Split-K GQA FlashAttention over symmetric `Q8_0` KV cache with `q` and `out` byte offsets.
    pub fn gqa_attn_q8_0_at(
        &self,
        cb: &mut CommandBatch<'_>,
        q: &Buffer,
        q_off: usize,
        k_cache: &Buffer,
        v_cache: &Buffer,
        part_o: &Buffer,
        part_m: &Buffer,
        part_l: &Buffer,
        out: &Buffer,
        out_off: usize,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_idx: usize,
        ctx_cap: usize,
        pos0: usize,
        n_splits: usize,
        causal: bool,
    ) -> Result<(), Refusal> {
        let kn = "nb_gqa_attn_q8_0";
        if head_dim != 128 || n_splits == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(shape(kn, "invalid GQA geometry"));
        }
        let qo_need = batch
            .checked_mul(n_heads)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(|x| x.checked_mul(4));
        check_bytes(
            kn,
            "q",
            qo_need.and_then(|x| x.checked_add(q_off)),
            q.bytes(),
        )?;
        check_bytes(
            kn,
            "out",
            qo_need.and_then(|x| x.checked_add(out_off)),
            out.bytes(),
        )?;
        let total_kv_len = pos0.checked_add(batch).ok_or(Refusal::Size)?;
        let split_params = pack_u32s(&[
            u32_of(batch)?,
            u32_of(n_heads)?,
            u32_of(n_kv_heads)?,
            u32_of(head_dim)?,
            u32_of(layer_idx)?,
            u32_of(ctx_cap)?,
            u32_of(pos0)?,
            u32_of(n_splits)?,
            u32::from(causal),
            u32_of(total_kv_len)?,
        ]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(GQA_SPLITK_Q8_0)?,
            grid: [u32_of(n_splits)?, u32_of(n_heads)?, u32_of(batch)?],
            block: [128, 1, 1],
            args: &[
                Arg::BufferOffset(q, q_off),
                Arg::Buffer(k_cache),
                Arg::Buffer(v_cache),
                Arg::Buffer(part_o),
                Arg::Buffer(part_m),
                Arg::Buffer(part_l),
                Arg::Bytes(&split_params),
            ],
            threadgroup_mem: &[],
        })?;

        let comb_params = pack_u32s(&[
            u32_of(batch)?,
            u32_of(n_heads)?,
            u32_of(head_dim)?,
            u32_of(n_splits)?,
        ]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(GQA_COMBINE)?,
            grid: [u32_of(n_heads)?, u32_of(batch)?, 1],
            block: [128, 1, 1],
            args: &[
                Arg::Buffer(part_o),
                Arg::Buffer(part_m),
                Arg::Buffer(part_l),
                Arg::BufferOffset(out, out_off),
                Arg::Bytes(&comb_params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Split-K GQA FlashAttention over symmetric `Q8_0` KV cache.
    pub fn gqa_attn_q8_0(
        &self,
        cb: &mut CommandBatch<'_>,
        q: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        part_o: &Buffer,
        part_m: &Buffer,
        part_l: &Buffer,
        out: &Buffer,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_idx: usize,
        ctx_cap: usize,
        pos0: usize,
        n_splits: usize,
        causal: bool,
    ) -> Result<(), Refusal> {
        self.gqa_attn_q8_0_at(
            cb, q, 0, k_cache, v_cache, part_o, part_m, part_l, out, 0, batch, n_heads, n_kv_heads,
            head_dim, layer_idx, ctx_cap, pos0, n_splits, causal,
        )
    }

    /// Copy `[batch, hidden]` into interleaved tap buffer `[batch, n_taps, hidden]`.
    pub fn copy_tap(
        &self,
        cb: &mut CommandBatch<'_>,
        hidden: &Buffer,
        taps: &Buffer,
        hidden_dim: usize,
        batch: usize,
        n_taps: usize,
        tap_idx: usize,
    ) -> Result<(), Refusal> {
        let params = pack_u32s(&[
            u32_of(hidden_dim)?,
            u32_of(batch)?,
            u32_of(n_taps)?,
            u32_of(tap_idx)?,
        ]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(COPY_TAP)?,
            grid: [u32_of(hidden_dim.div_ceil(256))?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            args: &[Arg::Buffer(hidden), Arg::Buffer(taps), Arg::Bytes(&params)],
            threadgroup_mem: &[],
        })
    }

    /// Copy `num_rows` contiguous rows starting at `src_row0` from `src` to `dst` at `dst_off`.
    pub fn copy_rows_at(
        &self,
        cb: &mut CommandBatch<'_>,
        src: &Buffer,
        dst: &Buffer,
        dst_off: usize,
        cols: usize,
        src_row0: usize,
        num_rows: usize,
    ) -> Result<(), Refusal> {
        let kn = "nb_copy_rows";
        check_bytes(
            kn,
            "src",
            src_row0
                .checked_add(num_rows)
                .and_then(|r| r.checked_mul(cols))
                .and_then(|n| n.checked_mul(4)),
            src.bytes(),
        )?;
        check_bytes(
            kn,
            "dst",
            num_rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(4))
                .and_then(|b| b.checked_add(dst_off)),
            dst.bytes(),
        )?;
        let params = pack_u32s(&[u32_of(cols)?, u32_of(src_row0)?, u32_of(num_rows)?]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(COPY_ROWS)?,
            grid: [u32_of(cols.div_ceil(256))?, u32_of(num_rows)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(src),
                Arg::BufferOffset(dst, dst_off),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Copy `num_rows` contiguous rows starting at `src_row0` from `src` to `dst[0..]`.
    pub fn copy_rows(
        &self,
        cb: &mut CommandBatch<'_>,
        src: &Buffer,
        dst: &Buffer,
        cols: usize,
        src_row0: usize,
        num_rows: usize,
    ) -> Result<(), Refusal> {
        self.copy_rows_at(cb, src, dst, 0, cols, src_row0, num_rows)
    }

    /// DFlash2 dynamic grouped depthwise conv (`kernel_size = 2`).
    pub fn dflash2_conv(
        &self,
        cb: &mut CommandBatch<'_>,
        x: &Buffer,
        dyn_coeff: &Buffer,
        base_w: &Buffer,
        out: &Buffer,
        rows: usize,
        hidden: usize,
        block_size: usize,
        groups: usize,
        side: usize,
    ) -> Result<(), Refusal> {
        let params = pack_u32s(&[
            u32_of(rows)?,
            u32_of(hidden)?,
            u32_of(block_size)?,
            u32_of(groups)?,
            u32_of(side)?,
        ]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(DFLASH2_CONV)?,
            grid: [u32_of(hidden.div_ceil(256))?, u32_of(rows)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(x),
                Arg::Buffer(dyn_coeff),
                Arg::Buffer(base_w),
                Arg::Buffer(out),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Finite-only argmax over `batch` rows of `n` logits into `out_idx[0..batch]`.
    pub fn argmax(
        &self,
        cb: &mut CommandBatch<'_>,
        logits: &Buffer,
        part_val: &Buffer,
        part_idx: &Buffer,
        out_idx: &Buffer,
        n: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let params = pack_u32s(&[u32_of(n)?, u32_of(ARGMAX_BLOCKS)?, u32_of(batch)?]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(ARGMAX_STAGE1)?,
            grid: [u32_of(ARGMAX_BLOCKS)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(logits),
                Arg::Buffer(part_val),
                Arg::Buffer(part_idx),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })?;
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(ARGMAX_STAGE2)?,
            grid: [1, u32_of(batch)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(part_val),
                Arg::Buffer(part_idx),
                Arg::Buffer(out_idx),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Finite-only descending Top-16 per draft slot (`num_slots` rows of `vocab`).
    pub fn topk16(
        &self,
        cb: &mut CommandBatch<'_>,
        logits: &Buffer,
        part_val: &Buffer,
        part_idx: &Buffer,
        out_val: &Buffer,
        out_idx: &Buffer,
        vocab: usize,
        num_slots: usize,
    ) -> Result<(), Refusal> {
        let params = pack_u32s(&[u32_of(vocab)?, u32_of(num_slots)?, u32_of(TOPK16_BLOCKS)?]);
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(TOPK16_STAGE1)?,
            grid: [u32_of(TOPK16_BLOCKS)?, u32_of(num_slots)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(logits),
                Arg::Buffer(part_val),
                Arg::Buffer(part_idx),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })?;
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(TOPK16_STAGE2)?,
            grid: [1, u32_of(num_slots)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(part_val),
                Arg::Buffer(part_idx),
                Arg::Buffer(out_val),
                Arg::Buffer(out_idx),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    /// Encode hot-swap LoRA delta `y += scale * (B @ (A @ x))` in FP32 without
    /// mutating base weights.
    pub fn encode_lora_add_f32(
        &self,
        cb: &mut CommandBatch<'_>,
        x: &Buffer,
        a: &Buffer,
        b: &Buffer,
        scratch_h: &Buffer,
        y: &Buffer,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        scale: f32,
    ) -> Result<(), Refusal> {
        if batch == 0 || in_dim == 0 || out_dim == 0 || rank == 0 {
            return Err(shape("nb_lora", "zero dimension in encode_lora_add_f32"));
        }
        check_bytes(
            "nb_lora",
            "x",
            batch.checked_mul(in_dim).and_then(|v| v.checked_mul(4)),
            x.bytes(),
        )?;
        check_bytes(
            "nb_lora",
            "a",
            rank.checked_mul(in_dim).and_then(|v| v.checked_mul(4)),
            a.bytes(),
        )?;
        check_bytes(
            "nb_lora",
            "b",
            out_dim.checked_mul(rank).and_then(|v| v.checked_mul(4)),
            b.bytes(),
        )?;
        check_bytes(
            "nb_lora",
            "scratch_h",
            batch.checked_mul(rank).and_then(|v| v.checked_mul(4)),
            scratch_h.bytes(),
        )?;
        check_bytes(
            "nb_lora",
            "y",
            batch.checked_mul(out_dim).and_then(|v| v.checked_mul(4)),
            y.bytes(),
        )?;

        let mut params = Vec::with_capacity(20);
        params.extend_from_slice(&u32_of(batch)?.to_le_bytes());
        params.extend_from_slice(&u32_of(in_dim)?.to_le_bytes());
        params.extend_from_slice(&u32_of(out_dim)?.to_le_bytes());
        params.extend_from_slice(&u32_of(rank)?.to_le_bytes());
        params.extend_from_slice(&scale.to_le_bytes());

        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(LORA_PROJECT_A)?,
            grid: [u32_of(rank)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(x),
                Arg::Buffer(a),
                Arg::Buffer(scratch_h),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })?;
        cb.dispatch(&RawDispatch {
            pipeline: self.pipe(LORA_PROJECT_B_ADD)?,
            grid: [u32_of(out_dim.div_ceil(256))?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(scratch_h),
                Arg::Buffer(b),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }
}

// ---------------------------------------------------------------------------
// Nanbeige Parameter-Free Looped Transformer Engine (Metal 4)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct NanbeigeMetalLayer {
    attn_norm: Buffer,
    attn_q: MetalQuantMatrix,
    attn_k: MetalQuantMatrix,
    attn_v: MetalQuantMatrix,
    attn_output: MetalQuantMatrix,
    ffn_norm: Buffer,
    ffn_gate: MetalQuantMatrix,
    ffn_up: MetalQuantMatrix,
    ffn_down: MetalQuantMatrix,
}

#[derive(Debug)]
struct NanbeigeMetalScratch {
    toks: Buffer,
    cos_sin: Buffer,
    hidden: Buffer,
    normed: Buffer,
    last_normed: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    part_o: Buffer,
    part_m: Buffer,
    part_l: Buffer,
    attn_out: Buffer,
    proj_out: Buffer,
    gate: Buffer,
    up: Buffer,
    logits: Buffer,
    argmax_val: Buffer,
    argmax_idx: Buffer,
    out_tok: Buffer,
    early_hidden: Buffer,
    taps: Option<Buffer>,
    taps_layers_cap: usize,
}

#[derive(Debug)]
struct NanbeigeMetalLoraPair {
    layer: usize,
    target: crate::lora::LoraTarget,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
    a: Buffer,
    b: Buffer,
}

impl Drop for NanbeigeMetalLoraPair {
    fn drop(&mut self) {
        let _ = self.a.zero();
        let _ = self.b.zero();
    }
}

#[derive(Debug)]
struct NanbeigeMetalLora {
    digest: [u8; 32],
    pairs: Vec<NanbeigeMetalLoraPair>,
    scratch_h: Buffer,
}

impl NanbeigeMetalLora {
    fn find(
        &self,
        layer: usize,
        target: crate::lora::LoraTarget,
    ) -> Option<&NanbeigeMetalLoraPair> {
        self.pairs
            .binary_search_by_key(&(layer, target), |p| (p.layer, p.target))
            .ok()
            .and_then(|idx| self.pairs.get(idx))
    }

    fn zeroize(&self) {
        for p in &self.pairs {
            let _ = p.a.zero();
            let _ = p.b.zero();
        }
        let _ = self.scratch_h.zero();
    }
}

impl Drop for NanbeigeMetalLora {
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// Complete Apple Silicon Metal 4 runtime for a **`Nanbeige`** Parameter-Free
/// Looped Transformer (`num_loops` loops over `n_layers` shared weight blocks
/// with independent per-logical-layer FP16 KV caches).
#[derive(Debug)]
pub struct NanbeigeMetalEngine {
    device: Device,
    kernels: NanbeigeMetalKernels,
    cfg: NanbeigeConfig,
    tok: NanbeigeTokenizer,
    fingerprint: Option<[u8; 32]>,
    ctx_cap: usize,
    kv_quant: NanbeigeKvQuant,
    pos: usize,
    vram_bytes: usize,
    token_embd: MetalQuantMatrix,
    layers: Vec<NanbeigeMetalLayer>,
    output_norm: Buffer,
    output: Option<MetalQuantMatrix>,
    k_cache: Buffer,
    v_cache: Buffer,
    scratch: NanbeigeMetalScratch,
    early_loop_primed_pos: Option<usize>,
    active_lora: Option<NanbeigeMetalLora>,
}

impl NanbeigeMetalEngine {
    /// Stream a `Nanbeige` GGUF into Apple Silicon unified GPU memory.
    ///
    /// # Errors
    /// Returns [`Refusal`] on GGUF validation, Metal compilation, or allocation failure.
    pub fn load(device: Device, gguf_path: &Path, ctx_cap: usize) -> Result<Self, Refusal> {
        Self::load_with_fingerprint(device, gguf_path, ctx_cap, false)
    }

    /// Stream a `Nanbeige` GGUF into Apple Silicon unified GPU memory,
    /// optionally computing an inode-pinned parallel chunked SHA-256 digest
    /// (`X-Slipstone-Base-Digest`) over the exact same open file descriptor.
    ///
    /// # Errors
    /// Returns [`Refusal`] on GGUF validation, file mutation, Metal compilation,
    /// or allocation failure.
    pub fn load_with_fingerprint(
        device: Device,
        gguf_path: &Path,
        ctx_cap: usize,
        compute_fingerprint: bool,
    ) -> Result<Self, Refusal> {
        Self::load_with_options(
            device,
            gguf_path,
            ctx_cap,
            NanbeigeKvQuant::F16,
            compute_fingerprint,
        )
    }

    /// Stream a `Nanbeige` GGUF into Apple Silicon unified GPU memory with
    /// explicit KV cache storage precision (`F16` or `Q8_0`) and optional
    /// inode-pinned SHA-256 checkpoint fingerprinting.
    ///
    /// # Errors
    /// Returns [`Refusal`] on GGUF validation, file mutation, Metal compilation,
    /// or allocation failure.
    pub fn load_with_options(
        device: Device,
        gguf_path: &Path,
        ctx_cap: usize,
        kv_quant: NanbeigeKvQuant,
        compute_fingerprint: bool,
    ) -> Result<Self, Refusal> {
        let (mut gguf, stamp) = open_pinned_gguf(gguf_path)?;
        let data_start = gguf.data_start();
        let cfg = NanbeigeConfig::from_gguf(&gguf)?;
        let tok = NanbeigeTokenizer::from_gguf(&gguf)?;
        if tok.vocab_size() != cfg.vocab_size {
            return Err(shape(
                "nanbeige_metal_load",
                format!(
                    "tokenizer vocab_size {} != model vocab_size {}",
                    tok.vocab_size(),
                    cfg.vocab_size
                ),
            ));
        }
        if ctx_cap == 0 || ctx_cap > cfg.max_context_length {
            return Err(shape(
                "nanbeige_metal_load",
                format!(
                    "ctx_cap {ctx_cap} out of range 1..={}",
                    cfg.max_context_length
                ),
            ));
        }
        let kernels = NanbeigeMetalKernels::compile(&device)?;

        let h = cfg.hidden_size;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let ffn = cfg.ffn_size;
        let vocab = cfg.vocab_size;
        let mut vram_bytes = 0_usize;

        let embd_host = GgmlQuantMatrix::read_gguf(&mut gguf, "token_embd.weight", vocab, h)?;
        let token_embd = MetalQuantMatrix::upload(&device, &embd_host, &mut vram_bytes)?;
        drop(embd_host);

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let attn_norm = upload_f32_buf(
                &device,
                &read_gguf_f32_vec(&mut gguf, &format!("blk.{i}.attn_norm.weight"), h)?,
                &mut vram_bytes,
            )?;
            let mq =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.attn_q.weight"), qw, h)?;
            let attn_q = MetalQuantMatrix::upload(&device, &mq, &mut vram_bytes)?;
            drop(mq);
            let mk =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.attn_k.weight"), kvw, h)?;
            let attn_k = MetalQuantMatrix::upload(&device, &mk, &mut vram_bytes)?;
            drop(mk);
            let mv =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.attn_v.weight"), kvw, h)?;
            let attn_v = MetalQuantMatrix::upload(&device, &mv, &mut vram_bytes)?;
            drop(mv);
            let mo = GgmlQuantMatrix::read_gguf(
                &mut gguf,
                &format!("blk.{i}.attn_output.weight"),
                h,
                qw,
            )?;
            let attn_output = MetalQuantMatrix::upload(&device, &mo, &mut vram_bytes)?;
            drop(mo);

            let ffn_norm = upload_f32_buf(
                &device,
                &read_gguf_f32_vec(&mut gguf, &format!("blk.{i}.ffn_norm.weight"), h)?,
                &mut vram_bytes,
            )?;
            let mg =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.ffn_gate.weight"), ffn, h)?;
            let ffn_gate = MetalQuantMatrix::upload(&device, &mg, &mut vram_bytes)?;
            drop(mg);
            let mu =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.ffn_up.weight"), ffn, h)?;
            let ffn_up = MetalQuantMatrix::upload(&device, &mu, &mut vram_bytes)?;
            drop(mu);
            let md =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.ffn_down.weight"), h, ffn)?;
            let ffn_down = MetalQuantMatrix::upload(&device, &md, &mut vram_bytes)?;
            drop(md);

            layers.push(NanbeigeMetalLayer {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let output_norm = upload_f32_buf(
            &device,
            &read_gguf_f32_vec(&mut gguf, "output_norm.weight", h)?,
            &mut vram_bytes,
        )?;
        let output = if cfg.tie_word_embeddings {
            None
        } else {
            let lm_host = GgmlQuantMatrix::read_gguf(&mut gguf, "output.weight", vocab, h)?;
            let lm = MetalQuantMatrix::upload(&device, &lm_host, &mut vram_bytes)?;
            drop(lm_host);
            Some(lm)
        };

        let kv_one_bytes = cfg
            .kv_cache_bytes_for(ctx_cap, kv_quant)
            .ok_or(Refusal::Size)?
            / 2;
        let k_cache = alloc_zeroed(&device, kv_one_bytes, &mut vram_bytes)?;
        let v_cache = alloc_zeroed(&device, kv_one_bytes, &mut vram_bytes)?;

        let max_b = MAX_METAL_BATCH;
        let max_splits = ATTN_SPLITS_DECODE;
        let part_meta = max_b * cfg.n_heads * max_splits;
        let scratch = NanbeigeMetalScratch {
            toks: alloc_buf(&device, max_b * 4, &mut vram_bytes)?,
            cos_sin: alloc_buf(&device, max_b * (cfg.head_dim / 2) * 8, &mut vram_bytes)?,
            hidden: alloc_buf(&device, max_b * h * 4, &mut vram_bytes)?,
            normed: alloc_buf(&device, max_b * h * 4, &mut vram_bytes)?,
            last_normed: alloc_buf(&device, h * 4, &mut vram_bytes)?,
            q: alloc_buf(&device, max_b * qw * 4, &mut vram_bytes)?,
            k: alloc_buf(&device, max_b * kvw * 4, &mut vram_bytes)?,
            v: alloc_buf(&device, max_b * kvw * 4, &mut vram_bytes)?,
            part_o: alloc_buf(&device, part_meta * cfg.head_dim * 4, &mut vram_bytes)?,
            part_m: alloc_buf(&device, part_meta * 4, &mut vram_bytes)?,
            part_l: alloc_buf(&device, part_meta * 4, &mut vram_bytes)?,
            attn_out: alloc_buf(&device, max_b * qw * 4, &mut vram_bytes)?,
            proj_out: alloc_buf(&device, max_b * h * 4, &mut vram_bytes)?,
            gate: alloc_buf(&device, max_b * ffn * 4, &mut vram_bytes)?,
            up: alloc_buf(&device, max_b * ffn * 4, &mut vram_bytes)?,
            logits: alloc_buf(&device, max_b * vocab * 4, &mut vram_bytes)?,
            argmax_val: alloc_buf(&device, max_b * ARGMAX_BLOCKS * 4, &mut vram_bytes)?,
            argmax_idx: alloc_buf(&device, max_b * ARGMAX_BLOCKS * 4, &mut vram_bytes)?,
            out_tok: alloc_buf(&device, max_b * 4, &mut vram_bytes)?,
            early_hidden: alloc_buf(&device, h * 4, &mut vram_bytes)?,
            taps: None,
            taps_layers_cap: 0,
        };

        let mut file = gguf.into_reader().into_inner();
        let fingerprint =
            verify_and_fingerprint_pinned_gguf(&mut file, data_start, &stamp, compute_fingerprint)?;

        Ok(Self {
            device,
            kernels,
            cfg,
            tok,
            fingerprint,
            ctx_cap,
            kv_quant,
            pos: 0,
            vram_bytes,
            token_embd,
            layers,
            output_norm,
            output,
            k_cache,
            v_cache,
            scratch,
            early_loop_primed_pos: None,
            active_lora: None,
        })
    }

    /// Validated model configuration.
    #[must_use]
    pub const fn config(&self) -> &NanbeigeConfig {
        &self.cfg
    }

    /// Loaded SentencePiece tokenizer.
    #[must_use]
    pub const fn tokenizer(&self) -> &NanbeigeTokenizer {
        &self.tok
    }

    /// Optional inode-pinned SHA-256 fingerprint of the opened GGUF file.
    #[must_use]
    pub const fn model_fingerprint(&self) -> Option<[u8; 32]> {
        self.fingerprint
    }

    /// Underlying Metal device handle.
    #[must_use]
    pub const fn device(&self) -> &Device {
        &self.device
    }

    /// Compiled Nanbeige Metal kernels.
    #[must_use]
    pub const fn kernels(&self) -> &NanbeigeMetalKernels {
        &self.kernels
    }

    /// Shared quantized token embedding matrix (reused by DFlash2 drafter).
    #[must_use]
    pub const fn token_embd(&self) -> &MetalQuantMatrix {
        &self.token_embd
    }

    /// Shared quantized output head matrix (reused by DFlash2 drafter).
    #[must_use]
    pub fn lm_head(&self) -> &MetalQuantMatrix {
        self.output.as_ref().unwrap_or(&self.token_embd)
    }

    /// Configured KV cache sequence capacity.
    #[must_use]
    pub const fn ctx_cap(&self) -> usize {
        self.ctx_cap
    }

    /// Configured KV cache storage precision (`F16` or `Q8_0`).
    #[must_use]
    pub const fn kv_quant(&self) -> NanbeigeKvQuant {
        self.kv_quant
    }

    /// Current KV sequence length.
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Total GPU unified-memory bytes allocated by the target engine.
    #[must_use]
    pub const fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    /// Reset KV sequence position to 0.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.early_loop_primed_pos = None;
    }

    /// Truncate KV cache position back to `new_pos <= self.pos`.
    pub fn truncate(&mut self, new_pos: usize) {
        if new_pos < self.pos {
            self.pos = new_pos;
        }
        self.early_loop_primed_pos = None;
    }

    /// Whether this model supports zero-weight pipelined early-loop
    /// self-speculation (`num_loops == 2`).
    #[must_use]
    pub const fn supports_early_loop_spec(&self) -> bool {
        self.cfg.num_loops == 2
    }

    /// Whether a hot-swap LoRA adapter is currently active on Metal.
    #[must_use]
    pub const fn has_active_lora(&self) -> bool {
        self.active_lora.is_some()
    }

    /// Content SHA-256 digest of the active LoRA adapter, if any.
    #[must_use]
    pub fn active_lora_digest(&self) -> Option<[u8; 32]> {
        self.active_lora.as_ref().map(|l| l.digest)
    }

    /// Detach, zeroize, and free any currently active hot-swap LoRA adapter.
    pub fn clear_active_lora(&mut self) {
        self.active_lora = None;
        self.early_loop_primed_pos = None;
    }

    /// Validate and upload a hot-swap [`crate::lora::LoraAdapter`] onto Metal
    /// unified memory (no-op if the same content digest is already active).
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] on layer/target/shape mismatch or Metal
    /// allocation failure.
    pub fn set_active_lora(&mut self, adapter: &crate::lora::LoraAdapter) -> Result<(), Refusal> {
        if self
            .active_lora
            .as_ref()
            .is_some_and(|cur| cur.digest == adapter.digest)
        {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let qw = self.cfg.q_width();
        let kvw = self.cfg.kv_width();
        let ffn = self.cfg.ffn_size;

        // Validate every pair before uploading any GPU buffers so an invalid
        // adapter never allocates or leaves partial device weights.
        for pair in &adapter.pairs {
            if pair.layer >= self.cfg.n_layers {
                return Err(shape(
                    "nanbeige_metal_lora",
                    format!(
                        "layer {} out of bounds (n_layers={})",
                        pair.layer, self.cfg.n_layers
                    ),
                ));
            }
            let (exp_in, exp_out) = match pair.target {
                crate::lora::LoraTarget::QProj => (h, qw),
                crate::lora::LoraTarget::KProj | crate::lora::LoraTarget::VProj => (h, kvw),
                crate::lora::LoraTarget::OProj => (qw, h),
                crate::lora::LoraTarget::GateProj | crate::lora::LoraTarget::UpProj => (h, ffn),
                crate::lora::LoraTarget::DownProj => (ffn, h),
                other => {
                    return Err(shape(
                        "nanbeige_metal_lora",
                        format!("unsupported Nanbeige LoRA target {}", other.tag()),
                    ));
                }
            };
            if pair.in_dim != exp_in || pair.out_dim != exp_out {
                return Err(shape(
                    "nanbeige_metal_lora",
                    format!(
                        "layer {} {} shape [{}x{}] != expected [{}x{}]",
                        pair.layer,
                        pair.target.tag(),
                        pair.in_dim,
                        pair.out_dim,
                        exp_in,
                        exp_out
                    ),
                ));
            }
        }
        let mut gpu_pairs = Vec::with_capacity(adapter.pairs.len());
        for pair in &adapter.pairs {
            let mut dummy = 0_usize;
            let a_buf = upload_f32_buf(&self.device, &pair.a, &mut dummy)?;
            let b_buf = upload_f32_buf(&self.device, &pair.b, &mut dummy)?;
            gpu_pairs.push(NanbeigeMetalLoraPair {
                layer: pair.layer,
                target: pair.target,
                rank: pair.rank,
                in_dim: pair.in_dim,
                out_dim: pair.out_dim,
                scale: pair.scale,
                a: a_buf,
                b: b_buf,
            });
        }
        let scratch_h = self
            .device
            .buffer(MAX_METAL_BATCH * crate::lora::MAX_LORA_RANK * 4)?;
        self.active_lora = Some(NanbeigeMetalLora {
            digest: adapter.digest,
            pairs: gpu_pairs,
            scratch_h,
        });
        self.early_loop_primed_pos = None;
        Ok(())
    }

    fn maybe_apply_lora(
        &self,
        cb: &mut CommandBatch<'_>,
        layer: usize,
        target: crate::lora::LoraTarget,
        x: &Buffer,
        y: &Buffer,
        batch: usize,
    ) -> Result<(), Refusal> {
        let Some(ref lora) = self.active_lora else {
            return Ok(());
        };
        let Some(pair) = lora.find(layer, target) else {
            return Ok(());
        };
        self.kernels.encode_lora_add_f32(
            cb,
            x,
            &pair.a,
            &pair.b,
            &lora.scratch_h,
            y,
            batch,
            pair.in_dim,
            pair.out_dim,
            pair.rank,
            pair.scale,
        )
    }

    fn ensure_taps_buf(&mut self, n_taps: usize) -> Result<(), Refusal> {
        if self.scratch.taps.is_some() && self.scratch.taps_layers_cap >= n_taps {
            return Ok(());
        }
        let bytes = MAX_METAL_BATCH
            .checked_mul(n_taps)
            .and_then(|v| v.checked_mul(self.cfg.hidden_size))
            .and_then(|v| v.checked_mul(4))
            .ok_or(Refusal::Size)?;
        let buf = alloc_buf(&self.device, bytes, &mut self.vram_bytes)?;
        self.scratch.taps = Some(buf);
        self.scratch.taps_layers_cap = n_taps;
        Ok(())
    }

    fn encode_forward(
        &self,
        cb: &mut CommandBatch<'_>,
        pos0: usize,
        batch: usize,
        compute_logits: bool,
        logits_last_only: bool,
        tap_layers: &[usize],
    ) -> Result<(), Refusal> {
        let k = &self.kernels;
        let s = &self.scratch;
        let h = self.cfg.hidden_size;
        let ffn = self.cfg.ffn_size;
        let eps = self.cfg.rms_norm_eps;
        let n_splits = ATTN_SPLITS_DECODE;

        k.embed_lookup(cb, &self.token_embd, &s.toks, &s.hidden, batch)?;

        let total_layers = self.cfg.total_layers();
        for il in 0..total_layers {
            if !tap_layers.is_empty()
                && let Some(ref taps_buf) = s.taps
            {
                for (ti, &want_il) in tap_layers.iter().enumerate() {
                    if want_il == il {
                        k.copy_tap(cb, &s.hidden, taps_buf, h, batch, tap_layers.len(), ti)?;
                    }
                }
            }

            let phys = il % self.cfg.n_layers;
            let lw = &self.layers[phys];

            k.rmsnorm(cb, &s.hidden, &lw.attn_norm, &s.normed, h, batch, eps)?;
            k.gemm(cb, &lw.attn_q, &s.normed, &s.q, batch)?;
            self.maybe_apply_lora(
                cb,
                phys,
                crate::lora::LoraTarget::QProj,
                &s.normed,
                &s.q,
                batch,
            )?;
            k.gemm(cb, &lw.attn_k, &s.normed, &s.k, batch)?;
            self.maybe_apply_lora(
                cb,
                phys,
                crate::lora::LoraTarget::KProj,
                &s.normed,
                &s.k,
                batch,
            )?;
            k.gemm(cb, &lw.attn_v, &s.normed, &s.v, batch)?;
            self.maybe_apply_lora(
                cb,
                phys,
                crate::lora::LoraTarget::VProj,
                &s.normed,
                &s.v,
                batch,
            )?;

            match self.kv_quant {
                NanbeigeKvQuant::F16 => {
                    k.rope_kv_norm(
                        cb,
                        &s.q,
                        &s.k,
                        &s.v,
                        &self.k_cache,
                        &self.v_cache,
                        &s.cos_sin,
                        batch,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                        pos0,
                    )?;
                    k.gqa_attn(
                        cb,
                        &s.q,
                        &self.k_cache,
                        &self.v_cache,
                        &s.part_o,
                        &s.part_m,
                        &s.part_l,
                        &s.attn_out,
                        batch,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                        pos0,
                        n_splits,
                        true,
                    )?;
                }
                NanbeigeKvQuant::Q8_0 => {
                    k.rope_kv_norm_q8_0(
                        cb,
                        &s.q,
                        &s.k,
                        &s.v,
                        &self.k_cache,
                        &self.v_cache,
                        &s.cos_sin,
                        batch,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                        pos0,
                    )?;
                    k.gqa_attn_q8_0(
                        cb,
                        &s.q,
                        &self.k_cache,
                        &self.v_cache,
                        &s.part_o,
                        &s.part_m,
                        &s.part_l,
                        &s.attn_out,
                        batch,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                        pos0,
                        n_splits,
                        true,
                    )?;
                }
            }

            k.gemm(cb, &lw.attn_output, &s.attn_out, &s.proj_out, batch)?;
            self.maybe_apply_lora(
                cb,
                phys,
                crate::lora::LoraTarget::OProj,
                &s.attn_out,
                &s.proj_out,
                batch,
            )?;
            k.add_rmsnorm(
                cb,
                &s.hidden,
                &s.proj_out,
                &lw.ffn_norm,
                &s.normed,
                h,
                batch,
                eps,
            )?;

            k.gemm(cb, &lw.ffn_gate, &s.normed, &s.gate, batch)?;
            self.maybe_apply_lora(
                cb,
                phys,
                crate::lora::LoraTarget::GateProj,
                &s.normed,
                &s.gate,
                batch,
            )?;
            k.gemm(cb, &lw.ffn_up, &s.normed, &s.up, batch)?;
            self.maybe_apply_lora(
                cb,
                phys,
                crate::lora::LoraTarget::UpProj,
                &s.normed,
                &s.up,
                batch,
            )?;
            k.swiglu(cb, &s.gate, &s.up, &s.gate, ffn, batch)?;
            k.gemm(cb, &lw.ffn_down, &s.gate, &s.proj_out, batch)?;
            self.maybe_apply_lora(
                cb,
                phys,
                crate::lora::LoraTarget::DownProj,
                &s.gate,
                &s.proj_out,
                batch,
            )?;
            k.add(cb, &s.hidden, &s.proj_out, batch * h)?;

            // CRITICAL: inter-loop `output_norm` when `skip_loop_final_norm == false`.
            if self.cfg.has_inter_loop_norm(il) {
                k.rmsnorm(cb, &s.hidden, &self.output_norm, &s.hidden, h, batch, eps)?;
            }
        }

        if compute_logits {
            if logits_last_only && batch > 1 {
                k.copy_rows(cb, &s.hidden, &s.last_normed, h, batch - 1, 1)?;
                k.rmsnorm(
                    cb,
                    &s.last_normed,
                    &self.output_norm,
                    &s.last_normed,
                    h,
                    1,
                    eps,
                )?;
                k.gemm(cb, self.lm_head(), &s.last_normed, &s.logits, 1)?;
                k.argmax(
                    cb,
                    &s.logits,
                    &s.argmax_val,
                    &s.argmax_idx,
                    &s.out_tok,
                    self.cfg.vocab_size,
                    1,
                )?;
            } else {
                k.rmsnorm(cb, &s.hidden, &self.output_norm, &s.normed, h, batch, eps)?;
                k.gemm(cb, self.lm_head(), &s.normed, &s.logits, batch)?;
                k.argmax(
                    cb,
                    &s.logits,
                    &s.argmax_val,
                    &s.argmax_idx,
                    &s.out_tok,
                    self.cfg.vocab_size,
                    batch,
                )?;
            }
        }
        Ok(())
    }

    /// Prefill `tokens` in `MAX_METAL_BATCH = 8` chunks, leaving the final
    /// token's logits in `scratch.logits` and returning its greedy next token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32, Refusal> {
        self.prefill_inner(tokens, None)
    }

    /// Prefill `tokens` AND simultaneously inject every position's target hidden
    /// taps into `drafter`'s DFlash2 context KV cache.
    pub fn prefill_with_dflash2(
        &mut self,
        tokens: &[u32],
        drafter: &mut DFlash2MetalDrafter,
    ) -> Result<u32, Refusal> {
        self.prefill_inner(tokens, Some(drafter))
    }

    fn prefill_inner(
        &mut self,
        tokens: &[u32],
        mut drafter: Option<&mut DFlash2MetalDrafter>,
    ) -> Result<u32, Refusal> {
        if tokens.is_empty() {
            return Err(shape("nanbeige_metal prefill", "empty token slice"));
        }
        self.early_loop_primed_pos = None;
        if self.pos + tokens.len() > self.ctx_cap {
            return Err(shape(
                "nanbeige_metal prefill",
                format!(
                    "pos {} + {} exceeds ctx_cap {}",
                    self.pos,
                    tokens.len(),
                    self.ctx_cap
                ),
            ));
        }
        let tap_layers: Vec<usize> = match drafter.as_deref() {
            Some(d) => {
                self.ensure_taps_buf(d.cfg.target_layers.len())?;
                d.cfg.target_layers.clone()
            }
            None => Vec::new(),
        };

        let mut offset = 0_usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(MAX_METAL_BATCH);
            let is_last = offset + chunk_len == tokens.len();
            let pos0 = self.pos;

            let tok_bytes = pack_u32s(&tokens[offset..offset + chunk_len]);
            self.scratch.toks.upload_at(0, &tok_bytes)?;
            let cs = rope_cos_sin_batch_bytes(
                self.cfg.head_dim,
                pos0,
                chunk_len,
                f64::from(self.cfg.rope_theta),
            );
            self.scratch.cos_sin.upload_at(0, &cs)?;

            let mut cb = self.device.batch()?;
            self.encode_forward(&mut cb, pos0, chunk_len, is_last, true, &tap_layers)?;
            cb.finish()?;

            if let Some(d) = drafter.as_deref_mut()
                && let Some(ref taps_buf) = self.scratch.taps
            {
                d.inject_context(pos0, chunk_len, taps_buf, self)?;
            }

            self.pos += chunk_len;
            offset += chunk_len;
        }

        let mut out_bytes = [0_u8; 4];
        self.scratch.out_tok.download_at(0, &mut out_bytes)?;
        Ok(u32::from_le_bytes(out_bytes))
    }

    /// Single-token decode step in a single Metal command buffer (`B = 1`).
    pub fn step_decode(&mut self, token: u32) -> Result<u32, Refusal> {
        if self.pos >= self.ctx_cap {
            return Err(shape(
                "nanbeige_metal decode",
                format!("pos {} reached ctx_cap {}", self.pos, self.ctx_cap),
            ));
        }
        self.early_loop_primed_pos = None;
        let pos0 = self.pos;
        self.scratch.toks.upload_at(0, &token.to_le_bytes())?;
        let cs =
            rope_cos_sin_batch_bytes(self.cfg.head_dim, pos0, 1, f64::from(self.cfg.rope_theta));
        self.scratch.cos_sin.upload_at(0, &cs)?;

        let mut cb = self.device.batch()?;
        self.encode_forward(&mut cb, pos0, 1, true, false, &[])?;
        cb.finish()?;

        self.pos = pos0 + 1;
        let mut out_bytes = [0_u8; 4];
        self.scratch.out_tok.download_at(0, &mut out_bytes)?;
        Ok(u32::from_le_bytes(out_bytes))
    }

    /// Prime zero-weight pipelined early-loop self-speculation (`arXiv:2612.25599`):
    /// executes Loop 0 for `token` at `self.pos` without advancing `self.pos`,
    /// caches the inter-loop hidden state, and returns the Loop-0 greedy draft token.
    pub fn early_loop_prime(&mut self, token: u32) -> Result<u32, Refusal> {
        if !self.supports_early_loop_spec() {
            return Err(shape(
                "nanbeige_metal early_loop_prime",
                "model does not support 2-loop early-loop self-speculation",
            ));
        }
        if self.pos >= self.ctx_cap {
            return Err(shape(
                "nanbeige_metal early_loop_prime",
                format!("pos {} reached ctx_cap {}", self.pos, self.ctx_cap),
            ));
        }
        let pos0 = self.pos;
        self.scratch.toks.upload_at(0, &token.to_le_bytes())?;
        let cs =
            rope_cos_sin_batch_bytes(self.cfg.head_dim, pos0, 1, f64::from(self.cfg.rope_theta));
        self.scratch.cos_sin.upload_at(0, &cs)?;

        let k = &self.kernels;
        let s = &self.scratch;
        let h = self.cfg.hidden_size;
        let ffn = self.cfg.ffn_size;
        let eps = self.cfg.rms_norm_eps;
        let n_layers = self.cfg.n_layers;

        let mut cb = self.device.batch()?;
        k.embed_lookup(&mut cb, &self.token_embd, &s.toks, &s.hidden, 1)?;
        for il in 0..n_layers {
            let lw = &self.layers[il];
            k.rmsnorm(&mut cb, &s.hidden, &lw.attn_norm, &s.normed, h, 1, eps)?;
            k.gemm(&mut cb, &lw.attn_q, &s.normed, &s.q, 1)?;
            self.maybe_apply_lora(
                &mut cb,
                il,
                crate::lora::LoraTarget::QProj,
                &s.normed,
                &s.q,
                1,
            )?;
            k.gemm(&mut cb, &lw.attn_k, &s.normed, &s.k, 1)?;
            self.maybe_apply_lora(
                &mut cb,
                il,
                crate::lora::LoraTarget::KProj,
                &s.normed,
                &s.k,
                1,
            )?;
            k.gemm(&mut cb, &lw.attn_v, &s.normed, &s.v, 1)?;
            self.maybe_apply_lora(
                &mut cb,
                il,
                crate::lora::LoraTarget::VProj,
                &s.normed,
                &s.v,
                1,
            )?;
            match self.kv_quant {
                NanbeigeKvQuant::F16 => {
                    k.rope_kv_norm(
                        &mut cb,
                        &s.q,
                        &s.k,
                        &s.v,
                        &self.k_cache,
                        &self.v_cache,
                        &s.cos_sin,
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                        pos0,
                    )?;
                    k.gqa_attn(
                        &mut cb,
                        &s.q,
                        &self.k_cache,
                        &self.v_cache,
                        &s.part_o,
                        &s.part_m,
                        &s.part_l,
                        &s.attn_out,
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                        pos0,
                        ATTN_SPLITS_DECODE,
                        true,
                    )?;
                }
                NanbeigeKvQuant::Q8_0 => {
                    k.rope_kv_norm_q8_0(
                        &mut cb,
                        &s.q,
                        &s.k,
                        &s.v,
                        &self.k_cache,
                        &self.v_cache,
                        &s.cos_sin,
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                        pos0,
                    )?;
                    k.gqa_attn_q8_0(
                        &mut cb,
                        &s.q,
                        &self.k_cache,
                        &self.v_cache,
                        &s.part_o,
                        &s.part_m,
                        &s.part_l,
                        &s.attn_out,
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                        pos0,
                        ATTN_SPLITS_DECODE,
                        true,
                    )?;
                }
            }
            k.gemm(&mut cb, &lw.attn_output, &s.attn_out, &s.proj_out, 1)?;
            self.maybe_apply_lora(
                &mut cb,
                il,
                crate::lora::LoraTarget::OProj,
                &s.attn_out,
                &s.proj_out,
                1,
            )?;
            k.add_rmsnorm(
                &mut cb,
                &s.hidden,
                &s.proj_out,
                &lw.ffn_norm,
                &s.normed,
                h,
                1,
                eps,
            )?;
            k.gemm(&mut cb, &lw.ffn_gate, &s.normed, &s.gate, 1)?;
            self.maybe_apply_lora(
                &mut cb,
                il,
                crate::lora::LoraTarget::GateProj,
                &s.normed,
                &s.gate,
                1,
            )?;
            k.gemm(&mut cb, &lw.ffn_up, &s.normed, &s.up, 1)?;
            self.maybe_apply_lora(
                &mut cb,
                il,
                crate::lora::LoraTarget::UpProj,
                &s.normed,
                &s.up,
                1,
            )?;
            k.swiglu(&mut cb, &s.gate, &s.up, &s.gate, ffn, 1)?;
            k.gemm(&mut cb, &lw.ffn_down, &s.gate, &s.proj_out, 1)?;
            self.maybe_apply_lora(
                &mut cb,
                il,
                crate::lora::LoraTarget::DownProj,
                &s.gate,
                &s.proj_out,
                1,
            )?;
            if self.cfg.has_inter_loop_norm(il) {
                k.add_rmsnorm(
                    &mut cb,
                    &s.hidden,
                    &s.proj_out,
                    &self.output_norm,
                    &s.hidden,
                    h,
                    1,
                    eps,
                )?;
            } else {
                k.add(&mut cb, &s.hidden, &s.proj_out, h)?;
            }
        }
        k.copy_rows(&mut cb, &s.hidden, &s.early_hidden, h, 0, 1)?;
        if self.cfg.has_inter_loop_norm(n_layers - 1) {
            k.gemm(&mut cb, self.lm_head(), &s.early_hidden, &s.logits, 1)?;
        } else {
            k.rmsnorm(
                &mut cb,
                &s.early_hidden,
                &self.output_norm,
                &s.normed,
                h,
                1,
                eps,
            )?;
            k.gemm(&mut cb, self.lm_head(), &s.normed, &s.logits, 1)?;
        }
        k.argmax(
            &mut cb,
            &s.logits,
            &s.argmax_val,
            &s.argmax_idx,
            &s.out_tok,
            self.cfg.vocab_size,
            1,
        )?;
        cb.finish()?;

        let mut out_bytes = [0_u8; 4];
        self.scratch.out_tok.download_at(0, &mut out_bytes)?;
        self.early_loop_primed_pos = Some(pos0);
        Ok(u32::from_le_bytes(out_bytes))
    }

    /// Execute one zero-weight pipelined dual-loop (`B = 2`) step on Metal 4,
    /// verifying the primed token in Loop 1 at `self.pos` while simultaneously
    /// running Loop 0 for `draft_token` at `self.pos + 1` in a single weight pass.
    pub fn early_loop_step(&mut self, draft_token: u32) -> Result<(u32, u32, bool), Refusal> {
        if !self.supports_early_loop_spec() {
            return Err(shape(
                "nanbeige_metal early_loop_step",
                "model does not support 2-loop early-loop self-speculation",
            ));
        }
        if self.early_loop_primed_pos != Some(self.pos) {
            return Err(shape(
                "nanbeige_metal early_loop_step",
                "early-loop self-speculation is not primed for current pos",
            ));
        }
        if self.pos + 2 > self.ctx_cap {
            return Err(shape(
                "nanbeige_metal early_loop_step",
                format!("pos {} + 2 exceeds ctx_cap {}", self.pos, self.ctx_cap),
            ));
        }
        // Clear before encode/submit so any Metal error never leaves a stale primed marker.
        self.early_loop_primed_pos = None;
        let pos0 = self.pos;
        self.scratch.toks.upload_at(0, &draft_token.to_le_bytes())?;
        let cs =
            rope_cos_sin_batch_bytes(self.cfg.head_dim, pos0, 2, f64::from(self.cfg.rope_theta));
        self.scratch.cos_sin.upload_at(0, &cs)?;

        let k = &self.kernels;
        let s = &self.scratch;
        let h = self.cfg.hidden_size;
        let qw = self.cfg.q_width();
        let kvw = self.cfg.kv_width();
        let ffn = self.cfg.ffn_size;
        let eps = self.cfg.rms_norm_eps;
        let n_layers = self.cfg.n_layers;
        let h_bytes = h * 4;
        let qw_bytes = qw * 4;
        let kvw_bytes = kvw * 4;
        let cs_row_bytes = (self.cfg.head_dim / 2) * 8;

        let mut cb = self.device.batch()?;
        k.copy_rows_at(&mut cb, &s.early_hidden, &s.hidden, 0, h, 0, 1)?;
        k.embed_lookup_at(&mut cb, &self.token_embd, &s.toks, &s.hidden, h_bytes, 1)?;

        for phys in 0..n_layers {
            let lw = &self.layers[phys];
            k.rmsnorm(&mut cb, &s.hidden, &lw.attn_norm, &s.normed, h, 2, eps)?;
            k.gemm(&mut cb, &lw.attn_q, &s.normed, &s.q, 2)?;
            self.maybe_apply_lora(
                &mut cb,
                phys,
                crate::lora::LoraTarget::QProj,
                &s.normed,
                &s.q,
                2,
            )?;
            k.gemm(&mut cb, &lw.attn_k, &s.normed, &s.k, 2)?;
            self.maybe_apply_lora(
                &mut cb,
                phys,
                crate::lora::LoraTarget::KProj,
                &s.normed,
                &s.k,
                2,
            )?;
            k.gemm(&mut cb, &lw.attn_v, &s.normed, &s.v, 2)?;
            self.maybe_apply_lora(
                &mut cb,
                phys,
                crate::lora::LoraTarget::VProj,
                &s.normed,
                &s.v,
                2,
            )?;

            match self.kv_quant {
                NanbeigeKvQuant::F16 => {
                    k.rope_kv_norm_at(
                        &mut cb,
                        &s.q,
                        0,
                        &s.k,
                        0,
                        &s.v,
                        0,
                        &self.k_cache,
                        &self.v_cache,
                        &s.cos_sin,
                        0,
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        n_layers + phys,
                        self.ctx_cap,
                        pos0,
                    )?;
                    k.gqa_attn_at(
                        &mut cb,
                        &s.q,
                        0,
                        &self.k_cache,
                        &self.v_cache,
                        &s.part_o,
                        &s.part_m,
                        &s.part_l,
                        &s.attn_out,
                        0,
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        n_layers + phys,
                        self.ctx_cap,
                        pos0,
                        ATTN_SPLITS_DECODE,
                        true,
                    )?;
                    k.rope_kv_norm_at(
                        &mut cb,
                        &s.q,
                        qw_bytes,
                        &s.k,
                        kvw_bytes,
                        &s.v,
                        kvw_bytes,
                        &self.k_cache,
                        &self.v_cache,
                        &s.cos_sin,
                        cs_row_bytes,
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        phys,
                        self.ctx_cap,
                        pos0 + 1,
                    )?;
                    k.gqa_attn_at(
                        &mut cb,
                        &s.q,
                        qw_bytes,
                        &self.k_cache,
                        &self.v_cache,
                        &s.part_o,
                        &s.part_m,
                        &s.part_l,
                        &s.attn_out,
                        qw_bytes,
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        phys,
                        self.ctx_cap,
                        pos0 + 1,
                        ATTN_SPLITS_DECODE,
                        true,
                    )?;
                }
                NanbeigeKvQuant::Q8_0 => {
                    k.rope_kv_norm_q8_0_at(
                        &mut cb,
                        &s.q,
                        0,
                        &s.k,
                        0,
                        &s.v,
                        0,
                        &self.k_cache,
                        &self.v_cache,
                        &s.cos_sin,
                        0,
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        n_layers + phys,
                        self.ctx_cap,
                        pos0,
                    )?;
                    k.gqa_attn_q8_0_at(
                        &mut cb,
                        &s.q,
                        0,
                        &self.k_cache,
                        &self.v_cache,
                        &s.part_o,
                        &s.part_m,
                        &s.part_l,
                        &s.attn_out,
                        0,
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        n_layers + phys,
                        self.ctx_cap,
                        pos0,
                        ATTN_SPLITS_DECODE,
                        true,
                    )?;
                    k.rope_kv_norm_q8_0_at(
                        &mut cb,
                        &s.q,
                        qw_bytes,
                        &s.k,
                        kvw_bytes,
                        &s.v,
                        kvw_bytes,
                        &self.k_cache,
                        &self.v_cache,
                        &s.cos_sin,
                        cs_row_bytes,
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        phys,
                        self.ctx_cap,
                        pos0 + 1,
                    )?;
                    k.gqa_attn_q8_0_at(
                        &mut cb,
                        &s.q,
                        qw_bytes,
                        &self.k_cache,
                        &self.v_cache,
                        &s.part_o,
                        &s.part_m,
                        &s.part_l,
                        &s.attn_out,
                        qw_bytes,
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        phys,
                        self.ctx_cap,
                        pos0 + 1,
                        ATTN_SPLITS_DECODE,
                        true,
                    )?;
                }
            }

            k.gemm(&mut cb, &lw.attn_output, &s.attn_out, &s.proj_out, 2)?;
            self.maybe_apply_lora(
                &mut cb,
                phys,
                crate::lora::LoraTarget::OProj,
                &s.attn_out,
                &s.proj_out,
                2,
            )?;
            k.add_rmsnorm(
                &mut cb,
                &s.hidden,
                &s.proj_out,
                &lw.ffn_norm,
                &s.normed,
                h,
                2,
                eps,
            )?;

            k.gemm(&mut cb, &lw.ffn_gate, &s.normed, &s.gate, 2)?;
            self.maybe_apply_lora(
                &mut cb,
                phys,
                crate::lora::LoraTarget::GateProj,
                &s.normed,
                &s.gate,
                2,
            )?;
            k.gemm(&mut cb, &lw.ffn_up, &s.normed, &s.up, 2)?;
            self.maybe_apply_lora(
                &mut cb,
                phys,
                crate::lora::LoraTarget::UpProj,
                &s.normed,
                &s.up,
                2,
            )?;
            k.swiglu(&mut cb, &s.gate, &s.up, &s.gate, ffn, 2)?;
            k.gemm(&mut cb, &lw.ffn_down, &s.gate, &s.proj_out, 2)?;
            self.maybe_apply_lora(
                &mut cb,
                phys,
                crate::lora::LoraTarget::DownProj,
                &s.gate,
                &s.proj_out,
                2,
            )?;

            if phys + 1 == n_layers {
                k.add_rmsnorm_at(
                    &mut cb,
                    &s.hidden,
                    0,
                    &s.proj_out,
                    0,
                    &self.output_norm,
                    &s.normed,
                    0,
                    h,
                    1,
                    eps,
                )?;
                if self.cfg.has_inter_loop_norm(phys) {
                    k.add_rmsnorm_at(
                        &mut cb,
                        &s.hidden,
                        h_bytes,
                        &s.proj_out,
                        h_bytes,
                        &self.output_norm,
                        &s.hidden,
                        h_bytes,
                        h,
                        1,
                        eps,
                    )?;
                    k.copy_rows_at(&mut cb, &s.hidden, &s.normed, h_bytes, h, 1, 1)?;
                } else {
                    k.add_rmsnorm_at(
                        &mut cb,
                        &s.hidden,
                        h_bytes,
                        &s.proj_out,
                        h_bytes,
                        &self.output_norm,
                        &s.normed,
                        h_bytes,
                        h,
                        1,
                        eps,
                    )?;
                }
                k.copy_rows(&mut cb, &s.hidden, &s.early_hidden, h, 1, 1)?;
            } else {
                k.add(&mut cb, &s.hidden, &s.proj_out, 2 * h)?;
            }
        }

        k.gemm(&mut cb, self.lm_head(), &s.normed, &s.logits, 2)?;
        k.argmax(
            &mut cb,
            &s.logits,
            &s.argmax_val,
            &s.argmax_idx,
            &s.out_tok,
            self.cfg.vocab_size,
            2,
        )?;
        cb.finish()?;

        let mut out_bytes = [0_u8; 8];
        self.scratch.out_tok.download_at(0, &mut out_bytes)?;
        let verified = u32::from_le_bytes([out_bytes[0], out_bytes[1], out_bytes[2], out_bytes[3]]);
        let next_draft =
            u32::from_le_bytes([out_bytes[4], out_bytes[5], out_bytes[6], out_bytes[7]]);
        self.pos = pos0 + 1;
        let accepted = verified == draft_token;
        self.early_loop_primed_pos = accepted.then_some(self.pos);
        Ok((verified, next_draft, accepted))
    }

    /// Read the last single-token logits row (`[vocab]`) from unified GPU memory.
    pub fn read_last_logits(&self) -> Result<Vec<f32>, Refusal> {
        self.read_batch_logits(1)
    }

    /// Read the first `rows` logit rows (`[rows * vocab]`) from unified GPU memory.
    pub fn read_batch_logits(&self, rows: usize) -> Result<Vec<f32>, Refusal> {
        if rows == 0 || rows > MAX_METAL_BATCH {
            return Err(shape(
                "nanbeige_metal logits",
                format!("invalid rows {rows}"),
            ));
        }
        let n = rows.checked_mul(self.cfg.vocab_size).ok_or(Refusal::Size)?;
        let mut raw = vec![0_u8; n.checked_mul(4).ok_or(Refusal::Size)?];
        self.scratch.logits.download_at(0, &mut raw)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Run a batched verify forward pass (`1..=8` tokens) capturing `tap_layers`,
    /// returning per-row finite greedy next-token predictions on CPU.
    pub fn verify_batch_with_taps(
        &mut self,
        tokens: &[u32],
        tap_layers: &[usize],
    ) -> Result<Vec<u32>, Refusal> {
        let b = tokens.len();
        if b == 0 || b > MAX_METAL_BATCH {
            return Err(shape(
                "nanbeige_metal verify",
                format!("invalid verify batch {b}"),
            ));
        }
        if self.pos + b > self.ctx_cap {
            return Err(shape(
                "nanbeige_metal verify",
                format!("pos {} + {b} exceeds ctx_cap {}", self.pos, self.ctx_cap),
            ));
        }
        self.early_loop_primed_pos = None;
        self.ensure_taps_buf(tap_layers.len())?;

        let pos0 = self.pos;
        self.scratch.toks.upload_at(0, &pack_u32s(tokens))?;
        let cs =
            rope_cos_sin_batch_bytes(self.cfg.head_dim, pos0, b, f64::from(self.cfg.rope_theta));
        self.scratch.cos_sin.upload_at(0, &cs)?;

        let mut cb = self.device.batch()?;
        self.encode_forward(&mut cb, pos0, b, true, false, tap_layers)?;
        cb.finish()?;

        // Read the `b` GPU-computed argmax token IDs directly (`4 * b` bytes).
        let mut raw = vec![0_u8; b * 4];
        self.scratch.out_tok.download_at(0, &mut raw)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Execute one full lossless greedy **`DFlash2`** speculative decode round.
    ///
    /// Returns `(emitted_tokens, n_drafted, n_accepted)`.
    pub fn step_dflash2_greedy(
        &mut self,
        anchor_token: u32,
        drafter: &mut DFlash2MetalDrafter,
    ) -> Result<(Vec<u32>, usize, usize), Refusal> {
        let bs = drafter.cfg.block_size;
        let max_avail = self.ctx_cap.saturating_sub(self.pos);
        if max_avail < bs || self.pos + bs > drafter.ctx_cap {
            let next = self.step_decode(anchor_token)?;
            return Ok((vec![next], 0, 0));
        }

        let pos0 = self.pos;
        let drafted = drafter.draft_block(anchor_token, pos0, self)?;
        let n_draft = drafted.len();

        let mut verify_toks = Vec::with_capacity(1 + n_draft);
        verify_toks.push(anchor_token);
        verify_toks.extend_from_slice(&drafted);

        let tap_layers = drafter.cfg.target_layers.clone();
        let target_next = self.verify_batch_with_taps(&verify_toks, &tap_layers)?;

        let mut emitted = Vec::with_capacity(1 + n_draft);
        let mut accepted = 0_usize;
        for i in 0..n_draft {
            let pred = target_next[i];
            emitted.push(pred);
            if pred == drafted[i] {
                accepted += 1;
            } else {
                break;
            }
        }
        if accepted == n_draft {
            emitted.push(target_next[n_draft]);
        }

        let committed = 1 + accepted;
        self.pos = pos0 + committed;

        if let Some(ref taps_buf) = self.scratch.taps {
            drafter.inject_context(pos0, committed, taps_buf, self)?;
        }

        Ok((emitted, n_draft, accepted))
    }

    /// Execute one full lossless sampled **`DFlash2`** speculative decode round
    /// using exact full-vocabulary `f64` Leviathan/Chen rejection sampling.
    pub fn step_dflash2_sampled(
        &mut self,
        anchor_token: u32,
        drafter: &mut DFlash2MetalDrafter,
        sampler: &crate::sampling::Sampler,
        history: &crate::sampling::History,
    ) -> Result<(Vec<u32>, usize, usize), Refusal> {
        let bs = drafter.cfg.block_size;
        let max_avail = self.ctx_cap.saturating_sub(self.pos);
        if max_avail < bs || self.pos + bs > drafter.ctx_cap {
            let _ = self.step_decode(anchor_token)?;
            let logits = self.read_last_logits()?;
            let scores = history.penalize(sampler, &logits);
            let next = sampler.pick_scores(&scores, self.pos as u64);
            return Ok((vec![next], 0, 0));
        }

        let pos0 = self.pos;
        let proposals = drafter.draft_block_sampled(anchor_token, pos0, self, sampler)?;
        let n_draft = proposals.len();

        let mut verify_toks = Vec::with_capacity(1 + n_draft);
        verify_toks.push(anchor_token);
        for p in &proposals {
            verify_toks.push(p.token);
        }

        let tap_layers = drafter.cfg.target_layers.clone();
        let _ = self.verify_batch_with_taps(&verify_toks, &tap_layers)?;
        let verify_logits = self.read_batch_logits(verify_toks.len())?;
        let vocab = self.cfg.vocab_size;

        let mut hist = history.clone();
        let mut emitted = Vec::with_capacity(1 + n_draft);
        let mut accepted = 0_usize;
        for (i, prop) in proposals.iter().enumerate() {
            let row = &verify_logits[i * vocab..(i + 1) * vocab];
            let scores = hist.penalize(sampler, row);
            let (tok, ok) = sampler.verify_speculative_scores(
                &scores,
                prop.token,
                (&prop.probs, &prop.cand_ids),
                (pos0 + 1 + i) as u64,
            );
            emitted.push(tok);
            hist.push(tok);
            if ok {
                accepted += 1;
            } else {
                break;
            }
        }
        if accepted == n_draft {
            let bonus_row = &verify_logits[n_draft * vocab..(n_draft + 1) * vocab];
            let scores = hist.penalize(sampler, bonus_row);
            let bonus = sampler.pick_scores(&scores, (pos0 + 1 + n_draft) as u64);
            emitted.push(bonus);
        }

        let committed = 1 + accepted;
        self.pos = pos0 + committed;

        if let Some(ref taps_buf) = self.scratch.taps {
            drafter.inject_context(pos0, committed, taps_buf, self)?;
        }

        Ok((emitted, n_draft, accepted))
    }

    /// Export all `total_layers` KV cache slices for positions `0..self.pos`.
    pub fn export_kv_snapshot(&self) -> Result<NanbeigeKvSnapshot, Refusal> {
        let total_layers = self.cfg.total_layers();
        let kv_width = self.cfg.kv_width();
        let seq_len = self.pos;
        let row_bytes = self.kv_quant.row_bytes(kv_width).ok_or(Refusal::Size)?;
        let layer_stride = self.ctx_cap.checked_mul(row_bytes).ok_or(Refusal::Size)?;
        let active_layer_bytes = seq_len.checked_mul(row_bytes).ok_or(Refusal::Size)?;
        let total_bytes = total_layers
            .checked_mul(active_layer_bytes)
            .ok_or(Refusal::Size)?;

        let mut k_bytes = vec![0_u8; total_bytes];
        let mut v_bytes = vec![0_u8; total_bytes];
        if active_layer_bytes > 0 {
            for il in 0..total_layers {
                let src_off = il.checked_mul(layer_stride).ok_or(Refusal::Size)?;
                let dst_off = il.checked_mul(active_layer_bytes).ok_or(Refusal::Size)?;
                self.k_cache
                    .download_at(src_off, &mut k_bytes[dst_off..dst_off + active_layer_bytes])?;
                self.v_cache
                    .download_at(src_off, &mut v_bytes[dst_off..dst_off + active_layer_bytes])?;
            }
        }

        Ok(NanbeigeKvSnapshot {
            seq_len,
            total_layers,
            kv_width,
            kv_quant: self.kv_quant,
            k_bytes,
            v_bytes,
        })
    }

    /// Restore a previously exported [`NanbeigeKvSnapshot`] into unified GPU memory.
    pub fn import_kv_snapshot(&mut self, snap: &NanbeigeKvSnapshot) -> Result<(), Refusal> {
        self.import_kv_snapshot_prefix(snap, snap.seq_len)
    }

    /// Restore the first `copy_len <= snap.seq_len` positions of a previously
    /// exported [`NanbeigeKvSnapshot`] into unified GPU memory (rejecting any
    /// `kv_quant` mismatch fail-closed).
    pub fn import_kv_snapshot_prefix(
        &mut self,
        snap: &NanbeigeKvSnapshot,
        copy_len: usize,
    ) -> Result<(), Refusal> {
        if snap.kv_quant != self.kv_quant {
            return Err(shape(
                "nanbeige_metal import",
                format!(
                    "KV snapshot kv_quant {} != engine kv_quant {}",
                    snap.kv_quant.as_str(),
                    self.kv_quant.as_str()
                ),
            ));
        }
        if snap.total_layers != self.cfg.total_layers() || snap.kv_width != self.cfg.kv_width() {
            return Err(shape("nanbeige_metal import", "KV snapshot shape mismatch"));
        }
        if copy_len > snap.seq_len || copy_len > self.ctx_cap {
            return Err(shape(
                "nanbeige_metal import",
                format!(
                    "copy_len {copy_len} exceeds snapshot {} or ctx_cap {}",
                    snap.seq_len, self.ctx_cap
                ),
            ));
        }
        let row_bytes = self
            .kv_quant
            .row_bytes(snap.kv_width)
            .ok_or(Refusal::Size)?;
        let layer_stride = self.ctx_cap.checked_mul(row_bytes).ok_or(Refusal::Size)?;
        let active_layer_bytes = snap.seq_len.checked_mul(row_bytes).ok_or(Refusal::Size)?;
        let copy_layer_bytes = copy_len.checked_mul(row_bytes).ok_or(Refusal::Size)?;
        let want_bytes = snap
            .total_layers
            .checked_mul(active_layer_bytes)
            .ok_or(Refusal::Size)?;
        if snap.k_bytes.len() != want_bytes || snap.v_bytes.len() != want_bytes {
            return Err(shape(
                "nanbeige_metal import",
                "KV snapshot byte length mismatch",
            ));
        }
        if copy_layer_bytes > 0 {
            for il in 0..snap.total_layers {
                let dst_off = il.checked_mul(layer_stride).ok_or(Refusal::Size)?;
                let src_off = il.checked_mul(active_layer_bytes).ok_or(Refusal::Size)?;
                self.k_cache
                    .upload_at(dst_off, &snap.k_bytes[src_off..src_off + copy_layer_bytes])?;
                self.v_cache
                    .upload_at(dst_off, &snap.v_bytes[src_off..src_off + copy_layer_bytes])?;
            }
        }
        self.pos = copy_len;
        self.early_loop_primed_pos = None;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// DFlash2 Block-Diffusion Speculative Drafter (Metal 4)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct DFlash2MetalLayer {
    attn_norm: Buffer,
    attn_conv_base: Buffer,
    attn_conv_proj: MetalQuantMatrix,
    attn_q_norm: Buffer,
    attn_k_norm: Buffer,
    attn_q: MetalQuantMatrix,
    attn_k: MetalQuantMatrix,
    attn_v: MetalQuantMatrix,
    attn_output: MetalQuantMatrix,
    ffn_norm: Buffer,
    ffn_conv_base: Buffer,
    ffn_conv_proj: MetalQuantMatrix,
    ffn_gate: MetalQuantMatrix,
    ffn_up: MetalQuantMatrix,
    ffn_down: MetalQuantMatrix,
}

#[derive(Debug)]
struct DFlash2MetalScratch {
    toks: Buffer,
    cos_sin: Buffer,
    inp_g: Buffer,
    inj_k: Buffer,
    inj_v: Buffer,
    hidden: Buffer,
    normed: Buffer,
    draft_normed: Buffer,
    conv_dyn: Buffer,
    conv_tmp: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    part_o: Buffer,
    part_m: Buffer,
    part_l: Buffer,
    attn_out: Buffer,
    proj_out: Buffer,
    gate: Buffer,
    up: Buffer,
    logits: Buffer,
    tk_tmp_val: Buffer,
    tk_tmp_idx: Buffer,
    tk_out_val: Buffer,
    tk_out_idx: Buffer,
    sel_gate: Buffer,
}

/// Official **`DFlash2`** GGUF block-diffusion speculative drafter on Apple Silicon Metal 4.
///
/// Shares the target engine's `token_embd` and `lm_head` on GPU (zero duplicate
/// weight bytes) and runs the exact `f64` low-rank selector walk on host CPU.
#[derive(Debug)]
pub struct DFlash2MetalDrafter {
    cfg: DFlash2GgufConfig,
    ctx_cap: usize,
    vram_bytes: usize,
    fc: MetalQuantMatrix,
    enc_output_norm: Buffer,
    output_norm: Buffer,
    tok_norm: Option<Buffer>,
    layers: Vec<DFlash2MetalLayer>,
    selector_hidden: MetalQuantMatrix,
    selector_predecessor: GgmlQuantMatrix,
    selector_successor: GgmlQuantMatrix,
    k_cache: Buffer,
    v_cache: Buffer,
    scratch: DFlash2MetalScratch,
}

impl DFlash2MetalDrafter {
    /// Load a `DFlash2` GGUF drafter compatible with `target_cfg`.
    ///
    /// # Errors
    /// Returns [`Refusal`] on GGUF incompatibility or Metal allocation failure.
    pub fn load(
        device: &Device,
        gguf_path: &Path,
        target_cfg: &NanbeigeConfig,
        ctx_cap: usize,
    ) -> Result<Self, Refusal> {
        let (mut gguf, stamp) = open_pinned_gguf(gguf_path)?;
        let data_start = gguf.data_start();
        let cfg = DFlash2GgufConfig::from_gguf(&gguf)?;
        cfg.check_compatible(target_cfg)?;
        if cfg.block_size > MAX_METAL_BATCH {
            return Err(shape(
                "dflash2 metal load",
                format!(
                    "drafter block_size {} exceeds Metal MAX_METAL_BATCH {MAX_METAL_BATCH}",
                    cfg.block_size
                ),
            ));
        }
        if cfg.selector_top_k != 16 {
            return Err(shape(
                "dflash2 metal load",
                format!(
                    "drafter selector_top_k {} unsupported on Metal (expected 16)",
                    cfg.selector_top_k
                ),
            ));
        }

        let draft_cap = ctx_cap.checked_add(cfg.block_size).ok_or(Refusal::Size)?;
        let h = cfg.hidden_size;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let ffn = cfg.ffn_size;
        let bs = cfg.block_size;
        let n_slots = bs - 1;
        let vocab = target_cfg.vocab_size;
        let conv_proj_w = cfg.conv_proj_width();
        let conv_base_n = 2 * cfg.conv_kernel_size * h;
        let mut vram_bytes = 0_usize;

        let fc_host = GgmlQuantMatrix::read_gguf(&mut gguf, "fc.weight", h, cfg.fc_in_width())?;
        let fc = MetalQuantMatrix::upload(device, &fc_host, &mut vram_bytes)?;
        drop(fc_host);

        let enc_output_norm = upload_f32_buf(
            device,
            &read_gguf_f32_vec(&mut gguf, "enc.output_norm.weight", h)?,
            &mut vram_bytes,
        )?;
        let output_norm = upload_f32_buf(
            device,
            &read_gguf_f32_vec(&mut gguf, "output_norm.weight", h)?,
            &mut vram_bytes,
        )?;
        let tok_norm = if gguf.tensor("token_embd_norm.weight").is_ok() {
            Some(upload_f32_buf(
                device,
                &read_gguf_f32_vec(&mut gguf, "token_embd_norm.weight", h)?,
                &mut vram_bytes,
            )?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let attn_norm = upload_f32_buf(
                device,
                &read_gguf_f32_vec(&mut gguf, &format!("blk.{i}.attn_norm.weight"), h)?,
                &mut vram_bytes,
            )?;
            let attn_conv_base = upload_f32_buf(
                device,
                &read_gguf_f32_vec(&mut gguf, &format!("blk.{i}.attn_conv_base"), conv_base_n)?,
                &mut vram_bytes,
            )?;
            let acp = GgmlQuantMatrix::read_gguf(
                &mut gguf,
                &format!("blk.{i}.attn_conv_proj.weight"),
                conv_proj_w,
                h,
            )?;
            let attn_conv_proj = MetalQuantMatrix::upload(device, &acp, &mut vram_bytes)?;
            drop(acp);

            let attn_q_norm = upload_f32_buf(
                device,
                &read_gguf_f32_vec(
                    &mut gguf,
                    &format!("blk.{i}.attn_q_norm.weight"),
                    cfg.head_dim,
                )?,
                &mut vram_bytes,
            )?;
            let attn_k_norm = upload_f32_buf(
                device,
                &read_gguf_f32_vec(
                    &mut gguf,
                    &format!("blk.{i}.attn_k_norm.weight"),
                    cfg.head_dim,
                )?,
                &mut vram_bytes,
            )?;

            let mq =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.attn_q.weight"), qw, h)?;
            let attn_q = MetalQuantMatrix::upload(device, &mq, &mut vram_bytes)?;
            drop(mq);
            let mk =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.attn_k.weight"), kvw, h)?;
            let attn_k = MetalQuantMatrix::upload(device, &mk, &mut vram_bytes)?;
            drop(mk);
            let mv =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.attn_v.weight"), kvw, h)?;
            let attn_v = MetalQuantMatrix::upload(device, &mv, &mut vram_bytes)?;
            drop(mv);
            let mo = GgmlQuantMatrix::read_gguf(
                &mut gguf,
                &format!("blk.{i}.attn_output.weight"),
                h,
                qw,
            )?;
            let attn_output = MetalQuantMatrix::upload(device, &mo, &mut vram_bytes)?;
            drop(mo);

            let ffn_norm = upload_f32_buf(
                device,
                &read_gguf_f32_vec(&mut gguf, &format!("blk.{i}.ffn_norm.weight"), h)?,
                &mut vram_bytes,
            )?;
            let ffn_conv_base = upload_f32_buf(
                device,
                &read_gguf_f32_vec(&mut gguf, &format!("blk.{i}.ffn_conv_base"), conv_base_n)?,
                &mut vram_bytes,
            )?;
            let fcp = GgmlQuantMatrix::read_gguf(
                &mut gguf,
                &format!("blk.{i}.ffn_conv_proj.weight"),
                conv_proj_w,
                h,
            )?;
            let ffn_conv_proj = MetalQuantMatrix::upload(device, &fcp, &mut vram_bytes)?;
            drop(fcp);

            let mg =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.ffn_gate.weight"), ffn, h)?;
            let ffn_gate = MetalQuantMatrix::upload(device, &mg, &mut vram_bytes)?;
            drop(mg);
            let mu =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.ffn_up.weight"), ffn, h)?;
            let ffn_up = MetalQuantMatrix::upload(device, &mu, &mut vram_bytes)?;
            drop(mu);
            let md =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.ffn_down.weight"), h, ffn)?;
            let ffn_down = MetalQuantMatrix::upload(device, &md, &mut vram_bytes)?;
            drop(md);

            layers.push(DFlash2MetalLayer {
                attn_norm,
                attn_conv_base,
                attn_conv_proj,
                attn_q_norm,
                attn_k_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                ffn_norm,
                ffn_conv_base,
                ffn_conv_proj,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let sh =
            GgmlQuantMatrix::read_gguf(&mut gguf, "selector_hidden.weight", cfg.selector_rank, h)?;
        let selector_hidden = MetalQuantMatrix::upload(device, &sh, &mut vram_bytes)?;
        drop(sh);

        let selector_predecessor = GgmlQuantMatrix::read_gguf(
            &mut gguf,
            "selector_predecessor.weight",
            vocab,
            cfg.selector_rank,
        )?;
        let selector_successor = GgmlQuantMatrix::read_gguf(
            &mut gguf,
            "selector_successor.weight",
            vocab,
            cfg.selector_rank,
        )?;

        let kv_one_bytes = cfg
            .n_layers
            .checked_mul(draft_cap)
            .and_then(|v| v.checked_mul(kvw))
            .and_then(|v| v.checked_mul(2))
            .ok_or(Refusal::Size)?;
        let k_cache = alloc_zeroed(device, kv_one_bytes, &mut vram_bytes)?;
        let v_cache = alloc_zeroed(device, kv_one_bytes, &mut vram_bytes)?;

        let top_k = cfg.selector_top_k;
        if top_k != 16 {
            return Err(shape(
                "dflash2_metal_load",
                format!("Metal DFlash2 requires selector_top_k == 16, got {top_k}"),
            ));
        }
        let max_b = MAX_METAL_BATCH.max(bs);
        let part_meta = cfg.n_heads * bs * ATTN_SPLITS_PREFILL;
        let scratch = DFlash2MetalScratch {
            toks: alloc_buf(device, bs * 4, &mut vram_bytes)?,
            cos_sin: alloc_buf(device, max_b * (cfg.head_dim / 2) * 8, &mut vram_bytes)?,
            inp_g: alloc_buf(device, max_b * h * 4, &mut vram_bytes)?,
            inj_k: alloc_buf(device, max_b * kvw * 4, &mut vram_bytes)?,
            inj_v: alloc_buf(device, max_b * kvw * 4, &mut vram_bytes)?,
            hidden: alloc_buf(device, bs * h * 4, &mut vram_bytes)?,
            normed: alloc_buf(device, bs * h * 4, &mut vram_bytes)?,
            draft_normed: alloc_buf(device, n_slots * h * 4, &mut vram_bytes)?,
            conv_dyn: alloc_buf(device, bs * conv_proj_w * 4, &mut vram_bytes)?,
            conv_tmp: alloc_buf(device, bs * h * 4, &mut vram_bytes)?,
            q: alloc_buf(device, bs * qw * 4, &mut vram_bytes)?,
            k: alloc_buf(device, bs * kvw * 4, &mut vram_bytes)?,
            v: alloc_buf(device, bs * kvw * 4, &mut vram_bytes)?,
            part_o: alloc_buf(device, part_meta * cfg.head_dim * 4, &mut vram_bytes)?,
            part_m: alloc_buf(device, part_meta * 4, &mut vram_bytes)?,
            part_l: alloc_buf(device, part_meta * 4, &mut vram_bytes)?,
            attn_out: alloc_buf(device, bs * qw * 4, &mut vram_bytes)?,
            proj_out: alloc_buf(device, bs * h * 4, &mut vram_bytes)?,
            gate: alloc_buf(device, bs * ffn * 4, &mut vram_bytes)?,
            up: alloc_buf(device, bs * ffn * 4, &mut vram_bytes)?,
            logits: alloc_buf(device, n_slots * vocab * 4, &mut vram_bytes)?,
            tk_tmp_val: alloc_buf(device, n_slots * TOPK16_BLOCKS * top_k * 4, &mut vram_bytes)?,
            tk_tmp_idx: alloc_buf(device, n_slots * TOPK16_BLOCKS * top_k * 4, &mut vram_bytes)?,
            tk_out_val: alloc_buf(device, n_slots * top_k * 4, &mut vram_bytes)?,
            tk_out_idx: alloc_buf(device, n_slots * top_k * 4, &mut vram_bytes)?,
            sel_gate: alloc_buf(device, n_slots * cfg.selector_rank * 4, &mut vram_bytes)?,
        };

        let mut file = gguf.into_reader().into_inner();
        let _ = verify_and_fingerprint_pinned_gguf(&mut file, data_start, &stamp, false)?;

        Ok(Self {
            cfg,
            ctx_cap: draft_cap,
            vram_bytes,
            fc,
            enc_output_norm,
            output_norm,
            tok_norm,
            layers,
            selector_hidden,
            selector_predecessor,
            selector_successor,
            k_cache,
            v_cache,
            scratch,
        })
    }

    /// Validated DFlash2 configuration.
    #[must_use]
    pub const fn config(&self) -> &DFlash2GgufConfig {
        &self.cfg
    }

    /// Approximate total GPU unified-memory bytes allocated by the drafter.
    #[must_use]
    pub const fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    /// Inject `batch` committed target tap rows starting at `pos0` into all
    /// `n_layers` draft KV caches in one command buffer.
    pub fn inject_context(
        &mut self,
        pos0: usize,
        batch: usize,
        taps_buf: &Buffer,
        target: &NanbeigeMetalEngine,
    ) -> Result<(), Refusal> {
        if batch == 0 || batch > MAX_METAL_BATCH {
            return Err(shape(
                "dflash2_metal inject",
                format!("invalid batch {batch}"),
            ));
        }
        if pos0 + batch > self.ctx_cap {
            return Err(shape(
                "dflash2_metal inject",
                format!("pos0 {pos0} + {batch} > draft ctx_cap {}", self.ctx_cap),
            ));
        }
        let k = target.kernels();
        let s = &self.scratch;
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;

        let cs = rope_cos_sin_batch_bytes(
            self.cfg.head_dim,
            pos0,
            batch,
            f64::from(self.cfg.rope_theta),
        );
        s.cos_sin.upload_at(0, &cs)?;

        let mut cb = target.device().batch()?;
        k.gemm(&mut cb, &self.fc, taps_buf, &s.inp_g, batch)?;
        k.rmsnorm(
            &mut cb,
            &s.inp_g,
            &self.enc_output_norm,
            &s.inp_g,
            h,
            batch,
            eps,
        )?;
        for (il, lw) in self.layers.iter().enumerate() {
            k.gemm(&mut cb, &lw.attn_k, &s.inp_g, &s.inj_k, batch)?;
            k.gemm(&mut cb, &lw.attn_v, &s.inp_g, &s.inj_v, batch)?;
            k.head_norm_rope_neox_kv(
                &mut cb,
                &s.q,
                &lw.attn_q_norm,
                &s.inj_k,
                &lw.attn_k_norm,
                &s.inj_v,
                &self.k_cache,
                &self.v_cache,
                &s.cos_sin,
                batch,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                self.cfg.head_dim,
                il,
                self.ctx_cap,
                pos0,
                eps,
                false,
            )?;
        }
        cb.finish()?;
        Ok(())
    }

    #[allow(
        clippy::type_complexity,
        reason = "internal tuple of (unary_vals, cand_ids, gates) host buffers"
    )]
    fn draft_block_raw(
        &mut self,
        anchor_token: u32,
        pos0: usize,
        target: &NanbeigeMetalEngine,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>), Refusal> {
        let bs = self.cfg.block_size;
        let n_slots = bs - 1;
        let top_k = self.cfg.selector_top_k;
        let rank = self.cfg.selector_rank;
        let h = self.cfg.hidden_size;
        let ffn = self.cfg.ffn_size;
        let groups = self.cfg.conv_groups();
        let eps = self.cfg.rms_norm_eps;

        if pos0 + bs > self.ctx_cap {
            return Err(shape(
                "dflash2_metal draft",
                format!("pos0 {pos0} + {bs} > draft ctx_cap {}", self.ctx_cap),
            ));
        }

        let mut toks = vec![self.cfg.mask_token_id; bs];
        toks[0] = anchor_token;
        self.scratch.toks.upload_at(0, &pack_u32s(&toks))?;
        let cs =
            rope_cos_sin_batch_bytes(self.cfg.head_dim, pos0, bs, f64::from(self.cfg.rope_theta));
        self.scratch.cos_sin.upload_at(0, &cs)?;

        let k = target.kernels();
        let s = &self.scratch;
        let mut cb = target.device().batch()?;

        k.embed_lookup(&mut cb, target.token_embd(), &s.toks, &s.hidden, bs)?;
        if let Some(ref tn) = self.tok_norm {
            k.rmsnorm(&mut cb, &s.hidden, tn, &s.hidden, h, bs, eps)?;
        }

        for (il, lw) in self.layers.iter().enumerate() {
            k.rmsnorm(&mut cb, &s.hidden, &lw.attn_norm, &s.normed, h, bs, eps)?;
            k.gemm(&mut cb, &lw.attn_conv_proj, &s.normed, &s.conv_dyn, bs)?;
            k.dflash2_conv(
                &mut cb,
                &s.normed,
                &s.conv_dyn,
                &lw.attn_conv_base,
                &s.conv_tmp,
                bs,
                h,
                bs,
                groups,
                0,
            )?;

            k.gemm(&mut cb, &lw.attn_q, &s.conv_tmp, &s.q, bs)?;
            k.gemm(&mut cb, &lw.attn_k, &s.conv_tmp, &s.k, bs)?;
            k.gemm(&mut cb, &lw.attn_v, &s.conv_tmp, &s.v, bs)?;

            k.head_norm_rope_neox_kv(
                &mut cb,
                &s.q,
                &lw.attn_q_norm,
                &s.k,
                &lw.attn_k_norm,
                &s.v,
                &self.k_cache,
                &self.v_cache,
                &s.cos_sin,
                bs,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                self.cfg.head_dim,
                il,
                self.ctx_cap,
                pos0,
                eps,
                true,
            )?;

            k.gqa_attn(
                &mut cb,
                &s.q,
                &self.k_cache,
                &self.v_cache,
                &s.part_o,
                &s.part_m,
                &s.part_l,
                &s.attn_out,
                bs,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                self.cfg.head_dim,
                il,
                self.ctx_cap,
                pos0,
                ATTN_SPLITS_PREFILL,
                false,
            )?;

            k.gemm(&mut cb, &lw.attn_output, &s.attn_out, &s.proj_out, bs)?;
            k.dflash2_conv(
                &mut cb,
                &s.proj_out,
                &s.conv_dyn,
                &lw.attn_conv_base,
                &s.conv_tmp,
                bs,
                h,
                bs,
                groups,
                1,
            )?;
            k.add_rmsnorm(
                &mut cb,
                &s.hidden,
                &s.conv_tmp,
                &lw.ffn_norm,
                &s.normed,
                h,
                bs,
                eps,
            )?;

            k.gemm(&mut cb, &lw.ffn_conv_proj, &s.normed, &s.conv_dyn, bs)?;
            k.dflash2_conv(
                &mut cb,
                &s.normed,
                &s.conv_dyn,
                &lw.ffn_conv_base,
                &s.conv_tmp,
                bs,
                h,
                bs,
                groups,
                0,
            )?;

            k.gemm(&mut cb, &lw.ffn_gate, &s.conv_tmp, &s.gate, bs)?;
            k.gemm(&mut cb, &lw.ffn_up, &s.conv_tmp, &s.up, bs)?;
            k.swiglu(&mut cb, &s.gate, &s.up, &s.gate, ffn, bs)?;
            k.gemm(&mut cb, &lw.ffn_down, &s.gate, &s.proj_out, bs)?;
            k.dflash2_conv(
                &mut cb,
                &s.proj_out,
                &s.conv_dyn,
                &lw.ffn_conv_base,
                &s.conv_tmp,
                bs,
                h,
                bs,
                groups,
                1,
            )?;
            k.add(&mut cb, &s.hidden, &s.conv_tmp, bs * h)?;
        }

        // Slice draft slots `1..bs` (`n_slots = 7`) into `draft_normed` on GPU.
        k.copy_rows(&mut cb, &s.hidden, &s.draft_normed, h, 1, n_slots)?;
        k.rmsnorm(
            &mut cb,
            &s.draft_normed,
            &self.output_norm,
            &s.draft_normed,
            h,
            n_slots,
            eps,
        )?;
        k.gemm(
            &mut cb,
            target.lm_head(),
            &s.draft_normed,
            &s.logits,
            n_slots,
        )?;
        k.gemm(
            &mut cb,
            &self.selector_hidden,
            &s.draft_normed,
            &s.sel_gate,
            n_slots,
        )?;
        k.topk16(
            &mut cb,
            &s.logits,
            &s.tk_tmp_val,
            &s.tk_tmp_idx,
            &s.tk_out_val,
            &s.tk_out_idx,
            target.config().vocab_size,
            n_slots,
        )?;
        cb.finish()?;

        let mut val_raw = vec![0_u8; n_slots * top_k * 4];
        let mut idx_raw = vec![0_u8; n_slots * top_k * 4];
        let mut gate_raw = vec![0_u8; n_slots * rank * 4];
        s.tk_out_val.download_at(0, &mut val_raw)?;
        s.tk_out_idx.download_at(0, &mut idx_raw)?;
        s.sel_gate.download_at(0, &mut gate_raw)?;

        let unary_vals: Vec<f32> = val_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let cand_ids: Vec<u32> = idx_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let gates: Vec<f32> = gate_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        Ok((unary_vals, cand_ids, gates))
    }

    /// Propose `block_size - 1` greedy draft tokens starting from `anchor_token` at `pos0`.
    pub fn draft_block(
        &mut self,
        anchor_token: u32,
        pos0: usize,
        target: &NanbeigeMetalEngine,
    ) -> Result<Vec<u32>, Refusal> {
        let (unary_vals, cand_ids, gates) = self.draft_block_raw(anchor_token, pos0, target)?;
        dflash2_selector_walk_host(
            &self.cfg,
            anchor_token,
            &unary_vals,
            &cand_ids,
            &gates,
            &self.selector_predecessor,
            &self.selector_successor,
        )
    }

    /// Propose `block_size - 1` sampled draft tokens with exact `Q` distributions
    /// starting from `anchor_token` at `pos0`.
    pub fn draft_block_sampled(
        &mut self,
        anchor_token: u32,
        pos0: usize,
        target: &NanbeigeMetalEngine,
        sampler: &crate::sampling::Sampler,
    ) -> Result<Vec<DraftSlotProposal>, Refusal> {
        let (unary_vals, cand_ids, gates) = self.draft_block_raw(anchor_token, pos0, target)?;
        dflash2_selector_sample_host(
            &self.cfg,
            anchor_token,
            &unary_vals,
            &cand_ids,
            &gates,
            &self.selector_predecessor,
            &self.selector_successor,
            sampler,
            (pos0 + 1) as u64,
        )
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "unit and hardware parity test assertions"
)]
mod tests {
    use super::*;
    use crate::gdn::ptq1::f32_to_f16;
    use crate::kernel_audit::audit_msl_source;
    use crate::nanbeige::quant::{f32_to_bf16, quantize_block_q8_0};
    use crate::nanbeige::reference::{
        apply_rope_neox, apply_rope_norm, dflash2_conv_f64, rmsnorm_f64, swiglu_f64,
    };

    fn dl_f32(buf: &Buffer, n: usize) -> Vec<f32> {
        let mut raw = vec![0_u8; n * 4];
        buf.download_at(0, &mut raw).unwrap();
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn nanbeige_msl_module_passes_static_kernel_audit() {
        let rep = audit_msl_source("nanbeige::msl::SOURCE", msl::SOURCE, Some(msl::ENTRIES));
        assert!(
            rep.is_clean(),
            "MSL audit violations: {:#?}",
            rep.violations
        );
    }

    #[test]
    fn metal_quant_gemm_and_ops_match_f64_reference() {
        let Ok(dev) = Device::open() else {
            return;
        };
        let kernels = NanbeigeMetalKernels::compile(&dev).unwrap();
        let mut tot = 0_usize;

        // Synthetic matrices for all 6 quantization formats.
        let rows = 8_usize;
        let cols = 512_usize;
        let batch = 3_usize;
        let x_host: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32 * 0.137).sin()) * 0.5)
            .collect();
        let x_buf = upload_f32_buf(&dev, &x_host, &mut tot).unwrap();
        let y_buf = alloc_buf(&dev, batch * rows * 4, &mut tot).unwrap();
        let toks_host = [1_u32, 4, 7];
        let toks_buf = alloc_buf(&dev, toks_host.len() * 4, &mut tot).unwrap();
        toks_buf.upload_at(0, &pack_u32s(&toks_host)).unwrap();
        let emb_out = alloc_buf(&dev, toks_host.len() * cols * 4, &mut tot).unwrap();

        // Build deterministic valid raw blocks for Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16.
        let mut cases = Vec::new();
        // Q4_K
        {
            let nb = cols / QK_K;
            let mut data = vec![0_u8; rows * nb * GGML_Q4_K_BLOCK_BYTES];
            for r in 0..rows {
                for b in 0..nb {
                    let off = (r * nb + b) * GGML_Q4_K_BLOCK_BYTES;
                    data[off..off + 2]
                        .copy_from_slice(&f32_to_f16(0.05 + 0.01 * r as f32).to_le_bytes());
                    data[off + 2..off + 4].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
                    for k in 0..12 {
                        data[off + 4 + k] = ((r * 7 + b * 3 + k) % 63) as u8;
                    }
                    for k in 0..128 {
                        data[off + 16 + k] = ((r * 13 + b * 5 + k) % 251) as u8;
                    }
                }
            }
            cases.push(GgmlQuantMatrix {
                kind: GgmlQuantKind::Q4K,
                rows,
                cols,
                bytes: data,
            });
        }
        // Q5_K
        {
            let nb = cols / QK_K;
            let mut data = vec![0_u8; rows * nb * GGML_Q5_K_BLOCK_BYTES];
            for r in 0..rows {
                for b in 0..nb {
                    let off = (r * nb + b) * GGML_Q5_K_BLOCK_BYTES;
                    data[off..off + 2].copy_from_slice(&f32_to_f16(0.04).to_le_bytes());
                    data[off + 2..off + 4].copy_from_slice(&f32_to_f16(0.01).to_le_bytes());
                    for k in 0..12 {
                        data[off + 4 + k] = ((r * 5 + b * 11 + k) % 63) as u8;
                    }
                    for k in 0..32 {
                        data[off + 16 + k] = ((r * 3 + k * 7) % 255) as u8;
                    }
                    for k in 0..128 {
                        data[off + 48 + k] = ((r * 17 + k) % 251) as u8;
                    }
                }
            }
            cases.push(GgmlQuantMatrix {
                kind: GgmlQuantKind::Q5K,
                rows,
                cols,
                bytes: data,
            });
        }
        // Q6_K
        {
            let nb = cols / QK_K;
            let mut data = vec![0_u8; rows * nb * GGML_Q6_K_BLOCK_BYTES];
            for r in 0..rows {
                for b in 0..nb {
                    let off = (r * nb + b) * GGML_Q6_K_BLOCK_BYTES;
                    for k in 0..128 {
                        data[off + k] = ((r * 11 + k * 3) % 251) as u8;
                    }
                    for k in 0..64 {
                        data[off + 128 + k] = ((r * 7 + k * 5) % 251) as u8;
                    }
                    for k in 0..16 {
                        data[off + 192 + k] = ((k as i8) - 8).cast_unsigned().wrapping_add(r as u8);
                    }
                    data[off + 208..off + 210].copy_from_slice(&f32_to_f16(0.025).to_le_bytes());
                }
            }
            cases.push(GgmlQuantMatrix {
                kind: GgmlQuantKind::Q6K,
                rows,
                cols,
                bytes: data,
            });
        }
        // Q8_0
        {
            let nb = cols / QK8_0;
            let mut data = Vec::with_capacity(rows * nb * GGML_Q8_0_BLOCK_BYTES);
            for r in 0..rows {
                for b in 0..nb {
                    let mut vals = [0.0_f32; 32];
                    for (k, v) in vals.iter_mut().enumerate() {
                        *v = ((r * 31 + b * 17 + k) as f32 * 0.21).cos() * 0.4;
                    }
                    data.extend_from_slice(&quantize_block_q8_0(&vals));
                }
            }
            cases.push(GgmlQuantMatrix {
                kind: GgmlQuantKind::Q8_0,
                rows,
                cols,
                bytes: data,
            });
        }
        // F16 & BF16
        {
            let mut d16 = Vec::with_capacity(rows * cols * 2);
            let mut dbf = Vec::with_capacity(rows * cols * 2);
            for r in 0..rows {
                for c in 0..cols {
                    let v = ((r * 19 + c) as f32 * 0.07).sin() * 0.6;
                    d16.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                    dbf.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
            }
            cases.push(GgmlQuantMatrix {
                kind: GgmlQuantKind::F16,
                rows,
                cols,
                bytes: d16,
            });
            cases.push(GgmlQuantMatrix {
                kind: GgmlQuantKind::Bf16,
                rows,
                cols,
                bytes: dbf,
            });
        }

        for mat in &cases {
            let dmat = MetalQuantMatrix::upload(&dev, mat, &mut tot).unwrap();
            for &b_cur in &[1_usize, batch] {
                let mut cb = dev.batch().unwrap();
                kernels.gemm(&mut cb, &dmat, &x_buf, &y_buf, b_cur).unwrap();
                cb.finish().unwrap();

                let y_gpu = dl_f32(&y_buf, b_cur * rows);
                let mut row_tmp = vec![0.0_f32; cols];
                for bi in 0..b_cur {
                    let x_slice = &x_host[bi * cols..(bi + 1) * cols];
                    let y_ref = mat.gemv_f64(x_slice).unwrap();
                    for r in 0..rows {
                        mat.dequant_row_into(r, &mut row_tmp).unwrap();
                        let l1: f64 = row_tmp
                            .iter()
                            .zip(x_slice.iter())
                            .map(|(&w, &x)| (f64::from(w) * f64::from(x)).abs())
                            .sum();
                        let tol = (1e-4 * l1.max(1.0)) as f32;
                        let diff = (y_gpu[bi * rows + r] - y_ref[r]).abs();
                        assert!(
                            diff < tol,
                            "GEMM mismatch {:?} b={b_cur} bi={bi} r={r}: gpu={} ref={} l1={l1}",
                            mat.kind,
                            y_gpu[bi * rows + r],
                            y_ref[r]
                        );
                    }
                }
            }
            let mut cb = dev.batch().unwrap();
            kernels
                .embed_lookup(&mut cb, &dmat, &toks_buf, &emb_out, toks_host.len())
                .unwrap();
            cb.finish().unwrap();

            let emb_gpu = dl_f32(&emb_out, toks_host.len() * cols);
            let mut row_ref = vec![0.0_f32; cols];
            for (bi, &tid) in toks_host.iter().enumerate() {
                mat.dequant_row_into(tid as usize, &mut row_ref).unwrap();
                for c in 0..cols {
                    let diff = (emb_gpu[bi * cols + c] - row_ref[c]).abs();
                    assert!(
                        diff < 1e-5,
                        "Embed mismatch {:?} tok={tid} c={c}: gpu={} ref={}",
                        mat.kind,
                        emb_gpu[bi * cols + c],
                        row_ref[c]
                    );
                }
            }
        }

        // RMSNorm, SwiGLU, DFlash2 conv, NORM RoPE, NEOX RoPE + per-head norm checks.
        let dim = 256_usize;
        let x1: Vec<f32> = (0..2 * dim).map(|i| ((i as f32) * 0.19).sin()).collect();
        let w1: Vec<f32> = (0..dim)
            .map(|i| 0.8 + 0.2 * ((i as f32) * 0.11).cos())
            .collect();
        let bx1 = upload_f32_buf(&dev, &x1, &mut tot).unwrap();
        let bw1 = upload_f32_buf(&dev, &w1, &mut tot).unwrap();
        let by1 = alloc_buf(&dev, 2 * dim * 4, &mut tot).unwrap();
        let mut cb = dev.batch().unwrap();
        kernels
            .rmsnorm(&mut cb, &bx1, &bw1, &by1, dim, 2, 1e-5)
            .unwrap();
        cb.finish().unwrap();
        let y_gpu = dl_f32(&by1, 2 * dim);
        for bi in 0..2 {
            let y_ref = rmsnorm_f64(&x1[bi * dim..(bi + 1) * dim], &w1, 1e-5);
            for i in 0..dim {
                assert!((y_gpu[bi * dim + i] - y_ref[i]).abs() < 1e-5);
            }
        }

        let u1: Vec<f32> = (0..2 * dim).map(|i| ((i as f32) * 0.27).cos()).collect();
        let bu1 = upload_f32_buf(&dev, &u1, &mut tot).unwrap();
        let mut cb = dev.batch().unwrap();
        kernels.swiglu(&mut cb, &bx1, &bu1, &by1, dim, 2).unwrap();
        cb.finish().unwrap();
        let sg_gpu = dl_f32(&by1, 2 * dim);
        let sg_ref = swiglu_f64(&x1, &u1);
        for i in 0..2 * dim {
            assert!((sg_gpu[i] - sg_ref[i]).abs() < 1e-5);
        }

        // DFlash2 dynamic conv check
        let groups = 16_usize;
        let bs = 4_usize;
        let cx: Vec<f32> = (0..bs * dim).map(|i| ((i as f32) * 0.13).sin()).collect();
        let cdyn: Vec<f32> = (0..bs * 4 * groups)
            .map(|i| ((i as f32) * 0.09).cos() * 0.2)
            .collect();
        let cbase: Vec<f32> = (0..4 * dim)
            .map(|i| ((i as f32) * 0.05).sin() * 0.5)
            .collect();
        let bcx = upload_f32_buf(&dev, &cx, &mut tot).unwrap();
        let bcd = upload_f32_buf(&dev, &cdyn, &mut tot).unwrap();
        let bcb = upload_f32_buf(&dev, &cbase, &mut tot).unwrap();
        let bco = alloc_buf(&dev, bs * dim * 4, &mut tot).unwrap();
        for side in 0..2 {
            let mut cb = dev.batch().unwrap();
            kernels
                .dflash2_conv(&mut cb, &bcx, &bcd, &bcb, &bco, bs, dim, bs, groups, side)
                .unwrap();
            cb.finish().unwrap();
            let got = dl_f32(&bco, bs * dim);
            let want = dflash2_conv_f64(&cx, &cdyn, &cbase, bs, dim, bs, groups, side);
            for i in 0..bs * dim {
                assert!(
                    (got[i] - want[i]).abs() < 1e-5,
                    "dflash2_conv side={side} i={i}"
                );
            }
        }

        // NORM RoPE + NEOX RoPE checks
        let hd = 128_usize;
        let pos = 17_usize;
        let mut q_ref: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.17).sin()).collect();
        let mut k_ref: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.23).cos()).collect();
        let v_host: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.31).sin()).collect();
        let bq = upload_f32_buf(&dev, &q_ref, &mut tot).unwrap();
        let bk = upload_f32_buf(&dev, &k_ref, &mut tot).unwrap();
        let bv = upload_f32_buf(&dev, &v_host, &mut tot).unwrap();
        let bkc = alloc_zeroed(&dev, 32 * hd * 2, &mut tot).unwrap();
        let bvc = alloc_zeroed(&dev, 32 * hd * 2, &mut tot).unwrap();
        let cs_bytes = rope_cos_sin_batch_bytes(hd, pos, 1, 120_000_000.0);
        let bcs = alloc_buf(&dev, cs_bytes.len(), &mut tot).unwrap();
        bcs.upload(&cs_bytes).unwrap();
        let mut cb = dev.batch().unwrap();
        kernels
            .rope_kv_norm(
                &mut cb, &bq, &bk, &bv, &bkc, &bvc, &bcs, 1, 1, 1, hd, 0, 32, pos,
            )
            .unwrap();
        cb.finish().unwrap();
        apply_rope_norm(&mut q_ref, 1, hd, pos, 120_000_000.0);
        apply_rope_norm(&mut k_ref, 1, hd, pos, 120_000_000.0);
        let q_got = dl_f32(&bq, hd);
        let k_got = dl_f32(&bk, hd);
        for i in 0..hd {
            assert!((q_got[i] - q_ref[i]).abs() < 1e-5, "NORM RoPE Q[{i}]");
            assert!((k_got[i] - k_ref[i]).abs() < 1e-5, "NORM RoPE K[{i}]");
        }

        // NEOX RoPE + Q/K head norm
        let qn: Vec<f32> = (0..hd)
            .map(|i| 0.9 + 0.1 * (i as f32 * 0.1).sin())
            .collect();
        let kn: Vec<f32> = (0..hd)
            .map(|i| 1.1 - 0.1 * (i as f32 * 0.1).cos())
            .collect();
        let q_in: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.29).sin()).collect();
        let k_in: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.37).cos()).collect();
        let bq2 = upload_f32_buf(&dev, &q_in, &mut tot).unwrap();
        let bk2 = upload_f32_buf(&dev, &k_in, &mut tot).unwrap();
        let bqn = upload_f32_buf(&dev, &qn, &mut tot).unwrap();
        let bkn = upload_f32_buf(&dev, &kn, &mut tot).unwrap();
        let mut cb = dev.batch().unwrap();
        kernels
            .head_norm_rope_neox_kv(
                &mut cb, &bq2, &bqn, &bk2, &bkn, &bv, &bkc, &bvc, &bcs, 1, 1, 1, hd, 0, 32, pos,
                1e-5, true,
            )
            .unwrap();
        cb.finish().unwrap();
        let mut q2_ref = rmsnorm_f64(&q_in, &qn, 1e-5);
        let mut k2_ref = rmsnorm_f64(&k_in, &kn, 1e-5);
        apply_rope_neox(&mut q2_ref, 1, hd, pos, 120_000_000.0);
        apply_rope_neox(&mut k2_ref, 1, hd, pos, 120_000_000.0);
        let q2_got = dl_f32(&bq2, hd);
        let k2_got = dl_f32(&bk2, hd);
        for i in 0..hd {
            assert!((q2_got[i] - q2_ref[i]).abs() < 1e-5, "NEOX RoPE Q[{i}]");
            assert!((k2_got[i] - k2_ref[i]).abs() < 1e-5, "NEOX RoPE K[{i}]");
        }
    }

    #[test]
    fn real_nanbeige_metal_standalone_and_dflash2_live_parity() {
        let Some(model_path) = std::env::var_os("SLIPSTONE_TEST_NANBEIGE_GGUF") else {
            return;
        };
        let Ok(dev) = Device::open() else {
            return;
        };
        let t0 = std::time::Instant::now();
        let mut engine = NanbeigeMetalEngine::load(dev, Path::new(&model_path), 4096).unwrap();
        let load_s = t0.elapsed().as_secs_f64();
        eprintln!(
            "Nanbeige Metal loaded in {load_s:.2}s, GPU mem={:.2} GiB",
            engine.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
        );

        let prompt_ids = engine.tokenizer().encode_single_turn(
            None,
            "Write a short Rust function to compute fibonacci.",
            false,
        );
        let tp0 = std::time::Instant::now();
        let first = engine.prefill(&prompt_ids).unwrap();
        let prefill_s = tp0.elapsed().as_secs_f64();
        let mut standalone = vec![first];
        let td0 = std::time::Instant::now();
        let mut cur = first;
        for _ in 0..63 {
            cur = engine.step_decode(cur).unwrap();
            standalone.push(cur);
            if engine.tokenizer().is_stop(cur) {
                break;
            }
        }
        let decode_s = td0.elapsed().as_secs_f64();
        let text_standalone = engine.tokenizer().decode(&standalone, true);
        eprintln!(
            "Metal standalone: prefill={:.1} tok/s, decode={:.1} tok/s ({} toks)\n--- OUTPUT ---\n{}\n---",
            prompt_ids.len() as f64 / prefill_s,
            (standalone.len().saturating_sub(1)) as f64 / decode_s,
            standalone.len(),
            text_standalone
        );

        // Lossless KV snapshot roundtrip check
        engine.reset();
        let _ = engine.prefill(&prompt_ids[..prompt_ids.len() - 1]).unwrap();
        let snap = engine.export_kv_snapshot().unwrap();
        engine.reset();
        engine.import_kv_snapshot(&snap).unwrap();
        let snap_first = engine.step_decode(*prompt_ids.last().unwrap()).unwrap();
        assert_eq!(snap_first, first, "Metal KV snapshot roundtrip diverged!");

        // DFlash2 live lossless parity & speedup check
        if let Some(draft_path) = std::env::var_os("SLIPSTONE_TEST_NANBEIGE_DFLASH2_GGUF") {
            let mut drafter = DFlash2MetalDrafter::load(
                engine.device(),
                Path::new(&draft_path),
                engine.config(),
                4096,
            )
            .unwrap();
            engine.reset();
            let d_first = engine
                .prefill_with_dflash2(&prompt_ids, &mut drafter)
                .unwrap();
            assert_eq!(d_first, first, "DFlash2 prefill first token diverged!");

            let mut spec = vec![d_first];
            let mut anchor = d_first;
            let mut total_drafted = 0_usize;
            let mut total_accepted = 0_usize;
            let ts0 = std::time::Instant::now();
            while spec.len() < standalone.len() {
                let (emitted, nd, na) = engine.step_dflash2_greedy(anchor, &mut drafter).unwrap();
                total_drafted += nd;
                total_accepted += na;
                let mut stopped = false;
                for &tok in &emitted {
                    spec.push(tok);
                    anchor = tok;
                    if engine.tokenizer().is_stop(tok) || spec.len() >= standalone.len() {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
            }
            let spec_s = ts0.elapsed().as_secs_f64();
            let spec_tps = (spec.len().saturating_sub(1)) as f64 / spec_s;
            let accept_pct = if total_drafted > 0 {
                100.0 * total_accepted as f64 / total_drafted as f64
            } else {
                0.0
            };
            eprintln!(
                "Metal DFlash2: decode={spec_tps:.1} tok/s ({:.2}x), accepted={total_accepted}/{total_drafted} ({accept_pct:.1}%)",
                spec_tps / ((standalone.len().saturating_sub(1)) as f64 / decode_s),
            );
            assert_eq!(
                &spec[..standalone.len()],
                &standalone[..],
                "Metal DFlash2 lossless parity mismatch vs standalone!"
            );
        }
    }

    #[test]
    fn metal_lora_add_matches_f64_oracle() {
        let Ok(dev) = Device::open() else {
            return;
        };
        let kernels = NanbeigeMetalKernels::compile(&dev).unwrap();
        for &(batch, in_dim, out_dim, rank, scale) in &[
            (1_usize, 512_usize, 384_usize, 16_usize, 0.25_f32),
            (5, 33, 270, 64, 0.5),
        ] {
            let x: Vec<f32> = (0..batch * in_dim)
                .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.04)
                .collect();
            let a: Vec<f32> = (0..rank * in_dim)
                .map(|i| (((i * 7 + 3) % 23) as f32 - 11.0) * 0.03)
                .collect();
            let b: Vec<f32> = (0..out_dim * rank)
                .map(|i| (((i * 11 + 1) % 31) as f32 - 15.0) * 0.02)
                .collect();
            let y0: Vec<f32> = (0..batch * out_dim)
                .map(|i| (((i * 5 + 2) % 19) as f32 - 9.0) * 0.1)
                .collect();

            let mut dummy = 0_usize;
            let bx = upload_f32_buf(&dev, &x, &mut dummy).unwrap();
            let ba = upload_f32_buf(&dev, &a, &mut dummy).unwrap();
            let bb = upload_f32_buf(&dev, &b, &mut dummy).unwrap();
            let by = upload_f32_buf(&dev, &y0, &mut dummy).unwrap();
            let bh = alloc_buf(&dev, batch * rank * 4, &mut dummy).unwrap();

            let mut cb = dev.batch().unwrap();
            kernels
                .encode_lora_add_f32(
                    &mut cb, &bx, &ba, &bb, &bh, &by, batch, in_dim, out_dim, rank, scale,
                )
                .unwrap();
            cb.finish().unwrap();

            let mut raw = vec![0_u8; batch * out_dim * 4];
            by.download(&mut raw).unwrap();
            let got: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            for bi in 0..batch {
                let mut h_ref = vec![0.0_f64; rank];
                for r in 0..rank {
                    let mut acc = 0.0_f64;
                    for k in 0..in_dim {
                        acc += f64::from(a[r * in_dim + k]) * f64::from(x[bi * in_dim + k]);
                    }
                    h_ref[r] = acc * f64::from(scale);
                }
                for o in 0..out_dim {
                    let mut acc = f64::from(y0[bi * out_dim + o]);
                    for r in 0..rank {
                        acc += f64::from(b[o * rank + r]) * h_ref[r];
                    }
                    let err = (f64::from(got[bi * out_dim + o]) - acc).abs();
                    assert!(
                        err < 1e-4,
                        "metal lora mismatch b={bi} o={o} gpu={} ref={acc} err={err}",
                        got[bi * out_dim + o]
                    );
                }
            }
        }
    }

    #[test]
    fn metal_q8_0_kv_rope_and_gqa_match_f64_reference() {
        let Ok(dev) = Device::open() else {
            return;
        };
        let kernels = NanbeigeMetalKernels::compile(&dev).unwrap();

        let batch = 5_usize;
        let n_heads = 12_usize;
        let n_kv_heads = 4_usize;
        let head_dim = 128_usize;
        let ctx_cap = 32_usize;
        let layer_idx = 1_usize;
        let total_layers = 2_usize;
        let pos0 = 3_usize;
        let kvw = n_kv_heads * head_dim;
        let row_bytes = NanbeigeKvQuant::Q8_0.row_bytes(kvw).unwrap();

        let mut q_host = vec![0.0_f32; batch * n_heads * head_dim];
        let mut k_host = vec![0.0_f32; batch * kvw];
        let mut v_host = vec![0.0_f32; batch * kvw];
        for b in 0..batch {
            let amp = if b == 2 { 1e-12_f32 } else { 0.15_f32 };
            for i in 0..n_heads * head_dim {
                q_host[b * n_heads * head_dim + i] =
                    ((((b * 31 + i * 7 + 3) % 29) as f32) - 14.0) * 0.05;
            }
            for i in 0..kvw {
                k_host[b * kvw + i] = ((((b * 17 + i * 11 + 5) % 23) as f32) - 11.0) * amp;
                v_host[b * kvw + i] = ((((b * 13 + i * 19 + 1) % 27) as f32) - 13.0) * amp;
            }
        }

        let mut q_pre = vec![0.0_f32; pos0 * n_heads * head_dim];
        let mut k_pre = vec![0.0_f32; pos0 * kvw];
        let mut v_pre = vec![0.0_f32; pos0 * kvw];
        for i in 0..q_pre.len() {
            q_pre[i] = (((i * 5 + 1) % 19) as f32 - 9.0) * 0.04;
        }
        for i in 0..k_pre.len() {
            k_pre[i] = (((i * 3 + 7) % 17) as f32 - 8.0) * 0.08;
            v_pre[i] = (((i * 9 + 2) % 21) as f32 - 10.0) * 0.08;
        }

        let cs_pre_bytes = rope_cos_sin_batch_bytes(head_dim, 0, pos0, 120_000_000.0);
        let cs_batch_bytes = rope_cos_sin_batch_bytes(head_dim, pos0, batch, 120_000_000.0);
        let mut dummy = 0_usize;
        let b_cs_pre = alloc_buf(&dev, cs_pre_bytes.len(), &mut dummy).unwrap();
        b_cs_pre.upload_at(0, &cs_pre_bytes).unwrap();
        let b_cs = alloc_buf(&dev, cs_batch_bytes.len(), &mut dummy).unwrap();
        b_cs.upload_at(0, &cs_batch_bytes).unwrap();
        let b_qp = upload_f32_buf(&dev, &q_pre, &mut dummy).unwrap();
        let b_kp = upload_f32_buf(&dev, &k_pre, &mut dummy).unwrap();
        let b_vp = upload_f32_buf(&dev, &v_pre, &mut dummy).unwrap();
        let b_q = upload_f32_buf(&dev, &q_host, &mut dummy).unwrap();
        let b_k = upload_f32_buf(&dev, &k_host, &mut dummy).unwrap();
        let b_v = upload_f32_buf(&dev, &v_host, &mut dummy).unwrap();

        let kv_bytes = total_layers * ctx_cap * row_bytes;
        let b_kc = alloc_buf(&dev, kv_bytes, &mut dummy).unwrap();
        let b_vc = alloc_buf(&dev, kv_bytes, &mut dummy).unwrap();

        let mut cb = dev.batch().unwrap();
        kernels
            .rope_kv_norm_q8_0(
                &mut cb, &b_qp, &b_kp, &b_vp, &b_kc, &b_vc, &b_cs_pre, pos0, n_heads, n_kv_heads,
                head_dim, layer_idx, ctx_cap, 0,
            )
            .unwrap();
        kernels
            .rope_kv_norm_q8_0(
                &mut cb, &b_q, &b_k, &b_v, &b_kc, &b_vc, &b_cs, batch, n_heads, n_kv_heads,
                head_dim, layer_idx, ctx_cap, pos0,
            )
            .unwrap();
        cb.finish().unwrap();

        let mut q_rot_raw = vec![0_u8; q_host.len() * 4];
        b_q.download(&mut q_rot_raw).unwrap();
        let q_rot: Vec<f32> = q_rot_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let mut kc_bytes = vec![0_u8; kv_bytes];
        let mut vc_bytes = vec![0_u8; kv_bytes];
        b_kc.download(&mut kc_bytes).unwrap();
        b_vc.download(&mut vc_bytes).unwrap();

        let total_seq = pos0 + batch;
        let dequant_row = |buf: &[u8], pos: usize| -> Vec<f64> {
            let off = (layer_idx * ctx_cap + pos) * row_bytes;
            let row = &buf[off..off + row_bytes];
            let mut out = Vec::with_capacity(kvw);
            for blk in row.chunks_exact(34) {
                let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
                let d = f64::from(crate::gdn::ptq1::f16_to_f32(d_bits));
                for &qb in &blk[2..] {
                    out.push(d * f64::from(qb.cast_signed()));
                }
            }
            out
        };

        assert!(dequant_row(&kc_bytes, pos0 + 2).iter().all(|&x| x == 0.0));
        assert!(dequant_row(&vc_bytes, pos0 + 2).iter().all(|&x| x == 0.0));

        let k_deq: Vec<Vec<f64>> = (0..total_seq).map(|p| dequant_row(&kc_bytes, p)).collect();
        let v_deq: Vec<Vec<f64>> = (0..total_seq).map(|p| dequant_row(&vc_bytes, p)).collect();

        let max_splits = 16_usize;
        let b_po = alloc_buf(
            &dev,
            batch * n_heads * max_splits * head_dim * 4,
            &mut dummy,
        )
        .unwrap();
        let b_pm = alloc_buf(&dev, batch * n_heads * max_splits * 4, &mut dummy).unwrap();
        let b_pl = alloc_buf(&dev, batch * n_heads * max_splits * 4, &mut dummy).unwrap();
        let b_out = alloc_buf(&dev, batch * n_heads * head_dim * 4, &mut dummy).unwrap();

        let scale = 1.0_f64 / (head_dim as f64).sqrt();
        let group = n_heads / n_kv_heads;

        for &causal in &[true, false] {
            for &n_splits in &[1_usize, 4, 16] {
                let mut cb = dev.batch().unwrap();
                kernels
                    .gqa_attn_q8_0(
                        &mut cb, &b_q, &b_kc, &b_vc, &b_po, &b_pm, &b_pl, &b_out, batch, n_heads,
                        n_kv_heads, head_dim, layer_idx, ctx_cap, pos0, n_splits, causal,
                    )
                    .unwrap();
                cb.finish().unwrap();

                let mut out_raw = vec![0_u8; batch * n_heads * head_dim * 4];
                b_out.download(&mut out_raw).unwrap();
                let got: Vec<f32> = out_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();

                for b in 0..batch {
                    let kv_len = if causal { pos0 + b + 1 } else { total_seq };
                    for h in 0..n_heads {
                        let kvh = h / group;
                        let q_off = (b * n_heads + h) * head_dim;
                        let mut scores = Vec::with_capacity(kv_len);
                        let mut max_s = f64::NEG_INFINITY;
                        for t in 0..kv_len {
                            let mut dot = 0.0_f64;
                            for d in 0..head_dim {
                                dot += f64::from(q_rot[q_off + d]) * k_deq[t][kvh * head_dim + d];
                            }
                            let s = dot * scale;
                            max_s = max_s.max(s);
                            scores.push(s);
                        }
                        let mut denom = 0.0_f64;
                        let mut acc = vec![0.0_f64; head_dim];
                        for (t, &s) in scores.iter().enumerate() {
                            let w = (s - max_s).exp();
                            denom += w;
                            for d in 0..head_dim {
                                acc[d] += w * v_deq[t][kvh * head_dim + d];
                            }
                        }
                        for d in 0..head_dim {
                            let ref_v = acc[d] / denom;
                            let g = got[q_off + d];
                            assert!(g.is_finite(), "non-finite Metal GQA Q8_0 output");
                            let err = (f64::from(g) - ref_v).abs();
                            assert!(
                                err < 2e-4,
                                "Metal GQA Q8_0 mismatch causal={causal} splits={n_splits} b={b} h={h} d={d} got={g} ref={ref_v} err={err}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn metal_early_loop_self_spec_matches_standalone_losslessly() {
        let Some(model_path) = std::env::var_os("SLIPSTONE_TEST_NANBEIGE_GGUF") else {
            return;
        };
        let Ok(dev) = Device::open() else { return };
        let mut engine = NanbeigeMetalEngine::load(dev, Path::new(&model_path), 4096).unwrap();
        assert!(engine.supports_early_loop_spec());
        let prompt = engine.tokenizer().encode_single_turn(
            None,
            "Write a short Rust function to compute fibonacci.",
            false,
        );
        let n = 64_usize;

        let first = engine.prefill(&prompt).unwrap();
        let mut baseline = vec![first];
        let mut cur = first;
        let t_base = std::time::Instant::now();
        for _ in 1..n {
            cur = engine.step_decode(cur).unwrap();
            baseline.push(cur);
            if engine.tokenizer().is_stop(cur) {
                break;
            }
        }
        let base_s = t_base.elapsed().as_secs_f64();

        engine.reset();
        let first_e = engine.prefill(&prompt).unwrap();
        assert_eq!(first_e, first);
        let mut spec = vec![first_e];
        let mut draft = engine.early_loop_prime(first_e).unwrap();
        let mut accepted = 0_usize;
        let mut rounds = 0_usize;
        let t_spec = std::time::Instant::now();
        while spec.len() < baseline.len() {
            let (verified, next_draft, ok) = engine.early_loop_step(draft).unwrap();
            rounds += 1;
            if ok {
                accepted += 1;
            }
            spec.push(verified);
            if engine.tokenizer().is_stop(verified) || spec.len() >= baseline.len() {
                break;
            }
            draft = if ok {
                next_draft
            } else {
                engine.early_loop_prime(verified).unwrap()
            };
        }
        let spec_s = t_spec.elapsed().as_secs_f64();
        eprintln!(
            "Early-loop Metal 4: baseline {:.1} tok/s vs early-loop {:.1} tok/s ({:.2}x), accept={accepted}/{rounds} ({:.1}%)",
            (baseline.len() - 1) as f64 / base_s,
            (spec.len() - 1) as f64 / spec_s,
            base_s / spec_s,
            100.0 * accepted as f64 / rounds.max(1) as f64
        );
        assert_eq!(
            spec, baseline,
            "Metal early-loop self-speculation must match standalone greedy tokens exactly"
        );
        engine.reset();
        assert!(engine.early_loop_step(0).is_err());
    }
}
