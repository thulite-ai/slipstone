//! The looped Inkling2 decoder on Metal: weights in shared buffers, the
//! residual stream's bookkeeping compiled once into slot numbers (every
//! value a step makes gets its own slot, so nothing is overwritten while a
//! later stage still reads it), and one forward pass of `rows` tokens
//! encoded into one command buffer (flushed every few visits so the GPU
//! starts while the rest is encoded).
//!
//! A visit's stages, as `graph/model.rs` and [`super::super::engine_ref`]
//! run them: the loop controller's messages and gates (loop passes after
//! the first), the residual mixes with their norms, ONE `q8_0` dispatch for
//! the stacked `wq`, `wr`, `gate_attn`, `wk` and `wv` (each row reading its
//! own input), one BF16 dispatch for the sink and the projected taps, Q's
//! head norm, K and V's short convolutions, norms and cache append (one
//! kernel), the relative table, split-K attention and its merge with the
//! sink and the gate, `wo`, the output convolution and the residual, the
//! FFN mix and norm, the router, the routes grouped by expert, the
//! `q3_g128` w13 with the `SiTU` activation, w2, and the weighted sum with
//! the FFN convolution and the residual.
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
    clippy::too_many_arguments,
    reason = "index arithmetic over a configuration Inkling2ArchConfig::validate and \
              Inkling2MetalEngine::check bound first (every width far below u32)"
)]

use std::cell::RefCell;
use std::path::Path;

use super::super::engine::{
    Bf16Host, HostProj, Inkling2ArchConfig, Inkling2HostWeights, Inkling2LayerHost, LayerVisit,
    Shard, blackwell_layer, st_bf16, st_f32, st_proj, st_read,
};
use super::super::p5::LowBits;
use super::super::{HEAD_DIM, Q8HostMatrix, RESIDUAL_EPSILON, SafeDtype, SafetensorsShard};
use super::params as prm;
use super::{
    CACHE_SPLITS, MAX_COMMITS, MAX_CONV_TAPS, MAX_LOGIT_ROWS, MAX_MIX_SRC, MAX_ROWS, MIN_CHUNK,
    SPLIT_BUDGET, Words, msl,
};
use crate::Refusal;
use crate::ffi::metal::{Arg, Buffer, CommandBatch, Device, Pipeline, RawDispatch};

fn bad(detail: impl Into<String>) -> Refusal {
    super::super::shape("metal engine", detail)
}

fn u32_of(n: usize) -> Result<u32, Refusal> {
    u32::try_from(n).map_err(|_| Refusal::Size)
}

/// Threadgroups for `n` items, `per` a threadgroup (at least one).
fn groups(n: usize, per: usize) -> Result<u32, Refusal> {
    u32_of(n.div_ceil(per.max(1)).max(1))
}

/// The partial row of one attention split: m, l, two pad words, 128 sums.
const PART_FLOATS: usize = 132;

/// The argmax's chunk of logits a threadgroup.
const ARGMAX_CHUNK: usize = 2048;

/// The (row, split) partials a decode step's or a verified block's
/// attention may write: every split of a whole cache, one more for a
/// window's unaligned start, for each of [`MAX_LOGIT_ROWS`] rows.
const ROWS_PARTS: usize = MAX_LOGIT_ROWS * (CACHE_SPLITS + 1);

/// `attn_rows`' split of a pass of `rows` (at most [`MAX_LOGIT_ROWS`]) at
/// `pos0` over a cache of `cap` positions (`window` > 0: a sliding window),
/// `grp` query heads a KV head: (chunk, splits, threads). The chunk is set
/// by the cache alone (never by the pass), so a row's splits are the same
/// in every pass that holds it; `None` past the kernel's 64 pairs.
pub(crate) fn rows_split(
    cap: usize,
    window: usize,
    pos0: usize,
    rows: usize,
    grp: usize,
) -> Option<(usize, usize, usize)> {
    let pairs = rows.checked_mul(grp)?;
    if rows == 0 || rows > MAX_LOGIT_ROWS || pairs == 0 || pairs > 64 {
        return None;
    }
    let chunk = MIN_CHUNK.max(cap.div_ceil(CACHE_SPLITS)).div_ceil(16) * 16;
    let first = if window > 0 && pos0 + 1 > window {
        pos0 + 1 - window
    } else {
        0
    };
    let last = pos0 + rows - 1;
    let nsplit = last / chunk - first / chunk + 1;
    // The partials' scratch holds ROWS_PARTS rows of splits.
    if rows * nsplit > ROWS_PARTS {
        return None;
    }
    Some((chunk, nsplit, 32 * pairs.div_ceil(8).max(8)))
}

/// Visits encoded between flushes of the command buffer.
const FLUSH_VISITS: usize = 6;

/// Elements a host conversion stages at once.
const STAGE: usize = 1 << 20;

macro_rules! pipes {
    ($($name:ident),* $(,)?) => {
        /// The kernel library's compute pipelines, one an entry of
        /// [`msl::ENTRIES`].
        #[allow(
            dead_code,
            reason = "alternate kernels such as moe_w13_r2 are retained for differential parity tests"
        )]
        #[derive(Debug)]
        pub struct MetalKernels {
            $(pub(crate) $name: Pipeline,)*
            /// Metal's compile warnings, if any.
            pub warnings: Option<String>,
        }

        impl MetalKernels {
            /// Compile [`msl::SOURCE`] (fast math off) and make every
            /// pipeline.
            ///
            /// # Errors
            ///
            /// `Metal` with the compile log; as the pipelines.
            pub fn load(device: &Device) -> Result<MetalKernels, Refusal> {
                let lib = device.library(msl::SOURCE, msl::MSL_LANGUAGE)?;
                Ok(MetalKernels {
                    $($name: lib.raw_pipeline(stringify!($name))?,)*
                    warnings: lib.warnings.clone(),
                })
            }

            /// The entries made, in order.
            #[must_use]
            pub fn names() -> &'static [&'static str] {
                &[$(stringify!($name)),*]
            }
        }
    };
}

pipes! {
    embed_norm, rmsnorm_rows, res_mix, q8_gemv_r1, q8_gemv_r5, q8_gemv_r8, bf16_gemv_r1, bf16_gemv_r8,
    q_post, kv_post, rel_table, attn_split, attn_rows, attn_rows_sg4, attn_rows_sg2, attn_flash, attn_combine_gate, conv_residual, router_topk,
    moe_bucket, moe_w13, moe_w13_r2, moe_w2, moe_w2_r2, moe_sum_conv, q8_gemm, bf16_gemm, moe_w13_gemm, moe_w2_gemm,
    gate_combine, argmax_chunks, argmax_final,
    conv_commit, image_rows,
}

/// The grouped expert products on the matrix units ([`msl::MPP_SOURCE`],
/// one MSL 4 library with [`msl::SOURCE`]), where the device compiles it.
#[derive(Debug)]
pub struct MppKernels {
    /// `moe_w13_mpp`.
    pub moe_w13_mpp: Pipeline,
    /// `moe_w2_mpp`.
    pub moe_w2_mpp: Pipeline,
    /// `q8_mpp`.
    pub q8_mpp: Pipeline,
    /// `bf16_mpp`.
    pub bf16_mpp: Pipeline,
    /// `bf16_mpp_8sg`.
    pub bf16_mpp_8sg: Pipeline,
    /// `gate_combine_mpp`.
    pub gate_combine_mpp: Pipeline,
    /// `attn_mpp`.
    pub attn_mpp: Pipeline,
    /// `attn_mpp_fused`.
    pub attn_mpp_fused: Pipeline,
    /// `attn_rows_mpp_1sg`.
    pub attn_rows_mpp_1sg: Pipeline,
    /// `attn_rows_mpp_2sg`.
    pub attn_rows_mpp_2sg: Pipeline,
}

impl MppKernels {
    /// Compile them.
    ///
    /// # Errors
    ///
    /// `Metal` with the compile log (a device or OS without Metal 4's
    /// tensor operations).
    pub fn load(device: &Device) -> Result<MppKernels, Refusal> {
        let src = [msl::SOURCE, msl::MPP_SOURCE].concat();
        let lib = device.library(&src, msl::MPP_LANGUAGE)?;
        Ok(MppKernels {
            moe_w13_mpp: lib.raw_pipeline("moe_w13_mpp")?,
            moe_w2_mpp: lib.raw_pipeline("moe_w2_mpp")?,
            q8_mpp: lib.raw_pipeline("q8_mpp")?,
            bf16_mpp: lib.raw_pipeline("bf16_mpp")?,
            bf16_mpp_8sg: lib.raw_pipeline("bf16_mpp_8sg")?,
            gate_combine_mpp: lib.raw_pipeline("gate_combine_mpp")?,
            attn_mpp: lib.raw_pipeline("attn_mpp")?,
            attn_mpp_fused: lib.raw_pipeline("attn_mpp_fused")?,
            attn_rows_mpp_1sg: lib.raw_pipeline("attn_rows_mpp_1sg")?,
            attn_rows_mpp_2sg: lib.raw_pipeline("attn_rows_mpp_2sg")?,
        })
    }
}

/// Encode one dispatch of `block` threads a threadgroup.
pub(crate) fn go(
    b: &mut CommandBatch<'_>,
    p: &Pipeline,
    grid: [u32; 3],
    block: u32,
    args: &[Arg<'_>],
) -> Result<(), Refusal> {
    b.dispatch(&RawDispatch {
        pipeline: p,
        grid,
        block: [block, 1, 1],
        args,
        threadgroup_mem: &[],
    })
}

/// `buf` at float (or word) `elems`.
pub(crate) fn at(buf: &Buffer, elems: usize) -> Arg<'_> {
    Arg::BufferOffset(buf, elems * 4)
}

/// Inline parameters.
pub(crate) fn pw(w: &Words) -> Arg<'_> {
    Arg::Bytes(w.bytes())
}

/// A shared buffer holding `v`, each element `N` little-endian bytes,
/// converted a stage at a time.
pub(crate) fn put<T: Copy, const N: usize>(
    dev: &Device,
    v: &[T],
    f: fn(T) -> [u8; N],
) -> Result<Buffer, Refusal> {
    let buf = dev.buffer(v.len() * N)?;
    let mut stage = Vec::with_capacity(STAGE.min(v.len()) * N);
    for (i, chunk) in v.chunks(STAGE).enumerate() {
        stage.clear();
        for &x in chunk {
            stage.extend_from_slice(&f(x));
        }
        buf.upload_at(i * STAGE * N, &stage)?;
    }
    Ok(buf)
}

pub(crate) fn put_f32(dev: &Device, v: &[f32]) -> Result<Buffer, Refusal> {
    put(dev, v, f32::to_le_bytes)
}

pub(crate) fn put_u16(dev: &Device, v: &[u16]) -> Result<Buffer, Refusal> {
    put(dev, v, u16::to_le_bytes)
}

#[cfg(test)]
pub(crate) fn put_u32(dev: &Device, v: &[u32]) -> Result<Buffer, Refusal> {
    put(dev, v, u32::to_le_bytes)
}

/// `n` floats from float `off` of `buf`.
///
/// # Errors
///
/// `BufferTooSmall`; `Nil` while a command buffer is in flight.
pub fn read_f32(buf: &Buffer, off: usize, n: usize) -> Result<Vec<f32>, Refusal> {
    let mut raw = vec![0_u8; n * 4];
    buf.download_at(off * 4, &mut raw)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// `n` words from word `off` of `buf`.
///
/// # Errors
///
/// As [`read_f32`].
pub fn read_u32(buf: &Buffer, off: usize, n: usize) -> Result<Vec<u32>, Refusal> {
    let mut raw = vec![0_u8; n * 4];
    buf.download_at(off * 4, &mut raw)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect())
}

const fn align16(n: usize) -> usize {
    n.div_ceil(16) * 16
}

/// `q8_0` matrices stacked by rows in one buffer: the quants, then the
/// scales, then the biases (each part 16-byte aligned).
#[derive(Debug)]
pub(crate) struct Q8Dev {
    pub(crate) buf: Buffer,
    pub(crate) rows: usize,
    pub(crate) k: usize,
    s_off: usize,
    b_off: usize,
}

impl Q8Dev {
    pub(crate) fn stack(dev: &Device, parts: &[&Q8HostMatrix]) -> Result<Q8Dev, Refusal> {
        let k = parts.first().ok_or_else(|| bad("no q8_0 parts"))?.k();
        if parts.iter().any(|m| m.k() != k) || !k.is_multiple_of(64) {
            return Err(bad("q8_0 parts of different widths"));
        }
        let rows: usize = parts.iter().map(|m| m.rows()).sum();
        let g = rows * k / 64;
        let s_off = align16(rows * k);
        let b_off = align16(s_off + 2 * g);
        let buf = dev.buffer(b_off + 2 * g)?;
        let (mut q, mut s, mut b) = (0, s_off, b_off);
        let mut stage = Vec::new();
        for m in parts {
            buf.upload_at(q, m.q())?;
            q += m.q().len();
            for (dst, src) in [(&mut s, m.scales()), (&mut b, m.biases())] {
                stage.clear();
                for &x in src {
                    stage.extend_from_slice(&x.to_le_bytes());
                }
                buf.upload_at(*dst, &stage)?;
                *dst += stage.len();
            }
        }
        Ok(Q8Dev {
            buf,
            rows,
            k,
            s_off,
            b_off,
        })
    }

    /// Allocate an uninitialized `q8_0` buffer of `(rows, k)` with the same
    /// packed `[q | s | b]` layout (for GPU-sliced shortlist heads).
    pub(crate) fn alloc(dev: &Device, rows: usize, k: usize) -> Result<Q8Dev, Refusal> {
        if rows == 0 || k == 0 || !k.is_multiple_of(64) {
            return Err(bad("q8_0 alloc requires positive rows and k % 64 == 0"));
        }
        let g = rows * k / 64;
        let s_off = align16(rows * k);
        let b_off = align16(s_off + 2 * g);
        let buf = dev.buffer(b_off + 2 * g)?;
        Ok(Q8Dev {
            buf,
            rows,
            k,
            s_off,
            b_off,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        self.buf.bytes()
    }

    /// The scales, as an argument.
    pub(crate) fn s_arg(&self) -> Arg<'_> {
        Arg::BufferOffset(&self.buf, self.s_off)
    }

    /// The biases, as an argument.
    pub(crate) fn b_arg(&self) -> Arg<'_> {
        Arg::BufferOffset(&self.buf, self.b_off)
    }
}

/// A low-bit bank in the kernels' three planes (one buffer): the low-bit
/// words at 0, the third-bit words at word `h_off` (q3 only), the scale
/// words at word `s_off`.
#[derive(Debug)]
pub(crate) struct BankDev {
    pub(crate) buf: Buffer,
    pub(crate) h_off: usize,
    pub(crate) s_off: usize,
}

impl BankDev {
    /// Split each group's words (`bits.words()` a group) into the planes.
    pub(crate) fn planes(
        dev: &Device,
        bits: LowBits,
        qw: &[u32],
        sb: &[u32],
    ) -> Result<BankDev, Refusal> {
        let words = bits.words();
        let groups = sb.len();
        if qw.len() != groups * words {
            return Err(bad("a low-bit bank of another length"));
        }
        let high = words - 8;
        let h_off = groups * 8;
        let s_off = h_off + groups * high;
        let buf = dev.buffer(4 * (s_off + groups))?;
        let mut lo = Vec::with_capacity(STAGE.min(groups) * 32);
        let mut hi = Vec::with_capacity(STAGE.min(groups) * 4 * high);
        let per = STAGE / 8;
        for (c, chunk) in qw.chunks(per * words).enumerate() {
            lo.clear();
            hi.clear();
            for g in chunk.chunks_exact(words) {
                for w in &g[..8] {
                    lo.extend_from_slice(&w.to_le_bytes());
                }
                for w in &g[8..] {
                    hi.extend_from_slice(&w.to_le_bytes());
                }
            }
            buf.upload_at(4 * c * per * 8, &lo)?;
            if high > 0 {
                buf.upload_at(4 * (h_off + c * per * high), &hi)?;
            }
        }
        let s: Vec<u8> = sb.iter().flat_map(|w| w.to_le_bytes()).collect();
        buf.upload_at(4 * s_off, &s)?;
        Ok(BankDev { buf, h_off, s_off })
    }
}

/// The loop controller's four gates (attn, k, v, mlp) of one loop layer.
#[derive(Debug)]
struct GatesDev {
    queries: Buffer,
    down: Buffer,
    gain: Buffer,
    forget: Buffer,
}

/// One physical layer's weights on the device.
#[derive(Debug)]
struct LayerDev {
    attn_norm: Buffer,
    attn_query: Option<Buffer>,
    proj: Q8Dev,
    bfp: Buffer,
    bfp_rows: usize,
    wo: Q8Dev,
    /// Optional alternate `wo` (`--concise-delta`) switched in 0 ms per request.
    wo_alt: Option<Q8Dev>,
    rel_scale: Buffer,
    rel_proj: Buffer,
    range: usize,
    q_scale: Buffer,
    k_conv: Buffer,
    v_conv: Buffer,
    attn_conv: Buffer,
    ffn_conv: Buffer,
    ffn_query: Buffer,
    ffn_norm: Buffer,
    router: Buffer,
    router_bias: Buffer,
    bits: LowBits,
    w13: BankDev,
    w2: BankDev,
    gates: Option<GatesDev>,
    bytes: usize,
}

fn q8_of<'a>(p: &'a HostProj, name: &str) -> Result<&'a Q8HostMatrix, Refusal> {
    match p {
        HostProj::Q8(m) => Ok(m),
        HostProj::Bf16(_) => Err(bad(format!(
            "{name}: the Metal engine takes q8_0 attention projections (repack with --attn-quant q8)"
        ))),
    }
}

fn bf16_cat(dev: &Device, parts: &[&Bf16Host]) -> Result<(Buffer, usize), Refusal> {
    let rows = parts.iter().map(|m| m.rows).sum();
    let bits: Vec<u16> = parts.iter().flat_map(|m| m.bits.iter().copied()).collect();
    Ok((put_u16(dev, &bits)?, rows))
}

impl LayerDev {
    fn up(
        dev: &Device,
        cfg: &Inkling2ArchConfig,
        i: usize,
        l: &Inkling2LayerHost,
    ) -> Result<LayerDev, Refusal> {
        let local = cfg.local(i);
        let proj = Q8Dev::stack(
            dev,
            &[
                q8_of(&l.wq, "wq")?,
                q8_of(&l.wr, "wr")?,
                q8_of(&l.w_gate, "gate_attn")?,
                q8_of(&l.wk, "wk")?,
                q8_of(&l.wv, "wv")?,
            ],
        )?;
        let wo = Q8Dev::stack(dev, &[q8_of(&l.wo, "wo")?])?;
        let mut bparts = vec![&l.w_sink];
        match (&l.k_taps, &l.v_taps, local) {
            (Some(k), Some(v), false) => {
                bparts.push(k);
                bparts.push(v);
            }
            (None, None, true) => {}
            _ => {
                return Err(bad(format!(
                    "layer {i}: projected taps on a global layer only"
                )));
            }
        }
        let (bfp, bfp_rows) = bf16_cat(dev, &bparts)?;
        let lowbit = l.lowbit.as_ref().ok_or_else(|| {
            bad(format!(
                "layer {i}: the Metal engine takes low-bit expert banks"
            ))
        })?;
        // No bias selects by the sigmoids alone (as a zero bias does).
        let zero_bias = vec![0.0; cfg.num_experts];
        let bias = l.router_bias.as_ref().unwrap_or(&zero_bias);
        let gates = match &l.messages {
            Some((queries, g)) => {
                let cat = |f: fn(&super::super::engine::GateHost) -> &Bf16Host| {
                    let bits: Vec<u16> = g.iter().flat_map(|x| f(x).bits.iter().copied()).collect();
                    put_u16(dev, &bits)
                };
                Some(GatesDev {
                    queries: put_f32(dev, queries)?,
                    down: cat(|x| &x.down)?,
                    gain: cat(|x| &x.gain)?,
                    forget: cat(|x| &x.forget)?,
                })
            }
            None => None,
        };
        let norms: Vec<f32> = l.attn_norm.iter().flatten().copied().collect();
        let mut d = LayerDev {
            attn_norm: put_f32(dev, &norms)?,
            attn_query: l
                .attn_query
                .as_deref()
                .map(|q| put_f32(dev, q))
                .transpose()?,
            proj,
            bfp,
            bfp_rows,
            wo,
            wo_alt: None,
            rel_scale: put_f32(dev, &l.rel_scale)?,
            rel_proj: put_f32(dev, &l.rel_proj)?,
            range: cfg.rel_range(local),
            q_scale: put_f32(dev, &l.q_scale)?,
            k_conv: put_f32(dev, &l.k_conv)?,
            v_conv: put_f32(dev, &l.v_conv)?,
            attn_conv: put_f32(dev, &l.attn_conv)?,
            ffn_conv: put_f32(dev, &l.ffn_conv)?,
            ffn_query: put_f32(dev, &l.ffn_query)?,
            ffn_norm: put_f32(dev, &l.ffn_norm)?,
            router: put_u16(dev, &l.router.bits)?,
            router_bias: put_f32(dev, bias)?,
            bits: lowbit.bits,
            w13: BankDev::planes(dev, lowbit.bits, &lowbit.w13_qw, &lowbit.w13_sb)?,
            w2: BankDev::planes(dev, lowbit.bits, &lowbit.w2_qw, &lowbit.w2_sb)?,
            gates,
            bytes: 0,
        };
        d.bytes = d.proj.bytes()
            + d.wo.bytes()
            + d.bfp.bytes()
            + d.router.bytes()
            + d.w13.buf.bytes()
            + d.w2.buf.bytes()
            + d.gates.as_ref().map_or(0, |g| {
                g.down.bytes() + g.gain.bytes() + g.forget.bytes() + g.queries.bytes()
            });
        Ok(d)
    }
}

/// One visit's residual bookkeeping, as slot numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VisitProg {
    pub(crate) visit: LayerVisit,
    /// The messages' sources (loop passes after the first).
    pub(crate) msg_srcs: Option<Vec<usize>>,
    /// The attention inputs' mix sources (none: the partial itself).
    pub(crate) in_srcs: Option<Vec<usize>>,
    /// The partial entering the visit.
    pub(crate) partial: usize,
    /// Whether the attention output starts a residual block.
    pub(crate) block_start: bool,
    /// The partial after attention.
    pub(crate) attn_out: usize,
    /// The FFN input's mix sources.
    pub(crate) ffn_srcs: Vec<usize>,
    /// The partial after the FFN.
    pub(crate) ffn_out: usize,
}

/// The whole step's bookkeeping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Program {
    pub(crate) visits: Vec<VisitProg>,
    pub(crate) final_srcs: Vec<usize>,
    pub(crate) slots: usize,
}

/// `graph/model.rs` `forward_inner`'s residual stream over slots (slot 0
/// the embedding's norm), as [`super::super::engine_ref`] keeps it in
/// vectors: blocks, the partial, the loop's prelude and previous pass.
pub(crate) fn compile(cfg: &Inkling2ArchConfig, has_query: &[bool]) -> Result<Program, Refusal> {
    let mut next = 1;
    let mut blocks: Vec<usize> = Vec::new();
    let mut partial = 0;
    let mut prelude: Option<(Vec<usize>, usize)> = None;
    let mut previous: Vec<usize> = Vec::new();
    let mut visits = Vec::new();
    for visit in cfg.plan()? {
        if cfg.loops() && visit.layer == cfg.loop_start {
            if visit.pass == 0 {
                prelude = Some((blocks.clone(), partial));
            } else {
                let (pb, pp) = prelude.clone().ok_or_else(|| bad("pass before prelude"))?;
                previous = blocks.get(pb.len() + 1..).unwrap_or_default().to_vec();
                previous.push(partial);
                blocks = pb;
                partial = pp;
            }
        }
        let msg_srcs = (visit.pass > 0).then(|| previous.clone());
        let query = has_query.get(visit.layer).copied().unwrap_or(false);
        let in_srcs = (!blocks.is_empty() && query).then(|| {
            let mut s = blocks.clone();
            s.push(partial);
            s
        });
        if msg_srcs.is_some() && in_srcs.is_none() {
            return Err(bad("a loop pass with no residual blocks"));
        }
        let entering = partial;
        let block_start = visit.layer % cfg.attn_res_block_size == 0;
        if block_start {
            blocks.push(partial);
        }
        let attn_out = next;
        let mut ffn_srcs = blocks.clone();
        ffn_srcs.push(attn_out);
        let ffn_out = next + 1;
        next += 2;
        partial = ffn_out;
        for s in [&msg_srcs, &in_srcs]
            .into_iter()
            .flatten()
            .chain([&ffn_srcs])
        {
            if s.len() > MAX_MIX_SRC {
                return Err(bad("more than 64 mix sources"));
            }
        }
        visits.push(VisitProg {
            visit,
            msg_srcs,
            in_srcs,
            partial: entering,
            block_start,
            attn_out,
            ffn_srcs,
            ffn_out,
        });
    }
    let mut final_srcs = blocks;
    final_srcs.push(partial);
    if final_srcs.len() > MAX_MIX_SRC {
        return Err(bad("more than 64 mix sources"));
    }
    Ok(Program {
        visits,
        final_srcs,
        slots: next,
    })
}

/// One visit's KV cache: a q4 cache (global visits, by default) or a
/// `q8_0` ring.
#[derive(Debug)]
struct VisitDev {
    kc: Buffer,
    vc: Buffer,
    cap: usize,
    q4: bool,
    window: usize,
}

/// The engine's options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalOptions {
    /// The most rows a forward pass takes (a prefill chunk), at most
    /// [`MAX_ROWS`].
    pub max_rows: usize,
    /// Global visits keep q4 caches (else `q8_0`).
    pub global_q4: bool,
    /// A prefill chunk's products run on the GPU's matrix units (Metal 4
    /// tensor operations, `half` tiles accumulated in f32) where the device
    /// compiles them; else on f32 simdgroup matrices. Decode steps and
    /// verified blocks (at most [`MAX_LOGIT_ROWS`] rows) never use them.
    pub matrix_units: bool,
}

impl Default for MetalOptions {
    fn default() -> MetalOptions {
        MetalOptions {
            max_rows: 128,
            global_q4: true,
            matrix_units: true,
        }
    }
}

/// Per-pass scratch buffers, sized for the row capacity.
#[derive(Debug)]
struct Scratch {
    tokens: Buffer,
    arena: Buffer,
    pair: Buffer,
    normed2: Buffer,
    comp: Buffer,
    gin: Buffer,
    qkv: Buffer,
    xffn: Buffer,
    proj: Buffer,
    bfo: Buffer,
    qn: Buffer,
    qn_h: Buffer,
    rel: Buffer,
    part: Buffer,
    gated: Buffer,
    o: Buffer,
    rlog: Buffer,
    idx: Buffer,
    wts: Buffer,
    order: Buffer,
    rank: Buffer,
    seg: Buffer,
    act: Buffer,
    ybuf: Buffer,
    hfin: Buffer,
    logits: Buffer,
    bestv: Buffer,
    besti: Buffer,
    out_tok: Buffer,
    out_val: Buffer,
    ones: Buffer,
}

/// What a forward pass returns: each kept row's greedy token and capped
/// logit, and the GPU's time.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// The greedy tokens (every row's, or the last row's).
    pub tokens: Vec<u32>,
    /// Their soft-capped logits.
    pub values: Vec<f32>,
    /// The command buffers' GPU time, seconds.
    pub gpu_seconds: f64,
}

/// A position's resumable state: the convolution states and every
/// sliding-window ring (the global caches keep their rows below `pos`).
#[derive(Clone, Debug)]
pub struct MetalCheckpoint {
    pos: usize,
    states: Vec<u8>,
    rings: Vec<(Vec<u8>, Vec<u8>)>,
}

impl MetalCheckpoint {
    /// The position it resumes at.
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }
}

/// The looped Inkling2 decoder on a Metal device.
#[derive(Debug)]
pub struct Inkling2MetalEngine {
    cfg: Inkling2ArchConfig,
    opts: MetalOptions,
    dev: Device,
    k: MetalKernels,
    /// The matrix-unit kernels, when asked for and compiled.
    mpp: Option<MppKernels>,
    head_rows: usize,
    embed: Buffer,
    embed_norm: Buffer,
    output_query: Buffer,
    output_norm: Buffer,
    lm_head: Q8Dev,
    layers: Vec<LayerDev>,
    visits: Vec<VisitDev>,
    prog: Program,
    states: Buffer,
    exts: Buffer,
    /// Per visit, its four convolutions' `(state, ext, channels)` (K, V,
    /// attention output, FFN output), floats.
    conv: Vec<[prm::Commit; 4]>,
    s: Scratch,
    proj_rows: usize,
    bfp_rows: usize,
    pos: usize,
    last: Option<(usize, usize)>,
    pending_keep: Option<usize>,
    weight_bytes: usize,
    /// When `true`, layers with an alternate `wo_alt` (`--concise-delta`) use it.
    fast_mode: bool,
    /// The image embeddings' rows ([`super::IMAGE_BASE`] ids), when set.
    images: Option<(Buffer, usize)>,
    /// While profiling: each dispatch's kernel, in order (each then
    /// flushed into a command buffer of its own).
    prof: RefCell<Option<Vec<&'static str>>>,
}

/// The host side of the embedding, norms and head.
#[derive(Debug)]
struct Globals {
    embed: Vec<u16>,
    embed_norm: Vec<f32>,
    output_query: Vec<f32>,
    output_norm: Vec<f32>,
    head: Q8HostMatrix,
}

impl Inkling2MetalEngine {
    /// An engine over host weights (every projection `q8_0`, low-bit
    /// expert banks), at position 0.
    ///
    /// # Errors
    ///
    /// `Shape` for weights the engine does not take or of other shapes than
    /// `cfg`; as the kernel library and the allocations.
    pub fn new(
        dev: Device,
        cfg: &Inkling2ArchConfig,
        w: &Inkling2HostWeights,
        opts: MetalOptions,
    ) -> Result<Inkling2MetalEngine, Refusal> {
        let head = q8_of(&w.lm_head, "lm_head")?.clone();
        let layers = w
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| LayerDev::up(&dev, cfg, i, l))
            .collect::<Result<Vec<_>, _>>()?;
        let g = Globals {
            embed: w.embed.bits.clone(),
            embed_norm: w.embed_norm.clone(),
            output_query: w.output_query.clone(),
            output_norm: w.output_norm.clone(),
            head,
        };
        Inkling2MetalEngine::assemble(dev, cfg, opts, layers, &g)
    }

    /// Load a slipstone checkpoint directory (`globals.safetensors`
    /// and one `layer-NN.safetensors` a layer, attention repacked to
    /// `q8_0`) a layer at a time, each read, checked and copied into shared
    /// buffers before the next is read.
    ///
    /// # Errors
    ///
    /// `Shape` for a missing tensor or one of another dtype or shape; as
    /// [`Inkling2MetalEngine::new`].
    pub fn load_blackwell(
        dev: Device,
        cfg: &Inkling2ArchConfig,
        dir: &Path,
        opts: MetalOptions,
        progress: &mut dyn FnMut(usize),
    ) -> Result<Inkling2MetalEngine, Refusal> {
        cfg.validate()?;
        let h = cfg.hidden;
        let p = "model.llm.";
        let mut globals: Shard = SafetensorsShard::open(&dir.join("globals.safetensors"))?;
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
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let mut sh: Shard =
                SafetensorsShard::open(&dir.join(format!("layer-{i:02}.safetensors")))?;
            let l = blackwell_layer(cfg, i, &mut sh, &mut globals, cross.as_ref())?;
            layers.push(LayerDev::up(&dev, cfg, i, &l)?);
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
            return Err(bad(format!("a head of {head_rows} rows")));
        }
        let gw = h / 64;
        let (_, q) = st_read(
            &mut globals,
            &format!("{p}unembed.q8.q"),
            &[SafeDtype::U8],
            &[head_rows, h],
        )?;
        let mut half = |name: &str| -> Result<Vec<u16>, Refusal> {
            let (_, raw) = st_read(&mut globals, name, &[SafeDtype::BF16], &[head_rows, gw])?;
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect())
        };
        let scales = half(&format!("{p}unembed.q8.scales"))?;
        let biases = half(&format!("{p}unembed.q8.biases"))?;
        let head = Q8HostMatrix::new(head_rows, h, q, scales, biases)?;
        let embed = st_bf16(&mut globals, &format!("{p}embed.weight"), cfg.vocab_size, h)?;
        let mut small = |name: &str| st_f32(&mut globals, &format!("{p}{name}"), &[h]);
        let g = Globals {
            embed_norm: small("embed_norm.weight")?,
            output_query: small("attn_res.output_query")?,
            output_norm: small("norm.weight")?,
            embed: embed.bits,
            head,
        };
        Inkling2MetalEngine::assemble(dev, cfg, opts, layers, &g)
    }

    fn assemble(
        dev: Device,
        cfg: &Inkling2ArchConfig,
        opts: MetalOptions,
        layers: Vec<LayerDev>,
        g: &Globals,
    ) -> Result<Inkling2MetalEngine, Refusal> {
        cfg.validate()?;
        let h = cfg.hidden;
        let (heads, kvh) = (cfg.num_q_heads, cfg.num_kv_heads);
        let checks: [(bool, &str); 10] = [
            (layers.len() == cfg.num_layers, "one layer each"),
            (
                opts.max_rows > 0 && opts.max_rows <= MAX_ROWS,
                "max_rows in 1..=512",
            ),
            (
                cfg.conv_taps >= 1 && cfg.conv_taps <= MAX_CONV_TAPS,
                "1..=8 conv taps",
            ),
            (heads / kvh <= 4, "at most 4 query heads a KV head"),
            (cfg.rel_dim <= 32, "d_rel at most 32"),
            (h <= 16 * 256, "hidden at most 4,096"),
            (cfg.num_experts <= 256, "at most 256 experts"),
            (cfg.top_k <= 64, "at most 64 routed experts a row"),
            (cfg.top_k * opts.max_rows <= 256 * 64, "routes a pass"),
            (
                cfg.expert_ffn.is_multiple_of(128) && h.is_multiple_of(128),
                "128-wide groups",
            ),
        ];
        if let Some((_, what)) = checks.iter().find(|(ok, _)| !ok) {
            return Err(bad(format!("Metal engine: {what}")));
        }
        let has_query: Vec<bool> = layers.iter().map(|l| l.attn_query.is_some()).collect();
        let prog = compile(cfg, &has_query)?;
        let rows = opts.max_rows;
        let tail = cfg.conv_taps - 1;
        let kvw = kvh * HEAD_DIM;
        let mut visits = Vec::new();
        let mut conv = Vec::new();
        let (mut st_off, mut ex_off) = (0, 0);
        for v in &prog.visits {
            let local = v.visit.local;
            let q4 = !local && opts.global_q4;
            let cap = if local {
                cfg.sliding_window + rows
            } else {
                cfg.kv_capacity
            };
            let row_bytes = if q4 { 72 } else { 136 };
            let bytes = kvh * cap * row_bytes;
            visits.push(VisitDev {
                kc: dev.buffer(bytes)?,
                vc: dev.buffer(bytes)?,
                cap,
                q4,
                window: if local { cfg.sliding_window } else { 0 },
            });
            let mut e = [(0, 0, 0); 4];
            for (slot, ch) in e.iter_mut().zip([kvw, kvw, h, h]) {
                *slot = (st_off, ex_off, ch);
                st_off += tail * ch;
                ex_off += (tail + rows) * ch;
            }
            conv.push(e);
        }
        let qw = heads * HEAD_DIM;
        let proj_rows = layers.iter().map(|l| l.proj.rows).max().unwrap_or(0);
        let bfp_rows = layers.iter().map(|l| l.bfp_rows).max().unwrap_or(0);
        let range_max = cfg.sliding_window.max(cfg.rel_distances);
        let (e, f, kk) = (cfg.num_experts, cfg.expert_ffn, cfg.top_k);
        let rank = cfg.gate_rank;
        let fl = |n: usize| dev.buffer(4 * n.max(1));
        let head_rows = g.head.rows();
        let nchunks = head_rows.div_ceil(ARGMAX_CHUNK);
        let s = Scratch {
            tokens: fl(rows)?,
            arena: fl(prog.slots * rows * h)?,
            pair: fl(4 * rows * 2 * h)?,
            normed2: fl(4 * rows * 2 * h)?,
            comp: fl(4 * rows * rank)?,
            gin: fl(4 * rows * h)?,
            qkv: fl(3 * rows * h)?,
            xffn: fl(rows * h)?,
            proj: fl(rows * proj_rows)?,
            bfo: fl(rows * bfp_rows)?,
            qn: fl(rows * qw)?,
            qn_h: dev.buffer(2 * (rows * qw).max(1))?,
            rel: fl(rows * heads * range_max)?,
            part: fl((SPLIT_BUDGET + rows).max(ROWS_PARTS) * heads * PART_FLOATS)?,
            gated: fl(rows * qw)?,
            o: fl(rows * h)?,
            rlog: fl(rows * e)?,
            idx: fl(rows * kk)?,
            wts: fl(rows * kk)?,
            order: fl(rows * kk)?,
            rank: fl(rows * kk)?,
            seg: fl(3 * e + 1)?,
            act: fl(rows * kk * f)?,
            ybuf: fl(rows * kk * h)?,
            hfin: fl(rows * h)?,
            logits: fl(MAX_LOGIT_ROWS * head_rows)?,
            bestv: fl(MAX_LOGIT_ROWS * nchunks)?,
            besti: fl(MAX_LOGIT_ROWS * nchunks)?,
            out_tok: fl(MAX_LOGIT_ROWS)?,
            out_val: fl(MAX_LOGIT_ROWS)?,
            ones: put_f32(&dev, &vec![1.0; 2 * h])?,
        };
        let lm_head = Q8Dev::stack(&dev, &[&g.head])?;
        let weight_bytes =
            layers.iter().map(|l| l.bytes).sum::<usize>() + lm_head.bytes() + 2 * g.embed.len();
        let k = MetalKernels::load(&dev)?;
        let mpp = if opts.matrix_units {
            MppKernels::load(&dev).ok()
        } else {
            None
        };
        Ok(Inkling2MetalEngine {
            cfg: cfg.clone(),
            opts,
            k,
            mpp,
            head_rows,
            embed: put_u16(&dev, &g.embed)?,
            embed_norm: put_f32(&dev, &g.embed_norm)?,
            output_query: put_f32(&dev, &g.output_query)?,
            output_norm: put_f32(&dev, &g.output_norm)?,
            lm_head,
            layers,
            states: fl(st_off)?,
            exts: fl(ex_off)?,
            visits,
            conv,
            s,
            proj_rows,
            bfp_rows,
            prog,
            pos: 0,
            last: None,
            pending_keep: None,
            weight_bytes,
            fast_mode: false,
            images: None,
            prof: RefCell::new(None),
            dev,
        })
    }

    /// Whether prefill chunks run on the matrix units.
    #[must_use]
    pub const fn matrix_units(&self) -> bool {
        self.mpp.is_some()
    }

    /// The device.
    #[must_use]
    pub const fn device(&self) -> &Device {
        &self.dev
    }

    /// The configuration.
    #[must_use]
    pub const fn config(&self) -> &Inkling2ArchConfig {
        &self.cfg
    }

    /// The next position.
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// The head's rows (the unpadded vocabulary).
    #[must_use]
    pub const fn head_rows(&self) -> usize {
        self.head_rows
    }

    /// The row capacity of one pass.
    #[must_use]
    pub const fn max_rows(&self) -> usize {
        self.opts.max_rows
    }

    /// Bytes of weights in shared buffers.
    #[must_use]
    pub const fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Whether alternate `wo` weights (`--concise-delta`) are active.
    #[must_use]
    pub const fn fast_mode(&self) -> bool {
        self.fast_mode
    }

    /// Whether any layer holds an alternate `wo` delta weight.
    #[must_use]
    pub fn has_fast_mode(&self) -> bool {
        self.layers.iter().any(|l| l.wo_alt.is_some())
    }

    /// Switch between base weights (`false`) and loaded `wo` delta weights (`true`).
    /// Returns the active mode (`false` if no delta weights were loaded).
    pub fn set_fast_mode(&mut self, fast: bool) -> bool {
        self.fast_mode = fast && self.has_fast_mode();
        self.fast_mode
    }

    /// Load differing `attn.wo_ud` `q8_0` projections from a second slipstone
    /// checkpoint (`delta_dir`, e.g. `inkling-2-mini-concise`)
    /// alongside the base weights (`base_dir`) for 0 ms per-request switching.
    ///
    /// Returns `(changed_layers, uploaded_bytes)`.
    ///
    /// # Errors
    ///
    /// `Shape` if a delta shard is malformed, not `q8_0`, or has no differing
    /// `attn.wo_ud` layers.
    pub fn load_wo_delta(
        &mut self,
        base_dir: &Path,
        delta_dir: &Path,
    ) -> Result<(usize, usize), Refusal> {
        let h = self.cfg.hidden;
        let qw = self.cfg.num_q_heads * HEAD_DIM;
        let mut changed = 0_usize;
        let mut uploaded = 0_usize;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let shard_name = format!("layer-{i:02}.safetensors");
            let delta_path = delta_dir.join(&shard_name);
            if !delta_path.exists() {
                continue;
            }
            let base_path = base_dir.join(&shard_name);
            if let (Ok(bc), Ok(dc)) = (
                std::fs::canonicalize(&base_path),
                std::fs::canonicalize(&delta_path),
            ) && bc == dc
            {
                continue;
            }
            let stem = format!("model.llm.layers.{i}.attn.wo_ud");
            let mut delta_sh: Shard = SafetensorsShard::open(&delta_path)?;
            let delta_proj = st_proj(&mut delta_sh, &stem, h, qw)?;
            let delta_q8 = q8_of(&delta_proj, "wo_alt")?;
            if base_path.exists() {
                let mut base_sh: Shard = SafetensorsShard::open(&base_path)?;
                let base_proj = st_proj(&mut base_sh, &stem, h, qw)?;
                let base_q8 = q8_of(&base_proj, "wo")?;
                if delta_q8.q() == base_q8.q()
                    && delta_q8.scales() == base_q8.scales()
                    && delta_q8.biases() == base_q8.biases()
                {
                    continue;
                }
            }
            let alt = Q8Dev::stack(&self.dev, &[delta_q8])?;
            let b = alt.bytes();
            if let Some(prev) = layer.wo_alt.replace(alt) {
                layer.bytes = layer.bytes.saturating_sub(prev.bytes());
                self.weight_bytes = self.weight_bytes.saturating_sub(prev.bytes());
            }
            layer.bytes += b;
            self.weight_bytes += b;
            changed += 1;
            uploaded += b;
        }
        if changed == 0 {
            return Err(bad(format!(
                "concise delta {}: no differing attn.wo_ud layers found",
                delta_dir.display()
            )));
        }
        Ok((changed, uploaded))
    }

    /// Bytes of KV caches.
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        self.visits
            .iter()
            .map(|v| v.kc.bytes() + v.vc.bytes())
            .sum()
    }

    /// Visits of the plan.
    #[must_use]
    pub fn visits(&self) -> usize {
        self.visits.len()
    }

    /// Back to position 0 with zero convolution states.
    ///
    /// # Errors
    ///
    /// As the buffer access.
    pub fn reset(&mut self) -> Result<(), Refusal> {
        self.states.zero()?;
        self.pos = 0;
        self.last = None;
        self.pending_keep = None;
        Ok(())
    }

    /// Keep only the first `keep` rows of the last forward pass: the
    /// position moves to its start plus `keep`, and the convolution states
    /// commit those rows only (the caches' later rows are overwritten
    /// before they are read).
    ///
    /// # Errors
    ///
    /// `Shape` for no pass or more rows than it ran.
    pub fn rewind(&mut self, keep: usize) -> Result<(), Refusal> {
        let (pos0, rows) = self.last.ok_or_else(|| bad("rewind with no pass"))?;
        if keep > rows {
            return Err(bad("rewind past the pass"));
        }
        self.pos = pos0 + keep;
        self.pending_keep = Some(keep);
        Ok(())
    }

    /// The raw (uncapped) head logits of kept row `r` of the last pass.
    ///
    /// # Errors
    ///
    /// As the buffer access.
    pub fn logits(&self, r: usize) -> Result<Vec<f32>, Refusal> {
        read_f32(&self.s.logits, r * self.head_rows, self.head_rows)
    }

    /// The final normed hidden state of row `r` of the last pass.
    ///
    /// # Errors
    ///
    /// As the buffer access.
    pub fn hidden(&self, r: usize) -> Result<Vec<f32>, Refusal> {
        read_f32(&self.s.hfin, r * self.cfg.hidden, self.cfg.hidden)
    }

    /// Slot `slot`'s row `r` of the last pass (the residual stream).
    ///
    /// # Errors
    ///
    /// As the buffer access.
    pub fn slot_row(&self, slot: usize, r: usize) -> Result<Vec<f32>, Refusal> {
        let h = self.cfg.hidden;
        read_f32(&self.s.arena, (slot * self.opts.max_rows + r) * h, h)
    }

    /// The routed experts of the last pass's last visit, `rows` x `top_k`
    /// (the profile's sample of how far a block's rows share experts).
    ///
    /// # Errors
    ///
    /// A read of the scratch refused.
    pub fn last_routes(&self, rows: usize) -> Result<Vec<u32>, Refusal> {
        read_u32(
            &self.s.idx,
            0,
            rows.min(self.opts.max_rows) * self.cfg.top_k,
        )
    }

    /// A scratch buffer by name, for the device tests' stage checks.
    #[cfg(test)]
    pub(crate) fn scratch(&self, name: &str) -> &Buffer {
        match name {
            "proj" => &self.s.proj,
            "bfo" => &self.s.bfo,
            "qn" => &self.s.qn,
            "rel" => &self.s.rel,
            "gated" => &self.s.gated,
            "o" => &self.s.o,
            "xffn" => &self.s.xffn,
            "qkv" => &self.s.qkv,
            "rlog" => &self.s.rlog,
            "idx" => &self.s.idx,
            "wts" => &self.s.wts,
            "act" => &self.s.act,
            "ybuf" => &self.s.ybuf,
            _ => &self.s.hfin,
        }
    }

    /// Visit `v`'s caches as host bytes: (K, V, capacity, q4).
    #[cfg(test)]
    pub(crate) fn cache_bytes(&self, v: usize) -> (Vec<u8>, Vec<u8>, usize, bool) {
        let d = &self.visits[v];
        let mut k = vec![0_u8; d.kc.bytes()];
        let mut vv = vec![0_u8; d.vc.bytes()];
        let _ = d.kc.download(&mut k);
        let _ = d.vc.download(&mut vv);
        (k, vv, d.cap, d.q4)
    }

    /// The stacked projection's and the BF16 rows' widths.
    #[cfg(test)]
    pub(crate) const fn proj_widths(&self) -> (usize, usize) {
        (self.proj_rows, self.bfp_rows)
    }

    /// Visit `v`'s partial after its FFN: its slot.
    #[must_use]
    pub fn visit_out_slot(&self, v: usize) -> Option<usize> {
        self.prog.visits.get(v).map(|p| p.ffn_out)
    }

    /// The partial entering visit `v` (after a loop pass's reset): its
    /// slot, a drafter's tap of that visit.
    #[must_use]
    pub fn visit_in_slot(&self, v: usize) -> Option<usize> {
        self.prog.visits.get(v).map(|p| p.partial)
    }

    /// The residual arena of the last pass (slot `s`, row `r` at float
    /// `(s * max_rows + r) * hidden`).
    pub(crate) const fn arena(&self) -> &Buffer {
        &self.s.arena
    }

    /// The final normed hidden rows of the last pass.
    pub(crate) const fn hfin(&self) -> &Buffer {
        &self.s.hfin
    }

    /// The BF16 embedding table (`[vocab_size, hidden]`).
    pub(crate) const fn embed_table(&self) -> &Buffer {
        &self.embed
    }

    /// The embedding `RMSNorm` weights (`[hidden]` f32).
    pub(crate) const fn embed_norm_weight(&self) -> &Buffer {
        &self.embed_norm
    }

    /// The target's `embed_norm` pipeline (for drafters feeding post-`embed_norm` rows).
    pub(crate) const fn embed_norm_pipe(&self) -> &Pipeline {
        &self.k.embed_norm
    }

    /// The target's `q8_gemv_r5` pipeline (for `2 <= nb <= 5` wide `q8_0` projections).
    pub(crate) const fn q8_gemv_r5_pipe(&self) -> &Pipeline {
        &self.k.q8_gemv_r5
    }

    /// The target's `q8_gemv_r8` pipeline (for `q8_0` shortlist heads).
    pub(crate) const fn q8_gemv_r8_pipe(&self) -> &Pipeline {
        &self.k.q8_gemv_r8
    }

    /// The head (`q8_0`).
    pub(crate) const fn lm_head(&self) -> &Q8Dev {
        &self.lm_head
    }

    /// The head's `(rows, k)`.
    #[must_use]
    pub const fn head_shape(&self) -> (usize, usize) {
        (self.lm_head.rows, self.lm_head.k)
    }

    /// The convolution states as committed now (pending rows first).
    ///
    /// # Errors
    ///
    /// As the command buffer.
    pub fn checkpoint(&mut self) -> Result<MetalCheckpoint, Refusal> {
        self.flush_commit()?;
        let mut states = vec![0_u8; self.states.bytes()];
        self.states.download(&mut states)?;
        let mut rings = Vec::new();
        for v in self.visits.iter().filter(|v| v.window > 0) {
            let mut k = vec![0_u8; v.kc.bytes()];
            let mut vv = vec![0_u8; v.vc.bytes()];
            v.kc.download(&mut k)?;
            v.vc.download(&mut vv)?;
            rings.push((k, vv));
        }
        Ok(MetalCheckpoint {
            pos: self.pos,
            states,
            rings,
        })
    }

    /// Resume at `c` (the global caches must still hold its rows: nothing
    /// was written below its position since).
    ///
    /// # Errors
    ///
    /// `Shape` for a checkpoint of another engine; as the buffer access.
    pub fn restore(&mut self, c: &MetalCheckpoint) -> Result<(), Refusal> {
        let locals = self.visits.iter().filter(|v| v.window > 0).count();
        if c.states.len() != self.states.bytes() || c.rings.len() != locals {
            return Err(bad("a checkpoint of another engine"));
        }
        self.states.upload(&c.states)?;
        for (v, (k, vv)) in self.visits.iter().filter(|v| v.window > 0).zip(&c.rings) {
            v.kc.upload(k)?;
            v.vc.upload(vv)?;
        }
        self.pos = c.pos;
        self.last = None;
        self.pending_keep = None;
        Ok(())
    }

    /// Commit a pending row count now (a batch of its own).
    fn flush_commit(&mut self) -> Result<(), Refusal> {
        if let Some(keep) = self.pending_keep.take() {
            let mut b = self.dev.batch()?;
            self.encode_commit(&mut b, keep)?;
            b.finish()?;
        }
        Ok(())
    }

    fn encode_commit(&self, b: &mut CommandBatch<'_>, keep: usize) -> Result<(), Refusal> {
        let tail = self.cfg.conv_taps - 1;
        if tail == 0 {
            return Ok(());
        }
        let all: Vec<prm::Commit> = self.conv.iter().flatten().copied().collect();
        let max_c = all.iter().map(|e| e.2).max().unwrap_or(1);
        for chunk in all.chunks(MAX_COMMITS) {
            let w = prm::commit(tail, keep, chunk);
            self.d(
                b,
                &self.k.conv_commit,
                [groups(max_c, 256)?, u32_of(chunk.len())?, 1],
                256,
                &[Arg::Buffer(&self.states), Arg::Buffer(&self.exts), pw(&w)],
            )?;
        }
        Ok(())
    }

    /// Run `tokens` (at most the row capacity) at the next positions in one
    /// pass: every row's greedy token with `all_rows` (at most
    /// [`MAX_LOGIT_ROWS`] rows), else the last row's. The position moves
    /// past every row; [`Inkling2MetalEngine::rewind`] keeps fewer.
    ///
    /// # Errors
    ///
    /// `Shape` for no tokens, too many, or a full global cache; as the
    /// command buffer.
    pub fn forward(&mut self, tokens: &[u32], all_rows: bool) -> Result<Step, Refusal> {
        self.forward_inner(tokens, all_rows, false).map(|r| r.0)
    }

    fn forward_inner(
        &mut self,
        tokens: &[u32],
        all_rows: bool,
        each: bool,
    ) -> Result<(Step, Vec<f64>), Refusal> {
        let rows = tokens.len();
        let cfg = &self.cfg;
        if rows == 0 || rows > self.opts.max_rows || (all_rows && rows > MAX_LOGIT_ROWS) {
            return Err(bad(format!("a pass of {rows} rows")));
        }
        if self.pos + rows > cfg.kv_capacity {
            return Err(bad("global cache full"));
        }
        let raw: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.s.tokens.upload(&raw)?;
        let pos0 = self.pos;
        let keep = self.pending_keep.take();
        let out_rows = if all_rows { rows } else { 1 };
        let gpu = {
            let mut b = self.dev.batch()?;
            if let Some(keep) = keep {
                self.encode_commit(&mut b, keep)?;
            }
            self.encode_embed(&mut b, rows)?;
            for vi in 0..self.prog.visits.len() {
                self.encode_visit(&mut b, vi, rows, pos0)?;
                if !each && (vi + 1) % FLUSH_VISITS == 0 {
                    b.flush()?;
                }
            }
            self.encode_head(&mut b, rows, all_rows)?;
            if each {
                b.finish_each()?
            } else {
                vec![b.finish()?]
            }
        };
        self.pos = pos0 + rows;
        self.last = Some((pos0, rows));
        self.pending_keep = Some(rows);
        let step = Step {
            tokens: read_u32(&self.s.out_tok, 0, out_rows)?,
            values: read_f32(&self.s.out_val, 0, out_rows)?,
            gpu_seconds: gpu.iter().sum(),
        };
        Ok((step, gpu))
    }

    /// Encode one dispatch (when profiling, into a command buffer of its
    /// own).
    fn d(
        &self,
        b: &mut CommandBatch<'_>,
        p: &Pipeline,
        grid: [u32; 3],
        block: u32,
        args: &[Arg<'_>],
    ) -> Result<(), Refusal> {
        go(b, p, grid, block, args)?;
        if let Some(names) = self.prof.borrow_mut().as_mut() {
            names.push(p.name());
            b.flush()?;
        }
        Ok(())
    }

    /// [`Inkling2MetalEngine::forward`] with every dispatch in a command
    /// buffer of its own: each kernel's total GPU seconds and dispatches,
    /// largest first (the buffers' own overhead included).
    ///
    /// # Errors
    ///
    /// As [`Inkling2MetalEngine::forward`].
    pub fn profile(
        &mut self,
        tokens: &[u32],
        all_rows: bool,
    ) -> Result<Vec<(&'static str, f64, usize)>, Refusal> {
        self.flush_commit()?;
        *self.prof.borrow_mut() = Some(Vec::new());
        let r = self.forward_inner(tokens, all_rows, true);
        let names = self.prof.borrow_mut().take().unwrap_or_default();
        let times = r?.1;
        let mut by: Vec<(&'static str, f64, usize)> = Vec::new();
        for (n, t) in names.iter().zip(times) {
            match by.iter_mut().find(|e| e.0 == *n) {
                Some(e) => {
                    e.1 += t;
                    e.2 += 1;
                }
                None => by.push((n, t, 1)),
            }
        }
        by.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(by)
    }

    fn slot(&self, slot: usize) -> Arg<'_> {
        at(&self.s.arena, slot * self.opts.max_rows * self.cfg.hidden)
    }

    fn encode_embed(&self, b: &mut CommandBatch<'_>, rows: usize) -> Result<(), Refusal> {
        let c = &self.cfg;
        let w = prm::embed(c.hidden, c.vocab_size, rows, c.norm_eps);
        self.d(
            b,
            &self.k.embed_norm,
            [u32_of(rows)?, 1, 1],
            256,
            &[
                Arg::Buffer(&self.embed),
                Arg::Buffer(&self.s.tokens),
                Arg::Buffer(&self.embed_norm),
                self.slot(0),
                pw(&w),
            ],
        )?;
        if let Some((store, store_rows)) = &self.images {
            let w = prm::image(c.hidden, rows, super::IMAGE_BASE, *store_rows);
            self.d(
                b,
                &self.k.image_rows,
                [u32_of(rows)?, 1, 1],
                256,
                &[
                    Arg::Buffer(store),
                    Arg::Buffer(&self.s.tokens),
                    self.slot(0),
                    pw(&w),
                ],
            )?;
        }
        Ok(())
    }

    /// Keep `rows` image embedding rows on the GPU (zeroed): from now on a
    /// token id of [`super::IMAGE_BASE`] or past embeds as row `(id -
    /// IMAGE_BASE) mod rows` of them, as it is (no token norm), and 0
    /// rows drops them.
    ///
    /// # Errors
    ///
    /// `Shape` when the ids would reach the vocabulary; as the buffer.
    pub fn set_image_rows(&mut self, rows: usize) -> Result<(), Refusal> {
        if rows == 0 {
            self.images = None;
            return Ok(());
        }
        if self.cfg.vocab_size >= super::IMAGE_BASE as usize {
            return Err(bad("a vocabulary that reaches the image ids"));
        }
        let buf = self.dev.buffer(4 * rows * self.cfg.hidden)?;
        buf.zero()?;
        self.images = Some((buf, rows));
        Ok(())
    }

    /// The image rows kept ([`Inkling2MetalEngine::set_image_rows`]).
    #[must_use]
    pub fn image_rows(&self) -> usize {
        self.images.as_ref().map_or(0, |i| i.1)
    }

    /// Write image embedding rows from row `first` (modulo the rows kept),
    /// `values` a whole number of rows of the hidden width.
    ///
    /// # Errors
    ///
    /// `Shape` with no image rows kept, values not whole rows or more rows
    /// than kept; as the upload.
    pub fn write_image_rows(&self, first: usize, values: &[f32]) -> Result<(), Refusal> {
        let h = self.cfg.hidden;
        let (store, rows) = self
            .images
            .as_ref()
            .ok_or_else(|| bad("no image rows kept"))?;
        if !values.len().is_multiple_of(h) || values.len() / h > *rows {
            return Err(bad(format!("{} values for rows of {h}", values.len())));
        }
        for (i, row) in values.chunks_exact(h).enumerate() {
            let at = (first + i) % rows;
            let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            store.upload_at(at * h * 4, &bytes)?;
        }
        Ok(())
    }

    /// A residual mix of `srcs` by `nq` queries from `query` (rows of
    /// hidden), into `out` (query q, row b at `q * out_q + b * out_row`),
    /// normed by `norm`'s rows when given.
    fn mix(
        &self,
        b: &mut CommandBatch<'_>,
        rows: usize,
        srcs: &[usize],
        (query, nq): (&Buffer, usize),
        (out, out_row, out_q): (Arg<'_>, usize, usize),
        norm: Option<&Buffer>,
    ) -> Result<(), Refusal> {
        let c = &self.cfg;
        let h = c.hidden;
        let w = prm::mix(
            h,
            rows,
            c.normalize_residual_values,
            self.opts.max_rows * h,
            h,
            out_row,
            out_q,
            norm.map(|_| (h, c.norm_eps)),
            RESIDUAL_EPSILON,
            srcs,
        );
        self.d(
            b,
            &self.k.res_mix,
            [u32_of(rows)?, u32_of(nq)?, 1],
            256,
            &[
                Arg::Buffer(&self.s.arena),
                Arg::Buffer(query),
                out,
                Arg::Buffer(norm.unwrap_or(&self.s.ones)),
                pw(&w),
            ],
        )
    }

    fn rmsnorm(
        &self,
        b: &mut CommandBatch<'_>,
        (x, in_stride, in_group): (Arg<'_>, usize, usize),
        (w, w_group): (Arg<'_>, usize),
        (y, out_stride, out_group): (Arg<'_>, usize, usize),
        (n, rows, zs, eps): (usize, usize, usize, f32),
    ) -> Result<(), Refusal> {
        let p = prm::norm(
            n, rows, in_stride, out_stride, w_group, in_group, out_group, eps,
        );
        self.d(
            b,
            &self.k.rmsnorm_rows,
            [u32_of(rows)?, 1, u32_of(zs)?],
            256,
            &[x, w, y, pw(&p)],
        )
    }

    /// `y = W x` over `nb` rows of x for a stacked `q8_0` matrix whose rows
    /// read `xs[segment]`.
    fn gemv_q8(
        &self,
        b: &mut CommandBatch<'_>,
        m: &Q8Dev,
        xs: [Arg<'_>; 3],
        segs: (usize, usize),
        (y, y_stride): (Arg<'_>, usize),
        (nb, x_stride): (usize, usize),
    ) -> Result<(), Refusal> {
        let p = prm::gemv(m.rows, m.k, nb, x_stride, y_stride, segs, 0, 0, 0);
        let segs_64 = (segs.0 >= m.rows || segs.0.is_multiple_of(64))
            && (segs.1 >= m.rows || segs.1.is_multiple_of(64));
        let (pipe, grid, block) = if nb > MAX_LOGIT_ROWS && m.k.is_multiple_of(64) && segs_64 {
            if let Some(mk) = self.mpp.as_ref() {
                (&mk.q8_mpp, [groups(m.rows, 128)?, groups(nb, 64)?, 1], 256)
            } else {
                (
                    &self.k.q8_gemm,
                    [groups(m.rows, 64)?, groups(nb, 32)?, 1],
                    128,
                )
            }
        } else if nb == 1 {
            (&self.k.q8_gemv_r1, [groups(m.rows, 32)?, 1, 1], 256)
        } else if nb <= 5 && m.rows >= 4096 {
            (&self.k.q8_gemv_r5, [groups(m.rows, 32)?, 1, 1], 256)
        } else {
            (&self.k.q8_gemv_r8, [groups(m.rows, 64)?, 1, 1], 256)
        };
        let [xa, xb, xc] = xs;
        self.d(
            b,
            pipe,
            grid,
            block,
            &[
                Arg::BufferOffset(&m.buf, 0),
                m.s_arg(),
                m.b_arg(),
                xa,
                xb,
                xc,
                y,
                pw(&p),
            ],
        )
    }

    /// `y = W x` for BF16 `[rows, k]` (in `zs` groups of `w_z` rows).
    fn gemv_bf16(
        &self,
        b: &mut CommandBatch<'_>,
        (w, rows, k): (Arg<'_>, usize, usize),
        xs: [Arg<'_>; 3],
        segs: (usize, usize),
        (y, y_stride): (Arg<'_>, usize),
        (nb, x_stride): (usize, usize),
        (zs, w_z, x_z, y_z): (usize, usize, usize, usize),
    ) -> Result<(), Refusal> {
        let p = prm::gemv(rows, k, nb, x_stride, y_stride, segs, w_z, x_z, y_z);
        let [xa, xb, xc] = xs;
        // Tiled when segments fall on whole tiles (supports zs >= 1 via g.z).
        if nb > MAX_LOGIT_ROWS
            && k.is_multiple_of(32)
            && (segs.0 >= rows || segs.0.is_multiple_of(64))
            && (segs.1 >= rows || segs.1.is_multiple_of(64))
        {
            if let Some(mk) = self.mpp.as_ref()
                && rows >= 512
                && nb >= 64
                && (segs.0 >= rows || segs.0.is_multiple_of(128))
                && (segs.1 >= rows || segs.1.is_multiple_of(128))
            {
                return self.d(
                    b,
                    &mk.bf16_mpp_8sg,
                    [groups(rows, 128)?, groups(nb, 64)?, u32_of(zs)?],
                    256,
                    &[w, xa, xb, xc, y, pw(&p)],
                );
            }
            let pipe = self
                .mpp
                .as_ref()
                .map_or(&self.k.bf16_gemm, |mk| &mk.bf16_mpp);
            return self.d(
                b,
                pipe,
                [groups(rows, 64)?, groups(nb, 32)?, u32_of(zs)?],
                128,
                &[w, xa, xb, xc, y, pw(&p)],
            );
        }
        let (pipe, rptg, block) = if nb == 1 {
            (&self.k.bf16_gemv_r1, 1_usize, 32_u32)
        } else {
            (&self.k.bf16_gemv_r8, 2_usize, 64_u32)
        };
        self.d(
            b,
            pipe,
            [groups(rows, rptg)?, 1, u32_of(zs)?],
            block,
            &[w, xa, xb, xc, y, pw(&p)],
        )
    }

    /// The loop controller's gates `z0..z0 + zs` over `pair` (input and
    /// message halves): the pair's norm, `down`, then gain and forget and
    /// the combination, into `gin`.
    fn gates(
        &self,
        b: &mut CommandBatch<'_>,
        g: &GatesDev,
        rows: usize,
        (z0, zs): (usize, usize),
    ) -> Result<(), Refusal> {
        let c = &self.cfg;
        let (h, r, mr) = (c.hidden, c.gate_rank, self.opts.max_rows);
        let pz = mr * 2 * h;
        // messageGate.apply: the input and the message each normed by its
        // own RMS (rows of hidden), then `down` over the pair.
        self.rmsnorm(
            b,
            (at(&self.s.pair, z0 * pz), h, pz),
            (Arg::Buffer(&self.s.ones), 0),
            (at(&self.s.normed2, z0 * pz), h, pz),
            (h, 2 * rows, zs, RESIDUAL_EPSILON),
        )?;
        let x = at(&self.s.normed2, z0 * pz);
        self.gemv_bf16(
            b,
            (Arg::BufferOffset(&g.down, z0 * r * 2 * h * 2), r, 2 * h),
            [x, x, x],
            (r, r),
            (at(&self.s.comp, z0 * mr * r), r),
            (rows, 2 * h),
            (zs, r, pz, mr * r),
        )?;
        let p = prm::gate(h, rows, r, 2 * h, pz, mr * r, h * r, mr * h);
        let (pipe, grid, block) = if rows > MAX_LOGIT_ROWS
            && let Some(mk) = self.mpp.as_ref()
        {
            (
                &mk.gate_combine_mpp,
                [groups(h, 32)?, groups(rows, 32)?, u32_of(zs)?],
                128,
            )
        } else if r.is_multiple_of(8) && r <= 256 {
            (
                &self.k.gate_combine,
                [groups(h, 32)?, groups(rows, 8)?, u32_of(zs)?],
                256,
            )
        } else {
            (
                &self.k.gate_combine,
                [groups(h, 256)?, u32_of(rows)?, u32_of(zs)?],
                256,
            )
        };
        self.d(
            b,
            pipe,
            grid,
            block,
            &[
                at(&self.s.pair, z0 * pz),
                at(&self.s.comp, z0 * mr * r),
                Arg::BufferOffset(&g.gain, z0 * h * r * 2),
                Arg::BufferOffset(&g.forget, z0 * h * r * 2),
                at(&self.s.gin, z0 * mr * h),
                pw(&p),
            ],
        )
    }

    fn encode_visit(
        &self,
        b: &mut CommandBatch<'_>,
        vi: usize,
        rows: usize,
        pos0: usize,
    ) -> Result<(), Refusal> {
        let c = &self.cfg;
        let vp = &self.prog.visits[vi];
        let l = &self.layers[vp.visit.layer];
        let vd = &self.visits[vi];
        let (h, mr) = (c.hidden, self.opts.max_rows);
        let (heads, kvh) = (c.num_q_heads, c.num_kv_heads);
        let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
        let hr = heads * c.rel_dim;
        let global = !vp.visit.local;
        let pz = mr * 2 * h;
        // The attention inputs: q, k, v rows of qkv (one for a local layer
        // without messages).
        let gates = if vp.msg_srcs.is_some() {
            Some(
                l.gates
                    .as_ref()
                    .ok_or_else(|| bad("a loop pass with no gates"))?,
            )
        } else {
            None
        };
        let distinct = global || gates.is_some();
        let n_in = if distinct { 3 } else { 1 };
        match (&vp.in_srcs, gates) {
            (Some(srcs), Some(g)) => {
                let msgs = vp.msg_srcs.as_deref().unwrap_or_default();
                // Messages into the pairs' second halves, inputs into the first.
                self.mix(
                    b,
                    rows,
                    msgs,
                    (&g.queries, 4),
                    (at(&self.s.pair, h), 2 * h, pz),
                    None,
                )?;
                let q = l.attn_query.as_ref().ok_or_else(|| bad("no attn query"))?;
                self.mix(
                    b,
                    rows,
                    srcs,
                    (q, 3),
                    (at(&self.s.pair, 0), 2 * h, pz),
                    None,
                )?;
                self.gates(b, g, rows, (0, 3))?;
                self.rmsnorm(
                    b,
                    (at(&self.s.gin, 0), h, mr * h),
                    (Arg::Buffer(&l.attn_norm), h),
                    (at(&self.s.qkv, 0), h, mr * h),
                    (h, rows, 3, c.norm_eps),
                )?;
            }
            (Some(srcs), None) => {
                let q = l.attn_query.as_ref().ok_or_else(|| bad("no attn query"))?;
                self.mix(
                    b,
                    rows,
                    srcs,
                    (q, n_in),
                    (at(&self.s.qkv, 0), h, mr * h),
                    Some(&l.attn_norm),
                )?;
            }
            (None, _) => {
                self.rmsnorm(
                    b,
                    (self.slot(vp.partial), h, 0),
                    (Arg::Buffer(&l.attn_norm), h),
                    (at(&self.s.qkv, 0), h, mr * h),
                    (h, rows, n_in, c.norm_eps),
                )?;
            }
        }
        let xin = |i: usize| at(&self.s.qkv, if distinct { i * mr * h } else { 0 });
        // The stacked q8_0 projections and the BF16 sink and taps.
        let (p_rows, b_rows) = (self.proj_rows, self.bfp_rows);
        let k_col = 2 * qw + hr;
        let v_col = k_col + kvw;
        self.gemv_q8(
            b,
            &l.proj,
            [xin(0), xin(1), xin(2)],
            (k_col, v_col),
            (Arg::Buffer(&self.s.proj), p_rows),
            (rows, h),
        )?;
        let taps = kvh * c.conv_taps;
        if rows > MAX_LOGIT_ROWS
            && l.bfp_rows == heads + 2 * taps
            && taps > 0
            && distinct
            && h.is_multiple_of(32)
        {
            for (r0, nr, x) in [
                (0, heads, xin(0)),
                (heads, taps, xin(1)),
                (heads + taps, taps, xin(2)),
            ] {
                self.gemv_bf16(
                    b,
                    (Arg::BufferOffset(&l.bfp, r0 * h * 2), nr, h),
                    [x, x, x],
                    (nr, nr),
                    (at(&self.s.bfo, r0), b_rows),
                    (rows, h),
                    (1, 0, 0, 0),
                )?;
            }
        } else {
            self.gemv_bf16(
                b,
                (Arg::Buffer(&l.bfp), l.bfp_rows, h),
                [xin(0), xin(1), xin(2)],
                (heads, heads + taps),
                (Arg::Buffer(&self.s.bfo), b_rows),
                (rows, h),
                (1, 0, 0, 0),
            )?;
        }
        // Q's head norm.
        let w = prm::q_post(
            heads,
            rows,
            p_rows,
            pos0,
            c.qk_clip,
            c.log_alpha,
            c.log_floor,
            global,
        );
        self.d(
            b,
            &self.k.q_post,
            [u32_of(heads)?, u32_of(rows)?, 1],
            128,
            &[
                Arg::Buffer(&self.s.proj),
                Arg::Buffer(&l.q_scale),
                Arg::Buffer(&self.s.qn),
                Arg::Buffer(&self.s.qn_h),
                pw(&w),
            ],
        )?;
        // K and V: convolution, norms, append.
        let cv = &self.conv[vi];
        let w = prm::kv_post(
            kvh,
            rows,
            p_rows,
            (k_col, v_col),
            b_rows,
            (heads, heads + taps),
            global,
            c.conv_taps,
            vd.cap,
            pos0,
            vd.q4,
            c.qk_clip,
            c.norm_eps,
            mr,
        );
        let kv_z = if rows > 1 && rows <= vd.cap {
            u32_of(rows)?
        } else {
            1
        };
        self.d(
            b,
            &self.k.kv_post,
            [u32_of(kvh)?, 2, kv_z],
            128,
            &[
                Arg::Buffer(&self.s.proj),
                Arg::Buffer(&self.s.bfo),
                Arg::Buffer(&l.k_conv),
                Arg::Buffer(&l.v_conv),
                at(&self.states, cv[0].0),
                at(&self.states, cv[1].0),
                at(&self.exts, cv[0].1),
                at(&self.exts, cv[1].1),
                Arg::Buffer(&vd.kc),
                Arg::Buffer(&vd.vc),
                pw(&w),
            ],
        )?;
        // The relative table.
        let w = prm::rel(
            heads,
            rows,
            c.rel_dim,
            l.range,
            p_rows,
            qw,
            pos0,
            c.rel_clip,
            c.log_alpha,
            c.log_floor,
            global,
        );
        let rel_y = groups(rows, 16)?;
        self.d(
            b,
            &self.k.rel_table,
            [u32_of(heads)?, rel_y, 1],
            256,
            &[
                Arg::Buffer(&self.s.proj),
                Arg::Buffer(&l.rel_scale),
                Arg::Buffer(&l.rel_proj),
                Arg::Buffer(&self.s.rel),
                pw(&w),
            ],
        )?;
        // Split-K attention: a decode step or a verified block in one
        // threadgroup a (split, KV head) for all its rows (`attn_rows`:
        // each position's K and V read once a pass, and every row's result
        // that of its own decode step); a prefill chunk's rows in query
        // tiles staging each position's K and V once a tile; then the merge
        // with the sink and the gate.
        let last_seq = pos0 + rows;
        let grp = heads / kvh;
        let attn_bufs = [
            Arg::Buffer(&self.s.qn),
            Arg::Buffer(&vd.kc),
            Arg::Buffer(&vd.vc),
            Arg::Buffer(&self.s.rel),
            Arg::Buffer(&self.s.part),
        ];
        let scale = (1.0 / (HEAD_DIM as f64).sqrt()) as f32;
        let (nsplit, attn_fused) = if let Some((chunk, nsplit, threads)) =
            rows_split(vd.cap, vd.window, pos0, rows, grp)
        {
            let w = prm::attn(
                heads, kvh, vd.cap, vd.window, l.range, rows, pos0, chunk, nsplit, scale, vd.q4, qw,
            );
            let npairs = rows.saturating_mul(grp);
            let first_pos = if vd.window > 0 && pos0 + 1 > vd.window {
                pos0 + 1 - vd.window
            } else {
                0
            };
            let use_small_tg = last_seq.saturating_sub(first_pos) >= 512;
            let (f32_pipe, f32_thr) = if use_small_tg && npairs <= 16 {
                (&self.k.attn_rows_sg2, 64_u32)
            } else if use_small_tg && npairs <= 32 {
                (&self.k.attn_rows_sg4, 128_u32)
            } else {
                (&self.k.attn_rows, u32_of(threads)?)
            };
            let args = [
                attn_bufs[0],
                attn_bufs[1],
                attn_bufs[2],
                attn_bufs[3],
                attn_bufs[4],
                pw(&w),
            ];
            if vd.q4
                && vd.window == 0
                && nsplit > 1
                && npairs <= 32
                && let Some(mk) = self.mpp.as_ref()
            {
                // Keep split 0 ([0, chunk)) in exact f32 (short contexts and
                // initial attention sinks) and run splits 1..nsplit on Metal 4
                // matrix units; every split uses the same kernel for rows=1 and
                // rows=2..8, preserving bit-exact decode/verify parity.
                self.d(b, f32_pipe, [1, u32_of(kvh)?, 1], f32_thr, &args)?;
                let (mpp_pipe, mpp_thr) = if npairs <= 16 {
                    (&mk.attn_rows_mpp_1sg, 128_u32)
                } else {
                    (&mk.attn_rows_mpp_2sg, 256_u32)
                };
                self.d(
                    b,
                    mpp_pipe,
                    [u32_of(nsplit - 1)?, u32_of(kvh)?, 1],
                    mpp_thr,
                    &args,
                )?;
            } else {
                self.d(
                    b,
                    f32_pipe,
                    [u32_of(nsplit)?, u32_of(kvh)?, 1],
                    f32_thr,
                    &args,
                )?;
            }
            (nsplit, false)
        } else {
            let tiled = rows > MAX_LOGIT_ROWS && grp <= 8;
            let mpp = if tiled && grp <= 3 {
                self.mpp.as_ref()
            } else {
                None
            };
            let flash_tile = if mpp.is_some() {
                64
            } else {
                8 * (8 / grp).max(1)
            };
            // Query tiles read whole tiles of `qn`: its rows a multiple of one.
            let flash = tiled && self.opts.max_rows.is_multiple_of(flash_tile);
            let units = if flash { mpp } else { None };
            let tile = if flash { flash_tile } else { 1 };
            let span = if vd.window > 0 {
                last_seq.min(vd.window + tile - 1)
            } else {
                last_seq
            };
            let tiles_cnt = rows.div_ceil(tile);
            // When matrix-unit attention already saturates the GPU (e.g. 64 TGs on 12 M6 cores)
            // and the KV span fits cleanly in 1 split (all 42 sliding-window layers + early global
            // chunks), fuse sink+gate directly into `attn_mpp_fused` to drop `part` DRAM traffic
            // and skip `attn_combine_gate` completely.
            let force_fused = units.is_some() && span <= 1024 && tiles_cnt * kvh >= 32;
            let (chunk, nsplit) = if force_fused {
                (span.div_ceil(32).max(1) * 32, 1)
            } else {
                let max_splits = (SPLIT_BUDGET / rows).max(1);
                let mut chunk = MIN_CHUNK.max(span.div_ceil(max_splits));
                if flash {
                    let block = if units.is_some() { 32 } else { 16 };
                    chunk = chunk.div_ceil(block) * block;
                }
                (chunk, span.div_ceil(chunk).max(1))
            };
            let w = prm::attn(
                heads, kvh, vd.cap, vd.window, l.range, rows, pos0, chunk, nsplit, scale, vd.q4, qw,
            );
            let [_, a1, a2, a3, a4] = attn_bufs;
            if let Some(m) = units {
                let tiles = u32_of(tiles_cnt)?;
                if nsplit == 1 {
                    let wc = prm::combine(heads, rows, 1, (b_rows, 0), (p_rows, qw + hr));
                    self.d(
                        b,
                        &m.attn_mpp_fused,
                        [tiles, 1, u32_of(kvh)?],
                        u32_of(128 * grp)?,
                        &[
                            Arg::Buffer(&self.s.qn_h),
                            a1,
                            a2,
                            a3,
                            Arg::Buffer(&self.s.bfo),
                            Arg::Buffer(&self.s.proj),
                            Arg::Buffer(&self.s.gated),
                            pw(&w),
                            pw(&wc),
                        ],
                    )?;
                    (1, true)
                } else {
                    self.d(
                        b,
                        &m.attn_mpp,
                        [tiles, u32_of(nsplit)?, u32_of(kvh)?],
                        u32_of(128 * grp)?,
                        &[Arg::Buffer(&self.s.qn_h), a1, a2, a3, a4, pw(&w)],
                    )?;
                    (nsplit, false)
                }
            } else if flash {
                let tiles = u32_of(tiles_cnt)?;
                self.d(
                    b,
                    &self.k.attn_flash,
                    [u32_of(nsplit)?, u32_of(kvh)?, tiles],
                    u32_of(tile / 8 * grp * 32)?,
                    &[attn_bufs[0], a1, a2, a3, a4, pw(&w)],
                )?;
                (nsplit, false)
            } else {
                self.d(
                    b,
                    &self.k.attn_split,
                    [u32_of(nsplit)?, u32_of(kvh)?, u32_of(rows)?],
                    128,
                    &[attn_bufs[0], a1, a2, a3, a4, pw(&w)],
                )?;
                (nsplit, false)
            }
        };
        if !attn_fused {
            let w = prm::combine(heads, rows, nsplit, (b_rows, 0), (p_rows, qw + hr));
            self.d(
                b,
                &self.k.attn_combine_gate,
                [u32_of(heads)?, u32_of(rows)?, 1],
                128,
                &[
                    Arg::Buffer(&self.s.part),
                    Arg::Buffer(&self.s.bfo),
                    Arg::Buffer(&self.s.proj),
                    Arg::Buffer(&self.s.gated),
                    pw(&w),
                ],
            )?;
        }
        let g = Arg::Buffer(&self.s.gated);
        let wo = if self.fast_mode {
            l.wo_alt.as_ref().unwrap_or(&l.wo)
        } else {
            &l.wo
        };
        self.gemv_q8(
            b,
            wo,
            [g, g, g],
            (h, h),
            (Arg::Buffer(&self.s.o), h),
            (rows, qw),
        )?;
        let w = prm::conv_res(h, rows, c.conv_taps, vp.block_start, mr);
        let conv_tiles = if rows > 16 { groups(rows, 16)? } else { 1 };
        self.d(
            b,
            &self.k.conv_residual,
            [groups(h, 256)?, conv_tiles, 1],
            256,
            &[
                Arg::Buffer(&self.s.o),
                Arg::Buffer(&l.attn_conv),
                at(&self.states, cv[2].0),
                at(&self.exts, cv[2].1),
                self.slot(vp.partial),
                self.slot(vp.attn_out),
                pw(&w),
            ],
        )?;
        // The FFN input.
        match gates {
            Some(g) => {
                self.mix(
                    b,
                    rows,
                    &vp.ffn_srcs,
                    (&l.ffn_query, 1),
                    (at(&self.s.pair, 3 * pz), 2 * h, pz),
                    None,
                )?;
                self.gates(b, g, rows, (3, 1))?;
                self.rmsnorm(
                    b,
                    (at(&self.s.gin, 3 * mr * h), h, 0),
                    (Arg::Buffer(&l.ffn_norm), 0),
                    (Arg::Buffer(&self.s.xffn), h, 0),
                    (h, rows, 1, c.norm_eps),
                )?;
            }
            None => {
                self.mix(
                    b,
                    rows,
                    &vp.ffn_srcs,
                    (&l.ffn_query, 1),
                    (Arg::Buffer(&self.s.xffn), h, 0),
                    Some(&l.ffn_norm),
                )?;
            }
        }
        // The routed experts.
        let (e, f, kk) = (c.num_experts, c.expert_ffn, c.top_k);
        let x = Arg::Buffer(&self.s.xffn);
        self.gemv_bf16(
            b,
            (Arg::Buffer(&l.router), e, h),
            [x, x, x],
            (e, e),
            (Arg::Buffer(&self.s.rlog), e),
            (rows, h),
            (1, 0, 0, 0),
        )?;
        let w = prm::router(e, rows, kk, c.route_scale);
        self.d(
            b,
            &self.k.router_topk,
            [u32_of(rows)?, 1, 1],
            u32_of(e.div_ceil(32) * 32)?,
            &[
                Arg::Buffer(&self.s.rlog),
                Arg::Buffer(&l.router_bias),
                Arg::Buffer(&self.s.idx),
                Arg::Buffer(&self.s.wts),
                pw(&w),
            ],
        )?;
        let pairs = rows * kk;
        let w = prm::bucket(pairs, e);
        self.d(
            b,
            &self.k.moe_bucket,
            [1, 1, 1],
            256,
            &[
                Arg::Buffer(&self.s.idx),
                Arg::Buffer(&self.s.order),
                Arg::Buffer(&self.s.seg),
                Arg::Buffer(&self.s.rank),
                pw(&w),
            ],
        )?;
        let q3 = l.bits == LowBits::Q3;
        let slots = u32_of(e.min(pairs))?;
        let w = prm::moe(
            f,
            h,
            (l.w13.h_off, l.w13.s_off),
            q3,
            kk,
            e,
            h,
            false,
            f,
            (c.gate_cap, c.up_cap),
        );
        let tiled = rows > MAX_LOGIT_ROWS;
        let mt13 = groups(rows, if self.mpp.is_some() { 64 } else { 32 })?;
        let mt2 = groups(rows, 32)?;
        let (p13, g13, t13) = if tiled {
            if let Some(mk) = self.mpp.as_ref() {
                (&mk.moe_w13_mpp, [groups(f, 64)?, mt13, slots], 256)
            } else {
                (&self.k.moe_w13_gemm, [groups(f, 32)?, mt13, slots], 128)
            }
        } else {
            (&self.k.moe_w13, [groups(f, 32)?, slots, 1], 256)
        };
        self.d(
            b,
            p13,
            g13,
            t13,
            &[
                Arg::Buffer(&l.w13.buf),
                Arg::Buffer(&self.s.xffn),
                Arg::Buffer(&self.s.order),
                Arg::Buffer(&self.s.seg),
                Arg::Buffer(&self.s.act),
                pw(&w),
            ],
        )?;
        let w = prm::moe(
            h,
            f,
            (l.w2.h_off, l.w2.s_off),
            q3,
            kk,
            e,
            f,
            true,
            h,
            (0.0, 0.0),
        );
        let (p2, g2, t2) = if tiled {
            let pipe = self
                .mpp
                .as_ref()
                .map_or(&self.k.moe_w2_gemm, |k| &k.moe_w2_mpp);
            (pipe, [groups(h, 64)?, mt2, slots], 128)
        } else if rows == 1 {
            (&self.k.moe_w2, [groups(h, 64)?, slots, 1], 256)
        } else {
            (&self.k.moe_w2_r2, [groups(h, 128)?, slots, 1], 256)
        };
        self.d(
            b,
            p2,
            g2,
            t2,
            &[
                Arg::Buffer(&l.w2.buf),
                Arg::Buffer(&self.s.act),
                Arg::Buffer(&self.s.order),
                Arg::Buffer(&self.s.seg),
                Arg::Buffer(&self.s.ybuf),
                pw(&w),
            ],
        )?;
        let w = prm::moe_sum(h, rows, kk, c.conv_taps, mr);
        self.d(
            b,
            &self.k.moe_sum_conv,
            [groups(h, 256)?, conv_tiles, 1],
            256,
            &[
                Arg::Buffer(&self.s.ybuf),
                Arg::Buffer(&self.s.wts),
                Arg::Buffer(&l.ffn_conv),
                at(&self.states, cv[3].0),
                at(&self.exts, cv[3].1),
                self.slot(vp.attn_out),
                self.slot(vp.ffn_out),
                pw(&w),
            ],
        )
    }

    fn encode_head(
        &self,
        b: &mut CommandBatch<'_>,
        rows: usize,
        all_rows: bool,
    ) -> Result<(), Refusal> {
        let c = &self.cfg;
        let h = c.hidden;
        self.mix(
            b,
            rows,
            &self.prog.final_srcs,
            (&self.output_query, 1),
            (Arg::Buffer(&self.s.hfin), h, 0),
            Some(&self.output_norm),
        )?;
        let (first, nb) = if all_rows { (0, rows) } else { (rows - 1, 1) };
        let x = at(&self.s.hfin, first * h);
        let n = self.head_rows;
        self.gemv_q8(
            b,
            &self.lm_head,
            [x, x, x],
            (n, n),
            (Arg::Buffer(&self.s.logits), n),
            (nb, h),
        )?;
        let nchunks = n.div_ceil(ARGMAX_CHUNK);
        let w = prm::argmax(n, nb, ARGMAX_CHUNK, nchunks, c.final_logit_softcapping, n);
        self.d(
            b,
            &self.k.argmax_chunks,
            [u32_of(nchunks)?, u32_of(nb)?, 1],
            256,
            &[
                Arg::Buffer(&self.s.logits),
                Arg::Buffer(&self.s.bestv),
                Arg::Buffer(&self.s.besti),
                pw(&w),
            ],
        )?;
        self.d(
            b,
            &self.k.argmax_final,
            [u32_of(nb)?, 1, 1],
            32,
            &[
                Arg::Buffer(&self.s.bestv),
                Arg::Buffer(&self.s.besti),
                Arg::Buffer(&self.s.out_tok),
                Arg::Buffer(&self.s.out_val),
                pw(&w),
            ],
        )
    }

    /// Greedy decoding: prefill `prompt` in chunks of the row capacity,
    /// then step one token a pass until `stop` says so or `max` tokens; the
    /// generated tokens (the first from the prompt's last row).
    ///
    /// # Errors
    ///
    /// As [`Inkling2MetalEngine::forward`].
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max: usize,
        stop: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>, Refusal> {
        let mut out = Vec::new();
        let Some(mut next) = self.prefill(prompt)? else {
            return Ok(out);
        };
        while out.len() < max {
            out.push(next);
            if stop(next) || out.len() >= max {
                break;
            }
            next = self.forward(&[next], false)?.tokens[0];
        }
        Ok(out)
    }

    /// Run `prompt` in chunks of the row capacity; the greedy token after
    /// its last row (none for an empty prompt).
    ///
    /// # Errors
    ///
    /// As [`Inkling2MetalEngine::forward`].
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<Option<u32>, Refusal> {
        let mut next = None;
        for chunk in prompt.chunks(self.opts.max_rows) {
            next = self.forward(chunk, false)?.tokens.first().copied();
        }
        Ok(next)
    }
}
