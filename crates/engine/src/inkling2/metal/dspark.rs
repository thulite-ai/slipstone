//! Inkling 2 Mini's `dspark` (`dflash`) drafter on Metal, whole: its GGUF's
//! tensors in their own GGML blocks (`Q8_0`, `Q4_K`, `Q6_K`, `F32`) in shared
//! buffers, the flush of the target's taps into its caches, the block of
//! one anchor and seven mask rows, and the Markov selector, as the CUDA
//! drafter ([`super::super::engine::dspark`]) and the reference model code
//! `decode/draft.rs` run them:
//!
//! - **The taps** are visits `dflash.target_layers` (`[5, 23, 41, 48]`) of
//!   the target's plan: the partial entering each of the first three
//!   (its slot of the engine's residual arena) and the final normed
//!   hidden row (the plan's length).
//! - **A flush** of `m` committed positions: each layer's context row
//!   `rms(sum_t ctx_mix[t] tap_t) * ctx_norm` projected by `attn_k_ctx`
//!   (its head norm, `RoPE` at its own position) and `attn_v_ctx` into the
//!   layer's ring; the last row's Markov mix becomes the selector's feature.
//! - **A block** at the next position `p`: row 0 the anchor's target
//!   embedding normed by `token_embd_norm`, rows 1 to 7 `mask_embd`; per
//!   layer the RMS norm, Q, K and V, their head norms and `RoPE` at `p + i`,
//!   the block's rows stored in the ring, attention over the last `window`
//!   positions (the block's own rows among them, no causal mask), the
//!   output projection and the bf16-stored residual, `SwiGLU`, the
//!   residual; then `output_norm`.
//! - **The selector**, one step a drafted token, all on the GPU: the
//!   target's head on the block row, the recurrent state over `(state,
//!   markov_w1[last], row, feature)` through `joint_proj`, and the greedy
//!   choice of the head's logit plus `markov_w2` of the latent and its bias
//!   over the whole vocabulary (the CUDA drafter's Phase 7 folded head).
//!
//! One round (a flush and a block with its selector) is ONE command buffer.
//! What differs from `decode/draft.rs`, each named so it is not mistaken
//! for parity: the caches keep f32 rows (the reference bf16), every
//! activation stays f32 (the residual's bf16 storage is kept), and the
//! global layer attends a window of its own ([`DsparkMetalOptions`],
//! 2,048 positions by default) so its cache stays small at any context.
//! The drafter only proposes: none of this can change a verified token.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::integer_division,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "index arithmetic over a drafter shape DsparkSpec::from_gguf and \
              DsparkMetal::load bound first (every width far below u32)"
)]

use std::cell::RefCell;
use std::io::{Read, Seek};
use std::path::Path;

use super::super::engine::dspark::DsparkSpec;
use super::super::weights::{GgmlType, GgufFile};
use super::super::{HEAD_DIM, f16_to_f32};
use super::engine::{Inkling2MetalEngine, put_f32};
use super::{Words, msl, msl_dspark, params as prm};
use crate::Refusal;
use crate::ffi::metal::{Arg, Buffer, CommandBatch, Device, MetalLibrary, Pipeline, RawDispatch};

fn bad(detail: impl Into<String>) -> Refusal {
    super::super::shape("metal dspark", detail)
}

fn u32_of(n: usize) -> Result<u32, Refusal> {
    u32::try_from(n).map_err(|_| Refusal::Size)
}

/// Threadgroups for `n` items, `per` a threadgroup (at least one).
fn groups(n: usize, per: usize) -> Result<u32, Refusal> {
    u32_of(n.div_ceil(per.max(1)).max(1))
}

/// The positions one entry of the `RoPE` low table covers.
const ROPE_LO: usize = 1024; // the low RoPE table's span of positions, a split of the angle

/// The argmax's chunk of the vocabulary a threadgroup (the engine's).
const ARGMAX_CHUNK: usize = 2048;

/// The widest hidden row the tap mix takes (16 values a thread).
const MIX_HIDDEN_MAX: usize = 16 * 256;

/// How the drafter runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsparkMetalOptions {
    /// Context rows the global layer attends before a block (0: every
    /// position, its ring then the target's capacity).
    pub global_window: usize,
}

impl Default for DsparkMetalOptions {
    fn default() -> Self {
        DsparkMetalOptions {
            // the drafter's own attention window (SLIPSTONE_DRAFT_SWA's 2048)
            global_window: 2048,
        }
    }
}

/// A projection in its GGUF's own blocks.
#[derive(Debug)]
struct DsMat {
    buf: Buffer,
    /// 0 `Q8_0`, 1 `Q4_K`, 2 `Q6_K`, 3 `F32` (the kernels' `KIND`).
    kind: usize,
    rows: usize,
    k: usize,
}

/// The kernel kind of a GGML type, and the weights its blocks hold.
const fn kind_of(t: GgmlType) -> Option<(usize, usize)> {
    match t {
        GgmlType::Q8_0 => Some((0, 32)),
        GgmlType::Q4_K => Some((1, 256)),
        GgmlType::Q6_K => Some((2, 256)),
        GgmlType::F32 => Some((3, 32)),
        _ => None,
    }
}

impl DsMat {
    fn read<R: Read + Seek>(
        dev: &Device,
        f: &mut GgufFile<R>,
        name: &str,
        (rows, k): (usize, usize),
    ) -> Result<DsMat, Refusal> {
        let t = f.tensor(name).map_err(Refusal::from)?;
        let (r, kk) = t.matrix();
        let (kind, unit) = kind_of(t.ggml_type())
            .ok_or_else(|| bad(format!("{name}: a type the drafter does not take")))?;
        if (r as usize, kk as usize) != (rows, k) || !k.is_multiple_of(unit) {
            return Err(bad(format!(
                "{name}: {r} x {kk}, expected {rows} x {k} (a multiple of {unit})"
            )));
        }
        let bytes = repack(kind, &f.read_tensor_bytes(name).map_err(Refusal::from)?)?;
        let buf = dev.buffer(bytes.len().max(4))?;
        buf.upload(&bytes)?;
        Ok(DsMat { buf, kind, rows, k })
    }

    fn bytes(&self) -> usize {
        self.buf.bytes()
    }
}

/// A GGUF tensor's blocks as the kernels read them: `Q8_0`'s 34-byte
/// blocks padded to 36 (two zero bytes after the scale) and `Q6_K`'s
/// 210-byte super-blocks to 212 (two after), so every field the kernels
/// load as words is 4-byte aligned; `Q4_K` and `F32` as they are.
///
/// # Errors
///
/// `Shape` for bytes not a whole number of blocks.
pub fn repack(kind: usize, bytes: &[u8]) -> Result<Vec<u8>, Refusal> {
    let (from, pad_at) = match kind {
        0 => (34, 2),
        2 => (210, 210),
        _ => return Ok(bytes.to_vec()),
    };
    if !bytes.len().is_multiple_of(from) {
        return Err(bad(format!(
            "{} bytes are not whole {from}-byte blocks",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / from * (from + 2));
    for blk in bytes.chunks_exact(from) {
        out.extend_from_slice(&blk[..pad_at]);
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&blk[pad_at..]);
    }
    Ok(out)
}

/// The host rows of a GGML matrix, dequantized as ggml does (for the
/// mask row and the tests' references).
///
/// # Errors
///
/// `Shape` for a type other than `Q8_0`, `Q4_K`, `Q6_K` or `F32`, or bytes
/// of another length.
pub fn dequant_rows(kind: usize, bytes: &[u8], rows: usize, k: usize) -> Result<Vec<f32>, Refusal> {
    let f16 = |b: &[u8]| f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let row_bytes = match kind {
        0 => k / 32 * 34,
        1 => k / 256 * 144,
        2 => k / 256 * 210,
        3 => k * 4,
        _ => return Err(bad(format!("a kind {kind}"))),
    };
    if bytes.len() != rows * row_bytes {
        return Err(bad("GGML bytes of another length"));
    }
    let mut out = vec![0.0_f32; rows * k];
    for r in 0..rows {
        let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
        let o = &mut out[r * k..(r + 1) * k];
        match kind {
            0 => {
                for (bi, blk) in row.as_chunks::<34>().0.iter().enumerate() {
                    let d = f16(blk);
                    for i in 0..32 {
                        o[bi * 32 + i] = d * f32::from(i8::from_ne_bytes([blk[2 + i]]));
                    }
                }
            }
            1 => {
                for (si, sb) in row.as_chunks::<144>().0.iter().enumerate() {
                    let (d, dmin) = (f16(&sb[0..2]), f16(&sb[2..4]));
                    let q = &sb[4..16];
                    for sub in 0..8 {
                        let (sc, m) = if sub < 4 {
                            (q[sub] & 63, q[sub + 4] & 63)
                        } else {
                            (
                                (q[sub + 4] & 0xF) | ((q[sub - 4] >> 6) << 4),
                                (q[sub + 4] >> 4) | ((q[sub] >> 6) << 4),
                            )
                        };
                        let (d1, m1) = (d * f32::from(sc), dmin * f32::from(m));
                        let qs = &sb[16 + (sub / 2) * 32..16 + (sub / 2) * 32 + 32];
                        let shift = (sub & 1) * 4;
                        for i in 0..32 {
                            o[si * 256 + sub * 32 + i] =
                                d1 * f32::from((qs[i] >> shift) & 0xF) - m1;
                        }
                    }
                }
            }
            2 => {
                for (si, sb) in row.as_chunks::<210>().0.iter().enumerate() {
                    let d = f16(&sb[208..210]);
                    for n in 0..256 {
                        let (n128, rr) = (n / 128, n % 128);
                        let (quarter, l) = (rr / 32, rr % 32);
                        let qlb = sb[64 * n128 + l + 32 * (quarter & 1)];
                        let lo4 = if quarter >= 2 { qlb >> 4 } else { qlb & 0xF };
                        let hb = (sb[128 + 32 * n128 + l] >> (2 * quarter)) & 3;
                        let q = i32::from(lo4 | (hb << 4)) - 32;
                        let sc = i8::from_ne_bytes([sb[192 + n / 16]]);
                        o[si * 256 + n] = d * f32::from(sc) * q as f32;
                    }
                }
            }
            _ => {
                for (i, c) in row.as_chunks::<4>().0.iter().enumerate() {
                    o[i] = f32::from_le_bytes(*c);
                }
            }
        }
    }
    Ok(out)
}

/// The drafter's kernels: its own library over the engine's helpers.
#[derive(Debug)]
pub(crate) struct DsPipes {
    pub(crate) gemv: [Pipeline; 4],
    pub(crate) gemm: [Pipeline; 4],
    pub(crate) mix: Pipeline,
    pub(crate) rope: Pipeline,
    pub(crate) store: Pipeline,
    pub(crate) attn: Pipeline,
    pub(crate) resid: Pipeline,
    pub(crate) silu: Pipeline,
    pub(crate) copy: Pipeline,
    pub(crate) prep: Pipeline,
    pub(crate) gate: Pipeline,
    pub(crate) embed_norm: Pipeline,
    pub(crate) rmsnorm: Pipeline,
    pub(crate) head: Pipeline,
    pub(crate) argmax_chunks: Pipeline,
    pub(crate) argmax_final: Pipeline,
}

impl DsPipes {
    pub(crate) fn load(dev: &Device) -> Result<DsPipes, Refusal> {
        let src = format!("{}{}", msl::SOURCE, msl_dspark::DSPARK_SOURCE);
        let lib: MetalLibrary = dev.library(&src, msl::MSL_LANGUAGE)?;
        let p = |n: &'static str| lib.raw_pipeline(n);
        Ok(DsPipes {
            gemv: [
                p("ds_gemv_q8")?,
                p("ds_gemv_q4k")?,
                p("ds_gemv_q6k")?,
                p("ds_gemv_f32")?,
            ],
            gemm: [
                p("ds_gemm_q8")?,
                p("ds_gemm_q4k")?,
                p("ds_gemm_q6k")?,
                p("ds_gemm_f32")?,
            ],
            mix: p("ds_mix_rms")?,
            rope: p("ds_qk_rope")?,
            store: p("ds_kv_store")?,
            attn: p("ds_attn")?,
            resid: p("ds_resid")?,
            silu: p("ds_silu_mul")?,
            copy: p("ds_copy")?,
            prep: p("ds_markov_prep")?,
            gate: p("ds_markov_gate")?,
            embed_norm: p("embed_norm")?,
            rmsnorm: p("rmsnorm_rows")?,
            head: p("q8_gemv_r8")?,
            argmax_chunks: p("argmax_chunks")?,
            argmax_final: p("argmax_final")?,
        })
    }
}

/// Encode one dispatch of `block` threads a threadgroup.
fn go(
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
fn at(buf: &Buffer, elems: usize) -> Arg<'_> {
    Arg::BufferOffset(buf, elems * 4)
}

fn pw(w: &Words) -> Arg<'_> {
    Arg::Bytes(w.bytes())
}

/// `DsGemvP`.
#[must_use]
pub fn p_gemv(
    rows: usize,
    k: usize,
    nb: usize,
    x_stride: usize,
    y_stride: usize,
    (has_bias, has_add, add_stride): (bool, bool, usize),
) -> Words {
    Words::new()
        .u(rows)
        .u(k)
        .u(nb)
        .u(x_stride)
        .u(y_stride)
        .u(usize::from(has_bias))
        .u(usize::from(has_add))
        .u(add_stride)
}

/// `DsMixP`.
#[must_use]
pub fn p_mix(
    hidden: usize,
    rows: usize,
    taps: [usize; 3],
    row_stride: usize,
    (out_mix, out_row): (usize, usize),
    eps: f32,
) -> Words {
    Words::new()
        .u(hidden)
        .u(rows)
        .u(taps[0])
        .u(taps[1])
        .u(taps[2])
        .u(row_stride)
        .u(out_mix)
        .u(out_row)
        .f(eps)
}

/// `DsRopeP`.
#[must_use]
pub fn p_rope(
    heads: usize,
    rows: usize,
    x_stride: usize,
    pos0: usize,
    hi_len: usize,
    eps: f32,
) -> Words {
    Words::new()
        .u(heads)
        .u(rows)
        .u(x_stride)
        .u(pos0)
        .u(hi_len)
        .f(eps)
}

/// `DsStoreP`.
#[must_use]
pub fn p_store(
    kvh: usize,
    rows: usize,
    k_stride: usize,
    v_stride: usize,
    cap: usize,
    pos0: usize,
) -> Words {
    Words::new()
        .u(kvh)
        .u(rows)
        .u(k_stride)
        .u(v_stride)
        .u(cap)
        .u(pos0)
}

/// `DsAttnP`.
#[must_use]
pub fn p_attn(
    (heads, kvh, cap): (usize, usize, usize),
    (start, end): (usize, usize),
    rows: usize,
    q_stride: usize,
    scale: f32,
) -> Words {
    Words::new()
        .u(heads)
        .u(kvh)
        .u(cap)
        .u(start)
        .u(end)
        .u(rows)
        .u(q_stride)
        .f(scale)
}

/// `DsEwP`.
#[must_use]
pub fn p_ew(n: usize) -> Words {
    Words::new().u(n)
}

/// `DsPrepP`.
#[must_use]
pub fn p_prep(rank: usize, width: usize, at: usize, kind: usize, vocab: usize) -> Words {
    Words::new().u(rank).u(width).u(at).u(kind).u(vocab)
}

/// `DsGateP`.
#[must_use]
pub fn p_gate(rank: usize) -> Words {
    Words::new().u(rank)
}

/// `RoPE`'s `(cos, sin)` pairs for the `NeoX` frequencies `base^(-2 d /
/// 128)`: the low table at positions `0..1024`, the high at multiples of
/// 1024 up to `positions`, each angle in `f64` (a position's angle is the
/// sum of its two parts').
#[must_use]
pub fn rope_tables(positions: usize, base: f64) -> (Vec<f32>, Vec<f32>, usize) {
    let half = HEAD_DIM / 2;
    let inv: Vec<f64> = (0..half)
        .map(|d| base.powf(-((2 * d) as f64) / HEAD_DIM as f64))
        .collect();
    let pair = |pos: usize, out: &mut Vec<f32>| {
        for f in &inv {
            let (s, c) = (pos as f64 * f).sin_cos();
            out.push(c as f32);
            out.push(s as f32);
        }
    };
    let mut lo = Vec::with_capacity(ROPE_LO * half * 2);
    for r in 0..ROPE_LO {
        pair(r, &mut lo);
    }
    let hi_len = positions.div_ceil(ROPE_LO).max(1) + 1;
    let mut hi = Vec::with_capacity(hi_len * half * 2);
    for q in 0..hi_len {
        pair(q * ROPE_LO, &mut hi);
    }
    (lo, hi, hi_len)
}

#[derive(Debug)]
struct DsLayer {
    attn_norm: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    k_ctx_norm: Buffer,
    ffn_norm: Buffer,
    wq: DsMat,
    wk: DsMat,
    wv: DsMat,
    wo: DsMat,
    wg: DsMat,
    wu: DsMat,
    wd: DsMat,
    wk_ctx: DsMat,
    wv_ctx: DsMat,
    kc: Buffer,
    vc: Buffer,
    cap: usize,
    /// The attended window, the block's rows included (0: every position).
    window: usize,
}

/// A copy of the drafter's rings, feature and position.
#[derive(Clone, Debug)]
pub struct DsparkMetalCheckpoint {
    pos: usize,
    rings: Vec<(Vec<u8>, Vec<u8>)>,
    feat: Vec<u8>,
}

impl DsparkMetalCheckpoint {
    /// The position it resumes at.
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Host bytes it holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.feat.len()
            + self
                .rings
                .iter()
                .map(|(k, v)| k.len() + v.len())
                .sum::<usize>()
    }
}

/// One round's figures.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DraftRound {
    /// The drafted tokens, in order.
    pub tokens: Vec<u32>,
    /// The round's GPU seconds (its command buffer).
    pub gpu_seconds: f64,
}

/// Scratch rows of a block and its flushes.
#[derive(Debug)]
struct DsScratch {
    mixout: Buffer,
    feat: Buffer,
    kc: Buffer,
    vc: Buffer,
    x0: Buffer,
    xs: Vec<Buffer>,
    hb: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    o: Buffer,
    r: Buffer,
    g: Buffer,
    u: Buffer,
    a: Buffer,
    d: Buffer,
    xn: Buffer,
    logits: Buffer,
    scores: Buffer,
    toks: Buffer,
    tok_val: Buffer,
    bestv: Buffer,
    besti: Buffer,
    state: Buffer,
    latent: Buffer,
    concat: Buffer,
    gates: Buffer,
    none: Buffer,
}

/// The `dspark` drafter on the target engine's Metal device.
#[derive(Debug)]
pub struct DsparkMetal {
    spec: DsparkSpec,
    opts: DsparkMetalOptions,
    k: DsPipes,
    layers: Vec<DsLayer>,
    mixw: Buffer,
    norms: Buffer,
    output_norm: Buffer,
    embd_norm: Buffer,
    w1: DsMat,
    joint: DsMat,
    joint_b: Buffer,
    w2: DsMat,
    w2_b: Buffer,
    rope_lo: Buffer,
    rope_hi: Buffer,
    rope_hi_len: usize,
    /// The target's tapped slots (its arena) for the first three taps.
    tap_slots: [usize; 3],
    /// The target's embedding rows (its vocabulary).
    embed_vocab: usize,
    s: DsScratch,
    /// The most rows one flush takes (the engine's row capacity).
    max_rows: usize,
    weight_bytes: usize,
    tensors: usize,
    /// Positions below this are flushed (or skipped).
    pos: usize,
    /// While profiling: each dispatch's kernel, in order (each then
    /// flushed into a command buffer of its own).
    prof: RefCell<Option<Vec<&'static str>>>,
}

impl DsparkMetal {
    /// Read the drafter GGUF at `path` for `engine` (its taps, embedding
    /// and head) and upload every tensor.
    ///
    /// # Errors
    ///
    /// As [`DsparkMetal::load_gguf`] and the file's open.
    pub fn open(
        engine: &Inkling2MetalEngine,
        path: &Path,
        opts: DsparkMetalOptions,
    ) -> Result<DsparkMetal, Refusal> {
        let mut f = GgufFile::open(path).map_err(Refusal::from)?;
        DsparkMetal::load_gguf(engine, &mut f, opts)
    }

    /// Bind every tensor of `f`: per layer the norms, the seven projections
    /// and the context pair, the tap mixes and their norms, `mask_embd`,
    /// `token_embd_norm`, `output_norm` and the Markov head; the anchor's
    /// embedding and the head are `engine`'s.
    ///
    /// # Errors
    ///
    /// `Shape` for a tensor missing or of another type or shape, mask rows
    /// that differ, taps the engine's plan does not have, or a target of
    /// another width or vocabulary; as the uploads.
    pub fn load_gguf<R: Read + Seek>(
        engine: &Inkling2MetalEngine,
        f: &mut GgufFile<R>,
        opts: DsparkMetalOptions,
    ) -> Result<DsparkMetal, Refusal> {
        let tcfg = engine.config();
        let spec = DsparkSpec::from_gguf(f, tcfg.kv_capacity)?;
        let c = spec.base.clone();
        let dev = engine.device();
        let (h, kvw, qw, ffn) = (c.hidden, c.kv_heads * HEAD_DIM, c.heads * HEAD_DIM, c.ffn);
        let (head_rows, head_k) = engine.head_shape();
        let visits = engine.visits();
        let checks: [(bool, String); 6] = [
            (
                h == tcfg.hidden,
                format!("hidden {h} for a target of {}", tcfg.hidden),
            ),
            (
                h <= MIX_HIDDEN_MAX && h.is_multiple_of(256),
                format!("hidden {h}"),
            ),
            (
                head_rows == spec.vocab && head_k == h,
                format!("a head of {head_rows} x {head_k} for vocab {}", spec.vocab),
            ),
            (
                spec.taps.len() == 4 && spec.taps[3] == visits && spec.taps[2] < visits,
                format!("taps {:?} for a plan of {visits} visits", spec.taps),
            ),
            (
                spec.block >= 2 && spec.block <= 8 && spec.rank.is_multiple_of(256),
                format!("block {}, rank {}", spec.block, spec.rank),
            ),
            (
                c.heads.is_multiple_of(c.kv_heads)
                    && ffn.is_multiple_of(256)
                    && qw.is_multiple_of(256),
                format!("heads {} / {}, ffn {ffn}", c.heads, c.kv_heads),
            ),
        ];
        if let Some((_, what)) = checks.iter().find(|(ok, _)| !ok) {
            return Err(bad(what.clone()));
        }
        let mut slots = [0; 3];
        for (s, &t) in slots.iter_mut().zip(&spec.taps) {
            *s = engine
                .visit_in_slot(t)
                .ok_or_else(|| bad(format!("no visit {t}")))?;
        }
        let k = DsPipes::load(dev)?;
        let mut tensors = 0;
        let mut f32s = |name: &str, n: usize| -> Result<Buffer, Refusal> {
            let v = f.read_f32(name).map_err(Refusal::from)?;
            if v.len() != n {
                return Err(bad(format!("{name}: {} floats, expected {n}", v.len())));
            }
            tensors += 1;
            put_f32(dev, &v)
        };
        let mut layer_norms = Vec::new();
        for l in 0..c.layers {
            let n = |s: &str| format!("blk.{l}.{s}");
            layer_norms.push([
                f32s(&n("attn_norm.weight"), h)?,
                f32s(&n("attn_q_norm.weight"), HEAD_DIM)?,
                f32s(&n("attn_k_norm.weight"), HEAD_DIM)?,
                f32s(&n("attn_k_ctx_norm.weight"), HEAD_DIM)?,
                f32s(&n("ffn_norm.weight"), h)?,
            ]);
        }
        let output_norm = f32s("output_norm.weight", h)?;
        let embd_norm = f32s("token_embd_norm.weight", h)?;
        let joint_b = f32s("joint_proj.bias", 3 * spec.rank)?;
        let w2_b = f32s("markov_w2.bias", spec.vocab)?;
        drop(f32s);
        let (mut mix_weights, mut norm_rows) = (Vec::new(), Vec::new());
        for l in 0..=c.layers {
            let (mix, norm) = if l < c.layers {
                (
                    format!("blk.{l}.ctx_mix.weight"),
                    format!("blk.{l}.ctx_norm.weight"),
                )
            } else {
                (
                    "markov_ctx_mix.weight".to_owned(),
                    "markov_ctx_norm.weight".to_owned(),
                )
            };
            let w = f.read_f32(&mix).map_err(Refusal::from)?;
            let n = f.read_f32(&norm).map_err(Refusal::from)?;
            if w.len() != 4 || n.len() != h {
                return Err(bad(format!("{mix} or {norm} of another shape")));
            }
            mix_weights.extend_from_slice(&w);
            norm_rows.extend_from_slice(&n);
            tensors += 2;
        }
        let mut mat = |name: &str, rows: usize, kk: usize| -> Result<DsMat, Refusal> {
            tensors += 1;
            DsMat::read(dev, f, name, (rows, kk))
        };
        let mut layers = Vec::with_capacity(c.layers);
        for (l, [attn_norm, q_norm, k_norm, k_ctx_norm, ffn_norm]) in
            layer_norms.into_iter().enumerate()
        {
            let n = |s: &str| format!("blk.{l}.{s}");
            let local = c.local.get(l).copied().unwrap_or(false);
            let ctx_rows = if local {
                spec.local_window
            } else {
                opts.global_window
            };
            let (cap, window) = if ctx_rows == 0 {
                (tcfg.kv_capacity + spec.block, 0)
            } else {
                (ctx_rows + spec.block, ctx_rows + spec.block)
            };
            let ring = dev.buffer(4 * c.kv_heads * cap * HEAD_DIM)?;
            let ring_v = dev.buffer(4 * c.kv_heads * cap * HEAD_DIM)?;
            layers.push(DsLayer {
                attn_norm,
                q_norm,
                k_norm,
                k_ctx_norm,
                ffn_norm,
                wq: mat(&n("attn_q.weight"), qw, h)?,
                wk: mat(&n("attn_k.weight"), kvw, h)?,
                wv: mat(&n("attn_v.weight"), kvw, h)?,
                wo: mat(&n("attn_output.weight"), h, qw)?,
                wg: mat(&n("ffn_gate.weight"), ffn, h)?,
                wu: mat(&n("ffn_up.weight"), ffn, h)?,
                wd: mat(&n("ffn_down.weight"), h, ffn)?,
                wk_ctx: mat(&n("attn_k_ctx.weight"), kvw, h)?,
                wv_ctx: mat(&n("attn_v_ctx.weight"), kvw, h)?,
                kc: ring,
                vc: ring_v,
                cap,
                window,
            });
        }
        let joint = mat("joint_proj.weight", 3 * spec.rank, 2 * (spec.rank + h))?;
        let w1 = mat("markov_w1.weight", spec.vocab, spec.rank)?;
        let w2 = mat("markov_w2.weight", spec.vocab, spec.rank)?;
        drop(mat);
        // mask_embd: one learned row, which the GGUF repeats for each mask.
        let mask = f.tensor("mask_embd.weight").map_err(Refusal::from)?;
        let (mr, mk) = mask.matrix();
        let (mkind, _) = kind_of(mask.ggml_type())
            .ok_or_else(|| bad("mask_embd of a type the drafter does not take"))?;
        let (mr, mk) = (mr as usize, mk as usize);
        if mk != h || mr + 1 != spec.block {
            return Err(bad("mask_embd of another shape"));
        }
        let raw = f
            .read_tensor_bytes("mask_embd.weight")
            .map_err(Refusal::from)?;
        let deq = dequant_rows(mkind, &raw, mr, mk)?;
        if deq.chunks(h).any(|row| row != &deq[..h]) {
            return Err(bad("mask_embd rows differ"));
        }
        tensors += 1;
        let b = spec.block;
        let mut x0 = vec![0.0_f32; b * h];
        x0[h..].copy_from_slice(&deq);
        let positions = tcfg.kv_capacity + b;
        let (lo, hi, hi_len) = rope_tables(positions, f64::from(c.rope_base));
        let max_rows = engine.max_rows();
        let fl = |n: usize| dev.buffer(4 * n.max(1));
        let vocab = spec.vocab;
        let nchunks = vocab.div_ceil(ARGMAX_CHUNK);
        let s = DsScratch {
            mixout: fl((c.layers + 1) * max_rows * h)?,
            feat: fl(h)?,
            kc: fl(max_rows * kvw)?,
            vc: fl(max_rows * kvw)?,
            x0: put_f32(dev, &x0)?,
            xs: (0..c.layers).map(|_| fl(b * h)).collect::<Result<_, _>>()?,
            hb: fl(b * h)?,
            q: fl(b * qw)?,
            k: fl(b * kvw)?,
            v: fl(b * kvw)?,
            attn: fl(b * qw)?,
            o: fl(b * h)?,
            r: fl(b * h)?,
            g: fl(b * ffn)?,
            u: fl(b * ffn)?,
            a: fl(b * ffn)?,
            d: fl(b * h)?,
            xn: fl(b * h)?,
            logits: fl(b * vocab)?,
            scores: fl(vocab)?,
            toks: fl(b)?,
            tok_val: fl(b)?,
            bestv: fl(nchunks)?,
            besti: fl(nchunks)?,
            state: fl(spec.rank)?,
            latent: fl(spec.rank)?,
            concat: fl(2 * (spec.rank + h))?,
            gates: fl(3 * spec.rank)?,
            none: fl(4)?,
        };
        let mut d = DsparkMetal {
            opts,
            k,
            mixw: put_f32(dev, &mix_weights)?,
            norms: put_f32(dev, &norm_rows)?,
            output_norm,
            embd_norm,
            w1,
            joint,
            joint_b,
            w2,
            w2_b,
            rope_lo: put_f32(dev, &lo)?,
            rope_hi: put_f32(dev, &hi)?,
            rope_hi_len: hi_len,
            tap_slots: slots,
            embed_vocab: tcfg.vocab_size,
            s,
            max_rows,
            weight_bytes: 0,
            tensors,
            pos: 0,
            prof: RefCell::new(None),
            layers,
            spec,
        };
        d.weight_bytes = d.layers.iter().fold(0, |n, l| {
            n + [
                &l.wq, &l.wk, &l.wv, &l.wo, &l.wg, &l.wu, &l.wd, &l.wk_ctx, &l.wv_ctx,
            ]
            .iter()
            .map(|m| m.bytes())
            .sum::<usize>()
        }) + d.w1.bytes()
            + d.w2.bytes()
            + d.joint.bytes();
        Ok(d)
    }

    /// The drafter's shape.
    #[must_use]
    pub const fn spec(&self) -> &DsparkSpec {
        &self.spec
    }

    /// How it runs.
    #[must_use]
    pub const fn options(&self) -> DsparkMetalOptions {
        self.opts
    }

    /// Tensors bound and the bytes of its projections.
    #[must_use]
    pub const fn uploaded(&self) -> (usize, usize) {
        (self.tensors, self.weight_bytes)
    }

    /// Bytes of its rings.
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.kc.bytes() + l.vc.bytes())
            .sum()
    }

    /// The projections' kernel kinds (0 `Q8_0`, 1 `Q4_K`, 2 `Q6_K`, 3
    /// `F32`), each with its count.
    #[must_use]
    pub fn kinds(&self) -> [usize; 4] {
        let mut n = [0; 4];
        for l in &self.layers {
            for m in [
                &l.wq, &l.wk, &l.wv, &l.wo, &l.wg, &l.wu, &l.wd, &l.wk_ctx, &l.wv_ctx,
            ] {
                n[m.kind] += 1;
            }
        }
        for m in [&self.w1, &self.w2, &self.joint] {
            n[m.kind] += 1;
        }
        n
    }

    /// The next position to flush.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// Context rows a block may attend before it: the widest layer's
    /// window (`usize::MAX` with a layer that attends every position).
    #[must_use]
    pub fn context_rows(&self) -> usize {
        if self.layers.iter().any(|l| l.window == 0) {
            usize::MAX
        } else {
            self.layers
                .iter()
                .map(|l| l.window.saturating_sub(self.spec.block))
                .max()
                .unwrap_or(0)
        }
    }

    /// Back to position 0 (the rings need no clearing: a block attends
    /// only positions flushed since).
    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Skip `n` positions without flushing them (positions no layer will
    /// attend again).
    pub const fn skip(&mut self, n: usize) {
        self.pos += n;
    }

    fn check_room(&self, end: usize) -> Result<(), Refusal> {
        let full = self
            .layers
            .iter()
            .any(|l| l.window == 0 && end + self.spec.block > l.cap);
        if full || end + self.spec.block > (self.rope_hi_len - 1) * ROPE_LO {
            return Err(bad(format!("position {end} past the drafter's capacity")));
        }
        Ok(())
    }

    /// Encode one dispatch (when profiling, into a command buffer of its
    /// own).
    fn go(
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

    /// Encode `y = W x (+ bias) (+ add)` over `nb` rows (each operand a
    /// buffer, its first float and its row stride): one row by the GEMV,
    /// up to eight by the SIMD-group matrices, more in passes of eight.
    fn gemv(
        &self,
        b: &mut CommandBatch<'_>,
        w: &DsMat,
        (xb, xo, x_stride): (&Buffer, usize, usize),
        (yb, yo, y_stride): (&Buffer, usize, usize),
        bias: Option<&Buffer>,
        add: Option<(&Buffer, usize, usize)>,
        nb: usize,
    ) -> Result<(), Refusal> {
        for b0 in (0..nb).step_by(8) {
            let rows = (nb - b0).min(8);
            let p = p_gemv(
                w.rows,
                w.k,
                rows,
                x_stride,
                y_stride,
                (bias.is_some(), add.is_some(), add.map_or(0, |a| a.2)),
            );
            let (pipe, grid, block) = if rows == 1 {
                (&self.k.gemv[w.kind], groups(w.rows, 8)?, 256)
            } else {
                (&self.k.gemm[w.kind], groups(w.rows, 32)?, 128)
            };
            self.go(
                b,
                pipe,
                [grid, 1, 1],
                block,
                &[
                    Arg::Buffer(&w.buf),
                    at(xb, xo + b0 * x_stride),
                    at(yb, yo + b0 * y_stride),
                    Arg::Buffer(bias.unwrap_or(&self.s.none)),
                    add.map_or(Arg::Buffer(&self.s.none), |(ab, ao, st)| {
                        at(ab, ao + b0 * st)
                    }),
                    pw(&p),
                ],
            )?;
        }
        Ok(())
    }

    fn rmsnorm(
        &self,
        b: &mut CommandBatch<'_>,
        x: Arg<'_>,
        w: &Buffer,
        y: Arg<'_>,
        rows: usize,
    ) -> Result<(), Refusal> {
        let h = self.spec.base.hidden;
        let p = prm::norm(h, rows, h, h, 0, 0, 0, self.spec.base.eps);
        self.go(
            b,
            &self.k.rmsnorm,
            [u32_of(rows)?, 1, 1],
            256,
            &[x, Arg::Buffer(w), y, pw(&p)],
        )
    }

    fn ew(
        &self,
        b: &mut CommandBatch<'_>,
        p: &Pipeline,
        args: &[Arg<'_>],
        n: usize,
    ) -> Result<(), Refusal> {
        let w = p_ew(n);
        let mut all: Vec<Arg<'_>> = args.to_vec();
        all.push(pw(&w));
        self.go(b, p, [groups(n, 256)?, 1, 1], 256, &all)
    }

    fn rope(
        &self,
        b: &mut CommandBatch<'_>,
        (x, stride): (&Buffer, usize),
        w: &Buffer,
        (heads, rows, pos0): (usize, usize, usize),
    ) -> Result<(), Refusal> {
        let p = p_rope(
            heads,
            rows,
            stride,
            pos0,
            self.rope_hi_len,
            self.spec.base.eps,
        );
        self.go(
            b,
            &self.k.rope,
            [u32_of(heads)?, u32_of(rows)?, 1],
            128,
            &[
                Arg::Buffer(x),
                Arg::Buffer(w),
                Arg::Buffer(&self.rope_lo),
                Arg::Buffer(&self.rope_hi),
                pw(&p),
            ],
        )
    }

    /// Encode the flush of rows `r0 .. r0 + m` of the engine's last pass
    /// at positions `pos ..`: the tap mixes, every layer's context K and V
    /// into its ring, the last row's Markov feature.
    fn encode_flush(
        &self,
        b: &mut CommandBatch<'_>,
        engine: &Inkling2MetalEngine,
        r0: usize,
        m: usize,
    ) -> Result<(), Refusal> {
        let c = &self.spec.base;
        let (h, kvh) = (c.hidden, c.kv_heads);
        let kvw = kvh * HEAD_DIM;
        let er = engine.max_rows();
        let taps = self.tap_slots.map(|s| (s * er + r0) * h);
        let mix_stride = self.max_rows * h;
        let p = p_mix(h, m, taps, h, (mix_stride, h), c.eps);
        self.go(
            b,
            &self.k.mix,
            [u32_of(m)?, u32_of(c.layers + 1)?, 1],
            256,
            &[
                Arg::Buffer(engine.arena()),
                at(engine.hfin(), r0 * h),
                Arg::Buffer(&self.mixw),
                Arg::Buffer(&self.norms),
                Arg::Buffer(&self.s.mixout),
                pw(&p),
            ],
        )?;
        self.ew(
            b,
            &self.k.copy,
            &[
                at(&self.s.mixout, c.layers * mix_stride + (m - 1) * h),
                Arg::Buffer(&self.s.feat),
            ],
            h,
        )?;
        for (l, layer) in self.layers.iter().enumerate() {
            let x = (&self.s.mixout, l * mix_stride, h);
            self.gemv(b, &layer.wk_ctx, x, (&self.s.kc, 0, kvw), None, None, m)?;
            self.gemv(b, &layer.wv_ctx, x, (&self.s.vc, 0, kvw), None, None, m)?;
            self.rope(b, (&self.s.kc, kvw), &layer.k_ctx_norm, (kvh, m, self.pos))?;
            let p = p_store(kvh, m, kvw, kvw, layer.cap, self.pos);
            self.go(
                b,
                &self.k.store,
                [u32_of(kvh)?, u32_of(m)?, 1],
                128,
                &[
                    Arg::Buffer(&self.s.kc),
                    Arg::Buffer(&self.s.vc),
                    Arg::Buffer(&layer.kc),
                    Arg::Buffer(&layer.vc),
                    pw(&p),
                ],
            )?;
        }
        Ok(())
    }

    /// Encode a block at `p` (the anchor's id in `toks[0]`) and `n` selector
    /// steps: the drafted tokens into `toks[1 ..= n]`.
    fn encode_block(
        &self,
        b: &mut CommandBatch<'_>,
        engine: &Inkling2MetalEngine,
        p: usize,
        n: usize,
    ) -> Result<(), Refusal> {
        let c = &self.spec.base;
        let (h, kvh, heads, ffn) = (c.hidden, c.kv_heads, c.heads, c.ffn);
        let (kvw, qw) = (kvh * HEAD_DIM, heads * HEAD_DIM);
        let bl = self.spec.block;
        let s = &self.s;
        let w = prm::embed(h, self.embed_vocab, 1, c.eps);
        self.go(
            b,
            &self.k.embed_norm,
            [1, 1, 1],
            256,
            &[
                Arg::Buffer(engine.embed_table()),
                Arg::Buffer(&s.toks),
                Arg::Buffer(&self.embd_norm),
                Arg::Buffer(&s.x0),
                pw(&w),
            ],
        )?;
        let scale = (1.0 / (HEAD_DIM as f64).sqrt()) as f32;
        for (l, layer) in self.layers.iter().enumerate() {
            let xin = if l == 0 { &s.x0 } else { &s.xs[l - 1] };
            self.rmsnorm(
                b,
                Arg::Buffer(xin),
                &layer.attn_norm,
                Arg::Buffer(&s.hb),
                bl,
            )?;
            let hb = (&s.hb, 0, h);
            self.gemv(b, &layer.wq, hb, (&s.q, 0, qw), None, None, bl)?;
            self.gemv(b, &layer.wk, hb, (&s.k, 0, kvw), None, None, bl)?;
            self.gemv(b, &layer.wv, hb, (&s.v, 0, kvw), None, None, bl)?;
            self.rope(b, (&s.q, qw), &layer.q_norm, (heads, bl, p))?;
            self.rope(b, (&s.k, kvw), &layer.k_norm, (kvh, bl, p))?;
            let ps = p_store(kvh, bl, kvw, kvw, layer.cap, p);
            self.go(
                b,
                &self.k.store,
                [u32_of(kvh)?, u32_of(bl)?, 1],
                128,
                &[
                    Arg::Buffer(&s.k),
                    Arg::Buffer(&s.v),
                    Arg::Buffer(&layer.kc),
                    Arg::Buffer(&layer.vc),
                    pw(&ps),
                ],
            )?;
            let end = p + bl;
            let start = if layer.window > 0 {
                end.saturating_sub(layer.window)
            } else {
                0
            };
            let pa = p_attn((heads, kvh, layer.cap), (start, end), bl, qw, scale);
            self.go(
                b,
                &self.k.attn,
                [u32_of(heads)?, u32_of(bl)?, 1],
                128,
                &[
                    Arg::Buffer(&s.q),
                    Arg::Buffer(&layer.kc),
                    Arg::Buffer(&layer.vc),
                    Arg::Buffer(&s.attn),
                    pw(&pa),
                ],
            )?;
            self.gemv(b, &layer.wo, (&s.attn, 0, qw), (&s.o, 0, h), None, None, bl)?;
            self.ew(
                b,
                &self.k.resid,
                &[Arg::Buffer(xin), Arg::Buffer(&s.o), Arg::Buffer(&s.r)],
                bl * h,
            )?;
            self.rmsnorm(
                b,
                Arg::Buffer(&s.r),
                &layer.ffn_norm,
                Arg::Buffer(&s.hb),
                bl,
            )?;
            self.gemv(b, &layer.wg, hb, (&s.g, 0, ffn), None, None, bl)?;
            self.gemv(b, &layer.wu, hb, (&s.u, 0, ffn), None, None, bl)?;
            self.ew(
                b,
                &self.k.silu,
                &[Arg::Buffer(&s.g), Arg::Buffer(&s.u), Arg::Buffer(&s.a)],
                bl * ffn,
            )?;
            self.gemv(b, &layer.wd, (&s.a, 0, ffn), (&s.d, 0, h), None, None, bl)?;
            self.ew(
                b,
                &self.k.resid,
                &[Arg::Buffer(&s.r), Arg::Buffer(&s.d), Arg::Buffer(&s.xs[l])],
                bl * h,
            )?;
        }
        let last = s.xs.last().ok_or_else(|| bad("no layers"))?;
        self.rmsnorm(
            b,
            Arg::Buffer(last),
            &self.output_norm,
            Arg::Buffer(&s.xn),
            bl,
        )?;
        // The head over the drafted rows (block rows 1 ..= n).
        let vocab = self.spec.vocab;
        let head = engine.lm_head();
        let pg = prm::gemv(
            head.rows,
            head.k,
            n,
            h,
            vocab,
            (head.rows, head.rows),
            0,
            0,
            0,
        );
        let x = at(&s.xn, h);
        self.go(
            b,
            &self.k.head,
            [groups(head.rows, 64)?, 1, 1],
            256,
            &[
                Arg::BufferOffset(&head.buf, 0),
                head.s_arg(),
                head.b_arg(),
                x,
                x,
                x,
                Arg::Buffer(&s.logits),
                pw(&pg),
            ],
        )?;
        let rank = self.spec.rank;
        let nchunks = vocab.div_ceil(ARGMAX_CHUNK);
        let pa = prm::argmax(vocab, 1, ARGMAX_CHUNK, nchunks, 0.0, vocab);
        for i in 0..n {
            let pp = p_prep(rank, h, i, self.w1.kind, vocab);
            self.go(
                b,
                &self.k.prep,
                [1, 1, 1],
                256,
                &[
                    Arg::Buffer(&s.state),
                    Arg::Buffer(&self.w1.buf),
                    Arg::Buffer(&s.toks),
                    Arg::Buffer(&s.xn),
                    Arg::Buffer(&s.feat),
                    Arg::Buffer(&s.concat),
                    pw(&pp),
                ],
            )?;
            self.gemv(
                b,
                &self.joint,
                (&s.concat, 0, 2 * (rank + h)),
                (&s.gates, 0, 3 * rank),
                Some(&self.joint_b),
                None,
                1,
            )?;
            let pgt = p_gate(rank);
            self.go(
                b,
                &self.k.gate,
                [groups(rank, 256)?, 1, 1],
                256,
                &[
                    Arg::Buffer(&s.gates),
                    Arg::Buffer(&s.state),
                    Arg::Buffer(&s.latent),
                    pw(&pgt),
                ],
            )?;
            self.gemv(
                b,
                &self.w2,
                (&s.latent, 0, rank),
                (&s.scores, 0, vocab),
                Some(&self.w2_b),
                Some((&s.logits, i * vocab, vocab)),
                1,
            )?;
            self.go(
                b,
                &self.k.argmax_chunks,
                [u32_of(nchunks)?, 1, 1],
                256,
                &[
                    Arg::Buffer(&s.scores),
                    Arg::Buffer(&s.bestv),
                    Arg::Buffer(&s.besti),
                    pw(&pa),
                ],
            )?;
            self.go(
                b,
                &self.k.argmax_final,
                [1, 1, 1],
                32,
                &[
                    Arg::Buffer(&s.bestv),
                    Arg::Buffer(&s.besti),
                    at(&s.toks, i + 1),
                    at(&s.tok_val, i + 1),
                    pw(&pa),
                ],
            )?;
        }
        Ok(())
    }

    /// Flush rows `r0 .. r0 + m` of the engine's last pass (its arena and
    /// final rows, read before its next pass) at the next positions, by a
    /// command buffer of its own.
    ///
    /// # Errors
    ///
    /// `Shape` for no rows, rows past the pass's capacity or the drafter's
    /// positions; as the command buffer.
    pub fn flush(
        &mut self,
        engine: &Inkling2MetalEngine,
        r0: usize,
        m: usize,
    ) -> Result<(), Refusal> {
        if m == 0 || r0 + m > self.max_rows.min(engine.max_rows()) {
            return Err(bad(format!("a flush of rows {r0} .. {}", r0 + m)));
        }
        self.check_room(self.pos + m)?;
        let mut b = engine.device().batch()?;
        self.encode_flush(&mut b, engine, r0, m)?;
        b.finish()?;
        self.pos += m;
        Ok(())
    }

    /// One round in ONE command buffer: flush the first `m` rows of the
    /// engine's last pass (0: none) at the next positions, then draft `n`
    /// tokens (at most `block - 1`) after `anchor` at the position after.
    ///
    /// # Errors
    ///
    /// `Shape` for `m` past the pass's rows, `n` of 0 or past the block, an
    /// anchor past the vocabulary, no context, or a block past the
    /// capacity; as the command buffer.
    pub fn round(
        &mut self,
        engine: &Inkling2MetalEngine,
        (m, anchor, n): (usize, u32, usize),
    ) -> Result<DraftRound, Refusal> {
        if m > self.max_rows.min(engine.max_rows()) || n == 0 || n >= self.spec.block {
            return Err(bad(format!("a round flushing {m} and drafting {n}")));
        }
        if anchor as usize >= self.spec.vocab {
            return Err(bad(format!("anchor {anchor} past the vocabulary")));
        }
        let p = self.pos + m;
        if p == 0 {
            return Err(bad("a block before any context"));
        }
        self.check_room(p)?;
        let mut ids = vec![0_u8; 4 * self.spec.block];
        ids[..4].copy_from_slice(&anchor.to_le_bytes());
        self.s.toks.upload(&ids)?;
        self.s.state.zero()?;
        let mut b = engine.device().batch()?;
        if m > 0 {
            self.encode_flush(&mut b, engine, 0, m)?;
        }
        self.encode_block(&mut b, engine, p, n)?;
        let gpu = b.finish()?;
        self.pos = p;
        let words = super::engine::read_u32(&self.s.toks, 1, n)?;
        Ok(DraftRound {
            tokens: words,
            gpu_seconds: gpu,
        })
    }

    /// [`DsparkMetal::round`] with every dispatch in a command buffer of
    /// its own: each kernel's total GPU seconds and dispatches, largest
    /// first (the buffers' own overhead included).
    ///
    /// # Errors
    ///
    /// As [`DsparkMetal::round`].
    pub fn profile_round(
        &mut self,
        engine: &Inkling2MetalEngine,
        (m, anchor, n): (usize, u32, usize),
    ) -> Result<Vec<(&'static str, f64, usize)>, Refusal> {
        if m > self.max_rows.min(engine.max_rows()) || n == 0 || n >= self.spec.block {
            return Err(bad(format!("a round flushing {m} and drafting {n}")));
        }
        let p = self.pos + m;
        if p == 0 || anchor as usize >= self.spec.vocab {
            return Err(bad(
                "a block before any context, or an anchor past the vocabulary",
            ));
        }
        self.check_room(p)?;
        let mut ids = vec![0_u8; 4 * self.spec.block];
        ids[..4].copy_from_slice(&anchor.to_le_bytes());
        self.s.toks.upload(&ids)?;
        self.s.state.zero()?;
        *self.prof.borrow_mut() = Some(Vec::new());
        let times = (|| {
            let mut b = engine.device().batch()?;
            if m > 0 {
                self.encode_flush(&mut b, engine, 0, m)?;
            }
            self.encode_block(&mut b, engine, p, n)?;
            b.finish_each()
        })();
        let names = self.prof.borrow_mut().take().unwrap_or_default();
        let times = times?;
        self.pos = p;
        let mut by: Vec<(&'static str, f64, usize)> = Vec::new();
        for (name, t) in names.iter().zip(times) {
            match by.iter_mut().find(|e| e.0 == *name) {
                Some(e) => {
                    e.1 += t;
                    e.2 += 1;
                }
                None => by.push((name, t, 1)),
            }
        }
        by.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(by)
    }

    /// A copy of the rings, the feature and the position.
    ///
    /// # Errors
    ///
    /// As the buffer access.
    pub fn checkpoint(&self) -> Result<DsparkMetalCheckpoint, Refusal> {
        let mut rings = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let mut k = vec![0_u8; l.kc.bytes()];
            let mut v = vec![0_u8; l.vc.bytes()];
            l.kc.download(&mut k)?;
            l.vc.download(&mut v)?;
            rings.push((k, v));
        }
        let mut feat = vec![0_u8; self.s.feat.bytes()];
        self.s.feat.download(&mut feat)?;
        Ok(DsparkMetalCheckpoint {
            pos: self.pos,
            rings,
            feat,
        })
    }

    /// Resume at `cp`.
    ///
    /// # Errors
    ///
    /// `Shape` for another drafter's checkpoint; as the buffer access.
    pub fn restore(&mut self, cp: &DsparkMetalCheckpoint) -> Result<(), Refusal> {
        if cp.rings.len() != self.layers.len() || cp.feat.len() != self.s.feat.bytes() {
            return Err(bad("a checkpoint of another drafter"));
        }
        for (l, (k, v)) in self.layers.iter().zip(&cp.rings) {
            l.kc.upload(k)?;
            l.vc.upload(v)?;
        }
        self.s.feat.upload(&cp.feat)?;
        self.pos = cp.pos;
        Ok(())
    }

    /// The last block's normed rows (`[block, hidden]`) and the head's
    /// logits of the drafted rows (`[block, vocab]`), for tests.
    ///
    /// # Errors
    ///
    /// As the buffer access.
    pub fn last_block(&self) -> Result<(Vec<f32>, Vec<f32>), Refusal> {
        let (h, b, v) = (self.spec.base.hidden, self.spec.block, self.spec.vocab);
        Ok((
            super::engine::read_f32(&self.s.xn, 0, b * h)?,
            super::engine::read_f32(&self.s.logits, 0, b * v)?,
        ))
    }

    /// The selector's feature (the last flushed row's Markov mix), for tests.
    ///
    /// # Errors
    ///
    /// As the buffer access.
    pub fn feature(&self) -> Result<Vec<f32>, Refusal> {
        super::engine::read_f32(&self.s.feat, 0, self.spec.base.hidden)
    }

    /// Layer `l`'s ring rows (`[kv_heads, cap, 128]` K then V) and its
    /// capacity, for tests.
    ///
    /// # Errors
    ///
    /// `Shape` for a layer past the last; as the buffer access.
    pub fn ring(&self, l: usize) -> Result<(Vec<f32>, Vec<f32>, usize), Refusal> {
        let layer = self
            .layers
            .get(l)
            .ok_or_else(|| bad(format!("no layer {l}")))?;
        let n = layer.kc.bytes() / 4;
        Ok((
            super::engine::read_f32(&layer.kc, 0, n)?,
            super::engine::read_f32(&layer.vc, 0, n)?,
            layer.cap,
        ))
    }
}
