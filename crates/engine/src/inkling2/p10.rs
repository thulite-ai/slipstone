//! Inkling2's Phase 10 kernels ([`INKLING2_P10_PTX`], a module of its own,
//! so every earlier text stays exactly as reviewed) and their typed,
//! length-checked launch wrappers ([`Inkling2P10Kernels`]): the batched
//! prefill's GEMMs and attention on the tensor cores, and the speculative
//! verification's attention reading the cache once for a KV head's query
//! heads.
//!
//! | kernel | operation |
//! |---|---|
//! | `gemm_q8_tc_f32` | Phase 6's `gemm_q8_f32` (a batch's projections over the affine `q8`) as `mma.sync` m16n8k16 with f16 inputs and f32 sums |
//! | `gemm_bf16_tc_f32` | Phase 6's `gemm_bf16_f32` on the tensor cores, each input split into two f16 parts (f32-accurate products) |
//! | `moe_q3_w13_tc_f32`, `moe_q2_w13_tc_f32` | Phase 6's grouped expert gate-and-up GEMMs and their activation, on the tensor cores |
//! | `moe_q3_w2_tc_f32`, `moe_q2_w2_tc_f32` | Phase 6's grouped expert down GEMMs times the route weight, on the tensor cores |
//! | `rel_attn_prefill_q8_tc_f32`, `rel_attn_prefill_q4_tc_f32` | Phase 6's causal prefill attention on the tensor cores, its keys cut into splits ([`attn_parts_len`]) |
//! | `attn_merge_tc_f32` | the splits merged with the sink and the attention gate |
//! | `rel_attn_decode_q8_splitk_tok10_f32`, `rel_attn_decode_q4_splitk_tok10_f32` | Phase 7's batched split-K attention (stage one), a block a KV head: its partials bit for bit |
//!
//! Each GEMM takes its Phase 6 kernel's parameters and computes its outputs
//! with one f16 rounding of every weight (`scale q + bias`) and of every
//! input; every product and sum is f32. The attention rounds each key and
//! value (`scale q + bias`), each scaled query and each probability once to
//! f16; its scores, softmax and sums are f32. The verification's attention
//! runs Phase 7's instructions in Phase 7's order for every piece, so its
//! partials (and the merges Phase 7 runs on them) are Phase 7's exactly.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::cast_possible_truncation,
    reason = "index arithmetic over shapes each wrapper checks first (every width far below u32)"
)]

use super::p5::{CursorAttention, DecodeCursor, KvRef, LowBits};
use super::p6::{LowBitBank6, ProjRef};
use super::p7::{BatchSplit, MAX_BATCH_ROWS};
use super::{DeviceSlice, EntrySpec, HEAD_DIM, parse_entries, ptx10, shape, u32_of};
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};

use KernelParam::{F32, Pointer as P, U32};

/// The Phase 10 module's PTX text.
pub const INKLING2_P10_PTX: ApprovedPtx = ApprovedPtx::new("inkling2-phase10", ptx10::TEXT_P10);

const W13: &[KernelParam] = &[P, P, P, P, P, P, U32, U32, U32, U32, F32, F32];
const W2: &[KernelParam] = &[P, P, P, P, P, P, P, U32, U32, U32];
const ATTN8: &[KernelParam] = &[
    P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, F32,
];
const ATTN4: &[KernelParam] = &[
    P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, F32,
];
const TOK8: &[KernelParam] = &[
    P, P, P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, F32, U32, U32, U32, U32, U32,
    U32, U32,
];
const TOK4: &[KernelParam] = &[
    P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, F32, U32, U32, U32, U32, U32, U32,
    U32,
];

/// The entries of [`INKLING2_P10_PTX`], in source order. Loading refuses a
/// text whose own `.entry` lists differ.
pub const P10_ENTRIES: [EntrySpec; 11] = [
    EntrySpec {
        name: "gemm_q8_tc_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "gemm_bf16_tc_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "moe_q3_w13_tc_f32",
        params: W13,
    },
    EntrySpec {
        name: "moe_q2_w13_tc_f32",
        params: W13,
    },
    EntrySpec {
        name: "moe_q3_w2_tc_f32",
        params: W2,
    },
    EntrySpec {
        name: "moe_q2_w2_tc_f32",
        params: W2,
    },
    EntrySpec {
        name: "rel_attn_prefill_q8_tc_f32",
        params: ATTN8,
    },
    EntrySpec {
        name: "rel_attn_prefill_q4_tc_f32",
        params: ATTN4,
    },
    EntrySpec {
        name: "attn_merge_tc_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rel_attn_decode_q8_splitk_tok10_f32",
        params: TOK8,
    },
    EntrySpec {
        name: "rel_attn_decode_q4_splitk_tok10_f32",
        params: TOK4,
    },
];

const GEMM_Q8: usize = 0;
const GEMM_BF16: usize = 1;
const W13_Q3: usize = 2;
const W13_Q2: usize = 3;
const W2_Q3: usize = 4;
const W2_Q2: usize = 5;
const ATTN_Q8: usize = 6;
const ATTN_Q4: usize = 7;
const ATTN_MERGE: usize = 8;
const TOK_Q8: usize = 9;
const TOK_Q4: usize = 10;

/// A tensor-core block's threads (four warps).
const TC_THREADS: u32 = 128;
/// The projection GEMM's tile: rows a block.
pub const TC_TILE_ROWS: usize = 64;
/// The projection GEMM's tile: tokens a block.
pub const TC_TILE_TOKENS: usize = 64;
/// The BF16 GEMM's tile: tokens a block (rows as the `q8` GEMM's).
pub const TC_BF16_TOKENS: usize = 16;
/// The expert gate-and-up block's gate rows (as many up rows again).
pub const TC_W13_ROWS: usize = 64;
/// The expert down block's channels.
pub const TC_W2_ROWS: usize = 128;
/// The low-bit banks' group (along k).
const LOWBIT_GROUP: usize = 128;
/// The prefill attention's tokens a block (a warp's rows of one head).
pub const TC_ATTN_TOKENS: usize = 16;
/// The most query heads a KV head serves (a warp each).
pub const TC_ATTN_MAX_GROUP: usize = 4;
/// The merge's threads (one a dimension).
const MERGE_THREADS: u32 = 128;
/// The verification attention's threads (eight warps, as Phase 7's).
const TOK_THREADS: u32 = 256;
/// Verify rows a block of [`Inkling2P10Kernels::attn_tok`].
pub const TOK_ROWS: usize = 1;
/// Query heads a KV head [`Inkling2P10Kernels::attn_tok`] takes.
pub const TOK_MAX_GROUP: usize = 4;

/// `n` rows of `width` floats, row `t` at `t * stride + offset`, inside a
/// buffer of `len` elements.
fn fits(len: usize, n: usize, stride: usize, offset: usize, width: usize) -> bool {
    n.checked_sub(1)
        .and_then(|last| last.checked_mul(stride))
        .and_then(|a| a.checked_add(offset))
        .and_then(|a| a.checked_add(width))
        .is_some_and(|end| end <= len)
}

fn need(k: &'static str, what: &str, ok: bool) -> Result<(), Refusal> {
    if ok {
        Ok(())
    } else {
        Err(shape(k, format!("{what} past its buffer")))
    }
}

const fn dims(grid: [u32; 3]) -> LaunchDims {
    LaunchDims {
        grid,
        block: [TC_THREADS, 1, 1],
        shared_mem_bytes: 0,
    }
}

/// Floats of [`Inkling2P10Kernels::attn_prefill`]'s split partials for
/// `tokens` tokens of `heads` heads in `splits` splits: each piece's 128
/// unnormalized sums, then the pieces' maxima, then their sums (`None` past
/// `u32`).
#[must_use]
pub fn attn_parts_len(tokens: usize, heads: usize, splits: usize) -> Option<usize> {
    tokens
        .checked_mul(heads)?
        .checked_mul(splits)?
        .checked_mul(HEAD_DIM + 2)
        .filter(|&len| u32::try_from(len).is_ok())
}

/// The loaded Phase 10 module and its functions.
#[derive(Debug)]
pub struct Inkling2P10Kernels {
    module: Module,
    f: Vec<Function>,
}

impl Inkling2P10Kernels {
    /// Check the module's `.entry` lists against [`P10_ENTRIES`], load it
    /// into `ctx` and bind every function with its parameter kinds.
    ///
    /// # Errors
    ///
    /// `Shape` when the text's entries differ; as [`Context::load_approved`]
    /// and [`Module::function_typed`].
    pub fn load(ctx: &Context) -> Result<Inkling2P10Kernels, Refusal> {
        let declared = parse_entries(INKLING2_P10_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = P10_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("ptx", "the .entry lists differ from P10_ENTRIES"));
        }
        let module = ctx.load_approved(&INKLING2_P10_PTX)?;
        let f = P10_ENTRIES
            .iter()
            .map(|e| module.function_typed(e.name, e.params.to_vec()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Inkling2P10Kernels { module, f })
    }

    /// The loaded module.
    #[must_use]
    pub const fn module(&self) -> &Module {
        &self.module
    }

    /// The functions, in [`P10_ENTRIES`] order.
    #[must_use]
    pub fn functions(&self) -> Vec<&Function> {
        self.f.iter().collect()
    }

    fn go(
        &self,
        i: usize,
        stream: &Stream,
        d: LaunchDims,
        args: &[Arg<'_>],
    ) -> Result<(), Refusal> {
        self.f
            .get(i)
            .ok_or(Refusal::Size)?
            .launch_dims(Some(stream), d, args)
    }

    /// Whether [`Self::gemm`] takes `m` (the affine `q8`, or BF16 of a width a
    /// multiple of 64; any other runs Phase 6's GEMM).
    #[must_use]
    pub const fn takes(m: ProjRef<'_>) -> bool {
        match m {
            ProjRef::Q8(_) => true,
            ProjRef::Bf16(b) => b.k().is_multiple_of(64),
        }
    }

    /// `y[t y_ts + y_off + r] = sum_c W[row0 + r][c] x[t x_ts + x_off + c]`
    /// for `r < rows`, `t < n` on the tensor cores (Phase 6's
    /// [`super::Inkling2P6pKernels::gemm`]: `q8` with f16 inputs, BF16 with
    /// each input split into two f16 parts).
    ///
    /// # Errors
    ///
    /// `Shape` for rows past the matrix, a `k` not a multiple of 64, offsets
    /// or strides not multiples of 4, rows past their buffers or `y`
    /// aliasing `x`; otherwise as a launch.
    pub fn gemm<'m>(
        &self,
        stream: &Stream,
        m: impl Into<ProjRef<'m>>,
        (row0, rows): (usize, usize),
        (x, x_ts, x_off): (&DeviceSlice<f32>, usize, usize),
        (y, y_ts, y_off): (&DeviceSlice<f32>, usize, usize),
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "gemm_tc";
        let m = m.into();
        let (mrows, kk) = m.dims();
        let (mrows, kk) = (mrows as usize, kk as usize);
        if rows == 0 || n == 0 || row0.checked_add(rows).is_none_or(|e| e > mrows) {
            return Err(shape(k, format!("rows {row0}..+{rows} of {mrows}")));
        }
        if kk == 0 || !kk.is_multiple_of(64) {
            return Err(shape(k, format!("k {kk}")));
        }
        if !x_ts.is_multiple_of(4) || !x_off.is_multiple_of(4) {
            return Err(shape(k, "x stride or offset not a multiple of 4"));
        }
        need(k, "x", fits(x.len(), n, x_ts, x_off, kk))?;
        need(k, "y", fits(y.len(), n, y_ts, y_off, rows))?;
        if y.is_same(x) {
            return Err(shape(k, "y aliases x"));
        }
        let (mut args, idx, tokens) = match m {
            ProjRef::Q8(q) => (
                vec![q.q.arg(), q.scales.arg(), q.biases.arg()],
                GEMM_Q8,
                TC_TILE_TOKENS,
            ),
            ProjRef::Bf16(b) => (vec![b.bits.arg()], GEMM_BF16, TC_BF16_TOKENS),
        };
        args.extend([
            x.arg(),
            y.arg(),
            Arg::U32(u32_of(rows)?),
            Arg::U32(u32_of(kk)?),
            Arg::U32(u32_of(row0)?),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(x_ts)?),
            Arg::U32(u32_of(x_off)?),
            Arg::U32(u32_of(y_ts)?),
            Arg::U32(u32_of(y_off)?),
        ]);
        let grid = [
            u32_of(rows.div_ceil(TC_TILE_ROWS))?,
            u32_of(n.div_ceil(tokens))?,
            1,
        ];
        self.go(idx, stream, dims(grid), &args)
    }

    /// The batch's routed experts' gate and up rows and their activation
    /// over the buckets on the tensor cores: `act[i ffn + r]` for each entry
    /// `i` (`[n top_k, ffn]`) from token `i / top_k`'s `x` (`[n, k]`), as
    /// [`super::Inkling2P6pKernels::w13_gemm`].
    ///
    /// # Errors
    ///
    /// `Shape` for a bank of odd rows, a `k` not a multiple of 128 or
    /// operands of the wrong lengths; otherwise as a launch.
    pub fn w13_gemm(
        &self,
        stream: &Stream,
        bank: &LowBitBank6,
        (offs, list): (&DeviceSlice<u32>, &DeviceSlice<u32>),
        x: &DeviceSlice<f32>,
        act: &DeviceSlice<f32>,
        (top_k, gate_cap, up_cap): (usize, f32, f32),
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "w13_tc";
        let (experts, rows, kk) = bank.dims();
        if !rows.is_multiple_of(2) || rows == 0 {
            return Err(shape(k, "odd rows"));
        }
        if kk == 0 || !(kk as usize).is_multiple_of(LOWBIT_GROUP) {
            return Err(shape(k, format!("k {kk}")));
        }
        let ffn = rows as usize / 2;
        let entries = n * top_k;
        if top_k == 0 {
            return Err(shape(k, "no routes"));
        }
        need(k, "offs", offs.len() > experts as usize)?;
        need(k, "list", entries > 0 && list.len() >= entries)?;
        need(k, "x", x.len() >= n * kk as usize)?;
        need(k, "act", act.len() >= entries * ffn)?;
        if act.is_same(x) {
            return Err(shape(k, "act aliases x"));
        }
        let (qw, sb) = bank.device_words();
        let args = [
            qw.arg(),
            sb.arg(),
            offs.arg(),
            list.arg(),
            x.arg(),
            act.arg(),
            Arg::U32(experts),
            Arg::U32(u32_of(ffn)?),
            Arg::U32(kk),
            Arg::U32(u32_of(top_k)?),
            Arg::F32(gate_cap),
            Arg::F32(up_cap),
        ];
        let idx = match bank.bits() {
            LowBits::Q3 => W13_Q3,
            LowBits::Q2 => W13_Q2,
        };
        self.go(
            idx,
            stream,
            dims([u32_of(ffn.div_ceil(TC_W13_ROWS))?, experts, 1]),
            &args,
        )
    }

    /// The batch's routed experts' down rows over the buckets on the tensor
    /// cores: `out[i hidden + c] = weights[i] (down_e[c] . act[i])` for each
    /// entry `i`, as [`super::Inkling2P6pKernels::w2_gemm`].
    ///
    /// # Errors
    ///
    /// `Shape` for an `ffn` not a multiple of 128 or operands of the wrong
    /// lengths; otherwise as a launch.
    pub fn w2_gemm(
        &self,
        stream: &Stream,
        bank: &LowBitBank6,
        (offs, list): (&DeviceSlice<u32>, &DeviceSlice<u32>),
        weights: &DeviceSlice<f32>,
        act: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        entries: usize,
    ) -> Result<(), Refusal> {
        let k = "w2_tc";
        let (experts, hidden, ffn) = bank.dims();
        if ffn == 0 || !(ffn as usize).is_multiple_of(LOWBIT_GROUP) {
            return Err(shape(k, format!("ffn {ffn}")));
        }
        need(k, "offs", offs.len() > experts as usize)?;
        need(k, "list", entries > 0 && list.len() >= entries)?;
        need(k, "weights", weights.len() >= entries)?;
        need(k, "act", act.len() >= entries * ffn as usize)?;
        need(k, "out", out.len() >= entries * hidden as usize)?;
        if out.is_same(act) || out.is_same(weights) {
            return Err(shape(k, "out aliases an input"));
        }
        let (qw, sb) = bank.device_words();
        let args = [
            qw.arg(),
            sb.arg(),
            offs.arg(),
            list.arg(),
            weights.arg(),
            act.arg(),
            out.arg(),
            Arg::U32(experts),
            Arg::U32(hidden),
            Arg::U32(ffn),
        ];
        let idx = match bank.bits() {
            LowBits::Q3 => W2_Q3,
            LowBits::Q2 => W2_Q2,
        };
        self.go(
            idx,
            stream,
            dims([u32_of((hidden as usize).div_ceil(TC_W2_ROWS))?, experts, 1]),
            &args,
        )
    }

    /// Causal attention of `n` tokens (already appended at `cursor[0] + t`)
    /// over `cache`, the sink and the attention gate on the tensor cores, as
    /// [`super::Inkling2P6pKernels::attn_prefill`]: each block's keys cut
    /// into `splits` splits (partials in `parts`), then merged.
    ///
    /// # Errors
    ///
    /// `Shape` for a group (heads over KV heads) past 4, a ring smaller than
    /// the window and the batch, no splits, `parts` shorter than
    /// [`attn_parts_len`], operands of the wrong lengths, or `out` or `parts`
    /// aliasing an input or each other; otherwise as a launch.
    pub fn attn_prefill(
        &self,
        stream: &Stream,
        q: &DeviceSlice<f32>,
        cache: KvRef<'_>,
        (rel, sink): (&DeviceSlice<f32>, &DeviceSlice<f32>),
        (gate, gate_ts, gate_off): (&DeviceSlice<f32>, usize, usize),
        out: &DeviceSlice<f32>,
        s: CursorAttention,
        (cursor, n, splits): (&DecodeCursor, usize, usize),
        parts: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let k = "attn_prefill_tc";
        let (kvh, cap) = cache.dims();
        if s.kv_heads != kvh as usize || s.capacity != cap as usize {
            return Err(shape(
                k,
                "the shape's KV heads or capacity differ from the cache's",
            ));
        }
        if s.kv_heads == 0 || !s.heads.is_multiple_of(s.kv_heads) {
            return Err(shape(k, "heads not a multiple of the KV heads"));
        }
        let group = s.heads / s.kv_heads;
        if group > TC_ATTN_MAX_GROUP {
            return Err(shape(k, format!("a group of {group} past 4")));
        }
        if n == 0 || (s.window > 0 && s.capacity + 1 < s.window + n) {
            return Err(shape(k, "a ring smaller than its window and the batch"));
        }
        if splits == 0 {
            return Err(shape(k, "no splits"));
        }
        let parts_len = attn_parts_len(n, s.heads, splits).ok_or(Refusal::Size)?;
        need(k, "parts", parts.len() >= parts_len)?;
        let qw = s.heads * HEAD_DIM;
        need(k, "q", q.len() >= n * qw)?;
        need(k, "rel", rel.len() >= n * s.heads * s.distances)?;
        need(k, "sink", sink.len() >= n * s.heads)?;
        need(k, "gate", fits(gate.len(), n, gate_ts, gate_off, qw))?;
        need(k, "out", out.len() >= n * qw)?;
        if [q, rel, sink, gate]
            .iter()
            .any(|b| b.is_same(out) || b.is_same(parts))
            || out.is_same(parts)
        {
            return Err(shape(k, "out or parts aliases an input"));
        }
        let tail = [
            parts.arg(),
            cursor.words().arg(),
            Arg::U32(u32_of(s.heads)?),
            Arg::U32(u32_of(group)?),
            Arg::U32(cap),
            Arg::U32(u32_of(s.distances)?),
            Arg::U32(u32_of(s.window)?),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(splits)?),
            Arg::F32(s.scale),
        ];
        let d = LaunchDims {
            grid: [u32_of(n.div_ceil(TC_ATTN_TOKENS))?, kvh, u32_of(splits)?],
            block: [u32_of(group * 32)?, 1, 1],
            shared_mem_bytes: 0,
        };
        match cache {
            KvRef::Q8(c) => {
                let mut args = vec![
                    q.arg(),
                    c.k.q.arg(),
                    c.k.scales.arg(),
                    c.k.biases.arg(),
                    c.v.q.arg(),
                    c.v.scales.arg(),
                    c.v.biases.arg(),
                    rel.arg(),
                ];
                args.extend(tail);
                self.go(ATTN_Q8, stream, d, &args)?;
            }
            KvRef::Q4(c) => {
                let [kq, ks, vq, vs] = c.words();
                let mut args = vec![q.arg(), kq.arg(), ks.arg(), vq.arg(), vs.arg(), rel.arg()];
                args.extend(tail);
                self.go(ATTN_Q4, stream, d, &args)?;
            }
        }
        let args = [
            parts.arg(),
            sink.arg(),
            gate.arg(),
            out.arg(),
            Arg::U32(u32_of(s.heads)?),
            Arg::U32(u32_of(splits)?),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(gate_off)?),
            Arg::U32(u32_of(gate_ts)?),
        ];
        let d = LaunchDims {
            grid: [u32_of(s.heads)?, u32_of(n)?, 1],
            block: [MERGE_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(ATTN_MERGE, stream, d, &args)
    }

    /// Phase 7's [`super::Inkling2P7Kernels::attn_tok`] (the batched split-K
    /// cursor attention's stage one) with a block for each KV head, split
    /// and [`TOK_ROWS`] rows: every K and V word read once for the KV head's
    /// query heads, each piece's partials Phase 7's bit for bit (the same
    /// per-warp key order and instructions), so its merges run unchanged.
    ///
    /// # Errors
    ///
    /// `Shape` as Phase 7's, and for more than [`TOK_MAX_GROUP`] query heads
    /// a KV head; otherwise as a launch.
    pub fn attn_tok(
        &self,
        stream: &Stream,
        (q, q_ts): (&DeviceSlice<f32>, usize),
        cache: KvRef<'_>,
        (rel, rel_ts): (&DeviceSlice<f32>, usize),
        split: &BatchSplit,
        s: CursorAttention,
        (cursor, n, zstep): (&DecodeCursor, usize, u32),
    ) -> Result<(), Refusal> {
        let (q8, args, d) = Self::attn_tok_args(
            (q, q_ts),
            cache,
            (rel, rel_ts),
            split,
            s,
            (cursor, n, zstep),
        )?;
        self.go(if q8 { TOK_Q8 } else { TOK_Q4 }, stream, d, &args)
    }

    /// [`Self::attn_tok`]'s checked arguments and grid, and whether the
    /// cache is `q8_0` (Phase 11's tree twin appends its layout to them).
    ///
    /// # Errors
    ///
    /// As [`Self::attn_tok`].
    pub(super) fn attn_tok_args<'a>(
        (q, q_ts): (&'a DeviceSlice<f32>, usize),
        cache: KvRef<'a>,
        (rel, rel_ts): (&'a DeviceSlice<f32>, usize),
        split: &'a BatchSplit,
        s: CursorAttention,
        (cursor, n, zstep): (&'a DecodeCursor, usize, u32),
    ) -> Result<(bool, Vec<Arg<'a>>, LaunchDims), Refusal> {
        let k = "attn_tok10";
        let (heads, rows, m, l, acc) = split.buffers();
        let (kvh, cap) = cache.dims();
        if n == 0
            || n > MAX_BATCH_ROWS
            || s.kv_heads != kvh as usize
            || s.capacity != cap as usize
            || s.heads == 0
            || !s.heads.is_multiple_of(s.kv_heads)
            || s.heads / s.kv_heads > TOK_MAX_GROUP
            || s.window > s.capacity
            || heads as usize != s.heads
            || n > rows as usize
            || zstep > 1
        {
            return Err(shape(k, "rows, a cache, window or split of another shape"));
        }
        need(k, "q", fits(q.len(), n, q_ts, 0, s.heads * HEAD_DIM))?;
        need(
            k,
            "rel",
            fits(rel.len(), n, rel_ts, 0, s.heads * s.distances),
        )?;
        let pts = split.piece_ts();
        let tail = [
            Arg::U32(heads),
            Arg::U32(u32_of(s.heads / s.kv_heads)?),
            Arg::U32(cap),
            Arg::U32(u32_of(s.distances)?),
            Arg::U32(u32_of(s.window)?),
            Arg::U32(split.splits()),
            Arg::F32(s.scale),
            Arg::U32(u32_of(q_ts)?),
            Arg::U32(u32_of(rel_ts)?),
            Arg::U32(pts),
            Arg::U32(pts),
            Arg::U32(pts * HEAD_DIM as u32),
            Arg::U32(zstep),
            Arg::U32(u32_of(n)?),
        ];
        let d = LaunchDims {
            grid: [u32_of(n.div_ceil(TOK_ROWS))?, split.splits(), kvh],
            block: [TOK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        let mut args = vec![q.arg()];
        let q8 = match cache {
            KvRef::Q8(c) => {
                args.extend([
                    c.k.q.arg(),
                    c.k.scales.arg(),
                    c.k.biases.arg(),
                    c.v.q.arg(),
                    c.v.scales.arg(),
                    c.v.biases.arg(),
                ]);
                true
            }
            KvRef::Q4(c) => {
                let [kq, ks, vq, vs] = c.words();
                args.extend([kq.arg(), ks.arg(), vq.arg(), vs.arg()]);
                false
            }
        };
        args.extend([rel.arg(), m.arg(), l.arg(), acc.arg(), cursor.words().arg()]);
        args.extend(tail);
        Ok((q8, args, d))
    }
}
