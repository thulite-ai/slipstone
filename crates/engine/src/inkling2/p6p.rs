//! Inkling2's Phase 6 batched prefill kernels ([`INKLING2_P6P_PTX`], a
//! module of its own, so every decode text stays exactly as reviewed) and
//! their typed, length-checked launch wrappers ([`Inkling2P6pKernels`]): a
//! prompt runs `n` tokens a step through every layer visit.
//!
//! | kernel | operation |
//! |---|---|
//! | `rmsnorm_tok_f32`, `bf16_embed_lookup_tok_f32`, `rows_rmsnorm_tok_f32`, `input_stage_tok_f32`, `gate_mix_tok_f32`, `gate_down_tok_f32`, `gate_apply_tok_f32`, `moe_router_topk_tok_f32` | the decode kernels of Phases 2, 4 and 6 for token `ctaid.z`, made from their reviewed texts: each batched pointer moved by its token stride, nothing else changed |
//! | `kv_append_q8_tok_f32`, `kv_append_q4_tok_f32` | Phase 5's cursor appends for token `t` at position `cursor[0] + t` |
//! | `qkv_post_tok_f32` | Phase 6's `qkv_post_f32` per token, each convolution reading the state and then the batch's earlier raw rows |
//! | `conv_state_advance_f32` | a convolution's state moved past the batch |
//! | `conv_res_tok_f32` | the output convolution and the residual per token, over the same history |
//! | `gemm_q8_f32`, `gemm_bf16_f32` | tiled GEMMs: each weight chunk read and dequantized once for 64 tokens |
//! | `rel_attn_prefill_q8_f32`, `rel_attn_prefill_q4_f32` | causal attention of the batch over the cache, the sink and the attention gate |
//! | `moe_bucket_u32` | the batch's routes grouped by expert |
//! | `moe_q3_w13_gemm_f32`, `moe_q2_w13_gemm_f32`, `moe_q3_w2_gemm_f32`, `moe_q2_w2_gemm_f32` | the routed experts as grouped GEMMs over the buckets |
//! | `moe_route_sum_f32` | a token's routes summed in route order |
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

use super::p3::Bf16Matrix;
use super::p4::MAX_MIX_SOURCES;
use super::p5::{CursorAttention, DecodeCursor, KvRef, LowBits};
use super::p6::{
    ConvResidual, GateOperands, INPUT_MAX_HIDDEN, INPUT_MAX_RANK, INPUT_THREADS, InputStage,
    LowBitBank6, ProjRef, QkvPost, mix_scale,
};
use super::{
    BLOCK_THREADS, DeviceSlice, EntrySpec, HEAD_DIM, exact_len, parse_entries, ptx6p, shape, u32_of,
};
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};

use KernelParam::{F32, Pointer as P, U32};

/// The Phase 6 prefill module's PTX text.
pub const INKLING2_P6P_PTX: ApprovedPtx =
    ApprovedPtx::new("inkling2-phase6-prefill", ptx6p::TEXT_P6P);

/// A GEMM tile's rows (the projections and the expert down rows).
pub const GEMM_TILE_ROWS: usize = 128;
/// A GEMM tile's tokens.
pub const GEMM_TILE_TOKENS: usize = 64;
/// The expert gate-and-up tile's rows (as many up rows again).
pub const W13_TILE_ROWS: usize = 64;
/// The prefill attention's query rows a block (tokens times the group's heads).
pub const ATTN_ROWS: usize = 24;
/// The most entries `moe_bucket_u32` groups by expert.
pub const MAX_BUCKET_EXPERTS: usize = 256;

// the bucket kernel's block size (CUDA's per-block thread limit)
const BUCKET_THREADS: u32 = 1024;
const ATTN_THREADS: u32 = 128;
const KV_THREADS: u32 = 128;
const QKV_THREADS: u32 = 128;

/// The 23 entries of [`INKLING2_P6P_PTX`], in source order. Loading refuses
/// a text whose own `.entry` lists differ.
pub const P6P_ENTRIES: [EntrySpec; 23] = [
    EntrySpec {
        name: "rmsnorm_tok_f32",
        params: &[P, P, P, U32, F32, U32, U32],
    },
    EntrySpec {
        name: "bf16_embed_lookup_tok_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rows_rmsnorm_tok_f32",
        params: &[P, P, P, U32, U32, F32, U32, U32],
    },
    EntrySpec {
        name: "input_stage_tok_f32",
        params: &[
            P, P, P, P, P, U32, U32, U32, U32, U32, U32, F32, F32, F32, U32, U32,
        ],
    },
    EntrySpec {
        name: "gate_mix_tok_f32",
        params: &[
            P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32, F32, F32, U32, U32,
        ],
    },
    EntrySpec {
        name: "gate_down_tok_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "gate_apply_tok_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "moe_router_topk_tok_f32",
        params: &[P, P, P, P, U32, U32, U32, F32, U32, U32, U32],
    },
    EntrySpec {
        name: "kv_append_q8_tok_f32",
        params: &[P, P, P, P, P, P, P, P, U32, U32, P],
    },
    EntrySpec {
        name: "kv_append_q4_tok_f32",
        params: &[P, P, P, P, P, P, U32, U32, P],
    },
    EntrySpec {
        name: "qkv_post_tok_f32",
        params: &[
            P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32,
            U32, U32, U32, U32, U32, U32, U32, F32, F32, F32, U32,
        ],
    },
    EntrySpec {
        name: "conv_state_advance_f32",
        params: &[P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "conv_res_tok_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "gemm_q8_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "gemm_bf16_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rel_attn_prefill_q8_f32",
        params: &[
            P, P, P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, F32,
        ],
    },
    EntrySpec {
        name: "rel_attn_prefill_q4_f32",
        params: &[
            P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, F32,
        ],
    },
    EntrySpec {
        name: "moe_bucket_u32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "moe_q3_w13_gemm_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32, U32, F32, F32],
    },
    EntrySpec {
        name: "moe_q2_w13_gemm_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32, U32, F32, F32],
    },
    EntrySpec {
        name: "moe_q3_w2_gemm_f32",
        params: &[P, P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "moe_q2_w2_gemm_f32",
        params: &[P, P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "moe_route_sum_f32",
        params: &[P, P, P, U32, U32, U32],
    },
];

const RMSNORM: usize = 0;
const EMBED: usize = 1;
const RNORM: usize = 2;
const INPUT: usize = 3;
const GMIX: usize = 4;
const GDOWN: usize = 5;
const GAPPLY: usize = 6;
const TOPK: usize = 7;
const KV8: usize = 8;
const KV4: usize = 9;
const QKV: usize = 10;
const ADVANCE: usize = 11;
const CONV_RES: usize = 12;
const GEMM_Q8: usize = 13;
const GEMM_BF16: usize = 14;
const ATTN_Q8: usize = 15;
const ATTN_Q4: usize = 16;
const BUCKET: usize = 17;
const W13_Q3: usize = 18;
const W13_Q2: usize = 19;
const W2_Q3: usize = 20;
const W2_Q2: usize = 21;
const ROUTE_SUM: usize = 22;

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

fn dims(grid: [u32; 3], block: u32) -> LaunchDims {
    LaunchDims {
        grid,
        block: [block, 1, 1],
        shared_mem_bytes: 0,
    }
}

/// The loaded Phase 6 prefill module and its 23 functions.
#[derive(Debug)]
pub struct Inkling2P6pKernels {
    module: Module,
    f: Vec<Function>,
}

impl Inkling2P6pKernels {
    /// Check the module's `.entry` lists against [`P6P_ENTRIES`], load it
    /// into `ctx` and bind every function with its parameter kinds.
    ///
    /// # Errors
    ///
    /// `Shape` when the text's entries differ; as [`Context::load_approved`]
    /// and [`Module::function_typed`].
    pub fn load(ctx: &Context) -> Result<Inkling2P6pKernels, Refusal> {
        let declared = parse_entries(INKLING2_P6P_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = P6P_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("ptx", "the .entry lists differ from P6P_ENTRIES"));
        }
        let module = ctx.load_approved(&INKLING2_P6P_PTX)?;
        let f = P6P_ENTRIES
            .iter()
            .map(|e| module.function_typed(e.name, e.params.to_vec()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Inkling2P6pKernels { module, f })
    }

    /// The loaded module.
    #[must_use]
    pub const fn module(&self) -> &Module {
        &self.module
    }

    /// The functions, in [`P6P_ENTRIES`] order.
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

    /// The batch's embedding rows: `out[t] = table[ids[t]]` widened from
    /// BF16 (Phase 4's lookup a token), `t < n`.
    ///
    /// # Errors
    ///
    /// `Shape` for `ids` or `out` too short; otherwise as a launch.
    pub fn embed_tok(
        &self,
        stream: &Stream,
        table: &Bf16Matrix,
        ids: &DeviceSlice<u32>,
        out: &DeviceSlice<f32>,
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "embed_tok";
        let h = table.k() as usize;
        need(k, "ids", n > 0 && ids.len() >= n)?;
        need(k, "out", fits(out.len(), n, h, 0, h))?;
        let args = [
            table.bits.arg(),
            ids.arg(),
            out.arg(),
            Arg::U32(table.rows()),
            Arg::U32(table.k()),
            Arg::U32(0),
            Arg::U32(1),
            Arg::U32(table.k()),
        ];
        self.go(
            EMBED,
            stream,
            dims(
                [table.k().div_ceil(BLOCK_THREADS), 1, u32_of(n)?],
                BLOCK_THREADS,
            ),
            &args,
        )
    }

    /// Phase 2's `rmsnorm_f32` of row `x[t x_ts ..+ h]` into `y[t y_ts ..]`
    /// for `t < n`.
    ///
    /// # Errors
    ///
    /// `Shape` for a weight of another length or rows past their buffers;
    /// otherwise as a launch.
    pub fn rmsnorm_tok(
        &self,
        stream: &Stream,
        (x, x_ts): (&DeviceSlice<f32>, usize),
        w: &DeviceSlice<f32>,
        (y, y_ts): (&DeviceSlice<f32>, usize),
        eps: f32,
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "rmsnorm_tok";
        let h = w.len();
        need(k, "x", fits(x.len(), n, x_ts, 0, h))?;
        need(k, "y", fits(y.len(), n, y_ts, 0, h))?;
        if y.is_same(x) || y.is_same(w) {
            return Err(shape(k, "y aliases an input"));
        }
        let args = [
            x.arg(),
            w.arg(),
            y.arg(),
            Arg::U32(u32_of(h)?),
            Arg::F32(eps),
            Arg::U32(u32_of(x_ts)?),
            Arg::U32(u32_of(y_ts)?),
        ];
        self.go(
            RMSNORM,
            stream,
            dims([1, 1, u32_of(n)?], BLOCK_THREADS),
            &args,
        )
    }

    fn check_input_tok(
        k: &'static str,
        s: &InputStage<'_>,
        n: usize,
        arena_ts: usize,
        out_ts: usize,
    ) -> Result<(), Refusal> {
        let h = s.hidden;
        if h == 0 || h > INPUT_MAX_HIDDEN || !h.is_multiple_of(8) || s.blocks == 0 || n == 0 {
            return Err(shape(
                k,
                format!("hidden {h}, {} rows, {n} tokens", s.blocks),
            ));
        }
        if !arena_ts.is_multiple_of(h) || !fits(s.arena.len(), n, arena_ts, 0, arena_ts) {
            return Err(shape(k, "the batch's arenas past the buffer"));
        }
        let arena_rows = arena_ts / h;
        let list = s.rows.rows();
        let (first, m) = s.mix;
        if m > MAX_MIX_SOURCES || first.checked_add(m).is_none_or(|e| e > list.len()) {
            return Err(shape(k, format!("a mix of {m} sources at {first}")));
        }
        if list[first..first + m]
            .iter()
            .any(|&r| r as usize >= arena_rows)
        {
            return Err(shape(k, "a source row past a token's arena"));
        }
        if m == 0 && s.part_row >= arena_rows {
            return Err(shape(k, "the partial row past a token's arena"));
        }
        if m > 0 && s.queries.len() < (s.q0 + s.blocks) * h {
            return Err(shape(k, "query rows past the queries"));
        }
        if s.norm.len() < s.blocks * h || !fits(s.out.len(), n, out_ts, 0, s.blocks * h) {
            return Err(shape(k, "norm or output rows past their buffers"));
        }
        if s.out.is_same(s.arena) || s.out.is_same(s.queries) || s.out.is_same(s.norm) {
            return Err(shape(k, "the output aliases an input"));
        }
        Ok(())
    }

    /// Phase 6's `input_stage_f32` for each token `t < n`: arena `t` at `t
    /// arena_ts`, its `s.blocks` output rows at `t out_ts` floats.
    ///
    /// # Errors
    ///
    /// `Shape` for operands past their buffers or a mix past a token's
    /// arena; otherwise as a launch.
    pub fn input_stage_tok(
        &self,
        stream: &Stream,
        s: InputStage<'_>,
        n: usize,
        arena_ts: usize,
        out_ts: usize,
    ) -> Result<(), Refusal> {
        self.input_stage_tok_by(None, stream, s, n, arena_ts, out_ts)
    }

    /// [`Inkling2P6pKernels::input_stage_tok`] with `by` (a kernel taking
    /// `input_stage_tok_f32`'s parameters, grid and block and computing its
    /// outputs, such as Phase 9's `input_stage9_tok_f32`) in place of the
    /// phase's own when given.
    ///
    /// # Errors
    ///
    /// As [`Inkling2P6pKernels::input_stage_tok`].
    pub fn input_stage_tok_by(
        &self,
        by: Option<&Function>,
        stream: &Stream,
        s: InputStage<'_>,
        n: usize,
        arena_ts: usize,
        out_ts: usize,
    ) -> Result<(), Refusal> {
        let k = "input_stage_tok";
        Self::check_input_tok(k, &s, n, arena_ts, out_ts)?;
        let args = [
            s.arena.arg(),
            s.rows.device().arg(),
            s.queries.arg(),
            s.norm.arg(),
            s.out.arg(),
            Arg::U32(u32_of(s.mix.0)?),
            Arg::U32(u32_of(s.mix.1)?),
            Arg::U32(u32_of(s.part_row)?),
            Arg::U32(u32_of(s.q0)?),
            Arg::U32(u32_of(s.hidden)?),
            Arg::U32(u32::from(s.normalize)),
            Arg::F32(s.eps),
            Arg::F32(s.mix_eps),
            Arg::F32(mix_scale(s.hidden)),
            Arg::U32(u32_of(arena_ts)?),
            Arg::U32(u32_of(out_ts)?),
        ];
        let d = dims([u32_of(s.blocks)?, 1, u32_of(n)?], INPUT_THREADS);
        match by {
            Some(f) => f.launch_dims(Some(stream), d, &args),
            None => self.go(INPUT, stream, d, &args),
        }
    }

    /// Phase 6's gated input (its four launches) for each token `t < n`:
    /// `xm` holds `s.blocks` rows of `4 hidden` a token at `t xm_ts`, `c`
    /// `s.blocks` rows of `rank` at `t c_ts`.
    ///
    /// # Errors
    ///
    /// As [`Inkling2P6pKernels::input_stage_tok`]; `Shape` for a gate under
    /// an unnormalized mix, a rank outside 8..=256 or not a power of two, or
    /// scratch past its buffers.
    pub fn gated_input_tok(
        &self,
        stream: &Stream,
        s: InputStage<'_>,
        g: GateOperands<'_>,
        xm: (&DeviceSlice<f32>, usize),
        c: (&DeviceSlice<f32>, usize),
        n: usize,
        arena_ts: usize,
        out_ts: usize,
    ) -> Result<(), Refusal> {
        self.gated_input_tok_by(None, stream, s, g, xm, c, n, arena_ts, out_ts)
    }

    /// [`Inkling2P6pKernels::gated_input_tok`] with `by` (a kernel taking
    /// `gate_mix_tok_f32`'s parameters, grid and block and computing its
    /// outputs, such as Phase 9's `gate_mix9_tok_f32`) in place of the
    /// phase's own mix launch when given.
    ///
    /// # Errors
    ///
    /// As [`Inkling2P6pKernels::gated_input_tok`].
    #[allow(
        clippy::too_many_lines,
        reason = "the gated input's four launches, each with its argument list"
    )]
    pub fn gated_input_tok_by(
        &self,
        by: Option<&Function>,
        stream: &Stream,
        s: InputStage<'_>,
        g: GateOperands<'_>,
        (xm, xm_ts): (&DeviceSlice<f32>, usize),
        (c, c_ts): (&DeviceSlice<f32>, usize),
        n: usize,
        arena_ts: usize,
        out_ts: usize,
    ) -> Result<(), Refusal> {
        let k = "gated_input_tok";
        Self::check_input_tok(k, &s, n, arena_ts, out_ts)?;
        let h = s.hidden;
        let list = s.rows.rows();
        let (gf, gn) = g.mix;
        if gn == 0 || gn > MAX_MIX_SOURCES || gf.checked_add(gn).is_none_or(|e| e > list.len()) {
            return Err(shape(k, "a gate without its message sources"));
        }
        if list[gf..gf + gn]
            .iter()
            .any(|&r| r as usize >= arena_ts / h)
        {
            return Err(shape(k, "a message row past a token's arena"));
        }
        if !s.normalize {
            return Err(shape(k, "a gate under an unnormalized mix"));
        }
        if !g.rank.is_power_of_two() || g.rank < 8 || g.rank > INPUT_MAX_RANK {
            return Err(shape(k, format!("rank {}", g.rank)));
        }
        if g.g0 + s.blocks > g.gates || g.queries.len() < (g.g0 + s.blocks) * h {
            return Err(shape(k, "gates past the stacks"));
        }
        exact_len(k, "down", g.gates.checked_mul(g.rank * 2 * h), g.down.len())?;
        exact_len(k, "gain", g.gates.checked_mul(g.rank * h), g.gain.len())?;
        exact_len(k, "forget", g.gates.checked_mul(g.rank * h), g.forget.len())?;
        need(k, "xm", fits(xm.len(), n, xm_ts, 0, s.blocks * 4 * h))?;
        need(k, "c", fits(c.len(), n, c_ts, 0, s.blocks * g.rank))?;
        let (h32, rank, g0, blocks, n32) = (
            u32_of(h)?,
            u32_of(g.rank)?,
            u32_of(g.g0)?,
            u32_of(s.blocks)?,
            u32_of(n)?,
        );
        let (xts, cts) = (u32_of(xm_ts)?, u32_of(c_ts)?);
        let args = [
            s.arena.arg(),
            s.rows.device().arg(),
            s.queries.arg(),
            g.queries.arg(),
            xm.arg(),
            Arg::U32(u32_of(s.mix.0)?),
            Arg::U32(u32_of(s.mix.1)?),
            Arg::U32(u32_of(s.part_row)?),
            Arg::U32(u32_of(s.q0)?),
            Arg::U32(u32_of(gf)?),
            Arg::U32(u32_of(gn)?),
            Arg::U32(g0),
            Arg::U32(h32),
            Arg::U32(1),
            Arg::F32(s.mix_eps),
            Arg::F32(mix_scale(h)),
            Arg::U32(u32_of(arena_ts)?),
            Arg::U32(xts),
        ];
        let d = dims([blocks, 1, n32], INPUT_THREADS);
        match by {
            Some(f) => f.launch_dims(Some(stream), d, &args)?,
            None => self.go(GMIX, stream, d, &args)?,
        }
        let args = [
            g.down.arg(),
            xm.arg(),
            c.arg(),
            Arg::U32(h32),
            Arg::U32(rank),
            Arg::U32(g0),
            Arg::U32(xts),
            Arg::U32(cts),
        ];
        self.go(
            GDOWN,
            stream,
            dims([rank.div_ceil(8), blocks, n32], BLOCK_THREADS),
            &args,
        )?;
        let args = [
            g.gain.arg(),
            g.forget.arg(),
            c.arg(),
            xm.arg(),
            Arg::U32(h32),
            Arg::U32(rank),
            Arg::U32(g0),
            Arg::U32(cts),
            Arg::U32(xts),
        ];
        let lanes = h32 * (rank / 8);
        self.go(
            GAPPLY,
            stream,
            dims([lanes.div_ceil(BLOCK_THREADS), blocks, n32], BLOCK_THREADS),
            &args,
        )?;
        let args = [
            xm.arg(),
            s.norm.arg(),
            s.out.arg(),
            Arg::U32(h32),
            Arg::U32(4 * h32),
            Arg::F32(s.eps),
            Arg::U32(xts),
            Arg::U32(u32_of(out_ts)?),
        ];
        self.go(RNORM, stream, dims([blocks, 1, n32], INPUT_THREADS), &args)
    }

    /// `y[t y_ts + y_off + r] = sum_c W[row0 + r][c] x[t x_ts + x_off + c]`
    /// for `r < rows`, `t < n` (the tiled GEMM).
    ///
    /// # Errors
    ///
    /// `Shape` for rows past the matrix, a `k` not a multiple of 64 (`q8_0`)
    /// or 32 (BF16), offsets or strides not multiples of 4, rows past their
    /// buffers or `y` aliasing `x`; otherwise as a launch.
    pub fn gemm<'m>(
        &self,
        stream: &Stream,
        m: impl Into<ProjRef<'m>>,
        (row0, rows): (usize, usize),
        (x, x_ts, x_off): (&DeviceSlice<f32>, usize, usize),
        (y, y_ts, y_off): (&DeviceSlice<f32>, usize, usize),
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "gemm";
        let m = m.into();
        let (mrows, kk) = m.dims();
        let (mrows, kk) = (mrows as usize, kk as usize);
        let (unit, idx) = match m {
            ProjRef::Q8(_) => (64, GEMM_Q8),
            ProjRef::Bf16(_) => (32, GEMM_BF16),
        };
        if rows == 0 || n == 0 || row0.checked_add(rows).is_none_or(|e| e > mrows) {
            return Err(shape(k, format!("rows {row0}..+{rows} of {mrows}")));
        }
        if kk == 0 || !kk.is_multiple_of(unit) {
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
        let mut args = match m {
            ProjRef::Q8(q) => vec![q.q.arg(), q.scales.arg(), q.biases.arg()],
            ProjRef::Bf16(b) => vec![b.bits.arg()],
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
            u32_of(rows.div_ceil(GEMM_TILE_ROWS))?,
            u32_of(n.div_ceil(GEMM_TILE_TOKENS))?,
            1,
        ];
        self.go(idx, stream, dims(grid, BLOCK_THREADS), &args)
    }

    /// Phase 6's `qkv_post_f32` for each token `t < n` at position
    /// `cursor[0] + t`: its projections at `t proj_ts` of `p.proj`, its
    /// outputs at `t` times their widths (`p.q_out` `[n, heads, 128]`, ...,
    /// `p.rel_out` `[n, heads, range]`). The states are read, not moved
    /// ([`Inkling2P6pKernels::conv_advance`] moves them).
    ///
    /// # Errors
    ///
    /// `Shape` for operands of the wrong lengths or offsets past a token's
    /// row; otherwise as a launch.
    pub fn qkv_post_tok(
        &self,
        stream: &Stream,
        p: QkvPost<'_>,
        n: usize,
        proj_ts: usize,
    ) -> Result<(), Refusal> {
        let (args, d) = Self::qkv_post_args(p, n, proj_ts)?;
        self.go(QKV, stream, d, &args)
    }

    /// [`Self::qkv_post_tok`]'s checked arguments and grid (Phase 11's tree
    /// twin appends its layout to them).
    ///
    /// # Errors
    ///
    /// As [`Self::qkv_post_tok`].
    pub(super) fn qkv_post_args(
        p: QkvPost<'_>,
        n: usize,
        proj_ts: usize,
    ) -> Result<(Vec<Arg<'_>>, LaunchDims), Refusal> {
        let k = "qkv_post_tok";
        let (heads, kvh) = (p.heads, p.kv_heads);
        let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
        if n == 0 || heads == 0 || kvh == 0 || p.taps == 0 || p.range == 0 || p.d_rel == 0 {
            return Err(shape(k, "zero tokens, heads, taps, range or d_rel"));
        }
        if p.d_rel > HEAD_DIM {
            return Err(shape(k, "d_rel past 128"));
        }
        let [qo, ko, vo, ro, kto, vto, so] = p.offsets;
        let mut spans = vec![
            (qo, qw),
            (ko, kvw),
            (vo, kvw),
            (ro, heads * p.d_rel),
            (so, heads),
        ];
        if p.dynamic {
            spans.push((kto, kvh * p.taps));
            spans.push((vto, kvh * p.taps));
        }
        if spans
            .iter()
            .any(|&(o, w)| o.checked_add(w).is_none_or(|e| e > proj_ts))
        {
            return Err(shape(k, "a projection past a token's row"));
        }
        need(k, "proj", fits(p.proj.len(), n, proj_ts, 0, proj_ts))?;
        exact_len(k, "q_scale", Some(qw), p.q_scale.len())?;
        exact_len(k, "k_conv", p.taps.checked_mul(kvw), p.k_conv.len())?;
        exact_len(k, "v_conv", p.taps.checked_mul(kvw), p.v_conv.len())?;
        let st = ((p.taps - 1) * kvw).max(1);
        exact_len(k, "k_state", Some(st), p.k_state.len())?;
        exact_len(k, "v_state", Some(st), p.v_state.len())?;
        exact_len(k, "rel_scale", Some(heads * p.d_rel), p.rel_scale.len())?;
        exact_len(k, "rel_proj", Some(p.d_rel * p.range), p.rel_proj.len())?;
        need(k, "q_out", p.q_out.len() >= n * qw)?;
        need(k, "k_out", p.k_out.len() >= n * kvw)?;
        need(k, "v_out", p.v_out.len() >= n * kvw)?;
        need(k, "rel_out", p.rel_out.len() >= n * heads * p.range)?;
        need(k, "sink_out", p.sink_out.len() >= n * heads)?;
        let outs = [p.q_out, p.k_out, p.v_out, p.rel_out, p.sink_out];
        if outs.iter().any(|o| o.is_same(p.proj)) {
            return Err(shape(k, "an output aliases proj"));
        }
        let (taus, cursor, tau_on) = match p.tau {
            Some((t, c)) => (t, c, 1),
            None => (p.taus, p.cursor, 0),
        };
        let args = [
            p.proj.arg(),
            p.q_scale.arg(),
            p.k_conv.arg(),
            p.v_conv.arg(),
            p.k_state.arg(),
            p.v_state.arg(),
            p.rel_scale.arg(),
            p.rel_proj.arg(),
            p.q_out.arg(),
            p.k_out.arg(),
            p.v_out.arg(),
            p.rel_out.arg(),
            p.sink_out.arg(),
            taus.values().arg(),
            cursor.words().arg(),
            Arg::U32(u32_of(qo)?),
            Arg::U32(u32_of(ko)?),
            Arg::U32(u32_of(vo)?),
            Arg::U32(u32_of(ro)?),
            Arg::U32(u32_of(kto)?),
            Arg::U32(u32_of(vto)?),
            Arg::U32(u32_of(so)?),
            Arg::U32(u32_of(heads)?),
            Arg::U32(u32_of(kvh)?),
            Arg::U32(u32_of(p.taps)?),
            Arg::U32(u32::from(p.dynamic)),
            Arg::U32(u32_of(p.range)?),
            Arg::U32(u32_of(p.d_rel)?),
            Arg::U32(tau_on),
            Arg::U32(u32_of(taus.len())?),
            Arg::F32(p.qk_clip),
            Arg::F32(p.rel_clip),
            Arg::F32(p.eps),
            Arg::U32(u32_of(proj_ts)?),
        ];
        let blocks = u32_of(2 * heads + 2 * kvh)?;
        Ok((args.to_vec(), dims([blocks, 1, u32_of(n)?], QKV_THREADS)))
    }

    /// A short convolution's state (`[taps - 1, width]`) moved past `n`
    /// tokens whose raw rows are `src[t src_ts + src_off ..+ width]`.
    ///
    /// # Errors
    ///
    /// `Shape` for a state of another length or rows past `src`; otherwise
    /// as a launch.
    pub fn conv_advance(
        &self,
        stream: &Stream,
        (src, src_ts, src_off): (&DeviceSlice<f32>, usize, usize),
        state: &DeviceSlice<f32>,
        width: usize,
        taps: usize,
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "conv_advance";
        if taps == 0 || width == 0 {
            return Err(shape(k, "zero taps or width"));
        }
        exact_len(k, "state", Some(((taps - 1) * width).max(1)), state.len())?;
        need(k, "src", fits(src.len(), n, src_ts, src_off, width))?;
        if state.is_same(src) {
            return Err(shape(k, "the state aliases src"));
        }
        let args = [
            src.arg(),
            state.arg(),
            Arg::U32(u32_of(width)?),
            Arg::U32(u32_of(src_ts)?),
            Arg::U32(u32_of(src_off)?),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(taps)?),
        ];
        self.go(
            ADVANCE,
            stream,
            dims(
                [u32_of(width)?.div_ceil(BLOCK_THREADS), 1, 1],
                BLOCK_THREADS,
            ),
            &args,
        )
    }

    /// The output convolution and residual for each token `t < n`: `y[t
    /// y_ts ..+ hidden]` over the state then the batch's earlier `y` rows,
    /// into arena `t` (at `t arena_ts`). The state is read, not moved.
    ///
    /// # Errors
    ///
    /// `Shape` for operands of the wrong lengths, rows past the arena or
    /// aliasing; otherwise as a launch.
    pub fn conv_res_tok(
        &self,
        stream: &Stream,
        (y, y_ts): (&DeviceSlice<f32>, usize),
        c: ConvResidual<'_>,
        hidden: usize,
        n: usize,
        arena_ts: usize,
    ) -> Result<(), Refusal> {
        let (args, d) = Self::conv_res_args((y, y_ts), c, hidden, n, arena_ts)?;
        self.go(CONV_RES, stream, d, &args)
    }

    /// [`Self::conv_res_tok`]'s checked arguments and grid (Phase 11's tree
    /// twin appends its layout to them).
    ///
    /// # Errors
    ///
    /// As [`Self::conv_res_tok`].
    pub(super) fn conv_res_args<'a>(
        (y, y_ts): (&'a DeviceSlice<f32>, usize),
        c: ConvResidual<'a>,
        hidden: usize,
        n: usize,
        arena_ts: usize,
    ) -> Result<(Vec<Arg<'a>>, LaunchDims), Refusal> {
        let k = "conv_res_tok";
        if hidden == 0 || c.taps == 0 || !arena_ts.is_multiple_of(hidden) {
            return Err(shape(k, "zero hidden or taps"));
        }
        exact_len(k, "conv", c.taps.checked_mul(hidden), c.conv.len())?;
        exact_len(
            k,
            "state",
            Some(((c.taps - 1) * hidden).max(1)),
            c.state.len(),
        )?;
        need(k, "y", fits(y.len(), n, y_ts, 0, hidden))?;
        need(k, "arena", fits(c.arena.len(), n, arena_ts, 0, arena_ts))?;
        let rows = arena_ts / hidden;
        if c.new >= rows || (c.add && c.part >= rows) {
            return Err(shape(k, "an arena row past a token's arena"));
        }
        if c.arena.is_same(y) || c.arena.is_same(c.state) || c.arena.is_same(c.conv) {
            return Err(shape(k, "the arena aliases an input"));
        }
        let args = [
            y.arg(),
            c.conv.arg(),
            c.state.arg(),
            c.arena.arg(),
            Arg::U32(u32_of(hidden)?),
            Arg::U32(u32_of(c.taps)?),
            Arg::U32(u32_of(c.part)?),
            Arg::U32(u32_of(c.new)?),
            Arg::U32(u32::from(c.add)),
            Arg::U32(u32_of(y_ts)?),
            Arg::U32(u32_of(arena_ts)?),
        ];
        Ok((
            args.to_vec(),
            dims(
                [u32_of(hidden)?.div_ceil(BLOCK_THREADS), u32_of(n)?, 1],
                BLOCK_THREADS,
            ),
        ))
    }

    /// Phase 5's cursor append for `n` tokens: token `t`'s K and V rows
    /// (`[n, kv_heads, 128]`) at position `cursor[0] + t`.
    ///
    /// # Errors
    ///
    /// `Shape` for rows of the wrong lengths or more tokens than the
    /// capacity; otherwise as a launch.
    pub fn kv_append_tok(
        &self,
        stream: &Stream,
        k_new: &DeviceSlice<f32>,
        v_new: &DeviceSlice<f32>,
        cache: KvRef<'_>,
        cursor: &DecodeCursor,
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "kv_append_tok";
        let (kvh, cap) = cache.dims();
        let w = kvh as usize * HEAD_DIM;
        if n == 0 || n > cap as usize {
            return Err(shape(k, format!("{n} tokens into a capacity of {cap}")));
        }
        need(k, "k_new", k_new.len() >= n * w)?;
        need(k, "v_new", v_new.len() >= n * w)?;
        let grid = dims([kvh, 2, u32_of(n)?], KV_THREADS);
        match cache {
            KvRef::Q8(c) => {
                let args = [
                    k_new.arg(),
                    v_new.arg(),
                    c.k.q.arg(),
                    c.k.scales.arg(),
                    c.k.biases.arg(),
                    c.v.q.arg(),
                    c.v.scales.arg(),
                    c.v.biases.arg(),
                    Arg::U32(kvh),
                    Arg::U32(cap),
                    cursor.words().arg(),
                ];
                self.go(KV8, stream, grid, &args)
            }
            KvRef::Q4(c) => {
                let [kq, ks, vq, vs] = c.words();
                let args = [
                    k_new.arg(),
                    v_new.arg(),
                    kq.arg(),
                    ks.arg(),
                    vq.arg(),
                    vs.arg(),
                    Arg::U32(kvh),
                    Arg::U32(cap),
                    cursor.words().arg(),
                ];
                self.go(KV4, stream, grid, &args)
            }
        }
    }

    /// Causal attention of `n` tokens (already appended at `cursor[0] + t`)
    /// over `cache`, the sink and the attention gate: `out[t]` (`[n, heads,
    /// 128]`) from `q[t]`, `rel[t]` (`[n, heads, distances]`), `sink[t]`
    /// (`[n, heads]`) and the gate at `gate[t gate_ts + gate_off ..]`.
    ///
    /// # Errors
    ///
    /// `Shape` for a group (heads over KV heads) not dividing 24, a ring
    /// smaller than the window and the batch, operands of the wrong lengths
    /// or `out` aliasing an input; otherwise as a launch.
    pub fn attn_prefill(
        &self,
        stream: &Stream,
        q: &DeviceSlice<f32>,
        cache: KvRef<'_>,
        (rel, sink): (&DeviceSlice<f32>, &DeviceSlice<f32>),
        (gate, gate_ts, gate_off): (&DeviceSlice<f32>, usize, usize),
        out: &DeviceSlice<f32>,
        s: CursorAttention,
        cursor: &DecodeCursor,
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "attn_prefill";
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
        if !ATTN_ROWS.is_multiple_of(group) {
            return Err(shape(k, format!("a group of {group} does not divide 24")));
        }
        if n == 0 || (s.window > 0 && s.capacity + 1 < s.window + n) {
            return Err(shape(k, "a ring smaller than its window and the batch"));
        }
        let qw = s.heads * HEAD_DIM;
        need(k, "q", q.len() >= n * qw)?;
        need(k, "rel", rel.len() >= n * s.heads * s.distances)?;
        need(k, "sink", sink.len() >= n * s.heads)?;
        need(k, "gate", fits(gate.len(), n, gate_ts, gate_off, qw))?;
        need(k, "out", out.len() >= n * qw)?;
        if [q, rel, sink, gate].iter().any(|b| b.is_same(out)) {
            return Err(shape(k, "out aliases an input"));
        }
        if !gate_ts.is_multiple_of(4) || !gate_off.is_multiple_of(4) {
            return Err(shape(k, "gate stride or offset not a multiple of 4"));
        }
        let tail = [
            Arg::U32(u32_of(s.heads)?),
            Arg::U32(u32_of(group)?),
            Arg::U32(cap),
            Arg::U32(u32_of(s.distances)?),
            Arg::U32(u32_of(s.window)?),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(gate_off)?),
            Arg::U32(u32_of(gate_ts)?),
            Arg::F32(s.scale),
        ];
        let grid = dims(
            [u32_of(n.div_ceil(ATTN_ROWS / group))?, kvh, 1],
            ATTN_THREADS,
        );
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
                    sink.arg(),
                    gate.arg(),
                    out.arg(),
                    cursor.words().arg(),
                ];
                args.extend(tail);
                self.go(ATTN_Q8, stream, grid, &args)
            }
            KvRef::Q4(c) => {
                let [kq, ks, vq, vs] = c.words();
                let mut args = vec![
                    q.arg(),
                    kq.arg(),
                    ks.arg(),
                    vq.arg(),
                    vs.arg(),
                    rel.arg(),
                    sink.arg(),
                    gate.arg(),
                    out.arg(),
                    cursor.words().arg(),
                ];
                args.extend(tail);
                self.go(ATTN_Q4, stream, grid, &args)
            }
        }
    }

    /// Phase 2's router for each token `t < n`: logits `[n, experts]`, the
    /// chosen `indices` and `weights` `[n, top_k]`.
    ///
    /// # Errors
    ///
    /// `Shape` for more than 256 experts, a `top_k` outside 1..=experts or
    /// operands of the wrong lengths; otherwise as a launch.
    pub fn topk_tok(
        &self,
        stream: &Stream,
        (logits, experts): (&DeviceSlice<f32>, usize),
        bias: Option<&DeviceSlice<f32>>,
        (indices, weights, top_k): (&DeviceSlice<u32>, &DeviceSlice<f32>, usize),
        scale: f32,
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "topk_tok";
        if experts == 0 || experts > MAX_BUCKET_EXPERTS || top_k == 0 || top_k > experts || n == 0 {
            return Err(shape(k, "experts past 256 or top_k outside 1..=experts"));
        }
        need(k, "logits", logits.len() >= n * experts)?;
        need(k, "indices", indices.len() >= n * top_k)?;
        need(k, "weights", weights.len() >= n * top_k)?;
        if let Some(b) = bias {
            exact_len(k, "bias", Some(experts), b.len())?;
        }
        if weights.is_same(logits) || bias.is_some_and(|b| weights.is_same(b)) {
            return Err(shape(k, "weights alias an input"));
        }
        let args = [
            logits.arg(),
            bias.unwrap_or(logits).arg(),
            indices.arg(),
            weights.arg(),
            Arg::U32(u32_of(experts)?),
            Arg::U32(u32_of(top_k)?),
            Arg::U32(u32::from(bias.is_some())),
            Arg::F32(scale),
            Arg::U32(u32_of(experts)?),
            Arg::U32(u32_of(top_k)?),
            Arg::U32(u32_of(top_k)?),
        ];
        self.go(TOPK, stream, dims([1, 1, u32_of(n)?], BLOCK_THREADS), &args)
    }

    /// The batch's `entries` routes grouped by expert: `offs` (`experts +
    /// 1` words) and `list` (entries, each `token top_k + route`).
    ///
    /// # Errors
    ///
    /// `Shape` for more than 256 experts or operands of the wrong lengths;
    /// otherwise as a launch.
    pub fn bucket(
        &self,
        stream: &Stream,
        indices: &DeviceSlice<u32>,
        entries: usize,
        experts: usize,
        (offs, list): (&DeviceSlice<u32>, &DeviceSlice<u32>),
    ) -> Result<(), Refusal> {
        let k = "bucket";
        if experts == 0 || experts > MAX_BUCKET_EXPERTS || entries == 0 {
            return Err(shape(k, "no entries, or experts past 256"));
        }
        need(k, "indices", indices.len() >= entries)?;
        need(k, "offs", offs.len() > experts)?;
        need(k, "list", list.len() >= entries)?;
        if offs.is_same(list) || offs.is_same(indices) || list.is_same(indices) {
            return Err(shape(k, "operands alias"));
        }
        let args = [
            indices.arg(),
            offs.arg(),
            list.arg(),
            Arg::U32(u32_of(entries)?),
            Arg::U32(u32_of(experts)?),
        ];
        self.go(BUCKET, stream, dims([1, 1, 1], BUCKET_THREADS), &args)
    }

    /// The batch's routed experts' gate and up rows and their activation
    /// over the buckets: `act[i ffn + r]` for each entry `i` (`[n top_k,
    /// ffn]`) from token `i / top_k`'s `x` (`[n, k]`).
    ///
    /// # Errors
    ///
    /// `Shape` for a bank of odd rows or operands of the wrong lengths;
    /// otherwise as a launch.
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
        let k = "w13_gemm";
        let (experts, rows, kk) = bank.dims();
        if !rows.is_multiple_of(2) || rows == 0 {
            return Err(shape(k, "odd rows"));
        }
        let ffn = rows as usize / 2;
        let entries = n * top_k;
        need(k, "offs", offs.len() > experts as usize)?;
        need(k, "list", entries > 0 && list.len() >= entries)?;
        need(k, "x", x.len() >= n * kk as usize)?;
        need(k, "act", act.len() >= entries * ffn)?;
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
            dims(
                [u32_of(ffn.div_ceil(W13_TILE_ROWS))?, experts, 1],
                BLOCK_THREADS,
            ),
            &args,
        )
    }

    /// The batch's routed experts' down rows over the buckets: `out[i
    /// hidden + c] = weights[i] (down_e[c] . act[i])` for each entry `i`.
    ///
    /// # Errors
    ///
    /// `Shape` for operands of the wrong lengths; otherwise as a launch.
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
        let k = "w2_gemm";
        let (experts, hidden, ffn) = bank.dims();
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
            dims(
                [
                    u32_of(hidden as usize).map(|h| h.div_ceil(128))?,
                    experts,
                    1,
                ],
                BLOCK_THREADS,
            ),
            &args,
        )
    }

    /// Each token's routes summed in route order: `ysum[t hidden + c]` over
    /// `partial` (`[n top_k, hidden]`), routes past the experts skipped.
    ///
    /// # Errors
    ///
    /// `Shape` for operands of the wrong lengths; otherwise as a launch.
    pub fn route_sum(
        &self,
        stream: &Stream,
        (partial, indices): (&DeviceSlice<f32>, &DeviceSlice<u32>),
        ysum: &DeviceSlice<f32>,
        (hidden, top_k, experts): (usize, usize, usize),
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "route_sum";
        need(k, "partial", partial.len() >= n * top_k * hidden)?;
        need(k, "indices", indices.len() >= n * top_k)?;
        need(k, "ysum", n > 0 && ysum.len() >= n * hidden)?;
        if ysum.is_same(partial) {
            return Err(shape(k, "ysum aliases partial"));
        }
        let args = [
            partial.arg(),
            indices.arg(),
            ysum.arg(),
            Arg::U32(u32_of(hidden)?),
            Arg::U32(u32_of(top_k)?),
            Arg::U32(u32_of(experts)?),
        ];
        self.go(
            ROUTE_SUM,
            stream,
            dims(
                [u32_of(hidden)?.div_ceil(BLOCK_THREADS), u32_of(n)?, 1],
                BLOCK_THREADS,
            ),
            &args,
        )
    }
}
