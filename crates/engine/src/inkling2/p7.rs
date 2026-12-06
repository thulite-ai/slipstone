//! Inkling2's Phase 7 kernels ([`INKLING2_P7_PTX`], a module of its own, so
//! every earlier text stays exactly as reviewed) and their typed,
//! length-checked launch wrappers ([`Inkling2P7Kernels`]): Inkling 2 Mini's
//! `dspark` (`dflash`) drafter on the device.
//!
//! | kernel | operation |
//! |---|---|
//! | `ggml_q8_0_gemvb_f32` | `y = W x (+ b)` over a GGML `Q8_0` matrix for up to eight rows of `x`, each weight chunk read once |
//! | `dspark_mix_rms_f32` | the drafter's mixes of the target's four taps and their RMS norms (`decode/draft.rs` `mix`) |
//! | `dspark_qk_norm_rope_f32` | the per-head RMS norm and `NeoX` `RoPE` at a device position, from a two-level table |
//! | `dspark_bf16_residual_f32` | `bf16(x) + y` (`draft_residual_sum`) |
//! | `rel_attn_decode_q8_splitk_tok_f32` | Phase 5's cursor attention for token `ctaid.z`, at one sequence length or the batch's causal lengths |
//! | `rel_attn_splitk_merge_tok_f32` | Phase 3's split-K merge for token `ctaid.z` |
//! | `q8_head_argmax_b_f32`, `bf16_head_argmax_b_f32` | the head (and its first argmax stage) for up to eight rows, each logit the decode head's |
//! | `argmax_final_at_f32` | Phase 6's second argmax stage, its result at an index |
//! | `markov_prep_f32`, `markov_gate_f32`, `markov_head_argmax_f32` | one step of the drafter's Markov selector: the joint input, the recurrent gates, the folded head's corrected scores and their first argmax stage |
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
use super::p6::{LowBitBank6, ProjRef, Segments};
use super::{
    BLOCK_THREADS, DeviceSlice, EntrySpec, GgmlQ8Matrix, HEAD_DIM, MAX_SPLITS, parse_entries, ptx7,
    shape, u32_of,
};
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};

use KernelParam::{F32, Pointer as P, U32};

/// The Phase 7 module's PTX text.
pub const INKLING2_P7_PTX: ApprovedPtx = ApprovedPtx::new("inkling2-phase7", ptx7::TEXT_P7);

/// The most rows (tokens) one batched launch takes.
pub const MAX_BATCH_ROWS: usize = 8;

/// The low level of the `RoPE` table: positions `p % ROPE_LOW` (the high
/// level holds `p / ROPE_LOW`).
pub const ROPE_LOW: usize = 512;

/// The head's first-stage grid (blocks of eight warps), at most.
const HEAD_BLOCKS: u32 = 640;

const ATTN: &[KernelParam] = &[
    P, P, P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, F32, U32, U32, U32, U32, U32,
    U32,
];
const HEADB_Q8: &[KernelParam] = &[P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, F32];
const HEADB_BF: &[KernelParam] = &[P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, F32];

/// Tokens a batched head pass stages in shared memory, and the widest
/// hidden row it stages.
const HEAD_PASS: usize = 4;
const HEAD_K_MAX: usize = 2304;

/// The entries of [`INKLING2_P7_PTX`], in source order. Loading refuses a
/// text whose own `.entry` lists differ.
pub const P7_ENTRIES: [EntrySpec; 23] = [
    EntrySpec {
        name: "ggml_q8_0_gemvb_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "dspark_mix_rms_f32",
        params: &[
            P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32, F32,
        ],
    },
    EntrySpec {
        name: "dspark_qk_norm_rope_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "dspark_bf16_residual_f32",
        params: &[P, P, P, U32],
    },
    EntrySpec {
        name: "rel_attn_decode_q8_splitk_tok_f32",
        params: ATTN,
    },
    EntrySpec {
        name: "rel_attn_splitk_merge_tok_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "q8_head_argmax_b_f32",
        params: HEADB_Q8,
    },
    EntrySpec {
        name: "bf16_head_argmax_b_f32",
        params: HEADB_BF,
    },
    EntrySpec {
        name: "argmax_final_at_f32",
        params: &[P, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "markov_prep_f32",
        params: &[P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "markov_gate_f32",
        params: &[P, P, P, U32],
    },
    EntrySpec {
        name: "markov_head_argmax_f32",
        params: &[P, P, P, P, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "q8_gemv3b_f32",
        params: &[
            P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32,
        ],
    },
    EntrySpec {
        name: "bf16_gemv3b_f32",
        params: &[
            P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32,
        ],
    },
    EntrySpec {
        name: "moe_q3_w13_situ_g_f32",
        params: W13G,
    },
    EntrySpec {
        name: "moe_q2_w13_situ_g_f32",
        params: W13G,
    },
    EntrySpec {
        name: "moe_q3_w2_part_g_f32",
        params: W2G,
    },
    EntrySpec {
        name: "moe_q2_w2_part_g_f32",
        params: W2G,
    },
    EntrySpec {
        name: "rel_attn_decode_q4_splitk_tok_f32",
        params: &[
            P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, F32, U32, U32, U32, U32,
            U32, U32,
        ],
    },
    EntrySpec {
        name: "attn_merge_gate_tok_f32",
        params: &[
            P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32,
        ],
    },
    EntrySpec {
        name: "argmax_final_tok_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "conv_record_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "conv_commit4_f32",
        params: &[P, P, U32, P, P, U32, P, P, U32, P, P, U32, U32, U32, P],
    },
];

const W13G: &[KernelParam] = &[P, P, P, P, P, P, U32, U32, U32, U32, U32, F32, F32];
const W2G: &[KernelParam] = &[P, P, P, P, P, P, P, U32, U32, U32];

const GEMVB: usize = 0;
const MIX: usize = 1;
const ROPE: usize = 2;
const RESID: usize = 3;
const ATTN8: usize = 4;
const MERGE: usize = 5;
const HEAD_Q8: usize = 6;
const HEAD_BF16: usize = 7;
const ARGMAX_AT: usize = 8;
const MK_PREP: usize = 9;
const MK_GATE: usize = 10;
const MK_HEAD: usize = 11;
const G3B_Q8: usize = 12;
const G3B_BF16: usize = 13;
const W13_Q3: usize = 14;
const W13_Q2: usize = 15;
const W2_Q3: usize = 16;
const W2_Q2: usize = 17;
const ATTN4: usize = 18;
const MERGE_GATE: usize = 19;
const ARGMAX_TOK: usize = 20;
const CONV_RECORD: usize = 21;
const CONV_COMMIT: usize = 22;

/// The most entries (a batch's routes) one expert takes in a grouped mixture
/// launch: every token routes to an expert once.
const MOE_GROUP_MAX: usize = MAX_BATCH_ROWS;

/// The most experts a grouped mixture launch picks from (one a thread of
/// its block): block `j` takes the `j`-th expert with an entry.
const PICK_EXPERTS: usize = 256;

/// `n` rows of `width` elements, row `t` at `t * stride + offset`, inside a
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

fn rows_ok(k: &'static str, n: usize) -> Result<(), Refusal> {
    if n == 0 || n > MAX_BATCH_ROWS {
        Err(shape(k, format!("{n} rows (1 to {MAX_BATCH_ROWS})")))
    } else {
        Ok(())
    }
}

fn dims(grid: [u32; 3], block: u32) -> LaunchDims {
    LaunchDims {
        grid,
        block: [block, 1, 1],
        shared_mem_bytes: 0,
    }
}

/// `NeoX` `RoPE`'s cosines and sines at every position below `hi_len *
/// ROPE_LOW`, as two tables (`f64` values rounded once): `lo[p % ROPE_LOW]`
/// and `hi[p / ROPE_LOW]`, each `[positions, 64]` (cos, sin) pairs, the
/// angle `p base^(-2 d / 128)`.
#[derive(Debug)]
pub struct RopePairs {
    lo: DeviceSlice<f32>,
    hi: DeviceSlice<f32>,
    hi_len: u32,
}

impl RopePairs {
    /// The tables for positions below `positions` (rounded up to a multiple
    /// of [`ROPE_LOW`]) and `base`.
    ///
    /// # Errors
    ///
    /// `Shape` for no positions or a base not above 1; as the uploads.
    pub fn new(ctx: &Context, positions: usize, base: f64) -> Result<RopePairs, Refusal> {
        let (lo, hi, hi_len) = RopePairs::host(positions, base)?;
        Ok(RopePairs {
            lo: DeviceSlice::upload(ctx, &lo)?,
            hi: DeviceSlice::upload(ctx, &hi)?,
            hi_len: u32_of(hi_len)?,
        })
    }

    /// The host tables `(lo, hi, hi_len)`.
    ///
    /// # Errors
    ///
    /// `Shape` for no positions or a base not above 1.
    #[allow(
        clippy::cast_precision_loss,
        reason = "positions and dimensions below 2^32, exact in f64"
    )]
    pub fn host(positions: usize, base: f64) -> Result<(Vec<f32>, Vec<f32>, usize), Refusal> {
        if positions == 0 || base.partial_cmp(&1.0) != Some(core::cmp::Ordering::Greater) {
            return Err(shape(
                "rope pairs",
                format!("{positions} positions, base {base}"),
            ));
        }
        let half = HEAD_DIM / 2;
        let hi_len = positions.div_ceil(ROPE_LOW);
        let freq: Vec<f64> = (0..half)
            .map(|d| base.powf(-((2 * d) as f64) / HEAD_DIM as f64))
            .collect();
        let table = |n: usize, step: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(n * half * 2);
            for p in 0..n {
                for f in &freq {
                    let a = (p * step) as f64 * f;
                    out.push(a.cos() as f32);
                    out.push(a.sin() as f32);
                }
            }
            out
        };
        Ok((table(ROPE_LOW, 1), table(hi_len, ROPE_LOW), hi_len))
    }

    /// Positions the tables cover.
    #[must_use]
    pub const fn positions(&self) -> usize {
        self.hi_len as usize * ROPE_LOW
    }
}

/// Split-K partials for up to [`MAX_BATCH_ROWS`] rows: `m` and `l`
/// (`[rows, heads, splits]`) and `acc` (`[rows, heads, splits, 128]`).
#[derive(Debug)]
pub struct BatchSplit {
    heads: u32,
    splits: u32,
    rows: u32,
    m: DeviceSlice<f32>,
    l: DeviceSlice<f32>,
    acc: DeviceSlice<f32>,
}

impl BatchSplit {
    /// Partials for `rows` rows of `heads` heads cut into `splits` pieces.
    ///
    /// # Errors
    ///
    /// `Shape` for zero heads or rows, rows past [`MAX_BATCH_ROWS`], or
    /// splits outside `1..=MAX_SPLITS`; as the allocations.
    pub fn new(
        ctx: &Context,
        rows: usize,
        heads: usize,
        splits: u32,
    ) -> Result<BatchSplit, Refusal> {
        if heads == 0 || splits == 0 || splits > MAX_SPLITS || rows == 0 || rows > MAX_BATCH_ROWS {
            return Err(shape(
                "batch split",
                format!("{rows} rows, {heads} heads, {splits} splits"),
            ));
        }
        let pieces = rows * heads * splits as usize;
        u32_of(pieces * HEAD_DIM)?;
        Ok(BatchSplit {
            heads: u32_of(heads)?,
            splits,
            rows: u32_of(rows)?,
            m: DeviceSlice::zeroed(ctx, pieces)?,
            l: DeviceSlice::zeroed(ctx, pieces)?,
            acc: DeviceSlice::zeroed(ctx, pieces * HEAD_DIM)?,
        })
    }

    /// Splits a head.
    #[must_use]
    pub const fn splits(&self) -> u32 {
        self.splits
    }

    pub(super) const fn piece_ts(&self) -> u32 {
        self.heads * self.splits
    }

    /// Heads, rows and the `m`, `l` and `acc` buffers (for Phase 10's
    /// stage one, which writes the same partials).
    pub(super) const fn buffers(
        &self,
    ) -> (
        u32,
        u32,
        &DeviceSlice<f32>,
        &DeviceSlice<f32>,
        &DeviceSlice<f32>,
    ) {
        (self.heads, self.rows, &self.m, &self.l, &self.acc)
    }
}

/// First-stage argmax parts for up to [`MAX_BATCH_ROWS`] rows of a head of
/// `rows` rows (each row's `8 * blocks` parts at its token stride).
#[derive(Debug)]
pub struct BatchParts {
    blocks: u32,
    tokens: u32,
    val: DeviceSlice<f32>,
    idx: DeviceSlice<u32>,
}

impl BatchParts {
    /// Parts for `tokens` rows over a head (or a folded head) of `rows`
    /// rows, `rows_per_block` matrix rows a block and step.
    ///
    /// # Errors
    ///
    /// `Shape` for no rows or tokens, tokens past [`MAX_BATCH_ROWS`]; as
    /// the allocations.
    pub fn new(
        ctx: &Context,
        rows: usize,
        rows_per_block: usize,
        tokens: usize,
    ) -> Result<BatchParts, Refusal> {
        if rows == 0 || tokens == 0 || tokens > MAX_BATCH_ROWS || rows_per_block == 0 {
            return Err(shape(
                "batch parts",
                format!("{rows} rows, {tokens} tokens"),
            ));
        }
        let blocks = u32_of(rows.div_ceil(rows_per_block))?.min(HEAD_BLOCKS);
        let n = blocks as usize * 8 * tokens;
        Ok(BatchParts {
            blocks,
            tokens: u32_of(tokens)?,
            val: DeviceSlice::zeroed(ctx, n)?,
            idx: DeviceSlice::zeroed(ctx, n)?,
        })
    }

    /// Parts per token.
    #[must_use]
    pub const fn per_token(&self) -> u32 {
        self.blocks * 8
    }

    /// Blocks of the head launches these parts are for.
    #[must_use]
    pub const fn blocks(&self) -> u32 {
        self.blocks
    }

    /// Tokens the parts hold.
    #[must_use]
    pub const fn tokens(&self) -> u32 {
        self.tokens
    }

    /// The parts' values and rows.
    #[must_use]
    pub const fn slices(&self) -> (&DeviceSlice<f32>, &DeviceSlice<u32>) {
        (&self.val, &self.idx)
    }
}

/// Where the target's four taps of a batch of tokens sit: three rows of
/// each token's residual arena (`arena[t a_ts + rows[i] ..]`) and its
/// final normed hidden row (`hid[t hid_ts + hid_off ..]`).
#[derive(Clone, Copy, Debug)]
pub struct TapSource<'a> {
    /// The arenas (token `t` at `t * a_ts`).
    pub arena: &'a DeviceSlice<f32>,
    /// A token's arena floats.
    pub a_ts: usize,
    /// The three tapped rows' offsets in a token's arena (floats).
    pub rows: [usize; 3],
    /// The final hidden rows.
    pub hid: &'a DeviceSlice<f32>,
    /// A token's hidden floats.
    pub hid_ts: usize,
    /// The first token's hidden row (floats into `hid`).
    pub hid_off: usize,
}

impl TapSource<'_> {
    /// The same taps from token `t` on.
    #[must_use]
    pub const fn from_token(self, t: usize) -> Self {
        TapSource {
            rows: [
                self.rows[0] + t * self.a_ts,
                self.rows[1] + t * self.a_ts,
                self.rows[2] + t * self.a_ts,
            ],
            hid_off: self.hid_off + t * self.hid_ts,
            ..self
        }
    }
}

/// What a prefill hands each batched step's taps to: the stream, the taps,
/// the step's first position and its token count.
pub type TapStep<'a> = dyn FnMut(&Stream, TapSource<'_>, usize, usize) -> Result<(), Refusal> + 'a;

/// The loaded Phase 7 module and its functions.
#[derive(Debug)]
pub struct Inkling2P7Kernels {
    module: Module,
    f: Vec<Function>,
}

impl Inkling2P7Kernels {
    /// Check the module's `.entry` lists against [`P7_ENTRIES`], load it
    /// into `ctx` and bind every function with its parameter kinds.
    ///
    /// # Errors
    ///
    /// `Shape` when the text's entries differ; as [`Context::load_approved`]
    /// and [`Module::function_typed`].
    pub fn load(ctx: &Context) -> Result<Inkling2P7Kernels, Refusal> {
        let declared = parse_entries(INKLING2_P7_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = P7_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("ptx", "the .entry lists differ from P7_ENTRIES"));
        }
        let module = ctx.load_approved(&INKLING2_P7_PTX)?;
        let f = P7_ENTRIES
            .iter()
            .map(|e| module.function_typed(e.name, e.params.to_vec()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Inkling2P7Kernels { module, f })
    }

    /// The loaded module.
    #[must_use]
    pub const fn module(&self) -> &Module {
        &self.module
    }

    /// The functions, in [`P7_ENTRIES`] order.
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

    /// `y[t y_ts + yoff + r] = sum_c W[r][c] x[t x_ts + xoff + c] (+
    /// bias[r])` for `t < n` over a GGML `Q8_0` matrix.
    ///
    /// # Errors
    ///
    /// `Shape` for `n` outside `1..=8`, `k` not a multiple of 32, `x_ts` not
    /// or `xoff` a multiple of 4, operands past their buffers, a bias of another
    /// length or `y` aliasing `x`; otherwise as a launch.
    pub fn ggml_gemvb(
        &self,
        stream: &Stream,
        w: &GgmlQ8Matrix,
        (x, x_ts, xoff): (&DeviceSlice<f32>, usize, usize),
        (y, y_ts, yoff): (&DeviceSlice<f32>, usize, usize),
        bias: Option<&DeviceSlice<f32>>,
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "ggml_gemvb";
        rows_ok(k, n)?;
        let (rows, kk) = (w.rows as usize, w.k as usize);
        if kk == 0
            || !kk.is_multiple_of(32)
            || !x_ts.is_multiple_of(4)
            || !xoff.is_multiple_of(4)
            || rows == 0
        {
            return Err(shape(k, format!("{rows} x {kk}, x stride {x_ts}")));
        }
        need(k, "x", fits(x.len(), n, x_ts, xoff, kk))?;
        need(k, "y", fits(y.len(), n, y_ts, yoff, rows))?;
        if y.is_same(x) {
            return Err(shape(k, "y aliases x"));
        }
        if let Some(b) = bias
            && b.len() != rows
        {
            return Err(shape(k, "a bias of another length"));
        }
        let args = [
            w.qs.arg(),
            w.d.arg(),
            x.arg(),
            y.arg(),
            bias.unwrap_or(y).arg(),
            Arg::U32(w.rows),
            Arg::U32(w.k),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(x_ts)?),
            Arg::U32(u32_of(y_ts)?),
            Arg::U32(u32_of(yoff)?),
            Arg::U32(u32::from(bias.is_some())),
            Arg::U32(u32_of(xoff)?),
        ];
        self.go(
            GEMVB,
            stream,
            dims([w.rows.div_ceil(16), 1, 1], BLOCK_THREADS),
            &args,
        )
    }

    /// The drafter's `nmix` mixes of `taps` for tokens `t < n`, each RMS
    /// normed: `out[j out_ms + t out_ts ..+ h]`, mix `j`'s four weights at
    /// `mixw[4 j ..]` and its norm at `norms[j h ..]`.
    ///
    /// # Errors
    ///
    /// `Shape` for operands past their buffers or `out` aliasing a tap;
    /// otherwise as a launch.
    pub fn mix_rms(
        &self,
        stream: &Stream,
        taps: TapSource<'_>,
        (mixw, norms): (&DeviceSlice<f32>, &DeviceSlice<f32>),
        (out, out_ts, out_ms): (&DeviceSlice<f32>, usize, usize),
        (h, n, nmix): (usize, usize, usize),
        eps: f32,
    ) -> Result<(), Refusal> {
        let k = "mix_rms";
        if h == 0 || n == 0 || nmix == 0 {
            return Err(shape(k, "an empty mix"));
        }
        for r in taps.rows {
            need(k, "a tap row", fits(taps.arena.len(), n, taps.a_ts, r, h))?;
        }
        need(
            k,
            "hid",
            fits(taps.hid.len(), n, taps.hid_ts, taps.hid_off, h),
        )?;
        need(k, "mixw", mixw.len() >= 4 * nmix)?;
        need(k, "norms", norms.len() >= h * nmix)?;
        need(
            k,
            "out",
            fits(out.len(), nmix, out_ms, 0, (n - 1) * out_ts + h),
        )?;
        if out.is_same(taps.arena) || out.is_same(taps.hid) {
            return Err(shape(k, "out aliases a tap"));
        }
        let args = [
            taps.arena.arg(),
            taps.hid.arg(),
            mixw.arg(),
            norms.arg(),
            out.arg(),
            Arg::U32(u32_of(taps.a_ts)?),
            Arg::U32(u32_of(taps.rows[0])?),
            Arg::U32(u32_of(taps.rows[1])?),
            Arg::U32(u32_of(taps.rows[2])?),
            Arg::U32(u32_of(taps.hid_ts)?),
            Arg::U32(u32_of(taps.hid_off)?),
            Arg::U32(u32_of(out_ts)?),
            Arg::U32(u32_of(out_ms)?),
            Arg::U32(u32_of(h)?),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(nmix)?),
            Arg::F32(eps),
        ];
        self.go(
            MIX,
            stream,
            dims([u32_of(n)?, u32_of(nmix)?, 1], BLOCK_THREADS),
            &args,
        )
    }

    /// In place, for rows `t < n` of `heads` heads (row `t` at `t x_ts`):
    /// the per-head RMS norm with `w` (128), then `NeoX` `RoPE` at position
    /// `cursor[0] + off + t`.
    ///
    /// # Errors
    ///
    /// `Shape` for a weight of another length or rows past `x`; otherwise as
    /// a launch.
    pub fn qk_norm_rope(
        &self,
        stream: &Stream,
        (x, x_ts): (&DeviceSlice<f32>, usize),
        w: &DeviceSlice<f32>,
        rope: &RopePairs,
        (cursor, off): (&DecodeCursor, usize),
        (heads, n): (usize, usize),
        eps: f32,
    ) -> Result<(), Refusal> {
        let k = "qk_norm_rope";
        if w.len() != HEAD_DIM || heads == 0 || n == 0 {
            return Err(shape(k, format!("weight {}, {heads} heads", w.len())));
        }
        need(k, "x", fits(x.len(), n, x_ts, 0, heads * HEAD_DIM))?;
        let args = [
            x.arg(),
            w.arg(),
            rope.lo.arg(),
            rope.hi.arg(),
            cursor.words().arg(),
            Arg::U32(u32_of(off)?),
            Arg::U32(u32_of(heads)?),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(x_ts)?),
            Arg::U32(rope.hi_len),
            Arg::F32(eps),
        ];
        self.go(
            ROPE,
            stream,
            dims([u32_of(heads)?, u32_of(n)?, 1], 128),
            &args,
        )
    }

    /// `out = bf16(x) + y` element by element.
    ///
    /// # Errors
    ///
    /// `Shape` for lengths that differ; otherwise as a launch.
    pub fn bf16_residual(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        y: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let k = "bf16_residual";
        if x.len() != out.len() || y.len() != out.len() || out.is_empty() {
            return Err(shape(k, "lengths differ"));
        }
        let n = u32_of(out.len())?;
        let args = [x.arg(), y.arg(), out.arg(), Arg::U32(n)];
        self.go(
            RESID,
            stream,
            dims([n.div_ceil(BLOCK_THREADS), 1, 1], BLOCK_THREADS),
            &args,
        )
    }

    /// Phase 5's split-K cursor attention (stage one) for rows `t < n`:
    /// row `t`'s query at `q[t q_ts ..]` (`[heads, 128]`), its relative
    /// table at `rel[t rel_ts ..]`, at sequence length `cursor[1] + t
    /// zstep` (zstep 1: a batch's causal rows; 0: one length for all).
    ///
    /// # Errors
    ///
    /// `Shape` for a cache of another KV width, a window past its capacity,
    /// a split of other heads, or operands past their buffers; otherwise as
    /// a launch.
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
        let k = "attn_tok";
        rows_ok(k, n)?;
        let (kvh, cap) = cache.dims();
        if s.kv_heads != kvh as usize
            || s.capacity != cap as usize
            || s.heads == 0
            || !s.heads.is_multiple_of(s.kv_heads)
            || s.window > s.capacity
            || split.heads as usize != s.heads
            || n > split.rows as usize
            || zstep > 1
        {
            return Err(shape(k, "a cache, window or split of another shape"));
        }
        need(k, "q", fits(q.len(), n, q_ts, 0, s.heads * HEAD_DIM))?;
        need(
            k,
            "rel",
            fits(rel.len(), n, rel_ts, 0, s.heads * s.distances),
        )?;
        let pts = split.piece_ts();
        let tail = [
            Arg::U32(u32_of(s.heads)?),
            Arg::U32(u32_of(s.heads / s.kv_heads)?),
            Arg::U32(cap),
            Arg::U32(u32_of(s.distances)?),
            Arg::U32(u32_of(s.window)?),
            Arg::U32(split.splits),
            Arg::F32(s.scale),
            Arg::U32(u32_of(q_ts)?),
            Arg::U32(u32_of(rel_ts)?),
            Arg::U32(pts),
            Arg::U32(pts),
            Arg::U32(pts * HEAD_DIM as u32),
            Arg::U32(zstep),
        ];
        // The token innermost (a head and split's rows side by side).
        let grid = dims([u32_of(n)?, split.splits, u32_of(s.heads)?], BLOCK_THREADS);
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
                    split.m.arg(),
                    split.l.arg(),
                    split.acc.arg(),
                    cursor.words().arg(),
                ];
                args.extend(tail);
                self.go(ATTN8, stream, grid, &args)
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
                    split.m.arg(),
                    split.l.arg(),
                    split.acc.arg(),
                    cursor.words().arg(),
                ];
                args.extend(tail);
                self.go(ATTN4, stream, grid, &args)
            }
        }
    }

    /// Phase 3's split-K merge for rows `t < n`: `out[t out_ts ..]` from
    /// row `t`'s partials and the sink at `sink[t sink_ts ..]` (stride 0:
    /// one sink for every row).
    ///
    /// # Errors
    ///
    /// `Shape` for operands past their buffers; otherwise as a launch.
    pub fn merge_tok(
        &self,
        stream: &Stream,
        split: &BatchSplit,
        (sink, sink_ts): (&DeviceSlice<f32>, usize),
        (out, out_ts): (&DeviceSlice<f32>, usize),
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "merge_tok";
        rows_ok(k, n)?;
        let heads = split.heads as usize;
        need(k, "rows", n <= split.rows as usize)?;
        need(k, "sink", fits(sink.len(), n, sink_ts, 0, heads))?;
        need(k, "out", fits(out.len(), n, out_ts, 0, heads * HEAD_DIM))?;
        let pts = split.piece_ts();
        let args = [
            split.m.arg(),
            split.l.arg(),
            split.acc.arg(),
            sink.arg(),
            out.arg(),
            Arg::U32(split.heads),
            Arg::U32(split.splits),
            Arg::U32(pts),
            Arg::U32(pts),
            Arg::U32(pts * HEAD_DIM as u32),
            Arg::U32(u32_of(sink_ts)?),
            Arg::U32(u32_of(out_ts)?),
        ];
        self.go(
            MERGE,
            stream,
            dims([split.heads, 1, u32_of(n)?], 128),
            &args,
        )
    }

    /// The head for rows `t < n` of `x` (row `t` at `t x_ts`): `logits[t
    /// l_ts + r]` (soft-capped by `cap`, 0 is off), each the decode head's
    /// value, and each row's first argmax stage in `parts`. One launch a
    /// pass of four rows (their `x` staged in shared memory).
    ///
    /// # Errors
    ///
    /// `Shape` for operands past their buffers, parts of another head or
    /// too few tokens; otherwise as a launch.
    pub fn head_b(
        &self,
        stream: &Stream,
        head: ProjRef<'_>,
        (x, x_ts): (&DeviceSlice<f32>, usize),
        (logits, l_ts): (&DeviceSlice<f32>, usize),
        parts: &BatchParts,
        n: usize,
        cap: f32,
    ) -> Result<(), Refusal> {
        let k = "head_b";
        rows_ok(k, n)?;
        let (rows, kk) = head.dims();
        let (rows_u, kk_u) = (rows as usize, kk as usize);
        let unit = if matches!(head, ProjRef::Q8(_)) {
            64
        } else {
            8
        };
        if kk_u == 0 || kk_u > HEAD_K_MAX || !kk_u.is_multiple_of(unit) || !x_ts.is_multiple_of(4) {
            return Err(shape(k, format!("k {kk_u}, x stride {x_ts}")));
        }
        need(k, "x", fits(x.len(), n, x_ts, 0, kk_u))?;
        need(k, "logits", fits(logits.len(), n, l_ts, 0, rows_u))?;
        if n > parts.tokens as usize || parts.blocks != (rows.div_ceil(8)).min(HEAD_BLOCKS) {
            return Err(shape(k, "parts of another head"));
        }
        if logits.is_same(x) {
            return Err(shape(k, "logits alias x"));
        }
        let grid = dims([parts.blocks, 1, 1], BLOCK_THREADS);
        for t0 in (0..n).step_by(HEAD_PASS) {
            let tail = [
                x.arg(),
                logits.arg(),
                parts.val.arg(),
                parts.idx.arg(),
                Arg::U32(rows),
                Arg::U32(kk),
                Arg::U32(u32_of((n - t0).min(HEAD_PASS))?),
                Arg::U32(u32_of(x_ts)?),
                Arg::U32(u32_of(l_ts)?),
                Arg::U32(parts.per_token()),
                Arg::U32(u32_of(t0)?),
                Arg::F32(cap),
            ];
            match head {
                ProjRef::Q8(m) => {
                    let mut args = vec![m.q.arg(), m.scales.arg(), m.biases.arg()];
                    args.extend(tail);
                    self.go(HEAD_Q8, stream, grid, &args)?;
                }
                ProjRef::Bf16(m) => {
                    let mut args = vec![m.bits.arg()];
                    args.extend(tail);
                    self.go(HEAD_BF16, stream, grid, &args)?;
                }
            }
        }
        Ok(())
    }

    /// The second argmax stage over token 0's `parts`, its result at
    /// `best_id[at]` and `best_logit[at]`.
    ///
    /// # Errors
    ///
    /// `Shape` for `at` past the results; otherwise as a launch.
    pub fn argmax_at(
        &self,
        stream: &Stream,
        parts: &BatchParts,
        (best_id, best_logit): (&DeviceSlice<u32>, &DeviceSlice<f32>),
        at: usize,
    ) -> Result<(), Refusal> {
        let k = "argmax_at";
        need(k, "best", at < best_id.len() && at < best_logit.len())?;
        let args = [
            parts.val.arg(),
            parts.idx.arg(),
            best_id.arg(),
            best_logit.arg(),
            Arg::U32(parts.per_token()),
            Arg::U32(u32_of(at)?),
        ];
        self.go(ARGMAX_AT, stream, dims([1, 1, 1], BLOCK_THREADS), &args)
    }

    /// The selector's joint input for step `at`: `out = (state,
    /// w1[toks[at]], xn[xn_off ..+ width], feat[feat_off ..+ width])`.
    ///
    /// # Errors
    ///
    /// `Shape` for operands of other lengths; otherwise as a launch.
    pub fn markov_prep(
        &self,
        stream: &Stream,
        (state, w1): (&DeviceSlice<f32>, &GgmlQ8Matrix),
        (toks, at): (&DeviceSlice<u32>, usize),
        (xn, xn_off): (&DeviceSlice<f32>, usize),
        (feat, feat_off): (&DeviceSlice<f32>, usize),
        out: &DeviceSlice<f32>,
        width: usize,
    ) -> Result<(), Refusal> {
        let k = "markov_prep";
        let (vocab, rank) = (w1.rows as usize, w1.k as usize);
        if state.len() != rank || out.len() != 2 * (rank + width) || !rank.is_multiple_of(32) {
            return Err(shape(k, "a state or output of another length"));
        }
        need(k, "toks", at < toks.len())?;
        need(k, "xn", fits(xn.len(), 1, 0, xn_off, width))?;
        need(k, "feat", fits(feat.len(), 1, 0, feat_off, width))?;
        let args = [
            state.arg(),
            w1.qs.arg(),
            w1.d.arg(),
            toks.arg(),
            xn.arg(),
            feat.arg(),
            out.arg(),
            Arg::U32(u32_of(at)?),
            Arg::U32(u32_of(xn_off)?),
            Arg::U32(u32_of(feat_off)?),
            Arg::U32(u32_of(rank)?),
            Arg::U32(u32_of(width)?),
            Arg::U32(u32_of(vocab)?),
        ];
        self.go(MK_PREP, stream, dims([1, 1, 1], BLOCK_THREADS), &args)
    }

    /// The selector's recurrent gates: `state` and `latent` from `gates`
    /// (`3 rank`).
    ///
    /// # Errors
    ///
    /// `Shape` for lengths that disagree; otherwise as a launch.
    pub fn markov_gate(
        &self,
        stream: &Stream,
        gates: &DeviceSlice<f32>,
        state: &DeviceSlice<f32>,
        latent: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let k = "markov_gate";
        let rank = state.len();
        if rank == 0 || latent.len() != rank || gates.len() != 3 * rank {
            return Err(shape(k, "lengths disagree"));
        }
        let r = u32_of(rank)?;
        let args = [gates.arg(), state.arg(), latent.arg(), Arg::U32(r)];
        self.go(
            MK_GATE,
            stream,
            dims([r.div_ceil(BLOCK_THREADS), 1, 1], BLOCK_THREADS),
            &args,
        )
    }

    /// The selector's corrected scores `base[base_off + r] + bias[r] + w2[r]
    /// latent` and their first argmax stage into token 0's `parts`.
    ///
    /// # Errors
    ///
    /// `Shape` for a folded head not 256 wide, operands of other lengths or
    /// parts of another head; otherwise as a launch.
    pub fn markov_head(
        &self,
        stream: &Stream,
        (w2, bias): (&GgmlQ8Matrix, &DeviceSlice<f32>),
        (base, base_off): (&DeviceSlice<f32>, usize),
        latent: &DeviceSlice<f32>,
        parts: &BatchParts,
    ) -> Result<(), Refusal> {
        let k = "markov_head";
        let rows = w2.rows as usize;
        if w2.k != 256 || latent.len() != 256 || bias.len() != rows {
            return Err(shape(k, "a folded head of another shape"));
        }
        need(k, "base", fits(base.len(), 1, 0, base_off, rows))?;
        if parts.blocks != u32_of(rows.div_ceil(16))?.min(HEAD_BLOCKS) {
            return Err(shape(k, "parts of another head"));
        }
        let args = [
            w2.qs.arg(),
            w2.d.arg(),
            bias.arg(),
            base.arg(),
            latent.arg(),
            parts.val.arg(),
            parts.idx.arg(),
            Arg::U32(w2.rows),
            Arg::U32(u32_of(base_off)?),
        ];
        self.go(
            MK_HEAD,
            stream,
            dims([parts.blocks, 1, 1], BLOCK_THREADS),
            &args,
        )
    }

    /// Phase 6's `gemv3` for rows `t < n` of `x` (row `t` at `t x_ts`, each
    /// segment's input at its offset in the row): `y[t y_ts + yoff + r]`, bit
    /// for bit the decode GEMV of that row.
    ///
    /// # Errors
    ///
    /// `Shape` for `n` outside `1..=8`, segments out of order, operands past
    /// their buffers or `y` aliasing `x`; otherwise as a launch.
    #[allow(
        clippy::too_many_arguments,
        reason = "the decode GEMV's operands and the batch's"
    )]
    pub fn gemv3b(
        &self,
        stream: &Stream,
        m: ProjRef<'_>,
        (x, x_ts): (&DeviceSlice<f32>, usize),
        seg: Segments,
        (y, y_ts, yoff): (&DeviceSlice<f32>, usize, usize),
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "gemv3b";
        rows_ok(k, n)?;
        let (rows, cols) = m.dims();
        let (rows_u, cols_u) = (rows as usize, cols as usize);
        let ends = [seg.ends[0].min(rows_u), seg.ends[1].min(rows_u)];
        if ends[0] > ends[1] {
            return Err(shape(k, "segments out of order"));
        }
        // A warp's two rows share one segment.
        if ends.iter().any(|e| e % 2 == 1) {
            return Err(shape(k, "a segment ending at an odd row"));
        }
        let spans = [(0, ends[0]), (ends[0], ends[1]), (ends[1], rows_u)];
        for ((lo, hi), off) in spans.iter().zip(seg.offsets) {
            if hi > lo {
                need(k, "x", fits(x.len(), n, x_ts, off, cols_u))?;
            }
        }
        need(k, "y", fits(y.len(), n, y_ts, yoff, rows_u))?;
        if x.is_same(y) {
            return Err(shape(k, "y aliases x"));
        }
        let mut args = match m {
            ProjRef::Q8(q) => vec![q.q.arg(), q.scales.arg(), q.biases.arg()],
            ProjRef::Bf16(b) => vec![b.bits.arg()],
        };
        args.extend([
            x.arg(),
            y.arg(),
            Arg::U32(rows),
            Arg::U32(cols),
            Arg::U32(u32_of(ends[0])?),
            Arg::U32(u32_of(ends[1])?),
            Arg::U32(u32_of(seg.offsets[0])?),
            Arg::U32(u32_of(seg.offsets[1])?),
            Arg::U32(u32_of(seg.offsets[2])?),
            Arg::U32(u32_of(yoff)?),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(x_ts)?),
            Arg::U32(u32_of(y_ts)?),
        ]);
        let f = match m {
            ProjRef::Q8(_) => G3B_Q8,
            ProjRef::Bf16(_) => G3B_BF16,
        };
        self.go(
            f,
            stream,
            dims([rows.div_ceil(16), 1, 1], BLOCK_THREADS),
            &args,
        )
    }

    /// Phase 6's `moe_w13_situ` for a batch's routes grouped by expert
    /// (`offs` and `list` as Phase 6's prefill `bucket` writes them, at most
    /// eight entries an expert): `act[i ffn + r]` for entry `i` (token `i /
    /// top_k`'s x at `x + token x_ts`), bit for bit the decode step's.
    ///
    /// # Errors
    ///
    /// `Shape` for a bank of odd rows, operands past their buffers or `act`
    /// aliasing `x`; otherwise as a launch.
    #[allow(
        clippy::too_many_arguments,
        reason = "the decode kernel's operands and the batch's"
    )]
    pub fn moe_w13_g(
        &self,
        stream: &Stream,
        bank: &LowBitBank6,
        (offs, list): (&DeviceSlice<u32>, &DeviceSlice<u32>),
        (x, x_ts): (&DeviceSlice<f32>, usize),
        act: &DeviceSlice<f32>,
        (top_k, n): (usize, usize),
        (gate_cap, up_cap): (f32, f32),
    ) -> Result<(), Refusal> {
        let k = "moe_w13_g";
        rows_ok(k, n)?;
        let (experts, rows, kk) = bank.dims();
        if !rows.is_multiple_of(2)
            || top_k == 0
            || top_k > experts as usize
            || experts as usize > PICK_EXPERTS
        {
            return Err(shape(
                k,
                "a w13 bank of odd rows, a top_k past its experts or experts past 256",
            ));
        }
        let ffn = rows / 2;
        need(k, "offs", offs.len() > experts as usize)?;
        need(k, "list", list.len() >= n * top_k)?;
        need(k, "x", fits(x.len(), n, x_ts, 0, kk as usize))?;
        need(k, "act", act.len() >= n * top_k * ffn as usize)?;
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
            Arg::U32(ffn),
            Arg::U32(kk),
            Arg::U32(u32_of(top_k)?),
            Arg::U32(u32_of(x_ts)?),
            Arg::F32(gate_cap),
            Arg::F32(up_cap),
        ];
        let f = match bank.bits() {
            LowBits::Q3 => W13_Q3,
            LowBits::Q2 => W13_Q2,
        };
        let _ = MOE_GROUP_MAX;
        // A block for each expert that can have an entry (at most one a route).
        let groups = experts.min(u32_of(n * top_k)?);
        self.go(
            f,
            stream,
            dims([ffn.div_ceil(8), groups, 1], BLOCK_THREADS),
            &args,
        )
    }

    /// Phase 6's `moe_q*_w2_part` for a batch's routes grouped by expert:
    /// `partial[i hidden + c]`, entry `i`'s weighted down row, bit for bit
    /// the decode step's partial of that route.
    ///
    /// # Errors
    ///
    /// `Shape` for operands past their buffers or `partial` aliasing an
    /// operand; otherwise as a launch.
    pub fn moe_w2_g(
        &self,
        stream: &Stream,
        bank: &LowBitBank6,
        (offs, list): (&DeviceSlice<u32>, &DeviceSlice<u32>),
        (weights, act): (&DeviceSlice<f32>, &DeviceSlice<f32>),
        partial: &DeviceSlice<f32>,
        entries: usize,
    ) -> Result<(), Refusal> {
        let k = "moe_w2_g";
        let (experts, rows, kk) = bank.dims();
        if entries == 0
            || entries > MAX_BATCH_ROWS * experts as usize
            || experts as usize > PICK_EXPERTS
        {
            return Err(shape(k, format!("{entries} entries of {experts} experts")));
        }
        need(k, "offs", offs.len() > experts as usize)?;
        need(k, "list", list.len() >= entries)?;
        need(k, "weights", weights.len() >= entries)?;
        need(k, "act", act.len() >= entries * kk as usize)?;
        need(k, "partial", partial.len() >= entries * rows as usize)?;
        if [weights, act].iter().any(|b| b.is_same(partial)) {
            return Err(shape(k, "partial aliases an operand"));
        }
        let (qw, sb) = bank.device_words();
        let args = [
            qw.arg(),
            sb.arg(),
            offs.arg(),
            list.arg(),
            weights.arg(),
            act.arg(),
            partial.arg(),
            Arg::U32(experts),
            Arg::U32(rows),
            Arg::U32(kk),
        ];
        let f = match bank.bits() {
            LowBits::Q3 => W2_Q3,
            LowBits::Q2 => W2_Q2,
        };
        let groups = experts.min(u32_of(entries)?);
        self.go(
            f,
            stream,
            dims([rows.div_ceil(32), groups, 1], BLOCK_THREADS),
            &args,
        )
    }

    /// Phase 6's `attn_merge_gate` for rows `t < n`: each row's partials,
    /// its sink at `sink[t heads ..]` and gate at `gate[t gate_ts + gate_off
    /// ..]`, into `out[t heads 128 ..]`.
    ///
    /// # Errors
    ///
    /// `Shape` for operands past their buffers or `out` aliasing an input;
    /// otherwise as a launch.
    pub fn merge_gate_tok(
        &self,
        stream: &Stream,
        split: &BatchSplit,
        sink: &DeviceSlice<f32>,
        (gate, gate_ts, gate_off): (&DeviceSlice<f32>, usize, usize),
        out: &DeviceSlice<f32>,
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "merge_gate_tok";
        rows_ok(k, n)?;
        let heads = split.heads as usize;
        need(k, "rows", n <= split.rows as usize)?;
        need(k, "sink", fits(sink.len(), n, heads, 0, heads))?;
        need(
            k,
            "gate",
            fits(gate.len(), n, gate_ts, gate_off, heads * HEAD_DIM),
        )?;
        need(
            k,
            "out",
            fits(out.len(), n, heads * HEAD_DIM, 0, heads * HEAD_DIM),
        )?;
        if out.is_same(gate) || out.is_same(sink) {
            return Err(shape(k, "out aliases an input"));
        }
        let pts = split.piece_ts();
        let args = [
            split.m.arg(),
            split.l.arg(),
            split.acc.arg(),
            sink.arg(),
            gate.arg(),
            out.arg(),
            Arg::U32(split.heads),
            Arg::U32(split.splits),
            Arg::U32(u32_of(gate_off)?),
            Arg::U32(pts),
            Arg::U32(pts),
            Arg::U32(pts * HEAD_DIM as u32),
            Arg::U32(split.heads),
            Arg::U32(u32_of(gate_ts)?),
            Arg::U32(split.heads * HEAD_DIM as u32),
        ];
        self.go(
            MERGE_GATE,
            stream,
            dims([split.heads, 1, u32_of(n)?], 128),
            &args,
        )
    }

    /// Phase 6's final argmax for rows `t < n` of `parts`: row `t`'s choice
    /// at `best_id[t]` and `best_logit[t]`.
    ///
    /// # Errors
    ///
    /// `Shape` for results shorter than the rows; otherwise as a launch.
    pub fn argmax_tok(
        &self,
        stream: &Stream,
        parts: &BatchParts,
        (best_id, best_logit): (&DeviceSlice<u32>, &DeviceSlice<f32>),
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "argmax_tok";
        rows_ok(k, n)?;
        need(k, "rows", n <= parts.tokens as usize)?;
        need(k, "best", best_id.len() >= n && best_logit.len() >= n)?;
        let pt = parts.per_token();
        let args = [
            parts.val.arg(),
            parts.idx.arg(),
            best_id.arg(),
            best_logit.arg(),
            Arg::U32(pt),
            Arg::U32(pt),
            Arg::U32(pt),
            Arg::U32(1),
            Arg::U32(1),
        ];
        self.go(
            ARGMAX_TOK,
            stream,
            dims([1, 1, u32_of(n)?], BLOCK_THREADS),
            &args,
        )
    }

    /// A short convolution's history before a batch moves it: `hist` rows
    /// `[taps - 1 + n, width]`, the state's rows then the batch's raw rows
    /// `src[t src_ts + src_off ..]`.
    ///
    /// # Errors
    ///
    /// `Shape` for a state or history of another length or rows past
    /// `src`; otherwise as a launch.
    pub fn conv_record(
        &self,
        stream: &Stream,
        (src, src_ts, src_off): (&DeviceSlice<f32>, usize, usize),
        (state, hist): (&DeviceSlice<f32>, &DeviceSlice<f32>),
        (width, taps, n): (usize, usize, usize),
    ) -> Result<(), Refusal> {
        let k = "conv_record";
        rows_ok(k, n)?;
        if taps < 2 || width == 0 || state.len() != (taps - 1) * width {
            return Err(shape(k, "a state of another length"));
        }
        need(k, "hist", hist.len() >= (taps - 1 + n) * width)?;
        need(k, "src", fits(src.len(), n, src_ts, src_off, width))?;
        if hist.is_same(src) || hist.is_same(state) {
            return Err(shape(k, "hist aliases an input"));
        }
        let w = u32_of(width)?;
        let args = [
            src.arg(),
            state.arg(),
            hist.arg(),
            Arg::U32(w),
            Arg::U32(u32_of(src_ts)?),
            Arg::U32(u32_of(src_off)?),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(taps)?),
        ];
        self.go(
            CONV_RECORD,
            stream,
            dims([w.div_ceil(BLOCK_THREADS), 1, 1], BLOCK_THREADS),
            &args,
        )
    }

    /// Four short convolutions' states as `accepted[0]` tokens of their
    /// recorded batches leave them (at most `nmax`): `state_j` row `i` =
    /// `hist_j` row `m + i`.
    ///
    /// # Errors
    ///
    /// `Shape` for a pair of other lengths; otherwise as a launch.
    pub fn conv_commit4(
        &self,
        stream: &Stream,
        pairs: [(&DeviceSlice<f32>, &DeviceSlice<f32>, usize); 4],
        (taps, nmax): (usize, usize),
        accepted: &DeviceSlice<u32>,
    ) -> Result<(), Refusal> {
        let k = "conv_commit4";
        rows_ok(k, nmax)?;
        if taps < 2 || accepted.is_empty() {
            return Err(shape(k, "no taps or no accepted count"));
        }
        let mut args = Vec::with_capacity(15);
        let mut widest = 0_u32;
        for (hist, state, width) in pairs {
            if width == 0
                || state.len() != (taps - 1) * width
                || hist.len() < (taps - 1 + nmax) * width
                || hist.is_same(state)
            {
                return Err(shape(k, "a history and state of other lengths"));
            }
            let w = u32_of(width)?;
            widest = widest.max(w);
            args.extend([hist.arg(), state.arg(), Arg::U32(w)]);
        }
        args.extend([
            Arg::U32(u32_of(taps)?),
            Arg::U32(u32_of(nmax)?),
            accepted.arg(),
        ]);
        self.go(
            CONV_COMMIT,
            stream,
            dims([widest.div_ceil(BLOCK_THREADS), 4, 1], BLOCK_THREADS),
            &args,
        )
    }
}
