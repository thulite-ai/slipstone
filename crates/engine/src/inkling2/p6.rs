//! Inkling2's Phase 6 kernels ([`INKLING2_P6_PTX`], a fifth module, so the
//! Phase 2 to 5 modules stay exactly as reviewed) and their typed,
//! length-checked launch wrappers ([`Inkling2P6Kernels`]): the decode
//! step's high-bandwidth GEMVs and the fused kernels that cut its launches
//! from about sixty a layer visit to about fifteen.
//!
//! | kernel | operation |
//! |---|---|
//! | `q8_gemv3_f32`, `bf16_gemv3_f32` | `y = W x` over `q8_0` or BF16, one warp a row, 128-bit loads, a shuffle-only reduction; rows in up to three segments, each with its own input (several projections stacked into one launch) |
//! | `q8_gemv_conv_res_f32`, `bf16_gemv_conv_res_f32` | the output projection, its short convolution and the residual, into an arena row |
//! | `moe_q3_w13_situ_f32`, `moe_q2_w13_situ_f32` | the routed experts' gate and up rows and their activation, in one launch (the next step's weights loaded before each step's math) |
//! | `moe_q3_w2_part_f32`, `moe_q2_w2_part_f32` | each route's weighted down rows, one warp a channel and route |
//! | `moe_w2_sum_conv_res_f32` | the routes summed, the short convolution and the residual, into an arena row |
//! | `lowbit_relayout_u32` | Phase 5's low-bit words into Phase 6's layout, in place |
//! | `input_stage_f32` | a layer input: the residual mix (or the partial row) and the RMS norm, one block a row |
//! | `gate_mix_f32`, `gate_down_f32`, `gate_apply_f32`, `rows_rmsnorm_f32` | a gated layer input: the mixes and the pair's norms, the loop controller's down rows, its gain, forget and gate, and the RMS norm |
//! | `qkv_post_f32` | the query's clip and log scaling, K and V's short convolutions and norms, the relative table and the sink, one launch |
//! | `attn_merge_gate_f32` | split-K stage two and the attention gate |
//! | `q8_head_argmax_f32`, `bf16_head_argmax_f32`, `argmax_final_f32` | the head, its soft cap and a two-stage greedy choice |
//!
//! **Phase 6's low-bit layout** ([`LowBitBank6`]): per row and group of 128
//! weights, low word `m` (0..8) holds weights `16 m + i` with weight `i`'s
//! two low bits at byte `i % 4`, bits `2 (i / 4)`; q3's high word `m`
//! (8..12) holds weights `32 (m - 8) + i` with weight `i`'s third bit at
//! byte `i % 4`, bit `i / 4`. Four consecutive weights then sit one a byte
//! at one bit offset, and become the exact floats `1 + q / 8` with two
//! rotations, two `lop3` and four `prmt` (no conversion instruction).
//! [`relayout_words`] is the host form of the permutation.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::cast_possible_truncation,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    reason = "index arithmetic over shapes each wrapper checks first (every width far below u32)"
)]

use super::p3::{Bf16Matrix, SplitKScratch};
use super::p4::{MAX_MIX_SOURCES, RowList};
use super::p5::{DecodeCursor, LOWBIT_GROUP, LowBits, TauTable};
use super::{
    BLOCK_THREADS, DeviceSlice, EntrySpec, HEAD_DIM, Q8Matrix, exact_len, parse_entries, ptx6,
    shape, u32_of,
};
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};

use KernelParam::{F32, Pointer as P, U32};

/// The Phase 6 module's PTX text.
pub const INKLING2_P6_PTX: ApprovedPtx = ApprovedPtx::new("inkling2-phase6", ptx6::TEXT_P6);

const G3: &[KernelParam] = &[P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32];
const G3B: &[KernelParam] = &[P, P, P, U32, U32, U32, U32, U32, U32, U32, U32];
const CR: &[KernelParam] = &[P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32];
const CRB: &[KernelParam] = &[P, P, P, P, P, U32, U32, U32, U32, U32, U32];
const W13: &[KernelParam] = &[P, P, P, P, P, U32, U32, U32, U32, F32, F32];
const W2P: &[KernelParam] = &[P, P, P, P, P, P, U32, U32, U32];
const HQ8: &[KernelParam] = &[P, P, P, P, P, P, P, U32, U32, F32];
const HBF: &[KernelParam] = &[P, P, P, P, P, U32, U32, F32];

/// The twenty entries of [`INKLING2_P6_PTX`], in source order. Loading
/// refuses a text whose own `.entry` lists differ.
pub const P6_ENTRIES: [EntrySpec; 20] = [
    EntrySpec {
        name: "q8_gemv3_f32",
        params: G3,
    },
    EntrySpec {
        name: "bf16_gemv3_f32",
        params: G3B,
    },
    EntrySpec {
        name: "q8_gemv_conv_res_f32",
        params: CR,
    },
    EntrySpec {
        name: "bf16_gemv_conv_res_f32",
        params: CRB,
    },
    EntrySpec {
        name: "moe_q3_w13_situ_f32",
        params: W13,
    },
    EntrySpec {
        name: "moe_q2_w13_situ_f32",
        params: W13,
    },
    EntrySpec {
        name: "moe_q3_w2_part_f32",
        params: W2P,
    },
    EntrySpec {
        name: "moe_q2_w2_part_f32",
        params: W2P,
    },
    EntrySpec {
        name: "moe_w2_sum_conv_res_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "lowbit_relayout_u32",
        params: &[P, U32, U32],
    },
    EntrySpec {
        name: "input_stage_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32, U32, U32, F32, F32, F32],
    },
    EntrySpec {
        name: "gate_mix_f32",
        params: &[
            P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32, F32, F32,
        ],
    },
    EntrySpec {
        name: "gate_down_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "gate_apply_f32",
        params: &[P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "rows_rmsnorm_f32",
        params: &[P, P, P, U32, U32, F32],
    },
    EntrySpec {
        name: "qkv_post_f32",
        params: &[
            P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32,
            U32, U32, U32, U32, U32, U32, U32, F32, F32, F32,
        ],
    },
    EntrySpec {
        name: "attn_merge_gate_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "q8_head_argmax_f32",
        params: HQ8,
    },
    EntrySpec {
        name: "bf16_head_argmax_f32",
        params: HBF,
    },
    EntrySpec {
        name: "argmax_final_f32",
        params: &[P, P, P, P, U32],
    },
];

/// Rows of a GEMV block (one warp a row).
const ROWS_PER_BLOCK: u32 = 8;

/// The w13 kernel's rows (gate and up pairs) a block: one a warp.
const W13_ROWS_PER_BLOCK: u32 = 8;

/// The w2 kernel's channels a block: four a warp.
const W2_ROWS_PER_BLOCK: u32 = 32;

/// The input stage's block (sixteen warps).
pub(super) const INPUT_THREADS: u32 = 512;

/// The widest hidden the input stage holds in shared memory: two f32 rows of
/// it are 32 KiB, under the 48 KiB a block may declare statically.
// hidden floats one block holds in static shared memory, not a page or frame size
pub const INPUT_MAX_HIDDEN: usize = 4096;

/// The largest loop-controller rank the input stage holds.
pub const INPUT_MAX_RANK: usize = 256;

/// The head's first-stage grid (blocks of eight warps), at most.
const HEAD_BLOCKS: u32 = 640;

/// The most routes a launch spreads over its grid's y dimension.
const MAX_ROUTES: usize = 65_535;

/// A matrix the Phase 6 GEMVs read: affine `q8_0` or BF16.
#[derive(Debug)]
pub enum ProjMatrix {
    /// MLX affine 8-bit, groups of 64.
    Q8(Q8Matrix),
    /// bfloat16.
    Bf16(Bf16Matrix),
}

impl ProjMatrix {
    /// `(rows, k)`.
    #[must_use]
    pub const fn dims(&self) -> (u32, u32) {
        match self {
            ProjMatrix::Q8(m) => (m.rows, m.k),
            ProjMatrix::Bf16(m) => (m.rows(), m.k()),
        }
    }

    /// Device bytes.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        match self {
            ProjMatrix::Q8(m) => m.device_bytes(),
            ProjMatrix::Bf16(m) => m.device_bytes(),
        }
    }
}

/// A borrowed matrix the Phase 6 GEMVs read (from a [`ProjMatrix`], a
/// [`Q8Matrix`] or a [`Bf16Matrix`]).
#[derive(Clone, Copy, Debug)]
pub enum ProjRef<'a> {
    /// MLX affine 8-bit, groups of 64.
    Q8(&'a Q8Matrix),
    /// bfloat16.
    Bf16(&'a Bf16Matrix),
}

impl ProjRef<'_> {
    /// `(rows, k)`.
    #[must_use]
    pub const fn dims(self) -> (u32, u32) {
        match self {
            ProjRef::Q8(m) => (m.rows, m.k),
            ProjRef::Bf16(m) => (m.rows(), m.k()),
        }
    }
}

impl<'a> From<&'a ProjMatrix> for ProjRef<'a> {
    fn from(m: &'a ProjMatrix) -> ProjRef<'a> {
        match m {
            ProjMatrix::Q8(q) => ProjRef::Q8(q),
            ProjMatrix::Bf16(b) => ProjRef::Bf16(b),
        }
    }
}

impl<'a> From<&'a Q8Matrix> for ProjRef<'a> {
    fn from(m: &'a Q8Matrix) -> ProjRef<'a> {
        ProjRef::Q8(m)
    }
}

impl<'a> From<&'a Bf16Matrix> for ProjRef<'a> {
    fn from(m: &'a Bf16Matrix) -> ProjRef<'a> {
        ProjRef::Bf16(m)
    }
}

/// Phase 5's low-bit words of one group in Phase 6's layout (the host form
/// of `lowbit_relayout_u32`): low words' two-bit field `i` from bits `2 i`
/// to byte `i % 4`, bits `2 (i / 4)`; high words' bit `i` to byte `i % 4`,
/// bit `i / 4`.
#[must_use]
pub fn relayout_words(bits: LowBits, words: &[u32]) -> Vec<u32> {
    let per_group = bits.words();
    words
        .iter()
        .enumerate()
        .map(|(n, &w)| {
            let mut out = 0_u32;
            if n % per_group < 8 {
                for i in 0..16 {
                    let field = (w >> (2 * i)) & 3;
                    out |= field << (8 * (i % 4) + 2 * (i / 4));
                }
            } else {
                for i in 0..32 {
                    let bit = (w >> i) & 1;
                    out |= bit << (8 * (i % 4) + i / 4);
                }
            }
            out
        })
        .collect()
}

/// A stacked low-bit expert bank in Phase 6's layout on the device
/// (`[experts, rows, k / 128]` groups of words and scale words), which only
/// the Phase 6 kernels read.
#[derive(Debug)]
pub struct LowBitBank6 {
    bits: LowBits,
    experts: u32,
    rows: u32,
    k: u32,
    qw: DeviceSlice<u32>,
    sb: DeviceSlice<u32>,
}

impl LowBitBank6 {
    /// Upload a bank of Phase 5's layout (`qw` and `sb` as
    /// [`super::LowBitBank::upload_raw`] takes them) and turn its words into
    /// Phase 6's layout on the device (`lowbit_relayout_u32`, queued on
    /// `stream`, synchronized before this returns).
    ///
    /// # Errors
    ///
    /// `Shape` for no experts or rows, `k` not a multiple of 128, or words
    /// or scale words of other lengths; `Size` past `u32`; as the upload and
    /// the launch.
    pub fn upload(
        ctx: &Context,
        k6: &Inkling2P6Kernels,
        stream: &Stream,
        bits: LowBits,
        (experts, rows, k): (usize, usize, usize),
        qw: &[u32],
        sb: &[u32],
    ) -> Result<LowBitBank6, Refusal> {
        let what = "low-bit bank";
        if experts == 0 || rows == 0 || k == 0 || !k.is_multiple_of(LOWBIT_GROUP) {
            return Err(shape(what, format!("{experts} x {rows} x {k}")));
        }
        let groups = experts
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(k / LOWBIT_GROUP))
            .ok_or(Refusal::Size)?;
        let words = groups.checked_mul(bits.words()).ok_or(Refusal::Size)?;
        exact_len(what, "words", Some(words), qw.len())?;
        exact_len(what, "scale words", Some(groups), sb.len())?;
        let bank = LowBitBank6 {
            bits,
            experts: u32_of(experts)?,
            rows: u32_of(rows)?,
            k: u32_of(k)?,
            qw: DeviceSlice::upload(ctx, qw)?,
            sb: DeviceSlice::upload(ctx, sb)?,
        };
        let n = u32_of(words)?;
        let args = [bank.qw.arg(), Arg::U32(n), Arg::U32(u32_of(bits.words())?)];
        k6.relayout.launch_dims(
            Some(stream),
            LaunchDims::linear(n.div_ceil(BLOCK_THREADS), BLOCK_THREADS),
            &args,
        )?;
        stream.synchronize()?;
        Ok(bank)
    }

    /// The precision.
    #[must_use]
    pub const fn bits(&self) -> LowBits {
        self.bits
    }

    /// `(experts, rows, k)`.
    #[must_use]
    pub const fn dims(&self) -> (u32, u32, u32) {
        (self.experts, self.rows, self.k)
    }

    /// The device words and scale words (Phase 6's layout).
    pub(super) const fn device_words(&self) -> (&DeviceSlice<u32>, &DeviceSlice<u32>) {
        (&self.qw, &self.sb)
    }

    /// Device bytes of the words and the scale words.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.qw
            .buffer()
            .bytes()
            .saturating_add(self.sb.buffer().bytes())
    }

    /// The words back from the device (Phase 6's layout).
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::read`].
    pub fn words(&self) -> Result<Vec<u32>, Refusal> {
        self.qw.read()
    }
}

/// A row-segmented GEMV's inputs: rows below `ends[0]` read `x` at
/// `offsets[0]`, rows below `ends[1]` at `offsets[1]`, the rest at
/// `offsets[2]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segments {
    /// The first two segments' ends (rows).
    pub ends: [usize; 2],
    /// Each segment's input offset into `x` (floats).
    pub offsets: [usize; 3],
}

impl Segments {
    /// One input at offset 0 for every row.
    #[must_use]
    pub const fn one() -> Segments {
        Segments {
            ends: [usize::MAX, usize::MAX],
            offsets: [0, 0, 0],
        }
    }
}

/// A fixed short convolution and the residual a conv-res kernel ends with.
#[derive(Clone, Copy, Debug)]
pub struct ConvResidual<'a> {
    /// `[taps, hidden]` fixed taps (chronological).
    pub conv: &'a DeviceSlice<f32>,
    /// `[taps - 1, hidden]` history (at least one element).
    pub state: &'a DeviceSlice<f32>,
    /// The residual stream's arena (`[rows, hidden]`).
    pub arena: &'a DeviceSlice<f32>,
    /// Taps.
    pub taps: usize,
    /// The arena row added (when `add`).
    pub part: usize,
    /// The arena row written.
    pub new: usize,
    /// Add the partial row.
    pub add: bool,
}

/// One input stage's operands ([`Inkling2P6Kernels::input_stage`]).
#[derive(Clone, Copy, Debug)]
pub struct InputStage<'a> {
    /// The residual stream's arena (`[rows, hidden]`).
    pub arena: &'a DeviceSlice<f32>,
    /// The mixes' source rows.
    pub rows: &'a RowList,
    /// The mix's query rows (`[n, hidden]`); row `q0 + b` for block `b`.
    pub queries: &'a DeviceSlice<f32>,
    /// The first query row.
    pub q0: usize,
    /// The mix's sources `rows[first..first + n]`, or none (`n` 0): the
    /// arena row `part_row` itself.
    pub mix: (usize, usize),
    /// The partial row used without a mix.
    pub part_row: usize,
    /// `[blocks, hidden]` norm weights.
    pub norm: &'a DeviceSlice<f32>,
    /// `[blocks, hidden]` outputs.
    pub out: &'a DeviceSlice<f32>,
    /// Rows (blocks).
    pub blocks: usize,
    /// Hidden.
    pub hidden: usize,
    /// The norm's epsilon.
    pub eps: f32,
    /// The mix's and the pair norm's epsilon.
    pub mix_eps: f32,
    /// Normalize the mixed values.
    pub normalize: bool,
}

/// The loop controller's operands for [`Inkling2P6Kernels::gated_input`]
/// (message query rows `[gates, hidden]`, the message mix's sources, the
/// first gate, down `[gates, rank, 2 hidden]`, gain and forget `[gates,
/// hidden, rank]` as BF16 bits).
#[derive(Clone, Copy, Debug)]
pub struct GateOperands<'a> {
    /// Message query rows.
    pub queries: &'a DeviceSlice<f32>,
    /// The message mix's sources `rows[first..first + n]` (n > 0).
    pub mix: (usize, usize),
    /// The first gate (and message query row).
    pub g0: usize,
    /// `[gates, rank, 2 hidden]` BF16 bits.
    pub down: &'a DeviceSlice<u16>,
    /// `[gates, hidden, rank]` BF16 bits.
    pub gain: &'a DeviceSlice<u16>,
    /// `[gates, hidden, rank]` BF16 bits.
    pub forget: &'a DeviceSlice<u16>,
    /// Gates stacked.
    pub gates: usize,
    /// The rank.
    pub rank: usize,
}

/// The gated input's intermediate rows ([`Inkling2P6Kernels::gated_input`]):
/// `[rows, 4 hidden]` (x, m and the pair normed) and `[rows, rank]`.
#[derive(Debug)]
pub struct GateScratch {
    xm: DeviceSlice<f32>,
    c: DeviceSlice<f32>,
}

impl GateScratch {
    /// Scratch for up to `rows` gated rows of `hidden` and `rank`.
    ///
    /// # Errors
    ///
    /// As the allocations.
    pub fn new(
        ctx: &Context,
        rows: usize,
        hidden: usize,
        rank: usize,
    ) -> Result<GateScratch, Refusal> {
        Ok(GateScratch {
            xm: DeviceSlice::zeroed(ctx, (rows * 4 * hidden).max(1))?,
            c: DeviceSlice::zeroed(ctx, (rows * rank).max(1))?,
        })
    }

    /// The `[rows, 4 hidden]` and `[rows, rank]` rows (for the batched
    /// gated input of one token).
    pub(super) const fn parts(&self) -> (&DeviceSlice<f32>, &DeviceSlice<f32>) {
        (&self.xm, &self.c)
    }
}

/// `n` rows of `width` within `buf`.
fn rows_in(buf: &DeviceSlice<f32>, width: usize, n: usize) -> bool {
    n.checked_mul(width).is_some_and(|e| e <= buf.len())
}

/// The mix's logit scale, `1 / sqrt(hidden)`.
#[allow(
    clippy::cast_precision_loss,
    reason = "hidden is at most INPUT_MAX_HIDDEN, exact in f64"
)]
pub(super) fn mix_scale(hidden: usize) -> f32 {
    (1.0 / (hidden as f64).sqrt()) as f32
}

/// [`Inkling2P6Kernels::qkv_post`]'s operands.
#[derive(Clone, Copy, Debug)]
pub struct QkvPost<'a> {
    /// The projections' outputs.
    pub proj: &'a DeviceSlice<f32>,
    /// Offsets into `proj`: q, k, v, r, k taps, v taps, sink.
    pub offsets: [usize; 7],
    /// `[heads, 128]`.
    pub q_scale: &'a DeviceSlice<f32>,
    /// `[taps, kv_heads 128]`.
    pub k_conv: &'a DeviceSlice<f32>,
    /// `[taps, kv_heads 128]`.
    pub v_conv: &'a DeviceSlice<f32>,
    /// `[taps - 1, kv_heads 128]`.
    pub k_state: &'a DeviceSlice<f32>,
    /// `[taps - 1, kv_heads 128]`.
    pub v_state: &'a DeviceSlice<f32>,
    /// `[heads, d_rel]`.
    pub rel_scale: &'a DeviceSlice<f32>,
    /// `[d_rel, range]`.
    pub rel_proj: &'a DeviceSlice<f32>,
    /// Outputs.
    pub q_out: &'a DeviceSlice<f32>,
    /// Outputs.
    pub k_out: &'a DeviceSlice<f32>,
    /// Outputs.
    pub v_out: &'a DeviceSlice<f32>,
    /// Outputs.
    pub rel_out: &'a DeviceSlice<f32>,
    /// Outputs.
    pub sink_out: &'a DeviceSlice<f32>,
    /// The log scaling at the cursor (global layers), or none (tau 1).
    pub tau: Option<(&'a TauTable, &'a DecodeCursor)>,
    /// A cursor for the launch (any, when `tau` is none).
    pub cursor: &'a DecodeCursor,
    /// A tau table for the launch (any, when `tau` is none).
    pub taus: &'a TauTable,
    /// Query heads.
    pub heads: usize,
    /// KV heads.
    pub kv_heads: usize,
    /// Convolution taps.
    pub taps: usize,
    /// Projected taps (global layers).
    pub dynamic: bool,
    /// The relative table's distances.
    pub range: usize,
    /// `d_rel`.
    pub d_rel: usize,
    /// Q and K's clip.
    pub qk_clip: f32,
    /// The relative table's clip.
    pub rel_clip: f32,
    /// The value norm's epsilon.
    pub eps: f32,
}

/// The head's first-stage parts ([`Inkling2P6Kernels::head_argmax`]).
#[derive(Debug)]
pub struct HeadParts {
    blocks: u32,
    val: DeviceSlice<f32>,
    idx: DeviceSlice<u32>,
}

impl HeadParts {
    /// Parts for a head of `rows` rows.
    ///
    /// # Errors
    ///
    /// `Shape` for no rows; as the allocations.
    pub fn new(ctx: &Context, rows: usize) -> Result<HeadParts, Refusal> {
        if rows == 0 {
            return Err(shape("head parts", "no rows"));
        }
        let blocks = u32_of(rows)?.div_ceil(ROWS_PER_BLOCK).min(HEAD_BLOCKS);
        let n = usize::try_from(blocks * ROWS_PER_BLOCK).map_err(|_| Refusal::Size)?;
        Ok(HeadParts {
            blocks,
            val: DeviceSlice::zeroed(ctx, n)?,
            idx: DeviceSlice::zeroed(ctx, n)?,
        })
    }
}

/// The Phase 6 module and its fifteen functions, each launched through a
/// wrapper that checks every operand's length first.
#[derive(Debug)]
pub struct Inkling2P6Kernels {
    module: Module,
    g3q8: Function,
    g3bf: Function,
    crq8: Function,
    crbf: Function,
    w13q3: Function,
    w13q2: Function,
    w2q3: Function,
    w2q2: Function,
    w2sum: Function,
    relayout: Function,
    input: Function,
    gmix: Function,
    gdown: Function,
    gapply: Function,
    rnorm: Function,
    qkv: Function,
    merge: Function,
    headq8: Function,
    headbf: Function,
    argmax: Function,
}

fn gemv_grid(rows: u32) -> LaunchDims {
    LaunchDims::linear(rows.div_ceil(ROWS_PER_BLOCK), BLOCK_THREADS)
}

fn mat_args(m: ProjRef<'_>) -> Vec<Arg<'_>> {
    match m {
        ProjRef::Q8(q) => vec![q.q.arg(), q.scales.arg(), q.biases.arg()],
        ProjRef::Bf16(b) => vec![b.bits.arg()],
    }
}

impl Inkling2P6Kernels {
    /// Check the module's `.entry` lists against [`P6_ENTRIES`], load it
    /// into `ctx` and bind every function with its parameter kinds.
    ///
    /// # Errors
    ///
    /// `Shape` when the text's entries differ; as [`Context::load_approved`]
    /// and [`Module::function_typed`].
    pub fn load(ctx: &Context) -> Result<Inkling2P6Kernels, Refusal> {
        let declared = parse_entries(INKLING2_P6_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = P6_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("ptx", "the .entry lists differ from P6_ENTRIES"));
        }
        let module = ctx.load_approved(&INKLING2_P6_PTX)?;
        let f = |i: usize| -> Result<Function, Refusal> {
            let e = P6_ENTRIES.get(i).ok_or(Refusal::Size)?;
            module.function_typed(e.name, e.params.to_vec())
        };
        Ok(Inkling2P6Kernels {
            g3q8: f(0)?,
            g3bf: f(1)?,
            crq8: f(2)?,
            crbf: f(3)?,
            w13q3: f(4)?,
            w13q2: f(5)?,
            w2q3: f(6)?,
            w2q2: f(7)?,
            w2sum: f(8)?,
            relayout: f(9)?,
            input: f(10)?,
            gmix: f(11)?,
            gdown: f(12)?,
            gapply: f(13)?,
            rnorm: f(14)?,
            qkv: f(15)?,
            merge: f(16)?,
            headq8: f(17)?,
            headbf: f(18)?,
            argmax: f(19)?,
            module,
        })
    }

    /// The loaded module.
    #[must_use]
    pub const fn module(&self) -> &Module {
        &self.module
    }

    /// The fifteen functions, in [`P6_ENTRIES`] order.
    #[must_use]
    pub fn functions(&self) -> [&Function; 20] {
        [
            &self.g3q8,
            &self.g3bf,
            &self.crq8,
            &self.crbf,
            &self.w13q3,
            &self.w13q2,
            &self.w2q3,
            &self.w2q2,
            &self.w2sum,
            &self.relayout,
            &self.input,
            &self.gmix,
            &self.gdown,
            &self.gapply,
            &self.rnorm,
            &self.qkv,
            &self.merge,
            &self.headq8,
            &self.headbf,
            &self.argmax,
        ]
    }

    /// `y[yoff + r] = W[r] . x[seg(r) offset ..]` for every row `r` of `m`
    /// (`q8_gemv3_f32` or `bf16_gemv3_f32`).
    ///
    /// # Errors
    ///
    /// `Shape` for segments out of order or past the rows, an input segment
    /// past `x`, rows past `y`, or `y` aliasing `x`; otherwise as a launch.
    pub fn gemv3<'m>(
        &self,
        stream: &Stream,
        m: impl Into<ProjRef<'m>>,
        x: &DeviceSlice<f32>,
        seg: Segments,
        y: &DeviceSlice<f32>,
        yoff: usize,
    ) -> Result<(), Refusal> {
        let k = "gemv3";
        let m: ProjRef<'m> = m.into();
        let (rows, cols) = m.dims();
        let (rows_u, cols_u) = (rows as usize, cols as usize);
        let ends = [seg.ends[0].min(rows_u), seg.ends[1].min(rows_u)];
        if ends[0] > ends[1] {
            return Err(shape(k, "segments out of order"));
        }
        let spans = [(0, ends[0]), (ends[0], ends[1]), (ends[1], rows_u)];
        for ((lo, hi), off) in spans.iter().zip(seg.offsets) {
            if hi > lo && off.checked_add(cols_u).is_none_or(|e| e > x.len()) {
                return Err(shape(k, format!("an input at {off} past x ({})", x.len())));
            }
        }
        if yoff.checked_add(rows_u).is_none_or(|e| e > y.len()) {
            return Err(shape(k, "rows past y"));
        }
        if x.is_same(y) {
            return Err(shape(k, "y aliases x"));
        }
        let mut args = mat_args(m);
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
        ]);
        let f = match m {
            ProjRef::Q8(_) => &self.g3q8,
            ProjRef::Bf16(_) => &self.g3bf,
        };
        f.launch_dims(Some(stream), gemv_grid(rows), &args)
    }

    fn check_conv(k: &'static str, c: &ConvResidual<'_>, hidden: usize) -> Result<(), Refusal> {
        if c.taps == 0 {
            return Err(shape(k, "no taps"));
        }
        exact_len(k, "conv", c.taps.checked_mul(hidden), c.conv.len())?;
        exact_len(
            k,
            "state",
            Some(((c.taps - 1) * hidden).max(1)),
            c.state.len(),
        )?;
        let top = c.part.max(c.new);
        if top
            .checked_add(1)
            .and_then(|r| r.checked_mul(hidden))
            .is_none_or(|e| e > c.arena.len())
        {
            return Err(shape(k, "arena rows past the arena"));
        }
        if c.state.is_same(c.arena) || c.conv.is_same(c.arena) || c.conv.is_same(c.state) {
            return Err(shape(k, "the convolution's buffers alias"));
        }
        Ok(())
    }

    /// The output projection with its short convolution and residual:
    /// `arena[new] = (add ? arena[part] : 0) + conv(W x)` (rows = hidden).
    ///
    /// # Errors
    ///
    /// `Shape` for `x` not of `k`, convolution buffers of the wrong lengths,
    /// arena rows past the arena, or aliasing buffers; otherwise as a launch.
    pub fn gemv_conv_res<'m>(
        &self,
        stream: &Stream,
        m: impl Into<ProjRef<'m>>,
        x: &DeviceSlice<f32>,
        c: ConvResidual<'_>,
    ) -> Result<(), Refusal> {
        let k = "gemv_conv_res";
        let m: ProjRef<'m> = m.into();
        let (rows, cols) = m.dims();
        exact_len(k, "x", Some(cols as usize), x.len())?;
        Self::check_conv(k, &c, rows as usize)?;
        if x.is_same(c.arena) || x.is_same(c.state) {
            return Err(shape(k, "x aliases an output"));
        }
        let mut args = mat_args(m);
        args.extend([
            x.arg(),
            c.conv.arg(),
            c.state.arg(),
            c.arena.arg(),
            Arg::U32(rows),
            Arg::U32(cols),
            Arg::U32(u32_of(c.taps)?),
            Arg::U32(u32_of(c.part)?),
            Arg::U32(u32_of(c.new)?),
            Arg::U32(u32::from(c.add)),
        ]);
        let f = match m {
            ProjRef::Q8(_) => &self.crq8,
            ProjRef::Bf16(_) => &self.crbf,
        };
        f.launch_dims(Some(stream), gemv_grid(rows), &args)
    }

    /// The routed experts' gate and up rows and their activation:
    /// `act[s][r] = situ(gate_e[r] . x, up_e[r] . x)` for `e = indices[s]`
    /// over a w13 bank (`rows = 2 ffn`, gate rows first).
    ///
    /// # Errors
    ///
    /// `Shape` for no routes or more than 65,535, an odd bank, `x` not of
    /// `k`, `act` not of `routes * ffn`, or `act` aliasing `x`; otherwise as
    /// a launch.
    pub fn moe_w13_situ(
        &self,
        stream: &Stream,
        bank: &LowBitBank6,
        indices: &DeviceSlice<u32>,
        x: &DeviceSlice<f32>,
        act: &DeviceSlice<f32>,
        gate_cap: f32,
        up_cap: f32,
    ) -> Result<(), Refusal> {
        let k = "moe_w13_situ";
        let routes = indices.len();
        if routes == 0 || routes > MAX_ROUTES {
            return Err(shape(k, format!("{routes} routes")));
        }
        if !bank.rows.is_multiple_of(2) {
            return Err(shape(k, "a w13 bank of odd rows"));
        }
        let ffn = bank.rows / 2;
        exact_len(k, "x", Some(bank.k as usize), x.len())?;
        exact_len(k, "act", routes.checked_mul(ffn as usize), act.len())?;
        if act.is_same(x) {
            return Err(shape(k, "act aliases x"));
        }
        let args = [
            bank.qw.arg(),
            bank.sb.arg(),
            indices.arg(),
            x.arg(),
            act.arg(),
            Arg::U32(bank.experts),
            Arg::U32(ffn),
            Arg::U32(bank.k),
            Arg::U32(u32_of(routes)?),
            Arg::F32(gate_cap),
            Arg::F32(up_cap),
        ];
        let dims = LaunchDims {
            grid: [ffn.div_ceil(W13_ROWS_PER_BLOCK), u32_of(routes)?, 1],
            block: [BLOCK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        let f = match bank.bits {
            LowBits::Q3 => &self.w13q3,
            LowBits::Q2 => &self.w13q2,
        };
        f.launch_dims(Some(stream), dims, &args)
    }

    /// The experts' down rows, their weighted sum, the short convolution and
    /// the residual: `arena[new] = arena[part] + conv(sum_s weights[s]
    /// down_e[s] act[s])` over a w2 bank (`rows = hidden`, `k = ffn`), in
    /// two launches: `moe_q*_w2_part_f32` (every route's weighted rows into
    /// `partial`, `[routes, hidden]`, one warp a channel and route) and
    /// `moe_w2_sum_conv_res_f32` (the routes summed in order, then the
    /// convolution and the residual, one thread a channel).
    ///
    /// # Errors
    ///
    /// `Shape` for no routes, `weights`, `act` or `partial` of the wrong
    /// lengths, convolution buffers of the wrong lengths, arena rows past
    /// the arena, or aliasing buffers; otherwise as the launches.
    pub fn moe_w2_conv_res(
        &self,
        stream: &Stream,
        bank: &LowBitBank6,
        (indices, weights): (&DeviceSlice<u32>, &DeviceSlice<f32>),
        act: &DeviceSlice<f32>,
        partial: &DeviceSlice<f32>,
        c: ConvResidual<'_>,
    ) -> Result<(), Refusal> {
        let k = "moe_w2_conv_res";
        let routes = indices.len();
        if routes == 0 || routes > MAX_ROUTES {
            return Err(shape(k, format!("{routes} routes")));
        }
        exact_len(k, "weights", Some(routes), weights.len())?;
        exact_len(k, "act", routes.checked_mul(bank.k as usize), act.len())?;
        Self::check_conv(k, &c, bank.rows as usize)?;
        if !c.add {
            return Err(shape(k, "the feed-forward always adds its partial"));
        }
        exact_len(
            k,
            "partial",
            routes.checked_mul(bank.rows as usize),
            partial.len(),
        )?;
        if act.is_same(c.arena) || act.is_same(c.state) {
            return Err(shape(k, "act aliases an output"));
        }
        if [act, weights, c.arena, c.state, c.conv]
            .iter()
            .any(|b| b.is_same(partial))
        {
            return Err(shape(k, "partial aliases an operand"));
        }
        let routes32 = u32_of(routes)?;
        let args = [
            bank.qw.arg(),
            bank.sb.arg(),
            indices.arg(),
            weights.arg(),
            act.arg(),
            partial.arg(),
            Arg::U32(bank.experts),
            Arg::U32(bank.rows),
            Arg::U32(bank.k),
        ];
        let f = match bank.bits {
            LowBits::Q3 => &self.w2q3,
            LowBits::Q2 => &self.w2q2,
        };
        let dims = LaunchDims {
            grid: [bank.rows.div_ceil(W2_ROWS_PER_BLOCK), routes32, 1],
            block: [BLOCK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        f.launch_dims(Some(stream), dims, &args)?;
        let args = [
            partial.arg(),
            c.conv.arg(),
            c.state.arg(),
            c.arena.arg(),
            Arg::U32(bank.rows),
            Arg::U32(routes32),
            Arg::U32(u32_of(c.taps)?),
            Arg::U32(u32_of(c.part)?),
            Arg::U32(u32_of(c.new)?),
        ];
        self.w2sum.launch_dims(
            Some(stream),
            LaunchDims::linear(bank.rows.div_ceil(BLOCK_THREADS), BLOCK_THREADS),
            &args,
        )
    }

    /// One block a row: the residual mix (or the partial row) and the RMS
    /// norm, into `s.out`.
    ///
    /// # Errors
    ///
    /// `Shape` for a hidden past [`INPUT_MAX_HIDDEN`] or not a multiple of
    /// 8, a mix of more than 63 sources or past the row list, query, norm or
    /// output rows past their buffers, or an output aliasing an input;
    /// otherwise as a launch.
    pub fn input_stage(&self, stream: &Stream, s: InputStage<'_>) -> Result<(), Refusal> {
        let k = "input_stage";
        Self::check_input(k, &s)?;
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
        ];
        self.input.launch_dims(
            Some(stream),
            LaunchDims::linear(u32_of(s.blocks)?, INPUT_THREADS),
            &args,
        )
    }

    fn check_mix(
        k: &'static str,
        s: &InputStage<'_>,
        (first, n): (usize, usize),
    ) -> Result<(), Refusal> {
        let list = s.rows.rows();
        if n > MAX_MIX_SOURCES || first.checked_add(n).is_none_or(|e| e > list.len()) {
            return Err(shape(k, format!("a mix of {n} sources at {first}")));
        }
        let arena_rows = s.arena.len() / s.hidden;
        if list[first..first + n]
            .iter()
            .any(|&r| r as usize >= arena_rows)
        {
            return Err(shape(k, "a source row past the arena"));
        }
        Ok(())
    }

    fn check_input(k: &'static str, s: &InputStage<'_>) -> Result<(), Refusal> {
        let h = s.hidden;
        if h == 0 || h > INPUT_MAX_HIDDEN || !h.is_multiple_of(8) || s.blocks == 0 {
            return Err(shape(k, format!("hidden {h}, {} rows", s.blocks)));
        }
        Self::check_mix(k, s, s.mix)?;
        if s.mix.1 == 0 && !rows_in(s.arena, h, s.part_row + 1) {
            return Err(shape(k, "the partial row past the arena"));
        }
        if s.mix.1 > 0 && !rows_in(s.queries, h, s.q0 + s.blocks) {
            return Err(shape(k, "query rows past the queries"));
        }
        if !rows_in(s.norm, h, s.blocks) || !rows_in(s.out, h, s.blocks) {
            return Err(shape(k, "norm or output rows past their buffers"));
        }
        if s.out.is_same(s.arena) || s.out.is_same(s.queries) || s.out.is_same(s.norm) {
            return Err(shape(k, "the output aliases an input"));
        }
        Ok(())
    }

    /// [`Inkling2P6Kernels::input_stage`] with the loop controller's gate
    /// between the mix and the norm, in four launches over `scratch`:
    /// `gate_mix_f32` (the mix and the message mix, one block a row),
    /// `gate_down_f32` (the compressed vector, eight rank rows a block),
    /// `gate_apply_f32` (gain, forget and the gate, 256 lanes a block) and
    /// `rows_rmsnorm_f32` (one block a row). Block `b` uses gate and
    /// message query row `g.g0 + b`.
    ///
    /// # Errors
    ///
    /// As [`Inkling2P6Kernels::input_stage`]; `Shape` also for no message
    /// sources, an unnormalized mix (the kernels' one flag serves both
    /// mixes, and Phase 4's message mix always normalizes), a rank not a
    /// power of two in `8..=256`, gates past the stacks, or scratch too
    /// small; otherwise as the launches.
    pub fn gated_input(
        &self,
        stream: &Stream,
        s: InputStage<'_>,
        g: GateOperands<'_>,
        scratch: &GateScratch,
    ) -> Result<(), Refusal> {
        let k = "gated_input";
        Self::check_input(k, &s)?;
        let h = s.hidden;
        if g.mix.1 == 0 {
            return Err(shape(k, "a gate without its message sources"));
        }
        Self::check_mix(k, &s, g.mix)?;
        if !s.normalize {
            return Err(shape(k, "a gate under an unnormalized mix"));
        }
        if !g.rank.is_power_of_two() || g.rank < 8 || g.rank > INPUT_MAX_RANK {
            return Err(shape(k, format!("rank {}", g.rank)));
        }
        if g.g0 + s.blocks > g.gates || !rows_in(g.queries, h, g.g0 + s.blocks) {
            return Err(shape(k, "gates past the stacks"));
        }
        exact_len(k, "down", g.gates.checked_mul(g.rank * 2 * h), g.down.len())?;
        exact_len(k, "gain", g.gates.checked_mul(g.rank * h), g.gain.len())?;
        exact_len(k, "forget", g.gates.checked_mul(g.rank * h), g.forget.len())?;
        if !rows_in(&scratch.xm, 4 * h, s.blocks) || !rows_in(&scratch.c, g.rank, s.blocks) {
            return Err(shape(k, "gate scratch too small"));
        }
        let (h32, rank, g0, blocks) = (
            u32_of(h)?,
            u32_of(g.rank)?,
            u32_of(g.g0)?,
            u32_of(s.blocks)?,
        );
        let args = [
            s.arena.arg(),
            s.rows.device().arg(),
            s.queries.arg(),
            g.queries.arg(),
            scratch.xm.arg(),
            Arg::U32(u32_of(s.mix.0)?),
            Arg::U32(u32_of(s.mix.1)?),
            Arg::U32(u32_of(s.part_row)?),
            Arg::U32(u32_of(s.q0)?),
            Arg::U32(u32_of(g.mix.0)?),
            Arg::U32(u32_of(g.mix.1)?),
            Arg::U32(g0),
            Arg::U32(h32),
            Arg::U32(1),
            Arg::F32(s.mix_eps),
            Arg::F32(mix_scale(h)),
        ];
        self.gmix.launch_dims(
            Some(stream),
            LaunchDims::linear(blocks, INPUT_THREADS),
            &args,
        )?;
        let args = [
            g.down.arg(),
            scratch.xm.arg(),
            scratch.c.arg(),
            Arg::U32(h32),
            Arg::U32(rank),
            Arg::U32(g0),
        ];
        let grid = LaunchDims {
            grid: [rank.div_ceil(ROWS_PER_BLOCK), blocks, 1],
            block: [BLOCK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.gdown.launch_dims(Some(stream), grid, &args)?;
        let args = [
            g.gain.arg(),
            g.forget.arg(),
            scratch.c.arg(),
            scratch.xm.arg(),
            Arg::U32(h32),
            Arg::U32(rank),
            Arg::U32(g0),
        ];
        let lanes = h32 * (rank / 8);
        let grid = LaunchDims {
            grid: [lanes.div_ceil(BLOCK_THREADS), blocks, 1],
            block: [BLOCK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.gapply.launch_dims(Some(stream), grid, &args)?;
        let args = [
            scratch.xm.arg(),
            s.norm.arg(),
            s.out.arg(),
            Arg::U32(h32),
            Arg::U32(4 * h32),
            Arg::F32(s.eps),
        ];
        self.rnorm.launch_dims(
            Some(stream),
            LaunchDims::linear(blocks, INPUT_THREADS),
            &args,
        )
    }

    /// Everything between a layer's projections and its KV append, one
    /// launch (`qkv_post_f32`).
    ///
    /// # Errors
    ///
    /// `Shape` for operands of the wrong lengths, offsets past `proj`, a
    /// `d_rel` past 128, or an output aliasing an input; otherwise as a
    /// launch.
    pub fn qkv_post(&self, stream: &Stream, p: QkvPost<'_>) -> Result<(), Refusal> {
        let k = "qkv_post";
        let (heads, kvh) = (p.heads, p.kv_heads);
        let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
        if heads == 0 || kvh == 0 || p.taps == 0 || p.range == 0 || p.d_rel == 0 {
            return Err(shape(k, "zero heads, taps, range or d_rel"));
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
            .any(|&(o, n)| o.checked_add(n).is_none_or(|e| e > p.proj.len()))
        {
            return Err(shape(k, "a projection past proj"));
        }
        exact_len(k, "q_scale", Some(qw), p.q_scale.len())?;
        exact_len(k, "k_conv", p.taps.checked_mul(kvw), p.k_conv.len())?;
        exact_len(k, "v_conv", p.taps.checked_mul(kvw), p.v_conv.len())?;
        let st = ((p.taps - 1) * kvw).max(1);
        exact_len(k, "k_state", Some(st), p.k_state.len())?;
        exact_len(k, "v_state", Some(st), p.v_state.len())?;
        exact_len(k, "rel_scale", Some(heads * p.d_rel), p.rel_scale.len())?;
        exact_len(k, "rel_proj", Some(p.d_rel * p.range), p.rel_proj.len())?;
        exact_len(k, "q_out", Some(qw), p.q_out.len())?;
        exact_len(k, "k_out", Some(kvw), p.k_out.len())?;
        exact_len(k, "v_out", Some(kvw), p.v_out.len())?;
        exact_len(k, "rel_out", Some(heads * p.range), p.rel_out.len())?;
        exact_len(k, "sink_out", Some(heads), p.sink_out.len())?;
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
        ];
        let blocks = u32_of(2 * heads + 2 * kvh)?;
        self.qkv
            .launch_dims(Some(stream), LaunchDims::linear(blocks, 128), &args)
    }

    /// Split-K stage two and the attention gate: `out[h][t] = merged(h,
    /// t) / (1 + e^-gate[gate_off + 128 h + t])`.
    ///
    /// # Errors
    ///
    /// `Shape` for operands of the wrong lengths, a gate past its buffer,
    /// or `out` aliasing an input; otherwise as a launch.
    pub fn attn_merge_gate(
        &self,
        stream: &Stream,
        scratch: &SplitKScratch,
        sink: &DeviceSlice<f32>,
        gate: &DeviceSlice<f32>,
        gate_off: usize,
        out: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let k = "attn_merge_gate";
        let heads = scratch.heads() as usize;
        exact_len(k, "sink", Some(heads), sink.len())?;
        exact_len(k, "out", Some(heads * HEAD_DIM), out.len())?;
        if gate_off
            .checked_add(heads * HEAD_DIM)
            .is_none_or(|e| e > gate.len())
        {
            return Err(shape(k, "the gate past its buffer"));
        }
        if out.is_same(gate) || out.is_same(sink) {
            return Err(shape(k, "out aliases an input"));
        }
        let (m, l, acc) = scratch.parts();
        let args = [
            m.arg(),
            l.arg(),
            acc.arg(),
            sink.arg(),
            gate.arg(),
            out.arg(),
            Arg::U32(scratch.heads()),
            Arg::U32(scratch.splits()),
            Arg::U32(u32_of(gate_off)?),
        ];
        self.merge.launch_dims(
            Some(stream),
            LaunchDims::linear(scratch.heads(), 128),
            &args,
        )
    }

    /// The head, its soft cap (`cap > 0`) into `logits`, and the greedy
    /// token into `best_id` and `best_logit` (two launches: the head's
    /// first argmax stage into `parts`, then the final reduction).
    ///
    /// # Errors
    ///
    /// `Shape` for `x` not of `k`, `logits` not of the rows, parts of
    /// another head, or `logits` aliasing `x`; otherwise as a launch.
    pub fn head_argmax<'m>(
        &self,
        stream: &Stream,
        m: impl Into<ProjRef<'m>>,
        x: &DeviceSlice<f32>,
        logits: &DeviceSlice<f32>,
        parts: &HeadParts,
        best: (&DeviceSlice<u32>, &DeviceSlice<f32>),
        cap: f32,
    ) -> Result<(), Refusal> {
        let k = "head_argmax";
        let m: ProjRef<'m> = m.into();
        let (rows, cols) = m.dims();
        exact_len(k, "x", Some(cols as usize), x.len())?;
        exact_len(k, "logits", Some(rows as usize), logits.len())?;
        exact_len(k, "best id", Some(1), best.0.len())?;
        exact_len(k, "best logit", Some(1), best.1.len())?;
        let want = rows.div_ceil(ROWS_PER_BLOCK).min(HEAD_BLOCKS);
        if parts.blocks != want {
            return Err(shape(k, "parts of another head"));
        }
        if logits.is_same(x) {
            return Err(shape(k, "logits alias x"));
        }
        let mut args = mat_args(m);
        args.extend([
            x.arg(),
            logits.arg(),
            parts.val.arg(),
            parts.idx.arg(),
            Arg::U32(rows),
            Arg::U32(cols),
            Arg::F32(cap),
        ]);
        let f = match m {
            ProjRef::Q8(_) => &self.headq8,
            ProjRef::Bf16(_) => &self.headbf,
        };
        f.launch_dims(
            Some(stream),
            LaunchDims::linear(parts.blocks, BLOCK_THREADS),
            &args,
        )?;
        self.argmax_final(stream, parts, best)
    }

    /// Stage-2 greedy argmax over already-populated [`HeadParts`].
    pub(super) fn argmax_final(
        &self,
        stream: &Stream,
        parts: &HeadParts,
        best: (&DeviceSlice<u32>, &DeviceSlice<f32>),
    ) -> Result<(), Refusal> {
        let args = [
            parts.val.arg(),
            parts.idx.arg(),
            best.0.arg(),
            best.1.arg(),
            Arg::U32(u32_of(parts.val.len())?),
        ];
        self.argmax
            .launch_dims(Some(stream), LaunchDims::linear(1, BLOCK_THREADS), &args)
    }
}
