//! Inkling2's Phase 8 kernels ([`INKLING2_P8_PTX`], a module of its own, so
//! every earlier text stays exactly as reviewed) and their typed,
//! length-checked launch wrappers ([`Inkling2P8Kernels`]): faster
//! speculative decoding and a device word copy (the drafter's rows and the
//! server's checkpoints).
//!
//! | kernel | operation |
//! |---|---|
//! | `moe_bucket_act_u32` | Phase 6's grouping of a batch's routes by expert, with the active experts compacted (`active[1 + j]`: expert, first entry, count) |
//! | `moe_q3_w13_v_f32`, `moe_q2_w13_v_f32` | the verification's expert gate and up rows over the active experts: every word of a lane's rows loaded before its first product, each entry the decode kernel's math in its order |
//! | `moe_q3_w2_v_f32`, `moe_q2_w2_v_f32` | the verification's expert down rows the same way |
//! | `head_topk_f32` | each row's `K` largest logits, or logits plus a bias (a radix select in four 8-bit passes) |
//! | `markov_short_argmax_f32` | the drafter's Markov step over a shortlist: each candidate's corrected score as Phase 7's folded head computes it, and the largest |
//! | `copy_words_u32` | `dst[dst_off + i] = src[src_off + i]` (32-bit words) |
//! | `conv_commit_src4_f32` | four short convolutions' states as a verified batch's first `m` rows leave them, read from the batch's own rows (no recorded history) |
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::integer_division,
    reason = "index arithmetic over shapes each wrapper checks first (every width far below u32, \
              each division exact or a group count)"
)]

use super::p5::LowBits;
use super::p6::LowBitBank6;
use super::p7::MAX_BATCH_ROWS;
use super::{
    BLOCK_THREADS, DeviceSlice, EntrySpec, GgmlQ8Matrix, parse_entries, ptx8, shape, u32_of,
};
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Buffer, Context, Function, KernelParam, LaunchDims, Module, Stream,
};

use KernelParam::{F32, Pointer as P, U32};

/// The Phase 8 module's PTX text.
pub const INKLING2_P8_PTX: ApprovedPtx = ApprovedPtx::new("inkling2-phase8", ptx8::TEXT_P8);

/// The most experts the active list holds (one a thread of the bucket's
/// block).
pub const MAX_ACTIVE_EXPERTS: usize = 256;

/// The most entries (routes) one bucket takes: a batch of
/// [`MAX_BATCH_ROWS`] tokens at eight routes each.
pub const MAX_BUCKET_ENTRIES: usize = 64;

/// Words of an active list: its count and one a possible expert.
pub const ACTIVE_WORDS: usize = 1 + MAX_ACTIVE_EXPERTS;

/// The most groups of 128 a verification w13 row takes (five steps of four
/// groups a lane), and a w2 row (three steps).
const W13_GROUPS_MAX: u32 = 20;
const W2_GROUPS_MAX: u32 = 12;

/// The widest folded Markov head the shortlist step reads (as Phase 7's).
const MARKOV_WIDTH: u32 = 256;

const W13V: &[KernelParam] = &[P, P, P, P, P, P, U32, U32, U32, U32, U32, F32, F32];
const W2V: &[KernelParam] = &[P, P, P, P, P, P, P, U32, U32, U32];

/// The entries of [`INKLING2_P8_PTX`], in source order. Loading refuses a
/// text whose own `.entry` lists differ.
pub const P8_ENTRIES: [EntrySpec; 9] = [
    EntrySpec {
        name: "moe_bucket_act_u32",
        params: &[P, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "moe_q3_w13_v_f32",
        params: W13V,
    },
    EntrySpec {
        name: "moe_q2_w13_v_f32",
        params: W13V,
    },
    EntrySpec {
        name: "moe_q3_w2_v_f32",
        params: W2V,
    },
    EntrySpec {
        name: "moe_q2_w2_v_f32",
        params: W2V,
    },
    EntrySpec {
        name: "head_topk_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "markov_short_argmax_f32",
        params: &[P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "copy_words_u32",
        params: &[P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "conv_commit_src4_f32",
        params: &[
            P, P, U32, U32, U32, P, P, U32, U32, U32, P, P, U32, U32, U32, P, P, U32, U32, U32,
            U32, U32, P,
        ],
    },
];

const BUCKET: usize = 0;
const W13_Q3: usize = 1;
const W13_Q2: usize = 2;
const W2_Q3: usize = 3;
const W2_Q2: usize = 4;
const TOPK: usize = 5;
const SHORT: usize = 6;
const COPY: usize = 7;
const COMMIT: usize = 8;

/// Threads of the top-K block.
// CUDA's most threads a block, the select's one block a row
const TOPK_THREADS: u32 = 1024;

/// The most candidates a row's top-K returns: one a thread of its block.
// TOPK_THREADS, the select's one candidate a thread
pub const MAX_SHORTLIST: usize = 1024;

/// Blocks a word copy launches at most (a grid-stride loop beyond).
// enough blocks to fill the card; longer copies loop
const COPY_BLOCKS: u32 = 1024;

fn dims(grid: [u32; 3], block: u32) -> LaunchDims {
    LaunchDims {
        grid,
        block: [block, 1, 1],
        shared_mem_bytes: 0,
    }
}

fn need(k: &'static str, what: &str, ok: bool) -> Result<(), Refusal> {
    if ok {
        Ok(())
    } else {
        Err(shape(k, format!("{what} past its buffer")))
    }
}

/// The loaded Phase 8 module and its functions.
#[derive(Debug)]
pub struct Inkling2P8Kernels {
    module: Module,
    f: Vec<Function>,
}

impl Inkling2P8Kernels {
    /// Check the module's `.entry` lists against [`P8_ENTRIES`], load it
    /// into `ctx` and bind every function with its parameter kinds.
    ///
    /// # Errors
    ///
    /// `Shape` when the text's entries differ; as [`Context::load_approved`]
    /// and [`Module::function_typed`].
    pub fn load(ctx: &Context) -> Result<Inkling2P8Kernels, Refusal> {
        let declared = parse_entries(INKLING2_P8_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = P8_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("ptx", "the .entry lists differ from P8_ENTRIES"));
        }
        let module = ctx.load_approved(&INKLING2_P8_PTX)?;
        let f = P8_ENTRIES
            .iter()
            .map(|e| module.function_typed(e.name, e.params.to_vec()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Inkling2P8Kernels { module, f })
    }

    /// The loaded module.
    #[must_use]
    pub const fn module(&self) -> &Module {
        &self.module
    }

    /// The functions, in [`P8_ENTRIES`] order.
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

    /// Group `entries` routes (`indices[i]`, entry `i`) by expert:
    /// `offs[e] ..offs[e + 1]` of `list`, each expert's entries in
    /// increasing `i`, and the experts with an entry compacted into
    /// `active` (`active[0]` their number, `active[1 + j]` the `j`-th's id |
    /// first entry `<< 8` | count `<< 16`).
    ///
    /// # Errors
    ///
    /// `Shape` for no entries or more than [`MAX_BUCKET_ENTRIES`], experts
    /// past 256, short or aliased operands; otherwise as a launch.
    pub fn bucket_act(
        &self,
        stream: &Stream,
        indices: &DeviceSlice<u32>,
        (entries, experts): (usize, usize),
        (offs, list, active): (&DeviceSlice<u32>, &DeviceSlice<u32>, &DeviceSlice<u32>),
    ) -> Result<(), Refusal> {
        let k = "bucket_act";
        if experts == 0
            || experts > MAX_ACTIVE_EXPERTS
            || entries == 0
            || entries > MAX_BUCKET_ENTRIES
        {
            return Err(shape(k, format!("{entries} entries of {experts} experts")));
        }
        need(k, "indices", indices.len() >= entries)?;
        need(k, "offs", offs.len() > experts)?;
        need(k, "list", list.len() >= entries)?;
        need(k, "active", active.len() > experts)?;
        let all = [indices, offs, list, active];
        for (i, a) in all.iter().enumerate() {
            if all[i + 1..].iter().any(|b| a.is_same(b)) {
                return Err(shape(k, "operands alias"));
            }
        }
        let args = [
            indices.arg(),
            offs.arg(),
            list.arg(),
            active.arg(),
            Arg::U32(u32_of(entries)?),
            Arg::U32(u32_of(experts)?),
        ];
        self.go(BUCKET, stream, dims([1, 1, 1], BLOCK_THREADS), &args)
    }

    /// Phase 6's `moe_w13_situ` for a batch's routes over
    /// [`Self::bucket_act`]'s active experts: `act[i ffn + r]` for entry `i`
    /// (token `i / top_k`'s x at `x + token x_ts`), bit for bit the decode
    /// step's.
    ///
    /// # Errors
    ///
    /// `Shape` for a bank of odd rows, rows of more than 20 groups,
    /// operands past their buffers or `act` aliasing `x`; otherwise as a
    /// launch.
    pub fn moe_w13_v(
        &self,
        stream: &Stream,
        bank: &LowBitBank6,
        (list, active): (&DeviceSlice<u32>, &DeviceSlice<u32>),
        (x, x_ts): (&DeviceSlice<f32>, usize),
        act: &DeviceSlice<f32>,
        (top_k, n): (usize, usize),
        (gate_cap, up_cap): (f32, f32),
    ) -> Result<(), Refusal> {
        let k = "moe_w13_v";
        if n == 0 || n > MAX_BATCH_ROWS {
            return Err(shape(k, format!("{n} rows (1 to {MAX_BATCH_ROWS})")));
        }
        let (experts, rows, kk) = bank.dims();
        if !rows.is_multiple_of(2)
            || top_k == 0
            || top_k > experts as usize
            || experts as usize > MAX_ACTIVE_EXPERTS
            || n * top_k > MAX_BUCKET_ENTRIES
            || kk / 128 > W13_GROUPS_MAX
            || !kk.is_multiple_of(128)
        {
            return Err(shape(
                k,
                "a w13 bank of odd rows or long rows, or a top_k past its experts",
            ));
        }
        let ffn = rows / 2;
        need(k, "list", list.len() >= n * top_k)?;
        need(k, "active", active.len() > experts as usize)?;
        need(
            k,
            "x",
            (n - 1)
                .checked_mul(x_ts)
                .and_then(|a| a.checked_add(kk as usize))
                .is_some_and(|end| end <= x.len()),
        )?;
        need(k, "act", act.len() >= n * top_k * ffn as usize)?;
        if act.is_same(x) {
            return Err(shape(k, "act aliases x"));
        }
        let (qw, sb) = bank.device_words();
        let args = [
            qw.arg(),
            sb.arg(),
            list.arg(),
            active.arg(),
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
        // A block for each active slot there can be (at most one a route).
        let slots = experts.min(u32_of(n * top_k)?);
        self.go(
            f,
            stream,
            dims([ffn.div_ceil(8), slots, 1], BLOCK_THREADS),
            &args,
        )
    }

    /// Phase 6's `moe_q*_w2_part` for a batch's routes over
    /// [`Self::bucket_act`]'s active experts: `partial[i hidden + c]`, entry
    /// `i`'s weighted down row, bit for bit the decode step's partial of
    /// that route.
    ///
    /// # Errors
    ///
    /// `Shape` for rows of more than 12 groups, operands past their buffers
    /// or `partial` aliasing an operand; otherwise as a launch.
    pub fn moe_w2_v(
        &self,
        stream: &Stream,
        bank: &LowBitBank6,
        (list, active): (&DeviceSlice<u32>, &DeviceSlice<u32>),
        (weights, act): (&DeviceSlice<f32>, &DeviceSlice<f32>),
        partial: &DeviceSlice<f32>,
        entries: usize,
    ) -> Result<(), Refusal> {
        self.moe_w2_v_by(
            None,
            stream,
            bank,
            (list, active),
            (weights, act),
            partial,
            entries,
        )
    }

    /// [`Self::moe_w2_v`] with a `q3` bank run by `q3` when given (a kernel
    /// of `moe_q3_w2_v_f32`'s parameters, grid and block, and every value:
    /// Phase 9's `moe_q3_w2_v9_f32`); a `q2` bank always by Phase 8's.
    ///
    /// # Errors
    ///
    /// As [`Self::moe_w2_v`].
    pub fn moe_w2_v_by(
        &self,
        q3: Option<&Function>,
        stream: &Stream,
        bank: &LowBitBank6,
        (list, active): (&DeviceSlice<u32>, &DeviceSlice<u32>),
        (weights, act): (&DeviceSlice<f32>, &DeviceSlice<f32>),
        partial: &DeviceSlice<f32>,
        entries: usize,
    ) -> Result<(), Refusal> {
        let k = "moe_w2_v";
        let (experts, rows, kk) = bank.dims();
        if entries == 0
            || entries > MAX_BUCKET_ENTRIES
            || experts as usize > MAX_ACTIVE_EXPERTS
            || kk / 128 > W2_GROUPS_MAX
            || !kk.is_multiple_of(128)
        {
            return Err(shape(
                k,
                format!("{entries} entries of {experts} experts, k {kk}"),
            ));
        }
        need(k, "list", list.len() >= entries)?;
        need(k, "active", active.len() > experts as usize)?;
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
            list.arg(),
            active.arg(),
            weights.arg(),
            act.arg(),
            partial.arg(),
            Arg::U32(experts),
            Arg::U32(rows),
            Arg::U32(kk),
        ];
        let slots = experts.min(u32_of(entries)?);
        let d = dims([rows.div_ceil(32), slots, 1], BLOCK_THREADS);
        match (bank.bits(), q3) {
            (LowBits::Q3, Some(f)) => f.launch_dims(Some(stream), d, &args),
            (LowBits::Q3, None) => self.go(W2_Q3, stream, d, &args),
            (LowBits::Q2, _) => self.go(W2_Q2, stream, d, &args),
        }
    }

    /// The indices of each row's `kk` largest logits: row `t < ntok` (at
    /// `logits + t l_ts`, `rows` wide; each logit plus `bias[i]` when a bias
    /// is given) into `cand[t c_ts ..+ kk]`, in no particular order (NaN the
    /// lowest).
    ///
    /// # Errors
    ///
    /// `Shape` for no rows, more than [`MAX_BATCH_ROWS`], `kk` of 0, past
    /// `rows`, past [`MAX_SHORTLIST`] or past `c_ts`, a bias of another
    /// length, operands past their buffers or `cand` aliasing `logits`;
    /// otherwise as a launch.
    pub fn head_topk(
        &self,
        stream: &Stream,
        (logits, l_ts): (&DeviceSlice<f32>, usize),
        (rows, bias): (usize, Option<&DeviceSlice<f32>>),
        (cand, c_ts): (&DeviceSlice<u32>, usize),
        kk: usize,
        ntok: usize,
    ) -> Result<(), Refusal> {
        let k = "head_topk";
        if ntok == 0 || ntok > MAX_BATCH_ROWS || kk == 0 || kk > rows || kk > MAX_SHORTLIST {
            return Err(shape(k, format!("{ntok} rows, {kk} of {rows}")));
        }
        if kk > c_ts || rows > l_ts {
            return Err(shape(k, "strides narrower than the rows"));
        }
        if bias.is_some_and(|b| b.len() != rows) {
            return Err(shape(k, "a bias of another length"));
        }
        need(k, "logits", (ntok - 1) * l_ts + rows <= logits.len())?;
        need(k, "cand", (ntok - 1) * c_ts + kk <= cand.len())?;
        if cand.is_same(logits) {
            return Err(shape(k, "cand aliases logits"));
        }
        let args = [
            logits.arg(),
            bias.unwrap_or(logits).arg(),
            cand.arg(),
            Arg::U32(u32_of(rows)?),
            Arg::U32(u32_of(l_ts)?),
            Arg::U32(u32_of(c_ts)?),
            Arg::U32(u32_of(kk)?),
            Arg::U32(u32_of(ntok)?),
            Arg::U32(u32::from(bias.is_some())),
        ];
        self.go(
            TOPK,
            stream,
            dims([u32_of(ntok)?, 1, 1], TOPK_THREADS),
            &args,
        )
    }

    /// One step of the drafter's Markov selector over a shortlist: the
    /// corrected score `base[base_off + r] + bias[r] + w2[r] latent` of each
    /// candidate `r = cand[cand_off + j]` (`j < ncand`), as Phase 7's
    /// `markov_head` computes it, and the largest (a tie the lower row) into
    /// `toks[at]` and `tok_logit[at]`.
    ///
    /// # Errors
    ///
    /// `Shape` for a folded head not 256 wide, no candidates, operands of
    /// other lengths or past their buffers; otherwise as a launch.
    pub fn markov_short(
        &self,
        stream: &Stream,
        (w2, bias): (&GgmlQ8Matrix, &DeviceSlice<f32>),
        (base, base_off): (&DeviceSlice<f32>, usize),
        latent: &DeviceSlice<f32>,
        (cand, cand_off, ncand): (&DeviceSlice<u32>, usize, usize),
        (toks, tok_logit): (&DeviceSlice<u32>, &DeviceSlice<f32>),
        at: usize,
    ) -> Result<(), Refusal> {
        let args = Self::markov_short_args(
            (w2, bias),
            (base, base_off),
            latent,
            (cand, cand_off, ncand),
            (toks, tok_logit),
            at,
        )?;
        self.go(SHORT, stream, dims([1, 1, 1], BLOCK_THREADS), &args)
    }

    /// [`Self::markov_short`]'s checked arguments (one block of
    /// [`BLOCK_THREADS`]; Phase 11's runner-up twin appends its output).
    ///
    /// # Errors
    ///
    /// As [`Self::markov_short`].
    pub(super) fn markov_short_args<'a>(
        (w2, bias): (&'a GgmlQ8Matrix, &'a DeviceSlice<f32>),
        (base, base_off): (&'a DeviceSlice<f32>, usize),
        latent: &'a DeviceSlice<f32>,
        (cand, cand_off, ncand): (&'a DeviceSlice<u32>, usize, usize),
        (toks, tok_logit): (&'a DeviceSlice<u32>, &'a DeviceSlice<f32>),
        at: usize,
    ) -> Result<Vec<Arg<'a>>, Refusal> {
        let k = "markov_short";
        let rows = w2.rows as usize;
        if w2.k != MARKOV_WIDTH
            || latent.len() != MARKOV_WIDTH as usize
            || bias.len() != rows
            || ncand == 0
            || ncand > MAX_SHORTLIST
        {
            return Err(shape(k, "a folded head of another shape, or no candidates"));
        }
        need(k, "base", base_off + rows <= base.len())?;
        need(k, "cand", cand_off + ncand <= cand.len())?;
        need(k, "toks", at < toks.len() && at < tok_logit.len())?;
        let args = [
            w2.qs.arg(),
            w2.d.arg(),
            bias.arg(),
            base.arg(),
            latent.arg(),
            cand.arg(),
            toks.arg(),
            tok_logit.arg(),
            Arg::U32(w2.rows),
            Arg::U32(u32_of(base_off)?),
            Arg::U32(u32_of(cand_off)?),
            Arg::U32(u32_of(ncand)?),
            Arg::U32(u32_of(at)?),
        ];
        Ok(args.to_vec())
    }

    /// `dst[dst_off + i] = src[src_off + i]` for `i < n` 32-bit words (`src`
    /// and `dst` may be one buffer when the ranges do not overlap).
    ///
    /// # Errors
    ///
    /// `Shape` for ranges past their buffers or overlapping; otherwise as a
    /// launch.
    pub fn copy_words(
        &self,
        stream: &Stream,
        (src, src_off): (&Buffer, usize),
        (dst, dst_off): (&Buffer, usize),
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "copy_words";
        if n == 0 {
            return Ok(());
        }
        let fits = |b: &Buffer, off: usize| {
            off.checked_add(n)
                .and_then(|end| end.checked_mul(4))
                .is_some_and(|bytes| bytes <= b.bytes())
        };
        need(k, "src", fits(src, src_off))?;
        need(k, "dst", fits(dst, dst_off))?;
        let bytes = n.checked_mul(4).ok_or(Refusal::Size)?;
        let src_byte_off = src_off.checked_mul(4).ok_or(Refusal::Size)?;
        let dst_byte_off = dst_off.checked_mul(4).ok_or(Refusal::Size)?;
        if src.overlaps(src_byte_off, bytes, dst, dst_byte_off, bytes) {
            return Err(shape(k, "overlapping ranges"));
        }
        let blocks = u32_of(n.div_ceil(BLOCK_THREADS as usize))?.min(COPY_BLOCKS);
        let args = [
            Arg::Buffer(src),
            Arg::Buffer(dst),
            Arg::U32(u32_of(src_off)?),
            Arg::U32(u32_of(dst_off)?),
            Arg::U32(u32_of(n)?),
        ];
        self.go(COPY, stream, dims([blocks, 1, 1], BLOCK_THREADS), &args)
    }

    /// Four short convolutions' states as the first `accepted[0]` rows of a
    /// verified batch leave them, read from the batch's own rows: each
    /// `(src, src_ts, src_off, state, width)`'s state (`[taps - 1, width]`)
    /// becomes rows `m ..m + taps - 1` of (its rows, then `src`'s rows `t <
    /// nmax` at `t src_ts + src_off`), as `m` decode steps leave it.
    ///
    /// # Errors
    ///
    /// `Shape` for no taps, `nmax` outside `1..=8`, a state of another
    /// length, rows past their buffers or a state aliasing its rows;
    /// otherwise as a launch.
    pub fn conv_commit_src4(
        &self,
        stream: &Stream,
        convs: [ConvRows<'_>; 4],
        (taps, nmax): (usize, usize),
        accepted: &DeviceSlice<u32>,
    ) -> Result<(), Refusal> {
        let (args, d) = Self::conv_commit_args(convs, (taps, nmax), accepted)?;
        self.go(COMMIT, stream, d, &args)
    }

    /// [`Self::conv_commit_src4`]'s checked arguments and grid, `last` its
    /// final pointer (the accepted count, or Phase 11's accepted path).
    ///
    /// # Errors
    ///
    /// As [`Self::conv_commit_src4`].
    pub(super) fn conv_commit_args<'a>(
        convs: [ConvRows<'a>; 4],
        (taps, nmax): (usize, usize),
        accepted: &'a DeviceSlice<u32>,
    ) -> Result<(Vec<Arg<'a>>, LaunchDims), Refusal> {
        let k = "conv_commit_src4";
        if taps < 2 || nmax == 0 || nmax > MAX_BATCH_ROWS || accepted.is_empty() {
            return Err(shape(k, "no taps, no rows or no accepted count"));
        }
        let mut args = Vec::with_capacity(23);
        let mut widest = 0_u32;
        for c in convs {
            let end = (nmax - 1)
                .checked_mul(c.src_ts)
                .and_then(|a| a.checked_add(c.src_off))
                .and_then(|a| a.checked_add(c.width));
            if c.width == 0
                || c.state.len() != (taps - 1) * c.width
                || end.is_none_or(|e| e > c.src.len())
                || c.src.is_same(c.state)
            {
                return Err(shape(k, "rows and a state of other lengths"));
            }
            let w = u32_of(c.width)?;
            widest = widest.max(w);
            args.extend([
                c.src.arg(),
                c.state.arg(),
                Arg::U32(u32_of(c.src_ts)?),
                Arg::U32(u32_of(c.src_off)?),
                Arg::U32(w),
            ]);
        }
        args.extend([
            Arg::U32(u32_of(taps)?),
            Arg::U32(u32_of(nmax)?),
            accepted.arg(),
        ]);
        Ok((
            args,
            dims([widest.div_ceil(BLOCK_THREADS), 4, 1], BLOCK_THREADS),
        ))
    }
}

/// One short convolution's operands for [`Inkling2P8Kernels::conv_commit_src4`]:
/// the batch's rows (row `t` at `t src_ts + src_off`, `width` wide) and the
/// state they advance.
#[derive(Clone, Copy, Debug)]
pub struct ConvRows<'a> {
    /// The batch's rows.
    pub src: &'a DeviceSlice<f32>,
    /// Floats between two rows.
    pub src_ts: usize,
    /// The first row's offset.
    pub src_off: usize,
    /// The state (`[taps - 1, width]`).
    pub state: &'a DeviceSlice<f32>,
    /// The channels.
    pub width: usize,
}
