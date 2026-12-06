//! Inkling2's Phase 11 kernels ([`INKLING2_P11_PTX`], a module of its own,
//! so every earlier text stays exactly as reviewed) and their typed,
//! length-checked launch wrappers ([`Inkling2P11Kernels`]): tree
//! speculation's verification and commit on the device, and the drafter's
//! runner-up.
//!
//! | kernel | operation |
//! |---|---|
//! | `qkv_post_tree_f32` | Phase 6p's `qkv_post_tok_f32` with each row at its depth past the anchor (its `tau`) and its K and V short convolutions along its own ancestor chain |
//! | `conv_res_tree_f32` | Phase 6p's `conv_res_tok_f32` (the residual convolutions) along each row's own chain |
//! | `rel_attn_decode_q8_splitk_tree_f32`, `rel_attn_decode_q4_splitk_tree_f32` | Phase 10's shared-KV verification attention with each row at its depth, reading the keys at and past the anchor from its ancestors' rows |
//! | `conv_commit_tree4_f32` | Phase 8's `conv_commit_src4_f32` with each new state row read from the accepted path ([`TreeCommit::conv_tail`]) |
//! | `markov_short_top2_f32` | Phase 8's `markov_short_argmax_f32` (the same choice), and the runner-up and the shortlist's mass |
//! | `kv_relocate_rows_u32` | a cache's accepted rows moved down to contiguous positions ([`TreeCommit::kv_moves`]) |
//! | `rows_relocate_f32` | a batch buffer's accepted rows moved down to rows 0.. (the drafter's taps) |
//!
//! The five tree kernels are their source kernels with only a row's
//! position, a tap's source row and a key's cache slot read from the
//! layout ([`tree_words`]); every other instruction is the source's, in its
//! order, so a row on the accepted path computes what the decode step at
//! its position computes, bit for bit (`tests11.rs`).
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "index arithmetic over a tree of at most eight rows and shapes each wrapper checks first"
)]

use super::p5::{CursorAttention, DecodeCursor, KvRef};
use super::p6::{ConvResidual, QkvPost};
use super::p6p::Inkling2P6pKernels;
use super::p7::BatchSplit;
use super::p8::{ConvRows, Inkling2P8Kernels};
use super::p10::Inkling2P10Kernels;
use super::ptx11;
use super::tree::{
    CONV_TAPS, DraftStep, DraftTree, LAYOUT_WORDS, MAX_TREE_NODES, STATE_TAPS, SplitPolicy,
    TreeCommit, TreeLayout, TreeRefusal, plan_tree, split_depth,
};
use super::{DeviceSlice, EntrySpec, GgmlQ8Matrix, parse_entries, shape, u32_of};
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};

use KernelParam::{F32, Pointer as P, U32};

/// The Phase 11 module's PTX text.
pub const INKLING2_P11_PTX: ApprovedPtx = ApprovedPtx::new("inkling2-phase11", ptx11::TEXT_P11);

/// Words of a tree's device layout: [`TreeLayout::words`] (the masks, the
/// depths, the convolution sources), then each row's ancestors by depth
/// ([`tree_words`]).
pub const TREE_WORDS: usize = LAYOUT_WORDS + MAX_TREE_NODES;

/// Words of a commit's moves: the anchor's position, the rows kept, then
/// each kept row's source row ([`move_words`]).
pub const MOVE_WORDS: usize = 2 + MAX_TREE_NODES;

/// The entries of [`INKLING2_P11_PTX`], in source order. Loading refuses a
/// text whose own `.entry` lists differ.
pub const P11_ENTRIES: [EntrySpec; 8] = [
    EntrySpec {
        name: "qkv_post_tree_f32",
        params: &[
            P, P, P, P, P, P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32,
            U32, U32, U32, U32, U32, U32, U32, F32, F32, F32, U32, P,
        ],
    },
    EntrySpec {
        name: "conv_res_tree_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32, U32, U32, P],
    },
    EntrySpec {
        name: "rel_attn_decode_q8_splitk_tree_f32",
        params: &[
            P, P, P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, F32, U32, U32, U32,
            U32, U32, U32, U32, P,
        ],
    },
    EntrySpec {
        name: "rel_attn_decode_q4_splitk_tree_f32",
        params: &[
            P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, F32, U32, U32, U32, U32,
            U32, U32, U32, P,
        ],
    },
    EntrySpec {
        name: "conv_commit_tree4_f32",
        params: &[
            P, P, U32, U32, U32, P, P, U32, U32, U32, P, P, U32, U32, U32, P, P, U32, U32, U32,
            U32, U32, P,
        ],
    },
    EntrySpec {
        name: "markov_short_top2_f32",
        params: &[P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, P],
    },
    EntrySpec {
        name: "kv_relocate_rows_u32",
        params: &[
            P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32, P,
        ],
    },
    EntrySpec {
        name: "rows_relocate_f32",
        params: &[P, U32, U32, U32, P],
    },
];

const QKV_TREE: usize = 0;
const CONV_RES_TREE: usize = 1;
const ATTN_Q8_TREE: usize = 2;
const ATTN_Q4_TREE: usize = 3;
const COMMIT_TREE: usize = 4;
const SHORT_TOP2: usize = 5;
const KV_RELOCATE: usize = 6;
const ROWS_RELOCATE: usize = 7;

/// Threads a block of the relocations and the selector step.
const THREADS: u32 = 256;

/// Words a selector step's runner-up record takes: the runner-up's row,
/// the best score, the runner-up's score and the shortlist's mass.
pub const TOP2_WORDS: usize = 4;

/// The KV arrays a cache relocation moves at most (a `q8_0` ring's six).
const KV_ARRAYS: usize = 6;

/// A tree's device layout: [`TreeLayout::words`], then for each row its
/// ancestors by depth (row `i`'s ancestor at depth `d`, itself at its own
/// depth, in bits `4 d .. 4 d + 2`; rows past the tree 0). The attention
/// reads a key at the anchor's position plus `d` from that row.
#[must_use]
pub fn tree_words(layout: &TreeLayout) -> [u32; TREE_WORDS] {
    let mut w = [0_u32; TREE_WORDS];
    w[..LAYOUT_WORDS].copy_from_slice(&layout.words());
    for i in 0..layout.n.min(MAX_TREE_NODES) {
        let mut chain = 0_u32;
        for j in 0..=i {
            if layout.anc_mask[i] >> j & 1 == 1 {
                let d = layout.pos_off[j].min(7);
                chain |= u32::try_from(j).unwrap_or(0) << (4 * d);
            }
        }
        w[LAYOUT_WORDS + i] = chain;
    }
    w
}

/// A commit's moves for the relocations: the anchor's position, the rows
/// kept, then each kept row's source row (`dst` is its index; the rest
/// their own index, moving nothing).
///
/// # Errors
///
/// `Shape` for more kept rows than a tree holds, a source before its
/// destination, or a position past `u32`.
pub fn move_words(anchor: usize, c: &TreeCommit) -> Result<[u32; MOVE_WORDS], Refusal> {
    let k = "tree moves";
    if c.kv_moves.is_empty() || c.kv_moves.len() > MAX_TREE_NODES {
        return Err(shape(k, "no rows or more than a tree's"));
    }
    let mut w = [0_u32; MOVE_WORDS];
    w[0] = u32_of(anchor)?;
    w[1] = u32_of(c.kv_moves.len())?;
    for d in 0..MAX_TREE_NODES {
        w[2 + d] = u32_of(d)?;
    }
    for (i, &(src, dst)) in c.kv_moves.iter().enumerate() {
        if dst != i || src < dst || src >= MAX_TREE_NODES {
            return Err(shape(k, format!("a move {src} -> {dst} at {i}")));
        }
        w[2 + dst] = u32_of(src)?;
    }
    Ok(w)
}

/// A commit's convolution tail as the commit kernel reads it (two's
/// complement: a batch row, or `-1..-3` the old state's).
#[must_use]
pub fn tail_words(c: &TreeCommit) -> [u32; STATE_TAPS] {
    c.conv_tail.map(i32::cast_unsigned)
}

/// Whether the commit keeps rows `0..kept` (the accepted path the batch's
/// first rows, as a linear draft's): nothing to move, the linear commit's.
#[must_use]
pub fn is_prefix(c: &TreeCommit) -> bool {
    c.accepted_rows.iter().enumerate().all(|(i, &r)| r == i)
}

/// Whether `tree` is a chain in row order (each node's parent the node
/// before it): its layout is a linear batch's, so the linear verification
/// computes it.
#[must_use]
pub fn is_chain(tree: &DraftTree) -> bool {
    (1..tree.len()).all(|i| tree.parent(i) == Some(i - 1))
}

/// A round's tree, main path first: [`plan_tree`]'s nodes for `policy`
/// (the main path of the drafter's top choices, `steps`, and the branch
/// from the runner-up at the split depth [`split_depth`] picks, continued
/// by `branches[depth - 1]`), laid out with the main path's nodes in rows
/// `1..` and the branch's after them, so a round whose main path wins keeps
/// rows `0..k` and moves nothing. Returns the tree and its main path's
/// nodes.
///
/// # Errors
///
/// As [`plan_tree`]; `Plan` for a split depth without its branch.
pub fn plan_main_first(
    anchor: u32,
    steps: &[DraftStep],
    branches: &[Vec<(u32, f32)>],
    policy: SplitPolicy,
) -> Result<(DraftTree, usize), TreeRefusal> {
    let branch: &[(u32, f32)] = match split_depth(steps, policy)? {
        Some(d) => branches
            .get(d)
            .map(Vec::as_slice)
            .ok_or(TreeRefusal::Plan("a split depth without its branch"))?,
        None => &[],
    };
    let planned = plan_tree(anchor, steps, branch, policy)?;
    // The planned tree's main path: from the anchor, the child carrying
    // each step's top choice (a branch's first token is the runner-up, never
    // the top choice, so the walk never leaves the main path).
    let mut main = vec![0_usize];
    for s in steps {
        let Some(c) = planned.child_with(main[main.len() - 1], s.top1) else {
            break;
        };
        main.push(c);
    }
    let rest: Vec<usize> = (1..planned.len()).filter(|i| !main.contains(i)).collect();
    let order: Vec<usize> = main.iter().copied().chain(rest).collect();
    let mut row_of = [0_usize; MAX_TREE_NODES];
    for (row, &node) in order.iter().enumerate() {
        row_of[node] = row;
    }
    let tokens: Vec<u32> = order.iter().filter_map(|&i| planned.token(i)).collect();
    let parents: Vec<Option<usize>> = order
        .iter()
        .map(|&i| planned.parent(i).map(|p| row_of[p]))
        .collect();
    Ok((DraftTree::from_parents(&tokens, &parents)?, main.len() - 1))
}

/// A selector step's probabilities from its runner-up record `(row2, best,
/// s2, mass)`: the top choice's `1 / mass` and the runner-up's
/// `e^(s2 - best) / mass` (both 0 for a mass that is not a positive
/// number), over the shortlist.
#[must_use]
pub fn step_probabilities(record: [u32; TOP2_WORDS]) -> (f32, f32) {
    let (best, s2, mass) = (
        f32::from_bits(record[1]),
        f32::from_bits(record[2]),
        f32::from_bits(record[3]),
    );
    if !(mass.is_finite() && mass >= 1.0) {
        return (0.0, 0.0);
    }
    let p1 = (1.0 / mass).clamp(0.0, 1.0);
    let p2 = ((s2 - best).exp() / mass).clamp(0.0, 1.0);
    (p1, if p2.is_finite() { p2 } else { 0.0 })
}

/// The loaded Phase 11 module and its eight functions.
#[derive(Debug)]
pub struct Inkling2P11Kernels {
    module: Module,
    f: Vec<Function>,
}

fn need(k: &'static str, what: &str, ok: bool) -> Result<(), Refusal> {
    if ok {
        Ok(())
    } else {
        Err(shape(k, format!("{what} past its buffer")))
    }
}

fn layout(k: &'static str, tree: &DeviceSlice<u32>, n: usize) -> Result<(), Refusal> {
    if n == 0 || n > MAX_TREE_NODES {
        return Err(shape(k, format!("a tree of {n} rows")));
    }
    need(k, "the tree layout", tree.len() >= TREE_WORDS)
}

impl Inkling2P11Kernels {
    /// Load the module and resolve every entry, refusing a text whose
    /// entries differ from [`P11_ENTRIES`].
    ///
    /// # Errors
    ///
    /// `Shape` for differing entries; as [`Context::load_approved`] and
    /// the function lookups.
    pub fn load(ctx: &Context) -> Result<Inkling2P11Kernels, Refusal> {
        let declared = parse_entries(INKLING2_P11_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = P11_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("ptx", "the .entry lists differ from P11_ENTRIES"));
        }
        let module = ctx.load_approved(&INKLING2_P11_PTX)?;
        let f = P11_ENTRIES
            .iter()
            .map(|e| module.function_typed(e.name, e.params.to_vec()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Inkling2P11Kernels { module, f })
    }

    /// The loaded module.
    #[must_use]
    pub const fn module(&self) -> &Module {
        &self.module
    }

    /// Every function, in [`P11_ENTRIES`] order.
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

    /// [`Inkling2P6pKernels::qkv_post_tok`] for a tree's `n` rows: row `t`
    /// at its depth past the anchor (its global layers' `tau`) and its K and
    /// V convolutions over its own ancestors (`tree`, [`tree_words`]).
    ///
    /// # Errors
    ///
    /// `Shape` for taps other than [`CONV_TAPS`], more rows than a tree or
    /// a short layout; as [`Inkling2P6pKernels::qkv_post_tok`].
    pub fn qkv_post_tree(
        &self,
        stream: &Stream,
        p: QkvPost<'_>,
        n: usize,
        proj_ts: usize,
        tree: &DeviceSlice<u32>,
    ) -> Result<(), Refusal> {
        let k = "qkv_post_tree";
        layout(k, tree, n)?;
        if p.taps != CONV_TAPS {
            return Err(shape(
                k,
                format!("{} taps (the tree's {CONV_TAPS})", p.taps),
            ));
        }
        let (mut args, d) = Inkling2P6pKernels::qkv_post_args(p, n, proj_ts)?;
        args.push(tree.arg());
        self.go(QKV_TREE, stream, d, &args)
    }

    /// [`Inkling2P6pKernels::conv_res_tok`] for a tree's `n` rows, each
    /// row's window along its own ancestors.
    ///
    /// # Errors
    ///
    /// As [`Self::qkv_post_tree`] and [`Inkling2P6pKernels::conv_res_tok`].
    pub fn conv_res_tree(
        &self,
        stream: &Stream,
        (y, y_ts): (&DeviceSlice<f32>, usize),
        c: ConvResidual<'_>,
        (hidden, n, arena_ts): (usize, usize, usize),
        tree: &DeviceSlice<u32>,
    ) -> Result<(), Refusal> {
        let k = "conv_res_tree";
        layout(k, tree, n)?;
        if c.taps != CONV_TAPS {
            return Err(shape(
                k,
                format!("{} taps (the tree's {CONV_TAPS})", c.taps),
            ));
        }
        let (mut args, d) = Inkling2P6pKernels::conv_res_args((y, y_ts), c, hidden, n, arena_ts)?;
        args.push(tree.arg());
        self.go(CONV_RES_TREE, stream, d, &args)
    }

    /// [`Inkling2P10Kernels::attn_tok`] for a tree's `n` rows: row `t` at
    /// sequence length `cursor[1] + depth`, reading the key at the anchor's
    /// position plus `d` from its ancestor at depth `d`.
    ///
    /// # Errors
    ///
    /// As [`Self::qkv_post_tree`] and [`Inkling2P10Kernels::attn_tok`].
    pub fn attn_tree(
        &self,
        stream: &Stream,
        (q, q_ts): (&DeviceSlice<f32>, usize),
        cache: KvRef<'_>,
        (rel, rel_ts): (&DeviceSlice<f32>, usize),
        split: &BatchSplit,
        s: CursorAttention,
        (cursor, n): (&DecodeCursor, usize),
        tree: &DeviceSlice<u32>,
    ) -> Result<(), Refusal> {
        layout("attn_tree", tree, n)?;
        let (q8, mut args, d) = Inkling2P10Kernels::attn_tok_args(
            (q, q_ts),
            cache,
            (rel, rel_ts),
            split,
            s,
            (cursor, n, 1),
        )?;
        args.push(tree.arg());
        self.go(
            if q8 { ATTN_Q8_TREE } else { ATTN_Q4_TREE },
            stream,
            d,
            &args,
        )
    }

    /// [`Inkling2P8Kernels::conv_commit_src4`] for a verified tree: each new
    /// state row read from `tail` ([`tail_words`]: a row of the batch, or
    /// the old state's) instead of from the first `accepted` rows.
    ///
    /// # Errors
    ///
    /// `Shape` for a tail shorter than [`STATE_TAPS`] or taps other than
    /// [`CONV_TAPS`]; as [`Inkling2P8Kernels::conv_commit_src4`].
    pub fn conv_commit_tree4(
        &self,
        stream: &Stream,
        convs: [ConvRows<'_>; 4],
        (taps, nmax): (usize, usize),
        tail: &DeviceSlice<u32>,
    ) -> Result<(), Refusal> {
        let k = "conv_commit_tree4";
        if taps != CONV_TAPS {
            return Err(shape(k, format!("{taps} taps (the tree's {CONV_TAPS})")));
        }
        need(k, "the tail", tail.len() >= STATE_TAPS)?;
        let (args, d) = Inkling2P8Kernels::conv_commit_args(convs, (taps, nmax), tail)?;
        self.go(COMMIT_TREE, stream, d, &args)
    }

    /// [`Inkling2P8Kernels::markov_short`] (the same top choice into
    /// `toks[at]` and `tok_logit[at]`), and its runner-up record (row, best
    /// score, runner-up score, the shortlist's mass `sum e^(s - best)`) into
    /// `top2[4 at ..]`.
    ///
    /// # Errors
    ///
    /// `Shape` for a record past `top2`; as
    /// [`Inkling2P8Kernels::markov_short`].
    pub fn markov_short_top2(
        &self,
        stream: &Stream,
        (w2, bias): (&GgmlQ8Matrix, &DeviceSlice<f32>),
        (base, base_off): (&DeviceSlice<f32>, usize),
        latent: &DeviceSlice<f32>,
        (cand, cand_off, ncand): (&DeviceSlice<u32>, usize, usize),
        (toks, tok_logit): (&DeviceSlice<u32>, &DeviceSlice<f32>),
        at: usize,
        top2: &DeviceSlice<u32>,
    ) -> Result<(), Refusal> {
        need(
            "markov_short_top2",
            "the record",
            (at + 1) * TOP2_WORDS <= top2.len(),
        )?;
        let mut args = Inkling2P8Kernels::markov_short_args(
            (w2, bias),
            (base, base_off),
            latent,
            (cand, cand_off, ncand),
            (toks, tok_logit),
            at,
        )?;
        args.push(top2.arg());
        self.go(SHORT_TOP2, stream, LaunchDims::linear(1, THREADS), &args)
    }

    /// Move a cache's kept rows down to contiguous positions, in place:
    /// `moves` ([`move_words`]) row `src_d` past the anchor to row `d`, every
    /// head, K and V.
    ///
    /// # Errors
    ///
    /// `Shape` for short moves or a cache array shorter than its rows; as
    /// the launch.
    pub fn kv_relocate(
        &self,
        stream: &Stream,
        cache: KvRef<'_>,
        moves: &DeviceSlice<u32>,
    ) -> Result<(), Refusal> {
        let k = "kv_relocate";
        need(k, "the moves", moves.len() >= MOVE_WORDS)?;
        let (heads, cap) = cache.dims();
        let rows = heads as usize * cap as usize;
        // Each array and its words a (head, slot) row.
        let arrays: Vec<(&crate::ffi::cuda::Buffer, usize)> = match cache {
            KvRef::Q8(c) => vec![
                (c.k.q.buffer(), 32),
                (c.k.scales.buffer(), 1),
                (c.k.biases.buffer(), 1),
                (c.v.q.buffer(), 32),
                (c.v.scales.buffer(), 1),
                (c.v.biases.buffer(), 1),
            ],
            KvRef::Q4(c) => {
                let [kq, ks, vq, vs] = c.words();
                vec![
                    (kq.buffer(), 16),
                    (ks.buffer(), 2),
                    (vq.buffer(), 16),
                    (vs.buffer(), 2),
                ]
            }
        };
        let mut widest = 0;
        for &(b, w) in &arrays {
            need(k, "a cache array", b.bytes() >= rows * w * 4)?;
            widest = widest.max(w);
        }
        let first = arrays[0].0;
        let mut args: Vec<Arg<'_>> = (0..KV_ARRAYS)
            .map(|i| Arg::Buffer(arrays.get(i).map_or(first, |a| a.0)))
            .collect();
        for i in 0..KV_ARRAYS {
            args.push(Arg::U32(u32_of(arrays.get(i).map_or(0, |a| a.1))?));
        }
        args.extend([
            Arg::U32(u32_of(arrays.len())?),
            Arg::U32(heads),
            Arg::U32(cap),
            moves.arg(),
        ]);
        let grid = u32_of((heads as usize * widest).div_ceil(THREADS as usize))?;
        let d = LaunchDims {
            grid: [grid, u32_of(arrays.len())?, 1],
            block: [THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(KV_RELOCATE, stream, d, &args)
    }

    /// Move a batch buffer's kept rows down to rows `0..`, in place: row `t`
    /// at `t ts + off`, `width` wide (the buffer holding a tree's rows);
    /// `moves` as [`Self::kv_relocate`]'s.
    ///
    /// # Errors
    ///
    /// `Shape` for short moves, zero width or a tree's rows past the
    /// buffer; as the launch.
    pub fn rows_relocate(
        &self,
        stream: &Stream,
        (buf, ts, off, width): (&DeviceSlice<f32>, usize, usize, usize),
        moves: &DeviceSlice<u32>,
    ) -> Result<(), Refusal> {
        let k = "rows_relocate";
        need(k, "the moves", moves.len() >= MOVE_WORDS)?;
        if width == 0 {
            return Err(shape(k, "no width"));
        }
        need(
            k,
            "the rows",
            (MAX_TREE_NODES - 1) * ts + off + width <= buf.len(),
        )?;
        let args = [
            buf.arg(),
            Arg::U32(u32_of(ts)?),
            Arg::U32(u32_of(off)?),
            Arg::U32(u32_of(width)?),
            moves.arg(),
        ];
        let d = LaunchDims::linear(u32_of(width.div_ceil(THREADS as usize))?, THREADS);
        self.go(ROWS_RELOCATE, stream, d, &args)
    }
}

#[cfg(test)]
#[path = "tests11.rs"]
mod tests;
