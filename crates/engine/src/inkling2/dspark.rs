//! Inkling 2 Mini's `dspark` (`dflash`) drafter on the device, whole: the
//! three GGUF layers with their context injection, the block of one anchor
//! and seven mask rows, and the Markov selector (the reference model code
//! `decode/draft.rs` `InklingDraft::forward` and `select`, and
//! `decode/dflash.rs`'s session: features flushed into the caches, then a
//! block proposed after them).
//!
//! - **The target's taps.** `dflash.target_layers` (`[5, 23, 41, 48]`) are
//!   visit indices of the 48-visit plan: `graph/model.rs` pushes
//!   `state.partial` as visit `i` begins (after a loop pass's reset), and
//!   the last tap (`48`, the plan's length) is the final normed hidden
//!   state. [`TapSource`] names those rows of the target's arenas.
//! - **A flush** of `m` committed positions: each layer's context row
//!   `rms(sum_t ctx_mix[t] tap_t) * ctx_norm` is projected by `attn_k_ctx`
//!   (then `attn_k_ctx_norm` and `RoPE` at its own position) and
//!   `attn_v_ctx` into the layer's cache, and the last row's Markov mix
//!   (`markov_ctx_mix`, `markov_ctx_norm`) becomes the selector's feature.
//! - **A block** at the next position `p`: row 0 the anchor's target
//!   embedding normed by `token_embd_norm` (the target's `embed_norm`),
//!   rows 1 to 7 `mask_embd`; per layer the RMS norm, `Q8_0` Q, K and V,
//!   their head norms and `RoPE` at `p + i`, the block's rows appended to
//!   the cache, attention over the last `window` context rows and the whole
//!   block (no causal mask), the output projection and the bf16-stored
//!   residual, `SwiGLU`; then `output_norm`.
//! - **The selector**, one step per drafted token: the target's head on the
//!   block row, the recurrent state over `(state, markov_w1[last], row,
//!   feature)` through `joint_proj`, and the greedy choice of the head's
//!   logits plus the folded head `markov_w2` of the latent.
//!
//! What differs from `decode/draft.rs`, each named so it is not mistaken
//! for parity: the drafter's caches are affine `q8_0` (the reference keeps
//! bf16), every activation stays f32 (the reference rounds most to bf16;
//! the residual's bf16 storage is kept), and the global layer (1) may be
//! bounded to a window of its own ([`DraftOptions::global_window`], 2,048
//! by default) so its cache stays small at any context; the drafter only
//! proposes, so none of this can change a verified token.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "index arithmetic over a configuration DsparkSpec::from_gguf bounds first"
)]

use std::collections::HashMap;
use std::io::{Read, Seek};
use std::rc::Rc;

use super::super::p5::{CursorAttention, DecodeCursor, KvRef};
use super::super::p6::ProjRef;
use super::super::p7::{
    BatchParts, BatchSplit, Inkling2P7Kernels, MAX_BATCH_ROWS, RopePairs, TapSource,
};
use super::super::p9::{GgmlKHostMatrix, GgmlKMatrix, KQuant, lanes_copy_len, topk9_scratch_len};
use super::super::p11::{TOP2_WORDS, step_probabilities};
use super::super::tree::DraftStep;
use super::super::weights::GgufArray;
use super::super::{
    Bf16Matrix, DeviceSlice, GgmlQ8Matrix, GgufFile, GgufValue, HEAD_DIM, Q8KvCache, f16_to_f32,
    stage, staged,
};
use super::{
    DevProj, DsparkConfig, EmbedDev, EngineKernels, Inkling2DeviceWeights, Refusal, Stream, bad,
};
use crate::ffi::cuda::{Buffer, Context, Event, GraphExec, PinnedBytes};

/// The target's head, as the Phase 6 and 7 kernels read it.
fn head_of(w: &Inkling2DeviceWeights) -> ProjRef<'_> {
    match &w.lm_head {
        DevProj::Q8(m) => ProjRef::Q8(m),
        DevProj::Bf16(m) => ProjRef::Bf16(m),
    }
}

/// The sink logit that takes no weight (as the plain drafter's).
const NO_SINK: f32 = -1e30;

/// The drafter's shape beyond [`DsparkConfig`]: its block, taps and Markov
/// head, read from its GGUF.
#[derive(Clone, Debug, PartialEq)]
pub struct DsparkSpec {
    /// The layers' shape.
    pub base: DsparkConfig,
    /// `dflash.block_size` (anchor and masks).
    pub block: usize,
    /// `dflash.target_layers`: the tapped visits, the last the plan's
    /// length (the final hidden state).
    pub taps: Vec<usize>,
    /// The Markov state's width (`markov_w1`'s columns).
    pub rank: usize,
    /// The vocabulary (`markov_w1`'s rows).
    pub vocab: usize,
    /// The context rows a local layer attends before a block
    /// (`attention.sliding_window` less one: the cache's one more row).
    pub local_window: usize,
}

/// How the drafter runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftOptions {
    /// Context rows the global layer attends before a block (0: every
    /// position, its cache then the target's capacity).
    pub global_window: usize,
    /// Split-K splits of the block's attention.
    pub splits: u32,
    /// Run the head over the drafted rows only (rows 1 to n; the anchor's
    /// row 0 is never read by the selector). Phase 8's word copy; Phase 7
    /// ran it over rows 0 to n.
    pub drafted_rows_only: bool,
    /// The selector's shortlist: each step scores only the `shortlist`
    /// largest of its row's head logit plus the Markov head's bias (Phase
    /// 8's top-K), 0 the whole vocabulary (Phase 7's folded head). The
    /// default [`DEFAULT_SHORTLIST`].
    pub shortlist: usize,
}

impl Default for DraftOptions {
    fn default() -> Self {
        DraftOptions {
            // the drafter's own attention window (SLIPSTONE_DRAFT_SWA's 2048)
            global_window: 2048,
            splits: 4,
            drafted_rows_only: true,
            shortlist: DEFAULT_SHORTLIST,
        }
    }
}

/// The selector's default shortlist. MEASURED on the RTX 5070 Ti, 28 Nov
/// 2026 (shadowed greedy, drafts of 4, 512 tokens): ranked by logit plus
/// bias, 64 accepts what the whole vocabulary does (Rust 36.6% of 831
/// drafts, arithmetic 69.3% of 349, facts 54 drafts either way); ranked by
/// the logit alone it lost 4.7 and 12.2 points.
pub const DEFAULT_SHORTLIST: usize = 64;

impl DraftOptions {
    /// Phase 7's drafter exactly: the head over rows 0 to n and the whole
    /// folded head each step.
    #[must_use]
    pub fn p7() -> DraftOptions {
        DraftOptions {
            drafted_rows_only: false,
            shortlist: 0,
            ..DraftOptions::default()
        }
    }
}

fn u32_array(f: &GgufFile<impl Read + Seek>, key: &str) -> Option<Vec<usize>> {
    match f.meta(key)? {
        GgufValue::Array(GgufArray::U32(v)) => Some(v.iter().map(|&x| x as usize).collect()),
        GgufValue::Array(GgufArray::I32(v)) => v.iter().map(|&x| usize::try_from(x).ok()).collect(),
        _ => None,
    }
}

impl DsparkSpec {
    /// Read the `dflash.*` keys and the Markov head's shapes.
    ///
    /// # Errors
    ///
    /// `Shape` naming a missing or inconsistent key or tensor.
    pub fn from_gguf<R: Read + Seek>(
        f: &GgufFile<R>,
        kv_capacity: usize,
    ) -> Result<DsparkSpec, Refusal> {
        let base = DsparkConfig::from_gguf(f, kv_capacity)?;
        let block = f
            .meta_u32("dflash.block_size")
            .ok_or_else(|| bad("no dflash.block_size"))? as usize;
        let taps =
            u32_array(f, "dflash.target_layers").ok_or_else(|| bad("no dflash.target_layers"))?;
        let w1 = f.tensor("markov_w1.weight").map_err(Refusal::from)?;
        let dims = w1.dims().to_vec();
        let (rank, vocab) = match dims.as_slice() {
            [r, v] => (*r as usize, *v as usize),
            _ => return Err(bad("markov_w1 is not a matrix")),
        };
        let spec = DsparkSpec {
            local_window: base.window.saturating_sub(1),
            base,
            block,
            taps,
            rank,
            vocab,
        };
        let ok = spec.block >= 2
            && spec.block <= MAX_BATCH_ROWS
            && spec.taps.len() == 4
            && spec.taps.windows(2).all(|w| w[0] < w[1])
            && spec.rank > 0
            && spec.rank.is_multiple_of(32)
            && spec.base.layers > 0
            && spec.base.rope_dim == HEAD_DIM;
        if ok {
            Ok(spec)
        } else {
            Err(bad(format!("dspark spec {spec:?}")))
        }
    }
}

#[derive(Debug)]
struct Layer7 {
    attn_norm: DeviceSlice<f32>,
    q_norm: DeviceSlice<f32>,
    k_norm: DeviceSlice<f32>,
    k_ctx_norm: DeviceSlice<f32>,
    ffn_norm: DeviceSlice<f32>,
    wq: DraftMat,
    wk: DraftMat,
    wv: DraftMat,
    wo: DraftMat,
    wg: DraftMat,
    wu: DraftMat,
    wd: DraftMat,
    wk_ctx: DraftMat,
    wv_ctx: DraftMat,
    cache: Q8KvCache,
    capacity: usize,
    /// The attended window, the block's rows included (0: every position).
    window: usize,
}

/// A drafter projection: GGML `Q8_0` (Phase 7's `ggml_gemvb`) or a
/// k-quant of a `Q4_K_M` file (Phase 9's `kq_gemvb`).
#[derive(Debug)]
enum DraftMat {
    Q8(GgmlQ8Matrix),
    K(GgmlKMatrix),
}

impl DraftMat {
    fn device_bytes(&self) -> usize {
        match self {
            DraftMat::Q8(m) => m.device_bytes(),
            DraftMat::K(m) => m.device_bytes(),
        }
    }
}

/// A copy of a drafter's caches, Markov feature and position
/// ([`DsparkDrafter::checkpoint`]).
#[derive(Debug)]
pub struct DraftCheckpoint {
    words: Vec<DeviceSlice<u32>>,
    pos: Option<usize>,
}

impl DraftCheckpoint {
    /// The position saved (`None`: nothing saved yet).
    #[must_use]
    pub const fn position(&self) -> Option<usize> {
        self.pos
    }

    /// Device bytes the checkpoint holds.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.words.iter().map(|w| w.len() * 4).sum()
    }
}

/// One drafted block's result.
#[derive(Clone, Debug, PartialEq)]
pub struct Drafted {
    /// The drafted tokens, in order.
    pub tokens: Vec<u32>,
    /// A tree round's main path ([`DsparkDrafter::round_tree`]): each
    /// step's top choice (the drafted token) and runner-up, with their
    /// probabilities over the shortlist; empty for a linear round.
    pub steps: Vec<DraftStep>,
    /// A tree round's branches: `branches[d]` continues the runner-up of
    /// step `d` (the anchor's child for `d == 0`) by the selector's top
    /// choices and their probabilities; empty for a linear round.
    pub branches: Vec<Branch>,
}

/// The `dspark` drafter on the device: every tensor of its GGUF uploaded
/// once, its caches, and graphs of its rounds (one per flush length and
/// draft length, captured on first use).
#[derive(Debug)]
pub struct DsparkDrafter {
    kernels: Rc<EngineKernels>,
    target: Rc<Inkling2DeviceWeights>,
    spec: DsparkSpec,
    opts: DraftOptions,
    layers: Vec<Layer7>,
    mixw: DeviceSlice<f32>,
    norms: DeviceSlice<f32>,
    output_norm: DeviceSlice<f32>,
    embd_norm: DeviceSlice<f32>,
    w1: GgmlQ8Matrix,
    joint: DraftMat,
    joint_b: DeviceSlice<f32>,
    w2: GgmlQ8Matrix,
    w2_b: DeviceSlice<f32>,
    rope: RopePairs,
    cur_ctx: DecodeCursor,
    cur_blk: DecodeCursor,
    cur_att: DecodeCursor,
    mixout: DeviceSlice<f32>,
    feat: DeviceSlice<f32>,
    kc: DeviceSlice<f32>,
    vc: DeviceSlice<f32>,
    x0: DeviceSlice<f32>,
    xs: Vec<DeviceSlice<f32>>,
    hb: DeviceSlice<f32>,
    q: DeviceSlice<f32>,
    k: DeviceSlice<f32>,
    v: DeviceSlice<f32>,
    attn: DeviceSlice<f32>,
    o: DeviceSlice<f32>,
    r: DeviceSlice<f32>,
    g: DeviceSlice<f32>,
    u: DeviceSlice<f32>,
    a: DeviceSlice<f32>,
    d: DeviceSlice<f32>,
    xn: DeviceSlice<f32>,
    /// The drafted rows' normed copies (rows 1 to n of `xn`).
    xh: DeviceSlice<f32>,
    /// The drafted rows' lanes copy (Phase 9's head).
    xlh: DeviceSlice<f32>,
    /// Phase 9's shortlist pairs between its two phases.
    topk_val: DeviceSlice<f32>,
    topk_idx: DeviceSlice<u32>,
    logits: DeviceSlice<f32>,
    /// Each drafted row's shortlist (`[8, shortlist]`).
    cand: DeviceSlice<u32>,
    hparts: BatchParts,
    mparts: BatchParts,
    split: BatchSplit,
    sink: DeviceSlice<f32>,
    rel: DeviceSlice<f32>,
    anchor_row: Option<Bf16Matrix>,
    emb_raw: DeviceSlice<f32>,
    zero_id: DeviceSlice<u32>,
    toks: DeviceSlice<u32>,
    tok_logit: DeviceSlice<f32>,
    state: DeviceSlice<f32>,
    zeros: DeviceSlice<f32>,
    latent: DeviceSlice<f32>,
    concat: DeviceSlice<f32>,
    gates: DeviceSlice<f32>,
    device_bytes: usize,
    tensors: usize,
    graphs: HashMap<(usize, usize, bool), GraphExec>,
    /// Events around a round's launches, and the last round's device time.
    timers: (Event, Event),
    device_ms: f32,
    /// Positions below this are flushed.
    pos: usize,
    /// A round's host-side words (its cursors, ids and anchor row in, its
    /// drafted tokens out), copied on the round's stream in order with its
    /// graph (no host wait before the launch).
    staging: PinnedBytes,
    /// Copy a round's words by `staging` (`true`, the default) or by the
    /// synchronous uploads and read of Phase 7 (`false`, to compare).
    staged: bool,
    /// The drafter's own stream and the event it waits on (a round runs on
    /// it when on, after the work queued before it on the caller's stream,
    /// or after a given event: [`DsparkDrafter::round_after`]).
    lane: Rc<(Stream, Event)>,
    lane_on: bool,
    /// A tree round's selector records: the main path's runner-ups
    /// ([`TOP2_WORDS`] a step, at its token's index), the two branches'
    /// tokens (eight a branch) and logits and records, and the Markov
    /// state after the first two steps (each branch's start).
    top2: DeviceSlice<u32>,
    btoks: DeviceSlice<u32>,
    btok_logit: DeviceSlice<f32>,
    btop2: DeviceSlice<u32>,
    snap: DeviceSlice<f32>,
    /// Draft trees by these settings (`None`: linear drafts).
    tree: Option<TreeSettings>,
}

/// How a speculative round shapes its tree: the round's nodes are its
/// linear draft's (the anchor and the drafted length the round chose),
/// spent by [`super::super::tree::plan_tree`] on the main path and a branch
/// from a runner-up at least `min_ratio` of its depth's top choice, at depth
/// 1 to `max_split_depth`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeSettings {
    /// A depth may branch when its runner-up is at least this fraction of
    /// its top choice.
    pub min_ratio: f32,
    /// The deepest depth a branch starts at (1 or 2).
    pub max_split_depth: usize,
}

impl Default for TreeSettings {
    fn default() -> Self {
        TreeSettings {
            min_ratio: 0.5,
            max_split_depth: 2,
        }
    }
}

/// A branch's tokens after its runner-up, each with the selector's
/// probability.
pub type Branch = Vec<(u32, f32)>;

/// A tree round's branches (from the runner-up of the first or the second
/// step: [`super::super::tree::SplitPolicy::max_split_depth`]'s range).
const BRANCHES: usize = 2;

/// [`DsparkDrafter`]'s staging offsets (bytes): the three cursors, the ids
/// in, the drafted tokens out, then the anchor's embedding row.
const ST_CTX: usize = 0;
const ST_BLK: usize = 8;
const ST_ATT: usize = 16;
const ST_TOKS: usize = 32;
const ST_OUT: usize = 64;
const ST_TOP2: usize = 96;
const ST_BTOKS: usize = ST_TOP2 + 4 * TOP2_WORDS * (MAX_BATCH_ROWS + 1);
const ST_BTOP2: usize = ST_BTOKS + 4 * BRANCHES * MAX_BATCH_ROWS;
const ST_ROW: usize = ST_BTOP2 + 4 * TOP2_WORDS * BRANCHES * MAX_BATCH_ROWS;

impl DsparkDrafter {
    /// Upload every tensor of `file` and bind the drafter's: per layer the
    /// norms, the seven `Q8_0` matrices and the context pair, the tap mixes
    /// and their norms, `mask_embd`, `token_embd_norm`, `output_norm` and
    /// the Markov head; the anchor's embedding and the head are `target`'s.
    ///
    /// # Errors
    ///
    /// `Shape` for a tensor missing or of another type or shape, a mask
    /// with rows that differ, a target of another width or without the
    /// Phase 7 kernels; as the uploads.
    pub fn load<R: Read + Seek>(
        ctx: &Context,
        kernels: Rc<EngineKernels>,
        target: Rc<Inkling2DeviceWeights>,
        file: &mut GgufFile<R>,
        (kv_capacity, opts): (usize, DraftOptions),
    ) -> Result<DsparkDrafter, Refusal> {
        let spec = DsparkSpec::from_gguf(file, kv_capacity)?;
        let c = spec.base.clone();
        let (h, kvw, qw, ffn) = (c.hidden, c.kv_heads * HEAD_DIM, c.heads * HEAD_DIM, c.ffn);
        if kernels.kp.is_none() || kernels.k7.is_none() {
            return Err(bad(
                "the drafter needs the Phase 6 prefill and Phase 7 kernels",
            ));
        }
        if (opts.drafted_rows_only || opts.shortlist > 0) && kernels.k8.is_none() {
            return Err(bad(
                "the drafted rows' head and the shortlist need the Phase 8 kernels",
            ));
        }
        if opts.shortlist > super::super::p8::MAX_SHORTLIST
            || (opts.shortlist > 0 && !opts.drafted_rows_only)
        {
            return Err(bad(format!(
                "a shortlist of {} (at most {}, over the drafted rows' head)",
                opts.shortlist,
                super::super::p8::MAX_SHORTLIST
            )));
        }
        if target.embed_norm.len() != h {
            return Err(bad("a target of another width"));
        }
        let (head_rows, head_k) = head_of(&target).dims();
        if head_k as usize != h || head_rows as usize != spec.vocab {
            return Err(bad("a target head of another shape"));
        }
        let mut tensors = 0;
        let mut f32s = |name: &str, n: usize| -> Result<DeviceSlice<f32>, Refusal> {
            let v = file.read_f32(name).map_err(Refusal::from)?;
            if v.len() != n {
                return Err(bad(format!("{name}: {} floats, expected {n}", v.len())));
            }
            DeviceSlice::upload(ctx, &v)
        };
        let mut norm_rows = Vec::new();
        let mut mix_rows = Vec::new();
        let mut layer_norms = Vec::new();
        for l in 0..c.layers {
            let f = |s: &str| format!("blk.{l}.{s}");
            layer_norms.push((
                f32s(&f("attn_norm.weight"), h)?,
                f32s(&f("attn_q_norm.weight"), HEAD_DIM)?,
                f32s(&f("attn_k_norm.weight"), HEAD_DIM)?,
                f32s(&f("attn_k_ctx_norm.weight"), HEAD_DIM)?,
                f32s(&f("ffn_norm.weight"), h)?,
            ));
            tensors += 5;
        }
        let output_norm = f32s("output_norm.weight", h)?;
        let embd_norm = f32s("token_embd_norm.weight", h)?;
        let joint_b = f32s("joint_proj.bias", 3 * spec.rank)?;
        let w2_b = f32s("markov_w2.bias", spec.vocab)?;
        tensors += 4;
        drop(f32s);
        for l in 0..=c.layers {
            let (mix, norm) = if l < c.layers {
                (
                    format!("blk.{l}.ctx_mix.weight"),
                    format!("blk.{l}.ctx_norm.weight"),
                )
            } else {
                (
                    String::from("markov_ctx_mix.weight"),
                    String::from("markov_ctx_norm.weight"),
                )
            };
            let w = file.read_f32(&mix).map_err(Refusal::from)?;
            let n = file.read_f32(&norm).map_err(Refusal::from)?;
            if w.len() != 4 || n.len() != h {
                return Err(bad(format!("{mix} or {norm} of another shape")));
            }
            mix_rows.extend_from_slice(&w);
            norm_rows.extend_from_slice(&n);
            tensors += 2;
        }
        let k9 = kernels.k9.is_some();
        // A projection in its file's form (a k-quant needs Phase 9's GEMVs).
        let mut mat = |name: &str, rows: usize, k: usize| -> Result<DraftMat, Refusal> {
            let ty = file.tensor(name).map_err(Refusal::from)?.ggml_type();
            let m = if KQuant::of(ty).is_some() {
                if !k9 {
                    return Err(bad(format!("{name}: a k-quant needs the Phase 9 kernels")));
                }
                let m = GgmlKHostMatrix::read(file, name)?;
                if (m.rows(), m.k()) == (rows, k) {
                    Some(DraftMat::K(GgmlKMatrix::upload(ctx, &m)?))
                } else {
                    None
                }
            } else {
                let m = file.read_q8_0(name).map_err(Refusal::from)?;
                if (m.rows(), m.k()) == (rows, k) {
                    Some(DraftMat::Q8(GgmlQ8Matrix::upload(ctx, &m)?))
                } else {
                    None
                }
            };
            m.ok_or_else(|| bad(format!("{name}: not a {rows} x {k} matrix")))
        };
        let mut layers = Vec::with_capacity(c.layers);
        for (l, (attn_norm, q_norm, k_norm, k_ctx_norm, ffn_norm)) in
            layer_norms.into_iter().enumerate()
        {
            let f = |s: &str| format!("blk.{l}.{s}");
            let local = c.local.get(l).copied().unwrap_or(false);
            let ctx_rows = if local {
                spec.local_window
            } else {
                opts.global_window
            };
            let (capacity, window) = if ctx_rows == 0 {
                (kv_capacity + spec.block, 0)
            } else {
                (ctx_rows + spec.block, ctx_rows + spec.block)
            };
            layers.push(Layer7 {
                attn_norm,
                q_norm,
                k_norm,
                k_ctx_norm,
                ffn_norm,
                wq: mat(&f("attn_q.weight"), qw, h)?,
                wk: mat(&f("attn_k.weight"), kvw, h)?,
                wv: mat(&f("attn_v.weight"), kvw, h)?,
                wo: mat(&f("attn_output.weight"), h, qw)?,
                wg: mat(&f("ffn_gate.weight"), ffn, h)?,
                wu: mat(&f("ffn_up.weight"), ffn, h)?,
                wd: mat(&f("ffn_down.weight"), h, ffn)?,
                wk_ctx: mat(&f("attn_k_ctx.weight"), kvw, h)?,
                wv_ctx: mat(&f("attn_v_ctx.weight"), kvw, h)?,
                cache: Q8KvCache::zeroed(ctx, c.kv_heads, capacity)?,
                capacity,
                window,
            });
            tensors += 9;
        }
        let joint = mat("joint_proj.weight", 3 * spec.rank, 2 * (spec.rank + h))?;
        drop(mat);
        // The selector's tables, which its kernels read as `Q8_0` only: a
        // k-quant one re-blocked (GgmlKHostMatrix::to_q8_0).
        let mut table = |name: &str, rows: usize, k: usize| -> Result<GgmlQ8Matrix, Refusal> {
            let ty = file.tensor(name).map_err(Refusal::from)?.ggml_type();
            let m = if KQuant::of(ty).is_some() {
                GgmlKHostMatrix::read(file, name)?.to_q8_0()?
            } else {
                file.read_q8_0(name).map_err(Refusal::from)?
            };
            if (m.rows(), m.k()) != (rows, k) {
                return Err(bad(format!(
                    "{name}: {} x {}, expected {rows} x {k}",
                    m.rows(),
                    m.k()
                )));
            }
            GgmlQ8Matrix::upload(ctx, &m)
        };
        let w1 = table("markov_w1.weight", spec.vocab, spec.rank)?;
        let w2 = table("markov_w2.weight", spec.vocab, spec.rank)?;
        drop(table);
        tensors += 3;
        // mask_embd: one learned row, broadcast (decode/draft.rs); the GGUF
        // repeats it for each of the block's masks.
        let mask_name = "mask_embd.weight";
        let mask_ty = file.tensor(mask_name).map_err(Refusal::from)?.ggml_type();
        let (mask_rows, mask_k, deq): (usize, usize, Vec<f32>) = if KQuant::of(mask_ty).is_some() {
            let m = GgmlKHostMatrix::read(file, mask_name)?;
            (
                m.rows(),
                m.k(),
                (0..m.rows()).flat_map(|r| m.row(r)).collect(),
            )
        } else {
            let mask = file.read_q8_0(mask_name).map_err(Refusal::from)?;
            let deq = mask
                .qs()
                .iter()
                .enumerate()
                .map(|(i, &q)| f16_to_f32(mask.d()[i / 32]) * f32::from(i8::from_ne_bytes([q])))
                .collect();
            (mask.rows(), mask.k(), deq)
        };
        if mask_k != h || mask_rows + 1 != spec.block {
            return Err(bad("mask_embd of another shape"));
        }
        if deq.chunks(h).any(|row| row != &deq[..h]) {
            return Err(bad("mask_embd rows differ"));
        }
        tensors += 1;
        let mut x0_host = vec![0.0_f32; MAX_BATCH_ROWS * h];
        x0_host[h..spec.block * h].copy_from_slice(&deq);
        let z = |n: usize| DeviceSlice::<f32>::zeroed(ctx, n.max(1));
        let rows = MAX_BATCH_ROWS;
        let positions = kv_capacity + spec.block;
        let mut drafter = DsparkDrafter {
            mixw: DeviceSlice::upload(ctx, &mix_rows)?,
            norms: DeviceSlice::upload(ctx, &norm_rows)?,
            output_norm,
            embd_norm,
            w1,
            joint,
            joint_b,
            w2,
            w2_b,
            rope: RopePairs::new(ctx, positions, f64::from(c.rope_base))?,
            cur_ctx: DecodeCursor::new(ctx)?,
            cur_blk: DecodeCursor::new(ctx)?,
            cur_att: DecodeCursor::new(ctx)?,
            mixout: z((c.layers + 1) * rows * h)?,
            feat: z(h)?,
            kc: z(rows * kvw)?,
            vc: z(rows * kvw)?,
            x0: DeviceSlice::upload(ctx, &x0_host)?,
            xs: (0..c.layers)
                .map(|_| z(rows * h))
                .collect::<Result<_, _>>()?,
            hb: z(rows * h)?,
            q: z(rows * qw)?,
            k: z(rows * kvw)?,
            v: z(rows * kvw)?,
            attn: z(rows * qw)?,
            o: z(rows * h)?,
            r: z(rows * h)?,
            g: z(rows * ffn)?,
            u: z(rows * ffn)?,
            a: z(rows * ffn)?,
            d: z(rows * h)?,
            xn: z(rows * h)?,
            xh: z(rows * h)?,
            xlh: z(rows * lanes_copy_len(h, 1))?,
            topk_val: z(topk9_scratch_len(spec.vocab, opts.shortlist.max(1), rows))?,
            topk_idx: DeviceSlice::zeroed(
                ctx,
                topk9_scratch_len(spec.vocab, opts.shortlist.max(1), rows).max(1),
            )?,
            logits: z(rows * spec.vocab)?,
            cand: DeviceSlice::zeroed(ctx, rows * opts.shortlist.max(1))?,
            hparts: BatchParts::new(ctx, spec.vocab, 8, rows)?,
            mparts: BatchParts::new(ctx, spec.vocab, 16, 1)?,
            split: BatchSplit::new(ctx, rows, c.heads, opts.splits)?,
            sink: DeviceSlice::upload(ctx, &vec![NO_SINK; c.heads])?,
            rel: z(1)?,
            anchor_row: match &target.embed {
                EmbedDev::Host(_) => Some(Bf16Matrix::upload(ctx, 1, h, &vec![0; h])?),
                EmbedDev::Device(_) => None,
            },
            emb_raw: z(h)?,
            zero_id: DeviceSlice::zeroed(ctx, 1)?,
            toks: DeviceSlice::zeroed(ctx, rows)?,
            tok_logit: z(rows)?,
            state: z(spec.rank)?,
            zeros: z(spec.rank)?,
            latent: z(spec.rank)?,
            concat: z(2 * (spec.rank + h))?,
            gates: z(3 * spec.rank)?,
            device_bytes: 0,
            tensors,
            graphs: HashMap::new(),
            timers: (ctx.event()?, ctx.event()?),
            device_ms: 0.0,
            pos: 0,
            staging: ctx.pinned(ST_ROW + 2 * h)?,
            staged: true,
            lane: Rc::new((ctx.stream()?, ctx.event_untimed()?)),
            lane_on: true,
            top2: DeviceSlice::zeroed(ctx, TOP2_WORDS * (MAX_BATCH_ROWS + 1))?,
            btoks: DeviceSlice::zeroed(ctx, BRANCHES * MAX_BATCH_ROWS)?,
            btok_logit: z(BRANCHES * MAX_BATCH_ROWS)?,
            btop2: DeviceSlice::zeroed(ctx, TOP2_WORDS * BRANCHES * MAX_BATCH_ROWS)?,
            snap: z(BRANCHES * spec.rank)?,
            tree: None,
            layers,
            kernels,
            target,
            spec,
            opts,
        };
        drafter.device_bytes = drafter.weight_bytes();
        Ok(drafter)
    }

    /// `y = W x (+ b)` for `n` rows over a drafter projection.
    fn gemvb(
        &self,
        stream: &Stream,
        w: &DraftMat,
        x: (&DeviceSlice<f32>, usize, usize),
        y: (&DeviceSlice<f32>, usize, usize),
        bias: Option<&DeviceSlice<f32>>,
        n: usize,
    ) -> Result<(), Refusal> {
        match w {
            DraftMat::Q8(m) => self.k7()?.ggml_gemvb(stream, m, x, y, bias, n),
            DraftMat::K(m) => self
                .kernels
                .k9
                .as_ref()
                .ok_or_else(|| bad("a k-quant drafter needs the Phase 9 kernels"))?
                .kq_gemvb(stream, m, x, y, bias, n),
        }
    }

    fn weight_bytes(&self) -> usize {
        let mut n = 0;
        for l in &self.layers {
            for m in [
                &l.wq, &l.wk, &l.wv, &l.wo, &l.wg, &l.wu, &l.wd, &l.wk_ctx, &l.wv_ctx,
            ] {
                n += m.device_bytes();
            }
        }
        for m in [&self.w1, &self.w2] {
            n += m.device_bytes();
        }
        n += self.joint.device_bytes();
        n + 4 * (self.w2_b.len() + self.joint_b.len())
    }

    /// The drafter's shape.
    #[must_use]
    pub const fn spec(&self) -> &DsparkSpec {
        &self.spec
    }

    /// How it runs.
    #[must_use]
    pub const fn options(&self) -> DraftOptions {
        self.opts
    }

    /// Tensors bound, and the device bytes of the weights.
    #[must_use]
    pub const fn uploaded(&self) -> (usize, usize) {
        (self.tensors, self.device_bytes)
    }

    /// Device bytes of the drafter's KV caches.
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.cache.device_bytes()).sum()
    }

    /// The next position to flush (every position below it is flushed).
    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    /// The context rows a block attends before it, by layer (0: all).
    #[must_use]
    pub fn windows(&self) -> Vec<usize> {
        self.layers
            .iter()
            .map(|l| l.window.saturating_sub(self.spec.block))
            .collect()
    }

    /// Context rows a block may attend before it: the widest layer's
    /// window (`usize::MAX` with a layer that attends every position).
    #[must_use]
    pub fn context_rows(&self) -> usize {
        if self.layers.iter().any(|l| l.window == 0) {
            usize::MAX
        } else {
            self.windows().into_iter().max().unwrap_or(0)
        }
    }

    /// Back to position 0 (the caches need no clearing: a block attends
    /// only positions flushed since).
    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Queue the flush of `n` rows of `taps` (`n` at most 8) at positions
    /// `cur_ctx[0] + t`: every layer's context K and V, and the last row's
    /// Markov feature.
    fn record_flush(&self, stream: &Stream, taps: TapSource<'_>, n: usize) -> Result<(), Refusal> {
        let (k7, kp) = (self.k7()?, self.kp()?);
        let c = &self.spec.base;
        let (h, rows) = (c.hidden, MAX_BATCH_ROWS);
        let kvw = c.kv_heads * HEAD_DIM;
        let nmix = c.layers + 1;
        k7.mix_rms(
            stream,
            taps,
            (&self.mixw, &self.norms),
            (&self.mixout, h, rows * h),
            (h, n, nmix),
            c.eps,
        )?;
        self.kernels.k4.row_copy(
            stream,
            &self.mixout,
            c.layers * rows + n - 1,
            &self.feat,
            0,
            h,
        )?;
        for (l, layer) in self.layers.iter().enumerate() {
            let xoff = l * rows * h;
            self.gemvb(
                stream,
                &layer.wk_ctx,
                (&self.mixout, h, xoff),
                (&self.kc, kvw, 0),
                None,
                n,
            )?;
            self.gemvb(
                stream,
                &layer.wv_ctx,
                (&self.mixout, h, xoff),
                (&self.vc, kvw, 0),
                None,
                n,
            )?;
            k7.qk_norm_rope(
                stream,
                (&self.kc, kvw),
                &layer.k_ctx_norm,
                &self.rope,
                (&self.cur_ctx, 0),
                (c.kv_heads, n),
                c.eps,
            )?;
            kp.kv_append_tok(
                stream,
                &self.kc,
                &self.vc,
                KvRef::Q8(&layer.cache),
                &self.cur_ctx,
                n,
            )?;
        }
        Ok(())
    }

    /// The buffers a checkpoint copies: every layer's K and V cache and
    /// the last flushed row's Markov feature.
    fn state_buffers(&self) -> Vec<&Buffer> {
        let mut out = Vec::new();
        for l in &self.layers {
            for m in [&l.cache.k, &l.cache.v] {
                out.extend([m.q.buffer(), m.scales.buffer(), m.biases.buffer()]);
            }
        }
        out.push(self.feat.buffer());
        out
    }

    /// An empty checkpoint the size of this drafter's state.
    ///
    /// # Errors
    ///
    /// `Shape` for a buffer of a size not a whole number of words; as the
    /// allocations.
    pub fn checkpoint(&self, ctx: &Context) -> Result<DraftCheckpoint, Refusal> {
        let words = self
            .state_buffers()
            .into_iter()
            .map(|b| {
                if b.bytes() % 4 != 0 {
                    return Err(bad(format!("a drafter buffer of {} bytes", b.bytes())));
                }
                DeviceSlice::<u32>::zeroed(ctx, (b.bytes() / 4).max(1))
            })
            .collect::<Result<Vec<_>, Refusal>>()?;
        Ok(DraftCheckpoint { words, pos: None })
    }

    fn copy_kernels(&self) -> Result<&super::super::p8::Inkling2P8Kernels, Refusal> {
        self.kernels
            .k8
            .as_ref()
            .ok_or_else(|| bad("checkpoints need the Phase 8 kernels"))
    }

    /// Queue the copy of the drafter's caches, feature and position into
    /// `cp`.
    ///
    /// # Errors
    ///
    /// `Shape` without the Phase 8 kernels or for another drafter's
    /// checkpoint; as the copies.
    pub fn save_checkpoint(
        &self,
        stream: &Stream,
        cp: &mut DraftCheckpoint,
    ) -> Result<(), Refusal> {
        let k8 = self.copy_kernels()?;
        let bufs = self.state_buffers();
        if bufs.len() != cp.words.len() {
            return Err(bad("a checkpoint of another drafter"));
        }
        cp.pos = None;
        for (b, w) in bufs.into_iter().zip(&cp.words) {
            k8.copy_words(stream, (b, 0), (w.buffer(), 0), b.bytes() / 4)?;
        }
        cp.pos = Some(self.pos);
        Ok(())
    }

    /// Queue the copy of `cp` back and take its position.
    ///
    /// # Errors
    ///
    /// `Shape` without the Phase 8 kernels, for an empty checkpoint or
    /// another drafter's; as the copies.
    pub fn restore_checkpoint(
        &mut self,
        stream: &Stream,
        cp: &DraftCheckpoint,
    ) -> Result<(), Refusal> {
        let pos = cp.pos.ok_or_else(|| bad("an empty checkpoint"))?;
        let k8 = self.copy_kernels()?;
        let bufs = self.state_buffers();
        if bufs.len() != cp.words.len() {
            return Err(bad("a checkpoint of another drafter"));
        }
        for (b, w) in bufs.into_iter().zip(&cp.words) {
            k8.copy_words(stream, (w.buffer(), 0), (b, 0), b.bytes() / 4)?;
        }
        self.pos = pos;
        Ok(())
    }

    /// Each checkpoint buffer's length in words, in order: a host pool's
    /// drafter layout ([`super::super::ram_cache::RamLayout::new`]).
    ///
    /// # Errors
    ///
    /// `Shape` for a buffer of a size not a whole number of words.
    pub fn state_word_lens(&self) -> Result<Vec<usize>, Refusal> {
        super::engine8::word_lens(&self.state_buffers())
    }

    /// Wait for `stream` and the drafter's lane, then copy its caches and feature into
    /// `out` (host words, one vector a buffer of exactly its length): a
    /// host checkpoint. The position saved.
    ///
    /// # Errors
    ///
    /// `Shape` for words of another count or length; as the stream and the
    /// copies.
    pub fn download_state(&self, stream: &Stream, out: &mut [Vec<u32>]) -> Result<usize, Refusal> {
        let bufs = self.state_buffers();
        super::engine8::same_shape("drafter", &bufs, out.iter().map(Vec::len))?;
        // A round on the lane may still write the caches.
        self.lane.0.synchronize()?;
        stream.synchronize()?;
        for (b, w) in bufs.into_iter().zip(out) {
            b.download_words(0, w)?;
        }
        Ok(self.pos)
    }

    /// Wait for `stream` and the lane, copy a host checkpoint back and take position
    /// `pos`.
    ///
    /// # Errors
    ///
    /// `Shape` for words of another count or length, or a position past a
    /// global layer's capacity; as the stream and the copies.
    pub fn upload_state(
        &mut self,
        stream: &Stream,
        words: &[Vec<u32>],
        pos: usize,
    ) -> Result<(), Refusal> {
        if self
            .layers
            .iter()
            .any(|l| l.window == 0 && pos + self.spec.block > l.capacity)
        {
            return Err(bad(format!(
                "a host checkpoint at {pos} past the drafter's capacity"
            )));
        }
        let bufs = self.state_buffers();
        super::engine8::same_shape("drafter", &bufs, words.iter().map(Vec::len))?;
        self.lane.0.synchronize()?;
        stream.synchronize()?;
        for (b, w) in bufs.into_iter().zip(words) {
            b.upload_words(0, w)?;
        }
        self.pos = pos;
        Ok(())
    }

    fn k7(&self) -> Result<&Inkling2P7Kernels, Refusal> {
        self.kernels
            .k7
            .as_ref()
            .ok_or_else(|| bad("the drafter needs the Phase 7 kernels"))
    }

    fn kp(&self) -> Result<&super::super::p6p::Inkling2P6pKernels, Refusal> {
        self.kernels
            .kp
            .as_ref()
            .ok_or_else(|| bad("the drafter needs the Phase 6 prefill kernels"))
    }

    /// Queue a block at `cur_blk[0]` (the anchor's id in `toks[0]`, a host
    /// embedding's row in `anchor_row`) and `n` selector steps: the drafted
    /// tokens into `toks[1 ..= n]`.
    #[allow(clippy::too_many_lines, reason = "one block's launches, kept in order")]
    fn record_block(
        &self,
        stream: &Stream,
        (n, tree): (usize, bool),
        mark: &mut dyn FnMut(&'static str) -> Result<(), Refusal>,
    ) -> Result<(), Refusal> {
        let (k7, kp, k4) = (self.k7()?, self.kp()?, &self.kernels.k4);
        mark("anchor")?;
        let c = &self.spec.base;
        let h = c.hidden;
        let (kvw, qw) = (c.kv_heads * HEAD_DIM, c.heads * HEAD_DIM);
        let b = self.spec.block;
        match (&self.target.embed, &self.anchor_row) {
            (EmbedDev::Device(table), _) => {
                kp.embed_tok(stream, table, &self.toks, &self.emb_raw, 1)?;
            }
            (EmbedDev::Host(_), Some(row)) => {
                kp.embed_tok(stream, row, &self.zero_id, &self.emb_raw, 1)?;
            }
            (EmbedDev::Host(_), None) => return Err(bad("a host embedding without its row")),
        }
        kp.rmsnorm_tok(
            stream,
            (&self.emb_raw, h),
            &self.embd_norm,
            (&self.x0, h),
            c.eps,
            1,
        )?;
        let scale = (1.0 / (HEAD_DIM as f64).sqrt()) as f32;
        for (l, layer) in self.layers.iter().enumerate() {
            let xin = if l == 0 { &self.x0 } else { &self.xs[l - 1] };
            mark("norm and q k v")?;
            kp.rmsnorm_tok(stream, (xin, h), &layer.attn_norm, (&self.hb, h), c.eps, b)?;
            self.gemvb(
                stream,
                &layer.wq,
                (&self.hb, h, 0),
                (&self.q, qw, 0),
                None,
                b,
            )?;
            self.gemvb(
                stream,
                &layer.wk,
                (&self.hb, h, 0),
                (&self.k, kvw, 0),
                None,
                b,
            )?;
            self.gemvb(
                stream,
                &layer.wv,
                (&self.hb, h, 0),
                (&self.v, kvw, 0),
                None,
                b,
            )?;
            let rope = |x: &DeviceSlice<f32>, w, heads, ts| {
                k7.qk_norm_rope(
                    stream,
                    (x, ts),
                    w,
                    &self.rope,
                    (&self.cur_blk, 0),
                    (heads, b),
                    c.eps,
                )
            };
            mark("head norms, rope, append")?;
            rope(&self.q, &layer.q_norm, c.heads, qw)?;
            rope(&self.k, &layer.k_norm, c.kv_heads, kvw)?;
            kp.kv_append_tok(
                stream,
                &self.k,
                &self.v,
                KvRef::Q8(&layer.cache),
                &self.cur_blk,
                b,
            )?;
            mark("attention")?;
            let cs = CursorAttention {
                heads: c.heads,
                kv_heads: c.kv_heads,
                capacity: layer.capacity,
                distances: 0,
                scale,
                window: layer.window,
            };
            k7.attn_tok(
                stream,
                (&self.q, qw),
                KvRef::Q8(&layer.cache),
                (&self.rel, 0),
                &self.split,
                cs,
                (&self.cur_att, b, 0),
            )?;
            k7.merge_tok(stream, &self.split, (&self.sink, 0), (&self.attn, qw), b)?;
            mark("output and residual")?;
            self.gemvb(
                stream,
                &layer.wo,
                (&self.attn, qw, 0),
                (&self.o, h, 0),
                None,
                b,
            )?;
            k7.bf16_residual(stream, xin, &self.o, &self.r)?;
            mark("ffn")?;
            kp.rmsnorm_tok(
                stream,
                (&self.r, h),
                &layer.ffn_norm,
                (&self.hb, h),
                c.eps,
                b,
            )?;
            self.gemvb(
                stream,
                &layer.wg,
                (&self.hb, h, 0),
                (&self.g, c.ffn, 0),
                None,
                b,
            )?;
            self.gemvb(
                stream,
                &layer.wu,
                (&self.hb, h, 0),
                (&self.u, c.ffn, 0),
                None,
                b,
            )?;
            k4.swiglu(stream, &self.g, &self.u, &self.a, false)?;
            self.gemvb(
                stream,
                &layer.wd,
                (&self.a, c.ffn, 0),
                (&self.d, h, 0),
                None,
                b,
            )?;
            k7.bf16_residual(stream, &self.r, &self.d, &self.xs[l])?;
        }
        let last = self.xs.last().ok_or_else(|| bad("no layers"))?;
        kp.rmsnorm_tok(
            stream,
            (last, h),
            &self.output_norm,
            (&self.xn, h),
            c.eps,
            n + 1,
        )?;
        let vocab = self.spec.vocab;
        mark("head")?;
        // Step i's head row: block row i + 1, at row i of the drafted rows'
        // logits, or at row i + 1 of all rows' (Phase 7's).
        let k8 = self.kernels.k8.as_ref();
        let k9 = self.kernels.k9.as_ref();
        let first = if let (Some(k9), true, m @ ProjRef::Q8(_)) =
            (k9, self.opts.drafted_rows_only, head_of(&self.target))
        {
            // Phase 9's head over rows 1 to n of xn itself (by its lanes
            // copy: no row copy), every logit Phase 7's.
            let xl = k9.x_lanes(stream, (&self.xn, h), [h; 3], h, &self.xlh, n)?;
            k9.head9(
                stream,
                m,
                &xl,
                (&self.logits, vocab),
                (&self.hparts, n),
                0.0,
            )?;
            0
        } else if let (Some(k8), true) = (k8, self.opts.drafted_rows_only) {
            {
                k8.copy_words(stream, (self.xn.buffer(), h), (self.xh.buffer(), 0), n * h)?;
                k7.head_b(
                    stream,
                    head_of(&self.target),
                    (&self.xh, h),
                    (&self.logits, vocab),
                    &self.hparts,
                    n,
                    0.0,
                )?;
                0
            }
        } else {
            k7.head_b(
                stream,
                head_of(&self.target),
                (&self.xn, h),
                (&self.logits, vocab),
                &self.hparts,
                n + 1,
                0.0,
            )?;
            1
        };
        let short = self.opts.shortlist;
        if let (Some(k8), true) = (k8, short > 0 && first == 0) {
            mark("shortlist")?;
            if let Some(k9) = k9 {
                k9.head_topk9(
                    stream,
                    (&self.logits, vocab),
                    (vocab, Some(&self.w2_b)),
                    (&self.cand, short),
                    short,
                    n,
                    (&self.topk_val, &self.topk_idx),
                )?;
            } else {
                k8.head_topk(
                    stream,
                    (&self.logits, vocab),
                    (vocab, Some(&self.w2_b)),
                    (&self.cand, short),
                    short,
                    n,
                )?;
            }
        }
        let k11 = self.kernels.k11.as_ref();
        if tree && (k11.is_none() || k8.is_none() || short == 0 || first != 0) {
            return Err(bad(
                "a tree round needs the Phase 11 kernels, the shortlist and the drafted rows' head",
            ));
        }
        mark("selector")?;
        k4.row_copy(stream, &self.zeros, 0, &self.state, 0, self.spec.rank)?;
        for i in 0..n {
            k7.markov_prep(
                stream,
                (&self.state, &self.w1),
                (&self.toks, i),
                (&self.xn, (i + 1) * h),
                (&self.feat, 0),
                &self.concat,
                h,
            )?;
            self.gemvb(
                stream,
                &self.joint,
                (&self.concat, self.concat.len(), 0),
                (&self.gates, self.gates.len(), 0),
                Some(&self.joint_b),
                1,
            )?;
            k7.markov_gate(stream, &self.gates, &self.state, &self.latent)?;
            if tree && i < BRANCHES && i + 1 < n {
                // The state a branch from this step's runner-up starts from.
                k4.row_copy(stream, &self.state, 0, &self.snap, i, self.spec.rank)?;
            }
            let base = (&self.logits, (first + i) * vocab);
            if let (Some(k11), true) = (k11, tree) {
                k11.markov_short_top2(
                    stream,
                    (&self.w2, &self.w2_b),
                    base,
                    &self.latent,
                    (&self.cand, i * short, short),
                    (&self.toks, &self.tok_logit),
                    i + 1,
                    &self.top2,
                )?;
            } else if let (Some(k8), true) = (k8, short > 0) {
                k8.markov_short(
                    stream,
                    (&self.w2, &self.w2_b),
                    base,
                    &self.latent,
                    (&self.cand, i * short, short),
                    (&self.toks, &self.tok_logit),
                    i + 1,
                )?;
            } else {
                k7.markov_head(
                    stream,
                    (&self.w2, &self.w2_b),
                    base,
                    &self.latent,
                    &self.mparts,
                )?;
                k7.argmax_at(stream, &self.mparts, (&self.toks, &self.tok_logit), i + 1)?;
            }
        }
        if let (Some(k11), Some(k8), true) = (k11, k8, tree) {
            mark("branches")?;
            // Branch b continues the runner-up of step b: from the state
            // after step b, the selector's steps b + 1 .. n over the same
            // block rows, its tokens at btoks[8 b + ..].
            for b in 0..BRANCHES.min(n.saturating_sub(1)) {
                let at0 = MAX_BATCH_ROWS * b;
                k4.row_copy(stream, &self.snap, b, &self.state, 0, self.spec.rank)?;
                k8.copy_words(
                    stream,
                    (self.top2.buffer(), TOP2_WORDS * (b + 1)),
                    (self.btoks.buffer(), at0 + b + 1),
                    1,
                )?;
                for j in b + 1..n {
                    k7.markov_prep(
                        stream,
                        (&self.state, &self.w1),
                        (&self.btoks, at0 + j),
                        (&self.xn, (j + 1) * h),
                        (&self.feat, 0),
                        &self.concat,
                        h,
                    )?;
                    self.gemvb(
                        stream,
                        &self.joint,
                        (&self.concat, self.concat.len(), 0),
                        (&self.gates, self.gates.len(), 0),
                        Some(&self.joint_b),
                        1,
                    )?;
                    k7.markov_gate(stream, &self.gates, &self.state, &self.latent)?;
                    k11.markov_short_top2(
                        stream,
                        (&self.w2, &self.w2_b),
                        (&self.logits, (first + j) * vocab),
                        &self.latent,
                        (&self.cand, j * short, short),
                        (&self.btoks, &self.btok_logit),
                        at0 + j + 1,
                        &self.btop2,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Flush `n` rows of `taps` at the next positions eagerly (`n` at most
    /// 8; the stream is synchronized first, so the cursor may move).
    ///
    /// # Errors
    ///
    /// `Shape` for `n` outside `1..=8` or past the caches' positions; as
    /// the launches.
    pub fn flush(&mut self, stream: &Stream, taps: TapSource<'_>, n: usize) -> Result<(), Refusal> {
        if n == 0 || n > MAX_BATCH_ROWS {
            return Err(bad(format!("a flush of {n} rows")));
        }
        self.check_room(self.pos + n)?;
        stream.synchronize()?;
        self.cur_ctx.set(self.pos)?;
        self.record_flush(stream, taps, n)?;
        self.pos += n;
        Ok(())
    }

    /// Skip `n` positions without flushing them (positions no layer will
    /// attend: before every window of the next block).
    pub const fn skip(&mut self, n: usize) {
        self.pos += n;
    }

    fn check_room(&self, end: usize) -> Result<(), Refusal> {
        if end + self.spec.block > self.rope.positions()
            || self
                .layers
                .iter()
                .any(|l| l.window == 0 && end + self.spec.block > l.capacity)
        {
            return Err(bad(format!("position {end} past the drafter's capacity")));
        }
        Ok(())
    }

    fn set_anchor(&self, anchor: u32) -> Result<(), Refusal> {
        let t = anchor as usize;
        if t >= self.spec.vocab {
            return Err(bad(format!("anchor {anchor} past the vocabulary")));
        }
        if let (EmbedDev::Host(table), Some(row)) = (&self.target.embed, &self.anchor_row) {
            let h = self.spec.base.hidden;
            let bits = table
                .get(t * h..(t + 1) * h)
                .ok_or_else(|| bad("the host embedding is shorter than its vocabulary"))?;
            row.write_bits(bits)?;
        }
        let mut ids = vec![0_u32; MAX_BATCH_ROWS];
        ids[0] = anchor;
        self.toks.write(&ids)
    }

    /// One round: flush `m` rows of `taps` (the positions after the last
    /// flushed one; 0 flushes none), then propose `n` tokens (at most
    /// `block - 1`) after `anchor` at the next position, by one launch of
    /// the round's graph (captured on first use) or eagerly, and read the
    /// drafted tokens. On the drafter's own stream when its lane is on
    /// (after everything queued on `stream` before the call), else on
    /// `stream`.
    ///
    /// # Errors
    ///
    /// `Shape` for `m` past 8, `n` of 0 or past the block, an anchor past
    /// the vocabulary or a block past the capacity; as the launches.
    pub fn round(
        &mut self,
        stream: &Stream,
        taps: TapSource<'_>,
        (m, anchor, n): (usize, u32, usize),
        graph: bool,
    ) -> Result<Drafted, Refusal> {
        self.round_after(stream, None, taps, (m, anchor, n), graph)
    }

    /// [`Self::round`], but on the lane after `after`'s last record alone
    /// (a verification's end, so a commit queued on `stream` since runs
    /// beside the round) when the lane is on and `after` is given.
    ///
    /// # Errors
    ///
    /// As [`Self::round`].
    pub fn round_after(
        &mut self,
        stream: &Stream,
        after: Option<&Event>,
        taps: TapSource<'_>,
        (m, anchor, n): (usize, u32, usize),
        graph: bool,
    ) -> Result<Drafted, Refusal> {
        self.round_inner(stream, after, taps, (m, anchor, n), (graph, false))
    }

    /// [`Self::round_after`] for a tree round, by its graph: the same main
    /// path (the drafted tokens), each step's runner-up and both
    /// probabilities over the shortlist ([`Drafted::steps`]), and the
    /// selector's continuations of the first two steps' runner-ups
    /// ([`Drafted::branches`], each to the main path's depth).
    ///
    /// # Errors
    ///
    /// `Shape` without the Phase 11 kernels, the shortlist, the drafted
    /// rows' head or the staging; as [`Self::round_after`].
    pub fn round_tree(
        &mut self,
        stream: &Stream,
        after: Option<&Event>,
        taps: TapSource<'_>,
        (m, anchor, n): (usize, u32, usize),
    ) -> Result<Drafted, Refusal> {
        if !self.runs_trees() {
            return Err(bad(
                "a tree round needs the Phase 11 kernels, the shortlist, the drafted rows' head and the staging",
            ));
        }
        self.round_inner(stream, after, taps, (m, anchor, n), (true, true))
    }

    /// Draft trees by `settings` (`None`: linear drafts, the default);
    /// [`super::speculate::speculate_from`] runs them when the verifier runs
    /// trees too.
    ///
    /// # Errors
    ///
    /// `Shape` for a ratio that is not a number at least 0 or a split depth
    /// outside 1 to 2.
    pub fn use_tree(&mut self, settings: Option<TreeSettings>) -> Result<(), Refusal> {
        let valid = |t: &TreeSettings| {
            t.min_ratio.is_finite() && t.min_ratio >= 0.0 && (1..=2).contains(&t.max_split_depth)
        };
        if let Some(t) = settings.filter(|t| !valid(t)) {
            return Err(bad(format!("tree settings {t:?}")));
        }
        self.tree = settings;
        Ok(())
    }

    /// The tree settings ([`Self::use_tree`]).
    #[must_use]
    pub const fn tree_settings(&self) -> Option<TreeSettings> {
        self.tree
    }

    /// Whether [`Self::round_tree`] runs: the Phase 11 and 8 kernels, the
    /// shortlist, the head over the drafted rows alone, and the staging.
    #[must_use]
    pub fn runs_trees(&self) -> bool {
        self.kernels.k11.is_some()
            && self.kernels.k8.is_some()
            && self.opts.shortlist > 0
            && self.opts.drafted_rows_only
            && self.staged
    }

    fn round_inner(
        &mut self,
        stream: &Stream,
        after: Option<&Event>,
        taps: TapSource<'_>,
        (m, anchor, n): (usize, u32, usize),
        (graph, tree): (bool, bool),
    ) -> Result<Drafted, Refusal> {
        if m > MAX_BATCH_ROWS || n == 0 || n >= self.spec.block {
            return Err(bad(format!("a round flushing {m} and drafting {n}")));
        }
        if self.pos + m == 0 {
            return Err(bad("a block before any context"));
        }
        self.check_room(self.pos + m)?;
        let p = self.pos + m;
        if !self.staged {
            stream.synchronize()?;
            self.cur_ctx.set(self.pos)?;
            self.cur_blk.set(p)?;
            self.cur_att.set(p + self.spec.block - 1)?;
            self.set_anchor(anchor)?;
            self.launch_round(stream, taps, (m, n, false), graph)?;
            self.pos = p;
            let toks = self.toks.read_on(stream)?;
            self.device_ms = self.timers.0.elapsed_ms(&self.timers.1)?;
            return Ok(Drafted {
                tokens: toks[1..=n].to_vec(),
                steps: Vec::new(),
                branches: Vec::new(),
            });
        }
        let lane = Rc::clone(&self.lane);
        let run = if self.lane_on {
            let (side, ready) = &*lane;
            let ev = if let Some(ev) = after {
                ev
            } else {
                ready.record_on(stream)?;
                ready
            };
            side.wait_event(ev)?;
            side
        } else {
            stream
        };
        // Every word staged before any copy is queued (a staging write waits
        // for the copies in flight).
        let row = self.stage_anchor(anchor)?;
        let at = |q: usize| [q as u32, q as u32 + 1];
        stage(&self.staging, ST_CTX, &at(self.pos))?;
        stage(&self.staging, ST_BLK, &at(p))?;
        stage(&self.staging, ST_ATT, &at(p + self.spec.block - 1))?;
        self.cur_ctx
            .words()
            .upload_from(run, (&self.staging, ST_CTX), 2)?;
        self.cur_blk
            .words()
            .upload_from(run, (&self.staging, ST_BLK), 2)?;
        self.cur_att
            .words()
            .upload_from(run, (&self.staging, ST_ATT), 2)?;
        self.toks
            .upload_from(run, (&self.staging, ST_TOKS), MAX_BATCH_ROWS)?;
        if let (true, Some(r)) = (row, &self.anchor_row) {
            let h = self.spec.base.hidden;
            r.bits().upload_from(run, (&self.staging, ST_ROW), h)?;
        }
        self.launch_round(run, taps, (m, n, tree), graph)?;
        self.toks
            .download_into(run, (&self.staging, ST_OUT), n + 1)?;
        if tree {
            self.top2
                .download_into(run, (&self.staging, ST_TOP2), TOP2_WORDS * (n + 1))?;
            self.btoks
                .download_into(run, (&self.staging, ST_BTOKS), BRANCHES * MAX_BATCH_ROWS)?;
            self.btop2.download_into(
                run,
                (&self.staging, ST_BTOP2),
                TOP2_WORDS * BRANCHES * MAX_BATCH_ROWS,
            )?;
        }
        self.pos = p;
        let toks: Vec<u32> = staged(&self.staging, ST_OUT, n + 1)?;
        self.device_ms = self.timers.0.elapsed_ms(&self.timers.1)?;
        let (steps, branches) = if tree {
            self.read_tree(&toks, n)?
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Drafted {
            tokens: toks[1..=n].to_vec(),
            steps,
            branches,
        })
    }

    /// A tree round's main steps and branches from its staged records.
    fn read_tree(&self, toks: &[u32], n: usize) -> Result<(Vec<DraftStep>, Vec<Branch>), Refusal> {
        let top2: Vec<u32> = staged(&self.staging, ST_TOP2, TOP2_WORDS * (n + 1))?;
        let btoks: Vec<u32> = staged(&self.staging, ST_BTOKS, BRANCHES * MAX_BATCH_ROWS)?;
        let btop2: Vec<u32> = staged(
            &self.staging,
            ST_BTOP2,
            TOP2_WORDS * BRANCHES * MAX_BATCH_ROWS,
        )?;
        let record = |words: &[u32], at: usize| {
            let mut r = [0_u32; TOP2_WORDS];
            r.copy_from_slice(&words[TOP2_WORDS * at..TOP2_WORDS * (at + 1)]);
            r
        };
        let steps = (0..n)
            .map(|i| {
                let r = record(&top2, i + 1);
                let (p1, p2) = step_probabilities(r);
                DraftStep {
                    top1: toks[i + 1],
                    p1,
                    top2: r[0],
                    p2,
                }
            })
            .collect();
        let branches = (0..BRANCHES)
            .map(|b| {
                let at0 = MAX_BATCH_ROWS * b;
                (b + 1..n)
                    .map(|j| {
                        let (p, _) = step_probabilities(record(&btop2, at0 + j + 1));
                        (btoks[at0 + j + 1], p)
                    })
                    .collect()
            })
            .collect();
        Ok((steps, branches))
    }

    /// The round's launches between its two timing events, by its graph
    /// (captured on first use) or eagerly.
    fn launch_round(
        &mut self,
        stream: &Stream,
        taps: TapSource<'_>,
        key: (usize, usize, bool),
        graph: bool,
    ) -> Result<(), Refusal> {
        self.timers.0.record_on(stream)?;
        if graph {
            if !self.graphs.contains_key(&key) {
                let g = stream.capture(|s| self.record_round(s, taps, key))?;
                self.graphs.insert(key, g);
            }
            self.graphs
                .get(&key)
                .ok_or_else(|| bad("a lost graph"))?
                .launch(stream)?;
        } else {
            self.record_round(stream, taps, key)?;
        }
        self.timers.1.record_on(stream)
    }

    /// Stage the anchor's ids (and its embedding row for a host-kept
    /// table); whether a row was staged.
    fn stage_anchor(&self, anchor: u32) -> Result<bool, Refusal> {
        let t = anchor as usize;
        if t >= self.spec.vocab {
            return Err(bad(format!("anchor {anchor} past the vocabulary")));
        }
        let mut ids = [0_u32; MAX_BATCH_ROWS];
        ids[0] = anchor;
        stage(&self.staging, ST_TOKS, &ids)?;
        if let (EmbedDev::Host(table), Some(_)) = (&self.target.embed, &self.anchor_row) {
            let h = self.spec.base.hidden;
            let bits = table
                .get(t * h..(t + 1) * h)
                .ok_or_else(|| bad("the host embedding is shorter than its vocabulary"))?;
            stage(&self.staging, ST_ROW, bits)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Copy a round's words by pinned staging on its stream (`true`, the
    /// default) or by Phase 7's synchronous uploads and read (`false`).
    pub const fn use_staging(&mut self, on: bool) {
        self.staged = on;
    }

    /// Run rounds on the drafter's own stream (`true`, the default: a
    /// commit queued after a verification runs beside the next round) or on
    /// the caller's (`false`). Staged rounds only.
    pub const fn use_lane(&mut self, on: bool) {
        self.lane_on = on;
    }

    fn record_round(
        &self,
        stream: &Stream,
        taps: TapSource<'_>,
        (m, n, tree): (usize, usize, bool),
    ) -> Result<(), Refusal> {
        if m > 0 {
            self.record_flush(stream, taps, m)?;
        }
        self.record_block(stream, (n, tree), &mut |_| Ok(()))
    }

    /// A block's device milliseconds by stage: `n` drafted after `anchor`
    /// at the next position, eagerly, an event at every stage change (the
    /// stages summed over the layers). The block's own cache rows are
    /// written as a round's are.
    ///
    /// # Errors
    ///
    /// As [`Self::round`] and the events.
    pub fn profile_block(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        (anchor, n): (u32, usize),
    ) -> Result<Vec<(&'static str, f64)>, Refusal> {
        if n == 0 || n >= self.spec.block || self.pos == 0 {
            return Err(bad(format!("a profiled block of {n} at {}", self.pos)));
        }
        self.check_room(self.pos)?;
        stream.synchronize()?;
        self.cur_blk.set(self.pos)?;
        self.cur_att.set(self.pos + self.spec.block - 1)?;
        self.set_anchor(anchor)?;
        let mut marks: Vec<(&'static str, Event)> = Vec::new();
        self.record_block(stream, (n, false), &mut |stage| {
            let e = ctx.event()?;
            e.record_on(stream)?;
            marks.push((stage, e));
            Ok(())
        })?;
        let end = ctx.event()?;
        end.record_on(stream)?;
        end.synchronize()?;
        let mut out: Vec<(&'static str, f64)> = Vec::new();
        for (i, (stage, e)) in marks.iter().enumerate() {
            let next = marks.get(i + 1).map_or(&end, |(_, n)| n);
            let ms = f64::from(e.elapsed_ms(next)?);
            match out.iter_mut().find(|(s, _)| s == stage) {
                Some((_, acc)) => *acc += ms,
                None => out.push((stage, ms)),
            }
        }
        Ok(out)
    }

    /// The last round's device milliseconds (its launches, by events).
    #[must_use]
    pub const fn last_device_ms(&self) -> f32 {
        self.device_ms
    }

    /// Drop the captured round graphs (after the tap source's buffers are
    /// replaced: a graph names its buffers).
    pub fn drop_graphs(&mut self) {
        self.graphs.clear();
    }

    /// The last block's normed rows (`[8, hidden]`) and the head's logits
    /// of rows `0 ..= n` (`[8, vocab]`), read after a sync (for tests).
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::read_on`].
    pub fn last_block(&self, stream: &Stream) -> Result<(Vec<f32>, Vec<f32>), Refusal> {
        Ok((self.xn.read_on(stream)?, self.logits.read_on(stream)?))
    }

    /// The last block's shortlists (`[8, shortlist]`, step `i`'s at row
    /// `i`; one unused word with no shortlist), read after a sync (for
    /// tests).
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::read_on`].
    pub fn shortlists(&self, stream: &Stream) -> Result<Vec<u32>, Refusal> {
        self.cand.read_on(stream)
    }

    /// The selector's feature (the last flushed row's Markov mix), read
    /// after a sync (for tests).
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::read_on`].
    pub fn feature(&self, stream: &Stream) -> Result<Vec<f32>, Refusal> {
        self.feat.read_on(stream)
    }

    /// Layer `l`'s cache read back after a sync (for tests).
    ///
    /// # Errors
    ///
    /// `Shape` for a layer past the last; as [`Q8KvCache::download`].
    pub fn cache(
        &self,
        stream: &Stream,
        l: usize,
    ) -> Result<(super::super::Q8HostMatrix, super::super::Q8HostMatrix), Refusal> {
        stream.synchronize()?;
        self.layers
            .get(l)
            .ok_or_else(|| bad(format!("no layer {l}")))?
            .cache
            .download()
    }
}
