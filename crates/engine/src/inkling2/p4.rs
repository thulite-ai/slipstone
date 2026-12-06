//! Inkling2's Phase 4 kernels ([`INKLING2_P4_PTX`], a third module, so the
//! Phase 2 and Phase 3 modules stay exactly as reviewed) and their typed,
//! length-checked launch wrappers ([`Inkling2P4Kernels`]): the decode
//! building blocks a whole Inkling2 or `dspark` step needs beyond the
//! projections, the convolution, the router and the attention.
//!
//! | kernel | operation (the reference model code) |
//! |---|---|
//! | `bf16_embed_lookup_f32` | one token's BF16 embedding row, the token read on the device |
//! | `attn_res_mix_f32` | `graph/residual.rs` `mix_residuals`: softmax attention across residual blocks |
//! | `head_rmsnorm_rope_f32` | per-head RMS norm, weight, `clip_l2`, log scaling and `NeoX` `RoPE` (Inkling2's Q, K and V; `dspark`'s Q and K) |
//! | `moe_nvfp4_gemv_f32` | the routed experts' NVFP4 projections, each route's expert read on the device |
//! | `moe_weighted_accum_f32` | the routes' weighted sum, the weights read on the device |
//! | `swiglu_f32` | `silu(gate) * up` (`dspark`'s feed-forward), or `sigmoid(gate) * up` (Inkling2's attention gate) |
//! | `logit_softcap_argmax_f32` | `softcap_owned` in place and the greedy token, on the device |
//! | `row_copy_f32` | one row between buffers (the residual history) |
//! | `message_gate_f32` | the loop controller's `input (1 - tanh f) + message tanh g` |
//! | `rel_clip_table_f32` | the relative position table: `clip_l2` of `wr_du`'s output by `rel_l2_clip_scale`, the log scaling, times `rel_logits_proj.proj` |
//!
//! Nothing here copies to the host: a routed layer and a whole decode step
//! (embedding to sampled token) run with no synchronisation, so a stream
//! capture can hold them.
#![forbid(unsafe_code)]

use super::{
    BLOCK_THREADS, Bf16Matrix, DeviceSlice, EntrySpec, HEAD_DIM, NVFP4_BLOCK, Nvfp4HostMatrix,
    exact_len, parse_entries, ptx4, shape, u32_of,
};
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};

use KernelParam::{F32, Pointer as P, U32};

/// The Phase 4 module's PTX text.
pub const INKLING2_P4_PTX: ApprovedPtx = ApprovedPtx::new("inkling2-phase4", ptx4::TEXT_P4);

/// The ten entries of [`INKLING2_P4_PTX`], in source order. Loading refuses
/// a text whose own `.entry` lists differ.
pub const P4_ENTRIES: [EntrySpec; 10] = [
    EntrySpec {
        name: "bf16_embed_lookup_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "attn_res_mix_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, F32, F32, U32],
    },
    EntrySpec {
        name: "head_rmsnorm_rope_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32, F32, F32, F32],
    },
    EntrySpec {
        name: "moe_nvfp4_gemv_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "moe_weighted_accum_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "swiglu_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "logit_softcap_argmax_f32",
        params: &[P, P, P, U32, F32],
    },
    EntrySpec {
        name: "row_copy_f32",
        params: &[P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "message_gate_f32",
        params: &[P, P, P, P, P, U32],
    },
    EntrySpec {
        name: "rel_clip_table_f32",
        params: &[P, P, P, P, U32, U32, U32, F32, F32],
    },
];

/// The most sources one residual mix takes (its shared logits).
pub const MAX_MIX_SOURCES: usize = 64;

/// Go `residualEpsilon` (`residual.go:10`): the residual mix's RMS norm and
/// `clip_l2`'s floor under the norm.
pub const RESIDUAL_EPSILON: f32 = 1e-6;

/// Threads of `head_rmsnorm_rope_f32`'s block: one per element of a head.
const HEAD_THREADS: u32 = 128;

/// The most routes a `MoE` launch spreads over its grid's y dimension.
const MAX_ROUTES: usize = 65_535;

/// Inkling2's log scaling of a global layer's query for the token at `pos`
/// (`graph/attention.rs` `SelfAttention::forward`): `1 + alpha *
/// ln(max((pos + 1) / floor, 1))` in `f64`, rounded once; 1 when `alpha` is
/// 0 or `floor` is not positive (Go's `logFloor > 0 && logAlpha != 0`).
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "a position far below 2^52, the result rounded once to f32"
)]
pub fn log_scale_tau(alpha: f32, floor: f32, pos: usize) -> f32 {
    if alpha == 0.0 || floor <= 0.0 {
        return 1.0;
    }
    let length = (pos as f64) + 1.0;
    let ratio = (length / f64::from(floor)).max(1.0);
    (1.0 + f64::from(alpha) * ratio.ln()) as f32
}

/// A stacked NVFP4 expert bank in device memory: `experts` matrices of
/// `rows x k`, packed words `[experts, rows, k / 8]`, E4M3 scales
/// `[experts, rows, k / 16]`, and one global scale per expert.
#[derive(Debug)]
pub struct Nvfp4Bank {
    experts: u32,
    rows: u32,
    k: u32,
    packed: DeviceSlice<u32>,
    scales: DeviceSlice<u8>,
    gscales: DeviceSlice<f32>,
}

impl Nvfp4Bank {
    /// Upload `experts` (all one shape) as one bank.
    ///
    /// # Errors
    ///
    /// `Shape` for no experts or experts of different shapes; `Size` past
    /// `u32`; as [`DeviceSlice::upload`].
    pub fn upload(ctx: &Context, experts: &[Nvfp4HostMatrix]) -> Result<Nvfp4Bank, Refusal> {
        let first = experts
            .first()
            .ok_or_else(|| shape("nvfp4 bank", "no experts"))?;
        let (rows, k) = (first.rows(), first.k());
        let mut packed = Vec::new();
        let mut scales = Vec::new();
        let mut gscales = Vec::new();
        for m in experts {
            if (m.rows(), m.k()) != (rows, k) {
                return Err(shape("nvfp4 bank", "experts of different shapes"));
            }
            packed.extend_from_slice(m.packed());
            scales.extend_from_slice(m.scales());
            gscales.push(m.global_scale());
        }
        // The kernel's offsets into the bank are 64-bit: only each
        // dimension must be a u32, not the bank's total.
        let words = k
            .checked_div(8)
            .and_then(|w| w.checked_mul(rows))
            .and_then(|w| w.checked_mul(experts.len()))
            .ok_or(Refusal::Size)?;
        exact_len("nvfp4 bank", "packed words", Some(words), packed.len())?;
        Ok(Nvfp4Bank {
            experts: u32_of(experts.len())?,
            rows: u32_of(rows)?,
            k: u32_of(k)?,
            packed: DeviceSlice::upload(ctx, &packed)?,
            scales: DeviceSlice::upload(ctx, &scales)?,
            gscales: DeviceSlice::upload(ctx, &gscales)?,
        })
    }

    /// Experts.
    #[must_use]
    pub const fn experts(&self) -> u32 {
        self.experts
    }

    /// Rows of each expert.
    #[must_use]
    pub const fn rows(&self) -> u32 {
        self.rows
    }

    /// Columns of each expert.
    #[must_use]
    pub const fn k(&self) -> u32 {
        self.k
    }

    /// Device bytes.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.packed
            .buffer()
            .bytes()
            .saturating_add(self.scales.buffer().bytes())
            .saturating_add(self.gscales.buffer().bytes())
    }
}

/// A `NeoX` `RoPE` table in device memory: for each position `p < positions`
/// and pair `j < rope_dim / 2`, `(cos, sin)` of `p * base^(-2j / rope_dim)`,
/// computed in `f64` and rounded once.
#[derive(Debug)]
pub struct RopeTable {
    positions: u32,
    rope_dim: u32,
    base: f32,
    pairs: DeviceSlice<f32>,
}

impl RopeTable {
    /// The table's values, `[positions, rope_dim / 2, 2]`.
    ///
    /// # Errors
    ///
    /// `Shape` for no positions, a `rope_dim` that is 0, odd or past 128,
    /// or a base that is not finite and above 1.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "positions and pair indices far below 2^52; each value rounded once to f32"
    )]
    pub fn values(positions: usize, rope_dim: usize, base: f32) -> Result<Vec<f32>, Refusal> {
        if positions == 0
            || rope_dim == 0
            || !rope_dim.is_multiple_of(2)
            || rope_dim > HEAD_DIM
            || !base.is_finite()
            || base <= 1.0
        {
            return Err(shape(
                "rope table",
                format!("{positions} positions, rope_dim {rope_dim}, base {base}"),
            ));
        }
        let half = rope_dim.checked_div(2).unwrap_or(0);
        let len = positions
            .checked_mul(half)
            .and_then(|n| n.checked_mul(2))
            .ok_or(Refusal::Size)?;
        let mut out = Vec::with_capacity(len);
        for p in 0..positions {
            for j in 0..half {
                let exponent = -2.0 * (j as f64) / (rope_dim as f64);
                let angle = (p as f64) * f64::from(base).powf(exponent);
                out.push(angle.cos() as f32);
                out.push(angle.sin() as f32);
            }
        }
        Ok(out)
    }

    /// Upload the table for `positions` positions.
    ///
    /// # Errors
    ///
    /// As [`RopeTable::values`] and [`DeviceSlice::upload`]; `Size` past
    /// `u32`.
    pub fn upload(
        ctx: &Context,
        positions: usize,
        rope_dim: usize,
        base: f32,
    ) -> Result<RopeTable, Refusal> {
        let values = RopeTable::values(positions, rope_dim, base)?;
        u32_of(values.len())?;
        Ok(RopeTable {
            positions: u32_of(positions)?,
            rope_dim: u32_of(rope_dim)?,
            base,
            pairs: DeviceSlice::upload(ctx, &values)?,
        })
    }

    /// Positions held.
    #[must_use]
    pub const fn positions(&self) -> u32 {
        self.positions
    }

    /// The rotated width.
    #[must_use]
    pub const fn rope_dim(&self) -> u32 {
        self.rope_dim
    }

    /// The frequency base.
    #[must_use]
    pub const fn base(&self) -> f32 {
        self.base
    }
}

/// Row indices into a residual arena, uploaded once and never written by a
/// kernel, so the host copy bounds every index the mix reads.
#[derive(Debug)]
pub struct RowList {
    host: Vec<u32>,
    device: DeviceSlice<u32>,
}

impl RowList {
    /// Upload `rows`.
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::upload`] (no rows is `Shape`).
    pub fn upload(ctx: &Context, rows: &[u32]) -> Result<RowList, Refusal> {
        Ok(RowList {
            host: rows.to_vec(),
            device: DeviceSlice::upload(ctx, rows)?,
        })
    }

    /// The indices.
    #[must_use]
    pub fn rows(&self) -> &[u32] {
        &self.host
    }

    /// The device rows.
    #[must_use]
    pub(super) const fn device(&self) -> &DeviceSlice<u32> {
        &self.device
    }
}

/// The sources of one residual mix: `n` rows of `arena` (rows of `hidden`)
/// named by `rows[first..first + n]`.
#[derive(Clone, Copy, Debug)]
pub struct MixSources<'a> {
    /// The residual history, `[arena rows, hidden]`.
    pub arena: &'a DeviceSlice<f32>,
    /// The row list.
    pub rows: &'a RowList,
    /// The first index used.
    pub first: usize,
    /// Sources (`1..=64`).
    pub n: usize,
}

/// A per-head weight: one 128 for every head, or `[heads, 128]`.
#[derive(Clone, Copy, Debug)]
pub struct HeadWeight<'a> {
    /// The weights.
    pub values: &'a DeviceSlice<f32>,
    /// `[heads, 128]` (else one 128 shared).
    pub per_head: bool,
}

/// A head's rotary embedding at one position.
#[derive(Clone, Copy, Debug)]
pub struct HeadRope<'a> {
    /// The table.
    pub table: &'a RopeTable,
    /// The token's position (below the table's positions).
    pub pos: u32,
}

/// What [`Inkling2P4Kernels::head_norm`] does to each head, in order: an
/// RMS norm, a weight, `clip_l2` (`clip > 0`), the scale `tau`, and RoPE.
#[derive(Clone, Copy, Debug)]
pub struct HeadNorm<'a> {
    /// The RMS norm (no weight of its own).
    pub rmsnorm: bool,
    /// The norm's epsilon.
    pub eps: f32,
    /// The weight, if any.
    pub weight: Option<HeadWeight<'a>>,
    /// `clip_l2`'s threshold (0 or less is off).
    pub clip: f32,
    /// The scale ([`log_scale_tau`]; 1 is off).
    pub tau: f32,
    /// The rotary embedding, if any.
    pub rope: Option<HeadRope<'a>>,
}

impl HeadNorm<'_> {
    /// Nothing at all (a copy).
    #[must_use]
    pub const fn none() -> HeadNorm<'static> {
        HeadNorm {
            rmsnorm: false,
            eps: 0.0,
            weight: None,
            clip: 0.0,
            tau: 1.0,
            rope: None,
        }
    }
}

/// One relative position table's operands ([`Inkling2P4Kernels::rel_clip_table`]).
#[derive(Clone, Copy, Debug)]
pub struct RelTable<'a> {
    /// `wr_du`'s output, `[heads, d_rel]`.
    pub r: &'a DeviceSlice<f32>,
    /// `rel_l2_clip_scale`, `[heads, d_rel]`.
    pub scale: &'a DeviceSlice<f32>,
    /// `rel_logits_proj.proj`, `[d_rel, range]`.
    pub proj: &'a DeviceSlice<f32>,
    /// Heads.
    pub heads: usize,
    /// The relative projection's width per head.
    pub d_rel: usize,
    /// Distances in the table.
    pub range: usize,
    /// `rel_l2_clip_threshold` (0: no clip).
    pub clip: f32,
    /// The log scaling (1 on local layers).
    pub tau: f32,
}

/// The loaded Phase 4 module and its ten kernels, launched on a stream
/// (capturable into a graph).
#[derive(Debug)]
pub struct Inkling2P4Kernels {
    module: Module,
    embed: Function,
    mix: Function,
    head: Function,
    moe: Function,
    accum: Function,
    swiglu: Function,
    argmax: Function,
    copy: Function,
    gate: Function,
    rel: Function,
}

fn blocks_for(n: usize) -> Result<u32, Refusal> {
    Ok(u32_of(n)?.div_ceil(BLOCK_THREADS))
}

impl Inkling2P4Kernels {
    /// Check [`INKLING2_P4_PTX`]'s entries against [`P4_ENTRIES`], JIT-load
    /// it in `ctx`, and resolve the ten entries.
    ///
    /// # Errors
    ///
    /// `Shape` for a text whose entries differ from the table; as
    /// [`Context::load_approved`] and [`Module::function_typed`].
    pub fn load(ctx: &Context) -> Result<Inkling2P4Kernels, Refusal> {
        let declared = parse_entries(INKLING2_P4_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = P4_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("ptx", "the .entry lists differ from P4_ENTRIES"));
        }
        let module = ctx.load_approved(&INKLING2_P4_PTX)?;
        let f = |i: usize| -> Result<Function, Refusal> {
            let e = P4_ENTRIES.get(i).ok_or(Refusal::Size)?;
            module.function_typed(e.name, e.params.to_vec())
        };
        Ok(Inkling2P4Kernels {
            embed: f(0)?,
            mix: f(1)?,
            head: f(2)?,
            moe: f(3)?,
            accum: f(4)?,
            swiglu: f(5)?,
            argmax: f(6)?,
            copy: f(7)?,
            gate: f(8)?,
            rel: f(9)?,
            module,
        })
    }

    /// The loaded module.
    #[must_use]
    pub const fn module(&self) -> &Module {
        &self.module
    }

    /// The ten functions, in [`P4_ENTRIES`] order.
    #[must_use]
    pub fn functions(&self) -> [&Function; 10] {
        [
            &self.embed,
            &self.mix,
            &self.head,
            &self.moe,
            &self.accum,
            &self.swiglu,
            &self.argmax,
            &self.copy,
            &self.gate,
            &self.rel,
        ]
    }

    /// `out = table[ids[slot]]` widened from BF16 (`table` is `[vocab,
    /// hidden]`); an id past the vocabulary that the device wrote gives
    /// zeros.
    ///
    /// # Errors
    ///
    /// `Shape` for `out` of another width or a `slot` past `ids`; otherwise
    /// as a launch.
    pub fn embed_lookup(
        &self,
        stream: &Stream,
        table: &Bf16Matrix,
        ids: &DeviceSlice<u32>,
        slot: usize,
        out: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let k = "bf16_embed_lookup";
        exact_len(k, "out", usize::try_from(table.k()).ok(), out.len())?;
        if slot >= ids.len() {
            return Err(shape(k, format!("slot {slot} past {} ids", ids.len())));
        }
        let args = [
            table.bits.arg(),
            ids.arg(),
            out.arg(),
            Arg::U32(table.rows()),
            Arg::U32(table.k()),
            Arg::U32(u32_of(slot)?),
        ];
        self.embed.launch_dims(
            Some(stream),
            LaunchDims::linear(table.k().div_ceil(BLOCK_THREADS), BLOCK_THREADS),
            &args,
        )
    }

    /// `out = mix_residuals(sources, queries[query_row])`: softmax attention
    /// of the query over the RMS-normed sources (scale `1 / sqrt(hidden)`),
    /// the result the sources' (normalized, with `normalize`) weighted sum.
    ///
    /// # Errors
    ///
    /// `Shape` for 0 or more than 64 sources, a row list or row past its
    /// buffer, a query row past `queries`, `out` of another width, or `out`
    /// aliasing an input; otherwise as a launch.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "Go float32(1/math.Sqrt(float64(width))), a width far below 2^52"
    )]
    pub fn attn_res_mix(
        &self,
        stream: &Stream,
        src: MixSources<'_>,
        queries: &DeviceSlice<f32>,
        query_row: usize,
        out: &DeviceSlice<f32>,
        normalize: bool,
    ) -> Result<(), Refusal> {
        let k = "attn_res_mix";
        let hidden = out.len();
        if src.n == 0 || src.n > MAX_MIX_SOURCES {
            return Err(shape(k, format!("{} sources, 1..=64", src.n)));
        }
        let arena_rows = src.arena.len().checked_div(hidden).unwrap_or(0);
        exact_len(k, "arena", arena_rows.checked_mul(hidden), src.arena.len())?;
        let query_rows = queries.len().checked_div(hidden).unwrap_or(0);
        exact_len(k, "queries", query_rows.checked_mul(hidden), queries.len())?;
        if query_row >= query_rows {
            return Err(shape(k, format!("query row {query_row} of {query_rows}")));
        }
        let end = src.first.checked_add(src.n).ok_or(Refusal::Size)?;
        let used = src
            .rows
            .rows()
            .get(src.first..end)
            .ok_or_else(|| shape(k, "the row list is shorter than first + n"))?;
        if used
            .iter()
            .any(|&r| usize::try_from(r).map_or(true, |r| r >= arena_rows))
        {
            return Err(shape(k, "a row past the arena"));
        }
        if out.is_same(src.arena) || out.is_same(queries) {
            return Err(shape(k, "out aliases an input"));
        }
        let scale = (1.0 / (hidden as f64).sqrt()) as f32;
        let args = [
            src.arena.arg(),
            src.rows.device.arg(),
            queries.arg(),
            out.arg(),
            Arg::U32(u32_of(src.first)?),
            Arg::U32(u32_of(src.n)?),
            Arg::U32(u32_of(query_row)?),
            Arg::U32(u32_of(hidden)?),
            Arg::F32(RESIDUAL_EPSILON),
            Arg::F32(scale),
            Arg::U32(u32::from(normalize)),
        ];
        self.mix
            .launch_dims(Some(stream), LaunchDims::linear(1, BLOCK_THREADS), &args)
    }

    /// Each 128-wide head of `x` (`[heads, 128]`) through `norm` into `out`
    /// (`out` may be `x`).
    ///
    /// # Errors
    ///
    /// `Shape` for operands of other lengths, a weight of another shape, or
    /// a position past the RoPE table; otherwise as a launch.
    pub fn head_norm(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        heads: usize,
        norm: HeadNorm<'_>,
    ) -> Result<(), Refusal> {
        let k = "head_rmsnorm_rope";
        let width = heads.checked_mul(HEAD_DIM);
        if heads == 0 {
            return Err(shape(k, "0 heads"));
        }
        exact_len(k, "x", width, x.len())?;
        exact_len(k, "out", width, out.len())?;
        let mut mode = u32::from(norm.rmsnorm);
        let (weight_arg, stride) = match norm.weight {
            Some(w) => {
                let (len, stride) = if w.per_head {
                    (width, HEAD_DIM)
                } else {
                    (Some(HEAD_DIM), 0)
                };
                exact_len(k, "weight", len, w.values.len())?;
                mode |= 2;
                (w.values.arg(), stride)
            }
            None => (x.arg(), 0),
        };
        let (table_arg, rope_dim, pos) = match norm.rope {
            Some(r) => {
                if r.pos >= r.table.positions {
                    return Err(shape(
                        k,
                        format!("position {} past the table's {}", r.pos, r.table.positions),
                    ));
                }
                (r.table.pairs.arg(), r.table.rope_dim, r.pos)
            }
            None => (x.arg(), 0, 0),
        };
        let args = [
            x.arg(),
            out.arg(),
            weight_arg,
            table_arg,
            Arg::U32(u32_of(heads)?),
            Arg::U32(mode),
            Arg::U32(u32_of(stride)?),
            Arg::U32(rope_dim),
            Arg::U32(pos),
            Arg::F32(norm.eps),
            Arg::F32(norm.clip),
            Arg::F32(norm.tau),
        ];
        self.head.launch_dims(
            Some(stream),
            LaunchDims::linear(u32_of(heads)?, HEAD_THREADS),
            &args,
        )
    }

    /// The routed experts' projection: for each route `s < indices.len()`,
    /// `y[s] = bank[indices[s]] x[s]` (`x[s]` the one shared input, or with
    /// `per_route` the route's own row of `x`).
    ///
    /// # Errors
    ///
    /// `Shape` for operands of other lengths, more than 65,535 routes, or
    /// `y` aliasing `x`; otherwise as a launch.
    pub fn moe_nvfp4_gemv(
        &self,
        stream: &Stream,
        bank: &Nvfp4Bank,
        indices: &DeviceSlice<u32>,
        x: &DeviceSlice<f32>,
        y: &DeviceSlice<f32>,
        per_route: bool,
    ) -> Result<(), Refusal> {
        let k = "moe_nvfp4_gemv";
        let routes = indices.len();
        if routes > MAX_ROUTES {
            return Err(shape(k, format!("{routes} routes")));
        }
        let cols = usize::try_from(bank.k).map_err(|_| Refusal::Size)?;
        let rows = usize::try_from(bank.rows).map_err(|_| Refusal::Size)?;
        let x_len = if per_route {
            routes.checked_mul(cols)
        } else {
            Some(cols)
        };
        exact_len(k, "x", x_len, x.len())?;
        exact_len(k, "y", routes.checked_mul(rows), y.len())?;
        u32_of(y.len())?;
        if !cols.is_multiple_of(NVFP4_BLOCK) {
            return Err(shape(k, "k not a multiple of 16"));
        }
        if x.is_same(y) {
            return Err(shape(k, "y aliases x"));
        }
        let args = [
            bank.packed.arg(),
            bank.scales.arg(),
            bank.gscales.arg(),
            indices.arg(),
            x.arg(),
            y.arg(),
            Arg::U32(bank.experts),
            Arg::U32(bank.rows),
            Arg::U32(bank.k),
            Arg::U32(u32_of(routes)?),
            Arg::U32(if per_route { bank.k } else { 0 }),
        ];
        let dims = LaunchDims {
            grid: [bank.rows, u32_of(routes)?, 1],
            block: [BLOCK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.moe.launch_dims(Some(stream), dims, &args)
    }

    /// `out[j] = sum_s weights[s] * down[s][j]` (`down` is `[routes,
    /// out.len()]`).
    ///
    /// # Errors
    ///
    /// `Shape` for operands of other lengths or `out` aliasing an input;
    /// otherwise as a launch.
    pub fn moe_weighted_accum(
        &self,
        stream: &Stream,
        down: &DeviceSlice<f32>,
        weights: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let k = "moe_weighted_accum";
        exact_len(k, "down", weights.len().checked_mul(out.len()), down.len())?;
        u32_of(down.len())?;
        if out.is_same(down) || out.is_same(weights) {
            return Err(shape(k, "out aliases an input"));
        }
        let args = [
            down.arg(),
            weights.arg(),
            out.arg(),
            Arg::U32(u32_of(weights.len())?),
            Arg::U32(u32_of(out.len())?),
        ];
        self.accum.launch_dims(
            Some(stream),
            LaunchDims::linear(blocks_for(out.len())?, BLOCK_THREADS),
            &args,
        )
    }

    /// `out = silu(gate) * up`, or `sigmoid(gate) * up` with
    /// `sigmoid_only`, elementwise (in place allowed).
    ///
    /// # Errors
    ///
    /// `Shape` unless all three have one length; otherwise as a launch.
    pub fn swiglu(
        &self,
        stream: &Stream,
        gate: &DeviceSlice<f32>,
        up: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        sigmoid_only: bool,
    ) -> Result<(), Refusal> {
        exact_len("swiglu", "up", Some(gate.len()), up.len())?;
        exact_len("swiglu", "out", Some(gate.len()), out.len())?;
        let args = [
            gate.arg(),
            up.arg(),
            out.arg(),
            Arg::U32(u32_of(gate.len())?),
            Arg::U32(u32::from(sigmoid_only)),
        ];
        self.swiglu.launch_dims(
            Some(stream),
            LaunchDims::linear(blocks_for(gate.len())?, BLOCK_THREADS),
            &args,
        )
    }

    /// `logits = cap * tanh(logits / cap)` in place (`cap > 0`; otherwise
    /// left alone), then `best_id[0]` and `best_logit[0]`, the greedy token
    /// (NaN ranks lowest, ties go to the lower id).
    ///
    /// # Errors
    ///
    /// `Shape` unless `best_id` and `best_logit` hold one value each;
    /// otherwise as a launch.
    pub fn logit_softcap_argmax(
        &self,
        stream: &Stream,
        logits: &DeviceSlice<f32>,
        best_id: &DeviceSlice<u32>,
        best_logit: &DeviceSlice<f32>,
        cap: f32,
    ) -> Result<(), Refusal> {
        exact_len("logit_softcap_argmax", "best_id", Some(1), best_id.len())?;
        exact_len(
            "logit_softcap_argmax",
            "best_logit",
            Some(1),
            best_logit.len(),
        )?;
        if best_logit.is_same(logits) {
            return Err(shape("logit_softcap_argmax", "best_logit aliases logits"));
        }
        let args = [
            logits.arg(),
            best_id.arg(),
            best_logit.arg(),
            Arg::U32(u32_of(logits.len())?),
            Arg::F32(cap),
        ];
        self.argmax
            .launch_dims(Some(stream), LaunchDims::linear(1, BLOCK_THREADS), &args)
    }

    /// `dst[dst_row] = src[src_row]`, rows of `n`.
    ///
    /// # Errors
    ///
    /// `Shape` for a row past either buffer or an `n` of 0; otherwise as a
    /// launch.
    pub fn row_copy(
        &self,
        stream: &Stream,
        src: &DeviceSlice<f32>,
        src_row: usize,
        dst: &DeviceSlice<f32>,
        dst_row: usize,
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "row_copy";
        let fits = |row: usize, len: usize| {
            row.checked_add(1)
                .and_then(|r| r.checked_mul(n))
                .is_some_and(|end| end <= len)
        };
        if n == 0 || !fits(src_row, src.len()) || !fits(dst_row, dst.len()) {
            return Err(shape(
                k,
                format!(
                    "rows {src_row} -> {dst_row} of {n} over {} and {}",
                    src.len(),
                    dst.len()
                ),
            ));
        }
        u32_of(src.len())?;
        u32_of(dst.len())?;
        let args = [
            src.arg(),
            dst.arg(),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(src_row)?),
            Arg::U32(u32_of(dst_row)?),
        ];
        self.copy.launch_dims(
            Some(stream),
            LaunchDims::linear(blocks_for(n)?, BLOCK_THREADS),
            &args,
        )
    }

    /// `out = input * (1 - tanh(forget)) + message * tanh(gain)`,
    /// elementwise (`out` may be `input`).
    ///
    /// # Errors
    ///
    /// `Shape` unless all five have one length; otherwise as a launch.
    pub fn message_gate(
        &self,
        stream: &Stream,
        input: &DeviceSlice<f32>,
        message: &DeviceSlice<f32>,
        gain: &DeviceSlice<f32>,
        forget: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let k = "message_gate";
        for (what, s) in [
            ("message", message),
            ("gain", gain),
            ("forget", forget),
            ("out", out),
        ] {
            exact_len(k, what, Some(input.len()), s.len())?;
        }
        let args = [
            input.arg(),
            message.arg(),
            gain.arg(),
            forget.arg(),
            out.arg(),
            Arg::U32(u32_of(input.len())?),
        ];
        self.gate.launch_dims(
            Some(stream),
            LaunchDims::linear(blocks_for(input.len())?, BLOCK_THREADS),
            &args,
        )
    }
    /// The relative position table of one attention step: per head, `v =
    /// r[head] * scale[head]`, `clip_l2` by `clip` (none at 0), times `tau`,
    /// then `out[head][d] = sum_j v[j] * proj[j][d]`.
    ///
    /// # Errors
    ///
    /// `Shape` for zero dimensions, operands of other lengths, or a `clip`
    /// or `tau` that is negative or not finite; otherwise as a launch.
    pub fn rel_clip_table(
        &self,
        stream: &Stream,
        t: RelTable<'_>,
        out: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let k = "rel_clip_table";
        if t.heads == 0 || t.d_rel == 0 || t.range == 0 {
            return Err(shape(k, "zero heads, d_rel or range"));
        }
        if !(t.clip.is_finite() && t.clip >= 0.0 && t.tau.is_finite() && t.tau > 0.0) {
            return Err(shape(k, "clip and tau finite, clip >= 0 and tau > 0"));
        }
        let hd = t.heads.checked_mul(t.d_rel);
        exact_len(k, "r", hd, t.r.len())?;
        exact_len(k, "scale", hd, t.scale.len())?;
        exact_len(k, "proj", t.d_rel.checked_mul(t.range), t.proj.len())?;
        exact_len(k, "out", t.heads.checked_mul(t.range), out.len())?;
        let args = [
            t.r.arg(),
            t.scale.arg(),
            t.proj.arg(),
            out.arg(),
            Arg::U32(u32_of(t.heads)?),
            Arg::U32(u32_of(t.d_rel)?),
            Arg::U32(u32_of(t.range)?),
            Arg::F32(t.clip),
            Arg::F32(t.tau),
        ];
        self.rel.launch_dims(
            Some(stream),
            LaunchDims::linear(u32_of(t.heads)?, BLOCK_THREADS),
            &args,
        )
    }
}
