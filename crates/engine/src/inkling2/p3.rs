//! Inkling2's Phase 3 kernels ([`INKLING2_P3_PTX`], a second module so the
//! Phase 2 module and its seven entries stay exactly as reviewed) and their
//! typed, length-checked launch wrappers ([`Inkling2P3Kernels`]).
//!
//! | kernel | operation |
//! |---|---|
//! | `ggml_q8_0_gemv_f32` | `y = W x` over GGML's `Q8_0` (an f16 scale per 32 signed quants), the GGUF weights' own form |
//! | `bf16_gemv_f32` | `y = W x` over a bfloat16 matrix (`attn_rel`, `attn_sink_proj`, `token_embd`) |
//! | `residual_add_f32` | `out = a + alpha * b` (the residual stream; an expert's weighted add) |
//! | `kv_append_q8_f32` | one token's K and V rows quantized into the `q8_0` affine cache at `pos % capacity` |
//! | `rel_attn_decode_q8_splitk_f32` | stage one of split-K decode attention: global or sliding-window, over a ring cache |
//! | `rel_attn_splitk_merge_f32` | stage two: each head's splits and its sink merged into the output |
//!
//! Split-K cuts each head's attended positions into `splits` pieces, one
//! block each, so a decode step at Inkling2's 24 heads fills the device's
//! multiprocessors (70 on the RTX 5070 Ti) instead of 24 of them.
#![forbid(unsafe_code)]

use super::{
    AttentionShape, BLOCK_THREADS, DeviceSlice, EntrySpec, GgmlQ8Matrix, HEAD_DIM, Q8KvCache,
    exact_len, parse_entries, ptx, shape, u32_of,
};
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};

use KernelParam::{F32, Pointer as P, U32};

/// The Phase 3 module's PTX text.
pub const INKLING2_P3_PTX: ApprovedPtx = ApprovedPtx::new("inkling2-phase3", ptx::TEXT_P3);

/// The six entries of [`INKLING2_P3_PTX`], in source order. Loading refuses
/// a text whose own `.entry` lists differ.
pub const P3_ENTRIES: [EntrySpec; 6] = [
    EntrySpec {
        name: "ggml_q8_0_gemv_f32",
        params: &[P, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "bf16_gemv_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "residual_add_f32",
        params: &[P, P, P, U32, F32],
    },
    EntrySpec {
        name: "kv_append_q8_f32",
        params: &[P, P, P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "rel_attn_decode_q8_splitk_f32",
        params: &[
            P, P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, F32,
        ],
    },
    EntrySpec {
        name: "rel_attn_splitk_merge_f32",
        params: &[P, P, P, P, P, U32, U32],
    },
];

/// The most splits one head's positions may be cut into: CUDA's limit on a
/// grid's y dimension (`CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y`, 65,535 on
/// every device since compute capability 2.0).
pub const MAX_SPLITS: u32 = 65_535;

/// Threads of `kv_append_q8_f32`'s block: one per element of a 128-wide row.
const KV_APPEND_THREADS: u32 = 128;

/// Threads of `rel_attn_splitk_merge_f32`'s block: one per output element.
const MERGE_THREADS: u32 = 128;

/// A bfloat16 matrix in device memory: `rows x k` row-major bits, `k` a
/// multiple of 8.
#[derive(Debug)]
pub struct Bf16Matrix {
    rows: u32,
    k: u32,
    pub(super) bits: DeviceSlice<u16>,
}

impl Bf16Matrix {
    /// A matrix over `bits` already in device memory (a GGUF or safetensors
    /// `BF16` tensor's upload).
    ///
    /// # Errors
    ///
    /// `Shape` for a zero shape, `k` not a multiple of 8, or `bits` of
    /// another length; `Size` past `u32`.
    pub fn new(rows: usize, k: usize, bits: DeviceSlice<u16>) -> Result<Bf16Matrix, Refusal> {
        if rows == 0 || k == 0 || !k.is_multiple_of(8) {
            return Err(shape(
                "bf16",
                format!("{rows} x {k}: both nonzero, k a multiple of 8"),
            ));
        }
        exact_len("bf16", "weights", rows.checked_mul(k), bits.len())?;
        Ok(Bf16Matrix {
            rows: u32_of(rows)?,
            k: u32_of(k)?,
            bits,
        })
    }

    /// Upload `bits` (`rows x k`, row-major).
    ///
    /// # Errors
    ///
    /// As [`Bf16Matrix::new`] and [`DeviceSlice::upload`].
    pub fn upload(
        ctx: &Context,
        rows: usize,
        k: usize,
        bits: &[u16],
    ) -> Result<Bf16Matrix, Refusal> {
        exact_len("bf16", "weights", rows.checked_mul(k), bits.len())?;
        Bf16Matrix::new(rows, k, DeviceSlice::upload(ctx, bits)?)
    }

    /// Rows.
    #[must_use]
    pub const fn rows(&self) -> u32 {
        self.rows
    }

    /// Columns.
    #[must_use]
    pub const fn k(&self) -> u32 {
        self.k
    }

    /// Overwrite every weight with `bits` (exactly `rows * k`): a host-kept
    /// embedding's one-row staging table, rewritten each step.
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::write`].
    pub fn write_bits(&self, bits: &[u16]) -> Result<(), Refusal> {
        self.bits.write(bits)
    }

    /// The weights' device words (row-major bf16 bits), for a queued
    /// staging copy ([`DeviceSlice::upload_from`]).
    #[must_use]
    pub const fn bits(&self) -> &DeviceSlice<u16> {
        &self.bits
    }

    /// Device bytes.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.bits.buffer().bytes()
    }
}

/// The per-(head, split) partials of split-K attention: `m` and `l`
/// (`[heads, splits]`) and `acc` (`[heads, splits, 128]`).
#[derive(Debug)]
pub struct SplitKScratch {
    heads: u32,
    splits: u32,
    m: DeviceSlice<f32>,
    l: DeviceSlice<f32>,
    acc: DeviceSlice<f32>,
}

impl SplitKScratch {
    /// Partials for `heads` heads cut into `splits` pieces each.
    ///
    /// # Errors
    ///
    /// `Shape` for zero heads, or splits outside `1..=MAX_SPLITS`; `Size`;
    /// as [`DeviceSlice::zeroed`].
    pub fn new(ctx: &Context, heads: usize, splits: u32) -> Result<SplitKScratch, Refusal> {
        if heads == 0 || splits == 0 || splits > MAX_SPLITS {
            return Err(shape(
                "split-K scratch",
                format!("{heads} heads, {splits} splits"),
            ));
        }
        let pieces = heads
            .checked_mul(usize::try_from(splits).map_err(|_| Refusal::Size)?)
            .ok_or(Refusal::Size)?;
        let acc = pieces.checked_mul(HEAD_DIM).ok_or(Refusal::Size)?;
        u32_of(acc)?;
        Ok(SplitKScratch {
            heads: u32_of(heads)?,
            splits,
            m: DeviceSlice::zeroed(ctx, pieces)?,
            l: DeviceSlice::zeroed(ctx, pieces)?,
            acc: DeviceSlice::zeroed(ctx, acc)?,
        })
    }

    /// Heads.
    #[must_use]
    pub const fn heads(&self) -> u32 {
        self.heads
    }

    /// Splits per head.
    #[must_use]
    pub const fn splits(&self) -> u32 {
        self.splits
    }

    /// The partials' buffers `(m, l, acc)`, for Phase 5's stage ones.
    pub(super) const fn parts(&self) -> (&DeviceSlice<f32>, &DeviceSlice<f32>, &DeviceSlice<f32>) {
        (&self.m, &self.l, &self.acc)
    }
}

/// The positions one decode query attends: the last `window` of `seq_len`
/// (all of them for a window of 0, a global layer).
#[must_use]
pub const fn attended(seq_len: usize, window: usize) -> usize {
    if window == 0 || seq_len <= window {
        seq_len
    } else {
        window
    }
}

/// The loaded Phase 3 module and its six kernels, launched on a stream
/// (capturable into a graph).
#[derive(Debug)]
pub struct Inkling2P3Kernels {
    module: Module,
    ggml_q8: Function,
    bf16: Function,
    residual: Function,
    kv_append: Function,
    splitk: Function,
    merge: Function,
}

impl Inkling2P3Kernels {
    /// Check [`INKLING2_P3_PTX`]'s entries against [`P3_ENTRIES`], JIT-load
    /// it in `ctx`, and resolve the six entries.
    ///
    /// # Errors
    ///
    /// `Shape` for a text whose entries differ from the table; as
    /// [`Context::load_approved`] and [`Module::function_typed`].
    pub fn load(ctx: &Context) -> Result<Inkling2P3Kernels, Refusal> {
        let declared = parse_entries(INKLING2_P3_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = P3_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("ptx", "the .entry lists differ from P3_ENTRIES"));
        }
        let module = ctx.load_approved(&INKLING2_P3_PTX)?;
        let f = |i: usize| -> Result<Function, Refusal> {
            let e = P3_ENTRIES.get(i).ok_or(Refusal::Size)?;
            module.function_typed(e.name, e.params.to_vec())
        };
        Ok(Inkling2P3Kernels {
            ggml_q8: f(0)?,
            bf16: f(1)?,
            residual: f(2)?,
            kv_append: f(3)?,
            splitk: f(4)?,
            merge: f(5)?,
            module,
        })
    }

    /// The loaded module.
    #[must_use]
    pub const fn module(&self) -> &Module {
        &self.module
    }

    /// The six functions, in [`P3_ENTRIES`] order.
    #[must_use]
    pub fn functions(&self) -> [&Function; 6] {
        [
            &self.ggml_q8,
            &self.bf16,
            &self.residual,
            &self.kv_append,
            &self.splitk,
            &self.merge,
        ]
    }

    /// `y = W x` over a GGML `Q8_0` matrix (`x` of `k`, `y` of `rows`).
    ///
    /// # Errors
    ///
    /// `Shape` for `x` or `y` of the wrong length or aliased; otherwise as
    /// a launch.
    pub fn ggml_q8_0_gemv(
        &self,
        stream: &Stream,
        w: &GgmlQ8Matrix,
        x: &DeviceSlice<f32>,
        y: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let k = "ggml_q8_0_gemv";
        exact_len(k, "x", usize::try_from(w.k).ok(), x.len())?;
        exact_len(k, "y", usize::try_from(w.rows).ok(), y.len())?;
        if x.is_same(y) {
            return Err(shape(k, "y aliases x"));
        }
        let args = [
            w.qs.arg(),
            w.d.arg(),
            x.arg(),
            y.arg(),
            Arg::U32(w.rows),
            Arg::U32(w.k),
        ];
        self.ggml_q8.launch_dims(
            Some(stream),
            LaunchDims::linear(w.rows, BLOCK_THREADS),
            &args,
        )
    }

    /// `y = W x` over a bfloat16 matrix.
    ///
    /// # Errors
    ///
    /// `Shape` for `x` or `y` of the wrong length or aliased; otherwise as
    /// a launch.
    pub fn bf16_gemv(
        &self,
        stream: &Stream,
        w: &Bf16Matrix,
        x: &DeviceSlice<f32>,
        y: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let k = "bf16_gemv";
        exact_len(k, "x", usize::try_from(w.k).ok(), x.len())?;
        exact_len(k, "y", usize::try_from(w.rows).ok(), y.len())?;
        if x.is_same(y) {
            return Err(shape(k, "y aliases x"));
        }
        let args = [
            w.bits.arg(),
            x.arg(),
            y.arg(),
            Arg::U32(w.rows),
            Arg::U32(w.k),
        ];
        self.bf16.launch_dims(
            Some(stream),
            LaunchDims::linear(w.rows, BLOCK_THREADS),
            &args,
        )
    }

    /// `out = a + alpha * b`, elementwise (`out` may be `a` or `b`).
    ///
    /// # Errors
    ///
    /// `Shape` unless all three have one length; otherwise as a launch.
    pub fn residual_add(
        &self,
        stream: &Stream,
        a: &DeviceSlice<f32>,
        b: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        alpha: f32,
    ) -> Result<(), Refusal> {
        exact_len("residual_add", "b", Some(a.len()), b.len())?;
        exact_len("residual_add", "out", Some(a.len()), out.len())?;
        let n = u32_of(a.len())?;
        let args = [a.arg(), b.arg(), out.arg(), Arg::U32(n), Arg::F32(alpha)];
        self.residual.launch_dims(
            Some(stream),
            LaunchDims::linear(n.div_ceil(BLOCK_THREADS), BLOCK_THREADS),
            &args,
        )
    }

    /// Quantize one token's `k_new` and `v_new` (`[kv_heads, 128]` each)
    /// into `cache` at position `pos` (row `kv_head * capacity + pos %
    /// capacity`).
    ///
    /// # Errors
    ///
    /// `Shape` for rows of the wrong length; otherwise as a launch.
    pub fn kv_append(
        &self,
        stream: &Stream,
        k_new: &DeviceSlice<f32>,
        v_new: &DeviceSlice<f32>,
        cache: &Q8KvCache,
        pos: u32,
    ) -> Result<(), Refusal> {
        let k = "kv_append";
        let width = usize::try_from(cache.kv_heads)
            .ok()
            .and_then(|h| h.checked_mul(HEAD_DIM));
        exact_len(k, "k_new", width, k_new.len())?;
        exact_len(k, "v_new", width, v_new.len())?;
        let args = [
            k_new.arg(),
            v_new.arg(),
            cache.k.q.arg(),
            cache.k.scales.arg(),
            cache.k.biases.arg(),
            cache.v.q.arg(),
            cache.v.scales.arg(),
            cache.v.biases.arg(),
            Arg::U32(cache.kv_heads),
            Arg::U32(cache.capacity),
            Arg::U32(pos),
        ];
        let dims = LaunchDims {
            grid: [cache.kv_heads, 2, 1],
            block: [KV_APPEND_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.kv_append.launch_dims(Some(stream), dims, &args)
    }

    /// Split-K decode attention for one token over `cache`: `out`
    /// (`[heads, 128]`) from `q`, `rel` (`[heads, distances]`) and `sink`
    /// (`[heads]`), attending the last `window` positions of `seq_len`
    /// (all of them for a window of 0), position `p` at cache row `kv_head *
    /// capacity + p % capacity`. Two launches: the splits into `scratch`,
    /// then the merge.
    ///
    /// # Errors
    ///
    /// `Shape` for operands of the wrong lengths, heads not a multiple of
    /// the KV heads, a `seq_len` of 0, more attended positions than the
    /// capacity, scratch of other heads, or `out` aliasing an input;
    /// otherwise as a launch.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation's own operands, each checked"
    )]
    pub fn rel_attn_decode_splitk(
        &self,
        stream: &Stream,
        q: &DeviceSlice<f32>,
        cache: &Q8KvCache,
        rel: &DeviceSlice<f32>,
        sink: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        scratch: &SplitKScratch,
        s: AttentionShape,
        window: usize,
    ) -> Result<(), Refusal> {
        let k = "rel_attn_decode_splitk";
        exact_len(k, "q", s.heads.checked_mul(HEAD_DIM), q.len())?;
        exact_len(k, "out", s.heads.checked_mul(HEAD_DIM), out.len())?;
        exact_len(k, "rel", s.heads.checked_mul(s.distances), rel.len())?;
        exact_len(k, "sink", Some(s.heads), sink.len())?;
        exact_len(
            k,
            "KV heads",
            usize::try_from(cache.kv_heads).ok(),
            s.kv_heads,
        )?;
        exact_len(
            k,
            "capacity",
            usize::try_from(cache.capacity).ok(),
            s.capacity,
        )?;
        exact_len(
            k,
            "scratch heads",
            usize::try_from(scratch.heads).ok(),
            s.heads,
        )?;
        if s.kv_heads == 0
            || !s.heads.is_multiple_of(s.kv_heads)
            || s.seq_len == 0
            || attended(s.seq_len, window) > s.capacity
        {
            return Err(shape(k, "heads, KV heads, length or window"));
        }
        if out.is_same(q) || out.is_same(rel) || out.is_same(sink) {
            return Err(shape(k, "out aliases an input"));
        }
        let heads = u32_of(s.heads)?;
        let args = [
            q.arg(),
            cache.k.q.arg(),
            cache.k.scales.arg(),
            cache.k.biases.arg(),
            cache.v.q.arg(),
            cache.v.scales.arg(),
            cache.v.biases.arg(),
            rel.arg(),
            scratch.m.arg(),
            scratch.l.arg(),
            scratch.acc.arg(),
            Arg::U32(heads),
            Arg::U32(u32_of(s.heads.checked_div(s.kv_heads).unwrap_or(1))?),
            Arg::U32(u32_of(s.seq_len)?),
            Arg::U32(cache.capacity),
            Arg::U32(u32_of(s.distances)?),
            Arg::U32(u32_of(window)?),
            Arg::U32(scratch.splits),
            Arg::F32(s.scale),
        ];
        let dims = LaunchDims {
            grid: [heads, scratch.splits, 1],
            block: [BLOCK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.splitk.launch_dims(Some(stream), dims, &args)?;
        self.splitk_merge(stream, scratch, sink, out)
    }

    /// Stage two of split-K attention alone (`rel_attn_splitk_merge_f32`):
    /// `scratch`'s partials and `sink` (`[heads]`) merged into `out`
    /// (`[heads, 128]`), after a stage one of this module or of Phase 5.
    ///
    /// # Errors
    ///
    /// `Shape` for a sink or output of the wrong length, or `out` aliasing
    /// the sink; otherwise as a launch.
    pub fn splitk_merge(
        &self,
        stream: &Stream,
        scratch: &SplitKScratch,
        sink: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let k = "splitk_merge";
        let heads_n = usize::try_from(scratch.heads).map_err(|_| Refusal::Size)?;
        exact_len(k, "sink", Some(heads_n), sink.len())?;
        exact_len(k, "out", heads_n.checked_mul(HEAD_DIM), out.len())?;
        if out.is_same(sink) {
            return Err(shape(k, "out aliases the sink"));
        }
        let heads = scratch.heads;
        let merge = [
            scratch.m.arg(),
            scratch.l.arg(),
            scratch.acc.arg(),
            sink.arg(),
            out.arg(),
            Arg::U32(heads),
            Arg::U32(scratch.splits),
        ];
        self.merge.launch_dims(
            Some(stream),
            LaunchDims::linear(heads, MERGE_THREADS),
            &merge,
        )
    }
}
