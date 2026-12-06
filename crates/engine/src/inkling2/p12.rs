//! Inkling2's Phase 12 kernels ([`INKLING2_P12_PTX`], a module of its own,
//! so every earlier text stays exactly as reviewed) and their typed,
//! length-checked launch wrappers ([`Inkling2P12Kernels`]): the `inkling2v`
//! vision tower on the device ([`super::vision_cuda`]) and the image rows'
//! scatter into the language model's prefill arena.
//!
//! | kernel | operation |
//! |---|---|
//! | `vit_gemm_bf16_f32` | `y = epilogue(x W^T + b)` on the tensor cores (`mma.m16n8k16`, bf16 weights, the activations rounded to bf16 at the product, `f32` sums): plain, erf-GELU, or `y += ls * (x W^T + b)` |
//! | `vit_gemm_f32` | the patch embedding's `f32` GEMM (16 x 16 shared tiles) |
//! | `vit_layernorm_f32` | each row's layer norm (two passes), in place or not |
//! | `vit_rope2d_f32` | ggml's normal-mode RoPE on each head's two halves, the angles a host table's |
//! | `vit_attention_f32` | softmax attention over every key, one thread a query, 128 queries of one head (64 wide) a block sharing 32-key K and V tiles |
//! | `vit_add_rows_f32` | the class row set and the position rows added |
//! | `vit_gather_rows_f32` | rows gathered by index (the merge) |
//! | `rows_scatter_f32` | rows copied into another buffer's strided rows (the image rows into the arena) |
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::integer_division,
    reason = "shapes each wrapper checks with checked arithmetic first; grids are rounded-up quotients"
)]

use super::ptx12;
use super::{DeviceSlice, EntrySpec, parse_entries, shape, u32_of};
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};

use KernelParam::{F32, Pointer as P, U32};

/// The Phase 12 module's PTX text.
pub const INKLING2_P12_PTX: ApprovedPtx = ApprovedPtx::new("inkling2-phase12", ptx12::TEXT_P12);

/// The entries of [`INKLING2_P12_PTX`], in source order. Loading refuses a
/// text whose own `.entry` lists differ.
pub const P12_ENTRIES: [EntrySpec; 8] = [
    EntrySpec {
        name: "vit_gemm_bf16_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "vit_gemm_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "vit_layernorm_f32",
        params: &[P, P, P, P, U32, F32],
    },
    EntrySpec {
        name: "vit_rope2d_f32",
        params: &[P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "vit_attention_f32",
        params: &[P, P, U32, U32, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "vit_add_rows_f32",
        params: &[P, P, U32, U32],
    },
    EntrySpec {
        name: "vit_gather_rows_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "rows_scatter_f32",
        params: &[P, P, U32, U32, U32, U32, U32],
    },
];

const GEMM_BF16: usize = 0;
const GEMM_F32: usize = 1;
const LAYERNORM: usize = 2;
const ROPE2D: usize = 3;
const ATTENTION: usize = 4;
const ADD_ROWS: usize = 5;
const GATHER_ROWS: usize = 6;
const ROWS_SCATTER: usize = 7;

/// Threads a block of the elementwise kernels and the layer norm.
const THREADS: u32 = 256;

/// The tensor-core GEMM's block tile (rows and columns): 4 warps of 32 x 32.
const GEMM_TILE: usize = 64;

/// The tensor-core GEMM's step along `k` (one `mma.m16n8k16`).
const GEMM_K_STEP: usize = 16;

/// The `f32` GEMM's square tile.
const F32_TILE: usize = 16;

/// The attention's head width (its registers hold one query and one sum of
/// values of this width).
pub const ATTN_HEAD_DIM: usize = 64;

/// Queries (threads) a block of the attention.
const ATTN_QUERIES: usize = 128;

/// What the tensor-core GEMM does with each `x W^T + b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmEpilogue {
    /// Stored.
    Plain,
    /// ggml's `gelu_erf` of it, stored.
    Gelu,
    /// Times `ls` (one value a column), added to `y`.
    Residual,
}

/// A matrix's place: the buffer, its row stride and its first element.
pub type Rows<'a> = (&'a DeviceSlice<f32>, usize, usize);

/// The Phase 12 module, loaded, with every function resolved.
#[derive(Debug)]
pub struct Inkling2P12Kernels {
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

/// Whether `len` elements hold `rows` rows of `width` at stride `ld` from
/// `off` (checked arithmetic: a sum past `usize` does not fit).
fn rows_fit(len: usize, (ld, off): (usize, usize), rows: usize, width: usize) -> bool {
    if rows == 0 {
        return true;
    }
    (rows - 1)
        .checked_mul(ld)
        .and_then(|v| v.checked_add(off))
        .and_then(|v| v.checked_add(width))
        .is_some_and(|end| end <= len && width <= ld)
}

fn grid(total: usize, per: usize) -> Result<u32, Refusal> {
    u32_of(total.div_ceil(per).max(1))
}

impl Inkling2P12Kernels {
    /// Load the module and resolve every entry, refusing a text whose
    /// entries differ from [`P12_ENTRIES`].
    ///
    /// # Errors
    ///
    /// `Shape` for differing entries; as [`Context::load_approved`] and
    /// the function lookups.
    pub fn load(ctx: &Context) -> Result<Inkling2P12Kernels, Refusal> {
        let declared = parse_entries(INKLING2_P12_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = P12_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("ptx", "the .entry lists differ from P12_ENTRIES"));
        }
        let module = ctx.load_approved(&INKLING2_P12_PTX)?;
        let f = P12_ENTRIES
            .iter()
            .map(|e| module.function_typed(e.name, e.params.to_vec()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Inkling2P12Kernels { module, f })
    }

    /// The loaded module.
    #[must_use]
    pub const fn module(&self) -> &Module {
        &self.module
    }

    /// Every function, in [`P12_ENTRIES`] order.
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

    /// `y = epilogue(x W^T + bias)` for `m` rows: `x` rows of `k` (stride
    /// and first element as given), `w` `n` bf16 rows of `k`, `y` rows of
    /// `n`; `ls` the residual's per-column scale.
    ///
    /// # Errors
    ///
    /// `Shape` for `n` not a multiple of 64, `k` not of 16, an odd stride or
    /// offset, no rows, a range past a buffer, `y` aliasing `x` or `w`, or a
    /// residual without `ls`; as the launch.
    pub fn gemm_bf16(
        &self,
        stream: &Stream,
        x: Rows<'_>,
        (w, bias): (&DeviceSlice<u16>, Option<&DeviceSlice<f32>>),
        y: Rows<'_>,
        (m, n, k): (usize, usize, usize),
        (epilogue, ls): (GemmEpilogue, Option<&DeviceSlice<f32>>),
    ) -> Result<(), Refusal> {
        let kn = "vit_gemm_bf16_f32";
        let ((xs, ldx, xoff), (ys, ldy, yoff)) = (x, y);
        if m == 0 || n == 0 || k == 0 || n % GEMM_TILE != 0 || k % GEMM_K_STEP != 0 {
            return Err(shape(kn, format!("an {m} x {n} x {k} product")));
        }
        if [ldx, xoff, ldy, yoff].iter().any(|v| v % 2 != 0) {
            return Err(shape(kn, "an odd stride or offset"));
        }
        need(kn, "x", rows_fit(xs.len(), (ldx, xoff), m, k))?;
        need(kn, "y", rows_fit(ys.len(), (ldy, yoff), m, n))?;
        need(kn, "w", n.checked_mul(k).is_some_and(|v| v <= w.len()))?;
        if ys.is_same(xs) || ys.is_same(w) {
            return Err(shape(kn, "y aliases an input"));
        }
        if let Some(b) = bias {
            need(kn, "the bias", b.len() >= n)?;
        }
        let ls = match (epilogue, ls) {
            (GemmEpilogue::Residual, Some(l)) => {
                need(kn, "ls", l.len() >= n)?;
                Some(l)
            }
            (GemmEpilogue::Residual, None) => return Err(shape(kn, "a residual without ls")),
            _ => None,
        };
        let mode = match epilogue {
            GemmEpilogue::Plain => 0,
            GemmEpilogue::Gelu => 1,
            GemmEpilogue::Residual => 2,
        };
        // Pointers never read stand on y (the flags say so).
        let args = [
            xs.arg(),
            w.arg(),
            bias.map_or_else(|| ys.arg(), DeviceSlice::arg),
            ys.arg(),
            ls.map_or_else(|| ys.arg(), DeviceSlice::arg),
            Arg::U32(u32_of(m)?),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(k)?),
            Arg::U32(u32_of(ldx)?),
            Arg::U32(u32_of(xoff)?),
            Arg::U32(u32_of(ldy)?),
            Arg::U32(u32_of(yoff)?),
            Arg::U32(mode),
            Arg::U32(u32::from(bias.is_some())),
        ];
        let d = LaunchDims {
            grid: [u32_of(n / GEMM_TILE)?, grid(m, GEMM_TILE)?, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(GEMM_BF16, stream, d, &args)
    }

    /// `y[yoff + r ldy ..][..n] = x_r W^T (+ bias)` for `m` rows of `k`:
    /// `x` and `w` (`n` rows of `k`) in `f32`.
    ///
    /// # Errors
    ///
    /// `Shape` for `n` not a multiple of 16, no rows, a range past a buffer
    /// or `y` aliasing an input; as the launch.
    pub fn gemm_f32(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        (w, bias): (&DeviceSlice<f32>, Option<&DeviceSlice<f32>>),
        (y, ldy, yoff): Rows<'_>,
        (m, n, k): (usize, usize, usize),
    ) -> Result<(), Refusal> {
        let kn = "vit_gemm_f32";
        if m == 0 || n == 0 || k == 0 || n % F32_TILE != 0 {
            return Err(shape(kn, format!("an {m} x {n} x {k} product")));
        }
        need(kn, "x", rows_fit(x.len(), (k, 0), m, k))?;
        need(kn, "w", rows_fit(w.len(), (k, 0), n, k))?;
        need(kn, "y", rows_fit(y.len(), (ldy, yoff), m, n))?;
        if y.is_same(x) || y.is_same(w) {
            return Err(shape(kn, "y aliases an input"));
        }
        if let Some(b) = bias {
            need(kn, "the bias", b.len() >= n)?;
        }
        let args = [
            x.arg(),
            w.arg(),
            bias.map_or_else(|| y.arg(), DeviceSlice::arg),
            y.arg(),
            Arg::U32(u32_of(m)?),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(k)?),
            Arg::U32(u32_of(ldy)?),
            Arg::U32(u32_of(yoff)?),
            Arg::U32(u32::from(bias.is_some())),
        ];
        let d = LaunchDims {
            grid: [u32_of(n / F32_TILE)?, grid(m, F32_TILE)?, 1],
            block: [THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(GEMM_F32, stream, d, &args)
    }

    /// Each of `rows` rows of `d` in `x`: its layer norm, `* w + b`, into
    /// `y` (which may be `x`).
    ///
    /// # Errors
    ///
    /// `Shape` for no rows or width or a range past a buffer; as the
    /// launch.
    pub fn layernorm(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        (w, b): (&DeviceSlice<f32>, &DeviceSlice<f32>),
        y: &DeviceSlice<f32>,
        (rows, d): (usize, usize),
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "vit_layernorm_f32";
        if rows == 0 || d == 0 {
            return Err(shape(kn, "no rows"));
        }
        let all = rows.checked_mul(d).ok_or(Refusal::Size)?;
        need(kn, "x", all <= x.len())?;
        need(kn, "y", all <= y.len())?;
        need(kn, "w and b", d <= w.len() && d <= b.len())?;
        let args = [
            x.arg(),
            w.arg(),
            b.arg(),
            y.arg(),
            Arg::U32(u32_of(d)?),
            Arg::F32(eps),
        ];
        self.go(
            LAYERNORM,
            stream,
            LaunchDims::linear(u32_of(rows)?, THREADS),
            &args,
        )
    }

    /// The 2D RoPE of `n` tokens' queries (at 0) and keys (at `koff`) in
    /// `qkv` (rows of `ld`): each head's pair `i` turned by `table[t][i]`
    /// (`hd / 2` pairs of cos and sin a token).
    ///
    /// # Errors
    ///
    /// `Shape` for an odd or zero head width, an odd stride or key offset
    /// (the pairs are 8-byte loads), keys overlapping the queries, or a
    /// range past a buffer; as the launch.
    pub fn rope2d(
        &self,
        stream: &Stream,
        (qkv, ld, koff): (&DeviceSlice<f32>, usize, usize),
        table: &DeviceSlice<f32>,
        (n, heads, hd): (usize, usize, usize),
    ) -> Result<(), Refusal> {
        let kn = "vit_rope2d_f32";
        let width = heads.checked_mul(hd).ok_or(Refusal::Size)?;
        if n == 0 || hd == 0 || hd % 2 != 0 || width == 0 || koff < width {
            return Err(shape(kn, "no tokens, an odd head or keys over the queries"));
        }
        if ld % 2 != 0 || koff % 2 != 0 {
            return Err(shape(kn, "an odd stride or key offset"));
        }
        need(kn, "qkv", rows_fit(qkv.len(), (ld, koff), n, width))?;
        need(
            kn,
            "the table",
            n.checked_mul(hd).is_some_and(|v| v <= table.len()),
        )?;
        let args = [
            qkv.arg(),
            table.arg(),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(heads)?),
            Arg::U32(u32_of(hd)?),
            Arg::U32(u32_of(ld)?),
            Arg::U32(u32_of(koff)?),
        ];
        let total = n.checked_mul(width).ok_or(Refusal::Size)?;
        self.go(
            ROPE2D,
            stream,
            LaunchDims::linear(grid(total, THREADS as usize)?, THREADS),
            &args,
        )
    }

    /// Softmax attention of `n` tokens over all `n`, each of `heads` heads
    /// of [`ATTN_HEAD_DIM`]: queries at 0, keys at `koff`, values at `voff`
    /// in `qkv` (rows of `ld`), into `out` (rows of `heads * 64`).
    ///
    /// # Errors
    ///
    /// `Shape` for no tokens or heads, a stride or offset not a multiple
    /// of 4 (the rows are 16-byte loads), overlapping parts, a range past
    /// a buffer or `out` aliasing `qkv`; as the launch.
    pub fn attention(
        &self,
        stream: &Stream,
        (qkv, ld, koff, voff): (&DeviceSlice<f32>, usize, usize, usize),
        out: &DeviceSlice<f32>,
        (n, heads): (usize, usize),
        scale: f32,
    ) -> Result<(), Refusal> {
        let kn = "vit_attention_f32";
        let d = heads.checked_mul(ATTN_HEAD_DIM).ok_or(Refusal::Size)?;
        if n == 0 || heads == 0 || koff < d || voff < koff + d {
            return Err(shape(kn, "no tokens or overlapping parts"));
        }
        if [ld, koff, voff].iter().any(|v| v % 4 != 0) {
            return Err(shape(kn, "a stride or offset not a multiple of 4"));
        }
        need(kn, "qkv", rows_fit(qkv.len(), (ld, voff), n, d))?;
        need(kn, "out", n.checked_mul(d).is_some_and(|v| v <= out.len()))?;
        if out.is_same(qkv) {
            return Err(shape(kn, "out aliases qkv"));
        }
        let args = [
            qkv.arg(),
            out.arg(),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(heads)?),
            Arg::U32(u32_of(ld)?),
            Arg::U32(u32_of(koff)?),
            Arg::U32(u32_of(voff)?),
            Arg::U32(u32_of(d)?),
            Arg::F32(scale * core::f32::consts::LOG2_E),
        ];
        let dims = LaunchDims {
            grid: [grid(n, ATTN_QUERIES)?, u32_of(heads)?, 1],
            block: [u32_of(ATTN_QUERIES)?, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(ATTENTION, stream, dims, &args)
    }

    /// `y[..copy] = a[..copy]` and `y[copy..total] += a[copy..total]`.
    ///
    /// # Errors
    ///
    /// `Shape` for a range past a buffer or `copy` past `total`; as the
    /// launch.
    pub fn add_rows(
        &self,
        stream: &Stream,
        y: &DeviceSlice<f32>,
        a: &DeviceSlice<f32>,
        (total, copy): (usize, usize),
    ) -> Result<(), Refusal> {
        let kn = "vit_add_rows_f32";
        if total == 0 || copy > total {
            return Err(shape(kn, "copy past the total"));
        }
        need(kn, "y and a", total <= y.len() && total <= a.len())?;
        let args = [
            y.arg(),
            a.arg(),
            Arg::U32(u32_of(total)?),
            Arg::U32(u32_of(copy)?),
        ];
        self.go(
            ADD_ROWS,
            stream,
            LaunchDims::linear(grid(total, THREADS as usize)?, THREADS),
            &args,
        )
    }

    /// `out` row `r` (of `d`) = `x` row `idx[r]`, for `r < idx.len()`;
    /// every index is checked on the host first (`x_rows` rows in `x`).
    ///
    /// # Errors
    ///
    /// `Shape` for an index past `x_rows`, a range past a buffer or `out`
    /// aliasing `x`; as the launch.
    pub fn gather_rows(
        &self,
        stream: &Stream,
        (x, x_rows): (&DeviceSlice<f32>, usize),
        (idx, host_idx): (&DeviceSlice<u32>, &[u32]),
        out: &DeviceSlice<f32>,
        d: usize,
    ) -> Result<(), Refusal> {
        let kn = "vit_gather_rows_f32";
        let rows = host_idx.len();
        if rows == 0 || d == 0 || rows > idx.len() {
            return Err(shape(kn, "no rows or an index list past its buffer"));
        }
        if host_idx.iter().any(|&i| i as usize >= x_rows) {
            return Err(shape(kn, "an index past x"));
        }
        need(kn, "x", x_rows.checked_mul(d).is_some_and(|v| v <= x.len()))?;
        need(
            kn,
            "out",
            rows.checked_mul(d).is_some_and(|v| v <= out.len()),
        )?;
        if out.is_same(x) {
            return Err(shape(kn, "out aliases x"));
        }
        let args = [
            x.arg(),
            idx.arg(),
            out.arg(),
            Arg::U32(u32_of(rows)?),
            Arg::U32(u32_of(d)?),
        ];
        let total = rows.checked_mul(d).ok_or(Refusal::Size)?;
        self.go(
            GATHER_ROWS,
            stream,
            LaunchDims::linear(grid(total, THREADS as usize)?, THREADS),
            &args,
        )
    }

    /// `rows` rows of `width` from `src` (from row `src_row`, rows of
    /// `width`) into `dst` (from row `dst_row`, rows of `ld`).
    ///
    /// # Errors
    ///
    /// `Shape` for no rows or width, a range past a buffer or `dst`
    /// aliasing `src`; as the launch.
    pub fn rows_scatter(
        &self,
        stream: &Stream,
        (src, src_row): (&DeviceSlice<f32>, usize),
        (dst, dst_row, ld): (&DeviceSlice<f32>, usize, usize),
        (rows, width): (usize, usize),
    ) -> Result<(), Refusal> {
        let kn = "rows_scatter_f32";
        if rows == 0 || width == 0 {
            return Err(shape(kn, "no rows"));
        }
        let src_off = src_row.checked_mul(width).ok_or(Refusal::Size)?;
        let dst_off = dst_row.checked_mul(ld).ok_or(Refusal::Size)?;
        need(
            kn,
            "src",
            rows_fit(src.len(), (width, src_off), rows, width),
        )?;
        need(kn, "dst", rows_fit(dst.len(), (ld, dst_off), rows, width))?;
        if dst.is_same(src) {
            return Err(shape(kn, "dst aliases src"));
        }
        let args = [
            src.arg(),
            dst.arg(),
            Arg::U32(u32_of(rows)?),
            Arg::U32(u32_of(width)?),
            Arg::U32(u32_of(src_row)?),
            Arg::U32(u32_of(dst_row)?),
            Arg::U32(u32_of(ld)?),
        ];
        let total = rows.checked_mul(width).ok_or(Refusal::Size)?;
        self.go(
            ROWS_SCATTER,
            stream,
            LaunchDims::linear(grid(total, THREADS as usize)?, THREADS),
            &args,
        )
    }
}

#[cfg(test)]
#[path = "tests12.rs"]
mod tests;
