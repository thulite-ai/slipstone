//! Inkling2's Phase 9 kernels ([`INKLING2_P9_PTX`], a module of its own, so
//! every earlier text stays exactly as reviewed) and their typed,
//! length-checked launch wrappers ([`Inkling2P9Kernels`]): faster batched
//! verification projections and layer inputs, and the drafter's k-quant
//! projections ([`GgmlKMatrix`]).
//!
//! | kernel | operation |
//! |---|---|
//! | `q8_gemv9l_s6_f32` | Phase 7's `q8_gemv3b_f32` (affine `q8`, `k` past 2,560 and at most 3,072): every weight word of a lane's steps loaded before its first product, x read from its lanes-order copy, two tokens' products interleaved, each (row, token) output in the decode GEMV's order and shuffle tree |
//! | `bf16_gemv9_s9_f32`, `bf16_gemv9_s12_f32` | Phase 7's `bf16_gemv3b_f32` with every weight word loaded first (`k` at most 2,304 and 3,072) |
//! | `x_lanes_f32` | a copy of each token's input segments in the lanes' order (a move), and each 16-float chunk's x sum in the decode GEMV's order |
//! | `q4k_gemvb_f32`, `q6k_gemvb_f32` | Phase 7's `ggml_gemvb` (`y = W x (+ b)` for up to eight rows of `x`) over a GGML `Q4_K` or `Q6_K` matrix in its file's block bytes (the `dspark` drafter's `Q4_K_M` file) |
//! | `input_stage9_tok_f32`, `gate_mix9_tok_f32` | Phase 6's batched layer inputs (`input_stage_tok_f32`, `gate_mix_tok_f32`: their parameters, grid, block and every value), with each mix's loads issued ahead of their products |
//! | `q4k_gemv9_f32` | `q4k_gemvb_f32`'s operation for the drafter's eight-row blocks: two rows a warp (every x load shared), the next superblock's words loaded during this one's arithmetic, the scales read as three words, each weight dequantized once |
//! | `moe_q3_w2_v9_f32` | Phase 8's `moe_q3_w2_v_f32` instruction for instruction at 80 registers (three blocks an SM, not two) |
//! | `topk_chunk9_f32`, `topk_merge9_f32` | Phase 8's `head_topk_f32` (the drafter's shortlist) in two phases: a block a 2,048-logit chunk keeps its chunk's largest, then a block a row selects from those (the same set, on many blocks instead of one a row) |
//! | `q8_head9_f32` | Phase 7's `q8_head_argmax_b_f32` for up to eight tokens in one pass (Phase 7 took four), x read from its lanes copy (`x_lanes_f32`, the chunk sums its) instead of a bank-conflicted shared-memory stage: every logit and part Phase 7's bit for bit |
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "index arithmetic over shapes each wrapper checks first (every width far below u32)"
)]

use std::io::{Read, Seek};

use super::p6::{ProjRef, Segments};
use super::p7::{BatchParts, MAX_BATCH_ROWS};
use super::p8::MAX_SHORTLIST;
use super::{
    BLOCK_THREADS, DeviceSlice, EntrySpec, GgmlQ8HostMatrix, GgmlType, GgufFile, f16_to_f32,
    parse_entries, ptx9, shape, u32_of,
};
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};

use KernelParam::{F32, Pointer as P, U32};

/// The Phase 9 module's PTX text.
pub const INKLING2_P9_PTX: ApprovedPtx = ApprovedPtx::new("inkling2-phase9", ptx9::TEXT_P9);

const G9_Q8: &[KernelParam] = &[
    P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32,
];
const G9_BF16: &[KernelParam] = &[
    P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32,
];
const XLANES: &[KernelParam] = &[P, P, U32, U32, U32, U32, U32, U32];
const INPUT9: &[KernelParam] = &[
    P, P, P, P, P, U32, U32, U32, U32, U32, U32, F32, F32, F32, U32, U32,
];
const KQ: &[KernelParam] = &[P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32];
const GMIX9: &[KernelParam] = &[
    P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32, F32, F32, U32, U32,
];
const W2V9: &[KernelParam] = &[P, P, P, P, P, P, P, U32, U32, U32];
const TOPKC9: &[KernelParam] = &[P, P, P, P, U32, U32, U32, U32, U32, U32, U32];
const TOPKM9: &[KernelParam] = &[P, P, P, P, U32, U32, U32, U32, U32, U32];
const HEAD9: &[KernelParam] = &[P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, F32];

/// The entries of [`INKLING2_P9_PTX`], in source order. Loading refuses a
/// text whose own `.entry` lists differ.
pub const P9_ENTRIES: [EntrySpec; 13] = [
    EntrySpec {
        name: "q8_gemv9l_s6_f32",
        params: G9_Q8,
    },
    EntrySpec {
        name: "bf16_gemv9_s9_f32",
        params: G9_BF16,
    },
    EntrySpec {
        name: "bf16_gemv9_s12_f32",
        params: G9_BF16,
    },
    EntrySpec {
        name: "x_lanes_f32",
        params: XLANES,
    },
    EntrySpec {
        name: "input_stage9_tok_f32",
        params: INPUT9,
    },
    EntrySpec {
        name: "gate_mix9_tok_f32",
        params: GMIX9,
    },
    EntrySpec {
        name: "q4k_gemvb_f32",
        params: KQ,
    },
    EntrySpec {
        name: "q6k_gemvb_f32",
        params: KQ,
    },
    EntrySpec {
        name: "q8_head9_f32",
        params: HEAD9,
    },
    EntrySpec {
        name: "q4k_gemv9_f32",
        params: KQ,
    },
    EntrySpec {
        name: "moe_q3_w2_v9_f32",
        params: W2V9,
    },
    EntrySpec {
        name: "topk_chunk9_f32",
        params: TOPKC9,
    },
    EntrySpec {
        name: "topk_merge9_f32",
        params: TOPKM9,
    },
];

const Q8_S6: usize = 0;
const BF16_S9: usize = 1;
const BF16_S12: usize = 2;
const X_LANES: usize = 3;
const INPUT_9: usize = 4;
const GMIX_9: usize = 5;
const KQ_Q4: usize = 6;
const KQ_Q6: usize = 7;
const HEAD_9: usize = 8;
const KQ_Q4_9: usize = 9;
const W2_Q3_9: usize = 10;
const TOPK_C9: usize = 11;
const TOPK_M9: usize = 12;

/// The head's blocks (Phase 7's `head_b` grid: the parts' blocks) and its
/// widest row.
const HEAD9_BLOCKS: u32 = 640;
const HEAD9_K_MAX: usize = 2304;

/// Logits a block of the shortlist's first phase takes (the last chunk also
/// the remainder) and its threads (Phase 8's select's).
const TOPK9_CHUNK: usize = 2048;
// Phase 8's select block (CUDA's most threads a block)
const TOPK9_THREADS: u32 = 1024;

/// The chunks of a row of `rows` logits ([`Inkling2P9Kernels::head_topk9`]).
const fn topk9_chunks(rows: usize) -> usize {
    if rows < TOPK9_CHUNK {
        1
    } else {
        rows / TOPK9_CHUNK
    }
}

/// The pairs [`Inkling2P9Kernels::head_topk9`] keeps between its phases for
/// `ntok` rows of `rows` logits, `kk` a row.
#[must_use]
pub const fn topk9_scratch_len(rows: usize, kk: usize, ntok: usize) -> usize {
    ntok * topk9_chunks(rows) * kk
}

/// Rows a block of the GEMVs takes (eight warps of two rows).
const GEMV_BLOCK_ROWS: u32 = 16;

/// Values a lane's step reads (one 16-byte chunk): `q8` and BF16.
const Q8_CHUNK: usize = 16;
const BF16_CHUNK: usize = 8;

/// The kernel for a matrix of `k` columns: the fewest steps (chunks a lane)
/// that cover it, or `None` (past the widest, or a `q8` matrix of five steps
/// or fewer: Phase 7's `gemv3b` streams those as fast, MEASURED on the
/// 5070 Ti).
fn pick(m: &ProjRef<'_>, k: usize) -> Option<usize> {
    let lane_chunks = |chunk: usize| k.div_ceil(chunk).div_ceil(32);
    match m {
        ProjRef::Q8(_) => (lane_chunks(Q8_CHUNK) == 6).then_some(Q8_S6),
        ProjRef::Bf16(_) => match lane_chunks(BF16_CHUNK) {
            0..=9 => Some(BF16_S9),
            10..=12 => Some(BF16_S12),
            _ => None,
        },
    }
}

/// The floats a lanes-order row of `k` takes before its chunk sums: `k`
/// rounded up to a whole step of 32 lanes (512 floats).
const fn lanes_len(k: usize) -> usize {
    k.div_ceil(512) * 512
}

/// The floats a token's lanes copy of `segs` segments of `k` takes
/// ([`Inkling2P9Kernels::x_lanes`]).
#[must_use]
pub const fn lanes_copy_len(k: usize, segs: usize) -> usize {
    segs * (lanes_len(k) + k / 16)
}

/// A copy of `n` tokens' input segments in the lanes' order
/// ([`Inkling2P9Kernels::x_lanes`] writes it): `segs` segments a token (one
/// when every segment reads the same input), each its `k` floats (in steps
/// of 512) and then its `k / 16` chunks' x sums, token `t`'s at `t ts`.
#[derive(Clone, Copy, Debug)]
pub struct LanesCopy<'a> {
    xl: &'a DeviceSlice<f32>,
    ts: usize,
    k: usize,
    segs: usize,
    n: usize,
}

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

/// Weights a GGML k-quant block holds.
pub const KQ_BLOCK: usize = 256;

/// The GGML k-quant formats Phase 9's drafter GEMVs read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KQuant {
    /// `Q4_K`: per block an f16 scale and minimum, eight 6-bit sub-scales
    /// and sub-minimums, 4-bit quants (`w = d sc q - dmin m`), 144 bytes.
    Q4K,
    /// `Q6_K`: per block 6-bit quants, sixteen signed 8-bit sub-scales and
    /// an f16 scale (`w = d sc (q - 32)`), 210 bytes.
    Q6K,
}

impl KQuant {
    /// The format of a GGML type, if one of these.
    #[must_use]
    pub const fn of(t: GgmlType) -> Option<KQuant> {
        match t {
            GgmlType::Q4_K => Some(KQuant::Q4K),
            GgmlType::Q6_K => Some(KQuant::Q6K),
            _ => None,
        }
    }

    /// Bytes a block takes.
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            KQuant::Q4K => 144,
            KQuant::Q6K => 210,
        }
    }
}

/// A GGML `Q4_K` or `Q6_K` matrix on the host as its file's block bytes:
/// `rows x k`, `k` a multiple of 256, each row its `k / 256` blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgmlKHostMatrix {
    kind: KQuant,
    rows: usize,
    k: usize,
    bytes: Vec<u8>,
}

/// `Q4_K`'s sub-block `j`'s 6-bit scale and minimum (GGML's
/// `get_scale_min_k4`).
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn f16_at(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// The least binary16 at least `t` (`t` finite, positive and below
/// 65,504), as its bits.
fn f16_at_least(t: f32) -> u16 {
    let mut h = if t < 6.103_515_6e-5 {
        // a subnormal: m 2^-24
        (t * 16_777_216.0) as u16
    } else {
        let b = t.to_bits();
        let e = ((b >> 23) & 0xff).saturating_sub(112);
        ((e << 10) | ((b >> 13) & 0x3ff)) as u16
    };
    while f16_to_f32(h) < t && h < 0x7bff {
        h += 1;
    }
    h
}

impl GgmlKHostMatrix {
    /// A matrix from its file's block bytes.
    ///
    /// # Errors
    ///
    /// `Shape` for a zero shape, `k` not a multiple of 256 or bytes of
    /// another length.
    pub fn from_ggml_bytes(
        kind: KQuant,
        rows: usize,
        k: usize,
        bytes: Vec<u8>,
    ) -> Result<GgmlKHostMatrix, Refusal> {
        let blocks = rows.checked_mul(k / KQ_BLOCK);
        if rows == 0
            || k == 0
            || !k.is_multiple_of(KQ_BLOCK)
            || blocks.and_then(|b| b.checked_mul(kind.block_bytes())) != Some(bytes.len())
        {
            return Err(shape(
                "k-quant matrix",
                format!("{kind:?} {rows} x {k}: {} bytes", bytes.len()),
            ));
        }
        Ok(GgmlKHostMatrix {
            kind,
            rows,
            k,
            bytes,
        })
    }

    /// Tensor `name` of `file` (`ne[0]` its `k`).
    ///
    /// # Errors
    ///
    /// `Shape` for a tensor of another type; as the read and
    /// [`Self::from_ggml_bytes`].
    pub fn read<R: Read + Seek>(
        file: &mut GgufFile<R>,
        name: &str,
    ) -> Result<GgmlKHostMatrix, Refusal> {
        let t = file.tensor(name).map_err(Refusal::from)?;
        let kind = KQuant::of(t.ggml_type())
            .ok_or_else(|| shape("k-quant matrix", format!("{name} is not Q4_K or Q6_K")))?;
        let (rows, k) = t.matrix();
        let (rows, k) = (
            usize::try_from(rows).map_err(|_| Refusal::Size)?,
            usize::try_from(k).map_err(|_| Refusal::Size)?,
        );
        let bytes = file.read_tensor_bytes(name).map_err(Refusal::from)?;
        GgmlKHostMatrix::from_ggml_bytes(kind, rows, k, bytes)
    }

    /// The format.
    #[must_use]
    pub const fn kind(&self) -> KQuant {
        self.kind
    }

    /// Rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Columns.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Row `r`'s values, exactly GGML's `dequantize_row_q4_K` or
    /// `dequantize_row_q6_K` (each value one f32 product and difference).
    ///
    /// # Panics
    ///
    /// For `r` past the rows.
    #[must_use]
    pub fn row(&self, r: usize) -> Vec<f32> {
        let bb = self.kind.block_bytes();
        let nb = self.k / KQ_BLOCK;
        let mut out = vec![0.0_f32; self.k];
        for (i, b) in self.bytes[r * nb * bb..(r + 1) * nb * bb]
            .chunks_exact(bb)
            .enumerate()
        {
            let y = &mut out[i * KQ_BLOCK..(i + 1) * KQ_BLOCK];
            match self.kind {
                KQuant::Q4K => {
                    let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
                    let (sc, qs) = (&b[4..16], &b[16..144]);
                    for j in 0..4 {
                        let (s1, m1) = scale_min_k4(2 * j, sc);
                        let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                        let (d1, mm1) = (d * f32::from(s1), dmin * f32::from(m1));
                        let (d2, mm2) = (d * f32::from(s2), dmin * f32::from(m2));
                        for l in 0..32 {
                            let q = qs[32 * j + l];
                            y[64 * j + l] = d1 * f32::from(q & 0xF) - mm1;
                            y[64 * j + 32 + l] = d2 * f32::from(q >> 4) - mm2;
                        }
                    }
                }
                KQuant::Q6K => {
                    let d = f16_at(b, 208);
                    let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
                    let s = |i: usize| f32::from(sc[i].cast_signed());
                    for n in 0..2 {
                        for l in 0..32 {
                            let is = l / 16;
                            let (a, c, h) = (ql[64 * n + l], ql[64 * n + l + 32], qh[32 * n + l]);
                            let q = |lo: u8, hi: u8| {
                                f32::from(((lo & 0xF) | ((hi & 3) << 4)).cast_signed() - 32)
                            };
                            let base = 128 * n + l;
                            y[base] = d * s(8 * n + is) * q(a, h);
                            y[base + 32] = d * s(8 * n + is + 2) * q(c, h >> 2);
                            y[base + 64] = d * s(8 * n + is + 4) * q(a >> 4, h >> 4);
                            y[base + 96] = d * s(8 * n + is + 6) * q(c >> 4, h >> 6);
                        }
                    }
                }
            }
        }
        out
    }

    /// The matrix re-blocked to GGML `Q8_0` (for kernels that read only
    /// that: each 32 values' scale the least binary16 at least their
    /// largest magnitude / 127, each quant rounded to nearest).
    ///
    /// # Errors
    ///
    /// As [`GgmlQ8HostMatrix::from_ggml_bytes`].
    pub fn to_q8_0(&self) -> Result<GgmlQ8HostMatrix, Refusal> {
        let mut bytes = Vec::with_capacity(self.rows * self.k / 32 * 34);
        for r in 0..self.rows {
            for v in self.row(r).as_chunks::<32>().0 {
                let amax = v.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
                let h = if amax > 0.0 {
                    f16_at_least(amax / 127.0)
                } else {
                    0
                };
                let d = f16_to_f32(h);
                bytes.extend_from_slice(&h.to_le_bytes());
                for x in v {
                    let q = if d > 0.0 {
                        (x / d).round().clamp(-127.0, 127.0)
                    } else {
                        0.0
                    };
                    bytes.push((q as i8).cast_unsigned());
                }
            }
        }
        GgmlQ8HostMatrix::from_ggml_bytes(self.rows, self.k, &bytes).map_err(Refusal::from)
    }
}

/// A [`GgmlKHostMatrix`] in device memory ([`Inkling2P9Kernels::kq_gemvb`]).
#[derive(Debug)]
pub struct GgmlKMatrix {
    kind: KQuant,
    rows: u32,
    k: u32,
    bytes: DeviceSlice<u8>,
}

impl GgmlKMatrix {
    /// Upload `host`.
    ///
    /// # Errors
    ///
    /// `Size` past `u32` dimensions; as [`DeviceSlice::upload`].
    pub fn upload(ctx: &Context, host: &GgmlKHostMatrix) -> Result<GgmlKMatrix, Refusal> {
        Ok(GgmlKMatrix {
            kind: host.kind,
            rows: u32_of(host.rows)?,
            k: u32_of(host.k)?,
            bytes: DeviceSlice::upload(ctx, &host.bytes)?,
        })
    }

    /// The format.
    #[must_use]
    pub const fn kind(&self) -> KQuant {
        self.kind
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

    /// Device bytes held.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.bytes.buffer().bytes()
    }
}

/// The loaded Phase 9 module and its functions.
#[derive(Debug)]
pub struct Inkling2P9Kernels {
    module: Module,
    f: Vec<Function>,
    /// [`Self::use_one_row_q4k`].
    q4k_one_row: core::cell::Cell<bool>,
}

impl Inkling2P9Kernels {
    /// Check the module's `.entry` lists against [`P9_ENTRIES`], load it
    /// into `ctx` and bind every function with its parameter kinds.
    ///
    /// # Errors
    ///
    /// `Shape` when the text's entries differ; as [`Context::load_approved`]
    /// and [`Module::function_typed`].
    pub fn load(ctx: &Context) -> Result<Inkling2P9Kernels, Refusal> {
        let declared = parse_entries(INKLING2_P9_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = P9_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("ptx", "the .entry lists differ from P9_ENTRIES"));
        }
        let module = ctx.load_approved(&INKLING2_P9_PTX)?;
        let f = P9_ENTRIES
            .iter()
            .map(|e| module.function_typed(e.name, e.params.to_vec()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Inkling2P9Kernels {
            module,
            f,
            q4k_one_row: core::cell::Cell::new(false),
        })
    }

    /// The loaded module.
    #[must_use]
    pub const fn module(&self) -> &Module {
        &self.module
    }

    /// The functions, in [`P9_ENTRIES`] order.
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

    /// Copy `n` tokens' input segments (`x + t x_ts + seg.offsets[s]`, `k`
    /// floats each; one segment when all three offsets agree) into `xl` in
    /// the lanes' order of the `q8` GEMVs, each followed by its chunks' x
    /// sums, token `t`'s at `t segs (K + k / 16)` (`K` the floats of
    /// [`lanes_len`]).
    ///
    /// # Errors
    ///
    /// `Shape` for `n` outside `1..=8`, `k` not a positive multiple of 64,
    /// a stride or offset not a multiple of 4, operands past their buffers
    /// or `xl` aliasing `x`; otherwise as a launch.
    pub fn x_lanes<'a>(
        &self,
        stream: &Stream,
        (x, x_ts): (&DeviceSlice<f32>, usize),
        offsets: [usize; 3],
        k: usize,
        xl: &'a DeviceSlice<f32>,
        n: usize,
    ) -> Result<LanesCopy<'a>, Refusal> {
        let kn = "x_lanes";
        if n == 0 || n > MAX_BATCH_ROWS {
            return Err(shape(kn, format!("{n} rows (1 to {MAX_BATCH_ROWS})")));
        }
        if k == 0 || !k.is_multiple_of(64) {
            return Err(shape(kn, format!("k {k}")));
        }
        // Each chunk is four 16-byte loads.
        if !x_ts.is_multiple_of(4) || offsets.iter().any(|o| !o.is_multiple_of(4)) {
            return Err(shape(kn, format!("x stride {x_ts}, offsets {offsets:?}")));
        }
        let segs = if offsets[0] == offsets[1] && offsets[1] == offsets[2] {
            1
        } else {
            3
        };
        for &off in &offsets[..segs] {
            need(kn, "x", fits(x.len(), n, x_ts, off, k))?;
        }
        // A segment's copy: its k floats in a whole number of steps, then its
        // k / 16 chunks' x sums.
        let seg_len = lanes_len(k) + k / 16;
        let ts = segs * seg_len;
        need(kn, "xl", fits(xl.len(), n, ts, 0, ts))?;
        if x.is_same(xl) {
            return Err(shape(kn, "xl aliases x"));
        }
        let args = [
            x.arg(),
            xl.arg(),
            Arg::U32(u32_of(k)?),
            Arg::U32(u32_of(x_ts)?),
            Arg::U32(u32_of(ts)?),
            Arg::U32(u32_of(offsets[0])?),
            Arg::U32(u32_of(offsets[1])?),
            Arg::U32(u32_of(offsets[2])?),
        ];
        let d = LaunchDims {
            grid: [
                u32_of((k / 16).div_ceil(BLOCK_THREADS as usize))?,
                u32_of(segs)?,
                u32_of(n)?,
            ],
            block: [BLOCK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(X_LANES, stream, d, &args)?;
        Ok(LanesCopy { xl, ts, k, segs, n })
    }

    /// Phase 9's `input_stage9_tok_f32`, for
    /// [`super::Inkling2P6pKernels::input_stage_tok_by`].
    #[must_use]
    pub fn input_stage9(&self) -> &Function {
        &self.f[INPUT_9]
    }

    /// Phase 8's [`super::Inkling2P8Kernels::head_topk`] in two phases: row
    /// `t`'s `kk` largest logits (each plus `bias[i]` when given) into
    /// `cand[t c_ts ..+ kk]`, in no particular order. First a block a
    /// 2,048-logit chunk of a row keeps its chunk's `kk` largest as (value,
    /// row) pairs in `scratch` (the row's `kk` largest are among them), then
    /// a block a row selects from its chunks' pairs: the same set as one
    /// select over the row (of equal values at the edge, which ones is the
    /// atomics' order, as Phase 8's), on many blocks instead of one a row.
    ///
    /// # Errors
    ///
    /// As `head_topk`; `Shape` for scratch shorter than
    /// [`topk9_scratch_len`] or aliasing an operand.
    #[allow(
        clippy::too_many_arguments,
        reason = "the select's operands and its scratch"
    )]
    pub fn head_topk9(
        &self,
        stream: &Stream,
        (logits, l_ts): (&DeviceSlice<f32>, usize),
        (rows, bias): (usize, Option<&DeviceSlice<f32>>),
        (cand, c_ts): (&DeviceSlice<u32>, usize),
        kk: usize,
        ntok: usize,
        (sval, sidx): (&DeviceSlice<f32>, &DeviceSlice<u32>),
    ) -> Result<(), Refusal> {
        let k = "head_topk9";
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
        let len = topk9_scratch_len(rows, kk, ntok);
        need(k, "scratch", sval.len() >= len && sidx.len() >= len)?;
        if cand.is_same(logits) || sval.is_same(logits) {
            return Err(shape(k, "operands alias"));
        }
        let nch = topk9_chunks(rows);
        let first = [
            logits.arg(),
            bias.unwrap_or(logits).arg(),
            sval.arg(),
            sidx.arg(),
            Arg::U32(u32_of(rows)?),
            Arg::U32(u32_of(l_ts)?),
            Arg::U32(u32_of(kk)?),
            Arg::U32(u32_of(kk)?),
            Arg::U32(u32_of(ntok)?),
            Arg::U32(u32::from(bias.is_some())),
            Arg::U32(u32_of(nch)?),
        ];
        let d1 = LaunchDims {
            grid: [u32_of(nch)?, u32_of(ntok)?, 1],
            block: [TOPK9_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(TOPK_C9, stream, d1, &first)?;
        let pairs = nch * kk;
        let second = [
            sval.arg(),
            sval.arg(),
            cand.arg(),
            sidx.arg(),
            Arg::U32(u32_of(pairs)?),
            Arg::U32(u32_of(pairs)?),
            Arg::U32(u32_of(c_ts)?),
            Arg::U32(u32_of(kk)?),
            Arg::U32(u32_of(ntok)?),
            Arg::U32(0),
        ];
        let d2 = LaunchDims {
            grid: [u32_of(ntok)?, 1, 1],
            block: [TOPK9_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(TOPK_M9, stream, d2, &second)
    }

    /// Phase 9's `moe_q3_w2_v9_f32` (Phase 8's `moe_q3_w2_v_f32` at 80
    /// registers), for [`super::Inkling2P8Kernels::moe_w2_v_by`].
    #[must_use]
    pub fn moe_w2_v9(&self) -> &Function {
        &self.f[W2_Q3_9]
    }

    /// Phase 9's `gate_mix9_tok_f32`, for
    /// [`super::Inkling2P6pKernels::gated_input_tok_by`].
    #[must_use]
    pub fn gate_mix9(&self) -> &Function {
        &self.f[GMIX_9]
    }

    /// Phase 7's [`super::Inkling2P7Kernels::ggml_gemvb`] over a k-quant
    /// matrix: `y[t y_ts + yoff + r] = sum_c W[r][c] x[t x_ts + xoff + c]
    /// (+ bias[r])` for the `n <= 8` tokens.
    ///
    /// # Errors
    ///
    /// `Shape` for `n` outside `1..=8`, `x_ts` or `xoff` not a multiple of
    /// 4, operands past their buffers, a bias of another length or `y`
    /// aliasing `x`; otherwise as a launch.
    pub fn kq_gemvb(
        &self,
        stream: &Stream,
        w: &GgmlKMatrix,
        (x, x_ts, xoff): (&DeviceSlice<f32>, usize, usize),
        (y, y_ts, yoff): (&DeviceSlice<f32>, usize, usize),
        bias: Option<&DeviceSlice<f32>>,
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "kq_gemvb";
        if n == 0 || n > MAX_BATCH_ROWS {
            return Err(shape(k, format!("{n} rows (1 to {MAX_BATCH_ROWS})")));
        }
        let (rows, kk) = (w.rows as usize, w.k as usize);
        if !x_ts.is_multiple_of(4) || !xoff.is_multiple_of(4) {
            return Err(shape(k, format!("x stride {x_ts}, offset {xoff}")));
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
            w.bytes.arg(),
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
        // Q4_K by Phase 9's two-row kernel (16 rows a block), Q6_K a row a
        // warp (8 a block); [`Self::use_one_row_q4k`] keeps the one-row kernel.
        let (f, rows_a_block) = match (w.kind, self.q4k_one_row.get()) {
            (KQuant::Q4K, false) => (KQ_Q4_9, 16),
            (KQuant::Q4K, true) => (KQ_Q4, 8),
            (KQuant::Q6K, _) => (KQ_Q6, 8),
        };
        let d = LaunchDims {
            grid: [w.rows.div_ceil(rows_a_block), 1, 1],
            block: [BLOCK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(f, stream, d, &args)
    }

    /// Run `Q4_K` matrices by the one-row kernel (`q4k_gemvb_f32`,
    /// `true`) or by `q4k_gemv9_f32` (`false`, the default), to compare.
    pub fn use_one_row_q4k(&self, on: bool) {
        self.q4k_one_row.set(on);
    }

    /// Whether [`Self::gemv9`] takes a matrix of this form and width (else
    /// Phase 7's `gemv3b` runs it).
    #[must_use]
    pub fn takes(m: ProjRef<'_>) -> bool {
        let (_, cols) = m.dims();
        pick(&m, cols as usize).is_some()
    }

    /// Phase 7's [`super::Inkling2P7Kernels::gemv3b`] over a BF16 matrix,
    /// each output bit for bit its (the decode GEMV's): `y[t y_ts + yoff +
    /// r] = sum_c W[r][c] x[t x_ts + xo(r) + c]` for the `n <= 8` tokens, the
    /// segments' inputs at `seg.offsets`.
    ///
    /// # Errors
    ///
    /// `Shape` for a `q8` matrix (it reads a lanes copy:
    /// [`Self::gemv9_lanes`]), `n` outside `1..=8`, a matrix wider than the
    /// kernels take, segments out of order or ending at an odd row, operands
    /// past their buffers or `y` aliasing `x`; otherwise as a launch.
    pub fn gemv9(
        &self,
        stream: &Stream,
        m: ProjRef<'_>,
        (x, x_ts): (&DeviceSlice<f32>, usize),
        seg: Segments,
        y: (&DeviceSlice<f32>, usize, usize),
        n: usize,
    ) -> Result<(), Refusal> {
        if matches!(m, ProjRef::Q8(_)) {
            return Err(shape("gemv9", "a q8 matrix reads a lanes copy"));
        }
        self.gemv9_any(stream, m, (x, x_ts), seg, y, n)
    }

    /// Phase 7's [`super::Inkling2P7Kernels::gemv3b`] over a `q8` matrix,
    /// each output bit for bit its, its x the lanes copy `xl` of the
    /// segments' inputs ([`Self::x_lanes`], every token of the batch) and
    /// the rows' segments ending at `ends`.
    ///
    /// # Errors
    ///
    /// `Shape` for a BF16 matrix, a copy of fewer tokens or another width;
    /// as [`Self::gemv9`].
    pub fn gemv9_lanes(
        &self,
        stream: &Stream,
        m: ProjRef<'_>,
        xl: &LanesCopy<'_>,
        ends: [usize; 2],
        y: (&DeviceSlice<f32>, usize, usize),
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "gemv9_lanes";
        if !matches!(m, ProjRef::Q8(_)) {
            return Err(shape(k, "a BF16 matrix reads x itself"));
        }
        if n > xl.n || m.dims().1 as usize != xl.k {
            return Err(shape(k, "a lanes copy of other tokens or width"));
        }
        let seg_len = lanes_len(xl.k) + xl.k / 16;
        let offsets = if xl.segs == 1 {
            [0, 0, 0]
        } else {
            [0, seg_len, 2 * seg_len]
        };
        let seg = Segments { ends, offsets };
        self.gemv9_any(stream, m, (xl.xl, xl.ts), seg, y, n)
    }

    /// Phase 7's [`super::Inkling2P7Kernels::head_b`] over a `q8` head for
    /// all `n <= 8` tokens in one launch, x its lanes copy `xl`
    /// ([`Self::x_lanes`] of the rows, one segment): `logits[t l_ts + r]`
    /// (soft-capped by `cap`, 0 is off), each bit for bit the decode head's
    /// value, and each row's first argmax stage in `parts` (exactly
    /// `head_b`'s parts, for `argmax_tok`).
    ///
    /// # Errors
    ///
    /// `Shape` for a BF16 head, a copy of fewer tokens, of another width or
    /// of three segments, a `k` past 2,304, parts of another head or too few
    /// tokens, or logits past their buffer; otherwise as a launch.
    pub fn head9(
        &self,
        stream: &Stream,
        head: ProjRef<'_>,
        xl: &LanesCopy<'_>,
        (logits, l_ts): (&DeviceSlice<f32>, usize),
        (parts, n): (&BatchParts, usize),
        cap: f32,
    ) -> Result<(), Refusal> {
        let k = "head9";
        let ProjRef::Q8(m) = head else {
            return Err(shape(k, "a BF16 head"));
        };
        if n == 0 || n > MAX_BATCH_ROWS {
            return Err(shape(k, format!("{n} rows (1 to {MAX_BATCH_ROWS})")));
        }
        let (rows, kk) = head.dims();
        let (rows_u, kk_u) = (rows as usize, kk as usize);
        if n > xl.n || kk_u != xl.k || xl.segs != 1 || kk_u > HEAD9_K_MAX {
            return Err(shape(k, "a lanes copy of other tokens, width or segments"));
        }
        need(k, "logits", fits(logits.len(), n, l_ts, 0, rows_u))?;
        if n > parts.tokens() as usize || parts.blocks() != rows.div_ceil(8).min(HEAD9_BLOCKS) {
            return Err(shape(k, "parts of another head"));
        }
        let (pv, pi) = parts.slices();
        if logits.is_same(xl.xl) {
            return Err(shape(k, "logits alias x"));
        }
        let args = [
            m.q.arg(),
            m.scales.arg(),
            m.biases.arg(),
            xl.xl.arg(),
            logits.arg(),
            pv.arg(),
            pi.arg(),
            Arg::U32(rows),
            Arg::U32(kk),
            Arg::U32(u32_of(n)?),
            Arg::U32(u32_of(xl.ts)?),
            Arg::U32(u32_of(l_ts)?),
            Arg::U32(parts.per_token()),
            Arg::F32(cap),
        ];
        let d = LaunchDims {
            grid: [parts.blocks(), 1, 1],
            block: [BLOCK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(HEAD_9, stream, d, &args)
    }

    fn gemv9_any(
        &self,
        stream: &Stream,
        m: ProjRef<'_>,
        (x, x_ts): (&DeviceSlice<f32>, usize),
        seg: Segments,
        (y, y_ts, yoff): (&DeviceSlice<f32>, usize, usize),
        n: usize,
    ) -> Result<(), Refusal> {
        let k = "gemv9";
        if n == 0 || n > MAX_BATCH_ROWS {
            return Err(shape(k, format!("{n} rows (1 to {MAX_BATCH_ROWS})")));
        }
        let (rows, cols) = m.dims();
        let (rows_u, cols_u) = (rows as usize, cols as usize);
        let f = pick(&m, cols_u).ok_or_else(|| shape(k, format!("k {cols_u}")))?;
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
        let d = LaunchDims {
            grid: [rows.div_ceil(GEMV_BLOCK_ROWS), 1, 1],
            block: [BLOCK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(f, stream, d, &args)
    }
}
