//! Inkling2's Phase 5 kernels ([`INKLING2_P5_PTX`], a fourth module, so the
//! Phase 2, 3 and 4 modules stay exactly as reviewed), their typed,
//! length-checked launch wrappers ([`Inkling2P5Kernels`]), and the host and
//! device forms they read: the low-bit expert banks, the q4 KV cache, the
//! decode cursor and the log-scaling table.
//!
//! | kernel | operation |
//! |---|---|
//! | `moe_q3_g128_gemv_f32` | the routed experts of a `q3_g128` bank (3.25 bits a weight), every route in one launch, each route's expert read on the device |
//! | `moe_q2_g128_gemv_f32` | the same over a `q2_g128` bank (2.25 bits a weight) |
//! | `kv_append_q4_f32` | one token's K and V rows quantized into the q4 affine cache (72 bytes a head and position) |
//! | `rel_attn_decode_q4_splitk_f32` | Phase 3's split-K stage one over the q4 cache |
//! | `kv_append_q8_cursor_f32` | Phase 3's `kv_append_q8_f32`, the position read from the device cursor |
//! | `kv_append_q4_cursor_f32` | `kv_append_q4_f32`, the position read from the cursor |
//! | `rel_clip_table_cursor_f32` | Phase 4's `rel_clip_table_f32`, tau read from the device table at the cursor's position |
//! | `rel_attn_decode_q8_splitk_cursor_f32` | Phase 3's split-K stage one, `seq_len` read from the cursor |
//! | `rel_attn_decode_q4_splitk_cursor_f32` | the q4 stage one, `seq_len` read from the cursor |
//! | `tau_scale_cursor_f32` | the global layers' log scaling of the query, tau at the cursor's position |
//!
//! **The low-bit banks** (`q3_g128`, `q2_g128`) are plain uniform affine
//! quantization over groups of 128 weights along `k`: `w = scale * q +
//! bias`, `q` in `0..=7` (3 bits) or `0..=3` (2 bits), `scale` and `bias`
//! bfloat16 packed in one word. A group is 12 (or 8) words: words 0..8 hold
//! weight `w`'s low two bits at word `w / 16`, bits `2 (w % 16)`; for q3,
//! words 8..12 hold its third bit at word `8 + w / 32`, bit `w % 32`. No
//! lookup table. [`LowBitHostMatrix`] is the host form, [`LowBitBank`] a
//! stacked bank on the device.
//!
//! **The q4 KV cache** ([`Q4KvCache`]) holds a 128-wide row as two groups
//! of 64: 16 words of nibbles (element `t` at word `t / 8`, bits `4 (t %
//! 8)`) and two words of (bf16 scale, bf16 bias). Its quantizer is the `q8_0`
//! cache's with 15 levels, bit for bit as [`Q4HostRows::quantize`].
//!
//! **The cursor** ([`DecodeCursor`]) is the device pair `[pos, seq_len]`
//! (`seq_len = pos + 1`) the cursor kernels read, so one captured graph
//! replays at every position: the host writes these 8 bytes before each
//! replay and nothing in the graph names a position.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    reason = "index arithmetic over shapes each wrapper checks first (every width far below u32)"
)]

use super::p3::{Inkling2P3Kernels, SplitKScratch};
use super::p4::{RelTable, log_scale_tau};
use super::reference::AttentionShape;
use super::{
    BLOCK_THREADS, DeviceSlice, EntrySpec, HEAD_DIM, Q8KvCache, bf16_to_f32, exact_len,
    f32_to_bf16, parse_entries, ptx5, shape, u32_of,
};
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};

use KernelParam::{F32, Pointer as P, U32};

/// The Phase 5 module's PTX text.
pub const INKLING2_P5_PTX: ApprovedPtx = ApprovedPtx::new("inkling2-phase5", ptx5::TEXT_P5);

/// The ten entries of [`INKLING2_P5_PTX`], in source order. Loading refuses
/// a text whose own `.entry` lists differ.
pub const P5_ENTRIES: [EntrySpec; 10] = [
    EntrySpec {
        name: "moe_q3_g128_gemv_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "moe_q2_g128_gemv_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "kv_append_q4_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "rel_attn_decode_q4_splitk_f32",
        params: &[
            P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, F32,
        ],
    },
    EntrySpec {
        name: "kv_append_q8_cursor_f32",
        params: &[P, P, P, P, P, P, P, P, U32, U32, P],
    },
    EntrySpec {
        name: "kv_append_q4_cursor_f32",
        params: &[P, P, P, P, P, P, U32, U32, P],
    },
    EntrySpec {
        name: "rel_clip_table_cursor_f32",
        params: &[P, P, P, P, U32, U32, U32, F32, P, U32, P],
    },
    EntrySpec {
        name: "rel_attn_decode_q8_splitk_cursor_f32",
        params: &[
            P, P, P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, F32,
        ],
    },
    EntrySpec {
        name: "rel_attn_decode_q4_splitk_cursor_f32",
        params: &[
            P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, F32,
        ],
    },
    EntrySpec {
        name: "tau_scale_cursor_f32",
        params: &[P, U32, P, U32, P],
    },
];

/// Weights per group of a low-bit bank (along `k`).
pub const LOWBIT_GROUP: usize = 128;

/// Rows of a low-bit launch's block (one warp a row).
const LOWBIT_ROWS_PER_BLOCK: u32 = 8;

/// Elements per q4 KV group (two per 128-wide row).
pub const Q4_KV_GROUP: usize = 64;

/// Words of nibbles per q4 KV row (128 elements, 8 a word).
pub const Q4_KV_WORDS: usize = 16;

/// Threads of a KV append's block: one per element of a 128-wide row.
const KV_THREADS: u32 = 128;

/// The most routes a launch spreads over its grid's y dimension.
const MAX_ROUTES: usize = 65_535;

/// A low-bit bank's precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LowBits {
    /// `q3_g128`: 3 bits a weight, 12 words and one scale word per 128
    /// (3.25 bits a weight).
    Q3,
    /// `q2_g128`: 2 bits a weight, 8 words and one scale word per 128 (2.25
    /// bits a weight).
    Q2,
}

impl LowBits {
    /// Bits a weight.
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            LowBits::Q3 => 3,
            LowBits::Q2 => 2,
        }
    }

    /// The largest level (`2^bits - 1`).
    #[must_use]
    pub const fn top(self) -> u8 {
        match self {
            LowBits::Q3 => 7,
            LowBits::Q2 => 3,
        }
    }

    /// Words per group of 128 (the scale word not counted).
    #[must_use]
    pub const fn words(self) -> usize {
        match self {
            LowBits::Q3 => 12,
            LowBits::Q2 => 8,
        }
    }

    /// The scheme's name in a checkpoint (`q3_g128`, `q2_g128`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            LowBits::Q3 => "q3_g128",
            LowBits::Q2 => "q2_g128",
        }
    }

    /// The scheme a checkpoint names.
    #[must_use]
    pub fn from_name(name: &str) -> Option<LowBits> {
        [LowBits::Q3, LowBits::Q2]
            .into_iter()
            .find(|b| b.name() == name)
    }
}

/// One group's scale word: the bf16 scale in the low half, the bf16 bias
/// in the high half.
#[must_use]
pub fn scale_word(scale: u16, bias: u16) -> u32 {
    u32::from(scale) | (u32::from(bias) << 16)
}

/// Pack one group's 128 levels (each at most `bits.top()`) into its words,
/// appended to `out`: low two bits of weight `w` at word `w / 16`, bits `2
/// (w % 16)`; for q3, the third bit at word `8 + w / 32`, bit `w % 32`.
pub fn pack_group(bits: LowBits, q: &[u8; LOWBIT_GROUP], out: &mut Vec<u32>) {
    let mut words = [0_u32; 12];
    for (w, &level) in q.iter().enumerate() {
        let level = u32::from(level.min(bits.top()));
        words[w / 16] |= (level & 3) << (2 * (w % 16));
        if bits == LowBits::Q3 {
            words[8 + w / 32] |= ((level >> 2) & 1) << (w % 32);
        }
    }
    out.extend_from_slice(&words[..bits.words()]);
}

/// The 128 levels of one packed group (`words` exactly `bits.words()`).
#[must_use]
pub fn unpack_group(bits: LowBits, words: &[u32]) -> [u8; LOWBIT_GROUP] {
    let mut q = [0_u8; LOWBIT_GROUP];
    for (w, level) in q.iter_mut().enumerate() {
        let lo = words.get(w / 16).map_or(0, |x| (x >> (2 * (w % 16))) & 3);
        let hi = if bits == LowBits::Q3 {
            words.get(8 + w / 32).map_or(0, |x| (x >> (w % 32)) & 1)
        } else {
            0
        };
        *level = u8::try_from(lo | (hi << 2)).unwrap_or(0);
    }
    q
}

/// Round-to-nearest affine quantization of one group: bias = bf16(min),
/// scale = bf16(max((max - min) / top, 2^-126)), q = round((w - bias) /
/// scale) clamped to `0..=top` (NaN to 0). Returns the levels, the scale and
/// the bias bits.
#[must_use]
pub fn quantize_group_rtn(
    bits: LowBits,
    w: &[f32; LOWBIT_GROUP],
) -> ([u8; LOWBIT_GROUP], u16, u16) {
    let lo = w.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (lo, hi) = if lo.is_finite() && hi.is_finite() {
        (lo, hi)
    } else {
        (0.0, 0.0)
    };
    let top = f32::from(bits.top());
    let bias = f32_to_bf16(lo);
    let scale = f32_to_bf16(((hi - lo) / top).max(f32::MIN_POSITIVE));
    (levels_for(bits, w, scale, bias), scale, bias)
}

/// Each weight's nearest level under a given (bf16) scale and bias.
#[must_use]
pub fn levels_for(
    bits: LowBits,
    w: &[f32; LOWBIT_GROUP],
    scale: u16,
    bias: u16,
) -> [u8; LOWBIT_GROUP] {
    let (s, b) = (bf16_to_f32(scale), bf16_to_f32(bias));
    let top = f32::from(bits.top());
    let mut q = [0_u8; LOWBIT_GROUP];
    for (level, &x) in q.iter_mut().zip(w) {
        let v = (x - b) / s;
        *level = if v.is_nan() {
            0
        } else {
            v.round().clamp(0.0, top) as u8
        };
    }
    q
}

/// A low-bit matrix on the host: `rows x k` (`k` a multiple of 128), `qw`
/// `[rows, k / 128, words]`, `sb` `[rows, k / 128]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowBitHostMatrix {
    bits: LowBits,
    rows: usize,
    k: usize,
    qw: Vec<u32>,
    sb: Vec<u32>,
}

impl LowBitHostMatrix {
    /// A matrix from its parts.
    ///
    /// # Errors
    ///
    /// `Shape` for a zero dimension, `k` not a multiple of 128, or a part of
    /// the wrong length.
    pub fn new(
        bits: LowBits,
        rows: usize,
        k: usize,
        qw: Vec<u32>,
        sb: Vec<u32>,
    ) -> Result<LowBitHostMatrix, Refusal> {
        let what = "low-bit matrix";
        if rows == 0 || k == 0 || !k.is_multiple_of(LOWBIT_GROUP) {
            return Err(shape(what, format!("{rows} x {k}")));
        }
        let groups = rows.checked_mul(k / LOWBIT_GROUP).ok_or(Refusal::Size)?;
        exact_len(what, "words", groups.checked_mul(bits.words()), qw.len())?;
        exact_len(what, "scales", Some(groups), sb.len())?;
        Ok(LowBitHostMatrix {
            bits,
            rows,
            k,
            qw,
            sb,
        })
    }

    /// Round-to-nearest quantization of a row-major `rows x k` matrix
    /// ([`quantize_group_rtn`] per group).
    ///
    /// # Errors
    ///
    /// As [`LowBitHostMatrix::new`].
    pub fn quantize_rtn(
        bits: LowBits,
        rows: usize,
        k: usize,
        weights: &[f32],
    ) -> Result<LowBitHostMatrix, Refusal> {
        exact_len(
            "low-bit matrix",
            "weights",
            rows.checked_mul(k),
            weights.len(),
        )?;
        if k == 0 || !k.is_multiple_of(LOWBIT_GROUP) {
            return Err(shape("low-bit matrix", "k not a multiple of 128"));
        }
        let mut qw = Vec::new();
        let mut sb = Vec::new();
        for g in weights.as_chunks::<LOWBIT_GROUP>().0 {
            let (q, s, b) = quantize_group_rtn(bits, g);
            pack_group(bits, &q, &mut qw);
            sb.push(scale_word(s, b));
        }
        LowBitHostMatrix::new(bits, rows, k, qw, sb)
    }

    /// The dequantized row-major matrix (`scale * q + bias`), in `f64`.
    #[must_use]
    pub fn dequantize(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.rows * self.k);
        for (words, &sbw) in self.qw.chunks_exact(self.bits.words()).zip(&self.sb) {
            let s = f64::from(bf16_to_f32((sbw & 0xffff) as u16));
            let b = f64::from(bf16_to_f32((sbw >> 16) as u16));
            for q in unpack_group(self.bits, words) {
                out.push(s * f64::from(q) + b);
            }
        }
        out
    }

    /// The precision.
    #[must_use]
    pub const fn bits(&self) -> LowBits {
        self.bits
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

    /// The packed words.
    #[must_use]
    pub fn words(&self) -> &[u32] {
        &self.qw
    }

    /// The scale words.
    #[must_use]
    pub fn scale_words(&self) -> &[u32] {
        &self.sb
    }
}

/// A stacked low-bit expert bank in device memory: `experts` matrices of
/// `rows x k`.
#[derive(Debug)]
pub struct LowBitBank {
    bits: LowBits,
    experts: u32,
    rows: u32,
    k: u32,
    qw: DeviceSlice<u32>,
    sb: DeviceSlice<u32>,
}

impl LowBitBank {
    /// Upload a bank from its stacked words (`[experts, rows, k / 128,
    /// words]`) and scale words (`[experts, rows, k / 128]`).
    ///
    /// # Errors
    ///
    /// `Shape` for a zero dimension, `k` not a multiple of 128, or parts of
    /// the wrong lengths; `Size` past `u32`; as [`DeviceSlice::upload`].
    pub fn upload_raw(
        ctx: &Context,
        bits: LowBits,
        (experts, rows, k): (usize, usize, usize),
        qw: &[u32],
        sb: &[u32],
    ) -> Result<LowBitBank, Refusal> {
        let what = "low-bit bank";
        if experts == 0 || rows == 0 || k == 0 || !k.is_multiple_of(LOWBIT_GROUP) {
            return Err(shape(what, format!("{experts} x {rows} x {k}")));
        }
        let groups = experts
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(k / LOWBIT_GROUP))
            .ok_or(Refusal::Size)?;
        exact_len(what, "words", groups.checked_mul(bits.words()), qw.len())?;
        exact_len(what, "scales", Some(groups), sb.len())?;
        Ok(LowBitBank {
            bits,
            experts: u32_of(experts)?,
            rows: u32_of(rows)?,
            k: u32_of(k)?,
            qw: DeviceSlice::upload(ctx, qw)?,
            sb: DeviceSlice::upload(ctx, sb)?,
        })
    }

    /// Upload `experts` (all one shape and precision) as one bank.
    ///
    /// # Errors
    ///
    /// `Shape` for no experts or experts of different shapes; as
    /// [`LowBitBank::upload_raw`].
    pub fn upload(ctx: &Context, experts: &[LowBitHostMatrix]) -> Result<LowBitBank, Refusal> {
        let first = experts
            .first()
            .ok_or_else(|| shape("low-bit bank", "no experts"))?;
        let mut qw = Vec::new();
        let mut sb = Vec::new();
        for m in experts {
            if (m.bits, m.rows, m.k) != (first.bits, first.rows, first.k) {
                return Err(shape("low-bit bank", "experts of different shapes"));
            }
            qw.extend_from_slice(&m.qw);
            sb.extend_from_slice(&m.sb);
        }
        LowBitBank::upload_raw(
            ctx,
            first.bits,
            (experts.len(), first.rows, first.k),
            &qw,
            &sb,
        )
    }

    /// The precision.
    #[must_use]
    pub const fn bits(&self) -> LowBits {
        self.bits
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
        self.qw
            .buffer()
            .bytes()
            .saturating_add(self.sb.buffer().bytes())
    }
}

/// Where a low-bit launch writes: one buffer, or a w13 bank's gate rows
/// (`0..split`) to one and its up rows to another.
#[derive(Clone, Copy, Debug)]
pub enum LowBitOut<'a> {
    /// `y[s * rows + r]`.
    Whole(&'a DeviceSlice<f32>),
    /// `first[s * split + r]` for `r < split`, else `second[s * (rows -
    /// split) + r - split]`.
    Split {
        /// The rows below `split`.
        first: &'a DeviceSlice<f32>,
        /// The rest.
        second: &'a DeviceSlice<f32>,
        /// The first part's rows.
        split: usize,
    },
}

/// q4 KV rows on the host (a whole cache or one token's rows): `rows`
/// rows of 128, [`Q4_KV_WORDS`] words of nibbles and two scale words each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4HostRows {
    rows: usize,
    q: Vec<u32>,
    sb: Vec<u32>,
}

impl Q4HostRows {
    /// Rows from their parts.
    ///
    /// # Errors
    ///
    /// `Shape` for parts of the wrong lengths.
    pub fn new(rows: usize, q: Vec<u32>, sb: Vec<u32>) -> Result<Q4HostRows, Refusal> {
        exact_len("q4 rows", "words", rows.checked_mul(Q4_KV_WORDS), q.len())?;
        exact_len("q4 rows", "scales", rows.checked_mul(2), sb.len())?;
        Ok(Q4HostRows { rows, q, sb })
    }

    /// Quantize `rows` rows of 128 exactly as `kv_append_q4_f32` does: per
    /// group of 64, bias = bf16(min), scale = bf16(max((max - min) / 15,
    /// 2^-126)), q = round half away of (w - bias) / scale clamped to
    /// `0..=15` (NaN and values at or below 0 to 0).
    ///
    /// # Errors
    ///
    /// `Shape` unless `values` is `rows * 128` long.
    pub fn quantize(rows: usize, values: &[f32]) -> Result<Q4HostRows, Refusal> {
        exact_len(
            "q4 rows",
            "values",
            rows.checked_mul(HEAD_DIM),
            values.len(),
        )?;
        let mut q = Vec::with_capacity(rows * Q4_KV_WORDS);
        let mut sb = Vec::with_capacity(rows * 2);
        for group in values.as_chunks::<Q4_KV_GROUP>().0 {
            let lo = group.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let bias = f32_to_bf16(lo);
            let scale = f32_to_bf16(((hi - lo) / 15.0).max(f32::MIN_POSITIVE));
            let (b, s) = (bf16_to_f32(bias), bf16_to_f32(scale));
            for eight in group.as_chunks::<8>().0 {
                let mut word = 0_u32;
                for (j, &w) in eight.iter().enumerate() {
                    let v = (w - b) / s;
                    let level = if v.is_nan() || v <= 0.0 {
                        0
                    } else {
                        v.round().min(15.0) as u32
                    };
                    word |= level << (4 * j);
                }
                q.push(word);
            }
            sb.push(scale_word(scale, bias));
        }
        Q4HostRows::new(rows, q, sb)
    }

    /// The dequantized rows (`scale * q + bias`), in `f64`.
    #[must_use]
    pub fn dequantize(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.rows * HEAD_DIM);
        for (words, &sbw) in self.q.as_chunks::<8>().0.iter().zip(&self.sb) {
            let s = f64::from(bf16_to_f32((sbw & 0xffff) as u16));
            let b = f64::from(bf16_to_f32((sbw >> 16) as u16));
            for w in words {
                for j in 0..8 {
                    out.push(s * f64::from((w >> (4 * j)) & 15) + b);
                }
            }
        }
        out
    }

    /// Rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The nibble words.
    #[must_use]
    pub fn words(&self) -> &[u32] {
        &self.q
    }

    /// The scale words.
    #[must_use]
    pub fn scale_words(&self) -> &[u32] {
        &self.sb
    }
}

/// A q4 K and V cache in device memory: `kv_heads * capacity` rows of 128
/// each, position `p` of KV head `h` at row `h * capacity + p % capacity`.
#[derive(Debug)]
pub struct Q4KvCache {
    kv_heads: u32,
    capacity: u32,
    k_q: DeviceSlice<u32>,
    k_sb: DeviceSlice<u32>,
    v_q: DeviceSlice<u32>,
    v_sb: DeviceSlice<u32>,
}

impl Q4KvCache {
    /// The device words: K nibbles, K scale words, V nibbles, V scale words.
    pub(super) const fn words(&self) -> [&DeviceSlice<u32>; 4] {
        [&self.k_q, &self.k_sb, &self.v_q, &self.v_sb]
    }

    /// An all-zero cache.
    ///
    /// # Errors
    ///
    /// `Shape` for zero heads or capacity; `Size`; as
    /// [`DeviceSlice::zeroed`].
    pub fn zeroed(ctx: &Context, kv_heads: usize, capacity: usize) -> Result<Q4KvCache, Refusal> {
        if kv_heads == 0 || capacity == 0 {
            return Err(shape("q4 KV cache", "zero heads or capacity"));
        }
        let rows = kv_heads.checked_mul(capacity).ok_or(Refusal::Size)?;
        let words = rows.checked_mul(Q4_KV_WORDS).ok_or(Refusal::Size)?;
        u32_of(rows)?;
        Ok(Q4KvCache {
            kv_heads: u32_of(kv_heads)?,
            capacity: u32_of(capacity)?,
            k_q: DeviceSlice::zeroed(ctx, words)?,
            k_sb: DeviceSlice::zeroed(ctx, rows * 2)?,
            v_q: DeviceSlice::zeroed(ctx, words)?,
            v_sb: DeviceSlice::zeroed(ctx, rows * 2)?,
        })
    }

    /// KV heads.
    #[must_use]
    pub const fn kv_heads(&self) -> u32 {
        self.kv_heads
    }

    /// Positions held per KV head.
    #[must_use]
    pub const fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Device bytes (72 a head and position, for K and for V).
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        [&self.k_q, &self.k_sb, &self.v_q, &self.v_sb]
            .iter()
            .map(|s| s.buffer().bytes())
            .sum()
    }

    /// The K and V caches, read back after everything queued on `stream`.
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::read_on`].
    pub fn download(&self, stream: &Stream) -> Result<(Q4HostRows, Q4HostRows), Refusal> {
        let rows = usize::try_from(self.kv_heads)
            .ok()
            .and_then(|h| h.checked_mul(usize::try_from(self.capacity).ok()?))
            .ok_or(Refusal::Size)?;
        Ok((
            Q4HostRows::new(rows, self.k_q.read_on(stream)?, self.k_sb.read_on(stream)?)?,
            Q4HostRows::new(rows, self.v_q.read_on(stream)?, self.v_sb.read_on(stream)?)?,
        ))
    }
}

/// The decode cursor: the device pair `[pos, seq_len]` every cursor kernel
/// reads.
#[derive(Debug)]
pub struct DecodeCursor {
    words: DeviceSlice<u32>,
}

impl DecodeCursor {
    /// A cursor at position 0.
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::upload`].
    pub fn new(ctx: &Context) -> Result<DecodeCursor, Refusal> {
        Ok(DecodeCursor {
            words: DeviceSlice::upload(ctx, &[0, 1])?,
        })
    }

    /// Write `[pos, pos + 1]` (8 bytes, landed before this returns).
    ///
    /// # Errors
    ///
    /// `Size` for a position past `u32 - 1`; as [`DeviceSlice::write`].
    pub fn set(&self, pos: usize) -> Result<(), Refusal> {
        let p = u32_of(pos)?;
        self.words
            .write(&[p, p.checked_add(1).ok_or(Refusal::Size)?])
    }

    /// The device words (`[pos, seq_len]`).
    #[must_use]
    pub const fn words(&self) -> &DeviceSlice<u32> {
        &self.words
    }
}

/// The global layers' log scaling for every position below `positions`
/// ([`log_scale_tau`], `f64` rounded once), in device memory.
#[derive(Debug)]
pub struct TauTable {
    taus: DeviceSlice<f32>,
}

impl TauTable {
    /// Upload the table.
    ///
    /// # Errors
    ///
    /// `Shape` for no positions; `Size` past `u32`; as
    /// [`DeviceSlice::upload`].
    pub fn new(
        ctx: &Context,
        alpha: f32,
        floor: f32,
        positions: usize,
    ) -> Result<TauTable, Refusal> {
        if positions == 0 {
            return Err(shape("tau table", "no positions"));
        }
        u32_of(positions)?;
        let taus: Vec<f32> = (0..positions)
            .map(|p| log_scale_tau(alpha, floor, p))
            .collect();
        Ok(TauTable {
            taus: DeviceSlice::upload(ctx, &taus)?,
        })
    }

    /// Positions held.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.taus.len()
    }

    /// Never empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// The device table.
    #[must_use]
    pub(super) const fn values(&self) -> &DeviceSlice<f32> {
        &self.taus
    }
}

/// A cursor attention launch's fixed shape (its `seq_len` is the cursor's).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CursorAttention {
    /// Query heads.
    pub heads: usize,
    /// KV heads.
    pub kv_heads: usize,
    /// Positions the cache holds per KV head.
    pub capacity: usize,
    /// Relative table distances.
    pub distances: usize,
    /// The score scale (`1 / sqrt(128)`).
    pub scale: f32,
    /// The sliding window (0: global).
    pub window: usize,
}

/// The KV cache an attention or append reads.
#[derive(Clone, Copy, Debug)]
pub enum KvRef<'a> {
    /// Phase 3's `q8_0` cache.
    Q8(&'a Q8KvCache),
    /// The q4 cache.
    Q4(&'a Q4KvCache),
}

impl KvRef<'_> {
    /// `(kv_heads, capacity)`.
    pub(super) const fn dims(&self) -> (u32, u32) {
        match self {
            KvRef::Q8(c) => (c.kv_heads, c.capacity),
            KvRef::Q4(c) => (c.kv_heads, c.capacity),
        }
    }
}

/// The loaded Phase 5 module and its ten kernels, launched on a stream
/// (capturable into a graph).
#[derive(Debug)]
pub struct Inkling2P5Kernels {
    module: Module,
    moe3: Function,
    moe2: Function,
    kv4: Function,
    sk4: Function,
    kv8c: Function,
    kv4c: Function,
    relc: Function,
    sk8c: Function,
    sk4c: Function,
    tau: Function,
}

impl Inkling2P5Kernels {
    /// Check [`INKLING2_P5_PTX`]'s entries against [`P5_ENTRIES`], JIT-load
    /// it in `ctx`, and resolve the ten entries.
    ///
    /// # Errors
    ///
    /// `Shape` for a text whose entries differ from the table; as
    /// [`Context::load_approved`] and [`Module::function_typed`].
    pub fn load(ctx: &Context) -> Result<Inkling2P5Kernels, Refusal> {
        let declared = parse_entries(INKLING2_P5_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = P5_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("ptx", "the .entry lists differ from P5_ENTRIES"));
        }
        let module = ctx.load_approved(&INKLING2_P5_PTX)?;
        let f = |i: usize| -> Result<Function, Refusal> {
            let e = P5_ENTRIES.get(i).ok_or(Refusal::Size)?;
            module.function_typed(e.name, e.params.to_vec())
        };
        Ok(Inkling2P5Kernels {
            moe3: f(0)?,
            moe2: f(1)?,
            kv4: f(2)?,
            sk4: f(3)?,
            kv8c: f(4)?,
            kv4c: f(5)?,
            relc: f(6)?,
            sk8c: f(7)?,
            sk4c: f(8)?,
            tau: f(9)?,
            module,
        })
    }

    /// The loaded module.
    #[must_use]
    pub const fn module(&self) -> &Module {
        &self.module
    }

    /// The ten functions, in [`P5_ENTRIES`] order.
    #[must_use]
    pub fn functions(&self) -> [&Function; 10] {
        [
            &self.moe3, &self.moe2, &self.kv4, &self.sk4, &self.kv8c, &self.kv4c, &self.relc,
            &self.sk8c, &self.sk4c, &self.tau,
        ]
    }

    /// The routed experts' projection over a low-bit bank: for each route
    /// `s < indices.len()`, row `r` of `bank[indices[s]] x[s]` (`x[s]` the one
    /// shared input, or with `per_route` the route's own row of `x`), written
    /// as `out` says. One launch for every route.
    ///
    /// # Errors
    ///
    /// `Shape` for operands of other lengths, more than 65,535 routes, a
    /// split outside `1..rows`, or an output aliasing `x` or another output;
    /// otherwise as a launch.
    pub fn moe_lowbit_gemv(
        &self,
        stream: &Stream,
        bank: &LowBitBank,
        indices: &DeviceSlice<u32>,
        x: &DeviceSlice<f32>,
        out: LowBitOut<'_>,
        per_route: bool,
    ) -> Result<(), Refusal> {
        let k = "moe_lowbit_gemv";
        let routes = indices.len();
        if routes == 0 || routes > MAX_ROUTES {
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
        let (y, y2, split) = match out {
            LowBitOut::Whole(y) => {
                exact_len(k, "y", routes.checked_mul(rows), y.len())?;
                (y, y, rows)
            }
            LowBitOut::Split {
                first,
                second,
                split,
            } => {
                if split == 0 || split >= rows {
                    return Err(shape(k, format!("split {split} of {rows} rows")));
                }
                exact_len(k, "first", routes.checked_mul(split), first.len())?;
                exact_len(k, "second", routes.checked_mul(rows - split), second.len())?;
                if first.is_same(second) {
                    return Err(shape(k, "the two outputs alias"));
                }
                (first, second, split)
            }
        };
        if x.is_same(y) || x.is_same(y2) {
            return Err(shape(k, "an output aliases x"));
        }
        let args = [
            bank.qw.arg(),
            bank.sb.arg(),
            indices.arg(),
            x.arg(),
            y.arg(),
            y2.arg(),
            Arg::U32(bank.experts),
            Arg::U32(bank.rows),
            Arg::U32(bank.k),
            Arg::U32(u32_of(routes)?),
            Arg::U32(if per_route { bank.k } else { 0 }),
            Arg::U32(u32_of(split)?),
        ];
        let dims = LaunchDims {
            grid: [
                bank.rows.div_ceil(LOWBIT_ROWS_PER_BLOCK),
                u32_of(routes)?,
                1,
            ],
            block: [BLOCK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        let f = match bank.bits {
            LowBits::Q3 => &self.moe3,
            LowBits::Q2 => &self.moe2,
        };
        f.launch_dims(Some(stream), dims, &args)
    }

    fn kv_rows(
        k: &'static str,
        cache: KvRef<'_>,
        k_new: &DeviceSlice<f32>,
        v_new: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let width = usize::try_from(cache.dims().0)
            .ok()
            .and_then(|h| h.checked_mul(HEAD_DIM));
        exact_len(k, "k_new", width, k_new.len())?;
        exact_len(k, "v_new", width, v_new.len())
    }

    /// Quantize one token's `k_new` and `v_new` (`[kv_heads, 128]` each) into
    /// the q4 `cache` at position `pos`.
    ///
    /// # Errors
    ///
    /// `Shape` for rows of the wrong length; otherwise as a launch.
    pub fn kv_append_q4(
        &self,
        stream: &Stream,
        k_new: &DeviceSlice<f32>,
        v_new: &DeviceSlice<f32>,
        cache: &Q4KvCache,
        pos: u32,
    ) -> Result<(), Refusal> {
        Self::kv_rows("kv_append_q4", KvRef::Q4(cache), k_new, v_new)?;
        let args = [
            k_new.arg(),
            v_new.arg(),
            cache.k_q.arg(),
            cache.k_sb.arg(),
            cache.v_q.arg(),
            cache.v_sb.arg(),
            Arg::U32(cache.kv_heads),
            Arg::U32(cache.capacity),
            Arg::U32(pos),
        ];
        let dims = LaunchDims {
            grid: [cache.kv_heads, 2, 1],
            block: [KV_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.kv4.launch_dims(Some(stream), dims, &args)
    }

    /// Append one token's K and V rows into `cache` (`q8_0` or q4) at the
    /// cursor's position.
    ///
    /// # Errors
    ///
    /// `Shape` for rows of the wrong length; otherwise as a launch.
    pub fn kv_append_cursor(
        &self,
        stream: &Stream,
        k_new: &DeviceSlice<f32>,
        v_new: &DeviceSlice<f32>,
        cache: KvRef<'_>,
        cursor: &DecodeCursor,
    ) -> Result<(), Refusal> {
        Self::kv_rows("kv_append_cursor", cache, k_new, v_new)?;
        let (heads, capacity) = cache.dims();
        let dims = LaunchDims {
            grid: [heads, 2, 1],
            block: [KV_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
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
                    Arg::U32(heads),
                    Arg::U32(capacity),
                    cursor.words.arg(),
                ];
                self.kv8c.launch_dims(Some(stream), dims, &args)
            }
            KvRef::Q4(c) => {
                let args = [
                    k_new.arg(),
                    v_new.arg(),
                    c.k_q.arg(),
                    c.k_sb.arg(),
                    c.v_q.arg(),
                    c.v_sb.arg(),
                    Arg::U32(heads),
                    Arg::U32(capacity),
                    cursor.words.arg(),
                ];
                self.kv4c.launch_dims(Some(stream), dims, &args)
            }
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the operation's own operands, each checked"
    )]
    fn check_attention(
        k: &'static str,
        q: &DeviceSlice<f32>,
        rel: &DeviceSlice<f32>,
        sink: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        scratch: &SplitKScratch,
        (heads, kv_heads, capacity, distances): (usize, usize, usize, usize),
        cache: KvRef<'_>,
    ) -> Result<(), Refusal> {
        exact_len(k, "q", heads.checked_mul(HEAD_DIM), q.len())?;
        exact_len(k, "out", heads.checked_mul(HEAD_DIM), out.len())?;
        exact_len(k, "rel", heads.checked_mul(distances), rel.len())?;
        exact_len(k, "sink", Some(heads), sink.len())?;
        let (ch, cc) = cache.dims();
        exact_len(k, "KV heads", usize::try_from(ch).ok(), kv_heads)?;
        exact_len(k, "capacity", usize::try_from(cc).ok(), capacity)?;
        exact_len(
            k,
            "scratch heads",
            usize::try_from(scratch.heads()).ok(),
            heads,
        )?;
        if kv_heads == 0 || !heads.is_multiple_of(kv_heads) || distances == 0 {
            return Err(shape(k, "heads, KV heads or distances"));
        }
        if out.is_same(q) || out.is_same(rel) || out.is_same(sink) {
            return Err(shape(k, "out aliases an input"));
        }
        Ok(())
    }

    /// Split-K decode attention for one token over the q4 `cache`, as Phase
    /// 3's [`Inkling2P3Kernels::rel_attn_decode_splitk`] does over `q8_0`:
    /// this module's stage one, then Phase 3's merge.
    ///
    /// # Errors
    ///
    /// As Phase 3's: operands of the wrong lengths, heads not a multiple of
    /// the KV heads, a `seq_len` of 0, more attended positions than the
    /// capacity, or `out` aliasing an input; otherwise as a launch.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation's own operands, each checked"
    )]
    pub fn rel_attn_decode_q4_splitk(
        &self,
        stream: &Stream,
        k3: &Inkling2P3Kernels,
        q: &DeviceSlice<f32>,
        cache: &Q4KvCache,
        rel: &DeviceSlice<f32>,
        sink: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        scratch: &SplitKScratch,
        s: AttentionShape,
        window: usize,
    ) -> Result<(), Refusal> {
        let k = "rel_attn_decode_q4_splitk";
        Self::check_attention(
            k,
            q,
            rel,
            sink,
            out,
            scratch,
            (s.heads, s.kv_heads, s.capacity, s.distances),
            KvRef::Q4(cache),
        )?;
        let attended = if window == 0 || s.seq_len <= window {
            s.seq_len
        } else {
            window
        };
        if s.seq_len == 0 || attended > s.capacity {
            return Err(shape(k, "length or window"));
        }
        let heads = u32_of(s.heads)?;
        let (m, l, acc) = scratch.parts();
        let args = [
            q.arg(),
            cache.k_q.arg(),
            cache.k_sb.arg(),
            cache.v_q.arg(),
            cache.v_sb.arg(),
            rel.arg(),
            m.arg(),
            l.arg(),
            acc.arg(),
            Arg::U32(heads),
            Arg::U32(u32_of(s.heads / s.kv_heads)?),
            Arg::U32(u32_of(s.seq_len)?),
            Arg::U32(cache.capacity),
            Arg::U32(u32_of(s.distances)?),
            Arg::U32(u32_of(window)?),
            Arg::U32(scratch.splits()),
            Arg::F32(s.scale),
        ];
        let dims = LaunchDims {
            grid: [heads, scratch.splits(), 1],
            block: [BLOCK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
        self.sk4.launch_dims(Some(stream), dims, &args)?;
        k3.splitk_merge(stream, scratch, sink, out)
    }

    /// Split-K decode attention for one token at the cursor's `seq_len`, over
    /// a `q8_0` or q4 cache: this module's cursor stage one, then Phase 3's
    /// merge. The host keeps the cursor within the cache (the engine refuses
    /// a step past a global cache's capacity).
    ///
    /// # Errors
    ///
    /// `Shape` for operands of the wrong lengths, heads not a multiple of the
    /// KV heads, a window past the capacity, or `out` aliasing an input;
    /// otherwise as a launch.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation's own operands, each checked"
    )]
    pub fn rel_attn_decode_splitk_cursor(
        &self,
        stream: &Stream,
        k3: &Inkling2P3Kernels,
        q: &DeviceSlice<f32>,
        cache: KvRef<'_>,
        rel: &DeviceSlice<f32>,
        sink: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        scratch: &SplitKScratch,
        s: CursorAttention,
        cursor: &DecodeCursor,
    ) -> Result<(), Refusal> {
        self.rel_attn_splitk_cursor_stage_one(
            stream, q, cache, rel, sink, out, scratch, s, cursor,
        )?;
        k3.splitk_merge(stream, scratch, sink, out)
    }

    /// [`Inkling2P5Kernels::rel_attn_decode_splitk_cursor`]'s stage one
    /// alone (its checks, then the split-K launch into `scratch`), for a
    /// stage two of another module.
    ///
    /// # Errors
    ///
    /// As [`Inkling2P5Kernels::rel_attn_decode_splitk_cursor`].
    #[allow(
        clippy::too_many_arguments,
        reason = "the stage-one twin of the full launch's argument list"
    )]
    pub fn rel_attn_splitk_cursor_stage_one(
        &self,
        stream: &Stream,
        q: &DeviceSlice<f32>,
        cache: KvRef<'_>,
        rel: &DeviceSlice<f32>,
        sink: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        scratch: &SplitKScratch,
        s: CursorAttention,
        cursor: &DecodeCursor,
    ) -> Result<(), Refusal> {
        let k = "rel_attn_splitk_cursor_stage_one";
        Self::check_attention(
            k,
            q,
            rel,
            sink,
            out,
            scratch,
            (s.heads, s.kv_heads, s.capacity, s.distances),
            cache,
        )?;
        if s.window > s.capacity {
            return Err(shape(k, "a window past the capacity"));
        }
        let heads = u32_of(s.heads)?;
        let group = Arg::U32(u32_of(s.heads / s.kv_heads)?);
        let (m, l, acc) = scratch.parts();
        let tail = [
            group,
            Arg::U32(u32_of(s.capacity)?),
            Arg::U32(u32_of(s.distances)?),
            Arg::U32(u32_of(s.window)?),
            Arg::U32(scratch.splits()),
            Arg::F32(s.scale),
        ];
        let dims = LaunchDims {
            grid: [heads, scratch.splits(), 1],
            block: [BLOCK_THREADS, 1, 1],
            shared_mem_bytes: 0,
        };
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
                    m.arg(),
                    l.arg(),
                    acc.arg(),
                    cursor.words.arg(),
                    Arg::U32(heads),
                ];
                args.extend(tail);
                self.sk8c.launch_dims(Some(stream), dims, &args)
            }
            KvRef::Q4(c) => {
                let mut args = vec![
                    q.arg(),
                    c.k_q.arg(),
                    c.k_sb.arg(),
                    c.v_q.arg(),
                    c.v_sb.arg(),
                    rel.arg(),
                    m.arg(),
                    l.arg(),
                    acc.arg(),
                    cursor.words.arg(),
                    Arg::U32(heads),
                ];
                args.extend(tail);
                self.sk4c.launch_dims(Some(stream), dims, &args)
            }
        }
    }

    /// Phase 4's relative position table ([`super::Inkling2P4Kernels::rel_clip_table`])
    /// with tau read from `taus` at the cursor's position (`t.tau` is not
    /// used and must be 1).
    ///
    /// # Errors
    ///
    /// `Shape` as Phase 4's, or a `t.tau` other than 1; otherwise as a
    /// launch.
    pub fn rel_clip_table_cursor(
        &self,
        stream: &Stream,
        t: RelTable<'_>,
        taus: &TauTable,
        cursor: &DecodeCursor,
        out: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let k = "rel_clip_table_cursor";
        if t.heads == 0 || t.d_rel == 0 || t.range == 0 {
            return Err(shape(k, "zero heads, d_rel or range"));
        }
        if !(t.clip.is_finite() && t.clip >= 0.0) || t.tau.to_bits() != 1.0_f32.to_bits() {
            return Err(shape(k, "clip finite and >= 0, tau 1 (the table's)"));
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
            taus.taus.arg(),
            Arg::U32(u32_of(taus.len())?),
            cursor.words.arg(),
        ];
        self.relc.launch_dims(
            Some(stream),
            LaunchDims::linear(u32_of(t.heads)?, BLOCK_THREADS),
            &args,
        )
    }

    /// `x *= taus[cursor pos]` in place.
    ///
    /// # Errors
    ///
    /// `Size` past `u32`; otherwise as a launch.
    pub fn tau_scale_cursor(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        taus: &TauTable,
        cursor: &DecodeCursor,
    ) -> Result<(), Refusal> {
        let n = u32_of(x.len())?;
        let args = [
            x.arg(),
            Arg::U32(n),
            taus.taus.arg(),
            Arg::U32(u32_of(taus.len())?),
            cursor.words.arg(),
        ];
        self.tau.launch_dims(
            Some(stream),
            LaunchDims::linear(n.div_ceil(BLOCK_THREADS), BLOCK_THREADS),
            &args,
        )
    }
}
