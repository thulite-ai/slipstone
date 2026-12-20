//! Unified safe-Rust GGML quantization decoders for `Qwen4-35B-A3B` (`qwen4exp`)
//! and `Thulite 35B-A3B` (`TQ1_0` ternary MoE + `Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/
//! `Q8_0`/`IQ4_NL`/`IQ4_XS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`/`BF16`/`F16`/`F32`).
//!
//! Zero external crates, pure safe Rust, bit-exact against GGML's
//! CPU reference decoders.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::chunks_exact_to_as_chunks,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    reason = "GGML block geometry is validated at entry before decoding fixed-size blocks"
)]

use crate::Refusal;
use crate::gdn::ptq1::{
    Q2_K_BLOCK_BYTES, Q3_K_BLOCK_BYTES, QK_K, TQ1_0_BLOCK_BYTES, dequantize_block_q2_k,
    dequantize_block_q3_k, dequantize_block_tq1_0, f16_to_f32,
};
use crate::inkling2::shape;
use crate::inkling2::weights::GgmlType;
use crate::nanbeige::quant::{
    GGML_Q4_K_BLOCK_BYTES, GGML_Q5_K_BLOCK_BYTES, GGML_Q6_K_BLOCK_BYTES, GGML_Q8_0_BLOCK_BYTES,
    QK8_0, bf16_to_f32, dequant_block_q4_k, dequant_block_q5_k, dequant_block_q6_k,
    dequant_block_q8_0,
};

use super::iq_tables::{
    IQ2S_GRID, IQ2XS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL,
};

/// Block width for `IQ4_NL` (`32` weights).
pub const QK4_NL: usize = 32;

/// Encoded byte length of one GGML `IQ4_NL` block (`32` weights).
pub const IQ4_NL_BLOCK_BYTES: usize = 18;

/// Encoded byte length of one GGML `IQ4_XS` super-block (`256` weights).
pub const IQ4_XS_BLOCK_BYTES: usize = 136;

/// Encoded byte length of one GGML `IQ2_XS` super-block (`256` weights).
pub const IQ2_XS_BLOCK_BYTES: usize = 74;

/// Encoded byte length of one GGML `IQ2_S` super-block (`256` weights).
pub const IQ2_S_BLOCK_BYTES: usize = 82;

/// Encoded byte length of one GGML `IQ3_XXS` super-block (`256` weights).
pub const IQ3_XXS_BLOCK_BYTES: usize = 98;

/// Encoded byte length of one GGML `IQ3_S` super-block (`256` weights).
pub const IQ3_S_BLOCK_BYTES: usize = 110;

fn bad(detail: impl Into<String>) -> Refusal {
    shape("qwen4 quant", detail)
}

/// Every GGML quantization format supported natively by Slipstone's `qwen4` engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Qwen4QuantKind {
    /// IEEE-754 binary32 (`4 B/weight`).
    F32,
    /// IEEE-754 binary16 (`2 B/weight`).
    F16,
    /// Brain floating-point 16 (`2 B/weight`).
    Bf16,
    /// GGML `Q8_0` (`34 B / 32`).
    Q8_0,
    /// GGML `Q2_K` (`84 B / 256`).
    Q2K,
    /// GGML `Q3_K` (`110 B / 256`).
    Q3K,
    /// GGML `Q4_K` (`144 B / 256`).
    Q4K,
    /// GGML `Q5_K` (`176 B / 256`).
    Q5K,
    /// GGML `Q6_K` (`210 B / 256`).
    Q6K,
    /// GGML ternary `TQ1_0` (`54 B / 256`, `1.6875 bpw`).
    Tq1_0,
    /// GGML `IQ4_NL` (`18 B / 32`).
    Iq4Nl,
    /// GGML `IQ4_XS` (`136 B / 256`).
    Iq4Xs,
    /// GGML `IQ2_XS` (`74 B / 256`).
    Iq2Xs,
    /// GGML `IQ2_S` (`82 B / 256`).
    Iq2S,
    /// GGML `IQ3_XXS` (`98 B / 256`).
    Iq3Xxs,
    /// GGML `IQ3_S` (`110 B / 256`).
    Iq3S,
}

impl Qwen4QuantKind {
    /// Map a parsed [`GgmlType`] to [`Qwen4QuantKind`].
    #[must_use]
    pub const fn from_ggml(t: GgmlType) -> Option<Self> {
        match t {
            GgmlType::F32 => Some(Self::F32),
            GgmlType::F16 => Some(Self::F16),
            GgmlType::BF16 => Some(Self::Bf16),
            GgmlType::Q8_0 => Some(Self::Q8_0),
            GgmlType::Q2_K => Some(Self::Q2K),
            GgmlType::Q3_K => Some(Self::Q3K),
            GgmlType::Q4_K => Some(Self::Q4K),
            GgmlType::Q5_K => Some(Self::Q5K),
            GgmlType::Q6_K => Some(Self::Q6K),
            GgmlType::TQ1_0 => Some(Self::Tq1_0),
            GgmlType::IQ4_NL => Some(Self::Iq4Nl),
            GgmlType::IQ4_XS => Some(Self::Iq4Xs),
            GgmlType::IQ2_XS => Some(Self::Iq2Xs),
            GgmlType::IQ2_S => Some(Self::Iq2S),
            GgmlType::IQ3_XXS => Some(Self::Iq3Xxs),
            GgmlType::IQ3_S => Some(Self::Iq3S),
            _ => None,
        }
    }

    /// Elements per encoded block.
    #[must_use]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q8_0 => QK8_0,
            Self::Iq4Nl => QK4_NL,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Tq1_0
            | Self::Iq4Xs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq3Xxs
            | Self::Iq3S => QK_K,
        }
    }

    /// Encoded byte length of one block.
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q8_0 => GGML_Q8_0_BLOCK_BYTES,
            Self::Q2K => Q2_K_BLOCK_BYTES,
            Self::Q3K => Q3_K_BLOCK_BYTES,
            Self::Q4K => GGML_Q4_K_BLOCK_BYTES,
            Self::Q5K => GGML_Q5_K_BLOCK_BYTES,
            Self::Q6K => GGML_Q6_K_BLOCK_BYTES,
            Self::Tq1_0 => TQ1_0_BLOCK_BYTES,
            Self::Iq4Nl => IQ4_NL_BLOCK_BYTES,
            Self::Iq4Xs => IQ4_XS_BLOCK_BYTES,
            Self::Iq2Xs => IQ2_XS_BLOCK_BYTES,
            Self::Iq2S => IQ2_S_BLOCK_BYTES,
            Self::Iq3Xxs => IQ3_XXS_BLOCK_BYTES,
            Self::Iq3S => IQ3_S_BLOCK_BYTES,
        }
    }

    /// Checked byte length of one row of `cols` elements.
    #[must_use]
    pub const fn row_bytes(self, cols: usize) -> Option<usize> {
        let be = self.block_elems();
        if !cols.is_multiple_of(be) {
            return None;
        }
        (cols / be).checked_mul(self.block_bytes())
    }
}

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

/// Dequantize one GGML `IQ4_NL` block (`18` bytes -> `32` `f32` values).
pub fn dequant_block_iq4_nl(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= IQ4_NL_BLOCK_BYTES && out.len() >= QK4_NL);
    let d = f16_at(b, 0);
    let qs = &b[2..18];
    for j in 0..16 {
        let q = qs[j];
        out[j] = d * f32::from(KVALUES_IQ4NL[usize::from(q & 0x0F)]);
        out[j + 16] = d * f32::from(KVALUES_IQ4NL[usize::from(q >> 4)]);
    }
}

/// Dequantize one GGML `IQ4_XS` super-block (`136` bytes -> `256` `f32` values).
pub fn dequant_block_iq4_xs(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= IQ4_XS_BLOCK_BYTES && out.len() >= QK_K);
    let d = f16_at(b, 0);
    let scales_h = u16::from_le_bytes([b[2], b[3]]);
    let scales_l = &b[4..8];
    let qs = &b[8..136];
    for ib in 0..8 {
        let lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
        let hi = ((scales_h >> (2 * ib)) & 0x03) as u8;
        let ls = i32::from(lo | (hi << 4)) - 32;
        let dl = d * (ls as f32);
        let qsub = &qs[ib * 16..(ib + 1) * 16];
        let osub = &mut out[ib * 32..(ib + 1) * 32];
        for j in 0..16 {
            let q = qsub[j];
            osub[j] = dl * f32::from(KVALUES_IQ4NL[usize::from(q & 0x0F)]);
            osub[j + 16] = dl * f32::from(KVALUES_IQ4NL[usize::from(q >> 4)]);
        }
    }
}

/// Dequantize one GGML `IQ2_XS` super-block (`74` bytes -> `256` `f32` values).
pub fn dequant_block_iq2_xs(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= IQ2_XS_BLOCK_BYTES && out.len() >= QK_K);
    let d = f16_at(b, 0);
    let qs = &b[2..66];
    let scales = &b[66..74];
    for ib32 in 0..8 {
        let sc = scales[ib32];
        let db = [
            d * (0.5 + f32::from(sc & 0x0F)) * 0.25,
            d * (0.5 + f32::from(sc >> 4)) * 0.25,
        ];
        for l in 0..4 {
            let qi = 2 * (4 * ib32 + l);
            let q16 = u16::from_le_bytes([qs[qi], qs[qi + 1]]);
            let grid = IQ2XS_GRID[usize::from(q16 & 511)].to_le_bytes();
            let signs = KSIGNS_IQ2XS[usize::from(q16 >> 9)];
            let dl = db[l / 2];
            let base = ib32 * 32 + l * 8;
            for j in 0..8 {
                let s = if (signs & (1_u8 << j)) != 0 {
                    -1.0
                } else {
                    1.0
                };
                out[base + j] = dl * f32::from(grid[j]) * s;
            }
        }
    }
}

/// Dequantize one GGML `IQ2_S` super-block (`82` bytes -> `256` `f32` values).
pub fn dequant_block_iq2_s(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= IQ2_S_BLOCK_BYTES && out.len() >= QK_K);
    let d = f16_at(b, 0);
    let qs_all = &b[2..34];
    let signs_all = &b[34..66];
    let qh = &b[66..74];
    let scales = &b[74..82];
    for ib32 in 0..8 {
        let sc = scales[ib32];
        let db = [
            d * (0.5 + f32::from(sc & 0x0F)) * 0.25,
            d * (0.5 + f32::from(sc >> 4)) * 0.25,
        ];
        let qs = &qs_all[ib32 * 4..(ib32 + 1) * 4];
        let signs = &signs_all[ib32 * 4..(ib32 + 1) * 4];
        let qhi = u16::from(qh[ib32]);
        for l in 0..4 {
            let dl = db[l / 2];
            let idx = usize::from(u16::from(qs[l]) | ((qhi << (8 - 2 * l)) & 0x300));
            let grid = IQ2S_GRID[idx].to_le_bytes();
            let sg = signs[l];
            let base = ib32 * 32 + l * 8;
            for j in 0..8 {
                let s = if (sg & (1_u8 << j)) != 0 { -1.0 } else { 1.0 };
                out[base + j] = dl * f32::from(grid[j]) * s;
            }
        }
    }
}

/// Dequantize one GGML `IQ3_XXS` super-block (`98` bytes -> `256` `f32` values).
pub fn dequant_block_iq3_xxs(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= IQ3_XXS_BLOCK_BYTES && out.len() >= QK_K);
    let d = f16_at(b, 0);
    let qs_all = &b[2..66];
    let sc_signs = &b[66..98];
    for ib32 in 0..8 {
        let aux32 = u32::from_le_bytes([
            sc_signs[4 * ib32],
            sc_signs[4 * ib32 + 1],
            sc_signs[4 * ib32 + 2],
            sc_signs[4 * ib32 + 3],
        ]);
        let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
        let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[usize::from(qs[2 * l])].to_le_bytes();
            let g2 = IQ3XXS_GRID[usize::from(qs[2 * l + 1])].to_le_bytes();
            let base = ib32 * 32 + l * 8;
            for j in 0..4 {
                let s1 = if (signs & (1_u8 << j)) != 0 {
                    -1.0
                } else {
                    1.0
                };
                let s2 = if (signs & (1_u8 << (j + 4))) != 0 {
                    -1.0
                } else {
                    1.0
                };
                out[base + j] = db * f32::from(g1[j]) * s1;
                out[base + j + 4] = db * f32::from(g2[j]) * s2;
            }
        }
    }
}

/// Dequantize one GGML `IQ3_S` super-block (`110` bytes -> `256` `f32` values).
pub fn dequant_block_iq3_s(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= IQ3_S_BLOCK_BYTES && out.len() >= QK_K);
    let d = f16_at(b, 0);
    let qs_all = &b[2..66];
    let high_bits = &b[66..74];
    let signs_all = &b[74..106];
    let scales = &b[106..110];
    for g in 0..4 {
        let sc = scales[g];
        let db1 = d * f32::from(1_u16 + 2 * u16::from(sc & 0x0F));
        let db2 = d * f32::from(1_u16 + 2 * u16::from(sc >> 4));
        for half in 0..2 {
            let ib32 = 2 * g + half;
            let db = if half == 0 { db1 } else { db2 };
            let qh = u16::from(high_bits[ib32]);
            let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
            let signs = &signs_all[ib32 * 4..(ib32 + 1) * 4];
            for l in 0..4 {
                let idx1 = usize::from(u16::from(qs[2 * l]) | ((qh << (8 - 2 * l)) & 256));
                let idx2 = usize::from(u16::from(qs[2 * l + 1]) | ((qh << (7 - 2 * l)) & 256));
                let g1 = IQ3S_GRID[idx1].to_le_bytes();
                let g2 = IQ3S_GRID[idx2].to_le_bytes();
                let sg = signs[l];
                let base = ib32 * 32 + l * 8;
                for j in 0..4 {
                    let s1 = if (sg & (1_u8 << j)) != 0 { -1.0 } else { 1.0 };
                    let s2 = if (sg & (1_u8 << (j + 4))) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    out[base + j] = db * f32::from(g1[j]) * s1;
                    out[base + j + 4] = db * f32::from(g2[j]) * s2;
                }
            }
        }
    }
}

/// Dequantize a raw encoded row of `cols` elements in format `kind` into `out[..cols]`.
///
/// # Errors
/// Returns [`Refusal::Shape`] if `raw.len()` or `out.len()` disagrees with `(kind, cols)`.
#[allow(
    clippy::too_many_lines,
    reason = "dispatches all 16 GGML quant formats"
)]
pub fn dequant_row(
    kind: Qwen4QuantKind,
    raw: &[u8],
    cols: usize,
    out: &mut [f32],
) -> Result<(), Refusal> {
    let expected = kind.row_bytes(cols).ok_or_else(|| {
        bad(format!(
            "cols {cols} not divisible by {}",
            kind.block_elems()
        ))
    })?;
    if raw.len() != expected || out.len() != cols {
        return Err(bad(format!(
            "dequant_row {kind:?}: raw={} (want {expected}), out={} (want {cols})",
            raw.len(),
            out.len()
        )));
    }
    match kind {
        Qwen4QuantKind::F32 => {
            for (i, c) in raw.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        Qwen4QuantKind::F16 => {
            for (i, c) in raw.chunks_exact(2).enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        Qwen4QuantKind::Bf16 => {
            for (i, c) in raw.chunks_exact(2).enumerate() {
                out[i] = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        Qwen4QuantKind::Q8_0 => {
            for (i, blk) in raw.chunks_exact(GGML_Q8_0_BLOCK_BYTES).enumerate() {
                dequant_block_q8_0(blk, &mut out[i * QK8_0..(i + 1) * QK8_0]);
            }
        }
        Qwen4QuantKind::Q2K => {
            for (i, blk) in raw.chunks_exact(Q2_K_BLOCK_BYTES).enumerate() {
                let arr: &[u8; Q2_K_BLOCK_BYTES] = blk
                    .try_into()
                    .map_err(|_| bad("q2_k block size mismatch"))?;
                let decoded = dequantize_block_q2_k(arr);
                out[i * QK_K..(i + 1) * QK_K].copy_from_slice(&decoded);
            }
        }
        Qwen4QuantKind::Q3K => {
            for (i, blk) in raw.chunks_exact(Q3_K_BLOCK_BYTES).enumerate() {
                let arr: &[u8; Q3_K_BLOCK_BYTES] = blk
                    .try_into()
                    .map_err(|_| bad("q3_k block size mismatch"))?;
                let decoded = dequantize_block_q3_k(arr);
                out[i * QK_K..(i + 1) * QK_K].copy_from_slice(&decoded);
            }
        }
        Qwen4QuantKind::Q4K => {
            for (i, blk) in raw.chunks_exact(GGML_Q4_K_BLOCK_BYTES).enumerate() {
                dequant_block_q4_k(blk, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        Qwen4QuantKind::Q5K => {
            for (i, blk) in raw.chunks_exact(GGML_Q5_K_BLOCK_BYTES).enumerate() {
                dequant_block_q5_k(blk, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        Qwen4QuantKind::Q6K => {
            for (i, blk) in raw.chunks_exact(GGML_Q6_K_BLOCK_BYTES).enumerate() {
                dequant_block_q6_k(blk, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        Qwen4QuantKind::Tq1_0 => {
            for (i, blk) in raw.chunks_exact(TQ1_0_BLOCK_BYTES).enumerate() {
                let arr: &[u8; TQ1_0_BLOCK_BYTES] = blk
                    .try_into()
                    .map_err(|_| bad("tq1_0 block size mismatch"))?;
                let decoded = dequantize_block_tq1_0(arr);
                out[i * QK_K..(i + 1) * QK_K].copy_from_slice(&decoded);
            }
        }
        Qwen4QuantKind::Iq4Nl => {
            for (i, blk) in raw.chunks_exact(IQ4_NL_BLOCK_BYTES).enumerate() {
                dequant_block_iq4_nl(blk, &mut out[i * QK4_NL..(i + 1) * QK4_NL]);
            }
        }
        Qwen4QuantKind::Iq4Xs => {
            for (i, blk) in raw.chunks_exact(IQ4_XS_BLOCK_BYTES).enumerate() {
                dequant_block_iq4_xs(blk, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        Qwen4QuantKind::Iq2Xs => {
            for (i, blk) in raw.chunks_exact(IQ2_XS_BLOCK_BYTES).enumerate() {
                dequant_block_iq2_xs(blk, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        Qwen4QuantKind::Iq2S => {
            for (i, blk) in raw.chunks_exact(IQ2_S_BLOCK_BYTES).enumerate() {
                dequant_block_iq2_s(blk, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        Qwen4QuantKind::Iq3Xxs => {
            for (i, blk) in raw.chunks_exact(IQ3_XXS_BLOCK_BYTES).enumerate() {
                dequant_block_iq3_xxs(blk, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        Qwen4QuantKind::Iq3S => {
            for (i, blk) in raw.chunks_exact(IQ3_S_BLOCK_BYTES).enumerate() {
                dequant_block_iq3_s(blk, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
    }
    Ok(())
}

/// Compute `y[r] = sum_c W[r, c] * x[c]` in `f64` precision for a row-major
/// quantized matrix `raw` (`rows` × `cols`).
///
/// # Errors
/// Returns [`Refusal::Shape`] on mismatched dimensions.
pub fn matvec_f32(
    kind: Qwen4QuantKind,
    raw: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), Refusal> {
    let rb = kind
        .row_bytes(cols)
        .ok_or_else(|| bad(format!("invalid cols {cols} for {kind:?}")))?;
    let want = rows.checked_mul(rb).ok_or(Refusal::Size)?;
    if raw.len() != want || x.len() != cols || out.len() != rows {
        return Err(bad(format!(
            "matvec {kind:?}: raw={} (want {want}), x={}, out={}",
            raw.len(),
            x.len(),
            out.len()
        )));
    }
    let mut row_buf = vec![0.0_f32; cols];
    for r in 0..rows {
        dequant_row(kind, &raw[r * rb..(r + 1) * rb], cols, &mut row_buf)?;
        let mut acc = 0.0_f64;
        for c in 0..cols {
            acc += f64::from(row_buf[c]) * f64::from(x[c]);
        }
        out[r] = acc as f32;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit test assertions")]
mod tests {
    use super::*;
    use crate::gdn::ptq1::f32_to_f16;

    #[test]
    fn iq4_nl_matches_spec_on_known_block() {
        let mut blk = [0_u8; IQ4_NL_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for j in 0..16 {
            blk[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        let mut out = [0.0_f32; QK4_NL];
        dequant_block_iq4_nl(&blk, &mut out);
        for j in 0..16 {
            assert_eq!(out[j], 0.5 * f32::from(KVALUES_IQ4NL[j]));
            assert_eq!(out[j + 16], 0.5 * f32::from(KVALUES_IQ4NL[15 - j]));
        }
    }

    #[test]
    fn iq_superblocks_decode_finite_and_exact_scale_zero() {
        for kind in [
            Qwen4QuantKind::Iq4Xs,
            Qwen4QuantKind::Iq2Xs,
            Qwen4QuantKind::Iq2S,
            Qwen4QuantKind::Iq3Xxs,
            Qwen4QuantKind::Iq3S,
            Qwen4QuantKind::Tq1_0,
        ] {
            let raw = vec![0_u8; kind.block_bytes()];
            let mut out = vec![1.0_f32; kind.block_elems()];
            dequant_row(kind, &raw, kind.block_elems(), &mut out).unwrap();
            assert!(out.iter().all(|&v| v == 0.0), "{kind:?} zero block nonzero");
        }
    }
}
