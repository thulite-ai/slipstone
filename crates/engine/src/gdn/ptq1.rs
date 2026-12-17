//! Ternary **`PTQ1_0`** (`1.75 bpw`, `QK = 128`, `28 B/block`), **`Q4_0`**
//! (`QK = 32`, `18 B/block`, MTP head), and normalized Sylvester **`FWHT_1024`**
//! with explicit Hadamard signs for `Ternary-Bonsai-2.5-27B` (`Qwen3.8-27B`
//! hybrid Gated DeltaNet + Full Attention + native MTP).
//!
//! 100% safe Rust (`#![forbid(unsafe_code)]`), zero external dependencies,
//! bit-exact against PrismML's `GGML_TYPE_PTQ1_0` (`143`) and `prism.hadamard.*`
//! GGUF specification.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::chunks_exact_to_as_chunks,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::manual_div_ceil,
    clippy::manual_is_multiple_of,
    clippy::manual_range_contains,
    clippy::manual_range_patterns,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::doc_markdown,
    reason = "bit-level quant/FWHT reference loops with explicit bounds checks"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::Refusal;
use crate::inkling2::shape;

/// Elements per `PTQ1_0` ternary block (`128` weights).
pub const QK_PTQ1_0: usize = 128;

/// Encoded byte length of one `PTQ1_0` block: `24` (`qs`, 5 trits/byte = 120)
/// + `2` (`qh`, 4 trits/byte = 8) + `2` (`d`, IEEE FP16 scale) = `28` bytes.
pub const PTQ1_0_BLOCK_BYTES: usize = 28;

/// Elements per `Q4_0` block (used by Bonsai 2.5's MTP draft layer `blk.64`).
pub const QK4_0: usize = 32;

/// Encoded byte length of one `Q4_0` block: `2` (`d`, FP16) + `16` (`qs`).
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// Elements per K-quant / `TQ1_0` super-block (`256` weights).
pub const QK_K: usize = 256;

/// Encoded byte length of one `TQ1_0` block: `48` (`qs`, 5 trits/byte = 240)
/// + `4` (`qh`, 4 trits/byte = 16) + `2` (`d`, IEEE FP16 scale) = `54` bytes.
pub const TQ1_0_BLOCK_BYTES: usize = 54;

/// Encoded byte length of one `Q2_K` block: `16` (`scales`) + `64` (`qs`)
/// + `2` (`d`, FP16) + `2` (`dmin`, FP16) = `84` bytes.
pub const Q2_K_BLOCK_BYTES: usize = 84;

/// Encoded byte length of one `Q3_K` block: `32` (`hmask`) + `64` (`qs`)
/// + `12` (`scales`) + `2` (`d`, FP16) = `110` bytes.
pub const Q3_K_BLOCK_BYTES: usize = 110;

/// Block size of PrismML's normalized Sylvester Walsh-Hadamard transform.
pub const FWHT_BLOCK: usize = 1024;

/// `GGML_TYPE_F32`.
pub const GGML_TYPE_F32: u32 = 0;

/// `GGML_TYPE_F16`.
pub const GGML_TYPE_F16: u32 = 1;

/// `GGML_TYPE_Q4_0`.
pub const GGML_TYPE_Q4_0: u32 = 2;

/// `GGML_TYPE_Q2_K` (`QK_K = 256`, `84 B/block`, used by Loyal 6GB `token_embd.weight`).
pub const GGML_TYPE_Q2_K: u32 = 10;

/// `GGML_TYPE_Q3_K` (`QK_K = 256`, `110 B/block`, used by Loyal 6GB `output.weight`).
pub const GGML_TYPE_Q3_K: u32 = 11;

/// `GGML_TYPE_TQ1_0` (ggml ternary `QK_K = 256`, `54 B/block`, used by Loyal 6GB trunk).
pub const GGML_TYPE_TQ1_0: u32 = 34;

/// `GGML_TYPE_PTQ1_0` (PrismML packed ternary `QK = 128`).
pub const GGML_TYPE_PTQ1_0: u32 = 143;

/// Sign-multiplication convention for `prism.hadamard.sign_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HadamardSignMode {
    /// No sign flip (`W_f = W * H`, input transform `H * x`).
    Identity,
    /// Pre-Hadamard signs (`W_f = W * D * H`, input transform `H * (D * x)`, Bonsai 2.5).
    Explicit,
    /// Post-Hadamard signs (`W_f = W * H * D`, input transform `D * (H * x)`, Loyal 6GB).
    ExplicitPost,
}

/// Quantization format of the 64-layer trunk linear projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrunkLinearFormat {
    /// PrismML `PTQ1_0` (`QK = 128`, `28 B/block`).
    Ptq1_0,
    /// Standard ggml `TQ1_0` (`QK_K = 256`, `54 B/block`).
    Tq1_0,
}

/// Quantization format of `token_embd.weight`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbedWeightFormat {
    /// `PTQ1_0` (optionally inverse-Hadamard rotated when listed in `inverse_weights`).
    Ptq1_0,
    /// Unrotated `Q2_K` (`QK_K = 256`, `84 B/block`).
    Q2K,
}

/// Quantization format of `output.weight` (LM head).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadWeightFormat {
    /// `PTQ1_0` (rotated when listed in `rotated_weights`).
    Ptq1_0,
    /// Unrotated `Q3_K` (`QK_K = 256`, `110 B/block`).
    Q3K,
}

const POW3: [u8; 5] = [1, 3, 9, 27, 81];

/// Convert IEEE-754 binary16 (`u16`) to `f32` (exact for normals/subnormals/inf/nan).
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normalized f32
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let f_exp = ((e + 127) as u32) << 23;
        let f_mant = (m & 0x03FF) << 13;
        f32::from_bits(sign | f_exp | f_mant)
    } else if exp == 31 {
        let f_mant = mant << 13;
        f32::from_bits(sign | 0x7F80_0000 | f_mant)
    } else {
        let f_exp = (exp + 112) << 23;
        let f_mant = mant << 13;
        f32::from_bits(sign | f_exp | f_mant)
    }
}

/// Convert `f32` to IEEE-754 binary16 (`u16`, round-to-nearest-even).
#[must_use]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let new_exp = exp - 112;
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = 1_u32 << (shift - 1);
        let rounded = m + half - 1 + ((m >> shift) & 1);
        return sign | (rounded >> shift) as u16;
    }
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    let rounded = mant + 0x0FFF + ((mant >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        if new_exp + 1 >= 31 {
            return sign | 0x7C00;
        }
        return sign | (((new_exp + 1) as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Decode one `PTQ1_0` ternary trit from encoded byte `b` at position `n in 0..5`.
/// Returns `-1`, `0`, or `+1`.
#[inline]
#[must_use]
pub const fn ptq1_0_trit(b: u8, n: usize) -> i8 {
    let q = b.wrapping_mul(POW3[n]);
    let xi = ((q as u16 * 3) >> 8) as i8;
    xi - 1
}

/// Quantize a single `128`-element slice into one `28`-byte `PTQ1_0` block,
/// matching PrismML's `quantize_row_ptq1_0_ref` bit-for-bit.
///
/// Stage layout for `qs[24]`:
/// - `c = 16` (`j = 0..16`): `80` elements (`x[m + n*16]` for `n in 0..5`, `m in 0..16`)
/// - `c = 8`  (`j = 16..24`): `40` elements (`x[80 + m + n*8]` for `n in 0..5`, `m in 0..8`)
/// - `qh[2]`: `8` elements (`x[120 + h + n*2]` for `n in 0..4`, `h in 0..2`)
#[must_use]
pub fn quantize_block_ptq1_0(x: &[f32; QK_PTQ1_0]) -> [u8; PTQ1_0_BLOCK_BYTES] {
    let mut amax = 0.0_f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let d_f16 = f32_to_f16(amax);
    let id = if amax > 0.0 { 1.0_f32 / amax } else { 0.0_f32 };
    let mut out = [0_u8; PTQ1_0_BLOCK_BYTES];

    // Stage 0: c = 16 (j = 0..16), 80 weights
    for m in 0..16 {
        let mut q: u16 = 0;
        for n in 0..5 {
            let xi = (x[m + n * 16] * id).round().clamp(-1.0, 1.0) as i32 + 1;
            q = q * 3 + xi as u16;
        }
        out[m] = ((u32::from(q) * 256 + 242) / 243) as u8;
    }
    // Stage 1: c = 8 (j = 16..24), 40 weights
    for m in 0..8 {
        let mut q: u16 = 0;
        for n in 0..5 {
            let xi = (x[80 + m + n * 8] * id).round().clamp(-1.0, 1.0) as i32 + 1;
            q = q * 3 + xi as u16;
        }
        out[16 + m] = ((u32::from(q) * 256 + 242) / 243) as u8;
    }
    // Tail: qh[2], 8 weights (4 trits/byte)
    for h in 0..2 {
        let mut q: u16 = 0;
        for n in 0..4 {
            let xi = (x[120 + h + n * 2] * id).round().clamp(-1.0, 1.0) as i32 + 1;
            q = q * 3 + xi as u16;
        }
        q *= 3;
        out[24 + h] = ((u32::from(q) * 256 + 242) / 243) as u8;
    }
    out[26..28].copy_from_slice(&d_f16.to_le_bytes());
    out
}

/// Dequantize a single `28`-byte `PTQ1_0` block into `128` `f32` values,
/// matching PrismML's `dequantize_row_ptq1_0` bit-for-bit.
#[must_use]
pub fn dequantize_block_ptq1_0(blk: &[u8; PTQ1_0_BLOCK_BYTES]) -> [f32; QK_PTQ1_0] {
    let d = f16_to_f32(u16::from_le_bytes([blk[26], blk[27]]));
    let mut y = [0.0_f32; QK_PTQ1_0];
    let mut pos = 0_usize;
    // Stage c = 16 -> 80 values
    for n in 0..5 {
        for m in 0..16 {
            y[pos] = f32::from(ptq1_0_trit(blk[m], n)) * d;
            pos += 1;
        }
    }
    // Stage c = 8 -> 40 values
    for n in 0..5 {
        for m in 0..8 {
            y[pos] = f32::from(ptq1_0_trit(blk[16 + m], n)) * d;
            pos += 1;
        }
    }
    // Tail qh[2] -> 8 values
    for n in 0..4 {
        for h in 0..2 {
            y[pos] = f32::from(ptq1_0_trit(blk[24 + h], n)) * d;
            pos += 1;
        }
    }
    y
}

/// Dequantize an entire `PTQ1_0` row (`k` elements, `k % 128 == 0`).
pub fn dequantize_row_ptq1_0(raw: &[u8], k: usize) -> Result<Vec<f32>, Refusal> {
    if k == 0 || k % QK_PTQ1_0 != 0 {
        return Err(shape("ptq1_0", "k must be a positive multiple of 128"));
    }
    let nb = k / QK_PTQ1_0;
    if raw.len() != nb * PTQ1_0_BLOCK_BYTES {
        return Err(shape("ptq1_0", "raw byte length mismatches k"));
    }
    let mut out = Vec::with_capacity(k);
    for b in 0..nb {
        let mut blk = [0_u8; PTQ1_0_BLOCK_BYTES];
        blk.copy_from_slice(&raw[b * PTQ1_0_BLOCK_BYTES..(b + 1) * PTQ1_0_BLOCK_BYTES]);
        out.extend_from_slice(&dequantize_block_ptq1_0(&blk));
    }
    Ok(out)
}

/// Reference `f64`-accumulated `PTQ1_0` GEMV: `y[r] = dot(W[r, ..], x[..])`.
pub fn ptq1_0_gemv_ref(
    raw_w: &[u8],
    rows: usize,
    k: usize,
    x: &[f32],
) -> Result<Vec<f32>, Refusal> {
    if k == 0 || k % QK_PTQ1_0 != 0 || x.len() != k {
        return Err(shape("ptq1_0_gemv", "invalid k or x length"));
    }
    let row_bytes = (k / QK_PTQ1_0) * PTQ1_0_BLOCK_BYTES;
    if raw_w.len() != rows * row_bytes {
        return Err(shape("ptq1_0_gemv", "weight byte length mismatch"));
    }
    let mut y = vec![0.0_f32; rows];
    for r in 0..rows {
        let row = &raw_w[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0_f64;
        let nb = k / QK_PTQ1_0;
        for b in 0..nb {
            let mut blk = [0_u8; PTQ1_0_BLOCK_BYTES];
            blk.copy_from_slice(&row[b * PTQ1_0_BLOCK_BYTES..(b + 1) * PTQ1_0_BLOCK_BYTES]);
            let d = f64::from(f16_to_f32(u16::from_le_bytes([blk[26], blk[27]])));
            let x_blk = &x[b * QK_PTQ1_0..(b + 1) * QK_PTQ1_0];
            let mut blk_sum = 0.0_f64;
            let mut pos = 0_usize;
            for n in 0..5 {
                for m in 0..16 {
                    blk_sum += f64::from(ptq1_0_trit(blk[m], n)) * f64::from(x_blk[pos]);
                    pos += 1;
                }
            }
            for n in 0..5 {
                for m in 0..8 {
                    blk_sum += f64::from(ptq1_0_trit(blk[16 + m], n)) * f64::from(x_blk[pos]);
                    pos += 1;
                }
            }
            for n in 0..4 {
                for h in 0..2 {
                    blk_sum += f64::from(ptq1_0_trit(blk[24 + h], n)) * f64::from(x_blk[pos]);
                    pos += 1;
                }
            }
            acc += blk_sum * d;
        }
        y[r] = acc as f32;
    }
    Ok(y)
}

/// Dequantize a single `18`-byte `Q4_0` block (`32` weights).
/// Low nibbles hold indices `0..16`, high nibbles hold indices `16..32` (ggml order).
#[must_use]
pub fn dequantize_block_q4_0(blk: &[u8; Q4_0_BLOCK_BYTES]) -> [f32; QK4_0] {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let mut y = [0.0_f32; QK4_0];
    for j in 0..16 {
        let byte = blk[2 + j];
        let lo = i32::from(byte & 0x0F) - 8;
        let hi = i32::from(byte >> 4) - 8;
        y[j] = (lo as f32) * d;
        y[16 + j] = (hi as f32) * d;
    }
    y
}

/// Reference `f64`-accumulated `Q4_0` GEMV (for Bonsai 2.5 MTP layer `blk.64`).
pub fn q4_0_gemv_ref(raw_w: &[u8], rows: usize, k: usize, x: &[f32]) -> Result<Vec<f32>, Refusal> {
    if k == 0 || k % QK4_0 != 0 || x.len() != k {
        return Err(shape("q4_0_gemv", "invalid k or x length"));
    }
    let row_bytes = (k / QK4_0) * Q4_0_BLOCK_BYTES;
    if raw_w.len() != rows * row_bytes {
        return Err(shape("q4_0_gemv", "weight byte length mismatch"));
    }
    let mut y = vec![0.0_f32; rows];
    for r in 0..rows {
        let row = &raw_w[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0_f64;
        let nb = k / QK4_0;
        for b in 0..nb {
            let mut blk = [0_u8; Q4_0_BLOCK_BYTES];
            blk.copy_from_slice(&row[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES]);
            let vals = dequantize_block_q4_0(&blk);
            let x_blk = &x[b * QK4_0..(b + 1) * QK4_0];
            for j in 0..QK4_0 {
                acc += f64::from(vals[j]) * f64::from(x_blk[j]);
            }
        }
        y[r] = acc as f32;
    }
    Ok(y)
}

/// Quantize a single `256`-element slice into one `54`-byte `TQ1_0` block,
/// matching ggml's `quantize_row_tq1_0_ref` bit-for-bit.
///
/// Layout:
/// - `qs[0..32]`: `160` weights (`x[m + n*32]` for `n in 0..5`, `m in 0..32`)
/// - `qs[32..48]`: `80` weights (`x[160 + m + n*16]` for `n in 0..5`, `m in 0..16`)
/// - `qh[0..4]` (`bytes[48..52]`): `16` weights (`x[240 + h + n*4]` for `n in 0..4`, `h in 0..4`)
/// - `d` (`bytes[52..54]`): IEEE FP16 max-abs scale.
#[must_use]
pub fn quantize_block_tq1_0(x: &[f32; QK_K]) -> [u8; TQ1_0_BLOCK_BYTES] {
    let mut amax = 0.0_f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let d_f16 = f32_to_f16(amax);
    let id = if amax > 0.0 { 1.0_f32 / amax } else { 0.0_f32 };
    let mut out = [0_u8; TQ1_0_BLOCK_BYTES];

    // Stage 0: qs[0..32], 160 weights (5 trits/byte)
    for m in 0..32 {
        let mut q: u16 = 0;
        for n in 0..5 {
            let xi = (x[m + n * 32] * id).round().clamp(-1.0, 1.0) as i32 + 1;
            q = q * 3 + xi as u16;
        }
        out[m] = ((u32::from(q) * 256 + 242) / 243) as u8;
    }
    // Stage 1: qs[32..48], 80 weights (5 trits/byte)
    for m in 0..16 {
        let mut q: u16 = 0;
        for n in 0..5 {
            let xi = (x[160 + m + n * 16] * id).round().clamp(-1.0, 1.0) as i32 + 1;
            q = q * 3 + xi as u16;
        }
        out[32 + m] = ((u32::from(q) * 256 + 242) / 243) as u8;
    }
    // Tail: qh[0..4], 16 weights (4 trits/byte)
    for h in 0..4 {
        let mut q: u16 = 0;
        for n in 0..4 {
            let xi = (x[240 + h + n * 4] * id).round().clamp(-1.0, 1.0) as i32 + 1;
            q = q * 3 + xi as u16;
        }
        q *= 3;
        out[48 + h] = ((u32::from(q) * 256 + 242) / 243) as u8;
    }
    out[52..54].copy_from_slice(&d_f16.to_le_bytes());
    out
}

/// Dequantize a single `54`-byte `TQ1_0` block into `256` `f32` values,
/// matching ggml's `dequantize_row_tq1_0` bit-for-bit.
#[must_use]
pub fn dequantize_block_tq1_0(blk: &[u8; TQ1_0_BLOCK_BYTES]) -> [f32; QK_K] {
    let d = f16_to_f32(u16::from_le_bytes([blk[52], blk[53]]));
    let mut y = [0.0_f32; QK_K];
    let mut pos = 0_usize;
    for n in 0..5 {
        for m in 0..32 {
            y[pos] = f32::from(ptq1_0_trit(blk[m], n)) * d;
            pos += 1;
        }
    }
    for n in 0..5 {
        for m in 0..16 {
            y[pos] = f32::from(ptq1_0_trit(blk[32 + m], n)) * d;
            pos += 1;
        }
    }
    for n in 0..4 {
        for h in 0..4 {
            y[pos] = f32::from(ptq1_0_trit(blk[48 + h], n)) * d;
            pos += 1;
        }
    }
    y
}

/// Dequantize an entire `TQ1_0` row (`k` elements, `k % 256 == 0`).
pub fn dequantize_row_tq1_0(raw: &[u8], k: usize) -> Result<Vec<f32>, Refusal> {
    if k == 0 || k % QK_K != 0 {
        return Err(shape("tq1_0", "k must be a positive multiple of 256"));
    }
    let nb = k / QK_K;
    if raw.len() != nb * TQ1_0_BLOCK_BYTES {
        return Err(shape("tq1_0", "raw byte length mismatches k"));
    }
    let mut out = Vec::with_capacity(k);
    for b in 0..nb {
        let mut blk = [0_u8; TQ1_0_BLOCK_BYTES];
        blk.copy_from_slice(&raw[b * TQ1_0_BLOCK_BYTES..(b + 1) * TQ1_0_BLOCK_BYTES]);
        out.extend_from_slice(&dequantize_block_tq1_0(&blk));
    }
    Ok(out)
}

/// Reference `f64`-accumulated `TQ1_0` GEMV: `y[r] = dot(W[r, ..], x[..])`.
pub fn tq1_0_gemv_ref(raw_w: &[u8], rows: usize, k: usize, x: &[f32]) -> Result<Vec<f32>, Refusal> {
    if k == 0 || k % QK_K != 0 || x.len() != k {
        return Err(shape("tq1_0_gemv", "invalid k or x length"));
    }
    let nb = k / QK_K;
    let row_bytes = nb * TQ1_0_BLOCK_BYTES;
    if raw_w.len() != rows * row_bytes {
        return Err(shape("tq1_0_gemv", "weight byte length mismatch"));
    }
    let mut y = vec![0.0_f32; rows];
    for r in 0..rows {
        let row = &raw_w[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0_f64;
        for b in 0..nb {
            let mut blk = [0_u8; TQ1_0_BLOCK_BYTES];
            blk.copy_from_slice(&row[b * TQ1_0_BLOCK_BYTES..(b + 1) * TQ1_0_BLOCK_BYTES]);
            let d = f64::from(f16_to_f32(u16::from_le_bytes([blk[52], blk[53]])));
            let x_blk = &x[b * QK_K..(b + 1) * QK_K];
            let mut blk_sum = 0.0_f64;
            let mut pos = 0_usize;
            for n in 0..5 {
                for m in 0..32 {
                    blk_sum += f64::from(ptq1_0_trit(blk[m], n)) * f64::from(x_blk[pos]);
                    pos += 1;
                }
            }
            for n in 0..5 {
                for m in 0..16 {
                    blk_sum += f64::from(ptq1_0_trit(blk[32 + m], n)) * f64::from(x_blk[pos]);
                    pos += 1;
                }
            }
            for n in 0..4 {
                for h in 0..4 {
                    blk_sum += f64::from(ptq1_0_trit(blk[48 + h], n)) * f64::from(x_blk[pos]);
                    pos += 1;
                }
            }
            acc += blk_sum * d;
        }
        y[r] = acc as f32;
    }
    Ok(y)
}

/// Dequantize a single `84`-byte `Q2_K` block (`256` weights), matching
/// ggml's `dequantize_row_q2_K` bit-for-bit.
#[must_use]
pub fn dequantize_block_q2_k(blk: &[u8; Q2_K_BLOCK_BYTES]) -> [f32; QK_K] {
    let scales = &blk[0..16];
    let qs = &blk[16..80];
    let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
    let min = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
    let mut y = [0.0_f32; QK_K];
    let mut out_pos = 0_usize;
    let mut is = 0_usize;
    for half in 0..2 {
        let q = &qs[half * 32..(half + 1) * 32];
        for j in 0..4 {
            let shift = j * 2;
            let sc0 = scales[is];
            is += 1;
            let dl0 = d * f32::from(sc0 & 0x0F);
            let ml0 = min * f32::from(sc0 >> 4);
            for l in 0..16 {
                y[out_pos] = dl0 * f32::from((q[l] >> shift) & 3) - ml0;
                out_pos += 1;
            }
            let sc1 = scales[is];
            is += 1;
            let dl1 = d * f32::from(sc1 & 0x0F);
            let ml1 = min * f32::from(sc1 >> 4);
            for l in 0..16 {
                y[out_pos] = dl1 * f32::from((q[l + 16] >> shift) & 3) - ml1;
                out_pos += 1;
            }
        }
    }
    y
}

/// Dequantize an entire `Q2_K` row (`k` elements, `k % 256 == 0`).
pub fn dequantize_row_q2_k(raw: &[u8], k: usize) -> Result<Vec<f32>, Refusal> {
    if k == 0 || k % QK_K != 0 {
        return Err(shape("q2_k", "k must be a positive multiple of 256"));
    }
    let nb = k / QK_K;
    if raw.len() != nb * Q2_K_BLOCK_BYTES {
        return Err(shape("q2_k", "raw byte length mismatches k"));
    }
    let mut out = Vec::with_capacity(k);
    for b in 0..nb {
        let mut blk = [0_u8; Q2_K_BLOCK_BYTES];
        blk.copy_from_slice(&raw[b * Q2_K_BLOCK_BYTES..(b + 1) * Q2_K_BLOCK_BYTES]);
        out.extend_from_slice(&dequantize_block_q2_k(&blk));
    }
    Ok(out)
}

/// Dequantize a single `110`-byte `Q3_K` block (`256` weights), matching
/// ggml's `dequantize_row_q3_K` bit-for-bit.
#[must_use]
pub fn dequantize_block_q3_k(blk: &[u8; Q3_K_BLOCK_BYTES]) -> [f32; QK_K] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;

    let hm = &blk[0..32];
    let qs = &blk[32..96];
    let raw_sc = &blk[96..108];
    let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));

    let mut aux = [
        u32::from_le_bytes([raw_sc[0], raw_sc[1], raw_sc[2], raw_sc[3]]),
        u32::from_le_bytes([raw_sc[4], raw_sc[5], raw_sc[6], raw_sc[7]]),
        u32::from_le_bytes([raw_sc[8], raw_sc[9], raw_sc[10], raw_sc[11]]),
        0_u32,
    ];
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);

    let mut scales = [0_i8; 16];
    for w in 0..4 {
        let bytes = aux[w].to_le_bytes();
        for b in 0..4 {
            scales[w * 4 + b] = bytes[b].cast_signed();
        }
    }

    let mut y = [0.0_f32; QK_K];
    let mut out_pos = 0_usize;
    let mut is = 0_usize;
    let mut m: u8 = 1;
    for half in 0..2 {
        let q = &qs[half * 32..(half + 1) * 32];
        for j in 0..4 {
            let shift = j * 2;
            let dl0 = d_all * f32::from(i16::from(scales[is]) - 32);
            is += 1;
            for l in 0..16 {
                let qv = i32::from((q[l] >> shift) & 3) - if (hm[l] & m) != 0 { 0 } else { 4 };
                y[out_pos] = dl0 * (qv as f32);
                out_pos += 1;
            }
            let dl1 = d_all * f32::from(i16::from(scales[is]) - 32);
            is += 1;
            for l in 0..16 {
                let qv =
                    i32::from((q[l + 16] >> shift) & 3) - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                y[out_pos] = dl1 * (qv as f32);
                out_pos += 1;
            }
            m = m.wrapping_shl(1);
        }
    }
    y
}

/// Reference `f64`-accumulated `Q3_K` GEMV: `y[r] = dot(W[r, ..], x[..])`.
pub fn q3_k_gemv_ref(raw_w: &[u8], rows: usize, k: usize, x: &[f32]) -> Result<Vec<f32>, Refusal> {
    if k == 0 || k % QK_K != 0 || x.len() != k {
        return Err(shape("q3_k_gemv", "invalid k or x length"));
    }
    let nb = k / QK_K;
    let row_bytes = nb * Q3_K_BLOCK_BYTES;
    if raw_w.len() != rows * row_bytes {
        return Err(shape("q3_k_gemv", "weight byte length mismatch"));
    }
    let mut y = vec![0.0_f32; rows];
    for r in 0..rows {
        let row = &raw_w[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0_f64;
        for b in 0..nb {
            let mut blk = [0_u8; Q3_K_BLOCK_BYTES];
            blk.copy_from_slice(&row[b * Q3_K_BLOCK_BYTES..(b + 1) * Q3_K_BLOCK_BYTES]);
            let vals = dequantize_block_q3_k(&blk);
            let x_blk = &x[b * QK_K..(b + 1) * QK_K];
            for j in 0..QK_K {
                acc += f64::from(vals[j]) * f64::from(x_blk[j]);
            }
        }
        y[r] = acc as f32;
    }
    Ok(y)
}

/// In-place normalized Sylvester Walsh-Hadamard transform over each `1024`-element
/// contiguous block (`scale = 1 / sqrt(1024) = 1/32`).
pub fn fwht_1024_inplace(x: &mut [f32]) -> Result<(), Refusal> {
    if x.is_empty() || x.len() % FWHT_BLOCK != 0 {
        return Err(shape(
            "fwht_1024",
            "length must be a positive multiple of 1024",
        ));
    }
    let scale = 1.0_f32 / 32.0_f32;
    for chunk in x.chunks_exact_mut(FWHT_BLOCK) {
        let mut h = 1_usize;
        while h < FWHT_BLOCK {
            let step = h * 2;
            let mut i = 0_usize;
            while i < FWHT_BLOCK {
                for j in i..i + h {
                    let a = chunk[j];
                    let b = chunk[j + h];
                    chunk[j] = a + b;
                    chunk[j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for v in chunk.iter_mut() {
            *v *= scale;
        }
    }
    Ok(())
}

/// Forward PrismML Hadamard input transform for a rotated weight matrix:
/// optional `gdn_v_grouped` permutation (`[rep, nk, hd] -> [nk, rep, hd]`),
/// then elementwise `signs` multiply, then normalized `FWHT_1024` (`Explicit` mode).
pub fn hadamard_forward(
    x: &[f32],
    signs: &[f32],
    gdn_v_perm: Option<(usize, usize, usize)>,
) -> Result<Vec<f32>, Refusal> {
    hadamard_forward_with_mode(x, signs, gdn_v_perm, HadamardSignMode::Explicit)
}

/// Forward PrismML Hadamard input transform supporting all three `prism.hadamard.sign_mode`
/// conventions:
/// - `Identity` — `FWHT_1024(perm(x))` (`signs` ignored / may be empty)
/// - `Explicit` — `FWHT_1024(D * perm(x))` (Bonsai 2.5)
/// - `ExplicitPost` — `D * FWHT_1024(perm(x))` (Loyal 6GB)
pub fn hadamard_forward_with_mode(
    x: &[f32],
    signs: &[f32],
    gdn_v_perm: Option<(usize, usize, usize)>,
    mode: HadamardSignMode,
) -> Result<Vec<f32>, Refusal> {
    if x.is_empty() || x.len() % FWHT_BLOCK != 0 {
        return Err(shape(
            "hadamard_forward",
            "x length must be a positive multiple of 1024",
        ));
    }
    if mode != HadamardSignMode::Identity && x.len() != signs.len() {
        return Err(shape("hadamard_forward", "x/signs length mismatch"));
    }
    let mut out = if let Some((hd, nk, rep)) = gdn_v_perm {
        if hd * nk * rep != x.len() {
            return Err(shape(
                "hadamard_forward",
                "gdn_v_perm dimensions mismatch x",
            ));
        }
        // Tiled [rep, nk, hd] -> grouped [nk, rep, hd] (matches ggml_permute(0, 2, 1, 3) on [hd, nk, rep])
        let mut p = vec![0.0_f32; x.len()];
        for k_idx in 0..nk {
            for r_idx in 0..rep {
                let src_off = (r_idx * nk + k_idx) * hd;
                let dst_off = (k_idx * rep + r_idx) * hd;
                p[dst_off..dst_off + hd].copy_from_slice(&x[src_off..src_off + hd]);
            }
        }
        p
    } else {
        x.to_vec()
    };
    if mode == HadamardSignMode::Explicit {
        for (v, &s) in out.iter_mut().zip(signs) {
            *v *= s;
        }
    }
    fwht_1024_inplace(&mut out)?;
    if mode == HadamardSignMode::ExplicitPost {
        for (v, &s) in out.iter_mut().zip(signs) {
            *v *= s;
        }
    }
    Ok(out)
}

/// Inverse PrismML Hadamard transform (for `token_embd.weight` rows stored in
/// the rotated basis): normalized `FWHT_1024`, then elementwise `signs` multiply.
pub fn hadamard_inverse(x: &[f32], signs: &[f32]) -> Result<Vec<f32>, Refusal> {
    if x.len() != signs.len() || x.len() % FWHT_BLOCK != 0 {
        return Err(shape(
            "hadamard_inverse",
            "x/signs length mismatch or not multiple of 1024",
        ));
    }
    let mut out = x.to_vec();
    fwht_1024_inplace(&mut out)?;
    for (v, &s) in out.iter_mut().zip(signs) {
        *v *= s;
    }
    Ok(out)
}

/// Parsed hyperparameters + Hadamard metadata for a `Ternary-Bonsai-2.5-27B` GGUF.
#[derive(Clone, Debug)]
pub struct BonsaiConfig {
    /// Total transformer blocks in the file (`64` trunk + `1` MTP = `65`).
    pub block_count: usize,
    /// Number of trunk layers (`64`).
    pub trunk_layers: usize,
    /// Number of MTP draft layers (`1`, at `blk.64`).
    pub mtp_layers: usize,
    /// Model hidden dimension (`5120`).
    pub hidden: usize,
    /// Dense SwiGLU intermediate dimension (`17408`).
    pub ffn_dim: usize,
    /// Vocabulary size (`248320`).
    pub vocab_size: usize,
    /// Maximum context length (`262144`).
    pub context_length: usize,
    /// Full-attention Q head count (`24`).
    pub num_q_heads: usize,
    /// Full-attention KV head count (`4`).
    pub num_kv_heads: usize,
    /// Full-attention head dimension (`256`).
    pub head_dim: usize,
    /// Partial RoPE dimensions (`64`).
    pub rope_dim: usize,
    /// RoPE base frequency (`10_000_000.0`).
    pub rope_freq_base: f32,
    /// Every `full_attn_interval`-th layer (`layer % 4 == 3`) is full attention;
    /// the remaining 75% are Gated DeltaNet.
    pub full_attn_interval: usize,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// GDN depthwise conv kernel width (`4`).
    pub ssm_conv_kernel: usize,
    /// GDN key/query head groups (`16`).
    pub ssm_group_count: usize,
    /// GDN state dimension per head (`128`).
    pub ssm_state_size: usize,
    /// GDN value/time-step heads (`48`).
    pub ssm_time_step_rank: usize,
    /// GDN inner value dimension (`6144 = 48 * 128`).
    pub ssm_inner_size: usize,
    /// Hadamard block size (`1024`).
    pub hadamard_block: usize,
    /// Hadamard sign-multiplication mode (`Identity`, `Explicit`, `ExplicitPost`).
    pub hadamard_sign_mode: HadamardSignMode,
    /// Whether `ssm_out.weight` uses grouped V permutation (`[3, 16, 128] -> [16, 3, 128]`).
    pub gdn_v_grouped: bool,
    /// Explicit sign vectors keyed by input width (`5120`, `6144`, `17408`).
    pub signs_by_width: BTreeMap<usize, Vec<f32>>,
    /// Tensor names whose inputs require forward Hadamard rotation.
    pub rotated_weights: BTreeSet<String>,
    /// Tensor names whose outputs require inverse Hadamard restoration (`token_embd.weight`).
    pub inverse_weights: BTreeSet<String>,
}

impl BonsaiConfig {
    /// Whether trunk layer `l` is a full-attention layer (`true`) or Gated DeltaNet (`false`).
    #[must_use]
    pub const fn is_full_attn(&self, layer: usize) -> bool {
        (layer + 1) % self.full_attn_interval == 0
    }
}

/// One GGUF tensor directory entry.
#[derive(Clone, Debug)]
pub struct GgufTensorEntry {
    /// Dimensions in GGUF order (`dims[0]` is the fastest-varying / inner dimension `K`).
    pub dims: Vec<usize>,
    /// `GGML_TYPE_*` identifier (`0 = F32`, `2 = Q4_0`, `143 = PTQ1_0`).
    pub ggml_type: u32,
    /// Byte offset relative to `data_offset`.
    pub offset: u64,
    /// Exact encoded byte length.
    pub byte_len: usize,
}

/// Parsed GGUF header + tensor directory for `Ternary-Bonsai-2.5-27B`.
#[derive(Clone, Debug)]
pub struct BonsaiGguf {
    /// Validated model hyperparameters & Hadamard sign tables.
    pub cfg: BonsaiConfig,
    /// Byte offset where tensor payloads begin (32-byte aligned).
    pub data_offset: u64,
    /// Every tensor in the GGUF keyed by name.
    pub tensors: BTreeMap<String, GgufTensorEntry>,
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, Refusal> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)
        .map_err(|_| shape("gguf", "unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, Refusal> {
    let mut b = [0_u8; 8];
    r.read_exact(&mut b)
        .map_err(|_| shape("gguf", "unexpected EOF reading u64"))?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32, Refusal> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)
        .map_err(|_| shape("gguf", "unexpected EOF reading f32"))?;
    Ok(f32::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> Result<String, Refusal> {
    let len = usize::try_from(read_u64(r)?).map_err(|_| shape("gguf", "string too large"))?;
    if len > 16 * 1024 * 1024 {
        return Err(shape("gguf", "string exceeds 16 MiB bound"));
    }
    let mut buf = vec![0_u8; len];
    r.read_exact(&mut buf)
        .map_err(|_| shape("gguf", "unexpected EOF reading string"))?;
    String::from_utf8(buf).map_err(|_| shape("gguf", "non-UTF-8 string"))
}

#[derive(Debug)]
enum GgufVal {
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    F32Arr(Vec<f32>),
    U32Arr(Vec<u32>),
    StrArr(Vec<String>),
    Skipped,
}

fn skip_scalar<R: Read + Seek>(r: &mut R, vt: u32) -> Result<(), Refusal> {
    let bytes: i64 = match vt {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        8 => {
            let len = read_u64(r)?;
            r.seek(SeekFrom::Current(
                i64::try_from(len).map_err(|_| Refusal::Size)?,
            ))
            .map_err(|_| shape("gguf", "seek failed"))?;
            return Ok(());
        }
        _ => return Err(shape("gguf", "unsupported GGUF scalar type")),
    };
    r.seek(SeekFrom::Current(bytes))
        .map_err(|_| shape("gguf", "seek failed"))?;
    Ok(())
}

fn read_gguf_val<R: Read + Seek>(r: &mut R, key: &str, vt: u32) -> Result<GgufVal, Refusal> {
    let keep = !key.starts_with("tokenizer.");
    if !keep {
        if vt == 9 {
            let et = read_u32(r)?;
            let cnt = read_u64(r)?;
            let fixed = match et {
                0 | 1 | 7 => Some(1_u64),
                2 | 3 => Some(2_u64),
                4 | 5 | 6 => Some(4_u64),
                10 | 11 | 12 => Some(8_u64),
                _ => None,
            };
            if let Some(sz) = fixed {
                let skip = i64::try_from(sz.checked_mul(cnt).ok_or(Refusal::Size)?)
                    .map_err(|_| Refusal::Size)?;
                r.seek(SeekFrom::Current(skip))
                    .map_err(|_| shape("gguf", "seek array failed"))?;
            } else {
                for _ in 0..cnt {
                    skip_scalar(r, et)?;
                }
            }
            return Ok(GgufVal::Skipped);
        }
        skip_scalar(r, vt)?;
        return Ok(GgufVal::Skipped);
    }
    match vt {
        4 => Ok(GgufVal::U32(read_u32(r)?)),
        5 => Ok(GgufVal::I32(read_u32(r)?.cast_signed())),
        6 => Ok(GgufVal::F32(read_f32(r)?)),
        7 => {
            let mut b = [0_u8; 1];
            r.read_exact(&mut b)
                .map_err(|_| shape("gguf", "EOF bool"))?;
            Ok(GgufVal::Bool(b[0] != 0))
        }
        8 => Ok(GgufVal::Str(read_string(r)?)),
        9 => {
            let et = read_u32(r)?;
            let cnt = usize::try_from(read_u64(r)?).map_err(|_| Refusal::Size)?;
            match et {
                1 => {
                    let mut raw = vec![0_u8; cnt];
                    r.read_exact(&mut raw)
                        .map_err(|_| shape("gguf", "EOF i8 array"))?;
                    Ok(GgufVal::F32Arr(
                        raw.into_iter()
                            .map(|b| f32::from(b.cast_signed()))
                            .collect(),
                    ))
                }
                6 => {
                    let mut v = Vec::with_capacity(cnt);
                    for _ in 0..cnt {
                        v.push(read_f32(r)?);
                    }
                    Ok(GgufVal::F32Arr(v))
                }
                4 | 5 => {
                    let mut v = Vec::with_capacity(cnt);
                    for _ in 0..cnt {
                        v.push(read_u32(r)?);
                    }
                    Ok(GgufVal::U32Arr(v))
                }
                8 => {
                    let mut v = Vec::with_capacity(cnt);
                    for _ in 0..cnt {
                        v.push(read_string(r)?);
                    }
                    Ok(GgufVal::StrArr(v))
                }
                _ => {
                    for _ in 0..cnt {
                        skip_scalar(r, et)?;
                    }
                    Ok(GgufVal::Skipped)
                }
            }
        }
        other => {
            skip_scalar(r, other)?;
            Ok(GgufVal::Skipped)
        }
    }
}

fn ggml_tensor_bytes(dims: &[usize], ggml_type: u32) -> Result<usize, Refusal> {
    let ne0 = *dims.first().ok_or_else(|| shape("gguf", "0-dim tensor"))?;
    let rows: usize = dims.iter().skip(1).copied().product::<usize>().max(1);
    let row_bytes = match ggml_type {
        GGML_TYPE_F32 => ne0.checked_mul(4).ok_or(Refusal::Size)?,
        GGML_TYPE_F16 => ne0.checked_mul(2).ok_or(Refusal::Size)?,
        GGML_TYPE_Q4_0 => {
            if ne0 % QK4_0 != 0 {
                return Err(shape("gguf", "Q4_0 ne0 not multiple of 32"));
            }
            (ne0 / QK4_0)
                .checked_mul(Q4_0_BLOCK_BYTES)
                .ok_or(Refusal::Size)?
        }
        GGML_TYPE_Q2_K => {
            if ne0 % QK_K != 0 {
                return Err(shape("gguf", "Q2_K ne0 not multiple of 256"));
            }
            (ne0 / QK_K)
                .checked_mul(Q2_K_BLOCK_BYTES)
                .ok_or(Refusal::Size)?
        }
        GGML_TYPE_Q3_K => {
            if ne0 % QK_K != 0 {
                return Err(shape("gguf", "Q3_K ne0 not multiple of 256"));
            }
            (ne0 / QK_K)
                .checked_mul(Q3_K_BLOCK_BYTES)
                .ok_or(Refusal::Size)?
        }
        GGML_TYPE_TQ1_0 => {
            if ne0 % QK_K != 0 {
                return Err(shape("gguf", "TQ1_0 ne0 not multiple of 256"));
            }
            (ne0 / QK_K)
                .checked_mul(TQ1_0_BLOCK_BYTES)
                .ok_or(Refusal::Size)?
        }
        GGML_TYPE_PTQ1_0 => {
            if ne0 % QK_PTQ1_0 != 0 {
                return Err(shape("gguf", "PTQ1_0 ne0 not multiple of 128"));
            }
            (ne0 / QK_PTQ1_0)
                .checked_mul(PTQ1_0_BLOCK_BYTES)
                .ok_or(Refusal::Size)?
        }
        _ => {
            return Err(shape(
                "gguf",
                "unsupported tensor ggml_type for Qwen3.5 / Bonsai / Loyal",
            ));
        }
    };
    rows.checked_mul(row_bytes).ok_or(Refusal::Size)
}

/// Identity & stability stamp captured from an open GGUF [`File`] handle
/// (`fstat` size, plus `(dev, ino, mtime)` on Unix) so header parsing, tensor
/// loading, and full-file SHA-256 fingerprinting stay bound to the exact same
/// unmodified inode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GgufFileStamp {
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    mtime_sec: i64,
    #[cfg(unix)]
    mtime_nsec: i64,
}

impl GgufFileStamp {
    fn capture(f: &File) -> Result<Self, Refusal> {
        let meta = f
            .metadata()
            .map_err(|_| shape("gguf", "file metadata failed"))?;
        if !meta.is_file() {
            return Err(shape("gguf", "gguf path must be a regular file"));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            Ok(Self {
                len: meta.len(),
                dev: meta.dev(),
                ino: meta.ino(),
                mtime_sec: meta.mtime(),
                mtime_nsec: meta.mtime_nsec(),
            })
        }
        #[cfg(not(unix))]
        {
            Ok(Self { len: meta.len() })
        }
    }
}

impl BonsaiGguf {
    /// Open and fail-closed validate a `Ternary-Bonsai-2.5-27B` GGUF file header
    /// and tensor index.
    pub fn open(path: &Path) -> Result<Self, Refusal> {
        Self::open_with_file(path).map(|(gguf, _, _)| gguf)
    }

    /// Open and fail-closed validate a `Ternary-Bonsai-2.5-27B` GGUF file,
    /// returning the parsed metadata alongside the same open [`File`] handle and
    /// its initial [`GgufFileStamp`] so subsequent tensor reads and
    /// [`Self::fingerprint_sha256_file`] stay pinned to the exact same inode.
    pub fn open_with_file(path: &Path) -> Result<(Self, File, GgufFileStamp), Refusal> {
        let mut f = File::open(path).map_err(|e| Refusal::Loader {
            check: "bonsai gguf open",
            detail: e.to_string(),
        })?;
        let stamp = GgufFileStamp::capture(&f)?;
        let mut magic = [0_u8; 4];
        f.read_exact(&mut magic)
            .map_err(|_| shape("gguf", "short header"))?;
        if &magic != b"GGUF" {
            return Err(shape("gguf", "bad GGUF magic"));
        }
        let ver = read_u32(&mut f)?;
        if ver < 2 || ver > 3 {
            return Err(shape("gguf", "unsupported GGUF version"));
        }
        let n_tensors = usize::try_from(read_u64(&mut f)?).map_err(|_| Refusal::Size)?;
        let n_kv = usize::try_from(read_u64(&mut f)?).map_err(|_| Refusal::Size)?;

        let mut kvs = BTreeMap::new();
        for _ in 0..n_kv {
            let key = read_string(&mut f)?;
            let vt = read_u32(&mut f)?;
            let entry_val = read_gguf_val(&mut f, &key, vt)?;
            if !matches!(entry_val, GgufVal::Skipped) {
                kvs.insert(key, entry_val);
            }
        }

        let get_u = |k: &str| -> Result<usize, Refusal> {
            match kvs.get(k) {
                Some(GgufVal::U32(v)) => Ok(*v as usize),
                Some(GgufVal::I32(v)) if *v >= 0 => Ok(*v as usize),
                _ => Err(shape("gguf", "missing or non-uint key")),
            }
        };
        let get_f = |k: &str| -> Result<f32, Refusal> {
            match kvs.get(k) {
                Some(GgufVal::F32(v)) => Ok(*v),
                _ => Err(shape("gguf", "missing or non-f32 key")),
            }
        };

        let arch = match kvs.get("general.architecture") {
            Some(GgufVal::Str(s)) => s.as_str(),
            _ => "",
        };
        if arch != "qwen35" {
            return Err(shape("gguf", "expected general.architecture == qwen35"));
        }

        let block_count = get_u("qwen35.block_count")?;
        let raw_mtp_layers = get_u("qwen35.nextn_predict_layers").unwrap_or(0);
        if block_count <= raw_mtp_layers {
            return Err(shape("gguf", "block_count <= nextn_predict_layers"));
        }
        let trunk_layers = block_count - raw_mtp_layers;

        if let Some(GgufVal::Str(axis)) = kvs.get("prism.hadamard.axis")
            && axis != "input-last-dimension"
        {
            return Err(shape("gguf", "unsupported prism.hadamard.axis"));
        }
        if let Some(GgufVal::Str(tr)) = kvs
            .get("prism.hadamard.transform")
            .or_else(|| kvs.get("prism.hadamard.name"))
            && tr != "normalized-sylvester-walsh-hadamard"
            && tr != "normalized-signed-sylvester-walsh-hadamard"
        {
            return Err(shape("gguf", "unsupported prism.hadamard.transform"));
        }
        let hadamard_sign_mode = match kvs.get("prism.hadamard.sign_mode") {
            Some(GgufVal::Str(s)) => match s.as_str() {
                "identity" => HadamardSignMode::Identity,
                "explicit" => HadamardSignMode::Explicit,
                "explicit-post" => HadamardSignMode::ExplicitPost,
                _ => return Err(shape("gguf", "unsupported prism.hadamard.sign_mode")),
            },
            None => HadamardSignMode::Explicit,
            _ => return Err(shape("gguf", "non-string prism.hadamard.sign_mode")),
        };

        let hadamard_block = get_u("prism.hadamard.block_size")?;
        if hadamard_block != FWHT_BLOCK {
            return Err(shape("gguf", "expected prism.hadamard.block_size == 1024"));
        }
        let gdn_v_grouped = matches!(
            kvs.get("prism.hadamard.gdn_v_grouped"),
            Some(GgufVal::U32(1) | GgufVal::I32(1) | GgufVal::Bool(true))
        );

        let mut signs_by_width = BTreeMap::new();
        if hadamard_sign_mode != HadamardSignMode::Identity {
            let sign_widths = match kvs.get("prism.hadamard.sign_widths") {
                Some(GgufVal::U32Arr(v)) => v.clone(),
                _ => return Err(shape("gguf", "missing prism.hadamard.sign_widths")),
            };
            let sign_values = match kvs.get("prism.hadamard.sign_values") {
                Some(GgufVal::F32Arr(v)) => v.clone(),
                Some(GgufVal::U32Arr(v)) => v.iter().map(|&x| x.cast_signed() as f32).collect(),
                _ => return Err(shape("gguf", "missing prism.hadamard.sign_values")),
            };
            if sign_values
                .iter()
                .any(|&v| v.to_bits() != 1.0_f32.to_bits() && v.to_bits() != (-1.0_f32).to_bits())
            {
                return Err(shape("gguf", "prism.hadamard.sign_values must be +/-1"));
            }
            let mut off = 0_usize;
            for w in sign_widths {
                let wu = w as usize;
                if wu == 0 || wu % FWHT_BLOCK != 0 {
                    return Err(shape("gguf", "sign_width not positive multiple of 1024"));
                }
                if off + wu > sign_values.len() {
                    return Err(shape("gguf", "sign_values shorter than sum(sign_widths)"));
                }
                signs_by_width.insert(wu, sign_values[off..off + wu].to_vec());
                off += wu;
            }
            if off != sign_values.len() {
                return Err(shape("gguf", "sign_values longer than sum(sign_widths)"));
            }
        }
        let rotated_weights: BTreeSet<String> = match kvs.get("prism.hadamard.weight_names") {
            Some(GgufVal::StrArr(v)) => v.iter().cloned().collect(),
            _ => BTreeSet::new(),
        };
        let inverse_weights: BTreeSet<String> = match kvs.get("prism.hadamard.inverse_weight_names")
        {
            Some(GgufVal::StrArr(v)) => v.iter().cloned().collect(),
            _ => BTreeSet::new(),
        };

        let file_len = stamp.len;
        if n_tensors > 65_536 {
            return Err(shape("gguf", "tensor count exceeds limit"));
        }

        let mut tensors = BTreeMap::new();
        for _ in 0..n_tensors {
            let name = read_string(&mut f)?;
            let nd = read_u32(&mut f)? as usize;
            if nd == 0 || nd > 8 {
                return Err(shape("gguf", "tensor rank out of bounds"));
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                let d = usize::try_from(read_u64(&mut f)?).map_err(|_| Refusal::Size)?;
                if d == 0 {
                    return Err(shape("gguf", "zero tensor dimension"));
                }
                dims.push(d);
            }
            let ggml_type = read_u32(&mut f)?;
            let offset = read_u64(&mut f)?;
            let byte_len = ggml_tensor_bytes(&dims, ggml_type)?;
            if tensors.contains_key(&name) {
                return Err(shape("gguf", "duplicate tensor name"));
            }
            tensors.insert(
                name,
                GgufTensorEntry {
                    dims,
                    ggml_type,
                    offset,
                    byte_len,
                },
            );
        }

        let pos = f
            .stream_position()
            .map_err(|_| shape("gguf", "stream_position failed"))?;
        let align =
            u64::try_from(get_u("general.alignment").unwrap_or(32)).map_err(|_| Refusal::Size)?;
        if align == 0 || !align.is_power_of_two() || align > (1 << 20) {
            return Err(shape("gguf", "invalid general.alignment"));
        }
        let data_offset = pos
            .div_ceil(align)
            .checked_mul(align)
            .ok_or(Refusal::Size)?;
        if data_offset > file_len {
            return Err(shape("gguf", "data_offset past end of file"));
        }
        for entry in tensors.values() {
            let byte_len_u64 = u64::try_from(entry.byte_len).map_err(|_| Refusal::Size)?;
            let end = data_offset
                .checked_add(entry.offset)
                .and_then(|start| start.checked_add(byte_len_u64))
                .ok_or(Refusal::Size)?;
            if end > file_len {
                return Err(shape("gguf", "tensor data range exceeds file size"));
            }
        }

        let vocab_size = tensors
            .get("output.weight")
            .and_then(|t| t.dims.get(1))
            .copied()
            .ok_or_else(|| shape("gguf", "missing output.weight"))?;

        // Gate MTP loading on actual `blk.<trunk>.attn_norm.weight` presence
        // (Loyal 6GB keeps `qwen35.nextn_predict_layers = 1` metadata with zero `blk.64.*` tensors).
        let mtp_layers = if raw_mtp_layers > 0
            && tensors.contains_key(&format!("blk.{trunk_layers}.attn_norm.weight"))
        {
            raw_mtp_layers
        } else {
            0
        };

        let hidden = get_u("qwen35.embedding_length")?;
        let ffn_dim = get_u("qwen35.feed_forward_length")?;
        let ssm_inner_size = get_u("qwen35.ssm.inner_size")?;
        if hadamard_sign_mode == HadamardSignMode::Identity {
            for w in [hidden, ssm_inner_size, ffn_dim] {
                if w > 0 && w % FWHT_BLOCK == 0 {
                    signs_by_width.entry(w).or_insert_with(|| vec![1.0_f32; w]);
                }
            }
        }

        let cfg = BonsaiConfig {
            block_count,
            trunk_layers,
            mtp_layers,
            hidden,
            ffn_dim,
            vocab_size,
            context_length: get_u("qwen35.context_length")?,
            num_q_heads: get_u("qwen35.attention.head_count")?,
            num_kv_heads: get_u("qwen35.attention.head_count_kv")?,
            head_dim: get_u("qwen35.attention.key_length")?,
            rope_dim: get_u("qwen35.rope.dimension_count")?,
            rope_freq_base: get_f("qwen35.rope.freq_base")?,
            full_attn_interval: get_u("qwen35.full_attention_interval")?,
            rms_norm_eps: get_f("qwen35.attention.layer_norm_rms_epsilon")?,
            ssm_conv_kernel: get_u("qwen35.ssm.conv_kernel")?,
            ssm_group_count: get_u("qwen35.ssm.group_count")?,
            ssm_state_size: get_u("qwen35.ssm.state_size")?,
            ssm_time_step_rank: get_u("qwen35.ssm.time_step_rank")?,
            ssm_inner_size,
            hadamard_block,
            hadamard_sign_mode,
            gdn_v_grouped,
            signs_by_width,
            rotated_weights,
            inverse_weights,
        };

        Ok((
            Self {
                cfg,
                data_offset,
                tensors,
            },
            f,
            stamp,
        ))
    }

    /// Read raw encoded bytes of tensor `name` from an open file handle.
    pub fn read_raw(&self, f: &mut File, name: &str) -> Result<Vec<u8>, Refusal> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| shape("gguf", "missing tensor"))?;
        let abs_off = self
            .data_offset
            .checked_add(entry.offset)
            .ok_or(Refusal::Size)?;
        f.seek(SeekFrom::Start(abs_off))
            .map_err(|_| shape("gguf", "seek tensor failed"))?;
        let mut buf = vec![0_u8; entry.byte_len];
        f.read_exact(&mut buf)
            .map_err(|_| shape("gguf", "read tensor failed"))?;
        Ok(buf)
    }

    /// Read a tensor whose on-disk type is either `F32` or `F16` and return `Vec<f32>`
    /// (widening IEEE binary16 elements via [`f16_to_f32`]).
    pub fn read_f32_or_f16(&self, f: &mut File, name: &str) -> Result<Vec<f32>, Refusal> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| shape("gguf", "missing tensor"))?;
        let raw = self.read_raw(f, name)?;
        match entry.ggml_type {
            GGML_TYPE_F32 => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            GGML_TYPE_F16 => Ok(raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()),
            _ => Err(shape("gguf", "expected F32 or F16 tensor")),
        }
    }

    /// Detect the trunk linear weight format (`PTQ1_0` vs `TQ1_0`) from layer 0.
    pub fn trunk_linear_format(&self) -> Result<TrunkLinearFormat, Refusal> {
        let entry = self
            .tensors
            .get("blk.0.ffn_gate.weight")
            .ok_or_else(|| shape("gguf", "missing blk.0.ffn_gate.weight"))?;
        match entry.ggml_type {
            GGML_TYPE_PTQ1_0 => Ok(TrunkLinearFormat::Ptq1_0),
            GGML_TYPE_TQ1_0 => Ok(TrunkLinearFormat::Tq1_0),
            _ => Err(shape(
                "gguf",
                "unsupported trunk linear weight type (expected PTQ1_0 or TQ1_0)",
            )),
        }
    }

    /// Detect the `token_embd.weight` format (`PTQ1_0` vs `Q2_K`).
    pub fn embed_weight_format(&self) -> Result<EmbedWeightFormat, Refusal> {
        let entry = self
            .tensors
            .get("token_embd.weight")
            .ok_or_else(|| shape("gguf", "missing token_embd.weight"))?;
        match entry.ggml_type {
            GGML_TYPE_PTQ1_0 => Ok(EmbedWeightFormat::Ptq1_0),
            GGML_TYPE_Q2_K => Ok(EmbedWeightFormat::Q2K),
            _ => Err(shape(
                "gguf",
                "unsupported token_embd.weight type (expected PTQ1_0 or Q2_K)",
            )),
        }
    }

    /// Detect the `output.weight` format (`PTQ1_0` vs `Q3_K`).
    pub fn head_weight_format(&self) -> Result<HeadWeightFormat, Refusal> {
        let entry = self
            .tensors
            .get("output.weight")
            .ok_or_else(|| shape("gguf", "missing output.weight"))?;
        match entry.ggml_type {
            GGML_TYPE_PTQ1_0 => Ok(HeadWeightFormat::Ptq1_0),
            GGML_TYPE_Q3_K => Ok(HeadWeightFormat::Q3K),
            _ => Err(shape(
                "gguf",
                "unsupported output.weight type (expected PTQ1_0 or Q3_K)",
            )),
        }
    }

    /// Compute a complete, deterministic 32-byte cryptographic checkpoint digest
    /// covering **every byte** of the open GGUF [`File`] handle (headers, metadata,
    /// tensor directory, and every weight byte) using sequential 16 MiB chunked
    /// reads pipelined into parallel SHA-256 workers
    /// (`SHA-256("SLIPSNP1-GGUF-V1\0" || le_u64(len) || le_u64(chunk) || le_u64(data_offset) || sha256(c0)...)`).
    ///
    /// Hashing the exact open file handle used for tensor loading eliminates
    /// pathname-swap races; [`GgufFileStamp`] is verified both before and after
    /// hashing to detect in-place modification or size changes. Produces the exact
    /// same 32-byte digest across CUDA and Metal regardless of CPU thread count,
    /// keeps I/O strictly sequential (0 random seeks), and bounds peak staging
    /// memory to `(workers + 3) * 16 MiB` (`<= 176 MiB` at `workers <= 8`).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] if `file` metadata changed, or cannot be sought or read cleanly.
    pub fn fingerprint_sha256_file(
        &self,
        file: &mut File,
        expected_stamp: &GgufFileStamp,
    ) -> Result<[u8; 32], Refusal> {
        const CHUNK_BYTES: u64 = 16 * 1024 * 1024;
        const CHUNK_USIZE: usize = 16 * 1024 * 1024;

        let before = GgufFileStamp::capture(file)?;
        if &before != expected_stamp {
            return Err(shape(
                "gguf",
                "gguf file changed between load and fingerprint",
            ));
        }
        let file_len = expected_stamp.len;
        file.seek(SeekFrom::Start(0))
            .map_err(|_| shape("gguf", "seek failed during fingerprint"))?;

        let n_chunks = usize::try_from(file_len.div_ceil(CHUNK_BYTES))
            .map_err(|_| shape("gguf", "gguf file chunk count overflow"))?;
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .clamp(1, 8)
            .min(n_chunks.max(1));

        let mut chunk_hashes = vec![[0_u8; 32]; n_chunks];
        if workers <= 1 || n_chunks <= 1 {
            let mut buf =
                vec![0_u8; CHUNK_USIZE.min(usize::try_from(file_len).unwrap_or(CHUNK_USIZE))];
            let mut rem = file_len;
            for slot in &mut chunk_hashes {
                let take = usize::try_from(rem.min(CHUNK_BYTES)).map_err(|_| Refusal::Size)?;
                let dst = buf.get_mut(..take).ok_or(Refusal::Size)?;
                file.read_exact(dst)
                    .map_err(|_| shape("gguf", "read chunk failed during fingerprint"))?;
                *slot = crate::sha256::sha256(dst);
                rem = rem.saturating_sub(take as u64);
            }
            let mut extra = [0_u8; 1];
            let n = file
                .read(&mut extra)
                .map_err(|_| shape("gguf", "eof check failed during fingerprint"))?;
            if n != 0 {
                return Err(shape("gguf", "gguf file grew during fingerprint"));
            }
        } else {
            use std::sync::{Mutex, mpsc};

            // Queue depth 2 keeps peak staging bounded to `(workers + 2 + 1) * 16 MiB <= 176 MiB`.
            let (tx, rx) = mpsc::sync_channel::<(usize, Vec<u8>)>(2);
            let rx = Mutex::new(rx);
            let out = Mutex::new(&mut chunk_hashes);

            std::thread::scope(|scope| -> Result<(), Refusal> {
                let mut handles = Vec::with_capacity(workers);
                for _ in 0..workers {
                    let rx_ref = &rx;
                    let out_ref = &out;
                    handles.push(scope.spawn(move || {
                        loop {
                            let job = match rx_ref.lock() {
                                Ok(guard) => guard.recv().ok(),
                                Err(_) => None,
                            };
                            let Some((idx, buf)) = job else {
                                break;
                            };
                            let digest = crate::sha256::sha256(&buf);
                            if let Ok(mut guard) = out_ref.lock()
                                && let Some(slot) = guard.get_mut(idx)
                            {
                                *slot = digest;
                            }
                        }
                    }));
                }

                let mut read_res: Result<(), Refusal> = Ok(());
                let mut rem = file_len;
                for idx in 0..n_chunks {
                    let Ok(take) = usize::try_from(rem.min(CHUNK_BYTES)) else {
                        read_res = Err(Refusal::Size);
                        break;
                    };
                    let mut buf = vec![0_u8; take];
                    if file.read_exact(&mut buf).is_err() {
                        read_res = Err(shape("gguf", "read chunk failed during fingerprint"));
                        break;
                    }
                    rem = rem.saturating_sub(take as u64);
                    if tx.send((idx, buf)).is_err() {
                        read_res = Err(shape("gguf", "fingerprint worker channel closed"));
                        break;
                    }
                }
                if read_res.is_ok() {
                    let mut extra = [0_u8; 1];
                    match file.read(&mut extra) {
                        Ok(0) => {}
                        Ok(_) => {
                            read_res = Err(shape("gguf", "gguf file grew during fingerprint"));
                        }
                        Err(_) => {
                            read_res = Err(shape("gguf", "eof check failed during fingerprint"));
                        }
                    }
                }
                drop(tx);
                for h in handles {
                    if h.join().is_err() && read_res.is_ok() {
                        read_res = Err(shape("gguf", "fingerprint worker panicked"));
                    }
                }
                read_res
            })?;
        }

        let after = GgufFileStamp::capture(file)?;
        if &after != expected_stamp {
            return Err(shape("gguf", "gguf file modified during fingerprint"));
        }

        let mut root = crate::sha256::Sha256::new();
        root.update(b"SLIPSNP1-GGUF-V1\0");
        root.update(&file_len.to_le_bytes());
        root.update(&CHUNK_BYTES.to_le_bytes());
        root.update(&(self.data_offset).to_le_bytes());
        for ch in chunk_hashes {
            root.update(&ch);
        }
        Ok(root.finalize())
    }
}

/// Which of a block's 128 input values stands at byte `byte` (`0..4`) of word
/// `word` (`0..32`) of a quantized-input slot: the order in which the `PACK16`
/// kernels meet a block's columns.
///
/// A lane of those kernels holds, of a tile's chunks 0..2, two weight bytes of
/// row `g` and two of row `g + 8`, five trits each. The first four trits of
/// weight byte `j` (`0..24`) meet word `j`. The fifth trits stay in the lane
/// that read them: lane `t` (`0..4`) of a row group puts those of bytes `t`,
/// `4 + t`, `8 + t` and `12 + t` against word `24 + t`, and those of bytes
/// `16 + t` and `20 + t`, followed by two trits of byte 24 (`t < 2`) or 25,
/// against word `28 + t`. So no lane needs another lane's trits, and the
/// quantizers write the slot's last eight words in this order instead.
///
/// The format itself fixes which value a trit multiplies
/// ([`quantize_block_ptq1_0`]): trit `n` of byte `m < 16` is value `m + 16 n`,
/// of byte `16 + m` value `80 + m + 8 n`, of byte `24 + h` value `120 + h + 2 n`.
#[must_use]
pub const fn pack16_x_source(word: usize, byte: usize) -> usize {
    match word {
        0..=15 => word + 16 * byte,
        16..=23 => 80 + (word - 16) + 8 * byte,
        24..=27 => 64 + (word - 24) + 4 * byte,
        _ => {
            let t = word - 28;
            match byte {
                0 => 112 + t,
                1 => 116 + t,
                // Byte 24's trits (t = 0, 1) or byte 25's (t = 2, 3), two a lane.
                _ => 120 + (t >> 1) + 4 * (t & 1) + 2 * (byte - 2),
            }
        }
    }
}

/// Repack a row-major `PTQ1_0` matrix `[rows, k]` (`rows % 16 == 0`, `k % 128 == 0`)
/// into the zero-overhead coalesced 16-row Tensor Core `PACK16` layout (`448 B` per
/// `(row_grp16, blk)` tile = exact same byte length as raw `PTQ1_0`!).
pub fn repack_ptq1_0_pack16(raw: &[u8], rows: usize, k: usize) -> Result<Vec<u8>, Refusal> {
    if rows == 0 || !rows.is_multiple_of(16) || k == 0 || !k.is_multiple_of(QK_PTQ1_0) {
        return Err(shape(
            "ptq1_pack16",
            "requires rows % 16 == 0 and k % 128 == 0",
        ));
    }
    let nb = k / QK_PTQ1_0;
    let row_bytes = nb * PTQ1_0_BLOCK_BYTES;
    let total = rows * row_bytes;
    if raw.len() != total {
        return Err(shape("ptq1_pack16", "raw byte length mismatch"));
    }
    let mut out = vec![0_u8; total];
    let n_groups = rows / 16;
    for rg in 0..n_groups {
        let r0_base = rg * 16;
        for blk in 0..nb {
            let dst_base = (rg * nb + blk) * 448;
            let dst = out.get_mut(dst_base..dst_base + 448).ok_or(Refusal::Size)?;
            let mut row_off = [0_usize; 16];
            for (r, slot) in row_off.iter_mut().enumerate() {
                *slot = (r0_base + r) * row_bytes + blk * PTQ1_0_BLOCK_BYTES;
            }
            // Chunks 0, 1, 2 (3 x 128 B = 384 B): 32 lanes x 4 bytes
            for chunk in 0..3_usize {
                let b_base = chunk * 8;
                let c_dst = chunk * 128;
                for g in 0..8_usize {
                    let o0 = row_off[g];
                    let o1 = row_off[g + 8];
                    for t in 0..4_usize {
                        let lane = g * 4 + t;
                        let p = c_dst + lane * 4;
                        dst[p] = raw[o0 + b_base + t];
                        dst[p + 1] = raw[o1 + b_base + t];
                        dst[p + 2] = raw[o0 + b_base + t + 4];
                        dst[p + 3] = raw[o1 + b_base + t + 4];
                    }
                }
            }
            // Tail bytes 24..25 (+384..+416) & f16 scales (+416..+448)
            for g in 0..8_usize {
                let o0 = row_off[g];
                let o1 = row_off[g + 8];
                let p_tail = 384 + g * 4;
                dst[p_tail] = raw[o0 + 24];
                dst[p_tail + 1] = raw[o1 + 24];
                dst[p_tail + 2] = raw[o0 + 25];
                dst[p_tail + 3] = raw[o1 + 25];

                let p_sc = 416 + g * 4;
                dst[p_sc] = raw[o0 + 26];
                dst[p_sc + 1] = raw[o0 + 27];
                dst[p_sc + 2] = raw[o1 + 26];
                dst[p_sc + 3] = raw[o1 + 27];
            }
        }
    }
    Ok(out)
}

const TQ_DEC5: [[u8; 5]; 256] = {
    let mut tbl = [[0_u8; 5]; 256];
    let mut b = 0_usize;
    while b < 256 {
        let mut n = 0_usize;
        while n < 5 {
            tbl[b][n] = (ptq1_0_trit(b as u8, n) + 1) as u8;
            n += 1;
        }
        b += 1;
    }
    tbl
};

const TQ_ENC5: [u8; 243] = {
    let mut tbl = [0_u8; 243];
    let mut q = 0_usize;
    while q < 243 {
        tbl[q] = ((q * 256 + 242) / 243) as u8;
        q += 1;
    }
    tbl
};

#[inline]
fn pack_ptq1_half(v: &[u8], d0: u8, d1: u8, dst: &mut [u8]) {
    for m in 0..16 {
        let q = (((usize::from(v[m]) * 3 + usize::from(v[16 + m])) * 3 + usize::from(v[32 + m]))
            * 3
            + usize::from(v[48 + m]))
            * 3
            + usize::from(v[64 + m]);
        dst[m] = TQ_ENC5[q];
    }
    for m in 0..8 {
        let q = (((usize::from(v[80 + m]) * 3 + usize::from(v[88 + m])) * 3
            + usize::from(v[96 + m]))
            * 3
            + usize::from(v[104 + m]))
            * 3
            + usize::from(v[112 + m]);
        dst[16 + m] = TQ_ENC5[q];
    }
    for h in 0..2 {
        let q4 = ((usize::from(v[120 + h]) * 3 + usize::from(v[122 + h])) * 3
            + usize::from(v[124 + h]))
            * 3
            + usize::from(v[126 + h]);
        dst[24 + h] = TQ_ENC5[q4 * 3];
    }
    dst[26] = d0;
    dst[27] = d1;
}

/// Convert one `54`-byte `TQ1_0` block (`256` ternary trits + `f16` scale) into two
/// consecutive `28`-byte `PTQ1_0` blocks (`128 + 128` ternary trits sharing the exact
/// same `f16` scale). Bit-for-bit lossless (`dequantize_block_ptq1_0` on both halves
/// equals `dequantize_block_tq1_0` for every possible 54-byte block).
#[inline]
#[must_use]
pub fn repack_tq1_0_block_to_ptq1_0(blk: &[u8; TQ1_0_BLOCK_BYTES]) -> [u8; 2 * PTQ1_0_BLOCK_BYTES] {
    let mut u = [0_u8; QK_K];
    for m in 0..32 {
        let d5 = TQ_DEC5[usize::from(blk[m])];
        u[m] = d5[0];
        u[32 + m] = d5[1];
        u[64 + m] = d5[2];
        u[96 + m] = d5[3];
        u[128 + m] = d5[4];
    }
    for m in 0..16 {
        let d5 = TQ_DEC5[usize::from(blk[32 + m])];
        u[160 + m] = d5[0];
        u[176 + m] = d5[1];
        u[192 + m] = d5[2];
        u[208 + m] = d5[3];
        u[224 + m] = d5[4];
    }
    for h in 0..4 {
        let d5 = TQ_DEC5[usize::from(blk[48 + h])];
        u[240 + h] = d5[0];
        u[244 + h] = d5[1];
        u[248 + h] = d5[2];
        u[252 + h] = d5[3];
    }
    let mut out = [0_u8; 2 * PTQ1_0_BLOCK_BYTES];
    pack_ptq1_half(
        &u[0..128],
        blk[52],
        blk[53],
        &mut out[0..PTQ1_0_BLOCK_BYTES],
    );
    pack_ptq1_half(
        &u[128..256],
        blk[52],
        blk[53],
        &mut out[PTQ1_0_BLOCK_BYTES..2 * PTQ1_0_BLOCK_BYTES],
    );
    out
}

/// Byte length of a `TQ1_0` matrix `[rows, k]` after lossless conversion to `PTQ1_0`
/// (or `PTQ1_0_PACK16`, which has identical byte length: `+2 B` per `256` weights = `+3.7%`).
pub fn ptq1_0_bytes_for_tq1_0(rows: usize, k: usize) -> Result<usize, Refusal> {
    if rows == 0 || k == 0 || !k.is_multiple_of(QK_K) {
        return Err(shape(
            "tq1_to_ptq1",
            "requires rows > 0 and k a positive multiple of 256",
        ));
    }
    rows.checked_mul(k / QK_PTQ1_0)
        .and_then(|n| n.checked_mul(PTQ1_0_BLOCK_BYTES))
        .ok_or(Refusal::Size)
}

/// Bit-exact lossless conversion of a row-major `TQ1_0` matrix `[rows, k]` (`k % 256 == 0`)
/// into row-major `PTQ1_0` (`[rows, k]`, `56 B` per `256` weights, `+3.7%`).
pub fn repack_tq1_0_to_ptq1_0(raw: &[u8], rows: usize, k: usize) -> Result<Vec<u8>, Refusal> {
    if rows == 0 || k == 0 || !k.is_multiple_of(QK_K) {
        return Err(shape(
            "tq1_to_ptq1",
            "requires rows > 0 and k a positive multiple of 256",
        ));
    }
    let nb_tq = k / QK_K;
    let src_row_bytes = nb_tq * TQ1_0_BLOCK_BYTES;
    let expected = rows.checked_mul(src_row_bytes).ok_or(Refusal::Size)?;
    if raw.len() != expected {
        return Err(shape("tq1_to_ptq1", "raw byte length mismatch"));
    }
    let dst_row_bytes = nb_tq * 2 * PTQ1_0_BLOCK_BYTES;
    let out_len = rows.checked_mul(dst_row_bytes).ok_or(Refusal::Size)?;
    let mut out = vec![0_u8; out_len];

    let convert_slice = |src: &[u8], dst: &mut [u8]| {
        let mut blk = [0_u8; TQ1_0_BLOCK_BYTES];
        for (s_blk, d_pair) in src
            .chunks_exact(TQ1_0_BLOCK_BYTES)
            .zip(dst.chunks_exact_mut(2 * PTQ1_0_BLOCK_BYTES))
        {
            blk.copy_from_slice(s_blk);
            d_pair.copy_from_slice(&repack_tq1_0_block_to_ptq1_0(&blk));
        }
    };

    let workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, 16);
    if rows >= 256 && workers > 1 {
        let rows_per_chunk = rows.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut dst_rem = out.as_mut_slice();
            for chunk_idx in 0..workers {
                let r_start = chunk_idx * rows_per_chunk;
                if r_start >= rows {
                    break;
                }
                let r_end = (r_start + rows_per_chunk).min(rows);
                let take_rows = r_end - r_start;
                let (dst_chunk, rest) = dst_rem.split_at_mut(take_rows * dst_row_bytes);
                dst_rem = rest;
                let src_chunk = &raw[r_start * src_row_bytes..r_end * src_row_bytes];
                scope.spawn(move || convert_slice(src_chunk, dst_chunk));
            }
        });
    } else {
        convert_slice(raw, &mut out);
    }
    Ok(out)
}

/// Single-pass parallel bit-exact conversion of a row-major `TQ1_0` matrix `[rows, k]`
/// (`rows % 16 == 0`, `k % 256 == 0`) straight into coalesced 16-row Tensor Core
/// `PTQ1_0_PACK16` layout (`448 B` per `(row_grp16, ptq1_blk)` tile) with zero
/// intermediate full-matrix allocation.
pub fn repack_tq1_0_to_ptq1_pack16(raw: &[u8], rows: usize, k: usize) -> Result<Vec<u8>, Refusal> {
    if rows == 0 || !rows.is_multiple_of(16) || k == 0 || !k.is_multiple_of(QK_K) {
        return Err(shape(
            "tq1_to_ptq1_pack16",
            "requires rows % 16 == 0 and k % 256 == 0",
        ));
    }
    let nb_tq = k / QK_K;
    let nb_ptq = k / QK_PTQ1_0;
    let src_row_bytes = nb_tq * TQ1_0_BLOCK_BYTES;
    let expected = rows.checked_mul(src_row_bytes).ok_or(Refusal::Size)?;
    if raw.len() != expected {
        return Err(shape("tq1_to_ptq1_pack16", "raw byte length mismatch"));
    }
    let n_groups = rows / 16;
    let group_out_bytes = nb_ptq * 448;
    let total_out = n_groups.checked_mul(group_out_bytes).ok_or(Refusal::Size)?;
    let mut out = vec![0_u8; total_out];

    let pack_groups = |raw_all: &[u8], dst_groups: &mut [u8], rg_start: usize| {
        let mut blk = [0_u8; TQ1_0_BLOCK_BYTES];
        let mut pairs = [[0_u8; 2 * PTQ1_0_BLOCK_BYTES]; 16];
        for (local_rg, dst_grp) in dst_groups.chunks_exact_mut(group_out_bytes).enumerate() {
            let rg = rg_start + local_rg;
            let r0_base = rg * 16;
            for tq_b in 0..nb_tq {
                for r in 0..16_usize {
                    let off = (r0_base + r) * src_row_bytes + tq_b * TQ1_0_BLOCK_BYTES;
                    blk.copy_from_slice(&raw_all[off..off + TQ1_0_BLOCK_BYTES]);
                    pairs[r] = repack_tq1_0_block_to_ptq1_0(&blk);
                }
                for half in 0..2_usize {
                    let ptq_b = tq_b * 2 + half;
                    let h_off = half * PTQ1_0_BLOCK_BYTES;
                    let dst = &mut dst_grp[ptq_b * 448..(ptq_b + 1) * 448];
                    for chunk in 0..3_usize {
                        let b_base = h_off + chunk * 8;
                        let c_dst = chunk * 128;
                        for g in 0..8_usize {
                            let p0 = &pairs[g];
                            let p1 = &pairs[g + 8];
                            for t in 0..4_usize {
                                let lane = g * 4 + t;
                                let p = c_dst + lane * 4;
                                dst[p] = p0[b_base + t];
                                dst[p + 1] = p1[b_base + t];
                                dst[p + 2] = p0[b_base + t + 4];
                                dst[p + 3] = p1[b_base + t + 4];
                            }
                        }
                    }
                    for g in 0..8_usize {
                        let p0 = &pairs[g];
                        let p1 = &pairs[g + 8];
                        let p_tail = 384 + g * 4;
                        dst[p_tail] = p0[h_off + 24];
                        dst[p_tail + 1] = p1[h_off + 24];
                        dst[p_tail + 2] = p0[h_off + 25];
                        dst[p_tail + 3] = p1[h_off + 25];

                        let p_sc = 416 + g * 4;
                        dst[p_sc] = p0[h_off + 26];
                        dst[p_sc + 1] = p0[h_off + 27];
                        dst[p_sc + 2] = p1[h_off + 26];
                        dst[p_sc + 3] = p1[h_off + 27];
                    }
                }
            }
        }
    };

    let workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, 16);
    if n_groups >= 16 && workers > 1 {
        let groups_per_chunk = n_groups.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut dst_rem = out.as_mut_slice();
            for chunk_idx in 0..workers {
                let rg_start = chunk_idx * groups_per_chunk;
                if rg_start >= n_groups {
                    break;
                }
                let rg_end = (rg_start + groups_per_chunk).min(n_groups);
                let take = rg_end - rg_start;
                let (dst_chunk, rest) = dst_rem.split_at_mut(take * group_out_bytes);
                dst_rem = rest;
                scope.spawn(move || pack_groups(raw, dst_chunk, rg_start));
            }
        });
    } else {
        pack_groups(raw, &mut out, 0);
    }
    Ok(out)
}

/// Repack a row-major `Q4_0` matrix `[rows, k]` (`rows % 16 == 0`, `k % 32 == 0`)
/// into zero-overhead coalesced 16-row Tensor Core `Q4_PACK16` layout (`288 B` per
/// `(row_grp16, blk)` tile = exact same byte length as raw `Q4_0`!).
pub fn repack_q4_0_pack16(raw: &[u8], rows: usize, k: usize) -> Result<Vec<u8>, Refusal> {
    if rows == 0 || !rows.is_multiple_of(16) || k == 0 || !k.is_multiple_of(QK4_0) {
        return Err(shape(
            "q4_pack16",
            "requires rows % 16 == 0 and k % 32 == 0",
        ));
    }
    let nb = k / QK4_0;
    let row_bytes = nb * Q4_0_BLOCK_BYTES;
    let total = rows * row_bytes;
    if raw.len() != total {
        return Err(shape("q4_pack16", "raw byte length mismatch"));
    }
    let mut out = vec![0_u8; total];
    let n_groups = rows / 16;
    for rg in 0..n_groups {
        let r0_base = rg * 16;
        for blk in 0..nb {
            let dst_base = (rg * nb + blk) * 288;
            let dst = out.get_mut(dst_base..dst_base + 288).ok_or(Refusal::Size)?;
            for g in 0..8_usize {
                let o0 = (r0_base + g) * row_bytes + blk * Q4_0_BLOCK_BYTES;
                let o1 = (r0_base + g + 8) * row_bytes + blk * Q4_0_BLOCK_BYTES;
                // 4 threads (t=0..3) each load v2.u32 = {row g qs[4t..4t+4], row g+8 qs[4t..4t+4]}
                for t in 0..4_usize {
                    let lane = g * 4 + t;
                    let p = lane * 8;
                    dst[p..p + 4].copy_from_slice(&raw[o0 + 2 + t * 4..o0 + 2 + t * 4 + 4]);
                    dst[p + 4..p + 8].copy_from_slice(&raw[o1 + 2 + t * 4..o1 + 2 + t * 4 + 4]);
                }
                // Scales at +256..+288: [f16(row g), f16(row g+8)]
                let p_sc = 256 + g * 4;
                dst[p_sc] = raw[o0];
                dst[p_sc + 1] = raw[o0 + 1];
                dst[p_sc + 2] = raw[o1];
                dst[p_sc + 3] = raw[o1 + 1];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit test assertions")]
mod tests {
    use super::*;

    /// The whole-number sums the `PACK16` kernels form for one 448-byte tile (16
    /// rows by 128 columns) against one slot's 128 values, written as the kernels
    /// do it: lane `(g, t)` reads four bytes of each of chunks 0..2, sets their
    /// first four trits against the slot's words `8c + t` and `8c + 4 + t`, keeps
    /// their fifth trits, and makes chunk 3 of those and of two trits of a tail byte.
    fn pack16_tile_sums(tile: &[u8], slot: &[i8]) -> [i32; 16] {
        let at = |word: usize, i: usize| i32::from(slot[4 * word + i]);
        let trits = |b: u8| -> [i32; 5] { core::array::from_fn(|n| i32::from(ptq1_0_trit(b, n))) };
        let mut sums = [0_i32; 16];
        for g in 0..8_usize {
            for t in 0..4_usize {
                let lane = g * 4 + t;
                // Fifth trits by chunk: [row g: bytes 0 and 2, row g + 8: bytes 1 and 3].
                let mut fifth = [[0_i32; 4]; 3];
                for c in 0..3_usize {
                    let d: Vec<[i32; 5]> = tile[c * 128 + lane * 4..][..4]
                        .iter()
                        .map(|&b| trits(b))
                        .collect();
                    for i in 0..4 {
                        sums[g] += d[0][i] * at(8 * c + t, i) + d[2][i] * at(8 * c + 4 + t, i);
                        sums[g + 8] += d[1][i] * at(8 * c + t, i) + d[3][i] * at(8 * c + 4 + t, i);
                    }
                    fifth[c] = [d[0][4], d[2][4], d[1][4], d[3][4]];
                }
                // The tail: [byte 24 of row g, of row g + 8, byte 25 of row g, of row g + 8].
                let tail = &tile[384 + g * 4..][..4];
                let (own, far) = if t < 2 {
                    (trits(tail[0]), trits(tail[1]))
                } else {
                    (trits(tail[2]), trits(tail[3]))
                };
                let pair = 2 * (t & 1);
                let a0 = [fifth[0][0], fifth[0][1], fifth[1][0], fifth[1][1]];
                let a1 = [fifth[0][2], fifth[0][3], fifth[1][2], fifth[1][3]];
                let a2 = [fifth[2][0], fifth[2][1], own[pair], own[pair + 1]];
                let a3 = [fifth[2][2], fifth[2][3], far[pair], far[pair + 1]];
                for i in 0..4 {
                    sums[g] += a0[i] * at(24 + t, i) + a2[i] * at(28 + t, i);
                    sums[g + 8] += a1[i] * at(24 + t, i) + a3[i] * at(28 + t, i);
                }
            }
        }
        sums
    }

    #[test]
    fn a_slot_holds_each_of_a_blocks_values_once() {
        let mut seen = [0_u32; QK_PTQ1_0];
        for word in 0..32 {
            for byte in 0..4 {
                seen[pack16_x_source(word, byte)] += 1;
            }
        }
        assert_eq!(seen, [1; QK_PTQ1_0]);
        // The first 24 words are the weight bytes' own first four trits.
        assert_eq!(pack16_x_source(0, 3), 48);
        assert_eq!(pack16_x_source(15, 0), 15);
        assert_eq!(pack16_x_source(16, 1), 88);
        assert_eq!(pack16_x_source(23, 3), 111);
        // Then the fifth trits, lane by lane, and the two tail bytes' trits.
        assert_eq!(
            [0, 1, 2, 3].map(|b| pack16_x_source(24, b)),
            [64, 68, 72, 76]
        );
        assert_eq!(
            [0, 1, 2, 3].map(|b| pack16_x_source(27, b)),
            [67, 71, 75, 79]
        );
        assert_eq!(
            [0, 1, 2, 3].map(|b| pack16_x_source(28, b)),
            [112, 116, 120, 122]
        );
        assert_eq!(
            [0, 1, 2, 3].map(|b| pack16_x_source(29, b)),
            [113, 117, 124, 126]
        );
        assert_eq!(
            [0, 1, 2, 3].map(|b| pack16_x_source(30, b)),
            [114, 118, 121, 123]
        );
        assert_eq!(
            [0, 1, 2, 3].map(|b| pack16_x_source(31, b)),
            [115, 119, 125, 127]
        );
    }

    /// What a kernel's lanes add up is, for every row, the row's trits times the
    /// values they belong to: checked against the format's own decoder.
    #[test]
    fn a_pack16_tile_meets_each_weight_with_its_own_value() {
        let (rows, nb) = (32_usize, 3_usize);
        let k = nb * QK_PTQ1_0;
        // Weights with no pattern a wrong column order could keep.
        let mut state = 0x9e37_79b9_u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut raw = Vec::with_capacity(rows * nb * PTQ1_0_BLOCK_BYTES);
        for _ in 0..rows * nb {
            let mut v = [0.0_f32; QK_PTQ1_0];
            for slot in &mut v {
                *slot = [-0.5_f32, 0.0, 0.5][(next() % 3) as usize];
            }
            v[0] = 0.5; // the block's scale
            raw.extend_from_slice(&quantize_block_ptq1_0(&v));
        }
        let pack = repack_ptq1_0_pack16(&raw, rows, k).unwrap();
        for blk in 0..nb {
            let x: Vec<i8> = (0..QK_PTQ1_0).map(|_| (next() % 255) as i8).collect();
            let mut slot = [0_i8; QK_PTQ1_0];
            for word in 0..32 {
                for byte in 0..4 {
                    slot[4 * word + byte] = x[pack16_x_source(word, byte)];
                }
            }
            for rg in 0..rows / 16 {
                let got = pack16_tile_sums(&pack[(rg * nb + blk) * 448..][..448], &slot);
                for r in 0..16 {
                    let at = ((rg * 16 + r) * nb + blk) * PTQ1_0_BLOCK_BYTES;
                    let block: [u8; PTQ1_0_BLOCK_BYTES] =
                        raw[at..at + PTQ1_0_BLOCK_BYTES].try_into().unwrap();
                    let w = dequantize_block_ptq1_0(&block);
                    let want: i32 = w
                        .iter()
                        .zip(&x)
                        .map(|(&w, &x)| (w * 2.0) as i32 * i32::from(x))
                        .sum();
                    assert_eq!(got[r], want, "block {blk} row {}", rg * 16 + r);
                }
            }
        }
    }

    #[test]
    fn ptq1_0_quantize_dequantize_exact_ternary() {
        let mut x = [0.0_f32; QK_PTQ1_0];
        let scale = 0.375_f32; // exact in f16
        for (i, slot) in x.iter_mut().enumerate() {
            let trit = match i % 3 {
                0 => -1.0_f32,
                1 => 0.0_f32,
                _ => 1.0_f32,
            };
            *slot = trit * scale;
        }
        let blk = quantize_block_ptq1_0(&x);
        let y = dequantize_block_ptq1_0(&blk);
        for i in 0..QK_PTQ1_0 {
            assert!(
                (x[i] - y[i]).abs() < 1e-6,
                "idx {i}: got {}, want {}",
                y[i],
                x[i]
            );
        }
    }

    #[test]
    fn fwht_1024_is_involution_and_preserves_dot_product() {
        let mut a = vec![0.0_f32; FWHT_BLOCK * 2];
        let mut b = vec![0.0_f32; FWHT_BLOCK * 2];
        let mut signs = vec![1.0_f32; FWHT_BLOCK * 2];
        for i in 0..a.len() {
            a[i] = ((i as f32 * 0.137).sin()) * 0.7;
            b[i] = ((i as f32 * 0.293).cos()) * 0.5;
            signs[i] = if (i * 7 + 3) % 2 == 0 { 1.0 } else { -1.0 };
        }
        let dot_orig: f64 = a
            .iter()
            .zip(&b)
            .map(|(&u, &v)| f64::from(u) * f64::from(v))
            .sum();
        // Rotate both vectors by signs then FWHT_1024
        let a_rot = hadamard_forward(&a, &signs, None).unwrap();
        let b_rot = hadamard_forward(&b, &signs, None).unwrap();
        let dot_rot: f64 = a_rot
            .iter()
            .zip(&b_rot)
            .map(|(&u, &v)| f64::from(u) * f64::from(v))
            .sum();
        assert!(
            (dot_orig - dot_rot).abs() < 1e-4,
            "orig={dot_orig} rot={dot_rot}"
        );

        // Inverse restores original vector
        let a_back = hadamard_inverse(&a_rot, &signs).unwrap();
        for (i, (&u, &v)) in a.iter().zip(&a_back).enumerate() {
            assert!((u - v).abs() < 1e-5, "idx {i}: orig={u} back={v}");
        }
    }

    #[test]
    fn opens_real_bonsai25_gguf_when_present() {
        let Some(p_buf) =
            std::env::var_os("SLIPSTONE_TEST_BONSAI_GGUF").map(std::path::PathBuf::from)
        else {
            return;
        };
        let p = p_buf.as_path();
        if !p.exists() {
            return;
        }
        let g = BonsaiGguf::open(p).unwrap();
        assert_eq!(g.cfg.trunk_layers, 64);
        assert_eq!(g.cfg.mtp_layers, 1);
        assert_eq!(g.cfg.hidden, 5120);
        assert_eq!(g.cfg.ffn_dim, 17408);
        assert_eq!(g.cfg.vocab_size, 248_320);
        assert_eq!(g.cfg.num_q_heads, 24);
        assert_eq!(g.cfg.num_kv_heads, 4);
        assert_eq!(g.cfg.head_dim, 256);
        assert_eq!(g.cfg.ssm_group_count, 16);
        assert_eq!(g.cfg.ssm_time_step_rank, 48);
        assert_eq!(g.cfg.ssm_state_size, 128);
        assert!(g.cfg.gdn_v_grouped);
        assert_eq!(g.cfg.signs_by_width.len(), 3);
        assert_eq!(g.tensors.len(), 866);
        assert!(g.cfg.inverse_weights.contains("token_embd.weight"));

        // Smoke-check dequantizing row 0 of token_embd.weight + inverse Hadamard
        let mut f = File::open(p).unwrap();
        let entry = &g.tensors["token_embd.weight"];
        assert_eq!(entry.ggml_type, GGML_TYPE_PTQ1_0);
        let row_bytes = (g.cfg.hidden / QK_PTQ1_0) * PTQ1_0_BLOCK_BYTES;
        f.seek(SeekFrom::Start(g.data_offset + entry.offset))
            .unwrap();
        let mut row = vec![0_u8; row_bytes];
        f.read_exact(&mut row).unwrap();
        let rot = dequantize_row_ptq1_0(&row, g.cfg.hidden).unwrap();
        let emb = hadamard_inverse(&rot, &g.cfg.signs_by_width[&g.cfg.hidden]).unwrap();
        assert!(emb.iter().all(|v| v.is_finite()));
        let l2: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(l2 > 0.01 && l2 < 100.0, "unexpected embed l2={l2}");
    }

    #[test]
    fn fingerprint_sha256_file_stays_pinned_to_open_inode_and_rejects_mutation() {
        let dir = std::env::temp_dir().join(format!("slipstone-ptq1-fp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path_a = dir.join("model.gguf");
        let path_b = dir.join("model_replacement.gguf");
        std::fs::write(&path_a, vec![0x11_u8; 4096]).unwrap();
        std::fs::write(&path_b, vec![0x22_u8; 4096]).unwrap();

        let dummy = BonsaiGguf {
            cfg: BonsaiConfig {
                block_count: 1,
                trunk_layers: 1,
                mtp_layers: 0,
                hidden: 128,
                ffn_dim: 256,
                vocab_size: 16,
                context_length: 128,
                num_q_heads: 2,
                num_kv_heads: 1,
                head_dim: 64,
                rope_dim: 64,
                rope_freq_base: 10_000.0,
                full_attn_interval: 1,
                rms_norm_eps: 1e-6,
                ssm_conv_kernel: 4,
                ssm_group_count: 1,
                ssm_state_size: 64,
                ssm_time_step_rank: 2,
                ssm_inner_size: 128,
                hadamard_block: 1024,
                hadamard_sign_mode: HadamardSignMode::Explicit,
                gdn_v_grouped: true,
                signs_by_width: BTreeMap::new(),
                rotated_weights: BTreeSet::new(),
                inverse_weights: BTreeSet::new(),
            },
            data_offset: 64,
            tensors: BTreeMap::new(),
        };

        let mut f_a = File::open(&path_a).unwrap();
        let stamp_a = GgufFileStamp::capture(&f_a).unwrap();
        let digest_orig = dummy.fingerprint_sha256_file(&mut f_a, &stamp_a).unwrap();

        // Atomically replace pathname `model.gguf` while `f_a` remains open:
        // hashing `f_a` must still produce the exact digest of the original open inode!
        std::fs::rename(&path_b, &path_a).unwrap();
        let digest_after_swap = dummy.fingerprint_sha256_file(&mut f_a, &stamp_a).unwrap();
        assert_eq!(digest_orig, digest_after_swap);

        // Opening the replaced pathname produces a distinct digest.
        let mut f_new = File::open(&path_a).unwrap();
        let stamp_new = GgufFileStamp::capture(&f_new).unwrap();
        let digest_new = dummy
            .fingerprint_sha256_file(&mut f_new, &stamp_new)
            .unwrap();
        assert_ne!(digest_orig, digest_new);

        // Mutating the same open file in place must be refused by the stamp check.
        let mut f_rw = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path_a)
            .unwrap();
        let stamp_before_mut = GgufFileStamp::capture(&f_rw).unwrap();
        f_rw.set_len(4097).unwrap();
        assert!(
            dummy
                .fingerprint_sha256_file(&mut f_rw, &stamp_before_mut)
                .is_err(),
            "in-place file mutation must be refused"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tq1_0_quant_dequant_and_gemv_match_f64_oracle() {
        let mut w_in = [0.0_f32; QK_K];
        for (i, slot) in w_in.iter_mut().enumerate() {
            *slot = match i % 3 {
                0 => -0.75,
                1 => 0.0,
                _ => 0.75,
            };
        }
        let blk = quantize_block_tq1_0(&w_in);
        let dec = dequantize_block_tq1_0(&blk);
        for (i, (&got, &want)) in dec.iter().zip(w_in.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-3,
                "tq1_0 roundtrip mismatch at {i}: got={got} want={want}"
            );
        }
        let mut raw = Vec::new();
        let rows = 4;
        let k = 512;
        let mut dense = Vec::with_capacity(rows * k);
        for r in 0..rows {
            for b in 0..(k / QK_K) {
                let mut v = [0.0_f32; QK_K];
                for i in 0..QK_K {
                    let s = ((r * 131 + b * 17 + i * 7) % 3) as i32 - 1;
                    v[i] = (s as f32) * (0.25 + 0.125 * ((r + b) as f32));
                }
                let enc = quantize_block_tq1_0(&v);
                raw.extend_from_slice(&enc);
                dense.extend_from_slice(&dequantize_block_tq1_0(&enc));
            }
        }
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.013).sin()).collect();
        let y = tq1_0_gemv_ref(&raw, rows, k, &x).unwrap();
        for r in 0..rows {
            let expected: f64 = (0..k)
                .map(|i| f64::from(dense[r * k + i]) * f64::from(x[i]))
                .sum();
            assert!(
                (f64::from(y[r]) - expected).abs() < 1e-5,
                "tq1_0_gemv_ref row {r}: got={} want={expected}",
                y[r]
            );
        }
    }

    #[test]
    fn q2_k_and_q3_k_dequant_match_ggml_specification() {
        // Synthetic Q2_K block with distinct scales/mins across all 16 sub-blocks.
        let mut q2 = [0_u8; Q2_K_BLOCK_BYTES];
        for is in 0..16 {
            let sc = ((is % 7) + 1) as u8;
            let mn = ((is % 5) + 1) as u8;
            q2[is] = (mn << 4) | sc;
        }
        for i in 0..64 {
            q2[16 + i] = ((i as u8).wrapping_mul(37)) ^ 0xA5;
        }
        q2[80..82].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q2[82..84].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        let y2 = dequantize_block_q2_k(&q2);
        // Check sub-block 0 (idx 0..16): sc=1, mn=1 => dl=0.5, ml=0.25, shift=0, q=q2[16+l]&3
        for l in 0..16 {
            let want = 0.5_f32 * f32::from(q2[16 + l] & 3) - 0.25_f32;
            assert!((y2[l] - want).abs() < 1e-6, "q2_k sub0[{l}]");
        }
        // Check sub-block 15 (half=1, j=3, second 16 -> idx 240..256): sc=2, mn=1 => dl=1.0, ml=0.25
        for l in 0..16 {
            let want = 1.0_f32 * f32::from((q2[16 + 32 + 16 + l] >> 6) & 3) - 0.25_f32;
            assert!((y2[240 + l] - want).abs() < 1e-6, "q2_k sub15[{l}]");
        }

        // Synthetic Q3_K block testing 6-bit scale unpacking and hmask bit planes.
        let mut q3 = [0_u8; Q3_K_BLOCK_BYTES];
        for i in 0..32 {
            q3[i] = (i as u8).wrapping_mul(29) ^ 0x55;
        }
        for i in 0..64 {
            q3[32 + i] = (i as u8).wrapping_mul(43) ^ 0x33;
        }
        // Encode 16 known 6-bit scales `s[0..16]` in `0..64`:
        let want_s: [u8; 16] = [0, 1, 15, 16, 31, 32, 33, 47, 48, 63, 12, 24, 36, 44, 52, 60];
        let mut sc_bytes = [0_u8; 12];
        for i in 0..8 {
            sc_bytes[i] = (want_s[i] & 0x0F) | ((want_s[i + 8] & 0x0F) << 4);
        }
        for i in 0..4 {
            sc_bytes[8 + i] = ((want_s[i] >> 4) & 3)
                | (((want_s[i + 4] >> 4) & 3) << 2)
                | (((want_s[i + 8] >> 4) & 3) << 4)
                | (((want_s[i + 12] >> 4) & 3) << 6);
        }
        q3[96..108].copy_from_slice(&sc_bytes);
        q3[108..110].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        let y3 = dequantize_block_q3_k(&q3);
        for is in 0..16 {
            let half = is / 8;
            let j = (is % 8) / 2;
            let hi16 = is % 2;
            let shift = j * 2;
            let m = 1_u8 << (half * 4 + j);
            let dl = 0.5_f32 * f32::from(i16::from(want_s[is]) - 32);
            for l in 0..16 {
                let qb = q3[32 + half * 32 + hi16 * 16 + l];
                let hb = q3[hi16 * 16 + l];
                let qv = i32::from((qb >> shift) & 3) - if (hb & m) != 0 { 0 } else { 4 };
                let want = dl * (qv as f32);
                assert!(
                    (y3[is * 16 + l] - want).abs() < 1e-6,
                    "q3_k sub{is}[{l}]: got={} want={want}",
                    y3[is * 16 + l]
                );
            }
        }
        let x: Vec<f32> = (0..QK_K).map(|i| ((i as f32) * 0.031).cos()).collect();
        let g = q3_k_gemv_ref(&q3, 1, QK_K, &x).unwrap();
        let dot: f64 = y3
            .iter()
            .zip(x.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        assert!((f64::from(g[0]) - dot).abs() < 1e-5);
    }

    #[test]
    fn hadamard_explicit_vs_explicit_post_and_identity_preserve_inner_product() {
        let n = 1024;
        let w: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).sin()).collect();
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).cos()).collect();
        let signs: Vec<f32> = (0..n)
            .map(|i| if (i * 17 + 3) % 5 < 2 { -1.0 } else { 1.0 })
            .collect();
        let ref_dot: f64 = w
            .iter()
            .zip(x.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();

        // Explicit: W_f = W * D * H -> dot(H(D*w), H(D*x)) == dot(w, x)
        let wf_pre =
            hadamard_forward_with_mode(&w, &signs, None, HadamardSignMode::Explicit).unwrap();
        let xf_pre =
            hadamard_forward_with_mode(&x, &signs, None, HadamardSignMode::Explicit).unwrap();
        let dot_pre: f64 = wf_pre
            .iter()
            .zip(xf_pre.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        assert!((dot_pre - ref_dot).abs() < 1e-4);

        // ExplicitPost: W_f = W * H * D -> dot(D*(H*w), D*(H*x)) == dot(w, x)
        let wf_post =
            hadamard_forward_with_mode(&w, &signs, None, HadamardSignMode::ExplicitPost).unwrap();
        let xf_post =
            hadamard_forward_with_mode(&x, &signs, None, HadamardSignMode::ExplicitPost).unwrap();
        let dot_post: f64 = wf_post
            .iter()
            .zip(xf_post.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        assert!((dot_post - ref_dot).abs() < 1e-4);

        // Cross-check: pre and post rotations are genuinely distinct transforms!
        let diff: f32 = xf_pre
            .iter()
            .zip(xf_post.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum();
        assert!(diff > 10.0, "explicit and explicit-post must differ");

        // Identity: W_f = W * H -> dot(H*w, H*x) == dot(w, x)
        let wf_id = hadamard_forward_with_mode(&w, &[], None, HadamardSignMode::Identity).unwrap();
        let xf_id = hadamard_forward_with_mode(&x, &[], None, HadamardSignMode::Identity).unwrap();
        let dot_id: f64 = wf_id
            .iter()
            .zip(xf_id.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        assert!((dot_id - ref_dot).abs() < 1e-4);
    }

    #[test]
    #[ignore = "needs local Loyal 6GB GGUF via SLIPSTONE_TEST_LOYAL_GGUF"]
    fn loyal_6gb_real_gguf_parses_header_and_blocks_cleanly() {
        let Some(path) = std::env::var_os("SLIPSTONE_TEST_LOYAL_GGUF") else {
            return;
        };
        let (gguf, mut f, _stamp) = BonsaiGguf::open_with_file(Path::new(&path)).unwrap();
        assert_eq!(gguf.cfg.trunk_layers, 64);
        assert_eq!(gguf.cfg.mtp_layers, 0);
        assert_eq!(gguf.cfg.hadamard_sign_mode, HadamardSignMode::ExplicitPost);
        assert!(gguf.cfg.gdn_v_grouped);
        assert_eq!(
            gguf.trunk_linear_format().unwrap(),
            TrunkLinearFormat::Tq1_0
        );
        assert_eq!(gguf.embed_weight_format().unwrap(), EmbedWeightFormat::Q2K);
        assert_eq!(gguf.head_weight_format().unwrap(), HeadWeightFormat::Q3K);
        assert_eq!(gguf.cfg.rotated_weights.len(), 400);
        assert!(gguf.cfg.inverse_weights.is_empty());

        // Spot-check finite dequantization of real TQ1_0, F16 ssm_alpha, Q2_K embed, Q3_K head.
        let alpha = gguf
            .read_f32_or_f16(&mut f, "blk.0.ssm_alpha.weight")
            .unwrap();
        assert_eq!(alpha.len(), 5120 * 48);
        assert!(alpha.iter().all(|v| v.is_finite()));
        let tq = gguf.read_raw(&mut f, "blk.0.ffn_down.weight").unwrap();
        let row0 = dequantize_row_tq1_0(&tq[..(17408 / QK_K) * TQ1_0_BLOCK_BYTES], 17408).unwrap();
        assert!(row0.iter().all(|v| v.is_finite()));
        let emb = gguf.read_raw(&mut f, "token_embd.weight").unwrap();
        let emb0 = dequantize_row_q2_k(&emb[..(5120 / QK_K) * Q2_K_BLOCK_BYTES], 5120).unwrap();
        assert!(emb0.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn repack_tq1_0_to_ptq1_0_is_bit_exact_and_matches_pack16() {
        // Exhaustively verify every possible u8 value 0..=255 (including non-canonical
        // 243..=255) in both 5-trit body (0..48) and 4-trit tail (48..52) positions,
        // across subnormal, negative, zero, and normal f16 scales.
        let scales: [u16; 6] = [0x0000, 0x0001, 0x3C00, 0xBC00, 0x4512, 0xC307];
        for bval in 0..=255_u8 {
            let d_bits = scales[usize::from(bval) % scales.len()];
            let mut blk = [0_u8; TQ1_0_BLOCK_BYTES];
            for (i, slot) in blk[..52].iter_mut().enumerate() {
                *slot = bval.wrapping_add((i as u8).wrapping_mul(5));
            }
            // Pin exact `bval` in both a 5-trit body slot and a 4-trit tail slot.
            blk[0] = bval;
            blk[48] = bval;
            blk[52..54].copy_from_slice(&d_bits.to_le_bytes());

            let orig = dequantize_block_tq1_0(&blk);
            let repacked = repack_tq1_0_block_to_ptq1_0(&blk);
            let mut b0 = [0_u8; PTQ1_0_BLOCK_BYTES];
            let mut b1 = [0_u8; PTQ1_0_BLOCK_BYTES];
            b0.copy_from_slice(&repacked[0..PTQ1_0_BLOCK_BYTES]);
            b1.copy_from_slice(&repacked[PTQ1_0_BLOCK_BYTES..2 * PTQ1_0_BLOCK_BYTES]);
            let d0 = dequantize_block_ptq1_0(&b0);
            let d1 = dequantize_block_ptq1_0(&b1);
            for i in 0..128 {
                assert_eq!(orig[i].to_bits(), d0[i].to_bits(), "bval {bval} idx {i}");
                assert_eq!(
                    orig[128 + i].to_bits(),
                    d1[i].to_bits(),
                    "bval {bval} idx {}",
                    128 + i
                );
            }
        }

        // Verify both single-threaded (rows=32) and multi-threaded (rows=384) direct
        // TQ1_0 -> PTQ1_0_PACK16 matches two-stage TQ1_0 -> PTQ1_0 -> PTQ1_0_PACK16 byte-for-byte.
        for &(rows, k) in &[(32_usize, 512_usize), (384_usize, 512_usize)] {
            let nb = k / QK_K;
            let mut raw = vec![0_u8; rows * nb * TQ1_0_BLOCK_BYTES];
            let mut seed = 0x9E37_79B9_7F4A_7C15_u64 ^ (rows as u64);
            for byte in &mut raw {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                *byte = (seed >> 56) as u8;
            }
            // Assign finite f16 scales so the GEMV comparison stays finite.
            for r in 0..rows {
                for b in 0..nb {
                    let off = (r * nb + b) * TQ1_0_BLOCK_BYTES + 52;
                    let sc = f32_to_f16((((r + b) % 7) as f32 + 1.0) * 0.125);
                    raw[off..off + 2].copy_from_slice(&sc.to_le_bytes());
                }
            }
            let ptq = repack_tq1_0_to_ptq1_0(&raw, rows, k).unwrap();
            let two_stage = repack_ptq1_0_pack16(&ptq, rows, k).unwrap();
            let direct = repack_tq1_0_to_ptq1_pack16(&raw, rows, k).unwrap();
            assert_eq!(direct, two_stage);

            let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.013).sin()).collect();
            let y_tq = tq1_0_gemv_ref(&raw, rows, k, &x).unwrap();
            let y_ptq = ptq1_0_gemv_ref(&ptq, rows, k, &x).unwrap();
            for r in 0..rows {
                assert!(
                    (y_tq[r] - y_ptq[r]).abs() <= 1e-5,
                    "row {r}: tq={} ptq={}",
                    y_tq[r],
                    y_ptq[r]
                );
            }
        }
    }
}
