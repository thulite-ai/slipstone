//! Microscaling numeric formats (**MXFP4**, **MXFP8**), **BF16**, and
//! **Tanh-Clamped Squared ReLU** math primitives for **`NemoChonk-Nano-95B-A7B`**
//! (`Mistral 5 Preview` / `nemotron_shortcut`).
//!
//! All conversions follow the OCP MX specification and the checkpoint's exact
//! reference semantics:
//! - **MXFP4 (`E2M1` + `UE8M0` block-32):** two 4-bit FP4 values per `u8` byte
//!   (even index in low nibble `b & 0xF`, odd index in high nibble `b >> 4`),
//!   one `u8` `UE8M0` power-of-two scale per 32 elements.
//! - **MXFP8 (`E4M3FN` + `UE8M0` block-32):** one 8-bit `float8_e4m3fn` value
//!   per byte (max magnitude `448.0`, no infinities, `0x7F`/`0xFF` are NaN),
//!   one `u8` `UE8M0` power-of-two scale per 32 elements.
//! - **UE8M0 (`float8_e8m0fnu`):** unsigned 8-bit exponent-only scale:
//!   `e == 0` -> `2^-127` (`0x0040_0000` in IEEE FP32), `1..=254` -> `2^(e - 127)`
//!   (`(e as u32) << 23` in IEEE FP32), `255` -> `NaN` (rejected fail-closed).
//! - **Clamped Squared ReLU:** `relu(bf16(clamp * tanh(f32(x) / clamp)))^2`
//!   with `clamp = 16.0` (matching the BF16 rounding boundary of ML5).
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::missing_panics_doc,
    clippy::needless_range_loop,
    reason = "Fixed-width numeric LUTs and block-32 MX quantizer inner loops"
)]

/// Elements per OCP MX microscaling block (`MXFP4` and `MXFP8`).
pub const MX_BLOCK_SIZE: usize = 32;

/// Packed `MXFP4` bytes per 32-element block (`16` bytes = 32 nibbles).
pub const MXFP4_BLOCK_BYTES: usize = MX_BLOCK_SIZE / 2;

/// Maximum finite representable magnitude of IEEE `float8_e4m3fn`.
pub const FP8_E4M3_MAX: f32 = 448.0;

/// Exact E2M1 (`float4_e2m1fn`) lookup table indexed by 4-bit nibble (`0..16`).
///
/// Sign bit is bit 3; exponent is bits `2..1` (bias 1); mantissa is bit 0.
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Convert one raw `u16` BF16 bit pattern to `f32` (exact bit shift).
#[inline]
#[must_use]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round an `f32` to BF16 using IEEE-754 round-to-nearest-even (matching GPU `f2bf`).
#[inline]
#[must_use]
pub const fn f32_to_bf16(val: f32) -> u16 {
    let mut u = val.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    let rounding_bias = 0x7fff_u32.wrapping_add((u >> 16) & 1);
    u = u.wrapping_add(rounding_bias);
    (u >> 16) as u16
}

/// Round an `f32` through BF16 round-to-nearest-even and back to `f32`.
#[inline]
#[must_use]
pub const fn round_bf16(val: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(val))
}

/// Decode one `UE8M0` (`float8_e8m0fnu`) scale byte into an `f32` power of two.
///
/// - `e == 0` -> `2^-127` (subnormal IEEE-754 FP32 `0x0040_0000`)
/// - `1..=254` -> `2^(e - 127)` (`(e as u32) << 23`)
/// - `e == 255` -> `f32::NAN`
#[inline]
#[must_use]
pub const fn ue8m0_to_f32(exp: u8) -> f32 {
    match exp {
        0 => f32::from_bits(0x0040_0000),
        255 => f32::NAN,
        e => f32::from_bits((e as u32) << 23),
    }
}

/// Convert a positive normal power-of-two `f32` checkpoint scale (`qscale_weight`)
/// to its `UE8M0` exponent (`1..=254`), or return `None` if non-positive, NaN,
/// infinite, subnormal, or not an exact power of two.
#[inline]
#[must_use]
pub const fn f32_pow2_to_ue8m0(scale: f32) -> Option<u8> {
    let bits = scale.to_bits();
    if (bits & 0x807f_ffff) != 0 {
        return None;
    }
    let exp = (bits >> 23) & 0xff;
    if exp == 0 || exp >= 255 {
        return None;
    }
    Some(exp as u8)
}

/// Decode one `float8_e4m3fn` byte to `f32`.
///
/// Format: 1 sign bit (`bit 7`), 4 exponent bits (`bits 6..3`, bias `7`),
/// 3 mantissa bits (`bits 2..0`). `0x7F` and `0xFF` are `NaN`; there are no
/// infinities (`0x7E` = `+448.0`, `0xFE` = `-448.0`).
#[inline]
#[must_use]
pub fn fp8_e4m3_to_f32(raw: u8) -> f32 {
    let sign = (raw >> 7) & 1;
    let exp = (raw >> 3) & 0x0f;
    let mant = raw & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    let val = if exp == 0 {
        // Subnormal: mant * 2^-9
        (f32::from(mant)) * f32::from_bits((127 - 9) << 23)
    } else {
        // Normal: (1 + mant / 8) * 2^(exp - 7)
        let f32_exp = (u32::from(exp) + (127 - 7)) << 23;
        let f32_mant = u32::from(mant) << 20;
        f32::from_bits(f32_exp | f32_mant)
    };
    if sign != 0 { -val } else { val }
}

/// Encode an `f32` to `float8_e4m3fn` using round-to-nearest-even with
/// saturation at `±448.0` (matching IEEE / CUDA `cvt.rn.satfinite.e4m3x2.f32`).
#[inline]
#[must_use]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7f;
    }
    let sign: u8 = if val.is_sign_negative() { 0x80 } else { 0 };
    let mag = val.abs();
    if mag >= FP8_E4M3_MAX {
        return sign | 0x7e;
    }
    if mag == 0.0 {
        return sign;
    }
    // Search exact nearest representable E4M3FN magnitude with ties-to-even.
    // All 127 positive/zero finite E4M3 codes are strictly monotonic in byte value!
    let mut best_code: u8 = 0;
    let mut best_err = mag;
    for code in 1_u8..=0x7e {
        let rep = fp8_e4m3_to_f32(code);
        let err = (mag - rep).abs();
        if err < best_err || (err == best_err && (code & 1) == 0) {
            best_err = err;
            best_code = code;
        }
    }
    sign | best_code
}

/// Build the 256-entry `float8_e4m3fn -> f32` lookup table.
#[must_use]
pub fn fp8_e4m3_lut() -> [f32; 256] {
    let mut lut = [0.0_f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = fp8_e4m3_to_f32(i as u8);
    }
    lut
}

/// Quantize a row-major BF16 weight matrix `[rows, cols]` together with its
/// checkpoint `qscale_weight` (`[rows, cols / 32]` FP32 power-of-two scales)
/// into `(qweight: Vec<u8>, scales_ue8m0: Vec<u8>)` in **MXFP8** format.
///
/// Matches `quantize_weight_to_mxfp8` from the reference loader: each 32-element
/// block is divided by its power-of-two scale, clamped to `[-448.0, 448.0]`, and
/// rounded to `float8_e4m3fn`.
///
/// # Errors
///
/// Returns an error string if dimensions are mismatched, not divisible by 32,
/// or any `qscale_weight` entry is not a valid positive normal power of two.
pub fn quantize_bf16_to_mxfp8_with_qscale(
    bf16_bytes: &[u8],
    qscale_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    if !cols.is_multiple_of(MX_BLOCK_SIZE) {
        return Err(format!(
            "MXFP8 cols={cols} is not divisible by {MX_BLOCK_SIZE}"
        ));
    }
    let blocks_per_row = cols / MX_BLOCK_SIZE;
    let total_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| "MXFP8 element count overflow".to_owned())?;
    let expected_bf16 = total_elems
        .checked_mul(2)
        .ok_or_else(|| "MXFP8 bf16 byte count overflow".to_owned())?;
    let total_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| "MXFP8 block count overflow".to_owned())?;
    let expected_scales = total_blocks
        .checked_mul(4)
        .ok_or_else(|| "MXFP8 scale byte count overflow".to_owned())?;
    if bf16_bytes.len() != expected_bf16 {
        return Err(format!(
            "MXFP8 bf16 byte length mismatch: got {}, expected {expected_bf16}",
            bf16_bytes.len()
        ));
    }
    if qscale_bytes.len() != expected_scales {
        return Err(format!(
            "MXFP8 qscale byte length mismatch: got {}, expected {expected_scales}",
            qscale_bytes.len()
        ));
    }

    let mut qweight = vec![0_u8; total_elems];
    let mut scales_ue8m0 = vec![0_u8; total_blocks];

    for b in 0..total_blocks {
        let s_off = b * 4;
        let s_f32 = f32::from_le_bytes([
            qscale_bytes[s_off],
            qscale_bytes[s_off + 1],
            qscale_bytes[s_off + 2],
            qscale_bytes[s_off + 3],
        ]);
        let Some(e8m0) = f32_pow2_to_ue8m0(s_f32) else {
            return Err(format!(
                "MXFP8 qscale_weight[{b}] = {s_f32:?} is not a positive power of two in E8M0 range"
            ));
        };
        scales_ue8m0[b] = e8m0;
        let inv_scale = 1.0_f32 / s_f32;
        let elem_base = b * MX_BLOCK_SIZE;
        for k in 0..MX_BLOCK_SIZE {
            let idx = elem_base + k;
            let w_bits = u16::from_le_bytes([bf16_bytes[idx * 2], bf16_bytes[idx * 2 + 1]]);
            let scaled = (bf16_to_f32(w_bits) * inv_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX);
            qweight[idx] = f32_to_fp8_e4m3(scaled);
        }
    }

    Ok((qweight, scales_ue8m0))
}

/// Quantize a single FP32 slice (`len` divisible by 32) into packed **MXFP4**
/// (`len / 2` bytes) + `UE8M0` scales (`len / 32` bytes), for synthetic unit
/// tests and CPU/GPU parity harnesses.
#[must_use]
pub fn quantize_f32_to_mxfp4(src: &[f32]) -> (Vec<u8>, Vec<u8>) {
    assert!(src.len().is_multiple_of(MX_BLOCK_SIZE));
    let n_blocks = src.len() / MX_BLOCK_SIZE;
    let mut packed = vec![0_u8; src.len() / 2];
    let mut scales = vec![0_u8; n_blocks];

    for b in 0..n_blocks {
        let block = &src[b * MX_BLOCK_SIZE..(b + 1) * MX_BLOCK_SIZE];
        let amax = block.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let (e8m0, inv_scale) = if amax == 0.0 {
            (127_u8, 1.0_f32)
        } else {
            // Choose smallest power-of-two scale s >= amax / 6.0 (E2M1 max = 6.0)
            let needed = (amax / 6.0_f32).max(f32::from_bits(1 << 23));
            let bits = needed.to_bits();
            let mut exp = (bits >> 23) & 0xff;
            if (bits & 0x7f_ffff) != 0 {
                exp = (exp + 1).min(254);
            }
            let e = exp.clamp(1, 254) as u8;
            (e, 1.0_f32 / ue8m0_to_f32(e))
        };
        scales[b] = e8m0;
        let out_base = b * MXFP4_BLOCK_BYTES;
        for pair in 0..MXFP4_BLOCK_BYTES {
            let lo = quantize_e2m1_scalar(block[pair * 2] * inv_scale);
            let hi = quantize_e2m1_scalar(block[pair * 2 + 1] * inv_scale);
            packed[out_base + pair] = (lo & 0x0f) | ((hi & 0x0f) << 4);
        }
    }
    (packed, scales)
}

#[inline]
fn quantize_e2m1_scalar(v: f32) -> u8 {
    let sign: u8 = if v.is_sign_negative() { 0x08 } else { 0 };
    let mag = v.abs().min(6.0);
    let mut best = 0_u8;
    let mut best_err = mag;
    for code in 1_u8..8 {
        let err = (mag - E2M1_LUT[usize::from(code)]).abs();
        if err < best_err || (err == best_err && (code & 1) == 0) {
            best_err = err;
            best = code;
        }
    }
    sign | best
}

/// Compute exact dot product of one packed **MXFP4** row (`cols / 2` weight
/// bytes, `cols / 32` `UE8M0` scale bytes) with `x: &[f32]` (`len == cols`).
#[must_use]
pub fn dot_mxfp4_row_f32(weight_row: &[u8], scale_row: &[u8], x: &[f32]) -> f32 {
    let cols = x.len();
    let n_blocks = cols / MX_BLOCK_SIZE;
    debug_assert_eq!(weight_row.len(), cols / 2);
    debug_assert_eq!(scale_row.len(), n_blocks);
    let mut acc = 0.0_f32;
    for b in 0..n_blocks {
        let scale = ue8m0_to_f32(scale_row[b]);
        let w_base = b * MXFP4_BLOCK_BYTES;
        let x_base = b * MX_BLOCK_SIZE;
        let mut blk_sum = 0.0_f32;
        for p in 0..MXFP4_BLOCK_BYTES {
            let byte = weight_row[w_base + p];
            let v0 = E2M1_LUT[usize::from(byte & 0x0f)];
            let v1 = E2M1_LUT[usize::from((byte >> 4) & 0x0f)];
            blk_sum = v0.mul_add(x[x_base + p * 2], blk_sum);
            blk_sum = v1.mul_add(x[x_base + p * 2 + 1], blk_sum);
        }
        acc = scale.mul_add(blk_sum, acc);
    }
    acc
}

/// Compute exact dot product of one **MXFP8** row (`cols` `E4M3FN` bytes,
/// `cols / 32` `UE8M0` scale bytes) with `x: &[f32]` (`len == cols`).
#[must_use]
pub fn dot_mxfp8_row_f32(weight_row: &[u8], scale_row: &[u8], x: &[f32], lut: &[f32; 256]) -> f32 {
    let cols = x.len();
    let n_blocks = cols / MX_BLOCK_SIZE;
    debug_assert_eq!(weight_row.len(), cols);
    debug_assert_eq!(scale_row.len(), n_blocks);
    let mut acc = 0.0_f32;
    for b in 0..n_blocks {
        let scale = ue8m0_to_f32(scale_row[b]);
        let base = b * MX_BLOCK_SIZE;
        let mut blk_sum = 0.0_f32;
        for k in 0..MX_BLOCK_SIZE {
            blk_sum = lut[usize::from(weight_row[base + k])].mul_add(x[base + k], blk_sum);
        }
        acc = scale.mul_add(blk_sum, acc);
    }
    acc
}

/// Compute exact dot product of one packed **BF16** row (`cols * 2` little-endian
/// bytes) with `x: &[f32]` (`len == cols`).
#[must_use]
pub fn dot_bf16_row_f32(weight_row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(weight_row_bytes.len(), x.len() * 2);
    let mut acc = 0.0_f32;
    for (i, &xv) in x.iter().enumerate() {
        let bits = u16::from_le_bytes([weight_row_bytes[i * 2], weight_row_bytes[i * 2 + 1]]);
        acc = bf16_to_f32(bits).mul_add(xv, acc);
    }
    acc
}

/// Tanh-clamped squared ReLU matching ML5's exact BF16 rounding point:
/// `c = bf16(clamp_scale * tanh(x / clamp_scale)); relu(c)^2`.
#[inline]
#[must_use]
pub fn clamped_relu2(x: f32, clamp_scale: f32) -> f32 {
    let clamped = if clamp_scale > 0.0 {
        round_bf16(clamp_scale * (x / clamp_scale).tanh())
    } else {
        round_bf16(x)
    };
    if clamped > 0.0 {
        clamped * clamped
    } else {
        0.0
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit test assertions")]
mod tests {
    use super::*;

    #[test]
    fn ue8m0_and_e2m1_roundtrip() {
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(128), 2.0);
        assert_eq!(ue8m0_to_f32(126), 0.5);
        assert_eq!(ue8m0_to_f32(0), f32::from_bits(0x0040_0000));
        assert!(ue8m0_to_f32(255).is_nan());
        assert_eq!(f32_pow2_to_ue8m0(0.25), Some(125));
        assert_eq!(f32_pow2_to_ue8m0(1.0), Some(127));
        assert_eq!(f32_pow2_to_ue8m0(1.5), None);
        assert_eq!(f32_pow2_to_ue8m0(-1.0), None);
        assert_eq!(f32_pow2_to_ue8m0(0.0), None);
    }

    #[test]
    fn fp8_e4m3_encode_decode_boundaries() {
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7e), 448.0);
        assert_eq!(fp8_e4m3_to_f32(0xfe), -448.0);
        assert!(fp8_e4m3_to_f32(0x7f).is_nan());
        assert!(fp8_e4m3_to_f32(0xff).is_nan());
        for code in 0_u8..=0xfe {
            if code == 0x7f {
                continue;
            }
            let f = fp8_e4m3_to_f32(code);
            let re = f32_to_fp8_e4m3(f);
            assert_eq!(re, code, "e4m3 roundtrip mismatch at {code:#x} ({f})");
        }
        assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7e);
        assert_eq!(f32_to_fp8_e4m3(-1000.0), 0xfe);
    }

    #[test]
    fn mxfp4_quant_and_dot_exact_on_representable_values() {
        let mut w = vec![0.0_f32; 64];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = E2M1_LUT[i % 16] * if i < 32 { 0.5 } else { 2.0 };
        }
        let (packed, scales) = quantize_f32_to_mxfp4(&w);
        assert_eq!(packed.len(), 32);
        assert_eq!(scales.len(), 2);
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.1).collect();
        let expected: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        let got = dot_mxfp4_row_f32(&packed, &scales, &x);
        assert!(
            (got - expected).abs() < 1e-4,
            "got={got} expected={expected}"
        );
    }

    #[test]
    fn mxfp8_quantize_with_qscale_and_dot() {
        let rows = 2;
        let cols = 64;
        let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
        let mut qscale_bytes = Vec::with_capacity(rows * (cols / 32) * 4);
        let mut expected_w = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let scale = if (r + b) % 2 == 0 { 0.25_f32 } else { 0.5_f32 };
                qscale_bytes.extend_from_slice(&scale.to_le_bytes());
                for k in 0..32 {
                    let val = ((k as f32) - 15.5) * scale;
                    bf16_bytes.extend_from_slice(&f32_to_bf16(val).to_le_bytes());
                    expected_w.push(bf16_to_f32(f32_to_bf16(val)));
                }
            }
        }
        let (qw, qs) =
            quantize_bf16_to_mxfp8_with_qscale(&bf16_bytes, &qscale_bytes, rows, cols).unwrap();
        let lut = fp8_e4m3_lut();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.05 - 1.0).collect();
        for r in 0..rows {
            let dot_q = dot_mxfp8_row_f32(
                &qw[r * cols..(r + 1) * cols],
                &qs[r * 2..(r + 1) * 2],
                &x,
                &lut,
            );
            let dot_bf = dot_bf16_row_f32(&bf16_bytes[r * cols * 2..(r + 1) * cols * 2], &x);
            assert!(
                (dot_q - dot_bf).abs() < 0.25,
                "row {r}: dot_q={dot_q} dot_bf={dot_bf}"
            );
        }
    }

    #[test]
    fn clamped_relu2_caps_outliers_and_zeroes_negatives() {
        assert_eq!(clamped_relu2(-5.0, 16.0), 0.0);
        assert_eq!(clamped_relu2(0.0, 16.0), 0.0);
        assert!((clamped_relu2(1e6, 16.0) - 256.0).abs() < 1e-4);
        let small = clamped_relu2(2.0, 16.0);
        let want = round_bf16(16.0 * (2.0_f32 / 16.0).tanh());
        assert_eq!(small, want * want);
    }
}
