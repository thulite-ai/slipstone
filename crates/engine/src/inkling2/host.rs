//! Host-side weight and cache formats for the Inkling2 kernels: bfloat16,
//! E4M3 and E2M1 decoders, the affine `q8_0` (MLX affine 8-bit, groups of 64)
//! matrices and NVFP4 matrices.
#![forbid(unsafe_code)]

use super::{NVFP4_BLOCK, NVFP4_PER_WORD, Q8_GROUP, exact_len, shape};
use crate::Refusal;

/// The magnitudes of the eight E2M1 codes `0b0000..=0b0111` (the sign is
/// bit 3).
const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The largest finite E2M1 magnitude.
const E2M1_MAX: f32 = 6.0;

/// The largest finite E4M3 magnitude.
const E4M3_MAX: f32 = 448.0;

/// The E4M3 magnitude code that is NaN (`0x7f`, and `0xff` with the sign).
const E4M3_NAN_MAGNITUDE: u8 = 0x7f;

/// Decode one E2M1 (FP4) code (the low four bits of `code`).
#[must_use]
pub fn e2m1_to_f32(code: u8) -> f32 {
    let magnitude = E2M1_MAGNITUDES
        .get(usize::from(code & 0x7))
        .copied()
        .unwrap_or(0.0);
    if code & 0x8 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// Decode one E4M3 (`float8_e4m3fn`) byte: bias 7, subnormals, `0x7f` and
/// `0xff` NaN, no infinities.
#[must_use]
pub fn e4m3_to_f32(byte: u8) -> f32 {
    let magnitude = byte & 0x7f;
    let value = if magnitude == E4M3_NAN_MAGNITUDE {
        f32::NAN
    } else {
        let exponent = magnitude >> 3;
        let mantissa = f32::from(magnitude & 0x7);
        if exponent == 0 {
            mantissa * 2.0_f32.powi(-9)
        } else {
            (1.0 + mantissa / 8.0) * 2.0_f32.powi(i32::from(exponent).saturating_sub(7))
        }
    };
    if byte & 0x80 == 0 { value } else { -value }
}

/// Widen a bfloat16 to `f32` (exact).
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round an `f32` to the nearest bfloat16 (ties to even; NaN stays NaN).
#[must_use]
pub fn f32_to_bf16(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    let rounding = 0x7fff_u32.wrapping_add((bits >> 16) & 1);
    u16::try_from(bits.wrapping_add(rounding) >> 16).unwrap_or(0x7fc0)
}

/// The nearest E4M3 code (positive, finite) to `target >= 0`.
fn nearest_e4m3(target: f32) -> u8 {
    let mut best = (0_u8, f32::INFINITY);
    for code in 0..E4M3_NAN_MAGNITUDE {
        let distance = (e4m3_to_f32(code) - target).abs();
        if distance < best.1 {
            best = (code, distance);
        }
    }
    best.0
}

/// The nearest E2M1 code to `value` (saturating at +-6).
fn nearest_e2m1(value: f32) -> u8 {
    let magnitude = value.abs().min(E2M1_MAX);
    let mut best = (0_u8, f32::INFINITY);
    for (code, &m) in (0_u8..).zip(E2M1_MAGNITUDES.iter()) {
        let distance = (m - magnitude).abs();
        if distance < best.1 {
            best = (code, distance);
        }
    }
    if value.is_sign_negative() && best.0 != 0 {
        best.0 | 0x8
    } else {
        best.0
    }
}

/// `value` rounded to the nearest of `0..=255` (NaN to 0).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "rounded and clamped to 0..=255 first, so the cast is exact"
)]
fn byte_level(value: f32) -> u8 {
    if value.is_nan() {
        return 0;
    }
    value.round().clamp(0.0, 255.0) as u8
}

/// A `q8_0` (MLX affine 8-bit, group 64) matrix on the host: `rows x k`, `k`
/// a multiple of 64; `q` row-major one byte per weight; `scales` and
/// `biases` bfloat16, one per group. A KV cache is one too: one row per
/// (KV head, position), 128 wide.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q8HostMatrix {
    rows: usize,
    k: usize,
    q: Vec<u8>,
    scales: Vec<u16>,
    biases: Vec<u16>,
}

impl Q8HostMatrix {
    fn check_shape(rows: usize, k: usize) -> Result<usize, Refusal> {
        if rows == 0 || k == 0 || !k.is_multiple_of(Q8_GROUP) {
            return Err(shape(
                "q8_0",
                format!("{rows} x {k}: both nonzero and k a multiple of 64"),
            ));
        }
        rows.checked_mul(k).ok_or(Refusal::Size)
    }

    /// A matrix from its parts.
    ///
    /// # Errors
    ///
    /// `Shape` for a bad shape or a part of the wrong length.
    pub fn new(
        rows: usize,
        k: usize,
        q: Vec<u8>,
        scales: Vec<u16>,
        biases: Vec<u16>,
    ) -> Result<Q8HostMatrix, Refusal> {
        let elements = Q8HostMatrix::check_shape(rows, k)?;
        exact_len("q8_0", "weights", Some(elements), q.len())?;
        exact_len(
            "q8_0",
            "scales",
            elements.checked_div(Q8_GROUP),
            scales.len(),
        )?;
        exact_len(
            "q8_0",
            "biases",
            elements.checked_div(Q8_GROUP),
            biases.len(),
        )?;
        Ok(Q8HostMatrix {
            rows,
            k,
            q,
            scales,
            biases,
        })
    }

    /// Quantize a row-major `rows x k` matrix: per group, bias = min and
    /// scale = (max - min) / 255, both rounded to bfloat16 first, then each
    /// `q = round((w - bias) / scale)`.
    ///
    /// # Errors
    ///
    /// As [`Q8HostMatrix::new`].
    pub fn quantize(rows: usize, k: usize, weights: &[f32]) -> Result<Q8HostMatrix, Refusal> {
        let elements = Q8HostMatrix::check_shape(rows, k)?;
        exact_len("q8_0", "weights", Some(elements), weights.len())?;
        let mut q = Vec::with_capacity(elements);
        let mut scales = Vec::new();
        let mut biases = Vec::new();
        for group in weights.as_chunks::<Q8_GROUP>().0 {
            let lo = group.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let bias = f32_to_bf16(lo);
            let scale = f32_to_bf16(((hi - lo) / 255.0).max(f32::MIN_POSITIVE));
            let (b, s) = (bf16_to_f32(bias), bf16_to_f32(scale));
            for &w in group {
                q.push(byte_level((w - b) / s));
            }
            scales.push(scale);
            biases.push(bias);
        }
        Q8HostMatrix::new(rows, k, q, scales, biases)
    }

    /// The dequantized row-major matrix (`scale * q + bias`), in `f64`.
    #[must_use]
    pub fn dequantize(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.q.len());
        for ((group, &s), &b) in self
            .q
            .as_chunks::<Q8_GROUP>()
            .0
            .iter()
            .zip(&self.scales)
            .zip(&self.biases)
        {
            let (s, b) = (f64::from(bf16_to_f32(s)), f64::from(bf16_to_f32(b)));
            out.extend(group.iter().map(|&q| s * f64::from(q) + b));
        }
        out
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

    /// The weight bytes.
    #[must_use]
    pub fn q(&self) -> &[u8] {
        &self.q
    }

    /// The bfloat16 scales.
    #[must_use]
    pub fn scales(&self) -> &[u16] {
        &self.scales
    }

    /// The bfloat16 biases.
    #[must_use]
    pub fn biases(&self) -> &[u16] {
        &self.biases
    }
}

/// An NVFP4 matrix on the host: `rows x k`, `k` a multiple of 16; `packed`
/// row-major with eight E2M1 codes per little-endian word (column `c` at
/// bits `4 * (c % 8)` of word `c / 8`), one E4M3 scale per 16 columns of a
/// row, and one `f32` global scale.
#[derive(Clone, Debug, PartialEq)]
pub struct Nvfp4HostMatrix {
    rows: usize,
    k: usize,
    packed: Vec<u32>,
    scales: Vec<u8>,
    global_scale: f32,
}

impl Nvfp4HostMatrix {
    fn check_shape(rows: usize, k: usize) -> Result<usize, Refusal> {
        if rows == 0 || k == 0 || !k.is_multiple_of(NVFP4_BLOCK) {
            return Err(shape(
                "nvfp4",
                format!("{rows} x {k}: both nonzero and k a multiple of 16"),
            ));
        }
        rows.checked_mul(k).ok_or(Refusal::Size)
    }

    /// A matrix from its parts.
    ///
    /// # Errors
    ///
    /// `Shape` for a bad shape or a part of the wrong length.
    pub fn new(
        rows: usize,
        k: usize,
        packed: Vec<u32>,
        scales: Vec<u8>,
        global_scale: f32,
    ) -> Result<Nvfp4HostMatrix, Refusal> {
        let elements = Nvfp4HostMatrix::check_shape(rows, k)?;
        exact_len(
            "nvfp4",
            "packed words",
            elements.checked_div(NVFP4_PER_WORD),
            packed.len(),
        )?;
        exact_len(
            "nvfp4",
            "scales",
            elements.checked_div(NVFP4_BLOCK),
            scales.len(),
        )?;
        Ok(Nvfp4HostMatrix {
            rows,
            k,
            packed,
            scales,
            global_scale,
        })
    }

    /// Quantize a row-major `rows x k` matrix: the global scale maps the
    /// matrix's largest magnitude onto `6 * 448` (E2M1's and E4M3's
    /// largest), each block of 16 takes the E4M3 scale nearest its own
    /// largest magnitude over 6, and each weight the nearest E2M1 code.
    ///
    /// # Errors
    ///
    /// As [`Nvfp4HostMatrix::new`].
    pub fn quantize(rows: usize, k: usize, weights: &[f32]) -> Result<Nvfp4HostMatrix, Refusal> {
        let elements = Nvfp4HostMatrix::check_shape(rows, k)?;
        exact_len("nvfp4", "weights", Some(elements), weights.len())?;
        let amax = weights.iter().fold(0.0_f32, |m, w| m.max(w.abs()));
        let global_scale = if amax > 0.0 {
            amax / (E2M1_MAX * E4M3_MAX)
        } else {
            1.0
        };
        let mut packed = Vec::with_capacity(elements.checked_div(NVFP4_PER_WORD).unwrap_or(0));
        let mut scales = Vec::new();
        for block in weights.as_chunks::<NVFP4_BLOCK>().0 {
            let block_max = block.iter().fold(0.0_f32, |m, w| m.max(w.abs()));
            let code = nearest_e4m3(block_max / E2M1_MAX / global_scale);
            let step = e4m3_to_f32(code) * global_scale;
            scales.push(code);
            for half in block.as_chunks::<NVFP4_PER_WORD>().0 {
                let mut word = 0_u32;
                for (shift, &w) in (0_u32..).step_by(4).zip(half) {
                    let nibble = if step > 0.0 {
                        nearest_e2m1(w / step)
                    } else {
                        0
                    };
                    word |= u32::from(nibble) << shift;
                }
                packed.push(word);
            }
        }
        Nvfp4HostMatrix::new(rows, k, packed, scales, global_scale)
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

    /// The packed E2M1 words.
    #[must_use]
    pub fn packed(&self) -> &[u32] {
        &self.packed
    }

    /// The E4M3 block scales.
    #[must_use]
    pub fn scales(&self) -> &[u8] {
        &self.scales
    }

    /// The global scale.
    #[must_use]
    pub const fn global_scale(&self) -> f32 {
        self.global_scale
    }
}
