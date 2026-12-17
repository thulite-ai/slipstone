//! Exact, safe-Rust GGML quantization decoders (`Q4_K`, `Q5_K`,
//! `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32`) and streaming host matrix loader for
//! `Nanbeige4.3-3B` and `DFlash2` GGUF files.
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
    reason = "GGML block geometry is validated at load before decoding fixed-size blocks"
)]

use std::io::{Read, Seek};

use crate::Refusal;
use crate::gdn::ptq1::{f16_to_f32, f32_to_f16};
use crate::inkling2::shape;
use crate::inkling2::weights::{GgmlType, GgufFile};

/// Super-block width for GGML K-quants (`Q4_K`, `Q5_K`, `Q6_K`).
pub const QK_K: usize = 256;

/// Block width for GGML `Q8_0`.
pub const QK8_0: usize = 32;

/// Encoded byte length of one GGML `Q4_K` super-block (`256` weights).
pub const GGML_Q4_K_BLOCK_BYTES: usize = 144;

/// Encoded byte length of one GGML `Q5_K` super-block (`256` weights).
pub const GGML_Q5_K_BLOCK_BYTES: usize = 176;

/// Encoded byte length of one GGML `Q6_K` super-block (`256` weights).
pub const GGML_Q6_K_BLOCK_BYTES: usize = 210;

/// Encoded byte length of one GGML `Q8_0` block (`32` weights).
pub const GGML_Q8_0_BLOCK_BYTES: usize = 34;

fn bad(detail: impl Into<String>) -> Refusal {
    shape("nanbeige quant", detail)
}

/// Supported GGML matrix quantization formats for `Nanbeige` and `DFlash2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlQuantKind {
    /// GGML `Q4_K` (`256` weights / `144` bytes).
    Q4K,
    /// GGML `Q5_K` (`256` weights / `176` bytes).
    Q5K,
    /// GGML `Q6_K` (`256` weights / `210` bytes).
    Q6K,
    /// GGML `Q8_0` (`32` weights / `34` bytes).
    Q8_0,
    /// IEEE-754 binary16 (`1` weight / `2` bytes).
    F16,
    /// Brain floating-point 16 (`1` weight / `2` bytes).
    Bf16,
    /// IEEE-754 binary32 (`1` weight / `4` bytes).
    F32,
}

impl GgmlQuantKind {
    /// Map a parsed [`GgmlType`] to [`GgmlQuantKind`].
    #[must_use]
    pub const fn from_ggml(t: GgmlType) -> Option<Self> {
        match t {
            GgmlType::Q4_K => Some(Self::Q4K),
            GgmlType::Q5_K => Some(Self::Q5K),
            GgmlType::Q6_K => Some(Self::Q6K),
            GgmlType::Q8_0 => Some(Self::Q8_0),
            GgmlType::F16 => Some(Self::F16),
            GgmlType::BF16 => Some(Self::Bf16),
            GgmlType::F32 => Some(Self::F32),
            _ => None,
        }
    }

    /// Elements per encoded block.
    #[must_use]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::Q4K | Self::Q5K | Self::Q6K => QK_K,
            Self::Q8_0 => QK8_0,
            Self::F16 | Self::Bf16 | Self::F32 => 1,
        }
    }

    /// Encoded bytes per block.
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => GGML_Q4_K_BLOCK_BYTES,
            Self::Q5K => GGML_Q5_K_BLOCK_BYTES,
            Self::Q6K => GGML_Q6_K_BLOCK_BYTES,
            Self::Q8_0 => GGML_Q8_0_BLOCK_BYTES,
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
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

/// Convert a BF16 bit pattern to `f32`.
#[inline]
#[must_use]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round an `f32` to BF16 (round-to-nearest-even).
#[inline]
#[must_use]
pub const fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        let mant = bits & 0x007F_FFFF;
        let top = (bits >> 16) as u16;
        return if mant != 0 { top | 0x0040 } else { top };
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

#[inline]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

/// Extract 6-bit sub-block `(scale, min)` from GGML `Q4_K` / `Q5_K` `scales[12]`.
#[inline]
#[must_use]
pub const fn scale_min_k4(j: usize, sc: &[u8]) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        let d = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        let m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        (d, m)
    }
}

/// Dequantize a single `Q4_K` super-block (`144` bytes -> `256` `f32` values).
pub fn dequant_block_q4_k(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= GGML_Q4_K_BLOCK_BYTES && out.len() >= QK_K);
    let d = f16_at(b, 0);
    let dmin = f16_at(b, 2);
    let sc = &b[4..16];
    let qs = &b[16..144];
    for j in 0..4 {
        let (s1, m1) = scale_min_k4(2 * j, sc);
        let (s2, m2) = scale_min_k4(2 * j + 1, sc);
        let d1 = d * f32::from(s1);
        let mm1 = dmin * f32::from(m1);
        let d2 = d * f32::from(s2);
        let mm2 = dmin * f32::from(m2);
        let base = 64 * j;
        for l in 0..32 {
            let q = qs[32 * j + l];
            out[base + l] = d1 * f32::from(q & 0xF) - mm1;
            out[base + 32 + l] = d2 * f32::from(q >> 4) - mm2;
        }
    }
}

/// Dequantize a single `Q5_K` super-block (`176` bytes -> `256` `f32` values).
pub fn dequant_block_q5_k(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= GGML_Q5_K_BLOCK_BYTES && out.len() >= QK_K);
    let d = f16_at(b, 0);
    let dmin = f16_at(b, 2);
    let sc = &b[4..16];
    let qh = &b[16..48];
    let qs = &b[48..176];
    for j in 0..4 {
        let (s1, m1) = scale_min_k4(2 * j, sc);
        let (s2, m2) = scale_min_k4(2 * j + 1, sc);
        let d1 = d * f32::from(s1);
        let mm1 = dmin * f32::from(m1);
        let d2 = d * f32::from(s2);
        let mm2 = dmin * f32::from(m2);
        let u1 = 1_u8 << (2 * j);
        let u2 = 2_u8 << (2 * j);
        let base = 64 * j;
        for l in 0..32 {
            let q = qs[32 * j + l];
            let h = qh[l];
            let lo = u16::from(q & 0xF) + if (h & u1) != 0 { 16 } else { 0 };
            let hi = u16::from(q >> 4) + if (h & u2) != 0 { 16 } else { 0 };
            out[base + l] = d1 * f32::from(lo) - mm1;
            out[base + 32 + l] = d2 * f32::from(hi) - mm2;
        }
    }
}

/// Dequantize a single `Q6_K` super-block (`210` bytes -> `256` `f32` values).
pub fn dequant_block_q6_k(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= GGML_Q6_K_BLOCK_BYTES && out.len() >= QK_K);
    let ql = &b[0..128];
    let qh = &b[128..192];
    let sc = &b[192..208];
    let d = f16_at(b, 208);
    let s = |i: usize| f32::from(sc[i] as i8);
    for n in 0..2 {
        for l in 0..32 {
            let is = l / 16;
            let a = ql[64 * n + l];
            let c = ql[64 * n + l + 32];
            let h = qh[32 * n + l];
            let q1 = (((a & 0xF) | ((h & 3) << 4)) as i8) - 32;
            let q2 = (((c & 0xF) | (((h >> 2) & 3) << 4)) as i8) - 32;
            let q3 = (((a >> 4) | (((h >> 4) & 3) << 4)) as i8) - 32;
            let q4 = (((c >> 4) | (((h >> 6) & 3) << 4)) as i8) - 32;
            let base = 128 * n + l;
            out[base] = d * s(8 * n + is) * f32::from(q1);
            out[base + 32] = d * s(8 * n + is + 2) * f32::from(q2);
            out[base + 64] = d * s(8 * n + is + 4) * f32::from(q3);
            out[base + 96] = d * s(8 * n + is + 6) * f32::from(q4);
        }
    }
}

/// Dequantize a single `Q8_0` block (`34` bytes -> `32` `f32` values).
pub fn dequant_block_q8_0(b: &[u8], out: &mut [f32]) {
    debug_assert!(b.len() >= GGML_Q8_0_BLOCK_BYTES && out.len() >= QK8_0);
    let d = f16_at(b, 0);
    for l in 0..QK8_0 {
        out[l] = d * f32::from(b[2 + l] as i8);
    }
}

/// Quantize a `32`-element slice into GGML `Q8_0` (`34` bytes). Used in tests.
#[must_use]
pub fn quantize_block_q8_0(x: &[f32; QK8_0]) -> [u8; GGML_Q8_0_BLOCK_BYTES] {
    let mut amax = 0.0_f32;
    for &v in x {
        amax = amax.max(v.abs());
    }
    let d = amax / 127.0;
    let d_f16 = f32_to_f16(d);
    let id = if d > 0.0 {
        1.0 / f16_to_f32(d_f16)
    } else {
        0.0
    };
    let mut out = [0_u8; GGML_Q8_0_BLOCK_BYTES];
    out[0..2].copy_from_slice(&d_f16.to_le_bytes());
    for i in 0..QK8_0 {
        let q = (x[i] * id).round().clamp(-127.0, 127.0) as i8;
        out[2 + i] = q as u8;
    }
    out
}

/// Dequantize a raw row of `cols` weights in format `kind` into `out[..cols]`.
///
/// # Errors
/// Returns [`Refusal::Shape`] if `raw.len()` or `out.len()` disagrees with
/// `(kind, cols)`.
pub fn dequant_row(
    kind: GgmlQuantKind,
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
        GgmlQuantKind::Q4K => {
            for (i, blk) in raw.chunks_exact(GGML_Q4_K_BLOCK_BYTES).enumerate() {
                dequant_block_q4_k(blk, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        GgmlQuantKind::Q5K => {
            for (i, blk) in raw.chunks_exact(GGML_Q5_K_BLOCK_BYTES).enumerate() {
                dequant_block_q5_k(blk, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        GgmlQuantKind::Q6K => {
            for (i, blk) in raw.chunks_exact(GGML_Q6_K_BLOCK_BYTES).enumerate() {
                dequant_block_q6_k(blk, &mut out[i * QK_K..(i + 1) * QK_K]);
            }
        }
        GgmlQuantKind::Q8_0 => {
            for (i, blk) in raw.chunks_exact(GGML_Q8_0_BLOCK_BYTES).enumerate() {
                dequant_block_q8_0(blk, &mut out[i * QK8_0..(i + 1) * QK8_0]);
            }
        }
        GgmlQuantKind::F16 => {
            for (dst, bytes) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
            }
        }
        GgmlQuantKind::Bf16 => {
            for (dst, bytes) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
            }
        }
        GgmlQuantKind::F32 => {
            for (dst, bytes) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            }
        }
    }
    Ok(())
}

/// Host-side raw GGML matrix holding exact file block bytes for GPU upload or
/// `f64`-accumulated CPU reference execution.
#[derive(Clone, Debug)]
pub struct GgmlQuantMatrix {
    /// GGML quantization kind.
    pub kind: GgmlQuantKind,
    /// Output rows (`ne[1]` in GGUF).
    pub rows: usize,
    /// Input columns (`ne[0]` in GGUF).
    pub cols: usize,
    /// Exact GGML block byte buffer (`rows * row_bytes(cols)`).
    pub bytes: Vec<u8>,
}

impl GgmlQuantMatrix {
    /// Construct and validate from raw GGML bytes.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if `cols` is not block-aligned or `bytes.len()`
    /// disagrees with `(kind, rows, cols)`.
    pub fn from_bytes(
        kind: GgmlQuantKind,
        rows: usize,
        cols: usize,
        bytes: Vec<u8>,
    ) -> Result<Self, Refusal> {
        let rb = kind.row_bytes(cols).ok_or_else(|| {
            bad(format!(
                "{kind:?}: cols {cols} not divisible by {}",
                kind.block_elems()
            ))
        })?;
        let need = rows
            .checked_mul(rb)
            .ok_or_else(|| bad("matrix byte length overflow"))?;
        if bytes.len() != need {
            return Err(bad(format!(
                "{kind:?} ({rows}x{cols}): got {} bytes, want {need}",
                bytes.len()
            )));
        }
        Ok(Self {
            kind,
            rows,
            cols,
            bytes,
        })
    }

    /// Stream a 2-D matrix tensor from an open [`GgufFile`] with exact shape
    /// verification (`rows == expected_rows`, `cols == expected_cols`).
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] on missing tensor, unsupported dtype, or
    /// mismatched dimensions.
    pub fn read_gguf<R: Read + Seek>(
        gguf: &mut GgufFile<R>,
        name: &str,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Self, Refusal> {
        let t = gguf.tensor(name).map_err(Refusal::from)?;
        let kind = GgmlQuantKind::from_ggml(t.ggml_type())
            .ok_or_else(|| bad(format!("{name}: unsupported GGML type {:?}", t.ggml_type())))?;
        let (rows_u64, cols_u64) = t.matrix();
        let rows = usize::try_from(rows_u64).map_err(|_| Refusal::Size)?;
        let cols = usize::try_from(cols_u64).map_err(|_| Refusal::Size)?;
        if rows != expected_rows || cols != expected_cols {
            return Err(bad(format!(
                "{name}: shape ({rows}, {cols}) != expected ({expected_rows}, {expected_cols})"
            )));
        }
        let bytes = gguf.read_tensor_bytes(name).map_err(Refusal::from)?;
        Self::from_bytes(kind, rows, cols, bytes)
    }

    /// Byte stride of a single row.
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        (self.cols / self.kind.block_elems()) * self.kind.block_bytes()
    }

    /// Dequantize row `r` into `out[..self.cols]`.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if `r >= self.rows` or `out.len() != self.cols`.
    pub fn dequant_row_into(&self, r: usize, out: &mut [f32]) -> Result<(), Refusal> {
        if r >= self.rows {
            return Err(bad(format!("row {r} >= {}", self.rows)));
        }
        let rb = self.row_bytes();
        dequant_row(self.kind, &self.bytes[r * rb..(r + 1) * rb], self.cols, out)
    }

    /// Exact `f64`-accumulated matrix-vector product `y = W * x`.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if `x.len() != self.cols`.
    pub fn gemv_f64(&self, x: &[f32]) -> Result<Vec<f32>, Refusal> {
        if x.len() != self.cols {
            return Err(bad(format!("gemv x len {} != cols {}", x.len(), self.cols)));
        }
        let mut out = vec![0.0_f32; self.rows];
        let mut row_buf = vec![0.0_f32; self.cols];
        for r in 0..self.rows {
            self.dequant_row_into(r, &mut row_buf)?;
            let mut acc = 0.0_f64;
            for c in 0..self.cols {
                acc += f64::from(row_buf[c]) * f64::from(x[c]);
            }
            out[r] = acc as f32;
        }
        Ok(out)
    }
}

/// Stream a 1-D or flat `F32` / `F16` / `BF16` tensor (such as RMSNorm weights
/// or DFlash2 `conv_base`) from a [`GgufFile`] into `Vec<f32>`.
///
/// # Errors
/// Returns [`Refusal::Shape`] if element count or type is invalid.
pub fn read_gguf_f32_vec<R: Read + Seek>(
    gguf: &mut GgufFile<R>,
    name: &str,
    expected_elems: usize,
) -> Result<Vec<f32>, Refusal> {
    let t = gguf.tensor(name).map_err(Refusal::from)?;
    let kind = GgmlQuantKind::from_ggml(t.ggml_type())
        .ok_or_else(|| bad(format!("{name}: unsupported dtype {:?}", t.ggml_type())))?;
    let elems = usize::try_from(t.elements()).map_err(|_| Refusal::Size)?;
    if elems != expected_elems {
        return Err(bad(format!(
            "{name}: elements {elems} != expected {expected_elems}"
        )));
    }
    let raw = gguf.read_tensor_bytes(name).map_err(Refusal::from)?;
    let mut out = vec![0.0_f32; elems];
    dequant_row(kind, &raw, elems, &mut out)?;
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit test assertions")]
mod tests {
    use super::*;

    #[test]
    fn q5_k_matches_ggml_bit_layout() {
        // Construct one Q5_K block (176 bytes):
        // d = 1.0, dmin = 0.5, scales: sub-block j has s_j = j + 1, m_j = j.
        let mut blk = [0_u8; GGML_Q5_K_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        blk[2..4].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        // Pack scales[0..12] so scale_min_k4(k) = (k+1, k) for k=0..8
        // k=0..4: sc[k] low6 = k+1, sc[k+4] low6 = k
        // k=4..8: d = (sc[k+4]&0xF) | ((sc[k-4]>>6)<<4), m = (sc[k+4]>>4) | ((sc[k]>>6)<<4)
        let mut sc = [0_u8; 12];
        for k in 0..4 {
            sc[k] = (k as u8 + 1) & 63;
            sc[k + 4] = (k as u8) & 63;
        }
        for k in 4..8 {
            let d = (k as u8) + 1;
            let m = k as u8;
            sc[k + 4] = (d & 0xF) | ((m & 0xF) << 4);
            sc[k - 4] |= (d >> 4) << 6;
            sc[k] |= (m >> 4) << 6;
        }
        blk[4..16].copy_from_slice(&sc);
        // Set qh and qs with distinct patterns
        for l in 0..32 {
            blk[16 + l] = ((l * 37 + 11) & 0xFF) as u8;
        }
        for i in 0..128 {
            blk[48 + i] = ((i * 19 + 7) & 0xFF) as u8;
        }

        let mut out = [0.0_f32; QK_K];
        dequant_block_q5_k(&blk, &mut out);

        for j in 0..4 {
            let s1 = f32::from(2 * j as u8 + 1);
            let m1 = 0.5 * f32::from(2 * j as u8);
            let s2 = f32::from(2 * j as u8 + 2);
            let m2 = 0.5 * f32::from(2 * j as u8 + 1);
            let u1 = 1_u8 << (2 * j);
            let u2 = 2_u8 << (2 * j);
            for l in 0..32 {
                let q = blk[48 + 32 * j + l];
                let h = blk[16 + l];
                let lo = u16::from(q & 0xF) + if (h & u1) != 0 { 16 } else { 0 };
                let hi = u16::from(q >> 4) + if (h & u2) != 0 { 16 } else { 0 };
                assert!((out[64 * j + l] - (s1 * f32::from(lo) - m1)).abs() < 1e-6);
                assert!((out[64 * j + 32 + l] - (s2 * f32::from(hi) - m2)).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn q8_0_roundtrip_and_gemv_exact() {
        let mut src = [0.0_f32; QK8_0];
        for (i, v) in src.iter_mut().enumerate() {
            *v = (i as f32 - 16.0) * 0.125;
        }
        let blk = quantize_block_q8_0(&src);
        let mut dec = [0.0_f32; QK8_0];
        dequant_block_q8_0(&blk, &mut dec);
        for i in 0..QK8_0 {
            assert!((src[i] - dec[i]).abs() < 0.02, "i={i}");
        }
        let mat = GgmlQuantMatrix::from_bytes(GgmlQuantKind::Q8_0, 1, QK8_0, blk.to_vec()).unwrap();
        let x: Vec<f32> = (0..QK8_0).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let y = mat.gemv_f64(&x).unwrap();
        let want: f64 = dec
            .iter()
            .zip(&x)
            .map(|(&w, &xv)| f64::from(w) * f64::from(xv))
            .sum();
        assert!((y[0] - want as f32).abs() < 1e-6);
    }
}
