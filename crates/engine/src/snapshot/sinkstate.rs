//! `SinkState` adaptive low-rank SVD compression for Gated DeltaNet recurrent states.
//!
//! Each `d x d` (`128 x 128`) recurrent state matrix is analyzed with deterministic
//! normalized Halko-Martinsson-Tropp (HMT) subspace iteration (`q = 1`) and exact
//! `f64` cyclic Jacobi eigendecomposition of the projected Gram matrix `B B^T`.
//!
//! - Exact all-zero heads encode to 1 byte (`TAG_ZERO`).
//! - Low-rank heads meeting the target Frobenius energy (`99.9%` balanced / `99.7%`
//!   compact, verified after `f16` factor rounding within `+5e-4` slack) encode as
//!   `sigma: [f32; r]` plus unit-norm `U_r, V_r` in IEEE-754 `f16` (`|entry| <= 1.0`,
//!   mathematically immune to `f16` overflow).
//! - Genuinely high-rank heads whose SVD would not beat dense quantization fall back
//!   to per-row symmetric `INT8` with `f32` row scales (`3.88x` floor at `d = 128`).
//! - Lossless mode (or any head with non-finite entries) encodes bit-exact `f32` via
//!   byte-plane transpose + LZ.

use crate::gdn::ptq1::{f16_to_f32, f32_to_f16};

use super::lz::{compress_block, decompress_block, transpose_f32_planes, untranspose_f32_planes};
use super::{CodecProfile, SnapshotError};

const TAG_ZERO: u8 = 0;
const TAG_RAW_F32: u8 = 1;
const TAG_DENSE_INT8: u8 = 2;
const TAG_LOW_RANK_F16: u8 = 3;

const HMT_SEED: u64 = 0x5349_4E4B_5354_4154; // "SINKSTAT"
const HMT_OVERSAMPLE: usize = 8;

/// Summary counters collected across all encoded GDN heads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SinkStateStats {
    /// Heads with identically zero recurrent state.
    pub zero_heads: usize,
    /// Heads encoded with adaptive low-rank SVD (`U_r diag(sigma) V_r^T`).
    pub low_rank_heads: usize,
    /// Heads that fell back to dense per-row symmetric `INT8`.
    pub dense_int8_heads: usize,
    /// Heads encoded losslessly as raw `f32` (lossless profile or non-finite input).
    pub raw_heads: usize,
    /// Sum of chosen ranks across `low_rank_heads`.
    pub rank_sum: usize,
    /// Maximum chosen rank across `low_rank_heads`.
    pub max_rank: usize,
}

fn corrupt(msg: &'static str) -> SnapshotError {
    SnapshotError::Corrupt(msg)
}

#[inline]
const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Generate a deterministic Rademacher test matrix `omega[row * cols + col]` in `{-1, +1}`.
#[allow(
    clippy::arithmetic_side_effects,
    reason = "rows * cols is small and bounded by caller"
)]
pub(crate) fn deterministic_rademacher(rows: usize, cols: usize, seed_mix: u64) -> Vec<f64> {
    let mut state = HMT_SEED ^ seed_mix;
    let total = rows * cols;
    let mut out = vec![0.0_f64; total];
    let mut bits = 0_u64;
    let mut avail = 0_u32;
    for slot in &mut out {
        if avail == 0 {
            bits = splitmix64(&mut state);
            avail = 64;
        }
        *slot = if (bits & 1) == 0 { 1.0 } else { -1.0 };
        bits >>= 1;
        avail -= 1;
    }
    out
}

/// Orthonormalize the `cols` column vectors (each of length `rows`, stored
/// column-major: column `c` occupies `mat[c * rows .. (c + 1) * rows]`) in place
/// via twice-iterated Modified Gram-Schmidt, dropping linearly dependent columns
/// whose norm falls below `1e-12`. Returns the surviving orthonormal column count.
#[allow(
    clippy::arithmetic_side_effects,
    reason = "column slices are bounded by cols * rows"
)]
pub(crate) fn orthonormalize_cols_cm(mat: &mut [f64], rows: usize, cols: usize) -> usize {
    let mut kept = 0_usize;
    for c in 0..cols {
        let src_start = c * rows;
        let dst_start = kept * rows;
        if kept != c {
            for r in 0..rows {
                if let Some(&v) = mat.get(src_start + r)
                    && let Some(slot) = mat.get_mut(dst_start + r)
                {
                    *slot = v;
                }
            }
        }
        // Two passes of Modified Gram-Schmidt ensure near-machine-precision orthogonality.
        for _pass in 0..2 {
            for prev in 0..kept {
                let p_start = prev * rows;
                let mut dot = 0.0_f64;
                for r in 0..rows {
                    let a = mat.get(p_start + r).copied().unwrap_or(0.0);
                    let b = mat.get(dst_start + r).copied().unwrap_or(0.0);
                    dot += a * b;
                }
                for r in 0..rows {
                    let a = mat.get(p_start + r).copied().unwrap_or(0.0);
                    if let Some(slot) = mat.get_mut(dst_start + r) {
                        *slot -= dot * a;
                    }
                }
            }
        }
        let mut norm_sq = 0.0_f64;
        for r in 0..rows {
            let v = mat.get(dst_start + r).copied().unwrap_or(0.0);
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm.is_finite() && norm > 1e-12 {
            let inv = 1.0 / norm;
            for r in 0..rows {
                if let Some(slot) = mat.get_mut(dst_start + r) {
                    *slot *= inv;
                }
            }
            kept += 1;
        }
    }
    kept
}

/// Exact cyclic Jacobi eigendecomposition of an `n x n` real symmetric matrix
/// `a` (row-major). Returns `(eigenvalues, eigenvectors_cm)` sorted descending by
/// eigenvalue, where eigenvector `k` occupies `eigenvectors_cm[k * n .. (k + 1) * n]`.
#[allow(
    clippy::arithmetic_side_effects,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "standard Golub-Van Loan notation for cyclic Jacobi eigendecomposition"
)]
pub(crate) fn symmetric_jacobi_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut a = a_in.to_vec();
    // V stored column-major: column k is V[k * n .. (k + 1) * n].
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        if let Some(slot) = v.get_mut(i * n + i) {
            *slot = 1.0;
        }
    }
    let diag_scale = (0..n)
        .map(|i| a.get(i * n + i).copied().unwrap_or(0.0).abs())
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let tol = 1e-13 * diag_scale;

    for _sweep in 0..24 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a.get(p * n + q).copied().unwrap_or(0.0);
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= tol {
                    continue;
                }
                let app = a.get(p * n + p).copied().unwrap_or(0.0);
                let aqq = a.get(q * n + q).copied().unwrap_or(0.0);
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;

                if let Some(slot) = a.get_mut(p * n + p) {
                    *slot = app - t * apq;
                }
                if let Some(slot) = a.get_mut(q * n + q) {
                    *slot = aqq + t * apq;
                }
                if let Some(slot) = a.get_mut(p * n + q) {
                    *slot = 0.0;
                }
                if let Some(slot) = a.get_mut(q * n + p) {
                    *slot = 0.0;
                }

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a.get(r * n + p).copied().unwrap_or(0.0);
                    let arq = a.get(r * n + q).copied().unwrap_or(0.0);
                    let np = c * arp - s * arq;
                    let nq = s * arp + c * arq;
                    if let Some(slot) = a.get_mut(r * n + p) {
                        *slot = np;
                    }
                    if let Some(slot) = a.get_mut(p * n + r) {
                        *slot = np;
                    }
                    if let Some(slot) = a.get_mut(r * n + q) {
                        *slot = nq;
                    }
                    if let Some(slot) = a.get_mut(q * n + r) {
                        *slot = nq;
                    }
                }

                let vp_base = p * n;
                let vq_base = q * n;
                for r in 0..n {
                    let vrp = v.get(vp_base + r).copied().unwrap_or(0.0);
                    let vrq = v.get(vq_base + r).copied().unwrap_or(0.0);
                    if let Some(slot) = v.get_mut(vp_base + r) {
                        *slot = c * vrp - s * vrq;
                    }
                    if let Some(slot) = v.get_mut(vq_base + r) {
                        *slot = s * vrp + c * vrq;
                    }
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        let ei = a.get(i * n + i).copied().unwrap_or(0.0);
        let ej = a.get(j * n + j).copied().unwrap_or(0.0);
        ej.total_cmp(&ei)
    });

    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0_f64; n * n];
    for (dst_c, &src_c) in order.iter().enumerate() {
        evals.push(a.get(src_c * n + src_c).copied().unwrap_or(0.0));
        let src_base = src_c * n;
        let dst_base = dst_c * n;
        for r in 0..n {
            if let Some(&val) = v.get(src_base + r)
                && let Some(slot) = evecs.get_mut(dst_base + r)
            {
                *slot = val;
            }
        }
    }
    (evals, evecs)
}

fn push_raw_f32(out: &mut Vec<u8>, raw_bytes: &[u8]) -> Result<(), SnapshotError> {
    let transposed = transpose_f32_planes(raw_bytes)?;
    let lz = compress_block(&transposed);
    out.push(TAG_RAW_F32);
    let len_u32 = u32::try_from(lz.len()).map_err(|_| corrupt("raw f32 lz length overflow"))?;
    out.extend_from_slice(&len_u32.to_le_bytes());
    out.extend_from_slice(&lz);
    Ok(())
}

#[allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "row indices are bounded by d and quantized i8 values are clamped to [-127, 127]"
)]
fn try_push_dense_int8(out: &mut Vec<u8>, s: &[f32], d: usize) -> bool {
    let start = out.len();
    out.push(TAG_DENSE_INT8);
    for row in 0..d {
        let base = row * d;
        let slice = s.get(base..base + d).unwrap_or(&[]);
        let amax = slice.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        if !scale.is_finite()
            || !inv.is_finite()
            || !(127.0_f32 * scale).is_finite()
            || (amax > 0.0 && (scale == 0.0 || inv == 0.0))
        {
            out.truncate(start);
            return false;
        }
        out.extend_from_slice(&scale.to_le_bytes());
        for &v in slice {
            let scaled = v * inv;
            if !scaled.is_finite() {
                out.truncate(start);
                return false;
            }
            let q = scaled.round_ties_even().clamp(-127.0, 127.0) as i8;
            out.push(q.to_le_bytes()[0]);
        }
    }
    true
}

/// Compute `out_cm = A * B_cm` where `A` is `[m, n]` row-major and `B_cm` is
/// `[n, cols]` column-major, writing `[m, cols]` column-major.
#[allow(
    clippy::arithmetic_side_effects,
    reason = "matrix indices are bounded by caller dimensions"
)]
fn matmul_rm_cm(a: &[f64], m: usize, n: usize, b_cm: &[f64], cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * cols];
    for c in 0..cols {
        let b_col = b_cm.get(c * n..(c + 1) * n).unwrap_or(&[]);
        let dst_col = out.get_mut(c * m..(c + 1) * m).unwrap_or(&mut []);
        for (r, dst) in dst_col.iter_mut().enumerate() {
            let a_row = a.get(r * n..(r + 1) * n).unwrap_or(&[]);
            let mut acc = 0.0_f64;
            for (&av, &bv) in a_row.iter().zip(b_col) {
                acc += av * bv;
            }
            *dst = acc;
        }
    }
    out
}

/// Compute `out_cm = A^T * B_cm` where `A` is `[m, n]` row-major and `B_cm` is
/// `[m, cols]` column-major, writing `[n, cols]` column-major.
#[allow(
    clippy::arithmetic_side_effects,
    reason = "matrix indices are bounded by caller dimensions"
)]
fn matmul_rm_t_cm(a: &[f64], m: usize, n: usize, b_cm: &[f64], cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; n * cols];
    for c in 0..cols {
        let b_col = b_cm.get(c * m..(c + 1) * m).unwrap_or(&[]);
        let dst_col = out.get_mut(c * n..(c + 1) * n).unwrap_or(&mut []);
        for (r, &bv) in b_col.iter().enumerate() {
            let a_row = a.get(r * n..(r + 1) * n).unwrap_or(&[]);
            for (dst, &av) in dst_col.iter_mut().zip(a_row) {
                *dst += av * bv;
            }
        }
    }
    out
}

struct LowRankFactors {
    rank: usize,
    sigmas: Vec<f32>,
    u_f16: Vec<u16>,
    v_f16: Vec<u16>,
}

#[allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "standard HMT randomized SVD notation; bounds are verified against d <= 512"
)]
fn try_low_rank_svd(
    s_f32: &[f32],
    d: usize,
    r_max: usize,
    energy_target: f64,
    dense_bytes: usize,
) -> Option<LowRankFactors> {
    let max_abs = s_f32.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    if !(max_abs.is_finite() && max_abs > 0.0) {
        return None;
    }
    let inv_scale = 1.0_f64 / f64::from(max_abs);
    let mut s_norm = Vec::with_capacity(d * d);
    let mut total_e = 0.0_f64;
    for &v in s_f32 {
        let x = f64::from(v) * inv_scale;
        total_e += x * x;
        s_norm.push(x);
    }
    if !(total_e.is_finite() && total_e > 0.0) {
        return None;
    }

    let k_sketch = (r_max + HMT_OVERSAMPLE).min(d);
    let omega = deterministic_rademacher(d, k_sketch, d as u64);
    let mut y = matmul_rm_cm(&s_norm, d, d, &omega, k_sketch);
    let m0 = orthonormalize_cols_cm(&mut y, d, k_sketch);
    if m0 == 0 {
        return None;
    }
    // One power iteration (`q = 1`) sharpens singular-value separation dramatically.
    let mut z = matmul_rm_t_cm(&s_norm, d, d, &y, m0);
    let m1 = orthonormalize_cols_cm(&mut z, d, m0);
    if m1 == 0 {
        return None;
    }
    let mut q = matmul_rm_cm(&s_norm, d, d, &z, m1);
    let m = orthonormalize_cols_cm(&mut q, d, m1);
    if m == 0 {
        return None;
    }

    // B_T = S^T * Q ([d, m] column-major) => B = Q^T * S ([m, d] row-major, row i is col i of B_T).
    let b_t = matmul_rm_t_cm(&s_norm, d, d, &q, m);

    // Symmetric Gram matrix G = B * B^T ([m, m] row-major).
    let mut g = vec![0.0_f64; m * m];
    for i in 0..m {
        let bi = b_t.get(i * d..(i + 1) * d).unwrap_or(&[]);
        for j in i..m {
            let bj = b_t.get(j * d..(j + 1) * d).unwrap_or(&[]);
            let mut dot = 0.0_f64;
            for (&a, &b) in bi.iter().zip(bj) {
                dot += a * b;
            }
            if let Some(slot) = g.get_mut(i * m + j) {
                *slot = dot;
            }
            if let Some(slot) = g.get_mut(j * m + i) {
                *slot = dot;
            }
        }
    }

    let (evals, evecs) = symmetric_jacobi_eigen(&g, m);
    let cap_rank = r_max.min(m);
    let mut captured = 0.0_f64;
    let mut chosen = 0_usize;
    for (idx, &lam) in evals.iter().take(cap_rank).enumerate() {
        if lam <= 0.0 || !lam.is_finite() {
            break;
        }
        captured += lam;
        chosen = idx + 1;
        if captured >= energy_target * total_e {
            break;
        }
    }
    if chosen == 0 || captured < energy_target * total_e {
        return None;
    }

    // Check byte break-even against dense per-row INT8 (`TAG_DENSE_INT8`).
    let low_rank_bytes = 3 + chosen * (4 + 4 * d);
    if low_rank_bytes >= dense_bytes {
        return None;
    }

    let mut sigmas = Vec::with_capacity(chosen);
    let mut u_f16 = Vec::with_capacity(chosen * d);
    let mut v_f16 = Vec::with_capacity(chosen * d);
    let mut u_dec = Vec::with_capacity(chosen * d);
    let mut v_dec = Vec::with_capacity(chosen * d);

    for k in 0..chosen {
        let lam = evals.get(k).copied().unwrap_or(0.0);
        let sigma_norm = lam.sqrt();
        let sigma_f32 = (sigma_norm * f64::from(max_abs)) as f32;
        if !(sigma_f32.is_finite() && sigma_f32 > 0.0) {
            return None;
        }
        sigmas.push(sigma_f32);
        let eig = evecs.get(k * m..(k + 1) * m).unwrap_or(&[]);

        // u_k = Q * eig ([d])
        let mut uk = vec![0.0_f64; d];
        for (c, &ec) in eig.iter().enumerate() {
            let qc = q.get(c * d..(c + 1) * d).unwrap_or(&[]);
            for (dst, &qv) in uk.iter_mut().zip(qc) {
                *dst += ec * qv;
            }
        }
        let u_norm = uk.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(u_norm.is_finite() && u_norm > 1e-12) {
            return None;
        }
        let u_inv = 1.0 / u_norm;
        for &val in &uk {
            let h = f32_to_f16((val * u_inv) as f32);
            u_f16.push(h);
            u_dec.push(f64::from(f16_to_f32(h)));
        }

        // v_k = (B^T * eig) / sigma_norm ([d])
        let mut vk = vec![0.0_f64; d];
        for (c, &ec) in eig.iter().enumerate() {
            let bc = b_t.get(c * d..(c + 1) * d).unwrap_or(&[]);
            for (dst, &bv) in vk.iter_mut().zip(bc) {
                *dst += ec * bv;
            }
        }
        let v_norm = vk.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(v_norm.is_finite() && v_norm > 1e-12) {
            return None;
        }
        let v_inv = 1.0 / v_norm;
        for &val in &vk {
            let h = f32_to_f16((val * v_inv) as f32);
            v_f16.push(h);
            v_dec.push(f64::from(f16_to_f32(h)));
        }
    }

    // Self-check actual post-f16 Frobenius error and f32 reconstruction finiteness
    // before accepting the low-rank encoding.
    let mut err_sq = 0.0_f64;
    let total_raw_e = total_e * f64::from(max_abs) * f64::from(max_abs);
    for r in 0..d {
        let s_row = s_f32.get(r * d..(r + 1) * d).unwrap_or(&[]);
        for (c, &orig) in s_row.iter().enumerate() {
            let mut rec = 0.0_f64;
            let mut rec_f32 = 0.0_f32;
            for k in 0..chosen {
                let sig_f32 = sigmas.get(k).copied().unwrap_or(0.0);
                let uv = u_dec.get(k * d + r).copied().unwrap_or(0.0);
                let vv = v_dec.get(k * d + c).copied().unwrap_or(0.0);
                rec += f64::from(sig_f32) * uv * vv;
                rec_f32 += sig_f32 * (uv as f32) * (vv as f32);
            }
            if !rec_f32.is_finite() {
                return None;
            }
            let diff = f64::from(orig) - rec;
            err_sq += diff * diff;
        }
    }
    let max_allowed_err = (1.0 - energy_target + 5e-4) * total_raw_e;
    if !err_sq.is_finite() || err_sq > max_allowed_err {
        return None;
    }

    Some(LowRankFactors {
        rank: chosen,
        sigmas,
        u_f16,
        v_f16,
    })
}

/// Encode one `d x d` `f32` GDN head (passed as little-endian bytes) according to `profile`.
pub(crate) fn encode_gdn_head(
    raw_bytes: &[u8],
    d: usize,
    profile: CodecProfile,
) -> Result<(Vec<u8>, SinkStateStats), SnapshotError> {
    let elem_count = d
        .checked_mul(d)
        .ok_or_else(|| corrupt("gdn head dim overflow"))?;
    let expected_bytes = elem_count
        .checked_mul(4)
        .ok_or_else(|| corrupt("gdn head byte overflow"))?;
    if raw_bytes.len() != expected_bytes {
        return Err(corrupt("gdn head byte length mismatch"));
    }

    let mut stats = SinkStateStats::default();
    let mut s = Vec::with_capacity(elem_count);
    let mut all_zero = true;
    let mut all_finite = true;
    for &chunk in raw_bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        if !v.is_finite() {
            all_finite = false;
        }
        if v.to_bits() != 0 {
            all_zero = false;
        }
        s.push(v);
    }

    let mut out = Vec::new();
    if all_zero {
        out.push(TAG_ZERO);
        stats.zero_heads = 1;
        return Ok((out, stats));
    }
    if profile == CodecProfile::Lossless || !all_finite {
        push_raw_f32(&mut out, raw_bytes)?;
        stats.raw_heads = 1;
        return Ok((out, stats));
    }

    let (r_max, energy_target) = match profile {
        CodecProfile::Lossless => {
            push_raw_f32(&mut out, raw_bytes)?;
            stats.raw_heads = 1;
            return Ok((out, stats));
        }
        CodecProfile::Balanced => (32_usize.min(d), 0.999_f64),
        CodecProfile::Compact => (28_usize.min(d), 0.997_f64),
    };
    let dense_bytes = 1_usize.saturating_add(d.saturating_mul(d.saturating_add(4)));
    if let Some(LowRankFactors {
        rank,
        sigmas,
        u_f16,
        v_f16,
    }) = try_low_rank_svd(&s, d, r_max, energy_target, dense_bytes)
    {
        let rank_u16 = u16::try_from(rank).map_err(|_| corrupt("gdn rank overflow"))?;
        out.reserve(
            3_usize
                .saturating_add(rank.saturating_mul(4_usize.saturating_add(d.saturating_mul(4)))),
        );
        out.push(TAG_LOW_RANK_F16);
        out.extend_from_slice(&rank_u16.to_le_bytes());
        for sig in sigmas {
            out.extend_from_slice(&sig.to_le_bytes());
        }
        for h in u_f16 {
            out.extend_from_slice(&h.to_le_bytes());
        }
        for h in v_f16 {
            out.extend_from_slice(&h.to_le_bytes());
        }
        stats.low_rank_heads = 1;
        stats.rank_sum = rank;
        stats.max_rank = rank;
        Ok((out, stats))
    } else if try_push_dense_int8(&mut out, &s, d) {
        stats.dense_int8_heads = 1;
        Ok((out, stats))
    } else {
        push_raw_f32(&mut out, raw_bytes)?;
        stats.raw_heads = 1;
        Ok((out, stats))
    }
}

/// Advance `*cursor` past one encoded GDN head and return its exact byte slice
/// without decompressing, enabling deterministic multi-threaded decoding.
pub(crate) fn slice_gdn_head<'a>(
    src: &'a [u8],
    cursor: &mut usize,
    d: usize,
) -> Result<&'a [u8], SnapshotError> {
    let start = *cursor;
    let tag = *src.get(start).ok_or_else(|| corrupt("truncated gdn tag"))?;
    let body_start = start
        .checked_add(1)
        .ok_or_else(|| corrupt("gdn cursor overflow"))?;
    let end = match tag {
        TAG_ZERO => body_start,
        TAG_RAW_F32 => {
            let len_end = body_start
                .checked_add(4)
                .ok_or_else(|| corrupt("gdn raw len overflow"))?;
            let lb = src
                .get(body_start..len_end)
                .ok_or_else(|| corrupt("truncated gdn raw len"))?;
            let arr: [u8; 4] = lb.try_into().map_err(|_| corrupt("gdn raw len slice"))?;
            len_end
                .checked_add(u32::from_le_bytes(arr) as usize)
                .ok_or_else(|| corrupt("gdn raw end overflow"))?
        }
        TAG_DENSE_INT8 => {
            let total = d
                .checked_add(4)
                .and_then(|r| r.checked_mul(d))
                .ok_or_else(|| corrupt("dense int8 size overflow"))?;
            body_start
                .checked_add(total)
                .ok_or_else(|| corrupt("dense int8 end overflow"))?
        }
        TAG_LOW_RANK_F16 => {
            let r_end = body_start
                .checked_add(2)
                .ok_or_else(|| corrupt("gdn rank overflow"))?;
            let rb = src
                .get(body_start..r_end)
                .ok_or_else(|| corrupt("truncated gdn rank"))?;
            let arr: [u8; 2] = rb.try_into().map_err(|_| corrupt("gdn rank slice"))?;
            let rank = usize::from(u16::from_le_bytes(arr));
            if rank == 0 || rank > d {
                return Err(corrupt("gdn low-rank value out of range"));
            }
            let per_rank = d
                .checked_mul(4)
                .and_then(|v| v.checked_add(4))
                .ok_or_else(|| corrupt("gdn per-rank size overflow"))?;
            let total = rank
                .checked_mul(per_rank)
                .ok_or_else(|| corrupt("gdn low-rank total overflow"))?;
            r_end
                .checked_add(total)
                .ok_or_else(|| corrupt("gdn low-rank end overflow"))?
        }
        _ => return Err(corrupt("unknown gdn head tag")),
    };
    let slice = src
        .get(start..end)
        .ok_or_else(|| corrupt("truncated gdn head slice"))?;
    *cursor = end;
    Ok(slice)
}

/// Decode one `d x d` `f32` GDN head from `src` starting at `*cursor`, returning
/// exactly `d * d * 4` little-endian `f32` bytes.
#[allow(
    clippy::arithmetic_side_effects,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "slice lengths and checked ranges are verified before indexing"
)]
pub(crate) fn decode_gdn_head(
    src: &[u8],
    cursor: &mut usize,
    d: usize,
) -> Result<Vec<u8>, SnapshotError> {
    let elem_count = d
        .checked_mul(d)
        .ok_or_else(|| corrupt("gdn decode dim overflow"))?;
    let expected_bytes = elem_count
        .checked_mul(4)
        .ok_or_else(|| corrupt("gdn decode byte overflow"))?;
    let tag = *src
        .get(*cursor)
        .ok_or_else(|| corrupt("truncated gdn tag"))?;
    *cursor = cursor
        .checked_add(1)
        .ok_or_else(|| corrupt("gdn cursor overflow"))?;

    match tag {
        TAG_ZERO => Ok(vec![0_u8; expected_bytes]),
        TAG_RAW_F32 => {
            let len_end = cursor
                .checked_add(4)
                .ok_or_else(|| corrupt("gdn raw len overflow"))?;
            let len_b = src
                .get(*cursor..len_end)
                .ok_or_else(|| corrupt("truncated gdn raw len"))?;
            let lz_len = u32::from_le_bytes([
                *len_b.first().ok_or_else(|| corrupt("raw len b0"))?,
                *len_b.get(1).ok_or_else(|| corrupt("raw len b1"))?,
                *len_b.get(2).ok_or_else(|| corrupt("raw len b2"))?,
                *len_b.get(3).ok_or_else(|| corrupt("raw len b3"))?,
            ]) as usize;
            *cursor = len_end;
            let data_end = cursor
                .checked_add(lz_len)
                .ok_or_else(|| corrupt("gdn raw end overflow"))?;
            let lz = src
                .get(*cursor..data_end)
                .ok_or_else(|| corrupt("truncated gdn raw payload"))?;
            *cursor = data_end;
            let transposed = decompress_block(lz, expected_bytes)?;
            untranspose_f32_planes(&transposed)
        }
        TAG_DENSE_INT8 => {
            let row_bytes = d
                .checked_add(4)
                .ok_or_else(|| corrupt("dense int8 row overflow"))?;
            let total = d
                .checked_mul(row_bytes)
                .ok_or_else(|| corrupt("dense int8 total overflow"))?;
            let end = cursor
                .checked_add(total)
                .ok_or_else(|| corrupt("dense int8 end overflow"))?;
            let body = src
                .get(*cursor..end)
                .ok_or_else(|| corrupt("truncated dense int8 gdn head"))?;
            *cursor = end;

            let mut out = Vec::with_capacity(expected_bytes);
            for row in 0..d {
                let r_off = row * row_bytes;
                let sb = body
                    .get(r_off..r_off + 4)
                    .ok_or_else(|| corrupt("dense int8 scale"))?;
                let scale = f32::from_le_bytes([
                    *sb.first().ok_or_else(|| corrupt("s0"))?,
                    *sb.get(1).ok_or_else(|| corrupt("s1"))?,
                    *sb.get(2).ok_or_else(|| corrupt("s2"))?,
                    *sb.get(3).ok_or_else(|| corrupt("s3"))?,
                ]);
                if !scale.is_finite() || scale < 0.0 || !(127.0_f32 * scale).is_finite() {
                    return Err(corrupt("invalid dense int8 row scale"));
                }
                let qs = body
                    .get(r_off + 4..r_off + row_bytes)
                    .ok_or_else(|| corrupt("dense int8 row body"))?;
                for &qb in qs {
                    let q = i8::from_le_bytes([qb]);
                    if q == i8::MIN {
                        return Err(corrupt("out-of-range dense int8 sample"));
                    }
                    let val = f32::from(q) * scale;
                    if !val.is_finite() {
                        return Err(corrupt("non-finite dense int8 sample"));
                    }
                    out.extend_from_slice(&val.to_le_bytes());
                }
            }
            Ok(out)
        }
        TAG_LOW_RANK_F16 => {
            let r_end = cursor
                .checked_add(2)
                .ok_or_else(|| corrupt("gdn rank end overflow"))?;
            let rb = src
                .get(*cursor..r_end)
                .ok_or_else(|| corrupt("truncated gdn rank"))?;
            let rank = usize::from(u16::from_le_bytes([
                *rb.first().ok_or_else(|| corrupt("r0"))?,
                *rb.get(1).ok_or_else(|| corrupt("r1"))?,
            ]));
            *cursor = r_end;
            if rank == 0 || rank > d {
                return Err(corrupt("gdn low-rank value out of range"));
            }
            let sig_bytes = rank
                .checked_mul(4)
                .ok_or_else(|| corrupt("gdn sigma bytes overflow"))?;
            let uv_elems = rank
                .checked_mul(d)
                .ok_or_else(|| corrupt("gdn uv elems overflow"))?;
            let uv_bytes = uv_elems
                .checked_mul(2)
                .ok_or_else(|| corrupt("gdn uv bytes overflow"))?;
            let payload_bytes = sig_bytes
                .checked_add(uv_bytes)
                .and_then(|v| v.checked_add(uv_bytes))
                .ok_or_else(|| corrupt("gdn low-rank payload overflow"))?;
            let end = cursor
                .checked_add(payload_bytes)
                .ok_or_else(|| corrupt("gdn low-rank end overflow"))?;
            let body = src
                .get(*cursor..end)
                .ok_or_else(|| corrupt("truncated gdn low-rank payload"))?;
            *cursor = end;

            let mut sigmas = Vec::with_capacity(rank);
            for k in 0..rank {
                let sb = body
                    .get(k * 4..(k + 1) * 4)
                    .ok_or_else(|| corrupt("gdn sigma slice"))?;
                let sig = f32::from_le_bytes([
                    *sb.first().ok_or_else(|| corrupt("sig0"))?,
                    *sb.get(1).ok_or_else(|| corrupt("sig1"))?,
                    *sb.get(2).ok_or_else(|| corrupt("sig2"))?,
                    *sb.get(3).ok_or_else(|| corrupt("sig3"))?,
                ]);
                if !sig.is_finite() || sig < 0.0 {
                    return Err(corrupt("invalid gdn singular value"));
                }
                sigmas.push(sig);
            }

            let u_raw = body
                .get(sig_bytes..sig_bytes + uv_bytes)
                .ok_or_else(|| corrupt("gdn u slice"))?;
            let v_raw = body
                .get(sig_bytes + uv_bytes..)
                .ok_or_else(|| corrupt("gdn v slice"))?;
            let mut u = Vec::with_capacity(uv_elems);
            for &ch in u_raw.as_chunks::<2>().0 {
                let h = u16::from_le_bytes(ch);
                let f = f16_to_f32(h);
                if !f.is_finite() {
                    return Err(corrupt("non-finite gdn U factor"));
                }
                u.push(f);
            }
            let mut v = Vec::with_capacity(uv_elems);
            for &ch in v_raw.as_chunks::<2>().0 {
                let h = u16::from_le_bytes(ch);
                let f = f16_to_f32(h);
                if !f.is_finite() {
                    return Err(corrupt("non-finite gdn V factor"));
                }
                v.push(f);
            }

            let mut out = Vec::with_capacity(expected_bytes);
            for r in 0..d {
                for c in 0..d {
                    let mut acc = 0.0_f32;
                    for k in 0..rank {
                        let sig = sigmas.get(k).copied().unwrap_or(0.0);
                        let uk = u.get(k * d + r).copied().unwrap_or(0.0);
                        let vk = v.get(k * d + c).copied().unwrap_or(0.0);
                        acc += sig * uk * vk;
                    }
                    if !acc.is_finite() {
                        return Err(corrupt("non-finite reconstructed gdn state"));
                    }
                    out.extend_from_slice(&acc.to_le_bytes());
                }
            }
            Ok(out)
        }
        _ => Err(corrupt("unknown gdn head tag")),
    }
}
