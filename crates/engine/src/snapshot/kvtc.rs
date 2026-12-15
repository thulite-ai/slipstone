//! `KVTC` (ICLR 2026) transform-coded `Q4_0` KV cache compression for `.slipsnap`.
//!
//! For each `(layer, K/V, head)` KV tensor of length `pos x head_dim`:
//! - Protects the first `SINK_TOKENS` (`4`) attention sinks and last `RECENT_TOKENS`
//!   (`32`) local-window tokens bit-exact in raw `Q4_0`.
//! - Centers the middle tokens `X_c = X - 1 * mu^T` and learns a compact orthonormal
//!   PCA basis `P` via deterministic normalized HMT subspace iteration over up to
//!   `512` calibration rows (evenly strided across the sequence plus the top-32
//!   highest-norm outlier rows so rare needle tokens remain in the subspace).
//! - Allocates bit depths `b_j in {0, 2, 3, 4, 6, 8}` across principal components
//!   using exact 1D dynamic programming over **salience-weighted empirical
//!   uniform-quantizer MSE** (combining full-sequence MSE and calibration-set MSE
//!   over the strided + outlier rows so rare needle components stay sharp, plus
//!   exact amortized basis metadata overhead), pruning 0-bit components from `P`.
//! - Quantizes active components with exact `f32` `[min, max]` uniform bounds (no
//!   outlier clipping, no `f16` overflow), verifies unweighted Pythagorean
//!   reconstruction MSE before accepting lossy encoding, bit-packs component-major,
//!   and applies the fail-closed LZ entropy pass.
//! - Automatically keeps lossless (`TAG_LOSSLESS_LZ` or `TAG_RAW_Q4`) for short
//!   prefixes, `CodecProfile::Lossless`, non-finite inputs, or whenever KVTC would
//!   not save bytes.

use crate::gdn::ptq1::{Q4_0_BLOCK_BYTES, QK4_0, dequantize_block_q4_0, f16_to_f32, f32_to_f16};

use super::lz::{compress_block, decompress_block, join_q4_0_planes, split_q4_0_planes};
use super::sinkstate::{deterministic_rademacher, orthonormalize_cols_cm, symmetric_jacobi_eigen};
use super::{CodecProfile, SnapshotError};

const TAG_RAW_Q4: u8 = 0;
const TAG_LOSSLESS_LZ: u8 = 1;
const TAG_KVTC_PCA: u8 = 2;

/// Number of initial attention-sink tokens always kept bit-exact in `Q4_0`.
pub(crate) const SINK_TOKENS: usize = 4;
/// Number of most-recent local-window tokens always kept bit-exact in `Q4_0`.
pub(crate) const RECENT_TOKENS: usize = 32;
const MIN_KVTC_MID_TOKENS: usize = 64;
const MAX_CAL_STRIDED: usize = 480;
const MAX_CAL_OUTLIERS: usize = 32;
const HMT_OVERSAMPLE: usize = 8;

/// Allowed per-component bit depths in KVTC DP bit allocation (1-bit uniform
/// min/max quantization has >1x variance distortion and is intentionally excluded).
pub(crate) const ALLOWED_BITS: [u8; 6] = [0, 2, 3, 4, 6, 8];

/// Summary counters collected across all encoded KV heads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvtcStats {
    /// Heads stored as raw `Q4_0`.
    pub raw_heads: usize,
    /// Heads stored as lossless plane-split LZ `Q4_0`.
    pub lossless_lz_heads: usize,
    /// Heads compressed with `KVTC` PCA + DP bit allocation + LZ.
    pub kvtc_heads: usize,
    /// Sum of active PCA basis ranks across `kvtc_heads`.
    pub active_rank_sum: usize,
}

fn corrupt(msg: &'static str) -> SnapshotError {
    SnapshotError::Corrupt(msg)
}

pub(crate) fn q4_row_bytes(head_dim: usize) -> Result<usize, SnapshotError> {
    if head_dim == 0 || !head_dim.is_multiple_of(QK4_0) {
        return Err(corrupt("attn_head_dim must be a positive multiple of 32"));
    }
    #[allow(clippy::integer_division, reason = "checked multiple of QK4_0")]
    let blocks = head_dim / QK4_0;
    blocks
        .checked_mul(Q4_0_BLOCK_BYTES)
        .ok_or_else(|| corrupt("q4 row bytes overflow"))
}

#[allow(
    clippy::arithmetic_side_effects,
    reason = "block slices are bounded by blocks * Q4_0_BLOCK_BYTES"
)]
pub(crate) fn dequantize_q4_rows(
    raw: &[u8],
    n_rows: usize,
    head_dim: usize,
) -> Result<Option<Vec<f32>>, SnapshotError> {
    let row_b = q4_row_bytes(head_dim)?;
    let expected = n_rows
        .checked_mul(row_b)
        .ok_or_else(|| corrupt("q4 dequant length overflow"))?;
    if raw.len() != expected {
        return Err(corrupt("q4 dequant byte length mismatch"));
    }
    let out_len = n_rows
        .checked_mul(head_dim)
        .ok_or_else(|| corrupt("q4 float count overflow"))?;
    let mut out = Vec::with_capacity(out_len);
    for blk in raw.as_chunks::<Q4_0_BLOCK_BYTES>().0 {
        let vals = dequantize_block_q4_0(blk);
        for v in vals {
            if !v.is_finite() {
                return Ok(None);
            }
            out.push(v);
        }
    }
    Ok(Some(out))
}

/// Quantize one `head_dim`-element row into `Q4_0` blocks matching
/// `msl.rs::bonsai_kv_norm_rope_q4_write`.
#[allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "values are clamped to [0, 15] and block length is fixed at QK4_0 = 32"
)]
pub(crate) fn quantize_q4_row(row: &[f32], out: &mut Vec<u8>) {
    for chunk in row.as_chunks::<QK4_0>().0 {
        let amax = chunk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let raw_d = (amax / 7.0).min(65_504.0);
        let hd = f32_to_f16(raw_d);
        let d = f16_to_f32(hd);
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&hd.to_le_bytes());
        let mut qs = [0_u8; QK4_0];
        for (dst, &v) in qs.iter_mut().zip(chunk) {
            let q = (v * inv_d + 8.0).round_ties_even().clamp(0.0, 15.0) as u8;
            *dst = q;
        }
        for j in 0..16_usize {
            let lo = qs.get(j).copied().unwrap_or(0);
            let hi = qs.get(j + 16).copied().unwrap_or(0);
            out.push(lo | (hi << 4));
        }
    }
}

/// Exact 1D dynamic-programming bit allocator (`KVTC` Eq. 3): given per-component
/// empirical distortion table `costs[j][bi]` for `ALLOWED_BITS[bi]` and per-choice
/// amortized bit costs `step_costs[bi]`, chooses `b_j in ALLOWED_BITS` minimizing
/// `sum_j costs[j][choice(j)]` subject to `sum_j step_costs[choice(j)] <= budget_bits`.
#[must_use]
#[allow(
    clippy::arithmetic_side_effects,
    reason = "DP table indices are bounded by costs.len() * (budget_bits + 1)"
)]
pub(crate) fn allocate_bits_dp(
    costs: &[[f64; ALLOWED_BITS.len()]],
    budget_bits: usize,
    step_costs: [usize; ALLOWED_BITS.len()],
) -> Vec<u8> {
    let r = costs.len();
    if r == 0 {
        return Vec::new();
    }
    let cols = budget_bits + 1;
    let inf = f64::INFINITY;
    let mut prev = vec![0.0_f64; cols];
    let mut choice = vec![0_u8; r * cols];

    for (j, comp_costs) in costs.iter().enumerate() {
        let mut cur = vec![inf; cols];
        let row_choice = choice.get_mut(j * cols..(j + 1) * cols).unwrap_or(&mut []);
        for b_tot in 0..cols {
            let mut best_cost = inf;
            let mut best_idx = 0_u8;
            for (bi, (&raw_d, &bu)) in comp_costs.iter().zip(&step_costs).enumerate() {
                let d = if raw_d.is_finite() && raw_d >= 0.0 {
                    raw_d
                } else {
                    inf
                };
                if bu > b_tot {
                    continue;
                }
                let base = prev.get(b_tot - bu).copied().unwrap_or(inf);
                let cost = base + d;
                if cost < best_cost {
                    best_cost = cost;
                    #[allow(clippy::cast_possible_truncation, reason = "bi < ALLOWED_BITS.len()")]
                    {
                        best_idx = bi as u8;
                    }
                }
            }
            if let Some(slot) = cur.get_mut(b_tot) {
                *slot = best_cost;
            }
            if let Some(slot) = row_choice.get_mut(b_tot) {
                *slot = best_idx;
            }
        }
        prev = cur;
    }

    // Backtrack from minimum-cost budget `<= budget_bits`.
    let mut best_b = 0_usize;
    let mut best_val = inf;
    for (b, &cost) in prev.iter().enumerate() {
        if cost < best_val {
            best_val = cost;
            best_b = b;
        }
    }
    let mut out = vec![0_u8; r];
    let mut rem = best_b;
    for j in (0..r).rev() {
        let bi = usize::from(choice.get(j * cols + rem).copied().unwrap_or(0));
        let bits = ALLOWED_BITS.get(bi).copied().unwrap_or(0);
        if let Some(slot) = out.get_mut(j) {
            *slot = bits;
        }
        let spent = step_costs.get(bi).copied().unwrap_or(0);
        rem = rem.saturating_sub(spent);
    }
    out
}

/// Exact empirical uniform-quantizer MSE for one PCA component `zk`:
/// returns `(dp_costs, unweighted_mse)` where `unweighted_mse` is the full-sequence
/// MSE (used for the lossless-fallback self-check) and `dp_costs` blends full-sequence
/// MSE with outlier-salience calibration-row MSE (`0.5 * all + 0.5 * cal`) so rare
/// high-salience needle components are not dropped by the DP.
#[allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "bit widths are in ALLOWED_BITS <= 8 and levels <= 255"
)]
pub(crate) fn empirical_component_costs(
    zk: &[f32],
    cal_rows: &[usize],
    lo: f32,
    hi: f32,
    var_all: f64,
) -> ([f64; ALLOWED_BITS.len()], [f64; ALLOWED_BITS.len()]) {
    let span = hi - lo;
    if !(span.is_finite() && span > 0.0) || zk.is_empty() {
        return ([0.0; ALLOWED_BITS.len()], [0.0; ALLOWED_BITS.len()]);
    }
    let inv_n = 1.0_f64 / (zk.len() as f64);
    let inv_cal = if cal_rows.is_empty() {
        0.0
    } else {
        1.0_f64 / (cal_rows.len() as f64)
    };
    let var_cal = if cal_rows.is_empty() {
        var_all
    } else {
        cal_rows
            .iter()
            .map(|&t| {
                let f = f64::from(zk.get(t).copied().unwrap_or(0.0));
                f * f
            })
            .sum::<f64>()
            * inv_cal
    };
    let mut mse_all = [var_all; ALLOWED_BITS.len()];
    let mut dp_costs = [f64::midpoint(var_all, var_cal); ALLOWED_BITS.len()];

    for (idx, &bits) in ALLOWED_BITS.iter().enumerate().skip(1) {
        let levels = ((1_u32 << bits) - 1) as f32;
        let inv_span = levels / span;
        let step = span / levels;
        if !(inv_span.is_finite() && step.is_finite()) {
            if let Some(slot) = mse_all.get_mut(idx) {
                *slot = f64::INFINITY;
            }
            if let Some(slot) = dp_costs.get_mut(idx) {
                *slot = f64::INFINITY;
            }
            continue;
        }
        let mut sq_all = 0.0_f64;
        for &v in zk {
            let q = ((v - lo) * inv_span).round_ties_even().clamp(0.0, levels) as u8;
            let rec = lo + f32::from(q) * step;
            let diff = f64::from(v) - f64::from(rec);
            sq_all += diff * diff;
        }
        let m_all = sq_all * inv_n;
        let m_cal = if cal_rows.is_empty() {
            m_all
        } else {
            let mut sq_cal = 0.0_f64;
            for &t in cal_rows {
                let v = zk.get(t).copied().unwrap_or(0.0);
                let q = ((v - lo) * inv_span).round_ties_even().clamp(0.0, levels) as u8;
                let rec = lo + f32::from(q) * step;
                let diff = f64::from(v) - f64::from(rec);
                sq_cal += diff * diff;
            }
            sq_cal * inv_cal
        };
        if let Some(slot) = mse_all.get_mut(idx) {
            *slot = m_all;
        }
        if let Some(slot) = dp_costs.get_mut(idx) {
            *slot = f64::midpoint(m_all, m_cal);
        }
    }
    (dp_costs, mse_all)
}

/// Select evenly strided rows plus the top-32 highest-norm centered rows so rare
/// high-salience needle tokens are represented in the PCA basis.
#[allow(
    clippy::arithmetic_side_effects,
    reason = "indices are bounded by n_mid"
)]
fn select_calibration_rows(xc: &[f32], n_mid: usize, head_dim: usize) -> Vec<usize> {
    if n_mid <= MAX_CAL_STRIDED + MAX_CAL_OUTLIERS {
        return (0..n_mid).collect();
    }
    let mut chosen = vec![false; n_mid];
    let mut rows = Vec::with_capacity(MAX_CAL_STRIDED + MAX_CAL_OUTLIERS);
    for i in 0..MAX_CAL_STRIDED {
        #[allow(clippy::integer_division, reason = "MAX_CAL_STRIDED > 1")]
        let idx = (i * (n_mid - 1)) / (MAX_CAL_STRIDED - 1);
        if let Some(flag) = chosen.get_mut(idx)
            && !*flag
        {
            *flag = true;
            rows.push(idx);
        }
    }
    let mut norms: Vec<(f32, usize)> = (0..n_mid)
        .map(|t| {
            let row = xc.get(t * head_dim..(t + 1) * head_dim).unwrap_or(&[]);
            let e: f32 = row.iter().map(|&v| v * v).sum();
            (e, t)
        })
        .collect();
    norms.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut added = 0_usize;
    for (_, idx) in norms {
        if added >= MAX_CAL_OUTLIERS {
            break;
        }
        if let Some(flag) = chosen.get_mut(idx)
            && !*flag
        {
            *flag = true;
            rows.push(idx);
            added += 1;
        }
    }
    rows.sort_unstable();
    rows
}

/// Compute top `max_rank` right singular vectors `P_cm` (`[head_dim, r]` column-major,
/// unit-norm columns) of the calibration submatrix `A = X_c[cal_rows, :]`.
#[allow(
    clippy::arithmetic_side_effects,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "standard linear-algebra notation for HMT PCA subspace iteration"
)]
fn fit_pca_basis(
    xc: &[f32],
    cal_rows: &[usize],
    head_dim: usize,
    max_rank: usize,
) -> (usize, Vec<f64>) {
    let s_cal = cal_rows.len();
    if s_cal == 0 || max_rank == 0 {
        return (0, Vec::new());
    }
    let mut max_abs = 0.0_f32;
    for &t in cal_rows {
        let row = xc.get(t * head_dim..(t + 1) * head_dim).unwrap_or(&[]);
        for &v in row {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
    }
    if !(max_abs.is_finite() && max_abs > 0.0) {
        return (0, Vec::new());
    }
    let inv = 1.0_f64 / f64::from(max_abs);
    let mut a = vec![0.0_f64; s_cal * head_dim];
    for (ci, &t) in cal_rows.iter().enumerate() {
        let src = xc.get(t * head_dim..(t + 1) * head_dim).unwrap_or(&[]);
        let dst = a
            .get_mut(ci * head_dim..(ci + 1) * head_dim)
            .unwrap_or(&mut []);
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = f64::from(v) * inv;
        }
    }

    let k_sketch = (max_rank + HMT_OVERSAMPLE).min(head_dim).min(s_cal);
    let omega = deterministic_rademacher(s_cal, k_sketch, (head_dim as u64) ^ 0x4B56_5443);

    // Y = A^T * Omega ([head_dim, k_sketch] column-major)
    let mut y = vec![0.0_f64; head_dim * k_sketch];
    for c in 0..k_sketch {
        let om_c = omega.get(c * s_cal..(c + 1) * s_cal).unwrap_or(&[]);
        let y_c = y
            .get_mut(c * head_dim..(c + 1) * head_dim)
            .unwrap_or(&mut []);
        for (r, &w) in om_c.iter().enumerate() {
            let ar = a.get(r * head_dim..(r + 1) * head_dim).unwrap_or(&[]);
            for (dst, &av) in y_c.iter_mut().zip(ar) {
                *dst += av * w;
            }
        }
    }
    let m0 = orthonormalize_cols_cm(&mut y, head_dim, k_sketch);
    if m0 == 0 {
        return (0, Vec::new());
    }

    // Power iteration: Z = A * Y ([s_cal, m0] cm), then Q = orth(A^T * orth(Z)) ([head_dim, m]).
    let mut z = vec![0.0_f64; s_cal * m0];
    for c in 0..m0 {
        let yc = y.get(c * head_dim..(c + 1) * head_dim).unwrap_or(&[]);
        let zc = z.get_mut(c * s_cal..(c + 1) * s_cal).unwrap_or(&mut []);
        for (r, dst) in zc.iter_mut().enumerate() {
            let ar = a.get(r * head_dim..(r + 1) * head_dim).unwrap_or(&[]);
            let mut acc = 0.0_f64;
            for (&av, &yv) in ar.iter().zip(yc) {
                acc += av * yv;
            }
            *dst = acc;
        }
    }
    let m1 = orthonormalize_cols_cm(&mut z, s_cal, m0);
    if m1 == 0 {
        return (0, Vec::new());
    }
    let mut q = vec![0.0_f64; head_dim * m1];
    for c in 0..m1 {
        let zc = z.get(c * s_cal..(c + 1) * s_cal).unwrap_or(&[]);
        let qc = q
            .get_mut(c * head_dim..(c + 1) * head_dim)
            .unwrap_or(&mut []);
        for (r, &zv) in zc.iter().enumerate() {
            let ar = a.get(r * head_dim..(r + 1) * head_dim).unwrap_or(&[]);
            for (dst, &av) in qc.iter_mut().zip(ar) {
                *dst += av * zv;
            }
        }
    }
    let m = orthonormalize_cols_cm(&mut q, head_dim, m1);
    if m == 0 {
        return (0, Vec::new());
    }

    // Project B = A * Q ([s_cal, m] column-major) -> Gram G = B^T * B ([m, m]).
    let mut b = vec![0.0_f64; s_cal * m];
    for c in 0..m {
        let qc = q.get(c * head_dim..(c + 1) * head_dim).unwrap_or(&[]);
        let bc = b.get_mut(c * s_cal..(c + 1) * s_cal).unwrap_or(&mut []);
        for (r, dst) in bc.iter_mut().enumerate() {
            let ar = a.get(r * head_dim..(r + 1) * head_dim).unwrap_or(&[]);
            let mut acc = 0.0_f64;
            for (&av, &qv) in ar.iter().zip(qc) {
                acc += av * qv;
            }
            *dst = acc;
        }
    }

    let mut g = vec![0.0_f64; m * m];
    for i in 0..m {
        let bi = b.get(i * s_cal..(i + 1) * s_cal).unwrap_or(&[]);
        for j in i..m {
            let bj = b.get(j * s_cal..(j + 1) * s_cal).unwrap_or(&[]);
            let mut dot = 0.0_f64;
            for (&u, &v) in bi.iter().zip(bj) {
                dot += u * v;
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
    let r = max_rank.min(m);
    let mut basis = Vec::with_capacity(r * head_dim);
    let mut actual_r = 0_usize;
    for k in 0..r {
        if evals.get(k).copied().unwrap_or(0.0) <= 0.0 {
            break;
        }
        let eig = evecs.get(k * m..(k + 1) * m).unwrap_or(&[]);
        let mut pk = vec![0.0_f64; head_dim];
        for (c, &ec) in eig.iter().enumerate() {
            let qc = q.get(c * head_dim..(c + 1) * head_dim).unwrap_or(&[]);
            for (dst, &qv) in pk.iter_mut().zip(qc) {
                *dst += ec * qv;
            }
        }
        let norm = pk.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(norm.is_finite() && norm > 1e-12) {
            break;
        }
        let ninv = 1.0 / norm;
        for &val in &pk {
            basis.push(val * ninv);
        }
        actual_r += 1;
    }
    (actual_r, basis)
}

fn bit_stream_bytes(bits_per_comp: &[u8], n_mid: usize) -> Result<usize, SnapshotError> {
    let mut total_bits = 0_usize;
    for &b in bits_per_comp {
        let comp_bits = n_mid
            .checked_mul(usize::from(b))
            .ok_or_else(|| corrupt("kvtc bit count overflow"))?;
        total_bits = total_bits
            .checked_add(comp_bits)
            .ok_or_else(|| corrupt("kvtc total bit count overflow"))?;
    }
    Ok(total_bits.div_ceil(8))
}

struct BitWriter {
    bytes: Vec<u8>,
    acc: u32,
    nbits: u32,
}

impl BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            acc: 0,
            nbits: 0,
        }
    }

    #[allow(
        clippy::arithmetic_side_effects,
        clippy::cast_possible_truncation,
        reason = "nbits <= 16 and width <= 8"
    )]
    fn push(&mut self, val: u8, width: u8) {
        let mask = (1_u32 << width) - 1;
        self.acc |= (u32::from(val) & mask) << self.nbits;
        self.nbits += u32::from(width);
        while self.nbits >= 8 {
            self.bytes.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }

    #[allow(clippy::cast_possible_truncation, reason = "final partial byte mask")]
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.bytes.push((self.acc & 0xFF) as u8);
        }
        self.bytes
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    byte_idx: usize,
    acc: u32,
    nbits: u32,
}

impl<'a> BitReader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            byte_idx: 0,
            acc: 0,
            nbits: 0,
        }
    }

    #[allow(
        clippy::arithmetic_side_effects,
        clippy::cast_possible_truncation,
        reason = "width <= 8 and byte_idx checked via .get()"
    )]
    fn read(&mut self, width: u8) -> Result<u8, SnapshotError> {
        let w = u32::from(width);
        while self.nbits < w {
            let b = *self
                .bytes
                .get(self.byte_idx)
                .ok_or_else(|| corrupt("truncated kvtc bitstream"))?;
            self.byte_idx += 1;
            self.acc |= u32::from(b) << self.nbits;
            self.nbits += 8;
        }
        let mask = (1_u32 << w) - 1;
        let out = (self.acc & mask) as u8;
        self.acc >>= w;
        self.nbits -= w;
        Ok(out)
    }

    fn verify_eof(&self) -> Result<(), SnapshotError> {
        if self.byte_idx != self.bytes.len() || self.acc != 0 {
            return Err(corrupt(
                "non-zero padding or trailing bytes in kvtc bitstream",
            ));
        }
        Ok(())
    }
}

fn encode_lossless_kv(raw: &[u8]) -> Result<(Vec<u8>, KvtcStats), SnapshotError> {
    let mut stats = KvtcStats::default();
    if raw.is_empty() {
        stats.raw_heads = 1;
        return Ok((vec![TAG_RAW_Q4], stats));
    }
    let planes = split_q4_0_planes(raw)?;
    let lz = compress_block(&planes);
    if lz.len().saturating_add(5) < raw.len().saturating_add(1) {
        let len_u32 = u32::try_from(lz.len()).map_err(|_| corrupt("kv lossless lz overflow"))?;
        let mut out = Vec::with_capacity(lz.len().saturating_add(5));
        out.push(TAG_LOSSLESS_LZ);
        out.extend_from_slice(&len_u32.to_le_bytes());
        out.extend_from_slice(&lz);
        stats.lossless_lz_heads = 1;
        Ok((out, stats))
    } else {
        let mut out = Vec::with_capacity(raw.len().saturating_add(1));
        out.push(TAG_RAW_Q4);
        out.extend_from_slice(raw);
        stats.raw_heads = 1;
        Ok((out, stats))
    }
}

#[allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    reason = "KVTC pipeline bounds are checked against pos, head_dim, and active_rank"
)]
fn try_encode_kvtc_pca(
    raw: &[u8],
    pos: usize,
    head_dim: usize,
    row_b: usize,
    profile: CodecProfile,
    is_value: bool,
) -> Result<Option<(Vec<u8>, usize)>, SnapshotError> {
    if pos <= SINK_TOKENS + RECENT_TOKENS + MIN_KVTC_MID_TOKENS {
        return Ok(None);
    }
    let n_mid = pos - SINK_TOKENS - RECENT_TOKENS;
    let mid_start = SINK_TOKENS * row_b;
    let mid_end = (pos - RECENT_TOKENS) * row_b;
    let mid_raw = raw
        .get(mid_start..mid_end)
        .ok_or_else(|| corrupt("kvtc mid slice"))?;
    let Some(x_mid) = dequantize_q4_rows(mid_raw, n_mid, head_dim)? else {
        return Ok(None);
    };

    // 1. Exact channel mean and centered matrix X_c.
    let mut mean_f64 = vec![0.0_f64; head_dim];
    for t in 0..n_mid {
        let row = x_mid.get(t * head_dim..(t + 1) * head_dim).unwrap_or(&[]);
        for (m, &v) in mean_f64.iter_mut().zip(row) {
            *m += f64::from(v);
        }
    }
    let inv_n = 1.0_f64 / (n_mid as f64);
    let mean: Vec<f32> = mean_f64.iter().map(|&m| (m * inv_n) as f32).collect();
    let mut xc = vec![0.0_f32; n_mid * head_dim];
    for t in 0..n_mid {
        let src = x_mid.get(t * head_dim..(t + 1) * head_dim).unwrap_or(&[]);
        let dst = xc
            .get_mut(t * head_dim..(t + 1) * head_dim)
            .unwrap_or(&mut []);
        for ((d, &v), &mu) in dst.iter_mut().zip(src).zip(&mean) {
            *d = v - mu;
        }
    }

    // 2. Fit orthonormal PCA basis P over strided + outlier-salience calibration rows.
    //    Values (V) carry verbatim token content and receive a slightly higher bit budget
    //    than Keys (K), whose spectral energy is sharper (KVTC K/V asymmetry).
    let (r_base, bits_eighths) = match (profile, is_value) {
        (CodecProfile::Lossless, _) => return Ok(None),
        (CodecProfile::Balanced, false) => (96_usize, 11_usize), // 1.375 bits/dim (K)
        (CodecProfile::Balanced, true) => (112_usize, 13_usize), // 1.625 bits/dim (V)
        (CodecProfile::Compact, false) => (80_usize, 10_usize),  // 1.250 bits/dim (K)
        (CodecProfile::Compact, true) => (96_usize, 12_usize),   // 1.500 bits/dim (V)
    };
    #[allow(clippy::integer_division, reason = "n_mid >= 64")]
    let r_cap = r_base.min(head_dim).min((n_mid / 6).clamp(16, r_base));
    let cal_rows = select_calibration_rows(&xc, n_mid, head_dim);
    let (r, basis_f64) = fit_pca_basis(&xc, &cal_rows, head_dim, r_cap);
    if r == 0 {
        return Ok(None);
    }

    // Store f16-rounded basis so projection uses the exact basis the decoder will see.
    let mut basis_f16 = Vec::with_capacity(r * head_dim);
    let mut basis_f32 = Vec::with_capacity(r * head_dim);
    for &val in &basis_f64 {
        let h = f32_to_f16(val as f32);
        basis_f16.push(h);
        basis_f32.push(f16_to_f32(h));
    }

    // 3. Project Z = X_c * P ([r, n_mid] component-major) and compute exact
    //    salience-weighted empirical uniform-quantizer MSE across ALLOWED_BITS.
    let total_xc_var: f64 = xc.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() * inv_n;
    if !(total_xc_var.is_finite() && total_xc_var > 0.0) {
        return Ok(None);
    }
    let mut z_cm = vec![0.0_f32; r * n_mid];
    let mut comp_lo = vec![0.0_f32; r];
    let mut comp_hi = vec![0.0_f32; r];
    let mut comp_dp_costs = Vec::with_capacity(r);
    let mut comp_mse_all = Vec::with_capacity(r);
    let mut projected_var_sum = 0.0_f64;
    for k in 0..r {
        let pk = basis_f32
            .get(k * head_dim..(k + 1) * head_dim)
            .unwrap_or(&[]);
        let zk = z_cm.get_mut(k * n_mid..(k + 1) * n_mid).unwrap_or(&mut []);
        let mut e_sum = 0.0_f64;
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for (t, dst) in zk.iter_mut().enumerate() {
            let row = xc.get(t * head_dim..(t + 1) * head_dim).unwrap_or(&[]);
            let mut acc = 0.0_f32;
            for (&xv, &pv) in row.iter().zip(pk) {
                acc += xv * pv;
            }
            *dst = acc;
            if acc < lo {
                lo = acc;
            }
            if acc > hi {
                hi = acc;
            }
            let f = f64::from(acc);
            e_sum += f * f;
        }
        if !(lo.is_finite() && hi.is_finite() && (hi - lo).is_finite()) {
            return Ok(None);
        }
        if let Some(slot) = comp_lo.get_mut(k) {
            *slot = lo;
        }
        if let Some(slot) = comp_hi.get_mut(k) {
            *slot = hi;
        }
        let var_k = e_sum * inv_n;
        projected_var_sum += var_k;
        let (dp_c, all_c) = empirical_component_costs(zk, &cal_rows, lo, hi, var_k);
        comp_dp_costs.push(dp_c);
        comp_mse_all.push(all_c);
    }

    // 4. Optimal empirical rate-distortion DP bit allocation (accounting for amortized
    //    per-component PCA basis + affine metadata overhead) and pruning of 0-bit components.
    let budget_bits = (head_dim * bits_eighths) >> 3;
    let comp_meta_bits = (head_dim * 2 + 9) * 8;
    let basis_overhead_bits = comp_meta_bits.div_ceil(n_mid);
    let mut step_costs = [0_usize; ALLOWED_BITS.len()];
    for (slot, &bits) in step_costs.iter_mut().zip(&ALLOWED_BITS) {
        if bits > 0 {
            *slot = usize::from(bits) + basis_overhead_bits;
        }
    }
    let alloc = allocate_bits_dp(&comp_dp_costs, budget_bits, step_costs);

    // Self-check total unweighted Pythagorean reconstruction MSE (uncaptured tail +
    // exact uniform-quantizer MSE); fall back to lossless on pathologically flat heads.
    let mut chosen_mse = (total_xc_var - projected_var_sum).max(0.0);
    for (k, &bits) in alloc.iter().enumerate() {
        let b_idx = ALLOWED_BITS.iter().position(|&b| b == bits).unwrap_or(0);
        chosen_mse += comp_mse_all
            .get(k)
            .and_then(|row| row.get(b_idx))
            .copied()
            .unwrap_or(f64::INFINITY);
    }
    let max_rel_mse = match profile {
        CodecProfile::Lossless => return Ok(None),
        CodecProfile::Balanced => 0.35_f64,
        CodecProfile::Compact => 0.50_f64,
    };
    if !chosen_mse.is_finite() || chosen_mse > max_rel_mse * total_xc_var {
        return Ok(None);
    }

    let active_indices: Vec<usize> = alloc
        .iter()
        .enumerate()
        .filter_map(|(k, &b)| (b > 0).then_some(k))
        .collect();
    if active_indices.is_empty() {
        return Ok(None);
    }

    let active_r = active_indices.len();
    let active_bits: Vec<u8> = active_indices
        .iter()
        .map(|&k| alloc.get(k).copied().unwrap_or(0))
        .collect();
    let expected_stream_bytes = bit_stream_bytes(&active_bits, n_mid)?;

    let mut c_min = Vec::with_capacity(active_r);
    let mut c_max = Vec::with_capacity(active_r);
    let mut bw = BitWriter::with_capacity(expected_stream_bytes);
    for (&k, &bits) in active_indices.iter().zip(&active_bits) {
        let zk = z_cm.get(k * n_mid..(k + 1) * n_mid).unwrap_or(&[]);
        let lo = comp_lo.get(k).copied().unwrap_or(0.0);
        let hi = comp_hi.get(k).copied().unwrap_or(0.0);
        c_min.push(lo);
        c_max.push(hi);
        let levels = ((1_u32 << bits) - 1) as f32;
        let span = hi - lo;
        let inv_span = if span > 0.0 { levels / span } else { 0.0 };
        for &v in zk {
            let q = if inv_span > 0.0 {
                ((v - lo) * inv_span).round_ties_even().clamp(0.0, levels) as u8
            } else {
                0_u8
            };
            bw.push(q, bits);
        }
    }
    let packed = bw.finish();
    debug_assert_eq!(packed.len(), expected_stream_bytes);
    let stream_lz = compress_block(&packed);

    let sink_u16 = u16::try_from(SINK_TOKENS).map_err(|_| corrupt("sink count"))?;
    let recent_u16 = u16::try_from(RECENT_TOKENS).map_err(|_| corrupt("recent count"))?;
    let active_r_u16 = u16::try_from(active_r).map_err(|_| corrupt("active rank overflow"))?;
    let lz_len_u32 = u32::try_from(stream_lz.len()).map_err(|_| corrupt("kvtc stream overflow"))?;

    let mut out = Vec::with_capacity(
        1 + 4
            + (SINK_TOKENS + RECENT_TOKENS) * row_b
            + head_dim * 4
            + 2
            + active_r * (head_dim * 2 + 1 + 8)
            + 4
            + stream_lz.len(),
    );
    out.push(TAG_KVTC_PCA);
    out.extend_from_slice(&sink_u16.to_le_bytes());
    out.extend_from_slice(&recent_u16.to_le_bytes());
    out.extend_from_slice(raw.get(..mid_start).ok_or_else(|| corrupt("sink slice"))?);
    out.extend_from_slice(raw.get(mid_end..).ok_or_else(|| corrupt("recent slice"))?);
    for m in mean {
        out.extend_from_slice(&m.to_le_bytes());
    }
    out.extend_from_slice(&active_r_u16.to_le_bytes());
    for &k in &active_indices {
        let bh = basis_f16
            .get(k * head_dim..(k + 1) * head_dim)
            .unwrap_or(&[]);
        for &h in bh {
            out.extend_from_slice(&h.to_le_bytes());
        }
    }
    out.extend_from_slice(&active_bits);
    for v in c_min {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in c_max {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&lz_len_u32.to_le_bytes());
    out.extend_from_slice(&stream_lz);
    Ok(Some((out, active_r)))
}

/// Encode one `(layer, K/V, head)` `Q4_0` KV buffer (`pos * row_bytes`).
pub(crate) fn encode_kv_head(
    raw: &[u8],
    pos: usize,
    head_dim: usize,
    profile: CodecProfile,
    is_value: bool,
) -> Result<(Vec<u8>, KvtcStats), SnapshotError> {
    let row_b = q4_row_bytes(head_dim)?;
    let expected = pos
        .checked_mul(row_b)
        .ok_or_else(|| corrupt("kv head length overflow"))?;
    if raw.len() != expected {
        return Err(corrupt("kv head byte length mismatch"));
    }

    let (lossless, ll_stats) = encode_lossless_kv(raw)?;
    if profile == CodecProfile::Lossless {
        return Ok((lossless, ll_stats));
    }

    if let Some((kvtc_bytes, active_r)) =
        try_encode_kvtc_pca(raw, pos, head_dim, row_b, profile, is_value)?
        && kvtc_bytes.len() < lossless.len()
    {
        return Ok((
            kvtc_bytes,
            KvtcStats {
                kvtc_heads: 1,
                active_rank_sum: active_r,
                ..KvtcStats::default()
            },
        ));
    }

    Ok((lossless, ll_stats))
}

fn read_u16(src: &[u8], cursor: &mut usize, msg: &'static str) -> Result<u16, SnapshotError> {
    let end = cursor.checked_add(2).ok_or_else(|| corrupt(msg))?;
    let b = src.get(*cursor..end).ok_or_else(|| corrupt(msg))?;
    *cursor = end;
    Ok(u16::from_le_bytes([
        *b.first().ok_or_else(|| corrupt(msg))?,
        *b.get(1).ok_or_else(|| corrupt(msg))?,
    ]))
}

fn read_u32(src: &[u8], cursor: &mut usize, msg: &'static str) -> Result<u32, SnapshotError> {
    let end = cursor.checked_add(4).ok_or_else(|| corrupt(msg))?;
    let b = src.get(*cursor..end).ok_or_else(|| corrupt(msg))?;
    *cursor = end;
    Ok(u32::from_le_bytes([
        *b.first().ok_or_else(|| corrupt(msg))?,
        *b.get(1).ok_or_else(|| corrupt(msg))?,
        *b.get(2).ok_or_else(|| corrupt(msg))?,
        *b.get(3).ok_or_else(|| corrupt(msg))?,
    ]))
}

fn read_f32_finite(
    src: &[u8],
    cursor: &mut usize,
    msg: &'static str,
) -> Result<f32, SnapshotError> {
    let bits = read_u32(src, cursor, msg)?;
    let v = f32::from_bits(bits);
    if !v.is_finite() {
        return Err(corrupt(msg));
    }
    Ok(v)
}

#[allow(
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "every decoded offset and rank is validated against pos and head_dim before use"
)]
fn decode_kvtc_pca(
    src: &[u8],
    cursor: &mut usize,
    pos: usize,
    head_dim: usize,
    row_b: usize,
) -> Result<Vec<u8>, SnapshotError> {
    let sink_n = usize::from(read_u16(src, cursor, "truncated kvtc sink count")?);
    let recent_n = usize::from(read_u16(src, cursor, "truncated kvtc recent count")?);
    let kept = sink_n
        .checked_add(recent_n)
        .ok_or_else(|| corrupt("kvtc sink+recent overflow"))?;
    if kept >= pos {
        return Err(corrupt("kvtc sink+recent exceeds pos"));
    }
    let n_mid = pos - kept;

    let sink_bytes = sink_n
        .checked_mul(row_b)
        .ok_or_else(|| corrupt("kvtc sink bytes overflow"))?;
    let recent_bytes = recent_n
        .checked_mul(row_b)
        .ok_or_else(|| corrupt("kvtc recent bytes overflow"))?;
    let sink_end = cursor
        .checked_add(sink_bytes)
        .ok_or_else(|| corrupt("kvtc sink end"))?;
    let sink_slice = src
        .get(*cursor..sink_end)
        .ok_or_else(|| corrupt("truncated kvtc sink rows"))?;
    *cursor = sink_end;
    let recent_end = cursor
        .checked_add(recent_bytes)
        .ok_or_else(|| corrupt("kvtc recent end"))?;
    let recent_slice = src
        .get(*cursor..recent_end)
        .ok_or_else(|| corrupt("truncated kvtc recent rows"))?;
    *cursor = recent_end;

    let mut mean = Vec::with_capacity(head_dim);
    for _ in 0..head_dim {
        mean.push(read_f32_finite(src, cursor, "invalid kvtc mean")?);
    }

    let active_r = usize::from(read_u16(src, cursor, "truncated kvtc active rank")?);
    if active_r == 0 || active_r > head_dim {
        return Err(corrupt("kvtc active rank out of bounds"));
    }

    let basis_elems = active_r
        .checked_mul(head_dim)
        .ok_or_else(|| corrupt("kvtc basis elems overflow"))?;
    let mut basis = Vec::with_capacity(basis_elems);
    for _ in 0..basis_elems {
        let h = read_u16(src, cursor, "truncated kvtc basis")?;
        let f = f16_to_f32(h);
        if !f.is_finite() {
            return Err(corrupt("non-finite kvtc basis entry"));
        }
        basis.push(f);
    }

    let bits_end = cursor
        .checked_add(active_r)
        .ok_or_else(|| corrupt("kvtc bits end"))?;
    let active_bits = src
        .get(*cursor..bits_end)
        .ok_or_else(|| corrupt("truncated kvtc bits"))?;
    *cursor = bits_end;
    for &b in active_bits {
        if !matches!(b, 2 | 3 | 4 | 6 | 8) {
            return Err(corrupt("invalid kvtc component bit depth"));
        }
    }

    let mut c_min = Vec::with_capacity(active_r);
    for _ in 0..active_r {
        c_min.push(read_f32_finite(src, cursor, "invalid kvtc c_min")?);
    }
    let mut c_max = Vec::with_capacity(active_r);
    for k in 0..active_r {
        let hi = read_f32_finite(src, cursor, "invalid kvtc c_max")?;
        let lo = c_min.get(k).copied().unwrap_or(0.0);
        if hi < lo || !(hi - lo).is_finite() {
            return Err(corrupt("kvtc c_max < c_min or span overflow"));
        }
        c_max.push(hi);
    }

    let lz_len = read_u32(src, cursor, "truncated kvtc lz length")? as usize;
    let lz_end = cursor
        .checked_add(lz_len)
        .ok_or_else(|| corrupt("kvtc lz end overflow"))?;
    let lz_slice = src
        .get(*cursor..lz_end)
        .ok_or_else(|| corrupt("truncated kvtc lz stream"))?;
    *cursor = lz_end;

    let expected_packed = bit_stream_bytes(active_bits, n_mid)?;
    let packed = decompress_block(lz_slice, expected_packed)?;

    let mut br = BitReader::new(&packed);
    let mut z_cm = vec![0.0_f32; active_r * n_mid];
    for k in 0..active_r {
        let bits = active_bits.get(k).copied().unwrap_or(0);
        let lo = c_min.get(k).copied().unwrap_or(0.0);
        let hi = c_max.get(k).copied().unwrap_or(0.0);
        let levels = ((1_u32 << bits) - 1) as f32;
        let step = if levels > 0.0 {
            (hi - lo) / levels
        } else {
            0.0
        };
        let zk = z_cm.get_mut(k * n_mid..(k + 1) * n_mid).unwrap_or(&mut []);
        for dst in zk.iter_mut() {
            let q = br.read(bits)?;
            *dst = lo + f32::from(q) * step;
        }
    }
    br.verify_eof()?;

    let mut out = Vec::with_capacity(pos * row_b);
    out.extend_from_slice(sink_slice);
    let mut row_buf = vec![0.0_f32; head_dim];
    for t in 0..n_mid {
        row_buf.copy_from_slice(&mean);
        for k in 0..active_r {
            let z = z_cm.get(k * n_mid + t).copied().unwrap_or(0.0);
            let pk = basis.get(k * head_dim..(k + 1) * head_dim).unwrap_or(&[]);
            for (dst, &pv) in row_buf.iter_mut().zip(pk) {
                *dst += z * pv;
            }
        }
        quantize_q4_row(&row_buf, &mut out);
    }
    out.extend_from_slice(recent_slice);
    Ok(out)
}

/// Advance `*cursor` past one encoded KV head and return its exact byte slice
/// without decompressing, enabling deterministic multi-threaded decoding.
pub(crate) fn slice_kv_head<'a>(
    src: &'a [u8],
    cursor: &mut usize,
    pos: usize,
    head_dim: usize,
) -> Result<&'a [u8], SnapshotError> {
    let row_b = q4_row_bytes(head_dim)?;
    let expected = pos
        .checked_mul(row_b)
        .ok_or_else(|| corrupt("kv slice length overflow"))?;
    let start = *cursor;
    let tag = *src.get(start).ok_or_else(|| corrupt("truncated kv tag"))?;
    let mut cur = start
        .checked_add(1)
        .ok_or_else(|| corrupt("kv cursor overflow"))?;
    match tag {
        TAG_RAW_Q4 => {
            cur = cur
                .checked_add(expected)
                .ok_or_else(|| corrupt("kv raw end overflow"))?;
        }
        TAG_LOSSLESS_LZ => {
            let lz_len = read_u32(src, &mut cur, "truncated kv lossless lz len")? as usize;
            cur = cur
                .checked_add(lz_len)
                .ok_or_else(|| corrupt("kv lossless end overflow"))?;
        }
        TAG_KVTC_PCA => {
            let sink_n = usize::from(read_u16(src, &mut cur, "truncated kvtc sink count")?);
            let recent_n = usize::from(read_u16(src, &mut cur, "truncated kvtc recent count")?);
            let kept = sink_n
                .checked_add(recent_n)
                .ok_or_else(|| corrupt("kvtc sink+recent overflow"))?;
            if kept >= pos {
                return Err(corrupt("kvtc sink+recent exceeds pos"));
            }
            let exact_bytes = kept
                .checked_mul(row_b)
                .ok_or_else(|| corrupt("kvtc exact bytes overflow"))?;
            let mean_bytes = head_dim
                .checked_mul(4)
                .ok_or_else(|| corrupt("kvtc mean bytes overflow"))?;
            cur = cur
                .checked_add(exact_bytes)
                .and_then(|v| v.checked_add(mean_bytes))
                .ok_or_else(|| corrupt("kvtc header end overflow"))?;
            let active_r = usize::from(read_u16(src, &mut cur, "truncated kvtc active rank")?);
            if active_r == 0 || active_r > head_dim {
                return Err(corrupt("kvtc active rank out of bounds"));
            }
            let per_comp = head_dim
                .checked_mul(2)
                .and_then(|v| v.checked_add(9))
                .ok_or_else(|| corrupt("kvtc comp bytes overflow"))?;
            let comp_bytes = active_r
                .checked_mul(per_comp)
                .ok_or_else(|| corrupt("kvtc total comp bytes overflow"))?;
            cur = cur
                .checked_add(comp_bytes)
                .ok_or_else(|| corrupt("kvtc comp end overflow"))?;
            let lz_len = read_u32(src, &mut cur, "truncated kvtc lz length")? as usize;
            cur = cur
                .checked_add(lz_len)
                .ok_or_else(|| corrupt("kvtc lz end overflow"))?;
        }
        _ => return Err(corrupt("unknown kv head tag")),
    }
    let slice = src
        .get(start..cur)
        .ok_or_else(|| corrupt("truncated kv head slice"))?;
    *cursor = cur;
    Ok(slice)
}

/// Decode one `(layer, K/V, head)` `Q4_0` KV buffer (`pos * row_bytes`).
pub(crate) fn decode_kv_head(
    src: &[u8],
    cursor: &mut usize,
    pos: usize,
    head_dim: usize,
) -> Result<Vec<u8>, SnapshotError> {
    let row_b = q4_row_bytes(head_dim)?;
    let expected = pos
        .checked_mul(row_b)
        .ok_or_else(|| corrupt("kv decode length overflow"))?;
    let tag = *src
        .get(*cursor)
        .ok_or_else(|| corrupt("truncated kv tag"))?;
    *cursor = cursor
        .checked_add(1)
        .ok_or_else(|| corrupt("kv cursor overflow"))?;

    match tag {
        TAG_RAW_Q4 => {
            let end = cursor
                .checked_add(expected)
                .ok_or_else(|| corrupt("kv raw end overflow"))?;
            let slice = src
                .get(*cursor..end)
                .ok_or_else(|| corrupt("truncated kv raw payload"))?;
            *cursor = end;
            Ok(slice.to_vec())
        }
        TAG_LOSSLESS_LZ => {
            let lz_len = read_u32(src, cursor, "truncated kv lossless lz len")? as usize;
            let end = cursor
                .checked_add(lz_len)
                .ok_or_else(|| corrupt("kv lossless end overflow"))?;
            let lz = src
                .get(*cursor..end)
                .ok_or_else(|| corrupt("truncated kv lossless payload"))?;
            *cursor = end;
            let planes = decompress_block(lz, expected)?;
            join_q4_0_planes(&planes)
        }
        TAG_KVTC_PCA => decode_kvtc_pca(src, cursor, pos, head_dim, row_b),
        _ => Err(corrupt("unknown kv head tag")),
    }
}
