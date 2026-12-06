//! Scalar FP32 helpers. Reductions accumulate in `f64` and narrow once.
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::suboptimal_flops,
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "reference arithmetic is bounded by the checked config"
)]

/// Round one `f64` accumulation to the `f32` the graph stores.
pub(crate) fn narrow(value: f64) -> f32 {
    value as f32
}

fn len_f64(n: usize) -> f64 {
    n as f64
}

/// `RMSNorm` scalar: `sqrt(mean(x^2) + eps)`.
pub(crate) fn rms(x: &[f32], eps: f32) -> f64 {
    let mut sum = 0.0_f64;
    for &value in x {
        let v = f64::from(value);
        sum += v * v;
    }
    (sum / len_f64(x.len()) + f64::from(eps)).sqrt()
}

/// `LoopCD-Hidden` extrapolation and per-stream RMS matching for one stream:
/// `e = m + omega * (m - r)`, `out = e * (sqrt(mean(m^2) + eps) / sqrt(mean(e^2) + eps))`.
///
/// Rounding contract: every input (`m`, `r`, `omega`, `eps`) is widened to IEEE
/// `f64`, the extrapolation `e` and both RMS reductions are evaluated in `f64`,
/// and `extrap` / `out` narrow once to `f32` (matching the rest of this module,
/// CUDA PTX, and Metal 4 MSL bit-for-bit on all non-NaN values; Metal 4
/// canonicalizes NaNs to quiet `0x7FC0_0000`).
/// Compared with a naive FP32 replay of `modules.py`, this deliberately avoids
/// two FP32 pathologies: finite inputs past `~1.8e19` never overflow `mean(x^2)`
/// to `NaN`, and near-cancellation rows such as `m=[1,1,1]`, `r=[4,4,4]`,
/// `omega=f32(1/3)` retain the exact `f64` residual (`-2^-25`) instead of
/// double-rounding in `f32` to `0.0`. Non-finite inputs propagate without
/// masking. Returns `(extrap_f32, out_f32)`.
pub(crate) fn loopcd_stream(m: &[f32], r: &[f32], omega: f32, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let om = f64::from(omega);
    let eps_d = f64::from(eps);
    let n = len_f64(m.len());
    let mut e_d = Vec::with_capacity(m.len());
    let mut sum_m = 0.0_f64;
    let mut sum_e = 0.0_f64;
    for (&mv, &rv) in m.iter().zip(r) {
        let md = f64::from(mv);
        let rd = f64::from(rv);
        let ed = md + om * (md - rd);
        sum_m += md * md;
        sum_e += ed * ed;
        e_d.push(ed);
    }
    let rms_m = (sum_m / n + eps_d).sqrt();
    let rms_e = (sum_e / n + eps_d).sqrt();
    let ratio = rms_m / rms_e;
    let extrap = e_d.iter().map(|&ed| narrow(ed)).collect();
    let out = e_d.iter().map(|&ed| narrow(ed * ratio)).collect();
    (extrap, out)
}

/// `x / RMS(x)` with [`rms`].
pub(crate) fn normalize(x: &[f32], eps: f32) -> Vec<f32> {
    let inv = 1.0 / rms(x, eps);
    x.iter()
        .map(|&value| narrow(f64::from(value) * inv))
        .collect()
}

/// Weighted `RMSNorm`, `x / RMS(x) * weight`.
pub(crate) fn rms_weighted(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let inv = 1.0 / rms(x, eps);
    x.iter()
        .zip(weight)
        .map(|(&value, &scale)| narrow(f64::from(value) * inv * f64::from(scale)))
        .collect()
}

/// In-place unweighted `RMSNorm` over each head.
pub(crate) fn rms_heads(x: &mut [f32], heads: usize, head_dim: usize, eps: f32) {
    for head in 0..heads {
        let start = head * head_dim;
        let row = &mut x[start..start + head_dim];
        let inv = 1.0 / rms(row, eps);
        for value in row.iter_mut() {
            *value = narrow(f64::from(*value) * inv);
        }
    }
}

/// Affine channel `LayerNorm` over one stream (population variance).
pub(crate) fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let n = len_f64(x.len());
    let mut mean = 0.0_f64;
    for &value in x {
        mean += f64::from(value);
    }
    mean /= n;
    let mut var = 0.0_f64;
    for &value in x {
        let diff = f64::from(value) - mean;
        var += diff * diff;
    }
    var /= n;
    let inv = 1.0 / (var + f64::from(eps)).sqrt();
    x.iter()
        .zip(weight)
        .zip(bias)
        .map(|((&value, &scale), &shift)| {
            narrow((f64::from(value) - mean) * inv * f64::from(scale) + f64::from(shift))
        })
        .collect()
}

/// `y = W x` for row-major `W` of shape `[rows, cols]`.
pub(crate) fn gemv(matrix: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows];
    for (row, slot) in y.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        let base = row * cols;
        for col in 0..cols {
            acc += f64::from(matrix[base + col]) * f64::from(x[col]);
        }
        *slot = narrow(acc);
    }
    y
}

/// `y = x @ W` for row-major `W` of shape `[rows_in, cols_out]`.
pub(crate) fn gemv_right(matrix: &[f32], rows_in: usize, cols_out: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0_f32; cols_out];
    for out in 0..cols_out {
        let mut acc = 0.0_f64;
        for row in 0..rows_in {
            acc += f64::from(x[row]) * f64::from(matrix[row * cols_out + out]);
        }
        y[out] = narrow(acc);
    }
    y
}

/// Stable `softplus(x) = ln(1 + exp(x))`.
pub(crate) fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// Stable logistic.
pub(crate) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

/// Adjacent-pair rotation. `freq` is `[head_dim / 2, 2]` as `(cos, sin)`.
///
/// Pair `j` is multiplied by `cos + i sin` in `f32`:
/// `out[2j] = x[2j] cos - x[2j+1] sin`, `out[2j+1] = x[2j] sin + x[2j+1] cos`.
pub(crate) fn rope_adjacent(heads: usize, head_dim: usize, freq: &[f32], x: &mut [f32]) {
    let pairs = head_dim / 2;
    for head in 0..heads {
        let base = head * head_dim;
        for pair in 0..pairs {
            let cos = freq[pair * 2];
            let sin = freq[pair * 2 + 1];
            let i0 = base + pair * 2;
            let i1 = i0 + 1;
            let x0 = x[i0];
            let x1 = x[i1];
            x[i0] = x0 * cos - x1 * sin;
            x[i1] = x0 * sin + x1 * cos;
        }
    }
}

/// Unweighted per-head `RMSNorm` for Q and K.
///
/// The epsilon is [`f32::EPSILON`], not the model's `norm_eps`.
pub(crate) fn normalize_qk(x: &mut [f32], heads: usize, head_dim: usize) {
    rms_heads(x, heads, head_dim, f32::EPSILON);
}

/// One dynamic hyper-connection coefficient, `base + scale * tanh(raw)`, in `f32`.
pub(crate) fn hc_coeff(base: f32, scale: f32, raw: f32) -> f32 {
    base + scale * raw.tanh()
}

/// One `f32` element of `a0 * h0 + a1 * h1`.
pub(crate) fn hc_mix(a0: f32, h0: f32, a1: f32, h1: f32) -> f32 {
    a0 * h0 + a1 * h1
}

/// Causal grouped-query attention for one position.
///
/// `q` is `[num_heads, head_dim]`. `k_rows` and `v_rows` are chronological
/// `[time, num_kv_heads, head_dim]`, including the current position. The scale
/// is `1 / sqrt(head_dim)`. Query head `h` reads KV head `h / (num_heads / num_kv_heads)`.
pub(crate) fn causal_gqa(
    q: &[f32],
    k_rows: &[f32],
    v_rows: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let span = num_kv_heads * head_dim;
    let time = k_rows.len() / span;
    let group = num_heads / num_kv_heads;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut out = vec![0.0_f32; num_heads * head_dim];
    for head in 0..num_heads {
        let kv_head = head / group;
        let q_base = head * head_dim;
        let mut scores = vec![0.0_f64; time];
        let mut max_score = f64::NEG_INFINITY;
        for (step, score_slot) in scores.iter_mut().enumerate() {
            let k_base = step * span + kv_head * head_dim;
            let mut dot = 0.0_f64;
            for dim in 0..head_dim {
                dot += f64::from(q[q_base + dim]) * f64::from(k_rows[k_base + dim]);
            }
            let score = dot * scale;
            *score_slot = score;
            if score > max_score {
                max_score = score;
            }
        }
        let mut sum = 0.0_f64;
        for score in &mut scores {
            *score = (*score - max_score).exp();
            sum += *score;
        }
        let inv = 1.0 / sum;
        let out_base = head * head_dim;
        for (step, score) in scores.iter().enumerate() {
            let weight = *score * inv;
            let v_base = step * span + kv_head * head_dim;
            for dim in 0..head_dim {
                let acc = f64::from(out[out_base + dim]) + weight * f64::from(v_rows[v_base + dim]);
                out[out_base + dim] = narrow(acc);
            }
        }
    }
    out
}
