//! Pure-Rust `f64`/`f32` reference oracle for the reusable hybrid engine
//! primitives shared across Qwen 3.5 / 3.6 / future linear-attention MoE models:
//!
//! 1. **Gated DeltaNet** (`GdnState`, `gdn_conv_silu`, `gdn_qk_l2norm`,
//!    `gdn_decay_gate`, `gdn_step`, `gdn_norm_gate`) with `checkpoint()` /
//!    `restore()` for lossless speculative MTP rollback.
//! 2. **Output-Gated Full Attention** (`gated_q_split_norm_rope`,
//!    `gated_attn_step`) with Q/K RMSNorm, partial RoPE, GQA, and `sigmoid(gate)`.
//! 3. **256-Expert Sparse MoE + Gated Shared Expert** (`moe_route_topk_softmax`,
//!    `sparse_moe_step`).
//! 4. **Native MTP Input Fusion** (`mtp_combine_input`: `[enorm(e), hnorm(h)]`).
#![forbid(unsafe_code)]
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::integer_division,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    clippy::too_many_arguments,
    reason = "f64 reference oracle bounds-checked at entry, matching inkling2::reference conventions"
)]

/// Recurrent state for one Gated DeltaNet layer, constant size regardless of
/// context length and cheaply checkpointable for speculative MTP verification.
#[derive(Clone, Debug, PartialEq)]
pub struct GdnState {
    /// Number of value/recurrent heads (`num_v_heads`, e.g. 32).
    pub num_v_heads: usize,
    /// Number of Q/K groups (`num_k_heads`, e.g. 16).
    pub num_k_heads: usize,
    /// Per-head key/value dimension (`state_size`, e.g. 128).
    pub head_dim: usize,
    /// Causal convolution kernel width (`K`, e.g. 4).
    pub conv_kernel: usize,
    /// Rolling convolution history of the last `conv_kernel - 1` pre-conv QKV
    /// vectors, laid out as `[conv_kernel - 1, conv_channels]`.
    pub conv_history: Vec<f32>,
    /// Recurrent memory matrices `S` laid out as `[num_v_heads, head_dim (v), head_dim (k)]`.
    pub ssm_state: Vec<f32>,
}

impl GdnState {
    /// Allocate a zero-initialized Gated DeltaNet state.
    #[must_use]
    pub fn zeros(
        num_k_heads: usize,
        num_v_heads: usize,
        head_dim: usize,
        conv_kernel: usize,
    ) -> Self {
        let conv_channels = 2 * num_k_heads * head_dim + num_v_heads * head_dim;
        let keep = conv_kernel.saturating_sub(1);
        Self {
            num_v_heads,
            num_k_heads,
            head_dim,
            conv_kernel,
            conv_history: vec![0.0_f32; keep * conv_channels],
            ssm_state: vec![0.0_f32; num_v_heads * head_dim * head_dim],
        }
    }

    /// Total convolution channels (`2*nk*d + nv*d`).
    #[must_use]
    pub const fn conv_channels(&self) -> usize {
        2 * self.num_k_heads * self.head_dim + self.num_v_heads * self.head_dim
    }

    /// Snapshot the full state for speculative verification rollback.
    #[must_use]
    pub fn checkpoint(&self) -> Self {
        self.clone()
    }

    /// Restore a previously taken snapshot.
    pub fn restore(&mut self, snap: &Self) {
        self.conv_history.clone_from(&snap.conv_history);
        self.ssm_state.clone_from(&snap.ssm_state);
    }
}

/// Scalar SiLU activation `x / (1 + exp(-x))` computed in `f64`.
#[must_use]
pub fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// Scalar sigmoid `1 / (1 + exp(-x))` computed in `f64`.
#[must_use]
pub fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Numerically stable `softplus(x) = ln(1 + exp(x))` computed in `f64`.
#[must_use]
pub fn softplus_f64(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// RMSNorm over one row `x` with weight `w` and epsilon `eps`.
#[must_use]
pub fn rmsnorm_row(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), w.len());
    let n = x.len();
    let sum_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let inv = 1.0 / (sum_sq / (n as f64) + f64::from(eps)).sqrt();
    x.iter()
        .zip(w)
        .map(|(&xi, &wi)| (f64::from(xi) * inv * f64::from(wi)) as f32)
        .collect()
}

/// Causal depthwise 1D convolution (`kernel_size` taps) + SiLU on one incoming
/// `qkv` vector, advancing `conv_history` (`[kernel_size - 1, channels]`) in place.
///
/// `weights` is laid out as `[channels, kernel_size]` (matching GGUF
/// `ssm_conv1d.weight` with dims `[kernel_size, channels]`, tap 0 oldest,
/// tap `kernel_size - 1` current token).
pub fn gdn_conv_silu_step(
    qkv_in: &[f32],
    conv_history: &mut [f32],
    weights: &[f32],
    kernel_size: usize,
) -> Vec<f32> {
    let channels = qkv_in.len();
    let keep = kernel_size.saturating_sub(1);
    assert_eq!(conv_history.len(), keep * channels);
    assert_eq!(weights.len(), channels * kernel_size);

    let mut out = vec![0.0_f32; channels];
    for c in 0..channels {
        let mut acc = 0.0_f64;
        for tap in 0..keep {
            acc += f64::from(conv_history[tap * channels + c])
                * f64::from(weights[c * kernel_size + tap]);
        }
        acc += f64::from(qkv_in[c]) * f64::from(weights[c * kernel_size + keep]);
        out[c] = silu_f64(acc) as f32;
    }
    // Shift history left by one slot and append current raw qkv_in.
    if keep > 0 {
        for tap in 0..(keep - 1) {
            let dst = tap * channels;
            let src = (tap + 1) * channels;
            conv_history.copy_within(src..(src + channels), dst);
        }
        let last = (keep - 1) * channels;
        conv_history[last..(last + channels)].copy_from_slice(qkv_in);
    }
    out
}

/// Per-head L2 normalization on Q and K after conv+SiLU:
/// - `q_norm[h] = (q[h] / sqrt(sum(q[h]^2) + eps)) / sqrt(head_dim)`
/// - `k_norm[h] = k[h] / sqrt(sum(k[h]^2) + eps)`
///
/// Note: `sqrt(sum(x^2) / d + eps)` times `1/d` (for Q) or `1/sqrt(d)` (for K)
/// is algebraically identical up to `eps * d` scaling; here we follow
/// `qwen35moe.cpp` (`build_gdn_l2_norm`: L2 norm with `eps`, then `q /= sqrt(d)`).
#[must_use]
pub fn gdn_qk_l2norm(
    q: &[f32],
    k: &[f32],
    num_k_heads: usize,
    head_dim: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(q.len(), num_k_heads * head_dim);
    assert_eq!(k.len(), num_k_heads * head_dim);
    let mut q_out = vec![0.0_f32; q.len()];
    let mut k_out = vec![0.0_f32; k.len()];
    let q_scale = 1.0 / (head_dim as f64).sqrt();
    for h in 0..num_k_heads {
        let base = h * head_dim;
        let q_sq: f64 = q[base..base + head_dim]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let k_sq: f64 = k[base..base + head_dim]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        let q_inv = q_scale / (q_sq + f64::from(eps)).sqrt();
        let k_inv = 1.0 / (k_sq + f64::from(eps)).sqrt();
        for i in 0..head_dim {
            q_out[base + i] = (f64::from(q[base + i]) * q_inv) as f32;
            k_out[base + i] = (f64::from(k[base + i]) * k_inv) as f32;
        }
    }
    (q_out, k_out)
}

/// Compute per-head Gated DeltaNet decay `g = exp(ssm_a * softplus(alpha + dt_bias))`
/// and mixing rate `beta = sigmoid(beta_raw)`.
///
/// `ssm_a` follows the GGUF `qwen35moe` convention where `ssm_a = -exp(A_log) <= 0`.
#[must_use]
pub fn gdn_decay_gate(
    alpha: &[f32],
    beta_raw: &[f32],
    ssm_a: &[f32],
    dt_bias: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let nv = alpha.len();
    assert_eq!(beta_raw.len(), nv);
    assert_eq!(ssm_a.len(), nv);
    assert_eq!(dt_bias.len(), nv);
    let mut decay = vec![0.0_f32; nv];
    let mut beta = vec![0.0_f32; nv];
    for h in 0..nv {
        let sp = softplus_f64(f64::from(alpha[h]) + f64::from(dt_bias[h]));
        decay[h] = (f64::from(ssm_a[h]) * sp).exp() as f32;
        beta[h] = sigmoid_f64(f64::from(beta_raw[h])) as f32;
    }
    (decay, beta)
}

/// One Gated DeltaNet recurrent state step across all `num_v_heads`:
/// For each value head `hv` (mapping to `hk = hv / (num_v_heads / num_k_heads)`):
/// 1. `S[hv] *= decay[hv]`
/// 2. `v_pred[r] = dot(S[hv][r, :], k[hk])`
/// 3. `S[hv][r, :] += (v[hv, r] - v_pred[r]) * beta[hv] * k[hk]`
/// 4. `y[hv, r] = dot(S[hv][r, :], q[hk])`
pub fn gdn_recurrence_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    beta: &[f32],
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    assert_eq!(state.len(), num_v_heads * head_dim * head_dim);
    assert_eq!(q.len(), num_k_heads * head_dim);
    assert_eq!(k.len(), num_k_heads * head_dim);
    assert_eq!(v.len(), num_v_heads * head_dim);
    assert_eq!(decay.len(), num_v_heads);
    assert_eq!(beta.len(), num_v_heads);
    let repeat = num_v_heads / num_k_heads;
    let mut y = vec![0.0_f32; num_v_heads * head_dim];

    for hv in 0..num_v_heads {
        let hk = hv / repeat;
        let qh = &q[hk * head_dim..(hk + 1) * head_dim];
        let kh = &k[hk * head_dim..(hk + 1) * head_dim];
        let vh = &v[hv * head_dim..(hv + 1) * head_dim];
        let g = f64::from(decay[hv]);
        let b = f64::from(beta[hv]);
        let s_base = hv * head_dim * head_dim;

        for r in 0..head_dim {
            let row = &mut state[s_base + r * head_dim..s_base + (r + 1) * head_dim];
            let mut pred = 0.0_f64;
            for c in 0..head_dim {
                let sv = f64::from(row[c]) * g;
                row[c] = sv as f32;
                pred += sv * f64::from(kh[c]);
            }
            let delta = (f64::from(vh[r]) - pred) * b;
            let mut out = 0.0_f64;
            for c in 0..head_dim {
                let updated = f64::from(row[c]) + f64::from(kh[c]) * delta;
                row[c] = updated as f32;
                out += updated * f64::from(qh[c]);
            }
            y[hv * head_dim + r] = out as f32;
        }
    }
    y
}

/// Per-head gated RMSNorm output: `RMSNorm(y[hv], ssm_norm, eps) * SiLU(z[hv])`.
#[must_use]
pub fn gdn_norm_gate(
    y: &[f32],
    z: &[f32],
    ssm_norm: &[f32],
    num_v_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Vec<f32> {
    assert_eq!(y.len(), num_v_heads * head_dim);
    assert_eq!(z.len(), num_v_heads * head_dim);
    assert_eq!(ssm_norm.len(), head_dim);
    let mut out = vec![0.0_f32; y.len()];
    for hv in 0..num_v_heads {
        let base = hv * head_dim;
        let normed = rmsnorm_row(&y[base..base + head_dim], ssm_norm, eps);
        for i in 0..head_dim {
            out[base + i] = (f64::from(normed[i]) * silu_f64(f64::from(z[base + i]))) as f32;
        }
    }
    out
}

/// Split Qwen 3.5/3.6's interleaved `Qcur_full` (`[n_heads, 2 * head_dim]`)
/// into `Q` (`[n_heads, head_dim]`) and `gate` (`[n_heads, head_dim]`),
/// applying `attn_q_norm` and partial NeoX RoPE (`rope_dim` of `head_dim`) to `Q`.
#[must_use]
pub fn gated_q_split_norm_rope(
    q_full: &[f32],
    q_norm: &[f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(q_full.len(), n_heads * 2 * head_dim);
    assert_eq!(q_norm.len(), head_dim);
    let mut q_out = vec![0.0_f32; n_heads * head_dim];
    let mut gate_out = vec![0.0_f32; n_heads * head_dim];
    let half = rope_dim / 2;
    for h in 0..n_heads {
        let src = h * 2 * head_dim;
        let dst = h * head_dim;
        let mut qh = rmsnorm_row(&q_full[src..src + head_dim], q_norm, eps);
        for i in 0..half {
            let theta =
                (pos as f64) * f64::from(freq_base).powf(-2.0 * (i as f64) / (rope_dim as f64));
            let (s, c) = theta.sin_cos();
            let lo = f64::from(qh[i]);
            let hi = f64::from(qh[i + half]);
            qh[i] = (lo * c - hi * s) as f32;
            qh[i + half] = (lo * s + hi * c) as f32;
        }
        q_out[dst..dst + head_dim].copy_from_slice(&qh);
        gate_out[dst..dst + head_dim].copy_from_slice(&q_full[src + head_dim..src + 2 * head_dim]);
    }
    (q_out, gate_out)
}

/// Top-`k` softmax MoE router with weight renormalization (standard across
/// Qwen 3.5 / 3.6 MoE). Ties break deterministically to the lower expert index.
#[must_use]
pub fn moe_route_topk_softmax(logits: &[f32], top_k: usize) -> (Vec<u32>, Vec<f32>) {
    assert!(top_k > 0 && top_k <= logits.len());
    let max_v = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |a, b| a.max(f64::from(b)));
    let exps: Vec<f64> = logits
        .iter()
        .map(|&v| (f64::from(v) - max_v).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    let mut probs: Vec<(usize, f64)> = exps
        .into_iter()
        .enumerate()
        .map(|(i, e)| (i, e / sum))
        .collect();
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let chosen = &probs[..top_k];
    let norm: f64 = chosen.iter().map(|&(_, p)| p).sum();
    let ids = chosen.iter().map(|&(i, _)| i as u32).collect();
    let weights = chosen.iter().map(|&(_, p)| (p / norm) as f32).collect();
    (ids, weights)
}

/// Native MTP (`blk.40`) input fusion: `[RMSNorm(tok_embed, enorm), RMSNorm(h_prev, hnorm)]`.
/// Matches `qwen35moe.cpp:570-577` (`ggml_concat(e_norm, h_norm, 0)`).
#[must_use]
pub fn mtp_concat_norm(
    tok_embed: &[f32],
    h_prev: &[f32],
    enorm: &[f32],
    hnorm: &[f32],
    eps: f32,
) -> Vec<f32> {
    let e = rmsnorm_row(tok_embed, enorm, eps);
    let h = rmsnorm_row(h_prev, hnorm, eps);
    let mut out = Vec::with_capacity(e.len() + h.len());
    out.extend_from_slice(&e);
    out.extend_from_slice(&h);
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "unit tests")]

    use super::*;

    #[test]
    fn gdn_checkpoint_restore_is_bit_exact_for_speculative_rollback() {
        let (nk, nv, d, k) = (2, 4, 8, 4);
        let conv_c = 2 * nk * d + nv * d;
        let mut st = GdnState::zeros(nk, nv, d, k);
        let conv_w: Vec<f32> = (0..conv_c * k)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
            .collect();
        let ssm_a: Vec<f32> = (0..nv).map(|h| -0.2 - 0.1 * (h as f32)).collect();
        let dt_bias: Vec<f32> = vec![0.1; nv];
        let ssm_norm: Vec<f32> = vec![1.0; d];

        let run_tok = |st: &mut GdnState, seed: usize| -> Vec<f32> {
            let qkv: Vec<f32> = (0..conv_c)
                .map(|i| (((i * 13 + seed * 31) % 19) as f32 - 9.0) * 0.05)
                .collect();
            let z: Vec<f32> = (0..nv * d)
                .map(|i| (((i * 7 + seed * 11) % 17) as f32 - 8.0) * 0.05)
                .collect();
            let alpha: Vec<f32> = (0..nv).map(|h| 0.1 * ((h + seed) as f32)).collect();
            let beta_r: Vec<f32> = (0..nv).map(|h| -0.2 + 0.15 * ((h + seed) as f32)).collect();
            let conv = gdn_conv_silu_step(&qkv, &mut st.conv_history, &conv_w, k);
            let qk_len = nk * d;
            let (qn, kn) = gdn_qk_l2norm(&conv[..qk_len], &conv[qk_len..2 * qk_len], nk, d, 1e-6);
            let v = &conv[2 * qk_len..];
            let (decay, beta) = gdn_decay_gate(&alpha, &beta_r, &ssm_a, &dt_bias);
            let y = gdn_recurrence_step(&mut st.ssm_state, &qn, &kn, v, &decay, &beta, nk, nv, d);
            gdn_norm_gate(&y, &z, &ssm_norm, nv, d, 1e-6)
        };

        // Advance 3 prefix tokens, checkpoint, run 2 speculative tokens, rollback, replay.
        for t in 0..3 {
            let _ = run_tok(&mut st, t);
        }
        let snap = st.checkpoint();
        let y_draft = run_tok(&mut st, 99);
        let _ = run_tok(&mut st, 100);
        st.restore(&snap);
        let y_replay = run_tok(&mut st, 99);
        assert_eq!(y_draft, y_replay);
    }

    #[test]
    fn moe_router_renormalizes_and_breaks_ties_deterministically() {
        let logits = vec![1.0_f32, 2.0, 2.0, 0.5, -1.0];
        let (ids, w) = moe_route_topk_softmax(&logits, 2);
        assert_eq!(ids, vec![1, 2]);
        assert!((w[0] - 0.5).abs() < 1e-6 && (w[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn mtp_concat_places_enorm_before_hnorm() {
        let e = vec![1.0, 0.0, 0.0, 0.0];
        let h = vec![0.0, 0.0, 0.0, 2.0];
        let w = vec![1.0; 4];
        let c = mtp_concat_norm(&e, &h, &w, &w, 1e-6);
        assert_eq!(c.len(), 8);
        assert!(c[0] > 1.5 && c[7] > 1.5 && c[3].abs() < 1e-6 && c[4].abs() < 1e-6);
    }
}
