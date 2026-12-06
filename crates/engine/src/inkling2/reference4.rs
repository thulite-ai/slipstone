//! CPU references in `f64` for the Phase 4 kernels, written from the
//! operations' definitions in the reference model code (`graph/residual.rs`,
//! `graph/attention.rs`, `graph/experts.rs`, `decode/draft.rs`), not from
//! the PTX: transcendental functions are `f64`'s own (`exp`, `tanh`, `cos`,
//! `sin`, `ln`), each result rounded once to the `f32` the kernel returns.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::indexing_slicing,
    reason = "index arithmetic within lengths each function checks first; an oracle, not a kernel"
)]

use super::host::{Nvfp4HostMatrix, bf16_to_f32};
use super::p4::RESIDUAL_EPSILON;
use super::reference::nvfp4_gemv;
use super::{HEAD_DIM, exact_len, shape};
use crate::Refusal;

#[allow(
    clippy::cast_possible_truncation,
    reason = "an f64 reference result rounded once to the f32 the kernel returns"
)]
fn narrow(v: f64) -> f32 {
    v as f32
}

#[allow(clippy::cast_precision_loss, reason = "a length far below 2^52")]
fn len_f64(n: usize) -> f64 {
    n as f64
}

/// Row `id` of a BF16 `[vocab, hidden]` table, widened; zeros for an id
/// past the vocabulary.
///
/// # Errors
///
/// `Shape` for a table that is not `vocab x hidden`.
pub fn embed_lookup(
    table: &[u16],
    vocab: usize,
    hidden: usize,
    id: u32,
) -> Result<Vec<f32>, Refusal> {
    exact_len(
        "embed_lookup",
        "table",
        vocab.checked_mul(hidden),
        table.len(),
    )?;
    let id = usize::try_from(id).map_err(|_| Refusal::Size)?;
    if id >= vocab {
        return Ok(vec![0.0; hidden]);
    }
    Ok(table
        .get(id * hidden..(id + 1) * hidden)
        .unwrap_or_default()
        .iter()
        .map(|&b| bf16_to_f32(b))
        .collect())
}

/// Go `mixResiduals` for one token and one query: each source's RMS norm
/// (no weight, epsilon 1e-6) is its key; logits `key . query / sqrt(hidden)`;
/// a softmax; the result `sum_b w_b value_b`, the value the normed source
/// when `normalize` and the raw one otherwise.
///
/// # Errors
///
/// `Shape` for no sources, more than 64, or sources and query of different
/// widths.
pub fn attn_res_mix(
    sources: &[&[f32]],
    query: &[f32],
    normalize: bool,
) -> Result<Vec<f32>, Refusal> {
    let k = "attn_res_mix";
    let hidden = query.len();
    if sources.is_empty() || sources.len() > super::p4::MAX_MIX_SOURCES || hidden == 0 {
        return Err(shape(k, "1..=64 sources of a nonzero width"));
    }
    for s in sources {
        exact_len(k, "source", Some(hidden), s.len())?;
    }
    let scale = 1.0 / len_f64(hidden).sqrt();
    let eps = f64::from(RESIDUAL_EPSILON);
    let mut inv = Vec::with_capacity(sources.len());
    let mut logits = Vec::with_capacity(sources.len());
    for s in sources {
        let ss: f64 = s.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let r = 1.0 / (ss / len_f64(hidden) + eps).sqrt();
        let dot: f64 = s
            .iter()
            .zip(query)
            .map(|(&v, &q)| f64::from(v) * r * f64::from(q))
            .sum();
        inv.push(r);
        logits.push(dot * scale);
    }
    let peak = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = logits.iter().map(|&l| (l - peak).exp()).collect();
    let total: f64 = e.iter().sum();
    let mut out = vec![0.0_f64; hidden];
    for ((s, &eb), &r) in sources.iter().zip(&e).zip(&inv) {
        let w = eb / total;
        let factor = if normalize { w * r } else { w };
        for (o, &v) in out.iter_mut().zip(s.iter()) {
            *o += factor * f64::from(v);
        }
    }
    Ok(out.into_iter().map(narrow).collect())
}

/// What [`head_norm`] does to each head (the reference's own copy of the
/// kernel's switches, with `f64` scale and rotary inputs).
#[derive(Clone, Copy, Debug)]
pub struct HeadNormRef<'a> {
    /// The RMS norm.
    pub rmsnorm: bool,
    /// Its epsilon.
    pub eps: f32,
    /// The weight and whether it is `[heads, 128]`.
    pub weight: Option<(&'a [f32], bool)>,
    /// `clip_l2`'s threshold (0 or less is off).
    pub clip: f32,
    /// The scale.
    pub tau: f64,
    /// `(rope_dim, pos, base)`.
    pub rope: Option<(usize, usize, f64)>,
}

/// Inkling2's log scaling in `f64` (see [`super::p4::log_scale_tau`]).
#[must_use]
#[allow(clippy::cast_precision_loss, reason = "a position far below 2^52")]
pub fn log_scale(alpha: f32, floor: f32, pos: usize) -> f64 {
    if alpha == 0.0 || floor <= 0.0 {
        return 1.0;
    }
    1.0 + f64::from(alpha) * ((pos as f64 + 1.0) / f64::from(floor)).max(1.0).ln()
}

/// Each 128-wide head of `x`: the RMS norm, the weight, `clip_l2` (Go
/// `clipL2Tensors`: `v * min(clip / (|v| + 1e-6), 1)`), `tau`, then `NeoX`
/// RoPE over the first `rope_dim` elements (`(a, b) -> (a cos - b sin,
/// a sin + b cos)` at angle `pos * base^(-2j / rope_dim)`).
///
/// # Errors
///
/// `Shape` for `x` not whole heads or a weight of another length.
#[allow(clippy::cast_precision_loss, reason = "indices far below 2^52")]
pub fn head_norm(x: &[f32], norm: HeadNormRef<'_>) -> Result<Vec<f32>, Refusal> {
    let k = "head_norm";
    if x.is_empty() || !x.len().is_multiple_of(HEAD_DIM) {
        return Err(shape(k, "not whole 128-wide heads"));
    }
    let heads = x.len() / HEAD_DIM;
    if let Some((w, per_head)) = norm.weight {
        let want = if per_head { x.len() } else { HEAD_DIM };
        exact_len(k, "weight", Some(want), w.len())?;
    }
    let mut out = Vec::with_capacity(x.len());
    for h in 0..heads {
        let mut v: Vec<f64> = x[h * HEAD_DIM..(h + 1) * HEAD_DIM]
            .iter()
            .map(|&a| f64::from(a))
            .collect();
        if norm.rmsnorm {
            let ss: f64 = v.iter().map(|a| a * a).sum();
            let r = 1.0 / (ss / len_f64(HEAD_DIM) + f64::from(norm.eps)).sqrt();
            for a in &mut v {
                *a *= r;
            }
        }
        if let Some((w, per_head)) = norm.weight {
            let base = if per_head { h * HEAD_DIM } else { 0 };
            for (i, a) in v.iter_mut().enumerate() {
                *a *= f64::from(w[base + i]);
            }
        }
        if norm.clip > 0.0 {
            let n = v.iter().map(|a| a * a).sum::<f64>().sqrt();
            let f = (f64::from(norm.clip) / (n + f64::from(RESIDUAL_EPSILON))).min(1.0);
            for a in &mut v {
                *a *= f;
            }
        }
        for a in &mut v {
            *a *= norm.tau;
        }
        if let Some((rope_dim, pos, base)) = norm.rope {
            let half = rope_dim / 2;
            let before = v.clone();
            for j in 0..half {
                let angle = pos as f64 * base.powf(-2.0 * j as f64 / rope_dim as f64);
                let (s, c) = angle.sin_cos();
                let (a, b) = (before[j], before[j + half]);
                v[j] = a * c - b * s;
                v[j + half] = a * s + b * c;
            }
        }
        out.extend(v.into_iter().map(narrow));
    }
    Ok(out)
}

/// The routed experts' projection: for each route `s`, `banks[indices[s]]`
/// times the shared `x` (or route `s`'s row of `x` with `per_route`); a
/// route past the experts gives zeros.
///
/// # Errors
///
/// `Shape` for operands of other lengths.
pub fn moe_nvfp4_gemv(
    banks: &[Nvfp4HostMatrix],
    indices: &[u32],
    x: &[f32],
    per_route: bool,
) -> Result<Vec<f32>, Refusal> {
    let first = banks
        .first()
        .ok_or_else(|| shape("moe_nvfp4_gemv", "no experts"))?;
    let (rows, cols) = (first.rows(), first.k());
    let want = if per_route {
        indices.len().checked_mul(cols)
    } else {
        Some(cols)
    };
    exact_len("moe_nvfp4_gemv", "x", want, x.len())?;
    let mut y = Vec::with_capacity(indices.len() * rows);
    for (s, &e) in indices.iter().enumerate() {
        let input = if per_route {
            &x[s * cols..(s + 1) * cols]
        } else {
            x
        };
        match usize::try_from(e).ok().and_then(|e| banks.get(e)) {
            Some(m) => y.extend(nvfp4_gemv(m, input)?),
            None => y.extend(core::iter::repeat_n(0.0, rows)),
        }
    }
    Ok(y)
}

/// `sum_s weights[s] * down[s]`, rows of `n`.
///
/// # Errors
///
/// `Shape` for `down` not `weights.len()` rows of `n`.
pub fn moe_weighted_accum(down: &[f32], weights: &[f32], n: usize) -> Result<Vec<f32>, Refusal> {
    exact_len(
        "moe_weighted_accum",
        "down",
        weights.len().checked_mul(n),
        down.len(),
    )?;
    Ok((0..n)
        .map(|j| {
            narrow(
                weights
                    .iter()
                    .enumerate()
                    .map(|(s, &w)| f64::from(w) * f64::from(down[s * n + j]))
                    .sum(),
            )
        })
        .collect())
}

/// `silu(gate) * up` (or `sigmoid(gate) * up`), `sigmoid(g) = 1 / (1 + e^-g)`.
///
/// # Errors
///
/// `Shape` for operands of different lengths.
pub fn swiglu(gate: &[f32], up: &[f32], sigmoid_only: bool) -> Result<Vec<f32>, Refusal> {
    exact_len("swiglu", "up", Some(gate.len()), up.len())?;
    Ok(gate
        .iter()
        .zip(up)
        .map(|(&g, &u)| {
            let g = f64::from(g);
            let s = 1.0 / (1.0 + (-g).exp());
            narrow(if sigmoid_only { s } else { g * s } * f64::from(u))
        })
        .collect())
}

/// The soft-capped logits (`cap * tanh(x / cap)` for `cap > 0`) and the
/// greedy `(id, logit)`: NaN ranks as -inf, ties go to the lower id.
#[must_use]
pub fn logit_softcap_argmax(logits: &[f32], cap: f32) -> (Vec<f32>, u32, f32) {
    let capped: Vec<f32> = logits
        .iter()
        .map(|&x| {
            if cap > 0.0 {
                narrow(f64::from(cap) * (f64::from(x) / f64::from(cap)).tanh())
            } else {
                x
            }
        })
        .collect();
    let mut best = (0_usize, f32::NEG_INFINITY);
    for (i, &v) in capped.iter().enumerate() {
        let key = if v.is_nan() { f32::NEG_INFINITY } else { v };
        if key > best.1 {
            best = (i, key);
        }
    }
    (capped, u32::try_from(best.0).unwrap_or(u32::MAX), best.1)
}

/// The loop controller's gate: `input (1 - tanh forget) + message tanh gain`.
///
/// # Errors
///
/// `Shape` for operands of different lengths.
pub fn message_gate(
    input: &[f32],
    message: &[f32],
    gain: &[f32],
    forget: &[f32],
) -> Result<Vec<f32>, Refusal> {
    for (what, s) in [("message", message), ("gain", gain), ("forget", forget)] {
        exact_len("message_gate", what, Some(input.len()), s.len())?;
    }
    Ok((0..input.len())
        .map(|i| {
            let keep = 1.0 - f64::from(forget[i]).tanh();
            narrow(f64::from(input[i]) * keep + f64::from(message[i]) * f64::from(gain[i]).tanh())
        })
        .collect())
}

/// The relative position table (`graph/attention.rs` `SelfAttention::forward`):
/// per head `v = r[head] * scale[head]` (`[heads, d_rel]` each), `clip_l2` by
/// `clip` (none at 0), times `tau`, then `out[head][d] = sum_j v[j] *
/// proj[j][d]` (`proj` `[d_rel, range]`), all in `f64`, rounded once.
///
/// # Errors
///
/// `Shape` for zero dimensions or operands of other lengths.
pub fn rel_clip_table(
    r: &[f32],
    scale: &[f32],
    proj: &[f32],
    dims: (usize, usize, usize),
    clip: f32,
    tau: f64,
) -> Result<Vec<f32>, Refusal> {
    let k = "rel_clip_table";
    let (heads, d_rel, range) = dims;
    if heads == 0 || d_rel == 0 || range == 0 {
        return Err(shape(k, "zero heads, d_rel or range"));
    }
    exact_len(k, "r", heads.checked_mul(d_rel), r.len())?;
    exact_len(k, "scale", heads.checked_mul(d_rel), scale.len())?;
    exact_len(k, "proj", d_rel.checked_mul(range), proj.len())?;
    let mut out = Vec::with_capacity(heads * range);
    for h in 0..heads {
        let mut v: Vec<f64> = (0..d_rel)
            .map(|j| f64::from(r[h * d_rel + j]) * f64::from(scale[h * d_rel + j]))
            .collect();
        if clip > 0.0 {
            let n = v.iter().map(|a| a * a).sum::<f64>().sqrt();
            let f = (f64::from(clip) / (n + f64::from(RESIDUAL_EPSILON))).min(1.0);
            for a in &mut v {
                *a *= f;
            }
        }
        for a in &mut v {
            *a *= tau;
        }
        for d in 0..range {
            let s: f64 = (0..d_rel)
                .map(|j| v[j] * f64::from(proj[j * range + d]))
                .sum();
            out.push(narrow(s));
        }
    }
    Ok(out)
}
