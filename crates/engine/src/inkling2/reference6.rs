//! `f64` references for the Phase 6 kernels, each composed of the Phase 2
//! to 5 references in the order the fused kernel runs them (so a Phase 6
//! kernel is checked against the operations it replaces, not against its
//! own arithmetic).
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::type_complexity,
    reason = "index arithmetic within lengths each function checks first; an oracle, not a kernel"
)]

use super::p4::RESIDUAL_EPSILON;
use super::p5::LowBitHostMatrix;
use super::reference::{rmsnorm, short_conv, situ_act};
use super::reference4::{HeadNormRef, attn_res_mix, head_norm, message_gate, rel_clip_table};
use super::reference5::lowbit_gemv;
use super::{SituParams, exact_len, shape};
use crate::Refusal;

#[allow(
    clippy::cast_possible_truncation,
    reason = "an f64 reference result rounded once to the f32 the kernel returns"
)]
fn narrow(v: f64) -> f32 {
    v as f32
}

/// A fixed short convolution of `y` (one value a channel) and the residual:
/// `(part + conv(y), the new state)` (`part` zero when absent).
///
/// # Errors
///
/// As [`short_conv`]; `Shape` for a partial row of another length.
pub fn conv_residual(
    y: &[f32],
    conv: &[f32],
    state: &mut [f32],
    taps: usize,
    part: Option<&[f32]>,
) -> Result<Vec<f32>, Refusal> {
    let out = short_conv(y, conv, None, state, taps)?;
    match part {
        Some(p) => {
            exact_len("conv_residual", "part", Some(y.len()), p.len())?;
            Ok(out
                .iter()
                .zip(p)
                .map(|(&o, &a)| narrow(f64::from(a) + f64::from(o)))
                .collect())
        }
        None => Ok(out),
    }
}

/// The routed experts' gate and up rows and their activation: for each
/// route `s`, `situ(gate_e . x, up_e . x)` of `w13[indices[s]]` (rows `2
/// ffn`, gate rows first); a route past the experts gives zeros.
///
/// # Errors
///
/// `Shape` for no experts, an odd bank or an `x` of another length.
pub fn moe_w13_situ(
    w13: &[LowBitHostMatrix],
    indices: &[u32],
    x: &[f32],
    gate_cap: f32,
    up_cap: f32,
) -> Result<Vec<f32>, Refusal> {
    let first = w13
        .first()
        .ok_or_else(|| shape("moe_w13_situ", "no experts"))?;
    if !first.rows().is_multiple_of(2) {
        return Err(shape("moe_w13_situ", "odd rows"));
    }
    let f = first.rows() / 2;
    let mut act = Vec::with_capacity(indices.len() * f);
    for &e in indices {
        match usize::try_from(e).ok().and_then(|e| w13.get(e)) {
            Some(m) => {
                let y = lowbit_gemv(m, x)?;
                let p = SituParams {
                    gate_cap,
                    up_cap,
                    score: 1.0,
                };
                act.extend(situ_act(&y[..f], &y[f..], p)?);
            }
            None => act.extend(core::iter::repeat_n(0.0, f)),
        }
    }
    Ok(act)
}

/// The experts' down rows and their weighted sum: `sum_s weights[s]
/// (w2[indices[s]] act[s])` in `f64`, rounded once (a route past the
/// experts adds nothing).
///
/// # Errors
///
/// `Shape` for no experts or operands of the wrong lengths.
pub fn moe_w2_sum(
    w2: &[LowBitHostMatrix],
    indices: &[u32],
    weights: &[f32],
    act: &[f32],
) -> Result<Vec<f32>, Refusal> {
    let first = w2
        .first()
        .ok_or_else(|| shape("moe_w2_sum", "no experts"))?;
    let (h, f) = (first.rows(), first.k());
    exact_len("moe_w2_sum", "weights", Some(indices.len()), weights.len())?;
    exact_len("moe_w2_sum", "act", indices.len().checked_mul(f), act.len())?;
    let mut sum = vec![0.0_f64; h];
    for (s, &e) in indices.iter().enumerate() {
        let Some(m) = usize::try_from(e).ok().and_then(|e| w2.get(e)) else {
            continue;
        };
        let wd = m.dequantize();
        let a = &act[s * f..(s + 1) * f];
        for (c, o) in sum.iter_mut().enumerate() {
            let dot: f64 = wd[c * f..(c + 1) * f]
                .iter()
                .zip(a)
                .map(|(&w, &x)| w * f64::from(x))
                .sum();
            *o += f64::from(weights[s]) * dot;
        }
    }
    Ok(sum.into_iter().map(narrow).collect())
}

/// One BF16 matrix (`rows x k` bits) times `x`, in `f64`.
fn bf16_rows(bits: &[u16], rows: usize, k: usize, x: &[f64]) -> Vec<f64> {
    (0..rows)
        .map(|r| {
            bits[r * k..(r + 1) * k]
                .iter()
                .zip(x)
                .map(|(&b, &v)| f64::from(super::bf16_to_f32(b)) * v)
                .sum()
        })
        .collect()
}

/// The loop controller's gate of Phase 4's engine (`graph/residual.rs`
/// `MessageGate`): the pair's RMS norms (no weight), down, gain and forget
/// (BF16 bits), and `message_gate`.
///
/// # Errors
///
/// As the references.
pub fn controller_gate(
    input: &[f32],
    message: &[f32],
    (down, gain, forget): (&[u16], &[u16], &[u16]),
    rank: usize,
) -> Result<Vec<f32>, Refusal> {
    let h = input.len();
    let ones = vec![1.0_f32; h];
    let mut pair = rmsnorm(input, &ones, h, RESIDUAL_EPSILON)?;
    pair.extend(rmsnorm(message, &ones, h, RESIDUAL_EPSILON)?);
    let pn: Vec<f64> = pair.iter().map(|&v| f64::from(v)).collect();
    let c: Vec<f64> = bf16_rows(down, rank, 2 * h, &pn)
        .into_iter()
        .map(|v| f64::from(narrow(v)))
        .collect();
    let g: Vec<f32> = bf16_rows(gain, h, rank, &c)
        .into_iter()
        .map(narrow)
        .collect();
    let fg: Vec<f32> = bf16_rows(forget, h, rank, &c)
        .into_iter()
        .map(narrow)
        .collect();
    message_gate(input, message, &g, &fg)
}

/// [`super::p6::Inkling2P6Kernels::qkv_post`]'s outputs for one token:
/// (q, k, v, the relative table, the sink logits).
pub type QkvOut = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// The query's weight, clip and log scaling; K and V's convolutions (with
/// their states, advanced) and norms; the relative table; the sink logits
/// copied (one token, as Phase 4's engine runs them).
///
/// # Errors
///
/// As the references.
#[allow(
    clippy::too_many_arguments,
    reason = "the fused kernel's operand list, one reference each"
)]
pub fn qkv_post(
    (q, k, v, r, k_taps, v_taps, sink): (
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        Option<&[f32]>,
        Option<&[f32]>,
        &[f32],
    ),
    q_scale: &[f32],
    (k_conv, v_conv): (&[f32], &[f32]),
    (k_state, v_state): (&mut [f32], &mut [f32]),
    (rel_scale, rel_proj): (&[f32], &[f32]),
    (heads, kv_heads, taps, range, d_rel): (usize, usize, usize, usize, usize),
    (qk_clip, rel_clip, eps): (f32, f32, f32),
    tau: f64,
) -> Result<QkvOut, Refusal> {
    let qn = HeadNormRef {
        rmsnorm: false,
        eps: 0.0,
        weight: Some((q_scale, true)),
        clip: qk_clip,
        tau,
        rope: None,
    };
    let q_out = head_norm(q, qn)?;
    let kc = short_conv(k, k_conv, k_taps.map(|t| (t, kv_heads)), k_state, taps)?;
    let kn = HeadNormRef {
        rmsnorm: false,
        eps: 0.0,
        weight: None,
        clip: qk_clip,
        tau: 1.0,
        rope: None,
    };
    let k_out = head_norm(&kc, kn)?;
    let vc = short_conv(v, v_conv, v_taps.map(|t| (t, kv_heads)), v_state, taps)?;
    let vn = HeadNormRef {
        rmsnorm: true,
        eps,
        weight: None,
        clip: 0.0,
        tau: 1.0,
        rope: None,
    };
    let v_out = head_norm(&vc, vn)?;
    let rel = rel_clip_table(r, rel_scale, rel_proj, (heads, d_rel, range), rel_clip, tau)?;
    Ok((q_out, k_out, v_out, rel, sink.to_vec()))
}

/// One input stage of Phase 4's engine: the residual mix over `sources`
/// (or `partial` itself), the gate with its message mix when given, then
/// the RMS norm with `norm`.
///
/// # Errors
///
/// As the references.
#[allow(
    clippy::too_many_arguments,
    reason = "the fused kernel's operand list, one reference each"
)]
pub fn input_stage(
    sources: &[&[f32]],
    partial: &[f32],
    query: &[f32],
    normalize: bool,
    gate: Option<(&[&[f32]], &[f32], (&[u16], &[u16], &[u16]), usize)>,
    norm: &[f32],
    eps: f32,
) -> Result<Vec<f32>, Refusal> {
    let x = if sources.is_empty() {
        partial.to_vec()
    } else {
        attn_res_mix(sources, query, normalize)?
    };
    let x = match gate {
        Some((msg_sources, msg_query, mats, rank)) => {
            let m = attn_res_mix(msg_sources, msg_query, true)?;
            controller_gate(&x, &m, mats, rank)?
        }
        None => x,
    };
    rmsnorm(&x, norm, norm.len(), eps)
}
