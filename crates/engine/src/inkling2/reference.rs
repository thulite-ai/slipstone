//! CPU references in `f64` for the Inkling2 kernels (Phase 2's seven and
//! Phase 3's GGML `Q8_0` and BF16 projections, residual add, KV append and
//! windowed attention), written from the
//! operations' definitions in the reference model code (not from the PTX),
//! for the parity checks of the unit tests and the GPU tests.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::integer_division,
    reason = "index arithmetic within lengths each function checks first; an oracle, not a kernel"
)]

use super::host::{Nvfp4HostMatrix, Q8HostMatrix, bf16_to_f32, e2m1_to_f32, e4m3_to_f32};
use super::weights::{GGML_Q8_0_BLOCK, GGML_Q8_0_BLOCK_BYTES, f16_to_f32};
use super::{
    HEAD_DIM, NVFP4_BLOCK, NVFP4_PER_WORD, Q8_GROUP, ROUTER_WEIGHT_FLOOR, SituParams, exact_len,
    shape,
};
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

/// `y = x * (1 / sqrt(mean(x^2) + eps)) * w` over each row of `n` of the
/// row-major `x` (MLX `fast.rms_norm`).
///
/// # Errors
///
/// `Shape` unless `w` has `n` elements and `x` a whole number of rows.
pub fn rmsnorm(x: &[f32], w: &[f32], n: usize, eps: f32) -> Result<Vec<f32>, Refusal> {
    exact_len("rmsnorm", "weights", Some(n), w.len())?;
    if n == 0 || x.is_empty() || !x.len().is_multiple_of(n) {
        return Err(shape("rmsnorm", format!("{} is not rows of {n}", x.len())));
    }
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(n) {
        let sum: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv = 1.0 / (sum / len_f64(n) + f64::from(eps)).sqrt();
        out.extend(
            row.iter()
                .zip(w)
                .map(|(&v, &g)| narrow(f64::from(v) * inv * f64::from(g))),
        );
    }
    Ok(out)
}

fn softcap(v: f64, cap: f32) -> f64 {
    if cap > 0.0 {
        let c = f64::from(cap);
        c * (v / c).tanh()
    } else {
        v
    }
}

fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

/// `softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap) * score`,
/// elementwise (Go `weightedSwiGLU`, `experts.rs` `weighted_swiglu`).
///
/// # Errors
///
/// `Shape` unless `gate` and `up` have one length.
pub fn situ_act(gate: &[f32], up: &[f32], p: SituParams) -> Result<Vec<f32>, Refusal> {
    exact_len("situ_act", "up", Some(gate.len()), up.len())?;
    Ok(gate
        .iter()
        .zip(up)
        .map(|(&g, &u)| {
            let g = f64::from(g);
            narrow(
                softcap(g, p.gate_cap)
                    * sigmoid(g)
                    * softcap(f64::from(u), p.up_cap)
                    * f64::from(p.score),
            )
        })
        .collect())
}

/// `y = W x` for a `q8_0` matrix.
///
/// # Errors
///
/// `Shape` for `x` of the wrong length.
pub fn q8_0_gemv(m: &Q8HostMatrix, x: &[f32]) -> Result<Vec<f32>, Refusal> {
    exact_len("q8_0_gemv", "x", Some(m.k()), x.len())?;
    let groups = m.k().checked_div(Q8_GROUP).unwrap_or(0);
    let mut y = Vec::with_capacity(m.rows());
    let rows = m
        .q()
        .chunks_exact(m.k())
        .zip(m.scales().chunks_exact(groups))
        .zip(m.biases().chunks_exact(groups));
    for ((row, s_row), b_row) in rows {
        let mut acc = 0.0_f64;
        let pieces = row
            .as_chunks::<Q8_GROUP>()
            .0
            .iter()
            .zip(x.as_chunks::<Q8_GROUP>().0.iter());
        for ((group, xs), (&s, &b)) in pieces.zip(s_row.iter().zip(b_row)) {
            let (s, b) = (f64::from(bf16_to_f32(s)), f64::from(bf16_to_f32(b)));
            for (&qv, &xv) in group.iter().zip(xs) {
                acc += (s * f64::from(qv) + b) * f64::from(xv);
            }
        }
        y.push(narrow(acc));
    }
    Ok(y)
}

/// `y = global_scale * W x` for an NVFP4 matrix.
///
/// # Errors
///
/// `Shape` for `x` of the wrong length.
pub fn nvfp4_gemv(m: &Nvfp4HostMatrix, x: &[f32]) -> Result<Vec<f32>, Refusal> {
    exact_len("nvfp4_gemv", "x", Some(m.k()), x.len())?;
    let words = m.k().checked_div(NVFP4_PER_WORD).unwrap_or(0);
    let blocks = m.k().checked_div(NVFP4_BLOCK).unwrap_or(0);
    let mut y = Vec::with_capacity(m.rows());
    for (row_words, row_scales) in m
        .packed()
        .chunks_exact(words)
        .zip(m.scales().chunks_exact(blocks))
    {
        let mut acc = 0.0_f64;
        let blocks = row_words
            .as_chunks::<2>()
            .0
            .iter()
            .zip(row_scales)
            .zip(x.as_chunks::<NVFP4_BLOCK>().0.iter());
        for ((pair, &code), xs) in blocks {
            let scale = f64::from(e4m3_to_f32(code));
            for (&word, xs) in pair.iter().zip(xs.as_chunks::<NVFP4_PER_WORD>().0.iter()) {
                for (shift, &xv) in (0_u32..).step_by(4).zip(xs) {
                    let nibble = u8::try_from((word >> shift) & 0xf).unwrap_or(0);
                    acc += f64::from(e2m1_to_f32(nibble)) * scale * f64::from(xv);
                }
            }
        }
        y.push(narrow(acc * f64::from(m.global_scale())));
    }
    Ok(y)
}

/// One decode step of Inkling2's short convolution (`conv.rs` `conv_taps`
/// for one token): `state` holds the `n_conv - 1` previous inputs, oldest
/// first (`[n_conv - 1, channels]`), and is shifted with `x` appended.
/// Fixed taps pair `weight[t]` with window position `t`; with `taps`
/// (`[heads, n_conv]`, this token's projected taps) the pairing is by lag
/// and each coefficient gains `taps[c / (channels / heads)][t]`. The result
/// is `(sum + x) / sqrt(n_conv * (taps ? 2 : 1) + 1)`.
///
/// # Errors
///
/// `Shape` for operands of the wrong lengths.
pub fn short_conv(
    x: &[f32],
    weight: &[f32],
    taps: Option<(&[f32], usize)>,
    state: &mut [f32],
    n_conv: usize,
) -> Result<Vec<f32>, Refusal> {
    let channels = x.len();
    let tail = n_conv
        .checked_sub(1)
        .ok_or_else(|| shape("short_conv", "n_conv 0"))?;
    exact_len(
        "short_conv",
        "weight",
        n_conv.checked_mul(channels),
        weight.len(),
    )?;
    exact_len(
        "short_conv",
        "state",
        tail.checked_mul(channels),
        state.len(),
    )?;
    let per_head = match taps {
        Some((t, heads)) => {
            exact_len("short_conv", "taps", heads.checked_mul(n_conv), t.len())?;
            if heads == 0 || !channels.is_multiple_of(heads) {
                return Err(shape("short_conv", "channels not a multiple of heads"));
            }
            channels.checked_div(heads).unwrap_or(1)
        }
        None => 1,
    };
    let at = |row: usize, c: usize| row.checked_mul(channels).and_then(|r| r.checked_add(c));
    let mut out = Vec::with_capacity(channels);
    for (c, &xc) in x.iter().enumerate() {
        let mut sum = 0.0_f64;
        for t in 0..n_conv {
            let mut coef = f64::from(at(t, c).and_then(|i| weight.get(i)).copied().unwrap_or(0.0));
            let position = match taps {
                Some((tp, _)) => {
                    let head = c.checked_div(per_head).unwrap_or(0);
                    let i = head.checked_mul(n_conv).and_then(|h| h.checked_add(t));
                    coef += f64::from(i.and_then(|i| tp.get(i)).copied().unwrap_or(0.0));
                    tail.saturating_sub(t)
                }
                None => t,
            };
            let lagged = if position < tail {
                at(position, c)
                    .and_then(|i| state.get(i))
                    .copied()
                    .unwrap_or(0.0)
            } else {
                xc
            };
            sum += f64::from(lagged) * coef;
        }
        let terms = n_conv
            .checked_mul(if taps.is_some() { 2 } else { 1 })
            .and_then(|n| n.checked_add(1))
            .ok_or(Refusal::Size)?;
        out.push(narrow((sum + f64::from(xc)) / len_f64(terms).sqrt()));
    }
    // The history moves one row older and takes x as its newest row.
    if tail > 0 {
        state.copy_within(channels.., 0);
        let newest = (tail - 1).checked_mul(channels).ok_or(Refusal::Size)?;
        if let Some(row) = state.get_mut(newest..) {
            row.copy_from_slice(x);
        }
    }
    Ok(out)
}

/// Inkling2's router for one token (`experts.rs` `route_experts`):
/// selection `sigmoid(logits) (+ bias)`, NaN ranking lowest; the `top_k`
/// highest (ties to the lower index) in descending order; their weights
/// `sigmoid(logit) / sum(chosen sigmoids)` (Go's `softmax(log sigmoid)`, the
/// sum floored at 1e-20) times `scale`.
///
/// # Errors
///
/// `Shape` for a `top_k` of 0 or past the experts, or a bias of the wrong
/// length.
pub fn moe_router_topk(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    scale: f32,
) -> Result<(Vec<u32>, Vec<f32>), Refusal> {
    if top_k == 0 || top_k > logits.len() {
        return Err(shape("moe_router_topk", "top_k outside 1..=experts"));
    }
    if let Some(b) = bias {
        exact_len("moe_router_topk", "bias", Some(logits.len()), b.len())?;
    }
    let sig: Vec<f64> = logits.iter().map(|&l| sigmoid(f64::from(l))).collect();
    let selection: Vec<f64> = sig
        .iter()
        .enumerate()
        .map(|(e, &s)| {
            let v = s + bias.and_then(|b| b.get(e)).copied().map_or(0.0, f64::from);
            if v.is_nan() { f64::NEG_INFINITY } else { v }
        })
        .collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        let (sa, sb) = (
            selection.get(a).copied().unwrap_or(f64::NEG_INFINITY),
            selection.get(b).copied().unwrap_or(f64::NEG_INFINITY),
        );
        sb.total_cmp(&sa).then(a.cmp(&b))
    });
    order.truncate(top_k);
    let sum: f64 = order
        .iter()
        .map(|&e| sig.get(e).copied().unwrap_or(0.0))
        .sum();
    let sum = sum.max(f64::from(ROUTER_WEIGHT_FLOOR));
    let weights = order
        .iter()
        .map(|&e| narrow(sig.get(e).copied().unwrap_or(0.0) / sum * f64::from(scale)))
        .collect();
    let indices = order
        .iter()
        .map(|&e| u32::try_from(e).map_err(|_| Refusal::Size))
        .collect::<Result<Vec<u32>, Refusal>>()?;
    Ok((indices, weights))
}

/// The shape of one decode attention call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionShape {
    /// Query heads.
    pub heads: usize,
    /// KV heads (`heads` a multiple).
    pub kv_heads: usize,
    /// Keys visible (the query is position `seq_len - 1`).
    pub seq_len: usize,
    /// Rows the cache holds per KV head (`>= seq_len`).
    pub capacity: usize,
    /// Columns of the relative bias table.
    pub distances: usize,
    /// The dot-product scale (`1 / sqrt(head_dim)`).
    pub scale: f32,
}

/// Inkling2's relative-position attention with a per-head sink for one
/// decode token (`attention.rs` `relative_bias_graph` and Go
/// `relativeSDPA`, in the form `softmax over {scale * q.k_j + bias_j} and
/// {sink}`), over `q8_0` K and V caches of `kv_heads * capacity` rows of 128.
/// `bias_j = rel[head][seq_len - 1 - j]` within the table and 0 past it.
///
/// # Errors
///
/// `Shape` for operands of the wrong lengths.
pub fn rel_attn_decode(
    q: &[f32],
    k: &Q8HostMatrix,
    v: &Q8HostMatrix,
    rel: &[f32],
    sink: &[f32],
    s: AttentionShape,
) -> Result<Vec<f32>, Refusal> {
    let kernel = "rel_attn_decode";
    exact_len(kernel, "q", s.heads.checked_mul(HEAD_DIM), q.len())?;
    exact_len(kernel, "rel", s.heads.checked_mul(s.distances), rel.len())?;
    exact_len(kernel, "sink", Some(s.heads), sink.len())?;
    let rows = s.kv_heads.checked_mul(s.capacity);
    for cache in [k, v] {
        exact_len(kernel, "cache rows", rows, cache.rows())?;
        exact_len(kernel, "cache width", Some(HEAD_DIM), cache.k())?;
    }
    if s.kv_heads == 0 || !s.heads.is_multiple_of(s.kv_heads) || s.seq_len > s.capacity {
        return Err(shape(kernel, "heads, KV heads or length"));
    }
    let group = s.heads.checked_div(s.kv_heads).unwrap_or(1);
    let (kd, vd) = (k.dequantize(), v.dequantize());
    let mut out = Vec::with_capacity(q.len());
    for (head, qh) in q.as_chunks::<HEAD_DIM>().0.iter().enumerate() {
        let kv = head.checked_div(group).unwrap_or(0);
        let row0 = kv.checked_mul(s.capacity).ok_or(Refusal::Size)?;
        let sink_h = f64::from(sink.get(head).copied().unwrap_or(0.0));
        let mut scores = Vec::with_capacity(s.seq_len);
        for j in 0..s.seq_len {
            let base = (row0 + j) * HEAD_DIM;
            let krow = kd.get(base..base + HEAD_DIM).unwrap_or_default();
            let dot: f64 = qh.iter().zip(krow).map(|(&a, &b)| f64::from(a) * b).sum();
            let distance = s.seq_len - 1 - j;
            let bias = if distance < s.distances {
                f64::from(
                    rel.get(head * s.distances + distance)
                        .copied()
                        .unwrap_or(0.0),
                )
            } else {
                0.0
            };
            scores.push(f64::from(s.scale) * dot + bias);
        }
        let peak = scores.iter().copied().fold(sink_h, f64::max);
        let mut denom = (sink_h - peak).exp();
        let mut acc = [0.0_f64; HEAD_DIM];
        for (j, &score) in scores.iter().enumerate() {
            let p = (score - peak).exp();
            denom += p;
            let base = (row0 + j) * HEAD_DIM;
            let vrow = vd.get(base..base + HEAD_DIM).unwrap_or_default();
            for (a, &value) in acc.iter_mut().zip(vrow) {
                *a += p * value;
            }
        }
        out.extend(acc.iter().map(|a| narrow(a / denom)));
    }
    Ok(out)
}

/// `y = W x` for a GGML `Q8_0` matrix given as its raw block bytes
/// (`block_q8_0`: a little-endian f16 `d`, then 32 signed quants, per 32
/// weights; `rows x k` row-major), read here block by block, apart from
/// [`super::GgmlQ8HostMatrix`]'s planes.
///
/// # Errors
///
/// `Shape` for a `k` not a multiple of 32, or bytes or `x` of the wrong
/// length.
pub fn ggml_q8_0_gemv(raw: &[u8], rows: usize, k: usize, x: &[f32]) -> Result<Vec<f32>, Refusal> {
    let kernel = "ggml_q8_0_gemv";
    exact_len(kernel, "x", Some(k), x.len())?;
    if k == 0 || !k.is_multiple_of(GGML_Q8_0_BLOCK) {
        return Err(shape(kernel, format!("k {k}")));
    }
    let row_bytes = k / GGML_Q8_0_BLOCK * GGML_Q8_0_BLOCK_BYTES;
    exact_len(kernel, "bytes", rows.checked_mul(row_bytes), raw.len())?;
    let mut y = Vec::with_capacity(rows);
    for row in raw.chunks_exact(row_bytes) {
        let mut acc = 0.0_f64;
        let blocks = row
            .as_chunks::<GGML_Q8_0_BLOCK_BYTES>()
            .0
            .iter()
            .zip(x.as_chunks::<GGML_Q8_0_BLOCK>().0);
        for (block, xs) in blocks {
            let [d0, d1, quants @ ..] = block;
            let d = f64::from(f16_to_f32(u16::from_le_bytes([*d0, *d1])));
            for (&q, &xv) in quants.iter().zip(xs) {
                acc += d * f64::from(i8::from_le_bytes([q])) * f64::from(xv);
            }
        }
        y.push(narrow(acc));
    }
    Ok(y)
}

/// `y = W x` for a bfloat16 matrix (`rows x k` row-major bits).
///
/// # Errors
///
/// `Shape` for bits or `x` of the wrong length.
pub fn bf16_gemv(bits: &[u16], rows: usize, k: usize, x: &[f32]) -> Result<Vec<f32>, Refusal> {
    exact_len("bf16_gemv", "x", Some(k), x.len())?;
    exact_len("bf16_gemv", "weights", rows.checked_mul(k), bits.len())?;
    if k == 0 {
        return Err(shape("bf16_gemv", "k 0"));
    }
    Ok(bits
        .chunks_exact(k)
        .map(|row| {
            narrow(
                row.iter()
                    .zip(x)
                    .map(|(&w, &xv)| f64::from(bf16_to_f32(w)) * f64::from(xv))
                    .sum(),
            )
        })
        .collect())
}

/// `out = a + alpha * b`.
///
/// # Errors
///
/// `Shape` unless `a` and `b` have one length.
pub fn residual_add(a: &[f32], b: &[f32], alpha: f32) -> Result<Vec<f32>, Refusal> {
    exact_len("residual_add", "b", Some(a.len()), b.len())?;
    Ok(a.iter()
        .zip(b)
        .map(|(&x, &y)| narrow(f64::from(x) + f64::from(alpha) * f64::from(y)))
        .collect())
}

/// The `q8_0` K and V caches (`kv_heads * capacity` rows of 128) after one
/// token's `k_new` and `v_new` (`[kv_heads, 128]`) are written at row
/// `kv_head * capacity + pos % capacity`, each row quantized as
/// [`Q8HostMatrix::quantize`] does.
///
/// # Errors
///
/// `Shape` for operands of the wrong lengths or a zero capacity.
pub fn kv_append(
    k: &Q8HostMatrix,
    v: &Q8HostMatrix,
    k_new: &[f32],
    v_new: &[f32],
    kv_heads: usize,
    capacity: usize,
    pos: usize,
) -> Result<(Q8HostMatrix, Q8HostMatrix), Refusal> {
    let kernel = "kv_append";
    if capacity == 0 {
        return Err(shape(kernel, "capacity 0"));
    }
    let width = kv_heads.checked_mul(HEAD_DIM);
    exact_len(kernel, "k_new", width, k_new.len())?;
    exact_len(kernel, "v_new", width, v_new.len())?;
    let slot = pos % capacity;
    let write = |cache: &Q8HostMatrix, rows: &[f32]| -> Result<Q8HostMatrix, Refusal> {
        exact_len(
            kernel,
            "cache rows",
            kv_heads.checked_mul(capacity),
            cache.rows(),
        )?;
        exact_len(kernel, "cache width", Some(HEAD_DIM), cache.k())?;
        let (mut q, mut s, mut b) = (
            cache.q().to_vec(),
            cache.scales().to_vec(),
            cache.biases().to_vec(),
        );
        let groups = HEAD_DIM / Q8_GROUP;
        for (head, row) in rows.as_chunks::<HEAD_DIM>().0.iter().enumerate() {
            let at = head * capacity + slot;
            let one = Q8HostMatrix::quantize(1, HEAD_DIM, row)?;
            let place = |dst: &mut Vec<u8>, from: usize, src: &[u8]| {
                if let Some(d) = dst.get_mut(from..from + src.len()) {
                    d.copy_from_slice(src);
                }
            };
            place(&mut q, at * HEAD_DIM, one.q());
            for g in 0..groups {
                if let (Some(dst), Some(src)) = (s.get_mut(at * groups + g), one.scales().get(g)) {
                    *dst = *src;
                }
                if let (Some(dst), Some(src)) = (b.get_mut(at * groups + g), one.biases().get(g)) {
                    *dst = *src;
                }
            }
        }
        Q8HostMatrix::new(cache.rows(), HEAD_DIM, q, s, b)
    };
    Ok((write(k, k_new)?, write(v, v_new)?))
}

/// Decode attention as [`rel_attn_decode`], for a global layer (`window`
/// 0: positions `0..seq_len`, `seq_len <= capacity`) or a sliding-window
/// one (positions `max(0, seq_len - window)..seq_len`, at most `capacity`
/// of them), position `p` at cache row `kv_head * capacity + p % capacity`
/// (a ring). `bias_p = rel[head][seq_len - 1 - p]` within the table, 0 past
/// it; the sink is one more logit with no value.
///
/// # Errors
///
/// `Shape` for operands of the wrong lengths, or more attended positions
/// than the capacity.
pub fn rel_attn_decode_window(
    q: &[f32],
    k: &Q8HostMatrix,
    v: &Q8HostMatrix,
    rel: &[f32],
    sink: &[f32],
    s: AttentionShape,
    window: usize,
) -> Result<Vec<f32>, Refusal> {
    let kernel = "rel_attn_decode_window";
    exact_len(kernel, "q", s.heads.checked_mul(HEAD_DIM), q.len())?;
    exact_len(kernel, "rel", s.heads.checked_mul(s.distances), rel.len())?;
    exact_len(kernel, "sink", Some(s.heads), sink.len())?;
    let rows = s.kv_heads.checked_mul(s.capacity);
    for cache in [k, v] {
        exact_len(kernel, "cache rows", rows, cache.rows())?;
        exact_len(kernel, "cache width", Some(HEAD_DIM), cache.k())?;
    }
    let start = if window == 0 || s.seq_len <= window {
        0
    } else {
        s.seq_len - window
    };
    if s.kv_heads == 0
        || !s.heads.is_multiple_of(s.kv_heads)
        || s.seq_len == 0
        || s.seq_len - start > s.capacity
    {
        return Err(shape(kernel, "heads, KV heads, length or window"));
    }
    let group = s.heads / s.kv_heads;
    let (kd, vd) = (k.dequantize(), v.dequantize());
    let mut out = Vec::with_capacity(q.len());
    for (head, qh) in q.as_chunks::<HEAD_DIM>().0.iter().enumerate() {
        let row0 = (head / group) * s.capacity;
        let sink_h = f64::from(sink.get(head).copied().unwrap_or(0.0));
        let mut scores = Vec::with_capacity(s.seq_len - start);
        for p in start..s.seq_len {
            let base = (row0 + p % s.capacity) * HEAD_DIM;
            let krow = kd.get(base..base + HEAD_DIM).unwrap_or_default();
            let dot: f64 = qh.iter().zip(krow).map(|(&a, &b)| f64::from(a) * b).sum();
            let distance = s.seq_len - 1 - p;
            let bias = if distance < s.distances {
                f64::from(
                    rel.get(head * s.distances + distance)
                        .copied()
                        .unwrap_or(0.0),
                )
            } else {
                0.0
            };
            scores.push((p, f64::from(s.scale) * dot + bias));
        }
        let peak = scores.iter().map(|x| x.1).fold(sink_h, f64::max);
        let mut denom = (sink_h - peak).exp();
        let mut acc = [0.0_f64; HEAD_DIM];
        for &(p, score) in &scores {
            let w = (score - peak).exp();
            denom += w;
            let base = (row0 + p % s.capacity) * HEAD_DIM;
            let vrow = vd.get(base..base + HEAD_DIM).unwrap_or_default();
            for (a, &value) in acc.iter_mut().zip(vrow) {
                *a += w * value;
            }
        }
        out.extend(acc.iter().map(|a| narrow(a / denom)));
    }
    Ok(out)
}
