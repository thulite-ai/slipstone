//! Independent `f64` references for the Phase 5 kernels: the low-bit
//! expert projections, the q4 KV append, and split-K decode attention over
//! dequantized rows (the cursor kernels are their Phase 3 and 4 kernels'
//! math, so those references serve them, and the tests check each cursor
//! kernel bit for bit against its parameter twin).
#![forbid(unsafe_code)]
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::integer_division,
    reason = "references over shapes each function checks first"
)]

use super::p5::{LowBitHostMatrix, Q4HostRows};
use super::reference::AttentionShape;
use super::{HEAD_DIM, exact_len, shape};
use crate::Refusal;

fn narrow(v: f64) -> f32 {
    v as f32
}

/// One low-bit matrix times `x`, in `f64` (dequantized `scale * q + bias`).
///
/// # Errors
///
/// `Shape` for an `x` of another length.
pub fn lowbit_gemv(m: &LowBitHostMatrix, x: &[f32]) -> Result<Vec<f32>, Refusal> {
    exact_len("lowbit_gemv", "x", Some(m.k()), x.len())?;
    let w = m.dequantize();
    Ok(w.chunks_exact(m.k())
        .map(|row| {
            narrow(
                row.iter()
                    .zip(x)
                    .map(|(&a, &b)| a * f64::from(b))
                    .sum::<f64>(),
            )
        })
        .collect())
}

/// The routed experts' projection over low-bit banks: for each route `s`,
/// `banks[indices[s]]` times the shared `x` (or route `s`'s row of `x` with
/// `per_route`); a route past the experts gives zeros.
///
/// # Errors
///
/// `Shape` for no experts or an `x` of another length.
pub fn moe_lowbit_gemv(
    banks: &[LowBitHostMatrix],
    indices: &[u32],
    x: &[f32],
    per_route: bool,
) -> Result<Vec<f32>, Refusal> {
    let first = banks
        .first()
        .ok_or_else(|| shape("moe_lowbit_gemv", "no experts"))?;
    let (rows, cols) = (first.rows(), first.k());
    let want = if per_route {
        indices.len().checked_mul(cols)
    } else {
        Some(cols)
    };
    exact_len("moe_lowbit_gemv", "x", want, x.len())?;
    let mut y = Vec::with_capacity(indices.len() * rows);
    for (s, &e) in indices.iter().enumerate() {
        let input = if per_route {
            &x[s * cols..(s + 1) * cols]
        } else {
            x
        };
        match usize::try_from(e).ok().and_then(|e| banks.get(e)) {
            Some(m) => y.extend(lowbit_gemv(m, input)?),
            None => y.extend(core::iter::repeat_n(0.0, rows)),
        }
    }
    Ok(y)
}

/// The q4 K and V caches (`kv_heads * capacity` rows) after one token's
/// `k_new` and `v_new` (`[kv_heads, 128]`) are written at row `kv_head *
/// capacity + pos % capacity`, each row quantized as
/// [`Q4HostRows::quantize`] does.
///
/// # Errors
///
/// `Shape` for operands of the wrong lengths or a zero capacity.
pub fn kv_append_q4(
    k: &Q4HostRows,
    v: &Q4HostRows,
    k_new: &[f32],
    v_new: &[f32],
    kv_heads: usize,
    capacity: usize,
    pos: usize,
) -> Result<(Q4HostRows, Q4HostRows), Refusal> {
    let kernel = "kv_append_q4";
    if capacity == 0 {
        return Err(shape(kernel, "capacity 0"));
    }
    let width = kv_heads.checked_mul(HEAD_DIM);
    exact_len(kernel, "k_new", width, k_new.len())?;
    exact_len(kernel, "v_new", width, v_new.len())?;
    let slot = pos % capacity;
    let write = |cache: &Q4HostRows, rows: &[f32]| -> Result<Q4HostRows, Refusal> {
        exact_len(
            kernel,
            "cache rows",
            kv_heads.checked_mul(capacity),
            cache.rows(),
        )?;
        let (mut q, mut sb) = (cache.words().to_vec(), cache.scale_words().to_vec());
        for (head, row) in rows.as_chunks::<HEAD_DIM>().0.iter().enumerate() {
            let at = head * capacity + slot;
            let one = Q4HostRows::quantize(1, row)?;
            q[at * 16..at * 16 + 16].copy_from_slice(one.words());
            sb[at * 2..at * 2 + 2].copy_from_slice(one.scale_words());
        }
        Q4HostRows::new(cache.rows(), q, sb)
    };
    Ok((write(k, k_new)?, write(v, v_new)?))
}

/// Decode attention over dequantized cache rows (`kd`, `vd`: `kv_heads *
/// capacity` rows of 128), as Phase 3's `rel_attn_decode_window`: GQA, the
/// relative bias `rel[head][seq_len - 1 - p]` within the table (0 past it),
/// the sink as one more logit with no value, the last `window` positions
/// (all for 0), position `p` at row `kv_head * capacity + p % capacity`.
///
/// # Errors
///
/// `Shape` for operands of the wrong lengths, or more attended positions
/// than the capacity.
pub fn rel_attn_decode_rows(
    q: &[f32],
    kd: &[f64],
    vd: &[f64],
    rel: &[f32],
    sink: &[f32],
    s: AttentionShape,
    window: usize,
) -> Result<Vec<f32>, Refusal> {
    let kernel = "rel_attn_decode_rows";
    exact_len(kernel, "q", s.heads.checked_mul(HEAD_DIM), q.len())?;
    exact_len(kernel, "rel", s.heads.checked_mul(s.distances), rel.len())?;
    exact_len(kernel, "sink", Some(s.heads), sink.len())?;
    let rows = s
        .kv_heads
        .checked_mul(s.capacity)
        .and_then(|r| r.checked_mul(HEAD_DIM));
    exact_len(kernel, "k rows", rows, kd.len())?;
    exact_len(kernel, "v rows", rows, vd.len())?;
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
    let mut out = Vec::with_capacity(q.len());
    for (head, qh) in q.as_chunks::<HEAD_DIM>().0.iter().enumerate() {
        let row0 = (head / group) * s.capacity;
        let sink_h = f64::from(sink[head]);
        let mut scores = Vec::with_capacity(s.seq_len - start);
        for p in start..s.seq_len {
            let base = (row0 + p % s.capacity) * HEAD_DIM;
            let dot: f64 = qh
                .iter()
                .zip(&kd[base..base + HEAD_DIM])
                .map(|(&a, &b)| f64::from(a) * b)
                .sum();
            let distance = s.seq_len - 1 - p;
            let bias = if distance < s.distances {
                f64::from(rel[head * s.distances + distance])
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
            for (a, &value) in acc.iter_mut().zip(&vd[base..base + HEAD_DIM]) {
                *a += w * value;
            }
        }
        out.extend(acc.iter().map(|a| narrow(a / denom)));
    }
    Ok(out)
}
