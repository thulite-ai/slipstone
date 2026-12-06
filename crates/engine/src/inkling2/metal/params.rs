//! Each kernel's parameter struct as [`Words`], one builder a struct, the
//! fields in the order [`super::msl::SOURCE`] declares them (checked by
//! `tests_source` against the MSL text on any host).
#![forbid(unsafe_code)]
#![allow(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "one argument a field of the MSL struct, in its order"
)]

use super::{MAX_COMMITS, MAX_MIX_SRC, Words};

/// `EmbedP`.
#[must_use]
pub fn embed(hidden: usize, vocab: usize, rows: usize, eps: f32) -> Words {
    Words::new().u(hidden).u(vocab).u(rows).f(eps)
}

/// `ImgP`.
#[must_use]
pub fn image(hidden: usize, rows: usize, base: u32, store_rows: usize) -> Words {
    Words::new()
        .u(hidden)
        .u(rows)
        .u(base as usize)
        .u(store_rows)
}

/// `NormP`.
#[must_use]
pub fn norm(
    n: usize,
    rows: usize,
    in_stride: usize,
    out_stride: usize,
    w_group: usize,
    in_group: usize,
    out_group: usize,
    eps: f32,
) -> Words {
    Words::new()
        .u(n)
        .u(rows)
        .u(in_stride)
        .u(out_stride)
        .u(w_group)
        .u(in_group)
        .u(out_group)
        .f(eps)
}

/// `MixP`: `srcs` past [`MAX_MIX_SRC`] are cut (callers check first).
#[must_use]
pub fn mix(
    hidden: usize,
    rows: usize,
    normalize: bool,
    slot_stride: usize,
    q_stride: usize,
    out_row_stride: usize,
    out_q_stride: usize,
    norm: Option<(usize, f32)>,
    key_eps: f32,
    srcs: &[usize],
) -> Words {
    let n = srcs.len().min(MAX_MIX_SRC);
    let (has_norm, norm_q_stride, norm_eps) = match norm {
        Some((stride, eps)) => (1, stride, eps),
        None => (0, 0, 0.0),
    };
    let mut w = Words::new()
        .u(hidden)
        .u(rows)
        .u(n)
        .u(usize::from(normalize))
        .u(slot_stride)
        .u(q_stride)
        .u(out_row_stride)
        .u(out_q_stride)
        .u(has_norm)
        .f(key_eps)
        .u(norm_q_stride)
        .f(norm_eps);
    for &s in srcs.iter().take(n) {
        w = w.u(s);
    }
    w.zeros(MAX_MIX_SRC.saturating_sub(n))
}

/// `GemvP`.
#[must_use]
pub fn gemv(
    rows: usize,
    k: usize,
    nb: usize,
    x_stride: usize,
    y_stride: usize,
    segs: (usize, usize),
    w_z: usize,
    x_z: usize,
    y_z: usize,
) -> Words {
    Words::new()
        .u(rows)
        .u(k)
        .u(nb)
        .u(x_stride)
        .u(y_stride)
        .u(segs.0)
        .u(segs.1)
        .u(w_z)
        .u(x_z)
        .u(y_z)
}

/// `QPostP`.
#[must_use]
pub fn q_post(
    heads: usize,
    rows: usize,
    in_stride: usize,
    pos0: usize,
    clip: f32,
    alpha: f32,
    floor: f32,
    global: bool,
) -> Words {
    Words::new()
        .u(heads)
        .u(rows)
        .u(in_stride)
        .u(pos0)
        .f(clip)
        .f(alpha)
        .f(floor)
        .u(usize::from(global))
}

/// `KvPostP`.
#[must_use]
pub fn kv_post(
    kvh: usize,
    rows: usize,
    in_stride: usize,
    cols: (usize, usize),
    taps_stride: usize,
    taps_cols: (usize, usize),
    projected: bool,
    n_conv: usize,
    cap: usize,
    pos0: usize,
    q4: bool,
    clip: f32,
    eps: f32,
    ext_rows: usize,
) -> Words {
    Words::new()
        .u(kvh)
        .u(rows)
        .u(in_stride)
        .u(cols.0)
        .u(cols.1)
        .u(taps_stride)
        .u(taps_cols.0)
        .u(taps_cols.1)
        .u(usize::from(projected))
        .u(n_conv)
        .u(cap)
        .u(pos0)
        .u(usize::from(q4))
        .f(clip)
        .f(eps)
        .u(ext_rows)
}

/// One state of `CommitP`: `(state offset, ext offset, channels)` in
/// floats.
pub type Commit = (usize, usize, usize);

/// `CommitP`: entries past [`MAX_COMMITS`] are cut (callers check first).
#[must_use]
pub fn commit(tail: usize, keep: usize, entries: &[Commit]) -> Words {
    let n = entries.len().min(MAX_COMMITS);
    let mut w = Words::new().u(tail).u(keep).u(n).u(0);
    for &(s, e, c) in entries.iter().take(n) {
        w = w.u(s).u(e).u(c).u(0);
    }
    w.zeros(MAX_COMMITS.saturating_sub(n).saturating_mul(4))
}

/// `RelP`.
#[must_use]
pub fn rel(
    heads: usize,
    rows: usize,
    d_rel: usize,
    range: usize,
    in_stride: usize,
    in_col: usize,
    pos0: usize,
    clip: f32,
    alpha: f32,
    floor: f32,
    global: bool,
) -> Words {
    Words::new()
        .u(heads)
        .u(rows)
        .u(d_rel)
        .u(range)
        .u(in_stride)
        .u(in_col)
        .u(pos0)
        .f(clip)
        .f(alpha)
        .f(floor)
        .u(usize::from(global))
}

/// `AttnP`.
#[must_use]
pub fn attn(
    heads: usize,
    kvh: usize,
    cap: usize,
    window: usize,
    range: usize,
    rows: usize,
    pos0: usize,
    chunk: usize,
    nsplit: usize,
    scale: f32,
    q4: bool,
    q_stride: usize,
) -> Words {
    Words::new()
        .u(heads)
        .u(kvh)
        .u(cap)
        .u(window)
        .u(range)
        .u(rows)
        .u(pos0)
        .u(chunk)
        .u(nsplit)
        .f(scale)
        .u(usize::from(q4))
        .u(q_stride)
}

/// `CombineP`.
#[must_use]
pub fn combine(
    heads: usize,
    rows: usize,
    nsplit: usize,
    sink: (usize, usize),
    gate: (usize, usize),
) -> Words {
    Words::new()
        .u(heads)
        .u(rows)
        .u(nsplit)
        .u(sink.0)
        .u(sink.1)
        .u(gate.0)
        .u(gate.1)
}

/// `ConvResP`.
#[must_use]
pub fn conv_res(
    hidden: usize,
    rows: usize,
    n_conv: usize,
    block_start: bool,
    ext_rows: usize,
) -> Words {
    Words::new()
        .u(hidden)
        .u(rows)
        .u(n_conv)
        .u(usize::from(block_start))
        .u(ext_rows)
}

/// `RouterP`.
#[must_use]
pub fn router(experts: usize, rows: usize, top_k: usize, scale: f32) -> Words {
    Words::new().u(experts).u(rows).u(top_k).f(scale)
}

/// `BucketP`.
#[must_use]
pub fn bucket(pairs: usize, experts: usize) -> Words {
    Words::new().u(pairs).u(experts)
}

/// `MoeP`: a bank's planes at word offsets `h_off` (third bits) and
/// `s_off` (scale words), the low bits at 0.
#[must_use]
pub fn moe(
    rows: usize,
    k: usize,
    planes: (usize, usize),
    q3: bool,
    top_k: usize,
    experts: usize,
    x_stride: usize,
    per_route: bool,
    out_stride: usize,
    caps: (f32, f32),
) -> Words {
    Words::new()
        .u(rows)
        .u(k)
        .u(planes.0)
        .u(planes.1)
        .u(usize::from(q3))
        .u(top_k)
        .u(experts)
        .u(x_stride)
        .u(usize::from(per_route))
        .u(out_stride)
        .f(caps.0)
        .f(caps.1)
}

/// `MoeSumP`.
#[must_use]
pub fn moe_sum(hidden: usize, rows: usize, top_k: usize, n_conv: usize, ext_rows: usize) -> Words {
    Words::new()
        .u(hidden)
        .u(rows)
        .u(top_k)
        .u(n_conv)
        .u(ext_rows)
}

/// `GateP`.
#[must_use]
pub fn gate(
    hidden: usize,
    rows: usize,
    rank: usize,
    pair_stride: usize,
    pair_z: usize,
    comp_z: usize,
    w_z: usize,
    out_z: usize,
) -> Words {
    Words::new()
        .u(hidden)
        .u(rows)
        .u(rank)
        .u(pair_stride)
        .u(pair_z)
        .u(comp_z)
        .u(w_z)
        .u(out_z)
}

/// `ArgP`.
#[must_use]
pub fn argmax(
    n: usize,
    rows: usize,
    chunk: usize,
    nchunks: usize,
    cap: f32,
    stride: usize,
) -> Words {
    Words::new()
        .u(n)
        .u(rows)
        .u(chunk)
        .u(nchunks)
        .f(cap)
        .u(stride)
}
