//! Direct Metal Shading Language for the eager Recurloop decode path.
//!
//! One library, compiled by Metal at open with fast math off
//! (`MTLMathModeSafe`, so sums are not reassociated) at MSL 4.0. The
//! compiler may still fuse a multiply and an add, so every product whose
//! rounding error a sum keeps is taken with an explicit `fma`. Every
//! entry has the name and the parameter layout of its PTX twin in
//! [`super::ptx`]: buffers first where the PTX takes a pointer, then one
//! `constant uint&` or `constant float&` per scalar, bound at buffer
//! indices `0..` in the same order. [`ENTRIES`] is that shared launch table.
//!
//! Apple GPUs have no 64-bit float, so every reduction keeps a compensated
//! `f32` pair: two-sum on each addition and an `fma` for each product's
//! rounding error, which returns the sum as if it were taken in twice the
//! working precision and rounded once. Matrix-vector products give each of
//! a row's 32 lanes such a pair and merge the pairs with the same
//! butterfly the PTX uses. Whether a row's sum is taken again is decided
//! across the simdgroup, so all 32 lanes take the same branch and no
//! shuffle reads a lane that has returned.
//!
//! A dot product whose pair sum leaves `f32` is taken again. A term with a
//! non-finite factor decides it (as in the `f64` reference). Otherwise each
//! product is split exactly into the product of its factors' `frexp`
//! mantissas and the sum of their exponents, and the products are summed in
//! bands of 128 exponents from the largest down, each band scaled into
//! range exactly and merged at its own scale. A sum past `f32::MAX` is
//! infinite and any other is returned at the pair's precision, rounded
//! once: a subnormal sum whose high part sits on a tie breaks it by the
//! sign of the low part (2^-150 + 2^-175 is 2^-149). A band that cancels
//! (2^254 - 2^254) leaves the smaller products the sum. The first pass
//! rounds a product under the smallest subnormal as `f32` does (the `f64`
//! reference keeps it).
//!
//! Attention scores are normalized compensated pairs, and the softmax is
//! taken on gaps between pairs, so two keys whose dot products round to one
//! float keep the difference below it. A head whose dot products leave
//! `f32` keeps each at its own scale and takes every gap as a wide sum at
//! the larger one's scale: huge finite keys get weight one or zero, never
//! `Inf - Inf`, and a small key beside them keeps its finite gap.
//!
//! Each RMS normalization scales its row and epsilon by exact powers of two
//! chosen from the larger of the row's largest magnitude and `sqrt(eps)`:
//! the scaled squares and epsilon lie in `[0, 4)`, so neither overflows at
//! `f32::MAX` nor underflows at the smallest admitted epsilon. Each output
//! divides its value's `frexp` mantissa by the root and multiplies by the
//! weight in one rounded product, the remaining power of two split between
//! the factors, so a small value in a huge row keeps its bits against a
//! large weight (2^-23 beside 2^127, weighted 2^127, is 2^-22). `LayerNorm`
//! centres on the row's first element (exact two-sum differences, after
//! scaling down only a row near `f32::MAX`, by at most 2^-35), takes the
//! mean of those differences as a compensated pair, scales the deviations
//! and epsilon the same way and forms each output in one `fma`: a constant
//! row centres to exactly zero and returns the bias, and a one-ULP gap at
//! any finite magnitude survives centring. A finite row that one scale
//! cannot hold (a value the scale rounds, or a non-zero deviation under
//! 2^-90 at it) is taken again with the mean as a band sum and each
//! deviation as a wide sum at its own scale, so 2^-145 beside 2^127 keeps
//! its bits. Indices into the retained tensors are formed in 64 bits.
#![forbid(unsafe_code)]

use crate::ffi::cuda::KernelParam;
use crate::inkling2::EntrySpec;

use KernelParam::{F32, Pointer as P, U32};

/// The MSL language version the library is compiled at (MSL 4.0, Metal 4).
pub const MSL_LANGUAGE: (u32, u32) = (4, 0);

/// Every kernel entry of [`SOURCE`], in source order, with its parameter
/// kinds in binding order. Identical to the PTX module's entry table.
pub const ENTRIES: [EntrySpec; 28] = [
    EntrySpec {
        name: "rr_bf16_gemv_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_q8_gemv_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_gemv_right_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_layernorm_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "rr_rmsnorm_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32, U32, F32, F32],
    },
    EntrySpec {
        name: "rr_rms_scalar_f32",
        params: &[P, P, U32, U32, U32, U32, F32, F32],
    },
    EntrySpec {
        name: "rr_rope_f32",
        params: &[P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_head_rms_f32",
        params: &[P, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "rr_kv_write_f32",
        params: &[P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_causal_gqa_f32",
        params: &[
            P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32, F32,
        ],
    },
    EntrySpec {
        name: "rr_sqrelu_f32",
        params: &[P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_decay_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_tanh_affine_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "rr_hc_mix_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_hc_write_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_sigmoid_mul_f32",
        params: &[P, P, P, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_axpy_gain_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "rr_add_f32",
        params: &[P, P, P, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_mul_vec_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_embed_bf16",
        params: &[P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_embed_q8",
        params: &[P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_gather_f32",
        params: &[P, P, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_fill_f32",
        params: &[P, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "rr_copy_f32",
        params: &[P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_scale_span_f32",
        params: &[P, U32, U32, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "rr_loopcd_f32",
        params: &[P, U32, U32, U32, U32, U32, U32, F32, F32],
    },
    EntrySpec {
        name: "rr_copy_span_f32",
        params: &[P, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_kv_copy_slot_f32",
        params: &[P, U32, U32, U32, U32, U32, U32, U32, U32, U32],
    },
];

/// The kernel library's text.
pub const SOURCE: &str = r"
#include <metal_stdlib>
using namespace metal;

// ---- loads ----

// The bfloat16 at byte o of w (little-endian), widened exactly.
inline float rr_bf16_at(device const uchar* w, ulong o) {
    uint bits = uint(w[o]) | (uint(w[o + 1]) << 8);
    return as_type<float>(bits << 16);
}

// The IEEE half at byte o of w (little-endian), widened exactly.
inline float rr_half_at(device const uchar* w, ulong o) {
    ushort bits = ushort(uint(w[o]) | (uint(w[o + 1]) << 8));
    return float(as_type<half>(bits));
}

// The signed byte at o of w.
inline float rr_i8_at(device const uchar* w, ulong o) {
    uchar raw = w[o];
    return float(as_type<char>(raw));
}

// ---- compensated sums ----

// s + e equals a + b exactly (Knuth's two-sum; safe math keeps the order).
inline float2 rr_two_sum(float a, float b) {
    float s = a + b;
    float bv = s - a;
    float av = s - bv;
    return float2(s, (a - av) + (b - bv));
}

// Add x to the pair (sum, carry).
inline float2 rr_add(float2 acc, float x) {
    float2 t = rr_two_sum(acc.x, x);
    return float2(t.x, acc.y + t.y);
}

// Add the product a * b; the fma recovers the product's rounding error.
inline float2 rr_add_prod(float2 acc, float a, float b) {
    float p = a * b;
    float pe = fma(a, b, -p);
    float2 t = rr_two_sum(acc.x, p);
    return float2(t.x, acc.y + (t.y + pe));
}

// Merge two pairs.
inline float2 rr_merge(float2 a, float2 b) {
    float2 t = rr_two_sum(a.x, b.x);
    return float2(t.x, (a.y + b.y) + t.y);
}

// Round a pair to one float; an infinite or NaN sum stays itself.
inline float rr_round(float2 acc) {
    return isfinite(acc.x) ? acc.x + acc.y : acc.x;
}

// Merge the pairs of a row's 32 lanes in the PTX butterfly order.
inline float2 rr_lanes(float2 acc) {
    for (ushort off = ushort(16); off > ushort(0); off = ushort(off >> 1)) {
        float2 other = float2(simd_shuffle_xor(acc.x, off), simd_shuffle_xor(acc.y, off));
        acc = rr_merge(acc, other);
    }
    return acc;
}

// ---- products past the f32 range ----

// Below the exponent of every finite non-zero product (frexp's exponents
// of two floats sum to at least -296).
constant int RR_NO_EXP = -1024;

// Product exponents per band of a wide sum.
constant int RR_BAND = 128;

// ceil(log2(n)) for n >= 1.
inline int rr_ceil_log2(uint n) {
    return n <= 1u ? 0 : 32 - int(clz(n - 1u));
}

// Floats `step` apart from p.
struct rr_run {
    device const float* p;
    ulong step;
    float at(uint i) const {
        return p[ulong(i) * step];
    }
};

// One row of a bfloat16 matrix from byte `base`, a column at a time.
struct rr_bf16_row {
    device const uchar* w;
    ulong base;
    float at(uint col) const {
        return rr_bf16_at(w, base + ulong(2) * ulong(col));
    }
};

// One row of a Q8_0 matrix from byte `base`: 34-byte blocks of 32 columns,
// an f16 scale and 32 signed bytes. Each weight is exact in f32.
struct rr_q8_row {
    device const uchar* w;
    ulong base;
    float at(uint col) const {
        ulong blk = base + ulong(34) * ulong(col >> 5);
        return rr_half_at(w, blk) * rr_i8_at(w, blk + ulong(2) + ulong(col & 31u));
    }
};

// The factors of term i of two runs' dot product.
struct rr_runs {
    rr_run a;
    rr_run b;
    float lhs(uint i) const {
        return a.at(i);
    }
    float rhs(uint i) const {
        return b.at(i);
    }
};

// The factors of column i of a matrix row's dot product with v.
template <typename Row>
struct rr_row_runs {
    Row row;
    device const float* v;
    float lhs(uint i) const {
        return row.at(i);
    }
    float rhs(uint i) const {
        return v[i];
    }
};

// a * b = (p + pe) * 2^e exactly, for finite non-zero factors: p is the
// product of frexp's mantissas (|p| in [1/4, 1)), pe its rounding error
// from the fma and e the sum of their exponents. Nothing over- or
// underflows at any scale of the factors (2^127 * 2^127 is 1/4 * 2^256).
struct rr_term {
    float p;
    float pe;
    int e;
};

inline rr_term rr_term_of(float a, float b) {
    int ea = 0;
    int eb = 0;
    float ma = frexp(a, ea);
    float mb = frexp(b, eb);
    rr_term t;
    t.p = ma * mb;
    t.pe = fma(ma, mb, -t.p);
    t.e = ea + eb;
    return t;
}

// Add the term scaled by 2^-base (exact inside its band).
inline float2 rr_add_term(float2 acc, rr_term t, int base) {
    float2 s = rr_two_sum(acc.x, ldexp(t.p, t.e - base));
    return float2(s.x, acc.y + (s.y + ldexp(t.pe, t.e - base)));
}

// The pair as (hi, lo): hi the sum rounded, lo the exact rest. hi is zero
// only for a zero pair, and normalized pairs order by hi, then lo.
inline float2 rr_norm(float2 acc) {
    return rr_two_sum(acc.x, acc.y);
}

// A sum kept at its own scale: (v.x + v.y) * 2^e, v normalized.
struct rr_wide {
    float2 v;
    int e;
};

inline float2 rr_rescale(float2 v, int k) {
    return float2(ldexp(v.x, k), ldexp(v.y, k));
}

// t + u * 2^f for a normalized pair u, taken at the scale that puts the
// larger of the two near 2^64; a part more than 2^-213 below it, far under
// the pair's own precision, is dropped.
inline rr_wide rr_wide_add(rr_wide t, float2 u, int f) {
    if (u.x == 0.0f) {
        return t;
    }
    if (t.v.x == 0.0f) {
        t.v = u;
        t.e = f;
        return t;
    }
    int c = max(ilogb(t.v.x) + t.e, ilogb(u.x) + f) - 64;
    t.v = rr_norm(rr_merge(rr_rescale(t.v, t.e - c), rr_rescale(u, f - c)));
    t.e = c;
    return t;
}

// a > b.
inline bool rr_wide_gt(rr_wide a, rr_wide b) {
    return rr_wide_add(a, -b.v, b.e).v.x > 0.0f;
}

// The wide sum rounded once to f32 (infinite when it leaves f32). hi is
// hi + lo rounded at 24 bits, so ldexp is exact unless the sum is
// subnormal; there it rounds hi again, and drops lo. The two roundings
// differ only when hi sits exactly halfway between two subnormals (an odd
// multiple of 2^-150) and lo is not zero: hi then moves one unit toward
// lo, off the tie and onto lo's side, so 2^-150 + 2^-175 rounds to 2^-149
// and 2^-150 - 2^-175 to 0, while an exact 2^-150 or 3 * 2^-150 still
// ties to even (0 and 2^-148).
inline float rr_wide_round(rr_wide t) {
    float hi = t.v.x;
    float lo = t.v.y;
    if (hi != 0.0f && lo != 0.0f && isfinite(hi)) {
        int at = ilogb(hi) + t.e;
        if (at >= -150 && at < -126) {
            // hi in units of 2^-150, exact and under 2^24.
            float units = fabs(ldexp(hi, t.e + 150));
            int whole = int(units);
            if (float(whole) == units && (whole & 1) == 1) {
                uint bits = as_type<uint>(hi);
                hi = as_type<float>((hi > 0.0f) == (lo > 0.0f) ? bits + 1u : bits - 1u);
            }
        }
    }
    return ldexp(hi, t.e);
}

// The wide sum as a pair at unit scale; (Inf, 0) when it leaves f32. A
// subnormal hi keeps no rest (lo is then under 2^-151 and rounds to 0).
inline float2 rr_wide_pair(rr_wide t) {
    float hi = rr_wide_round(t);
    return isfinite(hi) ? float2(hi, ldexp(t.v.y, t.e)) : float2(hi, 0.0f);
}

// What a sum's second look needs from its terms: the IEEE sum of those
// with a non-finite factor (`any` marks one) and the largest exponent of
// the finite non-zero products.
struct rr_scan {
    float special;
    bool any;
    int top;
};

template <typename Src>
inline rr_scan rr_scan_terms(Src s, uint from, uint step, uint n) {
    rr_scan out = {0.0f, false, RR_NO_EXP};
    for (uint i = from; i < n; i += step) {
        float a = s.lhs(i);
        float b = s.rhs(i);
        if (!isfinite(a) || !isfinite(b)) {
            out.special += a * b;
            out.any = true;
        } else if (a != 0.0f && b != 0.0f) {
            out.top = max(out.top, ilogb(a) + ilogb(b) + 2);
        }
    }
    return out;
}

// One band of a wide sum of finite products: the terms whose exponent lies
// in (top - RR_BAND, top], scaled by 2^-base, and `next`, the largest
// exponent under the band. With base = top - 122 + ceil(log2 n) each scaled
// term is below 2^(122 - log2 n) and its error part at least 2^(-53 - log2
// n), so every term is exact and normal and n of them sum under 2^122.
struct rr_band {
    float2 acc;
    int next;
};

template <typename Src>
inline rr_band rr_band_of(Src s, uint from, uint step, uint n, int top, int base) {
    rr_band out = {float2(0.0f, 0.0f), RR_NO_EXP};
    for (uint i = from; i < n; i += step) {
        float a = s.lhs(i);
        float b = s.rhs(i);
        if (a == 0.0f || b == 0.0f) {
            continue;
        }
        rr_term t = rr_term_of(a, b);
        if (t.e > top) {
            continue;
        }
        if (t.e > top - RR_BAND) {
            out.acc = rr_add_term(out.acc, t, base);
        } else {
            out.next = max(out.next, t.e);
        }
    }
    return out;
}

// The sum of two runs' finite products, band by band from the largest
// product exponent `top` down (at most five bands: product exponents span
// [-296, 256]), each merged at its own scale: products past f32 are scaled
// into range exactly, and a band that cancels (2^254 - 2^254) leaves the
// smaller bands the sum.
template <typename Src>
inline rr_wide rr_dot_bands(Src s, uint n, int top) {
    int l = rr_ceil_log2(n);
    rr_wide total = {float2(0.0f, 0.0f), 0};
    while (top != RR_NO_EXP) {
        int base = top - 122 + l;
        rr_band band = rr_band_of(s, 0u, 1u, n, top, base);
        total = rr_wide_add(total, rr_norm(band.acc), base);
        top = band.next;
    }
    return total;
}

// Compensated dot product of two runs of n floats, as a normalized pair. A
// pair that leaves f32 (or whose carry an overflowed two-sum made NaN) is
// taken again: a term with a non-finite factor decides the sum (its IEEE
// product, as in the f64 reference); otherwise the bands give it at any
// scale, (Inf, 0) only when the sum itself leaves f32.
inline float2 rr_dot_pair(rr_run a, rr_run b, uint n) {
    float2 acc = float2(0.0f, 0.0f);
    for (uint i = 0u; i < n; i++) {
        acc = rr_add_prod(acc, a.at(i), b.at(i));
    }
    float2 r = rr_norm(acc);
    if (isfinite(r.x) && isfinite(r.y)) {
        return r;
    }
    rr_runs s = {a, b};
    rr_scan sc = rr_scan_terms(s, 0u, 1u, n);
    if (sc.any) {
        return float2(sc.special, 0.0f);
    }
    return rr_wide_pair(rr_dot_bands(s, n, sc.top));
}

// rr_dot_pair rounded to one float.
inline float rr_dot_run(rr_run a, rr_run b, uint n) {
    return rr_dot_pair(a, b, n).x;
}

// The dot product of two finite runs at its own scale.
inline rr_wide rr_dot_wide(rr_run a, rr_run b, uint n) {
    rr_runs s = {a, b};
    return rr_dot_bands(s, n, rr_scan_terms(s, 0u, 1u, n).top);
}

// A matrix row's dot product with x over k columns, 32 lanes a column
// apart, merged in the PTX butterfly order; every lane returns the total.
// Whether the sum is taken again is decided across the simdgroup: a
// two-sum that overflows inside the butterfly leaves a NaN carry in the
// lanes that merge in one order and not in those that merge in the other
// (-3 * 2^103 + f32::MAX), and every shuffle of the second look needs all
// 32 lanes. It is then taken as in rr_dot_pair, with the special terms,
// the largest exponent and each band's pairs merged across the lanes.
template <typename Row>
inline float rr_row_dot(Row row, device const float* x, uint k, uint lane) {
    float2 acc = float2(0.0f, 0.0f);
    for (uint col = lane; col < k; col += 32u) {
        acc = rr_add_prod(acc, row.at(col), x[col]);
    }
    float r = rr_round(rr_lanes(acc));
    if (!simd_any(!isfinite(r))) {
        return simd_broadcast(r, ushort(0));
    }
    rr_row_runs<Row> s = {row, x};
    rr_scan sc = rr_scan_terms(s, lane, 32u, k);
    for (ushort off = ushort(16); off > ushort(0); off = ushort(off >> 1)) {
        sc.special += simd_shuffle_xor(sc.special, off);
    }
    if (simd_any(sc.any)) {
        return sc.special;
    }
    int top = simd_max(sc.top);
    int l = rr_ceil_log2(k);
    rr_wide total = {float2(0.0f, 0.0f), 0};
    while (top != RR_NO_EXP) {
        int base = top - 122 + l;
        rr_band band = rr_band_of(s, lane, 32u, k, top, base);
        total = rr_wide_add(total, rr_norm(rr_lanes(band.acc)), base);
        top = simd_max(band.next);
    }
    return rr_wide_round(total);
}

// ---- attention ----

// Every element of a head's query and of each key it reads is finite.
inline bool rr_head_finite(
    device const float* qr,
    device const float* k,
    ulong bank,
    ulong width,
    ulong head,
    uint dim,
    uint time)
{
    bool finite = true;
    for (uint i = 0u; i < dim; i++) {
        finite = finite && isfinite(qr[i]);
    }
    for (uint t = 0u; t < time; t++) {
        device const float* kr = k + ((bank + ulong(t)) * width + head);
        for (uint i = 0u; i < dim; i++) {
            finite = finite && isfinite(kr[i]);
        }
    }
    return finite;
}

// a > b for normalized pairs; NaN is never greater.
inline bool rr_pair_gt(float2 a, float2 b) {
    return a.x > b.x || (a.x == b.x && a.y > b.y);
}

// The scaled gap between key ks's dot product with the query and the best
// key's. A wide head takes the key's dot product at its own scale and the
// gap as a wide sum, at the scale of the larger of the two: a key far
// above the best's scale (-1 against a best of 2^-20, kept at 2^-138)
// keeps its finite gap, and only a gap past f32 is -Inf. Otherwise the gap
// is between normalized pairs, (hi - best_hi) + (lo - best_lo), so sums
// that round to one float keep the difference below it (2^128 and 2^128 +
// 2^103), and an infinite or NaN product carries through as in the
// reference.
inline float rr_gqa_gap(
    rr_run qs,
    rr_run ks,
    uint dim,
    bool wide,
    float2 best,
    rr_wide wbest,
    float scale)
{
    if (wide) {
        rr_wide gap = rr_wide_add(rr_dot_wide(qs, ks, dim), -wbest.v, wbest.e);
        return ldexp(gap.v.x * scale, gap.e);
    }
    float2 d = rr_dot_pair(qs, ks, dim);
    return ((d.x - best.x) + (d.y - best.y)) * scale;
}

// ---- norms ----

// The exponent pre with 2^-pre bringing a row of n values whose largest
// magnitude is m under 2^(125 - ceil(log2 n)): each centred difference is
// then under 2^(126 - ceil(log2 n)) and their sum under 2^126. A row
// already there (or with a non-finite m) keeps its scale, so only a row
// near f32::MAX is scaled down, by at most 2^-35, and its small values
// keep their bits (2^-23 beside 2^126 stays exact).
inline int rr_centre_exp(float m, uint n) {
    if (!(m > 0.0f) || !isfinite(m)) {
        return 0;
    }
    return max(0, ilogb(m) + 1 + rr_ceil_log2(n) - 125);
}

// The exponent e of the larger of m and sqrt(eps) * 2^-pre, for a row
// already scaled by 2^-pre. Scaling the row by 2^-e and eps by
// 2^-2(e + pre) leaves every scaled square and epsilon in [0, 4): nothing
// overflows, and whichever of the two sets the scale cannot underflow. 0
// for a non-finite m (the sum then carries it) or when both are zero.
inline int rr_norm_exp(float m, float eps, int pre) {
    if (!isfinite(m)) {
        return 0;
    }
    int e = m > 0.0f ? ilogb(m) : RR_NO_EXP;
    float root = sqrt(eps);
    if (root > 0.0f && isfinite(root)) {
        e = max(e, ilogb(root) - pre);
    }
    return e == RR_NO_EXP ? 0 : e;
}

// eps * 2^-2s in two exact steps, so neither step overflows or underflows
// early (eps = 2^-149 at s = -75 is exactly 2).
inline float rr_eps_at(float eps, int s) {
    return ldexp(ldexp(eps, -s), -s);
}

// sqrt(mean(x^2) + eps) = den * 2^e.
struct rr_rms {
    int e;
    float den;
};

inline rr_rms rr_rms_den(device const float* x, uint n, float inv_n, float eps) {
    float m = 0.0f;
    for (uint i = 0u; i < n; i++) {
        m = max(m, fabs(x[i]));
    }
    int e = rr_norm_exp(m, eps, 0);
    float2 acc = float2(0.0f, 0.0f);
    for (uint i = 0u; i < n; i++) {
        float v = ldexp(x[i], -e);
        acc = rr_add_prod(acc, v, v);
    }
    rr_rms out;
    out.e = e;
    out.den = sqrt(fma(rr_round(acc), inv_n, rr_eps_at(eps, e)));
    return out;
}

// x / den * 2^-e as q * 2^k, the quotient taken on x's frexp mantissa:
// q lies in (1/4, 2 sqrt(n)) for every finite x of the row, where
// ldexp(x, -e) / den would underflow a small x in a huge row (2^-23 at
// e = 127). A non-finite x gives a non-finite q and k = 0.
struct rr_quot {
    float q;
    int k;
};

inline rr_quot rr_quot_of(float x, float den, int e) {
    int ex = 0;
    float mx = frexp(x, ex);
    rr_quot out;
    out.q = mx / den;
    out.k = isfinite(x) ? ex - e : 0;
    return out;
}

// The exponent j that splits 2^k between the factors of
// (q * 2^(k + j)) * (w * 2^-j) so each sits near the square root of the
// product: neither factor over- or underflows unless the product does.
// For finite non-zero q and w.
inline int rr_split(float q, int k, float w) {
    return (ilogb(w) - ilogb(q) - k) / 2;
}

// q * 2^k * w, rounded once (a zero, infinite or NaN factor gives q * w).
inline float rr_mul_pow2(float q, int k, float w) {
    if (q == 0.0f || w == 0.0f || !isfinite(q) || !isfinite(w)) {
        return q * w;
    }
    int j = rr_split(q, k, w);
    return ldexp(q, k + j) * ldexp(w, -j);
}

// q * 2^k * w + b, rounded once (a zero, infinite or NaN factor gives
// fma(q, w, b)).
inline float rr_fma_pow2(float q, int k, float w, float b) {
    if (q == 0.0f || w == 0.0f || !isfinite(q) || !isfinite(w)) {
        return fma(q, w, b);
    }
    int j = rr_split(q, k, w);
    return fma(ldexp(q, k + j), ldexp(w, -j), b);
}

// (v - pivot) - (q1 + q2), with v - pivot taken exactly.
inline float rr_centre(float v, float pivot, float q1, float q2) {
    float2 dv = rr_two_sum(v, -pivot);
    float2 t = rr_two_sum(dv.x, -q1);
    return t.x + ((t.y + dv.y) - q2);
}

// The terms of a row's sum for the bands: each value times one.
struct rr_ones {
    device const float* x;
    float lhs(uint i) const {
        return x[i];
    }
    float rhs(uint) const {
        return 1.0f;
    }
};

// x - mean as a wide sum at the scale of the larger, to the pair's
// precision; x enters as its frexp mantissa and exponent.
inline rr_wide rr_dev(float x, rr_wide mean) {
    int ex = 0;
    float mx = frexp(x, ex);
    rr_wide t = {float2(mx, 0.0f), ex};
    return rr_wide_add(t, -mean.v, mean.e);
}

// LayerNorm of a finite row whose values or deviations are too small for
// the one scale of the plain path, with every quantity at its own scale.
// The mean is the bands' sum over n (a band that cancels, 2^127 - 2^127,
// leaves the small values the sum: [2^127, -2^127, 2^-145, 0] has mean
// 2^-147), each deviation is a wide sum against it, and the variance and
// each output take a deviation's mantissa and exponent apart, as the plain
// path does at its scale: 2^-145 - 2^-147 = 3 * 2^-147 keeps its bits.
inline void rr_layernorm_wide(
    device const float* xr,
    device const float* wr,
    device const float* br,
    device float* yr,
    uint n,
    float eps)
{
    rr_ones s = {xr};
    rr_wide sum = rr_dot_bands(s, n, rr_scan_terms(s, 0u, 1u, n).top);
    float nf = float(n);
    float q1 = sum.v.x / nf;
    float q2 = (fma(-q1, nf, sum.v.x) + sum.v.y) / nf;
    rr_wide mean = {rr_norm(float2(q1, q2)), sum.e};
    // The exponent of the larger of the widest deviation and sqrt(eps).
    int e = RR_NO_EXP;
    for (uint i = 0u; i < n; i++) {
        rr_wide d = rr_dev(xr[i], mean);
        if (d.v.x != 0.0f) {
            e = max(e, ilogb(d.v.x) + d.e);
        }
    }
    float root = sqrt(eps);
    if (root > 0.0f && isfinite(root)) {
        e = max(e, ilogb(root));
    }
    e = e == RR_NO_EXP ? 0 : e;
    float2 sq = float2(0.0f, 0.0f);
    for (uint i = 0u; i < n; i++) {
        rr_wide d = rr_dev(xr[i], mean);
        float v = ldexp(d.v.x, d.e - e);
        sq = rr_add_prod(sq, v, v);
    }
    float den = sqrt(rr_round(sq) / nf + rr_eps_at(eps, e));
    if (den == 0.0f) {
        den = 1.0f;
    }
    for (uint i = 0u; i < n; i++) {
        rr_wide d = rr_dev(xr[i], mean);
        rr_quot t = rr_quot_of(d.v.x, den, e - d.e);
        yr[i] = rr_fma_pow2(t.q, t.k, wr[i], br[i]);
    }
}

// Numerically stable logistic.
inline float rr_sigmoid(float g) {
    if (g >= 0.0f) {
        return 1.0f / (1.0f + precise::exp(-g));
    }
    float z = precise::exp(g);
    return z / (1.0f + z);
}

// ---- exact binary64 software arithmetic on ulong (for LoopCD) ----

constant ulong RR_F64_SIGN = 0x8000000000000000UL;
constant ulong RR_F64_ABS  = 0x7FFFFFFFFFFFFFFFUL;
constant ulong RR_F64_INF  = 0x7FF0000000000000UL;
constant ulong RR_F64_QNAN = 0x7FF8000000000000UL;
constant ulong RR_F64_FRAC = 0x000FFFFFFFFFFFFFUL;
constant ulong RR_F64_IMP  = 0x0010000000000000UL;

// Exact IEEE-754 binary32 -> binary64 widening.
inline ulong rr_f64_from_f32(float x) {
    uint bits = as_type<uint>(x);
    ulong sign = ulong(bits >> 31) << 63;
    uint exp = (bits >> 23) & 0xFFu;
    uint frac = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return frac == 0u ? (sign | RR_F64_INF) : RR_F64_QNAN;
    }
    if (exp == 0u) {
        if (frac == 0u) {
            return sign;
        }
        uint sh = clz(frac) - 8u;
        ulong exp64 = ulong(897u - sh);
        ulong frac64 = ulong((frac << sh) & 0x7FFFFFu) << 29;
        return sign | (exp64 << 52) | frac64;
    }
    return sign | (ulong(exp + 896u) << 52) | (ulong(frac) << 29);
}

// Exact u32 -> binary64 conversion.
inline ulong rr_f64_from_u32(uint n) {
    if (n == 0u) {
        return 0UL;
    }
    uint lz = clz(n);
    ulong exp64 = ulong(1023u + (31u - lz));
    ulong frac64 = (ulong(n) << (21u + lz)) & RR_F64_FRAC;
    return (exp64 << 52) | frac64;
}

// Exact IEEE-754 binary64 -> binary32 round-to-nearest-even narrowing.
inline float rr_f64_to_f32(ulong a) {
    uint sign32 = uint(a >> 63) << 31;
    uint exp64 = uint((a >> 52) & 0x7FFUL);
    ulong frac64 = a & RR_F64_FRAC;
    if (exp64 == 0x7FFu) {
        return as_type<float>(frac64 == 0UL ? (sign32 | 0x7F800000u) : 0x7FC00000u);
    }
    if (exp64 == 0u) {
        return as_type<float>(sign32);
    }
    int exp32 = int(exp64) - 896;
    if (exp32 >= 255) {
        return as_type<float>(sign32 | 0x7F800000u);
    }
    if (exp32 <= 0) {
        uint shift = uint(1 - exp32);
        if (shift > 24u) {
            return as_type<float>(sign32);
        }
        ulong sig = RR_F64_IMP | frac64;
        uint rsh = 29u + shift;
        ulong q = sig >> rsh;
        ulong mid = 1UL << (rsh - 1u);
        ulong rem = sig & ((1UL << rsh) - 1UL);
        if (rem > mid || (rem == mid && (q & 1UL) != 0UL)) {
            q += 1UL;
        }
        return as_type<float>(sign32 | uint(q));
    }
    uint frac32 = uint(frac64 >> 29);
    ulong rem = frac64 & 0x1FFFFFFFUL;
    ulong mid = 0x10000000UL;
    if (rem > mid || (rem == mid && (frac32 & 1u) != 0u)) {
        frac32 += 1u;
        if (frac32 == 0x800000u) {
            frac32 = 0u;
            exp32 += 1;
            if (exp32 >= 255) {
                return as_type<float>(sign32 | 0x7F800000u);
            }
        }
    }
    return as_type<float>(sign32 | (uint(exp32) << 23) | frac32);
}

// Round-to-nearest-even and pack a 56-bit binary64 significand (leading 1 at
// bit 55, fraction at bits 54..3, round at bit 2, sticky at bits 1..0).
inline ulong rr_f64_pack(ulong sign, int exp, ulong sig) {
    if (exp <= 0) {
        uint sh = uint(1 - exp);
        if (sh >= 54u) {
            return sign;
        }
        ulong lost = sig & ((1UL << sh) - 1UL);
        sig = (sig >> sh) | (lost != 0UL ? 1UL : 0UL);
        exp = 0;
    }
    ulong rem = sig & 7UL;
    ulong q = sig >> 3;
    if (rem > 4UL || (rem == 4UL && (q & 1UL) != 0UL)) {
        q += 1UL;
        if (exp == 0) {
            if (q == RR_F64_IMP) {
                exp = 1;
                q = 0UL;
            }
        } else if (q == (RR_F64_IMP << 1)) {
            q = RR_F64_IMP;
            exp += 1;
        }
    }
    if (exp >= 2047) {
        return sign | RR_F64_INF;
    }
    if (exp == 0) {
        return sign | q;
    }
    return sign | (ulong(exp) << 52) | (q & RR_F64_FRAC);
}

// Exact IEEE-754 binary64 addition (round to nearest, ties to even).
inline ulong rr_f64_add(ulong a, ulong b) {
    ulong ma = a & RR_F64_ABS;
    ulong mb = b & RR_F64_ABS;
    if (ma >= RR_F64_INF || mb >= RR_F64_INF) {
        if (ma > RR_F64_INF || mb > RR_F64_INF) {
            return RR_F64_QNAN;
        }
        if (ma == RR_F64_INF && mb == RR_F64_INF) {
            return ((a ^ b) & RR_F64_SIGN) != 0UL ? RR_F64_QNAN : a;
        }
        return ma == RR_F64_INF ? a : b;
    }
    if (ma < mb) {
        ulong ta = a; a = b; b = ta;
        ulong tm = ma; ma = mb; mb = tm;
    }
    ulong sa = a & RR_F64_SIGN;
    ulong sb = b & RR_F64_SIGN;
    if (mb == 0UL) {
        if (ma == 0UL) {
            return sa == sb ? a : 0UL;
        }
        return a;
    }
    int ea = int(ma >> 52);
    ulong fa = ma & RR_F64_FRAC;
    bool a_sub = (ea == 0);
    if (a_sub) {
        ea = 1;
    } else {
        fa |= RR_F64_IMP;
    }
    int eb = int(mb >> 52);
    ulong fb = mb & RR_F64_FRAC;
    if (eb == 0) {
        eb = 1;
    } else {
        fb |= RR_F64_IMP;
    }
    fa <<= 3;
    fb <<= 3;
    uint diff = uint(ea - eb);
    if (diff >= 57u) {
        fb = fb != 0UL ? 1UL : 0UL;
    } else if (diff > 0u) {
        ulong lost = fb & ((1UL << diff) - 1UL);
        fb = (fb >> diff) | (lost != 0UL ? 1UL : 0UL);
    }
    if (sa == sb) {
        ulong sum = fa + fb;
        int exp = ea;
        if (a_sub) {
            if ((sum & 0x0080000000000000UL) != 0UL) {
                return sa | (1UL << 52) | ((sum >> 3) & RR_F64_FRAC);
            }
            return sa | (sum >> 3);
        }
        if ((sum & 0x0100000000000000UL) != 0UL) {
            sum = (sum >> 1) | (sum & 1UL);
            exp += 1;
        }
        return rr_f64_pack(sa, exp, sum);
    }
    if (ma == mb) {
        return 0UL;
    }
    ulong d = fa - fb;
    if (a_sub) {
        return sa | (d >> 3);
    }
    uint lz = uint(clz(d));
    int shift = int(lz) - 8;
    if (shift > 0) {
        d <<= uint(shift);
        ea -= shift;
    }
    return rr_f64_pack(sa, ea, d);
}

inline ulong rr_f64_sub(ulong a, ulong b) {
    return rr_f64_add(a, b ^ RR_F64_SIGN);
}

// Exact IEEE-754 binary64 multiplication (round to nearest, ties to even).
inline ulong rr_f64_mul(ulong a, ulong b) {
    ulong sign = (a ^ b) & RR_F64_SIGN;
    ulong ma = a & RR_F64_ABS;
    ulong mb = b & RR_F64_ABS;
    if (ma >= RR_F64_INF || mb >= RR_F64_INF) {
        if (ma > RR_F64_INF || mb > RR_F64_INF || ma == 0UL || mb == 0UL) {
            return RR_F64_QNAN;
        }
        return sign | RR_F64_INF;
    }
    if (ma == 0UL || mb == 0UL) {
        return sign;
    }
    int ea = int(ma >> 52);
    ulong fa = ma & RR_F64_FRAC;
    if (ea == 0) {
        uint sh = uint(clz(fa)) - 11u;
        fa <<= sh;
        ea = 1 - int(sh);
    } else {
        fa |= RR_F64_IMP;
    }
    int eb = int(mb >> 52);
    ulong fb = mb & RR_F64_FRAC;
    if (eb == 0) {
        uint sh = uint(clz(fb)) - 11u;
        fb <<= sh;
        eb = 1 - int(sh);
    } else {
        fb |= RR_F64_IMP;
    }
    ulong a63 = fa << 11;
    ulong b63 = fb << 11;
    ulong hi = mulhi(a63, b63);
    ulong lo = a63 * b63;
    int exp = ea + eb - 1023;
    ulong sig;
    if ((hi & RR_F64_SIGN) != 0UL) {
        exp += 1;
        sig = (hi >> 8) | (((hi & 0xFFUL) | lo) != 0UL ? 1UL : 0UL);
    } else {
        sig = (hi >> 7) | (((hi & 0x7FUL) | lo) != 0UL ? 1UL : 0UL);
    }
    return rr_f64_pack(sign, exp, sig);
}

// Exact IEEE-754 binary64 division (round to nearest, ties to even).
inline ulong rr_f64_div(ulong a, ulong b) {
    ulong sign = (a ^ b) & RR_F64_SIGN;
    ulong ma = a & RR_F64_ABS;
    ulong mb = b & RR_F64_ABS;
    if (ma >= RR_F64_INF || mb >= RR_F64_INF) {
        if (ma > RR_F64_INF || mb > RR_F64_INF || (ma == RR_F64_INF && mb == RR_F64_INF)) {
            return RR_F64_QNAN;
        }
        return ma == RR_F64_INF ? (sign | RR_F64_INF) : sign;
    }
    if (mb == 0UL) {
        return ma == 0UL ? RR_F64_QNAN : (sign | RR_F64_INF);
    }
    if (ma == 0UL) {
        return sign;
    }
    int ea = int(ma >> 52);
    ulong fa = ma & RR_F64_FRAC;
    if (ea == 0) {
        uint sh = uint(clz(fa)) - 11u;
        fa <<= sh;
        ea = 1 - int(sh);
    } else {
        fa |= RR_F64_IMP;
    }
    int eb = int(mb >> 52);
    ulong fb = mb & RR_F64_FRAC;
    if (eb == 0) {
        uint sh = uint(clz(fb)) - 11u;
        fb <<= sh;
        eb = 1 - int(sh);
    } else {
        fb |= RR_F64_IMP;
    }
    int exp = ea - eb + 1023;
    if (fa < fb) {
        fa <<= 1;
        exp -= 1;
    }
    ulong rem = fa;
    ulong q = 0UL;
    for (uint i = 0u; i < 55u; i++) {
        q <<= 1;
        if (rem >= fb) {
            rem -= fb;
            q |= 1UL;
        }
        rem <<= 1;
    }
    ulong sig = (q << 1) | (rem != 0UL ? 1UL : 0UL);
    return rr_f64_pack(sign, exp, sig);
}

// Exact IEEE-754 binary64 square root (round to nearest, ties to even).
inline ulong rr_f64_sqrt(ulong a) {
    ulong ma = a & RR_F64_ABS;
    if (ma == 0UL) {
        return a;
    }
    if (ma > RR_F64_INF || (a & RR_F64_SIGN) != 0UL) {
        return RR_F64_QNAN;
    }
    if (ma == RR_F64_INF) {
        return a;
    }
    int ea = int(ma >> 52);
    ulong fa = ma & RR_F64_FRAC;
    if (ea == 0) {
        uint sh = uint(clz(fa)) - 11u;
        fa <<= sh;
        ea = 1 - int(sh);
    } else {
        fa |= RR_F64_IMP;
    }
    int unb = ea - 1023;
    if ((unb & 1) != 0) {
        fa <<= 1;
        unb -= 1;
    }
    int exp = (unb / 2) + 1023;
    ulong rem = 0UL;
    ulong q = 0UL;
    for (uint i = 0u; i < 55u; i++) {
        ulong next2 = i < 27u ? ((fa >> (52u - 2u * i)) & 3UL) : 0UL;
        rem = (rem << 2) | next2;
        ulong trial = (q << 2) | 1UL;
        if (rem >= trial) {
            rem -= trial;
            q = (q << 1) | 1UL;
        } else {
            q <<= 1;
        }
    }
    ulong sig = (q << 1) | (rem != 0UL ? 1UL : 0UL);
    return rr_f64_pack(0UL, exp, sig);
}

// ---- kernels ----

kernel void rr_bf16_gemv_f32(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& k [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& ldx [[buffer(6)]],
    constant uint& ldy [[buffer(7)]],
    constant uint& woff [[buffer(8)]],
    constant uint& xoff [[buffer(9)]],
    constant uint& yoff [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    uint row = tg.x;
    uint b = tg.y;
    uint lane = tid.x;
    if (row >= rows || b >= batch) {
        return;
    }
    rr_bf16_row wr = {w, ulong(woff) + ulong(2) * ulong(row) * ulong(k)};
    float r = rr_row_dot(wr, x + (b * ldx + xoff), k, lane);
    if (lane == 0u) {
        y[b * ldy + row + yoff] = r;
    }
}

kernel void rr_q8_gemv_f32(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& k [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& ldx [[buffer(6)]],
    constant uint& ldy [[buffer(7)]],
    constant uint& woff [[buffer(8)]],
    constant uint& xoff [[buffer(9)]],
    constant uint& yoff [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    uint row = tg.x;
    uint b = tg.y;
    uint lane = tid.x;
    if (row >= rows || b >= batch) {
        return;
    }
    rr_q8_row wr = {w, ulong(woff) + ulong(34) * ulong(row) * ulong(k >> 5)};
    float r = rr_row_dot(wr, x + (b * ldx + xoff), k, lane);
    if (lane == 0u) {
        y[b * ldy + row + yoff] = r;
    }
}

kernel void rr_gemv_right_f32(
    device const float* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& ldx [[buffer(6)]],
    constant uint& woff [[buffer(7)]],
    constant uint& xoff [[buffer(8)]],
    constant uint& yoff [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    uint col = tg.x;
    uint b = tg.y;
    if (col >= cols || b >= batch) {
        return;
    }
    rr_run xs = {x + (b * ldx + xoff), ulong(1)};
    rr_run ws = {w + (ulong(woff) + ulong(col)), ulong(cols)};
    y[b * cols + col + yoff] = rr_dot_run(xs, ws, rows);
}

kernel void rr_layernorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& xoff [[buffer(6)]],
    constant uint& woff [[buffer(7)]],
    constant uint& boff [[buffer(8)]],
    constant uint& yoff [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    uint row = tg.x;
    if (row >= batch || n == 0u) {
        return;
    }
    device const float* xr = x + (row * n + xoff);
    float m = 0.0f;
    bool finite = true;
    for (uint i = 0u; i < n; i++) {
        m = max(m, fabs(xr[i]));
        finite = finite && isfinite(xr[i]);
    }
    // Any finite row with huge values (>= 2^30) goes directly to the exact
    // band-summed wide path so cancelling extreme values never rounds away a
    // tiny residual mean (e.g. [2^121, -2^121, 2^-149 x 6]).
    float tiny = ldexp(1.0f, -90);
    if (finite && m >= ldexp(1.0f, 30)) {
        rr_layernorm_wide(xr, w + ulong(woff), bias + ulong(boff), y + (row * n + yoff), n, eps);
        return;
    }
    int pre = rr_centre_exp(m, n);
    float s = ldexp(1.0f, -pre);
    float pivot = xr[0] * s;
    float2 shift = float2(0.0f, 0.0f);
    // Any finite row with tiny non-zero inputs (< 2^-90), scale-rounded inputs,
    // or tiny mean/deviation corrections also takes the exact wide path.
    bool small = false;
    for (uint i = 0u; i < n; i++) {
        float v = xr[i] * s;
        small = small || ldexp(v, pre) != xr[i] || (v != 0.0f && fabs(v) < tiny);
        float2 dv = rr_two_sum(v, -pivot);
        shift = rr_add(shift, dv.x);
        shift.y = shift.y + dv.y;
    }
    float nf = float(n);
    float q1 = shift.x / nf;
    float q2 = (fma(-q1, nf, shift.x) + shift.y) / nf;
    small = small || (q2 != 0.0f && fabs(q2) < tiny);
    // Deviations and epsilon go to the scale of the larger of the widest
    // deviation and sqrt(eps): a row of tiny values keeps its variance.
    float md = 0.0f;
    for (uint i = 0u; i < n; i++) {
        float c = rr_centre(xr[i] * s, pivot, q1, q2);
        md = max(md, fabs(c));
        small = small || (c != 0.0f && fabs(c) < tiny);
    }
    if (small && finite) {
        rr_layernorm_wide(xr, w + ulong(woff), bias + ulong(boff), y + (row * n + yoff), n, eps);
        return;
    }
    int e = rr_norm_exp(md, eps, pre);
    float2 sq = float2(0.0f, 0.0f);
    for (uint i = 0u; i < n; i++) {
        float d = ldexp(rr_centre(xr[i] * s, pivot, q1, q2), -e);
        sq = rr_add_prod(sq, d, d);
    }
    float den = sqrt(rr_round(sq) / nf + rr_eps_at(eps, e + pre));
    if (den == 0.0f) {
        den = 1.0f;
    }
    // Each output is its deviation's quotient times the weight plus the
    // bias in one fma, with the scale split between the factors.
    for (uint i = 0u; i < n; i++) {
        rr_quot t = rr_quot_of(rr_centre(xr[i] * s, pivot, q1, q2), den, e);
        y[row * n + i + yoff] = rr_fma_pow2(t.q, t.k, w[ulong(woff) + ulong(i)], bias[ulong(boff) + ulong(i)]);
    }
}

kernel void rr_rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& has [[buffer(5)]],
    constant uint& xoff [[buffer(6)]],
    constant uint& woff [[buffer(7)]],
    constant uint& yoff [[buffer(8)]],
    constant float& inv_n [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    uint row = tg.x;
    if (row >= batch) {
        return;
    }
    device const float* xr = x + (row * n + xoff);
    rr_rms sd = rr_rms_den(xr, n, inv_n, eps);
    float den = sd.den == 0.0f ? 1.0f : sd.den;
    for (uint i = 0u; i < n; i++) {
        rr_quot t = rr_quot_of(xr[i], den, sd.e);
        y[row * n + i + yoff] = has != 0u ? rr_mul_pow2(t.q, t.k, w[ulong(woff) + ulong(i)]) : ldexp(t.q, t.k);
    }
}

kernel void rr_rms_scalar_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& xoff [[buffer(4)]],
    constant uint& yoff [[buffer(5)]],
    constant float& inv_n [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    uint row = tg.x;
    if (row >= batch) {
        return;
    }
    rr_rms sd = rr_rms_den(x + (row * n + xoff), n, inv_n, eps);
    y[yoff + row] = ldexp(sd.den, sd.e);
}

kernel void rr_rope_f32(
    device float* x [[buffer(0)]],
    device const float* freq [[buffer(1)]],
    constant uint& heads [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& xoff [[buffer(5)]],
    constant uint& foff [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    uint h = tg.x;
    uint b = tg.y;
    if (h >= heads || b >= batch) {
        return;
    }
    uint base = (b * heads + h) * dim + xoff;
    for (uint j = 0u; j < dim / 2u; j++) {
        ulong f = ulong(foff) + ulong(2) * ulong(j);
        float c = freq[f];
        float s = freq[f + ulong(1)];
        float x0 = x[base + 2u * j];
        float x1 = x[base + 2u * j + 1u];
        x[base + 2u * j] = x0 * c - x1 * s;
        x[base + 2u * j + 1u] = x0 * s + x1 * c;
    }
}

kernel void rr_head_rms_f32(
    device float* x [[buffer(0)]],
    constant uint& heads [[buffer(1)]],
    constant uint& dim [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& xoff [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    uint h = tg.x;
    uint b = tg.y;
    if (h >= heads || b >= batch || dim == 0u) {
        return;
    }
    device float* xr = x + ((b * heads + h) * dim + xoff);
    rr_rms sd = rr_rms_den(xr, dim, 1.0f / float(dim), eps);
    float den = sd.den == 0.0f ? 1.0f : sd.den;
    for (uint i = 0u; i < dim; i++) {
        rr_quot t = rr_quot_of(xr[i], den, sd.e);
        xr[i] = ldexp(t.q, t.k);
    }
}

kernel void rr_kv_write_f32(
    device float* kv [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint& lane0 [[buffer(2)]],
    constant uint& slot [[buffer(3)]],
    constant uint& pos [[buffer(4)]],
    constant uint& cap [[buffer(5)]],
    constant uint& slots [[buffer(6)]],
    constant uint& width [[buffer(7)]],
    constant uint& stride [[buffer(8)]],
    constant uint& batch [[buffer(9)]],
    constant uint& soff [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint col = tg.x * ntg.x + tid.x;
    uint b = tg.y;
    if (col >= width || b >= batch) {
        return;
    }
    ulong lane = ulong(lane0) + ulong(b);
    ulong at = ((lane * ulong(slots) + ulong(slot)) * ulong(cap) + ulong(pos)) * ulong(width) + ulong(col);
    kv[at] = src[b * stride + col + soff];
}

kernel void rr_causal_gqa_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& kv_heads [[buffer(5)]],
    constant uint& dim [[buffer(6)]],
    constant uint& time [[buffer(7)]],
    constant uint& cap [[buffer(8)]],
    constant uint& slots [[buffer(9)]],
    constant uint& slot [[buffer(10)]],
    constant uint& lane0 [[buffer(11)]],
    constant uint& group [[buffer(12)]],
    constant uint& batch [[buffer(13)]],
    constant uint& qoff [[buffer(14)]],
    constant uint& ooff [[buffer(15)]],
    constant float& scale [[buffer(16)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    uint h = tg.x;
    uint b = tg.y;
    if (h >= heads || b >= batch || group == 0u || time == 0u) {
        return;
    }
    ulong width = ulong(kv_heads) * ulong(dim);
    ulong bank = ((ulong(lane0) + ulong(b)) * ulong(slots) + ulong(slot)) * ulong(cap);
    ulong head = ulong(h / group) * ulong(dim);
    device const float* qr = q + ((b * heads + h) * dim + qoff);
    device float* orow = out + ((b * heads + h) * dim + ooff);
    rr_run qs = {qr, ulong(1)};
    // The softmax is taken on gaps between compensated dot products, scaled
    // after: the best key's gap is then exactly 0 (dot * scale - best could
    // be fused into one fma at one site and not another, leaving a residue).
    // A key whose dot product with the query leaves f32 (any finite key
    // may: write_k admits them) marks the head wide.
    float2 best = float2(-INFINITY, 0.0f);
    bool wide = false;
    for (uint t = 0u; t < time; t++) {
        rr_run ks = {k + ((bank + ulong(t)) * width + head), ulong(1)};
        float2 dot = rr_dot_pair(qs, ks, dim);
        wide = wide || !isfinite(dot.x);
        best = rr_pair_gt(dot, best) ? dot : best;
    }
    // A wide head of finite values finds its best key among dot products
    // kept at their own scale, so huge finite keys get weight one or zero,
    // never Inf - Inf. An infinite or NaN value keeps the plain pairs.
    wide = wide && rr_head_finite(qr, k, bank, width, head, dim, time);
    rr_wide wbest = {float2(0.0f, 0.0f), 0};
    if (wide) {
        for (uint t = 0u; t < time; t++) {
            rr_run ks = {k + ((bank + ulong(t)) * width + head), ulong(1)};
            rr_wide dot = rr_dot_wide(qs, ks, dim);
            if (t == 0u || rr_wide_gt(dot, wbest)) {
                wbest = dot;
            }
        }
    }
    // exp of each scaled gap: the best key gives exp(0) = 1, and a gap that
    // leaves f32 gives exp(-Inf) = 0.
    float2 total = float2(0.0f, 0.0f);
    for (uint t = 0u; t < time; t++) {
        rr_run ks = {k + ((bank + ulong(t)) * width + head), ulong(1)};
        total = rr_add(total, precise::exp(rr_gqa_gap(qs, ks, dim, wide, best, wbest, scale)));
    }
    float inv = 1.0f / rr_round(total);
    for (uint i = 0u; i < dim; i++) {
        orow[i] = 0.0f;
    }
    for (uint t = 0u; t < time; t++) {
        rr_run ks = {k + ((bank + ulong(t)) * width + head), ulong(1)};
        device const float* vr = v + ((bank + ulong(t)) * width + head);
        float weight = precise::exp(rr_gqa_gap(qs, ks, dim, wide, best, wbest, scale)) * inv;
        for (uint i = 0u; i < dim; i++) {
            orow[i] = fma(weight, vr[i], orow[i]);
        }
    }
}

kernel void rr_sqrelu_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant uint& xoff [[buffer(3)]],
    constant uint& yoff [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint i = tg.x * ntg.x + tid.x;
    if (i >= n) {
        return;
    }
    // Halve first (exact): r * r overflows once r passes sqrt(f32::MAX),
    // half of it only once r passes sqrt(2 * f32::MAX).
    float r = max(x[i + xoff], 0.0f);
    y[i + yoff] = (0.5f * r) * r;
}

kernel void rr_decay_f32(
    device float* x [[buffer(0)]],
    device const float* decay [[buffer(1)]],
    device const float* drive [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& xoff [[buffer(5)]],
    constant uint& doff [[buffer(6)]],
    constant uint& joff [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint i = tg.x * ntg.x + tid.x;
    uint b = tg.y;
    if (i >= n || b >= batch) {
        return;
    }
    uint at = b * n + i;
    x[at + xoff] = fma(decay[ulong(doff) + ulong(i)], x[at + xoff], drive[at + joff]);
}

kernel void rr_tanh_affine_f32(
    device const float* raw [[buffer(0)]],
    device const float* base [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& group [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& roff [[buffer(5)]],
    constant uint& boff [[buffer(6)]],
    constant uint& ooff [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    uint c = tg.x;
    uint b = tg.y;
    if (c >= group || b >= batch) {
        return;
    }
    uint at = b * group + c;
    out[at + ooff] = base[ulong(boff) + ulong(c)] + scale * precise::tanh(raw[at + roff]);
}

kernel void rr_hc_mix_f32(
    device const float* s0 [[buffer(0)]],
    device const float* s1 [[buffer(1)]],
    device const float* a0 [[buffer(2)]],
    device const float* a1 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& d [[buffer(5)]],
    constant uint& batch [[buffer(6)]],
    constant uint& row [[buffer(7)]],
    constant uint& s0off [[buffer(8)]],
    constant uint& s1off [[buffer(9)]],
    constant uint& a0off [[buffer(10)]],
    constant uint& a1off [[buffer(11)]],
    constant uint& yoff [[buffer(12)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint i = tg.x * ntg.x + tid.x;
    uint b = tg.y;
    if (i >= d || b >= batch) {
        return;
    }
    uint r = b * 3u + row;
    uint at = b * d + i;
    y[at + yoff] = a0[a0off + r] * s0[at + s0off] + a1[a1off + r] * s1[at + s1off];
}

kernel void rr_hc_write_f32(
    device const float* y [[buffer(0)]],
    device const float* beta [[buffer(1)]],
    device const float* upd [[buffer(2)]],
    device float* s [[buffer(3)]],
    constant uint& d [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& yoff [[buffer(6)]],
    constant uint& boff [[buffer(7)]],
    constant uint& uoff [[buffer(8)]],
    constant uint& soff [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint i = tg.x * ntg.x + tid.x;
    uint b = tg.y;
    if (i >= d || b >= batch) {
        return;
    }
    uint at = b * d + i;
    s[at + soff] = y[at + yoff] + beta[boff + b] * upd[at + uoff];
}

kernel void rr_sigmoid_mul_f32(
    device const float* carried [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& coff [[buffer(4)]],
    constant uint& goff [[buffer(5)]],
    constant uint& ooff [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint i = tg.x * ntg.x + tid.x;
    if (i >= n) {
        return;
    }
    out[i + ooff] = carried[i + coff] * rr_sigmoid(gate[i + goff]);
}

kernel void rr_axpy_gain_f32(
    device const float* a [[buffer(0)]],
    device const float* dir [[buffer(1)]],
    device const float* gain [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& aoff [[buffer(6)]],
    constant uint& boff [[buffer(7)]],
    constant uint& goff [[buffer(8)]],
    constant uint& ooff [[buffer(9)]],
    constant float& alpha [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint i = tg.x * ntg.x + tid.x;
    uint b = tg.y;
    if (i >= n || b >= batch) {
        return;
    }
    float g = gain[goff + b] * alpha;
    uint at = b * n + i;
    out[at + ooff] = fma(g, dir[at + boff], a[at + aoff]);
}

kernel void rr_add_f32(
    device const float* a [[buffer(0)]],
    device const float* c [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& aoff [[buffer(4)]],
    constant uint& boff [[buffer(5)]],
    constant uint& ooff [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint i = tg.x * ntg.x + tid.x;
    if (i >= n) {
        return;
    }
    out[i + ooff] = a[i + aoff] + c[i + boff];
}

kernel void rr_mul_vec_f32(
    device const float* a [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& aoff [[buffer(5)]],
    constant uint& soff [[buffer(6)]],
    constant uint& ooff [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint i = tg.x * ntg.x + tid.x;
    uint b = tg.y;
    if (i >= n || b >= batch) {
        return;
    }
    uint at = b * n + i;
    out[at + ooff] = a[at + aoff] * scale[ulong(soff) + ulong(i)];
}

kernel void rr_embed_bf16(
    device const uchar* w [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& token [[buffer(2)]],
    constant uint& d [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& woff [[buffer(5)]],
    constant uint& doff [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint col = tg.x * ntg.x + tid.x;
    uint b = tg.y;
    if (col >= d || b >= batch) {
        return;
    }
    ulong o = ulong(woff) + ulong(2) * (ulong(token) * ulong(d) + ulong(col));
    dst[b * d + col + doff] = rr_bf16_at(w, o);
}

kernel void rr_embed_q8(
    device const uchar* w [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& token [[buffer(2)]],
    constant uint& d [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& woff [[buffer(5)]],
    constant uint& doff [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint col = tg.x * ntg.x + tid.x;
    uint b = tg.y;
    if (col >= d || b >= batch) {
        return;
    }
    ulong blk = ulong(woff) + ulong(34) * (ulong(token) * ulong(d >> 5) + ulong(col >> 5));
    dst[b * d + col + doff] = rr_half_at(w, blk) * rr_i8_at(w, blk + ulong(2) + ulong(col & 31u));
}

kernel void rr_gather_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& lane0 [[buffer(2)]],
    constant uint& pos [[buffer(3)]],
    constant uint& cap [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant uint& batch [[buffer(6)]],
    constant uint& drow [[buffer(7)]],
    constant uint& doff [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint col = tg.x * ntg.x + tid.x;
    uint b = tg.y;
    if (col >= width || b >= batch) {
        return;
    }
    ulong from = ((ulong(lane0) + ulong(b)) * ulong(cap) + ulong(pos)) * ulong(width) + ulong(col);
    dst[(drow + b) * width + col + doff] = src[from];
}

kernel void rr_fill_f32(
    device float* dst [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    constant uint& off [[buffer(2)]],
    constant uint& off_hi [[buffer(3)]],
    constant float& value [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint i = tg.x * ntg.x + tid.x;
    if (i >= n) {
        return;
    }
    ulong at = ((ulong(off_hi) << 32) | ulong(off)) + ulong(i);
    dst[at] = value;
}

kernel void rr_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant uint& soff [[buffer(3)]],
    constant uint& doff [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint i = tg.x * ntg.x + tid.x;
    if (i >= n) {
        return;
    }
    dst[ulong(doff) + ulong(i)] = src[ulong(soff) + ulong(i)];
}

kernel void rr_scale_span_f32(
    device float* buf [[buffer(0)]],
    constant uint& lane [[buffer(1)]],
    constant uint& slot [[buffer(2)]],
    constant uint& pos [[buffer(3)]],
    constant uint& cap [[buffer(4)]],
    constant uint& slots [[buffer(5)]],
    constant uint& width [[buffer(6)]],
    constant float& factor [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint i = tg.x * ntg.x + tid.x;
    if (i >= width) {
        return;
    }
    ulong at = ((ulong(lane) * ulong(slots) + ulong(slot)) * ulong(cap) + ulong(pos)) * ulong(width) + ulong(i);
    buf[at] = buf[at] * factor;
}

kernel void rr_loopcd_f32(
    device float* buf [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& moff [[buffer(3)]],
    constant uint& roff [[buffer(4)]],
    constant uint& eoff [[buffer(5)]],
    constant uint& yoff [[buffer(6)]],
    constant float& omega [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    uint row = tg.x;
    if (row >= batch || n == 0u) {
        return;
    }
    device const float* mr = buf + (row * n + moff);
    device const float* rr = buf + (row * n + roff);
    device float* er = buf + (row * n + eoff);
    device float* yr = buf + (row * n + yoff);
    ulong w64 = rr_f64_from_f32(omega);
    ulong eps64 = rr_f64_from_f32(eps);
    ulong n64 = rr_f64_from_u32(n);
    ulong sum_m = 0UL;
    ulong sum_e = 0UL;
    for (uint i = 0u; i < n; i++) {
        ulong m64 = rr_f64_from_f32(mr[i]);
        ulong r64 = rr_f64_from_f32(rr[i]);
        ulong e64 = rr_f64_add(m64, rr_f64_mul(w64, rr_f64_sub(m64, r64)));
        sum_m = rr_f64_add(sum_m, rr_f64_mul(m64, m64));
        sum_e = rr_f64_add(sum_e, rr_f64_mul(e64, e64));
    }
    ulong den_m = rr_f64_sqrt(rr_f64_add(rr_f64_div(sum_m, n64), eps64));
    ulong den_e = rr_f64_sqrt(rr_f64_add(rr_f64_div(sum_e, n64), eps64));
    ulong ratio = rr_f64_div(den_m, den_e);
    for (uint i = 0u; i < n; i++) {
        ulong m64 = rr_f64_from_f32(mr[i]);
        ulong r64 = rr_f64_from_f32(rr[i]);
        ulong e64 = rr_f64_add(m64, rr_f64_mul(w64, rr_f64_sub(m64, r64)));
        er[i] = rr_f64_to_f32(e64);
        yr[i] = rr_f64_to_f32(rr_f64_mul(e64, ratio));
    }
}

kernel void rr_copy_span_f32(
    device float* buf [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    constant uint& soff [[buffer(2)]],
    constant uint& doff [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint i = tg.x * ntg.x + tid.x;
    if (i >= n) {
        return;
    }
    buf[doff + i] = buf[soff + i];
}

kernel void rr_kv_copy_slot_f32(
    device float* kv [[buffer(0)]],
    constant uint& lane0 [[buffer(1)]],
    constant uint& dst_slot [[buffer(2)]],
    constant uint& src_slot [[buffer(3)]],
    constant uint& row0 [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cap [[buffer(6)]],
    constant uint& slots [[buffer(7)]],
    constant uint& width [[buffer(8)]],
    constant uint& batch [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]])
{
    uint col = tg.x * ntg.x + tid.x;
    uint b = tg.y;
    if (col >= width || b >= batch || dst_slot == src_slot) {
        return;
    }
    ulong lane = ulong(lane0) + ulong(b);
    ulong lane_base = lane * ulong(slots);
    ulong w = ulong(width);
    ulong src = ((lane_base + ulong(src_slot)) * ulong(cap) + ulong(row0)) * w + ulong(col);
    ulong dst = ((lane_base + ulong(dst_slot)) * ulong(cap) + ulong(row0)) * w + ulong(col);
    for (uint r = 0u; r < rows; r++) {
        kv[dst + ulong(r) * w] = kv[src + ulong(r) * w];
    }
}
";

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::arithmetic_side_effects,
    reason = "source checks over one fixed text"
)]
mod tests {
    use super::{ENTRIES, KernelParam, SOURCE};
    use crate::inkling2::parse_entries;

    /// Each kernel's name and the text between its parentheses.
    fn kernels(src: &str) -> Vec<(String, String)> {
        let mut out = Vec::new();
        let mut rest = src;
        while let Some(at) = rest.find("kernel void ") {
            let tail = &rest[at + "kernel void ".len()..];
            let open = tail.find('(').expect("a parameter list");
            let name = tail[..open].trim().to_owned();
            let mut depth = 0_usize;
            let mut close = None;
            for (i, ch) in tail[open..].char_indices() {
                match ch {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(open + i);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let close = close.expect("a closed parameter list");
            out.push((name, tail[open + 1..close].to_owned()));
            rest = &tail[close..];
        }
        out
    }

    /// The buffer-bound parameters of one signature: (index, kind).
    fn bound(params: &str) -> Vec<(usize, KernelParam)> {
        params
            .split(",\n")
            .map(str::trim)
            .filter(|p| p.contains("[[buffer("))
            .map(|p| {
                let index = p
                    .split("[[buffer(")
                    .nth(1)
                    .and_then(|n| n.split(')').next())
                    .and_then(|n| n.parse::<usize>().ok())
                    .unwrap_or_else(|| panic!("no buffer index in {p}"));
                let kind = if p.starts_with("device ") {
                    KernelParam::Pointer
                } else if p.starts_with("constant uint& ") {
                    KernelParam::U32
                } else if p.starts_with("constant float& ") {
                    KernelParam::F32
                } else {
                    panic!("unknown parameter {p}")
                };
                (index, kind)
            })
            .collect()
    }

    #[test]
    fn every_entry_is_one_kernel_in_order() {
        let found = kernels(SOURCE);
        assert_eq!(found.len(), ENTRIES.len());
        assert_eq!(SOURCE.matches("kernel void ").count(), ENTRIES.len());
        for ((name, _), entry) in found.iter().zip(ENTRIES.iter()) {
            assert_eq!(name, entry.name);
            let decl = format!("kernel void {}(", entry.name);
            assert_eq!(SOURCE.matches(&decl).count(), 1, "{}", entry.name);
        }
    }

    #[test]
    fn parameters_bind_in_the_launch_table_order() {
        for ((name, params), entry) in kernels(SOURCE).iter().zip(ENTRIES.iter()) {
            let got = bound(params);
            assert_eq!(got.len(), entry.params.len(), "{name}");
            for (slot, ((index, kind), expect)) in got.iter().zip(entry.params).enumerate() {
                assert_eq!(*index, slot, "{name} binds out of order");
                assert_eq!(kind, expect, "{name} parameter {slot}");
                assert!(*index < 31, "{name} past Metal's argument table");
            }
        }
    }

    #[test]
    fn launch_table_matches_the_ptx_module() {
        let declared = parse_entries(super::super::ptx::TEXT.to_str().unwrap()).unwrap();
        assert_eq!(declared.len(), ENTRIES.len());
        for (got, expect) in declared.iter().zip(ENTRIES.iter()) {
            assert_eq!(got.0, expect.name);
            assert_eq!(got.1, expect.params, "{}", expect.name);
        }
    }

    /// Words of the text: runs of identifier characters.
    fn words(src: &str) -> impl Iterator<Item = &str> {
        src.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|w| !w.is_empty())
    }

    #[test]
    fn source_has_no_64_bit_float_and_no_fast_math() {
        for word in words(SOURCE) {
            assert_ne!(word, "double", "Apple GPUs have no 64-bit float");
            assert_ne!(word, "fast", "fast-math intrinsics are not used");
        }
        assert!(!SOURCE.contains("fast::"));
        assert!(!SOURCE.contains("#pragma"));
    }

    #[test]
    fn every_float_literal_is_single_precision() {
        let bytes = SOURCE.as_bytes();
        let mut checked = 0_usize;
        for (i, &b) in bytes.iter().enumerate() {
            if b != b'.' || i == 0 || i + 1 >= bytes.len() {
                continue;
            }
            if !bytes[i - 1].is_ascii_digit() || !bytes[i + 1].is_ascii_digit() {
                continue;
            }
            let mut end = i + 1;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            assert_eq!(
                bytes.get(end),
                Some(&b'f'),
                "literal at byte {i} has no f suffix"
            );
            checked += 1;
        }
        assert!(checked > 10, "only {checked} literals were found");
    }

    #[test]
    fn every_kernel_bounds_its_threads_before_indexing() {
        for (name, _) in kernels(SOURCE) {
            let body_at = SOURCE.find(&format!("kernel void {name}(")).unwrap();
            let body = &SOURCE[body_at..];
            let open = body.find("\n{").unwrap();
            let first = body[open..].lines().nth(1).unwrap_or("");
            let guard = body[open..].find("return;").unwrap();
            let first_index = body[open..].find('[').unwrap_or(usize::MAX);
            assert!(
                guard < first_index,
                "{name} indexes before its bounds check: {first}"
            );
        }
    }
}
