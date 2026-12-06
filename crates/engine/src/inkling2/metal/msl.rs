//! The Metal engine's kernels, authored directly in MSL (one library, compiled
//! by Metal at load with fast math off): every stage of the looped Inkling2
//! decoder for `rows` tokens at once (one row is a decode step; up to
//! [`super::MAX_ROWS`] rows are a verified draft block or a prefill chunk)
//! and the greedy head; a prefill chunk's products and attention also on
//! the GPU's matrix units ([`MPP_SOURCE`], MSL 4, where the device takes it).
//!
//! Every kernel takes its shape as one `constant` parameter struct of
//! 32-bit words ([`super::params`] writes them in this order), indexes only
//! inside the extents those words give, and is checked against its `f64`
//! reference in `super::tests` on the device. The text is platform neutral:
//! `super::tests_source` checks its entries and parameter structs on any
//! host.
#![forbid(unsafe_code)]

/// The MSL language version the library is compiled at (MSL 3.2).
pub const MSL_LANGUAGE: (u32, u32) = (3, 2);

/// Every kernel entry of [`SOURCE`], in source order.
pub const ENTRIES: &[&str] = &[
    "embed_norm",
    "rmsnorm_rows",
    "res_mix",
    "q8_gemv_r1",
    "q8_gemv_r5",
    "q8_gemv_r8",
    "bf16_gemv_r1",
    "bf16_gemv_r8",
    "q_post",
    "kv_post",
    "rel_table",
    "attn_split",
    "attn_rows",
    "attn_rows_sg4",
    "attn_rows_sg2",
    "attn_flash",
    "attn_combine_gate",
    "conv_residual",
    "router_topk",
    "moe_bucket",
    "moe_w13",
    "moe_w13_r2",
    "moe_w2",
    "moe_w2_r2",
    "moe_sum_conv",
    "q8_gemm",
    "bf16_gemm",
    "moe_w13_gemm",
    "moe_w2_gemm",
    "gate_combine",
    "argmax_chunks",
    "argmax_final",
    "conv_commit",
    "image_rows",
];

/// The kernel library's text.
pub const SOURCE: &str = r"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ---- shared helpers ----

inline float bf16f(ushort b) { return as_type<float>(uint(b) << 16); }

// f32 to bfloat16, round to nearest even, NaN to the quiet NaN 0x7fc0.
inline ushort f2bf(float v) {
    if (isnan(v)) { return ushort(0x7fc0); }
    uint bits = as_type<uint>(v);
    uint rounding = 0x7fffu + ((bits >> 16) & 1u);
    return ushort((bits + rounding) >> 16);
}

// The sum over a threadgroup of up to 32 SIMD-groups; every thread gets it.
inline float tg_sum(float v, threadgroup float* sh, uint sg, uint lane, uint nsg) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { sh[sg] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = (lane < nsg) ? sh[lane] : 0.0f;
    return simd_sum(r);
}

inline float tg_max(float v, threadgroup float* sh, uint sg, uint lane, uint nsg) {
    v = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { sh[sg] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = (lane < nsg) ? sh[lane] : -INFINITY;
    return simd_max(r);
}

inline float tg_min(float v, threadgroup float* sh, uint sg, uint lane, uint nsg) {
    v = simd_min(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { sh[sg] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = (lane < nsg) ? sh[lane] : INFINITY;
    return simd_min(r);
}

inline float softcap(float v, float cap) { return cap > 0.0f ? cap * precise::tanh(v / cap) : v; }
inline float sigm(float v) { return 1.0f / (1.0f + precise::exp(-v)); }

inline float sum8(float v) {
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float sum4(float v) {
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// ---- the embedding row and its norm ----

struct EmbedP { uint hidden; uint vocab; uint rows; float eps; };

// out[b] = rmsnorm(bf16 table[tokens[b]], w): one threadgroup a row; an id
// past the vocabulary embeds as zeros.
kernel void embed_norm(
    device const ushort* table [[buffer(0)]],
    device const uint* tokens [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant EmbedP& p [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float sh[32];
    if (b >= p.rows) { return; }
    uint id = tokens[b];
    bool inside = id < p.vocab;
    ulong base = ulong(inside ? id : 0u) * ulong(p.hidden);
    float ss = 0.0f;
    for (uint i = t; i < p.hidden; i += nt) {
        float v = inside ? bf16f(table[base + i]) : 0.0f;
        ss += v * v;
    }
    float inv = 1.0f / precise::sqrt(tg_sum(ss, sh, sg, lane, nsg) / float(p.hidden) + p.eps);
    for (uint i = t; i < p.hidden; i += nt) {
        float v = inside ? bf16f(table[base + i]) : 0.0f;
        out[ulong(b) * p.hidden + i] = v * inv * w[i];
    }
}

// ---- image embeddings ----

struct ImgP { uint hidden; uint rows; uint base; uint store_rows; };

// Rows whose id is base or past take an image's embedding row as it is,
// store[(id - base) mod store_rows], over embed_norm's zeros (llama.cpp
// feeds image embeddings past the token norm).
kernel void image_rows(
    device const float* store [[buffer(0)]],
    device const uint* tokens [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant ImgP& p [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    if (b >= p.rows) { return; }
    uint id = tokens[b];
    if (id < p.base) { return; }
    ulong src = ulong((id - p.base) % p.store_rows) * p.hidden;
    for (uint i = t; i < p.hidden; i += nt) { out[ulong(b) * p.hidden + i] = store[src + i]; }
}

// ---- RMS norm over rows, in groups ----

struct NormP { uint n; uint rows; uint in_stride; uint out_stride; uint w_group; uint in_group; uint out_group; float eps; };

// y[z][b] = x[z][b] * rsqrt(mean(x^2) + eps) * w[z]: grid (rows, 1, groups).
kernel void rmsnorm_rows(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NormP& p [[buffer(3)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint3 ntv [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    uint nt = ntv.x;
    threadgroup float sh[32];
    uint b = g.x;
    if (b >= p.rows) { return; }
    device const float* xr = x + ulong(g.z) * p.in_group + ulong(b) * p.in_stride;
    device float* yr = y + ulong(g.z) * p.out_group + ulong(b) * p.out_stride;
    device const float* wr = w + ulong(g.z) * p.w_group;
    bool vec4 = (((p.n | p.in_stride | p.out_stride | p.in_group | p.out_group | p.w_group) & 3u) == 0u)
                && (p.n <= nt * 16u);
    if (vec4) {
        uint n4 = p.n >> 2;
        device const float4* xr4 = (device const float4*)xr;
        device const float4* wr4 = (device const float4*)wr;
        device float4* yr4 = (device float4*)yr;
        uint i0 = t, i1 = t + nt, i2 = t + 2u * nt, i3 = t + 3u * nt;
        float4 v0 = i0 < n4 ? xr4[i0] : float4(0.0f);
        float4 v1 = i1 < n4 ? xr4[i1] : float4(0.0f);
        float4 v2 = i2 < n4 ? xr4[i2] : float4(0.0f);
        float4 v3 = i3 < n4 ? xr4[i3] : float4(0.0f);
        float ss = (dot(v0, v0) + dot(v1, v1)) + (dot(v2, v2) + dot(v3, v3));
        float inv = 1.0f / precise::sqrt(tg_sum(ss, sh, sg, lane, nsg) / float(p.n) + p.eps);
        if (i0 < n4) { yr4[i0] = v0 * inv * wr4[i0]; }
        if (i1 < n4) { yr4[i1] = v1 * inv * wr4[i1]; }
        if (i2 < n4) { yr4[i2] = v2 * inv * wr4[i2]; }
        if (i3 < n4) { yr4[i3] = v3 * inv * wr4[i3]; }
        return;
    }
    float ss = 0.0f;
    for (uint i = t; i < p.n; i += nt) { float v = xr[i]; ss += v * v; }
    float inv = 1.0f / precise::sqrt(tg_sum(ss, sh, sg, lane, nsg) / float(p.n) + p.eps);
    for (uint i = t; i < p.n; i += nt) { yr[i] = xr[i] * inv * wr[i]; }
}

// ---- the residual mix (Go mixResiduals), with an optional fused norm ----

struct MixP {
    uint hidden; uint rows; uint nsrc; uint normalize;
    uint slot_stride; uint q_stride; uint out_row_stride; uint out_q_stride;
    uint has_norm; float key_eps; uint norm_q_stride; float norm_eps;
    uint src[64];
};

// For row b and query q: each source's RMS (no weight, key_eps) is its key,
// logits key.query / sqrt(hidden), softmax, the weighted sum of the normed
// (normalize) or raw sources; then, with has_norm, rmsnorm by norm[q].
// Grid (rows, queries); uniform weights live in threadgroup memory (zero
// private array spills) and ss+dot share one barrier pair per source.
kernel void res_mix(
    device const float* arena [[buffer(0)]],
    device const float* query [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const float* norm [[buffer(3)]],
    constant MixP& p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint2 ntv [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    uint nt = ntv.x;
    threadgroup float sh[64];
    threadgroup float lg[64];
    threadgroup float rr[64];
    threadgroup float wt[64];
    uint b = g.x;
    uint q = g.y;
    if (b >= p.rows) { return; }
    device const float* qv = query + ulong(q) * p.q_stride;
    float scale = 1.0f / precise::sqrt(float(p.hidden));
    bool vec4 = (((p.hidden | p.slot_stride | p.q_stride | p.out_row_stride | p.out_q_stride | p.norm_q_stride) & 3u) == 0u)
                && (p.hidden <= nt * 16u);
    if (vec4) {
        uint n4 = p.hidden >> 2;
        uint i0 = t, i1 = t + nt, i2 = t + 2u * nt, i3 = t + 3u * nt;
        device const float4* qv4 = (device const float4*)qv;
        float4 q0 = i0 < n4 ? qv4[i0] : float4(0.0f);
        float4 q1 = i1 < n4 ? qv4[i1] : float4(0.0f);
        float4 q2 = i2 < n4 ? qv4[i2] : float4(0.0f);
        float4 q3 = i3 < n4 ? qv4[i3] : float4(0.0f);
        for (uint s = 0; s < p.nsrc; s++) {
            device const float4* src4 = (device const float4*)(arena + ulong(p.src[s]) * p.slot_stride + ulong(b) * p.hidden);
            float ss = 0.0f, dt = 0.0f;
            if (i0 < n4) { float4 v = src4[i0]; ss += dot(v, v); dt += dot(v, q0); }
            if (i1 < n4) { float4 v = src4[i1]; ss += dot(v, v); dt += dot(v, q1); }
            if (i2 < n4) { float4 v = src4[i2]; ss += dot(v, v); dt += dot(v, q2); }
            if (i3 < n4) { float4 v = src4[i3]; ss += dot(v, v); dt += dot(v, q3); }
            ss = simd_sum(ss);
            dt = simd_sum(dt);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0) { sh[sg] = ss; sh[32u + sg] = dt; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                float tss = 0.0f, tdt = 0.0f;
                for (uint k = 0; k < nsg; k++) { tss += sh[k]; tdt += sh[32u + k]; }
                float r = 1.0f / precise::sqrt(tss / float(p.hidden) + p.key_eps);
                rr[s] = r;
                lg[s] = tdt * r * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float peak = -INFINITY;
            for (uint s = 0; s < p.nsrc; s++) { peak = max(peak, lg[s]); }
            float total = 0.0f;
            for (uint s = 0; s < p.nsrc; s++) { lg[s] = precise::exp(lg[s] - peak); total += lg[s]; }
            for (uint s = 0; s < p.nsrc; s++) {
                float wgt = lg[s] / total;
                wt[s] = p.normalize != 0 ? wgt * rr[s] : wgt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
        for (uint s = 0; s < p.nsrc; s++) {
            float f = wt[s];
            device const float4* src4 = (device const float4*)(arena + ulong(p.src[s]) * p.slot_stride + ulong(b) * p.hidden);
            if (i0 < n4) { o0 = fma(float4(f), src4[i0], o0); }
            if (i1 < n4) { o1 = fma(float4(f), src4[i1], o1); }
            if (i2 < n4) { o2 = fma(float4(f), src4[i2], o2); }
            if (i3 < n4) { o3 = fma(float4(f), src4[i3], o3); }
        }
        device float4* dst4 = (device float4*)(out + ulong(q) * p.out_q_stride + ulong(b) * p.out_row_stride);
        if (p.has_norm != 0) {
            float ss2 = (dot(o0, o0) + dot(o1, o1)) + (dot(o2, o2) + dot(o3, o3));
            float inv = 1.0f / precise::sqrt(tg_sum(ss2, sh, sg, lane, nsg) / float(p.hidden) + p.norm_eps);
            device const float4* nr4 = (device const float4*)(norm + ulong(q) * p.norm_q_stride);
            if (i0 < n4) { dst4[i0] = o0 * inv * nr4[i0]; }
            if (i1 < n4) { dst4[i1] = o1 * inv * nr4[i1]; }
            if (i2 < n4) { dst4[i2] = o2 * inv * nr4[i2]; }
            if (i3 < n4) { dst4[i3] = o3 * inv * nr4[i3]; }
        } else {
            if (i0 < n4) { dst4[i0] = o0; }
            if (i1 < n4) { dst4[i1] = o1; }
            if (i2 < n4) { dst4[i2] = o2; }
            if (i3 < n4) { dst4[i3] = o3; }
        }
        return;
    }
    for (uint s = 0; s < p.nsrc; s++) {
        device const float* src = arena + ulong(p.src[s]) * p.slot_stride + ulong(b) * p.hidden;
        float ss = 0.0f, dt = 0.0f;
        for (uint i = t; i < p.hidden; i += nt) { float v = src[i]; ss += v * v; dt += v * qv[i]; }
        ss = simd_sum(ss);
        dt = simd_sum(dt);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) { sh[sg] = ss; sh[32u + sg] = dt; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float tss = 0.0f, tdt = 0.0f;
            for (uint k = 0; k < nsg; k++) { tss += sh[k]; tdt += sh[32u + k]; }
            float r = 1.0f / precise::sqrt(tss / float(p.hidden) + p.key_eps);
            rr[s] = r;
            lg[s] = tdt * r * scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float peak = -INFINITY;
        for (uint s = 0; s < p.nsrc; s++) { peak = max(peak, lg[s]); }
        float total = 0.0f;
        for (uint s = 0; s < p.nsrc; s++) { lg[s] = precise::exp(lg[s] - peak); total += lg[s]; }
        for (uint s = 0; s < p.nsrc; s++) {
            float wgt = lg[s] / total;
            wt[s] = p.normalize != 0 ? wgt * rr[s] : wgt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o[16];
    uint n = 0;
    float ss2 = 0.0f;
    for (uint i = t; i < p.hidden; i += nt) {
        float acc = 0.0f;
        for (uint s = 0; s < p.nsrc; s++) {
            device const float* src = arena + ulong(p.src[s]) * p.slot_stride + ulong(b) * p.hidden;
            acc += wt[s] * src[i];
        }
        o[n] = acc;
        n++;
        ss2 += acc * acc;
    }
    device float* dst = out + ulong(q) * p.out_q_stride + ulong(b) * p.out_row_stride;
    float inv = 1.0f;
    if (p.has_norm != 0) {
        inv = 1.0f / precise::sqrt(tg_sum(ss2, sh, sg, lane, nsg) / float(p.hidden) + p.norm_eps);
    }
    n = 0;
    for (uint i = t; i < p.hidden; i += nt) {
        float v = o[n];
        n++;
        dst[i] = p.has_norm != 0 ? v * inv * norm[ulong(q) * p.norm_q_stride + i] : v;
    }
}

// ---- matrix-vector products over rows of x ----
//
// y[z][b][r] = sum_k W[z][r][k] x[seg(r)][z][b][k], one 16-lane half-SIMD-group
// a row r, sixteen rows a threadgroup: grid (ceil(rows / 16), 1, groups),
// block 256 (100% SIMD utilization on k=2304 / k=3072, bit-identical summation
// order between R=1 and R=8). The input is chosen by the row's segment (rows
// below seg1 read x0, below seg2 x1, the rest x2).

struct GemvP {
    uint rows; uint k; uint nb; uint x_stride; uint y_stride;
    uint seg1; uint seg2; uint w_z; uint x_z; uint y_z;
};

// affine q8_0 (MLX affine 8-bit, groups of 64): q uchar [rows, k], scales and
// biases bf16 [rows, k / 64]; w = scale * q + bias.
// 8-lane quarter-SG per 2 output rows = 64 rows/TG, uint4 128-bit weight loads,
// tree-associative sx = (s0+s1)+(s2+s3) so R=1 and TG-staged R=8 match bit-for-bit.
// Grid (ceil(rows / 64), 1, groups), block 256.
template <uint R>
inline void q8_gemv_impl(
    device const uchar* wq, device const ushort* ws, device const ushort* wb,
    device const float* x0, device const float* x1, device const float* x2,
    device float* y, constant GemvP& p, uint3 g, uint sg, uint lane)
{
    uint qsg = (sg << 2) | (lane >> 3);
    uint ql = lane & 7u;
    uint ra = g.x * 64u + qsg * 2u;
    if (ra >= p.rows) { return; }
    uint rb = ra + 1u;
    bool vb = rb < p.rows;
    uint groups = p.k / 64u;
    uint chunks = p.k / 16u;
    ulong zra = ulong(g.z) * p.w_z + ra;
    ulong zrb = ulong(g.z) * p.w_z + (vb ? rb : ra);
    device const uint4* qra = (device const uint4*)(wq + zra * p.k);
    device const ushort* sra = ws + zra * groups;
    device const ushort* bra = wb + zra * groups;
    device const uint4* qrb = (device const uint4*)(wq + zrb * p.k);
    device const ushort* srb = ws + zrb * groups;
    device const ushort* brb = wb + zrb * groups;
    device const float* xba = (ra < p.seg1 ? x0 : (ra < p.seg2 ? x1 : x2)) + ulong(g.z) * p.x_z;
    device const float* xbb = (vb ? (rb < p.seg1 ? x0 : (rb < p.seg2 ? x1 : x2)) : (ra < p.seg1 ? x0 : (ra < p.seg2 ? x1 : x2))) + ulong(g.z) * p.x_z;
    bool same_x = (xba == xbb);
    ulong yz = ulong(g.z) * p.y_z;
    if (R == 1u) {
        for (uint b0 = 0u; b0 < p.nb; b0++) {
            float aa = 0.0f, ab = 0.0f;
            device const float* xra = xba + ulong(b0) * p.x_stride;
            device const float* xrb = xbb + ulong(b0) * p.x_stride;
            for (uint c = ql; c < chunks; c += 8u) {
                uint grp = c >> 2;
                device const float4* xv = (device const float4*)(xra + c * 16u);
                float4 v0 = xv[0], v1 = xv[1], v2 = xv[2], v3 = xv[3];
                float s0 = (v0.x + v0.y) + (v0.z + v0.w);
                float s1 = (v1.x + v1.y) + (v1.z + v1.w);
                float s2 = (v2.x + v2.y) + (v2.z + v2.w);
                float s3 = (v3.x + v3.y) + (v3.z + v3.w);
                float sxa = (s0 + s1) + (s2 + s3);
                uint4 qwa = qra[c];
                float qxa = (dot(float4(as_type<uchar4>(qwa.x)), v0) + dot(float4(as_type<uchar4>(qwa.y)), v1))
                          + (dot(float4(as_type<uchar4>(qwa.z)), v2) + dot(float4(as_type<uchar4>(qwa.w)), v3));
                aa += bf16f(sra[grp]) * qxa + bf16f(bra[grp]) * sxa;
                uint4 qwb = qrb[c];
                if (same_x) {
                    float qxb = (dot(float4(as_type<uchar4>(qwb.x)), v0) + dot(float4(as_type<uchar4>(qwb.y)), v1))
                              + (dot(float4(as_type<uchar4>(qwb.z)), v2) + dot(float4(as_type<uchar4>(qwb.w)), v3));
                    ab += bf16f(srb[grp]) * qxb + bf16f(brb[grp]) * sxa;
                } else {
                    device const float4* xvb = (device const float4*)(xrb + c * 16u);
                    float4 u0 = xvb[0], u1 = xvb[1], u2 = xvb[2], u3 = xvb[3];
                    float t0 = (u0.x + u0.y) + (u0.z + u0.w);
                    float t1 = (u1.x + u1.y) + (u1.z + u1.w);
                    float t2 = (u2.x + u2.y) + (u2.z + u2.w);
                    float t3 = (u3.x + u3.y) + (u3.z + u3.w);
                    float sxb = (t0 + t1) + (t2 + t3);
                    float qxb = (dot(float4(as_type<uchar4>(qwb.x)), u0) + dot(float4(as_type<uchar4>(qwb.y)), u1))
                              + (dot(float4(as_type<uchar4>(qwb.z)), u2) + dot(float4(as_type<uchar4>(qwb.w)), u3));
                    ab += bf16f(srb[grp]) * qxb + bf16f(brb[grp]) * sxb;
                }
            }
            float va = sum8(aa), vb_v = sum8(ab);
            if (ql == 0u) {
                ulong yd = yz + ulong(b0) * p.y_stride + ra;
                y[yd] = va;
                if (vb) { y[yd + 1u] = vb_v; }
            }
        }
        return;
    }
    for (uint b0 = 0u; b0 < p.nb; b0 += 8u) {
        uint n = min(8u, p.nb - b0);
        device const float* xba0 = xba + ulong(b0) * p.x_stride;
        device const float* xbb0 = xbb + ulong(b0) * p.x_stride;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float b_0 = 0.0f, b_1 = 0.0f, b_2 = 0.0f, b_3 = 0.0f;
        float b_4 = 0.0f, b_5 = 0.0f, b_6 = 0.0f, b_7 = 0.0f;
        for (uint c = ql; c < chunks; c += 8u) {
            uint grp = c >> 2;
            uint off = c * 16u;
            float sa = bf16f(sra[grp]), ba = bf16f(bra[grp]);
            float sb = bf16f(srb[grp]), bb = bf16f(brb[grp]);
            uint4 qwa = qra[c], qwb = qrb[c];
            float4 qa0 = float4(as_type<uchar4>(qwa.x)), qa1 = float4(as_type<uchar4>(qwa.y));
            float4 qa2 = float4(as_type<uchar4>(qwa.z)), qa3 = float4(as_type<uchar4>(qwa.w));
            float4 qb0 = float4(as_type<uchar4>(qwb.x)), qb1 = float4(as_type<uchar4>(qwb.y));
            float4 qb2 = float4(as_type<uchar4>(qwb.z)), qb3 = float4(as_type<uchar4>(qwb.w));
            #define Q8_ROW_ACC2(j, av, bv) { \
                device const float4* xv = (device const float4*)(xba0 + ulong(j) * p.x_stride + off); \
                float4 v0 = xv[0], v1 = xv[1], v2 = xv[2], v3 = xv[3]; \
                float s0 = (v0.x + v0.y) + (v0.z + v0.w), s1 = (v1.x + v1.y) + (v1.z + v1.w); \
                float s2 = (v2.x + v2.y) + (v2.z + v2.w), s3 = (v3.x + v3.y) + (v3.z + v3.w); \
                float sx = (s0 + s1) + (s2 + s3); \
                (av) += sa * ((dot(qa0, v0) + dot(qa1, v1)) + (dot(qa2, v2) + dot(qa3, v3))) + ba * sx; \
                if (same_x) { \
                    (bv) += sb * ((dot(qb0, v0) + dot(qb1, v1)) + (dot(qb2, v2) + dot(qb3, v3))) + bb * sx; \
                } else { \
                    device const float4* xvb = (device const float4*)(xbb0 + ulong(j) * p.x_stride + off); \
                    float4 u0 = xvb[0], u1 = xvb[1], u2 = xvb[2], u3 = xvb[3]; \
                    float t0 = (u0.x + u0.y) + (u0.z + u0.w), t1 = (u1.x + u1.y) + (u1.z + u1.w); \
                    float t2 = (u2.x + u2.y) + (u2.z + u2.w), t3 = (u3.x + u3.y) + (u3.z + u3.w); \
                    float sxb = (t0 + t1) + (t2 + t3); \
                    (bv) += sb * ((dot(qb0, u0) + dot(qb1, u1)) + (dot(qb2, u2) + dot(qb3, u3))) + bb * sxb; \
                } \
            }
            Q8_ROW_ACC2(0u, a0, b_0)
            if (n > 1u) { Q8_ROW_ACC2(1u, a1, b_1) }
            if (n > 2u) { Q8_ROW_ACC2(2u, a2, b_2) }
            if (n > 3u) { Q8_ROW_ACC2(3u, a3, b_3) }
            if (n > 4u) { Q8_ROW_ACC2(4u, a4, b_4) }
            if (n > 5u) { Q8_ROW_ACC2(5u, a5, b_5) }
            if (n > 6u) { Q8_ROW_ACC2(6u, a6, b_6) }
            if (n > 7u) { Q8_ROW_ACC2(7u, a7, b_7) }
            #undef Q8_ROW_ACC2
        }
        ulong yb0 = yz + ulong(b0) * p.y_stride + ra;
        #define Q8_EMIT2(j, av, bv) { \
            float sva = sum8(av), svb = sum8(bv); \
            if (ql == 0u) { \
                ulong yd = yb0 + ulong(j) * p.y_stride; \
                y[yd] = sva; \
                if (vb) { y[yd + 1u] = svb; } \
            } \
        }
        Q8_EMIT2(0u, a0, b_0)
        if (n > 1u) { Q8_EMIT2(1u, a1, b_1) }
        if (n > 2u) { Q8_EMIT2(2u, a2, b_2) }
        if (n > 3u) { Q8_EMIT2(3u, a3, b_3) }
        if (n > 4u) { Q8_EMIT2(4u, a4, b_4) }
        if (n > 5u) { Q8_EMIT2(5u, a5, b_5) }
        if (n > 6u) { Q8_EMIT2(6u, a6, b_6) }
        if (n > 7u) { Q8_EMIT2(7u, a7, b_7) }
        #undef Q8_EMIT2
    }
}

// Single-row q8_0 GEMV: 1 row per 8-lane quarter-SG = 32 rows/TG (256 threads),
// uint4 128-bit weight loads, tree-associative sx = (s0+s1)+(s2+s3) so it
// matches q8_gemv_r8 bit-for-bit. Grid (ceil(rows / 32), 1, groups), block 256.
kernel void q8_gemv_r1(
    device const uchar* wq [[buffer(0)]], device const ushort* ws [[buffer(1)]],
    device const ushort* wb [[buffer(2)]], device const float* x0 [[buffer(3)]],
    device const float* x1 [[buffer(4)]], device const float* x2 [[buffer(5)]],
    device float* y [[buffer(6)]], constant GemvP& p [[buffer(7)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    uint qsg = (sg << 2) | (lane >> 3);
    uint ql = lane & 7u;
    uint r = g.x * 32u + qsg;
    if (r >= p.rows) { return; }
    uint groups = p.k / 64u;
    uint chunks = p.k / 16u;
    ulong zr = ulong(g.z) * p.w_z + r;
    device const uint4* qr = (device const uint4*)(wq + zr * p.k);
    device const ushort* sr = ws + zr * groups;
    device const ushort* br = wb + zr * groups;
    device const float* xb = (r < p.seg1 ? x0 : (r < p.seg2 ? x1 : x2)) + ulong(g.z) * p.x_z;
    ulong yz = ulong(g.z) * p.y_z;
    for (uint b0 = 0u; b0 < p.nb; b0++) {
        float acc = 0.0f;
        device const float* xr = xb + ulong(b0) * p.x_stride;
        for (uint c = ql; c < chunks; c += 8u) {
            uint grp = c >> 2;
            device const float4* xv = (device const float4*)(xr + c * 16u);
            float4 v0 = xv[0], v1 = xv[1], v2 = xv[2], v3 = xv[3];
            float s0 = (v0.x + v0.y) + (v0.z + v0.w);
            float s1 = (v1.x + v1.y) + (v1.z + v1.w);
            float s2 = (v2.x + v2.y) + (v2.z + v2.w);
            float s3 = (v3.x + v3.y) + (v3.z + v3.w);
            float sx = (s0 + s1) + (s2 + s3);
            uint4 qw = qr[c];
            float qx = (dot(float4(as_type<uchar4>(qw.x)), v0) + dot(float4(as_type<uchar4>(qw.y)), v1))
                     + (dot(float4(as_type<uchar4>(qw.z)), v2) + dot(float4(as_type<uchar4>(qw.w)), v3));
            acc += bf16f(sr[grp]) * qx + bf16f(br[grp]) * sx;
        }
        float v = sum8(acc);
        if (ql == 0u) {
            y[yz + ulong(b0) * p.y_stride + r] = v;
        }
    }
}

// TG-staged q8_0 GEMV for nb > 1 (4.25 KiB TG xs[8][32] + sxs[8][8], 64 rows/TG,
// 2 rows per 8-lane quarter-SG, uint4 128-bit weight loads). Bit-identical to q8_gemv_r1.
kernel void q8_gemv_r8(
    device const uchar* wq [[buffer(0)]], device const ushort* ws [[buffer(1)]],
    device const ushort* wb [[buffer(2)]], device const float* x0 [[buffer(3)]],
    device const float* x1 [[buffer(4)]], device const float* x2 [[buffer(5)]],
    device float* y [[buffer(6)]], constant GemvP& p [[buffer(7)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 xs[8][32];
    threadgroup float sxs[8][8];
    uint r0 = g.x * 64u;
    if (r0 >= p.rows) { return; }
    uint r_end = min(r0 + 63u, p.rows - 1u);
    bool seg_same = (r_end < p.seg1)
                 || (r0 >= p.seg1 && r_end < p.seg2)
                 || (r0 >= p.seg2);
    if (!seg_same || (p.x_stride & 3u) != 0u) {
        q8_gemv_impl<8>(wq, ws, wb, x0, x1, x2, y, p, g, sg, lane);
        return;
    }
    uint qsg = (sg << 2) | (lane >> 3);
    uint ql = lane & 7u;
    uint ra = r0 + qsg * 2u;
    uint rb = ra + 1u;
    bool va = ra < p.rows;
    bool vb = rb < p.rows;
    ulong zra = ulong(g.z) * p.w_z + (va ? ra : r0);
    ulong zrb = ulong(g.z) * p.w_z + (vb ? rb : r0);
    uint groups = p.k / 64u;
    uint chunks = p.k / 16u;
    device const uint4* qra = (device const uint4*)(wq + zra * p.k);
    device const ushort* sra = ws + zra * groups;
    device const ushort* bra = wb + zra * groups;
    device const uint4* qrb = (device const uint4*)(wq + zrb * p.k);
    device const ushort* srb = ws + zrb * groups;
    device const ushort* brb = wb + zrb * groups;
    device const float* xb = (r0 < p.seg1 ? x0 : (r0 < p.seg2 ? x1 : x2)) + ulong(g.z) * p.x_z;
    ulong yz = ulong(g.z) * p.y_z;
    for (uint b0 = 0u; b0 < p.nb; b0 += 8u) {
        uint n = min(8u, p.nb - b0);
        device const float* xb0 = xb + ulong(b0) * p.x_stride;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float b_0 = 0.0f, b_1 = 0.0f, b_2 = 0.0f, b_3 = 0.0f;
        float b_4 = 0.0f, b_5 = 0.0f, b_6 = 0.0f, b_7 = 0.0f;
        for (uint k0 = 0u; k0 < p.k; k0 += 128u) {
            uint rem4 = min(128u, p.k - k0) >> 2;
            float4 xv = (sg < n && lane < rem4)
                ? *((device const float4*)(xb0 + ulong(sg) * p.x_stride + k0 + lane * 4u))
                : float4(0.0f);
            if (sg < n) {
                xs[sg][lane] = xv;
                float s4 = (xv.x + xv.y) + (xv.z + xv.w);
                s4 += simd_shuffle_xor(s4, 1u);
                s4 += simd_shuffle_xor(s4, 2u);
                if ((lane & 3u) == 0u) { sxs[sg][lane >> 2] = s4; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint c = (k0 >> 4) + ql;
            if (va && c < chunks) {
                uint grp = c >> 2;
                float sa = bf16f(sra[grp]), ba = bf16f(bra[grp]);
                float sb = bf16f(srb[grp]), bb = bf16f(brb[grp]);
                uint4 qwa = qra[c], qwb = qrb[c];
                float4 qa0 = float4(as_type<uchar4>(qwa.x)), qa1 = float4(as_type<uchar4>(qwa.y));
                float4 qa2 = float4(as_type<uchar4>(qwa.z)), qa3 = float4(as_type<uchar4>(qwa.w));
                float4 qb0 = float4(as_type<uchar4>(qwb.x)), qb1 = float4(as_type<uchar4>(qwb.y));
                float4 qb2 = float4(as_type<uchar4>(qwb.z)), qb3 = float4(as_type<uchar4>(qwb.w));
                uint b4 = ql << 2;
                #define Q8_TG_ACC2(idx, av, bv) { \
                    float4 v0 = xs[(idx)][b4 + 0u], v1 = xs[(idx)][b4 + 1u]; \
                    float4 v2 = xs[(idx)][b4 + 2u], v3 = xs[(idx)][b4 + 3u]; \
                    float sx = sxs[(idx)][ql]; \
                    (av) += sa * ((dot(qa0, v0) + dot(qa1, v1)) + (dot(qa2, v2) + dot(qa3, v3))) + ba * sx; \
                    (bv) += sb * ((dot(qb0, v0) + dot(qb1, v1)) + (dot(qb2, v2) + dot(qb3, v3))) + bb * sx; \
                }
                if (n == 8u) {
                    Q8_TG_ACC2(0u, a0, b_0) Q8_TG_ACC2(1u, a1, b_1) Q8_TG_ACC2(2u, a2, b_2) Q8_TG_ACC2(3u, a3, b_3)
                    Q8_TG_ACC2(4u, a4, b_4) Q8_TG_ACC2(5u, a5, b_5) Q8_TG_ACC2(6u, a6, b_6) Q8_TG_ACC2(7u, a7, b_7)
                } else if (n == 7u) {
                    Q8_TG_ACC2(0u, a0, b_0) Q8_TG_ACC2(1u, a1, b_1) Q8_TG_ACC2(2u, a2, b_2) Q8_TG_ACC2(3u, a3, b_3)
                    Q8_TG_ACC2(4u, a4, b_4) Q8_TG_ACC2(5u, a5, b_5) Q8_TG_ACC2(6u, a6, b_6)
                } else if (n == 6u) {
                    Q8_TG_ACC2(0u, a0, b_0) Q8_TG_ACC2(1u, a1, b_1) Q8_TG_ACC2(2u, a2, b_2) Q8_TG_ACC2(3u, a3, b_3)
                    Q8_TG_ACC2(4u, a4, b_4) Q8_TG_ACC2(5u, a5, b_5)
                } else if (n == 5u) {
                    Q8_TG_ACC2(0u, a0, b_0) Q8_TG_ACC2(1u, a1, b_1) Q8_TG_ACC2(2u, a2, b_2) Q8_TG_ACC2(3u, a3, b_3)
                    Q8_TG_ACC2(4u, a4, b_4)
                } else if (n == 4u) {
                    Q8_TG_ACC2(0u, a0, b_0) Q8_TG_ACC2(1u, a1, b_1) Q8_TG_ACC2(2u, a2, b_2) Q8_TG_ACC2(3u, a3, b_3)
                } else {
                    Q8_TG_ACC2(0u, a0, b_0)
                    if (n > 1u) { Q8_TG_ACC2(1u, a1, b_1) }
                    if (n > 2u) { Q8_TG_ACC2(2u, a2, b_2) }
                    if (n > 3u) { Q8_TG_ACC2(3u, a3, b_3) }
                    if (n > 4u) { Q8_TG_ACC2(4u, a4, b_4) }
                    if (n > 5u) { Q8_TG_ACC2(5u, a5, b_5) }
                    if (n > 6u) { Q8_TG_ACC2(6u, a6, b_6) }
                }
                #undef Q8_TG_ACC2
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (va) {
            ulong yb0 = yz + ulong(b0) * p.y_stride + ra;
            #define Q8_TG_EMIT2(j, av, bv) { \
                float sva = sum8(av), svb = sum8(bv); \
                if (ql == 0u) { \
                    ulong yd = yb0 + ulong(j) * p.y_stride; \
                    y[yd] = sva; \
                    if (vb) { y[yd + 1u] = svb; } \
                } \
            }
            Q8_TG_EMIT2(0u, a0, b_0)
            if (n > 1u) { Q8_TG_EMIT2(1u, a1, b_1) }
            if (n > 2u) { Q8_TG_EMIT2(2u, a2, b_2) }
            if (n > 3u) { Q8_TG_EMIT2(3u, a3, b_3) }
            if (n > 4u) { Q8_TG_EMIT2(4u, a4, b_4) }
            if (n > 5u) { Q8_TG_EMIT2(5u, a5, b_5) }
            if (n > 6u) { Q8_TG_EMIT2(6u, a6, b_6) }
            if (n > 7u) { Q8_TG_EMIT2(7u, a7, b_7) }
            #undef Q8_TG_EMIT2
        }
    }
}

// Wide TG-staged q8_0 GEMV for 2 <= nb <= 5 (5.3 KiB TG xs[5][64] + sxs[5][16],
// 32 rows/TG, 1 row per 8-lane quarter-SG, k0 += 256 for 2x fewer barriers and
// half the register pressure of q8_gemv_r8). Bit-identical to q8_gemv_r1/r8.
// Grid (ceil(rows / 32), 1, groups), block 256.
kernel void q8_gemv_r5(
    device const uchar* wq [[buffer(0)]], device const ushort* ws [[buffer(1)]],
    device const ushort* wb [[buffer(2)]], device const float* x0 [[buffer(3)]],
    device const float* x1 [[buffer(4)]], device const float* x2 [[buffer(5)]],
    device float* y [[buffer(6)]], constant GemvP& p [[buffer(7)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 xs[5][64];
    threadgroup float sxs[5][16];
    uint r0 = g.x * 32u;
    if (r0 >= p.rows) { return; }
    uint qsg = (sg << 2) | (lane >> 3);
    uint ql = lane & 7u;
    uint r = r0 + qsg;
    bool vr = r < p.rows;
    ulong zr = ulong(g.z) * p.w_z + (vr ? r : r0);
    uint groups = p.k / 64u;
    uint chunks = p.k / 16u;
    device const uint4* qr = (device const uint4*)(wq + zr * p.k);
    device const ushort* sr = ws + zr * groups;
    device const ushort* br = wb + zr * groups;
    ulong yz = ulong(g.z) * p.y_z;
    uint r_end = min(r0 + 31u, p.rows - 1u);
    bool seg_same = (r_end < p.seg1)
                 || (r0 >= p.seg1 && r_end < p.seg2)
                 || (r0 >= p.seg2);
    if (!seg_same || (p.x_stride & 3u) != 0u) {
        if (!vr) { return; }
        device const float* xb = (r < p.seg1 ? x0 : (r < p.seg2 ? x1 : x2)) + ulong(g.z) * p.x_z;
        for (uint b0 = 0u; b0 < p.nb; b0 += 5u) {
            uint n = min(5u, p.nb - b0);
            device const float* xb0 = xb + ulong(b0) * p.x_stride;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
            for (uint c = ql; c < chunks; c += 8u) {
                uint grp = c >> 2;
                float sa = bf16f(sr[grp]), ba = bf16f(br[grp]);
                uint4 qw = qr[c];
                float4 qa0 = float4(as_type<uchar4>(qw.x)), qa1 = float4(as_type<uchar4>(qw.y));
                float4 qa2 = float4(as_type<uchar4>(qw.z)), qa3 = float4(as_type<uchar4>(qw.w));
                #define Q8_R5_DIR(idx, av) { \
                    device const float4* xv = (device const float4*)(xb0 + ulong(idx) * p.x_stride + c * 16u); \
                    float4 v0 = xv[0], v1 = xv[1], v2 = xv[2], v3 = xv[3]; \
                    float s0 = (v0.x + v0.y) + (v0.z + v0.w), s1 = (v1.x + v1.y) + (v1.z + v1.w); \
                    float s2 = (v2.x + v2.y) + (v2.z + v2.w), s3 = (v3.x + v3.y) + (v3.z + v3.w); \
                    (av) += sa * ((dot(qa0, v0) + dot(qa1, v1)) + (dot(qa2, v2) + dot(qa3, v3))) + ba * ((s0 + s1) + (s2 + s3)); \
                }
                Q8_R5_DIR(0u, a0)
                if (n > 1u) { Q8_R5_DIR(1u, a1) }
                if (n > 2u) { Q8_R5_DIR(2u, a2) }
                if (n > 3u) { Q8_R5_DIR(3u, a3) }
                if (n > 4u) { Q8_R5_DIR(4u, a4) }
                #undef Q8_R5_DIR
            }
            ulong yb0 = yz + ulong(b0) * p.y_stride + r;
            #define Q8_R5_EMIT(j, av) { float sv = sum8(av); if (ql == 0u) { y[yb0 + ulong(j) * p.y_stride] = sv; } }
            Q8_R5_EMIT(0u, a0)
            if (n > 1u) { Q8_R5_EMIT(1u, a1) }
            if (n > 2u) { Q8_R5_EMIT(2u, a2) }
            if (n > 3u) { Q8_R5_EMIT(3u, a3) }
            if (n > 4u) { Q8_R5_EMIT(4u, a4) }
            #undef Q8_R5_EMIT
        }
        return;
    }
    device const float* xb = (r0 < p.seg1 ? x0 : (r0 < p.seg2 ? x1 : x2)) + ulong(g.z) * p.x_z;
    for (uint b0 = 0u; b0 < p.nb; b0 += 5u) {
        uint n = min(5u, p.nb - b0);
        device const float* xb0 = xb + ulong(b0) * p.x_stride;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
        for (uint k0 = 0u; k0 < p.k; k0 += 256u) {
            uint rem4 = min(256u, p.k - k0) >> 2;
            if (sg < n) {
                for (uint s = 0u; s < 2u; s++) {
                    uint off = s * 32u + lane;
                    float4 xv = (off < rem4)
                        ? *((device const float4*)(xb0 + ulong(sg) * p.x_stride + k0 + off * 4u))
                        : float4(0.0f);
                    xs[sg][off] = xv;
                    float s4 = (xv.x + xv.y) + (xv.z + xv.w);
                    s4 += simd_shuffle_xor(s4, 1u);
                    s4 += simd_shuffle_xor(s4, 2u);
                    if ((lane & 3u) == 0u) { sxs[sg][off >> 2] = s4; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (vr) {
                #pragma unroll
                for (uint s = 0u; s < 2u; s++) {
                    uint c = ((k0 + s * 128u) >> 4) + ql;
                    if (c < chunks) {
                        uint grp = c >> 2;
                        float sa = bf16f(sr[grp]), ba = bf16f(br[grp]);
                        uint4 qw = qr[c];
                        float4 qa0 = float4(as_type<uchar4>(qw.x)), qa1 = float4(as_type<uchar4>(qw.y));
                        float4 qa2 = float4(as_type<uchar4>(qw.z)), qa3 = float4(as_type<uchar4>(qw.w));
                        uint b4 = s * 32u + (ql << 2);
                        uint sqi = s * 8u + ql;
                        #define Q8_R5_ACC(idx, av) { \
                            float4 v0 = xs[(idx)][b4 + 0u], v1 = xs[(idx)][b4 + 1u]; \
                            float4 v2 = xs[(idx)][b4 + 2u], v3 = xs[(idx)][b4 + 3u]; \
                            (av) += sa * ((dot(qa0, v0) + dot(qa1, v1)) + (dot(qa2, v2) + dot(qa3, v3))) + ba * sxs[(idx)][sqi]; \
                        }
                        if (n == 5u) {
                            Q8_R5_ACC(0u, a0) Q8_R5_ACC(1u, a1) Q8_R5_ACC(2u, a2) Q8_R5_ACC(3u, a3) Q8_R5_ACC(4u, a4)
                        } else if (n == 4u) {
                            Q8_R5_ACC(0u, a0) Q8_R5_ACC(1u, a1) Q8_R5_ACC(2u, a2) Q8_R5_ACC(3u, a3)
                        } else {
                            Q8_R5_ACC(0u, a0)
                            if (n > 1u) { Q8_R5_ACC(1u, a1) }
                            if (n > 2u) { Q8_R5_ACC(2u, a2) }
                        }
                        #undef Q8_R5_ACC
                    }
                }
            }
            if (k0 + 256u < p.k || b0 + 5u < p.nb) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (vr) {
            ulong yb0 = yz + ulong(b0) * p.y_stride + r;
            #define Q8_R5_EMIT(j, av) { float sv = sum8(av); if (ql == 0u) { y[yb0 + ulong(j) * p.y_stride] = sv; } }
            Q8_R5_EMIT(0u, a0)
            if (n > 1u) { Q8_R5_EMIT(1u, a1) }
            if (n > 2u) { Q8_R5_EMIT(2u, a2) }
            if (n > 3u) { Q8_R5_EMIT(3u, a3) }
            if (n > 4u) { Q8_R5_EMIT(4u, a4) }
            #undef Q8_R5_EMIT
        }
    }
}

// bfloat16 [rows, k], k a multiple of 8 (32-lane full-SG per row, nsg rows/TG,
// zero barriers, zero TG memory so small BF16 projections saturate M6 DRAM across
// all 12 cores while staying bit-identical across R=1, R=8, and any nsg).
template <uint R>
inline void bf16_gemv_impl(
    device const ushort* w,
    device const float* x0, device const float* x1, device const float* x2,
    device float* y, constant GemvP& p, uint3 g, uint sg, uint lane, uint nsg)
{
    uint r = g.x * nsg + sg;
    if (r >= p.rows) { return; }
    ulong zr = ulong(g.z) * p.w_z + r;
    device const ushort4* wrow = (device const ushort4*)(w + zr * p.k);
    device const float* xb = (r < p.seg1 ? x0 : (r < p.seg2 ? x1 : x2)) + ulong(g.z) * p.x_z;
    uint chunks = p.k / 8u;
    ulong yz = ulong(g.z) * p.y_z;
    if (R == 1u) {
        for (uint b0 = 0u; b0 < p.nb; b0++) {
            float acc = 0.0f;
            device const float* xr = xb + ulong(b0) * p.x_stride;
            for (uint c = lane; c < chunks; c += 32u) {
                ushort4 u0 = wrow[c * 2u + 0u];
                ushort4 u1 = wrow[c * 2u + 1u];
                float4 w0 = float4(bf16f(u0.x), bf16f(u0.y), bf16f(u0.z), bf16f(u0.w));
                float4 w1 = float4(bf16f(u1.x), bf16f(u1.y), bf16f(u1.z), bf16f(u1.w));
                device const float4* xv = (device const float4*)(xr + c * 8u);
                acc += dot(w0, xv[0]) + dot(w1, xv[1]);
            }
            float v = simd_sum(acc);
            if (lane == 0u) { y[yz + ulong(b0) * p.y_stride + r] = v; }
        }
        return;
    }
    for (uint b0 = 0u; b0 < p.nb; b0 += 8u) {
        uint n = min(8u, p.nb - b0);
        device const float* xb0 = xb + ulong(b0) * p.x_stride;
        device const float* xr0 = xb0;
        device const float* xr1 = xb0 + ulong(min(1u, n - 1u)) * p.x_stride;
        device const float* xr2 = xb0 + ulong(min(2u, n - 1u)) * p.x_stride;
        device const float* xr3 = xb0 + ulong(min(3u, n - 1u)) * p.x_stride;
        device const float* xr4 = xb0 + ulong(min(4u, n - 1u)) * p.x_stride;
        device const float* xr5 = xb0 + ulong(min(5u, n - 1u)) * p.x_stride;
        device const float* xr6 = xb0 + ulong(min(6u, n - 1u)) * p.x_stride;
        device const float* xr7 = xb0 + ulong(min(7u, n - 1u)) * p.x_stride;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint c = lane; c < chunks; c += 32u) {
            ushort4 u0 = wrow[c * 2u + 0u];
            ushort4 u1 = wrow[c * 2u + 1u];
            float4 w0 = float4(bf16f(u0.x), bf16f(u0.y), bf16f(u0.z), bf16f(u0.w));
            float4 w1 = float4(bf16f(u1.x), bf16f(u1.y), bf16f(u1.z), bf16f(u1.w));
            #define BF16_ROW_ACC(xr_p, acc_v) { \
                device const float4* xv = (device const float4*)((xr_p) + c * 8u); \
                (acc_v) += dot(w0, xv[0]) + dot(w1, xv[1]); \
            }
            if (n == 8u) {
                BF16_ROW_ACC(xr0, a0) BF16_ROW_ACC(xr1, a1) BF16_ROW_ACC(xr2, a2) BF16_ROW_ACC(xr3, a3)
                BF16_ROW_ACC(xr4, a4) BF16_ROW_ACC(xr5, a5) BF16_ROW_ACC(xr6, a6) BF16_ROW_ACC(xr7, a7)
            } else if (n == 6u) {
                BF16_ROW_ACC(xr0, a0) BF16_ROW_ACC(xr1, a1) BF16_ROW_ACC(xr2, a2) BF16_ROW_ACC(xr3, a3)
                BF16_ROW_ACC(xr4, a4) BF16_ROW_ACC(xr5, a5)
            } else if (n == 5u) {
                BF16_ROW_ACC(xr0, a0) BF16_ROW_ACC(xr1, a1) BF16_ROW_ACC(xr2, a2) BF16_ROW_ACC(xr3, a3)
                BF16_ROW_ACC(xr4, a4)
            } else if (n == 4u) {
                BF16_ROW_ACC(xr0, a0) BF16_ROW_ACC(xr1, a1) BF16_ROW_ACC(xr2, a2) BF16_ROW_ACC(xr3, a3)
            } else {
                BF16_ROW_ACC(xr0, a0)
                if (n > 1u) { BF16_ROW_ACC(xr1, a1) }
                if (n > 2u) { BF16_ROW_ACC(xr2, a2) }
                if (n > 3u) { BF16_ROW_ACC(xr3, a3) }
                if (n > 4u) { BF16_ROW_ACC(xr4, a4) }
                if (n > 5u) { BF16_ROW_ACC(xr5, a5) }
                if (n > 6u) { BF16_ROW_ACC(xr6, a6) }
            }
            #undef BF16_ROW_ACC
        }
        ulong yb0 = yz + ulong(b0) * p.y_stride + r;
        float s0 = simd_sum(a0); if (lane == 0u) { y[yb0] = s0; }
        if (n > 1u) { float s1 = simd_sum(a1); if (lane == 0u) { y[yb0 + p.y_stride] = s1; } }
        if (n > 2u) { float s2 = simd_sum(a2); if (lane == 0u) { y[yb0 + 2ul * p.y_stride] = s2; } }
        if (n > 3u) { float s3 = simd_sum(a3); if (lane == 0u) { y[yb0 + 3ul * p.y_stride] = s3; } }
        if (n > 4u) { float s4 = simd_sum(a4); if (lane == 0u) { y[yb0 + 4ul * p.y_stride] = s4; } }
        if (n > 5u) { float s5 = simd_sum(a5); if (lane == 0u) { y[yb0 + 5ul * p.y_stride] = s5; } }
        if (n > 6u) { float s6 = simd_sum(a6); if (lane == 0u) { y[yb0 + 6ul * p.y_stride] = s6; } }
        if (n > 7u) { float s7 = simd_sum(a7); if (lane == 0u) { y[yb0 + 7ul * p.y_stride] = s7; } }
    }
}

// Grid (ceil(rows / nsg), 1, groups), block 32 * nsg (32L full-SG/row).
kernel void bf16_gemv_r1(
    device const ushort* w [[buffer(0)]], device const float* x0 [[buffer(1)]],
    device const float* x1 [[buffer(2)]], device const float* x2 [[buffer(3)]],
    device float* y [[buffer(4)]], constant GemvP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    bf16_gemv_impl<1>(w, x0, x1, x2, y, p, g, sg, lane, nsg);
}

// Grid (ceil(rows / nsg), 1, groups), block 32 * nsg (32L full-SG/row, zero barriers/TG).
kernel void bf16_gemv_r8(
    device const ushort* w [[buffer(0)]], device const float* x0 [[buffer(1)]],
    device const float* x1 [[buffer(2)]], device const float* x2 [[buffer(3)]],
    device float* y [[buffer(4)]], constant GemvP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    bf16_gemv_impl<8>(w, x0, x1, x2, y, p, g, sg, lane, nsg);
}

// ---- Q's head norm: the per-head weight, clip_l2 and the log scale ----

struct QPostP {
    uint heads; uint rows; uint in_stride; uint pos0;
    float clip; float alpha; float floor_n; uint global_scale;
};

inline float log_tau(float alpha, float floor_n, uint pos) {
    if (alpha == 0.0f || floor_n <= 0.0f) { return 1.0f; }
    return 1.0f + alpha * precise::log(max((float(pos) + 1.0f) / floor_n, 1.0f));
}

// Grid (heads, rows), 128 threads: out[b][h] = clip(q[b][h] * w[h]) * tau
// (also writes half copy `out_h` for pure half x half `attn_mpp`).
kernel void q_post(
    device const float* q [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    device half* out_h [[buffer(3)]],
    constant QPostP& p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float sh[32];
    uint h = g.x, b = g.y;
    if (h >= p.heads || b >= p.rows) { return; }
    float v = q[ulong(b) * p.in_stride + h * 128 + t] * w[h * 128 + t];
    float nn = precise::sqrt(tg_sum(v * v, sh, sg, lane, nsg));
    if (p.clip > 0.0f) { v *= min(p.clip / (nn + 1e-6f), 1.0f); }
    float tau = p.global_scale != 0 ? log_tau(p.alpha, p.floor_n, p.pos0 + b) : 1.0f;
    float res = v * tau;
    ulong idx = ulong(b) * p.heads * 128 + h * 128 + t;
    out[idx] = res;
    out_h[idx] = half(res);
}

// ---- K and V: the short convolution, the head norms and the cache append ----

struct KvPostP {
    uint kvh; uint rows; uint in_stride; uint k_col; uint v_col;
    uint taps_stride; uint k_taps_col; uint v_taps_col; uint projected;
    uint n_conv; uint cap; uint pos0; uint q4;
    float clip; float eps; uint ext_rows;
};

// One 64-wide group's affine quantization (bias bf16(min), scale
// bf16(max((max - min) / top, 2^-126))): this thread's level.
inline uint level_of(float v, float lo, float hi, float top, bool q4, thread ushort& sc, thread ushort& bi) {
    bi = f2bf(lo);
    sc = f2bf(max((hi - lo) / top, 1.17549435e-38f));
    float s = bf16f(sc), bb = bf16f(bi);
    float l = (v - bb) / s;
    if (q4) {
        return (isnan(l) || l <= 0.0f) ? 0u : uint(min(round(l), 15.0f));
    }
    return isnan(l) ? 0u : uint(clamp(round(l), 0.0f, 255.0f));
}

// Quantize this head-row (one value a thread, 128 threads) into a q8_0 or
// q4 cache row.
inline void store_row(float v, device uchar* cache, uint row, uint rows_total, bool q4,
                      threadgroup float* mm, threadgroup atomic_uint* words, uint t)
{
    float lo = simd_min(v), hi = simd_max(v);
    uint sgi = t / 32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((t & 31) == 0) { mm[sgi * 2] = lo; mm[sgi * 2 + 1] = hi; }
    if (t < 16) { atomic_store_explicit(&words[t], 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pair = (t / 64) * 2;
    lo = min(mm[pair * 2], mm[pair * 2 + 2]);
    hi = max(mm[pair * 2 + 1], mm[pair * 2 + 3]);
    ushort sc, bi;
    uint lvl = level_of(v, lo, hi, q4 ? 15.0f : 255.0f, q4, sc, bi);
    uint grp = t / 64;
    if (q4) {
        atomic_fetch_or_explicit(&words[t / 8], lvl << (4 * (t % 8)), memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device uint* qw = (device uint*)cache;
        if (t < 16) { qw[ulong(row) * 16 + t] = atomic_load_explicit(&words[t], memory_order_relaxed); }
        device uint* sb = (device uint*)(cache + ulong(rows_total) * 64);
        if ((t & 63) == 0) { sb[ulong(row) * 2 + grp] = uint(sc) | (uint(bi) << 16); }
    } else {
        cache[ulong(row) * 128 + t] = uchar(lvl);
        device ushort* scales = (device ushort*)(cache + ulong(rows_total) * 128);
        device ushort* biases = scales + ulong(rows_total) * 2;
        if ((t & 63) == 0) { scales[ulong(row) * 2 + grp] = sc; biases[ulong(row) * 2 + grp] = bi; }
    }
}

// Grid (kvh, 2, 1) (sequential rows) or (kvh, 2, rows) (one row per threadgroup):
// g.y 0 is K, 1 is V; 128 threads, one channel each. The convolution reads the
// committed state (`state`, [n_conv - 1, channels], oldest first) and writes the
// extended history `ext` ([n_conv - 1 + ext_rows, channels]: the state, then each
// row's input), which conv_commit later cuts back to the state. K: clip_l2; V: RMS
// norm (no weight). Each row is appended at row h * cap + (pos0 + b) % cap.
kernel void kv_post(
    device const float* proj [[buffer(0)]],
    device const float* taps [[buffer(1)]],
    device const float* k_conv [[buffer(2)]],
    device const float* v_conv [[buffer(3)]],
    device const float* k_state [[buffer(4)]],
    device const float* v_state [[buffer(5)]],
    device float* k_ext [[buffer(6)]],
    device float* v_ext [[buffer(7)]],
    device uchar* k_cache [[buffer(8)]],
    device uchar* v_cache [[buffer(9)]],
    constant KvPostP& p [[buffer(10)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint3 ngrid [[threadgroups_per_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float sh[32];
    threadgroup float mm[16];
    threadgroup atomic_uint words[16];
    uint h = g.x;
    bool is_v = g.y == 1;
    if (h >= p.kvh) { return; }
    uint ch = p.kvh * 128;
    uint c = h * 128 + t;
    device const float* conv = is_v ? v_conv : k_conv;
    device const float* state = is_v ? v_state : k_state;
    device float* ext = is_v ? v_ext : k_ext;
    device uchar* cache = is_v ? v_cache : k_cache;
    uint col = is_v ? p.v_col : p.k_col;
    uint tcol = is_v ? p.v_taps_col : p.k_taps_col;
    uint tail = p.n_conv - 1;
    float terms = float(p.n_conv * (p.projected != 0 ? 2u : 1u) + 1u);
    float denom = precise::sqrt(terms);
    uint rows_total = p.kvh * p.cap;
    if (ngrid.z > 1u) {
        uint b = g.z;
        if (b >= p.rows) { return; }
        if (b == 0u) {
            for (uint j = 0; j < tail; j++) { ext[j * ch + c] = state[j * ch + c]; }
        }
        float xv = proj[ulong(b) * p.in_stride + col + c];
        ext[(tail + b) * ch + c] = xv;
        float sum = 0.0f;
        for (uint tt = 0; tt < p.n_conv; tt++) {
            float coef = conv[tt * ch + c];
            uint position = tt;
            if (p.projected != 0) {
                coef += taps[ulong(b) * p.taps_stride + tcol + h * p.n_conv + tt];
                position = tail - tt;
            }
            uint idx = b + position;
            float lagged = idx < tail
                ? state[idx * ch + c]
                : (position == tail ? xv : proj[ulong(idx - tail) * p.in_stride + col + c]);
            sum += lagged * coef;
        }
        float y = (sum + xv) / denom;
        float ss = tg_sum(y * y, sh, sg, lane, nsg);
        if (is_v) {
            y *= 1.0f / precise::sqrt(ss / 128.0f + p.eps);
        } else if (p.clip > 0.0f) {
            y *= min(p.clip / (precise::sqrt(ss) + 1e-6f), 1.0f);
        }
        uint row = h * p.cap + (p.pos0 + b) % p.cap;
        store_row(y, cache, row, rows_total, p.q4 != 0, mm, words, t);
        return;
    }
    float hist[8];
    for (uint j = 0; j < tail; j++) { hist[j] = state[j * ch + c]; ext[j * ch + c] = hist[j]; }
    float wt[8];
    for (uint j = 0; j < p.n_conv; j++) { wt[j] = conv[j * ch + c]; }
    for (uint b = 0; b < p.rows; b++) {
        float xv = proj[ulong(b) * p.in_stride + col + c];
        float sum = 0.0f;
        for (uint tt = 0; tt < p.n_conv; tt++) {
            float coef = wt[tt];
            uint position = tt;
            if (p.projected != 0) {
                coef += taps[ulong(b) * p.taps_stride + tcol + h * p.n_conv + tt];
                position = tail - tt;
            }
            float lagged = position < tail ? hist[position] : xv;
            sum += lagged * coef;
        }
        float y = (sum + xv) / denom;
        for (uint j = 0; j + 1 < tail; j++) { hist[j] = hist[j + 1]; }
        if (tail > 0) { hist[tail - 1] = xv; }
        ext[(tail + b) * ch + c] = xv;
        float ss = tg_sum(y * y, sh, sg, lane, nsg);
        if (is_v) {
            y *= 1.0f / precise::sqrt(ss / 128.0f + p.eps);
        } else if (p.clip > 0.0f) {
            y *= min(p.clip / (precise::sqrt(ss) + 1e-6f), 1.0f);
        }
        uint row = h * p.cap + (p.pos0 + b) % p.cap;
        store_row(y, cache, row, rows_total, p.q4 != 0, mm, words, t);
    }
}

// The convolution states after `keep` more rows: state = ext[keep ..
// keep + tail] for every (state, channel) in the list. Grid (ceil(max
// channels / 256), states).
struct CommitEntry { uint state_off; uint ext_off; uint channels; uint pad; };
struct CommitP { uint tail; uint keep; uint n; uint pad; CommitEntry e[200]; };

kernel void conv_commit(
    device float* states [[buffer(0)]],
    device const float* exts [[buffer(1)]],
    constant CommitP& p [[buffer(2)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint2 ntv [[threads_per_threadgroup]])
{
    uint nt = ntv.x;
    if (g.y >= p.n) { return; }
    CommitEntry e = p.e[g.y];
    uint c = g.x * nt + t;
    if (c >= e.channels) { return; }
    for (uint j = 0; j < p.tail; j++) {
        states[ulong(e.state_off) + j * e.channels + c] = exts[ulong(e.ext_off) + (p.keep + j) * e.channels + c];
    }
}

// ---- the relative position table ----

struct RelP {
    uint heads; uint rows; uint d_rel; uint range; uint in_stride; uint in_col;
    uint pos0; float clip; float alpha; float floor_n; uint global_scale;
};

// Grid (heads, ceil(rows / 16)), 256 threads (8 SIMD-groups): stages up to
// 16 rows of v[r] = clip_l2(r[b][h] * scale[h]) * tau, then reads proj[:, d]
// once across all rows (float4-vectorized when range % 4 == 0, bit-identical
// across rows=1, 2..8, and prefill).
kernel void rel_table(
    device const float* r [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* proj [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RelP& p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint2 ngrid [[threadgroups_per_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint2 ntv [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float v[16][32];
    uint nt = ntv.x;
    uint h = g.x;
    if (h >= p.heads) { return; }
    uint b0 = g.y * 16u;
    if (b0 >= p.rows) { return; }
    uint nr = min(16u, p.rows - b0);
    float sc = lane < p.d_rel ? scale[h * p.d_rel + lane] : 0.0f;
    for (uint pass = 0u; pass < 2u; pass++) {
        uint rr = sg + pass * 8u;
        if (rr < nr) {
            uint b = b0 + rr;
            float a = lane < p.d_rel ? r[ulong(b) * p.in_stride + p.in_col + h * p.d_rel + lane] * sc : 0.0f;
            float nn = precise::sqrt(simd_sum(a * a));
            if (p.clip > 0.0f) { a *= min(p.clip / (nn + 1e-6f), 1.0f); }
            float tau = p.global_scale != 0 ? log_tau(p.alpha, p.floor_n, p.pos0 + b) : 1.0f;
            v[rr][lane] = a * tau;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong out_h = ulong(h) * p.range;
    ulong out_row = ulong(p.heads) * p.range;
    if ((p.range & 3u) == 0u) {
        uint r4 = p.range >> 2;
        for (uint d4 = t; d4 < r4; d4 += nt) {
            uint d = d4 << 2;
            if (nr == 16u) {
                float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
                float4 s4 = float4(0.0f), s5 = float4(0.0f), s6 = float4(0.0f), s7 = float4(0.0f);
                float4 s8 = float4(0.0f), s9 = float4(0.0f), s10 = float4(0.0f), s11 = float4(0.0f);
                float4 s12 = float4(0.0f), s13 = float4(0.0f), s14 = float4(0.0f), s15 = float4(0.0f);
                for (uint j = 0u; j < p.d_rel; j++) {
                    float4 pr = *((device const float4*)(proj + ulong(j) * p.range + d));
                    s0 = fma(float4(v[0][j]), pr, s0); s1 = fma(float4(v[1][j]), pr, s1);
                    s2 = fma(float4(v[2][j]), pr, s2); s3 = fma(float4(v[3][j]), pr, s3);
                    s4 = fma(float4(v[4][j]), pr, s4); s5 = fma(float4(v[5][j]), pr, s5);
                    s6 = fma(float4(v[6][j]), pr, s6); s7 = fma(float4(v[7][j]), pr, s7);
                    s8 = fma(float4(v[8][j]), pr, s8); s9 = fma(float4(v[9][j]), pr, s9);
                    s10 = fma(float4(v[10][j]), pr, s10); s11 = fma(float4(v[11][j]), pr, s11);
                    s12 = fma(float4(v[12][j]), pr, s12); s13 = fma(float4(v[13][j]), pr, s13);
                    s14 = fma(float4(v[14][j]), pr, s14); s15 = fma(float4(v[15][j]), pr, s15);
                }
                ulong base = ulong(b0) * out_row + out_h + d;
                *((device float4*)(out + base + 0ul * out_row)) = s0;
                *((device float4*)(out + base + 1ul * out_row)) = s1;
                *((device float4*)(out + base + 2ul * out_row)) = s2;
                *((device float4*)(out + base + 3ul * out_row)) = s3;
                *((device float4*)(out + base + 4ul * out_row)) = s4;
                *((device float4*)(out + base + 5ul * out_row)) = s5;
                *((device float4*)(out + base + 6ul * out_row)) = s6;
                *((device float4*)(out + base + 7ul * out_row)) = s7;
                *((device float4*)(out + base + 8ul * out_row)) = s8;
                *((device float4*)(out + base + 9ul * out_row)) = s9;
                *((device float4*)(out + base + 10ul * out_row)) = s10;
                *((device float4*)(out + base + 11ul * out_row)) = s11;
                *((device float4*)(out + base + 12ul * out_row)) = s12;
                *((device float4*)(out + base + 13ul * out_row)) = s13;
                *((device float4*)(out + base + 14ul * out_row)) = s14;
                *((device float4*)(out + base + 15ul * out_row)) = s15;
            } else if (nr == 8u) {
                float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
                float4 s4 = float4(0.0f), s5 = float4(0.0f), s6 = float4(0.0f), s7 = float4(0.0f);
                for (uint j = 0u; j < p.d_rel; j++) {
                    float4 pr = *((device const float4*)(proj + ulong(j) * p.range + d));
                    s0 = fma(float4(v[0][j]), pr, s0); s1 = fma(float4(v[1][j]), pr, s1);
                    s2 = fma(float4(v[2][j]), pr, s2); s3 = fma(float4(v[3][j]), pr, s3);
                    s4 = fma(float4(v[4][j]), pr, s4); s5 = fma(float4(v[5][j]), pr, s5);
                    s6 = fma(float4(v[6][j]), pr, s6); s7 = fma(float4(v[7][j]), pr, s7);
                }
                ulong base = ulong(b0) * out_row + out_h + d;
                *((device float4*)(out + base + 0ul * out_row)) = s0;
                *((device float4*)(out + base + 1ul * out_row)) = s1;
                *((device float4*)(out + base + 2ul * out_row)) = s2;
                *((device float4*)(out + base + 3ul * out_row)) = s3;
                *((device float4*)(out + base + 4ul * out_row)) = s4;
                *((device float4*)(out + base + 5ul * out_row)) = s5;
                *((device float4*)(out + base + 6ul * out_row)) = s6;
                *((device float4*)(out + base + 7ul * out_row)) = s7;
            } else if (nr == 1u) {
                float4 s0 = float4(0.0f);
                for (uint j = 0u; j < p.d_rel; j++) {
                    float4 pr = *((device const float4*)(proj + ulong(j) * p.range + d));
                    s0 = fma(float4(v[0][j]), pr, s0);
                }
                *((device float4*)(out + ulong(b0) * out_row + out_h + d)) = s0;
            } else {
                for (uint r0 = 0u; r0 < nr; r0 += 8u) {
                    uint rn = min(8u, nr - r0);
                    float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
                    float4 s4 = float4(0.0f), s5 = float4(0.0f), s6 = float4(0.0f), s7 = float4(0.0f);
                    for (uint j = 0u; j < p.d_rel; j++) {
                        float4 pr = *((device const float4*)(proj + ulong(j) * p.range + d));
                        s0 = fma(float4(v[r0 + 0u][j]), pr, s0);
                        if (rn > 1u) { s1 = fma(float4(v[r0 + 1u][j]), pr, s1); }
                        if (rn > 2u) { s2 = fma(float4(v[r0 + 2u][j]), pr, s2); }
                        if (rn > 3u) { s3 = fma(float4(v[r0 + 3u][j]), pr, s3); }
                        if (rn > 4u) { s4 = fma(float4(v[r0 + 4u][j]), pr, s4); }
                        if (rn > 5u) { s5 = fma(float4(v[r0 + 5u][j]), pr, s5); }
                        if (rn > 6u) { s6 = fma(float4(v[r0 + 6u][j]), pr, s6); }
                        if (rn > 7u) { s7 = fma(float4(v[r0 + 7u][j]), pr, s7); }
                    }
                    ulong base = ulong(b0 + r0) * out_row + out_h + d;
                    *((device float4*)(out + base + 0ul * out_row)) = s0;
                    if (rn > 1u) { *((device float4*)(out + base + 1ul * out_row)) = s1; }
                    if (rn > 2u) { *((device float4*)(out + base + 2ul * out_row)) = s2; }
                    if (rn > 3u) { *((device float4*)(out + base + 3ul * out_row)) = s3; }
                    if (rn > 4u) { *((device float4*)(out + base + 4ul * out_row)) = s4; }
                    if (rn > 5u) { *((device float4*)(out + base + 5ul * out_row)) = s5; }
                    if (rn > 6u) { *((device float4*)(out + base + 6ul * out_row)) = s6; }
                    if (rn > 7u) { *((device float4*)(out + base + 7ul * out_row)) = s7; }
                }
            }
        }
        return;
    }
    for (uint d = t; d < p.range; d += nt) {
        for (uint r0 = 0u; r0 < nr; r0 += 4u) {
            uint rn = min(4u, nr - r0);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint j = 0u; j < p.d_rel; j++) {
                float pr = proj[ulong(j) * p.range + d];
                s0 = fma(v[r0 + 0u][j], pr, s0);
                if (rn > 1u) { s1 = fma(v[r0 + 1u][j], pr, s1); }
                if (rn > 2u) { s2 = fma(v[r0 + 2u][j], pr, s2); }
                if (rn > 3u) { s3 = fma(v[r0 + 3u][j], pr, s3); }
            }
            ulong base = ulong(b0 + r0) * out_row + out_h + d;
            out[base + 0ul * out_row] = s0;
            if (rn > 1u) { out[base + 1ul * out_row] = s1; }
            if (rn > 2u) { out[base + 2ul * out_row] = s2; }
            if (rn > 3u) { out[base + 3ul * out_row] = s3; }
        }
    }
}

// ---- split-K decode attention over a q8_0 ring or a q4 cache ----

struct AttnP {
    uint heads; uint kvh; uint cap; uint window; uint range; uint rows; uint pos0;
    uint chunk; uint nsplit; float scale; uint q4; uint q_stride;
};

// Grid (nsplit, kvh, rows), 128 threads (4 SIMD-groups): the query heads of
// KV head h (GQA, at most 4) for row b over positions [lo, hi) of split s,
// lane l holding dimensions 4l..4l+3; partial (m, l, acc[128]) per (row,
// head, split), 132 floats each.
kernel void attn_split(
    device const float* q [[buffer(0)]],
    device const uchar* kc [[buffer(1)]],
    device const uchar* vc [[buffer(2)]],
    device const float* rel [[buffer(3)]],
    device float* part [[buffer(4)]],
    constant AttnP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tm[4][4];
    threadgroup float tl[4][4];
    threadgroup float ta[4][4][128];
    uint s = g.x, h = g.y, b = g.z;
    if (h >= p.kvh || b >= p.rows) { return; }
    uint grp = p.heads / p.kvh;
    uint pos = p.pos0 + b;
    uint seq = pos + 1;
    uint start = (p.window > 0 && seq > p.window) ? seq - p.window : 0;
    uint lo = start + s * p.chunk;
    uint hi = min(lo + p.chunk, seq);
    float4 qv[4];
    float m[4], l[4];
    float4 acc[4];
    for (uint j = 0; j < 4; j++) {
        qv[j] = float4(0.0f);
        if (j < grp) {
            qv[j] = *((device const float4*)(q + ulong(b) * p.q_stride + (h * grp + j) * 128 + lane * 4));
        }
        m[j] = -INFINITY; l[j] = 0.0f; acc[j] = float4(0.0f);
    }
    uint rows_total = p.kvh * p.cap;
    uint gi = lane >> 4;
    for (uint pp = lo + sg; pp < hi; pp += 4) {
        uint row = h * p.cap + pp % p.cap;
        float4 kv4, vv4;
        if (p.q4 != 0) {
            device const ushort* kq = (device const ushort*)(kc);
            device const ushort* vq = (device const ushort*)(vc);
            device const uint* ksb = (device const uint*)(kc + ulong(rows_total) * 64);
            device const uint* vsb = (device const uint*)(vc + ulong(rows_total) * 64);
            uint kw = uint(kq[ulong(row) * 32 + lane]);
            uint vw = uint(vq[ulong(row) * 32 + lane]);
            uint ks = ksb[ulong(row) * 2 + gi], vs = vsb[ulong(row) * 2 + gi];
            float ksc = bf16f(ushort(ks & 0xffffu)), kbi = bf16f(ushort(ks >> 16));
            float vsc = bf16f(ushort(vs & 0xffffu)), vbi = bf16f(ushort(vs >> 16));
            kv4 = float4(float(kw & 15u), float((kw >> 4) & 15u), float((kw >> 8) & 15u), float((kw >> 12) & 15u)) * ksc + kbi;
            vv4 = float4(float(vw & 15u), float((vw >> 4) & 15u), float((vw >> 8) & 15u), float((vw >> 12) & 15u)) * vsc + vbi;
        } else {
            device const ushort* kscl = (device const ushort*)(kc + ulong(rows_total) * 128);
            device const ushort* kbia = kscl + ulong(rows_total) * 2;
            device const ushort* vscl = (device const ushort*)(vc + ulong(rows_total) * 128);
            device const ushort* vbia = vscl + ulong(rows_total) * 2;
            uchar4 kq = *((device const uchar4*)(kc + ulong(row) * 128 + lane * 4));
            uchar4 vq = *((device const uchar4*)(vc + ulong(row) * 128 + lane * 4));
            kv4 = float4(kq) * bf16f(kscl[ulong(row) * 2 + gi]) + bf16f(kbia[ulong(row) * 2 + gi]);
            vv4 = float4(vq) * bf16f(vscl[ulong(row) * 2 + gi]) + bf16f(vbia[ulong(row) * 2 + gi]);
        }
        uint dist = pos - pp;
        for (uint j = 0; j < 4; j++) {
            if (j < grp) {
                float d = simd_sum(dot(qv[j], kv4));
                uint head = h * grp + j;
                float bias = dist < p.range ? rel[(ulong(b) * p.heads + head) * p.range + dist] : 0.0f;
                float sc = p.scale * d + bias;
                float mn = max(m[j], sc);
                float corr = precise::exp(m[j] - mn);
                float e = precise::exp(sc - mn);
                l[j] = l[j] * corr + e;
                acc[j] = acc[j] * corr + e * vv4;
                m[j] = mn;
            }
        }
    }
    for (uint j = 0; j < 4; j++) {
        if (lane == 0) { tm[sg][j] = m[j]; tl[sg][j] = l[j]; }
        ta[sg][j][lane * 4 + 0] = acc[j].x;
        ta[sg][j][lane * 4 + 1] = acc[j].y;
        ta[sg][j][lane * 4 + 2] = acc[j].z;
        ta[sg][j][lane * 4 + 3] = acc[j].w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint d = sg * 32 + lane;
    for (uint j = 0; j < grp; j++) {
        float mx = max(max(tm[0][j], tm[1][j]), max(tm[2][j], tm[3][j]));
        float ll = 0.0f, a = 0.0f;
        if (mx != -INFINITY) {
            for (uint k = 0; k < 4; k++) {
                float f = precise::exp(tm[k][j] - mx);
                ll += tl[k][j] * f;
                a += ta[k][j][d] * f;
            }
        }
        uint head = h * grp + j;
        device float* o = part + ((ulong(b) * p.heads + head) * p.nsplit + s) * 132;
        if (d == 0) { o[0] = mx; o[1] = ll; }
        o[4 + d] = a;
    }
}

// Decode and verify attention (a pass of at most 16 rows): threadgroup
// (split s, KV head h) takes EVERY row of the pass and every query head of
// h, so each position's K and V are read and dequantized once for all of
// them. The (row, head) pairs c = b grp + j (row b, head h grp + j) go in
// tiles of 8, SIMD-group g tile g (f32 simdgroup matrices, as attn_flash);
// the threadgroup's nt / 32 SIMD-groups (at least 8) stage the K and V of
// 16 positions at a time. Split s takes the whole chunk [(c0 + s) chunk,
// (c0 + s + 1) chunk) of positions (c0 = the first row's first position /
// chunk), so a row's partials are the same whatever other rows the pass
// holds: a decode step's and a verified block's rows agree bit for bit.
template <uint NSG>
inline void attn_rows_impl(
    device const float* q,
    device const uchar* kc,
    device const uchar* vc,
    device const float* rel,
    device float* part,
    constant AttnP& p,
    threadgroup float* kv,
    threadgroup float (*st)[8 * 16],
    threadgroup float (*dg)[64],
    uint3 g, uint t, uint nt, uint sg, uint lane)
{
    uint nsg = nt / 32u;
    uint grp = p.heads / p.kvh;
    uint s = g.x, h = g.y;
    if (h >= p.kvh || grp == 0u) { return; }
    uint npairs = p.rows * grp;
    uint last = p.pos0 + p.rows - 1u;
    uint lo_t = (p.window > 0u && p.pos0 + 1u > p.window) ? p.pos0 + 1u - p.window : 0u;
    uint lo = (lo_t / p.chunk + s) * p.chunk;
    uint hi = min(lo + p.chunk, last + 1u);
    bool active = sg < NSG && sg * 8u < npairs;
    simdgroup_float8x8 qm[16];
    simdgroup_float8x8 om[16];
    for (uint k = 0u; k < 16u; k++) { om[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
    for (uint r0 = 0u; r0 < min(nsg, NSG); r0 += 2u) {
        for (uint i = t; i < 2u * 8u * 128u; i += nt) {
            uint c = (r0 + i / (8u * 128u)) * 8u + (i % (8u * 128u)) / 128u, d = i % 128u;
            float v = 0.0f;
            if (c < npairs) {
                uint b = c / grp, j = c % grp;
                v = q[ulong(b) * p.q_stride + (h * grp + j) * 128u + d];
            }
            kv[i] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= r0 && sg < r0 + 2u) {
            for (uint k = 0u; k < 16u; k++) { simdgroup_load(qm[k], kv + (sg - r0) * 8u * 128u + k * 8u, 128u); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        for (uint i = lane; i < 64u; i += 32u) { dg[sg][i] = 0.0f; }
    }
    uint ri = lane / 4u, cq = (lane % 4u) * 4u;
    uint c = sg * 8u + ri;
    bool live = active && c < npairs;
    uint b = live ? c / grp : 0u;
    uint head = h * grp + (live ? c % grp : 0u);
    uint pos = p.pos0 + b;
    uint start = (p.window > 0u && pos + 1u > p.window) ? pos + 1u - p.window : 0u;
    float m = -INFINITY, l = 0.0f;
    uint rows_total = p.kvh * p.cap;
    device const uint2* kq2 = (device const uint2*)kc;
    device const uint2* ksb2 = (device const uint2*)(kc + ulong(rows_total) * 64u);
    device const uint2* vq2 = (device const uint2*)vc;
    device const uint2* vsb2 = (device const uint2*)(vc + ulong(rows_total) * 64u);
    for (uint p0 = lo; p0 < hi; p0 += 16u) {
        if (p.q4 != 0u) {
            for (uint i = t; i < 16u * 8u; i += nt) {
                uint cc = i >> 3, u2 = i & 7u, gi = u2 >> 2;
                uint pp = p0 + cc;
                threadgroup float4* kd = (threadgroup float4*)(kv + cc * 128u + u2 * 16u);
                if (pp < hi) {
                    uint row = h * p.cap + (pp < p.cap ? pp : pp % p.cap);
                    uint2 kw = kq2[ulong(row) * 8u + u2];
                    uint2 sb = ksb2[ulong(row)];
                    uint ks = (gi == 0u) ? sb.x : sb.y;
                    float ksc = bf16f(ushort(ks & 0xffffu)), kbi = bf16f(ushort(ks >> 16));
                    kd[0] = float4(float(kw.x & 15u), float((kw.x >> 4) & 15u), float((kw.x >> 8) & 15u), float((kw.x >> 12) & 15u)) * ksc + kbi;
                    kd[1] = float4(float((kw.x >> 16) & 15u), float((kw.x >> 20) & 15u), float((kw.x >> 24) & 15u), float(kw.x >> 28)) * ksc + kbi;
                    kd[2] = float4(float(kw.y & 15u), float((kw.y >> 4) & 15u), float((kw.y >> 8) & 15u), float((kw.y >> 12) & 15u)) * ksc + kbi;
                    kd[3] = float4(float((kw.y >> 16) & 15u), float((kw.y >> 20) & 15u), float((kw.y >> 24) & 15u), float(kw.y >> 28)) * ksc + kbi;
                } else {
                    kd[0] = float4(0.0f); kd[1] = float4(0.0f); kd[2] = float4(0.0f); kd[3] = float4(0.0f);
                }
            }
        } else {
            device const ushort* kscl = (device const ushort*)(kc + ulong(rows_total) * 128u);
            device const ushort* kbia = kscl + ulong(rows_total) * 2u;
            for (uint i = t; i < 16u * 16u; i += nt) {
                uint cc = i >> 4, d8 = i & 15u;
                uint pp = p0 + cc;
                float4 k0 = float4(0.0f), k1 = float4(0.0f);
                if (pp < hi) {
                    uint row = h * p.cap + (pp < p.cap ? pp : pp % p.cap);
                    uint gi = d8 >> 3;
                    device const uchar4* kq = (device const uchar4*)(kc + ulong(row) * 128u + d8 * 8u);
                    float ksc = bf16f(kscl[ulong(row) * 2u + gi]), kbi = bf16f(kbia[ulong(row) * 2u + gi]);
                    k0 = float4(kq[0]) * ksc + kbi;
                    k1 = float4(kq[1]) * ksc + kbi;
                }
                threadgroup float4* kd = (threadgroup float4*)(kv + cc * 128u + d8 * 8u);
                kd[0] = k0; kd[1] = k1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool need_scale = false;
        if (active) {
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0u; k < 16u; k++) {
                simdgroup_float8x8 k0, k1;
                simdgroup_load(k0, kv + k * 8u, 128u, ulong2(0, 0), true);
                simdgroup_load(k1, kv + 8u * 128u + k * 8u, 128u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qm[k], k0, s0);
                simdgroup_multiply_accumulate(s1, qm[k], k1, s1);
            }
            simdgroup_store(s0, st[sg], 16u);
            simdgroup_store(s1, st[sg] + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float sv[4];
            float mx = -INFINITY;
            for (uint e = 0u; e < 4u; e++) {
                uint pp = p0 + cq + e;
                float v = -INFINITY;
                if (live && pp >= start && pp <= pos && pp < hi) {
                    uint dist = pos - pp;
                    float bias = dist < p.range ? rel[(ulong(b) * p.heads + head) * p.range + dist] : 0.0f;
                    v = p.scale * st[sg][ri * 16u + cq + e] + bias;
                }
                sv[e] = v;
                mx = max(mx, v);
            }
            mx = max(mx, simd_shuffle_xor(mx, 1u));
            mx = max(mx, simd_shuffle_xor(mx, 2u));
            float mn = max(m, mx);
            float corr = mn == -INFINITY ? 1.0f : precise::exp(m - mn);
            float ps = 0.0f;
            for (uint e = 0u; e < 4u; e++) {
                float ev = sv[e] == -INFINITY ? 0.0f : precise::exp(sv[e] - mn);
                st[sg][ri * 16u + cq + e] = ev;
                ps += ev;
            }
            ps += simd_shuffle_xor(ps, 1u);
            ps += simd_shuffle_xor(ps, 2u);
            l = l * corr + ps;
            m = mn;
            need_scale = simd_any(corr != 1.0f);
            if (need_scale && cq == 0u) { dg[sg][ri * 9u] = corr; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.q4 != 0u) {
            for (uint i = t; i < 16u * 8u; i += nt) {
                uint cc = i >> 3, u2 = i & 7u, gi = u2 >> 2;
                uint pp = p0 + cc;
                threadgroup float4* vd = (threadgroup float4*)(kv + cc * 128u + u2 * 16u);
                if (pp < hi) {
                    uint row = h * p.cap + (pp < p.cap ? pp : pp % p.cap);
                    uint2 vw = vq2[ulong(row) * 8u + u2];
                    uint2 sb = vsb2[ulong(row)];
                    uint vs = (gi == 0u) ? sb.x : sb.y;
                    float vsc = bf16f(ushort(vs & 0xffffu)), vbi = bf16f(ushort(vs >> 16));
                    vd[0] = float4(float(vw.x & 15u), float((vw.x >> 4) & 15u), float((vw.x >> 8) & 15u), float((vw.x >> 12) & 15u)) * vsc + vbi;
                    vd[1] = float4(float((vw.x >> 16) & 15u), float((vw.x >> 20) & 15u), float((vw.x >> 24) & 15u), float(vw.x >> 28)) * vsc + vbi;
                    vd[2] = float4(float(vw.y & 15u), float((vw.y >> 4) & 15u), float((vw.y >> 8) & 15u), float((vw.y >> 12) & 15u)) * vsc + vbi;
                    vd[3] = float4(float((vw.y >> 16) & 15u), float((vw.y >> 20) & 15u), float((vw.y >> 24) & 15u), float(vw.y >> 28)) * vsc + vbi;
                } else {
                    vd[0] = float4(0.0f); vd[1] = float4(0.0f); vd[2] = float4(0.0f); vd[3] = float4(0.0f);
                }
            }
        } else {
            device const ushort* vscl = (device const ushort*)(vc + ulong(rows_total) * 128u);
            device const ushort* vbia = vscl + ulong(rows_total) * 2u;
            for (uint i = t; i < 16u * 16u; i += nt) {
                uint cc = i >> 4, d8 = i & 15u;
                uint pp = p0 + cc;
                float4 v0 = float4(0.0f), v1 = float4(0.0f);
                if (pp < hi) {
                    uint row = h * p.cap + (pp < p.cap ? pp : pp % p.cap);
                    uint gi = d8 >> 3;
                    device const uchar4* vq = (device const uchar4*)(vc + ulong(row) * 128u + d8 * 8u);
                    float vsc = bf16f(vscl[ulong(row) * 2u + gi]), vbi = bf16f(vbia[ulong(row) * 2u + gi]);
                    v0 = float4(vq[0]) * vsc + vbi;
                    v1 = float4(vq[1]) * vsc + vbi;
                }
                threadgroup float4* vd = (threadgroup float4*)(kv + cc * 128u + d8 * 8u);
                vd[0] = v0; vd[1] = v1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            simdgroup_float8x8 pa, pb;
            simdgroup_load(pa, st[sg], 16u);
            simdgroup_load(pb, st[sg] + 8u, 16u);
            if (need_scale) {
                simdgroup_float8x8 dm;
                simdgroup_load(dm, dg[sg], 8u);
                for (uint n = 0u; n < 16u; n++) {
                    simdgroup_float8x8 v0, v1, sc;
                    simdgroup_load(v0, kv + n * 8u, 128u);
                    simdgroup_load(v1, kv + 8u * 128u + n * 8u, 128u);
                    simdgroup_multiply(sc, dm, om[n]);
                    simdgroup_multiply_accumulate(sc, pa, v0, sc);
                    simdgroup_multiply_accumulate(om[n], pb, v1, sc);
                }
            } else {
                for (uint n = 0u; n < 16u; n++) {
                    simdgroup_float8x8 v0, v1;
                    simdgroup_load(v0, kv + n * 8u, 128u);
                    simdgroup_load(v1, kv + 8u * 128u + n * 8u, 128u);
                    simdgroup_multiply_accumulate(om[n], pa, v0, om[n]);
                    simdgroup_multiply_accumulate(om[n], pb, v1, om[n]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) { return; }
    uint rr = lane / 4u, c2 = (lane % 4u) * 2u;
    uint cr = sg * 8u + rr;
    bool out_live = cr < npairs;
    uint ob = out_live ? cr / grp : 0u;
    uint oh = h * grp + (out_live ? cr % grp : 0u);
    device float* o = part + ((ulong(ob) * p.heads + oh) * p.nsplit + s) * 132u;
    for (uint n = 0u; n < 16u; n++) {
        simdgroup_store(om[n], dg[sg], 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (out_live) {
            o[4u + n * 8u + c2] = dg[sg][rr * 8u + c2];
            o[4u + n * 8u + c2 + 1u] = dg[sg][rr * 8u + c2 + 1u];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live && cq == 0u) { o[0] = m; o[1] = l; }
}

kernel void attn_rows(
    device const float* q [[buffer(0)]],
    device const uchar* kc [[buffer(1)]],
    device const uchar* vc [[buffer(2)]],
    device const float* rel [[buffer(3)]],
    device float* part [[buffer(4)]],
    constant AttnP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint3 ntv [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float kv[16 * 128];
    threadgroup float st[8][8 * 16];
    threadgroup float dg[8][64];
    attn_rows_impl<8>(q, kc, vc, rel, part, p, kv, st, dg, g, t, ntv.x, sg, lane);
}

// 4-SG (128-thread, 11 KiB TG) exact-f32 attn_rows for npairs <= 32 (bit-identical to attn_rows).
kernel void attn_rows_sg4(
    device const float* q [[buffer(0)]],
    device const uchar* kc [[buffer(1)]],
    device const uchar* vc [[buffer(2)]],
    device const float* rel [[buffer(3)]],
    device float* part [[buffer(4)]],
    constant AttnP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint3 ntv [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float kv[16 * 128];
    threadgroup float st[4][8 * 16];
    threadgroup float dg[4][64];
    attn_rows_impl<4>(q, kc, vc, rel, part, p, kv, st, dg, g, t, ntv.x, sg, lane);
}

// 2-SG (64-thread, 9.5 KiB TG) exact-f32 attn_rows for npairs <= 16 (bit-identical to attn_rows).
kernel void attn_rows_sg2(
    device const float* q [[buffer(0)]],
    device const uchar* kc [[buffer(1)]],
    device const uchar* vc [[buffer(2)]],
    device const float* rel [[buffer(3)]],
    device float* part [[buffer(4)]],
    constant AttnP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint3 ntv [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float kv[16 * 128];
    threadgroup float st[2][8 * 16];
    threadgroup float dg[2][64];
    attn_rows_impl<2>(q, kc, vc, rel, part, p, kv, st, dg, g, t, ntv.x, sg, lane);
}

// Query-tiled attention for a prefill chunk (FlashAttention on f32
// simdgroup matrices). Threadgroup (split s, KV head h, row tile z) takes
// rows 8 rt z .. 8 rt (z + 1) of every query head of h (rt = 8 / grp
// SIMD-groups a head; SIMD-group g: head h grp + g / rt, rows 8 (g % rt)
// on), stages the K and V of 16 positions at a time once (dequantized to
// f32), and writes attn_split's partials for its rows. Split s takes
// positions [lo + s chunk, lo + (s + 1) chunk) of the tile's span [lo, hi).
// Rows past `rows` read in-bounds scratch rows and are masked whole.
kernel void attn_flash(
    device const float* q [[buffer(0)]],
    device const uchar* kc [[buffer(1)]],
    device const uchar* vc [[buffer(2)]],
    device const float* rel [[buffer(3)]],
    device float* part [[buffer(4)]],
    constant AttnP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint3 ntv [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float kt[16 * 128];
    threadgroup float vt[16 * 128];
    threadgroup float st[8][8 * 16];
    threadgroup float dg[8][64];
    uint nt = ntv.x;
    uint grp = p.heads / p.kvh;
    uint rt = max(1u, 8u / grp);
    uint tr = 8 * rt;
    uint s = g.x, h = g.y, b0 = g.z * tr;
    if (h >= p.kvh || b0 >= p.rows) { return; }
    uint head = h * grp + sg / rt;
    uint r0 = b0 + 8 * (sg % rt);
    uint first = p.pos0 + b0, last = p.pos0 + min(b0 + tr, p.rows) - 1;
    uint lo_t = (p.window > 0 && first + 1 > p.window) ? first + 1 - p.window : 0;
    uint lo = lo_t + s * p.chunk;
    uint hi = min(lo + p.chunk, last + 1);
    simdgroup_float8x8 qm[16];
    simdgroup_float8x8 om[16];
    for (uint k = 0; k < 16; k++) {
        simdgroup_load(qm[k], q + ulong(r0) * p.q_stride + head * 128 + k * 8, p.q_stride);
        om[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    // This lane's row of the 8 x 16 score tile and its four columns.
    uint ri = lane / 4, cq = (lane % 4) * 4;
    uint b = r0 + ri;
    bool live = b < p.rows;
    uint pos = p.pos0 + b;
    uint start = (p.window > 0 && pos + 1 > p.window) ? pos + 1 - p.window : 0;
    float m = -INFINITY, l = 0.0f;
    uint rows_total = p.kvh * p.cap;
    for (uint p0 = lo; p0 < hi; p0 += 16) {
        for (uint i = t; i < 16 * 32; i += nt) {
            uint c = i / 32, d4 = i % 32;
            uint pp = p0 + c;
            float4 kv4 = float4(0.0f), vv4 = float4(0.0f);
            if (pp < hi) {
                uint row = h * p.cap + pp % p.cap;
                uint gi = d4 >> 4;
                if (p.q4 != 0) {
                    device const ushort* kq = (device const ushort*)(kc);
                    device const ushort* vq = (device const ushort*)(vc);
                    device const uint* ksb = (device const uint*)(kc + ulong(rows_total) * 64);
                    device const uint* vsb = (device const uint*)(vc + ulong(rows_total) * 64);
                    uint kw = uint(kq[ulong(row) * 32 + d4]);
                    uint vw = uint(vq[ulong(row) * 32 + d4]);
                    uint ks = ksb[ulong(row) * 2 + gi], vs = vsb[ulong(row) * 2 + gi];
                    float ksc = bf16f(ushort(ks & 0xffffu)), kbi = bf16f(ushort(ks >> 16));
                    float vsc = bf16f(ushort(vs & 0xffffu)), vbi = bf16f(ushort(vs >> 16));
                    kv4 = float4(float(kw & 15u), float((kw >> 4) & 15u), float((kw >> 8) & 15u), float((kw >> 12) & 15u)) * ksc + kbi;
                    vv4 = float4(float(vw & 15u), float((vw >> 4) & 15u), float((vw >> 8) & 15u), float((vw >> 12) & 15u)) * vsc + vbi;
                } else {
                    device const ushort* kscl = (device const ushort*)(kc + ulong(rows_total) * 128);
                    device const ushort* kbia = kscl + ulong(rows_total) * 2;
                    device const ushort* vscl = (device const ushort*)(vc + ulong(rows_total) * 128);
                    device const ushort* vbia = vscl + ulong(rows_total) * 2;
                    uchar4 kq = *((device const uchar4*)(kc + ulong(row) * 128 + d4 * 4));
                    uchar4 vq = *((device const uchar4*)(vc + ulong(row) * 128 + d4 * 4));
                    kv4 = float4(kq) * bf16f(kscl[ulong(row) * 2 + gi]) + bf16f(kbia[ulong(row) * 2 + gi]);
                    vv4 = float4(vq) * bf16f(vscl[ulong(row) * 2 + gi]) + bf16f(vbia[ulong(row) * 2 + gi]);
                }
            }
            for (uint e = 0; e < 4; e++) { kt[c * 128 + d4 * 4 + e] = kv4[e]; vt[c * 128 + d4 * 4 + e] = vv4[e]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = 0; k < 16; k++) {
            simdgroup_float8x8 k0, k1;
            simdgroup_load(k0, kt + k * 8, 128, ulong2(0, 0), true);
            simdgroup_load(k1, kt + 8 * 128 + k * 8, 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qm[k], k0, s0);
            simdgroup_multiply_accumulate(s1, qm[k], k1, s1);
        }
        simdgroup_store(s0, st[sg], 16);
        simdgroup_store(s1, st[sg] + 8, 16);
        for (uint i = lane; i < 64; i += 32) { dg[sg][i] = 0.0f; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float sv[4];
        float mx = -INFINITY;
        for (uint c = 0; c < 4; c++) {
            uint pp = p0 + cq + c;
            float v = -INFINITY;
            if (live && pp >= start && pp <= pos && pp < hi) {
                uint dist = pos - pp;
                float bias = dist < p.range ? rel[(ulong(b) * p.heads + head) * p.range + dist] : 0.0f;
                v = p.scale * st[sg][ri * 16 + cq + c] + bias;
            }
            sv[c] = v;
            mx = max(mx, v);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1u));
        mx = max(mx, simd_shuffle_xor(mx, 2u));
        float mn = max(m, mx);
        float corr = mn == -INFINITY ? 1.0f : precise::exp(m - mn);
        float ps = 0.0f;
        for (uint c = 0; c < 4; c++) {
            float e = sv[c] == -INFINITY ? 0.0f : precise::exp(sv[c] - mn);
            st[sg][ri * 16 + cq + c] = e;
            ps += e;
        }
        ps += simd_shuffle_xor(ps, 1u);
        ps += simd_shuffle_xor(ps, 2u);
        l = l * corr + ps;
        m = mn;
        if (cq == 0) { dg[sg][ri * 9] = corr; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 dm, pa, pb;
        simdgroup_load(dm, dg[sg], 8);
        simdgroup_load(pa, st[sg], 16);
        simdgroup_load(pb, st[sg] + 8, 16);
        for (uint n = 0; n < 16; n++) {
            simdgroup_float8x8 v0, v1, sc;
            simdgroup_load(v0, vt + n * 8, 128);
            simdgroup_load(v1, vt + 8 * 128 + n * 8, 128);
            simdgroup_multiply(sc, dm, om[n]);
            simdgroup_multiply_accumulate(sc, pa, v0, sc);
            simdgroup_multiply_accumulate(om[n], pb, v1, sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint rr = lane / 4, cc = (lane % 4) * 2;
    uint bb = r0 + rr;
    device float* o = part + ((ulong(bb) * p.heads + head) * p.nsplit + s) * 132;
    for (uint n = 0; n < 16; n++) {
        simdgroup_store(om[n], dg[sg], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (bb < p.rows) {
            o[4 + n * 8 + cc] = dg[sg][rr * 8 + cc];
            o[4 + n * 8 + cc + 1] = dg[sg][rr * 8 + cc + 1];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live && cq == 0) { o[0] = m; o[1] = l; }
}

struct CombineP { uint heads; uint rows; uint nsplit; uint sink_stride; uint sink_col; uint gate_stride; uint gate_col; };

// Grid (heads, rows), 128 threads: merge the splits with the sink (one
// more logit, no value), then gated = sigmoid(gate) * attended.
kernel void attn_combine_gate(
    device const float* part [[buffer(0)]],
    device const float* sinkv [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant CombineP& p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]])
{
    uint h = g.x, b = g.y;
    if (h >= p.heads || b >= p.rows) { return; }
    device const float* base = part + (ulong(b) * p.heads + h) * p.nsplit * 132;
    float sink = sinkv[ulong(b) * p.sink_stride + p.sink_col + h];
    float mx = sink;
    for (uint s = 0; s < p.nsplit; s++) { mx = max(mx, base[s * 132]); }
    float den = precise::exp(sink - mx);
    float a = 0.0f;
    for (uint s = 0; s < p.nsplit; s++) {
        float ms = base[s * 132];
        if (ms != -INFINITY) {
            float f = precise::exp(ms - mx);
            den += base[s * 132 + 1] * f;
            a += base[s * 132 + 4 + d] * f;
        }
    }
    float att = a / den;
    float gt = gate[ulong(b) * p.gate_stride + p.gate_col + h * 128 + d];
    out[ulong(b) * p.heads * 128 + h * 128 + d] = sigm(gt) * att;
}

// ---- the attention output's convolution and the residual ----

struct ConvResP { uint hidden; uint rows; uint n_conv; uint block_start; uint ext_rows; };

// Grid (ceil(hidden / 256), row_tiles): each threadgroup covers a contiguous
// slice of rows (all rows when ngrid.y == 1). Bit-exact across any row_tiles.
kernel void conv_residual(
    device const float* o [[buffer(0)]],
    device const float* conv [[buffer(1)]],
    device const float* state [[buffer(2)]],
    device float* ext [[buffer(3)]],
    device const float* partial [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant ConvResP& p [[buffer(6)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint2 ngrid [[threadgroups_per_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint2 ntv [[threads_per_threadgroup]])
{
    uint c = g.x * ntv.x + t;
    if (c >= p.hidden) { return; }
    uint ch = p.hidden;
    uint tail = p.n_conv - 1;
    uint per = (p.rows + ngrid.y - 1u) / ngrid.y;
    uint b_lo = g.y * per;
    uint b_hi = min(b_lo + per, p.rows);
    if (b_lo >= b_hi) { return; }
    if (g.y == 0u) {
        for (uint j = 0; j < tail; j++) { ext[j * ch + c] = state[j * ch + c]; }
    }
    float hist[8];
    for (uint j = 0; j < tail; j++) {
        uint idx = b_lo + j;
        hist[j] = idx < tail ? state[idx * ch + c] : o[ulong(idx - tail) * ch + c];
    }
    float wt[8];
    for (uint j = 0; j < p.n_conv; j++) { wt[j] = conv[j * ch + c]; }
    float denom = precise::sqrt(float(p.n_conv + 1u));
    for (uint b = b_lo; b < b_hi; b++) {
        float xv = o[ulong(b) * ch + c];
        float sum = 0.0f;
        for (uint tt = 0; tt < p.n_conv; tt++) {
            float lagged = tt < tail ? hist[tt] : xv;
            sum += lagged * wt[tt];
        }
        float y = (sum + xv) / denom;
        for (uint j = 0; j + 1 < tail; j++) { hist[j] = hist[j + 1]; }
        if (tail > 0) { hist[tail - 1] = xv; }
        ext[(tail + b) * ch + c] = xv;
        out[ulong(b) * ch + c] = p.block_start != 0 ? y : partial[ulong(b) * ch + c] + y;
    }
}

// ---- the router ----

struct RouterP { uint experts; uint rows; uint top_k; float scale; };

// Grid (rows), threads >= experts (at most 256): selection sigmoid + bias
// (NaN lowest), the top_k highest (ties to the lower index) in order, the
// weights sigmoid / sum(chosen sigmoids) (floored at 1e-20) times scale.
kernel void router_topk(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* idx [[buffer(2)]],
    device float* wts [[buffer(3)]],
    constant RouterP& p [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float sv[32];
    threadgroup uint si[32];
    threadgroup float chosen_sig[64];
    threadgroup uint chosen_idx[64];
    if (b >= p.rows) { return; }
    float sig = 0.0f, sel = -INFINITY;
    if (t < p.experts) {
        sig = sigm(logits[ulong(b) * p.experts + t]);
        sel = sig + bias[t];
        if (isnan(sel)) { sel = -INFINITY; }
    }
    bool taken = t >= p.experts;
    for (uint k = 0; k < p.top_k; k++) {
        float v = taken ? -INFINITY : sel;
        uint i = taken ? 0xffffffffu : t;
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            uint oi = simd_shuffle_down(i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) { sv[sg] = v; si[sg] = i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float bv = sv[0]; uint bi = si[0];
            for (uint s = 1; s < nsg; s++) {
                if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; }
            }
            chosen_idx[k] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint win = chosen_idx[k];
        if (t == win) { taken = true; chosen_sig[k] = sig; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) {
        float sum = 0.0f;
        for (uint k = 0; k < p.top_k; k++) { sum += chosen_sig[k]; }
        sum = max(sum, 1e-20f);
        for (uint k = 0; k < p.top_k; k++) {
            idx[ulong(b) * p.top_k + k] = chosen_idx[k];
            wts[ulong(b) * p.top_k + k] = chosen_sig[k] / sum * p.scale;
        }
    }
}

// ---- grouping the routes by expert ----

struct BucketP { uint pairs; uint experts; };

// One threadgroup: for every (row, route) pair its expert's segment; out:
// order[pairs] (pairs sorted by expert), seg[3 * slot] = (expert, start,
// count) for slots 0..active, active at seg[3 * experts].
kernel void moe_bucket(
    device const uint* idx [[buffer(0)]],
    device uint* order [[buffer(1)]],
    device uint* seg [[buffer(2)]],
    device uint* rank [[buffer(3)]],
    constant BucketP& p [[buffer(4)]],
    uint t [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    threadgroup atomic_uint counts[256];
    threadgroup uint starts[256];
    for (uint e = t; e < 256; e += nt) { atomic_store_explicit(&counts[e], 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < p.pairs; i += nt) {
        uint e = min(idx[i], p.experts - 1);
        rank[i] = atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        uint run = 0, slot = 0;
        for (uint e = 0; e < p.experts; e++) {
            uint n = atomic_load_explicit(&counts[e], memory_order_relaxed);
            starts[e] = run;
            if (n > 0) {
                seg[slot * 3 + 0] = e; seg[slot * 3 + 1] = run; seg[slot * 3 + 2] = n;
                slot++;
            }
            run += n;
        }
        seg[p.experts * 3] = slot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < p.pairs; i += nt) {
        uint e = min(idx[i], p.experts - 1);
        order[starts[e] + rank[i]] = i;
    }
}

// ---- the routed experts over q3_g128 / q2_g128 banks ----
//
// A bank in three planes (repacked at load from the checkpoint's groups):
// L, each group's eight words of low two bits (weight w at word w / 16, bits
// 2 (w % 16)); H, a q3 group's four words of third bits (weight w at word
// w / 32, bit w % 32); S, each group's scale word (bf16 scale low, bf16 bias
// high). Lane l of a SIMD-group takes half-groups (64 weights: one uint4 of
// L, one uint2 of H) of its rows in turn.

struct MoeP {
    uint rows; uint k; uint h_off; uint s_off; uint q3; uint top_k; uint experts;
    uint x_stride; uint per_route; uint out_stride; float gate_cap; float up_cap;
};

// Constant-shift 16-weight Q3/Q2 unpack (unpacked once per bank row, shared across all NR routes).
inline void unpack16_q3(uint l, uint h, thread float4& v0, thread float4& v1, thread float4& v2, thread float4& v3) {
    v0 = float4(
        float((l & 3u) | ((h & 1u) << 2)),
        float(((l >> 2) & 3u) | ((h & 2u) << 1)),
        float(((l >> 4) & 3u) | (h & 4u)),
        float(((l >> 6) & 3u) | ((h & 8u) >> 1)));
    l >>= 8; h >>= 4;
    v1 = float4(
        float((l & 3u) | ((h & 1u) << 2)),
        float(((l >> 2) & 3u) | ((h & 2u) << 1)),
        float(((l >> 4) & 3u) | (h & 4u)),
        float(((l >> 6) & 3u) | ((h & 8u) >> 1)));
    l >>= 8; h >>= 4;
    v2 = float4(
        float((l & 3u) | ((h & 1u) << 2)),
        float(((l >> 2) & 3u) | ((h & 2u) << 1)),
        float(((l >> 4) & 3u) | (h & 4u)),
        float(((l >> 6) & 3u) | ((h & 8u) >> 1)));
    l >>= 8; h >>= 4;
    v3 = float4(
        float((l & 3u) | ((h & 1u) << 2)),
        float(((l >> 2) & 3u) | ((h & 2u) << 1)),
        float(((l >> 4) & 3u) | (h & 4u)),
        float(((l >> 6) & 3u) | ((h & 8u) >> 1)));
}

// 4-lane core for 2 bank rows (gate+up) sharing ONE x & sx across NR routes:
// uint2 64-bit L + uint 32-bit H loads, 2x fewer scale loads, zero barriers,
// tree-associative sx = (s0+s1)+(s2+s3) so moe_w13 (TG-staged split-GU) and
// moe_w13_r2 match bit-for-bit.
template <uint NR>
inline void moe_q4_2row_core(
    device const uint* bank, constant MoeP& p, ulong ra, ulong rb,
    device const float* xr0, device const float* xr1,
    device const float* xr2, device const float* xr3,
    uint fl,
    thread float (&oa)[NR], thread float (&ob)[NR])
{
    uint groups = p.k / 128u;
    bool q3 = p.q3 != 0u;
    device const uint2* l2p = (device const uint2*)bank;
    device const uint* hp = bank + p.h_off;
    device const uint* sp = bank + p.s_off;
    #pragma unroll
    for (uint j = 0u; j < NR; j++) { oa[j] = 0.0f; ob[j] = 0.0f; }
    for (uint gg = 0u; gg < groups; gg++) {
        ulong ga = ra * groups + gg, gb = rb * groups + gg;
        uint2 la = l2p[ga * 4u + fl], lb = l2p[gb * 4u + fl];
        uint ha = q3 ? hp[ga * 4u + fl] : 0u;
        uint hb = q3 ? hp[gb * 4u + fl] : 0u;
        uint swa = sp[ga], swb = sp[gb];
        float sca = bf16f(ushort(swa & 0xffffu)), bia = bf16f(ushort(swa >> 16));
        float scb = bf16f(ushort(swb & 0xffffu)), bib = bf16f(ushort(swb >> 16));
        #pragma unroll
        for (uint h = 0u; h < 2u; h++) {
            uint kk = gg * 128u + fl * 32u + h * 16u;
            float4 va0, va1, va2, va3, vb0, vb1, vb2, vb3;
            unpack16_q3(h == 0u ? la.x : la.y, h == 0u ? ha : (ha >> 16), va0, va1, va2, va3);
            unpack16_q3(h == 0u ? lb.x : lb.y, h == 0u ? hb : (hb >> 16), vb0, vb1, vb2, vb3);
            #define MOE_Q4_RT(j, xr) { \
                device const float4* xv = (device const float4*)((xr) + kk); \
                float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3]; \
                float s0 = (x0.x + x0.y) + (x0.z + x0.w); \
                float s1 = (x1.x + x1.y) + (x1.z + x1.w); \
                float s2 = (x2.x + x2.y) + (x2.z + x2.w); \
                float s3 = (x3.x + x3.y) + (x3.z + x3.w); \
                float sx = (s0 + s1) + (s2 + s3); \
                oa[(j)] += sca * ((dot(va0, x0) + dot(va1, x1)) + (dot(va2, x2) + dot(va3, x3))) + bia * sx; \
                ob[(j)] += scb * ((dot(vb0, x0) + dot(vb1, x1)) + (dot(vb2, x2) + dot(vb3, x3))) + bib * sx; \
            }
            MOE_Q4_RT(0, xr0)
            if (NR > 1u) { MOE_Q4_RT(1, xr1) }
            if (NR > 2u) { MOE_Q4_RT(2, xr2) }
            if (NR > 3u) { MOE_Q4_RT(3, xr3) }
            #undef MOE_Q4_RT
        }
    }
}

// 4-lane single-row core shared by moe_w13 (multi-route fallback) and moe_w2:
// uint2 64-bit L + uint 32-bit H loads, tree-associative sx = (s0+s1)+(s2+s3)
// so TG-staged single-route and direct multi-route paths match bit-for-bit.
template <uint NR>
inline void moe_q4_1row_core(
    device const uint* bank, constant MoeP& p, ulong ra,
    device const float* xr0, device const float* xr1,
    device const float* xr2, device const float* xr3,
    uint fl, thread float (&oa)[NR])
{
    uint groups = p.k / 128u;
    bool q3 = p.q3 != 0u;
    device const uint2* l2p = (device const uint2*)bank;
    device const uint* hp = bank + p.h_off;
    device const uint* sp = bank + p.s_off;
    #pragma unroll
    for (uint j = 0u; j < NR; j++) { oa[j] = 0.0f; }
    for (uint gg = 0u; gg < groups; gg++) {
        ulong ga = ra * groups + gg;
        uint2 la = l2p[ga * 4u + fl];
        uint ha = q3 ? hp[ga * 4u + fl] : 0u;
        uint swa = sp[ga];
        float sca = bf16f(ushort(swa & 0xffffu)), bia = bf16f(ushort(swa >> 16));
        #pragma unroll
        for (uint h = 0u; h < 2u; h++) {
            uint kk = gg * 128u + fl * 32u + h * 16u;
            float4 va0, va1, va2, va3;
            unpack16_q3(h == 0u ? la.x : la.y, h == 0u ? ha : (ha >> 16), va0, va1, va2, va3);
            #define MOE_Q4_1R_RT(j, xr) { \
                device const float4* xv = (device const float4*)((xr) + kk); \
                float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3]; \
                float s0 = (x0.x + x0.y) + (x0.z + x0.w); \
                float s1 = (x1.x + x1.y) + (x1.z + x1.w); \
                float s2 = (x2.x + x2.y) + (x2.z + x2.w); \
                float s3 = (x3.x + x3.y) + (x3.z + x3.w); \
                float sx = (s0 + s1) + (s2 + s3); \
                oa[(j)] += sca * ((dot(va0, x0) + dot(va1, x1)) + (dot(va2, x2) + dot(va3, x3))) + bia * sx; \
            }
            MOE_Q4_1R_RT(0, xr0)
            if (NR > 1u) { MOE_Q4_1R_RT(1, xr1) }
            if (NR > 2u) { MOE_Q4_1R_RT(2, xr2) }
            if (NR > 3u) { MOE_Q4_1R_RT(3, xr3) }
            #undef MOE_Q4_1R_RT
        }
    }
}

// w13 with the SiTU activation (rows == 1 decode): split gate/up 4-lane
// (lanes 0..3 compute gate row r, lanes 4..7 compute up row rows + r, combined
// via simd_shuffle_xor(4u)) = 32 rows/TG (256 threads -> 2x TGs vs 64r).
// Single-route k <= 2304 stages the full input + 16-sums in 9.56 KiB TG behind
// ONE barrier. Bit-identical to moe_w13_r2. Grid (ceil(rows / 32), experts), block 256.
kernel void moe_w13(
    device const uint* bank [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const uint* order [[buffer(2)]],
    device const uint* seg [[buffer(3)]],
    device float* act [[buffer(4)]],
    constant MoeP& p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 xs[576];
    threadgroup float sxs[144];
    uint slot = g.y;
    if (slot >= seg[p.experts * 3u]) { return; }
    uint qsg = (sg << 2) | (lane >> 3);
    uint is_up = (lane >> 2) & 1u;
    uint fl = lane & 3u;
    uint r = g.x * 32u + qsg;
    bool vr = r < p.rows;
    uint e = seg[slot * 3u], start = seg[slot * 3u + 1u], count = seg[slot * 3u + 2u];
    ulong rr = ulong(e) * 2u * p.rows + (vr ? r : 0u) + ulong(is_up) * p.rows;
    if (count == 1u && p.k <= 2304u) {
        uint pr0 = order[start];
        device const float* xr0 = x + ulong(p.per_route != 0u ? pr0 : pr0 / p.top_k) * p.x_stride;
        uint tid = (sg << 5) | lane;
        uint n4 = p.k >> 2;
        for (uint i = tid; i < n4; i += 256u) {
            float4 xv = *((device const float4*)(xr0 + i * 4u));
            xs[i] = xv;
            float s4 = (xv.x + xv.y) + (xv.z + xv.w);
            s4 += simd_shuffle_xor(s4, 1u);
            s4 += simd_shuffle_xor(s4, 2u);
            if ((lane & 3u) == 0u) { sxs[i >> 2] = s4; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (vr) {
            uint groups = p.k / 128u;
            bool q3 = p.q3 != 0u;
            device const uint2* l2p = (device const uint2*)bank;
            device const uint* hp = bank + p.h_off;
            device const uint* sp = bank + p.s_off;
            float acc = 0.0f;
            for (uint gg = 0u; gg < groups; gg++) {
                ulong gi = rr * groups + gg;
                uint2 lv = l2p[gi * 4u + fl];
                uint hv = q3 ? hp[gi * 4u + fl] : 0u;
                uint sw = sp[gi];
                float sc = bf16f(ushort(sw & 0xffffu)), bi = bf16f(ushort(sw >> 16));
                #pragma unroll
                for (uint h = 0u; h < 2u; h++) {
                    uint si = gg * 8u + fl * 2u + h;
                    uint b4 = si << 2;
                    float4 x0 = xs[b4], x1 = xs[b4 + 1u], x2 = xs[b4 + 2u], x3 = xs[b4 + 3u];
                    float sx = sxs[si];
                    float4 v0, v1, v2, v3;
                    unpack16_q3(h == 0u ? lv.x : lv.y, h == 0u ? hv : (hv >> 16), v0, v1, v2, v3);
                    acc += sc * ((dot(v0, x0) + dot(v1, x1)) + (dot(v2, x2) + dot(v3, x3))) + bi * sx;
                }
            }
            float my_s = sum4(acc);
            float other_s = simd_shuffle_xor(my_s, 4u);
            if ((lane & 7u) == 0u) {
                act[ulong(pr0) * p.out_stride + r] = softcap(my_s, p.gate_cap) * sigm(my_s) * softcap(other_s, p.up_cap);
            }
        }
        return;
    }
    if ((p.x_stride & 3u) == 0u && (p.k & 127u) == 0u && p.k >= 128u) {
        uint tid = (sg << 5) | lane;
        uint groups = p.k / 128u;
        bool q3 = p.q3 != 0u;
        device const uint2* l2p = (device const uint2*)bank;
        device const uint* hp = bank + p.h_off;
        device const uint* sp = bank + p.s_off;
        for (uint c0 = 0u; c0 < count; c0 += 4u) {
            uint nr = min(4u, count - c0);
            uint prs[4];
            prs[0] = order[start + c0];
            prs[1] = nr > 1u ? order[start + c0 + 1u] : prs[0];
            prs[2] = nr > 2u ? order[start + c0 + 2u] : prs[0];
            prs[3] = nr > 3u ? order[start + c0 + 3u] : prs[0];
            device const float* xrs[4] = {
                x + ulong(p.per_route != 0u ? prs[0] : prs[0] / p.top_k) * p.x_stride,
                x + ulong(p.per_route != 0u ? prs[1] : prs[1] / p.top_k) * p.x_stride,
                x + ulong(p.per_route != 0u ? prs[2] : prs[2] / p.top_k) * p.x_stride,
                x + ulong(p.per_route != 0u ? prs[3] : prs[3] / p.top_k) * p.x_stride,
            };
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            uint gstep = (nr == 2u) ? 9u : ((nr == 3u) ? 6u : 4u);
            uint rstride4 = gstep * 32u;
            uint sstride = gstep * 8u;
            for (uint g0 = 0u; g0 < groups; g0 += gstep) {
                uint ng = min(gstep, groups - g0);
                uint n4 = ng * 32u;
                for (uint j = 0u; j < nr; j++) {
                    device const float* xrj = xrs[j] + g0 * 128u;
                    for (uint off = tid; off < n4; off += 256u) {
                        float4 xv = *((device const float4*)(xrj + off * 4u));
                        xs[j * rstride4 + off] = xv;
                        float s4 = (xv.x + xv.y) + (xv.z + xv.w);
                        s4 += simd_shuffle_xor(s4, 1u);
                        s4 += simd_shuffle_xor(s4, 2u);
                        if ((lane & 3u) == 0u) { sxs[j * sstride + (off >> 2)] = s4; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (vr) {
                    for (uint dg = 0u; dg < ng; dg++) {
                        uint gg = g0 + dg;
                        ulong gi = rr * groups + gg;
                        uint2 lv = l2p[gi * 4u + fl];
                        uint hv = q3 ? hp[gi * 4u + fl] : 0u;
                        uint sw = sp[gi];
                        float sc = bf16f(ushort(sw & 0xffffu)), bi = bf16f(ushort(sw >> 16));
                        #pragma unroll
                        for (uint h = 0u; h < 2u; h++) {
                            uint si = dg * 8u + fl * 2u + h;
                            uint b4 = si << 2;
                            float4 v0, v1, v2, v3;
                            unpack16_q3(h == 0u ? lv.x : lv.y, h == 0u ? hv : (hv >> 16), v0, v1, v2, v3);
                            #define W13_TG_RT(j, acc_) { \
                                float4 x0 = xs[(j) * rstride4 + b4], x1 = xs[(j) * rstride4 + b4 + 1u]; \
                                float4 x2 = xs[(j) * rstride4 + b4 + 2u], x3 = xs[(j) * rstride4 + b4 + 3u]; \
                                float sx = sxs[(j) * sstride + si]; \
                                (acc_) += sc * ((dot(v0, x0) + dot(v1, x1)) + (dot(v2, x2) + dot(v3, x3))) + bi * sx; \
                            }
                            if (nr == 2u) { W13_TG_RT(0u, o0) W13_TG_RT(1u, o1) }
                            else if (nr == 3u) { W13_TG_RT(0u, o0) W13_TG_RT(1u, o1) W13_TG_RT(2u, o2) }
                            else if (nr == 4u) { W13_TG_RT(0u, o0) W13_TG_RT(1u, o1) W13_TG_RT(2u, o2) W13_TG_RT(3u, o3) }
                            else { W13_TG_RT(0u, o0) }
                            #undef W13_TG_RT
                        }
                    }
                }
                if (g0 + gstep < groups || c0 + 4u < count) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (vr) {
                #define W13_TG_EMIT(j, acc_) { \
                    float my_s = sum4(acc_); \
                    float other_s = simd_shuffle_xor(my_s, 4u); \
                    if ((lane & 7u) == 0u) { \
                        act[ulong(prs[(j)]) * p.out_stride + r] = softcap(my_s, p.gate_cap) * sigm(my_s) * softcap(other_s, p.up_cap); \
                    } \
                }
                W13_TG_EMIT(0u, o0)
                if (nr > 1u) { W13_TG_EMIT(1u, o1) }
                if (nr > 2u) { W13_TG_EMIT(2u, o2) }
                if (nr > 3u) { W13_TG_EMIT(3u, o3) }
                #undef W13_TG_EMIT
            }
        }
        return;
    }
    if (!vr) { return; }
    #define W13_SPLIT_EMIT(NR_C) { \
        float oa[NR_C]; \
        moe_q4_1row_core<NR_C>(bank, p, rr, xr0, xr1, xr2, xr3, fl, oa); \
        for (uint j = 0u; j < NR_C; j++) { \
            float my_s = sum4(oa[j]); \
            float other_s = simd_shuffle_xor(my_s, 4u); \
            if ((lane & 7u) == 0u) { \
                act[ulong(prs[j]) * p.out_stride + r] = softcap(my_s, p.gate_cap) * sigm(my_s) * softcap(other_s, p.up_cap); \
            } \
        } \
    }
    for (uint c0 = 0u; c0 < count; c0 += 4u) {
        uint nr = min(4u, count - c0);
        uint prs[4];
        prs[0] = order[start + c0];
        prs[1] = nr > 1u ? order[start + c0 + 1u] : prs[0];
        prs[2] = nr > 2u ? order[start + c0 + 2u] : prs[0];
        prs[3] = nr > 3u ? order[start + c0 + 3u] : prs[0];
        device const float* xr0 = x + ulong(p.per_route != 0u ? prs[0] : prs[0] / p.top_k) * p.x_stride;
        device const float* xr1 = x + ulong(p.per_route != 0u ? prs[1] : prs[1] / p.top_k) * p.x_stride;
        device const float* xr2 = x + ulong(p.per_route != 0u ? prs[2] : prs[2] / p.top_k) * p.x_stride;
        device const float* xr3 = x + ulong(p.per_route != 0u ? prs[3] : prs[3] / p.top_k) * p.x_stride;
        if (nr == 1u) { W13_SPLIT_EMIT(1) }
        else if (nr == 2u) { W13_SPLIT_EMIT(2) }
        else if (nr == 3u) { W13_SPLIT_EMIT(3) }
        else { W13_SPLIT_EMIT(4) }
    }
    #undef W13_SPLIT_EMIT
}

// w13 verified-block path (rows >= 2): 4-lane per (gate, up), 64 rows/TG,
// bit-identical to moe_w13. Grid (ceil(rows / 64), experts), block 256.
kernel void moe_w13_r2(
    device const uint* bank [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const uint* order [[buffer(2)]],
    device const uint* seg [[buffer(3)]],
    device float* act [[buffer(4)]],
    constant MoeP& p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint slot = g.y;
    if (slot >= seg[p.experts * 3u]) { return; }
    uint fsg = (sg << 3) | (lane >> 2);
    uint fl = lane & 3u;
    uint r = g.x * 64u + fsg;
    if (r >= p.rows) { return; }
    uint e = seg[slot * 3u], start = seg[slot * 3u + 1u], count = seg[slot * 3u + 2u];
    ulong ra = ulong(e) * 2u * p.rows + r;
    ulong rb = ra + p.rows;
    #define W13_Q4_EMIT(NR_C) { \
        float og[NR_C], ou[NR_C]; \
        moe_q4_2row_core<NR_C>(bank, p, ra, rb, xr0, xr1, xr2, xr3, fl, og, ou); \
        for (uint j = 0u; j < NR_C; j++) { \
            float gs = sum4(og[j]), us = sum4(ou[j]); \
            if (fl == 0u) { \
                act[ulong(prs[j]) * p.out_stride + r] = softcap(gs, p.gate_cap) * sigm(gs) * softcap(us, p.up_cap); \
            } \
        } \
    }
    for (uint c0 = 0u; c0 < count; c0 += 4u) {
        uint nr = min(4u, count - c0);
        uint prs[4];
        prs[0] = order[start + c0];
        prs[1] = nr > 1u ? order[start + c0 + 1u] : prs[0];
        prs[2] = nr > 2u ? order[start + c0 + 2u] : prs[0];
        prs[3] = nr > 3u ? order[start + c0 + 3u] : prs[0];
        device const float* xr0 = x + ulong(p.per_route != 0u ? prs[0] : prs[0] / p.top_k) * p.x_stride;
        device const float* xr1 = x + ulong(p.per_route != 0u ? prs[1] : prs[1] / p.top_k) * p.x_stride;
        device const float* xr2 = x + ulong(p.per_route != 0u ? prs[2] : prs[2] / p.top_k) * p.x_stride;
        device const float* xr3 = x + ulong(p.per_route != 0u ? prs[3] : prs[3] / p.top_k) * p.x_stride;
        if (nr == 1u) { W13_Q4_EMIT(1) }
        else if (nr == 2u) { W13_Q4_EMIT(2) }
        else if (nr == 3u) { W13_Q4_EMIT(3) }
        else { W13_Q4_EMIT(4) }
    }
    #undef W13_Q4_EMIT
}

// w2: y[pair][r] = W2[e][r] . act[pair], 4-lane per output row = 64 rows/TG (256 threads).
// When k <= 1152 and x_stride % 4 == 0, stages up to 2 full activation vectors + 16-sums
// in 9.56 KiB TG memory behind ONE barrier per 2-route chunk (bit-identical to moe_w2_r2).
// Grid (ceil(rows / 64), experts), block 256.
kernel void moe_w2(
    device const uint* bank [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const uint* order [[buffer(2)]],
    device const uint* seg [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant MoeP& p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 xs[288];
    threadgroup float sxs[72];
    uint slot = g.y;
    if (slot >= seg[p.experts * 3u]) { return; }
    uint fsg = (sg << 3) | (lane >> 2);
    uint fl = lane & 3u;
    uint r = g.x * 64u + fsg;
    bool vr = r < p.rows;
    uint e = seg[slot * 3u], start = seg[slot * 3u + 1u], count = seg[slot * 3u + 2u];
    ulong ra = ulong(e) * p.rows + (vr ? r : 0u);
    if (count == 1u && p.k <= 1152u) {
        uint pr0 = order[start];
        device const float* xr0 = x + ulong(p.per_route != 0u ? pr0 : pr0 / p.top_k) * p.x_stride;
        uint tid = (sg << 5) | lane;
        uint n4 = p.k >> 2;
        for (uint i = tid; i < n4; i += 256u) {
            float4 xv = *((device const float4*)(xr0 + i * 4u));
            xs[i] = xv;
            float s4 = (xv.x + xv.y) + (xv.z + xv.w);
            s4 += simd_shuffle_xor(s4, 1u);
            s4 += simd_shuffle_xor(s4, 2u);
            if ((lane & 3u) == 0u) { sxs[i >> 2] = s4; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (vr) {
            uint groups = p.k / 128u;
            bool q3 = p.q3 != 0u;
            device const uint2* l2p = (device const uint2*)bank;
            device const uint* hp = bank + p.h_off;
            device const uint* sp = bank + p.s_off;
            float oa = 0.0f;
            for (uint gg = 0u; gg < groups; gg++) {
                ulong ga = ra * groups + gg;
                uint2 la = l2p[ga * 4u + fl];
                uint ha = q3 ? hp[ga * 4u + fl] : 0u;
                uint swa = sp[ga];
                float sca = bf16f(ushort(swa & 0xffffu)), bia = bf16f(ushort(swa >> 16));
                #pragma unroll
                for (uint h = 0u; h < 2u; h++) {
                    uint si = gg * 8u + fl * 2u + h;
                    uint b4 = si << 2;
                    float4 x0 = xs[b4], x1 = xs[b4 + 1u], x2 = xs[b4 + 2u], x3 = xs[b4 + 3u];
                    float sx = sxs[si];
                    float4 v0, v1, v2, v3;
                    unpack16_q3(h == 0u ? la.x : la.y, h == 0u ? ha : (ha >> 16), v0, v1, v2, v3);
                    oa += sca * ((dot(v0, x0) + dot(v1, x1)) + (dot(v2, x2) + dot(v3, x3))) + bia * sx;
                }
            }
            float va = sum4(oa);
            if (fl == 0u) { y[ulong(pr0) * p.out_stride + r] = va; }
        }
        return;
    }
    if (!vr) { return; }
    #define W2_Q4_1R_EMIT(NR_C) { \
        float oa[NR_C]; \
        moe_q4_1row_core<NR_C>(bank, p, ra, xr0, xr1, xr2, xr3, fl, oa); \
        for (uint j = 0u; j < NR_C; j++) { \
            float va = sum4(oa[j]); \
            if (fl == 0u) { y[ulong(prs[j]) * p.out_stride + r] = va; } \
        } \
    }
    for (uint c0 = 0u; c0 < count; c0 += 4u) {
        uint nr = min(4u, count - c0);
        uint prs[4];
        prs[0] = order[start + c0];
        prs[1] = nr > 1u ? order[start + c0 + 1u] : prs[0];
        prs[2] = nr > 2u ? order[start + c0 + 2u] : prs[0];
        prs[3] = nr > 3u ? order[start + c0 + 3u] : prs[0];
        device const float* xr0 = x + ulong(p.per_route != 0u ? prs[0] : prs[0] / p.top_k) * p.x_stride;
        device const float* xr1 = x + ulong(p.per_route != 0u ? prs[1] : prs[1] / p.top_k) * p.x_stride;
        device const float* xr2 = x + ulong(p.per_route != 0u ? prs[2] : prs[2] / p.top_k) * p.x_stride;
        device const float* xr3 = x + ulong(p.per_route != 0u ? prs[3] : prs[3] / p.top_k) * p.x_stride;
        if (nr == 1u) { W2_Q4_1R_EMIT(1) }
        else if (nr == 2u) { W2_Q4_1R_EMIT(2) }
        else if (nr == 3u) { W2_Q4_1R_EMIT(3) }
        else { W2_Q4_1R_EMIT(4) }
    }
    #undef W2_Q4_1R_EMIT
}

// w2 verified-block path (rows >= 2): 2 output rows per 4-lane quad = 128 rows/TG (256 threads).
// When k <= 1152 and x_stride % 4 == 0, stages up to 4 full activation vectors + 16-sums in
// 18.4 KiB TG memory behind ONE barrier per 4-route chunk (bit-identical to moe_w2).
// Grid (ceil(rows / 128), experts), block 256.
kernel void moe_w2_r2(
    device const uint* bank [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const uint* order [[buffer(2)]],
    device const uint* seg [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant MoeP& p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 xs[4][288];
    threadgroup float sxs[4][72];
    uint slot = g.y;
    if (slot >= seg[p.experts * 3u]) { return; }
    uint fsg = (sg << 3) | (lane >> 2);
    uint fl = lane & 3u;
    uint ra = g.x * 128u + fsg * 2u;
    uint rb = ra + 1u;
    bool va = ra < p.rows;
    bool vb = rb < p.rows;
    uint e = seg[slot * 3u], start = seg[slot * 3u + 1u], count = seg[slot * 3u + 2u];
    ulong r0 = ulong(e) * p.rows + (va ? ra : 0u);
    ulong r1 = ulong(e) * p.rows + (vb ? rb : (va ? ra : 0u));
    if (p.k <= 1152u && (p.x_stride & 3u) == 0u && (p.k & 127u) == 0u && p.k >= 128u) {
        uint tid = (sg << 5) | lane;
        uint n4 = p.k >> 2;
        uint groups = p.k / 128u;
        bool q3 = p.q3 != 0u;
        device const uint2* l2p = (device const uint2*)bank;
        device const uint* hp = bank + p.h_off;
        device const uint* sp = bank + p.s_off;
        for (uint c0 = 0u; c0 < count; c0 += 4u) {
            uint nr = min(4u, count - c0);
            uint prs[4];
            prs[0] = order[start + c0];
            prs[1] = nr > 1u ? order[start + c0 + 1u] : prs[0];
            prs[2] = nr > 2u ? order[start + c0 + 2u] : prs[0];
            prs[3] = nr > 3u ? order[start + c0 + 3u] : prs[0];
            for (uint j = 0u; j < nr; j++) {
                device const float* xrj = x + ulong(p.per_route != 0u ? prs[j] : prs[j] / p.top_k) * p.x_stride;
                for (uint i = tid; i < n4; i += 256u) {
                    float4 xv = *((device const float4*)(xrj + i * 4u));
                    xs[j][i] = xv;
                    float s4 = (xv.x + xv.y) + (xv.z + xv.w);
                    s4 += simd_shuffle_xor(s4, 1u);
                    s4 += simd_shuffle_xor(s4, 2u);
                    if ((lane & 3u) == 0u) { sxs[j][i >> 2] = s4; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (va) {
                float oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
                float ob0 = 0.0f, ob1 = 0.0f, ob2 = 0.0f, ob3 = 0.0f;
                for (uint gg = 0u; gg < groups; gg++) {
                    ulong ga = r0 * groups + gg, gb = r1 * groups + gg;
                    uint2 la = l2p[ga * 4u + fl], lb = l2p[gb * 4u + fl];
                    uint ha = q3 ? hp[ga * 4u + fl] : 0u;
                    uint hb = q3 ? hp[gb * 4u + fl] : 0u;
                    uint swa = sp[ga], swb = sp[gb];
                    float sca = bf16f(ushort(swa & 0xffffu)), bia = bf16f(ushort(swa >> 16));
                    float scb = bf16f(ushort(swb & 0xffffu)), bib = bf16f(ushort(swb >> 16));
                    #pragma unroll
                    for (uint h = 0u; h < 2u; h++) {
                        uint si = gg * 8u + fl * 2u + h;
                        uint b4 = si << 2;
                        float4 va0, va1, va2, va3, vb0, vb1, vb2, vb3;
                        unpack16_q3(h == 0u ? la.x : la.y, h == 0u ? ha : (ha >> 16), va0, va1, va2, va3);
                        unpack16_q3(h == 0u ? lb.x : lb.y, h == 0u ? hb : (hb >> 16), vb0, vb1, vb2, vb3);
                        #define W2_TG_RT(j, oav, obv) { \
                            float4 x0 = xs[(j)][b4], x1 = xs[(j)][b4 + 1u]; \
                            float4 x2 = xs[(j)][b4 + 2u], x3 = xs[(j)][b4 + 3u]; \
                            float sx = sxs[(j)][si]; \
                            (oav) += sca * ((dot(va0, x0) + dot(va1, x1)) + (dot(va2, x2) + dot(va3, x3))) + bia * sx; \
                            (obv) += scb * ((dot(vb0, x0) + dot(vb1, x1)) + (dot(vb2, x2) + dot(vb3, x3))) + bib * sx; \
                        }
                        if (nr == 1u) { W2_TG_RT(0u, oa0, ob0) }
                        else if (nr == 2u) { W2_TG_RT(0u, oa0, ob0) W2_TG_RT(1u, oa1, ob1) }
                        else if (nr == 3u) { W2_TG_RT(0u, oa0, ob0) W2_TG_RT(1u, oa1, ob1) W2_TG_RT(2u, oa2, ob2) }
                        else { W2_TG_RT(0u, oa0, ob0) W2_TG_RT(1u, oa1, ob1) W2_TG_RT(2u, oa2, ob2) W2_TG_RT(3u, oa3, ob3) }
                        #undef W2_TG_RT
                    }
                }
                #define W2_TG_EMIT(j, oav, obv) { \
                    float sva = sum4(oav), svb = sum4(obv); \
                    if (fl == 0u) { \
                        ulong yd = ulong(prs[(j)]) * p.out_stride + ra; \
                        y[yd] = sva; \
                        if (vb) { y[yd + 1u] = svb; } \
                    } \
                }
                W2_TG_EMIT(0u, oa0, ob0)
                if (nr > 1u) { W2_TG_EMIT(1u, oa1, ob1) }
                if (nr > 2u) { W2_TG_EMIT(2u, oa2, ob2) }
                if (nr > 3u) { W2_TG_EMIT(3u, oa3, ob3) }
                #undef W2_TG_EMIT
            }
            if (c0 + 4u < count) { threadgroup_barrier(mem_flags::mem_threadgroup); }
        }
        return;
    }
    if (!va) { return; }
    #define W2_Q4_2R_EMIT(NR_C) { \
        float oa[NR_C], ob[NR_C]; \
        moe_q4_2row_core<NR_C>(bank, p, r0, r1, xr0, xr1, xr2, xr3, fl, oa, ob); \
        for (uint j = 0u; j < NR_C; j++) { \
            float sva = sum4(oa[j]), svb = sum4(ob[j]); \
            if (fl == 0u) { \
                ulong yd = ulong(prs[j]) * p.out_stride + ra; \
                y[yd] = sva; \
                if (vb) { y[yd + 1u] = svb; } \
            } \
        } \
    }
    for (uint c0 = 0u; c0 < count; c0 += 4u) {
        uint nr = min(4u, count - c0);
        uint prs[4];
        prs[0] = order[start + c0];
        prs[1] = nr > 1u ? order[start + c0 + 1u] : prs[0];
        prs[2] = nr > 2u ? order[start + c0 + 2u] : prs[0];
        prs[3] = nr > 3u ? order[start + c0 + 3u] : prs[0];
        device const float* xr0 = x + ulong(p.per_route != 0u ? prs[0] : prs[0] / p.top_k) * p.x_stride;
        device const float* xr1 = x + ulong(p.per_route != 0u ? prs[1] : prs[1] / p.top_k) * p.x_stride;
        device const float* xr2 = x + ulong(p.per_route != 0u ? prs[2] : prs[2] / p.top_k) * p.x_stride;
        device const float* xr3 = x + ulong(p.per_route != 0u ? prs[3] : prs[3] / p.top_k) * p.x_stride;
        if (nr == 1u) { W2_Q4_2R_EMIT(1) }
        else if (nr == 2u) { W2_Q4_2R_EMIT(2) }
        else if (nr == 3u) { W2_Q4_2R_EMIT(3) }
        else { W2_Q4_2R_EMIT(4) }
    }
    #undef W2_Q4_2R_EMIT
}

// ---- tiled matrix products for prefill chunks (simdgroup matrices) ----
//
// A threadgroup of 4 SIMD-groups computes a 32 x 64 tile of Y[m][n] =
// sum_k X[m][k] W[n][k]: the tiles of X (32 x 32) and of W dequantized (64 x
// 32) staged in threadgroup memory as f32, each SIMD-group a 16 x 32 block
// of 8 x 8 accumulators.

inline void mma_tile(threadgroup const float* xs, threadgroup const float* wsm, uint sm, uint sn,
                     thread simdgroup_float8x8 (&acc)[2][4])
{
    for (uint kk = 0; kk < 32; kk += 8) {
        simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
        simdgroup_load(a0, xs + (sm + 0) * 32 + kk, 32);
        simdgroup_load(a1, xs + (sm + 8) * 32 + kk, 32);
        simdgroup_load(b0, wsm + (sn + 0) * 32 + kk, 32, ulong2(0, 0), true);
        simdgroup_load(b1, wsm + (sn + 8) * 32 + kk, 32, ulong2(0, 0), true);
        simdgroup_load(b2, wsm + (sn + 16) * 32 + kk, 32, ulong2(0, 0), true);
        simdgroup_load(b3, wsm + (sn + 24) * 32 + kk, 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
        simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
        simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
        simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
    }
}

inline void store_tile(threadgroup float* cs, uint sm, uint sn, thread simdgroup_float8x8 (&acc)[2][4]) {
    for (uint i = 0; i < 2; i++) {
        for (uint j = 0; j < 4; j++) {
            simdgroup_store(acc[i][j], cs + (sm + 8 * i) * 64 + sn + 8 * j, 64);
        }
    }
}

// q8_0 weights (segment bounds multiples of 64, rows past `rows` zero).
// Grid (ceil(rows / 64), ceil(nb / 32)), 128 threads; GemvP's group
// strides are not used.
kernel void q8_gemm(
    device const uchar* wq [[buffer(0)]], device const ushort* ws [[buffer(1)]],
    device const ushort* wb [[buffer(2)]], device const float* x0 [[buffer(3)]],
    device const float* x1 [[buffer(4)]], device const float* x2 [[buffer(5)]],
    device float* y [[buffer(6)]], constant GemvP& p [[buffer(7)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    // The staged tiles, and after the K loop the result tile over them.
    threadgroup float tgm[32 * 32 + 64 * 32];
    threadgroup float* xs = tgm;
    threadgroup float* wsm = tgm + 32 * 32;
    threadgroup float* cs = tgm;
    uint n0 = g.x * 64, m0 = g.y * 32;
    if (n0 >= p.rows || m0 >= p.nb) { return; }
    device const float* xb = n0 < p.seg1 ? x0 : (n0 < p.seg2 ? x1 : x2);
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; i++) { for (uint j = 0; j < 4; j++) { acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); } }
    uint sm = (sg / 2) * 16, sn = (sg % 2) * 32;
    uint groups = p.k / 64;
    for (uint k0 = 0; k0 < p.k; k0 += 32) {
        for (uint i = t; i < 32 * 8; i += 128) {
            uint m = i / 8, c4 = i % 8;
            float4 v = m0 + m < p.nb ? *((device const float4*)(xb + ulong(m0 + m) * p.x_stride + k0 + c4 * 4)) : float4(0.0f);
            xs[m * 32 + c4 * 4 + 0] = v.x; xs[m * 32 + c4 * 4 + 1] = v.y;
            xs[m * 32 + c4 * 4 + 2] = v.z; xs[m * 32 + c4 * 4 + 3] = v.w;
        }
        {
            uint n = t / 2, kh = (t % 2) * 16;
            ulong r = n0 + n;
            if (r < p.rows) {
                uint grp = k0 / 64;
                float sc = bf16f(ws[r * groups + grp]), bb = bf16f(wb[r * groups + grp]);
                device const uchar4* q = (device const uchar4*)(wq + r * p.k + k0 + kh);
                for (uint j = 0; j < 4; j++) {
                    uchar4 qq = q[j];
                    wsm[n * 32 + kh + 4 * j + 0] = sc * float(qq.x) + bb;
                    wsm[n * 32 + kh + 4 * j + 1] = sc * float(qq.y) + bb;
                    wsm[n * 32 + kh + 4 * j + 2] = sc * float(qq.z) + bb;
                    wsm[n * 32 + kh + 4 * j + 3] = sc * float(qq.w) + bb;
                }
            } else {
                for (uint j = 0; j < 16; j++) { wsm[n * 32 + kh + j] = 0.0f; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile(xs, wsm, sm, sn, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    store_tile(cs, sm, sn, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 32 * 64; i += 128) {
        uint m = i / 64, n = i % 64;
        if (m0 + m < p.nb && n0 + n < p.rows) { y[ulong(m0 + m) * p.y_stride + n0 + n] = cs[i]; }
    }
}

// bfloat16 weights, as q8_gemm (k a multiple of 32), supporting z groups via g.z.
kernel void bf16_gemm(
    device const ushort* w [[buffer(0)]], device const float* x0 [[buffer(1)]],
    device const float* x1 [[buffer(2)]], device const float* x2 [[buffer(3)]],
    device float* y [[buffer(4)]], constant GemvP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    // The staged tiles, and after the K loop the result tile over them.
    threadgroup float tgm[32 * 32 + 64 * 32];
    threadgroup float* xs = tgm;
    threadgroup float* wsm = tgm + 32 * 32;
    threadgroup float* cs = tgm;
    uint n0 = g.x * 64, m0 = g.y * 32;
    if (n0 >= p.rows || m0 >= p.nb) { return; }
    ulong z = ulong(g.z);
    device const float* xb = (n0 < p.seg1 ? x0 : (n0 < p.seg2 ? x1 : x2)) + z * p.x_z;
    device const ushort* wz = w + z * p.w_z * p.k;
    device float* yz = y + z * p.y_z;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; i++) { for (uint j = 0; j < 4; j++) { acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); } }
    uint sm = (sg / 2) * 16, sn = (sg % 2) * 32;
    for (uint k0 = 0; k0 < p.k; k0 += 32) {
        for (uint i = t; i < 32 * 8; i += 128) {
            uint m = i / 8, c4 = i % 8;
            float4 v = m0 + m < p.nb ? *((device const float4*)(xb + ulong(m0 + m) * p.x_stride + k0 + c4 * 4)) : float4(0.0f);
            xs[m * 32 + c4 * 4 + 0] = v.x; xs[m * 32 + c4 * 4 + 1] = v.y;
            xs[m * 32 + c4 * 4 + 2] = v.z; xs[m * 32 + c4 * 4 + 3] = v.w;
        }
        {
            uint n = t / 2, kh = (t % 2) * 16;
            ulong r = n0 + n;
            for (uint j = 0; j < 16; j++) {
                wsm[n * 32 + kh + j] = r < p.rows ? bf16f(wz[r * p.k + k0 + kh + j]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile(xs, wsm, sm, sn, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    store_tile(cs, sm, sn, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 32 * 64; i += 128) {
        uint m = i / 64, n = i % 64;
        if (m0 + m < p.nb && n0 + n < p.rows) { yz[ulong(m0 + m) * p.y_stride + n0 + n] = cs[i]; }
    }
}

// One row's 16 dequantized weights of a low-bit bank's planes at weights
// k0 + 16 h .. + 16 (k0 a multiple of 32).
inline void lowbit16(device const uint* bank, constant MoeP& p, ulong row, uint k0, uint h, threadgroup float* dst) {
    uint groups = p.k / 128;
    ulong gi = row * groups + k0 / 128;
    uint qq = (k0 % 128) / 32;
    uint lw = bank[gi * 8 + 2 * qq + h];
    uint hw = p.q3 != 0 ? (bank[p.h_off + gi * 4 + qq] >> (16 * h)) : 0u;
    uint sw = bank[p.s_off + gi];
    float sc = bf16f(ushort(sw & 0xffffu)), bi = bf16f(ushort(sw >> 16));
    for (uint i = 0; i < 16; i++) {
        uint lvl = ((lw >> (2 * i)) & 3u) | (((hw >> i) & 1u) << 2);
        dst[i] = sc * float(lvl) + bi;
    }
}

// The grouped expert products for a prefill chunk: slot j's pairs in tiles
// of 32. w13 (gate rows r0..r0 + 32 and their up rows, the SiTU epilogue):
// grid (rows / 32, ceil(max pairs an expert / 32), experts).
kernel void moe_w13_gemm(
    device const uint* bank [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const uint* order [[buffer(2)]],
    device const uint* seg [[buffer(3)]],
    device float* act [[buffer(4)]],
    constant MoeP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    // The staged tiles, and after the K loop the result tile over them.
    threadgroup float tgm[32 * 32 + 64 * 32];
    threadgroup float* xs = tgm;
    threadgroup float* wsm = tgm + 32 * 32;
    threadgroup float* cs = tgm;
    uint slot = g.z;
    if (slot >= seg[p.experts * 3]) { return; }
    uint e = seg[slot * 3], start = seg[slot * 3 + 1], count = seg[slot * 3 + 2];
    uint m0 = g.y * 32, r0 = g.x * 32;
    if (m0 >= count || r0 >= p.rows) { return; }
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; i++) { for (uint j = 0; j < 4; j++) { acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); } }
    uint sm = (sg / 2) * 16, sn = (sg % 2) * 32;
    for (uint k0 = 0; k0 < p.k; k0 += 32) {
        for (uint i = t; i < 32 * 8; i += 128) {
            uint m = i / 8, c4 = i % 8;
            float4 v = float4(0.0f);
            if (m0 + m < count) {
                uint pr = order[start + m0 + m];
                uint b = p.per_route != 0 ? pr : pr / p.top_k;
                v = *((device const float4*)(x + ulong(b) * p.x_stride + k0 + c4 * 4));
            }
            xs[m * 32 + c4 * 4 + 0] = v.x; xs[m * 32 + c4 * 4 + 1] = v.y;
            xs[m * 32 + c4 * 4 + 2] = v.z; xs[m * 32 + c4 * 4 + 3] = v.w;
        }
        {
            uint n = t / 2, h = t % 2;
            ulong row = ulong(e) * 2 * p.rows + (n < 32 ? r0 + n : p.rows + r0 + n - 32);
            lowbit16(bank, p, row, k0, h, wsm + n * 32 + h * 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile(xs, wsm, sm, sn, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    store_tile(cs, sm, sn, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 32 * 32; i += 128) {
        uint m = i / 32, j = i % 32;
        if (m0 + m < count) {
            uint pr = order[start + m0 + m];
            float gv = cs[m * 64 + j], uv = cs[m * 64 + 32 + j];
            act[ulong(pr) * p.out_stride + r0 + j] = softcap(gv, p.gate_cap) * sigm(gv) * softcap(uv, p.up_cap);
        }
    }
}

// w2: rows n0..n0 + 64 of slot j's expert for its pairs (inputs per pair).
// Grid (rows / 64, ceil(max pairs an expert / 32), experts).
kernel void moe_w2_gemm(
    device const uint* bank [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const uint* order [[buffer(2)]],
    device const uint* seg [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant MoeP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    // The staged tiles, and after the K loop the result tile over them.
    threadgroup float tgm[32 * 32 + 64 * 32];
    threadgroup float* xs = tgm;
    threadgroup float* wsm = tgm + 32 * 32;
    threadgroup float* cs = tgm;
    uint slot = g.z;
    if (slot >= seg[p.experts * 3]) { return; }
    uint e = seg[slot * 3], start = seg[slot * 3 + 1], count = seg[slot * 3 + 2];
    uint m0 = g.y * 32, n0 = g.x * 64;
    if (m0 >= count || n0 >= p.rows) { return; }
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; i++) { for (uint j = 0; j < 4; j++) { acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); } }
    uint sm = (sg / 2) * 16, sn = (sg % 2) * 32;
    for (uint k0 = 0; k0 < p.k; k0 += 32) {
        for (uint i = t; i < 32 * 8; i += 128) {
            uint m = i / 8, c4 = i % 8;
            float4 v = float4(0.0f);
            if (m0 + m < count) {
                uint pr = order[start + m0 + m];
                v = *((device const float4*)(x + ulong(pr) * p.x_stride + k0 + c4 * 4));
            }
            xs[m * 32 + c4 * 4 + 0] = v.x; xs[m * 32 + c4 * 4 + 1] = v.y;
            xs[m * 32 + c4 * 4 + 2] = v.z; xs[m * 32 + c4 * 4 + 3] = v.w;
        }
        {
            uint n = t / 2, h = t % 2;
            lowbit16(bank, p, ulong(e) * p.rows + n0 + n, k0, h, wsm + n * 32 + h * 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_tile(xs, wsm, sm, sn, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    store_tile(cs, sm, sn, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 32 * 64; i += 128) {
        uint m = i / 64, n = i % 64;
        if (m0 + m < count) {
            uint pr = order[start + m0 + m];
            y[ulong(pr) * p.out_stride + n0 + n] = cs[i];
        }
    }
}

struct MoeSumP { uint hidden; uint rows; uint top_k; uint n_conv; uint ext_rows; };

// Grid (ceil(hidden / 256), row_tiles): each threadgroup covers a slice of
// rows (all rows when ngrid.y == 1), bit-exact across any row_tiles.
kernel void moe_sum_conv(
    device const float* y [[buffer(0)]],
    device const float* wts [[buffer(1)]],
    device const float* conv [[buffer(2)]],
    device const float* state [[buffer(3)]],
    device float* ext [[buffer(4)]],
    device const float* partial [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant MoeSumP& p [[buffer(7)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint2 ngrid [[threadgroups_per_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint2 ntv [[threads_per_threadgroup]])
{
    uint c = g.x * ntv.x + t;
    if (c >= p.hidden) { return; }
    uint ch = p.hidden;
    uint tail = p.n_conv - 1;
    uint per = (p.rows + ngrid.y - 1u) / ngrid.y;
    uint b_lo = g.y * per;
    uint b_hi = min(b_lo + per, p.rows);
    if (b_lo >= b_hi) { return; }
    if (g.y == 0u) {
        for (uint j = 0; j < tail; j++) { ext[j * ch + c] = state[j * ch + c]; }
    }
    float hist[8];
    for (uint j = 0; j < tail; j++) {
        uint idx = b_lo + j;
        if (idx < tail) {
            hist[j] = state[idx * ch + c];
        } else {
            uint hb = idx - tail;
            float xv = 0.0f;
            for (uint s = 0; s < p.top_k; s++) {
                xv += wts[ulong(hb) * p.top_k + s] * y[(ulong(hb) * p.top_k + s) * ch + c];
            }
            hist[j] = xv;
        }
    }
    float wt[8];
    for (uint j = 0; j < p.n_conv; j++) { wt[j] = conv[j * ch + c]; }
    float denom = precise::sqrt(float(p.n_conv + 1u));
    for (uint b = b_lo; b < b_hi; b++) {
        float xv = 0.0f;
        for (uint s = 0; s < p.top_k; s++) {
            xv += wts[ulong(b) * p.top_k + s] * y[(ulong(b) * p.top_k + s) * ch + c];
        }
        float sum = 0.0f;
        for (uint tt = 0; tt < p.n_conv; tt++) {
            float lagged = tt < tail ? hist[tt] : xv;
            sum += lagged * wt[tt];
        }
        float yv = (sum + xv) / denom;
        for (uint j = 0; j + 1 < tail; j++) { hist[j] = hist[j + 1]; }
        if (tail > 0) { hist[tail - 1] = xv; }
        ext[(tail + b) * ch + c] = xv;
        out[ulong(b) * ch + c] = partial[ulong(b) * ch + c] + yv;
    }
}

// ---- the loop controller's message gate ----

struct GateP { uint hidden; uint rows; uint rank; uint pair_stride; uint pair_z; uint comp_z; uint w_z; uint out_z; };

// out[z][b][i] = in (1 - tanh(forget)) + msg tanh(gain), gain and forget
// the rank-wide bf16 rows of z's gate times comp[z][b]; in and msg the two
// halves of pair[z][b]. When rank % 8 == 0 && rank <= 256, 8 threads share
// each channel i for coalesced 128B gain/forget reads across up to 8 rows
// per threadgroup (bit-identical across rows=1..8): grid (ceil(h/32), ceil(rows/8), z).
kernel void gate_combine(
    device const float* pair [[buffer(0)]],
    device const float* comp [[buffer(1)]],
    device const ushort* gain [[buffer(2)]],
    device const ushort* forget [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant GateP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint3 ntv [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 cs[8][64];
    if ((p.rank & 7u) == 0u && p.rank <= 256u) {
        uint b0 = g.y * 8u, z = g.z;
        if (b0 >= p.rows) { return; }
        uint nr = min(8u, p.rows - b0);
        uint r4 = p.rank >> 2;
        device const float* cz = comp + ulong(z) * p.comp_z + ulong(b0) * p.rank;
        uint total4 = nr * r4;
        for (uint idx = t; idx < total4; idx += ntv.x) {
            uint rb = idx / r4;
            uint c4 = idx % r4;
            cs[rb][c4] = *((device const float4*)(cz + ulong(rb) * p.rank + c4 * 4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint qsg = (sg << 2) | (lane >> 3);
        uint ql = lane & 7u;
        uint i = g.x * 32u + qsg;
        if (i >= p.hidden) { return; }
        device const ushort4* gr4 = (device const ushort4*)(gain + ulong(z) * p.w_z + ulong(i) * p.rank);
        device const ushort4* fr4 = (device const ushort4*)(forget + ulong(z) * p.w_z + ulong(i) * p.rank);
        float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
        float ga4 = 0.0f, ga5 = 0.0f, ga6 = 0.0f, ga7 = 0.0f;
        float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;
        float fo4 = 0.0f, fo5 = 0.0f, fo6 = 0.0f, fo7 = 0.0f;
        uint chunks = p.rank >> 3;
        for (uint c = ql; c < chunks; c += 8u) {
            ushort4 gu0 = gr4[c * 2u], gu1 = gr4[c * 2u + 1u];
            ushort4 fu0 = fr4[c * 2u], fu1 = fr4[c * 2u + 1u];
            float4 g0 = float4(bf16f(gu0.x), bf16f(gu0.y), bf16f(gu0.z), bf16f(gu0.w));
            float4 g1 = float4(bf16f(gu1.x), bf16f(gu1.y), bf16f(gu1.z), bf16f(gu1.w));
            float4 f0 = float4(bf16f(fu0.x), bf16f(fu0.y), bf16f(fu0.z), bf16f(fu0.w));
            float4 f1 = float4(bf16f(fu1.x), bf16f(fu1.y), bf16f(fu1.z), bf16f(fu1.w));
            uint c4 = c * 2u;
            #define GATE_ACC(rb, gav, fov) { \
                float4 cc0 = cs[(rb)][c4], cc1 = cs[(rb)][c4 + 1u]; \
                (gav) += dot(g0, cc0) + dot(g1, cc1); \
                (fov) += dot(f0, cc0) + dot(f1, cc1); \
            }
            if (nr == 8u) {
                GATE_ACC(0u, ga0, fo0) GATE_ACC(1u, ga1, fo1) GATE_ACC(2u, ga2, fo2) GATE_ACC(3u, ga3, fo3)
                GATE_ACC(4u, ga4, fo4) GATE_ACC(5u, ga5, fo5) GATE_ACC(6u, ga6, fo6) GATE_ACC(7u, ga7, fo7)
            } else if (nr == 1u) {
                GATE_ACC(0u, ga0, fo0)
            } else {
                GATE_ACC(0u, ga0, fo0)
                if (nr > 1u) { GATE_ACC(1u, ga1, fo1) }
                if (nr > 2u) { GATE_ACC(2u, ga2, fo2) }
                if (nr > 3u) { GATE_ACC(3u, ga3, fo3) }
                if (nr > 4u) { GATE_ACC(4u, ga4, fo4) }
                if (nr > 5u) { GATE_ACC(5u, ga5, fo5) }
                if (nr > 6u) { GATE_ACC(6u, ga6, fo6) }
            }
            #undef GATE_ACC
        }
        #define GATE_EMIT(rb, gav, fov) { \
            float gsum = sum8(gav), fsum = sum8(fov); \
            if (ql == 0u) { \
                uint b = b0 + (rb); \
                device const float* pr = pair + ulong(z) * p.pair_z + ulong(b) * p.pair_stride; \
                out[ulong(z) * p.out_z + ulong(b) * p.hidden + i] = \
                    pr[i] * (1.0f - precise::tanh(fsum)) + pr[p.hidden + i] * precise::tanh(gsum); \
            } \
        }
        GATE_EMIT(0u, ga0, fo0)
        if (nr > 1u) { GATE_EMIT(1u, ga1, fo1) }
        if (nr > 2u) { GATE_EMIT(2u, ga2, fo2) }
        if (nr > 3u) { GATE_EMIT(3u, ga3, fo3) }
        if (nr > 4u) { GATE_EMIT(4u, ga4, fo4) }
        if (nr > 5u) { GATE_EMIT(5u, ga5, fo5) }
        if (nr > 6u) { GATE_EMIT(6u, ga6, fo6) }
        if (nr > 7u) { GATE_EMIT(7u, ga7, fo7) }
        #undef GATE_EMIT
        return;
    }
    uint nt = ntv.x;
    uint i = g.x * nt + t, b = g.y, z = g.z;
    if (i >= p.hidden || b >= p.rows) { return; }
    device const float* cp = comp + ulong(z) * p.comp_z + ulong(b) * p.rank;
    device const ushort* gr = gain + ulong(z) * p.w_z + ulong(i) * p.rank;
    device const ushort* fr = forget + ulong(z) * p.w_z + ulong(i) * p.rank;
    float ga = 0.0f, fo = 0.0f;
    for (uint j = 0; j < p.rank; j++) { float c = cp[j]; ga += bf16f(gr[j]) * c; fo += bf16f(fr[j]) * c; }
    device const float* pr = pair + ulong(z) * p.pair_z + ulong(b) * p.pair_stride;
    float inp = pr[i], msg = pr[p.hidden + i];
    out[ulong(z) * p.out_z + ulong(b) * p.hidden + i] = inp * (1.0f - precise::tanh(fo)) + msg * precise::tanh(ga);
}

// ---- the greedy head ----

struct ArgP { uint n; uint rows; uint chunk; uint nchunks; float cap; uint stride; };

// The greedy order (the structured guide's greedy_token, in schema_fast,
// over the raw logits the host reads): only finite logits count; a higher one first, +0.0 before
// -0.0, then the lower id. NONE marks no candidate.
constant uint NONE = 0xffffffffu;
inline bool ahead(float x, uint i, float v, uint bi) {
    if (i == NONE) { return false; }
    if (bi == NONE || x > v) { return true; }
    if (x < v) { return false; }
    bool xn = signbit(x), vn = signbit(v);
    if (xn != vn) { return vn; }
    return i < bi;
}

// Grid (nchunks, rows), 256 threads: each chunk's greedy logit (raw) and id.
kernel void argmax_chunks(
    device const float* logits [[buffer(0)]],
    device float* best_v [[buffer(1)]],
    device uint* best_i [[buffer(2)]],
    constant ArgP& p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint2 ntv [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    uint nt = ntv.x;
    threadgroup float sv[32];
    threadgroup uint si[32];
    uint ck = g.x, b = g.y;
    if (b >= p.rows) { return; }
    uint lo = ck * p.chunk, hi = min(lo + p.chunk, p.n);
    float v = -INFINITY; uint bi = NONE;
    for (uint i = lo + t; i < hi; i += nt) {
        float x = logits[ulong(b) * p.stride + i];
        if (isfinite(x) && ahead(x, i, v, bi)) { v = x; bi = i; }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(v, off);
        uint oi = simd_shuffle_down(bi, off);
        if (ahead(ov, oi, v, bi)) { v = ov; bi = oi; }
    }
    if (lane == 0) { sv[sg] = v; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        for (uint s = 1; s < nsg; s++) {
            if (ahead(sv[s], si[s], v, bi)) { v = sv[s]; bi = si[s]; }
        }
        best_v[ulong(b) * p.nchunks + ck] = v;
        best_i[ulong(b) * p.nchunks + ck] = bi;
    }
}

// Grid (rows), one SIMD-group: the row's greedy token (0 when no logit is
// finite) and its soft-capped logit.
kernel void argmax_final(
    device const float* best_v [[buffer(0)]],
    device const uint* best_i [[buffer(1)]],
    device uint* tokens [[buffer(2)]],
    device float* values [[buffer(3)]],
    constant ArgP& p [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (b >= p.rows) { return; }
    float v = -INFINITY; uint bi = NONE;
    for (uint c = lane; c < p.nchunks; c += 32) {
        float x = best_v[ulong(b) * p.nchunks + c];
        uint i = best_i[ulong(b) * p.nchunks + c];
        if (ahead(x, i, v, bi)) { v = x; bi = i; }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(v, off);
        uint oi = simd_shuffle_down(bi, off);
        if (ahead(ov, oi, v, bi)) { v = ov; bi = oi; }
    }
    if (lane == 0) {
        tokens[b] = bi == NONE ? 0u : bi;
        values[b] = bi == NONE ? -INFINITY : softcap(v, p.cap);
    }
}
";

/// The Metal 4 language version of the matrix-unit kernels ([`MPP_SOURCE`]).
pub const MPP_LANGUAGE: (u32, u32) = (4, 0);

/// The kernels of [`MPP_SOURCE`], compiled after [`SOURCE`] as one MSL 4
/// library when the device takes it.
pub const MPP_ENTRIES: &[&str] = &[
    "moe_w13_mpp",
    "moe_w2_mpp",
    "q8_mpp",
    "bf16_mpp",
    "bf16_mpp_8sg",
    "gate_combine_mpp",
    "attn_mpp",
    "attn_mpp_fused",
    "attn_rows_mpp_1sg",
    "attn_rows_mpp_2sg",
];

/// The prefill chunk's products and attention on the GPU's matrix units
/// (Metal 4 tensor operations, `MetalPerformancePrimitives`' `matmul2d`):
/// 8-SG 64 x 128 tiles (`12 KiB` smem) for `q8_mpp`, `moe_w13_mpp` and wide
/// `bf16_mpp_8sg`, 4-SG 32 x 64 `BK=64` for `moe_w2_mpp`, narrow `bf16_mpp`
/// and `gate_combine_mpp`, plus 32 x 64 `attn_mpp`.
pub const MPP_SOURCE: &str = r"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using mpp_dims = dextents<int32_t, 2>;
using mpp_strides = array<int32_t, 2>;
using mpp_tile = tensor<threadgroup half, mpp_dims, tensor_inline>;
using mpp_out = tensor<threadgroup float, mpp_dims, tensor_inline>;
constexpr constant auto mpp_shape = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
constexpr constant auto mpp_shape32 = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
constexpr constant auto mpp_shape64 = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

// Staged tiles (x 32 x 32 + w 64 x 32 half = 6 KiB), overlaid after the
// K loop by the f32 result tile (32 x 64 = 8 KiB, <= 16 KiB for 2 TGs/core).
#define MPP_TILES                                                                     \
    threadgroup float tgm[32 * 64];                                                   \
    threadgroup half* xs = (threadgroup half*)tgm;                                    \
    threadgroup half* wsm = xs + 32 * 32;                                             \
    threadgroup float* cs = tgm;

#define MPP_RUN                                                                       \
    {                                                                                 \
        mpp_tile lhs(xs + sm * 32, mpp_dims(32, 16), mpp_strides{1, 32});             \
        mpp_tile rhs(wsm + sn * 32, mpp_dims(32, 32), mpp_strides{1, 32});            \
        product.run(lhs, rhs, acc);                                                   \
    }

// 32 dequantized half weights for BK=64 MoE MPP.
inline void lowbit32h(device const uint* bank, constant MoeP& p, ulong row, uint k0, uint h, threadgroup half* dst) {
    uint groups = p.k / 128u;
    ulong gi = row * groups + (k0 >> 7);
    uint half_g = (k0 >> 6) & 1u;
    uint word_off = half_g * 4u + h * 2u;
    uint l0 = bank[gi * 8u + word_off];
    uint l1 = bank[gi * 8u + word_off + 1u];
    uint hw = p.q3 != 0u ? bank[p.h_off + gi * 4u + half_g * 2u + h] : 0u;
    uint sw = bank[p.s_off + gi];
    float sc = bf16f(ushort(sw & 0xffffu)), bi = bf16f(ushort(sw >> 16));
    threadgroup half4* d4 = (threadgroup half4*)dst;
    uint h0 = hw, h1 = hw >> 16;
    #define UNPACK16H(l, hbits, base_idx) { \
        uint ll = (l), hh = (hbits); \
        d4[(base_idx) + 0] = half4(float4(ushort4((ll&3u)|((hh&1u)<<2), ((ll>>2)&3u)|((hh&2u)<<1), ((ll>>4)&3u)|(hh&4u), ((ll>>6)&3u)|((hh&8u)>>1))) * sc + bi); \
        ll >>= 8; hh >>= 4; \
        d4[(base_idx) + 1] = half4(float4(ushort4((ll&3u)|((hh&1u)<<2), ((ll>>2)&3u)|((hh&2u)<<1), ((ll>>4)&3u)|(hh&4u), ((ll>>6)&3u)|((hh&8u)>>1))) * sc + bi); \
        ll >>= 8; hh >>= 4; \
        d4[(base_idx) + 2] = half4(float4(ushort4((ll&3u)|((hh&1u)<<2), ((ll>>2)&3u)|((hh&2u)<<1), ((ll>>4)&3u)|(hh&4u), ((ll>>6)&3u)|((hh&8u)>>1))) * sc + bi); \
        ll >>= 8; hh >>= 4; \
        d4[(base_idx) + 3] = half4(float4(ushort4((ll&3u)|((hh&1u)<<2), ((ll>>2)&3u)|((hh&2u)<<1), ((ll>>4)&3u)|(hh&4u), ((ll>>6)&3u)|((hh&8u)>>1))) * sc + bi); \
    }
    UNPACK16H(l0, h0, 0)
    UNPACK16H(l1, h1, 4)
    #undef UNPACK16H
}

// 16 dequantized half weights for 8-SG BM=64, BN=128, BK=32 MoE MPP.
inline void lowbit16h(device const uint* bank, constant MoeP& p, ulong row, uint k0, uint kh_idx, threadgroup half* dst) {
    uint groups = p.k / 128u;
    ulong gi = row * groups + (k0 >> 7);
    uint q32 = (k0 >> 5) & 3u;
    uint w_idx = q32 * 2u + kh_idx;
    uint ll = bank[gi * 8u + w_idx];
    uint hh = p.q3 != 0u ? uint(((device const ushort*)(bank + p.h_off))[gi * 8u + w_idx]) : 0u;
    uint sw = bank[p.s_off + gi];
    float sc = bf16f(ushort(sw & 0xffffu)), bi = bf16f(ushort(sw >> 16));
    threadgroup half4* d4 = (threadgroup half4*)dst;
    d4[0] = half4(float4(ushort4((ll&3u)|((hh&1u)<<2), ((ll>>2)&3u)|((hh&2u)<<1), ((ll>>4)&3u)|(hh&4u), ((ll>>6)&3u)|((hh&8u)>>1))) * sc + bi);
    ll >>= 8; hh >>= 4;
    d4[1] = half4(float4(ushort4((ll&3u)|((hh&1u)<<2), ((ll>>2)&3u)|((hh&2u)<<1), ((ll>>4)&3u)|(hh&4u), ((ll>>6)&3u)|((hh&8u)>>1))) * sc + bi);
    ll >>= 8; hh >>= 4;
    d4[2] = half4(float4(ushort4((ll&3u)|((hh&1u)<<2), ((ll>>2)&3u)|((hh&2u)<<1), ((ll>>4)&3u)|(hh&4u), ((ll>>6)&3u)|((hh&8u)>>1))) * sc + bi);
    ll >>= 8; hh >>= 4;
    d4[3] = half4(float4(ushort4((ll&3u)|((hh&1u)<<2), ((ll>>2)&3u)|((hh&2u)<<1), ((ll>>4)&3u)|(hh&4u), ((ll>>6)&3u)|((hh&8u)>>1))) * sc + bi);
}

// 8-SG BM=64, BN=128 (64 gate + 64 up), BK=32 (12 KiB smem, s16x32x32 with
// live0/live1 half-tile skipping -> 2x fewer x DRAM loads & 16-row tail skip).
// Grid (ceil(rows / 64), ceil(max_cnt / 64), experts), block 256.
kernel void moe_w13_mpp(
    device const uint* bank [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const uint* order [[buffer(2)]],
    device const uint* seg [[buffer(3)]],
    device float* act [[buffer(4)]],
    constant MoeP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tgm[32 * 96]; // 12 KiB
    threadgroup uint xrow_sm[64];
    threadgroup half* xs = (threadgroup half*)tgm;
    threadgroup half* wsm = xs + 64 * 32;
    threadgroup float* cs = tgm;
    uint slot = g.z;
    if (slot >= seg[p.experts * 3u]) { return; }
    uint e = seg[slot * 3u], start = seg[slot * 3u + 1u], count = seg[slot * 3u + 2u];
    uint m0 = g.y * 64u, r0 = g.x * 64u;
    if (m0 >= count || r0 >= p.rows) { return; }
    if (t < 64u) {
        if (m0 + t < count) {
            uint pr = order[start + m0 + t];
            xrow_sm[t] = p.per_route != 0u ? pr : pr / p.top_k;
        } else {
            xrow_sm[t] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sm = (sg >> 2) * 32u, sn = (sg & 3u) * 32u;
    bool live0 = (m0 + sm) < count;
    bool live1 = (m0 + sm + 16u) < count;
    mpp::tensor_ops::matmul2d<mpp_shape, execution_simdgroup> product;
    auto acc0 = product.template get_destination_cooperative_tensor<mpp_tile, mpp_tile, float>();
    auto acc1 = product.template get_destination_cooperative_tensor<mpp_tile, mpp_tile, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc0.get_capacity(); i++) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
    uint n = t >> 1, kh_idx = t & 1u;
    uint local_r = n < 64u ? n : (n - 64u);
    bool w_live = (r0 + local_r) < p.rows;
    ulong wrow = ulong(e) * 2u * p.rows + (n < 64u ? (r0 + local_r) : (p.rows + r0 + local_r));
    uint active_m = min(64u, count - m0);
    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        for (uint i = t; i < 64u * 8u; i += 256u) {
            uint m = i >> 3, c4 = i & 7u;
            float4 v = (m < active_m) ? *((device const float4*)(x + ulong(xrow_sm[m]) * p.x_stride + k0 + c4 * 4u)) : float4(0.0f);
            *((threadgroup half4*)(xs + m * 32u + c4 * 4u)) = half4(v);
        }
        if (w_live) {
            lowbit16h(bank, p, wrow, k0, kh_idx, wsm + n * 32u + kh_idx * 16u);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(wsm + n * 32u + kh_idx * 16u);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h); d4[2] = half4(0.0h); d4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live0) {
            mpp_tile rhs(wsm + sn * 32u, mpp_dims(32, 32), mpp_strides{1, 32});
            mpp_tile lhs0(xs + sm * 32u, mpp_dims(32, 16), mpp_strides{1, 32});
            product.run(lhs0, rhs, acc0);
            if (live1) {
                mpp_tile lhs1(xs + (sm + 16u) * 32u, mpp_dims(32, 16), mpp_strides{1, 32});
                product.run(lhs1, rhs, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0u || sg == 2u) {
        uint cn = (sg == 0u) ? 0u : 32u;
        if (live0) { acc0.store(mpp_out(cs + cn, mpp_dims(32, 16), mpp_strides{1, 64})); }
        if (live1) { acc1.store(mpp_out(cs + 16u * 64u + cn, mpp_dims(32, 16), mpp_strides{1, 64})); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 32u * 32u; i += 256u) {
        uint m = i >> 5, j = i & 31u;
        if (m0 + m < count && r0 + j < p.rows) {
            uint pr = order[start + m0 + m];
            float gv = cs[m * 64u + j], uv = cs[m * 64u + 32u + j];
            act[ulong(pr) * p.out_stride + r0 + j] = softcap(gv, p.gate_cap) * sigm(gv) * softcap(uv, p.up_cap);
        }
    }
    if (r0 + 32u < p.rows) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 1u || sg == 3u) {
            uint cn = (sg == 1u) ? 0u : 32u;
            if (live0) { acc0.store(mpp_out(cs + cn, mpp_dims(32, 16), mpp_strides{1, 64})); }
            if (live1) { acc1.store(mpp_out(cs + 16u * 64u + cn, mpp_dims(32, 16), mpp_strides{1, 64})); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = t; i < 32u * 32u; i += 256u) {
            uint m = i >> 5, j = i & 31u;
            if (m0 + m < count && r0 + 32u + j < p.rows) {
                uint pr = order[start + m0 + m];
                float gv = cs[m * 64u + j], uv = cs[m * 64u + 32u + j];
                act[ulong(pr) * p.out_stride + r0 + 32u + j] = softcap(gv, p.gate_cap) * sigm(gv) * softcap(uv, p.up_cap);
            }
        }
    }
    if (m0 + 32u < count) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 4u || sg == 6u) {
            uint cn = (sg == 4u) ? 0u : 32u;
            if (live0) { acc0.store(mpp_out(cs + cn, mpp_dims(32, 16), mpp_strides{1, 64})); }
            if (live1) { acc1.store(mpp_out(cs + 16u * 64u + cn, mpp_dims(32, 16), mpp_strides{1, 64})); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = t; i < 32u * 32u; i += 256u) {
            uint m = i >> 5, j = i & 31u;
            if (m0 + 32u + m < count && r0 + j < p.rows) {
                uint pr = order[start + m0 + 32u + m];
                float gv = cs[m * 64u + j], uv = cs[m * 64u + 32u + j];
                act[ulong(pr) * p.out_stride + r0 + j] = softcap(gv, p.gate_cap) * sigm(gv) * softcap(uv, p.up_cap);
            }
        }
        if (r0 + 32u < p.rows) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 5u || sg == 7u) {
                uint cn = (sg == 5u) ? 0u : 32u;
                if (live0) { acc0.store(mpp_out(cs + cn, mpp_dims(32, 16), mpp_strides{1, 64})); }
                if (live1) { acc1.store(mpp_out(cs + 16u * 64u + cn, mpp_dims(32, 16), mpp_strides{1, 64})); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = t; i < 32u * 32u; i += 256u) {
                uint m = i >> 5, j = i & 31u;
                if (m0 + 32u + m < count && r0 + 32u + j < p.rows) {
                    uint pr = order[start + m0 + 32u + m];
                    float gv = cs[m * 64u + j], uv = cs[m * 64u + 32u + j];
                    act[ulong(pr) * p.out_stride + r0 + 32u + j] = softcap(gv, p.gate_cap) * sigm(gv) * softcap(uv, p.up_cap);
                }
            }
        }
    }
}

kernel void moe_w2_mpp(
    device const uint* bank [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const uint* order [[buffer(2)]],
    device const uint* seg [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant MoeP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tgm[32 * 96]; // 12 KiB (<= 16 KiB for 2 TGs/core)
    threadgroup uint pr_sm[32];
    threadgroup half* xs = (threadgroup half*)tgm;
    threadgroup half* wsm = xs + 32 * 64;
    threadgroup float* cs = tgm;
    uint slot = g.z;
    if (slot >= seg[p.experts * 3u]) { return; }
    uint e = seg[slot * 3u], start = seg[slot * 3u + 1u], count = seg[slot * 3u + 2u];
    uint m0 = g.y * 32u, n0 = g.x * 64u;
    if (m0 >= count || n0 >= p.rows) { return; }
    if (t < 32u) { pr_sm[t] = (m0 + t < count) ? order[start + m0 + t] : 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sm = (sg / 2u) * 16u, sn = (sg % 2u) * 32u;
    bool live_sg = (m0 + sm) < count;
    mpp::tensor_ops::matmul2d<mpp_shape64, execution_simdgroup> product;
    auto acc = product.template get_destination_cooperative_tensor<mpp_tile, mpp_tile, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); i++) { acc[i] = 0.0f; }
    uint n = t / 2u, h = t % 2u;
    ulong wrow = ulong(e) * p.rows + n0 + n;
    for (uint k0 = 0u; k0 < p.k; k0 += 64u) {
        for (uint i = t; i < 32u * 16u; i += 128u) {
            uint m = i >> 4, c4 = i & 15u;
            float4 v = (m0 + m < count) ? *((device const float4*)(x + ulong(pr_sm[m]) * p.x_stride + k0 + c4 * 4u)) : float4(0.0f);
            *((threadgroup half4*)(xs + m * 64u + c4 * 4u)) = half4(v);
        }
        lowbit32h(bank, p, wrow, k0, h, wsm + n * 64u + h * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live_sg) {
            mpp_tile lhs(xs + sm * 64u, mpp_dims(64, 16), mpp_strides{1, 64});
            mpp_tile rhs(wsm + sn * 64u, mpp_dims(64, 32), mpp_strides{1, 64});
            product.run(lhs, rhs, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live_sg) {
        acc.store(mpp_out(cs + sm * 64u + sn, mpp_dims(32, 16), mpp_strides{1, 64}));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 32u * 64u; i += 128u) {
        uint m = i >> 6, nn = i & 63u;
        if (m0 + m < count) {
            y[ulong(pr_sm[m]) * p.out_stride + n0 + nn] = cs[i];
        }
    }
}

// 8-SG BM=64, BN=128, BK=32 (16 KiB smem <= 2 TGs/core, s32x32x32, uint4 loads,
// direct device float acc.store -> 2x fewer x DRAM loads, zero epilogue barriers;
// supports 64-row segment boundaries with zero overhead when both halves share x).
// Grid (ceil(rows / 128), ceil(nb / 64), 1), block 256.
kernel void q8_mpp(
    device const uchar* wq [[buffer(0)]], device const ushort* ws [[buffer(1)]],
    device const ushort* wb [[buffer(2)]], device const float* x0 [[buffer(3)]],
    device const float* x1 [[buffer(4)]], device const float* x2 [[buffer(5)]],
    device float* y [[buffer(6)]], constant GemvP& p [[buffer(7)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half xs[64 * 32];
    threadgroup half xs1[64 * 32];
    threadgroup half wsm[128 * 32];
    uint n0 = g.x * 128u, m0 = g.y * 64u;
    if (n0 >= p.rows || m0 >= p.nb) { return; }
    device const float* xb0 = n0 < p.seg1 ? x0 : (n0 < p.seg2 ? x1 : x2);
    uint n1 = n0 + 64u;
    device const float* xb1 = n1 < p.seg1 ? x0 : (n1 < p.seg2 ? x1 : x2);
    bool split_x = (n1 < p.rows) && (xb1 != xb0);
    uint sm = (sg >> 2) * 32u, sn = (sg & 3u) * 32u;
    threadgroup half* my_xs = (split_x && sn >= 64u) ? xs1 : xs;
    mpp::tensor_ops::matmul2d<mpp_shape32, execution_simdgroup> product;
    auto acc = product.template get_destination_cooperative_tensor<mpp_tile, mpp_tile, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); i++) { acc[i] = 0.0f; }
    uint groups = p.k / 64u;
    uint n = t >> 1, kh = (t & 1u) * 16u;
    ulong r = n0 + n;
    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        for (uint i = t; i < 64u * 8u; i += 256u) {
            uint m = i >> 3, c4 = i & 7u;
            float4 v = (m0 + m < p.nb) ? *((device const float4*)(xb0 + ulong(m0 + m) * p.x_stride + k0 + c4 * 4u)) : float4(0.0f);
            *((threadgroup half4*)(xs + m * 32u + c4 * 4u)) = half4(v);
        }
        if (split_x) {
            for (uint i = t; i < 64u * 8u; i += 256u) {
                uint m = i >> 3, c4 = i & 7u;
                float4 v = (m0 + m < p.nb) ? *((device const float4*)(xb1 + ulong(m0 + m) * p.x_stride + k0 + c4 * 4u)) : float4(0.0f);
                *((threadgroup half4*)(xs1 + m * 32u + c4 * 4u)) = half4(v);
            }
        }
        threadgroup half4* d4 = (threadgroup half4*)(wsm + n * 32u + kh);
        if (r < p.rows) {
            float sc = bf16f(ws[r * groups + (k0 >> 6)]);
            float bb = bf16f(wb[r * groups + (k0 >> 6)]);
            uint4 qw = *((device const uint4*)(wq + r * p.k + k0 + kh));
            d4[0] = half4(float4(as_type<uchar4>(qw.x)) * sc + bb);
            d4[1] = half4(float4(as_type<uchar4>(qw.y)) * sc + bb);
            d4[2] = half4(float4(as_type<uchar4>(qw.z)) * sc + bb);
            d4[3] = half4(float4(as_type<uchar4>(qw.w)) * sc + bb);
        } else {
            d4[0] = half4(0.0h); d4[1] = half4(0.0h); d4[2] = half4(0.0h); d4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            mpp_tile lhs(my_xs + sm * 32u, mpp_dims(32, 32), mpp_strides{1, 32});
            mpp_tile rhs(wsm + sn * 32u, mpp_dims(32, 32), mpp_strides{1, 32});
            product.run(lhs, rhs, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m0 + sm < p.nb && n0 + sn < p.rows) {
        auto out_t = tensor<device float, mpp_dims, tensor_inline>(
            y + ulong(m0 + sm) * p.y_stride + n0 + sn,
            mpp_dims(int(min(32u, p.rows - (n0 + sn))), int(min(32u, p.nb - (m0 + sm)))),
            mpp_strides{1, int(p.y_stride)});
        acc.store(out_t);
    }
}

// BM=32, BN=64, BK=64 (12 KiB smem, half the barriers; narrow rows < 512 or small nb).
kernel void bf16_mpp(
    device const ushort* w [[buffer(0)]], device const float* x0 [[buffer(1)]],
    device const float* x1 [[buffer(2)]], device const float* x2 [[buffer(3)]],
    device float* y [[buffer(4)]], constant GemvP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tgm[32 * 96]; // 12 KiB (<= 16 KiB for 2 TGs/core)
    threadgroup half* xs = (threadgroup half*)tgm;
    threadgroup half* wsm = xs + 32 * 64;
    threadgroup float* cs = tgm;
    uint n0 = g.x * 64u, m0 = g.y * 32u;
    if (n0 >= p.rows || m0 >= p.nb) { return; }
    ulong z = ulong(g.z);
    device const float* xb = (n0 < p.seg1 ? x0 : (n0 < p.seg2 ? x1 : x2)) + z * p.x_z;
    device const ushort* wz = w + z * p.w_z * p.k;
    device float* yz = y + z * p.y_z;
    uint sm = (sg / 2u) * 16u, sn = (sg % 2u) * 32u;
    mpp::tensor_ops::matmul2d<mpp_shape64, execution_simdgroup> product;
    auto acc = product.template get_destination_cooperative_tensor<mpp_tile, mpp_tile, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); i++) { acc[i] = 0.0f; }
    uint n = t >> 1, kh = (t & 1u) * 32u;
    ulong r = n0 + n;
    for (uint k0 = 0u; k0 < p.k; k0 += 64u) {
        for (uint i = t; i < 32u * 16u; i += 128u) {
            uint m = i >> 4, c4 = i & 15u;
            uint kk = k0 + c4 * 4u;
            float4 v = (m0 + m < p.nb && kk < p.k) ? *((device const float4*)(xb + ulong(m0 + m) * p.x_stride + kk)) : float4(0.0f);
            *((threadgroup half4*)(xs + m * 64u + c4 * 4u)) = half4(v);
        }
        threadgroup half4* d4 = (threadgroup half4*)(wsm + n * 64u + kh);
        if (r < p.rows && k0 + kh < p.k) {
            device const ushort4* wr = (device const ushort4*)(wz + r * p.k + k0 + kh);
            #pragma unroll
            for (uint q = 0u; q < 8u; q++) {
                ushort4 u = wr[q];
                d4[q] = half4(bf16f(u.x), bf16f(u.y), bf16f(u.z), bf16f(u.w));
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < 8u; q++) { d4[q] = half4(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            mpp_tile lhs(xs + sm * 64u, mpp_dims(64, 16), mpp_strides{1, 64});
            mpp_tile rhs(wsm + sn * 64u, mpp_dims(64, 32), mpp_strides{1, 64});
            product.run(lhs, rhs, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc.store(mpp_out(cs + sm * 64u + sn, mpp_dims(32, 16), mpp_strides{1, 64}));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 32u * 64u; i += 128u) {
        uint m = i >> 6, nn = i & 63u;
        if (m0 + m < p.nb && n0 + nn < p.rows) { yz[ulong(m0 + m) * p.y_stride + n0 + nn] = cs[i]; }
    }
}

// 8-SG BM=64, BN=128, BK=32 (12 KiB smem, s32x32x32, direct device float store)
// for wide BF16 projections (rows >= 512, nb >= 64). Grid (ceil(rows/128), ceil(nb/64), zs), block 256.
kernel void bf16_mpp_8sg(
    device const ushort* w [[buffer(0)]], device const float* x0 [[buffer(1)]],
    device const float* x1 [[buffer(2)]], device const float* x2 [[buffer(3)]],
    device float* y [[buffer(4)]], constant GemvP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half xs[64 * 32];
    threadgroup half wsm[128 * 32];
    uint n0 = g.x * 128u, m0 = g.y * 64u;
    if (n0 >= p.rows || m0 >= p.nb) { return; }
    ulong z = ulong(g.z);
    device const float* xb = (n0 < p.seg1 ? x0 : (n0 < p.seg2 ? x1 : x2)) + z * p.x_z;
    device const ushort* wz = w + z * p.w_z * p.k;
    device float* yz = y + z * p.y_z;
    uint sm = (sg >> 2) * 32u, sn = (sg & 3u) * 32u;
    mpp::tensor_ops::matmul2d<mpp_shape32, execution_simdgroup> product;
    auto acc = product.template get_destination_cooperative_tensor<mpp_tile, mpp_tile, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); i++) { acc[i] = 0.0f; }
    uint n = t >> 1, kh = (t & 1u) * 16u;
    ulong r = n0 + n;
    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        for (uint i = t; i < 64u * 8u; i += 256u) {
            uint m = i >> 3, c4 = i & 7u;
            float4 v = (m0 + m < p.nb) ? *((device const float4*)(xb + ulong(m0 + m) * p.x_stride + k0 + c4 * 4u)) : float4(0.0f);
            *((threadgroup half4*)(xs + m * 32u + c4 * 4u)) = half4(v);
        }
        threadgroup half4* d4 = (threadgroup half4*)(wsm + n * 32u + kh);
        if (r < p.rows) {
            device const ushort4* wr = (device const ushort4*)(wz + r * p.k + k0 + kh);
            #pragma unroll
            for (uint q = 0u; q < 4u; q++) {
                ushort4 u = wr[q];
                d4[q] = half4(bf16f(u.x), bf16f(u.y), bf16f(u.z), bf16f(u.w));
            }
        } else {
            d4[0] = half4(0.0h); d4[1] = half4(0.0h); d4[2] = half4(0.0h); d4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            mpp_tile lhs(xs + sm * 32u, mpp_dims(32, 32), mpp_strides{1, 32});
            mpp_tile rhs(wsm + sn * 32u, mpp_dims(32, 32), mpp_strides{1, 32});
            product.run(lhs, rhs, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m0 + sm < p.nb && n0 + sn < p.rows) {
        auto out_t = tensor<device float, mpp_dims, tensor_inline>(
            yz + ulong(m0 + sm) * p.y_stride + n0 + sn,
            mpp_dims(int(min(32u, p.rows - (n0 + sn))), int(min(32u, p.nb - (m0 + sm)))),
            mpp_strides{1, int(p.y_stride)});
        acc.store(out_t);
    }
}

// Loop-controller message gate on the matrix units: BK=64 (1 iteration for
// rank=64, 12 KiB smem), computes gain (32 cols) and forget (32 cols) for
// 32 rows via matmul2d, then out = inp * (1 - tanh(fo)) + msg * tanh(ga).
// Grid (ceil(hidden / 32), ceil(rows / 32), zs).
kernel void gate_combine_mpp(
    device const float* pair [[buffer(0)]],
    device const float* comp [[buffer(1)]],
    device const ushort* gain [[buffer(2)]],
    device const ushort* forget [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant GateP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tgm[32 * 96]; // 12 KiB
    threadgroup half* xs = (threadgroup half*)tgm;
    threadgroup half* wsm = xs + 32 * 64;
    threadgroup float* cs = tgm;
    uint i0 = g.x * 32u, m0 = g.y * 32u;
    if (i0 >= p.hidden || m0 >= p.rows) { return; }
    ulong z = ulong(g.z);
    uint sm = (sg / 2u) * 16u, sn = (sg % 2u) * 32u;
    mpp::tensor_ops::matmul2d<mpp_shape64, execution_simdgroup> product;
    auto acc = product.template get_destination_cooperative_tensor<mpp_tile, mpp_tile, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); i++) { acc[i] = 0.0f; }
    uint n = t >> 1, kh = (t & 1u) * 32u;
    uint wcol = n < 32u ? (i0 + n) : (i0 + n - 32u);
    device const ushort* wmat = (n < 32u ? gain : forget) + z * p.w_z;
    device const float* cz = comp + z * p.comp_z;
    for (uint k0 = 0u; k0 < p.rank; k0 += 64u) {
        for (uint i = t; i < 32u * 16u; i += 128u) {
            uint m = i >> 4, c4 = i & 15u;
            float4 v = float4(0.0f);
            if (m0 + m < p.rows) {
                uint kk = k0 + c4 * 4u;
                device const float* cp = cz + ulong(m0 + m) * p.rank;
                if (kk + 4u <= p.rank) {
                    v = *((device const float4*)(cp + kk));
                } else {
                    v = float4(
                        kk + 0u < p.rank ? cp[kk + 0u] : 0.0f,
                        kk + 1u < p.rank ? cp[kk + 1u] : 0.0f,
                        kk + 2u < p.rank ? cp[kk + 2u] : 0.0f,
                        kk + 3u < p.rank ? cp[kk + 3u] : 0.0f);
                }
            }
            *((threadgroup half4*)(xs + m * 64u + c4 * 4u)) = half4(v);
        }
        threadgroup half4* d4 = (threadgroup half4*)(wsm + n * 64u + kh);
        if (wcol < p.hidden && k0 + kh + 32u <= p.rank) {
            device const ushort4* wr = (device const ushort4*)(wmat + ulong(wcol) * p.rank + k0 + kh);
            #pragma unroll
            for (uint q = 0u; q < 8u; q++) {
                ushort4 u = wr[q];
                d4[q] = half4(bf16f(u.x), bf16f(u.y), bf16f(u.z), bf16f(u.w));
            }
        } else if (wcol < p.hidden) {
            device const ushort* wr = wmat + ulong(wcol) * p.rank;
            for (uint q = 0u; q < 8u; q++) {
                uint kk = k0 + kh + 4u * q;
                d4[q] = half4(
                    kk + 0u < p.rank ? bf16f(wr[kk + 0u]) : 0.0f,
                    kk + 1u < p.rank ? bf16f(wr[kk + 1u]) : 0.0f,
                    kk + 2u < p.rank ? bf16f(wr[kk + 2u]) : 0.0f,
                    kk + 3u < p.rank ? bf16f(wr[kk + 3u]) : 0.0f);
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < 8u; q++) { d4[q] = half4(0.0h); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            mpp_tile lhs(xs + sm * 64u, mpp_dims(64, 16), mpp_strides{1, 64});
            mpp_tile rhs(wsm + sn * 64u, mpp_dims(64, 32), mpp_strides{1, 64});
            product.run(lhs, rhs, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    acc.store(mpp_out(cs + sm * 64u + sn, mpp_dims(32, 16), mpp_strides{1, 64}));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 32u * 32u; i += 128u) {
        uint m = i >> 5, j = i & 31u;
        uint b = m0 + m, col = i0 + j;
        if (b < p.rows && col < p.hidden) {
            float ga = cs[m * 64u + j], fo = cs[m * 64u + 32u + j];
            device const float* pr = pair + z * p.pair_z + ulong(b) * p.pair_stride;
            out[z * p.out_z + ulong(b) * p.hidden + col] =
                pr[col] * (1.0f - precise::tanh(fo)) + pr[p.hidden + col] * precise::tanh(ga);
        }
    }
}

// Query-tiled Flash Attention core on M6 Dual Neural Accelerators:
// FUSED == false writes split partials `part`; FUSED == true (nsplit == 1)
// fuses sink softmax + sigmoid(gate) directly into `out`, skipping `part` and `attn_combine_gate`.
template <bool FUSED>
inline void attn_mpp_core(
    device const half* qh,
    device const uchar* kc,
    device const uchar* vc,
    device const float* rel,
    device float* part,
    device const float* sinkv,
    device const float* gate,
    device float* out,
    constant AttnP& p,
    constant CombineP* cp,
    threadgroup half* kv,
    threadgroup float* scores,
    uint3 g, uint t, uint nt, uint sg, uint lane)
{
    using namespace mpp::tensor_ops;
    constexpr int R = 64, RS = 16, W = 128, BK = 32, CH = 32;
    constexpr matmul2d_descriptor dot_shape(RS, BK, W, false, true, true);
    constexpr matmul2d_descriptor val_shape(
        RS, CH, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dot_shape, execution_simdgroup> dot;
    matmul2d<val_shape, execution_simdgroup> weighted;
    uint grp = p.heads / p.kvh;
    uint b0 = g.x * uint(R), s = g.y, h = g.z;
    if (h >= p.kvh || b0 >= p.rows || grp > 3u) { return; }
    uint my_j = sg >> 2;
    uint my_rg = sg & 3u;
    uint head = h * grp + my_j;
    uint rb0 = b0 + my_rg * uint(RS);
    bool sg_live = (my_j < grp) && (rb0 < p.rows);
    uint first = p.pos0 + b0, last = p.pos0 + min(b0 + uint(R), p.rows) - 1u;
    uint lo_t = (p.window > 0 && first + 1u > p.window) ? first + 1u - p.window : 0;
    uint lo = lo_t + s * p.chunk;
    uint hi = min(lo + p.chunk, last + 1u);
    uint rows_total = p.kvh * p.cap;
    using dev_half_t = tensor<device half, dextents<int, 2>, tensor_inline>;
    using tg_half_t = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    using tg_f32_t = tensor<threadgroup float, dextents<int, 2>, tensor_inline>;
    dev_half_t queries(
        (device half*)qh + ulong(sg_live ? rb0 : 0u) * p.q_stride + (sg_live ? head : 0u) * W,
        dextents<int, 2>(W, RS),
        array<int, 2>{1, int(p.q_stride)});
    tg_half_t keys(kv, dextents<int, 2>(W, BK), array<int, 2>{1, W});
    threadgroup float* sc_sg = scores + sg * uint(RS * BK);
    threadgroup half* pr_sg = (threadgroup half*)sc_sg;
    threadgroup float* prior_sg = sc_sg + 256u;
    tg_f32_t sc_t(sc_sg, dextents<int, 2>(BK, RS), array<int, 2>{1, BK});
    tg_half_t probs_t(pr_sg, dextents<int, 2>(BK, RS), array<int, 2>{1, BK});
    tg_half_t v0_t(kv + 0 * CH, dextents<int, 2>(CH, BK), array<int, 2>{1, W});
    tg_half_t v1_t(kv + 1 * CH, dextents<int, 2>(CH, BK), array<int, 2>{1, W});
    tg_half_t v2_t(kv + 2 * CH, dextents<int, 2>(CH, BK), array<int, 2>{1, W});
    tg_half_t v3_t(kv + 3 * CH, dextents<int, 2>(CH, BK), array<int, 2>{1, W});
    auto acc0 = weighted.template get_destination_cooperative_tensor<tg_half_t, tg_half_t, float>();
    auto acc1 = weighted.template get_destination_cooperative_tensor<tg_half_t, tg_half_t, float>();
    auto acc2 = weighted.template get_destination_cooperative_tensor<tg_half_t, tg_half_t, float>();
    auto acc3 = weighted.template get_destination_cooperative_tensor<tg_half_t, tg_half_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f; acc1[i] = 0.0f; acc2[i] = 0.0f; acc3[i] = 0.0f;
    }
    float my_peak = -INFINITY, my_den = 0.0f;
    uint sg_first = p.pos0 + rb0;
    uint sg_last = sg_live ? (p.pos0 + min(rb0 + uint(RS), p.rows) - 1u) : 0u;
    uint sg_start_max = (p.window > 0 && sg_last + 1u > p.window) ? sg_last + 1u - p.window : 0u;
    bool sg_full = (rb0 + uint(RS)) <= p.rows;
    for (uint k0 = lo; k0 < hi; k0 += uint(BK)) {
        if (p.q4 != 0) {
            for (uint i = t; i < uint(BK) * 16u; i += nt) {
                uint c = i >> 4, d8 = i & 15u, pp = k0 + c;
                half4 h0 = half4(0.0h), h1 = half4(0.0h);
                if (pp < hi) {
                    uint row = h * p.cap + (pp < p.cap ? pp : pp % p.cap), gi = d8 >> 3;
                    uint w = ((device const uint*)kc)[ulong(row) * 16u + d8];
                    uint sb = ((device const uint*)(kc + ulong(rows_total) * 64u))[ulong(row) * 2u + gi];
                    float sc = bf16f(ushort(sb & 0xffffu)), bi = bf16f(ushort(sb >> 16));
                    h0 = half4(float4(float(w & 15u), float((w >> 4) & 15u), float((w >> 8) & 15u), float((w >> 12) & 15u)) * sc + bi);
                    h1 = half4(float4(float((w >> 16) & 15u), float((w >> 20) & 15u), float((w >> 24) & 15u), float(w >> 28)) * sc + bi);
                }
                *((threadgroup half4*)(kv + c * W + d8 * 8u)) = h0;
                *((threadgroup half4*)(kv + c * W + d8 * 8u + 4u)) = h1;
            }
        } else {
            device const ushort* sc_all = (device const ushort*)(kc + ulong(rows_total) * 128u);
            device const ushort* bi_all = sc_all + ulong(rows_total) * 2u;
            for (uint i = t; i < uint(BK) * 32u; i += nt) {
                uint c = i >> 5, d4 = i & 31u, pp = k0 + c;
                half4 hv = half4(0.0h);
                if (pp < hi) {
                    uint row = h * p.cap + (pp < p.cap ? pp : pp % p.cap), gi = d4 >> 4;
                    uchar4 b = *((device const uchar4*)(kc + ulong(row) * 128u + d4 * 4u));
                    hv = half4(float4(b) * bf16f(sc_all[ulong(row) * 2u + gi]) + bf16f(bi_all[ulong(row) * 2u + gi]));
                }
                *((threadgroup half4*)(kv + c * W + d4 * 4u)) = hv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_live) {
            dot.run(queries, keys, sc_t);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            bool has_rel = (p.range > 0u) && (sg_first < k0 + uint(BK) + p.range - 1u);
            bool fast_blk = sg_full && (k0 >= sg_start_max) && (k0 + uint(BK) - 1u <= sg_first) && (k0 + uint(BK) <= hi) && !has_rel;
            uint pp = k0 + lane;
            float my_prev = 1.0f;
            if (fast_blk) {
                #pragma unroll
                for (uint r = 0; r < uint(RS); r++) {
                    float pk_old = simd_broadcast(my_peak, r);
                    float v = p.scale * sc_sg[r * uint(BK) + lane];
                    float pk = max(pk_old, simd_max(v));
                    float prev = isfinite(pk_old) ? exp(pk_old - pk) : 0.0f;
                    float wv = exp(v - pk);
                    pr_sg[r * uint(BK) + lane] = half(wv);
                    float ds = simd_sum(wv);
                    if (lane == r) { my_den = my_den * prev + ds; my_peak = pk; my_prev = prev; }
                }
            } else {
                #pragma unroll
                for (uint r = 0; r < uint(RS); r++) {
                    uint b = rb0 + r;
                    uint pos = p.pos0 + b;
                    uint start = (p.window > 0 && pos + 1u > p.window) ? pos + 1u - p.window : 0u;
                    float v = -INFINITY;
                    if (b < p.rows && pp >= start && pp <= pos && pp < hi) {
                        float bias = 0.0f;
                        if (has_rel) {
                            uint dist = pos - pp;
                            if (dist < p.range) { bias = rel[(ulong(b) * p.heads + head) * p.range + dist]; }
                        }
                        v = p.scale * sc_sg[r * uint(BK) + lane] + bias;
                    }
                    float pk_old = simd_broadcast(my_peak, r);
                    float pk = max(pk_old, simd_max(v));
                    float prev = isfinite(pk_old) ? exp(pk_old - pk) : 0.0f;
                    float wv = isfinite(v) ? exp(v - pk) : 0.0f;
                    pr_sg[r * uint(BK) + lane] = half(wv);
                    float ds = simd_sum(wv);
                    if (lane == r) { my_den = my_den * prev + ds; my_peak = pk; my_prev = prev; }
                }
            }
            if (lane < uint(RS)) { prior_sg[lane] = my_prev; }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                if (acc0.is_valid_element(i)) {
                    auto ids = acc0.get_multidimensional_index(i);
                    float pf = prior_sg[ids[1]];
                    acc0[i] *= pf; acc1[i] *= pf; acc2[i] *= pf; acc3[i] *= pf;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.q4 != 0) {
            for (uint i = t; i < uint(BK) * 16u; i += nt) {
                uint c = i >> 4, d8 = i & 15u, pp = k0 + c;
                half4 h0 = half4(0.0h), h1 = half4(0.0h);
                if (pp < hi) {
                    uint row = h * p.cap + (pp < p.cap ? pp : pp % p.cap), gi = d8 >> 3;
                    uint w = ((device const uint*)vc)[ulong(row) * 16u + d8];
                    uint sb = ((device const uint*)(vc + ulong(rows_total) * 64u))[ulong(row) * 2u + gi];
                    float sc = bf16f(ushort(sb & 0xffffu)), bi = bf16f(ushort(sb >> 16));
                    h0 = half4(float4(float(w & 15u), float((w >> 4) & 15u), float((w >> 8) & 15u), float((w >> 12) & 15u)) * sc + bi);
                    h1 = half4(float4(float((w >> 16) & 15u), float((w >> 20) & 15u), float((w >> 24) & 15u), float(w >> 28)) * sc + bi);
                }
                *((threadgroup half4*)(kv + c * W + d8 * 8u)) = h0;
                *((threadgroup half4*)(kv + c * W + d8 * 8u + 4u)) = h1;
            }
        } else {
            device const ushort* sc_all = (device const ushort*)(vc + ulong(rows_total) * 128u);
            device const ushort* bi_all = sc_all + ulong(rows_total) * 2u;
            for (uint i = t; i < uint(BK) * 32u; i += nt) {
                uint c = i >> 5, d4 = i & 31u, pp = k0 + c;
                half4 hv = half4(0.0h);
                if (pp < hi) {
                    uint row = h * p.cap + (pp < p.cap ? pp : pp % p.cap), gi = d4 >> 4;
                    uchar4 b = *((device const uchar4*)(vc + ulong(row) * 128u + d4 * 4u));
                    hv = half4(float4(b) * bf16f(sc_all[ulong(row) * 2u + gi]) + bf16f(bi_all[ulong(row) * 2u + gi]));
                }
                *((threadgroup half4*)(kv + c * W + d4 * 4u)) = hv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_live) {
            weighted.run(probs_t, v0_t, acc0);
            weighted.run(probs_t, v1_t, acc1);
            weighted.run(probs_t, v2_t, acc2);
            weighted.run(probs_t, v3_t, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg_live) {
        tg_f32_t out_ch(sc_sg, dextents<int, 2>(CH, RS), array<int, 2>{1, CH});
        if (FUSED) {
            float my_scale = 0.0f;
            if (lane < uint(RS)) {
                uint b = rb0 + lane;
                if (b < p.rows) {
                    float sink = sinkv[ulong(b) * cp->sink_stride + cp->sink_col + head];
                    float mx = max(sink, my_peak);
                    float den = precise::exp(sink - mx);
                    float f = 0.0f;
                    if (my_peak != -INFINITY) {
                        f = precise::exp(my_peak - mx);
                        den += my_den * f;
                    }
                    my_scale = f / den;
                }
            }
            bool g_vec4 = ((cp->gate_stride | cp->gate_col) & 3u) == 0u;
            #define STORE_FUSED_CH(acc_x, ch_off)                                                  \
                {                                                                                  \
                    (acc_x).store(out_ch);                                                         \
                    simdgroup_barrier(mem_flags::mem_threadgroup);                                 \
                    for (uint i = lane; i < uint(RS) * 8u; i += 32u) {                             \
                        uint r = i >> 3, d4 = i & 7u;                                              \
                        uint b = rb0 + r;                                                          \
                        float sc = simd_shuffle(my_scale, r);                                      \
                        if (b < p.rows) {                                                          \
                            float4 av = *((threadgroup float4*)(sc_sg + r * uint(CH) + d4 * 4u)) * sc; \
                            ulong gidx = ulong(b) * cp->gate_stride + cp->gate_col + head * 128u + (ch_off) + d4 * 4u; \
                            float4 gv = g_vec4                                                     \
                                ? *((device const float4*)(gate + gidx))                           \
                                : float4(gate[gidx], gate[gidx + 1u], gate[gidx + 2u], gate[gidx + 3u]); \
                            float4 sgv = float4(sigm(gv.x), sigm(gv.y), sigm(gv.z), sigm(gv.w));   \
                            *((device float4*)(out + ulong(b) * p.heads * 128u + head * 128u + (ch_off) + d4 * 4u)) = sgv * av; \
                        }                                                                          \
                    }                                                                              \
                    simdgroup_barrier(mem_flags::mem_threadgroup);                                 \
                }
            STORE_FUSED_CH(acc0, 0u)
            STORE_FUSED_CH(acc1, 32u)
            STORE_FUSED_CH(acc2, 64u)
            STORE_FUSED_CH(acc3, 96u)
            #undef STORE_FUSED_CH
        } else {
            #define STORE_CH(acc_x, ch_off)                                                        \
                {                                                                                  \
                    (acc_x).store(out_ch);                                                         \
                    simdgroup_barrier(mem_flags::mem_threadgroup);                                 \
                    for (uint i = lane; i < uint(RS) * 8u; i += 32u) {                             \
                        uint r = i >> 3, d4 = i & 7u;                                              \
                        uint b = rb0 + r;                                                          \
                        if (b < p.rows) {                                                          \
                            device float* o = part + ((ulong(b) * p.heads + head) * p.nsplit + s) * 132u; \
                            *((device float4*)(o + 4u + (ch_off) + d4 * 4u)) =                     \
                                *((threadgroup float4*)(sc_sg + r * uint(CH) + d4 * 4u));          \
                        }                                                                          \
                    }                                                                              \
                    simdgroup_barrier(mem_flags::mem_threadgroup);                                 \
                }
            STORE_CH(acc0, 0u)
            STORE_CH(acc1, 32u)
            STORE_CH(acc2, 64u)
            STORE_CH(acc3, 96u)
            #undef STORE_CH
            if (lane < uint(RS)) {
                uint b = rb0 + lane;
                if (b < p.rows) {
                    device float* o = part + ((ulong(b) * p.heads + head) * p.nsplit + s) * 132u;
                    o[0] = my_peak;
                    o[1] = my_den;
                }
            }
        }
    }
}

// Grid (ceil(rows / 64), nsplit, kvh), block 128 * grp.
kernel void attn_mpp(
    device const half* qh [[buffer(0)]],
    device const uchar* kc [[buffer(1)]],
    device const uchar* vc [[buffer(2)]],
    device const float* rel [[buffer(3)]],
    device float* part [[buffer(4)]],
    constant AttnP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint3 ntv [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half kv[32 * 128];
    threadgroup float scores[12 * 16 * 32];
    attn_mpp_core<false>(qh, kc, vc, rel, part, nullptr, nullptr, nullptr, p, nullptr, kv, scores, g, t, ntv.x, sg, lane);
}

// Single-split (nsplit == 1) fused Flash Attention + sink softmax + sigmoid(gate).
// Grid (ceil(rows / 64), 1, kvh), block 128 * grp.
kernel void attn_mpp_fused(
    device const half* qh [[buffer(0)]],
    device const uchar* kc [[buffer(1)]],
    device const uchar* vc [[buffer(2)]],
    device const float* rel [[buffer(3)]],
    device const float* sinkv [[buffer(4)]],
    device const float* gate [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant AttnP& p [[buffer(7)]],
    constant CombineP& cp [[buffer(8)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint3 ntv [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half kv[32 * 128];
    threadgroup float scores[12 * 16 * 32];
    attn_mpp_core<true>(qh, kc, vc, rel, nullptr, sinkv, gate, out, p, &cp, kv, scores, g, t, ntv.x, sg, lane);
}

// Decode and verify Q4 global attention on M6 Dual Neural Accelerators (CH=64,
// BK=32, parallel-SG softmax + fused V-load behind ONE barrier, bit-exact across
// rows=1 and rows=2..8 so greedy decode and speculative verify agree bit-for-bit).
template <uint MAX_SG>
inline void attn_rows_mpp_impl(
    device const float* q,
    device const uchar* kc,
    device const uchar* vc,
    device const float* rel,
    device float* part,
    constant AttnP& p,
    threadgroup half* qs,
    threadgroup half* kv,
    threadgroup float* scores,
    threadgroup float* peak_sm,
    threadgroup float* den_sm,
    threadgroup float* prior_sm,
    uint3 g, uint t, uint nt, uint sg, uint lane)
{
    using namespace mpp::tensor_ops;
    constexpr int RS = 16, W = 128, BK = 32, CH = 64;
    constexpr matmul2d_descriptor dot_shape(RS, BK, W, false, true, true);
    constexpr matmul2d_descriptor val_shape(
        RS, CH, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dot_shape, execution_simdgroup> dot_op;
    matmul2d<val_shape, execution_simdgroup> val_op;

    uint nsg = nt >> 5;
    uint grp = p.heads / p.kvh;
    // Grid covers splits s = 1..nsplit-1 (s = 0 stays exact-f32 via attn_rows
    // so short-context / attention-sink tokens remain f32 and every split s
    // uses the same kernel across rows=1 and rows=2..8).
    uint s = g.x + 1u, h = g.y;
    if (h >= p.kvh || s >= p.nsplit || grp == 0u) { return; }
    uint npairs = p.rows * grp;
    uint last = p.pos0 + p.rows - 1u;
    uint lo_t = (p.window > 0u && p.pos0 + 1u > p.window) ? p.pos0 + 1u - p.window : 0u;
    uint lo = (lo_t / p.chunk + s) * p.chunk;
    uint hi = min(lo + p.chunk, last + 1u);
    bool active = (sg < MAX_SG) && (sg * uint(RS) < npairs);
    uint total_rows = min(npairs, MAX_SG * uint(RS));

    for (uint i = t; i < MAX_SG * uint(RS) * 32u; i += nt) {
        uint c = i >> 5, d4 = i & 31u;
        half4 qh = half4(0.0h);
        if (c < npairs) {
            uint b = c / grp, j = c % grp;
            qh = half4(*((device const float4*)(q + ulong(b) * p.q_stride + (h * grp + j) * 128u + d4 * 4u)));
        }
        *((threadgroup half4*)(qs + c * 128u + d4 * 4u)) = qh;
    }
    if (t < MAX_SG * uint(RS)) {
        peak_sm[t] = -INFINITY;
        den_sm[t] = 0.0f;
        prior_sm[t] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using tg_half_t = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    using tg_f32_t = tensor<threadgroup float, dextents<int, 2>, tensor_inline>;
    tg_half_t q_t(qs + (active ? sg : 0u) * uint(RS * W), dextents<int, 2>(W, RS), array<int, 2>{1, W});
    tg_half_t k_t(kv, dextents<int, 2>(W, BK), array<int, 2>{1, W});
    threadgroup float* sc_sg = scores + (active ? sg : 0u) * uint(RS * BK);
    tg_f32_t sc_t(sc_sg, dextents<int, 2>(BK, RS), array<int, 2>{1, BK});
    threadgroup half* probs_all = (threadgroup half*)(scores + MAX_SG * uint(RS * BK));

    auto acc0 = val_op.template get_destination_cooperative_tensor<tg_half_t, tg_half_t, float>();
    auto acc1 = val_op.template get_destination_cooperative_tensor<tg_half_t, tg_half_t, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    uint rows_total = p.kvh * p.cap;
    device const uint2* kq2 = (device const uint2*)kc;
    device const uint2* ksb2 = (device const uint2*)(kc + ulong(rows_total) * 64u);
    device const uint2* vq2 = (device const uint2*)vc;
    device const uint2* vsb2 = (device const uint2*)(vc + ulong(rows_total) * 64u);
    uint max_start = (p.window > 0u && last + 1u > p.window) ? (last + 1u - p.window) : 0u;

    for (uint k0 = lo; k0 < hi; k0 += uint(BK)) {
        if (p.q4 != 0u) {
            for (uint i = t; i < uint(BK) * 8u; i += nt) {
                uint cc = i >> 3, u2 = i & 7u, gi = u2 >> 2, pp = k0 + cc;
                threadgroup half4* kd = (threadgroup half4*)(kv + cc * 128u + u2 * 16u);
                if (pp < hi) {
                    uint row = h * p.cap + (pp < p.cap ? pp : pp % p.cap);
                    uint2 kw = kq2[ulong(row) * 8u + u2], sb = ksb2[ulong(row)];
                    uint ks = (gi == 0u) ? sb.x : sb.y;
                    float ksc = bf16f(ushort(ks & 0xffffu)), kbi = bf16f(ushort(ks >> 16));
                    kd[0] = half4(float4(float(kw.x & 15u), float((kw.x >> 4) & 15u), float((kw.x >> 8) & 15u), float((kw.x >> 12) & 15u)) * ksc + kbi);
                    kd[1] = half4(float4(float((kw.x >> 16) & 15u), float((kw.x >> 20) & 15u), float((kw.x >> 24) & 15u), float(kw.x >> 28)) * ksc + kbi);
                    kd[2] = half4(float4(float(kw.y & 15u), float((kw.y >> 4) & 15u), float((kw.y >> 8) & 15u), float((kw.y >> 12) & 15u)) * ksc + kbi);
                    kd[3] = half4(float4(float((kw.y >> 16) & 15u), float((kw.y >> 20) & 15u), float((kw.y >> 24) & 15u), float(kw.y >> 28)) * ksc + kbi);
                } else {
                    kd[0] = 0.0h; kd[1] = 0.0h; kd[2] = 0.0h; kd[3] = 0.0h;
                }
            }
        } else {
            device const ushort* kscl = (device const ushort*)(kc + ulong(rows_total) * 128u);
            device const ushort* kbia = kscl + ulong(rows_total) * 2u;
            for (uint i = t; i < uint(BK) * 16u; i += nt) {
                uint cc = i >> 4, d8 = i & 15u, pp = k0 + cc;
                half4 k0h = 0.0h, k1h = 0.0h;
                if (pp < hi) {
                    uint row = h * p.cap + (pp < p.cap ? pp : pp % p.cap), gi = d8 >> 3;
                    device const uchar4* kq = (device const uchar4*)(kc + ulong(row) * 128u + d8 * 8u);
                    float ksc = bf16f(kscl[ulong(row) * 2u + gi]), kbi = bf16f(kbia[ulong(row) * 2u + gi]);
                    k0h = half4(float4(kq[0]) * ksc + kbi);
                    k1h = half4(float4(kq[1]) * ksc + kbi);
                }
                threadgroup half4* kd = (threadgroup half4*)(kv + cc * 128u + d8 * 8u);
                kd[0] = k0h; kd[1] = k1h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) { dot_op.run(q_t, k_t, sc_t); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (p.q4 != 0u) {
            for (uint i = t; i < uint(BK) * 8u; i += nt) {
                uint cc = i >> 3, u2 = i & 7u, gi = u2 >> 2, ppv = k0 + cc;
                threadgroup half4* vd = (threadgroup half4*)(kv + cc * 128u + u2 * 16u);
                if (ppv < hi) {
                    uint row = h * p.cap + (ppv < p.cap ? ppv : ppv % p.cap);
                    uint2 vw = vq2[ulong(row) * 8u + u2], sb = vsb2[ulong(row)];
                    uint vs = (gi == 0u) ? sb.x : sb.y;
                    float vsc = bf16f(ushort(vs & 0xffffu)), vbi = bf16f(ushort(vs >> 16));
                    vd[0] = half4(float4(float(vw.x & 15u), float((vw.x >> 4) & 15u), float((vw.x >> 8) & 15u), float((vw.x >> 12) & 15u)) * vsc + vbi);
                    vd[1] = half4(float4(float((vw.x >> 16) & 15u), float((vw.x >> 20) & 15u), float((vw.x >> 24) & 15u), float(vw.x >> 28)) * vsc + vbi);
                    vd[2] = half4(float4(float(vw.y & 15u), float((vw.y >> 4) & 15u), float((vw.y >> 8) & 15u), float((vw.y >> 12) & 15u)) * vsc + vbi);
                    vd[3] = half4(float4(float((vw.y >> 16) & 15u), float((vw.y >> 20) & 15u), float((vw.y >> 24) & 15u), float(vw.y >> 28)) * vsc + vbi);
                } else {
                    vd[0] = 0.0h; vd[1] = 0.0h; vd[2] = 0.0h; vd[3] = 0.0h;
                }
            }
        } else {
            device const ushort* vscl = (device const ushort*)(vc + ulong(rows_total) * 128u);
            device const ushort* vbia = vscl + ulong(rows_total) * 2u;
            for (uint i = t; i < uint(BK) * 16u; i += nt) {
                uint cc = i >> 4, d8 = i & 15u, ppv = k0 + cc;
                half4 v0h = 0.0h, v1h = 0.0h;
                if (ppv < hi) {
                    uint row = h * p.cap + (ppv < p.cap ? ppv : ppv % p.cap), gi = d8 >> 3;
                    device const uchar4* vq = (device const uchar4*)(vc + ulong(row) * 128u + d8 * 8u);
                    float vsc = bf16f(vscl[ulong(row) * 2u + gi]), vbi = bf16f(vbia[ulong(row) * 2u + gi]);
                    v0h = half4(float4(vq[0]) * vsc + vbi);
                    v1h = half4(float4(vq[1]) * vsc + vbi);
                }
                threadgroup half4* vd = (threadgroup half4*)(kv + cc * 128u + d8 * 8u);
                vd[0] = v0h; vd[1] = v1h;
            }
        }
        bool fast_tile = (k0 >= max_start) && (k0 + uint(BK) <= p.pos0) && (k0 + uint(BK) <= hi)
                      && (p.range == 0u || p.pos0 >= k0 + uint(BK) + p.range - 1u);
        uint pp = k0 + lane;
        if (fast_tile) {
            for (uint c = sg; c < total_rows; c += nsg) {
                float v = p.scale * scores[c * uint(BK) + lane];
                float pk_old = peak_sm[c];
                float pk = max(pk_old, simd_max(v));
                float prev = (pk_old == -INFINITY) ? 1.0f : precise::exp(pk_old - pk);
                float wv = precise::exp(v - pk);
                probs_all[c * uint(BK) + lane] = half(wv);
                float ds = simd_sum(wv);
                if (lane == 0u) {
                    den_sm[c] = den_sm[c] * prev + ds;
                    peak_sm[c] = pk;
                    prior_sm[c] = prev;
                }
            }
        } else {
            for (uint c = sg; c < total_rows; c += nsg) {
                uint rb = c / grp, rhead = h * grp + (c % grp), rpos = p.pos0 + rb;
                uint rstart = (p.window > 0u && rpos + 1u > p.window) ? (rpos + 1u - p.window) : 0u;
                float v = -INFINITY;
                if (pp >= rstart && pp <= rpos && pp < hi) {
                    uint dist = rpos - pp;
                    float bias = (dist < p.range) ? rel[(ulong(rb) * p.heads + rhead) * p.range + dist] : 0.0f;
                    v = p.scale * scores[c * uint(BK) + lane] + bias;
                }
                float pk_old = peak_sm[c];
                float pk = max(pk_old, simd_max(v));
                float prev = (pk == -INFINITY) ? 1.0f : precise::exp(pk_old - pk);
                float wv = (v == -INFINITY) ? 0.0f : precise::exp(v - pk);
                probs_all[c * uint(BK) + lane] = half(wv);
                float ds = simd_sum(wv);
                if (lane == 0u) {
                    den_sm[c] = den_sm[c] * prev + ds;
                    peak_sm[c] = pk;
                    prior_sm[c] = prev;
                }
            }
        }
        for (uint c = total_rows + sg; c < MAX_SG * uint(RS); c += nsg) {
            probs_all[c * uint(BK) + lane] = 0.0h;
            if (lane == 0u) { prior_sm[c] = 1.0f; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            uint base_c = sg * uint(RS);
            float my_pr = (lane < uint(RS)) ? prior_sm[base_c + lane] : 1.0f;
            if (simd_any(my_pr != 1.0f)) {
                #pragma unroll
                for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                    if (acc0.is_valid_element(i)) {
                        auto ids = acc0.get_multidimensional_index(i);
                        float pf = prior_sm[base_c + ids[1]];
                        acc0[i] *= pf;
                        acc1[i] *= pf;
                    }
                }
            }
            tg_half_t pr_sg_t(probs_all + base_c * uint(BK), dextents<int, 2>(BK, RS), array<int, 2>{1, BK});
            tg_half_t v0_t(kv + 0 * CH, dextents<int, 2>(CH, BK), array<int, 2>{1, W});
            tg_half_t v1_t(kv + 1 * CH, dextents<int, 2>(CH, BK), array<int, 2>{1, W});
            val_op.run(pr_sg_t, v0_t, acc0);
            val_op.run(pr_sg_t, v1_t, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) { return; }
    uint nlive = min(uint(RS), npairs - sg * uint(RS));
    threadgroup float* out_sm = (threadgroup float*)(kv + sg * 16u * 64u * 2u);
    tg_f32_t out_t(out_sm, dextents<int, 2>(CH, RS), array<int, 2>{1, CH});
    for (uint ch = 0u; ch < 2u; ch++) {
        if (ch == 0u) { acc0.store(out_t); } else { acc1.store(out_t); }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < nlive; r++) {
            uint c = sg * uint(RS) + r;
            uint ob = c / grp, oh = h * grp + (c % grp);
            device float* o = part + ((ulong(ob) * p.heads + oh) * p.nsplit + s) * 132u;
            o[4u + ch * 64u + lane] = out_sm[r * 64u + lane];
            o[4u + ch * 64u + 32u + lane] = out_sm[r * 64u + 32u + lane];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane < nlive) {
        uint c = sg * uint(RS) + lane;
        uint ob = c / grp, oh = h * grp + (c % grp);
        device float* o = part + ((ulong(ob) * p.heads + oh) * p.nsplit + s) * 132u;
        o[0] = peak_sm[c];
        o[1] = den_sm[c];
    }
}

// 1-active-SG MPP decode/verify attention for npairs <= 16 (128 threads, 15 KiB TG).
kernel void attn_rows_mpp_1sg(
    device const float* q [[buffer(0)]],
    device const uchar* kc [[buffer(1)]],
    device const uchar* vc [[buffer(2)]],
    device const float* rel [[buffer(3)]],
    device float* part [[buffer(4)]],
    constant AttnP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint3 ntv [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half qs[16 * 128];
    threadgroup half kv[32 * 128];
    threadgroup float scores[16 * 32 + 16 * 16];
    threadgroup float pk[16], dn[16], pr[16];
    attn_rows_mpp_impl<1>(q, kc, vc, rel, part, p, qs, kv, scores, pk, dn, pr, g, t, ntv.x, sg, lane);
}

// 2-active-SG MPP decode/verify attention for npairs <= 32 (256 threads, 22 KiB TG).
kernel void attn_rows_mpp_2sg(
    device const float* q [[buffer(0)]],
    device const uchar* kc [[buffer(1)]],
    device const uchar* vc [[buffer(2)]],
    device const float* rel [[buffer(3)]],
    device float* part [[buffer(4)]],
    constant AttnP& p [[buffer(5)]],
    uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint3 ntv [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half qs[32 * 128];
    threadgroup half kv[32 * 128];
    threadgroup float scores[2 * 16 * 32 + 2 * 16 * 16];
    threadgroup float pk[32], dn[32], pr[32];
    attn_rows_mpp_impl<2>(q, kc, vc, rel, part, p, qs, kv, scores, pk, dn, pr, g, t, ntv.x, sg, lane);
}
";
