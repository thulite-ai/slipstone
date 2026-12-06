//! The `dspark` drafter's kernels in MSL, compiled after the engine's
//! [`super::msl::SOURCE`] as one library (they use its helpers: `bf16f`,
//! `f2bf`, `tg_sum`, `sigm`), with fast math off. Every kernel takes its
//! shape as one `constant` parameter struct of 32-bit words (the builders
//! in [`super::dspark`]) and indexes only inside the extents those words
//! give; `super::tests_source` checks the entries and struct lengths on
//! any host, `super::tests_dspark` each kernel against its `f64` reference
//! on the device.
//!
//! - `ds_gemv_*` and `ds_gemm_*` (`q8`, `q4k`, `q6k`, `f32`): `y[b][r] =
//!   W[r] . x[b] (+ bias[r]) (+ add[b][r])` over a GGUF tensor's own blocks
//!   (`Q8_0`, `Q4_K`, `Q6_K` or `F32` rows, dequantized as ggml does; `Q8_0`
//!   and `Q6_K` blocks padded at load to 4-byte alignment): one SIMD-group
//!   a row for one row of `x`, the SIMD-group matrices for up to eight.
//! - `ds_mix_rms`: the drafter's tap mixes (three target arena rows and
//!   the final hidden row, four weights a mix), each RMS normed.
//! - `ds_qk_rope`: per-head RMS norm, then `NeoX` `RoPE` at an absolute
//!   position, its angle from two host-built `f64` tables (`pos mod 1024`
//!   and `pos / 1024`) joined by the angle-sum rule.
//! - `ds_kv_store`, `ds_attn`: the drafter's f32 ring caches and attention
//!   over the last `window` positions with no causal mask (the block's own
//!   rows attend each other), in one pass of four SIMD-groups a head and row.
//! - `ds_resid`, `ds_silu_mul`, `ds_copy`: the bf16-stored residual
//!   `bf16(x) + y`, `silu(g) u`, a row copy.
//! - `ds_markov_prep`, `ds_markov_gate`: the selector's joint input
//!   `(state, w1[token], row, feature)` and its recurrent gates.
#![forbid(unsafe_code)]

/// Every kernel entry of [`DSPARK_SOURCE`], in source order.
pub const DSPARK_ENTRIES: &[&str] = &[
    "ds_gemv_q8",
    "ds_gemm_q8",
    "ds_gemv_q4k",
    "ds_gemm_q4k",
    "ds_gemv_q6k",
    "ds_gemm_q6k",
    "ds_gemv_f32",
    "ds_gemm_f32",
    "ds_mix_rms",
    "ds_qk_rope",
    "ds_kv_store",
    "ds_attn",
    "ds_resid",
    "ds_silu_mul",
    "ds_copy",
    "ds_markov_prep",
    "ds_markov_gate",
];

/// The drafter's kernels (after the engine's source, whose helpers they use).
pub const DSPARK_SOURCE: &str = r"
// ==== the dspark drafter ====

inline float ds_f16(device const uchar* p) { return float(as_type<half>(ushort(ushort(p[0]) | (ushort(p[1]) << 8)))); }

struct DsGemvP { uint rows; uint k; uint nb; uint x_stride; uint y_stride; uint has_bias; uint has_add; uint add_stride; };

// A GGML row's blocks as the drafter holds them (repacked at load so every
// field is 4-byte aligned): Q8_0 in 36-byte blocks (f16 d, two pad bytes,
// 32 int8), Q4_K in its own 144-byte super-blocks of 256 (f16 d and dmin,
// twelve bytes of 6-bit scales and minimums, 128 of nibbles), Q6_K in
// 212-byte super-blocks (128 low nibbles, 64 bytes of high pairs, sixteen
// int8 scales, f16 d, two pad bytes), F32. Dequantized as ggml does.
inline void ds_q4k_scale_min(uint j, device const uchar* q, thread uint& sc, thread uint& m) {
    if (j < 4) {
        sc = q[j] & 63u; m = q[j + 4] & 63u;
    } else {
        sc = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template <uint KIND>
inline ulong ds_row_bytes(uint k) {
    if (KIND == 0) { return ulong(k / 32) * 36; }
    if (KIND == 1) { return ulong(k / 256) * 144; }
    if (KIND == 2) { return ulong(k / 256) * 212; }
    return ulong(k) * 4;
}

inline float4 ds_nib(uint v, uint shift, float a, float b) {
    return float4(float((v >> shift) & 0xFu), float((v >> (shift + 8)) & 0xFu),
                  float((v >> (shift + 16)) & 0xFu), float((v >> (shift + 24)) & 0xFu)) * a - b;
}

// The 16 weights from kidx (a multiple of 16) of a row, into w[0..4].
template <uint KIND>
inline void ds_deq16(device const uchar* row, uint kidx, thread float4* w) {
    if (KIND == 0) {
        device const uchar* blk = row + (kidx / 32) * 36;
        float d = ds_f16(blk);
        device const char4* q = (device const char4*)(blk + 4 + (kidx % 32));
        for (uint i = 0; i < 4; i++) { w[i] = float4(q[i]) * d; }
    } else if (KIND == 1) {
        device const uchar* sb = row + (kidx / 256) * 144;
        uint n = kidx % 256, sub = n / 32;
        float d = ds_f16(sb), dmin = ds_f16(sb + 2);
        uint sc, m;
        ds_q4k_scale_min(sub, sb + 4, sc, m);
        float d1 = d * float(sc), m1 = dmin * float(m);
        uint4 q = *((device const uint4*)(sb + 16 + (sub / 2) * 32 + (n % 32)));
        uint shift = (sub & 1u) * 4u;
        w[0] = ds_nib(q.x, shift, d1, m1);
        w[1] = ds_nib(q.y, shift, d1, m1);
        w[2] = ds_nib(q.z, shift, d1, m1);
        w[3] = ds_nib(q.w, shift, d1, m1);
    } else if (KIND == 2) {
        device const uchar* sb = row + (kidx / 256) * 212;
        uint n = kidx % 256, sub = n / 32, l0 = n % 32;
        uint n128 = sub / 4, quarter = sub % 4;
        // Super-blocks are 212 bytes (4 mod 16): 4-byte aligned packed loads.
        uint4 ql = uint4(*((device const packed_uint4*)(sb + 64 * n128 + 32 * (quarter & 1u) + l0)));
        uint4 qh = uint4(*((device const packed_uint4*)(sb + 128 + 32 * n128 + l0)));
        float d = ds_f16(sb + 208);
        float sc = d * float(((device const char*)(sb + 192))[n / 16]);
        uint lo_shift = quarter >= 2 ? 4u : 0u, hi_shift = 2u * quarter;
        uint lw[4] = {ql.x, ql.y, ql.z, ql.w};
        uint hw[4] = {qh.x, qh.y, qh.z, qh.w};
        for (uint i = 0; i < 4; i++) {
            float4 v;
            for (uint e = 0; e < 4; e++) {
                uint lo = (lw[i] >> (8 * e + lo_shift)) & 0xFu;
                uint hi = (hw[i] >> (8 * e + hi_shift)) & 3u;
                v[e] = float(int(lo | (hi << 4)) - 32);
            }
            w[i] = v * sc;
        }
    } else {
        device const float4* f = (device const float4*)((device const float*)(row) + kidx);
        for (uint i = 0; i < 4; i++) { w[i] = f[i]; }
    }
}

// One row's sum over its 16-weight pieces, a lane each, for nb rows of x
// (a single row in practice): grid (ceil(rows / 8)), 256 threads, one
// SIMD-group a row r.
template <uint KIND>
inline void ds_gemv_impl(
    device const uchar* w, device const float* x, device float* y,
    device const float* bias, device const float* add,
    constant DsGemvP& p, uint gx, uint sg, uint lane)
{
    uint r = gx * 8 + sg;
    if (r >= p.rows) { return; }
    device const uchar* row = w + ulong(r) * ds_row_bytes<KIND>(p.k);
    uint pieces = p.k / 16;
    for (uint b = 0; b < p.nb; b++) {
        device const float4* xv = (device const float4*)(x + ulong(b) * p.x_stride);
        float acc = 0.0f;
        for (uint c = lane; c < pieces; c += 32) {
            float4 wv[4];
            ds_deq16<KIND>(row, c * 16, wv);
            acc += dot(wv[0], xv[c * 4]) + dot(wv[1], xv[c * 4 + 1])
                 + dot(wv[2], xv[c * 4 + 2]) + dot(wv[3], xv[c * 4 + 3]);
        }
        float v = simd_sum(acc);
        if (lane == 0) {
            if (p.has_bias != 0) { v += bias[r]; }
            if (p.has_add != 0) { v += add[ulong(b) * p.add_stride + r]; }
            y[ulong(b) * p.y_stride + r] = v;
        }
    }
}

// Up to eight rows of x on the SIMD-group matrices: grid (ceil(rows /
// 32)), 128 threads, each SIMD-group its own 8 weight rows with no
// threadgroup barrier: per step of 64 weights its lanes dequantize those
// rows' weights (16 a lane) and stage x's rows (16 values a lane) in its
// own corner of threadgroup memory, then multiply the 8 x 8 tiles.
template <uint KIND>
inline void ds_gemm_impl(
    device const uchar* w, device const float* x, device float* y,
    device const float* bias, device const float* add,
    constant DsGemvP& p, uint gx, uint sg, uint lane,
    threadgroup float* ws_all, threadgroup float* xs_all)
{
    uint r0 = gx * 32 + sg * 8;
    if (r0 >= p.rows) { return; }
    threadgroup float* ws = ws_all + sg * 8 * 64;
    threadgroup float* xs = xs_all + sg * 8 * 64;
    // After the K loop the result tile goes over this SIMD-group's own
    // weight tile (no other SIMD-group reads it), so the kernel's static
    // threadgroup memory stays within half the device's (shader validation
    // doubles it).
    threadgroup float* cs = ws;
    uint nb = min(p.nb, 8u);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint rr = lane / 4, seg = (lane % 4) * 16;
    bool live = r0 + rr < p.rows;
    device const uchar* row = w + ulong(live ? r0 + rr : r0) * ds_row_bytes<KIND>(p.k);
    bool xlive = rr < nb;
    device const float* xrow = x + ulong(xlive ? rr : 0) * p.x_stride;
    threadgroup float4* wdst = (threadgroup float4*)(ws + rr * 64 + seg);
    threadgroup float4* xdst = (threadgroup float4*)(xs + rr * 64 + seg);
    for (uint k0 = 0; k0 < p.k; k0 += 64) {
        bool kin = k0 + seg < p.k;
        if (live && kin) {
            float4 wv[4];
            ds_deq16<KIND>(row, k0 + seg, wv);
            for (uint i = 0; i < 4; i++) { wdst[i] = wv[i]; }
        } else {
            for (uint i = 0; i < 4; i++) { wdst[i] = float4(0.0f); }
        }
        if (xlive && kin) {
            device const float4* xv = (device const float4*)(xrow + k0 + seg);
            for (uint i = 0; i < 4; i++) { xdst[i] = xv[i]; }
        } else {
            for (uint i = 0; i < 4; i++) { xdst[i] = float4(0.0f); }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_float8x8 a, bm;
            simdgroup_load(a, xs + kk, 64);
            simdgroup_load(bm, ws + kk, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, bm, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, cs, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64; i += 32) {
        uint m = i / 8, n = i % 8, r = r0 + n;
        if (m < nb && r < p.rows) {
            float v = cs[i];
            if (p.has_bias != 0) { v += bias[r]; }
            if (p.has_add != 0) { v += add[ulong(m) * p.add_stride + r]; }
            y[ulong(m) * p.y_stride + r] = v;
        }
    }
}

#define DS_GEMV(NAME, GEMM, KIND) \
kernel void NAME( \
    device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]], device const float* bias [[buffer(3)]], \
    device const float* add [[buffer(4)]], constant DsGemvP& p [[buffer(5)]], \
    uint gx [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ ds_gemv_impl<KIND>(w, x, y, bias, add, p, gx, sg, lane); } \
kernel void GEMM( \
    device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]], device const float* bias [[buffer(3)]], \
    device const float* add [[buffer(4)]], constant DsGemvP& p [[buffer(5)]], \
    uint gx [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tgm[2 * 4 * 8 * 64]; \
    ds_gemm_impl<KIND>(w, x, y, bias, add, p, gx, sg, lane, tgm, tgm + 4 * 8 * 64); \
}

DS_GEMV(ds_gemv_q8, ds_gemm_q8, 0)
DS_GEMV(ds_gemv_q4k, ds_gemm_q4k, 1)
DS_GEMV(ds_gemv_q6k, ds_gemm_q6k, 2)
DS_GEMV(ds_gemv_f32, ds_gemm_f32, 3)

struct DsMixP {
    uint hidden; uint rows; uint tap0; uint tap1; uint tap2; uint row_stride;
    uint out_mix; uint out_row; float eps;
};

// Grid (rows, mixes), 256 threads: out[j][t] = rmsnorm(mixw[4j] tap0[t] +
// mixw[4j+1] tap1[t] + mixw[4j+2] tap2[t] + mixw[4j+3] hid[t]) * norms[j];
// tap i of row t at arena[tap_i + t row_stride], hid at hid[t hidden].
kernel void ds_mix_rms(
    device const float* arena [[buffer(0)]],
    device const float* hid [[buffer(1)]],
    device const float* mixw [[buffer(2)]],
    device const float* norms [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant DsMixP& p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float sh[32];
    uint b = g.x, j = g.y;
    if (b >= p.rows) { return; }
    float w0 = mixw[4 * j], w1 = mixw[4 * j + 1], w2 = mixw[4 * j + 2], w3 = mixw[4 * j + 3];
    ulong rb = ulong(b) * p.row_stride;
    float v[16];
    float ss = 0.0f;
    for (uint i = 0; i < 16; i++) {
        uint c = t + 256 * i;
        float x = 0.0f;
        if (c < p.hidden) {
            x = w0 * arena[p.tap0 + rb + c] + w1 * arena[p.tap1 + rb + c]
              + w2 * arena[p.tap2 + rb + c] + w3 * hid[ulong(b) * p.hidden + c];
        }
        v[i] = x;
        ss += x * x;
    }
    float inv = 1.0f / precise::sqrt(tg_sum(ss, sh, sg, lane, nsg) / float(p.hidden) + p.eps);
    device float* o = out + ulong(j) * p.out_mix + ulong(b) * p.out_row;
    for (uint i = 0; i < 16; i++) {
        uint c = t + 256 * i;
        if (c < p.hidden) { o[c] = v[i] * inv * norms[j * p.hidden + c]; }
    }
}

struct DsRopeP { uint heads; uint rows; uint x_stride; uint pos0; uint hi_len; float eps; };

// Grid (heads, rows), 128 threads, in place: x[b][h] = rope(rmsnorm(x[b][h])
// * w, pos0 + b), NeoX pairs (d, d + 64); cos and sin of the angle at
// position p = 1024 q + r from lo[r][d] and hi[q][d] (each (cos, sin)).
kernel void ds_qk_rope(
    device float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float2* lo [[buffer(2)]],
    device const float2* hi [[buffer(3)]],
    constant DsRopeP& p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float sh[32];
    threadgroup float vv[128];
    uint h = g.x, b = g.y;
    if (h >= p.heads || b >= p.rows) { return; }
    device float* row = x + ulong(b) * p.x_stride + h * 128;
    float v = row[t];
    float ss = tg_sum(v * v, sh, sg, lane, nsg);
    v = v * (1.0f / precise::sqrt(ss / 128.0f + p.eps)) * w[t];
    vv[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = p.pos0 + b;
    uint d = t % 64;
    uint q = min(pos / 1024, p.hi_len - 1); // ROPE_LO, the low table's span
    float2 a = lo[(pos % 1024) * 64 + d]; // ROPE_LO, the low table's span
    float2 c = hi[q * 64 + d];
    float cs = c.x * a.x - c.y * a.y;
    float sn = c.y * a.x + c.x * a.y;
    float x0 = vv[d], x1 = vv[d + 64];
    row[t] = t < 64 ? x0 * cs - x1 * sn : x1 * cs + x0 * sn;
}

struct DsStoreP { uint kvh; uint rows; uint k_stride; uint v_stride; uint cap; uint pos0; };

// Grid (kvh, rows), 128 threads: K and V rows into the f32 rings
// ([kvh][cap][128]) at slot (pos0 + b) mod cap.
kernel void ds_kv_store(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device float* kc [[buffer(2)]],
    device float* vc [[buffer(3)]],
    constant DsStoreP& p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    uint h = g.x, b = g.y;
    if (h >= p.kvh || b >= p.rows) { return; }
    ulong at = (ulong(h) * p.cap + (p.pos0 + b) % p.cap) * 128 + t;
    kc[at] = k[ulong(b) * p.k_stride + h * 128 + t];
    vc[at] = v[ulong(b) * p.v_stride + h * 128 + t];
}

struct DsAttnP { uint heads; uint kvh; uint cap; uint start; uint end; uint rows; uint q_stride; float scale; };

// Grid (heads, rows), 128 threads (four SIMD-groups, each a quarter of the
// positions; a lane holds four of the 128 dimensions): softmax(scale q.k)
// over positions start .. end of the rings, no mask, the four partial
// softmaxes merged at the end.
kernel void ds_attn(
    device const float* q [[buffer(0)]],
    device const float* kc [[buffer(1)]],
    device const float* vc [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant DsAttnP& p [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm[4];
    threadgroup float sl[4];
    threadgroup float4 sacc[4][32];
    uint h = g.x, b = g.y;
    if (h >= p.heads || b >= p.rows) { return; }
    uint kv = h / (p.heads / p.kvh);
    float4 qv = ((device const float4*)(q + ulong(b) * p.q_stride + h * 128))[lane];
    device const float4* kb = (device const float4*)(kc + ulong(kv) * p.cap * 128);
    device const float4* vb = (device const float4*)(vc + ulong(kv) * p.cap * 128);
    float m = -INFINITY, l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint pp = p.start + sg; pp < p.end; pp += 4) {
        uint slot = pp % p.cap;
        float s = p.scale * simd_sum(dot(qv, kb[slot * 32 + lane]));
        float mn = max(m, s);
        float corr = precise::exp(m - mn), e = precise::exp(s - mn);
        l = l * corr + e;
        acc = acc * corr + e * vb[slot * 32 + lane];
        m = mn;
    }
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    sacc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float mt = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float lt = 0.0f;
        float4 at = float4(0.0f);
        for (uint s = 0; s < 4; s++) {
            float f = isfinite(sm[s]) ? precise::exp(sm[s] - mt) : 0.0f;
            lt += sl[s] * f;
            at += sacc[s][lane] * f;
        }
        ((device float4*)(out + ulong(b) * p.q_stride + h * 128))[lane] = lt > 0.0f ? at / lt : float4(0.0f);
    }
}

struct DsEwP { uint n; };

// out[i] = bf16(x[i]) + y[i] (round to nearest even).
kernel void ds_resid(
    device const float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant DsEwP& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) { return; }
    out[i] = bf16f(f2bf(x[i])) + y[i];
}

// out[i] = silu(g[i]) u[i].
kernel void ds_silu_mul(
    device const float* gt [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant DsEwP& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) { return; }
    float v = gt[i];
    out[i] = v * sigm(v) * u[i];
}

// out[i] = x[i].
kernel void ds_copy(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant DsEwP& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) { return; }
    out[i] = x[i];
}

struct DsPrepP { uint rank; uint width; uint at; uint kind; uint vocab; };

// One threadgroup: out = (state, w1[toks[at]], xn[(at + 1) width ..], feat),
// w1's row (rank wide) dequantized from its GGML blocks (kind 0 Q8_0, 1
// Q4_K, 2 Q6_K, 3 F32); a token past the vocabulary reads row 0.
kernel void ds_markov_prep(
    device const float* state [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uint* toks [[buffer(2)]],
    device const float* xn [[buffer(3)]],
    device const float* feat [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant DsPrepP& p [[buffer(6)]],
    uint t [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]])
{
    uint tok = toks[p.at];
    tok = tok < p.vocab ? tok : 0u;
    for (uint i = t; i < p.rank; i += nt) { out[i] = state[i]; }
    for (uint j = t; j < p.rank / 16; j += nt) {
        float4 wv[4];
        if (p.kind == 0) {
            ds_deq16<0>(w1 + ulong(tok) * ds_row_bytes<0>(p.rank), j * 16, wv);
        } else if (p.kind == 1) {
            ds_deq16<1>(w1 + ulong(tok) * ds_row_bytes<1>(p.rank), j * 16, wv);
        } else if (p.kind == 2) {
            ds_deq16<2>(w1 + ulong(tok) * ds_row_bytes<2>(p.rank), j * 16, wv);
        } else {
            ds_deq16<3>(w1 + ulong(tok) * ds_row_bytes<3>(p.rank), j * 16, wv);
        }
        for (uint i = 0; i < 4; i++) {
            for (uint e = 0; e < 4; e++) { out[p.rank + j * 16 + 4 * i + e] = wv[i][e]; }
        }
    }
    for (uint i = t; i < p.width; i += nt) {
        out[2 * p.rank + i] = xn[ulong(p.at + 1) * p.width + i];
        out[2 * p.rank + p.width + i] = feat[i];
    }
}

struct DsGateP { uint rank; };

// state = keep state + (1 - keep) update, latent = tanh(g[2 rank + j]):
// keep = sigmoid(g[j]), update = tanh(g[rank + j]).
kernel void ds_markov_gate(
    device const float* gt [[buffer(0)]],
    device float* state [[buffer(1)]],
    device float* latent [[buffer(2)]],
    constant DsGateP& p [[buffer(3)]],
    uint j [[thread_position_in_grid]])
{
    if (j >= p.rank) { return; }
    float keep = sigm(gt[j]);
    float upd = precise::tanh(gt[p.rank + j]);
    state[j] = keep * state[j] + (1.0f - keep) * upd;
    latent[j] = precise::tanh(gt[2 * p.rank + j]);
}
";
