//! The `inkling2v` vision tower's kernels (`inkling2::metal::vision`),
//! compiled after the engine's text ([`super::msl::SOURCE`]) so they share
//! its tiled-product helpers (`mma_tile`, `store_tile`) and reductions:
//!
//! - `vs_gemm_bf16` and `vs_gemm_f32`: `Y[m][n] = sum_k X[m][k] W[n][k]`
//!   on the f32 SIMD-group matrices (32 x 64 tiles, `k` a multiple of 32),
//!   batched over `grid.z` by element strides, each with one epilogue:
//!   `alpha acc + bias`, its erf-GELU, a residual `y += (acc + bias) ls`,
//!   or `acc + bias + aux` (the patch embedding's position rows).
//! - `vs_layer_norm`: ggml's `norm` then `* w + b`, a row a threadgroup.
//! - `vs_qkv_post`: the fused Q, K, V rows split into heads, Q and K turned
//!   by the 2D `RoPE` (the first half of a head by the column, the second
//!   by the row, adjacent pairs, the angles from the host's table), V
//!   transposed for the probabilities' product.
//! - `vs_softmax`: a chunk of score rows, padding columns zeroed.
//! - `vs_merge`: the class token dropped and each `m x m` window's patches
//!   concatenated.
#![forbid(unsafe_code)]

/// The entries [`VISION_SOURCE`] defines.
pub const VISION_ENTRIES: &[&str] = &[
    "vs_gemm_bf16",
    "vs_gemm_f32",
    "vs_layer_norm",
    "vs_qkv_post",
    "vs_softmax",
    "vs_merge",
];

/// The tower's kernels (after the engine's source, whose helpers they use).
pub const VISION_SOURCE: &str = r"
// ==== the inkling2v vision tower ====

// Numerical Recipes' erfc fit (fractional error below 1.2e-7), as the host
// reference's erf; ggml's gelu_erf.
inline float vs_erf(float x) {
    float z = fabs(x);
    float t = 1.0f / (1.0f + 0.5f * z);
    float poly = -z * z - 1.26551223f
        + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f + t * (-0.18628806f
        + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f
        + t * 0.17087277f))))))));
    float erfc = t * precise::exp(poly);
    return x >= 0.0f ? 1.0f - erfc : erfc - 1.0f;
}

inline float vs_gelu(float x) { return 0.5f * x * (1.0f + vs_erf(x * 0.70710678118654752f)); }

inline float vs_w(device const ushort* w, ulong i) { return bf16f(w[i]); }
inline float vs_w(device const float* w, ulong i) { return w[i]; }

struct VsGemmP {
    uint rows; uint k; uint nb; uint x_stride; uint y_stride;
    uint w_z; uint x_z; uint y_z; uint mode; uint has_bias; float alpha;
};

// Grid (ceil(rows / 64), ceil(nb / 32), batches), 128 threads; x rows and
// offsets 16-byte aligned. Modes: 0 y = alpha acc + bias; 1 y =
// gelu(alpha acc + bias); 2 y += (alpha acc + bias) aux[n]; 3 y = alpha acc
// + bias + aux[m y_stride + n].
#define VS_GEMM(NAME, WT) \
kernel void NAME( \
    device const WT* w [[buffer(0)]], device const float* x [[buffer(1)]], \
    device float* y [[buffer(2)]], device const float* bias [[buffer(3)]], \
    device const float* aux [[buffer(4)]], constant VsGemmP& p [[buffer(5)]], \
    uint3 g [[threadgroup_position_in_grid]], \
    uint t [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup float tgm[32 * 32 + 64 * 32]; \
    threadgroup float* xs = tgm; \
    threadgroup float* wsm = tgm + 32 * 32; \
    threadgroup float* cs = tgm; \
    uint n0 = g.x * 64, m0 = g.y * 32; \
    if (n0 >= p.rows || m0 >= p.nb) { return; } \
    w += ulong(g.z) * p.w_z; x += ulong(g.z) * p.x_z; y += ulong(g.z) * p.y_z; \
    simdgroup_float8x8 acc[2][4]; \
    for (uint i = 0; i < 2; i++) { for (uint j = 0; j < 4; j++) { acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); } } \
    uint sm = (sg / 2) * 16, sn = (sg % 2) * 32; \
    for (uint k0 = 0; k0 < p.k; k0 += 32) { \
        for (uint i = t; i < 32 * 8; i += 128) { \
            uint m = i / 8, c4 = i % 8; \
            float4 v = m0 + m < p.nb ? *((device const float4*)(x + ulong(m0 + m) * p.x_stride + k0 + c4 * 4)) : float4(0.0f); \
            *((threadgroup float4*)(xs + m * 32 + c4 * 4)) = v; \
        } \
        { \
            uint n = t / 2, kh = (t % 2) * 16; \
            ulong r = n0 + n; \
            for (uint j = 0; j < 16; j++) { \
                wsm[n * 32 + kh + j] = r < p.rows ? vs_w(w, r * p.k + k0 + kh + j) : 0.0f; \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        mma_tile(xs, wsm, sm, sn, acc); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    store_tile(cs, sm, sn, acc); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint i = t; i < 32 * 64; i += 128) { \
        uint m = i / 64, n = i % 64; \
        if (m0 + m >= p.nb || n0 + n >= p.rows) { continue; } \
        float v = p.alpha * cs[i] + (p.has_bias != 0 ? bias[n0 + n] : 0.0f); \
        ulong at = ulong(m0 + m) * p.y_stride + n0 + n; \
        if (p.mode == 1) { y[at] = vs_gelu(v); } \
        else if (p.mode == 2) { y[at] += v * aux[n0 + n]; } \
        else if (p.mode == 3) { y[at] = v + aux[at]; } \
        else { y[at] = v; } \
    } \
}

VS_GEMM(vs_gemm_bf16, ushort)
VS_GEMM(vs_gemm_f32, float)

struct VsNormP { uint d; uint rows; float eps; };

// Grid rows, 256 threads, d at most 4096: y = (x - mean) / sqrt(var + eps)
// * w + b (in place allowed: a row is read whole before it is written).
kernel void vs_layer_norm(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* b [[buffer(3)]],
    constant VsNormP& p [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float sh[32];
    if (r >= p.rows) { return; }
    device const float* row = x + ulong(r) * p.d;
    float v[16];
    float s = 0.0f;
    for (uint i = 0; i < 16; i++) {
        uint c = t + 256 * i;
        v[i] = c < p.d ? row[c] : 0.0f;
        s += v[i];
    }
    float mean = tg_sum(s, sh, sg, lane, nsg) / float(p.d);
    float q = 0.0f;
    for (uint i = 0; i < 16; i++) {
        uint c = t + 256 * i;
        float e = c < p.d ? v[i] - mean : 0.0f;
        q += e * e;
    }
    float inv = 1.0f / precise::sqrt(tg_sum(q, sh, sg, lane, nsg) / float(p.d) + p.eps);
    device float* o = y + ulong(r) * p.d;
    for (uint i = 0; i < 16; i++) {
        uint c = t + 256 * i;
        if (c < p.d) { o[c] = (v[i] - mean) * inv * w[c] + b[c]; }
    }
}

struct VsQkvP { uint d; uint heads; uint n; uint n_pad; uint pairs; };

// Grid (heads, n_pad), d / heads threads (a multiple of 32): qkv rows (3 d
// wide, biases added) into q and k ([heads][n_pad][hd], RoPE'd) and vt
// ([heads][hd][n_pad]), whose padding columns n .. n_pad are zeroed (a
// reused scratch keeps no earlier image's values there). Dimension j of a
// half (column half first) pairs with j ^ 1, turned by table[pos][j / 2] =
// (cos, sin) at the token's column (first half) or row (second) position.
kernel void vs_qkv_post(
    device const float* qkv [[buffer(0)]],
    device const uint2* pos [[buffer(1)]],
    device const float2* table [[buffer(2)]],
    device float* q [[buffer(3)]],
    device float* k [[buffer(4)]],
    device float* vt [[buffer(5)]],
    constant VsQkvP& p [[buffer(6)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    uint nt = p.d / p.heads;
    uint h = g.x, tok = g.y;
    if (h >= p.heads || tok >= p.n_pad) { return; }
    if (tok >= p.n) {
        vt[(ulong(h) * nt + t) * p.n_pad + tok] = 0.0f;
        return;
    }
    device const float* row = qkv + ulong(tok) * 3 * p.d + h * nt;
    float qv = row[t], kv = row[p.d + t], vv = row[2 * p.d + t];
    uint half_ = nt / 2;
    uint j = t % half_;
    uint2 pp = pos[tok];
    float2 cs = table[(t < half_ ? pp.x : pp.y) * p.pairs + j / 2];
    float qo = simd_shuffle_xor(qv, 1), ko = simd_shuffle_xor(kv, 1);
    bool even = (j & 1u) == 0u;
    float qr = even ? qv * cs.x - qo * cs.y : qo * cs.y + qv * cs.x;
    float kr = even ? kv * cs.x - ko * cs.y : ko * cs.y + kv * cs.x;
    ulong at = (ulong(h) * p.n_pad + tok) * nt + t;
    q[at] = qr;
    k[at] = kr;
    vt[(ulong(h) * nt + t) * p.n_pad + tok] = vv;
}

struct VsSoftP { uint n; uint n_pad; uint rows; uint head_stride; };

// Grid (rows, heads), 256 threads: s[h][r][0 .. n) to its softmax, columns
// n .. n_pad to zero.
kernel void vs_softmax(
    device float* s [[buffer(0)]],
    constant VsSoftP& p [[buffer(1)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint nsg [[simdgroups_per_threadgroup]])
{
    threadgroup float sh[32];
    if (g.x >= p.rows) { return; }
    device float* row = s + ulong(g.y) * p.head_stride + ulong(g.x) * p.n_pad;
    float m = -INFINITY;
    for (uint j = t; j < p.n; j += 256) { m = max(m, row[j]); }
    m = tg_max(m, sh, sg, lane, nsg);
    float l = 0.0f;
    for (uint j = t; j < p.n; j += 256) { l += precise::exp(row[j] - m); }
    float inv = 1.0f / tg_sum(l, sh, sg, lane, nsg);
    for (uint j = t; j < p.n_pad; j += 256) {
        row[j] = j < p.n ? precise::exp(row[j] - m) * inv : 0.0f;
    }
}

struct VsMergeP { uint d; uint gw; uint mw; uint m; uint tokens; };

// Grid (tokens, m * m), 256 threads: out[t][(dy m + dx) d + e] = x[1 + (ty
// m + dy) gw + tx m + dx][e].
kernel void vs_merge(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant VsMergeP& p [[buffer(2)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]])
{
    if (g.x >= p.tokens || g.y >= p.m * p.m) { return; }
    uint ty = g.x / p.mw, tx = g.x % p.mw, dy = g.y / p.m, dx = g.y % p.m;
    ulong src = (1 + ulong(ty * p.m + dy) * p.gw + tx * p.m + dx) * p.d;
    ulong dst = (ulong(g.x) * p.m * p.m + g.y) * p.d;
    for (uint e = t; e < p.d; e += 256) { out[dst + e] = x[src + e]; }
}
";
