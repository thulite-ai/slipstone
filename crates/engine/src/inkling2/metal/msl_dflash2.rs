//! Direct Metal Shading Language (MSL) kernels for the NVFP4
//! **`DFlash2`** speculative drafter (`MTLMathModeSafe`, fast-math off,
//! zero atomics).
#![forbid(unsafe_code)]

/// Declared kernel entry points in [`DFLASH2_SOURCE`].
pub const DFLASH2_ENTRIES: &[&str] = &[
    "df2_slice_q8_head",
    "df2_gather_taps",
    "df2_nvfp4_gemm",
    "df2_nvfp4_sgh16",
    "df2_bf16_gemm",
    "df2_rmsnorm_add",
    "df2_conv",
    "df2_ctx_kv",
    "df2_block_qkv",
    "df2_attend",
    "df2_attend_tile",
    "df2_silu_mul",
    "df2_topk16",
    "df2_walk",
];

/// Declared Metal 4 matrix-unit kernel entry points in [`DFLASH2_MPP_SOURCE`].
pub const DFLASH2_MPP_ENTRIES: &[&str] = &["df2_nvfp4_mpp"];

/// Standalone MSL source for the NVFP4 `DFlash2` drafter.
pub const DFLASH2_SOURCE: &str = r"#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Df2SliceQ8P {
    uint n;
    uint k;
    uint vocab;
};

struct Df2TapP {
    uint hidden;
    uint max_rows;
    uint rows;
    uint row_off;
    uint slot0;
    uint slot1;
    uint slot2;
};

struct Df2Nvfp4P {
    uint rows;
    uint k;
    uint m;
    uint y_stride;
    float global_scale;
};

struct Df2Bf16P {
    uint rows;
    uint k;
    uint m;
};

struct Df2NormP {
    uint hidden;
    uint rows;
    uint add_resid;
    float eps;
};

struct Df2ConvP {
    uint hidden;
    uint rows;
    uint block;
    uint groups;
    uint side;
};

struct Df2CtxKvP {
    uint rows;
    uint kv_heads;
    uint pos0;
    uint ring;
    float eps;
    float theta;
};

struct Df2BlockQkvP {
    uint rows;
    uint q_heads;
    uint kv_heads;
    uint pos0;
    float eps;
    float theta;
};

struct Df2AttendP {
    uint rows;
    uint q_heads;
    uint kv_heads;
    uint anchor;
    uint ctx_len;
    uint window;
    uint ring;
    float scale;
};

struct Df2SiluP {
    uint count;
};

struct Df2TopkP {
    uint rows;
    uint n;
    uint k;
};

struct Df2WalkP {
    uint slots;
    uint rank;
    uint top;
    uint vocab;
    float softcap;
};

constant half DF2_E2M1_LUT[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
   -0.0h,-0.5h,-1.0h,-1.5h,-2.0h,-3.0h,-4.0h,-6.0h
};

inline half4 df2_unpack4_lut(uint w, half sc) {
    return half4(
        DF2_E2M1_LUT[w & 0xFu],
        DF2_E2M1_LUT[(w >> 4) & 0xFu],
        DF2_E2M1_LUT[(w >> 8) & 0xFu],
        DF2_E2M1_LUT[(w >> 12) & 0xFu]
    ) * sc;
}

// Branchless 3-op E2M1 -> IEEE half decode (zero constant-buffer LUT indexing).
inline half df2_e2m1_h(uint nib) {
    uint m = nib & 7u;
    uint h = (m < 2u) ? (m * 0x3800u) : (0x3800u + (m << 9));
    return as_type<half>(ushort(h | ((nib & 8u) << 12)));
}

inline half4 df2_unpack4_h(uint w, half sc) {
    return half4(
        df2_e2m1_h(w & 0xFu),
        df2_e2m1_h((w >> 4) & 0xFu),
        df2_e2m1_h((w >> 8) & 0xFu),
        df2_e2m1_h((w >> 12) & 0xFu)
    ) * sc;
}

inline float4 df2_unpack4_f(uint w) {
    return float4(
        float(df2_e2m1_h(w & 0xFu)),
        float(df2_e2m1_h((w >> 4) & 0xFu)),
        float(df2_e2m1_h((w >> 8) & 0xFu)),
        float(df2_e2m1_h((w >> 12) & 0xFu))
    );
}

inline float df2_bf16f(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float df2_e4m3_f32(uchar b) {
    uint mag = uint(b & 0x7Fu);
    uint sgn = uint(b & 0x80u) << 8;
    uint h = (mag == 127u) ? (sgn | 0x7E00u) : (sgn | (mag << 7));
    return float(as_type<half>(ushort(h))) * 256.0f;
}

inline float df2_sum8(float v) {
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// 0) df2_slice_q8_head: gather N shortlist rows from target q8_0 lm_head into a
//    compact [N, k] q8_0 matrix on GPU (zero host copies).
//    Grid: (n, 1, 1), block: (256, 1, 1).
kernel void df2_slice_q8_head(
    device const uchar* src_q [[buffer(0)]],
    device const ushort* src_s [[buffer(1)]],
    device const ushort* src_b [[buffer(2)]],
    device const uint* ids [[buffer(3)]],
    device uchar* dst_q [[buffer(4)]],
    device ushort* dst_s [[buffer(5)]],
    device ushort* dst_b [[buffer(6)]],
    constant Df2SliceQ8P& p [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (r >= p.n) { return; }
    uint id = ids[r];
    if (id >= p.vocab) { id = 0u; }
    const uint k16 = p.k >> 4;
    device const uint4* sq = (device const uint4*)(src_q + ulong(id) * ulong(p.k));
    device uint4* dq = (device uint4*)(dst_q + ulong(r) * ulong(p.k));
    for (uint i = tid; i < k16; i += 256u) {
        dq[i] = sq[i];
    }
    const uint groups = p.k >> 6;
    const ulong sg_off = ulong(id) * ulong(groups);
    const ulong dg_off = ulong(r) * ulong(groups);
    for (uint g = tid; g < groups; g += 256u) {
        dst_s[dg_off + g] = src_s[sg_off + g];
        dst_b[dg_off + g] = src_b[sg_off + g];
    }
}

// 1) df2_gather_taps: gather [slot0, slot1, slot2] from arena + hfin into [rows, 4 * hidden].
//    Grid: (ceil(hidden / 256), rows, 1), block: (256, 1, 1).
kernel void df2_gather_taps(
    device const float* arena [[buffer(0)]],
    device const float* hfin [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Df2TapP& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c = tg.x * 256u + tid;
    const uint r = tg.y;
    if (c >= p.hidden || r >= p.rows) { return; }
    const uint src_r = p.row_off + r;
    const ulong dst = ulong(r) * ulong(4u * p.hidden);
    const ulong s0 = (ulong(p.slot0) * ulong(p.max_rows) + ulong(src_r)) * ulong(p.hidden) + ulong(c);
    const ulong s1 = (ulong(p.slot1) * ulong(p.max_rows) + ulong(src_r)) * ulong(p.hidden) + ulong(c);
    const ulong s2 = (ulong(p.slot2) * ulong(p.max_rows) + ulong(src_r)) * ulong(p.hidden) + ulong(c);
    const ulong s3 = ulong(src_r) * ulong(p.hidden) + ulong(c);
    out[dst + ulong(c)] = arena[s0];
    out[dst + ulong(p.hidden + c)] = arena[s1];
    out[dst + ulong(2u * p.hidden + c)] = arena[s2];
    out[dst + ulong(3u * p.hidden + c)] = hfin[s3];
}

// 2) df2_nvfp4_gemm: Y[0..m, r] = W_nvfp4[r, :] @ X[0..m, :].
//    8-thread quarter-SIMD-group per output row, 16 rows per threadgroup
//    (zero barriers, zero smem, 100% SIMD util on 2304/6912/9216, hoisted sc).
//    Grid: (ceil(rows / 16), 1, 1), block: (128, 1, 1).
kernel void df2_nvfp4_gemm(
    device const uint* packed [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Df2Nvfp4P& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint qsg = (sg << 2) | (lane >> 3);
    const uint ql = lane & 7u;
    const uint r = tg.x * 16u + qsg;
    if (r >= p.rows || p.m == 0u) { return; }
    const uint ng = p.k >> 4;
    const ulong w_row = ulong(r) * ulong(p.k >> 3);
    const ulong s_row = ulong(r) * ulong(ng);
    const ulong k_u = ulong(p.k);

    for (uint b0 = 0u; b0 < p.m; b0 += 8u) {
        const uint m = min(8u, p.m - b0);
        device const float4* x0 = (device const float4*)(x + ulong(b0) * k_u);
        device const float4* x1 = (device const float4*)(x + ulong(b0 + min(1u, m - 1u)) * k_u);
        device const float4* x2 = (device const float4*)(x + ulong(b0 + min(2u, m - 1u)) * k_u);
        device const float4* x3 = (device const float4*)(x + ulong(b0 + min(3u, m - 1u)) * k_u);
        device const float4* x4 = (device const float4*)(x + ulong(b0 + min(4u, m - 1u)) * k_u);
        device const float4* x5 = (device const float4*)(x + ulong(b0 + min(5u, m - 1u)) * k_u);
        device const float4* x6 = (device const float4*)(x + ulong(b0 + min(6u, m - 1u)) * k_u);
        device const float4* x7 = (device const float4*)(x + ulong(b0 + min(7u, m - 1u)) * k_u);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (uint g = ql; g < ng; g += 8u) {
            const float sc = df2_e4m3_f32(scales[s_row + g]) * p.global_scale;
            const uint2 w = *((device const uint2*)(packed + w_row + (g << 1)));
            const float4 v0 = df2_unpack4_f(w.x);
            const float4 v1 = df2_unpack4_f(w.x >> 16);
            const float4 v2 = df2_unpack4_f(w.y);
            const float4 v3 = df2_unpack4_f(w.y >> 16);
            const uint c4 = g << 2;
            #define DF2_FP4_ACC(xp, av) { \
                (av) += sc * ((dot(v0, (xp)[c4]) + dot(v1, (xp)[c4 + 1u])) \
                            + (dot(v2, (xp)[c4 + 2u]) + dot(v3, (xp)[c4 + 3u]))); \
            }
            if (m == 8u) {
                DF2_FP4_ACC(x0, a0)
                DF2_FP4_ACC(x1, a1)
                DF2_FP4_ACC(x2, a2)
                DF2_FP4_ACC(x3, a3)
                DF2_FP4_ACC(x4, a4)
                DF2_FP4_ACC(x5, a5)
                DF2_FP4_ACC(x6, a6)
                DF2_FP4_ACC(x7, a7)
            } else if (m == 7u) {
                DF2_FP4_ACC(x0, a0)
                DF2_FP4_ACC(x1, a1)
                DF2_FP4_ACC(x2, a2)
                DF2_FP4_ACC(x3, a3)
                DF2_FP4_ACC(x4, a4)
                DF2_FP4_ACC(x5, a5)
                DF2_FP4_ACC(x6, a6)
            } else {
                DF2_FP4_ACC(x0, a0)
                if (m > 1u) { DF2_FP4_ACC(x1, a1) }
                if (m > 2u) { DF2_FP4_ACC(x2, a2) }
                if (m > 3u) { DF2_FP4_ACC(x3, a3) }
                if (m > 4u) { DF2_FP4_ACC(x4, a4) }
                if (m > 5u) { DF2_FP4_ACC(x5, a5) }
            }
            #undef DF2_FP4_ACC
        }

        const ulong y_base = ulong(b0) * ulong(p.y_stride) + ulong(r);
        const ulong ys = ulong(p.y_stride);
        float s0 = df2_sum8(a0); if (ql == 0u) { y[y_base] = s0; }
        if (m > 1u) { float s1 = df2_sum8(a1); if (ql == 0u) { y[y_base + ys] = s1; } }
        if (m > 2u) { float s2 = df2_sum8(a2); if (ql == 0u) { y[y_base + 2ul * ys] = s2; } }
        if (m > 3u) { float s3 = df2_sum8(a3); if (ql == 0u) { y[y_base + 3ul * ys] = s3; } }
        if (m > 4u) { float s4 = df2_sum8(a4); if (ql == 0u) { y[y_base + 4ul * ys] = s4; } }
        if (m > 5u) { float s5 = df2_sum8(a5); if (ql == 0u) { y[y_base + 5ul * ys] = s5; } }
        if (m > 6u) { float s6 = df2_sum8(a6); if (ql == 0u) { y[y_base + 6ul * ys] = s6; } }
        if (m > 7u) { float s7 = df2_sum8(a7); if (ql == 0u) { y[y_base + 7ul * ys] = s7; } }
    }
}

// 2b) df2_nvfp4_sgh16: simdgroup_half8x8 -> float8x8 fallback for m >= 3 (k % 64 == 0).
//     BM=8, BN=64, BK=64 (9 KiB smem), 4 SGs each 8x16, zero LUT.
//     Grid: (ceil(rows / 64), 1, 1), block: (128, 1, 1).
kernel void df2_nvfp4_sgh16(
    device const uint* packed [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Df2Nvfp4P& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half xs[8 * 64];
    threadgroup half wsm[64 * 64];
    threadgroup float cs[8 * 64];
    const uint n0 = tg.x * 64u;
    if (n0 >= p.rows || p.m == 0u) { return; }
    const uint ng = p.k >> 4;
    const uint w_stride = p.k >> 3;
    const uint r_loc = tid >> 1;
    const uint half_k = tid & 1u;
    const uint r = n0 + r_loc;
    const bool valid_r = r < p.rows;
    const ulong w_base = ulong(r) * ulong(w_stride);
    const ulong s_base = ulong(r) * ulong(ng);
    for (uint b0 = 0u; b0 < p.m; b0 += 8u) {
        const uint m = min(8u, p.m - b0);
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < p.k; k0 += 64u) {
            {
                const uint xm = tid >> 4;
                const uint xc4 = tid & 15u;
                float4 xv = (xm < m)
                    ? *((device const float4*)(x + ulong(b0 + xm) * ulong(p.k) + k0 + xc4 * 4u))
                    : float4(0.0f);
                *((threadgroup half4*)(xs + xm * 64u + xc4 * 4u)) = half4(xv);
            }
            threadgroup half4* dst4 = (threadgroup half4*)(wsm + r_loc * 64u + half_k * 32u);
            if (valid_r) {
                const uint g0 = (k0 >> 4) + half_k * 2u;
                const half sc0 = half(df2_e4m3_f32(scales[s_base + g0]) * p.global_scale);
                const half sc1 = half(df2_e4m3_f32(scales[s_base + g0 + 1u]) * p.global_scale);
                const uint4 wq = *((device const uint4*)(packed + w_base + (g0 << 1)));
                dst4[0] = df2_unpack4_h(wq.x, sc0);
                dst4[1] = df2_unpack4_h(wq.x >> 16, sc0);
                dst4[2] = df2_unpack4_h(wq.y, sc0);
                dst4[3] = df2_unpack4_h(wq.y >> 16, sc0);
                dst4[4] = df2_unpack4_h(wq.z, sc1);
                dst4[5] = df2_unpack4_h(wq.z >> 16, sc1);
                dst4[6] = df2_unpack4_h(wq.w, sc1);
                dst4[7] = df2_unpack4_h(wq.w >> 16, sc1);
            } else {
                for (uint j = 0u; j < 8u; ++j) { dst4[j] = half4(0.0h); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint sn = sg * 16u;
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a, b0m, b1m;
                simdgroup_load(a, xs + kk, 64);
                simdgroup_load(b0m, wsm + sn * 64u + kk, 64, ulong2(0, 0), true);
                simdgroup_load(b1m, wsm + (sn + 8u) * 64u + kk, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a, b0m, acc0);
                simdgroup_multiply_accumulate(acc1, a, b1m, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint sn = sg * 16u;
        simdgroup_store(acc0, cs + sn, 64);
        simdgroup_store(acc1, cs + sn + 8u, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < m * 64u; i += 128u) {
            const uint rm = i >> 6;
            const uint rn = i & 63u;
            if (n0 + rn < p.rows) {
                y[ulong(b0 + rm) * ulong(p.y_stride) + ulong(n0 + rn)] = cs[rm * 64u + rn];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 3) df2_bf16_gemm: Y[0..m, r] = W_bf16[r, :] @ X[0..m, :].
//    One SIMD-group per output row, 4 rows per threadgroup (zero barriers, zero smem),
//    ushort4/float4 loads when k % 4 == 0, scalar accumulators.
//    Grid: (ceil(rows / 4), 1, 1), block: (128, 1, 1).
kernel void df2_bf16_gemm(
    device const ushort* w_bf16 [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Df2Bf16P& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint r = tg.x * 4u + sg;
    if (r >= p.rows || p.m == 0u) { return; }
    const ulong w_row = ulong(r) * ulong(p.k);
    const ulong k_u = ulong(p.k);

    for (uint b0 = 0u; b0 < p.m; b0 += 8u) {
        const uint m = min(8u, p.m - b0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        if ((p.k & 3u) == 0u) {
            const uint k4 = p.k >> 2;
            device const ushort4* wr4 = (device const ushort4*)(w_bf16 + w_row);
            device const float4* x0 = (device const float4*)(x + ulong(b0) * k_u);
            device const float4* x1 = (device const float4*)(x + ulong(b0 + min(1u, m - 1u)) * k_u);
            device const float4* x2 = (device const float4*)(x + ulong(b0 + min(2u, m - 1u)) * k_u);
            device const float4* x3 = (device const float4*)(x + ulong(b0 + min(3u, m - 1u)) * k_u);
            device const float4* x4 = (device const float4*)(x + ulong(b0 + min(4u, m - 1u)) * k_u);
            device const float4* x5 = (device const float4*)(x + ulong(b0 + min(5u, m - 1u)) * k_u);
            device const float4* x6 = (device const float4*)(x + ulong(b0 + min(6u, m - 1u)) * k_u);
            device const float4* x7 = (device const float4*)(x + ulong(b0 + min(7u, m - 1u)) * k_u);
            for (uint c = lane; c < k4; c += 32u) {
                const ushort4 wu = wr4[c];
                const float4 wv = float4(
                    df2_bf16f(wu.x), df2_bf16f(wu.y), df2_bf16f(wu.z), df2_bf16f(wu.w)
                );
                if (m == 8u) {
                    a0 += dot(wv, x0[c]);
                    a1 += dot(wv, x1[c]);
                    a2 += dot(wv, x2[c]);
                    a3 += dot(wv, x3[c]);
                    a4 += dot(wv, x4[c]);
                    a5 += dot(wv, x5[c]);
                    a6 += dot(wv, x6[c]);
                    a7 += dot(wv, x7[c]);
                } else {
                    a0 += dot(wv, x0[c]);
                    if (m > 1u) { a1 += dot(wv, x1[c]); }
                    if (m > 2u) { a2 += dot(wv, x2[c]); }
                    if (m > 3u) { a3 += dot(wv, x3[c]); }
                    if (m > 4u) { a4 += dot(wv, x4[c]); }
                    if (m > 5u) { a5 += dot(wv, x5[c]); }
                    if (m > 6u) { a6 += dot(wv, x6[c]); }
                }
            }
        } else {
            device const float* x0 = x + ulong(b0) * k_u;
            device const float* x1 = x + ulong(b0 + min(1u, m - 1u)) * k_u;
            device const float* x2 = x + ulong(b0 + min(2u, m - 1u)) * k_u;
            device const float* x3 = x + ulong(b0 + min(3u, m - 1u)) * k_u;
            device const float* x4 = x + ulong(b0 + min(4u, m - 1u)) * k_u;
            device const float* x5 = x + ulong(b0 + min(5u, m - 1u)) * k_u;
            device const float* x6 = x + ulong(b0 + min(6u, m - 1u)) * k_u;
            device const float* x7 = x + ulong(b0 + min(7u, m - 1u)) * k_u;
            for (uint c = lane; c < p.k; c += 32u) {
                const float wv = df2_bf16f(w_bf16[w_row + c]);
                a0 = fma(wv, x0[c], a0);
                if (m > 1u) { a1 = fma(wv, x1[c], a1); }
                if (m > 2u) { a2 = fma(wv, x2[c], a2); }
                if (m > 3u) { a3 = fma(wv, x3[c], a3); }
                if (m > 4u) { a4 = fma(wv, x4[c], a4); }
                if (m > 5u) { a5 = fma(wv, x5[c], a5); }
                if (m > 6u) { a6 = fma(wv, x6[c], a6); }
                if (m > 7u) { a7 = fma(wv, x7[c], a7); }
            }
        }

        const ulong y_base = ulong(b0) * ulong(p.rows) + ulong(r);
        const ulong ys = ulong(p.rows);
        float s0 = simd_sum(a0); if (lane == 0u) { y[y_base] = s0; }
        if (m > 1u) { float s1 = simd_sum(a1); if (lane == 0u) { y[y_base + ys] = s1; } }
        if (m > 2u) { float s2 = simd_sum(a2); if (lane == 0u) { y[y_base + 2ul * ys] = s2; } }
        if (m > 3u) { float s3 = simd_sum(a3); if (lane == 0u) { y[y_base + 3ul * ys] = s3; } }
        if (m > 4u) { float s4 = simd_sum(a4); if (lane == 0u) { y[y_base + 4ul * ys] = s4; } }
        if (m > 5u) { float s5 = simd_sum(a5); if (lane == 0u) { y[y_base + 5ul * ys] = s5; } }
        if (m > 6u) { float s6 = simd_sum(a6); if (lane == 0u) { y[y_base + 6ul * ys] = s6; } }
        if (m > 7u) { float s7 = simd_sum(a7); if (lane == 0u) { y[y_base + 7ul * ys] = s7; } }
    }
}

// 4) df2_rmsnorm_add: if add_resid != 0, resid += add_x; then out = rmsnorm(resid, w_bf16).
//    Grid: (rows, 1, 1), block: (256, 1, 1).
kernel void df2_rmsnorm_add(
    device float* resid [[buffer(0)]],
    device const float* add_x [[buffer(1)]],
    device const ushort* w_bf16 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Df2NormP& p [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[8];
    if (b >= p.rows) { return; }
    const ulong base = ulong(b) * ulong(p.hidden);
    float ss = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256u) {
        float v = resid[base + i];
        if (p.add_resid != 0u) {
            v += add_x[base + i];
            resid[base + i] = v;
        }
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) { sh[sg] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < 8u) ? sh[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) { sh[0] = 1.0f / precise::sqrt(tot / float(p.hidden) + p.eps); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sh[0];
    for (uint i = tid; i < p.hidden; i += 256u) {
        out[base + i] = resid[base + i] * inv * df2_bf16f(w_bf16[i]);
    }
}

// 5) df2_conv: 2-tap grouped dynamic block conv (side 0 prepare, side 1 finish).
//    Grid: (ceil(hidden / 256), rows, 1), block: (256, 1, 1).
kernel void df2_conv(
    device const float* x [[buffer(0)]],
    device const float* dyn [[buffer(1)]],
    device const ushort* base_bf16 [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Df2ConvP& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint ch = tg.x * 256u + tid;
    const uint r = tg.y;
    if (ch >= p.hidden || r >= p.rows) { return; }
    const uint g = ch / (p.hidden / p.groups);
    const ulong d_off = ulong(r) * ulong(4u * p.groups) + ulong(p.side * 2u * p.groups);
    const float c0 = df2_bf16f(base_bf16[ulong(p.side * 2u) * ulong(p.hidden) + ulong(ch)]) + dyn[d_off + g];
    const float c1 = df2_bf16f(base_bf16[ulong(p.side * 2u + 1u) * ulong(p.hidden) + ulong(ch)]) + dyn[d_off + p.groups + g];
    float out = c0 * x[ulong(r) * ulong(p.hidden) + ulong(ch)];
    if ((r % p.block) >= 1u) {
        out = fma(c1, x[ulong(r - 1u) * ulong(p.hidden) + ulong(ch)], out);
    }
    y[ulong(r) * ulong(p.hidden) + ulong(ch)] = out;
}

inline void df2_head_norm_rope_f32(
    device const float* src,
    device const ushort* w_bf16,
    uint pos,
    float eps,
    float theta,
    device float* dst,
    threadgroup float* nrm,
    uint lane
) {
    float v[4];
    float sum = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        v[j] = src[lane + 32u * j];
        sum = fma(v[j], v[j], sum);
    }
    sum = simd_sum(sum);
    const float inv = 1.0f / precise::sqrt(sum / 128.0f + eps);
    for (uint j = 0u; j < 4u; ++j) {
        const uint d = lane + 32u * j;
        nrm[d] = v[j] * inv * df2_bf16f(w_bf16[d]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0u; j < 4u; ++j) {
        const uint d = lane + 32u * j;
        const uint i = d & 63u;
        const float angle = float(pos) / precise::pow(theta, float(2u * i) / 128.0f);
        const float c = precise::cos(angle);
        const float s = precise::sin(angle);
        const float rot = (d < 64u) ? -nrm[d + 64u] : nrm[d - 64u];
        dst[d] = fma(rot, s, nrm[d] * c);
    }
}

// 6) df2_ctx_kv: normalize + RoPE context K and copy V into the sliding ring.
//    Grid: (kv_heads, rows, 1), block: (32, 1, 1).
kernel void df2_ctx_kv(
    device const float* k_raw [[buffer(0)]],
    device const float* v_raw [[buffer(1)]],
    device const ushort* k_norm [[buffer(2)]],
    device float* k_ring [[buffer(3)]],
    device float* v_ring [[buffer(4)]],
    constant Df2CtxKvP& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float nrm[128];
    const uint kh = tg.x;
    const uint r = tg.y;
    if (kh >= p.kv_heads || r >= p.rows) { return; }
    const uint pos = p.pos0 + r;
    const ulong slot = ulong(pos % p.ring);
    const ulong src_off = (ulong(r) * ulong(p.kv_heads) + ulong(kh)) * 128ul;
    const ulong dst_off = (slot * ulong(p.kv_heads) + ulong(kh)) * 128ul;
    df2_head_norm_rope_f32(k_raw + src_off, k_norm, pos, p.eps, p.theta, k_ring + dst_off, nrm, lane);
    ((device float4*)(v_ring + dst_off))[lane] = ((device const float4*)(v_raw + src_off))[lane];
}

// 7) df2_block_qkv: normalize + RoPE block Q (32 heads) and K (8 heads), copy V.
//    Grid: (q_heads + kv_heads, rows, 1), block: (32, 1, 1).
kernel void df2_block_qkv(
    device const float* q_raw [[buffer(0)]],
    device const float* k_raw [[buffer(1)]],
    device const float* v_raw [[buffer(2)]],
    device const ushort* q_norm [[buffer(3)]],
    device const ushort* k_norm [[buffer(4)]],
    device float* q_out [[buffer(5)]],
    device float* k_out [[buffer(6)]],
    device float* v_out [[buffer(7)]],
    constant Df2BlockQkvP& p [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float nrm[128];
    const uint unit = tg.x;
    const uint r = tg.y;
    if (unit >= (p.q_heads + p.kv_heads) || r >= p.rows) { return; }
    const uint pos = p.pos0 + r;
    if (unit < p.q_heads) {
        const ulong off = (ulong(r) * ulong(p.q_heads) + ulong(unit)) * 128ul;
        df2_head_norm_rope_f32(q_raw + off, q_norm, pos, p.eps, p.theta, q_out + off, nrm, lane);
    } else {
        const uint kh = unit - p.q_heads;
        const ulong off = (ulong(r) * ulong(p.kv_heads) + ulong(kh)) * 128ul;
        df2_head_norm_rope_f32(k_raw + off, k_norm, pos, p.eps, p.theta, k_out + off, nrm, lane);
        ((device float4*)(v_out + off))[lane] = ((device const float4*)(v_raw + off))[lane];
    }
}

// 8) df2_attend: bidirectional GQA 4:1 attention over retained ctx_ring + all block keys.
//    Each lane owns one contiguous float4 of the 128-wide head (4x fewer loads, native simd_sum).
//    Grid: (q_heads, rows, 1), block: (32, 1, 1).
kernel void df2_attend(
    device const float* q [[buffer(0)]],
    device const float* k_blk [[buffer(1)]],
    device const float* v_blk [[buffer(2)]],
    device const float* k_ring [[buffer(3)]],
    device const float* v_ring [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Df2AttendP& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint qh = tg.x;
    const uint r = tg.y;
    if (qh >= p.q_heads || r >= p.rows) { return; }
    const uint kh = qh / (p.q_heads / p.kv_heads);

    const ulong q_off = (ulong(r) * ulong(p.q_heads) + ulong(qh)) * 128ul;
    const float4 qv = ((device const float4*)(q + q_off))[lane];

    const uint reach = p.anchor + r + 1u;
    const uint row_lo = (reach > p.window) ? (reach - p.window) : 0u;
    const uint ctx_hi = (p.ctx_len < p.anchor) ? p.ctx_len : p.anchor;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc = float4(0.0f);

    // Context keys [row_lo, ctx_hi)
    for (uint pos = row_lo; pos < ctx_hi; ++pos) {
        const ulong slot = ulong(pos % p.ring);
        const ulong kv_off = (slot * ulong(p.kv_heads) + ulong(kh)) * 128ul;
        const float4 kv = ((device const float4*)(k_ring + kv_off))[lane];
        const float4 vv = ((device const float4*)(v_ring + kv_off))[lane];
        const float sc = simd_sum(dot(qv, kv)) * p.scale;
        const float m_new = max(sc, m_max);
        const float alpha = precise::exp(m_max - m_new);
        const float beta = precise::exp(sc - m_new);
        l_sum = l_sum * alpha + beta;
        acc = fma(float4(beta), vv, acc * alpha);
        m_max = m_new;
    }

    // All bidirectional block keys [0, p.rows)
    for (uint br = 0u; br < p.rows; ++br) {
        const ulong kv_off = (ulong(br) * ulong(p.kv_heads) + ulong(kh)) * 128ul;
        const float4 kv = ((device const float4*)(k_blk + kv_off))[lane];
        const float4 vv = ((device const float4*)(v_blk + kv_off))[lane];
        const float sc = simd_sum(dot(qv, kv)) * p.scale;
        const float m_new = max(sc, m_max);
        const float alpha = precise::exp(m_max - m_new);
        const float beta = precise::exp(sc - m_new);
        l_sum = l_sum * alpha + beta;
        acc = fma(float4(beta), vv, acc * alpha);
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    ((device float4*)(out + q_off))[lane] = acc * inv_l;
}

// 8b) df2_attend_tile: TG-tiled GQA 4:1 attention sharing 8-token KV tiles
//     across 2 rows x 4 query heads (8 SGs = 256 threads, 8 KiB TG -> 8x fewer
//     KV ring reads vs df2_attend when ctx_len is large).
//     Grid: (kv_heads, ceil(rows / 2), 1), block: (256, 1, 1).
kernel void df2_attend_tile(
    device const float* q [[buffer(0)]],
    device const float* k_blk [[buffer(1)]],
    device const float* v_blk [[buffer(2)]],
    device const float* k_ring [[buffer(3)]],
    device const float* v_ring [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Df2AttendP& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 kt[8][32];
    threadgroup float4 vt[8][32];
    const uint kh = tg.x;
    const uint r0 = tg.y * 2u;
    if (kh >= p.kv_heads || r0 >= p.rows) { return; }
    const uint grp = p.q_heads / p.kv_heads;
    const uint r = r0 + (sg >> 2);
    const uint qh = kh * grp + (sg & 3u);
    const bool valid = (r < p.rows) && ((sg & 3u) < grp);
    const ulong q_off = valid ? (ulong(r) * ulong(p.q_heads) + ulong(qh)) * 128ul : 0ul;
    const float4 qv = valid ? ((device const float4*)(q + q_off))[lane] * p.scale : float4(0.0f);

    const uint reach0 = p.anchor + r0 + 1u;
    const uint min_lo = (reach0 > p.window) ? (reach0 - p.window) : 0u;
    const uint reach = p.anchor + (valid ? r : r0) + 1u;
    const uint row_lo = (reach > p.window) ? (reach - p.window) : 0u;
    const uint ctx_hi = (p.ctx_len < p.anchor) ? p.ctx_len : p.anchor;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc = float4(0.0f);

    for (uint pos0 = min_lo; pos0 < ctx_hi; pos0 += 8u) {
        const uint ntok = min(8u, ctx_hi - pos0);
        if (sg < ntok) {
            const ulong slot = ulong((pos0 + sg) % p.ring);
            const ulong kv_off = (slot * ulong(p.kv_heads) + ulong(kh)) * 128ul;
            kt[sg][lane] = ((device const float4*)(k_ring + kv_off))[lane];
            vt[sg][lane] = ((device const float4*)(v_ring + kv_off))[lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            for (uint j = 0u; j < ntok; ++j) {
                if (pos0 + j < row_lo) { continue; }
                const float sc = simd_sum(dot(qv, kt[j][lane]));
                const float m_new = max(sc, m_max);
                const float alpha = (m_new == m_max) ? 1.0f : precise::exp(m_max - m_new);
                const float beta = precise::exp(sc - m_new);
                l_sum = l_sum * alpha + beta;
                acc = fma(float4(beta), vt[j][lane], acc * alpha);
                m_max = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint b0 = 0u; b0 < p.rows; b0 += 8u) {
        const uint ntok = min(8u, p.rows - b0);
        if (sg < ntok) {
            const ulong kv_off = (ulong(b0 + sg) * ulong(p.kv_heads) + ulong(kh)) * 128ul;
            kt[sg][lane] = ((device const float4*)(k_blk + kv_off))[lane];
            vt[sg][lane] = ((device const float4*)(v_blk + kv_off))[lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            for (uint j = 0u; j < ntok; ++j) {
                const float sc = simd_sum(dot(qv, kt[j][lane]));
                const float m_new = max(sc, m_max);
                const float alpha = (m_new == m_max) ? 1.0f : precise::exp(m_max - m_new);
                const float beta = precise::exp(sc - m_new);
                l_sum = l_sum * alpha + beta;
                acc = fma(float4(beta), vt[j][lane], acc * alpha);
                m_max = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        ((device float4*)(out + q_off))[lane] = acc * inv_l;
    }
}

// 9) df2_silu_mul: out[i] = silu(gate[i]) * up[i].
//    Grid: (ceil(count / 256), 1, 1), block: (256, 1, 1).
kernel void df2_silu_mul(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Df2SiluP& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint i = tg.x * 256u + tid;
    if (i >= p.count) { return; }
    const float g = gate[i];
    const float sig = 1.0f / (1.0f + precise::exp(-g));
    out[i] = (g * sig) * up[i];
}

// 10) df2_topk16: single-pass float4 scan + SIMD-group merge (1x DRAM read, exact tie-break).
//     Grid: (rows, 1, 1), block: (256, 1, 1).
kernel void df2_topk16(
    device const float* logits [[buffer(0)]],
    device const uint* shortlist_ids [[buffer(1)]],
    device float* out_vals [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    constant Df2TopkP& p [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup uint sg_t[8];
    threadgroup uint win_tid_sm;
    if (r >= p.rows || p.k == 0u || p.k > 16u) { return; }
    device const float* row = logits + ulong(r) * ulong(p.n);

    float tv[16];
    uint ti[16];
    for (uint j = 0u; j < 16u; ++j) { tv[j] = -INFINITY; ti[j] = 0xFFFFFFFFu; }
    float floor_v = -INFINITY;
    const uint k = p.k;

    const uint n4 = p.n & ~3u;
    for (uint i = tid * 4u; i < n4; i += 256u * 4u) {
        const float4 v4 = *((device const float4*)(row + i));
        const float vals[4] = { v4.x, v4.y, v4.z, v4.w };
        for (uint c = 0u; c < 4u; ++c) {
            const float v = vals[c];
            const uint idx = i + c;
            if (v > floor_v || (v == floor_v && idx < ti[k - 1u])) {
                uint ins = k - 1u;
                for (uint pos = k - 1u; pos > 0u; --pos) {
                    if (v > tv[pos - 1u] || (v == tv[pos - 1u] && idx < ti[pos - 1u])) {
                        tv[pos] = tv[pos - 1u];
                        ti[pos] = ti[pos - 1u];
                        ins = pos - 1u;
                    } else {
                        break;
                    }
                }
                tv[ins] = v;
                ti[ins] = idx;
                floor_v = tv[k - 1u];
            }
        }
    }
    for (uint idx = n4 + tid; idx < p.n; idx += 256u) {
        const float v = row[idx];
        if (v > floor_v || (v == floor_v && idx < ti[k - 1u])) {
            uint ins = k - 1u;
            for (uint pos = k - 1u; pos > 0u; --pos) {
                if (v > tv[pos - 1u] || (v == tv[pos - 1u] && idx < ti[pos - 1u])) {
                    tv[pos] = tv[pos - 1u];
                    ti[pos] = ti[pos - 1u];
                    ins = pos - 1u;
                } else {
                    break;
                }
            }
            tv[ins] = v;
            ti[ins] = idx;
            floor_v = tv[k - 1u];
        }
    }

    uint ptr = 0u;
    for (uint j = 0u; j < k; ++j) {
        float v = (ptr < k) ? tv[ptr] : -INFINITY;
        uint idx = (ptr < k) ? ti[ptr] : 0xFFFFFFFFu;
        uint wt = tid;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(v, off);
            const uint oi = simd_shuffle_down(idx, off);
            const uint ot = simd_shuffle_down(wt, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; wt = ot; }
        }
        if (lane == 0u) { sg_v[sg] = v; sg_i[sg] = idx; sg_t[sg] = wt; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float sv = (lane < 8u) ? sg_v[lane] : -INFINITY;
            uint si = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
            uint st = (lane < 8u) ? sg_t[lane] : 0xFFFFFFFFu;
            for (uint off = 4u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(sv, off);
                const uint oi = simd_shuffle_down(si, off);
                const uint ot = simd_shuffle_down(st, off);
                if (ov > sv || (ov == sv && oi < si)) { sv = ov; si = oi; st = ot; }
            }
            if (lane == 0u) {
                out_vals[ulong(r) * ulong(k) + ulong(j)] = sv;
                out_ids[ulong(r) * ulong(k) + ulong(j)] =
                    (si < p.n) ? shortlist_ids[si] : 0xFFFFFFFFu;
                win_tid_sm = st;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == win_tid_sm) { ptr++; }
    }
}

// 11) df2_walk: 256-rank candidate selector greedy walk (softcap <= 0 disables softcapping).
//     Grid: (1, 1, 1), block: (rank, 1, 1) (rank <= 256, multiple of 32).
kernel void df2_walk(
    device const float* uv [[buffer(0)]],
    device const uint* ui [[buffer(1)]],
    device const float* hp [[buffer(2)]],
    device const ushort* pred_bf16 [[buffer(3)]],
    device const ushort* succ_bf16 [[buffer(4)]],
    device uint* seq [[buffer(5)]],
    constant Df2WalkP& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float part[8][16];
    threadgroup uint prev;
    if (tid == 0u) { prev = seq[0]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = 0u; e < p.slots; ++e) {
        if (prev >= p.vocab) {
            if (tid == 0u) { seq[1u + e] = 0xFFFFFFFFu; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        const float ah = df2_bf16f(pred_bf16[ulong(prev) * ulong(p.rank) + ulong(tid)]) *
                         hp[ulong(e) * ulong(p.rank) + ulong(tid)];
        for (uint c = 0u; c < p.top; ++c) {
            const uint cand = ui[e * p.top + c];
            const float bv = (cand < p.vocab)
                ? df2_bf16f(succ_bf16[ulong(cand) * ulong(p.rank) + ulong(tid)])
                : 0.0f;
            float s = simd_sum(ah * bv);
            if (lane == 0u) { part[sg][c] = s; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float best = -INFINITY;
            uint best_id = 0xFFFFFFFFu;
            for (uint c = 0u; c < p.top; ++c) {
                const uint cand = ui[e * p.top + c];
                if (cand >= p.vocab) { continue; }
                float s = uv[e * p.top + c];
                for (uint k = 0u; k < (p.rank >> 5); ++k) { s += part[k][c]; }
                if (p.softcap > 0.0f) { s = p.softcap * precise::tanh(s / p.softcap); }
                if (isfinite(s) && s > best) {
                    best = s;
                    best_id = cand;
                }
            }
            prev = best_id;
            seq[1u + e] = prev;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
";

/// Metal 4 matrix-unit NVFP4 GEMM (`df2_nvfp4_mpp`, `BM=8, BN=64, BK=64`,
/// `9 KiB` smem, `4` SGs each `8x16`, `uint4` weight loads + E2M1 LUT),
/// compiled after [`DFLASH2_SOURCE`] as one MSL 4 library when the device
/// supports Metal 4 tensor operations.
pub const DFLASH2_MPP_SOURCE: &str = r"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using df2_mpp_dims = dextents<int32_t, 2>;
using df2_mpp_strides = array<int32_t, 2>;
using df2_mpp_tile = tensor<threadgroup half, df2_mpp_dims, tensor_inline>;
using df2_mpp_dev_out = tensor<device float, df2_mpp_dims, tensor_inline>;
constexpr constant auto df2_mpp_shape = mpp::tensor_ops::matmul2d_descriptor(
    8, 16, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

// df2_nvfp4_mpp: Y[0..m, r] = W_nvfp4[r, :] @ X[0..m, :] on M5/M6 matrix units (k % 64 == 0).
// Direct device float acc.store (9 KiB smem, uint4 128-bit weight loads, 2x fewer barriers).
// Grid: (ceil(rows / 64), 1, 1), block: (128, 1, 1).
kernel void df2_nvfp4_mpp(
    device const uint* packed [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Df2Nvfp4P& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half xs[8 * 64];
    threadgroup half wsm[64 * 64];
    const uint n0 = tg.x * 64u;
    if (n0 >= p.rows || p.m == 0u) { return; }
    const uint ng = p.k >> 4;
    const uint w_stride = p.k >> 3;
    const uint r_loc = tid >> 1;
    const uint half_k = tid & 1u;
    const uint r = n0 + r_loc;
    const bool valid_r = r < p.rows;
    const ulong w_base = ulong(r) * ulong(w_stride);
    const ulong s_base = ulong(r) * ulong(ng);
    const uint sn = n0 + sg * 16u;
    mpp::tensor_ops::matmul2d<df2_mpp_shape, execution_simdgroup> product;
    for (uint b0 = 0u; b0 < p.m; b0 += 8u) {
        const uint m = min(8u, p.m - b0);
        auto acc = product.template get_destination_cooperative_tensor<df2_mpp_tile, df2_mpp_tile, float>();
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); i++) { acc[i] = 0.0f; }
        for (uint k0 = 0u; k0 < p.k; k0 += 64u) {
            {
                const uint xm = tid >> 4;
                const uint xc4 = tid & 15u;
                const float4 xv = (xm < m)
                    ? *((device const float4*)(x + ulong(b0 + xm) * ulong(p.k) + k0 + xc4 * 4u))
                    : float4(0.0f);
                *((threadgroup half4*)(xs + xm * 64u + xc4 * 4u)) = half4(xv);
            }
            threadgroup half4* dst4 = (threadgroup half4*)(wsm + r_loc * 64u + half_k * 32u);
            if (valid_r) {
                const uint g0 = (k0 >> 4) + half_k * 2u;
                const half sc0 = half(df2_e4m3_f32(scales[s_base + g0]) * p.global_scale);
                const half sc1 = half(df2_e4m3_f32(scales[s_base + g0 + 1u]) * p.global_scale);
                const uint4 w = *((device const uint4*)(packed + w_base + (g0 << 1)));
                dst4[0] = df2_unpack4_lut(w.x, sc0);
                dst4[1] = df2_unpack4_lut(w.x >> 16, sc0);
                dst4[2] = df2_unpack4_lut(w.y, sc0);
                dst4[3] = df2_unpack4_lut(w.y >> 16, sc0);
                dst4[4] = df2_unpack4_lut(w.z, sc1);
                dst4[5] = df2_unpack4_lut(w.z >> 16, sc1);
                dst4[6] = df2_unpack4_lut(w.w, sc1);
                dst4[7] = df2_unpack4_lut(w.w >> 16, sc1);
            } else {
                for (uint j = 0u; j < 8u; ++j) { dst4[j] = half4(0.0h); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                df2_mpp_tile lhs(xs, df2_mpp_dims(64, 8), df2_mpp_strides{1, 64});
                df2_mpp_tile rhs(wsm + (sg * 16u) * 64u, df2_mpp_dims(64, 16), df2_mpp_strides{1, 64});
                product.run(lhs, rhs, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sn < p.rows) {
            df2_mpp_dev_out out_t(
                y + ulong(b0) * ulong(p.y_stride) + ulong(sn),
                df2_mpp_dims(int(min(16u, p.rows - sn)), int(m)),
                df2_mpp_strides{1, int(p.y_stride)});
            acc.store(out_t);
        }
    }
}
";
