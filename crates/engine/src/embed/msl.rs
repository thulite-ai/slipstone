//! Direct Apple Silicon Metal (MSL 3.2, running on Metal 3.2 and Metal 4)
//! kernels for `EmbeddingGemma-2`.
//!
//! Zero Xcode toolchain at build time, zero external crates,
//! safe-only Rust, zero `fast::` intrinsics, 64-bit `ulong` indexing,
//! non-aliasing buffer signatures (explicit in-place `RMSNorm` and read/write `GeGLU`),
//! and audited by `kernel_audit::audit_msl_source` in `tests/kernel_verify.rs`.
#![forbid(unsafe_code)]

/// Entry point names exported by [`SOURCE`].
pub const ENTRIES: &[&str] = &[
    "embed_bf16_gemm_f32",
    "embed_rmsnorm_f32",
    "embed_scale_f32",
    "embed_rope_varlen_f32",
    "embed_bidir_sdpa_varlen_f32",
    "embed_geglu_mul_f32",
    "embed_ple_gate_mul_f32",
    "embed_add_scaled_f32",
    "embed_mean_pool_varlen_f32",
    "embed_rmsnorm_inplace_f32",
];

/// Optional Metal 4 (`MSL 4.0`) Neural Accelerator matrix-unit entry point names
/// exported by [`MPP_SOURCE`].
pub const MPP_ENTRIES: &[&str] = &["embed_bf16_gemm_mpp_f32"];

/// Metal Shading Language source compiled by the Metal driver at load time.
pub const SOURCE: &str = r"
#include <metal_stdlib>
using namespace metal;

struct EmbedGemmParams {
    uint rows;
    uint cols;
    uint seq;
};

struct EmbedRmsParams {
    uint n_rows;
    uint dim;
    float eps;
    uint has_weight;
};

struct EmbedScaleParams {
    float scale;
    uint n;
};

struct EmbedRopeParams {
    uint seq;
    uint n_heads;
    uint head_dim;
};

struct EmbedSdpaParams {
    uint seq;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint window;
};

struct EmbedPleParams {
    uint seq;
    uint n_layers;
    uint layer_idx;
    uint ple_h;
};

struct EmbedPoolParams {
    uint batch;
    uint dim;
};

static inline float embed_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

static inline float embed_gelu_tanh(float x) {
    const float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
    // Overflow-safe tanh: avoids exp(2*|u|) -> Inf/Inf = NaN on Metal for |u| > 44.
    const float a = fabs(inner);
    const float e = exp(-2.0f * a);
    const float t = (1.0f - e) / (1.0f + e);
    const float th = (inner < 0.0f) ? -t : t;
    return 0.5f * x * (1.0f + th);
}

// 1. embed_bf16_gemm_f32: y[t, r] = sum_k bf16(w[r, k]) * x[t, k]
//    Grid: (rows, seq, 1), Threadgroup: (256, 1, 1).
kernel void embed_bf16_gemm_f32(
    device const ushort* w      [[buffer(0)]],
    device const float* x       [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant EmbedGemmParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm[8];
    const uint r = tgid.x;
    const uint t = tgid.y;
    float acc = 0.0f;
    if (r < p.rows && t < p.seq) {
        device const ushort* w_row = w + ulong(r) * ulong(p.cols);
        device const float* x_row = x + ulong(t) * ulong(p.cols);
        if ((p.cols & 3u) == 0u
            && ((reinterpret_cast<ulong>(w_row) & 7ul) == 0ul)
            && ((reinterpret_cast<ulong>(x_row) & 15ul) == 0ul))
        {
            device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w_row);
            device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
            const uint n4 = p.cols >> 2u;
            float4 vacc = float4(0.0f);
            for (uint k = tid; k < n4; k += 256u) {
                const ushort4 wb = w4[k];
                const float4 wf = float4(
                    embed_bf16_to_f32(wb.x),
                    embed_bf16_to_f32(wb.y),
                    embed_bf16_to_f32(wb.z),
                    embed_bf16_to_f32(wb.w)
                );
                vacc = fma(wf, x4[k], vacc);
            }
            acc = (vacc.x + vacc.y) + (vacc.z + vacc.w);
        } else {
            for (uint k = tid; k < p.cols; k += 256u) {
                acc = fma(embed_bf16_to_f32(w_row[k]), x_row[k], acc);
            }
        }
    }
    const float sg_sum = simd_sum(acc);
    if (lane == 0u && sg < 8u) {
        sm[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u && r < p.rows && t < p.seq) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            total += sm[i];
        }
        y[ulong(t) * ulong(p.rows) + ulong(r)] = total;
    }
}

// 2. embed_rmsnorm_f32: out[r, i] = x[r, i] * rsqrt(mean(x^2) + eps) * (has_weight ? w[i] : 1)
//    Grid: (n_rows, 1, 1), Threadgroup: (256, 1, 1).
kernel void embed_rmsnorm_f32(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device float* out           [[buffer(2)]],
    constant EmbedRmsParams& p  [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm[8];
    const uint row = tgid;
    float sum_sq = 0.0f;
    if (row < p.n_rows) {
        device const float* x_row = x + ulong(row) * ulong(p.dim);
        for (uint i = tid; i < p.dim; i += 256u) {
            const float v = x_row[i];
            sum_sq = fma(v, v, sum_sq);
        }
    }
    const float sg_sum = simd_sum(sum_sq);
    if (lane == 0u && sg < 8u) {
        sm[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            total += sm[i];
        }
        const float ms = total / float(p.dim);
        sm[0] = 1.0f / sqrt(ms + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row < p.n_rows) {
        const float inv_rms = sm[0];
        device const float* x_row = x + ulong(row) * ulong(p.dim);
        device float* o_row = out + ulong(row) * ulong(p.dim);
        for (uint i = tid; i < p.dim; i += 256u) {
            float v = x_row[i] * inv_rms;
            if (p.has_weight != 0u) {
                v *= w[i];
            }
            o_row[i] = v;
        }
    }
}

// 3. embed_scale_f32: x[i] *= scale
kernel void embed_scale_f32(
    device float* x              [[buffer(0)]],
    constant EmbedScaleParams& p [[buffer(1)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        x[ulong(gid)] *= p.scale;
    }
}

// 4. embed_rope_varlen_f32: in-place rotate_half RoPE on packed [total, n_heads, head_dim]
//    Grid: (n_heads, total_tokens, 1), Threadgroup: (256, 1, 1).
kernel void embed_rope_varlen_f32(
    device float* x               [[buffer(0)]],
    device const float* cos_tbl   [[buffer(1)]],
    device const float* sin_tbl   [[buffer(2)]],
    device const uint* token_pos  [[buffer(3)]],
    constant EmbedRopeParams& p   [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_heads || t >= p.seq) {
        return;
    }
    const uint pos = token_pos[ulong(t)];
    const uint half_d = p.head_dim >> 1u;
    device float* head = x + (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    device const float* c_row = cos_tbl + ulong(pos) * ulong(half_d);
    device const float* s_row = sin_tbl + ulong(pos) * ulong(half_d);
    for (uint j = tid; j < half_d; j += 256u) {
        const float x0 = head[j];
        const float x1 = head[j + half_d];
        const float c = c_row[j];
        const float s = s_row[j];
        head[j] = x0 * c - x1 * s;
        head[j + half_d] = x1 * c + x0 * s;
    }
}

// 5. embed_bidir_sdpa_varlen_f32: packed varlen bidirectional GQA attention
//    (scaling = 1.0, register-resident Q & O for head_dim <= 512, 2-barrier loop).
//    Restricts attention strictly to token's own sequence [seg_start, seg_end),
//    and when p.window > 0 further restricts |q_pos - kv_pos| <= p.window.
//    Grid: (n_heads, total_tokens, 1), Threadgroup: (256, 1, 1).
kernel void embed_bidir_sdpa_varlen_f32(
    device const float* q             [[buffer(0)]],
    device const float* k             [[buffer(1)]],
    device const float* v             [[buffer(2)]],
    device float* out                 [[buffer(3)]],
    device const uint* seq_offsets    [[buffer(4)]],
    device const uint* token_seq_idx  [[buffer(5)]],
    constant EmbedSdpaParams& p       [[buffer(6)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]],
    uint sg                           [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm_red[8];
    threadgroup float sm_ab[2];

    const uint qh = tgid.x;
    const uint q_pos = tgid.y;
    if (qh >= p.n_heads || q_pos >= p.seq) {
        return;
    }
    const uint seq_idx = token_seq_idx[ulong(q_pos)];
    const uint seg_start = seq_offsets[ulong(seq_idx)];
    const uint seg_end = seq_offsets[ulong(seq_idx) + 1ul];

    const uint group = p.n_heads / p.n_kv_heads;
    const uint kvh = qh / group;
    const ulong q_stride = ulong(p.n_heads) * ulong(p.head_dim);
    const ulong kv_stride = ulong(p.n_kv_heads) * ulong(p.head_dim);
    device const float* q_ptr = q + ulong(q_pos) * q_stride + ulong(qh) * ulong(p.head_dim);
    device float* o_ptr = out + ulong(q_pos) * q_stride + ulong(qh) * ulong(p.head_dim);

    const uint d0 = tid;
    const uint d1 = tid + 256u;
    const bool live0 = d0 < p.head_dim;
    const bool live1 = d1 < p.head_dim;
    const float q0 = live0 ? q_ptr[d0] : 0.0f;
    const float q1 = live1 ? q_ptr[d1] : 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    uint kv_lo = seg_start;
    uint kv_hi = seg_end;
    if (p.window != 0u) {
        const ulong lo_thresh = ulong(seg_start) + ulong(p.window);
        kv_lo = (ulong(q_pos) > lo_thresh) ? (q_pos - p.window) : seg_start;
        const ulong hi_cand = ulong(q_pos) + ulong(p.window) + 1ul;
        kv_hi = (hi_cand < ulong(seg_end)) ? uint(hi_cand) : seg_end;
    }

    float run_m = -INFINITY;
    float run_l = 0.0f;
    const ulong kvh_off = ulong(kvh) * ulong(p.head_dim);

    for (uint kv_pos = kv_lo; kv_pos < kv_hi; ++kv_pos) {
        const ulong kv_base = ulong(kv_pos) * kv_stride + kvh_off;
        device const float* k_ptr = k + kv_base;
        device const float* v_ptr = v + kv_base;

        float partial = 0.0f;
        if (live0) { partial = fma(q0, k_ptr[d0], partial); }
        if (live1) { partial = fma(q1, k_ptr[d1], partial); }

        const float sg_dot = simd_sum(partial);
        if (lane == 0u && sg < 8u) {
            sm_red[sg] = sg_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float score = 0.0f;
            for (uint i = 0u; i < 8u; ++i) {
                score += sm_red[i];
            }
            const float m_new = max(run_m, score);
            const float alpha = (run_l == 0.0f) ? 0.0f : exp(run_m - m_new);
            const float beta = exp(score - m_new);
            run_l = fma(run_l, alpha, beta);
            run_m = m_new;
            sm_ab[0] = alpha;
            sm_ab[1] = beta;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float alpha = sm_ab[0];
        const float beta = sm_ab[1];
        if (live0) { o0 = fma(v_ptr[d0], beta, o0 * alpha); }
        if (live1) { o1 = fma(v_ptr[d1], beta, o1 * alpha); }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sm_ab[0] = (run_l > 0.0f) ? (1.0f / run_l) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_l = sm_ab[0];
    if (live0) { o_ptr[d0] = o0 * inv_l; }
    if (live1) { o_ptr[d1] = o1 * inv_l; }
}

// 6. embed_geglu_mul_f32: gate[i] = gelu_pytorch_tanh(gate[i]) * up[i] (in-place on gate)
kernel void embed_geglu_mul_f32(
    device float* gate       [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    constant uint& n         [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid < n) {
        const ulong idx = ulong(gid);
        gate[idx] = embed_gelu_tanh(gate[idx]) * up[idx];
    }
}

// 7. embed_ple_gate_mul_f32:
//    gate[t, d] = gelu_pytorch_tanh(gate[t, d]) * ple[(t * n_layers + layer_idx) * ple_h + d]
kernel void embed_ple_gate_mul_f32(
    device float* gate         [[buffer(0)]],
    device const float* ple    [[buffer(1)]],
    constant EmbedPleParams& p [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]]
) {
    const uint total = p.seq * p.ple_h;
    if (gid < total) {
        const uint t = gid / p.ple_h;
        const uint d = gid % p.ple_h;
        const ulong ple_idx = (ulong(t) * ulong(p.n_layers) + ulong(p.layer_idx)) * ulong(p.ple_h) + ulong(d);
        gate[ulong(gid)] = embed_gelu_tanh(gate[ulong(gid)]) * ple[ple_idx];
    }
}

// 8. embed_add_scaled_f32: y[i] = (y[i] + x[i]) * scale
kernel void embed_add_scaled_f32(
    device float* y              [[buffer(0)]],
    device const float* x        [[buffer(1)]],
    constant EmbedScaleParams& p [[buffer(2)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        const ulong idx = ulong(gid);
        y[idx] = (y[idx] + x[idx]) * p.scale;
    }
}

// 9. embed_mean_pool_varlen_f32:
//    out[s, d] = (1 / len_s) * sum_{t = seg_start..seg_end} x[t, d]
//    Grid: (ceil(dim / 256), batch, 1), Threadgroup: (256, 1, 1).
kernel void embed_mean_pool_varlen_f32(
    device const float* x          [[buffer(0)]],
    device float* out              [[buffer(1)]],
    device const uint* seq_offsets [[buffer(2)]],
    constant EmbedPoolParams& p    [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    const uint d = tgid.x * 256u + tid;
    const uint s = tgid.y;
    if (d < p.dim && s < p.batch) {
        const uint seg_start = seq_offsets[ulong(s)];
        const uint seg_end = seq_offsets[ulong(s) + 1ul];
        const uint len = seg_end - seg_start;
        float acc = 0.0f;
        for (uint t = seg_start; t < seg_end; ++t) {
            acc += x[ulong(t) * ulong(p.dim) + ulong(d)];
        }
        out[ulong(s) * ulong(p.dim) + ulong(d)] = (len > 0u) ? (acc / float(len)) : 0.0f;
    }
}

// 10. embed_rmsnorm_inplace_f32: single-buffer in-place RMSNorm compliant with
//     Metal's non-aliasing device-buffer rules.
//     Grid: (n_rows, 1, 1), Threadgroup: (256, 1, 1).
kernel void embed_rmsnorm_inplace_f32(
    device float* x             [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    constant EmbedRmsParams& p  [[buffer(2)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm[8];
    const uint row = tgid;
    float sum_sq = 0.0f;
    if (row < p.n_rows) {
        device float* x_row = x + ulong(row) * ulong(p.dim);
        for (uint i = tid; i < p.dim; i += 256u) {
            const float v = x_row[i];
            sum_sq = fma(v, v, sum_sq);
        }
    }
    const float sg_sum = simd_sum(sum_sq);
    if (lane == 0u && sg < 8u) {
        sm[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            total += sm[i];
        }
        const float ms = total / float(p.dim);
        sm[0] = 1.0f / sqrt(ms + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row < p.n_rows) {
        const float inv_rms = sm[0];
        device float* x_row = x + ulong(row) * ulong(p.dim);
        for (uint i = tid; i < p.dim; i += 256u) {
            float v = x_row[i] * inv_rms;
            if (p.has_weight != 0u) {
                v *= w[i];
            }
            x_row[i] = v;
        }
    }
}
";

/// Metal 4 (`MSL 4.0`) Neural Accelerator `mpp::tensor_ops::matmul2d` BF16 GEMM
/// kernel for `EmbeddingGemma-2`.
///
/// Compiled opportunistically at runtime on Metal 4 devices (Apple10+); older
/// Metal 3.2 devices automatically fall back to [`SOURCE`]'s
/// `embed_bf16_gemm_f32`.
///
/// Uses native `bfloat` threadgroup tiles (`BM=32, BN=64, BK=64`, 4 simdgroups,
/// 12 KiB SRAM) with FP32 cooperative accumulation so full FP32 dynamic range is
/// preserved with zero FP16 overflow risk.
pub const MPP_SOURCE: &str = r"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct EmbedGemmParams {
    uint rows;
    uint cols;
    uint seq;
};

using embed_mpp_dims = dextents<int32_t, 2>;
using embed_mpp_strides = array<int32_t, 2>;
using embed_mpp_tile = tensor<threadgroup bfloat, embed_mpp_dims, tensor_inline>;
using embed_mpp_out = tensor<threadgroup float, embed_mpp_dims, tensor_inline>;

constexpr constant auto embed_mpp_shape64 = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 64, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
);

// IEEE round-to-nearest-even f32 -> bfloat (matching CUDA cvt.rn.bf16x2.f32),
// canonicalizing NaN to quiet NaN 0x7fc0.
static inline bfloat embed_f32_to_bf16_rtne(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return as_type<bfloat>(ushort(0x7fc0u));
    }
    bits += 0x7fffu + ((bits >> 16u) & 1u);
    return as_type<bfloat>(ushort(bits >> 16u));
}

// BM=32, BN=64, BK=64 (12 KiB SRAM, 4 simdgroups = 128 threads).
// Preconditions: cols > 0 && (cols % 64 == 0), rows > 0, seq > 0.
// Grid: (ceil(rows / 64), ceil(seq / 32), 1), Threadgroup: (128, 1, 1).
kernel void embed_bf16_gemm_mpp_f32(
    device const ushort* w      [[buffer(0)]],
    device const float* x       [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant EmbedGemmParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tgm[32 * 96]; // 12 KiB
    threadgroup bfloat* xs = reinterpret_cast<threadgroup bfloat*>(tgm);
    threadgroup bfloat* wsm = xs + 32 * 64;
    threadgroup float* cs = tgm;

    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 32u;
    if (n0 >= p.rows || m0 >= p.seq) {
        return;
    }

    const uint sm = (sg >> 1u) * 16u;
    const uint sn = (sg & 1u) * 32u;
    mpp::tensor_ops::matmul2d<embed_mpp_shape64, execution_simdgroup> product;
    auto acc = product.template get_destination_cooperative_tensor<
        embed_mpp_tile, embed_mpp_tile, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }

    const uint n = tid >> 1u;
    const uint kh = (tid & 1u) * 32u;
    const ulong r = ulong(n0) + ulong(n);
    const ulong cols_u = ulong(p.cols);

    for (uint k0 = 0u; k0 < p.cols; k0 += 64u) {
        for (uint i = tid; i < 32u * 16u; i += 128u) {
            const uint m = i >> 4u;
            const uint c4 = i & 15u;
            const uint kk = k0 + (c4 << 2u);
            float4 v = float4(0.0f);
            if (m0 + m < p.seq && kk < p.cols) {
                v = *reinterpret_cast<device const float4*>(
                    x + ulong(m0 + m) * cols_u + ulong(kk));
            }
            *reinterpret_cast<threadgroup bfloat4*>(
                xs + m * 64u + (c4 << 2u)) = bfloat4(
                    embed_f32_to_bf16_rtne(v.x),
                    embed_f32_to_bf16_rtne(v.y),
                    embed_f32_to_bf16_rtne(v.z),
                    embed_f32_to_bf16_rtne(v.w)
                );
        }

        threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(
            wsm + n * 64u + kh);
        if (r < ulong(p.rows) && k0 + kh < p.cols) {
            device const bfloat4* wr = reinterpret_cast<device const bfloat4*>(
                w + r * cols_u + ulong(k0 + kh));
            #pragma unroll
            for (uint q = 0u; q < 8u; ++q) {
                d4[q] = wr[q];
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < 8u; ++q) {
                d4[q] = bfloat4(0.0bf);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            embed_mpp_tile lhs(xs + sm * 64u, embed_mpp_dims(64, 16), embed_mpp_strides{1, 64});
            embed_mpp_tile rhs(wsm + sn * 64u, embed_mpp_dims(64, 32), embed_mpp_strides{1, 64});
            product.run(lhs, rhs, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc.store(embed_mpp_out(cs + sm * 64u + sn, embed_mpp_dims(32, 16), embed_mpp_strides{1, 64}));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 32u * 64u; i += 128u) {
        const uint m = i >> 6u;
        const uint nn = i & 63u;
        if (m0 + m < p.seq && n0 + nn < p.rows) {
            y[ulong(m0 + m) * ulong(p.rows) + ulong(n0 + nn)] = cs[i];
        }
    }
}
";
