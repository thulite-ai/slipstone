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
    "embed_rope_f32",
    "embed_bidir_sdpa_f32",
    "embed_geglu_mul_f32",
    "embed_ple_gate_mul_f32",
    "embed_add_scaled_f32",
    "embed_mean_pool_f32",
    "embed_rmsnorm_inplace_f32",
];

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
    uint seq;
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

// 4. embed_rope_f32: in-place rotate_half RoPE on [seq, n_heads, head_dim]
//    Grid: (n_heads, seq, 1), Threadgroup: (256, 1, 1).
kernel void embed_rope_f32(
    device float* x             [[buffer(0)]],
    device const float* cos_tbl [[buffer(1)]],
    device const float* sin_tbl [[buffer(2)]],
    constant EmbedRopeParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_heads || t >= p.seq) {
        return;
    }
    const uint half_d = p.head_dim >> 1u;
    device float* head = x + (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    device const float* c_row = cos_tbl + ulong(t) * ulong(half_d);
    device const float* s_row = sin_tbl + ulong(t) * ulong(half_d);
    for (uint j = tid; j < half_d; j += 256u) {
        const float x0 = head[j];
        const float x1 = head[j + half_d];
        const float c = c_row[j];
        const float s = s_row[j];
        head[j] = x0 * c - x1 * s;
        head[j + half_d] = x1 * c + x0 * s;
    }
}

// 5. embed_bidir_sdpa_f32: bidirectional GQA attention (scaling = 1.0)
//    p.window == 0 -> full; p.window > 0 -> |q_pos - kv_pos| <= p.window.
//    Grid: (n_heads, seq, 1), Threadgroup: (256, 1, 1).
kernel void embed_bidir_sdpa_f32(
    device const float* q       [[buffer(0)]],
    device const float* k       [[buffer(1)]],
    device const float* v       [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant EmbedSdpaParams& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm_q[512];
    threadgroup float sm_o[512];
    threadgroup float sm_red[8];
    threadgroup float sm_ab[2];

    const uint qh = tgid.x;
    const uint q_pos = tgid.y;
    if (qh >= p.n_heads || q_pos >= p.seq) {
        return;
    }
    const uint group = p.n_heads / p.n_kv_heads;
    const uint kvh = qh / group;
    const ulong q_stride = ulong(p.n_heads) * ulong(p.head_dim);
    const ulong kv_stride = ulong(p.n_kv_heads) * ulong(p.head_dim);
    device const float* q_ptr = q + ulong(q_pos) * q_stride + ulong(qh) * ulong(p.head_dim);
    device float* o_ptr = out + ulong(q_pos) * q_stride + ulong(qh) * ulong(p.head_dim);

    for (uint d = tid; d < p.head_dim; d += 256u) {
        sm_q[d] = q_ptr[d];
        sm_o[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_lo = 0u;
    uint kv_hi = p.seq;
    if (p.window != 0u) {
        kv_lo = (q_pos > p.window) ? (q_pos - p.window) : 0u;
        const ulong hi_cand = ulong(q_pos) + ulong(p.window) + 1ul;
        kv_hi = (hi_cand < ulong(p.seq)) ? uint(hi_cand) : p.seq;
    }

    float run_m = -INFINITY;
    float run_l = 0.0f;
    const ulong kvh_off = ulong(kvh) * ulong(p.head_dim);

    for (uint kv_pos = kv_lo; kv_pos < kv_hi; ++kv_pos) {
        const ulong kv_base = ulong(kv_pos) * kv_stride + kvh_off;
        device const float* k_ptr = k + kv_base;
        device const float* v_ptr = v + kv_base;

        float partial = 0.0f;
        for (uint d = tid; d < p.head_dim; d += 256u) {
            partial = fma(sm_q[d], k_ptr[d], partial);
        }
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
        for (uint d = tid; d < p.head_dim; d += 256u) {
            sm_o[d] = fma(v_ptr[d], beta, sm_o[d] * alpha);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        sm_ab[0] = (run_l > 0.0f) ? (1.0f / run_l) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_l = sm_ab[0];
    for (uint d = tid; d < p.head_dim; d += 256u) {
        o_ptr[d] = sm_o[d] * inv_l;
    }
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

// 9. embed_mean_pool_f32: out[d] = (1 / seq) * sum_{t=0..seq} x[t, d]
kernel void embed_mean_pool_f32(
    device const float* x       [[buffer(0)]],
    device float* out           [[buffer(1)]],
    constant EmbedPoolParams& p [[buffer(2)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid < p.dim) {
        float acc = 0.0f;
        for (uint t = 0u; t < p.seq; ++t) {
            acc += x[ulong(t) * ulong(p.dim) + ulong(gid)];
        }
        out[ulong(gid)] = acc / float(p.seq);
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
