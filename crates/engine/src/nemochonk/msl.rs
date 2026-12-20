//! Direct Metal Shading Language (MSL 3.2 / 4.0) compute kernels for
//! **`NemoChonk-Nano-95B-A7B`** (`Mistral 5 Preview` / `mistral_large5`)
//! on Apple Silicon unified memory.
//!
//! Zero Xcode, zero external crates, pure safe Rust,
//! compiled with fast-math disabled (`MTLMathModeSafe`) and audited by
//! `tests/kernel_verify.rs`:
//! - Native register-only **MXFP4** (`E2M1` + `UE8M0` block-32) with fused
//!   BF16-rounded tanh-clamped squared ReLU (`w1`) and zero-init / weighted
//!   latent accumulation (`w2`)
//! - Native register-only **MXFP8** (`E4M3FN` + `UE8M0` block-32)
//! - Vectorized **BF16** and **F32** GEMV
//! - 3-stream Bounded **Wide Residual** fused read+RMSNorm and write
//! - **Gated DeltaProduct (`num_householder = 3`)** causal `conv1d` + SiLU,
//!   rank-3 Householder FP32 recurrence, and `o_norm` (`norm_before_gate = false`)
//! - **NoPE MQA-1** + **DSA Lightning Indexer** (standard LayerNorm `q_input_norm`
//!   / `k_norm`, `ReLU(q . k)` scoring, online-softmax sparse/dense MQA).
#![forbid(unsafe_code)]
#![allow(clippy::doc_markdown, reason = "MSL kernel names and GPU acronyms")]

/// Declared Metal compute kernel entry names in [`SOURCE`], in exact source order.
pub const ENTRIES: &[&str] = &[
    "nc_bf16_gemv_f32",
    "nc_f32_gemv_f32",
    "nc_mxfp8_gemv_f32",
    "nc_mxfp4_gemv_f32",
    "nc_mxfp4_w2_accum_f32",
    "nc_wide_read_rmsnorm_f32",
    "nc_wide_write_f32",
    "nc_rmsnorm_f32",
    "nc_layernorm_f32",
    "nc_clamped_relu2_f32",
    "nc_gdp_conv1d_silu_f32",
    "nc_gdp_recur_h3_f32",
    "nc_gdp_gated_rmsnorm_f32",
    "nc_dsa_indexer_scores_f32",
    "nc_sdsa_mqa_attn_f32",
    "nc_vec_add_f32",
    "nc_eh_concat_f32",
    "nc_init_streams_f32",
    "nc_store_kv_row_f32",
    "nc_store_idx_k_f32",
];

/// Metal Shading Language source for all 20 `NemoChonk` kernels.
pub const SOURCE: &str = r"#include <metal_stdlib>
using namespace metal;

static inline float nc_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

static inline float nc_round_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return as_type<float>((u | 0x00400000u) & 0xffff0000u);
    }
    uint lsb = (u >> 16u) & 1u;
    uint rounded = u + 0x7fffu + lsb;
    return as_type<float>(rounded & 0xffff0000u);
}

static inline float nc_ue8m0_to_f32(uchar e) {
    if (e == 0u) return as_type<float>(0x00400000u);
    if (e == 255u) return NAN;
    return as_type<float>(uint(e) << 23u);
}

static inline float nc_fp4_e2m1_to_f32(uint nib) {
    uint sign_bit = (nib & 8u) << 28u;
    uint exp_bits = (nib >> 1u) & 3u;
    uint man_bit  = nib & 1u;
    uint mag_bits;
    if (exp_bits == 0u) {
        mag_bits = (man_bit != 0u) ? 0x3f000000u : 0u;
    } else {
        mag_bits = ((exp_bits + 126u) << 23u) | (man_bit << 22u);
    }
    return as_type<float>(sign_bit | mag_bits);
}

static inline float nc_fp8_e4m3fn_to_f32(uchar b) {
    uint u = uint(b);
    uint sign_bit = (u & 0x80u) << 24u;
    uint exp_bits = (u >> 3u) & 0x0fu;
    uint man_bits = u & 0x07u;
    if (exp_bits == 0u) {
        float val = float(man_bits) * as_type<float>(0x3b000000u); // 2^-9
        return as_type<float>(as_type<uint>(val) | sign_bit);
    }
    if (exp_bits == 15u && man_bits == 7u) {
        return NAN;
    }
    uint f32_bits = sign_bit | ((exp_bits + 120u) << 23u) | (man_bits << 20u);
    return as_type<float>(f32_bits);
}

static inline float nc_clamped_relu2_val(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float t = clamp_scale * tanh(x / clamp_scale);
    float r = nc_round_bf16_rne(t);
    float p = (r > 0.0f) ? r : 0.0f;
    return p * p;
}

// 1) nc_bf16_gemv_f32: one simdgroup (32 threads) per output row.
struct NcGemvParams {
    uint rows;
    uint cols;
};

kernel void nc_bf16_gemv_f32(
    device const ushort* w    [[buffer(0)]],
    device const float*  x    [[buffer(1)]],
    device float*        y    [[buffer(2)]],
    constant NcGemvParams& p  [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);
    float acc = 0.0f;
    for (uint c = lane * 2u; c < p.cols; c += 64u) {
        float w0 = nc_bf16_to_f32(w[base + ulong(c)]);
        float w1 = nc_bf16_to_f32(w[base + ulong(c + 1u)]);
        acc = fma(w0, x[c], acc);
        acc = fma(w1, x[c + 1u], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[row] = acc;
    }
}

// 2) nc_f32_gemv_f32: one simdgroup (32 threads) per output row.
kernel void nc_f32_gemv_f32(
    device const float*  w    [[buffer(0)]],
    device const float*  x    [[buffer(1)]],
    device float*        y    [[buffer(2)]],
    constant NcGemvParams& p  [[buffer(3)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * ulong(p.cols);
    float acc = 0.0f;
    for (uint c = lane; c < p.cols; c += 32u) {
        acc = fma(w[base + ulong(c)], x[c], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[row] = acc;
    }
}

// 3) nc_mxfp8_gemv_f32: register-only E4M3FN + UE8M0 block-32 GEMV.
kernel void nc_mxfp8_gemv_f32(
    device const uchar*  w    [[buffer(0)]],
    device const uchar*  s    [[buffer(1)]],
    device const float*  x    [[buffer(2)]],
    device float*        y    [[buffer(3)]],
    constant NcGemvParams& p  [[buffer(4)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint n_blocks = p.cols >> 5u;
    ulong w_base = ulong(row) * ulong(p.cols);
    ulong s_base = ulong(row) * ulong(n_blocks);
    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; ++b) {
        float sc = nc_ue8m0_to_f32(s[s_base + ulong(b)]);
        uint col = (b << 5u) + lane;
        float wv = nc_fp8_e4m3fn_to_f32(w[w_base + ulong(col)]) * sc;
        acc = fma(wv, x[col], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[row] = acc;
    }
}

// 4) nc_mxfp4_gemv_f32: register-only MXFP4 E2M1 + UE8M0 GEMV with fused clamped ReLU^2.
struct NcMxfp4Params {
    uint  rows;
    uint  cols;
    float scalar;
    uint  flag;
};

kernel void nc_mxfp4_gemv_f32(
    device const uchar*  w     [[buffer(0)]],
    device const uchar*  s     [[buffer(1)]],
    device const float*  x     [[buffer(2)]],
    device float*        y     [[buffer(3)]],
    constant NcMxfp4Params& p  [[buffer(4)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint n_blocks = p.cols >> 5u;
    ulong w_base = ulong(row) * ulong(p.cols >> 1u);
    ulong s_base = ulong(row) * ulong(n_blocks);
    uint byte_in_blk = lane >> 1u;
    uint nib_shift = (lane & 1u) << 2u;
    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; ++b) {
        float sc = nc_ue8m0_to_f32(s[s_base + ulong(b)]);
        uchar packed = w[w_base + ulong((b << 4u) + byte_in_blk)];
        uint nib = (uint(packed) >> nib_shift) & 0x0fu;
        float wv = nc_fp4_e2m1_to_f32(nib) * sc;
        uint col = (b << 5u) + lane;
        acc = fma(wv, x[col], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[row] = (p.scalar > 0.0f) ? nc_clamped_relu2_val(acc, p.scalar) : acc;
    }
}

// 5) nc_mxfp4_w2_accum_f32: fused MXFP4 w2 @ h with optional zero-init or weighted accum.
kernel void nc_mxfp4_w2_accum_f32(
    device const uchar*  w     [[buffer(0)]],
    device const uchar*  s     [[buffer(1)]],
    device const float*  x     [[buffer(2)]],
    device float*        acc_o [[buffer(3)]],
    constant NcMxfp4Params& p  [[buffer(4)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    uint n_blocks = p.cols >> 5u;
    ulong w_base = ulong(row) * ulong(p.cols >> 1u);
    ulong s_base = ulong(row) * ulong(n_blocks);
    uint byte_in_blk = lane >> 1u;
    uint nib_shift = (lane & 1u) << 2u;
    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; ++b) {
        float sc = nc_ue8m0_to_f32(s[s_base + ulong(b)]);
        uchar packed = w[w_base + ulong((b << 4u) + byte_in_blk)];
        uint nib = (uint(packed) >> nib_shift) & 0x0fu;
        float wv = nc_fp4_e2m1_to_f32(nib) * sc;
        uint col = (b << 5u) + lane;
        acc = fma(wv, x[col], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (p.flag != 0u) {
            acc_o[row] = p.scalar * acc;
        } else {
            acc_o[row] = fma(p.scalar, acc, acc_o[row]);
        }
    }
}

// 6) nc_wide_read_rmsnorm_f32: fused 3-stream Wide Residual read + RMSNorm.
//    grid = (1, 1, 1), threadgroup = (256, 1, 1).
struct NcWideParams {
    uint  dim;
    uint  num_streams;
    float scalar; // eps for read, max_forget for write
};

kernel void nc_wide_read_rmsnorm_f32(
    device const float*     streams    [[buffer(0)]],
    device const float*     read_logit [[buffer(1)]],
    device const float*     norm_w     [[buffer(2)]],
    device float*           out        [[buffer(3)]],
    constant NcWideParams&  p          [[buffer(4)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    threadgroup float s_fac[8];
    threadgroup float s_red[8];
    if (tid < p.num_streams) {
        s_fac[tid] = 1.0f / (1.0f + exp(-read_logit[tid]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = 0.0f;
        for (uint s = 0u; s < p.num_streams; ++s) {
            v = fma(s_fac[s], streams[ulong(s) * ulong(p.dim) + ulong(i)], v);
        }
        out[i] = v;
        local_ss = fma(v, v, local_ss);
    }
    float sg_ss = simd_sum(local_ss);
    if (lane == 0u) {
        s_red[sg_id] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {
            tot += s_red[g];
        }
        s_red[0] = rsqrt(tot / float(p.dim) + p.scalar);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = s_red[0];
    for (uint i = tid; i < p.dim; i += 256u) {
        out[i] = out[i] * inv * norm_w[i];
    }
}

// 7) nc_wide_write_f32: streams[s, i] = (1 - max_forget * sigmoid(-ret[s])) * streams[s, i] + 2 * sigmoid(write[s]) * y[i].
kernel void nc_wide_write_f32(
    device float*          streams     [[buffer(0)]],
    device const float*    y           [[buffer(1)]],
    device const float*    write_logit [[buffer(2)]],
    device const float*    ret_logit   [[buffer(3)]],
    constant NcWideParams& p           [[buffer(4)]],
    uint2 gid                          [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint s = gid.y;
    if (i >= p.dim || s >= p.num_streams) return;
    float w = 2.0f / (1.0f + exp(-write_logit[s]));
    float f = 1.0f / (1.0f + exp(ret_logit[s]));
    float keep = 1.0f - p.scalar * f;
    ulong idx = ulong(s) * ulong(p.dim) + ulong(i);
    streams[idx] = fma(w, y[i], keep * streams[idx]);
}

// 8) nc_rmsnorm_f32: RMSNorm with optional BF16 input rounding (p.flag != 0).
struct NcNormParams {
    uint  dim;
    float eps;
    uint  round_bf16;
};

kernel void nc_rmsnorm_f32(
    device const float*    x      [[buffer(0)]],
    device const float*    norm_w [[buffer(1)]],
    device float*          out    [[buffer(2)]],
    constant NcNormParams& p      [[buffer(3)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup float s_red[8];
    float local_ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = (p.round_bf16 != 0u) ? nc_round_bf16_rne(x[i]) : x[i];
        local_ss = fma(v, v, local_ss);
    }
    float sg_ss = simd_sum(local_ss);
    if (lane == 0u) {
        s_red[sg_id] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {
            tot += s_red[g];
        }
        s_red[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = s_red[0];
    for (uint i = tid; i < p.dim; i += 256u) {
        float v = (p.round_bf16 != 0u) ? nc_round_bf16_rne(x[i]) : x[i];
        out[i] = v * inv * norm_w[i];
    }
}

// 9) nc_layernorm_f32: standard LayerNorm (mean subtraction + variance + weight + bias).
kernel void nc_layernorm_f32(
    device const float*    x   [[buffer(0)]],
    device const float*    w   [[buffer(1)]],
    device const float*    b   [[buffer(2)]],
    device float*          out [[buffer(3)]],
    constant NcNormParams& p   [[buffer(4)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg_id                 [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    threadgroup float s_sum[8];
    threadgroup float s_var[8];
    float local_s = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        local_s += x[i];
    }
    float sg_s = simd_sum(local_s);
    if (lane == 0u) {
        s_sum[sg_id] = sg_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {
            tot += s_sum[g];
        }
        s_sum[0] = tot / float(p.dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_sum[0];
    float local_v = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        float d = x[i] - mean;
        local_v = fma(d, d, local_v);
    }
    float sg_v = simd_sum(local_v);
    if (lane == 0u) {
        s_var[sg_id] = sg_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {
            tot += s_var[g];
        }
        s_var[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = s_var[0];
    for (uint i = tid; i < p.dim; i += 256u) {
        out[i] = fma((x[i] - mean) * inv, w[i], b[i]);
    }
}

// 10) nc_clamped_relu2_f32: in-place relu(bf16(clamp * tanh(x / clamp)))^2.
struct NcElemParams {
    uint  n;
    float scalar;
};

kernel void nc_clamped_relu2_f32(
    device float*          x [[buffer(0)]],
    constant NcElemParams& p [[buffer(1)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    x[gid] = nc_clamped_relu2_val(x[gid], p.scalar);
}

// 11) nc_gdp_conv1d_silu_f32: depthwise causal conv1d (kernel=4) + SiLU for Q, K, V.
struct NcConvParams {
    uint qd;
    uint kd;
    uint vd;
    uint ks;
};

kernel void nc_gdp_conv1d_silu_f32(
    device const float*    q_in  [[buffer(0)]],
    device const float*    k_in  [[buffer(1)]],
    device const float*    v_in  [[buffer(2)]],
    device const float*    qw    [[buffer(3)]],
    device const float*    kw    [[buffer(4)]],
    device const float*    vw    [[buffer(5)]],
    device float*          state [[buffer(6)]],
    device float*          q_out [[buffer(7)]],
    device float*          k_out [[buffer(8)]],
    device float*          v_out [[buffer(9)]],
    constant NcConvParams& p     [[buffer(10)]],
    uint gid                     [[thread_position_in_grid]]
) {
    uint tot = p.qd + p.kd + p.vd;
    if (gid >= tot) return;
    uint hist = p.ks - 1u;
    float cur;
    device const float* w_ptr;
    uint local_c;
    if (gid < p.qd) {
        local_c = gid;
        cur = q_in[local_c];
        w_ptr = qw + ulong(local_c) * ulong(p.ks);
    } else if (gid < p.qd + p.kd) {
        local_c = gid - p.qd;
        cur = k_in[local_c];
        w_ptr = kw + ulong(local_c) * ulong(p.ks);
    } else {
        local_c = gid - p.qd - p.kd;
        cur = v_in[local_c];
        w_ptr = vw + ulong(local_c) * ulong(p.ks);
    }

    float acc = 0.0f;
    for (uint t = 0u; t < hist; ++t) {
        float prev = state[ulong(t) * ulong(tot) + ulong(gid)];
        acc = fma(prev, w_ptr[t], acc);
    }
    acc = fma(cur, w_ptr[hist], acc);

    for (uint t = 0u; t + 1u < hist; ++t) {
        state[ulong(t) * ulong(tot) + ulong(gid)] = state[ulong(t + 1u) * ulong(tot) + ulong(gid)];
    }
    if (hist > 0u) {
        state[ulong(hist - 1u) * ulong(tot) + ulong(gid)] = cur;
    }

    float silu = acc / (1.0f + exp(-acc));
    if (gid < p.qd) {
        q_out[local_c] = silu;
    } else if (gid < p.qd + p.kd) {
        k_out[local_c] = silu;
    } else {
        v_out[local_c] = silu;
    }
}

// 12) nc_gdp_recur_h3_f32: Gated DeltaProduct rank-H Householder FP32 recurrence.
//     grid = (hv, vd, 1), threadgroup = (32, 1, 1).
struct NcGdpRecurParams {
    uint  hv;
    uint  kd;
    uint  vd;
    uint  nhh;
    uint  has_lb;
    float lb;
};

kernel void nc_gdp_recur_h3_f32(
    device const float*        q      [[buffer(0)]],
    device const float*        k      [[buffer(1)]],
    device const float*        v      [[buffer(2)]],
    device const float*        decay  [[buffer(3)]],
    device const float*        beta   [[buffer(4)]],
    device const float*        a_log  [[buffer(5)]],
    device const float*        dt_b   [[buffer(6)]],
    device float*              ssm    [[buffer(7)]],
    device float*              core_o [[buffer(8)]],
    constant NcGdpRecurParams& p      [[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint v_i = tgid.y;
    if (h >= p.hv || v_i >= p.vd) return;

    // 1) Decay factor g_factor = exp(g)
    float x_sp = decay[h] + dt_b[h];
    float sp;
    if (x_sp > 20.0f) {
        sp = x_sp;
    } else if (x_sp < -10.0f) {
        float e = exp(x_sp);
        sp = fma(-0.5f * e, e, e);
    } else {
        sp = log(1.0f + exp(x_sp));
    }
    float g = -exp(a_log[h]) * sp;
    if (p.has_lb != 0u && g < p.lb) {
        g = p.lb;
    }
    float g_fac = exp(g);

    ulong s_row = (ulong(h) * ulong(p.vd) + ulong(v_i)) * ulong(p.kd);
    for (uint j = lane; j < p.kd; j += 32u) {
        ssm[s_row + ulong(j)] *= g_fac;
    }

    // 2) Rank-H Householder updates (head-major [HV, NHH, D])
    for (uint r = 0u; r < p.nhh; ++r) {
        ulong k_base = (ulong(h) * ulong(p.nhh) + ulong(r)) * ulong(p.kd);
        ulong v_base = (ulong(h) * ulong(p.nhh) + ulong(r)) * ulong(p.vd);

        float k_ss = 0.0f;
        for (uint j = lane; j < p.kd; j += 32u) {
            float kv = k[k_base + ulong(j)];
            k_ss = fma(kv, kv, k_ss);
        }
        float inv_kn = rsqrt(simd_sum(k_ss) + 1e-6f);

        float dot = 0.0f;
        for (uint j = lane; j < p.kd; j += 32u) {
            float kn = k[k_base + ulong(j)] * inv_kn;
            dot = fma(ssm[s_row + ulong(j)], kn, dot);
        }
        dot = simd_sum(dot);

        float b_raw = beta[ulong(h) * ulong(p.nhh) + ulong(r)];
        float b_val = 1.0f / (1.0f + exp(-b_raw));
        float delta = b_val * (v[v_base + ulong(v_i)] - dot);

        for (uint j = lane; j < p.kd; j += 32u) {
            float kn = k[k_base + ulong(j)] * inv_kn;
            ssm[s_row + ulong(j)] = fma(delta, kn, ssm[s_row + ulong(j)]);
        }
    }

    // 3) Readout with L2-normalized Q * kd^-0.5
    ulong q_base = ulong(h) * ulong(p.kd);
    float q_ss = 0.0f;
    for (uint j = lane; j < p.kd; j += 32u) {
        float qv = q[q_base + ulong(j)];
        q_ss = fma(qv, qv, q_ss);
    }
    float inv_qn = rsqrt(simd_sum(q_ss) + 1e-6f) * rsqrt(float(p.kd));

    float out_v = 0.0f;
    for (uint j = lane; j < p.kd; j += 32u) {
        float qn = q[q_base + ulong(j)] * inv_qn;
        out_v = fma(ssm[s_row + ulong(j)], qn, out_v);
    }
    out_v = simd_sum(out_v);
    if (lane == 0u) {
        core_o[ulong(h) * ulong(p.vd) + ulong(v_i)] = out_v;
    }
}

// 13) nc_gdp_gated_rmsnorm_f32: RMSNorm(core * silu(gate), eps) * o_norm (norm_before_gate = false).
//     grid = (hv, 1, 1), threadgroup = (32, 1, 1).
struct NcGatedNormParams {
    uint  hv;
    uint  vd;
    float eps;
};

kernel void nc_gdp_gated_rmsnorm_f32(
    device const float*         core   [[buffer(0)]],
    device const float*         gate   [[buffer(1)]],
    device const float*         o_norm [[buffer(2)]],
    device float*               out    [[buffer(3)]],
    constant NcGatedNormParams& p      [[buffer(4)]],
    uint h                             [[threadgroup_position_in_grid]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    if (h >= p.hv) return;
    ulong base = ulong(h) * ulong(p.vd);
    float ss = 0.0f;
    for (uint i = lane; i < p.vd; i += 32u) {
        float gv = gate[base + ulong(i)];
        float silu_g = gv / (1.0f + exp(-gv));
        float val = core[base + ulong(i)] * silu_g;
        out[base + ulong(i)] = val;
        ss = fma(val, val, ss);
    }
    float inv = rsqrt(simd_sum(ss) / float(p.vd) + p.eps);
    for (uint i = lane; i < p.vd; i += 32u) {
        out[base + ulong(i)] = out[base + ulong(i)] * inv * o_norm[base + ulong(i)];
    }
}

// 14) nc_dsa_indexer_scores_f32: score[p] = sum_h (w[h] * w_scale) * relu(q[h] . k[p]).
//     grid = (seq_len, 1, 1), threadgroup = (32, 1, 1).
struct NcDsaParams {
    uint  seq_len;
    uint  n_heads;
    uint  head_dim;
    float w_scale;
};

kernel void nc_dsa_indexer_scores_f32(
    device const float*   q      [[buffer(0)]],
    device const float*   kc     [[buffer(1)]],
    device const float*   w      [[buffer(2)]],
    device float*         scores [[buffer(3)]],
    constant NcDsaParams& p      [[buffer(4)]],
    uint pos                     [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (pos >= p.seq_len) return;
    ulong k_base = ulong(pos) * ulong(p.head_dim);
    float total = 0.0f;
    for (uint h = 0u; h < p.n_heads; ++h) {
        ulong q_base = ulong(h) * ulong(p.head_dim);
        float dot = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            dot = fma(q[q_base + ulong(d)], kc[k_base + ulong(d)], dot);
        }
        dot = simd_sum(dot);
        if (lane == 0u && dot > 0.0f) {
            total = fma(w[h] * p.w_scale, dot, total);
        }
    }
    if (lane == 0u) {
        scores[pos] = total;
    }
}

// 15) nc_sdsa_mqa_attn_f32: online-softmax NoPE MQA-1 sparse/dense attention.
//     grid = (n_heads, 1, 1), threadgroup = (32, 1, 1).
struct NcMqaParams {
    uint  n_heads;
    uint  head_dim;
    uint  n_sel;
    uint  use_topk;
    float scale;
};

kernel void nc_sdsa_mqa_attn_f32(
    device const float*   q      [[buffer(0)]],
    device const float*   kc     [[buffer(1)]],
    device const float*   vc     [[buffer(2)]],
    device const uint*    topk   [[buffer(3)]],
    device float*         out    [[buffer(4)]],
    constant NcMqaParams& p      [[buffer(5)]],
    uint h                       [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (h >= p.n_heads) return;
    ulong q_base = ulong(h) * ulong(p.head_dim);

    // Zero output accumulator for this head
    for (uint d = lane; d < p.head_dim; d += 32u) {
        out[q_base + ulong(d)] = 0.0f;
    }
    float max_s = -INFINITY;
    float sum_e = 0.0f;

    for (uint idx = 0u; idx < p.n_sel; ++idx) {
        uint pos = (p.use_topk != 0u) ? topk[idx] : idx;
        ulong kv_base = ulong(pos) * ulong(p.head_dim);
        float dot = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            dot = fma(q[q_base + ulong(d)], kc[kv_base + ulong(d)], dot);
        }
        float score = simd_sum(dot) * p.scale;
        float new_max = (score > max_s) ? score : max_s;
        float alpha = (max_s == -INFINITY) ? 0.0f : exp(max_s - new_max);
        float prob = exp(score - new_max);
        sum_e = fma(sum_e, alpha, prob);
        max_s = new_max;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            out[q_base + ulong(d)] = fma(prob, vc[kv_base + ulong(d)], out[q_base + ulong(d)] * alpha);
        }
    }

    float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        out[q_base + ulong(d)] *= inv;
    }
}

// 16) nc_vec_add_f32: out[i] = a[i] + b[i].
kernel void nc_vec_add_f32(
    device float*         out [[buffer(0)]],
    device const float*   a   [[buffer(1)]],
    device const float*   b   [[buffer(2)]],
    constant uint&        n   [[buffer(3)]],
    uint gid                  [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[gid] = a[gid] + b[gid];
}

// 17) nc_eh_concat_f32: out[0..dim] = e, out[dim..2*dim] = h.
kernel void nc_eh_concat_f32(
    device const float* e   [[buffer(0)]],
    device const float* h   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant uint&      dim [[buffer(3)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    out[gid] = e[gid];
    out[ulong(dim) + ulong(gid)] = h[gid];
}

// 18) nc_init_streams_f32: replicate emb[0..dim] across num_streams residual streams.
struct NcInitStreamParams {
    uint dim;
    uint num_streams;
};

kernel void nc_init_streams_f32(
    device const float*          emb     [[buffer(0)]],
    device float*                streams [[buffer(1)]],
    constant NcInitStreamParams& p       [[buffer(2)]],
    uint gid                             [[thread_position_in_grid]]
) {
    if (gid >= p.dim) return;
    float v = emb[gid];
    for (uint s = 0u; s < p.num_streams; ++s) {
        streams[ulong(s) * ulong(p.dim) + ulong(gid)] = v;
    }
}

// 19) nc_store_kv_row_f32: store K, V row at position `pos`.
struct NcStoreRowParams {
    uint pos;
    uint head_dim;
};

kernel void nc_store_kv_row_f32(
    device const float*        k_in [[buffer(0)]],
    device const float*        v_in [[buffer(1)]],
    device float*              kc   [[buffer(2)]],
    device float*              vc   [[buffer(3)]],
    constant NcStoreRowParams& p    [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= p.head_dim) return;
    ulong dst = ulong(p.pos) * ulong(p.head_dim) + ulong(gid);
    kc[dst] = k_in[gid];
    vc[dst] = v_in[gid];
}

// 20) nc_store_idx_k_f32: store DSA indexer K row at position `pos`.
kernel void nc_store_idx_k_f32(
    device const float*        k_in [[buffer(0)]],
    device float*              kc   [[buffer(1)]],
    constant NcStoreRowParams& p    [[buffer(2)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= p.head_dim) return;
    kc[ulong(p.pos) * ulong(p.head_dim) + ulong(gid)] = k_in[gid];
}
";
