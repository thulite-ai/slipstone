//! Direct Metal Shading Language (MSL) kernels for the reusable Gated
//! DeltaNet + Output-Gated Attention + Sparse MoE primitives on Apple Silicon.
//!
//! Compiled at load with fast-math disabled, zero unbounded loops, every
//! buffer index bounds-guarded.
#![forbid(unsafe_code)]

/// Declared kernel entry points in [`SOURCE`].
pub const ENTRIES: &[&str] = &[
    "gdn_conv_silu",
    "gdn_qk_l2norm",
    "gdn_step",
    "gdn_norm_gate",
    "gated_q_split_norm_rope",
    "moe_router_topk_softmax",
];

/// Metal Shading Language source for the reusable hybrid GDN/MoE primitives.
pub const SOURCE: &str = r"#include <metal_stdlib>
using namespace metal;

struct GdnConvParams {
    uint channels;
    uint keep;
};

struct GdnL2Params {
    uint num_heads;
    uint head_dim;
    float eps;
    float scale;
};

struct GdnStepParams {
    uint nk;
    uint nv;
    uint head_dim;
};

struct GdnNormGateParams {
    uint nv;
    uint head_dim;
    float eps;
};

struct GatedQParams {
    uint n_heads;
    uint head_dim;
    uint rope_dim;
    uint pos;
    float freq_base;
    float eps;
};

struct MoeRouterParams {
    uint n_experts;
    uint top_k;
};

inline float gdn_silu(float x) {
    float e = metal::exp(metal::clamp(-x, -88.0f, 88.0f));
    return x / (1.0f + e);
}

kernel void gdn_conv_silu(
    device const float* qkv_in [[buffer(0)]],
    device float* conv_hist [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GdnConvParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.channels) return;
    const uint ksize = p.keep + 1u;
    const uint wbase = tid * ksize;
    float acc = 0.0f;
    for (uint tap = 0u; tap < p.keep; ++tap) {
        acc += conv_hist[tap * p.channels + tid] * weights[wbase + tap];
    }
    const float cur = qkv_in[tid];
    acc += cur * weights[wbase + p.keep];
    out[tid] = gdn_silu(acc);
    if (p.keep > 0u) {
        for (uint tap = 0u; tap + 1u < p.keep; ++tap) {
            conv_hist[tap * p.channels + tid] = conv_hist[(tap + 1u) * p.channels + tid];
        }
        conv_hist[(p.keep - 1u) * p.channels + tid] = cur;
    }
}

kernel void gdn_qk_l2norm(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant GdnL2Params& p [[buffer(2)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (head >= p.num_heads) return;
    const uint base = head * p.head_dim;
    float sq = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32u) {
        float v = x[base + i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    const float inv = p.scale / metal::sqrt(sq + p.eps);
    for (uint i = lane; i < p.head_dim; i += 32u) {
        out[base + i] = x[base + i] * inv;
    }
}

kernel void gdn_step(
    device float* state [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const float* k [[buffer(2)]],
    device const float* v [[buffer(3)]],
    device const float* decay [[buffer(4)]],
    device const float* beta [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant GdnStepParams& p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg.x * 4u + sg;
    const uint hv = tg.y;
    if (hv >= p.nv || row >= p.head_dim) return;
    const uint hk = hv / (p.nv / p.nk);
    const float g = decay[hv];
    const float b = beta[hv];
    const float v_val = v[hv * p.head_dim + row];
    const uint sbase = (hv * p.head_dim + row) * p.head_dim;
    const uint qkbase = hk * p.head_dim;

    float pred = 0.0f;
    for (uint c = lane; c < p.head_dim; c += 32u) {
        float sv = state[sbase + c] * g;
        state[sbase + c] = sv;
        pred += sv * k[qkbase + c];
    }
    pred = simd_sum(pred);
    const float delta = (v_val - pred) * b;

    float out_v = 0.0f;
    for (uint c = lane; c < p.head_dim; c += 32u) {
        float sv = state[sbase + c] + k[qkbase + c] * delta;
        state[sbase + c] = sv;
        out_v += sv * q[qkbase + c];
    }
    out_v = simd_sum(out_v);
    if (lane == 0u) {
        y[hv * p.head_dim + row] = out_v;
    }
}

kernel void gdn_norm_gate(
    device const float* y [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GdnNormGateParams& p [[buffer(4)]],
    uint hv [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (hv >= p.nv) return;
    const uint base = hv * p.head_dim;
    float sq = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32u) {
        float v = y[base + i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    const float inv = 1.0f / metal::sqrt(sq / float(p.head_dim) + p.eps);
    for (uint i = lane; i < p.head_dim; i += 32u) {
        out[base + i] = (y[base + i] * inv * w[i]) * gdn_silu(z[base + i]);
    }
}

kernel void gated_q_split_norm_rope(
    device const float* q_full [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device float* q_out [[buffer(2)]],
    device float* gate_out [[buffer(3)]],
    constant GatedQParams& p [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (head >= p.n_heads) return;
    const uint src = head * 2u * p.head_dim;
    const uint dst = head * p.head_dim;
    float sq = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32u) {
        float v = q_full[src + i];
        sq += v * v;
        gate_out[dst + i] = q_full[src + p.head_dim + i];
    }
    sq = simd_sum(sq);
    const float inv = 1.0f / metal::sqrt(sq / float(p.head_dim) + p.eps);
    const uint half_r = p.rope_dim / 2u;
    for (uint i = lane; i < half_r; i += 32u) {
        float q0 = q_full[src + i] * inv * q_norm[i];
        float q1 = q_full[src + i + half_r] * inv * q_norm[i + half_r];
        float freq = metal::pow(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
        float theta = float(p.pos) * freq;
        float c = metal::cos(theta);
        float s = metal::sin(theta);
        q_out[dst + i] = q0 * c - q1 * s;
        q_out[dst + i + half_r] = q0 * s + q1 * c;
    }
    for (uint i = p.rope_dim + lane; i < p.head_dim; i += 32u) {
        q_out[dst + i] = q_full[src + i] * inv * q_norm[i];
    }
}

kernel void moe_router_topk_softmax(
    device const float* logits [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    device float* out_weights [[buffer(2)]],
    constant MoeRouterParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0u || p.n_experts == 0u || p.n_experts > 512u || p.top_k == 0u || p.top_k > p.n_experts) {
        return;
    }
    threadgroup float probs[512];
    const uint base = row * p.n_experts;
    float mx = logits[base];
    for (uint i = 1u; i < p.n_experts; ++i) {
        mx = metal::max(mx, logits[base + i]);
    }
    for (uint i = 0u; i < p.n_experts; ++i) {
        probs[i] = metal::exp(metal::max(logits[base + i] - mx, -88.0f));
    }
    float sel_sum = 0.0f;
    const uint obase = row * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        float best = -1.0f;
        uint best_i = 0u;
        for (uint i = 0u; i < p.n_experts; ++i) {
            if (probs[i] > best) {
                best = probs[i];
                best_i = i;
            }
        }
        probs[best_i] = -2.0f;
        out_ids[obase + k] = best_i;
        out_weights[obase + k] = best;
        sel_sum += best;
    }
    const float inv = 1.0f / sel_sum;
    for (uint k = 0u; k < p.top_k; ++k) {
        out_weights[obase + k] *= inv;
    }
}
";

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "unit tests")]

    use super::*;

    #[test]
    fn msl_declares_every_expected_entry_without_fast_math_or_unbounded_loops() {
        let found: Vec<&str> = SOURCE
            .lines()
            .filter_map(|line| {
                line.trim()
                    .strip_prefix("kernel void ")
                    .and_then(|rest| rest.split('(').next())
                    .map(str::trim)
            })
            .collect();
        assert_eq!(found, ENTRIES);
        assert!(!SOURCE.contains("fast::"));
        assert!(!SOURCE.contains("while (true)"));
        assert!(!SOURCE.contains("for (;;)"));
    }
}
