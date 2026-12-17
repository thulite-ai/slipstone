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
    "ptq1_0_gemv",
    "q4_0_gemv",
    "fwht_1024_hadamard",
    "bonsai_rmsnorm",
    "bonsai_swiglu",
    "bonsai_embed_ptq1_fwht_inv",
    "bonsai_gdn_alpha_beta_decay",
    "bonsai_q_split_norm_rope",
    "bonsai_kv_norm_rope_q4_write",
    "bonsai_gqa_q4_splitk",
    "bonsai_gqa_combine_gate",
    "bonsai_residual_add",
    "bonsai_argmax_stage1",
    "bonsai_argmax_stage2",
    "bonsai_mtp_concat_norm",
    "ptq1_0_gemv_swiglu",
    "bonsai_residual_rmsnorm",
    "bonsai_embed_ptq1_fwht_inv_b",
    "gdn_conv_silu_b",
    "gdn_qk_l2norm_pair_b",
    "gdn_step_b",
    "bonsai_q_split_norm_rope_b",
    "bonsai_kv_norm_rope_q4_write_b",
    "bonsai_gqa_q4_splitk_b",
    "bonsai_gqa_combine_gate_b",
    "q4_0_gemv_swiglu",
    "ptq1_0_gemm_sgh",
    "ptq1_0_gemm_swiglu_sgh",
    "q4_0_gemm_sgh",
    "bonsai_argmax_map_chain",
    "bonsai_embed_ptq1_fwht_inv_dev",
    "bonsai_copy_f32",
    "bonsai_top_k_stage1",
    "bonsai_top_k_stage2",
    "bonsai_draft_topk_sample_chain",
    "bonsai_gqa_q4_grouped",
    "bonsai_gqa_q4_flash_b",
    "gdn_conv_silu_tree",
    "gdn_step_tree",
    "gdn_conv_silu_path",
    "gdn_step_path",
    "bonsai_gqa_q4_tree",
    "bonsai_kv_compact_q4",
    "bonsai_gather_rows_f32",
    "bonsai_draft_tree_select_b",
    "lora_project_a_f32",
    "lora_project_b_add_f32",
    "bonsai_embed_q2_k_b",
    "q3_k_gemv_b",
    "tq1_0_gemv_b",
    "bonsai_gdn_alpha_beta_decay_f16",
];

/// Declared Metal 4 matrix-unit kernel entry points in [`MPP_SOURCE`].
pub const MPP_ENTRIES: &[&str] = &[
    "ptq1_0_gemm_mpp8",
    "ptq1_0_gemm_swiglu_mpp8",
    "ptq1_0_gemm_mpp32",
    "ptq1_0_gemm_swiglu_mpp32",
    "q4_0_gemm_mpp8",
    "bonsai_gqa_q4_mpp_b",
    "tq1_0_gemm_mpp32",
];

/// Metal Shading Language source for the reusable hybrid GDN/MoE primitives.
pub const SOURCE: &str = r"#include <metal_stdlib>
#include <metal_simdgroup_matrix>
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
    uint tiled_hk;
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

struct Ptq1GemvParams {
    uint rows;
    uint k;
    uint row_bytes;
    uint nb;
};

struct Q4GemvParams {
    uint rows;
    uint k;
    uint row_bytes;
    uint nb;
};

struct FwhtParams {
    uint n;
    uint flags;
    uint perm_hd;
    uint perm_nk;
    uint perm_rep;
};

struct RmsNormParams {
    uint rows;
    uint dim;
    float eps;
};

struct SwiGluParams {
    uint n;
};

struct EmbedPtq1Params {
    uint tok_id;
    uint hidden;
    uint row_bytes;
};

struct GdnDecayParams {
    uint nv;
    uint hidden;
};

struct BonsaiQSplitParams {
    uint n_heads;
    uint head_dim;
    uint rope_dim;
    float eps;
};

struct KvWriteParams {
    uint n_kv_heads;
    uint head_dim;
    uint rope_dim;
    uint pos;
    uint max_seq;
    float eps;
};

struct GqaSplitParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint seq_len;
    uint max_seq;
    uint n_splits;
    float scale;
};

struct GqaCombineParams {
    uint n_heads;
    uint head_dim;
    uint n_splits;
};

struct ResidualAddParams {
    uint n;
};

struct ArgmaxParams {
    uint n;
};

struct MtpConcatNormParams {
    uint hidden;
    float eps;
};

struct Ptq1GemmBParams {
    uint rows;
    uint k;
    uint row_bytes;
    uint nb;
    uint batch;
};

struct EmbedPtq1BParams {
    uint hidden;
    uint row_bytes;
    uint batch;
};

struct GdnConvBParams {
    uint channels;
    uint keep;
    uint batch;
};

struct GdnQkPairBParams {
    uint nk;
    uint head_dim;
    uint conv_c;
    uint batch;
    float eps;
    float q_scale;
};

struct GdnStepBParams {
    uint nk;
    uint nv;
    uint head_dim;
    uint conv_c;
    uint v_offset;
    uint batch;
    uint tiled_hk;
    uint write_y;
};

struct BonsaiQSplitBParams {
    uint n_heads;
    uint head_dim;
    uint rope_dim;
    uint batch;
    float eps;
};

struct KvWriteBParams {
    uint n_kv_heads;
    uint head_dim;
    uint rope_dim;
    uint pos0;
    uint max_seq;
    uint batch;
    float eps;
};

struct GqaSplitBParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint pos0;
    uint max_seq;
    uint n_splits;
    uint batch;
    float scale;
};

struct GqaCombineBParams {
    uint n_heads;
    uint head_dim;
    uint n_splits;
    uint batch;
};

struct Q4GemmBParams {
    uint rows;
    uint k;
    uint row_bytes;
    uint nb;
    uint batch;
};

struct ArgmaxChainParams {
    uint n;
    uint slot;
};

struct EmbedPtq1DevParams {
    uint hidden;
    uint row_bytes;
    uint vocab;
    uint tok_off;
    uint batch;
};

struct CopyF32Params {
    uint dst_off;
    uint src_off;
    uint count;
};

struct TopkS1Params {
    uint vocab;
    uint batch;
    uint k;
    uint n_blocks;
};

struct TopkS2Params {
    uint n_cand;
    uint batch;
    uint k;
};

struct DraftTopkSampleParams {
    uint n_cand;
    uint k;
    uint slot;
    uint base_pos;
    uint seed_lo;
    uint seed_hi;
    float q_temp;
    uint id_map_len;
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
    const uint hk = (p.tiled_hk != 0u) ? (hv % p.nk) : (hv / (p.nv / p.nk));
    const float g = decay[hv];
    const float b = beta[hv];
    const float v_val = v[hv * p.head_dim + row];
    const uint sbase = (hv * p.head_dim + row) * p.head_dim;
    const uint qkbase = hk * p.head_dim;

    if (p.head_dim == 128u) {
        const float k0 = k[qkbase + lane];
        const float k1 = k[qkbase + lane + 32u];
        const float k2 = k[qkbase + lane + 64u];
        const float k3 = k[qkbase + lane + 96u];
        float s0 = state[sbase + lane] * g;
        float s1 = state[sbase + lane + 32u] * g;
        float s2 = state[sbase + lane + 64u] * g;
        float s3 = state[sbase + lane + 96u] * g;
        float pred = simd_sum(fma(s0, k0, fma(s1, k1, fma(s2, k2, s3 * k3))));
        const float delta = (v_val - pred) * b;
        s0 = fma(k0, delta, s0);
        s1 = fma(k1, delta, s1);
        s2 = fma(k2, delta, s2);
        s3 = fma(k3, delta, s3);
        state[sbase + lane] = s0;
        state[sbase + lane + 32u] = s1;
        state[sbase + lane + 64u] = s2;
        state[sbase + lane + 96u] = s3;
        const float q0 = q[qkbase + lane];
        const float q1 = q[qkbase + lane + 32u];
        const float q2 = q[qkbase + lane + 64u];
        const float q3 = q[qkbase + lane + 96u];
        float out_v = simd_sum(fma(s0, q0, fma(s1, q1, fma(s2, q2, s3 * q3))));
        if (lane == 0u) {
            y[hv * 128u + row] = out_v;
        }
        return;
    }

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
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint hv = tg.x;
    const uint bi = tg.y;
    if (hv >= p.nv) return;
    const ulong base = ulong(bi * p.nv + hv) * ulong(p.head_dim);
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

inline float ptq1_sum8(float v) {
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float ptq1_udot5_word(uint word, float4 x0, float4 x1, float4 x2, float4 x3, float4 x4) {
    // Unpacks 5 x 4 trits shifted to {0, 1, 2} using 16-bit ushort4 ALU (2x
    // throughput on Apple GPUs); the -1 offset is subtracted once per 128-elem
    // block via the precomputed block_xsum.
    ushort4 q = ushort4(as_type<uchar4>(word));
    ushort4 q3 = q * ushort(3u);
    float s = dot(float4(q3 >> 8u), x0); q = q3 & ushort(0xFFu); q3 = q * ushort(3u);
    s += dot(float4(q3 >> 8u), x1);      q = q3 & ushort(0xFFu); q3 = q * ushort(3u);
    s += dot(float4(q3 >> 8u), x2);      q = q3 & ushort(0xFFu); q3 = q * ushort(3u);
    s += dot(float4(q3 >> 8u), x3);      q = q3 & ushort(0xFFu); q3 = q * ushort(3u);
    s += dot(float4(q3 >> 8u), x4);
    return s;
}

kernel void ptq1_0_gemv(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Ptq1GemvParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    // 256 threads (8 simdgroups) -> 32 output rows/TG, 8 lanes/row.
    // Stages 8 PTQ1_0 blocks (1024 floats = 4 KiB) of `x` + their 8 block sums
    // into threadgroup SRAM once per tile and reuses across all 32 rows.
    threadgroup float4 xs4[256];
    threadgroup float xsum[8];
    const uint r0 = tg * 32u;
    if (r0 >= p.rows) return;
    const uint qsg = (sg << 2u) | (lane >> 3u); // 0..31 (which row in TG)
    const uint ql = lane & 7u;                  // 0..7  (which block in tile)
    const uint row = r0 + qsg;
    const bool valid = row < p.rows;
    const ulong rb_u32 = ulong(p.row_bytes >> 2u);
    device const uint* wrow = reinterpret_cast<device const uint*>(w) + ulong(valid ? row : r0) * rb_u32;
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    float acc = 0.0f;
    for (uint b0 = 0u; b0 < p.nb; b0 += 8u) {
        const uint k_vec = b0 * 32u + tid;
        const float4 xv = (k_vec * 4u < p.k) ? x4[k_vec] : float4(0.0f);
        xs4[tid] = xv;
        // Each simdgroup `sg` (0..7) loads exactly block `sg`'s 32 float4s, so
        // one `simd_sum` computes block `sg`'s exact 128-element sum for free!
        const float bsum = simd_sum((xv.x + xv.y) + (xv.z + xv.w));
        if (lane == 0u) {
            xsum[sg] = bsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint b = b0 + ql;
        if (valid && b < p.nb) {
            device const uint* blk = wrow + ulong(b) * 7ul;
            threadgroup const float4* xb4 = xs4 + ql * 32u;

            // Stage c = 16 (4 uint words -> 80 weights).
            float s = ptq1_udot5_word(blk[0], xb4[0], xb4[4], xb4[8],  xb4[12], xb4[16])
                    + ptq1_udot5_word(blk[1], xb4[1], xb4[5], xb4[9],  xb4[13], xb4[17])
                    + ptq1_udot5_word(blk[2], xb4[2], xb4[6], xb4[10], xb4[14], xb4[18])
                    + ptq1_udot5_word(blk[3], xb4[3], xb4[7], xb4[11], xb4[15], xb4[19]);

            // Stage c = 8 (2 uint words -> 40 weights).
            s += ptq1_udot5_word(blk[4], xb4[20], xb4[22], xb4[24], xb4[26], xb4[28])
               + ptq1_udot5_word(blk[5], xb4[21], xb4[23], xb4[25], xb4[27], xb4[29]);

            // Tail qh[2] + FP16 scale d (word 6 -> 8 weights + scale).
            const uint tail = blk[6];
            const float d = float(as_type<half>(ushort(tail >> 16u)));
            const float4 t_lo = xb4[30];
            const float4 t_hi = xb4[31];
            const float4 tx0 = float4(t_lo.x, t_lo.z, t_hi.x, t_hi.z);
            const float4 tx1 = float4(t_lo.y, t_lo.w, t_hi.y, t_hi.w);
            ushort2 qq = ushort2(ushort(tail & 0xFFu), ushort((tail >> 8u) & 0xFFu));
            ushort2 qq3 = qq * ushort(3u);
            float2 h0 = float2(qq3 >> 8u); qq = qq3 & ushort(0xFFu); qq3 = qq * ushort(3u);
            float2 h1 = float2(qq3 >> 8u); qq = qq3 & ushort(0xFFu); qq3 = qq * ushort(3u);
            float2 h2 = float2(qq3 >> 8u); qq = qq3 & ushort(0xFFu); qq3 = qq * ushort(3u);
            float2 h3 = float2(qq3 >> 8u);
            s += dot(float4(h0.x, h1.x, h2.x, h3.x), tx0)
               + dot(float4(h0.y, h1.y, h2.y, h3.y), tx1);

            acc = fma(s - xsum[ql], d, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc = ptq1_sum8(acc);
    if (valid && ql == 0u) {
        y[row] = acc;
    }
}
inline float q4_dot_block_1(
    device const uchar* blk,
    threadgroup const float4* xb4,
    float bsum)
{
    // Q4_0 blocks are 18 bytes (2-byte aligned): 1 FP16 scale + 8 ushorts (16 bytes).
    device const ushort* b16 = reinterpret_cast<device const ushort*>(blk);
    const float d = float(as_type<half>(b16[0]));
    float s = 0.0f;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const uchar2 u0 = as_type<uchar2>(b16[1u + 2u * g]);
        const uchar2 u1 = as_type<uchar2>(b16[2u + 2u * g]);
        const uchar4 q = uchar4(u0.x, u0.y, u1.x, u1.y);
        s += dot(float4(q & uchar(0x0Fu)), xb4[g])
           + dot(float4(q >> 4u), xb4[4u + g]);
    }
    return (s - 8.0f * bsum) * d;
}

// Bandwidth-saturated Q4_0 GEMV for B = 1.
// 256 threads (8 simdgroups) -> 32 output rows/TG, 8 lanes/row, staging 32 Q4_0
// blocks (1024 floats = 4 KiB) of `x` + exact block sums into threadgroup SRAM.
// Grid: (ceil(rows / 32), 1, 1), Block: (256, 1, 1).
kernel void q4_0_gemv(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Q4GemvParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float4 xs4[256];
    threadgroup float xsum[32];
    const uint r0 = tg * 32u;
    if (r0 >= p.rows) return;
    const uint qsg = (sg << 2u) | (lane >> 3u);
    const uint ql = lane & 7u;
    const uint row = r0 + qsg;
    const bool valid = row < p.rows;
    device const uchar* wrow = w + ulong(valid ? row : r0) * ulong(p.row_bytes);
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    float acc = 0.0f;
    for (uint b0 = 0u; b0 < p.nb; b0 += 32u) {
        const uint k_vec = b0 * 8u + tid;
        const float4 xv = (k_vec * 4u < p.k) ? x4[k_vec] : float4(0.0f);
        xs4[tid] = xv;
        const float bsum = ptq1_sum8((xv.x + xv.y) + (xv.z + xv.w));
        if (ql == 0u) {
            xsum[qsg] = bsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            #pragma unroll
            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint lb = pass * 8u + ql;
                const uint b = b0 + lb;
                if (b < p.nb) {
                    acc += q4_dot_block_1(wrow + ulong(b) * 18ul, xs4 + lb * 8u, xsum[lb]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc = ptq1_sum8(acc);
    if (valid && ql == 0u) {
        y[row] = acc;
    }
}

kernel void fwht_1024_hadamard(
    device const float* x [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant FwhtParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint blk = tg.x;
    const uint bi = tg.y;
    const uint base = blk * 1024u;
    if (base + 1024u > p.n || tid >= 256u) return;
    const ulong row_off = ulong(bi) * ulong(p.n);
    threadgroup float smem[1024];
    const bool has_signs = (p.flags & 1u) != 0u;
    const bool inverse = (p.flags & 2u) != 0u;
    const bool do_perm = (p.flags & 4u) != 0u;

    for (uint slot = 0u; slot < 4u; ++slot) {
        const uint local_i = tid + slot * 256u;
        const uint g = base + local_i;
        uint src = g;
        if (do_perm) {
            const uint d_idx = g % p.perm_hd;
            const uint tmp = g / p.perm_hd;
            const uint r_idx = tmp % p.perm_rep;
            const uint k_idx = tmp / p.perm_rep;
            src = (r_idx * p.perm_nk + k_idx) * p.perm_hd + d_idx;
        }
        float v = x[row_off + src];
        if (has_signs && !inverse) {
            v *= signs[g];
        }
        smem[local_i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stage = 0u; stage < 10u; ++stage) {
        const uint h = 1u << stage;
        const uint mask = h - 1u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint pair = tid + pass * 256u;
            const uint block_id = pair >> stage;
            const uint j = pair & mask;
            const uint i0 = (block_id << (stage + 1u)) + j;
            const uint i1 = i0 + h;
            const float a = smem[i0];
            const float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float scale = 0.03125f; // 1 / sqrt(1024) = 1/32
    for (uint slot = 0u; slot < 4u; ++slot) {
        const uint local_i = tid + slot * 256u;
        const uint g = base + local_i;
        float v = smem[local_i] * scale;
        if (has_signs && inverse) {
            v *= signs[g];
        }
        out[row_off + g] = v;
    }
}

kernel void bonsai_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.rows || p.dim == 0u) return;
    threadgroup float sm[8];
    const ulong base = ulong(row) * ulong(p.dim);
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        const float v = x[base + i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sm[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        total_sq += sm[i];
    }
    const float inv = 1.0f / metal::sqrt(total_sq / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += 256u) {
        out[base + i] = x[base + i] * inv * w[i];
    }
}

kernel void bonsai_swiglu(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant SwiGluParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.n) return;
    out[tid] = gdn_silu(gate[tid]) * up[tid];
}

// Fused PTQ1_0 embedding row unpack + 1024-pt inverse FWHT + signs.
// Grid: (hidden / 1024, 1, 1), Block: (256, 1, 1).
kernel void bonsai_embed_ptq1_fwht_inv(
    device const uchar* w [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedPtq1Params& p [[buffer(3)]],
    uint chunk [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint base = chunk * 1024u;
    if (base + 1024u > p.hidden) return;
    threadgroup float smem[1024];
    const ulong row_off = ulong(p.tok_id) * ulong(p.row_bytes);
    const uint blk_base = chunk * 8u;
    const uint pow3[5] = { 1u, 3u, 9u, 27u, 81u };

    for (uint slot = 0u; slot < 4u; ++slot) {
        const uint local_i = tid + slot * 256u;
        const uint blk_i = blk_base + (local_i >> 7u);
        const uint j = local_i & 127u;
        device const uchar* blk = w + row_off + ulong(blk_i) * 28ul;
        const ushort d_bits = ushort(blk[26]) | (ushort(blk[27]) << 8u);
        const float scale = float(as_type<half>(d_bits));
        uint b_idx;
        uint k_idx;
        if (j < 80u) {
            b_idx = j & 15u;
            k_idx = j >> 4u;
        } else if (j < 120u) {
            const uint r = j - 80u;
            b_idx = 16u + (r & 7u);
            k_idx = r >> 3u;
        } else {
            const uint r = j - 120u;
            b_idx = 24u + (r & 1u);
            k_idx = r >> 1u;
        }
        const uint byte_v = uint(blk[b_idx]);
        const uint trit = (((byte_v * pow3[k_idx]) & 255u) * 3u) >> 8u;
        smem[local_i] = float(int(trit) - 1) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stage = 0u; stage < 10u; ++stage) {
        const uint h = 1u << stage;
        const uint mask = h - 1u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint pair = tid + pass * 256u;
            const uint block_id = pair >> stage;
            const uint j = pair & mask;
            const uint i0 = (block_id << (stage + 1u)) + j;
            const uint i1 = i0 + h;
            const float a = smem[i0];
            const float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float norm_s = 0.03125f;
    for (uint slot = 0u; slot < 4u; ++slot) {
        const uint local_i = tid + slot * 256u;
        const uint g = base + local_i;
        out[g] = smem[local_i] * norm_s * signs[g];
    }
}

// Fused F32 alpha/beta GEMV + GDN decay/beta gates:
// decay[h] = exp(ssm_a[h] * softplus(dot(ssm_alpha[h], norm_x) + dt_bias[h]))
// beta[h]  = sigmoid(dot(ssm_beta[h], norm_x))
// Grid: (nv, 1, 1), Block: (256, 1, 1).
kernel void bonsai_gdn_alpha_beta_decay(
    device const float* ssm_alpha [[buffer(0)]],
    device const float* ssm_beta [[buffer(1)]],
    device const float* norm_x [[buffer(2)]],
    device const float* ssm_a [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* decay_out [[buffer(5)]],
    device float* beta_out [[buffer(6)]],
    constant GdnDecayParams& p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tg.x;
    const uint bi = tg.y;
    if (h >= p.nv) return;
    threadgroup float sm_a[8];
    threadgroup float sm_b[8];
    const ulong row_off = ulong(h) * ulong(p.hidden);
    const ulong x_off = ulong(bi) * ulong(p.hidden);
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256u) {
        const float xv = norm_x[x_off + i];
        acc_a += ssm_alpha[row_off + i] * xv;
        acc_b += ssm_beta[row_off + i] * xv;
    }
    acc_a = simd_sum(acc_a);
    acc_b = simd_sum(acc_b);
    if (lane == 0u) {
        sm_a[sg] = acc_a;
        sm_b[sg] = acc_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float alpha = 0.0f;
        float beta_raw = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            alpha += sm_a[i];
            beta_raw += sm_b[i];
        }
        const float u = alpha + dt_bias[h];
        const float sp = metal::max(u, 0.0f) + metal::log(1.0f + metal::exp(-metal::fabs(u)));
        const uint out_idx = bi * p.nv + h;
        decay_out[out_idx] = metal::exp(ssm_a[h] * sp);
        beta_out[out_idx] = 1.0f / (1.0f + metal::exp(metal::clamp(-beta_raw, -88.0f, 88.0f)));
    }
}

// Q/gate split + Q RMSNorm + partial NeoX RoPE using host-precomputed f64 cos/sin pairs.
// Grid: (n_heads, 1, 1), Block: (32, 1, 1).
kernel void bonsai_q_split_norm_rope(
    device const float* q_full [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device float* q_out [[buffer(2)]],
    device float* gate_out [[buffer(3)]],
    constant float2* rope_cs [[buffer(4)]],
    constant BonsaiQSplitParams& p [[buffer(5)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (head >= p.n_heads) return;
    const uint src = head * 2u * p.head_dim;
    const uint dst = head * p.head_dim;
    float sq = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32u) {
        const float v = q_full[src + i];
        sq += v * v;
        gate_out[dst + i] = q_full[src + p.head_dim + i];
    }
    sq = simd_sum(sq);
    const float inv = 1.0f / metal::sqrt(sq / float(p.head_dim) + p.eps);
    const uint half_r = p.rope_dim / 2u;
    for (uint i = lane; i < half_r; i += 32u) {
        const float q0 = q_full[src + i] * inv * q_norm[i];
        const float q1 = q_full[src + i + half_r] * inv * q_norm[i + half_r];
        const float2 cs = rope_cs[i];
        q_out[dst + i] = q0 * cs.x - q1 * cs.y;
        q_out[dst + i + half_r] = q0 * cs.y + q1 * cs.x;
    }
    for (uint i = p.rope_dim + lane; i < p.head_dim; i += 32u) {
        q_out[dst + i] = q_full[src + i] * inv * q_norm[i];
    }
}

// K RMSNorm + partial NeoX RoPE + bit-exact Q4_0 KV cache write ([hkv, max_seq, 144 B]).
// Grid: (n_kv_heads, 1, 1), Block: (256, 1, 1) (head_dim == 256).
kernel void bonsai_kv_norm_rope_q4_write(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]],
    constant float2* rope_cs [[buffer(5)]],
    constant KvWriteParams& p [[buffer(6)]],
    uint hkv [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (hkv >= p.n_kv_heads || p.head_dim != 256u || p.pos >= p.max_seq) return;
    threadgroup float sm_k[256];
    threadgroup float sm_w[8];

    const uint idx = hkv * 256u + tid;
    const float k_raw = k_in[idx];
    const float v_raw = v_in[idx];

    float sq = simd_sum(k_raw * k_raw);
    if (lane == 0u) {
        sm_w[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        total_sq += sm_w[i];
    }
    const float inv = 1.0f / metal::sqrt(total_sq / 256.0f + p.eps);
    float k_val = k_raw * inv * k_norm[tid];
    sm_k[tid] = k_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.rope_dim) {
        const uint half_r = p.rope_dim / 2u;
        const bool is_lo = tid < half_r;
        const uint pair_i = is_lo ? tid : (tid - half_r);
        const float2 cs = rope_cs[pair_i];
        const float k0 = sm_k[pair_i];
        const float k1 = sm_k[pair_i + half_r];
        k_val = is_lo ? (k0 * cs.x - k1 * cs.y) : (k0 * cs.y + k1 * cs.x);
    }

    const ulong row_idx = ulong(hkv) * ulong(p.max_seq) + ulong(p.pos);
    const ulong blk_off = row_idx * 144ul + ulong(sg) * 18ul;

    // Quantize K across 32-lane simdgroup -> 1 Q4_0 block (18 B)
    {
        const float amax = simd_max(metal::fabs(k_val));
        const half hd = half(amax / 7.0f);
        const float d = float(hd);
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const int q = metal::clamp(int(metal::rint(k_val * inv_d + 8.0f)), 0, 15);
        const int q_hi = simd_shuffle_down(q, 16u);
        device uchar* dst = k_cache + blk_off;
        if (lane == 0u) {
            const ushort bits = as_type<ushort>(hd);
            dst[0] = uchar(bits & 0xFFu);
            dst[1] = uchar(bits >> 8u);
        }
        if (lane < 16u) {
            dst[2u + lane] = uchar(q | (q_hi << 4));
        }
    }

    // Quantize V across 32-lane simdgroup -> 1 Q4_0 block (18 B)
    {
        const float amax = simd_max(metal::fabs(v_raw));
        const half hd = half(amax / 7.0f);
        const float d = float(hd);
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const int q = metal::clamp(int(metal::rint(v_raw * inv_d + 8.0f)), 0, 15);
        const int q_hi = simd_shuffle_down(q, 16u);
        device uchar* dst = v_cache + blk_off;
        if (lane == 0u) {
            const ushort bits = as_type<ushort>(hd);
            dst[0] = uchar(bits & 0xFFu);
            dst[1] = uchar(bits >> 8u);
        }
        if (lane < 16u) {
            dst[2u + lane] = uchar(q | (q_hi << 4));
        }
    }
}

// Split-K Q4_0 Grouped-Query Attention with online FlashAttention softmax in exact FP32.
// Grid: (n_heads, n_splits, 1), Block: (256, 1, 1) (head_dim == 256).
kernel void bonsai_gqa_q4_splitk(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* part_m [[buffer(3)]],
    device float* part_l [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    constant GqaSplitParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint split = tgid.y;
    if (h >= p.n_heads || split >= p.n_splits || p.head_dim != 256u) return;

    const uint part_idx = h * p.n_splits + split;
    const uint t_start = uint((ulong(p.seq_len) * ulong(split)) / ulong(p.n_splits));
    const uint t_end = uint((ulong(p.seq_len) * ulong(split + 1u)) / ulong(p.n_splits));
    if (t_start >= t_end) {
        if (tid == 0u) {
            part_m[part_idx] = -INFINITY;
            part_l[part_idx] = 0.0f;
        }
        part_o[ulong(part_idx) * 256ul + tid] = 0.0f;
        return;
    }

    threadgroup float sm_dot[2][8];
    const uint hkv = h / (p.n_heads / p.n_kv_heads);
    const float q_val = q[h * 256u + tid] * p.scale;
    const uint nib_byte = 2u + (lane & 15u);
    const uint nib_shift = (lane >= 16u) ? 4u : 0u;
    const ulong kv_head_base = ulong(hkv) * ulong(p.max_seq) * 144ul + ulong(sg) * 18ul;

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        const uint parity = (t - t_start) & 1u;
        const ulong blk_off = kv_head_base + ulong(t) * 144ul;
        device const uchar* kb = k_cache + blk_off;
        const ushort dk_bits = ushort(kb[0]) | (ushort(kb[1]) << 8u);
        const float dk = float(as_type<half>(dk_bits));
        const float kv = (float((kb[nib_byte] >> nib_shift) & 15u) - 8.0f) * dk;
        float dot_sg = simd_sum(q_val * kv);
        if (lane == 0u) {
            sm_dot[parity][sg] = dot_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            score += sm_dot[parity][i];
        }
        const float m_new = metal::max(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - m_new);
        const float w = metal::exp(score - m_new);
        l = l * alpha + w;
        device const uchar* vb = v_cache + blk_off;
        const ushort dv_bits = ushort(vb[0]) | (ushort(vb[1]) << 8u);
        const float dv = float(as_type<half>(dv_bits));
        const float vv = (float((vb[nib_byte] >> nib_shift) & 15u) - 8.0f) * dv;
        acc = acc * alpha + w * vv;
        m = m_new;
    }

    if (tid == 0u) {
        part_m[part_idx] = m;
        part_l[part_idx] = l;
    }
    part_o[ulong(part_idx) * 256ul + tid] = acc;
}

// Combine split-K GQA partials + apply sigmoid output gate.
// Grid: (n_heads, 1, 1), Block: (256, 1, 1).
kernel void bonsai_gqa_combine_gate(
    device const float* part_m [[buffer(0)]],
    device const float* part_l [[buffer(1)]],
    device const float* part_o [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant GqaCombineParams& p [[buffer(5)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (h >= p.n_heads || tid >= p.head_dim) return;
    const uint base = h * p.n_splits;
    float m_max = -INFINITY;
    for (uint s = 0u; s < p.n_splits; ++s) {
        if (part_l[base + s] > 0.0f) {
            m_max = metal::max(m_max, part_m[base + s]);
        }
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (uint s = 0u; s < p.n_splits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.0f) {
            const float corr = metal::exp(part_m[base + s] - m_max);
            l_sum += ls * corr;
            o_sum += part_o[ulong(base + s) * ulong(p.head_dim) + tid] * corr;
        }
    }
    const uint out_idx = h * p.head_dim + tid;
    const float attn_v = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
    const float g = 1.0f / (1.0f + metal::exp(metal::clamp(-gate[out_idx], -88.0f, 88.0f)));
    out[out_idx] = attn_v * g;
}

kernel void bonsai_residual_add(
    device float* h [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    constant ResidualAddParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.n) return;
    h[tid] += delta[tid];
}

// Deterministic two-stage batched argmax over logits (ties break to lowest index).
// Stage 1 Grid: (256, batch, 1), Block: (256, 1, 1).
kernel void bonsai_argmax_stage1(
    device const float* logits [[buffer(0)]],
    device float* out_val [[buffer(1)]],
    device uint* out_idx [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 grid [[threadgroups_per_grid]])
{
    threadgroup float sm_v[256];
    threadgroup uint sm_i[256];
    const uint blk = tg.x;
    const uint bi = tg.y;
    const uint n_blks = grid.x;
    device const float* row_logits = logits + ulong(bi) * ulong(p.n);
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    const uint stride = n_blks * 256u;
    for (uint idx = blk * 256u + tid; idx < p.n; idx += stride) {
        const float v = row_logits[idx];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    sm_v[tid] = best_v;
    sm_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const float ov = sm_v[tid + s];
            const uint oi = sm_i[tid + s];
            if (ov > sm_v[tid] || (ov == sm_v[tid] && oi < sm_i[tid])) {
                sm_v[tid] = ov;
                sm_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        const uint out_off = bi * n_blks + blk;
        out_val[out_off] = sm_v[0];
        out_idx[out_off] = sm_i[0];
    }
}

// Stage 2 Grid: (1, batch, 1), Block: (256, 1, 1).
kernel void bonsai_argmax_stage2(
    device const float* in_val [[buffer(0)]],
    device const uint* in_idx [[buffer(1)]],
    device uint* out_id [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sm_v[256];
    threadgroup uint sm_i[256];
    const uint bi = tg.y;
    const uint base = bi * p.n;
    if (tid < p.n) {
        sm_v[tid] = in_val[base + tid];
        sm_i[tid] = in_idx[base + tid];
    } else {
        sm_v[tid] = -INFINITY;
        sm_i[tid] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const float ov = sm_v[tid + s];
            const uint oi = sm_i[tid + s];
            if (ov > sm_v[tid] || (ov == sm_v[tid] && oi < sm_i[tid])) {
                sm_v[tid] = ov;
                sm_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_id[bi] = sm_i[0];
    }
}

// MTP [RMSNorm(embd[bi], enorm), RMSNorm(h_prev[bi], hnorm)] concat into [batch, 2 * hidden].
// Grid: (2, batch, 1), Block: (256, 1, 1).
kernel void bonsai_mtp_concat_norm(
    device const float* embd [[buffer(0)]],
    device const float* h_prev [[buffer(1)]],
    device const float* enorm [[buffer(2)]],
    device const float* hnorm [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant MtpConcatNormParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint half_idx = tg.x;
    const uint bi = tg.y;
    if (half_idx >= 2u || p.hidden == 0u) return;
    threadgroup float sm[8];
    const ulong in_off = ulong(bi) * ulong(p.hidden);
    const ulong out_off = ulong(bi) * 2ul * ulong(p.hidden) + ulong(half_idx) * ulong(p.hidden);
    device const float* src = ((half_idx == 0u) ? embd : h_prev) + in_off;
    device const float* nw = (half_idx == 0u) ? enorm : hnorm;
    device float* dst = out + out_off;
    float sq = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256u) {
        const float v = src[i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sm[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        total_sq += sm[i];
    }
    const float inv = 1.0f / metal::sqrt(total_sq / float(p.hidden) + p.eps);
    for (uint i = tid; i < p.hidden; i += 256u) {
        dst[i] = src[i] * inv * nw[i];
    }
}

inline float ptq1_dot_block_1(
    device const uint* blk,
    threadgroup const float4* xb4,
    float bsum)
{
    float s = ptq1_udot5_word(blk[0], xb4[0], xb4[4], xb4[8],  xb4[12], xb4[16])
            + ptq1_udot5_word(blk[1], xb4[1], xb4[5], xb4[9],  xb4[13], xb4[17])
            + ptq1_udot5_word(blk[2], xb4[2], xb4[6], xb4[10], xb4[14], xb4[18])
            + ptq1_udot5_word(blk[3], xb4[3], xb4[7], xb4[11], xb4[15], xb4[19])
            + ptq1_udot5_word(blk[4], xb4[20], xb4[22], xb4[24], xb4[26], xb4[28])
            + ptq1_udot5_word(blk[5], xb4[21], xb4[23], xb4[25], xb4[27], xb4[29]);
    const uint tail = blk[6];
    const float d = float(as_type<half>(ushort(tail >> 16u)));
    const float4 t_lo = xb4[30];
    const float4 t_hi = xb4[31];
    const float4 tx0 = float4(t_lo.x, t_lo.z, t_hi.x, t_hi.z);
    const float4 tx1 = float4(t_lo.y, t_lo.w, t_hi.y, t_hi.w);
    ushort2 qq = ushort2(ushort(tail & 0xFFu), ushort((tail >> 8u) & 0xFFu));
    ushort2 qq3 = qq * ushort(3u);
    float2 h0 = float2(qq3 >> 8u); qq = qq3 & ushort(0xFFu); qq3 = qq * ushort(3u);
    float2 h1 = float2(qq3 >> 8u); qq = qq3 & ushort(0xFFu); qq3 = qq * ushort(3u);
    float2 h2 = float2(qq3 >> 8u); qq = qq3 & ushort(0xFFu); qq3 = qq * ushort(3u);
    float2 h3 = float2(qq3 >> 8u);
    s += dot(float4(h0.x, h1.x, h2.x, h3.x), tx0)
       + dot(float4(h0.y, h1.y, h2.y, h3.y), tx1);
    return (s - bsum) * d;
}

// Fused FFN gate + up PTQ1_0 GEMV + SwiGLU for B = 1.
// Grid: (ceil(rows / 32), 1, 1), Block: (256, 1, 1).
kernel void ptq1_0_gemv_swiglu(
    device const uchar* w_gate [[buffer(0)]],
    device const uchar* w_up [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Ptq1GemvParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float4 xs4[256];
    threadgroup float xsum[8];
    const uint r0 = tg * 32u;
    if (r0 >= p.rows) return;
    const uint qsg = (sg << 2u) | (lane >> 3u);
    const uint ql = lane & 7u;
    const uint row = r0 + qsg;
    const bool valid = row < p.rows;
    const ulong rb_u32 = ulong(p.row_bytes >> 2u);
    const ulong row_off = ulong(valid ? row : r0) * rb_u32;
    device const uint* wg_row = reinterpret_cast<device const uint*>(w_gate) + row_off;
    device const uint* wu_row = reinterpret_cast<device const uint*>(w_up) + row_off;
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b0 = 0u; b0 < p.nb; b0 += 8u) {
        const uint k_vec = b0 * 32u + tid;
        const float4 xv = (k_vec * 4u < p.k) ? x4[k_vec] : float4(0.0f);
        xs4[tid] = xv;
        const float bsum = simd_sum((xv.x + xv.y) + (xv.z + xv.w));
        if (lane == 0u) {
            xsum[sg] = bsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint b = b0 + ql;
        if (valid && b < p.nb) {
            threadgroup const float4* xb4 = xs4 + ql * 32u;
            const float bs = xsum[ql];
            acc_g += ptq1_dot_block_1(wg_row + ulong(b) * 7ul, xb4, bs);
            acc_u += ptq1_dot_block_1(wu_row + ulong(b) * 7ul, xb4, bs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc_g = ptq1_sum8(acc_g);
    acc_u = ptq1_sum8(acc_u);
    if (valid && ql == 0u) {
        out[row] = gdn_silu(acc_g) * acc_u;
    }
}

// Fused in-place residual add + RMSNorm: h += delta; out = rmsnorm(h, w).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
kernel void bonsai_residual_rmsnorm(
    device float* h [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant RmsNormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.rows || p.dim == 0u) return;
    threadgroup float sm[8];
    const ulong base = ulong(row) * ulong(p.dim);
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        const float v = h[base + i] + delta[base + i];
        h[base + i] = v;
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sm[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        total_sq += sm[i];
    }
    const float inv = 1.0f / metal::sqrt(total_sq / float(p.dim) + p.eps);
    for (uint i = tid; i < p.dim; i += 256u) {
        out[base + i] = h[base + i] * inv * w[i];
    }
}

// Batched PTQ1_0 embedding row unpack + 1024-pt inverse FWHT + signs.
// Grid: (hidden / 1024, batch, 1), Block: (256, 1, 1).
kernel void bonsai_embed_ptq1_fwht_inv_b(
    device const uchar* w [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint* tok_ids [[buffer(3)]],
    constant EmbedPtq1BParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint chunk = tg.x;
    const uint bi = tg.y;
    const uint base = chunk * 1024u;
    if (bi >= p.batch || base + 1024u > p.hidden) return;
    threadgroup float smem[1024];
    const ulong row_off = ulong(tok_ids[bi]) * ulong(p.row_bytes);
    const ulong out_off = ulong(bi) * ulong(p.hidden);
    const uint blk_base = chunk * 8u;
    const uint pow3[5] = { 1u, 3u, 9u, 27u, 81u };

    for (uint slot = 0u; slot < 4u; ++slot) {
        const uint local_i = tid + slot * 256u;
        const uint blk_i = blk_base + (local_i >> 7u);
        const uint j = local_i & 127u;
        device const uchar* blk = w + row_off + ulong(blk_i) * 28ul;
        const ushort d_bits = ushort(blk[26]) | (ushort(blk[27]) << 8u);
        const float scale = float(as_type<half>(d_bits));
        uint b_idx;
        uint k_idx;
        if (j < 80u) {
            b_idx = j & 15u;
            k_idx = j >> 4u;
        } else if (j < 120u) {
            const uint r = j - 80u;
            b_idx = 16u + (r & 7u);
            k_idx = r >> 3u;
        } else {
            const uint r = j - 120u;
            b_idx = 24u + (r & 1u);
            k_idx = r >> 1u;
        }
        const uint byte_v = uint(blk[b_idx]);
        const uint trit = (((byte_v * pow3[k_idx]) & 255u) * 3u) >> 8u;
        smem[local_i] = float(int(trit) - 1) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stage = 0u; stage < 10u; ++stage) {
        const uint h = 1u << stage;
        const uint mask = h - 1u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint pair = tid + pass * 256u;
            const uint block_id = pair >> stage;
            const uint j = pair & mask;
            const uint i0 = (block_id << (stage + 1u)) + j;
            const uint i1 = i0 + h;
            const float a = smem[i0];
            const float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float norm_s = 0.03125f;
    for (uint slot = 0u; slot < 4u; ++slot) {
        const uint local_i = tid + slot * 256u;
        const uint g = base + local_i;
        out[out_off + g] = smem[local_i] * norm_s * signs[g];
    }
}

// Batched causal depthwise conv1d + SiLU with separate hist_in / hist_out
// (supports both in-place when aliased and ping-pong speculative verify/rollback).
// Grid: (ceil(channels / 256), 1, 1), Block: (256, 1, 1).
kernel void gdn_conv_silu_b(
    device const float* qkv_in [[buffer(0)]],
    device const float* conv_hist_in [[buffer(1)]],
    device float* conv_hist_out [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant GdnConvBParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.channels || p.keep > 3u) return;
    const uint ksize = p.keep + 1u;
    const uint wbase = tid * ksize;
    float w0 = weights[wbase];
    float w1 = (p.keep >= 1u) ? weights[wbase + 1u] : 0.0f;
    float w2 = (p.keep >= 2u) ? weights[wbase + 2u] : 0.0f;
    float w3 = (p.keep >= 3u) ? weights[wbase + 3u] : 0.0f;
    float h0 = (p.keep >= 1u) ? conv_hist_in[tid] : 0.0f;
    float h1 = (p.keep >= 2u) ? conv_hist_in[p.channels + tid] : 0.0f;
    float h2 = (p.keep >= 3u) ? conv_hist_in[2u * p.channels + tid] : 0.0f;

    for (uint bi = 0u; bi < p.batch; ++bi) {
        const ulong off = ulong(bi) * ulong(p.channels) + tid;
        const float cur = qkv_in[off];
        float acc;
        if (p.keep == 3u) {
            acc = h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
            h0 = h1;
            h1 = h2;
            h2 = cur;
        } else if (p.keep == 2u) {
            acc = h0 * w0 + h1 * w1 + cur * w2;
            h0 = h1;
            h1 = cur;
        } else if (p.keep == 1u) {
            acc = h0 * w0 + cur * w1;
            h0 = cur;
        } else {
            acc = cur * w0;
        }
        out[off] = gdn_silu(acc);
    }
    if (p.keep >= 1u) conv_hist_out[tid] = h0;
    if (p.keep >= 2u) conv_hist_out[p.channels + tid] = h1;
    if (p.keep >= 3u) conv_hist_out[2u * p.channels + tid] = h2;
}

// Fused Q + K per-head L2 norm reading strided [batch, conv_c] into packed
// q_out [batch, nk * head_dim] and k_out [batch, nk * head_dim].
// Grid: (2 * nk, batch, 1), Block: (32, 1, 1).
kernel void gdn_qk_l2norm_pair_b(
    device const float* conv_out [[buffer(0)]],
    device float* q_out [[buffer(1)]],
    device float* k_out [[buffer(2)]],
    constant GdnQkPairBParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint head_pair = tg.x;
    const uint bi = tg.y;
    if (bi >= p.batch || head_pair >= 2u * p.nk) return;
    const bool is_k = head_pair >= p.nk;
    const uint head = is_k ? (head_pair - p.nk) : head_pair;
    const ulong qk_dim = ulong(p.nk) * ulong(p.head_dim);
    const ulong src_base = ulong(bi) * ulong(p.conv_c)
                         + (is_k ? qk_dim : 0ul)
                         + ulong(head) * ulong(p.head_dim);
    const ulong dst_base = ulong(bi) * qk_dim + ulong(head) * ulong(p.head_dim);
    device float* dst = is_k ? k_out : q_out;
    const float scale = is_k ? 1.0f : p.q_scale;

    float sq = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32u) {
        const float v = conv_out[src_base + i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    const float inv = scale / metal::sqrt(sq + p.eps);
    for (uint i = lane; i < p.head_dim; i += 32u) {
        dst[dst_base + i] = conv_out[src_base + i] * inv;
    }
}

// Register-resident batched GDN recurrence (head_dim == 128) with separate
// state_in / state_out (in-place when aliased, ping-pong for MTP verify/rollback).
// Reads state_in ONCE and writes state_out ONCE across all `batch` tokens!
// Grid: (32, nv, 1), Block: (128, 1, 1).
kernel void gdn_step_b(
    device const float* state_in [[buffer(0)]],
    device float* state_out [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device const float* k [[buffer(3)]],
    device const float* conv_v [[buffer(4)]],
    device const float* decay [[buffer(5)]],
    device const float* beta [[buffer(6)]],
    device float* y [[buffer(7)]],
    constant GdnStepBParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg.x * 4u + sg;
    const uint hv = tg.y;
    if (hv >= p.nv || row >= 128u || p.head_dim != 128u) return;
    const uint hk = (p.tiled_hk != 0u) ? (hv % p.nk) : (hv / (p.nv / p.nk));
    const ulong sbase = ulong(hv * 128u + row) * 128ul;
    const ulong qk_row_stride = ulong(p.nk) * 128ul;
    const ulong y_row_stride = ulong(p.nv) * 128ul;

    float s0 = state_in[sbase + lane];
    float s1 = state_in[sbase + lane + 32u];
    float s2 = state_in[sbase + lane + 64u];
    float s3 = state_in[sbase + lane + 96u];

    for (uint bi = 0u; bi < p.batch; ++bi) {
        const float g = decay[bi * p.nv + hv];
        const float b = beta[bi * p.nv + hv];
        const float v_val = conv_v[ulong(bi) * ulong(p.conv_c) + ulong(p.v_offset) + ulong(hv) * 128ul + row];
        const ulong qkbase = ulong(bi) * qk_row_stride + ulong(hk) * 128ul;
        const float k0 = k[qkbase + lane];
        const float k1 = k[qkbase + lane + 32u];
        const float k2 = k[qkbase + lane + 64u];
        const float k3 = k[qkbase + lane + 96u];

        s0 *= g;
        s1 *= g;
        s2 *= g;
        s3 *= g;
        const float pred = simd_sum(fma(s0, k0, fma(s1, k1, fma(s2, k2, s3 * k3))));
        const float delta = (v_val - pred) * b;
        s0 = fma(k0, delta, s0);
        s1 = fma(k1, delta, s1);
        s2 = fma(k2, delta, s2);
        s3 = fma(k3, delta, s3);

        if (p.write_y != 0u) {
            const float q0 = q[qkbase + lane];
            const float q1 = q[qkbase + lane + 32u];
            const float q2 = q[qkbase + lane + 64u];
            const float q3 = q[qkbase + lane + 96u];
            const float out_v = simd_sum(fma(s0, q0, fma(s1, q1, fma(s2, q2, s3 * q3))));
            if (lane == 0u) {
                y[ulong(bi) * y_row_stride + ulong(hv) * 128ul + row] = out_v;
            }
        }
    }

    state_out[sbase + lane] = s0;
    state_out[sbase + lane + 32u] = s1;
    state_out[sbase + lane + 64u] = s2;
    state_out[sbase + lane + 96u] = s3;
}

// Batched Q/gate split + Q RMSNorm + f64-precomputed partial NeoX RoPE.
// Grid: (n_heads, batch, 1), Block: (32, 1, 1).
kernel void bonsai_q_split_norm_rope_b(
    device const float* q_full [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device float* q_out [[buffer(2)]],
    device float* gate_out [[buffer(3)]],
    device const float2* rope_cs [[buffer(4)]],
    constant BonsaiQSplitBParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint head = tg.x;
    const uint bi = tg.y;
    if (head >= p.n_heads || bi >= p.batch) return;
    const ulong src = (ulong(bi) * ulong(p.n_heads) + ulong(head)) * 2ul * ulong(p.head_dim);
    const ulong dst = (ulong(bi) * ulong(p.n_heads) + ulong(head)) * ulong(p.head_dim);
    const uint half_r = p.rope_dim / 2u;
    const uint cs_base = bi * half_r;

    float sq = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32u) {
        const float v = q_full[src + i];
        sq += v * v;
        gate_out[dst + i] = q_full[src + p.head_dim + i];
    }
    sq = simd_sum(sq);
    const float inv = 1.0f / metal::sqrt(sq / float(p.head_dim) + p.eps);
    for (uint i = lane; i < half_r; i += 32u) {
        const float q0 = q_full[src + i] * inv * q_norm[i];
        const float q1 = q_full[src + i + half_r] * inv * q_norm[i + half_r];
        const float2 cs = rope_cs[cs_base + i];
        q_out[dst + i] = q0 * cs.x - q1 * cs.y;
        q_out[dst + i + half_r] = q0 * cs.y + q1 * cs.x;
    }
    for (uint i = p.rope_dim + lane; i < p.head_dim; i += 32u) {
        q_out[dst + i] = q_full[src + i] * inv * q_norm[i];
    }
}

// Batched K RMSNorm + partial NeoX RoPE + bit-exact Q4_0 KV cache write at pos0 + bi.
// Grid: (n_kv_heads, batch, 1), Block: (256, 1, 1) (head_dim == 256).
kernel void bonsai_kv_norm_rope_q4_write_b(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_norm [[buffer(2)]],
    device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]],
    device const float2* rope_cs [[buffer(5)]],
    constant KvWriteBParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint hkv = tg.x;
    const uint bi = tg.y;
    const uint pos = p.pos0 + bi;
    if (hkv >= p.n_kv_heads || bi >= p.batch || p.head_dim != 256u || pos >= p.max_seq) return;
    threadgroup float sm_k[256];
    threadgroup float sm_w[8];

    const ulong idx = (ulong(bi) * ulong(p.n_kv_heads) + ulong(hkv)) * 256ul + tid;
    const float k_raw = k_in[idx];
    const float v_raw = v_in[idx];

    float sq = simd_sum(k_raw * k_raw);
    if (lane == 0u) {
        sm_w[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
        total_sq += sm_w[i];
    }
    const float inv = 1.0f / metal::sqrt(total_sq / 256.0f + p.eps);
    float k_val = k_raw * inv * k_norm[tid];
    sm_k[tid] = k_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.rope_dim) {
        const uint half_r = p.rope_dim / 2u;
        const bool is_lo = tid < half_r;
        const uint pair_i = is_lo ? tid : (tid - half_r);
        const float2 cs = rope_cs[bi * half_r + pair_i];
        const float k0 = sm_k[pair_i];
        const float k1 = sm_k[pair_i + half_r];
        k_val = is_lo ? (k0 * cs.x - k1 * cs.y) : (k0 * cs.y + k1 * cs.x);
    }

    const ulong row_idx = ulong(hkv) * ulong(p.max_seq) + ulong(pos);
    const ulong blk_off = row_idx * 144ul + ulong(sg) * 18ul;

    {
        const float amax = simd_max(metal::fabs(k_val));
        const half hd = half(amax / 7.0f);
        const float d = float(hd);
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const int q = metal::clamp(int(metal::rint(k_val * inv_d + 8.0f)), 0, 15);
        const int q_hi = simd_shuffle_down(q, 16u);
        device uchar* dst = k_cache + blk_off;
        if (lane == 0u) {
            const ushort bits = as_type<ushort>(hd);
            dst[0] = uchar(bits & 0xFFu);
            dst[1] = uchar(bits >> 8u);
        }
        if (lane < 16u) {
            dst[2u + lane] = uchar(q | (q_hi << 4));
        }
    }

    {
        const float amax = simd_max(metal::fabs(v_raw));
        const half hd = half(amax / 7.0f);
        const float d = float(hd);
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const int q = metal::clamp(int(metal::rint(v_raw * inv_d + 8.0f)), 0, 15);
        const int q_hi = simd_shuffle_down(q, 16u);
        device uchar* dst = v_cache + blk_off;
        if (lane == 0u) {
            const ushort bits = as_type<ushort>(hd);
            dst[0] = uchar(bits & 0xFFu);
            dst[1] = uchar(bits >> 8u);
        }
        if (lane < 16u) {
            dst[2u + lane] = uchar(q | (q_hi << 4));
        }
    }
}

// Batched causal split-K Q4_0 GQA with double-buffered sm_dot (race-free).
// Grid: (n_heads, n_splits, batch), Block: (256, 1, 1).
kernel void bonsai_gqa_q4_splitk_b(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* part_m [[buffer(3)]],
    device float* part_l [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    constant GqaSplitBParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint split = tgid.y;
    const uint bi = tgid.z;
    if (h >= p.n_heads || split >= p.n_splits || bi >= p.batch || p.head_dim != 256u) return;

    const uint seq_len = p.pos0 + bi + 1u;
    const uint part_idx = (bi * p.n_heads + h) * p.n_splits + split;
    const uint t_start = uint((ulong(seq_len) * ulong(split)) / ulong(p.n_splits));
    const uint t_end = uint((ulong(seq_len) * ulong(split + 1u)) / ulong(p.n_splits));
    if (t_start >= t_end) {
        if (tid == 0u) {
            part_m[part_idx] = -INFINITY;
            part_l[part_idx] = 0.0f;
        }
        part_o[ulong(part_idx) * 256ul + tid] = 0.0f;
        return;
    }

    threadgroup float sm_dot[2][8];
    const uint hkv = h / (p.n_heads / p.n_kv_heads);
    const float q_val = q[(ulong(bi) * ulong(p.n_heads) + ulong(h)) * 256ul + tid] * p.scale;
    const uint nib_byte = 2u + (lane & 15u);
    const uint nib_shift = (lane >= 16u) ? 4u : 0u;
    const ulong kv_head_base = ulong(hkv) * ulong(p.max_seq) * 144ul + ulong(sg) * 18ul;

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        const uint parity = (t - t_start) & 1u;
        const ulong blk_off = kv_head_base + ulong(t) * 144ul;
        device const uchar* kb = k_cache + blk_off;
        const ushort dk_bits = ushort(kb[0]) | (ushort(kb[1]) << 8u);
        const float dk = float(as_type<half>(dk_bits));
        const float kv = (float((kb[nib_byte] >> nib_shift) & 15u) - 8.0f) * dk;
        float dot_sg = simd_sum(q_val * kv);
        if (lane == 0u) {
            sm_dot[parity][sg] = dot_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            score += sm_dot[parity][i];
        }
        const float m_new = metal::max(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - m_new);
        const float w = metal::exp(score - m_new);
        l = l * alpha + w;
        device const uchar* vb = v_cache + blk_off;
        const ushort dv_bits = ushort(vb[0]) | (ushort(vb[1]) << 8u);
        const float dv = float(as_type<half>(dv_bits));
        const float vv = (float((vb[nib_byte] >> nib_shift) & 15u) - 8.0f) * dv;
        acc = acc * alpha + w * vv;
        m = m_new;
    }

    if (tid == 0u) {
        part_m[part_idx] = m;
        part_l[part_idx] = l;
    }
    part_o[ulong(part_idx) * 256ul + tid] = acc;
}

// Batched split-K combine + sigmoid output gate.
// Grid: (n_heads, batch, 1), Block: (256, 1, 1).
kernel void bonsai_gqa_combine_gate_b(
    device const float* part_m [[buffer(0)]],
    device const float* part_l [[buffer(1)]],
    device const float* part_o [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant GqaCombineBParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tg.x;
    const uint bi = tg.y;
    if (h >= p.n_heads || bi >= p.batch || tid >= p.head_dim) return;
    const uint base = (bi * p.n_heads + h) * p.n_splits;
    float m_max = -INFINITY;
    for (uint s = 0u; s < p.n_splits; ++s) {
        if (part_l[base + s] > 0.0f) {
            m_max = metal::max(m_max, part_m[base + s]);
        }
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (uint s = 0u; s < p.n_splits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.0f) {
            const float corr = metal::exp(part_m[base + s] - m_max);
            l_sum += ls * corr;
            o_sum += part_o[ulong(base + s) * ulong(p.head_dim) + tid] * corr;
        }
    }
    const ulong out_idx = (ulong(bi) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim) + tid;
    const float attn_v = (l_sum > 0.0f) ? (o_sum / l_sum) : 0.0f;
    const float g = 1.0f / (1.0f + metal::exp(metal::clamp(-gate[out_idx], -88.0f, 88.0f)));
    out[out_idx] = attn_v * g;
}

// Fused Q4_0 FFN gate + up GEMV + SwiGLU for B = 1 (used by blk.64 MTP).
// Grid: (ceil(rows / 32), 1, 1), Block: (256, 1, 1).
kernel void q4_0_gemv_swiglu(
    device const uchar* w_gate [[buffer(0)]],
    device const uchar* w_up [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Q4GemvParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float4 xs4[256];
    threadgroup float xsum[32];
    const uint r0 = tg * 32u;
    if (r0 >= p.rows) return;
    const uint qsg = (sg << 2u) | (lane >> 3u);
    const uint ql = lane & 7u;
    const uint row = r0 + qsg;
    const bool valid = row < p.rows;
    const ulong row_off = ulong(valid ? row : r0) * ulong(p.row_bytes);
    device const uchar* wg_row = w_gate + row_off;
    device const uchar* wu_row = w_up + row_off;
    device const float4* x4 = reinterpret_cast<device const float4*>(x);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b0 = 0u; b0 < p.nb; b0 += 32u) {
        const uint k_vec = b0 * 8u + tid;
        const float4 xv = (k_vec * 4u < p.k) ? x4[k_vec] : float4(0.0f);
        xs4[tid] = xv;
        const float bsum = ptq1_sum8((xv.x + xv.y) + (xv.z + xv.w));
        if (ql == 0u) {
            xsum[qsg] = bsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            #pragma unroll
            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint lb = pass * 8u + ql;
                const uint b = b0 + lb;
                if (b < p.nb) {
                    threadgroup const float4* xb4 = xs4 + lb * 8u;
                    const float bs = xsum[lb];
                    acc_g += q4_dot_block_1(wg_row + ulong(b) * 18ul, xb4, bs);
                    acc_u += q4_dot_block_1(wu_row + ulong(b) * 18ul, xb4, bs);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc_g = ptq1_sum8(acc_g);
    acc_u = ptq1_sum8(acc_u);
    if (valid && ql == 0u) {
        out[row] = gdn_silu(acc_g) * acc_u;
    }
}

inline void ptq1_unpack5_half_scaled(
    uint word,
    half d,
    threadgroup half4* dst0,
    threadgroup half4* dst1,
    threadgroup half4* dst2,
    threadgroup half4* dst3,
    threadgroup half4* dst4)
{
    const half nd = -d;
    ushort4 q = ushort4(as_type<uchar4>(word));
    ushort4 q3 = q * ushort(3u);
    *dst0 = fma(half4(q3 >> 8u), d, nd); q = q3 & ushort(0xFFu); q3 = q * ushort(3u);
    *dst1 = fma(half4(q3 >> 8u), d, nd); q = q3 & ushort(0xFFu); q3 = q * ushort(3u);
    *dst2 = fma(half4(q3 >> 8u), d, nd); q = q3 & ushort(0xFFu); q3 = q * ushort(3u);
    *dst3 = fma(half4(q3 >> 8u), d, nd); q = q3 & ushort(0xFFu); q3 = q * ushort(3u);
    *dst4 = fma(half4(q3 >> 8u), d, nd);
}

// Cooperatively unpack one 128-element PTQ1_0 block into 32 half4s using 2 threads
// (`half_id == 0` unpacks words 0..2; `half_id == 1` unpacks words 3..6).
// Ternary `{-1, 0, +1} * d` is bit-exact in FP16 since `d` is stored as FP16.
inline void ptq1_unpack_block_half(
    device const uint* blk,
    threadgroup half4* dst4,
    uint half_id)
{
    const uint tail = blk[6];
    const half d = as_type<half>(ushort(tail >> 16u));
    const half nd = -d;
    if (half_id == 0u) {
        ptq1_unpack5_half_scaled(blk[0], d, &dst4[0], &dst4[4], &dst4[8],  &dst4[12], &dst4[16]);
        ptq1_unpack5_half_scaled(blk[1], d, &dst4[1], &dst4[5], &dst4[9],  &dst4[13], &dst4[17]);
        ptq1_unpack5_half_scaled(blk[2], d, &dst4[2], &dst4[6], &dst4[10], &dst4[14], &dst4[18]);
    } else {
        ptq1_unpack5_half_scaled(blk[3], d, &dst4[3], &dst4[7], &dst4[11], &dst4[15], &dst4[19]);
        ptq1_unpack5_half_scaled(blk[4], d, &dst4[20], &dst4[22], &dst4[24], &dst4[26], &dst4[28]);
        ptq1_unpack5_half_scaled(blk[5], d, &dst4[21], &dst4[23], &dst4[25], &dst4[27], &dst4[29]);
        ushort2 qq = ushort2(ushort(tail & 0xFFu), ushort((tail >> 8u) & 0xFFu));
        ushort2 qq3 = qq * ushort(3u);
        half2 h0 = fma(half2(qq3 >> 8u), d, nd); qq = qq3 & ushort(0xFFu); qq3 = qq * ushort(3u);
        half2 h1 = fma(half2(qq3 >> 8u), d, nd); qq = qq3 & ushort(0xFFu); qq3 = qq * ushort(3u);
        half2 h2 = fma(half2(qq3 >> 8u), d, nd); qq = qq3 & ushort(0xFFu); qq3 = qq * ushort(3u);
        half2 h3 = fma(half2(qq3 >> 8u), d, nd);
        dst4[30] = half4(h0.x, h0.y, h1.x, h1.y);
        dst4[31] = half4(h2.x, h2.y, h3.x, h3.y);
    }
}

// Cooperatively unpack one 128-element PTQ1_0 block into 32 half4s using 4 threads
// (`q_id = 0..3`): 2x unpack throughput for 256-thread MPP kernels.
inline void ptq1_unpack_block_half4(
    device const uint* blk,
    threadgroup half4* dst4,
    uint q_id)
{
    const uint tail = blk[6];
    const half d = as_type<half>(ushort(tail >> 16u));
    const half nd = -d;
    if (q_id == 0u) {
        ptq1_unpack5_half_scaled(blk[0], d, &dst4[0], &dst4[4], &dst4[8],  &dst4[12], &dst4[16]);
        ptq1_unpack5_half_scaled(blk[1], d, &dst4[1], &dst4[5], &dst4[9],  &dst4[13], &dst4[17]);
    } else if (q_id == 1u) {
        ptq1_unpack5_half_scaled(blk[2], d, &dst4[2], &dst4[6], &dst4[10], &dst4[14], &dst4[18]);
        ptq1_unpack5_half_scaled(blk[3], d, &dst4[3], &dst4[7], &dst4[11], &dst4[15], &dst4[19]);
    } else if (q_id == 2u) {
        ptq1_unpack5_half_scaled(blk[4], d, &dst4[20], &dst4[22], &dst4[24], &dst4[26], &dst4[28]);
        ptq1_unpack5_half_scaled(blk[5], d, &dst4[21], &dst4[23], &dst4[25], &dst4[27], &dst4[29]);
    } else {
        ushort2 qq = ushort2(ushort(tail & 0xFFu), ushort((tail >> 8u) & 0xFFu));
        ushort2 qq3 = qq * ushort(3u);
        half2 h0 = fma(half2(qq3 >> 8u), d, nd); qq = qq3 & ushort(0xFFu); qq3 = qq * ushort(3u);
        half2 h1 = fma(half2(qq3 >> 8u), d, nd); qq = qq3 & ushort(0xFFu); qq3 = qq * ushort(3u);
        half2 h2 = fma(half2(qq3 >> 8u), d, nd); qq = qq3 & ushort(0xFFu); qq3 = qq * ushort(3u);
        half2 h3 = fma(half2(qq3 >> 8u), d, nd);
        dst4[30] = half4(h0.x, h0.y, h1.x, h1.y);
        dst4[31] = half4(h2.x, h2.y, h3.x, h3.y);
    }
}

inline void q4_unpack_block_half(
    device const uchar* blk,
    threadgroup half4* dst4)
{
    device const ushort* b16 = reinterpret_cast<device const ushort*>(blk);
    const half d = as_type<half>(b16[0]);
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const uchar2 u0 = as_type<uchar2>(b16[1u + 2u * g]);
        const uchar2 u1 = as_type<uchar2>(b16[2u + 2u * g]);
        const uchar4 q = uchar4(u0.x, u0.y, u1.x, u1.y);
        dst4[g] = half4(short4(q & uchar(0x0Fu)) - short4(8)) * d;
        dst4[4u + g] = half4(short4(q >> 4u) - short4(8)) * d;
    }
}

// MSL 3.2 simdgroup_half8x8 -> float8x8 PTQ1_0 GEMM for any batch >= 1.
// BM=8, BN=64, BK=128 (18 KiB SRAM), 4 SGs each 8x16, zero spills.
// Grid: (ceil(rows / 64), 1, 1), Block: (128, 1, 1).
kernel void ptq1_0_gemm_sgh(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Ptq1GemmBParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half tgm[8 * 128 + 64 * 128]; // 18 KiB
    threadgroup half* xs = tgm;
    threadgroup half* wsm = tgm + 8 * 128;
    threadgroup float* cs = reinterpret_cast<threadgroup float*>(tgm);
    const uint n0 = tg * 64u;
    if (n0 >= p.rows || p.batch == 0u) return;
    const uint r_loc = tid >> 1;
    const uint half_id = tid & 1u;
    const uint r = n0 + r_loc;
    const bool valid_r = r < p.rows;
    const ulong rb_u32 = ulong(p.row_bytes >> 2u);
    device const uint* wrow = reinterpret_cast<device const uint*>(w) + ulong(valid_r ? r : n0) * rb_u32;
    const uint sn = sg * 16u;

    for (uint b0 = 0u; b0 < p.batch; b0 += 8u) {
        const uint m_cur = min(8u, p.batch - b0);
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk = 0u; blk < p.nb; ++blk) {
            const uint k0 = blk * 128u;
            for (uint i = tid; i < 256u; i += 128u) {
                const uint m = i >> 5;
                const uint c4 = i & 31u;
                const uint kk = k0 + c4 * 4u;
                const float4 xv = (m < m_cur && kk < p.k)
                    ? *reinterpret_cast<device const float4*>(x + ulong(b0 + m) * ulong(p.k) + kk)
                    : float4(0.0f);
                *reinterpret_cast<threadgroup half4*>(xs + m * 128u + c4 * 4u) = half4(xv);
            }
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(wsm + r_loc * 128u);
            if (valid_r) {
                ptq1_unpack_block_half(wrow + ulong(blk) * 7ul, dst4, half_id);
            } else {
                const uint z0 = half_id * 16u;
                for (uint j = 0u; j < 16u; ++j) {
                    dst4[z0 + j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 128u; kk += 8u) {
                simdgroup_half8x8 a, b0m, b1m;
                simdgroup_load(a, xs + kk, 128);
                simdgroup_load(b0m, wsm + sn * 128u + kk, 128, ulong2(0, 0), true);
                simdgroup_load(b1m, wsm + (sn + 8u) * 128u + kk, 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a, b0m, acc0);
                simdgroup_multiply_accumulate(acc1, a, b1m, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc0, cs + sn, 64);
        simdgroup_store(acc1, cs + sn + 8u, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < m_cur * 64u; i += 128u) {
            const uint rm = i >> 6;
            const uint rn = i & 63u;
            if (n0 + rn < p.rows) {
                y[ulong(b0 + rm) * ulong(p.rows) + ulong(n0 + rn)] = cs[rm * 64u + rn];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// MSL 3.2 simdgroup_half8x8 -> float8x8 fused PTQ1_0 FFN Gate+Up+SwiGLU for any batch >= 1.
// 32 output rows/TG: wsm[0..32] = gate, wsm[32..64] = up (18 KiB SRAM, 1 acc per SG).
// Grid: (ceil(rows / 32), 1, 1), Block: (128, 1, 1).
kernel void ptq1_0_gemm_swiglu_sgh(
    device const uchar* w_gate [[buffer(0)]],
    device const uchar* w_up [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Ptq1GemmBParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half tgm[8 * 128 + 64 * 128]; // 18 KiB
    threadgroup half* xs = tgm;
    threadgroup half* wsm = tgm + 8 * 128;
    threadgroup float* cs = reinterpret_cast<threadgroup float*>(tgm);
    const uint r0 = tg * 32u;
    if (r0 >= p.rows || p.batch == 0u) return;
    const uint r_loc = tid >> 1; // 0..31 = gate, 32..63 = up
    const uint half_id = tid & 1u;
    const bool is_up = r_loc >= 32u;
    const uint r = r0 + (is_up ? (r_loc - 32u) : r_loc);
    const bool valid_r = r < p.rows;
    const ulong rb_u32 = ulong(p.row_bytes >> 2u);
    device const uchar* wsrc = is_up ? w_up : w_gate;
    device const uint* wrow = reinterpret_cast<device const uint*>(wsrc) + ulong(valid_r ? r : r0) * rb_u32;
    const uint sn = sg * 16u;

    for (uint b0 = 0u; b0 < p.batch; b0 += 8u) {
        const uint m_cur = min(8u, p.batch - b0);
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk = 0u; blk < p.nb; ++blk) {
            const uint k0 = blk * 128u;
            for (uint i = tid; i < 256u; i += 128u) {
                const uint m = i >> 5;
                const uint c4 = i & 31u;
                const uint kk = k0 + c4 * 4u;
                const float4 xv = (m < m_cur && kk < p.k)
                    ? *reinterpret_cast<device const float4*>(x + ulong(b0 + m) * ulong(p.k) + kk)
                    : float4(0.0f);
                *reinterpret_cast<threadgroup half4*>(xs + m * 128u + c4 * 4u) = half4(xv);
            }
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(wsm + r_loc * 128u);
            if (valid_r) {
                ptq1_unpack_block_half(wrow + ulong(blk) * 7ul, dst4, half_id);
            } else {
                const uint z0 = half_id * 16u;
                for (uint j = 0u; j < 16u; ++j) {
                    dst4[z0 + j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 128u; kk += 8u) {
                simdgroup_half8x8 a, b0m, b1m;
                simdgroup_load(a, xs + kk, 128);
                simdgroup_load(b0m, wsm + sn * 128u + kk, 128, ulong2(0, 0), true);
                simdgroup_load(b1m, wsm + (sn + 8u) * 128u + kk, 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a, b0m, acc0);
                simdgroup_multiply_accumulate(acc1, a, b1m, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc0, cs + sn, 64);
        simdgroup_store(acc1, cs + sn + 8u, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < m_cur * 32u; i += 128u) {
            const uint rm = i >> 5;
            const uint rn = i & 31u;
            if (r0 + rn < p.rows) {
                const float gv = cs[rm * 64u + rn];
                const float uv = cs[rm * 64u + 32u + rn];
                out[ulong(b0 + rm) * ulong(p.rows) + ulong(r0 + rn)] = gdn_silu(gv) * uv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// MSL 3.2 simdgroup_half8x8 -> float8x8 Q4_0 GEMM for any batch >= 1 (blk.64 MTP KV refresh).
// BM=8, BN=64, BK=64 (2 Q4_0 blocks/row, 9 KiB SRAM), 4 SGs each 8x16.
// Grid: (ceil(rows / 64), 1, 1), Block: (128, 1, 1).
kernel void q4_0_gemm_sgh(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Q4GemmBParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half tgm[8 * 64 + 64 * 64]; // 9 KiB
    threadgroup half* xs = tgm;
    threadgroup half* wsm = tgm + 8 * 64;
    threadgroup float* cs = reinterpret_cast<threadgroup float*>(tgm);
    const uint n0 = tg * 64u;
    if (n0 >= p.rows || p.batch == 0u) return;
    const uint r_loc = tid >> 1;
    const uint half_k = tid & 1u;
    const uint r = n0 + r_loc;
    const bool valid_r = r < p.rows;
    device const uchar* wrow = w + ulong(valid_r ? r : n0) * ulong(p.row_bytes);
    const uint sn = sg * 16u;

    for (uint b0 = 0u; b0 < p.batch; b0 += 8u) {
        const uint m_cur = min(8u, p.batch - b0);
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk0 = 0u; blk0 < p.nb; blk0 += 2u) {
            const uint k0 = blk0 * 32u;
            {
                const uint xm = tid >> 4;
                const uint xc4 = tid & 15u;
                const uint kk = k0 + xc4 * 4u;
                const float4 xv = (xm < m_cur && kk < p.k)
                    ? *reinterpret_cast<device const float4*>(x + ulong(b0 + xm) * ulong(p.k) + kk)
                    : float4(0.0f);
                *reinterpret_cast<threadgroup half4*>(xs + xm * 64u + xc4 * 4u) = half4(xv);
            }
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(wsm + r_loc * 64u + half_k * 32u);
            const uint blk = blk0 + half_k;
            if (valid_r && blk < p.nb) {
                q4_unpack_block_half(wrow + ulong(blk) * 18ul, dst4);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    dst4[j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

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

        simdgroup_store(acc0, cs + sn, 64);
        simdgroup_store(acc1, cs + sn + 8u, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < m_cur * 64u; i += 128u) {
            const uint rm = i >> 6;
            const uint rn = i & 63u;
            if (n0 + rn < p.rows) {
                y[ulong(b0 + rm) * ulong(p.rows) + ulong(n0 + rn)] = cs[rm * 64u + rn];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Stage-2 argmax + DraftHead row->token map + write into tok_ids[slot] (zero-sync MTP chain).
// Grid: (1, 1, 1), Block: (256, 1, 1).
kernel void bonsai_argmax_map_chain(
    device const float* in_val [[buffer(0)]],
    device const uint* in_idx [[buffer(1)]],
    device const uint* id_map [[buffer(2)]],
    device uint* tok_ids [[buffer(3)]],
    constant ArgmaxChainParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sm_v[256];
    threadgroup uint sm_i[256];
    if (tid < p.n) {
        sm_v[tid] = in_val[tid];
        sm_i[tid] = in_idx[tid];
    } else {
        sm_v[tid] = -INFINITY;
        sm_i[tid] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const float ov = sm_v[tid + s];
            const uint oi = sm_i[tid + s];
            if (ov > sm_v[tid] || (ov == sm_v[tid] && oi < sm_i[tid])) {
                sm_v[tid] = ov;
                sm_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        const uint row = sm_i[0];
        tok_ids[p.slot] = (row == 0xFFFFFFFFu) ? 0u : id_map[row];
    }
}

// Device-buffered PTQ1_0 embedding row unpack + 1024-pt inverse FWHT + signs.
// Reads tok_ids[p.tok_off + bi] directly from GPU memory for zero-sync MTP chaining.
// Grid: (hidden / 1024, batch, 1), Block: (256, 1, 1).
kernel void bonsai_embed_ptq1_fwht_inv_dev(
    device const uchar* w [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const uint* tok_ids [[buffer(3)]],
    constant EmbedPtq1DevParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint chunk = tg.x;
    const uint bi = tg.y;
    const uint base = chunk * 1024u;
    if (bi >= p.batch || base + 1024u > p.hidden) return;
    threadgroup float smem[1024];
    uint tid_val = tok_ids[p.tok_off + bi];
    if (tid_val >= p.vocab) tid_val = 0u;
    const ulong row_off = ulong(tid_val) * ulong(p.row_bytes);
    const ulong out_off = ulong(bi) * ulong(p.hidden);
    const uint blk_base = chunk * 8u;
    const uint pow3[5] = { 1u, 3u, 9u, 27u, 81u };

    for (uint slot = 0u; slot < 4u; ++slot) {
        const uint local_i = tid + slot * 256u;
        const uint blk_i = blk_base + (local_i >> 7u);
        const uint j = local_i & 127u;
        device const uchar* blk = w + row_off + ulong(blk_i) * 28ul;
        const ushort d_bits = ushort(blk[26]) | (ushort(blk[27]) << 8u);
        const float scale = float(as_type<half>(d_bits));
        uint b_idx;
        uint k_idx;
        if (j < 80u) {
            b_idx = j & 15u;
            k_idx = j >> 4u;
        } else if (j < 120u) {
            const uint r = j - 80u;
            b_idx = 16u + (r & 7u);
            k_idx = r >> 3u;
        } else {
            const uint r = j - 120u;
            b_idx = 24u + (r & 1u);
            k_idx = r >> 1u;
        }
        const uint byte_v = uint(blk[b_idx]);
        const uint trit = (((byte_v * pow3[k_idx]) & 255u) * 3u) >> 8u;
        smem[local_i] = float(int(trit) - 1) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stage = 0u; stage < 10u; ++stage) {
        const uint h = 1u << stage;
        const uint mask = h - 1u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint pair = tid + pass * 256u;
            const uint block_id = pair >> stage;
            const uint j = pair & mask;
            const uint i0 = (block_id << (stage + 1u)) + j;
            const uint i1 = i0 + h;
            const float a = smem[i0];
            const float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float norm_s = 0.03125f;
    for (uint slot = 0u; slot < 4u; ++slot) {
        const uint local_i = tid + slot * 256u;
        const uint g = base + local_i;
        out[out_off + g] = smem[local_i] * norm_s * signs[g];
    }
}

// Device-to-device f32 slice copy (for zero-sync pending_h & mtp_h_in shifts).
// Grid: (ceil(count / 256), 1, 1), Block: (256, 1, 1).
kernel void bonsai_copy_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant CopyF32Params& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.count) return;
    dst[ulong(p.dst_off) + tid] = src[ulong(p.src_off) + tid];
}

// Stage-1 exact top-k over 4096-element chunks per row (k <= 64, non-mutating, exact tie-break).
// Double-buffered sm_v[2][8] gives 1 barrier per k step with zero cross-step race.
// Grid: (ceil(vocab / 4096), batch, 1), Block: (256, 1, 1).
kernel void bonsai_top_k_stage1(
    device const float* logits [[buffer(0)]],
    device float* cand_val [[buffer(1)]],
    device uint* cand_idx [[buffer(2)]],
    constant TopkS1Params& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint blk = tg.x;
    const uint bi = tg.y;
    if (blk >= p.n_blocks || bi >= p.batch || p.k == 0u || p.k > 64u) return;

    float lv[16];
    uint li[16];
    const ulong row_base = ulong(bi) * ulong(p.vocab);
    const uint chunk_base = blk * 4096u;
    for (uint r = 0u; r < 16u; ++r) {
        const uint idx = chunk_base + r * 256u + tid;
        if (idx < p.vocab) {
            const float v = logits[row_base + idx];
            if (metal::isnan(v)) {
                lv[r] = -INFINITY;
                li[r] = 0xFFFFFFFFu;
            } else {
                lv[r] = v;
                li[r] = idx;
            }
        } else {
            lv[r] = -INFINITY;
            li[r] = 0xFFFFFFFFu;
        }
    }

    threadgroup float sm_v[2][8];
    threadgroup uint sm_i[2][8];
    const ulong out_base = (ulong(bi) * ulong(p.n_blocks) + ulong(blk)) * ulong(p.k);

    for (uint j = 0u; j < p.k; ++j) {
        const uint par = j & 1u;
        float bv = -INFINITY;
        uint bi_loc = 0xFFFFFFFFu;
        uint b_slot = 16u;
        for (uint r = 0u; r < 16u; ++r) {
            const float v = lv[r];
            const uint idx = li[r];
            if (idx != 0xFFFFFFFFu && (v > bv || (v == bv && idx < bi_loc))) {
                bv = v;
                bi_loc = idx;
                b_slot = r;
            }
        }
        float rv = bv;
        uint ri = bi_loc;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(rv, off);
            const uint oi = simd_shuffle_down(ri, off);
            if (oi != 0xFFFFFFFFu && (ri == 0xFFFFFFFFu || ov > rv || (ov == rv && oi < ri))) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0u) {
            sm_v[par][sg] = rv;
            sm_i[par][sg] = ri;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float win_v = sm_v[par][0];
        uint win_i = sm_i[par][0];
        for (uint w = 1u; w < 8u; ++w) {
            const float ov = sm_v[par][w];
            const uint oi = sm_i[par][w];
            if (oi != 0xFFFFFFFFu && (win_i == 0xFFFFFFFFu || ov > win_v || (ov == win_v && oi < win_i))) {
                win_v = ov;
                win_i = oi;
            }
        }
        if (tid == 0u) {
            cand_val[out_base + j] = win_v;
            cand_idx[out_base + j] = win_i;
        }
        if (b_slot < 16u && bi_loc == win_i) {
            lv[b_slot] = -INFINITY;
            li[b_slot] = 0xFFFFFFFFu;
        }
    }
}

// Stage-2 exact top-k merge across Stage-1 candidates (`n_cand <= 4096`, `k <= 64`).
// Also writes argmax token index `out_idx[bi * k]` to `am_out[bi]`.
// Grid: (1, batch, 1), Block: (256, 1, 1).
kernel void bonsai_top_k_stage2(
    device const float* cand_val [[buffer(0)]],
    device const uint* cand_idx [[buffer(1)]],
    device float* out_val [[buffer(2)]],
    device uint* out_idx [[buffer(3)]],
    device uint* am_out [[buffer(4)]],
    constant TopkS2Params& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint bi = tg.y;
    if (bi >= p.batch || p.k == 0u || p.k > 64u || p.n_cand > 4096u) return;

    float lv[16];
    uint li[16];
    const ulong in_base = ulong(bi) * ulong(p.n_cand);
    for (uint r = 0u; r < 16u; ++r) {
        const uint pos = r * 256u + tid;
        if (pos < p.n_cand) {
            lv[r] = cand_val[in_base + pos];
            li[r] = cand_idx[in_base + pos];
        } else {
            lv[r] = -INFINITY;
            li[r] = 0xFFFFFFFFu;
        }
    }

    threadgroup float sm_v[2][8];
    threadgroup uint sm_i[2][8];
    const ulong out_base = ulong(bi) * ulong(p.k);

    for (uint j = 0u; j < p.k; ++j) {
        const uint par = j & 1u;
        float bv = -INFINITY;
        uint bi_loc = 0xFFFFFFFFu;
        uint b_slot = 16u;
        for (uint r = 0u; r < 16u; ++r) {
            const float v = lv[r];
            const uint idx = li[r];
            if (idx != 0xFFFFFFFFu && (v > bv || (v == bv && idx < bi_loc))) {
                bv = v;
                bi_loc = idx;
                b_slot = r;
            }
        }
        float rv = bv;
        uint ri = bi_loc;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(rv, off);
            const uint oi = simd_shuffle_down(ri, off);
            if (oi != 0xFFFFFFFFu && (ri == 0xFFFFFFFFu || ov > rv || (ov == rv && oi < ri))) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0u) {
            sm_v[par][sg] = rv;
            sm_i[par][sg] = ri;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float win_v = sm_v[par][0];
        uint win_i = sm_i[par][0];
        for (uint w = 1u; w < 8u; ++w) {
            const float ov = sm_v[par][w];
            const uint oi = sm_i[par][w];
            if (oi != 0xFFFFFFFFu && (win_i == 0xFFFFFFFFu || ov > win_v || (ov == win_v && oi < win_i))) {
                win_v = ov;
                win_i = oi;
            }
        }
        if (tid == 0u) {
            out_val[out_base + j] = win_v;
            out_idx[out_base + j] = win_i;
            if (j == 0u) {
                am_out[bi] = win_i;
            }
        }
        if (b_slot < 16u && bi_loc == win_i) {
            lv[b_slot] = -INFINITY;
            li[b_slot] = 0xFFFFFFFFu;
        }
    }
}

// Stage-2 draft top-k merge + calibrated open-support Q softmax + SplitMix64 draw +
// DraftHead row->vocab map + zero-sync chain write into tok_ids[slot] for sampled MTP.
// Grid: (1, 1, 1), Block: (256, 1, 1).
kernel void bonsai_draft_topk_sample_chain(
    device const float* cand_val [[buffer(0)]],
    device const uint* cand_idx [[buffer(1)]],
    device const uint* id_map [[buffer(2)]],
    device float* out_prob [[buffer(3)]],
    device uint* out_id [[buffer(4)]],
    device uint* tok_ids [[buffer(5)]],
    constant DraftTopkSampleParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (p.k == 0u || p.k > 64u || p.n_cand > 4096u || p.slot == 0u) return;

    float lv[16];
    uint li[16];
    for (uint r = 0u; r < 16u; ++r) {
        const uint pos = r * 256u + tid;
        if (pos < p.n_cand) {
            lv[r] = cand_val[pos];
            li[r] = cand_idx[pos];
        } else {
            lv[r] = -INFINITY;
            li[r] = 0xFFFFFFFFu;
        }
    }

    threadgroup float sm_v[2][8];
    threadgroup uint sm_i[2][8];
    threadgroup float top_v[64];
    threadgroup uint top_i[64];

    for (uint j = 0u; j < p.k; ++j) {
        const uint par = j & 1u;
        float bv = -INFINITY;
        uint bi_loc = 0xFFFFFFFFu;
        uint b_slot = 16u;
        for (uint r = 0u; r < 16u; ++r) {
            const float v = lv[r];
            const uint idx = li[r];
            if (idx != 0xFFFFFFFFu && (v > bv || (v == bv && idx < bi_loc))) {
                bv = v;
                bi_loc = idx;
                b_slot = r;
            }
        }
        float rv = bv;
        uint ri = bi_loc;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(rv, off);
            const uint oi = simd_shuffle_down(ri, off);
            if (oi != 0xFFFFFFFFu && (ri == 0xFFFFFFFFu || ov > rv || (ov == rv && oi < ri))) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0u) {
            sm_v[par][sg] = rv;
            sm_i[par][sg] = ri;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float win_v = sm_v[par][0];
        uint win_i = sm_i[par][0];
        for (uint w = 1u; w < 8u; ++w) {
            const float ov = sm_v[par][w];
            const uint oi = sm_i[par][w];
            if (oi != 0xFFFFFFFFu && (win_i == 0xFFFFFFFFu || ov > win_v || (ov == win_v && oi < win_i))) {
                win_v = ov;
                win_i = oi;
            }
        }
        if (tid == 0u) {
            top_v[j] = win_v;
            top_i[j] = (win_i < p.id_map_len) ? id_map[win_i] : 0u;
        }
        if (b_slot < 16u && bi_loc == win_i) {
            lv[b_slot] = -INFINITY;
            li[b_slot] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const ulong base = ulong(p.slot - 1u) * ulong(p.k);
        const float top0 = top_v[0];
        float w[64];
        float sum_w = 0.0f;
        if (metal::isfinite(top0)) {
            for (uint j = 0u; j < p.k; ++j) {
                const float diff = (top_v[j] - top0) / p.q_temp;
                const float ej = (diff > -88.0f) ? metal::exp(diff) : 0.0f;
                w[j] = ej;
                sum_w += ej;
            }
        } else if (metal::isinf(top0) && top0 > 0.0f) {
            for (uint j = 0u; j < p.k; ++j) {
                const float ej = (metal::isinf(top_v[j]) && top_v[j] > 0.0f) ? 1.0f : 0.0f;
                w[j] = ej;
                sum_w += ej;
            }
        }
        if (sum_w <= 0.0f || !metal::isfinite(sum_w)) {
            const float inv = 1.0f / float(p.k);
            for (uint j = 0u; j < p.k; ++j) {
                w[j] = inv;
            }
            sum_w = 1.0f;
        }
        // Build an exact 24-bit integer CDF over 2^24 uniform buckets and export
        // each bucket's exact mass `(cur - prev) * 2^-24` (bit-exact in both f32
        // and f64, summing to 1.0 identically) so Leviathan/Chen verification
        // preserves the verifier distribution P with zero quantization bias.
        const float inv_s = 1.0f / sum_w;
        uint cdf[64];
        uint prev = 0u;
        float run = 0.0f;
        for (uint j = 0u; j < p.k; ++j) {
            run += w[j];
            uint cur = (j + 1u == p.k)
                ? 16777216u
                : min(16777216u, uint(metal::rint((run * inv_s) * 16777216.0f)));
            if (cur < prev) cur = prev;
            cdf[j] = cur;
            out_prob[base + j] = float(cur - prev) * (1.0f / 16777216.0f);
            out_id[base + j] = top_i[j];
            prev = cur;
        }
        const ulong seed = ulong(p.seed_lo) | (ulong(p.seed_hi) << 32ul);
        ulong z = (seed ^ 0x1111222233334444ul)
            ^ (ulong(p.base_pos) + ulong(p.slot) + 1ul) * 0x9e3779b97f4a7c15ul;
        z = (z ^ (z >> 30ul)) * 0xbf58476d1ce4e5b9ul;
        z = (z ^ (z >> 27ul)) * 0x94d049bb133111ebul;
        z ^= z >> 31ul;
        const uint u_int = uint(z >> 40ul);
        uint chosen = p.k - 1u;
        for (uint j = 0u; j < p.k; ++j) {
            if (u_int < cdf[j]) {
                chosen = j;
                break;
            }
        }
        tok_ids[p.slot] = top_i[chosen];
    }
}

// Fused GQA-grouped compressed-domain Q4_0 decode attention (B = 1, head_dim == 256).
// Each threadgroup serves all `group = n_heads / n_kv_heads` (1..=8) query heads sharing
// one KV head `hkv`: cooperatively stages TK=16 compressed Q4_0 K/V tokens (4.5 KiB) with
// 2 barriers per 16-token tile (8x fewer per threadgroup on full tiles), unpacks 4-bit
// nibbles strictly in registers, and reduces each 256-dim Q.K dot product via a single
// zero-barrier `simd_sum`.
// Grid: (n_kv_heads, n_splits, 1), Block: (group * 32, 1, 1).
kernel void bonsai_gqa_q4_grouped(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* part_m [[buffer(3)]],
    device float* part_l [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    constant GqaSplitParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint hkv = tgid.x;
    const uint split = tgid.y;
    if (p.n_kv_heads == 0u || p.n_splits == 0u || p.head_dim != 256u || p.seq_len == 0u || p.seq_len > p.max_seq) return;
    const uint group = p.n_heads / p.n_kv_heads;
    if (p.n_heads != group * p.n_kv_heads || hkv >= p.n_kv_heads || split >= p.n_splits || group == 0u || group > 8u || sg >= group) return;

    const uint h = hkv * group + sg;
    const uint part_idx = h * p.n_splits + split;
    const uint t_start = uint((ulong(p.seq_len) * ulong(split)) / ulong(p.n_splits));
    const uint t_end = uint((ulong(p.seq_len) * ulong(split + 1u)) / ulong(p.n_splits));
    if (t_start >= t_end) {
        if (lane == 0u) {
            part_m[part_idx] = -INFINITY;
            part_l[part_idx] = 0.0f;
        }
        const ulong o_base = ulong(part_idx) * 256ul;
        #pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
            part_o[o_base + b * 32u + lane] = 0.0f;
        }
        return;
    }

    constexpr uint TK = 16u;
    threadgroup uint sk_u32[TK * 36u];
    threadgroup uint sv_u32[TK * 36u];
    threadgroup const uchar* sm_k = reinterpret_cast<threadgroup const uchar*>(sk_u32);
    threadgroup const uchar* sm_v = reinterpret_cast<threadgroup const uchar*>(sv_u32);

    float q_reg[8];
    float acc[8];
    const ulong q_base = ulong(h) * 256ul;
    #pragma unroll
    for (uint b = 0u; b < 8u; ++b) {
        q_reg[b] = q[q_base + b * 32u + lane] * p.scale;
        acc[b] = 0.0f;
    }

    const uint nt = group * 32u;
    const uint nib_byte = 2u + (lane & 15u);
    const uint nib_shift = (lane >= 16u) ? 4u : 0u;
    const ulong kv_head_u32 = ulong(hkv) * ulong(p.max_seq) * 36ul;

    float m = -INFINITY;
    float l = 0.0f;

    for (uint t0 = t_start; t0 < t_end; t0 += TK) {
        const uint tile_len = min(TK, t_end - t0);
        const uint n_words = tile_len * 36u;
        device const uint* k_u32 = reinterpret_cast<device const uint*>(k_cache) + kv_head_u32 + ulong(t0) * 36ul;
        device const uint* v_u32 = reinterpret_cast<device const uint*>(v_cache) + kv_head_u32 + ulong(t0) * 36ul;
        for (uint i = tid; i < n_words; i += nt) {
            sk_u32[i] = k_u32[i];
            sv_u32[i] = v_u32[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < tile_len; ++k) {
            threadgroup const uchar* k_tok = sm_k + k * 144u;
            float dot = 0.0f;
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) {
                threadgroup const uchar* kb = k_tok + b * 18u;
                const ushort dk_bits = ushort(kb[0]) | (ushort(kb[1]) << 8u);
                const float dk = float(as_type<half>(dk_bits));
                const float kv = (float((kb[nib_byte] >> nib_shift) & 15u) - 8.0f) * dk;
                dot = fma(q_reg[b], kv, dot);
            }
            const float score = simd_sum(dot);
            const float m_new = metal::max(m, score);
            const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - m_new);
            const float w = metal::exp(score - m_new);
            l = l * alpha + w;
            m = m_new;

            threadgroup const uchar* v_tok = sm_v + k * 144u;
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) {
                threadgroup const uchar* vb = v_tok + b * 18u;
                const ushort dv_bits = ushort(vb[0]) | (ushort(vb[1]) << 8u);
                const float dv = float(as_type<half>(dv_bits));
                const float vv = (float((vb[nib_byte] >> nib_shift) & 15u) - 8.0f) * dv;
                acc[b] = fma(acc[b], alpha, w * vv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        part_m[part_idx] = m;
        part_l[part_idx] = l;
    }
    const ulong o_base = ulong(part_idx) * 256ul;
    #pragma unroll
    for (uint b = 0u; b < 8u; ++b) {
        part_o[o_base + b * 32u + lane] = acc[b];
    }
}

// Batched causal compressed-domain Q4_0 Flash-SDPA (MSL 3.2, works on all Apple Silicon).
// Each threadgroup owns one KV head `hkv` and up to TQ=16 `(bi, h_in_group)` query pairs
// (8 simdgroups x 2 queries/sg), sharing TK=16 compressed Q4_0 K/V tokens (4.5 KiB) with
// in-register INT4 nibble unpacking, zero-barrier `simd_sum`, and causal tile early exit.
// Grid: (n_kv_heads, ceil(batch * group / 16), n_splits), Block: (256, 1, 1).
kernel void bonsai_gqa_q4_flash_b(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* part_m [[buffer(3)]],
    device float* part_l [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    constant GqaSplitBParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint hkv = tgid.x;
    const uint q_tile = tgid.y;
    const uint split = tgid.z;
    if (p.n_kv_heads == 0u || p.n_splits == 0u || p.batch == 0u || p.head_dim != 256u) return;
    if (ulong(p.pos0) + ulong(p.batch) > ulong(p.max_seq)) return;
    const uint group = p.n_heads / p.n_kv_heads;
    if (group == 0u || p.n_heads != group * p.n_kv_heads) return;
    const uint npairs = p.batch * group;
    const uint c_base = q_tile * 16u;
    if (hkv >= p.n_kv_heads || split >= p.n_splits || c_base >= npairs) return;

    constexpr uint TK = 16u;
    threadgroup uint sk_u32[TK * 36u];
    threadgroup uint sv_u32[TK * 36u];

    const uint max_seq_b = p.pos0 + p.batch;
    const uint t_start = uint((ulong(max_seq_b) * ulong(split)) / ulong(p.n_splits));
    const uint t_end = uint((ulong(max_seq_b) * ulong(split + 1u)) / ulong(p.n_splits));
    const uint c_last = min(npairs - 1u, c_base + 15u);
    const uint tg_max_rpos = p.pos0 + (c_last / group);
    const uint t_end_eff = min(t_end, tg_max_rpos + 1u);

    const uint c0 = c_base + sg * 2u;
    const uint c1 = c0 + 1u;
    const bool v0 = c0 < npairs;
    const bool v1 = c1 < npairs;
    const uint bi0 = v0 ? (c0 / group) : 0u;
    const uint h0 = v0 ? (hkv * group + (c0 % group)) : 0u;
    const uint rpos0 = p.pos0 + bi0;
    const uint bi1 = v1 ? (c1 / group) : 0u;
    const uint h1 = v1 ? (hkv * group + (c1 % group)) : 0u;
    const uint rpos1 = p.pos0 + bi1;

    float q0[8];
    float q1[8];
    float acc0[8];
    float acc1[8];
    float m0 = -INFINITY;
    float l0 = 0.0f;
    float m1 = -INFINITY;
    float l1 = 0.0f;

    #pragma unroll
    for (uint b = 0u; b < 8u; ++b) {
        acc0[b] = 0.0f;
        acc1[b] = 0.0f;
    }

    if (t_start < t_end_eff) {
        const ulong qb0 = (ulong(bi0) * ulong(p.n_heads) + ulong(h0)) * 256ul;
        const ulong qb1 = (ulong(bi1) * ulong(p.n_heads) + ulong(h1)) * 256ul;
        #pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
            q0[b] = v0 ? (q[qb0 + b * 32u + lane] * p.scale) : 0.0f;
            q1[b] = v1 ? (q[qb1 + b * 32u + lane] * p.scale) : 0.0f;
        }

        threadgroup const uchar* sm_k = reinterpret_cast<threadgroup const uchar*>(sk_u32);
        threadgroup const uchar* sm_v = reinterpret_cast<threadgroup const uchar*>(sv_u32);

        const uint nib_byte = 2u + (lane & 15u);
        const uint nib_shift = (lane >= 16u) ? 4u : 0u;
        const ulong kv_head_u32 = ulong(hkv) * ulong(p.max_seq) * 36ul;

        for (uint t0 = t_start; t0 < t_end_eff; t0 += TK) {
            const uint tile_len = min(TK, t_end_eff - t0);
            const uint n_words = tile_len * 36u;
            device const uint* k_u32 = reinterpret_cast<device const uint*>(k_cache) + kv_head_u32 + ulong(t0) * 36ul;
            device const uint* v_u32 = reinterpret_cast<device const uint*>(v_cache) + kv_head_u32 + ulong(t0) * 36ul;
            for (uint i = tid; i < n_words; i += 256u) {
                sk_u32[i] = k_u32[i];
                sv_u32[i] = v_u32[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0u; k < tile_len; ++k) {
                const uint pp = t0 + k;
                const bool act0 = v0 && (pp <= rpos0);
                const bool act1 = v1 && (pp <= rpos1);
                if (!act0 && !act1) continue;

                threadgroup const uchar* k_tok = sm_k + k * 144u;
                float dot0 = 0.0f;
                float dot1 = 0.0f;
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    threadgroup const uchar* kb = k_tok + b * 18u;
                    const ushort dk_bits = ushort(kb[0]) | (ushort(kb[1]) << 8u);
                    const float dk = float(as_type<half>(dk_bits));
                    const float kv = (float((kb[nib_byte] >> nib_shift) & 15u) - 8.0f) * dk;
                    dot0 = fma(q0[b], kv, dot0);
                    dot1 = fma(q1[b], kv, dot1);
                }
                const float s0 = simd_sum(dot0);
                const float s1 = simd_sum(dot1);

                float alpha0 = 1.0f;
                float w0 = 0.0f;
                if (act0) {
                    const float m_new = metal::max(m0, s0);
                    alpha0 = (m0 == -INFINITY) ? 0.0f : metal::exp(m0 - m_new);
                    w0 = metal::exp(s0 - m_new);
                    l0 = l0 * alpha0 + w0;
                    m0 = m_new;
                }
                float alpha1 = 1.0f;
                float w1 = 0.0f;
                if (act1) {
                    const float m_new = metal::max(m1, s1);
                    alpha1 = (m1 == -INFINITY) ? 0.0f : metal::exp(m1 - m_new);
                    w1 = metal::exp(s1 - m_new);
                    l1 = l1 * alpha1 + w1;
                    m1 = m_new;
                }

                threadgroup const uchar* v_tok = sm_v + k * 144u;
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    threadgroup const uchar* vb = v_tok + b * 18u;
                    const ushort dv_bits = ushort(vb[0]) | (ushort(vb[1]) << 8u);
                    const float dv = float(as_type<half>(dv_bits));
                    const float vv = (float((vb[nib_byte] >> nib_shift) & 15u) - 8.0f) * dv;
                    if (act0) {
                        acc0[b] = fma(acc0[b], alpha0, w0 * vv);
                    }
                    if (act1) {
                        acc1[b] = fma(acc1[b], alpha1, w1 * vv);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (v0) {
        const uint p0 = (bi0 * p.n_heads + h0) * p.n_splits + split;
        if (lane == 0u) {
            part_m[p0] = m0;
            part_l[p0] = l0;
        }
        const ulong o0 = ulong(p0) * 256ul;
        #pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
            part_o[o0 + b * 32u + lane] = acc0[b];
        }
    }
    if (v1) {
        const uint p1 = (bi1 * p.n_heads + h1) * p.n_splits + split;
        if (lane == 0u) {
            part_m[p1] = m1;
            part_l[p1] = l1;
        }
        const ulong o1 = ulong(p1) * 256ul;
        #pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
            part_o[o1 + b * 32u + lane] = acc1[b];
        }
    }
}

// ---------------------------------------------------------------------------
// Twig factorized token-level tree speculative verification kernels (N <= 16)
// ---------------------------------------------------------------------------

struct GdnConvTreeParams {
    uint channels;
    uint keep;
    uint n_nodes;
    uint _pad;
    int parents[16];
};

struct GdnStepTreeParams {
    uint nk;
    uint nv;
    uint head_dim;
    uint conv_c;
    uint v_offset;
    uint n_nodes;
    uint tiled_hk;
    uint _pad;
    int parents[16];
};

struct GdnConvPathParams {
    uint channels;
    uint keep;
    uint path_len;
    uint _pad;
    uint win_nodes[16];
};

struct GdnStepPathParams {
    uint nk;
    uint nv;
    uint head_dim;
    uint conv_c;
    uint v_offset;
    uint path_len;
    uint tiled_hk;
    uint _pad;
    uint win_nodes[16];
};

struct GqaTreeParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint pos0;
    uint max_seq;
    uint n_splits;
    uint batch;
    uint kv_end;
    float scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    uint anc_mask[16];
};

struct KvCompactQ4Params {
    uint n_kv_heads;
    uint row_bytes;
    uint pos0;
    uint max_seq;
    uint path_len;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    uint win_nodes[16];
};

struct GatherRowsParams {
    uint row_len;
    uint n_rows;
    uint max_src_rows;
    uint _pad;
    uint src_idx[16];
};

struct DraftTreeSelectParams {
    uint n_cand;
    uint k;
    uint id_map_len;
    uint batch;
    uint base_pos;
    uint seed_lo;
    uint seed_hi;
    uint sampled;
    float q_temp;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    uint child1[4];
    uint child2[4];
};

// Tree causal depthwise conv1d + SiLU (read-only conv_hist_in, N <= 16 nodes).
// Grid: (ceil(channels / 256), 1, 1), Block: (256, 1, 1).
kernel void gdn_conv_silu_tree(
    device const float* qkv_in [[buffer(0)]],
    device const float* conv_hist_in [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GdnConvTreeParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.channels || p.keep > 3u || p.n_nodes == 0u || p.n_nodes > 16u) return;
    const uint ksize = p.keep + 1u;
    const ulong wbase = ulong(tid) * ulong(ksize);
    const float w0 = weights[wbase];
    const float w1 = (p.keep >= 1u) ? weights[wbase + 1ul] : 0.0f;
    const float w2 = (p.keep >= 2u) ? weights[wbase + 2ul] : 0.0f;
    const float w3 = (p.keep >= 3u) ? weights[wbase + 3ul] : 0.0f;
    const float h0 = (p.keep >= 1u) ? conv_hist_in[tid] : 0.0f;
    const float h1 = (p.keep >= 2u) ? conv_hist_in[ulong(p.channels) + tid] : 0.0f;
    const float h2 = (p.keep >= 3u) ? conv_hist_in[2ul * ulong(p.channels) + tid] : 0.0f;

    for (uint i = 0u; i < p.n_nodes; ++i) {
        const int p1 = (i == 0u) ? -1 : p.parents[i];
        const int p2 = (p1 >= 0 && uint(p1) < i) ? p.parents[uint(p1)] : -1;
        const int p3 = (p2 >= 0 && uint(p2) < uint(p1)) ? p.parents[uint(p2)] : -1;
        const ulong off = ulong(i) * ulong(p.channels) + tid;
        const float cur = qkv_in[off];
        float acc;
        if (p.keep == 3u) {
            float t0, t1, t2;
            if (p1 < 0 || uint(p1) >= i) {
                t0 = h0; t1 = h1; t2 = h2;
            } else if (p2 < 0 || uint(p2) >= uint(p1)) {
                t0 = h1; t1 = h2; t2 = qkv_in[ulong(uint(p1)) * ulong(p.channels) + tid];
            } else if (p3 < 0 || uint(p3) >= uint(p2)) {
                t0 = h2;
                t1 = qkv_in[ulong(uint(p2)) * ulong(p.channels) + tid];
                t2 = qkv_in[ulong(uint(p1)) * ulong(p.channels) + tid];
            } else {
                t0 = qkv_in[ulong(uint(p3)) * ulong(p.channels) + tid];
                t1 = qkv_in[ulong(uint(p2)) * ulong(p.channels) + tid];
                t2 = qkv_in[ulong(uint(p1)) * ulong(p.channels) + tid];
            }
            acc = t0 * w0 + t1 * w1 + t2 * w2 + cur * w3;
        } else if (p.keep == 2u) {
            float t0, t1;
            if (p1 < 0 || uint(p1) >= i) {
                t0 = h0; t1 = h1;
            } else if (p2 < 0 || uint(p2) >= uint(p1)) {
                t0 = h1; t1 = qkv_in[ulong(uint(p1)) * ulong(p.channels) + tid];
            } else {
                t0 = qkv_in[ulong(uint(p2)) * ulong(p.channels) + tid];
                t1 = qkv_in[ulong(uint(p1)) * ulong(p.channels) + tid];
            }
            acc = t0 * w0 + t1 * w1 + cur * w2;
        } else if (p.keep == 1u) {
            const float t0 = (p1 >= 0 && uint(p1) < i)
                ? qkv_in[ulong(uint(p1)) * ulong(p.channels) + tid]
                : h0;
            acc = t0 * w0 + cur * w1;
        } else {
            acc = cur * w0;
        }
        out[off] = gdn_silu(acc);
    }
}

// Twig division-free factorized register-resident GDN tree recurrence (head_dim == 128, N <= 16).
// Zero stack spills: stages k[16, 128], backward cumulative decay products, and per-SG deltas
// in 9.9 KiB threadgroup SRAM; reads `state_in` ONCE with ZERO state_out writes or extra copies!
// Grid: (32, nv, 1), Block: (128, 1, 1).
kernel void gdn_step_tree(
    device const float* state_in [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const float* k [[buffer(2)]],
    device const float* conv_v [[buffer(3)]],
    device const float* decay [[buffer(4)]],
    device const float* beta [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant GdnStepTreeParams& p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint hv = tg.y;
    if (p.nk == 0u || p.nv == 0u || (p.nv % p.nk) != 0u || hv >= p.nv || tg.x >= 32u || p.head_dim != 128u || p.n_nodes == 0u || p.n_nodes > 16u) return;
    const uint row = tg.x * 4u + sg;
    const uint hk = (p.tiled_hk != 0u) ? (hv % p.nk) : (hv / (p.nv / p.nk));
    const ulong sbase = ulong(hv * 128u + row) * 128ul;
    const ulong qk_row_stride = ulong(p.nk) * 128ul;
    const ulong y_row_stride = ulong(p.nv) * 128ul;

    threadgroup float sm_k[16 * 128];
    threadgroup float sm_g[16];
    threadgroup float sm_b[16];
    threadgroup uchar sm_anc[16 * 16];
    threadgroup uchar sm_d[16];
    threadgroup float sm_deltas[4][16];

    for (uint i = 0u; i < p.n_nodes; ++i) {
        sm_k[i * 128u + tid] = k[ulong(i) * qk_row_stride + ulong(hk) * 128ul + tid];
    }
    if (tid < p.n_nodes) {
        sm_g[tid] = decay[ulong(tid) * ulong(p.nv) + hv];
        sm_b[tid] = beta[ulong(tid) * ulong(p.nv) + hv];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.n_nodes) {
        uint cnt = 0u;
        uint cur_u = tid;
        int par = (tid == 0u) ? -1 : p.parents[tid];
        for (uint hop = 0u; hop < 16u; ++hop) {
            if (par < 0 || uint(par) >= cur_u) break;
            const uint anc = uint(par);
            sm_anc[tid * 16u + cnt] = uchar(anc);
            cnt++;
            cur_u = anc;
            par = (anc == 0u) ? -1 : p.parents[anc];
        }
        sm_d[tid] = uchar(cnt);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float s0 = state_in[sbase + lane];
    const float s1 = state_in[sbase + lane + 32u];
    const float s2 = state_in[sbase + lane + 64u];
    const float s3 = state_in[sbase + lane + 96u];

    for (uint i = 0u; i < p.n_nodes; ++i) {
        float p0 = s0;
        float p1 = s1;
        float p2 = s2;
        float p3 = s3;
        const uint d = uint(sm_d[i]);
        const uint a_off = i * 16u;
        // Replay each ancestor's sequential FP32 decay and FMA chronologically
        // (root -> parent) so `gdn_step_tree` is bit-for-bit identical to
        // `gdn_step_path` / `gdn_step` even under catastrophic cancellation
        // with non-unit decays.
        for (uint step = 0u; step < d; ++step) {
            const uint anc = uint(sm_anc[a_off + (d - 1u - step)]);
            const float ga = sm_g[anc];
            const float da = sm_deltas[sg][anc];
            const uint k_off = anc * 128u;
            p0 *= ga;
            p1 *= ga;
            p2 *= ga;
            p3 *= ga;
            p0 = fma(sm_k[k_off + lane], da, p0);
            p1 = fma(sm_k[k_off + lane + 32u], da, p1);
            p2 = fma(sm_k[k_off + lane + 64u], da, p2);
            p3 = fma(sm_k[k_off + lane + 96u], da, p3);
        }
        const float gi = sm_g[i];
        p0 *= gi;
        p1 *= gi;
        p2 *= gi;
        p3 *= gi;

        const uint ki_off = i * 128u;
        const float k0 = sm_k[ki_off + lane];
        const float k1 = sm_k[ki_off + lane + 32u];
        const float k2 = sm_k[ki_off + lane + 64u];
        const float k3 = sm_k[ki_off + lane + 96u];
        const float v_val = conv_v[ulong(i) * ulong(p.conv_c) + ulong(p.v_offset) + ulong(hv) * 128ul + row];
        const float pred = simd_sum(fma(p0, k0, fma(p1, k1, fma(p2, k2, p3 * k3))));
        const float d_i = (v_val - pred) * sm_b[i];
        if (lane == 0u) {
            sm_deltas[sg][i] = d_i;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        p0 = fma(k0, d_i, p0);
        p1 = fma(k1, d_i, p1);
        p2 = fma(k2, d_i, p2);
        p3 = fma(k3, d_i, p3);

        const ulong qbase = ulong(i) * qk_row_stride + ulong(hk) * 128ul;
        const float q0 = q[qbase + lane];
        const float q1 = q[qbase + lane + 32u];
        const float q2 = q[qbase + lane + 64u];
        const float q3 = q[qbase + lane + 96u];
        const float out_v = simd_sum(fma(p0, q0, fma(p1, q1, fma(p2, q2, p3 * q3))));
        if (lane == 0u) {
            y[ulong(i) * y_row_stride + ulong(hv) * 128ul + row] = out_v;
        }
    }
}

// Winning-path causal depthwise conv1d + SiLU commit (gathers win_nodes[0..path_len],
// updates conv_hist_in -> conv_hist_out, writes packed out[0..path_len]).
// Grid: (ceil(channels / 256), 1, 1), Block: (256, 1, 1).
kernel void gdn_conv_silu_path(
    device const float* qkv_in [[buffer(0)]],
    device const float* conv_hist_in [[buffer(1)]],
    device float* conv_hist_out [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant GdnConvPathParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.channels || p.keep > 3u || p.path_len == 0u || p.path_len > 16u) return;
    for (uint s = 0u; s < p.path_len; ++s) {
        if (p.win_nodes[s] >= 16u) return;
    }
    const uint ksize = p.keep + 1u;
    const ulong wbase = ulong(tid) * ulong(ksize);
    const float w0 = weights[wbase];
    const float w1 = (p.keep >= 1u) ? weights[wbase + 1ul] : 0.0f;
    const float w2 = (p.keep >= 2u) ? weights[wbase + 2ul] : 0.0f;
    const float w3 = (p.keep >= 3u) ? weights[wbase + 3ul] : 0.0f;
    float h0 = (p.keep >= 1u) ? conv_hist_in[tid] : 0.0f;
    float h1 = (p.keep >= 2u) ? conv_hist_in[ulong(p.channels) + tid] : 0.0f;
    float h2 = (p.keep >= 3u) ? conv_hist_in[2ul * ulong(p.channels) + tid] : 0.0f;

    for (uint s = 0u; s < p.path_len; ++s) {
        const uint node = p.win_nodes[s];
        const float cur = qkv_in[ulong(node) * ulong(p.channels) + tid];
        float acc;
        if (p.keep == 3u) {
            acc = h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
            h0 = h1; h1 = h2; h2 = cur;
        } else if (p.keep == 2u) {
            acc = h0 * w0 + h1 * w1 + cur * w2;
            h0 = h1; h1 = cur;
        } else if (p.keep == 1u) {
            acc = h0 * w0 + cur * w1;
            h0 = cur;
        } else {
            acc = cur * w0;
        }
        out[ulong(s) * ulong(p.channels) + tid] = gdn_silu(acc);
    }
    if (p.keep >= 1u) conv_hist_out[tid] = h0;
    if (p.keep >= 2u) conv_hist_out[ulong(p.channels) + tid] = h1;
    if (p.keep >= 3u) conv_hist_out[2ul * ulong(p.channels) + tid] = h2;
}

// Winning-path GDN state commit: reads state_in ONCE, replays packed k/v with indexed
// decay/beta along win_nodes[0..path_len], and writes final state_out ONCE (zero GEMVs).
// Grid: (32, nv, 1), Block: (128, 1, 1).
kernel void gdn_step_path(
    device const float* state_in [[buffer(0)]],
    device float* state_out [[buffer(1)]],
    device const float* k_packed [[buffer(2)]],
    device const float* conv_v_packed [[buffer(3)]],
    device const float* decay_tree [[buffer(4)]],
    device const float* beta_tree [[buffer(5)]],
    constant GdnStepPathParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg.x * 4u + sg;
    const uint hv = tg.y;
    if (p.nk == 0u || p.nv == 0u || (p.nv % p.nk) != 0u || hv >= p.nv || row >= 128u || p.head_dim != 128u || p.path_len == 0u || p.path_len > 16u) return;
    for (uint s = 0u; s < p.path_len; ++s) {
        if (p.win_nodes[s] >= 16u) return;
    }
    const uint hk = (p.tiled_hk != 0u) ? (hv % p.nk) : (hv / (p.nv / p.nk));
    const ulong sbase = ulong(hv * 128u + row) * 128ul;
    const ulong qk_row_stride = ulong(p.nk) * 128ul;

    float s0 = state_in[sbase + lane];
    float s1 = state_in[sbase + lane + 32u];
    float s2 = state_in[sbase + lane + 64u];
    float s3 = state_in[sbase + lane + 96u];

    for (uint s = 0u; s < p.path_len; ++s) {
        const uint node = p.win_nodes[s];
        const float g = decay_tree[ulong(node) * ulong(p.nv) + hv];
        const float b = beta_tree[ulong(node) * ulong(p.nv) + hv];
        const float v_val = conv_v_packed[ulong(s) * ulong(p.conv_c) + ulong(p.v_offset) + ulong(hv) * 128ul + row];
        const ulong kbase = ulong(s) * qk_row_stride + ulong(hk) * 128ul;
        const float k0 = k_packed[kbase + lane];
        const float k1 = k_packed[kbase + lane + 32u];
        const float k2 = k_packed[kbase + lane + 64u];
        const float k3 = k_packed[kbase + lane + 96u];

        s0 *= g; s1 *= g; s2 *= g; s3 *= g;
        const float pred = simd_sum(fma(s0, k0, fma(s1, k1, fma(s2, k2, s3 * k3))));
        const float delta = (v_val - pred) * b;
        s0 = fma(k0, delta, s0);
        s1 = fma(k1, delta, s1);
        s2 = fma(k2, delta, s2);
        s3 = fma(k3, delta, s3);
    }

    state_out[sbase + lane] = s0;
    state_out[sbase + lane + 32u] = s1;
    state_out[sbase + lane + 64u] = s2;
    state_out[sbase + lane + 96u] = s3;
}

// Tree-masked exact-FP32 compressed-domain Q4_0 Flash-SDPA (N <= 16 nodes, head_dim == 256).
// Supports both 16 trunk Full-Attention layers and blk.64 batched tree drafting levels:
// prefix slots `pp < pos0` are always visible; tree slots `pos0 <= pp < kv_end` are visible
// iff `(anc_mask[bi] >> (pp - pos0)) & 1 != 0`.
// Grid: (n_kv_heads, ceil(batch * group / 16), n_splits), Block: (256, 1, 1).
kernel void bonsai_gqa_q4_tree(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* part_m [[buffer(3)]],
    device float* part_l [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    constant GqaTreeParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint hkv = tgid.x;
    const uint q_tile = tgid.y;
    const uint split = tgid.z;
    if (p.n_kv_heads == 0u || p.n_splits == 0u || p.batch == 0u || p.batch > 16u || p.head_dim != 256u) return;
    if (p.kv_end < p.pos0 || p.kv_end > p.max_seq || (p.kv_end - p.pos0) > 16u) return;
    const uint group = p.n_heads / p.n_kv_heads;
    if (group == 0u || p.n_heads != group * p.n_kv_heads) return;
    const uint npairs = p.batch * group;
    const uint c_base = q_tile * 16u;
    if (hkv >= p.n_kv_heads || split >= p.n_splits || c_base >= npairs) return;

    constexpr uint TK = 16u;
    threadgroup uint sk_u32[TK * 36u];
    threadgroup uint sv_u32[TK * 36u];

    const uint t_start = uint((ulong(p.kv_end) * ulong(split)) / ulong(p.n_splits));
    const uint t_end = uint((ulong(p.kv_end) * ulong(split + 1u)) / ulong(p.n_splits));

    const uint c0 = c_base + sg * 2u;
    const uint c1 = c0 + 1u;
    const bool v0 = c0 < npairs;
    const bool v1 = c1 < npairs;
    const uint bi0 = v0 ? (c0 / group) : 0u;
    const uint h0 = v0 ? (hkv * group + (c0 % group)) : 0u;
    const uint mask0 = v0 ? p.anc_mask[bi0] : 0u;
    const uint bi1 = v1 ? (c1 / group) : 0u;
    const uint h1 = v1 ? (hkv * group + (c1 % group)) : 0u;
    const uint mask1 = v1 ? p.anc_mask[bi1] : 0u;

    float q0[8];
    float q1[8];
    float acc0[8];
    float acc1[8];
    float m0 = -INFINITY;
    float l0 = 0.0f;
    float m1 = -INFINITY;
    float l1 = 0.0f;
    #pragma unroll
    for (uint b = 0u; b < 8u; ++b) {
        acc0[b] = 0.0f;
        acc1[b] = 0.0f;
    }

    if (t_start < t_end) {
        const ulong qb0 = (ulong(bi0) * ulong(p.n_heads) + ulong(h0)) * 256ul;
        const ulong qb1 = (ulong(bi1) * ulong(p.n_heads) + ulong(h1)) * 256ul;
        #pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
            q0[b] = v0 ? (q[qb0 + b * 32u + lane] * p.scale) : 0.0f;
            q1[b] = v1 ? (q[qb1 + b * 32u + lane] * p.scale) : 0.0f;
        }

        threadgroup const uchar* sm_k = reinterpret_cast<threadgroup const uchar*>(sk_u32);
        threadgroup const uchar* sm_v = reinterpret_cast<threadgroup const uchar*>(sv_u32);
        const uint nib_byte = 2u + (lane & 15u);
        const uint nib_shift = (lane >= 16u) ? 4u : 0u;
        const ulong kv_head_u32 = ulong(hkv) * ulong(p.max_seq) * 36ul;

        for (uint t0 = t_start; t0 < t_end; t0 += TK) {
            const uint tile_len = min(TK, t_end - t0);
            const uint n_words = tile_len * 36u;
            device const uint* k_u32 = reinterpret_cast<device const uint*>(k_cache) + kv_head_u32 + ulong(t0) * 36ul;
            device const uint* v_u32 = reinterpret_cast<device const uint*>(v_cache) + kv_head_u32 + ulong(t0) * 36ul;
            for (uint i = tid; i < n_words; i += 256u) {
                sk_u32[i] = k_u32[i];
                sv_u32[i] = v_u32[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0u; k < tile_len; ++k) {
                const uint pp = t0 + k;
                const bool act0 = v0 && ((pp < p.pos0) || (((mask0 >> (pp - p.pos0)) & 1u) != 0u));
                const bool act1 = v1 && ((pp < p.pos0) || (((mask1 >> (pp - p.pos0)) & 1u) != 0u));
                if (!act0 && !act1) continue;

                threadgroup const uchar* k_tok = sm_k + k * 144u;
                float dot0 = 0.0f;
                float dot1 = 0.0f;
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    threadgroup const uchar* kb = k_tok + b * 18u;
                    const ushort dk_bits = ushort(kb[0]) | (ushort(kb[1]) << 8u);
                    const float dk = float(as_type<half>(dk_bits));
                    const float kv = (float((kb[nib_byte] >> nib_shift) & 15u) - 8.0f) * dk;
                    dot0 = fma(q0[b], kv, dot0);
                    dot1 = fma(q1[b], kv, dot1);
                }
                const float s0 = simd_sum(dot0);
                const float s1 = simd_sum(dot1);

                float alpha0 = 1.0f;
                float w0 = 0.0f;
                if (act0) {
                    const float m_new = metal::max(m0, s0);
                    alpha0 = (m0 == -INFINITY) ? 0.0f : metal::exp(m0 - m_new);
                    w0 = metal::exp(s0 - m_new);
                    l0 = l0 * alpha0 + w0;
                    m0 = m_new;
                }
                float alpha1 = 1.0f;
                float w1 = 0.0f;
                if (act1) {
                    const float m_new = metal::max(m1, s1);
                    alpha1 = (m1 == -INFINITY) ? 0.0f : metal::exp(m1 - m_new);
                    w1 = metal::exp(s1 - m_new);
                    l1 = l1 * alpha1 + w1;
                    m1 = m_new;
                }

                threadgroup const uchar* v_tok = sm_v + k * 144u;
                #pragma unroll
                for (uint b = 0u; b < 8u; ++b) {
                    threadgroup const uchar* vb = v_tok + b * 18u;
                    const ushort dv_bits = ushort(vb[0]) | (ushort(vb[1]) << 8u);
                    const float dv = float(as_type<half>(dv_bits));
                    const float vv = (float((vb[nib_byte] >> nib_shift) & 15u) - 8.0f) * dv;
                    if (act0) acc0[b] = fma(acc0[b], alpha0, w0 * vv);
                    if (act1) acc1[b] = fma(acc1[b], alpha1, w1 * vv);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (v0) {
        const uint p0 = (bi0 * p.n_heads + h0) * p.n_splits + split;
        if (lane == 0u) {
            part_m[p0] = m0;
            part_l[p0] = l0;
        }
        const ulong o0 = ulong(p0) * 256ul;
        #pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
            part_o[o0 + b * 32u + lane] = acc0[b];
        }
    }
    if (v1) {
        const uint p1 = (bi1 * p.n_heads + h1) * p.n_splits + split;
        if (lane == 0u) {
            part_m[p1] = m1;
            part_l[p1] = l1;
        }
        const ulong o1 = ulong(p1) * 256ul;
        #pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
            part_o[o1 + b * 32u + lane] = acc1[b];
        }
    }
}

// Overlap-safe in-place Q4_0 K+V winning-path compaction: copies slot `pos0 + win_nodes[k]`
// down to `pos0 + k` for ascending `k = 1..path_len` (topological order ensures win_nodes[k] >= k).
// Grid: (n_kv_heads, 1, 1), Block: (256, 1, 1).
kernel void bonsai_kv_compact_q4(
    device uchar* k_cache [[buffer(0)]],
    device uchar* v_cache [[buffer(1)]],
    constant KvCompactQ4Params& p [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint hkv = tg;
    if (hkv >= p.n_kv_heads || p.row_bytes == 0u || p.path_len <= 1u || p.path_len > 16u) return;
    for (uint k = 1u; k < p.path_len; ++k) {
        const uint src_node = p.win_nodes[k];
        if (src_node < k || ulong(p.pos0) + ulong(src_node) >= ulong(p.max_seq)) return;
    }
    const ulong head_off = ulong(hkv) * ulong(p.max_seq) * ulong(p.row_bytes);
    for (uint k = 1u; k < p.path_len; ++k) {
        const uint src_node = p.win_nodes[k];
        if (src_node != k) {
            const ulong src_row = head_off + ulong(p.pos0 + src_node) * ulong(p.row_bytes);
            const ulong dst_row = head_off + ulong(p.pos0 + k) * ulong(p.row_bytes);
            for (ulong b = ulong(tid); b < ulong(p.row_bytes); b += 256ul) {
                k_cache[dst_row + b] = k_cache[src_row + b];
                v_cache[dst_row + b] = v_cache[src_row + b];
            }
        }
    }
}

// Gather indexed f32 rows `dst[ri, :] = src[src_idx[ri], :]` (`n_rows <= 16`).
// Grid: (ceil(row_len / 256), n_rows, 1), Block: (256, 1, 1).
kernel void bonsai_gather_rows_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant GatherRowsParams& p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint col = tg.x * 256u + tid;
    const uint ri = tg.y;
    if (col >= p.row_len || ri >= p.n_rows || p.n_rows > 16u) return;
    const uint si = p.src_idx[ri];
    if (si >= p.max_src_rows) return;
    dst[ulong(ri) * ulong(p.row_len) + col] = src[ulong(si) * ulong(p.row_len) + col];
}

// Batched Stage-2 tree child selector for up to 4 concurrent blk.64 parents:
// - Greedy (`sampled == 0`): writes distinct top-1 into `tok_ids[child1]` and top-2 into `tok_ids[child2]`.
// - Sampled (`sampled != 0`): builds exact 24-bit integer CDF Q^(1) for `child1`, draws `t1`,
//   then zeroes `t1`, builds exact without-replacement 24-bit integer CDF Q^(2)(. | t1) for `child2`,
//   and draws `t2 != t1` (or writes all-zero sentinel to `out_prob[child2]` if remaining mass == 0).
// Grid: (1, batch, 1), Block: (256, 1, 1).
kernel void bonsai_draft_tree_select_b(
    device const float* cand_val [[buffer(0)]],
    device const uint* cand_idx [[buffer(1)]],
    device const uint* id_map [[buffer(2)]],
    device float* out_prob [[buffer(3)]],
    device uint* out_id [[buffer(4)]],
    device uint* tok_ids [[buffer(5)]],
    constant DraftTreeSelectParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint bi = tg.y;
    if (bi >= p.batch || p.batch == 0u || p.batch > 4u || p.k == 0u || p.k > 64u || p.n_cand > 4096u) return;
    const uint c1 = p.child1[bi];
    const uint c2 = p.child2[bi];
    if (c1 == 0u || c1 >= 16u) return;

    float lv[16];
    uint li[16];
    const ulong in_base = ulong(bi) * ulong(p.n_cand);
    for (uint r = 0u; r < 16u; ++r) {
        const uint pos = r * 256u + tid;
        if (pos < p.n_cand) {
            lv[r] = cand_val[in_base + pos];
            li[r] = cand_idx[in_base + pos];
        } else {
            lv[r] = -INFINITY;
            li[r] = 0xFFFFFFFFu;
        }
    }

    threadgroup float sm_v[2][8];
    threadgroup uint sm_i[2][8];
    threadgroup float top_v[64];
    threadgroup uint top_i[64];

    for (uint j = 0u; j < p.k; ++j) {
        const uint par = j & 1u;
        float bv = -INFINITY;
        uint bi_loc = 0xFFFFFFFFu;
        uint b_slot = 16u;
        for (uint r = 0u; r < 16u; ++r) {
            const float v = lv[r];
            const uint idx = li[r];
            if (idx != 0xFFFFFFFFu && (v > bv || (v == bv && idx < bi_loc))) {
                bv = v;
                bi_loc = idx;
                b_slot = r;
            }
        }
        float rv = bv;
        uint ri = bi_loc;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(rv, off);
            const uint oi = simd_shuffle_down(ri, off);
            if (oi != 0xFFFFFFFFu && (ri == 0xFFFFFFFFu || ov > rv || (ov == rv && oi < ri))) {
                rv = ov;
                ri = oi;
            }
        }
        if (lane == 0u) {
            sm_v[par][sg] = rv;
            sm_i[par][sg] = ri;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float win_v = sm_v[par][0];
        uint win_i = sm_i[par][0];
        for (uint w = 1u; w < 8u; ++w) {
            const float ov = sm_v[par][w];
            const uint oi = sm_i[par][w];
            if (oi != 0xFFFFFFFFu && (win_i == 0xFFFFFFFFu || ov > win_v || (ov == win_v && oi < win_i))) {
                win_v = ov;
                win_i = oi;
            }
        }
        if (tid == 0u) {
            top_v[j] = win_v;
            top_i[j] = (win_i < p.id_map_len) ? id_map[win_i] : 0u;
        }
        if (b_slot < 16u && bi_loc == win_i) {
            lv[b_slot] = -INFINITY;
            li[b_slot] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        if (p.sampled == 0u) {
            tok_ids[c1] = top_i[0];
            if (c2 > 0u && c2 < 16u && c2 != c1) {
                tok_ids[c2] = (p.k >= 2u) ? top_i[1] : top_i[0];
            }
            return;
        }

        const float top0 = top_v[0];
        float w[64];
        float sum_w = 0.0f;
        if (metal::isfinite(top0)) {
            for (uint j = 0u; j < p.k; ++j) {
                const float diff = (top_v[j] - top0) / p.q_temp;
                const float ej = (diff > -88.0f) ? metal::exp(diff) : 0.0f;
                w[j] = ej;
                sum_w += ej;
            }
        } else if (metal::isinf(top0) && top0 > 0.0f) {
            for (uint j = 0u; j < p.k; ++j) {
                const float ej = (metal::isinf(top_v[j]) && top_v[j] > 0.0f) ? 1.0f : 0.0f;
                w[j] = ej;
                sum_w += ej;
            }
        }
        if (sum_w <= 0.0f || !metal::isfinite(sum_w) || !metal::isfinite(1.0f / sum_w)) {
            const float inv = 1.0f / float(p.k);
            for (uint j = 0u; j < p.k; ++j) w[j] = inv;
            sum_w = 1.0f;
        }

        const ulong seed = ulong(p.seed_lo) | (ulong(p.seed_hi) << 32ul);

        // Child 1: exact 24-bit integer CDF over w[0..k].
        const ulong base1 = ulong(c1) * ulong(p.k);
        const float inv1 = 1.0f / sum_w;
        uint cdf1[64];
        uint prev1 = 0u;
        float run1 = 0.0f;
        uint last_nz1 = 0u;
        for (uint j = 0u; j < p.k; ++j) {
            if (w[j] > 0.0f) last_nz1 = j;
        }
        for (uint j = 0u; j < p.k; ++j) {
            run1 += w[j];
            uint cur;
            if (w[j] <= 0.0f) {
                cur = prev1;
            } else if (j == last_nz1) {
                cur = 16777216u;
            } else {
                cur = min(16777216u, uint(metal::rint((run1 * inv1) * 16777216.0f)));
                if (cur < prev1) cur = prev1;
            }
            cdf1[j] = cur;
            out_prob[base1 + j] = float(cur - prev1) * (1.0f / 16777216.0f);
            out_id[base1 + j] = top_i[j];
            prev1 = cur;
        }
        // Stride 32 is collision-free for all child slots c1, c2 in 1..MAX_TWIG_NODES (16 < 31).
        ulong z1 = (seed ^ 0x2468ACE013579BDFul)
            ^ (ulong(p.base_pos) * 32ul + ulong(c1) + 1ul) * 0x9e3779b97f4a7c15ul;
        z1 = (z1 ^ (z1 >> 30ul)) * 0xbf58476d1ce4e5b9ul;
        z1 = (z1 ^ (z1 >> 27ul)) * 0x94d049bb133111ebul;
        z1 ^= z1 >> 31ul;
        const uint u1 = uint(z1 >> 40ul);
        uint chosen1 = last_nz1;
        for (uint j = 0u; j < p.k; ++j) {
            if (u1 < cdf1[j]) {
                chosen1 = j;
                break;
            }
        }
        tok_ids[c1] = top_i[chosen1];

        // Child 2 (without replacement): zero out chosen1 and build exact 24-bit CDF Q^(2).
        if (c2 > 0u && c2 < 16u && c2 != c1) {
            const ulong base2 = ulong(c2) * ulong(p.k);
            w[chosen1] = 0.0f;
            float sum2 = 0.0f;
            uint last_nz2 = 0u;
            bool has_nz2 = false;
            for (uint j = 0u; j < p.k; ++j) {
                if (w[j] > 0.0f) {
                    sum2 += w[j];
                    last_nz2 = j;
                    has_nz2 = true;
                }
            }
            if (!has_nz2 || sum2 <= 0.0f || !metal::isfinite(sum2) || !metal::isfinite(1.0f / sum2)) {
                for (uint j = 0u; j < p.k; ++j) {
                    out_prob[base2 + j] = 0.0f;
                    out_id[base2 + j] = top_i[j];
                }
                tok_ids[c2] = top_i[chosen1];
            } else {
                const float inv2 = 1.0f / sum2;
                uint cdf2[64];
                uint prev2 = 0u;
                float run2 = 0.0f;
                for (uint j = 0u; j < p.k; ++j) {
                    run2 += w[j];
                    uint cur;
                    if (w[j] <= 0.0f) {
                        cur = prev2;
                    } else if (j == last_nz2) {
                        cur = 16777216u;
                    } else {
                        cur = min(16777216u, uint(metal::rint((run2 * inv2) * 16777216.0f)));
                        if (cur < prev2) cur = prev2;
                    }
                    cdf2[j] = cur;
                    out_prob[base2 + j] = float(cur - prev2) * (1.0f / 16777216.0f);
                    out_id[base2 + j] = top_i[j];
                    prev2 = cur;
                }
                ulong z2 = (seed ^ 0x2468ACE013579BDFul)
                    ^ (ulong(p.base_pos) * 32ul + ulong(c2) + 1ul) * 0x9e3779b97f4a7c15ul;
                z2 = (z2 ^ (z2 >> 30ul)) * 0xbf58476d1ce4e5b9ul;
                z2 = (z2 ^ (z2 >> 27ul)) * 0x94d049bb133111ebul;
                z2 ^= z2 >> 31ul;
                const uint u2 = uint(z2 >> 40ul);
                uint chosen2 = last_nz2;
                for (uint j = 0u; j < p.k; ++j) {
                    if (u2 < cdf2[j]) {
                        chosen2 = j;
                        break;
                    }
                }
                tok_ids[c2] = top_i[chosen2];
            }
        }
    }
}

struct LoraParams {
    uint batch;
    uint in_dim;
    uint out_dim;
    uint rank;
    float scale;
};

// Grid: (rank, batch, 1), Threadgroup: (256, 1, 1) (8 SIMD groups of 32 lanes).
// Computes h[b, r] = scale * sum_{k=0..in_dim} A[r, k] * x[b, k] in FP32.
// Uses coalesced 128-bit `float4` loads when `in_dim % 4 == 0` and rows are 16-byte aligned.
kernel void lora_project_a_f32(
    device const float* x       [[buffer(0)]],
    device const float* a_w     [[buffer(1)]],
    device float* h_out         [[buffer(2)]],
    constant LoraParams& p      [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm[8];
    const uint r = tgid.x;
    const uint b = tgid.y;
    float acc = 0.0f;
    if (r < p.rank && b < p.batch) {
        const ulong x_base = ulong(b) * ulong(p.in_dim);
        const ulong a_base = ulong(r) * ulong(p.in_dim);
        const device float* x_row = x + x_base;
        const device float* a_row = a_w + a_base;
        if ((p.in_dim & 3u) == 0u
            && ((reinterpret_cast<ulong>(x_row) | reinterpret_cast<ulong>(a_row)) & 15ul) == 0ul)
        {
            const device float4* x4 = reinterpret_cast<const device float4*>(x_row);
            const device float4* a4 = reinterpret_cast<const device float4*>(a_row);
            const uint n4 = p.in_dim >> 2;
            float4 v_acc = float4(0.0f);
            for (uint k = tid; k < n4; k += 256u) {
                v_acc = fma(a4[k], x4[k], v_acc);
            }
            acc = (v_acc.x + v_acc.y) + (v_acc.z + v_acc.w);
        } else {
            for (uint k = tid; k < p.in_dim; k += 256u) {
                acc = fma(a_row[k], x_row[k], acc);
            }
        }
    }
    const float sg_val = simd_sum(acc);
    if (lane == 0u && sg < 8u) {
        sm[sg] = sg_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u && r < p.rank && b < p.batch) {
        float total = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            total += sm[i];
        }
        h_out[ulong(b) * ulong(p.rank) + ulong(r)] = total * p.scale;
    }
}

// Grid: (ceil(out_dim / 256), batch, 1), Threadgroup: (256, 1, 1).
// Computes y[b, o] += sum_{r=0..rank} B[o, r] * h[b, r] in FP32 (immutable base weights).
// Stages `h[b, 0..rank]` once per threadgroup into SRAM (`sm_h[64]`) when `rank <= 64`.
kernel void lora_project_b_add_f32(
    device const float* h_in    [[buffer(0)]],
    device const float* b_w     [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant LoraParams& p      [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_h[64];
    const uint o = gid.x;
    const uint b = gid.y;
    const ulong h_base = ulong(b) * ulong(p.rank);
    const bool use_smem = (p.rank <= 64u);
    if (use_smem && b < p.batch && tid < p.rank) {
        sm_h[tid] = h_in[h_base + ulong(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (o >= p.out_dim || b >= p.batch) {
        return;
    }
    const ulong b_base = ulong(o) * ulong(p.rank);
    float acc = 0.0f;
    if (use_smem) {
        for (uint r = 0u; r < p.rank; ++r) {
            acc = fma(b_w[b_base + ulong(r)], sm_h[r], acc);
        }
    } else {
        for (uint r = 0u; r < p.rank; ++r) {
            acc = fma(b_w[b_base + ulong(r)], h_in[h_base + ulong(r)], acc);
        }
    }
    y[ulong(b) * ulong(p.out_dim) + ulong(o)] += acc;
}

// =============================================================================
// TQ1_0 / Q2_K / Q3_K / native-F16 GDN kernels (Loyal 6GB & qwen35 ternary)
// =============================================================================

struct EmbedQ2kBParams {
    uint vocab;
    uint hidden;
    uint row_bytes;
    uint batch;
    uint tok_ids[32];
};

// Batched GGML_TYPE_Q2_K (84 B/256) embedding lookup for batch = 1..=32.
// Grid: (hidden / 256, batch, 1), Block: (256, 1, 1).
kernel void bonsai_embed_q2_k_b(
    device const uchar* w [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant EmbedQ2kBParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint blk_i = tgid.x;
    const uint bi = tgid.y;
    const uint col = blk_i * 256u + tid;
    if (bi >= p.batch || col >= p.hidden) return;

    const ulong out_idx = ulong(bi) * ulong(p.hidden) + ulong(col);
    const uint tok_id = p.tok_ids[bi];
    if (tok_id >= p.vocab) {
        out[out_idx] = 0.0f;
        return;
    }

    device const uchar* blk = w + ulong(tok_id) * ulong(p.row_bytes) + ulong(blk_i) * 84ul;
    const ushort d_bits = ushort(blk[80]) | (ushort(blk[81]) << 8u);
    const ushort dm_bits = ushort(blk[82]) | (ushort(blk[83]) << 8u);
    const float d = float(as_type<half>(d_bits));
    const float dmin = float(as_type<half>(dm_bits));

    const uchar sc = blk[tid >> 4u];
    const float dl = d * float(sc & 0x0Fu);
    const float ml = dmin * float(sc >> 4u);

    const uint q_off = 16u + ((tid >> 7u) << 5u) + (tid & 31u);
    const uint shift = ((tid >> 5u) & 3u) << 1u;
    const uint qv = (uint(blk[q_off]) >> shift) & 3u;
    out[out_idx] = fma(dl, float(qv), -ml);
}

// Warp/simdgroup-parallel GGML_TYPE_Q3_K (110 B/256) GEMV for batch >= 1.
// Uses strictly 2-byte-aligned reads (110 is divisible by 2, NOT 4).
// Grid: (ceil(rows / 4), batch, 1), Block: (128, 1, 1) (4 simdgroups = 4 rows/TG).
kernel void q3_k_gemv_b(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Ptq1GemmBParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 4u + sg;
    const uint bi = tgid.y;
    if (row >= p.rows || bi >= p.batch) return;

    device const uchar* blk = w + ulong(row) * ulong(p.row_bytes);
    device const float* x_row = x + ulong(bi) * ulong(p.k) + ulong(lane);
    const uint sub16 = lane >> 4u;
    const uint sh_lo = sub16 << 3u;
    const uint sh_hi = sh_lo + 16u;

    float acc = 0.0f;
    for (uint b = 0u; b < p.nb; ++b) {
        const uint hm = uint(blk[lane]);
        const uint qs0 = uint(blk[32u + lane]);
        const uint qs1 = uint(blk[64u + lane]);

        device const ushort* sc16 = reinterpret_cast<device const ushort*>(blk + 96);
        const uint aux0 = uint(sc16[0]) | (uint(sc16[1]) << 16u);
        const uint aux1 = uint(sc16[2]) | (uint(sc16[3]) << 16u);
        const uint aux2 = uint(sc16[4]) | (uint(sc16[5]) << 16u);
        const float d_all = float(as_type<half>(sc16[6]));

        const uint s0 = (aux0 & 0x0f0f0f0fu) | ((aux2 & 0x03030303u) << 4u);
        const uint s1 = (aux1 & 0x0f0f0f0fu) | (((aux2 >> 2u) & 0x03030303u) << 4u);
        const uint s2 = ((aux0 >> 4u) & 0x0f0f0f0fu) | (((aux2 >> 4u) & 0x03030303u) << 4u);
        const uint s3 = ((aux1 >> 4u) & 0x0f0f0f0fu) | (((aux2 >> 6u) & 0x03030303u) << 4u);

        float blk_sum = 0.0f;
        int qv, sc;

        qv = int((qs0 & 3u) + ((hm & 1u) << 2u)) - 4;
        sc = int((s0 >> sh_lo) & 255u) - 32;
        blk_sum = float(qv * sc) * x_row[0];

        qv = int(((qs0 >> 2u) & 3u) + (((hm >> 1u) & 1u) << 2u)) - 4;
        sc = int((s0 >> sh_hi) & 255u) - 32;
        blk_sum = fma(float(qv * sc), x_row[32], blk_sum);

        qv = int(((qs0 >> 4u) & 3u) + (((hm >> 2u) & 1u) << 2u)) - 4;
        sc = int((s1 >> sh_lo) & 255u) - 32;
        blk_sum = fma(float(qv * sc), x_row[64], blk_sum);

        qv = int(((qs0 >> 6u) & 3u) + (((hm >> 3u) & 1u) << 2u)) - 4;
        sc = int((s1 >> sh_hi) & 255u) - 32;
        blk_sum = fma(float(qv * sc), x_row[96], blk_sum);

        qv = int((qs1 & 3u) + (((hm >> 4u) & 1u) << 2u)) - 4;
        sc = int((s2 >> sh_lo) & 255u) - 32;
        blk_sum = fma(float(qv * sc), x_row[128], blk_sum);

        qv = int(((qs1 >> 2u) & 3u) + (((hm >> 5u) & 1u) << 2u)) - 4;
        sc = int((s2 >> sh_hi) & 255u) - 32;
        blk_sum = fma(float(qv * sc), x_row[160], blk_sum);

        qv = int(((qs1 >> 4u) & 3u) + (((hm >> 6u) & 1u) << 2u)) - 4;
        sc = int((s3 >> sh_lo) & 255u) - 32;
        blk_sum = fma(float(qv * sc), x_row[192], blk_sum);

        qv = int(((qs1 >> 6u) & 3u) + (((hm >> 7u) & 1u) << 2u)) - 4;
        sc = int((s3 >> sh_hi) & 255u) - 32;
        blk_sum = fma(float(qv * sc), x_row[224], blk_sum);

        acc = fma(blk_sum, d_all, acc);
        blk += 110;
        x_row += 256;
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        y[ulong(bi) * ulong(p.rows) + ulong(row)] = acc;
    }
}

// High-bandwidth simdgroup-parallel GGML_TYPE_TQ1_0 (54 B/256) GEMV for decode & MSL 3.2 fallback.
// 8 simdgroups (256 threads) = 8 rows/TG sharing 4-block (1024-float) sm_x superblocks.
// Grid: (ceil(rows / 8), batch, 1), Block: (256, 1, 1).
kernel void tq1_0_gemv_b(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Ptq1GemmBParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm_x[1024];
    const uint bi = tgid.y;
    if (bi >= p.batch) return;

    const uint row = tgid.x * 8u + sg;
    const bool valid_r = row < p.rows;
    const uint clamped_r = valid_r ? row : (p.rows - 1u);
    device const uchar* blk = w + ulong(clamped_r) * ulong(p.row_bytes);
    device const float* x_row = x + ulong(bi) * ulong(p.k);

    const bool is_bc = lane < 20u;
    const bool is_b = lane < 16u;
    const uint bc_base = is_b ? (160u + lane) : (240u + (lane - 16u));
    const uint bc_stride = is_b ? 16u : 4u;

    float acc = 0.0f;
    for (uint b0 = 0u; b0 < p.nb; b0 += 4u) {
        const uint c_blks = min(4u, p.nb - b0);
        const uint c_elems = c_blks * 256u;
        const uint off4 = tid * 4u;
        if (off4 < c_elems) {
            const float4 xv = *reinterpret_cast<device const float4*>(x_row + ulong(b0) * 256ul + ulong(off4));
            *reinterpret_cast<threadgroup float4*>(sm_x + off4) = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r) {
            for (uint bi_blk = 0u; bi_blk < c_blks; ++bi_blk) {
                threadgroup const float* sx = sm_x + bi_blk * 256u;
                const ushort d_bits = ushort(blk[52]) | (ushort(blk[53]) << 8u);
                const float d = float(as_type<half>(d_bits));

                // Stage A: qs[0..32], 5 trits/byte across all 32 lanes
                uint bv = uint(blk[lane]);
                uint t;
                t = bv * 3u; float blk_sum = float(int(t >> 8u) - 1) * sx[lane]; bv = t & 255u;
                t = bv * 3u; blk_sum = fma(float(int(t >> 8u) - 1), sx[lane + 32u], blk_sum); bv = t & 255u;
                t = bv * 3u; blk_sum = fma(float(int(t >> 8u) - 1), sx[lane + 64u], blk_sum); bv = t & 255u;
                t = bv * 3u; blk_sum = fma(float(int(t >> 8u) - 1), sx[lane + 96u], blk_sum); bv = t & 255u;
                t = bv * 3u; blk_sum = fma(float(int(t >> 8u) - 1), sx[lane + 128u], blk_sum);

                // Stage B (lanes 0..16, 5 trits) and Stage C (lanes 16..20, 4 trits)
                if (is_bc) {
                    bv = uint(blk[32u + lane]);
                    uint pos = bc_base;
                    t = bv * 3u; blk_sum = fma(float(int(t >> 8u) - 1), sx[pos], blk_sum); bv = t & 255u; pos += bc_stride;
                    t = bv * 3u; blk_sum = fma(float(int(t >> 8u) - 1), sx[pos], blk_sum); bv = t & 255u; pos += bc_stride;
                    t = bv * 3u; blk_sum = fma(float(int(t >> 8u) - 1), sx[pos], blk_sum); bv = t & 255u; pos += bc_stride;
                    t = bv * 3u; blk_sum = fma(float(int(t >> 8u) - 1), sx[pos], blk_sum); bv = t & 255u;
                    if (is_b) {
                        pos += bc_stride;
                        t = bv * 3u; blk_sum = fma(float(int(t >> 8u) - 1), sx[pos], blk_sum);
                    }
                }
                acc = fma(blk_sum, d, acc);
                blk += 54;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_r) {
        acc = simd_sum(acc);
        if (lane == 0u) {
            y[ulong(bi) * ulong(p.rows) + ulong(row)] = acc;
        }
    }
}

// Fused native-F16 ssm_alpha/ssm_beta GEMV + GDN decay/beta gates in FP32.
// Grid: (nv, batch, 1), Block: (256, 1, 1).
kernel void bonsai_gdn_alpha_beta_decay_f16(
    device const half* ssm_alpha [[buffer(0)]],
    device const half* ssm_beta [[buffer(1)]],
    device const float* norm_x [[buffer(2)]],
    device const float* ssm_a [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* decay_out [[buffer(5)]],
    device float* beta_out [[buffer(6)]],
    constant GdnDecayParams& p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tg.x;
    const uint bi = tg.y;
    if (h >= p.nv) return;
    threadgroup float sm_a[8];
    threadgroup float sm_b[8];
    const ulong row_off = ulong(h) * ulong(p.hidden);
    const ulong x_off = ulong(bi) * ulong(p.hidden);
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256u) {
        const float xv = norm_x[x_off + ulong(i)];
        acc_a = fma(float(ssm_alpha[row_off + ulong(i)]), xv, acc_a);
        acc_b = fma(float(ssm_beta[row_off + ulong(i)]), xv, acc_b);
    }
    acc_a = simd_sum(acc_a);
    acc_b = simd_sum(acc_b);
    if (lane == 0u) {
        sm_a[sg] = acc_a;
        sm_b[sg] = acc_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_a = 0.0f;
        float tot_b = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            tot_a += sm_a[s];
            tot_b += sm_b[s];
        }
        const float x_sp = tot_a + dt_bias[h];
        const float sp = metal::max(x_sp, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(x_sp)));
        const ulong out_idx = ulong(bi) * ulong(p.nv) + ulong(h);
        decay_out[out_idx] = metal::exp(ssm_a[h] * sp);
        beta_out[out_idx] = 1.0f / (1.0f + metal::exp(-tot_b));
    }
}
";

/// Metal 4 matrix-unit (`mpp::tensor_ops::matmul2d`) PTQ1_0 and Q4_0 GEMM kernels
/// for Apple Silicon M5/M6 Neural Accelerators, compiled after [`SOURCE`] as one
/// MSL 4.0 library when the device supports Metal 4 tensor operations.
pub const MPP_SOURCE: &str = r"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using ptq1_mpp_dims = dextents<int32_t, 2>;
using ptq1_mpp_strides = array<int32_t, 2>;
using ptq1_mpp_tile = tensor<threadgroup half, ptq1_mpp_dims, tensor_inline>;
using ptq1_mpp_tg_out = tensor<threadgroup float, ptq1_mpp_dims, tensor_inline>;
using ptq1_mpp_dev_out = tensor<device float, ptq1_mpp_dims, tensor_inline>;

constexpr constant auto ptq1_mpp_shape8 = mpp::tensor_ops::matmul2d_descriptor(
    8, 16, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
constexpr constant auto ptq1_mpp_shape32 = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

// High-throughput zero-divergence Metal 4 MPP PTQ1_0 GEMM for B = 2..=8 (MTP verify).
// BM=8, BN=64, BK=128 (19.1 KiB SRAM), 256 threads (8 SGs unpack 64 rows; SGs 0..3 run 8x16 MPP).
// Reuses xs across 64 rows with a single coalesced float4 load per thread and zero epilogue SRAM!
// Grid: (ceil(rows / 64), 1, 1), Block: (256, 1, 1).
kernel void ptq1_0_gemm_mpp8(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Ptq1GemmBParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint STRIDE = 136u;
    threadgroup half xs[8 * STRIDE];
    threadgroup half wsm[64 * STRIDE];
    const uint n0 = tg * 64u;
    if (n0 >= p.rows || p.batch == 0u) return;
    const uint r_loc = (sg & 1u) * 32u + lane; // 0..63
    const uint q_id = sg >> 1;                 // 0..3 (zero divergence)
    const uint r = n0 + r_loc;
    const bool valid_r = r < p.rows;
    const ulong rb_u32 = ulong(p.row_bytes >> 2u);
    device const uint* wrow = reinterpret_cast<device const uint*>(w) + ulong(valid_r ? r : n0) * rb_u32;
    const uint sn_loc = sg * 16u;
    const uint sn = n0 + sn_loc;
    const bool active_sg = (sg < 4u) && (sn < p.rows);
    mpp::tensor_ops::matmul2d<ptq1_mpp_shape8, execution_simdgroup> product;

    for (uint b0 = 0u; b0 < p.batch; b0 += 8u) {
        const uint m_cur = min(8u, p.batch - b0);
        auto acc = product.template get_destination_cooperative_tensor<ptq1_mpp_tile, ptq1_mpp_tile, float>();
        if (active_sg) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) { acc[i] = 0.0f; }
        }

        for (uint blk = 0u; blk < p.nb; ++blk) {
            const uint k0 = blk * 128u;
            {
                const uint m = tid >> 5;
                const uint c4 = tid & 31u;
                const uint kk = k0 + c4 * 4u;
                const float4 xv = (m < m_cur && kk < p.k)
                    ? *reinterpret_cast<device const float4*>(x + ulong(b0 + m) * ulong(p.k) + kk)
                    : float4(0.0f);
                *reinterpret_cast<threadgroup half4*>(xs + m * STRIDE + c4 * 4u) = half4(xv);
            }
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(wsm + r_loc * STRIDE);
            if (valid_r) {
                ptq1_unpack_block_half4(wrow + ulong(blk) * 7ul, dst4, q_id);
            } else {
                const uint z0 = q_id * 8u;
                for (uint j = 0u; j < 8u; ++j) {
                    dst4[z0 + j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_sg) {
                ptq1_mpp_tile lhs0(xs, ptq1_mpp_dims(64, 8), ptq1_mpp_strides{1, int(STRIDE)});
                ptq1_mpp_tile rhs0(wsm + sn_loc * STRIDE, ptq1_mpp_dims(64, 16), ptq1_mpp_strides{1, int(STRIDE)});
                product.run(lhs0, rhs0, acc);
                ptq1_mpp_tile lhs1(xs + 64u, ptq1_mpp_dims(64, 8), ptq1_mpp_strides{1, int(STRIDE)});
                ptq1_mpp_tile rhs1(wsm + sn_loc * STRIDE + 64u, ptq1_mpp_dims(64, 16), ptq1_mpp_strides{1, int(STRIDE)});
                product.run(lhs1, rhs1, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_sg) {
            ptq1_mpp_dev_out out_t(
                y + ulong(b0) * ulong(p.rows) + ulong(sn),
                ptq1_mpp_dims(int(min(16u, p.rows - sn)), int(m_cur)),
                ptq1_mpp_strides{1, int(p.rows)});
            acc.store(out_t);
        }
    }
}

// High-throughput zero-divergence Metal 4 MPP fused FFN Gate+Up+SwiGLU for B = 2..=8.
// BM=8, BN=32 output rows/TG (wsm[0..32]=gate, wsm[32..64]=up, 19.1 KiB SRAM), 256 threads.
// Grid: (ceil(rows / 32), 1, 1), Block: (256, 1, 1).
kernel void ptq1_0_gemm_swiglu_mpp8(
    device const uchar* w_gate [[buffer(0)]],
    device const uchar* w_up [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Ptq1GemmBParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint STRIDE = 136u;
    threadgroup half tgm[8 * STRIDE + 64 * STRIDE]; // 19.1 KiB
    threadgroup half* xs = tgm;
    threadgroup half* wsm = tgm + 8 * STRIDE;
    threadgroup float* cs = reinterpret_cast<threadgroup float*>(tgm);
    const uint r0 = tg * 32u;
    if (r0 >= p.rows || p.batch == 0u) return;
    const uint r_loc = (sg & 1u) * 32u + lane; // 0..31 = gate, 32..63 = up
    const uint q_id = sg >> 1;                 // 0..3
    const bool is_up = r_loc >= 32u;
    const uint r = r0 + (is_up ? (r_loc - 32u) : r_loc);
    const bool valid_r = r < p.rows;
    const ulong rb_u32 = ulong(p.row_bytes >> 2u);
    device const uchar* wsrc = is_up ? w_up : w_gate;
    device const uint* wrow = reinterpret_cast<device const uint*>(wsrc) + ulong(valid_r ? r : r0) * rb_u32;
    const uint sn_loc = sg * 16u; // 0,16 = gate; 32,48 = up
    const bool active_sg = sg < 4u;
    mpp::tensor_ops::matmul2d<ptq1_mpp_shape8, execution_simdgroup> product;

    for (uint b0 = 0u; b0 < p.batch; b0 += 8u) {
        const uint m_cur = min(8u, p.batch - b0);
        auto acc = product.template get_destination_cooperative_tensor<ptq1_mpp_tile, ptq1_mpp_tile, float>();
        if (active_sg) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) { acc[i] = 0.0f; }
        }

        for (uint blk = 0u; blk < p.nb; ++blk) {
            const uint k0 = blk * 128u;
            {
                const uint m = tid >> 5;
                const uint c4 = tid & 31u;
                const uint kk = k0 + c4 * 4u;
                const float4 xv = (m < m_cur && kk < p.k)
                    ? *reinterpret_cast<device const float4*>(x + ulong(b0 + m) * ulong(p.k) + kk)
                    : float4(0.0f);
                *reinterpret_cast<threadgroup half4*>(xs + m * STRIDE + c4 * 4u) = half4(xv);
            }
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(wsm + r_loc * STRIDE);
            if (valid_r) {
                ptq1_unpack_block_half4(wrow + ulong(blk) * 7ul, dst4, q_id);
            } else {
                const uint z0 = q_id * 8u;
                for (uint j = 0u; j < 8u; ++j) {
                    dst4[z0 + j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_sg) {
                ptq1_mpp_tile lhs0(xs, ptq1_mpp_dims(64, 8), ptq1_mpp_strides{1, int(STRIDE)});
                ptq1_mpp_tile rhs0(wsm + sn_loc * STRIDE, ptq1_mpp_dims(64, 16), ptq1_mpp_strides{1, int(STRIDE)});
                product.run(lhs0, rhs0, acc);
                ptq1_mpp_tile lhs1(xs + 64u, ptq1_mpp_dims(64, 8), ptq1_mpp_strides{1, int(STRIDE)});
                ptq1_mpp_tile rhs1(wsm + sn_loc * STRIDE + 64u, ptq1_mpp_dims(64, 16), ptq1_mpp_strides{1, int(STRIDE)});
                product.run(lhs1, rhs1, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_sg) {
            acc.store(ptq1_mpp_tg_out(cs + sn_loc, ptq1_mpp_dims(16, 8), ptq1_mpp_strides{1, 64}));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint rm = tid >> 5;
            const uint rn = tid & 31u;
            if (rm < m_cur && r0 + rn < p.rows) {
                const float gv = cs[rm * 64u + rn];
                const float uv = cs[rm * 64u + 32u + rn];
                out[ulong(b0 + rm) * ulong(p.rows) + ulong(r0 + rn)] = gdn_silu(gv) * uv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Wide Metal 4 MPP PTQ1_0 GEMM for prefill (B = 9..=32, BM=32, BN=64, BK=128, 25.5 KiB SRAM, 256 threads).
// Zero-divergence simdgroup-split unpack (`q_id = sg >> 1`, `r_loc = (sg & 1)*32 + lane`).
// Grid: (ceil(rows / 64), 1, 1), Block: (256, 1, 1).
kernel void ptq1_0_gemm_mpp32(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Ptq1GemmBParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint STRIDE = 136u;
    threadgroup half xs[32 * STRIDE];
    threadgroup half wsm[64 * STRIDE];
    const uint n0 = tg * 64u;
    if (n0 >= p.rows || p.batch == 0u) return;
    const uint r_loc = (sg & 1u) * 32u + lane; // 0..63
    const uint q_id = sg >> 1;                 // 0..3 (zero divergence)
    const uint r = n0 + r_loc;
    const bool valid_r = r < p.rows;
    const ulong rb_u32 = ulong(p.row_bytes >> 2u);
    device const uint* wrow = reinterpret_cast<device const uint*>(w) + ulong(valid_r ? r : n0) * rb_u32;
    const uint m_sg = (sg >> 1) * 16u;
    const uint sn_loc = (sg & 1u) * 32u;
    const uint sn = n0 + sn_loc;
    mpp::tensor_ops::matmul2d<ptq1_mpp_shape32, execution_simdgroup> product;

    for (uint b0 = 0u; b0 < p.batch; b0 += 32u) {
        const uint m_cur = min(32u, p.batch - b0);
        const bool active_sg = (sg < 4u) && (m_sg < m_cur) && (sn < p.rows);
        auto acc = product.template get_destination_cooperative_tensor<ptq1_mpp_tile, ptq1_mpp_tile, float>();
        if (active_sg) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) { acc[i] = 0.0f; }
        }

        for (uint blk = 0u; blk < p.nb; ++blk) {
            const uint k0 = blk * 128u;
            for (uint i = tid; i < 1024u; i += 256u) {
                const uint m = i >> 5;
                const uint c4 = i & 31u;
                const uint kk = k0 + c4 * 4u;
                const float4 xv = (m < m_cur && kk < p.k)
                    ? *reinterpret_cast<device const float4*>(x + ulong(b0 + m) * ulong(p.k) + kk)
                    : float4(0.0f);
                *reinterpret_cast<threadgroup half4*>(xs + m * STRIDE + c4 * 4u) = half4(xv);
            }
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(wsm + r_loc * STRIDE);
            if (valid_r) {
                ptq1_unpack_block_half4(wrow + ulong(blk) * 7ul, dst4, q_id);
            } else {
                const uint z0 = q_id * 8u;
                for (uint j = 0u; j < 8u; ++j) {
                    dst4[z0 + j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_sg) {
                ptq1_mpp_tile lhs0(xs + m_sg * STRIDE, ptq1_mpp_dims(64, 16), ptq1_mpp_strides{1, int(STRIDE)});
                ptq1_mpp_tile rhs0(wsm + sn_loc * STRIDE, ptq1_mpp_dims(64, 32), ptq1_mpp_strides{1, int(STRIDE)});
                product.run(lhs0, rhs0, acc);
                ptq1_mpp_tile lhs1(xs + m_sg * STRIDE + 64u, ptq1_mpp_dims(64, 16), ptq1_mpp_strides{1, int(STRIDE)});
                ptq1_mpp_tile rhs1(wsm + sn_loc * STRIDE + 64u, ptq1_mpp_dims(64, 32), ptq1_mpp_strides{1, int(STRIDE)});
                product.run(lhs1, rhs1, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_sg) {
            ptq1_mpp_dev_out out_t(
                y + ulong(b0 + m_sg) * ulong(p.rows) + ulong(sn),
                ptq1_mpp_dims(int(min(32u, p.rows - sn)), int(min(16u, m_cur - m_sg))),
                ptq1_mpp_strides{1, int(p.rows)});
            acc.store(out_t);
        }
    }
}

// Wide Metal 4 MPP fused FFN Gate+Up+SwiGLU for prefill (BM=32, BN=32, 25.5 KiB SRAM, 256 threads).
// Grid: (ceil(rows / 32), 1, 1), Block: (256, 1, 1).
kernel void ptq1_0_gemm_swiglu_mpp32(
    device const uchar* w_gate [[buffer(0)]],
    device const uchar* w_up [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Ptq1GemmBParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint STRIDE = 136u;
    threadgroup half tgm[32 * STRIDE + 64 * STRIDE]; // 25.5 KiB
    threadgroup half* xs = tgm;
    threadgroup half* wsm = tgm + 32 * STRIDE;
    threadgroup float* cs = reinterpret_cast<threadgroup float*>(tgm);
    const uint r0 = tg * 32u;
    if (r0 >= p.rows || p.batch == 0u) return;
    const uint r_loc = (sg & 1u) * 32u + lane; // 0..31 = gate, 32..63 = up
    const uint q_id = sg >> 1;                 // 0..3
    const bool is_up = r_loc >= 32u;
    const uint r = r0 + (is_up ? (r_loc - 32u) : r_loc);
    const bool valid_r = r < p.rows;
    const ulong rb_u32 = ulong(p.row_bytes >> 2u);
    device const uchar* wsrc = is_up ? w_up : w_gate;
    device const uint* wrow = reinterpret_cast<device const uint*>(wsrc) + ulong(valid_r ? r : r0) * rb_u32;
    const uint m_sg = (sg >> 1) * 16u;
    const uint sn_loc = (sg & 1u) * 32u;
    mpp::tensor_ops::matmul2d<ptq1_mpp_shape32, execution_simdgroup> product;

    for (uint b0 = 0u; b0 < p.batch; b0 += 32u) {
        const uint m_cur = min(32u, p.batch - b0);
        const bool active_sg = (sg < 4u) && (m_sg < m_cur);
        auto acc = product.template get_destination_cooperative_tensor<ptq1_mpp_tile, ptq1_mpp_tile, float>();
        if (active_sg) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) { acc[i] = 0.0f; }
        }

        for (uint blk = 0u; blk < p.nb; ++blk) {
            const uint k0 = blk * 128u;
            for (uint i = tid; i < 1024u; i += 256u) {
                const uint m = i >> 5;
                const uint c4 = i & 31u;
                const uint kk = k0 + c4 * 4u;
                const float4 xv = (m < m_cur && kk < p.k)
                    ? *reinterpret_cast<device const float4*>(x + ulong(b0 + m) * ulong(p.k) + kk)
                    : float4(0.0f);
                *reinterpret_cast<threadgroup half4*>(xs + m * STRIDE + c4 * 4u) = half4(xv);
            }
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(wsm + r_loc * STRIDE);
            if (valid_r) {
                ptq1_unpack_block_half4(wrow + ulong(blk) * 7ul, dst4, q_id);
            } else {
                const uint z0 = q_id * 8u;
                for (uint j = 0u; j < 8u; ++j) {
                    dst4[z0 + j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_sg) {
                ptq1_mpp_tile lhs0(xs + m_sg * STRIDE, ptq1_mpp_dims(64, 16), ptq1_mpp_strides{1, int(STRIDE)});
                ptq1_mpp_tile rhs0(wsm + sn_loc * STRIDE, ptq1_mpp_dims(64, 32), ptq1_mpp_strides{1, int(STRIDE)});
                product.run(lhs0, rhs0, acc);
                ptq1_mpp_tile lhs1(xs + m_sg * STRIDE + 64u, ptq1_mpp_dims(64, 16), ptq1_mpp_strides{1, int(STRIDE)});
                ptq1_mpp_tile rhs1(wsm + sn_loc * STRIDE + 64u, ptq1_mpp_dims(64, 32), ptq1_mpp_strides{1, int(STRIDE)});
                product.run(lhs1, rhs1, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_sg) {
            acc.store(ptq1_mpp_tg_out(cs + m_sg * 64u + sn_loc, ptq1_mpp_dims(32, 16), ptq1_mpp_strides{1, 64}));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < m_cur * 32u; i += 256u) {
            const uint rm = i >> 5;
            const uint rn = i & 31u;
            if (r0 + rn < p.rows) {
                const float gv = cs[rm * 64u + rn];
                const float uv = cs[rm * 64u + 32u + rn];
                out[ulong(b0 + rm) * ulong(p.rows) + ulong(r0 + rn)] = gdn_silu(gv) * uv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Metal 4 MPP Q4_0 GEMM for blk.64 MTP batched KV refresh (BM=8, BN=64, BK=64, 9 KiB SRAM).
// Grid: (ceil(rows / 64), 1, 1), Block: (128, 1, 1).
kernel void q4_0_gemm_mpp8(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Q4GemmBParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half xs[8 * 64];
    threadgroup half wsm[64 * 64];
    const uint n0 = tg * 64u;
    if (n0 >= p.rows || p.batch == 0u) return;
    const uint r_loc = tid >> 1;
    const uint half_k = tid & 1u;
    const uint r = n0 + r_loc;
    const bool valid_r = r < p.rows;
    device const uchar* wrow = w + ulong(valid_r ? r : n0) * ulong(p.row_bytes);
    const uint sn = n0 + sg * 16u;
    mpp::tensor_ops::matmul2d<ptq1_mpp_shape8, execution_simdgroup> product;

    for (uint b0 = 0u; b0 < p.batch; b0 += 8u) {
        const uint m_cur = min(8u, p.batch - b0);
        auto acc = product.template get_destination_cooperative_tensor<ptq1_mpp_tile, ptq1_mpp_tile, float>();
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) { acc[i] = 0.0f; }

        for (uint blk0 = 0u; blk0 < p.nb; blk0 += 2u) {
            const uint k0 = blk0 * 32u;
            {
                const uint xm = tid >> 4;
                const uint xc4 = tid & 15u;
                const uint kk = k0 + xc4 * 4u;
                const float4 xv = (xm < m_cur && kk < p.k)
                    ? *reinterpret_cast<device const float4*>(x + ulong(b0 + xm) * ulong(p.k) + kk)
                    : float4(0.0f);
                *reinterpret_cast<threadgroup half4*>(xs + xm * 64u + xc4 * 4u) = half4(xv);
            }
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(wsm + r_loc * 64u + half_k * 32u);
            const uint blk = blk0 + half_k;
            if (valid_r && blk < p.nb) {
                q4_unpack_block_half(wrow + ulong(blk) * 18ul, dst4);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    dst4[j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                ptq1_mpp_tile lhs(xs, ptq1_mpp_dims(64, 8), ptq1_mpp_strides{1, 64});
                ptq1_mpp_tile rhs(wsm + (sg * 16u) * 64u, ptq1_mpp_dims(64, 16), ptq1_mpp_strides{1, 64});
                product.run(lhs, rhs, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sn < p.rows) {
            ptq1_mpp_dev_out out_t(
                y + ulong(b0) * ulong(p.rows) + ulong(sn),
                ptq1_mpp_dims(int(min(16u, p.rows - sn)), int(m_cur)),
                ptq1_mpp_strides{1, int(p.rows)});
            acc.store(out_t);
        }
    }
}

constexpr constant auto bonsai_gqa_dot_shape = mpp::tensor_ops::matmul2d_descriptor(
    16, 16, 128, false, true, false);
constexpr constant auto bonsai_gqa_val_shape = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 16, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

// Overflow-safe Q4_0 -> half unpack scaled by 1/8 (`0.125h`):
// since `(q - 8) * 0.125` lies in `[-1.0, 0.875]`, multiplying by any finite half
// block scale `d` is guaranteed finite (eliminating `0 * inf = NaN` contamination on
// causally masked rows for values up to `8 * 65504 = 524032`). The exact power-of-two
// factor of 8 is restored in FP32 inside softmax (for K) and the epilogue (for V).
inline void q4_unpack_block_half_div8(
    device const uchar* blk,
    threadgroup half4* dst4)
{
    device const ushort* b16 = reinterpret_cast<device const ushort*>(blk);
    const half d = as_type<half>(b16[0]);
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const uchar2 u0 = as_type<uchar2>(b16[1u + 2u * g]);
        const uchar2 u1 = as_type<uchar2>(b16[2u + 2u * g]);
        const uchar4 q = uchar4(u0.x, u0.y, u1.x, u1.y);
        dst4[g] = (half4(short4(q & uchar(0x0Fu)) - short4(8)) * half(0.125h)) * d;
        dst4[4u + g] = (half4(short4(q >> 4u) - short4(8)) * half(0.125h)) * d;
    }
}

// Metal 4 Dual Neural Accelerator causal Q4_0 Flash-SDPA for B = 2..=32 (head_dim == 256).
// 128 threads (4 SGs) per threadgroup own 1 KV head `hkv` and up to TQ=32 `(bi, h_in_group)`
// queries split 2x2 across `q_sg = sg >> 1` (rows 0..16, 16..32) and `half_id = sg & 1`
// (dims 0..128, 128..256). Each BK=16 Q4_0 tile (128 blocks = 1 block/thread) unpacks into
// overflow-safe 1/8-scaled FP16 threadgroup SRAM (29.4 KiB total, 8-byte aligned) and
// executes Q.K^T and P.V on the M5/M6 matrix units with FP32 online softmax and FP32
// cooperative output accumulators.
// Grid: (n_kv_heads, ceil(batch * group / 32), n_splits), Block: (128, 1, 1).
kernel void bonsai_gqa_q4_mpp_b(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* part_m [[buffer(3)]],
    device float* part_l [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    constant GqaSplitBParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint hkv = tgid.x;
    const uint q_tile = tgid.y;
    const uint split = tgid.z;
    if (p.n_kv_heads == 0u || p.n_splits == 0u || p.batch == 0u || p.head_dim != 256u) return;
    if (ulong(p.pos0) + ulong(p.batch) > ulong(p.max_seq)) return;
    const uint group = p.n_heads / p.n_kv_heads;
    if (group == 0u || p.n_heads != group * p.n_kv_heads) return;
    const uint npairs = p.batch * group;
    const uint c_base = q_tile * 32u;
    if (hkv >= p.n_kv_heads || split >= p.n_splits || c_base >= npairs) return;

    // 8-byte aligned 16 KiB slab: holds qs[32 * 256] (half4) during loop,
    // then reused as out_sm[4 * 16 * 64] (float) in the epilogue.
    alignas(8) threadgroup uint qs_raw[4096];
    alignas(8) threadgroup half kv[16 * 256];
    threadgroup float scores_h0[32 * 16];
    threadgroup float scores_h1[32 * 16];
    threadgroup half probs[32 * 16];
    threadgroup float pk[32];
    threadgroup float dn[32];
    threadgroup float pr[32];

    threadgroup half* qs = reinterpret_cast<threadgroup half*>(qs_raw);
    threadgroup half4* qs4 = reinterpret_cast<threadgroup half4*>(qs_raw);
    threadgroup half4* kv4 = reinterpret_cast<threadgroup half4*>(kv);

    if (tid < 32u) {
        pk[tid] = -INFINITY;
        dn[tid] = 0.0f;
        pr[tid] = 1.0f;
    }

    const uint max_seq_b = p.pos0 + p.batch;
    const uint t_start = uint((ulong(max_seq_b) * ulong(split)) / ulong(p.n_splits));
    const uint t_end = uint((ulong(max_seq_b) * ulong(split + 1u)) / ulong(p.n_splits));
    const uint c_last = min(npairs - 1u, c_base + 31u);
    const uint tg_max_rpos = p.pos0 + (c_last / group);
    const uint t_end_eff = min(t_end, tg_max_rpos + 1u);

    const uint q_sg = sg >> 1;
    const uint half_id = sg & 1u;
    const uint base_r = q_sg * 16u;
    const bool active_sg = (c_base + base_r) < npairs;

    mpp::tensor_ops::matmul2d<bonsai_gqa_dot_shape, execution_simdgroup> dot_op;
    mpp::tensor_ops::matmul2d<bonsai_gqa_val_shape, execution_simdgroup> val_op;

    auto acc0 = val_op.template get_destination_cooperative_tensor<ptq1_mpp_tile, ptq1_mpp_tile, float>();
    auto acc1 = val_op.template get_destination_cooperative_tensor<ptq1_mpp_tile, ptq1_mpp_tile, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    if (t_start < t_end_eff) {
        // Pre-scale Q by p.scale (1/16) and clamp to finite half range so dot products
        // stay overflow-free even on large queries; K is unpacked at 1/8 so softmax
        // restores the exact factor of 8.0f in FP32.
        for (uint i = tid; i < 2048u; i += 128u) {
            const uint r = i >> 6;
            const uint d4 = i & 63u;
            const uint c = c_base + r;
            half4 qh = half4(0.0h);
            if (c < npairs) {
                const uint bi = c / group;
                const uint h = hkv * group + (c % group);
                const float4 qf = *reinterpret_cast<device const float4*>(
                    q + (ulong(bi) * ulong(p.n_heads) + ulong(h)) * 256ul + d4 * 4u);
                qh = half4(metal::clamp(qf * p.scale, -65504.0f, 65504.0f));
            }
            qs4[i] = qh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ptq1_mpp_tile q_t(
            qs + base_r * 256u + half_id * 128u,
            ptq1_mpp_dims(128, 16),
            ptq1_mpp_strides{1, 256});
        ptq1_mpp_tile k_t(
            kv + half_id * 128u,
            ptq1_mpp_dims(128, 16),
            ptq1_mpp_strides{1, 256});
        ptq1_mpp_tg_out sc_t(
            (half_id == 0u ? scores_h0 : scores_h1) + base_r * 16u,
            ptq1_mpp_dims(16, 16),
            ptq1_mpp_strides{1, 16});
        ptq1_mpp_tile pr_t(
            probs + base_r * 16u,
            ptq1_mpp_dims(16, 16),
            ptq1_mpp_strides{1, 16});
        ptq1_mpp_tile v0_t(
            kv + half_id * 128u,
            ptq1_mpp_dims(64, 16),
            ptq1_mpp_strides{1, 256});
        ptq1_mpp_tile v1_t(
            kv + half_id * 128u + 64u,
            ptq1_mpp_dims(64, 16),
            ptq1_mpp_strides{1, 256});

        const uint tok_i = tid >> 3;  // 0..15
        const uint blk_i = tid & 7u;  // 0..7
        const ulong kv_head_base = ulong(hkv) * ulong(p.max_seq) * 144ul;
        threadgroup half4* kv_dst4 = kv4 + tok_i * 64u + blk_i * 8u;
        const uint row_in_sg = lane >> 4; // 0 or 1
        const uint col = lane & 15u;      // 0..15

        for (uint k0 = t_start; k0 < t_end_eff; k0 += 16u) {
            const uint pp_blk = k0 + tok_i;
            if (pp_blk < t_end_eff) {
                q4_unpack_block_half_div8(
                    k_cache + kv_head_base + ulong(pp_blk) * 144ul + ulong(blk_i) * 18ul,
                    kv_dst4);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) { kv_dst4[j] = half4(0.0h); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_sg) {
                dot_op.run(q_t, k_t, sc_t);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Unpack V tile (1/8-scaled, guaranteed finite) into kv while computing FP32 softmax.
            if (pp_blk < t_end_eff) {
                q4_unpack_block_half_div8(
                    v_cache + kv_head_base + ulong(pp_blk) * 144ul + ulong(blk_i) * 18ul,
                    kv_dst4);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) { kv_dst4[j] = half4(0.0h); }
            }

            const uint pp_col = k0 + col;
            for (uint step = 0u; step < 4u; ++step) {
                const uint r = sg * 8u + step * 2u + row_in_sg;
                const uint c = c_base + r;
                const bool valid_r = c < npairs;
                const uint bi = valid_r ? (c / group) : 0u;
                const uint rpos = p.pos0 + bi;
                const float v = (valid_r && pp_col <= rpos && pp_col < t_end_eff)
                    ? (8.0f * (scores_h0[r * 16u + col] + scores_h1[r * 16u + col]))
                    : -INFINITY;
                // Uniform 16-lane butterfly reductions across both rows in the simdgroup.
                float rm = v;
                rm = metal::max(rm, simd_shuffle_xor(rm, 8u));
                rm = metal::max(rm, simd_shuffle_xor(rm, 4u));
                rm = metal::max(rm, simd_shuffle_xor(rm, 2u));
                rm = metal::max(rm, simd_shuffle_xor(rm, 1u));
                const float pk_old = pk[r];
                const float pk_new = valid_r ? metal::max(pk_old, rm) : -INFINITY;
                const float prev = (!valid_r || pk_old == -INFINITY || pk_new == -INFINITY)
                    ? 1.0f
                    : metal::exp(pk_old - pk_new);
                const float wv = (!valid_r || v == -INFINITY) ? 0.0f : metal::exp(v - pk_new);
                const half wh = half(wv);
                probs[r * 16u + col] = wh;
                float ds = float(wh);
                ds += simd_shuffle_xor(ds, 8u);
                ds += simd_shuffle_xor(ds, 4u);
                ds += simd_shuffle_xor(ds, 2u);
                ds += simd_shuffle_xor(ds, 1u);
                if (col == 0u) {
                    if (valid_r) {
                        dn[r] = dn[r] * prev + ds;
                        pk[r] = pk_new;
                    }
                    pr[r] = prev;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_sg) {
                const float my_pr = (lane < 16u) ? pr[base_r + lane] : 1.0f;
                if (simd_any(my_pr != 1.0f)) {
                    #pragma unroll
                    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                        if (acc0.is_valid_element(i)) {
                            const auto ids = acc0.get_multidimensional_index(i);
                            const float pf = pr[base_r + ids[1]];
                            acc0[i] *= pf;
                            acc1[i] *= pf;
                        }
                    }
                }
                val_op.run(pr_t, v0_t, acc0);
                val_op.run(pr_t, v1_t, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active_sg) return;

    const uint nlive = min(16u, npairs - (c_base + base_r));
    threadgroup float* out_sm = reinterpret_cast<threadgroup float*>(qs_raw) + sg * 1024u;
    ptq1_mpp_tg_out out_t(out_sm, ptq1_mpp_dims(64, 16), ptq1_mpp_strides{1, 64});
    for (uint ch = 0u; ch < 2u; ++ch) {
        if (ch == 0u) { acc0.store(out_t); } else { acc1.store(out_t); }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint d_off = half_id * 128u + ch * 64u;
        for (uint r = 0u; r < nlive; ++r) {
            const uint c = c_base + base_r + r;
            const uint bi = c / group;
            const uint h = hkv * group + (c % group);
            const uint part_idx = (bi * p.n_heads + h) * p.n_splits + split;
            const ulong o_base = ulong(part_idx) * 256ul + d_off;
            // Restore the exact 8.0f factor from `q4_unpack_block_half_div8`.
            part_o[o_base + lane] = out_sm[r * 64u + lane] * 8.0f;
            part_o[o_base + 32u + lane] = out_sm[r * 64u + 32u + lane] * 8.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (half_id == 0u && lane < nlive) {
        const uint c = c_base + base_r + lane;
        const uint bi = c / group;
        const uint h = hkv * group + (c % group);
        const uint part_idx = (bi * p.n_heads + h) * p.n_splits + split;
        part_m[part_idx] = pk[base_r + lane];
        part_l[part_idx] = dn[base_r + lane];
    }
}

// Zero-divergence half-block TQ1_0 unpacker: 4 threads (q_id in 0..3) each unpack 32 halfs
// of either the first half (0..128) or second half (128..256) of a 54-byte TQ1_0 block.
// Scaling trits {-1, 0, +1} by FP16 `d` in half is bit-exact with zero precision loss.
inline void tq1_unpack_half_blk(
    device const uchar* blk,
    threadgroup half* dst,
    uint q_id,
    uint half_blk)
{
    const ushort d_bits = ushort(blk[52]) | (ushort(blk[53]) << 8u);
    const half d = as_type<half>(d_bits);
    if (half_blk == 0u) {
        const uint m0 = q_id * 8u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            uint bv = uint(blk[m0 + j]);
            uint t;
            t = bv * 3u; dst[      m0 + j] = half(int(t >> 8u) - 1) * d; bv = t & 255u;
            t = bv * 3u; dst[32u + m0 + j] = half(int(t >> 8u) - 1) * d; bv = t & 255u;
            t = bv * 3u; dst[64u + m0 + j] = half(int(t >> 8u) - 1) * d; bv = t & 255u;
            t = bv * 3u; dst[96u + m0 + j] = half(int(t >> 8u) - 1) * d;
        }
    } else {
        // 128..160: trit 4 of qs[0..32] (8 halfs per thread)
        const uint m0 = q_id * 8u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint bv = (uint(blk[m0 + j]) * 81u) & 255u;
            const uint t = (bv * 3u) >> 8u;
            dst[m0 + j] = half(int(t) - 1) * d;
        }
        // 160..240: trits 0..4 of qs[32..48] (20 halfs per thread)
        const uint m1 = q_id * 4u;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint bv = uint(blk[32u + m1 + j]);
            uint t;
            t = bv * 3u; dst[32u + m1 + j] = half(int(t >> 8u) - 1) * d; bv = t & 255u;
            t = bv * 3u; dst[48u + m1 + j] = half(int(t >> 8u) - 1) * d; bv = t & 255u;
            t = bv * 3u; dst[64u + m1 + j] = half(int(t >> 8u) - 1) * d; bv = t & 255u;
            t = bv * 3u; dst[80u + m1 + j] = half(int(t >> 8u) - 1) * d; bv = t & 255u;
            t = bv * 3u; dst[96u + m1 + j] = half(int(t >> 8u) - 1) * d;
        }
        // 240..256: trits 0..3 of qh[0..4] (4 halfs per thread)
        uint bv = uint(blk[48u + q_id]);
        uint t;
        t = bv * 3u; dst[112u + q_id] = half(int(t >> 8u) - 1) * d; bv = t & 255u;
        t = bv * 3u; dst[116u + q_id] = half(int(t >> 8u) - 1) * d; bv = t & 255u;
        t = bv * 3u; dst[120u + q_id] = half(int(t >> 8u) - 1) * d; bv = t & 255u;
        t = bv * 3u; dst[124u + q_id] = half(int(t >> 8u) - 1) * d;
    }
}

// Wide Metal 4 MPP TQ1_0 GEMM for prefill (BM=32, BN=64, BK=128 half-block tiles, 25.5 KiB SRAM).
// Zero host repacking, zero extra VRAM, bit-exact FP16 d scaling on Apple M5/M6 Neural Accelerators.
// Grid: (ceil(rows / 64), 1, 1), Block: (256, 1, 1).
kernel void tq1_0_gemm_mpp32(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Ptq1GemmBParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint STRIDE = 136u;
    threadgroup half xs[32 * STRIDE];
    threadgroup half wsm[64 * STRIDE];
    const uint n0 = tg * 64u;
    if (n0 >= p.rows || p.batch == 0u) return;
    const uint r_loc = (sg & 1u) * 32u + lane; // 0..63
    const uint q_id = sg >> 1;                 // 0..3 (zero divergence)
    const uint r = n0 + r_loc;
    const bool valid_r = r < p.rows;
    device const uchar* wrow = w + ulong(valid_r ? r : n0) * ulong(p.row_bytes);
    const uint m_sg = (sg >> 1) * 16u;
    const uint sn_loc = (sg & 1u) * 32u;
    const uint sn = n0 + sn_loc;
    mpp::tensor_ops::matmul2d<ptq1_mpp_shape32, execution_simdgroup> product;

    for (uint b0 = 0u; b0 < p.batch; b0 += 32u) {
        const uint m_cur = min(32u, p.batch - b0);
        const bool active_sg = (sg < 4u) && (m_sg < m_cur) && (sn < p.rows);
        auto acc = product.template get_destination_cooperative_tensor<ptq1_mpp_tile, ptq1_mpp_tile, float>();
        if (active_sg) {
            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) { acc[i] = 0.0f; }
        }

        for (uint blk = 0u; blk < p.nb; ++blk) {
            device const uchar* blk_ptr = wrow + ulong(blk) * 54ul;
            for (uint hb = 0u; hb < 2u; ++hb) {
                const uint k0 = blk * 256u + hb * 128u;
                for (uint i = tid; i < 1024u; i += 256u) {
                    const uint m = i >> 5;
                    const uint c4 = i & 31u;
                    const uint kk = k0 + c4 * 4u;
                    const float4 xv = (m < m_cur && kk < p.k)
                        ? *reinterpret_cast<device const float4*>(x + ulong(b0 + m) * ulong(p.k) + ulong(kk))
                        : float4(0.0f);
                    *reinterpret_cast<threadgroup half4*>(xs + m * STRIDE + c4 * 4u) =
                        half4(clamp(xv, float4(-65504.0f), float4(65504.0f)));
                }
                threadgroup half* dst = wsm + r_loc * STRIDE;
                if (valid_r) {
                    tq1_unpack_half_blk(blk_ptr, dst, q_id, hb);
                } else {
                    const uint z0 = q_id * 32u;
                    #pragma unroll
                    for (uint j = 0u; j < 32u; ++j) {
                        dst[z0 + j] = half(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (active_sg) {
                    ptq1_mpp_tile lhs0(xs + m_sg * STRIDE, ptq1_mpp_dims(64, 16), ptq1_mpp_strides{1, int(STRIDE)});
                    ptq1_mpp_tile rhs0(wsm + sn_loc * STRIDE, ptq1_mpp_dims(64, 32), ptq1_mpp_strides{1, int(STRIDE)});
                    product.run(lhs0, rhs0, acc);
                    ptq1_mpp_tile lhs1(xs + m_sg * STRIDE + 64u, ptq1_mpp_dims(64, 16), ptq1_mpp_strides{1, int(STRIDE)});
                    ptq1_mpp_tile rhs1(wsm + sn_loc * STRIDE + 64u, ptq1_mpp_dims(64, 32), ptq1_mpp_strides{1, int(STRIDE)});
                    product.run(lhs1, rhs1, acc);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (active_sg) {
            ptq1_mpp_dev_out out_t(
                y + ulong(b0 + m_sg) * ulong(p.rows) + ulong(sn),
                ptq1_mpp_dims(int(min(32u, p.rows - sn)), int(min(16u, m_cur - m_sg))),
                ptq1_mpp_strides{1, int(p.rows)});
            acc.store(out_t);
        }
    }
}
";

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "unit tests")]

    use super::*;

    #[test]
    fn msl_declares_every_expected_entry_without_fast_math_or_unbounded_loops() {
        fn extract(src: &str) -> Vec<&str> {
            src.lines()
                .filter_map(|line| {
                    line.trim()
                        .strip_prefix("kernel void ")
                        .and_then(|rest| rest.split('(').next())
                        .map(str::trim)
                })
                .collect()
        }
        assert_eq!(extract(SOURCE), ENTRIES);
        assert_eq!(extract(MPP_SOURCE), MPP_ENTRIES);
        for src in [SOURCE, MPP_SOURCE] {
            assert!(!src.contains("fast::"));
            assert!(!src.contains("while (true)"));
            assert!(!src.contains("for (;;)"));
        }
    }
}
