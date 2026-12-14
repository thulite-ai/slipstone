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
kernel void q4_0_gemv(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Q4GemvParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg * 4u + sg;
    if (row >= p.rows) return;
    device const uchar* wrow = w + ulong(row) * ulong(p.row_bytes);
    float acc = 0.0f;
    for (uint b = lane; b < p.nb; b += 32u) {
        device const uchar* blk = wrow + ulong(b) * 18ul;
        device const float* xb = x + ulong(b) * 32ul;
        const ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
        const float d = float(as_type<half>(d_bits));
        float bsum = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            const uchar bv = blk[2u + j];
            const float lo = float(int(bv & 0x0Fu) - 8);
            const float hi = float(int(bv >> 4u) - 8);
            bsum += lo * xb[j] + hi * xb[16u + j];
        }
        acc += bsum * d;
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[row] = acc;
    }
}

kernel void fwht_1024_hadamard(
    device const float* x [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant FwhtParams& p [[buffer(3)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint base = blk * 1024u;
    if (base + 1024u > p.n || tid >= 256u) return;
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
        float v = x[src];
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
        out[g] = v;
    }
}

kernel void bonsai_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.rows || p.dim == 0u) return;
    const uint base = row * p.dim;
    float sq = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) {
        const float v = x[base + i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    const float inv = 1.0f / metal::sqrt(sq / float(p.dim) + p.eps);
    for (uint i = lane; i < p.dim; i += 32u) {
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
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (h >= p.nv) return;
    threadgroup float sm_a[8];
    threadgroup float sm_b[8];
    const ulong row_off = ulong(h) * ulong(p.hidden);
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (uint i = tid; i < p.hidden; i += 256u) {
        const float xv = norm_x[i];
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
        decay_out[h] = metal::exp(ssm_a[h] * sp);
        beta_out[h] = 1.0f / (1.0f + metal::exp(metal::clamp(-beta_raw, -88.0f, 88.0f)));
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
    const uint t_start = (p.seq_len * split) / p.n_splits;
    const uint t_end = (p.seq_len * (split + 1u)) / p.n_splits;
    if (t_start >= t_end) {
        if (tid == 0u) {
            part_m[part_idx] = -INFINITY;
            part_l[part_idx] = 0.0f;
        }
        part_o[ulong(part_idx) * 256ul + tid] = 0.0f;
        return;
    }

    threadgroup float sm_dot[8];
    const uint hkv = h / (p.n_heads / p.n_kv_heads);
    const float q_val = q[h * 256u + tid] * p.scale;
    const uint nib_byte = 2u + (lane & 15u);
    const uint nib_shift = (lane >= 16u) ? 4u : 0u;
    const ulong kv_head_base = ulong(hkv) * ulong(p.max_seq) * 144ul + ulong(sg) * 18ul;

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        const ulong blk_off = kv_head_base + ulong(t) * 144ul;
        device const uchar* kb = k_cache + blk_off;
        const ushort dk_bits = ushort(kb[0]) | (ushort(kb[1]) << 8u);
        const float dk = float(as_type<half>(dk_bits));
        const float kv = (float((kb[nib_byte] >> nib_shift) & 15u) - 8.0f) * dk;
        float dot_sg = simd_sum(q_val * kv);
        if (lane == 0u) {
            sm_dot[sg] = dot_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            score += sm_dot[i];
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

// Deterministic two-stage argmax over logits (ties break to lowest index).
// Stage 1 Grid: (256, 1, 1), Block: (256, 1, 1).
kernel void bonsai_argmax_stage1(
    device const float* logits [[buffer(0)]],
    device float* out_val [[buffer(1)]],
    device uint* out_idx [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint blk [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint n_blks [[threadgroups_per_grid]])
{
    threadgroup float sm_v[256];
    threadgroup uint sm_i[256];
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    const uint stride = n_blks * 256u;
    for (uint idx = blk * 256u + tid; idx < p.n; idx += stride) {
        const float v = logits[idx];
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
        out_val[blk] = sm_v[0];
        out_idx[blk] = sm_i[0];
    }
}

// Stage 2 Grid: (1, 1, 1), Block: (256, 1, 1).
kernel void bonsai_argmax_stage2(
    device const float* in_val [[buffer(0)]],
    device const uint* in_idx [[buffer(1)]],
    device uint* out_id [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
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
        out_id[0] = sm_i[0];
    }
}

// MTP [RMSNorm(embd, enorm), RMSNorm(h_prev, hnorm)] concat into [2 * hidden].
// Grid: (2, 1, 1), Block: (32, 1, 1).
kernel void bonsai_mtp_concat_norm(
    device const float* embd [[buffer(0)]],
    device const float* h_prev [[buffer(1)]],
    device const float* enorm [[buffer(2)]],
    device const float* hnorm [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant MtpConcatNormParams& p [[buffer(5)]],
    uint half_idx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (half_idx >= 2u || p.hidden == 0u) return;
    device const float* src = (half_idx == 0u) ? embd : h_prev;
    device const float* nw = (half_idx == 0u) ? enorm : hnorm;
    device float* dst = out + half_idx * p.hidden;
    float sq = 0.0f;
    for (uint i = lane; i < p.hidden; i += 32u) {
        const float v = src[i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    const float inv = 1.0f / metal::sqrt(sq / float(p.hidden) + p.eps);
    for (uint i = lane; i < p.hidden; i += 32u) {
        dst[i] = src[i] * inv * nw[i];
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
