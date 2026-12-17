//! Direct Metal Shading Language (MSL 3.2 / 4.0) kernels for the pure-Rust
//! **Nanbeige4.3-3B / Thulite 3B** parameter-free looped Transformer and
//! **`DFlash2`** block-diffusion speculative drafter on Apple Silicon.
//!
//! Includes dedicated zero-bloat FP32 `B=1` GEMV kernels for single-token
//! bandwidth saturation, pure-FP32 `simdgroup_float8x8` matrix-unit tiled GEMM
//! kernels (`B >= 2`) for prefill and `DFlash2` verification, 1-pass Top-16
//! candidate extraction, and batched GPU Argmax.
//!
//! Zero Xcode, zero external crates, compiled with fast-math disabled, zero
//! unbounded loops, every buffer access bounds-checked.
#![forbid(unsafe_code)]
#![allow(
    clippy::doc_markdown,
    reason = "MSL kernel names and GPU acronyms in module docs"
)]

/// Declared Metal kernel entry points in [`SOURCE`].
pub const ENTRIES: &[&str] = &[
    // Quantized token embeddings (batch = 1..8)
    "nb_embed_q4k_f32",
    "nb_embed_q5k_f32",
    "nb_embed_q6k_f32",
    "nb_embed_q8_0_f32",
    "nb_embed_f16_f32",
    "nb_embed_bf16_f32",
    // Dedicated B=1 FP32 quantized GEMV (4 simdgroups / TG, minimal registers)
    "nb_q4k_gemv_f32",
    "nb_q5k_gemv_f32",
    "nb_q6k_gemv_f32",
    "nb_q8_0_gemv_f32",
    "nb_f16_gemv_f32",
    "nb_bf16_gemv_f32",
    // Batched pure-FP32 simdgroup_float8x8 matrix-unit tiled GEMM (B >= 2)
    "nb_q4k_gemm_sgh",
    "nb_q5k_gemm_sgh",
    "nb_q6k_gemm_sgh",
    "nb_q8_0_gemm_sgh",
    "nb_f16_gemm_f32",
    "nb_bf16_gemm_f32",
    // Core elementwise & norm ops
    "nb_rmsnorm_f32",
    "nb_add_rmsnorm_f32",
    "nb_add_f32",
    "nb_swiglu_f32",
    // RoPE + FP16 KV cache write (NORM for Nanbeige target, NEOX + Q/K norm for DFlash2)
    "nb_rope_kv_norm_f32",
    "nb_head_norm_rope_neox_kv_f32",
    // Split-K GQA FlashAttention (causal & bidirectional)
    "nb_gqa_attn_splitk_f32",
    "nb_gqa_attn_combine_f32",
    // Tap copy, row-slice copy, DFlash2 dynamic conv, batched finite Argmax & 1-pass TopK-16
    "nb_copy_tap_f32",
    "nb_copy_rows_f32",
    "nb_dflash2_conv_f32",
    "nb_argmax_stage1_f32",
    "nb_argmax_stage2_f32",
    "nb_topk16_stage1_f32",
    "nb_topk16_stage2_f32",
    // Hot-swap LoRA (SLIPSTONE-LORA-SEAM)
    "nb_lora_project_a_f32",
    "nb_lora_project_b_add_f32",
    // Optional Q8_0 KV cache (34 B / 32 elems) RoPE store & Split-K GQA attention
    "nb_rope_kv_norm_q8_0_f32",
    "nb_gqa_attn_splitk_q8_0_f32",
];

/// Metal Shading Language source for all 33 Nanbeige + DFlash2 compute kernels.
pub const SOURCE: &str = r"#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ---------------------------------------------------------------------------
// Parameter structs (all 4-byte aligned little-endian POD)
// ---------------------------------------------------------------------------

struct NbEmbedParams {
    uint cols;
    uint vocab;
    uint batch;
};

struct NbGemmParams {
    uint rows;
    uint cols;
    uint batch;
};

struct NbNormParams {
    uint dim;
    uint batch;
    float eps;
};

struct NbElemParams {
    uint n;
};

struct NbSwigluParams {
    uint ffn;
    uint batch;
};

struct NbRopeKvParams {
    uint batch;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint layer_idx;
    uint ctx_cap;
    uint pos0;
};

struct NbHeadNormRopeKvParams {
    uint batch;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint layer_idx;
    uint ctx_cap;
    uint pos0;
    float eps;
    uint has_q;
};

struct NbGqaSplitParams {
    uint batch;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint layer_idx;
    uint ctx_cap;
    uint pos0;
    uint n_splits;
    uint causal;
    uint total_kv_len;
};

struct NbGqaCombineParams {
    uint batch;
    uint n_heads;
    uint head_dim;
    uint n_splits;
};

struct NbCopyTapParams {
    uint hidden;
    uint batch;
    uint n_taps;
    uint tap_idx;
};

struct NbCopyRowsParams {
    uint cols;
    uint src_row0;
    uint num_rows;
};

struct NbDflashConvParams {
    uint rows;
    uint hidden;
    uint block_size;
    uint groups;
    uint side;
};

struct NbArgmaxParams {
    uint n;
    uint num_blocks;
    uint batch;
};

struct NbTopk16Params {
    uint vocab;
    uint num_slots;
    uint num_blocks;
};

// ---------------------------------------------------------------------------
// Helper decoders (2-byte-aligned f16/bf16 loads & GGML K-quant scales)
// ---------------------------------------------------------------------------

inline float nb_load_f16_le(device const uchar* p) {
    // All GGML block sizes (144, 176, 210, 34, 2) are even -> 2-byte aligned.
    return float(*reinterpret_cast<device const half*>(p));
}

inline float nb_load_bf16_le(device const uchar* p) {
    uint bits = uint(*reinterpret_cast<device const ushort*>(p)) << 16;
    return as_type<float>(bits);
}

inline void nb_get_scale_min_k4(uint j, device const uchar* sc, thread uint& d, thread uint& m) {
    if (j < 4u) {
        d = uint(sc[j] & 63u);
        m = uint(sc[j + 4u] & 63u);
    } else {
        d = uint(sc[j + 4u] & 0x0Fu) | (uint(sc[j - 4u] >> 6) << 4);
        m = uint(sc[j + 4u] >> 4) | (uint(sc[j] >> 6) << 4);
    }
}

// ---------------------------------------------------------------------------
// Quantized Embedding Lookups (Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16)
// Grid: [ceil(cols / 256), batch, 1], Block: [256, 1, 1]
// ---------------------------------------------------------------------------

kernel void nb_embed_q4k_f32(
    device const uchar* table [[buffer(0)]],
    device const uint* toks [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant NbEmbedParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint bi = gid.y;
    if (col >= p.cols || bi >= p.batch) {
        return;
    }
    uint tok = toks[bi];
    if (tok >= p.vocab) {
        out[ulong(bi) * ulong(p.cols) + ulong(col)] = 0.0f;
        return;
    }
    uint nb = p.cols / 256u;
    uint blk = col / 256u;
    uint off = col % 256u;
    ulong row_bytes = ulong(nb) * 144ul;
    device const uchar* bp = table + ulong(tok) * row_bytes + ulong(blk) * 144ul;

    float d = nb_load_f16_le(bp);
    float dmin = nb_load_f16_le(bp + 2);
    device const uchar* sc = bp + 4;
    device const uchar* qs = bp + 16;

    uint sub = off / 32u;
    uint pair = sub / 2u;
    uint is_hi = sub & 1u;
    uint l = off % 32u;
    uint sc_u = 0u, m_u = 0u;
    nb_get_scale_min_k4(sub, sc, sc_u, m_u);
    uchar qbyte = qs[pair * 32u + l];
    uint q = is_hi ? uint(qbyte >> 4) : uint(qbyte & 0x0Fu);
    out[ulong(bi) * ulong(p.cols) + ulong(col)] = d * float(sc_u) * float(q) - dmin * float(m_u);
}

kernel void nb_embed_q5k_f32(
    device const uchar* table [[buffer(0)]],
    device const uint* toks [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant NbEmbedParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint bi = gid.y;
    if (col >= p.cols || bi >= p.batch) {
        return;
    }
    uint tok = toks[bi];
    if (tok >= p.vocab) {
        out[ulong(bi) * ulong(p.cols) + ulong(col)] = 0.0f;
        return;
    }
    uint nb = p.cols / 256u;
    uint blk = col / 256u;
    uint off = col % 256u;
    ulong row_bytes = ulong(nb) * 176ul;
    device const uchar* bp = table + ulong(tok) * row_bytes + ulong(blk) * 176ul;

    float d = nb_load_f16_le(bp);
    float dmin = nb_load_f16_le(bp + 2);
    device const uchar* sc = bp + 4;
    device const uchar* qh = bp + 16;
    device const uchar* qs = bp + 48;

    uint sub = off / 32u;
    uint pair = sub / 2u;
    uint is_hi = sub & 1u;
    uint l = off % 32u;
    uint sc_u = 0u, m_u = 0u;
    nb_get_scale_min_k4(sub, sc, sc_u, m_u);
    uchar qbyte = qs[pair * 32u + l];
    uint ql = is_hi ? uint(qbyte >> 4) : uint(qbyte & 0x0Fu);
    uint hb = (uint(qh[l]) & (1u << sub)) ? 16u : 0u;
    out[ulong(bi) * ulong(p.cols) + ulong(col)] = d * float(sc_u) * float(ql + hb) - dmin * float(m_u);
}

kernel void nb_embed_q6k_f32(
    device const uchar* table [[buffer(0)]],
    device const uint* toks [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant NbEmbedParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint bi = gid.y;
    if (col >= p.cols || bi >= p.batch) {
        return;
    }
    uint tok = toks[bi];
    if (tok >= p.vocab) {
        out[ulong(bi) * ulong(p.cols) + ulong(col)] = 0.0f;
        return;
    }
    uint nb = p.cols / 256u;
    uint blk = col / 256u;
    uint off = col % 256u;
    ulong row_bytes = ulong(nb) * 210ul;
    device const uchar* bp = table + ulong(tok) * row_bytes + ulong(blk) * 210ul;

    device const uchar* ql_base = bp;
    device const uchar* qh_base = bp + 128;
    device const char* sc_base = reinterpret_cast<device const char*>(bp + 192);
    float d = nb_load_f16_le(bp + 208);

    uint half_idx = off / 128u;
    uint rem = off % 128u;
    uint q = rem / 32u;
    uint l = rem % 32u;
    uint is = l / 16u;

    device const uchar* ql = ql_base + half_idx * 64u;
    device const uchar* qh = qh_base + half_idx * 32u;
    device const char* sc = sc_base + half_idx * 8u;

    uint ql_val = (q == 0u) ? uint(ql[l] & 0x0Fu)
                : (q == 1u) ? uint(ql[l + 32u] & 0x0Fu)
                : (q == 2u) ? uint(ql[l] >> 4)
                            : uint(ql[l + 32u] >> 4);
    uint qh_val = (uint(qh[l]) >> (q * 2u)) & 3u;
    int q6 = int(ql_val | (qh_val << 4)) - 32;
    float s = float(sc[is + q * 2u]);
    out[ulong(bi) * ulong(p.cols) + ulong(col)] = d * s * float(q6);
}

kernel void nb_embed_q8_0_f32(
    device const uchar* table [[buffer(0)]],
    device const uint* toks [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant NbEmbedParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint bi = gid.y;
    if (col >= p.cols || bi >= p.batch) {
        return;
    }
    uint tok = toks[bi];
    if (tok >= p.vocab) {
        out[ulong(bi) * ulong(p.cols) + ulong(col)] = 0.0f;
        return;
    }
    uint nb = p.cols / 32u;
    uint blk = col / 32u;
    uint l = col % 32u;
    ulong row_bytes = ulong(nb) * 34ul;
    device const uchar* bp = table + ulong(tok) * row_bytes + ulong(blk) * 34ul;
    float d = nb_load_f16_le(bp);
    int q = int(as_type<char>(bp[2u + l]));
    out[ulong(bi) * ulong(p.cols) + ulong(col)] = d * float(q);
}

kernel void nb_embed_f16_f32(
    device const uchar* table [[buffer(0)]],
    device const uint* toks [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant NbEmbedParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint bi = gid.y;
    if (col >= p.cols || bi >= p.batch) {
        return;
    }
    uint tok = toks[bi];
    if (tok >= p.vocab) {
        out[ulong(bi) * ulong(p.cols) + ulong(col)] = 0.0f;
        return;
    }
    device const uchar* bp = table + (ulong(tok) * ulong(p.cols) + ulong(col)) * 2ul;
    out[ulong(bi) * ulong(p.cols) + ulong(col)] = nb_load_f16_le(bp);
}

kernel void nb_embed_bf16_f32(
    device const uchar* table [[buffer(0)]],
    device const uint* toks [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant NbEmbedParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint bi = gid.y;
    if (col >= p.cols || bi >= p.batch) {
        return;
    }
    uint tok = toks[bi];
    if (tok >= p.vocab) {
        out[ulong(bi) * ulong(p.cols) + ulong(col)] = 0.0f;
        return;
    }
    device const uchar* bp = table + (ulong(tok) * ulong(p.cols) + ulong(col)) * 2ul;
    out[ulong(bi) * ulong(p.cols) + ulong(col)] = nb_load_bf16_le(bp);
}

// ---------------------------------------------------------------------------
// Dedicated B=1 FP32 Quantized GEMV (4 simdgroups = 128 threads / TG)
// Zero array registers -> full occupancy & peak unified-memory bandwidth.
// Grid: [ceil(rows / 4), 1, 1], Block: [128, 1, 1]
// ---------------------------------------------------------------------------

kernel void nb_q4k_gemv_f32(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NbGemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.rows) {
        return;
    }
    uint nb = p.cols / 256u;
    device const uchar* row_ptr = weights + ulong(row) * ulong(nb) * 144ul;

    // Split 32 lanes into 4 sub-block groups of 8 lanes -> each lane reads a
    // single contiguous float4/uchar4 chunk of 4 elements per 32-elem sub-block!
    uint sub_pair = lane >> 3;        // 0..3
    uint lane_in8 = lane & 7u;        // 0..7
    uint off4 = lane_in8 * 4u;        // 0, 4, 8, ..., 28

    float acc = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* bp = row_ptr + ulong(b) * 144ul;
        float d = nb_load_f16_le(bp);
        float dmin = nb_load_f16_le(bp + 2);
        device const uchar* sc = bp + 4;
        uint s0 = 0u, m0 = 0u, s1 = 0u, m1 = 0u;
        nb_get_scale_min_k4(sub_pair * 2u, sc, s0, m0);
        nb_get_scale_min_k4(sub_pair * 2u + 1u, sc, s1, m1);

        device const uchar* qp = bp + 16u + sub_pair * 32u + off4;
        uchar4 q4 = *reinterpret_cast<device const uchar4*>(qp);

        device const float4* x_lo = reinterpret_cast<device const float4*>(x + b * 256u + sub_pair * 64u + off4);
        device const float4* x_hi = reinterpret_cast<device const float4*>(x + b * 256u + sub_pair * 64u + 32u + off4);
        float4 xv0 = *x_lo;
        float4 xv1 = *x_hi;

        float4 qlo = float4(float(q4.x & 0x0Fu), float(q4.y & 0x0Fu), float(q4.z & 0x0Fu), float(q4.w & 0x0Fu));
        float4 qhi = float4(float(q4.x >> 4), float(q4.y >> 4), float(q4.z >> 4), float(q4.w >> 4));

        float dot0 = dot(qlo, xv0);
        float sumx0 = xv0.x + xv0.y + xv0.z + xv0.w;
        float dot1 = dot(qhi, xv1);
        float sumx1 = xv1.x + xv1.y + xv1.z + xv1.w;

        acc = fma(d * float(s0), dot0, acc);
        acc = fma(-dmin * float(m0), sumx0, acc);
        acc = fma(d * float(s1), dot1, acc);
        acc = fma(-dmin * float(m1), sumx1, acc);
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        y[row] = total;
    }
}

kernel void nb_q5k_gemv_f32(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NbGemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.rows) {
        return;
    }
    uint nb = p.cols / 256u;
    device const uchar* row_ptr = weights + ulong(row) * ulong(nb) * 176ul;

    uint sub_pair = lane >> 3;
    uint off4 = (lane & 7u) * 4u;
    uint hb0 = 1u << (sub_pair * 2u);
    uint hb1 = 1u << (sub_pair * 2u + 1u);

    float acc = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* bp = row_ptr + ulong(b) * 176ul;
        float d = nb_load_f16_le(bp);
        float dmin = nb_load_f16_le(bp + 2);
        device const uchar* sc = bp + 4;
        uint s0 = 0u, m0 = 0u, s1 = 0u, m1 = 0u;
        nb_get_scale_min_k4(sub_pair * 2u, sc, s0, m0);
        nb_get_scale_min_k4(sub_pair * 2u + 1u, sc, s1, m1);

        uchar4 qh4 = *reinterpret_cast<device const uchar4*>(bp + 16u + off4);
        uchar4 q4 = *reinterpret_cast<device const uchar4*>(bp + 48u + sub_pair * 32u + off4);

        float4 xv0 = *reinterpret_cast<device const float4*>(x + b * 256u + sub_pair * 64u + off4);
        float4 xv1 = *reinterpret_cast<device const float4*>(x + b * 256u + sub_pair * 64u + 32u + off4);

        float4 qlo = float4(
            float((q4.x & 0x0Fu) + ((qh4.x & hb0) ? 16u : 0u)),
            float((q4.y & 0x0Fu) + ((qh4.y & hb0) ? 16u : 0u)),
            float((q4.z & 0x0Fu) + ((qh4.z & hb0) ? 16u : 0u)),
            float((q4.w & 0x0Fu) + ((qh4.w & hb0) ? 16u : 0u))
        );
        float4 qhi = float4(
            float((q4.x >> 4) + ((qh4.x & hb1) ? 16u : 0u)),
            float((q4.y >> 4) + ((qh4.y & hb1) ? 16u : 0u)),
            float((q4.z >> 4) + ((qh4.z & hb1) ? 16u : 0u)),
            float((q4.w >> 4) + ((qh4.w & hb1) ? 16u : 0u))
        );

        acc = fma(d * float(s0), dot(qlo, xv0), acc);
        acc = fma(-dmin * float(m0), xv0.x + xv0.y + xv0.z + xv0.w, acc);
        acc = fma(d * float(s1), dot(qhi, xv1), acc);
        acc = fma(-dmin * float(m1), xv1.x + xv1.y + xv1.z + xv1.w, acc);
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        y[row] = total;
    }
}

kernel void nb_q6k_gemv_f32(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NbGemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.rows) {
        return;
    }
    uint nb = p.cols / 256u;
    device const uchar* row_ptr = weights + ulong(row) * ulong(nb) * 210ul;
    uint is = lane >> 4;

    float acc = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* bp = row_ptr + ulong(b) * 210ul;
        float d = nb_load_f16_le(bp + 208);
        device const char* sc_base = reinterpret_cast<device const char*>(bp + 192);

        #pragma unroll
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            device const uchar* ql = bp + half_idx * 64u;
            device const uchar* qh = bp + 128u + half_idx * 32u;
            device const char* sc = sc_base + half_idx * 8u;

            uchar ql0 = ql[lane];
            uchar ql1 = ql[lane + 32u];
            uint qhb = uint(qh[lane]);

            int q0 = int(uint(ql0 & 0x0Fu) | ((qhb & 3u) << 4)) - 32;
            int q1 = int(uint(ql1 & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32;
            int q2 = int(uint(ql0 >> 4) | (((qhb >> 4) & 3u) << 4)) - 32;
            int q3 = int(uint(ql1 >> 4) | (((qhb >> 6) & 3u) << 4)) - 32;

            device const float* xb = x + b * 256u + half_idx * 128u + lane;
            float s_sum = float(sc[is + 0u]) * float(q0) * xb[0]
                        + float(sc[is + 2u]) * float(q1) * xb[32]
                        + float(sc[is + 4u]) * float(q2) * xb[64]
                        + float(sc[is + 6u]) * float(q3) * xb[96];
            acc = fma(d, s_sum, acc);
        }
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        y[row] = total;
    }
}

kernel void nb_q8_0_gemv_f32(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NbGemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.rows) {
        return;
    }
    uint nb = p.cols / 32u;
    device const uchar* row_ptr = weights + ulong(row) * ulong(nb) * 34ul;

    float acc = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* bp = row_ptr + ulong(b) * 34ul;
        float d = nb_load_f16_le(bp);
        float w = d * float(as_type<char>(bp[2u + lane]));
        acc = fma(w, x[b * 32u + lane], acc);
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        y[row] = total;
    }
}

kernel void nb_f16_gemv_f32(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NbGemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.rows) {
        return;
    }
    device const half* row_ptr = reinterpret_cast<device const half*>(weights + ulong(row) * ulong(p.cols) * 2ul);
    float acc = 0.0f;
    for (uint col = lane; col < p.cols; col += 32u) {
        acc = fma(float(row_ptr[col]), x[col], acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        y[row] = total;
    }
}

kernel void nb_bf16_gemv_f32(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NbGemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.rows) {
        return;
    }
    device const uchar* row_ptr = weights + ulong(row) * ulong(p.cols) * 2ul;
    float acc = 0.0f;
    for (uint col = lane; col < p.cols; col += 32u) {
        acc = fma(nb_load_bf16_le(row_ptr + ulong(col) * 2ul), x[col], acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        y[row] = total;
    }
}

// ---------------------------------------------------------------------------
// Batched simdgroup_float8x8 Matrix-Unit Tiled GEMM (B >= 2, pure FP32!)
// Grid: [ceil(rows / 64), 1, 1], Block: [128, 1, 1] (4 simdgroups, 9 KiB SRAM)
// Computes 64 output rows x 8 tokens per pass in full IEEE-754 FP32 using
// Apple Silicon hardware float8x8 matrix units (zero half-precision drift!).
// ---------------------------------------------------------------------------

kernel void nb_q4k_gemm_sgh(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NbGemmParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tgm[8 * 32 + 64 * 32]; // 9 KiB pure FP32 SRAM
    threadgroup float* xs = tgm;
    threadgroup float* wsm = tgm + 8 * 32;
    threadgroup float* cs = tgm;

    const uint n0 = tg * 64u;
    if (n0 >= p.rows || p.batch == 0u) {
        return;
    }
    const uint nb = p.cols / 256u;
    const ulong row_bytes = ulong(nb) * 144ul;
    const uint r_loc = tid >> 1;      // 0..63
    const uint half_32 = tid & 1u;    // 0 -> elems 0..15, 1 -> elems 16..31
    const uint l0 = half_32 * 16u;
    const uint r = n0 + r_loc;
    const bool valid_r = r < p.rows;
    device const uchar* wrow = weights + ulong(valid_r ? r : n0) * row_bytes;
    const uint sn = sg * 16u;

    for (uint b0 = 0u; b0 < p.batch; b0 += 8u) {
        const uint m_cur = min(8u, p.batch - b0);
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk = 0u; blk < nb; ++blk) {
            device const uchar* bp = wrow + ulong(blk) * 144ul;
            float d = valid_r ? nb_load_f16_le(bp) : 0.0f;
            float dmin = valid_r ? nb_load_f16_le(bp + 2) : 0.0f;
            device const uchar* sc = bp + 4;

            for (uint sub = 0u; sub < 8u; ++sub) {
                const uint k0 = blk * 256u + sub * 32u;
                if (tid < 64u) {
                    const uint xm = tid >> 3;
                    const uint xc4 = tid & 7u;
                    const uint kk = k0 + xc4 * 4u;
                    const float4 xv = (xm < m_cur && kk < p.cols)
                        ? *reinterpret_cast<device const float4*>(x + ulong(b0 + xm) * ulong(p.cols) + kk)
                        : float4(0.0f);
                    *reinterpret_cast<threadgroup float4*>(xs + xm * 32u + xc4 * 4u) = xv;
                }

                threadgroup float* dst = wsm + r_loc * 32u + l0;
                if (valid_r) {
                    uint s_u = 0u, m_u = 0u;
                    nb_get_scale_min_k4(sub, sc, s_u, m_u);
                    float scale = d * float(s_u);
                    float min_v = dmin * float(m_u);
                    uint pair = sub >> 1;
                    device const uchar* qs = bp + 16u + pair * 32u + l0;
                    if ((sub & 1u) == 0u) {
                        for (uint l = 0u; l < 16u; ++l) {
                            dst[l] = fma(scale, float(qs[l] & 0x0Fu), -min_v);
                        }
                    } else {
                        for (uint l = 0u; l < 16u; ++l) {
                            dst[l] = fma(scale, float(qs[l] >> 4), -min_v);
                        }
                    }
                } else {
                    for (uint l = 0u; l < 16u; ++l) {
                        dst[l] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 a, b0m, b1m;
                    simdgroup_load(a, xs + kk, 32);
                    simdgroup_load(b0m, wsm + sn * 32u + kk, 32, ulong2(0, 0), true);
                    simdgroup_load(b1m, wsm + (sn + 8u) * 32u + kk, 32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, a, b0m, acc0);
                    simdgroup_multiply_accumulate(acc1, a, b1m, acc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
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

kernel void nb_q5k_gemm_sgh(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NbGemmParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tgm[8 * 32 + 64 * 32]; // 9 KiB pure FP32 SRAM
    threadgroup float* xs = tgm;
    threadgroup float* wsm = tgm + 8 * 32;
    threadgroup float* cs = tgm;

    const uint n0 = tg * 64u;
    if (n0 >= p.rows || p.batch == 0u) {
        return;
    }
    const uint nb = p.cols / 256u;
    const ulong row_bytes = ulong(nb) * 176ul;
    const uint r_loc = tid >> 1;
    const uint half_32 = tid & 1u;
    const uint l0 = half_32 * 16u;
    const uint r = n0 + r_loc;
    const bool valid_r = r < p.rows;
    device const uchar* wrow = weights + ulong(valid_r ? r : n0) * row_bytes;
    const uint sn = sg * 16u;

    for (uint b0 = 0u; b0 < p.batch; b0 += 8u) {
        const uint m_cur = min(8u, p.batch - b0);
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk = 0u; blk < nb; ++blk) {
            device const uchar* bp = wrow + ulong(blk) * 176ul;
            float d = valid_r ? nb_load_f16_le(bp) : 0.0f;
            float dmin = valid_r ? nb_load_f16_le(bp + 2) : 0.0f;
            device const uchar* sc = bp + 4;
            device const uchar* qh = bp + 16u + l0;

            for (uint sub = 0u; sub < 8u; ++sub) {
                const uint k0 = blk * 256u + sub * 32u;
                if (tid < 64u) {
                    const uint xm = tid >> 3;
                    const uint xc4 = tid & 7u;
                    const uint kk = k0 + xc4 * 4u;
                    const float4 xv = (xm < m_cur && kk < p.cols)
                        ? *reinterpret_cast<device const float4*>(x + ulong(b0 + xm) * ulong(p.cols) + kk)
                        : float4(0.0f);
                    *reinterpret_cast<threadgroup float4*>(xs + xm * 32u + xc4 * 4u) = xv;
                }

                threadgroup float* dst = wsm + r_loc * 32u + l0;
                if (valid_r) {
                    uint s_u = 0u, m_u = 0u;
                    nb_get_scale_min_k4(sub, sc, s_u, m_u);
                    float scale = d * float(s_u);
                    float min_v = dmin * float(m_u);
                    uint hbit = 1u << sub;
                    uint pair = sub >> 1;
                    device const uchar* qs = bp + 48u + pair * 32u + l0;
                    if ((sub & 1u) == 0u) {
                        for (uint l = 0u; l < 16u; ++l) {
                            uint q = uint(qs[l] & 0x0Fu) + ((uint(qh[l]) & hbit) ? 16u : 0u);
                            dst[l] = fma(scale, float(q), -min_v);
                        }
                    } else {
                        for (uint l = 0u; l < 16u; ++l) {
                            uint q = uint(qs[l] >> 4) + ((uint(qh[l]) & hbit) ? 16u : 0u);
                            dst[l] = fma(scale, float(q), -min_v);
                        }
                    }
                } else {
                    for (uint l = 0u; l < 16u; ++l) {
                        dst[l] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 a, b0m, b1m;
                    simdgroup_load(a, xs + kk, 32);
                    simdgroup_load(b0m, wsm + sn * 32u + kk, 32, ulong2(0, 0), true);
                    simdgroup_load(b1m, wsm + (sn + 8u) * 32u + kk, 32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, a, b0m, acc0);
                    simdgroup_multiply_accumulate(acc1, a, b1m, acc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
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

kernel void nb_q6k_gemm_sgh(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NbGemmParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tgm[8 * 32 + 64 * 32]; // 9 KiB pure FP32 SRAM
    threadgroup float* xs = tgm;
    threadgroup float* wsm = tgm + 8 * 32;
    threadgroup float* cs = tgm;

    const uint n0 = tg * 64u;
    if (n0 >= p.rows || p.batch == 0u) {
        return;
    }
    const uint nb = p.cols / 256u;
    const ulong row_bytes = ulong(nb) * 210ul;
    const uint r_loc = tid >> 1;
    const uint half_32 = tid & 1u;
    const uint l0 = half_32 * 16u;
    const uint r = n0 + r_loc;
    const bool valid_r = r < p.rows;
    device const uchar* wrow = weights + ulong(valid_r ? r : n0) * row_bytes;
    const uint sn = sg * 16u;

    for (uint b0 = 0u; b0 < p.batch; b0 += 8u) {
        const uint m_cur = min(8u, p.batch - b0);
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk = 0u; blk < nb; ++blk) {
            device const uchar* bp = wrow + ulong(blk) * 210ul;
            float d = valid_r ? nb_load_f16_le(bp + 208) : 0.0f;
            device const char* sc_base = reinterpret_cast<device const char*>(bp + 192);

            for (uint s = 0u; s < 8u; ++s) {
                const uint k0 = blk * 256u + s * 32u;
                if (tid < 64u) {
                    const uint xm = tid >> 3;
                    const uint xc4 = tid & 7u;
                    const uint kk = k0 + xc4 * 4u;
                    const float4 xv = (xm < m_cur && kk < p.cols)
                        ? *reinterpret_cast<device const float4*>(x + ulong(b0 + xm) * ulong(p.cols) + kk)
                        : float4(0.0f);
                    *reinterpret_cast<threadgroup float4*>(xs + xm * 32u + xc4 * 4u) = xv;
                }

                threadgroup float* dst = wsm + r_loc * 32u + l0;
                if (valid_r) {
                    uint half_idx = s >> 2;
                    uint q_idx = s & 3u;
                    device const uchar* ql = bp + half_idx * 64u + (q_idx & 1u) * 32u + l0;
                    device const uchar* qh = bp + 128u + half_idx * 32u + l0;
                    device const char* sc = sc_base + half_idx * 8u;
                    float scale = d * float(sc[q_idx * 2u + half_32]);
                    uint qh_shift = q_idx * 2u;
                    if (q_idx < 2u) {
                        for (uint l = 0u; l < 16u; ++l) {
                            int q6 = int(uint(ql[l] & 0x0Fu) | (((uint(qh[l]) >> qh_shift) & 3u) << 4)) - 32;
                            dst[l] = scale * float(q6);
                        }
                    } else {
                        for (uint l = 0u; l < 16u; ++l) {
                            int q6 = int(uint(ql[l] >> 4) | (((uint(qh[l]) >> qh_shift) & 3u) << 4)) - 32;
                            dst[l] = scale * float(q6);
                        }
                    }
                } else {
                    for (uint l = 0u; l < 16u; ++l) {
                        dst[l] = 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 a, b0m, b1m;
                    simdgroup_load(a, xs + kk, 32);
                    simdgroup_load(b0m, wsm + sn * 32u + kk, 32, ulong2(0, 0), true);
                    simdgroup_load(b1m, wsm + (sn + 8u) * 32u + kk, 32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, a, b0m, acc0);
                    simdgroup_multiply_accumulate(acc1, a, b1m, acc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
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

kernel void nb_q8_0_gemm_sgh(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NbGemmParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tgm[8 * 32 + 64 * 32]; // 9 KiB pure FP32 SRAM
    threadgroup float* xs = tgm;
    threadgroup float* wsm = tgm + 8 * 32;
    threadgroup float* cs = tgm;

    const uint n0 = tg * 64u;
    if (n0 >= p.rows || p.batch == 0u) {
        return;
    }
    const uint nb = p.cols / 32u;
    const ulong row_bytes = ulong(nb) * 34ul;
    const uint r_loc = tid >> 1;
    const uint half_32 = tid & 1u;
    const uint l0 = half_32 * 16u;
    const uint r = n0 + r_loc;
    const bool valid_r = r < p.rows;
    device const uchar* wrow = weights + ulong(valid_r ? r : n0) * row_bytes;
    const uint sn = sg * 16u;

    for (uint b0 = 0u; b0 < p.batch; b0 += 8u) {
        const uint m_cur = min(8u, p.batch - b0);
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk = 0u; blk < nb; ++blk) {
            const uint k0 = blk * 32u;
            if (tid < 64u) {
                const uint xm = tid >> 3;
                const uint xc4 = tid & 7u;
                const uint kk = k0 + xc4 * 4u;
                const float4 xv = (xm < m_cur && kk < p.cols)
                    ? *reinterpret_cast<device const float4*>(x + ulong(b0 + xm) * ulong(p.cols) + kk)
                    : float4(0.0f);
                *reinterpret_cast<threadgroup float4*>(xs + xm * 32u + xc4 * 4u) = xv;
            }

            threadgroup float* dst = wsm + r_loc * 32u + l0;
            if (valid_r) {
                device const uchar* bp = wrow + ulong(blk) * 34ul;
                float d = nb_load_f16_le(bp);
                for (uint l = 0u; l < 16u; ++l) {
                    dst[l] = d * float(as_type<char>(bp[2u + l0 + l]));
                }
            } else {
                for (uint l = 0u; l < 16u; ++l) {
                    dst[l] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 a, b0m, b1m;
                simdgroup_load(a, xs + kk, 32);
                simdgroup_load(b0m, wsm + sn * 32u + kk, 32, ulong2(0, 0), true);
                simdgroup_load(b1m, wsm + (sn + 8u) * 32u + kk, 32, ulong2(0, 0), true);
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

kernel void nb_f16_gemm_f32(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NbGemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.rows) {
        return;
    }
    uint batch = min(p.batch, 8u);
    device const half* row_ptr = reinterpret_cast<device const half*>(weights + ulong(row) * ulong(p.cols) * 2ul);

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) {
        acc[bi] = 0.0f;
    }

    for (uint col = lane; col < p.cols; col += 32u) {
        float w = float(row_ptr[col]);
        for (uint bi = 0u; bi < batch; ++bi) {
            acc[bi] = fma(w, x[ulong(bi) * ulong(p.cols) + ulong(col)], acc[bi]);
        }
    }

    for (uint bi = 0u; bi < batch; ++bi) {
        float total = simd_sum(acc[bi]);
        if (lane == 0u) {
            y[ulong(bi) * ulong(p.rows) + ulong(row)] = total;
        }
    }
}

kernel void nb_bf16_gemm_f32(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NbGemmParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.rows) {
        return;
    }
    uint batch = min(p.batch, 8u);
    device const uchar* row_ptr = weights + ulong(row) * ulong(p.cols) * 2ul;

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) {
        acc[bi] = 0.0f;
    }

    for (uint col = lane; col < p.cols; col += 32u) {
        float w = nb_load_bf16_le(row_ptr + ulong(col) * 2ul);
        for (uint bi = 0u; bi < batch; ++bi) {
            acc[bi] = fma(w, x[ulong(bi) * ulong(p.cols) + ulong(col)], acc[bi]);
        }
    }

    for (uint bi = 0u; bi < batch; ++bi) {
        float total = simd_sum(acc[bi]);
        if (lane == 0u) {
            y[ulong(bi) * ulong(p.rows) + ulong(row)] = total;
        }
    }
}

// ---------------------------------------------------------------------------
// Core Ops: RMSNorm, Fused Residual Add + RMSNorm, Add, SwiGLU
// ---------------------------------------------------------------------------

kernel void nb_rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NbNormParams& p [[buffer(3)]],
    uint bi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sum[8];
    float local_ss = 0.0f;
    if (bi < p.batch) {
        device const float* xb = x + ulong(bi) * ulong(p.dim);
        for (uint i = tid; i < p.dim; i += 256u) {
            float v = xb[i];
            local_ss = fma(v, v, local_ss);
        }
    }
    float warp_ss = simd_sum(local_ss);
    if (lane == 0u) {
        sg_sum[sg] = warp_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bi >= p.batch) {
        return;
    }
    float total_ss = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3]
                   + sg_sum[4] + sg_sum[5] + sg_sum[6] + sg_sum[7];
    float inv_rms = rsqrt(total_ss / float(p.dim) + p.eps);
    device const float* xb = x + ulong(bi) * ulong(p.dim);
    device float* yb = y + ulong(bi) * ulong(p.dim);
    for (uint i = tid; i < p.dim; i += 256u) {
        yb[i] = xb[i] * inv_rms * w[i];
    }
}

kernel void nb_add_rmsnorm_f32(
    device float* hidden [[buffer(0)]],
    device const float* resid [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* normed [[buffer(3)]],
    constant NbNormParams& p [[buffer(4)]],
    uint bi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sum[8];
    float local_ss = 0.0f;
    if (bi < p.batch) {
        device float* hb = hidden + ulong(bi) * ulong(p.dim);
        device const float* rb = resid + ulong(bi) * ulong(p.dim);
        for (uint i = tid; i < p.dim; i += 256u) {
            float v = hb[i] + rb[i];
            hb[i] = v;
            local_ss = fma(v, v, local_ss);
        }
    }
    float warp_ss = simd_sum(local_ss);
    if (lane == 0u) {
        sg_sum[sg] = warp_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bi >= p.batch) {
        return;
    }
    float total_ss = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3]
                   + sg_sum[4] + sg_sum[5] + sg_sum[6] + sg_sum[7];
    float inv_rms = rsqrt(total_ss / float(p.dim) + p.eps);
    device const float* hb = hidden + ulong(bi) * ulong(p.dim);
    device float* nb_out = normed + ulong(bi) * ulong(p.dim);
    for (uint i = tid; i < p.dim; i += 256u) {
        nb_out[i] = hb[i] * inv_rms * w[i];
    }
}

kernel void nb_add_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant NbElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        dst[gid] += src[gid];
    }
}

kernel void nb_swiglu_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant NbSwigluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.ffn * p.batch;
    if (gid < total) {
        float g = gate[gid];
        float silu = g / (1.0f + exp(-g));
        out[gid] = silu * up[gid];
    }
}

// ---------------------------------------------------------------------------
// RoPE + FP16 KV Cache Store
// Precomputed exact IEEE-754 f64 (cos, sin) pairs in `cos_sin[batch, half]`.
// ---------------------------------------------------------------------------

kernel void nb_rope_kv_norm_f32(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device half* k_cache [[buffer(3)]],
    device half* v_cache [[buffer(4)]],
    device const float2* cos_sin [[buffer(5)]],
    constant NbRopeKvParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint half_d = p.head_dim / 2u;
    uint bi = tgid.y;
    uint h_all = tgid.x;
    if (bi >= p.batch || tid >= half_d) {
        return;
    }
    float2 cs = cos_sin[ulong(bi) * ulong(half_d) + ulong(tid)];
    float c = cs.x;
    float s = cs.y;

    if (h_all < p.n_heads) {
        ulong off = (ulong(bi) * ulong(p.n_heads) + ulong(h_all)) * ulong(p.head_dim) + ulong(tid) * 2ul;
        float x0 = q[off];
        float x1 = q[off + 1ul];
        q[off] = x0 * c - x1 * s;
        q[off + 1ul] = x0 * s + x1 * c;
    } else if (h_all < p.n_heads + p.n_kv_heads) {
        uint kvh = h_all - p.n_heads;
        ulong in_off = (ulong(bi) * ulong(p.n_kv_heads) + ulong(kvh)) * ulong(p.head_dim) + ulong(tid) * 2ul;
        float k0 = k[in_off];
        float k1 = k[in_off + 1ul];
        float rk0 = k0 * c - k1 * s;
        float rk1 = k0 * s + k1 * c;
        k[in_off] = rk0;
        k[in_off + 1ul] = rk1;

        uint pos = p.pos0 + bi;
        if (pos < p.ctx_cap) {
            ulong kv_off = ((ulong(p.layer_idx) * ulong(p.ctx_cap) + ulong(pos)) * ulong(p.n_kv_heads) + ulong(kvh))
                         * ulong(p.head_dim) + ulong(tid) * 2ul;
            k_cache[kv_off] = half(rk0);
            k_cache[kv_off + 1ul] = half(rk1);
            v_cache[kv_off] = half(v[in_off]);
            v_cache[kv_off + 1ul] = half(v[in_off + 1ul]);
        }
    }
}

kernel void nb_head_norm_rope_neox_kv_f32(
    device float* q [[buffer(0)]],
    device const float* q_norm [[buffer(1)]],
    device float* k [[buffer(2)]],
    device const float* k_norm [[buffer(3)]],
    device const float* v [[buffer(4)]],
    device half* k_cache [[buffer(5)]],
    device half* v_cache [[buffer(6)]],
    device const float2* cos_sin [[buffer(7)]],
    constant NbHeadNormRopeKvParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sum[2];
    uint half_d = p.head_dim / 2u;
    uint bi = tgid.y;
    uint h_all = tgid.x;
    bool valid = (bi < p.batch) && (tid < half_d);

    bool is_q = (h_all < p.n_heads);
    bool is_k = (!is_q) && (h_all < p.n_heads + p.n_kv_heads);

    float x0 = 0.0f;
    float x1 = 0.0f;
    ulong base_off = 0ul;
    if (valid && is_q && p.has_q != 0u) {
        base_off = (ulong(bi) * ulong(p.n_heads) + ulong(h_all)) * ulong(p.head_dim);
        x0 = q[base_off + ulong(tid)];
        x1 = q[base_off + ulong(tid + half_d)];
    } else if (valid && is_k) {
        uint kvh = h_all - p.n_heads;
        base_off = (ulong(bi) * ulong(p.n_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
        x0 = k[base_off + ulong(tid)];
        x1 = k[base_off + ulong(tid + half_d)];
    }

    float ss = simd_sum(x0 * x0 + x1 * x1);
    if (lane == 0u && sg < 2u) {
        sg_sum[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!valid) {
        return;
    }
    float total_ss = sg_sum[0] + sg_sum[1];
    float inv_rms = rsqrt(total_ss / float(p.head_dim) + p.eps);
    float2 cs = cos_sin[ulong(bi) * ulong(half_d) + ulong(tid)];
    float c = cs.x;
    float s = cs.y;

    if (is_q && p.has_q != 0u) {
        float n0 = x0 * inv_rms * q_norm[tid];
        float n1 = x1 * inv_rms * q_norm[tid + half_d];
        q[base_off + ulong(tid)] = n0 * c - n1 * s;
        q[base_off + ulong(tid + half_d)] = n0 * s + n1 * c;
    } else if (is_k) {
        uint kvh = h_all - p.n_heads;
        float n0 = x0 * inv_rms * k_norm[tid];
        float n1 = x1 * inv_rms * k_norm[tid + half_d];
        float rk0 = n0 * c - n1 * s;
        float rk1 = n0 * s + n1 * c;
        k[base_off + ulong(tid)] = rk0;
        k[base_off + ulong(tid + half_d)] = rk1;

        uint pos = p.pos0 + bi;
        if (pos < p.ctx_cap) {
            ulong kv_base = ((ulong(p.layer_idx) * ulong(p.ctx_cap) + ulong(pos)) * ulong(p.n_kv_heads) + ulong(kvh))
                          * ulong(p.head_dim);
            k_cache[kv_base + ulong(tid)] = half(rk0);
            k_cache[kv_base + ulong(tid + half_d)] = half(rk1);
            v_cache[kv_base + ulong(tid)] = half(v[base_off + ulong(tid)]);
            v_cache[kv_base + ulong(tid + half_d)] = half(v[base_off + ulong(tid + half_d)]);
        }
    }
}

// ---------------------------------------------------------------------------
// Split-K GQA FlashAttention (head_dim == 128, 128 threads = 4 simdgroups)
// ---------------------------------------------------------------------------

kernel void nb_gqa_attn_splitk_f32(
    device const float* q [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* part_o [[buffer(3)]],
    device float* part_m [[buffer(4)]],
    device float* part_l [[buffer(5)]],
    constant NbGqaSplitParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_dot[4];
    uint split = tgid.x;
    uint head = tgid.y;
    uint bi = tgid.z;

    bool active_group = (split < p.n_splits) && (head < p.n_heads) && (bi < p.batch);
    uint d = tid;
    bool valid_d = active_group && (d < p.head_dim);

    uint kv_len = (p.causal != 0u) ? (p.pos0 + bi + 1u) : p.total_kv_len;
    if (kv_len > p.ctx_cap) {
        kv_len = p.ctx_cap;
    }
    uint chunk = (kv_len + p.n_splits - 1u) / p.n_splits;
    uint t_start = min(split * chunk, kv_len);
    uint t_end = min(t_start + chunk, kv_len);

    float q_val = 0.0f;
    if (valid_d) {
        q_val = q[(ulong(bi) * ulong(p.n_heads) + ulong(head)) * ulong(p.head_dim) + ulong(d)];
    }

    uint gqa_ratio = p.n_heads / p.n_kv_heads;
    uint kvh = head / gqa_ratio;
    float scale = rsqrt(float(p.head_dim));
    ulong layer_base = ulong(p.layer_idx) * ulong(p.ctx_cap) * ulong(p.n_kv_heads) * ulong(p.head_dim);
    ulong pos_stride = ulong(p.n_kv_heads) * ulong(p.head_dim);
    ulong kvh_off = ulong(kvh) * ulong(p.head_dim) + ulong(d);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float o_val = 0.0f;

    uint n_iters = active_group ? (t_end - t_start) : 0u;
    for (uint it = 0u; it < n_iters; ++it) {
        uint t = t_start + it;
        ulong kv_idx = layer_base + ulong(t) * pos_stride + kvh_off;
        float k_val = valid_d ? float(k_cache[kv_idx]) : 0.0f;
        float w_dot = simd_sum(q_val * k_val);
        if (lane == 0u && sg < 4u) {
            sg_dot[sg] = w_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (sg_dot[0] + sg_dot[1] + sg_dot[2] + sg_dot[3]) * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_new = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
        float p_val = exp(score - m_new);
        l_val = l_val * alpha + p_val;
        float v_val = valid_d ? float(v_cache[kv_idx]) : 0.0f;
        o_val = o_val * alpha + p_val * v_val;
        m_val = m_new;
    }

    if (!active_group) {
        return;
    }
    ulong part_idx = (ulong(bi) * ulong(p.n_heads) + ulong(head)) * ulong(p.n_splits) + ulong(split);
    if (valid_d) {
        part_o[part_idx * ulong(p.head_dim) + ulong(d)] = o_val;
    }
    if (tid == 0u) {
        part_m[part_idx] = m_val;
        part_l[part_idx] = l_val;
    }
}

kernel void nb_gqa_attn_combine_f32(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant NbGqaCombineParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint head = tgid.x;
    uint bi = tgid.y;
    if (head >= p.n_heads || bi >= p.batch || tid >= p.head_dim) {
        return;
    }
    ulong base_part = (ulong(bi) * ulong(p.n_heads) + ulong(head)) * ulong(p.n_splits);
    float m_max = -INFINITY;
    for (uint s = 0u; s < p.n_splits; ++s) {
        float l = part_l[base_part + ulong(s)];
        if (l > 0.0f) {
            m_max = max(m_max, part_m[base_part + ulong(s)]);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    if (m_max != -INFINITY) {
        for (uint s = 0u; s < p.n_splits; ++s) {
            float l = part_l[base_part + ulong(s)];
            if (l > 0.0f) {
                float w = exp(part_m[base_part + ulong(s)] - m_max);
                l_tot += w * l;
                o_tot += w * part_o[(base_part + ulong(s)) * ulong(p.head_dim) + ulong(tid)];
            }
        }
    }
    out[(ulong(bi) * ulong(p.n_heads) + ulong(head)) * ulong(p.head_dim) + ulong(tid)] =
        (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}

// ---------------------------------------------------------------------------
// DFlash2 helpers: tap copy, row-slice copy, dynamic grouped depthwise conv
// ---------------------------------------------------------------------------

kernel void nb_copy_tap_f32(
    device const float* hidden [[buffer(0)]],
    device float* taps [[buffer(1)]],
    constant NbCopyTapParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint bi = gid.y;
    if (i >= p.hidden || bi >= p.batch) {
        return;
    }
    ulong src = ulong(bi) * ulong(p.hidden) + ulong(i);
    ulong dst = (ulong(bi) * ulong(p.n_taps) + ulong(p.tap_idx)) * ulong(p.hidden) + ulong(i);
    taps[dst] = hidden[src];
}

kernel void nb_copy_rows_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant NbCopyRowsParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.cols || r >= p.num_rows) {
        return;
    }
    dst[ulong(r) * ulong(p.cols) + ulong(c)] =
        src[ulong(p.src_row0 + r) * ulong(p.cols) + ulong(c)];
}

kernel void nb_dflash2_conv_f32(
    device const float* x [[buffer(0)]],
    device const float* dyn_coeff [[buffer(1)]],
    device const float* base_w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant NbDflashConvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint ch = gid.x;
    uint r = gid.y;
    if (ch >= p.hidden || r >= p.rows) {
        return;
    }
    uint group_size = p.hidden / p.groups;
    uint g = ch / group_size;
    ulong d_off = ulong(r) * 4ul * ulong(p.groups) + ulong(p.side) * 2ul * ulong(p.groups);
    ulong b_off = ulong(p.side) * 2ul * ulong(p.hidden) + ulong(ch);
    float c0 = base_w[b_off] + dyn_coeff[d_off + ulong(g)];
    float c1 = base_w[b_off + ulong(p.hidden)] + dyn_coeff[d_off + ulong(p.groups) + ulong(g)];
    float y = c0 * x[ulong(r) * ulong(p.hidden) + ulong(ch)];
    if ((r % p.block_size) >= 1u) {
        y = fma(c1, x[ulong(r - 1u) * ulong(p.hidden) + ulong(ch)], y);
    }
    out[ulong(r) * ulong(p.hidden) + ulong(ch)] = y;
}

// ---------------------------------------------------------------------------
// Batched Finite-only Argmax (lowest-index tie-break, NaN/Inf rejected)
// Stage 1: Grid [num_blocks, batch, 1], Block [256, 1, 1]
// Stage 2: Grid [1, batch, 1], Block [256, 1, 1]
// ---------------------------------------------------------------------------

inline bool nb_better_val(float va, uint ia, float vb, uint ib) {
    return (va > vb) || ((va == vb) && (ia < ib));
}

kernel void nb_argmax_stage1_f32(
    device const float* logits [[buffer(0)]],
    device float* part_val [[buffer(1)]],
    device uint* part_idx [[buffer(2)]],
    constant NbArgmaxParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_val[256];
    threadgroup uint s_idx[256];

    uint blk = tgid.x;
    uint bi = tgid.y;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    if (bi < p.batch && blk < p.num_blocks) {
        device const float* row = logits + ulong(bi) * ulong(p.n);
        uint stride = p.num_blocks * 256u;
        for (uint i = blk * 256u + tid; i < p.n; i += stride) {
            float v = row[i];
            if (isfinite(v) && nb_better_val(v, i, best_v, best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = s_val[tid + s];
            uint oi = s_idx[tid + s];
            if (oi != 0xFFFFFFFFu && (s_idx[tid] == 0xFFFFFFFFu || nb_better_val(ov, oi, s_val[tid], s_idx[tid]))) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u && bi < p.batch && blk < p.num_blocks) {
        ulong off = ulong(bi) * ulong(p.num_blocks) + ulong(blk);
        part_val[off] = s_val[0];
        part_idx[off] = s_idx[0];
    }
}

kernel void nb_argmax_stage2_f32(
    device const float* part_val [[buffer(0)]],
    device const uint* part_idx [[buffer(1)]],
    device uint* out_idx [[buffer(2)]],
    constant NbArgmaxParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_val[256];
    threadgroup uint s_idx[256];

    uint bi = tgid.y;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    if (bi < p.batch && tid < p.num_blocks) {
        ulong off = ulong(bi) * ulong(p.num_blocks) + ulong(tid);
        best_v = part_val[off];
        best_i = part_idx[off];
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            float ov = s_val[tid + s];
            uint oi = s_idx[tid + s];
            if (oi != 0xFFFFFFFFu && (s_idx[tid] == 0xFFFFFFFFu || nb_better_val(ov, oi, s_val[tid], s_idx[tid]))) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u && bi < p.batch) {
        out_idx[bi] = (s_idx[0] == 0xFFFFFFFFu) ? 0u : s_idx[0];
    }
}

// ---------------------------------------------------------------------------
// 1-Pass Finite-only Top-16 per draft slot (for DFlash2 selector)
// Stage 1: Grid [num_blocks, num_slots, 1], Block [256, 1, 1]
// Reads each logit from device memory ONCE into a 16-entry per-thread register
// heap (sorted descending), then extracts the block's exact Top-16 in SRAM.
// ---------------------------------------------------------------------------

kernel void nb_topk16_stage1_f32(
    device const float* logits [[buffer(0)]],
    device float* part_val [[buffer(1)]],
    device uint* part_idx [[buffer(2)]],
    constant NbTopk16Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_val[256];
    threadgroup uint s_idx[256];
    uint blk = tgid.x;
    uint slot = tgid.y;

    // Maintain a sorted top-16 per thread in registers with ONE global pass.
    float lv[16];
    uint li[16];
    for (uint k = 0u; k < 16u; ++k) {
        lv[k] = -INFINITY;
        li[k] = 0xFFFFFFFFu;
    }

    if (slot < p.num_slots && blk < p.num_blocks) {
        device const float* row = logits + ulong(slot) * ulong(p.vocab);
        uint stride = p.num_blocks * 256u;
        for (uint i = blk * 256u + tid; i < p.vocab; i += stride) {
            float v = row[i];
            if (!isfinite(v)) {
                continue;
            }
            if (li[15] == 0xFFFFFFFFu || nb_better_val(v, i, lv[15], li[15])) {
                uint pos = 15u;
                while (pos > 0u && (li[pos - 1u] == 0xFFFFFFFFu || nb_better_val(v, i, lv[pos - 1u], li[pos - 1u]))) {
                    lv[pos] = lv[pos - 1u];
                    li[pos] = li[pos - 1u];
                    pos -= 1u;
                }
                lv[pos] = v;
                li[pos] = i;
            }
        }
    }

    uint cur_head = 0u;
    for (uint k = 0u; k < 16u; ++k) {
        float my_v = (cur_head < 16u) ? lv[cur_head] : -INFINITY;
        uint my_i = (cur_head < 16u) ? li[cur_head] : 0xFFFFFFFFu;
        s_val[tid] = my_v;
        s_idx[tid] = my_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                float ov = s_val[tid + s];
                uint oi = s_idx[tid + s];
                if (oi != 0xFFFFFFFFu && (s_idx[tid] == 0xFFFFFFFFu || nb_better_val(ov, oi, s_val[tid], s_idx[tid]))) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint win_i = s_idx[0];
        float win_v = s_val[0];
        if (my_i != 0xFFFFFFFFu && my_i == win_i) {
            cur_head += 1u;
        }
        if (tid == 0u && slot < p.num_slots && blk < p.num_blocks) {
            ulong out_off = (ulong(slot) * ulong(p.num_blocks) + ulong(blk)) * 16ul + ulong(k);
            part_val[out_off] = win_v;
            part_idx[out_off] = win_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void nb_topk16_stage2_f32(
    device const float* part_val [[buffer(0)]],
    device const uint* part_idx [[buffer(1)]],
    device float* out_val [[buffer(2)]],
    device uint* out_idx [[buffer(3)]],
    constant NbTopk16Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_val[256];
    threadgroup uint s_idx[256];
    uint slot = tgid.y;
    uint total_cands = p.num_blocks * 16u;
    ulong base_in = ulong(slot) * ulong(total_cands);

    float lv[16];
    uint li[16];
    for (uint k = 0u; k < 16u; ++k) {
        lv[k] = -INFINITY;
        li[k] = 0xFFFFFFFFu;
    }

    if (slot < p.num_slots) {
        for (uint c = tid; c < total_cands; c += 256u) {
            uint cand_i = part_idx[base_in + ulong(c)];
            if (cand_i == 0xFFFFFFFFu) {
                continue;
            }
            float cand_v = part_val[base_in + ulong(c)];
            if (!isfinite(cand_v)) {
                continue;
            }
            if (li[15] == 0xFFFFFFFFu || nb_better_val(cand_v, cand_i, lv[15], li[15])) {
                uint pos = 15u;
                while (pos > 0u && (li[pos - 1u] == 0xFFFFFFFFu || nb_better_val(cand_v, cand_i, lv[pos - 1u], li[pos - 1u]))) {
                    lv[pos] = lv[pos - 1u];
                    li[pos] = li[pos - 1u];
                    pos -= 1u;
                }
                lv[pos] = cand_v;
                li[pos] = cand_i;
            }
        }
    }

    uint cur_head = 0u;
    for (uint k = 0u; k < 16u; ++k) {
        float my_v = (cur_head < 16u) ? lv[cur_head] : -INFINITY;
        uint my_i = (cur_head < 16u) ? li[cur_head] : 0xFFFFFFFFu;
        s_val[tid] = my_v;
        s_idx[tid] = my_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                float ov = s_val[tid + s];
                uint oi = s_idx[tid + s];
                if (oi != 0xFFFFFFFFu && (s_idx[tid] == 0xFFFFFFFFu || nb_better_val(ov, oi, s_val[tid], s_idx[tid]))) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint win_i = s_idx[0];
        float win_v = s_val[0];
        if (my_i != 0xFFFFFFFFu && my_i == win_i) {
            cur_head += 1u;
        }
        if (tid == 0u && slot < p.num_slots) {
            out_val[ulong(slot) * 16ul + ulong(k)] = win_v;
            out_idx[ulong(slot) * 16ul + ulong(k)] = win_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// Hot-swap LoRA (SLIPSTONE-LORA-SEAM): immutable base weights + dynamic delta
// ---------------------------------------------------------------------------

struct NbLoraParams {
    uint batch;
    uint in_dim;
    uint out_dim;
    uint rank;
    float scale;
};

// Grid: (rank, batch, 1), Threadgroup: (256, 1, 1).
// Computes h[b, r] = scale * dot(A[r, :], x[b, :]) in FP32.
kernel void nb_lora_project_a_f32(
    device const float* x       [[buffer(0)]],
    device const float* a_w     [[buffer(1)]],
    device float* h_out         [[buffer(2)]],
    constant NbLoraParams& p    [[buffer(3)]],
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
// Computes y[b, o] += sum_{r=0..rank} B[o, r] * h[b, r] in FP32.
kernel void nb_lora_project_b_add_f32(
    device const float* h_in    [[buffer(0)]],
    device const float* b_w     [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant NbLoraParams& p    [[buffer(3)]],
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

// ---------------------------------------------------------------------------
// Optional Q8_0 KV Cache (34 bytes / 32 elems) RoPE Store & Split-K Attention
// ---------------------------------------------------------------------------

// Grid: (n_heads + n_kv_heads, batch, 1), Threadgroup: (head_dim / 2, 1, 1).
kernel void nb_rope_kv_norm_q8_0_f32(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device uchar* k_cache [[buffer(3)]],
    device uchar* v_cache [[buffer(4)]],
    device const float2* cos_sin [[buffer(5)]],
    constant NbRopeKvParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint half_d = p.head_dim / 2u;
    uint bi = tgid.y;
    uint h_all = tgid.x;
    if (bi >= p.batch || tid >= half_d) {
        return;
    }
    float2 cs = cos_sin[ulong(bi) * ulong(half_d) + ulong(tid)];
    float c = cs.x;
    float s = cs.y;

    if (h_all < p.n_heads) {
        ulong off = (ulong(bi) * ulong(p.n_heads) + ulong(h_all)) * ulong(p.head_dim) + ulong(tid) * 2ul;
        float x0 = q[off];
        float x1 = q[off + 1ul];
        q[off] = x0 * c - x1 * s;
        q[off + 1ul] = x0 * s + x1 * c;
    } else if (h_all < p.n_heads + p.n_kv_heads) {
        uint kvh = h_all - p.n_heads;
        ulong in_off = (ulong(bi) * ulong(p.n_kv_heads) + ulong(kvh)) * ulong(p.head_dim) + ulong(tid) * 2ul;
        float k0 = k[in_off];
        float k1 = k[in_off + 1ul];
        float rk0 = k0 * c - k1 * s;
        float rk1 = k0 * s + k1 * c;
        k[in_off] = rk0;
        k[in_off + 1ul] = rk1;

        float v0 = v[in_off];
        float v1 = v[in_off + 1ul];

        uint pos = p.pos0 + bi;
        if (pos < p.ctx_cap) {
            uint n_blks = p.head_dim >> 5;
            uint blk = tid >> 4;
            uint sub = tid & 15u;
            ulong blk_idx = ((ulong(p.layer_idx) * ulong(p.ctx_cap) + ulong(pos)) * ulong(p.n_kv_heads) + ulong(kvh))
                          * ulong(n_blks) + ulong(blk);
            ulong blk_off = blk_idx * 34ul;

            // K 16-lane half-simdgroup amax
            float ak = max(fabs(rk0), fabs(rk1));
            ak = max(ak, simd_shuffle_xor(ak, 8u));
            ak = max(ak, simd_shuffle_xor(ak, 4u));
            ak = max(ak, simd_shuffle_xor(ak, 2u));
            ak = max(ak, simd_shuffle_xor(ak, 1u));
            half dkh = half(ak / 127.0f);
            float dkf = float(dkh);
            float idk = (dkf > 0.0f) ? (1.0f / dkf) : 0.0f;
            int qk0 = clamp(int(rint(rk0 * idk)), -127, 127);
            int qk1 = clamp(int(rint(rk1 * idk)), -127, 127);
            if (sub == 0u) {
                ushort bits = as_type<ushort>(dkh);
                k_cache[blk_off] = uchar(bits & 0xFFu);
                k_cache[blk_off + 1ul] = uchar(bits >> 8);
            }
            k_cache[blk_off + 2ul + ulong(sub) * 2ul] = uchar(char(qk0));
            k_cache[blk_off + 3ul + ulong(sub) * 2ul] = uchar(char(qk1));

            // V 16-lane half-simdgroup amax
            float av = max(fabs(v0), fabs(v1));
            av = max(av, simd_shuffle_xor(av, 8u));
            av = max(av, simd_shuffle_xor(av, 4u));
            av = max(av, simd_shuffle_xor(av, 2u));
            av = max(av, simd_shuffle_xor(av, 1u));
            half dvh = half(av / 127.0f);
            float dvf = float(dvh);
            float idv = (dvf > 0.0f) ? (1.0f / dvf) : 0.0f;
            int qv0 = clamp(int(rint(v0 * idv)), -127, 127);
            int qv1 = clamp(int(rint(v1 * idv)), -127, 127);
            if (sub == 0u) {
                ushort bits = as_type<ushort>(dvh);
                v_cache[blk_off] = uchar(bits & 0xFFu);
                v_cache[blk_off + 1ul] = uchar(bits >> 8);
            }
            v_cache[blk_off + 2ul + ulong(sub) * 2ul] = uchar(char(qv0));
            v_cache[blk_off + 3ul + ulong(sub) * 2ul] = uchar(char(qv1));
        }
    }
}

// Grid: (n_splits, n_heads, batch), Threadgroup: (128, 1, 1).
kernel void nb_gqa_attn_splitk_q8_0_f32(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device float* part_o [[buffer(3)]],
    device float* part_m [[buffer(4)]],
    device float* part_l [[buffer(5)]],
    constant NbGqaSplitParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_dot[4];
    uint split = tgid.x;
    uint head = tgid.y;
    uint bi = tgid.z;

    bool active_group = (split < p.n_splits) && (head < p.n_heads) && (bi < p.batch);
    uint d = tid;
    bool valid_d = active_group && (d < p.head_dim);

    uint kv_len = (p.causal != 0u) ? (p.pos0 + bi + 1u) : p.total_kv_len;
    if (kv_len > p.ctx_cap) {
        kv_len = p.ctx_cap;
    }
    uint chunk = (kv_len + p.n_splits - 1u) / p.n_splits;
    uint t_start = min(split * chunk, kv_len);
    uint t_end = min(t_start + chunk, kv_len);

    float q_val = 0.0f;
    if (valid_d) {
        q_val = q[(ulong(bi) * ulong(p.n_heads) + ulong(head)) * ulong(p.head_dim) + ulong(d)];
    }

    uint gqa_ratio = p.n_heads / p.n_kv_heads;
    uint kvh = head / gqa_ratio;
    float scale = rsqrt(float(p.head_dim));
    uint n_blks = p.head_dim >> 5;
    ulong pos_stride = ulong(p.n_kv_heads) * ulong(n_blks) * 34ul;
    ulong layer_base = ulong(p.layer_idx) * ulong(p.ctx_cap) * pos_stride;
    ulong head_blk_off = (ulong(kvh) * ulong(n_blks) + ulong(d >> 5)) * 34ul;
    ulong q_off = 2ul + ulong(d & 31u);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float o_val = 0.0f;

    uint n_iters = active_group ? (t_end - t_start) : 0u;
    for (uint it = 0u; it < n_iters; ++it) {
        uint t = t_start + it;
        ulong blk_off = layer_base + ulong(t) * pos_stride + head_blk_off;
        float k_val = 0.0f;
        if (valid_d) {
            ushort s_bits = ushort(k_cache[blk_off]) | (ushort(k_cache[blk_off + 1ul]) << 8);
            float d_k = float(as_type<half>(s_bits));
            k_val = float(char(k_cache[blk_off + q_off])) * d_k;
        }
        float w_dot = simd_sum(q_val * k_val);
        if (lane == 0u && sg < 4u) {
            sg_dot[sg] = w_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (sg_dot[0] + sg_dot[1] + sg_dot[2] + sg_dot[3]) * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_new = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
        float p_val = exp(score - m_new);
        l_val = l_val * alpha + p_val;
        float v_val = 0.0f;
        if (valid_d) {
            ushort s_bits = ushort(v_cache[blk_off]) | (ushort(v_cache[blk_off + 1ul]) << 8);
            float d_v = float(as_type<half>(s_bits));
            v_val = float(char(v_cache[blk_off + q_off])) * d_v;
        }
        o_val = o_val * alpha + p_val * v_val;
        m_val = m_new;
    }

    if (!active_group) {
        return;
    }
    ulong part_idx = (ulong(bi) * ulong(p.n_heads) + ulong(head)) * ulong(p.n_splits) + ulong(split);
    if (valid_d) {
        part_o[part_idx * ulong(p.head_dim) + ulong(d)] = o_val;
    }
    if (tid == 0u) {
        part_m[part_idx] = m_val;
        part_l[part_idx] = l_val;
    }
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel_audit::audit_msl_source;

    #[test]
    fn nanbeige_msl_passes_static_audit() {
        let rep = audit_msl_source("nanbeige::msl::SOURCE", SOURCE, Some(ENTRIES));
        assert!(
            rep.is_clean(),
            "MSL audit violations: {:#?}",
            rep.violations
        );
    }
}
