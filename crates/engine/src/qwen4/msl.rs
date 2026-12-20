//! Direct Metal Shading Language (MSL 3.2 / 4.0) compute kernels for
//! **`Qwen4-35B-A3B`** and **`Thulite 35B-A3B`** (`general.architecture = "qwen4exp"`)
//! on Apple Silicon unified memory.
//!
//! Features:
//! - Unified dense & indexed 8-expert Sparse MoE `simd_sum` GEMV across all 15
//!   weight formats (`IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `TQ1_0`,
//!   `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32`)
//! - `IQ4_NL`, `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32`
//!   token embeddings
//! - 4-stream Hyper-Connections, `blk.1` PLE Engram gating & dilated conv1d
//! - Gated DeltaNet with modulo head mapping (`hk = hv % nk`) & sigmoid output gate
//! - QSA block-pooled lightning indexer, interleaved `[q|gate]`, partial IMRoPE,
//!   and sparse/dense online-softmax GQA
//! - Normalized Sylvester `FWHT_1024` / `FWHT_512` (`explicit-post` / `explicit`)
//! - Hot-swap rank-r QSA LoRA & native `blk.40` MTP `eh_concat`
//! - Zero Xcode, zero external crates, compiled with fast-math disabled.
#![forbid(unsafe_code)]
#![allow(clippy::doc_markdown, reason = "MSL kernel names and GPU acronyms")]

/// Declared Metal compute kernel entry names in [`SOURCE`], in exact source order.
pub const ENTRIES: &[&str] = &[
    // Unified dense & indexed Sparse MoE GEMV (15 formats)
    "q4m_moe_iq2xs_gemv_f32",
    "q4m_moe_iq2s_gemv_f32",
    "q4m_moe_iq3xxs_gemv_f32",
    "q4m_moe_iq3s_gemv_f32",
    "q4m_moe_iq4xs_gemv_f32",
    "q4m_moe_tq1_gemv_f32",
    "q4m_moe_q2k_gemv_f32",
    "q4m_moe_q3k_gemv_f32",
    "q4m_moe_q4k_gemv_f32",
    "q4m_moe_q5k_gemv_f32",
    "q4m_moe_q6k_gemv_f32",
    "q4m_moe_q8_0_gemv_f32",
    "q4m_moe_f16_gemv_f32",
    "q4m_moe_bf16_gemv_f32",
    "q4m_moe_f32_gemv_f32",
    // Token embeddings
    "q4m_embed_iq4nl_f32",
    "q4m_embed_f32",
    // Hyper-Connections & PLE Engram
    "q4m_hc_init_f32",
    "q4m_hc_norm_f32",
    "q4m_hc_split_silu_f32",
    "q4m_hc_pre_gated_f32",
    "q4m_hc_post_combine_f32",
    "q4m_ple_gate_val_f32",
    "q4m_ple_dilated_conv_add_f32",
    // Gated DeltaNet (modulo hk = hv % nk, sigmoid gate)
    "q4m_gdn_conv_silu_f32",
    "q4m_gdn_qk_l2norm_f32",
    "q4m_gdn_alpha_beta_decay_f32",
    "q4m_gdn_step_f32",
    "q4m_gdn_norm_sigmoid_f32",
    // QSA sparse attention + lightning indexer
    "q4m_qsa_qgate_k_rope_kv_f32",
    "q4m_qsa_idx_pool_k_f32",
    "q4m_qsa_idx_q_norm_rope_f32",
    "q4m_qsa_idx_score_f32",
    "q4m_qsa_attn_gated_f32",
    // Sparse MoE router, SwiGLU, combine, FWHT, LoRA, MTP, Argmax
    "q4m_moe_router_topk_softmax_f32",
    "q4m_moe_swiglu_f32",
    "q4m_moe_combine_shexp_f32",
    "q4m_fwht_mode_f32",
    "q4m_lora_a_f32",
    "q4m_lora_b_add_f32",
    "q4m_mtp_eh_concat_f32",
    "q4m_argmax_stage1_f32",
    "q4m_argmax_stage2_f32",
    "q4m_copy_words_f32",
    // Bit-exact batched quantized dense GEMM (B <= 8, identical FMA order to B=1 GEMV)
    "q4m_q4k_gemm_exact_f32",
    "q4m_q5k_gemm_exact_f32",
    "q4m_q6k_gemm_exact_f32",
    "q4m_q8_0_gemm_exact_f32",
];

/// Metal Shading Language source for all 48 `Qwen4-35B-A3B` / `Thulite 35B-A3B` kernels.
pub const SOURCE: &str = r"#include <metal_stdlib>
using namespace metal;

struct Q4MoeParams {
    uint rows;
    uint cols;
    uint estride;
    uint is_down;
};

struct Q4EmbedParams {
    uint vocab;
    uint hidden;
    uint tok_id;
};

struct Q4HcNormParams {
    uint hidden;
    uint hc;
    float eps;
};

struct Q4HcSplitParams {
    uint lo_dim;
    uint hc;
    float inv_hc;
};

struct Q4HcPreParams {
    uint hidden;
    uint hc;
    float inv_hc;
};

struct Q4HcPostParams {
    uint hidden;
    uint hc;
};

struct Q4PleConvParams {
    uint ch;
    uint kern;
    uint dil;
};

struct Q4GdnConvParams {
    uint channels;
    uint keep;
};

struct Q4GdnL2Params {
    uint heads;
    uint dim;
    float eps;
    float scale;
};

struct Q4GdnStepParams {
    uint nk;
    uint nv;
    uint dim;
};

struct Q4GdnNormParams {
    uint nv;
    uint dim;
    float eps;
};

struct Q4QsaRopeKvParams {
    uint nh;
    uint nkv;
    uint hd;
    uint rope_dim;
    uint pos;
    float eps;
};

struct Q4IdxPoolParams {
    uint dim;
    uint kpool;
    uint bidx;
    uint rope_dim;
    float eps;
};

struct Q4IdxQRopeParams {
    uint nh;
    uint dim;
    uint rope_dim;
    float eps;
};

struct Q4IdxScoreParams {
    uint nh;
    uint dim;
    uint n_blocks;
    float scale;
};

struct Q4QsaAttnParams {
    uint n_attend;
    uint nh;
    uint nkv;
    uint hd;
    float scale;
    uint use_sel;
};

struct Q4RouterParams {
    uint n_exp;
    uint top_k;
};

struct Q4CombineParams {
    uint hidden;
    uint top_k;
    uint has_shexp;
    float w_scale;
};

struct Q4FwhtParams {
    uint k;
    uint batch;
    uint block_sz;
    uint flags;
};

struct Q4LoraParams {
    uint in_dim;
    uint out_dim;
    uint rank;
    float scale;
};

inline float q4_f16_le(const device uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

inline float q4_bf16_le(const device uchar* p) {
    uint bits = (uint(p[0]) | (uint(p[1]) << 8)) << 16;
    return as_type<float>(bits);
}

inline float q4_sigmoid(float x) {
    return 1.0f / (1.0f + exp(clamp(-x, -88.0f, 88.0f)));
}

inline float q4_silu(float x) {
    return x * q4_sigmoid(x);
}

// ---------------------------------------------------------------------------
// 1..15) Unified dense & indexed Sparse MoE GEMV (grid = (rows, top_k, 1), TG = 32)
// ---------------------------------------------------------------------------

kernel void q4m_moe_iq2xs_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device ulong* iq2xs_grid [[buffer(4)]],
    const device uchar* ksigns [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    ulong nb = p.cols >> 8;
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * nb * 74UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint half_s = l >> 1;
    float acc = 0.0f;
    for (uint blk = 0; blk < uint(nb); ++blk) {
        const device uchar* b = w_row + ulong(blk) * 74UL;
        float d = q4_f16_le(b);
        uchar sc_b = b[66 + ib32];
        uint sc = half_s ? (uint(sc_b) >> 4) : (uint(sc_b) & 15u);
        float dl = d * (0.5f + float(sc)) * 0.25f;
        uint q16 = uint(b[2 + 2 * lane]) | (uint(b[3 + 2 * lane]) << 8);
        ulong g = iq2xs_grid[q16 & 511u];
        uchar signs = ksigns[q16 >> 9];
        const device float* xp = x_in + (blk << 8) + (lane << 3);
        float sub = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            float gv = float((g >> (8u * j)) & 255UL);
            if ((signs >> j) & 1u) gv = -gv;
            sub = fma(gv, xp[j], sub);
        }
        acc = fma(dl, sub, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_iq2s_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device ulong* iq2s_grid [[buffer(4)]],
    const device uchar* unused_b [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)unused_b;
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    ulong nb = p.cols >> 8;
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * nb * 82UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint half_s = l >> 1;
    uint qh_shift = 8u - 2u * l;
    float acc = 0.0f;
    for (uint blk = 0; blk < uint(nb); ++blk) {
        const device uchar* b = w_row + ulong(blk) * 82UL;
        float d = q4_f16_le(b);
        uchar sc_b = b[74 + ib32];
        uint sc = half_s ? (uint(sc_b) >> 4) : (uint(sc_b) & 15u);
        float dl = d * (0.5f + float(sc)) * 0.25f;
        uint qs = uint(b[2 + lane]);
        uchar signs = b[34 + lane];
        uint qh = uint(b[66 + ib32]);
        uint gidx = qs | ((qh << qh_shift) & 0x300u);
        ulong g = iq2s_grid[gidx];
        const device float* xp = x_in + (blk << 8) + (lane << 3);
        float sub = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            float gv = float((g >> (8u * j)) & 255UL);
            if ((signs >> j) & 1u) gv = -gv;
            sub = fma(gv, xp[j], sub);
        }
        acc = fma(dl, sub, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_iq3xxs_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device uint* iq3xxs_grid [[buffer(4)]],
    const device uchar* ksigns [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    ulong nb = p.cols >> 8;
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * nb * 98UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float acc = 0.0f;
    for (uint blk = 0; blk < uint(nb); ++blk) {
        const device uchar* b = w_row + ulong(blk) * 98UL;
        float d = q4_f16_le(b);
        const device uchar* ap = b + 66 + 4 * ib32;
        uint aux = uint(ap[0]) | (uint(ap[1]) << 8) | (uint(ap[2]) << 16) | (uint(ap[3]) << 24);
        float db = d * (0.5f + float(aux >> 28)) * 0.5f;
        uchar signs = ksigns[(aux >> (7u * l)) & 127u];
        uint g1 = iq3xxs_grid[b[2 + 2 * lane]];
        uint g2 = iq3xxs_grid[b[3 + 2 * lane]];
        const device float* xp = x_in + (blk << 8) + (lane << 3);
        float sub = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            float v1 = float((g1 >> (8u * j)) & 255u);
            if ((signs >> j) & 1u) v1 = -v1;
            sub = fma(v1, xp[j], sub);
            float v2 = float((g2 >> (8u * j)) & 255u);
            if ((signs >> (j + 4u)) & 1u) v2 = -v2;
            sub = fma(v2, xp[j + 4u], sub);
        }
        acc = fma(db, sub, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_iq3s_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device uint* iq3s_grid [[buffer(4)]],
    const device uchar* unused_b [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)unused_b;
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    ulong nb = p.cols >> 8;
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * nb * 110UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float acc = 0.0f;
    for (uint blk = 0; blk < uint(nb); ++blk) {
        const device uchar* b = w_row + ulong(blk) * 110UL;
        float d = q4_f16_le(b);
        uchar sc_b = b[106 + (ib32 >> 1)];
        uint sc = (ib32 & 1u) ? (uint(sc_b) >> 4) : (uint(sc_b) & 15u);
        float db = d * float(1u + 2u * sc);
        uint qh = uint(b[66 + ib32]);
        uchar signs = b[74 + lane];
        uint i1 = uint(b[2 + 2 * lane]) | ((qh << (8u - 2u * l)) & 256u);
        uint i2 = uint(b[3 + 2 * lane]) | ((qh << (7u - 2u * l)) & 256u);
        uint g1 = iq3s_grid[i1];
        uint g2 = iq3s_grid[i2];
        const device float* xp = x_in + (blk << 8) + (lane << 3);
        float sub = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            float v1 = float((g1 >> (8u * j)) & 255u);
            if ((signs >> j) & 1u) v1 = -v1;
            sub = fma(v1, xp[j], sub);
            float v2 = float((g2 >> (8u * j)) & 255u);
            if ((signs >> (j + 4u)) & 1u) v2 = -v2;
            sub = fma(v2, xp[j + 4u], sub);
        }
        acc = fma(db, sub, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_iq4xs_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device char* kvalues [[buffer(4)]],
    const device uchar* unused_b [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)unused_b;
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    ulong nb = p.cols >> 8;
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * nb * 136UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    uint ib = lane >> 2;
    uint sub = lane & 3u;
    float acc = 0.0f;
    for (uint blk = 0; blk < uint(nb); ++blk) {
        const device uchar* b = w_row + ulong(blk) * 136UL;
        float d = q4_f16_le(b);
        uint sh = uint(b[2]) | (uint(b[3]) << 8);
        uint sl = (uint(b[4 + (ib >> 1)]) >> (4u * (ib & 1u))) & 15u;
        uint ls = sl | (((sh >> (2u * ib)) & 3u) << 4);
        float dl = d * float(int(ls) - 32);
        const device uchar* qp = b + 8 + ib * 16 + sub * 4;
        const device float* xp = x_in + (blk << 8) + ib * 32 + sub * 4;
        float s = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            uchar q = qp[j];
            s = fma(float(kvalues[q & 15u]), xp[j], s);
            s = fma(float(kvalues[q >> 4]), xp[j + 16u], s);
        }
        acc = fma(dl, s, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_tq1_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device uchar* unused_a [[buffer(4)]],
    const device uchar* unused_b [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)unused_a;
    (void)unused_b;
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    ulong nb = p.cols >> 8;
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * nb * 54UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    float acc = 0.0f;
    for (uint blk = 0; blk < uint(nb); ++blk) {
        const device uchar* b = w_row + ulong(blk) * 54UL;
        float d = q4_f16_le(b + 52);
        const device float* xp = x_in + (blk << 8);
        float sub = 0.0f;
        // qs[0..48]: 32-lane groups of 5 trits (0..240)
        // Group 0: bytes 0..31 -> 160 trits; lane covers byte lane at trits (j*32 + lane)
        uint q0 = uint(b[lane]);
        uint p0 = 1u;
        for (uint j = 0; j < 5; ++j) {
            uint xi = (q0 * p0) & 255u;
            int trit = int((xi * 3u) >> 8) - 1;
            sub = fma(float(trit), xp[j * 32u + lane], sub);
            p0 *= 3u;
        }
        // Group 1: bytes 32..47 -> 80 trits (lane < 16)
        if (lane < 16u) {
            uint q1 = uint(b[32u + lane]);
            uint p1 = 1u;
            for (uint j = 0; j < 5; ++j) {
                uint xi = (q1 * p1) & 255u;
                int trit = int((xi * 3u) >> 8) - 1;
                sub = fma(float(trit), xp[160u + j * 16u + lane], sub);
                p1 *= 3u;
            }
        }
        // qh[0..3]: 4 bytes -> 16 trits (lane < 16)
        if (lane < 16u) {
            uint qh_b = uint(b[48u + (lane & 3u)]);
            uint pow_t = 1u;
            uint s_idx = lane >> 2;
            for (uint k = 0; k < s_idx; ++k) pow_t *= 3u;
            uint xi = (qh_b * pow_t) & 255u;
            int trit = int((xi * 3u) >> 8) - 1;
            sub = fma(float(trit), xp[240u + lane], sub);
        }
        acc = fma(d, sub, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_q2k_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device uchar* unused_a [[buffer(4)]],
    const device uchar* unused_b [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)unused_a;
    (void)unused_b;
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    ulong nb = p.cols >> 8;
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * nb * 84UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    uint half_b = lane >> 4;   // 0 or 1 (128 elems each)
    uint l16 = lane & 15u;     // 0..15 within 16-elem subblock
    float acc = 0.0f;
    for (uint blk = 0; blk < uint(nb); ++blk) {
        const device uchar* b = w_row + ulong(blk) * 84UL;
        float d = q4_f16_le(b + 80);
        float dmin = q4_f16_le(b + 82);
        const device uchar* q = b + 16 + half_b * 32;
        const device float* xp = x_in + (blk << 8) + half_b * 128;
        uint is_base = half_b * 8u;
        for (uint j = 0; j < 4; ++j) {
            uint sh = 2u * j;
            uchar s0 = b[is_base + 2u * j];
            float dl0 = d * float(s0 & 15u);
            float ml0 = dmin * float(s0 >> 4);
            float w0 = dl0 * float((q[l16] >> sh) & 3u) - ml0;
            acc = fma(w0, xp[32u * j + l16], acc);

            uchar s1 = b[is_base + 2u * j + 1u];
            float dl1 = d * float(s1 & 15u);
            float ml1 = dmin * float(s1 >> 4);
            float w1 = dl1 * float((q[16u + l16] >> sh) & 3u) - ml1;
            acc = fma(w1, xp[32u * j + 16u + l16], acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_q3k_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device uchar* unused_a [[buffer(4)]],
    const device uchar* unused_b [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)unused_a;
    (void)unused_b;
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    ulong nb = p.cols >> 8;
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * nb * 110UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    uint half_b = lane >> 4;
    uint l16 = lane & 15u;
    float acc = 0.0f;
    for (uint blk = 0; blk < uint(nb); ++blk) {
        const device uchar* b = w_row + ulong(blk) * 110UL;
        float d_all = q4_f16_le(b + 108);
        // Unpack 16 6-bit scales from b[96..108]
        uint a0 = uint(b[96]) | (uint(b[97]) << 8) | (uint(b[98]) << 16) | (uint(b[99]) << 24);
        uint a1 = uint(b[100]) | (uint(b[101]) << 8) | (uint(b[102]) << 16) | (uint(b[103]) << 24);
        uint a2 = uint(b[104]) | (uint(b[105]) << 8) | (uint(b[106]) << 16) | (uint(b[107]) << 24);
        const uint kmask1 = 0x03030303u;
        const uint kmask2 = 0x0f0f0f0fu;
        uint aux[4];
        aux[0] = (a0 & kmask2) | (((a2 >> 0) & kmask1) << 4);
        aux[1] = (a1 & kmask2) | (((a2 >> 2) & kmask1) << 4);
        aux[2] = ((a0 >> 4) & kmask2) | (((a2 >> 4) & kmask1) << 4);
        aux[3] = ((a1 >> 4) & kmask2) | (((a2 >> 6) & kmask1) << 4);

        const device uchar* q = b + 32 + half_b * 32;
        const device float* xp = x_in + (blk << 8) + half_b * 128;
        uint is_base = half_b * 8u;
        for (uint j = 0; j < 4; ++j) {
            uint sh = 2u * j;
            uint m = 1u << (half_b * 4u + j);
            uint is0 = is_base + 2u * j;
            int sc0 = int((aux[is0 >> 2] >> (8u * (is0 & 3u))) & 255u) - 32;
            float dl0 = d_all * float(sc0);
            int q0 = int((q[l16] >> sh) & 3u) - ((b[l16] & m) ? 0 : 4);
            acc = fma(dl0 * float(q0), xp[32u * j + l16], acc);

            uint is1 = is0 + 1u;
            int sc1 = int((aux[is1 >> 2] >> (8u * (is1 & 3u))) & 255u) - 32;
            float dl1 = d_all * float(sc1);
            int q1 = int((q[16u + l16] >> sh) & 3u) - ((b[16u + l16] & m) ? 0 : 4);
            acc = fma(dl1 * float(q1), xp[32u * j + 16u + l16], acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_q4k_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device uchar* unused_a [[buffer(4)]],
    const device uchar* unused_b [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)unused_a;
    (void)unused_b;
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    ulong nb = p.cols >> 8;
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * nb * 144UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    float acc = 0.0f;
    for (uint blk = 0; blk < uint(nb); ++blk) {
        const device uchar* b = w_row + ulong(blk) * 144UL;
        float d = q4_f16_le(b);
        float dmin = q4_f16_le(b + 2);
        const device uchar* sc = b + 4;
        const device uchar* qs = b + 16;
        const device float* xp = x_in + (blk << 8);
        for (uint j = 0; j < 4; ++j) {
            uint is0 = 2u * j;
            uint is1 = is0 + 1u;
            uint s0 = (is0 < 4u) ? (sc[is0] & 63u) : ((sc[is0 + 4u] & 15u) | ((sc[is0 - 4u] >> 6) << 4));
            uint m0 = (is0 < 4u) ? (sc[is0 + 4u] & 63u) : ((sc[is0 + 4u] >> 4) | ((sc[is0] >> 6) << 4));
            uint s1 = (is1 < 4u) ? (sc[is1] & 63u) : ((sc[is1 + 4u] & 15u) | ((sc[is1 - 4u] >> 6) << 4));
            uint m1 = (is1 < 4u) ? (sc[is1 + 4u] & 63u) : ((sc[is1 + 4u] >> 4) | ((sc[is1] >> 6) << 4));
            uchar q = qs[j * 32u + lane];
            float v0 = d * float(s0) * float(q & 15u) - dmin * float(m0);
            float v1 = d * float(s1) * float(q >> 4) - dmin * float(m1);
            acc = fma(v0, xp[j * 64u + lane], acc);
            acc = fma(v1, xp[j * 64u + 32u + lane], acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_q5k_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device uchar* unused_a [[buffer(4)]],
    const device uchar* unused_b [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)unused_a;
    (void)unused_b;
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    ulong nb = p.cols >> 8;
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * nb * 176UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    float acc = 0.0f;
    for (uint blk = 0; blk < uint(nb); ++blk) {
        const device uchar* b = w_row + ulong(blk) * 176UL;
        float d = q4_f16_le(b);
        float dmin = q4_f16_le(b + 2);
        const device uchar* sc = b + 4;
        const device uchar* qh = b + 16;
        const device uchar* qs = b + 48;
        const device float* xp = x_in + (blk << 8);
        uchar hb = qh[lane];
        for (uint j = 0; j < 4; ++j) {
            uint is0 = 2u * j;
            uint is1 = is0 + 1u;
            uint s0 = (is0 < 4u) ? (sc[is0] & 63u) : ((sc[is0 + 4u] & 15u) | ((sc[is0 - 4u] >> 6) << 4));
            uint m0 = (is0 < 4u) ? (sc[is0 + 4u] & 63u) : ((sc[is0 + 4u] >> 4) | ((sc[is0] >> 6) << 4));
            uint s1 = (is1 < 4u) ? (sc[is1] & 63u) : ((sc[is1 + 4u] & 15u) | ((sc[is1 - 4u] >> 6) << 4));
            uint m1 = (is1 < 4u) ? (sc[is1 + 4u] & 63u) : ((sc[is1 + 4u] >> 4) | ((sc[is1] >> 6) << 4));
            uchar q = qs[j * 32u + lane];
            uint q0 = (q & 15u) + (((hb >> (2u * j)) & 1u) ? 16u : 0u);
            uint q1 = (q >> 4) + (((hb >> (2u * j + 1u)) & 1u) ? 16u : 0u);
            float v0 = d * float(s0) * float(q0) - dmin * float(m0);
            float v1 = d * float(s1) * float(q1) - dmin * float(m1);
            acc = fma(v0, xp[j * 64u + lane], acc);
            acc = fma(v1, xp[j * 64u + 32u + lane], acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_q6k_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device uchar* unused_a [[buffer(4)]],
    const device uchar* unused_b [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)unused_a;
    (void)unused_b;
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    ulong nb = p.cols >> 8;
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * nb * 210UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    uint is = lane >> 4; // 0 or 1
    float acc = 0.0f;
    for (uint blk = 0; blk < uint(nb); ++blk) {
        const device uchar* b = w_row + ulong(blk) * 210UL;
        float d = q4_f16_le(b + 208);
        const device float* xp = x_in + (blk << 8);
        for (uint h = 0; h < 2; ++h) {
            const device uchar* ql = b + h * 64u;
            const device uchar* qh = b + 128u + h * 32u;
            const device char* sc = (const device char*)(b + 192u + h * 8u);
            const device float* yh = xp + h * 128u;
            uchar qh_v = qh[lane];
            int q1 = int((ql[lane] & 15u) | (((qh_v >> 0) & 3u) << 4)) - 32;
            int q2 = int((ql[lane + 32u] & 15u) | (((qh_v >> 2) & 3u) << 4)) - 32;
            int q3 = int((ql[lane] >> 4) | (((qh_v >> 4) & 3u) << 4)) - 32;
            int q4 = int((ql[lane + 32u] >> 4) | (((qh_v >> 6) & 3u) << 4)) - 32;
            acc = fma(d * float(sc[is + 0u]) * float(q1), yh[lane], acc);
            acc = fma(d * float(sc[is + 2u]) * float(q2), yh[lane + 32u], acc);
            acc = fma(d * float(sc[is + 4u]) * float(q3), yh[lane + 64u], acc);
            acc = fma(d * float(sc[is + 6u]) * float(q4), yh[lane + 96u], acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_q8_0_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device uchar* unused_a [[buffer(4)]],
    const device uchar* unused_b [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)unused_a;
    (void)unused_b;
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    ulong nb = p.cols >> 5;
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * nb * 34UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    float acc = 0.0f;
    for (uint blk = 0; blk < uint(nb); ++blk) {
        const device uchar* b = w_row + ulong(blk) * 34UL;
        float d = q4_f16_le(b);
        char q = as_type<char>(b[2 + lane]);
        acc = fma(d * float(q), x_in[(blk << 5) + lane], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_f16_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device uchar* unused_a [[buffer(4)]],
    const device uchar* unused_b [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)unused_a;
    (void)unused_b;
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * ulong(p.cols) * 2UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    float acc = 0.0f;
    for (uint c = lane; c < p.cols; c += 32u) {
        acc = fma(q4_f16_le(w_row + ulong(c) * 2UL), x_in[c], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_bf16_gemv_f32(
    const device uchar* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device uchar* unused_a [[buffer(4)]],
    const device uchar* unused_b [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)unused_a;
    (void)unused_b;
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    const device uchar* w_row = w + ulong(eid) * ulong(p.estride) + ulong(row) * ulong(p.cols) * 2UL;
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    float acc = 0.0f;
    for (uint c = lane; c < p.cols; c += 32u) {
        acc = fma(q4_bf16_le(w_row + ulong(c) * 2UL), x_in[c], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

kernel void q4m_moe_f32_gemv_f32(
    const device float* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device uint* ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    const device uchar* unused_a [[buffer(4)]],
    const device uchar* unused_b [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    (void)unused_a;
    (void)unused_b;
    uint row = tgid.x;
    uint slot = tgid.y;
    if (row >= p.rows) return;
    uint eid = ids[slot];
    const device uchar* wb = (const device uchar*)w + ulong(eid) * ulong(p.estride);
    const device float* w_row = (const device float*)wb + ulong(row) * ulong(p.cols);
    const device float* x_in = p.is_down ? (x + ulong(slot) * ulong(p.cols)) : x;

    float acc = 0.0f;
    for (uint c = lane; c < p.cols; c += 32u) {
        acc = fma(w_row[c], x_in[c], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[slot * p.rows + row] = acc;
}

// ---------------------------------------------------------------------------
// 16..17) Token embeddings
// ---------------------------------------------------------------------------

kernel void q4m_embed_iq4nl_f32(
    const device uchar* w [[buffer(0)]],
    device float* out [[buffer(1)]],
    const device char* kvalues [[buffer(2)]],
    constant Q4EmbedParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.hidden) return;
    uint tok = (p.tok_id < p.vocab) ? p.tok_id : 0u;
    uint bpr = p.hidden >> 5;
    uint blk = gid >> 5;
    uint off = gid & 31u;
    const device uchar* b = w + (ulong(tok) * ulong(bpr) + ulong(blk)) * 18UL;
    float d = q4_f16_le(b);
    uchar q = b[2 + (off & 15u)];
    uint nib = (off < 16u) ? (uint(q) & 15u) : (uint(q) >> 4);
    out[gid] = d * float(kvalues[nib]);
}

kernel void q4m_embed_f32(
    const device float* w [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant Q4EmbedParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.hidden) return;
    uint tok = (p.tok_id < p.vocab) ? p.tok_id : 0u;
    out[gid] = w[ulong(tok) * ulong(p.hidden) + ulong(gid)];
}

// ---------------------------------------------------------------------------
// 18..24) Hyper-Connections & PLE Engram
// ---------------------------------------------------------------------------

kernel void q4m_hc_init_f32(
    const device float* emb [[buffer(0)]],
    device float* res [[buffer(1)]],
    constant Q4HcPostParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint tot = p.hidden * p.hc;
    if (gid >= tot) return;
    res[gid] = emb[gid % p.hidden];
}

kernel void q4m_hc_norm_f32(
    const device float* inp [[buffer(0)]],
    const device float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Q4HcNormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_w[8];
    uint c = tgid;
    float ss = 0.0f;
    if (c < p.hc) {
        const device float* src = inp + ulong(c) * ulong(p.hidden);
        for (uint j = tid; j < p.hidden; j += 256u) {
            float v = src[j];
            ss = fma(v, v, ss);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0) s_w[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
    if (c >= p.hc) return;
    float inv = rsqrt(tot / float(p.hidden) + p.eps);
    const device float* src = inp + ulong(c) * ulong(p.hidden);
    const device float* wt = w + ulong(c) * ulong(p.hidden);
    device float* dst = out + ulong(c) * ulong(p.hidden);
    for (uint j = tid; j < p.hidden; j += 256u) {
        dst[j] = src[j] * inv * wt[j];
    }
}

kernel void q4m_hc_split_silu_f32(
    const device float* inp [[buffer(0)]],
    device float* lo_out [[buffer(1)]],
    device float* inj_out [[buffer(2)]],
    constant Q4HcSplitParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint tot = p.lo_dim + p.hc;
    if (gid >= tot) return;
    float v = inp[gid] * p.inv_hc;
    if (gid < p.lo_dim) {
        lo_out[gid] = q4_silu(v);
    } else {
        inj_out[gid - p.lo_dim] = v;
    }
}

kernel void q4m_hc_pre_gated_f32(
    const device float* xn [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Q4HcPreParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.hidden) return;
    float sum = 0.0f;
    for (uint c = 0; c < p.hc; ++c) {
        uint idx = c * p.hidden + gid;
        sum = fma(xn[idx], q4_sigmoid(gate[idx]), sum);
    }
    out[gid] = sum * p.inv_hc;
}

kernel void q4m_hc_post_combine_f32(
    device float* res [[buffer(0)]],
    const device float* blk [[buffer(1)]],
    const device float* inj [[buffer(2)]],
    constant Q4HcPostParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint c = gid.y;
    if (j >= p.hidden || c >= p.hc) return;
    float w = 2.0f * q4_sigmoid(inj[c]);
    uint idx = c * p.hidden + j;
    res[idx] = fma(blk[j], w, res[idx]);
}

kernel void q4m_ple_gate_val_f32(
    const device float* key_n [[buffer(0)]],
    const device float* qry_n [[buffer(1)]],
    const device float* val [[buffer(2)]],
    device float* gated [[buffer(3)]],
    constant Q4HcPostParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_w[8];
    uint c = tgid;
    float dot = 0.0f;
    if (c < p.hc) {
        const device float* k = key_n + ulong(c) * ulong(p.hidden);
        const device float* q = qry_n + ulong(c) * ulong(p.hidden);
        for (uint j = tid; j < p.hidden; j += 256u) {
            dot = fma(k[j], q[j], dot);
        }
    }
    dot = simd_sum(dot);
    if (lane == 0) s_w[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
    if (c >= p.hc) return;
    float s = tot * rsqrt(float(p.hidden));
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float g = q4_sigmoid(sgn * sqrt(max(fabs(s), 1e-6f)));
    device float* dst = gated + ulong(c) * ulong(p.hidden);
    for (uint j = tid; j < p.hidden; j += 256u) {
        dst[j] = val[j] * g;
    }
}

kernel void q4m_ple_dilated_conv_add_f32(
    const device float* inp [[buffer(0)]],
    device float* hist [[buffer(1)]],
    const device float* w [[buffer(2)]],
    const device float* gated [[buffer(3)]],
    device float* res [[buffer(4)]],
    constant Q4PleConvParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.ch) return;
    uint km1 = p.kern - 1u;
    uint hlen = km1 * p.dil;
    const device float* wrow = w + ulong(gid) * ulong(p.kern);
    float acc = 0.0f;
    for (uint k = 0; k < km1; ++k) {
        acc = fma(hist[(k * p.dil) * p.ch + gid], wrow[k], acc);
    }
    float cur = inp[gid];
    acc = fma(cur, wrow[km1], acc);
    res[gid] += gated[gid] + q4_silu(acc);
    if (hlen > 0u) {
        for (uint t = 0; t + 1u < hlen; ++t) {
            hist[t * p.ch + gid] = hist[(t + 1u) * p.ch + gid];
        }
        hist[(hlen - 1u) * p.ch + gid] = cur;
    }
}

// ---------------------------------------------------------------------------
// 25..29) Gated DeltaNet (modulo hk = hv % nk, sigmoid output gate)
// ---------------------------------------------------------------------------

kernel void q4m_gdn_conv_silu_f32(
    const device float* inp [[buffer(0)]],
    device float* hist [[buffer(1)]],
    const device float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Q4GdnConvParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.channels) return;
    uint ksz = p.keep + 1u;
    const device float* wrow = w + ulong(gid) * ulong(ksz);
    float acc = 0.0f;
    for (uint tap = 0; tap < p.keep; ++tap) {
        acc = fma(hist[tap * p.channels + gid], wrow[tap], acc);
    }
    float cur = inp[gid];
    acc = fma(cur, wrow[p.keep], acc);
    out[gid] = q4_silu(acc);
    if (p.keep > 0u) {
        for (uint tap = 0; tap + 1u < p.keep; ++tap) {
            hist[tap * p.channels + gid] = hist[(tap + 1u) * p.channels + gid];
        }
        hist[(p.keep - 1u) * p.channels + gid] = cur;
    }
}

kernel void q4m_gdn_qk_l2norm_f32(
    const device float* inp [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant Q4GdnL2Params& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    if (tgid >= p.heads) return;
    const device float* src = inp + ulong(tgid) * ulong(p.dim);
    device float* dst = out + ulong(tgid) * ulong(p.dim);
    float ss = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) {
        float v = src[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    float factor = p.scale * rsqrt(ss + p.eps);
    for (uint i = lane; i < p.dim; i += 32u) {
        dst[i] = src[i] * factor;
    }
}

kernel void q4m_gdn_alpha_beta_decay_f32(
    const device float* ba [[buffer(0)]],
    const device float* dt_bias [[buffer(1)]],
    const device float* ssm_a [[buffer(2)]],
    device float* beta_out [[buffer(3)]],
    device float* decay_out [[buffer(4)]],
    constant uint& nv [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= nv) return;
    beta_out[gid] = q4_sigmoid(ba[gid]);
    float x = ba[nv + gid] + dt_bias[gid];
    float sp = (x > 20.0f) ? x : log(1.0f + exp(clamp(x, -88.0f, 20.0f)));
    decay_out[gid] = exp(clamp(sp * ssm_a[gid], -88.0f, 88.0f));
}

kernel void q4m_gdn_step_f32(
    device float* state [[buffer(0)]],
    const device float* q [[buffer(1)]],
    const device float* k [[buffer(2)]],
    const device float* v [[buffer(3)]],
    const device float* decay [[buffer(4)]],
    const device float* beta [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant Q4GdnStepParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint hv = tgid.y;
    if (hv >= p.nv || row >= p.dim) return;
    uint hk = hv % p.nk;
    float g = decay[hv];
    float b = beta[hv];
    float vv = v[hv * p.dim + row];
    const device float* qh = q + ulong(hk) * ulong(p.dim);
    const device float* kh = k + ulong(hk) * ulong(p.dim);
    device float* srow = state + (ulong(hv) * ulong(p.dim) + ulong(row)) * ulong(p.dim);

    float pred = 0.0f;
    for (uint c = lane; c < p.dim; c += 32u) {
        float sc = srow[c] * g;
        srow[c] = sc;
        pred = fma(sc, kh[c], pred);
    }
    pred = simd_sum(pred);
    float delta = (vv - pred) * b;

    float out_v = 0.0f;
    for (uint c = lane; c < p.dim; c += 32u) {
        float sc = fma(kh[c], delta, srow[c]);
        srow[c] = sc;
        out_v = fma(sc, qh[c], out_v);
    }
    out_v = simd_sum(out_v);
    if (lane == 0) y[hv * p.dim + row] = out_v;
}

kernel void q4m_gdn_norm_sigmoid_f32(
    const device float* y [[buffer(0)]],
    const device float* z [[buffer(1)]],
    const device float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Q4GdnNormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    if (tgid >= p.nv) return;
    const device float* ys = y + ulong(tgid) * ulong(p.dim);
    const device float* zs = z + ulong(tgid) * ulong(p.dim);
    device float* dst = out + ulong(tgid) * ulong(p.dim);
    float ss = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) {
        float v = ys[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    float inv = rsqrt(ss / float(p.dim) + p.eps);
    for (uint i = lane; i < p.dim; i += 32u) {
        dst[i] = ys[i] * inv * w[i] * q4_sigmoid(zs[i]);
    }
}

// ---------------------------------------------------------------------------
// 30..34) QSA Attention & Block-Pooled Lightning Indexer
// ---------------------------------------------------------------------------

kernel void q4m_qsa_qgate_k_rope_kv_f32(
    const device float* qg [[buffer(0)]],
    const device float* k_in [[buffer(1)]],
    const device float* v_in [[buffer(2)]],
    const device float* q_norm [[buffer(3)]],
    const device float* k_norm [[buffer(4)]],
    const device float* rope_cs [[buffer(5)]],
    device float* q_out [[buffer(6)]],
    device float* gate_out [[buffer(7)]],
    device half* k_cache [[buffer(8)]],
    device half* v_cache [[buffer(9)]],
    constant Q4QsaRopeKvParams& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    uint half_r = p.rope_dim >> 1;
    if (tgid < p.nh) {
        uint h = tgid;
        const device float* sq = qg + ulong(h) * ulong(2u * p.hd);
        const device float* sg = sq + p.hd;
        device float* dq = q_out + ulong(h) * ulong(p.hd);
        device float* dg = gate_out + ulong(h) * ulong(p.hd);
        float ss = 0.0f;
        for (uint i = lane; i < p.hd; i += 32u) {
            float v = sq[i];
            ss = fma(v, v, ss);
            dg[i] = sg[i];
        }
        ss = simd_sum(ss);
        float inv = rsqrt(ss / float(p.hd) + p.eps);
        for (uint i = lane; i < half_r; i += 32u) {
            float x0 = sq[i] * inv * q_norm[i];
            float x1 = sq[i + half_r] * inv * q_norm[i + half_r];
            float c = rope_cs[2u * i];
            float s = rope_cs[2u * i + 1u];
            dq[i] = x0 * c - x1 * s;
            dq[i + half_r] = x0 * s + x1 * c;
        }
        for (uint i = p.rope_dim + lane; i < p.hd; i += 32u) {
            dq[i] = sq[i] * inv * q_norm[i];
        }
    } else if (tgid < p.nh + p.nkv) {
        uint kh = tgid - p.nh;
        const device float* sk = k_in + ulong(kh) * ulong(p.hd);
        const device float* sv = v_in + ulong(kh) * ulong(p.hd);
        ulong off = (ulong(p.pos) * ulong(p.nkv) + ulong(kh)) * ulong(p.hd);
        device half* dk = k_cache + off;
        device half* dv = v_cache + off;
        float ss = 0.0f;
        for (uint i = lane; i < p.hd; i += 32u) {
            float v = sk[i];
            ss = fma(v, v, ss);
            dv[i] = half(sv[i]);
        }
        ss = simd_sum(ss);
        float inv = rsqrt(ss / float(p.hd) + p.eps);
        for (uint i = lane; i < half_r; i += 32u) {
            float x0 = sk[i] * inv * k_norm[i];
            float x1 = sk[i + half_r] * inv * k_norm[i + half_r];
            float c = rope_cs[2u * i];
            float s = rope_cs[2u * i + 1u];
            dk[i] = half(x0 * c - x1 * s);
            dk[i + half_r] = half(x0 * s + x1 * c);
        }
        for (uint i = p.rope_dim + lane; i < p.hd; i += 32u) {
            dk[i] = half(sk[i] * inv * k_norm[i]);
        }
    }
}

kernel void q4m_qsa_idx_pool_k_f32(
    const device float* k_raw [[buffer(0)]],
    const device float* wn [[buffer(1)]],
    const device float* rope_cs [[buffer(2)]],
    device float* k_pooled [[buffer(3)]],
    constant Q4IdxPoolParams& p [[buffer(4)]],
    uint lane [[thread_index_in_threadgroup]])
{
    threadgroup float s_mean[256];
    float inv_k = 1.0f / float(p.kpool);
    uint first = p.bidx * p.kpool;
    float ss = 0.0f;
    for (uint d = lane; d < p.dim; d += 32u) {
        float m = 0.0f;
        for (uint j = 0; j < p.kpool; ++j) {
            m += k_raw[(first + j) * p.dim + d];
        }
        m *= inv_k;
        s_mean[d] = m;
        ss = fma(m, m, ss);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = simd_sum(ss);
    float inv = rsqrt(ss / float(p.dim) + p.eps);
    device float* dst = k_pooled + ulong(p.bidx) * ulong(p.dim);
    uint half_r = p.rope_dim >> 1;
    for (uint d = lane; d < half_r; d += 32u) {
        float x0 = s_mean[d] * inv * wn[d];
        float x1 = s_mean[d + half_r] * inv * wn[d + half_r];
        float c = rope_cs[2u * d];
        float s = rope_cs[2u * d + 1u];
        dst[d] = x0 * c - x1 * s;
        dst[d + half_r] = x0 * s + x1 * c;
    }
    for (uint d = p.rope_dim + lane; d < p.dim; d += 32u) {
        dst[d] = s_mean[d] * inv * wn[d];
    }
}

kernel void q4m_qsa_idx_q_norm_rope_f32(
    const device float* q_in [[buffer(0)]],
    const device float* wn [[buffer(1)]],
    const device float* rope_cs [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    constant Q4IdxQRopeParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    if (tgid >= p.nh) return;
    const device float* src = q_in + ulong(tgid) * ulong(p.dim);
    device float* dst = q_out + ulong(tgid) * ulong(p.dim);
    float ss = 0.0f;
    for (uint d = lane; d < p.dim; d += 32u) {
        float v = src[d];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    float inv = rsqrt(ss / float(p.dim) + p.eps);
    uint half_r = p.rope_dim >> 1;
    for (uint d = lane; d < half_r; d += 32u) {
        float x0 = src[d] * inv * wn[d];
        float x1 = src[d + half_r] * inv * wn[d + half_r];
        float c = rope_cs[2u * d];
        float s = rope_cs[2u * d + 1u];
        dst[d] = x0 * c - x1 * s;
        dst[d + half_r] = x0 * s + x1 * c;
    }
    for (uint d = p.rope_dim + lane; d < p.dim; d += 32u) {
        dst[d] = src[d] * inv * wn[d];
    }
}

kernel void q4m_qsa_idx_score_f32(
    const device float* q [[buffer(0)]],
    const device float* kp [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant Q4IdxScoreParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    if (tgid >= p.n_blocks) return;
    const device float* kb = kp + ulong(tgid) * ulong(p.dim);
    float tot = 0.0f;
    for (uint h = 0; h < p.nh; ++h) {
        const device float* qh = q + ulong(h) * ulong(p.dim);
        float d = 0.0f;
        for (uint i = lane; i < p.dim; i += 32u) {
            d = fma(qh[i], kb[i], d);
        }
        d = simd_sum(d);
        tot = fma(max(d, 0.0f), p.scale, tot);
    }
    if (lane == 0) scores[tgid] = tot;
}

kernel void q4m_qsa_attn_gated_f32(
    const device float* q [[buffer(0)]],
    const device float* gate [[buffer(1)]],
    const device half* kc [[buffer(2)]],
    const device half* vc [[buffer(3)]],
    const device uint* sel [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Q4QsaAttnParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_w[4];
    uint h = tgid;
    uint kh = (p.nkv > 0u) ? (h / (p.nh / p.nkv)) : 0u;
    uint d0 = tid;
    uint d1 = tid + 128u;
    float q0 = (h < p.nh && d0 < p.hd) ? q[ulong(h) * ulong(p.hd) + d0] : 0.0f;
    float q1 = (h < p.nh && d1 < p.hd) ? q[ulong(h) * ulong(p.hd) + d1] : 0.0f;

    float m = -3.402823466e38f;
    float l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint step = 0; step < p.n_attend; ++step) {
        uint pos = p.use_sel ? sel[step] : step;
        ulong base = (ulong(pos) * ulong(p.nkv) + ulong(kh)) * ulong(p.hd);
        float k0 = (h < p.nh && d0 < p.hd) ? float(kc[base + d0]) : 0.0f;
        float k1 = (h < p.nh && d1 < p.hd) ? float(kc[base + d1]) : 0.0f;
        float part = simd_sum(fma(q1, k1, q0 * k0));
        if (lane == 0) s_w[sg] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * p.scale;

        float m_new = max(m, score);
        float alpha = exp(clamp(m - m_new, -88.0f, 0.0f));
        float pw = exp(clamp(score - m_new, -88.0f, 0.0f));
        m = m_new;
        l = fma(l, alpha, pw);

        float v0 = (h < p.nh && d0 < p.hd) ? float(vc[base + d0]) : 0.0f;
        float v1 = (h < p.nh && d1 < p.hd) ? float(vc[base + d1]) : 0.0f;
        acc0 = fma(pw, v0, acc0 * alpha);
        acc1 = fma(pw, v1, acc1 * alpha);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (h >= p.nh) return;
    float inv_l = 1.0f / l;
    ulong ho = ulong(h) * ulong(p.hd);
    if (d0 < p.hd) out[ho + d0] = (acc0 * inv_l) * q4_sigmoid(gate[ho + d0]);
    if (d1 < p.hd) out[ho + d1] = (acc1 * inv_l) * q4_sigmoid(gate[ho + d1]);
}

// ---------------------------------------------------------------------------
// 35..43) Router, SwiGLU, Combine, FWHT, LoRA, MTP, Argmax
// ---------------------------------------------------------------------------

kernel void q4m_moe_router_topk_softmax_f32(
    const device float* logits [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    device float* out_w [[buffer(2)]],
    constant Q4RouterParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0u || p.n_exp == 0u || p.n_exp > 512u || p.top_k == 0u || p.top_k > 16u || p.top_k > p.n_exp) return;
    float probs[512];
    float mx = logits[0];
    for (uint i = 1; i < p.n_exp; ++i) mx = max(mx, logits[i]);
    for (uint i = 0; i < p.n_exp; ++i) probs[i] = exp(clamp(logits[i] - mx, -88.0f, 0.0f));
    float sum_k = 0.0f;
    for (uint s = 0; s < p.top_k; ++s) {
        float best = -1.0f;
        uint bi = 0u;
        for (uint i = 0; i < p.n_exp; ++i) {
            if (probs[i] > best) {
                best = probs[i];
                bi = i;
            }
        }
        probs[bi] = -2.0f;
        out_ids[s] = bi;
        out_w[s] = best;
        sum_k += best;
    }
    float inv = 1.0f / max(sum_k, 6.103515625e-5f);
    for (uint s = 0; s < p.top_k; ++s) out_w[s] *= inv;
}

kernel void q4m_moe_swiglu_f32(
    const device float* g [[buffer(0)]],
    const device float* u [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) return;
    out[gid] = q4_silu(g[gid]) * u[gid];
}

kernel void q4m_moe_combine_shexp_f32(
    const device float* slots [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    const device float* shexp_out [[buffer(2)]],
    const device float* shexp_gate [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Q4CombineParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.hidden) return;
    float acc = 0.0f;
    for (uint s = 0; s < p.top_k; ++s) {
        acc = fma(weights[s], slots[s * p.hidden + gid], acc);
    }
    acc *= p.w_scale;
    if (p.has_shexp != 0u) {
        acc = fma(q4_sigmoid(shexp_gate[0]), shexp_out[gid], acc);
    }
    out[gid] = acc;
}

kernel void q4m_fwht_mode_f32(
    const device float* x [[buffer(0)]],
    const device float* signs [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Q4FwhtParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float buf[1024];
    uint blk = p.block_sz;
    uint half_b = blk >> 1;
    uint chunk_off = tgid.x * blk;
    uint b = tgid.y;
    if (b < p.batch && tid < half_b) {
        uint c0 = chunk_off + tid;
        uint c1 = c0 + half_b;
        float v0 = x[b * p.k + c0];
        float v1 = x[b * p.k + c1];
        if (p.flags & 1u) {
            v0 *= signs[c0];
            v1 *= signs[c1];
        }
        buf[tid] = v0;
        buf[tid + half_b] = v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 1u; stride < blk; stride <<= 1) {
        if (b < p.batch && tid < half_b) {
            uint lo = tid & (stride - 1u);
            uint hi = (tid & ~(stride - 1u)) << 1;
            uint i0 = hi + lo;
            uint i1 = i0 + stride;
            float a = buf[i0];
            float c = buf[i1];
            buf[i0] = a + c;
            buf[i1] = a - c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (b < p.batch && tid < half_b) {
        float scale = rsqrt(float(blk));
        uint c0 = chunk_off + tid;
        uint c1 = c0 + half_b;
        float v0 = buf[tid] * scale;
        float v1 = buf[tid + half_b] * scale;
        if (p.flags & 2u) {
            v0 *= signs[c0];
            v1 *= signs[c1];
        }
        out[b * p.k + c0] = v0;
        out[b * p.k + c1] = v1;
    }
}

kernel void q4m_lora_a_f32(
    const device float* x [[buffer(0)]],
    const device float* a [[buffer(1)]],
    device float* tmp [[buffer(2)]],
    constant Q4LoraParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_w[8];
    float acc = 0.0f;
    if (tgid < p.rank) {
        const device float* arow = a + ulong(tgid) * ulong(p.in_dim);
        for (uint j = tid; j < p.in_dim; j += 256u) {
            acc = fma(arow[j], x[j], acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) s_w[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0 && tgid < p.rank) {
        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        tmp[tgid] = tot * p.scale;
    }
}

kernel void q4m_lora_b_add_f32(
    const device float* tmp [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Q4LoraParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.out_dim) return;
    const device float* brow = b + ulong(gid) * ulong(p.rank);
    float acc = 0.0f;
    for (uint r = 0; r < p.rank; ++r) {
        acc = fma(brow[r], tmp[r], acc);
    }
    y[gid] += acc;
}

kernel void q4m_mtp_eh_concat_f32(
    const device float* e_norm [[buffer(0)]],
    const device float* h_norm [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Q4HcPostParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint c = gid.y;
    uint w2 = p.hidden * 2u;
    if (j >= w2 || c >= p.hc) return;
    out[c * w2 + j] = (j < p.hidden) ? e_norm[j] : h_norm[c * p.hidden + (j - p.hidden)];
}

kernel void q4m_argmax_stage1_f32(
    const device float* logits [[buffer(0)]],
    device float* out_val [[buffer(1)]],
    device uint* out_idx [[buffer(2)]],
    constant uint& vocab [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_v[8];
    threadgroup uint s_i[8];
    uint base = tgid * 2048u;
    float bv = -INFINITY;
    uint bi = 0u;
    for (uint off = tid; off < 2048u; off += 256u) {
        uint idx = base + off;
        if (idx < vocab) {
            float v = logits[idx];
            if (isfinite(v) && (v > bv || (v == bv && idx < bi))) {
                bv = v;
                bi = idx;
            }
        }
    }
    // Warp reduction
    for (uint delta = 16u; delta > 0u; delta >>= 1) {
        float ov = simd_shuffle_down(bv, delta);
        uint oi = simd_shuffle_down(bi, delta);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        s_v[sg] = bv;
        s_i[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float fv = s_v[0];
        uint fi = s_i[0];
        for (uint w = 1u; w < 8u; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) {
                fv = s_v[w];
                fi = s_i[w];
            }
        }
        out_val[tgid] = fv;
        out_idx[tgid] = fi;
    }
}

kernel void q4m_argmax_stage2_f32(
    const device float* vals [[buffer(0)]],
    const device uint* idxs [[buffer(1)]],
    device uint* out_best [[buffer(2)]],
    constant uint& n_blocks [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_v[8];
    threadgroup uint s_i[8];
    float bv = -INFINITY;
    uint bi = 0u;
    for (uint i = tid; i < n_blocks; i += 256u) {
        float v = vals[i];
        uint idx = idxs[i];
        if (isfinite(v) && (v > bv || (v == bv && idx < bi))) {
            bv = v;
            bi = idx;
        }
    }
    for (uint delta = 16u; delta > 0u; delta >>= 1) {
        float ov = simd_shuffle_down(bv, delta);
        uint oi = simd_shuffle_down(bi, delta);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        s_v[sg] = bv;
        s_i[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float fv = s_v[0];
        uint fi = s_i[0];
        for (uint w = 1u; w < 8u; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) {
                fv = s_v[w];
                fi = s_i[w];
            }
        }
        out_best[0] = fi;
    }
}

struct Q4CopyParams {
    uint src_off;
    uint dst_off;
    uint n;
};

kernel void q4m_copy_words_f32(
    const device uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant Q4CopyParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.n) return;
    dst[ulong(p.dst_off) + ulong(idx)] = src[ulong(p.src_off) + ulong(idx)];
}

// ---------------------------------------------------------------------------
// 45..48) Bit-exact batched quantized dense GEMM (B <= 8)
// Grid: (ceil(rows / 4), 1, 1), TG: (128, 1, 1) (4 simdgroups x 32 lanes).
// Reads each quantized weight block once across b in 0..batch while executing
// the exact bit-identical FP32 FMA sequence as B=1 `nb_*_gemv_f32`.
// ---------------------------------------------------------------------------

struct Q4BatchMatParams {
    uint rows;
    uint cols;
    uint batch;
};

inline void q4_get_scale_min_k4(uint j, const device uchar* q, thread uint& d, thread uint& m) {
    if (j < 4u) {
        d = uint(q[j]) & 63u;
        m = uint(q[j + 4u]) & 63u;
    } else {
        d = (uint(q[j + 4u]) & 0x0Fu) | ((uint(q[j - 4u]) >> 6) << 4);
        m = (uint(q[j + 4u]) >> 4) | ((uint(q[j]) >> 6) << 4);
    }
}

kernel void q4m_q4k_gemm_exact_f32(
    const device uchar* weights [[buffer(0)]],
    const device float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Q4BatchMatParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg;
    if (row >= p.rows) return;
    uint batch = min(p.batch, 8u);
    ulong nb = ulong(p.cols / 256u);
    const device uchar* row_ptr = weights + ulong(row) * nb * 144UL;
    uint sub_pair = lane >> 3;
    uint off4 = (lane & 7u) * 4u;

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) {
        acc[bi] = 0.0f;
    }

    for (ulong b = 0UL; b < nb; ++b) {
        const device uchar* bp = row_ptr + b * 144UL;
        float d = q4_f16_le(bp);
        float dmin = q4_f16_le(bp + 2);
        const device uchar* sc = bp + 4;
        uint s0 = 0u, m0 = 0u, s1 = 0u, m1 = 0u;
        q4_get_scale_min_k4(sub_pair * 2u, sc, s0, m0);
        q4_get_scale_min_k4(sub_pair * 2u + 1u, sc, s1, m1);

        const device uchar* qp = bp + 16u + sub_pair * 32u + off4;
        uchar4 q4 = uchar4(qp[0], qp[1], qp[2], qp[3]);
        float4 qlo = float4(float(q4.x & 0x0Fu), float(q4.y & 0x0Fu), float(q4.z & 0x0Fu), float(q4.w & 0x0Fu));
        float4 qhi = float4(float(q4.x >> 4), float(q4.y >> 4), float(q4.z >> 4), float(q4.w >> 4));

        float ds0 = d * float(s0);
        float dm0 = -dmin * float(m0);
        float ds1 = d * float(s1);
        float dm1 = -dmin * float(m1);
        ulong k_off = b * 256UL + ulong(sub_pair * 64u + off4);

        for (uint bi = 0u; bi < batch; ++bi) {
            const device float* x0p = x + ulong(bi) * ulong(p.cols) + k_off;
            const device float* x1p = x0p + 32u;
            float4 xv0 = float4(x0p[0], x0p[1], x0p[2], x0p[3]);
            float4 xv1 = float4(x1p[0], x1p[1], x1p[2], x1p[3]);
            float dot0 = dot(qlo, xv0);
            float sumx0 = xv0.x + xv0.y + xv0.z + xv0.w;
            float dot1 = dot(qhi, xv1);
            float sumx1 = xv1.x + xv1.y + xv1.z + xv1.w;
            acc[bi] = fma(ds0, dot0, acc[bi]);
            acc[bi] = fma(dm0, sumx0, acc[bi]);
            acc[bi] = fma(ds1, dot1, acc[bi]);
            acc[bi] = fma(dm1, sumx1, acc[bi]);
        }
    }

    for (uint bi = 0u; bi < batch; ++bi) {
        float total = simd_sum(acc[bi]);
        if (lane == 0u) {
            y[ulong(bi) * ulong(p.rows) + ulong(row)] = total;
        }
    }
}

kernel void q4m_q5k_gemm_exact_f32(
    const device uchar* weights [[buffer(0)]],
    const device float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Q4BatchMatParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg;
    if (row >= p.rows) return;
    uint batch = min(p.batch, 8u);
    ulong nb = ulong(p.cols / 256u);
    const device uchar* row_ptr = weights + ulong(row) * nb * 176UL;
    uint sub_pair = lane >> 3;
    uint off4 = (lane & 7u) * 4u;
    uint hb0 = 1u << (sub_pair * 2u);
    uint hb1 = 1u << (sub_pair * 2u + 1u);

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) {
        acc[bi] = 0.0f;
    }

    for (ulong b = 0UL; b < nb; ++b) {
        const device uchar* bp = row_ptr + b * 176UL;
        float d = q4_f16_le(bp);
        float dmin = q4_f16_le(bp + 2);
        const device uchar* sc = bp + 4;
        uint s0 = 0u, m0 = 0u, s1 = 0u, m1 = 0u;
        q4_get_scale_min_k4(sub_pair * 2u, sc, s0, m0);
        q4_get_scale_min_k4(sub_pair * 2u + 1u, sc, s1, m1);

        const device uchar* qhp = bp + 16u + off4;
        const device uchar* qp = bp + 48u + sub_pair * 32u + off4;
        uchar4 qh4 = uchar4(qhp[0], qhp[1], qhp[2], qhp[3]);
        uchar4 q4 = uchar4(qp[0], qp[1], qp[2], qp[3]);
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

        float ds0 = d * float(s0);
        float dm0 = -dmin * float(m0);
        float ds1 = d * float(s1);
        float dm1 = -dmin * float(m1);
        ulong k_off = b * 256UL + ulong(sub_pair * 64u + off4);

        for (uint bi = 0u; bi < batch; ++bi) {
            const device float* x0p = x + ulong(bi) * ulong(p.cols) + k_off;
            const device float* x1p = x0p + 32u;
            float4 xv0 = float4(x0p[0], x0p[1], x0p[2], x0p[3]);
            float4 xv1 = float4(x1p[0], x1p[1], x1p[2], x1p[3]);
            acc[bi] = fma(ds0, dot(qlo, xv0), acc[bi]);
            acc[bi] = fma(dm0, xv0.x + xv0.y + xv0.z + xv0.w, acc[bi]);
            acc[bi] = fma(ds1, dot(qhi, xv1), acc[bi]);
            acc[bi] = fma(dm1, xv1.x + xv1.y + xv1.z + xv1.w, acc[bi]);
        }
    }

    for (uint bi = 0u; bi < batch; ++bi) {
        float total = simd_sum(acc[bi]);
        if (lane == 0u) {
            y[ulong(bi) * ulong(p.rows) + ulong(row)] = total;
        }
    }
}

kernel void q4m_q6k_gemm_exact_f32(
    const device uchar* weights [[buffer(0)]],
    const device float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Q4BatchMatParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg;
    if (row >= p.rows) return;
    uint batch = min(p.batch, 8u);
    ulong nb = ulong(p.cols / 256u);
    const device uchar* row_ptr = weights + ulong(row) * nb * 210UL;
    uint is = lane >> 4;

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) {
        acc[bi] = 0.0f;
    }

    for (ulong b = 0UL; b < nb; ++b) {
        const device uchar* bp = row_ptr + b * 210UL;
        float d = q4_f16_le(bp + 208);
        const device char* sc_base = reinterpret_cast<const device char*>(bp + 192);

        #pragma unroll
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            const device uchar* ql = bp + half_idx * 64u;
            const device uchar* qh = bp + 128u + half_idx * 32u;
            const device char* sc = sc_base + half_idx * 8u;

            uchar ql0 = ql[lane];
            uchar ql1 = ql[lane + 32u];
            uint qhb = uint(qh[lane]);

            int q0 = int(uint(ql0 & 0x0Fu) | ((qhb & 3u) << 4)) - 32;
            int q1 = int(uint(ql1 & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32;
            int q2 = int(uint(ql0 >> 4) | (((qhb >> 4) & 3u) << 4)) - 32;
            int q3 = int(uint(ql1 >> 4) | (((qhb >> 6) & 3u) << 4)) - 32;

            float w0 = float(sc[is + 0u]) * float(q0);
            float w1 = float(sc[is + 2u]) * float(q1);
            float w2 = float(sc[is + 4u]) * float(q2);
            float w3 = float(sc[is + 6u]) * float(q3);
            ulong k_off = b * 256UL + ulong(half_idx * 128u + lane);

            for (uint bi = 0u; bi < batch; ++bi) {
                const device float* xb = x + ulong(bi) * ulong(p.cols) + k_off;
                float s_sum = w0 * xb[0] + w1 * xb[32] + w2 * xb[64] + w3 * xb[96];
                acc[bi] = fma(d, s_sum, acc[bi]);
            }
        }
    }

    for (uint bi = 0u; bi < batch; ++bi) {
        float total = simd_sum(acc[bi]);
        if (lane == 0u) {
            y[ulong(bi) * ulong(p.rows) + ulong(row)] = total;
        }
    }
}

kernel void q4m_q8_0_gemm_exact_f32(
    const device uchar* weights [[buffer(0)]],
    const device float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Q4BatchMatParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg;
    if (row >= p.rows) return;
    uint batch = min(p.batch, 8u);
    ulong nb = ulong(p.cols / 32u);
    const device uchar* row_ptr = weights + ulong(row) * nb * 34UL;

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) {
        acc[bi] = 0.0f;
    }

    for (ulong b = 0UL; b < nb; ++b) {
        const device uchar* bp = row_ptr + b * 34UL;
        float d = q4_f16_le(bp);
        float w = d * float(as_type<char>(bp[2u + lane]));
        ulong k_off = b * 32UL + ulong(lane);
        for (uint bi = 0u; bi < batch; ++bi) {
            acc[bi] = fma(w, x[ulong(bi) * ulong(p.cols) + k_off], acc[bi]);
        }
    }

    for (uint bi = 0u; bi < batch; ++bi) {
        float total = simd_sum(acc[bi]);
        if (lane == 0u) {
            y[ulong(bi) * ulong(p.rows) + ulong(row)] = total;
        }
    }
}
";
