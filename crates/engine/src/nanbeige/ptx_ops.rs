//! Direct PTX ISA 7.8 (`sm_80`) transformer and `DFlash2` operation kernels:
//! `RMSNorm`, fused `add_rmsnorm`, `add`, `SwiGLU`, fused `NORM` RoPE + FP16 KV
//! cache store, Split-K causal & bidirectional GQA `FlashAttention` + log-sum-exp
//! combine, finite-only two-stage `argmax`, target feature tap copy, per-head
//! `RMSNorm` + `NEOX` RoPE + KV store, `DFlash2` 2-tap grouped dynamic block
//! convolution, and two-stage top-K candidate selection.
//!
//! Zero `nvcc`, zero external crates, safe Rust.
#![forbid(unsafe_code)]

use core::ffi::CStr;

/// Complete PTX text for `Nanbeige` and `DFlash2` compute ops.
pub const TEXT: &CStr = c".version 7.8
.target sm_80
.address_size 64

// =============================================================================
// 1. nb_rmsnorm_f32(x, w, out, hidden, batch, eps)
//    Grid: (batch, 1, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_rmsnorm_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_hidden,
    .param .u32 p_batch,
    .param .f32 p_eps
) {
    .shared .align 16 .f32 smem[8];
    .reg .pred %p<5>;
    .reg .b32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_batch];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r2, %ctaid.x;          // b
    mov.u32 %r3, %tid.x;            // tid in 0..256
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra RMS_EXIT;

    mul.wide.u32 %rd3, %r2, %r0;
    shl.b64 %rd3, %rd3, 2;          // row byte offset
    add.u64 %rd4, %rd0, %rd3;       // x_row
    add.u64 %rd5, %rd2, %rd3;       // out_row

    mov.f32 %f1, 0f00000000;        // partial ss
    mov.u32 %r4, %r3;
RMS_SUM:
    setp.ge.u32 %p1, %r4, %r0;
    @%p1 bra RMS_SUM_DONE;
    mul.wide.u32 %rd6, %r4, 4;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r4, %r4, 256;
    bra RMS_SUM;
RMS_SUM_DONE:
    // Warp reduce
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f3;

    shr.u32 %r5, %r3, 5;            // warp 0..7
    and.b32 %r6, %r3, 31;           // lane
    setp.eq.u32 %p2, %r6, 0;
    mov.u64 %rd8, smem;
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd9, %rd8, %rd9;
    @%p2 st.shared.f32 [%rd9], %f1;
    bar.sync 0;

    setp.lt.u32 %p3, %r3, 8;
    mov.f32 %f4, 0f00000000;
    mul.wide.u32 %rd9, %r3, 4;
    add.u64 %rd9, %rd8, %rd9;
    @%p3 ld.shared.f32 %f4, [%rd9];
    shfl.sync.bfly.b32 %f3, %f4, 4, 31, 0xffffffff; add.f32 %f4, %f4, %f3;
    shfl.sync.bfly.b32 %f3, %f4, 2, 31, 0xffffffff; add.f32 %f4, %f4, %f3;
    shfl.sync.bfly.b32 %f3, %f4, 1, 31, 0xffffffff; add.f32 %f4, %f4, %f3;
    setp.eq.u32 %p4, %r3, 0;
    @%p4 st.shared.f32 [%rd8], %f4;
    bar.sync 0;

    ld.shared.f32 %f5, [%rd8];      // total ss
    cvt.rn.f32.u32 %f6, %r0;
    div.rn.f32 %f5, %f5, %f6;
    add.f32 %f5, %f5, %f0;
    sqrt.rn.f32 %f5, %f5;
    rcp.rn.f32 %f5, %f5;            // inv_rms

    mov.u32 %r4, %r3;
RMS_APPLY:
    setp.ge.u32 %p1, %r4, %r0;
    @%p1 bra RMS_EXIT;
    mul.wide.u32 %rd6, %r4, 4;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f2, [%rd7];
    add.u64 %rd7, %rd1, %rd6;
    ld.global.nc.f32 %f7, [%rd7];
    mul.f32 %f2, %f2, %f5;
    mul.f32 %f2, %f2, %f7;
    add.u64 %rd7, %rd5, %rd6;
    st.global.f32 [%rd7], %f2;
    add.u32 %r4, %r4, 256;
    bra RMS_APPLY;
RMS_EXIT:
    ret;
}

// =============================================================================
// 2. nb_add_rmsnorm_f32(resid, delta, w, out, hidden, batch, eps)
//    Fused resid[b,i] += delta[b,i]; out[b,i] = rmsnorm(resid[b], w)[i]
//    Grid: (batch, 1, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_add_rmsnorm_f32(
    .param .u64 p_resid,
    .param .u64 p_delta,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_hidden,
    .param .u32 p_batch,
    .param .f32 p_eps
) {
    .shared .align 16 .f32 smem[8];
    .reg .pred %p<5>;
    .reg .b32 %r<12>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_resid];
    ld.param.u64 %rd1, [p_delta];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_batch];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra ARMS_EXIT;

    mul.wide.u32 %rd4, %r2, %r0;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4;       // resid_row
    add.u64 %rd6, %rd1, %rd4;       // delta_row
    add.u64 %rd7, %rd3, %rd4;       // out_row

    mov.f32 %f1, 0f00000000;
    mov.u32 %r4, %r3;
ARMS_SUM:
    setp.ge.u32 %p1, %r4, %r0;
    @%p1 bra ARMS_SUM_DONE;
    mul.wide.u32 %rd8, %r4, 4;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.f32 %f2, [%rd9];
    add.u64 %rd10, %rd6, %rd8;
    ld.global.f32 %f8, [%rd10];
    add.f32 %f2, %f2, %f8;
    st.global.f32 [%rd9], %f2;
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r4, %r4, 256;
    bra ARMS_SUM;
ARMS_SUM_DONE:
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f3;

    shr.u32 %r5, %r3, 5;
    and.b32 %r6, %r3, 31;
    setp.eq.u32 %p2, %r6, 0;
    mov.u64 %rd10, smem;
    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd11, %rd10, %rd11;
    @%p2 st.shared.f32 [%rd11], %f1;
    bar.sync 0;

    setp.lt.u32 %p3, %r3, 8;
    mov.f32 %f4, 0f00000000;
    mul.wide.u32 %rd11, %r3, 4;
    add.u64 %rd11, %rd10, %rd11;
    @%p3 ld.shared.f32 %f4, [%rd11];
    shfl.sync.bfly.b32 %f3, %f4, 4, 31, 0xffffffff; add.f32 %f4, %f4, %f3;
    shfl.sync.bfly.b32 %f3, %f4, 2, 31, 0xffffffff; add.f32 %f4, %f4, %f3;
    shfl.sync.bfly.b32 %f3, %f4, 1, 31, 0xffffffff; add.f32 %f4, %f4, %f3;
    setp.eq.u32 %p4, %r3, 0;
    @%p4 st.shared.f32 [%rd10], %f4;
    bar.sync 0;

    ld.shared.f32 %f5, [%rd10];
    cvt.rn.f32.u32 %f6, %r0;
    div.rn.f32 %f5, %f5, %f6;
    add.f32 %f5, %f5, %f0;
    sqrt.rn.f32 %f5, %f5;
    rcp.rn.f32 %f5, %f5;

    mov.u32 %r4, %r3;
ARMS_APPLY:
    setp.ge.u32 %p1, %r4, %r0;
    @%p1 bra ARMS_EXIT;
    mul.wide.u32 %rd8, %r4, 4;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.f32 %f2, [%rd9];
    add.u64 %rd9, %rd2, %rd8;
    ld.global.nc.f32 %f7, [%rd9];
    mul.f32 %f2, %f2, %f5;
    mul.f32 %f2, %f2, %f7;
    add.u64 %rd9, %rd7, %rd8;
    st.global.f32 [%rd9], %f2;
    add.u32 %r4, %r4, 256;
    bra ARMS_APPLY;
ARMS_EXIT:
    ret;
}

// =============================================================================
// 3. nb_add_f32(dst, src, n)
//    Grid: (ceil(n/256), 1, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_add_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .b32 %r<4>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<3>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 256, %r2;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra ADD_EXIT;

    mul.wide.u32 %rd2, %r3, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    ld.global.f32 %f1, [%rd4];
    add.f32 %f2, %f0, %f1;
    st.global.f32 [%rd3], %f2;
ADD_EXIT:
    ret;
}

// =============================================================================
// 4. nb_swiglu_f32(gate, up, out, n)
//    out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
//    Grid: (ceil(n/256), 1, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_swiglu_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .b32 %r<4>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<7>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 256, %r2;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra SWIGLU_EXIT;

    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];      // gate
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];      // up

    neg.f32 %f2, %f0;
    mul.f32 %f2, %f2, 0f3FB8AA3B;   // -gate * log2(e)
    ex2.approx.f32 %f3, %f2;
    add.f32 %f3, %f3, 0f3F800000;
    div.rn.f32 %f4, %f0, %f3;       // silu(gate)
    mul.f32 %f5, %f4, %f1;

    add.u64 %rd5, %rd2, %rd3;
    st.global.f32 [%rd5], %f5;
SWIGLU_EXIT:
    ret;
}

// =============================================================================
// 5. nb_rope_kv_norm_f32
//    Fused NORM (Llama interleaved (2i, 2i+1)) RoPE on Q & K + FP16 KV store.
//    inv_freq is precomputed f64[head_dim/2]. pos_ptr points to u32 pos0.
//    Grid: (n_heads, batch, 1), Block: (head_dim / 2, 1, 1)
// =============================================================================
.visible .entry nb_rope_kv_norm_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_inv_freq,
    .param .u64 p_pos_ptr,
    .param .u32 p_batch,
    .param .u32 p_n_heads,
    .param .u32 p_n_kv_heads,
    .param .u32 p_head_dim,
    .param .u32 p_layer_slot,
    .param .u32 p_ctx_cap
) {
    .reg .pred %p<5>;
    .reg .b16 %h<4>;
    .reg .b32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<12>;
    .reg .f64 %fd<8>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k];
    ld.param.u64 %rd2, [p_v];
    ld.param.u64 %rd3, [p_kc];
    ld.param.u64 %rd4, [p_vc];
    ld.param.u64 %rd5, [p_inv_freq];
    ld.param.u64 %rd6, [p_pos_ptr];
    ld.param.u32 %r0, [p_batch];
    ld.param.u32 %r1, [p_n_heads];
    ld.param.u32 %r2, [p_n_kv_heads];
    ld.param.u32 %r3, [p_head_dim];
    ld.param.u32 %r4, [p_layer_slot];
    ld.param.u32 %r5, [p_ctx_cap];

    mov.u32 %r6, %ctaid.x;          // head
    mov.u32 %r7, %ctaid.y;          // b
    mov.u32 %r8, %tid.x;            // pair i in 0..(hd/2)
    shr.u32 %r9, %r3, 1;            // hd / 2
    setp.ge.u32 %p0, %r6, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    setp.ge.u32 %p2, %r8, %r9;
    or.pred %p0, %p0, %p2;
    @%p0 bra RN_EXIT;

    ld.global.u32 %r10, [%rd6];     // pos0
    add.u32 %r11, %r10, %r7;        // pos = pos0 + b
    setp.ge.u32 %p3, %r11, %r5;
    @%p3 bra RN_EXIT;

    // f64 exact angle reduction: angle = pos * inv_freq[i] mod 2*pi
    mul.wide.u32 %rd7, %r8, 8;
    add.u64 %rd7, %rd5, %rd7;
    ld.global.nc.f64 %fd0, [%rd7];
    cvt.rn.f64.u32 %fd1, %r11;
    mul.rn.f64 %fd2, %fd1, %fd0;
    // q = rni(angle * (1/(2*pi)))
    mul.rn.f64 %fd3, %fd2, 0d3FC45F306DC9C883;
    cvt.rni.f64.f64 %fd3, %fd3;
    fma.rn.f64 %fd4, %fd3, 0dC01921FB54442D18, %fd2;
    cvt.rn.f32.f64 %f0, %fd4;
    cos.approx.f32 %f1, %f0;        // cos
    sin.approx.f32 %f2, %f0;        // sin

    // Q index = ((b * n_heads + head) * head_dim + 2*i) * 4
    shl.b32 %r12, %r8, 1;           // 2*i
    mad.lo.u32 %r13, %r7, %r1, %r6; // b*n_heads + head
    mul.wide.u32 %rd8, %r13, %r3;
    cvt.u64.u32 %rd9, %r12;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd0, %rd8;
    ld.global.f32 %f3, [%rd8];
    ld.global.f32 %f4, [%rd8 + 4];
    mul.f32 %f5, %f3, %f1;
    neg.f32 %f6, %f2;
    fma.rn.f32 %f5, %f4, %f6, %f5;  // x0*c - x1*s
    mul.f32 %f7, %f3, %f2;
    fma.rn.f32 %f7, %f4, %f1, %f7;  // x0*s + x1*c
    st.global.f32 [%rd8], %f5;
    st.global.f32 [%rd8 + 4], %f7;

    // If head < n_kv_heads: rotate K and store FP16 K & V into KV cache
    setp.ge.u32 %p4, %r6, %r2;
    @%p4 bra RN_EXIT;

    mad.lo.u32 %r14, %r7, %r2, %r6; // b*n_kv_heads + kvh
    mul.wide.u32 %rd10, %r14, %r3;
    add.u64 %rd10, %rd10, %rd9;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd1, %rd10;     // k_ptr
    add.u64 %rd12, %rd2, %rd10;     // v_ptr
    ld.global.f32 %f3, [%rd11];
    ld.global.f32 %f4, [%rd11 + 4];
    mul.f32 %f5, %f3, %f1;
    fma.rn.f32 %f5, %f4, %f6, %f5;
    mul.f32 %f7, %f3, %f2;
    fma.rn.f32 %f7, %f4, %f1, %f7;
    ld.global.f32 %f8, [%rd12];
    ld.global.f32 %f9, [%rd12 + 4];

    // KV cache slot = (((layer_slot * ctx_cap + pos) * n_kv_heads + kvh) * head_dim + 2*i) * 2
    mul.wide.u32 %rd13, %r4, %r5;   // layer_slot * ctx_cap
    cvt.u64.u32 %rd14, %r11;        // pos
    add.u64 %rd13, %rd13, %rd14;
    cvt.u64.u32 %rd14, %r2;         // n_kv_heads
    mul.lo.u64 %rd13, %rd13, %rd14;
    cvt.u64.u32 %rd14, %r6;         // kvh
    add.u64 %rd13, %rd13, %rd14;
    cvt.u64.u32 %rd14, %r3;         // head_dim
    mul.lo.u64 %rd13, %rd13, %rd14;
    add.u64 %rd13, %rd13, %rd9;     // + 2*i
    shl.b64 %rd13, %rd13, 1;        // * 2 bytes (fp16)

    cvt.rn.f16.f32 %h0, %f5;
    cvt.rn.f16.f32 %h1, %f7;
    cvt.rn.f16.f32 %h2, %f8;
    cvt.rn.f16.f32 %h3, %f9;
    add.u64 %rd14, %rd3, %rd13;
    st.global.u16 [%rd14], %h0;
    st.global.u16 [%rd14 + 2], %h1;
    add.u64 %rd15, %rd4, %rd13;
    st.global.u16 [%rd15], %h2;
    st.global.u16 [%rd15 + 2], %h3;
RN_EXIT:
    ret;
}

// =============================================================================
// 6. nb_gqa_attn_splitk_f32
//    1-warp (32-thread, 4-elem/thread, zero bar.sync, zero smem) Split-K
//    FlashAttention over FP16 KV cache (supports causal=1 and bidirectional
//    causal=0 for DFlash2, head_dim <= 128 && head_dim % 4 == 0).
//    When n_splits == 1, normalizes o /= l and writes directly to part_o (out).
//    Grid: (n_heads, n_splits, batch), Block: (32, 1, 1)
// =============================================================================
.visible .entry nb_gqa_attn_splitk_f32(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_po,
    .param .u64 p_pm,
    .param .u64 p_pl,
    .param .u64 p_pos_ptr,
    .param .u32 p_batch,
    .param .u32 p_n_heads,
    .param .u32 p_n_kv_heads,
    .param .u32 p_head_dim,
    .param .u32 p_layer_slot,
    .param .u32 p_ctx_cap,
    .param .u32 p_n_splits,
    .param .f32 p_scale,
    .param .u32 p_causal
) {
    .reg .pred %p<8>;
    .reg .b16 %h<4>;
    .reg .b32 %r<24>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_kc];
    ld.param.u64 %rd2, [p_vc];
    ld.param.u64 %rd3, [p_po];
    ld.param.u64 %rd4, [p_pm];
    ld.param.u64 %rd5, [p_pl];
    ld.param.u64 %rd6, [p_pos_ptr];
    ld.param.u32 %r0, [p_batch];
    ld.param.u32 %r1, [p_n_heads];
    ld.param.u32 %r2, [p_n_kv_heads];
    ld.param.u32 %r3, [p_head_dim];
    ld.param.u32 %r4, [p_layer_slot];
    ld.param.u32 %r5, [p_ctx_cap];
    ld.param.u32 %r6, [p_n_splits];
    ld.param.f32 %f0, [p_scale];
    ld.param.u32 %r7, [p_causal];

    mov.u32 %r8, %ctaid.x;          // qh
    mov.u32 %r9, %ctaid.y;          // split s
    mov.u32 %r10, %ctaid.z;         // b
    mov.u32 %r11, %tid.x;           // lane in 0..32
    setp.ge.u32 %p0, %r8, %r1;
    setp.ge.u32 %p1, %r9, %r6;
    or.pred %p0, %p0, %p1;
    setp.ge.u32 %p1, %r10, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra ATTN_EXIT;

    shl.b32 %r18, %r11, 2;          // d0 = 4 * lane
    setp.lt.u32 %p3, %r18, %r3;     // active lane?

    // kvh = qh / (n_heads / n_kv_heads)
    div.u32 %r12, %r1, %r2;         // gqa_group
    div.u32 %r13, %r8, %r12;        // kvh

    // kv_end = causal ? (pos0 + b + 1) : (pos0 + batch), clamped to ctx_cap
    ld.global.u32 %r14, [%rd6];     // pos0
    setp.ne.u32 %p2, %r7, 0;
    add.u32 %r15, %r14, %r10;
    add.u32 %r15, %r15, 1;          // pos0 + b + 1
    add.u32 %r16, %r14, %r0;        // pos0 + batch
    selp.u32 %r15, %r15, %r16, %p2;
    min.u32 %r15, %r15, %r5;        // kv_end

    // Load 4 Q elements q[b, qh, d0..d0+3] * scale
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mad.lo.u32 %r17, %r10, %r1, %r8; // b * n_heads + qh
    mul.wide.u32 %rd7, %r17, %r3;
    cvt.u64.u32 %rd8, %r18;         // d0
    add.u64 %rd7, %rd7, %rd8;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd0, %rd7;
    @%p3 ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd7];
    mul.f32 %f1, %f1, %f0;
    mul.f32 %f2, %f2, %f0;
    mul.f32 %f3, %f3, %f0;
    mul.f32 %f4, %f4, %f0;

    // Base byte offset for KV cache at (layer_slot, t=split, kvh, d0)
    mul.wide.u32 %rd9, %r4, %r5;    // layer_slot * ctx_cap
    cvt.u64.u32 %rd10, %r9;         // split
    add.u64 %rd9, %rd9, %rd10;
    cvt.u64.u32 %rd10, %r2;         // n_kv_heads
    mul.lo.u64 %rd9, %rd9, %rd10;
    cvt.u64.u32 %rd10, %r13;        // kvh
    add.u64 %rd9, %rd9, %rd10;
    cvt.u64.u32 %rd10, %r3;         // head_dim
    mul.lo.u64 %rd9, %rd9, %rd10;
    add.u64 %rd9, %rd9, %rd8;       // + d0
    shl.b64 %rd9, %rd9, 1;          // * 2 bytes (fp16)

    // step_stride = n_splits * n_kv_heads * head_dim * 2
    mul.wide.u32 %rd11, %r2, %r3;
    cvt.u64.u32 %rd10, %r6;
    mul.lo.u64 %rd11, %rd11, %rd10;
    shl.b64 %rd11, %rd11, 1;

    add.u64 %rd13, %rd1, %rd9;      // k_ptr
    add.u64 %rd14, %rd2, %rd9;      // v_ptr

    mov.f32 %f5, 0f00000000;        // o0
    mov.f32 %f6, 0f00000000;        // o1
    mov.f32 %f7, 0f00000000;        // o2
    mov.f32 %f8, 0f00000000;        // o3
    mov.f32 %f9,  0fFF7FFFFF;       // m = -FLT_MAX
    mov.f32 %f10, 0f00000000;       // l = 0.0

    mov.u32 %r20, %r9;              // t = split
ATTN_LOOP:
    setp.ge.u32 %p5, %r20, %r15;
    @%p5 bra ATTN_STORE;

    mov.b32 %r21, 0;
    mov.b32 %r22, 0;
    @%p3 ld.global.nc.v2.u32 {%r21, %r22}, [%rd13];
    mov.b32 {%h0, %h1}, %r21;
    mov.b32 {%h2, %h3}, %r22;
    cvt.f32.f16 %f11, %h0;
    cvt.f32.f16 %f12, %h1;
    cvt.f32.f16 %f13, %h2;
    cvt.f32.f16 %f14, %h3;

    mul.f32 %f15, %f1, %f11;
    fma.rn.f32 %f15, %f2, %f12, %f15;
    fma.rn.f32 %f15, %f3, %f13, %f15;
    fma.rn.f32 %f15, %f4, %f14, %f15;

    // Warp-only dot reduction (zero shared memory, zero bar.sync)
    shfl.sync.bfly.b32 %f16, %f15, 16, 31, 0xffffffff; add.f32 %f15, %f15, %f16;
    shfl.sync.bfly.b32 %f16, %f15,  8, 31, 0xffffffff; add.f32 %f15, %f15, %f16;
    shfl.sync.bfly.b32 %f16, %f15,  4, 31, 0xffffffff; add.f32 %f15, %f15, %f16;
    shfl.sync.bfly.b32 %f16, %f15,  2, 31, 0xffffffff; add.f32 %f15, %f15, %f16;
    shfl.sync.bfly.b32 %f16, %f15,  1, 31, 0xffffffff; add.f32 %f15, %f15, %f16;

    // Online softmax update
    max.f32 %f16, %f9, %f15;        // m_new
    sub.f32 %f17, %f9, %f16;
    mul.f32 %f17, %f17, 0f3FB8AA3B;
    ex2.approx.f32 %f17, %f17;      // alpha = exp(m - m_new)
    sub.f32 %f18, %f15, %f16;
    mul.f32 %f18, %f18, 0f3FB8AA3B;
    ex2.approx.f32 %f18, %f18;      // p = exp(score - m_new)

    fma.rn.f32 %f10, %f10, %f17, %f18; // l = l * alpha + p
    mov.f32 %f9, %f16;              // m = m_new

    mov.b32 %r21, 0;
    mov.b32 %r22, 0;
    @%p3 ld.global.nc.v2.u32 {%r21, %r22}, [%rd14];
    mov.b32 {%h0, %h1}, %r21;
    mov.b32 {%h2, %h3}, %r22;
    cvt.f32.f16 %f11, %h0;
    cvt.f32.f16 %f12, %h1;
    cvt.f32.f16 %f13, %h2;
    cvt.f32.f16 %f14, %h3;

    mul.f32 %f5, %f5, %f17; fma.rn.f32 %f5, %f18, %f11, %f5;
    mul.f32 %f6, %f6, %f17; fma.rn.f32 %f6, %f18, %f12, %f6;
    mul.f32 %f7, %f7, %f17; fma.rn.f32 %f7, %f18, %f13, %f7;
    mul.f32 %f8, %f8, %f17; fma.rn.f32 %f8, %f18, %f14, %f8;

    add.u64 %rd13, %rd13, %rd11;
    add.u64 %rd14, %rd14, %rd11;
    add.u32 %r20, %r20, %r6;
    bra ATTN_LOOP;

ATTN_STORE:
    // meta_idx = (b * n_heads + qh) * n_splits + s
    mul.wide.u32 %rd15, %r17, %r6;
    cvt.u64.u32 %rd12, %r9;
    add.u64 %rd15, %rd15, %rd12;    // meta_idx

    setp.eq.u32 %p7, %r6, 1;
    @%p7 bra ATTN_STORE_SINGLE;

    shl.b64 %rd12, %rd15, 2;
    setp.eq.u32 %p6, %r11, 0;
    add.u64 %rd13, %rd4, %rd12;
    @%p6 st.global.f32 [%rd13], %f9;
    add.u64 %rd14, %rd5, %rd12;
    @%p6 st.global.f32 [%rd14], %f10;

    cvt.u64.u32 %rd12, %r3;
    mul.lo.u64 %rd15, %rd15, %rd12;
    add.u64 %rd15, %rd15, %rd8;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd3, %rd15;
    @%p3 st.global.v4.f32 [%rd15], {%f5, %f6, %f7, %f8};
    ret;

ATTN_STORE_SINGLE:
    setp.gt.f32 %p6, %f10, 0f00000000;
    mov.f32 %f19, 0f00000000;
    @%p6 rcp.rn.f32 %f19, %f10;
    mul.f32 %f5, %f5, %f19;
    mul.f32 %f6, %f6, %f19;
    mul.f32 %f7, %f7, %f19;
    mul.f32 %f8, %f8, %f19;

    cvt.u64.u32 %rd12, %r3;
    mul.lo.u64 %rd15, %rd15, %rd12;
    add.u64 %rd15, %rd15, %rd8;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd3, %rd15;
    @%p3 st.global.v4.f32 [%rd15], {%f5, %f6, %f7, %f8};
ATTN_EXIT:
    ret;
}

// =============================================================================
// 7. nb_gqa_attn_combine_f32(part_o, part_m, part_l, out, batch, n_heads, head_dim, n_splits)
//    Grid: (n_heads, batch, 1), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_gqa_attn_combine_f32(
    .param .u64 p_po,
    .param .u64 p_pm,
    .param .u64 p_pl,
    .param .u64 p_out,
    .param .u32 p_batch,
    .param .u32 p_n_heads,
    .param .u32 p_head_dim,
    .param .u32 p_n_splits
) {
    .reg .pred %p<5>;
    .reg .b32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_po];
    ld.param.u64 %rd1, [p_pm];
    ld.param.u64 %rd2, [p_pl];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_batch];
    ld.param.u32 %r1, [p_n_heads];
    ld.param.u32 %r2, [p_head_dim];
    ld.param.u32 %r3, [p_n_splits];

    mov.u32 %r4, %ctaid.x;          // qh
    mov.u32 %r5, %ctaid.y;          // b
    mov.u32 %r6, %tid.x;            // d
    setp.ge.u32 %p0, %r4, %r1;
    setp.ge.u32 %p1, %r5, %r0;
    or.pred %p0, %p0, %p1;
    setp.ge.u32 %p1, %r6, %r2;
    or.pred %p0, %p0, %p1;
    @%p0 bra COMB_EXIT;

    mad.lo.u32 %r7, %r5, %r1, %r4;  // bh = b * n_heads + qh
    mul.wide.u32 %rd4, %r7, %r3;    // base_meta = bh * n_splits

    // Pass 1: global max m across valid splits (part_l > 0.0)
    mov.f32 %f0, 0fFF7FFFFF;
    mov.u32 %r8, 0;
COMB_MAX:
    setp.ge.u32 %p2, %r8, %r3;
    @%p2 bra COMB_MAX_DONE;
    cvt.u64.u32 %rd5, %r8;
    add.u64 %rd5, %rd4, %rd5;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f1, [%rd6];      // l_s
    setp.gt.f32 %p3, %f1, 0f00000000;
    @!%p3 bra COMB_MAX_NEXT;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];      // m_s
    max.f32 %f0, %f0, %f2;
COMB_MAX_NEXT:
    add.u32 %r8, %r8, 1;
    bra COMB_MAX;
COMB_MAX_DONE:

    // Pass 2: accumulate scaled o and l
    mov.f32 %f3, 0f00000000;        // sum_l
    mov.f32 %f4, 0f00000000;        // sum_o
    mov.u32 %r8, 0;
COMB_ACC:
    setp.ge.u32 %p2, %r8, %r3;
    @%p2 bra COMB_STORE;
    cvt.u64.u32 %rd5, %r8;
    add.u64 %rd5, %rd4, %rd5;       // meta_idx
    shl.b64 %rd6, %rd5, 2;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f1, [%rd7];      // l_s
    setp.gt.f32 %p3, %f1, 0f00000000;
    @!%p3 bra COMB_ACC_NEXT;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f2, [%rd7];      // m_s
    sub.f32 %f5, %f2, %f0;
    mul.f32 %f5, %f5, 0f3FB8AA3B;
    ex2.approx.f32 %f5, %f5;        // w_s = exp(m_s - m_max)
    fma.rn.f32 %f3, %f1, %f5, %f3;  // sum_l += l_s * w_s

    cvt.u64.u32 %rd8, %r2;
    mul.lo.u64 %rd8, %rd5, %rd8;
    cvt.u64.u32 %rd9, %r6;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd0, %rd8;
    ld.global.f32 %f6, [%rd8];      // o_s
    fma.rn.f32 %f4, %f6, %f5, %f4;
COMB_ACC_NEXT:
    add.u32 %r8, %r8, 1;
    bra COMB_ACC;

COMB_STORE:
    setp.gt.f32 %p4, %f3, 0f00000000;
    mov.f32 %f7, 0f00000000;
    @%p4 div.rn.f32 %f7, %f4, %f3;
    mul.wide.u32 %rd10, %r7, %r2;
    cvt.u64.u32 %rd11, %r6;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd3, %rd10;
    st.global.f32 [%rd10], %f7;
COMB_EXIT:
    ret;
}

// =============================================================================
// 8. nb_argmax_stage1_f32 & nb_argmax_stage2_f32
//    Finite-only lowest-index argmax over `vocab` logits for `batch` rows.
//    Stage1 Grid: (ceil(vocab/2048), batch, 1), Block: (256, 1, 1)
//    Stage2 Grid: (batch, 1, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_argmax_stage1_f32(
    .param .u64 p_logits,
    .param .u64 p_out_val,
    .param .u64 p_out_idx,
    .param .u32 p_vocab,
    .param .u32 p_batch
) {
    .shared .align 16 .f32 sval[8];
    .shared .align 16 .u32 sidx[8];
    .reg .pred %p<8>;
    .reg .b32 %r<16>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_out_val];
    ld.param.u64 %rd2, [p_out_idx];
    ld.param.u32 %r0, [p_vocab];
    ld.param.u32 %r1, [p_batch];

    mov.u32 %r2, %ctaid.x;          // chunk
    mov.u32 %r3, %ctaid.y;          // b
    mov.u32 %r4, %tid.x;            // tid 0..255
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra AM1_EXIT;

    mul.wide.u32 %rd3, %r3, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;       // logits_row

    shl.b32 %r5, %r2, 11;           // chunk_base = chunk * 2048
    add.u32 %r6, %r5, 2048;
    min.u32 %r6, %r6, %r0;          // chunk_end

    mov.f32 %f0, 0fFF800000;        // -inf
    mov.u32 %r7, 0xFFFFFFFF;        // sentinel idx
    add.u32 %r8, %r5, %r4;
AM1_SCAN:
    setp.ge.u32 %p1, %r8, %r6;
    @%p1 bra AM1_SCAN_DONE;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd5, %rd4, %rd5;
    ld.global.nc.f32 %f1, [%rd5];
    // Reject NaN and +/-inf: finite iff (bits & 0x7F800000) != 0x7F800000
    mov.b32 %r9, %f1;
    and.b32 %r9, %r9, 0x7F800000;
    setp.eq.u32 %p2, %r9, 0x7F800000;
    @%p2 bra AM1_SCAN_NEXT;
    setp.gt.f32 %p3, %f1, %f0;
    setp.eq.f32 %p4, %f1, %f0;
    setp.lt.u32 %p5, %r8, %r7;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    selp.f32 %f0, %f1, %f0, %p3;
    selp.u32 %r7, %r8, %r7, %p3;
AM1_SCAN_NEXT:
    add.u32 %r8, %r8, 256;
    bra AM1_SCAN;
AM1_SCAN_DONE:
    // Warp butterfly reduction (16, 8, 4, 2, 1)
    mov.u32 %r10, 16;
AM1_WRED:
    setp.eq.u32 %p1, %r10, 0;
    @%p1 bra AM1_WRED_DONE;
    shfl.sync.bfly.b32 %f2, %f0, %r10, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r11, %r7, %r10, 31, 0xffffffff;
    setp.ne.u32 %p6, %r11, 0xFFFFFFFF;
    setp.eq.u32 %p7, %r7, 0xFFFFFFFF;
    setp.gt.f32 %p3, %f2, %f0;
    setp.eq.f32 %p4, %f2, %f0;
    setp.lt.u32 %p5, %r11, %r7;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    or.pred %p3, %p3, %p7;
    and.pred %p3, %p3, %p6;
    selp.f32 %f0, %f2, %f0, %p3;
    selp.u32 %r7, %r11, %r7, %p3;
    shr.u32 %r10, %r10, 1;
    bra AM1_WRED;
AM1_WRED_DONE:
    shr.u32 %r12, %r4, 5;
    and.b32 %r13, %r4, 31;
    setp.eq.u32 %p1, %r13, 0;
    mov.u64 %rd6, sval;
    mov.u64 %rd7, sidx;
    mul.wide.u32 %rd8, %r12, 4;
    add.u64 %rd9, %rd6, %rd8;
    @%p1 st.shared.f32 [%rd9], %f0;
    add.u64 %rd9, %rd7, %rd8;
    @%p1 st.shared.u32 [%rd9], %r7;
    bar.sync 0;

    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra AM1_EXIT;
    mov.f32 %f0, 0fFF800000;
    mov.u32 %r7, 0xFFFFFFFF;
    mov.u32 %r14, 0;
AM1_FINAL:
    setp.ge.u32 %p2, %r14, 8;
    @%p2 bra AM1_STORE;
    mul.wide.u32 %rd8, %r14, 4;
    add.u64 %rd9, %rd6, %rd8; ld.shared.f32 %f2, [%rd9];
    add.u64 %rd9, %rd7, %rd8; ld.shared.u32 %r11, [%rd9];
    setp.ne.u32 %p6, %r11, 0xFFFFFFFF;
    setp.eq.u32 %p7, %r7, 0xFFFFFFFF;
    setp.gt.f32 %p3, %f2, %f0;
    setp.eq.f32 %p4, %f2, %f0;
    setp.lt.u32 %p5, %r11, %r7;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    or.pred %p3, %p3, %p7;
    and.pred %p3, %p3, %p6;
    selp.f32 %f0, %f2, %f0, %p3;
    selp.u32 %r7, %r11, %r7, %p3;
    add.u32 %r14, %r14, 1;
    bra AM1_FINAL;
AM1_STORE:
    mov.u32 %r15, %nctaid.x;
    mad.lo.u32 %r15, %r3, %r15, %r2;
    mul.wide.u32 %rd8, %r15, 4;
    add.u64 %rd9, %rd1, %rd8; st.global.f32 [%rd9], %f0;
    add.u64 %rd9, %rd2, %rd8; st.global.u32 [%rd9], %r7;
AM1_EXIT:
    ret;
}

.visible .entry nb_argmax_stage2_f32(
    .param .u64 p_in_val,
    .param .u64 p_in_idx,
    .param .u64 p_out_tok,
    .param .u32 p_n_chunks,
    .param .u32 p_batch
) {
    .shared .align 16 .f32 sval[8];
    .shared .align 16 .u32 sidx[8];
    .reg .pred %p<8>;
    .reg .b32 %r<14>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_in_val];
    ld.param.u64 %rd1, [p_in_idx];
    ld.param.u64 %rd2, [p_out_tok];
    ld.param.u32 %r0, [p_n_chunks];
    ld.param.u32 %r1, [p_batch];

    mov.u32 %r2, %ctaid.x;          // b
    mov.u32 %r3, %tid.x;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra AM2_EXIT;

    mul.wide.u32 %rd3, %r2, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;

    mov.f32 %f0, 0fFF800000;
    mov.u32 %r4, 0xFFFFFFFF;
    mov.u32 %r5, %r3;
AM2_SCAN:
    setp.ge.u32 %p1, %r5, %r0;
    @%p1 bra AM2_WRED_INIT;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd4, %rd6; ld.global.f32 %f1, [%rd7];
    add.u64 %rd7, %rd5, %rd6; ld.global.u32 %r6, [%rd7];
    setp.ne.u32 %p6, %r6, 0xFFFFFFFF;
    setp.eq.u32 %p7, %r4, 0xFFFFFFFF;
    setp.gt.f32 %p3, %f1, %f0;
    setp.eq.f32 %p4, %f1, %f0;
    setp.lt.u32 %p5, %r6, %r4;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    or.pred %p3, %p3, %p7;
    and.pred %p3, %p3, %p6;
    selp.f32 %f0, %f1, %f0, %p3;
    selp.u32 %r4, %r6, %r4, %p3;
    add.u32 %r5, %r5, 256;
    bra AM2_SCAN;
AM2_WRED_INIT:
    mov.u32 %r7, 16;
AM2_WRED:
    setp.eq.u32 %p1, %r7, 0;
    @%p1 bra AM2_WRED_DONE;
    shfl.sync.bfly.b32 %f2, %f0, %r7, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r8, %r4, %r7, 31, 0xffffffff;
    setp.ne.u32 %p6, %r8, 0xFFFFFFFF;
    setp.eq.u32 %p7, %r4, 0xFFFFFFFF;
    setp.gt.f32 %p3, %f2, %f0;
    setp.eq.f32 %p4, %f2, %f0;
    setp.lt.u32 %p5, %r8, %r4;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    or.pred %p3, %p3, %p7;
    and.pred %p3, %p3, %p6;
    selp.f32 %f0, %f2, %f0, %p3;
    selp.u32 %r4, %r8, %r4, %p3;
    shr.u32 %r7, %r7, 1;
    bra AM2_WRED;
AM2_WRED_DONE:
    shr.u32 %r9, %r3, 5;
    and.b32 %r10, %r3, 31;
    setp.eq.u32 %p1, %r10, 0;
    mov.u64 %rd6, sval;
    mov.u64 %rd7, sidx;
    mul.wide.u32 %rd8, %r9, 4;
    add.u64 %rd9, %rd6, %rd8; @%p1 st.shared.f32 [%rd9], %f0;
    add.u64 %rd9, %rd7, %rd8; @%p1 st.shared.u32 [%rd9], %r4;
    bar.sync 0;

    setp.ne.u32 %p1, %r3, 0;
    @%p1 bra AM2_EXIT;
    mov.f32 %f0, 0fFF800000;
    mov.u32 %r4, 0xFFFFFFFF;
    mov.u32 %r11, 0;
AM2_FINAL:
    setp.ge.u32 %p2, %r11, 8;
    @%p2 bra AM2_STORE;
    mul.wide.u32 %rd8, %r11, 4;
    add.u64 %rd9, %rd6, %rd8; ld.shared.f32 %f2, [%rd9];
    add.u64 %rd9, %rd7, %rd8; ld.shared.u32 %r8, [%rd9];
    setp.ne.u32 %p6, %r8, 0xFFFFFFFF;
    setp.eq.u32 %p7, %r4, 0xFFFFFFFF;
    setp.gt.f32 %p3, %f2, %f0;
    setp.eq.f32 %p4, %f2, %f0;
    setp.lt.u32 %p5, %r8, %r4;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    or.pred %p3, %p3, %p7;
    and.pred %p3, %p3, %p6;
    selp.f32 %f0, %f2, %f0, %p3;
    selp.u32 %r4, %r8, %r4, %p3;
    add.u32 %r11, %r11, 1;
    bra AM2_FINAL;
AM2_STORE:
    setp.eq.u32 %p7, %r4, 0xFFFFFFFF;
    selp.u32 %r4, 0, %r4, %p7;
    mul.wide.u32 %rd8, %r2, 4;
    add.u64 %rd9, %rd2, %rd8;
    st.global.u32 [%rd9], %r4;
AM2_EXIT:
    ret;
}

// =============================================================================
// 9. nb_copy_tap_f32(src, dst, hidden, batch, n_taps, tap_idx)
//    Copies src[b, d] -> dst[(b * n_taps + tap_idx) * hidden + d].
//    Grid: (ceil(hidden/256), batch, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_copy_tap_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_hidden,
    .param .u32 p_batch,
    .param .u32 p_n_taps,
    .param .u32 p_tap_idx
) {
    .reg .pred %p<3>;
    .reg .b32 %r<10>;
    .reg .u64 %rd<6>;
    .reg .f32 %f0;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r2, [p_n_taps];
    ld.param.u32 %r3, [p_tap_idx];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, 256, %r6;
    setp.ge.u32 %p0, %r5, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra TAP_EXIT;

    mul.wide.u32 %rd2, %r5, %r0;
    cvt.u64.u32 %rd3, %r7;
    add.u64 %rd2, %rd2, %rd3;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd2, %rd0, %rd2;
    ld.global.f32 %f0, [%rd2];

    mad.lo.u32 %r8, %r5, %r2, %r3;  // b * n_taps + tap_idx
    mul.wide.u32 %rd4, %r8, %r0;
    add.u64 %rd4, %rd4, %rd3;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd1, %rd4;
    st.global.f32 [%rd4], %f0;
TAP_EXIT:
    ret;
}

// =============================================================================
// 10. nb_head_norm_rope_neox_kv_f32
//     DFlash2 fused per-head RMSNorm + NEOX half-split (d, d+hd/2) RoPE + FP16 KV store.
//     When do_q != 0: normalizes & rotates Q[b, head] in-place.
//     When head < n_kv_heads: normalizes & rotates K[b, head] and stores FP16 K & V
//     into draft KV cache at (layer_slot, pos0 + b, head).
//     Grid: (n_heads, batch, 1), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_head_norm_rope_neox_kv_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_qn,
    .param .u64 p_kn,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_inv_freq,
    .param .u64 p_pos_ptr,
    .param .u32 p_batch,
    .param .u32 p_n_heads,
    .param .u32 p_n_kv_heads,
    .param .u32 p_head_dim,
    .param .u32 p_layer_slot,
    .param .u32 p_ctx_cap,
    .param .f32 p_eps,
    .param .u32 p_do_q
) {
    .shared .align 16 .f32 smem[128];
    .shared .align 16 .f32 sred[4];
    .reg .pred %p<7>;
    .reg .b16 %h<2>;
    .reg .b32 %r<20>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<16>;
    .reg .f64 %fd<6>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k];
    ld.param.u64 %rd2, [p_v];
    ld.param.u64 %rd3, [p_qn];
    ld.param.u64 %rd4, [p_kn];
    ld.param.u64 %rd5, [p_kc];
    ld.param.u64 %rd6, [p_vc];
    ld.param.u64 %rd7, [p_inv_freq];
    ld.param.u64 %rd8, [p_pos_ptr];
    ld.param.u32 %r0, [p_batch];
    ld.param.u32 %r1, [p_n_heads];
    ld.param.u32 %r2, [p_n_kv_heads];
    ld.param.u32 %r3, [p_head_dim];
    ld.param.u32 %r4, [p_layer_slot];
    ld.param.u32 %r5, [p_ctx_cap];
    ld.param.f32 %f0, [p_eps];
    ld.param.u32 %r6, [p_do_q];

    mov.u32 %r7, %ctaid.x;          // head (CTA-uniform)
    mov.u32 %r8, %ctaid.y;          // b    (CTA-uniform)
    mov.u32 %r9, %tid.x;            // d in 0..128
    setp.ge.u32 %p0, %r7, %r1;
    setp.ge.u32 %p1, %r8, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra HN_EXIT;

    ld.global.u32 %r10, [%rd8];     // pos0 (CTA-uniform)
    add.u32 %r11, %r10, %r8;        // pos = pos0 + b
    setp.ge.u32 %p1, %r11, %r5;
    @%p1 bra HN_EXIT;

    shr.u32 %r12, %r3, 1;           // half = head_dim / 2
    setp.lt.u32 %p2, %r9, %r3;      // active d
    setp.lt.u32 %p3, %r9, %r12;     // lo half?
    sub.u32 %r13, %r9, %r12;
    selp.u32 %r14, %r9, %r13, %p3;  // freq_i in 0..half

    // Compute exact f64-reduced cos & sin for freq_i
    mov.f32 %f1, 0f3F800000;
    mov.f32 %f2, 0f00000000;
    @!%p2 bra HN_NO_TRIG;
    mul.wide.u32 %rd9, %r14, 8;
    add.u64 %rd9, %rd7, %rd9;
    ld.global.nc.f64 %fd0, [%rd9];
    cvt.rn.f64.u32 %fd1, %r11;
    mul.rn.f64 %fd2, %fd1, %fd0;
    mul.rn.f64 %fd3, %fd2, 0d3FC45F306DC9C883;
    cvt.rni.f64.f64 %fd3, %fd3;
    fma.rn.f64 %fd4, %fd3, 0dC01921FB54442D18, %fd2;
    cvt.rn.f32.f64 %f3, %fd4;
    cos.approx.f32 %f1, %f3;
    sin.approx.f32 %f2, %f3;
HN_NO_TRIG:
    shr.u32 %r15, %r9, 5;           // warp 0..3
    and.b32 %r16, %r9, 31;          // lane
    setp.eq.u32 %p4, %r16, 0;
    mov.u64 %rd18, smem;
    mov.u64 %rd19, sred;

    // --- Part A: Q head RMSNorm + NEOX RoPE (CTA-uniform branch on do_q) ---
    setp.eq.u32 %p5, %r6, 0;
    @%p5 bra HN_DO_KV;

    mad.lo.u32 %r17, %r8, %r1, %r7;
    mul.wide.u32 %rd10, %r17, %r3;
    cvt.u64.u32 %rd11, %r9;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd0, %rd10;     // q_ptr

    mov.f32 %f4, 0f00000000;
    @%p2 ld.global.f32 %f4, [%rd10];
    mul.f32 %f5, %f4, %f4;
    shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 8,  31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 4,  31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 2,  31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 1,  31, 0xffffffff; add.f32 %f5, %f5, %f6;
    mul.wide.u32 %rd12, %r15, 4;
    add.u64 %rd12, %rd19, %rd12;
    @%p4 st.shared.f32 [%rd12], %f5;
    bar.sync 0;

    ld.shared.f32 %f6, [%rd19];
    ld.shared.f32 %f7, [%rd19 + 4];
    ld.shared.f32 %f8, [%rd19 + 8];
    ld.shared.f32 %f9, [%rd19 + 12];
    add.f32 %f6, %f6, %f7;
    add.f32 %f8, %f8, %f9;
    add.f32 %f6, %f6, %f8;
    cvt.rn.f32.u32 %f7, %r3;
    div.rn.f32 %f6, %f6, %f7;
    add.f32 %f6, %f6, %f0;
    sqrt.rn.f32 %f6, %f6;
    rcp.rn.f32 %f6, %f6;            // inv_rms

    mov.f32 %f8, 0f00000000;
    mul.wide.u32 %rd13, %r9, 4;
    add.u64 %rd14, %rd3, %rd13;
    @%p2 ld.global.nc.f32 %f8, [%rd14];
    mul.f32 %f4, %f4, %f6;
    mul.f32 %f4, %f4, %f8;          // normed_q[d]
    add.u64 %rd14, %rd18, %rd13;
    st.shared.f32 [%rd14], %f4;
    bar.sync 0;

    // Partner index: lo -> d + half, hi -> d - half
    add.u32 %r18, %r9, %r12;
    selp.u32 %r18, %r18, %r13, %p3;
    mov.f32 %f9, 0f00000000;
    mul.wide.u32 %rd14, %r18, 4;
    add.u64 %rd14, %rd18, %rd14;
    @%p2 ld.shared.f32 %f9, [%rd14]; // partner
    // lo: x*cos - partner*sin ; hi: x*cos + partner*sin
    neg.f32 %f10, %f2;
    selp.f32 %f10, %f10, %f2, %p3;
    mul.f32 %f11, %f4, %f1;
    fma.rn.f32 %f11, %f9, %f10, %f11;
    @%p2 st.global.f32 [%rd10], %f11;
    bar.sync 0;

HN_DO_KV:
    // CTA-uniform branch: head >= n_kv_heads exits cleanly
    setp.ge.u32 %p6, %r7, %r2;
    @%p6 bra HN_EXIT;

    mad.lo.u32 %r17, %r8, %r2, %r7;
    mul.wide.u32 %rd10, %r17, %r3;
    cvt.u64.u32 %rd11, %r9;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd12, %rd1, %rd10;     // k_ptr
    add.u64 %rd13, %rd2, %rd10;     // v_ptr

    mov.f32 %f4, 0f00000000;
    @%p2 ld.global.f32 %f4, [%rd12];
    mul.f32 %f5, %f4, %f4;
    shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 8,  31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 4,  31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 2,  31, 0xffffffff; add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 1,  31, 0xffffffff; add.f32 %f5, %f5, %f6;
    mul.wide.u32 %rd14, %r15, 4;
    add.u64 %rd14, %rd19, %rd14;
    @%p4 st.shared.f32 [%rd14], %f5;
    bar.sync 0;

    ld.shared.f32 %f6, [%rd19];
    ld.shared.f32 %f7, [%rd19 + 4];
    ld.shared.f32 %f8, [%rd19 + 8];
    ld.shared.f32 %f9, [%rd19 + 12];
    add.f32 %f6, %f6, %f7;
    add.f32 %f8, %f8, %f9;
    add.f32 %f6, %f6, %f8;
    cvt.rn.f32.u32 %f7, %r3;
    div.rn.f32 %f6, %f6, %f7;
    add.f32 %f6, %f6, %f0;
    sqrt.rn.f32 %f6, %f6;
    rcp.rn.f32 %f6, %f6;

    mov.f32 %f8, 0f00000000;
    mul.wide.u32 %rd14, %r9, 4;
    add.u64 %rd15, %rd4, %rd14;
    @%p2 ld.global.nc.f32 %f8, [%rd15];
    mul.f32 %f4, %f4, %f6;
    mul.f32 %f4, %f4, %f8;
    add.u64 %rd15, %rd18, %rd14;
    st.shared.f32 [%rd15], %f4;
    bar.sync 0;

    add.u32 %r18, %r9, %r12;
    selp.u32 %r18, %r18, %r13, %p3;
    mov.f32 %f9, 0f00000000;
    mul.wide.u32 %rd15, %r18, 4;
    add.u64 %rd15, %rd18, %rd15;
    @%p2 ld.shared.f32 %f9, [%rd15];
    neg.f32 %f10, %f2;
    selp.f32 %f10, %f10, %f2, %p3;
    mul.f32 %f11, %f4, %f1;
    fma.rn.f32 %f11, %f9, %f10, %f11; // k_rot

    mov.f32 %f12, 0f00000000;
    @%p2 ld.global.f32 %f12, [%rd13]; // v

    // Store FP16 K & V into KV cache
    mul.wide.u32 %rd15, %r4, %r5;
    cvt.u64.u32 %rd16, %r11;
    add.u64 %rd15, %rd15, %rd16;
    cvt.u64.u32 %rd16, %r2;
    mul.lo.u64 %rd15, %rd15, %rd16;
    cvt.u64.u32 %rd16, %r7;
    add.u64 %rd15, %rd15, %rd16;
    cvt.u64.u32 %rd16, %r3;
    mul.lo.u64 %rd15, %rd15, %rd16;
    add.u64 %rd15, %rd15, %rd11;
    shl.b64 %rd15, %rd15, 1;

    cvt.rn.f16.f32 %h0, %f11;
    cvt.rn.f16.f32 %h1, %f12;
    add.u64 %rd16, %rd5, %rd15;
    @%p2 st.global.u16 [%rd16], %h0;
    add.u64 %rd17, %rd6, %rd15;
    @%p2 st.global.u16 [%rd17], %h1;
HN_EXIT:
    ret;
}

// =============================================================================
// 11. nb_dflash2_conv_f32(x, dyn_coeff, base_w, out, rows, hidden, block_size, groups, side)
//     Two-tap grouped dynamic convolution for DFlash2.
//     Grid: (ceil(hidden/256), rows, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_dflash2_conv_f32(
    .param .u64 p_x,
    .param .u64 p_dyn,
    .param .u64 p_base,
    .param .u64 p_out,
    .param .u32 p_rows,
    .param .u32 p_hidden,
    .param .u32 p_block_size,
    .param .u32 p_groups,
    .param .u32 p_side
) {
    .reg .pred %p<4>;
    .reg .b32 %r<18>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_dyn];
    ld.param.u64 %rd2, [p_base];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_hidden];
    ld.param.u32 %r2, [p_block_size];
    ld.param.u32 %r3, [p_groups];
    ld.param.u32 %r4, [p_side];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ctaid.y;          // r
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r8, %r5, 256, %r7;  // ch
    setp.ge.u32 %p0, %r6, %r0;
    setp.ge.u32 %p1, %r8, %r1;
    or.pred %p0, %p0, %p1;
    @%p0 bra CONV_EXIT;

    div.u32 %r9, %r1, %r3;          // group_size = hidden / groups
    div.u32 %r10, %r8, %r9;         // g = ch / group_size

    // d_off = r * 4 * groups + side * 2 * groups
    shl.b32 %r11, %r3, 2;           // 4 * groups
    shl.b32 %r12, %r3, 1;           // 2 * groups
    mul.lo.u32 %r13, %r6, %r11;
    mad.lo.u32 %r13, %r4, %r12, %r13;
    add.u32 %r14, %r13, %r10;       // d_off + g
    add.u32 %r15, %r14, %r3;        // d_off + groups + g

    mul.wide.u32 %rd4, %r14, 4;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.f32 %f0, [%rd4];   // dyn0
    mul.wide.u32 %rd4, %r15, 4;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.f32 %f1, [%rd4];   // dyn1

    // base indices: (side*2)*hidden + ch and (side*2+1)*hidden + ch
    shl.b32 %r16, %r4, 1;           // side * 2
    mul.wide.u32 %rd5, %r16, %r1;
    cvt.u64.u32 %rd6, %r8;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd7, %rd2, %rd5;
    ld.global.nc.f32 %f2, [%rd7];   // base0
    mul.wide.u32 %rd8, %r1, 4;
    add.u64 %rd7, %rd7, %rd8;
    ld.global.nc.f32 %f3, [%rd7];   // base1

    add.f32 %f2, %f2, %f0;          // c0
    add.f32 %f3, %f3, %f1;          // c1

    mul.wide.u32 %rd9, %r6, %r1;
    add.u64 %rd9, %rd9, %rd6;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd0, %rd9;
    ld.global.f32 %f4, [%rd10];     // x[r, ch]
    mul.f32 %f5, %f2, %f4;          // y = c0 * x[r, ch]

    rem.u32 %r17, %r6, %r2;         // r % block_size
    setp.ge.u32 %p2, %r17, 1;
    @!%p2 bra CONV_STORE;
    sub.u64 %rd10, %rd10, %rd8;
    ld.global.f32 %f6, [%rd10];     // x[r - 1, ch]
    fma.rn.f32 %f5, %f3, %f6, %f5;
CONV_STORE:
    add.u64 %rd11, %rd3, %rd9;
    st.global.f32 [%rd11], %f5;
CONV_EXIT:
    ret;
}

// =============================================================================
// 12. nb_topk16_stage1_f32 & nb_topk16_stage2_f32
//     Exact finite-only top-K (K <= 16) candidate selection per row via
//     K cooperative max-selection passes (deterministic lowest-index tie-break).
//     Stage1 Grid: (ceil(vocab/2048), rows, 1), Block: (256, 1, 1)
//     Stage2 Grid: (rows, 1, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_topk16_stage1_f32(
    .param .u64 p_logits,
    .param .u64 p_out_val,
    .param .u64 p_out_idx,
    .param .u32 p_vocab,
    .param .u32 p_rows,
    .param .u32 p_top_k
) {
    .shared .align 16 .f32 sval[8];
    .shared .align 16 .u32 sidx[8];
    .shared .align 16 .u32 spicked[16];
    .reg .pred %p<10>;
    .reg .b32 %r<22>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_out_val];
    ld.param.u64 %rd2, [p_out_idx];
    ld.param.u32 %r0, [p_vocab];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_top_k];
    min.u32 %r2, %r2, 16;

    mov.u32 %r3, %ctaid.x;          // chunk
    mov.u32 %r4, %ctaid.y;          // row
    mov.u32 %r5, %tid.x;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra TK1_EXIT;

    mul.wide.u32 %rd3, %r4, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;

    shl.b32 %r6, %r3, 11;
    add.u32 %r7, %r6, 2048;
    min.u32 %r7, %r7, %r0;

    mov.u64 %rd8, sval;
    mov.u64 %rd9, sidx;
    mov.u64 %rd10, spicked;

    // Out base = ((row * n_chunks) + chunk) * top_k
    mov.u32 %r19, %nctaid.x;
    mad.lo.u32 %r19, %r4, %r19, %r3;
    mul.wide.u32 %rd11, %r19, %r2;

    mov.u32 %r8, 0;                 // pass k = 0..top_k
TK1_PASS:
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra TK1_EXIT;

    mov.f32 %f0, 0fFF800000;
    mov.u32 %r9, 0xFFFFFFFF;
    add.u32 %r10, %r6, %r5;
TK1_SCAN:
    setp.ge.u32 %p2, %r10, %r7;
    @%p2 bra TK1_WRED_INIT;
    // Check if r10 was already picked in spicked[0..r8]
    mov.u32 %r11, 0;
    setp.eq.u32 %p8, %r11, 1;       // false
TK1_CHK:
    setp.ge.u32 %p3, %r11, %r8;
    @%p3 bra TK1_CHK_DONE;
    mul.wide.u32 %rd5, %r11, 4;
    add.u64 %rd5, %rd10, %rd5;
    ld.shared.u32 %r12, [%rd5];
    setp.eq.u32 %p4, %r12, %r10;
    or.pred %p8, %p8, %p4;
    add.u32 %r11, %r11, 1;
    bra TK1_CHK;
TK1_CHK_DONE:
    @%p8 bra TK1_SCAN_NEXT;

    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd5, %rd4, %rd5;
    ld.global.nc.f32 %f1, [%rd5];
    mov.b32 %r13, %f1;
    and.b32 %r13, %r13, 0x7F800000;
    setp.eq.u32 %p3, %r13, 0x7F800000;
    @%p3 bra TK1_SCAN_NEXT;
    setp.eq.u32 %p9, %r9, 0xFFFFFFFF;
    setp.gt.f32 %p4, %f1, %f0;
    setp.eq.f32 %p5, %f1, %f0;
    setp.lt.u32 %p6, %r10, %r9;
    and.pred %p5, %p5, %p6;
    or.pred %p4, %p4, %p5;
    or.pred %p4, %p4, %p9;
    selp.f32 %f0, %f1, %f0, %p4;
    selp.u32 %r9, %r10, %r9, %p4;
TK1_SCAN_NEXT:
    add.u32 %r10, %r10, 256;
    bra TK1_SCAN;

TK1_WRED_INIT:
    mov.u32 %r14, 16;
TK1_WRED:
    setp.eq.u32 %p2, %r14, 0;
    @%p2 bra TK1_WRED_DONE;
    shfl.sync.bfly.b32 %f2, %f0, %r14, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r15, %r9, %r14, 31, 0xffffffff;
    setp.ne.u32 %p7, %r15, 0xFFFFFFFF;
    setp.eq.u32 %p9, %r9, 0xFFFFFFFF;
    setp.gt.f32 %p4, %f2, %f0;
    setp.eq.f32 %p5, %f2, %f0;
    setp.lt.u32 %p6, %r15, %r9;
    and.pred %p5, %p5, %p6;
    or.pred %p4, %p4, %p5;
    or.pred %p4, %p4, %p9;
    and.pred %p4, %p4, %p7;
    selp.f32 %f0, %f2, %f0, %p4;
    selp.u32 %r9, %r15, %r9, %p4;
    shr.u32 %r14, %r14, 1;
    bra TK1_WRED;
TK1_WRED_DONE:
    shr.u32 %r16, %r5, 5;
    and.b32 %r17, %r5, 31;
    setp.eq.u32 %p2, %r17, 0;
    mul.wide.u32 %rd5, %r16, 4;
    add.u64 %rd6, %rd8, %rd5; @%p2 st.shared.f32 [%rd6], %f0;
    add.u64 %rd6, %rd9, %rd5; @%p2 st.shared.u32 [%rd6], %r9;
    bar.sync 0;

    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra TK1_WAIT;
    mov.f32 %f0, 0fFF800000;
    mov.u32 %r9, 0xFFFFFFFF;
    mov.u32 %r18, 0;
TK1_FIN:
    setp.ge.u32 %p3, %r18, 8;
    @%p3 bra TK1_REC;
    mul.wide.u32 %rd5, %r18, 4;
    add.u64 %rd6, %rd8, %rd5; ld.shared.f32 %f2, [%rd6];
    add.u64 %rd6, %rd9, %rd5; ld.shared.u32 %r15, [%rd6];
    setp.ne.u32 %p7, %r15, 0xFFFFFFFF;
    setp.eq.u32 %p9, %r9, 0xFFFFFFFF;
    setp.gt.f32 %p4, %f2, %f0;
    setp.eq.f32 %p5, %f2, %f0;
    setp.lt.u32 %p6, %r15, %r9;
    and.pred %p5, %p5, %p6;
    or.pred %p4, %p4, %p5;
    or.pred %p4, %p4, %p9;
    and.pred %p4, %p4, %p7;
    selp.f32 %f0, %f2, %f0, %p4;
    selp.u32 %r9, %r15, %r9, %p4;
    add.u32 %r18, %r18, 1;
    bra TK1_FIN;
TK1_REC:
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd10, %rd5;
    st.shared.u32 [%rd6], %r9;
    cvt.u64.u32 %rd5, %r8;
    add.u64 %rd5, %rd11, %rd5;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd1, %rd5; st.global.f32 [%rd6], %f0;
    add.u64 %rd6, %rd2, %rd5; st.global.u32 [%rd6], %r9;
TK1_WAIT:
    bar.sync 0;
    add.u32 %r8, %r8, 1;
    bra TK1_PASS;
TK1_EXIT:
    ret;
}

.visible .entry nb_topk16_stage2_f32(
    .param .u64 p_in_val,
    .param .u64 p_in_idx,
    .param .u64 p_out_val,
    .param .u64 p_out_idx,
    .param .u32 p_n_items,
    .param .u32 p_rows,
    .param .u32 p_top_k
) {
    .shared .align 16 .f32 sval[8];
    .shared .align 16 .u32 sidx[8];
    .shared .align 16 .u32 spicked[16];
    .reg .pred %p<10>;
    .reg .b32 %r<22>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_in_val];
    ld.param.u64 %rd1, [p_in_idx];
    ld.param.u64 %rd2, [p_out_val];
    ld.param.u64 %rd3, [p_out_idx];
    ld.param.u32 %r0, [p_n_items];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_top_k];
    min.u32 %r2, %r2, 16;

    mov.u32 %r3, %ctaid.x;          // row
    mov.u32 %r4, %tid.x;
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra TK2_EXIT;

    mul.wide.u32 %rd4, %r3, %r0;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;

    mov.u64 %rd8, sval;
    mov.u64 %rd9, sidx;
    mov.u64 %rd10, spicked;
    mul.wide.u32 %rd11, %r3, %r2;

    mov.u32 %r5, 0;
TK2_PASS:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra TK2_EXIT;

    mov.f32 %f0, 0fFF800000;
    mov.u32 %r6, 0xFFFFFFFF;
    mov.u32 %r7, %r4;
TK2_SCAN:
    setp.ge.u32 %p2, %r7, %r0;
    @%p2 bra TK2_WRED_INIT;
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd4, %rd6, %rd7; ld.global.u32 %r8, [%rd4];
    setp.eq.u32 %p3, %r8, 0xFFFFFFFF;
    @%p3 bra TK2_SCAN_NEXT;

    // Skip if vocab id r8 already picked in spicked[0..r5]
    mov.u32 %r9, 0;
    setp.eq.u32 %p8, %r9, 1;
TK2_CHK:
    setp.ge.u32 %p3, %r9, %r5;
    @%p3 bra TK2_CHK_DONE;
    mul.wide.u32 %rd4, %r9, 4;
    add.u64 %rd4, %rd10, %rd4;
    ld.shared.u32 %r10, [%rd4];
    setp.eq.u32 %p4, %r10, %r8;
    or.pred %p8, %p8, %p4;
    add.u32 %r9, %r9, 1;
    bra TK2_CHK;
TK2_CHK_DONE:
    @%p8 bra TK2_SCAN_NEXT;

    add.u64 %rd4, %rd5, %rd7; ld.global.f32 %f1, [%rd4];
    setp.eq.u32 %p9, %r6, 0xFFFFFFFF;
    setp.gt.f32 %p4, %f1, %f0;
    setp.eq.f32 %p5, %f1, %f0;
    setp.lt.u32 %p6, %r8, %r6;
    and.pred %p5, %p5, %p6;
    or.pred %p4, %p4, %p5;
    or.pred %p4, %p4, %p9;
    selp.f32 %f0, %f1, %f0, %p4;
    selp.u32 %r6, %r8, %r6, %p4;
TK2_SCAN_NEXT:
    add.u32 %r7, %r7, 256;
    bra TK2_SCAN;

TK2_WRED_INIT:
    mov.u32 %r11, 16;
TK2_WRED:
    setp.eq.u32 %p2, %r11, 0;
    @%p2 bra TK2_WRED_DONE;
    shfl.sync.bfly.b32 %f2, %f0, %r11, 31, 0xffffffff;
    shfl.sync.bfly.b32 %r12, %r6, %r11, 31, 0xffffffff;
    setp.ne.u32 %p7, %r12, 0xFFFFFFFF;
    setp.eq.u32 %p9, %r6, 0xFFFFFFFF;
    setp.gt.f32 %p4, %f2, %f0;
    setp.eq.f32 %p5, %f2, %f0;
    setp.lt.u32 %p6, %r12, %r6;
    and.pred %p5, %p5, %p6;
    or.pred %p4, %p4, %p5;
    or.pred %p4, %p4, %p9;
    and.pred %p4, %p4, %p7;
    selp.f32 %f0, %f2, %f0, %p4;
    selp.u32 %r6, %r12, %r6, %p4;
    shr.u32 %r11, %r11, 1;
    bra TK2_WRED;
TK2_WRED_DONE:
    shr.u32 %r13, %r4, 5;
    and.b32 %r14, %r4, 31;
    setp.eq.u32 %p2, %r14, 0;
    mul.wide.u32 %rd4, %r13, 4;
    add.u64 %rd7, %rd8, %rd4; @%p2 st.shared.f32 [%rd7], %f0;
    add.u64 %rd7, %rd9, %rd4; @%p2 st.shared.u32 [%rd7], %r6;
    bar.sync 0;

    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra TK2_WAIT;
    mov.f32 %f0, 0fFF800000;
    mov.u32 %r6, 0xFFFFFFFF;
    mov.u32 %r15, 0;
TK2_FIN:
    setp.ge.u32 %p3, %r15, 8;
    @%p3 bra TK2_REC;
    mul.wide.u32 %rd4, %r15, 4;
    add.u64 %rd7, %rd8, %rd4; ld.shared.f32 %f2, [%rd7];
    add.u64 %rd7, %rd9, %rd4; ld.shared.u32 %r12, [%rd7];
    setp.ne.u32 %p7, %r12, 0xFFFFFFFF;
    setp.eq.u32 %p9, %r6, 0xFFFFFFFF;
    setp.gt.f32 %p4, %f2, %f0;
    setp.eq.f32 %p5, %f2, %f0;
    setp.lt.u32 %p6, %r12, %r6;
    and.pred %p5, %p5, %p6;
    or.pred %p4, %p4, %p5;
    or.pred %p4, %p4, %p9;
    and.pred %p4, %p4, %p7;
    selp.f32 %f0, %f2, %f0, %p4;
    selp.u32 %r6, %r12, %r6, %p4;
    add.u32 %r15, %r15, 1;
    bra TK2_FIN;
TK2_REC:
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd7, %rd10, %rd4;
    st.shared.u32 [%rd7], %r6;
    cvt.u64.u32 %rd4, %r5;
    add.u64 %rd4, %rd11, %rd4;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd7, %rd2, %rd4; st.global.f32 [%rd7], %f0;
    add.u64 %rd7, %rd3, %rd4; st.global.u32 [%rd7], %r6;
TK2_WAIT:
    bar.sync 0;
    add.u32 %r5, %r5, 1;
    bra TK2_PASS;
TK2_EXIT:
    ret;
}

// =============================================================================
// 15. nb_lora_project_a_f32(x, a, h, batch, in_dim, rank, scale)
//     Hot-swap LoRA A projection: h[b, r] = scale * dot(A[r], x[b]) in FP32.
//     Fast 16-byte aligned v4.f32 path with scalar fallback.
//     Grid: (rank, batch, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_lora_project_a_f32(
    .param .u64 p_x,
    .param .u64 p_a,
    .param .u64 p_h,
    .param .u32 p_batch,
    .param .u32 p_in_dim,
    .param .u32 p_rank,
    .param .f32 p_scale
) {
    .shared .align 4 .f32 sm_w[8];
    .reg .u64 %rd<16>;
    .reg .u32 %r<18>;
    .reg .f32 %f<18>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_h];
    ld.param.u32 %r0, [p_batch];
    ld.param.u32 %r1, [p_in_dim];
    ld.param.u32 %r2, [p_rank];
    ld.param.f32 %f0, [p_scale];

    mov.u32 %r3, %ctaid.x;          // r
    mov.u32 %r4, %ctaid.y;          // b
    mov.u32 %r5, %tid.x;            // tid in 0..256
    and.b32 %r6, %r5, 31;           // lane
    shr.u32 %r7, %r5, 5;            // warp in 0..8

    mov.f32 %f1, 0f00000000;
    setp.lt.u32 %p0, %r3, %r2;
    setp.lt.u32 %p1, %r4, %r0;
    and.pred %p2, %p0, %p1;
    @!%p2 bra NBLORA_A_REDUCE;

    mul.wide.u32 %rd3, %r4, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd0, %rd3;       // &x[b, 0]
    mul.wide.u32 %rd4, %r3, %r1;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd1, %rd4;       // &A[r, 0]

    and.b32 %r9, %r1, 3;
    or.b64 %rd12, %rd3, %rd4;
    and.b64 %rd12, %rd12, 15;
    setp.eq.u32 %p6, %r9, 0;
    setp.eq.u64 %p7, %rd12, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra NBLORA_A_SCALAR_INIT;

    shr.u32 %r10, %r1, 2;           // in_dim / 4
    mov.u32 %r8, %r5;
NBLORA_A_V4_LOOP:
    setp.ge.u32 %p3, %r8, %r10;
    @%p3 bra NBLORA_A_REDUCE;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd5, %rd5, 4;
    add.u64 %rd6, %rd3, %rd5;
    add.u64 %rd7, %rd4, %rd5;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd6];
    ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd7];
    fma.rn.f32 %f1, %f10, %f14, %f1;
    fma.rn.f32 %f1, %f11, %f15, %f1;
    fma.rn.f32 %f1, %f12, %f16, %f1;
    fma.rn.f32 %f1, %f13, %f17, %f1;
    add.u32 %r8, %r8, 256;
    bra NBLORA_A_V4_LOOP;

NBLORA_A_SCALAR_INIT:
    mov.u32 %r8, %r5;
NBLORA_A_LOOP:
    setp.ge.u32 %p3, %r8, %r1;
    @%p3 bra NBLORA_A_REDUCE;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd3, %rd5;
    add.u64 %rd7, %rd4, %rd5;
    ld.global.nc.f32 %f2, [%rd6];
    ld.global.nc.f32 %f3, [%rd7];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r8, %r8, 256;
    bra NBLORA_A_LOOP;

NBLORA_A_REDUCE:
    shfl.sync.bfly.b32 %f4, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f4;

    setp.eq.u32 %p4, %r6, 0;
    @!%p4 bra NBLORA_A_SYNC;
    mov.u64 %rd8, sm_w;
    cvt.u64.u32 %rd9, %r7;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd8, %rd8, %rd9;
    st.shared.f32 [%rd8], %f1;

NBLORA_A_SYNC:
    bar.sync 0;
    setp.eq.u32 %p5, %r5, 0;
    and.pred %p5, %p5, %p2;
    @!%p5 bra NBLORA_A_EXIT;

    mov.u64 %rd8, sm_w;
    ld.shared.f32 %f5, [%rd8 +  0];
    ld.shared.f32 %f6, [%rd8 +  4]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [%rd8 +  8]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [%rd8 + 12]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [%rd8 + 16]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [%rd8 + 20]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [%rd8 + 24]; add.f32 %f5, %f5, %f6;
    ld.shared.f32 %f6, [%rd8 + 28]; add.f32 %f5, %f5, %f6;
    mul.f32 %f5, %f5, %f0;

    mul.wide.u32 %rd10, %r4, %r2;
    cvt.u64.u32 %rd11, %r3;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    st.global.f32 [%rd10], %f5;

NBLORA_A_EXIT:
    ret;
}

// =============================================================================
// 16. nb_lora_project_b_add_f32(h, b, y, batch, out_dim, rank)
//     Hot-swap LoRA B accumulate: y[b, o] += sum_{r=0..rank} B[o, r] * h[b, r].
//     Stages h[b, 0..rank] into shared SRAM (sm_h[64]) when rank <= 64.
//     Grid: (ceil(out_dim / 256), batch, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_lora_project_b_add_f32(
    .param .u64 p_h,
    .param .u64 p_b,
    .param .u64 p_y,
    .param .u32 p_batch,
    .param .u32 p_out_dim,
    .param .u32 p_rank
) {
    .shared .align 4 .f32 sm_h[64];
    .reg .u64 %rd<16>;
    .reg .u32 %r<14>;
    .reg .f32 %f<10>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_h];
    ld.param.u64 %rd1, [p_b];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_batch];
    ld.param.u32 %r1, [p_out_dim];
    ld.param.u32 %r2, [p_rank];

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 8;
    mov.u32 %r4, %tid.x;
    add.u32 %r3, %r3, %r4;          // o = blockIdx.x * 256 + tid
    mov.u32 %r5, %ctaid.y;          // b

    mul.wide.u32 %rd3, %r5, %r2;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd0, %rd3;       // &h[b, 0]

    setp.le.u32 %p4, %r2, 64;
    setp.lt.u32 %p5, %r5, %r0;
    setp.lt.u32 %p6, %r4, %r2;
    and.pred %p7, %p4, %p5;
    and.pred %p7, %p7, %p6;
    @!%p7 bra NBLORA_B_SYNC;
    cvt.u64.u32 %rd10, %r4;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd3, %rd10;
    ld.global.nc.f32 %f4, [%rd11];
    mov.u64 %rd12, sm_h;
    add.u64 %rd12, %rd12, %rd10;
    st.shared.f32 [%rd12], %f4;

NBLORA_B_SYNC:
    bar.sync 0;

    setp.ge.u32 %p0, %r3, %r1;
    setp.ge.u32 %p1, %r5, %r0;
    or.pred %p2, %p0, %p1;
    @%p2 bra NBLORA_B_EXIT;

    mul.wide.u32 %rd4, %r3, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd1, %rd4;       // &B[o, 0]

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
    @!%p4 bra NBLORA_B_GLOBAL_LOOP;
    mov.u64 %rd13, sm_h;
NBLORA_B_SMEM_LOOP:
    setp.ge.u32 %p3, %r6, %r2;
    @%p3 bra NBLORA_B_STORE;
    cvt.u64.u32 %rd5, %r6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd13, %rd5;
    add.u64 %rd7, %rd4, %rd5;
    ld.shared.f32 %f1, [%rd6];
    ld.global.nc.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r6, %r6, 1;
    bra NBLORA_B_SMEM_LOOP;

NBLORA_B_GLOBAL_LOOP:
    setp.ge.u32 %p3, %r6, %r2;
    @%p3 bra NBLORA_B_STORE;
    cvt.u64.u32 %rd5, %r6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd3, %rd5;
    add.u64 %rd7, %rd4, %rd5;
    ld.global.nc.f32 %f1, [%rd6];
    ld.global.nc.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r6, %r6, 1;
    bra NBLORA_B_GLOBAL_LOOP;

NBLORA_B_STORE:
    mul.wide.u32 %rd8, %r5, %r1;
    cvt.u64.u32 %rd9, %r3;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;
    ld.global.f32 %f3, [%rd8];
    add.f32 %f3, %f3, %f0;
    st.global.f32 [%rd8], %f3;

NBLORA_B_EXIT:
    ret;
}

// =============================================================================
// 17. nb_rope_kv_norm_q8_0_f32
//     Fused NORM (Llama interleaved (2i, 2i+1)) RoPE on Q & K + symmetric Q8_0
//     (34 bytes / 32 elems) KV cache store using 16-lane half-warp butterfly
//     amax reduction (zero shared memory, zero bar.sync).
//     Preconditions: head_dim % 32 == 0, blockDim.x == head_dim / 2.
//     Grid: (n_heads, batch, 1), Block: (head_dim / 2, 1, 1)
// =============================================================================
.visible .entry nb_rope_kv_norm_q8_0_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_inv_freq,
    .param .u64 p_pos_ptr,
    .param .u32 p_batch,
    .param .u32 p_n_heads,
    .param .u32 p_n_kv_heads,
    .param .u32 p_head_dim,
    .param .u32 p_layer_slot,
    .param .u32 p_ctx_cap
) {
    .reg .pred %p<7>;
    .reg .b16 %h<4>;
    .reg .b32 %r<22>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;
    .reg .f64 %fd<8>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k];
    ld.param.u64 %rd2, [p_v];
    ld.param.u64 %rd3, [p_kc];
    ld.param.u64 %rd4, [p_vc];
    ld.param.u64 %rd5, [p_inv_freq];
    ld.param.u64 %rd6, [p_pos_ptr];
    ld.param.u32 %r0, [p_batch];
    ld.param.u32 %r1, [p_n_heads];
    ld.param.u32 %r2, [p_n_kv_heads];
    ld.param.u32 %r3, [p_head_dim];
    ld.param.u32 %r4, [p_layer_slot];
    ld.param.u32 %r5, [p_ctx_cap];

    mov.u32 %r6, %ctaid.x;          // head
    mov.u32 %r7, %ctaid.y;          // b
    mov.u32 %r8, %tid.x;            // pair i in 0..(hd/2)
    shr.u32 %r9, %r3, 1;            // hd / 2
    setp.ge.u32 %p0, %r6, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    setp.ge.u32 %p2, %r8, %r9;
    or.pred %p0, %p0, %p2;
    @%p0 bra RN8_EXIT;

    ld.global.u32 %r10, [%rd6];     // pos0
    add.u32 %r11, %r10, %r7;        // pos = pos0 + b
    setp.ge.u32 %p3, %r11, %r5;
    @%p3 bra RN8_EXIT;

    // f64 exact angle reduction: angle = pos * inv_freq[i] mod 2*pi
    mul.wide.u32 %rd7, %r8, 8;
    add.u64 %rd7, %rd5, %rd7;
    ld.global.nc.f64 %fd0, [%rd7];
    cvt.rn.f64.u32 %fd1, %r11;
    mul.rn.f64 %fd2, %fd1, %fd0;
    mul.rn.f64 %fd3, %fd2, 0d3FC45F306DC9C883;
    cvt.rni.f64.f64 %fd3, %fd3;
    fma.rn.f64 %fd4, %fd3, 0dC01921FB54442D18, %fd2;
    cvt.rn.f32.f64 %f0, %fd4;
    cos.approx.f32 %f1, %f0;
    sin.approx.f32 %f2, %f0;

    // Rotate Q in place
    shl.b32 %r12, %r8, 1;           // 2*i
    mad.lo.u32 %r13, %r7, %r1, %r6; // b*n_heads + head
    mul.wide.u32 %rd8, %r13, %r3;
    cvt.u64.u32 %rd9, %r12;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd0, %rd8;
    ld.global.f32 %f3, [%rd8];
    ld.global.f32 %f4, [%rd8 + 4];
    mul.f32 %f5, %f3, %f1;
    neg.f32 %f6, %f2;
    fma.rn.f32 %f5, %f4, %f6, %f5;
    mul.f32 %f7, %f3, %f2;
    fma.rn.f32 %f7, %f4, %f1, %f7;
    st.global.f32 [%rd8], %f5;
    st.global.f32 [%rd8 + 4], %f7;

    // Uniform CTA guard: only heads 0..n_kv_heads write KV cache
    setp.ge.u32 %p4, %r6, %r2;
    @%p4 bra RN8_EXIT;

    mad.lo.u32 %r14, %r7, %r2, %r6; // b*n_kv_heads + kvh
    mul.wide.u32 %rd10, %r14, %r3;
    add.u64 %rd10, %rd10, %rd9;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd1, %rd10;     // k_ptr
    add.u64 %rd12, %rd2, %rd10;     // v_ptr
    ld.global.f32 %f3, [%rd11];
    ld.global.f32 %f4, [%rd11 + 4];
    mul.f32 %f5, %f3, %f1;
    fma.rn.f32 %f5, %f4, %f6, %f5;  // rk0
    mul.f32 %f7, %f3, %f2;
    fma.rn.f32 %f7, %f4, %f1, %f7;  // rk1
    ld.global.f32 %f8, [%rd12];     // v0
    ld.global.f32 %f9, [%rd12 + 4]; // v1

    // Q8_0 block byte offset:
    // blk_idx = ((layer_slot * ctx_cap + pos) * n_kv_heads + kvh) * (hd/32) + (i/16)
    shr.u32 %r15, %r3, 5;           // n_blks = head_dim / 32
    shr.u32 %r16, %r8, 4;           // blk = i / 16
    and.b32 %r17, %r8, 15;          // sub = i & 15
    mul.wide.u32 %rd13, %r4, %r5;
    cvt.u64.u32 %rd14, %r11;
    add.u64 %rd13, %rd13, %rd14;
    cvt.u64.u32 %rd14, %r2;
    mul.lo.u64 %rd13, %rd13, %rd14;
    cvt.u64.u32 %rd14, %r6;
    add.u64 %rd13, %rd13, %rd14;
    cvt.u64.u32 %rd14, %r15;
    mul.lo.u64 %rd13, %rd13, %rd14;
    cvt.u64.u32 %rd14, %r16;
    add.u64 %rd13, %rd13, %rd14;
    mul.lo.u64 %rd13, %rd13, 34;    // blk_byte_off (2-byte aligned)

    shl.b32 %r18, %r17, 1;
    add.u32 %r18, %r18, 2;          // 2 + 2*sub
    cvt.u64.u32 %rd15, %r18;
    setp.eq.u32 %p6, %r17, 0;

    // --- Quantize K (16-lane half-warp butterfly amax) ---
    abs.f32 %f10, %f5;
    abs.f32 %f11, %f7;
    max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 8, 31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 4, 31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 2, 31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 1, 31, 0xffffffff; max.f32 %f10, %f10, %f11;

    div.rn.f32 %f10, %f10, 0f42FE0000; // amax / 127.0
    cvt.rn.f16.f32 %h0, %f10;
    cvt.f32.f16 %f11, %h0;
    setp.gt.f32 %p5, %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    @%p5 rcp.rn.f32 %f12, %f11;
    mul.f32 %f13, %f5, %f12;
    mul.f32 %f14, %f7, %f12;
    cvt.rni.s32.f32 %r19, %f13; max.s32 %r19, %r19, -127; min.s32 %r19, %r19, 127;
    cvt.rni.s32.f32 %r20, %f14; max.s32 %r20, %r20, -127; min.s32 %r20, %r20, 127;
    and.b32 %r19, %r19, 255;
    shl.b32 %r20, %r20, 8;
    or.b32 %r19, %r19, %r20;
    cvt.u16.u32 %h1, %r19;

    add.u64 %rd16, %rd3, %rd13;
    @%p6 st.global.u16 [%rd16], %h0;
    add.u64 %rd17, %rd16, %rd15;
    st.global.u16 [%rd17], %h1;

    // --- Quantize V (16-lane half-warp butterfly amax) ---
    abs.f32 %f10, %f8;
    abs.f32 %f11, %f9;
    max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 8, 31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 4, 31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 2, 31, 0xffffffff; max.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 1, 31, 0xffffffff; max.f32 %f10, %f10, %f11;

    div.rn.f32 %f10, %f10, 0f42FE0000;
    cvt.rn.f16.f32 %h2, %f10;
    cvt.f32.f16 %f11, %h2;
    setp.gt.f32 %p5, %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    @%p5 rcp.rn.f32 %f12, %f11;
    mul.f32 %f13, %f8, %f12;
    mul.f32 %f14, %f9, %f12;
    cvt.rni.s32.f32 %r19, %f13; max.s32 %r19, %r19, -127; min.s32 %r19, %r19, 127;
    cvt.rni.s32.f32 %r20, %f14; max.s32 %r20, %r20, -127; min.s32 %r20, %r20, 127;
    and.b32 %r19, %r19, 255;
    shl.b32 %r20, %r20, 8;
    or.b32 %r19, %r19, %r20;
    cvt.u16.u32 %h3, %r19;

    add.u64 %rd16, %rd4, %rd13;
    @%p6 st.global.u16 [%rd16], %h2;
    add.u64 %rd17, %rd16, %rd15;
    st.global.u16 [%rd17], %h3;

RN8_EXIT:
    ret;
}

// =============================================================================
// 18. nb_gqa_attn_splitk_q8_0_f32
//     1-warp (32-thread, 4-elem/thread, zero bar.sync, zero smem) Split-K
//     FlashAttention over symmetric Q8_0 KV cache (34 bytes / 32 elems).
//     All 4 elements of each lane lie within one Q8_0 block (blk = lane >> 3),
//     requiring only 1 u16 scale + 2 u16 (4 i8) loads per K and per V.
//     When n_splits == 1, normalizes o /= l and writes directly to part_o (out).
//     Grid: (n_heads, n_splits, batch), Block: (32, 1, 1)
// =============================================================================
.visible .entry nb_gqa_attn_splitk_q8_0_f32(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_po,
    .param .u64 p_pm,
    .param .u64 p_pl,
    .param .u64 p_pos_ptr,
    .param .u32 p_batch,
    .param .u32 p_n_heads,
    .param .u32 p_n_kv_heads,
    .param .u32 p_head_dim,
    .param .u32 p_layer_slot,
    .param .u32 p_ctx_cap,
    .param .u32 p_n_splits,
    .param .f32 p_scale,
    .param .u32 p_causal
) {
    .reg .pred %p<8>;
    .reg .b16 %h<2>;
    .reg .b32 %r<28>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_kc];
    ld.param.u64 %rd2, [p_vc];
    ld.param.u64 %rd3, [p_po];
    ld.param.u64 %rd4, [p_pm];
    ld.param.u64 %rd5, [p_pl];
    ld.param.u64 %rd6, [p_pos_ptr];
    ld.param.u32 %r0, [p_batch];
    ld.param.u32 %r1, [p_n_heads];
    ld.param.u32 %r2, [p_n_kv_heads];
    ld.param.u32 %r3, [p_head_dim];
    ld.param.u32 %r4, [p_layer_slot];
    ld.param.u32 %r5, [p_ctx_cap];
    ld.param.u32 %r6, [p_n_splits];
    ld.param.f32 %f0, [p_scale];
    ld.param.u32 %r7, [p_causal];

    mov.u32 %r8, %ctaid.x;          // qh
    mov.u32 %r9, %ctaid.y;          // split s
    mov.u32 %r10, %ctaid.z;         // b
    mov.u32 %r11, %tid.x;           // lane in 0..32
    setp.ge.u32 %p0, %r8, %r1;
    setp.ge.u32 %p1, %r9, %r6;
    or.pred %p0, %p0, %p1;
    setp.ge.u32 %p1, %r10, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra ATTN8_EXIT;

    shl.b32 %r18, %r11, 2;          // d0 = 4 * lane
    setp.lt.u32 %p3, %r18, %r3;

    div.u32 %r12, %r1, %r2;         // gqa_group
    div.u32 %r13, %r8, %r12;        // kvh

    ld.global.u32 %r14, [%rd6];     // pos0
    setp.ne.u32 %p2, %r7, 0;
    add.u32 %r15, %r14, %r10;
    add.u32 %r15, %r15, 1;
    add.u32 %r16, %r14, %r0;
    selp.u32 %r15, %r15, %r16, %p2;
    min.u32 %r15, %r15, %r5;        // kv_end

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mad.lo.u32 %r17, %r10, %r1, %r8;
    mul.wide.u32 %rd7, %r17, %r3;
    cvt.u64.u32 %rd8, %r18;
    add.u64 %rd7, %rd7, %rd8;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd0, %rd7;
    @%p3 ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd7];
    mul.f32 %f1, %f1, %f0;
    mul.f32 %f2, %f2, %f0;
    mul.f32 %f3, %f3, %f0;
    mul.f32 %f4, %f4, %f0;

    // Q8_0 block byte offset for (layer_slot, t=split, kvh, blk = lane >> 3)
    shr.u32 %r19, %r3, 5;           // n_blks = head_dim / 32
    shr.u32 %r24, %r11, 3;          // blk in 0..3
    and.b32 %r25, %r11, 7;
    shl.b32 %r25, %r25, 2;
    add.u32 %r25, %r25, 2;          // q_off_in_blk = 2 + 4*(lane & 7)
    cvt.u64.u32 %rd18, %r25;

    mul.wide.u32 %rd9, %r4, %r5;
    cvt.u64.u32 %rd10, %r9;
    add.u64 %rd9, %rd9, %rd10;
    cvt.u64.u32 %rd10, %r2;
    mul.lo.u64 %rd9, %rd9, %rd10;
    cvt.u64.u32 %rd10, %r13;
    add.u64 %rd9, %rd9, %rd10;
    cvt.u64.u32 %rd10, %r19;
    mul.lo.u64 %rd9, %rd9, %rd10;
    cvt.u64.u32 %rd10, %r24;
    add.u64 %rd9, %rd9, %rd10;
    mul.lo.u64 %rd9, %rd9, 34;

    // step_stride = n_splits * n_kv_heads * n_blks * 34
    mul.wide.u32 %rd11, %r2, %r19;
    cvt.u64.u32 %rd10, %r6;
    mul.lo.u64 %rd11, %rd11, %rd10;
    mul.lo.u64 %rd11, %rd11, 34;

    add.u64 %rd13, %rd1, %rd9;      // k_blk_ptr
    add.u64 %rd14, %rd2, %rd9;      // v_blk_ptr

    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000;
    mov.f32 %f9,  0fFF7FFFFF;       // m = -FLT_MAX
    mov.f32 %f10, 0f00000000;       // l = 0.0

    mov.u32 %r20, %r9;              // t = split
ATTN8_LOOP:
    setp.ge.u32 %p5, %r20, %r15;
    @%p5 bra ATTN8_STORE;

    mov.b16 %h0, 0;
    mov.b32 %r21, 0;
    mov.b32 %r22, 0;
    add.u64 %rd19, %rd13, %rd18;
    @%p3 ld.global.nc.u16 %h0, [%rd13];
    @%p3 ld.global.nc.u16 %r21, [%rd19];
    @%p3 ld.global.nc.u16 %r22, [%rd19 + 2];
    cvt.f32.f16 %f20, %h0;          // d_k

    shl.b32 %r23, %r21, 24; shr.s32 %r23, %r23, 24; cvt.rn.f32.s32 %f11, %r23;
    shl.b32 %r23, %r21, 16; shr.s32 %r23, %r23, 24; cvt.rn.f32.s32 %f12, %r23;
    shl.b32 %r23, %r22, 24; shr.s32 %r23, %r23, 24; cvt.rn.f32.s32 %f13, %r23;
    shl.b32 %r23, %r22, 16; shr.s32 %r23, %r23, 24; cvt.rn.f32.s32 %f14, %r23;

    mul.f32 %f15, %f1, %f11;
    fma.rn.f32 %f15, %f2, %f12, %f15;
    fma.rn.f32 %f15, %f3, %f13, %f15;
    fma.rn.f32 %f15, %f4, %f14, %f15;
    mul.f32 %f15, %f15, %f20;

    shfl.sync.bfly.b32 %f16, %f15, 16, 31, 0xffffffff; add.f32 %f15, %f15, %f16;
    shfl.sync.bfly.b32 %f16, %f15,  8, 31, 0xffffffff; add.f32 %f15, %f15, %f16;
    shfl.sync.bfly.b32 %f16, %f15,  4, 31, 0xffffffff; add.f32 %f15, %f15, %f16;
    shfl.sync.bfly.b32 %f16, %f15,  2, 31, 0xffffffff; add.f32 %f15, %f15, %f16;
    shfl.sync.bfly.b32 %f16, %f15,  1, 31, 0xffffffff; add.f32 %f15, %f15, %f16;

    max.f32 %f16, %f9, %f15;
    sub.f32 %f17, %f9, %f16;
    mul.f32 %f17, %f17, 0f3FB8AA3B;
    ex2.approx.f32 %f17, %f17;      // alpha
    sub.f32 %f18, %f15, %f16;
    mul.f32 %f18, %f18, 0f3FB8AA3B;
    ex2.approx.f32 %f18, %f18;      // p

    fma.rn.f32 %f10, %f10, %f17, %f18;
    mov.f32 %f9, %f16;

    mov.b16 %h1, 0;
    mov.b32 %r21, 0;
    mov.b32 %r22, 0;
    add.u64 %rd19, %rd14, %rd18;
    @%p3 ld.global.nc.u16 %h1, [%rd14];
    @%p3 ld.global.nc.u16 %r21, [%rd19];
    @%p3 ld.global.nc.u16 %r22, [%rd19 + 2];
    cvt.f32.f16 %f21, %h1;          // d_v
    mul.f32 %f21, %f18, %f21;       // p * d_v

    shl.b32 %r23, %r21, 24; shr.s32 %r23, %r23, 24; cvt.rn.f32.s32 %f11, %r23;
    shl.b32 %r23, %r21, 16; shr.s32 %r23, %r23, 24; cvt.rn.f32.s32 %f12, %r23;
    shl.b32 %r23, %r22, 24; shr.s32 %r23, %r23, 24; cvt.rn.f32.s32 %f13, %r23;
    shl.b32 %r23, %r22, 16; shr.s32 %r23, %r23, 24; cvt.rn.f32.s32 %f14, %r23;

    mul.f32 %f5, %f5, %f17; fma.rn.f32 %f5, %f21, %f11, %f5;
    mul.f32 %f6, %f6, %f17; fma.rn.f32 %f6, %f21, %f12, %f6;
    mul.f32 %f7, %f7, %f17; fma.rn.f32 %f7, %f21, %f13, %f7;
    mul.f32 %f8, %f8, %f17; fma.rn.f32 %f8, %f21, %f14, %f8;

    add.u64 %rd13, %rd13, %rd11;
    add.u64 %rd14, %rd14, %rd11;
    add.u32 %r20, %r20, %r6;
    bra ATTN8_LOOP;

ATTN8_STORE:
    mul.wide.u32 %rd15, %r17, %r6;
    cvt.u64.u32 %rd12, %r9;
    add.u64 %rd15, %rd15, %rd12;

    setp.eq.u32 %p7, %r6, 1;
    @%p7 bra ATTN8_STORE_SINGLE;

    shl.b64 %rd12, %rd15, 2;
    setp.eq.u32 %p6, %r11, 0;
    add.u64 %rd13, %rd4, %rd12;
    @%p6 st.global.f32 [%rd13], %f9;
    add.u64 %rd14, %rd5, %rd12;
    @%p6 st.global.f32 [%rd14], %f10;

    cvt.u64.u32 %rd12, %r3;
    mul.lo.u64 %rd15, %rd15, %rd12;
    add.u64 %rd15, %rd15, %rd8;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd3, %rd15;
    @%p3 st.global.v4.f32 [%rd15], {%f5, %f6, %f7, %f8};
    ret;

ATTN8_STORE_SINGLE:
    setp.gt.f32 %p6, %f10, 0f00000000;
    mov.f32 %f19, 0f00000000;
    @%p6 rcp.rn.f32 %f19, %f10;
    mul.f32 %f5, %f5, %f19;
    mul.f32 %f6, %f6, %f19;
    mul.f32 %f7, %f7, %f19;
    mul.f32 %f8, %f8, %f19;

    cvt.u64.u32 %rd12, %r3;
    mul.lo.u64 %rd15, %rd15, %rd12;
    add.u64 %rd15, %rd15, %rd8;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd3, %rd15;
    @%p3 st.global.v4.f32 [%rd15], {%f5, %f6, %f7, %f8};
ATTN8_EXIT:
    ret;
}
";

/// Declared PTX kernel entry names in [`TEXT`].
pub const ENTRIES: &[&str] = &[
    "nb_rmsnorm_f32",
    "nb_add_rmsnorm_f32",
    "nb_add_f32",
    "nb_swiglu_f32",
    "nb_rope_kv_norm_f32",
    "nb_gqa_attn_splitk_f32",
    "nb_gqa_attn_combine_f32",
    "nb_argmax_stage1_f32",
    "nb_argmax_stage2_f32",
    "nb_copy_tap_f32",
    "nb_head_norm_rope_neox_kv_f32",
    "nb_dflash2_conv_f32",
    "nb_topk16_stage1_f32",
    "nb_topk16_stage2_f32",
    "nb_lora_project_a_f32",
    "nb_lora_project_b_add_f32",
    "nb_rope_kv_norm_q8_0_f32",
    "nb_gqa_attn_splitk_q8_0_f32",
];
