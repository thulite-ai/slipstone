//! Direct CUDA PTX (ISA 7.8, `sm_80`) kernels for `EmbeddingGemma-2`.
//!
//! Zero `nvcc`, zero external crates, safe-only Rust. All entries are
//! audited by `kernel_audit::audit_ptx_source` in `tests/kernel_verify.rs`.
#![forbid(unsafe_code)]

use std::ffi::CStr;

/// Entry point names exported by [`TEXT`].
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
];

/// PTX module implementing the `EmbeddingGemma-2` text encoder kernels.
pub const TEXT: &CStr = c".version 7.8
.target sm_80
.address_size 64

// -----------------------------------------------------------------------------
// 1. embed_bf16_gemm_f32: y[t, r] = sum_{k=0..cols} bf16(w[r, k]) * x[t, k]
//    Grid: (rows, seq_len, 1), Block: (256, 1, 1)
//    Vectorized fast path (4 BF16 + 4 F32 per iter) when cols % 4 == 0 and aligned.
// -----------------------------------------------------------------------------
.visible .entry embed_bf16_gemm_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_seq
) {
    .shared .align 4 .f32 sm_w[8];
    .reg .u64 %rd<14>;
    .reg .u32 %r<20>;
    .reg .f32 %f<18>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r2, [p_seq];

    mov.u32 %r3, %ctaid.x;      // row r
    mov.u32 %r4, %ctaid.y;      // token t
    mov.u32 %r5, %tid.x;        // tid in 0..256
    and.b32 %r6, %r5, 31;       // lane
    shr.u32 %r7, %r5, 5;        // warp

    mov.f32 %f0, 0f00000000;
    setp.lt.u32 %p0, %r3, %r0;
    setp.lt.u32 %p1, %r4, %r2;
    and.pred %p2, %p0, %p1;
    @!%p2 bra GEMM_REDUCE;

    mul.wide.u32 %rd3, %r3, %r1;
    shl.b64 %rd3, %rd3, 1;
    add.u64 %rd3, %rd0, %rd3;   // &w[r, 0] (u16*)
    mul.wide.u32 %rd4, %r4, %r1;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd1, %rd4;   // &x[t, 0] (f32*)

    // Fast path: cols % 4 == 0, w_row 8-byte aligned, x_row 16-byte aligned.
    and.b32 %r9, %r1, 3;
    and.b64 %rd10, %rd3, 7;
    and.b64 %rd11, %rd4, 15;
    or.b64 %rd10, %rd10, %rd11;
    setp.eq.u32 %p6, %r9, 0;
    setp.eq.u64 %p7, %rd10, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra GEMM_SCALAR_INIT;

    shr.u32 %r10, %r1, 2;
    mov.u32 %r8, %r5;
GEMM_V4_LOOP:
    setp.ge.u32 %p3, %r8, %r10;
    @%p3 bra GEMM_REDUCE;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd6, %rd5, 3;      // * 8 bytes (4 bf16)
    shl.b64 %rd7, %rd5, 4;      // * 16 bytes (4 f32)
    add.u64 %rd6, %rd3, %rd6;
    add.u64 %rd7, %rd4, %rd7;
    ld.global.v2.u32 {%r11, %r12}, [%rd6];
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];

    shl.b32 %r13, %r11, 16;
    and.b32 %r14, %r11, 0xffff0000;
    shl.b32 %r15, %r12, 16;
    and.b32 %r16, %r12, 0xffff0000;
    mov.b32 %f8, %r13;
    mov.b32 %f9, %r14;
    mov.b32 %f10, %r15;
    mov.b32 %f11, %r16;

    fma.rn.f32 %f0, %f8, %f4, %f0;
    fma.rn.f32 %f0, %f9, %f5, %f0;
    fma.rn.f32 %f0, %f10, %f6, %f0;
    fma.rn.f32 %f0, %f11, %f7, %f0;

    add.u32 %r8, %r8, 256;
    bra GEMM_V4_LOOP;

GEMM_SCALAR_INIT:
    mov.u32 %r8, %r5;
GEMM_SCALAR_LOOP:
    setp.ge.u32 %p3, %r8, %r1;
    @%p3 bra GEMM_REDUCE;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd6, %rd5, 1;
    shl.b64 %rd7, %rd5, 2;
    add.u64 %rd6, %rd3, %rd6;
    add.u64 %rd7, %rd4, %rd7;
    ld.global.u16 %r11, [%rd6];
    shl.b32 %r11, %r11, 16;
    mov.b32 %f2, %r11;
    ld.global.f32 %f3, [%rd7];
    fma.rn.f32 %f0, %f2, %f3, %f0;
    add.u32 %r8, %r8, 256;
    bra GEMM_SCALAR_LOOP;

GEMM_REDUCE:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f1;

    setp.eq.u32 %p4, %r6, 0;
    @!%p4 bra GEMM_SYNC;
    mov.u64 %rd8, sm_w;
    cvt.u64.u32 %rd9, %r7;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd8, %rd8, %rd9;
    st.shared.f32 [%rd8], %f0;

GEMM_SYNC:
    bar.sync 0;
    setp.eq.u32 %p5, %r5, 0;
    and.pred %p5, %p5, %p2;
    @!%p5 bra GEMM_EXIT;

    mov.u64 %rd8, sm_w;
    ld.shared.f32 %f12, [%rd8 +  0];
    ld.shared.f32 %f13, [%rd8 +  4]; add.f32 %f12, %f12, %f13;
    ld.shared.f32 %f13, [%rd8 +  8]; add.f32 %f12, %f12, %f13;
    ld.shared.f32 %f13, [%rd8 + 12]; add.f32 %f12, %f12, %f13;
    ld.shared.f32 %f13, [%rd8 + 16]; add.f32 %f12, %f12, %f13;
    ld.shared.f32 %f13, [%rd8 + 20]; add.f32 %f12, %f12, %f13;
    ld.shared.f32 %f13, [%rd8 + 24]; add.f32 %f12, %f12, %f13;
    ld.shared.f32 %f13, [%rd8 + 28]; add.f32 %f12, %f12, %f13;

    mul.wide.u32 %rd12, %r4, %r0;
    cvt.u64.u32 %rd13, %r3;
    add.u64 %rd12, %rd12, %rd13;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd2, %rd12;
    st.global.f32 [%rd12], %f12;

GEMM_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 2. embed_rmsnorm_f32: out[r, i] = x[r, i] * rsqrt(mean(x^2) + eps) * (w ? w[i] : 1)
//    Supports in-place (out == x) and optional weight (p_has_weight == 0 for v_norm).
//    Grid: (n_rows, 1, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry embed_rmsnorm_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_n_rows,
    .param .u32 p_dim,
    .param .f32 p_eps,
    .param .u32 p_has_weight
) {
    .shared .align 4 .f32 sm_red[8];
    .reg .u64 %rd<12>;
    .reg .u32 %r<12>;
    .reg .f32 %f<10>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_n_rows];
    ld.param.u32 %r1, [p_dim];
    ld.param.f32 %f0, [p_eps];
    ld.param.u32 %r2, [p_has_weight];

    mov.u32 %r3, %ctaid.x;      // row
    mov.u32 %r4, %tid.x;        // tid
    and.b32 %r5, %r4, 31;       // lane
    shr.u32 %r6, %r4, 5;        // warp

    mov.f32 %f1, 0f00000000;
    setp.lt.u32 %p0, %r3, %r0;
    @!%p0 bra RMS_REDUCE;

    mul.wide.u32 %rd3, %r3, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;   // &x[row, 0]
    add.u64 %rd5, %rd2, %rd3;   // &out[row, 0]

    mov.u32 %r7, %r4;
RMS_SUM:
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra RMS_REDUCE;
    cvt.u64.u32 %rd6, %r7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r7, %r7, 256;
    bra RMS_SUM;

RMS_REDUCE:
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f3;

    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra RMS_SYNC1;
    mov.u64 %rd8, sm_red;
    cvt.u64.u32 %rd9, %r6;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd8, %rd8, %rd9;
    st.shared.f32 [%rd8], %f1;

RMS_SYNC1:
    bar.sync 0;
    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra RMS_SYNC2;
    mov.u64 %rd8, sm_red;
    ld.shared.f32 %f4, [%rd8 +  0];
    ld.shared.f32 %f5, [%rd8 +  4]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [%rd8 +  8]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [%rd8 + 12]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [%rd8 + 16]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [%rd8 + 20]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [%rd8 + 24]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [%rd8 + 28]; add.f32 %f4, %f4, %f5;
    cvt.rn.f32.u32 %f6, %r1;
    div.rn.f32 %f4, %f4, %f6;
    add.f32 %f4, %f4, %f0;
    sqrt.rn.f32 %f4, %f4;
    mov.f32 %f6, 0f3F800000;
    div.rn.f32 %f4, %f6, %f4;
    st.shared.f32 [%rd8], %f4;

RMS_SYNC2:
    bar.sync 0;
    @!%p0 bra RMS_EXIT;
    mov.u64 %rd8, sm_red;
    ld.shared.f32 %f7, [%rd8];
    setp.ne.u32 %p4, %r2, 0;

    mov.u32 %r7, %r4;
RMS_WRITE:
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra RMS_EXIT;
    cvt.u64.u32 %rd6, %r7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f2, [%rd7];
    mul.f32 %f2, %f2, %f7;
    @!%p4 bra RMS_STORE;
    add.u64 %rd10, %rd1, %rd6;
    ld.global.f32 %f8, [%rd10];
    mul.f32 %f2, %f2, %f8;
RMS_STORE:
    add.u64 %rd11, %rd5, %rd6;
    st.global.f32 [%rd11], %f2;
    add.u32 %r7, %r7, 256;
    bra RMS_WRITE;

RMS_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 3. embed_scale_f32: x[i] *= scale
//    Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry embed_scale_f32(
    .param .u64 p_x,
    .param .f32 p_scale,
    .param .u32 p_n
) {
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    .reg .f32 %f<3>;
    .reg .pred %p0;

    ld.param.u64 %rd0, [p_x];
    ld.param.f32 %f0, [p_scale];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra SCALE_EXIT;

    cvt.u64.u32 %rd1, %r1;
    shl.b64 %rd1, %rd1, 2;
    add.u64 %rd2, %rd0, %rd1;
    ld.global.f32 %f1, [%rd2];
    mul.f32 %f1, %f1, %f0;
    st.global.f32 [%rd2], %f1;

SCALE_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 4. embed_rope_f32: in-place rotate_half RoPE on [seq, n_heads, head_dim]
//    cos_table / sin_table have shape [seq, head_dim / 2] (precomputed in f64).
//    Grid: (n_heads, seq_len, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry embed_rope_f32(
    .param .u64 p_x,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_seq,
    .param .u32 p_n_heads,
    .param .u32 p_head_dim
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<10>;
    .reg .f32 %f<8>;
    .reg .pred %p<4>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_cos];
    ld.param.u64 %rd2, [p_sin];
    ld.param.u32 %r0, [p_seq];
    ld.param.u32 %r1, [p_n_heads];
    ld.param.u32 %r2, [p_head_dim];

    mov.u32 %r3, %ctaid.x;      // head h
    mov.u32 %r4, %ctaid.y;      // pos t
    mov.u32 %r5, %tid.x;
    setp.lt.u32 %p0, %r3, %r1;
    setp.lt.u32 %p1, %r4, %r0;
    and.pred %p2, %p0, %p1;
    @!%p2 bra ROPE_EXIT;

    shr.u32 %r6, %r2, 1;        // half = head_dim / 2
    // head base = (t * n_heads + h) * head_dim
    mul.lo.u32 %r7, %r4, %r1;
    add.u32 %r7, %r7, %r3;
    mul.wide.u32 %rd3, %r7, %r2;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd0, %rd3;   // &x[t, h, 0]

    cvt.u64.u32 %rd4, %r6;
    shl.b64 %rd4, %rd4, 2;      // half * 4 bytes

    mul.wide.u32 %rd5, %r4, %r6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd1, %rd5;   // &cos[t, 0]
    add.u64 %rd7, %rd2, %rd5;   // &sin[t, 0]

    mov.u32 %r8, %r5;
ROPE_LOOP:
    setp.ge.u32 %p3, %r8, %r6;
    @%p3 bra ROPE_EXIT;
    cvt.u64.u32 %rd8, %r8;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd3, %rd8;   // &x[j]
    add.u64 %rd10, %rd9, %rd4;  // &x[j + half]
    add.u64 %rd11, %rd6, %rd8;  // &cos[j]
    ld.global.f32 %f0, [%rd9];
    ld.global.f32 %f1, [%rd10];
    ld.global.f32 %f2, [%rd11];
    add.u64 %rd11, %rd7, %rd8;  // &sin[j]
    ld.global.f32 %f3, [%rd11];

    // x0' = x0 * c - x1 * s; x1' = x1 * c + x0 * s
    mul.f32 %f4, %f0, %f2;
    mul.f32 %f5, %f1, %f3;
    sub.f32 %f4, %f4, %f5;
    mul.f32 %f6, %f1, %f2;
    fma.rn.f32 %f6, %f0, %f3, %f6;

    st.global.f32 [%rd9], %f4;
    st.global.f32 [%rd10], %f6;
    add.u32 %r8, %r8, 256;
    bra ROPE_LOOP;

ROPE_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 5. embed_bidir_sdpa_f32: bidirectional GQA attention (scaling = 1.0)
//    p_window == 0 -> full bidirectional; p_window > 0 -> |q_pos - kv_pos| <= p_window.
//    Online numerically stable FP32 softmax for head_dim <= 512.
//    Grid: (n_heads, seq_len, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry embed_bidir_sdpa_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_out,
    .param .u32 p_seq,
    .param .u32 p_n_heads,
    .param .u32 p_n_kv_heads,
    .param .u32 p_head_dim,
    .param .u32 p_window
) {
    .shared .align 4 .f32 sm_q[512];
    .shared .align 4 .f32 sm_o[512];
    .shared .align 4 .f32 sm_red[8];
    .shared .align 4 .f32 sm_ab[2];   // [0]=alpha, [1]=beta
    .reg .u64 %rd<16>;
    .reg .u32 %r<22>;
    .reg .f32 %f<18>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k];
    ld.param.u64 %rd2, [p_v];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_seq];
    ld.param.u32 %r1, [p_n_heads];
    ld.param.u32 %r2, [p_n_kv_heads];
    ld.param.u32 %r3, [p_head_dim];
    ld.param.u32 %r4, [p_window];

    mov.u32 %r5, %ctaid.x;      // q_head
    mov.u32 %r6, %ctaid.y;      // q_pos
    mov.u32 %r7, %tid.x;        // tid in 0..256
    and.b32 %r8, %r7, 31;       // lane
    shr.u32 %r9, %r7, 5;        // warp

    setp.lt.u32 %p0, %r5, %r1;
    setp.lt.u32 %p1, %r6, %r0;
    and.pred %p2, %p0, %p1;
    @!%p2 bra SDPA_EXIT;

    // kv_head = q_head / (n_heads / n_kv_heads)
    div.u32 %r10, %r1, %r2;
    div.u32 %r11, %r5, %r10;    // kvh
    mul.lo.u32 %r12, %r2, %r3;  // kv_row_stride = n_kv_heads * head_dim
    mul.lo.u32 %r13, %r1, %r3;  // q_row_stride = n_heads * head_dim

    // Stage q[q_pos, q_head, 0..head_dim] into sm_q and zero sm_o.
    mul.wide.u32 %rd4, %r6, %r13;
    mul.wide.u32 %rd5, %r5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4;   // &q[q_pos, q_head, 0]
    add.u64 %rd6, %rd3, %rd4;   // &out[q_pos, q_head, 0]

    mov.u32 %r14, %r7;
    mov.f32 %f0, 0f00000000;
SDPA_STAGE:
    setp.ge.u32 %p3, %r14, %r3;
    @%p3 bra SDPA_STAGE_DONE;
    cvt.u64.u32 %rd7, %r14;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f1, [%rd8];
    mov.u64 %rd9, sm_q;
    add.u64 %rd9, %rd9, %rd7;
    st.shared.f32 [%rd9], %f1;
    mov.u64 %rd10, sm_o;
    add.u64 %rd10, %rd10, %rd7;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r14, %r14, 256;
    bra SDPA_STAGE;

SDPA_STAGE_DONE:
    bar.sync 0;

    // Compute inclusive sliding window bounds [kv_lo, kv_hi_excl) in 64-bit so q_pos + window + 1 cannot wrap u32.
    mov.u32 %r15, 0;            // kv_lo
    mov.u32 %r16, %r0;          // kv_hi_excl
    setp.ne.u32 %p4, %r4, 0;
    @!%p4 bra SDPA_INIT_LOOP;
    setp.gt.u32 %p5, %r6, %r4;
    sub.u32 %r17, %r6, %r4;
    selp.u32 %r15, %r17, 0, %p5;
    cvt.u64.u32 %rd13, %r6;
    cvt.u64.u32 %rd14, %r4;
    add.u64 %rd13, %rd13, %rd14;
    add.u64 %rd13, %rd13, 1;
    cvt.u64.u32 %rd15, %r0;
    min.u64 %rd13, %rd13, %rd15;
    cvt.u32.u64 %r16, %rd13;

SDPA_INIT_LOOP:
    mov.f32 %f10, 0fFF800000;   // running max m = -inf (maintained on thread 0)
    mov.f32 %f11, 0f00000000;   // running sum l = 0.0  (maintained on thread 0)
    mov.u32 %r19, %r15;         // kv_pos

    mul.wide.u32 %rd11, %r11, %r3; // kvh * head_dim

SDPA_KV_LOOP:
    setp.ge.u32 %p6, %r19, %r16;
    @%p6 bra SDPA_KV_DONE;

    // &k[kv_pos, kvh, 0] and &v[kv_pos, kvh, 0]
    mul.wide.u32 %rd12, %r19, %r12;
    add.u64 %rd12, %rd12, %rd11;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd1, %rd12; // k_ptr
    add.u64 %rd14, %rd2, %rd12; // v_ptr

    mov.f32 %f2, 0f00000000;
    mov.u32 %r14, %r7;
SDPA_DOT:
    setp.ge.u32 %p3, %r14, %r3;
    @%p3 bra SDPA_DOT_REDUCE;
    cvt.u64.u32 %rd7, %r14;
    shl.b64 %rd7, %rd7, 2;
    mov.u64 %rd9, sm_q;
    add.u64 %rd9, %rd9, %rd7;
    ld.shared.f32 %f3, [%rd9];
    add.u64 %rd8, %rd13, %rd7;
    ld.global.f32 %f4, [%rd8];
    fma.rn.f32 %f2, %f3, %f4, %f2;
    add.u32 %r14, %r14, 256;
    bra SDPA_DOT;

SDPA_DOT_REDUCE:
    shfl.sync.bfly.b32 %f5, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f5;
    shfl.sync.bfly.b32 %f5, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f5;

    setp.eq.u32 %p7, %r8, 0;
    @!%p7 bra SDPA_SYNC_RED;
    mov.u64 %rd9, sm_red;
    cvt.u64.u32 %rd7, %r9;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd9, %rd9, %rd7;
    st.shared.f32 [%rd9], %f2;

SDPA_SYNC_RED:
    bar.sync 0;

    setp.eq.u32 %p8, %r7, 0;
    @!%p8 bra SDPA_SYNC_AB;
    mov.u64 %rd9, sm_red;
    ld.shared.f32 %f6, [%rd9 +  0];
    ld.shared.f32 %f7, [%rd9 +  4]; add.f32 %f6, %f6, %f7;
    ld.shared.f32 %f7, [%rd9 +  8]; add.f32 %f6, %f6, %f7;
    ld.shared.f32 %f7, [%rd9 + 12]; add.f32 %f6, %f6, %f7;
    ld.shared.f32 %f7, [%rd9 + 16]; add.f32 %f6, %f6, %f7;
    ld.shared.f32 %f7, [%rd9 + 20]; add.f32 %f6, %f6, %f7;
    ld.shared.f32 %f7, [%rd9 + 24]; add.f32 %f6, %f6, %f7;
    ld.shared.f32 %f7, [%rd9 + 28]; add.f32 %f6, %f6, %f7;

    // Online softmax: m_new = max(m, score); alpha = exp(m - m_new); beta = exp(score - m_new)
    max.f32 %f12, %f10, %f6;
    sub.f32 %f13, %f10, %f12;
    mul.f32 %f13, %f13, 0f3FB8AA3B; // log2(e)
    ex2.approx.f32 %f13, %f13;      // alpha (0 when m == -inf and m_new finite)
    // Guard first iteration (-inf - (-inf) == NaN if score == -inf, unreachable for finite)
    setp.eq.f32 %p9, %f11, 0f00000000;
    selp.f32 %f13, 0f00000000, %f13, %p9;

    sub.f32 %f14, %f6, %f12;
    mul.f32 %f14, %f14, 0f3FB8AA3B;
    ex2.approx.f32 %f14, %f14;      // beta

    fma.rn.f32 %f11, %f11, %f13, %f14;
    mov.f32 %f10, %f12;

    mov.u64 %rd15, sm_ab;
    st.shared.f32 [%rd15 + 0], %f13;
    st.shared.f32 [%rd15 + 4], %f14;

SDPA_SYNC_AB:
    bar.sync 0;

    mov.u64 %rd15, sm_ab;
    ld.shared.f32 %f15, [%rd15 + 0]; // alpha
    ld.shared.f32 %f16, [%rd15 + 4]; // beta

    mov.u32 %r14, %r7;
SDPA_ACC:
    setp.ge.u32 %p3, %r14, %r3;
    @%p3 bra SDPA_NEXT_KV;
    cvt.u64.u32 %rd7, %r14;
    shl.b64 %rd7, %rd7, 2;
    mov.u64 %rd10, sm_o;
    add.u64 %rd10, %rd10, %rd7;
    ld.shared.f32 %f17, [%rd10];
    add.u64 %rd8, %rd14, %rd7;
    ld.global.f32 %f4, [%rd8];
    mul.f32 %f17, %f17, %f15;
    fma.rn.f32 %f17, %f4, %f16, %f17;
    st.shared.f32 [%rd10], %f17;
    add.u32 %r14, %r14, 256;
    bra SDPA_ACC;

SDPA_NEXT_KV:
    bar.sync 0;
    add.u32 %r19, %r19, 1;
    bra SDPA_KV_LOOP;

SDPA_KV_DONE:
    setp.eq.u32 %p8, %r7, 0;
    @!%p8 bra SDPA_SYNC_INV;
    mov.f32 %f12, 0f3F800000;
    div.rn.f32 %f12, %f12, %f11;
    mov.u64 %rd15, sm_ab;
    st.shared.f32 [%rd15], %f12;

SDPA_SYNC_INV:
    bar.sync 0;
    mov.u64 %rd15, sm_ab;
    ld.shared.f32 %f15, [%rd15];

    mov.u32 %r14, %r7;
SDPA_OUT:
    setp.ge.u32 %p3, %r14, %r3;
    @%p3 bra SDPA_EXIT;
    cvt.u64.u32 %rd7, %r14;
    shl.b64 %rd7, %rd7, 2;
    mov.u64 %rd10, sm_o;
    add.u64 %rd10, %rd10, %rd7;
    ld.shared.f32 %f17, [%rd10];
    mul.f32 %f17, %f17, %f15;
    add.u64 %rd8, %rd6, %rd7;
    st.global.f32 [%rd8], %f17;
    add.u32 %r14, %r14, 256;
    bra SDPA_OUT;

SDPA_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 6. embed_geglu_mul_f32: out[i] = gelu_pytorch_tanh(gate[i]) * up[i]
//    Uses overflow-safe tanh(u) = sgn(u) * (1 - exp(-2|u|)) / (1 + exp(-2|u|)).
//    Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry embed_geglu_mul_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .reg .u64 %rd<6>;
    .reg .u32 %r<4>;
    .reg .f32 %f<12>;
    .reg .pred %p<3>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra GEGLU_EXIT;

    cvt.u64.u32 %rd3, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3; ld.global.f32 %f0, [%rd4];
    add.u64 %rd5, %rd1, %rd3; ld.global.f32 %f1, [%rd5];

    // u = sqrt(2/pi) * (x + 0.044715 * x^3)
    mul.f32 %f2, %f0, %f0;
    mul.f32 %f2, %f2, %f0;
    fma.rn.f32 %f2, %f2, 0f3D372713, %f0; // 0.044715
    mul.f32 %f2, %f2, 0f3F4C422A;         // 0.79788456 (sqrt(2/pi))

    // overflow-safe tanh(u): e = exp(-2 * |u|), t = (1 - e) / (1 + e), flip sign if u < 0
    abs.f32 %f3, %f2;
    mul.f32 %f4, %f3, 0fC038AA3B;         // -2 * log2(e) = -2.88539008
    ex2.approx.f32 %f5, %f4;
    mov.f32 %f6, 0f3F800000;
    sub.f32 %f7, %f6, %f5;
    add.f32 %f8, %f6, %f5;
    div.rn.f32 %f9, %f7, %f8;
    setp.lt.f32 %p1, %f2, 0f00000000;
    neg.f32 %f10, %f9;
    selp.f32 %f9, %f10, %f9, %p1;

    // 0.5 * x * (1 + tanh(u)) * up
    add.f32 %f9, %f9, %f6;
    mul.f32 %f11, %f0, 0f3F000000;
    mul.f32 %f11, %f11, %f9;
    mul.f32 %f11, %f11, %f1;

    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f11;

GEGLU_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 7. embed_ple_gate_mul_f32:
//    gate[t, d] = gelu_pytorch_tanh(gate[t, d]) * ple[(t * n_layers + layer_idx) * ple_h + d]
//    Grid: (ceil(seq * ple_h / 256), 1, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry embed_ple_gate_mul_f32(
    .param .u64 p_gate,
    .param .u64 p_ple,
    .param .u32 p_seq,
    .param .u32 p_n_layers,
    .param .u32 p_layer_idx,
    .param .u32 p_ple_h
) {
    .reg .u64 %rd<6>;
    .reg .u32 %r<10>;
    .reg .f32 %f<12>;
    .reg .pred %p<3>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_ple];
    ld.param.u32 %r0, [p_seq];
    ld.param.u32 %r1, [p_n_layers];
    ld.param.u32 %r2, [p_layer_idx];
    ld.param.u32 %r3, [p_ple_h];

    mul.lo.u32 %r4, %r0, %r3;   // total = seq * ple_h
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r5, %r5, 8;
    mov.u32 %r6, %tid.x;
    add.u32 %r5, %r5, %r6;      // idx
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra PLE_EXIT;

    div.u32 %r7, %r5, %r3;      // t
    rem.u32 %r8, %r5, %r3;      // d
    mul.lo.u32 %r9, %r7, %r1;
    add.u32 %r9, %r9, %r2;      // t * n_layers + layer_idx
    mul.wide.u32 %rd2, %r9, %r3;
    cvt.u64.u32 %rd3, %r8;
    add.u64 %rd2, %rd2, %rd3;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd2, %rd1, %rd2;
    ld.global.f32 %f1, [%rd2];

    cvt.u64.u32 %rd4, %r5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.f32 %f0, [%rd5];

    mul.f32 %f2, %f0, %f0;
    mul.f32 %f2, %f2, %f0;
    fma.rn.f32 %f2, %f2, 0f3D372713, %f0;
    mul.f32 %f2, %f2, 0f3F4C422A;

    abs.f32 %f3, %f2;
    mul.f32 %f4, %f3, 0fC038AA3B;
    ex2.approx.f32 %f5, %f4;
    mov.f32 %f6, 0f3F800000;
    sub.f32 %f7, %f6, %f5;
    add.f32 %f8, %f6, %f5;
    div.rn.f32 %f9, %f7, %f8;
    setp.lt.f32 %p1, %f2, 0f00000000;
    neg.f32 %f10, %f9;
    selp.f32 %f9, %f10, %f9, %p1;

    add.f32 %f9, %f9, %f6;
    mul.f32 %f11, %f0, 0f3F000000;
    mul.f32 %f11, %f11, %f9;
    mul.f32 %f11, %f11, %f1;
    st.global.f32 [%rd5], %f11;

PLE_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 8. embed_add_scaled_f32: y[i] = (y[i] + x[i]) * scale
//    Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry embed_add_scaled_f32(
    .param .u64 p_y,
    .param .u64 p_x,
    .param .f32 p_scale,
    .param .u32 p_n
) {
    .reg .u64 %rd<5>;
    .reg .u32 %r<4>;
    .reg .f32 %f<4>;
    .reg .pred %p0;

    ld.param.u64 %rd0, [p_y];
    ld.param.u64 %rd1, [p_x];
    ld.param.f32 %f0, [p_scale];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra ADDS_EXIT;

    cvt.u64.u32 %rd2, %r1;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;
    mul.f32 %f1, %f1, %f0;
    st.global.f32 [%rd3], %f1;

ADDS_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 9. embed_mean_pool_f32: out[d] = (1 / seq) * sum_{t=0..seq} x[t, d]
//    Grid: (ceil(dim / 256), 1, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry embed_mean_pool_f32(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_seq,
    .param .u32 p_dim
) {
    .reg .u64 %rd<6>;
    .reg .u32 %r<6>;
    .reg .f32 %f<4>;
    .reg .pred %p<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0, [p_seq];
    ld.param.u32 %r1, [p_dim];

    mov.u32 %r2, %ctaid.x;
    shl.b32 %r2, %r2, 8;
    mov.u32 %r3, %tid.x;
    add.u32 %r2, %r2, %r3;      // d
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra POOL_EXIT;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r4, 0;
    cvt.u64.u32 %rd2, %r2;
POOL_LOOP:
    setp.ge.u32 %p1, %r4, %r0;
    @%p1 bra POOL_DONE;
    mul.wide.u32 %rd3, %r4, %r1;
    add.u64 %rd3, %rd3, %rd2;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f1, [%rd4];
    add.f32 %f0, %f0, %f1;
    add.u32 %r4, %r4, 1;
    bra POOL_LOOP;

POOL_DONE:
    cvt.rn.f32.u32 %f2, %r0;
    div.rn.f32 %f0, %f0, %f2;
    shl.b64 %rd5, %rd2, 2;
    add.u64 %rd5, %rd1, %rd5;
    st.global.f32 [%rd5], %f0;

POOL_EXIT:
    ret;
}
";
