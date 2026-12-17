//! Direct PTX ISA 7.8 (`sm_80`) quantized embedding-lookup and batched GEMV/GEMM
//! kernels for GGML **`Q4_K`**, **`Q5_K`**, **`Q6_K`**, **`Q8_0`**, **`F16`**,
//! and **`BF16`** matrices (`Nanbeige4.3-3B` and `DFlash2`).
//!
//! Zero `nvcc`, zero external crates, safe Rust.
//!
//! ## GEMM Kernel Contract (`nb_*_gemm_f32`)
//! - Computes `y[(b0 + t) * rows + row] = sum_{c=0..k} W[row, c] * x[(b0 + t) * k + c]`
//!   in exact FP32 warp-butterfly reduction for `t in 0..min(8, batch - b0)`.
//! - Grid: `(ceil(rows / 4), 1, ceil(batch / 8))`, Block: `(128, 1, 1)` (`4` warps,
//!   `1` output row per warp, `0` shared memory, `0` `bar.sync`).
//! - Fast uniform specialization for `b_cnt == 1` (single-token decode) and
//!   `b_cnt == 8` (`DFlash2` 8-token verify and 8-row prefill tiles), so every
//!   quantized weight block is loaded from VRAM **once** across up to 8 tokens.
#![forbid(unsafe_code)]

use core::ffi::CStr;

/// Complete PTX text for quantized embedding lookup and batched GEMV/GEMM.
pub const TEXT: &CStr = c".version 7.8
.target sm_80
.address_size 64

// =============================================================================
// 1. nb_embed_q4k_f32(w, tok_ids, out, hidden, batch, vocab)
//    Grid: (hidden / 256, batch, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_embed_q4k_f32(
    .param .u64 p_w,
    .param .u64 p_tok,
    .param .u64 p_out,
    .param .u32 p_hidden,
    .param .u32 p_batch,
    .param .u32 p_vocab
) {
    .reg .pred %p<6>;
    .reg .b16 %h<2>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_tok];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r2, [p_vocab];

    mov.u32 %r3, %ctaid.x;          // blk in 0..(hidden/256)
    mov.u32 %r4, %ctaid.y;          // b in 0..batch
    mov.u32 %r5, %tid.x;            // elem in 0..256
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra EQ4_DONE;

    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.u32 %r6, [%rd3];      // tok_id
    setp.ge.u32 %p1, %r6, %r2;
    @%p1 bra EQ4_DONE;

    shr.u32 %r7, %r0, 8;            // nb = hidden / 256
    mul.wide.u32 %rd4, %r6, %r7;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    mul.lo.u64 %rd4, %rd4, 144;
    add.u64 %rd6, %rd0, %rd4;       // blk_ptr

    ld.global.nc.u16 %h0, [%rd6];
    ld.global.nc.u16 %h1, [%rd6 + 2];
    cvt.f32.f16 %f0, %h0;           // d
    cvt.f32.f16 %f1, %h1;           // dmin

    // sub-block idx sb = elem >> 5 in 0..8; j = elem >> 6 in 0..4; half = (elem >> 5) & 1; l = elem & 31
    shr.u32 %r8, %r5, 5;            // sb = 0..7
    shr.u32 %r9, %r5, 6;            // j = 0..3
    and.b32 %r10, %r8, 1;           // half = 0 or 1
    and.b32 %r11, %r5, 31;          // l = 0..31

    // Extract 6-bit (sc, m) for sb in 0..7 from scales[0..12] at blk_ptr + 4
    setp.lt.u32 %p2, %r8, 4;
    @%p2 bra EQ4_SC_LO;
    // sb >= 4: sc = (scales[sb+4] & 0xF) | ((scales[sb-4] >> 6) << 4)
    //          m  = (scales[sb+4] >> 4)  | ((scales[sb] >> 6) << 4)
    add.u32 %r12, %r8, 8;           // 4 + sb + 4
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u8 %r13, [%rd7];   // scales[sb+4]
    cvt.u64.u32 %rd7, %r8;          // 4 + (sb - 4) = sb
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u8 %r14, [%rd7];   // scales[sb-4]
    add.u32 %r15, %r8, 4;           // 4 + sb
    cvt.u64.u32 %rd7, %r15;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u8 %r16, [%rd7];   // scales[sb]
    and.b32 %r17, %r13, 15;
    shr.u32 %r14, %r14, 6;
    shl.b32 %r14, %r14, 4;
    or.b32 %r17, %r17, %r14;        // sc
    shr.u32 %r18, %r13, 4;
    shr.u32 %r16, %r16, 6;
    shl.b32 %r16, %r16, 4;
    or.b32 %r18, %r18, %r16;        // m
    bra EQ4_SC_DONE;
EQ4_SC_LO:
    add.u32 %r12, %r8, 4;
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u8 %r17, [%rd7];
    and.b32 %r17, %r17, 63;
    add.u32 %r12, %r8, 8;
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u8 %r18, [%rd7];
    and.b32 %r18, %r18, 63;
EQ4_SC_DONE:
    cvt.rn.f32.u32 %f2, %r17;
    cvt.rn.f32.u32 %f3, %r18;
    mul.f32 %f2, %f0, %f2;          // d_sub
    mul.f32 %f3, %f1, %f3;          // m_sub

    // qs byte at 16 + 32*j + l
    shl.b32 %r19, %r9, 5;
    add.u32 %r19, %r19, %r11;
    add.u32 %r19, %r19, 16;
    cvt.u64.u32 %rd8, %r19;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r20, [%rd8];
    shl.b32 %r21, %r10, 2;          // 0 or 4
    shr.u32 %r20, %r20, %r21;
    and.b32 %r20, %r20, 15;
    cvt.rn.f32.u32 %f4, %r20;
    neg.f32 %f5, %f3;
    fma.rn.f32 %f4, %f2, %f4, %f5;

    // Store out[b * hidden + blk*256 + elem]
    mul.wide.u32 %rd9, %r4, %r0;
    shl.b32 %r22, %r3, 8;
    add.u32 %r22, %r22, %r5;
    cvt.u64.u32 %rd10, %r22;
    add.u64 %rd9, %rd9, %rd10;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f4;
EQ4_DONE:
    ret;
}

// =============================================================================
// 2. nb_embed_q5k_f32(w, tok_ids, out, hidden, batch, vocab)
//    Grid: (hidden / 256, batch, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_embed_q5k_f32(
    .param .u64 p_w,
    .param .u64 p_tok,
    .param .u64 p_out,
    .param .u32 p_hidden,
    .param .u32 p_batch,
    .param .u32 p_vocab
) {
    .reg .pred %p<6>;
    .reg .b16 %h<2>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_tok];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r2, [p_vocab];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %tid.x;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra EQ5_DONE;

    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.u32 %r6, [%rd3];
    setp.ge.u32 %p1, %r6, %r2;
    @%p1 bra EQ5_DONE;

    shr.u32 %r7, %r0, 8;
    mul.wide.u32 %rd4, %r6, %r7;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    mul.lo.u64 %rd4, %rd4, 176;
    add.u64 %rd6, %rd0, %rd4;

    ld.global.nc.u16 %h0, [%rd6];
    ld.global.nc.u16 %h1, [%rd6 + 2];
    cvt.f32.f16 %f0, %h0;
    cvt.f32.f16 %f1, %h1;

    shr.u32 %r8, %r5, 5;            // sb = 0..7
    shr.u32 %r9, %r5, 6;            // j = 0..3
    and.b32 %r10, %r8, 1;           // half
    and.b32 %r11, %r5, 31;          // l

    setp.lt.u32 %p2, %r8, 4;
    @%p2 bra EQ5_SC_LO;
    add.u32 %r12, %r8, 8;
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u8 %r13, [%rd7];
    cvt.u64.u32 %rd7, %r8;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u8 %r14, [%rd7];
    add.u32 %r15, %r8, 4;
    cvt.u64.u32 %rd7, %r15;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u8 %r16, [%rd7];
    and.b32 %r17, %r13, 15;
    shr.u32 %r14, %r14, 6;
    shl.b32 %r14, %r14, 4;
    or.b32 %r17, %r17, %r14;
    shr.u32 %r18, %r13, 4;
    shr.u32 %r16, %r16, 6;
    shl.b32 %r16, %r16, 4;
    or.b32 %r18, %r18, %r16;
    bra EQ5_SC_DONE;
EQ5_SC_LO:
    add.u32 %r12, %r8, 4;
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u8 %r17, [%rd7];
    and.b32 %r17, %r17, 63;
    add.u32 %r12, %r8, 8;
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u8 %r18, [%rd7];
    and.b32 %r18, %r18, 63;
EQ5_SC_DONE:
    cvt.rn.f32.u32 %f2, %r17;
    cvt.rn.f32.u32 %f3, %r18;
    mul.f32 %f2, %f0, %f2;
    mul.f32 %f3, %f1, %f3;

    // qh[l] at blk_ptr + 16 + l; bit sb in 0..7
    add.u32 %r23, %r11, 16;
    cvt.u64.u32 %rd8, %r23;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r24, [%rd8];
    shr.u32 %r24, %r24, %r8;
    and.b32 %r24, %r24, 1;
    shl.b32 %r24, %r24, 4;          // 0 or 16

    // qs at blk_ptr + 48 + 32*j + l
    shl.b32 %r19, %r9, 5;
    add.u32 %r19, %r19, %r11;
    add.u32 %r19, %r19, 48;
    cvt.u64.u32 %rd8, %r19;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r20, [%rd8];
    shl.b32 %r21, %r10, 2;
    shr.u32 %r20, %r20, %r21;
    and.b32 %r20, %r20, 15;
    add.u32 %r20, %r20, %r24;

    cvt.rn.f32.u32 %f4, %r20;
    neg.f32 %f5, %f3;
    fma.rn.f32 %f4, %f2, %f4, %f5;

    mul.wide.u32 %rd9, %r4, %r0;
    shl.b32 %r22, %r3, 8;
    add.u32 %r22, %r22, %r5;
    cvt.u64.u32 %rd10, %r22;
    add.u64 %rd9, %rd9, %rd10;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f4;
EQ5_DONE:
    ret;
}

// =============================================================================
// 3. nb_embed_q6k_f32(w, tok_ids, out, hidden, batch, vocab)
//    Grid: (hidden / 256, batch, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_embed_q6k_f32(
    .param .u64 p_w,
    .param .u64 p_tok,
    .param .u64 p_out,
    .param .u32 p_hidden,
    .param .u32 p_batch,
    .param .u32 p_vocab
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<28>;
    .reg .b32 %rs<6>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_tok];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r2, [p_vocab];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %tid.x;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra EQ6_DONE;

    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.u32 %r6, [%rd3];
    setp.ge.u32 %p1, %r6, %r2;
    @%p1 bra EQ6_DONE;

    shr.u32 %r7, %r0, 8;
    mul.wide.u32 %rd4, %r6, %r7;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    mul.lo.u64 %rd4, %rd4, 210;
    add.u64 %rd6, %rd0, %rd4;

    ld.global.nc.u16 %h0, [%rd6 + 208];
    cvt.f32.f16 %f0, %h0;           // d

    // n = elem >> 7 (0..1); q_idx = (elem >> 5) & 3 (0..3); l = elem & 31; is = l >> 4 (0..1)
    shr.u32 %r8, %r5, 7;            // n
    shr.u32 %r9, %r5, 5;
    and.b32 %r9, %r9, 3;            // q_idx: 0(base), 1(+32), 2(+64), 3(+96)
    and.b32 %r10, %r5, 31;          // l
    shr.u32 %r11, %r10, 4;          // is = l/16

    // scale index = 8*n + is + 2*q_idx
    shl.b32 %r12, %r8, 3;
    add.u32 %r12, %r12, %r11;
    shl.b32 %r13, %r9, 1;
    add.u32 %r12, %r12, %r13;
    add.u32 %r12, %r12, 192;
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.s8 %rs0, [%rd7];
    cvt.rn.f32.s32 %f1, %rs0;       // sc

    // ql byte at 64*n + (q_idx & 1)*32 + l; nibble shift = (q_idx >> 1)*4
    shl.b32 %r14, %r8, 6;
    and.b32 %r15, %r9, 1;
    shl.b32 %r15, %r15, 5;
    add.u32 %r14, %r14, %r15;
    add.u32 %r14, %r14, %r10;
    cvt.u64.u32 %rd7, %r14;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u8 %r16, [%rd7];
    shr.u32 %r17, %r9, 1;
    shl.b32 %r17, %r17, 2;
    shr.u32 %r16, %r16, %r17;
    and.b32 %r16, %r16, 15;

    // qh byte at 128 + 32*n + l; shift = q_idx * 2
    shl.b32 %r18, %r8, 5;
    add.u32 %r18, %r18, %r10;
    add.u32 %r18, %r18, 128;
    cvt.u64.u32 %rd7, %r18;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.u8 %r19, [%rd7];
    shl.b32 %r20, %r9, 1;
    shr.u32 %r19, %r19, %r20;
    and.b32 %r19, %r19, 3;
    shl.b32 %r19, %r19, 4;
    or.b32 %r16, %r16, %r19;
    sub.s32 %rs1, %r16, 32;
    cvt.rn.f32.s32 %f2, %rs1;

    mul.f32 %f3, %f0, %f1;
    mul.f32 %f3, %f3, %f2;

    mul.wide.u32 %rd9, %r4, %r0;
    shl.b32 %r21, %r3, 8;
    add.u32 %r21, %r21, %r5;
    cvt.u64.u32 %rd10, %r21;
    add.u64 %rd9, %rd9, %rd10;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f3;
EQ6_DONE:
    ret;
}

// =============================================================================
// 4. nb_embed_q8_0_f32(w, tok_ids, out, hidden, batch, vocab)
//    Grid: (hidden / 32, batch, 1), Block: (32, 1, 1)
// =============================================================================
.visible .entry nb_embed_q8_0_f32(
    .param .u64 p_w,
    .param .u64 p_tok,
    .param .u64 p_out,
    .param .u32 p_hidden,
    .param .u32 p_batch,
    .param .u32 p_vocab
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<16>;
    .reg .b32 %rs<2>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_tok];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r2, [p_vocab];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %tid.x;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra EQ8_DONE;

    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.u32 %r6, [%rd3];
    setp.ge.u32 %p1, %r6, %r2;
    @%p1 bra EQ8_DONE;

    shr.u32 %r7, %r0, 5;
    mul.wide.u32 %rd4, %r6, %r7;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    mul.lo.u64 %rd4, %rd4, 34;
    add.u64 %rd6, %rd0, %rd4;

    ld.global.nc.u16 %h0, [%rd6];
    cvt.f32.f16 %f0, %h0;
    add.u32 %r8, %r5, 2;
    cvt.u64.u32 %rd7, %r8;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.s8 %rs0, [%rd7];
    cvt.rn.f32.s32 %f1, %rs0;
    mul.f32 %f2, %f0, %f1;

    mul.wide.u32 %rd9, %r4, %r0;
    shl.b32 %r9, %r3, 5;
    add.u32 %r9, %r9, %r5;
    cvt.u64.u32 %rd10, %r9;
    add.u64 %rd9, %rd9, %rd10;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f2;
EQ8_DONE:
    ret;
}

// =============================================================================
// 5. nb_embed_f16_f32 & nb_embed_bf16_f32
//    Grid: ((hidden + 255) / 256, batch, 1), Block: (256, 1, 1)
// =============================================================================
.visible .entry nb_embed_f16_f32(
    .param .u64 p_w,
    .param .u64 p_tok,
    .param .u64 p_out,
    .param .u32 p_hidden,
    .param .u32 p_batch,
    .param .u32 p_vocab
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_tok];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r2, [p_vocab];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, 256, %r5;
    setp.ge.u32 %p0, %r4, %r1;
    setp.ge.u32 %p1, %r6, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra EF16_DONE;

    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.u32 %r7, [%rd3];
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra EF16_DONE;

    mul.wide.u32 %rd4, %r7, %r0;
    cvt.u64.u32 %rd5, %r6;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.nc.u16 %h0, [%rd4];
    cvt.f32.f16 %f0, %h0;

    mul.wide.u32 %rd6, %r4, %r0;
    add.u64 %rd6, %rd6, %rd5;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd2, %rd6;
    st.global.f32 [%rd6], %f0;
EF16_DONE:
    ret;
}

.visible .entry nb_embed_bf16_f32(
    .param .u64 p_w,
    .param .u64 p_tok,
    .param .u64 p_out,
    .param .u32 p_hidden,
    .param .u32 p_batch,
    .param .u32 p_vocab
) {
    .reg .pred %p<4>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_tok];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_hidden];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r2, [p_vocab];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, 256, %r5;
    setp.ge.u32 %p0, %r4, %r1;
    setp.ge.u32 %p1, %r6, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra EBF16_DONE;

    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.u32 %r7, [%rd3];
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra EBF16_DONE;

    mul.wide.u32 %rd4, %r7, %r0;
    cvt.u64.u32 %rd5, %r6;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.nc.u16 %r8, [%rd4];
    shl.b32 %r8, %r8, 16;
    mov.b32 %f0, %r8;

    mul.wide.u32 %rd6, %r4, %r0;
    add.u64 %rd6, %rd6, %rd5;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd2, %rd6;
    st.global.f32 [%rd6], %f0;
EBF16_DONE:
    ret;
}

// =============================================================================
// 6. nb_q4k_gemm_f32(w, x, y, rows, k, batch)
//    Vectorized low-register exact-FP32 Q4_K GEMM (B = 1..=8 slices).
//    Lane mapping: j = lane >> 3 (0..3), g = lane & 7 (0..7) -> 1 coalesced
//    128-byte u32 qs load + 2 coalesced 128-bit v4.f32 x loads per block.
//    Bit-identical reduction order to nb_q4k_gemv_f32.
//    Grid: (ceil(rows/4), 1, ceil(batch/8)), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_q4k_gemm_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .reg .pred %p<13>;
    .reg .b16 %h<2>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<26>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;            // warp = 0..3
    and.b32 %r5, %r3, 31;           // lane = 0..31
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 4, %r4;    // row
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra GQ4_EXIT;

    mov.u32 %r8, %ctaid.z;
    shl.b32 %r8, %r8, 3;            // b0 = ctaid.z * 8
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra GQ4_EXIT;
    sub.u32 %r9, %r2, %r8;
    min.u32 %r9, %r9, 8;            // b_cnt in 1..=8

    setp.eq.u32 %p2, %r9, 1;
    setp.gt.u32 %p4, %r9, 1;
    setp.gt.u32 %p5, %r9, 2;
    setp.gt.u32 %p6, %r9, 3;
    setp.gt.u32 %p7, %r9, 4;
    setp.gt.u32 %p8, %r9, 5;
    setp.gt.u32 %p9, %r9, 6;
    setp.gt.u32 %p10, %r9, 7;

    shr.u32 %r10, %r1, 8;           // nb = k / 256
    mul.wide.u32 %rd3, %r7, %r10;
    mul.lo.u64 %rd3, %rd3, 144;
    add.u64 %rd4, %rd0, %rd3;       // w_ptr

    // j = lane >> 3 (0..3), g = lane & 7 (0..7)
    shr.u32 %r12, %r5, 3;           // j
    and.b32 %r13, %r5, 7;           // g
    setp.lt.u32 %p3, %r12, 2;       // j < 2
    and.b32 %r14, %r12, 1;
    shl.b32 %r14, %r14, 4;          // sh_lo = (j & 1) * 16 (0 or 16)
    add.u32 %r15, %r14, 8;          // sh_hi = sh_lo + 8    (8 or 24)
    shl.b32 %r16, %r5, 2;           // 32*j + 4*g == lane * 4
    add.u32 %r16, %r16, 16;         // qs byte offset within block
    cvt.u64.u32 %rd13, %r16;

    // x_lo element offset = 64*j + 4*g
    shl.b32 %r17, %r12, 6;
    shl.b32 %r18, %r13, 2;
    add.u32 %r17, %r17, %r18;
    mul.wide.u32 %rd5, %r8, %r1;
    cvt.u64.u32 %rd6, %r17;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;       // x_ptr0 (16-byte aligned!)
    mul.wide.u32 %rd7, %r1, 4;      // row_stride_x

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;

    mov.u32 %r11, 0;
GQ4_LOOP:
    setp.ge.u32 %p11, %r11, %r10;
    @%p11 bra GQ4_REDUCE;

    ld.global.nc.u16 %h0, [%rd4];
    ld.global.nc.u16 %h1, [%rd4 + 2];
    cvt.f32.f16 %f8, %h0;           // d
    cvt.f32.f16 %f9, %h1;           // dmin
    ld.global.nc.u32 %r19, [%rd4 + 4];   // w0
    ld.global.nc.u32 %r20, [%rd4 + 8];   // w1
    ld.global.nc.u32 %r21, [%rd4 + 12];  // w2

    @%p3 bra GQ4_SC_LO;
    shr.u32 %r22, %r21, %r14; and.b32 %r22, %r22, 15;
    add.u32 %r26, %r14, 6; shr.u32 %r27, %r19, %r26; and.b32 %r27, %r27, 3; shl.b32 %r27, %r27, 4; or.b32 %r22, %r22, %r27;
    add.u32 %r26, %r14, 4; shr.u32 %r23, %r21, %r26; and.b32 %r23, %r23, 15;
    add.u32 %r26, %r14, 6; shr.u32 %r27, %r20, %r26; and.b32 %r27, %r27, 3; shl.b32 %r27, %r27, 4; or.b32 %r23, %r23, %r27;
    shr.u32 %r24, %r21, %r15; and.b32 %r24, %r24, 15;
    add.u32 %r26, %r15, 6; shr.u32 %r27, %r19, %r26; and.b32 %r27, %r27, 3; shl.b32 %r27, %r27, 4; or.b32 %r24, %r24, %r27;
    add.u32 %r26, %r15, 4; shr.u32 %r25, %r21, %r26; and.b32 %r25, %r25, 15;
    add.u32 %r26, %r15, 6; shr.u32 %r27, %r20, %r26; and.b32 %r27, %r27, 3; shl.b32 %r27, %r27, 4; or.b32 %r25, %r25, %r27;
    bra GQ4_SC_DONE;
GQ4_SC_LO:
    shr.u32 %r22, %r19, %r14; and.b32 %r22, %r22, 63;
    shr.u32 %r23, %r20, %r14; and.b32 %r23, %r23, 63;
    shr.u32 %r24, %r19, %r15; and.b32 %r24, %r24, 63;
    shr.u32 %r25, %r20, %r15; and.b32 %r25, %r25, 63;
GQ4_SC_DONE:
    cvt.rn.f32.u32 %f10, %r22; mul.f32 %f10, %f8, %f10; // d_lo
    cvt.rn.f32.u32 %f11, %r23; mul.f32 %f11, %f9, %f11; neg.f32 %f11, %f11; // -m_lo
    cvt.rn.f32.u32 %f12, %r24; mul.f32 %f12, %f8, %f12; // d_hi
    cvt.rn.f32.u32 %f13, %r25; mul.f32 %f13, %f9, %f13; neg.f32 %f13, %f13; // -m_hi

    add.u64 %rd8, %rd4, %rd13;
    ld.global.nc.u32 %r28, [%rd8];  // 4 coalesced qs bytes

    // Low nibbles -> %f14..%f17
    and.b32 %r29, %r28, 15;           cvt.rn.f32.u32 %f14, %r29; fma.rn.f32 %f14, %f10, %f14, %f11;
    shr.u32 %r29, %r28, 8;  and.b32 %r29, %r29, 15; cvt.rn.f32.u32 %f15, %r29; fma.rn.f32 %f15, %f10, %f15, %f11;
    shr.u32 %r29, %r28, 16; and.b32 %r29, %r29, 15; cvt.rn.f32.u32 %f16, %r29; fma.rn.f32 %f16, %f10, %f16, %f11;
    shr.u32 %r29, %r28, 24; and.b32 %r29, %r29, 15; cvt.rn.f32.u32 %f17, %r29; fma.rn.f32 %f17, %f10, %f17, %f11;

    @%p9 bra GQ4_LO_78;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd5];
    fma.rn.f32 %f0, %f14, %f18, %f0; fma.rn.f32 %f0, %f15, %f19, %f0;
    fma.rn.f32 %f0, %f16, %f20, %f0; fma.rn.f32 %f0, %f17, %f21, %f0;
    @%p2 bra GQ4_HI_PACK;

    add.u64 %rd9, %rd5, %rd7;
    @!%p4 bra GQ4_HI_PACK;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    fma.rn.f32 %f1, %f14, %f18, %f1; fma.rn.f32 %f1, %f15, %f19, %f1;
    fma.rn.f32 %f1, %f16, %f20, %f1; fma.rn.f32 %f1, %f17, %f21, %f1;
    add.u64 %rd9, %rd9, %rd7;
    @!%p5 bra GQ4_HI_PACK;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    fma.rn.f32 %f2, %f14, %f18, %f2; fma.rn.f32 %f2, %f15, %f19, %f2;
    fma.rn.f32 %f2, %f16, %f20, %f2; fma.rn.f32 %f2, %f17, %f21, %f2;
    add.u64 %rd9, %rd9, %rd7;
    @!%p6 bra GQ4_HI_PACK;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    fma.rn.f32 %f3, %f14, %f18, %f3; fma.rn.f32 %f3, %f15, %f19, %f3;
    fma.rn.f32 %f3, %f16, %f20, %f3; fma.rn.f32 %f3, %f17, %f21, %f3;
    add.u64 %rd9, %rd9, %rd7;
    @!%p7 bra GQ4_HI_PACK;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    fma.rn.f32 %f4, %f14, %f18, %f4; fma.rn.f32 %f4, %f15, %f19, %f4;
    fma.rn.f32 %f4, %f16, %f20, %f4; fma.rn.f32 %f4, %f17, %f21, %f4;
    add.u64 %rd9, %rd9, %rd7;
    @!%p8 bra GQ4_HI_PACK;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    fma.rn.f32 %f5, %f14, %f18, %f5; fma.rn.f32 %f5, %f15, %f19, %f5;
    fma.rn.f32 %f5, %f16, %f20, %f5; fma.rn.f32 %f5, %f17, %f21, %f5;
    bra GQ4_HI_PACK;

GQ4_LO_78:
    add.u64 %rd9, %rd5, %rd7;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd5];
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f0, %f14, %f18, %f0; fma.rn.f32 %f0, %f15, %f19, %f0;
    fma.rn.f32 %f0, %f16, %f20, %f0; fma.rn.f32 %f0, %f17, %f21, %f0;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f1, %f14, %f22, %f1; fma.rn.f32 %f1, %f15, %f23, %f1;
    fma.rn.f32 %f1, %f16, %f24, %f1; fma.rn.f32 %f1, %f17, %f25, %f1;
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f2, %f14, %f18, %f2; fma.rn.f32 %f2, %f15, %f19, %f2;
    fma.rn.f32 %f2, %f16, %f20, %f2; fma.rn.f32 %f2, %f17, %f21, %f2;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f3, %f14, %f22, %f3; fma.rn.f32 %f3, %f15, %f23, %f3;
    fma.rn.f32 %f3, %f16, %f24, %f3; fma.rn.f32 %f3, %f17, %f25, %f3;
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f4, %f14, %f18, %f4; fma.rn.f32 %f4, %f15, %f19, %f4;
    fma.rn.f32 %f4, %f16, %f20, %f4; fma.rn.f32 %f4, %f17, %f21, %f4;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f5, %f14, %f22, %f5; fma.rn.f32 %f5, %f15, %f23, %f5;
    fma.rn.f32 %f5, %f16, %f24, %f5; fma.rn.f32 %f5, %f17, %f25, %f5;
    @%p10 ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9];
    fma.rn.f32 %f6, %f14, %f18, %f6; fma.rn.f32 %f6, %f15, %f19, %f6;
    fma.rn.f32 %f6, %f16, %f20, %f6; fma.rn.f32 %f6, %f17, %f21, %f6;
    @!%p10 bra GQ4_HI_PACK;
    fma.rn.f32 %f7, %f14, %f22, %f7; fma.rn.f32 %f7, %f15, %f23, %f7;
    fma.rn.f32 %f7, %f16, %f24, %f7; fma.rn.f32 %f7, %f17, %f25, %f7;

GQ4_HI_PACK:
    // High nibbles -> reuse %f14..%f17
    shr.u32 %r29, %r28, 4;  and.b32 %r29, %r29, 15; cvt.rn.f32.u32 %f14, %r29; fma.rn.f32 %f14, %f12, %f14, %f13;
    shr.u32 %r29, %r28, 12; and.b32 %r29, %r29, 15; cvt.rn.f32.u32 %f15, %r29; fma.rn.f32 %f15, %f12, %f15, %f13;
    shr.u32 %r29, %r28, 20; and.b32 %r29, %r29, 15; cvt.rn.f32.u32 %f16, %r29; fma.rn.f32 %f16, %f12, %f16, %f13;
    shr.u32 %r29, %r28, 28;                         cvt.rn.f32.u32 %f17, %r29; fma.rn.f32 %f17, %f12, %f17, %f13;

    @%p9 bra GQ4_HI_78;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd5 + 128];
    fma.rn.f32 %f0, %f14, %f18, %f0; fma.rn.f32 %f0, %f15, %f19, %f0;
    fma.rn.f32 %f0, %f16, %f20, %f0; fma.rn.f32 %f0, %f17, %f21, %f0;
    @%p2 bra GQ4_NEXT;

    add.u64 %rd9, %rd5, %rd7;
    @!%p4 bra GQ4_NEXT;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    fma.rn.f32 %f1, %f14, %f18, %f1; fma.rn.f32 %f1, %f15, %f19, %f1;
    fma.rn.f32 %f1, %f16, %f20, %f1; fma.rn.f32 %f1, %f17, %f21, %f1;
    add.u64 %rd9, %rd9, %rd7;
    @!%p5 bra GQ4_NEXT;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    fma.rn.f32 %f2, %f14, %f18, %f2; fma.rn.f32 %f2, %f15, %f19, %f2;
    fma.rn.f32 %f2, %f16, %f20, %f2; fma.rn.f32 %f2, %f17, %f21, %f2;
    add.u64 %rd9, %rd9, %rd7;
    @!%p6 bra GQ4_NEXT;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    fma.rn.f32 %f3, %f14, %f18, %f3; fma.rn.f32 %f3, %f15, %f19, %f3;
    fma.rn.f32 %f3, %f16, %f20, %f3; fma.rn.f32 %f3, %f17, %f21, %f3;
    add.u64 %rd9, %rd9, %rd7;
    @!%p7 bra GQ4_NEXT;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    fma.rn.f32 %f4, %f14, %f18, %f4; fma.rn.f32 %f4, %f15, %f19, %f4;
    fma.rn.f32 %f4, %f16, %f20, %f4; fma.rn.f32 %f4, %f17, %f21, %f4;
    add.u64 %rd9, %rd9, %rd7;
    @!%p8 bra GQ4_NEXT;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    fma.rn.f32 %f5, %f14, %f18, %f5; fma.rn.f32 %f5, %f15, %f19, %f5;
    fma.rn.f32 %f5, %f16, %f20, %f5; fma.rn.f32 %f5, %f17, %f21, %f5;
    bra GQ4_NEXT;

GQ4_HI_78:
    add.u64 %rd9, %rd5, %rd7;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd5 + 128];
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9 + 128];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f0, %f14, %f18, %f0; fma.rn.f32 %f0, %f15, %f19, %f0;
    fma.rn.f32 %f0, %f16, %f20, %f0; fma.rn.f32 %f0, %f17, %f21, %f0;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f1, %f14, %f22, %f1; fma.rn.f32 %f1, %f15, %f23, %f1;
    fma.rn.f32 %f1, %f16, %f24, %f1; fma.rn.f32 %f1, %f17, %f25, %f1;
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9 + 128];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f2, %f14, %f18, %f2; fma.rn.f32 %f2, %f15, %f19, %f2;
    fma.rn.f32 %f2, %f16, %f20, %f2; fma.rn.f32 %f2, %f17, %f21, %f2;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f3, %f14, %f22, %f3; fma.rn.f32 %f3, %f15, %f23, %f3;
    fma.rn.f32 %f3, %f16, %f24, %f3; fma.rn.f32 %f3, %f17, %f25, %f3;
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9 + 128];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f4, %f14, %f18, %f4; fma.rn.f32 %f4, %f15, %f19, %f4;
    fma.rn.f32 %f4, %f16, %f20, %f4; fma.rn.f32 %f4, %f17, %f21, %f4;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f5, %f14, %f22, %f5; fma.rn.f32 %f5, %f15, %f23, %f5;
    fma.rn.f32 %f5, %f16, %f24, %f5; fma.rn.f32 %f5, %f17, %f25, %f5;
    @%p10 ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9 + 128];
    fma.rn.f32 %f6, %f14, %f18, %f6; fma.rn.f32 %f6, %f15, %f19, %f6;
    fma.rn.f32 %f6, %f16, %f20, %f6; fma.rn.f32 %f6, %f17, %f21, %f6;
    @!%p10 bra GQ4_NEXT;
    fma.rn.f32 %f7, %f14, %f22, %f7; fma.rn.f32 %f7, %f15, %f23, %f7;
    fma.rn.f32 %f7, %f16, %f24, %f7; fma.rn.f32 %f7, %f17, %f25, %f7;

GQ4_NEXT:
    add.u64 %rd4, %rd4, 144;
    add.u64 %rd5, %rd5, 1024;
    add.u32 %r11, %r11, 1;
    bra GQ4_LOOP;

GQ4_REDUCE:
    shfl.sync.bfly.b32 %f22, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f22;
    shfl.sync.bfly.b32 %f22, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f22;
    shfl.sync.bfly.b32 %f22, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f22;
    shfl.sync.bfly.b32 %f22, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f22;
    shfl.sync.bfly.b32 %f22, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f22;

    mul.wide.u32 %rd10, %r8, %r0;
    cvt.u64.u32 %rd11, %r7;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    mul.wide.u32 %rd12, %r0, 4;

    setp.eq.u32 %p11, %r5, 0;
    @%p11 st.global.f32 [%rd10], %f0;
    @%p2 bra GQ4_EXIT;

    @!%p4 bra GQ4_EXIT;
    shfl.sync.bfly.b32 %f22, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f22;
    shfl.sync.bfly.b32 %f22, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f22;
    shfl.sync.bfly.b32 %f22, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f22;
    shfl.sync.bfly.b32 %f22, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f22;
    shfl.sync.bfly.b32 %f22, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f1;

    @!%p5 bra GQ4_EXIT;
    shfl.sync.bfly.b32 %f22, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f22;
    shfl.sync.bfly.b32 %f22, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f22;
    shfl.sync.bfly.b32 %f22, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f22;
    shfl.sync.bfly.b32 %f22, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f22;
    shfl.sync.bfly.b32 %f22, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f2;

    @!%p6 bra GQ4_EXIT;
    shfl.sync.bfly.b32 %f22, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f22;
    shfl.sync.bfly.b32 %f22, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f22;
    shfl.sync.bfly.b32 %f22, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f22;
    shfl.sync.bfly.b32 %f22, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f22;
    shfl.sync.bfly.b32 %f22, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f3;

    @!%p7 bra GQ4_EXIT;
    shfl.sync.bfly.b32 %f22, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f22;
    shfl.sync.bfly.b32 %f22, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f22;
    shfl.sync.bfly.b32 %f22, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f22;
    shfl.sync.bfly.b32 %f22, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f22;
    shfl.sync.bfly.b32 %f22, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f4;

    @!%p8 bra GQ4_EXIT;
    shfl.sync.bfly.b32 %f22, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f22;
    shfl.sync.bfly.b32 %f22, %f5, 8,  31, 0xffffffff; add.f32 %f5, %f5, %f22;
    shfl.sync.bfly.b32 %f22, %f5, 4,  31, 0xffffffff; add.f32 %f5, %f5, %f22;
    shfl.sync.bfly.b32 %f22, %f5, 2,  31, 0xffffffff; add.f32 %f5, %f5, %f22;
    shfl.sync.bfly.b32 %f22, %f5, 1,  31, 0xffffffff; add.f32 %f5, %f5, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f5;

    @!%p9 bra GQ4_EXIT;
    shfl.sync.bfly.b32 %f22, %f6, 16, 31, 0xffffffff; add.f32 %f6, %f6, %f22;
    shfl.sync.bfly.b32 %f22, %f6, 8,  31, 0xffffffff; add.f32 %f6, %f6, %f22;
    shfl.sync.bfly.b32 %f22, %f6, 4,  31, 0xffffffff; add.f32 %f6, %f6, %f22;
    shfl.sync.bfly.b32 %f22, %f6, 2,  31, 0xffffffff; add.f32 %f6, %f6, %f22;
    shfl.sync.bfly.b32 %f22, %f6, 1,  31, 0xffffffff; add.f32 %f6, %f6, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f6;

    @!%p10 bra GQ4_EXIT;
    shfl.sync.bfly.b32 %f22, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f22;
    shfl.sync.bfly.b32 %f22, %f7, 8,  31, 0xffffffff; add.f32 %f7, %f7, %f22;
    shfl.sync.bfly.b32 %f22, %f7, 4,  31, 0xffffffff; add.f32 %f7, %f7, %f22;
    shfl.sync.bfly.b32 %f22, %f7, 2,  31, 0xffffffff; add.f32 %f7, %f7, %f22;
    shfl.sync.bfly.b32 %f22, %f7, 1,  31, 0xffffffff; add.f32 %f7, %f7, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f7;
GQ4_EXIT:
    ret;
}

// =============================================================================
// 7. nb_q5k_gemm_f32(w, x, y, rows, k, batch)
//    Vectorized low-register exact-FP32 Q5_K GEMM (B = 1..=8 slices).
//    Bit-identical reduction order to nb_q5k_gemv_f32.
//    Grid: (ceil(rows/4), 1, ceil(batch/8)), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_q5k_gemm_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .reg .pred %p<13>;
    .reg .b16 %h<2>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<26>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 4, %r4;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra GQ5_EXIT;

    mov.u32 %r8, %ctaid.z;
    shl.b32 %r8, %r8, 3;
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra GQ5_EXIT;
    sub.u32 %r9, %r2, %r8;
    min.u32 %r9, %r9, 8;

    setp.eq.u32 %p2, %r9, 1;
    setp.gt.u32 %p4, %r9, 1;
    setp.gt.u32 %p5, %r9, 2;
    setp.gt.u32 %p6, %r9, 3;
    setp.gt.u32 %p7, %r9, 4;
    setp.gt.u32 %p8, %r9, 5;
    setp.gt.u32 %p9, %r9, 6;
    setp.gt.u32 %p10, %r9, 7;

    shr.u32 %r10, %r1, 8;
    mul.wide.u32 %rd3, %r7, %r10;
    mul.lo.u64 %rd3, %rd3, 176;
    add.u64 %rd4, %rd0, %rd3;

    shr.u32 %r12, %r5, 3;           // j = 0..3
    and.b32 %r13, %r5, 7;           // g = 0..7
    setp.lt.u32 %p3, %r12, 2;
    and.b32 %r14, %r12, 1;
    shl.b32 %r14, %r14, 4;          // sh_lo
    add.u32 %r15, %r14, 8;          // sh_hi
    shl.b32 %r30, %r12, 1;          // 2*j (qh bit for lo)
    add.u32 %r31, %r30, 1;          // 2*j + 1 (qh bit for hi)

    shl.b32 %r16, %r13, 2;          // 4*g
    add.u32 %r32, %r16, 16;         // qh byte offset
    cvt.u64.u32 %rd14, %r32;
    shl.b32 %r33, %r5, 2;
    add.u32 %r33, %r33, 48;         // qs byte offset (48 + 32*j + 4*g)
    cvt.u64.u32 %rd13, %r33;

    shl.b32 %r17, %r12, 6;
    add.u32 %r17, %r17, %r16;       // 64*j + 4*g
    mul.wide.u32 %rd5, %r8, %r1;
    cvt.u64.u32 %rd6, %r17;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd7, %r1, 4;

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;

    mov.u32 %r11, 0;
GQ5_LOOP:
    setp.ge.u32 %p11, %r11, %r10;
    @%p11 bra GQ5_REDUCE;

    ld.global.nc.u16 %h0, [%rd4];
    ld.global.nc.u16 %h1, [%rd4 + 2];
    cvt.f32.f16 %f8, %h0;
    cvt.f32.f16 %f9, %h1;
    ld.global.nc.u32 %r19, [%rd4 + 4];
    ld.global.nc.u32 %r20, [%rd4 + 8];
    ld.global.nc.u32 %r21, [%rd4 + 12];

    @%p3 bra GQ5_SC_LO;
    shr.u32 %r22, %r21, %r14; and.b32 %r22, %r22, 15;
    add.u32 %r26, %r14, 6; shr.u32 %r27, %r19, %r26; and.b32 %r27, %r27, 3; shl.b32 %r27, %r27, 4; or.b32 %r22, %r22, %r27;
    add.u32 %r26, %r14, 4; shr.u32 %r23, %r21, %r26; and.b32 %r23, %r23, 15;
    add.u32 %r26, %r14, 6; shr.u32 %r27, %r20, %r26; and.b32 %r27, %r27, 3; shl.b32 %r27, %r27, 4; or.b32 %r23, %r23, %r27;
    shr.u32 %r24, %r21, %r15; and.b32 %r24, %r24, 15;
    add.u32 %r26, %r15, 6; shr.u32 %r27, %r19, %r26; and.b32 %r27, %r27, 3; shl.b32 %r27, %r27, 4; or.b32 %r24, %r24, %r27;
    add.u32 %r26, %r15, 4; shr.u32 %r25, %r21, %r26; and.b32 %r25, %r25, 15;
    add.u32 %r26, %r15, 6; shr.u32 %r27, %r20, %r26; and.b32 %r27, %r27, 3; shl.b32 %r27, %r27, 4; or.b32 %r25, %r25, %r27;
    bra GQ5_SC_DONE;
GQ5_SC_LO:
    shr.u32 %r22, %r19, %r14; and.b32 %r22, %r22, 63;
    shr.u32 %r23, %r20, %r14; and.b32 %r23, %r23, 63;
    shr.u32 %r24, %r19, %r15; and.b32 %r24, %r24, 63;
    shr.u32 %r25, %r20, %r15; and.b32 %r25, %r25, 63;
GQ5_SC_DONE:
    cvt.rn.f32.u32 %f10, %r22; mul.f32 %f10, %f8, %f10;
    cvt.rn.f32.u32 %f11, %r23; mul.f32 %f11, %f9, %f11; neg.f32 %f11, %f11;
    cvt.rn.f32.u32 %f12, %r24; mul.f32 %f12, %f8, %f12;
    cvt.rn.f32.u32 %f13, %r25; mul.f32 %f13, %f9, %f13; neg.f32 %f13, %f13;

    add.u64 %rd8, %rd4, %rd14; ld.global.nc.u32 %r34, [%rd8]; // qh_word
    add.u64 %rd8, %rd4, %rd13; ld.global.nc.u32 %r28, [%rd8]; // qs_word

    // Low nibbles + qh bit (2*j) -> %f14..%f17
    shr.u32 %r35, %r34, %r30;
    and.b32 %r29, %r28, 15;           shl.b32 %r26, %r35, 4;  and.b32 %r26, %r26, 16; add.u32 %r29, %r29, %r26; cvt.rn.f32.u32 %f14, %r29; fma.rn.f32 %f14, %f10, %f14, %f11;
    shr.u32 %r29, %r28, 8;  and.b32 %r29, %r29, 15; shr.u32 %r26, %r35, 4;  and.b32 %r26, %r26, 16; add.u32 %r29, %r29, %r26; cvt.rn.f32.u32 %f15, %r29; fma.rn.f32 %f15, %f10, %f15, %f11;
    shr.u32 %r29, %r28, 16; and.b32 %r29, %r29, 15; shr.u32 %r26, %r35, 12; and.b32 %r26, %r26, 16; add.u32 %r29, %r29, %r26; cvt.rn.f32.u32 %f16, %r29; fma.rn.f32 %f16, %f10, %f16, %f11;
    shr.u32 %r29, %r28, 24; and.b32 %r29, %r29, 15; shr.u32 %r26, %r35, 20; and.b32 %r26, %r26, 16; add.u32 %r29, %r29, %r26; cvt.rn.f32.u32 %f17, %r29; fma.rn.f32 %f17, %f10, %f17, %f11;

    @%p9 bra GQ5_LO_78;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd5];
    fma.rn.f32 %f0, %f14, %f18, %f0; fma.rn.f32 %f0, %f15, %f19, %f0;
    fma.rn.f32 %f0, %f16, %f20, %f0; fma.rn.f32 %f0, %f17, %f21, %f0;
    @%p2 bra GQ5_HI_PACK;

    add.u64 %rd9, %rd5, %rd7;
    @!%p4 bra GQ5_HI_PACK;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    fma.rn.f32 %f1, %f14, %f18, %f1; fma.rn.f32 %f1, %f15, %f19, %f1;
    fma.rn.f32 %f1, %f16, %f20, %f1; fma.rn.f32 %f1, %f17, %f21, %f1;
    add.u64 %rd9, %rd9, %rd7;
    @!%p5 bra GQ5_HI_PACK;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    fma.rn.f32 %f2, %f14, %f18, %f2; fma.rn.f32 %f2, %f15, %f19, %f2;
    fma.rn.f32 %f2, %f16, %f20, %f2; fma.rn.f32 %f2, %f17, %f21, %f2;
    add.u64 %rd9, %rd9, %rd7;
    @!%p6 bra GQ5_HI_PACK;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    fma.rn.f32 %f3, %f14, %f18, %f3; fma.rn.f32 %f3, %f15, %f19, %f3;
    fma.rn.f32 %f3, %f16, %f20, %f3; fma.rn.f32 %f3, %f17, %f21, %f3;
    add.u64 %rd9, %rd9, %rd7;
    @!%p7 bra GQ5_HI_PACK;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    fma.rn.f32 %f4, %f14, %f18, %f4; fma.rn.f32 %f4, %f15, %f19, %f4;
    fma.rn.f32 %f4, %f16, %f20, %f4; fma.rn.f32 %f4, %f17, %f21, %f4;
    add.u64 %rd9, %rd9, %rd7;
    @!%p8 bra GQ5_HI_PACK;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    fma.rn.f32 %f5, %f14, %f18, %f5; fma.rn.f32 %f5, %f15, %f19, %f5;
    fma.rn.f32 %f5, %f16, %f20, %f5; fma.rn.f32 %f5, %f17, %f21, %f5;
    bra GQ5_HI_PACK;

GQ5_LO_78:
    add.u64 %rd9, %rd5, %rd7;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd5];
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f0, %f14, %f18, %f0; fma.rn.f32 %f0, %f15, %f19, %f0;
    fma.rn.f32 %f0, %f16, %f20, %f0; fma.rn.f32 %f0, %f17, %f21, %f0;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f1, %f14, %f22, %f1; fma.rn.f32 %f1, %f15, %f23, %f1;
    fma.rn.f32 %f1, %f16, %f24, %f1; fma.rn.f32 %f1, %f17, %f25, %f1;
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f2, %f14, %f18, %f2; fma.rn.f32 %f2, %f15, %f19, %f2;
    fma.rn.f32 %f2, %f16, %f20, %f2; fma.rn.f32 %f2, %f17, %f21, %f2;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f3, %f14, %f22, %f3; fma.rn.f32 %f3, %f15, %f23, %f3;
    fma.rn.f32 %f3, %f16, %f24, %f3; fma.rn.f32 %f3, %f17, %f25, %f3;
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f4, %f14, %f18, %f4; fma.rn.f32 %f4, %f15, %f19, %f4;
    fma.rn.f32 %f4, %f16, %f20, %f4; fma.rn.f32 %f4, %f17, %f21, %f4;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f5, %f14, %f22, %f5; fma.rn.f32 %f5, %f15, %f23, %f5;
    fma.rn.f32 %f5, %f16, %f24, %f5; fma.rn.f32 %f5, %f17, %f25, %f5;
    @%p10 ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9];
    fma.rn.f32 %f6, %f14, %f18, %f6; fma.rn.f32 %f6, %f15, %f19, %f6;
    fma.rn.f32 %f6, %f16, %f20, %f6; fma.rn.f32 %f6, %f17, %f21, %f6;
    @!%p10 bra GQ5_HI_PACK;
    fma.rn.f32 %f7, %f14, %f22, %f7; fma.rn.f32 %f7, %f15, %f23, %f7;
    fma.rn.f32 %f7, %f16, %f24, %f7; fma.rn.f32 %f7, %f17, %f25, %f7;

GQ5_HI_PACK:
    // High nibbles + qh bit (2*j + 1) -> %f14..%f17
    shr.u32 %r35, %r34, %r31;
    shr.u32 %r29, %r28, 4;  and.b32 %r29, %r29, 15; shl.b32 %r26, %r35, 4;  and.b32 %r26, %r26, 16; add.u32 %r29, %r29, %r26; cvt.rn.f32.u32 %f14, %r29; fma.rn.f32 %f14, %f12, %f14, %f13;
    shr.u32 %r29, %r28, 12; and.b32 %r29, %r29, 15; shr.u32 %r26, %r35, 4;  and.b32 %r26, %r26, 16; add.u32 %r29, %r29, %r26; cvt.rn.f32.u32 %f15, %r29; fma.rn.f32 %f15, %f12, %f15, %f13;
    shr.u32 %r29, %r28, 20; and.b32 %r29, %r29, 15; shr.u32 %r26, %r35, 12; and.b32 %r26, %r26, 16; add.u32 %r29, %r29, %r26; cvt.rn.f32.u32 %f16, %r29; fma.rn.f32 %f16, %f12, %f16, %f13;
    shr.u32 %r29, %r28, 28;                         shr.u32 %r26, %r35, 20; and.b32 %r26, %r26, 16; add.u32 %r29, %r29, %r26; cvt.rn.f32.u32 %f17, %r29; fma.rn.f32 %f17, %f12, %f17, %f13;

    @%p9 bra GQ5_HI_78;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd5 + 128];
    fma.rn.f32 %f0, %f14, %f18, %f0; fma.rn.f32 %f0, %f15, %f19, %f0;
    fma.rn.f32 %f0, %f16, %f20, %f0; fma.rn.f32 %f0, %f17, %f21, %f0;
    @%p2 bra GQ5_NEXT;

    add.u64 %rd9, %rd5, %rd7;
    @!%p4 bra GQ5_NEXT;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    fma.rn.f32 %f1, %f14, %f18, %f1; fma.rn.f32 %f1, %f15, %f19, %f1;
    fma.rn.f32 %f1, %f16, %f20, %f1; fma.rn.f32 %f1, %f17, %f21, %f1;
    add.u64 %rd9, %rd9, %rd7;
    @!%p5 bra GQ5_NEXT;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    fma.rn.f32 %f2, %f14, %f18, %f2; fma.rn.f32 %f2, %f15, %f19, %f2;
    fma.rn.f32 %f2, %f16, %f20, %f2; fma.rn.f32 %f2, %f17, %f21, %f2;
    add.u64 %rd9, %rd9, %rd7;
    @!%p6 bra GQ5_NEXT;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    fma.rn.f32 %f3, %f14, %f18, %f3; fma.rn.f32 %f3, %f15, %f19, %f3;
    fma.rn.f32 %f3, %f16, %f20, %f3; fma.rn.f32 %f3, %f17, %f21, %f3;
    add.u64 %rd9, %rd9, %rd7;
    @!%p7 bra GQ5_NEXT;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    fma.rn.f32 %f4, %f14, %f18, %f4; fma.rn.f32 %f4, %f15, %f19, %f4;
    fma.rn.f32 %f4, %f16, %f20, %f4; fma.rn.f32 %f4, %f17, %f21, %f4;
    add.u64 %rd9, %rd9, %rd7;
    @!%p8 bra GQ5_NEXT;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    fma.rn.f32 %f5, %f14, %f18, %f5; fma.rn.f32 %f5, %f15, %f19, %f5;
    fma.rn.f32 %f5, %f16, %f20, %f5; fma.rn.f32 %f5, %f17, %f21, %f5;
    bra GQ5_NEXT;

GQ5_HI_78:
    add.u64 %rd9, %rd5, %rd7;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd5 + 128];
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9 + 128];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f0, %f14, %f18, %f0; fma.rn.f32 %f0, %f15, %f19, %f0;
    fma.rn.f32 %f0, %f16, %f20, %f0; fma.rn.f32 %f0, %f17, %f21, %f0;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f1, %f14, %f22, %f1; fma.rn.f32 %f1, %f15, %f23, %f1;
    fma.rn.f32 %f1, %f16, %f24, %f1; fma.rn.f32 %f1, %f17, %f25, %f1;
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9 + 128];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f2, %f14, %f18, %f2; fma.rn.f32 %f2, %f15, %f19, %f2;
    fma.rn.f32 %f2, %f16, %f20, %f2; fma.rn.f32 %f2, %f17, %f21, %f2;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f3, %f14, %f22, %f3; fma.rn.f32 %f3, %f15, %f23, %f3;
    fma.rn.f32 %f3, %f16, %f24, %f3; fma.rn.f32 %f3, %f17, %f25, %f3;
    ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9 + 128];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f4, %f14, %f18, %f4; fma.rn.f32 %f4, %f15, %f19, %f4;
    fma.rn.f32 %f4, %f16, %f20, %f4; fma.rn.f32 %f4, %f17, %f21, %f4;
    ld.global.nc.v4.f32 {%f18, %f19, %f20, %f21}, [%rd9 + 128];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f5, %f14, %f22, %f5; fma.rn.f32 %f5, %f15, %f23, %f5;
    fma.rn.f32 %f5, %f16, %f24, %f5; fma.rn.f32 %f5, %f17, %f25, %f5;
    @%p10 ld.global.nc.v4.f32 {%f22, %f23, %f24, %f25}, [%rd9 + 128];
    fma.rn.f32 %f6, %f14, %f18, %f6; fma.rn.f32 %f6, %f15, %f19, %f6;
    fma.rn.f32 %f6, %f16, %f20, %f6; fma.rn.f32 %f6, %f17, %f21, %f6;
    @!%p10 bra GQ5_NEXT;
    fma.rn.f32 %f7, %f14, %f22, %f7; fma.rn.f32 %f7, %f15, %f23, %f7;
    fma.rn.f32 %f7, %f16, %f24, %f7; fma.rn.f32 %f7, %f17, %f25, %f7;

GQ5_NEXT:
    add.u64 %rd4, %rd4, 176;
    add.u64 %rd5, %rd5, 1024;
    add.u32 %r11, %r11, 1;
    bra GQ5_LOOP;

GQ5_REDUCE:
    shfl.sync.bfly.b32 %f22, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f22;
    shfl.sync.bfly.b32 %f22, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f22;
    shfl.sync.bfly.b32 %f22, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f22;
    shfl.sync.bfly.b32 %f22, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f22;
    shfl.sync.bfly.b32 %f22, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f22;

    mul.wide.u32 %rd10, %r8, %r0;
    cvt.u64.u32 %rd11, %r7;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    mul.wide.u32 %rd12, %r0, 4;

    setp.eq.u32 %p11, %r5, 0;
    @%p11 st.global.f32 [%rd10], %f0;
    @%p2 bra GQ5_EXIT;

    @!%p4 bra GQ5_EXIT;
    shfl.sync.bfly.b32 %f22, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f22;
    shfl.sync.bfly.b32 %f22, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f22;
    shfl.sync.bfly.b32 %f22, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f22;
    shfl.sync.bfly.b32 %f22, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f22;
    shfl.sync.bfly.b32 %f22, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f1;

    @!%p5 bra GQ5_EXIT;
    shfl.sync.bfly.b32 %f22, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f22;
    shfl.sync.bfly.b32 %f22, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f22;
    shfl.sync.bfly.b32 %f22, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f22;
    shfl.sync.bfly.b32 %f22, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f22;
    shfl.sync.bfly.b32 %f22, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f2;

    @!%p6 bra GQ5_EXIT;
    shfl.sync.bfly.b32 %f22, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f22;
    shfl.sync.bfly.b32 %f22, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f22;
    shfl.sync.bfly.b32 %f22, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f22;
    shfl.sync.bfly.b32 %f22, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f22;
    shfl.sync.bfly.b32 %f22, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f3;

    @!%p7 bra GQ5_EXIT;
    shfl.sync.bfly.b32 %f22, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f22;
    shfl.sync.bfly.b32 %f22, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f22;
    shfl.sync.bfly.b32 %f22, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f22;
    shfl.sync.bfly.b32 %f22, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f22;
    shfl.sync.bfly.b32 %f22, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f4;

    @!%p8 bra GQ5_EXIT;
    shfl.sync.bfly.b32 %f22, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f22;
    shfl.sync.bfly.b32 %f22, %f5, 8,  31, 0xffffffff; add.f32 %f5, %f5, %f22;
    shfl.sync.bfly.b32 %f22, %f5, 4,  31, 0xffffffff; add.f32 %f5, %f5, %f22;
    shfl.sync.bfly.b32 %f22, %f5, 2,  31, 0xffffffff; add.f32 %f5, %f5, %f22;
    shfl.sync.bfly.b32 %f22, %f5, 1,  31, 0xffffffff; add.f32 %f5, %f5, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f5;

    @!%p9 bra GQ5_EXIT;
    shfl.sync.bfly.b32 %f22, %f6, 16, 31, 0xffffffff; add.f32 %f6, %f6, %f22;
    shfl.sync.bfly.b32 %f22, %f6, 8,  31, 0xffffffff; add.f32 %f6, %f6, %f22;
    shfl.sync.bfly.b32 %f22, %f6, 4,  31, 0xffffffff; add.f32 %f6, %f6, %f22;
    shfl.sync.bfly.b32 %f22, %f6, 2,  31, 0xffffffff; add.f32 %f6, %f6, %f22;
    shfl.sync.bfly.b32 %f22, %f6, 1,  31, 0xffffffff; add.f32 %f6, %f6, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f6;

    @!%p10 bra GQ5_EXIT;
    shfl.sync.bfly.b32 %f22, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f22;
    shfl.sync.bfly.b32 %f22, %f7, 8,  31, 0xffffffff; add.f32 %f7, %f7, %f22;
    shfl.sync.bfly.b32 %f22, %f7, 4,  31, 0xffffffff; add.f32 %f7, %f7, %f22;
    shfl.sync.bfly.b32 %f22, %f7, 2,  31, 0xffffffff; add.f32 %f7, %f7, %f22;
    shfl.sync.bfly.b32 %f22, %f7, 1,  31, 0xffffffff; add.f32 %f7, %f7, %f22;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f7;
GQ5_EXIT:
    ret;
}

// =============================================================================
// 8. nb_q6k_gemm_f32(w, x, y, rows, k, batch)
//    Vectorized low-register 2-byte-aligned exact-FP32 Q6_K GEMM (B = 1..=8).
//    Lane mapping: n = lane >> 4 (0..1), c = (lane >> 3) & 1 (0..1),
//    g = lane & 7 (0..7) -> 2x u16 ql, 2x u16 qh, 2 scales, 2x v4.f32 x.
//    Bit-identical reduction order to nb_q6k_gemv_f32.
//    Grid: (ceil(rows/4), 1, ceil(batch/8)), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_q6k_gemm_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .reg .pred %p<12>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b32 %rs<4>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<24>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 4, %r4;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra GQ6_EXIT;

    mov.u32 %r8, %ctaid.z;
    shl.b32 %r8, %r8, 3;
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra GQ6_EXIT;
    sub.u32 %r9, %r2, %r8;
    min.u32 %r9, %r9, 8;

    setp.eq.u32 %p2, %r9, 1;
    setp.gt.u32 %p4, %r9, 1;
    setp.gt.u32 %p5, %r9, 2;
    setp.gt.u32 %p6, %r9, 3;
    setp.gt.u32 %p7, %r9, 4;
    setp.gt.u32 %p8, %r9, 5;
    setp.gt.u32 %p9, %r9, 6;
    setp.gt.u32 %p10, %r9, 7;

    shr.u32 %r10, %r1, 8;
    mul.wide.u32 %rd3, %r7, %r10;
    mul.lo.u64 %rd3, %rd3, 210;
    add.u64 %rd4, %rd0, %rd3;

    // n = lane >> 4, c = (lane >> 3) & 1, g = lane & 7, is = g >> 2
    shr.u32 %r12, %r5, 4;           // n (0..1)
    shr.u32 %r13, %r5, 3;
    and.b32 %r13, %r13, 1;          // c (0..1)
    and.b32 %r14, %r5, 7;           // g (0..7)
    shr.u32 %r15, %r14, 2;          // is (0..1)

    // scale offset = 192 + 8*n + is + 2*c (hi scale at +4)
    shl.b32 %r16, %r12, 3;
    add.u32 %r16, %r16, %r15;
    shl.b32 %r17, %r13, 1;          // 2*c (also qh lo shift)
    add.u32 %r16, %r16, %r17;
    add.u32 %r16, %r16, 192;
    cvt.u64.u32 %rd13, %r16;
    add.u32 %r18, %r17, 4;          // 2*c + 4 (qh hi shift)

    // ql offset = 64*n + 32*c + 4*g == lane * 4
    shl.b32 %r19, %r5, 2;
    cvt.u64.u32 %rd14, %r19;
    // qh offset = 128 + 32*n + 4*g
    shl.b32 %r20, %r12, 5;
    shl.b32 %r21, %r14, 2;
    add.u32 %r20, %r20, %r21;
    add.u32 %r20, %r20, 128;
    cvt.u64.u32 %rd15, %r20;

    // x_lo elem = 128*n + 32*c + 4*g (x_hi at +64 elems = +256 bytes)
    shl.b32 %r22, %r12, 7;
    shl.b32 %r23, %r13, 5;
    add.u32 %r22, %r22, %r23;
    add.u32 %r22, %r22, %r21;
    mul.wide.u32 %rd5, %r8, %r1;
    cvt.u64.u32 %rd6, %r22;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd7, %r1, 4;

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;

    mov.u32 %r11, 0;
GQ6_LOOP:
    setp.ge.u32 %p11, %r11, %r10;
    @%p11 bra GQ6_REDUCE;

    ld.global.nc.u16 %h0, [%rd4 + 208];
    cvt.f32.f16 %f8, %h0;           // d
    add.u64 %rd8, %rd4, %rd13;
    ld.global.nc.s8 %rs0, [%rd8];      cvt.rn.f32.s32 %f9,  %rs0; mul.f32 %f9,  %f8, %f9;  // d_lo
    ld.global.nc.s8 %rs1, [%rd8 + 4];  cvt.rn.f32.s32 %f10, %rs1; mul.f32 %f10, %f8, %f10; // d_hi

    add.u64 %rd8, %rd4, %rd14;
    ld.global.nc.u16 %r24, [%rd8];
    ld.global.nc.u16 %r25, [%rd8 + 2];
    shl.b32 %r25, %r25, 16; or.b32 %r24, %r24, %r25; // ql (4 bytes)

    add.u64 %rd8, %rd4, %rd15;
    ld.global.nc.u16 %r26, [%rd8];
    ld.global.nc.u16 %r27, [%rd8 + 2];
    shl.b32 %r27, %r27, 16; or.b32 %r26, %r26, %r27; // qh (4 bytes)

    // Lo 4 weights (q_idx = c) -> %f12..%f15
    shr.u32 %r28, %r26, %r17;
    and.b32 %r29, %r24, 15;           shl.b32 %r30, %r28, 4;  and.b32 %r30, %r30, 48; or.b32 %r29, %r29, %r30; sub.s32 %rs2, %r29, 32; cvt.rn.f32.s32 %f12, %rs2; mul.f32 %f12, %f12, %f9;
    shr.u32 %r29, %r24, 8;  and.b32 %r29, %r29, 15; shr.u32 %r30, %r28, 4;  and.b32 %r30, %r30, 48; or.b32 %r29, %r29, %r30; sub.s32 %rs2, %r29, 32; cvt.rn.f32.s32 %f13, %rs2; mul.f32 %f13, %f13, %f9;
    shr.u32 %r29, %r24, 16; and.b32 %r29, %r29, 15; shr.u32 %r30, %r28, 12; and.b32 %r30, %r30, 48; or.b32 %r29, %r29, %r30; sub.s32 %rs2, %r29, 32; cvt.rn.f32.s32 %f14, %rs2; mul.f32 %f14, %f14, %f9;
    shr.u32 %r29, %r24, 24; and.b32 %r29, %r29, 15; shr.u32 %r30, %r28, 20; and.b32 %r30, %r30, 48; or.b32 %r29, %r29, %r30; sub.s32 %rs2, %r29, 32; cvt.rn.f32.s32 %f15, %rs2; mul.f32 %f15, %f15, %f9;

    @%p9 bra GQ6_LO_78;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd5];
    fma.rn.f32 %f0, %f12, %f16, %f0; fma.rn.f32 %f0, %f13, %f17, %f0;
    fma.rn.f32 %f0, %f14, %f18, %f0; fma.rn.f32 %f0, %f15, %f19, %f0;
    @%p2 bra GQ6_HI_PACK;

    add.u64 %rd9, %rd5, %rd7;
    @!%p4 bra GQ6_HI_PACK;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9];
    fma.rn.f32 %f1, %f12, %f16, %f1; fma.rn.f32 %f1, %f13, %f17, %f1;
    fma.rn.f32 %f1, %f14, %f18, %f1; fma.rn.f32 %f1, %f15, %f19, %f1;
    add.u64 %rd9, %rd9, %rd7;
    @!%p5 bra GQ6_HI_PACK;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9];
    fma.rn.f32 %f2, %f12, %f16, %f2; fma.rn.f32 %f2, %f13, %f17, %f2;
    fma.rn.f32 %f2, %f14, %f18, %f2; fma.rn.f32 %f2, %f15, %f19, %f2;
    add.u64 %rd9, %rd9, %rd7;
    @!%p6 bra GQ6_HI_PACK;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9];
    fma.rn.f32 %f3, %f12, %f16, %f3; fma.rn.f32 %f3, %f13, %f17, %f3;
    fma.rn.f32 %f3, %f14, %f18, %f3; fma.rn.f32 %f3, %f15, %f19, %f3;
    add.u64 %rd9, %rd9, %rd7;
    @!%p7 bra GQ6_HI_PACK;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9];
    fma.rn.f32 %f4, %f12, %f16, %f4; fma.rn.f32 %f4, %f13, %f17, %f4;
    fma.rn.f32 %f4, %f14, %f18, %f4; fma.rn.f32 %f4, %f15, %f19, %f4;
    add.u64 %rd9, %rd9, %rd7;
    @!%p8 bra GQ6_HI_PACK;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9];
    fma.rn.f32 %f5, %f12, %f16, %f5; fma.rn.f32 %f5, %f13, %f17, %f5;
    fma.rn.f32 %f5, %f14, %f18, %f5; fma.rn.f32 %f5, %f15, %f19, %f5;
    bra GQ6_HI_PACK;

GQ6_LO_78:
    add.u64 %rd9, %rd5, %rd7;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd5];
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f0, %f12, %f16, %f0; fma.rn.f32 %f0, %f13, %f17, %f0;
    fma.rn.f32 %f0, %f14, %f18, %f0; fma.rn.f32 %f0, %f15, %f19, %f0;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f1, %f12, %f20, %f1; fma.rn.f32 %f1, %f13, %f21, %f1;
    fma.rn.f32 %f1, %f14, %f22, %f1; fma.rn.f32 %f1, %f15, %f23, %f1;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f2, %f12, %f16, %f2; fma.rn.f32 %f2, %f13, %f17, %f2;
    fma.rn.f32 %f2, %f14, %f18, %f2; fma.rn.f32 %f2, %f15, %f19, %f2;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f3, %f12, %f20, %f3; fma.rn.f32 %f3, %f13, %f21, %f3;
    fma.rn.f32 %f3, %f14, %f22, %f3; fma.rn.f32 %f3, %f15, %f23, %f3;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f4, %f12, %f16, %f4; fma.rn.f32 %f4, %f13, %f17, %f4;
    fma.rn.f32 %f4, %f14, %f18, %f4; fma.rn.f32 %f4, %f15, %f19, %f4;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f5, %f12, %f20, %f5; fma.rn.f32 %f5, %f13, %f21, %f5;
    fma.rn.f32 %f5, %f14, %f22, %f5; fma.rn.f32 %f5, %f15, %f23, %f5;
    @%p10 ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd9];
    fma.rn.f32 %f6, %f12, %f16, %f6; fma.rn.f32 %f6, %f13, %f17, %f6;
    fma.rn.f32 %f6, %f14, %f18, %f6; fma.rn.f32 %f6, %f15, %f19, %f6;
    @!%p10 bra GQ6_HI_PACK;
    fma.rn.f32 %f7, %f12, %f20, %f7; fma.rn.f32 %f7, %f13, %f21, %f7;
    fma.rn.f32 %f7, %f14, %f22, %f7; fma.rn.f32 %f7, %f15, %f23, %f7;

GQ6_HI_PACK:
    // Hi 4 weights (q_idx = c + 2) -> reuse %f12..%f15
    shr.u32 %r28, %r26, %r18;
    shr.u32 %r29, %r24, 4;  and.b32 %r29, %r29, 15; shl.b32 %r30, %r28, 4;  and.b32 %r30, %r30, 48; or.b32 %r29, %r29, %r30; sub.s32 %rs2, %r29, 32; cvt.rn.f32.s32 %f12, %rs2; mul.f32 %f12, %f12, %f10;
    shr.u32 %r29, %r24, 12; and.b32 %r29, %r29, 15; shr.u32 %r30, %r28, 4;  and.b32 %r30, %r30, 48; or.b32 %r29, %r29, %r30; sub.s32 %rs2, %r29, 32; cvt.rn.f32.s32 %f13, %rs2; mul.f32 %f13, %f13, %f10;
    shr.u32 %r29, %r24, 20; and.b32 %r29, %r29, 15; shr.u32 %r30, %r28, 12; and.b32 %r30, %r30, 48; or.b32 %r29, %r29, %r30; sub.s32 %rs2, %r29, 32; cvt.rn.f32.s32 %f14, %rs2; mul.f32 %f14, %f14, %f10;
    shr.u32 %r29, %r24, 28;                         shr.u32 %r30, %r28, 20; and.b32 %r30, %r30, 48; or.b32 %r29, %r29, %r30; sub.s32 %rs2, %r29, 32; cvt.rn.f32.s32 %f15, %rs2; mul.f32 %f15, %f15, %f10;

    @%p9 bra GQ6_HI_78;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd5 + 256];
    fma.rn.f32 %f0, %f12, %f16, %f0; fma.rn.f32 %f0, %f13, %f17, %f0;
    fma.rn.f32 %f0, %f14, %f18, %f0; fma.rn.f32 %f0, %f15, %f19, %f0;
    @%p2 bra GQ6_NEXT;

    add.u64 %rd9, %rd5, %rd7;
    @!%p4 bra GQ6_NEXT;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9 + 256];
    fma.rn.f32 %f1, %f12, %f16, %f1; fma.rn.f32 %f1, %f13, %f17, %f1;
    fma.rn.f32 %f1, %f14, %f18, %f1; fma.rn.f32 %f1, %f15, %f19, %f1;
    add.u64 %rd9, %rd9, %rd7;
    @!%p5 bra GQ6_NEXT;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9 + 256];
    fma.rn.f32 %f2, %f12, %f16, %f2; fma.rn.f32 %f2, %f13, %f17, %f2;
    fma.rn.f32 %f2, %f14, %f18, %f2; fma.rn.f32 %f2, %f15, %f19, %f2;
    add.u64 %rd9, %rd9, %rd7;
    @!%p6 bra GQ6_NEXT;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9 + 256];
    fma.rn.f32 %f3, %f12, %f16, %f3; fma.rn.f32 %f3, %f13, %f17, %f3;
    fma.rn.f32 %f3, %f14, %f18, %f3; fma.rn.f32 %f3, %f15, %f19, %f3;
    add.u64 %rd9, %rd9, %rd7;
    @!%p7 bra GQ6_NEXT;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9 + 256];
    fma.rn.f32 %f4, %f12, %f16, %f4; fma.rn.f32 %f4, %f13, %f17, %f4;
    fma.rn.f32 %f4, %f14, %f18, %f4; fma.rn.f32 %f4, %f15, %f19, %f4;
    add.u64 %rd9, %rd9, %rd7;
    @!%p8 bra GQ6_NEXT;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9 + 256];
    fma.rn.f32 %f5, %f12, %f16, %f5; fma.rn.f32 %f5, %f13, %f17, %f5;
    fma.rn.f32 %f5, %f14, %f18, %f5; fma.rn.f32 %f5, %f15, %f19, %f5;
    bra GQ6_NEXT;

GQ6_HI_78:
    add.u64 %rd9, %rd5, %rd7;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd5 + 256];
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd9 + 256];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f0, %f12, %f16, %f0; fma.rn.f32 %f0, %f13, %f17, %f0;
    fma.rn.f32 %f0, %f14, %f18, %f0; fma.rn.f32 %f0, %f15, %f19, %f0;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9 + 256];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f1, %f12, %f20, %f1; fma.rn.f32 %f1, %f13, %f21, %f1;
    fma.rn.f32 %f1, %f14, %f22, %f1; fma.rn.f32 %f1, %f15, %f23, %f1;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd9 + 256];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f2, %f12, %f16, %f2; fma.rn.f32 %f2, %f13, %f17, %f2;
    fma.rn.f32 %f2, %f14, %f18, %f2; fma.rn.f32 %f2, %f15, %f19, %f2;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9 + 256];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f3, %f12, %f20, %f3; fma.rn.f32 %f3, %f13, %f21, %f3;
    fma.rn.f32 %f3, %f14, %f22, %f3; fma.rn.f32 %f3, %f15, %f23, %f3;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd9 + 256];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f4, %f12, %f16, %f4; fma.rn.f32 %f4, %f13, %f17, %f4;
    fma.rn.f32 %f4, %f14, %f18, %f4; fma.rn.f32 %f4, %f15, %f19, %f4;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd9 + 256];
    add.u64 %rd9, %rd9, %rd7;
    fma.rn.f32 %f5, %f12, %f20, %f5; fma.rn.f32 %f5, %f13, %f21, %f5;
    fma.rn.f32 %f5, %f14, %f22, %f5; fma.rn.f32 %f5, %f15, %f23, %f5;
    @%p10 ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd9 + 256];
    fma.rn.f32 %f6, %f12, %f16, %f6; fma.rn.f32 %f6, %f13, %f17, %f6;
    fma.rn.f32 %f6, %f14, %f18, %f6; fma.rn.f32 %f6, %f15, %f19, %f6;
    @!%p10 bra GQ6_NEXT;
    fma.rn.f32 %f7, %f12, %f20, %f7; fma.rn.f32 %f7, %f13, %f21, %f7;
    fma.rn.f32 %f7, %f14, %f22, %f7; fma.rn.f32 %f7, %f15, %f23, %f7;

GQ6_NEXT:
    add.u64 %rd4, %rd4, 210;
    add.u64 %rd5, %rd5, 1024;
    add.u32 %r11, %r11, 1;
    bra GQ6_LOOP;

GQ6_REDUCE:
    shfl.sync.bfly.b32 %f20, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f20;

    mul.wide.u32 %rd10, %r8, %r0;
    cvt.u64.u32 %rd11, %r7;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    mul.wide.u32 %rd12, %r0, 4;

    setp.eq.u32 %p11, %r5, 0;
    @%p11 st.global.f32 [%rd10], %f0;
    @%p2 bra GQ6_EXIT;

    @!%p4 bra GQ6_EXIT;
    shfl.sync.bfly.b32 %f20, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f20;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f1;

    @!%p5 bra GQ6_EXIT;
    shfl.sync.bfly.b32 %f20, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f20;
    shfl.sync.bfly.b32 %f20, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f20;
    shfl.sync.bfly.b32 %f20, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f20;
    shfl.sync.bfly.b32 %f20, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f20;
    shfl.sync.bfly.b32 %f20, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f20;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f2;

    @!%p6 bra GQ6_EXIT;
    shfl.sync.bfly.b32 %f20, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f20;
    shfl.sync.bfly.b32 %f20, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f20;
    shfl.sync.bfly.b32 %f20, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f20;
    shfl.sync.bfly.b32 %f20, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f20;
    shfl.sync.bfly.b32 %f20, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f20;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f3;

    @!%p7 bra GQ6_EXIT;
    shfl.sync.bfly.b32 %f20, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f20;
    shfl.sync.bfly.b32 %f20, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f20;
    shfl.sync.bfly.b32 %f20, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f20;
    shfl.sync.bfly.b32 %f20, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f20;
    shfl.sync.bfly.b32 %f20, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f20;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f4;

    @!%p8 bra GQ6_EXIT;
    shfl.sync.bfly.b32 %f20, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f20;
    shfl.sync.bfly.b32 %f20, %f5, 8,  31, 0xffffffff; add.f32 %f5, %f5, %f20;
    shfl.sync.bfly.b32 %f20, %f5, 4,  31, 0xffffffff; add.f32 %f5, %f5, %f20;
    shfl.sync.bfly.b32 %f20, %f5, 2,  31, 0xffffffff; add.f32 %f5, %f5, %f20;
    shfl.sync.bfly.b32 %f20, %f5, 1,  31, 0xffffffff; add.f32 %f5, %f5, %f20;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f5;

    @!%p9 bra GQ6_EXIT;
    shfl.sync.bfly.b32 %f20, %f6, 16, 31, 0xffffffff; add.f32 %f6, %f6, %f20;
    shfl.sync.bfly.b32 %f20, %f6, 8,  31, 0xffffffff; add.f32 %f6, %f6, %f20;
    shfl.sync.bfly.b32 %f20, %f6, 4,  31, 0xffffffff; add.f32 %f6, %f6, %f20;
    shfl.sync.bfly.b32 %f20, %f6, 2,  31, 0xffffffff; add.f32 %f6, %f6, %f20;
    shfl.sync.bfly.b32 %f20, %f6, 1,  31, 0xffffffff; add.f32 %f6, %f6, %f20;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f6;

    @!%p10 bra GQ6_EXIT;
    shfl.sync.bfly.b32 %f20, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f20;
    shfl.sync.bfly.b32 %f20, %f7, 8,  31, 0xffffffff; add.f32 %f7, %f7, %f20;
    shfl.sync.bfly.b32 %f20, %f7, 4,  31, 0xffffffff; add.f32 %f7, %f7, %f20;
    shfl.sync.bfly.b32 %f20, %f7, 2,  31, 0xffffffff; add.f32 %f7, %f7, %f20;
    shfl.sync.bfly.b32 %f20, %f7, 1,  31, 0xffffffff; add.f32 %f7, %f7, %f20;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f7;
GQ6_EXIT:
    ret;
}

// =============================================================================
// 9. nb_q8_0_gemm_f32(w, x, y, rows, k, batch)
//    Vectorized 4-blocks/warp exact-FP32 Q8_0 GEMM (B = 1..=8 slices).
//    Bit-identical reduction order to nb_q8_0_gemv_f32.
//    Grid: (ceil(rows/4), 1, ceil(batch/8)), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_q8_0_gemm_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .reg .pred %p<12>;
    .reg .b16 %h<2>;
    .reg .b32 %r<22>;
    .reg .b32 %rs<2>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 4, %r4;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra GQ8_EXIT;

    mov.u32 %r8, %ctaid.z;
    shl.b32 %r8, %r8, 3;
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra GQ8_EXIT;
    sub.u32 %r9, %r2, %r8;
    min.u32 %r9, %r9, 8;

    setp.eq.u32 %p2, %r9, 1;
    setp.gt.u32 %p4, %r9, 1;
    setp.gt.u32 %p5, %r9, 2;
    setp.gt.u32 %p6, %r9, 3;
    setp.gt.u32 %p7, %r9, 4;
    setp.gt.u32 %p8, %r9, 5;
    setp.gt.u32 %p9, %r9, 6;
    setp.gt.u32 %p10, %r9, 7;

    shr.u32 %r10, %r1, 5;           // nb = k / 32
    shr.u32 %r11, %r5, 3;           // blk = sub in 0..3
    and.b32 %r12, %r5, 7;           // g = 0..7
    shl.b32 %r13, %r12, 2;          // 4*g
    add.u32 %r14, %r13, 2;          // qs offset in block
    cvt.u64.u32 %rd13, %r14;

    mul.wide.u32 %rd3, %r7, %r10;
    cvt.u64.u32 %rd6, %r11;
    add.u64 %rd3, %rd3, %rd6;
    mul.lo.u64 %rd3, %rd3, 34;
    add.u64 %rd4, %rd0, %rd3;       // blk_ptr for initial sub

    shl.b32 %r15, %r11, 5;
    add.u32 %r15, %r15, %r13;       // sub*32 + 4*g
    mul.wide.u32 %rd5, %r8, %r1;
    cvt.u64.u32 %rd6, %r15;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd7, %r1, 4;

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;

GQ8_LOOP:
    setp.ge.u32 %p11, %r11, %r10;
    @%p11 bra GQ8_REDUCE;

    ld.global.nc.u16 %h0, [%rd4];
    cvt.f32.f16 %f8, %h0;
    add.u64 %rd8, %rd4, %rd13;
    ld.global.nc.u16 %r16, [%rd8];
    ld.global.nc.u16 %r17, [%rd8 + 2];

    shl.b32 %r18, %r16, 24; shr.s32 %rs0, %r18, 24; cvt.rn.f32.s32 %f9,  %rs0; mul.f32 %f9,  %f8, %f9;
    shl.b32 %r18, %r16, 16; shr.s32 %rs0, %r18, 24; cvt.rn.f32.s32 %f10, %rs0; mul.f32 %f10, %f8, %f10;
    shl.b32 %r18, %r17, 24; shr.s32 %rs0, %r18, 24; cvt.rn.f32.s32 %f11, %rs0; mul.f32 %f11, %f8, %f11;
    shl.b32 %r18, %r17, 16; shr.s32 %rs0, %r18, 24; cvt.rn.f32.s32 %f12, %rs0; mul.f32 %f12, %f8, %f12;

    ld.global.nc.v4.f32 {%f13, %f14, %f15, %f16}, [%rd5];
    fma.rn.f32 %f0, %f9,  %f13, %f0; fma.rn.f32 %f0, %f10, %f14, %f0;
    fma.rn.f32 %f0, %f11, %f15, %f0; fma.rn.f32 %f0, %f12, %f16, %f0;
    @%p2 bra GQ8_NEXT;

    add.u64 %rd9, %rd5, %rd7;
    @!%p4 bra GQ8_NEXT;
    ld.global.nc.v4.f32 {%f13, %f14, %f15, %f16}, [%rd9];
    fma.rn.f32 %f1, %f9,  %f13, %f1; fma.rn.f32 %f1, %f10, %f14, %f1;
    fma.rn.f32 %f1, %f11, %f15, %f1; fma.rn.f32 %f1, %f12, %f16, %f1;
    add.u64 %rd9, %rd9, %rd7;
    @!%p5 bra GQ8_NEXT;
    ld.global.nc.v4.f32 {%f13, %f14, %f15, %f16}, [%rd9];
    fma.rn.f32 %f2, %f9,  %f13, %f2; fma.rn.f32 %f2, %f10, %f14, %f2;
    fma.rn.f32 %f2, %f11, %f15, %f2; fma.rn.f32 %f2, %f12, %f16, %f2;
    add.u64 %rd9, %rd9, %rd7;
    @!%p6 bra GQ8_NEXT;
    ld.global.nc.v4.f32 {%f13, %f14, %f15, %f16}, [%rd9];
    fma.rn.f32 %f3, %f9,  %f13, %f3; fma.rn.f32 %f3, %f10, %f14, %f3;
    fma.rn.f32 %f3, %f11, %f15, %f3; fma.rn.f32 %f3, %f12, %f16, %f3;
    add.u64 %rd9, %rd9, %rd7;
    @!%p7 bra GQ8_NEXT;
    ld.global.nc.v4.f32 {%f13, %f14, %f15, %f16}, [%rd9];
    fma.rn.f32 %f4, %f9,  %f13, %f4; fma.rn.f32 %f4, %f10, %f14, %f4;
    fma.rn.f32 %f4, %f11, %f15, %f4; fma.rn.f32 %f4, %f12, %f16, %f4;
    add.u64 %rd9, %rd9, %rd7;
    @!%p8 bra GQ8_NEXT;
    ld.global.nc.v4.f32 {%f13, %f14, %f15, %f16}, [%rd9];
    fma.rn.f32 %f5, %f9,  %f13, %f5; fma.rn.f32 %f5, %f10, %f14, %f5;
    fma.rn.f32 %f5, %f11, %f15, %f5; fma.rn.f32 %f5, %f12, %f16, %f5;
    add.u64 %rd9, %rd9, %rd7;
    @!%p9 bra GQ8_NEXT;
    ld.global.nc.v4.f32 {%f13, %f14, %f15, %f16}, [%rd9];
    fma.rn.f32 %f6, %f9,  %f13, %f6; fma.rn.f32 %f6, %f10, %f14, %f6;
    fma.rn.f32 %f6, %f11, %f15, %f6; fma.rn.f32 %f6, %f12, %f16, %f6;
    add.u64 %rd9, %rd9, %rd7;
    @!%p10 bra GQ8_NEXT;
    ld.global.nc.v4.f32 {%f13, %f14, %f15, %f16}, [%rd9];
    fma.rn.f32 %f7, %f9,  %f13, %f7; fma.rn.f32 %f7, %f10, %f14, %f7;
    fma.rn.f32 %f7, %f11, %f15, %f7; fma.rn.f32 %f7, %f12, %f16, %f7;

GQ8_NEXT:
    add.u64 %rd4, %rd4, 136;        // 4 * 34 B
    add.u64 %rd5, %rd5, 512;        // 4 * 32 * 4 B
    add.u32 %r11, %r11, 4;
    bra GQ8_LOOP;

GQ8_REDUCE:
    shfl.sync.bfly.b32 %f17, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f17;
    shfl.sync.bfly.b32 %f17, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f17;
    shfl.sync.bfly.b32 %f17, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f17;
    shfl.sync.bfly.b32 %f17, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f17;
    shfl.sync.bfly.b32 %f17, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f17;

    mul.wide.u32 %rd10, %r8, %r0;
    cvt.u64.u32 %rd11, %r7;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    mul.wide.u32 %rd12, %r0, 4;

    setp.eq.u32 %p11, %r5, 0;
    @%p11 st.global.f32 [%rd10], %f0;
    @%p2 bra GQ8_EXIT;

    @!%p4 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f17, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.bfly.b32 %f17, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.bfly.b32 %f17, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.bfly.b32 %f17, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    shfl.sync.bfly.b32 %f17, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f17;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f1;

    @!%p5 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f17, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f17;
    shfl.sync.bfly.b32 %f17, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f17;
    shfl.sync.bfly.b32 %f17, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f17;
    shfl.sync.bfly.b32 %f17, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f17;
    shfl.sync.bfly.b32 %f17, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f17;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f2;

    @!%p6 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f17, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f17;
    shfl.sync.bfly.b32 %f17, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f17;
    shfl.sync.bfly.b32 %f17, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f17;
    shfl.sync.bfly.b32 %f17, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f17;
    shfl.sync.bfly.b32 %f17, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f17;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f3;

    @!%p7 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f17, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f17;
    shfl.sync.bfly.b32 %f17, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f17;
    shfl.sync.bfly.b32 %f17, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f17;
    shfl.sync.bfly.b32 %f17, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f17;
    shfl.sync.bfly.b32 %f17, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f17;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f4;

    @!%p8 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f17, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f17;
    shfl.sync.bfly.b32 %f17, %f5, 8,  31, 0xffffffff; add.f32 %f5, %f5, %f17;
    shfl.sync.bfly.b32 %f17, %f5, 4,  31, 0xffffffff; add.f32 %f5, %f5, %f17;
    shfl.sync.bfly.b32 %f17, %f5, 2,  31, 0xffffffff; add.f32 %f5, %f5, %f17;
    shfl.sync.bfly.b32 %f17, %f5, 1,  31, 0xffffffff; add.f32 %f5, %f5, %f17;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f5;

    @!%p9 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f17, %f6, 16, 31, 0xffffffff; add.f32 %f6, %f6, %f17;
    shfl.sync.bfly.b32 %f17, %f6, 8,  31, 0xffffffff; add.f32 %f6, %f6, %f17;
    shfl.sync.bfly.b32 %f17, %f6, 4,  31, 0xffffffff; add.f32 %f6, %f6, %f17;
    shfl.sync.bfly.b32 %f17, %f6, 2,  31, 0xffffffff; add.f32 %f6, %f6, %f17;
    shfl.sync.bfly.b32 %f17, %f6, 1,  31, 0xffffffff; add.f32 %f6, %f6, %f17;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f6;

    @!%p10 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f17, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f17;
    shfl.sync.bfly.b32 %f17, %f7, 8,  31, 0xffffffff; add.f32 %f7, %f7, %f17;
    shfl.sync.bfly.b32 %f17, %f7, 4,  31, 0xffffffff; add.f32 %f7, %f7, %f17;
    shfl.sync.bfly.b32 %f17, %f7, 2,  31, 0xffffffff; add.f32 %f7, %f7, %f17;
    shfl.sync.bfly.b32 %f17, %f7, 1,  31, 0xffffffff; add.f32 %f7, %f7, %f17;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f7;
GQ8_EXIT:
    ret;
}

// =============================================================================
// 10. nb_f16_gemm_f32 & nb_bf16_gemm_f32(w, x, y, rows, k, batch)
//     Grid: (ceil(rows/4), 1, ceil(batch/8)), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_f16_gemm_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .reg .pred %p<12>;
    .reg .b16 %h<2>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 4, %r4;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra GF16_EXIT;

    mov.u32 %r8, %ctaid.z;
    shl.b32 %r8, %r8, 3;
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra GF16_EXIT;
    sub.u32 %r9, %r2, %r8;
    min.u32 %r9, %r9, 8;

    setp.eq.u32 %p2, %r9, 1;
    setp.gt.u32 %p4, %r9, 1;
    setp.gt.u32 %p5, %r9, 2;
    setp.gt.u32 %p6, %r9, 3;
    setp.gt.u32 %p7, %r9, 4;
    setp.gt.u32 %p8, %r9, 5;
    setp.gt.u32 %p9, %r9, 6;
    setp.gt.u32 %p10, %r9, 7;

    mul.wide.u32 %rd3, %r7, %r1;
    cvt.u64.u32 %rd6, %r5;
    add.u64 %rd3, %rd3, %rd6;
    shl.b64 %rd3, %rd3, 1;
    add.u64 %rd4, %rd0, %rd3;

    mul.wide.u32 %rd5, %r8, %r1;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd7, %r1, 4;

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;

    mov.u32 %r11, %r5;
GF16_LOOP:
    setp.ge.u32 %p11, %r11, %r1;
    @%p11 bra GF16_REDUCE;

    ld.global.nc.u16 %h0, [%rd4];
    cvt.f32.f16 %f9, %h0;
    ld.global.nc.f32 %f10, [%rd5];
    fma.rn.f32 %f0, %f9, %f10, %f0;
    @%p2 bra GF16_NEXT;

    add.u64 %rd9, %rd5, %rd7;
    @!%p4 bra GF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f1, %f9, %f10, %f1;
    add.u64 %rd9, %rd9, %rd7;
    @!%p5 bra GF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f2, %f9, %f10, %f2;
    add.u64 %rd9, %rd9, %rd7;
    @!%p6 bra GF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f3, %f9, %f10, %f3;
    add.u64 %rd9, %rd9, %rd7;
    @!%p7 bra GF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f4, %f9, %f10, %f4;
    add.u64 %rd9, %rd9, %rd7;
    @!%p8 bra GF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f5, %f9, %f10, %f5;
    add.u64 %rd9, %rd9, %rd7;
    @!%p9 bra GF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f6, %f9, %f10, %f6;
    add.u64 %rd9, %rd9, %rd7;
    @!%p10 bra GF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f7, %f9, %f10, %f7;

GF16_NEXT:
    add.u64 %rd4, %rd4, 64;
    add.u64 %rd5, %rd5, 128;
    add.u32 %r11, %r11, 32;
    bra GF16_LOOP;

GF16_REDUCE:
    shfl.sync.bfly.b32 %f11, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f11;
    mul.wide.u32 %rd10, %r8, %r0;
    cvt.u64.u32 %rd11, %r7;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    mul.wide.u32 %rd12, %r0, 4;
    setp.eq.u32 %p11, %r5, 0;
    @%p11 st.global.f32 [%rd10], %f0;
    @%p2 bra GF16_EXIT;
    @!%p4 bra GF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f1;
    @!%p5 bra GF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f2;
    @!%p6 bra GF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f3;
    @!%p7 bra GF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f11;
    shfl.sync.bfly.b32 %f11, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f11;
    shfl.sync.bfly.b32 %f11, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f11;
    shfl.sync.bfly.b32 %f11, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f11;
    shfl.sync.bfly.b32 %f11, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f4;
    @!%p8 bra GF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f11;
    shfl.sync.bfly.b32 %f11, %f5, 8,  31, 0xffffffff; add.f32 %f5, %f5, %f11;
    shfl.sync.bfly.b32 %f11, %f5, 4,  31, 0xffffffff; add.f32 %f5, %f5, %f11;
    shfl.sync.bfly.b32 %f11, %f5, 2,  31, 0xffffffff; add.f32 %f5, %f5, %f11;
    shfl.sync.bfly.b32 %f11, %f5, 1,  31, 0xffffffff; add.f32 %f5, %f5, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f5;
    @!%p9 bra GF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f6, 16, 31, 0xffffffff; add.f32 %f6, %f6, %f11;
    shfl.sync.bfly.b32 %f11, %f6, 8,  31, 0xffffffff; add.f32 %f6, %f6, %f11;
    shfl.sync.bfly.b32 %f11, %f6, 4,  31, 0xffffffff; add.f32 %f6, %f6, %f11;
    shfl.sync.bfly.b32 %f11, %f6, 2,  31, 0xffffffff; add.f32 %f6, %f6, %f11;
    shfl.sync.bfly.b32 %f11, %f6, 1,  31, 0xffffffff; add.f32 %f6, %f6, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f6;
    @!%p10 bra GF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f11;
    shfl.sync.bfly.b32 %f11, %f7, 8,  31, 0xffffffff; add.f32 %f7, %f7, %f11;
    shfl.sync.bfly.b32 %f11, %f7, 4,  31, 0xffffffff; add.f32 %f7, %f7, %f11;
    shfl.sync.bfly.b32 %f11, %f7, 2,  31, 0xffffffff; add.f32 %f7, %f7, %f11;
    shfl.sync.bfly.b32 %f11, %f7, 1,  31, 0xffffffff; add.f32 %f7, %f7, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f7;
GF16_EXIT:
    ret;
}

.visible .entry nb_bf16_gemm_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .reg .pred %p<12>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 4, %r4;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra GBF16_EXIT;

    mov.u32 %r8, %ctaid.z;
    shl.b32 %r8, %r8, 3;
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra GBF16_EXIT;
    sub.u32 %r9, %r2, %r8;
    min.u32 %r9, %r9, 8;

    setp.eq.u32 %p2, %r9, 1;
    setp.gt.u32 %p4, %r9, 1;
    setp.gt.u32 %p5, %r9, 2;
    setp.gt.u32 %p6, %r9, 3;
    setp.gt.u32 %p7, %r9, 4;
    setp.gt.u32 %p8, %r9, 5;
    setp.gt.u32 %p9, %r9, 6;
    setp.gt.u32 %p10, %r9, 7;

    mul.wide.u32 %rd3, %r7, %r1;
    cvt.u64.u32 %rd6, %r5;
    add.u64 %rd3, %rd3, %rd6;
    shl.b64 %rd3, %rd3, 1;
    add.u64 %rd4, %rd0, %rd3;

    mul.wide.u32 %rd5, %r8, %r1;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd7, %r1, 4;

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;

    mov.u32 %r11, %r5;
GBF16_LOOP:
    setp.ge.u32 %p11, %r11, %r1;
    @%p11 bra GBF16_REDUCE;

    ld.global.nc.u16 %r12, [%rd4];
    shl.b32 %r12, %r12, 16;
    mov.b32 %f9, %r12;
    ld.global.nc.f32 %f10, [%rd5];
    fma.rn.f32 %f0, %f9, %f10, %f0;
    @%p2 bra GBF16_NEXT;

    add.u64 %rd9, %rd5, %rd7;
    @!%p4 bra GBF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f1, %f9, %f10, %f1;
    add.u64 %rd9, %rd9, %rd7;
    @!%p5 bra GBF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f2, %f9, %f10, %f2;
    add.u64 %rd9, %rd9, %rd7;
    @!%p6 bra GBF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f3, %f9, %f10, %f3;
    add.u64 %rd9, %rd9, %rd7;
    @!%p7 bra GBF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f4, %f9, %f10, %f4;
    add.u64 %rd9, %rd9, %rd7;
    @!%p8 bra GBF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f5, %f9, %f10, %f5;
    add.u64 %rd9, %rd9, %rd7;
    @!%p9 bra GBF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f6, %f9, %f10, %f6;
    add.u64 %rd9, %rd9, %rd7;
    @!%p10 bra GBF16_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f7, %f9, %f10, %f7;

GBF16_NEXT:
    add.u64 %rd4, %rd4, 64;
    add.u64 %rd5, %rd5, 128;
    add.u32 %r11, %r11, 32;
    bra GBF16_LOOP;

GBF16_REDUCE:
    shfl.sync.bfly.b32 %f11, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f11;
    mul.wide.u32 %rd10, %r8, %r0;
    cvt.u64.u32 %rd11, %r7;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    mul.wide.u32 %rd12, %r0, 4;
    setp.eq.u32 %p11, %r5, 0;
    @%p11 st.global.f32 [%rd10], %f0;
    @%p2 bra GBF16_EXIT;
    @!%p4 bra GBF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f1;
    @!%p5 bra GBF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f2;
    @!%p6 bra GBF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f3;
    @!%p7 bra GBF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f11;
    shfl.sync.bfly.b32 %f11, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f11;
    shfl.sync.bfly.b32 %f11, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f11;
    shfl.sync.bfly.b32 %f11, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f11;
    shfl.sync.bfly.b32 %f11, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f4;
    @!%p8 bra GBF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f11;
    shfl.sync.bfly.b32 %f11, %f5, 8,  31, 0xffffffff; add.f32 %f5, %f5, %f11;
    shfl.sync.bfly.b32 %f11, %f5, 4,  31, 0xffffffff; add.f32 %f5, %f5, %f11;
    shfl.sync.bfly.b32 %f11, %f5, 2,  31, 0xffffffff; add.f32 %f5, %f5, %f11;
    shfl.sync.bfly.b32 %f11, %f5, 1,  31, 0xffffffff; add.f32 %f5, %f5, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f5;
    @!%p9 bra GBF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f6, 16, 31, 0xffffffff; add.f32 %f6, %f6, %f11;
    shfl.sync.bfly.b32 %f11, %f6, 8,  31, 0xffffffff; add.f32 %f6, %f6, %f11;
    shfl.sync.bfly.b32 %f11, %f6, 4,  31, 0xffffffff; add.f32 %f6, %f6, %f11;
    shfl.sync.bfly.b32 %f11, %f6, 2,  31, 0xffffffff; add.f32 %f6, %f6, %f11;
    shfl.sync.bfly.b32 %f11, %f6, 1,  31, 0xffffffff; add.f32 %f6, %f6, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f6;
    @!%p10 bra GBF16_EXIT;
    shfl.sync.bfly.b32 %f11, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f11;
    shfl.sync.bfly.b32 %f11, %f7, 8,  31, 0xffffffff; add.f32 %f7, %f7, %f11;
    shfl.sync.bfly.b32 %f11, %f7, 4,  31, 0xffffffff; add.f32 %f7, %f7, %f11;
    shfl.sync.bfly.b32 %f11, %f7, 2,  31, 0xffffffff; add.f32 %f7, %f7, %f11;
    shfl.sync.bfly.b32 %f11, %f7, 1,  31, 0xffffffff; add.f32 %f7, %f7, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f7;
GBF16_EXIT:
    ret;
}

// =============================================================================
// 11. nb_q4k_gemv_f32(w, x, y, rows, k)
//     Ultra-lean B=1 Q4_K GEMV (<= 28 regs/thread -> 100% occupancy).
//     Bit-identical lane mapping & FP32 FMA order to nb_q4k_gemm_f32.
//     Grid: (ceil(rows/4), 1, 1), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_q4k_gemv_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r6, %r5, 4, %r3;
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra VQ4_EXIT;

    shr.u32 %r7, %r1, 8;            // nb = k / 256
    mul.wide.u32 %rd3, %r6, %r7;
    mul.lo.u64 %rd3, %rd3, 144;
    add.u64 %rd4, %rd0, %rd3;

    shr.u32 %r8, %r4, 3;            // j
    and.b32 %r9, %r4, 7;            // g
    setp.lt.u32 %p1, %r8, 2;
    and.b32 %r10, %r8, 1;
    shl.b32 %r10, %r10, 4;          // sh_lo
    add.u32 %r11, %r10, 8;          // sh_hi
    shl.b32 %r12, %r4, 2;
    add.u32 %r12, %r12, 16;
    cvt.u64.u32 %rd5, %r12;         // qs offset

    shl.b32 %r13, %r8, 6;
    shl.b32 %r14, %r9, 2;
    add.u32 %r13, %r13, %r14;
    mul.wide.u32 %rd6, %r13, 4;
    add.u64 %rd6, %rd1, %rd6;       // x_ptr

    mov.f32 %f0, 0f00000000;
    mov.u32 %r15, 0;
VQ4_LOOP:
    setp.ge.u32 %p2, %r15, %r7;
    @%p2 bra VQ4_REDUCE;

    ld.global.nc.u16 %h0, [%rd4];
    ld.global.nc.u16 %h1, [%rd4 + 2];
    cvt.f32.f16 %f1, %h0;
    cvt.f32.f16 %f2, %h1;
    ld.global.nc.u32 %r16, [%rd4 + 4];
    ld.global.nc.u32 %r17, [%rd4 + 8];
    ld.global.nc.u32 %r18, [%rd4 + 12];

    @%p1 bra VQ4_SC_LO;
    shr.u32 %r19, %r18, %r10; and.b32 %r19, %r19, 15;
    add.u32 %r23, %r10, 6; shr.u32 %r24, %r16, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r19, %r19, %r24;
    add.u32 %r23, %r10, 4; shr.u32 %r20, %r18, %r23; and.b32 %r20, %r20, 15;
    add.u32 %r23, %r10, 6; shr.u32 %r24, %r17, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r20, %r20, %r24;
    shr.u32 %r21, %r18, %r11; and.b32 %r21, %r21, 15;
    add.u32 %r23, %r11, 6; shr.u32 %r24, %r16, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r21, %r21, %r24;
    add.u32 %r23, %r11, 4; shr.u32 %r22, %r18, %r23; and.b32 %r22, %r22, 15;
    add.u32 %r23, %r11, 6; shr.u32 %r24, %r17, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r22, %r22, %r24;
    bra VQ4_SC_DONE;
VQ4_SC_LO:
    shr.u32 %r19, %r16, %r10; and.b32 %r19, %r19, 63;
    shr.u32 %r20, %r17, %r10; and.b32 %r20, %r20, 63;
    shr.u32 %r21, %r16, %r11; and.b32 %r21, %r21, 63;
    shr.u32 %r22, %r17, %r11; and.b32 %r22, %r22, 63;
VQ4_SC_DONE:
    cvt.rn.f32.u32 %f3, %r19; mul.f32 %f3, %f1, %f3;
    cvt.rn.f32.u32 %f4, %r20; mul.f32 %f4, %f2, %f4; neg.f32 %f4, %f4;
    cvt.rn.f32.u32 %f5, %r21; mul.f32 %f5, %f1, %f5;
    cvt.rn.f32.u32 %f6, %r22; mul.f32 %f6, %f2, %f6; neg.f32 %f6, %f6;

    add.u64 %rd7, %rd4, %rd5;
    ld.global.nc.u32 %r25, [%rd7];
    ld.global.nc.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd6];
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd6 + 128];

    and.b32 %r26, %r25, 15;           cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f3, %f7, %f4; fma.rn.f32 %f0, %f7, %f8,  %f0;
    shr.u32 %r26, %r25, 8;  and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f3, %f7, %f4; fma.rn.f32 %f0, %f7, %f9,  %f0;
    shr.u32 %r26, %r25, 16; and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f3, %f7, %f4; fma.rn.f32 %f0, %f7, %f10, %f0;
    shr.u32 %r26, %r25, 24; and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f3, %f7, %f4; fma.rn.f32 %f0, %f7, %f11, %f0;

    shr.u32 %r26, %r25, 4;  and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f5, %f7, %f6; fma.rn.f32 %f0, %f7, %f12, %f0;
    shr.u32 %r26, %r25, 12; and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f5, %f7, %f6; fma.rn.f32 %f0, %f7, %f13, %f0;
    shr.u32 %r26, %r25, 20; and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f5, %f7, %f6; fma.rn.f32 %f0, %f7, %f14, %f0;
    shr.u32 %r26, %r25, 28;                         cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f5, %f7, %f6; fma.rn.f32 %f0, %f7, %f15, %f0;

    add.u64 %rd4, %rd4, 144;
    add.u64 %rd6, %rd6, 1024;
    add.u32 %r15, %r15, 1;
    bra VQ4_LOOP;

VQ4_REDUCE:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra VQ4_EXIT;
    mul.wide.u32 %rd8, %r6, 4;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
VQ4_EXIT:
    ret;
}

// =============================================================================
// 12. nb_q5k_gemv_f32(w, x, y, rows, k)
//     Ultra-lean B=1 Q5_K GEMV. Bit-identical to nb_q5k_gemm_f32.
//     Grid: (ceil(rows/4), 1, 1), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_q5k_gemv_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r6, %r5, 4, %r3;
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra VQ5_EXIT;

    shr.u32 %r7, %r1, 8;
    mul.wide.u32 %rd3, %r6, %r7;
    mul.lo.u64 %rd3, %rd3, 176;
    add.u64 %rd4, %rd0, %rd3;

    shr.u32 %r8, %r4, 3;            // j
    and.b32 %r9, %r4, 7;            // g
    setp.lt.u32 %p1, %r8, 2;
    and.b32 %r10, %r8, 1;
    shl.b32 %r10, %r10, 4;          // sh_lo
    add.u32 %r11, %r10, 8;          // sh_hi
    shl.b32 %r27, %r8, 1;           // 2*j
    add.u32 %r28, %r27, 1;          // 2*j+1

    shl.b32 %r14, %r9, 2;           // 4*g
    add.u32 %r12, %r14, 16;
    cvt.u64.u32 %rd9, %r12;         // qh offset
    shl.b32 %r12, %r4, 2;
    add.u32 %r12, %r12, 48;
    cvt.u64.u32 %rd5, %r12;         // qs offset

    shl.b32 %r13, %r8, 6;
    add.u32 %r13, %r13, %r14;
    mul.wide.u32 %rd6, %r13, 4;
    add.u64 %rd6, %rd1, %rd6;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r15, 0;
VQ5_LOOP:
    setp.ge.u32 %p2, %r15, %r7;
    @%p2 bra VQ5_REDUCE;

    ld.global.nc.u16 %h0, [%rd4];
    ld.global.nc.u16 %h1, [%rd4 + 2];
    cvt.f32.f16 %f1, %h0;
    cvt.f32.f16 %f2, %h1;
    ld.global.nc.u32 %r16, [%rd4 + 4];
    ld.global.nc.u32 %r17, [%rd4 + 8];
    ld.global.nc.u32 %r18, [%rd4 + 12];

    @%p1 bra VQ5_SC_LO;
    shr.u32 %r19, %r18, %r10; and.b32 %r19, %r19, 15;
    add.u32 %r23, %r10, 6; shr.u32 %r24, %r16, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r19, %r19, %r24;
    add.u32 %r23, %r10, 4; shr.u32 %r20, %r18, %r23; and.b32 %r20, %r20, 15;
    add.u32 %r23, %r10, 6; shr.u32 %r24, %r17, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r20, %r20, %r24;
    shr.u32 %r21, %r18, %r11; and.b32 %r21, %r21, 15;
    add.u32 %r23, %r11, 6; shr.u32 %r24, %r16, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r21, %r21, %r24;
    add.u32 %r23, %r11, 4; shr.u32 %r22, %r18, %r23; and.b32 %r22, %r22, 15;
    add.u32 %r23, %r11, 6; shr.u32 %r24, %r17, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r22, %r22, %r24;
    bra VQ5_SC_DONE;
VQ5_SC_LO:
    shr.u32 %r19, %r16, %r10; and.b32 %r19, %r19, 63;
    shr.u32 %r20, %r17, %r10; and.b32 %r20, %r20, 63;
    shr.u32 %r21, %r16, %r11; and.b32 %r21, %r21, 63;
    shr.u32 %r22, %r17, %r11; and.b32 %r22, %r22, 63;
VQ5_SC_DONE:
    cvt.rn.f32.u32 %f3, %r19; mul.f32 %f3, %f1, %f3;
    cvt.rn.f32.u32 %f4, %r20; mul.f32 %f4, %f2, %f4; neg.f32 %f4, %f4;
    cvt.rn.f32.u32 %f5, %r21; mul.f32 %f5, %f1, %f5;
    cvt.rn.f32.u32 %f6, %r22; mul.f32 %f6, %f2, %f6; neg.f32 %f6, %f6;

    add.u64 %rd7, %rd4, %rd9; ld.global.nc.u32 %r29, [%rd7];
    add.u64 %rd7, %rd4, %rd5; ld.global.nc.u32 %r25, [%rd7];
    ld.global.nc.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd6];
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd6 + 128];

    shr.u32 %r30, %r29, %r27;
    and.b32 %r26, %r25, 15;           shl.b32 %r31, %r30, 4;  and.b32 %r31, %r31, 16; add.u32 %r26, %r26, %r31; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f3, %f7, %f4; fma.rn.f32 %f0, %f7, %f8,  %f0;
    shr.u32 %r26, %r25, 8;  and.b32 %r26, %r26, 15; shr.u32 %r31, %r30, 4;  and.b32 %r31, %r31, 16; add.u32 %r26, %r26, %r31; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f3, %f7, %f4; fma.rn.f32 %f0, %f7, %f9,  %f0;
    shr.u32 %r26, %r25, 16; and.b32 %r26, %r26, 15; shr.u32 %r31, %r30, 12; and.b32 %r31, %r31, 16; add.u32 %r26, %r26, %r31; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f3, %f7, %f4; fma.rn.f32 %f0, %f7, %f10, %f0;
    shr.u32 %r26, %r25, 24; and.b32 %r26, %r26, 15; shr.u32 %r31, %r30, 20; and.b32 %r31, %r31, 16; add.u32 %r26, %r26, %r31; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f3, %f7, %f4; fma.rn.f32 %f0, %f7, %f11, %f0;

    shr.u32 %r30, %r29, %r28;
    shr.u32 %r26, %r25, 4;  and.b32 %r26, %r26, 15; shl.b32 %r31, %r30, 4;  and.b32 %r31, %r31, 16; add.u32 %r26, %r26, %r31; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f5, %f7, %f6; fma.rn.f32 %f0, %f7, %f12, %f0;
    shr.u32 %r26, %r25, 12; and.b32 %r26, %r26, 15; shr.u32 %r31, %r30, 4;  and.b32 %r31, %r31, 16; add.u32 %r26, %r26, %r31; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f5, %f7, %f6; fma.rn.f32 %f0, %f7, %f13, %f0;
    shr.u32 %r26, %r25, 20; and.b32 %r26, %r26, 15; shr.u32 %r31, %r30, 12; and.b32 %r31, %r31, 16; add.u32 %r26, %r26, %r31; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f5, %f7, %f6; fma.rn.f32 %f0, %f7, %f14, %f0;
    shr.u32 %r26, %r25, 28;                         shr.u32 %r31, %r30, 20; and.b32 %r31, %r31, 16; add.u32 %r26, %r26, %r31; cvt.rn.f32.u32 %f7, %r26; fma.rn.f32 %f7, %f5, %f7, %f6; fma.rn.f32 %f0, %f7, %f15, %f0;

    add.u64 %rd4, %rd4, 176;
    add.u64 %rd6, %rd6, 1024;
    add.u32 %r15, %r15, 1;
    bra VQ5_LOOP;

VQ5_REDUCE:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra VQ5_EXIT;
    mul.wide.u32 %rd8, %r6, 4;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
VQ5_EXIT:
    ret;
}

// =============================================================================
// 13. nb_q6k_gemv_f32(w, x, y, rows, k)
//     Ultra-lean 2-byte-aligned B=1 Q6_K GEMV. Bit-identical to nb_q6k_gemm_f32.
//     Grid: (ceil(rows/4), 1, 1), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_q6k_gemv_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<28>;
    .reg .b32 %rs<4>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r6, %r5, 4, %r3;
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra VQ6_EXIT;

    shr.u32 %r7, %r1, 8;
    mul.wide.u32 %rd3, %r6, %r7;
    mul.lo.u64 %rd3, %rd3, 210;
    add.u64 %rd4, %rd0, %rd3;

    shr.u32 %r8, %r4, 4;            // n
    shr.u32 %r9, %r4, 3; and.b32 %r9, %r9, 1; // c
    and.b32 %r10, %r4, 7;           // g
    shr.u32 %r11, %r10, 2;          // is

    shl.b32 %r12, %r8, 3; add.u32 %r12, %r12, %r11;
    shl.b32 %r13, %r9, 1; add.u32 %r12, %r12, %r13; add.u32 %r12, %r12, 192;
    cvt.u64.u32 %rd5, %r12;         // scale offset
    add.u32 %r14, %r13, 4;          // 2*c + 4

    shl.b32 %r15, %r4, 2;
    cvt.u64.u32 %rd6, %r15;         // ql offset
    shl.b32 %r16, %r8, 5; shl.b32 %r17, %r10, 2; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, 128;
    cvt.u64.u32 %rd7, %r16;         // qh offset

    shl.b32 %r18, %r8, 7; shl.b32 %r19, %r9, 5; add.u32 %r18, %r18, %r19; add.u32 %r18, %r18, %r17;
    mul.wide.u32 %rd8, %r18, 4;
    add.u64 %rd8, %rd1, %rd8;       // x_ptr

    mov.f32 %f0, 0f00000000;
    mov.u32 %r20, 0;
VQ6_LOOP:
    setp.ge.u32 %p1, %r20, %r7;
    @%p1 bra VQ6_REDUCE;

    ld.global.nc.u16 %h0, [%rd4 + 208];
    cvt.f32.f16 %f1, %h0;
    add.u64 %rd9, %rd4, %rd5;
    ld.global.nc.s8 %rs0, [%rd9];      cvt.rn.f32.s32 %f2, %rs0; mul.f32 %f2, %f1, %f2;
    ld.global.nc.s8 %rs1, [%rd9 + 4];  cvt.rn.f32.s32 %f3, %rs1; mul.f32 %f3, %f1, %f3;

    add.u64 %rd9, %rd4, %rd6;
    ld.global.nc.u16 %r21, [%rd9];
    ld.global.nc.u16 %r22, [%rd9 + 2];
    shl.b32 %r22, %r22, 16; or.b32 %r21, %r21, %r22;

    add.u64 %rd9, %rd4, %rd7;
    ld.global.nc.u16 %r23, [%rd9];
    ld.global.nc.u16 %r24, [%rd9 + 2];
    shl.b32 %r24, %r24, 16; or.b32 %r23, %r23, %r24;

    ld.global.nc.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd8];
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd8 + 256];

    shr.u32 %r25, %r23, %r13;
    and.b32 %r26, %r21, 15;           shl.b32 %r27, %r25, 4;  and.b32 %r27, %r27, 48; or.b32 %r26, %r26, %r27; sub.s32 %rs2, %r26, 32; cvt.rn.f32.s32 %f4, %rs2; mul.f32 %f4, %f4, %f2; fma.rn.f32 %f0, %f4, %f8,  %f0;
    shr.u32 %r26, %r21, 8;  and.b32 %r26, %r26, 15; shr.u32 %r27, %r25, 4;  and.b32 %r27, %r27, 48; or.b32 %r26, %r26, %r27; sub.s32 %rs2, %r26, 32; cvt.rn.f32.s32 %f4, %rs2; mul.f32 %f4, %f4, %f2; fma.rn.f32 %f0, %f4, %f9,  %f0;
    shr.u32 %r26, %r21, 16; and.b32 %r26, %r26, 15; shr.u32 %r27, %r25, 12; and.b32 %r27, %r27, 48; or.b32 %r26, %r26, %r27; sub.s32 %rs2, %r26, 32; cvt.rn.f32.s32 %f4, %rs2; mul.f32 %f4, %f4, %f2; fma.rn.f32 %f0, %f4, %f10, %f0;
    shr.u32 %r26, %r21, 24; and.b32 %r26, %r26, 15; shr.u32 %r27, %r25, 20; and.b32 %r27, %r27, 48; or.b32 %r26, %r26, %r27; sub.s32 %rs2, %r26, 32; cvt.rn.f32.s32 %f4, %rs2; mul.f32 %f4, %f4, %f2; fma.rn.f32 %f0, %f4, %f11, %f0;

    shr.u32 %r25, %r23, %r14;
    shr.u32 %r26, %r21, 4;  and.b32 %r26, %r26, 15; shl.b32 %r27, %r25, 4;  and.b32 %r27, %r27, 48; or.b32 %r26, %r26, %r27; sub.s32 %rs2, %r26, 32; cvt.rn.f32.s32 %f4, %rs2; mul.f32 %f4, %f4, %f3; fma.rn.f32 %f0, %f4, %f12, %f0;
    shr.u32 %r26, %r21, 12; and.b32 %r26, %r26, 15; shr.u32 %r27, %r25, 4;  and.b32 %r27, %r27, 48; or.b32 %r26, %r26, %r27; sub.s32 %rs2, %r26, 32; cvt.rn.f32.s32 %f4, %rs2; mul.f32 %f4, %f4, %f3; fma.rn.f32 %f0, %f4, %f13, %f0;
    shr.u32 %r26, %r21, 20; and.b32 %r26, %r26, 15; shr.u32 %r27, %r25, 12; and.b32 %r27, %r27, 48; or.b32 %r26, %r26, %r27; sub.s32 %rs2, %r26, 32; cvt.rn.f32.s32 %f4, %rs2; mul.f32 %f4, %f4, %f3; fma.rn.f32 %f0, %f4, %f14, %f0;
    shr.u32 %r26, %r21, 28;                         shr.u32 %r27, %r25, 20; and.b32 %r27, %r27, 48; or.b32 %r26, %r26, %r27; sub.s32 %rs2, %r26, 32; cvt.rn.f32.s32 %f4, %rs2; mul.f32 %f4, %f4, %f3; fma.rn.f32 %f0, %f4, %f15, %f0;

    add.u64 %rd4, %rd4, 210;
    add.u64 %rd8, %rd8, 1024;
    add.u32 %r20, %r20, 1;
    bra VQ6_LOOP;

VQ6_REDUCE:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra VQ6_EXIT;
    mul.wide.u32 %rd10, %r6, 4;
    add.u64 %rd10, %rd2, %rd10;
    st.global.f32 [%rd10], %f0;
VQ6_EXIT:
    ret;
}

// =============================================================================
// 14. nb_q8_0_gemv_f32(w, x, y, rows, k)
//     Ultra-lean 4-blocks/warp B=1 Q8_0 GEMV. Bit-identical to nb_q8_0_gemm_f32.
//     Grid: (ceil(rows/4), 1, 1), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_q8_0_gemv_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<18>;
    .reg .b32 %rs<2>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r6, %r5, 4, %r3;
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra VQ8_EXIT;

    shr.u32 %r7, %r1, 5;            // nb = k / 32
    shr.u32 %r8, %r4, 3;            // blk = sub in 0..3
    and.b32 %r9, %r4, 7;            // g = 0..7
    shl.b32 %r10, %r9, 2;           // 4*g
    add.u32 %r11, %r10, 2;
    cvt.u64.u32 %rd5, %r11;

    mul.wide.u32 %rd3, %r6, %r7;
    cvt.u64.u32 %rd6, %r8;
    add.u64 %rd3, %rd3, %rd6;
    mul.lo.u64 %rd3, %rd3, 34;
    add.u64 %rd4, %rd0, %rd3;

    shl.b32 %r12, %r8, 5;
    add.u32 %r12, %r12, %r10;
    mul.wide.u32 %rd6, %r12, 4;
    add.u64 %rd6, %rd1, %rd6;

    mov.f32 %f0, 0f00000000;
VQ8_LOOP:
    setp.ge.u32 %p1, %r8, %r7;
    @%p1 bra VQ8_REDUCE;

    ld.global.nc.u16 %h0, [%rd4];
    cvt.f32.f16 %f1, %h0;
    add.u64 %rd7, %rd4, %rd5;
    ld.global.nc.u16 %r13, [%rd7];
    ld.global.nc.u16 %r14, [%rd7 + 2];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd6];

    shl.b32 %r15, %r13, 24; shr.s32 %rs0, %r15, 24; cvt.rn.f32.s32 %f2, %rs0; mul.f32 %f2, %f1, %f2; fma.rn.f32 %f0, %f2, %f4, %f0;
    shl.b32 %r15, %r13, 16; shr.s32 %rs0, %r15, 24; cvt.rn.f32.s32 %f2, %rs0; mul.f32 %f2, %f1, %f2; fma.rn.f32 %f0, %f2, %f5, %f0;
    shl.b32 %r15, %r14, 24; shr.s32 %rs0, %r15, 24; cvt.rn.f32.s32 %f2, %rs0; mul.f32 %f2, %f1, %f2; fma.rn.f32 %f0, %f2, %f6, %f0;
    shl.b32 %r15, %r14, 16; shr.s32 %rs0, %r15, 24; cvt.rn.f32.s32 %f2, %rs0; mul.f32 %f2, %f1, %f2; fma.rn.f32 %f0, %f2, %f7, %f0;

    add.u64 %rd4, %rd4, 136;
    add.u64 %rd6, %rd6, 512;
    add.u32 %r8, %r8, 4;
    bra VQ8_LOOP;

VQ8_REDUCE:
    shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f1;
    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra VQ8_EXIT;
    mul.wide.u32 %rd8, %r6, 4;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
VQ8_EXIT:
    ret;
}

// =============================================================================
// 15. nb_q4k_gemv_swiglu_f32(w_gate, w_up, x, out, rows, k)
//     Fused B=1 Q4_K gate + up GEMV + SwiGLU(gate, up) -> out.
//     Reads x ONCE per block and eliminates intermediate gate/up DRAM traffic.
//     Bit-identical gate & up dot products to nb_q4k_gemv_f32.
//     Grid: (ceil(rows/4), 1, 1), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_q4k_gemv_swiglu_f32(
    .param .u64 p_wg,
    .param .u64 p_wu,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_rows,
    .param .u32 p_k
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_wg];
    ld.param.u64 %rd1, [p_wu];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.x;
    mad.lo.u32 %r6, %r5, 4, %r3;
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra VQ4S_EXIT;

    shr.u32 %r7, %r1, 8;
    mul.wide.u32 %rd4, %r6, %r7;
    mul.lo.u64 %rd4, %rd4, 144;
    add.u64 %rd5, %rd0, %rd4;       // wg_ptr
    add.u64 %rd6, %rd1, %rd4;       // wu_ptr

    shr.u32 %r8, %r4, 3;            // j
    and.b32 %r9, %r4, 7;            // g
    setp.lt.u32 %p1, %r8, 2;
    and.b32 %r10, %r8, 1;
    shl.b32 %r10, %r10, 4;          // sh_lo
    add.u32 %r11, %r10, 8;          // sh_hi
    shl.b32 %r12, %r4, 2;
    add.u32 %r12, %r12, 16;
    cvt.u64.u32 %rd7, %r12;         // qs offset

    shl.b32 %r13, %r8, 6;
    shl.b32 %r14, %r9, 2;
    add.u32 %r13, %r13, %r14;
    mul.wide.u32 %rd8, %r13, 4;
    add.u64 %rd8, %rd2, %rd8;       // x_ptr

    mov.f32 %f0, 0f00000000;        // acc_gate
    mov.f32 %f1, 0f00000000;        // acc_up
    mov.u32 %r15, 0;
VQ4S_LOOP:
    setp.ge.u32 %p2, %r15, %r7;
    @%p2 bra VQ4S_REDUCE;

    // Load x once per block
    ld.global.nc.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd8];
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd8 + 128];

    // --- Gate block ---
    ld.global.nc.u16 %h0, [%rd5];
    ld.global.nc.u16 %h1, [%rd5 + 2];
    cvt.f32.f16 %f2, %h0;
    cvt.f32.f16 %f3, %h1;
    ld.global.nc.u32 %r16, [%rd5 + 4];
    ld.global.nc.u32 %r17, [%rd5 + 8];
    ld.global.nc.u32 %r18, [%rd5 + 12];
    @%p1 bra VQ4S_G_LO;
    shr.u32 %r19, %r18, %r10; and.b32 %r19, %r19, 15;
    add.u32 %r23, %r10, 6; shr.u32 %r24, %r16, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r19, %r19, %r24;
    add.u32 %r23, %r10, 4; shr.u32 %r20, %r18, %r23; and.b32 %r20, %r20, 15;
    add.u32 %r23, %r10, 6; shr.u32 %r24, %r17, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r20, %r20, %r24;
    shr.u32 %r21, %r18, %r11; and.b32 %r21, %r21, 15;
    add.u32 %r23, %r11, 6; shr.u32 %r24, %r16, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r21, %r21, %r24;
    add.u32 %r23, %r11, 4; shr.u32 %r22, %r18, %r23; and.b32 %r22, %r22, 15;
    add.u32 %r23, %r11, 6; shr.u32 %r24, %r17, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r22, %r22, %r24;
    bra VQ4S_G_DONE;
VQ4S_G_LO:
    shr.u32 %r19, %r16, %r10; and.b32 %r19, %r19, 63;
    shr.u32 %r20, %r17, %r10; and.b32 %r20, %r20, 63;
    shr.u32 %r21, %r16, %r11; and.b32 %r21, %r21, 63;
    shr.u32 %r22, %r17, %r11; and.b32 %r22, %r22, 63;
VQ4S_G_DONE:
    cvt.rn.f32.u32 %f4, %r19; mul.f32 %f4, %f2, %f4;
    cvt.rn.f32.u32 %f5, %r20; mul.f32 %f5, %f3, %f5; neg.f32 %f5, %f5;
    cvt.rn.f32.u32 %f6, %r21; mul.f32 %f6, %f2, %f6;
    cvt.rn.f32.u32 %f7, %r22; mul.f32 %f7, %f3, %f7; neg.f32 %f7, %f7;
    add.u64 %rd9, %rd5, %rd7;
    ld.global.nc.u32 %r25, [%rd9];
    and.b32 %r26, %r25, 15;           cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f4, %f16, %f5; fma.rn.f32 %f0, %f16, %f8,  %f0;
    shr.u32 %r26, %r25, 8;  and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f4, %f16, %f5; fma.rn.f32 %f0, %f16, %f9,  %f0;
    shr.u32 %r26, %r25, 16; and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f4, %f16, %f5; fma.rn.f32 %f0, %f16, %f10, %f0;
    shr.u32 %r26, %r25, 24; and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f4, %f16, %f5; fma.rn.f32 %f0, %f16, %f11, %f0;
    shr.u32 %r26, %r25, 4;  and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f6, %f16, %f7; fma.rn.f32 %f0, %f16, %f12, %f0;
    shr.u32 %r26, %r25, 12; and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f6, %f16, %f7; fma.rn.f32 %f0, %f16, %f13, %f0;
    shr.u32 %r26, %r25, 20; and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f6, %f16, %f7; fma.rn.f32 %f0, %f16, %f14, %f0;
    shr.u32 %r26, %r25, 28;                         cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f6, %f16, %f7; fma.rn.f32 %f0, %f16, %f15, %f0;

    // --- Up block ---
    ld.global.nc.u16 %h0, [%rd6];
    ld.global.nc.u16 %h1, [%rd6 + 2];
    cvt.f32.f16 %f2, %h0;
    cvt.f32.f16 %f3, %h1;
    ld.global.nc.u32 %r16, [%rd6 + 4];
    ld.global.nc.u32 %r17, [%rd6 + 8];
    ld.global.nc.u32 %r18, [%rd6 + 12];
    @%p1 bra VQ4S_U_LO;
    shr.u32 %r19, %r18, %r10; and.b32 %r19, %r19, 15;
    add.u32 %r23, %r10, 6; shr.u32 %r24, %r16, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r19, %r19, %r24;
    add.u32 %r23, %r10, 4; shr.u32 %r20, %r18, %r23; and.b32 %r20, %r20, 15;
    add.u32 %r23, %r10, 6; shr.u32 %r24, %r17, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r20, %r20, %r24;
    shr.u32 %r21, %r18, %r11; and.b32 %r21, %r21, 15;
    add.u32 %r23, %r11, 6; shr.u32 %r24, %r16, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r21, %r21, %r24;
    add.u32 %r23, %r11, 4; shr.u32 %r22, %r18, %r23; and.b32 %r22, %r22, 15;
    add.u32 %r23, %r11, 6; shr.u32 %r24, %r17, %r23; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r22, %r22, %r24;
    bra VQ4S_U_DONE;
VQ4S_U_LO:
    shr.u32 %r19, %r16, %r10; and.b32 %r19, %r19, 63;
    shr.u32 %r20, %r17, %r10; and.b32 %r20, %r20, 63;
    shr.u32 %r21, %r16, %r11; and.b32 %r21, %r21, 63;
    shr.u32 %r22, %r17, %r11; and.b32 %r22, %r22, 63;
VQ4S_U_DONE:
    cvt.rn.f32.u32 %f4, %r19; mul.f32 %f4, %f2, %f4;
    cvt.rn.f32.u32 %f5, %r20; mul.f32 %f5, %f3, %f5; neg.f32 %f5, %f5;
    cvt.rn.f32.u32 %f6, %r21; mul.f32 %f6, %f2, %f6;
    cvt.rn.f32.u32 %f7, %r22; mul.f32 %f7, %f3, %f7; neg.f32 %f7, %f7;
    add.u64 %rd9, %rd6, %rd7;
    ld.global.nc.u32 %r25, [%rd9];
    and.b32 %r26, %r25, 15;           cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f4, %f16, %f5; fma.rn.f32 %f1, %f16, %f8,  %f1;
    shr.u32 %r26, %r25, 8;  and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f4, %f16, %f5; fma.rn.f32 %f1, %f16, %f9,  %f1;
    shr.u32 %r26, %r25, 16; and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f4, %f16, %f5; fma.rn.f32 %f1, %f16, %f10, %f1;
    shr.u32 %r26, %r25, 24; and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f4, %f16, %f5; fma.rn.f32 %f1, %f16, %f11, %f1;
    shr.u32 %r26, %r25, 4;  and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f6, %f16, %f7; fma.rn.f32 %f1, %f16, %f12, %f1;
    shr.u32 %r26, %r25, 12; and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f6, %f16, %f7; fma.rn.f32 %f1, %f16, %f13, %f1;
    shr.u32 %r26, %r25, 20; and.b32 %r26, %r26, 15; cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f6, %f16, %f7; fma.rn.f32 %f1, %f16, %f14, %f1;
    shr.u32 %r26, %r25, 28;                         cvt.rn.f32.u32 %f16, %r26; fma.rn.f32 %f16, %f6, %f16, %f7; fma.rn.f32 %f1, %f16, %f15, %f1;

    add.u64 %rd5, %rd5, 144;
    add.u64 %rd6, %rd6, 144;
    add.u64 %rd8, %rd8, 1024;
    add.u32 %r15, %r15, 1;
    bra VQ4S_LOOP;

VQ4S_REDUCE:
    shfl.sync.bfly.b32 %f2, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f2;

    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f2;

    setp.eq.u32 %p3, %r4, 0;
    @!%p3 bra VQ4S_EXIT;
    // silu(gate) * up
    neg.f32 %f2, %f0;
    mul.f32 %f2, %f2, 0f3fb8aa3b;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3f800000;
    div.rn.f32 %f2, %f0, %f2;
    mul.f32 %f2, %f2, %f1;
    mul.wide.u32 %rd10, %r6, 4;
    add.u64 %rd10, %rd3, %rd10;
    st.global.f32 [%rd10], %f2;
VQ4S_EXIT:
    ret;
}

// =============================================================================
// 16. nb_q4k_gemm_tc_f32(w, x, y, rows, k, batch)
//     64x64 BF16 Tensor Core (mma.sync.aligned.m16n8k16) GEMM over Q4_K weights.
//     Preconditions: rows % 64 == 0, k % 256 == 0, batch >= 1.
//     Grid: (rows / 64, ceil(batch / 64), 1), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_q4k_gemm_tc_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .shared .align 16 .u16 sm_w[16896]; // 64 rows * 264 u16 (stride 528B)
    .reg .u64 %rd<28>;
    .reg .b32 %r<48>;
    .reg .b16 %h<2>;
    .reg .f32 %f<26>;
    .reg .f32 %c<32>;
    .reg .b32 %a<8>;
    .reg .b32 %b<8>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;            // warp 0..3
    and.b32 %r5, %r3, 31;           // lane 0..31
    shr.u32 %r6, %r5, 2;            // group_id 0..7
    and.b32 %r7, %r5, 3;            // tid_in_group 0..3
    shl.b32 %r8, %r7, 1;            // col_pair {0,2,4,6}
    and.b32 %r9, %r4, 1;            // wm 0..1
    shr.u32 %r10, %r4, 1;           // wn 0..1

    mov.u32 %r11, %ctaid.x;
    mov.u32 %r12, %ctaid.y;
    shl.b32 %r24, %r11, 6;          // n_cta = bx * 64
    shl.b32 %r25, %r12, 6;          // m_cta = by * 64

    setp.ge.u32 %p0, %r24, %r0;
    setp.ge.u32 %p1, %r25, %r2;
    or.pred %p0, %p0, %p1;
    @%p0 bra Q4TC_EXIT;

    mad.lo.u32 %r13, %r9, 32, %r25;
    mad.lo.u32 %r14, %r10, 32, %r24;
    add.u32 %r15, %r13, %r6;
    add.u32 %r16, %r15, 8;
    add.u32 %r17, %r15, 16;
    add.u32 %r18, %r15, 24;
    sub.u32 %r19, %r2, 1;

    cvt.u64.u32 %rd11, %r8;
    min.u32 %r20, %r15, %r19; mul.wide.u32 %rd12, %r20, %r1; add.u64 %rd12, %rd12, %rd11; shl.b64 %rd12, %rd12, 2; add.u64 %rd3, %rd1, %rd12;
    min.u32 %r20, %r16, %r19; mul.wide.u32 %rd12, %r20, %r1; add.u64 %rd12, %rd12, %rd11; shl.b64 %rd12, %rd12, 2; add.u64 %rd4, %rd1, %rd12;
    min.u32 %r20, %r17, %r19; mul.wide.u32 %rd12, %r20, %r1; add.u64 %rd12, %rd12, %rd11; shl.b64 %rd12, %rd12, 2; add.u64 %rd5, %rd1, %rd12;
    min.u32 %r20, %r18, %r19; mul.wide.u32 %rd12, %r20, %r1; add.u64 %rd12, %rd12, %rd11; shl.b64 %rd12, %rd12, 2; add.u64 %rd6, %rd1, %rd12;

    shr.u32 %r21, %r1, 8;           // nb = k / 256
    mul.wide.u32 %rd13, %r21, 144;  // row_bytes
    shl.b32 %r26, %r4, 4;           // warp * 16
    add.u32 %r27, %r24, %r26;
    cvt.u64.u32 %rd14, %r27;
    mul.lo.u64 %rd14, %rd14, %rd13;
    add.u64 %rd14, %rd0, %rd14;

    mov.u64 %rd15, sm_w;
    shl.b32 %r28, %r10, 5;
    add.u32 %r29, %r28, %r6;
    mul.wide.u32 %rd16, %r29, 528;
    mul.wide.u32 %rd17, %r8, 2;
    add.u64 %rd16, %rd16, %rd17;
    add.u64 %rd16, %rd15, %rd16;

    // Lane unpack constants: j = lane>>3, g = lane&7
    shr.u32 %r30, %r5, 3;           // j
    and.b32 %r31, %r5, 7;           // g
    setp.lt.u32 %p5, %r30, 2;
    and.b32 %r32, %r30, 1; shl.b32 %r32, %r32, 4; // sh_lo
    add.u32 %r33, %r32, 8;          // sh_hi
    shl.b32 %r34, %r5, 2; add.u32 %r34, %r34, 16;
    cvt.u64.u32 %rd18, %r34;        // qs offset in block
    shl.b32 %r35, %r30, 7; shl.b32 %r36, %r31, 3; add.u32 %r35, %r35, %r36; // 128*j + 8*g
    cvt.u64.u32 %rd19, %r35;        // sm_w byte offset within row

    mov.f32 %c0,  0f00000000; mov.f32 %c1,  0f00000000; mov.f32 %c2,  0f00000000; mov.f32 %c3,  0f00000000;
    mov.f32 %c4,  0f00000000; mov.f32 %c5,  0f00000000; mov.f32 %c6,  0f00000000; mov.f32 %c7,  0f00000000;
    mov.f32 %c8,  0f00000000; mov.f32 %c9,  0f00000000; mov.f32 %c10, 0f00000000; mov.f32 %c11, 0f00000000;
    mov.f32 %c12, 0f00000000; mov.f32 %c13, 0f00000000; mov.f32 %c14, 0f00000000; mov.f32 %c15, 0f00000000;
    mov.f32 %c16, 0f00000000; mov.f32 %c17, 0f00000000; mov.f32 %c18, 0f00000000; mov.f32 %c19, 0f00000000;
    mov.f32 %c20, 0f00000000; mov.f32 %c21, 0f00000000; mov.f32 %c22, 0f00000000; mov.f32 %c23, 0f00000000;
    mov.f32 %c24, 0f00000000; mov.f32 %c25, 0f00000000; mov.f32 %c26, 0f00000000; mov.f32 %c27, 0f00000000;
    mov.f32 %c28, 0f00000000; mov.f32 %c29, 0f00000000; mov.f32 %c30, 0f00000000; mov.f32 %c31, 0f00000000;

    mov.u32 %r22, 0;
Q4TC_BLK_LOOP:
    setp.ge.u32 %p2, %r22, %r21;
    @%p2 bra Q4TC_DONE;

    mul.wide.u32 %rd21, %r22, 144;
    add.u64 %rd21, %rd14, %rd21;
    mul.wide.u32 %rd22, %r26, 528;
    add.u64 %rd22, %rd15, %rd22;
    add.u64 %rd22, %rd22, %rd19;

    mov.u32 %r37, 0;
Q4TC_UNPACK:
    setp.ge.u32 %p3, %r37, 16;
    @%p3 bra Q4TC_UNPACK_DONE;

    ld.global.nc.u16 %h0, [%rd21];
    ld.global.nc.u16 %h1, [%rd21 + 2];
    cvt.f32.f16 %f16, %h0;
    cvt.f32.f16 %f17, %h1;
    ld.global.nc.u32 %r38, [%rd21 + 4];
    ld.global.nc.u32 %r39, [%rd21 + 8];
    ld.global.nc.u32 %r40, [%rd21 + 12];

    @%p5 bra Q4TC_SC_LO;
    shr.u32 %r41, %r40, %r32; and.b32 %r41, %r41, 15;
    add.u32 %r45, %r32, 6; shr.u32 %r46, %r38, %r45; and.b32 %r46, %r46, 3; shl.b32 %r46, %r46, 4; or.b32 %r41, %r41, %r46;
    add.u32 %r45, %r32, 4; shr.u32 %r42, %r40, %r45; and.b32 %r42, %r42, 15;
    add.u32 %r45, %r32, 6; shr.u32 %r46, %r39, %r45; and.b32 %r46, %r46, 3; shl.b32 %r46, %r46, 4; or.b32 %r42, %r42, %r46;
    shr.u32 %r43, %r40, %r33; and.b32 %r43, %r43, 15;
    add.u32 %r45, %r33, 6; shr.u32 %r46, %r38, %r45; and.b32 %r46, %r46, 3; shl.b32 %r46, %r46, 4; or.b32 %r43, %r43, %r46;
    add.u32 %r45, %r33, 4; shr.u32 %r44, %r40, %r45; and.b32 %r44, %r44, 15;
    add.u32 %r45, %r33, 6; shr.u32 %r46, %r39, %r45; and.b32 %r46, %r46, 3; shl.b32 %r46, %r46, 4; or.b32 %r44, %r44, %r46;
    bra Q4TC_SC_DONE;
Q4TC_SC_LO:
    shr.u32 %r41, %r38, %r32; and.b32 %r41, %r41, 63;
    shr.u32 %r42, %r39, %r32; and.b32 %r42, %r42, 63;
    shr.u32 %r43, %r38, %r33; and.b32 %r43, %r43, 63;
    shr.u32 %r44, %r39, %r33; and.b32 %r44, %r44, 63;
Q4TC_SC_DONE:
    cvt.rn.f32.u32 %f18, %r41; mul.f32 %f18, %f16, %f18;
    cvt.rn.f32.u32 %f19, %r42; mul.f32 %f19, %f17, %f19; neg.f32 %f19, %f19;
    cvt.rn.f32.u32 %f20, %r43; mul.f32 %f20, %f16, %f20;
    cvt.rn.f32.u32 %f21, %r44; mul.f32 %f21, %f17, %f21; neg.f32 %f21, %f21;

    add.u64 %rd23, %rd21, %rd18;
    ld.global.nc.u32 %r45, [%rd23];

    and.b32 %r46, %r45, 15;           cvt.rn.f32.u32 %f22, %r46; fma.rn.f32 %f22, %f18, %f22, %f19;
    shr.u32 %r46, %r45, 8;  and.b32 %r46, %r46, 15; cvt.rn.f32.u32 %f23, %r46; fma.rn.f32 %f23, %f18, %f23, %f19;
    shr.u32 %r46, %r45, 16; and.b32 %r46, %r46, 15; cvt.rn.f32.u32 %f24, %r46; fma.rn.f32 %f24, %f18, %f24, %f19;
    shr.u32 %r46, %r45, 24; and.b32 %r46, %r46, 15; cvt.rn.f32.u32 %f25, %r46; fma.rn.f32 %f25, %f18, %f25, %f19;
    cvt.rn.bf16x2.f32 %r46, %f23, %f22; st.shared.u32 [%rd22 + 0], %r46;
    cvt.rn.bf16x2.f32 %r46, %f25, %f24; st.shared.u32 [%rd22 + 4], %r46;

    shr.u32 %r46, %r45, 4;  and.b32 %r46, %r46, 15; cvt.rn.f32.u32 %f22, %r46; fma.rn.f32 %f22, %f20, %f22, %f21;
    shr.u32 %r46, %r45, 12; and.b32 %r46, %r46, 15; cvt.rn.f32.u32 %f23, %r46; fma.rn.f32 %f23, %f20, %f23, %f21;
    shr.u32 %r46, %r45, 20; and.b32 %r46, %r46, 15; cvt.rn.f32.u32 %f24, %r46; fma.rn.f32 %f24, %f20, %f24, %f21;
    shr.u32 %r46, %r45, 28;                         cvt.rn.f32.u32 %f25, %r46; fma.rn.f32 %f25, %f20, %f25, %f21;
    cvt.rn.bf16x2.f32 %r46, %f23, %f22; st.shared.u32 [%rd22 + 64], %r46;
    cvt.rn.bf16x2.f32 %r46, %f25, %f24; st.shared.u32 [%rd22 + 68], %r46;

    add.u64 %rd21, %rd21, %rd13;
    add.u64 %rd22, %rd22, 528;
    add.u32 %r37, %r37, 1;
    bra Q4TC_UNPACK;

Q4TC_UNPACK_DONE:
    bar.sync 0;

    mov.u64 %rd7,  %rd16;
    add.u64 %rd8,  %rd16, 4224;
    add.u64 %rd9,  %rd16, 8448;
    add.u64 %rd10, %rd16, 12672;

    mov.u32 %r37, 0;
Q4TC_MMA:
    setp.ge.u32 %p4, %r37, 16;
    @%p4 bra Q4TC_MMA_DONE;

    ld.global.nc.v2.f32 {%f0,  %f1},  [%rd3];
    ld.global.nc.v2.f32 {%f2,  %f3},  [%rd3 + 32];
    ld.global.nc.v2.f32 {%f4,  %f5},  [%rd4];
    ld.global.nc.v2.f32 {%f6,  %f7},  [%rd4 + 32];
    ld.global.nc.v2.f32 {%f8,  %f9},  [%rd5];
    ld.global.nc.v2.f32 {%f10, %f11}, [%rd5 + 32];
    ld.global.nc.v2.f32 {%f12, %f13}, [%rd6];
    ld.global.nc.v2.f32 {%f14, %f15}, [%rd6 + 32];

    cvt.rn.bf16x2.f32 %a0, %f1,  %f0;
    cvt.rn.bf16x2.f32 %a1, %f5,  %f4;
    cvt.rn.bf16x2.f32 %a2, %f3,  %f2;
    cvt.rn.bf16x2.f32 %a3, %f7,  %f6;
    cvt.rn.bf16x2.f32 %a4, %f9,  %f8;
    cvt.rn.bf16x2.f32 %a5, %f13, %f12;
    cvt.rn.bf16x2.f32 %a6, %f11, %f10;
    cvt.rn.bf16x2.f32 %a7, %f15, %f14;

    ld.shared.u32 %b0, [%rd7];      ld.shared.u32 %b1, [%rd7  + 16];
    ld.shared.u32 %b2, [%rd8];      ld.shared.u32 %b3, [%rd8  + 16];
    ld.shared.u32 %b4, [%rd9];      ld.shared.u32 %b5, [%rd9  + 16];
    ld.shared.u32 %b6, [%rd10];     ld.shared.u32 %b7, [%rd10 + 16];

    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c0,  %c1,  %c2,  %c3},  {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0,  %c1,  %c2,  %c3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c4,  %c5,  %c6,  %c7},  {%a0, %a1, %a2, %a3}, {%b2, %b3}, {%c4,  %c5,  %c6,  %c7};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c8,  %c9,  %c10, %c11}, {%a0, %a1, %a2, %a3}, {%b4, %b5}, {%c8,  %c9,  %c10, %c11};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c12, %c13, %c14, %c15}, {%a0, %a1, %a2, %a3}, {%b6, %b7}, {%c12, %c13, %c14, %c15};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c16, %c17, %c18, %c19}, {%a4, %a5, %a6, %a7}, {%b0, %b1}, {%c16, %c17, %c18, %c19};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c20, %c21, %c22, %c23}, {%a4, %a5, %a6, %a7}, {%b2, %b3}, {%c20, %c21, %c22, %c23};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c24, %c25, %c26, %c27}, {%a4, %a5, %a6, %a7}, {%b4, %b5}, {%c24, %c25, %c26, %c27};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c28, %c29, %c30, %c31}, {%a4, %a5, %a6, %a7}, {%b6, %b7}, {%c28, %c29, %c30, %c31};

    add.u64 %rd3,  %rd3,  64;
    add.u64 %rd4,  %rd4,  64;
    add.u64 %rd5,  %rd5,  64;
    add.u64 %rd6,  %rd6,  64;
    add.u64 %rd7,  %rd7,  32;
    add.u64 %rd8,  %rd8,  32;
    add.u64 %rd9,  %rd9,  32;
    add.u64 %rd10, %rd10, 32;
    add.u32 %r37,  %r37,  1;
    bra.uni Q4TC_MMA;

Q4TC_MMA_DONE:
    bar.sync 0;
    add.u32 %r22, %r22, 1;
    bra.uni Q4TC_BLK_LOOP;

Q4TC_DONE:
    add.u32 %r23, %r14, %r8;
    cvt.u64.u32 %rd24, %r23;

    setp.lt.u32 %p9, %r15, %r2; @!%p9 bra Q4TC_R1;
    mul.wide.u32 %rd25, %r15, %r0; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c0,  %c1}; st.global.v2.f32 [%rd25 + 32], {%c4,  %c5};
    st.global.v2.f32 [%rd25 + 64], {%c8,  %c9}; st.global.v2.f32 [%rd25 + 96], {%c12, %c13};
Q4TC_R1:
    setp.lt.u32 %p9, %r16, %r2; @!%p9 bra Q4TC_R2;
    mul.wide.u32 %rd25, %r16, %r0; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c2,  %c3}; st.global.v2.f32 [%rd25 + 32], {%c6,  %c7};
    st.global.v2.f32 [%rd25 + 64], {%c10, %c11}; st.global.v2.f32 [%rd25 + 96], {%c14, %c15};
Q4TC_R2:
    setp.lt.u32 %p9, %r17, %r2; @!%p9 bra Q4TC_R3;
    mul.wide.u32 %rd25, %r17, %r0; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c16, %c17}; st.global.v2.f32 [%rd25 + 32], {%c20, %c21};
    st.global.v2.f32 [%rd25 + 64], {%c24, %c25}; st.global.v2.f32 [%rd25 + 96], {%c28, %c29};
Q4TC_R3:
    setp.lt.u32 %p9, %r18, %r2; @!%p9 bra Q4TC_EXIT;
    mul.wide.u32 %rd25, %r18, %r0; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c18, %c19}; st.global.v2.f32 [%rd25 + 32], {%c22, %c23};
    st.global.v2.f32 [%rd25 + 64], {%c26, %c27}; st.global.v2.f32 [%rd25 + 96], {%c30, %c31};
Q4TC_EXIT:
    ret;
}

// =============================================================================
// 17. nb_q5k_gemm_tc_f32(w, x, y, rows, k, batch)
//     64x64 BF16 Tensor Core GEMM over Q5_K weights.
//     Preconditions: rows % 64 == 0, k % 256 == 0, batch >= 1.
//     Grid: (rows / 64, ceil(batch / 64), 1), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_q5k_gemm_tc_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .shared .align 16 .u16 sm_w[16896];
    .reg .u64 %rd<28>;
    .reg .b32 %r<52>;
    .reg .b16 %h<2>;
    .reg .f32 %f<26>;
    .reg .f32 %c<32>;
    .reg .b32 %a<8>;
    .reg .b32 %b<8>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    shr.u32 %r6, %r5, 2;
    and.b32 %r7, %r5, 3;
    shl.b32 %r8, %r7, 1;
    and.b32 %r9, %r4, 1;
    shr.u32 %r10, %r4, 1;

    mov.u32 %r11, %ctaid.x;
    mov.u32 %r12, %ctaid.y;
    shl.b32 %r24, %r11, 6;
    shl.b32 %r25, %r12, 6;

    setp.ge.u32 %p0, %r24, %r0;
    setp.ge.u32 %p1, %r25, %r2;
    or.pred %p0, %p0, %p1;
    @%p0 bra Q5TC_EXIT;

    mad.lo.u32 %r13, %r9, 32, %r25;
    mad.lo.u32 %r14, %r10, 32, %r24;
    add.u32 %r15, %r13, %r6;
    add.u32 %r16, %r15, 8;
    add.u32 %r17, %r15, 16;
    add.u32 %r18, %r15, 24;
    sub.u32 %r19, %r2, 1;

    cvt.u64.u32 %rd11, %r8;
    min.u32 %r20, %r15, %r19; mul.wide.u32 %rd12, %r20, %r1; add.u64 %rd12, %rd12, %rd11; shl.b64 %rd12, %rd12, 2; add.u64 %rd3, %rd1, %rd12;
    min.u32 %r20, %r16, %r19; mul.wide.u32 %rd12, %r20, %r1; add.u64 %rd12, %rd12, %rd11; shl.b64 %rd12, %rd12, 2; add.u64 %rd4, %rd1, %rd12;
    min.u32 %r20, %r17, %r19; mul.wide.u32 %rd12, %r20, %r1; add.u64 %rd12, %rd12, %rd11; shl.b64 %rd12, %rd12, 2; add.u64 %rd5, %rd1, %rd12;
    min.u32 %r20, %r18, %r19; mul.wide.u32 %rd12, %r20, %r1; add.u64 %rd12, %rd12, %rd11; shl.b64 %rd12, %rd12, 2; add.u64 %rd6, %rd1, %rd12;

    shr.u32 %r21, %r1, 8;
    mul.wide.u32 %rd13, %r21, 176;
    shl.b32 %r26, %r4, 4;
    add.u32 %r27, %r24, %r26;
    cvt.u64.u32 %rd14, %r27;
    mul.lo.u64 %rd14, %rd14, %rd13;
    add.u64 %rd14, %rd0, %rd14;

    mov.u64 %rd15, sm_w;
    shl.b32 %r28, %r10, 5;
    add.u32 %r29, %r28, %r6;
    mul.wide.u32 %rd16, %r29, 528;
    mul.wide.u32 %rd17, %r8, 2;
    add.u64 %rd16, %rd16, %rd17;
    add.u64 %rd16, %rd15, %rd16;

    shr.u32 %r30, %r5, 3;           // j
    and.b32 %r31, %r5, 7;           // g
    setp.lt.u32 %p5, %r30, 2;
    and.b32 %r32, %r30, 1; shl.b32 %r32, %r32, 4;
    add.u32 %r33, %r32, 8;
    shl.b32 %r47, %r30, 1;          // 2*j
    add.u32 %r48, %r47, 1;          // 2*j+1
    shl.b32 %r34, %r31, 2; add.u32 %r34, %r34, 16;
    cvt.u64.u32 %rd20, %r34;        // qh offset
    shl.b32 %r34, %r5, 2; add.u32 %r34, %r34, 48;
    cvt.u64.u32 %rd18, %r34;        // qs offset
    shl.b32 %r35, %r30, 7; shl.b32 %r36, %r31, 3; add.u32 %r35, %r35, %r36;
    cvt.u64.u32 %rd19, %r35;

    mov.f32 %c0,  0f00000000; mov.f32 %c1,  0f00000000; mov.f32 %c2,  0f00000000; mov.f32 %c3,  0f00000000;
    mov.f32 %c4,  0f00000000; mov.f32 %c5,  0f00000000; mov.f32 %c6,  0f00000000; mov.f32 %c7,  0f00000000;
    mov.f32 %c8,  0f00000000; mov.f32 %c9,  0f00000000; mov.f32 %c10, 0f00000000; mov.f32 %c11, 0f00000000;
    mov.f32 %c12, 0f00000000; mov.f32 %c13, 0f00000000; mov.f32 %c14, 0f00000000; mov.f32 %c15, 0f00000000;
    mov.f32 %c16, 0f00000000; mov.f32 %c17, 0f00000000; mov.f32 %c18, 0f00000000; mov.f32 %c19, 0f00000000;
    mov.f32 %c20, 0f00000000; mov.f32 %c21, 0f00000000; mov.f32 %c22, 0f00000000; mov.f32 %c23, 0f00000000;
    mov.f32 %c24, 0f00000000; mov.f32 %c25, 0f00000000; mov.f32 %c26, 0f00000000; mov.f32 %c27, 0f00000000;
    mov.f32 %c28, 0f00000000; mov.f32 %c29, 0f00000000; mov.f32 %c30, 0f00000000; mov.f32 %c31, 0f00000000;

    mov.u32 %r22, 0;
Q5TC_BLK_LOOP:
    setp.ge.u32 %p2, %r22, %r21;
    @%p2 bra Q5TC_DONE;

    mul.wide.u32 %rd21, %r22, 176;
    add.u64 %rd21, %rd14, %rd21;
    mul.wide.u32 %rd22, %r26, 528;
    add.u64 %rd22, %rd15, %rd22;
    add.u64 %rd22, %rd22, %rd19;

    mov.u32 %r37, 0;
Q5TC_UNPACK:
    setp.ge.u32 %p3, %r37, 16;
    @%p3 bra Q5TC_UNPACK_DONE;

    ld.global.nc.u16 %h0, [%rd21];
    ld.global.nc.u16 %h1, [%rd21 + 2];
    cvt.f32.f16 %f16, %h0;
    cvt.f32.f16 %f17, %h1;
    ld.global.nc.u32 %r38, [%rd21 + 4];
    ld.global.nc.u32 %r39, [%rd21 + 8];
    ld.global.nc.u32 %r40, [%rd21 + 12];

    @%p5 bra Q5TC_SC_LO;
    shr.u32 %r41, %r40, %r32; and.b32 %r41, %r41, 15;
    add.u32 %r45, %r32, 6; shr.u32 %r46, %r38, %r45; and.b32 %r46, %r46, 3; shl.b32 %r46, %r46, 4; or.b32 %r41, %r41, %r46;
    add.u32 %r45, %r32, 4; shr.u32 %r42, %r40, %r45; and.b32 %r42, %r42, 15;
    add.u32 %r45, %r32, 6; shr.u32 %r46, %r39, %r45; and.b32 %r46, %r46, 3; shl.b32 %r46, %r46, 4; or.b32 %r42, %r42, %r46;
    shr.u32 %r43, %r40, %r33; and.b32 %r43, %r43, 15;
    add.u32 %r45, %r33, 6; shr.u32 %r46, %r38, %r45; and.b32 %r46, %r46, 3; shl.b32 %r46, %r46, 4; or.b32 %r43, %r43, %r46;
    add.u32 %r45, %r33, 4; shr.u32 %r44, %r40, %r45; and.b32 %r44, %r44, 15;
    add.u32 %r45, %r33, 6; shr.u32 %r46, %r39, %r45; and.b32 %r46, %r46, 3; shl.b32 %r46, %r46, 4; or.b32 %r44, %r44, %r46;
    bra Q5TC_SC_DONE;
Q5TC_SC_LO:
    shr.u32 %r41, %r38, %r32; and.b32 %r41, %r41, 63;
    shr.u32 %r42, %r39, %r32; and.b32 %r42, %r42, 63;
    shr.u32 %r43, %r38, %r33; and.b32 %r43, %r43, 63;
    shr.u32 %r44, %r39, %r33; and.b32 %r44, %r44, 63;
Q5TC_SC_DONE:
    cvt.rn.f32.u32 %f18, %r41; mul.f32 %f18, %f16, %f18;
    cvt.rn.f32.u32 %f19, %r42; mul.f32 %f19, %f17, %f19; neg.f32 %f19, %f19;
    cvt.rn.f32.u32 %f20, %r43; mul.f32 %f20, %f16, %f20;
    cvt.rn.f32.u32 %f21, %r44; mul.f32 %f21, %f17, %f21; neg.f32 %f21, %f21;

    add.u64 %rd23, %rd21, %rd20; ld.global.nc.u32 %r49, [%rd23];
    add.u64 %rd23, %rd21, %rd18; ld.global.nc.u32 %r45, [%rd23];

    shr.u32 %r50, %r49, %r47;
    and.b32 %r46, %r45, 15;           shl.b32 %r51, %r50, 4;  and.b32 %r51, %r51, 16; add.u32 %r46, %r46, %r51; cvt.rn.f32.u32 %f22, %r46; fma.rn.f32 %f22, %f18, %f22, %f19;
    shr.u32 %r46, %r45, 8;  and.b32 %r46, %r46, 15; shr.u32 %r51, %r50, 4;  and.b32 %r51, %r51, 16; add.u32 %r46, %r46, %r51; cvt.rn.f32.u32 %f23, %r46; fma.rn.f32 %f23, %f18, %f23, %f19;
    shr.u32 %r46, %r45, 16; and.b32 %r46, %r46, 15; shr.u32 %r51, %r50, 12; and.b32 %r51, %r51, 16; add.u32 %r46, %r46, %r51; cvt.rn.f32.u32 %f24, %r46; fma.rn.f32 %f24, %f18, %f24, %f19;
    shr.u32 %r46, %r45, 24; and.b32 %r46, %r46, 15; shr.u32 %r51, %r50, 20; and.b32 %r51, %r51, 16; add.u32 %r46, %r46, %r51; cvt.rn.f32.u32 %f25, %r46; fma.rn.f32 %f25, %f18, %f25, %f19;
    cvt.rn.bf16x2.f32 %r46, %f23, %f22; st.shared.u32 [%rd22 + 0], %r46;
    cvt.rn.bf16x2.f32 %r46, %f25, %f24; st.shared.u32 [%rd22 + 4], %r46;

    shr.u32 %r50, %r49, %r48;
    shr.u32 %r46, %r45, 4;  and.b32 %r46, %r46, 15; shl.b32 %r51, %r50, 4;  and.b32 %r51, %r51, 16; add.u32 %r46, %r46, %r51; cvt.rn.f32.u32 %f22, %r46; fma.rn.f32 %f22, %f20, %f22, %f21;
    shr.u32 %r46, %r45, 12; and.b32 %r46, %r46, 15; shr.u32 %r51, %r50, 4;  and.b32 %r51, %r51, 16; add.u32 %r46, %r46, %r51; cvt.rn.f32.u32 %f23, %r46; fma.rn.f32 %f23, %f20, %f23, %f21;
    shr.u32 %r46, %r45, 20; and.b32 %r46, %r46, 15; shr.u32 %r51, %r50, 12; and.b32 %r51, %r51, 16; add.u32 %r46, %r46, %r51; cvt.rn.f32.u32 %f24, %r46; fma.rn.f32 %f24, %f20, %f24, %f21;
    shr.u32 %r46, %r45, 28;                         shr.u32 %r51, %r50, 20; and.b32 %r51, %r51, 16; add.u32 %r46, %r46, %r51; cvt.rn.f32.u32 %f25, %r46; fma.rn.f32 %f25, %f20, %f25, %f21;
    cvt.rn.bf16x2.f32 %r46, %f23, %f22; st.shared.u32 [%rd22 + 64], %r46;
    cvt.rn.bf16x2.f32 %r46, %f25, %f24; st.shared.u32 [%rd22 + 68], %r46;

    add.u64 %rd21, %rd21, %rd13;
    add.u64 %rd22, %rd22, 528;
    add.u32 %r37, %r37, 1;
    bra Q5TC_UNPACK;

Q5TC_UNPACK_DONE:
    bar.sync 0;

    mov.u64 %rd7,  %rd16;
    add.u64 %rd8,  %rd16, 4224;
    add.u64 %rd9,  %rd16, 8448;
    add.u64 %rd10, %rd16, 12672;

    mov.u32 %r37, 0;
Q5TC_MMA:
    setp.ge.u32 %p4, %r37, 16;
    @%p4 bra Q5TC_MMA_DONE;

    ld.global.nc.v2.f32 {%f0,  %f1},  [%rd3];
    ld.global.nc.v2.f32 {%f2,  %f3},  [%rd3 + 32];
    ld.global.nc.v2.f32 {%f4,  %f5},  [%rd4];
    ld.global.nc.v2.f32 {%f6,  %f7},  [%rd4 + 32];
    ld.global.nc.v2.f32 {%f8,  %f9},  [%rd5];
    ld.global.nc.v2.f32 {%f10, %f11}, [%rd5 + 32];
    ld.global.nc.v2.f32 {%f12, %f13}, [%rd6];
    ld.global.nc.v2.f32 {%f14, %f15}, [%rd6 + 32];

    cvt.rn.bf16x2.f32 %a0, %f1,  %f0;
    cvt.rn.bf16x2.f32 %a1, %f5,  %f4;
    cvt.rn.bf16x2.f32 %a2, %f3,  %f2;
    cvt.rn.bf16x2.f32 %a3, %f7,  %f6;
    cvt.rn.bf16x2.f32 %a4, %f9,  %f8;
    cvt.rn.bf16x2.f32 %a5, %f13, %f12;
    cvt.rn.bf16x2.f32 %a6, %f11, %f10;
    cvt.rn.bf16x2.f32 %a7, %f15, %f14;

    ld.shared.u32 %b0, [%rd7];      ld.shared.u32 %b1, [%rd7  + 16];
    ld.shared.u32 %b2, [%rd8];      ld.shared.u32 %b3, [%rd8  + 16];
    ld.shared.u32 %b4, [%rd9];      ld.shared.u32 %b5, [%rd9  + 16];
    ld.shared.u32 %b6, [%rd10];     ld.shared.u32 %b7, [%rd10 + 16];

    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c0,  %c1,  %c2,  %c3},  {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0,  %c1,  %c2,  %c3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c4,  %c5,  %c6,  %c7},  {%a0, %a1, %a2, %a3}, {%b2, %b3}, {%c4,  %c5,  %c6,  %c7};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c8,  %c9,  %c10, %c11}, {%a0, %a1, %a2, %a3}, {%b4, %b5}, {%c8,  %c9,  %c10, %c11};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c12, %c13, %c14, %c15}, {%a0, %a1, %a2, %a3}, {%b6, %b7}, {%c12, %c13, %c14, %c15};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c16, %c17, %c18, %c19}, {%a4, %a5, %a6, %a7}, {%b0, %b1}, {%c16, %c17, %c18, %c19};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c20, %c21, %c22, %c23}, {%a4, %a5, %a6, %a7}, {%b2, %b3}, {%c20, %c21, %c22, %c23};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c24, %c25, %c26, %c27}, {%a4, %a5, %a6, %a7}, {%b4, %b5}, {%c24, %c25, %c26, %c27};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c28, %c29, %c30, %c31}, {%a4, %a5, %a6, %a7}, {%b6, %b7}, {%c28, %c29, %c30, %c31};

    add.u64 %rd3,  %rd3,  64;
    add.u64 %rd4,  %rd4,  64;
    add.u64 %rd5,  %rd5,  64;
    add.u64 %rd6,  %rd6,  64;
    add.u64 %rd7,  %rd7,  32;
    add.u64 %rd8,  %rd8,  32;
    add.u64 %rd9,  %rd9,  32;
    add.u64 %rd10, %rd10, 32;
    add.u32 %r37,  %r37,  1;
    bra.uni Q5TC_MMA;

Q5TC_MMA_DONE:
    bar.sync 0;
    add.u32 %r22, %r22, 1;
    bra.uni Q5TC_BLK_LOOP;

Q5TC_DONE:
    add.u32 %r23, %r14, %r8;
    cvt.u64.u32 %rd24, %r23;

    setp.lt.u32 %p9, %r15, %r2; @!%p9 bra Q5TC_R1;
    mul.wide.u32 %rd25, %r15, %r0; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c0,  %c1}; st.global.v2.f32 [%rd25 + 32], {%c4,  %c5};
    st.global.v2.f32 [%rd25 + 64], {%c8,  %c9}; st.global.v2.f32 [%rd25 + 96], {%c12, %c13};
Q5TC_R1:
    setp.lt.u32 %p9, %r16, %r2; @!%p9 bra Q5TC_R2;
    mul.wide.u32 %rd25, %r16, %r0; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c2,  %c3}; st.global.v2.f32 [%rd25 + 32], {%c6,  %c7};
    st.global.v2.f32 [%rd25 + 64], {%c10, %c11}; st.global.v2.f32 [%rd25 + 96], {%c14, %c15};
Q5TC_R2:
    setp.lt.u32 %p9, %r17, %r2; @!%p9 bra Q5TC_R3;
    mul.wide.u32 %rd25, %r17, %r0; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c16, %c17}; st.global.v2.f32 [%rd25 + 32], {%c20, %c21};
    st.global.v2.f32 [%rd25 + 64], {%c24, %c25}; st.global.v2.f32 [%rd25 + 96], {%c28, %c29};
Q5TC_R3:
    setp.lt.u32 %p9, %r18, %r2; @!%p9 bra Q5TC_EXIT;
    mul.wide.u32 %rd25, %r18, %r0; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c18, %c19}; st.global.v2.f32 [%rd25 + 32], {%c22, %c23};
    st.global.v2.f32 [%rd25 + 64], {%c26, %c27}; st.global.v2.f32 [%rd25 + 96], {%c30, %c31};
Q5TC_EXIT:
    ret;
}

// =============================================================================
// 18. nb_q6k_gemm_tc_f32(w, x, y, rows, k, batch)
//     64x64 BF16 Tensor Core GEMM over 2-byte-aligned Q6_K weights.
//     Preconditions: rows % 64 == 0, k % 256 == 0, batch >= 1.
//     Grid: (rows / 64, ceil(batch / 64), 1), Block: (128, 1, 1)
// =============================================================================
.visible .entry nb_q6k_gemm_tc_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .shared .align 16 .u16 sm_w[16896];
    .reg .u64 %rd<28>;
    .reg .b32 %r<48>;
    .reg .b32 %rs<4>;
    .reg .b16 %h<2>;
    .reg .f32 %f<24>;
    .reg .f32 %c<32>;
    .reg .b32 %a<8>;
    .reg .b32 %b<8>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    shr.u32 %r6, %r5, 2;
    and.b32 %r7, %r5, 3;
    shl.b32 %r8, %r7, 1;
    and.b32 %r9, %r4, 1;
    shr.u32 %r10, %r4, 1;

    mov.u32 %r11, %ctaid.x;
    mov.u32 %r12, %ctaid.y;
    shl.b32 %r24, %r11, 6;
    shl.b32 %r25, %r12, 6;

    setp.ge.u32 %p0, %r24, %r0;
    setp.ge.u32 %p1, %r25, %r2;
    or.pred %p0, %p0, %p1;
    @%p0 bra Q6TC_EXIT;

    mad.lo.u32 %r13, %r9, 32, %r25;
    mad.lo.u32 %r14, %r10, 32, %r24;
    add.u32 %r15, %r13, %r6;
    add.u32 %r16, %r15, 8;
    add.u32 %r17, %r15, 16;
    add.u32 %r18, %r15, 24;
    sub.u32 %r19, %r2, 1;

    cvt.u64.u32 %rd11, %r8;
    min.u32 %r20, %r15, %r19; mul.wide.u32 %rd12, %r20, %r1; add.u64 %rd12, %rd12, %rd11; shl.b64 %rd12, %rd12, 2; add.u64 %rd3, %rd1, %rd12;
    min.u32 %r20, %r16, %r19; mul.wide.u32 %rd12, %r20, %r1; add.u64 %rd12, %rd12, %rd11; shl.b64 %rd12, %rd12, 2; add.u64 %rd4, %rd1, %rd12;
    min.u32 %r20, %r17, %r19; mul.wide.u32 %rd12, %r20, %r1; add.u64 %rd12, %rd12, %rd11; shl.b64 %rd12, %rd12, 2; add.u64 %rd5, %rd1, %rd12;
    min.u32 %r20, %r18, %r19; mul.wide.u32 %rd12, %r20, %r1; add.u64 %rd12, %rd12, %rd11; shl.b64 %rd12, %rd12, 2; add.u64 %rd6, %rd1, %rd12;

    shr.u32 %r21, %r1, 8;
    mul.wide.u32 %rd13, %r21, 210;
    shl.b32 %r26, %r4, 4;
    add.u32 %r27, %r24, %r26;
    cvt.u64.u32 %rd14, %r27;
    mul.lo.u64 %rd14, %rd14, %rd13;
    add.u64 %rd14, %rd0, %rd14;

    mov.u64 %rd15, sm_w;
    shl.b32 %r28, %r10, 5;
    add.u32 %r29, %r28, %r6;
    mul.wide.u32 %rd16, %r29, 528;
    mul.wide.u32 %rd17, %r8, 2;
    add.u64 %rd16, %rd16, %rd17;
    add.u64 %rd16, %rd15, %rd16;

    // Q6_K lane unpack constants: n = lane>>4, c = (lane>>3)&1, g = lane&7, is = g>>2
    shr.u32 %r30, %r5, 4;           // n
    shr.u32 %r31, %r5, 3; and.b32 %r31, %r31, 1; // c
    and.b32 %r32, %r5, 7;           // g
    shr.u32 %r33, %r32, 2;          // is
    shl.b32 %r34, %r30, 3; add.u32 %r34, %r34, %r33;
    shl.b32 %r35, %r31, 1; add.u32 %r34, %r34, %r35; add.u32 %r34, %r34, 192;
    cvt.u64.u32 %rd18, %r34;        // scale offset
    add.u32 %r36, %r35, 4;          // qh hi shift (2*c + 4); %r35 = 2*c

    shl.b32 %r38, %r5, 2;
    cvt.u64.u32 %rd19, %r38;        // ql offset
    shl.b32 %r39, %r30, 5; shl.b32 %r40, %r32, 2; add.u32 %r39, %r39, %r40; add.u32 %r39, %r39, 128;
    cvt.u64.u32 %rd20, %r39;        // qh offset

    // sm_w byte offset = 256*n + 64*c + 8*g (hi at +128)
    shl.b32 %r41, %r30, 8; shl.b32 %r42, %r31, 6; shl.b32 %r43, %r32, 3;
    add.u32 %r41, %r41, %r42; add.u32 %r41, %r41, %r43;
    cvt.u64.u32 %rd26, %r41;

    mov.f32 %c0,  0f00000000; mov.f32 %c1,  0f00000000; mov.f32 %c2,  0f00000000; mov.f32 %c3,  0f00000000;
    mov.f32 %c4,  0f00000000; mov.f32 %c5,  0f00000000; mov.f32 %c6,  0f00000000; mov.f32 %c7,  0f00000000;
    mov.f32 %c8,  0f00000000; mov.f32 %c9,  0f00000000; mov.f32 %c10, 0f00000000; mov.f32 %c11, 0f00000000;
    mov.f32 %c12, 0f00000000; mov.f32 %c13, 0f00000000; mov.f32 %c14, 0f00000000; mov.f32 %c15, 0f00000000;
    mov.f32 %c16, 0f00000000; mov.f32 %c17, 0f00000000; mov.f32 %c18, 0f00000000; mov.f32 %c19, 0f00000000;
    mov.f32 %c20, 0f00000000; mov.f32 %c21, 0f00000000; mov.f32 %c22, 0f00000000; mov.f32 %c23, 0f00000000;
    mov.f32 %c24, 0f00000000; mov.f32 %c25, 0f00000000; mov.f32 %c26, 0f00000000; mov.f32 %c27, 0f00000000;
    mov.f32 %c28, 0f00000000; mov.f32 %c29, 0f00000000; mov.f32 %c30, 0f00000000; mov.f32 %c31, 0f00000000;

    mov.u32 %r22, 0;
Q6TC_BLK_LOOP:
    setp.ge.u32 %p2, %r22, %r21;
    @%p2 bra Q6TC_DONE;

    mul.wide.u32 %rd21, %r22, 210;
    add.u64 %rd21, %rd14, %rd21;
    mul.wide.u32 %rd22, %r26, 528;
    add.u64 %rd22, %rd15, %rd22;
    add.u64 %rd22, %rd22, %rd26;

    mov.u32 %r37, 0;
Q6TC_UNPACK:
    setp.ge.u32 %p3, %r37, 16;
    @%p3 bra Q6TC_UNPACK_DONE;

    ld.global.nc.u16 %h0, [%rd21 + 208];
    cvt.f32.f16 %f16, %h0;
    add.u64 %rd23, %rd21, %rd18;
    ld.global.nc.s8 %rs0, [%rd23];      cvt.rn.f32.s32 %f17, %rs0; mul.f32 %f17, %f16, %f17;
    ld.global.nc.s8 %rs1, [%rd23 + 4];  cvt.rn.f32.s32 %f18, %rs1; mul.f32 %f18, %f16, %f18;

    add.u64 %rd23, %rd21, %rd19;
    ld.global.nc.u16 %r42, [%rd23];
    ld.global.nc.u16 %r43, [%rd23 + 2];
    shl.b32 %r43, %r43, 16; or.b32 %r42, %r42, %r43; // ql

    add.u64 %rd23, %rd21, %rd20;
    ld.global.nc.u16 %r44, [%rd23];
    ld.global.nc.u16 %r45, [%rd23 + 2];
    shl.b32 %r45, %r45, 16; or.b32 %r44, %r44, %r45; // qh

    shr.u32 %r46, %r44, %r35;
    and.b32 %r45, %r42, 15;           shl.b32 %r47, %r46, 4;  and.b32 %r47, %r47, 48; or.b32 %r45, %r45, %r47; sub.s32 %rs2, %r45, 32; cvt.rn.f32.s32 %f20, %rs2; mul.f32 %f20, %f20, %f17;
    shr.u32 %r45, %r42, 8;  and.b32 %r45, %r45, 15; shr.u32 %r47, %r46, 4;  and.b32 %r47, %r47, 48; or.b32 %r45, %r45, %r47; sub.s32 %rs2, %r45, 32; cvt.rn.f32.s32 %f21, %rs2; mul.f32 %f21, %f21, %f17;
    shr.u32 %r45, %r42, 16; and.b32 %r45, %r45, 15; shr.u32 %r47, %r46, 12; and.b32 %r47, %r47, 48; or.b32 %r45, %r45, %r47; sub.s32 %rs2, %r45, 32; cvt.rn.f32.s32 %f22, %rs2; mul.f32 %f22, %f22, %f17;
    shr.u32 %r45, %r42, 24; and.b32 %r45, %r45, 15; shr.u32 %r47, %r46, 20; and.b32 %r47, %r47, 48; or.b32 %r45, %r45, %r47; sub.s32 %rs2, %r45, 32; cvt.rn.f32.s32 %f23, %rs2; mul.f32 %f23, %f23, %f17;
    cvt.rn.bf16x2.f32 %r45, %f21, %f20; st.shared.u32 [%rd22 + 0], %r45;
    cvt.rn.bf16x2.f32 %r45, %f23, %f22; st.shared.u32 [%rd22 + 4], %r45;

    shr.u32 %r46, %r44, %r36;
    shr.u32 %r45, %r42, 4;  and.b32 %r45, %r45, 15; shl.b32 %r47, %r46, 4;  and.b32 %r47, %r47, 48; or.b32 %r45, %r45, %r47; sub.s32 %rs2, %r45, 32; cvt.rn.f32.s32 %f20, %rs2; mul.f32 %f20, %f20, %f18;
    shr.u32 %r45, %r42, 12; and.b32 %r45, %r45, 15; shr.u32 %r47, %r46, 4;  and.b32 %r47, %r47, 48; or.b32 %r45, %r45, %r47; sub.s32 %rs2, %r45, 32; cvt.rn.f32.s32 %f21, %rs2; mul.f32 %f21, %f21, %f18;
    shr.u32 %r45, %r42, 20; and.b32 %r45, %r45, 15; shr.u32 %r47, %r46, 12; and.b32 %r47, %r47, 48; or.b32 %r45, %r45, %r47; sub.s32 %rs2, %r45, 32; cvt.rn.f32.s32 %f22, %rs2; mul.f32 %f22, %f22, %f18;
    shr.u32 %r45, %r42, 28;                         shr.u32 %r47, %r46, 20; and.b32 %r47, %r47, 48; or.b32 %r45, %r45, %r47; sub.s32 %rs2, %r45, 32; cvt.rn.f32.s32 %f23, %rs2; mul.f32 %f23, %f23, %f18;
    cvt.rn.bf16x2.f32 %r45, %f21, %f20; st.shared.u32 [%rd22 + 128], %r45;
    cvt.rn.bf16x2.f32 %r45, %f23, %f22; st.shared.u32 [%rd22 + 132], %r45;

    add.u64 %rd21, %rd21, %rd13;
    add.u64 %rd22, %rd22, 528;
    add.u32 %r37, %r37, 1;
    bra Q6TC_UNPACK;

Q6TC_UNPACK_DONE:
    bar.sync 0;

    mov.u64 %rd7,  %rd16;
    add.u64 %rd8,  %rd16, 4224;
    add.u64 %rd9,  %rd16, 8448;
    add.u64 %rd10, %rd16, 12672;

    mov.u32 %r37, 0;
Q6TC_MMA:
    setp.ge.u32 %p4, %r37, 16;
    @%p4 bra Q6TC_MMA_DONE;

    ld.global.nc.v2.f32 {%f0,  %f1},  [%rd3];
    ld.global.nc.v2.f32 {%f2,  %f3},  [%rd3 + 32];
    ld.global.nc.v2.f32 {%f4,  %f5},  [%rd4];
    ld.global.nc.v2.f32 {%f6,  %f7},  [%rd4 + 32];
    ld.global.nc.v2.f32 {%f8,  %f9},  [%rd5];
    ld.global.nc.v2.f32 {%f10, %f11}, [%rd5 + 32];
    ld.global.nc.v2.f32 {%f12, %f13}, [%rd6];
    ld.global.nc.v2.f32 {%f14, %f15}, [%rd6 + 32];

    cvt.rn.bf16x2.f32 %a0, %f1,  %f0;
    cvt.rn.bf16x2.f32 %a1, %f5,  %f4;
    cvt.rn.bf16x2.f32 %a2, %f3,  %f2;
    cvt.rn.bf16x2.f32 %a3, %f7,  %f6;
    cvt.rn.bf16x2.f32 %a4, %f9,  %f8;
    cvt.rn.bf16x2.f32 %a5, %f13, %f12;
    cvt.rn.bf16x2.f32 %a6, %f11, %f10;
    cvt.rn.bf16x2.f32 %a7, %f15, %f14;

    ld.shared.u32 %b0, [%rd7];      ld.shared.u32 %b1, [%rd7  + 16];
    ld.shared.u32 %b2, [%rd8];      ld.shared.u32 %b3, [%rd8  + 16];
    ld.shared.u32 %b4, [%rd9];      ld.shared.u32 %b5, [%rd9  + 16];
    ld.shared.u32 %b6, [%rd10];     ld.shared.u32 %b7, [%rd10 + 16];

    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c0,  %c1,  %c2,  %c3},  {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%c0,  %c1,  %c2,  %c3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c4,  %c5,  %c6,  %c7},  {%a0, %a1, %a2, %a3}, {%b2, %b3}, {%c4,  %c5,  %c6,  %c7};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c8,  %c9,  %c10, %c11}, {%a0, %a1, %a2, %a3}, {%b4, %b5}, {%c8,  %c9,  %c10, %c11};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c12, %c13, %c14, %c15}, {%a0, %a1, %a2, %a3}, {%b6, %b7}, {%c12, %c13, %c14, %c15};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c16, %c17, %c18, %c19}, {%a4, %a5, %a6, %a7}, {%b0, %b1}, {%c16, %c17, %c18, %c19};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c20, %c21, %c22, %c23}, {%a4, %a5, %a6, %a7}, {%b2, %b3}, {%c20, %c21, %c22, %c23};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c24, %c25, %c26, %c27}, {%a4, %a5, %a6, %a7}, {%b4, %b5}, {%c24, %c25, %c26, %c27};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%c28, %c29, %c30, %c31}, {%a4, %a5, %a6, %a7}, {%b6, %b7}, {%c28, %c29, %c30, %c31};

    add.u64 %rd3,  %rd3,  64;
    add.u64 %rd4,  %rd4,  64;
    add.u64 %rd5,  %rd5,  64;
    add.u64 %rd6,  %rd6,  64;
    add.u64 %rd7,  %rd7,  32;
    add.u64 %rd8,  %rd8,  32;
    add.u64 %rd9,  %rd9,  32;
    add.u64 %rd10, %rd10, 32;
    add.u32 %r37,  %r37,  1;
    bra.uni Q6TC_MMA;

Q6TC_MMA_DONE:
    bar.sync 0;
    add.u32 %r22, %r22, 1;
    bra.uni Q6TC_BLK_LOOP;

Q6TC_DONE:
    add.u32 %r23, %r14, %r8;
    cvt.u64.u32 %rd24, %r23;

    setp.lt.u32 %p9, %r15, %r2; @!%p9 bra Q6TC_R1;
    mul.wide.u32 %rd25, %r15, %r0; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c0,  %c1}; st.global.v2.f32 [%rd25 + 32], {%c4,  %c5};
    st.global.v2.f32 [%rd25 + 64], {%c8,  %c9}; st.global.v2.f32 [%rd25 + 96], {%c12, %c13};
Q6TC_R1:
    setp.lt.u32 %p9, %r16, %r2; @!%p9 bra Q6TC_R2;
    mul.wide.u32 %rd25, %r16, %r0; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c2,  %c3}; st.global.v2.f32 [%rd25 + 32], {%c6,  %c7};
    st.global.v2.f32 [%rd25 + 64], {%c10, %c11}; st.global.v2.f32 [%rd25 + 96], {%c14, %c15};
Q6TC_R2:
    setp.lt.u32 %p9, %r17, %r2; @!%p9 bra Q6TC_R3;
    mul.wide.u32 %rd25, %r17, %r0; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c16, %c17}; st.global.v2.f32 [%rd25 + 32], {%c20, %c21};
    st.global.v2.f32 [%rd25 + 64], {%c24, %c25}; st.global.v2.f32 [%rd25 + 96], {%c28, %c29};
Q6TC_R3:
    setp.lt.u32 %p9, %r18, %r2; @!%p9 bra Q6TC_EXIT;
    mul.wide.u32 %rd25, %r18, %r0; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c18, %c19}; st.global.v2.f32 [%rd25 + 32], {%c22, %c23};
    st.global.v2.f32 [%rd25 + 64], {%c26, %c27}; st.global.v2.f32 [%rd25 + 96], {%c30, %c31};
Q6TC_EXIT:
    ret;
}
";

/// Declared PTX kernel entry names in [`TEXT`].
pub const ENTRIES: &[&str] = &[
    "nb_embed_q4k_f32",
    "nb_embed_q5k_f32",
    "nb_embed_q6k_f32",
    "nb_embed_q8_0_f32",
    "nb_embed_f16_f32",
    "nb_embed_bf16_f32",
    "nb_q4k_gemm_f32",
    "nb_q5k_gemm_f32",
    "nb_q6k_gemm_f32",
    "nb_q8_0_gemm_f32",
    "nb_f16_gemm_f32",
    "nb_bf16_gemm_f32",
    "nb_q4k_gemv_f32",
    "nb_q5k_gemv_f32",
    "nb_q6k_gemv_f32",
    "nb_q8_0_gemv_f32",
    "nb_q4k_gemv_swiglu_f32",
    "nb_q4k_gemm_tc_f32",
    "nb_q5k_gemm_tc_f32",
    "nb_q6k_gemm_tc_f32",
];
