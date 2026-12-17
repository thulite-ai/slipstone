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
//    Grid: (ceil(rows/4), 1, ceil(batch/8)), Block: (128, 1, 1)
//    4 warps/CTA, 1 row/warp, up to 8 tokens/slice. Weights loaded once.
// =============================================================================
.visible .entry nb_q4k_gemm_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .reg .pred %p<12>;
    .reg .b16 %h<2>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<48>;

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

    setp.eq.u32 %p2, %r9, 1;        // fast B=1
    setp.eq.u32 %p3, %r9, 8;        // fast B=8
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
    add.u64 %rd4, %rd0, %rd3;       // w_ptr for this row

    // x_base = x + (b0 * k + lane) * 4; x_stride_bytes = k * 4
    mul.wide.u32 %rd5, %r8, %r1;
    cvt.u64.u32 %rd6, %r5;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;       // x_ptr0 (lane offset included)
    mul.wide.u32 %rd7, %r1, 4;      // row_stride_x

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;

    mov.u32 %r11, 0;                // blk_idx
GQ4_LOOP:
    setp.ge.u32 %p11, %r11, %r10;
    @%p11 bra GQ4_REDUCE;

    // Load d, dmin and 3 scale words (uniform across warp -> L1 broadcast)
    ld.global.nc.u16 %h0, [%rd4];
    ld.global.nc.u16 %h1, [%rd4 + 2];
    cvt.f32.f16 %f8, %h0;           // d
    cvt.f32.f16 %f9, %h1;           // dmin
    ld.global.nc.u32 %r12, [%rd4 + 4];   // sc[0..4]
    ld.global.nc.u32 %r13, [%rd4 + 8];   // sc[4..8]
    ld.global.nc.u32 %r14, [%rd4 + 12];  // sc[8..12]

    // Unpack all 8 (d_sub, -m_sub) pairs:
    // j=0: s0 = r12&63, m0 = r13&63; s1 = (r12>>8)&63, m1 = (r13>>8)&63
    and.b32 %r15, %r12, 63; cvt.rn.f32.u32 %f10, %r15; mul.f32 %f10, %f8, %f10;
    and.b32 %r16, %r13, 63; cvt.rn.f32.u32 %f11, %r16; mul.f32 %f11, %f9, %f11; neg.f32 %f11, %f11;
    shr.u32 %r15, %r12, 8; and.b32 %r15, %r15, 63; cvt.rn.f32.u32 %f12, %r15; mul.f32 %f12, %f8, %f12;
    shr.u32 %r16, %r13, 8; and.b32 %r16, %r16, 63; cvt.rn.f32.u32 %f13, %r16; mul.f32 %f13, %f9, %f13; neg.f32 %f13, %f13;
    // j=1: s2, m2, s3, m3
    shr.u32 %r15, %r12, 16; and.b32 %r15, %r15, 63; cvt.rn.f32.u32 %f14, %r15; mul.f32 %f14, %f8, %f14;
    shr.u32 %r16, %r13, 16; and.b32 %r16, %r16, 63; cvt.rn.f32.u32 %f15, %r16; mul.f32 %f15, %f9, %f15; neg.f32 %f15, %f15;
    shr.u32 %r15, %r12, 24; and.b32 %r15, %r15, 63; cvt.rn.f32.u32 %f16, %r15; mul.f32 %f16, %f8, %f16;
    shr.u32 %r16, %r13, 24; and.b32 %r16, %r16, 63; cvt.rn.f32.u32 %f17, %r16; mul.f32 %f17, %f9, %f17; neg.f32 %f17, %f17;
    // j=2: s4 = (sc[8]&15)|((sc[0]>>6)<<4), m4 = (sc[8]>>4)&15|((sc[4]>>6)<<4)
    and.b32 %r15, %r14, 15; shr.u32 %r17, %r12, 2; and.b32 %r17, %r17, 48; or.b32 %r15, %r15, %r17;
    cvt.rn.f32.u32 %f18, %r15; mul.f32 %f18, %f8, %f18;
    shr.u32 %r16, %r14, 4; and.b32 %r16, %r16, 15; shr.u32 %r18, %r13, 2; and.b32 %r18, %r18, 48; or.b32 %r16, %r16, %r18;
    cvt.rn.f32.u32 %f19, %r16; mul.f32 %f19, %f9, %f19; neg.f32 %f19, %f19;
    // s5, m5 (sc[9], sc[1], sc[5])
    shr.u32 %r15, %r14, 8; and.b32 %r15, %r15, 15; shr.u32 %r17, %r12, 10; and.b32 %r17, %r17, 48; or.b32 %r15, %r15, %r17;
    cvt.rn.f32.u32 %f20, %r15; mul.f32 %f20, %f8, %f20;
    shr.u32 %r16, %r14, 12; and.b32 %r16, %r16, 15; shr.u32 %r18, %r13, 10; and.b32 %r18, %r18, 48; or.b32 %r16, %r16, %r18;
    cvt.rn.f32.u32 %f21, %r16; mul.f32 %f21, %f9, %f21; neg.f32 %f21, %f21;
    // j=3: s6, m6 (sc[10], sc[2], sc[6])
    shr.u32 %r15, %r14, 16; and.b32 %r15, %r15, 15; shr.u32 %r17, %r12, 18; and.b32 %r17, %r17, 48; or.b32 %r15, %r15, %r17;
    cvt.rn.f32.u32 %f22, %r15; mul.f32 %f22, %f8, %f22;
    shr.u32 %r16, %r14, 20; and.b32 %r16, %r16, 15; shr.u32 %r18, %r13, 18; and.b32 %r18, %r18, 48; or.b32 %r16, %r16, %r18;
    cvt.rn.f32.u32 %f23, %r16; mul.f32 %f23, %f9, %f23; neg.f32 %f23, %f23;
    // s7, m7 (sc[11], sc[3], sc[7])
    shr.u32 %r15, %r14, 24; and.b32 %r15, %r15, 15; shr.u32 %r17, %r12, 26; and.b32 %r17, %r17, 48; or.b32 %r15, %r15, %r17;
    cvt.rn.f32.u32 %f24, %r15; mul.f32 %f24, %f8, %f24;
    shr.u32 %r16, %r14, 28; and.b32 %r16, %r16, 15; shr.u32 %r18, %r13, 26; and.b32 %r18, %r18, 48; or.b32 %r16, %r16, %r18;
    cvt.rn.f32.u32 %f25, %r16; mul.f32 %f25, %f9, %f25; neg.f32 %f25, %f25;

    // Load 4 coalesced qs bytes for this lane: qs[l], qs[32+l], qs[64+l], qs[96+l]
    add.u32 %r19, %r5, 16;
    cvt.u64.u32 %rd8, %r19;
    add.u64 %rd8, %rd4, %rd8;
    ld.global.nc.u8 %r20, [%rd8];
    ld.global.nc.u8 %r21, [%rd8 + 32];
    ld.global.nc.u8 %r22, [%rd8 + 64];
    ld.global.nc.u8 %r23, [%rd8 + 96];

    // Dequantize all 8 weights for this lane into %f26..%f33
    and.b32 %r24, %r20, 15; cvt.rn.f32.u32 %f26, %r24; fma.rn.f32 %f26, %f10, %f26, %f11;
    shr.u32 %r24, %r20, 4;  cvt.rn.f32.u32 %f27, %r24; fma.rn.f32 %f27, %f12, %f27, %f13;
    and.b32 %r24, %r21, 15; cvt.rn.f32.u32 %f28, %r24; fma.rn.f32 %f28, %f14, %f28, %f15;
    shr.u32 %r24, %r21, 4;  cvt.rn.f32.u32 %f29, %r24; fma.rn.f32 %f29, %f16, %f29, %f17;
    and.b32 %r24, %r22, 15; cvt.rn.f32.u32 %f30, %r24; fma.rn.f32 %f30, %f18, %f30, %f19;
    shr.u32 %r24, %r22, 4;  cvt.rn.f32.u32 %f31, %r24; fma.rn.f32 %f31, %f20, %f31, %f21;
    and.b32 %r24, %r23, 15; cvt.rn.f32.u32 %f32, %r24; fma.rn.f32 %f32, %f22, %f32, %f23;
    shr.u32 %r24, %r23, 4;  cvt.rn.f32.u32 %f33, %r24; fma.rn.f32 %f33, %f24, %f33, %f25;

    // Multiply weights against token 0 (always active)
    ld.global.nc.f32 %f34, [%rd5];
    ld.global.nc.f32 %f35, [%rd5 + 128];
    ld.global.nc.f32 %f36, [%rd5 + 256];
    ld.global.nc.f32 %f37, [%rd5 + 384];
    ld.global.nc.f32 %f38, [%rd5 + 512];
    ld.global.nc.f32 %f39, [%rd5 + 640];
    ld.global.nc.f32 %f40, [%rd5 + 768];
    ld.global.nc.f32 %f41, [%rd5 + 896];
    fma.rn.f32 %f0, %f26, %f34, %f0;
    fma.rn.f32 %f0, %f27, %f35, %f0;
    fma.rn.f32 %f0, %f28, %f36, %f0;
    fma.rn.f32 %f0, %f29, %f37, %f0;
    fma.rn.f32 %f0, %f30, %f38, %f0;
    fma.rn.f32 %f0, %f31, %f39, %f0;
    fma.rn.f32 %f0, %f32, %f40, %f0;
    fma.rn.f32 %f0, %f33, %f41, %f0;
    @%p2 bra GQ4_NEXT;

    // Token 1..7 (uniform predicates across entire CTA)
    add.u64 %rd9, %rd5, %rd7;
    @!%p4 bra GQ4_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f1, %f26, %f34, %f1; fma.rn.f32 %f1, %f27, %f35, %f1;
    fma.rn.f32 %f1, %f28, %f36, %f1; fma.rn.f32 %f1, %f29, %f37, %f1;
    fma.rn.f32 %f1, %f30, %f38, %f1; fma.rn.f32 %f1, %f31, %f39, %f1;
    fma.rn.f32 %f1, %f32, %f40, %f1; fma.rn.f32 %f1, %f33, %f41, %f1;

    add.u64 %rd9, %rd9, %rd7;
    @!%p5 bra GQ4_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f2, %f26, %f34, %f2; fma.rn.f32 %f2, %f27, %f35, %f2;
    fma.rn.f32 %f2, %f28, %f36, %f2; fma.rn.f32 %f2, %f29, %f37, %f2;
    fma.rn.f32 %f2, %f30, %f38, %f2; fma.rn.f32 %f2, %f31, %f39, %f2;
    fma.rn.f32 %f2, %f32, %f40, %f2; fma.rn.f32 %f2, %f33, %f41, %f2;

    add.u64 %rd9, %rd9, %rd7;
    @!%p6 bra GQ4_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f3, %f26, %f34, %f3; fma.rn.f32 %f3, %f27, %f35, %f3;
    fma.rn.f32 %f3, %f28, %f36, %f3; fma.rn.f32 %f3, %f29, %f37, %f3;
    fma.rn.f32 %f3, %f30, %f38, %f3; fma.rn.f32 %f3, %f31, %f39, %f3;
    fma.rn.f32 %f3, %f32, %f40, %f3; fma.rn.f32 %f3, %f33, %f41, %f3;

    add.u64 %rd9, %rd9, %rd7;
    @!%p7 bra GQ4_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f4, %f26, %f34, %f4; fma.rn.f32 %f4, %f27, %f35, %f4;
    fma.rn.f32 %f4, %f28, %f36, %f4; fma.rn.f32 %f4, %f29, %f37, %f4;
    fma.rn.f32 %f4, %f30, %f38, %f4; fma.rn.f32 %f4, %f31, %f39, %f4;
    fma.rn.f32 %f4, %f32, %f40, %f4; fma.rn.f32 %f4, %f33, %f41, %f4;

    add.u64 %rd9, %rd9, %rd7;
    @!%p8 bra GQ4_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f5, %f26, %f34, %f5; fma.rn.f32 %f5, %f27, %f35, %f5;
    fma.rn.f32 %f5, %f28, %f36, %f5; fma.rn.f32 %f5, %f29, %f37, %f5;
    fma.rn.f32 %f5, %f30, %f38, %f5; fma.rn.f32 %f5, %f31, %f39, %f5;
    fma.rn.f32 %f5, %f32, %f40, %f5; fma.rn.f32 %f5, %f33, %f41, %f5;

    add.u64 %rd9, %rd9, %rd7;
    @!%p9 bra GQ4_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f6, %f26, %f34, %f6; fma.rn.f32 %f6, %f27, %f35, %f6;
    fma.rn.f32 %f6, %f28, %f36, %f6; fma.rn.f32 %f6, %f29, %f37, %f6;
    fma.rn.f32 %f6, %f30, %f38, %f6; fma.rn.f32 %f6, %f31, %f39, %f6;
    fma.rn.f32 %f6, %f32, %f40, %f6; fma.rn.f32 %f6, %f33, %f41, %f6;

    add.u64 %rd9, %rd9, %rd7;
    @!%p10 bra GQ4_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f7, %f26, %f34, %f7; fma.rn.f32 %f7, %f27, %f35, %f7;
    fma.rn.f32 %f7, %f28, %f36, %f7; fma.rn.f32 %f7, %f29, %f37, %f7;
    fma.rn.f32 %f7, %f30, %f38, %f7; fma.rn.f32 %f7, %f31, %f39, %f7;
    fma.rn.f32 %f7, %f32, %f40, %f7; fma.rn.f32 %f7, %f33, %f41, %f7;

GQ4_NEXT:
    add.u64 %rd4, %rd4, 144;
    add.u64 %rd5, %rd5, 1024;
    add.u32 %r11, %r11, 1;
    bra GQ4_LOOP;

GQ4_REDUCE:
    // Warp-reduce active accumulators and store from lane 0
    shfl.sync.bfly.b32 %f42, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f42;
    shfl.sync.bfly.b32 %f42, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f42;
    shfl.sync.bfly.b32 %f42, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f42;
    shfl.sync.bfly.b32 %f42, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f42;
    shfl.sync.bfly.b32 %f42, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f42;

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
    shfl.sync.bfly.b32 %f42, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f42;
    shfl.sync.bfly.b32 %f42, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f42;
    shfl.sync.bfly.b32 %f42, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f42;
    shfl.sync.bfly.b32 %f42, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f42;
    shfl.sync.bfly.b32 %f42, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f42;
    add.u64 %rd10, %rd10, %rd12;
    @%p11 st.global.f32 [%rd10], %f1;

    @!%p5 bra GQ4_EXIT;
    shfl.sync.bfly.b32 %f42, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f42;
    shfl.sync.bfly.b32 %f42, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f42;
    shfl.sync.bfly.b32 %f42, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f42;
    shfl.sync.bfly.b32 %f42, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f42;
    shfl.sync.bfly.b32 %f42, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f42;
    add.u64 %rd10, %rd10, %rd12;
    @%p11 st.global.f32 [%rd10], %f2;

    @!%p6 bra GQ4_EXIT;
    shfl.sync.bfly.b32 %f42, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f42;
    shfl.sync.bfly.b32 %f42, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f42;
    shfl.sync.bfly.b32 %f42, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f42;
    shfl.sync.bfly.b32 %f42, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f42;
    shfl.sync.bfly.b32 %f42, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f42;
    add.u64 %rd10, %rd10, %rd12;
    @%p11 st.global.f32 [%rd10], %f3;

    @!%p7 bra GQ4_EXIT;
    shfl.sync.bfly.b32 %f42, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f42;
    shfl.sync.bfly.b32 %f42, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f42;
    shfl.sync.bfly.b32 %f42, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f42;
    shfl.sync.bfly.b32 %f42, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f42;
    shfl.sync.bfly.b32 %f42, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f42;
    add.u64 %rd10, %rd10, %rd12;
    @%p11 st.global.f32 [%rd10], %f4;

    @!%p8 bra GQ4_EXIT;
    shfl.sync.bfly.b32 %f42, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f42;
    shfl.sync.bfly.b32 %f42, %f5, 8,  31, 0xffffffff; add.f32 %f5, %f5, %f42;
    shfl.sync.bfly.b32 %f42, %f5, 4,  31, 0xffffffff; add.f32 %f5, %f5, %f42;
    shfl.sync.bfly.b32 %f42, %f5, 2,  31, 0xffffffff; add.f32 %f5, %f5, %f42;
    shfl.sync.bfly.b32 %f42, %f5, 1,  31, 0xffffffff; add.f32 %f5, %f5, %f42;
    add.u64 %rd10, %rd10, %rd12;
    @%p11 st.global.f32 [%rd10], %f5;

    @!%p9 bra GQ4_EXIT;
    shfl.sync.bfly.b32 %f42, %f6, 16, 31, 0xffffffff; add.f32 %f6, %f6, %f42;
    shfl.sync.bfly.b32 %f42, %f6, 8,  31, 0xffffffff; add.f32 %f6, %f6, %f42;
    shfl.sync.bfly.b32 %f42, %f6, 4,  31, 0xffffffff; add.f32 %f6, %f6, %f42;
    shfl.sync.bfly.b32 %f42, %f6, 2,  31, 0xffffffff; add.f32 %f6, %f6, %f42;
    shfl.sync.bfly.b32 %f42, %f6, 1,  31, 0xffffffff; add.f32 %f6, %f6, %f42;
    add.u64 %rd10, %rd10, %rd12;
    @%p11 st.global.f32 [%rd10], %f6;

    @!%p10 bra GQ4_EXIT;
    shfl.sync.bfly.b32 %f42, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f42;
    shfl.sync.bfly.b32 %f42, %f7, 8,  31, 0xffffffff; add.f32 %f7, %f7, %f42;
    shfl.sync.bfly.b32 %f42, %f7, 4,  31, 0xffffffff; add.f32 %f7, %f7, %f42;
    shfl.sync.bfly.b32 %f42, %f7, 2,  31, 0xffffffff; add.f32 %f7, %f7, %f42;
    shfl.sync.bfly.b32 %f42, %f7, 1,  31, 0xffffffff; add.f32 %f7, %f7, %f42;
    add.u64 %rd10, %rd10, %rd12;
    @%p11 st.global.f32 [%rd10], %f7;
GQ4_EXIT:
    ret;
}

// =============================================================================
// 7. nb_q5k_gemm_f32(w, x, y, rows, k, batch)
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
    .reg .pred %p<12>;
    .reg .b16 %h<2>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<48>;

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

    mul.wide.u32 %rd5, %r8, %r1;
    cvt.u64.u32 %rd6, %r5;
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
    ld.global.nc.u32 %r12, [%rd4 + 4];
    ld.global.nc.u32 %r13, [%rd4 + 8];
    ld.global.nc.u32 %r14, [%rd4 + 12];

    and.b32 %r15, %r12, 63; cvt.rn.f32.u32 %f10, %r15; mul.f32 %f10, %f8, %f10;
    and.b32 %r16, %r13, 63; cvt.rn.f32.u32 %f11, %r16; mul.f32 %f11, %f9, %f11; neg.f32 %f11, %f11;
    shr.u32 %r15, %r12, 8; and.b32 %r15, %r15, 63; cvt.rn.f32.u32 %f12, %r15; mul.f32 %f12, %f8, %f12;
    shr.u32 %r16, %r13, 8; and.b32 %r16, %r16, 63; cvt.rn.f32.u32 %f13, %r16; mul.f32 %f13, %f9, %f13; neg.f32 %f13, %f13;
    shr.u32 %r15, %r12, 16; and.b32 %r15, %r15, 63; cvt.rn.f32.u32 %f14, %r15; mul.f32 %f14, %f8, %f14;
    shr.u32 %r16, %r13, 16; and.b32 %r16, %r16, 63; cvt.rn.f32.u32 %f15, %r16; mul.f32 %f15, %f9, %f15; neg.f32 %f15, %f15;
    shr.u32 %r15, %r12, 24; and.b32 %r15, %r15, 63; cvt.rn.f32.u32 %f16, %r15; mul.f32 %f16, %f8, %f16;
    shr.u32 %r16, %r13, 24; and.b32 %r16, %r16, 63; cvt.rn.f32.u32 %f17, %r16; mul.f32 %f17, %f9, %f17; neg.f32 %f17, %f17;
    and.b32 %r15, %r14, 15; shr.u32 %r17, %r12, 2; and.b32 %r17, %r17, 48; or.b32 %r15, %r15, %r17;
    cvt.rn.f32.u32 %f18, %r15; mul.f32 %f18, %f8, %f18;
    shr.u32 %r16, %r14, 4; and.b32 %r16, %r16, 15; shr.u32 %r18, %r13, 2; and.b32 %r18, %r18, 48; or.b32 %r16, %r16, %r18;
    cvt.rn.f32.u32 %f19, %r16; mul.f32 %f19, %f9, %f19; neg.f32 %f19, %f19;
    shr.u32 %r15, %r14, 8; and.b32 %r15, %r15, 15; shr.u32 %r17, %r12, 10; and.b32 %r17, %r17, 48; or.b32 %r15, %r15, %r17;
    cvt.rn.f32.u32 %f20, %r15; mul.f32 %f20, %f8, %f20;
    shr.u32 %r16, %r14, 12; and.b32 %r16, %r16, 15; shr.u32 %r18, %r13, 10; and.b32 %r18, %r18, 48; or.b32 %r16, %r16, %r18;
    cvt.rn.f32.u32 %f21, %r16; mul.f32 %f21, %f9, %f21; neg.f32 %f21, %f21;
    shr.u32 %r15, %r14, 16; and.b32 %r15, %r15, 15; shr.u32 %r17, %r12, 18; and.b32 %r17, %r17, 48; or.b32 %r15, %r15, %r17;
    cvt.rn.f32.u32 %f22, %r15; mul.f32 %f22, %f8, %f22;
    shr.u32 %r16, %r14, 20; and.b32 %r16, %r16, 15; shr.u32 %r18, %r13, 18; and.b32 %r18, %r18, 48; or.b32 %r16, %r16, %r18;
    cvt.rn.f32.u32 %f23, %r16; mul.f32 %f23, %f9, %f23; neg.f32 %f23, %f23;
    shr.u32 %r15, %r14, 24; and.b32 %r15, %r15, 15; shr.u32 %r17, %r12, 26; and.b32 %r17, %r17, 48; or.b32 %r15, %r15, %r17;
    cvt.rn.f32.u32 %f24, %r15; mul.f32 %f24, %f8, %f24;
    shr.u32 %r16, %r14, 28; and.b32 %r16, %r16, 15; shr.u32 %r18, %r13, 26; and.b32 %r18, %r18, 48; or.b32 %r16, %r16, %r18;
    cvt.rn.f32.u32 %f25, %r16; mul.f32 %f25, %f9, %f25; neg.f32 %f25, %f25;

    // Load qh[l] (offset 16) and qs[l, 32+l, 64+l, 96+l] (offset 48)
    add.u32 %r19, %r5, 16;
    cvt.u64.u32 %rd8, %r19;
    add.u64 %rd8, %rd4, %rd8;
    ld.global.nc.u8 %r25, [%rd8];       // qh[l]
    ld.global.nc.u8 %r20, [%rd8 + 32];  // qs[l]
    ld.global.nc.u8 %r21, [%rd8 + 64];  // qs[32+l]
    ld.global.nc.u8 %r22, [%rd8 + 96];  // qs[64+l]
    ld.global.nc.u8 %r23, [%rd8 + 128]; // qs[96+l]

    and.b32 %r24, %r20, 15; shl.b32 %r26, %r25, 4; and.b32 %r26, %r26, 16; add.u32 %r24, %r24, %r26; cvt.rn.f32.u32 %f26, %r24; fma.rn.f32 %f26, %f10, %f26, %f11;
    shr.u32 %r24, %r20, 4;  shl.b32 %r26, %r25, 3; and.b32 %r26, %r26, 16; add.u32 %r24, %r24, %r26; cvt.rn.f32.u32 %f27, %r24; fma.rn.f32 %f27, %f12, %f27, %f13;
    and.b32 %r24, %r21, 15; shl.b32 %r26, %r25, 2; and.b32 %r26, %r26, 16; add.u32 %r24, %r24, %r26; cvt.rn.f32.u32 %f28, %r24; fma.rn.f32 %f28, %f14, %f28, %f15;
    shr.u32 %r24, %r21, 4;  shl.b32 %r26, %r25, 1; and.b32 %r26, %r26, 16; add.u32 %r24, %r24, %r26; cvt.rn.f32.u32 %f29, %r24; fma.rn.f32 %f29, %f16, %f29, %f17;
    and.b32 %r24, %r22, 15; and.b32 %r26, %r25, 16;                        add.u32 %r24, %r24, %r26; cvt.rn.f32.u32 %f30, %r24; fma.rn.f32 %f30, %f18, %f30, %f19;
    shr.u32 %r24, %r22, 4;  shr.u32 %r26, %r25, 1; and.b32 %r26, %r26, 16; add.u32 %r24, %r24, %r26; cvt.rn.f32.u32 %f31, %r24; fma.rn.f32 %f31, %f20, %f31, %f21;
    and.b32 %r24, %r23, 15; shr.u32 %r26, %r25, 2; and.b32 %r26, %r26, 16; add.u32 %r24, %r24, %r26; cvt.rn.f32.u32 %f32, %r24; fma.rn.f32 %f32, %f22, %f32, %f23;
    shr.u32 %r24, %r23, 4;  shr.u32 %r26, %r25, 3; and.b32 %r26, %r26, 16; add.u32 %r24, %r24, %r26; cvt.rn.f32.u32 %f33, %r24; fma.rn.f32 %f33, %f24, %f33, %f25;

    ld.global.nc.f32 %f34, [%rd5];       ld.global.nc.f32 %f35, [%rd5 + 128];
    ld.global.nc.f32 %f36, [%rd5 + 256]; ld.global.nc.f32 %f37, [%rd5 + 384];
    ld.global.nc.f32 %f38, [%rd5 + 512]; ld.global.nc.f32 %f39, [%rd5 + 640];
    ld.global.nc.f32 %f40, [%rd5 + 768]; ld.global.nc.f32 %f41, [%rd5 + 896];
    fma.rn.f32 %f0, %f26, %f34, %f0; fma.rn.f32 %f0, %f27, %f35, %f0;
    fma.rn.f32 %f0, %f28, %f36, %f0; fma.rn.f32 %f0, %f29, %f37, %f0;
    fma.rn.f32 %f0, %f30, %f38, %f0; fma.rn.f32 %f0, %f31, %f39, %f0;
    fma.rn.f32 %f0, %f32, %f40, %f0; fma.rn.f32 %f0, %f33, %f41, %f0;
    @%p2 bra GQ5_NEXT;

    add.u64 %rd9, %rd5, %rd7;
    @!%p4 bra GQ5_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f1, %f26, %f34, %f1; fma.rn.f32 %f1, %f27, %f35, %f1;
    fma.rn.f32 %f1, %f28, %f36, %f1; fma.rn.f32 %f1, %f29, %f37, %f1;
    fma.rn.f32 %f1, %f30, %f38, %f1; fma.rn.f32 %f1, %f31, %f39, %f1;
    fma.rn.f32 %f1, %f32, %f40, %f1; fma.rn.f32 %f1, %f33, %f41, %f1;

    add.u64 %rd9, %rd9, %rd7;
    @!%p5 bra GQ5_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f2, %f26, %f34, %f2; fma.rn.f32 %f2, %f27, %f35, %f2;
    fma.rn.f32 %f2, %f28, %f36, %f2; fma.rn.f32 %f2, %f29, %f37, %f2;
    fma.rn.f32 %f2, %f30, %f38, %f2; fma.rn.f32 %f2, %f31, %f39, %f2;
    fma.rn.f32 %f2, %f32, %f40, %f2; fma.rn.f32 %f2, %f33, %f41, %f2;

    add.u64 %rd9, %rd9, %rd7;
    @!%p6 bra GQ5_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f3, %f26, %f34, %f3; fma.rn.f32 %f3, %f27, %f35, %f3;
    fma.rn.f32 %f3, %f28, %f36, %f3; fma.rn.f32 %f3, %f29, %f37, %f3;
    fma.rn.f32 %f3, %f30, %f38, %f3; fma.rn.f32 %f3, %f31, %f39, %f3;
    fma.rn.f32 %f3, %f32, %f40, %f3; fma.rn.f32 %f3, %f33, %f41, %f3;

    add.u64 %rd9, %rd9, %rd7;
    @!%p7 bra GQ5_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f4, %f26, %f34, %f4; fma.rn.f32 %f4, %f27, %f35, %f4;
    fma.rn.f32 %f4, %f28, %f36, %f4; fma.rn.f32 %f4, %f29, %f37, %f4;
    fma.rn.f32 %f4, %f30, %f38, %f4; fma.rn.f32 %f4, %f31, %f39, %f4;
    fma.rn.f32 %f4, %f32, %f40, %f4; fma.rn.f32 %f4, %f33, %f41, %f4;

    add.u64 %rd9, %rd9, %rd7;
    @!%p8 bra GQ5_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f5, %f26, %f34, %f5; fma.rn.f32 %f5, %f27, %f35, %f5;
    fma.rn.f32 %f5, %f28, %f36, %f5; fma.rn.f32 %f5, %f29, %f37, %f5;
    fma.rn.f32 %f5, %f30, %f38, %f5; fma.rn.f32 %f5, %f31, %f39, %f5;
    fma.rn.f32 %f5, %f32, %f40, %f5; fma.rn.f32 %f5, %f33, %f41, %f5;

    add.u64 %rd9, %rd9, %rd7;
    @!%p9 bra GQ5_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f6, %f26, %f34, %f6; fma.rn.f32 %f6, %f27, %f35, %f6;
    fma.rn.f32 %f6, %f28, %f36, %f6; fma.rn.f32 %f6, %f29, %f37, %f6;
    fma.rn.f32 %f6, %f30, %f38, %f6; fma.rn.f32 %f6, %f31, %f39, %f6;
    fma.rn.f32 %f6, %f32, %f40, %f6; fma.rn.f32 %f6, %f33, %f41, %f6;

    add.u64 %rd9, %rd9, %rd7;
    @!%p10 bra GQ5_NEXT;
    ld.global.nc.f32 %f34, [%rd9];       ld.global.nc.f32 %f35, [%rd9 + 128];
    ld.global.nc.f32 %f36, [%rd9 + 256]; ld.global.nc.f32 %f37, [%rd9 + 384];
    ld.global.nc.f32 %f38, [%rd9 + 512]; ld.global.nc.f32 %f39, [%rd9 + 640];
    ld.global.nc.f32 %f40, [%rd9 + 768]; ld.global.nc.f32 %f41, [%rd9 + 896];
    fma.rn.f32 %f7, %f26, %f34, %f7; fma.rn.f32 %f7, %f27, %f35, %f7;
    fma.rn.f32 %f7, %f28, %f36, %f7; fma.rn.f32 %f7, %f29, %f37, %f7;
    fma.rn.f32 %f7, %f30, %f38, %f7; fma.rn.f32 %f7, %f31, %f39, %f7;
    fma.rn.f32 %f7, %f32, %f40, %f7; fma.rn.f32 %f7, %f33, %f41, %f7;

GQ5_NEXT:
    add.u64 %rd4, %rd4, 176;
    add.u64 %rd5, %rd5, 1024;
    add.u32 %r11, %r11, 1;
    bra GQ5_LOOP;

GQ5_REDUCE:
    shfl.sync.bfly.b32 %f42, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f42;
    shfl.sync.bfly.b32 %f42, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f42;
    shfl.sync.bfly.b32 %f42, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f42;
    shfl.sync.bfly.b32 %f42, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f42;
    shfl.sync.bfly.b32 %f42, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f42;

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
    shfl.sync.bfly.b32 %f42, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f42;
    shfl.sync.bfly.b32 %f42, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f42;
    shfl.sync.bfly.b32 %f42, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f42;
    shfl.sync.bfly.b32 %f42, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f42;
    shfl.sync.bfly.b32 %f42, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f1;

    @!%p5 bra GQ5_EXIT;
    shfl.sync.bfly.b32 %f42, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f42;
    shfl.sync.bfly.b32 %f42, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f42;
    shfl.sync.bfly.b32 %f42, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f42;
    shfl.sync.bfly.b32 %f42, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f42;
    shfl.sync.bfly.b32 %f42, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f2;

    @!%p6 bra GQ5_EXIT;
    shfl.sync.bfly.b32 %f42, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f42;
    shfl.sync.bfly.b32 %f42, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f42;
    shfl.sync.bfly.b32 %f42, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f42;
    shfl.sync.bfly.b32 %f42, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f42;
    shfl.sync.bfly.b32 %f42, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f3;

    @!%p7 bra GQ5_EXIT;
    shfl.sync.bfly.b32 %f42, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f42;
    shfl.sync.bfly.b32 %f42, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f42;
    shfl.sync.bfly.b32 %f42, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f42;
    shfl.sync.bfly.b32 %f42, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f42;
    shfl.sync.bfly.b32 %f42, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f4;

    @!%p8 bra GQ5_EXIT;
    shfl.sync.bfly.b32 %f42, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f42;
    shfl.sync.bfly.b32 %f42, %f5, 8,  31, 0xffffffff; add.f32 %f5, %f5, %f42;
    shfl.sync.bfly.b32 %f42, %f5, 4,  31, 0xffffffff; add.f32 %f5, %f5, %f42;
    shfl.sync.bfly.b32 %f42, %f5, 2,  31, 0xffffffff; add.f32 %f5, %f5, %f42;
    shfl.sync.bfly.b32 %f42, %f5, 1,  31, 0xffffffff; add.f32 %f5, %f5, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f5;

    @!%p9 bra GQ5_EXIT;
    shfl.sync.bfly.b32 %f42, %f6, 16, 31, 0xffffffff; add.f32 %f6, %f6, %f42;
    shfl.sync.bfly.b32 %f42, %f6, 8,  31, 0xffffffff; add.f32 %f6, %f6, %f42;
    shfl.sync.bfly.b32 %f42, %f6, 4,  31, 0xffffffff; add.f32 %f6, %f6, %f42;
    shfl.sync.bfly.b32 %f42, %f6, 2,  31, 0xffffffff; add.f32 %f6, %f6, %f42;
    shfl.sync.bfly.b32 %f42, %f6, 1,  31, 0xffffffff; add.f32 %f6, %f6, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f6;

    @!%p10 bra GQ5_EXIT;
    shfl.sync.bfly.b32 %f42, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f42;
    shfl.sync.bfly.b32 %f42, %f7, 8,  31, 0xffffffff; add.f32 %f7, %f7, %f42;
    shfl.sync.bfly.b32 %f42, %f7, 4,  31, 0xffffffff; add.f32 %f7, %f7, %f42;
    shfl.sync.bfly.b32 %f42, %f7, 2,  31, 0xffffffff; add.f32 %f7, %f7, %f42;
    shfl.sync.bfly.b32 %f42, %f7, 1,  31, 0xffffffff; add.f32 %f7, %f7, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f7;
GQ5_EXIT:
    ret;
}

// =============================================================================
// 8. nb_q6k_gemm_f32(w, x, y, rows, k, batch)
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
    .reg .b32 %r<36>;
    .reg .b32 %rs<16>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<46>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;           // l in 0..31
    shr.u32 %r12, %r5, 4;           // is = l / 16 in 0..1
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

    shr.u32 %r10, %r1, 8;           // nb = k / 256
    mul.wide.u32 %rd3, %r7, %r10;
    mul.lo.u64 %rd3, %rd3, 210;
    add.u64 %rd4, %rd0, %rd3;

    mul.wide.u32 %rd5, %r8, %r1;
    cvt.u64.u32 %rd6, %r5;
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

    // Load 8 signed scales for this lane's `is`: sc[is + {0,2,4,6,8,10,12,14}]
    add.u32 %r13, %r12, 192;
    cvt.u64.u32 %rd8, %r13;
    add.u64 %rd8, %rd4, %rd8;
    ld.global.nc.s8 %rs0, [%rd8];      cvt.rn.f32.s32 %f10, %rs0; mul.f32 %f10, %f8, %f10;
    ld.global.nc.s8 %rs1, [%rd8 + 2];  cvt.rn.f32.s32 %f11, %rs1; mul.f32 %f11, %f8, %f11;
    ld.global.nc.s8 %rs2, [%rd8 + 4];  cvt.rn.f32.s32 %f12, %rs2; mul.f32 %f12, %f8, %f12;
    ld.global.nc.s8 %rs3, [%rd8 + 6];  cvt.rn.f32.s32 %f13, %rs3; mul.f32 %f13, %f8, %f13;
    ld.global.nc.s8 %rs4, [%rd8 + 8];  cvt.rn.f32.s32 %f14, %rs4; mul.f32 %f14, %f8, %f14;
    ld.global.nc.s8 %rs5, [%rd8 + 10]; cvt.rn.f32.s32 %f15, %rs5; mul.f32 %f15, %f8, %f15;
    ld.global.nc.s8 %rs6, [%rd8 + 12]; cvt.rn.f32.s32 %f16, %rs6; mul.f32 %f16, %f8, %f16;
    ld.global.nc.s8 %rs7, [%rd8 + 14]; cvt.rn.f32.s32 %f17, %rs7; mul.f32 %f17, %f8, %f17;

    // Load coalesced ql[l, 32+l, 64+l, 96+l] and qh[128+l, 160+l]
    cvt.u64.u32 %rd8, %r5;
    add.u64 %rd8, %rd4, %rd8;
    ld.global.nc.u8 %r14, [%rd8];        // ql[l]      (n=0 a)
    ld.global.nc.u8 %r15, [%rd8 + 32];   // ql[32+l]   (n=0 c)
    ld.global.nc.u8 %r16, [%rd8 + 64];   // ql[64+l]   (n=1 a)
    ld.global.nc.u8 %r17, [%rd8 + 96];   // ql[96+l]   (n=1 c)
    ld.global.nc.u8 %r18, [%rd8 + 128];  // qh[l]      (n=0 h)
    ld.global.nc.u8 %r19, [%rd8 + 160];  // qh[32+l]   (n=1 h)

    // Dequant 8 weights into %f20..%f27 (indices l, 32+l, 64+l, 96+l, 128+l, 160+l, 192+l, 224+l)
    and.b32 %r20, %r14, 15; and.b32 %r21, %r18, 3;  shl.b32 %r21, %r21, 4; or.b32 %r20, %r20, %r21; sub.s32 %rs8, %r20, 32; cvt.rn.f32.s32 %f20, %rs8; mul.f32 %f20, %f20, %f10;
    and.b32 %r20, %r15, 15; shr.u32 %r21, %r18, 2;  and.b32 %r21, %r21, 3; shl.b32 %r21, %r21, 4; or.b32 %r20, %r20, %r21; sub.s32 %rs8, %r20, 32; cvt.rn.f32.s32 %f21, %rs8; mul.f32 %f21, %f21, %f11;
    shr.u32 %r20, %r14, 4;  shr.u32 %r21, %r18, 4;  and.b32 %r21, %r21, 3; shl.b32 %r21, %r21, 4; or.b32 %r20, %r20, %r21; sub.s32 %rs8, %r20, 32; cvt.rn.f32.s32 %f22, %rs8; mul.f32 %f22, %f22, %f12;
    shr.u32 %r20, %r15, 4;  shr.u32 %r21, %r18, 6;  and.b32 %r21, %r21, 3; shl.b32 %r21, %r21, 4; or.b32 %r20, %r20, %r21; sub.s32 %rs8, %r20, 32; cvt.rn.f32.s32 %f23, %rs8; mul.f32 %f23, %f23, %f13;
    and.b32 %r20, %r16, 15; and.b32 %r21, %r19, 3;  shl.b32 %r21, %r21, 4; or.b32 %r20, %r20, %r21; sub.s32 %rs8, %r20, 32; cvt.rn.f32.s32 %f24, %rs8; mul.f32 %f24, %f24, %f14;
    and.b32 %r20, %r17, 15; shr.u32 %r21, %r19, 2;  and.b32 %r21, %r21, 3; shl.b32 %r21, %r21, 4; or.b32 %r20, %r20, %r21; sub.s32 %rs8, %r20, 32; cvt.rn.f32.s32 %f25, %rs8; mul.f32 %f25, %f25, %f15;
    shr.u32 %r20, %r16, 4;  shr.u32 %r21, %r19, 4;  and.b32 %r21, %r21, 3; shl.b32 %r21, %r21, 4; or.b32 %r20, %r20, %r21; sub.s32 %rs8, %r20, 32; cvt.rn.f32.s32 %f26, %rs8; mul.f32 %f26, %f26, %f16;
    shr.u32 %r20, %r17, 4;  shr.u32 %r21, %r19, 6;  and.b32 %r21, %r21, 3; shl.b32 %r21, %r21, 4; or.b32 %r20, %r20, %r21; sub.s32 %rs8, %r20, 32; cvt.rn.f32.s32 %f27, %rs8; mul.f32 %f27, %f27, %f17;

    ld.global.nc.f32 %f30, [%rd5];       ld.global.nc.f32 %f31, [%rd5 + 128];
    ld.global.nc.f32 %f32, [%rd5 + 256]; ld.global.nc.f32 %f33, [%rd5 + 384];
    ld.global.nc.f32 %f34, [%rd5 + 512]; ld.global.nc.f32 %f35, [%rd5 + 640];
    ld.global.nc.f32 %f36, [%rd5 + 768]; ld.global.nc.f32 %f37, [%rd5 + 896];
    fma.rn.f32 %f0, %f20, %f30, %f0; fma.rn.f32 %f0, %f21, %f31, %f0;
    fma.rn.f32 %f0, %f22, %f32, %f0; fma.rn.f32 %f0, %f23, %f33, %f0;
    fma.rn.f32 %f0, %f24, %f34, %f0; fma.rn.f32 %f0, %f25, %f35, %f0;
    fma.rn.f32 %f0, %f26, %f36, %f0; fma.rn.f32 %f0, %f27, %f37, %f0;
    @%p2 bra GQ6_NEXT;

    add.u64 %rd9, %rd5, %rd7;
    @!%p4 bra GQ6_NEXT;
    ld.global.nc.f32 %f30, [%rd9];       ld.global.nc.f32 %f31, [%rd9 + 128];
    ld.global.nc.f32 %f32, [%rd9 + 256]; ld.global.nc.f32 %f33, [%rd9 + 384];
    ld.global.nc.f32 %f34, [%rd9 + 512]; ld.global.nc.f32 %f35, [%rd9 + 640];
    ld.global.nc.f32 %f36, [%rd9 + 768]; ld.global.nc.f32 %f37, [%rd9 + 896];
    fma.rn.f32 %f1, %f20, %f30, %f1; fma.rn.f32 %f1, %f21, %f31, %f1;
    fma.rn.f32 %f1, %f22, %f32, %f1; fma.rn.f32 %f1, %f23, %f33, %f1;
    fma.rn.f32 %f1, %f24, %f34, %f1; fma.rn.f32 %f1, %f25, %f35, %f1;
    fma.rn.f32 %f1, %f26, %f36, %f1; fma.rn.f32 %f1, %f27, %f37, %f1;

    add.u64 %rd9, %rd9, %rd7;
    @!%p5 bra GQ6_NEXT;
    ld.global.nc.f32 %f30, [%rd9];       ld.global.nc.f32 %f31, [%rd9 + 128];
    ld.global.nc.f32 %f32, [%rd9 + 256]; ld.global.nc.f32 %f33, [%rd9 + 384];
    ld.global.nc.f32 %f34, [%rd9 + 512]; ld.global.nc.f32 %f35, [%rd9 + 640];
    ld.global.nc.f32 %f36, [%rd9 + 768]; ld.global.nc.f32 %f37, [%rd9 + 896];
    fma.rn.f32 %f2, %f20, %f30, %f2; fma.rn.f32 %f2, %f21, %f31, %f2;
    fma.rn.f32 %f2, %f22, %f32, %f2; fma.rn.f32 %f2, %f23, %f33, %f2;
    fma.rn.f32 %f2, %f24, %f34, %f2; fma.rn.f32 %f2, %f25, %f35, %f2;
    fma.rn.f32 %f2, %f26, %f36, %f2; fma.rn.f32 %f2, %f27, %f37, %f2;

    add.u64 %rd9, %rd9, %rd7;
    @!%p6 bra GQ6_NEXT;
    ld.global.nc.f32 %f30, [%rd9];       ld.global.nc.f32 %f31, [%rd9 + 128];
    ld.global.nc.f32 %f32, [%rd9 + 256]; ld.global.nc.f32 %f33, [%rd9 + 384];
    ld.global.nc.f32 %f34, [%rd9 + 512]; ld.global.nc.f32 %f35, [%rd9 + 640];
    ld.global.nc.f32 %f36, [%rd9 + 768]; ld.global.nc.f32 %f37, [%rd9 + 896];
    fma.rn.f32 %f3, %f20, %f30, %f3; fma.rn.f32 %f3, %f21, %f31, %f3;
    fma.rn.f32 %f3, %f22, %f32, %f3; fma.rn.f32 %f3, %f23, %f33, %f3;
    fma.rn.f32 %f3, %f24, %f34, %f3; fma.rn.f32 %f3, %f25, %f35, %f3;
    fma.rn.f32 %f3, %f26, %f36, %f3; fma.rn.f32 %f3, %f27, %f37, %f3;

    add.u64 %rd9, %rd9, %rd7;
    @!%p7 bra GQ6_NEXT;
    ld.global.nc.f32 %f30, [%rd9];       ld.global.nc.f32 %f31, [%rd9 + 128];
    ld.global.nc.f32 %f32, [%rd9 + 256]; ld.global.nc.f32 %f33, [%rd9 + 384];
    ld.global.nc.f32 %f34, [%rd9 + 512]; ld.global.nc.f32 %f35, [%rd9 + 640];
    ld.global.nc.f32 %f36, [%rd9 + 768]; ld.global.nc.f32 %f37, [%rd9 + 896];
    fma.rn.f32 %f4, %f20, %f30, %f4; fma.rn.f32 %f4, %f21, %f31, %f4;
    fma.rn.f32 %f4, %f22, %f32, %f4; fma.rn.f32 %f4, %f23, %f33, %f4;
    fma.rn.f32 %f4, %f24, %f34, %f4; fma.rn.f32 %f4, %f25, %f35, %f4;
    fma.rn.f32 %f4, %f26, %f36, %f4; fma.rn.f32 %f4, %f27, %f37, %f4;

    add.u64 %rd9, %rd9, %rd7;
    @!%p8 bra GQ6_NEXT;
    ld.global.nc.f32 %f30, [%rd9];       ld.global.nc.f32 %f31, [%rd9 + 128];
    ld.global.nc.f32 %f32, [%rd9 + 256]; ld.global.nc.f32 %f33, [%rd9 + 384];
    ld.global.nc.f32 %f34, [%rd9 + 512]; ld.global.nc.f32 %f35, [%rd9 + 640];
    ld.global.nc.f32 %f36, [%rd9 + 768]; ld.global.nc.f32 %f37, [%rd9 + 896];
    fma.rn.f32 %f5, %f20, %f30, %f5; fma.rn.f32 %f5, %f21, %f31, %f5;
    fma.rn.f32 %f5, %f22, %f32, %f5; fma.rn.f32 %f5, %f23, %f33, %f5;
    fma.rn.f32 %f5, %f24, %f34, %f5; fma.rn.f32 %f5, %f25, %f35, %f5;
    fma.rn.f32 %f5, %f26, %f36, %f5; fma.rn.f32 %f5, %f27, %f37, %f5;

    add.u64 %rd9, %rd9, %rd7;
    @!%p9 bra GQ6_NEXT;
    ld.global.nc.f32 %f30, [%rd9];       ld.global.nc.f32 %f31, [%rd9 + 128];
    ld.global.nc.f32 %f32, [%rd9 + 256]; ld.global.nc.f32 %f33, [%rd9 + 384];
    ld.global.nc.f32 %f34, [%rd9 + 512]; ld.global.nc.f32 %f35, [%rd9 + 640];
    ld.global.nc.f32 %f36, [%rd9 + 768]; ld.global.nc.f32 %f37, [%rd9 + 896];
    fma.rn.f32 %f6, %f20, %f30, %f6; fma.rn.f32 %f6, %f21, %f31, %f6;
    fma.rn.f32 %f6, %f22, %f32, %f6; fma.rn.f32 %f6, %f23, %f33, %f6;
    fma.rn.f32 %f6, %f24, %f34, %f6; fma.rn.f32 %f6, %f25, %f35, %f6;
    fma.rn.f32 %f6, %f26, %f36, %f6; fma.rn.f32 %f6, %f27, %f37, %f6;

    add.u64 %rd9, %rd9, %rd7;
    @!%p10 bra GQ6_NEXT;
    ld.global.nc.f32 %f30, [%rd9];       ld.global.nc.f32 %f31, [%rd9 + 128];
    ld.global.nc.f32 %f32, [%rd9 + 256]; ld.global.nc.f32 %f33, [%rd9 + 384];
    ld.global.nc.f32 %f34, [%rd9 + 512]; ld.global.nc.f32 %f35, [%rd9 + 640];
    ld.global.nc.f32 %f36, [%rd9 + 768]; ld.global.nc.f32 %f37, [%rd9 + 896];
    fma.rn.f32 %f7, %f20, %f30, %f7; fma.rn.f32 %f7, %f21, %f31, %f7;
    fma.rn.f32 %f7, %f22, %f32, %f7; fma.rn.f32 %f7, %f23, %f33, %f7;
    fma.rn.f32 %f7, %f24, %f34, %f7; fma.rn.f32 %f7, %f25, %f35, %f7;
    fma.rn.f32 %f7, %f26, %f36, %f7; fma.rn.f32 %f7, %f27, %f37, %f7;

GQ6_NEXT:
    add.u64 %rd4, %rd4, 210;
    add.u64 %rd5, %rd5, 1024;
    add.u32 %r11, %r11, 1;
    bra GQ6_LOOP;

GQ6_REDUCE:
    shfl.sync.bfly.b32 %f42, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f42;
    shfl.sync.bfly.b32 %f42, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f42;
    shfl.sync.bfly.b32 %f42, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f42;
    shfl.sync.bfly.b32 %f42, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f42;
    shfl.sync.bfly.b32 %f42, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f42;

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
    shfl.sync.bfly.b32 %f42, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f42;
    shfl.sync.bfly.b32 %f42, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f42;
    shfl.sync.bfly.b32 %f42, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f42;
    shfl.sync.bfly.b32 %f42, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f42;
    shfl.sync.bfly.b32 %f42, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f1;

    @!%p5 bra GQ6_EXIT;
    shfl.sync.bfly.b32 %f42, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f42;
    shfl.sync.bfly.b32 %f42, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f42;
    shfl.sync.bfly.b32 %f42, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f42;
    shfl.sync.bfly.b32 %f42, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f42;
    shfl.sync.bfly.b32 %f42, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f2;

    @!%p6 bra GQ6_EXIT;
    shfl.sync.bfly.b32 %f42, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f42;
    shfl.sync.bfly.b32 %f42, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f42;
    shfl.sync.bfly.b32 %f42, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f42;
    shfl.sync.bfly.b32 %f42, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f42;
    shfl.sync.bfly.b32 %f42, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f3;

    @!%p7 bra GQ6_EXIT;
    shfl.sync.bfly.b32 %f42, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f42;
    shfl.sync.bfly.b32 %f42, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f42;
    shfl.sync.bfly.b32 %f42, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f42;
    shfl.sync.bfly.b32 %f42, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f42;
    shfl.sync.bfly.b32 %f42, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f4;

    @!%p8 bra GQ6_EXIT;
    shfl.sync.bfly.b32 %f42, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f42;
    shfl.sync.bfly.b32 %f42, %f5, 8,  31, 0xffffffff; add.f32 %f5, %f5, %f42;
    shfl.sync.bfly.b32 %f42, %f5, 4,  31, 0xffffffff; add.f32 %f5, %f5, %f42;
    shfl.sync.bfly.b32 %f42, %f5, 2,  31, 0xffffffff; add.f32 %f5, %f5, %f42;
    shfl.sync.bfly.b32 %f42, %f5, 1,  31, 0xffffffff; add.f32 %f5, %f5, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f5;

    @!%p9 bra GQ6_EXIT;
    shfl.sync.bfly.b32 %f42, %f6, 16, 31, 0xffffffff; add.f32 %f6, %f6, %f42;
    shfl.sync.bfly.b32 %f42, %f6, 8,  31, 0xffffffff; add.f32 %f6, %f6, %f42;
    shfl.sync.bfly.b32 %f42, %f6, 4,  31, 0xffffffff; add.f32 %f6, %f6, %f42;
    shfl.sync.bfly.b32 %f42, %f6, 2,  31, 0xffffffff; add.f32 %f6, %f6, %f42;
    shfl.sync.bfly.b32 %f42, %f6, 1,  31, 0xffffffff; add.f32 %f6, %f6, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f6;

    @!%p10 bra GQ6_EXIT;
    shfl.sync.bfly.b32 %f42, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f42;
    shfl.sync.bfly.b32 %f42, %f7, 8,  31, 0xffffffff; add.f32 %f7, %f7, %f42;
    shfl.sync.bfly.b32 %f42, %f7, 4,  31, 0xffffffff; add.f32 %f7, %f7, %f42;
    shfl.sync.bfly.b32 %f42, %f7, 2,  31, 0xffffffff; add.f32 %f7, %f7, %f42;
    shfl.sync.bfly.b32 %f42, %f7, 1,  31, 0xffffffff; add.f32 %f7, %f7, %f42;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f7;
GQ6_EXIT:
    ret;
}

// =============================================================================
// 9. nb_q8_0_gemm_f32(w, x, y, rows, k, batch)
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
    .reg .b32 %r<16>;
    .reg .b32 %rs<2>;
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
    mul.wide.u32 %rd3, %r7, %r10;
    mul.lo.u64 %rd3, %rd3, 34;
    add.u64 %rd4, %rd0, %rd3;

    mul.wide.u32 %rd5, %r8, %r1;
    cvt.u64.u32 %rd6, %r5;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd7, %r1, 4;

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;

    add.u32 %r12, %r5, 2;
    cvt.u64.u32 %rd13, %r12;
    mov.u32 %r11, 0;
GQ8_LOOP:
    setp.ge.u32 %p11, %r11, %r10;
    @%p11 bra GQ8_REDUCE;

    ld.global.nc.u16 %h0, [%rd4];
    cvt.f32.f16 %f8, %h0;
    add.u64 %rd8, %rd4, %rd13;
    ld.global.nc.s8 %rs0, [%rd8];
    cvt.rn.f32.s32 %f9, %rs0;
    mul.f32 %f9, %f8, %f9;          // w

    ld.global.nc.f32 %f10, [%rd5];
    fma.rn.f32 %f0, %f9, %f10, %f0;
    @%p2 bra GQ8_NEXT;

    add.u64 %rd9, %rd5, %rd7;
    @!%p4 bra GQ8_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f1, %f9, %f10, %f1;
    add.u64 %rd9, %rd9, %rd7;
    @!%p5 bra GQ8_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f2, %f9, %f10, %f2;
    add.u64 %rd9, %rd9, %rd7;
    @!%p6 bra GQ8_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f3, %f9, %f10, %f3;
    add.u64 %rd9, %rd9, %rd7;
    @!%p7 bra GQ8_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f4, %f9, %f10, %f4;
    add.u64 %rd9, %rd9, %rd7;
    @!%p8 bra GQ8_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f5, %f9, %f10, %f5;
    add.u64 %rd9, %rd9, %rd7;
    @!%p9 bra GQ8_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f6, %f9, %f10, %f6;
    add.u64 %rd9, %rd9, %rd7;
    @!%p10 bra GQ8_NEXT; ld.global.nc.f32 %f10, [%rd9]; fma.rn.f32 %f7, %f9, %f10, %f7;

GQ8_NEXT:
    add.u64 %rd4, %rd4, 34;
    add.u64 %rd5, %rd5, 128;
    add.u32 %r11, %r11, 1;
    bra GQ8_LOOP;

GQ8_REDUCE:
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
    @%p2 bra GQ8_EXIT;

    @!%p4 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f11, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f1;

    @!%p5 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f11, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f2;

    @!%p6 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f11, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f3;

    @!%p7 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f11, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f11;
    shfl.sync.bfly.b32 %f11, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f11;
    shfl.sync.bfly.b32 %f11, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f11;
    shfl.sync.bfly.b32 %f11, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f11;
    shfl.sync.bfly.b32 %f11, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f4;

    @!%p8 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f11, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f11;
    shfl.sync.bfly.b32 %f11, %f5, 8,  31, 0xffffffff; add.f32 %f5, %f5, %f11;
    shfl.sync.bfly.b32 %f11, %f5, 4,  31, 0xffffffff; add.f32 %f5, %f5, %f11;
    shfl.sync.bfly.b32 %f11, %f5, 2,  31, 0xffffffff; add.f32 %f5, %f5, %f11;
    shfl.sync.bfly.b32 %f11, %f5, 1,  31, 0xffffffff; add.f32 %f5, %f5, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f5;

    @!%p9 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f11, %f6, 16, 31, 0xffffffff; add.f32 %f6, %f6, %f11;
    shfl.sync.bfly.b32 %f11, %f6, 8,  31, 0xffffffff; add.f32 %f6, %f6, %f11;
    shfl.sync.bfly.b32 %f11, %f6, 4,  31, 0xffffffff; add.f32 %f6, %f6, %f11;
    shfl.sync.bfly.b32 %f11, %f6, 2,  31, 0xffffffff; add.f32 %f6, %f6, %f11;
    shfl.sync.bfly.b32 %f11, %f6, 1,  31, 0xffffffff; add.f32 %f6, %f6, %f11;
    add.u64 %rd10, %rd10, %rd12; @%p11 st.global.f32 [%rd10], %f6;

    @!%p10 bra GQ8_EXIT;
    shfl.sync.bfly.b32 %f11, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f11;
    shfl.sync.bfly.b32 %f11, %f7, 8,  31, 0xffffffff; add.f32 %f7, %f7, %f11;
    shfl.sync.bfly.b32 %f11, %f7, 4,  31, 0xffffffff; add.f32 %f7, %f7, %f11;
    shfl.sync.bfly.b32 %f11, %f7, 2,  31, 0xffffffff; add.f32 %f7, %f7, %f11;
    shfl.sync.bfly.b32 %f11, %f7, 1,  31, 0xffffffff; add.f32 %f7, %f7, %f11;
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
];
