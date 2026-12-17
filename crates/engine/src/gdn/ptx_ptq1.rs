//! Direct PTX ISA 7.8 (`sm_80` / Blackwell JIT-compiled) kernels for
//! **`Ternary-Bonsai-2.5-27B`**:
//! - `fwht_1024_sign_f32`: normalized Sylvester `FWHT_1024` + explicit signs +
//!   optional `gdn_v_grouped` (`[3, 16, 128] -> [16, 3, 128]`) permutation
//! - `ptq1_0_gemv_b_f32`: warp-parallel `PTQ1_0` (`QK=128`, `28 B/block`)
//!   ternary GEMV for `batch = 1..=4` tokens reading weights once per block
//! - `q4_0_gemv_b_f32`: warp-parallel `Q4_0` (`QK=32`, `18 B/block`) GEMV
//!   for `batch = 1..=4` tokens (MTP draft layer `blk.64`)
//! - `bonsai_rmsnorm_f32`, `bonsai_swiglu_f32`, `bonsai_add_f32`
#![forbid(unsafe_code)]

use core::ffi::CStr;

/// Complete PTX text compiled by the CUDA driver JIT via `ApprovedPtx`.
pub const TEXT: &CStr = c".version 7.8
.target sm_80
.address_size 64

// -----------------------------------------------------------------------------
// 1. fwht_1024_sign_f32
//    Grid: (k / 1024, batch, 1), Block: (256, 1, 1)
//    mode = 0: forward  (x * signs -> FWHT_1024 * 1/32)
//    mode = 1: inverse  (FWHT_1024 * 1/32 -> * signs)
//    mode = 2: forward with gdn_v_grouped perm on width 6144 ([3, 16, 128] -> [16, 3, 128])
// -----------------------------------------------------------------------------
.visible .entry fwht_1024_sign_f32(
    .param .u64 p_x,
    .param .u64 p_signs,
    .param .u64 p_out,
    .param .u32 p_k,
    .param .u32 p_batch,
    .param .u32 p_mode
) {
    .shared .align 16 .f32 smem[1024];
    .reg .u64 %rd<16>;
    .reg .u32 %r<32>;
    .reg .f32 %f<16>;
    .reg .pred %p<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_signs];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_k];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r2, [p_mode];

    mov.u32 %r3, %ctaid.x;      // chunk index in 0..(k/1024)
    mov.u32 %r4, %ctaid.y;      // batch index in 0..batch
    mov.u32 %r5, %tid.x;        // thread index in 0..256

    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra FWHT_EXIT;

    // chunk_base = chunk * 1024, row_base = batch_idx * k
    shl.b32 %r6, %r3, 10;
    mul.lo.u32 %r7, %r4, %r0;

    setp.eq.u32 %p1, %r2, 1;    // is_inverse
    setp.eq.u32 %p2, %r2, 2;    // is_gdn_perm

    // Load 4 elements per thread into smem[r5 + q*256]
    mov.u32 %r8, 0;
FWHT_LOAD_LOOP:
    setp.ge.u32 %p3, %r8, 4;
    @%p3 bra FWHT_LOAD_DONE;
    shl.b32 %r9, %r8, 8;
    add.u32 %r9, %r9, %r5;      // local idx in 0..1024
    add.u32 %r10, %r6, %r9;     // dst/sign col in 0..k

    // Compute source col: if mode==2, map grouped [k_idx=0..16, r_idx=0..3, hd=0..128]
    // from tiled [r_idx=0..3, k_idx=0..16, hd=0..128]
    mov.u32 %r11, %r10;
    @!%p2 bra FWHT_NO_PERM;
    shr.u32 %r12, %r10, 7;      // head_dst = col / 128 in 0..48
    and.b32 %r13, %r10, 127;    // hd = col % 128
    // k_idx = head_dst / 3, r_idx = head_dst % 3
    // Fast exact div by 3 for 0..47: (head_dst * 43) >> 7 (43/128 = 0.3359375; exact for 0..47!)
    mul.lo.u32 %r14, %r12, 43;
    shr.u32 %r14, %r14, 7;      // k_idx in 0..15
    mul.lo.u32 %r15, %r14, 3;
    sub.u32 %r15, %r12, %r15;   // r_idx in 0..2
    shl.b32 %r15, %r15, 4;      // r_idx * 16
    add.u32 %r15, %r15, %r14;   // r_idx * 16 + k_idx
    shl.b32 %r15, %r15, 7;
    add.u32 %r11, %r15, %r13;
FWHT_NO_PERM:
    add.u32 %r11, %r11, %r7;    // row_base + src_col
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd3, %rd0, %rd3;
    ld.global.f32 %f0, [%rd3];

    // If forward (mode == 0 or 2), multiply by signs[r10] before FWHT
    @%p1 bra FWHT_SKIP_PRESIGN;
    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.f32 %f1, [%rd4];
    mul.f32 %f0, %f0, %f1;
FWHT_SKIP_PRESIGN:
    shl.b32 %r16, %r9, 2;
    mov.u64 %rd5, smem;
    cvt.u64.u32 %rd6, %r16;
    add.u64 %rd5, %rd5, %rd6;
    st.shared.f32 [%rd5], %f0;

    add.u32 %r8, %r8, 1;
    bra FWHT_LOAD_LOOP;
FWHT_LOAD_DONE:
    bar.sync 0;

    // 10 butterfly stages: h = 1, 2, 4, ..., 512.
    // 512 butterflies per stage -> each of 256 threads executes 2 butterflies: b = tid and b = tid + 256.
    mov.u32 %r17, 1;            // h = 1
FWHT_STAGE_LOOP:
    setp.ge.u32 %p4, %r17, 1024;
    @%p4 bra FWHT_STAGE_DONE;
    sub.u32 %r18, %r17, 1;      // mask = h - 1
    not.b32 %r19, %r18;         // ~mask

    // Butterfly pair 0: b = tid
    and.b32 %r20, %r5, %r18;    // lo = b & (h - 1)
    and.b32 %r21, %r5, %r19;    // hi = b & ~(h - 1)
    shl.b32 %r21, %r21, 1;
    add.u32 %r22, %r21, %r20;   // i0 = (hi << 1) + lo
    add.u32 %r23, %r22, %r17;   // i1 = i0 + h

    mov.u64 %rd5, smem;
    shl.b32 %r24, %r22, 2;
    cvt.u64.u32 %rd6, %r24;
    add.u64 %rd6, %rd5, %rd6;
    shl.b32 %r25, %r23, 2;
    cvt.u64.u32 %rd7, %r25;
    add.u64 %rd7, %rd5, %rd7;

    ld.shared.f32 %f2, [%rd6];
    ld.shared.f32 %f3, [%rd7];
    add.f32 %f4, %f2, %f3;
    sub.f32 %f5, %f2, %f3;
    st.shared.f32 [%rd6], %f4;
    st.shared.f32 [%rd7], %f5;

    // Butterfly pair 1: b = tid + 256
    add.u32 %r26, %r5, 256;
    and.b32 %r20, %r26, %r18;
    and.b32 %r21, %r26, %r19;
    shl.b32 %r21, %r21, 1;
    add.u32 %r22, %r21, %r20;
    add.u32 %r23, %r22, %r17;

    shl.b32 %r24, %r22, 2;
    cvt.u64.u32 %rd6, %r24;
    add.u64 %rd6, %rd5, %rd6;
    shl.b32 %r25, %r23, 2;
    cvt.u64.u32 %rd7, %r25;
    add.u64 %rd7, %rd5, %rd7;

    ld.shared.f32 %f6, [%rd6];
    ld.shared.f32 %f7, [%rd7];
    add.f32 %f8, %f6, %f7;
    sub.f32 %f9, %f6, %f7;
    st.shared.f32 [%rd6], %f8;
    st.shared.f32 [%rd7], %f9;

    bar.sync 0;
    shl.b32 %r17, %r17, 1;
    bra FWHT_STAGE_LOOP;
FWHT_STAGE_DONE:

    // Store 4 elements scaled by 1/32 (0.03125); if inverse (mode==1), multiply by signs
    mov.f32 %f10, 0f3D000000;   // 0.03125f = 1/32
    mov.u32 %r8, 0;
FWHT_STORE_LOOP:
    setp.ge.u32 %p3, %r8, 4;
    @%p3 bra FWHT_EXIT;
    shl.b32 %r9, %r8, 8;
    add.u32 %r9, %r9, %r5;
    add.u32 %r10, %r6, %r9;     // col in 0..k

    mov.u64 %rd5, smem;
    shl.b32 %r16, %r9, 2;
    cvt.u64.u32 %rd6, %r16;
    add.u64 %rd5, %rd5, %rd6;
    ld.shared.f32 %f0, [%rd5];
    mul.f32 %f0, %f0, %f10;

    @!%p1 bra FWHT_SKIP_POSTSIGN;
    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.f32 %f1, [%rd4];
    mul.f32 %f0, %f0, %f1;
FWHT_SKIP_POSTSIGN:
    add.u32 %r11, %r7, %r10;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd3, %rd2, %rd3;
    st.global.f32 [%rd3], %f0;

    add.u32 %r8, %r8, 1;
    bra FWHT_STORE_LOOP;

FWHT_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 2. ptq1_0_gemv_b_f32 (v5: 8 warps/CTA, coalesced 112B u32 weight bursts into
//    sm_w + zero-bank-conflict non-transposed sm_x[tok][col] superblocks!)
//    Grid: (ceil(rows / 8), 1, 1), Block: (256, 1, 1) (8 warps = 8 rows/CTA)
// -----------------------------------------------------------------------------
.visible .entry ptq1_0_gemv_b_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .shared .align 16 .f32 sm_x[2048];
    .shared .align 16 .u32 sm_w[256]; // 8 warps * 32 u32 (28 u32 = 112B = 4 blocks per warp!)
    .reg .u64 %rd<28>;
    .reg .u32 %r<40>;
    .reg .b16 %h<4>;
    .reg .f32 %f<32>;
    .reg .pred %p<12>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;        // 0..255
    shr.u32 %r4, %r3, 5;        // warp_id in 0..8
    and.b32 %r5, %r3, 31;       // lane in 0..32
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 3;
    add.u32 %r6, %r6, %r4;      // row = cta*8 + warp_id

    setp.lt.u32 %p0, %r6, %r0;

    shr.u32 %r7, %r1, 7;        // nb = k / 128
    mul.lo.u32 %r8, %r7, 28;    // row_bytes = nb * 28
    sub.u32 %r20, %r0, 1;
    min.u32 %r21, %r6, %r20;
    mul.wide.u32 %rd3, %r21, %r8;
    add.u64 %rd3, %rd0, %rd3;   // row_w_ptr

    // Per-warp sm_w base: sm_w + warp_id * 128 bytes
    mov.u64 %rd21, sm_w;
    shl.b32 %r29, %r4, 7;
    cvt.u64.u32 %rd22, %r29;
    add.u64 %rd21, %rd21, %rd22; // sm_w_warp (128B aligned per warp)
    mul.wide.u32 %rd23, %r5, 4;  // lane * 4 (for coalesced u32 weight burst)

    setp.lt.u32 %p1, %r5, 26;
    and.pred %p1, %p1, %p0;
    setp.lt.u32 %p2, %r5, 16;
    setp.lt.u32 %p3, %r5, 24;
    setp.lt.u32 %p10, %r5, 28;   // 28 lanes load 112B = 4 blocks coalesced!
    and.pred %p10, %p10, %p0;

    sub.u32 %r9, %r5, 24;
    add.u32 %r9, %r9, 120;
    mov.u32 %r10, 2;

    @!%p3 bra PTQ_ROLE_DONE;
    sub.u32 %r9, %r5, 16;
    add.u32 %r9, %r9, 80;
    mov.u32 %r10, 8;

    @!%p2 bra PTQ_ROLE_DONE;
    mov.u32 %r9, %r5;
    mov.u32 %r10, 16;
PTQ_ROLE_DONE:

    mov.u64 %rd20, sm_x;
    mul.wide.u32 %rd15, %r9, 4;   // base_pos * 4
    mul.wide.u32 %rd16, %r10, 4;  // stride * 4
    cvt.u64.u32 %rd17, %r5;       // lane (byte offset inside 28B block)

    setp.gt.u32 %p4, %r2, 1;
    setp.gt.u32 %p5, %r2, 2;
    setp.gt.u32 %p6, %r2, 3;

    mul.wide.u32 %rd4, %r1, 4;    // x_row_bytes = k * 4

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;

    mov.u32 %r12, 0;              // block index b0
    mov.u64 %rd9, %rd3;           // blk_ptr

    setp.eq.u32 %p7, %r2, 1;
    @%p7 bra PTQ_B1_SUPER;
    setp.eq.u32 %p7, %r2, 4;
    @%p7 bra PTQ_B4_SUPER;
    bra PTQ_GEN_PREP;

// =============================================================================
// Hot Path A: batch == 1 (8-block = 1024-elem sm_x + 112B coalesced u32 sm_w!)
// =============================================================================
PTQ_B1_SUPER:
    setp.ge.u32 %p7, %r12, %r7;
    @%p7 bra PTQ_REDUCE;

    sub.u32 %r22, %r7, %r12;
    min.u32 %r22, %r22, 8;
    shl.b32 %r23, %r22, 7;

    shl.b32 %r24, %r3, 2;
    setp.lt.u32 %p8, %r24, %r23;
    @!%p8 bra PTQ_B1_SYNC;
    shl.b32 %r25, %r12, 7;
    add.u32 %r25, %r25, %r24;
    mul.wide.u32 %rd5, %r25, 4;
    add.u64 %rd5, %rd1, %rd5;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd5];
    mul.wide.u32 %rd6, %r24, 4;
    add.u64 %rd6, %rd20, %rd6;
    st.shared.v4.f32 [%rd6], {%f10, %f11, %f12, %f13};
PTQ_B1_SYNC:
    bar.sync 0;

    // Process up to 2 chunks of 4 blocks (112B coalesced u32 burst per chunk!)
    mov.u32 %r26, 0;
    add.u64 %rd5, %rd20, %rd15;   // sm_x + base_pos*4
PTQ_B1_CHUNK4:
    setp.ge.u32 %p8, %r26, %r22;
    @%p8 bra PTQ_B1_NEXT_SUPER;

    sub.u32 %r30, %r22, %r26;
    min.u32 %r30, %r30, 4;        // c_blk in 1..4
    mul.lo.u32 %r31, %r30, 7;     // u32 count = c_blk * 7 (28 when c_blk == 4!)

    // Coalesced u32 burst load into sm_w_warp.
    setp.lt.u32 %p9, %r5, %r31;
    and.pred %p9, %p9, %p0;
    @!%p9 bra PTQ_B1_WSYNC;
    add.u64 %rd24, %rd9, %rd23;
    ld.global.nc.u32 %r32, [%rd24];
    add.u64 %rd25, %rd21, %rd23;
    st.shared.u32 [%rd25], %r32;
PTQ_B1_WSYNC:
    bar.warp.sync 0xffffffff;

    @!%p1 bra PTQ_B1_CHUNK4_ADV;
    mov.u32 %r33, 0;
    mov.u64 %rd24, %rd21;         // cursor into sm_w_warp
PTQ_B1_INNER:
    setp.ge.u32 %p9, %r33, %r30;
    @%p9 bra PTQ_B1_CHUNK4_ADV;

    add.u64 %rd10, %rd24, %rd17;
    ld.shared.u8 %r14, [%rd10];
    ld.shared.b16 %h0, [%rd24 + 26];
    cvt.f32.f16 %f4, %h0;

    mov.u64 %rd11, %rd5;
    ld.shared.f32 %f10, [%rd11]; add.u64 %rd11, %rd11, %rd16;
    ld.shared.f32 %f11, [%rd11]; add.u64 %rd11, %rd11, %rd16;
    ld.shared.f32 %f12, [%rd11]; add.u64 %rd11, %rd11, %rd16;
    ld.shared.f32 %f13, [%rd11];
    @%p3 add.u64 %rd11, %rd11, %rd16;
    @%p3 ld.shared.f32 %f14, [%rd11];

    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f9, %r19; and.b32 %r14, %r17, 255;
    mul.f32 %f5, %f9, %f10;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f9, %r19; and.b32 %r14, %r17, 255;
    fma.rn.f32 %f5, %f9, %f11, %f5;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f9, %r19; and.b32 %r14, %r17, 255;
    fma.rn.f32 %f5, %f9, %f12, %f5;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f9, %r19; and.b32 %r14, %r17, 255;
    fma.rn.f32 %f5, %f9, %f13, %f5;
    @%p3 mul.lo.u32 %r17, %r14, 3;
    @%p3 shr.u32 %r18, %r17, 8;
    @%p3 sub.s32 %r19, %r18, 1;
    @%p3 cvt.rn.f32.s32 %f9, %r19;
    @%p3 fma.rn.f32 %f5, %f9, %f14, %f5;

    fma.rn.f32 %f0, %f5, %f4, %f0;

    add.u64 %rd24, %rd24, 28;
    add.u64 %rd5, %rd5, 512;
    add.u32 %r33, %r33, 1;
    bra PTQ_B1_INNER;

PTQ_B1_CHUNK4_ADV:
    bar.warp.sync 0xffffffff;
    mul.wide.u32 %rd24, %r30, 28;
    add.u64 %rd9, %rd9, %rd24;
    add.u32 %r26, %r26, %r30;
    bra PTQ_B1_CHUNK4;

PTQ_B1_NEXT_SUPER:
    bar.sync 0;
    add.u32 %r12, %r12, %r22;
    bra PTQ_B1_SUPER;

// =============================================================================
// Hot Path B: batch == 4 (4-block = 4 x 512 NON-transposed sm_x[tok][col] =
//             ZERO bank conflicts. + 112B coalesced u32 weight burst!)
// =============================================================================
PTQ_B4_SUPER:
    setp.ge.u32 %p7, %r12, %r7;
    @%p7 bra PTQ_REDUCE;

    sub.u32 %r22, %r7, %r12;
    min.u32 %r22, %r22, 4;        // c_blk in 1..4
    shl.b32 %r23, %r22, 7;        // cols in 128..512
    shl.b32 %r25, %r12, 7;        // global col base = b0 * 128

    // Load 4 tokens x up to 512 floats into sm_x[tok * 512 + col] via coalesced v4.f32.
    // Thread tid: tok = tid >> 6 (0..3), col4 = (tid & 63) * 4 (0..252) + second half +256.
    shr.u32 %r27, %r3, 6;         // tok in 0..3
    and.b32 %r28, %r3, 63;
    shl.b32 %r28, %r28, 2;        // col_a in 0..252 (step 4)
    mul.wide.u32 %rd18, %r27, %r1;
    shl.b64 %rd18, %rd18, 2;      // tok * k * 4
    add.u64 %rd18, %rd1, %rd18;   // x[tok]
    shl.b32 %r34, %r27, 9;        // tok * 512 floats
    shl.b32 %r34, %r34, 2;        // tok * 2048 bytes in sm_x
    cvt.u64.u32 %rd19, %r34;
    add.u64 %rd19, %rd20, %rd19;  // sm_x[tok]

    setp.lt.u32 %p8, %r28, %r23;
    @!%p8 bra PTQ_B4_LOAD_HI;
    add.u32 %r24, %r25, %r28;
    mul.wide.u32 %rd5, %r24, 4;
    add.u64 %rd5, %rd18, %rd5;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd5];
    mul.wide.u32 %rd6, %r28, 4;
    add.u64 %rd6, %rd19, %rd6;
    st.shared.v4.f32 [%rd6], {%f10, %f11, %f12, %f13};
PTQ_B4_LOAD_HI:
    add.u32 %r28, %r28, 256;
    setp.lt.u32 %p8, %r28, %r23;
    @!%p8 bra PTQ_B4_SYNC;
    add.u32 %r24, %r25, %r28;
    mul.wide.u32 %rd5, %r24, 4;
    add.u64 %rd5, %rd18, %rd5;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd5];
    mul.wide.u32 %rd6, %r28, 4;
    add.u64 %rd6, %rd19, %rd6;
    st.shared.v4.f32 [%rd6], {%f10, %f11, %f12, %f13};
PTQ_B4_SYNC:
    // Also coalesce-load c_blk * 7 u32 weights per warp into sm_w_warp.
    mul.lo.u32 %r31, %r22, 7;
    setp.lt.u32 %p9, %r5, %r31;
    and.pred %p9, %p9, %p0;
    @!%p9 bra PTQ_B4_BAR;
    add.u64 %rd24, %rd9, %rd23;
    ld.global.nc.u32 %r32, [%rd24];
    add.u64 %rd25, %rd21, %rd23;
    st.shared.u32 [%rd25], %r32;
PTQ_B4_BAR:
    bar.sync 0;

    @!%p1 bra PTQ_B4_NEXT_SUPER;

    // sm_x[tok][b*128 + pos]: tok stride = 2048 bytes (immediate +0, +2048, +4096, +6144!)
    add.u64 %rd5, %rd20, %rd15;   // sm_x[0] + base_pos*4
    mov.u64 %rd24, %rd21;         // sm_w_warp cursor
    mov.u32 %r26, 0;
PTQ_B4_INNER:
    setp.ge.u32 %p8, %r26, %r22;
    @%p8 bra PTQ_B4_NEXT_SUPER;

    add.u64 %rd10, %rd24, %rd17;
    ld.shared.u8 %r14, [%rd10];
    ld.shared.b16 %h0, [%rd24 + 26];
    cvt.f32.f16 %f4, %h0;

    mov.u64 %rd11, %rd5;
    // Trit 0 (ZERO bank conflicts across all 26 lanes!)
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f9, %r19; and.b32 %r14, %r17, 255;
    ld.shared.f32 %f10, [%rd11 +    0]; mul.f32 %f5, %f9, %f10;
    ld.shared.f32 %f11, [%rd11 + 2048]; mul.f32 %f6, %f9, %f11;
    ld.shared.f32 %f12, [%rd11 + 4096]; mul.f32 %f7, %f9, %f12;
    ld.shared.f32 %f13, [%rd11 + 6144]; mul.f32 %f8, %f9, %f13;
    add.u64 %rd11, %rd11, %rd16;
    // Trit 1
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f9, %r19; and.b32 %r14, %r17, 255;
    ld.shared.f32 %f10, [%rd11 +    0]; fma.rn.f32 %f5, %f9, %f10, %f5;
    ld.shared.f32 %f11, [%rd11 + 2048]; fma.rn.f32 %f6, %f9, %f11, %f6;
    ld.shared.f32 %f12, [%rd11 + 4096]; fma.rn.f32 %f7, %f9, %f12, %f7;
    ld.shared.f32 %f13, [%rd11 + 6144]; fma.rn.f32 %f8, %f9, %f13, %f8;
    add.u64 %rd11, %rd11, %rd16;
    // Trit 2
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f9, %r19; and.b32 %r14, %r17, 255;
    ld.shared.f32 %f10, [%rd11 +    0]; fma.rn.f32 %f5, %f9, %f10, %f5;
    ld.shared.f32 %f11, [%rd11 + 2048]; fma.rn.f32 %f6, %f9, %f11, %f6;
    ld.shared.f32 %f12, [%rd11 + 4096]; fma.rn.f32 %f7, %f9, %f12, %f7;
    ld.shared.f32 %f13, [%rd11 + 6144]; fma.rn.f32 %f8, %f9, %f13, %f8;
    add.u64 %rd11, %rd11, %rd16;
    // Trit 3
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f9, %r19; and.b32 %r14, %r17, 255;
    ld.shared.f32 %f10, [%rd11 +    0]; fma.rn.f32 %f5, %f9, %f10, %f5;
    ld.shared.f32 %f11, [%rd11 + 2048]; fma.rn.f32 %f6, %f9, %f11, %f6;
    ld.shared.f32 %f12, [%rd11 + 4096]; fma.rn.f32 %f7, %f9, %f12, %f7;
    ld.shared.f32 %f13, [%rd11 + 6144]; fma.rn.f32 %f8, %f9, %f13, %f8;
    // Trit 4
    @%p3 add.u64 %rd11, %rd11, %rd16;
    @%p3 mul.lo.u32 %r17, %r14, 3;
    @%p3 shr.u32 %r18, %r17, 8;
    @%p3 sub.s32 %r19, %r18, 1;
    @%p3 cvt.rn.f32.s32 %f9, %r19;
    @%p3 ld.shared.f32 %f10, [%rd11 +    0]; @%p3 fma.rn.f32 %f5, %f9, %f10, %f5;
    @%p3 ld.shared.f32 %f11, [%rd11 + 2048]; @%p3 fma.rn.f32 %f6, %f9, %f11, %f6;
    @%p3 ld.shared.f32 %f12, [%rd11 + 4096]; @%p3 fma.rn.f32 %f7, %f9, %f12, %f7;
    @%p3 ld.shared.f32 %f13, [%rd11 + 6144]; @%p3 fma.rn.f32 %f8, %f9, %f13, %f8;

    fma.rn.f32 %f0, %f5, %f4, %f0;
    fma.rn.f32 %f1, %f6, %f4, %f1;
    fma.rn.f32 %f2, %f7, %f4, %f2;
    fma.rn.f32 %f3, %f8, %f4, %f3;

    add.u64 %rd24, %rd24, 28;
    add.u64 %rd5, %rd5, 512;
    add.u32 %r26, %r26, 1;
    bra PTQ_B4_INNER;

PTQ_B4_NEXT_SUPER:
    bar.sync 0;
    mul.wide.u32 %rd24, %r22, 28;
    add.u64 %rd9, %rd9, %rd24;
    add.u32 %r12, %r12, %r22;
    bra PTQ_B4_SUPER;

// =============================================================================
// General Path: batch == 2 or 3 (rare tail chunks)
// =============================================================================
PTQ_GEN_PREP:
    @!%p1 bra PTQ_REDUCE;
    add.u64 %rd5, %rd1, %rd15;
    add.u64 %rd6, %rd5, %rd4;
    add.u64 %rd7, %rd6, %rd4;
PTQ_GEN_LOOP:
    setp.ge.u32 %p7, %r12, %r7;
    @%p7 bra PTQ_REDUCE;

    add.u64 %rd10, %rd9, %rd17;
    ld.global.nc.u8 %r14, [%rd10];
    ld.global.nc.b16 %h0, [%rd9 + 26];
    cvt.f32.f16 %f4, %h0;

    mov.u64 %rd11, %rd5;
    mov.u64 %rd12, %rd6;
    mov.u64 %rd18, %rd7;
    // Trit 0
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f9, %r19; and.b32 %r14, %r17, 255;
    ld.global.nc.f32 %f10, [%rd11]; mul.f32 %f5, %f9, %f10;
    ld.global.nc.f32 %f11, [%rd12]; mul.f32 %f6, %f9, %f11;
    @%p5 ld.global.nc.f32 %f12, [%rd18]; @%p5 mul.f32 %f7, %f9, %f12;
    add.u64 %rd11, %rd11, %rd16; add.u64 %rd12, %rd12, %rd16; add.u64 %rd18, %rd18, %rd16;
    // Trit 1
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f9, %r19; and.b32 %r14, %r17, 255;
    ld.global.nc.f32 %f10, [%rd11]; fma.rn.f32 %f5, %f9, %f10, %f5;
    ld.global.nc.f32 %f11, [%rd12]; fma.rn.f32 %f6, %f9, %f11, %f6;
    @%p5 ld.global.nc.f32 %f12, [%rd18]; @%p5 fma.rn.f32 %f7, %f9, %f12, %f7;
    add.u64 %rd11, %rd11, %rd16; add.u64 %rd12, %rd12, %rd16; add.u64 %rd18, %rd18, %rd16;
    // Trit 2
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f9, %r19; and.b32 %r14, %r17, 255;
    ld.global.nc.f32 %f10, [%rd11]; fma.rn.f32 %f5, %f9, %f10, %f5;
    ld.global.nc.f32 %f11, [%rd12]; fma.rn.f32 %f6, %f9, %f11, %f6;
    @%p5 ld.global.nc.f32 %f12, [%rd18]; @%p5 fma.rn.f32 %f7, %f9, %f12, %f7;
    add.u64 %rd11, %rd11, %rd16; add.u64 %rd12, %rd12, %rd16; add.u64 %rd18, %rd18, %rd16;
    // Trit 3
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f9, %r19; and.b32 %r14, %r17, 255;
    ld.global.nc.f32 %f10, [%rd11]; fma.rn.f32 %f5, %f9, %f10, %f5;
    ld.global.nc.f32 %f11, [%rd12]; fma.rn.f32 %f6, %f9, %f11, %f6;
    @%p5 ld.global.nc.f32 %f12, [%rd18]; @%p5 fma.rn.f32 %f7, %f9, %f12, %f7;
    // Trit 4
    @%p3 add.u64 %rd11, %rd11, %rd16;
    @%p3 add.u64 %rd12, %rd12, %rd16;
    @%p3 add.u64 %rd18, %rd18, %rd16;
    @%p3 mul.lo.u32 %r17, %r14, 3;
    @%p3 shr.u32 %r18, %r17, 8;
    @%p3 sub.s32 %r19, %r18, 1;
    @%p3 cvt.rn.f32.s32 %f9, %r19;
    @%p3 ld.global.nc.f32 %f10, [%rd11];
    @%p3 ld.global.nc.f32 %f11, [%rd12];
    @%p3 fma.rn.f32 %f5, %f9, %f10, %f5;
    @%p3 fma.rn.f32 %f6, %f9, %f11, %f6;
    and.pred %p8, %p3, %p5;
    @%p8 ld.global.nc.f32 %f12, [%rd18];
    @%p8 fma.rn.f32 %f7, %f9, %f12, %f7;

    fma.rn.f32 %f0, %f5, %f4, %f0;
    fma.rn.f32 %f1, %f6, %f4, %f1;
    @%p5 fma.rn.f32 %f2, %f7, %f4, %f2;

    add.u64 %rd9, %rd9, 28;
    add.u64 %rd5, %rd5, 512;
    add.u64 %rd6, %rd6, 512;
    add.u64 %rd7, %rd7, 512;
    add.u32 %r12, %r12, 1;
    bra PTQ_GEN_LOOP;

PTQ_REDUCE:
    @!%p0 bra PTQ_EXIT;
    // 5-step warp butterfly reduction across all 32 lanes
    shfl.sync.bfly.b32 %f14, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f14;

    @!%p4 bra PTQ_RED_DONE;
    shfl.sync.bfly.b32 %f15, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f15;
    shfl.sync.bfly.b32 %f15, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f15;
    shfl.sync.bfly.b32 %f15, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f15;
    shfl.sync.bfly.b32 %f15, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f15;
    shfl.sync.bfly.b32 %f15, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f15;

    @!%p5 bra PTQ_RED_DONE;
    shfl.sync.bfly.b32 %f16, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f16;
    shfl.sync.bfly.b32 %f16, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f16;
    shfl.sync.bfly.b32 %f16, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f16;
    shfl.sync.bfly.b32 %f16, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f16;
    shfl.sync.bfly.b32 %f16, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f16;

    @!%p6 bra PTQ_RED_DONE;
    shfl.sync.bfly.b32 %f17, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f17;
    shfl.sync.bfly.b32 %f17, %f3,  8, 31, 0xffffffff; add.f32 %f3, %f3, %f17;
    shfl.sync.bfly.b32 %f17, %f3,  4, 31, 0xffffffff; add.f32 %f3, %f3, %f17;
    shfl.sync.bfly.b32 %f17, %f3,  2, 31, 0xffffffff; add.f32 %f3, %f3, %f17;
    shfl.sync.bfly.b32 %f17, %f3,  1, 31, 0xffffffff; add.f32 %f3, %f3, %f17;
PTQ_RED_DONE:

    setp.ne.u32 %p9, %r5, 0;
    @%p9 bra PTQ_EXIT;

    mul.wide.u32 %rd13, %r0, 4; // y_row_bytes = rows * 4
    mul.wide.u32 %rd14, %r6, 4;
    add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f0;
    @!%p4 bra PTQ_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f1;
    @!%p5 bra PTQ_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f2;
    @!%p6 bra PTQ_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f3;

PTQ_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 3. q4_0_gemv_b_f32
//    Grid: (ceil(rows / 8), ceil(batch / 4), 1), Block: (256, 1, 1) (8 warps/CTA)
//    100% warp occupancy: half-warp 0 (lanes 0..16) handles even Q4_0 blocks,
//    half-warp 1 (lanes 16..32) handles odd Q4_0 blocks (k % 64 == 0).
//    Supports arbitrary batch >= 1 via grid.y tiles of 4 tokens.
// -----------------------------------------------------------------------------
.visible .entry q4_0_gemv_b_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .reg .u64 %rd<22>;
    .reg .u32 %r<26>;
    .reg .b16 %h<4>;
    .reg .f32 %f<24>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;        // warp_id in 0..8
    and.b32 %r5, %r3, 31;       // lane in 0..32
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 3;
    add.u32 %r6, %r6, %r4;      // row = cta.x * 8 + warp_id

    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra Q4_EXIT;

    // Batch tile offset from ctaid.y * 4
    mov.u32 %r19, %ctaid.y;
    shl.b32 %r19, %r19, 2;      // tok_base
    setp.ge.u32 %p0, %r19, %r2;
    @%p0 bra Q4_EXIT;
    sub.u32 %r20, %r2, %r19;    // rem_batch >= 1

    shr.u32 %r7, %r1, 5;        // nb = k / 32
    mul.lo.u32 %r8, %r7, 18;    // row_bytes = nb * 18
    mul.wide.u32 %rd3, %r6, %r8;
    add.u64 %rd3, %rd0, %rd3;

    shr.u32 %r9, %r5, 4;        // half = lane / 16 (0 or 1)
    and.b32 %r10, %r5, 15;      // j = lane % 16 (0..15)

    setp.gt.u32 %p4, %r20, 1;
    setp.gt.u32 %p5, %r20, 2;
    setp.gt.u32 %p6, %r20, 3;

    mul.wide.u32 %rd4, %r1, 4;  // x_row_bytes
    mul.wide.u32 %rd17, %r19, %r1;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd5, %rd1, %rd17;  // x[tok_base]
    add.u64 %rd6, %rd5, %rd4;
    add.u64 %rd7, %rd6, %rd4;
    add.u64 %rd8, %rd7, %rd4;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;

    mov.u32 %r11, %r9;          // b = half; b += 2
Q4_LOOP:
    setp.ge.u32 %p1, %r11, %r7;
    @%p1 bra Q4_REDUCE;

    mul.lo.u32 %r12, %r11, 18;
    cvt.u64.u32 %rd9, %r12;
    add.u64 %rd9, %rd3, %rd9;   // blk_ptr

    ld.global.nc.b16 %h0, [%rd9];
    cvt.f32.f16 %f4, %h0;       // scale d

    add.u32 %r13, %r10, 2;
    cvt.u64.u32 %rd10, %r13;
    add.u64 %rd10, %rd9, %rd10;
    ld.global.nc.u8 %r14, [%rd10];

    and.b32 %r15, %r14, 15;
    sub.s32 %r15, %r15, 8;
    cvt.rn.f32.s32 %f5, %r15;   // lo
    mul.f32 %f5, %f5, %f4;

    shr.u32 %r16, %r14, 4;
    sub.s32 %r16, %r16, 8;
    cvt.rn.f32.s32 %f6, %r16;   // hi
    mul.f32 %f6, %f6, %f4;

    shl.b32 %r17, %r11, 5;
    add.u32 %r17, %r17, %r10;   // k_lo = b*32 + j
    add.u32 %r18, %r17, 16;     // k_hi = k_lo + 16
    mul.wide.u32 %rd11, %r17, 4;
    mul.wide.u32 %rd12, %r18, 4;

    add.u64 %rd13, %rd5, %rd11; ld.global.nc.f32 %f7, [%rd13];
    add.u64 %rd14, %rd5, %rd12; ld.global.nc.f32 %f8, [%rd14];
    fma.rn.f32 %f0, %f5, %f7, %f0;
    fma.rn.f32 %f0, %f6, %f8, %f0;

    @!%p4 bra Q4_NEXT;
    add.u64 %rd13, %rd6, %rd11; ld.global.nc.f32 %f7, [%rd13];
    add.u64 %rd14, %rd6, %rd12; ld.global.nc.f32 %f8, [%rd14];
    fma.rn.f32 %f1, %f5, %f7, %f1;
    fma.rn.f32 %f1, %f6, %f8, %f1;

    @!%p5 bra Q4_NEXT;
    add.u64 %rd13, %rd7, %rd11; ld.global.nc.f32 %f7, [%rd13];
    add.u64 %rd14, %rd7, %rd12; ld.global.nc.f32 %f8, [%rd14];
    fma.rn.f32 %f2, %f5, %f7, %f2;
    fma.rn.f32 %f2, %f6, %f8, %f2;

    @!%p6 bra Q4_NEXT;
    add.u64 %rd13, %rd8, %rd11; ld.global.nc.f32 %f7, [%rd13];
    add.u64 %rd14, %rd8, %rd12; ld.global.nc.f32 %f8, [%rd14];
    fma.rn.f32 %f3, %f5, %f7, %f3;
    fma.rn.f32 %f3, %f6, %f8, %f3;

Q4_NEXT:
    add.u32 %r11, %r11, 2;
    bra Q4_LOOP;

Q4_REDUCE:
    shfl.sync.bfly.b32 %f9, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f9;

    @!%p4 bra Q4_STORE;
    shfl.sync.bfly.b32 %f10, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f10;

    @!%p5 bra Q4_STORE;
    shfl.sync.bfly.b32 %f11, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f11;

    @!%p6 bra Q4_STORE;
    shfl.sync.bfly.b32 %f12, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f12, %f3,  8, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f12, %f3,  4, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f12, %f3,  2, 31, 0xffffffff; add.f32 %f3, %f3, %f12;
    shfl.sync.bfly.b32 %f12, %f3,  1, 31, 0xffffffff; add.f32 %f3, %f3, %f12;

Q4_STORE:
    setp.ne.u32 %p7, %r5, 0;
    @%p7 bra Q4_EXIT;

    mul.wide.u32 %rd15, %r0, 4;
    mul.wide.u32 %rd18, %r19, %r0;
    shl.b64 %rd18, %rd18, 2;
    mul.wide.u32 %rd16, %r6, 4;
    add.u64 %rd16, %rd16, %rd18;
    add.u64 %rd16, %rd2, %rd16;
    st.global.f32 [%rd16], %f0;
    @!%p4 bra Q4_EXIT;
    add.u64 %rd16, %rd16, %rd15;
    st.global.f32 [%rd16], %f1;
    @!%p5 bra Q4_EXIT;
    add.u64 %rd16, %rd16, %rd15;
    st.global.f32 [%rd16], %f2;
    @!%p6 bra Q4_EXIT;
    add.u64 %rd16, %rd16, %rd15;
    st.global.f32 [%rd16], %f3;

Q4_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 4. bonsai_rmsnorm_f32
//    Grid: (batch, 1, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry bonsai_rmsnorm_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_eps
) {
    .shared .align 16 .f32 s_red[8];
    .reg .u64 %rd<12>;
    .reg .u32 %r<12>;
    .reg .f32 %f<10>;
    .reg .pred %p<4>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_dim];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r1, %ctaid.x;      // row
    mov.u32 %r2, %tid.x;        // 0..256
    mul.lo.u32 %r3, %r1, %r0;
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd0, %rd3;   // x_row
    add.u64 %rd5, %rd2, %rd3;   // out_row

    mov.f32 %f1, 0f00000000;
    mov.u32 %r4, %r2;
RMS_SUM:
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra RMS_SUM_DONE;
    mul.wide.u32 %rd6, %r4, 4;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r4, %r4, 256;
    bra RMS_SUM;
RMS_SUM_DONE:
    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f3;

    and.b32 %r5, %r2, 31;
    shr.u32 %r6, %r2, 5;
    setp.eq.u32 %p1, %r5, 0;
    @!%p1 bra RMS_SKIP_W;
    mov.u64 %rd8, s_red;
    shl.b32 %r7, %r6, 2;
    cvt.u64.u32 %rd9, %r7;
    add.u64 %rd8, %rd8, %rd9;
    st.shared.f32 [%rd8], %f1;
RMS_SKIP_W:
    bar.sync 0;

    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra RMS_WAIT;
    mov.u64 %rd8, s_red;
    ld.shared.f32 %f4, [%rd8 +  0];
    ld.shared.f32 %f5, [%rd8 +  4]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [%rd8 +  8]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [%rd8 + 12]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [%rd8 + 16]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [%rd8 + 20]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [%rd8 + 24]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f5, [%rd8 + 28]; add.f32 %f4, %f4, %f5;
    cvt.rn.f32.u32 %f6, %r0;
    div.rn.f32 %f4, %f4, %f6;
    add.f32 %f4, %f4, %f0;
    sqrt.rn.f32 %f4, %f4;
    mov.f32 %f6, 0f3F800000;
    div.rn.f32 %f4, %f6, %f4;
    st.shared.f32 [%rd8], %f4;
RMS_WAIT:
    bar.sync 0;
    mov.u64 %rd8, s_red;
    ld.shared.f32 %f7, [%rd8];  // inv_rms

    mov.u32 %r4, %r2;
RMS_OUT:
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra RMS_EXIT;
    mul.wide.u32 %rd6, %r4, 4;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f2, [%rd7];
    add.u64 %rd9, %rd1, %rd6;
    ld.global.f32 %f8, [%rd9];
    mul.f32 %f2, %f2, %f7;
    mul.f32 %f2, %f2, %f8;
    add.u64 %rd10, %rd5, %rd6;
    st.global.f32 [%rd10], %f2;
    add.u32 %r4, %r4, 256;
    bra RMS_OUT;
RMS_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 5. bonsai_swiglu_f32: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
//    Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry bonsai_swiglu_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .reg .u64 %rd<8>;
    .reg .u32 %r<4>;
    .reg .f32 %f<8>;
    .reg .pred %p0;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra SWIGLU_EXIT;

    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd0, %rd3; ld.global.f32 %f0, [%rd4];
    add.u64 %rd5, %rd1, %rd3; ld.global.f32 %f1, [%rd5];

    // exp(-x) = 2^(-x * log2(e))
    neg.f32 %f2, %f0;
    mul.f32 %f2, %f2, 0f3FB8AA3B; // log2(e)
    ex2.approx.f32 %f3, %f2;
    add.f32 %f3, %f3, 0f3F800000;
    div.rn.f32 %f4, %f0, %f3;
    mul.f32 %f4, %f4, %f1;

    add.u64 %rd6, %rd2, %rd3;
    st.global.f32 [%rd6], %f4;
SWIGLU_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 6. bonsai_add_f32: y[i] += x[i]
// -----------------------------------------------------------------------------
.visible .entry bonsai_add_f32(
    .param .u64 p_y,
    .param .u64 p_x,
    .param .u32 p_n
) {
    .reg .u64 %rd<6>;
    .reg .u32 %r<4>;
    .reg .f32 %f<4>;
    .reg .pred %p0;

    ld.param.u64 %rd0, [p_y];
    ld.param.u64 %rd1, [p_x];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra ADD_EXIT;

    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd0, %rd2; ld.global.f32 %f0, [%rd3];
    add.u64 %rd4, %rd1, %rd2; ld.global.f32 %f1, [%rd4];
    add.f32 %f0, %f0, %f1;
    st.global.f32 [%rd3], %f0;
ADD_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 7. ptq1_0_gemm_b16_f32 (v5: ZERO-bank-conflict NON-transposed sm16_x[16][128]
//    loaded via 2 coalesced v4.f32/thread, immediate +512*tok offsets!)
//    Grid: (ceil(rows / 8), 1, 1), Block: (256, 1, 1) (8 warps = 8 rows/CTA)
// -----------------------------------------------------------------------------
.visible .entry ptq1_0_gemm_b16_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k
) {
    .shared .align 16 .f32 sm16_x[2048];
    .reg .u64 %rd<26>;
    .reg .u32 %r<32>;
    .reg .b16 %h<4>;
    .reg .f32 %f<34>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];

    mov.u32 %r3, %tid.x;        // 0..255
    shr.u32 %r4, %r3, 5;        // warp_id in 0..8
    and.b32 %r5, %r3, 31;       // lane in 0..32
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 3;
    add.u32 %r6, %r6, %r4;      // row

    setp.lt.u32 %p0, %r6, %r0;

    shr.u32 %r7, %r1, 7;        // nb = k / 128
    mul.lo.u32 %r8, %r7, 28;    // row_bytes = nb * 28
    sub.u32 %r20, %r0, 1;
    min.u32 %r21, %r6, %r20;
    mul.wide.u32 %rd3, %r21, %r8;
    add.u64 %rd3, %rd0, %rd3;

    setp.lt.u32 %p1, %r5, 26;
    and.pred %p1, %p1, %p0;
    setp.lt.u32 %p2, %r5, 16;
    setp.lt.u32 %p3, %r5, 24;

    sub.u32 %r9, %r5, 24;
    add.u32 %r9, %r9, 120;
    mov.u32 %r10, 2;

    @!%p3 bra PTQ16_ROLE_DONE;
    sub.u32 %r9, %r5, 16;
    add.u32 %r9, %r9, 80;
    mov.u32 %r10, 8;

    @!%p2 bra PTQ16_ROLE_DONE;
    mov.u32 %r9, %r5;
    mov.u32 %r10, 16;
PTQ16_ROLE_DONE:

    // Coalesced v4.f32 loader for sm16_x[16][128]:
    //   tok0 = tid >> 5 (0..7), col4 = (tid & 31) * 4 (0..124)
    //   loads tok0 and tok0 + 8.
    mov.u64 %rd20, sm16_x;
    shl.b32 %r22, %r5, 2;       // col4 in 0..124
    mul.wide.u32 %rd4, %r1, 4;  // x_row_bytes
    shl.b64 %rd24, %rd4, 3;     // 8 * x_row_bytes (offset from tok0 to tok0+8!)
    mul.wide.u32 %rd21, %r4, %r1;
    shl.b64 %rd21, %rd21, 2;
    mul.wide.u32 %rd22, %r22, 4;
    add.u64 %rd21, %rd21, %rd22;
    add.u64 %rd21, %rd1, %rd21; // x[tok0][col4]

    // sm16_x[tok0][col4] byte offset = (tok0 * 128 + col4) * 4 = tid * 16.
    shl.b32 %r25, %r3, 4;
    cvt.u64.u32 %rd23, %r25;
    add.u64 %rd23, %rd20, %rd23;

    // Warp reader in sm16_x[tok][pos]: tok stride = 512 bytes (ZERO bank conflicts!)
    mul.wide.u32 %rd15, %r9, 4;
    add.u64 %rd5, %rd20, %rd15;
    mul.wide.u32 %rd16, %r10, 4;
    cvt.u64.u32 %rd17, %r5;

    mov.f32 %f0,  0f00000000; mov.f32 %f1,  0f00000000; mov.f32 %f2,  0f00000000; mov.f32 %f3,  0f00000000;
    mov.f32 %f4,  0f00000000; mov.f32 %f5,  0f00000000; mov.f32 %f6,  0f00000000; mov.f32 %f7,  0f00000000;
    mov.f32 %f8,  0f00000000; mov.f32 %f9,  0f00000000; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000; mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;

    mov.u32 %r12, 0;
    mov.u64 %rd9, %rd3;

PTQ16_LOOP:
    setp.ge.u32 %p7, %r12, %r7;
    @%p7 bra PTQ16_REDUCE;

    // 1. 2 coalesced v4.f32 global loads -> 2 bank-conflict-free v4.f32 shared stores.
    ld.global.nc.v4.f32 {%f25, %f26, %f27, %f28}, [%rd21];
    st.shared.v4.f32 [%rd23], {%f25, %f26, %f27, %f28};
    add.u64 %rd6, %rd21, %rd24;
    ld.global.nc.v4.f32 {%f25, %f26, %f27, %f28}, [%rd6];
    st.shared.v4.f32 [%rd23 + 4096], {%f25, %f26, %f27, %f28};
    bar.sync 0;

    @!%p1 bra PTQ16_NEXT;

    // 2. Load 1 weight byte + f16 scale ONCE for all 16 tokens.
    add.u64 %rd10, %rd9, %rd17;
    ld.global.nc.u8 %r14, [%rd10];
    ld.global.nc.b16 %h0, [%rd9 + 26];
    cvt.f32.f16 %f16, %h0;

    mov.u64 %rd11, %rd5;
    // Trit 0: ZERO bank conflicts across all 26 lanes, immediate +512*tok offsets.
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f20, %r19; and.b32 %r14, %r17, 255;
    mul.f32 %f20, %f20, %f16;
    ld.shared.f32 %f25, [%rd11 +    0]; fma.rn.f32 %f0,  %f20, %f25, %f0;
    ld.shared.f32 %f26, [%rd11 +  512]; fma.rn.f32 %f1,  %f20, %f26, %f1;
    ld.shared.f32 %f27, [%rd11 + 1024]; fma.rn.f32 %f2,  %f20, %f27, %f2;
    ld.shared.f32 %f28, [%rd11 + 1536]; fma.rn.f32 %f3,  %f20, %f28, %f3;
    ld.shared.f32 %f25, [%rd11 + 2048]; fma.rn.f32 %f4,  %f20, %f25, %f4;
    ld.shared.f32 %f26, [%rd11 + 2560]; fma.rn.f32 %f5,  %f20, %f26, %f5;
    ld.shared.f32 %f27, [%rd11 + 3072]; fma.rn.f32 %f6,  %f20, %f27, %f6;
    ld.shared.f32 %f28, [%rd11 + 3584]; fma.rn.f32 %f7,  %f20, %f28, %f7;
    ld.shared.f32 %f25, [%rd11 + 4096]; fma.rn.f32 %f8,  %f20, %f25, %f8;
    ld.shared.f32 %f26, [%rd11 + 4608]; fma.rn.f32 %f9,  %f20, %f26, %f9;
    ld.shared.f32 %f27, [%rd11 + 5120]; fma.rn.f32 %f10, %f20, %f27, %f10;
    ld.shared.f32 %f28, [%rd11 + 5632]; fma.rn.f32 %f11, %f20, %f28, %f11;
    ld.shared.f32 %f25, [%rd11 + 6144]; fma.rn.f32 %f12, %f20, %f25, %f12;
    ld.shared.f32 %f26, [%rd11 + 6656]; fma.rn.f32 %f13, %f20, %f26, %f13;
    ld.shared.f32 %f27, [%rd11 + 7168]; fma.rn.f32 %f14, %f20, %f27, %f14;
    ld.shared.f32 %f28, [%rd11 + 7680]; fma.rn.f32 %f15, %f20, %f28, %f15;
    add.u64 %rd11, %rd11, %rd16;

    // Trit 1
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f20, %r19; and.b32 %r14, %r17, 255;
    mul.f32 %f20, %f20, %f16;
    ld.shared.f32 %f25, [%rd11 +    0]; fma.rn.f32 %f0,  %f20, %f25, %f0;
    ld.shared.f32 %f26, [%rd11 +  512]; fma.rn.f32 %f1,  %f20, %f26, %f1;
    ld.shared.f32 %f27, [%rd11 + 1024]; fma.rn.f32 %f2,  %f20, %f27, %f2;
    ld.shared.f32 %f28, [%rd11 + 1536]; fma.rn.f32 %f3,  %f20, %f28, %f3;
    ld.shared.f32 %f25, [%rd11 + 2048]; fma.rn.f32 %f4,  %f20, %f25, %f4;
    ld.shared.f32 %f26, [%rd11 + 2560]; fma.rn.f32 %f5,  %f20, %f26, %f5;
    ld.shared.f32 %f27, [%rd11 + 3072]; fma.rn.f32 %f6,  %f20, %f27, %f6;
    ld.shared.f32 %f28, [%rd11 + 3584]; fma.rn.f32 %f7,  %f20, %f28, %f7;
    ld.shared.f32 %f25, [%rd11 + 4096]; fma.rn.f32 %f8,  %f20, %f25, %f8;
    ld.shared.f32 %f26, [%rd11 + 4608]; fma.rn.f32 %f9,  %f20, %f26, %f9;
    ld.shared.f32 %f27, [%rd11 + 5120]; fma.rn.f32 %f10, %f20, %f27, %f10;
    ld.shared.f32 %f28, [%rd11 + 5632]; fma.rn.f32 %f11, %f20, %f28, %f11;
    ld.shared.f32 %f25, [%rd11 + 6144]; fma.rn.f32 %f12, %f20, %f25, %f12;
    ld.shared.f32 %f26, [%rd11 + 6656]; fma.rn.f32 %f13, %f20, %f26, %f13;
    ld.shared.f32 %f27, [%rd11 + 7168]; fma.rn.f32 %f14, %f20, %f27, %f14;
    ld.shared.f32 %f28, [%rd11 + 7680]; fma.rn.f32 %f15, %f20, %f28, %f15;
    add.u64 %rd11, %rd11, %rd16;

    // Trit 2
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f20, %r19; and.b32 %r14, %r17, 255;
    mul.f32 %f20, %f20, %f16;
    ld.shared.f32 %f25, [%rd11 +    0]; fma.rn.f32 %f0,  %f20, %f25, %f0;
    ld.shared.f32 %f26, [%rd11 +  512]; fma.rn.f32 %f1,  %f20, %f26, %f1;
    ld.shared.f32 %f27, [%rd11 + 1024]; fma.rn.f32 %f2,  %f20, %f27, %f2;
    ld.shared.f32 %f28, [%rd11 + 1536]; fma.rn.f32 %f3,  %f20, %f28, %f3;
    ld.shared.f32 %f25, [%rd11 + 2048]; fma.rn.f32 %f4,  %f20, %f25, %f4;
    ld.shared.f32 %f26, [%rd11 + 2560]; fma.rn.f32 %f5,  %f20, %f26, %f5;
    ld.shared.f32 %f27, [%rd11 + 3072]; fma.rn.f32 %f6,  %f20, %f27, %f6;
    ld.shared.f32 %f28, [%rd11 + 3584]; fma.rn.f32 %f7,  %f20, %f28, %f7;
    ld.shared.f32 %f25, [%rd11 + 4096]; fma.rn.f32 %f8,  %f20, %f25, %f8;
    ld.shared.f32 %f26, [%rd11 + 4608]; fma.rn.f32 %f9,  %f20, %f26, %f9;
    ld.shared.f32 %f27, [%rd11 + 5120]; fma.rn.f32 %f10, %f20, %f27, %f10;
    ld.shared.f32 %f28, [%rd11 + 5632]; fma.rn.f32 %f11, %f20, %f28, %f11;
    ld.shared.f32 %f25, [%rd11 + 6144]; fma.rn.f32 %f12, %f20, %f25, %f12;
    ld.shared.f32 %f26, [%rd11 + 6656]; fma.rn.f32 %f13, %f20, %f26, %f13;
    ld.shared.f32 %f27, [%rd11 + 7168]; fma.rn.f32 %f14, %f20, %f27, %f14;
    ld.shared.f32 %f28, [%rd11 + 7680]; fma.rn.f32 %f15, %f20, %f28, %f15;
    add.u64 %rd11, %rd11, %rd16;

    // Trit 3
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f20, %r19; and.b32 %r14, %r17, 255;
    mul.f32 %f20, %f20, %f16;
    ld.shared.f32 %f25, [%rd11 +    0]; fma.rn.f32 %f0,  %f20, %f25, %f0;
    ld.shared.f32 %f26, [%rd11 +  512]; fma.rn.f32 %f1,  %f20, %f26, %f1;
    ld.shared.f32 %f27, [%rd11 + 1024]; fma.rn.f32 %f2,  %f20, %f27, %f2;
    ld.shared.f32 %f28, [%rd11 + 1536]; fma.rn.f32 %f3,  %f20, %f28, %f3;
    ld.shared.f32 %f25, [%rd11 + 2048]; fma.rn.f32 %f4,  %f20, %f25, %f4;
    ld.shared.f32 %f26, [%rd11 + 2560]; fma.rn.f32 %f5,  %f20, %f26, %f5;
    ld.shared.f32 %f27, [%rd11 + 3072]; fma.rn.f32 %f6,  %f20, %f27, %f6;
    ld.shared.f32 %f28, [%rd11 + 3584]; fma.rn.f32 %f7,  %f20, %f28, %f7;
    ld.shared.f32 %f25, [%rd11 + 4096]; fma.rn.f32 %f8,  %f20, %f25, %f8;
    ld.shared.f32 %f26, [%rd11 + 4608]; fma.rn.f32 %f9,  %f20, %f26, %f9;
    ld.shared.f32 %f27, [%rd11 + 5120]; fma.rn.f32 %f10, %f20, %f27, %f10;
    ld.shared.f32 %f28, [%rd11 + 5632]; fma.rn.f32 %f11, %f20, %f28, %f11;
    ld.shared.f32 %f25, [%rd11 + 6144]; fma.rn.f32 %f12, %f20, %f25, %f12;
    ld.shared.f32 %f26, [%rd11 + 6656]; fma.rn.f32 %f13, %f20, %f26, %f13;
    ld.shared.f32 %f27, [%rd11 + 7168]; fma.rn.f32 %f14, %f20, %f27, %f14;
    ld.shared.f32 %f28, [%rd11 + 7680]; fma.rn.f32 %f15, %f20, %f28, %f15;

    // Trit 4 (predicated on lane < 24)
    @!%p3 bra PTQ16_NEXT;
    add.u64 %rd11, %rd11, %rd16;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %r19, %r18, 1; cvt.rn.f32.s32 %f20, %r19;
    mul.f32 %f20, %f20, %f16;
    ld.shared.f32 %f25, [%rd11 +    0]; fma.rn.f32 %f0,  %f20, %f25, %f0;
    ld.shared.f32 %f26, [%rd11 +  512]; fma.rn.f32 %f1,  %f20, %f26, %f1;
    ld.shared.f32 %f27, [%rd11 + 1024]; fma.rn.f32 %f2,  %f20, %f27, %f2;
    ld.shared.f32 %f28, [%rd11 + 1536]; fma.rn.f32 %f3,  %f20, %f28, %f3;
    ld.shared.f32 %f25, [%rd11 + 2048]; fma.rn.f32 %f4,  %f20, %f25, %f4;
    ld.shared.f32 %f26, [%rd11 + 2560]; fma.rn.f32 %f5,  %f20, %f26, %f5;
    ld.shared.f32 %f27, [%rd11 + 3072]; fma.rn.f32 %f6,  %f20, %f27, %f6;
    ld.shared.f32 %f28, [%rd11 + 3584]; fma.rn.f32 %f7,  %f20, %f28, %f7;
    ld.shared.f32 %f25, [%rd11 + 4096]; fma.rn.f32 %f8,  %f20, %f25, %f8;
    ld.shared.f32 %f26, [%rd11 + 4608]; fma.rn.f32 %f9,  %f20, %f26, %f9;
    ld.shared.f32 %f27, [%rd11 + 5120]; fma.rn.f32 %f10, %f20, %f27, %f10;
    ld.shared.f32 %f28, [%rd11 + 5632]; fma.rn.f32 %f11, %f20, %f28, %f11;
    ld.shared.f32 %f25, [%rd11 + 6144]; fma.rn.f32 %f12, %f20, %f25, %f12;
    ld.shared.f32 %f26, [%rd11 + 6656]; fma.rn.f32 %f13, %f20, %f26, %f13;
    ld.shared.f32 %f27, [%rd11 + 7168]; fma.rn.f32 %f14, %f20, %f27, %f14;
    ld.shared.f32 %f28, [%rd11 + 7680]; fma.rn.f32 %f15, %f20, %f28, %f15;

PTQ16_NEXT:
    bar.sync 0;
    add.u64 %rd9, %rd9, 28;
    add.u64 %rd21, %rd21, 512;
    add.u32 %r12, %r12, 1;
    bra PTQ16_LOOP;

PTQ16_REDUCE:
    @!%p0 bra PTQ16_EXIT;
    shfl.sync.bfly.b32 %f30, %f0,  16, 31, 0xffffffff; add.f32 %f0,  %f0,  %f30;
    shfl.sync.bfly.b32 %f30, %f0,   8, 31, 0xffffffff; add.f32 %f0,  %f0,  %f30;
    shfl.sync.bfly.b32 %f30, %f0,   4, 31, 0xffffffff; add.f32 %f0,  %f0,  %f30;
    shfl.sync.bfly.b32 %f30, %f0,   2, 31, 0xffffffff; add.f32 %f0,  %f0,  %f30;
    shfl.sync.bfly.b32 %f30, %f0,   1, 31, 0xffffffff; add.f32 %f0,  %f0,  %f30;

    shfl.sync.bfly.b32 %f30, %f1,  16, 31, 0xffffffff; add.f32 %f1,  %f1,  %f30;
    shfl.sync.bfly.b32 %f30, %f1,   8, 31, 0xffffffff; add.f32 %f1,  %f1,  %f30;
    shfl.sync.bfly.b32 %f30, %f1,   4, 31, 0xffffffff; add.f32 %f1,  %f1,  %f30;
    shfl.sync.bfly.b32 %f30, %f1,   2, 31, 0xffffffff; add.f32 %f1,  %f1,  %f30;
    shfl.sync.bfly.b32 %f30, %f1,   1, 31, 0xffffffff; add.f32 %f1,  %f1,  %f30;

    shfl.sync.bfly.b32 %f30, %f2,  16, 31, 0xffffffff; add.f32 %f2,  %f2,  %f30;
    shfl.sync.bfly.b32 %f30, %f2,   8, 31, 0xffffffff; add.f32 %f2,  %f2,  %f30;
    shfl.sync.bfly.b32 %f30, %f2,   4, 31, 0xffffffff; add.f32 %f2,  %f2,  %f30;
    shfl.sync.bfly.b32 %f30, %f2,   2, 31, 0xffffffff; add.f32 %f2,  %f2,  %f30;
    shfl.sync.bfly.b32 %f30, %f2,   1, 31, 0xffffffff; add.f32 %f2,  %f2,  %f30;

    shfl.sync.bfly.b32 %f30, %f3,  16, 31, 0xffffffff; add.f32 %f3,  %f3,  %f30;
    shfl.sync.bfly.b32 %f30, %f3,   8, 31, 0xffffffff; add.f32 %f3,  %f3,  %f30;
    shfl.sync.bfly.b32 %f30, %f3,   4, 31, 0xffffffff; add.f32 %f3,  %f3,  %f30;
    shfl.sync.bfly.b32 %f30, %f3,   2, 31, 0xffffffff; add.f32 %f3,  %f3,  %f30;
    shfl.sync.bfly.b32 %f30, %f3,   1, 31, 0xffffffff; add.f32 %f3,  %f3,  %f30;

    shfl.sync.bfly.b32 %f30, %f4,  16, 31, 0xffffffff; add.f32 %f4,  %f4,  %f30;
    shfl.sync.bfly.b32 %f30, %f4,   8, 31, 0xffffffff; add.f32 %f4,  %f4,  %f30;
    shfl.sync.bfly.b32 %f30, %f4,   4, 31, 0xffffffff; add.f32 %f4,  %f4,  %f30;
    shfl.sync.bfly.b32 %f30, %f4,   2, 31, 0xffffffff; add.f32 %f4,  %f4,  %f30;
    shfl.sync.bfly.b32 %f30, %f4,   1, 31, 0xffffffff; add.f32 %f4,  %f4,  %f30;

    shfl.sync.bfly.b32 %f30, %f5,  16, 31, 0xffffffff; add.f32 %f5,  %f5,  %f30;
    shfl.sync.bfly.b32 %f30, %f5,   8, 31, 0xffffffff; add.f32 %f5,  %f5,  %f30;
    shfl.sync.bfly.b32 %f30, %f5,   4, 31, 0xffffffff; add.f32 %f5,  %f5,  %f30;
    shfl.sync.bfly.b32 %f30, %f5,   2, 31, 0xffffffff; add.f32 %f5,  %f5,  %f30;
    shfl.sync.bfly.b32 %f30, %f5,   1, 31, 0xffffffff; add.f32 %f5,  %f5,  %f30;

    shfl.sync.bfly.b32 %f30, %f6,  16, 31, 0xffffffff; add.f32 %f6,  %f6,  %f30;
    shfl.sync.bfly.b32 %f30, %f6,   8, 31, 0xffffffff; add.f32 %f6,  %f6,  %f30;
    shfl.sync.bfly.b32 %f30, %f6,   4, 31, 0xffffffff; add.f32 %f6,  %f6,  %f30;
    shfl.sync.bfly.b32 %f30, %f6,   2, 31, 0xffffffff; add.f32 %f6,  %f6,  %f30;
    shfl.sync.bfly.b32 %f30, %f6,   1, 31, 0xffffffff; add.f32 %f6,  %f6,  %f30;

    shfl.sync.bfly.b32 %f30, %f7,  16, 31, 0xffffffff; add.f32 %f7,  %f7,  %f30;
    shfl.sync.bfly.b32 %f30, %f7,   8, 31, 0xffffffff; add.f32 %f7,  %f7,  %f30;
    shfl.sync.bfly.b32 %f30, %f7,   4, 31, 0xffffffff; add.f32 %f7,  %f7,  %f30;
    shfl.sync.bfly.b32 %f30, %f7,   2, 31, 0xffffffff; add.f32 %f7,  %f7,  %f30;
    shfl.sync.bfly.b32 %f30, %f7,   1, 31, 0xffffffff; add.f32 %f7,  %f7,  %f30;

    shfl.sync.bfly.b32 %f30, %f8,  16, 31, 0xffffffff; add.f32 %f8,  %f8,  %f30;
    shfl.sync.bfly.b32 %f30, %f8,   8, 31, 0xffffffff; add.f32 %f8,  %f8,  %f30;
    shfl.sync.bfly.b32 %f30, %f8,   4, 31, 0xffffffff; add.f32 %f8,  %f8,  %f30;
    shfl.sync.bfly.b32 %f30, %f8,   2, 31, 0xffffffff; add.f32 %f8,  %f8,  %f30;
    shfl.sync.bfly.b32 %f30, %f8,   1, 31, 0xffffffff; add.f32 %f8,  %f8,  %f30;

    shfl.sync.bfly.b32 %f30, %f9,  16, 31, 0xffffffff; add.f32 %f9,  %f9,  %f30;
    shfl.sync.bfly.b32 %f30, %f9,   8, 31, 0xffffffff; add.f32 %f9,  %f9,  %f30;
    shfl.sync.bfly.b32 %f30, %f9,   4, 31, 0xffffffff; add.f32 %f9,  %f9,  %f30;
    shfl.sync.bfly.b32 %f30, %f9,   2, 31, 0xffffffff; add.f32 %f9,  %f9,  %f30;
    shfl.sync.bfly.b32 %f30, %f9,   1, 31, 0xffffffff; add.f32 %f9,  %f9,  %f30;

    shfl.sync.bfly.b32 %f30, %f10, 16, 31, 0xffffffff; add.f32 %f10, %f10, %f30;
    shfl.sync.bfly.b32 %f30, %f10,  8, 31, 0xffffffff; add.f32 %f10, %f10, %f30;
    shfl.sync.bfly.b32 %f30, %f10,  4, 31, 0xffffffff; add.f32 %f10, %f10, %f30;
    shfl.sync.bfly.b32 %f30, %f10,  2, 31, 0xffffffff; add.f32 %f10, %f10, %f30;
    shfl.sync.bfly.b32 %f30, %f10,  1, 31, 0xffffffff; add.f32 %f10, %f10, %f30;

    shfl.sync.bfly.b32 %f30, %f11, 16, 31, 0xffffffff; add.f32 %f11, %f11, %f30;
    shfl.sync.bfly.b32 %f30, %f11,  8, 31, 0xffffffff; add.f32 %f11, %f11, %f30;
    shfl.sync.bfly.b32 %f30, %f11,  4, 31, 0xffffffff; add.f32 %f11, %f11, %f30;
    shfl.sync.bfly.b32 %f30, %f11,  2, 31, 0xffffffff; add.f32 %f11, %f11, %f30;
    shfl.sync.bfly.b32 %f30, %f11,  1, 31, 0xffffffff; add.f32 %f11, %f11, %f30;

    shfl.sync.bfly.b32 %f30, %f12, 16, 31, 0xffffffff; add.f32 %f12, %f12, %f30;
    shfl.sync.bfly.b32 %f30, %f12,  8, 31, 0xffffffff; add.f32 %f12, %f12, %f30;
    shfl.sync.bfly.b32 %f30, %f12,  4, 31, 0xffffffff; add.f32 %f12, %f12, %f30;
    shfl.sync.bfly.b32 %f30, %f12,  2, 31, 0xffffffff; add.f32 %f12, %f12, %f30;
    shfl.sync.bfly.b32 %f30, %f12,  1, 31, 0xffffffff; add.f32 %f12, %f12, %f30;

    shfl.sync.bfly.b32 %f30, %f13, 16, 31, 0xffffffff; add.f32 %f13, %f13, %f30;
    shfl.sync.bfly.b32 %f30, %f13,  8, 31, 0xffffffff; add.f32 %f13, %f13, %f30;
    shfl.sync.bfly.b32 %f30, %f13,  4, 31, 0xffffffff; add.f32 %f13, %f13, %f30;
    shfl.sync.bfly.b32 %f30, %f13,  2, 31, 0xffffffff; add.f32 %f13, %f13, %f30;
    shfl.sync.bfly.b32 %f30, %f13,  1, 31, 0xffffffff; add.f32 %f13, %f13, %f30;

    shfl.sync.bfly.b32 %f30, %f14, 16, 31, 0xffffffff; add.f32 %f14, %f14, %f30;
    shfl.sync.bfly.b32 %f30, %f14,  8, 31, 0xffffffff; add.f32 %f14, %f14, %f30;
    shfl.sync.bfly.b32 %f30, %f14,  4, 31, 0xffffffff; add.f32 %f14, %f14, %f30;
    shfl.sync.bfly.b32 %f30, %f14,  2, 31, 0xffffffff; add.f32 %f14, %f14, %f30;
    shfl.sync.bfly.b32 %f30, %f14,  1, 31, 0xffffffff; add.f32 %f14, %f14, %f30;

    shfl.sync.bfly.b32 %f30, %f15, 16, 31, 0xffffffff; add.f32 %f15, %f15, %f30;
    shfl.sync.bfly.b32 %f30, %f15,  8, 31, 0xffffffff; add.f32 %f15, %f15, %f30;
    shfl.sync.bfly.b32 %f30, %f15,  4, 31, 0xffffffff; add.f32 %f15, %f15, %f30;
    shfl.sync.bfly.b32 %f30, %f15,  2, 31, 0xffffffff; add.f32 %f15, %f15, %f30;
    shfl.sync.bfly.b32 %f30, %f15,  1, 31, 0xffffffff; add.f32 %f15, %f15, %f30;

    setp.ne.u32 %p8, %r5, 0;
    @%p8 bra PTQ16_EXIT;

    mul.wide.u32 %rd13, %r0, 4; // y_row_bytes
    mul.wide.u32 %rd14, %r6, 4;
    add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f0;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f1;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f2;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f3;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f4;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f5;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f6;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f7;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f8;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f9;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f10; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f12; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f13; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f14; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f15;

PTQ16_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 8. quantize_x_ptq1_f32: quantize f32 [batch, k] -> lane-packed Q8_PTQ
//    A token's block is 32 words of values and a step:
//      words  0..23: the four values that meet the first four trits of weight
//                    bytes 0..23 (the PACK16 kernels' chunks 0..2)
//      words 24..31: chunk 3, in the order a lane puts it together
//                    (`ptq1::pack16_x_source`): words 24..27 (t = 0..3) meet the fifth
//                    trits of bytes t, 4+t, 8+t, 12+t; words 28..31 the fifth trits of
//                    bytes 16+t and 20+t, then two trits of byte 24 (t < 2) or 25
//      f32 dx = max_abs / 127.0
//    Layout: [nb, ceil(batch / 8), 1152 bytes]: a tile of 8 tokens, laid out as the
//    weight kernels' warps read it. Word w = c * 8 + h * 4 + t of the tile's token g
//    is at c * 256 + (g * 4 + t) * 8 + h * 4, so the 32 lanes' word pairs of a chunk
//    are 256 B together (a lane's own token's slot before: 8 cache lines a load, and
//    that was what held the 32-token kernel back). The 8 steps follow at 1024 + g * 4;
//    the rest of the 1152 keeps tiles on whole cache lines.
//    Grid: (k / 128, batch, 1), Block: (128, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry quantize_x_ptq1_f32(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .shared .align 16 .f32 sm_xf[128];
    .shared .align 16 .s8  sm_xq[128];
    .shared .align 16 .f32 sm_max[4];
    .reg .u64 %rd<14>;
    .reg .u32 %r<28>;
    .reg .f32 %f<10>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0, [p_k];
    ld.param.u32 %r1, [p_batch];

    mov.u32 %r2, %ctaid.x;      // blk in 0..(k/128)
    mov.u32 %r3, %ctaid.y;      // tok in 0..batch
    mov.u32 %r4, %tid.x;        // 0..127

    // Load x[tok * k + blk * 128 + tid]
    mul.lo.u32 %r5, %r3, %r0;
    shl.b32 %r6, %r2, 7;
    add.u32 %r5, %r5, %r6;
    add.u32 %r5, %r5, %r4;
    mul.wide.u32 %rd2, %r5, 4;
    add.u64 %rd2, %rd0, %rd2;
    ld.global.nc.f32 %f0, [%rd2];

    mov.u64 %rd3, sm_xf;
    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd4, %rd3, %rd4;
    st.shared.f32 [%rd4], %f0;

    abs.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; max.f32 %f1, %f1, %f2;

    and.b32 %r7, %r4, 31;
    shr.u32 %r8, %r4, 5;
    setp.eq.u32 %p0, %r7, 0;
    @!%p0 bra QX_SKIP_W;
    mov.u64 %rd5, sm_max;
    mul.wide.u32 %rd6, %r8, 4;
    add.u64 %rd5, %rd5, %rd6;
    st.shared.f32 [%rd5], %f1;
QX_SKIP_W:
    bar.sync 0;

    mov.u64 %rd5, sm_max;
    ld.shared.f32 %f3, [%rd5 +  0];
    ld.shared.f32 %f4, [%rd5 +  4]; max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%rd5 +  8]; max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%rd5 + 12]; max.f32 %f3, %f3, %f4;

    // dx = max_abs / 127.0, inv_dx = (max_abs > 0) ? 127.0 / max_abs : 0.0
    mov.f32 %f5, 0f42FE0000;    // 127.0f
    div.rn.f32 %f6, %f3, %f5;   // dx
    setp.gt.f32 %p1, %f3, 0f00000000;
    mov.f32 %f7, 0f00000000;
    @%p1 div.rn.f32 %f7, %f5, %f3; // inv_dx

    mul.f32 %f8, %f0, %f7;
    cvt.rni.s32.f32 %r9, %f8;
    max.s32 %r9, %r9, -127;
    min.s32 %r9, %r9, 127;

    mov.u64 %rd7, sm_xq;
    cvt.u64.u32 %rd8, %r4;
    add.u64 %rd8, %rd7, %rd8;
    st.shared.s8 [%rd8], %r9;
    bar.sync 0;

    // Output tile base = (blk * ntiles + tok / 8) * 1152; the token is column g = tok % 8.
    add.u32 %r21, %r1, 7;
    shr.u32 %r21, %r21, 3;      // ntiles = ceil(batch / 8)
    shr.u32 %r22, %r3, 3;
    and.b32 %r23, %r3, 7;       // g
    mad.lo.u32 %r10, %r2, %r21, %r22;
    mul.wide.u32 %rd9, %r10, 1152;
    add.u64 %rd9, %rd1, %rd9;

    // The token's step: the tile's eight follow its 1024 bytes of values.
    setp.eq.u32 %p2, %r4, 0;
    mul.wide.u32 %rd13, %r23, 4;
    add.u64 %rd13, %rd9, %rd13;
    @%p2 st.global.f32 [%rd13 + 1024], %f6;

    setp.lt.u32 %p3, %r4, 32;
    @!%p3 bra QX_EXIT;

    // Word `tid` of the slot: which four of the block's values (pack16_x_source).
    setp.lt.u32 %p4, %r4, 16;
    setp.lt.u32 %p5, %r4, 24;
    setp.lt.u32 %p2, %r4, 28;
    // words 28..31 (t = tid - 28): 112+t, 116+t, 120 + 4(t&1) + (t>>1), and that + 2
    sub.u32 %r18, %r4, 28;
    add.u32 %r11, %r18, 112;
    add.u32 %r12, %r18, 116;
    and.b32 %r19, %r18, 1; shl.b32 %r19, %r19, 2; shr.u32 %r20, %r18, 1;
    add.u32 %r19, %r19, %r20; add.u32 %r19, %r19, 120;
    add.u32 %r20, %r19, 2;
    @!%p2 bra QX_ROLE_DONE;
    // words 24..27 (t = tid - 24): 64+t, 68+t, 72+t, 76+t
    add.u32 %r11, %r4, 40; add.u32 %r12, %r11, 4; add.u32 %r19, %r11, 8; add.u32 %r20, %r11, 12;
    @!%p5 bra QX_ROLE_DONE;
    // words 16..23: 80 + (tid - 16) + 8j
    add.u32 %r11, %r4, 64; add.u32 %r12, %r11, 8; add.u32 %r19, %r11, 16; add.u32 %r20, %r11, 24;
    @!%p4 bra QX_ROLE_DONE;
    // words 0..15: tid + 16j
    mov.u32 %r11, %r4; add.u32 %r12, %r4, 16; add.u32 %r19, %r4, 32; add.u32 %r20, %r4, 48;
QX_ROLE_DONE:

    cvt.u64.u32 %rd10, %r11; add.u64 %rd10, %rd7, %rd10; ld.shared.u8 %r13, [%rd10];
    cvt.u64.u32 %rd10, %r12; add.u64 %rd10, %rd7, %rd10; ld.shared.u8 %r14, [%rd10];
    cvt.u64.u32 %rd10, %r19; add.u64 %rd10, %rd7, %rd10; ld.shared.u8 %r15, [%rd10];
    cvt.u64.u32 %rd10, %r20; add.u64 %rd10, %rd7, %rd10; ld.shared.u8 %r16, [%rd10];

    shl.b32 %r14, %r14, 8;
    shl.b32 %r15, %r15, 16;
    shl.b32 %r16, %r16, 24;
    or.b32 %r13, %r13, %r14;
    or.b32 %r13, %r13, %r15;
    or.b32 %r13, %r13, %r16;

    // Word `tid` is word h = (tid / 4) % 2 of chunk c = tid / 8 for lane column t = tid % 4.
    // It goes where warp lane g * 4 + t reads its pair: c * 256 + (g * 4 + t) * 8 + h * 4.
    shr.u32 %r24, %r4, 3;
    shl.b32 %r24, %r24, 8;      // c * 256
    and.b32 %r25, %r4, 3;
    shl.b32 %r26, %r23, 2;
    add.u32 %r25, %r25, %r26;
    shl.b32 %r25, %r25, 3;      // (g * 4 + t) * 8
    shr.u32 %r26, %r4, 2;
    and.b32 %r26, %r26, 1;
    shl.b32 %r26, %r26, 2;      // h * 4
    add.u32 %r24, %r24, %r25;
    add.u32 %r24, %r24, %r26;
    cvt.u64.u32 %rd12, %r24;
    add.u64 %rd12, %rd9, %rd12;
    st.global.u32 [%rd12], %r13;

QX_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 9. ptq1_0_dp4a_gemv_f32 (v6: 4 ROWS PER WARP = 32 rows/CTA. Register-blocks
//    x_q8 across 4 output rows -> 4x fewer x_q8 loads on B=1, 16x data reuse
//    on B=4!)
//    Grid: (ceil(rows / 32), 1, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry ptq1_0_dp4a_gemv_f32(
    .param .u64 p_w,
    .param .u64 p_xq8,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .shared .align 16 .u32 sm_lut0[256];
    .shared .align 16 .s32 sm_lut4[256];
    .reg .u64 %rd<28>;
    .reg .u32 %r<48>;
    .reg .s32 %rs<20>;
    .reg .b16 %h<6>;
    .reg .f32 %f<36>;
    .reg .pred %p<14>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xq8];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;        // 0..255

    // Populate 2 KiB packed s8x4 trit LUT once
    mov.u32 %r14, %r3;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.u32 %r20, %r18, 1; and.b32 %r20, %r20, 255; and.b32 %r14, %r17, 255;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.u32 %r21, %r18, 1; and.b32 %r21, %r21, 255; and.b32 %r14, %r17, 255;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.u32 %r22, %r18, 1; and.b32 %r22, %r22, 255; and.b32 %r14, %r17, 255;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.u32 %r23, %r18, 1; and.b32 %r23, %r23, 255; and.b32 %r14, %r17, 255;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %rs0, %r18, 1;

    shl.b32 %r21, %r21, 8;
    shl.b32 %r22, %r22, 16;
    shl.b32 %r23, %r23, 24;
    or.b32 %r20, %r20, %r21;
    or.b32 %r20, %r20, %r22;
    or.b32 %r20, %r20, %r23;

    mov.u64 %rd16, sm_lut0;
    mov.u64 %rd17, sm_lut4;
    mul.wide.u32 %rd18, %r3, 4;
    add.u64 %rd19, %rd16, %rd18; st.shared.u32 [%rd19], %r20;
    add.u64 %rd19, %rd17, %rd18; st.shared.s32 [%rd19], %rs0;
    bar.sync 0;

    shr.u32 %r4, %r3, 5;        // warp_id in 0..8
    and.b32 %r5, %r3, 31;       // lane in 0..32
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 5;        // cta * 32
    shl.b32 %r9, %r4, 2;        // warp * 4
    add.u32 %r6, %r6, %r9;      // row0 = cta*32 + warp*4

    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra DP_EXIT;

    // Batch tile offset from ctaid.y * 4 (supports arbitrary batch >= 1!)
    mov.u32 %r34, %ctaid.y;
    shl.b32 %r34, %r34, 2;      // tok_base
    setp.ge.u32 %p0, %r34, %r2;
    @%p0 bra DP_EXIT;
    sub.u32 %r35, %r2, %r34;    // rem_batch >= 1

    // Clamped row pointers for row0..row3 so partial tail warps never fault.
    sub.u32 %r10, %r0, 1;       // rows - 1
    add.u32 %r31, %r6, 1; setp.lt.u32 %p10, %r31, %r0; min.u32 %r31, %r31, %r10;
    add.u32 %r32, %r6, 2; setp.lt.u32 %p11, %r32, %r0; min.u32 %r32, %r32, %r10;
    add.u32 %r33, %r6, 3; setp.lt.u32 %p12, %r33, %r0; min.u32 %r33, %r33, %r10;

    shr.u32 %r7, %r1, 7;        // nb = k / 128
    mul.lo.u32 %r8, %r7, 28;    // row_bytes
    mul.wide.u32 %rd21, %r6,  %r8; add.u64 %rd21, %rd0, %rd21; // w_row0
    mul.wide.u32 %rd22, %r31, %r8; add.u64 %rd22, %rd0, %rd22; // w_row1
    mul.wide.u32 %rd23, %r32, %r8; add.u64 %rd23, %rd0, %rd23; // w_row2
    mul.wide.u32 %rd24, %r33, %r8; add.u64 %rd24, %rd0, %rd24; // w_row3

    setp.lt.u32 %p1, %r5, 26;
    setp.lt.u32 %p3, %r5, 24;
    setp.gt.u32 %p4, %r35, 1;
    setp.gt.u32 %p5, %r35, 2;
    setp.gt.u32 %p6, %r35, 3;

    cvt.u64.u32 %rd4, %r5;       // lane
    mul.wide.u32 %rd5, %r5, 4;   // lane * 4
    mul.wide.u32 %rd6, %r2, 160; // x_blk_stride = total_batch * 160

    // 16 accumulators:
    //   row0: f0, f1, f2, f3   (tok 0..3)
    //   row1: f4, f5, f6, f7   (tok 0..3)
    //   row2: f8, f9, f10, f11 (tok 0..3)
    //   row3: f12, f13, f14, f15 (tok 0..3)
    mov.f32 %f0,  0f00000000; mov.f32 %f1,  0f00000000; mov.f32 %f2,  0f00000000; mov.f32 %f3,  0f00000000;
    mov.f32 %f4,  0f00000000; mov.f32 %f5,  0f00000000; mov.f32 %f6,  0f00000000; mov.f32 %f7,  0f00000000;
    mov.f32 %f8,  0f00000000; mov.f32 %f9,  0f00000000; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000; mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;

    @!%p1 bra DP_REDUCE;

    mov.u32 %r12, 0;
    mul.wide.u32 %rd25, %r34, 160;
    add.u64 %rd10, %rd1, %rd25; // blk_x_ptr = x_q8 + tok_base * 160

    setp.eq.u32 %p7, %r35, 1;
    @%p7 bra DP_B1_LOOP;
    setp.ge.u32 %p7, %r35, 4;
    @%p7 bra DP_B4_LOOP;
    bra DP_GEN_LOOP;

// =============================================================================
// DP4A Hot Path A: batch == 1, 4 ROWS PER WARP (loads x_q8 ONCE for 4 rows!)
// =============================================================================
DP_B1_LOOP:
    setp.ge.u32 %p7, %r12, %r7;
    @%p7 bra DP_REDUCE;

    // Load x_q8 ONCE for all 4 rows.
    add.u64 %rd15, %rd10, %rd5;
    ld.global.nc.u32 %r26, [%rd15];
    ld.global.nc.f32 %f20, [%rd10 + 128]; // dx
    @%p3 add.u64 %rd15, %rd10, %rd4;
    @%p3 ld.global.nc.s8 %rs3, [%rd15 + 104];

    // Row 0 -> f0
    add.u64 %rd11, %rd21, %rd4; ld.global.nc.u8 %r14, [%rd11]; ld.global.nc.b16 %h0, [%rd21 + 26]; cvt.f32.f16 %f21, %h0;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd13, %rd16, %rd12; ld.shared.u32 %r25, [%rd13];
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2;
    @%p3 add.u64 %rd14, %rd17, %rd12; @%p3 ld.shared.s32 %rs1, [%rd14]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2;
    cvt.rn.f32.s32 %f22, %rs2; mul.f32 %f21, %f21, %f20; fma.rn.f32 %f0, %f22, %f21, %f0;

    // Row 1 -> f4
    add.u64 %rd11, %rd22, %rd4; ld.global.nc.u8 %r14, [%rd11]; ld.global.nc.b16 %h0, [%rd22 + 26]; cvt.f32.f16 %f21, %h0;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd13, %rd16, %rd12; ld.shared.u32 %r25, [%rd13];
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2;
    @%p3 add.u64 %rd14, %rd17, %rd12; @%p3 ld.shared.s32 %rs1, [%rd14]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2;
    cvt.rn.f32.s32 %f22, %rs2; mul.f32 %f21, %f21, %f20; fma.rn.f32 %f4, %f22, %f21, %f4;

    // Row 2 -> f8
    add.u64 %rd11, %rd23, %rd4; ld.global.nc.u8 %r14, [%rd11]; ld.global.nc.b16 %h0, [%rd23 + 26]; cvt.f32.f16 %f21, %h0;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd13, %rd16, %rd12; ld.shared.u32 %r25, [%rd13];
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2;
    @%p3 add.u64 %rd14, %rd17, %rd12; @%p3 ld.shared.s32 %rs1, [%rd14]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2;
    cvt.rn.f32.s32 %f22, %rs2; mul.f32 %f21, %f21, %f20; fma.rn.f32 %f8, %f22, %f21, %f8;

    // Row 3 -> f12
    add.u64 %rd11, %rd24, %rd4; ld.global.nc.u8 %r14, [%rd11]; ld.global.nc.b16 %h0, [%rd24 + 26]; cvt.f32.f16 %f21, %h0;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd13, %rd16, %rd12; ld.shared.u32 %r25, [%rd13];
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2;
    @%p3 add.u64 %rd14, %rd17, %rd12; @%p3 ld.shared.s32 %rs1, [%rd14]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2;
    cvt.rn.f32.s32 %f22, %rs2; mul.f32 %f21, %f21, %f20; fma.rn.f32 %f12, %f22, %f21, %f12;

    add.u64 %rd21, %rd21, 28;
    add.u64 %rd22, %rd22, 28;
    add.u64 %rd23, %rd23, 28;
    add.u64 %rd24, %rd24, 28;
    add.u64 %rd10, %rd10, %rd6;
    add.u32 %r12, %r12, 1;
    bra DP_B1_LOOP;

// =============================================================================
// DP4A Hot Path B: batch == 4, 4 ROWS PER WARP (16x data reuse in registers!)
// =============================================================================
DP_B4_LOOP:
    setp.ge.u32 %p7, %r12, %r7;
    @%p7 bra DP_REDUCE;

    // Load ALL 4 tokens of x_q8 ONCE for all 4 rows.
    add.u64 %rd15, %rd10, %rd5;
    ld.global.nc.u32 %r26, [%rd15 +   0];
    ld.global.nc.u32 %r27, [%rd15 + 160];
    ld.global.nc.u32 %r28, [%rd15 + 320];
    ld.global.nc.u32 %r29, [%rd15 + 480];
    ld.global.nc.f32 %f20, [%rd10 + 128];
    ld.global.nc.f32 %f21, [%rd10 + 288];
    ld.global.nc.f32 %f22, [%rd10 + 448];
    ld.global.nc.f32 %f23, [%rd10 + 608];
    @%p3 add.u64 %rd20, %rd10, %rd4;
    @%p3 ld.global.nc.s8 %rs3, [%rd20 + 104];
    @%p3 ld.global.nc.s8 %rs4, [%rd20 + 264];
    @%p3 ld.global.nc.s8 %rs5, [%rd20 + 424];
    @%p3 ld.global.nc.s8 %rs6, [%rd20 + 584];

    // Row 0 -> f0..f3
    add.u64 %rd11, %rd21, %rd4; ld.global.nc.u8 %r14, [%rd11]; ld.global.nc.b16 %h0, [%rd21 + 26]; cvt.f32.f16 %f24, %h0;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd13, %rd16, %rd12; ld.shared.u32 %r25, [%rd13];
    @%p3 add.u64 %rd14, %rd17, %rd12; @%p3 ld.shared.s32 %rs1, [%rd14];
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f20; fma.rn.f32 %f0, %f25, %f26, %f0;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r27, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs4, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f21; fma.rn.f32 %f1, %f25, %f26, %f1;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r28, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs5, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f22; fma.rn.f32 %f2, %f25, %f26, %f2;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r29, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs6, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f23; fma.rn.f32 %f3, %f25, %f26, %f3;

    // Row 1 -> f4..f7
    add.u64 %rd11, %rd22, %rd4; ld.global.nc.u8 %r14, [%rd11]; ld.global.nc.b16 %h0, [%rd22 + 26]; cvt.f32.f16 %f24, %h0;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd13, %rd16, %rd12; ld.shared.u32 %r25, [%rd13];
    @%p3 add.u64 %rd14, %rd17, %rd12; @%p3 ld.shared.s32 %rs1, [%rd14];
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f20; fma.rn.f32 %f4, %f25, %f26, %f4;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r27, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs4, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f21; fma.rn.f32 %f5, %f25, %f26, %f5;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r28, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs5, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f22; fma.rn.f32 %f6, %f25, %f26, %f6;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r29, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs6, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f23; fma.rn.f32 %f7, %f25, %f26, %f7;

    // Row 2 -> f8..f11
    add.u64 %rd11, %rd23, %rd4; ld.global.nc.u8 %r14, [%rd11]; ld.global.nc.b16 %h0, [%rd23 + 26]; cvt.f32.f16 %f24, %h0;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd13, %rd16, %rd12; ld.shared.u32 %r25, [%rd13];
    @%p3 add.u64 %rd14, %rd17, %rd12; @%p3 ld.shared.s32 %rs1, [%rd14];
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f20; fma.rn.f32 %f8,  %f25, %f26, %f8;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r27, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs4, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f21; fma.rn.f32 %f9,  %f25, %f26, %f9;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r28, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs5, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f22; fma.rn.f32 %f10, %f25, %f26, %f10;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r29, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs6, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f23; fma.rn.f32 %f11, %f25, %f26, %f11;

    // Row 3 -> f12..f15
    add.u64 %rd11, %rd24, %rd4; ld.global.nc.u8 %r14, [%rd11]; ld.global.nc.b16 %h0, [%rd24 + 26]; cvt.f32.f16 %f24, %h0;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd13, %rd16, %rd12; ld.shared.u32 %r25, [%rd13];
    @%p3 add.u64 %rd14, %rd17, %rd12; @%p3 ld.shared.s32 %rs1, [%rd14];
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f20; fma.rn.f32 %f12, %f25, %f26, %f12;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r27, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs4, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f21; fma.rn.f32 %f13, %f25, %f26, %f13;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r28, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs5, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f22; fma.rn.f32 %f14, %f25, %f26, %f14;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r29, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs6, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f23; fma.rn.f32 %f15, %f25, %f26, %f15;

    add.u64 %rd21, %rd21, 28;
    add.u64 %rd22, %rd22, 28;
    add.u64 %rd23, %rd23, 28;
    add.u64 %rd24, %rd24, 28;
    add.u64 %rd10, %rd10, %rd6;
    add.u32 %r12, %r12, 1;
    bra DP_B4_LOOP;

// =============================================================================
// DP4A General Path: batch == 2 or 3, 4 rows/warp
// =============================================================================
DP_GEN_LOOP:
    setp.ge.u32 %p7, %r12, %r7;
    @%p7 bra DP_REDUCE;

    add.u64 %rd15, %rd10, %rd5;
    ld.global.nc.u32 %r26, [%rd15 +   0]; ld.global.nc.f32 %f20, [%rd10 + 128];
    ld.global.nc.u32 %r27, [%rd15 + 160]; ld.global.nc.f32 %f21, [%rd10 + 288];
    @%p5 ld.global.nc.u32 %r28, [%rd15 + 320]; @%p5 ld.global.nc.f32 %f22, [%rd10 + 448];
    @%p3 add.u64 %rd20, %rd10, %rd4;
    @%p3 ld.global.nc.s8 %rs3, [%rd20 + 104];
    @%p3 ld.global.nc.s8 %rs4, [%rd20 + 264];
    and.pred %p8, %p3, %p5;
    @%p8 ld.global.nc.s8 %rs5, [%rd20 + 424];

    // Row 0
    add.u64 %rd11, %rd21, %rd4; ld.global.nc.u8 %r14, [%rd11]; ld.global.nc.b16 %h0, [%rd21 + 26]; cvt.f32.f16 %f24, %h0;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd13, %rd16, %rd12; ld.shared.u32 %r25, [%rd13];
    @%p3 add.u64 %rd14, %rd17, %rd12; @%p3 ld.shared.s32 %rs1, [%rd14];
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f20; fma.rn.f32 %f0, %f25, %f26, %f0;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r27, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs4, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f21; fma.rn.f32 %f1, %f25, %f26, %f1;
    @%p5 mov.s32 %rs2, 0; @%p5 dp4a.s32.s32 %rs2, %r25, %r28, %rs2; @%p8 mad.lo.s32 %rs2, %rs1, %rs5, %rs2; @%p5 cvt.rn.f32.s32 %f25, %rs2; @%p5 mul.f32 %f26, %f24, %f22; @%p5 fma.rn.f32 %f2, %f25, %f26, %f2;

    // Row 1
    add.u64 %rd11, %rd22, %rd4; ld.global.nc.u8 %r14, [%rd11]; ld.global.nc.b16 %h0, [%rd22 + 26]; cvt.f32.f16 %f24, %h0;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd13, %rd16, %rd12; ld.shared.u32 %r25, [%rd13];
    @%p3 add.u64 %rd14, %rd17, %rd12; @%p3 ld.shared.s32 %rs1, [%rd14];
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f20; fma.rn.f32 %f4, %f25, %f26, %f4;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r27, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs4, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f21; fma.rn.f32 %f5, %f25, %f26, %f5;
    @%p5 mov.s32 %rs2, 0; @%p5 dp4a.s32.s32 %rs2, %r25, %r28, %rs2; @%p8 mad.lo.s32 %rs2, %rs1, %rs5, %rs2; @%p5 cvt.rn.f32.s32 %f25, %rs2; @%p5 mul.f32 %f26, %f24, %f22; @%p5 fma.rn.f32 %f6, %f25, %f26, %f6;

    // Row 2
    add.u64 %rd11, %rd23, %rd4; ld.global.nc.u8 %r14, [%rd11]; ld.global.nc.b16 %h0, [%rd23 + 26]; cvt.f32.f16 %f24, %h0;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd13, %rd16, %rd12; ld.shared.u32 %r25, [%rd13];
    @%p3 add.u64 %rd14, %rd17, %rd12; @%p3 ld.shared.s32 %rs1, [%rd14];
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f20; fma.rn.f32 %f8,  %f25, %f26, %f8;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r27, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs4, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f21; fma.rn.f32 %f9,  %f25, %f26, %f9;
    @%p5 mov.s32 %rs2, 0; @%p5 dp4a.s32.s32 %rs2, %r25, %r28, %rs2; @%p8 mad.lo.s32 %rs2, %rs1, %rs5, %rs2; @%p5 cvt.rn.f32.s32 %f25, %rs2; @%p5 mul.f32 %f26, %f24, %f22; @%p5 fma.rn.f32 %f10, %f25, %f26, %f10;

    // Row 3
    add.u64 %rd11, %rd24, %rd4; ld.global.nc.u8 %r14, [%rd11]; ld.global.nc.b16 %h0, [%rd24 + 26]; cvt.f32.f16 %f24, %h0;
    mul.wide.u32 %rd12, %r14, 4; add.u64 %rd13, %rd16, %rd12; ld.shared.u32 %r25, [%rd13];
    @%p3 add.u64 %rd14, %rd17, %rd12; @%p3 ld.shared.s32 %rs1, [%rd14];
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f20; fma.rn.f32 %f12, %f25, %f26, %f12;
    mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r27, %rs2; @%p3 mad.lo.s32 %rs2, %rs1, %rs4, %rs2; cvt.rn.f32.s32 %f25, %rs2; mul.f32 %f26, %f24, %f21; fma.rn.f32 %f13, %f25, %f26, %f13;
    @%p5 mov.s32 %rs2, 0; @%p5 dp4a.s32.s32 %rs2, %r25, %r28, %rs2; @%p8 mad.lo.s32 %rs2, %rs1, %rs5, %rs2; @%p5 cvt.rn.f32.s32 %f25, %rs2; @%p5 mul.f32 %f26, %f24, %f22; @%p5 fma.rn.f32 %f14, %f25, %f26, %f14;

    add.u64 %rd21, %rd21, 28;
    add.u64 %rd22, %rd22, 28;
    add.u64 %rd23, %rd23, 28;
    add.u64 %rd24, %rd24, 28;
    add.u64 %rd10, %rd10, %rd6;
    add.u32 %r12, %r12, 1;
    bra DP_GEN_LOOP;

DP_REDUCE:
    // Tok 0 for rows 0..3 (f0, f4, f8, f12)
    shfl.sync.bfly.b32 %f30, %f0,  16, 31, 0xffffffff; add.f32 %f0,  %f0,  %f30;
    shfl.sync.bfly.b32 %f30, %f0,   8, 31, 0xffffffff; add.f32 %f0,  %f0,  %f30;
    shfl.sync.bfly.b32 %f30, %f0,   4, 31, 0xffffffff; add.f32 %f0,  %f0,  %f30;
    shfl.sync.bfly.b32 %f30, %f0,   2, 31, 0xffffffff; add.f32 %f0,  %f0,  %f30;
    shfl.sync.bfly.b32 %f30, %f0,   1, 31, 0xffffffff; add.f32 %f0,  %f0,  %f30;

    shfl.sync.bfly.b32 %f30, %f4,  16, 31, 0xffffffff; add.f32 %f4,  %f4,  %f30;
    shfl.sync.bfly.b32 %f30, %f4,   8, 31, 0xffffffff; add.f32 %f4,  %f4,  %f30;
    shfl.sync.bfly.b32 %f30, %f4,   4, 31, 0xffffffff; add.f32 %f4,  %f4,  %f30;
    shfl.sync.bfly.b32 %f30, %f4,   2, 31, 0xffffffff; add.f32 %f4,  %f4,  %f30;
    shfl.sync.bfly.b32 %f30, %f4,   1, 31, 0xffffffff; add.f32 %f4,  %f4,  %f30;

    shfl.sync.bfly.b32 %f30, %f8,  16, 31, 0xffffffff; add.f32 %f8,  %f8,  %f30;
    shfl.sync.bfly.b32 %f30, %f8,   8, 31, 0xffffffff; add.f32 %f8,  %f8,  %f30;
    shfl.sync.bfly.b32 %f30, %f8,   4, 31, 0xffffffff; add.f32 %f8,  %f8,  %f30;
    shfl.sync.bfly.b32 %f30, %f8,   2, 31, 0xffffffff; add.f32 %f8,  %f8,  %f30;
    shfl.sync.bfly.b32 %f30, %f8,   1, 31, 0xffffffff; add.f32 %f8,  %f8,  %f30;

    shfl.sync.bfly.b32 %f30, %f12, 16, 31, 0xffffffff; add.f32 %f12, %f12, %f30;
    shfl.sync.bfly.b32 %f30, %f12,  8, 31, 0xffffffff; add.f32 %f12, %f12, %f30;
    shfl.sync.bfly.b32 %f30, %f12,  4, 31, 0xffffffff; add.f32 %f12, %f12, %f30;
    shfl.sync.bfly.b32 %f30, %f12,  2, 31, 0xffffffff; add.f32 %f12, %f12, %f30;
    shfl.sync.bfly.b32 %f30, %f12,  1, 31, 0xffffffff; add.f32 %f12, %f12, %f30;

    @!%p4 bra DP_STORE;
    // Tok 1 for rows 0..3 (f1, f5, f9, f13)
    shfl.sync.bfly.b32 %f30, %f1,  16, 31, 0xffffffff; add.f32 %f1,  %f1,  %f30;
    shfl.sync.bfly.b32 %f30, %f1,   8, 31, 0xffffffff; add.f32 %f1,  %f1,  %f30;
    shfl.sync.bfly.b32 %f30, %f1,   4, 31, 0xffffffff; add.f32 %f1,  %f1,  %f30;
    shfl.sync.bfly.b32 %f30, %f1,   2, 31, 0xffffffff; add.f32 %f1,  %f1,  %f30;
    shfl.sync.bfly.b32 %f30, %f1,   1, 31, 0xffffffff; add.f32 %f1,  %f1,  %f30;

    shfl.sync.bfly.b32 %f30, %f5,  16, 31, 0xffffffff; add.f32 %f5,  %f5,  %f30;
    shfl.sync.bfly.b32 %f30, %f5,   8, 31, 0xffffffff; add.f32 %f5,  %f5,  %f30;
    shfl.sync.bfly.b32 %f30, %f5,   4, 31, 0xffffffff; add.f32 %f5,  %f5,  %f30;
    shfl.sync.bfly.b32 %f30, %f5,   2, 31, 0xffffffff; add.f32 %f5,  %f5,  %f30;
    shfl.sync.bfly.b32 %f30, %f5,   1, 31, 0xffffffff; add.f32 %f5,  %f5,  %f30;

    shfl.sync.bfly.b32 %f30, %f9,  16, 31, 0xffffffff; add.f32 %f9,  %f9,  %f30;
    shfl.sync.bfly.b32 %f30, %f9,   8, 31, 0xffffffff; add.f32 %f9,  %f9,  %f30;
    shfl.sync.bfly.b32 %f30, %f9,   4, 31, 0xffffffff; add.f32 %f9,  %f9,  %f30;
    shfl.sync.bfly.b32 %f30, %f9,   2, 31, 0xffffffff; add.f32 %f9,  %f9,  %f30;
    shfl.sync.bfly.b32 %f30, %f9,   1, 31, 0xffffffff; add.f32 %f9,  %f9,  %f30;

    shfl.sync.bfly.b32 %f30, %f13, 16, 31, 0xffffffff; add.f32 %f13, %f13, %f30;
    shfl.sync.bfly.b32 %f30, %f13,  8, 31, 0xffffffff; add.f32 %f13, %f13, %f30;
    shfl.sync.bfly.b32 %f30, %f13,  4, 31, 0xffffffff; add.f32 %f13, %f13, %f30;
    shfl.sync.bfly.b32 %f30, %f13,  2, 31, 0xffffffff; add.f32 %f13, %f13, %f30;
    shfl.sync.bfly.b32 %f30, %f13,  1, 31, 0xffffffff; add.f32 %f13, %f13, %f30;

    @!%p5 bra DP_STORE;
    // Tok 2 for rows 0..3 (f2, f6, f10, f14)
    shfl.sync.bfly.b32 %f30, %f2,  16, 31, 0xffffffff; add.f32 %f2,  %f2,  %f30;
    shfl.sync.bfly.b32 %f30, %f2,   8, 31, 0xffffffff; add.f32 %f2,  %f2,  %f30;
    shfl.sync.bfly.b32 %f30, %f2,   4, 31, 0xffffffff; add.f32 %f2,  %f2,  %f30;
    shfl.sync.bfly.b32 %f30, %f2,   2, 31, 0xffffffff; add.f32 %f2,  %f2,  %f30;
    shfl.sync.bfly.b32 %f30, %f2,   1, 31, 0xffffffff; add.f32 %f2,  %f2,  %f30;

    shfl.sync.bfly.b32 %f30, %f6,  16, 31, 0xffffffff; add.f32 %f6,  %f6,  %f30;
    shfl.sync.bfly.b32 %f30, %f6,   8, 31, 0xffffffff; add.f32 %f6,  %f6,  %f30;
    shfl.sync.bfly.b32 %f30, %f6,   4, 31, 0xffffffff; add.f32 %f6,  %f6,  %f30;
    shfl.sync.bfly.b32 %f30, %f6,   2, 31, 0xffffffff; add.f32 %f6,  %f6,  %f30;
    shfl.sync.bfly.b32 %f30, %f6,   1, 31, 0xffffffff; add.f32 %f6,  %f6,  %f30;

    shfl.sync.bfly.b32 %f30, %f10, 16, 31, 0xffffffff; add.f32 %f10, %f10, %f30;
    shfl.sync.bfly.b32 %f30, %f10,  8, 31, 0xffffffff; add.f32 %f10, %f10, %f30;
    shfl.sync.bfly.b32 %f30, %f10,  4, 31, 0xffffffff; add.f32 %f10, %f10, %f30;
    shfl.sync.bfly.b32 %f30, %f10,  2, 31, 0xffffffff; add.f32 %f10, %f10, %f30;
    shfl.sync.bfly.b32 %f30, %f10,  1, 31, 0xffffffff; add.f32 %f10, %f10, %f30;

    shfl.sync.bfly.b32 %f30, %f14, 16, 31, 0xffffffff; add.f32 %f14, %f14, %f30;
    shfl.sync.bfly.b32 %f30, %f14,  8, 31, 0xffffffff; add.f32 %f14, %f14, %f30;
    shfl.sync.bfly.b32 %f30, %f14,  4, 31, 0xffffffff; add.f32 %f14, %f14, %f30;
    shfl.sync.bfly.b32 %f30, %f14,  2, 31, 0xffffffff; add.f32 %f14, %f14, %f30;
    shfl.sync.bfly.b32 %f30, %f14,  1, 31, 0xffffffff; add.f32 %f14, %f14, %f30;

    @!%p6 bra DP_STORE;
    // Tok 3 for rows 0..3 (f3, f7, f11, f15)
    shfl.sync.bfly.b32 %f30, %f3,  16, 31, 0xffffffff; add.f32 %f3,  %f3,  %f30;
    shfl.sync.bfly.b32 %f30, %f3,   8, 31, 0xffffffff; add.f32 %f3,  %f3,  %f30;
    shfl.sync.bfly.b32 %f30, %f3,   4, 31, 0xffffffff; add.f32 %f3,  %f3,  %f30;
    shfl.sync.bfly.b32 %f30, %f3,   2, 31, 0xffffffff; add.f32 %f3,  %f3,  %f30;
    shfl.sync.bfly.b32 %f30, %f3,   1, 31, 0xffffffff; add.f32 %f3,  %f3,  %f30;

    shfl.sync.bfly.b32 %f30, %f7,  16, 31, 0xffffffff; add.f32 %f7,  %f7,  %f30;
    shfl.sync.bfly.b32 %f30, %f7,   8, 31, 0xffffffff; add.f32 %f7,  %f7,  %f30;
    shfl.sync.bfly.b32 %f30, %f7,   4, 31, 0xffffffff; add.f32 %f7,  %f7,  %f30;
    shfl.sync.bfly.b32 %f30, %f7,   2, 31, 0xffffffff; add.f32 %f7,  %f7,  %f30;
    shfl.sync.bfly.b32 %f30, %f7,   1, 31, 0xffffffff; add.f32 %f7,  %f7,  %f30;

    shfl.sync.bfly.b32 %f30, %f11, 16, 31, 0xffffffff; add.f32 %f11, %f11, %f30;
    shfl.sync.bfly.b32 %f30, %f11,  8, 31, 0xffffffff; add.f32 %f11, %f11, %f30;
    shfl.sync.bfly.b32 %f30, %f11,  4, 31, 0xffffffff; add.f32 %f11, %f11, %f30;
    shfl.sync.bfly.b32 %f30, %f11,  2, 31, 0xffffffff; add.f32 %f11, %f11, %f30;
    shfl.sync.bfly.b32 %f30, %f11,  1, 31, 0xffffffff; add.f32 %f11, %f11, %f30;

    shfl.sync.bfly.b32 %f30, %f15, 16, 31, 0xffffffff; add.f32 %f15, %f15, %f30;
    shfl.sync.bfly.b32 %f30, %f15,  8, 31, 0xffffffff; add.f32 %f15, %f15, %f30;
    shfl.sync.bfly.b32 %f30, %f15,  4, 31, 0xffffffff; add.f32 %f15, %f15, %f30;
    shfl.sync.bfly.b32 %f30, %f15,  2, 31, 0xffffffff; add.f32 %f15, %f15, %f30;
    shfl.sync.bfly.b32 %f30, %f15,  1, 31, 0xffffffff; add.f32 %f15, %f15, %f30;

DP_STORE:
    setp.ne.u32 %p9, %r5, 0;
    @%p9 bra DP_EXIT;

    mul.wide.u32 %rd13, %r0, 4; // y_row_bytes = rows * 4
    mul.wide.u32 %rd26, %r34, %r0;
    shl.b64 %rd26, %rd26, 2;    // tok_base * rows * 4
    mul.wide.u32 %rd14, %r6, 4;
    add.u64 %rd14, %rd14, %rd26;
    add.u64 %rd14, %rd2, %rd14;
    // Tok 0
    st.global.f32 [%rd14 +  0], %f0;
    @%p10 st.global.f32 [%rd14 +  4], %f4;
    @%p11 st.global.f32 [%rd14 +  8], %f8;
    @%p12 st.global.f32 [%rd14 + 12], %f12;
    @!%p4 bra DP_EXIT;
    // Tok 1
    add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14 +  0], %f1;
    @%p10 st.global.f32 [%rd14 +  4], %f5;
    @%p11 st.global.f32 [%rd14 +  8], %f9;
    @%p12 st.global.f32 [%rd14 + 12], %f13;
    @!%p5 bra DP_EXIT;
    // Tok 2
    add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14 +  0], %f2;
    @%p10 st.global.f32 [%rd14 +  4], %f6;
    @%p11 st.global.f32 [%rd14 +  8], %f10;
    @%p12 st.global.f32 [%rd14 + 12], %f14;
    @!%p6 bra DP_EXIT;
    // Tok 3
    add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14 +  0], %f3;
    @%p10 st.global.f32 [%rd14 +  4], %f7;
    @%p11 st.global.f32 [%rd14 +  8], %f11;
    @%p12 st.global.f32 [%rd14 + 12], %f15;

DP_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 10. ptq1_0_dp4a_gemm_b16_f32: INT8 dp4a.s32.s32 PTQ1_0 GEMM for batch == 16.
//     Reads each 28B PTQ1_0 block + 2 KiB LUT ONCE for ALL 16 tokens.
//     Grid: (ceil(rows / 8), 1, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry ptq1_0_dp4a_gemm_b16_f32(
    .param .u64 p_w,
    .param .u64 p_xq8,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k
) {
    .shared .align 16 .u32 sm16_lut0[256];
    .shared .align 16 .s32 sm16_lut4[256];
    .reg .u64 %rd<22>;
    .reg .u32 %r<32>;
    .reg .s32 %rs<8>;
    .reg .b16 %h<4>;
    .reg .f32 %f<24>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xq8];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];

    mov.u32 %r3, %tid.x;

    mov.u32 %r14, %r3;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.u32 %r20, %r18, 1; and.b32 %r20, %r20, 255; and.b32 %r14, %r17, 255;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.u32 %r21, %r18, 1; and.b32 %r21, %r21, 255; and.b32 %r14, %r17, 255;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.u32 %r22, %r18, 1; and.b32 %r22, %r22, 255; and.b32 %r14, %r17, 255;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.u32 %r23, %r18, 1; and.b32 %r23, %r23, 255; and.b32 %r14, %r17, 255;
    mul.lo.u32 %r17, %r14, 3; shr.u32 %r18, %r17, 8; sub.s32 %rs0, %r18, 1;

    shl.b32 %r21, %r21, 8;
    shl.b32 %r22, %r22, 16;
    shl.b32 %r23, %r23, 24;
    or.b32 %r20, %r20, %r21;
    or.b32 %r20, %r20, %r22;
    or.b32 %r20, %r20, %r23;

    mov.u64 %rd16, sm16_lut0;
    mov.u64 %rd17, sm16_lut4;
    mul.wide.u32 %rd18, %r3, 4;
    add.u64 %rd19, %rd16, %rd18; st.shared.u32 [%rd19], %r20;
    add.u64 %rd19, %rd17, %rd18; st.shared.s32 [%rd19], %rs0;
    bar.sync 0;

    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 3;
    add.u32 %r6, %r6, %r4;

    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra DP16_EXIT;

    shr.u32 %r7, %r1, 7;        // nb = k / 128
    mul.lo.u32 %r8, %r7, 28;
    mul.wide.u32 %rd3, %r6, %r8;
    add.u64 %rd3, %rd0, %rd3;

    setp.lt.u32 %p1, %r5, 26;
    setp.lt.u32 %p3, %r5, 24;

    cvt.u64.u32 %rd4, %r5;
    mul.wide.u32 %rd5, %r5, 4;

    mov.f32 %f0,  0f00000000; mov.f32 %f1,  0f00000000; mov.f32 %f2,  0f00000000; mov.f32 %f3,  0f00000000;
    mov.f32 %f4,  0f00000000; mov.f32 %f5,  0f00000000; mov.f32 %f6,  0f00000000; mov.f32 %f7,  0f00000000;
    mov.f32 %f8,  0f00000000; mov.f32 %f9,  0f00000000; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000; mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;

    @!%p1 bra DP16_REDUCE;

    mov.u32 %r12, 0;
    mov.u64 %rd9, %rd3;
    mov.u64 %rd10, %rd1;

DP16_LOOP:
    setp.ge.u32 %p7, %r12, %r7;
    @%p7 bra DP16_REDUCE;

    add.u64 %rd11, %rd9, %rd4;
    ld.global.nc.u8 %r14, [%rd11];
    ld.global.nc.b16 %h0, [%rd9 + 26];
    cvt.f32.f16 %f16, %h0;      // d_w

    mul.wide.u32 %rd12, %r14, 4;
    add.u64 %rd13, %rd16, %rd12; ld.shared.u32 %r25, [%rd13];
    @%p3 add.u64 %rd14, %rd17, %rd12;
    @%p3 ld.shared.s32 %rs1, [%rd14];

    add.u64 %rd15, %rd10, %rd5;
    add.u64 %rd20, %rd10, %rd4;

    // 16 tokens unrolled (immediate offsets +0..+2400!)
    ld.global.nc.u32 %r26, [%rd15 +    0]; ld.global.nc.f32 %f17, [%rd10 +  128]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 +  104]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f0,  %f18, %f19, %f0;
    ld.global.nc.u32 %r26, [%rd15 +  160]; ld.global.nc.f32 %f17, [%rd10 +  288]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 +  264]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f1,  %f18, %f19, %f1;
    ld.global.nc.u32 %r26, [%rd15 +  320]; ld.global.nc.f32 %f17, [%rd10 +  448]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 +  424]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f2,  %f18, %f19, %f2;
    ld.global.nc.u32 %r26, [%rd15 +  480]; ld.global.nc.f32 %f17, [%rd10 +  608]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 +  584]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f3,  %f18, %f19, %f3;
    ld.global.nc.u32 %r26, [%rd15 +  640]; ld.global.nc.f32 %f17, [%rd10 +  768]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 +  744]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f4,  %f18, %f19, %f4;
    ld.global.nc.u32 %r26, [%rd15 +  800]; ld.global.nc.f32 %f17, [%rd10 +  928]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 +  904]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f5,  %f18, %f19, %f5;
    ld.global.nc.u32 %r26, [%rd15 +  960]; ld.global.nc.f32 %f17, [%rd10 + 1088]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 + 1064]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f6,  %f18, %f19, %f6;
    ld.global.nc.u32 %r26, [%rd15 + 1120]; ld.global.nc.f32 %f17, [%rd10 + 1248]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 + 1224]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f7,  %f18, %f19, %f7;
    ld.global.nc.u32 %r26, [%rd15 + 1280]; ld.global.nc.f32 %f17, [%rd10 + 1408]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 + 1384]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f8,  %f18, %f19, %f8;
    ld.global.nc.u32 %r26, [%rd15 + 1440]; ld.global.nc.f32 %f17, [%rd10 + 1568]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 + 1544]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f9,  %f18, %f19, %f9;
    ld.global.nc.u32 %r26, [%rd15 + 1600]; ld.global.nc.f32 %f17, [%rd10 + 1728]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 + 1704]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f10, %f18, %f19, %f10;
    ld.global.nc.u32 %r26, [%rd15 + 1760]; ld.global.nc.f32 %f17, [%rd10 + 1888]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 + 1864]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f11, %f18, %f19, %f11;
    ld.global.nc.u32 %r26, [%rd15 + 1920]; ld.global.nc.f32 %f17, [%rd10 + 2048]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 + 2024]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f12, %f18, %f19, %f12;
    ld.global.nc.u32 %r26, [%rd15 + 2080]; ld.global.nc.f32 %f17, [%rd10 + 2208]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 + 2184]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f13, %f18, %f19, %f13;
    ld.global.nc.u32 %r26, [%rd15 + 2240]; ld.global.nc.f32 %f17, [%rd10 + 2368]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 + 2344]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f14, %f18, %f19, %f14;
    ld.global.nc.u32 %r26, [%rd15 + 2400]; ld.global.nc.f32 %f17, [%rd10 + 2528]; mov.s32 %rs2, 0; dp4a.s32.s32 %rs2, %r25, %r26, %rs2; @%p3 ld.global.nc.s8 %rs3, [%rd20 + 2504]; @%p3 mad.lo.s32 %rs2, %rs1, %rs3, %rs2; cvt.rn.f32.s32 %f18, %rs2; mul.f32 %f19, %f16, %f17; fma.rn.f32 %f15, %f18, %f19, %f15;

    add.u64 %rd9, %rd9, 28;
    add.u64 %rd10, %rd10, 2560;
    add.u32 %r12, %r12, 1;
    bra DP16_LOOP;

DP16_REDUCE:
    shfl.sync.bfly.b32 %f20, %f0,  16, 31, 0xffffffff; add.f32 %f0,  %f0,  %f20;
    shfl.sync.bfly.b32 %f20, %f0,   8, 31, 0xffffffff; add.f32 %f0,  %f0,  %f20;
    shfl.sync.bfly.b32 %f20, %f0,   4, 31, 0xffffffff; add.f32 %f0,  %f0,  %f20;
    shfl.sync.bfly.b32 %f20, %f0,   2, 31, 0xffffffff; add.f32 %f0,  %f0,  %f20;
    shfl.sync.bfly.b32 %f20, %f0,   1, 31, 0xffffffff; add.f32 %f0,  %f0,  %f20;

    shfl.sync.bfly.b32 %f20, %f1,  16, 31, 0xffffffff; add.f32 %f1,  %f1,  %f20;
    shfl.sync.bfly.b32 %f20, %f1,   8, 31, 0xffffffff; add.f32 %f1,  %f1,  %f20;
    shfl.sync.bfly.b32 %f20, %f1,   4, 31, 0xffffffff; add.f32 %f1,  %f1,  %f20;
    shfl.sync.bfly.b32 %f20, %f1,   2, 31, 0xffffffff; add.f32 %f1,  %f1,  %f20;
    shfl.sync.bfly.b32 %f20, %f1,   1, 31, 0xffffffff; add.f32 %f1,  %f1,  %f20;

    shfl.sync.bfly.b32 %f20, %f2,  16, 31, 0xffffffff; add.f32 %f2,  %f2,  %f20;
    shfl.sync.bfly.b32 %f20, %f2,   8, 31, 0xffffffff; add.f32 %f2,  %f2,  %f20;
    shfl.sync.bfly.b32 %f20, %f2,   4, 31, 0xffffffff; add.f32 %f2,  %f2,  %f20;
    shfl.sync.bfly.b32 %f20, %f2,   2, 31, 0xffffffff; add.f32 %f2,  %f2,  %f20;
    shfl.sync.bfly.b32 %f20, %f2,   1, 31, 0xffffffff; add.f32 %f2,  %f2,  %f20;

    shfl.sync.bfly.b32 %f20, %f3,  16, 31, 0xffffffff; add.f32 %f3,  %f3,  %f20;
    shfl.sync.bfly.b32 %f20, %f3,   8, 31, 0xffffffff; add.f32 %f3,  %f3,  %f20;
    shfl.sync.bfly.b32 %f20, %f3,   4, 31, 0xffffffff; add.f32 %f3,  %f3,  %f20;
    shfl.sync.bfly.b32 %f20, %f3,   2, 31, 0xffffffff; add.f32 %f3,  %f3,  %f20;
    shfl.sync.bfly.b32 %f20, %f3,   1, 31, 0xffffffff; add.f32 %f3,  %f3,  %f20;

    shfl.sync.bfly.b32 %f20, %f4,  16, 31, 0xffffffff; add.f32 %f4,  %f4,  %f20;
    shfl.sync.bfly.b32 %f20, %f4,   8, 31, 0xffffffff; add.f32 %f4,  %f4,  %f20;
    shfl.sync.bfly.b32 %f20, %f4,   4, 31, 0xffffffff; add.f32 %f4,  %f4,  %f20;
    shfl.sync.bfly.b32 %f20, %f4,   2, 31, 0xffffffff; add.f32 %f4,  %f4,  %f20;
    shfl.sync.bfly.b32 %f20, %f4,   1, 31, 0xffffffff; add.f32 %f4,  %f4,  %f20;

    shfl.sync.bfly.b32 %f20, %f5,  16, 31, 0xffffffff; add.f32 %f5,  %f5,  %f20;
    shfl.sync.bfly.b32 %f20, %f5,   8, 31, 0xffffffff; add.f32 %f5,  %f5,  %f20;
    shfl.sync.bfly.b32 %f20, %f5,   4, 31, 0xffffffff; add.f32 %f5,  %f5,  %f20;
    shfl.sync.bfly.b32 %f20, %f5,   2, 31, 0xffffffff; add.f32 %f5,  %f5,  %f20;
    shfl.sync.bfly.b32 %f20, %f5,   1, 31, 0xffffffff; add.f32 %f5,  %f5,  %f20;

    shfl.sync.bfly.b32 %f20, %f6,  16, 31, 0xffffffff; add.f32 %f6,  %f6,  %f20;
    shfl.sync.bfly.b32 %f20, %f6,   8, 31, 0xffffffff; add.f32 %f6,  %f6,  %f20;
    shfl.sync.bfly.b32 %f20, %f6,   4, 31, 0xffffffff; add.f32 %f6,  %f6,  %f20;
    shfl.sync.bfly.b32 %f20, %f6,   2, 31, 0xffffffff; add.f32 %f6,  %f6,  %f20;
    shfl.sync.bfly.b32 %f20, %f6,   1, 31, 0xffffffff; add.f32 %f6,  %f6,  %f20;

    shfl.sync.bfly.b32 %f20, %f7,  16, 31, 0xffffffff; add.f32 %f7,  %f7,  %f20;
    shfl.sync.bfly.b32 %f20, %f7,   8, 31, 0xffffffff; add.f32 %f7,  %f7,  %f20;
    shfl.sync.bfly.b32 %f20, %f7,   4, 31, 0xffffffff; add.f32 %f7,  %f7,  %f20;
    shfl.sync.bfly.b32 %f20, %f7,   2, 31, 0xffffffff; add.f32 %f7,  %f7,  %f20;
    shfl.sync.bfly.b32 %f20, %f7,   1, 31, 0xffffffff; add.f32 %f7,  %f7,  %f20;

    shfl.sync.bfly.b32 %f20, %f8,  16, 31, 0xffffffff; add.f32 %f8,  %f8,  %f20;
    shfl.sync.bfly.b32 %f20, %f8,   8, 31, 0xffffffff; add.f32 %f8,  %f8,  %f20;
    shfl.sync.bfly.b32 %f20, %f8,   4, 31, 0xffffffff; add.f32 %f8,  %f8,  %f20;
    shfl.sync.bfly.b32 %f20, %f8,   2, 31, 0xffffffff; add.f32 %f8,  %f8,  %f20;
    shfl.sync.bfly.b32 %f20, %f8,   1, 31, 0xffffffff; add.f32 %f8,  %f8,  %f20;

    shfl.sync.bfly.b32 %f20, %f9,  16, 31, 0xffffffff; add.f32 %f9,  %f9,  %f20;
    shfl.sync.bfly.b32 %f20, %f9,   8, 31, 0xffffffff; add.f32 %f9,  %f9,  %f20;
    shfl.sync.bfly.b32 %f20, %f9,   4, 31, 0xffffffff; add.f32 %f9,  %f9,  %f20;
    shfl.sync.bfly.b32 %f20, %f9,   2, 31, 0xffffffff; add.f32 %f9,  %f9,  %f20;
    shfl.sync.bfly.b32 %f20, %f9,   1, 31, 0xffffffff; add.f32 %f9,  %f9,  %f20;

    shfl.sync.bfly.b32 %f20, %f10, 16, 31, 0xffffffff; add.f32 %f10, %f10, %f20;
    shfl.sync.bfly.b32 %f20, %f10,  8, 31, 0xffffffff; add.f32 %f10, %f10, %f20;
    shfl.sync.bfly.b32 %f20, %f10,  4, 31, 0xffffffff; add.f32 %f10, %f10, %f20;
    shfl.sync.bfly.b32 %f20, %f10,  2, 31, 0xffffffff; add.f32 %f10, %f10, %f20;
    shfl.sync.bfly.b32 %f20, %f10,  1, 31, 0xffffffff; add.f32 %f10, %f10, %f20;

    shfl.sync.bfly.b32 %f20, %f11, 16, 31, 0xffffffff; add.f32 %f11, %f11, %f20;
    shfl.sync.bfly.b32 %f20, %f11,  8, 31, 0xffffffff; add.f32 %f11, %f11, %f20;
    shfl.sync.bfly.b32 %f20, %f11,  4, 31, 0xffffffff; add.f32 %f11, %f11, %f20;
    shfl.sync.bfly.b32 %f20, %f11,  2, 31, 0xffffffff; add.f32 %f11, %f11, %f20;
    shfl.sync.bfly.b32 %f20, %f11,  1, 31, 0xffffffff; add.f32 %f11, %f11, %f20;

    shfl.sync.bfly.b32 %f20, %f12, 16, 31, 0xffffffff; add.f32 %f12, %f12, %f20;
    shfl.sync.bfly.b32 %f20, %f12,  8, 31, 0xffffffff; add.f32 %f12, %f12, %f20;
    shfl.sync.bfly.b32 %f20, %f12,  4, 31, 0xffffffff; add.f32 %f12, %f12, %f20;
    shfl.sync.bfly.b32 %f20, %f12,  2, 31, 0xffffffff; add.f32 %f12, %f12, %f20;
    shfl.sync.bfly.b32 %f20, %f12,  1, 31, 0xffffffff; add.f32 %f12, %f12, %f20;

    shfl.sync.bfly.b32 %f20, %f13, 16, 31, 0xffffffff; add.f32 %f13, %f13, %f20;
    shfl.sync.bfly.b32 %f20, %f13,  8, 31, 0xffffffff; add.f32 %f13, %f13, %f20;
    shfl.sync.bfly.b32 %f20, %f13,  4, 31, 0xffffffff; add.f32 %f13, %f13, %f20;
    shfl.sync.bfly.b32 %f20, %f13,  2, 31, 0xffffffff; add.f32 %f13, %f13, %f20;
    shfl.sync.bfly.b32 %f20, %f13,  1, 31, 0xffffffff; add.f32 %f13, %f13, %f20;

    shfl.sync.bfly.b32 %f20, %f14, 16, 31, 0xffffffff; add.f32 %f14, %f14, %f20;
    shfl.sync.bfly.b32 %f20, %f14,  8, 31, 0xffffffff; add.f32 %f14, %f14, %f20;
    shfl.sync.bfly.b32 %f20, %f14,  4, 31, 0xffffffff; add.f32 %f14, %f14, %f20;
    shfl.sync.bfly.b32 %f20, %f14,  2, 31, 0xffffffff; add.f32 %f14, %f14, %f20;
    shfl.sync.bfly.b32 %f20, %f14,  1, 31, 0xffffffff; add.f32 %f14, %f14, %f20;

    shfl.sync.bfly.b32 %f20, %f15, 16, 31, 0xffffffff; add.f32 %f15, %f15, %f20;
    shfl.sync.bfly.b32 %f20, %f15,  8, 31, 0xffffffff; add.f32 %f15, %f15, %f20;
    shfl.sync.bfly.b32 %f20, %f15,  4, 31, 0xffffffff; add.f32 %f15, %f15, %f20;
    shfl.sync.bfly.b32 %f20, %f15,  2, 31, 0xffffffff; add.f32 %f15, %f15, %f20;
    shfl.sync.bfly.b32 %f20, %f15,  1, 31, 0xffffffff; add.f32 %f15, %f15, %f20;

    setp.ne.u32 %p8, %r5, 0;
    @%p8 bra DP16_EXIT;

    mul.wide.u32 %rd13, %r0, 4;
    mul.wide.u32 %rd14, %r6, 4;
    add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f0;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f1;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f2;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f3;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f4;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f5;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f6;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f7;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f8;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f9;  add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f10; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f12; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f13; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f14; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14], %f15;

DP16_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 11. ptq1_0_mma_pack16_n8_f32: Coalesced 16-row PACK16 weights + Hardware
//     Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`.
//     4 warps/CTA = 64 rows/CTA, 8 tokens/tile (handles B=1..8, arbitrary B via grid.y).
//     Grid: (ceil(rows / 64), ceil(batch / 8), 1), Block: (128, 1, 1).
//     Requires `rows % 16 == 0` and `k % 128 == 0`.
//     Uses zero-shared-memory, zero-barrier 2-byte SWAR ALU trit unpacking
//     (bit-identical to the 256-entry LUT, zero bank conflicts, zero prologue).
// -----------------------------------------------------------------------------
.visible .entry ptq1_0_mma_pack16_n8_f32(
    .param .u64 p_w,
    .param .u64 p_xq8,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
)
    .maxntid 128, 1, 1
{
    .reg .u64 %rd<12>;
    .reg .u32 %r<44>;
    .reg .s32 %rs<4>;
    .reg .b16 %h<2>;
    .reg .f32 %f<12>;
    .reg .pred %p<8>;
    .reg .u32 %rq<5>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xq8];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;      // warp_id
    and.b32 %r5, %r3, 31;     // lane
    shr.u32 %r6, %r5, 2;      // g = lane >> 2
    and.b32 %r7, %r5, 3;      // t = lane & 3

    mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 2; add.u32 %r8, %r8, %r4;
    shl.b32 %r9, %r8, 4;
    setp.lt.u32 %p0, %r9, %r0;
    mov.u32 %r10, %ctaid.y; shl.b32 %r10, %r10, 3;
    setp.lt.u32 %p3, %r10, %r2;
    and.pred %p0, %p0, %p3;
    @!%p0 bra N8O_EXIT;

    shr.u32 %r11, %r1, 7;     // nb = k / 128
    mov.u32 %r12, %nctaid.z;
    mov.u32 %r13, %ctaid.z;
    add.u32 %r14, %r11, %r12; sub.u32 %r14, %r14, 1; div.u32 %r14, %r14, %r12;
    mul.lo.u32 %r18, %r13, %r14;
    add.u32 %r19, %r18, %r14; min.u32 %r19, %r19, %r11;
    sub.s32 %r36, %r19, %r18; max.s32 %r36, %r36, 0;

    // Issue initial 5 weight prefetches early so DRAM latency overlaps offset setup.
    mad.lo.u32 %r12, %r8, %r11, %r18;
    mul.lo.u32 %r12, %r12, 448;
    shl.b32 %r13, %r5, 2; add.u32 %r37, %r12, %r13;
    shl.b32 %r13, %r6, 2; add.u32 %r38, %r12, %r13;

    setp.ne.u32 %p7, %r36, 0;
    cvt.u64.u32 %rd3, %r37; add.u64 %rd3, %rd0, %rd3;
    cvt.u64.u32 %rd4, %r38; add.u64 %rd4, %rd0, %rd4;
    @%p7 ld.global.nc.u32 %rq0, [%rd3 + 0];
    @%p7 ld.global.nc.u32 %rq1, [%rd3 + 128];
    @%p7 ld.global.nc.u32 %rq2, [%rd3 + 256];
    @%p7 ld.global.nc.u32 %rq3, [%rd4 + 384];
    @%p7 ld.global.nc.u32 %rq4, [%rd4 + 416];

    and.b32 %r14, %r7, 1; setp.eq.u32 %p1, %r14, 0;
    selp.u32 %r42, 0x5410, 0x7610, %p1;
    setp.lt.u32 %p2, %r7, 2;

    add.u32 %r15, %r10, %r6; setp.lt.u32 %p4, %r15, %r2;
    shl.b32 %r16, %r7, 1; add.u32 %r16, %r10, %r16; add.u32 %r17, %r16, 1;
    setp.lt.u32 %p5, %r16, %r2;
    setp.lt.u32 %p6, %r17, %r2;

    // Pack x_blk_stride and x_b_off in 32-bit. (x_q8 is always < 4 GiB!)
    add.u32 %r41, %r2, 7; shr.u32 %r41, %r41, 3; mul.lo.u32 %r41, %r41, 1152;
    mul.lo.u32 %r14, %r18, %r41;
    mad.lo.u32 %r14, %r10, 144, %r14;
    shl.b32 %r13, %r5, 3; add.u32 %r39, %r14, %r13;  // x_b_off (32-bit!)
    shl.b32 %r13, %r7, 3; add.u32 %r40, %r14, %r13; add.u32 %r40, %r40, 1024; // x_dx_off (32-bit!)

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;

N8O_LOOP:
    setp.eq.u32 %p0, %r36, 0; @%p0 bra N8O_STORE;
    mov.u32 %r20, %rq0; mov.u32 %r21, %rq1; mov.u32 %r22, %rq2; mov.u32 %r23, %rq3; mov.u32 %r24, %rq4;
    sub.u32 %r36, %r36, 1;
    setp.ne.u32 %p7, %r36, 0;
    add.u32 %r37, %r37, 448;
    add.u32 %r38, %r38, 448;
    cvt.u64.u32 %rd3, %r37; add.u64 %rd3, %rd0, %rd3;
    cvt.u64.u32 %rd4, %r38; add.u64 %rd4, %rd0, %rd4;
    @%p7 ld.global.nc.u32 %rq0, [%rd3 + 0];
    @%p7 ld.global.nc.u32 %rq1, [%rd3 + 128];
    @%p7 ld.global.nc.u32 %rq2, [%rd3 + 256];
    @%p7 ld.global.nc.u32 %rq3, [%rd4 + 384];
    @%p7 ld.global.nc.u32 %rq4, [%rd4 + 416];

    cvt.u64.u32 %rd5, %r39; add.u64 %rd5, %rd1, %rd5;
    mov.u32 %r34, 0; mov.u32 %r35, 0;
    @%p4 ld.global.nc.v2.u32 {%r34, %r35}, [%rd5 + 0];

    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;

    // CHUNK 0 (pure-ALU 2-byte SWAR unpack, 0 shared memory, 0 bank conflicts)
    and.b32 %r25, %r20, 0x00ff00ff;
    mul.lo.u32 %r30, %r25, 3; and.b32 %r25, %r30, 0x00ff00ff;
    mul.lo.u32 %r31, %r25, 3; and.b32 %r25, %r31, 0x00ff00ff;
    mul.lo.u32 %r32, %r25, 3; and.b32 %r25, %r32, 0x00ff00ff;
    mul.lo.u32 %r33, %r25, 3; and.b32 %r25, %r33, 0x00ff00ff;
    mul.lo.u32 %r25, %r25, 3;
    prmt.b32 %r30, %r30, %r31, 0x7351;
    prmt.b32 %r32, %r32, %r33, 0x7351;
    prmt.b32 %r26, %r30, %r32, 0x5410; add.u32 %r26, %r26, 0x7f7f7f7f; xor.b32 %r26, %r26, 0x80808080;
    prmt.b32 %r28, %r30, %r32, 0x7632; add.u32 %r28, %r28, 0x7f7f7f7f; xor.b32 %r28, %r28, 0x80808080;
    prmt.b32 %r0,  %r25, %r25, 0x0031;
    shr.u32 %r25, %r20, 8; and.b32 %r25, %r25, 0x00ff00ff;
    mul.lo.u32 %r30, %r25, 3; and.b32 %r25, %r30, 0x00ff00ff;
    mul.lo.u32 %r31, %r25, 3; and.b32 %r25, %r31, 0x00ff00ff;
    mul.lo.u32 %r32, %r25, 3; and.b32 %r25, %r32, 0x00ff00ff;
    mul.lo.u32 %r33, %r25, 3; and.b32 %r25, %r33, 0x00ff00ff;
    mul.lo.u32 %r25, %r25, 3;
    prmt.b32 %r30, %r30, %r31, 0x7351;
    prmt.b32 %r32, %r32, %r33, 0x7351;
    prmt.b32 %r27, %r30, %r32, 0x5410; add.u32 %r27, %r27, 0x7f7f7f7f; xor.b32 %r27, %r27, 0x80808080;
    prmt.b32 %r29, %r30, %r32, 0x7632; add.u32 %r29, %r29, 0x7f7f7f7f; xor.b32 %r29, %r29, 0x80808080;
    prmt.b32 %r1,  %r25, %r25, 0x0031;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs0, %rs1, %rs2, %rs3};

    // CHUNK 1
    mov.u32 %r34, 0; mov.u32 %r35, 0;
    @%p4 ld.global.nc.v2.u32 {%r34, %r35}, [%rd5 + 256];
    and.b32 %r25, %r21, 0x00ff00ff;
    mul.lo.u32 %r30, %r25, 3; and.b32 %r25, %r30, 0x00ff00ff;
    mul.lo.u32 %r31, %r25, 3; and.b32 %r25, %r31, 0x00ff00ff;
    mul.lo.u32 %r32, %r25, 3; and.b32 %r25, %r32, 0x00ff00ff;
    mul.lo.u32 %r33, %r25, 3; and.b32 %r25, %r33, 0x00ff00ff;
    mul.lo.u32 %r25, %r25, 3;
    prmt.b32 %r30, %r30, %r31, 0x7351;
    prmt.b32 %r32, %r32, %r33, 0x7351;
    prmt.b32 %r26, %r30, %r32, 0x5410; add.u32 %r26, %r26, 0x7f7f7f7f; xor.b32 %r26, %r26, 0x80808080;
    prmt.b32 %r28, %r30, %r32, 0x7632; add.u32 %r28, %r28, 0x7f7f7f7f; xor.b32 %r28, %r28, 0x80808080;
    prmt.b32 %r2,  %r25, %r25, 0x0031;
    shr.u32 %r25, %r21, 8; and.b32 %r25, %r25, 0x00ff00ff;
    mul.lo.u32 %r30, %r25, 3; and.b32 %r25, %r30, 0x00ff00ff;
    mul.lo.u32 %r31, %r25, 3; and.b32 %r25, %r31, 0x00ff00ff;
    mul.lo.u32 %r32, %r25, 3; and.b32 %r25, %r32, 0x00ff00ff;
    mul.lo.u32 %r33, %r25, 3; and.b32 %r25, %r33, 0x00ff00ff;
    mul.lo.u32 %r25, %r25, 3;
    prmt.b32 %r30, %r30, %r31, 0x7351;
    prmt.b32 %r32, %r32, %r33, 0x7351;
    prmt.b32 %r27, %r30, %r32, 0x5410; add.u32 %r27, %r27, 0x7f7f7f7f; xor.b32 %r27, %r27, 0x80808080;
    prmt.b32 %r29, %r30, %r32, 0x7632; add.u32 %r29, %r29, 0x7f7f7f7f; xor.b32 %r29, %r29, 0x80808080;
    prmt.b32 %r3,  %r25, %r25, 0x0031;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs0, %rs1, %rs2, %rs3};

    // CHUNK 2
    mov.u32 %r34, 0; mov.u32 %r35, 0;
    @%p4 ld.global.nc.v2.u32 {%r34, %r35}, [%rd5 + 512];
    and.b32 %r25, %r22, 0x00ff00ff;
    mul.lo.u32 %r30, %r25, 3; and.b32 %r25, %r30, 0x00ff00ff;
    mul.lo.u32 %r31, %r25, 3; and.b32 %r25, %r31, 0x00ff00ff;
    mul.lo.u32 %r32, %r25, 3; and.b32 %r25, %r32, 0x00ff00ff;
    mul.lo.u32 %r33, %r25, 3; and.b32 %r25, %r33, 0x00ff00ff;
    mul.lo.u32 %r25, %r25, 3;
    prmt.b32 %r30, %r30, %r31, 0x7351;
    prmt.b32 %r32, %r32, %r33, 0x7351;
    prmt.b32 %r26, %r30, %r32, 0x5410; add.u32 %r26, %r26, 0x7f7f7f7f; xor.b32 %r26, %r26, 0x80808080;
    prmt.b32 %r28, %r30, %r32, 0x7632; add.u32 %r28, %r28, 0x7f7f7f7f; xor.b32 %r28, %r28, 0x80808080;
    prmt.b32 %r4,  %r25, %r25, 0x0031;
    shr.u32 %r25, %r22, 8; and.b32 %r25, %r25, 0x00ff00ff;
    mul.lo.u32 %r30, %r25, 3; and.b32 %r25, %r30, 0x00ff00ff;
    mul.lo.u32 %r31, %r25, 3; and.b32 %r25, %r31, 0x00ff00ff;
    mul.lo.u32 %r32, %r25, 3; and.b32 %r25, %r32, 0x00ff00ff;
    mul.lo.u32 %r33, %r25, 3; and.b32 %r25, %r33, 0x00ff00ff;
    mul.lo.u32 %r25, %r25, 3;
    prmt.b32 %r30, %r30, %r31, 0x7351;
    prmt.b32 %r32, %r32, %r33, 0x7351;
    prmt.b32 %r27, %r30, %r32, 0x5410; add.u32 %r27, %r27, 0x7f7f7f7f; xor.b32 %r27, %r27, 0x80808080;
    prmt.b32 %r29, %r30, %r32, 0x7632; add.u32 %r29, %r29, 0x7f7f7f7f; xor.b32 %r29, %r29, 0x80808080;
    prmt.b32 %r5,  %r25, %r25, 0x0031;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs0, %rs1, %rs2, %rs3};

    // CHUNK 3 (2 tail bytes + unbiased 5th trits r0..r5 -> bias-subtract ONCE)
    mov.u32 %r34, 0; mov.u32 %r35, 0;
    @%p4 ld.global.nc.v2.u32 {%r34, %r35}, [%rd5 + 768];
    mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    cvt.u64.u32 %rd5, %r40; add.u64 %rd5, %rd1, %rd5;
    @%p5 ld.global.nc.f32 %f6, [%rd5 + 0];
    @%p6 ld.global.nc.f32 %f7, [%rd5 + 4];
    shr.u32 %r6, %r23, 16;
    selp.u32 %r7, %r23, %r6, %p2;
    mov.u32 %r30, 0;
    prmt.b32 %r25, %r7, %r30, 0x4140;
    mul.lo.u32 %r30, %r25, 3; and.b32 %r25, %r30, 0x00ff00ff;
    mul.lo.u32 %r31, %r25, 3; and.b32 %r25, %r31, 0x00ff00ff;
    mul.lo.u32 %r32, %r25, 3; and.b32 %r25, %r32, 0x00ff00ff;
    mul.lo.u32 %r33, %r25, 3;
    prmt.b32 %r30, %r30, %r31, 0x7351;
    prmt.b32 %r32, %r32, %r33, 0x7351;
    prmt.b32 %r8,  %r30, %r32, 0x5410;
    prmt.b32 %r9,  %r30, %r32, 0x7632;
    prmt.b32 %r26, %r0, %r2, 0x5410; add.u32 %r26, %r26, 0x7f7f7f7f; xor.b32 %r26, %r26, 0x80808080;
    prmt.b32 %r27, %r1, %r3, 0x5410; add.u32 %r27, %r27, 0x7f7f7f7f; xor.b32 %r27, %r27, 0x80808080;
    prmt.b32 %r28, %r4, %r8, %r42;   add.u32 %r28, %r28, 0x7f7f7f7f; xor.b32 %r28, %r28, 0x80808080;
    prmt.b32 %r29, %r5, %r9, %r42;   add.u32 %r29, %r29, 0x7f7f7f7f; xor.b32 %r29, %r29, 0x80808080;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs0, %rs1, %rs2, %rs3};

    mov.b32 {%h0, %h1}, %r24;
    cvt.f32.f16 %f4, %h0;
    cvt.f32.f16 %f5, %h1;

    mul.f32 %f8,  %f4, %f6; cvt.rn.f32.s32 %f10, %rs0; fma.rn.f32 %f0, %f10, %f8,  %f0;
    mul.f32 %f9,  %f4, %f7; cvt.rn.f32.s32 %f11, %rs1; fma.rn.f32 %f1, %f11, %f9,  %f1;
    mul.f32 %f8,  %f5, %f6; cvt.rn.f32.s32 %f10, %rs2; fma.rn.f32 %f2, %f10, %f8,  %f2;
    mul.f32 %f9,  %f5, %f7; cvt.rn.f32.s32 %f11, %rs3; fma.rn.f32 %f3, %f11, %f9,  %f3;

    add.u32 %r39, %r39, %r41;
    add.u32 %r40, %r40, %r41;
    bra N8O_LOOP;

N8O_STORE:
    @!%p5 bra N8O_EXIT;
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r2, [p_batch];
    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5; and.b32 %r5, %r3, 31;
    shr.u32 %r6, %r5, 2; and.b32 %r7, %r5, 3;
    mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 2; add.u32 %r8, %r8, %r4;
    shl.b32 %r9, %r8, 4; add.u32 %r19, %r9, %r6;
    mov.u32 %r10, %ctaid.y; shl.b32 %r10, %r10, 3;
    shl.b32 %r16, %r7, 1; add.u32 %r16, %r10, %r16;
    mov.u32 %r13, %ctaid.z;
    mad.lo.u32 %r16, %r13, %r2, %r16;
    mul.wide.u32 %rd6, %r16, %r0;
    cvt.u64.u32 %rd5, %r19; add.u64 %rd6, %rd6, %rd5;
    shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;
    st.global.f32 [%rd6],      %f0;
    st.global.f32 [%rd6 + 32], %f2;
    @!%p6 bra N8O_EXIT;
    mul.wide.u32 %rd5, %r0, 4; add.u64 %rd6, %rd6, %rd5;
    st.global.f32 [%rd6],      %f1;
    st.global.f32 [%rd6 + 32], %f3;
N8O_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 12. ptq1_0_mma_pack16_n32_f32: Coalesced PACK16 + Tensor Core 16x32 MMA.
//     Reads and unpacks PACK16 weights ONCE for 32 tokens (4x m16n8k32 per chunk).
//     Grid: (ceil(batch / 32), ceil(rows / 64), sk), Block: (128, 1, 1). The token
//     tiles are on x, which the device issues first, so the CTAs that share a row
//     group run together and all but the first read its weights from the cache.
// -----------------------------------------------------------------------------
.visible .entry ptq1_0_mma_pack16_n32_f32(
    .param .u64 p_w,
    .param .u64 p_xq8,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .shared .align 16 .u64 sm_lut[256];
    .reg .u64 %rd<28>;
    .reg .u32 %r<64>;
    .reg .s32 %rs<16>;
    .reg .b16 %h<4>;
    .reg .f32 %f<32>;
    .reg .pred %p<16>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xq8];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u64 %rd16, sm_lut;

    mov.u32 %r14, %r3;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r20, %r16, 1; and.b32 %r20, %r20, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r21, %r16, 1; and.b32 %r21, %r21, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r22, %r16, 1; and.b32 %r22, %r22, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r23, %r16, 1; and.b32 %r23, %r23, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r24, %r16, 1; and.b32 %r24, %r24, 255;
    shl.b32 %r21, %r21, 8; shl.b32 %r22, %r22, 16; shl.b32 %r23, %r23, 24;
    or.b32 %r20, %r20, %r21; or.b32 %r20, %r20, %r22; or.b32 %r20, %r20, %r23;
    mul.wide.u32 %rd17, %r3, 8; add.u64 %rd17, %rd16, %rd17;
    st.shared.v2.u32 [%rd17], {%r20, %r24};

    add.u32 %r17, %r3, 128;
    mov.u32 %r14, %r17;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r20, %r16, 1; and.b32 %r20, %r20, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r21, %r16, 1; and.b32 %r21, %r21, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r22, %r16, 1; and.b32 %r22, %r22, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r23, %r16, 1; and.b32 %r23, %r23, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r24, %r16, 1; and.b32 %r24, %r24, 255;
    shl.b32 %r21, %r21, 8; shl.b32 %r22, %r22, 16; shl.b32 %r23, %r23, 24;
    or.b32 %r20, %r20, %r21; or.b32 %r20, %r20, %r22; or.b32 %r20, %r20, %r23;
    mul.wide.u32 %rd17, %r17, 8; add.u64 %rd17, %rd16, %rd17;
    st.shared.v2.u32 [%rd17], {%r20, %r24};
    bar.sync 0;

    shr.u32 %r4, %r3, 5;      // warp_id (0..3)
    and.b32 %r5, %r3, 31;     // lane (0..31)
    shr.u32 %r6, %r5, 2;      // g (0..7)
    and.b32 %r7, %r5, 3;      // t (0..3)

    mov.u32 %r8, %ctaid.y;
    shl.b32 %r8, %r8, 2;
    add.u32 %r8, %r8, %r4;    // rg
    shl.b32 %r9, %r8, 4;      // row_base
    setp.ge.u32 %p0, %r9, %r0;
    @%p0 bra M32_EXIT;

    mov.u32 %r10, %ctaid.x;
    shl.b32 %r10, %r10, 5;    // tok_base = ctaid.x * 32
    setp.ge.u32 %p0, %r10, %r2;
    @%p0 bra M32_EXIT;

    shr.u32 %r11, %r1, 7;     // nb
    mov.u32 %r17, %nctaid.z;  // sk
    mov.u32 %r19, %ctaid.z;   // s
    add.u32 %r12, %r11, %r17;
    sub.u32 %r12, %r12, 1;
    div.u32 %r12, %r12, %r17; // chunk = ceil(nb / sk)
    mul.lo.u32 %r18, %r19, %r12; // blk_start
    add.u32 %r25, %r18, %r12;
    min.u32 %r11, %r25, %r11; // blk_end
    shr.u32 %r25, %r1, 7;     // nb_orig
    mad.lo.u32 %r12, %r8, %r25, %r18;
    mul.wide.u32 %rd3, %r12, 448;
    add.u64 %rd3, %rd0, %rd3; // w_blk_ptr

    // Offset y by split slice s * (batch * rows) * 4
    mul.lo.u32 %r25, %r19, %r2;
    mul.wide.u32 %rd19, %r25, %r0;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd2, %rd2, %rd19;

    mul.wide.u32 %rd4, %r5, 4;
    mul.wide.u32 %rd5, %r6, 4;

    shl.b32 %r13, %r6, 2;
    and.b32 %r14, %r7, 1;
    setp.eq.u32 %p1, %r14, 0;
    selp.u32 %r48, 0x5410, 0x7610, %p1; // a tail byte's trits 0,1 (t even) or 2,3 (t odd)
    setp.lt.u32 %p2, %r7, 2;
    setp.eq.u32 %p3, %r7, 0;

    // 4 B-tile valid predicates (tok_b + {0, 8, 16, 24} < batch)
    add.u32 %r15, %r10, %r6;
    setp.lt.u32 %p4, %r15, %r2;
    add.u32 %r54, %r15, 8;  setp.lt.u32 %p5, %r54, %r2;
    add.u32 %r55, %r15, 16; setp.lt.u32 %p6, %r55, %r2;
    add.u32 %r56, %r15, 24; setp.lt.u32 %p7, %r56, %r2;

    // 8 dx/store token predicates (tok_base + 2*t + {0,1, 8,9, 16,17, 24,25} < batch)
    shl.b32 %r16, %r7, 1;
    add.u32 %r16, %r10, %r16;
    setp.lt.u32 %p8,  %r16, %r2;
    add.u32 %r57, %r16, 1;  setp.lt.u32 %p9,  %r57, %r2;
    add.u32 %r58, %r16, 8;  setp.lt.u32 %p10, %r58, %r2;
    add.u32 %r59, %r16, 9;  setp.lt.u32 %p11, %r59, %r2;
    add.u32 %r60, %r16, 16; setp.lt.u32 %p12, %r60, %r2;
    add.u32 %r61, %r16, 17; setp.lt.u32 %p13, %r61, %r2;
    add.u32 %r62, %r16, 24; setp.lt.u32 %p14, %r62, %r2;
    add.u32 %r63, %r16, 25; setp.lt.u32 %p15, %r63, %r2;

    // x_q8 is laid out by tile of 8 tokens (quantize_x_ptq1_f32): 1152 B, the 32 lanes'
    // word pairs chunk by chunk, then the 8 steps. A warp's load of a chunk of a tile
    // is 256 B together. This CTA's four tiles follow one another.
    add.u32 %r25, %r2, 7;
    shr.u32 %r25, %r25, 3;
    mul.wide.u32 %rd6, %r25, 1152;      // x_blk_stride = ceil(batch / 8) * 1152
    cvt.u64.u32 %rd18, %r18;
    mul.lo.u64 %rd18, %rd18, %rd6;      // blk_start * x_blk_stride
    mul.wide.u32 %rd8, %r10, 144;       // the first tile (tok_base = tile * 8)
    add.u64 %rd8, %rd8, %rd18;
    add.u64 %rd8, %rd1, %rd8;
    mul.wide.u32 %rd7, %r5, 8;
    add.u64 %rd7, %rd8, %rd7;           // x_b_ptr: the lane's pair (tile j: +1152 j; chunk c: +256 c)
    mul.wide.u32 %rd9, %r7, 8;
    add.u64 %rd9, %rd8, %rd9;           // x_dx_base: tile j's steps of tokens 2t, 2t + 1 at +1024 + 1152 j, 4 on

    // 16 FP32 accumulators (4 N-tiles x 4 outputs per thread)
    mov.f32 %f0,  0f00000000; mov.f32 %f1,  0f00000000; mov.f32 %f2,  0f00000000; mov.f32 %f3,  0f00000000;
    mov.f32 %f4,  0f00000000; mov.f32 %f5,  0f00000000; mov.f32 %f6,  0f00000000; mov.f32 %f7,  0f00000000;
    mov.f32 %f8,  0f00000000; mov.f32 %f9,  0f00000000; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000; mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;
M32_LOOP:
    setp.ge.u32 %p0, %r18, %r11;
    @%p0 bra M32_STORE;

    add.u64 %rd11, %rd3, %rd4;
    ld.global.nc.u32 %r20, [%rd11 +   0];
    ld.global.nc.u32 %r21, [%rd11 + 128];
    ld.global.nc.u32 %r22, [%rd11 + 256];
    add.u64 %rd12, %rd3, %rd5;
    ld.global.nc.u32 %r23, [%rd12 + 384];
    ld.global.nc.u32 %r24, [%rd12 + 416];

    mov.s32 %rs0,  0; mov.s32 %rs1,  0; mov.s32 %rs2,  0; mov.s32 %rs3,  0;
    mov.s32 %rs4,  0; mov.s32 %rs5,  0; mov.s32 %rs6,  0; mov.s32 %rs7,  0;
    mov.s32 %rs8,  0; mov.s32 %rs9,  0; mov.s32 %rs10, 0; mov.s32 %rs11, 0;
    mov.s32 %rs12, 0; mov.s32 %rs13, 0; mov.s32 %rs14, 0; mov.s32 %rs15, 0;

    // ---- CHUNK 0 ----
    and.b32 %r25, %r20, 255;   mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.v2.u32 {%r26, %r30}, [%rd13];
    bfe.u32 %r25, %r20, 8, 8;  mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.v2.u32 {%r27, %r31}, [%rd13];
    bfe.u32 %r25, %r20, 16, 8; mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.v2.u32 {%r28, %r32}, [%rd13];
    shr.u32 %r25, %r20, 24;    mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.v2.u32 {%r29, %r33}, [%rd13];

    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p4 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 +    0];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0,  %rs1,  %rs2,  %rs3},  {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs0,  %rs1,  %rs2,  %rs3};
    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p5 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 + 1152];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4,  %rs5,  %rs6,  %rs7},  {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs4,  %rs5,  %rs6,  %rs7};
    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p6 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 + 2304];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8,  %rs9,  %rs10, %rs11}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs8,  %rs9,  %rs10, %rs11};
    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p7 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 + 3456];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs12, %rs13, %rs14, %rs15};

    // The chunk's fifth trits stay in the lane: rows g and g+8, two each.
    prmt.b32 %r42, %r30, %r32, 0x0040; prmt.b32 %r43, %r31, %r33, 0x0040;

    // ---- CHUNK 1 ----
    and.b32 %r25, %r21, 255;   mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.v2.u32 {%r26, %r30}, [%rd13];
    bfe.u32 %r25, %r21, 8, 8;  mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.v2.u32 {%r27, %r31}, [%rd13];
    bfe.u32 %r25, %r21, 16, 8; mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.v2.u32 {%r28, %r32}, [%rd13];
    shr.u32 %r25, %r21, 24;    mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.v2.u32 {%r29, %r33}, [%rd13];

    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p4 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 +  256];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0,  %rs1,  %rs2,  %rs3},  {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs0,  %rs1,  %rs2,  %rs3};
    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p5 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 + 1408];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4,  %rs5,  %rs6,  %rs7},  {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs4,  %rs5,  %rs6,  %rs7};
    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p6 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 + 2560];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8,  %rs9,  %rs10, %rs11}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs8,  %rs9,  %rs10, %rs11};
    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p7 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 + 3712];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs12, %rs13, %rs14, %rs15};

    // The chunk's fifth trits stay in the lane: rows g and g+8, two each.
    prmt.b32 %r44, %r30, %r32, 0x0040; prmt.b32 %r45, %r31, %r33, 0x0040;

    // ---- CHUNK 2 ----
    and.b32 %r25, %r22, 255;   mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.v2.u32 {%r26, %r30}, [%rd13];
    bfe.u32 %r25, %r22, 8, 8;  mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.v2.u32 {%r27, %r31}, [%rd13];
    bfe.u32 %r25, %r22, 16, 8; mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.v2.u32 {%r28, %r32}, [%rd13];
    shr.u32 %r25, %r22, 24;    mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.v2.u32 {%r29, %r33}, [%rd13];

    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p4 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 +  512];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0,  %rs1,  %rs2,  %rs3},  {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs0,  %rs1,  %rs2,  %rs3};
    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p5 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 + 1664];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4,  %rs5,  %rs6,  %rs7},  {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs4,  %rs5,  %rs6,  %rs7};
    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p6 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 + 2816];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8,  %rs9,  %rs10, %rs11}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs8,  %rs9,  %rs10, %rs11};
    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p7 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 + 3968];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs12, %rs13, %rs14, %rs15};

    // The chunk's fifth trits stay in the lane: rows g and g+8, two each.
    prmt.b32 %r46, %r30, %r32, 0x0040; prmt.b32 %r47, %r31, %r33, 0x0040;

    // ---- CHUNK 3 (the lane's own fifth trits, then bytes 24/25) ----
    shr.u32 %r50, %r23, 16;
    selp.u32 %r51, %r23, %r50, %p2;
    and.b32 %r25, %r51, 255;  mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.u32 %r52, [%rd13];
    bfe.u32 %r25, %r51, 8, 8; mul.wide.u32 %rd13, %r25, 8; add.u64 %rd13, %rd16, %rd13; ld.shared.u32 %r53, [%rd13];

    prmt.b32 %r26, %r42, %r44, 0x5410;
    prmt.b32 %r27, %r43, %r45, 0x5410;
    prmt.b32 %r28, %r46, %r52, %r48;
    prmt.b32 %r29, %r47, %r53, %r48;

    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p4 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 +  768];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0,  %rs1,  %rs2,  %rs3},  {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs0,  %rs1,  %rs2,  %rs3};
    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p5 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 + 1920];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4,  %rs5,  %rs6,  %rs7},  {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs4,  %rs5,  %rs6,  %rs7};
    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p6 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 + 3072];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8,  %rs9,  %rs10, %rs11}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs8,  %rs9,  %rs10, %rs11};
    mov.u32 %r34, 0; mov.u32 %r35, 0; @%p7 ld.global.nc.v2.u32 {%r34, %r35}, [%rd7 + 4224];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs12, %rs13, %rs14, %rs15};

    // Scale all 4 N-tiles once per 128-element block.
    mov.b32 {%h0, %h1}, %r24;
    cvt.f32.f16 %f16, %h0; // dw_g
    cvt.f32.f16 %f17, %h1; // dw_g8

    // Tile 0
    mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000;
    @%p8  ld.global.nc.f32 %f18, [%rd9 + 1024];
    @%p9  ld.global.nc.f32 %f19, [%rd9 + 1028];
    mul.f32 %f20, %f16, %f18; cvt.rn.f32.s32 %f24, %rs0; fma.rn.f32 %f0, %f24, %f20, %f0;
    mul.f32 %f21, %f16, %f19; cvt.rn.f32.s32 %f25, %rs1; fma.rn.f32 %f1, %f25, %f21, %f1;
    mul.f32 %f22, %f17, %f18; cvt.rn.f32.s32 %f26, %rs2; fma.rn.f32 %f2, %f26, %f22, %f2;
    mul.f32 %f23, %f17, %f19; cvt.rn.f32.s32 %f27, %rs3; fma.rn.f32 %f3, %f27, %f23, %f3;

    // Tile 1
    mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000;
    @%p10 ld.global.nc.f32 %f18, [%rd9 + 2176];
    @%p11 ld.global.nc.f32 %f19, [%rd9 + 2180];
    mul.f32 %f20, %f16, %f18; cvt.rn.f32.s32 %f24, %rs4; fma.rn.f32 %f4, %f24, %f20, %f4;
    mul.f32 %f21, %f16, %f19; cvt.rn.f32.s32 %f25, %rs5; fma.rn.f32 %f5, %f25, %f21, %f5;
    mul.f32 %f22, %f17, %f18; cvt.rn.f32.s32 %f26, %rs6; fma.rn.f32 %f6, %f26, %f22, %f6;
    mul.f32 %f23, %f17, %f19; cvt.rn.f32.s32 %f27, %rs7; fma.rn.f32 %f7, %f27, %f23, %f7;

    // Tile 2
    mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000;
    @%p12 ld.global.nc.f32 %f18, [%rd9 + 3328];
    @%p13 ld.global.nc.f32 %f19, [%rd9 + 3332];
    mul.f32 %f20, %f16, %f18; cvt.rn.f32.s32 %f24, %rs8;  fma.rn.f32 %f8,  %f24, %f20, %f8;
    mul.f32 %f21, %f16, %f19; cvt.rn.f32.s32 %f25, %rs9;  fma.rn.f32 %f9,  %f25, %f21, %f9;
    mul.f32 %f22, %f17, %f18; cvt.rn.f32.s32 %f26, %rs10; fma.rn.f32 %f10, %f26, %f22, %f10;
    mul.f32 %f23, %f17, %f19; cvt.rn.f32.s32 %f27, %rs11; fma.rn.f32 %f11, %f27, %f23, %f11;

    // Tile 3
    mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000;
    @%p14 ld.global.nc.f32 %f18, [%rd9 + 4480];
    @%p15 ld.global.nc.f32 %f19, [%rd9 + 4484];
    mul.f32 %f20, %f16, %f18; cvt.rn.f32.s32 %f24, %rs12; fma.rn.f32 %f12, %f24, %f20, %f12;
    mul.f32 %f21, %f16, %f19; cvt.rn.f32.s32 %f25, %rs13; fma.rn.f32 %f13, %f25, %f21, %f13;
    mul.f32 %f22, %f17, %f18; cvt.rn.f32.s32 %f26, %rs14; fma.rn.f32 %f14, %f26, %f22, %f14;
    mul.f32 %f23, %f17, %f19; cvt.rn.f32.s32 %f27, %rs15; fma.rn.f32 %f15, %f27, %f23, %f15;

    add.u64 %rd3, %rd3, 448;
    add.u64 %rd7, %rd7, %rd6;
    add.u64 %rd9, %rd9, %rd6;
    add.u32 %r18, %r18, 1;
    bra M32_LOOP;

M32_STORE:
    // What the stores need is worked out again here, from the thread's place alone, so
    // that none of it holds a register through the loop: a thread's registers bound
    // the CTAs an SM takes at once, and this kernel is quicker with each one more.
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r2, [p_batch];
    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;      // warp_id (0..3)
    and.b32 %r5, %r3, 31;     // lane (0..31)
    shr.u32 %r6, %r5, 2;      // g (0..7)
    and.b32 %r7, %r5, 3;      // t (0..3)
    mov.u32 %r8, %ctaid.y;
    shl.b32 %r8, %r8, 2;
    add.u32 %r8, %r8, %r4;    // rg
    shl.b32 %r9, %r8, 4;      // row_base
    mov.u32 %r10, %ctaid.x;
    shl.b32 %r10, %r10, 5;    // tok_base = ctaid.x * 32
    mov.u32 %r19, %ctaid.z;   // s: y of slice s is s * (batch * rows) * 4 on
    mul.lo.u32 %r25, %r19, %r2;
    mul.wide.u32 %rd19, %r25, %r0;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd2, %rd2, %rd19;
    shl.b32 %r16, %r7, 1;
    add.u32 %r16, %r10, %r16; // the thread's first token; its others are 1, 8, 9, 16, 17, 24, 25 on
    add.u32 %r57, %r16, 1;  add.u32 %r58, %r16, 8;  add.u32 %r59, %r16, 9;  add.u32 %r60, %r16, 16;
    add.u32 %r61, %r16, 17; add.u32 %r62, %r16, 24; add.u32 %r63, %r16, 25;
    add.u32 %r19, %r9, %r6; // row_g
    @!%p8  bra M32_S1; mad.lo.u32 %r25, %r16, %r0, %r19; mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd2, %rd14; st.global.f32 [%rd14], %f0;  st.global.f32 [%rd14 + 32], %f2;
M32_S1:
    @!%p9  bra M32_S2; mad.lo.u32 %r25, %r57, %r0, %r19; mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd2, %rd14; st.global.f32 [%rd14], %f1;  st.global.f32 [%rd14 + 32], %f3;
M32_S2:
    @!%p10 bra M32_S3; mad.lo.u32 %r25, %r58, %r0, %r19; mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd2, %rd14; st.global.f32 [%rd14], %f4;  st.global.f32 [%rd14 + 32], %f6;
M32_S3:
    @!%p11 bra M32_S4; mad.lo.u32 %r25, %r59, %r0, %r19; mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd2, %rd14; st.global.f32 [%rd14], %f5;  st.global.f32 [%rd14 + 32], %f7;
M32_S4:
    @!%p12 bra M32_S5; mad.lo.u32 %r25, %r60, %r0, %r19; mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd2, %rd14; st.global.f32 [%rd14], %f8;  st.global.f32 [%rd14 + 32], %f10;
M32_S5:
    @!%p13 bra M32_S6; mad.lo.u32 %r25, %r61, %r0, %r19; mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd2, %rd14; st.global.f32 [%rd14], %f9;  st.global.f32 [%rd14 + 32], %f11;
M32_S6:
    @!%p14 bra M32_S7; mad.lo.u32 %r25, %r62, %r0, %r19; mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd2, %rd14; st.global.f32 [%rd14], %f12; st.global.f32 [%rd14 + 32], %f14;
M32_S7:
    @!%p15 bra M32_EXIT; mad.lo.u32 %r25, %r63, %r0, %r19; mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd2, %rd14; st.global.f32 [%rd14], %f13; st.global.f32 [%rd14 + 32], %f15;

M32_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 13. bonsai_splitk_reduce_f32(part, out, n, sk)
//     Deterministic reduction of `sk` split-K slices of length `n`:
//     out[i] = sum_{s=0..sk} part[s * n + i].
//     Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry bonsai_splitk_reduce_f32(
    .param .u64 p_part, .param .u64 p_out, .param .u32 p_n, .param .u32 p_sk
) {
    .reg .pred %p<4>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<32>;
    ld.param.u64 %rd0, [p_part]; ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0, [p_n]; ld.param.u32 %r1, [p_sk];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4; shr.u32 %r7, %r0, 2;
    setp.ge.u32 %p0, %r5, %r7; @%p0 bra SKV4_EXIT;
    mul.wide.u32 %rd2, %r5, 16; mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd2; add.u64 %rd5, %rd1, %rd2;
    setp.eq.u32 %p1, %r1, 8; @%p1 bra SKV4_K8;
    setp.eq.u32 %p1, %r1, 6; @%p1 bra SKV4_K6;
    setp.eq.u32 %p1, %r1, 4; @%p1 bra SKV4_K4;
    setp.eq.u32 %p1, %r1, 3; @%p1 bra SKV4_K3;
    setp.eq.u32 %p1, %r1, 2; @%p1 bra SKV4_K2;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.u32 %r6, 0;
SKV4_LOOP:
    setp.ge.u32 %p1, %r6, %r1; @%p1 bra SKV4_STORE;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];
    add.f32 %f0, %f0, %f4; add.f32 %f1, %f1, %f5; add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7;
    add.u64 %rd4, %rd4, %rd3; add.u32 %r6, %r6, 1; bra SKV4_LOOP;
SKV4_K2:
    ld.global.nc.v4.f32 {%f0,  %f1,  %f2,  %f3},  [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];
    add.f32 %f0, %f0, %f4; add.f32 %f1, %f1, %f5; add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7;
    bra SKV4_STORE;
SKV4_K3:
    ld.global.nc.v4.f32 {%f0,  %f1,  %f2,  %f3},  [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd4];
    add.f32 %f0, %f0, %f4; add.f32 %f1, %f1, %f5; add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7;
    add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9; add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;
    bra SKV4_STORE;
SKV4_K4:
    ld.global.nc.v4.f32 {%f0,  %f1,  %f2,  %f3},  [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd4];
    add.f32 %f0, %f0, %f4; add.f32 %f1, %f1, %f5; add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7;
    add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9; add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    bra SKV4_STORE;
SKV4_K6:
    ld.global.nc.v4.f32 {%f0,  %f1,  %f2,  %f3},  [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd4];
    add.f32 %f0, %f0, %f4; add.f32 %f1, %f1, %f5; add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7;
    add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9; add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    add.f32 %f0, %f0, %f16; add.f32 %f1, %f1, %f17; add.f32 %f2, %f2, %f18; add.f32 %f3, %f3, %f19;
    add.f32 %f0, %f0, %f20; add.f32 %f1, %f1, %f21; add.f32 %f2, %f2, %f22; add.f32 %f3, %f3, %f23;
    bra SKV4_STORE;
SKV4_K8:
    ld.global.nc.v4.f32 {%f0,  %f1,  %f2,  %f3},  [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f24, %f25, %f26, %f27}, [%rd4];
    add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd4];
    add.f32 %f0, %f0, %f4; add.f32 %f1, %f1, %f5; add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7;
    add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9; add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    add.f32 %f0, %f0, %f16; add.f32 %f1, %f1, %f17; add.f32 %f2, %f2, %f18; add.f32 %f3, %f3, %f19;
    add.f32 %f0, %f0, %f20; add.f32 %f1, %f1, %f21; add.f32 %f2, %f2, %f22; add.f32 %f3, %f3, %f23;
    add.f32 %f0, %f0, %f24; add.f32 %f1, %f1, %f25; add.f32 %f2, %f2, %f26; add.f32 %f3, %f3, %f27;
    add.f32 %f0, %f0, %f28; add.f32 %f1, %f1, %f29; add.f32 %f2, %f2, %f30; add.f32 %f3, %f3, %f31;
    bra SKV4_STORE;
SKV4_STORE:
    add.f32 %f0, %f0, 0f00000000; add.f32 %f1, %f1, 0f00000000; add.f32 %f2, %f2, 0f00000000; add.f32 %f3, %f3, 0f00000000;
    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};
SKV4_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 14. fwht_1024_quant_ptq1_f32(x, signs, out_q8, k, batch, mode)
//     Fuses normalized Sylvester FWHT_1024 (mode=0 Forward, mode=2 ForwardGdnPerm)
//     + warp-level Q8_PTQ lane-packed quantization in ONE shared-memory barrier.
//     Stages 1..16 run via shfl.sync.bfly, 32..64 in registers, 128..512 across
//     warps after a single bar.sync 0, then quantizes straight from registers.
//     Grid: (k / 1024, batch, 1), Block: (256, 1, 1) (8 warps = 8 PTQ1_0 blocks/CTA).
// -----------------------------------------------------------------------------
.visible .entry fwht_1024_quant_ptq1_f32(
    .param .u64 p_x, .param .u64 p_signs, .param .u64 p_q8,
    .param .u32 p_k, .param .u32 p_batch, .param .u32 p_mode
)
{
    .shared .align 16 .f32 sm_x[1024];
    .shared .align 16 .u8  sm_q[1024];
    .reg .u64 %rd<8>;
    .reg .u32 %r<38>;
    .reg .s32 %rs<4>;
    .reg .f32 %f<16>, %fw<16>;
    .reg .pred %p<12>;

    ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_signs]; ld.param.u64 %rd2, [p_q8];
    ld.param.u32 %r0, [p_k];  ld.param.u32 %r1, [p_batch];  ld.param.u32 %r2, [p_mode];
    mov.u32 %r3, %ctaid.x; mov.u32 %r4, %ctaid.y; mov.u32 %r5, %tid.x;
    setp.ge.u32 %p0, %r4, %r1; @%p0 bra FQV4_EXIT;
    shr.u32 %r6, %r5, 5; and.b32 %r7, %r5, 31;
    shl.b32 %r8, %r3, 3; add.u32 %r8, %r8, %r6;

    mov.u32 %r9, %r8;
    setp.eq.u32 %p1, %r2, 2; @!%p1 bra FQV4_NOPERM;
    mul.lo.u32 %r10, %r8, 43; shr.u32 %r10, %r10, 7;
    mul.lo.u32 %r11, %r10, 3; sub.u32 %r11, %r8, %r11;
    shl.b32 %r11, %r11, 4; add.u32 %r9, %r11, %r10;
FQV4_NOPERM:
    shl.b32 %r10, %r7, 2;
    shl.b32 %r11, %r9, 7; add.u32 %r11, %r11, %r10; mad.lo.u32 %r11, %r4, %r0, %r11;
    mul.wide.u32 %rd3, %r11, 4; add.u64 %rd3, %rd0, %rd3;
    shl.b32 %r11, %r8, 7; add.u32 %r11, %r11, %r10;
    mul.wide.u32 %rd4, %r11, 4; add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];
    mul.f32 %f0, %f0, %f4; mul.f32 %f1, %f1, %f5; mul.f32 %f2, %f2, %f6; mul.f32 %f3, %f3, %f7;

    add.f32 %f8,  %f0, %f1; sub.f32 %f9,  %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0,  %f8, %f10; sub.f32 %f2, %f8, %f10;
    add.f32 %f1,  %f9, %f11; sub.f32 %f3, %f9, %f11;

    and.b32 %r12, %r7, 1; setp.ne.u32 %p1, %r12, 0;
    shfl.sync.bfly.b32 %f8, %f0, 1, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f1, 1, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f2, 1, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f3, 1, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p1;
    and.b32 %r12, %r7, 2; setp.ne.u32 %p1, %r12, 0;
    shfl.sync.bfly.b32 %f8, %f0, 2, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f1, 2, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f2, 2, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f3, 2, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p1;
    and.b32 %r12, %r7, 4; setp.ne.u32 %p1, %r12, 0;
    shfl.sync.bfly.b32 %f8, %f0, 4, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f1, 4, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f2, 4, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f3, 4, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p1;
    and.b32 %r12, %r7, 8; setp.ne.u32 %p1, %r12, 0;
    shfl.sync.bfly.b32 %f8, %f0, 8, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f1, 8, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f2, 8, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f3, 8, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p1;
    and.b32 %r12, %r7, 16; setp.ne.u32 %p1, %r12, 0;
    shfl.sync.bfly.b32 %f8, %f0, 16, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f1, 16, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f2, 16, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f3, 16, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p1;

    mov.u32 %r13, sm_x; shl.b32 %r14, %r6, 9; shl.b32 %r15, %r7, 4;
    add.u32 %r16, %r13, %r14; add.u32 %r16, %r16, %r15;
    st.shared.v4.f32 [%r16], {%f0, %f1, %f2, %f3};
    bar.sync 0;

    and.b32 %r12, %r6, 1; setp.ne.u32 %p6, %r12, 0;
    and.b32 %r12, %r6, 2; setp.ne.u32 %p7, %r12, 0;
    and.b32 %r12, %r6, 4; setp.ne.u32 %p8, %r12, 0;
    add.u32 %r16, %r13, %r15;
    // Lower half (warps 0..3 -> %f0..%f3)
    ld.shared.v4.f32 {%fw0,  %fw1,  %fw2,  %fw3},  [%r16 +    0];
    ld.shared.v4.f32 {%fw4,  %fw5,  %fw6,  %fw7},  [%r16 +  512];
    ld.shared.v4.f32 {%fw8,  %fw9,  %fw10, %fw11}, [%r16 + 1024];
    ld.shared.v4.f32 {%fw12, %fw13, %fw14, %fw15}, [%r16 + 1536];
    @!%p6 add.f32 %f8,  %fw0,  %fw4;  @%p6 sub.f32 %f8,  %fw0,  %fw4;
    @!%p6 add.f32 %f9,  %fw8,  %fw12; @%p6 sub.f32 %f9,  %fw8,  %fw12;
    @!%p7 add.f32 %f0,  %f8,   %f9;   @%p7 sub.f32 %f0,  %f8,   %f9;
    @!%p6 add.f32 %f8,  %fw1,  %fw5;  @%p6 sub.f32 %f8,  %fw1,  %fw5;
    @!%p6 add.f32 %f9,  %fw9,  %fw13; @%p6 sub.f32 %f9,  %fw9,  %fw13;
    @!%p7 add.f32 %f1,  %f8,   %f9;   @%p7 sub.f32 %f1,  %f8,   %f9;
    @!%p6 add.f32 %f8,  %fw2,  %fw6;  @%p6 sub.f32 %f8,  %fw2,  %fw6;
    @!%p6 add.f32 %f9,  %fw10, %fw14; @%p6 sub.f32 %f9,  %fw10, %fw14;
    @!%p7 add.f32 %f2,  %f8,   %f9;   @%p7 sub.f32 %f2,  %f8,   %f9;
    @!%p6 add.f32 %f8,  %fw3,  %fw7;  @%p6 sub.f32 %f8,  %fw3,  %fw7;
    @!%p6 add.f32 %f9,  %fw11, %fw15; @%p6 sub.f32 %f9,  %fw11, %fw15;
    @!%p7 add.f32 %f3,  %f8,   %f9;   @%p7 sub.f32 %f3,  %f8,   %f9;
    // Upper half (warps 4..7 -> reuse %fw0..%fw15, combine with %f0..%f3!)
    ld.shared.v4.f32 {%fw0,  %fw1,  %fw2,  %fw3},  [%r16 + 2048];
    ld.shared.v4.f32 {%fw4,  %fw5,  %fw6,  %fw7},  [%r16 + 2560];
    ld.shared.v4.f32 {%fw8,  %fw9,  %fw10, %fw11}, [%r16 + 3072];
    ld.shared.v4.f32 {%fw12, %fw13, %fw14, %fw15}, [%r16 + 3584];
    @!%p6 add.f32 %f8,  %fw0,  %fw4;  @%p6 sub.f32 %f8,  %fw0,  %fw4;
    @!%p6 add.f32 %f9,  %fw8,  %fw12; @%p6 sub.f32 %f9,  %fw8,  %fw12;
    @!%p7 add.f32 %f10, %f8,   %f9;   @%p7 sub.f32 %f10, %f8,   %f9;
    @!%p8 add.f32 %f0,  %f0,   %f10;  @%p8 sub.f32 %f0,  %f0,   %f10;
    @!%p6 add.f32 %f8,  %fw1,  %fw5;  @%p6 sub.f32 %f8,  %fw1,  %fw5;
    @!%p6 add.f32 %f9,  %fw9,  %fw13; @%p6 sub.f32 %f9,  %fw9,  %fw13;
    @!%p7 add.f32 %f10, %f8,   %f9;   @%p7 sub.f32 %f10, %f8,   %f9;
    @!%p8 add.f32 %f1,  %f1,   %f10;  @%p8 sub.f32 %f1,  %f1,   %f10;
    @!%p6 add.f32 %f8,  %fw2,  %fw6;  @%p6 sub.f32 %f8,  %fw2,  %fw6;
    @!%p6 add.f32 %f9,  %fw10, %fw14; @%p6 sub.f32 %f9,  %fw10, %fw14;
    @!%p7 add.f32 %f10, %f8,   %f9;   @%p7 sub.f32 %f10, %f8,   %f9;
    @!%p8 add.f32 %f2,  %f2,   %f10;  @%p8 sub.f32 %f2,  %f2,   %f10;
    @!%p6 add.f32 %f8,  %fw3,  %fw7;  @%p6 sub.f32 %f8,  %fw3,  %fw7;
    @!%p6 add.f32 %f9,  %fw11, %fw15; @%p6 sub.f32 %f9,  %fw11, %fw15;
    @!%p7 add.f32 %f10, %f8,   %f9;   @%p7 sub.f32 %f10, %f8,   %f9;
    @!%p8 add.f32 %f3,  %f3,   %f10;  @%p8 sub.f32 %f3,  %f3,   %f10;

    mov.f32 %f14, 0f3D000000;
    mul.f32 %f0, %f0, %f14; mul.f32 %f1, %f1, %f14; mul.f32 %f2, %f2, %f14; mul.f32 %f3, %f3, %f14;
    abs.f32 %f4, %f0;
    abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;
    abs.f32 %f5, %f2; max.f32 %f4, %f4, %f5;
    abs.f32 %f5, %f3; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; max.f32 %f4, %f4, %f5;

    mov.f32 %f6, 0f42FE0000; div.rn.f32 %f7, %f4, %f6;
    setp.gt.f32 %p0, %f4, 0f00000000; mov.f32 %f8, 0f00000000;
    @%p0 div.rn.f32 %f8, %f6, %f4;

    mul.f32 %f9, %f0, %f8; cvt.rni.s32.f32 %rs0, %f9; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127;
    mul.f32 %f9, %f1, %f8; cvt.rni.s32.f32 %rs1, %f9; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127;
    mul.f32 %f9, %f2, %f8; cvt.rni.s32.f32 %rs2, %f9; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127;
    mul.f32 %f9, %f3, %f8; cvt.rni.s32.f32 %rs3, %f9; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127;
    and.b32 %r34, %rs0, 255;
    and.b32 %r35, %rs1, 255; shl.b32 %r35, %r35, 8;  or.b32 %r34, %r34, %r35;
    and.b32 %r35, %rs2, 255; shl.b32 %r35, %r35, 16; or.b32 %r34, %r34, %r35;
    and.b32 %r35, %rs3, 255; shl.b32 %r35, %r35, 24; or.b32 %r34, %r34, %r35;

    mov.u32 %r17, sm_q; shl.b32 %r18, %r6, 7; add.u32 %r19, %r17, %r18;
    add.u32 %r20, %r19, %r10; st.shared.u32 [%r20], %r34;
    bar.warp.sync 0xffffffff;

    setp.lt.u32 %p9,  %r7, 16; setp.lt.u32 %p10, %r7, 24; setp.lt.u32 %p11, %r7, 28;
    sub.u32 %r24, %r7, 28;
    add.u32 %r25, %r24, 112; add.u32 %r26, %r24, 116;
    and.b32 %r27, %r24, 1; shl.b32 %r27, %r27, 2; shr.u32 %r28, %r24, 1;
    add.u32 %r27, %r27, %r28; add.u32 %r27, %r27, 120; add.u32 %r28, %r27, 2;
    @!%p11 bra FQV4_RDONE;
    add.u32 %r25, %r7, 40; add.u32 %r26, %r25, 4; add.u32 %r27, %r25, 8; add.u32 %r28, %r25, 12;
    @!%p10 bra FQV4_RDONE;
    add.u32 %r25, %r7, 64; add.u32 %r26, %r25, 8; add.u32 %r27, %r25, 16; add.u32 %r28, %r25, 24;
    @!%p9 bra FQV4_RDONE;
    mov.u32 %r25, %r7; add.u32 %r26, %r7, 16; add.u32 %r27, %r7, 32; add.u32 %r28, %r7, 48;
FQV4_RDONE:
    add.u32 %r25, %r25, %r19; add.u32 %r26, %r26, %r19;
    add.u32 %r27, %r27, %r19; add.u32 %r28, %r28, %r19;
    ld.shared.u8 %r34, [%r25];
    ld.shared.u8 %r35, [%r26]; shl.b32 %r35, %r35, 8;  or.b32 %r34, %r34, %r35;
    ld.shared.u8 %r36, [%r27]; shl.b32 %r36, %r36, 16; or.b32 %r34, %r34, %r36;
    ld.shared.u8 %r37, [%r28]; shl.b32 %r37, %r37, 24; or.b32 %r34, %r34, %r37;

    shfl.sync.bfly.b32 %r35, %r34, 4, 31, 0xffffffff;
    add.u32 %r29, %r1, 7; shr.u32 %r29, %r29, 3;
    shr.u32 %r30, %r4, 3; and.b32 %r31, %r4, 7;
    mad.lo.u32 %r32, %r8, %r29, %r30;
    mul.wide.u32 %rd5, %r32, 1152; add.u64 %rd5, %rd2, %rd5;
    setp.eq.u32 %p0, %r7, 0;
    mul.wide.u32 %rd6, %r31, 4; add.u64 %rd6, %rd5, %rd6;
    @%p0 st.global.f32 [%rd6 + 1024], %f7;
    and.b32 %r33, %r7, 4; setp.eq.u32 %p0, %r33, 0; @!%p0 bra FQV4_EXIT;
    shr.u32 %r36, %r7, 3; shl.b32 %r36, %r36, 8;
    and.b32 %r37, %r7, 3; shl.b32 %r33, %r31, 2; add.u32 %r37, %r37, %r33; shl.b32 %r37, %r37, 3;
    add.u32 %r36, %r36, %r37;
    cvt.u64.u32 %rd6, %r36; add.u64 %rd6, %rd5, %rd6;
    st.global.v2.u32 [%rd6], {%r34, %r35};
FQV4_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 15. bonsai_add_rmsnorm_f32(y, x, w, out, dim, eps)
//     Fuses residual add `y[i] += x[i]` + RMSNorm `out = rmsnorm(y, w)` using v4.f32.
//     Eliminates 128 add_inplace launches and 128 global re-reads of `h`.
//     A row 5120 wide: a thread issues its 5 loads of y and of x together, keeps
//     its 20 sums in registers through the norm, and issues its 5 loads of the
//     weights together (a load a turn, each waited for, was the kernel's time);
//     the same instructions in the same order a value as the path for any width.
//     Only a launch of 64 rows or fewer takes that path: past them it measured
//     no faster (128 rows: slower), and those take the path for any width.
//     Grid: (batch, 1, 1), Block: (256, 1, 1); requires dim % 4 == 0.
// -----------------------------------------------------------------------------
.visible .entry bonsai_add_rmsnorm_f32(
    .param .u64 p_y,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_eps
) {
    .shared .align 16 .f32 s_red[8];
    .reg .u64 %rd<14>;
    .reg .u32 %r<12>;
    .reg .f32 %f<60>;
    .reg .pred %p<4>;

    ld.param.u64 %rd0, [p_y];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_dim];
    ld.param.f32 %f0, [p_eps];

    mov.u32 %r1, %ctaid.x;      // row
    mov.u32 %r2, %tid.x;        // 0..255
    mul.lo.u32 %r3, %r1, %r0;
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd0, %rd4;   // y_row
    add.u64 %rd6, %rd1, %rd4;   // x_row
    add.u64 %rd7, %rd3, %rd4;   // out_row

    shr.u32 %r4, %r0, 2;        // dim4 = dim / 4
    mov.f32 %f1, 0f00000000;
    setp.ne.u32 %p3, %r4, 1280;
    mov.u32 %r8, %nctaid.x;
    setp.gt.u32 %p0, %r8, 64;
    or.pred %p3, %p3, %p0;
    @%p3 bra ARMS_ANY;
    // 5120 wide: the thread's 5 turns, their loads issued together
    mul.wide.u32 %rd8, %r2, 16;
    add.u64 %rd9,  %rd5, %rd8;
    add.u64 %rd10, %rd6, %rd8;
    ld.global.v4.f32 {%f20, %f21, %f22, %f23}, [%rd9+0];
    ld.global.v4.f32 {%f24, %f25, %f26, %f27}, [%rd9+4096];
    ld.global.v4.f32 {%f28, %f29, %f30, %f31}, [%rd9+8192];
    ld.global.v4.f32 {%f32, %f33, %f34, %f35}, [%rd9+12288];
    ld.global.v4.f32 {%f36, %f37, %f38, %f39}, [%rd9+16384];
    ld.global.nc.v4.f32 {%f40, %f41, %f42, %f43}, [%rd10+0];
    ld.global.nc.v4.f32 {%f44, %f45, %f46, %f47}, [%rd10+4096];
    ld.global.nc.v4.f32 {%f48, %f49, %f50, %f51}, [%rd10+8192];
    ld.global.nc.v4.f32 {%f52, %f53, %f54, %f55}, [%rd10+12288];
    ld.global.nc.v4.f32 {%f56, %f57, %f58, %f59}, [%rd10+16384];
    add.f32 %f20, %f20, %f40;
    add.f32 %f21, %f21, %f41;
    add.f32 %f22, %f22, %f42;
    add.f32 %f23, %f23, %f43;
    st.global.v4.f32 [%rd9+0], {%f20, %f21, %f22, %f23};
    fma.rn.f32 %f1, %f20, %f20, %f1;
    fma.rn.f32 %f1, %f21, %f21, %f1;
    fma.rn.f32 %f1, %f22, %f22, %f1;
    fma.rn.f32 %f1, %f23, %f23, %f1;
    add.f32 %f24, %f24, %f44;
    add.f32 %f25, %f25, %f45;
    add.f32 %f26, %f26, %f46;
    add.f32 %f27, %f27, %f47;
    st.global.v4.f32 [%rd9+4096], {%f24, %f25, %f26, %f27};
    fma.rn.f32 %f1, %f24, %f24, %f1;
    fma.rn.f32 %f1, %f25, %f25, %f1;
    fma.rn.f32 %f1, %f26, %f26, %f1;
    fma.rn.f32 %f1, %f27, %f27, %f1;
    add.f32 %f28, %f28, %f48;
    add.f32 %f29, %f29, %f49;
    add.f32 %f30, %f30, %f50;
    add.f32 %f31, %f31, %f51;
    st.global.v4.f32 [%rd9+8192], {%f28, %f29, %f30, %f31};
    fma.rn.f32 %f1, %f28, %f28, %f1;
    fma.rn.f32 %f1, %f29, %f29, %f1;
    fma.rn.f32 %f1, %f30, %f30, %f1;
    fma.rn.f32 %f1, %f31, %f31, %f1;
    add.f32 %f32, %f32, %f52;
    add.f32 %f33, %f33, %f53;
    add.f32 %f34, %f34, %f54;
    add.f32 %f35, %f35, %f55;
    st.global.v4.f32 [%rd9+12288], {%f32, %f33, %f34, %f35};
    fma.rn.f32 %f1, %f32, %f32, %f1;
    fma.rn.f32 %f1, %f33, %f33, %f1;
    fma.rn.f32 %f1, %f34, %f34, %f1;
    fma.rn.f32 %f1, %f35, %f35, %f1;
    add.f32 %f36, %f36, %f56;
    add.f32 %f37, %f37, %f57;
    add.f32 %f38, %f38, %f58;
    add.f32 %f39, %f39, %f59;
    st.global.v4.f32 [%rd9+16384], {%f36, %f37, %f38, %f39};
    fma.rn.f32 %f1, %f36, %f36, %f1;
    fma.rn.f32 %f1, %f37, %f37, %f1;
    fma.rn.f32 %f1, %f38, %f38, %f1;
    fma.rn.f32 %f1, %f39, %f39, %f1;
    bra ARMS_RED;
ARMS_ANY:
    mov.u32 %r5, %r2;
ARMS_SUM:
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra ARMS_RED;
    mul.wide.u32 %rd8, %r5, 16;
    add.u64 %rd9,  %rd5, %rd8; ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd9];
    add.u64 %rd10, %rd6, %rd8; ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd10];
    add.f32 %f2, %f2, %f6;
    add.f32 %f3, %f3, %f7;
    add.f32 %f4, %f4, %f8;
    add.f32 %f5, %f5, %f9;
    st.global.v4.f32 [%rd9], {%f2, %f3, %f4, %f5};
    fma.rn.f32 %f1, %f2, %f2, %f1;
    fma.rn.f32 %f1, %f3, %f3, %f1;
    fma.rn.f32 %f1, %f4, %f4, %f1;
    fma.rn.f32 %f1, %f5, %f5, %f1;
    add.u32 %r5, %r5, 256;
    bra ARMS_SUM;
ARMS_RED:
    shfl.sync.bfly.b32 %f10, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f10;

    and.b32 %r6, %r2, 31;
    shr.u32 %r7, %r2, 5;
    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra ARMS_SYNC1;
    mov.u64 %rd11, s_red;
    mul.wide.u32 %rd12, %r7, 4; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;
ARMS_SYNC1:
    bar.sync 0;

    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra ARMS_SYNC2;
    mov.u64 %rd11, s_red;
    ld.shared.f32 %f11, [%rd11 +  0];
    ld.shared.f32 %f12, [%rd11 +  4]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 +  8]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 12]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 16]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 20]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 24]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 28]; add.f32 %f11, %f11, %f12;
    cvt.rn.f32.u32 %f13, %r0;
    div.rn.f32 %f11, %f11, %f13;
    add.f32 %f11, %f11, %f0;
    sqrt.rn.f32 %f11, %f11;
    div.rn.f32 %f11, 0f3F800000, %f11;
    st.shared.f32 [%rd11], %f11;
ARMS_SYNC2:
    bar.sync 0;
    ld.shared.f32 %f14, [s_red];

    @%p3 bra ARMS_OUT0;
    // 5120 wide: the sums are in registers; the weights' loads issued together
    mul.wide.u32 %rd8, %r2, 16;
    add.u64 %rd10, %rd2, %rd8;
    add.u64 %rd13, %rd7, %rd8;
    ld.global.nc.v4.f32 {%f40, %f41, %f42, %f43}, [%rd10+0];
    ld.global.nc.v4.f32 {%f44, %f45, %f46, %f47}, [%rd10+4096];
    ld.global.nc.v4.f32 {%f48, %f49, %f50, %f51}, [%rd10+8192];
    ld.global.nc.v4.f32 {%f52, %f53, %f54, %f55}, [%rd10+12288];
    ld.global.nc.v4.f32 {%f56, %f57, %f58, %f59}, [%rd10+16384];
    mul.f32 %f20, %f20, %f14; mul.f32 %f20, %f20, %f40;
    mul.f32 %f21, %f21, %f14; mul.f32 %f21, %f21, %f41;
    mul.f32 %f22, %f22, %f14; mul.f32 %f22, %f22, %f42;
    mul.f32 %f23, %f23, %f14; mul.f32 %f23, %f23, %f43;
    st.global.v4.f32 [%rd13+0], {%f20, %f21, %f22, %f23};
    mul.f32 %f24, %f24, %f14; mul.f32 %f24, %f24, %f44;
    mul.f32 %f25, %f25, %f14; mul.f32 %f25, %f25, %f45;
    mul.f32 %f26, %f26, %f14; mul.f32 %f26, %f26, %f46;
    mul.f32 %f27, %f27, %f14; mul.f32 %f27, %f27, %f47;
    st.global.v4.f32 [%rd13+4096], {%f24, %f25, %f26, %f27};
    mul.f32 %f28, %f28, %f14; mul.f32 %f28, %f28, %f48;
    mul.f32 %f29, %f29, %f14; mul.f32 %f29, %f29, %f49;
    mul.f32 %f30, %f30, %f14; mul.f32 %f30, %f30, %f50;
    mul.f32 %f31, %f31, %f14; mul.f32 %f31, %f31, %f51;
    st.global.v4.f32 [%rd13+8192], {%f28, %f29, %f30, %f31};
    mul.f32 %f32, %f32, %f14; mul.f32 %f32, %f32, %f52;
    mul.f32 %f33, %f33, %f14; mul.f32 %f33, %f33, %f53;
    mul.f32 %f34, %f34, %f14; mul.f32 %f34, %f34, %f54;
    mul.f32 %f35, %f35, %f14; mul.f32 %f35, %f35, %f55;
    st.global.v4.f32 [%rd13+12288], {%f32, %f33, %f34, %f35};
    mul.f32 %f36, %f36, %f14; mul.f32 %f36, %f36, %f56;
    mul.f32 %f37, %f37, %f14; mul.f32 %f37, %f37, %f57;
    mul.f32 %f38, %f38, %f14; mul.f32 %f38, %f38, %f58;
    mul.f32 %f39, %f39, %f14; mul.f32 %f39, %f39, %f59;
    st.global.v4.f32 [%rd13+16384], {%f36, %f37, %f38, %f39};
    bra ARMS_EXIT;
ARMS_OUT0:
    mov.u32 %r5, %r2;
ARMS_OUT:
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra ARMS_EXIT;
    mul.wide.u32 %rd8, %r5, 16;
    add.u64 %rd9,  %rd5, %rd8; ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd9];
    add.u64 %rd10, %rd2, %rd8; ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd10];
    mul.f32 %f2, %f2, %f14; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f14; mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f4, %f14; mul.f32 %f4, %f4, %f8;
    mul.f32 %f5, %f5, %f14; mul.f32 %f5, %f5, %f9;
    add.u64 %rd13, %rd7, %rd8; st.global.v4.f32 [%rd13], {%f2, %f3, %f4, %f5};
    add.u32 %r5, %r5, 256;
    bra ARMS_OUT;
ARMS_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 16. ptq1_0_mma_pack16_swiglu_n8_f32(w_gate, w_up, x_q8, y_mid, rows, k, batch)
//     Fused FFN Gate + Up Tensor Core MMA + SwiGLU epilogue (B = 1..8).
//     32-bit weight/activation/sm_lut offsets (64 regs -> 8 CTAs/SM), prefetches
//     initial gate+up weights before LUT construction, and reads x_q8 ONCE for both.
//     Grid: (ceil(rows / 64), ceil(batch / 8), 1), Block: (128, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry ptq1_0_mma_pack16_swiglu_n8_f32(
    .param .u64 p_wg,
    .param .u64 p_wu,
    .param .u64 p_xq8,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
)
    .maxntid 128, 1, 1
{
    .shared .align 16 .u64 sm_lut[256];
    .reg .u64 %rd<10>;
    .reg .u32 %r<48>;
    .reg .s32 %rs<4>;
    .reg .b16 %h<2>;
    .reg .f32 %f<18>;
    .reg .pred %p<8>;
    .reg .u32 %rq<10>;

    ld.param.u64 %rd0, [p_wg];
    ld.param.u64 %rd1, [p_wu];
    ld.param.u64 %rd2, [p_xq8];
    ld.param.u32 %r0,  [p_rows];
    ld.param.u32 %r1,  [p_k];
    ld.param.u32 %r2,  [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;      // warp_id
    and.b32 %r5, %r3, 31;     // lane
    shr.u32 %r6, %r5, 2;      // g = lane >> 2
    and.b32 %r7, %r5, 3;      // t = lane & 3

    mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 2; add.u32 %r8, %r8, %r4;
    shl.b32 %r9, %r8, 4;
    setp.lt.u32 %p0, %r9, %r0;
    mov.u32 %r10, %ctaid.y; shl.b32 %r10, %r10, 3;
    setp.lt.u32 %p3, %r10, %r2;
    and.pred %p0, %p0, %p3;

    shr.u32 %r36, %r1, 7;     // nb = k / 128
    mul.lo.u32 %r12, %r8, %r36;
    mul.lo.u32 %r12, %r12, 448;
    shl.b32 %r13, %r5, 2; add.u32 %r37, %r12, %r13; // w_off_l (32-bit)
    shl.b32 %r13, %r6, 2; add.u32 %r38, %r12, %r13; // w_off_g (32-bit)

    // Issue initial 10 weight prefetches (gate + up) BEFORE sm_lut setup.
    setp.ne.u32 %p7, %r36, 0;
    and.pred %p7, %p7, %p0;
    cvt.u64.u32 %rd3, %r37; add.u64 %rd4, %rd0, %rd3; add.u64 %rd6, %rd1, %rd3;
    cvt.u64.u32 %rd3, %r38; add.u64 %rd5, %rd0, %rd3; add.u64 %rd7, %rd1, %rd3;
    @%p7 ld.global.nc.u32 %rq0, [%rd4 + 0];
    @%p7 ld.global.nc.u32 %rq1, [%rd4 + 128];
    @%p7 ld.global.nc.u32 %rq2, [%rd4 + 256];
    @%p7 ld.global.nc.u32 %rq3, [%rd5 + 384];
    @%p7 ld.global.nc.u32 %rq4, [%rd5 + 416];
    @%p7 ld.global.nc.u32 %rq5, [%rd6 + 0];
    @%p7 ld.global.nc.u32 %rq6, [%rd6 + 128];
    @%p7 ld.global.nc.u32 %rq7, [%rd6 + 256];
    @%p7 ld.global.nc.u32 %rq8, [%rd7 + 384];
    @%p7 ld.global.nc.u32 %rq9, [%rd7 + 416];

    mov.u32 %r43, sm_lut;
    mov.u32 %r14, %r3;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r20, %r16, 1; and.b32 %r20, %r20, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r21, %r16, 1; and.b32 %r21, %r21, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r22, %r16, 1; and.b32 %r22, %r22, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r23, %r16, 1; and.b32 %r23, %r23, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r24, %r16, 1; and.b32 %r24, %r24, 255;
    shl.b32 %r21, %r21, 8; shl.b32 %r22, %r22, 16; shl.b32 %r23, %r23, 24;
    or.b32 %r20, %r20, %r21; or.b32 %r20, %r20, %r22; or.b32 %r20, %r20, %r23;
    mad.lo.u32 %r17, %r3, 8, %r43;
    st.shared.v2.u32 [%r17], {%r20, %r24};

    add.u32 %r17, %r3, 128;
    mov.u32 %r14, %r17;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r20, %r16, 1; and.b32 %r20, %r20, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r21, %r16, 1; and.b32 %r21, %r21, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r22, %r16, 1; and.b32 %r22, %r22, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r23, %r16, 1; and.b32 %r23, %r23, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r24, %r16, 1; and.b32 %r24, %r24, 255;
    shl.b32 %r21, %r21, 8; shl.b32 %r22, %r22, 16; shl.b32 %r23, %r23, 24;
    or.b32 %r20, %r20, %r21; or.b32 %r20, %r20, %r22; or.b32 %r20, %r20, %r23;
    mad.lo.u32 %r17, %r17, 8, %r43;
    st.shared.v2.u32 [%r17], {%r20, %r24};
    bar.sync 0;

    @!%p0 bra SW8_EXIT;

    and.b32 %r14, %r7, 1; setp.eq.u32 %p1, %r14, 0;
    selp.u32 %r42, 0x5410, 0x7610, %p1;
    setp.lt.u32 %p2, %r7, 2;

    add.u32 %r15, %r10, %r6; setp.lt.u32 %p4, %r15, %r2;
    shl.b32 %r16, %r7, 1; add.u32 %r16, %r10, %r16; add.u32 %r17, %r16, 1;
    setp.lt.u32 %p5, %r16, %r2;
    setp.lt.u32 %p6, %r17, %r2;

    add.u32 %r41, %r2, 7; shr.u32 %r41, %r41, 3; mul.lo.u32 %r41, %r41, 1152;
    mul.lo.u32 %r14, %r10, 144;
    shl.b32 %r13, %r5, 3; add.u32 %r39, %r14, %r13;
    shl.b32 %r13, %r7, 3; add.u32 %r40, %r14, %r13; add.u32 %r40, %r40, 1024;

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;

SW8_LOOP:
    setp.eq.u32 %p0, %r36, 0; @%p0 bra SW8_STORE;
    // Move gate to r20..r24, advance offsets, prefetch NEXT gate right away.
    mov.u32 %r20, %rq0; mov.u32 %r21, %rq1; mov.u32 %r22, %rq2; mov.u32 %r23, %rq3; mov.u32 %r24, %rq4;
    sub.u32 %r36, %r36, 1;
    setp.ne.u32 %p7, %r36, 0;
    add.u32 %r37, %r37, 448;
    add.u32 %r38, %r38, 448;
    cvt.u64.u32 %rd3, %r37; add.u64 %rd4, %rd0, %rd3;
    cvt.u64.u32 %rd3, %r38; add.u64 %rd5, %rd0, %rd3;
    @%p7 ld.global.nc.u32 %rq0, [%rd4 + 0];
    @%p7 ld.global.nc.u32 %rq1, [%rd4 + 128];
    @%p7 ld.global.nc.u32 %rq2, [%rd4 + 256];
    @%p7 ld.global.nc.u32 %rq3, [%rd5 + 384];
    @%p7 ld.global.nc.u32 %rq4, [%rd5 + 416];

    cvt.u64.u32 %rd6, %r39; add.u64 %rd6, %rd2, %rd6;
    mov.u32 %r34, 0; mov.u32 %r35, 0;
    @%p4 ld.global.nc.v2.u32 {%r34, %r35}, [%rd6 + 0];
    mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000;
    cvt.u64.u32 %rd7, %r40; add.u64 %rd7, %rd2, %rd7;
    @%p5 ld.global.nc.f32 %f10, [%rd7 + 0];
    @%p6 ld.global.nc.f32 %f11, [%rd7 + 4];

    // === GATE ===
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    and.b32 %r25, %r20, 255;   mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r26, %r30}, [%r25];
    bfe.u32 %r25, %r20, 8, 8;  mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r27, %r31}, [%r25];
    bfe.u32 %r25, %r20, 16, 8; mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r28, %r32}, [%r25];
    shr.u32 %r25, %r20, 24;    mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r29, %r33}, [%r25];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs0, %rs1, %rs2, %rs3};
    prmt.b32 %r0, %r30, %r32, 0x0040; prmt.b32 %r1, %r31, %r33, 0x0040;

    mov.u32 %r44, 0; mov.u32 %r45, 0; @%p4 ld.global.nc.v2.u32 {%r44, %r45}, [%rd6 + 256];
    and.b32 %r25, %r21, 255;   mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r26, %r30}, [%r25];
    bfe.u32 %r25, %r21, 8, 8;  mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r27, %r31}, [%r25];
    bfe.u32 %r25, %r21, 16, 8; mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r28, %r32}, [%r25];
    shr.u32 %r25, %r21, 24;    mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r29, %r33}, [%r25];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r44, %r45}, {%rs0, %rs1, %rs2, %rs3};
    prmt.b32 %r2, %r30, %r32, 0x0040; prmt.b32 %r3, %r31, %r33, 0x0040;

    mov.u32 %r46, 0; mov.u32 %r47, 0; @%p4 ld.global.nc.v2.u32 {%r46, %r47}, [%rd6 + 512];
    and.b32 %r25, %r22, 255;   mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r26, %r30}, [%r25];
    bfe.u32 %r25, %r22, 8, 8;  mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r27, %r31}, [%r25];
    bfe.u32 %r25, %r22, 16, 8; mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r28, %r32}, [%r25];
    shr.u32 %r25, %r22, 24;    mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r29, %r33}, [%r25];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r46, %r47}, {%rs0, %rs1, %rs2, %rs3};
    prmt.b32 %r4, %r30, %r32, 0x0040; prmt.b32 %r5, %r31, %r33, 0x0040;

    mov.u32 %r18, 0; mov.u32 %r19, 0; @%p4 ld.global.nc.v2.u32 {%r18, %r19}, [%rd6 + 768];
    shr.u32 %r6, %r23, 16; selp.u32 %r7, %r23, %r6, %p2;
    and.b32 %r25, %r7, 255;  mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.u32 %r8, [%r25];
    bfe.u32 %r25, %r7, 8, 8; mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.u32 %r9, [%r25];
    prmt.b32 %r26, %r0, %r2, 0x5410; prmt.b32 %r27, %r1, %r3, 0x5410;
    prmt.b32 %r28, %r4, %r8, %r42;   prmt.b32 %r29, %r5, %r9, %r42;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r18, %r19}, {%rs0, %rs1, %rs2, %rs3};

    mov.b32 {%h0, %h1}, %r24; cvt.f32.f16 %f8, %h0; cvt.f32.f16 %f9, %h1;
    mul.f32 %f12, %f8, %f10; cvt.rn.f32.s32 %f16, %rs0; fma.rn.f32 %f0, %f16, %f12, %f0;
    mul.f32 %f13, %f8, %f11; cvt.rn.f32.s32 %f17, %rs1; fma.rn.f32 %f1, %f17, %f13, %f1;
    mul.f32 %f14, %f9, %f10; cvt.rn.f32.s32 %f16, %rs2; fma.rn.f32 %f2, %f16, %f14, %f2;
    mul.f32 %f15, %f9, %f11; cvt.rn.f32.s32 %f17, %rs3; fma.rn.f32 %f3, %f17, %f15, %f3;

    // Move up to r20..r24, prefetch NEXT up.
    mov.u32 %r20, %rq5; mov.u32 %r21, %rq6; mov.u32 %r22, %rq7; mov.u32 %r23, %rq8; mov.u32 %r24, %rq9;
    cvt.u64.u32 %rd3, %r37; add.u64 %rd4, %rd1, %rd3;
    cvt.u64.u32 %rd3, %r38; add.u64 %rd5, %rd1, %rd3;
    @%p7 ld.global.nc.u32 %rq5, [%rd4 + 0];
    @%p7 ld.global.nc.u32 %rq6, [%rd4 + 128];
    @%p7 ld.global.nc.u32 %rq7, [%rd4 + 256];
    @%p7 ld.global.nc.u32 %rq8, [%rd5 + 384];
    @%p7 ld.global.nc.u32 %rq9, [%rd5 + 416];

    // === UP (reuses x_q8 in r34/35, r44/45, r46/47, r18/19) ===
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    and.b32 %r25, %r20, 255;   mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r26, %r30}, [%r25];
    bfe.u32 %r25, %r20, 8, 8;  mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r27, %r31}, [%r25];
    bfe.u32 %r25, %r20, 16, 8; mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r28, %r32}, [%r25];
    shr.u32 %r25, %r20, 24;    mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r29, %r33}, [%r25];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r34, %r35}, {%rs0, %rs1, %rs2, %rs3};
    prmt.b32 %r0, %r30, %r32, 0x0040; prmt.b32 %r1, %r31, %r33, 0x0040;

    and.b32 %r25, %r21, 255;   mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r26, %r30}, [%r25];
    bfe.u32 %r25, %r21, 8, 8;  mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r27, %r31}, [%r25];
    bfe.u32 %r25, %r21, 16, 8; mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r28, %r32}, [%r25];
    shr.u32 %r25, %r21, 24;    mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r29, %r33}, [%r25];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r44, %r45}, {%rs0, %rs1, %rs2, %rs3};
    prmt.b32 %r2, %r30, %r32, 0x0040; prmt.b32 %r3, %r31, %r33, 0x0040;

    and.b32 %r25, %r22, 255;   mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r26, %r30}, [%r25];
    bfe.u32 %r25, %r22, 8, 8;  mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r27, %r31}, [%r25];
    bfe.u32 %r25, %r22, 16, 8; mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r28, %r32}, [%r25];
    shr.u32 %r25, %r22, 24;    mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.v2.u32 {%r29, %r33}, [%r25];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r46, %r47}, {%rs0, %rs1, %rs2, %rs3};
    prmt.b32 %r4, %r30, %r32, 0x0040; prmt.b32 %r5, %r31, %r33, 0x0040;

    shr.u32 %r6, %r23, 16; selp.u32 %r7, %r23, %r6, %p2;
    and.b32 %r25, %r7, 255;  mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.u32 %r8, [%r25];
    bfe.u32 %r25, %r7, 8, 8; mad.lo.u32 %r25, %r25, 8, %r43; ld.shared.u32 %r9, [%r25];
    prmt.b32 %r26, %r0, %r2, 0x5410; prmt.b32 %r27, %r1, %r3, 0x5410;
    prmt.b32 %r28, %r4, %r8, %r42;   prmt.b32 %r29, %r5, %r9, %r42;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r18, %r19}, {%rs0, %rs1, %rs2, %rs3};

    mov.b32 {%h0, %h1}, %r24; cvt.f32.f16 %f8, %h0; cvt.f32.f16 %f9, %h1;
    mul.f32 %f12, %f8, %f10; cvt.rn.f32.s32 %f16, %rs0; fma.rn.f32 %f4, %f16, %f12, %f4;
    mul.f32 %f13, %f8, %f11; cvt.rn.f32.s32 %f17, %rs1; fma.rn.f32 %f5, %f17, %f13, %f5;
    mul.f32 %f14, %f9, %f10; cvt.rn.f32.s32 %f16, %rs2; fma.rn.f32 %f6, %f16, %f14, %f6;
    mul.f32 %f15, %f9, %f11; cvt.rn.f32.s32 %f17, %rs3; fma.rn.f32 %f7, %f17, %f15, %f7;

    add.u32 %r39, %r39, %r41;
    add.u32 %r40, %r40, %r41;
    bra SW8_LOOP;

SW8_STORE:
    @!%p5 bra SW8_EXIT;
    neg.f32 %f12, %f0; mul.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; add.f32 %f12, %f12, 0f3F800000; div.rn.f32 %f12, %f0, %f12; mul.f32 %f0, %f12, %f4;
    neg.f32 %f13, %f1; mul.f32 %f13, %f13, 0f3FB8AA3B; ex2.approx.f32 %f13, %f13; add.f32 %f13, %f13, 0f3F800000; div.rn.f32 %f13, %f1, %f13; mul.f32 %f1, %f13, %f5;
    neg.f32 %f14, %f2; mul.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14; add.f32 %f14, %f14, 0f3F800000; div.rn.f32 %f14, %f2, %f14; mul.f32 %f2, %f14, %f6;
    neg.f32 %f15, %f3; mul.f32 %f15, %f15, 0f3FB8AA3B; ex2.approx.f32 %f15, %f15; add.f32 %f15, %f15, 0f3F800000; div.rn.f32 %f15, %f3, %f15; mul.f32 %f3, %f15, %f7;

    ld.param.u64 %rd8, [p_y];
    ld.param.u32 %r0,  [p_rows];
    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5; and.b32 %r5, %r3, 31;
    shr.u32 %r6, %r5, 2; and.b32 %r7, %r5, 3;
    mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 2; add.u32 %r8, %r8, %r4;
    shl.b32 %r9, %r8, 4; add.u32 %r19, %r9, %r6;
    mov.u32 %r10, %ctaid.y; shl.b32 %r10, %r10, 3;
    shl.b32 %r16, %r7, 1; add.u32 %r16, %r10, %r16;
    mad.lo.u32 %r25, %r16, %r0, %r19;
    mul.wide.u32 %rd9, %r25, 4; add.u64 %rd9, %rd8, %rd9;
    st.global.f32 [%rd9],      %f0;
    st.global.f32 [%rd9 + 32], %f2;
    @!%p6 bra SW8_EXIT;
    mul.wide.u32 %rd3, %r0, 4; add.u64 %rd9, %rd9, %rd3;
    st.global.f32 [%rd9],      %f1;
    st.global.f32 [%rd9 + 32], %f3;

SW8_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 17. quantize_x_q4_f32(x, out_q8, k, batch)
//     Quantizes f32 [batch, k] -> [k/32, batch, 36 B] (32x s8 + 4B f32 dx) for
//     blazing-fast Tensor Core Q4_0 MMA on blk.64 MTP.
//     Grid: (k / 32, batch, 1), Block: (32, 1, 1) (1 warp per 32-element Q4_0 block).
// -----------------------------------------------------------------------------
.visible .entry quantize_x_q4_f32(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .reg .pred %p<3>;
    .reg .u32 %r<14>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0, [p_k];
    ld.param.u32 %r1, [p_batch];

    mov.u32 %r2, %ctaid.x; // blk (0..k/32)
    mov.u32 %r3, %ctaid.y; // tok (0..batch)
    mov.u32 %r4, %tid.x;   // lane (0..31)
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra QQ4_EXIT;

    // idx = tok * k + blk * 32 + lane
    shl.b32 %r5, %r2, 5;
    mad.lo.u32 %r6, %r3, %r0, %r5;
    add.u32 %r6, %r6, %r4;
    mul.wide.u32 %rd2, %r6, 4;
    add.u64 %rd2, %rd0, %rd2;
    ld.global.nc.f32 %f0, [%rd2];

    abs.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; max.f32 %f1, %f1, %f2;

    mov.f32 %f3, 0f42FE0000;
    div.rn.f32 %f4, %f1, %f3; // dx
    setp.gt.f32 %p1, %f1, 0f00000000;
    mov.f32 %f5, 0f00000000;
    @%p1 div.rn.f32 %f5, %f3, %f1;

    mul.f32 %f6, %f0, %f5;
    cvt.rni.s32.f32 %rs0, %f6;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;

    // Output slot = (blk * batch + tok) * 36
    mad.lo.u32 %r7, %r2, %r1, %r3;
    mul.wide.u32 %rd3, %r7, 36;
    add.u64 %rd3, %rd1, %rd3;

    cvt.u64.u32 %rd4, %r4;
    add.u64 %rd4, %rd3, %rd4;
    st.global.s8 [%rd4], %rs0;
    setp.eq.u32 %p2, %r4, 0;
    @%p2 st.global.f32 [%rd3 + 32], %f4;

QQ4_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 18. q4_0_mma_pack16_n8_f32(w_q4p16, x_q8, y, rows, k, batch)
//     Zero-shared-memory, zero-LUT coalesced Q4_PACK16 Tensor Core MMA for blk.64 MTP.
//     Uses 1-block software prefetch across the K loop and 3-op carry-free nibble
//     unpack (`and 0x0f0f0f0f; add 0x78787878; xor 0x80808080`, no `mul`, 38 regs, 0 spills).
//     Supports deterministic Split-K via grid.z.
//     Grid: (ceil(rows / 64), ceil(batch / 8), sk), Block: (128, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry q4_0_mma_pack16_n8_f32(
    .param .u64 p_w,
    .param .u64 p_xq8,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .reg .u64 %rd<22>;
    .reg .u32 %r<44>;
    .reg .s32 %rs<6>;
    .reg .b16 %h<4>;
    .reg .f32 %f<18>;
    .reg .pred %p<9>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_xq8];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    shr.u32 %r6, %r5, 2;
    and.b32 %r7, %r5, 3;

    mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 2; add.u32 %r8, %r8, %r4;
    shl.b32 %r9, %r8, 4;
    setp.ge.u32 %p0, %r9, %r0; @%p0 bra Q4M_EXIT;
    mov.u32 %r10, %ctaid.y; shl.b32 %r10, %r10, 3;
    setp.ge.u32 %p0, %r10, %r2; @%p0 bra Q4M_EXIT;

    shr.u32 %r11, %r1, 5;
    mov.u32 %r12, %nctaid.z; mov.u32 %r13, %ctaid.z;
    add.u32 %r14, %r11, %r12; sub.u32 %r14, %r14, 1; div.u32 %r14, %r14, %r12;
    mul.lo.u32 %r18, %r13, %r14;
    add.u32 %r19, %r18, %r14; min.u32 %r11, %r19, %r11;
    shr.u32 %r19, %r1, 5;
    mad.lo.u32 %r14, %r8, %r19, %r18;
    mul.wide.u32 %rd3, %r14, 288; add.u64 %rd3, %rd0, %rd3;

    mul.lo.u32 %r19, %r13, %r2; mul.wide.u32 %rd19, %r19, %r0; shl.b64 %rd19, %rd19, 2; add.u64 %rd2, %rd2, %rd19;
    mul.wide.u32 %rd4, %r5, 8; mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd11, %rd3, %rd4;
    add.u64 %rd12, %rd3, %rd5; add.u64 %rd12, %rd12, 256;

    add.u32 %r15, %r10, %r6; setp.lt.u32 %p4, %r15, %r2;
    shl.b32 %r16, %r7, 1; add.u32 %r16, %r10, %r16; add.u32 %r17, %r16, 1;
    setp.lt.u32 %p5, %r16, %r2; setp.lt.u32 %p6, %r17, %r2;

    mul.wide.u32 %rd6, %r2, 36;
    cvt.u64.u32 %rd18, %r18; mul.lo.u64 %rd18, %rd18, %rd6;
    mul.wide.u32 %rd7, %r15, 36; mul.wide.u32 %rd8, %r7, 4; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd7, %rd18; add.u64 %rd7, %rd1, %rd7;
    mul.wide.u32 %rd9, %r16, 36; add.u64 %rd9, %rd9, %rd18; add.u64 %rd9, %rd1, %rd9; add.u64 %rd9, %rd9, 32;
    mul.wide.u32 %rd10, %r17, 36; add.u64 %rd10, %rd10, %rd18; add.u64 %rd10, %rd1, %rd10; add.u64 %rd10, %rd10, 32;

    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    setp.ge.u32 %p0, %r18, %r11; @%p0 bra Q4M_STORE;

    // Prologue: prefetch first K-block
    ld.global.nc.v2.u32 {%r32, %r33}, [%rd11];
    ld.global.nc.u32 %r34, [%rd12];
    mov.u32 %r35, 0; mov.u32 %r36, 0;
    @%p4 ld.global.nc.u32 %r35, [%rd7 +  0];
    @%p4 ld.global.nc.u32 %r36, [%rd7 + 16];
    mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000;
    @%p5 ld.global.nc.f32 %f16, [%rd9];
    @%p6 ld.global.nc.f32 %f17, [%rd10];

Q4M_LOOP:
    add.u32 %r18, %r18, 1;
    setp.lt.u32 %p7, %r18, %r11;
    mov.u32 %r20, %r32; mov.u32 %r21, %r33; mov.u32 %r22, %r34;
    mov.u32 %r30, %r35; mov.u32 %r31, %r36;
    mov.f32 %f6, %f16;  mov.f32 %f7, %f17;
    add.u64 %rd11, %rd11, 288; add.u64 %rd12, %rd12, 288;
    add.u64 %rd7, %rd7, %rd6; add.u64 %rd9, %rd9, %rd6; add.u64 %rd10, %rd10, %rd6;
    @%p7 ld.global.nc.v2.u32 {%r32, %r33}, [%rd11];
    @%p7 ld.global.nc.u32 %r34, [%rd12];
    and.pred %p8, %p7, %p4;
    @%p8 ld.global.nc.u32 %r35, [%rd7 +  0];
    @%p8 ld.global.nc.u32 %r36, [%rd7 + 16];
    and.pred %p8, %p7, %p5; @%p8 ld.global.nc.f32 %f16, [%rd9];
    and.pred %p8, %p7, %p6; @%p8 ld.global.nc.f32 %f17, [%rd10];

    // 3-op carry-free nibble unpack: (n & 0xf) - 8 == ((n & 0xf) + 0x78) ^ 0x80
    and.b32 %r26, %r20, 0x0f0f0f0f; add.u32 %r26, %r26, 0x78787878; xor.b32 %r26, %r26, 0x80808080;
    and.b32 %r27, %r21, 0x0f0f0f0f; add.u32 %r27, %r27, 0x78787878; xor.b32 %r27, %r27, 0x80808080;
    shr.u32 %r20, %r20, 4; and.b32 %r28, %r20, 0x0f0f0f0f; add.u32 %r28, %r28, 0x78787878; xor.b32 %r28, %r28, 0x80808080;
    shr.u32 %r21, %r21, 4; and.b32 %r29, %r21, 0x0f0f0f0f; add.u32 %r29, %r29, 0x78787878; xor.b32 %r29, %r29, 0x80808080;

    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r30, %r31}, {%rs0, %rs1, %rs2, %rs3};

    mov.b32 {%h0, %h1}, %r22;
    cvt.f32.f16 %f4, %h0; cvt.f32.f16 %f5, %h1;
    mul.f32 %f8,  %f4, %f6; cvt.rn.f32.s32 %f12, %rs0; fma.rn.f32 %f0, %f12, %f8,  %f0;
    mul.f32 %f9,  %f4, %f7; cvt.rn.f32.s32 %f13, %rs1; fma.rn.f32 %f1, %f13, %f9,  %f1;
    mul.f32 %f10, %f5, %f6; cvt.rn.f32.s32 %f14, %rs2; fma.rn.f32 %f2, %f14, %f10, %f2;
    mul.f32 %f11, %f5, %f7; cvt.rn.f32.s32 %f15, %rs3; fma.rn.f32 %f3, %f15, %f11, %f3;

    @%p7 bra Q4M_LOOP;

Q4M_STORE:
    add.u32 %r19, %r9, %r6;
    @!%p5 bra Q4M_CHK1;
    mad.lo.u32 %r25, %r16, %r0, %r19;
    mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14],      %f0;
    st.global.f32 [%rd14 + 32], %f2;
Q4M_CHK1:
    @!%p6 bra Q4M_EXIT;
    mad.lo.u32 %r25, %r17, %r0, %r19;
    mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14],      %f1;
    st.global.f32 [%rd14 + 32], %f3;

Q4M_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 19. bonsai_read_xor_u32(p, out, words): what the device can read (lab probe).
//     Each CTA XORs its own `words` u32 words of `p` (a multiple of 512), every
//     thread 4 words a turn and each turn 2048 neighbouring bytes, and stores one
//     word a thread at out[ctaid.x * 128 + tid]. With next to no arithmetic, its
//     time is the time to read: the ceiling the weight kernels are held against.
//     Grid: (ctas, 1, 1), Block: (128, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry bonsai_read_xor_u32(
    .param .u64 p_p,
    .param .u64 p_out,
    .param .u32 p_words
) {
    .reg .u64 %rd<6>;
    .reg .u32 %r<12>;
    .reg .pred %p<1>;

    ld.param.u64 %rd0, [p_p];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0, [p_words];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    mul.wide.u32 %rd2, %r2, %r0;      // this CTA's first word
    cvt.u64.u32 %rd3, %r1;
    add.u64 %rd2, %rd2, %rd3;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd2, %rd0, %rd2;         // this thread's first word
    shr.u32 %r3, %r0, 9;              // turns
    mov.u32 %r4, 0;
    mov.u32 %r5, 0;
RX_LOOP:
    setp.ge.u32 %p0, %r5, %r3;
    @%p0 bra RX_DONE;
    ld.global.nc.u32 %r6, [%rd2];
    ld.global.nc.u32 %r7, [%rd2 + 512];
    ld.global.nc.u32 %r8, [%rd2 + 1024];
    ld.global.nc.u32 %r9, [%rd2 + 1536];
    xor.b32 %r6, %r6, %r7;
    xor.b32 %r8, %r8, %r9;
    xor.b32 %r4, %r4, %r6;
    xor.b32 %r4, %r4, %r8;
    add.u64 %rd2, %rd2, 2048;
    add.u32 %r5, %r5, 1;
    bra RX_LOOP;
RX_DONE:
    shl.b32 %r10, %r2, 7;
    add.u32 %r10, %r10, %r1;
    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd4, %rd1, %rd4;
    st.global.u32 [%rd4], %r4;
    ret;
}

// -----------------------------------------------------------------------------
// 20. ptq1_0_mma_pack16_n64_f32: 64-token prefill PACK16 Tensor Core MMA
//     with cp.async.cg double-buffered shared-memory activation staging (1 bar/K)
//     and 4-way interleaved s32 accumulators (bit-exact with n32).
//     Grid: (ceil(batch / 64), ceil(rows / 64), sk), Block: (128, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry ptq1_0_mma_pack16_n64_f32(
    .param .u64 p_w,
    .param .u64 p_xq8,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .shared .align 16 .u64 sm_lut[256];
    .shared .align 16 .u8  sm_x[16384];
    .shared .align 16 .f32 sm_dx[128];
    .reg .u64 %rd_wgl, %rd_wgg, %rd_gx, %rd_gdx, %rd_xstr, %rd_t0, %rd_t1, %rd_t2;
    .reg .u32 %r<40>;
    .reg .u32 %r_lut, %r_sx_st, %r_sdx_st, %r_sx_rd, %r_sdx_rd;
    .reg .u32 %r_rx, %r_rdx, %r_bx, %r_bdx, %r_buf, %r_nbuf;
    .reg .u32 %r_sz<4>, %r_szdx;
    .reg .u32 %ra<16>;
    .reg .u32 %rb<8>;
    .reg .u32 %rq<5>;
    .reg .f32 %f<32>;
    .reg .s32 %rs<16>;
    .reg .b16 %h<2>;
    .reg .f32 %fdw0, %fdw1, %fdx0, %fdx1, %fs<4>, %fc<4>;
    .reg .pred %p<8>, %p_dx;

    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    mov.u32 %r_lut, sm_lut;
    mov.u32 %r14, %r3;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r20, %r16, 1; and.b32 %r20, %r20, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r21, %r16, 1; and.b32 %r21, %r21, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r22, %r16, 1; and.b32 %r22, %r22, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r23, %r16, 1; and.b32 %r23, %r23, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r24, %r16, 1; and.b32 %r24, %r24, 255;
    shl.b32 %r21, %r21, 8; shl.b32 %r22, %r22, 16; shl.b32 %r23, %r23, 24;
    or.b32 %r20, %r20, %r21; or.b32 %r20, %r20, %r22; or.b32 %r20, %r20, %r23;
    shl.b32 %r25, %r3, 3; add.u32 %r25, %r_lut, %r25;
    st.shared.v2.u32 [%r25], {%r20, %r24};
    add.u32 %r17, %r3, 128;
    mov.u32 %r14, %r17;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r20, %r16, 1; and.b32 %r20, %r20, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r21, %r16, 1; and.b32 %r21, %r21, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r22, %r16, 1; and.b32 %r22, %r22, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r23, %r16, 1; and.b32 %r23, %r23, 255; and.b32 %r14, %r15, 255;
    mul.lo.u32 %r15, %r14, 3; shr.u32 %r16, %r15, 8; sub.u32 %r24, %r16, 1; and.b32 %r24, %r24, 255;
    shl.b32 %r21, %r21, 8; shl.b32 %r22, %r22, 16; shl.b32 %r23, %r23, 24;
    or.b32 %r20, %r20, %r21; or.b32 %r20, %r20, %r22; or.b32 %r20, %r20, %r23;
    shl.b32 %r25, %r17, 3; add.u32 %r25, %r_lut, %r25;
    st.shared.v2.u32 [%r25], {%r20, %r24};
    bar.sync 0;

    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    shr.u32 %r6, %r5, 2;
    and.b32 %r7, %r5, 3;

    mov.u32 %r8, %ctaid.y;
    shl.b32 %r8, %r8, 2;
    add.u32 %r8, %r8, %r4;
    shl.b32 %r9, %r8, 4;
    setp.lt.u32 %p5, %r9, %r0;

    mov.u32 %r10, %ctaid.x;
    shl.b32 %r10, %r10, 6;
    setp.ge.u32 %p0, %r10, %r2;
    @%p0 bra M64_EXIT;

    shr.u32 %r11, %r1, 7;
    mov.u32 %r17, %nctaid.z;
    mov.u32 %r19, %ctaid.z;
    add.u32 %r12, %r11, %r17;
    sub.u32 %r12, %r12, 1;
    div.u32 %r12, %r12, %r17;
    mul.lo.u32 %r18, %r19, %r12;
    add.u32 %r25, %r18, %r12;
    min.u32 %r11, %r25, %r11;
    setp.ge.u32 %p6, %r18, %r11;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000; mov.f32 %f9, 0f00000000; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000; mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000; mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000;
    mov.f32 %f20, 0f00000000; mov.f32 %f21, 0f00000000; mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000;
    mov.f32 %f24, 0f00000000; mov.f32 %f25, 0f00000000; mov.f32 %f26, 0f00000000; mov.f32 %f27, 0f00000000;
    mov.f32 %f28, 0f00000000; mov.f32 %f29, 0f00000000; mov.f32 %f30, 0f00000000; mov.f32 %f31, 0f00000000;
    @%p6 bra M64_STORE;
    sub.u32 %r36, %r11, %r18;

    shr.u32 %r25, %r0, 4;
    sub.u32 %r25, %r25, 1;
    min.u32 %r26, %r8, %r25;
    shr.u32 %r25, %r1, 7;
    mad.lo.u32 %r12, %r26, %r25, %r18;
    mul.wide.u32 %rd_t0, %r12, 448;
    mul.wide.u32 %rd_t1, %r5, 4;
    mul.wide.u32 %rd_t2, %r6, 4;
    ld.param.u64 %rd_wgl, [p_w];
    add.u64 %rd_wgg, %rd_wgl, %rd_t0;
    add.u64 %rd_wgl, %rd_wgg, %rd_t1;
    add.u64 %rd_wgg, %rd_wgg, %rd_t2;

    and.b32 %r14, %r7, 1;
    setp.eq.u32 %p1, %r14, 0;
    selp.u32 %r35, 0x5410, 0x7610, %p1;
    setp.lt.u32 %p2, %r7, 2;

    add.u32 %r27, %r2, 7;
    shr.u32 %r27, %r27, 3;
    mul.wide.u32 %rd_xstr, %r27, 1152;
    cvt.u64.u32 %rd_t0, %r18;
    mul.lo.u64 %rd_t0, %rd_t0, %rd_xstr;
    shr.u32 %r28, %r10, 3;
    mul.wide.u32 %rd_t1, %r28, 1152;
    add.u64 %rd_t1, %rd_t1, %rd_t0;
    ld.param.u64 %rd_t2, [p_xq8];
    add.u64 %rd_t1, %rd_t2, %rd_t1;

    shr.u32 %r29, %r3, 6;
    and.b32 %r30, %r3, 63;
    mul.lo.u32 %r31, %r29, 1152;
    shl.b32 %r32, %r30, 4;
    add.u32 %r31, %r31, %r32;
    cvt.u64.u32 %rd_gx, %r31;
    add.u64 %rd_gx, %rd_t1, %rd_gx;

    mov.u32 %r_sx_st, sm_x;
    shl.b32 %r31, %r3, 4;
    add.u32 %r_sx_st, %r_sx_st, %r31;

    add.u32 %r33, %r28, %r29;
    add.u32 %r34, %r33, 0; setp.lt.u32 %p0, %r34, %r27; selp.u32 %r_sz0, 16, 0, %p0;
    add.u32 %r34, %r33, 2; setp.lt.u32 %p0, %r34, %r27; selp.u32 %r_sz1, 16, 0, %p0;
    add.u32 %r34, %r33, 4; setp.lt.u32 %p0, %r34, %r27; selp.u32 %r_sz2, 16, 0, %p0;
    add.u32 %r34, %r33, 6; setp.lt.u32 %p0, %r34, %r27; selp.u32 %r_sz3, 16, 0, %p0;
    setp.lt.u32 %p_dx, %r3, 16;
    shr.u32 %r29, %r3, 1;
    and.b32 %r30, %r3, 1;
    add.u32 %r34, %r28, %r29;
    setp.lt.u32 %p0, %r34, %r27;
    selp.u32 %r_szdx, 16, 0, %p0;
    mul.lo.u32 %r31, %r29, 1152;
    shl.b32 %r32, %r30, 4;
    add.u32 %r31, %r31, %r32;
    add.u32 %r31, %r31, 1024;
    cvt.u64.u32 %rd_gdx, %r31;
    add.u64 %rd_gdx, %rd_t1, %rd_gdx;

    mov.u32 %r_sdx_st, sm_dx;
    shl.b32 %r31, %r3, 4;
    add.u32 %r_sdx_st, %r_sdx_st, %r31;

    mov.u32 %r_sx_rd, sm_x;
    shl.b32 %r31, %r5, 3;
    add.u32 %r_sx_rd, %r_sx_rd, %r31;

    mov.u32 %r_sdx_rd, sm_dx;
    shl.b32 %r31, %r7, 3;
    add.u32 %r_sdx_rd, %r_sdx_rd, %r31;
    cp.async.cg.shared.global [%r_sx_st + 0], [%rd_gx + 0], 16, %r_sz0;
    cp.async.cg.shared.global [%r_sx_st + 2048], [%rd_gx + 2304], 16, %r_sz1;
    cp.async.cg.shared.global [%r_sx_st + 4096], [%rd_gx + 4608], 16, %r_sz2;
    cp.async.cg.shared.global [%r_sx_st + 6144], [%rd_gx + 6912], 16, %r_sz3;
    @%p_dx cp.async.cg.shared.global [%r_sdx_st], [%rd_gdx], 16, %r_szdx;
    cp.async.commit_group;
    add.u64 %rd_gx, %rd_gx, %rd_xstr;
    add.u64 %rd_gdx, %rd_gdx, %rd_xstr;

    ld.global.nc.u32 %rq0, [%rd_wgl +   0];
    ld.global.nc.u32 %rq1, [%rd_wgl + 128];
    ld.global.nc.u32 %rq2, [%rd_wgl + 256];
    ld.global.nc.u32 %rq3, [%rd_wgg + 384];
    ld.global.nc.u32 %rq4, [%rd_wgg + 416];

    cp.async.wait_group 0;
    bar.sync 0;
    mov.u32 %r_buf, 0;

M64_LOOP:
    sub.u32 %r36, %r36, 1;
    setp.ne.u32 %p7, %r36, 0;

    mul.lo.u32 %r37, %r_buf, 8192; add.u32 %r_rx, %r_sx_rd, %r37;
    mul.lo.u32 %r37, %r_buf, 256; add.u32 %r_rdx, %r_sdx_rd, %r37;
    xor.b32 %r_nbuf, %r_buf, 1;
    @!%p7 bra M64_NOPF;
    mul.lo.u32 %r37, %r_nbuf, 8192; add.u32 %r_bx, %r_sx_st, %r37;
    mul.lo.u32 %r37, %r_nbuf, 256; add.u32 %r_bdx, %r_sdx_st, %r37;
    cp.async.cg.shared.global [%r_bx + 0], [%rd_gx + 0], 16, %r_sz0;
    cp.async.cg.shared.global [%r_bx + 2048], [%rd_gx + 2304], 16, %r_sz1;
    cp.async.cg.shared.global [%r_bx + 4096], [%rd_gx + 4608], 16, %r_sz2;
    cp.async.cg.shared.global [%r_bx + 6144], [%rd_gx + 6912], 16, %r_sz3;
    @%p_dx cp.async.cg.shared.global [%r_bdx], [%rd_gdx], 16, %r_szdx;
    cp.async.commit_group;
    add.u64 %rd_gx, %rd_gx, %rd_xstr;
    add.u64 %rd_gdx, %rd_gdx, %rd_xstr;
M64_NOPF:
    mov.u32 %r20, %rq0; mov.u32 %r21, %rq1; mov.u32 %r22, %rq2; mov.u32 %r23, %rq3; mov.u32 %r24, %rq4;
    add.u64 %rd_wgl, %rd_wgl, 448;
    add.u64 %rd_wgg, %rd_wgg, 448;
    @%p7 ld.global.nc.u32 %rq0, [%rd_wgl +   0];
    @%p7 ld.global.nc.u32 %rq1, [%rd_wgl + 128];
    @%p7 ld.global.nc.u32 %rq2, [%rd_wgl + 256];
    @%p7 ld.global.nc.u32 %rq3, [%rd_wgg + 384];
    @%p7 ld.global.nc.u32 %rq4, [%rd_wgg + 416];
    and.b32 %r25, %r20, 255;   shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.v2.u32 {%ra0, %r30}, [%r25];
    bfe.u32 %r25, %r20, 8, 8;  shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.v2.u32 {%ra1, %r31}, [%r25];
    bfe.u32 %r25, %r20, 16, 8; shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.v2.u32 {%ra2, %r32}, [%r25];
    shr.u32 %r25, %r20, 24;    shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.v2.u32 {%ra3, %r33}, [%r25];
    prmt.b32 %r26, %r30, %r32, 0x0040; prmt.b32 %r27, %r31, %r33, 0x0040;

    and.b32 %r25, %r21, 255;   shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.v2.u32 {%ra4, %r30}, [%r25];
    bfe.u32 %r25, %r21, 8, 8;  shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.v2.u32 {%ra5, %r31}, [%r25];
    bfe.u32 %r25, %r21, 16, 8; shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.v2.u32 {%ra6, %r32}, [%r25];
    shr.u32 %r25, %r21, 24;    shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.v2.u32 {%ra7, %r33}, [%r25];
    prmt.b32 %r28, %r30, %r32, 0x0040; prmt.b32 %r29, %r31, %r33, 0x0040;

    and.b32 %r25, %r22, 255;   shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.v2.u32 {%ra8,  %r30}, [%r25];
    bfe.u32 %r25, %r22, 8, 8;  shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.v2.u32 {%ra9,  %r31}, [%r25];
    bfe.u32 %r25, %r22, 16, 8; shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.v2.u32 {%ra10, %r32}, [%r25];
    shr.u32 %r25, %r22, 24;    shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.v2.u32 {%ra11, %r33}, [%r25];
    prmt.b32 %r30, %r30, %r32, 0x0040; prmt.b32 %r31, %r31, %r33, 0x0040;

    shr.u32 %r32, %r23, 16;
    selp.u32 %r33, %r23, %r32, %p2;
    and.b32 %r25, %r33, 255;   shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.u32 %r32, [%r25];
    bfe.u32 %r25, %r33, 8, 8;  shl.b32 %r25, %r25, 3; add.u32 %r25, %r_lut, %r25; ld.shared.u32 %r33, [%r25];
    prmt.b32 %ra12, %r26, %r28, 0x5410;
    prmt.b32 %ra13, %r27, %r29, 0x5410;
    prmt.b32 %ra14, %r30, %r32, %r35;
    prmt.b32 %ra15, %r31, %r33, %r35;

    mov.b32 {%h0, %h1}, %r24;
    cvt.f32.f16 %fdw0, %h0;
    cvt.f32.f16 %fdw1, %h1;
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    mov.s32 %rs4, 0; mov.s32 %rs5, 0; mov.s32 %rs6, 0; mov.s32 %rs7, 0;
    mov.s32 %rs8, 0; mov.s32 %rs9, 0; mov.s32 %rs10, 0; mov.s32 %rs11, 0;
    mov.s32 %rs12, 0; mov.s32 %rs13, 0; mov.s32 %rs14, 0; mov.s32 %rs15, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_rx + 0];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_rx + 1024];
    ld.shared.v2.u32 {%rb4, %rb5}, [%r_rx + 2048];
    ld.shared.v2.u32 {%rb6, %rb7}, [%r_rx + 3072];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra0, %ra1, %ra2, %ra3}, {%rb4, %rb5}, {%rs8, %rs9, %rs10, %rs11};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra0, %ra1, %ra2, %ra3}, {%rb6, %rb7}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_rx + 256];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_rx + 1280];
    ld.shared.v2.u32 {%rb4, %rb5}, [%r_rx + 2304];
    ld.shared.v2.u32 {%rb6, %rb7}, [%r_rx + 3328];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra4, %ra5, %ra6, %ra7}, {%rb4, %rb5}, {%rs8, %rs9, %rs10, %rs11};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra4, %ra5, %ra6, %ra7}, {%rb6, %rb7}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_rx + 512];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_rx + 1536];
    ld.shared.v2.u32 {%rb4, %rb5}, [%r_rx + 2560];
    ld.shared.v2.u32 {%rb6, %rb7}, [%r_rx + 3584];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra8, %ra9, %ra10, %ra11}, {%rb4, %rb5}, {%rs8, %rs9, %rs10, %rs11};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra8, %ra9, %ra10, %ra11}, {%rb6, %rb7}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_rx + 768];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_rx + 1792];
    ld.shared.v2.u32 {%rb4, %rb5}, [%r_rx + 2816];
    ld.shared.v2.u32 {%rb6, %rb7}, [%r_rx + 3840];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra12, %ra13, %ra14, %ra15}, {%rb4, %rb5}, {%rs8, %rs9, %rs10, %rs11};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra12, %ra13, %ra14, %ra15}, {%rb6, %rb7}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_rdx + 0];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs0; fma.rn.f32 %f0, %fc0, %fs0, %f0;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs1; fma.rn.f32 %f1, %fc1, %fs1, %f1;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs2; fma.rn.f32 %f2, %fc2, %fs2, %f2;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs3; fma.rn.f32 %f3, %fc3, %fs3, %f3;
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_rdx + 32];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs4; fma.rn.f32 %f4, %fc0, %fs0, %f4;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs5; fma.rn.f32 %f5, %fc1, %fs1, %f5;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs6; fma.rn.f32 %f6, %fc2, %fs2, %f6;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs7; fma.rn.f32 %f7, %fc3, %fs3, %f7;
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_rdx + 64];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs8; fma.rn.f32 %f8, %fc0, %fs0, %f8;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs9; fma.rn.f32 %f9, %fc1, %fs1, %f9;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs10; fma.rn.f32 %f10, %fc2, %fs2, %f10;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs11; fma.rn.f32 %f11, %fc3, %fs3, %f11;
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_rdx + 96];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs12; fma.rn.f32 %f12, %fc0, %fs0, %f12;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs13; fma.rn.f32 %f13, %fc1, %fs1, %f13;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs14; fma.rn.f32 %f14, %fc2, %fs2, %f14;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs15; fma.rn.f32 %f15, %fc3, %fs3, %f15;
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    mov.s32 %rs4, 0; mov.s32 %rs5, 0; mov.s32 %rs6, 0; mov.s32 %rs7, 0;
    mov.s32 %rs8, 0; mov.s32 %rs9, 0; mov.s32 %rs10, 0; mov.s32 %rs11, 0;
    mov.s32 %rs12, 0; mov.s32 %rs13, 0; mov.s32 %rs14, 0; mov.s32 %rs15, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_rx + 4096];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_rx + 5120];
    ld.shared.v2.u32 {%rb4, %rb5}, [%r_rx + 6144];
    ld.shared.v2.u32 {%rb6, %rb7}, [%r_rx + 7168];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra0, %ra1, %ra2, %ra3}, {%rb4, %rb5}, {%rs8, %rs9, %rs10, %rs11};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra0, %ra1, %ra2, %ra3}, {%rb6, %rb7}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_rx + 4352];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_rx + 5376];
    ld.shared.v2.u32 {%rb4, %rb5}, [%r_rx + 6400];
    ld.shared.v2.u32 {%rb6, %rb7}, [%r_rx + 7424];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra4, %ra5, %ra6, %ra7}, {%rb4, %rb5}, {%rs8, %rs9, %rs10, %rs11};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra4, %ra5, %ra6, %ra7}, {%rb6, %rb7}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_rx + 4608];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_rx + 5632];
    ld.shared.v2.u32 {%rb4, %rb5}, [%r_rx + 6656];
    ld.shared.v2.u32 {%rb6, %rb7}, [%r_rx + 7680];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra8, %ra9, %ra10, %ra11}, {%rb4, %rb5}, {%rs8, %rs9, %rs10, %rs11};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra8, %ra9, %ra10, %ra11}, {%rb6, %rb7}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_rx + 4864];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_rx + 5888];
    ld.shared.v2.u32 {%rb4, %rb5}, [%r_rx + 6912];
    ld.shared.v2.u32 {%rb6, %rb7}, [%r_rx + 7936];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra12, %ra13, %ra14, %ra15}, {%rb4, %rb5}, {%rs8, %rs9, %rs10, %rs11};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra12, %ra13, %ra14, %ra15}, {%rb6, %rb7}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_rdx + 128];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs0; fma.rn.f32 %f16, %fc0, %fs0, %f16;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs1; fma.rn.f32 %f17, %fc1, %fs1, %f17;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs2; fma.rn.f32 %f18, %fc2, %fs2, %f18;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs3; fma.rn.f32 %f19, %fc3, %fs3, %f19;
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_rdx + 160];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs4; fma.rn.f32 %f20, %fc0, %fs0, %f20;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs5; fma.rn.f32 %f21, %fc1, %fs1, %f21;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs6; fma.rn.f32 %f22, %fc2, %fs2, %f22;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs7; fma.rn.f32 %f23, %fc3, %fs3, %f23;
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_rdx + 192];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs8; fma.rn.f32 %f24, %fc0, %fs0, %f24;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs9; fma.rn.f32 %f25, %fc1, %fs1, %f25;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs10; fma.rn.f32 %f26, %fc2, %fs2, %f26;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs11; fma.rn.f32 %f27, %fc3, %fs3, %f27;
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_rdx + 224];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs12; fma.rn.f32 %f28, %fc0, %fs0, %f28;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs13; fma.rn.f32 %f29, %fc1, %fs1, %f29;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs14; fma.rn.f32 %f30, %fc2, %fs2, %f30;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs15; fma.rn.f32 %f31, %fc3, %fs3, %f31;
    @!%p7 bra M64_STORE;
    cp.async.wait_group 0;
    bar.sync 0;
    mov.u32 %r_buf, %r_nbuf;
    bra M64_LOOP;

M64_STORE:
    @!%p5 bra M64_EXIT;
    ld.param.u64 %rd_t0, [p_y];
    mul.lo.u32 %r25, %r19, %r2;
    mul.wide.u32 %rd_t1, %r25, %r0;
    shl.b64 %rd_t1, %rd_t1, 2;
    add.u64 %rd_t0, %rd_t0, %rd_t1;

    add.u32 %r14, %r9, %r6;
    mul.wide.u32 %rd_t1, %r14, 4;
    add.u64 %rd_t0, %rd_t0, %rd_t1;
    mul.wide.u32 %rd_t1, %r0, 4;
    shl.b32 %r16, %r7, 1;
    add.u32 %r16, %r10, %r16;
    mul.wide.u32 %rd_t2, %r16, %r0;
    shl.b64 %rd_t2, %rd_t2, 2;
    add.u64 %rd_t0, %rd_t0, %rd_t2;
    shl.b64 %rd_xstr, %rd_t1, 3;
    add.u32 %r34, %r16, 0;     setp.lt.u32 %p0, %r34, %r2;
    add.u32 %r34, %r16, 1; setp.lt.u32 %p1, %r34, %r2;
    @%p0 st.global.f32 [%rd_t0 +  0], %f0;
    @%p0 st.global.f32 [%rd_t0 + 32], %f2;
    add.u64 %rd_t2, %rd_t0, %rd_t1;
    @%p1 st.global.f32 [%rd_t2 +  0], %f1;
    @%p1 st.global.f32 [%rd_t2 + 32], %f3;
    add.u64 %rd_t0, %rd_t0, %rd_xstr;
    add.u32 %r34, %r16, 8;     setp.lt.u32 %p0, %r34, %r2;
    add.u32 %r34, %r16, 9; setp.lt.u32 %p1, %r34, %r2;
    @%p0 st.global.f32 [%rd_t0 +  0], %f4;
    @%p0 st.global.f32 [%rd_t0 + 32], %f6;
    add.u64 %rd_t2, %rd_t0, %rd_t1;
    @%p1 st.global.f32 [%rd_t2 +  0], %f5;
    @%p1 st.global.f32 [%rd_t2 + 32], %f7;
    add.u64 %rd_t0, %rd_t0, %rd_xstr;
    add.u32 %r34, %r16, 16;     setp.lt.u32 %p0, %r34, %r2;
    add.u32 %r34, %r16, 17; setp.lt.u32 %p1, %r34, %r2;
    @%p0 st.global.f32 [%rd_t0 +  0], %f8;
    @%p0 st.global.f32 [%rd_t0 + 32], %f10;
    add.u64 %rd_t2, %rd_t0, %rd_t1;
    @%p1 st.global.f32 [%rd_t2 +  0], %f9;
    @%p1 st.global.f32 [%rd_t2 + 32], %f11;
    add.u64 %rd_t0, %rd_t0, %rd_xstr;
    add.u32 %r34, %r16, 24;     setp.lt.u32 %p0, %r34, %r2;
    add.u32 %r34, %r16, 25; setp.lt.u32 %p1, %r34, %r2;
    @%p0 st.global.f32 [%rd_t0 +  0], %f12;
    @%p0 st.global.f32 [%rd_t0 + 32], %f14;
    add.u64 %rd_t2, %rd_t0, %rd_t1;
    @%p1 st.global.f32 [%rd_t2 +  0], %f13;
    @%p1 st.global.f32 [%rd_t2 + 32], %f15;
    add.u64 %rd_t0, %rd_t0, %rd_xstr;
    add.u32 %r34, %r16, 32;     setp.lt.u32 %p0, %r34, %r2;
    add.u32 %r34, %r16, 33; setp.lt.u32 %p1, %r34, %r2;
    @%p0 st.global.f32 [%rd_t0 +  0], %f16;
    @%p0 st.global.f32 [%rd_t0 + 32], %f18;
    add.u64 %rd_t2, %rd_t0, %rd_t1;
    @%p1 st.global.f32 [%rd_t2 +  0], %f17;
    @%p1 st.global.f32 [%rd_t2 + 32], %f19;
    add.u64 %rd_t0, %rd_t0, %rd_xstr;
    add.u32 %r34, %r16, 40;     setp.lt.u32 %p0, %r34, %r2;
    add.u32 %r34, %r16, 41; setp.lt.u32 %p1, %r34, %r2;
    @%p0 st.global.f32 [%rd_t0 +  0], %f20;
    @%p0 st.global.f32 [%rd_t0 + 32], %f22;
    add.u64 %rd_t2, %rd_t0, %rd_t1;
    @%p1 st.global.f32 [%rd_t2 +  0], %f21;
    @%p1 st.global.f32 [%rd_t2 + 32], %f23;
    add.u64 %rd_t0, %rd_t0, %rd_xstr;
    add.u32 %r34, %r16, 48;     setp.lt.u32 %p0, %r34, %r2;
    add.u32 %r34, %r16, 49; setp.lt.u32 %p1, %r34, %r2;
    @%p0 st.global.f32 [%rd_t0 +  0], %f24;
    @%p0 st.global.f32 [%rd_t0 + 32], %f26;
    add.u64 %rd_t2, %rd_t0, %rd_t1;
    @%p1 st.global.f32 [%rd_t2 +  0], %f25;
    @%p1 st.global.f32 [%rd_t2 + 32], %f27;
    add.u64 %rd_t0, %rd_t0, %rd_xstr;
    add.u32 %r34, %r16, 56;     setp.lt.u32 %p0, %r34, %r2;
    add.u32 %r34, %r16, 57; setp.lt.u32 %p1, %r34, %r2;
    @%p0 st.global.f32 [%rd_t0 +  0], %f28;
    @%p0 st.global.f32 [%rd_t0 + 32], %f30;
    add.u64 %rd_t2, %rd_t0, %rd_t1;
    @%p1 st.global.f32 [%rd_t2 +  0], %f29;
    @%p1 st.global.f32 [%rd_t2 + 32], %f31;
M64_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 21. ptq1_0_mma_pack16_n128_f32: 128-token prefill PACK16 Tensor Core MMA
//     with 16-bit SWAR 2-byte ALU ternary unpack (zero sm_lut, zero bank conflicts),
//     1-barrier-per-64-token-chunk double-buffered cp.async.cg activation staging
//     (2 x 64 tokens in 16,896 B smem, 126 regs, 0 spills -> 4 CTAs/SM on sm_120),
//     and overlapped cvt/mul/fma epilogue (bit-exact with n32).
//     Grid: (ceil(batch / 128), ceil(rows / 64), sk), Block: (128, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry ptq1_0_mma_pack16_n128_f32(
    .param .u64 p_w, .param .u64 p_xq8, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_k, .param .u32 p_batch
)
{
    .shared .align 16 .u8  sm_x[16384];
    .shared .align 16 .f32 sm_dx[128];
    .reg .u64 %rd_wgl, %rd_wgg, %rd_gx, %rd_gdx, %rd_xstr, %rd_t0, %rd_t1, %rd_t2;
    .reg .u32 %r<38>;
    .reg .u32 %r_sx_st, %r_sdx_st, %r_sx_rd, %r_sdx_rd;
    .reg .u32 %r_szm, %r_szdx;
    .reg .u32 %ra<16>;
    .reg .u32 %rb<4>;
    .reg .u32 %rq<5>;
    .reg .f32 %f<64>;
    .reg .s32 %rs<16>;
    .reg .b16 %h<2>;
    .reg .f32 %fdw0, %fdw1, %fdx0, %fdx1, %fs<4>, %fc<4>;
    .reg .pred %p<10>, %p_dx;

    ld.param.u32 %r0, [p_rows]; ld.param.u32 %r1, [p_k]; ld.param.u32 %r2, [p_batch];
    mov.u32 %r3, %tid.x; shr.u32 %r4, %r3, 5; and.b32 %r5, %r3, 31;
    shr.u32 %r6, %r5, 2; and.b32 %r7, %r5, 3;
    mov.u32 %r8, %ctaid.y; shl.b32 %r8, %r8, 2; add.u32 %r8, %r8, %r4;
    shl.b32 %r9, %r8, 4; setp.lt.u32 %p5, %r9, %r0;
    mov.u32 %r10, %ctaid.x; shl.b32 %r10, %r10, 7;
    setp.ge.u32 %p0, %r10, %r2; @%p0 bra M128_EXIT;
    shr.u32 %r11, %r1, 7; mov.u32 %r17, %nctaid.z; mov.u32 %r19, %ctaid.z;
    add.u32 %r12, %r11, %r17; sub.u32 %r12, %r12, 1; div.u32 %r12, %r12, %r17;
    mul.lo.u32 %r18, %r19, %r12; add.u32 %r25, %r18, %r12; min.u32 %r11, %r25, %r11;
    setp.ge.u32 %p6, %r18, %r11;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000; mov.f32 %f9, 0f00000000; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000; mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000; mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000;
    mov.f32 %f20, 0f00000000; mov.f32 %f21, 0f00000000; mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000;
    mov.f32 %f24, 0f00000000; mov.f32 %f25, 0f00000000; mov.f32 %f26, 0f00000000; mov.f32 %f27, 0f00000000;
    mov.f32 %f28, 0f00000000; mov.f32 %f29, 0f00000000; mov.f32 %f30, 0f00000000; mov.f32 %f31, 0f00000000;
    mov.f32 %f32, 0f00000000; mov.f32 %f33, 0f00000000; mov.f32 %f34, 0f00000000; mov.f32 %f35, 0f00000000;
    mov.f32 %f36, 0f00000000; mov.f32 %f37, 0f00000000; mov.f32 %f38, 0f00000000; mov.f32 %f39, 0f00000000;
    mov.f32 %f40, 0f00000000; mov.f32 %f41, 0f00000000; mov.f32 %f42, 0f00000000; mov.f32 %f43, 0f00000000;
    mov.f32 %f44, 0f00000000; mov.f32 %f45, 0f00000000; mov.f32 %f46, 0f00000000; mov.f32 %f47, 0f00000000;
    mov.f32 %f48, 0f00000000; mov.f32 %f49, 0f00000000; mov.f32 %f50, 0f00000000; mov.f32 %f51, 0f00000000;
    mov.f32 %f52, 0f00000000; mov.f32 %f53, 0f00000000; mov.f32 %f54, 0f00000000; mov.f32 %f55, 0f00000000;
    mov.f32 %f56, 0f00000000; mov.f32 %f57, 0f00000000; mov.f32 %f58, 0f00000000; mov.f32 %f59, 0f00000000;
    mov.f32 %f60, 0f00000000; mov.f32 %f61, 0f00000000; mov.f32 %f62, 0f00000000; mov.f32 %f63, 0f00000000;
    @%p6 bra M128_STORE;
    sub.u32 %r36, %r11, %r18;
    shr.u32 %r25, %r0, 4; sub.u32 %r25, %r25, 1; min.u32 %r26, %r8, %r25;
    shr.u32 %r25, %r1, 7; mad.lo.u32 %r12, %r26, %r25, %r18;
    mul.wide.u32 %rd_t0, %r12, 448; mul.wide.u32 %rd_t1, %r5, 4; mul.wide.u32 %rd_t2, %r6, 4;
    ld.param.u64 %rd_wgl, [p_w]; add.u64 %rd_wgg, %rd_wgl, %rd_t0;
    add.u64 %rd_wgl, %rd_wgg, %rd_t1; add.u64 %rd_wgg, %rd_wgg, %rd_t2;
    and.b32 %r14, %r7, 1; setp.eq.u32 %p1, %r14, 0; selp.u32 %r35, 0x5410, 0x7610, %p1;
    setp.lt.u32 %p2, %r7, 2;
    add.u32 %r27, %r2, 7; shr.u32 %r27, %r27, 3;
    mul.wide.u32 %rd_xstr, %r27, 1152;
    cvt.u64.u32 %rd_t0, %r18; mul.lo.u64 %rd_t0, %rd_t0, %rd_xstr;
    shr.u32 %r28, %r10, 3; mul.wide.u32 %rd_t1, %r28, 1152; add.u64 %rd_t1, %rd_t1, %rd_t0;
    ld.param.u64 %rd_t2, [p_xq8]; add.u64 %rd_t1, %rd_t2, %rd_t1;
    shr.u32 %r29, %r3, 6; and.b32 %r30, %r3, 63;
    mul.lo.u32 %r31, %r29, 1152; shl.b32 %r32, %r30, 4; add.u32 %r31, %r31, %r32;
    cvt.u64.u32 %rd_gx, %r31; add.u64 %rd_gx, %rd_t1, %rd_gx;
    mov.u32 %r_sx_st, sm_x; shl.b32 %r31, %r3, 4; add.u32 %r_sx_st, %r_sx_st, %r31;
    add.u32 %r33, %r28, %r29; sub.u32 %r34, %r27, %r33;
    setp.gt.u32 %p0, %r27, %r33; selp.u32 %r_szm, %r34, 0, %p0;
    add.u32 %r34, %r28, 16; setp.le.u32 %p8, %r34, %r27;
    setp.lt.u32 %p_dx, %r3, 16;
    shr.u32 %r29, %r3, 1; and.b32 %r30, %r3, 1;
    add.u32 %r33, %r28, %r29; sub.u32 %r34, %r27, %r33;
    setp.gt.u32 %p0, %r27, %r33; selp.u32 %r_szdx, %r34, 0, %p0;
    mul.lo.u32 %r31, %r29, 1152; shl.b32 %r32, %r30, 4; add.u32 %r31, %r31, %r32; add.u32 %r31, %r31, 1024;
    cvt.u64.u32 %rd_gdx, %r31; add.u64 %rd_gdx, %rd_t1, %rd_gdx;
    mov.u32 %r_sdx_st, sm_dx; shl.b32 %r31, %r3, 4; add.u32 %r_sdx_st, %r_sdx_st, %r31;
    mov.u32 %r_sx_rd, sm_x; shl.b32 %r31, %r5, 3; add.u32 %r_sx_rd, %r_sx_rd, %r31;
    mov.u32 %r_sdx_rd, sm_dx; shl.b32 %r31, %r7, 3; add.u32 %r_sdx_rd, %r_sdx_rd, %r31;
    @!%p8 bra M128_CPP_PRO;
    cp.async.cg.shared.global [%r_sx_st + 0], [%rd_gx + 0], 16;
    cp.async.cg.shared.global [%r_sx_st + 2048], [%rd_gx + 2304], 16;
    cp.async.cg.shared.global [%r_sx_st + 4096], [%rd_gx + 4608], 16;
    cp.async.cg.shared.global [%r_sx_st + 6144], [%rd_gx + 6912], 16;
    @%p_dx cp.async.cg.shared.global [%r_sdx_st + 0], [%rd_gdx + 0], 16;
    bra M128_CPD_PRO;
M128_CPP_PRO:
    setp.gt.u32 %p0, %r_szm, 0; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 0], [%rd_gx + 0], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 2; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 2048], [%rd_gx + 2304], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 4; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 4096], [%rd_gx + 4608], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 6; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 6144], [%rd_gx + 6912], 16, %r31;
    setp.gt.u32 %p0, %r_szdx, 0; selp.u32 %r31, 16, 0, %p0;
    @%p_dx cp.async.cg.shared.global [%r_sdx_st + 0], [%rd_gdx + 0], 16, %r31;
M128_CPD_PRO:
    cp.async.commit_group;
    ld.global.nc.u32 %rq0, [%rd_wgl +   0];
    ld.global.nc.u32 %rq1, [%rd_wgl + 128];
    ld.global.nc.u32 %rq2, [%rd_wgl + 256];
    ld.global.nc.u32 %rq3, [%rd_wgg + 384];
    ld.global.nc.u32 %rq4, [%rd_wgg + 416];
    cp.async.wait_group 0; bar.sync 0;

M128_LOOP:
    sub.u32 %r36, %r36, 1; setp.ne.u32 %p7, %r36, 0;
    @!%p8 bra M128_CPP_C1;
    cp.async.cg.shared.global [%r_sx_st + 8192], [%rd_gx + 9216], 16;
    cp.async.cg.shared.global [%r_sx_st + 10240], [%rd_gx + 11520], 16;
    cp.async.cg.shared.global [%r_sx_st + 12288], [%rd_gx + 13824], 16;
    cp.async.cg.shared.global [%r_sx_st + 14336], [%rd_gx + 16128], 16;
    @%p_dx cp.async.cg.shared.global [%r_sdx_st + 256], [%rd_gdx + 9216], 16;
    bra M128_CPD_C1;
M128_CPP_C1:
    setp.gt.u32 %p0, %r_szm, 8; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 8192], [%rd_gx + 9216], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 10; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 10240], [%rd_gx + 11520], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 12; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 12288], [%rd_gx + 13824], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 14; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 14336], [%rd_gx + 16128], 16, %r31;
    setp.gt.u32 %p0, %r_szdx, 8; selp.u32 %r31, 16, 0, %p0;
    @%p_dx cp.async.cg.shared.global [%r_sdx_st + 256], [%rd_gdx + 9216], 16, %r31;
M128_CPD_C1:
    cp.async.commit_group;
    add.u64 %rd_gx, %rd_gx, %rd_xstr;
    add.u64 %rd_gdx, %rd_gdx, %rd_xstr;
    mov.u32 %r20, %rq0; mov.u32 %r21, %rq1; mov.u32 %r22, %rq2; mov.u32 %r23, %rq3; mov.u32 %r24, %rq4;
    add.u64 %rd_wgl, %rd_wgl, 448; add.u64 %rd_wgg, %rd_wgg, 448;
    @%p7 ld.global.nc.u32 %rq0, [%rd_wgl +   0];
    @%p7 ld.global.nc.u32 %rq1, [%rd_wgl + 128];
    @%p7 ld.global.nc.u32 %rq2, [%rd_wgl + 256];
    @%p7 ld.global.nc.u32 %rq3, [%rd_wgg + 384];
    @%p7 ld.global.nc.u32 %rq4, [%rd_wgg + 416];
    and.b32 %r34, %r20, 0x00ff00ff;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %ra0, %r17, %r16, 0x5410;
    prmt.b32 %ra2, %r17, %r16, 0x7632;
    mul.lo.u32 %r15, %r14, 3;
    prmt.b32 %r26, %r15, %r15, 0x0031;
    shr.u32 %r34, %r20, 8; and.b32 %r34, %r34, 0x00ff00ff;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %ra1, %r17, %r16, 0x5410;
    prmt.b32 %ra3, %r17, %r16, 0x7632;
    mul.lo.u32 %r15, %r14, 3;
    prmt.b32 %r27, %r15, %r15, 0x0031;
    and.b32 %r34, %r21, 0x00ff00ff;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %ra4, %r17, %r16, 0x5410;
    prmt.b32 %ra6, %r17, %r16, 0x7632;
    mul.lo.u32 %r15, %r14, 3;
    prmt.b32 %r28, %r15, %r15, 0x0031;
    shr.u32 %r34, %r21, 8; and.b32 %r34, %r34, 0x00ff00ff;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %ra5, %r17, %r16, 0x5410;
    prmt.b32 %ra7, %r17, %r16, 0x7632;
    mul.lo.u32 %r15, %r14, 3;
    prmt.b32 %r29, %r15, %r15, 0x0031;
    and.b32 %r34, %r22, 0x00ff00ff;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %ra8, %r17, %r16, 0x5410;
    prmt.b32 %ra10, %r17, %r16, 0x7632;
    mul.lo.u32 %r15, %r14, 3;
    prmt.b32 %r30, %r15, %r15, 0x0031;
    shr.u32 %r34, %r22, 8; and.b32 %r34, %r34, 0x00ff00ff;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %ra9, %r17, %r16, 0x5410;
    prmt.b32 %ra11, %r17, %r16, 0x7632;
    mul.lo.u32 %r15, %r14, 3;
    prmt.b32 %r31, %r15, %r15, 0x0031;
    shr.u32 %r32, %r23, 16; selp.u32 %r33, %r23, %r32, %p2;
    prmt.b32 %r34, %r33, 0, 0x4140;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %r32, %r17, %r16, 0x5410;
    prmt.b32 %r33, %r17, %r16, 0x7632;
    prmt.b32 %ra12, %r26, %r28, 0x5410;
    prmt.b32 %ra13, %r27, %r29, 0x5410;
    prmt.b32 %ra14, %r30, %r32, %r35;
    prmt.b32 %ra15, %r31, %r33, %r35;
    add.u32 %ra0, %ra0, 0x7f7f7f7f; xor.b32 %ra0, %ra0, 0x80808080;
    add.u32 %ra1, %ra1, 0x7f7f7f7f; xor.b32 %ra1, %ra1, 0x80808080;
    add.u32 %ra2, %ra2, 0x7f7f7f7f; xor.b32 %ra2, %ra2, 0x80808080;
    add.u32 %ra3, %ra3, 0x7f7f7f7f; xor.b32 %ra3, %ra3, 0x80808080;
    add.u32 %ra4, %ra4, 0x7f7f7f7f; xor.b32 %ra4, %ra4, 0x80808080;
    add.u32 %ra5, %ra5, 0x7f7f7f7f; xor.b32 %ra5, %ra5, 0x80808080;
    add.u32 %ra6, %ra6, 0x7f7f7f7f; xor.b32 %ra6, %ra6, 0x80808080;
    add.u32 %ra7, %ra7, 0x7f7f7f7f; xor.b32 %ra7, %ra7, 0x80808080;
    add.u32 %ra8, %ra8, 0x7f7f7f7f; xor.b32 %ra8, %ra8, 0x80808080;
    add.u32 %ra9, %ra9, 0x7f7f7f7f; xor.b32 %ra9, %ra9, 0x80808080;
    add.u32 %ra10, %ra10, 0x7f7f7f7f; xor.b32 %ra10, %ra10, 0x80808080;
    add.u32 %ra11, %ra11, 0x7f7f7f7f; xor.b32 %ra11, %ra11, 0x80808080;
    add.u32 %ra12, %ra12, 0x7f7f7f7f; xor.b32 %ra12, %ra12, 0x80808080;
    add.u32 %ra13, %ra13, 0x7f7f7f7f; xor.b32 %ra13, %ra13, 0x80808080;
    add.u32 %ra14, %ra14, 0x7f7f7f7f; xor.b32 %ra14, %ra14, 0x80808080;
    add.u32 %ra15, %ra15, 0x7f7f7f7f; xor.b32 %ra15, %ra15, 0x80808080;
    mov.b32 {%h0, %h1}, %r24; cvt.f32.f16 %fdw0, %h0; cvt.f32.f16 %fdw1, %h1;
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    mov.s32 %rs4, 0; mov.s32 %rs5, 0; mov.s32 %rs6, 0; mov.s32 %rs7, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 0];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 1024];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 256];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 1280];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 512];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 1536];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 768];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 1792];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mov.s32 %rs8, 0; mov.s32 %rs9, 0; mov.s32 %rs10, 0; mov.s32 %rs11, 0;
    mov.s32 %rs12, 0; mov.s32 %rs13, 0; mov.s32 %rs14, 0; mov.s32 %rs15, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 2048];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 3072];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 0];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs0; fma.rn.f32 %f0, %fc0, %fs0, %f0;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs1; fma.rn.f32 %f1, %fc1, %fs1, %f1;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 2304];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 3328];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs2; fma.rn.f32 %f2, %fc2, %fs2, %f2;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs3; fma.rn.f32 %f3, %fc3, %fs3, %f3;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 2560];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 3584];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 32];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs4; fma.rn.f32 %f4, %fc0, %fs0, %f4;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs5; fma.rn.f32 %f5, %fc1, %fs1, %f5;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 2816];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 3840];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs6; fma.rn.f32 %f6, %fc2, %fs2, %f6;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs7; fma.rn.f32 %f7, %fc3, %fs3, %f7;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    mov.s32 %rs4, 0; mov.s32 %rs5, 0; mov.s32 %rs6, 0; mov.s32 %rs7, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 4096];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 5120];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 64];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs8; fma.rn.f32 %f8, %fc0, %fs0, %f8;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs9; fma.rn.f32 %f9, %fc1, %fs1, %f9;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 4352];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 5376];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs10; fma.rn.f32 %f10, %fc2, %fs2, %f10;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs11; fma.rn.f32 %f11, %fc3, %fs3, %f11;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 4608];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 5632];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 96];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs12; fma.rn.f32 %f12, %fc0, %fs0, %f12;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs13; fma.rn.f32 %f13, %fc1, %fs1, %f13;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 4864];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 5888];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs14; fma.rn.f32 %f14, %fc2, %fs2, %f14;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs15; fma.rn.f32 %f15, %fc3, %fs3, %f15;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mov.s32 %rs8, 0; mov.s32 %rs9, 0; mov.s32 %rs10, 0; mov.s32 %rs11, 0;
    mov.s32 %rs12, 0; mov.s32 %rs13, 0; mov.s32 %rs14, 0; mov.s32 %rs15, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 6144];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 7168];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 128];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs0; fma.rn.f32 %f16, %fc0, %fs0, %f16;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs1; fma.rn.f32 %f17, %fc1, %fs1, %f17;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 6400];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 7424];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs2; fma.rn.f32 %f18, %fc2, %fs2, %f18;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs3; fma.rn.f32 %f19, %fc3, %fs3, %f19;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 6656];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 7680];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 160];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs4; fma.rn.f32 %f20, %fc0, %fs0, %f20;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs5; fma.rn.f32 %f21, %fc1, %fs1, %f21;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 6912];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 7936];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs6; fma.rn.f32 %f22, %fc2, %fs2, %f22;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs7; fma.rn.f32 %f23, %fc3, %fs3, %f23;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 192];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs8; fma.rn.f32 %f24, %fc0, %fs0, %f24;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs9; fma.rn.f32 %f25, %fc1, %fs1, %f25;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs10; fma.rn.f32 %f26, %fc2, %fs2, %f26;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs11; fma.rn.f32 %f27, %fc3, %fs3, %f27;
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 224];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs12; fma.rn.f32 %f28, %fc0, %fs0, %f28;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs13; fma.rn.f32 %f29, %fc1, %fs1, %f29;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs14; fma.rn.f32 %f30, %fc2, %fs2, %f30;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs15; fma.rn.f32 %f31, %fc3, %fs3, %f31;
    cp.async.wait_group 0; bar.sync 0;
    @!%p7 bra M128_NO_NEXT;
    @!%p8 bra M128_CPP_N0;
    cp.async.cg.shared.global [%r_sx_st + 0], [%rd_gx + 0], 16;
    cp.async.cg.shared.global [%r_sx_st + 2048], [%rd_gx + 2304], 16;
    cp.async.cg.shared.global [%r_sx_st + 4096], [%rd_gx + 4608], 16;
    cp.async.cg.shared.global [%r_sx_st + 6144], [%rd_gx + 6912], 16;
    @%p_dx cp.async.cg.shared.global [%r_sdx_st + 0], [%rd_gdx + 0], 16;
    bra M128_CPD_N0;
M128_CPP_N0:
    setp.gt.u32 %p0, %r_szm, 0; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 0], [%rd_gx + 0], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 2; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 2048], [%rd_gx + 2304], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 4; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 4096], [%rd_gx + 4608], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 6; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 6144], [%rd_gx + 6912], 16, %r31;
    setp.gt.u32 %p0, %r_szdx, 0; selp.u32 %r31, 16, 0, %p0;
    @%p_dx cp.async.cg.shared.global [%r_sdx_st + 0], [%rd_gdx + 0], 16, %r31;
M128_CPD_N0:
    cp.async.commit_group;
M128_NO_NEXT:
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    mov.s32 %rs4, 0; mov.s32 %rs5, 0; mov.s32 %rs6, 0; mov.s32 %rs7, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 8192];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 9216];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 8448];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 9472];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 8704];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 9728];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 8960];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 9984];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mov.s32 %rs8, 0; mov.s32 %rs9, 0; mov.s32 %rs10, 0; mov.s32 %rs11, 0;
    mov.s32 %rs12, 0; mov.s32 %rs13, 0; mov.s32 %rs14, 0; mov.s32 %rs15, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 10240];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 11264];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 256];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs0; fma.rn.f32 %f32, %fc0, %fs0, %f32;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs1; fma.rn.f32 %f33, %fc1, %fs1, %f33;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 10496];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 11520];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs2; fma.rn.f32 %f34, %fc2, %fs2, %f34;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs3; fma.rn.f32 %f35, %fc3, %fs3, %f35;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 10752];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 11776];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 288];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs4; fma.rn.f32 %f36, %fc0, %fs0, %f36;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs5; fma.rn.f32 %f37, %fc1, %fs1, %f37;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 11008];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 12032];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs6; fma.rn.f32 %f38, %fc2, %fs2, %f38;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs7; fma.rn.f32 %f39, %fc3, %fs3, %f39;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    mov.s32 %rs4, 0; mov.s32 %rs5, 0; mov.s32 %rs6, 0; mov.s32 %rs7, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 12288];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 13312];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 320];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs8; fma.rn.f32 %f40, %fc0, %fs0, %f40;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs9; fma.rn.f32 %f41, %fc1, %fs1, %f41;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 12544];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 13568];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs10; fma.rn.f32 %f42, %fc2, %fs2, %f42;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs11; fma.rn.f32 %f43, %fc3, %fs3, %f43;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 12800];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 13824];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 352];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs12; fma.rn.f32 %f44, %fc0, %fs0, %f44;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs13; fma.rn.f32 %f45, %fc1, %fs1, %f45;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 13056];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 14080];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs14; fma.rn.f32 %f46, %fc2, %fs2, %f46;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs15; fma.rn.f32 %f47, %fc3, %fs3, %f47;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mov.s32 %rs8, 0; mov.s32 %rs9, 0; mov.s32 %rs10, 0; mov.s32 %rs11, 0;
    mov.s32 %rs12, 0; mov.s32 %rs13, 0; mov.s32 %rs14, 0; mov.s32 %rs15, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 14336];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 15360];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 384];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs0; fma.rn.f32 %f48, %fc0, %fs0, %f48;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs1; fma.rn.f32 %f49, %fc1, %fs1, %f49;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 14592];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 15616];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs2; fma.rn.f32 %f50, %fc2, %fs2, %f50;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs3; fma.rn.f32 %f51, %fc3, %fs3, %f51;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 14848];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 15872];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 416];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs4; fma.rn.f32 %f52, %fc0, %fs0, %f52;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs5; fma.rn.f32 %f53, %fc1, %fs1, %f53;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 15104];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 16128];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs6; fma.rn.f32 %f54, %fc2, %fs2, %f54;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs7; fma.rn.f32 %f55, %fc3, %fs3, %f55;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 448];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs8; fma.rn.f32 %f56, %fc0, %fs0, %f56;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs9; fma.rn.f32 %f57, %fc1, %fs1, %f57;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs10; fma.rn.f32 %f58, %fc2, %fs2, %f58;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs11; fma.rn.f32 %f59, %fc3, %fs3, %f59;
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 480];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs12; fma.rn.f32 %f60, %fc0, %fs0, %f60;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs13; fma.rn.f32 %f61, %fc1, %fs1, %f61;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs14; fma.rn.f32 %f62, %fc2, %fs2, %f62;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs15; fma.rn.f32 %f63, %fc3, %fs3, %f63;
    @!%p7 bra M128_STORE;
    cp.async.wait_group 0; bar.sync 0;
    bra M128_LOOP;
M128_STORE:
    @!%p5 bra M128_EXIT;
    add.u32 %r14, %r9, %r6; add.u32 %r15, %r14, 8; shl.b32 %r16, %r7, 1;
    mul.lo.u32 %r20, %r2, %r0; mul.lo.u32 %r20, %r19, %r20;
    ld.param.u64 %rd_t2, [p_y]; mul.wide.u32 %rd_t0, %r20, 4; add.u64 %rd_t2, %rd_t2, %rd_t0;
    setp.lt.u32 %p1, %r14, %r0; setp.lt.u32 %p2, %r15, %r0;
    add.u32 %r21, %r10, 0; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f0; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f2;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f1; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f3;
    add.u32 %r21, %r10, 8; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f4; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f6;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f5; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f7;
    add.u32 %r21, %r10, 16; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f8; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f10;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f9; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f11;
    add.u32 %r21, %r10, 24; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f12; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f14;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f13; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f15;
    add.u32 %r21, %r10, 32; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f16; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f18;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f17; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f19;
    add.u32 %r21, %r10, 40; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f20; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f22;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f21; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f23;
    add.u32 %r21, %r10, 48; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f24; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f26;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f25; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f27;
    add.u32 %r21, %r10, 56; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f28; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f30;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f29; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f31;
    add.u32 %r21, %r10, 64; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f32; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f34;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f33; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f35;
    add.u32 %r21, %r10, 72; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f36; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f38;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f37; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f39;
    add.u32 %r21, %r10, 80; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f40; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f42;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f41; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f43;
    add.u32 %r21, %r10, 88; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f44; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f46;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f45; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f47;
    add.u32 %r21, %r10, 96; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f48; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f50;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f49; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f51;
    add.u32 %r21, %r10, 104; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f52; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f54;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f53; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f55;
    add.u32 %r21, %r10, 112; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f56; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f58;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f57; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f59;
    add.u32 %r21, %r10, 120; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f60; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f62;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f61; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f63;
M128_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 22. fwht_1024_swiglu_quant_ptq1_f32(gate, up, signs, out_q8, k, batch)
//     Fuses SwiGLU (silu(gate) * up) + normalized Sylvester FWHT_1024 (Forward)
//     + warp-level Q8_PTQ lane-packed quantization in ONE shared-memory barrier.
//     Bit-for-bit identical to bonsai_swiglu_f32 + fwht_1024_quant_ptq1_f32(0).
//     Grid: (k / 1024, ceil(batch / 8), 1), Block: (256, 1, 1) (8 warps = 8 PTQ1_0 blocks/CTA).
// -----------------------------------------------------------------------------
.visible .entry fwht_1024_swiglu_quant_ptq1_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_signs,
    .param .u64 p_q8,
    .param .u32 p_k,
    .param .u32 p_batch
)
    .maxntid 256, 1, 1
{
    // sm_x[2][1024] f32 = 8192 B (ping-pong for 1 bar.sync/tok)
    // sm_q[1024] u8     = 1024 B (warp-private 128 B quantized staging)
    // sm_out[8][1152]   = 9216 B (warp-private 1152 B tile -> coalesced STG.128 flush!)
    .shared .align 16 .b8 sm_x[8192];
    .shared .align 16 .u8 sm_q[1024];
    .shared .align 16 .b8 sm_out[9216];
    .reg .u64 %rd<12>;
    .reg .u32 %r<44>;
    .reg .s32 %rs<4>;
    .reg .f32 %f<28>, %fs<4>, %fw<32>;
    .reg .pred %p<12>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_signs];
    ld.param.u64 %rd3, [p_q8];
    ld.param.u32 %r0,  [p_k];
    ld.param.u32 %r1,  [p_batch];

    mov.u32 %r2, %ctaid.x;       // chunk 0..(k/1024 - 1)
    mov.u32 %r3, %ctaid.y;       // tile  0..(ceil(batch/8) - 1)
    mov.u32 %r4, %tid.x;         // 0..255
    shl.b32 %r5, %r3, 3;         // tok0 = tile * 8
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra T8_EXIT;

    shr.u32 %r6, %r4, 5;         // warp (0..7)
    and.b32 %r7, %r4, 31;        // lane (0..31)
    shl.b32 %r8, %r2, 3; add.u32 %r8, %r8, %r6; // blk_global = chunk*8 + warp

    // Load 4 contiguous signs ONCE (reused across all 8 tokens in this tile!)
    shl.b32 %r9, %r8, 7;         // blk_global * 128
    shl.b32 %r10, %r7, 2;        // lane * 4
    add.u32 %r9, %r9, %r10;      // elem_base = blk_global * 128 + lane * 4
    mul.wide.u32 %rd4, %r9, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.nc.v4.f32 {%fs0, %fs1, %fs2, %fs3}, [%rd5];

    // Base pointers for tok0: gate + (tok0*k + elem_base)*4, stride = k * 4
    mad.lo.u32 %r11, %r5, %r0, %r9;
    mul.wide.u32 %rd4, %r11, 4;
    add.u64 %rd6, %rd0, %rd4;    // gate_ptr
    add.u64 %rd7, %rd1, %rd4;    // up_ptr
    mul.wide.u32 %rd8, %r0, 4;   // row_stride_bytes = k * 4

    // Precompute warp butterfly predicates (lane bits 0..4 -> h=4,8,16,32,64)
    and.b32 %r12, %r7, 1;  setp.ne.u32 %p1, %r12, 0;
    and.b32 %r12, %r7, 2;  setp.ne.u32 %p2, %r12, 0;
    and.b32 %r12, %r7, 4;  setp.ne.u32 %p3, %r12, 0;
    and.b32 %r12, %r7, 8;  setp.ne.u32 %p4, %r12, 0;
    and.b32 %r12, %r7, 16; setp.ne.u32 %p5, %r12, 0;
    // Warp-uniform predicates for h=128,256,512
    and.b32 %r12, %r6, 1;  setp.ne.u32 %p6, %r12, 0;
    and.b32 %r12, %r6, 2;  setp.ne.u32 %p7, %r12, 0;
    and.b32 %r12, %r6, 4;  setp.ne.u32 %p8, %r12, 0;

    // Precompute 32-bit shared memory addresses
    mov.u32 %r13, sm_x;
    shl.b32 %r14, %r6, 9;        // warp * 512 B
    shl.b32 %r15, %r7, 4;        // lane * 16 B
    add.u32 %r16, %r14, %r15;    // st_off = warp*512 + lane*16
    mov.u32 %r17, sm_q;
    shl.b32 %r18, %r6, 7;        // warp * 128 B
    add.u32 %r19, %r17, %r18;    // sm_q_warp_base
    add.u32 %r20, %r19, %r10;    // sm_q_lane_st = sm_q + warp*128 + lane*4
    mov.u32 %r21, sm_out;
    mul.lo.u32 %r22, %r6, 1152;
    add.u32 %r21, %r21, %r22;    // sm_out_warp_base (1152 B for this warp's tile)

    // Precompute the 4 role gather offsets inside sm_q[warp*128 .. +127] (EXACT same as base!)
    setp.lt.u32 %p9,  %r7, 16;
    setp.lt.u32 %p10, %r7, 24;
    setp.lt.u32 %p11, %r7, 28;
    sub.u32 %r24, %r7, 28;
    add.u32 %r25, %r24, 112;
    add.u32 %r26, %r24, 116;
    and.b32 %r27, %r24, 1; shl.b32 %r27, %r27, 2; shr.u32 %r28, %r24, 1;
    add.u32 %r27, %r27, %r28; add.u32 %r27, %r27, 120;
    add.u32 %r28, %r27, 2;
    @!%p11 bra T8_ROLE_DONE;
    add.u32 %r25, %r7, 40; add.u32 %r26, %r25, 4; add.u32 %r27, %r25, 8; add.u32 %r28, %r25, 12;
    @!%p10 bra T8_ROLE_DONE;
    add.u32 %r25, %r7, 64; add.u32 %r26, %r25, 8; add.u32 %r27, %r25, 16; add.u32 %r28, %r25, 24;
    @!%p9 bra T8_ROLE_DONE;
    mov.u32 %r25, %r7; add.u32 %r26, %r7, 16; add.u32 %r27, %r7, 32; add.u32 %r28, %r7, 48;
T8_ROLE_DONE:
    add.u32 %r25, %r25, %r19;
    add.u32 %r26, %r26, %r19;
    add.u32 %r27, %r27, %r19;
    add.u32 %r28, %r28, %r19;

    // Precompute lane's base offset inside sm_out_warp_base for g=0:
    // (lane>>3)*256 + (lane&3)*8 + ((lane>>2)&1)*4; stride per g is +32 B.
    shr.u32 %r29, %r7, 3; shl.b32 %r29, %r29, 8;
    and.b32 %r30, %r7, 3; shl.b32 %r30, %r30, 3;
    shr.u32 %r31, %r7, 2; and.b32 %r31, %r31, 1; shl.b32 %r31, %r31, 2;
    add.u32 %r29, %r29, %r30; add.u32 %r29, %r29, %r31;
    add.u32 %r29, %r29, %r21;    // sm_out_lane_g0

    // Zero sm_out[warp] so partial tail tiles (< 8 toks) have clean zeros?
    // Wait: base leaves out-of-range g slots untouched if tok >= batch. We'll guard flush by n_toks.
    sub.u32 %r32, %r1, %r5; min.u32 %r32, %r32, 8; // n_toks in 1..8
    mov.u32 %r33, 0;             // g = 0..n_toks-1
    mov.u32 %r34, 0;             // ping-pong stage offset (0 or 4096)

T8_LOOP:
    setp.ge.u32 %p0, %r33, %r32;
    @%p0 bra T8_FLUSH;

    // 1. 2x coalesced 128-bit loads (gate + up), reuse signs in %fs0..3.
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    add.u64 %rd6, %rd6, %rd8;
    add.u64 %rd7, %rd7, %rd8;

    // SwiGLU * signs (exact same IEEE ops as base!)
    neg.f32 %f8, %f0; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f9, %f8; add.f32 %f9, %f9, 0f3F800000; div.rn.f32 %f10, %f0, %f9; mul.f32 %f0, %f10, %f4; mul.f32 %f0, %f0, %fs0;
    neg.f32 %f8, %f1; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f9, %f8; add.f32 %f9, %f9, 0f3F800000; div.rn.f32 %f10, %f1, %f9; mul.f32 %f1, %f10, %f5; mul.f32 %f1, %f1, %fs1;
    neg.f32 %f8, %f2; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f9, %f8; add.f32 %f9, %f9, 0f3F800000; div.rn.f32 %f10, %f2, %f9; mul.f32 %f2, %f10, %f6; mul.f32 %f2, %f2, %fs2;
    neg.f32 %f8, %f3; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f9, %f8; add.f32 %f9, %f9, 0f3F800000; div.rn.f32 %f10, %f3, %f9; mul.f32 %f3, %f10, %f7; mul.f32 %f3, %f3, %fs3;

    // Stages h = 1, 2 in registers (EXACT same IEEE add/sub order!)
    add.f32 %f8, %f0, %f1; sub.f32 %f9,  %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; sub.f32 %f2, %f8, %f10;
    add.f32 %f1, %f9, %f11; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f8, %f0, 1, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f1, 1, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f2, 1, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f3, 1, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f0, 2, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p2;
    shfl.sync.bfly.b32 %f8, %f1, 2, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p2;
    shfl.sync.bfly.b32 %f8, %f2, 2, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p2;
    shfl.sync.bfly.b32 %f8, %f3, 2, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p2;
    shfl.sync.bfly.b32 %f8, %f0, 4, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p3;
    shfl.sync.bfly.b32 %f8, %f1, 4, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p3;
    shfl.sync.bfly.b32 %f8, %f2, 4, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p3;
    shfl.sync.bfly.b32 %f8, %f3, 4, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p3;
    shfl.sync.bfly.b32 %f8, %f0, 8, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p4;
    shfl.sync.bfly.b32 %f8, %f1, 8, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p4;
    shfl.sync.bfly.b32 %f8, %f2, 8, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p4;
    shfl.sync.bfly.b32 %f8, %f3, 8, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p4;
    shfl.sync.bfly.b32 %f8, %f0, 16, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p5;
    shfl.sync.bfly.b32 %f8, %f1, 16, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p5;
    shfl.sync.bfly.b32 %f8, %f2, 16, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p5;
    shfl.sync.bfly.b32 %f8, %f3, 16, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p5;

    // Store 4 contiguous floats to ping-pong sm_x via ONE 128-bit STS.128.
    add.u32 %r35, %r13, %r34;
    add.u32 %r36, %r35, %r16;
    st.shared.v4.f32 [%r36], {%f0, %f1, %f2, %f3};
    bar.sync 0;

    // Stages h = 128, 256, 512 via 8x 128-bit LDS.128 (0 bank conflicts, 4x fewer SMEM ops!)
    add.u32 %r36, %r35, %r15;    // sm_x + stage + lane*16
    ld.shared.v4.f32 {%fw0,  %fw1,  %fw2,  %fw3},  [%r36 +    0];
    ld.shared.v4.f32 {%fw4,  %fw5,  %fw6,  %fw7},  [%r36 +  512];
    ld.shared.v4.f32 {%fw8,  %fw9,  %fw10, %fw11}, [%r36 + 1024];
    ld.shared.v4.f32 {%fw12, %fw13, %fw14, %fw15}, [%r36 + 1536];
    ld.shared.v4.f32 {%fw16, %fw17, %fw18, %fw19}, [%r36 + 2048];
    ld.shared.v4.f32 {%fw20, %fw21, %fw22, %fw23}, [%r36 + 2560];
    ld.shared.v4.f32 {%fw24, %fw25, %fw26, %fw27}, [%r36 + 3072];
    ld.shared.v4.f32 {%fw28, %fw29, %fw30, %fw31}, [%r36 + 3584];

    @!%p6 add.f32 %f8,  %fw0,  %fw4;  @%p6 sub.f32 %f8,  %fw0,  %fw4;
    @!%p6 add.f32 %f9,  %fw8,  %fw12; @%p6 sub.f32 %f9,  %fw8,  %fw12;
    @!%p6 add.f32 %f10, %fw16, %fw20; @%p6 sub.f32 %f10, %fw16, %fw20;
    @!%p6 add.f32 %f11, %fw24, %fw28; @%p6 sub.f32 %f11, %fw24, %fw28;
    @!%p7 add.f32 %f12, %f8,  %f9;  @%p7 sub.f32 %f12, %f8,  %f9;
    @!%p7 add.f32 %f13, %f10, %f11; @%p7 sub.f32 %f13, %f10, %f11;
    @!%p8 add.f32 %f0, %f12, %f13; @%p8 sub.f32 %f0, %f12, %f13;
    @!%p6 add.f32 %f8,  %fw1,  %fw5;  @%p6 sub.f32 %f8,  %fw1,  %fw5;
    @!%p6 add.f32 %f9,  %fw9,  %fw13; @%p6 sub.f32 %f9,  %fw9,  %fw13;
    @!%p6 add.f32 %f10, %fw17, %fw21; @%p6 sub.f32 %f10, %fw17, %fw21;
    @!%p6 add.f32 %f11, %fw25, %fw29; @%p6 sub.f32 %f11, %fw25, %fw29;
    @!%p7 add.f32 %f12, %f8,  %f9;  @%p7 sub.f32 %f12, %f8,  %f9;
    @!%p7 add.f32 %f13, %f10, %f11; @%p7 sub.f32 %f13, %f10, %f11;
    @!%p8 add.f32 %f1, %f12, %f13; @%p8 sub.f32 %f1, %f12, %f13;
    @!%p6 add.f32 %f8,  %fw2,  %fw6;  @%p6 sub.f32 %f8,  %fw2,  %fw6;
    @!%p6 add.f32 %f9,  %fw10,  %fw14; @%p6 sub.f32 %f9,  %fw10,  %fw14;
    @!%p6 add.f32 %f10, %fw18, %fw22; @%p6 sub.f32 %f10, %fw18, %fw22;
    @!%p6 add.f32 %f11, %fw26, %fw30; @%p6 sub.f32 %f11, %fw26, %fw30;
    @!%p7 add.f32 %f12, %f8,  %f9;  @%p7 sub.f32 %f12, %f8,  %f9;
    @!%p7 add.f32 %f13, %f10, %f11; @%p7 sub.f32 %f13, %f10, %f11;
    @!%p8 add.f32 %f2, %f12, %f13; @%p8 sub.f32 %f2, %f12, %f13;
    @!%p6 add.f32 %f8,  %fw3,  %fw7;  @%p6 sub.f32 %f8,  %fw3,  %fw7;
    @!%p6 add.f32 %f9,  %fw11,  %fw15; @%p6 sub.f32 %f9,  %fw11,  %fw15;
    @!%p6 add.f32 %f10, %fw19, %fw23; @%p6 sub.f32 %f10, %fw19, %fw23;
    @!%p6 add.f32 %f11, %fw27, %fw31; @%p6 sub.f32 %f11, %fw27, %fw31;
    @!%p7 add.f32 %f12, %f8,  %f9;  @%p7 sub.f32 %f12, %f8,  %f9;
    @!%p7 add.f32 %f13, %f10, %f11; @%p7 sub.f32 %f13, %f10, %f11;
    @!%p8 add.f32 %f3, %f12, %f13; @%p8 sub.f32 %f3, %f12, %f13;

    // Scale by 1/32 and quantize.
    mov.f32 %f14, 0f3D000000;
    mul.f32 %f0, %f0, %f14; mul.f32 %f1, %f1, %f14; mul.f32 %f2, %f2, %f14; mul.f32 %f3, %f3, %f14;
    abs.f32 %f4, %f0;
    abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;
    abs.f32 %f5, %f2; max.f32 %f4, %f4, %f5;
    abs.f32 %f5, %f3; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; max.f32 %f4, %f4, %f5;

    mov.f32 %f6, 0f42FE0000;
    div.rn.f32 %f7, %f4, %f6;    // dx
    setp.gt.f32 %p0, %f4, 0f00000000;
    mov.f32 %f8, 0f00000000;
    @%p0 div.rn.f32 %f8, %f6, %f4;

    mul.f32 %f9, %f0, %f8; cvt.rni.s32.f32 %rs0, %f9; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127;
    mul.f32 %f9, %f1, %f8; cvt.rni.s32.f32 %rs1, %f9; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127;
    mul.f32 %f9, %f2, %f8; cvt.rni.s32.f32 %rs2, %f9; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127;
    mul.f32 %f9, %f3, %f8; cvt.rni.s32.f32 %rs3, %f9; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127;
    // Pack 4 contiguous s8 -> 1 u32, ONE st.shared.u32 into sm_q[warp*128 + lane*4].
    and.b32 %r37, %rs0, 255;
    and.b32 %r38, %rs1, 255; shl.b32 %r38, %r38, 8;  or.b32 %r37, %r37, %r38;
    and.b32 %r38, %rs2, 255; shl.b32 %r38, %r38, 16; or.b32 %r37, %r37, %r38;
    and.b32 %r38, %rs3, 255; shl.b32 %r38, %r38, 24; or.b32 %r37, %r37, %r38;
    st.shared.u32 [%r20], %r37;
    bar.warp.sync 0xffffffff;

    // Gather this lane's 4 role bytes -> pack -> store into sm_out_warp[g]
    ld.shared.u8 %r37, [%r25];
    ld.shared.u8 %r38, [%r26]; shl.b32 %r38, %r38, 8;  or.b32 %r37, %r37, %r38;
    ld.shared.u8 %r39, [%r27]; shl.b32 %r39, %r39, 16; or.b32 %r37, %r37, %r39;
    ld.shared.u8 %r40, [%r28]; shl.b32 %r40, %r40, 24; or.b32 %r37, %r37, %r40;
    shl.b32 %r41, %r33, 5;       // g * 32 B
    add.u32 %r41, %r29, %r41;
    st.shared.u32 [%r41], %r37;
    setp.eq.u32 %p0, %r7, 0;
    shl.b32 %r42, %r33, 2; add.u32 %r42, %r21, %r42;
    @%p0 st.shared.f32 [%r42 + 1024], %f7;
    bar.warp.sync 0xffffffff;

    xor.b32 %r34, %r34, 4096;    // toggle ping-pong stage
    add.u32 %r33, %r33, 1;
    bra T8_LOOP;

T8_FLUSH:
    // Coalesced full-cache-line flush of this warp's 1152 B tile to global out_q8.
    add.u32 %r35, %r1, 7; shr.u32 %r35, %r35, 3; // ntiles = ceil(batch / 8)
    mad.lo.u32 %r36, %r8, %r35, %r3;
    mul.wide.u32 %rd9, %r36, 1152;
    add.u64 %rd9, %rd3, %rd9;    // tile_global_ptr (1152 B)

    setp.eq.u32 %p0, %r32, 8;
    @!%p0 bra T8_FLUSH_PARTIAL;
    // Fast path (full 8-token tile): 2x coalesced 128-bit STG.128 (v4.u32) + 8-lane dx flush.
    shl.b32 %r37, %r7, 4;        // lane * 16 B
    add.u32 %r38, %r21, %r37;
    cvt.u64.u32 %rd10, %r37; add.u64 %rd10, %rd9, %rd10;
    ld.shared.v4.u32 {%r39, %r40, %r41, %r42}, [%r38 +   0];
    st.global.v4.u32 [%rd10 +   0], {%r39, %r40, %r41, %r42};
    ld.shared.v4.u32 {%r39, %r40, %r41, %r42}, [%r38 + 512];
    st.global.v4.u32 [%rd10 + 512], {%r39, %r40, %r41, %r42};
    setp.lt.u32 %p0, %r7, 8;
    @!%p0 bra T8_EXIT;
    shl.b32 %r37, %r7, 2; add.u32 %r38, %r21, %r37;
    cvt.u64.u32 %rd10, %r37; add.u64 %rd10, %rd9, %rd10;
    ld.shared.f32 %f0, [%r38 + 1024];
    st.global.f32 [%rd10 + 1024], %f0;
    bra T8_EXIT;

T8_FLUSH_PARTIAL:
    // Partial tail tile (n_toks < 8): write only valid g < n_toks slots (matches base!)
    // Lane l handles g = l >> 2 (0..7) and word = l & 3 (0..3) across the 4 chunks (+0,+256,+512,+768).
    shr.u32 %r37, %r7, 2;        // g (0..7)
    setp.ge.u32 %p0, %r37, %r32;
    @%p0 bra T8_EXIT;
    shl.b32 %r38, %r7, 3;        // (g*4 + w)*8 = g*32 + w*8 (u64 coalesced!)
    add.u32 %r39, %r21, %r38;
    cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd9, %rd10;
    ld.shared.v2.u32 {%r40, %r41}, [%r39 +   0]; st.global.v2.u32 [%rd10 +   0], {%r40, %r41};
    ld.shared.v2.u32 {%r40, %r41}, [%r39 + 256]; st.global.v2.u32 [%rd10 + 256], {%r40, %r41};
    ld.shared.v2.u32 {%r40, %r41}, [%r39 + 512]; st.global.v2.u32 [%rd10 + 512], {%r40, %r41};
    ld.shared.v2.u32 {%r40, %r41}, [%r39 + 768]; st.global.v2.u32 [%rd10 + 768], {%r40, %r41};
    and.b32 %r42, %r7, 3; setp.eq.u32 %p0, %r42, 0;
    @!%p0 bra T8_EXIT;
    shl.b32 %r38, %r37, 2; add.u32 %r39, %r21, %r38;
    cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd9, %rd10;
    ld.shared.f32 %f0, [%r39 + 1024];
    st.global.f32 [%rd10 + 1024], %f0;

T8_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 23. bonsai_splitk_add_rmsnorm_f32(y, part, w, out, dim, eps, batch, sk)
//     Bit-for-bit identical to `bonsai_splitk_reduce_f32(part -> tmp, batch*dim, sk)`
//     followed by `bonsai_add_rmsnorm_f32(y, tmp, w, out, dim, eps, batch)`.
//     Eliminates intermediate `proj_out` DRAM round-trips and 128 split-K reduce
//     launches across wide prefill batches (40 regs, 0 spills, 6 CTAs/SM on sm_120).
//     Grid: (batch, 1, 1), Block: (256, 1, 1); requires dim % 4 == 0.
// -----------------------------------------------------------------------------
.visible .entry bonsai_splitk_add_rmsnorm_f32(
    .param .u64 p_y,
    .param .u64 p_part,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_eps,
    .param .u32 p_batch,
    .param .u32 p_sk
) {
    .shared .align 16 .f32 s_red[8];
    .reg .u64 %rd<22>;
    .reg .u32 %r<14>;
    .reg .f32 %f<36>;
    .reg .pred %p<4>;

    ld.param.u64 %rd0, [p_y];
    ld.param.u64 %rd1, [p_part];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_dim];
    ld.param.f32 %f0, [p_eps];
    ld.param.u32 %r9, [p_batch];
    ld.param.u32 %r10, [p_sk];

    mov.u32 %r1, %ctaid.x;      // row
    mov.u32 %r2, %tid.x;        // 0..255
    mul.lo.u32 %r3, %r1, %r0;
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd0, %rd4;   // y_row
    add.u64 %rd6, %rd1, %rd4;   // part_row (slice 0)
    add.u64 %rd7, %rd3, %rd4;   // out_row
    mul.wide.u32 %rd14, %r9, %r0;
    shl.b64 %rd14, %rd14, 2;    // slice stride bytes = batch * dim * 4
    shl.b64 %rd15, %rd14, 1;    // 2 * stride
    add.u64 %rd16, %rd15, %rd14;// 3 * stride
    shl.b64 %rd17, %rd14, 2;    // 4 * stride

    shr.u32 %r4, %r0, 2;        // dim4 = dim / 4
    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r2;
SRA_SUM:
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra SRA_RED;
    mul.wide.u32 %rd8, %r5, 16;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd9];
    add.u64 %rd10, %rd6, %rd8;
    mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000; mov.f32 %f8, 0f00000000; mov.f32 %f9, 0f00000000;
    mov.u32 %r11, 0;
SRA_U4:
    add.u32 %r12, %r11, 4;
    setp.gt.u32 %p1, %r12, %r10;
    @%p1 bra SRA_U1;
    add.u64 %rd18, %rd10, %rd14;
    add.u64 %rd19, %rd10, %rd15;
    add.u64 %rd20, %rd10, %rd16;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd10];
    ld.global.nc.v4.f32 {%f24, %f25, %f26, %f27}, [%rd18];
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd19];
    ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd20];
    add.f32 %f6, %f6, %f20; add.f32 %f7, %f7, %f21; add.f32 %f8, %f8, %f22; add.f32 %f9, %f9, %f23;
    add.f32 %f6, %f6, %f24; add.f32 %f7, %f7, %f25; add.f32 %f8, %f8, %f26; add.f32 %f9, %f9, %f27;
    add.f32 %f6, %f6, %f28; add.f32 %f7, %f7, %f29; add.f32 %f8, %f8, %f30; add.f32 %f9, %f9, %f31;
    add.f32 %f6, %f6, %f32; add.f32 %f7, %f7, %f33; add.f32 %f8, %f8, %f34; add.f32 %f9, %f9, %f35;
    add.u64 %rd10, %rd10, %rd17;
    mov.u32 %r11, %r12;
    bra SRA_U4;
SRA_U1:
    setp.ge.u32 %p1, %r11, %r10;
    @%p1 bra SRA_ADD;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd10];
    add.f32 %f6, %f6, %f20; add.f32 %f7, %f7, %f21; add.f32 %f8, %f8, %f22; add.f32 %f9, %f9, %f23;
    add.u64 %rd10, %rd10, %rd14;
    add.u32 %r11, %r11, 1;
    bra SRA_U1;
SRA_ADD:
    add.f32 %f2, %f2, %f6;
    add.f32 %f3, %f3, %f7;
    add.f32 %f4, %f4, %f8;
    add.f32 %f5, %f5, %f9;
    st.global.v4.f32 [%rd9], {%f2, %f3, %f4, %f5};
    fma.rn.f32 %f1, %f2, %f2, %f1;
    fma.rn.f32 %f1, %f3, %f3, %f1;
    fma.rn.f32 %f1, %f4, %f4, %f1;
    fma.rn.f32 %f1, %f5, %f5, %f1;
    add.u32 %r5, %r5, 256;
    bra SRA_SUM;
SRA_RED:
    shfl.sync.bfly.b32 %f10, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    and.b32 %r6, %r2, 31;
    shr.u32 %r7, %r2, 5;
    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra SRA_S1;
    mov.u64 %rd11, s_red;
    mul.wide.u32 %rd12, %r7, 4; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;
SRA_S1:
    bar.sync 0;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra SRA_S2;
    mov.u64 %rd11, s_red;
    ld.shared.f32 %f11, [%rd11 +  0];
    ld.shared.f32 %f12, [%rd11 +  4]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 +  8]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 12]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 16]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 20]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 24]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 28]; add.f32 %f11, %f11, %f12;
    cvt.rn.f32.u32 %f13, %r0;
    div.rn.f32 %f11, %f11, %f13;
    add.f32 %f11, %f11, %f0;
    sqrt.rn.f32 %f11, %f11;
    div.rn.f32 %f11, 0f3F800000, %f11;
    st.shared.f32 [%rd11], %f11;
SRA_S2:
    bar.sync 0;
    ld.shared.f32 %f14, [s_red];
    mov.u32 %r5, %r2;
SRA_OUT:
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra SRA_EXIT;
    mul.wide.u32 %rd8, %r5, 16;
    add.u64 %rd9,  %rd5, %rd8; ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd9];
    add.u64 %rd10, %rd2, %rd8; ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd10];
    mul.f32 %f2, %f2, %f14; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f14; mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f4, %f14; mul.f32 %f4, %f4, %f8;
    mul.f32 %f5, %f5, %f14; mul.f32 %f5, %f5, %f9;
    add.u64 %rd13, %rd7, %rd8;
    st.global.v4.f32 [%rd13], {%f2, %f3, %f4, %f5};
    add.u32 %r5, %r5, 256;
    bra SRA_OUT;
SRA_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 24. bonsai_splitk_add_rmsnorm_5120_f32(y, part, w, out, dim, eps, batch, sk)
//     Register-kept 5-turn specialization of `bonsai_splitk_add_rmsnorm_f32` for
//     `dim == 5120 && batch <= 64`: keeps all 20 sums per thread in registers across
//     the norm (52 regs, 0 spills, 2-slice-unrolled `ld.global.nc.v4.f32`), keeping
//     the general `bonsai_splitk_add_rmsnorm_f32` at 40 regs / 6 CTAs/SM for wide
//     batches. Bit-for-bit identical to `bonsai_splitk_reduce_f32` + `bonsai_add_rmsnorm_f32`.
//     Grid: (batch, 1, 1), Block: (256, 1, 1); requires dim == 5120.
// -----------------------------------------------------------------------------
.visible .entry bonsai_splitk_add_rmsnorm_5120_f32(
    .param .u64 p_y,
    .param .u64 p_part,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_eps,
    .param .u32 p_batch,
    .param .u32 p_sk
) {
    .shared .align 16 .f32 s_red[8];
    .reg .u64 %rd<18>;
    .reg .u32 %r<14>;
    .reg .f32 %f<80>;
    .reg .pred %p<5>;

    ld.param.u64 %rd0, [p_y];
    ld.param.u64 %rd1, [p_part];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_dim];
    ld.param.f32 %f0, [p_eps];
    ld.param.u32 %r9, [p_batch];
    ld.param.u32 %r10, [p_sk];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mul.lo.u32 %r3, %r1, %r0;
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    mul.wide.u32 %rd14, %r9, %r0;
    shl.b64 %rd14, %rd14, 2;
    shl.b64 %rd15, %rd14, 1;

    mov.f32 %f1, 0f00000000;
    mul.wide.u32 %rd8, %r2, 16;
    add.u64 %rd9,  %rd5, %rd8;
    add.u64 %rd10, %rd6, %rd8;

    mov.f32 %f20, 0f00000000; mov.f32 %f21, 0f00000000; mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000;
    mov.f32 %f24, 0f00000000; mov.f32 %f25, 0f00000000; mov.f32 %f26, 0f00000000; mov.f32 %f27, 0f00000000;
    mov.f32 %f28, 0f00000000; mov.f32 %f29, 0f00000000; mov.f32 %f30, 0f00000000; mov.f32 %f31, 0f00000000;
    mov.f32 %f32, 0f00000000; mov.f32 %f33, 0f00000000; mov.f32 %f34, 0f00000000; mov.f32 %f35, 0f00000000;
    mov.f32 %f36, 0f00000000; mov.f32 %f37, 0f00000000; mov.f32 %f38, 0f00000000; mov.f32 %f39, 0f00000000;
    mov.u32 %r11, 0;
SR2_U2:
    add.u32 %r12, %r11, 2;
    setp.gt.u32 %p0, %r12, %r10;
    @%p0 bra SR2_U1;
    add.u64 %rd16, %rd10, %rd14;
    ld.global.nc.v4.f32 {%f40, %f41, %f42, %f43}, [%rd10+0];
    ld.global.nc.v4.f32 {%f44, %f45, %f46, %f47}, [%rd10+4096];
    ld.global.nc.v4.f32 {%f48, %f49, %f50, %f51}, [%rd10+8192];
    ld.global.nc.v4.f32 {%f52, %f53, %f54, %f55}, [%rd10+12288];
    ld.global.nc.v4.f32 {%f56, %f57, %f58, %f59}, [%rd10+16384];
    ld.global.nc.v4.f32 {%f60, %f61, %f62, %f63}, [%rd16+0];
    ld.global.nc.v4.f32 {%f64, %f65, %f66, %f67}, [%rd16+4096];
    ld.global.nc.v4.f32 {%f68, %f69, %f70, %f71}, [%rd16+8192];
    ld.global.nc.v4.f32 {%f72, %f73, %f74, %f75}, [%rd16+12288];
    ld.global.nc.v4.f32 {%f76, %f77, %f78, %f79}, [%rd16+16384];
    add.f32 %f20, %f20, %f40; add.f32 %f21, %f21, %f41; add.f32 %f22, %f22, %f42; add.f32 %f23, %f23, %f43;
    add.f32 %f24, %f24, %f44; add.f32 %f25, %f25, %f45; add.f32 %f26, %f26, %f46; add.f32 %f27, %f27, %f47;
    add.f32 %f28, %f28, %f48; add.f32 %f29, %f29, %f49; add.f32 %f30, %f30, %f50; add.f32 %f31, %f31, %f51;
    add.f32 %f32, %f32, %f52; add.f32 %f33, %f33, %f53; add.f32 %f34, %f34, %f54; add.f32 %f35, %f35, %f55;
    add.f32 %f36, %f36, %f56; add.f32 %f37, %f37, %f57; add.f32 %f38, %f38, %f58; add.f32 %f39, %f39, %f59;
    add.f32 %f20, %f20, %f60; add.f32 %f21, %f21, %f61; add.f32 %f22, %f22, %f62; add.f32 %f23, %f23, %f63;
    add.f32 %f24, %f24, %f64; add.f32 %f25, %f25, %f65; add.f32 %f26, %f26, %f66; add.f32 %f27, %f27, %f67;
    add.f32 %f28, %f28, %f68; add.f32 %f29, %f29, %f69; add.f32 %f30, %f30, %f70; add.f32 %f31, %f31, %f71;
    add.f32 %f32, %f32, %f72; add.f32 %f33, %f33, %f73; add.f32 %f34, %f34, %f74; add.f32 %f35, %f35, %f75;
    add.f32 %f36, %f36, %f76; add.f32 %f37, %f37, %f77; add.f32 %f38, %f38, %f78; add.f32 %f39, %f39, %f79;
    add.u64 %rd10, %rd10, %rd15;
    mov.u32 %r11, %r12;
    bra SR2_U2;
SR2_U1:
    setp.ge.u32 %p0, %r11, %r10;
    @%p0 bra SR2_Y;
    ld.global.nc.v4.f32 {%f40, %f41, %f42, %f43}, [%rd10+0];
    ld.global.nc.v4.f32 {%f44, %f45, %f46, %f47}, [%rd10+4096];
    ld.global.nc.v4.f32 {%f48, %f49, %f50, %f51}, [%rd10+8192];
    ld.global.nc.v4.f32 {%f52, %f53, %f54, %f55}, [%rd10+12288];
    ld.global.nc.v4.f32 {%f56, %f57, %f58, %f59}, [%rd10+16384];
    add.f32 %f20, %f20, %f40; add.f32 %f21, %f21, %f41; add.f32 %f22, %f22, %f42; add.f32 %f23, %f23, %f43;
    add.f32 %f24, %f24, %f44; add.f32 %f25, %f25, %f45; add.f32 %f26, %f26, %f46; add.f32 %f27, %f27, %f47;
    add.f32 %f28, %f28, %f48; add.f32 %f29, %f29, %f49; add.f32 %f30, %f30, %f50; add.f32 %f31, %f31, %f51;
    add.f32 %f32, %f32, %f52; add.f32 %f33, %f33, %f53; add.f32 %f34, %f34, %f54; add.f32 %f35, %f35, %f55;
    add.f32 %f36, %f36, %f56; add.f32 %f37, %f37, %f57; add.f32 %f38, %f38, %f58; add.f32 %f39, %f39, %f59;
SR2_Y:
    ld.global.v4.f32 {%f40, %f41, %f42, %f43}, [%rd9+0];
    ld.global.v4.f32 {%f44, %f45, %f46, %f47}, [%rd9+4096];
    ld.global.v4.f32 {%f48, %f49, %f50, %f51}, [%rd9+8192];
    ld.global.v4.f32 {%f52, %f53, %f54, %f55}, [%rd9+12288];
    ld.global.v4.f32 {%f56, %f57, %f58, %f59}, [%rd9+16384];
    add.f32 %f20, %f40, %f20; add.f32 %f21, %f41, %f21; add.f32 %f22, %f42, %f22; add.f32 %f23, %f43, %f23;
    st.global.v4.f32 [%rd9+0], {%f20, %f21, %f22, %f23};
    fma.rn.f32 %f1, %f20, %f20, %f1; fma.rn.f32 %f1, %f21, %f21, %f1; fma.rn.f32 %f1, %f22, %f22, %f1; fma.rn.f32 %f1, %f23, %f23, %f1;
    add.f32 %f24, %f44, %f24; add.f32 %f25, %f45, %f25; add.f32 %f26, %f46, %f26; add.f32 %f27, %f47, %f27;
    st.global.v4.f32 [%rd9+4096], {%f24, %f25, %f26, %f27};
    fma.rn.f32 %f1, %f24, %f24, %f1; fma.rn.f32 %f1, %f25, %f25, %f1; fma.rn.f32 %f1, %f26, %f26, %f1; fma.rn.f32 %f1, %f27, %f27, %f1;
    add.f32 %f28, %f48, %f28; add.f32 %f29, %f49, %f29; add.f32 %f30, %f50, %f30; add.f32 %f31, %f51, %f31;
    st.global.v4.f32 [%rd9+8192], {%f28, %f29, %f30, %f31};
    fma.rn.f32 %f1, %f28, %f28, %f1; fma.rn.f32 %f1, %f29, %f29, %f1; fma.rn.f32 %f1, %f30, %f30, %f1; fma.rn.f32 %f1, %f31, %f31, %f1;
    add.f32 %f32, %f52, %f32; add.f32 %f33, %f53, %f33; add.f32 %f34, %f54, %f34; add.f32 %f35, %f55, %f35;
    st.global.v4.f32 [%rd9+12288], {%f32, %f33, %f34, %f35};
    fma.rn.f32 %f1, %f32, %f32, %f1; fma.rn.f32 %f1, %f33, %f33, %f1; fma.rn.f32 %f1, %f34, %f34, %f1; fma.rn.f32 %f1, %f35, %f35, %f1;
    add.f32 %f36, %f56, %f36; add.f32 %f37, %f57, %f37; add.f32 %f38, %f58, %f38; add.f32 %f39, %f59, %f39;
    st.global.v4.f32 [%rd9+16384], {%f36, %f37, %f38, %f39};
    fma.rn.f32 %f1, %f36, %f36, %f1; fma.rn.f32 %f1, %f37, %f37, %f1; fma.rn.f32 %f1, %f38, %f38, %f1; fma.rn.f32 %f1, %f39, %f39, %f1;

    shfl.sync.bfly.b32 %f10, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    and.b32 %r6, %r2, 31;
    shr.u32 %r7, %r2, 5;
    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra SR2_S1;
    mov.u64 %rd11, s_red;
    mul.wide.u32 %rd12, %r7, 4; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;
SR2_S1:
    bar.sync 0;
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra SR2_S2;
    mov.u64 %rd11, s_red;
    ld.shared.f32 %f11, [%rd11 +  0];
    ld.shared.f32 %f12, [%rd11 +  4]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 +  8]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 12]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 16]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 20]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 24]; add.f32 %f11, %f11, %f12;
    ld.shared.f32 %f12, [%rd11 + 28]; add.f32 %f11, %f11, %f12;
    cvt.rn.f32.u32 %f13, %r0;
    div.rn.f32 %f11, %f11, %f13;
    add.f32 %f11, %f11, %f0;
    sqrt.rn.f32 %f11, %f11;
    div.rn.f32 %f11, 0f3F800000, %f11;
    st.shared.f32 [%rd11], %f11;
SR2_S2:
    bar.sync 0;
    ld.shared.f32 %f14, [s_red];
    add.u64 %rd10, %rd2, %rd8;
    add.u64 %rd13, %rd7, %rd8;
    ld.global.nc.v4.f32 {%f40, %f41, %f42, %f43}, [%rd10+0];
    ld.global.nc.v4.f32 {%f44, %f45, %f46, %f47}, [%rd10+4096];
    ld.global.nc.v4.f32 {%f48, %f49, %f50, %f51}, [%rd10+8192];
    ld.global.nc.v4.f32 {%f52, %f53, %f54, %f55}, [%rd10+12288];
    ld.global.nc.v4.f32 {%f56, %f57, %f58, %f59}, [%rd10+16384];
    mul.f32 %f20, %f20, %f14; mul.f32 %f20, %f20, %f40;
    mul.f32 %f21, %f21, %f14; mul.f32 %f21, %f21, %f41;
    mul.f32 %f22, %f22, %f14; mul.f32 %f22, %f22, %f42;
    mul.f32 %f23, %f23, %f14; mul.f32 %f23, %f23, %f43;
    st.global.v4.f32 [%rd13+0], {%f20, %f21, %f22, %f23};
    mul.f32 %f24, %f24, %f14; mul.f32 %f24, %f24, %f44;
    mul.f32 %f25, %f25, %f14; mul.f32 %f25, %f25, %f45;
    mul.f32 %f26, %f26, %f14; mul.f32 %f26, %f26, %f46;
    mul.f32 %f27, %f27, %f14; mul.f32 %f27, %f27, %f47;
    st.global.v4.f32 [%rd13+4096], {%f24, %f25, %f26, %f27};
    mul.f32 %f28, %f28, %f14; mul.f32 %f28, %f28, %f48;
    mul.f32 %f29, %f29, %f14; mul.f32 %f29, %f29, %f49;
    mul.f32 %f30, %f30, %f14; mul.f32 %f30, %f30, %f50;
    mul.f32 %f31, %f31, %f14; mul.f32 %f31, %f31, %f51;
    st.global.v4.f32 [%rd13+8192], {%f28, %f29, %f30, %f31};
    mul.f32 %f32, %f32, %f14; mul.f32 %f32, %f32, %f52;
    mul.f32 %f33, %f33, %f14; mul.f32 %f33, %f33, %f53;
    mul.f32 %f34, %f34, %f14; mul.f32 %f34, %f34, %f54;
    mul.f32 %f35, %f35, %f14; mul.f32 %f35, %f35, %f55;
    st.global.v4.f32 [%rd13+12288], {%f32, %f33, %f34, %f35};
    mul.f32 %f36, %f36, %f14; mul.f32 %f36, %f36, %f56;
    mul.f32 %f37, %f37, %f14; mul.f32 %f37, %f37, %f57;
    mul.f32 %f38, %f38, %f14; mul.f32 %f38, %f38, %f58;
    mul.f32 %f39, %f39, %f14; mul.f32 %f39, %f39, %f59;
    st.global.v4.f32 [%rd13+16384], {%f36, %f37, %f38, %f39};
    ret;
}


// -----------------------------------------------------------------------------
// 25. fwht_1024_gdn_norm_gate_quant_ptq1_f32(y, z, norm_w, signs, out_q8, nv, eps, batch)
//     Fuses GDN per-head RMSNorm(y)*w*silu(z) + ForwardGdnPerm + FWHT_1024 +
//     Q8_PTQ in ONE barrier (38 regs, 0 spills, 5120 B smem, 6 CTAs/SM).
//     Bit-for-bit identical to bonsai_gdn_norm_gate_batch_f32 + fwht_1024_quant_ptq1(2).
//     Grid: (nv / 8, batch, 1), Block: (256, 1, 1); requires nv == 48 (head_dim == 128).
// -----------------------------------------------------------------------------
.visible .entry fwht_1024_gdn_norm_gate_quant_ptq1_f32(
    .param .u64 p_y,
    .param .u64 p_z,
    .param .u64 p_w,
    .param .u64 p_signs,
    .param .u64 p_q8,
    .param .u32 p_nv,
    .param .f32 p_eps,
    .param .u32 p_batch,
    .param .u32 p_z_sk
) {
    .shared .align 16 .f32 smem[1024];
    .shared .align 16 .u8  sm_q[1024];
    .reg .u64 %rd<20>;
    .reg .u32 %r<36>;
    .reg .s32 %rs<8>;
    .reg .f32 %f<36>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_y];
    ld.param.u64 %rd10, [p_z];
    ld.param.u64 %rd11, [p_w];
    ld.param.u64 %rd1, [p_signs];
    ld.param.u64 %rd2, [p_q8];
    ld.param.u32 %r2, [p_nv];
    ld.param.f32 %f26, [p_eps];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r34, [p_z_sk];
    shl.b32 %r0, %r2, 7;        // k = nv * 128 (= 6144)

    mov.u32 %r3, %ctaid.x;      // chunk in 0..(k/1024)
    mov.u32 %r4, %ctaid.y;      // tok in 0..batch
    mov.u32 %r5, %tid.x;        // 0..255
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra FGQV4_EXIT;

    shr.u32 %r8, %r5, 5;        // warp (0..7)
    and.b32 %r9, %r5, 31;       // lane (0..31)
    shl.b32 %r12, %r3, 3;
    add.u32 %r12, %r12, %r8;    // blk_global = chunk * 8 + warp

    // ForwardGdnPerm: hv = (blk % 3) * 16 + blk / 3
    mul.lo.u32 %r14, %r12, 43;
    shr.u32 %r14, %r14, 7;
    mul.lo.u32 %r15, %r14, 3;
    sub.u32 %r15, %r12, %r15;
    shl.b32 %r15, %r15, 4;
    add.u32 %r11, %r15, %r14;   // hv in 0..47

    mad.lo.u32 %r6, %r4, %r2, %r11; // tok * nv + hv
    shl.b32 %r6, %r6, 7;
    add.u32 %r6, %r6, %r9;          // + lane
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd12, %rd10, %rd3;     // z_ptr
    add.u64 %rd3, %rd0, %rd3;       // y_ptr

    mul.wide.u32 %rd13, %r9, 4;
    add.u64 %rd13, %rd11, %rd13;    // w_ptr[lane]

    shl.b32 %r7, %r12, 7;
    add.u32 %r7, %r7, %r9;
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd4, %rd1, %rd4;       // signs_ptr

    // Load y, z, w, signs together
    ld.global.f32 %f0, [%rd3 +   0];
    ld.global.f32 %f1, [%rd3 + 128];
    ld.global.f32 %f2, [%rd3 + 256];
    ld.global.f32 %f3, [%rd3 + 384];
    mul.lo.u32 %r35, %r1, %r0; mul.wide.u32 %rd16, %r35, 4; // z_slice_stride = batch * nv*128 * 4
    ld.global.nc.f32 %f16, [%rd12 +   0];
    ld.global.nc.f32 %f17, [%rd12 + 128];
    ld.global.nc.f32 %f18, [%rd12 + 256];
    ld.global.nc.f32 %f19, [%rd12 + 384];
    setp.le.u32 %p1, %r34, 1; @%p1 bra FGQSK_ZDONE;
    mov.u32 %r35, 1;
FGQSK_ZLOOP:
    add.u64 %rd12, %rd12, %rd16;
    ld.global.nc.f32 %f30, [%rd12 +   0];
    ld.global.nc.f32 %f31, [%rd12 + 128];
    ld.global.nc.f32 %f32, [%rd12 + 256];
    ld.global.nc.f32 %f33, [%rd12 + 384];
    add.f32 %f16, %f16, %f30; add.f32 %f17, %f17, %f31; add.f32 %f18, %f18, %f32; add.f32 %f19, %f19, %f33;
    add.u32 %r35, %r35, 1; setp.lt.u32 %p1, %r35, %r34; @%p1 bra FGQSK_ZLOOP;
    add.f32 %f16, %f16, 0f00000000; add.f32 %f17, %f17, 0f00000000; add.f32 %f18, %f18, 0f00000000; add.f32 %f19, %f19, 0f00000000;
FGQSK_ZDONE:
    ld.global.nc.f32 %f20, [%rd13 +   0];
    ld.global.nc.f32 %f21, [%rd13 + 128];
    ld.global.nc.f32 %f22, [%rd13 + 256];
    ld.global.nc.f32 %f23, [%rd13 + 384];
    ld.global.nc.f32 %f12, [%rd4 +   0];
    ld.global.nc.f32 %f13, [%rd4 + 128];
    ld.global.nc.f32 %f14, [%rd4 + 256];
    ld.global.nc.f32 %f15, [%rd4 + 384];

    // Exact bonsai_gdn_norm_gate_batch_f32 RMSNorm (head_dim == 128)
    mul.f32 %f27, %f0, %f0;
    fma.rn.f32 %f27, %f1, %f1, %f27;
    fma.rn.f32 %f27, %f2, %f2, %f27;
    fma.rn.f32 %f27, %f3, %f3, %f27;
    shfl.sync.bfly.b32 %f28, %f27, 16, 31, 0xffffffff; add.f32 %f27, %f27, %f28;
    shfl.sync.bfly.b32 %f28, %f27,  8, 31, 0xffffffff; add.f32 %f27, %f27, %f28;
    shfl.sync.bfly.b32 %f28, %f27,  4, 31, 0xffffffff; add.f32 %f27, %f27, %f28;
    shfl.sync.bfly.b32 %f28, %f27,  2, 31, 0xffffffff; add.f32 %f27, %f27, %f28;
    shfl.sync.bfly.b32 %f28, %f27,  1, 31, 0xffffffff; add.f32 %f27, %f27, %f28;
    mov.f32 %f29, 0f43000000;       // 128.0f
    rcp.rn.f32 %f29, %f29;
    fma.rn.f32 %f27, %f27, %f29, %f26;
    sqrt.rn.f32 %f27, %f27;
    rcp.rn.f32 %f27, %f27;          // inv_rms

    // Exact SiLU(z) * (y * inv_rms * w) * signs
    neg.f32 %f28, %f16; mul.f32 %f28, %f28, 0f3FB8AA3B; max.f32 %f28, %f28, 0fC2FE0000; min.f32 %f28, %f28, 0f42FE0000;
    ex2.approx.f32 %f29, %f28; add.f32 %f29, %f29, 0f3F800000; rcp.rn.f32 %f29, %f29; mul.f32 %f29, %f16, %f29;
    mul.f32 %f0, %f0, %f27; mul.f32 %f0, %f0, %f20; mul.f32 %f0, %f0, %f29; mul.f32 %f0, %f0, %f12;

    neg.f32 %f28, %f17; mul.f32 %f28, %f28, 0f3FB8AA3B; max.f32 %f28, %f28, 0fC2FE0000; min.f32 %f28, %f28, 0f42FE0000;
    ex2.approx.f32 %f29, %f28; add.f32 %f29, %f29, 0f3F800000; rcp.rn.f32 %f29, %f29; mul.f32 %f29, %f17, %f29;
    mul.f32 %f1, %f1, %f27; mul.f32 %f1, %f1, %f21; mul.f32 %f1, %f1, %f29; mul.f32 %f1, %f1, %f13;

    neg.f32 %f28, %f18; mul.f32 %f28, %f28, 0f3FB8AA3B; max.f32 %f28, %f28, 0fC2FE0000; min.f32 %f28, %f28, 0f42FE0000;
    ex2.approx.f32 %f29, %f28; add.f32 %f29, %f29, 0f3F800000; rcp.rn.f32 %f29, %f29; mul.f32 %f29, %f18, %f29;
    mul.f32 %f2, %f2, %f27; mul.f32 %f2, %f2, %f22; mul.f32 %f2, %f2, %f29; mul.f32 %f2, %f2, %f14;

    neg.f32 %f28, %f19; mul.f32 %f28, %f28, 0f3FB8AA3B; max.f32 %f28, %f28, 0fC2FE0000; min.f32 %f28, %f28, 0f42FE0000;
    ex2.approx.f32 %f29, %f28; add.f32 %f29, %f29, 0f3F800000; rcp.rn.f32 %f29, %f29; mul.f32 %f29, %f19, %f29;
    mul.f32 %f3, %f3, %f27; mul.f32 %f3, %f3, %f23; mul.f32 %f3, %f3, %f29; mul.f32 %f3, %f3, %f15;

    // Stages h = 1, 2, 4, 8, 16 in registers via shfl.sync.bfly (0 smem, 0 barriers)
    and.b32 %r14, %r9, 1; setp.ne.u32 %p4, %r14, 0;
    shfl.sync.bfly.b32 %f12, %f0, 1, 31, 0xffffffff; add.f32 %f13, %f0, %f12; sub.f32 %f14, %f12, %f0; selp.f32 %f0, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f1, 1, 31, 0xffffffff; add.f32 %f13, %f1, %f12; sub.f32 %f14, %f12, %f1; selp.f32 %f1, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f2, 1, 31, 0xffffffff; add.f32 %f13, %f2, %f12; sub.f32 %f14, %f12, %f2; selp.f32 %f2, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f3, 1, 31, 0xffffffff; add.f32 %f13, %f3, %f12; sub.f32 %f14, %f12, %f3; selp.f32 %f3, %f14, %f13, %p4;
    and.b32 %r14, %r9, 2; setp.ne.u32 %p4, %r14, 0;
    shfl.sync.bfly.b32 %f12, %f0, 2, 31, 0xffffffff; add.f32 %f13, %f0, %f12; sub.f32 %f14, %f12, %f0; selp.f32 %f0, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f1, 2, 31, 0xffffffff; add.f32 %f13, %f1, %f12; sub.f32 %f14, %f12, %f1; selp.f32 %f1, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f2, 2, 31, 0xffffffff; add.f32 %f13, %f2, %f12; sub.f32 %f14, %f12, %f2; selp.f32 %f2, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f3, 2, 31, 0xffffffff; add.f32 %f13, %f3, %f12; sub.f32 %f14, %f12, %f3; selp.f32 %f3, %f14, %f13, %p4;
    and.b32 %r14, %r9, 4; setp.ne.u32 %p4, %r14, 0;
    shfl.sync.bfly.b32 %f12, %f0, 4, 31, 0xffffffff; add.f32 %f13, %f0, %f12; sub.f32 %f14, %f12, %f0; selp.f32 %f0, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f1, 4, 31, 0xffffffff; add.f32 %f13, %f1, %f12; sub.f32 %f14, %f12, %f1; selp.f32 %f1, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f2, 4, 31, 0xffffffff; add.f32 %f13, %f2, %f12; sub.f32 %f14, %f12, %f2; selp.f32 %f2, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f3, 4, 31, 0xffffffff; add.f32 %f13, %f3, %f12; sub.f32 %f14, %f12, %f3; selp.f32 %f3, %f14, %f13, %p4;
    and.b32 %r14, %r9, 8; setp.ne.u32 %p4, %r14, 0;
    shfl.sync.bfly.b32 %f12, %f0, 8, 31, 0xffffffff; add.f32 %f13, %f0, %f12; sub.f32 %f14, %f12, %f0; selp.f32 %f0, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f1, 8, 31, 0xffffffff; add.f32 %f13, %f1, %f12; sub.f32 %f14, %f12, %f1; selp.f32 %f1, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f2, 8, 31, 0xffffffff; add.f32 %f13, %f2, %f12; sub.f32 %f14, %f12, %f2; selp.f32 %f2, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f3, 8, 31, 0xffffffff; add.f32 %f13, %f3, %f12; sub.f32 %f14, %f12, %f3; selp.f32 %f3, %f14, %f13, %p4;
    and.b32 %r14, %r9, 16; setp.ne.u32 %p4, %r14, 0;
    shfl.sync.bfly.b32 %f12, %f0, 16, 31, 0xffffffff; add.f32 %f13, %f0, %f12; sub.f32 %f14, %f12, %f0; selp.f32 %f0, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f1, 16, 31, 0xffffffff; add.f32 %f13, %f1, %f12; sub.f32 %f14, %f12, %f1; selp.f32 %f1, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f2, 16, 31, 0xffffffff; add.f32 %f13, %f2, %f12; sub.f32 %f14, %f12, %f2; selp.f32 %f2, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f3, 16, 31, 0xffffffff; add.f32 %f13, %f3, %f12; sub.f32 %f14, %f12, %f3; selp.f32 %f3, %f14, %f13, %p4;

    // Stages h = 32, 64 in registers (8 FP ops, 0 smem, 0 barriers)
    add.f32 %f12, %f0, %f1; sub.f32 %f13, %f0, %f1;
    add.f32 %f14, %f2, %f3; sub.f32 %f15, %f2, %f3;
    add.f32 %f0, %f12, %f14; sub.f32 %f2, %f12, %f14;
    add.f32 %f1, %f13, %f15; sub.f32 %f3, %f13, %f15;

    // STS.128 -> ONE bar.sync 0 -> 8-reg LDS.128 (4x fewer LDS!)
    mov.u32 %r14, smem; shl.b32 %r15, %r8, 9; shl.b32 %r16, %r9, 4;
    add.u32 %r16, %r14, %r16; add.u32 %r15, %r16, %r15;
    st.shared.v4.f32 [%r15], {%f0, %f1, %f2, %f3};
    bar.sync 0;

    and.b32 %r14, %r8, 1; setp.ne.u32 %p5, %r14, 0;
    and.b32 %r14, %r8, 2; setp.ne.u32 %p6, %r14, 0;
    and.b32 %r14, %r8, 4; setp.ne.u32 %p7, %r14, 0;

    ld.shared.v4.f32 {%f0,  %f1,  %f2,  %f3},  [%r16 +    0];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%r16 +  512];
    @!%p5 add.f32 %f0, %f0, %f12; @!%p5 add.f32 %f1, %f1, %f13; @!%p5 add.f32 %f2, %f2, %f14; @!%p5 add.f32 %f3, %f3, %f15;
    @%p5  sub.f32 %f0, %f0, %f12; @%p5  sub.f32 %f1, %f1, %f13; @%p5  sub.f32 %f2, %f2, %f14; @%p5  sub.f32 %f3, %f3, %f15;
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%r16 + 1024];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%r16 + 1536];
    @!%p5 add.f32 %f12, %f12, %f16; @!%p5 add.f32 %f13, %f13, %f17; @!%p5 add.f32 %f14, %f14, %f18; @!%p5 add.f32 %f15, %f15, %f19;
    @%p5  sub.f32 %f12, %f12, %f16; @%p5  sub.f32 %f13, %f13, %f17; @%p5  sub.f32 %f14, %f14, %f18; @%p5  sub.f32 %f15, %f15, %f19;
    @!%p6 add.f32 %f0, %f0, %f12; @!%p6 add.f32 %f1, %f1, %f13; @!%p6 add.f32 %f2, %f2, %f14; @!%p6 add.f32 %f3, %f3, %f15;
    @%p6  sub.f32 %f0, %f0, %f12; @%p6  sub.f32 %f1, %f1, %f13; @%p6  sub.f32 %f2, %f2, %f14; @%p6  sub.f32 %f3, %f3, %f15;

    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%r16 + 2048];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%r16 + 2560];
    @!%p5 add.f32 %f12, %f12, %f16; @!%p5 add.f32 %f13, %f13, %f17; @!%p5 add.f32 %f14, %f14, %f18; @!%p5 add.f32 %f15, %f15, %f19;
    @%p5  sub.f32 %f12, %f12, %f16; @%p5  sub.f32 %f13, %f13, %f17; @%p5  sub.f32 %f14, %f14, %f18; @%p5  sub.f32 %f15, %f15, %f19;
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%r16 + 3072];
    ld.shared.v4.f32 {%f20, %f21, %f22, %f23}, [%r16 + 3584];
    @!%p5 add.f32 %f16, %f16, %f20; @!%p5 add.f32 %f17, %f17, %f21; @!%p5 add.f32 %f18, %f18, %f22; @!%p5 add.f32 %f19, %f19, %f23;
    @%p5  sub.f32 %f16, %f16, %f20; @%p5  sub.f32 %f17, %f17, %f21; @%p5  sub.f32 %f18, %f18, %f22; @%p5  sub.f32 %f19, %f19, %f23;
    @!%p6 add.f32 %f12, %f12, %f16; @!%p6 add.f32 %f13, %f13, %f17; @!%p6 add.f32 %f14, %f14, %f18; @!%p6 add.f32 %f15, %f15, %f19;
    @%p6  sub.f32 %f12, %f12, %f16; @%p6  sub.f32 %f13, %f13, %f17; @%p6  sub.f32 %f14, %f14, %f18; @%p6  sub.f32 %f15, %f15, %f19;
    @!%p7 add.f32 %f0, %f0, %f12; @!%p7 add.f32 %f1, %f1, %f13; @!%p7 add.f32 %f2, %f2, %f14; @!%p7 add.f32 %f3, %f3, %f15;
    @%p7  sub.f32 %f0, %f0, %f12; @%p7  sub.f32 %f1, %f1, %f13; @%p7  sub.f32 %f2, %f2, %f14; @%p7  sub.f32 %f3, %f3, %f15;

    mov.f32 %f10, 0f3D000000;
    mul.f32 %f0, %f0, %f10; mul.f32 %f1, %f1, %f10; mul.f32 %f2, %f2, %f10; mul.f32 %f3, %f3, %f10;
    abs.f32 %f4, %f0;
    abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;
    abs.f32 %f5, %f2; max.f32 %f4, %f4, %f5;
    abs.f32 %f5, %f3; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; max.f32 %f4, %f4, %f5;

    mov.f32 %f6, 0f42FE0000; div.rn.f32 %f7, %f4, %f6;
    setp.gt.f32 %p1, %f4, 0f00000000; mov.f32 %f8, 0f00000000;
    @%p1 div.rn.f32 %f8, %f6, %f4;

    mov.u32 %r18, sm_q; shl.b32 %r10, %r8, 7; add.u32 %r18, %r18, %r10; add.u32 %r19, %r18, %r9;
    mul.f32 %f9, %f0, %f8; cvt.rni.s32.f32 %rs0, %f9; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; st.shared.s8 [%r19 +  0], %rs0;
    mul.f32 %f9, %f1, %f8; cvt.rni.s32.f32 %rs1, %f9; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127; st.shared.s8 [%r19 + 32], %rs1;
    mul.f32 %f9, %f2, %f8; cvt.rni.s32.f32 %rs2, %f9; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127; st.shared.s8 [%r19 + 64], %rs2;
    mul.f32 %f9, %f3, %f8; cvt.rni.s32.f32 %rs3, %f9; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127; st.shared.s8 [%r19 + 96], %rs3;
    bar.warp.sync 0xffffffff;

    setp.lt.u32 %p5, %r9, 16; setp.lt.u32 %p6, %r9, 24; setp.lt.u32 %p4, %r9, 28;
    sub.u32 %r24, %r9, 28;
    add.u32 %r14, %r24, 112; add.u32 %r15, %r24, 116;
    and.b32 %r16, %r24, 1; shl.b32 %r16, %r16, 2; shr.u32 %r17, %r24, 1;
    add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, 120; add.u32 %r17, %r16, 2;
    @!%p4 bra FGQV4_RD;
    add.u32 %r14, %r9, 40; add.u32 %r15, %r14, 4; add.u32 %r16, %r14, 8; add.u32 %r17, %r14, 12;
    @!%p6 bra FGQV4_RD;
    add.u32 %r14, %r9, 64; add.u32 %r15, %r14, 8; add.u32 %r16, %r14, 16; add.u32 %r17, %r14, 24;
    @!%p5 bra FGQV4_RD;
    mov.u32 %r14, %r9; add.u32 %r15, %r9, 16; add.u32 %r16, %r9, 32; add.u32 %r17, %r9, 48;
FGQV4_RD:
    add.u32 %r14, %r14, %r18; ld.shared.u8 %r20, [%r14];
    add.u32 %r15, %r15, %r18; ld.shared.u8 %r21, [%r15]; shl.b32 %r21, %r21, 8;  or.b32 %r20, %r20, %r21;
    add.u32 %r16, %r16, %r18; ld.shared.u8 %r22, [%r16]; shl.b32 %r22, %r22, 16; or.b32 %r20, %r20, %r22;
    add.u32 %r17, %r17, %r18; ld.shared.u8 %r23, [%r17]; shl.b32 %r23, %r23, 24; or.b32 %r20, %r20, %r23;

    shfl.sync.bfly.b32 %r21, %r20, 4, 31, 0xffffffff;
    add.u32 %r25, %r1, 7; shr.u32 %r25, %r25, 3;
    shr.u32 %r27, %r4, 3; and.b32 %r28, %r4, 7;
    mad.lo.u32 %r13, %r12, %r25, %r27;
    mul.wide.u32 %rd9, %r13, 1152; add.u64 %rd9, %rd2, %rd9;
    setp.eq.u32 %p3, %r9, 0;
    mul.wide.u32 %rd13, %r28, 4; add.u64 %rd13, %rd9, %rd13;
    @%p3 st.global.f32 [%rd13 + 1024], %f7;
    and.b32 %r31, %r9, 4; setp.eq.u32 %p3, %r31, 0; @!%p3 bra FGQV4_EXIT;
    shr.u32 %r29, %r9, 3; shl.b32 %r29, %r29, 8;
    and.b32 %r30, %r9, 3; shl.b32 %r31, %r28, 2; add.u32 %r30, %r30, %r31; shl.b32 %r30, %r30, 3;
    add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd12, %r29; add.u64 %rd12, %rd9, %rd12;
    st.global.v2.u32 [%rd12], {%r20, %r21};
FGQV4_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 26. fwht_1024_gqa_combine_gate_quant_ptq1_f32(pm, pl, po, gate, signs, out_q8, nh, splits, batch)
//     Fuses GQA split-K combine + output gate sigmoid + FWHT_1024 (Forward) +
//     Q8_PTQ reusing smem[1024] for per-head m/l staging (40 regs, 0 spills, 6 CTAs/SM).
//     Bit-for-bit identical to bonsai_gqa_combine_gate_v2_f32 + fwht_1024_quant_ptq1(0).
//     Grid: (nh / 4, batch, 1), Block: (256, 1, 1); requires head_dim == 256, splits % 4 == 0, splits <= 128.
// -----------------------------------------------------------------------------
.visible .entry fwht_1024_gqa_combine_gate_quant_ptq1_f32(
    .param .u64 p_pm,
    .param .u64 p_pl,
    .param .u64 p_po,
    .param .u64 p_gate,
    .param .u64 p_signs,
    .param .u64 p_q8,
    .param .u32 p_nh,
    .param .u32 p_splits,
    .param .u32 p_batch
) {
    .shared .align 16 .f32 smem[1024];
    .shared .align 16 .u8  sm_q[1024];
    .reg .u64 %rd<20>;
    .reg .u32 %r<34>;
    .reg .s32 %rs<8>;
    .reg .f32 %f<44>;
    .reg .pred %p<10>;

    ld.param.u64 %rd10, [p_pm];
    ld.param.u64 %rd11, [p_pl];
    ld.param.u64 %rd12, [p_po];
    ld.param.u64 %rd13, [p_gate];
    ld.param.u64 %rd1,  [p_signs];
    ld.param.u64 %rd2,  [p_q8];
    ld.param.u32 %r2,   [p_nh];
    ld.param.u32 %r32,  [p_splits];
    ld.param.u32 %r1,   [p_batch];
    shl.b32 %r0, %r2, 8;        // k = nh * 256 (= 6144)

    mov.u32 %r3, %ctaid.x;      // chunk in 0..(nh/4)
    mov.u32 %r4, %ctaid.y;      // tok in 0..batch
    mov.u32 %r5, %tid.x;        // 0..255
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra FCQ_EXIT;

    shr.u32 %r8, %r5, 5;        // warp (0..7)
    and.b32 %r9, %r5, 31;       // lane (0..31)
    shl.b32 %r12, %r3, 3;
    add.u32 %r12, %r12, %r8;    // blk_global = chunk * 8 + warp

    shr.u32 %r14, %r8, 1;       // h_in_chunk (0..3)
    and.b32 %r15, %r8, 1;       // half (0..1)
    shl.b32 %r16, %r15, 5;
    add.u32 %r16, %r16, %r9;    // sub_tid (0..63)
    shl.b32 %r17, %r3, 2;
    add.u32 %r17, %r17, %r14;   // q_head (0..nh-1)
    mad.lo.u32 %r18, %r4, %r2, %r17; // bh = tok * nh + q_head
    mul.lo.u32 %r19, %r18, %r32;     // base_split = bh * n_splits

    // Stage m & l for all 4 heads into smem[0..512] (m) and smem[512..1024] (l)
    shl.b32 %r20, %r14, 7;      // head_sm_base = h_in_chunk * 128
    mov.u64 %rd5, smem;
    mov.u32 %r21, %r16;
FCQ_STAGE:
    setp.ge.u32 %p1, %r21, %r32;
    @%p1 bra FCQ_STAGED;
    add.u32 %r22, %r19, %r21;
    mul.wide.u32 %rd3, %r22, 4;
    add.u64 %rd4, %rd10, %rd3; ld.global.f32 %f12, [%rd4];
    add.u64 %rd4, %rd11, %rd3; ld.global.f32 %f13, [%rd4];
    add.u32 %r23, %r20, %r21;
    mul.wide.u32 %rd3, %r23, 4;
    add.u64 %rd4, %rd5, %rd3;
    st.shared.f32 [%rd4 +    0], %f12;
    st.shared.f32 [%rd4 + 2048], %f13;
    add.u32 %r21, %r21, 64;
    bra FCQ_STAGE;
FCQ_STAGED:
    bar.sync 0;

    // Exact m_max over non-empty splits
    mul.wide.u32 %rd15, %r20, 4;
    add.u64 %rd15, %rd5, %rd15;        // sm_m[head]
    add.u64 %rd16, %rd15, 2048;        // sm_l[head]
    mov.f32 %f26, 0fff7fffff;          // m_max
    mov.u32 %r21, 0;
FCQ_MAX:
    setp.ge.u32 %p1, %r21, %r32;
    @%p1 bra FCQ_ACC0;
    mul.wide.u32 %rd3, %r21, 4;
    add.u64 %rd4, %rd16, %rd3; ld.shared.f32 %f12, [%rd4];
    add.u64 %rd4, %rd15, %rd3; ld.shared.f32 %f13, [%rd4];
    setp.gt.f32 %p2, %f12, 0f00000000;
    max.f32 %f14, %f26, %f13;
    selp.f32 %f26, %f14, %f26, %p2;
    add.u32 %r21, %r21, 1;
    bra FCQ_MAX;

FCQ_ACC0:
    mov.f32 %f27, 0f00000000;          // l_tot
    mov.f32 %f0,  0f00000000;          // o_tot[0..3]
    mov.f32 %f1,  0f00000000;
    mov.f32 %f2,  0f00000000;
    mov.f32 %f3,  0f00000000;
    shl.b32 %r22, %r15, 7;
    add.u32 %r22, %r22, %r9;           // d0 = half * 128 + lane
    shl.b32 %r23, %r19, 8;
    add.u32 %r23, %r23, %r22;          // base_split * 256 + d0
    mul.wide.u32 %rd17, %r23, 4;
    add.u64 %rd17, %rd12, %rd17;       // po_ptr (advances +4096 B per 4 splits!)
    mov.u32 %r21, 0;
FCQ_ACC:
    setp.ge.u32 %p1, %r21, %r32;
    @%p1 bra FCQ_FIN;
    mul.wide.u32 %rd3, %r21, 4;
    add.u64 %rd4, %rd16, %rd3;
    add.u64 %rd18, %rd15, %rd3;
    ld.shared.f32 %f28, [%rd4 +  0]; ld.shared.f32 %f32, [%rd18 +  0];
    ld.shared.f32 %f29, [%rd4 +  4]; ld.shared.f32 %f33, [%rd18 +  4];
    ld.shared.f32 %f30, [%rd4 +  8]; ld.shared.f32 %f34, [%rd18 +  8];
    ld.shared.f32 %f31, [%rd4 + 12]; ld.shared.f32 %f35, [%rd18 + 12];
    sub.f32 %f36, %f32, %f26; mul.f32 %f36, %f36, 0f3fb8aa3b; ex2.approx.f32 %f36, %f36;
    sub.f32 %f37, %f33, %f26; mul.f32 %f37, %f37, 0f3fb8aa3b; ex2.approx.f32 %f37, %f37;
    sub.f32 %f38, %f34, %f26; mul.f32 %f38, %f38, 0f3fb8aa3b; ex2.approx.f32 %f38, %f38;
    sub.f32 %f39, %f35, %f26; mul.f32 %f39, %f39, 0f3fb8aa3b; ex2.approx.f32 %f39, %f39;
    setp.gt.f32 %p2, %f28, 0f00000000; selp.f32 %f36, %f36, 0f00000000, %p2;
    setp.gt.f32 %p3, %f29, 0f00000000; selp.f32 %f37, %f37, 0f00000000, %p3;
    setp.gt.f32 %p4, %f30, 0f00000000; selp.f32 %f38, %f38, 0f00000000, %p4;
    setp.gt.f32 %p5, %f31, 0f00000000; selp.f32 %f39, %f39, 0f00000000, %p5;
    fma.rn.f32 %f27, %f28, %f36, %f27;
    fma.rn.f32 %f27, %f29, %f37, %f27;
    fma.rn.f32 %f27, %f30, %f38, %f27;
    fma.rn.f32 %f27, %f31, %f39, %f27;

    // Load 4 splits x 4 elements (16 coalesced loads)
    ld.global.f32 %f12, [%rd17 +    0]; ld.global.f32 %f13, [%rd17 + 1024];
    ld.global.f32 %f14, [%rd17 + 2048]; ld.global.f32 %f15, [%rd17 + 3072];
    ld.global.f32 %f16, [%rd17 +  128]; ld.global.f32 %f17, [%rd17 + 1152];
    ld.global.f32 %f18, [%rd17 + 2176]; ld.global.f32 %f19, [%rd17 + 3200];
    ld.global.f32 %f20, [%rd17 +  256]; ld.global.f32 %f21, [%rd17 + 1280];
    ld.global.f32 %f22, [%rd17 + 2304]; ld.global.f32 %f23, [%rd17 + 3328];
    ld.global.f32 %f40, [%rd17 +  384]; ld.global.f32 %f41, [%rd17 + 1408];
    ld.global.f32 %f42, [%rd17 + 2432]; ld.global.f32 %f43, [%rd17 + 3456];
    fma.rn.f32 %f0, %f12, %f36, %f0; fma.rn.f32 %f0, %f13, %f37, %f0; fma.rn.f32 %f0, %f14, %f38, %f0; fma.rn.f32 %f0, %f15, %f39, %f0;
    fma.rn.f32 %f1, %f16, %f36, %f1; fma.rn.f32 %f1, %f17, %f37, %f1; fma.rn.f32 %f1, %f18, %f38, %f1; fma.rn.f32 %f1, %f19, %f39, %f1;
    fma.rn.f32 %f2, %f20, %f36, %f2; fma.rn.f32 %f2, %f21, %f37, %f2; fma.rn.f32 %f2, %f22, %f38, %f2; fma.rn.f32 %f2, %f23, %f39, %f2;
    fma.rn.f32 %f3, %f40, %f36, %f3; fma.rn.f32 %f3, %f41, %f37, %f3; fma.rn.f32 %f3, %f42, %f38, %f3; fma.rn.f32 %f3, %f43, %f39, %f3;

    add.u64 %rd17, %rd17, 4096;
    add.u32 %r21, %r21, 4;
    bra FCQ_ACC;

FCQ_FIN:
    shl.b32 %r24, %r18, 8;
    add.u32 %r24, %r24, %r22;          // bh * 256 + d0
    mul.wide.u32 %rd3, %r24, 4;
    add.u64 %rd3, %rd13, %rd3;         // gate_ptr
    shl.b32 %r7, %r12, 7;
    add.u32 %r7, %r7, %r9;
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd4, %rd1, %rd4;          // signs_ptr
    ld.global.f32 %f16, [%rd3 +   0];
    ld.global.f32 %f17, [%rd3 + 128];
    ld.global.f32 %f18, [%rd3 + 256];
    ld.global.f32 %f19, [%rd3 + 384];
    ld.global.nc.f32 %f12, [%rd4 +   0];
    ld.global.nc.f32 %f13, [%rd4 + 128];
    ld.global.nc.f32 %f14, [%rd4 + 256];
    ld.global.nc.f32 %f15, [%rd4 + 384];

    div.rn.f32 %f0, %f0, %f27;
    neg.f32 %f28, %f16; mul.f32 %f28, %f28, 0f3fb8aa3b; ex2.approx.f32 %f28, %f28; add.f32 %f28, %f28, 0f3f800000; div.rn.f32 %f28, 0f3f800000, %f28;
    mul.f32 %f0, %f0, %f28; mul.f32 %f0, %f0, %f12;

    div.rn.f32 %f1, %f1, %f27;
    neg.f32 %f28, %f17; mul.f32 %f28, %f28, 0f3fb8aa3b; ex2.approx.f32 %f28, %f28; add.f32 %f28, %f28, 0f3f800000; div.rn.f32 %f28, 0f3f800000, %f28;
    mul.f32 %f1, %f1, %f28; mul.f32 %f1, %f1, %f13;

    div.rn.f32 %f2, %f2, %f27;
    neg.f32 %f28, %f18; mul.f32 %f28, %f28, 0f3fb8aa3b; ex2.approx.f32 %f28, %f28; add.f32 %f28, %f28, 0f3f800000; div.rn.f32 %f28, 0f3f800000, %f28;
    mul.f32 %f2, %f2, %f28; mul.f32 %f2, %f2, %f14;

    div.rn.f32 %f3, %f3, %f27;
    neg.f32 %f28, %f19; mul.f32 %f28, %f28, 0f3fb8aa3b; ex2.approx.f32 %f28, %f28; add.f32 %f28, %f28, 0f3f800000; div.rn.f32 %f28, 0f3f800000, %f28;
    mul.f32 %f3, %f3, %f28; mul.f32 %f3, %f3, %f15;

    // Stages h = 1, 2, 4, 8, 16 in registers via shfl.sync.bfly (0 smem, 0 barriers)
    and.b32 %r14, %r9, 1; setp.ne.u32 %p4, %r14, 0;
    shfl.sync.bfly.b32 %f12, %f0, 1, 31, 0xffffffff; add.f32 %f13, %f0, %f12; sub.f32 %f14, %f12, %f0; selp.f32 %f0, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f1, 1, 31, 0xffffffff; add.f32 %f13, %f1, %f12; sub.f32 %f14, %f12, %f1; selp.f32 %f1, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f2, 1, 31, 0xffffffff; add.f32 %f13, %f2, %f12; sub.f32 %f14, %f12, %f2; selp.f32 %f2, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f3, 1, 31, 0xffffffff; add.f32 %f13, %f3, %f12; sub.f32 %f14, %f12, %f3; selp.f32 %f3, %f14, %f13, %p4;
    and.b32 %r14, %r9, 2; setp.ne.u32 %p4, %r14, 0;
    shfl.sync.bfly.b32 %f12, %f0, 2, 31, 0xffffffff; add.f32 %f13, %f0, %f12; sub.f32 %f14, %f12, %f0; selp.f32 %f0, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f1, 2, 31, 0xffffffff; add.f32 %f13, %f1, %f12; sub.f32 %f14, %f12, %f1; selp.f32 %f1, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f2, 2, 31, 0xffffffff; add.f32 %f13, %f2, %f12; sub.f32 %f14, %f12, %f2; selp.f32 %f2, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f3, 2, 31, 0xffffffff; add.f32 %f13, %f3, %f12; sub.f32 %f14, %f12, %f3; selp.f32 %f3, %f14, %f13, %p4;
    and.b32 %r14, %r9, 4; setp.ne.u32 %p4, %r14, 0;
    shfl.sync.bfly.b32 %f12, %f0, 4, 31, 0xffffffff; add.f32 %f13, %f0, %f12; sub.f32 %f14, %f12, %f0; selp.f32 %f0, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f1, 4, 31, 0xffffffff; add.f32 %f13, %f1, %f12; sub.f32 %f14, %f12, %f1; selp.f32 %f1, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f2, 4, 31, 0xffffffff; add.f32 %f13, %f2, %f12; sub.f32 %f14, %f12, %f2; selp.f32 %f2, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f3, 4, 31, 0xffffffff; add.f32 %f13, %f3, %f12; sub.f32 %f14, %f12, %f3; selp.f32 %f3, %f14, %f13, %p4;
    and.b32 %r14, %r9, 8; setp.ne.u32 %p4, %r14, 0;
    shfl.sync.bfly.b32 %f12, %f0, 8, 31, 0xffffffff; add.f32 %f13, %f0, %f12; sub.f32 %f14, %f12, %f0; selp.f32 %f0, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f1, 8, 31, 0xffffffff; add.f32 %f13, %f1, %f12; sub.f32 %f14, %f12, %f1; selp.f32 %f1, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f2, 8, 31, 0xffffffff; add.f32 %f13, %f2, %f12; sub.f32 %f14, %f12, %f2; selp.f32 %f2, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f3, 8, 31, 0xffffffff; add.f32 %f13, %f3, %f12; sub.f32 %f14, %f12, %f3; selp.f32 %f3, %f14, %f13, %p4;
    and.b32 %r14, %r9, 16; setp.ne.u32 %p4, %r14, 0;
    shfl.sync.bfly.b32 %f12, %f0, 16, 31, 0xffffffff; add.f32 %f13, %f0, %f12; sub.f32 %f14, %f12, %f0; selp.f32 %f0, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f1, 16, 31, 0xffffffff; add.f32 %f13, %f1, %f12; sub.f32 %f14, %f12, %f1; selp.f32 %f1, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f2, 16, 31, 0xffffffff; add.f32 %f13, %f2, %f12; sub.f32 %f14, %f12, %f2; selp.f32 %f2, %f14, %f13, %p4;
    shfl.sync.bfly.b32 %f12, %f3, 16, 31, 0xffffffff; add.f32 %f13, %f3, %f12; sub.f32 %f14, %f12, %f3; selp.f32 %f3, %f14, %f13, %p4;

    // Stages h = 32, 64 in registers (8 FP ops, 0 smem, 0 barriers)
    add.f32 %f12, %f0, %f1; sub.f32 %f13, %f0, %f1;
    add.f32 %f14, %f2, %f3; sub.f32 %f15, %f2, %f3;
    add.f32 %f0, %f12, %f14; sub.f32 %f2, %f12, %f14;
    add.f32 %f1, %f13, %f15; sub.f32 %f3, %f13, %f15;

    bar.sync 0; // ensure all heads finished reading smem m/l before FWHT writes smem
    // Store to smem[warp*128 + j*32 + lane], ONE bar.sync 0 for stages 128, 256, 512
    shl.b32 %r10, %r8, 7;       // w_base = warp * 128
    add.u32 %r11, %r10, %r9;    // w_base + lane
    mov.u64 %rd5, smem;
    mul.wide.u32 %rd6, %r11, 4;
    add.u64 %rd6, %rd5, %rd6;
    st.shared.f32 [%rd6 +   0], %f0;
    st.shared.f32 [%rd6 + 128], %f1;
    st.shared.f32 [%rd6 + 256], %f2;
    st.shared.f32 [%rd6 + 384], %f3;
    bar.sync 0;

    // Stages h = 128, 256, 512 across the 8 warps (warp-uniform predicates, 0 bank conflicts)
    and.b32 %r14, %r8, 1; setp.ne.u32 %p5, %r14, 0; // warp bit 0 (h=128)
    and.b32 %r14, %r8, 2; setp.ne.u32 %p6, %r14, 0; // warp bit 1 (h=256)
    and.b32 %r14, %r8, 4; setp.ne.u32 %p7, %r14, 0; // warp bit 2 (h=512)
    mul.wide.u32 %rd14, %r9, 4;
    add.u64 %rd14, %rd5, %rd14; // smem + lane * 4

    // j = 0 (offset +0)
    ld.shared.f32 %f12, [%rd14 + 0];
    ld.shared.f32 %f13, [%rd14 + 512];
    ld.shared.f32 %f14, [%rd14 + 1024];
    ld.shared.f32 %f15, [%rd14 + 1536];
    ld.shared.f32 %f16, [%rd14 + 2048];
    ld.shared.f32 %f17, [%rd14 + 2560];
    ld.shared.f32 %f18, [%rd14 + 3072];
    ld.shared.f32 %f19, [%rd14 + 3584];
    @!%p5 add.f32 %f20, %f12, %f13; @%p5 sub.f32 %f20, %f12, %f13;
    @!%p5 add.f32 %f21, %f14, %f15; @%p5 sub.f32 %f21, %f14, %f15;
    @!%p5 add.f32 %f22, %f16, %f17; @%p5 sub.f32 %f22, %f16, %f17;
    @!%p5 add.f32 %f23, %f18, %f19; @%p5 sub.f32 %f23, %f18, %f19;
    @!%p6 add.f32 %f24, %f20, %f21; @%p6 sub.f32 %f24, %f20, %f21;
    @!%p6 add.f32 %f25, %f22, %f23; @%p6 sub.f32 %f25, %f22, %f23;
    @!%p7 add.f32 %f0, %f24, %f25; @%p7 sub.f32 %f0, %f24, %f25;
    // j = 1 (offset +128)
    ld.shared.f32 %f12, [%rd14 + 128];
    ld.shared.f32 %f13, [%rd14 + 640];
    ld.shared.f32 %f14, [%rd14 + 1152];
    ld.shared.f32 %f15, [%rd14 + 1664];
    ld.shared.f32 %f16, [%rd14 + 2176];
    ld.shared.f32 %f17, [%rd14 + 2688];
    ld.shared.f32 %f18, [%rd14 + 3200];
    ld.shared.f32 %f19, [%rd14 + 3712];
    @!%p5 add.f32 %f20, %f12, %f13; @%p5 sub.f32 %f20, %f12, %f13;
    @!%p5 add.f32 %f21, %f14, %f15; @%p5 sub.f32 %f21, %f14, %f15;
    @!%p5 add.f32 %f22, %f16, %f17; @%p5 sub.f32 %f22, %f16, %f17;
    @!%p5 add.f32 %f23, %f18, %f19; @%p5 sub.f32 %f23, %f18, %f19;
    @!%p6 add.f32 %f24, %f20, %f21; @%p6 sub.f32 %f24, %f20, %f21;
    @!%p6 add.f32 %f25, %f22, %f23; @%p6 sub.f32 %f25, %f22, %f23;
    @!%p7 add.f32 %f1, %f24, %f25; @%p7 sub.f32 %f1, %f24, %f25;
    // j = 2 (offset +256)
    ld.shared.f32 %f12, [%rd14 + 256];
    ld.shared.f32 %f13, [%rd14 + 768];
    ld.shared.f32 %f14, [%rd14 + 1280];
    ld.shared.f32 %f15, [%rd14 + 1792];
    ld.shared.f32 %f16, [%rd14 + 2304];
    ld.shared.f32 %f17, [%rd14 + 2816];
    ld.shared.f32 %f18, [%rd14 + 3328];
    ld.shared.f32 %f19, [%rd14 + 3840];
    @!%p5 add.f32 %f20, %f12, %f13; @%p5 sub.f32 %f20, %f12, %f13;
    @!%p5 add.f32 %f21, %f14, %f15; @%p5 sub.f32 %f21, %f14, %f15;
    @!%p5 add.f32 %f22, %f16, %f17; @%p5 sub.f32 %f22, %f16, %f17;
    @!%p5 add.f32 %f23, %f18, %f19; @%p5 sub.f32 %f23, %f18, %f19;
    @!%p6 add.f32 %f24, %f20, %f21; @%p6 sub.f32 %f24, %f20, %f21;
    @!%p6 add.f32 %f25, %f22, %f23; @%p6 sub.f32 %f25, %f22, %f23;
    @!%p7 add.f32 %f2, %f24, %f25; @%p7 sub.f32 %f2, %f24, %f25;
    // j = 3 (offset +384)
    ld.shared.f32 %f12, [%rd14 + 384];
    ld.shared.f32 %f13, [%rd14 + 896];
    ld.shared.f32 %f14, [%rd14 + 1408];
    ld.shared.f32 %f15, [%rd14 + 1920];
    ld.shared.f32 %f16, [%rd14 + 2432];
    ld.shared.f32 %f17, [%rd14 + 2944];
    ld.shared.f32 %f18, [%rd14 + 3456];
    ld.shared.f32 %f19, [%rd14 + 3968];
    @!%p5 add.f32 %f20, %f12, %f13; @%p5 sub.f32 %f20, %f12, %f13;
    @!%p5 add.f32 %f21, %f14, %f15; @%p5 sub.f32 %f21, %f14, %f15;
    @!%p5 add.f32 %f22, %f16, %f17; @%p5 sub.f32 %f22, %f16, %f17;
    @!%p5 add.f32 %f23, %f18, %f19; @%p5 sub.f32 %f23, %f18, %f19;
    @!%p6 add.f32 %f24, %f20, %f21; @%p6 sub.f32 %f24, %f20, %f21;
    @!%p6 add.f32 %f25, %f22, %f23; @%p6 sub.f32 %f25, %f22, %f23;
    @!%p7 add.f32 %f3, %f24, %f25; @%p7 sub.f32 %f3, %f24, %f25;

    // Quantize this warp's 128-element PTQ1_0 block straight from registers.
    mov.f32 %f10, 0f3D000000;   // 1/32
    mul.f32 %f0, %f0, %f10;
    mul.f32 %f1, %f1, %f10;
    mul.f32 %f2, %f2, %f10;
    mul.f32 %f3, %f3, %f10;

    abs.f32 %f4, %f0;
    abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;
    abs.f32 %f5, %f2; max.f32 %f4, %f4, %f5;
    abs.f32 %f5, %f3; max.f32 %f4, %f4, %f5;

    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; max.f32 %f4, %f4, %f5;

    mov.f32 %f6, 0f42FE0000;    // 127.0f
    div.rn.f32 %f7, %f4, %f6;   // dx
    setp.gt.f32 %p1, %f4, 0f00000000;
    mov.f32 %f8, 0f00000000;
    @%p1 div.rn.f32 %f8, %f6, %f4; // inv_dx

    mov.u64 %rd7, sm_q;
    cvt.u64.u32 %rd8, %r11;
    add.u64 %rd8, %rd7, %rd8;

    mul.f32 %f9, %f0, %f8; cvt.rni.s32.f32 %rs0, %f9; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; st.shared.s8 [%rd8 +  0], %rs0;
    mul.f32 %f9, %f1, %f8; cvt.rni.s32.f32 %rs1, %f9; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127; st.shared.s8 [%rd8 + 32], %rs1;
    mul.f32 %f9, %f2, %f8; cvt.rni.s32.f32 %rs2, %f9; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127; st.shared.s8 [%rd8 + 64], %rs2;
    mul.f32 %f9, %f3, %f8; cvt.rni.s32.f32 %rs3, %f9; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127; st.shared.s8 [%rd8 + 96], %rs3;
    bar.warp.sync 0xffffffff;

    // Output tile base = ((chunk*8 + warp) * ntiles + tok / 8) * 1152; the token is
    // column g = tok % 8 of its tile (the layout: quantize_x_ptq1_f32).
    add.u32 %r25, %r1, 7;
    shr.u32 %r25, %r25, 3;      // ntiles = ceil(batch / 8)
    shr.u32 %r27, %r4, 3;
    and.b32 %r28, %r4, 7;       // g
    mad.lo.u32 %r13, %r12, %r25, %r27;
    mul.wide.u32 %rd9, %r13, 1152;
    add.u64 %rd9, %rd2, %rd9;

    setp.eq.u32 %p3, %r9, 0;
    mul.wide.u32 %rd13, %r28, 4;
    add.u64 %rd13, %rd9, %rd13;
    @%p3 st.global.f32 [%rd13 + 1024], %f7;

    // Word `lane` of the slot: which four of the block's values (pack16_x_source).
    setp.lt.u32 %p5, %r9, 16;
    setp.lt.u32 %p6, %r9, 24;
    setp.lt.u32 %p4, %r9, 28;
    // words 28..31 (t = lane - 28): 112+t, 116+t, 120 + 4(t&1) + (t>>1), and that + 2
    sub.u32 %r24, %r9, 28;
    add.u32 %r14, %r24, 112;
    add.u32 %r15, %r24, 116;
    and.b32 %r16, %r24, 1; shl.b32 %r16, %r16, 2; shr.u32 %r17, %r24, 1;
    add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, 120;
    add.u32 %r17, %r16, 2;
    @!%p4 bra FCQ_ROLE_DONE;
    // words 24..27 (t = lane - 24): 64+t, 68+t, 72+t, 76+t
    add.u32 %r14, %r9, 40; add.u32 %r15, %r14, 4; add.u32 %r16, %r14, 8; add.u32 %r17, %r14, 12;
    @!%p6 bra FCQ_ROLE_DONE;
    // words 16..23: 80 + (lane - 16) + 8j
    add.u32 %r14, %r9, 64; add.u32 %r15, %r14, 8; add.u32 %r16, %r14, 16; add.u32 %r17, %r14, 24;
    @!%p5 bra FCQ_ROLE_DONE;
    // words 0..15: lane + 16j
    mov.u32 %r14, %r9; add.u32 %r15, %r9, 16; add.u32 %r16, %r9, 32; add.u32 %r17, %r9, 48;
FCQ_ROLE_DONE:
    // + warp * 128
    add.u32 %r14, %r14, %r10; cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd7, %rd10; ld.shared.u8 %r20, [%rd10];
    add.u32 %r15, %r15, %r10; cvt.u64.u32 %rd10, %r15; add.u64 %rd10, %rd7, %rd10; ld.shared.u8 %r21, [%rd10];
    add.u32 %r16, %r16, %r10; cvt.u64.u32 %rd10, %r16; add.u64 %rd10, %rd7, %rd10; ld.shared.u8 %r22, [%rd10];
    add.u32 %r17, %r17, %r10; cvt.u64.u32 %rd10, %r17; add.u64 %rd10, %rd7, %rd10; ld.shared.u8 %r23, [%rd10];

    shl.b32 %r21, %r21, 8; shl.b32 %r22, %r22, 16; shl.b32 %r23, %r23, 24;
    or.b32 %r20, %r20, %r21; or.b32 %r20, %r20, %r22; or.b32 %r20, %r20, %r23;
    // Word `lane` (chunk c = lane / 8, word h = (lane / 4) % 2, lane column t = lane % 4)
    // goes where warp lane g * 4 + t reads its pair: c * 256 + (g * 4 + t) * 8 + h * 4.
    shr.u32 %r29, %r9, 3; shl.b32 %r29, %r29, 8;
    and.b32 %r30, %r9, 3; shl.b32 %r31, %r28, 2; add.u32 %r30, %r30, %r31; shl.b32 %r30, %r30, 3;
    shr.u32 %r31, %r9, 2; and.b32 %r31, %r31, 1; shl.b32 %r31, %r31, 2;
    add.u32 %r29, %r29, %r30; add.u32 %r29, %r29, %r31;
    cvt.u64.u32 %rd12, %r29; add.u64 %rd12, %rd9, %rd12;
    st.global.u32 [%rd12], %r20;

FCQ_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 27. bonsai_splitk_add_rmsnorm_fwht_reg_f32 (dim == 5120, register-kept for B<=128)
//     Fused Split-K reduce + residual add + RMSNorm + optional norm_x store +
//     FWHT_1024 (Forward) + Q8_PTQ pack16 quantization in ONE launch.
//     100% bit-for-bit identical to bonsai_splitk_add_rmsnorm + fwht_1024_quant_ptq1.
//     62 regs, 0 spills, 5120 B smem (bank-conflict-free sm_x/sm_q layout).
// -----------------------------------------------------------------------------
.visible .entry bonsai_splitk_add_rmsnorm_fwht_reg_f32(
    .param .u64 p_y, .param .u64 p_part, .param .u64 p_w, .param .u64 p_out_norm,
    .param .u64 p_signs, .param .u64 p_out_q8, .param .f32 p_eps,
    .param .u32 p_batch, .param .u32 p_sk, .param .u32 p_write_norm
) {
    .shared .align 16 .f32 sm_x[2048];
    .shared .align 16 .b8  sm_q[1024];
    .shared .align 16 .f32 sm_red[8];
    .reg .u64 %rd<24>;
    .reg .u32 %r<36>;
    .reg .s32 %rs<4>;
    .reg .f32 %f<80>;
    .reg .pred %p<12>;

    ld.param.u64 %rd0, [p_y]; ld.param.u64 %rd1, [p_part];
    ld.param.u64 %rd2, [p_w]; ld.param.u64 %rd3, [p_out_norm];
    ld.param.u64 %rd21, [p_signs]; ld.param.u64 %rd22, [p_out_q8];
    ld.param.f32 %f0, [p_eps];
    ld.param.u32 %r9, [p_batch]; ld.param.u32 %r10, [p_sk]; ld.param.u32 %r33, [p_write_norm];

    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x;
    shr.u32 %r7, %r2, 5; and.b32 %r6, %r2, 31;
    setp.ne.u32 %p11, %r33, 0;
    mul.lo.u32 %r3, %r1, 5120; mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd0, %rd4; add.u64 %rd6, %rd1, %rd4; add.u64 %rd7, %rd3, %rd4;
    mul.wide.u32 %rd14, %r9, 20480;
    shl.b64 %rd15, %rd14, 1; add.u64 %rd16, %rd15, %rd14; shl.b64 %rd17, %rd14, 2;
    mov.f32 %f1, 0f00000000;
    mul.wide.u32 %rd8, %r2, 16;
    add.u64 %rd9, %rd5, %rd8;
    add.u64 %rd10, %rd6, %rd8;
    mov.f32 %f20, 0f00000000; mov.f32 %f21, 0f00000000; mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000;
    mov.f32 %f24, 0f00000000; mov.f32 %f25, 0f00000000; mov.f32 %f26, 0f00000000; mov.f32 %f27, 0f00000000;
    mov.f32 %f28, 0f00000000; mov.f32 %f29, 0f00000000; mov.f32 %f30, 0f00000000; mov.f32 %f31, 0f00000000;
    mov.f32 %f32, 0f00000000; mov.f32 %f33, 0f00000000; mov.f32 %f34, 0f00000000; mov.f32 %f35, 0f00000000;
    mov.f32 %f36, 0f00000000; mov.f32 %f37, 0f00000000; mov.f32 %f38, 0f00000000; mov.f32 %f39, 0f00000000;
    mov.u32 %r11, 0;
SRV4_U2:
    add.u32 %r12, %r11, 2; setp.gt.u32 %p0, %r12, %r10; @%p0 bra SRV4_U1;
    add.u64 %rd18, %rd10, %rd14;
    ld.global.nc.v4.f32 {%f40, %f41, %f42, %f43}, [%rd10+0];
    ld.global.nc.v4.f32 {%f44, %f45, %f46, %f47}, [%rd10+4096];
    ld.global.nc.v4.f32 {%f48, %f49, %f50, %f51}, [%rd10+8192];
    ld.global.nc.v4.f32 {%f52, %f53, %f54, %f55}, [%rd10+12288];
    ld.global.nc.v4.f32 {%f56, %f57, %f58, %f59}, [%rd10+16384];
    ld.global.nc.v4.f32 {%f60, %f61, %f62, %f63}, [%rd18+0];
    ld.global.nc.v4.f32 {%f64, %f65, %f66, %f67}, [%rd18+4096];
    ld.global.nc.v4.f32 {%f68, %f69, %f70, %f71}, [%rd18+8192];
    ld.global.nc.v4.f32 {%f72, %f73, %f74, %f75}, [%rd18+12288];
    ld.global.nc.v4.f32 {%f76, %f77, %f78, %f79}, [%rd18+16384];
    add.f32 %f20, %f20, %f40; add.f32 %f21, %f21, %f41; add.f32 %f22, %f22, %f42; add.f32 %f23, %f23, %f43;
    add.f32 %f24, %f24, %f44; add.f32 %f25, %f25, %f45; add.f32 %f26, %f26, %f46; add.f32 %f27, %f27, %f47;
    add.f32 %f28, %f28, %f48; add.f32 %f29, %f29, %f49; add.f32 %f30, %f30, %f50; add.f32 %f31, %f31, %f51;
    add.f32 %f32, %f32, %f52; add.f32 %f33, %f33, %f53; add.f32 %f34, %f34, %f54; add.f32 %f35, %f35, %f55;
    add.f32 %f36, %f36, %f56; add.f32 %f37, %f37, %f57; add.f32 %f38, %f38, %f58; add.f32 %f39, %f39, %f59;
    add.f32 %f20, %f20, %f60; add.f32 %f21, %f21, %f61; add.f32 %f22, %f22, %f62; add.f32 %f23, %f23, %f63;
    add.f32 %f24, %f24, %f64; add.f32 %f25, %f25, %f65; add.f32 %f26, %f26, %f66; add.f32 %f27, %f27, %f67;
    add.f32 %f28, %f28, %f68; add.f32 %f29, %f29, %f69; add.f32 %f30, %f30, %f70; add.f32 %f31, %f31, %f71;
    add.f32 %f32, %f32, %f72; add.f32 %f33, %f33, %f73; add.f32 %f34, %f34, %f74; add.f32 %f35, %f35, %f75;
    add.f32 %f36, %f36, %f76; add.f32 %f37, %f37, %f77; add.f32 %f38, %f38, %f78; add.f32 %f39, %f39, %f79;
    add.u64 %rd10, %rd10, %rd15; mov.u32 %r11, %r12; bra SRV4_U2;
SRV4_U1:
    setp.ge.u32 %p0, %r11, %r10; @%p0 bra SRV4_Y;
    ld.global.nc.v4.f32 {%f40, %f41, %f42, %f43}, [%rd10+0];
    ld.global.nc.v4.f32 {%f44, %f45, %f46, %f47}, [%rd10+4096];
    ld.global.nc.v4.f32 {%f48, %f49, %f50, %f51}, [%rd10+8192];
    ld.global.nc.v4.f32 {%f52, %f53, %f54, %f55}, [%rd10+12288];
    ld.global.nc.v4.f32 {%f56, %f57, %f58, %f59}, [%rd10+16384];
    add.f32 %f20, %f20, %f40; add.f32 %f21, %f21, %f41; add.f32 %f22, %f22, %f42; add.f32 %f23, %f23, %f43;
    add.f32 %f24, %f24, %f44; add.f32 %f25, %f25, %f45; add.f32 %f26, %f26, %f46; add.f32 %f27, %f27, %f47;
    add.f32 %f28, %f28, %f48; add.f32 %f29, %f29, %f49; add.f32 %f30, %f30, %f50; add.f32 %f31, %f31, %f51;
    add.f32 %f32, %f32, %f52; add.f32 %f33, %f33, %f53; add.f32 %f34, %f34, %f54; add.f32 %f35, %f35, %f55;
    add.f32 %f36, %f36, %f56; add.f32 %f37, %f37, %f57; add.f32 %f38, %f38, %f58; add.f32 %f39, %f39, %f59;
SRV4_Y:
    ld.global.v4.f32 {%f40, %f41, %f42, %f43}, [%rd9+0];
    ld.global.v4.f32 {%f44, %f45, %f46, %f47}, [%rd9+4096];
    ld.global.v4.f32 {%f48, %f49, %f50, %f51}, [%rd9+8192];
    ld.global.v4.f32 {%f52, %f53, %f54, %f55}, [%rd9+12288];
    ld.global.v4.f32 {%f56, %f57, %f58, %f59}, [%rd9+16384];
    add.f32 %f20, %f40, %f20; add.f32 %f21, %f41, %f21; add.f32 %f22, %f42, %f22; add.f32 %f23, %f43, %f23;
    st.global.v4.f32 [%rd9+0], {%f20, %f21, %f22, %f23};
    fma.rn.f32 %f1, %f20, %f20, %f1; fma.rn.f32 %f1, %f21, %f21, %f1; fma.rn.f32 %f1, %f22, %f22, %f1; fma.rn.f32 %f1, %f23, %f23, %f1;
    add.f32 %f24, %f44, %f24; add.f32 %f25, %f45, %f25; add.f32 %f26, %f46, %f26; add.f32 %f27, %f47, %f27;
    st.global.v4.f32 [%rd9+4096], {%f24, %f25, %f26, %f27};
    fma.rn.f32 %f1, %f24, %f24, %f1; fma.rn.f32 %f1, %f25, %f25, %f1; fma.rn.f32 %f1, %f26, %f26, %f1; fma.rn.f32 %f1, %f27, %f27, %f1;
    add.f32 %f28, %f48, %f28; add.f32 %f29, %f49, %f29; add.f32 %f30, %f50, %f30; add.f32 %f31, %f51, %f31;
    st.global.v4.f32 [%rd9+8192], {%f28, %f29, %f30, %f31};
    fma.rn.f32 %f1, %f28, %f28, %f1; fma.rn.f32 %f1, %f29, %f29, %f1; fma.rn.f32 %f1, %f30, %f30, %f1; fma.rn.f32 %f1, %f31, %f31, %f1;
    add.f32 %f32, %f52, %f32; add.f32 %f33, %f53, %f33; add.f32 %f34, %f54, %f34; add.f32 %f35, %f55, %f35;
    st.global.v4.f32 [%rd9+12288], {%f32, %f33, %f34, %f35};
    fma.rn.f32 %f1, %f32, %f32, %f1; fma.rn.f32 %f1, %f33, %f33, %f1; fma.rn.f32 %f1, %f34, %f34, %f1; fma.rn.f32 %f1, %f35, %f35, %f1;
    add.f32 %f36, %f56, %f36; add.f32 %f37, %f57, %f37; add.f32 %f38, %f58, %f38; add.f32 %f39, %f59, %f39;
    st.global.v4.f32 [%rd9+16384], {%f36, %f37, %f38, %f39};
    fma.rn.f32 %f1, %f36, %f36, %f1; fma.rn.f32 %f1, %f37, %f37, %f1; fma.rn.f32 %f1, %f38, %f38, %f1; fma.rn.f32 %f1, %f39, %f39, %f1;
SRV4_RED:
    shfl.sync.bfly.b32 %f10, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    setp.eq.u32 %p1, %r6, 0; @!%p1 bra SRV4_S1;
    mov.u32 %r14, sm_red; shl.b32 %r15, %r7, 2; add.u32 %r14, %r14, %r15;
    st.shared.f32 [%r14], %f1;
SRV4_S1:
    bar.sync 0;
    setp.eq.u32 %p2, %r2, 0; @!%p2 bra SRV4_S2;
    mov.u32 %r14, sm_red;
    ld.shared.v4.f32 {%f11, %f12, %f13, %f14}, [%r14 +  0];
    ld.shared.v4.f32 {%f15, %f16, %f17, %f18}, [%r14 + 16];
    add.f32 %f11, %f11, %f12; add.f32 %f11, %f11, %f13; add.f32 %f11, %f11, %f14;
    add.f32 %f11, %f11, %f15; add.f32 %f11, %f11, %f16; add.f32 %f11, %f11, %f17; add.f32 %f11, %f11, %f18;
    div.rn.f32 %f11, %f11, 0f45A00000;
    add.f32 %f11, %f11, %f0;
    sqrt.rn.f32 %f11, %f11;
    div.rn.f32 %f11, 0f3F800000, %f11;
    st.shared.f32 [%r14], %f11;
SRV4_S2:
    bar.sync 0;
    ld.shared.f32 %f19, [sm_red]; // separate sm_red -> NO 3rd barrier needed!

    and.b32 %r14, %r6,  1; setp.ne.u32 %p0, %r14, 0;
    and.b32 %r14, %r6,  2; setp.ne.u32 %p1, %r14, 0;
    and.b32 %r14, %r6,  4; setp.ne.u32 %p2, %r14, 0;
    and.b32 %r14, %r6,  8; setp.ne.u32 %p3, %r14, 0;
    and.b32 %r14, %r6, 16; setp.ne.u32 %p4, %r14, 0;
    and.b32 %r14, %r7,  1; setp.ne.u32 %p5, %r14, 0;
    and.b32 %r14, %r7,  2; setp.ne.u32 %p6, %r14, 0;
    and.b32 %r14, %r7,  4; setp.ne.u32 %p7, %r14, 0;

    // 32-bit shared addrs: r15 = sm_x + warp*512 + lane*16, r16 = sm_x + lane*16
    mov.u32 %r14, sm_x; shl.b32 %r15, %r7, 9; shl.b32 %r16, %r6, 4;
    add.u32 %r16, %r14, %r16; add.u32 %r15, %r16, %r15;

    // 32-bit sm_q role gather addrs (%r19..%r22) and warp store addr (%r24)
    mov.u32 %r17, sm_q; shl.b32 %r18, %r7, 7; add.u32 %r17, %r17, %r18;
    shl.b32 %r24, %r6, 2; add.u32 %r24, %r17, %r24;
    setp.lt.u32 %p8,  %r6, 16; setp.lt.u32 %p9, %r6, 24; setp.lt.u32 %p10, %r6, 28;
    sub.u32 %r18, %r6, 28;
    add.u32 %r19, %r18, 112; add.u32 %r20, %r18, 116;
    and.b32 %r21, %r18, 1; shl.b32 %r21, %r21, 2; shr.u32 %r22, %r18, 1;
    add.u32 %r21, %r21, %r22; add.u32 %r21, %r21, 120; add.u32 %r22, %r21, 2;
    @!%p10 bra SRV4_RD;
    add.u32 %r19, %r6, 40; add.u32 %r20, %r19, 4; add.u32 %r21, %r19, 8; add.u32 %r22, %r19, 12;
    @!%p9 bra SRV4_RD;
    add.u32 %r19, %r6, 64; add.u32 %r20, %r19, 8; add.u32 %r21, %r19, 16; add.u32 %r22, %r19, 24;
    @!%p8 bra SRV4_RD;
    mov.u32 %r19, %r6; add.u32 %r20, %r6, 16; add.u32 %r21, %r6, 32; add.u32 %r22, %r6, 48;
SRV4_RD:
    add.u32 %r19, %r19, %r17; add.u32 %r20, %r20, %r17; add.u32 %r21, %r21, %r17; add.u32 %r22, %r22, %r17;

    add.u32 %r25, %r9, 7; shr.u32 %r25, %r25, 3;
    shr.u32 %r27, %r1, 3; and.b32 %r28, %r1, 7;
    mad.lo.u32 %r26, %r7, %r25, %r27;
    mul.wide.u32 %rd14, %r26, 1152; add.u64 %rd14, %rd22, %rd14;
    shl.b32 %r26, %r25, 3; mul.wide.u32 %rd15, %r26, 1152;
    mul.wide.u32 %rd16, %r28, 4; add.u64 %rd16, %rd16, 1024;
    // STG.64 offset (only even half-octants (lane & 4) == 0 store v2.u32!)
    shr.u32 %r29, %r6, 3; shl.b32 %r29, %r29, 8;
    and.b32 %r30, %r6, 3; shl.b32 %r31, %r28, 2; add.u32 %r30, %r30, %r31; shl.b32 %r30, %r30, 3;
    add.u32 %r29, %r29, %r30; cvt.u64.u32 %rd17, %r29;
    setp.eq.u32 %p8, %r6, 0;
    and.b32 %r30, %r6, 4; setp.eq.u32 %p10, %r30, 0; // STG.64 active predicate!

    mul.wide.u32 %rd8, %r2, 16;
    add.u64 %rd2, %rd2, %rd8; add.u64 %rd21, %rd21, %rd8;
    add.u64 %rd5, %rd5, %rd8; add.u64 %rd7, %rd7, %rd8;
    // --- chunk 0 (ping=0) ---
    ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd2+0];
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd21+0];
    mul.f32 %f2, %f20, %f19; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f21, %f19; mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f22, %f19; mul.f32 %f4, %f4, %f8;
    mul.f32 %f5, %f23, %f19; mul.f32 %f5, %f5, %f9;
    @%p11 st.global.v4.f32 [%rd7+0], {%f2, %f3, %f4, %f5};
    mul.f32 %f2, %f2, %f10; mul.f32 %f3, %f3, %f11; mul.f32 %f4, %f4, %f12; mul.f32 %f5, %f5, %f13;
    add.f32 %f6, %f2, %f3; sub.f32 %f7, %f2, %f3;
    add.f32 %f8, %f4, %f5; sub.f32 %f9, %f4, %f5;
    add.f32 %f2, %f6, %f8; sub.f32 %f4, %f6, %f8;
    add.f32 %f3, %f7, %f9; sub.f32 %f5, %f7, %f9;
    shfl.sync.bfly.b32 %f14, %f2, 1, 31, 0xffffffff; @!%p0 add.f32 %f2, %f2, %f14; @%p0 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 1, 31, 0xffffffff; @!%p0 add.f32 %f3, %f3, %f14; @%p0 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 1, 31, 0xffffffff; @!%p0 add.f32 %f4, %f4, %f14; @%p0 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 1, 31, 0xffffffff; @!%p0 add.f32 %f5, %f5, %f14; @%p0 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 2, 31, 0xffffffff; @!%p1 add.f32 %f2, %f2, %f14; @%p1 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 2, 31, 0xffffffff; @!%p1 add.f32 %f3, %f3, %f14; @%p1 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 2, 31, 0xffffffff; @!%p1 add.f32 %f4, %f4, %f14; @%p1 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 2, 31, 0xffffffff; @!%p1 add.f32 %f5, %f5, %f14; @%p1 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 4, 31, 0xffffffff; @!%p2 add.f32 %f2, %f2, %f14; @%p2 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 4, 31, 0xffffffff; @!%p2 add.f32 %f3, %f3, %f14; @%p2 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 4, 31, 0xffffffff; @!%p2 add.f32 %f4, %f4, %f14; @%p2 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 4, 31, 0xffffffff; @!%p2 add.f32 %f5, %f5, %f14; @%p2 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 8, 31, 0xffffffff; @!%p3 add.f32 %f2, %f2, %f14; @%p3 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 8, 31, 0xffffffff; @!%p3 add.f32 %f3, %f3, %f14; @%p3 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 8, 31, 0xffffffff; @!%p3 add.f32 %f4, %f4, %f14; @%p3 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 8, 31, 0xffffffff; @!%p3 add.f32 %f5, %f5, %f14; @%p3 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 16, 31, 0xffffffff; @!%p4 add.f32 %f2, %f2, %f14; @%p4 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 16, 31, 0xffffffff; @!%p4 add.f32 %f3, %f3, %f14; @%p4 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 16, 31, 0xffffffff; @!%p4 add.f32 %f4, %f4, %f14; @%p4 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 16, 31, 0xffffffff; @!%p4 add.f32 %f5, %f5, %f14; @%p4 sub.f32 %f5, %f14, %f5;
    st.shared.v4.f32 [%r15 + 0], {%f2, %f3, %f4, %f5};
    bar.sync 0;
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%r16 + 0];
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 512];
    @!%p5 add.f32 %f2, %f2, %f6; @!%p5 add.f32 %f3, %f3, %f7; @!%p5 add.f32 %f4, %f4, %f8; @!%p5 add.f32 %f5, %f5, %f9;
    @%p5  sub.f32 %f2, %f2, %f6; @%p5  sub.f32 %f3, %f3, %f7; @%p5  sub.f32 %f4, %f4, %f8; @%p5  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 1024];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 1536];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    @!%p6 add.f32 %f2, %f2, %f6; @!%p6 add.f32 %f3, %f3, %f7; @!%p6 add.f32 %f4, %f4, %f8; @!%p6 add.f32 %f5, %f5, %f9;
    @%p6  sub.f32 %f2, %f2, %f6; @%p6  sub.f32 %f3, %f3, %f7; @%p6  sub.f32 %f4, %f4, %f8; @%p6  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 2048];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 2560];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 3072];
    ld.shared.v4.f32 {%f14, %f15, %f16, %f17}, [%r16 + 3584];
    @!%p5 add.f32 %f10, %f10, %f14; @!%p5 add.f32 %f11, %f11, %f15; @!%p5 add.f32 %f12, %f12, %f16; @!%p5 add.f32 %f13, %f13, %f17;
    @%p5  sub.f32 %f10, %f10, %f14; @%p5  sub.f32 %f11, %f11, %f15; @%p5  sub.f32 %f12, %f12, %f16; @%p5  sub.f32 %f13, %f13, %f17;
    @!%p6 add.f32 %f6, %f6, %f10; @!%p6 add.f32 %f7, %f7, %f11; @!%p6 add.f32 %f8, %f8, %f12; @!%p6 add.f32 %f9, %f9, %f13;
    @%p6  sub.f32 %f6, %f6, %f10; @%p6  sub.f32 %f7, %f7, %f11; @%p6  sub.f32 %f8, %f8, %f12; @%p6  sub.f32 %f9, %f9, %f13;
    @!%p7 add.f32 %f2, %f2, %f6; @!%p7 add.f32 %f3, %f3, %f7; @!%p7 add.f32 %f4, %f4, %f8; @!%p7 add.f32 %f5, %f5, %f9;
    @%p7  sub.f32 %f2, %f2, %f6; @%p7  sub.f32 %f3, %f3, %f7; @%p7  sub.f32 %f4, %f4, %f8; @%p7  sub.f32 %f5, %f5, %f9;
    mul.f32 %f2, %f2, 0f3D000000; mul.f32 %f3, %f3, 0f3D000000; mul.f32 %f4, %f4, 0f3D000000; mul.f32 %f5, %f5, 0f3D000000;
    abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;
    abs.f32 %f7, %f4; max.f32 %f6, %f6, %f7; abs.f32 %f7, %f5; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 16, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  8, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  4, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  2, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  1, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    div.rn.f32 %f8, %f6, 0f42FE0000;
    setp.gt.f32 %p9, %f6, 0f00000000; mov.f32 %f9, 0f00000000; @%p9 div.rn.f32 %f9, 0f42FE0000, %f6;
    mul.f32 %f10, %f2, %f9; cvt.rni.s32.f32 %rs0, %f10; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; and.b32 %r29, %rs0, 255;
    mul.f32 %f10, %f3, %f9; cvt.rni.s32.f32 %rs1, %f10; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127; and.b32 %r30, %rs1, 255; shl.b32 %r30, %r30, 8; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f4, %f9; cvt.rni.s32.f32 %rs2, %f10; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127; and.b32 %r30, %rs2, 255; shl.b32 %r30, %r30, 16; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f5, %f9; cvt.rni.s32.f32 %rs3, %f10; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127; shl.b32 %r30, %rs3, 24; or.b32 %r29, %r29, %r30;
    st.shared.u32 [%r24], %r29;
    bar.warp.sync 0xffffffff;
    ld.shared.u8 %r29, [%r19];
    ld.shared.u8 %r30, [%r20]; shl.b32 %r30, %r30, 8;  or.b32 %r29, %r29, %r30;
    ld.shared.u8 %r31, [%r21]; shl.b32 %r31, %r31, 16; or.b32 %r29, %r29, %r31;
    ld.shared.u8 %r32, [%r22]; shl.b32 %r32, %r32, 24; or.b32 %r29, %r29, %r32;
    shfl.sync.bfly.b32 %r30, %r29, 4, 31, 0xffffffff;
    add.u64 %rd20, %rd14, %rd16; @%p8 st.global.f32 [%rd20], %f8;
    add.u64 %rd20, %rd14, %rd17; @%p10 st.global.v2.u32 [%rd20], {%r29, %r30};
    add.u64 %rd14, %rd14, %rd15;
    // --- chunk 1 (ping=4096) ---
    ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd2+4096];
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd21+4096];
    mul.f32 %f2, %f24, %f19; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f25, %f19; mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f26, %f19; mul.f32 %f4, %f4, %f8;
    mul.f32 %f5, %f27, %f19; mul.f32 %f5, %f5, %f9;
    @%p11 st.global.v4.f32 [%rd7+4096], {%f2, %f3, %f4, %f5};
    mul.f32 %f2, %f2, %f10; mul.f32 %f3, %f3, %f11; mul.f32 %f4, %f4, %f12; mul.f32 %f5, %f5, %f13;
    add.f32 %f6, %f2, %f3; sub.f32 %f7, %f2, %f3;
    add.f32 %f8, %f4, %f5; sub.f32 %f9, %f4, %f5;
    add.f32 %f2, %f6, %f8; sub.f32 %f4, %f6, %f8;
    add.f32 %f3, %f7, %f9; sub.f32 %f5, %f7, %f9;
    shfl.sync.bfly.b32 %f14, %f2, 1, 31, 0xffffffff; @!%p0 add.f32 %f2, %f2, %f14; @%p0 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 1, 31, 0xffffffff; @!%p0 add.f32 %f3, %f3, %f14; @%p0 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 1, 31, 0xffffffff; @!%p0 add.f32 %f4, %f4, %f14; @%p0 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 1, 31, 0xffffffff; @!%p0 add.f32 %f5, %f5, %f14; @%p0 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 2, 31, 0xffffffff; @!%p1 add.f32 %f2, %f2, %f14; @%p1 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 2, 31, 0xffffffff; @!%p1 add.f32 %f3, %f3, %f14; @%p1 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 2, 31, 0xffffffff; @!%p1 add.f32 %f4, %f4, %f14; @%p1 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 2, 31, 0xffffffff; @!%p1 add.f32 %f5, %f5, %f14; @%p1 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 4, 31, 0xffffffff; @!%p2 add.f32 %f2, %f2, %f14; @%p2 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 4, 31, 0xffffffff; @!%p2 add.f32 %f3, %f3, %f14; @%p2 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 4, 31, 0xffffffff; @!%p2 add.f32 %f4, %f4, %f14; @%p2 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 4, 31, 0xffffffff; @!%p2 add.f32 %f5, %f5, %f14; @%p2 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 8, 31, 0xffffffff; @!%p3 add.f32 %f2, %f2, %f14; @%p3 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 8, 31, 0xffffffff; @!%p3 add.f32 %f3, %f3, %f14; @%p3 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 8, 31, 0xffffffff; @!%p3 add.f32 %f4, %f4, %f14; @%p3 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 8, 31, 0xffffffff; @!%p3 add.f32 %f5, %f5, %f14; @%p3 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 16, 31, 0xffffffff; @!%p4 add.f32 %f2, %f2, %f14; @%p4 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 16, 31, 0xffffffff; @!%p4 add.f32 %f3, %f3, %f14; @%p4 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 16, 31, 0xffffffff; @!%p4 add.f32 %f4, %f4, %f14; @%p4 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 16, 31, 0xffffffff; @!%p4 add.f32 %f5, %f5, %f14; @%p4 sub.f32 %f5, %f14, %f5;
    st.shared.v4.f32 [%r15 + 4096], {%f2, %f3, %f4, %f5};
    bar.sync 0;
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%r16 + 4096];
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 4608];
    @!%p5 add.f32 %f2, %f2, %f6; @!%p5 add.f32 %f3, %f3, %f7; @!%p5 add.f32 %f4, %f4, %f8; @!%p5 add.f32 %f5, %f5, %f9;
    @%p5  sub.f32 %f2, %f2, %f6; @%p5  sub.f32 %f3, %f3, %f7; @%p5  sub.f32 %f4, %f4, %f8; @%p5  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 5120];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 5632];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    @!%p6 add.f32 %f2, %f2, %f6; @!%p6 add.f32 %f3, %f3, %f7; @!%p6 add.f32 %f4, %f4, %f8; @!%p6 add.f32 %f5, %f5, %f9;
    @%p6  sub.f32 %f2, %f2, %f6; @%p6  sub.f32 %f3, %f3, %f7; @%p6  sub.f32 %f4, %f4, %f8; @%p6  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 6144];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 6656];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 7168];
    ld.shared.v4.f32 {%f14, %f15, %f16, %f17}, [%r16 + 7680];
    @!%p5 add.f32 %f10, %f10, %f14; @!%p5 add.f32 %f11, %f11, %f15; @!%p5 add.f32 %f12, %f12, %f16; @!%p5 add.f32 %f13, %f13, %f17;
    @%p5  sub.f32 %f10, %f10, %f14; @%p5  sub.f32 %f11, %f11, %f15; @%p5  sub.f32 %f12, %f12, %f16; @%p5  sub.f32 %f13, %f13, %f17;
    @!%p6 add.f32 %f6, %f6, %f10; @!%p6 add.f32 %f7, %f7, %f11; @!%p6 add.f32 %f8, %f8, %f12; @!%p6 add.f32 %f9, %f9, %f13;
    @%p6  sub.f32 %f6, %f6, %f10; @%p6  sub.f32 %f7, %f7, %f11; @%p6  sub.f32 %f8, %f8, %f12; @%p6  sub.f32 %f9, %f9, %f13;
    @!%p7 add.f32 %f2, %f2, %f6; @!%p7 add.f32 %f3, %f3, %f7; @!%p7 add.f32 %f4, %f4, %f8; @!%p7 add.f32 %f5, %f5, %f9;
    @%p7  sub.f32 %f2, %f2, %f6; @%p7  sub.f32 %f3, %f3, %f7; @%p7  sub.f32 %f4, %f4, %f8; @%p7  sub.f32 %f5, %f5, %f9;
    mul.f32 %f2, %f2, 0f3D000000; mul.f32 %f3, %f3, 0f3D000000; mul.f32 %f4, %f4, 0f3D000000; mul.f32 %f5, %f5, 0f3D000000;
    abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;
    abs.f32 %f7, %f4; max.f32 %f6, %f6, %f7; abs.f32 %f7, %f5; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 16, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  8, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  4, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  2, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  1, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    div.rn.f32 %f8, %f6, 0f42FE0000;
    setp.gt.f32 %p9, %f6, 0f00000000; mov.f32 %f9, 0f00000000; @%p9 div.rn.f32 %f9, 0f42FE0000, %f6;
    mul.f32 %f10, %f2, %f9; cvt.rni.s32.f32 %rs0, %f10; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; and.b32 %r29, %rs0, 255;
    mul.f32 %f10, %f3, %f9; cvt.rni.s32.f32 %rs1, %f10; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127; and.b32 %r30, %rs1, 255; shl.b32 %r30, %r30, 8; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f4, %f9; cvt.rni.s32.f32 %rs2, %f10; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127; and.b32 %r30, %rs2, 255; shl.b32 %r30, %r30, 16; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f5, %f9; cvt.rni.s32.f32 %rs3, %f10; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127; shl.b32 %r30, %rs3, 24; or.b32 %r29, %r29, %r30;
    st.shared.u32 [%r24], %r29;
    bar.warp.sync 0xffffffff;
    ld.shared.u8 %r29, [%r19];
    ld.shared.u8 %r30, [%r20]; shl.b32 %r30, %r30, 8;  or.b32 %r29, %r29, %r30;
    ld.shared.u8 %r31, [%r21]; shl.b32 %r31, %r31, 16; or.b32 %r29, %r29, %r31;
    ld.shared.u8 %r32, [%r22]; shl.b32 %r32, %r32, 24; or.b32 %r29, %r29, %r32;
    shfl.sync.bfly.b32 %r30, %r29, 4, 31, 0xffffffff;
    add.u64 %rd20, %rd14, %rd16; @%p8 st.global.f32 [%rd20], %f8;
    add.u64 %rd20, %rd14, %rd17; @%p10 st.global.v2.u32 [%rd20], {%r29, %r30};
    add.u64 %rd14, %rd14, %rd15;
    // --- chunk 2 (ping=0) ---
    ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd2+8192];
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd21+8192];
    mul.f32 %f2, %f28, %f19; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f29, %f19; mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f30, %f19; mul.f32 %f4, %f4, %f8;
    mul.f32 %f5, %f31, %f19; mul.f32 %f5, %f5, %f9;
    @%p11 st.global.v4.f32 [%rd7+8192], {%f2, %f3, %f4, %f5};
    mul.f32 %f2, %f2, %f10; mul.f32 %f3, %f3, %f11; mul.f32 %f4, %f4, %f12; mul.f32 %f5, %f5, %f13;
    add.f32 %f6, %f2, %f3; sub.f32 %f7, %f2, %f3;
    add.f32 %f8, %f4, %f5; sub.f32 %f9, %f4, %f5;
    add.f32 %f2, %f6, %f8; sub.f32 %f4, %f6, %f8;
    add.f32 %f3, %f7, %f9; sub.f32 %f5, %f7, %f9;
    shfl.sync.bfly.b32 %f14, %f2, 1, 31, 0xffffffff; @!%p0 add.f32 %f2, %f2, %f14; @%p0 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 1, 31, 0xffffffff; @!%p0 add.f32 %f3, %f3, %f14; @%p0 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 1, 31, 0xffffffff; @!%p0 add.f32 %f4, %f4, %f14; @%p0 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 1, 31, 0xffffffff; @!%p0 add.f32 %f5, %f5, %f14; @%p0 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 2, 31, 0xffffffff; @!%p1 add.f32 %f2, %f2, %f14; @%p1 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 2, 31, 0xffffffff; @!%p1 add.f32 %f3, %f3, %f14; @%p1 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 2, 31, 0xffffffff; @!%p1 add.f32 %f4, %f4, %f14; @%p1 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 2, 31, 0xffffffff; @!%p1 add.f32 %f5, %f5, %f14; @%p1 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 4, 31, 0xffffffff; @!%p2 add.f32 %f2, %f2, %f14; @%p2 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 4, 31, 0xffffffff; @!%p2 add.f32 %f3, %f3, %f14; @%p2 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 4, 31, 0xffffffff; @!%p2 add.f32 %f4, %f4, %f14; @%p2 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 4, 31, 0xffffffff; @!%p2 add.f32 %f5, %f5, %f14; @%p2 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 8, 31, 0xffffffff; @!%p3 add.f32 %f2, %f2, %f14; @%p3 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 8, 31, 0xffffffff; @!%p3 add.f32 %f3, %f3, %f14; @%p3 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 8, 31, 0xffffffff; @!%p3 add.f32 %f4, %f4, %f14; @%p3 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 8, 31, 0xffffffff; @!%p3 add.f32 %f5, %f5, %f14; @%p3 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 16, 31, 0xffffffff; @!%p4 add.f32 %f2, %f2, %f14; @%p4 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 16, 31, 0xffffffff; @!%p4 add.f32 %f3, %f3, %f14; @%p4 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 16, 31, 0xffffffff; @!%p4 add.f32 %f4, %f4, %f14; @%p4 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 16, 31, 0xffffffff; @!%p4 add.f32 %f5, %f5, %f14; @%p4 sub.f32 %f5, %f14, %f5;
    st.shared.v4.f32 [%r15 + 0], {%f2, %f3, %f4, %f5};
    bar.sync 0;
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%r16 + 0];
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 512];
    @!%p5 add.f32 %f2, %f2, %f6; @!%p5 add.f32 %f3, %f3, %f7; @!%p5 add.f32 %f4, %f4, %f8; @!%p5 add.f32 %f5, %f5, %f9;
    @%p5  sub.f32 %f2, %f2, %f6; @%p5  sub.f32 %f3, %f3, %f7; @%p5  sub.f32 %f4, %f4, %f8; @%p5  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 1024];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 1536];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    @!%p6 add.f32 %f2, %f2, %f6; @!%p6 add.f32 %f3, %f3, %f7; @!%p6 add.f32 %f4, %f4, %f8; @!%p6 add.f32 %f5, %f5, %f9;
    @%p6  sub.f32 %f2, %f2, %f6; @%p6  sub.f32 %f3, %f3, %f7; @%p6  sub.f32 %f4, %f4, %f8; @%p6  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 2048];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 2560];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 3072];
    ld.shared.v4.f32 {%f14, %f15, %f16, %f17}, [%r16 + 3584];
    @!%p5 add.f32 %f10, %f10, %f14; @!%p5 add.f32 %f11, %f11, %f15; @!%p5 add.f32 %f12, %f12, %f16; @!%p5 add.f32 %f13, %f13, %f17;
    @%p5  sub.f32 %f10, %f10, %f14; @%p5  sub.f32 %f11, %f11, %f15; @%p5  sub.f32 %f12, %f12, %f16; @%p5  sub.f32 %f13, %f13, %f17;
    @!%p6 add.f32 %f6, %f6, %f10; @!%p6 add.f32 %f7, %f7, %f11; @!%p6 add.f32 %f8, %f8, %f12; @!%p6 add.f32 %f9, %f9, %f13;
    @%p6  sub.f32 %f6, %f6, %f10; @%p6  sub.f32 %f7, %f7, %f11; @%p6  sub.f32 %f8, %f8, %f12; @%p6  sub.f32 %f9, %f9, %f13;
    @!%p7 add.f32 %f2, %f2, %f6; @!%p7 add.f32 %f3, %f3, %f7; @!%p7 add.f32 %f4, %f4, %f8; @!%p7 add.f32 %f5, %f5, %f9;
    @%p7  sub.f32 %f2, %f2, %f6; @%p7  sub.f32 %f3, %f3, %f7; @%p7  sub.f32 %f4, %f4, %f8; @%p7  sub.f32 %f5, %f5, %f9;
    mul.f32 %f2, %f2, 0f3D000000; mul.f32 %f3, %f3, 0f3D000000; mul.f32 %f4, %f4, 0f3D000000; mul.f32 %f5, %f5, 0f3D000000;
    abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;
    abs.f32 %f7, %f4; max.f32 %f6, %f6, %f7; abs.f32 %f7, %f5; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 16, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  8, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  4, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  2, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  1, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    div.rn.f32 %f8, %f6, 0f42FE0000;
    setp.gt.f32 %p9, %f6, 0f00000000; mov.f32 %f9, 0f00000000; @%p9 div.rn.f32 %f9, 0f42FE0000, %f6;
    mul.f32 %f10, %f2, %f9; cvt.rni.s32.f32 %rs0, %f10; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; and.b32 %r29, %rs0, 255;
    mul.f32 %f10, %f3, %f9; cvt.rni.s32.f32 %rs1, %f10; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127; and.b32 %r30, %rs1, 255; shl.b32 %r30, %r30, 8; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f4, %f9; cvt.rni.s32.f32 %rs2, %f10; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127; and.b32 %r30, %rs2, 255; shl.b32 %r30, %r30, 16; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f5, %f9; cvt.rni.s32.f32 %rs3, %f10; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127; shl.b32 %r30, %rs3, 24; or.b32 %r29, %r29, %r30;
    st.shared.u32 [%r24], %r29;
    bar.warp.sync 0xffffffff;
    ld.shared.u8 %r29, [%r19];
    ld.shared.u8 %r30, [%r20]; shl.b32 %r30, %r30, 8;  or.b32 %r29, %r29, %r30;
    ld.shared.u8 %r31, [%r21]; shl.b32 %r31, %r31, 16; or.b32 %r29, %r29, %r31;
    ld.shared.u8 %r32, [%r22]; shl.b32 %r32, %r32, 24; or.b32 %r29, %r29, %r32;
    shfl.sync.bfly.b32 %r30, %r29, 4, 31, 0xffffffff;
    add.u64 %rd20, %rd14, %rd16; @%p8 st.global.f32 [%rd20], %f8;
    add.u64 %rd20, %rd14, %rd17; @%p10 st.global.v2.u32 [%rd20], {%r29, %r30};
    add.u64 %rd14, %rd14, %rd15;
    // --- chunk 3 (ping=4096) ---
    ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd2+12288];
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd21+12288];
    mul.f32 %f2, %f32, %f19; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f33, %f19; mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f34, %f19; mul.f32 %f4, %f4, %f8;
    mul.f32 %f5, %f35, %f19; mul.f32 %f5, %f5, %f9;
    @%p11 st.global.v4.f32 [%rd7+12288], {%f2, %f3, %f4, %f5};
    mul.f32 %f2, %f2, %f10; mul.f32 %f3, %f3, %f11; mul.f32 %f4, %f4, %f12; mul.f32 %f5, %f5, %f13;
    add.f32 %f6, %f2, %f3; sub.f32 %f7, %f2, %f3;
    add.f32 %f8, %f4, %f5; sub.f32 %f9, %f4, %f5;
    add.f32 %f2, %f6, %f8; sub.f32 %f4, %f6, %f8;
    add.f32 %f3, %f7, %f9; sub.f32 %f5, %f7, %f9;
    shfl.sync.bfly.b32 %f14, %f2, 1, 31, 0xffffffff; @!%p0 add.f32 %f2, %f2, %f14; @%p0 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 1, 31, 0xffffffff; @!%p0 add.f32 %f3, %f3, %f14; @%p0 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 1, 31, 0xffffffff; @!%p0 add.f32 %f4, %f4, %f14; @%p0 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 1, 31, 0xffffffff; @!%p0 add.f32 %f5, %f5, %f14; @%p0 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 2, 31, 0xffffffff; @!%p1 add.f32 %f2, %f2, %f14; @%p1 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 2, 31, 0xffffffff; @!%p1 add.f32 %f3, %f3, %f14; @%p1 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 2, 31, 0xffffffff; @!%p1 add.f32 %f4, %f4, %f14; @%p1 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 2, 31, 0xffffffff; @!%p1 add.f32 %f5, %f5, %f14; @%p1 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 4, 31, 0xffffffff; @!%p2 add.f32 %f2, %f2, %f14; @%p2 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 4, 31, 0xffffffff; @!%p2 add.f32 %f3, %f3, %f14; @%p2 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 4, 31, 0xffffffff; @!%p2 add.f32 %f4, %f4, %f14; @%p2 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 4, 31, 0xffffffff; @!%p2 add.f32 %f5, %f5, %f14; @%p2 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 8, 31, 0xffffffff; @!%p3 add.f32 %f2, %f2, %f14; @%p3 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 8, 31, 0xffffffff; @!%p3 add.f32 %f3, %f3, %f14; @%p3 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 8, 31, 0xffffffff; @!%p3 add.f32 %f4, %f4, %f14; @%p3 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 8, 31, 0xffffffff; @!%p3 add.f32 %f5, %f5, %f14; @%p3 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 16, 31, 0xffffffff; @!%p4 add.f32 %f2, %f2, %f14; @%p4 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 16, 31, 0xffffffff; @!%p4 add.f32 %f3, %f3, %f14; @%p4 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 16, 31, 0xffffffff; @!%p4 add.f32 %f4, %f4, %f14; @%p4 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 16, 31, 0xffffffff; @!%p4 add.f32 %f5, %f5, %f14; @%p4 sub.f32 %f5, %f14, %f5;
    st.shared.v4.f32 [%r15 + 4096], {%f2, %f3, %f4, %f5};
    bar.sync 0;
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%r16 + 4096];
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 4608];
    @!%p5 add.f32 %f2, %f2, %f6; @!%p5 add.f32 %f3, %f3, %f7; @!%p5 add.f32 %f4, %f4, %f8; @!%p5 add.f32 %f5, %f5, %f9;
    @%p5  sub.f32 %f2, %f2, %f6; @%p5  sub.f32 %f3, %f3, %f7; @%p5  sub.f32 %f4, %f4, %f8; @%p5  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 5120];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 5632];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    @!%p6 add.f32 %f2, %f2, %f6; @!%p6 add.f32 %f3, %f3, %f7; @!%p6 add.f32 %f4, %f4, %f8; @!%p6 add.f32 %f5, %f5, %f9;
    @%p6  sub.f32 %f2, %f2, %f6; @%p6  sub.f32 %f3, %f3, %f7; @%p6  sub.f32 %f4, %f4, %f8; @%p6  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 6144];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 6656];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 7168];
    ld.shared.v4.f32 {%f14, %f15, %f16, %f17}, [%r16 + 7680];
    @!%p5 add.f32 %f10, %f10, %f14; @!%p5 add.f32 %f11, %f11, %f15; @!%p5 add.f32 %f12, %f12, %f16; @!%p5 add.f32 %f13, %f13, %f17;
    @%p5  sub.f32 %f10, %f10, %f14; @%p5  sub.f32 %f11, %f11, %f15; @%p5  sub.f32 %f12, %f12, %f16; @%p5  sub.f32 %f13, %f13, %f17;
    @!%p6 add.f32 %f6, %f6, %f10; @!%p6 add.f32 %f7, %f7, %f11; @!%p6 add.f32 %f8, %f8, %f12; @!%p6 add.f32 %f9, %f9, %f13;
    @%p6  sub.f32 %f6, %f6, %f10; @%p6  sub.f32 %f7, %f7, %f11; @%p6  sub.f32 %f8, %f8, %f12; @%p6  sub.f32 %f9, %f9, %f13;
    @!%p7 add.f32 %f2, %f2, %f6; @!%p7 add.f32 %f3, %f3, %f7; @!%p7 add.f32 %f4, %f4, %f8; @!%p7 add.f32 %f5, %f5, %f9;
    @%p7  sub.f32 %f2, %f2, %f6; @%p7  sub.f32 %f3, %f3, %f7; @%p7  sub.f32 %f4, %f4, %f8; @%p7  sub.f32 %f5, %f5, %f9;
    mul.f32 %f2, %f2, 0f3D000000; mul.f32 %f3, %f3, 0f3D000000; mul.f32 %f4, %f4, 0f3D000000; mul.f32 %f5, %f5, 0f3D000000;
    abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;
    abs.f32 %f7, %f4; max.f32 %f6, %f6, %f7; abs.f32 %f7, %f5; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 16, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  8, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  4, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  2, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  1, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    div.rn.f32 %f8, %f6, 0f42FE0000;
    setp.gt.f32 %p9, %f6, 0f00000000; mov.f32 %f9, 0f00000000; @%p9 div.rn.f32 %f9, 0f42FE0000, %f6;
    mul.f32 %f10, %f2, %f9; cvt.rni.s32.f32 %rs0, %f10; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; and.b32 %r29, %rs0, 255;
    mul.f32 %f10, %f3, %f9; cvt.rni.s32.f32 %rs1, %f10; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127; and.b32 %r30, %rs1, 255; shl.b32 %r30, %r30, 8; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f4, %f9; cvt.rni.s32.f32 %rs2, %f10; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127; and.b32 %r30, %rs2, 255; shl.b32 %r30, %r30, 16; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f5, %f9; cvt.rni.s32.f32 %rs3, %f10; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127; shl.b32 %r30, %rs3, 24; or.b32 %r29, %r29, %r30;
    st.shared.u32 [%r24], %r29;
    bar.warp.sync 0xffffffff;
    ld.shared.u8 %r29, [%r19];
    ld.shared.u8 %r30, [%r20]; shl.b32 %r30, %r30, 8;  or.b32 %r29, %r29, %r30;
    ld.shared.u8 %r31, [%r21]; shl.b32 %r31, %r31, 16; or.b32 %r29, %r29, %r31;
    ld.shared.u8 %r32, [%r22]; shl.b32 %r32, %r32, 24; or.b32 %r29, %r29, %r32;
    shfl.sync.bfly.b32 %r30, %r29, 4, 31, 0xffffffff;
    add.u64 %rd20, %rd14, %rd16; @%p8 st.global.f32 [%rd20], %f8;
    add.u64 %rd20, %rd14, %rd17; @%p10 st.global.v2.u32 [%rd20], {%r29, %r30};
    add.u64 %rd14, %rd14, %rd15;
    // --- chunk 4 (ping=0) ---
    ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd2+16384];
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd21+16384];
    mul.f32 %f2, %f36, %f19; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f37, %f19; mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f38, %f19; mul.f32 %f4, %f4, %f8;
    mul.f32 %f5, %f39, %f19; mul.f32 %f5, %f5, %f9;
    @%p11 st.global.v4.f32 [%rd7+16384], {%f2, %f3, %f4, %f5};
    mul.f32 %f2, %f2, %f10; mul.f32 %f3, %f3, %f11; mul.f32 %f4, %f4, %f12; mul.f32 %f5, %f5, %f13;
    add.f32 %f6, %f2, %f3; sub.f32 %f7, %f2, %f3;
    add.f32 %f8, %f4, %f5; sub.f32 %f9, %f4, %f5;
    add.f32 %f2, %f6, %f8; sub.f32 %f4, %f6, %f8;
    add.f32 %f3, %f7, %f9; sub.f32 %f5, %f7, %f9;
    shfl.sync.bfly.b32 %f14, %f2, 1, 31, 0xffffffff; @!%p0 add.f32 %f2, %f2, %f14; @%p0 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 1, 31, 0xffffffff; @!%p0 add.f32 %f3, %f3, %f14; @%p0 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 1, 31, 0xffffffff; @!%p0 add.f32 %f4, %f4, %f14; @%p0 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 1, 31, 0xffffffff; @!%p0 add.f32 %f5, %f5, %f14; @%p0 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 2, 31, 0xffffffff; @!%p1 add.f32 %f2, %f2, %f14; @%p1 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 2, 31, 0xffffffff; @!%p1 add.f32 %f3, %f3, %f14; @%p1 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 2, 31, 0xffffffff; @!%p1 add.f32 %f4, %f4, %f14; @%p1 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 2, 31, 0xffffffff; @!%p1 add.f32 %f5, %f5, %f14; @%p1 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 4, 31, 0xffffffff; @!%p2 add.f32 %f2, %f2, %f14; @%p2 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 4, 31, 0xffffffff; @!%p2 add.f32 %f3, %f3, %f14; @%p2 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 4, 31, 0xffffffff; @!%p2 add.f32 %f4, %f4, %f14; @%p2 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 4, 31, 0xffffffff; @!%p2 add.f32 %f5, %f5, %f14; @%p2 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 8, 31, 0xffffffff; @!%p3 add.f32 %f2, %f2, %f14; @%p3 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 8, 31, 0xffffffff; @!%p3 add.f32 %f3, %f3, %f14; @%p3 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 8, 31, 0xffffffff; @!%p3 add.f32 %f4, %f4, %f14; @%p3 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 8, 31, 0xffffffff; @!%p3 add.f32 %f5, %f5, %f14; @%p3 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 16, 31, 0xffffffff; @!%p4 add.f32 %f2, %f2, %f14; @%p4 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 16, 31, 0xffffffff; @!%p4 add.f32 %f3, %f3, %f14; @%p4 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 16, 31, 0xffffffff; @!%p4 add.f32 %f4, %f4, %f14; @%p4 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 16, 31, 0xffffffff; @!%p4 add.f32 %f5, %f5, %f14; @%p4 sub.f32 %f5, %f14, %f5;
    st.shared.v4.f32 [%r15 + 0], {%f2, %f3, %f4, %f5};
    bar.sync 0;
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%r16 + 0];
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 512];
    @!%p5 add.f32 %f2, %f2, %f6; @!%p5 add.f32 %f3, %f3, %f7; @!%p5 add.f32 %f4, %f4, %f8; @!%p5 add.f32 %f5, %f5, %f9;
    @%p5  sub.f32 %f2, %f2, %f6; @%p5  sub.f32 %f3, %f3, %f7; @%p5  sub.f32 %f4, %f4, %f8; @%p5  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 1024];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 1536];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    @!%p6 add.f32 %f2, %f2, %f6; @!%p6 add.f32 %f3, %f3, %f7; @!%p6 add.f32 %f4, %f4, %f8; @!%p6 add.f32 %f5, %f5, %f9;
    @%p6  sub.f32 %f2, %f2, %f6; @%p6  sub.f32 %f3, %f3, %f7; @%p6  sub.f32 %f4, %f4, %f8; @%p6  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 2048];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 2560];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 3072];
    ld.shared.v4.f32 {%f14, %f15, %f16, %f17}, [%r16 + 3584];
    @!%p5 add.f32 %f10, %f10, %f14; @!%p5 add.f32 %f11, %f11, %f15; @!%p5 add.f32 %f12, %f12, %f16; @!%p5 add.f32 %f13, %f13, %f17;
    @%p5  sub.f32 %f10, %f10, %f14; @%p5  sub.f32 %f11, %f11, %f15; @%p5  sub.f32 %f12, %f12, %f16; @%p5  sub.f32 %f13, %f13, %f17;
    @!%p6 add.f32 %f6, %f6, %f10; @!%p6 add.f32 %f7, %f7, %f11; @!%p6 add.f32 %f8, %f8, %f12; @!%p6 add.f32 %f9, %f9, %f13;
    @%p6  sub.f32 %f6, %f6, %f10; @%p6  sub.f32 %f7, %f7, %f11; @%p6  sub.f32 %f8, %f8, %f12; @%p6  sub.f32 %f9, %f9, %f13;
    @!%p7 add.f32 %f2, %f2, %f6; @!%p7 add.f32 %f3, %f3, %f7; @!%p7 add.f32 %f4, %f4, %f8; @!%p7 add.f32 %f5, %f5, %f9;
    @%p7  sub.f32 %f2, %f2, %f6; @%p7  sub.f32 %f3, %f3, %f7; @%p7  sub.f32 %f4, %f4, %f8; @%p7  sub.f32 %f5, %f5, %f9;
    mul.f32 %f2, %f2, 0f3D000000; mul.f32 %f3, %f3, 0f3D000000; mul.f32 %f4, %f4, 0f3D000000; mul.f32 %f5, %f5, 0f3D000000;
    abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;
    abs.f32 %f7, %f4; max.f32 %f6, %f6, %f7; abs.f32 %f7, %f5; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 16, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  8, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  4, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  2, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  1, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    div.rn.f32 %f8, %f6, 0f42FE0000;
    setp.gt.f32 %p9, %f6, 0f00000000; mov.f32 %f9, 0f00000000; @%p9 div.rn.f32 %f9, 0f42FE0000, %f6;
    mul.f32 %f10, %f2, %f9; cvt.rni.s32.f32 %rs0, %f10; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; and.b32 %r29, %rs0, 255;
    mul.f32 %f10, %f3, %f9; cvt.rni.s32.f32 %rs1, %f10; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127; and.b32 %r30, %rs1, 255; shl.b32 %r30, %r30, 8; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f4, %f9; cvt.rni.s32.f32 %rs2, %f10; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127; and.b32 %r30, %rs2, 255; shl.b32 %r30, %r30, 16; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f5, %f9; cvt.rni.s32.f32 %rs3, %f10; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127; shl.b32 %r30, %rs3, 24; or.b32 %r29, %r29, %r30;
    st.shared.u32 [%r24], %r29;
    bar.warp.sync 0xffffffff;
    ld.shared.u8 %r29, [%r19];
    ld.shared.u8 %r30, [%r20]; shl.b32 %r30, %r30, 8;  or.b32 %r29, %r29, %r30;
    ld.shared.u8 %r31, [%r21]; shl.b32 %r31, %r31, 16; or.b32 %r29, %r29, %r31;
    ld.shared.u8 %r32, [%r22]; shl.b32 %r32, %r32, 24; or.b32 %r29, %r29, %r32;
    shfl.sync.bfly.b32 %r30, %r29, 4, 31, 0xffffffff;
    add.u64 %rd20, %rd14, %rd16; @%p8 st.global.f32 [%rd20], %f8;
    add.u64 %rd20, %rd14, %rd17; @%p10 st.global.v2.u32 [%rd20], {%r29, %r30};
    ret;
}

// -----------------------------------------------------------------------------
// 28. bonsai_splitk_add_rmsnorm_fwht_low_f32 (dim == 5120, low-reg for B>128)
//     4-slice unrolled Split-K reduce + residual add + RMSNorm + optional norm_x
//     store + FWHT_1024 (Forward) + Q8_PTQ pack16 quantization in ONE launch.
//     45 regs, 0 spills, 5120 B smem.
// -----------------------------------------------------------------------------
.visible .entry bonsai_splitk_add_rmsnorm_fwht_low_f32(
    .param .u64 p_y, .param .u64 p_part, .param .u64 p_w, .param .u64 p_out_norm,
    .param .u64 p_signs, .param .u64 p_out_q8, .param .f32 p_eps,
    .param .u32 p_batch, .param .u32 p_sk, .param .u32 p_write_norm
) {
    .shared .align 16 .f32 sm_x[2048];
    .shared .align 16 .b8  sm_q[1024];
    .shared .align 16 .f32 sm_red[8];
    .reg .u64 %rd<24>;
    .reg .u32 %r<36>;
    .reg .s32 %rs<4>;
    .reg .f32 %f<40>;
    .reg .pred %p<12>;

    ld.param.u64 %rd0, [p_y]; ld.param.u64 %rd1, [p_part];
    ld.param.u64 %rd2, [p_w]; ld.param.u64 %rd3, [p_out_norm];
    ld.param.u64 %rd21, [p_signs]; ld.param.u64 %rd22, [p_out_q8];
    ld.param.f32 %f0, [p_eps];
    ld.param.u32 %r9, [p_batch]; ld.param.u32 %r10, [p_sk]; ld.param.u32 %r33, [p_write_norm];

    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x;
    shr.u32 %r7, %r2, 5; and.b32 %r6, %r2, 31;
    setp.ne.u32 %p11, %r33, 0;
    mul.lo.u32 %r3, %r1, 5120; mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd0, %rd4; add.u64 %rd6, %rd1, %rd4; add.u64 %rd7, %rd3, %rd4;
    mul.wide.u32 %rd14, %r9, 20480;
    shl.b64 %rd15, %rd14, 1; add.u64 %rd16, %rd15, %rd14; shl.b64 %rd17, %rd14, 2;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r2;
SLV4_SUM:
    setp.ge.u32 %p0, %r5, 1280; @%p0 bra SLV4_RED;
    mul.wide.u32 %rd8, %r5, 16; add.u64 %rd9, %rd5, %rd8;
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd9];
    add.u64 %rd10, %rd6, %rd8;
    mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000; mov.f32 %f8, 0f00000000; mov.f32 %f9, 0f00000000;
    mov.u32 %r11, 0;
SLV4_U4:
    add.u32 %r12, %r11, 4; setp.gt.u32 %p1, %r12, %r10; @%p1 bra SLV4_U1;
    add.u64 %rd18, %rd10, %rd14; add.u64 %rd19, %rd10, %rd15; add.u64 %rd20, %rd10, %rd16;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd10];
    ld.global.nc.v4.f32 {%f24, %f25, %f26, %f27}, [%rd18];
    ld.global.nc.v4.f32 {%f28, %f29, %f30, %f31}, [%rd19];
    ld.global.nc.v4.f32 {%f32, %f33, %f34, %f35}, [%rd20];
    add.f32 %f6, %f6, %f20; add.f32 %f7, %f7, %f21; add.f32 %f8, %f8, %f22; add.f32 %f9, %f9, %f23;
    add.f32 %f6, %f6, %f24; add.f32 %f7, %f7, %f25; add.f32 %f8, %f8, %f26; add.f32 %f9, %f9, %f27;
    add.f32 %f6, %f6, %f28; add.f32 %f7, %f7, %f29; add.f32 %f8, %f8, %f30; add.f32 %f9, %f9, %f31;
    add.f32 %f6, %f6, %f32; add.f32 %f7, %f7, %f33; add.f32 %f8, %f8, %f34; add.f32 %f9, %f9, %f35;
    add.u64 %rd10, %rd10, %rd17; mov.u32 %r11, %r12; bra SLV4_U4;
SLV4_U1:
    setp.ge.u32 %p1, %r11, %r10; @%p1 bra SLV4_ADD;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd10];
    add.f32 %f6, %f6, %f20; add.f32 %f7, %f7, %f21; add.f32 %f8, %f8, %f22; add.f32 %f9, %f9, %f23;
    add.u64 %rd10, %rd10, %rd14; add.u32 %r11, %r11, 1; bra SLV4_U1;
SLV4_ADD:
    add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7; add.f32 %f4, %f4, %f8; add.f32 %f5, %f5, %f9;
    st.global.v4.f32 [%rd9], {%f2, %f3, %f4, %f5};
    fma.rn.f32 %f1, %f2, %f2, %f1; fma.rn.f32 %f1, %f3, %f3, %f1; fma.rn.f32 %f1, %f4, %f4, %f1; fma.rn.f32 %f1, %f5, %f5, %f1;
    add.u32 %r5, %r5, 256; bra SLV4_SUM;
SLV4_RED:
    shfl.sync.bfly.b32 %f10, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    shfl.sync.bfly.b32 %f10, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f10;
    setp.eq.u32 %p1, %r6, 0; @!%p1 bra SLV4_S1;
    mov.u32 %r14, sm_red; shl.b32 %r15, %r7, 2; add.u32 %r14, %r14, %r15;
    st.shared.f32 [%r14], %f1;
SLV4_S1:
    bar.sync 0;
    setp.eq.u32 %p2, %r2, 0; @!%p2 bra SLV4_S2;
    mov.u32 %r14, sm_red;
    ld.shared.v4.f32 {%f11, %f12, %f13, %f14}, [%r14 +  0];
    ld.shared.v4.f32 {%f15, %f16, %f17, %f18}, [%r14 + 16];
    add.f32 %f11, %f11, %f12; add.f32 %f11, %f11, %f13; add.f32 %f11, %f11, %f14;
    add.f32 %f11, %f11, %f15; add.f32 %f11, %f11, %f16; add.f32 %f11, %f11, %f17; add.f32 %f11, %f11, %f18;
    div.rn.f32 %f11, %f11, 0f45A00000;
    add.f32 %f11, %f11, %f0;
    sqrt.rn.f32 %f11, %f11;
    div.rn.f32 %f11, 0f3F800000, %f11;
    st.shared.f32 [%r14], %f11;
SLV4_S2:
    bar.sync 0;
    ld.shared.f32 %f19, [sm_red]; // separate sm_red -> NO 3rd barrier needed!

    and.b32 %r14, %r6,  1; setp.ne.u32 %p0, %r14, 0;
    and.b32 %r14, %r6,  2; setp.ne.u32 %p1, %r14, 0;
    and.b32 %r14, %r6,  4; setp.ne.u32 %p2, %r14, 0;
    and.b32 %r14, %r6,  8; setp.ne.u32 %p3, %r14, 0;
    and.b32 %r14, %r6, 16; setp.ne.u32 %p4, %r14, 0;
    and.b32 %r14, %r7,  1; setp.ne.u32 %p5, %r14, 0;
    and.b32 %r14, %r7,  2; setp.ne.u32 %p6, %r14, 0;
    and.b32 %r14, %r7,  4; setp.ne.u32 %p7, %r14, 0;

    // 32-bit shared addrs: r15 = sm_x + warp*512 + lane*16, r16 = sm_x + lane*16
    mov.u32 %r14, sm_x; shl.b32 %r15, %r7, 9; shl.b32 %r16, %r6, 4;
    add.u32 %r16, %r14, %r16; add.u32 %r15, %r16, %r15;

    // 32-bit sm_q role gather addrs (%r19..%r22) and warp store addr (%r24)
    mov.u32 %r17, sm_q; shl.b32 %r18, %r7, 7; add.u32 %r17, %r17, %r18;
    shl.b32 %r24, %r6, 2; add.u32 %r24, %r17, %r24;
    setp.lt.u32 %p8,  %r6, 16; setp.lt.u32 %p9, %r6, 24; setp.lt.u32 %p10, %r6, 28;
    sub.u32 %r18, %r6, 28;
    add.u32 %r19, %r18, 112; add.u32 %r20, %r18, 116;
    and.b32 %r21, %r18, 1; shl.b32 %r21, %r21, 2; shr.u32 %r22, %r18, 1;
    add.u32 %r21, %r21, %r22; add.u32 %r21, %r21, 120; add.u32 %r22, %r21, 2;
    @!%p10 bra SLV4_RD;
    add.u32 %r19, %r6, 40; add.u32 %r20, %r19, 4; add.u32 %r21, %r19, 8; add.u32 %r22, %r19, 12;
    @!%p9 bra SLV4_RD;
    add.u32 %r19, %r6, 64; add.u32 %r20, %r19, 8; add.u32 %r21, %r19, 16; add.u32 %r22, %r19, 24;
    @!%p8 bra SLV4_RD;
    mov.u32 %r19, %r6; add.u32 %r20, %r6, 16; add.u32 %r21, %r6, 32; add.u32 %r22, %r6, 48;
SLV4_RD:
    add.u32 %r19, %r19, %r17; add.u32 %r20, %r20, %r17; add.u32 %r21, %r21, %r17; add.u32 %r22, %r22, %r17;

    add.u32 %r25, %r9, 7; shr.u32 %r25, %r25, 3;
    shr.u32 %r27, %r1, 3; and.b32 %r28, %r1, 7;
    mad.lo.u32 %r26, %r7, %r25, %r27;
    mul.wide.u32 %rd14, %r26, 1152; add.u64 %rd14, %rd22, %rd14;
    shl.b32 %r26, %r25, 3; mul.wide.u32 %rd15, %r26, 1152;
    mul.wide.u32 %rd16, %r28, 4; add.u64 %rd16, %rd16, 1024;
    // STG.64 offset (only even half-octants (lane & 4) == 0 store v2.u32!)
    shr.u32 %r29, %r6, 3; shl.b32 %r29, %r29, 8;
    and.b32 %r30, %r6, 3; shl.b32 %r31, %r28, 2; add.u32 %r30, %r30, %r31; shl.b32 %r30, %r30, 3;
    add.u32 %r29, %r29, %r30; cvt.u64.u32 %rd17, %r29;
    setp.eq.u32 %p8, %r6, 0;
    and.b32 %r30, %r6, 4; setp.eq.u32 %p10, %r30, 0; // STG.64 active predicate!

    mul.wide.u32 %rd8, %r2, 16;
    add.u64 %rd2, %rd2, %rd8; add.u64 %rd21, %rd21, %rd8;
    add.u64 %rd5, %rd5, %rd8; add.u64 %rd7, %rd7, %rd8;
    // --- chunk 0 (ping=0) ---
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd5+0];
    ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd2+0];
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd21+0];
    mul.f32 %f2, %f2, %f19; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f19; mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f4, %f19; mul.f32 %f4, %f4, %f8;
    mul.f32 %f5, %f5, %f19; mul.f32 %f5, %f5, %f9;
    @%p11 st.global.v4.f32 [%rd7+0], {%f2, %f3, %f4, %f5};
    mul.f32 %f2, %f2, %f10; mul.f32 %f3, %f3, %f11; mul.f32 %f4, %f4, %f12; mul.f32 %f5, %f5, %f13;
    add.f32 %f6, %f2, %f3; sub.f32 %f7, %f2, %f3;
    add.f32 %f8, %f4, %f5; sub.f32 %f9, %f4, %f5;
    add.f32 %f2, %f6, %f8; sub.f32 %f4, %f6, %f8;
    add.f32 %f3, %f7, %f9; sub.f32 %f5, %f7, %f9;
    shfl.sync.bfly.b32 %f14, %f2, 1, 31, 0xffffffff; @!%p0 add.f32 %f2, %f2, %f14; @%p0 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 1, 31, 0xffffffff; @!%p0 add.f32 %f3, %f3, %f14; @%p0 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 1, 31, 0xffffffff; @!%p0 add.f32 %f4, %f4, %f14; @%p0 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 1, 31, 0xffffffff; @!%p0 add.f32 %f5, %f5, %f14; @%p0 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 2, 31, 0xffffffff; @!%p1 add.f32 %f2, %f2, %f14; @%p1 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 2, 31, 0xffffffff; @!%p1 add.f32 %f3, %f3, %f14; @%p1 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 2, 31, 0xffffffff; @!%p1 add.f32 %f4, %f4, %f14; @%p1 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 2, 31, 0xffffffff; @!%p1 add.f32 %f5, %f5, %f14; @%p1 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 4, 31, 0xffffffff; @!%p2 add.f32 %f2, %f2, %f14; @%p2 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 4, 31, 0xffffffff; @!%p2 add.f32 %f3, %f3, %f14; @%p2 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 4, 31, 0xffffffff; @!%p2 add.f32 %f4, %f4, %f14; @%p2 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 4, 31, 0xffffffff; @!%p2 add.f32 %f5, %f5, %f14; @%p2 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 8, 31, 0xffffffff; @!%p3 add.f32 %f2, %f2, %f14; @%p3 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 8, 31, 0xffffffff; @!%p3 add.f32 %f3, %f3, %f14; @%p3 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 8, 31, 0xffffffff; @!%p3 add.f32 %f4, %f4, %f14; @%p3 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 8, 31, 0xffffffff; @!%p3 add.f32 %f5, %f5, %f14; @%p3 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 16, 31, 0xffffffff; @!%p4 add.f32 %f2, %f2, %f14; @%p4 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 16, 31, 0xffffffff; @!%p4 add.f32 %f3, %f3, %f14; @%p4 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 16, 31, 0xffffffff; @!%p4 add.f32 %f4, %f4, %f14; @%p4 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 16, 31, 0xffffffff; @!%p4 add.f32 %f5, %f5, %f14; @%p4 sub.f32 %f5, %f14, %f5;
    st.shared.v4.f32 [%r15 + 0], {%f2, %f3, %f4, %f5};
    bar.sync 0;
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%r16 + 0];
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 512];
    @!%p5 add.f32 %f2, %f2, %f6; @!%p5 add.f32 %f3, %f3, %f7; @!%p5 add.f32 %f4, %f4, %f8; @!%p5 add.f32 %f5, %f5, %f9;
    @%p5  sub.f32 %f2, %f2, %f6; @%p5  sub.f32 %f3, %f3, %f7; @%p5  sub.f32 %f4, %f4, %f8; @%p5  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 1024];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 1536];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    @!%p6 add.f32 %f2, %f2, %f6; @!%p6 add.f32 %f3, %f3, %f7; @!%p6 add.f32 %f4, %f4, %f8; @!%p6 add.f32 %f5, %f5, %f9;
    @%p6  sub.f32 %f2, %f2, %f6; @%p6  sub.f32 %f3, %f3, %f7; @%p6  sub.f32 %f4, %f4, %f8; @%p6  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 2048];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 2560];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 3072];
    ld.shared.v4.f32 {%f14, %f15, %f16, %f17}, [%r16 + 3584];
    @!%p5 add.f32 %f10, %f10, %f14; @!%p5 add.f32 %f11, %f11, %f15; @!%p5 add.f32 %f12, %f12, %f16; @!%p5 add.f32 %f13, %f13, %f17;
    @%p5  sub.f32 %f10, %f10, %f14; @%p5  sub.f32 %f11, %f11, %f15; @%p5  sub.f32 %f12, %f12, %f16; @%p5  sub.f32 %f13, %f13, %f17;
    @!%p6 add.f32 %f6, %f6, %f10; @!%p6 add.f32 %f7, %f7, %f11; @!%p6 add.f32 %f8, %f8, %f12; @!%p6 add.f32 %f9, %f9, %f13;
    @%p6  sub.f32 %f6, %f6, %f10; @%p6  sub.f32 %f7, %f7, %f11; @%p6  sub.f32 %f8, %f8, %f12; @%p6  sub.f32 %f9, %f9, %f13;
    @!%p7 add.f32 %f2, %f2, %f6; @!%p7 add.f32 %f3, %f3, %f7; @!%p7 add.f32 %f4, %f4, %f8; @!%p7 add.f32 %f5, %f5, %f9;
    @%p7  sub.f32 %f2, %f2, %f6; @%p7  sub.f32 %f3, %f3, %f7; @%p7  sub.f32 %f4, %f4, %f8; @%p7  sub.f32 %f5, %f5, %f9;
    mul.f32 %f2, %f2, 0f3D000000; mul.f32 %f3, %f3, 0f3D000000; mul.f32 %f4, %f4, 0f3D000000; mul.f32 %f5, %f5, 0f3D000000;
    abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;
    abs.f32 %f7, %f4; max.f32 %f6, %f6, %f7; abs.f32 %f7, %f5; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 16, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  8, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  4, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  2, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  1, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    div.rn.f32 %f8, %f6, 0f42FE0000;
    setp.gt.f32 %p9, %f6, 0f00000000; mov.f32 %f9, 0f00000000; @%p9 div.rn.f32 %f9, 0f42FE0000, %f6;
    mul.f32 %f10, %f2, %f9; cvt.rni.s32.f32 %rs0, %f10; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; and.b32 %r29, %rs0, 255;
    mul.f32 %f10, %f3, %f9; cvt.rni.s32.f32 %rs1, %f10; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127; and.b32 %r30, %rs1, 255; shl.b32 %r30, %r30, 8; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f4, %f9; cvt.rni.s32.f32 %rs2, %f10; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127; and.b32 %r30, %rs2, 255; shl.b32 %r30, %r30, 16; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f5, %f9; cvt.rni.s32.f32 %rs3, %f10; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127; shl.b32 %r30, %rs3, 24; or.b32 %r29, %r29, %r30;
    st.shared.u32 [%r24], %r29;
    bar.warp.sync 0xffffffff;
    ld.shared.u8 %r29, [%r19];
    ld.shared.u8 %r30, [%r20]; shl.b32 %r30, %r30, 8;  or.b32 %r29, %r29, %r30;
    ld.shared.u8 %r31, [%r21]; shl.b32 %r31, %r31, 16; or.b32 %r29, %r29, %r31;
    ld.shared.u8 %r32, [%r22]; shl.b32 %r32, %r32, 24; or.b32 %r29, %r29, %r32;
    shfl.sync.bfly.b32 %r30, %r29, 4, 31, 0xffffffff;
    add.u64 %rd20, %rd14, %rd16; @%p8 st.global.f32 [%rd20], %f8;
    add.u64 %rd20, %rd14, %rd17; @%p10 st.global.v2.u32 [%rd20], {%r29, %r30};
    add.u64 %rd14, %rd14, %rd15;
    // --- chunk 1 (ping=4096) ---
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd5+4096];
    ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd2+4096];
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd21+4096];
    mul.f32 %f2, %f2, %f19; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f19; mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f4, %f19; mul.f32 %f4, %f4, %f8;
    mul.f32 %f5, %f5, %f19; mul.f32 %f5, %f5, %f9;
    @%p11 st.global.v4.f32 [%rd7+4096], {%f2, %f3, %f4, %f5};
    mul.f32 %f2, %f2, %f10; mul.f32 %f3, %f3, %f11; mul.f32 %f4, %f4, %f12; mul.f32 %f5, %f5, %f13;
    add.f32 %f6, %f2, %f3; sub.f32 %f7, %f2, %f3;
    add.f32 %f8, %f4, %f5; sub.f32 %f9, %f4, %f5;
    add.f32 %f2, %f6, %f8; sub.f32 %f4, %f6, %f8;
    add.f32 %f3, %f7, %f9; sub.f32 %f5, %f7, %f9;
    shfl.sync.bfly.b32 %f14, %f2, 1, 31, 0xffffffff; @!%p0 add.f32 %f2, %f2, %f14; @%p0 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 1, 31, 0xffffffff; @!%p0 add.f32 %f3, %f3, %f14; @%p0 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 1, 31, 0xffffffff; @!%p0 add.f32 %f4, %f4, %f14; @%p0 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 1, 31, 0xffffffff; @!%p0 add.f32 %f5, %f5, %f14; @%p0 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 2, 31, 0xffffffff; @!%p1 add.f32 %f2, %f2, %f14; @%p1 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 2, 31, 0xffffffff; @!%p1 add.f32 %f3, %f3, %f14; @%p1 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 2, 31, 0xffffffff; @!%p1 add.f32 %f4, %f4, %f14; @%p1 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 2, 31, 0xffffffff; @!%p1 add.f32 %f5, %f5, %f14; @%p1 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 4, 31, 0xffffffff; @!%p2 add.f32 %f2, %f2, %f14; @%p2 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 4, 31, 0xffffffff; @!%p2 add.f32 %f3, %f3, %f14; @%p2 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 4, 31, 0xffffffff; @!%p2 add.f32 %f4, %f4, %f14; @%p2 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 4, 31, 0xffffffff; @!%p2 add.f32 %f5, %f5, %f14; @%p2 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 8, 31, 0xffffffff; @!%p3 add.f32 %f2, %f2, %f14; @%p3 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 8, 31, 0xffffffff; @!%p3 add.f32 %f3, %f3, %f14; @%p3 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 8, 31, 0xffffffff; @!%p3 add.f32 %f4, %f4, %f14; @%p3 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 8, 31, 0xffffffff; @!%p3 add.f32 %f5, %f5, %f14; @%p3 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 16, 31, 0xffffffff; @!%p4 add.f32 %f2, %f2, %f14; @%p4 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 16, 31, 0xffffffff; @!%p4 add.f32 %f3, %f3, %f14; @%p4 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 16, 31, 0xffffffff; @!%p4 add.f32 %f4, %f4, %f14; @%p4 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 16, 31, 0xffffffff; @!%p4 add.f32 %f5, %f5, %f14; @%p4 sub.f32 %f5, %f14, %f5;
    st.shared.v4.f32 [%r15 + 4096], {%f2, %f3, %f4, %f5};
    bar.sync 0;
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%r16 + 4096];
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 4608];
    @!%p5 add.f32 %f2, %f2, %f6; @!%p5 add.f32 %f3, %f3, %f7; @!%p5 add.f32 %f4, %f4, %f8; @!%p5 add.f32 %f5, %f5, %f9;
    @%p5  sub.f32 %f2, %f2, %f6; @%p5  sub.f32 %f3, %f3, %f7; @%p5  sub.f32 %f4, %f4, %f8; @%p5  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 5120];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 5632];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    @!%p6 add.f32 %f2, %f2, %f6; @!%p6 add.f32 %f3, %f3, %f7; @!%p6 add.f32 %f4, %f4, %f8; @!%p6 add.f32 %f5, %f5, %f9;
    @%p6  sub.f32 %f2, %f2, %f6; @%p6  sub.f32 %f3, %f3, %f7; @%p6  sub.f32 %f4, %f4, %f8; @%p6  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 6144];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 6656];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 7168];
    ld.shared.v4.f32 {%f14, %f15, %f16, %f17}, [%r16 + 7680];
    @!%p5 add.f32 %f10, %f10, %f14; @!%p5 add.f32 %f11, %f11, %f15; @!%p5 add.f32 %f12, %f12, %f16; @!%p5 add.f32 %f13, %f13, %f17;
    @%p5  sub.f32 %f10, %f10, %f14; @%p5  sub.f32 %f11, %f11, %f15; @%p5  sub.f32 %f12, %f12, %f16; @%p5  sub.f32 %f13, %f13, %f17;
    @!%p6 add.f32 %f6, %f6, %f10; @!%p6 add.f32 %f7, %f7, %f11; @!%p6 add.f32 %f8, %f8, %f12; @!%p6 add.f32 %f9, %f9, %f13;
    @%p6  sub.f32 %f6, %f6, %f10; @%p6  sub.f32 %f7, %f7, %f11; @%p6  sub.f32 %f8, %f8, %f12; @%p6  sub.f32 %f9, %f9, %f13;
    @!%p7 add.f32 %f2, %f2, %f6; @!%p7 add.f32 %f3, %f3, %f7; @!%p7 add.f32 %f4, %f4, %f8; @!%p7 add.f32 %f5, %f5, %f9;
    @%p7  sub.f32 %f2, %f2, %f6; @%p7  sub.f32 %f3, %f3, %f7; @%p7  sub.f32 %f4, %f4, %f8; @%p7  sub.f32 %f5, %f5, %f9;
    mul.f32 %f2, %f2, 0f3D000000; mul.f32 %f3, %f3, 0f3D000000; mul.f32 %f4, %f4, 0f3D000000; mul.f32 %f5, %f5, 0f3D000000;
    abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;
    abs.f32 %f7, %f4; max.f32 %f6, %f6, %f7; abs.f32 %f7, %f5; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 16, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  8, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  4, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  2, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  1, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    div.rn.f32 %f8, %f6, 0f42FE0000;
    setp.gt.f32 %p9, %f6, 0f00000000; mov.f32 %f9, 0f00000000; @%p9 div.rn.f32 %f9, 0f42FE0000, %f6;
    mul.f32 %f10, %f2, %f9; cvt.rni.s32.f32 %rs0, %f10; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; and.b32 %r29, %rs0, 255;
    mul.f32 %f10, %f3, %f9; cvt.rni.s32.f32 %rs1, %f10; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127; and.b32 %r30, %rs1, 255; shl.b32 %r30, %r30, 8; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f4, %f9; cvt.rni.s32.f32 %rs2, %f10; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127; and.b32 %r30, %rs2, 255; shl.b32 %r30, %r30, 16; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f5, %f9; cvt.rni.s32.f32 %rs3, %f10; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127; shl.b32 %r30, %rs3, 24; or.b32 %r29, %r29, %r30;
    st.shared.u32 [%r24], %r29;
    bar.warp.sync 0xffffffff;
    ld.shared.u8 %r29, [%r19];
    ld.shared.u8 %r30, [%r20]; shl.b32 %r30, %r30, 8;  or.b32 %r29, %r29, %r30;
    ld.shared.u8 %r31, [%r21]; shl.b32 %r31, %r31, 16; or.b32 %r29, %r29, %r31;
    ld.shared.u8 %r32, [%r22]; shl.b32 %r32, %r32, 24; or.b32 %r29, %r29, %r32;
    shfl.sync.bfly.b32 %r30, %r29, 4, 31, 0xffffffff;
    add.u64 %rd20, %rd14, %rd16; @%p8 st.global.f32 [%rd20], %f8;
    add.u64 %rd20, %rd14, %rd17; @%p10 st.global.v2.u32 [%rd20], {%r29, %r30};
    add.u64 %rd14, %rd14, %rd15;
    // --- chunk 2 (ping=0) ---
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd5+8192];
    ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd2+8192];
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd21+8192];
    mul.f32 %f2, %f2, %f19; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f19; mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f4, %f19; mul.f32 %f4, %f4, %f8;
    mul.f32 %f5, %f5, %f19; mul.f32 %f5, %f5, %f9;
    @%p11 st.global.v4.f32 [%rd7+8192], {%f2, %f3, %f4, %f5};
    mul.f32 %f2, %f2, %f10; mul.f32 %f3, %f3, %f11; mul.f32 %f4, %f4, %f12; mul.f32 %f5, %f5, %f13;
    add.f32 %f6, %f2, %f3; sub.f32 %f7, %f2, %f3;
    add.f32 %f8, %f4, %f5; sub.f32 %f9, %f4, %f5;
    add.f32 %f2, %f6, %f8; sub.f32 %f4, %f6, %f8;
    add.f32 %f3, %f7, %f9; sub.f32 %f5, %f7, %f9;
    shfl.sync.bfly.b32 %f14, %f2, 1, 31, 0xffffffff; @!%p0 add.f32 %f2, %f2, %f14; @%p0 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 1, 31, 0xffffffff; @!%p0 add.f32 %f3, %f3, %f14; @%p0 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 1, 31, 0xffffffff; @!%p0 add.f32 %f4, %f4, %f14; @%p0 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 1, 31, 0xffffffff; @!%p0 add.f32 %f5, %f5, %f14; @%p0 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 2, 31, 0xffffffff; @!%p1 add.f32 %f2, %f2, %f14; @%p1 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 2, 31, 0xffffffff; @!%p1 add.f32 %f3, %f3, %f14; @%p1 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 2, 31, 0xffffffff; @!%p1 add.f32 %f4, %f4, %f14; @%p1 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 2, 31, 0xffffffff; @!%p1 add.f32 %f5, %f5, %f14; @%p1 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 4, 31, 0xffffffff; @!%p2 add.f32 %f2, %f2, %f14; @%p2 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 4, 31, 0xffffffff; @!%p2 add.f32 %f3, %f3, %f14; @%p2 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 4, 31, 0xffffffff; @!%p2 add.f32 %f4, %f4, %f14; @%p2 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 4, 31, 0xffffffff; @!%p2 add.f32 %f5, %f5, %f14; @%p2 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 8, 31, 0xffffffff; @!%p3 add.f32 %f2, %f2, %f14; @%p3 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 8, 31, 0xffffffff; @!%p3 add.f32 %f3, %f3, %f14; @%p3 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 8, 31, 0xffffffff; @!%p3 add.f32 %f4, %f4, %f14; @%p3 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 8, 31, 0xffffffff; @!%p3 add.f32 %f5, %f5, %f14; @%p3 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 16, 31, 0xffffffff; @!%p4 add.f32 %f2, %f2, %f14; @%p4 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 16, 31, 0xffffffff; @!%p4 add.f32 %f3, %f3, %f14; @%p4 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 16, 31, 0xffffffff; @!%p4 add.f32 %f4, %f4, %f14; @%p4 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 16, 31, 0xffffffff; @!%p4 add.f32 %f5, %f5, %f14; @%p4 sub.f32 %f5, %f14, %f5;
    st.shared.v4.f32 [%r15 + 0], {%f2, %f3, %f4, %f5};
    bar.sync 0;
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%r16 + 0];
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 512];
    @!%p5 add.f32 %f2, %f2, %f6; @!%p5 add.f32 %f3, %f3, %f7; @!%p5 add.f32 %f4, %f4, %f8; @!%p5 add.f32 %f5, %f5, %f9;
    @%p5  sub.f32 %f2, %f2, %f6; @%p5  sub.f32 %f3, %f3, %f7; @%p5  sub.f32 %f4, %f4, %f8; @%p5  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 1024];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 1536];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    @!%p6 add.f32 %f2, %f2, %f6; @!%p6 add.f32 %f3, %f3, %f7; @!%p6 add.f32 %f4, %f4, %f8; @!%p6 add.f32 %f5, %f5, %f9;
    @%p6  sub.f32 %f2, %f2, %f6; @%p6  sub.f32 %f3, %f3, %f7; @%p6  sub.f32 %f4, %f4, %f8; @%p6  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 2048];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 2560];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 3072];
    ld.shared.v4.f32 {%f14, %f15, %f16, %f17}, [%r16 + 3584];
    @!%p5 add.f32 %f10, %f10, %f14; @!%p5 add.f32 %f11, %f11, %f15; @!%p5 add.f32 %f12, %f12, %f16; @!%p5 add.f32 %f13, %f13, %f17;
    @%p5  sub.f32 %f10, %f10, %f14; @%p5  sub.f32 %f11, %f11, %f15; @%p5  sub.f32 %f12, %f12, %f16; @%p5  sub.f32 %f13, %f13, %f17;
    @!%p6 add.f32 %f6, %f6, %f10; @!%p6 add.f32 %f7, %f7, %f11; @!%p6 add.f32 %f8, %f8, %f12; @!%p6 add.f32 %f9, %f9, %f13;
    @%p6  sub.f32 %f6, %f6, %f10; @%p6  sub.f32 %f7, %f7, %f11; @%p6  sub.f32 %f8, %f8, %f12; @%p6  sub.f32 %f9, %f9, %f13;
    @!%p7 add.f32 %f2, %f2, %f6; @!%p7 add.f32 %f3, %f3, %f7; @!%p7 add.f32 %f4, %f4, %f8; @!%p7 add.f32 %f5, %f5, %f9;
    @%p7  sub.f32 %f2, %f2, %f6; @%p7  sub.f32 %f3, %f3, %f7; @%p7  sub.f32 %f4, %f4, %f8; @%p7  sub.f32 %f5, %f5, %f9;
    mul.f32 %f2, %f2, 0f3D000000; mul.f32 %f3, %f3, 0f3D000000; mul.f32 %f4, %f4, 0f3D000000; mul.f32 %f5, %f5, 0f3D000000;
    abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;
    abs.f32 %f7, %f4; max.f32 %f6, %f6, %f7; abs.f32 %f7, %f5; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 16, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  8, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  4, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  2, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  1, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    div.rn.f32 %f8, %f6, 0f42FE0000;
    setp.gt.f32 %p9, %f6, 0f00000000; mov.f32 %f9, 0f00000000; @%p9 div.rn.f32 %f9, 0f42FE0000, %f6;
    mul.f32 %f10, %f2, %f9; cvt.rni.s32.f32 %rs0, %f10; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; and.b32 %r29, %rs0, 255;
    mul.f32 %f10, %f3, %f9; cvt.rni.s32.f32 %rs1, %f10; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127; and.b32 %r30, %rs1, 255; shl.b32 %r30, %r30, 8; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f4, %f9; cvt.rni.s32.f32 %rs2, %f10; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127; and.b32 %r30, %rs2, 255; shl.b32 %r30, %r30, 16; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f5, %f9; cvt.rni.s32.f32 %rs3, %f10; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127; shl.b32 %r30, %rs3, 24; or.b32 %r29, %r29, %r30;
    st.shared.u32 [%r24], %r29;
    bar.warp.sync 0xffffffff;
    ld.shared.u8 %r29, [%r19];
    ld.shared.u8 %r30, [%r20]; shl.b32 %r30, %r30, 8;  or.b32 %r29, %r29, %r30;
    ld.shared.u8 %r31, [%r21]; shl.b32 %r31, %r31, 16; or.b32 %r29, %r29, %r31;
    ld.shared.u8 %r32, [%r22]; shl.b32 %r32, %r32, 24; or.b32 %r29, %r29, %r32;
    shfl.sync.bfly.b32 %r30, %r29, 4, 31, 0xffffffff;
    add.u64 %rd20, %rd14, %rd16; @%p8 st.global.f32 [%rd20], %f8;
    add.u64 %rd20, %rd14, %rd17; @%p10 st.global.v2.u32 [%rd20], {%r29, %r30};
    add.u64 %rd14, %rd14, %rd15;
    // --- chunk 3 (ping=4096) ---
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd5+12288];
    ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd2+12288];
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd21+12288];
    mul.f32 %f2, %f2, %f19; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f19; mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f4, %f19; mul.f32 %f4, %f4, %f8;
    mul.f32 %f5, %f5, %f19; mul.f32 %f5, %f5, %f9;
    @%p11 st.global.v4.f32 [%rd7+12288], {%f2, %f3, %f4, %f5};
    mul.f32 %f2, %f2, %f10; mul.f32 %f3, %f3, %f11; mul.f32 %f4, %f4, %f12; mul.f32 %f5, %f5, %f13;
    add.f32 %f6, %f2, %f3; sub.f32 %f7, %f2, %f3;
    add.f32 %f8, %f4, %f5; sub.f32 %f9, %f4, %f5;
    add.f32 %f2, %f6, %f8; sub.f32 %f4, %f6, %f8;
    add.f32 %f3, %f7, %f9; sub.f32 %f5, %f7, %f9;
    shfl.sync.bfly.b32 %f14, %f2, 1, 31, 0xffffffff; @!%p0 add.f32 %f2, %f2, %f14; @%p0 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 1, 31, 0xffffffff; @!%p0 add.f32 %f3, %f3, %f14; @%p0 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 1, 31, 0xffffffff; @!%p0 add.f32 %f4, %f4, %f14; @%p0 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 1, 31, 0xffffffff; @!%p0 add.f32 %f5, %f5, %f14; @%p0 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 2, 31, 0xffffffff; @!%p1 add.f32 %f2, %f2, %f14; @%p1 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 2, 31, 0xffffffff; @!%p1 add.f32 %f3, %f3, %f14; @%p1 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 2, 31, 0xffffffff; @!%p1 add.f32 %f4, %f4, %f14; @%p1 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 2, 31, 0xffffffff; @!%p1 add.f32 %f5, %f5, %f14; @%p1 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 4, 31, 0xffffffff; @!%p2 add.f32 %f2, %f2, %f14; @%p2 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 4, 31, 0xffffffff; @!%p2 add.f32 %f3, %f3, %f14; @%p2 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 4, 31, 0xffffffff; @!%p2 add.f32 %f4, %f4, %f14; @%p2 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 4, 31, 0xffffffff; @!%p2 add.f32 %f5, %f5, %f14; @%p2 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 8, 31, 0xffffffff; @!%p3 add.f32 %f2, %f2, %f14; @%p3 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 8, 31, 0xffffffff; @!%p3 add.f32 %f3, %f3, %f14; @%p3 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 8, 31, 0xffffffff; @!%p3 add.f32 %f4, %f4, %f14; @%p3 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 8, 31, 0xffffffff; @!%p3 add.f32 %f5, %f5, %f14; @%p3 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 16, 31, 0xffffffff; @!%p4 add.f32 %f2, %f2, %f14; @%p4 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 16, 31, 0xffffffff; @!%p4 add.f32 %f3, %f3, %f14; @%p4 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 16, 31, 0xffffffff; @!%p4 add.f32 %f4, %f4, %f14; @%p4 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 16, 31, 0xffffffff; @!%p4 add.f32 %f5, %f5, %f14; @%p4 sub.f32 %f5, %f14, %f5;
    st.shared.v4.f32 [%r15 + 4096], {%f2, %f3, %f4, %f5};
    bar.sync 0;
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%r16 + 4096];
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 4608];
    @!%p5 add.f32 %f2, %f2, %f6; @!%p5 add.f32 %f3, %f3, %f7; @!%p5 add.f32 %f4, %f4, %f8; @!%p5 add.f32 %f5, %f5, %f9;
    @%p5  sub.f32 %f2, %f2, %f6; @%p5  sub.f32 %f3, %f3, %f7; @%p5  sub.f32 %f4, %f4, %f8; @%p5  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 5120];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 5632];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    @!%p6 add.f32 %f2, %f2, %f6; @!%p6 add.f32 %f3, %f3, %f7; @!%p6 add.f32 %f4, %f4, %f8; @!%p6 add.f32 %f5, %f5, %f9;
    @%p6  sub.f32 %f2, %f2, %f6; @%p6  sub.f32 %f3, %f3, %f7; @%p6  sub.f32 %f4, %f4, %f8; @%p6  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 6144];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 6656];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 7168];
    ld.shared.v4.f32 {%f14, %f15, %f16, %f17}, [%r16 + 7680];
    @!%p5 add.f32 %f10, %f10, %f14; @!%p5 add.f32 %f11, %f11, %f15; @!%p5 add.f32 %f12, %f12, %f16; @!%p5 add.f32 %f13, %f13, %f17;
    @%p5  sub.f32 %f10, %f10, %f14; @%p5  sub.f32 %f11, %f11, %f15; @%p5  sub.f32 %f12, %f12, %f16; @%p5  sub.f32 %f13, %f13, %f17;
    @!%p6 add.f32 %f6, %f6, %f10; @!%p6 add.f32 %f7, %f7, %f11; @!%p6 add.f32 %f8, %f8, %f12; @!%p6 add.f32 %f9, %f9, %f13;
    @%p6  sub.f32 %f6, %f6, %f10; @%p6  sub.f32 %f7, %f7, %f11; @%p6  sub.f32 %f8, %f8, %f12; @%p6  sub.f32 %f9, %f9, %f13;
    @!%p7 add.f32 %f2, %f2, %f6; @!%p7 add.f32 %f3, %f3, %f7; @!%p7 add.f32 %f4, %f4, %f8; @!%p7 add.f32 %f5, %f5, %f9;
    @%p7  sub.f32 %f2, %f2, %f6; @%p7  sub.f32 %f3, %f3, %f7; @%p7  sub.f32 %f4, %f4, %f8; @%p7  sub.f32 %f5, %f5, %f9;
    mul.f32 %f2, %f2, 0f3D000000; mul.f32 %f3, %f3, 0f3D000000; mul.f32 %f4, %f4, 0f3D000000; mul.f32 %f5, %f5, 0f3D000000;
    abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;
    abs.f32 %f7, %f4; max.f32 %f6, %f6, %f7; abs.f32 %f7, %f5; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 16, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  8, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  4, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  2, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  1, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    div.rn.f32 %f8, %f6, 0f42FE0000;
    setp.gt.f32 %p9, %f6, 0f00000000; mov.f32 %f9, 0f00000000; @%p9 div.rn.f32 %f9, 0f42FE0000, %f6;
    mul.f32 %f10, %f2, %f9; cvt.rni.s32.f32 %rs0, %f10; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; and.b32 %r29, %rs0, 255;
    mul.f32 %f10, %f3, %f9; cvt.rni.s32.f32 %rs1, %f10; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127; and.b32 %r30, %rs1, 255; shl.b32 %r30, %r30, 8; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f4, %f9; cvt.rni.s32.f32 %rs2, %f10; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127; and.b32 %r30, %rs2, 255; shl.b32 %r30, %r30, 16; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f5, %f9; cvt.rni.s32.f32 %rs3, %f10; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127; shl.b32 %r30, %rs3, 24; or.b32 %r29, %r29, %r30;
    st.shared.u32 [%r24], %r29;
    bar.warp.sync 0xffffffff;
    ld.shared.u8 %r29, [%r19];
    ld.shared.u8 %r30, [%r20]; shl.b32 %r30, %r30, 8;  or.b32 %r29, %r29, %r30;
    ld.shared.u8 %r31, [%r21]; shl.b32 %r31, %r31, 16; or.b32 %r29, %r29, %r31;
    ld.shared.u8 %r32, [%r22]; shl.b32 %r32, %r32, 24; or.b32 %r29, %r29, %r32;
    shfl.sync.bfly.b32 %r30, %r29, 4, 31, 0xffffffff;
    add.u64 %rd20, %rd14, %rd16; @%p8 st.global.f32 [%rd20], %f8;
    add.u64 %rd20, %rd14, %rd17; @%p10 st.global.v2.u32 [%rd20], {%r29, %r30};
    add.u64 %rd14, %rd14, %rd15;
    // --- chunk 4 (ping=0) ---
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd5+16384];
    ld.global.nc.v4.f32 {%f6, %f7, %f8, %f9}, [%rd2+16384];
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd21+16384];
    mul.f32 %f2, %f2, %f19; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f19; mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f4, %f19; mul.f32 %f4, %f4, %f8;
    mul.f32 %f5, %f5, %f19; mul.f32 %f5, %f5, %f9;
    @%p11 st.global.v4.f32 [%rd7+16384], {%f2, %f3, %f4, %f5};
    mul.f32 %f2, %f2, %f10; mul.f32 %f3, %f3, %f11; mul.f32 %f4, %f4, %f12; mul.f32 %f5, %f5, %f13;
    add.f32 %f6, %f2, %f3; sub.f32 %f7, %f2, %f3;
    add.f32 %f8, %f4, %f5; sub.f32 %f9, %f4, %f5;
    add.f32 %f2, %f6, %f8; sub.f32 %f4, %f6, %f8;
    add.f32 %f3, %f7, %f9; sub.f32 %f5, %f7, %f9;
    shfl.sync.bfly.b32 %f14, %f2, 1, 31, 0xffffffff; @!%p0 add.f32 %f2, %f2, %f14; @%p0 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 1, 31, 0xffffffff; @!%p0 add.f32 %f3, %f3, %f14; @%p0 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 1, 31, 0xffffffff; @!%p0 add.f32 %f4, %f4, %f14; @%p0 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 1, 31, 0xffffffff; @!%p0 add.f32 %f5, %f5, %f14; @%p0 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 2, 31, 0xffffffff; @!%p1 add.f32 %f2, %f2, %f14; @%p1 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 2, 31, 0xffffffff; @!%p1 add.f32 %f3, %f3, %f14; @%p1 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 2, 31, 0xffffffff; @!%p1 add.f32 %f4, %f4, %f14; @%p1 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 2, 31, 0xffffffff; @!%p1 add.f32 %f5, %f5, %f14; @%p1 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 4, 31, 0xffffffff; @!%p2 add.f32 %f2, %f2, %f14; @%p2 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 4, 31, 0xffffffff; @!%p2 add.f32 %f3, %f3, %f14; @%p2 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 4, 31, 0xffffffff; @!%p2 add.f32 %f4, %f4, %f14; @%p2 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 4, 31, 0xffffffff; @!%p2 add.f32 %f5, %f5, %f14; @%p2 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 8, 31, 0xffffffff; @!%p3 add.f32 %f2, %f2, %f14; @%p3 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 8, 31, 0xffffffff; @!%p3 add.f32 %f3, %f3, %f14; @%p3 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 8, 31, 0xffffffff; @!%p3 add.f32 %f4, %f4, %f14; @%p3 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 8, 31, 0xffffffff; @!%p3 add.f32 %f5, %f5, %f14; @%p3 sub.f32 %f5, %f14, %f5;
    shfl.sync.bfly.b32 %f14, %f2, 16, 31, 0xffffffff; @!%p4 add.f32 %f2, %f2, %f14; @%p4 sub.f32 %f2, %f14, %f2;
    shfl.sync.bfly.b32 %f14, %f3, 16, 31, 0xffffffff; @!%p4 add.f32 %f3, %f3, %f14; @%p4 sub.f32 %f3, %f14, %f3;
    shfl.sync.bfly.b32 %f14, %f4, 16, 31, 0xffffffff; @!%p4 add.f32 %f4, %f4, %f14; @%p4 sub.f32 %f4, %f14, %f4;
    shfl.sync.bfly.b32 %f14, %f5, 16, 31, 0xffffffff; @!%p4 add.f32 %f5, %f5, %f14; @%p4 sub.f32 %f5, %f14, %f5;
    st.shared.v4.f32 [%r15 + 0], {%f2, %f3, %f4, %f5};
    bar.sync 0;
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%r16 + 0];
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 512];
    @!%p5 add.f32 %f2, %f2, %f6; @!%p5 add.f32 %f3, %f3, %f7; @!%p5 add.f32 %f4, %f4, %f8; @!%p5 add.f32 %f5, %f5, %f9;
    @%p5  sub.f32 %f2, %f2, %f6; @%p5  sub.f32 %f3, %f3, %f7; @%p5  sub.f32 %f4, %f4, %f8; @%p5  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 1024];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 1536];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    @!%p6 add.f32 %f2, %f2, %f6; @!%p6 add.f32 %f3, %f3, %f7; @!%p6 add.f32 %f4, %f4, %f8; @!%p6 add.f32 %f5, %f5, %f9;
    @%p6  sub.f32 %f2, %f2, %f6; @%p6  sub.f32 %f3, %f3, %f7; @%p6  sub.f32 %f4, %f4, %f8; @%p6  sub.f32 %f5, %f5, %f9;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%r16 + 2048];
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 2560];
    @!%p5 add.f32 %f6, %f6, %f10; @!%p5 add.f32 %f7, %f7, %f11; @!%p5 add.f32 %f8, %f8, %f12; @!%p5 add.f32 %f9, %f9, %f13;
    @%p5  sub.f32 %f6, %f6, %f10; @%p5  sub.f32 %f7, %f7, %f11; @%p5  sub.f32 %f8, %f8, %f12; @%p5  sub.f32 %f9, %f9, %f13;
    ld.shared.v4.f32 {%f10, %f11, %f12, %f13}, [%r16 + 3072];
    ld.shared.v4.f32 {%f14, %f15, %f16, %f17}, [%r16 + 3584];
    @!%p5 add.f32 %f10, %f10, %f14; @!%p5 add.f32 %f11, %f11, %f15; @!%p5 add.f32 %f12, %f12, %f16; @!%p5 add.f32 %f13, %f13, %f17;
    @%p5  sub.f32 %f10, %f10, %f14; @%p5  sub.f32 %f11, %f11, %f15; @%p5  sub.f32 %f12, %f12, %f16; @%p5  sub.f32 %f13, %f13, %f17;
    @!%p6 add.f32 %f6, %f6, %f10; @!%p6 add.f32 %f7, %f7, %f11; @!%p6 add.f32 %f8, %f8, %f12; @!%p6 add.f32 %f9, %f9, %f13;
    @%p6  sub.f32 %f6, %f6, %f10; @%p6  sub.f32 %f7, %f7, %f11; @%p6  sub.f32 %f8, %f8, %f12; @%p6  sub.f32 %f9, %f9, %f13;
    @!%p7 add.f32 %f2, %f2, %f6; @!%p7 add.f32 %f3, %f3, %f7; @!%p7 add.f32 %f4, %f4, %f8; @!%p7 add.f32 %f5, %f5, %f9;
    @%p7  sub.f32 %f2, %f2, %f6; @%p7  sub.f32 %f3, %f3, %f7; @%p7  sub.f32 %f4, %f4, %f8; @%p7  sub.f32 %f5, %f5, %f9;
    mul.f32 %f2, %f2, 0f3D000000; mul.f32 %f3, %f3, 0f3D000000; mul.f32 %f4, %f4, 0f3D000000; mul.f32 %f5, %f5, 0f3D000000;
    abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;
    abs.f32 %f7, %f4; max.f32 %f6, %f6, %f7; abs.f32 %f7, %f5; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6, 16, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  8, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  4, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  2, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  1, 31, 0xffffffff; max.f32 %f6, %f6, %f7;
    div.rn.f32 %f8, %f6, 0f42FE0000;
    setp.gt.f32 %p9, %f6, 0f00000000; mov.f32 %f9, 0f00000000; @%p9 div.rn.f32 %f9, 0f42FE0000, %f6;
    mul.f32 %f10, %f2, %f9; cvt.rni.s32.f32 %rs0, %f10; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; and.b32 %r29, %rs0, 255;
    mul.f32 %f10, %f3, %f9; cvt.rni.s32.f32 %rs1, %f10; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127; and.b32 %r30, %rs1, 255; shl.b32 %r30, %r30, 8; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f4, %f9; cvt.rni.s32.f32 %rs2, %f10; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127; and.b32 %r30, %rs2, 255; shl.b32 %r30, %r30, 16; or.b32 %r29, %r29, %r30;
    mul.f32 %f10, %f5, %f9; cvt.rni.s32.f32 %rs3, %f10; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127; shl.b32 %r30, %rs3, 24; or.b32 %r29, %r29, %r30;
    st.shared.u32 [%r24], %r29;
    bar.warp.sync 0xffffffff;
    ld.shared.u8 %r29, [%r19];
    ld.shared.u8 %r30, [%r20]; shl.b32 %r30, %r30, 8;  or.b32 %r29, %r29, %r30;
    ld.shared.u8 %r31, [%r21]; shl.b32 %r31, %r31, 16; or.b32 %r29, %r29, %r31;
    ld.shared.u8 %r32, [%r22]; shl.b32 %r32, %r32, 24; or.b32 %r29, %r29, %r32;
    shfl.sync.bfly.b32 %r30, %r29, 4, 31, 0xffffffff;
    add.u64 %rd20, %rd14, %rd16; @%p8 st.global.f32 [%rd20], %f8;
    add.u64 %rd20, %rd14, %rd17; @%p10 st.global.v2.u32 [%rd20], {%r29, %r30};
    ret;
}

// -----------------------------------------------------------------------------
// 29. q4_0_mma_pack16_swiglu_n8_f32(w_gate, w_up, x_q8, y_mid, rows, k, batch)
//     Fused Q4_PACK16 Gate + Up Tensor Core MMA + register SwiGLU epilogue for
//     blk.64 MTP (53 regs, 0 spills, 0 smem). Reads x_q8 once for both gate and up;
//     bit-for-bit identical to two q4_0_mma_pack16_n8_f32 (sk=1) + bonsai_swiglu_f32.
//     Grid: (ceil(rows / 64), ceil(batch / 8), 1), Block: (128, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry q4_0_mma_pack16_swiglu_n8_f32(
    .param .u64 p_wg,
    .param .u64 p_wu,
    .param .u64 p_xq8,
    .param .u64 p_ymid,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .reg .u64 %rd<22>;
    .reg .u32 %r<56>;
    .reg .s32 %rs<8>;
    .reg .b16 %h<4>;
    .reg .f32 %fg<4>, %fu<4>, %f<18>;
    .reg .pred %p<9>;

    ld.param.u64 %rd0, [p_wg];
    ld.param.u64 %rd1, [p_wu];
    ld.param.u64 %rd2, [p_xq8];
    ld.param.u64 %rd3, [p_ymid];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x; shr.u32 %r4, %r3, 5; and.b32 %r5, %r3, 31;
    shr.u32 %r6, %r5, 2; and.b32 %r7, %r5, 3;
    mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 2; add.u32 %r8, %r8, %r4;
    shl.b32 %r9, %r8, 4; setp.ge.u32 %p0, %r9, %r0; @%p0 bra Q4S_EXIT;
    mov.u32 %r10, %ctaid.y; shl.b32 %r10, %r10, 3; setp.ge.u32 %p0, %r10, %r2; @%p0 bra Q4S_EXIT;

    shr.u32 %r11, %r1, 5;
    mul.lo.u32 %r14, %r8, %r11;
    mul.wide.u32 %rd4, %r14, 288;
    mul.wide.u32 %rd5, %r5, 8; mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd11, %rd0, %rd4; add.u64 %rd12, %rd11, %rd6; add.u64 %rd12, %rd12, 256; add.u64 %rd11, %rd11, %rd5;
    add.u64 %rd13, %rd1, %rd4; add.u64 %rd14, %rd13, %rd6; add.u64 %rd14, %rd14, 256; add.u64 %rd13, %rd13, %rd5;

    add.u32 %r15, %r10, %r6; setp.lt.u32 %p4, %r15, %r2;
    shl.b32 %r16, %r7, 1; add.u32 %r16, %r10, %r16; add.u32 %r17, %r16, 1;
    setp.lt.u32 %p5, %r16, %r2; setp.lt.u32 %p6, %r17, %r2;

    mul.wide.u32 %rd7, %r2, 36;
    mul.wide.u32 %rd8, %r15, 36; mul.wide.u32 %rd18, %r7, 4; add.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd2, %rd8;
    mul.wide.u32 %rd9, %r16, 36; add.u64 %rd9, %rd2, %rd9; add.u64 %rd9, %rd9, 32;
    mul.wide.u32 %rd10, %r17, 36; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, 32;

    mov.f32 %fg0, 0f00000000; mov.f32 %fg1, 0f00000000; mov.f32 %fg2, 0f00000000; mov.f32 %fg3, 0f00000000;
    mov.f32 %fu0, 0f00000000; mov.f32 %fu1, 0f00000000; mov.f32 %fu2, 0f00000000; mov.f32 %fu3, 0f00000000;
    mov.u32 %r18, 0;
    setp.ge.u32 %p0, %r18, %r11; @%p0 bra Q4S_STORE;

    ld.global.nc.v2.u32 {%r32, %r33}, [%rd11]; ld.global.nc.u32 %r34, [%rd12];
    ld.global.nc.v2.u32 {%r38, %r39}, [%rd13]; ld.global.nc.u32 %r40, [%rd14];
    mov.u32 %r35, 0; mov.u32 %r36, 0;
    @%p4 ld.global.nc.u32 %r35, [%rd8 +  0];
    @%p4 ld.global.nc.u32 %r36, [%rd8 + 16];
    mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000;
    @%p5 ld.global.nc.f32 %f16, [%rd9];
    @%p6 ld.global.nc.f32 %f17, [%rd10];

Q4S_LOOP:
    add.u32 %r18, %r18, 1; setp.lt.u32 %p7, %r18, %r11;
    mov.u32 %r20, %r32; mov.u32 %r21, %r33; mov.u32 %r22, %r34;
    mov.u32 %r42, %r38; mov.u32 %r43, %r39; mov.u32 %r44, %r40;
    mov.u32 %r30, %r35; mov.u32 %r31, %r36;
    mov.f32 %f6, %f16; mov.f32 %f7, %f17;
    add.u64 %rd11, %rd11, 288; add.u64 %rd12, %rd12, 288;
    add.u64 %rd13, %rd13, 288; add.u64 %rd14, %rd14, 288;
    add.u64 %rd8, %rd8, %rd7; add.u64 %rd9, %rd9, %rd7; add.u64 %rd10, %rd10, %rd7;
    @%p7 ld.global.nc.v2.u32 {%r32, %r33}, [%rd11]; @%p7 ld.global.nc.u32 %r34, [%rd12];
    @%p7 ld.global.nc.v2.u32 {%r38, %r39}, [%rd13]; @%p7 ld.global.nc.u32 %r40, [%rd14];
    and.pred %p8, %p7, %p4; @%p8 ld.global.nc.u32 %r35, [%rd8 +  0]; @%p8 ld.global.nc.u32 %r36, [%rd8 + 16];
    and.pred %p8, %p7, %p5; @%p8 ld.global.nc.f32 %f16, [%rd9];
    and.pred %p8, %p7, %p6; @%p8 ld.global.nc.f32 %f17, [%rd10];

    and.b32 %r26, %r20, 0x0f0f0f0f; add.u32 %r26, %r26, 0x78787878; xor.b32 %r26, %r26, 0x80808080;
    and.b32 %r27, %r21, 0x0f0f0f0f; add.u32 %r27, %r27, 0x78787878; xor.b32 %r27, %r27, 0x80808080;
    shr.u32 %r20, %r20, 4; and.b32 %r28, %r20, 0x0f0f0f0f; add.u32 %r28, %r28, 0x78787878; xor.b32 %r28, %r28, 0x80808080;
    shr.u32 %r21, %r21, 4; and.b32 %r29, %r21, 0x0f0f0f0f; add.u32 %r29, %r29, 0x78787878; xor.b32 %r29, %r29, 0x80808080;
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r30, %r31}, {%rs0, %rs1, %rs2, %rs3};

    and.b32 %r26, %r42, 0x0f0f0f0f; add.u32 %r26, %r26, 0x78787878; xor.b32 %r26, %r26, 0x80808080;
    and.b32 %r27, %r43, 0x0f0f0f0f; add.u32 %r27, %r27, 0x78787878; xor.b32 %r27, %r27, 0x80808080;
    shr.u32 %r42, %r42, 4; and.b32 %r28, %r42, 0x0f0f0f0f; add.u32 %r28, %r28, 0x78787878; xor.b32 %r28, %r28, 0x80808080;
    shr.u32 %r43, %r43, 4; and.b32 %r29, %r43, 0x0f0f0f0f; add.u32 %r29, %r29, 0x78787878; xor.b32 %r29, %r29, 0x80808080;
    mov.s32 %rs4, 0; mov.s32 %rs5, 0; mov.s32 %rs6, 0; mov.s32 %rs7, 0;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%r26, %r27, %r28, %r29}, {%r30, %r31}, {%rs4, %rs5, %rs6, %rs7};

    mov.b32 {%h0, %h1}, %r22; cvt.f32.f16 %f4, %h0; cvt.f32.f16 %f5, %h1;
    mul.f32 %f8,  %f4, %f6; cvt.rn.f32.s32 %f12, %rs0; fma.rn.f32 %fg0, %f12, %f8,  %fg0;
    mul.f32 %f9,  %f4, %f7; cvt.rn.f32.s32 %f13, %rs1; fma.rn.f32 %fg1, %f13, %f9,  %fg1;
    mul.f32 %f10, %f5, %f6; cvt.rn.f32.s32 %f14, %rs2; fma.rn.f32 %fg2, %f14, %f10, %fg2;
    mul.f32 %f11, %f5, %f7; cvt.rn.f32.s32 %f15, %rs3; fma.rn.f32 %fg3, %f15, %f11, %fg3;

    mov.b32 {%h0, %h1}, %r44; cvt.f32.f16 %f4, %h0; cvt.f32.f16 %f5, %h1;
    mul.f32 %f8,  %f4, %f6; cvt.rn.f32.s32 %f12, %rs4; fma.rn.f32 %fu0, %f12, %f8,  %fu0;
    mul.f32 %f9,  %f4, %f7; cvt.rn.f32.s32 %f13, %rs5; fma.rn.f32 %fu1, %f13, %f9,  %fu1;
    mul.f32 %f10, %f5, %f6; cvt.rn.f32.s32 %f14, %rs6; fma.rn.f32 %fu2, %f14, %f10, %fu2;
    mul.f32 %f11, %f5, %f7; cvt.rn.f32.s32 %f15, %rs7; fma.rn.f32 %fu3, %f15, %f11, %fu3;

    @%p7 bra Q4S_LOOP;

Q4S_STORE:
    neg.f32 %f4, %fg0; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 0f3F800000; div.rn.f32 %f4, %fg0, %f4; mul.f32 %fg0, %f4, %fu0;
    neg.f32 %f4, %fg1; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 0f3F800000; div.rn.f32 %f4, %fg1, %f4; mul.f32 %fg1, %f4, %fu1;
    neg.f32 %f4, %fg2; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 0f3F800000; div.rn.f32 %f4, %fg2, %f4; mul.f32 %fg2, %f4, %fu2;
    neg.f32 %f4, %fg3; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 0f3F800000; div.rn.f32 %f4, %fg3, %f4; mul.f32 %fg3, %f4, %fu3;

    add.u32 %r19, %r9, %r6;
    @!%p5 bra Q4S_CHK1;
    mad.lo.u32 %r25, %r16, %r0, %r19; mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd3, %rd14;
    st.global.f32 [%rd14], %fg0; st.global.f32 [%rd14 + 32], %fg2;
Q4S_CHK1:
    @!%p6 bra Q4S_EXIT;
    mad.lo.u32 %r25, %r17, %r0, %r19; mul.wide.u32 %rd14, %r25, 4; add.u64 %rd14, %rd3, %rd14;
    st.global.f32 [%rd14], %fg1; st.global.f32 [%rd14 + 32], %fg3;
Q4S_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 30. ptq1_0_mma_pack16_n128_ovl: Interleaved SWAR unpack inside tile-pair 0..1
//     Tensor Core MMAs (bit-exact with n128; dispatched for 65..=128).
// -----------------------------------------------------------------------------
.visible .entry ptq1_0_mma_pack16_n128_ovl(
    .param .u64 p_w, .param .u64 p_xq8, .param .u64 p_y,
    .param .u32 p_rows, .param .u32 p_k, .param .u32 p_batch
)
{
    .shared .align 16 .u8  sm_x[16384];
    .shared .align 16 .f32 sm_dx[128];
    .reg .u64 %rd_wgl, %rd_wgg, %rd_gx, %rd_gdx, %rd_xstr, %rd_t0, %rd_t1, %rd_t2;
    .reg .u32 %r<38>;
    .reg .u32 %r_sx_st, %r_sdx_st, %r_sx_rd, %r_sdx_rd;
    .reg .u32 %r_szm, %r_szdx;
    .reg .u32 %ra<16>;
    .reg .u32 %rb<4>;
    .reg .u32 %rq<5>;
    .reg .f32 %f<64>;
    .reg .s32 %rs<16>;
    .reg .b16 %h<2>;
    .reg .f32 %fdw0, %fdw1, %fdx0, %fdx1, %fs<4>, %fc<4>;
    .reg .pred %p<10>, %p_dx;

    ld.param.u32 %r0, [p_rows]; ld.param.u32 %r1, [p_k]; ld.param.u32 %r2, [p_batch];
    mov.u32 %r3, %tid.x; shr.u32 %r4, %r3, 5; and.b32 %r5, %r3, 31;
    shr.u32 %r6, %r5, 2; and.b32 %r7, %r5, 3;
    mov.u32 %r8, %ctaid.y; shl.b32 %r8, %r8, 2; add.u32 %r8, %r8, %r4;
    shl.b32 %r9, %r8, 4; setp.lt.u32 %p5, %r9, %r0;
    mov.u32 %r10, %ctaid.x; shl.b32 %r10, %r10, 7;
    setp.ge.u32 %p0, %r10, %r2; @%p0 bra M128O_EXIT;
    shr.u32 %r11, %r1, 7; mov.u32 %r17, %nctaid.z; mov.u32 %r19, %ctaid.z;
    add.u32 %r12, %r11, %r17; sub.u32 %r12, %r12, 1; div.u32 %r12, %r12, %r17;
    mul.lo.u32 %r18, %r19, %r12; add.u32 %r25, %r18, %r12; min.u32 %r11, %r25, %r11;
    setp.ge.u32 %p6, %r18, %r11;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000; mov.f32 %f9, 0f00000000; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000; mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000; mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000;
    mov.f32 %f20, 0f00000000; mov.f32 %f21, 0f00000000; mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000;
    mov.f32 %f24, 0f00000000; mov.f32 %f25, 0f00000000; mov.f32 %f26, 0f00000000; mov.f32 %f27, 0f00000000;
    mov.f32 %f28, 0f00000000; mov.f32 %f29, 0f00000000; mov.f32 %f30, 0f00000000; mov.f32 %f31, 0f00000000;
    mov.f32 %f32, 0f00000000; mov.f32 %f33, 0f00000000; mov.f32 %f34, 0f00000000; mov.f32 %f35, 0f00000000;
    mov.f32 %f36, 0f00000000; mov.f32 %f37, 0f00000000; mov.f32 %f38, 0f00000000; mov.f32 %f39, 0f00000000;
    mov.f32 %f40, 0f00000000; mov.f32 %f41, 0f00000000; mov.f32 %f42, 0f00000000; mov.f32 %f43, 0f00000000;
    mov.f32 %f44, 0f00000000; mov.f32 %f45, 0f00000000; mov.f32 %f46, 0f00000000; mov.f32 %f47, 0f00000000;
    mov.f32 %f48, 0f00000000; mov.f32 %f49, 0f00000000; mov.f32 %f50, 0f00000000; mov.f32 %f51, 0f00000000;
    mov.f32 %f52, 0f00000000; mov.f32 %f53, 0f00000000; mov.f32 %f54, 0f00000000; mov.f32 %f55, 0f00000000;
    mov.f32 %f56, 0f00000000; mov.f32 %f57, 0f00000000; mov.f32 %f58, 0f00000000; mov.f32 %f59, 0f00000000;
    mov.f32 %f60, 0f00000000; mov.f32 %f61, 0f00000000; mov.f32 %f62, 0f00000000; mov.f32 %f63, 0f00000000;
    @%p6 bra M128O_STORE;
    sub.u32 %r36, %r11, %r18;
    shr.u32 %r25, %r0, 4; sub.u32 %r25, %r25, 1; min.u32 %r26, %r8, %r25;
    shr.u32 %r25, %r1, 7; mad.lo.u32 %r12, %r26, %r25, %r18;
    mul.wide.u32 %rd_t0, %r12, 448; mul.wide.u32 %rd_t1, %r5, 4; mul.wide.u32 %rd_t2, %r6, 4;
    ld.param.u64 %rd_wgl, [p_w]; add.u64 %rd_wgg, %rd_wgl, %rd_t0;
    add.u64 %rd_wgl, %rd_wgg, %rd_t1; add.u64 %rd_wgg, %rd_wgg, %rd_t2;
    and.b32 %r14, %r7, 1; setp.eq.u32 %p1, %r14, 0; selp.u32 %r35, 0x5410, 0x7610, %p1;
    setp.lt.u32 %p2, %r7, 2;
    add.u32 %r27, %r2, 7; shr.u32 %r27, %r27, 3;
    mul.wide.u32 %rd_xstr, %r27, 1152;
    cvt.u64.u32 %rd_t0, %r18; mul.lo.u64 %rd_t0, %rd_t0, %rd_xstr;
    shr.u32 %r28, %r10, 3; mul.wide.u32 %rd_t1, %r28, 1152; add.u64 %rd_t1, %rd_t1, %rd_t0;
    ld.param.u64 %rd_t2, [p_xq8]; add.u64 %rd_t1, %rd_t2, %rd_t1;
    shr.u32 %r29, %r3, 6; and.b32 %r30, %r3, 63;
    mul.lo.u32 %r31, %r29, 1152; shl.b32 %r32, %r30, 4; add.u32 %r31, %r31, %r32;
    cvt.u64.u32 %rd_gx, %r31; add.u64 %rd_gx, %rd_t1, %rd_gx;
    mov.u32 %r_sx_st, sm_x; shl.b32 %r31, %r3, 4; add.u32 %r_sx_st, %r_sx_st, %r31;
    add.u32 %r33, %r28, %r29; sub.u32 %r34, %r27, %r33;
    setp.gt.u32 %p0, %r27, %r33; selp.u32 %r_szm, %r34, 0, %p0;
    add.u32 %r34, %r28, 16; setp.le.u32 %p8, %r34, %r27;
    setp.lt.u32 %p_dx, %r3, 16;
    shr.u32 %r29, %r3, 1; and.b32 %r30, %r3, 1;
    add.u32 %r33, %r28, %r29; sub.u32 %r34, %r27, %r33;
    setp.gt.u32 %p0, %r27, %r33; selp.u32 %r_szdx, %r34, 0, %p0;
    mul.lo.u32 %r31, %r29, 1152; shl.b32 %r32, %r30, 4; add.u32 %r31, %r31, %r32; add.u32 %r31, %r31, 1024;
    cvt.u64.u32 %rd_gdx, %r31; add.u64 %rd_gdx, %rd_t1, %rd_gdx;
    mov.u32 %r_sdx_st, sm_dx; shl.b32 %r31, %r3, 4; add.u32 %r_sdx_st, %r_sdx_st, %r31;
    mov.u32 %r_sx_rd, sm_x; shl.b32 %r31, %r5, 3; add.u32 %r_sx_rd, %r_sx_rd, %r31;
    mov.u32 %r_sdx_rd, sm_dx; shl.b32 %r31, %r7, 3; add.u32 %r_sdx_rd, %r_sdx_rd, %r31;
    @!%p8 bra M128O_CPP_PRO;
    cp.async.cg.shared.global [%r_sx_st + 0], [%rd_gx + 0], 16;
    cp.async.cg.shared.global [%r_sx_st + 2048], [%rd_gx + 2304], 16;
    cp.async.cg.shared.global [%r_sx_st + 4096], [%rd_gx + 4608], 16;
    cp.async.cg.shared.global [%r_sx_st + 6144], [%rd_gx + 6912], 16;
    @%p_dx cp.async.cg.shared.global [%r_sdx_st + 0], [%rd_gdx + 0], 16;
    bra M128O_CPD_PRO;
M128O_CPP_PRO:
    setp.gt.u32 %p0, %r_szm, 0; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 0], [%rd_gx + 0], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 2; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 2048], [%rd_gx + 2304], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 4; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 4096], [%rd_gx + 4608], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 6; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 6144], [%rd_gx + 6912], 16, %r31;
    setp.gt.u32 %p0, %r_szdx, 0; selp.u32 %r31, 16, 0, %p0;
    @%p_dx cp.async.cg.shared.global [%r_sdx_st + 0], [%rd_gdx + 0], 16, %r31;
M128O_CPD_PRO:
    cp.async.commit_group;
    ld.global.nc.u32 %rq0, [%rd_wgl +   0];
    ld.global.nc.u32 %rq1, [%rd_wgl + 128];
    ld.global.nc.u32 %rq2, [%rd_wgl + 256];
    ld.global.nc.u32 %rq3, [%rd_wgg + 384];
    ld.global.nc.u32 %rq4, [%rd_wgg + 416];
    cp.async.wait_group 0; bar.sync 0;

M128O_LOOP:
    sub.u32 %r36, %r36, 1; setp.ne.u32 %p7, %r36, 0;
    @!%p8 bra M128O_CPP_C1;
    cp.async.cg.shared.global [%r_sx_st + 8192], [%rd_gx + 9216], 16;
    cp.async.cg.shared.global [%r_sx_st + 10240], [%rd_gx + 11520], 16;
    cp.async.cg.shared.global [%r_sx_st + 12288], [%rd_gx + 13824], 16;
    cp.async.cg.shared.global [%r_sx_st + 14336], [%rd_gx + 16128], 16;
    @%p_dx cp.async.cg.shared.global [%r_sdx_st + 256], [%rd_gdx + 9216], 16;
    bra M128O_CPD_C1;
M128O_CPP_C1:
    setp.gt.u32 %p0, %r_szm, 8; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 8192], [%rd_gx + 9216], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 10; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 10240], [%rd_gx + 11520], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 12; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 12288], [%rd_gx + 13824], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 14; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 14336], [%rd_gx + 16128], 16, %r31;
    setp.gt.u32 %p0, %r_szdx, 8; selp.u32 %r31, 16, 0, %p0;
    @%p_dx cp.async.cg.shared.global [%r_sdx_st + 256], [%rd_gdx + 9216], 16, %r31;
M128O_CPD_C1:
    cp.async.commit_group;
    add.u64 %rd_gx, %rd_gx, %rd_xstr;
    add.u64 %rd_gdx, %rd_gdx, %rd_xstr;
    mov.u32 %r20, %rq0; mov.u32 %r21, %rq1; mov.u32 %r22, %rq2; mov.u32 %r23, %rq3; mov.u32 %r24, %rq4;
    add.u64 %rd_wgl, %rd_wgl, 448; add.u64 %rd_wgg, %rd_wgg, 448;
    @%p7 ld.global.nc.u32 %rq0, [%rd_wgl +   0];
    @%p7 ld.global.nc.u32 %rq1, [%rd_wgl + 128];
    @%p7 ld.global.nc.u32 %rq2, [%rd_wgl + 256];
    @%p7 ld.global.nc.u32 %rq3, [%rd_wgg + 384];
    @%p7 ld.global.nc.u32 %rq4, [%rd_wgg + 416];
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    mov.s32 %rs4, 0; mov.s32 %rs5, 0; mov.s32 %rs6, 0; mov.s32 %rs7, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 0];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 1024];
    and.b32 %r34, %r20, 0x00ff00ff;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %ra0, %r17, %r16, 0x5410;
    prmt.b32 %ra2, %r17, %r16, 0x7632;
    mul.lo.u32 %r15, %r14, 3;
    prmt.b32 %r26, %r15, %r15, 0x0031;
    shr.u32 %r34, %r20, 8; and.b32 %r34, %r34, 0x00ff00ff;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %ra1, %r17, %r16, 0x5410;
    prmt.b32 %ra3, %r17, %r16, 0x7632;
    mul.lo.u32 %r15, %r14, 3;
    prmt.b32 %r27, %r15, %r15, 0x0031;
    add.u32 %ra0, %ra0, 0x7f7f7f7f; xor.b32 %ra0, %ra0, 0x80808080;
    add.u32 %ra1, %ra1, 0x7f7f7f7f; xor.b32 %ra1, %ra1, 0x80808080;
    add.u32 %ra2, %ra2, 0x7f7f7f7f; xor.b32 %ra2, %ra2, 0x80808080;
    add.u32 %ra3, %ra3, 0x7f7f7f7f; xor.b32 %ra3, %ra3, 0x80808080;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 256];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 1280];
    and.b32 %r34, %r21, 0x00ff00ff;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %ra4, %r17, %r16, 0x5410;
    prmt.b32 %ra6, %r17, %r16, 0x7632;
    mul.lo.u32 %r15, %r14, 3;
    prmt.b32 %r28, %r15, %r15, 0x0031;
    shr.u32 %r34, %r21, 8; and.b32 %r34, %r34, 0x00ff00ff;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %ra5, %r17, %r16, 0x5410;
    prmt.b32 %ra7, %r17, %r16, 0x7632;
    mul.lo.u32 %r15, %r14, 3;
    prmt.b32 %r29, %r15, %r15, 0x0031;
    add.u32 %ra4, %ra4, 0x7f7f7f7f; xor.b32 %ra4, %ra4, 0x80808080;
    add.u32 %ra5, %ra5, 0x7f7f7f7f; xor.b32 %ra5, %ra5, 0x80808080;
    add.u32 %ra6, %ra6, 0x7f7f7f7f; xor.b32 %ra6, %ra6, 0x80808080;
    add.u32 %ra7, %ra7, 0x7f7f7f7f; xor.b32 %ra7, %ra7, 0x80808080;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 512];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 1536];
    and.b32 %r34, %r22, 0x00ff00ff;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %ra8, %r17, %r16, 0x5410;
    prmt.b32 %ra10, %r17, %r16, 0x7632;
    mul.lo.u32 %r15, %r14, 3;
    prmt.b32 %r30, %r15, %r15, 0x0031;
    shr.u32 %r34, %r22, 8; and.b32 %r34, %r34, 0x00ff00ff;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %ra9, %r17, %r16, 0x5410;
    prmt.b32 %ra11, %r17, %r16, 0x7632;
    mul.lo.u32 %r15, %r14, 3;
    prmt.b32 %r31, %r15, %r15, 0x0031;
    add.u32 %ra8, %ra8, 0x7f7f7f7f; xor.b32 %ra8, %ra8, 0x80808080;
    add.u32 %ra9, %ra9, 0x7f7f7f7f; xor.b32 %ra9, %ra9, 0x80808080;
    add.u32 %ra10, %ra10, 0x7f7f7f7f; xor.b32 %ra10, %ra10, 0x80808080;
    add.u32 %ra11, %ra11, 0x7f7f7f7f; xor.b32 %ra11, %ra11, 0x80808080;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 768];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 1792];
    shr.u32 %r32, %r23, 16; selp.u32 %r33, %r23, %r32, %p2;
    prmt.b32 %r34, %r33, 0, 0x4140;
    mul.lo.u32 %r15, %r34, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r17, %r15, %r16, 0x7351;
    mul.lo.u32 %r15, %r14, 3; and.b32 %r14, %r15, 0x00ff00ff;
    mul.lo.u32 %r16, %r14, 3; and.b32 %r14, %r16, 0x00ff00ff;
    prmt.b32 %r16, %r15, %r16, 0x7351;
    prmt.b32 %r32, %r17, %r16, 0x5410;
    prmt.b32 %r33, %r17, %r16, 0x7632;
    prmt.b32 %ra12, %r26, %r28, 0x5410;
    prmt.b32 %ra13, %r27, %r29, 0x5410;
    prmt.b32 %ra14, %r30, %r32, %r35;
    prmt.b32 %ra15, %r31, %r33, %r35;
    add.u32 %ra12, %ra12, 0x7f7f7f7f; xor.b32 %ra12, %ra12, 0x80808080;
    add.u32 %ra13, %ra13, 0x7f7f7f7f; xor.b32 %ra13, %ra13, 0x80808080;
    add.u32 %ra14, %ra14, 0x7f7f7f7f; xor.b32 %ra14, %ra14, 0x80808080;
    add.u32 %ra15, %ra15, 0x7f7f7f7f; xor.b32 %ra15, %ra15, 0x80808080;
    mov.b32 {%h0, %h1}, %r24; cvt.f32.f16 %fdw0, %h0; cvt.f32.f16 %fdw1, %h1;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mov.s32 %rs8, 0; mov.s32 %rs9, 0; mov.s32 %rs10, 0; mov.s32 %rs11, 0;
    mov.s32 %rs12, 0; mov.s32 %rs13, 0; mov.s32 %rs14, 0; mov.s32 %rs15, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 2048];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 3072];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 0];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs0; fma.rn.f32 %f0, %fc0, %fs0, %f0;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs1; fma.rn.f32 %f1, %fc1, %fs1, %f1;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 2304];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 3328];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs2; fma.rn.f32 %f2, %fc2, %fs2, %f2;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs3; fma.rn.f32 %f3, %fc3, %fs3, %f3;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 2560];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 3584];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 32];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs4; fma.rn.f32 %f4, %fc0, %fs0, %f4;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs5; fma.rn.f32 %f5, %fc1, %fs1, %f5;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 2816];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 3840];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs6; fma.rn.f32 %f6, %fc2, %fs2, %f6;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs7; fma.rn.f32 %f7, %fc3, %fs3, %f7;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    mov.s32 %rs4, 0; mov.s32 %rs5, 0; mov.s32 %rs6, 0; mov.s32 %rs7, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 4096];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 5120];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 64];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs8; fma.rn.f32 %f8, %fc0, %fs0, %f8;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs9; fma.rn.f32 %f9, %fc1, %fs1, %f9;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 4352];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 5376];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs10; fma.rn.f32 %f10, %fc2, %fs2, %f10;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs11; fma.rn.f32 %f11, %fc3, %fs3, %f11;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 4608];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 5632];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 96];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs12; fma.rn.f32 %f12, %fc0, %fs0, %f12;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs13; fma.rn.f32 %f13, %fc1, %fs1, %f13;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 4864];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 5888];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs14; fma.rn.f32 %f14, %fc2, %fs2, %f14;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs15; fma.rn.f32 %f15, %fc3, %fs3, %f15;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mov.s32 %rs8, 0; mov.s32 %rs9, 0; mov.s32 %rs10, 0; mov.s32 %rs11, 0;
    mov.s32 %rs12, 0; mov.s32 %rs13, 0; mov.s32 %rs14, 0; mov.s32 %rs15, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 6144];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 7168];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 128];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs0; fma.rn.f32 %f16, %fc0, %fs0, %f16;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs1; fma.rn.f32 %f17, %fc1, %fs1, %f17;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 6400];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 7424];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs2; fma.rn.f32 %f18, %fc2, %fs2, %f18;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs3; fma.rn.f32 %f19, %fc3, %fs3, %f19;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 6656];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 7680];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 160];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs4; fma.rn.f32 %f20, %fc0, %fs0, %f20;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs5; fma.rn.f32 %f21, %fc1, %fs1, %f21;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 6912];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 7936];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs6; fma.rn.f32 %f22, %fc2, %fs2, %f22;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs7; fma.rn.f32 %f23, %fc3, %fs3, %f23;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 192];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs8; fma.rn.f32 %f24, %fc0, %fs0, %f24;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs9; fma.rn.f32 %f25, %fc1, %fs1, %f25;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs10; fma.rn.f32 %f26, %fc2, %fs2, %f26;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs11; fma.rn.f32 %f27, %fc3, %fs3, %f27;
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 224];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs12; fma.rn.f32 %f28, %fc0, %fs0, %f28;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs13; fma.rn.f32 %f29, %fc1, %fs1, %f29;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs14; fma.rn.f32 %f30, %fc2, %fs2, %f30;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs15; fma.rn.f32 %f31, %fc3, %fs3, %f31;
    cp.async.wait_group 0; bar.sync 0;
    @!%p7 bra M128O_NO_NEXT;
    @!%p8 bra M128O_CPP_N0;
    cp.async.cg.shared.global [%r_sx_st + 0], [%rd_gx + 0], 16;
    cp.async.cg.shared.global [%r_sx_st + 2048], [%rd_gx + 2304], 16;
    cp.async.cg.shared.global [%r_sx_st + 4096], [%rd_gx + 4608], 16;
    cp.async.cg.shared.global [%r_sx_st + 6144], [%rd_gx + 6912], 16;
    @%p_dx cp.async.cg.shared.global [%r_sdx_st + 0], [%rd_gdx + 0], 16;
    bra M128O_CPD_N0;
M128O_CPP_N0:
    setp.gt.u32 %p0, %r_szm, 0; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 0], [%rd_gx + 0], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 2; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 2048], [%rd_gx + 2304], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 4; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 4096], [%rd_gx + 4608], 16, %r31;
    setp.gt.u32 %p0, %r_szm, 6; selp.u32 %r31, 16, 0, %p0;
    cp.async.cg.shared.global [%r_sx_st + 6144], [%rd_gx + 6912], 16, %r31;
    setp.gt.u32 %p0, %r_szdx, 0; selp.u32 %r31, 16, 0, %p0;
    @%p_dx cp.async.cg.shared.global [%r_sdx_st + 0], [%rd_gdx + 0], 16, %r31;
M128O_CPD_N0:
    cp.async.commit_group;
M128O_NO_NEXT:
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    mov.s32 %rs4, 0; mov.s32 %rs5, 0; mov.s32 %rs6, 0; mov.s32 %rs7, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 8192];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 9216];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 8448];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 9472];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 8704];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 9728];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 8960];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 9984];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mov.s32 %rs8, 0; mov.s32 %rs9, 0; mov.s32 %rs10, 0; mov.s32 %rs11, 0;
    mov.s32 %rs12, 0; mov.s32 %rs13, 0; mov.s32 %rs14, 0; mov.s32 %rs15, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 10240];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 11264];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 256];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs0; fma.rn.f32 %f32, %fc0, %fs0, %f32;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs1; fma.rn.f32 %f33, %fc1, %fs1, %f33;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 10496];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 11520];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs2; fma.rn.f32 %f34, %fc2, %fs2, %f34;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs3; fma.rn.f32 %f35, %fc3, %fs3, %f35;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 10752];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 11776];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 288];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs4; fma.rn.f32 %f36, %fc0, %fs0, %f36;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs5; fma.rn.f32 %f37, %fc1, %fs1, %f37;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 11008];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 12032];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs6; fma.rn.f32 %f38, %fc2, %fs2, %f38;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs7; fma.rn.f32 %f39, %fc3, %fs3, %f39;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    mov.s32 %rs4, 0; mov.s32 %rs5, 0; mov.s32 %rs6, 0; mov.s32 %rs7, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 12288];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 13312];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 320];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs8; fma.rn.f32 %f40, %fc0, %fs0, %f40;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs9; fma.rn.f32 %f41, %fc1, %fs1, %f41;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 12544];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 13568];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs10; fma.rn.f32 %f42, %fc2, %fs2, %f42;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs11; fma.rn.f32 %f43, %fc3, %fs3, %f43;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 12800];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 13824];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 352];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs12; fma.rn.f32 %f44, %fc0, %fs0, %f44;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs13; fma.rn.f32 %f45, %fc1, %fs1, %f45;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 13056];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 14080];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs0, %rs1, %rs2, %rs3};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs14; fma.rn.f32 %f46, %fc2, %fs2, %f46;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs15; fma.rn.f32 %f47, %fc3, %fs3, %f47;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs4, %rs5, %rs6, %rs7};
    mov.s32 %rs8, 0; mov.s32 %rs9, 0; mov.s32 %rs10, 0; mov.s32 %rs11, 0;
    mov.s32 %rs12, 0; mov.s32 %rs13, 0; mov.s32 %rs14, 0; mov.s32 %rs15, 0;
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 14336];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 15360];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra0, %ra1, %ra2, %ra3}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 384];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs0; fma.rn.f32 %f48, %fc0, %fs0, %f48;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs1; fma.rn.f32 %f49, %fc1, %fs1, %f49;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra0, %ra1, %ra2, %ra3}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 14592];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 15616];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra4, %ra5, %ra6, %ra7}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs2; fma.rn.f32 %f50, %fc2, %fs2, %f50;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs3; fma.rn.f32 %f51, %fc3, %fs3, %f51;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra4, %ra5, %ra6, %ra7}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 14848];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 15872];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra8, %ra9, %ra10, %ra11}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 416];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs4; fma.rn.f32 %f52, %fc0, %fs0, %f52;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs5; fma.rn.f32 %f53, %fc1, %fs1, %f53;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra8, %ra9, %ra10, %ra11}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.u32 {%rb0, %rb1}, [%r_sx_rd + 15104];
    ld.shared.v2.u32 {%rb2, %rb3}, [%r_sx_rd + 16128];
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs8, %rs9, %rs10, %rs11}, {%ra12, %ra13, %ra14, %ra15}, {%rb0, %rb1}, {%rs8, %rs9, %rs10, %rs11};
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs6; fma.rn.f32 %f54, %fc2, %fs2, %f54;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs7; fma.rn.f32 %f55, %fc3, %fs3, %f55;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs12, %rs13, %rs14, %rs15}, {%ra12, %ra13, %ra14, %ra15}, {%rb2, %rb3}, {%rs12, %rs13, %rs14, %rs15};
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 448];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs8; fma.rn.f32 %f56, %fc0, %fs0, %f56;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs9; fma.rn.f32 %f57, %fc1, %fs1, %f57;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs10; fma.rn.f32 %f58, %fc2, %fs2, %f58;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs11; fma.rn.f32 %f59, %fc3, %fs3, %f59;
    ld.shared.v2.f32 {%fdx0, %fdx1}, [%r_sdx_rd + 480];
    mul.f32 %fs0, %fdw0, %fdx0; cvt.rn.f32.s32 %fc0, %rs12; fma.rn.f32 %f60, %fc0, %fs0, %f60;
    mul.f32 %fs1, %fdw0, %fdx1; cvt.rn.f32.s32 %fc1, %rs13; fma.rn.f32 %f61, %fc1, %fs1, %f61;
    mul.f32 %fs2, %fdw1, %fdx0; cvt.rn.f32.s32 %fc2, %rs14; fma.rn.f32 %f62, %fc2, %fs2, %f62;
    mul.f32 %fs3, %fdw1, %fdx1; cvt.rn.f32.s32 %fc3, %rs15; fma.rn.f32 %f63, %fc3, %fs3, %f63;
    @!%p7 bra M128O_STORE;
    cp.async.wait_group 0; bar.sync 0;
    bra M128O_LOOP;
M128O_STORE:
    @!%p5 bra M128O_EXIT;
    add.u32 %r14, %r9, %r6; add.u32 %r15, %r14, 8; shl.b32 %r16, %r7, 1;
    mul.lo.u32 %r20, %r2, %r0; mul.lo.u32 %r20, %r19, %r20;
    ld.param.u64 %rd_t2, [p_y]; mul.wide.u32 %rd_t0, %r20, 4; add.u64 %rd_t2, %rd_t2, %rd_t0;
    setp.lt.u32 %p1, %r14, %r0; setp.lt.u32 %p2, %r15, %r0;
    add.u32 %r21, %r10, 0; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f0; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f2;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f1; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f3;
    add.u32 %r21, %r10, 8; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f4; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f6;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f5; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f7;
    add.u32 %r21, %r10, 16; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f8; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f10;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f9; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f11;
    add.u32 %r21, %r10, 24; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f12; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f14;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f13; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f15;
    add.u32 %r21, %r10, 32; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f16; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f18;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f17; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f19;
    add.u32 %r21, %r10, 40; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f20; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f22;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f21; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f23;
    add.u32 %r21, %r10, 48; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f24; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f26;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f25; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f27;
    add.u32 %r21, %r10, 56; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f28; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f30;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f29; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f31;
    add.u32 %r21, %r10, 64; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f32; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f34;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f33; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f35;
    add.u32 %r21, %r10, 72; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f36; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f38;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f37; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f39;
    add.u32 %r21, %r10, 80; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f40; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f42;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f41; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f43;
    add.u32 %r21, %r10, 88; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f44; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f46;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f45; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f47;
    add.u32 %r21, %r10, 96; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f48; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f50;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f49; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f51;
    add.u32 %r21, %r10, 104; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f52; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f54;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f53; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f55;
    add.u32 %r21, %r10, 112; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f56; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f58;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f57; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f59;
    add.u32 %r21, %r10, 120; add.u32 %r21, %r21, %r16; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f60; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f62;
    add.u32 %r21, %r21, 1; setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p3, %p1; mad.lo.u32 %r22, %r21, %r0, %r14; mul.wide.u32 %rd_t0, %r22, 4; add.u64 %rd_t0, %rd_t2, %rd_t0;
    @%p4 st.global.f32 [%rd_t0], %f61; and.pred %p4, %p3, %p2; @%p4 st.global.f32 [%rd_t0 + 32], %f63;
M128O_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 31. bonsai_splitk_add_rmsnorm_fwht_g5_f32: 5-CTA cooperative Split-K reduce +
//     residual add + RMSNorm + optional norm_out + FWHT_1024 + Q8_PTQ pack16
//     for decode/verify batches (batch <= 8, dim == 5120). Zero-reset monotone
//     release/acquire/relaxed.gpu sync (CUDA-Graph safe, B=1 vs B=8 bit-exact).
// -----------------------------------------------------------------------------
.visible .entry bonsai_splitk_add_rmsnorm_fwht_g5_f32(
    .param .u64 p_h,
    .param .u64 p_part,
    .param .u64 p_nw,
    .param .u64 p_nout,
    .param .u64 p_signs,
    .param .u64 p_q8,
    .param .u64 p_sync,
    .param .f32 p_eps,
    .param .u32 p_batch,
    .param .u32 p_sk,
    .param .u32 p_wnorm
)
    .maxntid 256, 1, 1
{
    .shared .align 16 .f32 sm_x[1024];
    .shared .align 16 .u8  sm_q[1024];
    .shared .align 16 .f32 sm_red[8];
    .reg .u64 %rd<16>;
    .reg .u32 %r<44>;
    .reg .s32 %rs<4>;
    .reg .f32 %f<20>, %fw<16>;
    .reg .pred %p<12>;

    ld.param.u64 %rd0, [p_h];
    ld.param.u64 %rd1, [p_part];
    ld.param.u64 %rd2, [p_nw];
    ld.param.u64 %rd3, [p_nout];
    ld.param.u64 %rd4, [p_signs];
    ld.param.u64 %rd5, [p_q8];
    ld.param.u64 %rd6, [p_sync];
    ld.param.f32 %f15, [p_eps];
    ld.param.u32 %r1,  [p_batch];
    ld.param.u32 %r2,  [p_sk];
    ld.param.u32 %r0,  [p_wnorm];

    mov.u32 %r3, %ctaid.x;   // blk in 0..4 (1024-elem Hadamard block)
    mov.u32 %r4, %ctaid.y;   // tok in 0..batch-1
    mov.u32 %r5, %tid.x;     // 0..255
    setp.ge.u32 %p0, %r4, %r1; @%p0 bra G5_EXIT;

    shr.u32 %r6, %r5, 5;     // warp 0..7
    and.b32 %r7, %r5, 31;    // lane 0..31
    shl.b32 %r8, %r3, 3; add.u32 %r8, %r8, %r6; // blk128 in 0..39

    // Element offset within row: c0 = blk*1024 + tid*4 (aligned to 4 floats = 16 B)
    shl.b32 %r9, %r3, 10; shl.b32 %r10, %r5, 2; add.u32 %r9, %r9, %r10; // c0
    mad.lo.u32 %r11, %r4, 5120, %r9;           // tok*5120 + c0
    mul.wide.u32 %rd7, %r11, 4;                // byte offset in h / nout / slice
    add.u64 %rd8, %rd0, %rd7;                  // h_ptr
    add.u64 %rd9, %rd1, %rd7;                  // part_ptr[slice 0]
    mul.lo.u32 %r12, %r1, 5120;
    mul.wide.u32 %rd10, %r12, 4;               // slice_stride_bytes = batch * 5120 * 4

    // Load h_v4 early to overlap with split-K loads.
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd8];

    // Reduce sk slices (fast paths for sk=6, sk=8, sk=1 + general loop)
    setp.eq.u32 %p1, %r2, 8; @%p1 bra G5_SK8;
    setp.eq.u32 %p1, %r2, 6; @%p1 bra G5_SK6;
    setp.eq.u32 %p1, %r2, 1; @%p1 bra G5_SK1;
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.u32 %r12, 0;
G5_SKGEN:
    setp.ge.u32 %p1, %r12, %r2; @%p1 bra G5_ADDH;
    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd9];
    add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9; add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;
    add.u64 %rd9, %rd9, %rd10; add.u32 %r12, %r12, 1; bra G5_SKGEN;

G5_SK1:
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd9];
    bra G5_ADDH;

G5_SK6:
    add.u64 %rd11, %rd9, %rd10;
    add.u64 %rd12, %rd11, %rd10;
    add.u64 %rd13, %rd12, %rd10;
    add.u64 %rd14, %rd13, %rd10;
    add.u64 %rd15, %rd14, %rd10;
    ld.global.nc.v4.f32 {%f0,  %f1,  %f2,  %f3},  [%rd9];
    ld.global.nc.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd11];
    ld.global.nc.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [%rd12];
    ld.global.nc.v4.f32 {%fw4, %fw5, %fw6, %fw7}, [%rd13];
    ld.global.nc.v4.f32 {%fw8, %fw9, %fw10,%fw11},[%rd14];
    ld.global.nc.v4.f32 {%fw12,%fw13,%fw14,%fw15},[%rd15];
    add.f32 %f0, %f0, %f8;   add.f32 %f1, %f1, %f9;   add.f32 %f2, %f2, %f10;  add.f32 %f3, %f3, %f11;
    add.f32 %f0, %f0, %fw0;  add.f32 %f1, %f1, %fw1;  add.f32 %f2, %f2, %fw2;  add.f32 %f3, %f3, %fw3;
    add.f32 %f0, %f0, %fw4;  add.f32 %f1, %f1, %fw5;  add.f32 %f2, %f2, %fw6;  add.f32 %f3, %f3, %fw7;
    add.f32 %f0, %f0, %fw8;  add.f32 %f1, %f1, %fw9;  add.f32 %f2, %f2, %fw10; add.f32 %f3, %f3, %fw11;
    add.f32 %f0, %f0, %fw12; add.f32 %f1, %f1, %fw13; add.f32 %f2, %f2, %fw14; add.f32 %f3, %f3, %fw15;
    bra G5_ADDH;

G5_SK8:
    add.u64 %rd11, %rd9,  %rd10;
    add.u64 %rd12, %rd11, %rd10;
    add.u64 %rd13, %rd12, %rd10;
    ld.global.nc.v4.f32 {%f0,  %f1,  %f2,  %f3},  [%rd9];
    ld.global.nc.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd11];
    ld.global.nc.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [%rd12];
    ld.global.nc.v4.f32 {%fw4, %fw5, %fw6, %fw7}, [%rd13];
    add.u64 %rd9,  %rd13, %rd10;
    add.u64 %rd11, %rd9,  %rd10;
    add.u64 %rd12, %rd11, %rd10;
    add.u64 %rd13, %rd12, %rd10;
    ld.global.nc.v4.f32 {%fw8, %fw9, %fw10,%fw11},[%rd9];
    ld.global.nc.v4.f32 {%fw12,%fw13,%fw14,%fw15},[%rd11];
    add.f32 %f0, %f0, %f8;   add.f32 %f1, %f1, %f9;   add.f32 %f2, %f2, %f10;  add.f32 %f3, %f3, %f11;
    add.f32 %f0, %f0, %fw0;  add.f32 %f1, %f1, %fw1;  add.f32 %f2, %f2, %fw2;  add.f32 %f3, %f3, %fw3;
    add.f32 %f0, %f0, %fw4;  add.f32 %f1, %f1, %fw5;  add.f32 %f2, %f2, %fw6;  add.f32 %f3, %f3, %fw7;
    ld.global.nc.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd12];
    ld.global.nc.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [%rd13];
    add.f32 %f0, %f0, %fw8;  add.f32 %f1, %f1, %fw9;  add.f32 %f2, %f2, %fw10; add.f32 %f3, %f3, %fw11;
    add.f32 %f0, %f0, %fw12; add.f32 %f1, %f1, %fw13; add.f32 %f2, %f2, %fw14; add.f32 %f3, %f3, %fw15;
    add.f32 %f0, %f0, %f8;   add.f32 %f1, %f1, %f9;   add.f32 %f2, %f2, %f10;  add.f32 %f3, %f3, %f11;
    add.f32 %f0, %f0, %fw0;  add.f32 %f1, %f1, %fw1;  add.f32 %f2, %f2, %fw2;  add.f32 %f3, %f3, %fw3;

G5_ADDH:
    // Residual add h += sum, store back to h, keep in %f0..%f3.
    add.f32 %f0, %f4, %f0; add.f32 %f1, %f5, %f1; add.f32 %f2, %f6, %f2; add.f32 %f3, %f7, %f3;
    st.global.v4.f32 [%rd8], {%f0, %f1, %f2, %f3};

    // Preload norm_w and signs while computing local sum-of-squares.
    mul.wide.u32 %rd9, %r9, 4;
    add.u64 %rd10, %rd2, %rd9; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd10];
    add.u64 %rd11, %rd4, %rd9; ld.global.nc.v4.f32 {%f16,%f17,%f18,%f19}, [%rd11];

    // Partial ss over this 1024-elem block
    mul.f32 %f8, %f0, %f0;
    fma.rn.f32 %f8, %f1, %f1, %f8;
    fma.rn.f32 %f8, %f2, %f2, %f8;
    fma.rn.f32 %f8, %f3, %f3, %f8;
    shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 31, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 31, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 31, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 31, 0xffffffff; add.f32 %f8, %f8, %f9;

    mov.u32 %r13, sm_red;
    setp.eq.u32 %p1, %r7, 0;
    shl.b32 %r14, %r6, 2; add.u32 %r15, %r13, %r14;
    @%p1 st.shared.f32 [%r15], %f8;
    bar.sync 0;

    // Thread 0 publishes block partial ss and spins until all 5 CTAs of tok arrive.
    setp.ne.u32 %p1, %r5, 0; @%p1 bra G5_WAIT_INV;
    ld.shared.f32 %f8,  [%r13 +  0]; ld.shared.f32 %f9,  [%r13 +  4]; add.f32 %f8, %f8, %f9;
    ld.shared.f32 %f9,  [%r13 +  8]; add.f32 %f8, %f8, %f9;
    ld.shared.f32 %f9,  [%r13 + 12]; add.f32 %f8, %f8, %f9;
    ld.shared.f32 %f9,  [%r13 + 16]; add.f32 %f8, %f8, %f9;
    ld.shared.f32 %f9,  [%r13 + 20]; add.f32 %f8, %f8, %f9;
    ld.shared.f32 %f9,  [%r13 + 24]; add.f32 %f8, %f8, %f9;
    ld.shared.f32 %f9,  [%r13 + 28]; add.f32 %f8, %f8, %f9;

    // sync_tok = sync + tok * 64; part_ptr = sync_tok + blk*4; flag_ptr = sync_tok + 32 + blk*4
    mul.wide.u32 %rd12, %r4, 64; add.u64 %rd12, %rd6, %rd12;
    mul.wide.u32 %rd13, %r3, 4;
    add.u64 %rd14, %rd12, %rd13;           // &partials[tok][blk]
    add.u64 %rd15, %rd14, 32;              // &flags[tok][blk]
    ld.relaxed.gpu.global.u32 %r38, [%rd15];
    add.u32 %r38, %r38, 1;                 // next_gen = old_gen + 1
    st.relaxed.gpu.global.f32 [%rd14], %f8;
    st.release.gpu.global.u32 [%rd15], %r38;

    // Wait for all 5 CTAs of tok to reach next_gen (deterministic order 0..4!)
G5_SPIN0:
    ld.acquire.gpu.global.u32 %r39, [%rd12 + 32]; setp.ne.u32 %p2, %r39, %r38; @%p2 bra G5_SPIN0;
G5_SPIN1:
    ld.acquire.gpu.global.u32 %r39, [%rd12 + 36]; setp.ne.u32 %p2, %r39, %r38; @%p2 bra G5_SPIN1;
G5_SPIN2:
    ld.acquire.gpu.global.u32 %r39, [%rd12 + 40]; setp.ne.u32 %p2, %r39, %r38; @%p2 bra G5_SPIN2;
G5_SPIN3:
    ld.acquire.gpu.global.u32 %r39, [%rd12 + 44]; setp.ne.u32 %p2, %r39, %r38; @%p2 bra G5_SPIN3;
G5_SPIN4:
    ld.acquire.gpu.global.u32 %r39, [%rd12 + 48]; setp.ne.u32 %p2, %r39, %r38; @%p2 bra G5_SPIN4;

    ld.relaxed.gpu.global.f32 %f8, [%rd12 +  0];
    ld.relaxed.gpu.global.f32 %f9, [%rd12 +  4]; add.f32 %f8, %f8, %f9;
    ld.relaxed.gpu.global.f32 %f9, [%rd12 +  8]; add.f32 %f8, %f8, %f9;
    ld.relaxed.gpu.global.f32 %f9, [%rd12 + 12]; add.f32 %f8, %f8, %f9;
    ld.relaxed.gpu.global.f32 %f9, [%rd12 + 16]; add.f32 %f8, %f8, %f9;
    // inv_rms = 1.0 / sqrt(tot_ss / 5120.0 + eps)
    div.rn.f32 %f8, %f8, 0f45a00000;       // / 5120.0f
    add.f32 %f8, %f8, %f15;
    sqrt.rn.f32 %f8, %f8;
    div.rn.f32 %f8, 0f3f800000, %f8;
    st.shared.f32 [%r13], %f8;

G5_WAIT_INV:
    bar.sync 0;
    ld.shared.f32 %f12, [%r13];

    // RMSNorm: out = h * inv_rms * norm_w
    mul.f32 %f0, %f0, %f12; mul.f32 %f1, %f1, %f12; mul.f32 %f2, %f2, %f12; mul.f32 %f3, %f3, %f12;
    mul.f32 %f0, %f0, %f4;  mul.f32 %f1, %f1, %f5;  mul.f32 %f2, %f2, %f6;  mul.f32 %f3, %f3, %f7;

    // Optional store to norm_out (needed ONLY before GDN layers and output_norm!)
    setp.ne.u32 %p1, %r0, 0;
    @!%p1 bra G5_SKIP_NOUT;
    add.u64 %rd10, %rd3, %rd7;
    st.global.v4.f32 [%rd10], {%f0, %f1, %f2, %f3};
G5_SKIP_NOUT:

    // Multiply by Hadamard signs + exact 1024-pt FWHT + Q8_PTQ pack (matches fwht_1024_quant_ptq1_f32!)
    mul.f32 %f0, %f0, %f16; mul.f32 %f1, %f1, %f17; mul.f32 %f2, %f2, %f18; mul.f32 %f3, %f3, %f19;

    add.f32 %f8,  %f0, %f1; sub.f32 %f9,  %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0,  %f8, %f10; sub.f32 %f2, %f8, %f10;
    add.f32 %f1,  %f9, %f11; sub.f32 %f3, %f9, %f11;

    and.b32 %r12, %r7, 1; setp.ne.u32 %p1, %r12, 0;
    shfl.sync.bfly.b32 %f8, %f0, 1, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f1, 1, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f2, 1, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f3, 1, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p1;
    and.b32 %r12, %r7, 2; setp.ne.u32 %p1, %r12, 0;
    shfl.sync.bfly.b32 %f8, %f0, 2, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f1, 2, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f2, 2, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f3, 2, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p1;
    and.b32 %r12, %r7, 4; setp.ne.u32 %p1, %r12, 0;
    shfl.sync.bfly.b32 %f8, %f0, 4, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f1, 4, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f2, 4, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f3, 4, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p1;
    and.b32 %r12, %r7, 8; setp.ne.u32 %p1, %r12, 0;
    shfl.sync.bfly.b32 %f8, %f0, 8, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f1, 8, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f2, 8, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f3, 8, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p1;
    and.b32 %r12, %r7, 16; setp.ne.u32 %p1, %r12, 0;
    shfl.sync.bfly.b32 %f8, %f0, 16, 31, 0xffffffff; add.f32 %f9, %f0, %f8; sub.f32 %f10, %f8, %f0; selp.f32 %f0, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f1, 16, 31, 0xffffffff; add.f32 %f9, %f1, %f8; sub.f32 %f10, %f8, %f1; selp.f32 %f1, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f2, 16, 31, 0xffffffff; add.f32 %f9, %f2, %f8; sub.f32 %f10, %f8, %f2; selp.f32 %f2, %f10, %f9, %p1;
    shfl.sync.bfly.b32 %f8, %f3, 16, 31, 0xffffffff; add.f32 %f9, %f3, %f8; sub.f32 %f10, %f8, %f3; selp.f32 %f3, %f10, %f9, %p1;

    // Separate sm_red[8] holds inv_rms, so sm_x is unaliased and safe to write with zero extra barrier.
    mov.u32 %r13, sm_x;
    shl.b32 %r14, %r6, 9; shl.b32 %r15, %r7, 4;
    add.u32 %r16, %r13, %r14; add.u32 %r16, %r16, %r15;
    st.shared.v4.f32 [%r16], {%f0, %f1, %f2, %f3};
    bar.sync 0;

    and.b32 %r12, %r6, 1; setp.ne.u32 %p6, %r12, 0;
    and.b32 %r12, %r6, 2; setp.ne.u32 %p7, %r12, 0;
    and.b32 %r12, %r6, 4; setp.ne.u32 %p8, %r12, 0;
    add.u32 %r16, %r13, %r15;
    ld.shared.v4.f32 {%fw0,  %fw1,  %fw2,  %fw3},  [%r16 +    0];
    ld.shared.v4.f32 {%fw4,  %fw5,  %fw6,  %fw7},  [%r16 +  512];
    ld.shared.v4.f32 {%fw8,  %fw9,  %fw10, %fw11}, [%r16 + 1024];
    ld.shared.v4.f32 {%fw12, %fw13, %fw14, %fw15}, [%r16 + 1536];
    @!%p6 add.f32 %f8,  %fw0,  %fw4;  @%p6 sub.f32 %f8,  %fw0,  %fw4;
    @!%p6 add.f32 %f9,  %fw8,  %fw12; @%p6 sub.f32 %f9,  %fw8,  %fw12;
    @!%p7 add.f32 %f0,  %f8,   %f9;   @%p7 sub.f32 %f0,  %f8,   %f9;
    @!%p6 add.f32 %f8,  %fw1,  %fw5;  @%p6 sub.f32 %f8,  %fw1,  %fw5;
    @!%p6 add.f32 %f9,  %fw9,  %fw13; @%p6 sub.f32 %f9,  %fw9,  %fw13;
    @!%p7 add.f32 %f1,  %f8,   %f9;   @%p7 sub.f32 %f1,  %f8,   %f9;
    @!%p6 add.f32 %f8,  %fw2,  %fw6;  @%p6 sub.f32 %f8,  %fw2,  %fw6;
    @!%p6 add.f32 %f9,  %fw10, %fw14; @%p6 sub.f32 %f9,  %fw10, %fw14;
    @!%p7 add.f32 %f2,  %f8,   %f9;   @%p7 sub.f32 %f2,  %f8,   %f9;
    @!%p6 add.f32 %f8,  %fw3,  %fw7;  @%p6 sub.f32 %f8,  %fw3,  %fw7;
    @!%p6 add.f32 %f9,  %fw11, %fw15; @%p6 sub.f32 %f9,  %fw11, %fw15;
    @!%p7 add.f32 %f3,  %f8,   %f9;   @%p7 sub.f32 %f3,  %f8,   %f9;
    ld.shared.v4.f32 {%fw0,  %fw1,  %fw2,  %fw3},  [%r16 + 2048];
    ld.shared.v4.f32 {%fw4,  %fw5,  %fw6,  %fw7},  [%r16 + 2560];
    ld.shared.v4.f32 {%fw8,  %fw9,  %fw10, %fw11}, [%r16 + 3072];
    ld.shared.v4.f32 {%fw12, %fw13, %fw14, %fw15}, [%r16 + 3584];
    @!%p6 add.f32 %f8,  %fw0,  %fw4;  @%p6 sub.f32 %f8,  %fw0,  %fw4;
    @!%p6 add.f32 %f9,  %fw8,  %fw12; @%p6 sub.f32 %f9,  %fw8,  %fw12;
    @!%p7 add.f32 %f10, %f8,   %f9;   @%p7 sub.f32 %f10, %f8,   %f9;
    @!%p8 add.f32 %f0,  %f0,   %f10;  @%p8 sub.f32 %f0,  %f0,   %f10;
    @!%p6 add.f32 %f8,  %fw1,  %fw5;  @%p6 sub.f32 %f8,  %fw1,  %fw5;
    @!%p6 add.f32 %f9,  %fw9,  %fw13; @%p6 sub.f32 %f9,  %fw9,  %fw13;
    @!%p7 add.f32 %f10, %f8,   %f9;   @%p7 sub.f32 %f10, %f8,   %f9;
    @!%p8 add.f32 %f1,  %f1,   %f10;  @%p8 sub.f32 %f1,  %f1,   %f10;
    @!%p6 add.f32 %f8,  %fw2,  %fw6;  @%p6 sub.f32 %f8,  %fw2,  %fw6;
    @!%p6 add.f32 %f9,  %fw10, %fw14; @%p6 sub.f32 %f9,  %fw10, %fw14;
    @!%p7 add.f32 %f10, %f8,   %f9;   @%p7 sub.f32 %f10, %f8,   %f9;
    @!%p8 add.f32 %f2,  %f2,   %f10;  @%p8 sub.f32 %f2,  %f2,   %f10;
    @!%p6 add.f32 %f8,  %fw3,  %fw7;  @%p6 sub.f32 %f8,  %fw3,  %fw7;
    @!%p6 add.f32 %f9,  %fw11, %fw15; @%p6 sub.f32 %f9,  %fw11, %fw15;
    @!%p7 add.f32 %f10, %f8,   %f9;   @%p7 sub.f32 %f10, %f8,   %f9;
    @!%p8 add.f32 %f3,  %f3,   %f10;  @%p8 sub.f32 %f3,  %f3,   %f10;

    mov.f32 %f14, 0f3D000000;
    mul.f32 %f0, %f0, %f14; mul.f32 %f1, %f1, %f14; mul.f32 %f2, %f2, %f14; mul.f32 %f3, %f3, %f14;
    abs.f32 %f4, %f0;
    abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;
    abs.f32 %f5, %f2; max.f32 %f4, %f4, %f5;
    abs.f32 %f5, %f3; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 16, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 31, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 31, 0xffffffff; max.f32 %f4, %f4, %f5;

    mov.f32 %f6, 0f42FE0000; div.rn.f32 %f7, %f4, %f6;
    setp.gt.f32 %p0, %f4, 0f00000000; mov.f32 %f8, 0f00000000;
    @%p0 div.rn.f32 %f8, %f6, %f4;

    mul.f32 %f9, %f0, %f8; cvt.rni.s32.f32 %rs0, %f9; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127;
    mul.f32 %f9, %f1, %f8; cvt.rni.s32.f32 %rs1, %f9; max.s32 %rs1, %rs1, -127; min.s32 %rs1, %rs1, 127;
    mul.f32 %f9, %f2, %f8; cvt.rni.s32.f32 %rs2, %f9; max.s32 %rs2, %rs2, -127; min.s32 %rs2, %rs2, 127;
    mul.f32 %f9, %f3, %f8; cvt.rni.s32.f32 %rs3, %f9; max.s32 %rs3, %rs3, -127; min.s32 %rs3, %rs3, 127;
    and.b32 %r34, %rs0, 255;
    and.b32 %r35, %rs1, 255; shl.b32 %r35, %r35, 8;  or.b32 %r34, %r34, %r35;
    and.b32 %r35, %rs2, 255; shl.b32 %r35, %r35, 16; or.b32 %r34, %r34, %r35;
    and.b32 %r35, %rs3, 255; shl.b32 %r35, %r35, 24; or.b32 %r34, %r34, %r35;

    mov.u32 %r17, sm_q; shl.b32 %r18, %r6, 7; add.u32 %r19, %r17, %r18;
    shl.b32 %r10, %r7, 2; add.u32 %r20, %r19, %r10; st.shared.u32 [%r20], %r34;
    bar.warp.sync 0xffffffff;

    setp.lt.u32 %p9,  %r7, 16; setp.lt.u32 %p10, %r7, 24; setp.lt.u32 %p11, %r7, 28;
    sub.u32 %r24, %r7, 28;
    add.u32 %r25, %r24, 112; add.u32 %r26, %r24, 116;
    and.b32 %r27, %r24, 1; shl.b32 %r27, %r27, 2; shr.u32 %r28, %r24, 1;
    add.u32 %r27, %r27, %r28; add.u32 %r27, %r27, 120; add.u32 %r28, %r27, 2;
    @!%p11 bra G5_RDONE;
    add.u32 %r25, %r7, 40; add.u32 %r26, %r25, 4; add.u32 %r27, %r25, 8; add.u32 %r28, %r25, 12;
    @!%p10 bra G5_RDONE;
    add.u32 %r25, %r7, 64; add.u32 %r26, %r25, 8; add.u32 %r27, %r25, 16; add.u32 %r28, %r25, 24;
    @!%p9 bra G5_RDONE;
    mov.u32 %r25, %r7; add.u32 %r26, %r7, 16; add.u32 %r27, %r7, 32; add.u32 %r28, %r7, 48;
G5_RDONE:
    add.u32 %r25, %r25, %r19; add.u32 %r26, %r26, %r19;
    add.u32 %r27, %r27, %r19; add.u32 %r28, %r28, %r19;
    ld.shared.u8 %r34, [%r25];
    ld.shared.u8 %r35, [%r26]; shl.b32 %r35, %r35, 8;  or.b32 %r34, %r34, %r35;
    ld.shared.u8 %r36, [%r27]; shl.b32 %r36, %r36, 16; or.b32 %r34, %r34, %r36;
    ld.shared.u8 %r37, [%r28]; shl.b32 %r37, %r37, 24; or.b32 %r34, %r34, %r37;

    shfl.sync.bfly.b32 %r35, %r34, 4, 31, 0xffffffff;
    add.u32 %r29, %r1, 7; shr.u32 %r29, %r29, 3;
    shr.u32 %r30, %r4, 3; and.b32 %r31, %r4, 7;
    mad.lo.u32 %r32, %r8, %r29, %r30;
    mul.wide.u32 %rd14, %r32, 1152; add.u64 %rd14, %rd5, %rd14;
    setp.eq.u32 %p0, %r7, 0;
    mul.wide.u32 %rd15, %r31, 4; add.u64 %rd15, %rd14, %rd15;
    @%p0 st.global.f32 [%rd15 + 1024], %f7;
    and.b32 %r33, %r7, 4; setp.eq.u32 %p0, %r33, 0; @!%p0 bra G5_EXIT;
    shr.u32 %r36, %r7, 3; shl.b32 %r36, %r36, 8;
    and.b32 %r37, %r7, 3; shl.b32 %r33, %r31, 2; add.u32 %r37, %r37, %r33; shl.b32 %r37, %r37, 3;
    add.u32 %r36, %r36, %r37;
    cvt.u64.u32 %rd15, %r36; add.u64 %rd15, %rd14, %rd15;
    st.global.v2.u32 [%rd15], {%r34, %r35};
G5_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 32. bonsai_splitk_rmsnorm_quant_q4_f32(y, part, w, out_q4, eps, batch, sk, add_y)
//     Fuses Split-K reduce + optional residual add (y = sum(part) if add_y==0,
//     y += sum(part) if add_y!=0) + RMSNorm(y, w) + Q4_0 activation quantization
//     for dim == 5120 in ONE launch (16 warps x 10 Q4 blocks = 5120, 40 regs, 0 spills).
//     Grid: (batch, 1, 1), Block: (512, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry bonsai_splitk_rmsnorm_quant_q4_f32(
    .param .u64 p_y,
    .param .u64 p_part,
    .param .u64 p_w,
    .param .u64 p_outq4,
    .param .f32 p_eps,
    .param .u32 p_batch,
    .param .u32 p_sk,
    .param .u32 p_addy
) {
    .shared .align 16 .f32 sm_w[16];
    .reg .pred %p<6>;
    .reg .b32 %r<16>;
    .reg .s32 %rs<2>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<18>, %fv<10>, %ft<10>;

    ld.param.u64 %rd0, [p_y];
    ld.param.u64 %rd1, [p_part];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_outq4];
    ld.param.f32 %f0, [p_eps];
    ld.param.u32 %r1, [p_batch];
    ld.param.u32 %r2, [p_sk];
    ld.param.u32 %r3, [p_addy];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra SKRQ_EXIT;

    mov.u32 %r0, 5120;
    shr.u32 %r6, %r5, 5;
    and.b32 %r7, %r5, 31;
    mul.lo.u32 %r8, %r6, 10;
    shl.b32 %r9, %r8, 5;
    add.u32 %r9, %r9, %r7;

    mul.lo.u32 %r10, %r4, %r0;
    add.u32 %r11, %r10, %r9;
    mul.wide.u32 %rd4, %r11, 4;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;
    mul.wide.u32 %rd7, %r1, 20480;

    mov.f32 %fv0, 0f00000000; mov.f32 %fv1, 0f00000000; mov.f32 %fv2, 0f00000000; mov.f32 %fv3, 0f00000000; mov.f32 %fv4, 0f00000000;
    mov.f32 %fv5, 0f00000000; mov.f32 %fv6, 0f00000000; mov.f32 %fv7, 0f00000000; mov.f32 %fv8, 0f00000000; mov.f32 %fv9, 0f00000000;

    mov.u32 %r12, 0;
SKRQ_SK:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra SKRQ_SK_DONE;
    ld.global.nc.f32 %ft0, [%rd6 +   0]; add.f32 %fv0, %fv0, %ft0;
    ld.global.nc.f32 %ft1, [%rd6 + 128]; add.f32 %fv1, %fv1, %ft1;
    ld.global.nc.f32 %ft2, [%rd6 + 256]; add.f32 %fv2, %fv2, %ft2;
    ld.global.nc.f32 %ft3, [%rd6 + 384]; add.f32 %fv3, %fv3, %ft3;
    ld.global.nc.f32 %ft4, [%rd6 + 512]; add.f32 %fv4, %fv4, %ft4;
    ld.global.nc.f32 %ft5, [%rd6 + 640]; add.f32 %fv5, %fv5, %ft5;
    ld.global.nc.f32 %ft6, [%rd6 + 768]; add.f32 %fv6, %fv6, %ft6;
    ld.global.nc.f32 %ft7, [%rd6 + 896]; add.f32 %fv7, %fv7, %ft7;
    ld.global.nc.f32 %ft8, [%rd6 +1024]; add.f32 %fv8, %fv8, %ft8;
    ld.global.nc.f32 %ft9, [%rd6 +1152]; add.f32 %fv9, %fv9, %ft9;
    add.u64 %rd6, %rd6, %rd7;
    add.u32 %r12, %r12, 1;
    bra SKRQ_SK;
SKRQ_SK_DONE:
    setp.ne.u32 %p1, %r3, 0;
    @!%p1 bra SKRQ_STY;
    ld.global.f32 %ft0, [%rd5 +   0]; add.f32 %fv0, %ft0, %fv0;
    ld.global.f32 %ft1, [%rd5 + 128]; add.f32 %fv1, %ft1, %fv1;
    ld.global.f32 %ft2, [%rd5 + 256]; add.f32 %fv2, %ft2, %fv2;
    ld.global.f32 %ft3, [%rd5 + 384]; add.f32 %fv3, %ft3, %fv3;
    ld.global.f32 %ft4, [%rd5 + 512]; add.f32 %fv4, %ft4, %fv4;
    ld.global.f32 %ft5, [%rd5 + 640]; add.f32 %fv5, %ft5, %fv5;
    ld.global.f32 %ft6, [%rd5 + 768]; add.f32 %fv6, %ft6, %fv6;
    ld.global.f32 %ft7, [%rd5 + 896]; add.f32 %fv7, %ft7, %fv7;
    ld.global.f32 %ft8, [%rd5 +1024]; add.f32 %fv8, %ft8, %fv8;
    ld.global.f32 %ft9, [%rd5 +1152]; add.f32 %fv9, %ft9, %fv9;
SKRQ_STY:
    st.global.f32 [%rd5 +   0], %fv0; st.global.f32 [%rd5 + 128], %fv1;
    st.global.f32 [%rd5 + 256], %fv2; st.global.f32 [%rd5 + 384], %fv3;
    st.global.f32 [%rd5 + 512], %fv4; st.global.f32 [%rd5 + 640], %fv5;
    st.global.f32 [%rd5 + 768], %fv6; st.global.f32 [%rd5 + 896], %fv7;
    st.global.f32 [%rd5 +1024], %fv8; st.global.f32 [%rd5 +1152], %fv9;

    mov.f32 %f1, 0f00000000;
    fma.rn.f32 %f1, %fv0, %fv0, %f1; fma.rn.f32 %f1, %fv1, %fv1, %f1;
    fma.rn.f32 %f1, %fv2, %fv2, %f1; fma.rn.f32 %f1, %fv3, %fv3, %f1;
    fma.rn.f32 %f1, %fv4, %fv4, %f1; fma.rn.f32 %f1, %fv5, %fv5, %f1;
    fma.rn.f32 %f1, %fv6, %fv6, %f1; fma.rn.f32 %f1, %fv7, %fv7, %f1;
    fma.rn.f32 %f1, %fv8, %fv8, %f1; fma.rn.f32 %f1, %fv9, %fv9, %f1;

    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
    setp.eq.u32 %p2, %r7, 0;
    @!%p2 bra SKRQ_S1;
    mov.u64 %rd10, sm_w; mul.wide.u32 %rd11, %r6, 4; add.u64 %rd10, %rd10, %rd11;
    st.shared.f32 [%rd10], %f1;
SKRQ_S1:
    bar.sync 0;

    mov.u64 %rd10, sm_w;
    ld.shared.f32 %f3, [%rd10+ 0]; ld.shared.f32 %f4, [%rd10+ 4]; add.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%rd10+ 8]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+12]; add.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%rd10+16]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+20]; add.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%rd10+24]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+28]; add.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%rd10+32]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+36]; add.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%rd10+40]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+44]; add.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%rd10+48]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+52]; add.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%rd10+56]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+60]; add.f32 %f3, %f3, %f4;
    cvt.rn.f32.u32 %f5, %r0;
    div.rn.f32 %f3, %f3, %f5;
    add.f32 %f3, %f3, %f0;
    sqrt.rn.f32 %f3, %f3;
    div.rn.f32 %f3, 0f3f800000, %f3;

    mul.wide.u32 %rd8, %r9, 4;
    add.u64 %rd10, %rd2, %rd8;
    mad.lo.u32 %r13, %r8, %r1, %r4;
    mul.wide.u32 %rd11, %r13, 36;
    add.u64 %rd11, %rd3, %rd11;
    mul.wide.u32 %rd12, %r1, 36;
    cvt.u64.u32 %rd13, %r7;
    mov.f32 %f10, 0f42FE0000;

    // 10 contiguous 32-element Q4_0 blocks (0..9)
    ld.global.nc.f32 %f6, [%rd10 + 0]; mul.f32 %f7, %fv0, %f3; mul.f32 %f7, %f7, %f6;
    abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
    div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

    ld.global.nc.f32 %f6, [%rd10 + 128]; mul.f32 %f7, %fv1, %f3; mul.f32 %f7, %f7, %f6;
    abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
    div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

    ld.global.nc.f32 %f6, [%rd10 + 256]; mul.f32 %f7, %fv2, %f3; mul.f32 %f7, %f7, %f6;
    abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
    div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

    ld.global.nc.f32 %f6, [%rd10 + 384]; mul.f32 %f7, %fv3, %f3; mul.f32 %f7, %f7, %f6;
    abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
    div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

    ld.global.nc.f32 %f6, [%rd10 + 512]; mul.f32 %f7, %fv4, %f3; mul.f32 %f7, %f7, %f6;
    abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
    div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

    ld.global.nc.f32 %f6, [%rd10 + 640]; mul.f32 %f7, %fv5, %f3; mul.f32 %f7, %f7, %f6;
    abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
    div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

    ld.global.nc.f32 %f6, [%rd10 + 768]; mul.f32 %f7, %fv6, %f3; mul.f32 %f7, %f7, %f6;
    abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
    div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

    ld.global.nc.f32 %f6, [%rd10 + 896]; mul.f32 %f7, %fv7, %f3; mul.f32 %f7, %f7, %f6;
    abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
    div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

    ld.global.nc.f32 %f6, [%rd10 + 1024]; mul.f32 %f7, %fv8, %f3; mul.f32 %f7, %f7, %f6;
    abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
    div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

    ld.global.nc.f32 %f6, [%rd10 + 1152]; mul.f32 %f7, %fv9, %f3; mul.f32 %f7, %f7, %f6;
    abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
    div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11;

SKRQ_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 33. q4_0_mma_pack16_swiglu_q4_n8_f32(w_gate, w_up, x_q8, out_q4, rows, k)
//     Fused Q4_0 Gate+Up Tensor Core MMA + SwiGLU + direct Q4_0 activation quant
//     for blk.64 MTP (batch == 1, rows % 64 == 0, 39 regs, 0 spills, 256 B smem).
//     Bit-for-bit identical to q4_0_mma_pack16_swiglu_n8_f32(B=1) + quantize_x_q4_f32.
//     Grid: (rows / 64, 1, 1), Block: (128, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry q4_0_mma_pack16_swiglu_q4_n8_f32(
    .param .u64 p_wg,
    .param .u64 p_wu,
    .param .u64 p_xq8,
    .param .u64 p_outq4,
    .param .u32 p_rows,
    .param .u32 p_k
) {
    .shared .align 16 .f32 sm_sw[64];
    .reg .u64 %rd<22>;
    .reg .u32 %r<56>;
    .reg .s32 %rs<8>;
    .reg .b16 %h<4>;
    .reg .f32 %fg<4>, %fu<4>, %f<18>;
    .reg .pred %p<10>;

    ld.param.u64 %rd0, [p_wg];
    ld.param.u64 %rd1, [p_wu];
    ld.param.u64 %rd2, [p_xq8];
    ld.param.u64 %rd3, [p_outq4];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];

    mov.u32 %r3, %tid.x; shr.u32 %r4, %r3, 5; and.b32 %r5, %r3, 31;
    shr.u32 %r6, %r5, 2; and.b32 %r7, %r5, 3;
    mov.u32 %r8, %ctaid.x;
    shl.b32 %r12, %r8, 6; setp.ge.u32 %p0, %r12, %r0; @%p0 bra Q4SQ_EXIT;
    shl.b32 %r8, %r8, 2; add.u32 %r8, %r8, %r4;

    shr.u32 %r11, %r1, 5;
    mul.lo.u32 %r14, %r8, %r11;
    mul.wide.u32 %rd4, %r14, 288;
    mul.wide.u32 %rd5, %r5, 8; mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd11, %rd0, %rd4; add.u64 %rd12, %rd11, %rd6; add.u64 %rd12, %rd12, 256; add.u64 %rd11, %rd11, %rd5;
    add.u64 %rd13, %rd1, %rd4; add.u64 %rd14, %rd13, %rd6; add.u64 %rd14, %rd14, 256; add.u64 %rd13, %rd13, %rd5;

    setp.eq.u32 %p4, %r6, 0;
    setp.eq.u32 %p5, %r7, 0;

    mov.u64 %rd7, 36;
    mul.wide.u32 %rd18, %r7, 4; add.u64 %rd8, %rd2, %rd18;
    add.u64 %rd9, %rd2, 32;

    mov.f32 %fg0, 0f00000000; mov.f32 %fg2, 0f00000000;
    mov.f32 %fu0, 0f00000000; mov.f32 %fu2, 0f00000000;
    mov.u32 %r18, 0;
    setp.ge.u32 %p0, %r18, %r11; @%p0 bra Q4SQ_STORE;

    ld.global.nc.v2.u32 {%r32, %r33}, [%rd11]; ld.global.nc.u32 %r34, [%rd12];
    ld.global.nc.v2.u32 {%r38, %r39}, [%rd13]; ld.global.nc.u32 %r40, [%rd14];
    mov.u32 %r35, 0; mov.u32 %r36, 0;
    @%p4 ld.global.nc.u32 %r35, [%rd8 +  0];
    @%p4 ld.global.nc.u32 %r36, [%rd8 + 16];
    mov.f32 %f16, 0f00000000;
    @%p5 ld.global.nc.f32 %f16, [%rd9];

Q4SQ_LOOP:
    add.u32 %r18, %r18, 1; setp.lt.u32 %p7, %r18, %r11;
    mov.u32 %r20, %r32; mov.u32 %r21, %r33; mov.u32 %r22, %r34;
    mov.u32 %r42, %r38; mov.u32 %r43, %r39; mov.u32 %r44, %r40;
    mov.u32 %r30, %r35; mov.u32 %r31, %r36;
    mov.f32 %f6, %f16;
    add.u64 %rd11, %rd11, 288; add.u64 %rd12, %rd12, 288;
    add.u64 %rd13, %rd13, 288; add.u64 %rd14, %rd14, 288;
    add.u64 %rd8, %rd8, %rd7; add.u64 %rd9, %rd9, %rd7;
    @%p7 ld.global.nc.v2.u32 {%r32, %r33}, [%rd11]; @%p7 ld.global.nc.u32 %r34, [%rd12];
    @%p7 ld.global.nc.v2.u32 {%r38, %r39}, [%rd13]; @%p7 ld.global.nc.u32 %r40, [%rd14];
    and.pred %p8, %p7, %p4; @%p8 ld.global.nc.u32 %r35, [%rd8 +  0]; @%p8 ld.global.nc.u32 %r36, [%rd8 + 16];
    and.pred %p8, %p7, %p5; @%p8 ld.global.nc.f32 %f16, [%rd9];

    and.b32 %r26, %r20, 0x0f0f0f0f; add.u32 %r26, %r26, 0x78787878; xor.b32 %r26, %r26, 0x80808080;
    and.b32 %r27, %r21, 0x0f0f0f0f; add.u32 %r27, %r27, 0x78787878; xor.b32 %r27, %r27, 0x80808080;
    shr.u32 %r20, %r20, 4; and.b32 %r28, %r20, 0x0f0f0f0f; add.u32 %r28, %r28, 0x78787878; xor.b32 %r28, %r28, 0x80808080;
    shr.u32 %r21, %r21, 4; and.b32 %r29, %r21, 0x0f0f0f0f; add.u32 %r29, %r29, 0x78787878; xor.b32 %r29, %r29, 0x80808080;
    mov.s32 %rs0, 0; mov.s32 %rs1, 0; mov.s32 %rs2, 0; mov.s32 %rs3, 0;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs0, %rs1, %rs2, %rs3}, {%r26, %r27, %r28, %r29}, {%r30, %r31}, {%rs0, %rs1, %rs2, %rs3};

    and.b32 %r26, %r42, 0x0f0f0f0f; add.u32 %r26, %r26, 0x78787878; xor.b32 %r26, %r26, 0x80808080;
    and.b32 %r27, %r43, 0x0f0f0f0f; add.u32 %r27, %r27, 0x78787878; xor.b32 %r27, %r27, 0x80808080;
    shr.u32 %r42, %r42, 4; and.b32 %r28, %r42, 0x0f0f0f0f; add.u32 %r28, %r28, 0x78787878; xor.b32 %r28, %r28, 0x80808080;
    shr.u32 %r43, %r43, 4; and.b32 %r29, %r43, 0x0f0f0f0f; add.u32 %r29, %r29, 0x78787878; xor.b32 %r29, %r29, 0x80808080;
    mov.s32 %rs4, 0; mov.s32 %rs5, 0; mov.s32 %rs6, 0; mov.s32 %rs7, 0;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%rs4, %rs5, %rs6, %rs7}, {%r26, %r27, %r28, %r29}, {%r30, %r31}, {%rs4, %rs5, %rs6, %rs7};

    mov.b32 {%h0, %h1}, %r22; cvt.f32.f16 %f4, %h0; cvt.f32.f16 %f5, %h1;
    mul.f32 %f8,  %f4, %f6; cvt.rn.f32.s32 %f12, %rs0; fma.rn.f32 %fg0, %f12, %f8,  %fg0;
    mul.f32 %f10, %f5, %f6; cvt.rn.f32.s32 %f14, %rs2; fma.rn.f32 %fg2, %f14, %f10, %fg2;

    mov.b32 {%h0, %h1}, %r44; cvt.f32.f16 %f4, %h0; cvt.f32.f16 %f5, %h1;
    mul.f32 %f8,  %f4, %f6; cvt.rn.f32.s32 %f12, %rs4; fma.rn.f32 %fu0, %f12, %f8,  %fu0;
    mul.f32 %f10, %f5, %f6; cvt.rn.f32.s32 %f14, %rs6; fma.rn.f32 %fu2, %f14, %f10, %fu2;

    @%p7 bra Q4SQ_LOOP;

Q4SQ_STORE:
    @!%p5 bra Q4SQ_SYNC;
    neg.f32 %f4, %fg0; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 0f3F800000; div.rn.f32 %f4, %fg0, %f4; mul.f32 %fg0, %f4, %fu0;
    neg.f32 %f4, %fg2; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 0f3F800000; div.rn.f32 %f4, %fg2, %f4; mul.f32 %fg2, %f4, %fu2;
    shl.b32 %r19, %r4, 4;
    add.u32 %r19, %r19, %r6;
    mov.u64 %rd15, sm_sw;
    mul.wide.u32 %rd16, %r19, 4; add.u64 %rd15, %rd15, %rd16;
    st.shared.f32 [%rd15 +  0], %fg0;
    st.shared.f32 [%rd15 + 32], %fg2;

Q4SQ_SYNC:
    bar.sync 0;
    setp.ge.u32 %p9, %r4, 2;
    @%p9 bra Q4SQ_EXIT;
    mov.u32 %r20, %ctaid.x; shl.b32 %r20, %r20, 1; add.u32 %r20, %r20, %r4;
    mov.u64 %rd15, sm_sw;
    mul.wide.u32 %rd16, %r3, 4; add.u64 %rd15, %rd15, %rd16;
    ld.shared.f32 %f0, [%rd15];

    abs.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; max.f32 %f1, %f1, %f2;
    mov.f32 %f3, 0f42FE0000;
    div.rn.f32 %f4, %f1, %f3;
    setp.gt.f32 %p6, %f1, 0f00000000;
    mov.f32 %f5, 0f00000000;
    @%p6 div.rn.f32 %f5, %f3, %f1;
    mul.f32 %f6, %f0, %f5;
    cvt.rni.s32.f32 %rs0, %f6;
    max.s32 %rs0, %rs0, -127;
    min.s32 %rs0, %rs0, 127;

    mul.wide.u32 %rd17, %r20, 36; add.u64 %rd17, %rd3, %rd17;
    cvt.u64.u32 %rd18, %r5; add.u64 %rd18, %rd17, %rd18;
    st.global.s8 [%rd18], %rs0;
    setp.eq.u32 %p8, %r5, 0;
    @%p8 st.global.f32 [%rd17 + 32], %f4;

Q4SQ_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// Hot-swap LoRA A projection: h[b, r] = scale * sum_{k=0..in_dim} A[r, k] * x[b, k]
// Grid: (rank, batch, 1), Block: (256, 1, 1) (8 warps of 32 lanes).
// -----------------------------------------------------------------------------
// Hot-swap LoRA A projection: h[b, r] = scale * sum_{k=0..in_dim} A[r, k] * x[b, k]
// Uses 128-bit coalesced `ld.global.v4.f32` loads when `in_dim % 4 == 0` and
// base rows are 16-byte aligned, with an exact scalar fallback otherwise.
// Grid: (rank, batch, 1), Block: (256, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry lora_project_a_f32(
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

    mov.u32 %r3, %ctaid.x;    // r
    mov.u32 %r4, %ctaid.y;    // b
    mov.u32 %r5, %tid.x;      // tid in 0..256
    and.b32 %r6, %r5, 31;     // lane
    shr.u32 %r7, %r5, 5;      // warp in 0..8

    mov.f32 %f1, 0f00000000;
    setp.lt.u32 %p0, %r3, %r2;
    setp.lt.u32 %p1, %r4, %r0;
    and.pred %p2, %p0, %p1;
    @!%p2 bra LORA_A_REDUCE;

    mul.wide.u32 %rd3, %r4, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd0, %rd3;       // &x[b, 0]
    mul.wide.u32 %rd4, %r3, %r1;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd1, %rd4;       // &A[r, 0]

    // Fast path: 16-byte aligned rows and `in_dim % 4 == 0` -> ld.global.v4.f32
    and.b32 %r9, %r1, 3;
    or.b64 %rd12, %rd3, %rd4;
    and.b64 %rd12, %rd12, 15;
    setp.eq.u32 %p6, %r9, 0;
    setp.eq.u64 %p7, %rd12, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra LORA_A_SCALAR_INIT;

    shr.u32 %r10, %r1, 2;           // in_dim / 4 (vec4 count)
    mov.u32 %r8, %r5;
LORA_A_V4_LOOP:
    setp.ge.u32 %p3, %r8, %r10;
    @%p3 bra LORA_A_REDUCE;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd5, %rd5, 4;          // * 16 bytes
    add.u64 %rd6, %rd3, %rd5;
    add.u64 %rd7, %rd4, %rd5;
    ld.global.v4.f32 {%f10, %f11, %f12, %f13}, [%rd6];
    ld.global.v4.f32 {%f14, %f15, %f16, %f17}, [%rd7];
    fma.rn.f32 %f1, %f10, %f14, %f1;
    fma.rn.f32 %f1, %f11, %f15, %f1;
    fma.rn.f32 %f1, %f12, %f16, %f1;
    fma.rn.f32 %f1, %f13, %f17, %f1;
    add.u32 %r8, %r8, 256;
    bra LORA_A_V4_LOOP;

LORA_A_SCALAR_INIT:
    mov.u32 %r8, %r5;
LORA_A_LOOP:
    setp.ge.u32 %p3, %r8, %r1;
    @%p3 bra LORA_A_REDUCE;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd3, %rd5;
    add.u64 %rd7, %rd4, %rd5;
    ld.global.f32 %f2, [%rd6];
    ld.global.f32 %f3, [%rd7];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r8, %r8, 256;
    bra LORA_A_LOOP;

LORA_A_REDUCE:
    shfl.sync.bfly.b32 %f4, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f4;

    setp.eq.u32 %p4, %r6, 0;
    @!%p4 bra LORA_A_SYNC;
    mov.u64 %rd8, sm_w;
    cvt.u64.u32 %rd9, %r7;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd8, %rd8, %rd9;
    st.shared.f32 [%rd8], %f1;

LORA_A_SYNC:
    bar.sync 0;
    setp.eq.u32 %p5, %r5, 0;
    and.pred %p5, %p5, %p2;
    @!%p5 bra LORA_A_EXIT;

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

LORA_A_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// Hot-swap LoRA B accumulate: y[b, o] += sum_{r=0..rank} B[o, r] * h[b, r]
// Stages `h[b, 0..rank]` once per block into shared SRAM (`sm_h[64]`) so all
// 256 output threads reuse `h` from SRAM instead of redundant global loads.
// Grid: (ceil(out_dim / 256), batch, 1), Block: (256, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry lora_project_b_add_f32(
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
    add.u32 %r3, %r3, %r4;     // o = blockIdx.x * 256 + threadIdx.x
    mov.u32 %r5, %ctaid.y;     // b

    mul.wide.u32 %rd3, %r5, %r2;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd0, %rd3;       // &h[b, 0]

    // Cooperatively load h[b, 0..rank] into shared SRAM when rank <= 64.
    setp.le.u32 %p4, %r2, 64;
    setp.lt.u32 %p5, %r5, %r0;
    setp.lt.u32 %p6, %r4, %r2;
    and.pred %p7, %p4, %p5;
    and.pred %p7, %p7, %p6;
    @!%p7 bra LORA_B_SYNC;
    cvt.u64.u32 %rd10, %r4;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd3, %rd10;
    ld.global.f32 %f4, [%rd11];
    mov.u64 %rd12, sm_h;
    add.u64 %rd12, %rd12, %rd10;
    st.shared.f32 [%rd12], %f4;

LORA_B_SYNC:
    bar.sync 0;

    setp.ge.u32 %p0, %r3, %r1;
    setp.ge.u32 %p1, %r5, %r0;
    or.pred %p2, %p0, %p1;
    @%p2 bra LORA_B_EXIT;

    mul.wide.u32 %rd4, %r3, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd1, %rd4;       // &B[o, 0]

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
    @!%p4 bra LORA_B_GLOBAL_LOOP;
    mov.u64 %rd13, sm_h;
LORA_B_SMEM_LOOP:
    setp.ge.u32 %p3, %r6, %r2;
    @%p3 bra LORA_B_STORE;
    cvt.u64.u32 %rd5, %r6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd13, %rd5;
    add.u64 %rd7, %rd4, %rd5;
    ld.shared.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r6, %r6, 1;
    bra LORA_B_SMEM_LOOP;

LORA_B_GLOBAL_LOOP:
    setp.ge.u32 %p3, %r6, %r2;
    @%p3 bra LORA_B_STORE;
    cvt.u64.u32 %rd5, %r6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd3, %rd5;
    add.u64 %rd7, %rd4, %rd5;
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r6, %r6, 1;
    bra LORA_B_GLOBAL_LOOP;

LORA_B_STORE:
    mul.wide.u32 %rd8, %r5, %r1;
    cvt.u64.u32 %rd9, %r3;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;
    ld.global.f32 %f3, [%rd8];
    add.f32 %f3, %f3, %f0;
    st.global.f32 [%rd8], %f3;

LORA_B_EXIT:
    ret;
}
";
