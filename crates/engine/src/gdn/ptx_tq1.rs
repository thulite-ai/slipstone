//! Direct PTX ISA 7.8 (`sm_80` / Blackwell JIT-compiled) kernels for
//! **`TQ1_0`** (`QK_K = 256`, `54 B/block`) + **`Q2_K`** (`84 B/block`) +
//! **`Q3_K`** (`110 B/block`) + **`prism.hadamard`** (`identity` / `explicit`
//! / `explicit-post`) models such as `LoyalAI/loyal-6gb` (`Qwen3.8-27B`).
//!
//! Zero `nvcc`, zero external crates, `#![forbid(unsafe_code)]`. All entries
//! are statically audited by `kernel_audit::audit_ptx_source` in
//! `tests/kernel_verify.rs` and GPU-verified against `f64` CPU reference
//! oracles in `cuda_tq1::tests`.
#![forbid(unsafe_code)]

use core::ffi::CStr;

/// Complete PTX text compiled by the CUDA driver JIT via `ApprovedPtx`.
pub const TEXT: &CStr = c".version 7.8
.target sm_80
.address_size 64

// -----------------------------------------------------------------------------
// 1. fwht_1024_mode_f32
//    Normalized Sylvester FWHT_1024 (scale 1/32) with orthogonal sign & GDN
//    permutation bitmask:
//      p_mode bit 0 (1): PRE_SIGN   (multiply x * signs BEFORE FWHT_1024)
//      p_mode bit 1 (2): POST_SIGN  (multiply out * signs AFTER FWHT_1024)
//      p_mode bit 2 (4): GDN_V_PERM ([3, 16, 128] -> [16, 3, 128] gather, k=6144)
//    Grid: (k / 1024, batch, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry fwht_1024_mode_f32(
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

    mov.u32 %r3, %ctaid.x;      // chunk in 0..(k/1024)
    mov.u32 %r4, %ctaid.y;      // batch_idx in 0..batch
    mov.u32 %r5, %tid.x;        // tid in 0..256

    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra FWHTM_EXIT;

    shl.b32 %r6, %r3, 10;       // chunk_base = chunk * 1024
    mul.wide.u32 %rd8, %r4, %r0;// 64-bit row_base = batch_idx * k

    and.b32 %r27, %r2, 1;
    setp.ne.u32 %p1, %r27, 0;   // pre_sign
    and.b32 %r28, %r2, 2;
    setp.ne.u32 %p5, %r28, 0;   // post_sign
    and.b32 %r29, %r2, 4;
    setp.ne.u32 %p2, %r29, 0;   // gdn_perm

    // Load 4 elements per thread into smem[tid + q*256]
    mov.u32 %r8, 0;
FWHTM_LOAD_LOOP:
    setp.ge.u32 %p3, %r8, 4;
    @%p3 bra FWHTM_LOAD_DONE;
    shl.b32 %r9, %r8, 8;
    add.u32 %r9, %r9, %r5;      // local idx in 0..1024
    add.u32 %r10, %r6, %r9;     // dst/sign col in 0..k

    mov.u32 %r11, %r10;
    @!%p2 bra FWHTM_NO_PERM;
    shr.u32 %r12, %r10, 7;      // head_dst = col / 128 in 0..48
    and.b32 %r13, %r10, 127;    // hd = col % 128
    mul.lo.u32 %r14, %r12, 43;
    shr.u32 %r14, %r14, 7;      // k_idx = head_dst / 3 in 0..15 (exact for 0..47)
    mul.lo.u32 %r15, %r14, 3;
    sub.u32 %r15, %r12, %r15;   // r_idx = head_dst % 3 in 0..2
    shl.b32 %r15, %r15, 4;      // r_idx * 16
    add.u32 %r15, %r15, %r14;   // r_idx * 16 + k_idx
    shl.b32 %r15, %r15, 7;
    add.u32 %r11, %r15, %r13;
FWHTM_NO_PERM:
    cvt.u64.u32 %rd3, %r11;
    add.u64 %rd3, %rd8, %rd3;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd0, %rd3;
    ld.global.f32 %f0, [%rd3];

    @!%p1 bra FWHTM_SKIP_PRESIGN;
    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.f32 %f1, [%rd4];
    mul.f32 %f0, %f0, %f1;
FWHTM_SKIP_PRESIGN:
    shl.b32 %r16, %r9, 2;
    mov.u64 %rd5, smem;
    cvt.u64.u32 %rd6, %r16;
    add.u64 %rd5, %rd5, %rd6;
    st.shared.f32 [%rd5], %f0;

    add.u32 %r8, %r8, 1;
    bra FWHTM_LOAD_LOOP;
FWHTM_LOAD_DONE:
    bar.sync 0;

    // 10 butterfly stages: h = 1, 2, 4, ..., 512.
    mov.u32 %r17, 1;
FWHTM_STAGE_LOOP:
    setp.ge.u32 %p4, %r17, 1024;
    @%p4 bra FWHTM_STAGE_DONE;
    sub.u32 %r18, %r17, 1;
    not.b32 %r19, %r18;

    // Pair 0: b = tid
    and.b32 %r20, %r5, %r18;
    and.b32 %r21, %r5, %r19;
    shl.b32 %r21, %r21, 1;
    add.u32 %r22, %r21, %r20;
    add.u32 %r23, %r22, %r17;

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

    // Pair 1: b = tid + 256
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
    bra FWHTM_STAGE_LOOP;
FWHTM_STAGE_DONE:

    mov.f32 %f10, 0f3D000000;   // 1/32 = 0.03125f
    mov.u32 %r8, 0;
FWHTM_STORE_LOOP:
    setp.ge.u32 %p3, %r8, 4;
    @%p3 bra FWHTM_EXIT;
    shl.b32 %r9, %r8, 8;
    add.u32 %r9, %r9, %r5;
    add.u32 %r10, %r6, %r9;

    mov.u64 %rd5, smem;
    shl.b32 %r16, %r9, 2;
    cvt.u64.u32 %rd6, %r16;
    add.u64 %rd5, %rd5, %rd6;
    ld.shared.f32 %f0, [%rd5];
    mul.f32 %f0, %f0, %f10;

    @!%p5 bra FWHTM_SKIP_POSTSIGN;
    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.f32 %f1, [%rd4];
    mul.f32 %f0, %f0, %f1;
FWHTM_SKIP_POSTSIGN:
    cvt.u64.u32 %rd3, %r10;
    add.u64 %rd3, %rd8, %rd3;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd2, %rd3;
    st.global.f32 [%rd3], %f0;

    add.u32 %r8, %r8, 1;
    bra FWHTM_STORE_LOOP;

FWHTM_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 2. embed_lookup_q2_k_f32
//    Dequantize token_embd.weight rows encoded in GGML_TYPE_Q2_K (84 B/256):
//      blk[0..16]  = scales[16] (low nibble = dl scale, high nibble = ml min)
//      blk[16..80] = qs[64]     (2-bit quants, 4 per byte)
//      blk[80..82] = d (f16)
//      blk[82..84] = dmin (f16)
//    Grid: (hidden / 256, batch, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry embed_lookup_q2_k_f32(
    .param .u64 p_w,
    .param .u64 p_tok_ids,
    .param .u64 p_out,
    .param .u32 p_vocab,
    .param .u32 p_hidden,
    .param .u32 p_batch
) {
    .reg .u64 %rd<12>;
    .reg .u32 %r<20>;
    .reg .b16 %h<2>;
    .reg .f32 %f<10>;
    .reg .pred %p<4>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_tok_ids];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_vocab];
    ld.param.u32 %r1, [p_hidden];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %ctaid.x;      // blk_idx in 0..(hidden/256)
    mov.u32 %r4, %ctaid.y;      // batch_idx in 0..batch
    mov.u32 %r5, %tid.x;        // elem_in_blk in 0..256

    setp.ge.u32 %p0, %r4, %r2;
    @%p0 bra Q2E_EXIT;

    // Out pointer: out[(batch_idx * hidden + blk_idx * 256 + tid) * 4]
    shl.b32 %r6, %r3, 8;
    add.u32 %r6, %r6, %r5;      // col in 0..hidden
    mul.wide.u32 %rd3, %r4, %r1;
    cvt.u64.u32 %rd4, %r6;
    add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd2, %rd3;

    // Load tok_id = tok_ids[batch_idx]
    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd5, %rd1, %rd5;
    ld.global.u32 %r7, [%rd5];

    setp.ge.u32 %p1, %r7, %r0;
    @!%p1 bra Q2E_IN_BOUNDS;
    mov.f32 %f0, 0f00000000;
    st.global.f32 [%rd3], %f0;
    bra Q2E_EXIT;

Q2E_IN_BOUNDS:
    shr.u32 %r8, %r1, 8;        // nb = hidden / 256
    mul.wide.u32 %rd6, %r8, 84; // row_bytes = nb * 84
    cvt.u64.u32 %rd7, %r7;
    mul.lo.u64 %rd6, %rd7, %rd6;
    mul.wide.u32 %rd8, %r3, 84;
    add.u64 %rd6, %rd6, %rd8;
    add.u64 %rd6, %rd0, %rd6;   // blk_ptr

    // Load d and dmin (offsets +80 and +82; 84-byte stride is 4-byte aligned)
    ld.global.nc.b16 %h0, [%rd6 + 80];
    ld.global.nc.b16 %h1, [%rd6 + 82];
    cvt.f32.f16 %f1, %h0;       // d
    cvt.f32.f16 %f2, %h1;       // dmin

    // Scale index is = tid >> 4 (0..16)
    shr.u32 %r9, %r5, 4;
    cvt.u64.u32 %rd9, %r9;
    add.u64 %rd9, %rd6, %rd9;
    ld.global.nc.u8 %r10, [%rd9];
    and.b32 %r11, %r10, 15;
    shr.u32 %r12, %r10, 4;
    cvt.rn.f32.u32 %f3, %r11;
    cvt.rn.f32.u32 %f4, %r12;
    mul.f32 %f3, %f1, %f3;      // dl = d * (sc & 0xF)
    mul.f32 %f4, %f2, %f4;      // ml = dmin * (sc >> 4)

    // Quant byte offset: 16 + ((tid >> 7) << 5) + (tid & 31)
    shr.u32 %r13, %r5, 7;
    shl.b32 %r13, %r13, 5;
    and.b32 %r14, %r5, 31;
    add.u32 %r13, %r13, %r14;
    add.u32 %r13, %r13, 16;
    cvt.u64.u32 %rd10, %r13;
    add.u64 %rd10, %rd6, %rd10;
    ld.global.nc.u8 %r15, [%rd10];

    // Shift = ((tid >> 5) & 3) << 1 in {0, 2, 4, 6}
    shr.u32 %r16, %r5, 5;
    and.b32 %r16, %r16, 3;
    shl.b32 %r16, %r16, 1;
    shr.u32 %r17, %r15, %r16;
    and.b32 %r17, %r17, 3;
    cvt.rn.f32.u32 %f5, %r17;

    neg.f32 %f6, %f4;
    fma.rn.f32 %f0, %f3, %f5, %f6;
    st.global.f32 [%rd3], %f0;

Q2E_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 3. q3_k_gemv_f32
//    Warp-parallel GGML_TYPE_Q3_K (110 B/256) GEMV for arbitrary batch >= 1.
//    Strictly 2-byte-aligned loads only (110 is divisible by 2, NOT 4!).
//    Grid: (ceil(rows / 4), batch, 1), Block: (128, 1, 1) (4 warps = 4 rows/CTA)
// -----------------------------------------------------------------------------
.visible .entry q3_k_gemv_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .reg .u64 %rd<16>;
    .reg .u32 %r<42>;
    .reg .b16 %h<2>;
    .reg .f32 %f<16>;
    .reg .pred %p<6>;

    ld.param.u64 %rd0, [p_w];
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;        // warp_id in 0..4
    and.b32 %r5, %r3, 31;       // lane in 0..32
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;      // row = cta_x * 4 + warp_id
    mov.u32 %r7, %ctaid.y;      // batch_idx

    setp.ge.u32 %p0, %r6, %r0;
    setp.ge.u32 %p1, %r7, %r2;
    or.pred %p0, %p0, %p1;
    @%p0 bra Q3K_EXIT;

    shr.u32 %r8, %r1, 8;        // nb = k / 256
    mul.wide.u32 %rd3, %r8, 110;// row_bytes = nb * 110
    cvt.u64.u32 %rd4, %r6;
    mul.lo.u64 %rd3, %rd4, %rd3;
    add.u64 %rd3, %rd0, %rd3;   // blk_ptr

    mul.wide.u32 %rd5, %r7, %r1;
    cvt.u64.u32 %rd6, %r5;
    add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;   // x_ptr = &x[batch_idx, lane]

    // Scale byte shifts for sub16 = lane >> 4 (0 -> bytes 0,2; 1 -> bytes 1,3)
    shr.u32 %r9, %r5, 4;
    shl.b32 %r10, %r9, 3;       // sh_lo = 0 or 8
    add.u32 %r11, %r10, 16;     // sh_hi = 16 or 24
    cvt.u64.u32 %rd7, %r5;      // u64(lane)

    mov.f32 %f0, 0f00000000;    // acc
    mov.u32 %r12, 0;            // b = 0
Q3K_BLK_LOOP:
    setp.ge.u32 %p2, %r12, %r8;
    @%p2 bra Q3K_REDUCE;

    // Coalesced 32-byte loads for hmask[0..32], qs0[32..64], qs1[64..96]
    add.u64 %rd8, %rd3, %rd7;
    ld.global.nc.u8 %r13, [%rd8 + 0];   // hm_byte
    ld.global.nc.u8 %r14, [%rd8 + 32];  // qs0
    ld.global.nc.u8 %r15, [%rd8 + 64];  // qs1

    // 2-byte-aligned scale loads from blk[96..108] -> aux0, aux1, aux2
    ld.global.nc.u16 %r16, [%rd3 + 96];
    ld.global.nc.u16 %r17, [%rd3 + 98];
    shl.b32 %r17, %r17, 16;
    or.b32 %r18, %r16, %r17;            // aux0

    ld.global.nc.u16 %r16, [%rd3 + 100];
    ld.global.nc.u16 %r17, [%rd3 + 102];
    shl.b32 %r17, %r17, 16;
    or.b32 %r19, %r16, %r17;            // aux1

    ld.global.nc.u16 %r16, [%rd3 + 104];
    ld.global.nc.u16 %r17, [%rd3 + 106];
    shl.b32 %r17, %r17, 16;
    or.b32 %r20, %r16, %r17;            // aux2

    ld.global.nc.b16 %h0, [%rd3 + 108];
    cvt.f32.f16 %f1, %h0;               // d_all

    // Unpack 16 6-bit scales into 4 words s0..s3 (each byte in 0..63)
    and.b32 %r21, %r18, 0x0f0f0f0f;
    and.b32 %r22, %r20, 0x03030303;
    shl.b32 %r22, %r22, 4;
    or.b32 %r23, %r21, %r22;            // s0 (scales 0..3)

    and.b32 %r21, %r19, 0x0f0f0f0f;
    shr.u32 %r22, %r20, 2;
    and.b32 %r22, %r22, 0x03030303;
    shl.b32 %r22, %r22, 4;
    or.b32 %r24, %r21, %r22;            // s1 (scales 4..7)

    shr.u32 %r21, %r18, 4;
    and.b32 %r21, %r21, 0x0f0f0f0f;
    shr.u32 %r22, %r20, 4;
    and.b32 %r22, %r22, 0x03030303;
    shl.b32 %r22, %r22, 4;
    or.b32 %r25, %r21, %r22;            // s2 (scales 8..11)

    shr.u32 %r21, %r19, 4;
    and.b32 %r21, %r21, 0x0f0f0f0f;
    shr.u32 %r22, %r20, 6;
    and.b32 %r22, %r22, 0x03030303;
    shl.b32 %r22, %r22, 4;
    or.b32 %r26, %r21, %r22;            // s3 (scales 12..15)

    // 8 elements per lane across the 256-element block
    // e0: half=0, j=0 (qs0>>0, hm bit 0, s0 sh_lo, x+0)
    and.b32 %r27, %r14, 3;
    and.b32 %r28, %r13, 1;
    shl.b32 %r28, %r28, 2;
    add.s32 %r27, %r27, %r28;
    sub.s32 %r27, %r27, 4;
    shr.u32 %r29, %r23, %r10;
    and.b32 %r29, %r29, 255;
    sub.s32 %r29, %r29, 32;
    mul.lo.s32 %r27, %r27, %r29;
    cvt.rn.f32.s32 %f2, %r27;
    ld.global.nc.f32 %f3, [%rd5 + 0];
    mul.f32 %f4, %f2, %f3;

    // e1: half=0, j=1 (qs0>>2, hm bit 1, s0 sh_hi, x+128)
    shr.u32 %r27, %r14, 2;
    and.b32 %r27, %r27, 3;
    shr.u32 %r28, %r13, 1;
    and.b32 %r28, %r28, 1;
    shl.b32 %r28, %r28, 2;
    add.s32 %r27, %r27, %r28;
    sub.s32 %r27, %r27, 4;
    shr.u32 %r29, %r23, %r11;
    and.b32 %r29, %r29, 255;
    sub.s32 %r29, %r29, 32;
    mul.lo.s32 %r27, %r27, %r29;
    cvt.rn.f32.s32 %f2, %r27;
    ld.global.nc.f32 %f3, [%rd5 + 128];
    fma.rn.f32 %f4, %f2, %f3, %f4;

    // e2: half=0, j=2 (qs0>>4, hm bit 2, s1 sh_lo, x+256)
    shr.u32 %r27, %r14, 4;
    and.b32 %r27, %r27, 3;
    shr.u32 %r28, %r13, 2;
    and.b32 %r28, %r28, 1;
    shl.b32 %r28, %r28, 2;
    add.s32 %r27, %r27, %r28;
    sub.s32 %r27, %r27, 4;
    shr.u32 %r29, %r24, %r10;
    and.b32 %r29, %r29, 255;
    sub.s32 %r29, %r29, 32;
    mul.lo.s32 %r27, %r27, %r29;
    cvt.rn.f32.s32 %f2, %r27;
    ld.global.nc.f32 %f3, [%rd5 + 256];
    fma.rn.f32 %f4, %f2, %f3, %f4;

    // e3: half=0, j=3 (qs0>>6, hm bit 3, s1 sh_hi, x+384)
    shr.u32 %r27, %r14, 6;
    and.b32 %r27, %r27, 3;
    shr.u32 %r28, %r13, 3;
    and.b32 %r28, %r28, 1;
    shl.b32 %r28, %r28, 2;
    add.s32 %r27, %r27, %r28;
    sub.s32 %r27, %r27, 4;
    shr.u32 %r29, %r24, %r11;
    and.b32 %r29, %r29, 255;
    sub.s32 %r29, %r29, 32;
    mul.lo.s32 %r27, %r27, %r29;
    cvt.rn.f32.s32 %f2, %r27;
    ld.global.nc.f32 %f3, [%rd5 + 384];
    fma.rn.f32 %f4, %f2, %f3, %f4;

    // e4: half=1, j=0 (qs1>>0, hm bit 4, s2 sh_lo, x+512)
    and.b32 %r27, %r15, 3;
    shr.u32 %r28, %r13, 4;
    and.b32 %r28, %r28, 1;
    shl.b32 %r28, %r28, 2;
    add.s32 %r27, %r27, %r28;
    sub.s32 %r27, %r27, 4;
    shr.u32 %r29, %r25, %r10;
    and.b32 %r29, %r29, 255;
    sub.s32 %r29, %r29, 32;
    mul.lo.s32 %r27, %r27, %r29;
    cvt.rn.f32.s32 %f2, %r27;
    ld.global.nc.f32 %f3, [%rd5 + 512];
    fma.rn.f32 %f4, %f2, %f3, %f4;

    // e5: half=1, j=1 (qs1>>2, hm bit 5, s2 sh_hi, x+640)
    shr.u32 %r27, %r15, 2;
    and.b32 %r27, %r27, 3;
    shr.u32 %r28, %r13, 5;
    and.b32 %r28, %r28, 1;
    shl.b32 %r28, %r28, 2;
    add.s32 %r27, %r27, %r28;
    sub.s32 %r27, %r27, 4;
    shr.u32 %r29, %r25, %r11;
    and.b32 %r29, %r29, 255;
    sub.s32 %r29, %r29, 32;
    mul.lo.s32 %r27, %r27, %r29;
    cvt.rn.f32.s32 %f2, %r27;
    ld.global.nc.f32 %f3, [%rd5 + 640];
    fma.rn.f32 %f4, %f2, %f3, %f4;

    // e6: half=1, j=2 (qs1>>4, hm bit 6, s3 sh_lo, x+768)
    shr.u32 %r27, %r15, 4;
    and.b32 %r27, %r27, 3;
    shr.u32 %r28, %r13, 6;
    and.b32 %r28, %r28, 1;
    shl.b32 %r28, %r28, 2;
    add.s32 %r27, %r27, %r28;
    sub.s32 %r27, %r27, 4;
    shr.u32 %r29, %r26, %r10;
    and.b32 %r29, %r29, 255;
    sub.s32 %r29, %r29, 32;
    mul.lo.s32 %r27, %r27, %r29;
    cvt.rn.f32.s32 %f2, %r27;
    ld.global.nc.f32 %f3, [%rd5 + 768];
    fma.rn.f32 %f4, %f2, %f3, %f4;

    // e7: half=1, j=3 (qs1>>6, hm bit 7, s3 sh_hi, x+896)
    shr.u32 %r27, %r15, 6;
    and.b32 %r27, %r27, 3;
    shr.u32 %r28, %r13, 7;
    and.b32 %r28, %r28, 1;
    shl.b32 %r28, %r28, 2;
    add.s32 %r27, %r27, %r28;
    sub.s32 %r27, %r27, 4;
    shr.u32 %r29, %r26, %r11;
    and.b32 %r29, %r29, 255;
    sub.s32 %r29, %r29, 32;
    mul.lo.s32 %r27, %r27, %r29;
    cvt.rn.f32.s32 %f2, %r27;
    ld.global.nc.f32 %f3, [%rd5 + 896];
    fma.rn.f32 %f4, %f2, %f3, %f4;

    fma.rn.f32 %f0, %f4, %f1, %f0;

    add.u64 %rd3, %rd3, 110;
    add.u64 %rd5, %rd5, 1024;
    add.u32 %r12, %r12, 1;
    bra Q3K_BLK_LOOP;

Q3K_REDUCE:
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f5;

    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra Q3K_EXIT;

    mul.wide.u32 %rd9, %r7, %r0;
    cvt.u64.u32 %rd10, %r6;
    add.u64 %rd9, %rd9, %rd10;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd2, %rd9;
    st.global.f32 [%rd9], %f0;

Q3K_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 4. tq1_0_gemv_f32
//    High-bandwidth warp-parallel GGML_TYPE_TQ1_0 (54 B/256) decode GEMV.
//    8 warps (256 threads) = 8 rows/CTA sharing 4-block (1024-float) sm_x
//    superblocks with zero shared-memory bank conflicts.
//    Grid: (ceil(rows / 8), batch, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry tq1_0_gemv_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .shared .align 16 .f32 sm_x[1024];
    .reg .u64 %rd<20>;
    .reg .u32 %r<36>;
    .reg .b16 %h<2>;
    .reg .f32 %f<18>;
    .reg .pred %p<10>;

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
    add.u32 %r6, %r6, %r4;      // row = cta_x * 8 + warp_id
    mov.u32 %r7, %ctaid.y;      // batch_idx

    // CTA-uniform exit only so all 256 threads always reach bar.sync 0.
    setp.ge.u32 %p0, %r7, %r2;
    @%p0 bra TQ1V_EXIT;

    setp.lt.u32 %p1, %r6, %r0;  // p_row
    shr.u32 %r8, %r1, 8;        // nb = k / 256
    mul.wide.u32 %rd3, %r8, 54; // row_bytes = nb * 54
    sub.u32 %r9, %r0, 1;
    min.u32 %r10, %r6, %r9;
    cvt.u64.u32 %rd4, %r10;
    mul.lo.u64 %rd3, %rd4, %rd3;
    add.u64 %rd3, %rd0, %rd3;   // blk_ptr

    // x row base: &x[batch_idx, 0]
    mul.wide.u32 %rd5, %r7, %r1;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;

    mov.u64 %rd6, sm_x;
    cvt.u64.u32 %rd7, %r5;      // u64(lane)
    mul.wide.u32 %rd8, %r5, 4;  // lane * 4 (Stage A sm_x offset)

    // Stage B/C lane role: lane < 16 -> base (160+lane)*4, stride 64;
    //                      16 <= lane < 20 -> base (240+lane-16)*4, stride 16.
    setp.lt.u32 %p2, %r5, 20;   // active in Stage B/C
    setp.lt.u32 %p3, %r5, 16;   // Stage B (5 trits) vs Stage C (4 trits)

    sub.u32 %r11, %r5, 16;
    add.u32 %r11, %r11, 240;
    mov.u32 %r12, 4;
    @!%p3 bra TQ1V_ROLE_DONE;
    add.u32 %r11, %r5, 160;
    mov.u32 %r12, 16;
TQ1V_ROLE_DONE:
    mul.wide.u32 %rd9, %r11, 4; // bc_off_bytes
    mul.wide.u32 %rd10, %r12, 4;// bc_stride_bytes

    mov.f32 %f0, 0f00000000;    // acc
    mov.u32 %r13, 0;            // b0 = 0
TQ1V_SUPER_LOOP:
    setp.ge.u32 %p4, %r13, %r8;
    @%p4 bra TQ1V_REDUCE;

    sub.u32 %r14, %r8, %r13;
    min.u32 %r14, %r14, 4;      // c_blks in 1..4
    shl.b32 %r15, %r14, 8;      // c_elems = c_blks * 256

    // Cooperative v4 load of c_elems floats into sm_x[0..c_elems]
    shl.b32 %r16, %r3, 2;       // tid * 4
    setp.lt.u32 %p5, %r16, %r15;
    @!%p5 bra TQ1V_LOAD_SYNC;
    shl.b32 %r17, %r13, 8;      // b0 * 256
    add.u32 %r17, %r17, %r16;
    mul.wide.u32 %rd11, %r17, 4;
    add.u64 %rd11, %rd5, %rd11;
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd11];
    mul.wide.u32 %rd12, %r16, 4;
    add.u64 %rd12, %rd6, %rd12;
    st.shared.v4.f32 [%rd12], {%f10, %f11, %f12, %f13};
TQ1V_LOAD_SYNC:
    bar.sync 0;

    @!%p1 bra TQ1V_NEXT_SUPER;

    mov.u32 %r18, 0;            // bi = 0..c_blks
    mov.u64 %rd13, %rd6;        // sm_blk = sm_x + bi * 1024
TQ1V_BLK_LOOP:
    setp.ge.u32 %p6, %r18, %r14;
    @%p6 bra TQ1V_NEXT_SUPER;

    // Stage A: 32 lanes read qs[0..32], 5 trits -> x[lane + n*32]
    add.u64 %rd14, %rd3, %rd7;
    ld.global.nc.u8 %r19, [%rd14];
    ld.global.nc.b16 %h0, [%rd3 + 52];
    cvt.f32.f16 %f1, %h0;       // d

    add.u64 %rd15, %rd13, %rd8;
    ld.shared.f32 %f10, [%rd15 + 0];
    ld.shared.f32 %f11, [%rd15 + 128];
    ld.shared.f32 %f12, [%rd15 + 256];
    ld.shared.f32 %f13, [%rd15 + 384];
    ld.shared.f32 %f14, [%rd15 + 512];

    mul.lo.u32 %r20, %r19, 3; shr.u32 %r21, %r20, 8; sub.s32 %r22, %r21, 1; cvt.rn.f32.s32 %f2, %r22; and.b32 %r19, %r20, 255;
    mul.f32 %f3, %f2, %f10;
    mul.lo.u32 %r20, %r19, 3; shr.u32 %r21, %r20, 8; sub.s32 %r22, %r21, 1; cvt.rn.f32.s32 %f2, %r22; and.b32 %r19, %r20, 255;
    fma.rn.f32 %f3, %f2, %f11, %f3;
    mul.lo.u32 %r20, %r19, 3; shr.u32 %r21, %r20, 8; sub.s32 %r22, %r21, 1; cvt.rn.f32.s32 %f2, %r22; and.b32 %r19, %r20, 255;
    fma.rn.f32 %f3, %f2, %f12, %f3;
    mul.lo.u32 %r20, %r19, 3; shr.u32 %r21, %r20, 8; sub.s32 %r22, %r21, 1; cvt.rn.f32.s32 %f2, %r22; and.b32 %r19, %r20, 255;
    fma.rn.f32 %f3, %f2, %f13, %f3;
    mul.lo.u32 %r20, %r19, 3; shr.u32 %r21, %r20, 8; sub.s32 %r22, %r21, 1; cvt.rn.f32.s32 %f2, %r22;
    fma.rn.f32 %f3, %f2, %f14, %f3;

    // Stage B (lanes 0..16, 5 trits) & Stage C (lanes 16..20, 4 trits)
    @!%p2 bra TQ1V_BLK_SCALE;
    ld.global.nc.u8 %r19, [%rd14 + 32];
    add.u64 %rd16, %rd13, %rd9;
    ld.shared.f32 %f10, [%rd16]; add.u64 %rd16, %rd16, %rd10;
    ld.shared.f32 %f11, [%rd16]; add.u64 %rd16, %rd16, %rd10;
    ld.shared.f32 %f12, [%rd16]; add.u64 %rd16, %rd16, %rd10;
    ld.shared.f32 %f13, [%rd16];
    @%p3 add.u64 %rd16, %rd16, %rd10;
    @%p3 ld.shared.f32 %f14, [%rd16];

    mul.lo.u32 %r20, %r19, 3; shr.u32 %r21, %r20, 8; sub.s32 %r22, %r21, 1; cvt.rn.f32.s32 %f2, %r22; and.b32 %r19, %r20, 255;
    fma.rn.f32 %f3, %f2, %f10, %f3;
    mul.lo.u32 %r20, %r19, 3; shr.u32 %r21, %r20, 8; sub.s32 %r22, %r21, 1; cvt.rn.f32.s32 %f2, %r22; and.b32 %r19, %r20, 255;
    fma.rn.f32 %f3, %f2, %f11, %f3;
    mul.lo.u32 %r20, %r19, 3; shr.u32 %r21, %r20, 8; sub.s32 %r22, %r21, 1; cvt.rn.f32.s32 %f2, %r22; and.b32 %r19, %r20, 255;
    fma.rn.f32 %f3, %f2, %f12, %f3;
    mul.lo.u32 %r20, %r19, 3; shr.u32 %r21, %r20, 8; sub.s32 %r22, %r21, 1; cvt.rn.f32.s32 %f2, %r22; and.b32 %r19, %r20, 255;
    fma.rn.f32 %f3, %f2, %f13, %f3;
    @%p3 mul.lo.u32 %r20, %r19, 3;
    @%p3 shr.u32 %r21, %r20, 8;
    @%p3 sub.s32 %r22, %r21, 1;
    @%p3 cvt.rn.f32.s32 %f2, %r22;
    @%p3 fma.rn.f32 %f3, %f2, %f14, %f3;

TQ1V_BLK_SCALE:
    fma.rn.f32 %f0, %f3, %f1, %f0;

    add.u64 %rd3, %rd3, 54;
    add.u64 %rd13, %rd13, 1024;
    add.u32 %r18, %r18, 1;
    bra TQ1V_BLK_LOOP;

TQ1V_NEXT_SUPER:
    bar.sync 0;
    add.u32 %r13, %r13, %r14;
    bra TQ1V_SUPER_LOOP;

TQ1V_REDUCE:
    @!%p1 bra TQ1V_EXIT;
    shfl.sync.bfly.b32 %f4, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f4;

    setp.eq.u32 %p7, %r5, 0;
    @!%p7 bra TQ1V_EXIT;

    mul.wide.u32 %rd17, %r7, %r0;
    cvt.u64.u32 %rd18, %r6;
    add.u64 %rd17, %rd17, %rd18;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd2, %rd17;
    st.global.f32 [%rd17], %f0;

TQ1V_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 5. tq1_0_gemm_tc_f32
//    Tensor Core mma.sync.aligned.m16n8k16 BF16 prefill GEMM over raw TQ1_0
//    blocks with ZERO host repacking, ZERO extra VRAM, and ZERO FP16->BF16
//    scale loss: trits {-1, 0, +1} are unpacked bit-exact into padded BF16
//    shared memory (64 x 264 u16 = 33 KiB, zero bank conflicts), accumulated
//    over each 256-element block in FP32, then multiplied ONCE per block by
//    exact FP32 f16_to_f32(d).
//    Preconditions: rows > 0 && rows % 64 == 0, k > 0 && k % 256 == 0, batch >= 1.
//    Grid: (rows / 64, ceil(batch / 64), 1), Block: (128, 1, 1) (4 warps)
// -----------------------------------------------------------------------------
.visible .entry tq1_0_gemm_tc_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .shared .align 16 .u16 sm_w[16896]; // 64 rows * 264 u16 (stride 528B => zero bank conflicts)
    .shared .align 16 .f32 sm_d[64];
    .reg .u64 %rd<26>;
    .reg .u32 %r<38>;
    .reg .b16 %h<2>;
    .reg .f32 %f<18>;
    .reg .f32 %fd<8>;
    .reg .f32 %c<32>;
    .reg .f32 %t<32>;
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
    shr.u32 %r4, %r3, 5;            // warp in 0..4
    and.b32 %r5, %r3, 31;           // lane in 0..32
    shr.u32 %r6, %r5, 2;            // group_id in 0..8
    and.b32 %r7, %r5, 3;            // tid_in_group in 0..4
    shl.b32 %r8, %r7, 1;            // col_pair in {0, 2, 4, 6}
    and.b32 %r9, %r4, 1;            // wm in 0..2
    shr.u32 %r10, %r4, 1;           // wn in 0..2

    mov.u32 %r11, %ctaid.x;         // tile along rows (N)
    mov.u32 %r12, %ctaid.y;         // tile along batch (M)
    shl.b32 %r24, %r11, 6;          // n_cta = bx * 64
    shl.b32 %r25, %r12, 6;          // m_cta = by * 64

    // CTA-uniform guard only (all 4 warps cooperate on sm_w + bar.sync 0).
    setp.ge.u32 %p0, %r24, %r0;
    setp.ge.u32 %p1, %r25, %r2;
    or.pred %p0, %p0, %p1;
    @%p0 bra TQTC_EXIT;

    mad.lo.u32 %r13, %r9, 32, %r25; // m0 = m_cta + wm * 32
    mad.lo.u32 %r14, %r10, 32, %r24;// n0 = n_cta + wn * 32

    add.u32 %r15, %r13, %r6;        // m_r0 = m0 + group_id
    add.u32 %r16, %r15, 8;          // m_r1 = m_r0 + 8
    add.u32 %r17, %r15, 16;         // m_r2 = m_r0 + 16
    add.u32 %r18, %r15, 24;         // m_r3 = m_r0 + 24
    sub.u32 %r19, %r2, 1;           // M - 1

    cvt.u64.u32 %rd11, %r8;         // u64(col_pair)

    // 64-bit X pointers for 4 rows (clamped to M - 1; stores predicated at exit).
    min.u32 %r20, %r15, %r19;
    mul.wide.u32 %rd12, %r20, %r1;
    add.u64 %rd12, %rd12, %rd11;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd3, %rd1, %rd12;

    min.u32 %r20, %r16, %r19;
    mul.wide.u32 %rd12, %r20, %r1;
    add.u64 %rd12, %rd12, %rd11;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd4, %rd1, %rd12;

    min.u32 %r20, %r17, %r19;
    mul.wide.u32 %rd12, %r20, %r1;
    add.u64 %rd12, %rd12, %rd11;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd5, %rd1, %rd12;

    min.u32 %r20, %r18, %r19;
    mul.wide.u32 %rd12, %r20, %r1;
    add.u64 %rd12, %rd12, %rd11;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd6, %rd1, %rd12;

    // Weight row_bytes = (k / 256) * 54; base weight ptr for this warp's first unpacked row
    shr.u32 %r21, %r1, 8;           // nb = k / 256
    mul.wide.u32 %rd13, %r21, 54;   // row_bytes (u64)
    shl.b32 %r26, %r4, 4;           // warp_row0_loc = warp * 16
    add.u32 %r27, %r24, %r26;       // warp_row0_glob = n_cta + warp * 16
    cvt.u64.u32 %rd14, %r27;
    mul.lo.u64 %rd14, %rd14, %rd13;
    add.u64 %rd14, %rd0, %rd14;     // w_warp_base (block 0 of warp's first row)

    // Precompute sm_w base pointers for this warp's 4 B-subtiles (n_loc = wn*32 + {0,8,16,24} + group_id)
    mov.u64 %rd15, sm_w;
    shl.b32 %r28, %r10, 5;          // wn * 32
    add.u32 %r29, %r28, %r6;        // wn*32 + group_id
    mul.wide.u32 %rd16, %r29, 528;
    mul.wide.u32 %rd17, %r8, 2;     // col_pair * 2 bytes
    add.u64 %rd16, %rd16, %rd17;
    add.u64 %rd16, %rd15, %rd16;    // sm_b0_base (offset +0, +4224, +8448, +12672 for +0,+8,+16,+24 rows)

    // Precompute sm_d base pointer for this warp's scales: &sm_d[wn*32 + col_pair]
    mov.u64 %rd18, sm_d;
    add.u32 %r30, %r28, %r8;        // wn*32 + col_pair
    mul.wide.u32 %rd19, %r30, 4;
    add.u64 %rd18, %rd18, %rd19;

    // Precompute lane-specific unpack offsets into sm_w row
    cvt.u64.u32 %rd20, %r5;         // u64(lane)
    setp.eq.u32 %p5, %r5, 0;        // lane == 0 (loads d)
    setp.lt.u32 %p6, %r5, 16;       // Stage B
    setp.ge.u32 %p7, %r5, 16;
    setp.lt.u32 %p8, %r5, 20;
    and.pred %p7, %p7, %p8;         // Stage C (16 <= lane < 20)

    mov.f32 %c0,  0f00000000; mov.f32 %c1,  0f00000000;
    mov.f32 %c2,  0f00000000; mov.f32 %c3,  0f00000000;
    mov.f32 %c4,  0f00000000; mov.f32 %c5,  0f00000000;
    mov.f32 %c6,  0f00000000; mov.f32 %c7,  0f00000000;
    mov.f32 %c8,  0f00000000; mov.f32 %c9,  0f00000000;
    mov.f32 %c10, 0f00000000; mov.f32 %c11, 0f00000000;
    mov.f32 %c12, 0f00000000; mov.f32 %c13, 0f00000000;
    mov.f32 %c14, 0f00000000; mov.f32 %c15, 0f00000000;
    mov.f32 %c16, 0f00000000; mov.f32 %c17, 0f00000000;
    mov.f32 %c18, 0f00000000; mov.f32 %c19, 0f00000000;
    mov.f32 %c20, 0f00000000; mov.f32 %c21, 0f00000000;
    mov.f32 %c22, 0f00000000; mov.f32 %c23, 0f00000000;
    mov.f32 %c24, 0f00000000; mov.f32 %c25, 0f00000000;
    mov.f32 %c26, 0f00000000; mov.f32 %c27, 0f00000000;
    mov.f32 %c28, 0f00000000; mov.f32 %c29, 0f00000000;
    mov.f32 %c30, 0f00000000; mov.f32 %c31, 0f00000000;

    mov.u32 %r22, 0;                // blk index b = 0..nb
TQTC_BLK_LOOP:
    setp.ge.u32 %p2, %r22, %r21;
    @%p2 bra TQTC_DONE;

    // Step A: Each warp unpacks 16 TQ1_0 blocks into sm_w[warp*16..+16] and sm_d[warp*16..+16].
    mul.wide.u32 %rd21, %r22, 54;
    add.u64 %rd21, %rd14, %rd21;    // w_row_ptr for ri = 0
    mul.wide.u32 %rd22, %r26, 528;
    add.u64 %rd22, %rd15, %rd22;    // sm_row_ptr for ri = 0
    mov.u64 %rd23, sm_d;
    mul.wide.u32 %rd24, %r26, 4;
    add.u64 %rd23, %rd23, %rd24;    // sm_d_ptr for ri = 0

    mov.u32 %r31, 0;                // ri = 0..16
TQTC_UNPACK_ROW:
    setp.ge.u32 %p3, %r31, 16;
    @%p3 bra TQTC_UNPACK_DONE;

    @!%p5 bra TQTC_SKIP_D;
    ld.global.nc.b16 %h0, [%rd21 + 52];
    cvt.f32.f16 %f16, %h0;
    st.shared.f32 [%rd23], %f16;
TQTC_SKIP_D:

    // Stage A: 32 lanes unpack qs[0..32] -> 5 BF16 trits at [sm_row + lane*2 + {0,64,128,192,256}]
    add.u64 %rd24, %rd21, %rd20;
    ld.global.nc.u8 %r32, [%rd24];
    shl.b32 %r33, %r5, 1;           // lane * 2 bytes
    cvt.u64.u32 %rd25, %r33;
    add.u64 %rd25, %rd22, %rd25;

    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 +   0], %r36; and.b32 %r32, %r34, 255;
    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 +  64], %r36; and.b32 %r32, %r34, 255;
    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 + 128], %r36; and.b32 %r32, %r34, 255;
    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 + 192], %r36; and.b32 %r32, %r34, 255;
    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 + 256], %r36;

    // Stage B: lanes 0..16 unpack qs[32..48] -> 5 BF16 trits at [sm_row + 320 + lane*2 + {0,32,64,96,128}]
    @!%p6 bra TQTC_STAGE_C;
    ld.global.nc.u8 %r32, [%rd24 + 32];
    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 + 320], %r36; and.b32 %r32, %r34, 255;
    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 + 352], %r36; and.b32 %r32, %r34, 255;
    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 + 384], %r36; and.b32 %r32, %r34, 255;
    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 + 416], %r36; and.b32 %r32, %r34, 255;
    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 + 448], %r36;

TQTC_STAGE_C:
    // Stage C: lanes 16..20 unpack qh[0..4] -> 4 BF16 trits at [sm_row + 480 + (lane-16)*2 + {0,8,16,24}]
    @!%p7 bra TQTC_UNPACK_NEXT;
    ld.global.nc.u8 %r32, [%rd24 + 32];
    sub.u32 %r33, %r5, 16;
    shl.b32 %r33, %r33, 1;
    add.u32 %r33, %r33, 480;
    cvt.u64.u32 %rd25, %r33;
    add.u64 %rd25, %rd22, %rd25;
    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 +  0], %r36; and.b32 %r32, %r34, 255;
    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 +  8], %r36; and.b32 %r32, %r34, 255;
    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 + 16], %r36; and.b32 %r32, %r34, 255;
    mul.lo.u32 %r34, %r32, 3; shr.u32 %r35, %r34, 8; sub.s32 %r36, %r35, 1; cvt.rn.f32.s32 %f17, %r36; mov.b32 %r36, %f17; shr.u32 %r36, %r36, 16; st.shared.u16 [%rd25 + 24], %r36;

TQTC_UNPACK_NEXT:
    add.u64 %rd21, %rd21, %rd13;    // next row's block
    add.u64 %rd22, %rd22, 528;      // next sm_w row
    add.u64 %rd23, %rd23, 4;        // next sm_d slot
    add.u32 %r31, %r31, 1;
    bra TQTC_UNPACK_ROW;

TQTC_UNPACK_DONE:
    bar.sync 0;

    // Step B: 16 Tensor Core m16n8k16 steps over this 256-element block into %t0..%t31
    mov.f32 %t0,  0f00000000; mov.f32 %t1,  0f00000000;
    mov.f32 %t2,  0f00000000; mov.f32 %t3,  0f00000000;
    mov.f32 %t4,  0f00000000; mov.f32 %t5,  0f00000000;
    mov.f32 %t6,  0f00000000; mov.f32 %t7,  0f00000000;
    mov.f32 %t8,  0f00000000; mov.f32 %t9,  0f00000000;
    mov.f32 %t10, 0f00000000; mov.f32 %t11, 0f00000000;
    mov.f32 %t12, 0f00000000; mov.f32 %t13, 0f00000000;
    mov.f32 %t14, 0f00000000; mov.f32 %t15, 0f00000000;
    mov.f32 %t16, 0f00000000; mov.f32 %t17, 0f00000000;
    mov.f32 %t18, 0f00000000; mov.f32 %t19, 0f00000000;
    mov.f32 %t20, 0f00000000; mov.f32 %t21, 0f00000000;
    mov.f32 %t22, 0f00000000; mov.f32 %t23, 0f00000000;
    mov.f32 %t24, 0f00000000; mov.f32 %t25, 0f00000000;
    mov.f32 %t26, 0f00000000; mov.f32 %t27, 0f00000000;
    mov.f32 %t28, 0f00000000; mov.f32 %t29, 0f00000000;
    mov.f32 %t30, 0f00000000; mov.f32 %t31, 0f00000000;

    mov.u64 %rd7, %rd16;            // sm_b0
    add.u64 %rd8, %rd16, 4224;      // sm_b1 (+8 rows * 528)
    add.u64 %rd9, %rd16, 8448;      // sm_b2 (+16 rows * 528)
    add.u64 %rd10, %rd16, 12672;    // sm_b3 (+24 rows * 528)

    mov.u32 %r37, 0;                // ks = 0..16
TQTC_MMA_LOOP:
    setp.ge.u32 %p4, %r37, 16;
    @%p4 bra TQTC_MMA_DONE;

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

    ld.shared.u32 %b0, [%rd7];
    ld.shared.u32 %b1, [%rd7  + 16];
    ld.shared.u32 %b2, [%rd8];
    ld.shared.u32 %b3, [%rd8  + 16];
    ld.shared.u32 %b4, [%rd9];
    ld.shared.u32 %b5, [%rd9  + 16];
    ld.shared.u32 %b6, [%rd10];
    ld.shared.u32 %b7, [%rd10 + 16];

    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%t0,  %t1,  %t2,  %t3},  {%a0, %a1, %a2, %a3}, {%b0, %b1}, {%t0,  %t1,  %t2,  %t3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%t4,  %t5,  %t6,  %t7},  {%a0, %a1, %a2, %a3}, {%b2, %b3}, {%t4,  %t5,  %t6,  %t7};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%t8,  %t9,  %t10, %t11}, {%a0, %a1, %a2, %a3}, {%b4, %b5}, {%t8,  %t9,  %t10, %t11};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%t12, %t13, %t14, %t15}, {%a0, %a1, %a2, %a3}, {%b6, %b7}, {%t12, %t13, %t14, %t15};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%t16, %t17, %t18, %t19}, {%a4, %a5, %a6, %a7}, {%b0, %b1}, {%t16, %t17, %t18, %t19};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%t20, %t21, %t22, %t23}, {%a4, %a5, %a6, %a7}, {%b2, %b3}, {%t20, %t21, %t22, %t23};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%t24, %t25, %t26, %t27}, {%a4, %a5, %a6, %a7}, {%b4, %b5}, {%t24, %t25, %t26, %t27};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%t28, %t29, %t30, %t31}, {%a4, %a5, %a6, %a7}, {%b6, %b7}, {%t28, %t29, %t30, %t31};

    add.u64 %rd3,  %rd3,  64;
    add.u64 %rd4,  %rd4,  64;
    add.u64 %rd5,  %rd5,  64;
    add.u64 %rd6,  %rd6,  64;
    add.u64 %rd7,  %rd7,  32;
    add.u64 %rd8,  %rd8,  32;
    add.u64 %rd9,  %rd9,  32;
    add.u64 %rd10, %rd10, 32;
    add.u32 %r37,  %r37,  1;
    bra.uni TQTC_MMA_LOOP;

TQTC_MMA_DONE:
    // Step C: Exact FP32 per-block scale accumulation into %c0..%c31
    ld.shared.v2.f32 {%fd0, %fd1}, [%rd18 +  0];
    ld.shared.v2.f32 {%fd2, %fd3}, [%rd18 + 32];
    ld.shared.v2.f32 {%fd4, %fd5}, [%rd18 + 64];
    ld.shared.v2.f32 {%fd6, %fd7}, [%rd18 + 96];

    fma.rn.f32 %c0,  %t0,  %fd0, %c0;  fma.rn.f32 %c1,  %t1,  %fd1, %c1;
    fma.rn.f32 %c2,  %t2,  %fd0, %c2;  fma.rn.f32 %c3,  %t3,  %fd1, %c3;
    fma.rn.f32 %c4,  %t4,  %fd2, %c4;  fma.rn.f32 %c5,  %t5,  %fd3, %c5;
    fma.rn.f32 %c6,  %t6,  %fd2, %c6;  fma.rn.f32 %c7,  %t7,  %fd3, %c7;
    fma.rn.f32 %c8,  %t8,  %fd4, %c8;  fma.rn.f32 %c9,  %t9,  %fd5, %c9;
    fma.rn.f32 %c10, %t10, %fd4, %c10; fma.rn.f32 %c11, %t11, %fd5, %c11;
    fma.rn.f32 %c12, %t12, %fd6, %c12; fma.rn.f32 %c13, %t13, %fd7, %c13;
    fma.rn.f32 %c14, %t14, %fd6, %c14; fma.rn.f32 %c15, %t15, %fd7, %c15;
    fma.rn.f32 %c16, %t16, %fd0, %c16; fma.rn.f32 %c17, %t17, %fd1, %c17;
    fma.rn.f32 %c18, %t18, %fd0, %c18; fma.rn.f32 %c19, %t19, %fd1, %c19;
    fma.rn.f32 %c20, %t20, %fd2, %c20; fma.rn.f32 %c21, %t21, %fd3, %c21;
    fma.rn.f32 %c22, %t22, %fd2, %c22; fma.rn.f32 %c23, %t23, %fd3, %c23;
    fma.rn.f32 %c24, %t24, %fd4, %c24; fma.rn.f32 %c25, %t25, %fd5, %c25;
    fma.rn.f32 %c26, %t26, %fd4, %c26; fma.rn.f32 %c27, %t27, %fd5, %c27;
    fma.rn.f32 %c28, %t28, %fd6, %c28; fma.rn.f32 %c29, %t29, %fd7, %c29;
    fma.rn.f32 %c30, %t30, %fd6, %c30; fma.rn.f32 %c31, %t31, %fd7, %c31;

    bar.sync 0;
    add.u32 %r22, %r22, 1;
    bra.uni TQTC_BLK_LOOP;

TQTC_DONE:
    add.u32 %r23, %r14, %r8;        // c_col0 = n0 + col_pair
    cvt.u64.u32 %rd24, %r23;

    setp.lt.u32 %p9, %r15, %r2;
    @!%p9 bra TQTC_STORE_R1;
    mul.wide.u32 %rd25, %r15, %r0;
    add.u64 %rd25, %rd25, %rd24;
    shl.b64 %rd25, %rd25, 2;
    add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c0,  %c1};
    st.global.v2.f32 [%rd25 + 32], {%c4,  %c5};
    st.global.v2.f32 [%rd25 + 64], {%c8,  %c9};
    st.global.v2.f32 [%rd25 + 96], {%c12, %c13};

TQTC_STORE_R1:
    setp.lt.u32 %p9, %r16, %r2;
    @!%p9 bra TQTC_STORE_R2;
    mul.wide.u32 %rd25, %r16, %r0;
    add.u64 %rd25, %rd25, %rd24;
    shl.b64 %rd25, %rd25, 2;
    add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c2,  %c3};
    st.global.v2.f32 [%rd25 + 32], {%c6,  %c7};
    st.global.v2.f32 [%rd25 + 64], {%c10, %c11};
    st.global.v2.f32 [%rd25 + 96], {%c14, %c15};

TQTC_STORE_R2:
    setp.lt.u32 %p9, %r17, %r2;
    @!%p9 bra TQTC_STORE_R3;
    mul.wide.u32 %rd25, %r17, %r0;
    add.u64 %rd25, %rd25, %rd24;
    shl.b64 %rd25, %rd25, 2;
    add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c16, %c17};
    st.global.v2.f32 [%rd25 + 32], {%c20, %c21};
    st.global.v2.f32 [%rd25 + 64], {%c24, %c25};
    st.global.v2.f32 [%rd25 + 96], {%c28, %c29};

TQTC_STORE_R3:
    setp.lt.u32 %p9, %r18, %r2;
    @!%p9 bra TQTC_EXIT;
    mul.wide.u32 %rd25, %r18, %r0;
    add.u64 %rd25, %rd25, %rd24;
    shl.b64 %rd25, %rd25, 2;
    add.u64 %rd25, %rd2, %rd25;
    st.global.v2.f32 [%rd25 +  0], {%c18, %c19};
    st.global.v2.f32 [%rd25 + 32], {%c22, %c23};
    st.global.v2.f32 [%rd25 + 64], {%c26, %c27};
    st.global.v2.f32 [%rd25 + 96], {%c30, %c31};

TQTC_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 6. gdn_alpha_beta_decay_f16
//    Fused F16 ssm_alpha + ssm_beta GEMV + GDN decay/beta gates in FP32:
//      decay[b, hv] = exp(ssm_a[hv] * softplus(dot(wa_f16[hv], x[b]) + dt_bias[hv]))
//      beta[b, hv]  = sigmoid(dot(wb_f16[hv], x[b]))
//    Keeps F16 ssm_alpha/ssm_beta native on GPU (halving VRAM and DRAM traffic).
//    Preconditions: k > 0 && k % 4 == 0, nv > 0, batch > 0.
//    Grid: (nv, batch, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry gdn_alpha_beta_decay_f16(
    .param .u64 p_wa,
    .param .u64 p_wb,
    .param .u64 p_x,
    .param .u64 p_ssma,
    .param .u64 p_dtb,
    .param .u64 p_dec,
    .param .u64 p_bet,
    .param .u32 p_nv,
    .param .u32 p_k,
    .param .u32 p_batch
) {
    .shared .align 4 .f32 sm_a[8];
    .shared .align 4 .f32 sm_b[8];
    .reg .u64 %rd<18>;
    .reg .u32 %r<20>;
    .reg .b16 %h<8>;
    .reg .f32 %f<32>;
    .reg .pred %p<4>;

    ld.param.u64 %rd0, [p_wa];
    ld.param.u64 %rd1, [p_wb];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_ssma];
    ld.param.u64 %rd4, [p_dtb];
    ld.param.u64 %rd5, [p_dec];
    ld.param.u64 %rd6, [p_bet];
    ld.param.u32 %r0, [p_nv];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_batch];

    mov.u32 %r3, %ctaid.x;      // hv in 0..nv
    mov.u32 %r4, %ctaid.y;      // b in 0..batch
    mov.u32 %r5, %tid.x;        // tid in 0..256

    setp.ge.u32 %p0, %r3, %r0;
    setp.ge.u32 %p1, %r4, %r2;
    or.pred %p0, %p0, %p1;
    @%p0 bra ABDF16_EXIT;

    // 64-bit row bases: wa/wb are F16 (2 B/elem), x is F32 (4 B/elem)
    mul.wide.u32 %rd7, %r3, %r1;
    shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd0, %rd7;   // &wa[hv, 0]
    add.u64 %rd9, %rd1, %rd7;   // &wb[hv, 0]

    mul.wide.u32 %rd10, %r4, %r1;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10; // &x[b, 0]

    shr.u32 %r6, %r1, 2;        // k4 = k / 4
    mov.f32 %f0, 0f00000000;    // acc_a
    mov.f32 %f1, 0f00000000;    // acc_b
    mov.u32 %r7, %r5;
ABDF16_LOOP:
    setp.ge.u32 %p2, %r7, %r6;
    @%p2 bra ABDF16_RED;
    mul.wide.u32 %rd11, %r7, 8;
    add.u64 %rd12, %rd8, %rd11;
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd12];
    add.u64 %rd12, %rd9, %rd11;
    ld.global.nc.v2.u32 {%r12, %r13}, [%rd12];
    shl.b64 %rd11, %rd11, 1;
    add.u64 %rd12, %rd10, %rd11;
    ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd12];

    mov.b32 {%h0, %h1}, %r10;
    mov.b32 {%h2, %h3}, %r11;
    cvt.f32.f16 %f6, %h0;
    cvt.f32.f16 %f7, %h1;
    cvt.f32.f16 %f8, %h2;
    cvt.f32.f16 %f9, %h3;
    fma.rn.f32 %f0, %f2, %f6, %f0;
    fma.rn.f32 %f0, %f3, %f7, %f0;
    fma.rn.f32 %f0, %f4, %f8, %f0;
    fma.rn.f32 %f0, %f5, %f9, %f0;

    mov.b32 {%h4, %h5}, %r12;
    mov.b32 {%h6, %h7}, %r13;
    cvt.f32.f16 %f10, %h4;
    cvt.f32.f16 %f11, %h5;
    cvt.f32.f16 %f12, %h6;
    cvt.f32.f16 %f13, %h7;
    fma.rn.f32 %f1, %f2, %f10, %f1;
    fma.rn.f32 %f1, %f3, %f11, %f1;
    fma.rn.f32 %f1, %f4, %f12, %f1;
    fma.rn.f32 %f1, %f5, %f13, %f1;

    add.u32 %r7, %r7, 256;
    bra ABDF16_LOOP;

ABDF16_RED:
    shfl.sync.bfly.b32 %f14, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0,  8, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0,  4, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0,  2, 31, 0xffffffff; add.f32 %f0, %f0, %f14;
    shfl.sync.bfly.b32 %f14, %f0,  1, 31, 0xffffffff; add.f32 %f0, %f0, %f14;

    shfl.sync.bfly.b32 %f14, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f14;
    shfl.sync.bfly.b32 %f14, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f14;

    and.b32 %r8, %r5, 31;
    shr.u32 %r9, %r5, 5;
    setp.eq.u32 %p2, %r8, 0;
    @!%p2 bra ABDF16_SYNC;
    mov.u64 %rd13, sm_a;
    mul.wide.u32 %rd14, %r9, 4;
    add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    mov.u64 %rd13, sm_b;
    add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f1;
ABDF16_SYNC:
    bar.sync 0;

    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra ABDF16_EXIT;

    mov.u64 %rd13, sm_a;
    ld.shared.f32 %f0, [%rd13 +  0];
    ld.shared.f32 %f14, [%rd13 +  4]; add.f32 %f0, %f0, %f14;
    ld.shared.f32 %f14, [%rd13 +  8]; add.f32 %f0, %f0, %f14;
    ld.shared.f32 %f14, [%rd13 + 12]; add.f32 %f0, %f0, %f14;
    ld.shared.f32 %f14, [%rd13 + 16]; add.f32 %f0, %f0, %f14;
    ld.shared.f32 %f14, [%rd13 + 20]; add.f32 %f0, %f0, %f14;
    ld.shared.f32 %f14, [%rd13 + 24]; add.f32 %f0, %f0, %f14;
    ld.shared.f32 %f14, [%rd13 + 28]; add.f32 %f0, %f0, %f14;

    mov.u64 %rd13, sm_b;
    ld.shared.f32 %f1, [%rd13 +  0];
    ld.shared.f32 %f14, [%rd13 +  4]; add.f32 %f1, %f1, %f14;
    ld.shared.f32 %f14, [%rd13 +  8]; add.f32 %f1, %f1, %f14;
    ld.shared.f32 %f14, [%rd13 + 12]; add.f32 %f1, %f1, %f14;
    ld.shared.f32 %f14, [%rd13 + 16]; add.f32 %f1, %f1, %f14;
    ld.shared.f32 %f14, [%rd13 + 20]; add.f32 %f1, %f1, %f14;
    ld.shared.f32 %f14, [%rd13 + 24]; add.f32 %f1, %f1, %f14;
    ld.shared.f32 %f14, [%rd13 + 28]; add.f32 %f1, %f1, %f14;

    mul.wide.u32 %rd15, %r3, 4;
    add.u64 %rd16, %rd3, %rd15; ld.global.nc.f32 %f15, [%rd16]; // ssm_a
    add.u64 %rd16, %rd4, %rd15; ld.global.nc.f32 %f16, [%rd16]; // dt_bias

    // softplus(alpha + dt_bias)
    add.f32 %f17, %f0, %f16;
    abs.f32 %f18, %f17;
    neg.f32 %f18, %f18;
    mul.f32 %f19, %f18, 0f3fb8aa3b;
    ex2.approx.f32 %f20, %f19;
    add.f32 %f20, %f20, 0f3f800000;
    lg2.approx.f32 %f21, %f20;
    mul.f32 %f21, %f21, 0f3f317218;
    max.f32 %f22, %f17, 0f00000000;
    add.f32 %f22, %f22, %f21;

    // decay = exp(ssm_a * softplus)
    mul.f32 %f23, %f15, %f22;
    mul.f32 %f23, %f23, 0f3fb8aa3b;
    ex2.approx.f32 %f24, %f23;

    // beta = sigmoid(beta_raw)
    neg.f32 %f25, %f1;
    mul.f32 %f25, %f25, 0f3fb8aa3b;
    ex2.approx.f32 %f26, %f25;
    add.f32 %f26, %f26, 0f3f800000;
    div.rn.f32 %f27, 0f3f800000, %f26;

    mul.wide.u32 %rd16, %r4, %r0;
    cvt.u64.u32 %rd17, %r3;
    add.u64 %rd16, %rd16, %rd17;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd17, %rd5, %rd16; st.global.f32 [%rd17], %f24;
    add.u64 %rd17, %rd6, %rd16; st.global.f32 [%rd17], %f27;

ABDF16_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 7. fwht_1024_mode_quant_ptq1_f32
//    Fuses normalized Sylvester FWHT_1024 (Identity / Pre-Sign / Post-Sign +
//    optional GDN_V_PERM for k == 6144) + warp-level Q8_PTQ lane-packed tile
//    quantization in ONE shared-memory barrier.
//      p_mode bit 0 (1): PRE_SIGN   (x * signs BEFORE FWHT)
//      p_mode bit 1 (2): POST_SIGN  (out * signs AFTER FWHT)
//      p_mode bit 2 (4): GDN_V_PERM ([3, 16, 128] -> [16, 3, 128] gather, k=6144)
//    Grid: (k / 1024, batch, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry fwht_1024_mode_quant_ptq1_f32(
    .param .u64 p_x,
    .param .u64 p_signs,
    .param .u64 p_q8,
    .param .u32 p_k,
    .param .u32 p_batch,
    .param .u32 p_mode
) {
    .shared .align 16 .f32 sm_x[1024];
    .shared .align 16 .u8  sm_q[1024];
    .reg .u64 %rd<10>;
    .reg .u32 %r<40>;
    .reg .s32 %rs<4>;
    .reg .f32 %f<16>, %fw<16>;
    .reg .pred %p<12>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_signs];
    ld.param.u64 %rd2, [p_q8];
    ld.param.u32 %r0,  [p_k];
    ld.param.u32 %r1,  [p_batch];
    ld.param.u32 %r2,  [p_mode];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %tid.x;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra FMQ_EXIT;

    shr.u32 %r6, %r5, 5;        // warp 0..7
    and.b32 %r7, %r5, 31;       // lane 0..31
    shl.b32 %r8, %r3, 3;
    add.u32 %r8, %r8, %r6;      // dst_blk = chunk*8 + warp

    and.b32 %r12, %r2, 4; setp.ne.u32 %p2, %r12, 0; // GDN_V_PERM
    and.b32 %r12, %r2, 1; setp.ne.u32 %p3, %r12, 0; // PRE_SIGN
    and.b32 %r12, %r2, 2; setp.ne.u32 %p4, %r12, 0; // POST_SIGN

    mov.u32 %r9, %r8;
    @!%p2 bra FMQ_NOPERM;
    mul.lo.u32 %r10, %r8, 43; shr.u32 %r10, %r10, 7;
    mul.lo.u32 %r11, %r10, 3; sub.u32 %r11, %r8, %r11;
    shl.b32 %r11, %r11, 4; add.u32 %r9, %r11, %r10;
FMQ_NOPERM:
    shl.b32 %r10, %r7, 2;       // lane * 4
    shl.b32 %r11, %r9, 7; add.u32 %r11, %r11, %r10;
    mul.wide.u32 %rd3, %r4, %r0;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd3, %rd3, %rd7;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd0, %rd3;

    shl.b32 %r11, %r8, 7; add.u32 %r11, %r11, %r10;
    mul.wide.u32 %rd4, %r11, 4;
    add.u64 %rd4, %rd1, %rd4;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];
    @!%p3 bra FMQ_SKIP_PRE;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];
    mul.f32 %f0, %f0, %f4; mul.f32 %f1, %f1, %f5; mul.f32 %f2, %f2, %f6; mul.f32 %f3, %f3, %f7;
FMQ_SKIP_PRE:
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
    @!%p4 bra FMQ_SKIP_POST;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];
    mul.f32 %f0, %f0, %f4; mul.f32 %f1, %f1, %f5; mul.f32 %f2, %f2, %f6; mul.f32 %f3, %f3, %f7;
FMQ_SKIP_POST:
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
    @!%p11 bra FMQ_RDONE;
    add.u32 %r25, %r7, 40; add.u32 %r26, %r25, 4; add.u32 %r27, %r25, 8; add.u32 %r28, %r25, 12;
    @!%p10 bra FMQ_RDONE;
    add.u32 %r25, %r7, 64; add.u32 %r26, %r25, 8; add.u32 %r27, %r25, 16; add.u32 %r28, %r25, 24;
    @!%p9 bra FMQ_RDONE;
    mov.u32 %r25, %r7; add.u32 %r26, %r7, 16; add.u32 %r27, %r7, 32; add.u32 %r28, %r7, 48;
FMQ_RDONE:
    add.u32 %r25, %r25, %r19; add.u32 %r26, %r26, %r19;
    add.u32 %r27, %r27, %r19; add.u32 %r28, %r28, %r19;
    ld.shared.u8 %r34, [%r25];
    ld.shared.u8 %r35, [%r26]; shl.b32 %r35, %r35, 8;  or.b32 %r34, %r34, %r35;
    ld.shared.u8 %r36, [%r27]; shl.b32 %r36, %r36, 16; or.b32 %r34, %r34, %r36;
    ld.shared.u8 %r37, [%r28]; shl.b32 %r37, %r37, 24; or.b32 %r34, %r34, %r37;

    shfl.sync.bfly.b32 %r35, %r34, 4, 31, 0xffffffff;
    add.u32 %r29, %r1, 7; shr.u32 %r29, %r29, 3;
    shr.u32 %r30, %r4, 3; and.b32 %r31, %r4, 7;
    mul.wide.u32 %rd5, %r8, %r29;
    cvt.u64.u32 %rd7, %r30;
    add.u64 %rd5, %rd5, %rd7;
    mul.lo.u64 %rd5, %rd5, 1152;
    add.u64 %rd5, %rd2, %rd5;
    setp.eq.u32 %p0, %r7, 0;
    mul.wide.u32 %rd6, %r31, 4; add.u64 %rd6, %rd5, %rd6;
    @%p0 st.global.f32 [%rd6 + 1024], %f7;
    and.b32 %r33, %r7, 4; setp.eq.u32 %p0, %r33, 0; @!%p0 bra FMQ_EXIT;
    shr.u32 %r36, %r7, 3; shl.b32 %r36, %r36, 8;
    and.b32 %r37, %r7, 3; shl.b32 %r33, %r31, 2; add.u32 %r37, %r37, %r33; shl.b32 %r37, %r37, 3;
    add.u32 %r36, %r36, %r37;
    cvt.u64.u32 %rd6, %r36; add.u64 %rd6, %rd5, %rd6;
    st.global.v2.u32 [%rd6], {%r34, %r35};
FMQ_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 8. fwht_1024_mode_swiglu_quant_ptq1_f32
//    Fuses SwiGLU (silu(gate) * up) + normalized Sylvester FWHT_1024
//    (Identity / Pre-Sign / Post-Sign) + Q8_PTQ lane-packed tile quantization.
//      p_mode bit 0 (1): PRE_SIGN   (swiglu * signs BEFORE FWHT)
//      p_mode bit 1 (2): POST_SIGN  (out * signs AFTER FWHT)
//    Grid: (k / 1024, batch, 1), Block: (256, 1, 1)
// -----------------------------------------------------------------------------
.visible .entry fwht_1024_mode_swiglu_quant_ptq1_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_signs,
    .param .u64 p_q8,
    .param .u32 p_k,
    .param .u32 p_batch,
    .param .u32 p_mode
) {
    .shared .align 16 .f32 sm_x[1024];
    .shared .align 16 .u8  sm_q[1024];
    .reg .u64 %rd<12>;
    .reg .u32 %r<40>;
    .reg .s32 %rs<4>;
    .reg .f32 %f<16>, %fw<16>;
    .reg .pred %p<12>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_signs];
    ld.param.u64 %rd3, [p_q8];
    ld.param.u32 %r0,  [p_k];
    ld.param.u32 %r1,  [p_batch];
    ld.param.u32 %r2,  [p_mode];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %tid.x;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra FMSQ_EXIT;

    shr.u32 %r6, %r5, 5;
    and.b32 %r7, %r5, 31;
    shl.b32 %r8, %r3, 3;
    add.u32 %r8, %r8, %r6;

    and.b32 %r12, %r2, 1; setp.ne.u32 %p3, %r12, 0; // PRE_SIGN
    and.b32 %r12, %r2, 2; setp.ne.u32 %p4, %r12, 0; // POST_SIGN

    shl.b32 %r10, %r7, 2;
    shl.b32 %r11, %r8, 7; add.u32 %r11, %r11, %r10;
    mul.wide.u32 %rd4, %r4, %r0;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd4, %rd4, %rd7;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4;   // &gate[b, elem]
    add.u64 %rd6, %rd1, %rd4;   // &up[b, elem]

    mul.wide.u32 %rd8, %r11, 4;
    add.u64 %rd8, %rd2, %rd8;   // &signs[elem]

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd5];
    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd6];

    neg.f32 %f12, %f0; mul.f32 %f12, %f12, 0f3fb8aa3b; ex2.approx.f32 %f12, %f12; add.f32 %f12, %f12, 0f3f800000; div.rn.f32 %f12, %f0, %f12; mul.f32 %f0, %f12, %f8;
    neg.f32 %f12, %f1; mul.f32 %f12, %f12, 0f3fb8aa3b; ex2.approx.f32 %f12, %f12; add.f32 %f12, %f12, 0f3f800000; div.rn.f32 %f12, %f1, %f12; mul.f32 %f1, %f12, %f9;
    neg.f32 %f12, %f2; mul.f32 %f12, %f12, 0f3fb8aa3b; ex2.approx.f32 %f12, %f12; add.f32 %f12, %f12, 0f3f800000; div.rn.f32 %f12, %f2, %f12; mul.f32 %f2, %f12, %f10;
    neg.f32 %f12, %f3; mul.f32 %f12, %f12, 0f3fb8aa3b; ex2.approx.f32 %f12, %f12; add.f32 %f12, %f12, 0f3f800000; div.rn.f32 %f12, %f3, %f12; mul.f32 %f3, %f12, %f11;

    @!%p3 bra FMSQ_SKIP_PRE;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd8];
    mul.f32 %f0, %f0, %f4; mul.f32 %f1, %f1, %f5; mul.f32 %f2, %f2, %f6; mul.f32 %f3, %f3, %f7;
FMSQ_SKIP_PRE:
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
    @!%p4 bra FMSQ_SKIP_POST;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd8];
    mul.f32 %f0, %f0, %f4; mul.f32 %f1, %f1, %f5; mul.f32 %f2, %f2, %f6; mul.f32 %f3, %f3, %f7;
FMSQ_SKIP_POST:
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
    @!%p11 bra FMSQ_RDONE;
    add.u32 %r25, %r7, 40; add.u32 %r26, %r25, 4; add.u32 %r27, %r25, 8; add.u32 %r28, %r25, 12;
    @!%p10 bra FMSQ_RDONE;
    add.u32 %r25, %r7, 64; add.u32 %r26, %r25, 8; add.u32 %r27, %r25, 16; add.u32 %r28, %r25, 24;
    @!%p9 bra FMSQ_RDONE;
    mov.u32 %r25, %r7; add.u32 %r26, %r7, 16; add.u32 %r27, %r7, 32; add.u32 %r28, %r7, 48;
FMSQ_RDONE:
    add.u32 %r25, %r25, %r19; add.u32 %r26, %r26, %r19;
    add.u32 %r27, %r27, %r19; add.u32 %r28, %r28, %r19;
    ld.shared.u8 %r34, [%r25];
    ld.shared.u8 %r35, [%r26]; shl.b32 %r35, %r35, 8;  or.b32 %r34, %r34, %r35;
    ld.shared.u8 %r36, [%r27]; shl.b32 %r36, %r36, 16; or.b32 %r34, %r34, %r36;
    ld.shared.u8 %r37, [%r28]; shl.b32 %r37, %r37, 24; or.b32 %r34, %r34, %r37;

    shfl.sync.bfly.b32 %r35, %r34, 4, 31, 0xffffffff;
    add.u32 %r29, %r1, 7; shr.u32 %r29, %r29, 3;
    shr.u32 %r30, %r4, 3; and.b32 %r31, %r4, 7;
    mul.wide.u32 %rd9, %r8, %r29;
    cvt.u64.u32 %rd7, %r30;
    add.u64 %rd9, %rd9, %rd7;
    mul.lo.u64 %rd9, %rd9, 1152;
    add.u64 %rd9, %rd3, %rd9;
    setp.eq.u32 %p0, %r7, 0;
    mul.wide.u32 %rd10, %r31, 4; add.u64 %rd10, %rd9, %rd10;
    @%p0 st.global.f32 [%rd10 + 1024], %f7;
    and.b32 %r33, %r7, 4; setp.eq.u32 %p0, %r33, 0; @!%p0 bra FMSQ_EXIT;
    shr.u32 %r36, %r7, 3; shl.b32 %r36, %r36, 8;
    and.b32 %r37, %r7, 3; shl.b32 %r33, %r31, 2; add.u32 %r37, %r37, %r33; shl.b32 %r37, %r37, 3;
    add.u32 %r36, %r36, %r37;
    cvt.u64.u32 %rd10, %r36; add.u64 %rd10, %rd9, %rd10;
    st.global.v2.u32 [%rd10], {%r34, %r35};
FMSQ_EXIT:
    ret;
}
";
