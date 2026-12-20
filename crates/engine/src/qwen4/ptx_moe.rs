//! Direct CUDA PTX 7.8 (`sm_80`) indexed 8-expert Sparse MoE GEMV kernels for
//! **`Qwen4-35B-A3B`** and **`Thulite 35B-A3B`**.
//!
//! Every kernel takes `(w_exps, x, topk_ids, out, lut_a, lut_b, rows, cols,
//! expert_stride_bytes, is_down)` and launches with `grid = (rows, top_k, 1)`,
//! `block = (32, 1, 1)` (one warp per `(row, expert_slot)`), eliminating host
//! round-trips across all 256 routed experts in a single launch.
//!
//! Supported formats: `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `TQ1_0`,
//! `Q4_K`, `Q6_K`, `Q8_0`, `BF16`, `F32`.
//!
//! Zero C++, zero `nvcc`, pure safe Rust.
#![forbid(unsafe_code)]

use core::ffi::CStr;

/// NUL-terminated PTX source for [`crate::qwen4::cuda::QWEN4_MOE_PTX`].
pub const TEXT: &CStr = cr"//
// Qwen4-35B-A3B indexed Sparse MoE GEMV kernels (PTX ISA 7.8, sm_80+).
//
.version 7.8
.target sm_80
.address_size 64

// 1) q4_moe_iq2xs_gemv_f32: 74 B / 256 weights.
//    lut_a = IQ2XS_GRID[512] (u64), lut_b = KSIGNS_IQ2XS[128] (u8).
.visible .entry q4_moe_iq2xs_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u64 p_luta,
	.param .u64 p_lutb,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .u32 p_estride,
	.param .u32 p_isdown
)
{
	.reg .pred 	%p<5>;
	.reg .b16 	%h<2>;
	.reg .b32 	%r<26>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<24>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_x];
	ld.param.u64 	%rd3, [p_ids];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u64 	%rd5, [p_luta];
	ld.param.u64 	%rd6, [p_lutb];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.u32 	%r0, [p_estride];
	cvt.u64.u32 	%rd7, %r0;
	ld.param.u32 	%r3, [p_isdown];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;

	mov.u32 	%r4, %ctaid.x; // row
	mov.u32 	%r5, %ctaid.y; // slot
	mov.u32 	%r6, %tid.x;   // lane 0..31
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	I2XS_EXIT;

	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd8, %rd3, %rd8;
	ld.global.u32 	%r7, [%rd8]; // eid
	cvt.u64.u32 	%rd9, %r7;
	mul.lo.u64 	%rd9, %rd9, %rd7;
	add.s64 	%rd1, %rd1, %rd9;

	shr.u32 	%r8, %r2, 8; // nb = cols / 256
	mul.wide.u32 	%rd10, %r8, 74;
	cvt.u64.u32 	%rd11, %r4;
	mul.lo.u64 	%rd10, %rd10, %rd11;
	add.s64 	%rd1, %rd1, %rd10; // w_row

	setp.ne.u32 	%p2, %r3, 0;
	@!%p2 bra 	I2XS_XOK;
	mul.wide.u32 	%rd12, %r5, %r2;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd2, %rd2, %rd12;
I2XS_XOK:
	shr.u32 	%r9, %r6, 2;   // ib32 = lane / 4
	and.b32 	%r10, %r6, 3;  // l = lane & 3
	shr.u32 	%r11, %r10, 1; // half = l / 2 (0 or 1)
	shl.b32 	%r12, %r6, 1;
	add.u32 	%r12, %r12, 2; // qs byte offset = 2 + 2*lane
	add.u32 	%r13, %r9, 66; // scales byte offset = 66 + ib32
	shl.b32 	%r14, %r6, 3;  // elem offset within 256 = lane * 8

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r15, 0; // blk
I2XS_BLK:
	setp.ge.u32 	%p3, %r15, %r8;
	@%p3 bra 	I2XS_RED;

	mul.wide.u32 	%rd13, %r15, 74;
	add.s64 	%rd14, %rd1, %rd13; // blk_ptr

	ld.global.u8 	%r16, [%rd14 + 0];
	ld.global.u8 	%r17, [%rd14 + 1];
	shl.b32 	%r17, %r17, 8;
	or.b32 	%r16, %r16, %r17;
	cvt.u16.u32 	%h1, %r16;
	cvt.f32.f16 	%f2, %h1; // d

	cvt.u64.u32 	%rd15, %r13;
	add.s64 	%rd15, %rd14, %rd15;
	ld.global.u8 	%r18, [%rd15]; // sc byte
	setp.ne.u32 	%p4, %r11, 0;
	shr.u32 	%r19, %r18, 4;
	and.b32 	%r18, %r18, 15;
	selp.u32 	%r18, %r19, %r18, %p4;
	cvt.rn.f32.u32 	%f3, %r18;
	add.f32 	%f3, %f3, 0f3F000000; // 0.5 + sc
	mul.f32 	%f3, %f3, 0f3E800000; // * 0.25
	mul.f32 	%f3, %f2, %f3;        // dl

	cvt.u64.u32 	%rd16, %r12;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r20, [%rd16 + 0];
	ld.global.u8 	%r21, [%rd16 + 1];
	shl.b32 	%r21, %r21, 8;
	or.b32 	%r20, %r20, %r21; // q16

	and.b32 	%r21, %r20, 511;
	shr.u32 	%r22, %r20, 9;
	mul.wide.u32 	%rd17, %r21, 8;
	add.s64 	%rd17, %rd5, %rd17;
	ld.global.u64 	%rd18, [%rd17]; // grid u64
	cvt.u64.u32 	%rd19, %r22;
	add.s64 	%rd19, %rd6, %rd19;
	ld.global.u8 	%r23, [%rd19]; // signs u8

	shl.b32 	%r24, %r15, 8;
	add.u32 	%r24, %r24, %r14;
	mul.wide.u32 	%rd20, %r24, 4;
	add.s64 	%rd20, %rd2, %rd20; // x_ptr[blk*256 + lane*8]

	mov.f32 	%f4, 0f00000000;
	mov.u32 	%r25, 0;
I2XS_J:
	setp.ge.u32 	%p4, %r25, 8;
	@%p4 bra 	I2XS_JDONE;
	cvt.u32.u64 	%r16, %rd18;
	and.b32 	%r16, %r16, 255;
	cvt.rn.f32.u32 	%f5, %r16;
	shr.u64 	%rd18, %rd18, 8;

	and.b32 	%r17, %r23, 1;
	shr.u32 	%r23, %r23, 1;
	setp.ne.u32 	%p4, %r17, 0;
	@%p4 neg.f32 	%f5, %f5;

	mul.wide.u32 	%rd21, %r25, 4;
	add.s64 	%rd22, %rd20, %rd21;
	ld.global.f32 	%f6, [%rd22];
	fma.rn.f32 	%f4, %f5, %f6, %f4;
	add.u32 	%r25, %r25, 1;
	bra 	I2XS_J;
I2XS_JDONE:
	fma.rn.f32 	%f1, %f3, %f4, %f1;
	add.u32 	%r15, %r15, 1;
	bra 	I2XS_BLK;

I2XS_RED:
	shfl.sync.bfly.b32 	%f7, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f7;

	setp.ne.u32 	%p3, %r6, 0;
	@%p3 bra 	I2XS_EXIT;
	mad.lo.u32 	%r24, %r5, %r1, %r4;
	mul.wide.u32 	%rd23, %r24, 4;
	add.s64 	%rd23, %rd4, %rd23;
	st.global.f32 	[%rd23], %f1;
I2XS_EXIT:
	ret;
}

// 2) q4_moe_iq2s_gemv_f32: 82 B / 256 weights.
//    lut_a = IQ2S_GRID[1024] (u64), lut_b unused.
.visible .entry q4_moe_iq2s_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u64 p_luta,
	.param .u64 p_lutb,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .u32 p_estride,
	.param .u32 p_isdown
)
{
	.reg .pred 	%p<5>;
	.reg .b16 	%h<2>;
	.reg .b32 	%r<26>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<24>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_x];
	ld.param.u64 	%rd3, [p_ids];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u64 	%rd5, [p_luta];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.u32 	%r0, [p_estride];
	cvt.u64.u32 	%rd7, %r0;
	ld.param.u32 	%r3, [p_isdown];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ctaid.y;
	mov.u32 	%r6, %tid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	I2S_EXIT;

	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd8, %rd3, %rd8;
	ld.global.u32 	%r7, [%rd8];
	cvt.u64.u32 	%rd9, %r7;
	mul.lo.u64 	%rd9, %rd9, %rd7;
	add.s64 	%rd1, %rd1, %rd9;

	shr.u32 	%r8, %r2, 8;
	mul.wide.u32 	%rd10, %r8, 82;
	cvt.u64.u32 	%rd11, %r4;
	mul.lo.u64 	%rd10, %rd10, %rd11;
	add.s64 	%rd1, %rd1, %rd10;

	setp.ne.u32 	%p2, %r3, 0;
	@!%p2 bra 	I2S_XOK;
	mul.wide.u32 	%rd12, %r5, %r2;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd2, %rd2, %rd12;
I2S_XOK:
	shr.u32 	%r9, %r6, 2;   // ib32
	and.b32 	%r10, %r6, 3;  // l
	shr.u32 	%r11, %r10, 1; // half = l / 2
	shl.b32 	%r12, %r10, 1; // 2*l
	sub.u32 	%r12, 8, %r12; // shift = 8 - 2*l
	shl.b32 	%r14, %r6, 3;  // lane * 8

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r15, 0;
I2S_BLK:
	setp.ge.u32 	%p3, %r15, %r8;
	@%p3 bra 	I2S_RED;

	mul.wide.u32 	%rd13, %r15, 82;
	add.s64 	%rd14, %rd1, %rd13;

	ld.global.u8 	%r16, [%rd14 + 0];
	ld.global.u8 	%r17, [%rd14 + 1];
	shl.b32 	%r17, %r17, 8;
	or.b32 	%r16, %r16, %r17;
	cvt.u16.u32 	%h1, %r16;
	cvt.f32.f16 	%f2, %h1;

	// scales at offset 74 + ib32
	add.u32 	%r13, %r9, 74;
	cvt.u64.u32 	%rd15, %r13;
	add.s64 	%rd15, %rd14, %rd15;
	ld.global.u8 	%r18, [%rd15];
	setp.ne.u32 	%p4, %r11, 0;
	shr.u32 	%r19, %r18, 4;
	and.b32 	%r18, %r18, 15;
	selp.u32 	%r18, %r19, %r18, %p4;
	cvt.rn.f32.u32 	%f3, %r18;
	add.f32 	%f3, %f3, 0f3F000000;
	mul.f32 	%f3, %f3, 0f3E800000;
	mul.f32 	%f3, %f2, %f3;

	// qs[lane] at 2 + lane; signs[lane] at 34 + lane; qh[ib32] at 66 + ib32
	add.u32 	%r13, %r6, 2;
	cvt.u64.u32 	%rd16, %r13;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r20, [%rd16]; // qs
	ld.global.u8 	%r23, [%rd16 + 32]; // signs

	add.u32 	%r13, %r9, 66;
	cvt.u64.u32 	%rd16, %r13;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r21, [%rd16]; // qh
	shl.b32 	%r21, %r21, %r12;
	and.b32 	%r21, %r21, 0x300;
	or.b32 	%r21, %r20, %r21; // grid_idx 0..1023

	mul.wide.u32 	%rd17, %r21, 8;
	add.s64 	%rd17, %rd5, %rd17;
	ld.global.u64 	%rd18, [%rd17];

	shl.b32 	%r24, %r15, 8;
	add.u32 	%r24, %r24, %r14;
	mul.wide.u32 	%rd20, %r24, 4;
	add.s64 	%rd20, %rd2, %rd20;

	mov.f32 	%f4, 0f00000000;
	mov.u32 	%r25, 0;
I2S_J:
	setp.ge.u32 	%p4, %r25, 8;
	@%p4 bra 	I2S_JDONE;
	cvt.u32.u64 	%r16, %rd18;
	and.b32 	%r16, %r16, 255;
	cvt.rn.f32.u32 	%f5, %r16;
	shr.u64 	%rd18, %rd18, 8;
	and.b32 	%r17, %r23, 1;
	shr.u32 	%r23, %r23, 1;
	setp.ne.u32 	%p4, %r17, 0;
	@%p4 neg.f32 	%f5, %f5;
	mul.wide.u32 	%rd21, %r25, 4;
	add.s64 	%rd22, %rd20, %rd21;
	ld.global.f32 	%f6, [%rd22];
	fma.rn.f32 	%f4, %f5, %f6, %f4;
	add.u32 	%r25, %r25, 1;
	bra 	I2S_J;
I2S_JDONE:
	fma.rn.f32 	%f1, %f3, %f4, %f1;
	add.u32 	%r15, %r15, 1;
	bra 	I2S_BLK;

I2S_RED:
	shfl.sync.bfly.b32 	%f7, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f7;

	setp.ne.u32 	%p3, %r6, 0;
	@%p3 bra 	I2S_EXIT;
	mad.lo.u32 	%r24, %r5, %r1, %r4;
	mul.wide.u32 	%rd23, %r24, 4;
	add.s64 	%rd23, %rd4, %rd23;
	st.global.f32 	[%rd23], %f1;
I2S_EXIT:
	ret;
}

// 3) q4_moe_iq3xxs_gemv_f32: 98 B / 256 weights.
//    lut_a = IQ3XXS_GRID[256] (u32), lut_b = KSIGNS_IQ2XS[128] (u8).
.visible .entry q4_moe_iq3xxs_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u64 p_luta,
	.param .u64 p_lutb,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .u32 p_estride,
	.param .u32 p_isdown
)
{
	.reg .pred 	%p<5>;
	.reg .b16 	%h<2>;
	.reg .b32 	%r<28>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<24>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_x];
	ld.param.u64 	%rd3, [p_ids];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u64 	%rd5, [p_luta];
	ld.param.u64 	%rd6, [p_lutb];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.u32 	%r0, [p_estride];
	cvt.u64.u32 	%rd7, %r0;
	ld.param.u32 	%r3, [p_isdown];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ctaid.y;
	mov.u32 	%r6, %tid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	I3X_EXIT;

	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd8, %rd3, %rd8;
	ld.global.u32 	%r7, [%rd8];
	cvt.u64.u32 	%rd9, %r7;
	mul.lo.u64 	%rd9, %rd9, %rd7;
	add.s64 	%rd1, %rd1, %rd9;

	shr.u32 	%r8, %r2, 8;
	mul.wide.u32 	%rd10, %r8, 98;
	cvt.u64.u32 	%rd11, %r4;
	mul.lo.u64 	%rd10, %rd10, %rd11;
	add.s64 	%rd1, %rd1, %rd10;

	setp.ne.u32 	%p2, %r3, 0;
	@!%p2 bra 	I3X_XOK;
	mul.wide.u32 	%rd12, %r5, %r2;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd2, %rd2, %rd12;
I3X_XOK:
	shr.u32 	%r9, %r6, 2;   // ib32
	and.b32 	%r10, %r6, 3;  // l
	mul.lo.u32 	%r11, %r10, 7; // 7*l
	shl.b32 	%r12, %r6, 1;
	add.u32 	%r12, %r12, 2; // qs offset = 2 + 2*lane
	shl.b32 	%r13, %r9, 2;
	add.u32 	%r13, %r13, 66; // scales_and_signs offset = 66 + 4*ib32
	shl.b32 	%r14, %r6, 3;

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r15, 0;
I3X_BLK:
	setp.ge.u32 	%p3, %r15, %r8;
	@%p3 bra 	I3X_RED;

	mul.wide.u32 	%rd13, %r15, 98;
	add.s64 	%rd14, %rd1, %rd13;

	ld.global.u8 	%r16, [%rd14 + 0];
	ld.global.u8 	%r17, [%rd14 + 1];
	shl.b32 	%r17, %r17, 8;
	or.b32 	%r16, %r16, %r17;
	cvt.u16.u32 	%h1, %r16;
	cvt.f32.f16 	%f2, %h1;

	// aux32 at offset 66 + 4*ib32 (byte loads for safe 2-byte aligned blocks)
	cvt.u64.u32 	%rd15, %r13;
	add.s64 	%rd15, %rd14, %rd15;
	ld.global.u8 	%r18, [%rd15 + 0];
	ld.global.u8 	%r19, [%rd15 + 1];
	ld.global.u8 	%r20, [%rd15 + 2];
	ld.global.u8 	%r21, [%rd15 + 3];
	shl.b32 	%r19, %r19, 8;
	shl.b32 	%r20, %r20, 16;
	shl.b32 	%r21, %r21, 24;
	or.b32 	%r18, %r18, %r19;
	or.b32 	%r18, %r18, %r20;
	or.b32 	%r18, %r18, %r21; // aux32

	shr.u32 	%r19, %r18, 28;
	cvt.rn.f32.u32 	%f3, %r19;
	add.f32 	%f3, %f3, 0f3F000000;
	mul.f32 	%f3, %f3, 0f3F000000; // * 0.5
	mul.f32 	%f3, %f2, %f3;        // db

	shr.u32 	%r20, %r18, %r11;
	and.b32 	%r20, %r20, 127;
	cvt.u64.u32 	%rd16, %r20;
	add.s64 	%rd16, %rd6, %rd16;
	ld.global.u8 	%r23, [%rd16]; // signs

	cvt.u64.u32 	%rd16, %r12;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r21, [%rd16 + 0];
	ld.global.u8 	%r22, [%rd16 + 1];
	mul.wide.u32 	%rd17, %r21, 4;
	add.s64 	%rd17, %rd5, %rd17;
	ld.global.u32 	%r26, [%rd17]; // grid1 u32
	mul.wide.u32 	%rd17, %r22, 4;
	add.s64 	%rd17, %rd5, %rd17;
	ld.global.u32 	%r27, [%rd17]; // grid2 u32

	shl.b32 	%r24, %r15, 8;
	add.u32 	%r24, %r24, %r14;
	mul.wide.u32 	%rd20, %r24, 4;
	add.s64 	%rd20, %rd2, %rd20;

	mov.f32 	%f4, 0f00000000;
	mov.u32 	%r25, 0;
I3X_J:
	setp.ge.u32 	%p4, %r25, 4;
	@%p4 bra 	I3X_JDONE;
	and.b32 	%r16, %r26, 255;
	cvt.rn.f32.u32 	%f5, %r16;
	shr.u32 	%r26, %r26, 8;
	shr.u32 	%r17, %r23, %r25;
	and.b32 	%r17, %r17, 1;
	setp.ne.u32 	%p4, %r17, 0;
	@%p4 neg.f32 	%f5, %f5;
	mul.wide.u32 	%rd21, %r25, 4;
	add.s64 	%rd22, %rd20, %rd21;
	ld.global.f32 	%f6, [%rd22];
	fma.rn.f32 	%f4, %f5, %f6, %f4;

	and.b32 	%r16, %r27, 255;
	cvt.rn.f32.u32 	%f5, %r16;
	shr.u32 	%r27, %r27, 8;
	add.u32 	%r18, %r25, 4;
	shr.u32 	%r17, %r23, %r18;
	and.b32 	%r17, %r17, 1;
	setp.ne.u32 	%p4, %r17, 0;
	@%p4 neg.f32 	%f5, %f5;
	ld.global.f32 	%f6, [%rd22 + 16];
	fma.rn.f32 	%f4, %f5, %f6, %f4;

	add.u32 	%r25, %r25, 1;
	bra 	I3X_J;
I3X_JDONE:
	fma.rn.f32 	%f1, %f3, %f4, %f1;
	add.u32 	%r15, %r15, 1;
	bra 	I3X_BLK;

I3X_RED:
	shfl.sync.bfly.b32 	%f7, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f7;

	setp.ne.u32 	%p3, %r6, 0;
	@%p3 bra 	I3X_EXIT;
	mad.lo.u32 	%r24, %r5, %r1, %r4;
	mul.wide.u32 	%rd23, %r24, 4;
	add.s64 	%rd23, %rd4, %rd23;
	st.global.f32 	[%rd23], %f1;
I3X_EXIT:
	ret;
}

// 4) q4_moe_iq3s_gemv_f32: 110 B / 256 weights.
//    lut_a = IQ3S_GRID[512] (u32), lut_b unused.
.visible .entry q4_moe_iq3s_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u64 p_luta,
	.param .u64 p_lutb,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .u32 p_estride,
	.param .u32 p_isdown
)
{
	.reg .pred 	%p<5>;
	.reg .b16 	%h<2>;
	.reg .b32 	%r<28>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<24>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_x];
	ld.param.u64 	%rd3, [p_ids];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u64 	%rd5, [p_luta];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.u32 	%r0, [p_estride];
	cvt.u64.u32 	%rd7, %r0;
	ld.param.u32 	%r3, [p_isdown];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ctaid.y;
	mov.u32 	%r6, %tid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	I3S_EXIT;

	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd8, %rd3, %rd8;
	ld.global.u32 	%r7, [%rd8];
	cvt.u64.u32 	%rd9, %r7;
	mul.lo.u64 	%rd9, %rd9, %rd7;
	add.s64 	%rd1, %rd1, %rd9;

	shr.u32 	%r8, %r2, 8;
	mul.wide.u32 	%rd10, %r8, 110;
	cvt.u64.u32 	%rd11, %r4;
	mul.lo.u64 	%rd10, %rd10, %rd11;
	add.s64 	%rd1, %rd1, %rd10;

	setp.ne.u32 	%p2, %r3, 0;
	@!%p2 bra 	I3S_XOK;
	mul.wide.u32 	%rd12, %r5, %r2;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd2, %rd2, %rd12;
I3S_XOK:
	shr.u32 	%r9, %r6, 2;   // ib32 = 0..7
	and.b32 	%r10, %r6, 3;  // l = 0..3
	shl.b32 	%r11, %r10, 1; // 2*l
	sub.u32 	%r12, 8, %r11; // 8 - 2*l
	sub.u32 	%r13, 7, %r11; // 7 - 2*l
	shl.b32 	%r14, %r6, 3;

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r15, 0;
I3S_BLK:
	setp.ge.u32 	%p3, %r15, %r8;
	@%p3 bra 	I3S_RED;

	mul.wide.u32 	%rd13, %r15, 110;
	add.s64 	%rd14, %rd1, %rd13;

	ld.global.u8 	%r16, [%rd14 + 0];
	ld.global.u8 	%r17, [%rd14 + 1];
	shl.b32 	%r17, %r17, 8;
	or.b32 	%r16, %r16, %r17;
	cvt.u16.u32 	%h1, %r16;
	cvt.f32.f16 	%f2, %h1;

	// scales at 106 + ib32/2; nibble = (ib32 & 1) ? hi : lo
	shr.u32 	%r18, %r9, 1;
	add.u32 	%r18, %r18, 106;
	cvt.u64.u32 	%rd15, %r18;
	add.s64 	%rd15, %rd14, %rd15;
	ld.global.u8 	%r18, [%rd15];
	and.b32 	%r19, %r9, 1;
	setp.ne.u32 	%p4, %r19, 0;
	shr.u32 	%r19, %r18, 4;
	and.b32 	%r18, %r18, 15;
	selp.u32 	%r18, %r19, %r18, %p4;
	shl.b32 	%r18, %r18, 1;
	add.u32 	%r18, %r18, 1;
	cvt.rn.f32.u32 	%f3, %r18;
	mul.f32 	%f3, %f2, %f3; // db

	// qs at 2 + 2*lane, qh at 66 + ib32, signs at 74 + lane
	shl.b32 	%r18, %r6, 1;
	add.u32 	%r18, %r18, 2;
	cvt.u64.u32 	%rd16, %r18;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r20, [%rd16 + 0];
	ld.global.u8 	%r21, [%rd16 + 1];

	add.u32 	%r18, %r9, 66;
	cvt.u64.u32 	%rd16, %r18;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r22, [%rd16]; // qh

	add.u32 	%r18, %r6, 74;
	cvt.u64.u32 	%rd16, %r18;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r23, [%rd16]; // signs

	shl.b32 	%r16, %r22, %r12;
	and.b32 	%r16, %r16, 256;
	or.b32 	%r20, %r20, %r16;
	shl.b32 	%r17, %r22, %r13;
	and.b32 	%r17, %r17, 256;
	or.b32 	%r21, %r21, %r17;

	mul.wide.u32 	%rd17, %r20, 4;
	add.s64 	%rd17, %rd5, %rd17;
	ld.global.u32 	%r26, [%rd17];
	mul.wide.u32 	%rd17, %r21, 4;
	add.s64 	%rd17, %rd5, %rd17;
	ld.global.u32 	%r27, [%rd17];

	shl.b32 	%r24, %r15, 8;
	add.u32 	%r24, %r24, %r14;
	mul.wide.u32 	%rd20, %r24, 4;
	add.s64 	%rd20, %rd2, %rd20;

	mov.f32 	%f4, 0f00000000;
	mov.u32 	%r25, 0;
I3S_J:
	setp.ge.u32 	%p4, %r25, 4;
	@%p4 bra 	I3S_JDONE;
	and.b32 	%r16, %r26, 255;
	cvt.rn.f32.u32 	%f5, %r16;
	shr.u32 	%r26, %r26, 8;
	shr.u32 	%r17, %r23, %r25;
	and.b32 	%r17, %r17, 1;
	setp.ne.u32 	%p4, %r17, 0;
	@%p4 neg.f32 	%f5, %f5;
	mul.wide.u32 	%rd21, %r25, 4;
	add.s64 	%rd22, %rd20, %rd21;
	ld.global.f32 	%f6, [%rd22];
	fma.rn.f32 	%f4, %f5, %f6, %f4;

	and.b32 	%r16, %r27, 255;
	cvt.rn.f32.u32 	%f5, %r16;
	shr.u32 	%r27, %r27, 8;
	add.u32 	%r18, %r25, 4;
	shr.u32 	%r17, %r23, %r18;
	and.b32 	%r17, %r17, 1;
	setp.ne.u32 	%p4, %r17, 0;
	@%p4 neg.f32 	%f5, %f5;
	ld.global.f32 	%f6, [%rd22 + 16];
	fma.rn.f32 	%f4, %f5, %f6, %f4;

	add.u32 	%r25, %r25, 1;
	bra 	I3S_J;
I3S_JDONE:
	fma.rn.f32 	%f1, %f3, %f4, %f1;
	add.u32 	%r15, %r15, 1;
	bra 	I3S_BLK;

I3S_RED:
	shfl.sync.bfly.b32 	%f7, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f7;
	shfl.sync.bfly.b32 	%f7, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f7;

	setp.ne.u32 	%p3, %r6, 0;
	@%p3 bra 	I3S_EXIT;
	mad.lo.u32 	%r24, %r5, %r1, %r4;
	mul.wide.u32 	%rd23, %r24, 4;
	add.s64 	%rd23, %rd4, %rd23;
	st.global.f32 	[%rd23], %f1;
I3S_EXIT:
	ret;
}

// 5) q4_moe_iq4xs_gemv_f32: 136 B / 256 weights.
//    lut_a = KVALUES_IQ4NL[16] (i8), lut_b unused.
.visible .entry q4_moe_iq4xs_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u64 p_luta,
	.param .u64 p_lutb,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .u32 p_estride,
	.param .u32 p_isdown
)
{
	.reg .pred 	%p<5>;
	.reg .b16 	%h<2>;
	.reg .b32 	%r<26>;
	.reg .s32 	%rs<4>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<22>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_x];
	ld.param.u64 	%rd3, [p_ids];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u64 	%rd5, [p_luta];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.u32 	%r0, [p_estride];
	cvt.u64.u32 	%rd7, %r0;
	ld.param.u32 	%r3, [p_isdown];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ctaid.y;
	mov.u32 	%r6, %tid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	I4XS_EXIT;

	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd8, %rd3, %rd8;
	ld.global.u32 	%r7, [%rd8];
	cvt.u64.u32 	%rd9, %r7;
	mul.lo.u64 	%rd9, %rd9, %rd7;
	add.s64 	%rd1, %rd1, %rd9;

	shr.u32 	%r8, %r2, 8;
	mul.wide.u32 	%rd10, %r8, 136;
	cvt.u64.u32 	%rd11, %r4;
	mul.lo.u64 	%rd10, %rd10, %rd11;
	add.s64 	%rd1, %rd1, %rd10;

	setp.ne.u32 	%p2, %r3, 0;
	@!%p2 bra 	I4XS_XOK;
	mul.wide.u32 	%rd12, %r5, %r2;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd2, %rd2, %rd12;
I4XS_XOK:
	shr.u32 	%r9, %r6, 2;   // ib = 0..7
	and.b32 	%r10, %r6, 3;  // sub = 0..3 (4 bytes of qs)
	shl.b32 	%r11, %r10, 2; // sub*4
	shl.b32 	%r12, %r9, 4;
	add.u32 	%r12, %r12, %r11;
	add.u32 	%r12, %r12, 8; // qs byte offset = 8 + ib*16 + sub*4
	shl.b32 	%r14, %r9, 5;
	add.u32 	%r14, %r14, %r11; // elem base = ib*32 + sub*4

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r15, 0;
I4XS_BLK:
	setp.ge.u32 	%p3, %r15, %r8;
	@%p3 bra 	I4XS_RED;

	mul.wide.u32 	%rd13, %r15, 136;
	add.s64 	%rd14, %rd1, %rd13;

	ld.global.u8 	%r16, [%rd14 + 0];
	ld.global.u8 	%r17, [%rd14 + 1];
	shl.b32 	%r17, %r17, 8;
	or.b32 	%r16, %r16, %r17;
	cvt.u16.u32 	%h1, %r16;
	cvt.f32.f16 	%f2, %h1;

	ld.global.u8 	%r16, [%rd14 + 2];
	ld.global.u8 	%r17, [%rd14 + 3];
	shl.b32 	%r17, %r17, 8;
	or.b32 	%r16, %r16, %r17; // scales_h

	shr.u32 	%r18, %r9, 1;
	add.u32 	%r18, %r18, 4;
	cvt.u64.u32 	%rd15, %r18;
	add.s64 	%rd15, %rd14, %rd15;
	ld.global.u8 	%r18, [%rd15];
	and.b32 	%r19, %r9, 1;
	shl.b32 	%r19, %r19, 2;
	shr.u32 	%r18, %r18, %r19;
	and.b32 	%r18, %r18, 15; // lo

	shl.b32 	%r19, %r9, 1;
	shr.u32 	%r16, %r16, %r19;
	and.b32 	%r16, %r16, 3;
	shl.b32 	%r16, %r16, 4;
	or.b32 	%r18, %r18, %r16;
	sub.s32 	%rs1, %r18, 32;
	cvt.rn.f32.s32 	%f3, %rs1;
	mul.f32 	%f3, %f2, %f3; // dl

	cvt.u64.u32 	%rd16, %r12;
	add.s64 	%rd16, %rd14, %rd16;
	shl.b32 	%r24, %r15, 8;
	add.u32 	%r24, %r24, %r14;
	mul.wide.u32 	%rd17, %r24, 4;
	add.s64 	%rd17, %rd2, %rd17;

	mov.f32 	%f4, 0f00000000;
	mov.u32 	%r25, 0;
I4XS_J:
	setp.ge.u32 	%p4, %r25, 4;
	@%p4 bra 	I4XS_JDONE;
	cvt.u64.u32 	%rd18, %r25;
	add.s64 	%rd19, %rd16, %rd18;
	ld.global.u8 	%r20, [%rd19];
	and.b32 	%r21, %r20, 15;
	shr.u32 	%r22, %r20, 4;

	cvt.u64.u32 	%rd20, %r21;
	add.s64 	%rd20, %rd5, %rd20;
	ld.global.s8 	%rs2, [%rd20];
	cvt.rn.f32.s32 	%f5, %rs2;

	cvt.u64.u32 	%rd20, %r22;
	add.s64 	%rd20, %rd5, %rd20;
	ld.global.s8 	%rs3, [%rd20];
	cvt.rn.f32.s32 	%f6, %rs3;

	mul.wide.u32 	%rd20, %r25, 4;
	add.s64 	%rd21, %rd17, %rd20;
	ld.global.f32 	%f7, [%rd21 + 0];
	ld.global.f32 	%f8, [%rd21 + 64]; // +16 floats
	fma.rn.f32 	%f4, %f5, %f7, %f4;
	fma.rn.f32 	%f4, %f6, %f8, %f4;
	add.u32 	%r25, %r25, 1;
	bra 	I4XS_J;
I4XS_JDONE:
	fma.rn.f32 	%f1, %f3, %f4, %f1;
	add.u32 	%r15, %r15, 1;
	bra 	I4XS_BLK;

I4XS_RED:
	shfl.sync.bfly.b32 	%f9, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f9;
	shfl.sync.bfly.b32 	%f9, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f9;
	shfl.sync.bfly.b32 	%f9, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f9;
	shfl.sync.bfly.b32 	%f9, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f9;
	shfl.sync.bfly.b32 	%f9, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f9;

	setp.ne.u32 	%p3, %r6, 0;
	@%p3 bra 	I4XS_EXIT;
	mad.lo.u32 	%r24, %r5, %r1, %r4;
	mul.wide.u32 	%rd21, %r24, 4;
	add.s64 	%rd21, %rd4, %rd21;
	st.global.f32 	[%rd21], %f1;
I4XS_EXIT:
	ret;
}

// 6) q4_moe_tq1_gemv_f32: 54 B / 256 weights (Thulite 35B-A3B Ternary MoE!).
//    lut_a/lut_b unused.
.visible .entry q4_moe_tq1_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u64 p_luta,
	.param .u64 p_lutb,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .u32 p_estride,
	.param .u32 p_isdown
)
{
	.reg .pred 	%p<6>;
	.reg .b16 	%h<2>;
	.reg .b32 	%r<22>;
	.reg .s32 	%rs<4>;
	.reg .f32 	%f<10>;
	.reg .b64 	%rd<18>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_x];
	ld.param.u64 	%rd3, [p_ids];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.u32 	%r0, [p_estride];
	cvt.u64.u32 	%rd7, %r0;
	ld.param.u32 	%r3, [p_isdown];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ctaid.y;
	mov.u32 	%r6, %tid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	TQ1M_EXIT;

	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd8, %rd3, %rd8;
	ld.global.u32 	%r7, [%rd8];
	cvt.u64.u32 	%rd9, %r7;
	mul.lo.u64 	%rd9, %rd9, %rd7;
	add.s64 	%rd1, %rd1, %rd9;

	shr.u32 	%r8, %r2, 8;
	mul.wide.u32 	%rd10, %r8, 54;
	cvt.u64.u32 	%rd11, %r4;
	mul.lo.u64 	%rd10, %rd10, %rd11;
	add.s64 	%rd1, %rd1, %rd10;

	setp.ne.u32 	%p2, %r3, 0;
	@!%p2 bra 	TQ1M_XOK;
	mul.wide.u32 	%rd12, %r5, %r2;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd2, %rd2, %rd12;
TQ1M_XOK:
	setp.lt.u32 	%p4, %r6, 16;
	setp.lt.u32 	%p5, %r6, 4;

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r15, 0;
TQ1M_BLK:
	setp.ge.u32 	%p3, %r15, %r8;
	@%p3 bra 	TQ1M_RED;

	mul.wide.u32 	%rd13, %r15, 54;
	add.s64 	%rd14, %rd1, %rd13;
	shl.b32 	%r9, %r15, 8;
	mul.wide.u32 	%rd15, %r9, 4;
	add.s64 	%rd15, %rd2, %rd15; // x_blk

	ld.global.u8 	%r10, [%rd14 + 52];
	ld.global.u8 	%r11, [%rd14 + 53];
	shl.b32 	%r11, %r11, 8;
	or.b32 	%r10, %r10, %r11;
	cvt.u16.u32 	%h1, %r10;
	cvt.f32.f16 	%f2, %h1; // d

	mov.f32 	%f3, 0f00000000;

	// Stage 1: qs[0..32] -> 5 trits at n*32 + lane
	cvt.u64.u32 	%rd16, %r6;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r12, [%rd16];
	mov.u32 	%r13, 0;
TQ1M_S1:
	setp.ge.u32 	%p3, %r13, 5;
	@%p3 bra 	TQ1M_S2;
	mul.lo.u32 	%r14, %r12, 3;
	shr.u32 	%r16, %r14, 8;
	sub.s32 	%rs1, %r16, 1;
	cvt.rn.f32.s32 	%f4, %rs1;
	and.b32 	%r12, %r14, 255;
	shl.b32 	%r17, %r13, 5;
	add.u32 	%r17, %r17, %r6;
	mul.wide.u32 	%rd17, %r17, 4;
	add.s64 	%rd17, %rd15, %rd17;
	ld.global.f32 	%f5, [%rd17];
	fma.rn.f32 	%f3, %f4, %f5, %f3;
	add.u32 	%r13, %r13, 1;
	bra 	TQ1M_S1;

TQ1M_S2:
	// Stage 2: qs[32..48] (lane < 16) -> 5 trits at 160 + n*16 + lane
	@!%p4 bra 	TQ1M_S3;
	add.u32 	%r18, %r6, 32;
	cvt.u64.u32 	%rd16, %r18;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r12, [%rd16];
	mov.u32 	%r13, 0;
TQ1M_S2L:
	setp.ge.u32 	%p3, %r13, 5;
	@%p3 bra 	TQ1M_S3;
	mul.lo.u32 	%r14, %r12, 3;
	shr.u32 	%r16, %r14, 8;
	sub.s32 	%rs1, %r16, 1;
	cvt.rn.f32.s32 	%f4, %rs1;
	and.b32 	%r12, %r14, 255;
	shl.b32 	%r17, %r13, 4;
	add.u32 	%r17, %r17, %r6;
	add.u32 	%r17, %r17, 160;
	mul.wide.u32 	%rd17, %r17, 4;
	add.s64 	%rd17, %rd15, %rd17;
	ld.global.f32 	%f5, [%rd17];
	fma.rn.f32 	%f3, %f4, %f5, %f3;
	add.u32 	%r13, %r13, 1;
	bra 	TQ1M_S2L;

TQ1M_S3:
	// Stage 3: qh[48..52] (lane < 4) -> 4 trits at 240 + n*4 + lane
	@!%p5 bra 	TQ1M_BEND;
	add.u32 	%r18, %r6, 48;
	cvt.u64.u32 	%rd16, %r18;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r12, [%rd16];
	mov.u32 	%r13, 0;
TQ1M_S3L:
	setp.ge.u32 	%p3, %r13, 4;
	@%p3 bra 	TQ1M_BEND;
	mul.lo.u32 	%r14, %r12, 3;
	shr.u32 	%r16, %r14, 8;
	sub.s32 	%rs1, %r16, 1;
	cvt.rn.f32.s32 	%f4, %rs1;
	and.b32 	%r12, %r14, 255;
	shl.b32 	%r17, %r13, 2;
	add.u32 	%r17, %r17, %r6;
	add.u32 	%r17, %r17, 240;
	mul.wide.u32 	%rd17, %r17, 4;
	add.s64 	%rd17, %rd15, %rd17;
	ld.global.f32 	%f5, [%rd17];
	fma.rn.f32 	%f3, %f4, %f5, %f3;
	add.u32 	%r13, %r13, 1;
	bra 	TQ1M_S3L;

TQ1M_BEND:
	fma.rn.f32 	%f1, %f2, %f3, %f1;
	add.u32 	%r15, %r15, 1;
	bra 	TQ1M_BLK;

TQ1M_RED:
	shfl.sync.bfly.b32 	%f6, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f6;
	shfl.sync.bfly.b32 	%f6, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f6;
	shfl.sync.bfly.b32 	%f6, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f6;
	shfl.sync.bfly.b32 	%f6, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f6;
	shfl.sync.bfly.b32 	%f6, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f6;

	setp.ne.u32 	%p3, %r6, 0;
	@%p3 bra 	TQ1M_EXIT;
	mad.lo.u32 	%r19, %r5, %r1, %r4;
	mul.wide.u32 	%rd17, %r19, 4;
	add.s64 	%rd17, %rd4, %rd17;
	st.global.f32 	[%rd17], %f1;
TQ1M_EXIT:
	ret;
}

// 7) q4_moe_q4k_gemv_f32: 144 B / 256 weights.
.visible .entry q4_moe_q4k_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u64 p_luta,
	.param .u64 p_lutb,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .u32 p_estride,
	.param .u32 p_isdown
)
{
	.reg .pred 	%p<5>;
	.reg .b16 	%h<3>;
	.reg .b32 	%r<26>;
	.reg .f32 	%f<16>;
	.reg .b64 	%rd<20>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_x];
	ld.param.u64 	%rd3, [p_ids];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.u32 	%r0, [p_estride];
	cvt.u64.u32 	%rd7, %r0;
	ld.param.u32 	%r3, [p_isdown];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ctaid.y;
	mov.u32 	%r6, %tid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	Q4KM_EXIT;

	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd8, %rd3, %rd8;
	ld.global.u32 	%r7, [%rd8];
	cvt.u64.u32 	%rd9, %r7;
	mul.lo.u64 	%rd9, %rd9, %rd7;
	add.s64 	%rd1, %rd1, %rd9;

	shr.u32 	%r8, %r2, 8;
	mul.wide.u32 	%rd10, %r8, 144;
	cvt.u64.u32 	%rd11, %r4;
	mul.lo.u64 	%rd10, %rd10, %rd11;
	add.s64 	%rd1, %rd1, %rd10;

	setp.ne.u32 	%p2, %r3, 0;
	@!%p2 bra 	Q4KM_XOK;
	mul.wide.u32 	%rd12, %r5, %r2;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd2, %rd2, %rd12;
Q4KM_XOK:
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r15, 0;
Q4KM_BLK:
	setp.ge.u32 	%p3, %r15, %r8;
	@%p3 bra 	Q4KM_RED;

	mul.wide.u32 	%rd13, %r15, 144;
	add.s64 	%rd14, %rd1, %rd13;
	shl.b32 	%r9, %r15, 8;
	mul.wide.u32 	%rd15, %r9, 4;
	add.s64 	%rd15, %rd2, %rd15;

	ld.global.u8 	%r10, [%rd14 + 0];
	ld.global.u8 	%r11, [%rd14 + 1];
	shl.b32 	%r11, %r11, 8;
	or.b32 	%r10, %r10, %r11;
	cvt.u16.u32 	%h1, %r10;
	cvt.f32.f16 	%f2, %h1; // d

	ld.global.u8 	%r10, [%rd14 + 2];
	ld.global.u8 	%r11, [%rd14 + 3];
	shl.b32 	%r11, %r11, 8;
	or.b32 	%r10, %r10, %r11;
	cvt.u16.u32 	%h2, %r10;
	cvt.f32.f16 	%f3, %h2; // dmin

	// j = 0..3 (each j handles 2 sub-blocks: 2j and 2j+1)
	mov.u32 	%r12, 0;
Q4KM_J:
	setp.ge.u32 	%p4, %r12, 4;
	@%p4 bra 	Q4KM_BDONE;

	shl.b32 	%r13, %r12, 1; // k0 = 2*j
	add.u32 	%r14, %r13, 1; // k1 = 2*j + 1
	// scale_min_k4(k0)
	setp.lt.u32 	%p3, %r13, 4;
	@!%p3 bra 	Q4KM_HI0;
	add.u32 	%r16, %r13, 4;
	cvt.u64.u32 	%rd16, %r16;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r17, [%rd16];
	ld.global.u8 	%r18, [%rd16 + 4];
	and.b32 	%r17, %r17, 63;
	and.b32 	%r18, %r18, 63;
	// k1 also < 4
	ld.global.u8 	%r19, [%rd16 + 1];
	ld.global.u8 	%r20, [%rd16 + 5];
	and.b32 	%r19, %r19, 63;
	and.b32 	%r20, %r20, 63;
	bra 	Q4KM_SC_OK;
Q4KM_HI0:
	// k0 >= 4: sc at 4 + k0 + 4 = 8 + k0; hi from sc[k0-4] (4 + k0 - 4 = k0) and sc[k0] (4 + k0)
	add.u32 	%r16, %r13, 8;
	cvt.u64.u32 	%rd16, %r16;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r21, [%rd16 + 0];
	ld.global.u8 	%r22, [%rd16 + 1];
	cvt.u64.u32 	%rd17, %r13;
	add.s64 	%rd17, %rd14, %rd17;
	ld.global.u8 	%r23, [%rd17 + 0]; // sc[k0-4]
	ld.global.u8 	%r24, [%rd17 + 4]; // sc[k0]
	and.b32 	%r17, %r21, 15;
	shr.u32 	%r23, %r23, 6;
	shl.b32 	%r23, %r23, 4;
	or.b32 	%r17, %r17, %r23;
	shr.u32 	%r18, %r21, 4;
	shr.u32 	%r24, %r24, 6;
	shl.b32 	%r24, %r24, 4;
	or.b32 	%r18, %r18, %r24;

	ld.global.u8 	%r23, [%rd17 + 1]; // sc[k1-4]
	ld.global.u8 	%r24, [%rd17 + 5]; // sc[k1]
	and.b32 	%r19, %r22, 15;
	shr.u32 	%r23, %r23, 6;
	shl.b32 	%r23, %r23, 4;
	or.b32 	%r19, %r19, %r23;
	shr.u32 	%r20, %r22, 4;
	shr.u32 	%r24, %r24, 6;
	shl.b32 	%r24, %r24, 4;
	or.b32 	%r20, %r20, %r24;
Q4KM_SC_OK:
	cvt.rn.f32.u32 	%f4, %r17;
	mul.f32 	%f4, %f2, %f4; // d1
	cvt.rn.f32.u32 	%f5, %r18;
	mul.f32 	%f5, %f3, %f5; // mm1
	cvt.rn.f32.u32 	%f6, %r19;
	mul.f32 	%f6, %f2, %f6; // d2
	cvt.rn.f32.u32 	%f7, %r20;
	mul.f32 	%f7, %f3, %f7; // mm2

	shl.b32 	%r21, %r12, 5;
	add.u32 	%r21, %r21, %r6;
	add.u32 	%r21, %r21, 16; // qs[32*j + lane]
	cvt.u64.u32 	%rd18, %r21;
	add.s64 	%rd18, %rd14, %rd18;
	ld.global.u8 	%r22, [%rd18];
	and.b32 	%r23, %r22, 15;
	shr.u32 	%r24, %r22, 4;
	cvt.rn.f32.u32 	%f8, %r23;
	cvt.rn.f32.u32 	%f9, %r24;
	neg.f32 	%f10, %f5;
	fma.rn.f32 	%f8, %f4, %f8, %f10; // w_lo
	neg.f32 	%f11, %f7;
	fma.rn.f32 	%f9, %f6, %f9, %f11; // w_hi

	shl.b32 	%r25, %r12, 6;
	add.u32 	%r25, %r25, %r6;
	mul.wide.u32 	%rd19, %r25, 4;
	add.s64 	%rd19, %rd15, %rd19;
	ld.global.f32 	%f12, [%rd19 + 0];
	ld.global.f32 	%f13, [%rd19 + 128]; // +32 floats
	fma.rn.f32 	%f1, %f8, %f12, %f1;
	fma.rn.f32 	%f1, %f9, %f13, %f1;

	add.u32 	%r12, %r12, 1;
	bra 	Q4KM_J;
Q4KM_BDONE:
	add.u32 	%r15, %r15, 1;
	bra 	Q4KM_BLK;

Q4KM_RED:
	shfl.sync.bfly.b32 	%f14, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f14;
	shfl.sync.bfly.b32 	%f14, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f14;
	shfl.sync.bfly.b32 	%f14, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f14;
	shfl.sync.bfly.b32 	%f14, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f14;
	shfl.sync.bfly.b32 	%f14, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f14;

	setp.ne.u32 	%p3, %r6, 0;
	@%p3 bra 	Q4KM_EXIT;
	mad.lo.u32 	%r25, %r5, %r1, %r4;
	mul.wide.u32 	%rd19, %r25, 4;
	add.s64 	%rd19, %rd4, %rd19;
	st.global.f32 	[%rd19], %f1;
Q4KM_EXIT:
	ret;
}

// 8) q4_moe_q6k_gemv_f32: 210 B / 256 weights.
.visible .entry q4_moe_q6k_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u64 p_luta,
	.param .u64 p_lutb,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .u32 p_estride,
	.param .u32 p_isdown
)
{
	.reg .pred 	%p<5>;
	.reg .b16 	%h<2>;
	.reg .b32 	%r<24>;
	.reg .s32 	%rs<8>;
	.reg .f32 	%f<16>;
	.reg .b64 	%rd<20>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_x];
	ld.param.u64 	%rd3, [p_ids];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.u32 	%r0, [p_estride];
	cvt.u64.u32 	%rd7, %r0;
	ld.param.u32 	%r3, [p_isdown];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ctaid.y;
	mov.u32 	%r6, %tid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	Q6KM_EXIT;

	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd8, %rd3, %rd8;
	ld.global.u32 	%r7, [%rd8];
	cvt.u64.u32 	%rd9, %r7;
	mul.lo.u64 	%rd9, %rd9, %rd7;
	add.s64 	%rd1, %rd1, %rd9;

	shr.u32 	%r8, %r2, 8;
	mul.wide.u32 	%rd10, %r8, 210;
	cvt.u64.u32 	%rd11, %r4;
	mul.lo.u64 	%rd10, %rd10, %rd11;
	add.s64 	%rd1, %rd1, %rd10;

	setp.ne.u32 	%p2, %r3, 0;
	@!%p2 bra 	Q6KM_XOK;
	mul.wide.u32 	%rd12, %r5, %r2;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd2, %rd2, %rd12;
Q6KM_XOK:
	shr.u32 	%r9, %r6, 4; // is = lane / 16 (0 or 1)
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r15, 0;
Q6KM_BLK:
	setp.ge.u32 	%p3, %r15, %r8;
	@%p3 bra 	Q6KM_RED;

	mul.wide.u32 	%rd13, %r15, 210;
	add.s64 	%rd14, %rd1, %rd13;
	shl.b32 	%r10, %r15, 8;
	mul.wide.u32 	%rd15, %r10, 4;
	add.s64 	%rd15, %rd2, %rd15;

	ld.global.u8 	%r11, [%rd14 + 208];
	ld.global.u8 	%r12, [%rd14 + 209];
	shl.b32 	%r12, %r12, 8;
	or.b32 	%r11, %r11, %r12;
	cvt.u16.u32 	%h1, %r11;
	cvt.f32.f16 	%f2, %h1; // d

	mov.u32 	%r13, 0; // n = 0..1
Q6KM_N:
	setp.ge.u32 	%p4, %r13, 2;
	@%p4 bra 	Q6KM_BDONE;

	shl.b32 	%r14, %r13, 6;
	add.u32 	%r14, %r14, %r6; // 64*n + lane
	cvt.u64.u32 	%rd16, %r14;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r16, [%rd16 + 0];  // a = ql[64*n + l]
	ld.global.u8 	%r17, [%rd16 + 32]; // c = ql[64*n + l + 32]

	shl.b32 	%r14, %r13, 5;
	add.u32 	%r14, %r14, %r6;
	add.u32 	%r14, %r14, 128; // qh[32*n + l]
	cvt.u64.u32 	%rd16, %r14;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.u8 	%r18, [%rd16]; // h

	shl.b32 	%r14, %r13, 3;
	add.u32 	%r14, %r14, %r9;
	add.u32 	%r14, %r14, 192; // sc[8*n + is]
	cvt.u64.u32 	%rd16, %r14;
	add.s64 	%rd16, %rd14, %rd16;
	ld.global.s8 	%rs1, [%rd16 + 0];
	ld.global.s8 	%rs2, [%rd16 + 2];
	ld.global.s8 	%rs3, [%rd16 + 4];
	ld.global.s8 	%rs4, [%rd16 + 6];

	shl.b32 	%r19, %r13, 7;
	add.u32 	%r19, %r19, %r6;
	mul.wide.u32 	%rd17, %r19, 4;
	add.s64 	%rd17, %rd15, %rd17;

	// q1
	and.b32 	%r20, %r16, 15;
	and.b32 	%r21, %r18, 3;
	shl.b32 	%r21, %r21, 4;
	or.b32 	%r20, %r20, %r21;
	sub.s32 	%rs5, %r20, 32;
	cvt.rn.f32.s32 	%f3, %rs5;
	cvt.rn.f32.s32 	%f4, %rs1;
	mul.f32 	%f3, %f3, %f4;
	mul.f32 	%f3, %f3, %f2;
	ld.global.f32 	%f5, [%rd17 + 0];
	fma.rn.f32 	%f1, %f3, %f5, %f1;

	// q2
	and.b32 	%r20, %r17, 15;
	shr.u32 	%r21, %r18, 2;
	and.b32 	%r21, %r21, 3;
	shl.b32 	%r21, %r21, 4;
	or.b32 	%r20, %r20, %r21;
	sub.s32 	%rs5, %r20, 32;
	cvt.rn.f32.s32 	%f3, %rs5;
	cvt.rn.f32.s32 	%f4, %rs2;
	mul.f32 	%f3, %f3, %f4;
	mul.f32 	%f3, %f3, %f2;
	ld.global.f32 	%f5, [%rd17 + 128];
	fma.rn.f32 	%f1, %f3, %f5, %f1;

	// q3
	shr.u32 	%r20, %r16, 4;
	shr.u32 	%r21, %r18, 4;
	and.b32 	%r21, %r21, 3;
	shl.b32 	%r21, %r21, 4;
	or.b32 	%r20, %r20, %r21;
	sub.s32 	%rs5, %r20, 32;
	cvt.rn.f32.s32 	%f3, %rs5;
	cvt.rn.f32.s32 	%f4, %rs3;
	mul.f32 	%f3, %f3, %f4;
	mul.f32 	%f3, %f3, %f2;
	ld.global.f32 	%f5, [%rd17 + 256];
	fma.rn.f32 	%f1, %f3, %f5, %f1;

	// q4
	shr.u32 	%r20, %r17, 4;
	shr.u32 	%r21, %r18, 6;
	shl.b32 	%r21, %r21, 4;
	or.b32 	%r20, %r20, %r21;
	sub.s32 	%rs5, %r20, 32;
	cvt.rn.f32.s32 	%f3, %rs5;
	cvt.rn.f32.s32 	%f4, %rs4;
	mul.f32 	%f3, %f3, %f4;
	mul.f32 	%f3, %f3, %f2;
	ld.global.f32 	%f5, [%rd17 + 384];
	fma.rn.f32 	%f1, %f3, %f5, %f1;

	add.u32 	%r13, %r13, 1;
	bra 	Q6KM_N;
Q6KM_BDONE:
	add.u32 	%r15, %r15, 1;
	bra 	Q6KM_BLK;

Q6KM_RED:
	shfl.sync.bfly.b32 	%f6, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f6;
	shfl.sync.bfly.b32 	%f6, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f6;
	shfl.sync.bfly.b32 	%f6, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f6;
	shfl.sync.bfly.b32 	%f6, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f6;
	shfl.sync.bfly.b32 	%f6, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f6;

	setp.ne.u32 	%p3, %r6, 0;
	@%p3 bra 	Q6KM_EXIT;
	mad.lo.u32 	%r19, %r5, %r1, %r4;
	mul.wide.u32 	%rd19, %r19, 4;
	add.s64 	%rd19, %rd4, %rd19;
	st.global.f32 	[%rd19], %f1;
Q6KM_EXIT:
	ret;
}

// 9) q4_moe_q8_0_gemv_f32: 34 B / 32 weights.
.visible .entry q4_moe_q8_0_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u64 p_luta,
	.param .u64 p_lutb,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .u32 p_estride,
	.param .u32 p_isdown
)
{
	.reg .pred 	%p<4>;
	.reg .b16 	%h<2>;
	.reg .b32 	%r<14>;
	.reg .s32 	%rs<2>;
	.reg .f32 	%f<6>;
	.reg .b64 	%rd<16>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_x];
	ld.param.u64 	%rd3, [p_ids];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.u32 	%r0, [p_estride];
	cvt.u64.u32 	%rd7, %r0;
	ld.param.u32 	%r3, [p_isdown];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ctaid.y;
	mov.u32 	%r6, %tid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	Q8M_EXIT;

	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd8, %rd3, %rd8;
	ld.global.u32 	%r7, [%rd8];
	cvt.u64.u32 	%rd9, %r7;
	mul.lo.u64 	%rd9, %rd9, %rd7;
	add.s64 	%rd1, %rd1, %rd9;

	shr.u32 	%r8, %r2, 5; // nb = cols / 32
	mul.wide.u32 	%rd10, %r8, 34;
	cvt.u64.u32 	%rd11, %r4;
	mul.lo.u64 	%rd10, %rd10, %rd11;
	add.s64 	%rd1, %rd1, %rd10;

	setp.ne.u32 	%p2, %r3, 0;
	@!%p2 bra 	Q8M_XOK;
	mul.wide.u32 	%rd12, %r5, %r2;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd2, %rd2, %rd12;
Q8M_XOK:
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r9, 0;
Q8M_BLK:
	setp.ge.u32 	%p3, %r9, %r8;
	@%p3 bra 	Q8M_RED;
	mul.wide.u32 	%rd13, %r9, 34;
	add.s64 	%rd14, %rd1, %rd13;
	ld.global.u8 	%r10, [%rd14 + 0];
	ld.global.u8 	%r11, [%rd14 + 1];
	shl.b32 	%r11, %r11, 8;
	or.b32 	%r10, %r10, %r11;
	cvt.u16.u32 	%h1, %r10;
	cvt.f32.f16 	%f2, %h1;

	add.u32 	%r12, %r6, 2;
	cvt.u64.u32 	%rd15, %r12;
	add.s64 	%rd15, %rd14, %rd15;
	ld.global.s8 	%rs1, [%rd15];
	cvt.rn.f32.s32 	%f3, %rs1;
	mul.f32 	%f3, %f2, %f3;

	shl.b32 	%r13, %r9, 5;
	add.u32 	%r13, %r13, %r6;
	mul.wide.u32 	%rd15, %r13, 4;
	add.s64 	%rd15, %rd2, %rd15;
	ld.global.f32 	%f4, [%rd15];
	fma.rn.f32 	%f1, %f3, %f4, %f1;
	add.u32 	%r9, %r9, 1;
	bra 	Q8M_BLK;

Q8M_RED:
	shfl.sync.bfly.b32 	%f5, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f5;
	shfl.sync.bfly.b32 	%f5, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f5;
	shfl.sync.bfly.b32 	%f5, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f5;
	shfl.sync.bfly.b32 	%f5, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f5;
	shfl.sync.bfly.b32 	%f5, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f5;

	setp.ne.u32 	%p3, %r6, 0;
	@%p3 bra 	Q8M_EXIT;
	mad.lo.u32 	%r13, %r5, %r1, %r4;
	mul.wide.u32 	%rd15, %r13, 4;
	add.s64 	%rd15, %rd4, %rd15;
	st.global.f32 	[%rd15], %f1;
Q8M_EXIT:
	ret;
}

// 10) q4_moe_bf16_gemv_f32: 2 B / weight.
.visible .entry q4_moe_bf16_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u64 p_luta,
	.param .u64 p_lutb,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .u32 p_estride,
	.param .u32 p_isdown
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<12>;
	.reg .f32 	%f<5>;
	.reg .b64 	%rd<16>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_x];
	ld.param.u64 	%rd3, [p_ids];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.u32 	%r0, [p_estride];
	cvt.u64.u32 	%rd7, %r0;
	ld.param.u32 	%r3, [p_isdown];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ctaid.y;
	mov.u32 	%r6, %tid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	BFM_EXIT;

	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd8, %rd3, %rd8;
	ld.global.u32 	%r7, [%rd8];
	cvt.u64.u32 	%rd9, %r7;
	mul.lo.u64 	%rd9, %rd9, %rd7;
	add.s64 	%rd1, %rd1, %rd9;

	mul.wide.u32 	%rd10, %r4, %r2;
	shl.b64 	%rd10, %rd10, 1;
	add.s64 	%rd1, %rd1, %rd10;

	setp.ne.u32 	%p2, %r3, 0;
	@!%p2 bra 	BFM_XOK;
	mul.wide.u32 	%rd12, %r5, %r2;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd2, %rd2, %rd12;
BFM_XOK:
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r8, %r6;
BFM_LOOP:
	setp.ge.u32 	%p3, %r8, %r2;
	@%p3 bra 	BFM_RED;
	mul.wide.u32 	%rd13, %r8, 2;
	add.s64 	%rd14, %rd1, %rd13;
	ld.global.u16 	%r9, [%rd14];
	shl.b32 	%r9, %r9, 16;
	mov.b32 	%f2, %r9;
	mul.wide.u32 	%rd15, %r8, 4;
	add.s64 	%rd15, %rd2, %rd15;
	ld.global.f32 	%f3, [%rd15];
	fma.rn.f32 	%f1, %f2, %f3, %f1;
	add.u32 	%r8, %r8, 32;
	bra 	BFM_LOOP;

BFM_RED:
	shfl.sync.bfly.b32 	%f4, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f4;
	shfl.sync.bfly.b32 	%f4, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f4;
	shfl.sync.bfly.b32 	%f4, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f4;
	shfl.sync.bfly.b32 	%f4, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f4;
	shfl.sync.bfly.b32 	%f4, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f4;

	setp.ne.u32 	%p3, %r6, 0;
	@%p3 bra 	BFM_EXIT;
	mad.lo.u32 	%r10, %r5, %r1, %r4;
	mul.wide.u32 	%rd15, %r10, 4;
	add.s64 	%rd15, %rd4, %rd15;
	st.global.f32 	[%rd15], %f1;
BFM_EXIT:
	ret;
}

// 11) q4_moe_f32_gemv_f32: 4 B / weight.
.visible .entry q4_moe_f32_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u64 p_luta,
	.param .u64 p_lutb,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .u32 p_estride,
	.param .u32 p_isdown
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<11>;
	.reg .f32 	%f<5>;
	.reg .b64 	%rd<16>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_x];
	ld.param.u64 	%rd3, [p_ids];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.u32 	%r0, [p_estride];
	cvt.u64.u32 	%rd7, %r0;
	ld.param.u32 	%r3, [p_isdown];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ctaid.y;
	mov.u32 	%r6, %tid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	F32M_EXIT;

	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd8, %rd3, %rd8;
	ld.global.u32 	%r7, [%rd8];
	cvt.u64.u32 	%rd9, %r7;
	mul.lo.u64 	%rd9, %rd9, %rd7;
	add.s64 	%rd1, %rd1, %rd9;

	mul.wide.u32 	%rd10, %r4, %r2;
	shl.b64 	%rd10, %rd10, 2;
	add.s64 	%rd1, %rd1, %rd10;

	setp.ne.u32 	%p2, %r3, 0;
	@!%p2 bra 	F32M_XOK;
	mul.wide.u32 	%rd12, %r5, %r2;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd2, %rd2, %rd12;
F32M_XOK:
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r8, %r6;
F32M_LOOP:
	setp.ge.u32 	%p3, %r8, %r2;
	@%p3 bra 	F32M_RED;
	mul.wide.u32 	%rd13, %r8, 4;
	add.s64 	%rd14, %rd1, %rd13;
	ld.global.f32 	%f2, [%rd14];
	add.s64 	%rd15, %rd2, %rd13;
	ld.global.f32 	%f3, [%rd15];
	fma.rn.f32 	%f1, %f2, %f3, %f1;
	add.u32 	%r8, %r8, 32;
	bra 	F32M_LOOP;

F32M_RED:
	shfl.sync.bfly.b32 	%f4, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f4;
	shfl.sync.bfly.b32 	%f4, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f4;
	shfl.sync.bfly.b32 	%f4, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f4;
	shfl.sync.bfly.b32 	%f4, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f4;
	shfl.sync.bfly.b32 	%f4, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f4;

	setp.ne.u32 	%p3, %r6, 0;
	@%p3 bra 	F32M_EXIT;
	mad.lo.u32 	%r10, %r5, %r1, %r4;
	mul.wide.u32 	%rd15, %r10, 4;
	add.s64 	%rd15, %rd4, %rd15;
	st.global.f32 	[%rd15], %f1;
F32M_EXIT:
	ret;
}
";

/// Declared PTX kernel entry names in [`TEXT`], in exact source order.
pub const ENTRIES: &[&str] = &[
    "q4_moe_iq2xs_gemv_f32",
    "q4_moe_iq2s_gemv_f32",
    "q4_moe_iq3xxs_gemv_f32",
    "q4_moe_iq3s_gemv_f32",
    "q4_moe_iq4xs_gemv_f32",
    "q4_moe_tq1_gemv_f32",
    "q4_moe_q4k_gemv_f32",
    "q4_moe_q6k_gemv_f32",
    "q4_moe_q8_0_gemv_f32",
    "q4_moe_bf16_gemv_f32",
    "q4_moe_f32_gemv_f32",
];
