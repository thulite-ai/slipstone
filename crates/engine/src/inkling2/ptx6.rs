//! The Phase 6 module's PTX text: hand-written kernels, PTX ISA 7.8 for
//! `sm_80` and later, JIT-compiled by the driver for the device that loads
//! it (`sm_120` SASS on an RTX 5070 Ti). No C++ and no `nvcc`.
//!
//! A module of its own, so the Phase 2 to 5 texts stay byte for byte as
//! reviewed.
#![forbid(unsafe_code)]

/// The Phase 6 module's text, NUL-terminated: the decode step's
/// high-bandwidth GEMVs and its fused kernels.
pub(super) const TEXT_P6: &core::ffi::CStr = cr"//
// Inkling 2 Phase 6 kernels, hand-written PTX (no C++, no nvcc). PTX ISA 7.8 for
// sm_80 and later, JIT-compiled by the driver for the device it runs on. Every launch is
// checked by the typed wrappers in crates/engine/src/inkling2/p6.rs. The only
// approximate instruction is the base-2 exponential (e^v as ex2(v log2 e)), as in Phases 3
// to 5; every division and root is round-to-nearest.
//
// Phase 6 is the decode step's high-bandwidth and fused kernels: one warp a matrix row with
// 128-bit coalesced weight loads and a shuffle-only reduction, several projections that share
// inputs in one launch, the routed experts' gate, up and activation in one launch and their
// down rows, weighted sum, short convolution and residual in another, and the residual mix,
// loop-controller gate and RMS norm of a layer's inputs in one block. Integer weights become
// floats without a conversion instruction: a byte q is placed in a float's mantissa with prmt
// (2^23 + q, less 2^23, exact) or a 3-bit q as 1 + q / 8, less 1 (exact: q / 8), and the
// affine biases are taken back out of the dot products with the group's sum of x.
//
.version 7.8
.target sm_80
.address_size 64

// q8_gemv3_f32(q, s, b, x, y, rows, k, end0, end1, xo0, xo1, xo2, yoff): y[yoff + r] = sum_c W[r][c] *
// x[xo(r) + c] over an affine q8_0 (MLX affine 8-bit, groups of 64 along k, bf16 scale and bias per group: w = scale * q + bias) matrix of rows x k, where the input of row r is the one of
// its segment: xo0 for r < end0, xo1 for r < end1, xo2 past it (several projections of up to
// three inputs stacked into one matrix and one launch). One warp a row (block 256: 8 rows),
// lane l taking chunks l, l + 32, ... of 16 weights (16 bytes): one 128-bit coalesced weight load
// and its x as 128-bit loads, two chunks loaded before either is summed; the row's sum is a
// shuffle reduction only (no shared memory, no barrier). A warp past rows returns at once.
.visible .entry q8_gemv3_f32(
	.param .u64 q8g3_q,
	.param .u64 q8g3_s,
	.param .u64 q8g3_b,
	.param .u64 q8g3_x,
	.param .u64 q8g3_y,
	.param .u32 q8g3_rows,
	.param .u32 q8g3_k,
	.param .u32 q8g3_end0,
	.param .u32 q8g3_end1,
	.param .u32 q8g3_xo0,
	.param .u32 q8g3_xo1,
	.param .u32 q8g3_xo2,
	.param .u32 q8g3_yoff
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<64>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<40>;
	.reg .b32 	%r_magic, %r_sc;
	.reg .b32 	%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3, %r_g0, %r_t0;
	.reg .b16 	%rs_s0, %rs_b0;
	.reg .b64 	%rd_a0, %rd_b0, %rd_c0, %rd_d0;
	.reg .f32 	%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3, %f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7, %f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11, %f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15, %f_dot0, %f_sx0, %f_q0;
	.reg .b32 	%r_w1_0, %r_w1_1, %r_w1_2, %r_w1_3, %r_g1, %r_t1;
	.reg .b16 	%rs_s1, %rs_b1;
	.reg .b64 	%rd_a1, %rd_b1, %rd_c1, %rd_d1;
	.reg .f32 	%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3, %f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7, %f_x1_8, %f_x1_9, %f_x1_10, %f_x1_11, %f_x1_12, %f_x1_13, %f_x1_14, %f_x1_15, %f_dot1, %f_sx1, %f_q1;

	ld.param.u64 	%rd1, [q8g3_q];
	cvta.to.global.u64 	%rd1, %rd1;
	ld.param.u64 	%rd2, [q8g3_s];
	cvta.to.global.u64 	%rd2, %rd2;
	ld.param.u64 	%rd3, [q8g3_b];
	cvta.to.global.u64 	%rd3, %rd3;
	ld.param.u64 	%rd4, [q8g3_x];
	cvta.to.global.u64 	%rd4, %rd4;
	ld.param.u64 	%rd5, [q8g3_y];
	cvta.to.global.u64 	%rd5, %rd5;
	ld.param.u32 	%r1, [q8g3_rows];
	ld.param.u32 	%r2, [q8g3_k];
	ld.param.u32 	%r3, [q8g3_end0];
	ld.param.u32 	%r4, [q8g3_end1];
	ld.param.u32 	%r5, [q8g3_xo0];
	ld.param.u32 	%r6, [q8g3_xo1];
	ld.param.u32 	%r7, [q8g3_xo2];
	ld.param.u32 	%r8, [q8g3_yoff];
	mov.u32 	%r8, %ctaid.x;
	mov.u32 	%r9, %tid.x;
	shr.u32 	%r11, %r9, 5;
	and.b32 	%r12, %r9, 31;
	shl.b32 	%r10, %r8, 3;
	add.u32 	%r10, %r10, %r11;
	setp.ge.u32 	%p1, %r10, %r1;
	@%p1 bra 	Q8G3_END;
	// the row's input: xo0 below end0, xo1 below end1, else xo2.
	setp.lt.u32 	%p2, %r10, %r3;
	setp.lt.u32 	%p3, %r10, %r4;
	selp.b32 	%r13, %r6, %r7, %p3;
	selp.b32 	%r13, %r5, %r13, %p2;
	mul.wide.u32 	%rd30, %r13, 4;
	add.s64 	%rd30, %rd4, %rd30;
	mul.wide.u32 	%rd20, %r10, %r2;
	add.s64 	%rd20, %rd1, %rd20;
	shr.u32 	%r20, %r2, 6;
	mul.wide.u32 	%rd21, %r10, %r20;
	shl.b64 	%rd21, %rd21, 1;
	add.s64 	%rd22, %rd2, %rd21;
	add.s64 	%rd23, %rd3, %rd21;
	shr.u32 	%r21, %r2, 4;
	mov.u32 	%r_magic, 0x4B000000;
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r40, %r12;
Q8G3_LOOPU:
	add.u32 	%r41, %r40, 32;
	setp.ge.u32 	%p10, %r41, %r21;
	@%p10 bra 	Q8G3_TAIL;
	mul.wide.u32 	%rd_a0, %r40, 16;
	add.s64 	%rd_a0, %rd20, %rd_a0;
	ld.global.nc.v4.u32 	{%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3}, [%rd_a0];
	shr.u32 	%r_g0, %r40, 2;
	mul.wide.u32 	%rd_b0, %r_g0, 2;
	add.s64 	%rd_c0, %rd22, %rd_b0;
	ld.global.nc.u16 	%rs_s0, [%rd_c0];
	add.s64 	%rd_c0, %rd23, %rd_b0;
	ld.global.nc.u16 	%rs_b0, [%rd_c0];
	mul.wide.u32 	%rd_d0, %r40, 64;
	add.s64 	%rd_d0, %rd30, %rd_d0;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd_d0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd_d0+16];
	ld.global.nc.v4.f32 	{%f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11}, [%rd_d0+32];
	ld.global.nc.v4.f32 	{%f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15}, [%rd_d0+48];
	add.u32 	%r42, %r40, 32;
	mul.wide.u32 	%rd_a1, %r42, 16;
	add.s64 	%rd_a1, %rd20, %rd_a1;
	ld.global.nc.v4.u32 	{%r_w1_0, %r_w1_1, %r_w1_2, %r_w1_3}, [%rd_a1];
	shr.u32 	%r_g1, %r42, 2;
	mul.wide.u32 	%rd_b1, %r_g1, 2;
	add.s64 	%rd_c1, %rd22, %rd_b1;
	ld.global.nc.u16 	%rs_s1, [%rd_c1];
	add.s64 	%rd_c1, %rd23, %rd_b1;
	ld.global.nc.u16 	%rs_b1, [%rd_c1];
	mul.wide.u32 	%rd_d1, %r42, 64;
	add.s64 	%rd_d1, %rd30, %rd_d1;
	ld.global.nc.v4.f32 	{%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3}, [%rd_d1];
	ld.global.nc.v4.f32 	{%f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7}, [%rd_d1+16];
	ld.global.nc.v4.f32 	{%f_x1_8, %f_x1_9, %f_x1_10, %f_x1_11}, [%rd_d1+32];
	ld.global.nc.v4.f32 	{%f_x1_12, %f_x1_13, %f_x1_14, %f_x1_15}, [%rd_d1+48];
	mov.f32 	%f_dot0, 0f00000000;
	mov.f32 	%f_sx0, 0f00000000;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_0, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_0;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_1, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_1;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_2, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_2;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_3, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_3;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_4, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_4;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_5, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_5;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_6, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_6;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_7, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_7;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_8, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_8;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_9, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_9;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_10, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_10;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_11, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_11;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_12, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_12;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_13, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_13;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_14, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_14;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_15, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_15;
	cvt.u32.u16 	%r_t0, %rs_s0;
	shl.b32 	%r_t0, %r_t0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_dot0, %f1;
	cvt.u32.u16 	%r_t0, %rs_b0;
	shl.b32 	%r_t0, %r_t0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_sx0, %f1;
	mov.f32 	%f_dot1, 0f00000000;
	mov.f32 	%f_sx1, 0f00000000;
	prmt.b32 	%r_t1, %r_w1_0, %r_magic, 30016;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_0, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_0;
	prmt.b32 	%r_t1, %r_w1_0, %r_magic, 30017;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_1, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_1;
	prmt.b32 	%r_t1, %r_w1_0, %r_magic, 30018;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_2, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_2;
	prmt.b32 	%r_t1, %r_w1_0, %r_magic, 30019;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_3, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_3;
	prmt.b32 	%r_t1, %r_w1_1, %r_magic, 30016;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_4, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_4;
	prmt.b32 	%r_t1, %r_w1_1, %r_magic, 30017;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_5, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_5;
	prmt.b32 	%r_t1, %r_w1_1, %r_magic, 30018;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_6, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_6;
	prmt.b32 	%r_t1, %r_w1_1, %r_magic, 30019;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_7, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_7;
	prmt.b32 	%r_t1, %r_w1_2, %r_magic, 30016;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_8, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_8;
	prmt.b32 	%r_t1, %r_w1_2, %r_magic, 30017;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_9, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_9;
	prmt.b32 	%r_t1, %r_w1_2, %r_magic, 30018;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_10, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_10;
	prmt.b32 	%r_t1, %r_w1_2, %r_magic, 30019;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_11, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_11;
	prmt.b32 	%r_t1, %r_w1_3, %r_magic, 30016;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_12, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_12;
	prmt.b32 	%r_t1, %r_w1_3, %r_magic, 30017;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_13, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_13;
	prmt.b32 	%r_t1, %r_w1_3, %r_magic, 30018;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_14, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_14;
	prmt.b32 	%r_t1, %r_w1_3, %r_magic, 30019;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_15, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_15;
	cvt.u32.u16 	%r_t1, %rs_s1;
	shl.b32 	%r_t1, %r_t1, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_dot1, %f1;
	cvt.u32.u16 	%r_t1, %rs_b1;
	shl.b32 	%r_t1, %r_t1, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_sx1, %f1;
	add.u32 	%r40, %r40, 64;
	bra 	Q8G3_LOOPU;
Q8G3_TAIL:
	setp.ge.u32 	%p10, %r40, %r21;
	@%p10 bra 	Q8G3_RED;
	mul.wide.u32 	%rd_a0, %r40, 16;
	add.s64 	%rd_a0, %rd20, %rd_a0;
	ld.global.nc.v4.u32 	{%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3}, [%rd_a0];
	shr.u32 	%r_g0, %r40, 2;
	mul.wide.u32 	%rd_b0, %r_g0, 2;
	add.s64 	%rd_c0, %rd22, %rd_b0;
	ld.global.nc.u16 	%rs_s0, [%rd_c0];
	add.s64 	%rd_c0, %rd23, %rd_b0;
	ld.global.nc.u16 	%rs_b0, [%rd_c0];
	mul.wide.u32 	%rd_d0, %r40, 64;
	add.s64 	%rd_d0, %rd30, %rd_d0;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd_d0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd_d0+16];
	ld.global.nc.v4.f32 	{%f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11}, [%rd_d0+32];
	ld.global.nc.v4.f32 	{%f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15}, [%rd_d0+48];
	mov.f32 	%f_dot0, 0f00000000;
	mov.f32 	%f_sx0, 0f00000000;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_0, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_0;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_1, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_1;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_2, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_2;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_3, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_3;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_4, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_4;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_5, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_5;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_6, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_6;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_7, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_7;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_8, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_8;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_9, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_9;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_10, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_10;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_11, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_11;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_12, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_12;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_13, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_13;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_14, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_14;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_15, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_15;
	cvt.u32.u16 	%r_t0, %rs_s0;
	shl.b32 	%r_t0, %r_t0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_dot0, %f1;
	cvt.u32.u16 	%r_t0, %rs_b0;
	shl.b32 	%r_t0, %r_t0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_sx0, %f1;
	add.u32 	%r40, %r40, 32;
	bra 	Q8G3_TAIL;
Q8G3_RED:
	shfl.sync.bfly.b32 	%f2, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f2;
	setp.ne.u32 	%p4, %r12, 0;
	@%p4 bra 	Q8G3_END;
	ld.param.u32 	%r14, [q8g3_yoff];
	add.u32 	%r14, %r14, %r10;
	mul.wide.u32 	%rd31, %r14, 4;
	add.s64 	%rd31, %rd5, %rd31;
	st.global.f32 	[%rd31], %f1;
Q8G3_END:
	ret;
}

// bf16_gemv3_f32(w, x, y, rows, k, end0, end1, xo0, xo1, xo2, yoff): y[yoff + r] = sum_c W[r][c] *
// x[xo(r) + c] over a bfloat16 (row-major, one u16 a weight) matrix of rows x k, where the input of row r is the one of
// its segment: xo0 for r < end0, xo1 for r < end1, xo2 past it (several projections of up to
// three inputs stacked into one matrix and one launch). One warp a row (block 256: 8 rows),
// lane l taking chunks l, l + 32, ... of 8 weights (16 bytes): one 128-bit coalesced weight load
// and its x as 128-bit loads, two chunks loaded before either is summed; the row's sum is a
// shuffle reduction only (no shared memory, no barrier). A warp past rows returns at once.
.visible .entry bf16_gemv3_f32(
	.param .u64 bf16g3_w,
	.param .u64 bf16g3_x,
	.param .u64 bf16g3_y,
	.param .u32 bf16g3_rows,
	.param .u32 bf16g3_k,
	.param .u32 bf16g3_end0,
	.param .u32 bf16g3_end1,
	.param .u32 bf16g3_xo0,
	.param .u32 bf16g3_xo1,
	.param .u32 bf16g3_xo2,
	.param .u32 bf16g3_yoff
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<64>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<40>;
	.reg .b32 	%r_magic, %r_sc;
	.reg .b32 	%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3, %r_g0, %r_t0;
	.reg .b16 	%rs_s0, %rs_b0;
	.reg .b64 	%rd_a0, %rd_b0, %rd_c0, %rd_d0;
	.reg .f32 	%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3, %f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7, %f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11, %f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15, %f_dot0, %f_sx0, %f_q0;
	.reg .b32 	%r_w1_0, %r_w1_1, %r_w1_2, %r_w1_3, %r_g1, %r_t1;
	.reg .b16 	%rs_s1, %rs_b1;
	.reg .b64 	%rd_a1, %rd_b1, %rd_c1, %rd_d1;
	.reg .f32 	%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3, %f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7, %f_x1_8, %f_x1_9, %f_x1_10, %f_x1_11, %f_x1_12, %f_x1_13, %f_x1_14, %f_x1_15, %f_dot1, %f_sx1, %f_q1;

	ld.param.u64 	%rd1, [bf16g3_w];
	cvta.to.global.u64 	%rd1, %rd1;
	ld.param.u64 	%rd2, [bf16g3_x];
	cvta.to.global.u64 	%rd2, %rd2;
	ld.param.u64 	%rd3, [bf16g3_y];
	cvta.to.global.u64 	%rd3, %rd3;
	ld.param.u32 	%r1, [bf16g3_rows];
	ld.param.u32 	%r2, [bf16g3_k];
	ld.param.u32 	%r3, [bf16g3_end0];
	ld.param.u32 	%r4, [bf16g3_end1];
	ld.param.u32 	%r5, [bf16g3_xo0];
	ld.param.u32 	%r6, [bf16g3_xo1];
	ld.param.u32 	%r7, [bf16g3_xo2];
	ld.param.u32 	%r8, [bf16g3_yoff];
	mov.u32 	%r8, %ctaid.x;
	mov.u32 	%r9, %tid.x;
	shr.u32 	%r11, %r9, 5;
	and.b32 	%r12, %r9, 31;
	shl.b32 	%r10, %r8, 3;
	add.u32 	%r10, %r10, %r11;
	setp.ge.u32 	%p1, %r10, %r1;
	@%p1 bra 	BF16G3_END;
	// the row's input: xo0 below end0, xo1 below end1, else xo2.
	setp.lt.u32 	%p2, %r10, %r3;
	setp.lt.u32 	%p3, %r10, %r4;
	selp.b32 	%r13, %r6, %r7, %p3;
	selp.b32 	%r13, %r5, %r13, %p2;
	mul.wide.u32 	%rd30, %r13, 4;
	add.s64 	%rd30, %rd2, %rd30;
	mul.wide.u32 	%rd20, %r10, %r2;
	shl.b64 	%rd20, %rd20, 1;
	add.s64 	%rd20, %rd1, %rd20;
	shr.u32 	%r21, %r2, 3;
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r40, %r12;
BF16G3_LOOPU:
	add.u32 	%r41, %r40, 32;
	setp.ge.u32 	%p10, %r41, %r21;
	@%p10 bra 	BF16G3_TAIL;
	mul.wide.u32 	%rd_a0, %r40, 16;
	add.s64 	%rd_a0, %rd20, %rd_a0;
	ld.global.nc.v4.u32 	{%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3}, [%rd_a0];
	mul.wide.u32 	%rd_d0, %r40, 32;
	add.s64 	%rd_d0, %rd30, %rd_d0;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd_d0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd_d0+16];
	add.u32 	%r42, %r40, 32;
	mul.wide.u32 	%rd_a1, %r42, 16;
	add.s64 	%rd_a1, %rd20, %rd_a1;
	ld.global.nc.v4.u32 	{%r_w1_0, %r_w1_1, %r_w1_2, %r_w1_3}, [%rd_a1];
	mul.wide.u32 	%rd_d1, %r42, 32;
	add.s64 	%rd_d1, %rd30, %rd_d1;
	ld.global.nc.v4.f32 	{%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3}, [%rd_d1];
	ld.global.nc.v4.f32 	{%f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7}, [%rd_d1+16];
	shl.b32 	%r_t0, %r_w0_0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_0, %f1;
	and.b32 	%r_t0, %r_w0_0, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_1, %f1;
	shl.b32 	%r_t0, %r_w0_1, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_2, %f1;
	and.b32 	%r_t0, %r_w0_1, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_3, %f1;
	shl.b32 	%r_t0, %r_w0_2, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_4, %f1;
	and.b32 	%r_t0, %r_w0_2, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_5, %f1;
	shl.b32 	%r_t0, %r_w0_3, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_6, %f1;
	and.b32 	%r_t0, %r_w0_3, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_7, %f1;
	shl.b32 	%r_t1, %r_w1_0, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_0, %f1;
	and.b32 	%r_t1, %r_w1_0, -65536;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_1, %f1;
	shl.b32 	%r_t1, %r_w1_1, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_2, %f1;
	and.b32 	%r_t1, %r_w1_1, -65536;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_3, %f1;
	shl.b32 	%r_t1, %r_w1_2, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_4, %f1;
	and.b32 	%r_t1, %r_w1_2, -65536;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_5, %f1;
	shl.b32 	%r_t1, %r_w1_3, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_6, %f1;
	and.b32 	%r_t1, %r_w1_3, -65536;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_7, %f1;
	add.u32 	%r40, %r40, 64;
	bra 	BF16G3_LOOPU;
BF16G3_TAIL:
	setp.ge.u32 	%p10, %r40, %r21;
	@%p10 bra 	BF16G3_RED;
	mul.wide.u32 	%rd_a0, %r40, 16;
	add.s64 	%rd_a0, %rd20, %rd_a0;
	ld.global.nc.v4.u32 	{%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3}, [%rd_a0];
	mul.wide.u32 	%rd_d0, %r40, 32;
	add.s64 	%rd_d0, %rd30, %rd_d0;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd_d0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd_d0+16];
	shl.b32 	%r_t0, %r_w0_0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_0, %f1;
	and.b32 	%r_t0, %r_w0_0, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_1, %f1;
	shl.b32 	%r_t0, %r_w0_1, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_2, %f1;
	and.b32 	%r_t0, %r_w0_1, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_3, %f1;
	shl.b32 	%r_t0, %r_w0_2, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_4, %f1;
	and.b32 	%r_t0, %r_w0_2, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_5, %f1;
	shl.b32 	%r_t0, %r_w0_3, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_6, %f1;
	and.b32 	%r_t0, %r_w0_3, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_7, %f1;
	add.u32 	%r40, %r40, 32;
	bra 	BF16G3_TAIL;
BF16G3_RED:
	shfl.sync.bfly.b32 	%f2, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f2;
	setp.ne.u32 	%p4, %r12, 0;
	@%p4 bra 	BF16G3_END;
	ld.param.u32 	%r14, [bf16g3_yoff];
	add.u32 	%r14, %r14, %r10;
	mul.wide.u32 	%rd31, %r14, 4;
	add.s64 	%rd31, %rd3, %rd31;
	st.global.f32 	[%rd31], %f1;
BF16G3_END:
	ret;
}

// q8_gemv_conv_res_f32(q, s, b, x, conv, state, arena, rows, k, taps, part, new, add): the output projection with its short
// convolution and residual: y_r = sum_c W[r][c] x[c] as q8_gemv3_f32 computes a row (one
// warp a row, 128-bit loads, shuffle reduction), then lane 0 runs channel r's fixed causal
// convolution (short_conv_f32 with fixed taps: out = (sum_t window[t] conv[t][r] + y_r) /
// sqrt(taps + 1), the window the taps - 1 state rows then y_r; the state shifts and y_r
// becomes its newest row) and writes arena[new][r] = (add ? arena[part][r] : 0) + out
// (rows = hidden). A warp past rows returns at once.
.visible .entry q8_gemv_conv_res_f32(
	.param .u64 q8cr_q,
	.param .u64 q8cr_s,
	.param .u64 q8cr_b,
	.param .u64 q8cr_x,
	.param .u64 q8cr_conv,
	.param .u64 q8cr_state,
	.param .u64 q8cr_arena,
	.param .u32 q8cr_rows,
	.param .u32 q8cr_k,
	.param .u32 q8cr_taps,
	.param .u32 q8cr_part,
	.param .u32 q8cr_new,
	.param .u32 q8cr_add
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<64>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<40>;
	.reg .b32 	%r_magic, %r_sc;
	.reg .b32 	%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3, %r_g0, %r_t0;
	.reg .b16 	%rs_s0, %rs_b0;
	.reg .b64 	%rd_a0, %rd_b0, %rd_c0, %rd_d0;
	.reg .f32 	%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3, %f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7, %f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11, %f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15, %f_dot0, %f_sx0, %f_q0;
	.reg .b32 	%r_w1_0, %r_w1_1, %r_w1_2, %r_w1_3, %r_g1, %r_t1;
	.reg .b16 	%rs_s1, %rs_b1;
	.reg .b64 	%rd_a1, %rd_b1, %rd_c1, %rd_d1;
	.reg .f32 	%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3, %f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7, %f_x1_8, %f_x1_9, %f_x1_10, %f_x1_11, %f_x1_12, %f_x1_13, %f_x1_14, %f_x1_15, %f_dot1, %f_sx1, %f_q1;

	ld.param.u64 	%rd1, [q8cr_q];
	cvta.to.global.u64 	%rd1, %rd1;
	ld.param.u64 	%rd2, [q8cr_s];
	cvta.to.global.u64 	%rd2, %rd2;
	ld.param.u64 	%rd3, [q8cr_b];
	cvta.to.global.u64 	%rd3, %rd3;
	ld.param.u64 	%rd4, [q8cr_x];
	cvta.to.global.u64 	%rd4, %rd4;
	ld.param.u64 	%rd5, [q8cr_conv];
	cvta.to.global.u64 	%rd5, %rd5;
	ld.param.u64 	%rd6, [q8cr_state];
	cvta.to.global.u64 	%rd6, %rd6;
	ld.param.u64 	%rd7, [q8cr_arena];
	cvta.to.global.u64 	%rd7, %rd7;
	ld.param.u32 	%r1, [q8cr_rows];
	ld.param.u32 	%r2, [q8cr_k];
	ld.param.u32 	%r3, [q8cr_taps];
	ld.param.u32 	%r4, [q8cr_part];
	ld.param.u32 	%r5, [q8cr_new];
	ld.param.u32 	%r6, [q8cr_add];
	mov.u32 	%r8, %ctaid.x;
	mov.u32 	%r9, %tid.x;
	shr.u32 	%r11, %r9, 5;
	and.b32 	%r12, %r9, 31;
	shl.b32 	%r10, %r8, 3;
	add.u32 	%r10, %r10, %r11;
	setp.ge.u32 	%p1, %r10, %r1;
	@%p1 bra 	Q8CR_END;
	mul.wide.u32 	%rd20, %r10, %r2;
	add.s64 	%rd20, %rd1, %rd20;
	shr.u32 	%r20, %r2, 6;
	mul.wide.u32 	%rd21, %r10, %r20;
	shl.b64 	%rd21, %rd21, 1;
	add.s64 	%rd22, %rd2, %rd21;
	add.s64 	%rd23, %rd3, %rd21;
	shr.u32 	%r21, %r2, 4;
	mov.u32 	%r_magic, 0x4B000000;
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r40, %r12;
Q8CR_LOOPU:
	add.u32 	%r41, %r40, 32;
	setp.ge.u32 	%p10, %r41, %r21;
	@%p10 bra 	Q8CR_TAIL;
	mul.wide.u32 	%rd_a0, %r40, 16;
	add.s64 	%rd_a0, %rd20, %rd_a0;
	ld.global.nc.v4.u32 	{%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3}, [%rd_a0];
	shr.u32 	%r_g0, %r40, 2;
	mul.wide.u32 	%rd_b0, %r_g0, 2;
	add.s64 	%rd_c0, %rd22, %rd_b0;
	ld.global.nc.u16 	%rs_s0, [%rd_c0];
	add.s64 	%rd_c0, %rd23, %rd_b0;
	ld.global.nc.u16 	%rs_b0, [%rd_c0];
	mul.wide.u32 	%rd_d0, %r40, 64;
	add.s64 	%rd_d0, %rd4, %rd_d0;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd_d0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd_d0+16];
	ld.global.nc.v4.f32 	{%f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11}, [%rd_d0+32];
	ld.global.nc.v4.f32 	{%f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15}, [%rd_d0+48];
	add.u32 	%r42, %r40, 32;
	mul.wide.u32 	%rd_a1, %r42, 16;
	add.s64 	%rd_a1, %rd20, %rd_a1;
	ld.global.nc.v4.u32 	{%r_w1_0, %r_w1_1, %r_w1_2, %r_w1_3}, [%rd_a1];
	shr.u32 	%r_g1, %r42, 2;
	mul.wide.u32 	%rd_b1, %r_g1, 2;
	add.s64 	%rd_c1, %rd22, %rd_b1;
	ld.global.nc.u16 	%rs_s1, [%rd_c1];
	add.s64 	%rd_c1, %rd23, %rd_b1;
	ld.global.nc.u16 	%rs_b1, [%rd_c1];
	mul.wide.u32 	%rd_d1, %r42, 64;
	add.s64 	%rd_d1, %rd4, %rd_d1;
	ld.global.nc.v4.f32 	{%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3}, [%rd_d1];
	ld.global.nc.v4.f32 	{%f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7}, [%rd_d1+16];
	ld.global.nc.v4.f32 	{%f_x1_8, %f_x1_9, %f_x1_10, %f_x1_11}, [%rd_d1+32];
	ld.global.nc.v4.f32 	{%f_x1_12, %f_x1_13, %f_x1_14, %f_x1_15}, [%rd_d1+48];
	mov.f32 	%f_dot0, 0f00000000;
	mov.f32 	%f_sx0, 0f00000000;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_0, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_0;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_1, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_1;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_2, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_2;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_3, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_3;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_4, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_4;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_5, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_5;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_6, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_6;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_7, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_7;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_8, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_8;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_9, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_9;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_10, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_10;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_11, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_11;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_12, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_12;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_13, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_13;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_14, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_14;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_15, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_15;
	cvt.u32.u16 	%r_t0, %rs_s0;
	shl.b32 	%r_t0, %r_t0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_dot0, %f1;
	cvt.u32.u16 	%r_t0, %rs_b0;
	shl.b32 	%r_t0, %r_t0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_sx0, %f1;
	mov.f32 	%f_dot1, 0f00000000;
	mov.f32 	%f_sx1, 0f00000000;
	prmt.b32 	%r_t1, %r_w1_0, %r_magic, 30016;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_0, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_0;
	prmt.b32 	%r_t1, %r_w1_0, %r_magic, 30017;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_1, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_1;
	prmt.b32 	%r_t1, %r_w1_0, %r_magic, 30018;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_2, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_2;
	prmt.b32 	%r_t1, %r_w1_0, %r_magic, 30019;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_3, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_3;
	prmt.b32 	%r_t1, %r_w1_1, %r_magic, 30016;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_4, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_4;
	prmt.b32 	%r_t1, %r_w1_1, %r_magic, 30017;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_5, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_5;
	prmt.b32 	%r_t1, %r_w1_1, %r_magic, 30018;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_6, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_6;
	prmt.b32 	%r_t1, %r_w1_1, %r_magic, 30019;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_7, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_7;
	prmt.b32 	%r_t1, %r_w1_2, %r_magic, 30016;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_8, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_8;
	prmt.b32 	%r_t1, %r_w1_2, %r_magic, 30017;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_9, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_9;
	prmt.b32 	%r_t1, %r_w1_2, %r_magic, 30018;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_10, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_10;
	prmt.b32 	%r_t1, %r_w1_2, %r_magic, 30019;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_11, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_11;
	prmt.b32 	%r_t1, %r_w1_3, %r_magic, 30016;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_12, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_12;
	prmt.b32 	%r_t1, %r_w1_3, %r_magic, 30017;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_13, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_13;
	prmt.b32 	%r_t1, %r_w1_3, %r_magic, 30018;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_14, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_14;
	prmt.b32 	%r_t1, %r_w1_3, %r_magic, 30019;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_15, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_15;
	cvt.u32.u16 	%r_t1, %rs_s1;
	shl.b32 	%r_t1, %r_t1, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_dot1, %f1;
	cvt.u32.u16 	%r_t1, %rs_b1;
	shl.b32 	%r_t1, %r_t1, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_sx1, %f1;
	add.u32 	%r40, %r40, 64;
	bra 	Q8CR_LOOPU;
Q8CR_TAIL:
	setp.ge.u32 	%p10, %r40, %r21;
	@%p10 bra 	Q8CR_RED;
	mul.wide.u32 	%rd_a0, %r40, 16;
	add.s64 	%rd_a0, %rd20, %rd_a0;
	ld.global.nc.v4.u32 	{%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3}, [%rd_a0];
	shr.u32 	%r_g0, %r40, 2;
	mul.wide.u32 	%rd_b0, %r_g0, 2;
	add.s64 	%rd_c0, %rd22, %rd_b0;
	ld.global.nc.u16 	%rs_s0, [%rd_c0];
	add.s64 	%rd_c0, %rd23, %rd_b0;
	ld.global.nc.u16 	%rs_b0, [%rd_c0];
	mul.wide.u32 	%rd_d0, %r40, 64;
	add.s64 	%rd_d0, %rd4, %rd_d0;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd_d0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd_d0+16];
	ld.global.nc.v4.f32 	{%f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11}, [%rd_d0+32];
	ld.global.nc.v4.f32 	{%f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15}, [%rd_d0+48];
	mov.f32 	%f_dot0, 0f00000000;
	mov.f32 	%f_sx0, 0f00000000;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_0, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_0;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_1, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_1;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_2, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_2;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_3, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_3;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_4, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_4;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_5, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_5;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_6, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_6;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_7, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_7;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_8, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_8;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_9, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_9;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_10, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_10;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_11, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_11;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_12, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_12;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_13, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_13;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_14, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_14;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_15, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_15;
	cvt.u32.u16 	%r_t0, %rs_s0;
	shl.b32 	%r_t0, %r_t0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_dot0, %f1;
	cvt.u32.u16 	%r_t0, %rs_b0;
	shl.b32 	%r_t0, %r_t0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_sx0, %f1;
	add.u32 	%r40, %r40, 32;
	bra 	Q8CR_TAIL;
Q8CR_RED:
	shfl.sync.bfly.b32 	%f2, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f2;
	setp.ne.u32 	%p4, %r12, 0;
	@%p4 bra 	Q8CR_END;
	// the short convolution of channel c = row: window (state rows, oldest first, then y).
	sub.u32 	%r30, %r3, 1;
	mov.f32 	%f10, 0f00000000;
	mov.u32 	%r31, 0;
Q8CR_TAP:
	setp.ge.u32 	%p6, %r31, %r3;
	@%p6 bra 	Q8CR_TAP_DONE;
	mad.lo.u32 	%r32, %r31, %r1, %r10;
	mul.wide.u32 	%rd32, %r32, 4;
	add.s64 	%rd33, %rd5, %rd32;
	ld.global.f32 	%f11, [%rd33];
	mov.f32 	%f12, %f1;
	setp.ge.u32 	%p7, %r31, %r30;
	@%p7 bra 	Q8CR_LAG;
	add.s64 	%rd34, %rd6, %rd32;
	ld.global.f32 	%f12, [%rd34];
Q8CR_LAG:
	fma.rn.f32 	%f10, %f12, %f11, %f10;
	add.u32 	%r31, %r31, 1;
	bra 	Q8CR_TAP;
Q8CR_TAP_DONE:
	add.f32 	%f10, %f10, %f1;
	add.u32 	%r33, %r3, 1;
	cvt.rn.f32.u32 	%f13, %r33;
	sqrt.rn.f32 	%f13, %f13;
	div.rn.f32 	%f13, 0f3F800000, %f13;
	mul.f32 	%f10, %f10, %f13;
	// the history shifts by one and y becomes its newest row.
	setp.eq.u32 	%p6, %r30, 0;
	@%p6 bra 	Q8CR_SHIFT_DONE;
	mov.u32 	%r31, 0;
Q8CR_SHIFT:
	add.u32 	%r34, %r31, 1;
	setp.ge.u32 	%p7, %r34, %r30;
	@%p7 bra 	Q8CR_SHIFT_LAST;
	mad.lo.u32 	%r35, %r34, %r1, %r10;
	mul.wide.u32 	%rd35, %r35, 4;
	add.s64 	%rd35, %rd6, %rd35;
	ld.global.f32 	%f14, [%rd35];
	mad.lo.u32 	%r36, %r31, %r1, %r10;
	mul.wide.u32 	%rd36, %r36, 4;
	add.s64 	%rd36, %rd6, %rd36;
	st.global.f32 	[%rd36], %f14;
	mov.u32 	%r31, %r34;
	bra 	Q8CR_SHIFT;
Q8CR_SHIFT_LAST:
	mad.lo.u32 	%r36, %r31, %r1, %r10;
	mul.wide.u32 	%rd36, %r36, 4;
	add.s64 	%rd36, %rd6, %rd36;
	st.global.f32 	[%rd36], %f1;
Q8CR_SHIFT_DONE:
	// the residual: arena[new] = (add ? arena[part] : 0) + out.
	setp.eq.u32 	%p6, %r6, 0;
	@%p6 bra 	Q8CR_STORE;
	mad.lo.u32 	%r37, %r4, %r1, %r10;
	mul.wide.u32 	%rd37, %r37, 4;
	add.s64 	%rd37, %rd7, %rd37;
	ld.global.f32 	%f15, [%rd37];
	add.f32 	%f10, %f15, %f10;
Q8CR_STORE:
	mad.lo.u32 	%r38, %r5, %r1, %r10;
	mul.wide.u32 	%rd38, %r38, 4;
	add.s64 	%rd38, %rd7, %rd38;
	st.global.f32 	[%rd38], %f10;
Q8CR_END:
	ret;
}

// bf16_gemv_conv_res_f32(w, x, conv, state, arena, rows, k, taps, part, new, add): the output projection with its short
// convolution and residual: y_r = sum_c W[r][c] x[c] as bf16_gemv3_f32 computes a row (one
// warp a row, 128-bit loads, shuffle reduction), then lane 0 runs channel r's fixed causal
// convolution (short_conv_f32 with fixed taps: out = (sum_t window[t] conv[t][r] + y_r) /
// sqrt(taps + 1), the window the taps - 1 state rows then y_r; the state shifts and y_r
// becomes its newest row) and writes arena[new][r] = (add ? arena[part][r] : 0) + out
// (rows = hidden). A warp past rows returns at once.
.visible .entry bf16_gemv_conv_res_f32(
	.param .u64 bf16cr_w,
	.param .u64 bf16cr_x,
	.param .u64 bf16cr_conv,
	.param .u64 bf16cr_state,
	.param .u64 bf16cr_arena,
	.param .u32 bf16cr_rows,
	.param .u32 bf16cr_k,
	.param .u32 bf16cr_taps,
	.param .u32 bf16cr_part,
	.param .u32 bf16cr_new,
	.param .u32 bf16cr_add
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<64>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<40>;
	.reg .b32 	%r_magic, %r_sc;
	.reg .b32 	%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3, %r_g0, %r_t0;
	.reg .b16 	%rs_s0, %rs_b0;
	.reg .b64 	%rd_a0, %rd_b0, %rd_c0, %rd_d0;
	.reg .f32 	%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3, %f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7, %f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11, %f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15, %f_dot0, %f_sx0, %f_q0;
	.reg .b32 	%r_w1_0, %r_w1_1, %r_w1_2, %r_w1_3, %r_g1, %r_t1;
	.reg .b16 	%rs_s1, %rs_b1;
	.reg .b64 	%rd_a1, %rd_b1, %rd_c1, %rd_d1;
	.reg .f32 	%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3, %f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7, %f_x1_8, %f_x1_9, %f_x1_10, %f_x1_11, %f_x1_12, %f_x1_13, %f_x1_14, %f_x1_15, %f_dot1, %f_sx1, %f_q1;

	ld.param.u64 	%rd1, [bf16cr_w];
	cvta.to.global.u64 	%rd1, %rd1;
	ld.param.u64 	%rd2, [bf16cr_x];
	cvta.to.global.u64 	%rd2, %rd2;
	ld.param.u64 	%rd3, [bf16cr_conv];
	cvta.to.global.u64 	%rd3, %rd3;
	ld.param.u64 	%rd4, [bf16cr_state];
	cvta.to.global.u64 	%rd4, %rd4;
	ld.param.u64 	%rd5, [bf16cr_arena];
	cvta.to.global.u64 	%rd5, %rd5;
	ld.param.u32 	%r1, [bf16cr_rows];
	ld.param.u32 	%r2, [bf16cr_k];
	ld.param.u32 	%r3, [bf16cr_taps];
	ld.param.u32 	%r4, [bf16cr_part];
	ld.param.u32 	%r5, [bf16cr_new];
	ld.param.u32 	%r6, [bf16cr_add];
	mov.u32 	%r8, %ctaid.x;
	mov.u32 	%r9, %tid.x;
	shr.u32 	%r11, %r9, 5;
	and.b32 	%r12, %r9, 31;
	shl.b32 	%r10, %r8, 3;
	add.u32 	%r10, %r10, %r11;
	setp.ge.u32 	%p1, %r10, %r1;
	@%p1 bra 	BF16CR_END;
	mul.wide.u32 	%rd20, %r10, %r2;
	shl.b64 	%rd20, %rd20, 1;
	add.s64 	%rd20, %rd1, %rd20;
	shr.u32 	%r21, %r2, 3;
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r40, %r12;
BF16CR_LOOPU:
	add.u32 	%r41, %r40, 32;
	setp.ge.u32 	%p10, %r41, %r21;
	@%p10 bra 	BF16CR_TAIL;
	mul.wide.u32 	%rd_a0, %r40, 16;
	add.s64 	%rd_a0, %rd20, %rd_a0;
	ld.global.nc.v4.u32 	{%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3}, [%rd_a0];
	mul.wide.u32 	%rd_d0, %r40, 32;
	add.s64 	%rd_d0, %rd2, %rd_d0;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd_d0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd_d0+16];
	add.u32 	%r42, %r40, 32;
	mul.wide.u32 	%rd_a1, %r42, 16;
	add.s64 	%rd_a1, %rd20, %rd_a1;
	ld.global.nc.v4.u32 	{%r_w1_0, %r_w1_1, %r_w1_2, %r_w1_3}, [%rd_a1];
	mul.wide.u32 	%rd_d1, %r42, 32;
	add.s64 	%rd_d1, %rd2, %rd_d1;
	ld.global.nc.v4.f32 	{%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3}, [%rd_d1];
	ld.global.nc.v4.f32 	{%f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7}, [%rd_d1+16];
	shl.b32 	%r_t0, %r_w0_0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_0, %f1;
	and.b32 	%r_t0, %r_w0_0, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_1, %f1;
	shl.b32 	%r_t0, %r_w0_1, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_2, %f1;
	and.b32 	%r_t0, %r_w0_1, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_3, %f1;
	shl.b32 	%r_t0, %r_w0_2, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_4, %f1;
	and.b32 	%r_t0, %r_w0_2, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_5, %f1;
	shl.b32 	%r_t0, %r_w0_3, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_6, %f1;
	and.b32 	%r_t0, %r_w0_3, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_7, %f1;
	shl.b32 	%r_t1, %r_w1_0, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_0, %f1;
	and.b32 	%r_t1, %r_w1_0, -65536;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_1, %f1;
	shl.b32 	%r_t1, %r_w1_1, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_2, %f1;
	and.b32 	%r_t1, %r_w1_1, -65536;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_3, %f1;
	shl.b32 	%r_t1, %r_w1_2, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_4, %f1;
	and.b32 	%r_t1, %r_w1_2, -65536;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_5, %f1;
	shl.b32 	%r_t1, %r_w1_3, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_6, %f1;
	and.b32 	%r_t1, %r_w1_3, -65536;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_7, %f1;
	add.u32 	%r40, %r40, 64;
	bra 	BF16CR_LOOPU;
BF16CR_TAIL:
	setp.ge.u32 	%p10, %r40, %r21;
	@%p10 bra 	BF16CR_RED;
	mul.wide.u32 	%rd_a0, %r40, 16;
	add.s64 	%rd_a0, %rd20, %rd_a0;
	ld.global.nc.v4.u32 	{%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3}, [%rd_a0];
	mul.wide.u32 	%rd_d0, %r40, 32;
	add.s64 	%rd_d0, %rd2, %rd_d0;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd_d0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd_d0+16];
	shl.b32 	%r_t0, %r_w0_0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_0, %f1;
	and.b32 	%r_t0, %r_w0_0, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_1, %f1;
	shl.b32 	%r_t0, %r_w0_1, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_2, %f1;
	and.b32 	%r_t0, %r_w0_1, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_3, %f1;
	shl.b32 	%r_t0, %r_w0_2, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_4, %f1;
	and.b32 	%r_t0, %r_w0_2, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_5, %f1;
	shl.b32 	%r_t0, %r_w0_3, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_6, %f1;
	and.b32 	%r_t0, %r_w0_3, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_7, %f1;
	add.u32 	%r40, %r40, 32;
	bra 	BF16CR_TAIL;
BF16CR_RED:
	shfl.sync.bfly.b32 	%f2, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f2;
	setp.ne.u32 	%p4, %r12, 0;
	@%p4 bra 	BF16CR_END;
	// the short convolution of channel c = row: window (state rows, oldest first, then y).
	sub.u32 	%r30, %r3, 1;
	mov.f32 	%f10, 0f00000000;
	mov.u32 	%r31, 0;
BF16CR_TAP:
	setp.ge.u32 	%p6, %r31, %r3;
	@%p6 bra 	BF16CR_TAP_DONE;
	mad.lo.u32 	%r32, %r31, %r1, %r10;
	mul.wide.u32 	%rd32, %r32, 4;
	add.s64 	%rd33, %rd3, %rd32;
	ld.global.f32 	%f11, [%rd33];
	mov.f32 	%f12, %f1;
	setp.ge.u32 	%p7, %r31, %r30;
	@%p7 bra 	BF16CR_LAG;
	add.s64 	%rd34, %rd4, %rd32;
	ld.global.f32 	%f12, [%rd34];
BF16CR_LAG:
	fma.rn.f32 	%f10, %f12, %f11, %f10;
	add.u32 	%r31, %r31, 1;
	bra 	BF16CR_TAP;
BF16CR_TAP_DONE:
	add.f32 	%f10, %f10, %f1;
	add.u32 	%r33, %r3, 1;
	cvt.rn.f32.u32 	%f13, %r33;
	sqrt.rn.f32 	%f13, %f13;
	div.rn.f32 	%f13, 0f3F800000, %f13;
	mul.f32 	%f10, %f10, %f13;
	// the history shifts by one and y becomes its newest row.
	setp.eq.u32 	%p6, %r30, 0;
	@%p6 bra 	BF16CR_SHIFT_DONE;
	mov.u32 	%r31, 0;
BF16CR_SHIFT:
	add.u32 	%r34, %r31, 1;
	setp.ge.u32 	%p7, %r34, %r30;
	@%p7 bra 	BF16CR_SHIFT_LAST;
	mad.lo.u32 	%r35, %r34, %r1, %r10;
	mul.wide.u32 	%rd35, %r35, 4;
	add.s64 	%rd35, %rd4, %rd35;
	ld.global.f32 	%f14, [%rd35];
	mad.lo.u32 	%r36, %r31, %r1, %r10;
	mul.wide.u32 	%rd36, %r36, 4;
	add.s64 	%rd36, %rd4, %rd36;
	st.global.f32 	[%rd36], %f14;
	mov.u32 	%r31, %r34;
	bra 	BF16CR_SHIFT;
BF16CR_SHIFT_LAST:
	mad.lo.u32 	%r36, %r31, %r1, %r10;
	mul.wide.u32 	%rd36, %r36, 4;
	add.s64 	%rd36, %rd4, %rd36;
	st.global.f32 	[%rd36], %f1;
BF16CR_SHIFT_DONE:
	// the residual: arena[new] = (add ? arena[part] : 0) + out.
	setp.eq.u32 	%p6, %r6, 0;
	@%p6 bra 	BF16CR_STORE;
	mad.lo.u32 	%r37, %r4, %r1, %r10;
	mul.wide.u32 	%rd37, %r37, 4;
	add.s64 	%rd37, %rd5, %rd37;
	ld.global.f32 	%f15, [%rd37];
	add.f32 	%f10, %f15, %f10;
BF16CR_STORE:
	mad.lo.u32 	%r38, %r5, %r1, %r10;
	mul.wide.u32 	%rd38, %r38, 4;
	add.s64 	%rd38, %rd5, %rd38;
	st.global.f32 	[%rd38], %f10;
BF16CR_END:
	ret;
}

// moe_q3_w13_situ_f32(qw, sb, indices, x, act, experts, ffn, k, top_k, gate_cap, up_cap): the routed
// experts' gate and up rows and their activation in one launch, over a q3_g128 w13 bank in
// Phase 6's layout ([experts, 2 ffn, k / 128, 12] words, each expert's gate rows first, and
// [experts, 2 ffn, k / 128] scale words: bf16 scale low, bf16 bias high, w = scale * q + bias).
// Grid (ceil(ffn / 8), top_k), block 256: warp w of block (b, s) takes row r = 8 b + w of expert
// e = indices[s]'s gate and up halves (rows r and ffn + r) over the shared x (k floats). Lane l
// takes the 16 weights 16 (l % 8) .. of group 4 t + l / 8 at step t: one word of low bits, half a word of third bits
// and one scale word a row, x as four 128-bit loads shared by both rows. Each weight is the
// float 1 + q / 8 (rotations, lop3 and prmt: no conversion instruction) less 1, exactly q / 8,
// so a group adds 8 scale A + bias X with A = sum (q / 8) x and X = sum x. The two sums are
// shuffle reductions; lane 0 writes act[s * ffn + r] = softcap(g, gate_cap) sigmoid(g)
// softcap(u, up_cap) (situ_act_f32's formula, score 1). An e past experts writes 0. A block or
// warp past ffn or top_k returns at once; bank offsets are 64-bit.
.visible .entry moe_q3_w13_situ_f32(
	.param .u64 m3w13_qw,
	.param .u64 m3w13_sb,
	.param .u64 m3w13_indices,
	.param .u64 m3w13_x,
	.param .u64 m3w13_act,
	.param .u32 m3w13_experts,
	.param .u32 m3w13_ffn,
	.param .u32 m3w13_k,
	.param .u32 m3w13_top_k,
	.param .f32 m3w13_gate_cap,
	.param .f32 m3w13_up_cap
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<80>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<48>;
	.reg .b32 	%r_k3f, %r_hb, %r_sc;
	.reg .b32 	%r_lo0, %r_hi0, %r_hs0, %r_fl0, %r_sc0;
	.reg .f32 	%f_fl0, %f_s0, %f_b0, %f_g0, %f_A0, %f_B0, %f_X0;
	.reg .f32 	%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3, %f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7, %f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11, %f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15;
	.reg .b32 	%r_wa0, %r_ha0, %r_sa0, %r_wb0, %r_hb0, %r_sb0;
	.reg .b32 	%r_lo1, %r_hi1, %r_hs1, %r_fl1, %r_sc1;
	.reg .f32 	%f_fl1, %f_s1, %f_b1, %f_g1, %f_A1, %f_B1, %f_X1;
	.reg .f32 	%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3, %f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7, %f_x1_8, %f_x1_9, %f_x1_10, %f_x1_11, %f_x1_12, %f_x1_13, %f_x1_14, %f_x1_15;
	.reg .b32 	%r_wa1, %r_ha1, %r_sa1, %r_wb1, %r_hb1, %r_sb1;

	ld.param.u64 	%rd1, [m3w13_qw];
	ld.param.u64 	%rd2, [m3w13_sb];
	ld.param.u64 	%rd3, [m3w13_indices];
	ld.param.u64 	%rd4, [m3w13_x];
	ld.param.u64 	%rd5, [m3w13_act];
	ld.param.u32 	%r1, [m3w13_experts];
	ld.param.u32 	%r2, [m3w13_ffn];
	ld.param.u32 	%r3, [m3w13_k];
	ld.param.u32 	%r4, [m3w13_top_k];
	ld.param.f32 	%f40, [m3w13_gate_cap];
	ld.param.f32 	%f41, [m3w13_up_cap];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	mov.u32 	%r5, %ctaid.x;
	mov.u32 	%r6, %ctaid.y;
	setp.ge.u32 	%p1, %r6, %r4;
	@%p1 bra 	M3W13_END;
	mov.u32 	%r7, %tid.x;
	shr.u32 	%r8, %r7, 5;
	and.b32 	%r9, %r7, 31;
	shl.b32 	%r10, %r5, 3;
	add.u32 	%r10, %r10, %r8;
	setp.ge.u32 	%p1, %r10, %r2;
	@%p1 bra 	M3W13_END;
	// e = indices[s].
	mul.wide.u32 	%rd6, %r6, 4;
	add.s64 	%rd6, %rd3, %rd6;
	ld.global.u32 	%r11, [%rd6];
	mov.f32 	%f1, 0f00000000;
	mov.f32 	%f2, 0f00000000;
	setp.ge.u32 	%p2, %r11, %r1;
	@%p2 bra 	M3W13_REDUCE;
	// G groups a row; the gate row e * 2 ffn + r and the up row ffn beyond it.
	shr.u32 	%r12, %r3, 7;
	shl.b32 	%r13, %r2, 1;
	mul.wide.u32 	%rd7, %r11, %r13;
	cvt.u64.u32 	%rd8, %r10;
	add.s64 	%rd7, %rd7, %rd8;
	cvt.u64.u32 	%rd9, %r12;
	mul.lo.u64 	%rd10, %rd7, %rd9;
	cvt.u64.u32 	%rd11, %r2;
	mul.lo.u64 	%rd12, %rd11, %rd9;
	// gate: qw + row G 12 4, sb + row G 4; up: + ffn G words.
	mul.lo.u64 	%rd13, %rd10, 48;
	add.s64 	%rd13, %rd1, %rd13;
	mul.lo.u64 	%rd14, %rd12, 48;
	add.s64 	%rd14, %rd13, %rd14;
	shl.b64 	%rd15, %rd10, 2;
	add.s64 	%rd15, %rd2, %rd15;
	shl.b64 	%rd16, %rd12, 2;
	add.s64 	%rd16, %rd15, %rd16;
	// this lane: gi = l / 8 (group in the step), sub = l % 8.
	shr.u32 	%r14, %r9, 3;
	and.b32 	%r15, %r9, 7;
	// third-bit rotation base: 6 - 4 (sub % 2), the quad subtracted per quad.
	and.b32 	%r16, %r15, 1;
	shl.b32 	%r16, %r16, 2;
	mov.u32 	%r17, 6;
	sub.u32 	%r_hb, %r17, %r16;
	add.u32 	%r_hb, %r_hb, 32;
	mov.u32 	%r_k3f, 0x3F000000;
	// word offsets in a group: low sub, high 8 + sub / 2.
	shl.b32 	%r18, %r15, 2;
	shr.u32 	%r19, %r15, 1;
	add.u32 	%r19, %r19, 8;
	shl.b32 	%r19, %r19, 2;
	mov.f32 	%f_A0, 0f00000000;
	mov.u32 	%r20, %r14;
M3W13_STEP:
	setp.ge.u32 	%p3, %r20, %r12;
	@%p3 bra 	M3W13_REDUCE;
	// group g = %r20: word base g 12 4, scale word g 4, x at g 512 + sub 64.
	mul.wide.u32 	%rd17, %r20, 48;
	add.s64 	%rd18, %rd13, %rd17;
	add.s64 	%rd19, %rd14, %rd17;
	cvt.u64.u32 	%rd20, %r18;
	add.s64 	%rd21, %rd18, %rd20;
	ld.global.nc.u32 	%r_wa0, [%rd21];
	add.s64 	%rd22, %rd19, %rd20;
	ld.global.nc.u32 	%r_wb0, [%rd22];
	cvt.u64.u32 	%rd20, %r19;
	add.s64 	%rd21, %rd18, %rd20;
	ld.global.nc.u32 	%r_ha0, [%rd21];
	add.s64 	%rd22, %rd19, %rd20;
	ld.global.nc.u32 	%r_hb0, [%rd22];
	mul.wide.u32 	%rd23, %r20, 4;
	add.s64 	%rd24, %rd15, %rd23;
	ld.global.nc.u32 	%r_sa0, [%rd24];
	add.s64 	%rd25, %rd16, %rd23;
	ld.global.nc.u32 	%r_sb0, [%rd25];
	mul.wide.u32 	%rd26, %r20, 512;
	mul.wide.u32 	%rd27, %r15, 64;
	add.s64 	%rd26, %rd26, %rd27;
	add.s64 	%rd26, %rd4, %rd26;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd26+0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd26+16];
	ld.global.nc.v4.f32 	{%f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11}, [%rd26+32];
	ld.global.nc.v4.f32 	{%f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15}, [%rd26+48];
	add.f32 	%f_X0, %f_x0_0, %f_x0_1;
	add.f32 	%f_X0, %f_X0, %f_x0_2;
	add.f32 	%f_X0, %f_X0, %f_x0_3;
	add.f32 	%f_X0, %f_X0, %f_x0_4;
	add.f32 	%f_X0, %f_X0, %f_x0_5;
	add.f32 	%f_X0, %f_X0, %f_x0_6;
	add.f32 	%f_X0, %f_X0, %f_x0_7;
	add.f32 	%f_X0, %f_X0, %f_x0_8;
	add.f32 	%f_X0, %f_X0, %f_x0_9;
	add.f32 	%f_X0, %f_X0, %f_x0_10;
	add.f32 	%f_X0, %f_X0, %f_x0_11;
	add.f32 	%f_X0, %f_X0, %f_x0_12;
	add.f32 	%f_X0, %f_X0, %f_x0_13;
	add.f32 	%f_X0, %f_X0, %f_x0_14;
	add.f32 	%f_X0, %f_X0, %f_x0_15;
	mov.f32 	%f_A0, 0f00000000;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 4;
	sub.u32 	%r_hs0, %r_hb, 0;
	shf.l.wrap.b32 	%r_hi0, %r_ha0, %r_ha0, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_0, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_1, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_2, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_3, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 2;
	sub.u32 	%r_hs0, %r_hb, 1;
	shf.l.wrap.b32 	%r_hi0, %r_ha0, %r_ha0, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_4, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_5, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_6, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_7, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 0;
	sub.u32 	%r_hs0, %r_hb, 2;
	shf.l.wrap.b32 	%r_hi0, %r_ha0, %r_ha0, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_8, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_9, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_10, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_11, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 30;
	sub.u32 	%r_hs0, %r_hb, 3;
	shf.l.wrap.b32 	%r_hi0, %r_ha0, %r_ha0, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_12, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_13, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_14, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_15, %f_A0;
	shl.b32 	%r_sc0, %r_sa0, 16;
	mov.b32 	%f_s0, %r_sc0;
	and.b32 	%r_sc0, %r_sa0, -65536;
	mov.b32 	%f_b0, %r_sc0;
	mul.f32 	%f_s0, %f_s0, 0f41000000;
	fma.rn.f32 	%f1, %f_s0, %f_A0, %f1;
	fma.rn.f32 	%f1, %f_b0, %f_X0, %f1;
	mov.f32 	%f_A0, 0f00000000;
	shf.l.wrap.b32 	%r_lo0, %r_wb0, %r_wb0, 4;
	sub.u32 	%r_hs0, %r_hb, 0;
	shf.l.wrap.b32 	%r_hi0, %r_hb0, %r_hb0, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_0, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_1, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_2, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_3, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wb0, %r_wb0, 2;
	sub.u32 	%r_hs0, %r_hb, 1;
	shf.l.wrap.b32 	%r_hi0, %r_hb0, %r_hb0, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_4, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_5, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_6, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_7, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wb0, %r_wb0, 0;
	sub.u32 	%r_hs0, %r_hb, 2;
	shf.l.wrap.b32 	%r_hi0, %r_hb0, %r_hb0, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_8, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_9, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_10, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_11, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wb0, %r_wb0, 30;
	sub.u32 	%r_hs0, %r_hb, 3;
	shf.l.wrap.b32 	%r_hi0, %r_hb0, %r_hb0, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_12, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_13, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_14, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_15, %f_A0;
	shl.b32 	%r_sc0, %r_sb0, 16;
	mov.b32 	%f_s0, %r_sc0;
	and.b32 	%r_sc0, %r_sb0, -65536;
	mov.b32 	%f_b0, %r_sc0;
	mul.f32 	%f_s0, %f_s0, 0f41000000;
	fma.rn.f32 	%f2, %f_s0, %f_A0, %f2;
	fma.rn.f32 	%f2, %f_b0, %f_X0, %f2;
	add.u32 	%r20, %r20, 4;
	bra 	M3W13_STEP;
M3W13_REDUCE:
	shfl.sync.bfly.b32 	%f3, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f3;
	shfl.sync.bfly.b32 	%f3, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f3;
	shfl.sync.bfly.b32 	%f3, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f3;
	shfl.sync.bfly.b32 	%f3, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f3;
	shfl.sync.bfly.b32 	%f3, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f3;
	shfl.sync.bfly.b32 	%f3, %f2, 16, 31, -1;
	add.f32 	%f2, %f2, %f3;
	shfl.sync.bfly.b32 	%f3, %f2, 8, 31, -1;
	add.f32 	%f2, %f2, %f3;
	shfl.sync.bfly.b32 	%f3, %f2, 4, 31, -1;
	add.f32 	%f2, %f2, %f3;
	shfl.sync.bfly.b32 	%f3, %f2, 2, 31, -1;
	add.f32 	%f2, %f2, %f3;
	shfl.sync.bfly.b32 	%f3, %f2, 1, 31, -1;
	add.f32 	%f2, %f2, %f3;
	setp.ne.u32 	%p4, %r9, 0;
	@%p4 bra 	M3W13_END;
	mov.f32 	%f20, 0f00000000;
	@%p2 bra 	M3W13_STORE;
	// situ: softcap(g) sigmoid(g) softcap(u), as situ_act_f32.
	mul.f32 	%f4, %f1, 0fBFB8AA3B;
	ex2.approx.ftz.f32 	%f5, %f4;
	add.f32 	%f6, %f5, 0f3F800000;
	rcp.rn.f32 	%f7, %f6;
	mov.f32 	%f8, %f1;
	setp.gt.f32 	%p5, %f40, 0f00000000;
	@!%p5 bra 	M3W13_GATE_DONE;
	div.rn.f32 	%f9, %f1, %f40;
	mul.f32 	%f9, %f9, 0f4038AA3B;
	ex2.approx.ftz.f32 	%f9, %f9;
	add.f32 	%f9, %f9, 0f3F800000;
	div.rn.f32 	%f10, 0f40000000, %f9;
	sub.f32 	%f10, 0f3F800000, %f10;
	mul.f32 	%f8, %f10, %f40;
M3W13_GATE_DONE:
	mov.f32 	%f11, %f2;
	setp.gt.f32 	%p6, %f41, 0f00000000;
	@!%p6 bra 	M3W13_UP_DONE;
	div.rn.f32 	%f12, %f2, %f41;
	mul.f32 	%f12, %f12, 0f4038AA3B;
	ex2.approx.ftz.f32 	%f12, %f12;
	add.f32 	%f12, %f12, 0f3F800000;
	div.rn.f32 	%f13, 0f40000000, %f12;
	sub.f32 	%f13, 0f3F800000, %f13;
	mul.f32 	%f11, %f13, %f41;
M3W13_UP_DONE:
	mul.f32 	%f20, %f8, %f7;
	mul.f32 	%f20, %f20, %f11;
	mul.f32 	%f20, %f20, 0f3F800000;
M3W13_STORE:
	mad.lo.u32 	%r21, %r6, %r2, %r10;
	mul.wide.u32 	%rd28, %r21, 4;
	add.s64 	%rd28, %rd5, %rd28;
	st.global.f32 	[%rd28], %f20;
M3W13_END:
	ret;
}

// moe_q2_w13_situ_f32(qw, sb, indices, x, act, experts, ffn, k, top_k, gate_cap, up_cap): the routed
// experts' gate and up rows and their activation in one launch, over a q2_g128 w13 bank in
// Phase 6's layout ([experts, 2 ffn, k / 128, 8] words, each expert's gate rows first, and
// [experts, 2 ffn, k / 128] scale words: bf16 scale low, bf16 bias high, w = scale * q + bias).
// Grid (ceil(ffn / 8), top_k), block 256: warp w of block (b, s) takes row r = 8 b + w of expert
// e = indices[s]'s gate and up halves (rows r and ffn + r) over the shared x (k floats). Lane l
// takes the 16 weights 16 (l % 8) .. of group 4 t + l / 8 at step t: one word of low bits
// and one scale word a row, x as four 128-bit loads shared by both rows. Each weight is the
// float 1 + q / 8 (rotations, lop3 and prmt: no conversion instruction) less 1, exactly q / 8,
// so a group adds 8 scale A + bias X with A = sum (q / 8) x and X = sum x. The two sums are
// shuffle reductions; lane 0 writes act[s * ffn + r] = softcap(g, gate_cap) sigmoid(g)
// softcap(u, up_cap) (situ_act_f32's formula, score 1). An e past experts writes 0. A block or
// warp past ffn or top_k returns at once; bank offsets are 64-bit.
.visible .entry moe_q2_w13_situ_f32(
	.param .u64 m2w13_qw,
	.param .u64 m2w13_sb,
	.param .u64 m2w13_indices,
	.param .u64 m2w13_x,
	.param .u64 m2w13_act,
	.param .u32 m2w13_experts,
	.param .u32 m2w13_ffn,
	.param .u32 m2w13_k,
	.param .u32 m2w13_top_k,
	.param .f32 m2w13_gate_cap,
	.param .f32 m2w13_up_cap
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<80>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<48>;
	.reg .b32 	%r_k3f, %r_hb, %r_sc;
	.reg .b32 	%r_lo0, %r_hi0, %r_hs0, %r_fl0, %r_sc0;
	.reg .f32 	%f_fl0, %f_s0, %f_b0, %f_g0, %f_A0, %f_B0, %f_X0;
	.reg .f32 	%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3, %f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7, %f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11, %f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15;
	.reg .b32 	%r_wa0, %r_ha0, %r_sa0, %r_wb0, %r_hb0, %r_sb0;
	.reg .b32 	%r_lo1, %r_hi1, %r_hs1, %r_fl1, %r_sc1;
	.reg .f32 	%f_fl1, %f_s1, %f_b1, %f_g1, %f_A1, %f_B1, %f_X1;
	.reg .f32 	%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3, %f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7, %f_x1_8, %f_x1_9, %f_x1_10, %f_x1_11, %f_x1_12, %f_x1_13, %f_x1_14, %f_x1_15;
	.reg .b32 	%r_wa1, %r_ha1, %r_sa1, %r_wb1, %r_hb1, %r_sb1;

	ld.param.u64 	%rd1, [m2w13_qw];
	ld.param.u64 	%rd2, [m2w13_sb];
	ld.param.u64 	%rd3, [m2w13_indices];
	ld.param.u64 	%rd4, [m2w13_x];
	ld.param.u64 	%rd5, [m2w13_act];
	ld.param.u32 	%r1, [m2w13_experts];
	ld.param.u32 	%r2, [m2w13_ffn];
	ld.param.u32 	%r3, [m2w13_k];
	ld.param.u32 	%r4, [m2w13_top_k];
	ld.param.f32 	%f40, [m2w13_gate_cap];
	ld.param.f32 	%f41, [m2w13_up_cap];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	mov.u32 	%r5, %ctaid.x;
	mov.u32 	%r6, %ctaid.y;
	setp.ge.u32 	%p1, %r6, %r4;
	@%p1 bra 	M2W13_END;
	mov.u32 	%r7, %tid.x;
	shr.u32 	%r8, %r7, 5;
	and.b32 	%r9, %r7, 31;
	shl.b32 	%r10, %r5, 3;
	add.u32 	%r10, %r10, %r8;
	setp.ge.u32 	%p1, %r10, %r2;
	@%p1 bra 	M2W13_END;
	// e = indices[s].
	mul.wide.u32 	%rd6, %r6, 4;
	add.s64 	%rd6, %rd3, %rd6;
	ld.global.u32 	%r11, [%rd6];
	mov.f32 	%f1, 0f00000000;
	mov.f32 	%f2, 0f00000000;
	setp.ge.u32 	%p2, %r11, %r1;
	@%p2 bra 	M2W13_REDUCE;
	// G groups a row; the gate row e * 2 ffn + r and the up row ffn beyond it.
	shr.u32 	%r12, %r3, 7;
	shl.b32 	%r13, %r2, 1;
	mul.wide.u32 	%rd7, %r11, %r13;
	cvt.u64.u32 	%rd8, %r10;
	add.s64 	%rd7, %rd7, %rd8;
	cvt.u64.u32 	%rd9, %r12;
	mul.lo.u64 	%rd10, %rd7, %rd9;
	cvt.u64.u32 	%rd11, %r2;
	mul.lo.u64 	%rd12, %rd11, %rd9;
	// gate: qw + row G 8 4, sb + row G 4; up: + ffn G words.
	mul.lo.u64 	%rd13, %rd10, 32;
	add.s64 	%rd13, %rd1, %rd13;
	mul.lo.u64 	%rd14, %rd12, 32;
	add.s64 	%rd14, %rd13, %rd14;
	shl.b64 	%rd15, %rd10, 2;
	add.s64 	%rd15, %rd2, %rd15;
	shl.b64 	%rd16, %rd12, 2;
	add.s64 	%rd16, %rd15, %rd16;
	// this lane: gi = l / 8 (group in the step), sub = l % 8.
	shr.u32 	%r14, %r9, 3;
	and.b32 	%r15, %r9, 7;
	// third-bit rotation base: 6 - 4 (sub % 2), the quad subtracted per quad.
	and.b32 	%r16, %r15, 1;
	shl.b32 	%r16, %r16, 2;
	mov.u32 	%r17, 6;
	sub.u32 	%r_hb, %r17, %r16;
	add.u32 	%r_hb, %r_hb, 32;
	mov.u32 	%r_k3f, 0x3F000000;
	// word offsets in a group: low sub, high 8 + sub / 2.
	shl.b32 	%r18, %r15, 2;
	shr.u32 	%r19, %r15, 1;
	add.u32 	%r19, %r19, 8;
	shl.b32 	%r19, %r19, 2;
	mov.f32 	%f_A0, 0f00000000;
	mov.u32 	%r20, %r14;
M2W13_STEP:
	setp.ge.u32 	%p3, %r20, %r12;
	@%p3 bra 	M2W13_REDUCE;
	// group g = %r20: word base g 8 4, scale word g 4, x at g 512 + sub 64.
	mul.wide.u32 	%rd17, %r20, 32;
	add.s64 	%rd18, %rd13, %rd17;
	add.s64 	%rd19, %rd14, %rd17;
	cvt.u64.u32 	%rd20, %r18;
	add.s64 	%rd21, %rd18, %rd20;
	ld.global.nc.u32 	%r_wa0, [%rd21];
	add.s64 	%rd22, %rd19, %rd20;
	ld.global.nc.u32 	%r_wb0, [%rd22];

	mul.wide.u32 	%rd23, %r20, 4;
	add.s64 	%rd24, %rd15, %rd23;
	ld.global.nc.u32 	%r_sa0, [%rd24];
	add.s64 	%rd25, %rd16, %rd23;
	ld.global.nc.u32 	%r_sb0, [%rd25];
	mul.wide.u32 	%rd26, %r20, 512;
	mul.wide.u32 	%rd27, %r15, 64;
	add.s64 	%rd26, %rd26, %rd27;
	add.s64 	%rd26, %rd4, %rd26;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd26+0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd26+16];
	ld.global.nc.v4.f32 	{%f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11}, [%rd26+32];
	ld.global.nc.v4.f32 	{%f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15}, [%rd26+48];
	add.f32 	%f_X0, %f_x0_0, %f_x0_1;
	add.f32 	%f_X0, %f_X0, %f_x0_2;
	add.f32 	%f_X0, %f_X0, %f_x0_3;
	add.f32 	%f_X0, %f_X0, %f_x0_4;
	add.f32 	%f_X0, %f_X0, %f_x0_5;
	add.f32 	%f_X0, %f_X0, %f_x0_6;
	add.f32 	%f_X0, %f_X0, %f_x0_7;
	add.f32 	%f_X0, %f_X0, %f_x0_8;
	add.f32 	%f_X0, %f_X0, %f_x0_9;
	add.f32 	%f_X0, %f_X0, %f_x0_10;
	add.f32 	%f_X0, %f_X0, %f_x0_11;
	add.f32 	%f_X0, %f_X0, %f_x0_12;
	add.f32 	%f_X0, %f_X0, %f_x0_13;
	add.f32 	%f_X0, %f_X0, %f_x0_14;
	add.f32 	%f_X0, %f_X0, %f_x0_15;
	mov.f32 	%f_A0, 0f00000000;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 4;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_0, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_1, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_2, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_3, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 2;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_4, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_5, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_6, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_7, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 0;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_8, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_9, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_10, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_11, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 30;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_12, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_13, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_14, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_15, %f_A0;
	shl.b32 	%r_sc0, %r_sa0, 16;
	mov.b32 	%f_s0, %r_sc0;
	and.b32 	%r_sc0, %r_sa0, -65536;
	mov.b32 	%f_b0, %r_sc0;
	mul.f32 	%f_s0, %f_s0, 0f41000000;
	fma.rn.f32 	%f1, %f_s0, %f_A0, %f1;
	fma.rn.f32 	%f1, %f_b0, %f_X0, %f1;
	mov.f32 	%f_A0, 0f00000000;
	shf.l.wrap.b32 	%r_lo0, %r_wb0, %r_wb0, 4;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_0, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_1, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_2, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_3, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wb0, %r_wb0, 2;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_4, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_5, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_6, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_7, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wb0, %r_wb0, 0;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_8, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_9, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_10, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_11, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wb0, %r_wb0, 30;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_12, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_13, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_14, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_15, %f_A0;
	shl.b32 	%r_sc0, %r_sb0, 16;
	mov.b32 	%f_s0, %r_sc0;
	and.b32 	%r_sc0, %r_sb0, -65536;
	mov.b32 	%f_b0, %r_sc0;
	mul.f32 	%f_s0, %f_s0, 0f41000000;
	fma.rn.f32 	%f2, %f_s0, %f_A0, %f2;
	fma.rn.f32 	%f2, %f_b0, %f_X0, %f2;
	add.u32 	%r20, %r20, 4;
	bra 	M2W13_STEP;
M2W13_REDUCE:
	shfl.sync.bfly.b32 	%f3, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f3;
	shfl.sync.bfly.b32 	%f3, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f3;
	shfl.sync.bfly.b32 	%f3, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f3;
	shfl.sync.bfly.b32 	%f3, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f3;
	shfl.sync.bfly.b32 	%f3, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f3;
	shfl.sync.bfly.b32 	%f3, %f2, 16, 31, -1;
	add.f32 	%f2, %f2, %f3;
	shfl.sync.bfly.b32 	%f3, %f2, 8, 31, -1;
	add.f32 	%f2, %f2, %f3;
	shfl.sync.bfly.b32 	%f3, %f2, 4, 31, -1;
	add.f32 	%f2, %f2, %f3;
	shfl.sync.bfly.b32 	%f3, %f2, 2, 31, -1;
	add.f32 	%f2, %f2, %f3;
	shfl.sync.bfly.b32 	%f3, %f2, 1, 31, -1;
	add.f32 	%f2, %f2, %f3;
	setp.ne.u32 	%p4, %r9, 0;
	@%p4 bra 	M2W13_END;
	mov.f32 	%f20, 0f00000000;
	@%p2 bra 	M2W13_STORE;
	// situ: softcap(g) sigmoid(g) softcap(u), as situ_act_f32.
	mul.f32 	%f4, %f1, 0fBFB8AA3B;
	ex2.approx.ftz.f32 	%f5, %f4;
	add.f32 	%f6, %f5, 0f3F800000;
	rcp.rn.f32 	%f7, %f6;
	mov.f32 	%f8, %f1;
	setp.gt.f32 	%p5, %f40, 0f00000000;
	@!%p5 bra 	M2W13_GATE_DONE;
	div.rn.f32 	%f9, %f1, %f40;
	mul.f32 	%f9, %f9, 0f4038AA3B;
	ex2.approx.ftz.f32 	%f9, %f9;
	add.f32 	%f9, %f9, 0f3F800000;
	div.rn.f32 	%f10, 0f40000000, %f9;
	sub.f32 	%f10, 0f3F800000, %f10;
	mul.f32 	%f8, %f10, %f40;
M2W13_GATE_DONE:
	mov.f32 	%f11, %f2;
	setp.gt.f32 	%p6, %f41, 0f00000000;
	@!%p6 bra 	M2W13_UP_DONE;
	div.rn.f32 	%f12, %f2, %f41;
	mul.f32 	%f12, %f12, 0f4038AA3B;
	ex2.approx.ftz.f32 	%f12, %f12;
	add.f32 	%f12, %f12, 0f3F800000;
	div.rn.f32 	%f13, 0f40000000, %f12;
	sub.f32 	%f13, 0f3F800000, %f13;
	mul.f32 	%f11, %f13, %f41;
M2W13_UP_DONE:
	mul.f32 	%f20, %f8, %f7;
	mul.f32 	%f20, %f20, %f11;
	mul.f32 	%f20, %f20, 0f3F800000;
M2W13_STORE:
	mad.lo.u32 	%r21, %r6, %r2, %r10;
	mul.wide.u32 	%rd28, %r21, 4;
	add.s64 	%rd28, %rd5, %rd28;
	st.global.f32 	[%rd28], %f20;
M2W13_END:
	ret;
}

// moe_q3_w2_part_f32(qw, sb, indices, weights, act, partial, experts, hidden, ffn): one route's expert
// down rows, weighted, over a q3_g128 w2 bank in Phase 6's layout ([experts, hidden, ffn /
// 128, 12] words and [experts, hidden, ffn / 128] scale words). Grid (ceil(hidden / 32),
// routes), block 256: warp w of block (b, s) takes the 4 output channels c = 32 b + 4 w +
// p of expert e = indices[s], its 32 lanes the rows' groups four at a time (lane l: group 4 t +
// l / 8, weights 16 (l % 8) .., x shared by the 4 rows), each adding 8 scale A + bias X
// against act[s] (A and X as moe_q3_w13_situ_f32's), and lane 0 writes partial[s hidden +
// c] = weights[s] times the shuffle-reduced sum (0 for an e past experts). A warp past hidden
// returns at once, a channel past it loads and writes nothing; bank offsets are 64-bit.
// moe_w2_sum_conv_res_f32 adds the routes.
.visible .entry moe_q3_w2_part_f32(
	.param .u64 m3w2p_qw,
	.param .u64 m3w2p_sb,
	.param .u64 m3w2p_indices,
	.param .u64 m3w2p_weights,
	.param .u64 m3w2p_act,
	.param .u64 m3w2p_partial,
	.param .u32 m3w2p_experts,
	.param .u32 m3w2p_hidden,
	.param .u32 m3w2p_ffn
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<80>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<48>;
	.reg .b32 	%r_k3f, %r_hb, %r_sc;
	.reg .b32 	%r_lo0, %r_hi0, %r_hs0, %r_fl0, %r_sc0;
	.reg .f32 	%f_fl0, %f_s0, %f_b0, %f_g0, %f_A0, %f_B0, %f_X0;
	.reg .f32 	%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3, %f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7, %f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11, %f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15;
	.reg .b32 	%r_wa0, %r_ha0, %r_sa0, %r_wb0, %r_hb0, %r_sb0;
	.reg .b32 	%r_lo1, %r_hi1, %r_hs1, %r_fl1, %r_sc1;
	.reg .f32 	%f_fl1, %f_s1, %f_b1, %f_g1, %f_A1, %f_B1, %f_X1;
	.reg .f32 	%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3, %f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7, %f_x1_8, %f_x1_9, %f_x1_10, %f_x1_11, %f_x1_12, %f_x1_13, %f_x1_14, %f_x1_15;
	.reg .b32 	%r_wa1, %r_ha1, %r_sa1, %r_wb1, %r_hb1, %r_sb1;
	.reg .b32 	%r_lo2, %r_hi2, %r_hs2, %r_fl2, %r_sc2;
	.reg .f32 	%f_fl2, %f_s2, %f_b2, %f_g2, %f_A2, %f_B2, %f_X2;
	.reg .f32 	%f_x2_0, %f_x2_1, %f_x2_2, %f_x2_3, %f_x2_4, %f_x2_5, %f_x2_6, %f_x2_7, %f_x2_8, %f_x2_9, %f_x2_10, %f_x2_11, %f_x2_12, %f_x2_13, %f_x2_14, %f_x2_15;
	.reg .b32 	%r_wa2, %r_ha2, %r_sa2, %r_wb2, %r_hb2, %r_sb2;
	.reg .b32 	%r_lo3, %r_hi3, %r_hs3, %r_fl3, %r_sc3;
	.reg .f32 	%f_fl3, %f_s3, %f_b3, %f_g3, %f_A3, %f_B3, %f_X3;
	.reg .f32 	%f_x3_0, %f_x3_1, %f_x3_2, %f_x3_3, %f_x3_4, %f_x3_5, %f_x3_6, %f_x3_7, %f_x3_8, %f_x3_9, %f_x3_10, %f_x3_11, %f_x3_12, %f_x3_13, %f_x3_14, %f_x3_15;
	.reg .b32 	%r_wa3, %r_ha3, %r_sa3, %r_wb3, %r_hb3, %r_sb3;
	.reg .b32 	%r_c0;
	.reg .b64 	%rd_row0;
	.reg .f32 	%f_acc0;
	.reg .pred 	%p_v0;
	.reg .b64 	%rd_row1;
	.reg .f32 	%f_acc1;
	.reg .pred 	%p_v1;
	.reg .b64 	%rd_row2;
	.reg .f32 	%f_acc2;
	.reg .pred 	%p_v2;
	.reg .b64 	%rd_row3;
	.reg .f32 	%f_acc3;
	.reg .pred 	%p_v3;

	ld.param.u64 	%rd1, [m3w2p_qw];
	ld.param.u64 	%rd2, [m3w2p_sb];
	ld.param.u64 	%rd3, [m3w2p_indices];
	ld.param.u64 	%rd4, [m3w2p_weights];
	ld.param.u64 	%rd5, [m3w2p_act];
	ld.param.u64 	%rd6, [m3w2p_partial];
	ld.param.u32 	%r1, [m3w2p_experts];
	ld.param.u32 	%r2, [m3w2p_hidden];
	ld.param.u32 	%r3, [m3w2p_ffn];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;
	mov.u32 	%r8, %ctaid.x;
	mov.u32 	%r22, %ctaid.y;
	mov.u32 	%r9, %tid.x;
	shr.u32 	%r10, %r9, 5;
	and.b32 	%r11, %r9, 31;
	shl.b32 	%r_c0, %r8, 3;
	add.u32 	%r_c0, %r_c0, %r10;
	mul.lo.u32 	%r_c0, %r_c0, 4;
	setp.ge.u32 	%p1, %r_c0, %r2;
	@%p1 bra 	M3W2P_END;
	setp.ne.u32 	%p5, %r11, 0;
	// G groups a row; lane: gi = l / 8, sub = l % 8.
	shr.u32 	%r13, %r3, 7;
	cvt.u64.u32 	%rd14, %r13;
	shr.u32 	%r15, %r11, 3;
	and.b32 	%r16, %r11, 7;
	and.b32 	%r17, %r16, 1;
	shl.b32 	%r17, %r17, 2;
	mov.u32 	%r18, 6;
	sub.u32 	%r_hb, %r18, %r17;
	add.u32 	%r_hb, %r_hb, 32;
	mov.u32 	%r_k3f, 0x3F000000;
	shl.b32 	%r19, %r16, 2;
	cvt.u64.u32 	%rd30, %r19;
	shr.u32 	%r20, %r16, 1;
	add.u32 	%r20, %r20, 8;
	shl.b32 	%r20, %r20, 2;
	cvt.u64.u32 	%rd31, %r20;
	// e = indices[s], the weight w_s; a route past experts adds nothing.
	mul.wide.u32 	%rd9, %r22, 4;
	add.s64 	%rd10, %rd3, %rd9;
	ld.global.u32 	%r24, [%rd10];
	add.s64 	%rd11, %rd4, %rd9;
	ld.global.f32 	%f30, [%rd11];
	setp.ge.u32 	%p4, %r24, %r1;
	// each channel's row (e, c) at (e hidden + c) G groups.
	add.u32 	%r12, %r_c0, 0;
	setp.lt.u32 	%p_v0, %r12, %r2;
	mul.wide.u32 	%rd12, %r24, %r2;
	cvt.u64.u32 	%rd13, %r12;
	add.s64 	%rd12, %rd12, %rd13;
	mul.lo.u64 	%rd_row0, %rd12, %rd14;
	mov.f32 	%f_acc0, 0f00000000;
	add.u32 	%r12, %r_c0, 1;
	setp.lt.u32 	%p_v1, %r12, %r2;
	mul.wide.u32 	%rd12, %r24, %r2;
	cvt.u64.u32 	%rd13, %r12;
	add.s64 	%rd12, %rd12, %rd13;
	mul.lo.u64 	%rd_row1, %rd12, %rd14;
	mov.f32 	%f_acc1, 0f00000000;
	add.u32 	%r12, %r_c0, 2;
	setp.lt.u32 	%p_v2, %r12, %r2;
	mul.wide.u32 	%rd12, %r24, %r2;
	cvt.u64.u32 	%rd13, %r12;
	add.s64 	%rd12, %rd12, %rd13;
	mul.lo.u64 	%rd_row2, %rd12, %rd14;
	mov.f32 	%f_acc2, 0f00000000;
	add.u32 	%r12, %r_c0, 3;
	setp.lt.u32 	%p_v3, %r12, %r2;
	mul.wide.u32 	%rd12, %r24, %r2;
	cvt.u64.u32 	%rd13, %r12;
	add.s64 	%rd12, %rd12, %rd13;
	mul.lo.u64 	%rd_row3, %rd12, %rd14;
	mov.f32 	%f_acc3, 0f00000000;
	@%p4 bra 	M3W2P_REDUCE;
	// x at act + (s ffn + sub 16) floats.
	mul.lo.u32 	%r25, %r22, %r3;
	shl.b32 	%r26, %r16, 4;
	add.u32 	%r25, %r25, %r26;
	mov.u32 	%r23, %r15;
M3W2P_STEP:
	setp.ge.u32 	%p3, %r23, %r13;
	@%p3 bra 	M3W2P_REDUCE;
	cvt.u64.u32 	%rd28, %r23;
	add.s64 	%rd15, %rd_row0, %rd28;
	mul.lo.u64 	%rd16, %rd15, 48;
	add.s64 	%rd16, %rd1, %rd16;
	add.s64 	%rd18, %rd16, %rd30;
	@%p_v0 ld.global.nc.u32 	%r_wa0, [%rd18];
	add.s64 	%rd18, %rd16, %rd31;
	@%p_v0 ld.global.nc.u32 	%r_ha0, [%rd18];
	shl.b64 	%rd19, %rd15, 2;
	add.s64 	%rd19, %rd2, %rd19;
	@%p_v0 ld.global.nc.u32 	%r_sa0, [%rd19];
	add.s64 	%rd15, %rd_row1, %rd28;
	mul.lo.u64 	%rd16, %rd15, 48;
	add.s64 	%rd16, %rd1, %rd16;
	add.s64 	%rd18, %rd16, %rd30;
	@%p_v1 ld.global.nc.u32 	%r_wa1, [%rd18];
	add.s64 	%rd18, %rd16, %rd31;
	@%p_v1 ld.global.nc.u32 	%r_ha1, [%rd18];
	shl.b64 	%rd19, %rd15, 2;
	add.s64 	%rd19, %rd2, %rd19;
	@%p_v1 ld.global.nc.u32 	%r_sa1, [%rd19];
	add.s64 	%rd15, %rd_row2, %rd28;
	mul.lo.u64 	%rd16, %rd15, 48;
	add.s64 	%rd16, %rd1, %rd16;
	add.s64 	%rd18, %rd16, %rd30;
	@%p_v2 ld.global.nc.u32 	%r_wa2, [%rd18];
	add.s64 	%rd18, %rd16, %rd31;
	@%p_v2 ld.global.nc.u32 	%r_ha2, [%rd18];
	shl.b64 	%rd19, %rd15, 2;
	add.s64 	%rd19, %rd2, %rd19;
	@%p_v2 ld.global.nc.u32 	%r_sa2, [%rd19];
	add.s64 	%rd15, %rd_row3, %rd28;
	mul.lo.u64 	%rd16, %rd15, 48;
	add.s64 	%rd16, %rd1, %rd16;
	add.s64 	%rd18, %rd16, %rd30;
	@%p_v3 ld.global.nc.u32 	%r_wa3, [%rd18];
	add.s64 	%rd18, %rd16, %rd31;
	@%p_v3 ld.global.nc.u32 	%r_ha3, [%rd18];
	shl.b64 	%rd19, %rd15, 2;
	add.s64 	%rd19, %rd2, %rd19;
	@%p_v3 ld.global.nc.u32 	%r_sa3, [%rd19];
	shl.b32 	%r26, %r23, 7;
	add.u32 	%r26, %r25, %r26;
	mul.wide.u32 	%rd20, %r26, 4;
	add.s64 	%rd20, %rd5, %rd20;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd20+0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd20+16];
	ld.global.nc.v4.f32 	{%f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11}, [%rd20+32];
	ld.global.nc.v4.f32 	{%f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15}, [%rd20+48];
	add.f32 	%f_X0, %f_x0_0, %f_x0_1;
	add.f32 	%f_X0, %f_X0, %f_x0_2;
	add.f32 	%f_X0, %f_X0, %f_x0_3;
	add.f32 	%f_X0, %f_X0, %f_x0_4;
	add.f32 	%f_X0, %f_X0, %f_x0_5;
	add.f32 	%f_X0, %f_X0, %f_x0_6;
	add.f32 	%f_X0, %f_X0, %f_x0_7;
	add.f32 	%f_X0, %f_X0, %f_x0_8;
	add.f32 	%f_X0, %f_X0, %f_x0_9;
	add.f32 	%f_X0, %f_X0, %f_x0_10;
	add.f32 	%f_X0, %f_X0, %f_x0_11;
	add.f32 	%f_X0, %f_X0, %f_x0_12;
	add.f32 	%f_X0, %f_X0, %f_x0_13;
	add.f32 	%f_X0, %f_X0, %f_x0_14;
	add.f32 	%f_X0, %f_X0, %f_x0_15;
	mov.f32 	%f_A0, 0f00000000;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 4;
	sub.u32 	%r_hs0, %r_hb, 0;
	shf.l.wrap.b32 	%r_hi0, %r_ha0, %r_ha0, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_0, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_1, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_2, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_3, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 2;
	sub.u32 	%r_hs0, %r_hb, 1;
	shf.l.wrap.b32 	%r_hi0, %r_ha0, %r_ha0, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_4, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_5, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_6, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_7, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 0;
	sub.u32 	%r_hs0, %r_hb, 2;
	shf.l.wrap.b32 	%r_hi0, %r_ha0, %r_ha0, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_8, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_9, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_10, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_11, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 30;
	sub.u32 	%r_hs0, %r_hb, 3;
	shf.l.wrap.b32 	%r_hi0, %r_ha0, %r_ha0, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_12, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_13, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_14, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_15, %f_A0;
	shl.b32 	%r_sc0, %r_sa0, 16;
	mov.b32 	%f_s0, %r_sc0;
	and.b32 	%r_sc0, %r_sa0, -65536;
	mov.b32 	%f_b0, %r_sc0;
	mul.f32 	%f_s0, %f_s0, 0f41000000;
	fma.rn.f32 	%f_acc0, %f_s0, %f_A0, %f_acc0;
	fma.rn.f32 	%f_acc0, %f_b0, %f_X0, %f_acc0;
	mov.f32 	%f_A0, 0f00000000;
	shf.l.wrap.b32 	%r_lo0, %r_wa1, %r_wa1, 4;
	sub.u32 	%r_hs0, %r_hb, 0;
	shf.l.wrap.b32 	%r_hi0, %r_ha1, %r_ha1, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_0, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_1, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_2, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_3, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa1, %r_wa1, 2;
	sub.u32 	%r_hs0, %r_hb, 1;
	shf.l.wrap.b32 	%r_hi0, %r_ha1, %r_ha1, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_4, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_5, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_6, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_7, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa1, %r_wa1, 0;
	sub.u32 	%r_hs0, %r_hb, 2;
	shf.l.wrap.b32 	%r_hi0, %r_ha1, %r_ha1, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_8, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_9, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_10, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_11, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa1, %r_wa1, 30;
	sub.u32 	%r_hs0, %r_hb, 3;
	shf.l.wrap.b32 	%r_hi0, %r_ha1, %r_ha1, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_12, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_13, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_14, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_15, %f_A0;
	shl.b32 	%r_sc0, %r_sa1, 16;
	mov.b32 	%f_s0, %r_sc0;
	and.b32 	%r_sc0, %r_sa1, -65536;
	mov.b32 	%f_b0, %r_sc0;
	mul.f32 	%f_s0, %f_s0, 0f41000000;
	fma.rn.f32 	%f_acc1, %f_s0, %f_A0, %f_acc1;
	fma.rn.f32 	%f_acc1, %f_b0, %f_X0, %f_acc1;
	mov.f32 	%f_A0, 0f00000000;
	shf.l.wrap.b32 	%r_lo0, %r_wa2, %r_wa2, 4;
	sub.u32 	%r_hs0, %r_hb, 0;
	shf.l.wrap.b32 	%r_hi0, %r_ha2, %r_ha2, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_0, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_1, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_2, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_3, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa2, %r_wa2, 2;
	sub.u32 	%r_hs0, %r_hb, 1;
	shf.l.wrap.b32 	%r_hi0, %r_ha2, %r_ha2, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_4, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_5, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_6, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_7, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa2, %r_wa2, 0;
	sub.u32 	%r_hs0, %r_hb, 2;
	shf.l.wrap.b32 	%r_hi0, %r_ha2, %r_ha2, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_8, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_9, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_10, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_11, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa2, %r_wa2, 30;
	sub.u32 	%r_hs0, %r_hb, 3;
	shf.l.wrap.b32 	%r_hi0, %r_ha2, %r_ha2, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_12, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_13, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_14, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_15, %f_A0;
	shl.b32 	%r_sc0, %r_sa2, 16;
	mov.b32 	%f_s0, %r_sc0;
	and.b32 	%r_sc0, %r_sa2, -65536;
	mov.b32 	%f_b0, %r_sc0;
	mul.f32 	%f_s0, %f_s0, 0f41000000;
	fma.rn.f32 	%f_acc2, %f_s0, %f_A0, %f_acc2;
	fma.rn.f32 	%f_acc2, %f_b0, %f_X0, %f_acc2;
	mov.f32 	%f_A0, 0f00000000;
	shf.l.wrap.b32 	%r_lo0, %r_wa3, %r_wa3, 4;
	sub.u32 	%r_hs0, %r_hb, 0;
	shf.l.wrap.b32 	%r_hi0, %r_ha3, %r_ha3, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_0, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_1, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_2, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_3, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa3, %r_wa3, 2;
	sub.u32 	%r_hs0, %r_hb, 1;
	shf.l.wrap.b32 	%r_hi0, %r_ha3, %r_ha3, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_4, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_5, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_6, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_7, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa3, %r_wa3, 0;
	sub.u32 	%r_hs0, %r_hb, 2;
	shf.l.wrap.b32 	%r_hi0, %r_ha3, %r_ha3, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_8, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_9, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_10, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_11, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa3, %r_wa3, 30;
	sub.u32 	%r_hs0, %r_hb, 3;
	shf.l.wrap.b32 	%r_hi0, %r_ha3, %r_ha3, %r_hs0;
	lop3.b32 	%r_hi0, %r_hi0, 0x40404040, 0x80808080, 0xEA;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, %r_hi0, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_12, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_13, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_14, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_15, %f_A0;
	shl.b32 	%r_sc0, %r_sa3, 16;
	mov.b32 	%f_s0, %r_sc0;
	and.b32 	%r_sc0, %r_sa3, -65536;
	mov.b32 	%f_b0, %r_sc0;
	mul.f32 	%f_s0, %f_s0, 0f41000000;
	fma.rn.f32 	%f_acc3, %f_s0, %f_A0, %f_acc3;
	fma.rn.f32 	%f_acc3, %f_b0, %f_X0, %f_acc3;
	add.u32 	%r23, %r23, 4;
	bra 	M3W2P_STEP;
M3W2P_REDUCE:
	shfl.sync.bfly.b32 	%f3, %f_acc0, 16, 31, -1;
	add.f32 	%f_acc0, %f_acc0, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc0, 8, 31, -1;
	add.f32 	%f_acc0, %f_acc0, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc0, 4, 31, -1;
	add.f32 	%f_acc0, %f_acc0, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc0, 2, 31, -1;
	add.f32 	%f_acc0, %f_acc0, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc0, 1, 31, -1;
	add.f32 	%f_acc0, %f_acc0, %f3;
	add.u32 	%r12, %r_c0, 0;
	setp.ge.u32 	%p1, %r12, %r2;
	or.pred 	%p1, %p1, %p5;
	@%p1 bra 	M3W2P_P0_END;
	mul.f32 	%f1, %f_acc0, %f30;
	selp.f32 	%f1, 0f00000000, %f1, %p4;
	mad.lo.u32 	%r27, %r22, %r2, %r12;
	mul.wide.u32 	%rd21, %r27, 4;
	add.s64 	%rd21, %rd6, %rd21;
	st.global.f32 	[%rd21], %f1;
M3W2P_P0_END:
	shfl.sync.bfly.b32 	%f3, %f_acc1, 16, 31, -1;
	add.f32 	%f_acc1, %f_acc1, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc1, 8, 31, -1;
	add.f32 	%f_acc1, %f_acc1, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc1, 4, 31, -1;
	add.f32 	%f_acc1, %f_acc1, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc1, 2, 31, -1;
	add.f32 	%f_acc1, %f_acc1, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc1, 1, 31, -1;
	add.f32 	%f_acc1, %f_acc1, %f3;
	add.u32 	%r12, %r_c0, 1;
	setp.ge.u32 	%p1, %r12, %r2;
	or.pred 	%p1, %p1, %p5;
	@%p1 bra 	M3W2P_P1_END;
	mul.f32 	%f1, %f_acc1, %f30;
	selp.f32 	%f1, 0f00000000, %f1, %p4;
	mad.lo.u32 	%r27, %r22, %r2, %r12;
	mul.wide.u32 	%rd21, %r27, 4;
	add.s64 	%rd21, %rd6, %rd21;
	st.global.f32 	[%rd21], %f1;
M3W2P_P1_END:
	shfl.sync.bfly.b32 	%f3, %f_acc2, 16, 31, -1;
	add.f32 	%f_acc2, %f_acc2, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc2, 8, 31, -1;
	add.f32 	%f_acc2, %f_acc2, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc2, 4, 31, -1;
	add.f32 	%f_acc2, %f_acc2, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc2, 2, 31, -1;
	add.f32 	%f_acc2, %f_acc2, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc2, 1, 31, -1;
	add.f32 	%f_acc2, %f_acc2, %f3;
	add.u32 	%r12, %r_c0, 2;
	setp.ge.u32 	%p1, %r12, %r2;
	or.pred 	%p1, %p1, %p5;
	@%p1 bra 	M3W2P_P2_END;
	mul.f32 	%f1, %f_acc2, %f30;
	selp.f32 	%f1, 0f00000000, %f1, %p4;
	mad.lo.u32 	%r27, %r22, %r2, %r12;
	mul.wide.u32 	%rd21, %r27, 4;
	add.s64 	%rd21, %rd6, %rd21;
	st.global.f32 	[%rd21], %f1;
M3W2P_P2_END:
	shfl.sync.bfly.b32 	%f3, %f_acc3, 16, 31, -1;
	add.f32 	%f_acc3, %f_acc3, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc3, 8, 31, -1;
	add.f32 	%f_acc3, %f_acc3, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc3, 4, 31, -1;
	add.f32 	%f_acc3, %f_acc3, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc3, 2, 31, -1;
	add.f32 	%f_acc3, %f_acc3, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc3, 1, 31, -1;
	add.f32 	%f_acc3, %f_acc3, %f3;
	add.u32 	%r12, %r_c0, 3;
	setp.ge.u32 	%p1, %r12, %r2;
	or.pred 	%p1, %p1, %p5;
	@%p1 bra 	M3W2P_P3_END;
	mul.f32 	%f1, %f_acc3, %f30;
	selp.f32 	%f1, 0f00000000, %f1, %p4;
	mad.lo.u32 	%r27, %r22, %r2, %r12;
	mul.wide.u32 	%rd21, %r27, 4;
	add.s64 	%rd21, %rd6, %rd21;
	st.global.f32 	[%rd21], %f1;
M3W2P_P3_END:
M3W2P_END:
	ret;
}

// moe_q2_w2_part_f32(qw, sb, indices, weights, act, partial, experts, hidden, ffn): one route's expert
// down rows, weighted, over a q2_g128 w2 bank in Phase 6's layout ([experts, hidden, ffn /
// 128, 8] words and [experts, hidden, ffn / 128] scale words). Grid (ceil(hidden / 32),
// routes), block 256: warp w of block (b, s) takes the 4 output channels c = 32 b + 4 w +
// p of expert e = indices[s], its 32 lanes the rows' groups four at a time (lane l: group 4 t +
// l / 8, weights 16 (l % 8) .., x shared by the 4 rows), each adding 8 scale A + bias X
// against act[s] (A and X as moe_q2_w13_situ_f32's), and lane 0 writes partial[s hidden +
// c] = weights[s] times the shuffle-reduced sum (0 for an e past experts). A warp past hidden
// returns at once, a channel past it loads and writes nothing; bank offsets are 64-bit.
// moe_w2_sum_conv_res_f32 adds the routes.
.visible .entry moe_q2_w2_part_f32(
	.param .u64 m2w2p_qw,
	.param .u64 m2w2p_sb,
	.param .u64 m2w2p_indices,
	.param .u64 m2w2p_weights,
	.param .u64 m2w2p_act,
	.param .u64 m2w2p_partial,
	.param .u32 m2w2p_experts,
	.param .u32 m2w2p_hidden,
	.param .u32 m2w2p_ffn
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<80>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<48>;
	.reg .b32 	%r_k3f, %r_hb, %r_sc;
	.reg .b32 	%r_lo0, %r_hi0, %r_hs0, %r_fl0, %r_sc0;
	.reg .f32 	%f_fl0, %f_s0, %f_b0, %f_g0, %f_A0, %f_B0, %f_X0;
	.reg .f32 	%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3, %f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7, %f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11, %f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15;
	.reg .b32 	%r_wa0, %r_ha0, %r_sa0, %r_wb0, %r_hb0, %r_sb0;
	.reg .b32 	%r_lo1, %r_hi1, %r_hs1, %r_fl1, %r_sc1;
	.reg .f32 	%f_fl1, %f_s1, %f_b1, %f_g1, %f_A1, %f_B1, %f_X1;
	.reg .f32 	%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3, %f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7, %f_x1_8, %f_x1_9, %f_x1_10, %f_x1_11, %f_x1_12, %f_x1_13, %f_x1_14, %f_x1_15;
	.reg .b32 	%r_wa1, %r_ha1, %r_sa1, %r_wb1, %r_hb1, %r_sb1;
	.reg .b32 	%r_lo2, %r_hi2, %r_hs2, %r_fl2, %r_sc2;
	.reg .f32 	%f_fl2, %f_s2, %f_b2, %f_g2, %f_A2, %f_B2, %f_X2;
	.reg .f32 	%f_x2_0, %f_x2_1, %f_x2_2, %f_x2_3, %f_x2_4, %f_x2_5, %f_x2_6, %f_x2_7, %f_x2_8, %f_x2_9, %f_x2_10, %f_x2_11, %f_x2_12, %f_x2_13, %f_x2_14, %f_x2_15;
	.reg .b32 	%r_wa2, %r_ha2, %r_sa2, %r_wb2, %r_hb2, %r_sb2;
	.reg .b32 	%r_lo3, %r_hi3, %r_hs3, %r_fl3, %r_sc3;
	.reg .f32 	%f_fl3, %f_s3, %f_b3, %f_g3, %f_A3, %f_B3, %f_X3;
	.reg .f32 	%f_x3_0, %f_x3_1, %f_x3_2, %f_x3_3, %f_x3_4, %f_x3_5, %f_x3_6, %f_x3_7, %f_x3_8, %f_x3_9, %f_x3_10, %f_x3_11, %f_x3_12, %f_x3_13, %f_x3_14, %f_x3_15;
	.reg .b32 	%r_wa3, %r_ha3, %r_sa3, %r_wb3, %r_hb3, %r_sb3;
	.reg .b32 	%r_c0;
	.reg .b64 	%rd_row0;
	.reg .f32 	%f_acc0;
	.reg .pred 	%p_v0;
	.reg .b64 	%rd_row1;
	.reg .f32 	%f_acc1;
	.reg .pred 	%p_v1;
	.reg .b64 	%rd_row2;
	.reg .f32 	%f_acc2;
	.reg .pred 	%p_v2;
	.reg .b64 	%rd_row3;
	.reg .f32 	%f_acc3;
	.reg .pred 	%p_v3;

	ld.param.u64 	%rd1, [m2w2p_qw];
	ld.param.u64 	%rd2, [m2w2p_sb];
	ld.param.u64 	%rd3, [m2w2p_indices];
	ld.param.u64 	%rd4, [m2w2p_weights];
	ld.param.u64 	%rd5, [m2w2p_act];
	ld.param.u64 	%rd6, [m2w2p_partial];
	ld.param.u32 	%r1, [m2w2p_experts];
	ld.param.u32 	%r2, [m2w2p_hidden];
	ld.param.u32 	%r3, [m2w2p_ffn];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;
	mov.u32 	%r8, %ctaid.x;
	mov.u32 	%r22, %ctaid.y;
	mov.u32 	%r9, %tid.x;
	shr.u32 	%r10, %r9, 5;
	and.b32 	%r11, %r9, 31;
	shl.b32 	%r_c0, %r8, 3;
	add.u32 	%r_c0, %r_c0, %r10;
	mul.lo.u32 	%r_c0, %r_c0, 4;
	setp.ge.u32 	%p1, %r_c0, %r2;
	@%p1 bra 	M2W2P_END;
	setp.ne.u32 	%p5, %r11, 0;
	// G groups a row; lane: gi = l / 8, sub = l % 8.
	shr.u32 	%r13, %r3, 7;
	cvt.u64.u32 	%rd14, %r13;
	shr.u32 	%r15, %r11, 3;
	and.b32 	%r16, %r11, 7;
	and.b32 	%r17, %r16, 1;
	shl.b32 	%r17, %r17, 2;
	mov.u32 	%r18, 6;
	sub.u32 	%r_hb, %r18, %r17;
	add.u32 	%r_hb, %r_hb, 32;
	mov.u32 	%r_k3f, 0x3F000000;
	shl.b32 	%r19, %r16, 2;
	cvt.u64.u32 	%rd30, %r19;
	shr.u32 	%r20, %r16, 1;
	add.u32 	%r20, %r20, 8;
	shl.b32 	%r20, %r20, 2;
	cvt.u64.u32 	%rd31, %r20;
	// e = indices[s], the weight w_s; a route past experts adds nothing.
	mul.wide.u32 	%rd9, %r22, 4;
	add.s64 	%rd10, %rd3, %rd9;
	ld.global.u32 	%r24, [%rd10];
	add.s64 	%rd11, %rd4, %rd9;
	ld.global.f32 	%f30, [%rd11];
	setp.ge.u32 	%p4, %r24, %r1;
	// each channel's row (e, c) at (e hidden + c) G groups.
	add.u32 	%r12, %r_c0, 0;
	setp.lt.u32 	%p_v0, %r12, %r2;
	mul.wide.u32 	%rd12, %r24, %r2;
	cvt.u64.u32 	%rd13, %r12;
	add.s64 	%rd12, %rd12, %rd13;
	mul.lo.u64 	%rd_row0, %rd12, %rd14;
	mov.f32 	%f_acc0, 0f00000000;
	add.u32 	%r12, %r_c0, 1;
	setp.lt.u32 	%p_v1, %r12, %r2;
	mul.wide.u32 	%rd12, %r24, %r2;
	cvt.u64.u32 	%rd13, %r12;
	add.s64 	%rd12, %rd12, %rd13;
	mul.lo.u64 	%rd_row1, %rd12, %rd14;
	mov.f32 	%f_acc1, 0f00000000;
	add.u32 	%r12, %r_c0, 2;
	setp.lt.u32 	%p_v2, %r12, %r2;
	mul.wide.u32 	%rd12, %r24, %r2;
	cvt.u64.u32 	%rd13, %r12;
	add.s64 	%rd12, %rd12, %rd13;
	mul.lo.u64 	%rd_row2, %rd12, %rd14;
	mov.f32 	%f_acc2, 0f00000000;
	add.u32 	%r12, %r_c0, 3;
	setp.lt.u32 	%p_v3, %r12, %r2;
	mul.wide.u32 	%rd12, %r24, %r2;
	cvt.u64.u32 	%rd13, %r12;
	add.s64 	%rd12, %rd12, %rd13;
	mul.lo.u64 	%rd_row3, %rd12, %rd14;
	mov.f32 	%f_acc3, 0f00000000;
	@%p4 bra 	M2W2P_REDUCE;
	// x at act + (s ffn + sub 16) floats.
	mul.lo.u32 	%r25, %r22, %r3;
	shl.b32 	%r26, %r16, 4;
	add.u32 	%r25, %r25, %r26;
	mov.u32 	%r23, %r15;
M2W2P_STEP:
	setp.ge.u32 	%p3, %r23, %r13;
	@%p3 bra 	M2W2P_REDUCE;
	cvt.u64.u32 	%rd28, %r23;
	add.s64 	%rd15, %rd_row0, %rd28;
	mul.lo.u64 	%rd16, %rd15, 32;
	add.s64 	%rd16, %rd1, %rd16;
	add.s64 	%rd18, %rd16, %rd30;
	@%p_v0 ld.global.nc.u32 	%r_wa0, [%rd18];
	shl.b64 	%rd19, %rd15, 2;
	add.s64 	%rd19, %rd2, %rd19;
	@%p_v0 ld.global.nc.u32 	%r_sa0, [%rd19];
	add.s64 	%rd15, %rd_row1, %rd28;
	mul.lo.u64 	%rd16, %rd15, 32;
	add.s64 	%rd16, %rd1, %rd16;
	add.s64 	%rd18, %rd16, %rd30;
	@%p_v1 ld.global.nc.u32 	%r_wa1, [%rd18];
	shl.b64 	%rd19, %rd15, 2;
	add.s64 	%rd19, %rd2, %rd19;
	@%p_v1 ld.global.nc.u32 	%r_sa1, [%rd19];
	add.s64 	%rd15, %rd_row2, %rd28;
	mul.lo.u64 	%rd16, %rd15, 32;
	add.s64 	%rd16, %rd1, %rd16;
	add.s64 	%rd18, %rd16, %rd30;
	@%p_v2 ld.global.nc.u32 	%r_wa2, [%rd18];
	shl.b64 	%rd19, %rd15, 2;
	add.s64 	%rd19, %rd2, %rd19;
	@%p_v2 ld.global.nc.u32 	%r_sa2, [%rd19];
	add.s64 	%rd15, %rd_row3, %rd28;
	mul.lo.u64 	%rd16, %rd15, 32;
	add.s64 	%rd16, %rd1, %rd16;
	add.s64 	%rd18, %rd16, %rd30;
	@%p_v3 ld.global.nc.u32 	%r_wa3, [%rd18];
	shl.b64 	%rd19, %rd15, 2;
	add.s64 	%rd19, %rd2, %rd19;
	@%p_v3 ld.global.nc.u32 	%r_sa3, [%rd19];
	shl.b32 	%r26, %r23, 7;
	add.u32 	%r26, %r25, %r26;
	mul.wide.u32 	%rd20, %r26, 4;
	add.s64 	%rd20, %rd5, %rd20;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd20+0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd20+16];
	ld.global.nc.v4.f32 	{%f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11}, [%rd20+32];
	ld.global.nc.v4.f32 	{%f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15}, [%rd20+48];
	add.f32 	%f_X0, %f_x0_0, %f_x0_1;
	add.f32 	%f_X0, %f_X0, %f_x0_2;
	add.f32 	%f_X0, %f_X0, %f_x0_3;
	add.f32 	%f_X0, %f_X0, %f_x0_4;
	add.f32 	%f_X0, %f_X0, %f_x0_5;
	add.f32 	%f_X0, %f_X0, %f_x0_6;
	add.f32 	%f_X0, %f_X0, %f_x0_7;
	add.f32 	%f_X0, %f_X0, %f_x0_8;
	add.f32 	%f_X0, %f_X0, %f_x0_9;
	add.f32 	%f_X0, %f_X0, %f_x0_10;
	add.f32 	%f_X0, %f_X0, %f_x0_11;
	add.f32 	%f_X0, %f_X0, %f_x0_12;
	add.f32 	%f_X0, %f_X0, %f_x0_13;
	add.f32 	%f_X0, %f_X0, %f_x0_14;
	add.f32 	%f_X0, %f_X0, %f_x0_15;
	mov.f32 	%f_A0, 0f00000000;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 4;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_0, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_1, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_2, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_3, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 2;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_4, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_5, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_6, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_7, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 0;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_8, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_9, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_10, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_11, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa0, %r_wa0, 30;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_12, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_13, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_14, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_15, %f_A0;
	shl.b32 	%r_sc0, %r_sa0, 16;
	mov.b32 	%f_s0, %r_sc0;
	and.b32 	%r_sc0, %r_sa0, -65536;
	mov.b32 	%f_b0, %r_sc0;
	mul.f32 	%f_s0, %f_s0, 0f41000000;
	fma.rn.f32 	%f_acc0, %f_s0, %f_A0, %f_acc0;
	fma.rn.f32 	%f_acc0, %f_b0, %f_X0, %f_acc0;
	mov.f32 	%f_A0, 0f00000000;
	shf.l.wrap.b32 	%r_lo0, %r_wa1, %r_wa1, 4;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_0, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_1, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_2, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_3, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa1, %r_wa1, 2;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_4, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_5, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_6, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_7, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa1, %r_wa1, 0;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_8, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_9, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_10, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_11, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa1, %r_wa1, 30;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_12, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_13, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_14, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_15, %f_A0;
	shl.b32 	%r_sc0, %r_sa1, 16;
	mov.b32 	%f_s0, %r_sc0;
	and.b32 	%r_sc0, %r_sa1, -65536;
	mov.b32 	%f_b0, %r_sc0;
	mul.f32 	%f_s0, %f_s0, 0f41000000;
	fma.rn.f32 	%f_acc1, %f_s0, %f_A0, %f_acc1;
	fma.rn.f32 	%f_acc1, %f_b0, %f_X0, %f_acc1;
	mov.f32 	%f_A0, 0f00000000;
	shf.l.wrap.b32 	%r_lo0, %r_wa2, %r_wa2, 4;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_0, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_1, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_2, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_3, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa2, %r_wa2, 2;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_4, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_5, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_6, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_7, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa2, %r_wa2, 0;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_8, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_9, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_10, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_11, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa2, %r_wa2, 30;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_12, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_13, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_14, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_15, %f_A0;
	shl.b32 	%r_sc0, %r_sa2, 16;
	mov.b32 	%f_s0, %r_sc0;
	and.b32 	%r_sc0, %r_sa2, -65536;
	mov.b32 	%f_b0, %r_sc0;
	mul.f32 	%f_s0, %f_s0, 0f41000000;
	fma.rn.f32 	%f_acc2, %f_s0, %f_A0, %f_acc2;
	fma.rn.f32 	%f_acc2, %f_b0, %f_X0, %f_acc2;
	mov.f32 	%f_A0, 0f00000000;
	shf.l.wrap.b32 	%r_lo0, %r_wa3, %r_wa3, 4;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_0, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_1, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_2, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_3, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa3, %r_wa3, 2;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_4, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_5, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_6, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_7, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa3, %r_wa3, 0;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_8, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_9, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_10, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_11, %f_A0;
	shf.l.wrap.b32 	%r_lo0, %r_wa3, %r_wa3, 30;
	lop3.b32 	%r_lo0, %r_lo0, 0x30303030, 0x80808080, 0xEA;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 28756;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_12, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29012;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_13, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29268;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_14, %f_A0;
	prmt.b32 	%r_fl0, %r_lo0, %r_k3f, 29524;
	mov.b32 	%f_fl0, %r_fl0;
	sub.f32 	%f_fl0, %f_fl0, 0f3F800000;
	fma.rn.f32 	%f_A0, %f_fl0, %f_x0_15, %f_A0;
	shl.b32 	%r_sc0, %r_sa3, 16;
	mov.b32 	%f_s0, %r_sc0;
	and.b32 	%r_sc0, %r_sa3, -65536;
	mov.b32 	%f_b0, %r_sc0;
	mul.f32 	%f_s0, %f_s0, 0f41000000;
	fma.rn.f32 	%f_acc3, %f_s0, %f_A0, %f_acc3;
	fma.rn.f32 	%f_acc3, %f_b0, %f_X0, %f_acc3;
	add.u32 	%r23, %r23, 4;
	bra 	M2W2P_STEP;
M2W2P_REDUCE:
	shfl.sync.bfly.b32 	%f3, %f_acc0, 16, 31, -1;
	add.f32 	%f_acc0, %f_acc0, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc0, 8, 31, -1;
	add.f32 	%f_acc0, %f_acc0, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc0, 4, 31, -1;
	add.f32 	%f_acc0, %f_acc0, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc0, 2, 31, -1;
	add.f32 	%f_acc0, %f_acc0, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc0, 1, 31, -1;
	add.f32 	%f_acc0, %f_acc0, %f3;
	add.u32 	%r12, %r_c0, 0;
	setp.ge.u32 	%p1, %r12, %r2;
	or.pred 	%p1, %p1, %p5;
	@%p1 bra 	M2W2P_P0_END;
	mul.f32 	%f1, %f_acc0, %f30;
	selp.f32 	%f1, 0f00000000, %f1, %p4;
	mad.lo.u32 	%r27, %r22, %r2, %r12;
	mul.wide.u32 	%rd21, %r27, 4;
	add.s64 	%rd21, %rd6, %rd21;
	st.global.f32 	[%rd21], %f1;
M2W2P_P0_END:
	shfl.sync.bfly.b32 	%f3, %f_acc1, 16, 31, -1;
	add.f32 	%f_acc1, %f_acc1, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc1, 8, 31, -1;
	add.f32 	%f_acc1, %f_acc1, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc1, 4, 31, -1;
	add.f32 	%f_acc1, %f_acc1, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc1, 2, 31, -1;
	add.f32 	%f_acc1, %f_acc1, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc1, 1, 31, -1;
	add.f32 	%f_acc1, %f_acc1, %f3;
	add.u32 	%r12, %r_c0, 1;
	setp.ge.u32 	%p1, %r12, %r2;
	or.pred 	%p1, %p1, %p5;
	@%p1 bra 	M2W2P_P1_END;
	mul.f32 	%f1, %f_acc1, %f30;
	selp.f32 	%f1, 0f00000000, %f1, %p4;
	mad.lo.u32 	%r27, %r22, %r2, %r12;
	mul.wide.u32 	%rd21, %r27, 4;
	add.s64 	%rd21, %rd6, %rd21;
	st.global.f32 	[%rd21], %f1;
M2W2P_P1_END:
	shfl.sync.bfly.b32 	%f3, %f_acc2, 16, 31, -1;
	add.f32 	%f_acc2, %f_acc2, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc2, 8, 31, -1;
	add.f32 	%f_acc2, %f_acc2, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc2, 4, 31, -1;
	add.f32 	%f_acc2, %f_acc2, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc2, 2, 31, -1;
	add.f32 	%f_acc2, %f_acc2, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc2, 1, 31, -1;
	add.f32 	%f_acc2, %f_acc2, %f3;
	add.u32 	%r12, %r_c0, 2;
	setp.ge.u32 	%p1, %r12, %r2;
	or.pred 	%p1, %p1, %p5;
	@%p1 bra 	M2W2P_P2_END;
	mul.f32 	%f1, %f_acc2, %f30;
	selp.f32 	%f1, 0f00000000, %f1, %p4;
	mad.lo.u32 	%r27, %r22, %r2, %r12;
	mul.wide.u32 	%rd21, %r27, 4;
	add.s64 	%rd21, %rd6, %rd21;
	st.global.f32 	[%rd21], %f1;
M2W2P_P2_END:
	shfl.sync.bfly.b32 	%f3, %f_acc3, 16, 31, -1;
	add.f32 	%f_acc3, %f_acc3, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc3, 8, 31, -1;
	add.f32 	%f_acc3, %f_acc3, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc3, 4, 31, -1;
	add.f32 	%f_acc3, %f_acc3, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc3, 2, 31, -1;
	add.f32 	%f_acc3, %f_acc3, %f3;
	shfl.sync.bfly.b32 	%f3, %f_acc3, 1, 31, -1;
	add.f32 	%f_acc3, %f_acc3, %f3;
	add.u32 	%r12, %r_c0, 3;
	setp.ge.u32 	%p1, %r12, %r2;
	or.pred 	%p1, %p1, %p5;
	@%p1 bra 	M2W2P_P3_END;
	mul.f32 	%f1, %f_acc3, %f30;
	selp.f32 	%f1, 0f00000000, %f1, %p4;
	mad.lo.u32 	%r27, %r22, %r2, %r12;
	mul.wide.u32 	%rd21, %r27, 4;
	add.s64 	%rd21, %rd6, %rd21;
	st.global.f32 	[%rd21], %f1;
M2W2P_P3_END:
M2W2P_END:
	ret;
}

// moe_w2_sum_conv_res_f32(partial, conv, state, arena, hidden, routes, taps, part, new): the
// routes' weighted down rows summed (partial[s hidden + c], s in order), then channel c's fixed
// causal convolution and the residual as q8_gemv_conv_res_f32 does, always adding arena[part]:
// arena[new][c] = arena[part][c] + conv(sum). One thread a channel (block 256).
.visible .entry moe_w2_sum_conv_res_f32(
	.param .u64 w2s_partial,
	.param .u64 w2s_conv,
	.param .u64 w2s_state,
	.param .u64 w2s_arena,
	.param .u32 w2s_hidden,
	.param .u32 w2s_routes,
	.param .u32 w2s_taps,
	.param .u32 w2s_part,
	.param .u32 w2s_new
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<48>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<48>;

	ld.param.u64 	%rd1, [w2s_partial];
	ld.param.u64 	%rd6, [w2s_conv];
	ld.param.u64 	%rd7, [w2s_state];
	ld.param.u64 	%rd8, [w2s_arena];
	ld.param.u32 	%r2, [w2s_hidden];
	ld.param.u32 	%r3, [w2s_routes];
	ld.param.u32 	%r5, [w2s_taps];
	ld.param.u32 	%r6, [w2s_part];
	ld.param.u32 	%r7, [w2s_new];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd6, %rd6;
	cvta.to.global.u64 	%rd7, %rd7;
	cvta.to.global.u64 	%rd8, %rd8;
	mov.u32 	%r8, %ctaid.x;
	mov.u32 	%r9, %tid.x;
	shl.b32 	%r12, %r8, 8;
	add.u32 	%r12, %r12, %r9;
	setp.ge.u32 	%p1, %r12, %r2;
	@%p1 bra 	W2S_END;
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r13, 0;
W2S_SUM:
	setp.ge.u32 	%p2, %r13, %r3;
	@%p2 bra 	W2S_SUM_DONE;
	mad.lo.u32 	%r14, %r13, %r2, %r12;
	mul.wide.u32 	%rd2, %r14, 4;
	add.s64 	%rd2, %rd1, %rd2;
	ld.global.f32 	%f2, [%rd2];
	add.f32 	%f1, %f1, %f2;
	add.u32 	%r13, %r13, 1;
	bra 	W2S_SUM;
W2S_SUM_DONE:
	mov.u32 	%r27, 1;
	// the short convolution of channel c = row: window (state rows, oldest first, then y).
	sub.u32 	%r30, %r5, 1;
	mov.f32 	%f10, 0f00000000;
	mov.u32 	%r31, 0;
W2S_TAP:
	setp.ge.u32 	%p6, %r31, %r5;
	@%p6 bra 	W2S_TAP_DONE;
	mad.lo.u32 	%r32, %r31, %r2, %r12;
	mul.wide.u32 	%rd32, %r32, 4;
	add.s64 	%rd33, %rd6, %rd32;
	ld.global.f32 	%f11, [%rd33];
	mov.f32 	%f12, %f1;
	setp.ge.u32 	%p7, %r31, %r30;
	@%p7 bra 	W2S_LAG;
	add.s64 	%rd34, %rd7, %rd32;
	ld.global.f32 	%f12, [%rd34];
W2S_LAG:
	fma.rn.f32 	%f10, %f12, %f11, %f10;
	add.u32 	%r31, %r31, 1;
	bra 	W2S_TAP;
W2S_TAP_DONE:
	add.f32 	%f10, %f10, %f1;
	add.u32 	%r33, %r5, 1;
	cvt.rn.f32.u32 	%f13, %r33;
	sqrt.rn.f32 	%f13, %f13;
	div.rn.f32 	%f13, 0f3F800000, %f13;
	mul.f32 	%f10, %f10, %f13;
	// the history shifts by one and y becomes its newest row.
	setp.eq.u32 	%p6, %r30, 0;
	@%p6 bra 	W2S_SHIFT_DONE;
	mov.u32 	%r31, 0;
W2S_SHIFT:
	add.u32 	%r34, %r31, 1;
	setp.ge.u32 	%p7, %r34, %r30;
	@%p7 bra 	W2S_SHIFT_LAST;
	mad.lo.u32 	%r35, %r34, %r2, %r12;
	mul.wide.u32 	%rd35, %r35, 4;
	add.s64 	%rd35, %rd7, %rd35;
	ld.global.f32 	%f14, [%rd35];
	mad.lo.u32 	%r36, %r31, %r2, %r12;
	mul.wide.u32 	%rd36, %r36, 4;
	add.s64 	%rd36, %rd7, %rd36;
	st.global.f32 	[%rd36], %f14;
	mov.u32 	%r31, %r34;
	bra 	W2S_SHIFT;
W2S_SHIFT_LAST:
	mad.lo.u32 	%r36, %r31, %r2, %r12;
	mul.wide.u32 	%rd36, %r36, 4;
	add.s64 	%rd36, %rd7, %rd36;
	st.global.f32 	[%rd36], %f1;
W2S_SHIFT_DONE:
	// the residual: arena[new] = (add ? arena[part] : 0) + out.
	setp.eq.u32 	%p6, %r27, 0;
	@%p6 bra 	W2S_STORE;
	mad.lo.u32 	%r37, %r6, %r2, %r12;
	mul.wide.u32 	%rd37, %r37, 4;
	add.s64 	%rd37, %rd8, %rd37;
	ld.global.f32 	%f15, [%rd37];
	add.f32 	%f10, %f15, %f10;
W2S_STORE:
	mad.lo.u32 	%r38, %r7, %r2, %r12;
	mul.wide.u32 	%rd38, %r38, 4;
	add.s64 	%rd38, %rd8, %rd38;
	st.global.f32 	[%rd38], %f10;
W2S_END:
	ret;
}

// lowbit_relayout_u32(qw, words, per_group): Phase 5's low-bit words into Phase 6's layout, in
// place, one thread a word (block 256). Word j of a group of per_group (12 for q3, 8 for q2):
// j < 8 holds 16 two-bit fields, field i at bits 2 i, moved to byte i % 4, bits 2 (i / 4); j >= 8
// (q3's third bits) holds 32 bits, bit i moved to byte i % 4, bit i / 4. A thread past words
// returns at once.
.visible .entry lowbit_relayout_u32(
	.param .u64 lr_qw,
	.param .u32 lr_words,
	.param .u32 lr_per_group
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<24>;
	.reg .b64 	%rd<4>;

	ld.param.u64 	%rd1, [lr_qw];
	ld.param.u32 	%r1, [lr_words];
	ld.param.u32 	%r2, [lr_per_group];
	cvta.to.global.u64 	%rd1, %rd1;
	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.u32 	%r6, %r3, %r4, %r5;
	setp.ge.u32 	%p1, %r6, %r1;
	@%p1 bra 	LR_END;
	mul.wide.u32 	%rd2, %r6, 4;
	add.s64 	%rd2, %rd1, %rd2;
	ld.global.u32 	%r7, [%rd2];
	rem.u32 	%r8, %r6, %r2;
	mov.u32 	%r9, 0;
	mov.u32 	%r10, 0;
	setp.ge.u32 	%p2, %r8, 8;
	@%p2 bra 	LR_HIGH;
LR_LOW:
	setp.ge.u32 	%p3, %r10, 16;
	@%p3 bra 	LR_STORE;
	shl.b32 	%r11, %r10, 1;
	bfe.u32 	%r12, %r7, %r11, 2;
	and.b32 	%r13, %r10, 3;
	shl.b32 	%r13, %r13, 3;
	shr.u32 	%r14, %r10, 2;
	shl.b32 	%r14, %r14, 1;
	add.u32 	%r13, %r13, %r14;
	bfi.b32 	%r9, %r12, %r9, %r13, 2;
	add.u32 	%r10, %r10, 1;
	bra 	LR_LOW;
LR_HIGH:
	setp.ge.u32 	%p3, %r10, 32;
	@%p3 bra 	LR_STORE;
	bfe.u32 	%r12, %r7, %r10, 1;
	and.b32 	%r13, %r10, 3;
	shl.b32 	%r13, %r13, 3;
	shr.u32 	%r14, %r10, 2;
	add.u32 	%r13, %r13, %r14;
	bfi.b32 	%r9, %r12, %r9, %r13, 1;
	add.u32 	%r10, %r10, 1;
	bra 	LR_HIGH;
LR_STORE:
	st.global.u32 	[%rd2], %r9;
LR_END:
	ret;
}

// input_stage_f32(arena, rows, queries, norm, out, mix_first, mix_n, part_row, q0, hidden,
// normalize, eps, mix_eps, mix_scale): one layer input from the residual stream to its RMS norm
// in one block a row (block 512, grid = the rows), in shared memory: block b computes
//   x = attn_res_mix_f32 (Phase 4) over arena rows rows[mix_first..+mix_n] with query row q0 + b
//       of queries (mix_n 0: x = arena row part_row);
//   out[b] = x / sqrt(sum(x^2) / hidden + eps) * norm[b] (rmsnorm_f32's formula).
// hidden is at most 4096 and a multiple of 4. The sources' logits are one warp a source.
// A loop pass's gated inputs run gate_mix_f32, gate_down_f32, gate_apply_f32 and
// rows_rmsnorm_f32 instead.
.visible .entry input_stage_f32(
	.param .u64 is_arena,
	.param .u64 is_rows,
	.param .u64 is_queries,
	.param .u64 is_norm,
	.param .u64 is_out,
	.param .u32 is_mix_first,
	.param .u32 is_mix_n,
	.param .u32 is_part_row,
	.param .u32 is_q0,
	.param .u32 is_hidden,
	.param .u32 is_normalize,
	.param .f32 is_eps,
	.param .f32 is_mix_eps,
	.param .f32 is_mix_scale
)
{
	.reg .pred 	%p<48>;
	.reg .pred 	%p_norm;
	.reg .b32 	%r<100>;
	.reg .f32 	%f<100>;
	.reg .b64 	%rd<80>;
	.reg .b32 	%r_tid, %r_warp, %r_lane, %r_h, %r_b;
	.reg .f32 	%f_hf, %f_mixeps, %f_mixscale, %f_eps;
	.reg .b64 	%rd_arena, %rd_rows;
	// hidden floats one block holds in static shared memory (two rows = 32 KiB, under the 48 KiB static limit)
	.shared .align 16 .f32 is_x[4096];
	.shared .align 4 .f32 is_score[64];
	.shared .align 4 .f32 is_coef[64];
	.shared .align 4 .f32 is_red[64];

	ld.param.u64 	%rd_arena, [is_arena];
	ld.param.u64 	%rd_rows, [is_rows];
	ld.param.u64 	%rd3, [is_queries];
	ld.param.u64 	%rd8, [is_norm];
	ld.param.u64 	%rd9, [is_out];
	cvta.to.global.u64 	%rd_arena, %rd_arena;
	cvta.to.global.u64 	%rd_rows, %rd_rows;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd8, %rd8;
	cvta.to.global.u64 	%rd9, %rd9;
	ld.param.u32 	%r1, [is_mix_first];
	ld.param.u32 	%r2, [is_mix_n];
	ld.param.u32 	%r3, [is_part_row];
	ld.param.u32 	%r4, [is_q0];
	ld.param.u32 	%r_h, [is_hidden];
	ld.param.u32 	%r10, [is_normalize];
	ld.param.f32 	%f_eps, [is_eps];
	ld.param.f32 	%f_mixeps, [is_mix_eps];
	ld.param.f32 	%f_mixscale, [is_mix_scale];
	setp.ne.u32 	%p_norm, %r10, 0;
	mov.u32 	%r_b, %ctaid.x;
	mov.u32 	%r_tid, %tid.x;
	shr.u32 	%r_warp, %r_tid, 5;
	and.b32 	%r_lane, %r_tid, 31;
	cvt.rn.f32.u32 	%f_hf, %r_h;
	// hidden floats one block holds in static shared memory (two rows = 32 KiB, under the 48 KiB static limit)
	setp.gt.u32 	%p1, %r_h, 4096;
	@%p1 bra 	IS_END;
	setp.gt.u32 	%p1, %r2, 64;
	@%p1 bra 	IS_END;
	setp.ne.u32 	%p2, %r2, 0;
	@%p2 bra 	IS_MIX;
	mul.wide.u32 	%rd10, %r3, %r_h;
	shl.b64 	%rd10, %rd10, 2;
	add.s64 	%rd10, %rd_arena, %rd10;
	mov.u32 	%r11, %r_tid;
IS_COPY:
	setp.ge.u32 	%p3, %r11, %r_h;
	@%p3 bra 	IS_COPY_DONE;
	mul.wide.u32 	%rd11, %r11, 4;
	add.s64 	%rd11, %rd10, %rd11;
	ld.global.f32 	%f1, [%rd11];
	mov.u32 	%r12, is_x;
	shl.b32 	%r13, %r11, 2;
	add.u32 	%r12, %r12, %r13;
	st.shared.f32 	[%r12], %f1;
	add.u32 	%r11, %r11, 512;
	bra 	IS_COPY;
IS_COPY_DONE:
	bar.sync 	0;
	bra 	IS_X_DONE;
IS_MIX:
	add.u32 	%r14, %r4, %r_b;
	mul.wide.u32 	%rd12, %r14, %r_h;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd12, %rd3, %rd12;
	// mix A: warp w takes sources w, w + 16, ...: sum x^2 and x . q.
	mov.u32 	%r50, %r_warp;
IS_A_SRC:
	setp.ge.u32 	%p30, %r50, %r2;
	@%p30 bra 	IS_A_SOFT;
	add.u32 	%r51, %r1, %r50;
	mul.wide.u32 	%rd50, %r51, 4;
	add.s64 	%rd50, %rd_rows, %rd50;
	ld.global.u32 	%r52, [%rd50];
	mul.wide.u32 	%rd51, %r52, %r_h;
	shl.b64 	%rd51, %rd51, 2;
	add.s64 	%rd51, %rd_arena, %rd51;
	mov.f32 	%f50, 0f00000000;
	mov.f32 	%f51, 0f00000000;
	shl.b32 	%r53, %r_lane, 2;
IS_A_DOT:
	setp.ge.u32 	%p31, %r53, %r_h;
	@%p31 bra 	IS_A_DOT_DONE;
	mul.wide.u32 	%rd52, %r53, 4;
	add.s64 	%rd53, %rd51, %rd52;
	ld.global.v4.f32 	{%f52, %f53, %f54, %f55}, [%rd53];
	add.s64 	%rd54, %rd12, %rd52;
	ld.global.nc.v4.f32 	{%f56, %f57, %f58, %f59}, [%rd54];
	fma.rn.f32 	%f50, %f52, %f52, %f50;
	fma.rn.f32 	%f50, %f53, %f53, %f50;
	fma.rn.f32 	%f50, %f54, %f54, %f50;
	fma.rn.f32 	%f50, %f55, %f55, %f50;
	fma.rn.f32 	%f51, %f52, %f56, %f51;
	fma.rn.f32 	%f51, %f53, %f57, %f51;
	fma.rn.f32 	%f51, %f54, %f58, %f51;
	fma.rn.f32 	%f51, %f55, %f59, %f51;
	add.u32 	%r53, %r53, 128;
	bra 	IS_A_DOT;
IS_A_DOT_DONE:
	shfl.sync.bfly.b32 	%f60, %f50, 16, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f50, 8, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f50, 4, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f50, 2, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f50, 1, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 16, 31, -1;
	add.f32 	%f51, %f51, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 8, 31, -1;
	add.f32 	%f51, %f51, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 4, 31, -1;
	add.f32 	%f51, %f51, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 2, 31, -1;
	add.f32 	%f51, %f51, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 1, 31, -1;
	add.f32 	%f51, %f51, %f60;
	setp.ne.u32 	%p32, %r_lane, 0;
	@%p32 bra 	IS_A_SRC_NEXT;
	div.rn.f32 	%f61, %f50, %f_hf;
	add.f32 	%f61, %f61, %f_mixeps;
	sqrt.rn.f32 	%f61, %f61;
	rcp.rn.f32 	%f61, %f61;
	mul.f32 	%f62, %f51, %f61;
	mul.f32 	%f62, %f62, %f_mixscale;
	mov.u32 	%r54, is_score;
	shl.b32 	%r55, %r50, 2;
	add.u32 	%r54, %r54, %r55;
	st.shared.f32 	[%r54], %f62;
	mov.u32 	%r54, is_coef;
	add.u32 	%r54, %r54, %r55;
	st.shared.f32 	[%r54], %f61;
IS_A_SRC_NEXT:
	add.u32 	%r50, %r50, 16;
	bra 	IS_A_SRC;
IS_A_SOFT:
	bar.sync 	0;
	setp.ne.u32 	%p33, %r_tid, 0;
	@%p33 bra 	IS_A_COEF_WAIT;
	mov.u32 	%r56, is_score;
	mov.u32 	%r57, is_coef;
	ld.shared.f32 	%f63, [%r56];
	mov.u32 	%r58, 1;
IS_A_MAX:
	setp.ge.u32 	%p34, %r58, %r2;
	@%p34 bra 	IS_A_MAX_DONE;
	shl.b32 	%r59, %r58, 2;
	add.u32 	%r59, %r56, %r59;
	ld.shared.f32 	%f50, [%r59];
	max.f32 	%f63, %f63, %f50;
	add.u32 	%r58, %r58, 1;
	bra 	IS_A_MAX;
IS_A_MAX_DONE:
	mov.f32 	%f51, 0f00000000;
	mov.u32 	%r58, 0;
IS_A_EXP:
	setp.ge.u32 	%p34, %r58, %r2;
	@%p34 bra 	IS_A_EXP_DONE;
	shl.b32 	%r59, %r58, 2;
	add.u32 	%r59, %r56, %r59;
	ld.shared.f32 	%f50, [%r59];
	sub.f32 	%f50, %f50, %f63;
	mul.f32 	%f50, %f50, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f50, %f50;
	st.shared.f32 	[%r59], %f50;
	add.f32 	%f51, %f51, %f50;
	add.u32 	%r58, %r58, 1;
	bra 	IS_A_EXP;
IS_A_EXP_DONE:
	mov.u32 	%r58, 0;
IS_A_NORM:
	setp.ge.u32 	%p34, %r58, %r2;
	@%p34 bra 	IS_A_COEF_WAIT;
	shl.b32 	%r59, %r58, 2;
	add.u32 	%r60, %r56, %r59;
	ld.shared.f32 	%f50, [%r60];
	div.rn.f32 	%f50, %f50, %f51;
	add.u32 	%r61, %r57, %r59;
	ld.shared.f32 	%f52, [%r61];
	@%p_norm mul.f32 	%f50, %f50, %f52;
	st.shared.f32 	[%r61], %f50;
	add.u32 	%r58, %r58, 1;
	bra 	IS_A_NORM;
IS_A_COEF_WAIT:
	bar.sync 	0;
	// out[j] = sum_b coef_b x_b[j], one thread an element.
	mov.u32 	%r62, %r_tid;
IS_A_OUT:
	setp.ge.u32 	%p35, %r62, %r_h;
	@%p35 bra 	IS_A_DONE;
	mul.wide.u32 	%rd55, %r62, 4;
	mov.f32 	%f50, 0f00000000;
	mov.u32 	%r63, 0;
IS_A_ACC:
	setp.ge.u32 	%p36, %r63, %r2;
	@%p36 bra 	IS_A_ACC_DONE;
	add.u32 	%r64, %r1, %r63;
	mul.wide.u32 	%rd56, %r64, 4;
	add.s64 	%rd56, %rd_rows, %rd56;
	ld.global.u32 	%r65, [%rd56];
	mul.wide.u32 	%rd57, %r65, %r_h;
	shl.b64 	%rd57, %rd57, 2;
	add.s64 	%rd57, %rd_arena, %rd57;
	add.s64 	%rd57, %rd57, %rd55;
	ld.global.f32 	%f51, [%rd57];
	mov.u32 	%r66, is_coef;
	shl.b32 	%r67, %r63, 2;
	add.u32 	%r66, %r66, %r67;
	ld.shared.f32 	%f52, [%r66];
	fma.rn.f32 	%f50, %f52, %f51, %f50;
	add.u32 	%r63, %r63, 1;
	bra 	IS_A_ACC;
IS_A_ACC_DONE:
	mov.u32 	%r68, is_x;
	shl.b32 	%r69, %r62, 2;
	add.u32 	%r68, %r68, %r69;
	st.shared.f32 	[%r68], %f50;
	add.u32 	%r62, %r62, 512;
	bra 	IS_A_OUT;
IS_A_DONE:
	bar.sync 	0;
IS_X_DONE:
	// out[b] = x / sqrt(sum(x^2) / hidden + eps) * norm[b].
	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r16, %r_tid;
IS_NSS:
	setp.ge.u32 	%p5, %r16, %r_h;
	@%p5 bra 	IS_NSS_DONE;
	shl.b32 	%r17, %r16, 2;
	mov.u32 	%r18, is_x;
	add.u32 	%r18, %r18, %r17;
	ld.shared.f32 	%f4, [%r18];
	fma.rn.f32 	%f2, %f4, %f4, %f2;
	add.u32 	%r16, %r16, 512;
	bra 	IS_NSS;
IS_NSS_DONE:
	shfl.sync.bfly.b32 	%f5, %f2, 16, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 8, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 4, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 2, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 1, 31, -1;
	add.f32 	%f2, %f2, %f5;
	mov.u32 	%r90, is_red;
	shl.b32 	%r91, %r_warp, 2;
	add.u32 	%r91, %r90, %r91;
	setp.eq.u32 	%p20, %r_lane, 0;
	@%p20 st.shared.f32 	[%r91], %f2;
	bar.sync 	0;
	setp.ne.u32 	%p21, %r_warp, 0;
	@%p21 bra 	IS_NX_WAIT;
	mov.f32 	%f2, 0f00000000;
	setp.lt.u32 	%p22, %r_lane, 16;
	shl.b32 	%r92, %r_lane, 2;
	add.u32 	%r92, %r90, %r92;
	@%p22 ld.shared.f32 	%f2, [%r92];
	shfl.sync.bfly.b32 	%f5, %f2, 16, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 8, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 4, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 2, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 1, 31, -1;
	add.f32 	%f2, %f2, %f5;
	@%p20 st.shared.f32 	[%r90+128], %f2;
IS_NX_WAIT:
	bar.sync 	0;
	ld.shared.f32 	%f2, [%r90+128];
	bar.sync 	0;
	div.rn.f32 	%f6, %f2, %f_hf;
	add.f32 	%f6, %f6, %f_eps;
	sqrt.rn.f32 	%f6, %f6;
	rcp.rn.f32 	%f6, %f6;
	mul.wide.u32 	%rd23, %r_b, %r_h;
	shl.b64 	%rd23, %rd23, 2;
	add.s64 	%rd24, %rd8, %rd23;
	add.s64 	%rd25, %rd9, %rd23;
	mov.u32 	%r16, %r_tid;
IS_NOUT:
	setp.ge.u32 	%p5, %r16, %r_h;
	@%p5 bra 	IS_END;
	shl.b32 	%r17, %r16, 2;
	mov.u32 	%r18, is_x;
	add.u32 	%r18, %r18, %r17;
	ld.shared.f32 	%f4, [%r18];
	mul.wide.u32 	%rd26, %r16, 4;
	add.s64 	%rd27, %rd24, %rd26;
	ld.global.nc.f32 	%f8, [%rd27];
	mul.f32 	%f4, %f4, %f6;
	mul.f32 	%f4, %f4, %f8;
	add.s64 	%rd28, %rd25, %rd26;
	st.global.f32 	[%rd28], %f4;
	add.u32 	%r16, %r16, 512;
	bra 	IS_NOUT;
IS_END:
	ret;
}

// gate_mix_f32(arena, rows, queries, msg_queries, xm, mix_first, mix_n, part_row, q0, msg_first,
// msg_n, g0, hidden, normalize, mix_eps, mix_scale): a gated input's first stage, one block a
// row (block 512): block b computes x as input_stage_f32 does, the message m =
// attn_res_mix_f32 over rows[msg_first..+msg_n] with message query row g0 + b, and the pair's
// RMS norms (no weight, eps mix_eps, each over hidden), and writes xm[b] = (x, m, x r_x, m r_m)
// (4 hidden floats). msg_n is at least 1; hidden at most 4096 and a multiple of 8.
.visible .entry gate_mix_f32(
	.param .u64 gm_arena,
	.param .u64 gm_rows,
	.param .u64 gm_queries,
	.param .u64 gm_msg_queries,
	.param .u64 gm_xm,
	.param .u32 gm_mix_first,
	.param .u32 gm_mix_n,
	.param .u32 gm_part_row,
	.param .u32 gm_q0,
	.param .u32 gm_msg_first,
	.param .u32 gm_msg_n,
	.param .u32 gm_g0,
	.param .u32 gm_hidden,
	.param .u32 gm_normalize,
	.param .f32 gm_mix_eps,
	.param .f32 gm_mix_scale
)
{
	.reg .pred 	%p<48>;
	.reg .pred 	%p_norm;
	.reg .b32 	%r<100>;
	.reg .f32 	%f<100>;
	.reg .b64 	%rd<80>;
	.reg .b32 	%r_tid, %r_warp, %r_lane, %r_h, %r_b;
	.reg .f32 	%f_hf, %f_mixeps, %f_mixscale, %f_eps;
	.reg .b64 	%rd_arena, %rd_rows;
	// hidden floats one block holds in static shared memory (two rows = 32 KiB, under the 48 KiB static limit)
	.shared .align 16 .f32 is_x[4096];
	// hidden floats one block holds in static shared memory (two rows = 32 KiB, under the 48 KiB static limit)
	.shared .align 16 .f32 is_m[4096];
	.shared .align 4 .f32 is_score[64];
	.shared .align 4 .f32 is_coef[64];
	.shared .align 4 .f32 is_red[64];

	ld.param.u64 	%rd_arena, [gm_arena];
	ld.param.u64 	%rd_rows, [gm_rows];
	ld.param.u64 	%rd3, [gm_queries];
	ld.param.u64 	%rd4, [gm_msg_queries];
	ld.param.u64 	%rd9, [gm_xm];
	cvta.to.global.u64 	%rd_arena, %rd_arena;
	cvta.to.global.u64 	%rd_rows, %rd_rows;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd9, %rd9;
	ld.param.u32 	%r1, [gm_mix_first];
	ld.param.u32 	%r2, [gm_mix_n];
	ld.param.u32 	%r3, [gm_part_row];
	ld.param.u32 	%r4, [gm_q0];
	ld.param.u32 	%r5, [gm_msg_first];
	ld.param.u32 	%r6, [gm_msg_n];
	ld.param.u32 	%r7, [gm_g0];
	ld.param.u32 	%r_h, [gm_hidden];
	ld.param.u32 	%r10, [gm_normalize];
	ld.param.f32 	%f_mixeps, [gm_mix_eps];
	ld.param.f32 	%f_mixscale, [gm_mix_scale];
	setp.ne.u32 	%p_norm, %r10, 0;
	mov.u32 	%r_b, %ctaid.x;
	mov.u32 	%r_tid, %tid.x;
	shr.u32 	%r_warp, %r_tid, 5;
	and.b32 	%r_lane, %r_tid, 31;
	cvt.rn.f32.u32 	%f_hf, %r_h;
	// hidden floats one block holds in static shared memory (two rows = 32 KiB, under the 48 KiB static limit)
	setp.gt.u32 	%p1, %r_h, 4096;
	@%p1 bra 	GM_END;
	setp.gt.u32 	%p1, %r2, 64;
	@%p1 bra 	GM_END;
	setp.gt.u32 	%p1, %r6, 64;
	@%p1 bra 	GM_END;
	setp.eq.u32 	%p1, %r6, 0;
	@%p1 bra 	GM_END;
	setp.ne.u32 	%p2, %r2, 0;
	@%p2 bra 	GM_MIX;
	mul.wide.u32 	%rd10, %r3, %r_h;
	shl.b64 	%rd10, %rd10, 2;
	add.s64 	%rd10, %rd_arena, %rd10;
	mov.u32 	%r11, %r_tid;
GM_COPY:
	setp.ge.u32 	%p3, %r11, %r_h;
	@%p3 bra 	GM_COPY_DONE;
	mul.wide.u32 	%rd11, %r11, 4;
	add.s64 	%rd11, %rd10, %rd11;
	ld.global.f32 	%f1, [%rd11];
	mov.u32 	%r12, is_x;
	shl.b32 	%r13, %r11, 2;
	add.u32 	%r12, %r12, %r13;
	st.shared.f32 	[%r12], %f1;
	add.u32 	%r11, %r11, 512;
	bra 	GM_COPY;
GM_COPY_DONE:
	bar.sync 	0;
	bra 	GM_X_DONE;
GM_MIX:
	add.u32 	%r14, %r4, %r_b;
	mul.wide.u32 	%rd12, %r14, %r_h;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd12, %rd3, %rd12;
	// mix A: warp w takes sources w, w + 16, ...: sum x^2 and x . q.
	mov.u32 	%r50, %r_warp;
GM_A_SRC:
	setp.ge.u32 	%p30, %r50, %r2;
	@%p30 bra 	GM_A_SOFT;
	add.u32 	%r51, %r1, %r50;
	mul.wide.u32 	%rd50, %r51, 4;
	add.s64 	%rd50, %rd_rows, %rd50;
	ld.global.u32 	%r52, [%rd50];
	mul.wide.u32 	%rd51, %r52, %r_h;
	shl.b64 	%rd51, %rd51, 2;
	add.s64 	%rd51, %rd_arena, %rd51;
	mov.f32 	%f50, 0f00000000;
	mov.f32 	%f51, 0f00000000;
	shl.b32 	%r53, %r_lane, 2;
GM_A_DOT:
	setp.ge.u32 	%p31, %r53, %r_h;
	@%p31 bra 	GM_A_DOT_DONE;
	mul.wide.u32 	%rd52, %r53, 4;
	add.s64 	%rd53, %rd51, %rd52;
	ld.global.v4.f32 	{%f52, %f53, %f54, %f55}, [%rd53];
	add.s64 	%rd54, %rd12, %rd52;
	ld.global.nc.v4.f32 	{%f56, %f57, %f58, %f59}, [%rd54];
	fma.rn.f32 	%f50, %f52, %f52, %f50;
	fma.rn.f32 	%f50, %f53, %f53, %f50;
	fma.rn.f32 	%f50, %f54, %f54, %f50;
	fma.rn.f32 	%f50, %f55, %f55, %f50;
	fma.rn.f32 	%f51, %f52, %f56, %f51;
	fma.rn.f32 	%f51, %f53, %f57, %f51;
	fma.rn.f32 	%f51, %f54, %f58, %f51;
	fma.rn.f32 	%f51, %f55, %f59, %f51;
	add.u32 	%r53, %r53, 128;
	bra 	GM_A_DOT;
GM_A_DOT_DONE:
	shfl.sync.bfly.b32 	%f60, %f50, 16, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f50, 8, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f50, 4, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f50, 2, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f50, 1, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 16, 31, -1;
	add.f32 	%f51, %f51, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 8, 31, -1;
	add.f32 	%f51, %f51, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 4, 31, -1;
	add.f32 	%f51, %f51, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 2, 31, -1;
	add.f32 	%f51, %f51, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 1, 31, -1;
	add.f32 	%f51, %f51, %f60;
	setp.ne.u32 	%p32, %r_lane, 0;
	@%p32 bra 	GM_A_SRC_NEXT;
	div.rn.f32 	%f61, %f50, %f_hf;
	add.f32 	%f61, %f61, %f_mixeps;
	sqrt.rn.f32 	%f61, %f61;
	rcp.rn.f32 	%f61, %f61;
	mul.f32 	%f62, %f51, %f61;
	mul.f32 	%f62, %f62, %f_mixscale;
	mov.u32 	%r54, is_score;
	shl.b32 	%r55, %r50, 2;
	add.u32 	%r54, %r54, %r55;
	st.shared.f32 	[%r54], %f62;
	mov.u32 	%r54, is_coef;
	add.u32 	%r54, %r54, %r55;
	st.shared.f32 	[%r54], %f61;
GM_A_SRC_NEXT:
	add.u32 	%r50, %r50, 16;
	bra 	GM_A_SRC;
GM_A_SOFT:
	bar.sync 	0;
	setp.ne.u32 	%p33, %r_tid, 0;
	@%p33 bra 	GM_A_COEF_WAIT;
	mov.u32 	%r56, is_score;
	mov.u32 	%r57, is_coef;
	ld.shared.f32 	%f63, [%r56];
	mov.u32 	%r58, 1;
GM_A_MAX:
	setp.ge.u32 	%p34, %r58, %r2;
	@%p34 bra 	GM_A_MAX_DONE;
	shl.b32 	%r59, %r58, 2;
	add.u32 	%r59, %r56, %r59;
	ld.shared.f32 	%f50, [%r59];
	max.f32 	%f63, %f63, %f50;
	add.u32 	%r58, %r58, 1;
	bra 	GM_A_MAX;
GM_A_MAX_DONE:
	mov.f32 	%f51, 0f00000000;
	mov.u32 	%r58, 0;
GM_A_EXP:
	setp.ge.u32 	%p34, %r58, %r2;
	@%p34 bra 	GM_A_EXP_DONE;
	shl.b32 	%r59, %r58, 2;
	add.u32 	%r59, %r56, %r59;
	ld.shared.f32 	%f50, [%r59];
	sub.f32 	%f50, %f50, %f63;
	mul.f32 	%f50, %f50, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f50, %f50;
	st.shared.f32 	[%r59], %f50;
	add.f32 	%f51, %f51, %f50;
	add.u32 	%r58, %r58, 1;
	bra 	GM_A_EXP;
GM_A_EXP_DONE:
	mov.u32 	%r58, 0;
GM_A_NORM:
	setp.ge.u32 	%p34, %r58, %r2;
	@%p34 bra 	GM_A_COEF_WAIT;
	shl.b32 	%r59, %r58, 2;
	add.u32 	%r60, %r56, %r59;
	ld.shared.f32 	%f50, [%r60];
	div.rn.f32 	%f50, %f50, %f51;
	add.u32 	%r61, %r57, %r59;
	ld.shared.f32 	%f52, [%r61];
	@%p_norm mul.f32 	%f50, %f50, %f52;
	st.shared.f32 	[%r61], %f50;
	add.u32 	%r58, %r58, 1;
	bra 	GM_A_NORM;
GM_A_COEF_WAIT:
	bar.sync 	0;
	// out[j] = sum_b coef_b x_b[j], one thread an element.
	mov.u32 	%r62, %r_tid;
GM_A_OUT:
	setp.ge.u32 	%p35, %r62, %r_h;
	@%p35 bra 	GM_A_DONE;
	mul.wide.u32 	%rd55, %r62, 4;
	mov.f32 	%f50, 0f00000000;
	mov.u32 	%r63, 0;
GM_A_ACC:
	setp.ge.u32 	%p36, %r63, %r2;
	@%p36 bra 	GM_A_ACC_DONE;
	add.u32 	%r64, %r1, %r63;
	mul.wide.u32 	%rd56, %r64, 4;
	add.s64 	%rd56, %rd_rows, %rd56;
	ld.global.u32 	%r65, [%rd56];
	mul.wide.u32 	%rd57, %r65, %r_h;
	shl.b64 	%rd57, %rd57, 2;
	add.s64 	%rd57, %rd_arena, %rd57;
	add.s64 	%rd57, %rd57, %rd55;
	ld.global.f32 	%f51, [%rd57];
	mov.u32 	%r66, is_coef;
	shl.b32 	%r67, %r63, 2;
	add.u32 	%r66, %r66, %r67;
	ld.shared.f32 	%f52, [%r66];
	fma.rn.f32 	%f50, %f52, %f51, %f50;
	add.u32 	%r63, %r63, 1;
	bra 	GM_A_ACC;
GM_A_ACC_DONE:
	mov.u32 	%r68, is_x;
	shl.b32 	%r69, %r62, 2;
	add.u32 	%r68, %r68, %r69;
	st.shared.f32 	[%r68], %f50;
	add.u32 	%r62, %r62, 512;
	bra 	GM_A_OUT;
GM_A_DONE:
	bar.sync 	0;
GM_X_DONE:
	add.u32 	%r15, %r7, %r_b;
	mul.wide.u32 	%rd13, %r15, %r_h;
	shl.b64 	%rd13, %rd13, 2;
	add.s64 	%rd13, %rd4, %rd13;
	// mix M: warp w takes sources w, w + 16, ...: sum x^2 and x . q.
	mov.u32 	%r50, %r_warp;
GM_M_SRC:
	setp.ge.u32 	%p30, %r50, %r6;
	@%p30 bra 	GM_M_SOFT;
	add.u32 	%r51, %r5, %r50;
	mul.wide.u32 	%rd50, %r51, 4;
	add.s64 	%rd50, %rd_rows, %rd50;
	ld.global.u32 	%r52, [%rd50];
	mul.wide.u32 	%rd51, %r52, %r_h;
	shl.b64 	%rd51, %rd51, 2;
	add.s64 	%rd51, %rd_arena, %rd51;
	mov.f32 	%f50, 0f00000000;
	mov.f32 	%f51, 0f00000000;
	shl.b32 	%r53, %r_lane, 2;
GM_M_DOT:
	setp.ge.u32 	%p31, %r53, %r_h;
	@%p31 bra 	GM_M_DOT_DONE;
	mul.wide.u32 	%rd52, %r53, 4;
	add.s64 	%rd53, %rd51, %rd52;
	ld.global.v4.f32 	{%f52, %f53, %f54, %f55}, [%rd53];
	add.s64 	%rd54, %rd13, %rd52;
	ld.global.nc.v4.f32 	{%f56, %f57, %f58, %f59}, [%rd54];
	fma.rn.f32 	%f50, %f52, %f52, %f50;
	fma.rn.f32 	%f50, %f53, %f53, %f50;
	fma.rn.f32 	%f50, %f54, %f54, %f50;
	fma.rn.f32 	%f50, %f55, %f55, %f50;
	fma.rn.f32 	%f51, %f52, %f56, %f51;
	fma.rn.f32 	%f51, %f53, %f57, %f51;
	fma.rn.f32 	%f51, %f54, %f58, %f51;
	fma.rn.f32 	%f51, %f55, %f59, %f51;
	add.u32 	%r53, %r53, 128;
	bra 	GM_M_DOT;
GM_M_DOT_DONE:
	shfl.sync.bfly.b32 	%f60, %f50, 16, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f50, 8, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f50, 4, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f50, 2, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f50, 1, 31, -1;
	add.f32 	%f50, %f50, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 16, 31, -1;
	add.f32 	%f51, %f51, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 8, 31, -1;
	add.f32 	%f51, %f51, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 4, 31, -1;
	add.f32 	%f51, %f51, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 2, 31, -1;
	add.f32 	%f51, %f51, %f60;
	shfl.sync.bfly.b32 	%f60, %f51, 1, 31, -1;
	add.f32 	%f51, %f51, %f60;
	setp.ne.u32 	%p32, %r_lane, 0;
	@%p32 bra 	GM_M_SRC_NEXT;
	div.rn.f32 	%f61, %f50, %f_hf;
	add.f32 	%f61, %f61, %f_mixeps;
	sqrt.rn.f32 	%f61, %f61;
	rcp.rn.f32 	%f61, %f61;
	mul.f32 	%f62, %f51, %f61;
	mul.f32 	%f62, %f62, %f_mixscale;
	mov.u32 	%r54, is_score;
	shl.b32 	%r55, %r50, 2;
	add.u32 	%r54, %r54, %r55;
	st.shared.f32 	[%r54], %f62;
	mov.u32 	%r54, is_coef;
	add.u32 	%r54, %r54, %r55;
	st.shared.f32 	[%r54], %f61;
GM_M_SRC_NEXT:
	add.u32 	%r50, %r50, 16;
	bra 	GM_M_SRC;
GM_M_SOFT:
	bar.sync 	0;
	setp.ne.u32 	%p33, %r_tid, 0;
	@%p33 bra 	GM_M_COEF_WAIT;
	mov.u32 	%r56, is_score;
	mov.u32 	%r57, is_coef;
	ld.shared.f32 	%f63, [%r56];
	mov.u32 	%r58, 1;
GM_M_MAX:
	setp.ge.u32 	%p34, %r58, %r6;
	@%p34 bra 	GM_M_MAX_DONE;
	shl.b32 	%r59, %r58, 2;
	add.u32 	%r59, %r56, %r59;
	ld.shared.f32 	%f50, [%r59];
	max.f32 	%f63, %f63, %f50;
	add.u32 	%r58, %r58, 1;
	bra 	GM_M_MAX;
GM_M_MAX_DONE:
	mov.f32 	%f51, 0f00000000;
	mov.u32 	%r58, 0;
GM_M_EXP:
	setp.ge.u32 	%p34, %r58, %r6;
	@%p34 bra 	GM_M_EXP_DONE;
	shl.b32 	%r59, %r58, 2;
	add.u32 	%r59, %r56, %r59;
	ld.shared.f32 	%f50, [%r59];
	sub.f32 	%f50, %f50, %f63;
	mul.f32 	%f50, %f50, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f50, %f50;
	st.shared.f32 	[%r59], %f50;
	add.f32 	%f51, %f51, %f50;
	add.u32 	%r58, %r58, 1;
	bra 	GM_M_EXP;
GM_M_EXP_DONE:
	mov.u32 	%r58, 0;
GM_M_NORM:
	setp.ge.u32 	%p34, %r58, %r6;
	@%p34 bra 	GM_M_COEF_WAIT;
	shl.b32 	%r59, %r58, 2;
	add.u32 	%r60, %r56, %r59;
	ld.shared.f32 	%f50, [%r60];
	div.rn.f32 	%f50, %f50, %f51;
	add.u32 	%r61, %r57, %r59;
	ld.shared.f32 	%f52, [%r61];
	@%p_norm mul.f32 	%f50, %f50, %f52;
	st.shared.f32 	[%r61], %f50;
	add.u32 	%r58, %r58, 1;
	bra 	GM_M_NORM;
GM_M_COEF_WAIT:
	bar.sync 	0;
	// out[j] = sum_b coef_b x_b[j], one thread an element.
	mov.u32 	%r62, %r_tid;
GM_M_OUT:
	setp.ge.u32 	%p35, %r62, %r_h;
	@%p35 bra 	GM_M_DONE;
	mul.wide.u32 	%rd55, %r62, 4;
	mov.f32 	%f50, 0f00000000;
	mov.u32 	%r63, 0;
GM_M_ACC:
	setp.ge.u32 	%p36, %r63, %r6;
	@%p36 bra 	GM_M_ACC_DONE;
	add.u32 	%r64, %r5, %r63;
	mul.wide.u32 	%rd56, %r64, 4;
	add.s64 	%rd56, %rd_rows, %rd56;
	ld.global.u32 	%r65, [%rd56];
	mul.wide.u32 	%rd57, %r65, %r_h;
	shl.b64 	%rd57, %rd57, 2;
	add.s64 	%rd57, %rd_arena, %rd57;
	add.s64 	%rd57, %rd57, %rd55;
	ld.global.f32 	%f51, [%rd57];
	mov.u32 	%r66, is_coef;
	shl.b32 	%r67, %r63, 2;
	add.u32 	%r66, %r66, %r67;
	ld.shared.f32 	%f52, [%r66];
	fma.rn.f32 	%f50, %f52, %f51, %f50;
	add.u32 	%r63, %r63, 1;
	bra 	GM_M_ACC;
GM_M_ACC_DONE:
	mov.u32 	%r68, is_m;
	shl.b32 	%r69, %r62, 2;
	add.u32 	%r68, %r68, %r69;
	st.shared.f32 	[%r68], %f50;
	add.u32 	%r62, %r62, 512;
	bra 	GM_M_OUT;
GM_M_DONE:
	bar.sync 	0;
	mov.f32 	%f2, 0f00000000;
	mov.f32 	%f3, 0f00000000;
	mov.u32 	%r16, %r_tid;
GM_PSS:
	setp.ge.u32 	%p5, %r16, %r_h;
	@%p5 bra 	GM_PSS_DONE;
	shl.b32 	%r17, %r16, 2;
	mov.u32 	%r18, is_x;
	add.u32 	%r18, %r18, %r17;
	ld.shared.f32 	%f4, [%r18];
	fma.rn.f32 	%f2, %f4, %f4, %f2;
	mov.u32 	%r18, is_m;
	add.u32 	%r18, %r18, %r17;
	ld.shared.f32 	%f4, [%r18];
	fma.rn.f32 	%f3, %f4, %f4, %f3;
	add.u32 	%r16, %r16, 512;
	bra 	GM_PSS;
GM_PSS_DONE:
	shfl.sync.bfly.b32 	%f5, %f2, 16, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 8, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 4, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 2, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 1, 31, -1;
	add.f32 	%f2, %f2, %f5;
	mov.u32 	%r90, is_red;
	shl.b32 	%r91, %r_warp, 2;
	add.u32 	%r91, %r90, %r91;
	setp.eq.u32 	%p20, %r_lane, 0;
	@%p20 st.shared.f32 	[%r91], %f2;
	bar.sync 	0;
	setp.ne.u32 	%p21, %r_warp, 0;
	@%p21 bra 	GM_SX_WAIT;
	mov.f32 	%f2, 0f00000000;
	setp.lt.u32 	%p22, %r_lane, 16;
	shl.b32 	%r92, %r_lane, 2;
	add.u32 	%r92, %r90, %r92;
	@%p22 ld.shared.f32 	%f2, [%r92];
	shfl.sync.bfly.b32 	%f5, %f2, 16, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 8, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 4, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 2, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 1, 31, -1;
	add.f32 	%f2, %f2, %f5;
	@%p20 st.shared.f32 	[%r90+128], %f2;
GM_SX_WAIT:
	bar.sync 	0;
	ld.shared.f32 	%f2, [%r90+128];
	bar.sync 	0;
	shfl.sync.bfly.b32 	%f5, %f3, 16, 31, -1;
	add.f32 	%f3, %f3, %f5;
	shfl.sync.bfly.b32 	%f5, %f3, 8, 31, -1;
	add.f32 	%f3, %f3, %f5;
	shfl.sync.bfly.b32 	%f5, %f3, 4, 31, -1;
	add.f32 	%f3, %f3, %f5;
	shfl.sync.bfly.b32 	%f5, %f3, 2, 31, -1;
	add.f32 	%f3, %f3, %f5;
	shfl.sync.bfly.b32 	%f5, %f3, 1, 31, -1;
	add.f32 	%f3, %f3, %f5;
	mov.u32 	%r90, is_red;
	shl.b32 	%r91, %r_warp, 2;
	add.u32 	%r91, %r90, %r91;
	setp.eq.u32 	%p20, %r_lane, 0;
	@%p20 st.shared.f32 	[%r91], %f3;
	bar.sync 	0;
	setp.ne.u32 	%p21, %r_warp, 0;
	@%p21 bra 	GM_SM_WAIT;
	mov.f32 	%f3, 0f00000000;
	setp.lt.u32 	%p22, %r_lane, 16;
	shl.b32 	%r92, %r_lane, 2;
	add.u32 	%r92, %r90, %r92;
	@%p22 ld.shared.f32 	%f3, [%r92];
	shfl.sync.bfly.b32 	%f5, %f3, 16, 31, -1;
	add.f32 	%f3, %f3, %f5;
	shfl.sync.bfly.b32 	%f5, %f3, 8, 31, -1;
	add.f32 	%f3, %f3, %f5;
	shfl.sync.bfly.b32 	%f5, %f3, 4, 31, -1;
	add.f32 	%f3, %f3, %f5;
	shfl.sync.bfly.b32 	%f5, %f3, 2, 31, -1;
	add.f32 	%f3, %f3, %f5;
	shfl.sync.bfly.b32 	%f5, %f3, 1, 31, -1;
	add.f32 	%f3, %f3, %f5;
	@%p20 st.shared.f32 	[%r90+128], %f3;
GM_SM_WAIT:
	bar.sync 	0;
	ld.shared.f32 	%f3, [%r90+128];
	bar.sync 	0;
	div.rn.f32 	%f6, %f2, %f_hf;
	add.f32 	%f6, %f6, %f_mixeps;
	sqrt.rn.f32 	%f6, %f6;
	rcp.rn.f32 	%f6, %f6;
	div.rn.f32 	%f7, %f3, %f_hf;
	add.f32 	%f7, %f7, %f_mixeps;
	sqrt.rn.f32 	%f7, %f7;
	rcp.rn.f32 	%f7, %f7;
	// xm[b] = (x, m, x r_x, m r_m).
	shl.b32 	%r19, %r_h, 2;
	mul.wide.u32 	%rd14, %r_b, %r19;
	shl.b64 	%rd14, %rd14, 2;
	add.s64 	%rd14, %rd9, %rd14;
	mul.wide.u32 	%rd15, %r_h, 4;
	mov.u32 	%r16, %r_tid;
GM_OUT:
	setp.ge.u32 	%p5, %r16, %r_h;
	@%p5 bra 	GM_END;
	shl.b32 	%r17, %r16, 2;
	mov.u32 	%r18, is_x;
	add.u32 	%r18, %r18, %r17;
	ld.shared.f32 	%f8, [%r18];
	mov.u32 	%r18, is_m;
	add.u32 	%r18, %r18, %r17;
	ld.shared.f32 	%f9, [%r18];
	mul.wide.u32 	%rd16, %r16, 4;
	add.s64 	%rd16, %rd14, %rd16;
	st.global.f32 	[%rd16], %f8;
	add.s64 	%rd17, %rd16, %rd15;
	st.global.f32 	[%rd17], %f9;
	add.s64 	%rd17, %rd17, %rd15;
	mul.f32 	%f10, %f8, %f6;
	st.global.f32 	[%rd17], %f10;
	add.s64 	%rd17, %rd17, %rd15;
	mul.f32 	%f11, %f9, %f7;
	st.global.f32 	[%rd17], %f11;
	add.u32 	%r16, %r16, 512;
	bra 	GM_OUT;
GM_END:
	ret;
}

// gate_down_f32(down, xm, c, hidden, rank, g0): the gate's compressed vector, grid
// (ceil(rank / 8), rows), block 256: warp w of block (t, b) takes c[b rank + r], r = 8 t + w,
// = down[g0 + b][r] . xm[b][2 hidden ..] (the pair, normed; bf16 rows of 2 hidden), lane l the
// 8 columns 8 l + 256 i (16-byte loads), then a shuffle reduction. A warp past rank returns.
.visible .entry gate_down_f32(
	.param .u64 gd_down,
	.param .u64 gd_xm,
	.param .u64 gd_c,
	.param .u32 gd_hidden,
	.param .u32 gd_rank,
	.param .u32 gd_g0
)
{
	.reg .pred 	%p<8>;
	.reg .b32 	%r<40>;
	.reg .f32 	%f<40>;
	.reg .b64 	%rd<24>;

	ld.param.u64 	%rd1, [gd_down];
	ld.param.u64 	%rd2, [gd_xm];
	ld.param.u64 	%rd3, [gd_c];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	ld.param.u32 	%r1, [gd_hidden];
	ld.param.u32 	%r2, [gd_rank];
	ld.param.u32 	%r3, [gd_g0];
	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ctaid.y;
	mov.u32 	%r6, %tid.x;
	shr.u32 	%r7, %r6, 5;
	and.b32 	%r8, %r6, 31;
	shl.b32 	%r9, %r4, 3;
	add.u32 	%r9, %r9, %r7;
	setp.ge.u32 	%p1, %r9, %r2;
	@%p1 bra 	GD_END;
	// the row: down + ((g0 + b) rank + r) 2 hidden bf16; the pair at xm + (4 b + 2) hidden.
	shl.b32 	%r10, %r1, 1;
	add.u32 	%r11, %r3, %r5;
	mul.lo.u32 	%r11, %r11, %r2;
	add.u32 	%r11, %r11, %r9;
	mul.wide.u32 	%rd4, %r11, %r10;
	shl.b64 	%rd4, %rd4, 1;
	add.s64 	%rd4, %rd1, %rd4;
	shl.b32 	%r12, %r5, 2;
	add.u32 	%r12, %r12, 2;
	mul.wide.u32 	%rd5, %r12, %r1;
	shl.b64 	%rd5, %rd5, 2;
	add.s64 	%rd5, %rd2, %rd5;
	mov.f32 	%f1, 0f00000000;
	shl.b32 	%r13, %r8, 3;
GD_J:
	setp.ge.u32 	%p2, %r13, %r10;
	@%p2 bra 	GD_J_DONE;
	mul.wide.u32 	%rd6, %r13, 2;
	add.s64 	%rd6, %rd4, %rd6;
	ld.global.nc.v4.u32 	{%r23, %r24, %r25, %r26}, [%rd6];
	mul.wide.u32 	%rd7, %r13, 4;
	add.s64 	%rd7, %rd5, %rd7;
	ld.global.v4.f32 	{%f10, %f11, %f12, %f13}, [%rd7];
	ld.global.v4.f32 	{%f14, %f15, %f16, %f17}, [%rd7+16];
	shl.b32 	%r30, %r23, 16;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f10, %f1;
	and.b32 	%r30, %r23, -65536;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f11, %f1;
	shl.b32 	%r30, %r24, 16;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f12, %f1;
	and.b32 	%r30, %r24, -65536;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f13, %f1;
	shl.b32 	%r30, %r25, 16;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f14, %f1;
	and.b32 	%r30, %r25, -65536;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f15, %f1;
	shl.b32 	%r30, %r26, 16;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f16, %f1;
	and.b32 	%r30, %r26, -65536;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f17, %f1;
	add.u32 	%r13, %r13, 256;
	bra 	GD_J;
GD_J_DONE:
	shfl.sync.bfly.b32 	%f2, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f2;
	setp.ne.u32 	%p3, %r8, 0;
	@%p3 bra 	GD_END;
	mad.lo.u32 	%r14, %r5, %r2, %r9;
	mul.wide.u32 	%rd8, %r14, 4;
	add.s64 	%rd8, %rd3, %rd8;
	st.global.f32 	[%rd8], %f1;
GD_END:
	ret;
}

// gate_apply_f32(gain, forget, c, xm, hidden, rank, g0): the gate itself, grid
// (ceil(hidden rank / 8 / 256), rows), block 256: Lr = rank / 8 consecutive threads take channel
// j of row b (8 rank columns each, 16-byte loads), gain = gain[g0 + b][j] . c[b] and forget =
// forget[g0 + b][j] . c[b] reduced over the Lr lanes by shuffles, then the group's first lane
// writes xm[b][j] = x (1 - tanh(forget)) + m tanh(gain) (message_gate_f32's formula) over x
// itself (x and m from xm[b]). Every lane joins the shuffles; past hidden it adds zeros.
.visible .entry gate_apply_f32(
	.param .u64 ga_gain,
	.param .u64 ga_forget,
	.param .u64 ga_c,
	.param .u64 ga_xm,
	.param .u32 ga_hidden,
	.param .u32 ga_rank,
	.param .u32 ga_g0
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<80>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<24>;

	ld.param.u64 	%rd1, [ga_gain];
	ld.param.u64 	%rd2, [ga_forget];
	ld.param.u64 	%rd3, [ga_c];
	ld.param.u64 	%rd4, [ga_xm];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	ld.param.u32 	%r1, [ga_hidden];
	ld.param.u32 	%r2, [ga_rank];
	ld.param.u32 	%r3, [ga_g0];
	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ctaid.y;
	mov.u32 	%r6, %tid.x;
	// Lr = rank / 8; t = 256 x + tid; j = t / Lr, sub = t % Lr.
	shr.u32 	%r7, %r2, 3;
	shl.b32 	%r8, %r4, 8;
	add.u32 	%r8, %r8, %r6;
	div.u32 	%r9, %r8, %r7;
	rem.u32 	%r10, %r8, %r7;
	setp.lt.u32 	%p1, %r9, %r1;
	mov.f32 	%f1, 0f00000000;
	mov.f32 	%f2, 0f00000000;
	@!%p1 bra 	GA_RED;
	// c[b] + 8 sub (two 16-byte loads), and the rows' 8 columns at ((g0 + b) hidden + j) rank
	// + 8 sub.
	mul.lo.u32 	%r11, %r5, %r2;
	shl.b32 	%r12, %r10, 3;
	add.u32 	%r11, %r11, %r12;
	mul.wide.u32 	%rd5, %r11, 4;
	add.s64 	%rd5, %rd3, %rd5;
	ld.global.v4.f32 	{%f20, %f21, %f22, %f23}, [%rd5];
	ld.global.v4.f32 	{%f24, %f25, %f26, %f27}, [%rd5+16];
	add.u32 	%r13, %r3, %r5;
	mul.wide.u32 	%rd6, %r13, %r1;
	cvt.u64.u32 	%rd7, %r9;
	add.s64 	%rd6, %rd6, %rd7;
	cvt.u64.u32 	%rd7, %r2;
	mul.lo.u64 	%rd6, %rd6, %rd7;
	cvt.u64.u32 	%rd7, %r12;
	add.s64 	%rd6, %rd6, %rd7;
	shl.b64 	%rd6, %rd6, 1;
	add.s64 	%rd8, %rd1, %rd6;
	add.s64 	%rd9, %rd2, %rd6;
	ld.global.nc.v4.u32 	{%r23, %r24, %r25, %r26}, [%rd8];
	ld.global.nc.v4.u32 	{%r70, %r71, %r72, %r73}, [%rd9];
	shl.b32 	%r30, %r23, 16;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f20, %f1;
	and.b32 	%r30, %r23, -65536;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f21, %f1;
	shl.b32 	%r30, %r70, 16;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f2, %f18, %f20, %f2;
	and.b32 	%r30, %r70, -65536;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f2, %f18, %f21, %f2;
	shl.b32 	%r30, %r24, 16;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f22, %f1;
	and.b32 	%r30, %r24, -65536;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f23, %f1;
	shl.b32 	%r30, %r71, 16;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f2, %f18, %f22, %f2;
	and.b32 	%r30, %r71, -65536;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f2, %f18, %f23, %f2;
	shl.b32 	%r30, %r25, 16;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f24, %f1;
	and.b32 	%r30, %r25, -65536;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f25, %f1;
	shl.b32 	%r30, %r72, 16;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f2, %f18, %f24, %f2;
	and.b32 	%r30, %r72, -65536;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f2, %f18, %f25, %f2;
	shl.b32 	%r30, %r26, 16;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f26, %f1;
	and.b32 	%r30, %r26, -65536;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f1, %f18, %f27, %f1;
	shl.b32 	%r30, %r73, 16;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f2, %f18, %f26, %f2;
	and.b32 	%r30, %r73, -65536;
	mov.b32 	%f18, %r30;
	fma.rn.f32 	%f2, %f18, %f27, %f2;
GA_RED:
	shr.u32 	%r14, %r7, 1;
GA_SH:
	setp.eq.u32 	%p2, %r14, 0;
	@%p2 bra 	GA_SH_DONE;
	shfl.sync.bfly.b32 	%f3, %f1, %r14, 31, -1;
	add.f32 	%f1, %f1, %f3;
	shfl.sync.bfly.b32 	%f3, %f2, %r14, 31, -1;
	add.f32 	%f2, %f2, %f3;
	shr.u32 	%r14, %r14, 1;
	bra 	GA_SH;
GA_SH_DONE:
	setp.ne.u32 	%p3, %r10, 0;
	or.pred 	%p3, %p3, !%p1;
	@%p3 bra 	GA_END;
	abs.f32 	%f40, %f1;
	setp.gt.f32 	%p14, %f40, 0f41200000;
	mul.f32 	%f41, %f1, 0f4038AA3B;
	ex2.approx.ftz.f32 	%f41, %f41;
	sub.f32 	%f42, %f41, 0f3F800000;
	add.f32 	%f43, %f41, 0f3F800000;
	div.rn.f32 	%f31, %f42, %f43;
	mov.b32 	%r49, %f1;
	and.b32 	%r49, %r49, 0x80000000;
	or.b32 	%r49, %r49, 0x3F800000;
	mov.b32 	%f40, %r49;
	selp.f32 	%f31, %f40, %f31, %p14;
	abs.f32 	%f40, %f2;
	setp.gt.f32 	%p14, %f40, 0f41200000;
	mul.f32 	%f41, %f2, 0f4038AA3B;
	ex2.approx.ftz.f32 	%f41, %f41;
	sub.f32 	%f42, %f41, 0f3F800000;
	add.f32 	%f43, %f41, 0f3F800000;
	div.rn.f32 	%f32, %f42, %f43;
	mov.b32 	%r49, %f2;
	and.b32 	%r49, %r49, 0x80000000;
	or.b32 	%r49, %r49, 0x3F800000;
	mov.b32 	%f40, %r49;
	selp.f32 	%f32, %f40, %f32, %p14;
	// x at xm + (4 b hidden + j), m one hidden beyond.
	shl.b32 	%r15, %r5, 2;
	mul.lo.u32 	%r15, %r15, %r1;
	add.u32 	%r15, %r15, %r9;
	mul.wide.u32 	%rd10, %r15, 4;
	add.s64 	%rd10, %rd4, %rd10;
	mul.wide.u32 	%rd11, %r1, 4;
	add.s64 	%rd11, %rd10, %rd11;
	ld.global.f32 	%f33, [%rd10];
	ld.global.f32 	%f34, [%rd11];
	sub.f32 	%f35, 0f3F800000, %f32;
	mul.f32 	%f36, %f33, %f35;
	fma.rn.f32 	%f37, %f34, %f31, %f36;
	st.global.f32 	[%rd10], %f37;
GA_END:
	ret;
}

// rows_rmsnorm_f32(x, norm, out, hidden, stride, eps): out[b] = x[b] / sqrt(sum(x[b]^2) /
// hidden + eps) * norm[b] (rmsnorm_f32's formula, input_stage_f32's sums), row b of x at b
// stride floats; one block a row (block 512).
.visible .entry rows_rmsnorm_f32(
	.param .u64 rn_x,
	.param .u64 rn_norm,
	.param .u64 rn_out,
	.param .u32 rn_hidden,
	.param .u32 rn_stride,
	.param .f32 rn_eps
)
{
	.reg .pred 	%p<24>;
	.reg .b32 	%r<100>;
	.reg .f32 	%f<16>;
	.reg .b64 	%rd<16>;
	.reg .b32 	%r_tid, %r_warp, %r_lane, %r_h, %r_b;
	.reg .f32 	%f_hf, %f_eps;
	.shared .align 4 .f32 is_red[64];

	ld.param.u64 	%rd1, [rn_x];
	ld.param.u64 	%rd2, [rn_norm];
	ld.param.u64 	%rd3, [rn_out];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	ld.param.u32 	%r_h, [rn_hidden];
	ld.param.u32 	%r1, [rn_stride];
	ld.param.f32 	%f_eps, [rn_eps];
	mov.u32 	%r_b, %ctaid.x;
	mov.u32 	%r_tid, %tid.x;
	shr.u32 	%r_warp, %r_tid, 5;
	and.b32 	%r_lane, %r_tid, 31;
	cvt.rn.f32.u32 	%f_hf, %r_h;
	mul.wide.u32 	%rd4, %r_b, %r1;
	shl.b64 	%rd4, %rd4, 2;
	add.s64 	%rd4, %rd1, %rd4;
	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r16, %r_tid;
RN_SS:
	setp.ge.u32 	%p5, %r16, %r_h;
	@%p5 bra 	RN_SS_DONE;
	mul.wide.u32 	%rd5, %r16, 4;
	add.s64 	%rd5, %rd4, %rd5;
	ld.global.f32 	%f4, [%rd5];
	fma.rn.f32 	%f2, %f4, %f4, %f2;
	add.u32 	%r16, %r16, 512;
	bra 	RN_SS;
RN_SS_DONE:
	shfl.sync.bfly.b32 	%f5, %f2, 16, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 8, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 4, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 2, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 1, 31, -1;
	add.f32 	%f2, %f2, %f5;
	mov.u32 	%r90, is_red;
	shl.b32 	%r91, %r_warp, 2;
	add.u32 	%r91, %r90, %r91;
	setp.eq.u32 	%p20, %r_lane, 0;
	@%p20 st.shared.f32 	[%r91], %f2;
	bar.sync 	0;
	setp.ne.u32 	%p21, %r_warp, 0;
	@%p21 bra 	RN_NX_WAIT;
	mov.f32 	%f2, 0f00000000;
	setp.lt.u32 	%p22, %r_lane, 16;
	shl.b32 	%r92, %r_lane, 2;
	add.u32 	%r92, %r90, %r92;
	@%p22 ld.shared.f32 	%f2, [%r92];
	shfl.sync.bfly.b32 	%f5, %f2, 16, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 8, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 4, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 2, 31, -1;
	add.f32 	%f2, %f2, %f5;
	shfl.sync.bfly.b32 	%f5, %f2, 1, 31, -1;
	add.f32 	%f2, %f2, %f5;
	@%p20 st.shared.f32 	[%r90+128], %f2;
RN_NX_WAIT:
	bar.sync 	0;
	ld.shared.f32 	%f2, [%r90+128];
	bar.sync 	0;
	div.rn.f32 	%f6, %f2, %f_hf;
	add.f32 	%f6, %f6, %f_eps;
	sqrt.rn.f32 	%f6, %f6;
	rcp.rn.f32 	%f6, %f6;
	mul.wide.u32 	%rd6, %r_b, %r_h;
	shl.b64 	%rd6, %rd6, 2;
	add.s64 	%rd7, %rd2, %rd6;
	add.s64 	%rd8, %rd3, %rd6;
	mov.u32 	%r16, %r_tid;
RN_OUT:
	setp.ge.u32 	%p5, %r16, %r_h;
	@%p5 bra 	RN_END;
	mul.wide.u32 	%rd5, %r16, 4;
	add.s64 	%rd9, %rd4, %rd5;
	ld.global.f32 	%f4, [%rd9];
	add.s64 	%rd10, %rd7, %rd5;
	ld.global.nc.f32 	%f8, [%rd10];
	mul.f32 	%f4, %f4, %f6;
	mul.f32 	%f4, %f4, %f8;
	add.s64 	%rd11, %rd8, %rd5;
	st.global.f32 	[%rd11], %f4;
	add.u32 	%r16, %r16, 512;
	bra 	RN_OUT;
RN_END:
	ret;
}

// qkv_post_f32(proj, q_scale, k_conv, v_conv, k_state, v_state, rel_scale, rel_proj, q_out,
// k_out, v_out, rel_out, sink_out, taus, cursor, q_off, k_off, v_off, r_off, kt_off, vt_off,
// s_off, heads, kv_heads, taps, dynamic, range, d_rel, tau_on, tau_len, qk_clip, rel_clip, eps):
// everything between a layer's projections (read from proj at the offsets) and its KV append,
// one block of 128 threads a head (thread t element t), tau = taus[min(cursor[0], tau_len -
// 1)] when tau_on (the global layers' log scaling) and 1 otherwise:
//   blocks [0, heads): q = clipL2(proj[q_off + 128 h + t] q_scale[128 h + t]) tau -> q_out, and
//     thread 0 copies the sink logit proj[s_off + h] -> sink_out[h];
//   blocks [heads, heads + kv_heads): K channel 128 h + t's short convolution (short_conv_f32;
//     dynamic: the taps proj[kt_off + taps h + j] added, by lag), clipL2'd -> k_out;
//   the next kv_heads: V's convolution (vt_off), the value RMS norm (eps) -> v_out;
//   the last heads blocks: Phase 4's rel_clip_table_f32 for head h (r at r_off) -> rel_out.
// clipL2 is v min(clip / (sqrt(sum(v^2)) + 1e-6), 1) when clip > 0. A block past the four
// spans, or a thread past 127, returns at once.
.visible .entry qkv_post_f32(
	.param .u64 qp_proj,
	.param .u64 qp_q_scale,
	.param .u64 qp_k_conv,
	.param .u64 qp_v_conv,
	.param .u64 qp_k_state,
	.param .u64 qp_v_state,
	.param .u64 qp_rel_scale,
	.param .u64 qp_rel_proj,
	.param .u64 qp_q_out,
	.param .u64 qp_k_out,
	.param .u64 qp_v_out,
	.param .u64 qp_rel_out,
	.param .u64 qp_sink_out,
	.param .u64 qp_taus,
	.param .u64 qp_cursor,
	.param .u32 qp_q_off,
	.param .u32 qp_k_off,
	.param .u32 qp_v_off,
	.param .u32 qp_r_off,
	.param .u32 qp_kt_off,
	.param .u32 qp_vt_off,
	.param .u32 qp_s_off,
	.param .u32 qp_heads,
	.param .u32 qp_kv_heads,
	.param .u32 qp_taps,
	.param .u32 qp_dynamic,
	.param .u32 qp_range,
	.param .u32 qp_d_rel,
	.param .u32 qp_tau_on,
	.param .u32 qp_tau_len,
	.param .f32 qp_qk_clip,
	.param .f32 qp_rel_clip,
	.param .f32 qp_eps
)
{
	.reg .pred 	%p<32>;
	.reg .b32 	%r<80>;
	.reg .f32 	%f<80>;
	.reg .b64 	%rd<48>;
	.reg .b32 	%r_tid, %r_warp, %r_lane, %r_blk, %r_hb;
	.reg .f32 	%f_qkclip, %f_relclip, %f_eps, %f_tau;
	.shared .align 4 .f32 qp_red[4];
	.shared .align 4 .f32 qp_v[128];

	ld.param.u64 	%rd1, [qp_proj];
	cvta.to.global.u64 	%rd1, %rd1;
	ld.param.u64 	%rd2, [qp_q_scale];
	cvta.to.global.u64 	%rd2, %rd2;
	ld.param.u64 	%rd3, [qp_k_conv];
	cvta.to.global.u64 	%rd3, %rd3;
	ld.param.u64 	%rd4, [qp_v_conv];
	cvta.to.global.u64 	%rd4, %rd4;
	ld.param.u64 	%rd5, [qp_k_state];
	cvta.to.global.u64 	%rd5, %rd5;
	ld.param.u64 	%rd6, [qp_v_state];
	cvta.to.global.u64 	%rd6, %rd6;
	ld.param.u64 	%rd7, [qp_rel_scale];
	cvta.to.global.u64 	%rd7, %rd7;
	ld.param.u64 	%rd8, [qp_rel_proj];
	cvta.to.global.u64 	%rd8, %rd8;
	ld.param.u64 	%rd9, [qp_q_out];
	cvta.to.global.u64 	%rd9, %rd9;
	ld.param.u64 	%rd10, [qp_k_out];
	cvta.to.global.u64 	%rd10, %rd10;
	ld.param.u64 	%rd11, [qp_v_out];
	cvta.to.global.u64 	%rd11, %rd11;
	ld.param.u64 	%rd12, [qp_rel_out];
	cvta.to.global.u64 	%rd12, %rd12;
	ld.param.u64 	%rd13, [qp_sink_out];
	cvta.to.global.u64 	%rd13, %rd13;
	ld.param.u64 	%rd14, [qp_taus];
	cvta.to.global.u64 	%rd14, %rd14;
	ld.param.u64 	%rd15, [qp_cursor];
	cvta.to.global.u64 	%rd15, %rd15;
	ld.param.u32 	%r1, [qp_q_off];
	ld.param.u32 	%r2, [qp_k_off];
	ld.param.u32 	%r3, [qp_v_off];
	ld.param.u32 	%r4, [qp_r_off];
	ld.param.u32 	%r5, [qp_kt_off];
	ld.param.u32 	%r6, [qp_vt_off];
	ld.param.u32 	%r7, [qp_s_off];
	ld.param.u32 	%r8, [qp_heads];
	ld.param.u32 	%r9, [qp_kv_heads];
	ld.param.u32 	%r10, [qp_taps];
	ld.param.u32 	%r11, [qp_dynamic];
	ld.param.u32 	%r12, [qp_range];
	ld.param.u32 	%r13, [qp_d_rel];
	ld.param.u32 	%r14, [qp_tau_on];
	ld.param.u32 	%r15, [qp_tau_len];
	ld.param.f32 	%f_qkclip, [qp_qk_clip];
	ld.param.f32 	%f_relclip, [qp_rel_clip];
	ld.param.f32 	%f_eps, [qp_eps];
	mov.u32 	%r_blk, %ctaid.x;
	mov.u32 	%r_tid, %tid.x;
	setp.ge.u32 	%p1, %r_tid, 128;
	@%p1 bra 	QP_END;
	shr.u32 	%r_warp, %r_tid, 5;
	and.b32 	%r_lane, %r_tid, 31;
	// tau at the cursor's position (global layers), else 1.
	mov.f32 	%f_tau, 0f3F800000;
	setp.eq.u32 	%p1, %r14, 0;
	@%p1 bra 	QP_TAU_DONE;
	ld.global.u32 	%r40, [%rd15];
	sub.u32 	%r41, %r15, 1;
	min.u32 	%r40, %r40, %r41;
	mul.wide.u32 	%rd30, %r40, 4;
	add.s64 	%rd30, %rd14, %rd30;
	ld.global.f32 	%f_tau, [%rd30];
QP_TAU_DONE:
	setp.lt.u32 	%p1, %r_blk, %r8;
	@%p1 bra 	QP_Q;
	sub.u32 	%r_hb, %r_blk, %r8;
	setp.lt.u32 	%p1, %r_hb, %r9;
	@%p1 bra 	QP_K;
	sub.u32 	%r_hb, %r_hb, %r9;
	setp.lt.u32 	%p1, %r_hb, %r9;
	@%p1 bra 	QP_V;
	sub.u32 	%r_hb, %r_hb, %r9;
	setp.lt.u32 	%p1, %r_hb, %r8;
	@%p1 bra 	QP_REL;
	bra 	QP_END;
QP_Q:
	shl.b32 	%r20, %r_blk, 7;
	add.u32 	%r20, %r20, %r_tid;
	add.u32 	%r21, %r1, %r20;
	mul.wide.u32 	%rd20, %r21, 4;
	add.s64 	%rd20, %rd1, %rd20;
	ld.global.f32 	%f9, [%rd20];
	mul.wide.u32 	%rd21, %r20, 4;
	add.s64 	%rd22, %rd2, %rd21;
	ld.global.f32 	%f10, [%rd22];
	mul.f32 	%f9, %f9, %f10;
	setp.gt.f32 	%p7, %f_qkclip, 0f00000000;
	@!%p7 bra 	QP_Q_CLIP_DONE;
	// clipL2: v * min(clip / (sqrt(sum(v^2)) + 1e-6), 1).
	mul.f32 	%f62, %f9, %f9;
	shfl.sync.bfly.b32 	%f60, %f62, 16, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 8, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 4, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 2, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 1, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shl.b32 	%r60, %r_warp, 2;
	mov.u32 	%r61, qp_red;
	add.u32 	%r60, %r61, %r60;
	setp.eq.u32 	%p20, %r_lane, 0;
	@%p20 st.shared.f32 	[%r60], %f62;
	bar.sync 	0;
	ld.shared.f32 	%f63, [%r61];
	ld.shared.f32 	%f61, [%r61+4];
	add.f32 	%f63, %f63, %f61;
	ld.shared.f32 	%f61, [%r61+8];
	add.f32 	%f63, %f63, %f61;
	ld.shared.f32 	%f61, [%r61+12];
	add.f32 	%f63, %f63, %f61;
	bar.sync 	0;
	sqrt.rn.f32 	%f63, %f63;
	add.f32 	%f63, %f63, 0f358637BD;
	div.rn.f32 	%f64, %f_qkclip, %f63;
	min.f32 	%f64, %f64, 0f3F800000;
	mul.f32 	%f9, %f9, %f64;
QP_Q_CLIP_DONE:
	mul.f32 	%f9, %f9, %f_tau;
	add.s64 	%rd23, %rd9, %rd21;
	st.global.f32 	[%rd23], %f9;
	setp.ne.u32 	%p8, %r_tid, 0;
	@%p8 bra 	QP_END;
	add.u32 	%r22, %r7, %r_blk;
	mul.wide.u32 	%rd24, %r22, 4;
	add.s64 	%rd24, %rd1, %rd24;
	ld.global.f32 	%f11, [%rd24];
	mul.wide.u32 	%rd25, %r_blk, 4;
	add.s64 	%rd25, %rd13, %rd25;
	st.global.f32 	[%rd25], %f11;
	bra 	QP_END;
QP_K:
	// channel c = kv head * 128 + t of the K rows: the causal short convolution (short_conv_f32,
	// fixed or projected taps), then its head norm.
	shl.b32 	%r20, %r_hb, 7;
	add.u32 	%r20, %r20, %r_tid;
	mul.lo.u32 	%r21, %r9, 128;
	add.u32 	%r22, %r2, %r20;
	mul.wide.u32 	%rd20, %r22, 4;
	add.s64 	%rd20, %rd1, %rd20;
	ld.global.f32 	%f1, [%rd20];
	mad.lo.u32 	%r23, %r_hb, %r10, %r5;
	sub.u32 	%r24, %r10, 1;
	setp.ne.u32 	%p2, %r11, 0;
	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r25, 0;
QP_K_TAP:
	setp.ge.u32 	%p3, %r25, %r10;
	@%p3 bra 	QP_K_TAP_DONE;
	mad.lo.u32 	%r26, %r25, %r21, %r20;
	mul.wide.u32 	%rd21, %r26, 4;
	add.s64 	%rd22, %rd3, %rd21;
	ld.global.f32 	%f3, [%rd22];
	sub.u32 	%r27, %r24, %r25;
	selp.b32 	%r28, %r27, %r25, %p2;
	@!%p2 bra 	QP_K_COEF;
	add.u32 	%r29, %r23, %r25;
	mul.wide.u32 	%rd23, %r29, 4;
	add.s64 	%rd23, %rd1, %rd23;
	ld.global.f32 	%f4, [%rd23];
	add.f32 	%f3, %f3, %f4;
QP_K_COEF:
	mov.f32 	%f5, %f1;
	setp.ge.u32 	%p4, %r28, %r24;
	@%p4 bra 	QP_K_LAG;
	mad.lo.u32 	%r30, %r28, %r21, %r20;
	mul.wide.u32 	%rd24, %r30, 4;
	add.s64 	%rd24, %rd5, %rd24;
	ld.global.f32 	%f5, [%rd24];
QP_K_LAG:
	fma.rn.f32 	%f2, %f5, %f3, %f2;
	add.u32 	%r25, %r25, 1;
	bra 	QP_K_TAP;
QP_K_TAP_DONE:
	add.f32 	%f2, %f2, %f1;
	selp.b32 	%r31, 2, 1, %p2;
	mad.lo.u32 	%r32, %r10, %r31, 1;
	cvt.rn.f32.u32 	%f6, %r32;
	sqrt.rn.f32 	%f7, %f6;
	div.rn.f32 	%f8, 0f3F800000, %f7;
	mul.f32 	%f9, %f2, %f8;
	// the state shifts; x becomes its newest row.
	setp.eq.u32 	%p5, %r24, 0;
	@%p5 bra 	QP_K_SHIFT_DONE;
	mov.u32 	%r33, 0;
QP_K_SHIFT:
	add.u32 	%r34, %r33, 1;
	setp.ge.u32 	%p6, %r34, %r24;
	@%p6 bra 	QP_K_SHIFT_LAST;
	mad.lo.u32 	%r35, %r34, %r21, %r20;
	mul.wide.u32 	%rd25, %r35, 4;
	add.s64 	%rd25, %rd5, %rd25;
	ld.global.f32 	%f10, [%rd25];
	mad.lo.u32 	%r36, %r33, %r21, %r20;
	mul.wide.u32 	%rd26, %r36, 4;
	add.s64 	%rd26, %rd5, %rd26;
	st.global.f32 	[%rd26], %f10;
	mov.u32 	%r33, %r34;
	bra 	QP_K_SHIFT;
QP_K_SHIFT_LAST:
	mad.lo.u32 	%r36, %r33, %r21, %r20;
	mul.wide.u32 	%rd26, %r36, 4;
	add.s64 	%rd26, %rd5, %rd26;
	st.global.f32 	[%rd26], %f1;
QP_K_SHIFT_DONE:
	setp.gt.f32 	%p7, %f_qkclip, 0f00000000;
	@!%p7 bra 	QP_K_CLIP_DONE;
	// clipL2: v * min(clip / (sqrt(sum(v^2)) + 1e-6), 1).
	mul.f32 	%f62, %f9, %f9;
	shfl.sync.bfly.b32 	%f60, %f62, 16, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 8, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 4, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 2, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 1, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shl.b32 	%r60, %r_warp, 2;
	mov.u32 	%r61, qp_red;
	add.u32 	%r60, %r61, %r60;
	setp.eq.u32 	%p20, %r_lane, 0;
	@%p20 st.shared.f32 	[%r60], %f62;
	bar.sync 	0;
	ld.shared.f32 	%f63, [%r61];
	ld.shared.f32 	%f61, [%r61+4];
	add.f32 	%f63, %f63, %f61;
	ld.shared.f32 	%f61, [%r61+8];
	add.f32 	%f63, %f63, %f61;
	ld.shared.f32 	%f61, [%r61+12];
	add.f32 	%f63, %f63, %f61;
	bar.sync 	0;
	sqrt.rn.f32 	%f63, %f63;
	add.f32 	%f63, %f63, 0f358637BD;
	div.rn.f32 	%f64, %f_qkclip, %f63;
	min.f32 	%f64, %f64, 0f3F800000;
	mul.f32 	%f9, %f9, %f64;
QP_K_CLIP_DONE:
	mul.wide.u32 	%rd27, %r20, 4;
	add.s64 	%rd27, %rd10, %rd27;
	st.global.f32 	[%rd27], %f9;
	bra 	QP_END;
QP_V:
	// channel c = kv head * 128 + t of the V rows: the causal short convolution (short_conv_f32,
	// fixed or projected taps), then its head norm.
	shl.b32 	%r20, %r_hb, 7;
	add.u32 	%r20, %r20, %r_tid;
	mul.lo.u32 	%r21, %r9, 128;
	add.u32 	%r22, %r3, %r20;
	mul.wide.u32 	%rd20, %r22, 4;
	add.s64 	%rd20, %rd1, %rd20;
	ld.global.f32 	%f1, [%rd20];
	mad.lo.u32 	%r23, %r_hb, %r10, %r6;
	sub.u32 	%r24, %r10, 1;
	setp.ne.u32 	%p2, %r11, 0;
	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r25, 0;
QP_V_TAP:
	setp.ge.u32 	%p3, %r25, %r10;
	@%p3 bra 	QP_V_TAP_DONE;
	mad.lo.u32 	%r26, %r25, %r21, %r20;
	mul.wide.u32 	%rd21, %r26, 4;
	add.s64 	%rd22, %rd4, %rd21;
	ld.global.f32 	%f3, [%rd22];
	sub.u32 	%r27, %r24, %r25;
	selp.b32 	%r28, %r27, %r25, %p2;
	@!%p2 bra 	QP_V_COEF;
	add.u32 	%r29, %r23, %r25;
	mul.wide.u32 	%rd23, %r29, 4;
	add.s64 	%rd23, %rd1, %rd23;
	ld.global.f32 	%f4, [%rd23];
	add.f32 	%f3, %f3, %f4;
QP_V_COEF:
	mov.f32 	%f5, %f1;
	setp.ge.u32 	%p4, %r28, %r24;
	@%p4 bra 	QP_V_LAG;
	mad.lo.u32 	%r30, %r28, %r21, %r20;
	mul.wide.u32 	%rd24, %r30, 4;
	add.s64 	%rd24, %rd6, %rd24;
	ld.global.f32 	%f5, [%rd24];
QP_V_LAG:
	fma.rn.f32 	%f2, %f5, %f3, %f2;
	add.u32 	%r25, %r25, 1;
	bra 	QP_V_TAP;
QP_V_TAP_DONE:
	add.f32 	%f2, %f2, %f1;
	selp.b32 	%r31, 2, 1, %p2;
	mad.lo.u32 	%r32, %r10, %r31, 1;
	cvt.rn.f32.u32 	%f6, %r32;
	sqrt.rn.f32 	%f7, %f6;
	div.rn.f32 	%f8, 0f3F800000, %f7;
	mul.f32 	%f9, %f2, %f8;
	// the state shifts; x becomes its newest row.
	setp.eq.u32 	%p5, %r24, 0;
	@%p5 bra 	QP_V_SHIFT_DONE;
	mov.u32 	%r33, 0;
QP_V_SHIFT:
	add.u32 	%r34, %r33, 1;
	setp.ge.u32 	%p6, %r34, %r24;
	@%p6 bra 	QP_V_SHIFT_LAST;
	mad.lo.u32 	%r35, %r34, %r21, %r20;
	mul.wide.u32 	%rd25, %r35, 4;
	add.s64 	%rd25, %rd6, %rd25;
	ld.global.f32 	%f10, [%rd25];
	mad.lo.u32 	%r36, %r33, %r21, %r20;
	mul.wide.u32 	%rd26, %r36, 4;
	add.s64 	%rd26, %rd6, %rd26;
	st.global.f32 	[%rd26], %f10;
	mov.u32 	%r33, %r34;
	bra 	QP_V_SHIFT;
QP_V_SHIFT_LAST:
	mad.lo.u32 	%r36, %r33, %r21, %r20;
	mul.wide.u32 	%rd26, %r36, 4;
	add.s64 	%rd26, %rd6, %rd26;
	st.global.f32 	[%rd26], %f1;
QP_V_SHIFT_DONE:
	// the value norm: v / sqrt(sum(v^2) / 128 + eps).
	mul.f32 	%f62, %f9, %f9;
	shfl.sync.bfly.b32 	%f60, %f62, 16, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 8, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 4, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 2, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 1, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shl.b32 	%r60, %r_warp, 2;
	mov.u32 	%r61, qp_red;
	add.u32 	%r60, %r61, %r60;
	setp.eq.u32 	%p20, %r_lane, 0;
	@%p20 st.shared.f32 	[%r60], %f62;
	bar.sync 	0;
	ld.shared.f32 	%f63, [%r61];
	ld.shared.f32 	%f61, [%r61+4];
	add.f32 	%f63, %f63, %f61;
	ld.shared.f32 	%f61, [%r61+8];
	add.f32 	%f63, %f63, %f61;
	ld.shared.f32 	%f61, [%r61+12];
	add.f32 	%f63, %f63, %f61;
	bar.sync 	0;
	div.rn.f32 	%f63, %f63, 0f43000000;
	add.f32 	%f63, %f63, %f_eps;
	sqrt.rn.f32 	%f63, %f63;
	rcp.rn.f32 	%f63, %f63;
	mul.f32 	%f9, %f9, %f63;
	mul.wide.u32 	%rd27, %r20, 4;
	add.s64 	%rd27, %rd11, %rd27;
	st.global.f32 	[%rd27], %f9;
	bra 	QP_END;
QP_REL:
	// v = r[h] scale[h] (d_rel of them), clipL2 by rel_clip, times tau; then the table.
	mov.f32 	%f9, 0f00000000;
	setp.ge.u32 	%p9, %r_tid, %r13;
	@%p9 bra 	QP_REL_V;
	mad.lo.u32 	%r50, %r_hb, %r13, %r_tid;
	add.u32 	%r51, %r4, %r50;
	mul.wide.u32 	%rd31, %r51, 4;
	add.s64 	%rd31, %rd1, %rd31;
	ld.global.f32 	%f9, [%rd31];
	mul.wide.u32 	%rd32, %r50, 4;
	add.s64 	%rd32, %rd7, %rd32;
	ld.global.f32 	%f12, [%rd32];
	mul.f32 	%f9, %f9, %f12;
QP_REL_V:
	setp.gt.f32 	%p10, %f_relclip, 0f00000000;
	@!%p10 bra 	QP_REL_CLIP_DONE;
	mul.f32 	%f62, %f9, %f9;
	shfl.sync.bfly.b32 	%f60, %f62, 16, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 8, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 4, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 2, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shfl.sync.bfly.b32 	%f60, %f62, 1, 31, -1;
	add.f32 	%f62, %f62, %f60;
	shl.b32 	%r60, %r_warp, 2;
	mov.u32 	%r61, qp_red;
	add.u32 	%r60, %r61, %r60;
	setp.eq.u32 	%p20, %r_lane, 0;
	@%p20 st.shared.f32 	[%r60], %f62;
	bar.sync 	0;
	ld.shared.f32 	%f63, [%r61];
	ld.shared.f32 	%f61, [%r61+4];
	add.f32 	%f63, %f63, %f61;
	ld.shared.f32 	%f61, [%r61+8];
	add.f32 	%f63, %f63, %f61;
	ld.shared.f32 	%f61, [%r61+12];
	add.f32 	%f63, %f63, %f61;
	bar.sync 	0;
	sqrt.rn.f32 	%f63, %f63;
	add.f32 	%f63, %f63, 0f358637BD;
	div.rn.f32 	%f64, %f_relclip, %f63;
	min.f32 	%f64, %f64, 0f3F800000;
	mul.f32 	%f9, %f9, %f64;
QP_REL_CLIP_DONE:
	mul.f32 	%f9, %f9, %f_tau;
	mov.u32 	%r52, qp_v;
	shl.b32 	%r53, %r_tid, 2;
	add.u32 	%r52, %r52, %r53;
	st.shared.f32 	[%r52], %f9;
	bar.sync 	0;
	mov.u32 	%r54, %r_tid;
QP_REL_D:
	setp.ge.u32 	%p11, %r54, %r12;
	@%p11 bra 	QP_END;
	mov.f32 	%f13, 0f00000000;
	mov.u32 	%r55, 0;
QP_REL_J:
	setp.ge.u32 	%p12, %r55, %r13;
	@%p12 bra 	QP_REL_J_DONE;
	mov.u32 	%r56, qp_v;
	shl.b32 	%r57, %r55, 2;
	add.u32 	%r56, %r56, %r57;
	ld.shared.f32 	%f14, [%r56];
	mad.lo.u32 	%r58, %r55, %r12, %r54;
	mul.wide.u32 	%rd33, %r58, 4;
	add.s64 	%rd33, %rd8, %rd33;
	ld.global.f32 	%f15, [%rd33];
	fma.rn.f32 	%f13, %f14, %f15, %f13;
	add.u32 	%r55, %r55, 1;
	bra 	QP_REL_J;
QP_REL_J_DONE:
	mad.lo.u32 	%r59, %r_hb, %r12, %r54;
	mul.wide.u32 	%rd34, %r59, 4;
	add.s64 	%rd34, %rd12, %rd34;
	st.global.f32 	[%rd34], %f13;
	add.u32 	%r54, %r54, 128;
	bra 	QP_REL_D;
QP_END:
	ret;
}

// attn_merge_gate_f32(part_m, part_l, part_acc, sink, gate, out, heads, splits, gate_off): Phase
// 3's split-K stage two (rel_attn_splitk_merge_f32, line for line: M = max(sink, m_s), L =
// e^(sink - M) + sum_s l_s e^(m_s - M), o = sum_s acc_s e^(m_s - M) / L) and the attention gate
// (swiglu_f32 with sigmoid_only: out = o / (1 + e^-g), g = gate[gate_off + 128 h + t]). One
// block a head (block 128, thread t element t). A block past heads, or a thread past 127,
// returns at once.
.visible .entry attn_merge_gate_f32(
	.param .u64 mg6_part_m,
	.param .u64 mg6_part_l,
	.param .u64 mg6_part_acc,
	.param .u64 mg6_sink,
	.param .u64 mg6_gate,
	.param .u64 mg6_out,
	.param .u32 mg6_heads,
	.param .u32 mg6_splits,
	.param .u32 mg6_gate_off
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<16>;
	.reg .f32 	%f<20>;
	.reg .b64 	%rd<24>;

	ld.param.u64 	%rd1, [mg6_part_m];
	ld.param.u64 	%rd2, [mg6_part_l];
	ld.param.u64 	%rd3, [mg6_part_acc];
	ld.param.u64 	%rd4, [mg6_sink];
	ld.param.u64 	%rd5, [mg6_gate];
	ld.param.u64 	%rd6, [mg6_out];
	ld.param.u32 	%r1, [mg6_heads];
	ld.param.u32 	%r2, [mg6_splits];
	ld.param.u32 	%r10, [mg6_gate_off];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;
	mov.u32 	%r3, %ctaid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	MG6_END;
	mov.u32 	%r4, %tid.x;
	setp.ge.u32 	%p1, %r4, 128;
	@%p1 bra 	MG6_END;
	mul.wide.u32 	%rd7, %r3, 4;
	add.s64 	%rd7, %rd4, %rd7;
	ld.global.f32 	%f1, [%rd7];
	mul.lo.u32 	%r5, %r3, %r2;
	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd9, %rd1, %rd8;
	add.s64 	%rd10, %rd2, %rd8;
	mov.f32 	%f2, %f1;
	mov.u32 	%r6, 0;
MG6_MAX:
	setp.ge.u32 	%p2, %r6, %r2;
	@%p2 bra 	MG6_MAX_DONE;
	mul.wide.u32 	%rd11, %r6, 4;
	add.s64 	%rd12, %rd9, %rd11;
	ld.global.f32 	%f3, [%rd12];
	max.f32 	%f2, %f2, %f3;
	add.u32 	%r6, %r6, 1;
	bra 	MG6_MAX;
MG6_MAX_DONE:
	sub.f32 	%f4, %f1, %f2;
	mul.f32 	%f4, %f4, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f5, %f4;
	mov.f32 	%f6, 0f00000000;
	mov.u32 	%r6, 0;
MG6_MERGE:
	setp.ge.u32 	%p2, %r6, %r2;
	@%p2 bra 	MG6_MERGE_DONE;
	mul.wide.u32 	%rd11, %r6, 4;
	add.s64 	%rd12, %rd9, %rd11;
	ld.global.f32 	%f7, [%rd12];
	add.s64 	%rd13, %rd10, %rd11;
	ld.global.f32 	%f8, [%rd13];
	sub.f32 	%f9, %f7, %f2;
	mul.f32 	%f9, %f9, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f9, %f9;
	fma.rn.f32 	%f5, %f8, %f9, %f5;
	add.u32 	%r7, %r5, %r6;
	shl.b32 	%r8, %r7, 7;
	add.u32 	%r8, %r8, %r4;
	mul.wide.u32 	%rd14, %r8, 4;
	add.s64 	%rd15, %rd3, %rd14;
	ld.global.f32 	%f10, [%rd15];
	fma.rn.f32 	%f6, %f10, %f9, %f6;
	add.u32 	%r6, %r6, 1;
	bra 	MG6_MERGE;
MG6_MERGE_DONE:
	div.rn.f32 	%f11, %f6, %f5;
	shl.b32 	%r9, %r3, 7;
	add.u32 	%r9, %r9, %r4;
	add.u32 	%r11, %r10, %r9;
	mul.wide.u32 	%rd16, %r11, 4;
	add.s64 	%rd16, %rd5, %rd16;
	ld.global.f32 	%f12, [%rd16];
	mul.f32 	%f13, %f12, 0fBFB8AA3B;
	ex2.approx.ftz.f32 	%f14, %f13;
	add.f32 	%f15, %f14, 0f3F800000;
	div.rn.f32 	%f16, 0f3F800000, %f15;
	mul.f32 	%f17, %f16, %f11;
	mul.wide.u32 	%rd17, %r9, 4;
	add.s64 	%rd17, %rd6, %rd17;
	st.global.f32 	[%rd17], %f17;
MG6_END:
	ret;
}

// q8_head_argmax_f32(q, s, b, x, logits, part_val, part_idx, rows, k, cap): the head, its soft cap and a first argmax
// stage: warp gw = 8 ctaid + warp takes rows gw, gw + 8 nctaid, ... (one row at a time as
// q8_gemv3_f32 computes it), writes logits[r] = cap tanh(y / cap) (logit_softcap_argmax_f32's
// cap, cap > 0; y itself otherwise), and keeps the largest capped value (a NaN ranks as -inf, a
// tie keeps the lower row, as rows rise) in part_val[gw] and part_idx[gw] (-inf and u32::MAX
// when it had no row). argmax_final_f32 reduces the parts.
.visible .entry q8_head_argmax_f32(
	.param .u64 q8h_q,
	.param .u64 q8h_s,
	.param .u64 q8h_b,
	.param .u64 q8h_x,
	.param .u64 q8h_logits,
	.param .u64 q8h_part_val,
	.param .u64 q8h_part_idx,
	.param .u32 q8h_rows,
	.param .u32 q8h_k,
	.param .f32 q8h_cap
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<64>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<40>;
	.reg .b32 	%r_magic, %r_sc;
	.reg .b32 	%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3, %r_g0, %r_t0;
	.reg .b16 	%rs_s0, %rs_b0;
	.reg .b64 	%rd_a0, %rd_b0, %rd_c0, %rd_d0;
	.reg .f32 	%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3, %f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7, %f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11, %f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15, %f_dot0, %f_sx0, %f_q0;
	.reg .b32 	%r_w1_0, %r_w1_1, %r_w1_2, %r_w1_3, %r_g1, %r_t1;
	.reg .b16 	%rs_s1, %rs_b1;
	.reg .b64 	%rd_a1, %rd_b1, %rd_c1, %rd_d1;
	.reg .f32 	%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3, %f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7, %f_x1_8, %f_x1_9, %f_x1_10, %f_x1_11, %f_x1_12, %f_x1_13, %f_x1_14, %f_x1_15, %f_dot1, %f_sx1, %f_q1;
	.reg .f32 	%f_cap, %f_best;
	.reg .b32 	%r_best, %r_gw, %r_nw;

	ld.param.u64 	%rd1, [q8h_q];
	cvta.to.global.u64 	%rd1, %rd1;
	ld.param.u64 	%rd2, [q8h_s];
	cvta.to.global.u64 	%rd2, %rd2;
	ld.param.u64 	%rd3, [q8h_b];
	cvta.to.global.u64 	%rd3, %rd3;
	ld.param.u64 	%rd4, [q8h_x];
	cvta.to.global.u64 	%rd4, %rd4;
	ld.param.u64 	%rd5, [q8h_logits];
	cvta.to.global.u64 	%rd5, %rd5;
	ld.param.u64 	%rd6, [q8h_part_val];
	cvta.to.global.u64 	%rd6, %rd6;
	ld.param.u64 	%rd7, [q8h_part_idx];
	cvta.to.global.u64 	%rd7, %rd7;
	ld.param.u32 	%r1, [q8h_rows];
	ld.param.u32 	%r2, [q8h_k];
	ld.param.f32 	%f_cap, [q8h_cap];
	mov.u32 	%r8, %ctaid.x;
	mov.u32 	%r9, %tid.x;
	shr.u32 	%r11, %r9, 5;
	and.b32 	%r12, %r9, 31;
	shl.b32 	%r_gw, %r8, 3;
	add.u32 	%r_gw, %r_gw, %r11;
	mov.u32 	%r13, %nctaid.x;
	shl.b32 	%r_nw, %r13, 3;
	mov.f32 	%f_best, 0fFF800000;
	mov.u32 	%r_best, 0xFFFFFFFF;
	mov.u32 	%r10, %r_gw;
Q8H_ROW:
	setp.ge.u32 	%p1, %r10, %r1;
	@%p1 bra 	Q8H_PART;
	mul.wide.u32 	%rd20, %r10, %r2;
	add.s64 	%rd20, %rd1, %rd20;
	shr.u32 	%r20, %r2, 6;
	mul.wide.u32 	%rd21, %r10, %r20;
	shl.b64 	%rd21, %rd21, 1;
	add.s64 	%rd22, %rd2, %rd21;
	add.s64 	%rd23, %rd3, %rd21;
	shr.u32 	%r21, %r2, 4;
	mov.u32 	%r_magic, 0x4B000000;
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r40, %r12;
Q8H_LOOPU:
	add.u32 	%r41, %r40, 32;
	setp.ge.u32 	%p10, %r41, %r21;
	@%p10 bra 	Q8H_TAIL;
	mul.wide.u32 	%rd_a0, %r40, 16;
	add.s64 	%rd_a0, %rd20, %rd_a0;
	ld.global.nc.v4.u32 	{%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3}, [%rd_a0];
	shr.u32 	%r_g0, %r40, 2;
	mul.wide.u32 	%rd_b0, %r_g0, 2;
	add.s64 	%rd_c0, %rd22, %rd_b0;
	ld.global.nc.u16 	%rs_s0, [%rd_c0];
	add.s64 	%rd_c0, %rd23, %rd_b0;
	ld.global.nc.u16 	%rs_b0, [%rd_c0];
	mul.wide.u32 	%rd_d0, %r40, 64;
	add.s64 	%rd_d0, %rd4, %rd_d0;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd_d0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd_d0+16];
	ld.global.nc.v4.f32 	{%f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11}, [%rd_d0+32];
	ld.global.nc.v4.f32 	{%f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15}, [%rd_d0+48];
	add.u32 	%r42, %r40, 32;
	mul.wide.u32 	%rd_a1, %r42, 16;
	add.s64 	%rd_a1, %rd20, %rd_a1;
	ld.global.nc.v4.u32 	{%r_w1_0, %r_w1_1, %r_w1_2, %r_w1_3}, [%rd_a1];
	shr.u32 	%r_g1, %r42, 2;
	mul.wide.u32 	%rd_b1, %r_g1, 2;
	add.s64 	%rd_c1, %rd22, %rd_b1;
	ld.global.nc.u16 	%rs_s1, [%rd_c1];
	add.s64 	%rd_c1, %rd23, %rd_b1;
	ld.global.nc.u16 	%rs_b1, [%rd_c1];
	mul.wide.u32 	%rd_d1, %r42, 64;
	add.s64 	%rd_d1, %rd4, %rd_d1;
	ld.global.nc.v4.f32 	{%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3}, [%rd_d1];
	ld.global.nc.v4.f32 	{%f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7}, [%rd_d1+16];
	ld.global.nc.v4.f32 	{%f_x1_8, %f_x1_9, %f_x1_10, %f_x1_11}, [%rd_d1+32];
	ld.global.nc.v4.f32 	{%f_x1_12, %f_x1_13, %f_x1_14, %f_x1_15}, [%rd_d1+48];
	mov.f32 	%f_dot0, 0f00000000;
	mov.f32 	%f_sx0, 0f00000000;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_0, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_0;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_1, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_1;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_2, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_2;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_3, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_3;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_4, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_4;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_5, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_5;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_6, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_6;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_7, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_7;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_8, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_8;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_9, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_9;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_10, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_10;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_11, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_11;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_12, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_12;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_13, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_13;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_14, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_14;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_15, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_15;
	cvt.u32.u16 	%r_t0, %rs_s0;
	shl.b32 	%r_t0, %r_t0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_dot0, %f1;
	cvt.u32.u16 	%r_t0, %rs_b0;
	shl.b32 	%r_t0, %r_t0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_sx0, %f1;
	mov.f32 	%f_dot1, 0f00000000;
	mov.f32 	%f_sx1, 0f00000000;
	prmt.b32 	%r_t1, %r_w1_0, %r_magic, 30016;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_0, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_0;
	prmt.b32 	%r_t1, %r_w1_0, %r_magic, 30017;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_1, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_1;
	prmt.b32 	%r_t1, %r_w1_0, %r_magic, 30018;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_2, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_2;
	prmt.b32 	%r_t1, %r_w1_0, %r_magic, 30019;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_3, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_3;
	prmt.b32 	%r_t1, %r_w1_1, %r_magic, 30016;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_4, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_4;
	prmt.b32 	%r_t1, %r_w1_1, %r_magic, 30017;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_5, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_5;
	prmt.b32 	%r_t1, %r_w1_1, %r_magic, 30018;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_6, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_6;
	prmt.b32 	%r_t1, %r_w1_1, %r_magic, 30019;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_7, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_7;
	prmt.b32 	%r_t1, %r_w1_2, %r_magic, 30016;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_8, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_8;
	prmt.b32 	%r_t1, %r_w1_2, %r_magic, 30017;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_9, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_9;
	prmt.b32 	%r_t1, %r_w1_2, %r_magic, 30018;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_10, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_10;
	prmt.b32 	%r_t1, %r_w1_2, %r_magic, 30019;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_11, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_11;
	prmt.b32 	%r_t1, %r_w1_3, %r_magic, 30016;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_12, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_12;
	prmt.b32 	%r_t1, %r_w1_3, %r_magic, 30017;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_13, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_13;
	prmt.b32 	%r_t1, %r_w1_3, %r_magic, 30018;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_14, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_14;
	prmt.b32 	%r_t1, %r_w1_3, %r_magic, 30019;
	mov.b32 	%f_q1, %r_t1;
	sub.f32 	%f_q1, %f_q1, 0f4B000000;
	fma.rn.f32 	%f_dot1, %f_q1, %f_x1_15, %f_dot1;
	add.f32 	%f_sx1, %f_sx1, %f_x1_15;
	cvt.u32.u16 	%r_t1, %rs_s1;
	shl.b32 	%r_t1, %r_t1, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_dot1, %f1;
	cvt.u32.u16 	%r_t1, %rs_b1;
	shl.b32 	%r_t1, %r_t1, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_sx1, %f1;
	add.u32 	%r40, %r40, 64;
	bra 	Q8H_LOOPU;
Q8H_TAIL:
	setp.ge.u32 	%p10, %r40, %r21;
	@%p10 bra 	Q8H_RED;
	mul.wide.u32 	%rd_a0, %r40, 16;
	add.s64 	%rd_a0, %rd20, %rd_a0;
	ld.global.nc.v4.u32 	{%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3}, [%rd_a0];
	shr.u32 	%r_g0, %r40, 2;
	mul.wide.u32 	%rd_b0, %r_g0, 2;
	add.s64 	%rd_c0, %rd22, %rd_b0;
	ld.global.nc.u16 	%rs_s0, [%rd_c0];
	add.s64 	%rd_c0, %rd23, %rd_b0;
	ld.global.nc.u16 	%rs_b0, [%rd_c0];
	mul.wide.u32 	%rd_d0, %r40, 64;
	add.s64 	%rd_d0, %rd4, %rd_d0;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd_d0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd_d0+16];
	ld.global.nc.v4.f32 	{%f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11}, [%rd_d0+32];
	ld.global.nc.v4.f32 	{%f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15}, [%rd_d0+48];
	mov.f32 	%f_dot0, 0f00000000;
	mov.f32 	%f_sx0, 0f00000000;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_0, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_0;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_1, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_1;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_2, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_2;
	prmt.b32 	%r_t0, %r_w0_0, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_3, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_3;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_4, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_4;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_5, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_5;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_6, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_6;
	prmt.b32 	%r_t0, %r_w0_1, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_7, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_7;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_8, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_8;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_9, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_9;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_10, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_10;
	prmt.b32 	%r_t0, %r_w0_2, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_11, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_11;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30016;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_12, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_12;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30017;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_13, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_13;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30018;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_14, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_14;
	prmt.b32 	%r_t0, %r_w0_3, %r_magic, 30019;
	mov.b32 	%f_q0, %r_t0;
	sub.f32 	%f_q0, %f_q0, 0f4B000000;
	fma.rn.f32 	%f_dot0, %f_q0, %f_x0_15, %f_dot0;
	add.f32 	%f_sx0, %f_sx0, %f_x0_15;
	cvt.u32.u16 	%r_t0, %rs_s0;
	shl.b32 	%r_t0, %r_t0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_dot0, %f1;
	cvt.u32.u16 	%r_t0, %rs_b0;
	shl.b32 	%r_t0, %r_t0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_sx0, %f1;
	add.u32 	%r40, %r40, 32;
	bra 	Q8H_TAIL;
Q8H_RED:
	shfl.sync.bfly.b32 	%f2, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f2;
	setp.ne.u32 	%p4, %r12, 0;
	@%p4 bra 	Q8H_NEXT;
	mov.f32 	%f20, %f1;
	setp.gt.f32 	%p5, %f_cap, 0f00000000;
	@!%p5 bra 	Q8H_CAPPED;
	div.rn.f32 	%f21, %f1, %f_cap;
	abs.f32 	%f22, %f21;
	setp.gt.f32 	%p5, %f22, 0f41200000;
	mul.f32 	%f23, %f21, 0f4038AA3B;
	ex2.approx.ftz.f32 	%f23, %f23;
	sub.f32 	%f24, %f23, 0f3F800000;
	add.f32 	%f25, %f23, 0f3F800000;
	div.rn.f32 	%f20, %f24, %f25;
	mov.b32 	%r_sc, %f21;
	and.b32 	%r_sc, %r_sc, 0x80000000;
	or.b32 	%r_sc, %r_sc, 0x3F800000;
	mov.b32 	%f22, %r_sc;
	selp.f32 	%f20, %f22, %f20, %p5;
	mul.f32 	%f20, %f20, %f_cap;
Q8H_CAPPED:
	mul.wide.u32 	%rd31, %r10, 4;
	add.s64 	%rd31, %rd5, %rd31;
	st.global.f32 	[%rd31], %f20;
	setp.nan.f32 	%p6, %f20, %f20;
	selp.f32 	%f26, 0fFF800000, %f20, %p6;
	setp.gt.f32 	%p7, %f26, %f_best;
	@%p7 mov.f32 	%f_best, %f26;
	@%p7 mov.u32 	%r_best, %r10;
Q8H_NEXT:
	add.u32 	%r10, %r10, %r_nw;
	bra 	Q8H_ROW;
Q8H_PART:
	setp.ne.u32 	%p8, %r12, 0;
	@%p8 bra 	Q8H_END;
	mul.wide.u32 	%rd32, %r_gw, 4;
	add.s64 	%rd33, %rd6, %rd32;
	st.global.f32 	[%rd33], %f_best;
	add.s64 	%rd34, %rd7, %rd32;
	st.global.u32 	[%rd34], %r_best;
Q8H_END:
	ret;
}

// bf16_head_argmax_f32(w, x, logits, part_val, part_idx, rows, k, cap): the head, its soft cap and a first argmax
// stage: warp gw = 8 ctaid + warp takes rows gw, gw + 8 nctaid, ... (one row at a time as
// bf16_gemv3_f32 computes it), writes logits[r] = cap tanh(y / cap) (logit_softcap_argmax_f32's
// cap, cap > 0; y itself otherwise), and keeps the largest capped value (a NaN ranks as -inf, a
// tie keeps the lower row, as rows rise) in part_val[gw] and part_idx[gw] (-inf and u32::MAX
// when it had no row). argmax_final_f32 reduces the parts.
.visible .entry bf16_head_argmax_f32(
	.param .u64 bf16h_w,
	.param .u64 bf16h_x,
	.param .u64 bf16h_logits,
	.param .u64 bf16h_part_val,
	.param .u64 bf16h_part_idx,
	.param .u32 bf16h_rows,
	.param .u32 bf16h_k,
	.param .f32 bf16h_cap
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<64>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<40>;
	.reg .b32 	%r_magic, %r_sc;
	.reg .b32 	%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3, %r_g0, %r_t0;
	.reg .b16 	%rs_s0, %rs_b0;
	.reg .b64 	%rd_a0, %rd_b0, %rd_c0, %rd_d0;
	.reg .f32 	%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3, %f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7, %f_x0_8, %f_x0_9, %f_x0_10, %f_x0_11, %f_x0_12, %f_x0_13, %f_x0_14, %f_x0_15, %f_dot0, %f_sx0, %f_q0;
	.reg .b32 	%r_w1_0, %r_w1_1, %r_w1_2, %r_w1_3, %r_g1, %r_t1;
	.reg .b16 	%rs_s1, %rs_b1;
	.reg .b64 	%rd_a1, %rd_b1, %rd_c1, %rd_d1;
	.reg .f32 	%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3, %f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7, %f_x1_8, %f_x1_9, %f_x1_10, %f_x1_11, %f_x1_12, %f_x1_13, %f_x1_14, %f_x1_15, %f_dot1, %f_sx1, %f_q1;
	.reg .f32 	%f_cap, %f_best;
	.reg .b32 	%r_best, %r_gw, %r_nw;

	ld.param.u64 	%rd1, [bf16h_w];
	cvta.to.global.u64 	%rd1, %rd1;
	ld.param.u64 	%rd2, [bf16h_x];
	cvta.to.global.u64 	%rd2, %rd2;
	ld.param.u64 	%rd3, [bf16h_logits];
	cvta.to.global.u64 	%rd3, %rd3;
	ld.param.u64 	%rd4, [bf16h_part_val];
	cvta.to.global.u64 	%rd4, %rd4;
	ld.param.u64 	%rd5, [bf16h_part_idx];
	cvta.to.global.u64 	%rd5, %rd5;
	ld.param.u32 	%r1, [bf16h_rows];
	ld.param.u32 	%r2, [bf16h_k];
	ld.param.f32 	%f_cap, [bf16h_cap];
	mov.u32 	%r8, %ctaid.x;
	mov.u32 	%r9, %tid.x;
	shr.u32 	%r11, %r9, 5;
	and.b32 	%r12, %r9, 31;
	shl.b32 	%r_gw, %r8, 3;
	add.u32 	%r_gw, %r_gw, %r11;
	mov.u32 	%r13, %nctaid.x;
	shl.b32 	%r_nw, %r13, 3;
	mov.f32 	%f_best, 0fFF800000;
	mov.u32 	%r_best, 0xFFFFFFFF;
	mov.u32 	%r10, %r_gw;
BF16H_ROW:
	setp.ge.u32 	%p1, %r10, %r1;
	@%p1 bra 	BF16H_PART;
	mul.wide.u32 	%rd20, %r10, %r2;
	shl.b64 	%rd20, %rd20, 1;
	add.s64 	%rd20, %rd1, %rd20;
	shr.u32 	%r21, %r2, 3;
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r40, %r12;
BF16H_LOOPU:
	add.u32 	%r41, %r40, 32;
	setp.ge.u32 	%p10, %r41, %r21;
	@%p10 bra 	BF16H_TAIL;
	mul.wide.u32 	%rd_a0, %r40, 16;
	add.s64 	%rd_a0, %rd20, %rd_a0;
	ld.global.nc.v4.u32 	{%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3}, [%rd_a0];
	mul.wide.u32 	%rd_d0, %r40, 32;
	add.s64 	%rd_d0, %rd2, %rd_d0;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd_d0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd_d0+16];
	add.u32 	%r42, %r40, 32;
	mul.wide.u32 	%rd_a1, %r42, 16;
	add.s64 	%rd_a1, %rd20, %rd_a1;
	ld.global.nc.v4.u32 	{%r_w1_0, %r_w1_1, %r_w1_2, %r_w1_3}, [%rd_a1];
	mul.wide.u32 	%rd_d1, %r42, 32;
	add.s64 	%rd_d1, %rd2, %rd_d1;
	ld.global.nc.v4.f32 	{%f_x1_0, %f_x1_1, %f_x1_2, %f_x1_3}, [%rd_d1];
	ld.global.nc.v4.f32 	{%f_x1_4, %f_x1_5, %f_x1_6, %f_x1_7}, [%rd_d1+16];
	shl.b32 	%r_t0, %r_w0_0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_0, %f1;
	and.b32 	%r_t0, %r_w0_0, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_1, %f1;
	shl.b32 	%r_t0, %r_w0_1, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_2, %f1;
	and.b32 	%r_t0, %r_w0_1, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_3, %f1;
	shl.b32 	%r_t0, %r_w0_2, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_4, %f1;
	and.b32 	%r_t0, %r_w0_2, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_5, %f1;
	shl.b32 	%r_t0, %r_w0_3, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_6, %f1;
	and.b32 	%r_t0, %r_w0_3, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_7, %f1;
	shl.b32 	%r_t1, %r_w1_0, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_0, %f1;
	and.b32 	%r_t1, %r_w1_0, -65536;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_1, %f1;
	shl.b32 	%r_t1, %r_w1_1, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_2, %f1;
	and.b32 	%r_t1, %r_w1_1, -65536;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_3, %f1;
	shl.b32 	%r_t1, %r_w1_2, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_4, %f1;
	and.b32 	%r_t1, %r_w1_2, -65536;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_5, %f1;
	shl.b32 	%r_t1, %r_w1_3, 16;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_6, %f1;
	and.b32 	%r_t1, %r_w1_3, -65536;
	mov.b32 	%f_q1, %r_t1;
	fma.rn.f32 	%f1, %f_q1, %f_x1_7, %f1;
	add.u32 	%r40, %r40, 64;
	bra 	BF16H_LOOPU;
BF16H_TAIL:
	setp.ge.u32 	%p10, %r40, %r21;
	@%p10 bra 	BF16H_RED;
	mul.wide.u32 	%rd_a0, %r40, 16;
	add.s64 	%rd_a0, %rd20, %rd_a0;
	ld.global.nc.v4.u32 	{%r_w0_0, %r_w0_1, %r_w0_2, %r_w0_3}, [%rd_a0];
	mul.wide.u32 	%rd_d0, %r40, 32;
	add.s64 	%rd_d0, %rd2, %rd_d0;
	ld.global.nc.v4.f32 	{%f_x0_0, %f_x0_1, %f_x0_2, %f_x0_3}, [%rd_d0];
	ld.global.nc.v4.f32 	{%f_x0_4, %f_x0_5, %f_x0_6, %f_x0_7}, [%rd_d0+16];
	shl.b32 	%r_t0, %r_w0_0, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_0, %f1;
	and.b32 	%r_t0, %r_w0_0, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_1, %f1;
	shl.b32 	%r_t0, %r_w0_1, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_2, %f1;
	and.b32 	%r_t0, %r_w0_1, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_3, %f1;
	shl.b32 	%r_t0, %r_w0_2, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_4, %f1;
	and.b32 	%r_t0, %r_w0_2, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_5, %f1;
	shl.b32 	%r_t0, %r_w0_3, 16;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_6, %f1;
	and.b32 	%r_t0, %r_w0_3, -65536;
	mov.b32 	%f_q0, %r_t0;
	fma.rn.f32 	%f1, %f_q0, %f_x0_7, %f1;
	add.u32 	%r40, %r40, 32;
	bra 	BF16H_TAIL;
BF16H_RED:
	shfl.sync.bfly.b32 	%f2, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f2;
	shfl.sync.bfly.b32 	%f2, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f2;
	setp.ne.u32 	%p4, %r12, 0;
	@%p4 bra 	BF16H_NEXT;
	mov.f32 	%f20, %f1;
	setp.gt.f32 	%p5, %f_cap, 0f00000000;
	@!%p5 bra 	BF16H_CAPPED;
	div.rn.f32 	%f21, %f1, %f_cap;
	abs.f32 	%f22, %f21;
	setp.gt.f32 	%p5, %f22, 0f41200000;
	mul.f32 	%f23, %f21, 0f4038AA3B;
	ex2.approx.ftz.f32 	%f23, %f23;
	sub.f32 	%f24, %f23, 0f3F800000;
	add.f32 	%f25, %f23, 0f3F800000;
	div.rn.f32 	%f20, %f24, %f25;
	mov.b32 	%r_sc, %f21;
	and.b32 	%r_sc, %r_sc, 0x80000000;
	or.b32 	%r_sc, %r_sc, 0x3F800000;
	mov.b32 	%f22, %r_sc;
	selp.f32 	%f20, %f22, %f20, %p5;
	mul.f32 	%f20, %f20, %f_cap;
BF16H_CAPPED:
	mul.wide.u32 	%rd31, %r10, 4;
	add.s64 	%rd31, %rd3, %rd31;
	st.global.f32 	[%rd31], %f20;
	setp.nan.f32 	%p6, %f20, %f20;
	selp.f32 	%f26, 0fFF800000, %f20, %p6;
	setp.gt.f32 	%p7, %f26, %f_best;
	@%p7 mov.f32 	%f_best, %f26;
	@%p7 mov.u32 	%r_best, %r10;
BF16H_NEXT:
	add.u32 	%r10, %r10, %r_nw;
	bra 	BF16H_ROW;
BF16H_PART:
	setp.ne.u32 	%p8, %r12, 0;
	@%p8 bra 	BF16H_END;
	mul.wide.u32 	%rd32, %r_gw, 4;
	add.s64 	%rd33, %rd4, %rd32;
	st.global.f32 	[%rd33], %f_best;
	add.s64 	%rd34, %rd5, %rd32;
	st.global.u32 	[%rd34], %r_best;
BF16H_END:
	ret;
}

// argmax_final_f32(part_val, part_idx, best_id, best_logit, n): the head's second argmax
// stage over n (value, row) parts: the largest value, a tie to the lower row (NaN never
// appears: the first stage ranked it as -inf). One block of 256 threads (grid 1); a block past
// the first returns at once.
.visible .entry argmax_final_f32(
	.param .u64 af_part_val,
	.param .u64 af_part_idx,
	.param .u64 af_best_id,
	.param .u64 af_best_logit,
	.param .u32 af_n
)
{
	.reg .pred 	%p<10>;
	.reg .b32 	%r<24>;
	.reg .f32 	%f<8>;
	.reg .b64 	%rd<10>;
	.shared .align 4 .f32 af_val[8];
	.shared .align 4 .u32 af_idx[8];

	ld.param.u64 	%rd1, [af_part_val];
	ld.param.u64 	%rd2, [af_part_idx];
	ld.param.u64 	%rd3, [af_best_id];
	ld.param.u64 	%rd4, [af_best_logit];
	ld.param.u32 	%r1, [af_n];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	mov.u32 	%r2, %ctaid.x;
	setp.ne.u32 	%p1, %r2, 0;
	@%p1 bra 	AF_END;
	mov.u32 	%r3, %tid.x;
	mov.f32 	%f1, 0fFF800000;
	mov.u32 	%r7, 0xFFFFFFFF;
	mov.u32 	%r4, %r3;
AF_LOOP:
	setp.ge.u32 	%p2, %r4, %r1;
	@%p2 bra 	AF_LOOP_DONE;
	mul.wide.u32 	%rd5, %r4, 4;
	add.s64 	%rd6, %rd1, %rd5;
	ld.global.f32 	%f2, [%rd6];
	add.s64 	%rd7, %rd2, %rd5;
	ld.global.u32 	%r5, [%rd7];
	setp.gt.f32 	%p3, %f2, %f1;
	setp.eq.f32 	%p4, %f2, %f1;
	setp.lt.u32 	%p8, %r5, %r7;
	and.pred 	%p4, %p4, %p8;
	or.pred 	%p3, %p3, %p4;
	@%p3 mov.f32 	%f1, %f2;
	@%p3 mov.u32 	%r7, %r5;
	add.u32 	%r4, %r4, 256;
	bra 	AF_LOOP;
AF_LOOP_DONE:
	shfl.sync.bfly.b32 	%f3, %f1, 16, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r7, 16, 31, -1;
	setp.gt.f32 	%p5, %f3, %f1;
	setp.eq.f32 	%p6, %f3, %f1;
	setp.lt.u32 	%p7, %r8, %r7;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f1, %f3;
	@%p5 mov.u32 	%r7, %r8;
	shfl.sync.bfly.b32 	%f3, %f1, 8, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r7, 8, 31, -1;
	setp.gt.f32 	%p5, %f3, %f1;
	setp.eq.f32 	%p6, %f3, %f1;
	setp.lt.u32 	%p7, %r8, %r7;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f1, %f3;
	@%p5 mov.u32 	%r7, %r8;
	shfl.sync.bfly.b32 	%f3, %f1, 4, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r7, 4, 31, -1;
	setp.gt.f32 	%p5, %f3, %f1;
	setp.eq.f32 	%p6, %f3, %f1;
	setp.lt.u32 	%p7, %r8, %r7;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f1, %f3;
	@%p5 mov.u32 	%r7, %r8;
	shfl.sync.bfly.b32 	%f3, %f1, 2, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r7, 2, 31, -1;
	setp.gt.f32 	%p5, %f3, %f1;
	setp.eq.f32 	%p6, %f3, %f1;
	setp.lt.u32 	%p7, %r8, %r7;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f1, %f3;
	@%p5 mov.u32 	%r7, %r8;
	shfl.sync.bfly.b32 	%f3, %f1, 1, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r7, 1, 31, -1;
	setp.gt.f32 	%p5, %f3, %f1;
	setp.eq.f32 	%p6, %f3, %f1;
	setp.lt.u32 	%p7, %r8, %r7;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f1, %f3;
	@%p5 mov.u32 	%r7, %r8;
	and.b32 	%r9, %r3, 31;
	shr.u32 	%r10, %r3, 5;
	mov.u32 	%r11, af_val;
	mov.u32 	%r12, af_idx;
	shl.b32 	%r13, %r10, 2;
	setp.eq.u32 	%p9, %r9, 0;
	add.u32 	%r14, %r11, %r13;
	@%p9 st.shared.f32 	[%r14], %f1;
	add.u32 	%r15, %r12, %r13;
	@%p9 st.shared.u32 	[%r15], %r7;
	bar.sync 	0;
	setp.ne.u32 	%p1, %r10, 0;
	@%p1 bra 	AF_END;
	mov.f32 	%f1, 0fFF800000;
	mov.u32 	%r7, 0xFFFFFFFF;
	setp.lt.u32 	%p2, %r9, 8;
	shl.b32 	%r16, %r9, 2;
	add.u32 	%r17, %r11, %r16;
	add.u32 	%r18, %r12, %r16;
	@%p2 ld.shared.f32 	%f1, [%r17];
	@%p2 ld.shared.u32 	%r7, [%r18];
	shfl.sync.bfly.b32 	%f3, %f1, 16, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r7, 16, 31, -1;
	setp.gt.f32 	%p5, %f3, %f1;
	setp.eq.f32 	%p6, %f3, %f1;
	setp.lt.u32 	%p7, %r8, %r7;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f1, %f3;
	@%p5 mov.u32 	%r7, %r8;
	shfl.sync.bfly.b32 	%f3, %f1, 8, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r7, 8, 31, -1;
	setp.gt.f32 	%p5, %f3, %f1;
	setp.eq.f32 	%p6, %f3, %f1;
	setp.lt.u32 	%p7, %r8, %r7;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f1, %f3;
	@%p5 mov.u32 	%r7, %r8;
	shfl.sync.bfly.b32 	%f3, %f1, 4, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r7, 4, 31, -1;
	setp.gt.f32 	%p5, %f3, %f1;
	setp.eq.f32 	%p6, %f3, %f1;
	setp.lt.u32 	%p7, %r8, %r7;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f1, %f3;
	@%p5 mov.u32 	%r7, %r8;
	shfl.sync.bfly.b32 	%f3, %f1, 2, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r7, 2, 31, -1;
	setp.gt.f32 	%p5, %f3, %f1;
	setp.eq.f32 	%p6, %f3, %f1;
	setp.lt.u32 	%p7, %r8, %r7;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f1, %f3;
	@%p5 mov.u32 	%r7, %r8;
	shfl.sync.bfly.b32 	%f3, %f1, 1, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r7, 1, 31, -1;
	setp.gt.f32 	%p5, %f3, %f1;
	setp.eq.f32 	%p6, %f3, %f1;
	setp.lt.u32 	%p7, %r8, %r7;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f1, %f3;
	@%p5 mov.u32 	%r7, %r8;
	@!%p9 bra 	AF_END;
	st.global.u32 	[%rd3], %r7;
	st.global.f32 	[%rd4], %f1;
AF_END:
	ret;
}
";
