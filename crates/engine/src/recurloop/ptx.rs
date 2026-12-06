//! Hand-emitted PTX for the eager Recurloop decode path.
//!
//! `.version 7.8`, `.target sm_80`, `.address_size 64`. Dense products
//! accumulate in `f32`. Reductions inside a matrix-vector use a warp of 32.
//! Each RMS normalization scales its row by the largest magnitude, then takes
//! the denominator as `hypot(scaled deviation, sqrt(eps) / max)` with the
//! ratio form, so epsilon is kept on constant rows of every finite magnitude.
//! `LayerNorm` widens each `f32` input to `f64` and runs the mean, centered
//! deviations, variance, `sqrt(var + eps)`, and affine step in `f64` with the
//! same operation order as the host reference, narrowing once on store. A
//! squared `f32` deviation is below `2^258`, so nothing overflows, and a
//! one-ULP gap at any finite magnitude survives centering.
#![forbid(unsafe_code)]

use core::ffi::CStr;

/// PTX source for the Recurloop decode module.
pub(crate) const TEXT: &CStr = cr"
.version 7.8
.target sm_80
.address_size 64

.visible .entry rr_bf16_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_y,
	.param .u32 p_rows,
	.param .u32 p_k,
	.param .u32 p_batch,
	.param .u32 p_ldx,
	.param .u32 p_ldy,
	.param .u32 p_woff,
	.param .u32 p_xoff,
	.param .u32 p_yoff
)
{
	.reg .pred %p<4>;
	.reg .b16 %h<2>;
	.reg .b32 %r<20>;
	.reg .f32 %f<6>;
	.reg .b64 %rd<12>;
	ld.param.u64 %rd1, [p_w];
	ld.param.u64 %rd2, [p_x];
	ld.param.u64 %rd3, [p_y];
	ld.param.u32 %r1, [p_rows];
	ld.param.u32 %r2, [p_k];
	ld.param.u32 %r3, [p_batch];
	ld.param.u32 %r4, [p_ldx];
	ld.param.u32 %r5, [p_ldy];
	ld.param.u32 %r6, [p_woff];
	ld.param.u32 %r7, [p_xoff];
	ld.param.u32 %r8, [p_yoff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvt.u64.u32 %rd4, %r6;
	add.u64 %rd1, %rd1, %rd4;
	mov.u32 %r9, %ctaid.x;
	mov.u32 %r10, %ctaid.y;
	mov.u32 %r11, %tid.x;
	setp.ge.u32 %p1, %r9, %r1;
	@%p1 bra BF_DONE;
	setp.ge.u32 %p1, %r10, %r3;
	@%p1 bra BF_DONE;
	mov.f32 %f1, 0f00000000;
	add.u32 %r12, %r2, 31;
	shr.u32 %r12, %r12, 5;
	mov.u32 %r13, 0;
	mov.u32 %r14, %r11;
BF_LOOP:
	setp.ge.u32 %p1, %r13, %r12;
	@%p1 bra BF_RED;
	setp.ge.u32 %p2, %r14, %r2;
	@%p2 bra BF_ZERO;
	mul.lo.u32 %r15, %r9, %r2;
	add.u32 %r15, %r15, %r14;
	mul.wide.u32 %rd5, %r15, 2;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.u16 %h1, [%rd6];
	cvt.u32.u16 %r16, %h1;
	shl.b32 %r16, %r16, 16;
	mov.b32 %f2, %r16;
	mad.lo.u32 %r17, %r10, %r4, %r14;
	add.u32 %r17, %r17, %r7;
	mul.wide.u32 %rd7, %r17, 4;
	add.u64 %rd8, %rd2, %rd7;
	ld.global.f32 %f3, [%rd8];
	bra BF_MACC;
BF_ZERO:
	mov.f32 %f2, 0f00000000;
	mov.f32 %f3, 0f00000000;
BF_MACC:
	fma.rn.f32 %f1, %f2, %f3, %f1;
	add.u32 %r13, %r13, 1;
	add.u32 %r14, %r14, 32;
	bra BF_LOOP;
BF_RED:
	shfl.sync.bfly.b32 %f4, %f1, 16, 31, -1;
	add.rn.f32 %f1, %f1, %f4;
	shfl.sync.bfly.b32 %f4, %f1, 8, 31, -1;
	add.rn.f32 %f1, %f1, %f4;
	shfl.sync.bfly.b32 %f4, %f1, 4, 31, -1;
	add.rn.f32 %f1, %f1, %f4;
	shfl.sync.bfly.b32 %f4, %f1, 2, 31, -1;
	add.rn.f32 %f1, %f1, %f4;
	shfl.sync.bfly.b32 %f4, %f1, 1, 31, -1;
	add.rn.f32 %f1, %f1, %f4;
	setp.ne.u32 %p1, %r11, 0;
	@%p1 bra BF_DONE;
	mad.lo.u32 %r18, %r10, %r5, %r9;
	add.u32 %r18, %r18, %r8;
	mul.wide.u32 %rd9, %r18, 4;
	add.u64 %rd10, %rd3, %rd9;
	st.global.f32 [%rd10], %f1;
BF_DONE:
	ret;
}

.visible .entry rr_q8_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_y,
	.param .u32 p_rows,
	.param .u32 p_k,
	.param .u32 p_batch,
	.param .u32 p_ldx,
	.param .u32 p_ldy,
	.param .u32 p_woff,
	.param .u32 p_xoff,
	.param .u32 p_yoff
)
{
	.reg .pred %p<4>;
	.reg .b16 %h<2>;
	.reg .b32 %r<24>;
	.reg .f32 %f<8>;
	.reg .b64 %rd<14>;
	ld.param.u64 %rd1, [p_w];
	ld.param.u64 %rd2, [p_x];
	ld.param.u64 %rd3, [p_y];
	ld.param.u32 %r1, [p_rows];
	ld.param.u32 %r2, [p_k];
	ld.param.u32 %r3, [p_batch];
	ld.param.u32 %r4, [p_ldx];
	ld.param.u32 %r5, [p_ldy];
	ld.param.u32 %r6, [p_woff];
	ld.param.u32 %r7, [p_xoff];
	ld.param.u32 %r8, [p_yoff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvt.u64.u32 %rd4, %r6;
	add.u64 %rd1, %rd1, %rd4;
	mov.u32 %r9, %ctaid.x;
	mov.u32 %r10, %ctaid.y;
	mov.u32 %r11, %tid.x;
	setp.ge.u32 %p1, %r9, %r1;
	@%p1 bra Q8_DONE;
	setp.ge.u32 %p1, %r10, %r3;
	@%p1 bra Q8_DONE;
	mov.f32 %f1, 0f00000000;
	shr.u32 %r12, %r2, 5;
	mov.u32 %r13, 0;
	mov.u32 %r14, %r11;
Q8_LOOP:
	setp.ge.u32 %p1, %r13, %r12;
	@%p1 bra Q8_RED;
	setp.ge.u32 %p2, %r14, %r2;
	@%p2 bra Q8_ZERO;
	shr.u32 %r15, %r14, 5;
	mad.lo.u32 %r16, %r9, %r12, %r15;
	mul.lo.u32 %r17, %r16, 34;
	and.b32 %r18, %r14, 31;
	cvt.u64.u32 %rd5, %r17;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.u16 %h1, [%rd6];
	cvt.f32.f16 %f2, %h1;
	add.u32 %r19, %r17, 2;
	add.u32 %r19, %r19, %r18;
	cvt.u64.u32 %rd7, %r19;
	add.u64 %rd8, %rd1, %rd7;
	ld.global.u8 %h1, [%rd8];
	cvt.u32.u16 %r20, %h1;
	and.b32 %r20, %r20, 255;
	setp.gt.u32 %p3, %r20, 127;
	@%p3 sub.u32 %r20, %r20, 256;
	cvt.rn.f32.s32 %f3, %r20;
	mul.rn.f32 %f2, %f2, %f3;
	mad.lo.u32 %r21, %r10, %r4, %r14;
	add.u32 %r21, %r21, %r7;
	mul.wide.u32 %rd9, %r21, 4;
	add.u64 %rd10, %rd2, %rd9;
	ld.global.f32 %f4, [%rd10];
	bra Q8_MACC;
Q8_ZERO:
	mov.f32 %f2, 0f00000000;
	mov.f32 %f4, 0f00000000;
Q8_MACC:
	fma.rn.f32 %f1, %f2, %f4, %f1;
	add.u32 %r13, %r13, 1;
	add.u32 %r14, %r14, 32;
	bra Q8_LOOP;
Q8_RED:
	shfl.sync.bfly.b32 %f5, %f1, 16, 31, -1;
	add.rn.f32 %f1, %f1, %f5;
	shfl.sync.bfly.b32 %f5, %f1, 8, 31, -1;
	add.rn.f32 %f1, %f1, %f5;
	shfl.sync.bfly.b32 %f5, %f1, 4, 31, -1;
	add.rn.f32 %f1, %f1, %f5;
	shfl.sync.bfly.b32 %f5, %f1, 2, 31, -1;
	add.rn.f32 %f1, %f1, %f5;
	shfl.sync.bfly.b32 %f5, %f1, 1, 31, -1;
	add.rn.f32 %f1, %f1, %f5;
	setp.ne.u32 %p1, %r11, 0;
	@%p1 bra Q8_DONE;
	mad.lo.u32 %r22, %r10, %r5, %r9;
	add.u32 %r22, %r22, %r8;
	mul.wide.u32 %rd11, %r22, 4;
	add.u64 %rd12, %rd3, %rd11;
	st.global.f32 [%rd12], %f1;
Q8_DONE:
	ret;
}

.visible .entry rr_gemv_right_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_y,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .u32 p_batch,
	.param .u32 p_ldx,
	.param .u32 p_woff,
	.param .u32 p_xoff,
	.param .u32 p_yoff
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<16>;
	.reg .f32 %f<6>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [p_w];
	ld.param.u64 %rd2, [p_x];
	ld.param.u64 %rd3, [p_y];
	ld.param.u32 %r1, [p_rows];
	ld.param.u32 %r2, [p_cols];
	ld.param.u32 %r3, [p_batch];
	ld.param.u32 %r4, [p_ldx];
	ld.param.u32 %r5, [p_woff];
	ld.param.u32 %r6, [p_xoff];
	ld.param.u32 %r7, [p_yoff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	mov.u32 %r8, %ctaid.x;
	mov.u32 %r9, %ctaid.y;
	setp.ge.u32 %p1, %r8, %r2;
	@%p1 bra GR_DONE;
	setp.ge.u32 %p1, %r9, %r3;
	@%p1 bra GR_DONE;
	mov.f32 %f1, 0f00000000;
	mov.u32 %r10, 0;
GR_LOOP:
	setp.ge.u32 %p1, %r10, %r1;
	@%p1 bra GR_STORE;
	mad.lo.u32 %r11, %r9, %r4, %r10;
	add.u32 %r11, %r11, %r6;
	mul.wide.u32 %rd4, %r11, 4;
	add.u64 %rd5, %rd2, %rd4;
	ld.global.f32 %f2, [%rd5];
	mad.lo.u32 %r12, %r10, %r2, %r8;
	add.u32 %r12, %r12, %r5;
	mul.wide.u32 %rd6, %r12, 4;
	add.u64 %rd7, %rd1, %rd6;
	ld.global.f32 %f3, [%rd7];
	fma.rn.f32 %f1, %f2, %f3, %f1;
	add.u32 %r10, %r10, 1;
	bra GR_LOOP;
GR_STORE:
	mad.lo.u32 %r13, %r9, %r2, %r8;
	add.u32 %r13, %r13, %r7;
	mul.wide.u32 %rd4, %r13, 4;
	add.u64 %rd5, %rd3, %rd4;
	st.global.f32 [%rd5], %f1;
GR_DONE:
	ret;
}

.visible .entry rr_layernorm_f32(
	.param .u64 p_x,
	.param .u64 p_w,
	.param .u64 p_b,
	.param .u64 p_y,
	.param .u32 p_n,
	.param .u32 p_batch,
	.param .u32 p_xoff,
	.param .u32 p_woff,
	.param .u32 p_boff,
	.param .u32 p_yoff,
	.param .f32 p_eps
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<12>;
	.reg .f32 %f<4>;
	.reg .f64 %fd<10>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [p_x];
	ld.param.u64 %rd2, [p_w];
	ld.param.u64 %rd3, [p_b];
	ld.param.u64 %rd4, [p_y];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_batch];
	ld.param.u32 %r3, [p_xoff];
	ld.param.u32 %r4, [p_woff];
	ld.param.u32 %r5, [p_boff];
	ld.param.u32 %r6, [p_yoff];
	ld.param.f32 %f1, [p_eps];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	mov.u32 %r7, %ctaid.x;
	setp.ge.u32 %p1, %r7, %r2;
	@%p1 bra LN_DONE;
	cvt.rn.f64.u32 %fd1, %r1;
	mov.f64 %fd2, 0d0000000000000000;
	mov.u32 %r8, 0;
LN_MEAN:
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra LN_MEAN_DONE;
	mad.lo.u32 %r9, %r7, %r1, %r8;
	add.u32 %r9, %r9, %r3;
	mul.wide.u32 %rd5, %r9, 4;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.f32 %f2, [%rd6];
	cvt.f64.f32 %fd3, %f2;
	add.rn.f64 %fd2, %fd2, %fd3;
	add.u32 %r8, %r8, 1;
	bra LN_MEAN;
LN_MEAN_DONE:
	div.rn.f64 %fd2, %fd2, %fd1;
	mov.f64 %fd4, 0d0000000000000000;
	mov.u32 %r8, 0;
LN_VAR:
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra LN_VAR_DONE;
	mad.lo.u32 %r9, %r7, %r1, %r8;
	add.u32 %r9, %r9, %r3;
	mul.wide.u32 %rd5, %r9, 4;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.f32 %f2, [%rd6];
	cvt.f64.f32 %fd3, %f2;
	sub.rn.f64 %fd3, %fd3, %fd2;
	mul.rn.f64 %fd5, %fd3, %fd3;
	add.rn.f64 %fd4, %fd4, %fd5;
	add.u32 %r8, %r8, 1;
	bra LN_VAR;
LN_VAR_DONE:
	div.rn.f64 %fd4, %fd4, %fd1;
	cvt.f64.f32 %fd5, %f1;
	add.rn.f64 %fd4, %fd4, %fd5;
	sqrt.rn.f64 %fd4, %fd4;
	div.rn.f64 %fd6, 0d3FF0000000000000, %fd4;
	mov.u32 %r8, 0;
LN_STORE:
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra LN_DONE;
	mad.lo.u32 %r9, %r7, %r1, %r8;
	add.u32 %r9, %r9, %r3;
	mul.wide.u32 %rd5, %r9, 4;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.f32 %f2, [%rd6];
	cvt.f64.f32 %fd3, %f2;
	sub.rn.f64 %fd3, %fd3, %fd2;
	mul.rn.f64 %fd3, %fd3, %fd6;
	add.u32 %r10, %r4, %r8;
	mul.wide.u32 %rd5, %r10, 4;
	add.u64 %rd6, %rd2, %rd5;
	ld.global.f32 %f2, [%rd6];
	cvt.f64.f32 %fd7, %f2;
	mul.rn.f64 %fd3, %fd3, %fd7;
	add.u32 %r10, %r5, %r8;
	mul.wide.u32 %rd5, %r10, 4;
	add.u64 %rd6, %rd3, %rd5;
	ld.global.f32 %f2, [%rd6];
	cvt.f64.f32 %fd8, %f2;
	add.rn.f64 %fd3, %fd3, %fd8;
	cvt.rn.f32.f64 %f3, %fd3;
	mad.lo.u32 %r9, %r7, %r1, %r8;
	add.u32 %r9, %r9, %r6;
	mul.wide.u32 %rd5, %r9, 4;
	add.u64 %rd6, %rd4, %rd5;
	st.global.f32 [%rd6], %f3;
	add.u32 %r8, %r8, 1;
	bra LN_STORE;
LN_DONE:
	ret;
}

.visible .entry rr_rmsnorm_f32(
	.param .u64 p_x,
	.param .u64 p_w,
	.param .u64 p_y,
	.param .u32 p_n,
	.param .u32 p_batch,
	.param .u32 p_has,
	.param .u32 p_xoff,
	.param .u32 p_woff,
	.param .u32 p_yoff,
	.param .f32 p_inv,
	.param .f32 p_eps
)
{
	.reg .pred %p<4>;
	.reg .b32 %r<12>;
	.reg .f32 %f<12>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [p_x];
	ld.param.u64 %rd2, [p_w];
	ld.param.u64 %rd3, [p_y];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_batch];
	ld.param.u32 %r3, [p_has];
	ld.param.u32 %r4, [p_xoff];
	ld.param.u32 %r5, [p_woff];
	ld.param.u32 %r6, [p_yoff];
	ld.param.f32 %f6, [p_inv];
	ld.param.f32 %f7, [p_eps];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	mov.u32 %r7, %ctaid.x;
	setp.ge.u32 %p1, %r7, %r2;
	@%p1 bra RMS_DONE;
	mov.f32 %f4, 0f00000000;
	mov.u32 %r8, 0;
RMS_MAX:
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra RMS_MAX_DONE;
	mad.lo.u32 %r9, %r7, %r1, %r8;
	add.u32 %r9, %r9, %r4;
	mul.wide.u32 %rd4, %r9, 4;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.f32 %f2, [%rd5];
	abs.f32 %f5, %f2;
	max.f32 %f4, %f4, %f5;
	add.u32 %r8, %r8, 1;
	bra RMS_MAX;
RMS_MAX_DONE:
	setp.ge.f32 %p3, %f4, 0f3F800000;
	mov.f32 %f8, 0f3F800000;
	@%p3 rcp.rn.f32 %f8, %f4;
	mov.f32 %f1, 0f00000000;
	mov.u32 %r8, 0;
RMS_SUM:
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra RMS_SUM_DONE;
	mad.lo.u32 %r9, %r7, %r1, %r8;
	add.u32 %r9, %r9, %r4;
	mul.wide.u32 %rd4, %r9, 4;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.f32 %f2, [%rd5];
	mul.rn.f32 %f2, %f2, %f8;
	fma.rn.f32 %f1, %f2, %f2, %f1;
	add.u32 %r8, %r8, 1;
	bra RMS_SUM;
RMS_SUM_DONE:
	mul.rn.f32 %f1, %f1, %f6;
	sqrt.rn.f32 %f1, %f1;
	sqrt.rn.f32 %f9, %f7;
	@%p3 mul.rn.f32 %f9, %f9, %f8;
	max.f32 %f10, %f1, %f9;
	min.f32 %f11, %f1, %f9;
	setp.gt.f32 %p1, %f10, 0f00000000;
	@!%p1 mov.f32 %f10, 0f3F800000;
	div.rn.f32 %f11, %f11, %f10;
	fma.rn.f32 %f11, %f11, %f11, 0f3F800000;
	sqrt.rn.f32 %f11, %f11;
	mul.rn.f32 %f1, %f10, %f11;
	rcp.rn.f32 %f1, %f1;
	mov.u32 %r8, 0;
	setp.eq.u32 %p2, %r3, 0;
RMS_STORE:
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra RMS_DONE;
	mad.lo.u32 %r9, %r7, %r1, %r8;
	add.u32 %r9, %r9, %r4;
	mul.wide.u32 %rd4, %r9, 4;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.f32 %f2, [%rd5];
	mul.rn.f32 %f2, %f2, %f8;
	mul.rn.f32 %f2, %f2, %f1;
	mov.f32 %f3, 0f3F800000;
	@%p2 bra RMS_NOW;
	add.u32 %r10, %r5, %r8;
	mul.wide.u32 %rd4, %r10, 4;
	add.u64 %rd5, %rd2, %rd4;
	ld.global.f32 %f3, [%rd5];
RMS_NOW:
	mul.rn.f32 %f2, %f2, %f3;
	mad.lo.u32 %r9, %r7, %r1, %r8;
	add.u32 %r9, %r9, %r6;
	mul.wide.u32 %rd4, %r9, 4;
	add.u64 %rd5, %rd3, %rd4;
	st.global.f32 [%rd5], %f2;
	add.u32 %r8, %r8, 1;
	bra RMS_STORE;
RMS_DONE:
	ret;
}

.visible .entry rr_rms_scalar_f32(
	.param .u64 p_x,
	.param .u64 p_y,
	.param .u32 p_n,
	.param .u32 p_batch,
	.param .u32 p_xoff,
	.param .u32 p_yoff,
	.param .f32 p_inv,
	.param .f32 p_eps
)
{
	.reg .pred %p<3>;
	.reg .b32 %r<8>;
	.reg .f32 %f<11>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [p_x];
	ld.param.u64 %rd2, [p_y];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_batch];
	ld.param.u32 %r3, [p_xoff];
	ld.param.u32 %r4, [p_yoff];
	ld.param.f32 %f3, [p_inv];
	ld.param.f32 %f4, [p_eps];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	mov.u32 %r5, %ctaid.x;
	setp.ge.u32 %p1, %r5, %r2;
	@%p1 bra SC_DONE;
	mov.f32 %f5, 0f00000000;
	mov.u32 %r6, 0;
SC_MAX:
	setp.ge.u32 %p1, %r6, %r1;
	@%p1 bra SC_MAX_DONE;
	mad.lo.u32 %r7, %r5, %r1, %r6;
	add.u32 %r7, %r7, %r3;
	mul.wide.u32 %rd3, %r7, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f32 %f2, [%rd4];
	abs.f32 %f6, %f2;
	max.f32 %f5, %f5, %f6;
	add.u32 %r6, %r6, 1;
	bra SC_MAX;
SC_MAX_DONE:
	setp.ge.f32 %p2, %f5, 0f3F800000;
	mov.f32 %f7, 0f3F800000;
	@%p2 rcp.rn.f32 %f7, %f5;
	mov.f32 %f1, 0f00000000;
	mov.u32 %r6, 0;
SC_LOOP:
	setp.ge.u32 %p1, %r6, %r1;
	@%p1 bra SC_STORE;
	mad.lo.u32 %r7, %r5, %r1, %r6;
	add.u32 %r7, %r7, %r3;
	mul.wide.u32 %rd3, %r7, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f32 %f2, [%rd4];
	mul.rn.f32 %f2, %f2, %f7;
	fma.rn.f32 %f1, %f2, %f2, %f1;
	add.u32 %r6, %r6, 1;
	bra SC_LOOP;
SC_STORE:
	mul.rn.f32 %f1, %f1, %f3;
	sqrt.rn.f32 %f1, %f1;
	sqrt.rn.f32 %f8, %f4;
	@%p2 mul.rn.f32 %f8, %f8, %f7;
	max.f32 %f9, %f1, %f8;
	min.f32 %f10, %f1, %f8;
	mov.f32 %f6, 0f00000000;
	setp.gt.f32 %p1, %f9, 0f00000000;
	@%p1 div.rn.f32 %f6, %f10, %f9;
	fma.rn.f32 %f6, %f6, %f6, 0f3F800000;
	sqrt.rn.f32 %f6, %f6;
	mul.rn.f32 %f1, %f9, %f6;
	@%p2 mul.rn.f32 %f1, %f1, %f5;
	add.u32 %r7, %r4, %r5;
	mul.wide.u32 %rd3, %r7, 4;
	add.u64 %rd4, %rd2, %rd3;
	st.global.f32 [%rd4], %f1;
SC_DONE:
	ret;
}

.visible .entry rr_rope_f32(
	.param .u64 p_x,
	.param .u64 p_freq,
	.param .u32 p_heads,
	.param .u32 p_dim,
	.param .u32 p_batch,
	.param .u32 p_xoff,
	.param .u32 p_foff
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<16>;
	.reg .f32 %f<8>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [p_x];
	ld.param.u64 %rd2, [p_freq];
	ld.param.u32 %r1, [p_heads];
	ld.param.u32 %r2, [p_dim];
	ld.param.u32 %r3, [p_batch];
	ld.param.u32 %r4, [p_xoff];
	ld.param.u32 %r5, [p_foff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	mov.u32 %r6, %ctaid.x;
	mov.u32 %r7, %ctaid.y;
	setp.ge.u32 %p1, %r6, %r1;
	@%p1 bra ROPE_DONE;
	setp.ge.u32 %p1, %r7, %r3;
	@%p1 bra ROPE_DONE;
	shr.u32 %r8, %r2, 1;
	mov.u32 %r9, 0;
ROPE_LOOP:
	setp.ge.u32 %p1, %r9, %r8;
	@%p1 bra ROPE_DONE;
	mul.lo.u32 %r10, %r9, 2;
	add.u32 %r11, %r5, %r10;
	mul.wide.u32 %rd3, %r11, 4;
	add.u64 %rd4, %rd2, %rd3;
	ld.global.f32 %f1, [%rd4];
	add.u32 %r11, %r11, 1;
	mul.wide.u32 %rd3, %r11, 4;
	add.u64 %rd4, %rd2, %rd3;
	ld.global.f32 %f2, [%rd4];
	mad.lo.u32 %r12, %r7, %r1, %r6;
	mul.lo.u32 %r12, %r12, %r2;
	add.u32 %r12, %r12, %r10;
	add.u32 %r12, %r12, %r4;
	mul.wide.u32 %rd3, %r12, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f32 %f3, [%rd4];
	add.u32 %r13, %r12, 1;
	mul.wide.u32 %rd5, %r13, 4;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.f32 %f4, [%rd6];
	mul.rn.f32 %f5, %f3, %f1;
	mul.rn.f32 %f6, %f4, %f2;
	sub.rn.f32 %f5, %f5, %f6;
	mul.rn.f32 %f6, %f3, %f2;
	fma.rn.f32 %f6, %f4, %f1, %f6;
	st.global.f32 [%rd4], %f5;
	st.global.f32 [%rd6], %f6;
	add.u32 %r9, %r9, 1;
	bra ROPE_LOOP;
ROPE_DONE:
	ret;
}

.visible .entry rr_head_rms_f32(
	.param .u64 p_x,
	.param .u32 p_heads,
	.param .u32 p_dim,
	.param .u32 p_batch,
	.param .u32 p_xoff,
	.param .f32 p_eps
)
{
	.reg .pred %p<3>;
	.reg .b32 %r<12>;
	.reg .f32 %f<12>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [p_x];
	ld.param.u32 %r1, [p_heads];
	ld.param.u32 %r2, [p_dim];
	ld.param.u32 %r3, [p_batch];
	ld.param.u32 %r4, [p_xoff];
	ld.param.f32 %f4, [p_eps];
	cvta.to.global.u64 %rd1, %rd1;
	mov.u32 %r5, %ctaid.x;
	mov.u32 %r6, %ctaid.y;
	setp.ge.u32 %p1, %r5, %r1;
	@%p1 bra HR_DONE;
	setp.ge.u32 %p1, %r6, %r3;
	@%p1 bra HR_DONE;
	cvt.rn.f32.u32 %f5, %r2;
	rcp.rn.f32 %f5, %f5;
	mov.f32 %f6, 0f00000000;
	mov.u32 %r7, 0;
HR_MAX:
	setp.ge.u32 %p1, %r7, %r2;
	@%p1 bra HR_MAX_DONE;
	mad.lo.u32 %r8, %r6, %r1, %r5;
	mul.lo.u32 %r8, %r8, %r2;
	add.u32 %r8, %r8, %r7;
	add.u32 %r8, %r8, %r4;
	mul.wide.u32 %rd2, %r8, 4;
	add.u64 %rd3, %rd1, %rd2;
	ld.global.f32 %f2, [%rd3];
	abs.f32 %f7, %f2;
	max.f32 %f6, %f6, %f7;
	add.u32 %r7, %r7, 1;
	bra HR_MAX;
HR_MAX_DONE:
	setp.ge.f32 %p2, %f6, 0f3F800000;
	mov.f32 %f8, 0f3F800000;
	@%p2 rcp.rn.f32 %f8, %f6;
	mov.f32 %f1, 0f00000000;
	mov.u32 %r7, 0;
HR_SUM:
	setp.ge.u32 %p1, %r7, %r2;
	@%p1 bra HR_SUM_DONE;
	mad.lo.u32 %r8, %r6, %r1, %r5;
	mul.lo.u32 %r8, %r8, %r2;
	add.u32 %r8, %r8, %r7;
	add.u32 %r8, %r8, %r4;
	mul.wide.u32 %rd2, %r8, 4;
	add.u64 %rd3, %rd1, %rd2;
	ld.global.f32 %f2, [%rd3];
	mul.rn.f32 %f2, %f2, %f8;
	fma.rn.f32 %f1, %f2, %f2, %f1;
	add.u32 %r7, %r7, 1;
	bra HR_SUM;
HR_SUM_DONE:
	mul.rn.f32 %f1, %f1, %f5;
	sqrt.rn.f32 %f1, %f1;
	sqrt.rn.f32 %f9, %f4;
	@%p2 mul.rn.f32 %f9, %f9, %f8;
	max.f32 %f10, %f1, %f9;
	min.f32 %f11, %f1, %f9;
	setp.gt.f32 %p1, %f10, 0f00000000;
	@!%p1 mov.f32 %f10, 0f3F800000;
	div.rn.f32 %f11, %f11, %f10;
	fma.rn.f32 %f11, %f11, %f11, 0f3F800000;
	sqrt.rn.f32 %f11, %f11;
	mul.rn.f32 %f1, %f10, %f11;
	rcp.rn.f32 %f1, %f1;
	mov.u32 %r7, 0;
HR_STORE:
	setp.ge.u32 %p1, %r7, %r2;
	@%p1 bra HR_DONE;
	mad.lo.u32 %r8, %r6, %r1, %r5;
	mul.lo.u32 %r8, %r8, %r2;
	add.u32 %r8, %r8, %r7;
	add.u32 %r8, %r8, %r4;
	mul.wide.u32 %rd2, %r8, 4;
	add.u64 %rd3, %rd1, %rd2;
	ld.global.f32 %f2, [%rd3];
	mul.rn.f32 %f2, %f2, %f8;
	mul.rn.f32 %f2, %f2, %f1;
	st.global.f32 [%rd3], %f2;
	add.u32 %r7, %r7, 1;
	bra HR_STORE;
HR_DONE:
	ret;
}

.visible .entry rr_kv_write_f32(
	.param .u64 p_kv,
	.param .u64 p_src,
	.param .u32 p_lane0,
	.param .u32 p_slot,
	.param .u32 p_pos,
	.param .u32 p_cap,
	.param .u32 p_slots,
	.param .u32 p_width,
	.param .u32 p_stride,
	.param .u32 p_batch,
	.param .u32 p_soff
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<16>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [p_kv];
	ld.param.u64 %rd2, [p_src];
	ld.param.u32 %r1, [p_lane0];
	ld.param.u32 %r2, [p_slot];
	ld.param.u32 %r3, [p_pos];
	ld.param.u32 %r4, [p_cap];
	ld.param.u32 %r5, [p_slots];
	ld.param.u32 %r6, [p_width];
	ld.param.u32 %r7, [p_stride];
	ld.param.u32 %r8, [p_batch];
	ld.param.u32 %r9, [p_soff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	mov.u32 %r10, %ctaid.x;
	mov.u32 %r11, %ntid.x;
	mov.u32 %r12, %tid.x;
	mad.lo.u32 %r13, %r10, %r11, %r12;
	mov.u32 %r14, %ctaid.y;
	setp.ge.u32 %p1, %r13, %r6;
	@%p1 bra KV_DONE;
	setp.ge.u32 %p1, %r14, %r8;
	@%p1 bra KV_DONE;
	cvt.u64.u32 %rd3, %r1;
	cvt.u64.u32 %rd7, %r14;
	add.u64 %rd3, %rd3, %rd7;
	cvt.u64.u32 %rd7, %r5;
	mul.lo.u64 %rd3, %rd3, %rd7;
	cvt.u64.u32 %rd7, %r2;
	add.u64 %rd3, %rd3, %rd7;
	cvt.u64.u32 %rd7, %r4;
	mul.lo.u64 %rd3, %rd3, %rd7;
	cvt.u64.u32 %rd7, %r3;
	add.u64 %rd3, %rd3, %rd7;
	cvt.u64.u32 %rd7, %r6;
	mul.lo.u64 %rd3, %rd3, %rd7;
	cvt.u64.u32 %rd7, %r13;
	add.u64 %rd3, %rd3, %rd7;
	shl.b64 %rd3, %rd3, 2;
	add.u64 %rd4, %rd1, %rd3;
	mad.lo.u32 %r10, %r14, %r7, %r13;
	add.u32 %r10, %r10, %r9;
	mul.wide.u32 %rd5, %r10, 4;
	add.u64 %rd6, %rd2, %rd5;
	ld.global.f32 %f1, [%rd6];
	st.global.f32 [%rd4], %f1;
KV_DONE:
	ret;
}

.visible .entry rr_causal_gqa_f32(
	.param .u64 p_q,
	.param .u64 p_k,
	.param .u64 p_v,
	.param .u64 p_out,
	.param .u32 p_heads,
	.param .u32 p_kv_heads,
	.param .u32 p_dim,
	.param .u32 p_time,
	.param .u32 p_cap,
	.param .u32 p_slots,
	.param .u32 p_slot,
	.param .u32 p_lane0,
	.param .u32 p_group,
	.param .u32 p_batch,
	.param .u32 p_qoff,
	.param .u32 p_ooff,
	.param .f32 p_scale
)
{
	.reg .pred %p<3>;
	.reg .b32 %r<28>;
	.reg .f32 %f<12>;
	.reg .b64 %rd<12>;
	ld.param.u64 %rd1, [p_q];
	ld.param.u64 %rd2, [p_k];
	ld.param.u64 %rd3, [p_v];
	ld.param.u64 %rd4, [p_out];
	ld.param.u32 %r1, [p_heads];
	ld.param.u32 %r2, [p_kv_heads];
	ld.param.u32 %r3, [p_dim];
	ld.param.u32 %r4, [p_time];
	ld.param.u32 %r5, [p_cap];
	ld.param.u32 %r6, [p_slots];
	ld.param.u32 %r7, [p_slot];
	ld.param.u32 %r8, [p_lane0];
	ld.param.u32 %r9, [p_group];
	ld.param.u32 %r10, [p_batch];
	ld.param.u32 %r11, [p_qoff];
	ld.param.u32 %r21, [p_ooff];
	ld.param.f32 %f10, [p_scale];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	mov.u32 %r12, %ctaid.x;
	mov.u32 %r13, %ctaid.y;
	setp.ge.u32 %p1, %r12, %r1;
	@%p1 bra GQA_DONE;
	setp.ge.u32 %p1, %r13, %r10;
	@%p1 bra GQA_DONE;
	div.u32 %r14, %r12, %r9;
	mul.lo.u32 %r15, %r2, %r3;
	add.u32 %r16, %r8, %r13;
	mov.f32 %f1, 0fFF800000;
	mov.u32 %r17, 0;
GQA_MAX:
	setp.ge.u32 %p1, %r17, %r4;
	@%p1 bra GQA_MAX_DONE;
	mov.f32 %f2, 0f00000000;
	mov.u32 %r18, 0;
GQA_DOT1:
	setp.ge.u32 %p2, %r18, %r3;
	@%p2 bra GQA_DOT1_DONE;
	mad.lo.u32 %r19, %r13, %r1, %r12;
	mul.lo.u32 %r19, %r19, %r3;
	add.u32 %r19, %r19, %r18;
	add.u32 %r19, %r19, %r11;
	mul.wide.u32 %rd5, %r19, 4;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.f32 %f3, [%rd6];
	cvt.u64.u32 %rd8, %r16;
	cvt.u64.u32 %rd9, %r6;
	mul.lo.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r7;
	add.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r5;
	mul.lo.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r17;
	add.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r15;
	mul.lo.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r14;
	cvt.u64.u32 %rd10, %r3;
	mul.lo.u64 %rd9, %rd9, %rd10;
	add.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r18;
	add.u64 %rd8, %rd8, %rd9;
	shl.b64 %rd8, %rd8, 2;
	add.u64 %rd6, %rd2, %rd8;
	ld.global.f32 %f4, [%rd6];
	fma.rn.f32 %f2, %f3, %f4, %f2;
	add.u32 %r18, %r18, 1;
	bra GQA_DOT1;
GQA_DOT1_DONE:
	mul.rn.f32 %f2, %f2, %f10;
	max.f32 %f1, %f1, %f2;
	add.u32 %r17, %r17, 1;
	bra GQA_MAX;
GQA_MAX_DONE:
	mov.f32 %f5, 0f00000000;
	mov.u32 %r17, 0;
GQA_SUM:
	setp.ge.u32 %p1, %r17, %r4;
	@%p1 bra GQA_SUM_DONE;
	mov.f32 %f2, 0f00000000;
	mov.u32 %r18, 0;
GQA_DOT2:
	setp.ge.u32 %p2, %r18, %r3;
	@%p2 bra GQA_DOT2_DONE;
	mad.lo.u32 %r19, %r13, %r1, %r12;
	mul.lo.u32 %r19, %r19, %r3;
	add.u32 %r19, %r19, %r18;
	add.u32 %r19, %r19, %r11;
	mul.wide.u32 %rd5, %r19, 4;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.f32 %f3, [%rd6];
	cvt.u64.u32 %rd8, %r16;
	cvt.u64.u32 %rd9, %r6;
	mul.lo.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r7;
	add.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r5;
	mul.lo.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r17;
	add.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r15;
	mul.lo.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r14;
	cvt.u64.u32 %rd10, %r3;
	mul.lo.u64 %rd9, %rd9, %rd10;
	add.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r18;
	add.u64 %rd8, %rd8, %rd9;
	shl.b64 %rd8, %rd8, 2;
	add.u64 %rd6, %rd2, %rd8;
	ld.global.f32 %f4, [%rd6];
	fma.rn.f32 %f2, %f3, %f4, %f2;
	add.u32 %r18, %r18, 1;
	bra GQA_DOT2;
GQA_DOT2_DONE:
	mul.rn.f32 %f2, %f2, %f10;
	sub.rn.f32 %f2, %f2, %f1;
	mul.f32 %f2, %f2, 0f3FB8AA3B;
	max.f32 %f2, %f2, 0fC2FE0000;
	min.f32 %f2, %f2, 0f42FE0000;
	ex2.approx.f32 %f2, %f2;
	add.rn.f32 %f5, %f5, %f2;
	add.u32 %r17, %r17, 1;
	bra GQA_SUM;
GQA_SUM_DONE:
	rcp.rn.f32 %f5, %f5;
	mov.u32 %r18, 0;
GQA_CLEAR:
	setp.ge.u32 %p1, %r18, %r3;
	@%p1 bra GQA_MIX;
	mad.lo.u32 %r19, %r13, %r1, %r12;
	mul.lo.u32 %r19, %r19, %r3;
	add.u32 %r19, %r19, %r18;
	add.u32 %r19, %r19, %r21;
	mul.wide.u32 %rd5, %r19, 4;
	add.u64 %rd6, %rd4, %rd5;
	mov.f32 %f6, 0f00000000;
	st.global.f32 [%rd6], %f6;
	add.u32 %r18, %r18, 1;
	bra GQA_CLEAR;
GQA_MIX:
	mov.u32 %r17, 0;
GQA_MIX_T:
	setp.ge.u32 %p1, %r17, %r4;
	@%p1 bra GQA_DONE;
	mov.f32 %f2, 0f00000000;
	mov.u32 %r18, 0;
GQA_DOT3:
	setp.ge.u32 %p2, %r18, %r3;
	@%p2 bra GQA_DOT3_DONE;
	mad.lo.u32 %r19, %r13, %r1, %r12;
	mul.lo.u32 %r19, %r19, %r3;
	add.u32 %r19, %r19, %r18;
	add.u32 %r19, %r19, %r11;
	mul.wide.u32 %rd5, %r19, 4;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.f32 %f3, [%rd6];
	cvt.u64.u32 %rd8, %r16;
	cvt.u64.u32 %rd9, %r6;
	mul.lo.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r7;
	add.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r5;
	mul.lo.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r17;
	add.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r15;
	mul.lo.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r14;
	cvt.u64.u32 %rd10, %r3;
	mul.lo.u64 %rd9, %rd9, %rd10;
	add.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r18;
	add.u64 %rd8, %rd8, %rd9;
	shl.b64 %rd8, %rd8, 2;
	add.u64 %rd6, %rd2, %rd8;
	ld.global.f32 %f4, [%rd6];
	fma.rn.f32 %f2, %f3, %f4, %f2;
	add.u32 %r18, %r18, 1;
	bra GQA_DOT3;
GQA_DOT3_DONE:
	mul.rn.f32 %f2, %f2, %f10;
	sub.rn.f32 %f2, %f2, %f1;
	mul.f32 %f2, %f2, 0f3FB8AA3B;
	max.f32 %f2, %f2, 0fC2FE0000;
	min.f32 %f2, %f2, 0f42FE0000;
	ex2.approx.f32 %f2, %f2;
	mul.rn.f32 %f2, %f2, %f5;
	mov.u32 %r18, 0;
GQA_ACC:
	setp.ge.u32 %p2, %r18, %r3;
	@%p2 bra GQA_ACC_DONE;
	cvt.u64.u32 %rd8, %r16;
	cvt.u64.u32 %rd9, %r6;
	mul.lo.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r7;
	add.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r5;
	mul.lo.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r17;
	add.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r15;
	mul.lo.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r14;
	cvt.u64.u32 %rd10, %r3;
	mul.lo.u64 %rd9, %rd9, %rd10;
	add.u64 %rd8, %rd8, %rd9;
	cvt.u64.u32 %rd9, %r18;
	add.u64 %rd8, %rd8, %rd9;
	shl.b64 %rd8, %rd8, 2;
	add.u64 %rd6, %rd3, %rd8;
	ld.global.f32 %f3, [%rd6];
	mad.lo.u32 %r19, %r13, %r1, %r12;
	mul.lo.u32 %r19, %r19, %r3;
	add.u32 %r19, %r19, %r18;
	add.u32 %r19, %r19, %r21;
	mul.wide.u32 %rd5, %r19, 4;
	add.u64 %rd7, %rd4, %rd5;
	ld.global.f32 %f4, [%rd7];
	fma.rn.f32 %f4, %f2, %f3, %f4;
	st.global.f32 [%rd7], %f4;
	add.u32 %r18, %r18, 1;
	bra GQA_ACC;
GQA_ACC_DONE:
	add.u32 %r17, %r17, 1;
	bra GQA_MIX_T;
GQA_DONE:
	ret;
}

.visible .entry rr_sqrelu_f32(
	.param .u64 p_x,
	.param .u64 p_y,
	.param .u32 p_n,
	.param .u32 p_xoff,
	.param .u32 p_yoff
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<12>;
	.reg .f32 %f<4>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [p_x];
	ld.param.u64 %rd2, [p_y];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_xoff];
	ld.param.u32 %r3, [p_yoff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ntid.x;
	mov.u32 %r6, %tid.x;
	mad.lo.u32 %r7, %r4, %r5, %r6;
	setp.ge.u32 %p1, %r7, %r1;
	@%p1 bra SQ_DONE;
	add.u32 %r8, %r7, %r2;
	mul.wide.u32 %rd3, %r8, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f32 %f1, [%rd4];
	max.f32 %f1, %f1, 0f00000000;
	mul.rn.f32 %f1, %f1, %f1;
	mul.rn.f32 %f1, %f1, 0f3F000000;
	add.u32 %r8, %r7, %r3;
	mul.wide.u32 %rd3, %r8, 4;
	add.u64 %rd4, %rd2, %rd3;
	st.global.f32 [%rd4], %f1;
SQ_DONE:
	ret;
}

.visible .entry rr_decay_f32(
	.param .u64 p_x,
	.param .u64 p_decay,
	.param .u64 p_drive,
	.param .u32 p_n,
	.param .u32 p_batch,
	.param .u32 p_xoff,
	.param .u32 p_doff,
	.param .u32 p_joff
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<16>;
	.reg .f32 %f<4>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [p_x];
	ld.param.u64 %rd2, [p_decay];
	ld.param.u64 %rd3, [p_drive];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_batch];
	ld.param.u32 %r3, [p_xoff];
	ld.param.u32 %r4, [p_doff];
	ld.param.u32 %r5, [p_joff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	mov.u32 %r6, %ctaid.x;
	mov.u32 %r7, %ntid.x;
	mov.u32 %r8, %tid.x;
	mad.lo.u32 %r9, %r6, %r7, %r8;
	mov.u32 %r10, %ctaid.y;
	setp.ge.u32 %p1, %r9, %r1;
	@%p1 bra DC_DONE;
	setp.ge.u32 %p1, %r10, %r2;
	@%p1 bra DC_DONE;
	add.u32 %r11, %r4, %r9;
	mul.wide.u32 %rd4, %r11, 4;
	add.u64 %rd5, %rd2, %rd4;
	ld.global.f32 %f1, [%rd5];
	mad.lo.u32 %r11, %r10, %r1, %r9;
	add.u32 %r11, %r11, %r3;
	mul.wide.u32 %rd4, %r11, 4;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.f32 %f2, [%rd5];
	mad.lo.u32 %r12, %r10, %r1, %r9;
	add.u32 %r12, %r12, %r5;
	mul.wide.u32 %rd6, %r12, 4;
	add.u64 %rd7, %rd3, %rd6;
	ld.global.f32 %f3, [%rd7];
	fma.rn.f32 %f2, %f1, %f2, %f3;
	st.global.f32 [%rd5], %f2;
DC_DONE:
	ret;
}

.visible .entry rr_tanh_affine_f32(
	.param .u64 p_raw,
	.param .u64 p_base,
	.param .u64 p_out,
	.param .u32 p_group,
	.param .u32 p_batch,
	.param .u32 p_roff,
	.param .u32 p_boff,
	.param .u32 p_ooff,
	.param .f32 p_scale
)
{
	.reg .pred %p<3>;
	.reg .b32 %r<10>;
	.reg .f32 %f<8>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [p_raw];
	ld.param.u64 %rd2, [p_base];
	ld.param.u64 %rd3, [p_out];
	ld.param.u32 %r1, [p_group];
	ld.param.u32 %r2, [p_batch];
	ld.param.u32 %r3, [p_roff];
	ld.param.u32 %r4, [p_boff];
	ld.param.u32 %r5, [p_ooff];
	ld.param.f32 %f6, [p_scale];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	mov.u32 %r6, %ctaid.x;
	mov.u32 %r7, %ctaid.y;
	setp.ge.u32 %p1, %r6, %r1;
	@%p1 bra TH_DONE;
	setp.ge.u32 %p1, %r7, %r2;
	@%p1 bra TH_DONE;
	mad.lo.u32 %r8, %r7, %r1, %r6;
	add.u32 %r8, %r8, %r3;
	mul.wide.u32 %rd4, %r8, 4;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.f32 %f1, [%rd5];
	abs.f32 %f2, %f1;
	add.rn.f32 %f2, %f2, %f2;
	neg.f32 %f2, %f2;
	mul.f32 %f2, %f2, 0f3FB8AA3B;
	max.f32 %f2, %f2, 0fC2FE0000;
	min.f32 %f2, %f2, 0f42FE0000;
	ex2.approx.f32 %f2, %f2;
	mov.f32 %f3, 0f3F800000;
	sub.rn.f32 %f4, %f3, %f2;
	add.rn.f32 %f5, %f3, %f2;
	rcp.rn.f32 %f5, %f5;
	mul.rn.f32 %f4, %f4, %f5;
	setp.lt.f32 %p2, %f1, 0f00000000;
	@%p2 neg.f32 %f4, %f4;
	add.u32 %r9, %r4, %r6;
	mul.wide.u32 %rd4, %r9, 4;
	add.u64 %rd5, %rd2, %rd4;
	ld.global.f32 %f7, [%rd5];
	fma.rn.f32 %f4, %f6, %f4, %f7;
	mad.lo.u32 %r8, %r7, %r1, %r6;
	add.u32 %r8, %r8, %r5;
	mul.wide.u32 %rd4, %r8, 4;
	add.u64 %rd5, %rd3, %rd4;
	st.global.f32 [%rd5], %f4;
TH_DONE:
	ret;
}

.visible .entry rr_hc_mix_f32(
	.param .u64 p_s0,
	.param .u64 p_s1,
	.param .u64 p_a0,
	.param .u64 p_a1,
	.param .u64 p_y,
	.param .u32 p_d,
	.param .u32 p_batch,
	.param .u32 p_row,
	.param .u32 p_s0off,
	.param .u32 p_s1off,
	.param .u32 p_a0off,
	.param .u32 p_a1off,
	.param .u32 p_yoff
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<16>;
	.reg .f32 %f<6>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [p_s0];
	ld.param.u64 %rd2, [p_s1];
	ld.param.u64 %rd3, [p_a0];
	ld.param.u64 %rd4, [p_a1];
	ld.param.u64 %rd5, [p_y];
	ld.param.u32 %r1, [p_d];
	ld.param.u32 %r2, [p_batch];
	ld.param.u32 %r3, [p_row];
	ld.param.u32 %r4, [p_s0off];
	ld.param.u32 %r5, [p_s1off];
	ld.param.u32 %r6, [p_a0off];
	ld.param.u32 %r7, [p_a1off];
	ld.param.u32 %r8, [p_yoff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	cvta.to.global.u64 %rd5, %rd5;
	mov.u32 %r9, %ctaid.x;
	mov.u32 %r10, %ntid.x;
	mov.u32 %r11, %tid.x;
	mad.lo.u32 %r12, %r9, %r10, %r11;
	mov.u32 %r13, %ctaid.y;
	setp.ge.u32 %p1, %r12, %r1;
	@%p1 bra HM_DONE;
	setp.ge.u32 %p1, %r13, %r2;
	@%p1 bra HM_DONE;
	mul.lo.u32 %r14, %r13, 3;
	add.u32 %r14, %r14, %r3;
	add.u32 %r15, %r6, %r14;
	mul.wide.u32 %rd6, %r15, 4;
	add.u64 %rd7, %rd3, %rd6;
	ld.global.f32 %f1, [%rd7];
	add.u32 %r15, %r7, %r14;
	mul.wide.u32 %rd6, %r15, 4;
	add.u64 %rd7, %rd4, %rd6;
	ld.global.f32 %f2, [%rd7];
	mad.lo.u32 %r14, %r13, %r1, %r12;
	add.u32 %r15, %r14, %r4;
	mul.wide.u32 %rd6, %r15, 4;
	add.u64 %rd7, %rd1, %rd6;
	ld.global.f32 %f3, [%rd7];
	add.u32 %r15, %r14, %r5;
	mul.wide.u32 %rd6, %r15, 4;
	add.u64 %rd7, %rd2, %rd6;
	ld.global.f32 %f4, [%rd7];
	mul.rn.f32 %f5, %f1, %f3;
	fma.rn.f32 %f5, %f2, %f4, %f5;
	add.u32 %r15, %r14, %r8;
	mul.wide.u32 %rd6, %r15, 4;
	add.u64 %rd7, %rd5, %rd6;
	st.global.f32 [%rd7], %f5;
HM_DONE:
	ret;
}

.visible .entry rr_hc_write_f32(
	.param .u64 p_y,
	.param .u64 p_beta,
	.param .u64 p_upd,
	.param .u64 p_s,
	.param .u32 p_d,
	.param .u32 p_batch,
	.param .u32 p_yoff,
	.param .u32 p_boff,
	.param .u32 p_uoff,
	.param .u32 p_soff
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<16>;
	.reg .f32 %f<4>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [p_y];
	ld.param.u64 %rd2, [p_beta];
	ld.param.u64 %rd3, [p_upd];
	ld.param.u64 %rd4, [p_s];
	ld.param.u32 %r1, [p_d];
	ld.param.u32 %r2, [p_batch];
	ld.param.u32 %r3, [p_yoff];
	ld.param.u32 %r4, [p_boff];
	ld.param.u32 %r5, [p_uoff];
	ld.param.u32 %r6, [p_soff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	mov.u32 %r7, %ctaid.x;
	mov.u32 %r8, %ntid.x;
	mov.u32 %r9, %tid.x;
	mad.lo.u32 %r10, %r7, %r8, %r9;
	mov.u32 %r11, %ctaid.y;
	setp.ge.u32 %p1, %r10, %r1;
	@%p1 bra HW_DONE;
	setp.ge.u32 %p1, %r11, %r2;
	@%p1 bra HW_DONE;
	add.u32 %r12, %r4, %r11;
	mul.wide.u32 %rd5, %r12, 4;
	add.u64 %rd6, %rd2, %rd5;
	ld.global.f32 %f1, [%rd6];
	mad.lo.u32 %r12, %r11, %r1, %r10;
	add.u32 %r7, %r12, %r5;
	mul.wide.u32 %rd5, %r7, 4;
	add.u64 %rd6, %rd3, %rd5;
	ld.global.f32 %f2, [%rd6];
	add.u32 %r7, %r12, %r3;
	mul.wide.u32 %rd5, %r7, 4;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.f32 %f3, [%rd6];
	fma.rn.f32 %f3, %f1, %f2, %f3;
	add.u32 %r7, %r12, %r6;
	mul.wide.u32 %rd5, %r7, 4;
	add.u64 %rd6, %rd4, %rd5;
	st.global.f32 [%rd6], %f3;
HW_DONE:
	ret;
}

.visible .entry rr_sigmoid_mul_f32(
	.param .u64 p_carried,
	.param .u64 p_gate,
	.param .u64 p_out,
	.param .u32 p_n,
	.param .u32 p_coff,
	.param .u32 p_goff,
	.param .u32 p_ooff
)
{
	.reg .pred %p<3>;
	.reg .b32 %r<12>;
	.reg .f32 %f<6>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [p_carried];
	ld.param.u64 %rd2, [p_gate];
	ld.param.u64 %rd3, [p_out];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_coff];
	ld.param.u32 %r3, [p_goff];
	ld.param.u32 %r4, [p_ooff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	mov.u32 %r5, %ctaid.x;
	mov.u32 %r6, %ntid.x;
	mov.u32 %r7, %tid.x;
	mad.lo.u32 %r8, %r5, %r6, %r7;
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra SG_DONE;
	add.u32 %r5, %r8, %r3;
	mul.wide.u32 %rd4, %r5, 4;
	add.u64 %rd5, %rd2, %rd4;
	ld.global.f32 %f1, [%rd5];
	setp.ge.f32 %p2, %f1, 0f00000000;
	@%p2 bra SG_POS;
	mul.f32 %f2, %f1, 0f3FB8AA3B;
	max.f32 %f2, %f2, 0fC2FE0000;
	min.f32 %f2, %f2, 0f42FE0000;
	ex2.approx.f32 %f2, %f2;
	add.f32 %f3, %f2, 0f3F800000;
	rcp.rn.f32 %f3, %f3;
	mul.rn.f32 %f2, %f2, %f3;
	bra SG_MUL;
SG_POS:
	neg.f32 %f2, %f1;
	mul.f32 %f2, %f2, 0f3FB8AA3B;
	max.f32 %f2, %f2, 0fC2FE0000;
	min.f32 %f2, %f2, 0f42FE0000;
	ex2.approx.f32 %f2, %f2;
	add.f32 %f2, %f2, 0f3F800000;
	rcp.rn.f32 %f2, %f2;
SG_MUL:
	add.u32 %r5, %r8, %r2;
	mul.wide.u32 %rd4, %r5, 4;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.f32 %f4, [%rd5];
	mul.rn.f32 %f4, %f4, %f2;
	add.u32 %r5, %r8, %r4;
	mul.wide.u32 %rd4, %r5, 4;
	add.u64 %rd5, %rd3, %rd4;
	st.global.f32 [%rd5], %f4;
SG_DONE:
	ret;
}

.visible .entry rr_axpy_gain_f32(
	.param .u64 p_a,
	.param .u64 p_b,
	.param .u64 p_gain,
	.param .u64 p_out,
	.param .u32 p_n,
	.param .u32 p_batch,
	.param .u32 p_aoff,
	.param .u32 p_boff,
	.param .u32 p_goff,
	.param .u32 p_ooff,
	.param .f32 p_alpha
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<16>;
	.reg .f32 %f<6>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [p_a];
	ld.param.u64 %rd2, [p_b];
	ld.param.u64 %rd3, [p_gain];
	ld.param.u64 %rd4, [p_out];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_batch];
	ld.param.u32 %r3, [p_aoff];
	ld.param.u32 %r4, [p_boff];
	ld.param.u32 %r5, [p_goff];
	ld.param.u32 %r6, [p_ooff];
	ld.param.f32 %f5, [p_alpha];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	cvta.to.global.u64 %rd4, %rd4;
	mov.u32 %r7, %ctaid.x;
	mov.u32 %r8, %ntid.x;
	mov.u32 %r9, %tid.x;
	mad.lo.u32 %r10, %r7, %r8, %r9;
	mov.u32 %r11, %ctaid.y;
	setp.ge.u32 %p1, %r10, %r1;
	@%p1 bra AX_DONE;
	setp.ge.u32 %p1, %r11, %r2;
	@%p1 bra AX_DONE;
	add.u32 %r12, %r5, %r11;
	mul.wide.u32 %rd5, %r12, 4;
	add.u64 %rd6, %rd3, %rd5;
	ld.global.f32 %f1, [%rd6];
	mul.rn.f32 %f1, %f1, %f5;
	mad.lo.u32 %r12, %r11, %r1, %r10;
	add.u32 %r7, %r12, %r4;
	mul.wide.u32 %rd5, %r7, 4;
	add.u64 %rd6, %rd2, %rd5;
	ld.global.f32 %f2, [%rd6];
	add.u32 %r7, %r12, %r3;
	mul.wide.u32 %rd5, %r7, 4;
	add.u64 %rd6, %rd1, %rd5;
	ld.global.f32 %f3, [%rd6];
	fma.rn.f32 %f3, %f1, %f2, %f3;
	add.u32 %r7, %r12, %r6;
	mul.wide.u32 %rd5, %r7, 4;
	add.u64 %rd6, %rd4, %rd5;
	st.global.f32 [%rd6], %f3;
AX_DONE:
	ret;
}

.visible .entry rr_add_f32(
	.param .u64 p_a,
	.param .u64 p_b,
	.param .u64 p_out,
	.param .u32 p_n,
	.param .u32 p_aoff,
	.param .u32 p_boff,
	.param .u32 p_ooff
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<12>;
	.reg .f32 %f<4>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [p_a];
	ld.param.u64 %rd2, [p_b];
	ld.param.u64 %rd3, [p_out];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_aoff];
	ld.param.u32 %r3, [p_boff];
	ld.param.u32 %r4, [p_ooff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	mov.u32 %r5, %ctaid.x;
	mov.u32 %r6, %ntid.x;
	mov.u32 %r7, %tid.x;
	mad.lo.u32 %r8, %r5, %r6, %r7;
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra AD_DONE;
	add.u32 %r5, %r8, %r2;
	mul.wide.u32 %rd4, %r5, 4;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.f32 %f1, [%rd5];
	add.u32 %r5, %r8, %r3;
	mul.wide.u32 %rd4, %r5, 4;
	add.u64 %rd5, %rd2, %rd4;
	ld.global.f32 %f2, [%rd5];
	add.rn.f32 %f1, %f1, %f2;
	add.u32 %r5, %r8, %r4;
	mul.wide.u32 %rd4, %r5, 4;
	add.u64 %rd5, %rd3, %rd4;
	st.global.f32 [%rd5], %f1;
AD_DONE:
	ret;
}

.visible .entry rr_mul_vec_f32(
	.param .u64 p_a,
	.param .u64 p_scale,
	.param .u64 p_out,
	.param .u32 p_n,
	.param .u32 p_batch,
	.param .u32 p_aoff,
	.param .u32 p_soff,
	.param .u32 p_ooff
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<16>;
	.reg .f32 %f<4>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [p_a];
	ld.param.u64 %rd2, [p_scale];
	ld.param.u64 %rd3, [p_out];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_batch];
	ld.param.u32 %r3, [p_aoff];
	ld.param.u32 %r4, [p_soff];
	ld.param.u32 %r5, [p_ooff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvta.to.global.u64 %rd3, %rd3;
	mov.u32 %r6, %ctaid.x;
	mov.u32 %r7, %ntid.x;
	mov.u32 %r8, %tid.x;
	mad.lo.u32 %r9, %r6, %r7, %r8;
	mov.u32 %r10, %ctaid.y;
	setp.ge.u32 %p1, %r9, %r1;
	@%p1 bra MV_DONE;
	setp.ge.u32 %p1, %r10, %r2;
	@%p1 bra MV_DONE;
	add.u32 %r11, %r4, %r9;
	mul.wide.u32 %rd4, %r11, 4;
	add.u64 %rd5, %rd2, %rd4;
	ld.global.f32 %f1, [%rd5];
	mad.lo.u32 %r11, %r10, %r1, %r9;
	add.u32 %r12, %r11, %r3;
	mul.wide.u32 %rd4, %r12, 4;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.f32 %f2, [%rd5];
	mul.rn.f32 %f2, %f2, %f1;
	add.u32 %r12, %r11, %r5;
	mul.wide.u32 %rd4, %r12, 4;
	add.u64 %rd5, %rd3, %rd4;
	st.global.f32 [%rd5], %f2;
MV_DONE:
	ret;
}

.visible .entry rr_embed_bf16(
	.param .u64 p_w,
	.param .u64 p_dst,
	.param .u32 p_token,
	.param .u32 p_d,
	.param .u32 p_batch,
	.param .u32 p_woff,
	.param .u32 p_doff
)
{
	.reg .pred %p<2>;
	.reg .b16 %h<2>;
	.reg .b32 %r<12>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [p_w];
	ld.param.u64 %rd2, [p_dst];
	ld.param.u32 %r1, [p_token];
	ld.param.u32 %r2, [p_d];
	ld.param.u32 %r3, [p_batch];
	ld.param.u32 %r4, [p_woff];
	ld.param.u32 %r5, [p_doff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvt.u64.u32 %rd3, %r4;
	add.u64 %rd1, %rd1, %rd3;
	mov.u32 %r6, %ctaid.x;
	mov.u32 %r7, %ntid.x;
	mov.u32 %r8, %tid.x;
	mad.lo.u32 %r9, %r6, %r7, %r8;
	mov.u32 %r10, %ctaid.y;
	setp.ge.u32 %p1, %r9, %r2;
	@%p1 bra EB_DONE;
	setp.ge.u32 %p1, %r10, %r3;
	@%p1 bra EB_DONE;
	mad.lo.u32 %r11, %r1, %r2, %r9;
	mul.wide.u32 %rd4, %r11, 2;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.u16 %h1, [%rd5];
	cvt.u32.u16 %r11, %h1;
	shl.b32 %r11, %r11, 16;
	mov.b32 %f1, %r11;
	mad.lo.u32 %r11, %r10, %r2, %r9;
	add.u32 %r11, %r11, %r5;
	mul.wide.u32 %rd4, %r11, 4;
	add.u64 %rd5, %rd2, %rd4;
	st.global.f32 [%rd5], %f1;
EB_DONE:
	ret;
}

.visible .entry rr_embed_q8(
	.param .u64 p_w,
	.param .u64 p_dst,
	.param .u32 p_token,
	.param .u32 p_d,
	.param .u32 p_batch,
	.param .u32 p_woff,
	.param .u32 p_doff
)
{
	.reg .pred %p<2>;
	.reg .b16 %h<2>;
	.reg .b32 %r<16>;
	.reg .f32 %f<4>;
	.reg .b64 %rd<8>;
	ld.param.u64 %rd1, [p_w];
	ld.param.u64 %rd2, [p_dst];
	ld.param.u32 %r1, [p_token];
	ld.param.u32 %r2, [p_d];
	ld.param.u32 %r3, [p_batch];
	ld.param.u32 %r4, [p_woff];
	ld.param.u32 %r5, [p_doff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	cvt.u64.u32 %rd3, %r4;
	add.u64 %rd1, %rd1, %rd3;
	mov.u32 %r6, %ctaid.x;
	mov.u32 %r7, %ntid.x;
	mov.u32 %r8, %tid.x;
	mad.lo.u32 %r9, %r6, %r7, %r8;
	mov.u32 %r10, %ctaid.y;
	setp.ge.u32 %p1, %r9, %r2;
	@%p1 bra EQ_DONE;
	setp.ge.u32 %p1, %r10, %r3;
	@%p1 bra EQ_DONE;
	shr.u32 %r11, %r2, 5;
	shr.u32 %r12, %r9, 5;
	mad.lo.u32 %r13, %r1, %r11, %r12;
	mul.lo.u32 %r14, %r13, 34;
	and.b32 %r15, %r9, 31;
	cvt.u64.u32 %rd4, %r14;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.u16 %h1, [%rd5];
	cvt.f32.f16 %f1, %h1;
	add.u32 %r14, %r14, 2;
	add.u32 %r14, %r14, %r15;
	cvt.u64.u32 %rd4, %r14;
	add.u64 %rd5, %rd1, %rd4;
	ld.global.u8 %h1, [%rd5];
	cvt.u32.u16 %r13, %h1;
	and.b32 %r13, %r13, 255;
	setp.gt.u32 %p1, %r13, 127;
	@%p1 sub.u32 %r13, %r13, 256;
	cvt.rn.f32.s32 %f2, %r13;
	mul.rn.f32 %f1, %f1, %f2;
	mad.lo.u32 %r13, %r10, %r2, %r9;
	add.u32 %r13, %r13, %r5;
	mul.wide.u32 %rd4, %r13, 4;
	add.u64 %rd5, %rd2, %rd4;
	st.global.f32 [%rd5], %f1;
EQ_DONE:
	ret;
}

.visible .entry rr_gather_f32(
	.param .u64 p_src,
	.param .u64 p_dst,
	.param .u32 p_lane0,
	.param .u32 p_pos,
	.param .u32 p_cap,
	.param .u32 p_width,
	.param .u32 p_batch,
	.param .u32 p_drow,
	.param .u32 p_doff
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<16>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [p_src];
	ld.param.u64 %rd2, [p_dst];
	ld.param.u32 %r1, [p_lane0];
	ld.param.u32 %r2, [p_pos];
	ld.param.u32 %r3, [p_cap];
	ld.param.u32 %r4, [p_width];
	ld.param.u32 %r5, [p_batch];
	ld.param.u32 %r6, [p_drow];
	ld.param.u32 %r7, [p_doff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	mov.u32 %r8, %ctaid.x;
	mov.u32 %r9, %ntid.x;
	mov.u32 %r10, %tid.x;
	mad.lo.u32 %r11, %r8, %r9, %r10;
	mov.u32 %r12, %ctaid.y;
	setp.ge.u32 %p1, %r11, %r4;
	@%p1 bra GA_DONE;
	setp.ge.u32 %p1, %r12, %r5;
	@%p1 bra GA_DONE;
	add.u32 %r13, %r1, %r12;
	mul.lo.u32 %r13, %r13, %r3;
	add.u32 %r13, %r13, %r2;
	mul.lo.u32 %r13, %r13, %r4;
	add.u32 %r13, %r13, %r11;
	mul.wide.u32 %rd3, %r13, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f32 %f1, [%rd4];
	add.u32 %r13, %r6, %r12;
	mul.lo.u32 %r13, %r13, %r4;
	add.u32 %r13, %r13, %r11;
	add.u32 %r13, %r13, %r7;
	mul.wide.u32 %rd3, %r13, 4;
	add.u64 %rd4, %rd2, %rd3;
	st.global.f32 [%rd4], %f1;
GA_DONE:
	ret;
}

.visible .entry rr_fill_f32(
	.param .u64 p_dst,
	.param .u32 p_n,
	.param .u32 p_off,
	.param .u32 p_off_hi,
	.param .f32 p_value
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<8>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [p_dst];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_off];
	ld.param.u32 %r7, [p_off_hi];
	ld.param.f32 %f1, [p_value];
	cvta.to.global.u64 %rd1, %rd1;
	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mov.u32 %r5, %tid.x;
	mad.lo.u32 %r6, %r3, %r4, %r5;
	setp.ge.u32 %p1, %r6, %r1;
	@%p1 bra FL_DONE;
	mov.b64 %rd4, {%r2, %r7};
	cvt.u64.u32 %rd2, %r6;
	add.u64 %rd2, %rd2, %rd4;
	shl.b64 %rd2, %rd2, 2;
	add.u64 %rd3, %rd1, %rd2;
	st.global.f32 [%rd3], %f1;
FL_DONE:
	ret;
}

.visible .entry rr_copy_f32(
	.param .u64 p_src,
	.param .u64 p_dst,
	.param .u32 p_n,
	.param .u32 p_soff,
	.param .u32 p_doff
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<12>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [p_src];
	ld.param.u64 %rd2, [p_dst];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_soff];
	ld.param.u32 %r3, [p_doff];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ntid.x;
	mov.u32 %r6, %tid.x;
	mad.lo.u32 %r7, %r4, %r5, %r6;
	setp.ge.u32 %p1, %r7, %r1;
	@%p1 bra CP_DONE;
	add.u32 %r8, %r7, %r2;
	mul.wide.u32 %rd3, %r8, 4;
	add.u64 %rd4, %rd1, %rd3;
	ld.global.f32 %f1, [%rd4];
	add.u32 %r8, %r7, %r3;
	mul.wide.u32 %rd3, %r8, 4;
	add.u64 %rd4, %rd2, %rd3;
	st.global.f32 [%rd4], %f1;
CP_DONE:
	ret;
}

.visible .entry rr_scale_span_f32(
	.param .u64 p_buf,
	.param .u32 p_lane,
	.param .u32 p_slot,
	.param .u32 p_pos,
	.param .u32 p_cap,
	.param .u32 p_slots,
	.param .u32 p_width,
	.param .f32 p_factor
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<12>;
	.reg .f32 %f<4>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [p_buf];
	ld.param.u32 %r1, [p_lane];
	ld.param.u32 %r2, [p_slot];
	ld.param.u32 %r3, [p_pos];
	ld.param.u32 %r4, [p_cap];
	ld.param.u32 %r5, [p_slots];
	ld.param.u32 %r6, [p_width];
	ld.param.f32 %f1, [p_factor];
	cvta.to.global.u64 %rd1, %rd1;
	mov.u32 %r7, %ctaid.x;
	mov.u32 %r8, %ntid.x;
	mov.u32 %r9, %tid.x;
	mad.lo.u32 %r10, %r7, %r8, %r9;
	setp.ge.u32 %p1, %r10, %r6;
	@%p1 bra SS_DONE;
	cvt.u64.u32 %rd2, %r1;
	cvt.u64.u32 %rd4, %r5;
	mul.lo.u64 %rd2, %rd2, %rd4;
	cvt.u64.u32 %rd4, %r2;
	add.u64 %rd2, %rd2, %rd4;
	cvt.u64.u32 %rd4, %r4;
	mul.lo.u64 %rd2, %rd2, %rd4;
	cvt.u64.u32 %rd4, %r3;
	add.u64 %rd2, %rd2, %rd4;
	cvt.u64.u32 %rd4, %r6;
	mul.lo.u64 %rd2, %rd2, %rd4;
	cvt.u64.u32 %rd4, %r10;
	add.u64 %rd2, %rd2, %rd4;
	shl.b64 %rd2, %rd2, 2;
	add.u64 %rd3, %rd1, %rd2;
	ld.global.f32 %f2, [%rd3];
	mul.rn.f32 %f2, %f2, %f1;
	st.global.f32 [%rd3], %f2;
SS_DONE:
	ret;
}

.visible .entry rr_loopcd_f32(
	.param .u64 p_buf,
	.param .u32 p_n,
	.param .u32 p_batch,
	.param .u32 p_moff,
	.param .u32 p_roff,
	.param .u32 p_eoff,
	.param .u32 p_yoff,
	.param .f32 p_omega,
	.param .f32 p_eps
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<12>;
	.reg .f32 %f<5>;
	.reg .f64 %fd<11>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [p_buf];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_batch];
	ld.param.u32 %r3, [p_moff];
	ld.param.u32 %r4, [p_roff];
	ld.param.u32 %r5, [p_eoff];
	ld.param.u32 %r6, [p_yoff];
	ld.param.f32 %f1, [p_omega];
	ld.param.f32 %f2, [p_eps];
	cvta.to.global.u64 %rd1, %rd1;
	mov.u32 %r7, %ctaid.x;
	setp.ge.u32 %p1, %r7, %r2;
	@%p1 bra LCD_DONE;
	setp.eq.u32 %p1, %r1, 0;
	@%p1 bra LCD_DONE;
	cvt.rn.f64.u32 %fd1, %r1;
	cvt.f64.f32 %fd9, %f1;
	cvt.f64.f32 %fd10, %f2;
	mov.f64 %fd2, 0d0000000000000000;
	mov.f64 %fd3, 0d0000000000000000;
	mov.u32 %r8, 0;
LCD_SUM:
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra LCD_RATIO;
	mad.lo.u32 %r9, %r7, %r1, %r8;
	add.u32 %r10, %r9, %r3;
	mul.wide.u32 %rd2, %r10, 4;
	add.u64 %rd3, %rd1, %rd2;
	ld.global.f32 %f3, [%rd3];
	add.u32 %r10, %r9, %r4;
	mul.wide.u32 %rd2, %r10, 4;
	add.u64 %rd3, %rd1, %rd2;
	ld.global.f32 %f4, [%rd3];
	cvt.f64.f32 %fd4, %f3;
	cvt.f64.f32 %fd5, %f4;
	sub.rn.f64 %fd6, %fd4, %fd5;
	mul.rn.f64 %fd6, %fd6, %fd9;
	add.rn.f64 %fd6, %fd4, %fd6;
	mul.rn.f64 %fd7, %fd4, %fd4;
	add.rn.f64 %fd2, %fd2, %fd7;
	mul.rn.f64 %fd7, %fd6, %fd6;
	add.rn.f64 %fd3, %fd3, %fd7;
	add.u32 %r8, %r8, 1;
	bra LCD_SUM;
LCD_RATIO:
	div.rn.f64 %fd2, %fd2, %fd1;
	add.rn.f64 %fd2, %fd2, %fd10;
	sqrt.rn.f64 %fd2, %fd2;
	div.rn.f64 %fd3, %fd3, %fd1;
	add.rn.f64 %fd3, %fd3, %fd10;
	sqrt.rn.f64 %fd3, %fd3;
	div.rn.f64 %fd8, %fd2, %fd3;
	mov.u32 %r8, 0;
LCD_STORE:
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra LCD_DONE;
	mad.lo.u32 %r9, %r7, %r1, %r8;
	add.u32 %r10, %r9, %r3;
	mul.wide.u32 %rd2, %r10, 4;
	add.u64 %rd3, %rd1, %rd2;
	ld.global.f32 %f3, [%rd3];
	add.u32 %r10, %r9, %r4;
	mul.wide.u32 %rd2, %r10, 4;
	add.u64 %rd3, %rd1, %rd2;
	ld.global.f32 %f4, [%rd3];
	cvt.f64.f32 %fd4, %f3;
	cvt.f64.f32 %fd5, %f4;
	sub.rn.f64 %fd6, %fd4, %fd5;
	mul.rn.f64 %fd6, %fd6, %fd9;
	add.rn.f64 %fd6, %fd4, %fd6;
	cvt.rn.f32.f64 %f3, %fd6;
	mul.rn.f64 %fd7, %fd6, %fd8;
	cvt.rn.f32.f64 %f4, %fd7;
	add.u32 %r10, %r9, %r5;
	mul.wide.u32 %rd2, %r10, 4;
	add.u64 %rd3, %rd1, %rd2;
	st.global.f32 [%rd3], %f3;
	add.u32 %r10, %r9, %r6;
	mul.wide.u32 %rd2, %r10, 4;
	add.u64 %rd3, %rd1, %rd2;
	st.global.f32 [%rd3], %f4;
	add.u32 %r8, %r8, 1;
	bra LCD_STORE;
LCD_DONE:
	ret;
}

.visible .entry rr_copy_span_f32(
	.param .u64 p_buf,
	.param .u32 p_n,
	.param .u32 p_soff,
	.param .u32 p_doff
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<9>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [p_buf];
	ld.param.u32 %r1, [p_n];
	ld.param.u32 %r2, [p_soff];
	ld.param.u32 %r3, [p_doff];
	cvta.to.global.u64 %rd1, %rd1;
	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ntid.x;
	mov.u32 %r6, %tid.x;
	mad.lo.u32 %r7, %r4, %r5, %r6;
	setp.ge.u32 %p1, %r7, %r1;
	@%p1 bra CPS_DONE;
	add.u32 %r8, %r7, %r2;
	mul.wide.u32 %rd2, %r8, 4;
	add.u64 %rd3, %rd1, %rd2;
	ld.global.f32 %f1, [%rd3];
	add.u32 %r8, %r7, %r3;
	mul.wide.u32 %rd2, %r8, 4;
	add.u64 %rd3, %rd1, %rd2;
	st.global.f32 [%rd3], %f1;
CPS_DONE:
	ret;
}

.visible .entry rr_kv_copy_slot_f32(
	.param .u64 p_kv,
	.param .u32 p_lane0,
	.param .u32 p_dst_slot,
	.param .u32 p_src_slot,
	.param .u32 p_row0,
	.param .u32 p_rows,
	.param .u32 p_cap,
	.param .u32 p_slots,
	.param .u32 p_width,
	.param .u32 p_batch
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<16>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<10>;
	ld.param.u64 %rd1, [p_kv];
	ld.param.u32 %r1, [p_lane0];
	ld.param.u32 %r2, [p_dst_slot];
	ld.param.u32 %r3, [p_src_slot];
	ld.param.u32 %r4, [p_row0];
	ld.param.u32 %r5, [p_rows];
	ld.param.u32 %r6, [p_cap];
	ld.param.u32 %r7, [p_slots];
	ld.param.u32 %r8, [p_width];
	ld.param.u32 %r9, [p_batch];
	cvta.to.global.u64 %rd1, %rd1;
	mov.u32 %r10, %ctaid.x;
	mov.u32 %r11, %ntid.x;
	mov.u32 %r12, %tid.x;
	mad.lo.u32 %r13, %r10, %r11, %r12;
	mov.u32 %r14, %ctaid.y;
	setp.ge.u32 %p1, %r13, %r8;
	@%p1 bra KVC_DONE;
	setp.ge.u32 %p1, %r14, %r9;
	@%p1 bra KVC_DONE;
	setp.eq.u32 %p1, %r2, %r3;
	@%p1 bra KVC_DONE;
	cvt.u64.u32 %rd2, %r1;
	cvt.u64.u32 %rd8, %r14;
	add.u64 %rd2, %rd2, %rd8;
	cvt.u64.u32 %rd8, %r7;
	mul.lo.u64 %rd2, %rd2, %rd8;
	cvt.u64.u32 %rd3, %r3;
	add.u64 %rd3, %rd2, %rd3;
	cvt.u64.u32 %rd4, %r2;
	add.u64 %rd4, %rd2, %rd4;
	cvt.u64.u32 %rd8, %r6;
	mul.lo.u64 %rd3, %rd3, %rd8;
	mul.lo.u64 %rd4, %rd4, %rd8;
	cvt.u64.u32 %rd8, %r4;
	add.u64 %rd3, %rd3, %rd8;
	add.u64 %rd4, %rd4, %rd8;
	cvt.u64.u32 %rd5, %r8;
	mul.lo.u64 %rd3, %rd3, %rd5;
	mul.lo.u64 %rd4, %rd4, %rd5;
	cvt.u64.u32 %rd8, %r13;
	add.u64 %rd3, %rd3, %rd8;
	add.u64 %rd4, %rd4, %rd8;
	shl.b64 %rd3, %rd3, 2;
	shl.b64 %rd4, %rd4, 2;
	add.u64 %rd3, %rd1, %rd3;
	add.u64 %rd4, %rd1, %rd4;
	shl.b64 %rd5, %rd5, 2;
	mov.u32 %r15, 0;
KVC_LOOP:
	setp.ge.u32 %p1, %r15, %r5;
	@%p1 bra KVC_DONE;
	ld.global.f32 %f1, [%rd3];
	st.global.f32 [%rd4], %f1;
	add.u64 %rd3, %rd3, %rd5;
	add.u64 %rd4, %rd4, %rd5;
	add.u32 %r15, %r15, 1;
	bra KVC_LOOP;
KVC_DONE:
	ret;
}
";
