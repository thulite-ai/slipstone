//! The Inkling2 module's PTX text: seven hand-written kernels, PTX ISA 7.8
//! for `sm_80` and later, JIT-compiled by the driver for the device that
//! loads it (`sm_120` SASS on an RTX 5070 Ti). No C++ and no `nvcc`.
#![forbid(unsafe_code)]

/// The module text, NUL-terminated for `cuModuleLoadDataEx`.
pub(super) const TEXT: &core::ffi::CStr = cr"//
// Inkling 2 full-block kernels, hand-written PTX (no C++, no nvcc). PTX ISA 7.8 for
// sm_80 and later: the driver's JIT compiles it for the device it runs on (sm_120 SASS on
// an RTX 5070 Ti). Every launch is checked by the typed wrappers in
// crates/engine/src/inkling2/mod.rs.
//
.version 7.8
.target sm_80
.address_size 64

// rmsnorm_f32(x, w, y, n, eps): one block per row of n floats (block 256);
// y[i] = x[i] * (1 / sqrt(sum(x^2) / n + eps)) * w[i].
.visible .entry rmsnorm_f32(
	.param .u64 rmsnorm_x,
	.param .u64 rmsnorm_w,
	.param .u64 rmsnorm_y,
	.param .u32 rmsnorm_n,
	.param .f32 rmsnorm_eps
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<16>;
	.reg .f32 	%f<16>;
	.reg .b64 	%rd<12>;
	.shared .align 4 .f32 rms_part[32];

	ld.param.u64 	%rd1, [rmsnorm_x];
	ld.param.u64 	%rd2, [rmsnorm_w];
	ld.param.u64 	%rd3, [rmsnorm_y];
	ld.param.u32 	%r1, [rmsnorm_n];
	ld.param.f32 	%f1, [rmsnorm_eps];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	mov.u32 	%r2, %ctaid.x;
	mov.u32 	%r3, %tid.x;
	mov.u32 	%r4, %ntid.x;
	mul.wide.u32 	%rd4, %r2, %r1;
	shl.b64 	%rd4, %rd4, 2;
	add.s64 	%rd5, %rd1, %rd4;
	add.s64 	%rd6, %rd3, %rd4;
	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r5, %r3;
RMS_SUM:
	setp.ge.u32 	%p1, %r5, %r1;
	@%p1 bra 	RMS_SUM_DONE;
	mul.wide.u32 	%rd7, %r5, 4;
	add.s64 	%rd8, %rd5, %rd7;
	ld.global.f32 	%f3, [%rd8];
	fma.rn.f32 	%f2, %f3, %f3, %f2;
	add.u32 	%r5, %r5, %r4;
	bra 	RMS_SUM;
RMS_SUM_DONE:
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
	and.b32 	%r6, %r3, 31;
	shr.u32 	%r7, %r3, 5;
	mov.u32 	%r8, rms_part;
	shl.b32 	%r9, %r7, 2;
	add.u32 	%r9, %r8, %r9;
	setp.eq.u32 	%p2, %r6, 0;
	@%p2 st.shared.f32 	[%r9], %f2;
	bar.sync 	0;
	setp.ne.u32 	%p2, %r7, 0;
	@%p2 bra 	RMS_WAIT;
	add.u32 	%r10, %r4, 31;
	shr.u32 	%r10, %r10, 5;
	setp.lt.u32 	%p3, %r6, %r10;
	shl.b32 	%r11, %r6, 2;
	add.u32 	%r11, %r8, %r11;
	mov.f32 	%f4, 0f00000000;
	@%p3 ld.shared.f32 	%f4, [%r11];
	shfl.sync.bfly.b32 	%f3, %f4, 16, 31, -1;
	add.f32 	%f4, %f4, %f3;
	shfl.sync.bfly.b32 	%f3, %f4, 8, 31, -1;
	add.f32 	%f4, %f4, %f3;
	shfl.sync.bfly.b32 	%f3, %f4, 4, 31, -1;
	add.f32 	%f4, %f4, %f3;
	shfl.sync.bfly.b32 	%f3, %f4, 2, 31, -1;
	add.f32 	%f4, %f4, %f3;
	shfl.sync.bfly.b32 	%f3, %f4, 1, 31, -1;
	add.f32 	%f4, %f4, %f3;
	setp.eq.u32 	%p3, %r6, 0;
	@%p3 st.shared.f32 	[%r8], %f4;
RMS_WAIT:
	bar.sync 	0;
	ld.shared.f32 	%f5, [%r8];
	cvt.rn.f32.u32 	%f6, %r1;
	div.rn.f32 	%f7, %f5, %f6;
	add.f32 	%f7, %f7, %f1;
	sqrt.rn.f32 	%f8, %f7;
	rcp.rn.f32 	%f9, %f8;
	mov.u32 	%r5, %r3;
RMS_SCALE:
	setp.ge.u32 	%p1, %r5, %r1;
	@%p1 bra 	RMS_END;
	mul.wide.u32 	%rd7, %r5, 4;
	add.s64 	%rd8, %rd5, %rd7;
	ld.global.f32 	%f10, [%rd8];
	add.s64 	%rd9, %rd2, %rd7;
	ld.global.f32 	%f11, [%rd9];
	mul.f32 	%f12, %f10, %f9;
	mul.f32 	%f12, %f12, %f11;
	add.s64 	%rd10, %rd6, %rd7;
	st.global.f32 	[%rd10], %f12;
	add.u32 	%r5, %r5, %r4;
	bra 	RMS_SCALE;
RMS_END:
	ret;
}

// situ_act_f32(gate, up, out, n, gate_cap, up_cap, score): Inkling2's expert activation
// (Go weightedSwiGLU, experts.go:166-167, as the reference model code weighted_swiglu):
// out = softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap) * score, where
// softcap(v, c) = c * tanh(v / c) for c > 0 and v itself otherwise. One thread per element.
// tanh(t) = 1 - 2 / (e^(2t) + 1) and sigmoid(g) = 1 / (1 + e^(-g)), with e^v as ex2(v log2 e).
.visible .entry situ_act_f32(
	.param .u64 situ_gate,
	.param .u64 situ_up,
	.param .u64 situ_out,
	.param .u32 situ_n,
	.param .f32 situ_gate_cap,
	.param .f32 situ_up_cap,
	.param .f32 situ_score
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<8>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<10>;

	ld.param.u64 	%rd1, [situ_gate];
	ld.param.u64 	%rd2, [situ_up];
	ld.param.u64 	%rd3, [situ_out];
	ld.param.u32 	%r1, [situ_n];
	ld.param.f32 	%f20, [situ_gate_cap];
	ld.param.f32 	%f21, [situ_up_cap];
	ld.param.f32 	%f22, [situ_score];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	mov.u32 	%r2, %ctaid.x;
	mov.u32 	%r3, %ntid.x;
	mov.u32 	%r4, %tid.x;
	mad.lo.u32 	%r5, %r2, %r3, %r4;
	setp.ge.u32 	%p1, %r5, %r1;
	@%p1 bra 	SITU_END;
	mul.wide.u32 	%rd4, %r5, 4;
	add.s64 	%rd5, %rd1, %rd4;
	ld.global.f32 	%f1, [%rd5];
	add.s64 	%rd6, %rd2, %rd4;
	ld.global.f32 	%f2, [%rd6];
	mul.f32 	%f3, %f1, 0fBFB8AA3B;
	ex2.approx.ftz.f32 	%f4, %f3;
	add.f32 	%f5, %f4, 0f3F800000;
	rcp.rn.f32 	%f6, %f5;
	mov.f32 	%f7, %f1;
	setp.gt.f32 	%p2, %f20, 0f00000000;
	@!%p2 bra 	SITU_GATE_DONE;
	div.rn.f32 	%f8, %f1, %f20;
	mul.f32 	%f8, %f8, 0f4038AA3B;
	ex2.approx.ftz.f32 	%f8, %f8;
	add.f32 	%f8, %f8, 0f3F800000;
	div.rn.f32 	%f9, 0f40000000, %f8;
	sub.f32 	%f9, 0f3F800000, %f9;
	mul.f32 	%f7, %f9, %f20;
SITU_GATE_DONE:
	mov.f32 	%f12, %f2;
	setp.gt.f32 	%p3, %f21, 0f00000000;
	@!%p3 bra 	SITU_UP_DONE;
	div.rn.f32 	%f10, %f2, %f21;
	mul.f32 	%f10, %f10, 0f4038AA3B;
	ex2.approx.ftz.f32 	%f10, %f10;
	add.f32 	%f10, %f10, 0f3F800000;
	div.rn.f32 	%f11, 0f40000000, %f10;
	sub.f32 	%f11, 0f3F800000, %f11;
	mul.f32 	%f12, %f11, %f21;
SITU_UP_DONE:
	mul.f32 	%f13, %f7, %f6;
	mul.f32 	%f13, %f13, %f12;
	mul.f32 	%f13, %f13, %f22;
	add.s64 	%rd7, %rd3, %rd4;
	st.global.f32 	[%rd7], %f13;
SITU_END:
	ret;
}

// q8_0_gemv_f32(q, scales, biases, x, y, rows, k): the affine q8_0, MLX affine 8-bit with groups
// of 64 (the reference model code cache/kv/affine.rs: GROUP 64, BITS 8): w[r][c] =
// scale[r][c/64] * q[r][c] + bias[r][c/64], q one byte per weight (row-major), scale and bias
// bfloat16. y[r] = sum_c w[r][c] * x[c]. One block per row (block 256), k a multiple of 64;
// a block past rows returns at once (the setp.ge.u32 guard).
.visible .entry q8_0_gemv_f32(
	.param .u64 q8_q,
	.param .u64 q8_scales,
	.param .u64 q8_biases,
	.param .u64 q8_x,
	.param .u64 q8_y,
	.param .u32 q8_rows,
	.param .u32 q8_k
)
{
	.reg .pred 	%p<4>;
	.reg .b16 	%rs<4>;
	.reg .b32 	%r<24>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<20>;
	.shared .align 4 .f32 q8_part[32];

	ld.param.u64 	%rd1, [q8_q];
	ld.param.u64 	%rd2, [q8_scales];
	ld.param.u64 	%rd3, [q8_biases];
	ld.param.u64 	%rd4, [q8_x];
	ld.param.u64 	%rd5, [q8_y];
	ld.param.u32 	%r1, [q8_rows];
	ld.param.u32 	%r2, [q8_k];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	mov.u32 	%r3, %ctaid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	Q8_END;
	mov.u32 	%r4, %tid.x;
	mov.u32 	%r5, %ntid.x;
	mul.wide.u32 	%rd6, %r3, %r2;
	add.s64 	%rd7, %rd1, %rd6;
	shr.u32 	%r6, %r2, 6;
	mul.wide.u32 	%rd8, %r3, %r6;
	shl.b64 	%rd8, %rd8, 1;
	add.s64 	%rd9, %rd2, %rd8;
	add.s64 	%rd10, %rd3, %rd8;
	shr.u32 	%r7, %r2, 2;
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r8, %r4;
Q8_LOOP:
	setp.ge.u32 	%p1, %r8, %r7;
	@%p1 bra 	Q8_DONE;
	mul.wide.u32 	%rd11, %r8, 4;
	add.s64 	%rd12, %rd7, %rd11;
	ld.global.u32 	%r9, [%rd12];
	shr.u32 	%r10, %r8, 4;
	mul.wide.u32 	%rd13, %r10, 2;
	add.s64 	%rd14, %rd9, %rd13;
	ld.global.u16 	%rs1, [%rd14];
	add.s64 	%rd15, %rd10, %rd13;
	ld.global.u16 	%rs2, [%rd15];
	cvt.u32.u16 	%r11, %rs1;
	shl.b32 	%r11, %r11, 16;
	mov.b32 	%f2, %r11;
	cvt.u32.u16 	%r12, %rs2;
	shl.b32 	%r12, %r12, 16;
	mov.b32 	%f3, %r12;
	mul.wide.u32 	%rd16, %r8, 16;
	add.s64 	%rd17, %rd4, %rd16;
	ld.global.v4.f32 	{%f4, %f5, %f6, %f7}, [%rd17];
	bfe.u32 	%r13, %r9, 0, 8;
	cvt.rn.f32.u32 	%f8, %r13;
	fma.rn.f32 	%f8, %f2, %f8, %f3;
	fma.rn.f32 	%f1, %f8, %f4, %f1;
	bfe.u32 	%r13, %r9, 8, 8;
	cvt.rn.f32.u32 	%f8, %r13;
	fma.rn.f32 	%f8, %f2, %f8, %f3;
	fma.rn.f32 	%f1, %f8, %f5, %f1;
	bfe.u32 	%r13, %r9, 16, 8;
	cvt.rn.f32.u32 	%f8, %r13;
	fma.rn.f32 	%f8, %f2, %f8, %f3;
	fma.rn.f32 	%f1, %f8, %f6, %f1;
	bfe.u32 	%r13, %r9, 24, 8;
	cvt.rn.f32.u32 	%f8, %r13;
	fma.rn.f32 	%f8, %f2, %f8, %f3;
	fma.rn.f32 	%f1, %f8, %f7, %f1;
	add.u32 	%r8, %r8, %r5;
	bra 	Q8_LOOP;
Q8_DONE:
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
	and.b32 	%r14, %r4, 31;
	shr.u32 	%r15, %r4, 5;
	mov.u32 	%r16, q8_part;
	shl.b32 	%r17, %r15, 2;
	add.u32 	%r17, %r16, %r17;
	setp.eq.u32 	%p2, %r14, 0;
	@%p2 st.shared.f32 	[%r17], %f1;
	bar.sync 	0;
	setp.ne.u32 	%p2, %r15, 0;
	@%p2 bra 	Q8_WAIT;
	add.u32 	%r18, %r5, 31;
	shr.u32 	%r18, %r18, 5;
	setp.lt.u32 	%p3, %r14, %r18;
	shl.b32 	%r19, %r14, 2;
	add.u32 	%r19, %r16, %r19;
	mov.f32 	%f10, 0f00000000;
	@%p3 ld.shared.f32 	%f10, [%r19];
	shfl.sync.bfly.b32 	%f9, %f10, 16, 31, -1;
	add.f32 	%f10, %f10, %f9;
	shfl.sync.bfly.b32 	%f9, %f10, 8, 31, -1;
	add.f32 	%f10, %f10, %f9;
	shfl.sync.bfly.b32 	%f9, %f10, 4, 31, -1;
	add.f32 	%f10, %f10, %f9;
	shfl.sync.bfly.b32 	%f9, %f10, 2, 31, -1;
	add.f32 	%f10, %f10, %f9;
	shfl.sync.bfly.b32 	%f9, %f10, 1, 31, -1;
	add.f32 	%f10, %f10, %f9;
	setp.eq.u32 	%p3, %r14, 0;
	@%p3 st.shared.f32 	[%r16], %f10;
Q8_WAIT:
	bar.sync 	0;
	setp.ne.u32 	%p1, %r4, 0;
	@%p1 bra 	Q8_END;
	ld.shared.f32 	%f11, [%r16];
	mul.wide.u32 	%rd18, %r3, 4;
	add.s64 	%rd19, %rd5, %rd18;
	st.global.f32 	[%rd19], %f11;
Q8_END:
	ret;
}

// nvfp4_e2m1_gemv_f32(packed, scales, x, y, rows, k, global_scale): NVFP4 as Inkling2's
// expert banks store it (the reference model code graph/weights.rs expert_bank, kernels/
// nvfp4_matvec.rs): E2M1 weights, eight per little-endian u32 word with column c at bits
// 4*(c%8); one E4M3 scale byte per 16 columns of a row (0x7f and 0xff are NaN); and one f32
// global (outer) scale. y[r] = global_scale * sum_c e2m1(r, c) * e4m3(r, c/16) * x[c].
// Both decodes shift the code into binary16 and convert exactly (as the Metal header does):
// E2M1 s.ee.m -> half s.0ee.m00000000 times 2^14; E4M3 s.eeee.mmm -> half s.0eeee.mmm0000000
// times 2^8. One block per row (block 256), k a multiple of 16; a block past rows returns.
.visible .entry nvfp4_e2m1_gemv_f32(
	.param .u64 fp4_packed,
	.param .u64 fp4_scales,
	.param .u64 fp4_x,
	.param .u64 fp4_y,
	.param .u32 fp4_rows,
	.param .u32 fp4_k,
	.param .f32 fp4_global_scale
)
{
	.reg .pred 	%p<4>;
	.reg .b16 	%rs<4>;
	.reg .b32 	%r<32>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<20>;
	.shared .align 4 .f32 fp4_part[32];

	ld.param.u64 	%rd1, [fp4_packed];
	ld.param.u64 	%rd2, [fp4_scales];
	ld.param.u64 	%rd3, [fp4_x];
	ld.param.u64 	%rd4, [fp4_y];
	ld.param.u32 	%r1, [fp4_rows];
	ld.param.u32 	%r2, [fp4_k];
	ld.param.f32 	%f20, [fp4_global_scale];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	mov.u32 	%r3, %ctaid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	FP4_END;
	mov.u32 	%r4, %tid.x;
	mov.u32 	%r5, %ntid.x;
	shr.u32 	%r6, %r2, 3;
	mul.wide.u32 	%rd6, %r3, %r6;
	shl.b64 	%rd6, %rd6, 2;
	add.s64 	%rd7, %rd1, %rd6;
	shr.u32 	%r7, %r2, 4;
	mul.wide.u32 	%rd8, %r3, %r7;
	add.s64 	%rd9, %rd2, %rd8;
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r8, %r4;
FP4_LOOP:
	setp.ge.u32 	%p1, %r8, %r6;
	@%p1 bra 	FP4_DONE;
	mul.wide.u32 	%rd10, %r8, 4;
	add.s64 	%rd11, %rd7, %rd10;
	ld.global.u32 	%r9, [%rd11];
	shr.u32 	%r10, %r8, 1;
	cvt.u64.u32 	%rd12, %r10;
	add.s64 	%rd13, %rd9, %rd12;
	ld.global.u8 	%rs1, [%rd13];
	cvt.u32.u16 	%r11, %rs1;
	and.b32 	%r11, %r11, 255;
	and.b32 	%r20, %r11, 127;
	and.b32 	%r21, %r11, 128;
	shl.b32 	%r21, %r21, 8;
	shl.b32 	%r22, %r20, 7;
	or.b32 	%r22, %r22, %r21;
	or.b32 	%r23, %r21, 32256;
	setp.eq.u32 	%p2, %r20, 127;
	selp.b32 	%r22, %r23, %r22, %p2;
	cvt.u16.u32 	%rs3, %r22;
	cvt.f32.f16 	%f2, %rs3;
	mul.f32 	%f2, %f2, 0f43800000;
	mul.wide.u32 	%rd14, %r8, 32;
	add.s64 	%rd15, %rd3, %rd14;
	ld.global.v4.f32 	{%f4, %f5, %f6, %f7}, [%rd15];
	ld.global.v4.f32 	{%f8, %f9, %f10, %f11}, [%rd15+16];
	mov.f32 	%f12, 0f00000000;
	bfe.u32 	%r12, %r9, 0, 4;
	and.b32 	%r13, %r12, 8;
	shl.b32 	%r13, %r13, 12;
	and.b32 	%r14, %r12, 7;
	shl.b32 	%r14, %r14, 9;
	or.b32 	%r13, %r13, %r14;
	cvt.u16.u32 	%rs2, %r13;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f4, %f12;
	bfe.u32 	%r12, %r9, 4, 4;
	and.b32 	%r13, %r12, 8;
	shl.b32 	%r13, %r13, 12;
	and.b32 	%r14, %r12, 7;
	shl.b32 	%r14, %r14, 9;
	or.b32 	%r13, %r13, %r14;
	cvt.u16.u32 	%rs2, %r13;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f5, %f12;
	bfe.u32 	%r12, %r9, 8, 4;
	and.b32 	%r13, %r12, 8;
	shl.b32 	%r13, %r13, 12;
	and.b32 	%r14, %r12, 7;
	shl.b32 	%r14, %r14, 9;
	or.b32 	%r13, %r13, %r14;
	cvt.u16.u32 	%rs2, %r13;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f6, %f12;
	bfe.u32 	%r12, %r9, 12, 4;
	and.b32 	%r13, %r12, 8;
	shl.b32 	%r13, %r13, 12;
	and.b32 	%r14, %r12, 7;
	shl.b32 	%r14, %r14, 9;
	or.b32 	%r13, %r13, %r14;
	cvt.u16.u32 	%rs2, %r13;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f7, %f12;
	bfe.u32 	%r12, %r9, 16, 4;
	and.b32 	%r13, %r12, 8;
	shl.b32 	%r13, %r13, 12;
	and.b32 	%r14, %r12, 7;
	shl.b32 	%r14, %r14, 9;
	or.b32 	%r13, %r13, %r14;
	cvt.u16.u32 	%rs2, %r13;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f8, %f12;
	bfe.u32 	%r12, %r9, 20, 4;
	and.b32 	%r13, %r12, 8;
	shl.b32 	%r13, %r13, 12;
	and.b32 	%r14, %r12, 7;
	shl.b32 	%r14, %r14, 9;
	or.b32 	%r13, %r13, %r14;
	cvt.u16.u32 	%rs2, %r13;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f9, %f12;
	bfe.u32 	%r12, %r9, 24, 4;
	and.b32 	%r13, %r12, 8;
	shl.b32 	%r13, %r13, 12;
	and.b32 	%r14, %r12, 7;
	shl.b32 	%r14, %r14, 9;
	or.b32 	%r13, %r13, %r14;
	cvt.u16.u32 	%rs2, %r13;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f10, %f12;
	bfe.u32 	%r12, %r9, 28, 4;
	and.b32 	%r13, %r12, 8;
	shl.b32 	%r13, %r13, 12;
	and.b32 	%r14, %r12, 7;
	shl.b32 	%r14, %r14, 9;
	or.b32 	%r13, %r13, %r14;
	cvt.u16.u32 	%rs2, %r13;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f11, %f12;
	fma.rn.f32 	%f1, %f12, %f2, %f1;
	add.u32 	%r8, %r8, %r5;
	bra 	FP4_LOOP;
FP4_DONE:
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
	and.b32 	%r24, %r4, 31;
	shr.u32 	%r25, %r4, 5;
	mov.u32 	%r26, fp4_part;
	shl.b32 	%r27, %r25, 2;
	add.u32 	%r27, %r26, %r27;
	setp.eq.u32 	%p2, %r24, 0;
	@%p2 st.shared.f32 	[%r27], %f1;
	bar.sync 	0;
	setp.ne.u32 	%p2, %r25, 0;
	@%p2 bra 	FP4_WAIT;
	add.u32 	%r28, %r5, 31;
	shr.u32 	%r28, %r28, 5;
	setp.lt.u32 	%p3, %r24, %r28;
	shl.b32 	%r29, %r24, 2;
	add.u32 	%r29, %r26, %r29;
	mov.f32 	%f15, 0f00000000;
	@%p3 ld.shared.f32 	%f15, [%r29];
	shfl.sync.bfly.b32 	%f14, %f15, 16, 31, -1;
	add.f32 	%f15, %f15, %f14;
	shfl.sync.bfly.b32 	%f14, %f15, 8, 31, -1;
	add.f32 	%f15, %f15, %f14;
	shfl.sync.bfly.b32 	%f14, %f15, 4, 31, -1;
	add.f32 	%f15, %f15, %f14;
	shfl.sync.bfly.b32 	%f14, %f15, 2, 31, -1;
	add.f32 	%f15, %f15, %f14;
	shfl.sync.bfly.b32 	%f14, %f15, 1, 31, -1;
	add.f32 	%f15, %f15, %f14;
	setp.eq.u32 	%p3, %r24, 0;
	@%p3 st.shared.f32 	[%r26], %f15;
FP4_WAIT:
	bar.sync 	0;
	setp.ne.u32 	%p1, %r4, 0;
	@%p1 bra 	FP4_END;
	ld.shared.f32 	%f16, [%r26];
	mul.f32 	%f16, %f16, %f20;
	mul.wide.u32 	%rd16, %r3, 4;
	add.s64 	%rd17, %rd4, %rd16;
	st.global.f32 	[%rd17], %f16;
FP4_END:
	ret;
}

// short_conv_f32(x, weight, taps, state, out, channels, n_conv, per_head, dynamic): one
// decode step of Inkling2's causal short convolution (the reference model code graph/conv.rs
// conv_taps, Go convTaps, for one token). One thread per channel c. The window is the
// (n_conv - 1) history rows of state (oldest first, row-major [n_conv - 1, channels]) then
// x itself. Fixed taps (dynamic 0) pair weight[t][c] with window[t] (chronological order);
// projected taps (dynamic 1) pair weight[t][c] + taps[c / per_head][t] with window[tail - t]
// (by lag). out = (sum_t window * coef + x) / sqrt(n_conv * (1 + dynamic) + 1); then the
// history shifts by one and x becomes its newest row, in place (each thread owns its column).
.visible .entry short_conv_f32(
	.param .u64 sc_x,
	.param .u64 sc_weight,
	.param .u64 sc_taps,
	.param .u64 sc_state,
	.param .u64 sc_out,
	.param .u32 sc_channels,
	.param .u32 sc_n_conv,
	.param .u32 sc_per_head,
	.param .u32 sc_dynamic
)
{
	.reg .pred 	%p<8>;
	.reg .b32 	%r<24>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<20>;

	ld.param.u64 	%rd1, [sc_x];
	ld.param.u64 	%rd2, [sc_weight];
	ld.param.u64 	%rd3, [sc_taps];
	ld.param.u64 	%rd4, [sc_state];
	ld.param.u64 	%rd5, [sc_out];
	ld.param.u32 	%r1, [sc_channels];
	ld.param.u32 	%r2, [sc_n_conv];
	ld.param.u32 	%r3, [sc_per_head];
	ld.param.u32 	%r4, [sc_dynamic];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	mov.u32 	%r5, %ctaid.x;
	mov.u32 	%r6, %ntid.x;
	mov.u32 	%r7, %tid.x;
	mad.lo.u32 	%r8, %r5, %r6, %r7;
	setp.ge.u32 	%p1, %r8, %r1;
	@%p1 bra 	SC_END;
	setp.ne.u32 	%p2, %r4, 0;
	sub.u32 	%r9, %r2, 1;
	mul.wide.u32 	%rd6, %r8, 4;
	add.s64 	%rd7, %rd1, %rd6;
	ld.global.f32 	%f1, [%rd7];
	div.u32 	%r10, %r8, %r3;
	mul.lo.u32 	%r11, %r10, %r2;
	mul.wide.u32 	%rd8, %r11, 4;
	add.s64 	%rd9, %rd3, %rd8;
	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r12, 0;
SC_TAP:
	setp.ge.u32 	%p3, %r12, %r2;
	@%p3 bra 	SC_TAP_DONE;
	mad.lo.u32 	%r13, %r12, %r1, %r8;
	mul.wide.u32 	%rd10, %r13, 4;
	add.s64 	%rd11, %rd2, %rd10;
	ld.global.f32 	%f3, [%rd11];
	sub.u32 	%r14, %r9, %r12;
	selp.b32 	%r15, %r14, %r12, %p2;
	@!%p2 bra 	SC_COEF_DONE;
	mul.wide.u32 	%rd12, %r12, 4;
	add.s64 	%rd13, %rd9, %rd12;
	ld.global.f32 	%f4, [%rd13];
	add.f32 	%f3, %f3, %f4;
SC_COEF_DONE:
	mov.f32 	%f5, %f1;
	setp.ge.u32 	%p4, %r15, %r9;
	@%p4 bra 	SC_LAG_DONE;
	mad.lo.u32 	%r16, %r15, %r1, %r8;
	mul.wide.u32 	%rd14, %r16, 4;
	add.s64 	%rd15, %rd4, %rd14;
	ld.global.f32 	%f5, [%rd15];
SC_LAG_DONE:
	fma.rn.f32 	%f2, %f5, %f3, %f2;
	add.u32 	%r12, %r12, 1;
	bra 	SC_TAP;
SC_TAP_DONE:
	add.f32 	%f2, %f2, %f1;
	selp.b32 	%r17, 2, 1, %p2;
	mad.lo.u32 	%r18, %r2, %r17, 1;
	cvt.rn.f32.u32 	%f6, %r18;
	sqrt.rn.f32 	%f7, %f6;
	div.rn.f32 	%f8, 0f3F800000, %f7;
	mul.f32 	%f9, %f2, %f8;
	add.s64 	%rd16, %rd5, %rd6;
	st.global.f32 	[%rd16], %f9;
	setp.eq.u32 	%p5, %r9, 0;
	@%p5 bra 	SC_END;
	mov.u32 	%r19, 0;
SC_SHIFT:
	add.u32 	%r20, %r19, 1;
	setp.ge.u32 	%p6, %r20, %r9;
	@%p6 bra 	SC_SHIFT_DONE;
	mad.lo.u32 	%r21, %r20, %r1, %r8;
	mul.wide.u32 	%rd17, %r21, 4;
	add.s64 	%rd17, %rd4, %rd17;
	ld.global.f32 	%f10, [%rd17];
	mad.lo.u32 	%r22, %r19, %r1, %r8;
	mul.wide.u32 	%rd18, %r22, 4;
	add.s64 	%rd18, %rd4, %rd18;
	st.global.f32 	[%rd18], %f10;
	mov.u32 	%r19, %r20;
	bra 	SC_SHIFT;
SC_SHIFT_DONE:
	mad.lo.u32 	%r23, %r19, %r1, %r8;
	mul.wide.u32 	%rd19, %r23, 4;
	add.s64 	%rd19, %rd4, %rd19;
	st.global.f32 	[%rd19], %f1;
SC_END:
	ret;
}

// moe_router_topk_f32(logits, bias, indices, weights, experts, top_k, has_bias, scale):
// Inkling2's router (the reference model code graph/experts.rs route_experts, Go routeExperts)
// for one token. One block of 256 threads (grid 1), thread e owning expert e < experts <= 256.
// selection[e] = sigmoid(logits[e]) (+ bias[e] when has_bias), a NaN selection ranking as
// -inf; rank[e] = #{j : sel[j] > sel[e], or sel[j] == sel[e] and j < e} (descending, ties
// to the lower index); the top_k ranks write indices[rank] = e. Their weights are Inkling2's
// softmax(log sigmoid(logits[chosen])) * scale, that is sigmoid(logit) over the chosen
// sigmoids' sum (summed in rank order, floored at 1e-20) times scale: the bias steers the
// choice only. sigmoid(v) = 1 / (1 + e^(-v)), e^v as ex2(v log2 e).
.visible .entry moe_router_topk_f32(
	.param .u64 mr_logits,
	.param .u64 mr_bias,
	.param .u64 mr_indices,
	.param .u64 mr_weights,
	.param .u32 mr_experts,
	.param .u32 mr_top_k,
	.param .u32 mr_has_bias,
	.param .f32 mr_scale
)
{
	.reg .pred 	%p<12>;
	.reg .b32 	%r<24>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<12>;
	.shared .align 4 .f32 mr_sel[256];
	.shared .align 4 .f32 mr_sig[256];
	.shared .align 4 .f32 mr_sum[1];

	ld.param.u64 	%rd1, [mr_logits];
	ld.param.u64 	%rd2, [mr_bias];
	ld.param.u64 	%rd3, [mr_indices];
	ld.param.u64 	%rd4, [mr_weights];
	ld.param.u32 	%r1, [mr_experts];
	ld.param.u32 	%r2, [mr_top_k];
	ld.param.u32 	%r3, [mr_has_bias];
	ld.param.f32 	%f11, [mr_scale];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	mov.u32 	%r4, %ctaid.x;
	setp.ne.u32 	%p1, %r4, 0;
	@%p1 bra 	MR_END;
	mov.u32 	%r5, %tid.x;
	setp.lt.u32 	%p2, %r5, %r1;
	mov.f32 	%f1, 0fFF800000;
	mov.f32 	%f2, 0f00000000;
	@!%p2 bra 	MR_STORE;
	mul.wide.u32 	%rd5, %r5, 4;
	add.s64 	%rd6, %rd1, %rd5;
	ld.global.f32 	%f3, [%rd6];
	mul.f32 	%f4, %f3, 0fBFB8AA3B;
	ex2.approx.ftz.f32 	%f4, %f4;
	add.f32 	%f4, %f4, 0f3F800000;
	rcp.rn.f32 	%f2, %f4;
	mov.f32 	%f1, %f2;
	setp.ne.u32 	%p3, %r3, 0;
	@!%p3 bra 	MR_NAN;
	add.s64 	%rd7, %rd2, %rd5;
	ld.global.f32 	%f5, [%rd7];
	add.f32 	%f1, %f1, %f5;
MR_NAN:
	setp.nan.f32 	%p4, %f1, %f1;
	selp.f32 	%f1, 0fFF800000, %f1, %p4;
MR_STORE:
	mov.u32 	%r6, mr_sel;
	shl.b32 	%r7, %r5, 2;
	add.u32 	%r8, %r6, %r7;
	st.shared.f32 	[%r8], %f1;
	bar.sync 	0;
	mov.u32 	%r10, %r2;
	@!%p2 bra 	MR_WAIT;
	mov.u32 	%r9, 0;
	mov.u32 	%r10, 0;
MR_RANK:
	setp.ge.u32 	%p5, %r9, %r1;
	@%p5 bra 	MR_RANKED;
	shl.b32 	%r11, %r9, 2;
	add.u32 	%r11, %r6, %r11;
	ld.shared.f32 	%f6, [%r11];
	setp.gt.f32 	%p6, %f6, %f1;
	setp.eq.f32 	%p7, %f6, %f1;
	setp.lt.u32 	%p8, %r9, %r5;
	and.pred 	%p7, %p7, %p8;
	or.pred 	%p6, %p6, %p7;
	selp.u32 	%r12, 1, 0, %p6;
	add.u32 	%r10, %r10, %r12;
	add.u32 	%r9, %r9, 1;
	bra 	MR_RANK;
MR_RANKED:
	setp.ge.u32 	%p9, %r10, %r2;
	@%p9 bra 	MR_WAIT;
	mov.u32 	%r13, mr_sig;
	shl.b32 	%r14, %r10, 2;
	add.u32 	%r14, %r13, %r14;
	st.shared.f32 	[%r14], %f2;
	mul.wide.u32 	%rd8, %r10, 4;
	add.s64 	%rd9, %rd3, %rd8;
	st.global.u32 	[%rd9], %r5;
MR_WAIT:
	bar.sync 	0;
	setp.ne.u32 	%p10, %r5, 0;
	@%p10 bra 	MR_SUMMED;
	mov.u32 	%r13, mr_sig;
	mov.f32 	%f7, 0f00000000;
	mov.u32 	%r15, 0;
MR_SUM:
	setp.ge.u32 	%p5, %r15, %r2;
	@%p5 bra 	MR_SUM_DONE;
	shl.b32 	%r16, %r15, 2;
	add.u32 	%r16, %r13, %r16;
	ld.shared.f32 	%f8, [%r16];
	add.f32 	%f7, %f7, %f8;
	add.u32 	%r15, %r15, 1;
	bra 	MR_SUM;
MR_SUM_DONE:
	max.f32 	%f7, %f7, 0f1E3CE508;
	mov.u32 	%r17, mr_sum;
	st.shared.f32 	[%r17], %f7;
MR_SUMMED:
	bar.sync 	0;
	setp.ge.u32 	%p11, %r10, %r2;
	@%p11 bra 	MR_END;
	mov.u32 	%r17, mr_sum;
	ld.shared.f32 	%f9, [%r17];
	div.rn.f32 	%f10, %f2, %f9;
	mul.f32 	%f10, %f10, %f11;
	mul.wide.u32 	%rd10, %r10, 4;
	add.s64 	%rd11, %rd4, %rd10;
	st.global.f32 	[%rd11], %f10;
MR_END:
	ret;
}

// rel_attn_decode_q8_f32(q, k_q, k_scales, k_biases, v_q, v_scales, v_biases, rel, sink,
// out, heads, group, seq_len, capacity, distances, scale): Inkling2's relative-position
// attention with a per-head sink for one decode token (the reference model code graph/
// attention.rs relative_bias_graph and kernels/relative_attention.rs, Go relativeSDPA), over
// the affine q8_0 affine KV cache (cache/kv/affine.rs: 128-wide rows, two groups of 64, bf16
// scale and bias, k = scale * byte + bias; one byte per element, element d of a row in byte
// d % 4 of word d / 4). One block per query head (block 256: eight warps); its KV head is
// head / group (GQA); head_dim is 128, lane l of each warp holding elements 4l..4l+3.
// The query is the newest position, seq_len - 1, so key j sits at distance seq_len - 1 - j;
// its score is scale * q.k_j + rel[head][distance] (0 past distances), and the sink is one
// more logit, sink[head], with no value. Each warp keeps an online softmax over keys
// warp, warp + 8, ...; the merge takes M = max(sink, m_w), L = e^(sink - M) +
// sum_w l_w e^(m_w - M), out = sum_w acc_w e^(m_w - M) / L. K and V rows live at
// (kv_head * capacity + j). A block past heads returns at once.
.visible .entry rel_attn_decode_q8_f32(
	.param .u64 ra_q,
	.param .u64 ra_k_q,
	.param .u64 ra_k_scales,
	.param .u64 ra_k_biases,
	.param .u64 ra_v_q,
	.param .u64 ra_v_scales,
	.param .u64 ra_v_biases,
	.param .u64 ra_rel,
	.param .u64 ra_sink,
	.param .u64 ra_out,
	.param .u32 ra_heads,
	.param .u32 ra_group,
	.param .u32 ra_seq_len,
	.param .u32 ra_capacity,
	.param .u32 ra_distances,
	.param .f32 ra_scale
)
{
	.reg .pred 	%p<8>;
	.reg .b16 	%rs<8>;
	.reg .b32 	%r<48>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<40>;
	// eight warps times 128 dims of partial sums, one per thread lane
	.shared .align 16 .f32 ra_acc[1024];
	.shared .align 4 .f32 ra_m[8];
	.shared .align 4 .f32 ra_l[8];

	ld.param.u64 	%rd1, [ra_q];
	ld.param.u64 	%rd2, [ra_k_q];
	ld.param.u64 	%rd3, [ra_k_scales];
	ld.param.u64 	%rd4, [ra_k_biases];
	ld.param.u64 	%rd5, [ra_v_q];
	ld.param.u64 	%rd6, [ra_v_scales];
	ld.param.u64 	%rd7, [ra_v_biases];
	ld.param.u64 	%rd8, [ra_rel];
	ld.param.u64 	%rd9, [ra_sink];
	ld.param.u64 	%rd10, [ra_out];
	ld.param.u32 	%r1, [ra_heads];
	ld.param.u32 	%r2, [ra_group];
	ld.param.u32 	%r3, [ra_seq_len];
	ld.param.u32 	%r4, [ra_capacity];
	ld.param.u32 	%r5, [ra_distances];
	ld.param.f32 	%f1, [ra_scale];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;
	cvta.to.global.u64 	%rd7, %rd7;
	cvta.to.global.u64 	%rd8, %rd8;
	cvta.to.global.u64 	%rd9, %rd9;
	cvta.to.global.u64 	%rd10, %rd10;
	mov.u32 	%r6, %ctaid.x;
	setp.ge.u32 	%p1, %r6, %r1;
	@%p1 bra 	RA_END;
	mov.u32 	%r7, %tid.x;
	and.b32 	%r8, %r7, 31;
	shr.u32 	%r9, %r7, 5;
	div.u32 	%r10, %r6, %r2;
	// q (pre-scaled), elements 4 lane .. 4 lane + 3 of row head.
	shl.b32 	%r11, %r6, 5;
	add.u32 	%r11, %r11, %r8;
	mul.wide.u32 	%rd11, %r11, 16;
	add.s64 	%rd12, %rd1, %rd11;
	ld.global.v4.f32 	{%f2, %f3, %f4, %f5}, [%rd12];
	mul.f32 	%f2, %f2, %f1;
	mul.f32 	%f3, %f3, %f1;
	mul.f32 	%f4, %f4, %f1;
	mul.f32 	%f5, %f5, %f1;
	// rel row of this head, the KV head's first row, the scale group of this lane.
	mul.wide.u32 	%rd13, %r6, %r5;
	shl.b64 	%rd13, %rd13, 2;
	add.s64 	%rd14, %rd8, %rd13;
	mul.wide.u32 	%rd15, %r10, %r4;
	shr.u32 	%r12, %r8, 4;
	cvt.u64.u32 	%rd16, %r12;
	cvt.u64.u32 	%rd17, %r8;
	sub.u32 	%r13, %r3, 1;
	mov.f32 	%f10, 0fFF800000;
	mov.f32 	%f11, 0f00000000;
	mov.f32 	%f12, 0f00000000;
	mov.f32 	%f13, 0f00000000;
	mov.f32 	%f14, 0f00000000;
	mov.f32 	%f15, 0f00000000;
	mov.u32 	%r14, %r9;
RA_LOOP:
	setp.ge.u32 	%p2, %r14, %r3;
	@%p2 bra 	RA_DONE;
	cvt.u64.u32 	%rd18, %r14;
	add.s64 	%rd19, %rd15, %rd18;
	// word (row * 32 + lane), scale and bias (row * 2 + group).
	shl.b64 	%rd20, %rd19, 5;
	add.s64 	%rd20, %rd20, %rd17;
	shl.b64 	%rd20, %rd20, 2;
	shl.b64 	%rd21, %rd19, 1;
	add.s64 	%rd21, %rd21, %rd16;
	shl.b64 	%rd21, %rd21, 1;
	add.s64 	%rd22, %rd2, %rd20;
	ld.global.u32 	%r15, [%rd22];
	add.s64 	%rd23, %rd3, %rd21;
	ld.global.u16 	%rs1, [%rd23];
	add.s64 	%rd24, %rd4, %rd21;
	ld.global.u16 	%rs2, [%rd24];
	cvt.u32.u16 	%r16, %rs1;
	shl.b32 	%r16, %r16, 16;
	mov.b32 	%f16, %r16;
	cvt.u32.u16 	%r17, %rs2;
	shl.b32 	%r17, %r17, 16;
	mov.b32 	%f17, %r17;
	bfe.u32 	%r18, %r15, 0, 8;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	mul.f32 	%f20, %f2, %f18;
	bfe.u32 	%r18, %r15, 8, 8;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	fma.rn.f32 	%f20, %f3, %f18, %f20;
	bfe.u32 	%r18, %r15, 16, 8;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	fma.rn.f32 	%f20, %f4, %f18, %f20;
	bfe.u32 	%r18, %r15, 24, 8;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	fma.rn.f32 	%f20, %f5, %f18, %f20;
	shfl.sync.bfly.b32 	%f21, %f20, 16, 31, -1;
	add.f32 	%f20, %f20, %f21;
	shfl.sync.bfly.b32 	%f21, %f20, 8, 31, -1;
	add.f32 	%f20, %f20, %f21;
	shfl.sync.bfly.b32 	%f21, %f20, 4, 31, -1;
	add.f32 	%f20, %f20, %f21;
	shfl.sync.bfly.b32 	%f21, %f20, 2, 31, -1;
	add.f32 	%f20, %f20, %f21;
	shfl.sync.bfly.b32 	%f21, %f20, 1, 31, -1;
	add.f32 	%f20, %f20, %f21;
	// relative bias at distance (seq_len - 1 - j), zero past the table.
	sub.u32 	%r19, %r13, %r14;
	mov.f32 	%f22, 0f00000000;
	setp.ge.u32 	%p3, %r19, %r5;
	@%p3 bra 	RA_BIAS_DONE;
	mul.wide.u32 	%rd25, %r19, 4;
	add.s64 	%rd26, %rd14, %rd25;
	ld.global.f32 	%f22, [%rd26];
RA_BIAS_DONE:
	add.f32 	%f20, %f20, %f22;
	// online softmax: m' = max(m, s), prior = e^(m - m'), p = e^(s - m').
	max.f32 	%f23, %f10, %f20;
	sub.f32 	%f24, %f10, %f23;
	mul.f32 	%f24, %f24, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f24, %f24;
	sub.f32 	%f25, %f20, %f23;
	mul.f32 	%f25, %f25, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f25, %f25;
	mov.f32 	%f10, %f23;
	fma.rn.f32 	%f11, %f11, %f24, %f25;
	add.s64 	%rd27, %rd5, %rd20;
	ld.global.u32 	%r20, [%rd27];
	add.s64 	%rd28, %rd6, %rd21;
	ld.global.u16 	%rs3, [%rd28];
	add.s64 	%rd29, %rd7, %rd21;
	ld.global.u16 	%rs4, [%rd29];
	cvt.u32.u16 	%r21, %rs3;
	shl.b32 	%r21, %r21, 16;
	mov.b32 	%f26, %r21;
	cvt.u32.u16 	%r22, %rs4;
	shl.b32 	%r22, %r22, 16;
	mov.b32 	%f27, %r22;
	bfe.u32 	%r23, %r20, 0, 8;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f12, %f12, %f24, %f28;
	bfe.u32 	%r23, %r20, 8, 8;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f13, %f13, %f24, %f28;
	bfe.u32 	%r23, %r20, 16, 8;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f14, %f14, %f24, %f28;
	bfe.u32 	%r23, %r20, 24, 8;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f15, %f15, %f24, %f28;
	add.u32 	%r14, %r14, 8;
	bra 	RA_LOOP;
RA_DONE:
	// each warp's (m, l) and its 128 partial sums to shared memory.
	mov.u32 	%r24, ra_acc;
	mov.u32 	%r25, ra_m;
	mov.u32 	%r26, ra_l;
	shl.b32 	%r27, %r7, 4;
	add.u32 	%r27, %r24, %r27;
	st.shared.v4.f32 	[%r27], {%f12, %f13, %f14, %f15};
	setp.ne.u32 	%p4, %r8, 0;
	@%p4 bra 	RA_STORED;
	shl.b32 	%r28, %r9, 2;
	add.u32 	%r29, %r25, %r28;
	st.shared.f32 	[%r29], %f10;
	add.u32 	%r30, %r26, %r28;
	st.shared.f32 	[%r30], %f11;
RA_STORED:
	bar.sync 	0;
	setp.ge.u32 	%p5, %r7, 128;
	@%p5 bra 	RA_END;
	mul.wide.u32 	%rd30, %r6, 4;
	add.s64 	%rd31, %rd9, %rd30;
	ld.global.f32 	%f30, [%rd31];
	mov.f32 	%f31, %f30;
	mov.u32 	%r31, 0;
RA_MAX:
	setp.ge.u32 	%p6, %r31, 8;
	@%p6 bra 	RA_MAX_DONE;
	shl.b32 	%r32, %r31, 2;
	add.u32 	%r32, %r25, %r32;
	ld.shared.f32 	%f32, [%r32];
	max.f32 	%f31, %f31, %f32;
	add.u32 	%r31, %r31, 1;
	bra 	RA_MAX;
RA_MAX_DONE:
	sub.f32 	%f33, %f30, %f31;
	mul.f32 	%f33, %f33, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f34, %f33;
	mov.f32 	%f35, 0f00000000;
	mov.u32 	%r31, 0;
RA_MERGE:
	setp.ge.u32 	%p6, %r31, 8;
	@%p6 bra 	RA_MERGE_DONE;
	shl.b32 	%r32, %r31, 2;
	add.u32 	%r33, %r25, %r32;
	ld.shared.f32 	%f36, [%r33];
	add.u32 	%r34, %r26, %r32;
	ld.shared.f32 	%f37, [%r34];
	sub.f32 	%f38, %f36, %f31;
	mul.f32 	%f38, %f38, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f38, %f38;
	fma.rn.f32 	%f34, %f37, %f38, %f34;
	shl.b32 	%r35, %r31, 7;
	add.u32 	%r35, %r35, %r7;
	shl.b32 	%r35, %r35, 2;
	add.u32 	%r35, %r24, %r35;
	ld.shared.f32 	%f39, [%r35];
	fma.rn.f32 	%f35, %f39, %f38, %f35;
	add.u32 	%r31, %r31, 1;
	bra 	RA_MERGE;
RA_MERGE_DONE:
	div.rn.f32 	%f40, %f35, %f34;
	shl.b32 	%r36, %r6, 7;
	add.u32 	%r36, %r36, %r7;
	mul.wide.u32 	%rd32, %r36, 4;
	add.s64 	%rd33, %rd10, %rd32;
	st.global.f32 	[%rd33], %f40;
RA_END:
	ret;
}
";

/// The Phase 3 module's text, NUL-terminated: the GGML `Q8_0` and BF16
/// projections, the KV cache append, the residual add, and the two stages of
/// split-K, sliding-window decode attention.
pub(super) const TEXT_P3: &core::ffi::CStr = cr"//
// Inkling 2 Phase 3 kernels, hand-written PTX (no C++, no nvcc). PTX ISA 7.8 for
// sm_80 and later, JIT-compiled by the driver for the device it runs on. Every launch is
// checked by the typed wrappers in crates/engine/src/inkling2/p3.rs.
//
.version 7.8
.target sm_80
.address_size 64

// ggml_q8_0_gemv_f32(qs, d, x, y, rows, k): y = W x over GGML's Q8_0 (block_q8_0: an f16
// scale d and 32 signed quants per 32 weights, w[r][c] = d[r][c/32] * qs[r][c]), held as
// two planes: qs, one signed byte per weight (row-major), and d, one f16 per 32. One block
// per row (block 256), k a multiple of 32; thread t takes words t, t + 256, ... (four
// quants of one block each), sums q * x over the word and adds d times that sum. A block
// past rows returns at once (the setp.ge.u32 guard).
.visible .entry ggml_q8_0_gemv_f32(
	.param .u64 gq_qs,
	.param .u64 gq_d,
	.param .u64 gq_x,
	.param .u64 gq_y,
	.param .u32 gq_rows,
	.param .u32 gq_k
)
{
	.reg .pred 	%p<4>;
	.reg .b16 	%rs<4>;
	.reg .b32 	%r<24>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<20>;
	.shared .align 4 .f32 gq_part[32];

	ld.param.u64 	%rd1, [gq_qs];
	ld.param.u64 	%rd2, [gq_d];
	ld.param.u64 	%rd3, [gq_x];
	ld.param.u64 	%rd4, [gq_y];
	ld.param.u32 	%r1, [gq_rows];
	ld.param.u32 	%r2, [gq_k];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	mov.u32 	%r3, %ctaid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	GQ_END;
	mov.u32 	%r4, %tid.x;
	mov.u32 	%r5, %ntid.x;
	mul.wide.u32 	%rd5, %r3, %r2;
	add.s64 	%rd6, %rd1, %rd5;
	shr.u32 	%r6, %r2, 5;
	mul.wide.u32 	%rd7, %r3, %r6;
	shl.b64 	%rd7, %rd7, 1;
	add.s64 	%rd8, %rd2, %rd7;
	shr.u32 	%r7, %r2, 2;
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r8, %r4;
GQ_LOOP:
	setp.ge.u32 	%p1, %r8, %r7;
	@%p1 bra 	GQ_DONE;
	mul.wide.u32 	%rd9, %r8, 4;
	add.s64 	%rd10, %rd6, %rd9;
	ld.global.u32 	%r9, [%rd10];
	shr.u32 	%r10, %r8, 3;
	mul.wide.u32 	%rd11, %r10, 2;
	add.s64 	%rd12, %rd8, %rd11;
	ld.global.u16 	%rs1, [%rd12];
	cvt.f32.f16 	%f2, %rs1;
	mul.wide.u32 	%rd13, %r8, 16;
	add.s64 	%rd14, %rd3, %rd13;
	ld.global.v4.f32 	{%f4, %f5, %f6, %f7}, [%rd14];
	bfe.s32 	%r11, %r9, 0, 8;
	cvt.rn.f32.s32 	%f8, %r11;
	mul.f32 	%f9, %f8, %f4;
	bfe.s32 	%r11, %r9, 8, 8;
	cvt.rn.f32.s32 	%f8, %r11;
	fma.rn.f32 	%f9, %f8, %f5, %f9;
	bfe.s32 	%r11, %r9, 16, 8;
	cvt.rn.f32.s32 	%f8, %r11;
	fma.rn.f32 	%f9, %f8, %f6, %f9;
	bfe.s32 	%r11, %r9, 24, 8;
	cvt.rn.f32.s32 	%f8, %r11;
	fma.rn.f32 	%f9, %f8, %f7, %f9;
	fma.rn.f32 	%f1, %f2, %f9, %f1;
	add.u32 	%r8, %r8, %r5;
	bra 	GQ_LOOP;
GQ_DONE:
	shfl.sync.bfly.b32 	%f10, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f10;
	shfl.sync.bfly.b32 	%f10, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f10;
	shfl.sync.bfly.b32 	%f10, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f10;
	shfl.sync.bfly.b32 	%f10, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f10;
	shfl.sync.bfly.b32 	%f10, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f10;
	and.b32 	%r12, %r4, 31;
	shr.u32 	%r13, %r4, 5;
	mov.u32 	%r14, gq_part;
	shl.b32 	%r15, %r13, 2;
	add.u32 	%r15, %r14, %r15;
	setp.eq.u32 	%p2, %r12, 0;
	@%p2 st.shared.f32 	[%r15], %f1;
	bar.sync 	0;
	setp.ne.u32 	%p2, %r13, 0;
	@%p2 bra 	GQ_WAIT;
	add.u32 	%r16, %r5, 31;
	shr.u32 	%r16, %r16, 5;
	setp.lt.u32 	%p3, %r12, %r16;
	shl.b32 	%r17, %r12, 2;
	add.u32 	%r17, %r14, %r17;
	mov.f32 	%f11, 0f00000000;
	@%p3 ld.shared.f32 	%f11, [%r17];
	shfl.sync.bfly.b32 	%f10, %f11, 16, 31, -1;
	add.f32 	%f11, %f11, %f10;
	shfl.sync.bfly.b32 	%f10, %f11, 8, 31, -1;
	add.f32 	%f11, %f11, %f10;
	shfl.sync.bfly.b32 	%f10, %f11, 4, 31, -1;
	add.f32 	%f11, %f11, %f10;
	shfl.sync.bfly.b32 	%f10, %f11, 2, 31, -1;
	add.f32 	%f11, %f11, %f10;
	shfl.sync.bfly.b32 	%f10, %f11, 1, 31, -1;
	add.f32 	%f11, %f11, %f10;
	setp.eq.u32 	%p3, %r12, 0;
	@%p3 st.shared.f32 	[%r14], %f11;
GQ_WAIT:
	bar.sync 	0;
	setp.ne.u32 	%p1, %r4, 0;
	@%p1 bra 	GQ_END;
	ld.shared.f32 	%f12, [%r14];
	mul.wide.u32 	%rd15, %r3, 4;
	add.s64 	%rd16, %rd4, %rd15;
	st.global.f32 	[%rd16], %f12;
GQ_END:
	ret;
}

// bf16_gemv_f32(w, x, y, rows, k): y = W x over a bfloat16 matrix (row-major, one u16 per
// weight; Inkling2's attn_rel, attn_sink_proj and token_embd). One block per row (block
// 256), k a multiple of 8: thread t takes eight weights at a time (one 16-byte load, two
// bf16 per word, the even column in the low half), each widened exactly (bits << 16). A
// block past rows returns at once.
.visible .entry bf16_gemv_f32(
	.param .u64 bf_w,
	.param .u64 bf_x,
	.param .u64 bf_y,
	.param .u32 bf_rows,
	.param .u32 bf_k
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<32>;
	.reg .f32 	%f<32>;
	.reg .b64 	%rd<16>;
	.shared .align 4 .f32 bf_part[32];

	ld.param.u64 	%rd1, [bf_w];
	ld.param.u64 	%rd2, [bf_x];
	ld.param.u64 	%rd3, [bf_y];
	ld.param.u32 	%r1, [bf_rows];
	ld.param.u32 	%r2, [bf_k];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	mov.u32 	%r3, %ctaid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	BF_END;
	mov.u32 	%r4, %tid.x;
	mov.u32 	%r5, %ntid.x;
	mul.wide.u32 	%rd4, %r3, %r2;
	shl.b64 	%rd4, %rd4, 1;
	add.s64 	%rd5, %rd1, %rd4;
	shr.u32 	%r6, %r2, 3;
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r7, %r4;
BF_LOOP:
	setp.ge.u32 	%p1, %r7, %r6;
	@%p1 bra 	BF_DONE;
	mul.wide.u32 	%rd6, %r7, 16;
	add.s64 	%rd7, %rd5, %rd6;
	ld.global.v4.u32 	{%r8, %r9, %r10, %r11}, [%rd7];
	mul.wide.u32 	%rd8, %r7, 32;
	add.s64 	%rd9, %rd2, %rd8;
	ld.global.v4.f32 	{%f2, %f3, %f4, %f5}, [%rd9];
	ld.global.v4.f32 	{%f6, %f7, %f8, %f9}, [%rd9+16];
	shl.b32 	%r12, %r8, 16;
	mov.b32 	%f10, %r12;
	fma.rn.f32 	%f1, %f10, %f2, %f1;
	and.b32 	%r12, %r8, -65536;
	mov.b32 	%f10, %r12;
	fma.rn.f32 	%f1, %f10, %f3, %f1;
	shl.b32 	%r12, %r9, 16;
	mov.b32 	%f10, %r12;
	fma.rn.f32 	%f1, %f10, %f4, %f1;
	and.b32 	%r12, %r9, -65536;
	mov.b32 	%f10, %r12;
	fma.rn.f32 	%f1, %f10, %f5, %f1;
	shl.b32 	%r12, %r10, 16;
	mov.b32 	%f10, %r12;
	fma.rn.f32 	%f1, %f10, %f6, %f1;
	and.b32 	%r12, %r10, -65536;
	mov.b32 	%f10, %r12;
	fma.rn.f32 	%f1, %f10, %f7, %f1;
	shl.b32 	%r12, %r11, 16;
	mov.b32 	%f10, %r12;
	fma.rn.f32 	%f1, %f10, %f8, %f1;
	and.b32 	%r12, %r11, -65536;
	mov.b32 	%f10, %r12;
	fma.rn.f32 	%f1, %f10, %f9, %f1;
	add.u32 	%r7, %r7, %r5;
	bra 	BF_LOOP;
BF_DONE:
	shfl.sync.bfly.b32 	%f11, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f11;
	shfl.sync.bfly.b32 	%f11, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f11;
	shfl.sync.bfly.b32 	%f11, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f11;
	shfl.sync.bfly.b32 	%f11, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f11;
	shfl.sync.bfly.b32 	%f11, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f11;
	and.b32 	%r13, %r4, 31;
	shr.u32 	%r14, %r4, 5;
	mov.u32 	%r15, bf_part;
	shl.b32 	%r16, %r14, 2;
	add.u32 	%r16, %r15, %r16;
	setp.eq.u32 	%p2, %r13, 0;
	@%p2 st.shared.f32 	[%r16], %f1;
	bar.sync 	0;
	setp.ne.u32 	%p2, %r14, 0;
	@%p2 bra 	BF_WAIT;
	add.u32 	%r17, %r5, 31;
	shr.u32 	%r17, %r17, 5;
	setp.lt.u32 	%p3, %r13, %r17;
	shl.b32 	%r18, %r13, 2;
	add.u32 	%r18, %r15, %r18;
	mov.f32 	%f12, 0f00000000;
	@%p3 ld.shared.f32 	%f12, [%r18];
	shfl.sync.bfly.b32 	%f11, %f12, 16, 31, -1;
	add.f32 	%f12, %f12, %f11;
	shfl.sync.bfly.b32 	%f11, %f12, 8, 31, -1;
	add.f32 	%f12, %f12, %f11;
	shfl.sync.bfly.b32 	%f11, %f12, 4, 31, -1;
	add.f32 	%f12, %f12, %f11;
	shfl.sync.bfly.b32 	%f11, %f12, 2, 31, -1;
	add.f32 	%f12, %f12, %f11;
	shfl.sync.bfly.b32 	%f11, %f12, 1, 31, -1;
	add.f32 	%f12, %f12, %f11;
	setp.eq.u32 	%p3, %r13, 0;
	@%p3 st.shared.f32 	[%r15], %f12;
BF_WAIT:
	bar.sync 	0;
	setp.ne.u32 	%p1, %r4, 0;
	@%p1 bra 	BF_END;
	ld.shared.f32 	%f13, [%r15];
	mul.wide.u32 	%rd10, %r3, 4;
	add.s64 	%rd11, %rd3, %rd10;
	st.global.f32 	[%rd11], %f13;
BF_END:
	ret;
}

// residual_add_f32(a, b, out, n, alpha): out[i] = a[i] + alpha * b[i] (one rounding, an
// fma), the residual stream's add and the weighted accumulation of an expert's output. One
// thread per element; out may be a or b (each thread reads its element before it writes).
.visible .entry residual_add_f32(
	.param .u64 rs_a,
	.param .u64 rs_b,
	.param .u64 rs_out,
	.param .u32 rs_n,
	.param .f32 rs_alpha
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<8>;
	.reg .f32 	%f<8>;
	.reg .b64 	%rd<8>;

	ld.param.u64 	%rd1, [rs_a];
	ld.param.u64 	%rd2, [rs_b];
	ld.param.u64 	%rd3, [rs_out];
	ld.param.u32 	%r1, [rs_n];
	ld.param.f32 	%f1, [rs_alpha];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	mov.u32 	%r2, %ctaid.x;
	mov.u32 	%r3, %ntid.x;
	mov.u32 	%r4, %tid.x;
	mad.lo.u32 	%r5, %r2, %r3, %r4;
	setp.ge.u32 	%p1, %r5, %r1;
	@%p1 bra 	RS_END;
	mul.wide.u32 	%rd4, %r5, 4;
	add.s64 	%rd5, %rd1, %rd4;
	ld.global.f32 	%f2, [%rd5];
	add.s64 	%rd6, %rd2, %rd4;
	ld.global.f32 	%f3, [%rd6];
	fma.rn.f32 	%f4, %f1, %f3, %f2;
	add.s64 	%rd7, %rd3, %rd4;
	st.global.f32 	[%rd7], %f4;
RS_END:
	ret;
}

// kv_append_q8_f32(k_new, v_new, k_q, k_scales, k_biases, v_q, v_scales, v_biases, kv_heads,
// capacity, pos): one decode token's K and V rows ([kv_heads, 128] each) quantized into
// the affine q8_0 affine KV cache (cache/kv/affine.rs: two groups of 64 per 128-wide row, bf16
// scale and bias, q = one byte per element) at row kv_head * capacity + pos % capacity (a
// ring once pos passes the capacity). Grid (kv_heads, 2): y 0 is K, 1 is V; block 128,
// thread t element t, group t / 64 (two warps). The quantizer is Q8HostMatrix::quantize's,
// bit for bit: lo = min, hi = max over the group (a NaN element counts as neither),
// bias = bf16(lo), scale = bf16(max((hi - lo) / 255, 2^-126)), both rounded to nearest even
// (NaN to 0x7fc0); q = round half away from zero of (w - bias) / scale, clamped to 0..255,
// NaN to 0. A block past kv_heads, or a y past 1, returns at once.
.visible .entry kv_append_q8_f32(
	.param .u64 kv_k_new,
	.param .u64 kv_v_new,
	.param .u64 kv_k_q,
	.param .u64 kv_k_scales,
	.param .u64 kv_k_biases,
	.param .u64 kv_v_q,
	.param .u64 kv_v_scales,
	.param .u64 kv_v_biases,
	.param .u32 kv_heads,
	.param .u32 kv_capacity,
	.param .u32 kv_pos
)
{
	.reg .pred 	%p<8>;
	.reg .b16 	%rs<4>;
	.reg .b32 	%r<40>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<24>;
	.shared .align 4 .f32 kv_lo[4];
	.shared .align 4 .f32 kv_hi[4];

	ld.param.u64 	%rd1, [kv_k_new];
	ld.param.u64 	%rd2, [kv_v_new];
	ld.param.u64 	%rd3, [kv_k_q];
	ld.param.u64 	%rd4, [kv_k_scales];
	ld.param.u64 	%rd5, [kv_k_biases];
	ld.param.u64 	%rd6, [kv_v_q];
	ld.param.u64 	%rd7, [kv_v_scales];
	ld.param.u64 	%rd8, [kv_v_biases];
	ld.param.u32 	%r1, [kv_heads];
	ld.param.u32 	%r2, [kv_capacity];
	ld.param.u32 	%r3, [kv_pos];
	mov.u32 	%r4, %ctaid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	KV_END;
	mov.u32 	%r5, %ctaid.y;
	setp.gt.u32 	%p1, %r5, 1;
	@%p1 bra 	KV_END;
	setp.ne.u32 	%p2, %r5, 0;
	selp.b64 	%rd9, %rd2, %rd1, %p2;
	selp.b64 	%rd10, %rd6, %rd3, %p2;
	selp.b64 	%rd11, %rd7, %rd4, %p2;
	selp.b64 	%rd12, %rd8, %rd5, %p2;
	cvta.to.global.u64 	%rd9, %rd9;
	cvta.to.global.u64 	%rd10, %rd10;
	cvta.to.global.u64 	%rd11, %rd11;
	cvta.to.global.u64 	%rd12, %rd12;
	mov.u32 	%r6, %tid.x;
	and.b32 	%r7, %r6, 31;
	shr.u32 	%r8, %r6, 5;
	shr.u32 	%r9, %r6, 6;
	// the new element: k_new / v_new [head * 128 + t].
	shl.b32 	%r10, %r4, 7;
	add.u32 	%r10, %r10, %r6;
	mul.wide.u32 	%rd13, %r10, 4;
	add.s64 	%rd14, %rd9, %rd13;
	ld.global.f32 	%f1, [%rd14];
	// min and max of the group, a NaN counting as neither.
	min.f32 	%f2, %f1, 0f7F800000;
	max.f32 	%f3, %f1, 0fFF800000;
	shfl.sync.bfly.b32 	%f4, %f2, 16, 31, -1;
	min.f32 	%f2, %f2, %f4;
	shfl.sync.bfly.b32 	%f4, %f3, 16, 31, -1;
	max.f32 	%f3, %f3, %f4;
	shfl.sync.bfly.b32 	%f4, %f2, 8, 31, -1;
	min.f32 	%f2, %f2, %f4;
	shfl.sync.bfly.b32 	%f4, %f3, 8, 31, -1;
	max.f32 	%f3, %f3, %f4;
	shfl.sync.bfly.b32 	%f4, %f2, 4, 31, -1;
	min.f32 	%f2, %f2, %f4;
	shfl.sync.bfly.b32 	%f4, %f3, 4, 31, -1;
	max.f32 	%f3, %f3, %f4;
	shfl.sync.bfly.b32 	%f4, %f2, 2, 31, -1;
	min.f32 	%f2, %f2, %f4;
	shfl.sync.bfly.b32 	%f4, %f3, 2, 31, -1;
	max.f32 	%f3, %f3, %f4;
	shfl.sync.bfly.b32 	%f4, %f2, 1, 31, -1;
	min.f32 	%f2, %f2, %f4;
	shfl.sync.bfly.b32 	%f4, %f3, 1, 31, -1;
	max.f32 	%f3, %f3, %f4;
	mov.u32 	%r11, kv_lo;
	mov.u32 	%r12, kv_hi;
	shl.b32 	%r13, %r8, 2;
	add.u32 	%r14, %r11, %r13;
	add.u32 	%r15, %r12, %r13;
	setp.eq.u32 	%p3, %r7, 0;
	@%p3 st.shared.f32 	[%r14], %f2;
	@%p3 st.shared.f32 	[%r15], %f3;
	bar.sync 	0;
	// the group's two warps: 2g and 2g + 1.
	shl.b32 	%r16, %r9, 3;
	add.u32 	%r17, %r11, %r16;
	add.u32 	%r18, %r12, %r16;
	ld.shared.f32 	%f5, [%r17];
	ld.shared.f32 	%f6, [%r17+4];
	min.f32 	%f5, %f5, %f6;
	ld.shared.f32 	%f7, [%r18];
	ld.shared.f32 	%f8, [%r18+4];
	max.f32 	%f7, %f7, %f8;
	// scale = bf16(max((hi - lo) / 255, 2^-126)), bias = bf16(lo).
	sub.f32 	%f9, %f7, %f5;
	div.rn.f32 	%f9, %f9, 0f437F0000;
	max.f32 	%f9, %f9, 0f00800000;
	mov.b32 	%r19, %f9;
	shr.u32 	%r20, %r19, 16;
	and.b32 	%r20, %r20, 1;
	add.u32 	%r20, %r20, 32767;
	add.u32 	%r20, %r19, %r20;
	shr.u32 	%r20, %r20, 16;
	setp.nan.f32 	%p4, %f9, %f9;
	selp.b32 	%r20, 32704, %r20, %p4;
	mov.b32 	%r21, %f5;
	shr.u32 	%r22, %r21, 16;
	and.b32 	%r22, %r22, 1;
	add.u32 	%r22, %r22, 32767;
	add.u32 	%r22, %r21, %r22;
	shr.u32 	%r22, %r22, 16;
	setp.nan.f32 	%p4, %f5, %f5;
	selp.b32 	%r22, 32704, %r22, %p4;
	shl.b32 	%r23, %r20, 16;
	mov.b32 	%f10, %r23;
	shl.b32 	%r24, %r22, 16;
	mov.b32 	%f11, %r24;
	// q = round half away of (w - bias) / scale, clamped to 0..255; NaN and v <= 0 to 0.
	sub.f32 	%f12, %f1, %f11;
	div.rn.f32 	%f12, %f12, %f10;
	cvt.rzi.f32.f32 	%f13, %f12;
	sub.f32 	%f14, %f12, %f13;
	setp.ge.f32 	%p5, %f14, 0f3F000000;
	add.f32 	%f15, %f13, 0f3F800000;
	selp.f32 	%f13, %f15, %f13, %p5;
	min.f32 	%f13, %f13, 0f437F0000;
	setp.gt.f32 	%p6, %f12, 0f00000000;
	selp.f32 	%f13, %f13, 0f00000000, %p6;
	cvt.rzi.u32.f32 	%r25, %f13;
	// row = head * capacity + pos % capacity: q at row * 128 + t, scale and bias at
	// row * 2 + group.
	rem.u32 	%r26, %r3, %r2;
	mul.wide.u32 	%rd15, %r4, %r2;
	cvt.u64.u32 	%rd16, %r26;
	add.s64 	%rd15, %rd15, %rd16;
	shl.b64 	%rd17, %rd15, 7;
	cvt.u64.u32 	%rd18, %r6;
	add.s64 	%rd17, %rd17, %rd18;
	add.s64 	%rd19, %rd10, %rd17;
	cvt.u16.u32 	%rs1, %r25;
	st.global.u8 	[%rd19], %rs1;
	and.b32 	%r27, %r6, 63;
	setp.ne.u32 	%p7, %r27, 0;
	@%p7 bra 	KV_END;
	shl.b64 	%rd20, %rd15, 1;
	cvt.u64.u32 	%rd21, %r9;
	add.s64 	%rd20, %rd20, %rd21;
	shl.b64 	%rd20, %rd20, 1;
	add.s64 	%rd22, %rd11, %rd20;
	cvt.u16.u32 	%rs2, %r20;
	st.global.u16 	[%rd22], %rs2;
	add.s64 	%rd23, %rd12, %rd20;
	cvt.u16.u32 	%rs3, %r22;
	st.global.u16 	[%rd23], %rs3;
KV_END:
	ret;
}

// rel_attn_decode_q8_splitk_f32(q, k_q, k_scales, k_biases, v_q, v_scales, v_biases, rel,
// part_m, part_l, part_acc, heads, group, seq_len, capacity, distances, window, splits,
// scale): stage one of split-K decode attention (rel_attn_decode_q8_f32's math, the sink
// left to stage two). The query is position seq_len - 1; it attends positions start ..
// seq_len - 1, start = 0 for a global layer (window 0) and max(0, seq_len - window) for a
// sliding-window one; position p is cache row kv_head * capacity + p % capacity (a ring).
// Those n = seq_len - start positions are cut into splits pieces of ceil(n / splits); grid
// (heads, splits), block 256: block (h, s) runs the eight-warp online softmax over its
// piece (keys piece_start + warp, + 8, ...; score scale * q.k + rel[h][seq_len - 1 - p],
// 0 past distances) and merges its warps without the sink into one partial: m (its max,
// -inf for an empty piece), l = sum e^(score - m) and acc[128] = sum e^(score - m) v, at
// part_m / part_l [h * splits + s] and part_acc [(h * splits + s) * 128 + d]. A block past
// heads or splits returns at once.
.visible .entry rel_attn_decode_q8_splitk_f32(
	.param .u64 sk_q,
	.param .u64 sk_k_q,
	.param .u64 sk_k_scales,
	.param .u64 sk_k_biases,
	.param .u64 sk_v_q,
	.param .u64 sk_v_scales,
	.param .u64 sk_v_biases,
	.param .u64 sk_rel,
	.param .u64 sk_part_m,
	.param .u64 sk_part_l,
	.param .u64 sk_part_acc,
	.param .u32 sk_heads,
	.param .u32 sk_group,
	.param .u32 sk_seq_len,
	.param .u32 sk_capacity,
	.param .u32 sk_distances,
	.param .u32 sk_window,
	.param .u32 sk_splits,
	.param .f32 sk_scale
)
{
	.reg .pred 	%p<12>;
	.reg .b16 	%rs<8>;
	.reg .b32 	%r<64>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<48>;
	// eight warps times 128 dims of partial sums, one per thread lane
	.shared .align 16 .f32 sk_acc[1024];
	.shared .align 4 .f32 sk_m[8];
	.shared .align 4 .f32 sk_l[8];

	ld.param.u64 	%rd1, [sk_q];
	ld.param.u64 	%rd2, [sk_k_q];
	ld.param.u64 	%rd3, [sk_k_scales];
	ld.param.u64 	%rd4, [sk_k_biases];
	ld.param.u64 	%rd5, [sk_v_q];
	ld.param.u64 	%rd6, [sk_v_scales];
	ld.param.u64 	%rd7, [sk_v_biases];
	ld.param.u64 	%rd8, [sk_rel];
	ld.param.u64 	%rd9, [sk_part_m];
	ld.param.u64 	%rd10, [sk_part_l];
	ld.param.u64 	%rd11, [sk_part_acc];
	ld.param.u32 	%r1, [sk_heads];
	ld.param.u32 	%r2, [sk_group];
	ld.param.u32 	%r3, [sk_seq_len];
	ld.param.u32 	%r4, [sk_capacity];
	ld.param.u32 	%r5, [sk_distances];
	ld.param.u32 	%r40, [sk_window];
	ld.param.u32 	%r41, [sk_splits];
	ld.param.f32 	%f1, [sk_scale];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;
	cvta.to.global.u64 	%rd7, %rd7;
	cvta.to.global.u64 	%rd8, %rd8;
	cvta.to.global.u64 	%rd9, %rd9;
	cvta.to.global.u64 	%rd10, %rd10;
	cvta.to.global.u64 	%rd11, %rd11;
	mov.u32 	%r6, %ctaid.x;
	setp.ge.u32 	%p1, %r6, %r1;
	@%p1 bra 	SK_END;
	mov.u32 	%r42, %ctaid.y;
	setp.ge.u32 	%p1, %r42, %r41;
	@%p1 bra 	SK_END;
	mov.u32 	%r7, %tid.x;
	and.b32 	%r8, %r7, 31;
	shr.u32 	%r9, %r7, 5;
	div.u32 	%r10, %r6, %r2;
	// the attended range: start = window == 0 or seq_len <= window ? 0 : seq_len - window.
	sub.u32 	%r43, %r3, %r40;
	setp.eq.u32 	%p7, %r40, 0;
	setp.le.u32 	%p8, %r3, %r40;
	or.pred 	%p7, %p7, %p8;
	selp.b32 	%r43, 0, %r43, %p7;
	// this split's piece: lo = start + split * chunk, hi = min(lo + chunk, seq_len).
	sub.u32 	%r44, %r3, %r43;
	add.u32 	%r45, %r44, %r41;
	sub.u32 	%r45, %r45, 1;
	div.u32 	%r45, %r45, %r41;
	mad.lo.u32 	%r46, %r42, %r45, %r43;
	add.u32 	%r47, %r46, %r45;
	min.u32 	%r47, %r47, %r3;
	// q (pre-scaled), elements 4 lane .. 4 lane + 3 of row head.
	shl.b32 	%r11, %r6, 5;
	add.u32 	%r11, %r11, %r8;
	mul.wide.u32 	%rd12, %r11, 16;
	add.s64 	%rd13, %rd1, %rd12;
	ld.global.v4.f32 	{%f2, %f3, %f4, %f5}, [%rd13];
	mul.f32 	%f2, %f2, %f1;
	mul.f32 	%f3, %f3, %f1;
	mul.f32 	%f4, %f4, %f1;
	mul.f32 	%f5, %f5, %f1;
	// rel row of this head, the KV head's first row, the scale group of this lane.
	mul.wide.u32 	%rd14, %r6, %r5;
	shl.b64 	%rd14, %rd14, 2;
	add.s64 	%rd15, %rd8, %rd14;
	mul.wide.u32 	%rd16, %r10, %r4;
	shr.u32 	%r12, %r8, 4;
	cvt.u64.u32 	%rd17, %r12;
	cvt.u64.u32 	%rd18, %r8;
	sub.u32 	%r13, %r3, 1;
	mov.f32 	%f10, 0fFF800000;
	mov.f32 	%f11, 0f00000000;
	mov.f32 	%f12, 0f00000000;
	mov.f32 	%f13, 0f00000000;
	mov.f32 	%f14, 0f00000000;
	mov.f32 	%f15, 0f00000000;
	add.u32 	%r14, %r46, %r9;
SK_LOOP:
	setp.ge.u32 	%p2, %r14, %r47;
	@%p2 bra 	SK_DONE;
	// cache row of position p: kv_head * capacity + p % capacity.
	rem.u32 	%r48, %r14, %r4;
	cvt.u64.u32 	%rd19, %r48;
	add.s64 	%rd20, %rd16, %rd19;
	// word (row * 32 + lane), scale and bias (row * 2 + group).
	shl.b64 	%rd21, %rd20, 5;
	add.s64 	%rd21, %rd21, %rd18;
	shl.b64 	%rd21, %rd21, 2;
	shl.b64 	%rd22, %rd20, 1;
	add.s64 	%rd22, %rd22, %rd17;
	shl.b64 	%rd22, %rd22, 1;
	add.s64 	%rd23, %rd2, %rd21;
	ld.global.u32 	%r15, [%rd23];
	add.s64 	%rd24, %rd3, %rd22;
	ld.global.u16 	%rs1, [%rd24];
	add.s64 	%rd25, %rd4, %rd22;
	ld.global.u16 	%rs2, [%rd25];
	cvt.u32.u16 	%r16, %rs1;
	shl.b32 	%r16, %r16, 16;
	mov.b32 	%f16, %r16;
	cvt.u32.u16 	%r17, %rs2;
	shl.b32 	%r17, %r17, 16;
	mov.b32 	%f17, %r17;
	bfe.u32 	%r18, %r15, 0, 8;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	mul.f32 	%f20, %f2, %f18;
	bfe.u32 	%r18, %r15, 8, 8;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	fma.rn.f32 	%f20, %f3, %f18, %f20;
	bfe.u32 	%r18, %r15, 16, 8;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	fma.rn.f32 	%f20, %f4, %f18, %f20;
	bfe.u32 	%r18, %r15, 24, 8;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	fma.rn.f32 	%f20, %f5, %f18, %f20;
	shfl.sync.bfly.b32 	%f21, %f20, 16, 31, -1;
	add.f32 	%f20, %f20, %f21;
	shfl.sync.bfly.b32 	%f21, %f20, 8, 31, -1;
	add.f32 	%f20, %f20, %f21;
	shfl.sync.bfly.b32 	%f21, %f20, 4, 31, -1;
	add.f32 	%f20, %f20, %f21;
	shfl.sync.bfly.b32 	%f21, %f20, 2, 31, -1;
	add.f32 	%f20, %f20, %f21;
	shfl.sync.bfly.b32 	%f21, %f20, 1, 31, -1;
	add.f32 	%f20, %f20, %f21;
	// relative bias at distance (seq_len - 1 - p), zero past the table.
	sub.u32 	%r19, %r13, %r14;
	mov.f32 	%f22, 0f00000000;
	setp.ge.u32 	%p3, %r19, %r5;
	@%p3 bra 	SK_BIAS_DONE;
	mul.wide.u32 	%rd26, %r19, 4;
	add.s64 	%rd27, %rd15, %rd26;
	ld.global.f32 	%f22, [%rd27];
SK_BIAS_DONE:
	add.f32 	%f20, %f20, %f22;
	// online softmax: m' = max(m, s), prior = e^(m - m'), p = e^(s - m').
	max.f32 	%f23, %f10, %f20;
	sub.f32 	%f24, %f10, %f23;
	mul.f32 	%f24, %f24, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f24, %f24;
	sub.f32 	%f25, %f20, %f23;
	mul.f32 	%f25, %f25, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f25, %f25;
	mov.f32 	%f10, %f23;
	fma.rn.f32 	%f11, %f11, %f24, %f25;
	add.s64 	%rd28, %rd5, %rd21;
	ld.global.u32 	%r20, [%rd28];
	add.s64 	%rd29, %rd6, %rd22;
	ld.global.u16 	%rs3, [%rd29];
	add.s64 	%rd30, %rd7, %rd22;
	ld.global.u16 	%rs4, [%rd30];
	cvt.u32.u16 	%r21, %rs3;
	shl.b32 	%r21, %r21, 16;
	mov.b32 	%f26, %r21;
	cvt.u32.u16 	%r22, %rs4;
	shl.b32 	%r22, %r22, 16;
	mov.b32 	%f27, %r22;
	bfe.u32 	%r23, %r20, 0, 8;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f12, %f12, %f24, %f28;
	bfe.u32 	%r23, %r20, 8, 8;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f13, %f13, %f24, %f28;
	bfe.u32 	%r23, %r20, 16, 8;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f14, %f14, %f24, %f28;
	bfe.u32 	%r23, %r20, 24, 8;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f15, %f15, %f24, %f28;
	add.u32 	%r14, %r14, 8;
	bra 	SK_LOOP;
SK_DONE:
	// each warp's (m, l) and its 128 partial sums to shared memory.
	mov.u32 	%r24, sk_acc;
	mov.u32 	%r25, sk_m;
	mov.u32 	%r26, sk_l;
	shl.b32 	%r27, %r7, 4;
	add.u32 	%r27, %r24, %r27;
	st.shared.v4.f32 	[%r27], {%f12, %f13, %f14, %f15};
	setp.ne.u32 	%p4, %r8, 0;
	@%p4 bra 	SK_STORED;
	shl.b32 	%r28, %r9, 2;
	add.u32 	%r29, %r25, %r28;
	st.shared.f32 	[%r29], %f10;
	add.u32 	%r30, %r26, %r28;
	st.shared.f32 	[%r30], %f11;
SK_STORED:
	bar.sync 	0;
	setp.ge.u32 	%p5, %r7, 128;
	@%p5 bra 	SK_END;
	// M = max over the warps; an empty piece keeps -inf and exponentiates against 0.
	mov.f32 	%f31, 0fFF800000;
	mov.u32 	%r31, 0;
SK_MAX:
	setp.ge.u32 	%p6, %r31, 8;
	@%p6 bra 	SK_MAX_DONE;
	shl.b32 	%r32, %r31, 2;
	add.u32 	%r32, %r25, %r32;
	ld.shared.f32 	%f32, [%r32];
	max.f32 	%f31, %f31, %f32;
	add.u32 	%r31, %r31, 1;
	bra 	SK_MAX;
SK_MAX_DONE:
	setp.eq.f32 	%p9, %f31, 0fFF800000;
	selp.f32 	%f33, 0f00000000, %f31, %p9;
	mov.f32 	%f34, 0f00000000;
	mov.f32 	%f35, 0f00000000;
	mov.u32 	%r31, 0;
SK_MERGE:
	setp.ge.u32 	%p6, %r31, 8;
	@%p6 bra 	SK_MERGE_DONE;
	shl.b32 	%r32, %r31, 2;
	add.u32 	%r33, %r25, %r32;
	ld.shared.f32 	%f36, [%r33];
	add.u32 	%r34, %r26, %r32;
	ld.shared.f32 	%f37, [%r34];
	sub.f32 	%f38, %f36, %f33;
	mul.f32 	%f38, %f38, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f38, %f38;
	fma.rn.f32 	%f34, %f37, %f38, %f34;
	shl.b32 	%r35, %r31, 7;
	add.u32 	%r35, %r35, %r7;
	shl.b32 	%r35, %r35, 2;
	add.u32 	%r35, %r24, %r35;
	ld.shared.f32 	%f39, [%r35];
	fma.rn.f32 	%f35, %f39, %f38, %f35;
	add.u32 	%r31, %r31, 1;
	bra 	SK_MERGE;
SK_MERGE_DONE:
	// the partial of (head, split): acc at ((head * splits + split) * 128 + t).
	mad.lo.u32 	%r36, %r6, %r41, %r42;
	shl.b32 	%r37, %r36, 7;
	add.u32 	%r37, %r37, %r7;
	mul.wide.u32 	%rd31, %r37, 4;
	add.s64 	%rd32, %rd11, %rd31;
	st.global.f32 	[%rd32], %f35;
	setp.ne.u32 	%p10, %r7, 0;
	@%p10 bra 	SK_END;
	mul.wide.u32 	%rd33, %r36, 4;
	add.s64 	%rd34, %rd9, %rd33;
	st.global.f32 	[%rd34], %f31;
	add.s64 	%rd35, %rd10, %rd33;
	st.global.f32 	[%rd35], %f34;
SK_END:
	ret;
}

// rel_attn_splitk_merge_f32(part_m, part_l, part_acc, sink, out, heads, splits): stage two:
// one block per query head (block 128, thread t output element t) merges the head's splits
// with its sink, the extra logit with no value: M = max(sink, m_s), L = e^(sink - M) +
// sum_s l_s e^(m_s - M), out[h][t] = sum_s acc_s[t] e^(m_s - M) / L. An empty split (m_s
// -inf, l_s 0, acc_s 0) adds nothing. A block past heads, or a thread past 127, returns.
.visible .entry rel_attn_splitk_merge_f32(
	.param .u64 sm_part_m,
	.param .u64 sm_part_l,
	.param .u64 sm_part_acc,
	.param .u64 sm_sink,
	.param .u64 sm_out,
	.param .u32 sm_heads,
	.param .u32 sm_splits
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<16>;
	.reg .f32 	%f<16>;
	.reg .b64 	%rd<20>;

	ld.param.u64 	%rd1, [sm_part_m];
	ld.param.u64 	%rd2, [sm_part_l];
	ld.param.u64 	%rd3, [sm_part_acc];
	ld.param.u64 	%rd4, [sm_sink];
	ld.param.u64 	%rd5, [sm_out];
	ld.param.u32 	%r1, [sm_heads];
	ld.param.u32 	%r2, [sm_splits];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	mov.u32 	%r3, %ctaid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	SM_END;
	mov.u32 	%r4, %tid.x;
	setp.ge.u32 	%p1, %r4, 128;
	@%p1 bra 	SM_END;
	mul.wide.u32 	%rd6, %r3, 4;
	add.s64 	%rd7, %rd4, %rd6;
	ld.global.f32 	%f1, [%rd7];
	// this head's first partial: (head * splits).
	mul.lo.u32 	%r5, %r3, %r2;
	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd9, %rd1, %rd8;
	add.s64 	%rd10, %rd2, %rd8;
	mov.f32 	%f2, %f1;
	mov.u32 	%r6, 0;
SM_MAX:
	setp.ge.u32 	%p2, %r6, %r2;
	@%p2 bra 	SM_MAX_DONE;
	mul.wide.u32 	%rd11, %r6, 4;
	add.s64 	%rd12, %rd9, %rd11;
	ld.global.f32 	%f3, [%rd12];
	max.f32 	%f2, %f2, %f3;
	add.u32 	%r6, %r6, 1;
	bra 	SM_MAX;
SM_MAX_DONE:
	sub.f32 	%f4, %f1, %f2;
	mul.f32 	%f4, %f4, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f5, %f4;
	mov.f32 	%f6, 0f00000000;
	mov.u32 	%r6, 0;
SM_MERGE:
	setp.ge.u32 	%p2, %r6, %r2;
	@%p2 bra 	SM_MERGE_DONE;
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
	bra 	SM_MERGE;
SM_MERGE_DONE:
	div.rn.f32 	%f11, %f6, %f5;
	shl.b32 	%r9, %r3, 7;
	add.u32 	%r9, %r9, %r4;
	mul.wide.u32 	%rd16, %r9, 4;
	add.s64 	%rd17, %rd5, %rd16;
	st.global.f32 	[%rd17], %f11;
SM_END:
	ret;
}
";
