//! The Phase 5 module's PTX text: hand-written kernels, PTX ISA 7.8 for
//! `sm_80` and later, JIT-compiled by the driver for the device that loads
//! it (`sm_120` SASS on an RTX 5070 Ti). No C++ and no `nvcc`.
//!
//! A module of its own, so the Phase 2, 3 and 4 texts stay byte for byte as
//! reviewed. The cursor kernels and the q4 attention are those texts' own
//! kernels with only the named operands changed (each says which).
#![forbid(unsafe_code)]

/// The Phase 5 module's text, NUL-terminated: the low-bit expert banks,
/// the q4 KV cache, and the cursor kernels one persistent graph replays.
pub(super) const TEXT_P5: &core::ffi::CStr = cr"//
// Inkling 2 Phase 5 kernels, hand-written PTX (no C++, no nvcc). PTX ISA 7.8 for
// sm_80 and later, JIT-compiled by the driver for the device it runs on. Every launch is
// checked by the typed wrappers in crates/engine/src/inkling2/p5.rs. The only
// approximate instruction is the base-2 exponential of the attention's softmax (e^v as
// ex2(v log2 e)), as in Phase 3; every division and root is round-to-nearest.
//
// The cursor kernels read the token's position from a device word pair cursor = [pos,
// seq_len] (seq_len = pos + 1) instead of a launch parameter, so one captured CUDA graph
// replays at every position: the host writes the 8-byte cursor before each replay.
//
.version 7.8
.target sm_80
.address_size 64

// moe_q3_g128_gemv_f32(qw, sb, indices, x, y, y2, experts, rows, k, top_k, x_stride, split): the routed
// experts of an affine q3_g128 bank (uniform affine 3-bit, groups of 128 along k, no
// lookup table), each route's expert read on the device, so one launch runs every route.
// A bank holds experts * rows rows of k; row (e, r) is 12 words per group of 128 in qw
// ([experts, rows, k / 128, 12]: words 0..7 the low two bits of weight w at word w / 16,
// bits 2 (w % 16), words 8..11 the third bit at word 8 + w / 32, bit w % 32), and one word per
// group in sb ([experts, rows, k / 128]: bf16 scale in the low half, bf16 bias in the high
// half), weight = scale * q + bias. Grid (ceil(rows / 8), top_k), block 256: warp w of block
// (b, s) computes row r = 8 b + w of expert e = indices[s]: lane l holds weights 4 l .. 4 l
// + 3 of every group, so each group's x is one coalesced 512-byte load and its words
// two 32-bit loads; three groups are loaded before they are summed. The row's sum
// goes to y[s * split + r] when r < split, else to y2[s * (rows - split) + r - split] (split
// = rows writes y only; a w13 bank stored gate rows first splits its gate and up halves).
// x_stride 0 shares one input; k gives each route its own. An e past experts writes 0. A
// block past the rows or top_k, or a warp past the rows, returns at once; bank offsets are
// 64-bit. No shared memory and no barrier: each warp is independent.
.visible .entry moe_q3_g128_gemv_f32(
	.param .u64 mq3_qw,
	.param .u64 mq3_sb,
	.param .u64 mq3_indices,
	.param .u64 mq3_x,
	.param .u64 mq3_y,
	.param .u64 mq3_y2,
	.param .u32 mq3_experts,
	.param .u32 mq3_rows,
	.param .u32 mq3_k,
	.param .u32 mq3_top_k,
	.param .u32 mq3_x_stride,
	.param .u32 mq3_split
)
{
	.reg .pred 	%p<8>;
	.reg .b32 	%r<96>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<32>;

	ld.param.u64 	%rd1, [mq3_qw];
	ld.param.u64 	%rd2, [mq3_sb];
	ld.param.u64 	%rd3, [mq3_indices];
	ld.param.u64 	%rd4, [mq3_x];
	ld.param.u64 	%rd5, [mq3_y];
	ld.param.u64 	%rd6, [mq3_y2];
	ld.param.u32 	%r1, [mq3_experts];
	ld.param.u32 	%r2, [mq3_rows];
	ld.param.u32 	%r3, [mq3_k];
	ld.param.u32 	%r4, [mq3_top_k];
	ld.param.u32 	%r5, [mq3_x_stride];
	ld.param.u32 	%r6, [mq3_split];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;
	// the block's first row and its route, both guarded.
	mov.u32 	%r7, %ctaid.x;
	shl.b32 	%r8, %r7, 3;
	setp.ge.u32 	%p1, %r8, %r2;
	@%p1 bra 	MQ3_END;
	mov.u32 	%r9, %ctaid.y;
	setp.ge.u32 	%p1, %r9, %r4;
	@%p1 bra 	MQ3_END;
	mov.u32 	%r10, %tid.x;
	and.b32 	%r11, %r10, 31;
	shr.u32 	%r12, %r10, 5;
	add.u32 	%r13, %r8, %r12;
	setp.ge.u32 	%p1, %r13, %r2;
	@%p1 bra 	MQ3_END;
	// the output word: y[s * split + r], or y2[s * (rows - split) + r - split].
	setp.lt.u32 	%p2, %r13, %r6;
	sub.u32 	%r14, %r2, %r6;
	selp.b32 	%r15, %r6, %r14, %p2;
	sub.u32 	%r16, %r13, %r6;
	selp.b32 	%r16, %r13, %r16, %p2;
	mad.lo.u32 	%r17, %r9, %r15, %r16;
	mul.wide.u32 	%rd7, %r17, 4;
	selp.b64 	%rd8, %rd5, %rd6, %p2;
	add.s64 	%rd8, %rd8, %rd7;
	// e = indices[s]; an e past the experts writes 0.
	mul.wide.u32 	%rd9, %r9, 4;
	add.s64 	%rd9, %rd3, %rd9;
	ld.global.u32 	%r18, [%rd9];
	mov.f32 	%f1, 0f00000000;
	setp.ge.u32 	%p3, %r18, %r1;
	@%p3 bra 	MQ3_STORE;
	// G = k / 128 groups; row (e, r) = e * rows + r (64-bit).
	shr.u32 	%r19, %r3, 7;
	mul.wide.u32 	%rd10, %r18, %r2;
	cvt.u64.u32 	%rd11, %r13;
	add.s64 	%rd10, %rd10, %rd11;
	cvt.u64.u32 	%rd12, %r19;
	mul.lo.u64 	%rd13, %rd10, %rd12;
	// sb row: sb + row * G * 4.
	shl.b64 	%rd14, %rd13, 2;
	add.s64 	%rd15, %rd2, %rd14;
	// qw row: qw + row * G * 12 * 4, plus this lane's low word (l / 4) and high word (8 + l / 8).
	mul.lo.u64 	%rd16, %rd13, 48;
	add.s64 	%rd16, %rd1, %rd16;
	shr.u32 	%r20, %r11, 2;
	mul.wide.u32 	%rd17, %r20, 4;
	add.s64 	%rd18, %rd16, %rd17;
	shr.u32 	%r21, %r11, 3;
	add.u32 	%r21, %r21, 8;
	mul.wide.u32 	%rd19, %r21, 4;
	add.s64 	%rd19, %rd16, %rd19;
	// x of this route: x + s * x_stride * 4, plus this lane's 16 bytes.
	mul.wide.u32 	%rd20, %r9, %r5;
	shl.b64 	%rd20, %rd20, 2;
	add.s64 	%rd20, %rd4, %rd20;
	mul.wide.u32 	%rd21, %r11, 16;
	add.s64 	%rd20, %rd20, %rd21;
	// bit starts: low bits of weight 4 l + j at 8 (l % 4) + 2 j; high bit at 4 (l % 8) + j.
	and.b32 	%r22, %r11, 3;
	shl.b32 	%r22, %r22, 3;
	add.u32 	%r23, %r22, 2;
	add.u32 	%r24, %r22, 4;
	add.u32 	%r25, %r22, 6;
	and.b32 	%r26, %r11, 7;
	shl.b32 	%r26, %r26, 2;
	add.u32 	%r27, %r26, 1;
	add.u32 	%r28, %r26, 2;
	add.u32 	%r29, %r26, 3;
	mov.u32 	%r30, 0;
	// three groups at a time while three remain.
MQ3_LOOP3:
	add.u32 	%r31, %r30, 3;
	setp.gt.u32 	%p4, %r31, %r19;
	@%p4 bra 	MQ3_LOOP1;
	ld.global.nc.u32 	%r50, [%rd18+0];
	ld.global.nc.u32 	%r51, [%rd19+0];
	ld.global.nc.u32 	%r52, [%rd15+0];
	ld.global.nc.v4.f32 	{%f20, %f21, %f22, %f23}, [%rd20+0];
	ld.global.nc.u32 	%r53, [%rd18+48];
	ld.global.nc.u32 	%r54, [%rd19+48];
	ld.global.nc.u32 	%r55, [%rd15+4];
	ld.global.nc.v4.f32 	{%f24, %f25, %f26, %f27}, [%rd20+512];
	ld.global.nc.u32 	%r56, [%rd18+96];
	ld.global.nc.u32 	%r57, [%rd19+96];
	ld.global.nc.u32 	%r58, [%rd15+8];
	// the third unrolled group of x, 2 groups of 128 f32 (1,024 bytes) ahead
	ld.global.nc.v4.f32 	{%f28, %f29, %f30, %f31}, [%rd20+1024];
	mov.f32 	%f2, 0f00000000;
	bfe.u32 	%r40, %r50, %r22, 2;
	bfe.u32 	%r41, %r51, %r26, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f20, %f2;
	bfe.u32 	%r40, %r50, %r23, 2;
	bfe.u32 	%r41, %r51, %r27, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f21, %f2;
	bfe.u32 	%r40, %r50, %r24, 2;
	bfe.u32 	%r41, %r51, %r28, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f22, %f2;
	bfe.u32 	%r40, %r50, %r25, 2;
	bfe.u32 	%r41, %r51, %r29, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f23, %f2;
	add.f32 	%f4, %f20, %f21;
	add.f32 	%f5, %f22, %f23;
	add.f32 	%f4, %f4, %f5;
	shl.b32 	%r42, %r52, 16;
	mov.b32 	%f6, %r42;
	and.b32 	%r43, %r52, -65536;
	mov.b32 	%f7, %r43;
	fma.rn.f32 	%f1, %f6, %f2, %f1;
	fma.rn.f32 	%f1, %f7, %f4, %f1;
	mov.f32 	%f2, 0f00000000;
	bfe.u32 	%r40, %r53, %r22, 2;
	bfe.u32 	%r41, %r54, %r26, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f24, %f2;
	bfe.u32 	%r40, %r53, %r23, 2;
	bfe.u32 	%r41, %r54, %r27, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f25, %f2;
	bfe.u32 	%r40, %r53, %r24, 2;
	bfe.u32 	%r41, %r54, %r28, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f26, %f2;
	bfe.u32 	%r40, %r53, %r25, 2;
	bfe.u32 	%r41, %r54, %r29, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f27, %f2;
	add.f32 	%f4, %f24, %f25;
	add.f32 	%f5, %f26, %f27;
	add.f32 	%f4, %f4, %f5;
	shl.b32 	%r42, %r55, 16;
	mov.b32 	%f6, %r42;
	and.b32 	%r43, %r55, -65536;
	mov.b32 	%f7, %r43;
	fma.rn.f32 	%f1, %f6, %f2, %f1;
	fma.rn.f32 	%f1, %f7, %f4, %f1;
	mov.f32 	%f2, 0f00000000;
	bfe.u32 	%r40, %r56, %r22, 2;
	bfe.u32 	%r41, %r57, %r26, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f28, %f2;
	bfe.u32 	%r40, %r56, %r23, 2;
	bfe.u32 	%r41, %r57, %r27, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f29, %f2;
	bfe.u32 	%r40, %r56, %r24, 2;
	bfe.u32 	%r41, %r57, %r28, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f30, %f2;
	bfe.u32 	%r40, %r56, %r25, 2;
	bfe.u32 	%r41, %r57, %r29, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f31, %f2;
	add.f32 	%f4, %f28, %f29;
	add.f32 	%f5, %f30, %f31;
	add.f32 	%f4, %f4, %f5;
	shl.b32 	%r42, %r58, 16;
	mov.b32 	%f6, %r42;
	and.b32 	%r43, %r58, -65536;
	mov.b32 	%f7, %r43;
	fma.rn.f32 	%f1, %f6, %f2, %f1;
	fma.rn.f32 	%f1, %f7, %f4, %f1;
	add.s64 	%rd18, %rd18, 144;
	add.s64 	%rd19, %rd19, 144;
	add.s64 	%rd15, %rd15, 12;
	add.s64 	%rd20, %rd20, 1536;
	add.u32 	%r30, %r30, 3;
	bra 	MQ3_LOOP3;
MQ3_LOOP1:
	setp.ge.u32 	%p4, %r30, %r19;
	@%p4 bra 	MQ3_SUM;
	ld.global.nc.u32 	%r50, [%rd18+0];
	ld.global.nc.u32 	%r51, [%rd19+0];
	ld.global.nc.u32 	%r52, [%rd15+0];
	ld.global.nc.v4.f32 	{%f20, %f21, %f22, %f23}, [%rd20+0];
	mov.f32 	%f2, 0f00000000;
	bfe.u32 	%r40, %r50, %r22, 2;
	bfe.u32 	%r41, %r51, %r26, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f20, %f2;
	bfe.u32 	%r40, %r50, %r23, 2;
	bfe.u32 	%r41, %r51, %r27, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f21, %f2;
	bfe.u32 	%r40, %r50, %r24, 2;
	bfe.u32 	%r41, %r51, %r28, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f22, %f2;
	bfe.u32 	%r40, %r50, %r25, 2;
	bfe.u32 	%r41, %r51, %r29, 1;
	bfi.b32 	%r40, %r41, %r40, 2, 1;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f23, %f2;
	add.f32 	%f4, %f20, %f21;
	add.f32 	%f5, %f22, %f23;
	add.f32 	%f4, %f4, %f5;
	shl.b32 	%r42, %r52, 16;
	mov.b32 	%f6, %r42;
	and.b32 	%r43, %r52, -65536;
	mov.b32 	%f7, %r43;
	fma.rn.f32 	%f1, %f6, %f2, %f1;
	fma.rn.f32 	%f1, %f7, %f4, %f1;
	add.s64 	%rd18, %rd18, 48;
	add.s64 	%rd19, %rd19, 48;
	add.s64 	%rd15, %rd15, 4;
	add.s64 	%rd20, %rd20, 512;
	add.u32 	%r30, %r30, 1;
	bra 	MQ3_LOOP1;
MQ3_SUM:
	shfl.sync.bfly.b32 	%f8, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f8;
	shfl.sync.bfly.b32 	%f8, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f8;
	shfl.sync.bfly.b32 	%f8, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f8;
	shfl.sync.bfly.b32 	%f8, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f8;
	shfl.sync.bfly.b32 	%f8, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f8;
MQ3_STORE:
	setp.ne.u32 	%p5, %r11, 0;
	@%p5 bra 	MQ3_END;
	st.global.f32 	[%rd8], %f1;
MQ3_END:
	ret;
}

// moe_q2_g128_gemv_f32(qw, sb, indices, x, y, y2, experts, rows, k, top_k, x_stride, split): the routed
// experts of an affine q2_g128 bank (uniform affine 2-bit, groups of 128 along k, no
// lookup table), each route's expert read on the device, so one launch runs every route.
// A bank holds experts * rows rows of k; row (e, r) is 8 words per group of 128 in qw
// ([experts, rows, k / 128, 8]: words 0..7 the low two bits of weight w at word w / 16,
// bits 2 (w % 16)), and one word per
// group in sb ([experts, rows, k / 128]: bf16 scale in the low half, bf16 bias in the high
// half), weight = scale * q + bias. Grid (ceil(rows / 8), top_k), block 256: warp w of block
// (b, s) computes row r = 8 b + w of expert e = indices[s]: lane l holds weights 4 l .. 4 l
// + 3 of every group, so each group's x is one coalesced 512-byte load and its words
// one 32-bit load; three groups are loaded before they are summed. The row's sum
// goes to y[s * split + r] when r < split, else to y2[s * (rows - split) + r - split] (split
// = rows writes y only; a w13 bank stored gate rows first splits its gate and up halves).
// x_stride 0 shares one input; k gives each route its own. An e past experts writes 0. A
// block past the rows or top_k, or a warp past the rows, returns at once; bank offsets are
// 64-bit. No shared memory and no barrier: each warp is independent.
.visible .entry moe_q2_g128_gemv_f32(
	.param .u64 mq2_qw,
	.param .u64 mq2_sb,
	.param .u64 mq2_indices,
	.param .u64 mq2_x,
	.param .u64 mq2_y,
	.param .u64 mq2_y2,
	.param .u32 mq2_experts,
	.param .u32 mq2_rows,
	.param .u32 mq2_k,
	.param .u32 mq2_top_k,
	.param .u32 mq2_x_stride,
	.param .u32 mq2_split
)
{
	.reg .pred 	%p<8>;
	.reg .b32 	%r<96>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<32>;

	ld.param.u64 	%rd1, [mq2_qw];
	ld.param.u64 	%rd2, [mq2_sb];
	ld.param.u64 	%rd3, [mq2_indices];
	ld.param.u64 	%rd4, [mq2_x];
	ld.param.u64 	%rd5, [mq2_y];
	ld.param.u64 	%rd6, [mq2_y2];
	ld.param.u32 	%r1, [mq2_experts];
	ld.param.u32 	%r2, [mq2_rows];
	ld.param.u32 	%r3, [mq2_k];
	ld.param.u32 	%r4, [mq2_top_k];
	ld.param.u32 	%r5, [mq2_x_stride];
	ld.param.u32 	%r6, [mq2_split];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;
	// the block's first row and its route, both guarded.
	mov.u32 	%r7, %ctaid.x;
	shl.b32 	%r8, %r7, 3;
	setp.ge.u32 	%p1, %r8, %r2;
	@%p1 bra 	MQ2_END;
	mov.u32 	%r9, %ctaid.y;
	setp.ge.u32 	%p1, %r9, %r4;
	@%p1 bra 	MQ2_END;
	mov.u32 	%r10, %tid.x;
	and.b32 	%r11, %r10, 31;
	shr.u32 	%r12, %r10, 5;
	add.u32 	%r13, %r8, %r12;
	setp.ge.u32 	%p1, %r13, %r2;
	@%p1 bra 	MQ2_END;
	// the output word: y[s * split + r], or y2[s * (rows - split) + r - split].
	setp.lt.u32 	%p2, %r13, %r6;
	sub.u32 	%r14, %r2, %r6;
	selp.b32 	%r15, %r6, %r14, %p2;
	sub.u32 	%r16, %r13, %r6;
	selp.b32 	%r16, %r13, %r16, %p2;
	mad.lo.u32 	%r17, %r9, %r15, %r16;
	mul.wide.u32 	%rd7, %r17, 4;
	selp.b64 	%rd8, %rd5, %rd6, %p2;
	add.s64 	%rd8, %rd8, %rd7;
	// e = indices[s]; an e past the experts writes 0.
	mul.wide.u32 	%rd9, %r9, 4;
	add.s64 	%rd9, %rd3, %rd9;
	ld.global.u32 	%r18, [%rd9];
	mov.f32 	%f1, 0f00000000;
	setp.ge.u32 	%p3, %r18, %r1;
	@%p3 bra 	MQ2_STORE;
	// G = k / 128 groups; row (e, r) = e * rows + r (64-bit).
	shr.u32 	%r19, %r3, 7;
	mul.wide.u32 	%rd10, %r18, %r2;
	cvt.u64.u32 	%rd11, %r13;
	add.s64 	%rd10, %rd10, %rd11;
	cvt.u64.u32 	%rd12, %r19;
	mul.lo.u64 	%rd13, %rd10, %rd12;
	// sb row: sb + row * G * 4.
	shl.b64 	%rd14, %rd13, 2;
	add.s64 	%rd15, %rd2, %rd14;
	// qw row: qw + row * G * 8 * 4, plus this lane's low word (l / 4).
	mul.lo.u64 	%rd16, %rd13, 32;
	add.s64 	%rd16, %rd1, %rd16;
	shr.u32 	%r20, %r11, 2;
	mul.wide.u32 	%rd17, %r20, 4;
	add.s64 	%rd18, %rd16, %rd17;
	// x of this route: x + s * x_stride * 4, plus this lane's 16 bytes.
	mul.wide.u32 	%rd20, %r9, %r5;
	shl.b64 	%rd20, %rd20, 2;
	add.s64 	%rd20, %rd4, %rd20;
	mul.wide.u32 	%rd21, %r11, 16;
	add.s64 	%rd20, %rd20, %rd21;
	// bit starts: low bits of weight 4 l + j at 8 (l % 4) + 2 j.
	and.b32 	%r22, %r11, 3;
	shl.b32 	%r22, %r22, 3;
	add.u32 	%r23, %r22, 2;
	add.u32 	%r24, %r22, 4;
	add.u32 	%r25, %r22, 6;
	mov.u32 	%r30, 0;
	// three groups at a time while three remain.
MQ2_LOOP3:
	add.u32 	%r31, %r30, 3;
	setp.gt.u32 	%p4, %r31, %r19;
	@%p4 bra 	MQ2_LOOP1;
	ld.global.nc.u32 	%r50, [%rd18+0];
	ld.global.nc.u32 	%r52, [%rd15+0];
	ld.global.nc.v4.f32 	{%f20, %f21, %f22, %f23}, [%rd20+0];
	ld.global.nc.u32 	%r53, [%rd18+32];
	ld.global.nc.u32 	%r55, [%rd15+4];
	ld.global.nc.v4.f32 	{%f24, %f25, %f26, %f27}, [%rd20+512];
	ld.global.nc.u32 	%r56, [%rd18+64];
	ld.global.nc.u32 	%r58, [%rd15+8];
	// the third unrolled group of x, 2 groups of 128 f32 (1,024 bytes) ahead
	ld.global.nc.v4.f32 	{%f28, %f29, %f30, %f31}, [%rd20+1024];
	mov.f32 	%f2, 0f00000000;
	bfe.u32 	%r40, %r50, %r22, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f20, %f2;
	bfe.u32 	%r40, %r50, %r23, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f21, %f2;
	bfe.u32 	%r40, %r50, %r24, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f22, %f2;
	bfe.u32 	%r40, %r50, %r25, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f23, %f2;
	add.f32 	%f4, %f20, %f21;
	add.f32 	%f5, %f22, %f23;
	add.f32 	%f4, %f4, %f5;
	shl.b32 	%r42, %r52, 16;
	mov.b32 	%f6, %r42;
	and.b32 	%r43, %r52, -65536;
	mov.b32 	%f7, %r43;
	fma.rn.f32 	%f1, %f6, %f2, %f1;
	fma.rn.f32 	%f1, %f7, %f4, %f1;
	mov.f32 	%f2, 0f00000000;
	bfe.u32 	%r40, %r53, %r22, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f24, %f2;
	bfe.u32 	%r40, %r53, %r23, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f25, %f2;
	bfe.u32 	%r40, %r53, %r24, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f26, %f2;
	bfe.u32 	%r40, %r53, %r25, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f27, %f2;
	add.f32 	%f4, %f24, %f25;
	add.f32 	%f5, %f26, %f27;
	add.f32 	%f4, %f4, %f5;
	shl.b32 	%r42, %r55, 16;
	mov.b32 	%f6, %r42;
	and.b32 	%r43, %r55, -65536;
	mov.b32 	%f7, %r43;
	fma.rn.f32 	%f1, %f6, %f2, %f1;
	fma.rn.f32 	%f1, %f7, %f4, %f1;
	mov.f32 	%f2, 0f00000000;
	bfe.u32 	%r40, %r56, %r22, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f28, %f2;
	bfe.u32 	%r40, %r56, %r23, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f29, %f2;
	bfe.u32 	%r40, %r56, %r24, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f30, %f2;
	bfe.u32 	%r40, %r56, %r25, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f31, %f2;
	add.f32 	%f4, %f28, %f29;
	add.f32 	%f5, %f30, %f31;
	add.f32 	%f4, %f4, %f5;
	shl.b32 	%r42, %r58, 16;
	mov.b32 	%f6, %r42;
	and.b32 	%r43, %r58, -65536;
	mov.b32 	%f7, %r43;
	fma.rn.f32 	%f1, %f6, %f2, %f1;
	fma.rn.f32 	%f1, %f7, %f4, %f1;
	add.s64 	%rd18, %rd18, 96;
	add.s64 	%rd15, %rd15, 12;
	add.s64 	%rd20, %rd20, 1536;
	add.u32 	%r30, %r30, 3;
	bra 	MQ2_LOOP3;
MQ2_LOOP1:
	setp.ge.u32 	%p4, %r30, %r19;
	@%p4 bra 	MQ2_SUM;
	ld.global.nc.u32 	%r50, [%rd18+0];
	ld.global.nc.u32 	%r52, [%rd15+0];
	ld.global.nc.v4.f32 	{%f20, %f21, %f22, %f23}, [%rd20+0];
	mov.f32 	%f2, 0f00000000;
	bfe.u32 	%r40, %r50, %r22, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f20, %f2;
	bfe.u32 	%r40, %r50, %r23, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f21, %f2;
	bfe.u32 	%r40, %r50, %r24, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f22, %f2;
	bfe.u32 	%r40, %r50, %r25, 2;
	cvt.rn.f32.u32 	%f3, %r40;
	fma.rn.f32 	%f2, %f3, %f23, %f2;
	add.f32 	%f4, %f20, %f21;
	add.f32 	%f5, %f22, %f23;
	add.f32 	%f4, %f4, %f5;
	shl.b32 	%r42, %r52, 16;
	mov.b32 	%f6, %r42;
	and.b32 	%r43, %r52, -65536;
	mov.b32 	%f7, %r43;
	fma.rn.f32 	%f1, %f6, %f2, %f1;
	fma.rn.f32 	%f1, %f7, %f4, %f1;
	add.s64 	%rd18, %rd18, 32;
	add.s64 	%rd15, %rd15, 4;
	add.s64 	%rd20, %rd20, 512;
	add.u32 	%r30, %r30, 1;
	bra 	MQ2_LOOP1;
MQ2_SUM:
	shfl.sync.bfly.b32 	%f8, %f1, 16, 31, -1;
	add.f32 	%f1, %f1, %f8;
	shfl.sync.bfly.b32 	%f8, %f1, 8, 31, -1;
	add.f32 	%f1, %f1, %f8;
	shfl.sync.bfly.b32 	%f8, %f1, 4, 31, -1;
	add.f32 	%f1, %f1, %f8;
	shfl.sync.bfly.b32 	%f8, %f1, 2, 31, -1;
	add.f32 	%f1, %f1, %f8;
	shfl.sync.bfly.b32 	%f8, %f1, 1, 31, -1;
	add.f32 	%f1, %f1, %f8;
MQ2_STORE:
	setp.ne.u32 	%p5, %r11, 0;
	@%p5 bra 	MQ2_END;
	st.global.f32 	[%rd8], %f1;
MQ2_END:
	ret;
}

// kv_append_q4_f32(k_new, v_new, k_q, k_sb, v_q, v_sb, kv_heads, capacity, pos): one decode
// token's K and V rows ([kv_heads, 128] each) quantized into the affine q4 affine KV cache at position pos:
// two groups of 64 per 128-wide row, row kv_head * capacity + pos % capacity (a ring once pos
// passes the capacity). A row is 16 words of nibbles (element t at word t / 8, bits 4 (t % 8))
// in k_q / v_q, and two words in k_sb / v_sb (group g: bf16 scale in the low half, bf16 bias in
// the high half): 72 bytes per head and position. Grid (kv_heads, 2): y 0 is K, 1 is V; block
// 128, thread t element t, group t / 64 (two warps). The quantizer is kv_append_q8_f32's with
// 15 levels: lo = min, hi = max over the group (a NaN element counts as neither), bias =
// bf16(lo), scale = bf16(max((hi - lo) / 15, 2^-126)), both rounded to nearest even (NaN to
// 0x7fc0); q = round half away from zero of (w - bias) / scale, clamped to 0..15, NaN and
// v <= 0 to 0. Eight lanes' nibbles are OR-ed into one word by butterfly shuffles. A block
// past kv_heads, or a y past 1, returns at once.
.visible .entry kv_append_q4_f32(
	.param .u64 k4a_k_new,
	.param .u64 k4a_v_new,
	.param .u64 k4a_k_q,
	.param .u64 k4a_k_sb,
	.param .u64 k4a_v_q,
	.param .u64 k4a_v_sb,
	.param .u32 k4a_heads,
	.param .u32 k4a_capacity,
	.param .u32 k4a_pos
)
{
	.reg .pred 	%p<8>;
	.reg .b32 	%r<40>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<24>;
	.shared .align 4 .f32 k4a_lo[4];
	.shared .align 4 .f32 k4a_hi[4];

	ld.param.u64 	%rd1, [k4a_k_new];
	ld.param.u64 	%rd2, [k4a_v_new];
	ld.param.u64 	%rd3, [k4a_k_q];
	ld.param.u64 	%rd4, [k4a_k_sb];
	ld.param.u64 	%rd5, [k4a_v_q];
	ld.param.u64 	%rd6, [k4a_v_sb];
	ld.param.u32 	%r1, [k4a_heads];
	ld.param.u32 	%r2, [k4a_capacity];
	mov.u32 	%r4, %ctaid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	K4A_END;
	mov.u32 	%r5, %ctaid.y;
	setp.gt.u32 	%p1, %r5, 1;
	@%p1 bra 	K4A_END;
	ld.param.u32 	%r3, [k4a_pos];
	setp.ne.u32 	%p2, %r5, 0;
	selp.b64 	%rd9, %rd2, %rd1, %p2;
	selp.b64 	%rd10, %rd5, %rd3, %p2;
	selp.b64 	%rd11, %rd6, %rd4, %p2;
	cvta.to.global.u64 	%rd9, %rd9;
	cvta.to.global.u64 	%rd10, %rd10;
	cvta.to.global.u64 	%rd11, %rd11;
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
	mov.u32 	%r11, k4a_lo;
	mov.u32 	%r12, k4a_hi;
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
	// scale = bf16(max((hi - lo) / 15, 2^-126)), bias = bf16(lo).
	sub.f32 	%f9, %f7, %f5;
	div.rn.f32 	%f9, %f9, 0f41700000;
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
	// q = round half away of (w - bias) / scale, clamped to 0..15; NaN and v <= 0 to 0.
	sub.f32 	%f12, %f1, %f11;
	div.rn.f32 	%f12, %f12, %f10;
	cvt.rzi.f32.f32 	%f13, %f12;
	sub.f32 	%f14, %f12, %f13;
	setp.ge.f32 	%p5, %f14, 0f3F000000;
	add.f32 	%f15, %f13, 0f3F800000;
	selp.f32 	%f13, %f15, %f13, %p5;
	min.f32 	%f13, %f13, 0f41700000;
	setp.gt.f32 	%p6, %f12, 0f00000000;
	selp.f32 	%f13, %f13, 0f00000000, %p6;
	cvt.rzi.u32.f32 	%r25, %f13;
	// eight lanes' nibbles OR-ed into one word: q << 4 (t % 8), butterflies 1, 2, 4.
	and.b32 	%r26, %r6, 7;
	shl.b32 	%r26, %r26, 2;
	shl.b32 	%r25, %r25, %r26;
	shfl.sync.bfly.b32 	%r27, %r25, 1, 31, -1;
	or.b32 	%r25, %r25, %r27;
	shfl.sync.bfly.b32 	%r27, %r25, 2, 31, -1;
	or.b32 	%r25, %r25, %r27;
	shfl.sync.bfly.b32 	%r27, %r25, 4, 31, -1;
	or.b32 	%r25, %r25, %r27;
	// row = head * capacity + pos % capacity: word row * 16 + t / 8, sb word row * 2 + group.
	rem.u32 	%r28, %r3, %r2;
	mul.wide.u32 	%rd15, %r4, %r2;
	cvt.u64.u32 	%rd16, %r28;
	add.s64 	%rd15, %rd15, %rd16;
	and.b32 	%r29, %r6, 7;
	setp.ne.u32 	%p7, %r29, 0;
	@%p7 bra 	K4A_SB;
	shl.b64 	%rd17, %rd15, 4;
	shr.u32 	%r30, %r6, 3;
	cvt.u64.u32 	%rd18, %r30;
	add.s64 	%rd17, %rd17, %rd18;
	shl.b64 	%rd17, %rd17, 2;
	add.s64 	%rd19, %rd10, %rd17;
	st.global.u32 	[%rd19], %r25;
K4A_SB:
	and.b32 	%r31, %r6, 63;
	setp.ne.u32 	%p7, %r31, 0;
	@%p7 bra 	K4A_END;
	shl.b64 	%rd21, %rd15, 1;
	cvt.u64.u32 	%rd22, %r9;
	add.s64 	%rd21, %rd21, %rd22;
	shl.b64 	%rd21, %rd21, 2;
	add.s64 	%rd23, %rd11, %rd21;
	shl.b32 	%r32, %r22, 16;
	or.b32 	%r32, %r32, %r20;
	st.global.u32 	[%rd23], %r32;
K4A_END:
	ret;
}

// rel_attn_decode_q4_splitk_f32(q, k_q, k_sb, v_q, v_sb, rel, part_m, part_l, part_acc, heads, group,
// seq_len, capacity, distances, window, splits, scale): rel_attn_decode_q8_splitk_f32 (Phase 3) over
// the affine q4 affine KV cache (kv_append_q4_f32's layout: per row 16 words of nibbles and two
// scale-and-bias words), stage two being Phase 3's rel_attn_splitk_merge_f32 unchanged. Lane l
// holds dims 4 l .. 4 l + 3: the 16 bits at 16 (l % 2) of word l / 2, scale group l / 16; k_d =
// scale * nibble + bias. Everything else (the attended range, the pieces, the relative bias,
// the eight-warp online softmax, the partials) is the Phase 3 kernel's, line for line.
.visible .entry rel_attn_decode_q4_splitk_f32(
	.param .u64 s4_q,
	.param .u64 s4_k_q,
	.param .u64 s4_k_sb,
	.param .u64 s4_v_q,
	.param .u64 s4_v_sb,
	.param .u64 s4_rel,
	.param .u64 s4_part_m,
	.param .u64 s4_part_l,
	.param .u64 s4_part_acc,
	.param .u32 s4_heads,
	.param .u32 s4_group,
	.param .u32 s4_seq_len,
	.param .u32 s4_capacity,
	.param .u32 s4_distances,
	.param .u32 s4_window,
	.param .u32 s4_splits,
	.param .f32 s4_scale
)
{
	.reg .pred 	%p<12>;
	.reg .b32 	%r<64>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<48>;
	// eight warps times 128 dims of partial sums, one per thread lane
	.shared .align 16 .f32 s4_acc[1024];
	.shared .align 4 .f32 s4_m[8];
	.shared .align 4 .f32 s4_l[8];

	ld.param.u64 	%rd1, [s4_q];
	ld.param.u64 	%rd2, [s4_k_q];
	ld.param.u64 	%rd3, [s4_k_sb];
	ld.param.u64 	%rd5, [s4_v_q];
	ld.param.u64 	%rd6, [s4_v_sb];
	ld.param.u64 	%rd8, [s4_rel];
	ld.param.u64 	%rd9, [s4_part_m];
	ld.param.u64 	%rd10, [s4_part_l];
	ld.param.u64 	%rd11, [s4_part_acc];
	ld.param.u32 	%r1, [s4_heads];
	ld.param.u32 	%r2, [s4_group];
	ld.param.u32 	%r3, [s4_seq_len];
	ld.param.u32 	%r4, [s4_capacity];
	ld.param.u32 	%r5, [s4_distances];
	ld.param.u32 	%r40, [s4_window];
	ld.param.u32 	%r41, [s4_splits];
	ld.param.f32 	%f1, [s4_scale];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;
	cvta.to.global.u64 	%rd8, %rd8;
	cvta.to.global.u64 	%rd9, %rd9;
	cvta.to.global.u64 	%rd10, %rd10;
	cvta.to.global.u64 	%rd11, %rd11;
	mov.u32 	%r6, %ctaid.x;
	setp.ge.u32 	%p1, %r6, %r1;
	@%p1 bra 	S4_END;
	mov.u32 	%r42, %ctaid.y;
	setp.ge.u32 	%p1, %r42, %r41;
	@%p1 bra 	S4_END;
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
	shr.u32 	%r50, %r8, 1;
	cvt.u64.u32 	%rd18, %r50;
	// this lane's four nibbles start at bit 16 (lane % 2).
	and.b32 	%r51, %r8, 1;
	shl.b32 	%r51, %r51, 4;
	add.u32 	%r52, %r51, 4;
	add.u32 	%r53, %r51, 8;
	add.u32 	%r54, %r51, 12;
	sub.u32 	%r13, %r3, 1;
	mov.f32 	%f10, 0fFF800000;
	mov.f32 	%f11, 0f00000000;
	mov.f32 	%f12, 0f00000000;
	mov.f32 	%f13, 0f00000000;
	mov.f32 	%f14, 0f00000000;
	mov.f32 	%f15, 0f00000000;
	add.u32 	%r14, %r46, %r9;
S4_LOOP:
	setp.ge.u32 	%p2, %r14, %r47;
	@%p2 bra 	S4_DONE;
	// cache row of position p: kv_head * capacity + p % capacity.
	rem.u32 	%r48, %r14, %r4;
	cvt.u64.u32 	%rd19, %r48;
	add.s64 	%rd20, %rd16, %rd19;
	// word (row * 16 + lane / 2), scale-and-bias word (row * 2 + group).
	shl.b64 	%rd21, %rd20, 4;
	add.s64 	%rd21, %rd21, %rd18;
	shl.b64 	%rd21, %rd21, 2;
	shl.b64 	%rd22, %rd20, 1;
	add.s64 	%rd22, %rd22, %rd17;
	shl.b64 	%rd22, %rd22, 2;
	add.s64 	%rd23, %rd2, %rd21;
	ld.global.u32 	%r15, [%rd23];
	add.s64 	%rd24, %rd3, %rd22;
	ld.global.u32 	%r16, [%rd24];
	and.b32 	%r17, %r16, -65536;
	mov.b32 	%f17, %r17;
	shl.b32 	%r16, %r16, 16;
	mov.b32 	%f16, %r16;
	bfe.u32 	%r18, %r15, %r51, 4;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	mul.f32 	%f20, %f2, %f18;
	bfe.u32 	%r18, %r15, %r52, 4;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	fma.rn.f32 	%f20, %f3, %f18, %f20;
	bfe.u32 	%r18, %r15, %r53, 4;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	fma.rn.f32 	%f20, %f4, %f18, %f20;
	bfe.u32 	%r18, %r15, %r54, 4;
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
	@%p3 bra 	S4_BIAS_DONE;
	mul.wide.u32 	%rd26, %r19, 4;
	add.s64 	%rd27, %rd15, %rd26;
	ld.global.f32 	%f22, [%rd27];
S4_BIAS_DONE:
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
	ld.global.u32 	%r21, [%rd29];
	and.b32 	%r22, %r21, -65536;
	mov.b32 	%f27, %r22;
	shl.b32 	%r21, %r21, 16;
	mov.b32 	%f26, %r21;
	bfe.u32 	%r23, %r20, %r51, 4;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f12, %f12, %f24, %f28;
	bfe.u32 	%r23, %r20, %r52, 4;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f13, %f13, %f24, %f28;
	bfe.u32 	%r23, %r20, %r53, 4;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f14, %f14, %f24, %f28;
	bfe.u32 	%r23, %r20, %r54, 4;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f15, %f15, %f24, %f28;
	add.u32 	%r14, %r14, 8;
	bra 	S4_LOOP;
S4_DONE:
	// each warp's (m, l) and its 128 partial sums to shared memory.
	mov.u32 	%r24, s4_acc;
	mov.u32 	%r25, s4_m;
	mov.u32 	%r26, s4_l;
	shl.b32 	%r27, %r7, 4;
	add.u32 	%r27, %r24, %r27;
	st.shared.v4.f32 	[%r27], {%f12, %f13, %f14, %f15};
	setp.ne.u32 	%p4, %r8, 0;
	@%p4 bra 	S4_STORED;
	shl.b32 	%r28, %r9, 2;
	add.u32 	%r29, %r25, %r28;
	st.shared.f32 	[%r29], %f10;
	add.u32 	%r30, %r26, %r28;
	st.shared.f32 	[%r30], %f11;
S4_STORED:
	bar.sync 	0;
	setp.ge.u32 	%p5, %r7, 128;
	@%p5 bra 	S4_END;
	// M = max over the warps; an empty piece keeps -inf and exponentiates against 0.
	mov.f32 	%f31, 0fFF800000;
	mov.u32 	%r31, 0;
S4_MAX:
	setp.ge.u32 	%p6, %r31, 8;
	@%p6 bra 	S4_MAX_DONE;
	shl.b32 	%r32, %r31, 2;
	add.u32 	%r32, %r25, %r32;
	ld.shared.f32 	%f32, [%r32];
	max.f32 	%f31, %f31, %f32;
	add.u32 	%r31, %r31, 1;
	bra 	S4_MAX;
S4_MAX_DONE:
	setp.eq.f32 	%p9, %f31, 0fFF800000;
	selp.f32 	%f33, 0f00000000, %f31, %p9;
	mov.f32 	%f34, 0f00000000;
	mov.f32 	%f35, 0f00000000;
	mov.u32 	%r31, 0;
S4_MERGE:
	setp.ge.u32 	%p6, %r31, 8;
	@%p6 bra 	S4_MERGE_DONE;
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
	bra 	S4_MERGE;
S4_MERGE_DONE:
	// the partial of (head, split): acc at ((head * splits + split) * 128 + t).
	mad.lo.u32 	%r36, %r6, %r41, %r42;
	shl.b32 	%r37, %r36, 7;
	add.u32 	%r37, %r37, %r7;
	mul.wide.u32 	%rd31, %r37, 4;
	add.s64 	%rd32, %rd11, %rd31;
	st.global.f32 	[%rd32], %f35;
	setp.ne.u32 	%p10, %r7, 0;
	@%p10 bra 	S4_END;
	mul.wide.u32 	%rd33, %r36, 4;
	add.s64 	%rd34, %rd9, %rd33;
	st.global.f32 	[%rd34], %f31;
	add.s64 	%rd35, %rd10, %rd33;
	st.global.f32 	[%rd35], %f34;
S4_END:
	ret;
}

// kv_append_q8_cursor_f32(k_new, v_new, k_q, k_scales, k_biases, v_q, v_scales, v_biases,
// kv_heads, capacity, cursor): kv_append_q8_f32 (Phase 3) line for line, the position read
// from the device word cursor[0] instead of a parameter, so one captured graph appends at
// every position.
.visible .entry kv_append_q8_cursor_f32(
	.param .u64 kq_k_new,
	.param .u64 kq_v_new,
	.param .u64 kq_k_q,
	.param .u64 kq_k_scales,
	.param .u64 kq_k_biases,
	.param .u64 kq_v_q,
	.param .u64 kq_v_scales,
	.param .u64 kq_v_biases,
	.param .u32 kq_heads,
	.param .u32 kq_capacity,
	.param .u64 kq_cursor
)
{
	.reg .pred 	%p<8>;
	.reg .b16 	%rs<4>;
	.reg .b32 	%r<40>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<26>;
	.shared .align 4 .f32 kq_lo[4];
	.shared .align 4 .f32 kq_hi[4];

	ld.param.u64 	%rd1, [kq_k_new];
	ld.param.u64 	%rd2, [kq_v_new];
	ld.param.u64 	%rd3, [kq_k_q];
	ld.param.u64 	%rd4, [kq_k_scales];
	ld.param.u64 	%rd5, [kq_k_biases];
	ld.param.u64 	%rd6, [kq_v_q];
	ld.param.u64 	%rd7, [kq_v_scales];
	ld.param.u64 	%rd8, [kq_v_biases];
	ld.param.u32 	%r1, [kq_heads];
	ld.param.u32 	%r2, [kq_capacity];
	mov.u32 	%r4, %ctaid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	KQ_END;
	mov.u32 	%r5, %ctaid.y;
	setp.gt.u32 	%p1, %r5, 1;
	@%p1 bra 	KQ_END;
	ld.param.u64 	%rd24, [kq_cursor];
	cvta.to.global.u64 	%rd24, %rd24;
	ld.global.u32 	%r3, [%rd24];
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
	mov.u32 	%r11, kq_lo;
	mov.u32 	%r12, kq_hi;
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
	@%p7 bra 	KQ_END;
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
KQ_END:
	ret;
}

// kv_append_q4_cursor_f32(k_new, v_new, k_q, k_sb, v_q, v_sb, kv_heads, capacity, cursor): one decode
// token's K and V rows ([kv_heads, 128] each) quantized into the affine q4 affine KV cache at the position cursor[0] (a device word, so one captured graph serves every position):
// two groups of 64 per 128-wide row, row kv_head * capacity + pos % capacity (a ring once pos
// passes the capacity). A row is 16 words of nibbles (element t at word t / 8, bits 4 (t % 8))
// in k_q / v_q, and two words in k_sb / v_sb (group g: bf16 scale in the low half, bf16 bias in
// the high half): 72 bytes per head and position. Grid (kv_heads, 2): y 0 is K, 1 is V; block
// 128, thread t element t, group t / 64 (two warps). The quantizer is kv_append_q8_f32's with
// 15 levels: lo = min, hi = max over the group (a NaN element counts as neither), bias =
// bf16(lo), scale = bf16(max((hi - lo) / 15, 2^-126)), both rounded to nearest even (NaN to
// 0x7fc0); q = round half away from zero of (w - bias) / scale, clamped to 0..15, NaN and
// v <= 0 to 0. Eight lanes' nibbles are OR-ed into one word by butterfly shuffles. A block
// past kv_heads, or a y past 1, returns at once.
.visible .entry kv_append_q4_cursor_f32(
	.param .u64 kc4_k_new,
	.param .u64 kc4_v_new,
	.param .u64 kc4_k_q,
	.param .u64 kc4_k_sb,
	.param .u64 kc4_v_q,
	.param .u64 kc4_v_sb,
	.param .u32 kc4_heads,
	.param .u32 kc4_capacity,
	.param .u64 kc4_cursor
)
{
	.reg .pred 	%p<8>;
	.reg .b32 	%r<40>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<24>;
	.shared .align 4 .f32 kc4_lo[4];
	.shared .align 4 .f32 kc4_hi[4];

	ld.param.u64 	%rd1, [kc4_k_new];
	ld.param.u64 	%rd2, [kc4_v_new];
	ld.param.u64 	%rd3, [kc4_k_q];
	ld.param.u64 	%rd4, [kc4_k_sb];
	ld.param.u64 	%rd5, [kc4_v_q];
	ld.param.u64 	%rd6, [kc4_v_sb];
	ld.param.u32 	%r1, [kc4_heads];
	ld.param.u32 	%r2, [kc4_capacity];
	mov.u32 	%r4, %ctaid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	KC4_END;
	mov.u32 	%r5, %ctaid.y;
	setp.gt.u32 	%p1, %r5, 1;
	@%p1 bra 	KC4_END;
	ld.param.u64 	%rd20, [kc4_cursor];
	cvta.to.global.u64 	%rd20, %rd20;
	ld.global.u32 	%r3, [%rd20];
	setp.ne.u32 	%p2, %r5, 0;
	selp.b64 	%rd9, %rd2, %rd1, %p2;
	selp.b64 	%rd10, %rd5, %rd3, %p2;
	selp.b64 	%rd11, %rd6, %rd4, %p2;
	cvta.to.global.u64 	%rd9, %rd9;
	cvta.to.global.u64 	%rd10, %rd10;
	cvta.to.global.u64 	%rd11, %rd11;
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
	mov.u32 	%r11, kc4_lo;
	mov.u32 	%r12, kc4_hi;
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
	// scale = bf16(max((hi - lo) / 15, 2^-126)), bias = bf16(lo).
	sub.f32 	%f9, %f7, %f5;
	div.rn.f32 	%f9, %f9, 0f41700000;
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
	// q = round half away of (w - bias) / scale, clamped to 0..15; NaN and v <= 0 to 0.
	sub.f32 	%f12, %f1, %f11;
	div.rn.f32 	%f12, %f12, %f10;
	cvt.rzi.f32.f32 	%f13, %f12;
	sub.f32 	%f14, %f12, %f13;
	setp.ge.f32 	%p5, %f14, 0f3F000000;
	add.f32 	%f15, %f13, 0f3F800000;
	selp.f32 	%f13, %f15, %f13, %p5;
	min.f32 	%f13, %f13, 0f41700000;
	setp.gt.f32 	%p6, %f12, 0f00000000;
	selp.f32 	%f13, %f13, 0f00000000, %p6;
	cvt.rzi.u32.f32 	%r25, %f13;
	// eight lanes' nibbles OR-ed into one word: q << 4 (t % 8), butterflies 1, 2, 4.
	and.b32 	%r26, %r6, 7;
	shl.b32 	%r26, %r26, 2;
	shl.b32 	%r25, %r25, %r26;
	shfl.sync.bfly.b32 	%r27, %r25, 1, 31, -1;
	or.b32 	%r25, %r25, %r27;
	shfl.sync.bfly.b32 	%r27, %r25, 2, 31, -1;
	or.b32 	%r25, %r25, %r27;
	shfl.sync.bfly.b32 	%r27, %r25, 4, 31, -1;
	or.b32 	%r25, %r25, %r27;
	// row = head * capacity + pos % capacity: word row * 16 + t / 8, sb word row * 2 + group.
	rem.u32 	%r28, %r3, %r2;
	mul.wide.u32 	%rd15, %r4, %r2;
	cvt.u64.u32 	%rd16, %r28;
	add.s64 	%rd15, %rd15, %rd16;
	and.b32 	%r29, %r6, 7;
	setp.ne.u32 	%p7, %r29, 0;
	@%p7 bra 	KC4_SB;
	shl.b64 	%rd17, %rd15, 4;
	shr.u32 	%r30, %r6, 3;
	cvt.u64.u32 	%rd18, %r30;
	add.s64 	%rd17, %rd17, %rd18;
	shl.b64 	%rd17, %rd17, 2;
	add.s64 	%rd19, %rd10, %rd17;
	st.global.u32 	[%rd19], %r25;
KC4_SB:
	and.b32 	%r31, %r6, 63;
	setp.ne.u32 	%p7, %r31, 0;
	@%p7 bra 	KC4_END;
	shl.b64 	%rd21, %rd15, 1;
	cvt.u64.u32 	%rd22, %r9;
	add.s64 	%rd21, %rd21, %rd22;
	shl.b64 	%rd21, %rd21, 2;
	add.s64 	%rd23, %rd11, %rd21;
	shl.b32 	%r32, %r22, 16;
	or.b32 	%r32, %r32, %r20;
	st.global.u32 	[%rd23], %r32;
KC4_END:
	ret;
}

// rel_clip_table_cursor_f32(r, scale, proj, out, heads, d_rel, range, clip, taus, tau_len,
// cursor): rel_clip_table_f32 (Phase 4) line for line, tau read from the host-computed table
// taus[min(cursor[0], tau_len - 1)] (log_scale_tau of each position, in f64 and rounded once)
// instead of a parameter, so one captured graph serves every position.
.visible .entry rel_clip_table_cursor_f32(
	.param .u64 rc_r,
	.param .u64 rc_scale,
	.param .u64 rc_proj,
	.param .u64 rc_out,
	.param .u32 rc_heads,
	.param .u32 rc_d_rel,
	.param .u32 rc_range,
	.param .f32 rc_clip,
	.param .u64 rc_taus,
	.param .u32 rc_tau_len,
	.param .u64 rc_cursor
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<12>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<18>;

	ld.param.u64 	%rd1, [rc_r];
	ld.param.u64 	%rd2, [rc_scale];
	ld.param.u64 	%rd3, [rc_proj];
	ld.param.u64 	%rd4, [rc_out];
	ld.param.u32 	%r1, [rc_heads];
	ld.param.u32 	%r2, [rc_d_rel];
	ld.param.u32 	%r3, [rc_range];
	ld.param.f32 	%f1, [rc_clip];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	mov.u32 	%r4, %ctaid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	RC_END;
	// tau = taus[min(cursor[0], tau_len - 1)] (the host refuses tau_len 0).
	ld.param.u64 	%rd14, [rc_taus];
	cvta.to.global.u64 	%rd14, %rd14;
	ld.param.u64 	%rd15, [rc_cursor];
	cvta.to.global.u64 	%rd15, %rd15;
	ld.param.u32 	%r9, [rc_tau_len];
	ld.global.u32 	%r10, [%rd15];
	sub.u32 	%r9, %r9, 1;
	min.u32 	%r10, %r10, %r9;
	mul.wide.u32 	%rd13, %r10, 4;
	add.s64 	%rd13, %rd14, %rd13;
	ld.global.f32 	%f2, [%rd13];
	mov.u32 	%r5, %tid.x;
	mov.u32 	%r6, %ntid.x;
	mul.wide.u32 	%rd5, %r4, %r2;
	shl.b64 	%rd5, %rd5, 2;
	add.s64 	%rd6, %rd1, %rd5;
	add.s64 	%rd7, %rd2, %rd5;
	mov.f32 	%f3, 0f00000000;
	mov.u32 	%r7, 0;
RC_NORM:
	setp.ge.u32 	%p2, %r7, %r2;
	@%p2 bra 	RC_NORM_DONE;
	mul.wide.u32 	%rd8, %r7, 4;
	add.s64 	%rd9, %rd6, %rd8;
	ld.global.f32 	%f4, [%rd9];
	add.s64 	%rd10, %rd7, %rd8;
	ld.global.f32 	%f5, [%rd10];
	mul.f32 	%f4, %f4, %f5;
	fma.rn.f32 	%f3, %f4, %f4, %f3;
	add.u32 	%r7, %r7, 1;
	bra 	RC_NORM;
RC_NORM_DONE:
	mov.f32 	%f6, 0f3F800000;
	setp.gt.f32 	%p3, %f1, 0f00000000;
	@!%p3 bra 	RC_FACTOR;
	sqrt.rn.f32 	%f3, %f3;
	add.f32 	%f3, %f3, 0f358637BD;
	div.rn.f32 	%f6, %f1, %f3;
	min.f32 	%f6, %f6, 0f3F800000;
RC_FACTOR:
	mul.wide.u32 	%rd11, %r4, %r3;
	shl.b64 	%rd11, %rd11, 2;
	add.s64 	%rd11, %rd4, %rd11;
	mov.u32 	%r8, %r5;
RC_LOOP:
	setp.ge.u32 	%p2, %r8, %r3;
	@%p2 bra 	RC_END;
	mov.f32 	%f7, 0f00000000;
	mov.u32 	%r7, 0;
RC_SUM:
	setp.ge.u32 	%p1, %r7, %r2;
	@%p1 bra 	RC_STORE;
	mul.wide.u32 	%rd8, %r7, 4;
	add.s64 	%rd9, %rd6, %rd8;
	ld.global.f32 	%f4, [%rd9];
	add.s64 	%rd10, %rd7, %rd8;
	ld.global.f32 	%f5, [%rd10];
	mul.f32 	%f4, %f4, %f5;
	mul.f32 	%f4, %f4, %f6;
	mul.f32 	%f4, %f4, %f2;
	mul.wide.u32 	%rd12, %r7, %r3;
	cvt.u64.u32 	%rd13, %r8;
	add.s64 	%rd12, %rd12, %rd13;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd12, %rd3, %rd12;
	ld.global.f32 	%f8, [%rd12];
	fma.rn.f32 	%f7, %f4, %f8, %f7;
	add.u32 	%r7, %r7, 1;
	bra 	RC_SUM;
RC_STORE:
	mul.wide.u32 	%rd14, %r8, 4;
	add.s64 	%rd14, %rd11, %rd14;
	st.global.f32 	[%rd14], %f7;
	add.u32 	%r8, %r8, %r6;
	bra 	RC_LOOP;
RC_END:
	ret;
}

// rel_attn_decode_q8_splitk_cursor_f32(q, k_q, k_scales, k_biases, v_q, v_scales, v_biases,
// rel, part_m, part_l, part_acc, cursor, heads, group, capacity, distances, window, splits,
// scale): rel_attn_decode_q8_splitk_f32 (Phase 3) line for line, seq_len read from the device
// word cursor[1], so one captured graph attends at every position.
.visible .entry rel_attn_decode_q8_splitk_cursor_f32(
	.param .u64 c8_q,
	.param .u64 c8_k_q,
	.param .u64 c8_k_scales,
	.param .u64 c8_k_biases,
	.param .u64 c8_v_q,
	.param .u64 c8_v_scales,
	.param .u64 c8_v_biases,
	.param .u64 c8_rel,
	.param .u64 c8_part_m,
	.param .u64 c8_part_l,
	.param .u64 c8_part_acc,
	.param .u64 c8_cursor,
	.param .u32 c8_heads,
	.param .u32 c8_group,
	.param .u32 c8_capacity,
	.param .u32 c8_distances,
	.param .u32 c8_window,
	.param .u32 c8_splits,
	.param .f32 c8_scale
)
{
	.reg .pred 	%p<12>;
	.reg .b16 	%rs<8>;
	.reg .b32 	%r<64>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<48>;
	// eight warps times 128 dims of partial sums, one per thread lane
	.shared .align 16 .f32 c8_acc[1024];
	.shared .align 4 .f32 c8_m[8];
	.shared .align 4 .f32 c8_l[8];

	ld.param.u64 	%rd1, [c8_q];
	ld.param.u64 	%rd2, [c8_k_q];
	ld.param.u64 	%rd3, [c8_k_scales];
	ld.param.u64 	%rd4, [c8_k_biases];
	ld.param.u64 	%rd5, [c8_v_q];
	ld.param.u64 	%rd6, [c8_v_scales];
	ld.param.u64 	%rd7, [c8_v_biases];
	ld.param.u64 	%rd8, [c8_rel];
	ld.param.u64 	%rd9, [c8_part_m];
	ld.param.u64 	%rd10, [c8_part_l];
	ld.param.u64 	%rd11, [c8_part_acc];
	ld.param.u32 	%r1, [c8_heads];
	ld.param.u32 	%r2, [c8_group];
	ld.param.u64 	%rd40, [c8_cursor];
	cvta.to.global.u64 	%rd40, %rd40;
	ld.global.u32 	%r3, [%rd40+4];
	ld.param.u32 	%r4, [c8_capacity];
	ld.param.u32 	%r5, [c8_distances];
	ld.param.u32 	%r40, [c8_window];
	ld.param.u32 	%r41, [c8_splits];
	ld.param.f32 	%f1, [c8_scale];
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
	@%p1 bra 	C8_END;
	mov.u32 	%r42, %ctaid.y;
	setp.ge.u32 	%p1, %r42, %r41;
	@%p1 bra 	C8_END;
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
C8_LOOP:
	setp.ge.u32 	%p2, %r14, %r47;
	@%p2 bra 	C8_DONE;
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
	@%p3 bra 	C8_BIAS_DONE;
	mul.wide.u32 	%rd26, %r19, 4;
	add.s64 	%rd27, %rd15, %rd26;
	ld.global.f32 	%f22, [%rd27];
C8_BIAS_DONE:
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
	bra 	C8_LOOP;
C8_DONE:
	// each warp's (m, l) and its 128 partial sums to shared memory.
	mov.u32 	%r24, c8_acc;
	mov.u32 	%r25, c8_m;
	mov.u32 	%r26, c8_l;
	shl.b32 	%r27, %r7, 4;
	add.u32 	%r27, %r24, %r27;
	st.shared.v4.f32 	[%r27], {%f12, %f13, %f14, %f15};
	setp.ne.u32 	%p4, %r8, 0;
	@%p4 bra 	C8_STORED;
	shl.b32 	%r28, %r9, 2;
	add.u32 	%r29, %r25, %r28;
	st.shared.f32 	[%r29], %f10;
	add.u32 	%r30, %r26, %r28;
	st.shared.f32 	[%r30], %f11;
C8_STORED:
	bar.sync 	0;
	setp.ge.u32 	%p5, %r7, 128;
	@%p5 bra 	C8_END;
	// M = max over the warps; an empty piece keeps -inf and exponentiates against 0.
	mov.f32 	%f31, 0fFF800000;
	mov.u32 	%r31, 0;
C8_MAX:
	setp.ge.u32 	%p6, %r31, 8;
	@%p6 bra 	C8_MAX_DONE;
	shl.b32 	%r32, %r31, 2;
	add.u32 	%r32, %r25, %r32;
	ld.shared.f32 	%f32, [%r32];
	max.f32 	%f31, %f31, %f32;
	add.u32 	%r31, %r31, 1;
	bra 	C8_MAX;
C8_MAX_DONE:
	setp.eq.f32 	%p9, %f31, 0fFF800000;
	selp.f32 	%f33, 0f00000000, %f31, %p9;
	mov.f32 	%f34, 0f00000000;
	mov.f32 	%f35, 0f00000000;
	mov.u32 	%r31, 0;
C8_MERGE:
	setp.ge.u32 	%p6, %r31, 8;
	@%p6 bra 	C8_MERGE_DONE;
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
	bra 	C8_MERGE;
C8_MERGE_DONE:
	// the partial of (head, split): acc at ((head * splits + split) * 128 + t).
	mad.lo.u32 	%r36, %r6, %r41, %r42;
	shl.b32 	%r37, %r36, 7;
	add.u32 	%r37, %r37, %r7;
	mul.wide.u32 	%rd31, %r37, 4;
	add.s64 	%rd32, %rd11, %rd31;
	st.global.f32 	[%rd32], %f35;
	setp.ne.u32 	%p10, %r7, 0;
	@%p10 bra 	C8_END;
	mul.wide.u32 	%rd33, %r36, 4;
	add.s64 	%rd34, %rd9, %rd33;
	st.global.f32 	[%rd34], %f31;
	add.s64 	%rd35, %rd10, %rd33;
	st.global.f32 	[%rd35], %f34;
C8_END:
	ret;
}

// rel_attn_decode_q4_splitk_cursor_f32(q, k_q, k_sb, v_q, v_sb, rel, part_m, part_l, part_acc, cursor, heads, group,
// capacity, distances, window, splits, scale): rel_attn_decode_q8_splitk_f32 (Phase 3) over
// the affine q4 affine KV cache (kv_append_q4_f32's layout: per row 16 words of nibbles and two
// scale-and-bias words), stage two being Phase 3's rel_attn_splitk_merge_f32 unchanged. Lane l
// holds dims 4 l .. 4 l + 3: the 16 bits at 16 (l % 2) of word l / 2, scale group l / 16; k_d =
// scale * nibble + bias. Everything else (the attended range, the pieces, the relative bias,
// the eight-warp online softmax, the partials) is the Phase 3 kernel's, line for line.
// The query's seq_len is the device word cursor[1], so one captured graph serves every
// position.
.visible .entry rel_attn_decode_q4_splitk_cursor_f32(
	.param .u64 c4_q,
	.param .u64 c4_k_q,
	.param .u64 c4_k_sb,
	.param .u64 c4_v_q,
	.param .u64 c4_v_sb,
	.param .u64 c4_rel,
	.param .u64 c4_part_m,
	.param .u64 c4_part_l,
	.param .u64 c4_part_acc,
	.param .u64 c4_cursor,
	.param .u32 c4_heads,
	.param .u32 c4_group,
	.param .u32 c4_capacity,
	.param .u32 c4_distances,
	.param .u32 c4_window,
	.param .u32 c4_splits,
	.param .f32 c4_scale
)
{
	.reg .pred 	%p<12>;
	.reg .b32 	%r<64>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<48>;
	// eight warps times 128 dims of partial sums, one per thread lane
	.shared .align 16 .f32 c4_acc[1024];
	.shared .align 4 .f32 c4_m[8];
	.shared .align 4 .f32 c4_l[8];

	ld.param.u64 	%rd1, [c4_q];
	ld.param.u64 	%rd2, [c4_k_q];
	ld.param.u64 	%rd3, [c4_k_sb];
	ld.param.u64 	%rd5, [c4_v_q];
	ld.param.u64 	%rd6, [c4_v_sb];
	ld.param.u64 	%rd8, [c4_rel];
	ld.param.u64 	%rd9, [c4_part_m];
	ld.param.u64 	%rd10, [c4_part_l];
	ld.param.u64 	%rd11, [c4_part_acc];
	ld.param.u32 	%r1, [c4_heads];
	ld.param.u32 	%r2, [c4_group];
	ld.param.u64 	%rd40, [c4_cursor];
	cvta.to.global.u64 	%rd40, %rd40;
	ld.global.u32 	%r3, [%rd40+4];
	ld.param.u32 	%r4, [c4_capacity];
	ld.param.u32 	%r5, [c4_distances];
	ld.param.u32 	%r40, [c4_window];
	ld.param.u32 	%r41, [c4_splits];
	ld.param.f32 	%f1, [c4_scale];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;
	cvta.to.global.u64 	%rd8, %rd8;
	cvta.to.global.u64 	%rd9, %rd9;
	cvta.to.global.u64 	%rd10, %rd10;
	cvta.to.global.u64 	%rd11, %rd11;
	mov.u32 	%r6, %ctaid.x;
	setp.ge.u32 	%p1, %r6, %r1;
	@%p1 bra 	C4_END;
	mov.u32 	%r42, %ctaid.y;
	setp.ge.u32 	%p1, %r42, %r41;
	@%p1 bra 	C4_END;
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
	shr.u32 	%r50, %r8, 1;
	cvt.u64.u32 	%rd18, %r50;
	// this lane's four nibbles start at bit 16 (lane % 2).
	and.b32 	%r51, %r8, 1;
	shl.b32 	%r51, %r51, 4;
	add.u32 	%r52, %r51, 4;
	add.u32 	%r53, %r51, 8;
	add.u32 	%r54, %r51, 12;
	sub.u32 	%r13, %r3, 1;
	mov.f32 	%f10, 0fFF800000;
	mov.f32 	%f11, 0f00000000;
	mov.f32 	%f12, 0f00000000;
	mov.f32 	%f13, 0f00000000;
	mov.f32 	%f14, 0f00000000;
	mov.f32 	%f15, 0f00000000;
	add.u32 	%r14, %r46, %r9;
C4_LOOP:
	setp.ge.u32 	%p2, %r14, %r47;
	@%p2 bra 	C4_DONE;
	// cache row of position p: kv_head * capacity + p % capacity.
	rem.u32 	%r48, %r14, %r4;
	cvt.u64.u32 	%rd19, %r48;
	add.s64 	%rd20, %rd16, %rd19;
	// word (row * 16 + lane / 2), scale-and-bias word (row * 2 + group).
	shl.b64 	%rd21, %rd20, 4;
	add.s64 	%rd21, %rd21, %rd18;
	shl.b64 	%rd21, %rd21, 2;
	shl.b64 	%rd22, %rd20, 1;
	add.s64 	%rd22, %rd22, %rd17;
	shl.b64 	%rd22, %rd22, 2;
	add.s64 	%rd23, %rd2, %rd21;
	ld.global.u32 	%r15, [%rd23];
	add.s64 	%rd24, %rd3, %rd22;
	ld.global.u32 	%r16, [%rd24];
	and.b32 	%r17, %r16, -65536;
	mov.b32 	%f17, %r17;
	shl.b32 	%r16, %r16, 16;
	mov.b32 	%f16, %r16;
	bfe.u32 	%r18, %r15, %r51, 4;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	mul.f32 	%f20, %f2, %f18;
	bfe.u32 	%r18, %r15, %r52, 4;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	fma.rn.f32 	%f20, %f3, %f18, %f20;
	bfe.u32 	%r18, %r15, %r53, 4;
	cvt.rn.f32.u32 	%f18, %r18;
	fma.rn.f32 	%f18, %f16, %f18, %f17;
	fma.rn.f32 	%f20, %f4, %f18, %f20;
	bfe.u32 	%r18, %r15, %r54, 4;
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
	@%p3 bra 	C4_BIAS_DONE;
	mul.wide.u32 	%rd26, %r19, 4;
	add.s64 	%rd27, %rd15, %rd26;
	ld.global.f32 	%f22, [%rd27];
C4_BIAS_DONE:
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
	ld.global.u32 	%r21, [%rd29];
	and.b32 	%r22, %r21, -65536;
	mov.b32 	%f27, %r22;
	shl.b32 	%r21, %r21, 16;
	mov.b32 	%f26, %r21;
	bfe.u32 	%r23, %r20, %r51, 4;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f12, %f12, %f24, %f28;
	bfe.u32 	%r23, %r20, %r52, 4;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f13, %f13, %f24, %f28;
	bfe.u32 	%r23, %r20, %r53, 4;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f14, %f14, %f24, %f28;
	bfe.u32 	%r23, %r20, %r54, 4;
	cvt.rn.f32.u32 	%f28, %r23;
	fma.rn.f32 	%f28, %f26, %f28, %f27;
	mul.f32 	%f28, %f28, %f25;
	fma.rn.f32 	%f15, %f15, %f24, %f28;
	add.u32 	%r14, %r14, 8;
	bra 	C4_LOOP;
C4_DONE:
	// each warp's (m, l) and its 128 partial sums to shared memory.
	mov.u32 	%r24, c4_acc;
	mov.u32 	%r25, c4_m;
	mov.u32 	%r26, c4_l;
	shl.b32 	%r27, %r7, 4;
	add.u32 	%r27, %r24, %r27;
	st.shared.v4.f32 	[%r27], {%f12, %f13, %f14, %f15};
	setp.ne.u32 	%p4, %r8, 0;
	@%p4 bra 	C4_STORED;
	shl.b32 	%r28, %r9, 2;
	add.u32 	%r29, %r25, %r28;
	st.shared.f32 	[%r29], %f10;
	add.u32 	%r30, %r26, %r28;
	st.shared.f32 	[%r30], %f11;
C4_STORED:
	bar.sync 	0;
	setp.ge.u32 	%p5, %r7, 128;
	@%p5 bra 	C4_END;
	// M = max over the warps; an empty piece keeps -inf and exponentiates against 0.
	mov.f32 	%f31, 0fFF800000;
	mov.u32 	%r31, 0;
C4_MAX:
	setp.ge.u32 	%p6, %r31, 8;
	@%p6 bra 	C4_MAX_DONE;
	shl.b32 	%r32, %r31, 2;
	add.u32 	%r32, %r25, %r32;
	ld.shared.f32 	%f32, [%r32];
	max.f32 	%f31, %f31, %f32;
	add.u32 	%r31, %r31, 1;
	bra 	C4_MAX;
C4_MAX_DONE:
	setp.eq.f32 	%p9, %f31, 0fFF800000;
	selp.f32 	%f33, 0f00000000, %f31, %p9;
	mov.f32 	%f34, 0f00000000;
	mov.f32 	%f35, 0f00000000;
	mov.u32 	%r31, 0;
C4_MERGE:
	setp.ge.u32 	%p6, %r31, 8;
	@%p6 bra 	C4_MERGE_DONE;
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
	bra 	C4_MERGE;
C4_MERGE_DONE:
	// the partial of (head, split): acc at ((head * splits + split) * 128 + t).
	mad.lo.u32 	%r36, %r6, %r41, %r42;
	shl.b32 	%r37, %r36, 7;
	add.u32 	%r37, %r37, %r7;
	mul.wide.u32 	%rd31, %r37, 4;
	add.s64 	%rd32, %rd11, %rd31;
	st.global.f32 	[%rd32], %f35;
	setp.ne.u32 	%p10, %r7, 0;
	@%p10 bra 	C4_END;
	mul.wide.u32 	%rd33, %r36, 4;
	add.s64 	%rd34, %rd9, %rd33;
	st.global.f32 	[%rd34], %f31;
	add.s64 	%rd35, %rd10, %rd33;
	st.global.f32 	[%rd35], %f34;
C4_END:
	ret;
}

// tau_scale_cursor_f32(x, n, taus, tau_len, cursor): x[i] *= taus[min(cursor[0], tau_len -
// 1)] in place, the global layers' log scaling of the clipped query (head_rmsnorm_rope_f32's
// tau, applied after it with tau 1: its last step is the same single product), at the
// position the cursor holds. One thread per element (block 256).
.visible .entry tau_scale_cursor_f32(
	.param .u64 ts_x,
	.param .u32 ts_n,
	.param .u64 ts_taus,
	.param .u32 ts_tau_len,
	.param .u64 ts_cursor
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<12>;
	.reg .f32 	%f<4>;
	.reg .b64 	%rd<10>;

	ld.param.u64 	%rd1, [ts_x];
	ld.param.u32 	%r1, [ts_n];
	ld.param.u64 	%rd2, [ts_taus];
	ld.param.u32 	%r2, [ts_tau_len];
	ld.param.u64 	%rd3, [ts_cursor];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.u32 	%r6, %r3, %r4, %r5;
	setp.ge.u32 	%p1, %r6, %r1;
	@%p1 bra 	TS_END;
	ld.global.u32 	%r7, [%rd3];
	sub.u32 	%r8, %r2, 1;
	min.u32 	%r7, %r7, %r8;
	mul.wide.u32 	%rd4, %r7, 4;
	add.s64 	%rd5, %rd2, %rd4;
	ld.global.f32 	%f1, [%rd5];
	mul.wide.u32 	%rd6, %r6, 4;
	add.s64 	%rd7, %rd1, %rd6;
	ld.global.f32 	%f2, [%rd7];
	mul.f32 	%f2, %f2, %f1;
	st.global.f32 	[%rd7], %f2;
TS_END:
	ret;
}
";
