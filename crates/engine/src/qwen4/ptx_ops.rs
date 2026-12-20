//! Direct CUDA PTX 7.8 (`sm_80`) kernels for **`Qwen4-35B-A3B`** (`qwen4exp`)
//! architectural operations: `F32` GEMV, `IQ4_NL` embeddings, 4-stream
//! Hyper-Connections, `blk.1` PLE Engram gating & dilated causal `conv1d`,
//! GDN sigmoid-gated normalization, QSA block-pooled lightning indexer &
//! gated sparse GQA, MoE SwiGLU/shared-expert combine, and `FWHT_512`.
//!
//! Zero C++, zero `nvcc`, pure safe Rust.
#![forbid(unsafe_code)]

use core::ffi::CStr;

/// NUL-terminated PTX source for [`crate::qwen4::cuda::QWEN4_OPS_PTX`].
pub const TEXT: &CStr = cr"//
// Qwen4-35B-A3B (qwen4exp) core architecture kernels (PTX ISA 7.8, sm_80+).
//
.version 7.8
.target sm_80
.address_size 64

// 1) q4_f32_gemv_f32(w, x, y, rows, cols)
//    One warp per output row. grid = (rows, 1, 1), block = (32, 1, 1).
.visible .entry q4_f32_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_y,
	.param .u32 p_rows,
	.param .u32 p_cols
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<8>;
	.reg .f32 	%f<6>;
	.reg .b64 	%rd<10>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_x];
	ld.param.u64 	%rd3, [p_y];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %tid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	F32G_EXIT;

	mul.wide.u32 	%rd4, %r3, %r2;
	shl.b64 	%rd4, %rd4, 2;
	add.s64 	%rd5, %rd1, %rd4;

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r5, %r4;
F32G_LOOP:
	setp.ge.u32 	%p2, %r5, %r2;
	@%p2 bra 	F32G_REDUCE;
	mul.wide.u32 	%rd6, %r5, 4;
	add.s64 	%rd7, %rd5, %rd6;
	ld.global.f32 	%f2, [%rd7];
	add.s64 	%rd8, %rd2, %rd6;
	ld.global.f32 	%f3, [%rd8];
	fma.rn.f32 	%f1, %f2, %f3, %f1;
	add.u32 	%r5, %r5, 32;
	bra 	F32G_LOOP;
F32G_REDUCE:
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

	setp.ne.u32 	%p2, %r4, 0;
	@%p2 bra 	F32G_EXIT;
	mul.wide.u32 	%rd9, %r3, 4;
	add.s64 	%rd9, %rd3, %rd9;
	st.global.f32 	[%rd9], %f1;
F32G_EXIT:
	ret;
}

// 2) q4_embed_iq4nl_f32(w_iq4nl, tok_ids, out, kvalues_i8, vocab, hidden, batch)
//    grid = (hidden / 32, batch, 1), block = (32, 1, 1).
.visible .entry q4_embed_iq4nl_f32(
	.param .u64 p_w,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u64 p_lut,
	.param .u32 p_vocab,
	.param .u32 p_hidden,
	.param .u32 p_batch
)
{
	.reg .pred 	%p<4>;
	.reg .b16 	%h<2>;
	.reg .b32 	%r<16>;
	.reg .s32 	%rs<4>;
	.reg .f32 	%f<6>;
	.reg .b64 	%rd<14>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_ids];
	ld.param.u64 	%rd3, [p_out];
	ld.param.u64 	%rd4, [p_lut];
	ld.param.u32 	%r1, [p_vocab];
	ld.param.u32 	%r2, [p_hidden];
	ld.param.u32 	%r3, [p_batch];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r4, %ctaid.x; // block idx within row
	mov.u32 	%r5, %ctaid.y; // batch idx
	mov.u32 	%r6, %tid.x;   // 0..31
	setp.ge.u32 	%p1, %r5, %r3;
	@%p1 bra 	EMBNL_EXIT;
	shr.u32 	%r7, %r2, 5;   // blocks_per_row = hidden / 32
	setp.ge.u32 	%p1, %r4, %r7;
	@%p1 bra 	EMBNL_EXIT;

	mul.wide.u32 	%rd5, %r5, 4;
	add.s64 	%rd5, %rd2, %rd5;
	ld.global.u32 	%r8, [%rd5];
	setp.ge.u32 	%p2, %r8, %r1;
	@%p2 mov.u32 	%r8, 0;

	// block_byte_off = (tok * blocks_per_row + blk) * 18
	mul.wide.u32 	%rd6, %r8, %r7;
	cvt.u64.u32 	%rd7, %r4;
	add.u64 	%rd6, %rd6, %rd7;
	mul.lo.u64 	%rd6, %rd6, 18;
	add.s64 	%rd8, %rd1, %rd6;

	// d = f16_to_f32(*(u16*)blk)
	ld.global.u8 	%r9, [%rd8 + 0];
	ld.global.u8 	%r10, [%rd8 + 1];
	shl.b32 	%r10, %r10, 8;
	or.b32 	%r9, %r9, %r10;
	cvt.u16.u32 	%h1, %r9;
	cvt.f32.f16 	%f1, %h1;

	// nibble lookup: tid < 16 -> qs[tid] & 0xF; tid >= 16 -> qs[tid - 16] >> 4
	and.b32 	%r11, %r6, 15;
	add.u32 	%r12, %r11, 2;
	cvt.u64.u32 	%rd9, %r12;
	add.s64 	%rd10, %rd8, %rd9;
	ld.global.u8 	%r13, [%rd10];
	setp.ge.u32 	%p3, %r6, 16;
	shr.u32 	%r14, %r13, 4;
	and.b32 	%r13, %r13, 15;
	selp.u32 	%r15, %r14, %r13, %p3;

	cvt.u64.u32 	%rd11, %r15;
	add.s64 	%rd12, %rd4, %rd11;
	ld.global.s8 	%rs1, [%rd12];
	cvt.rn.f32.s32 	%f2, %rs1;
	mul.f32 	%f3, %f1, %f2;

	// out[(b * hidden) + blk * 32 + tid]
	mul.wide.u32 	%rd13, %r5, %r2;
	shl.b32 	%r11, %r4, 5;
	add.u32 	%r11, %r11, %r6;
	cvt.u64.u32 	%rd11, %r11;
	add.u64 	%rd13, %rd13, %rd11;
	shl.b64 	%rd13, %rd13, 2;
	add.s64 	%rd13, %rd3, %rd13;
	st.global.f32 	[%rd13], %f3;
EMBNL_EXIT:
	ret;
}

// 3) q4_hc_init_f32(tok_emb, res_hc, hidden, hc)
//    grid = (ceil(hidden*hc / 256), 1, 1), block = (256, 1, 1).
.visible .entry q4_hc_init_f32(
	.param .u64 p_emb,
	.param .u64 p_res,
	.param .u32 p_hidden,
	.param .u32 p_hc
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<8>;
	.reg .f32 	%f<2>;
	.reg .b64 	%rd<6>;

	ld.param.u64 	%rd1, [p_emb];
	ld.param.u64 	%rd2, [p_res];
	ld.param.u32 	%r1, [p_hidden];
	ld.param.u32 	%r2, [p_hc];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.u32 	%r6, %r3, %r4, %r5;
	mul.lo.u32 	%r7, %r1, %r2;
	setp.ge.u32 	%p1, %r6, %r7;
	@%p1 bra 	HCI_EXIT;

	rem.u32 	%r7, %r6, %r1;
	mul.wide.u32 	%rd3, %r7, 4;
	add.s64 	%rd4, %rd1, %rd3;
	ld.global.f32 	%f1, [%rd4];
	mul.wide.u32 	%rd5, %r6, 4;
	add.s64 	%rd5, %rd2, %rd5;
	st.global.f32 	[%rd5], %f1;
HCI_EXIT:
	ret;
}

// 4) q4_hc_norm_f32(res_hc, w_norm, xn, hidden, hc, eps)
//    Grouped per-stream RMSNorm: grid = (hc, 1, 1), block = (256, 1, 1).
.visible .entry q4_hc_norm_f32(
	.param .u64 p_in,
	.param .u64 p_w,
	.param .u64 p_out,
	.param .u32 p_hidden,
	.param .u32 p_hc,
	.param .f32 p_eps
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<12>;
	.reg .f32 	%f<10>;
	.reg .b64 	%rd<12>;
	.shared .align 4 .f32 s_w[8];

	ld.param.u64 	%rd1, [p_in];
	ld.param.u64 	%rd2, [p_w];
	ld.param.u64 	%rd3, [p_out];
	ld.param.u32 	%r1, [p_hidden];
	ld.param.u32 	%r2, [p_hc];
	ld.param.f32 	%f1, [p_eps];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r3, %ctaid.x; // stream c
	mov.u32 	%r4, %tid.x;   // 0..255
	setp.ge.u32 	%p1, %r3, %r2;
	@%p1 bra 	HCN_EXIT;

	mul.wide.u32 	%rd4, %r3, %r1;
	shl.b64 	%rd4, %rd4, 2;
	add.s64 	%rd5, %rd1, %rd4;
	add.s64 	%rd6, %rd2, %rd4;
	add.s64 	%rd7, %rd3, %rd4;

	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r5, %r4;
HCN_SUM:
	setp.ge.u32 	%p2, %r5, %r1;
	@%p2 bra 	HCN_SUM_DONE;
	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd9, %rd5, %rd8;
	ld.global.f32 	%f3, [%rd9];
	fma.rn.f32 	%f2, %f3, %f3, %f2;
	add.u32 	%r5, %r5, 256;
	bra 	HCN_SUM;
HCN_SUM_DONE:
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

	and.b32 	%r6, %r4, 31;
	shr.u32 	%r7, %r4, 5;
	mov.u32 	%r8, s_w;
	shl.b32 	%r9, %r7, 2;
	add.u32 	%r9, %r8, %r9;
	setp.eq.u32 	%p2, %r6, 0;
	@%p2 st.shared.f32 	[%r9], %f2;
	bar.sync 	0;

	ld.shared.f32 	%f4, [%r8 + 0];
	ld.shared.f32 	%f5, [%r8 + 4];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r8 + 8];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r8 + 12];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r8 + 16];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r8 + 20];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r8 + 24];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r8 + 28];
	add.f32 	%f4, %f4, %f5;

	cvt.rn.f32.u32 	%f6, %r1;
	rcp.rn.f32 	%f6, %f6;
	fma.rn.f32 	%f4, %f4, %f6, %f1;
	sqrt.rn.f32 	%f4, %f4;
	rcp.rn.f32 	%f7, %f4;

	mov.u32 	%r5, %r4;
HCN_WR:
	setp.ge.u32 	%p3, %r5, %r1;
	@%p3 bra 	HCN_EXIT;
	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd9, %rd5, %rd8;
	ld.global.f32 	%f3, [%rd9];
	add.s64 	%rd10, %rd6, %rd8;
	ld.global.f32 	%f8, [%rd10];
	mul.f32 	%f9, %f3, %f7;
	mul.f32 	%f9, %f9, %f8;
	add.s64 	%rd11, %rd7, %rd8;
	st.global.f32 	[%rd11], %f9;
	add.u32 	%r5, %r5, 256;
	bra 	HCN_WR;
HCN_EXIT:
	ret;
}

// 5) q4_hc_split_silu_f32(lo_inj, lo_out, inj_out, lo_dim, hc, inv_hc)
//    Splits merged [lo_dim | hc] vector: lo_out = silu(lo * inv_hc),
//    inj_out = inj * inv_hc (skipped if hc == 0).
.visible .entry q4_hc_split_silu_f32(
	.param .u64 p_in,
	.param .u64 p_lo,
	.param .u64 p_inj,
	.param .u32 p_lo_dim,
	.param .u32 p_hc,
	.param .f32 p_inv_hc
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<8>;
	.reg .f32 	%f<8>;
	.reg .b64 	%rd<8>;

	ld.param.u64 	%rd1, [p_in];
	ld.param.u64 	%rd2, [p_lo];
	ld.param.u64 	%rd3, [p_inj];
	ld.param.u32 	%r1, [p_lo_dim];
	ld.param.u32 	%r2, [p_hc];
	ld.param.f32 	%f1, [p_inv_hc];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.u32 	%r6, %r3, %r4, %r5;
	add.u32 	%r7, %r1, %r2;
	setp.ge.u32 	%p1, %r6, %r7;
	@%p1 bra 	HCS_EXIT;

	mul.wide.u32 	%rd4, %r6, 4;
	add.s64 	%rd5, %rd1, %rd4;
	ld.global.f32 	%f2, [%rd5];
	mul.f32 	%f2, %f2, %f1;

	setp.lt.u32 	%p2, %r6, %r1;
	@%p2 bra 	HCS_LO;
	sub.u32 	%r7, %r6, %r1;
	mul.wide.u32 	%rd6, %r7, 4;
	add.s64 	%rd7, %rd3, %rd6;
	st.global.f32 	[%rd7], %f2;
	ret;
HCS_LO:
	neg.f32 	%f3, %f2;
	mul.f32 	%f3, %f3, 0f3FB8AA3B;
	max.f32 	%f3, %f3, 0fC2FE0000;
	min.f32 	%f3, %f3, 0f42FE0000;
	ex2.approx.f32 	%f4, %f3;
	add.f32 	%f4, %f4, 0f3F800000;
	rcp.rn.f32 	%f4, %f4;
	mul.f32 	%f5, %f2, %f4;
	add.s64 	%rd6, %rd2, %rd4;
	st.global.f32 	[%rd6], %f5;
HCS_EXIT:
	ret;
}

// 6) q4_hc_pre_gated_f32(xn, gate, mixed, hidden, hc, inv_hc)
//    mixed[j] = inv_hc * sum_c xn[c*hidden + j] * sigmoid(gate[c*hidden + j]).
.visible .entry q4_hc_pre_gated_f32(
	.param .u64 p_xn,
	.param .u64 p_gate,
	.param .u64 p_out,
	.param .u32 p_hidden,
	.param .u32 p_hc,
	.param .f32 p_inv_hc
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<10>;
	.reg .f32 	%f<10>;
	.reg .b64 	%rd<10>;

	ld.param.u64 	%rd1, [p_xn];
	ld.param.u64 	%rd2, [p_gate];
	ld.param.u64 	%rd3, [p_out];
	ld.param.u32 	%r1, [p_hidden];
	ld.param.u32 	%r2, [p_hc];
	ld.param.f32 	%f1, [p_inv_hc];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.u32 	%r6, %r3, %r4, %r5;
	setp.ge.u32 	%p1, %r6, %r1;
	@%p1 bra 	HCP_EXIT;

	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r7, 0;
HCP_LOOP:
	setp.ge.u32 	%p2, %r7, %r2;
	@%p2 bra 	HCP_DONE;
	mad.lo.u32 	%r8, %r7, %r1, %r6;
	mul.wide.u32 	%rd4, %r8, 4;
	add.s64 	%rd5, %rd1, %rd4;
	ld.global.f32 	%f3, [%rd5];
	add.s64 	%rd6, %rd2, %rd4;
	ld.global.f32 	%f4, [%rd6];
	neg.f32 	%f5, %f4;
	mul.f32 	%f5, %f5, 0f3FB8AA3B;
	max.f32 	%f5, %f5, 0fC2FE0000;
	min.f32 	%f5, %f5, 0f42FE0000;
	ex2.approx.f32 	%f6, %f5;
	add.f32 	%f6, %f6, 0f3F800000;
	rcp.rn.f32 	%f6, %f6;
	fma.rn.f32 	%f2, %f3, %f6, %f2;
	add.u32 	%r7, %r7, 1;
	bra 	HCP_LOOP;
HCP_DONE:
	mul.f32 	%f2, %f2, %f1;
	mul.wide.u32 	%rd7, %r6, 4;
	add.s64 	%rd8, %rd3, %rd7;
	st.global.f32 	[%rd8], %f2;
HCP_EXIT:
	ret;
}

// 7) q4_hc_post_combine_f32(res_hc, block_out, inject, hidden, hc)
//    grid = (ceil(hidden/256), hc, 1), block = (256, 1, 1).
.visible .entry q4_hc_post_combine_f32(
	.param .u64 p_res,
	.param .u64 p_blk,
	.param .u64 p_inj,
	.param .u32 p_hidden,
	.param .u32 p_hc
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<9>;
	.reg .f32 	%f<8>;
	.reg .b64 	%rd<9>;

	ld.param.u64 	%rd1, [p_res];
	ld.param.u64 	%rd2, [p_blk];
	ld.param.u64 	%rd3, [p_inj];
	ld.param.u32 	%r1, [p_hidden];
	ld.param.u32 	%r2, [p_hc];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.u32 	%r6, %r3, %r4, %r5;
	mov.u32 	%r7, %ctaid.y;
	setp.ge.u32 	%p1, %r6, %r1;
	@%p1 bra 	HCC_EXIT;
	setp.ge.u32 	%p1, %r7, %r2;
	@%p1 bra 	HCC_EXIT;

	mul.wide.u32 	%rd4, %r7, 4;
	add.s64 	%rd5, %rd3, %rd4;
	ld.global.f32 	%f1, [%rd5];
	neg.f32 	%f2, %f1;
	mul.f32 	%f2, %f2, 0f3FB8AA3B;
	max.f32 	%f2, %f2, 0fC2FE0000;
	min.f32 	%f2, %f2, 0f42FE0000;
	ex2.approx.f32 	%f3, %f2;
	add.f32 	%f3, %f3, 0f3F800000;
	rcp.rn.f32 	%f3, %f3;
	add.f32 	%f3, %f3, %f3; // 2 * sigmoid(inject)

	mul.wide.u32 	%rd6, %r6, 4;
	add.s64 	%rd6, %rd2, %rd6;
	ld.global.f32 	%f4, [%rd6];

	mad.lo.u32 	%r8, %r7, %r1, %r6;
	mul.wide.u32 	%rd7, %r8, 4;
	add.s64 	%rd8, %rd1, %rd7;
	ld.global.f32 	%f5, [%rd8];
	fma.rn.f32 	%f5, %f4, %f3, %f5;
	st.global.f32 	[%rd8], %f5;
HCC_EXIT:
	ret;
}

// 8) q4_ple_gate_val_f32(key_norm, query_norm, val, gated, hidden, hc)
//    grid = (hc, 1, 1), block = (256, 1, 1).
.visible .entry q4_ple_gate_val_f32(
	.param .u64 p_key,
	.param .u64 p_qry,
	.param .u64 p_val,
	.param .u64 p_out,
	.param .u32 p_hidden,
	.param .u32 p_hc
)
{
	.reg .pred 	%p<5>;
	.reg .b32 	%r<12>;
	.reg .f32 	%f<14>;
	.reg .b64 	%rd<12>;
	.shared .align 4 .f32 s_w[8];

	ld.param.u64 	%rd1, [p_key];
	ld.param.u64 	%rd2, [p_qry];
	ld.param.u64 	%rd3, [p_val];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_hidden];
	ld.param.u32 	%r2, [p_hc];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %tid.x;
	setp.ge.u32 	%p1, %r3, %r2;
	@%p1 bra 	PLEG_EXIT;

	mul.wide.u32 	%rd5, %r3, %r1;
	shl.b64 	%rd5, %rd5, 2;
	add.s64 	%rd6, %rd1, %rd5;
	add.s64 	%rd7, %rd2, %rd5;
	add.s64 	%rd8, %rd4, %rd5;

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r5, %r4;
PLEG_SUM:
	setp.ge.u32 	%p2, %r5, %r1;
	@%p2 bra 	PLEG_SUM_DONE;
	mul.wide.u32 	%rd9, %r5, 4;
	add.s64 	%rd10, %rd6, %rd9;
	ld.global.f32 	%f2, [%rd10];
	add.s64 	%rd11, %rd7, %rd9;
	ld.global.f32 	%f3, [%rd11];
	fma.rn.f32 	%f1, %f2, %f3, %f1;
	add.u32 	%r5, %r5, 256;
	bra 	PLEG_SUM;
PLEG_SUM_DONE:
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

	and.b32 	%r6, %r4, 31;
	shr.u32 	%r7, %r4, 5;
	mov.u32 	%r8, s_w;
	shl.b32 	%r9, %r7, 2;
	add.u32 	%r9, %r8, %r9;
	setp.eq.u32 	%p2, %r6, 0;
	@%p2 st.shared.f32 	[%r9], %f1;
	bar.sync 	0;

	ld.shared.f32 	%f4, [%r8 + 0];
	ld.shared.f32 	%f5, [%r8 + 4];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r8 + 8];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r8 + 12];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r8 + 16];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r8 + 20];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r8 + 24];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r8 + 28];
	add.f32 	%f4, %f4, %f5;

	// s = dot / sqrt(hidden)
	cvt.rn.f32.u32 	%f6, %r1;
	sqrt.rn.f32 	%f6, %f6;
	rcp.rn.f32 	%f6, %f6;
	mul.f32 	%f4, %f4, %f6;

	// signed sqrt gate: sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
	abs.f32 	%f7, %f4;
	max.f32 	%f7, %f7, 0f358637BD; // 1e-6
	sqrt.rn.f32 	%f7, %f7;
	setp.gt.f32 	%p3, %f4, 0f00000000;
	setp.lt.f32 	%p4, %f4, 0f00000000;
	mov.f32 	%f8, 0f00000000;
	@%p3 mov.f32 	%f8, 0f3F800000;
	@%p4 mov.f32 	%f8, 0fBF800000;
	mul.f32 	%f9, %f8, %f7;

	neg.f32 	%f10, %f9;
	mul.f32 	%f10, %f10, 0f3FB8AA3B;
	max.f32 	%f10, %f10, 0fC2FE0000;
	min.f32 	%f10, %f10, 0f42FE0000;
	ex2.approx.f32 	%f11, %f10;
	add.f32 	%f11, %f11, 0f3F800000;
	rcp.rn.f32 	%f11, %f11; // gate scalar

	mov.u32 	%r5, %r4;
PLEG_WR:
	setp.ge.u32 	%p2, %r5, %r1;
	@%p2 bra 	PLEG_EXIT;
	mul.wide.u32 	%rd9, %r5, 4;
	add.s64 	%rd10, %rd3, %rd9;
	ld.global.f32 	%f12, [%rd10];
	mul.f32 	%f13, %f12, %f11;
	add.s64 	%rd11, %rd8, %rd9;
	st.global.f32 	[%rd11], %f13;
	add.u32 	%r5, %r5, 256;
	bra 	PLEG_WR;
PLEG_EXIT:
	ret;
}

// 9) q4_ple_dilated_conv_add_f32(normed, hist, w_conv, gated, res_hc, hc_dim, kern, dil)
//    grid = (ceil(hc_dim/256), 1, 1), block = (256, 1, 1).
.visible .entry q4_ple_dilated_conv_add_f32(
	.param .u64 p_in,
	.param .u64 p_hist,
	.param .u64 p_w,
	.param .u64 p_gated,
	.param .u64 p_res,
	.param .u32 p_ch,
	.param .u32 p_kern,
	.param .u32 p_dil
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<16>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<14>;

	ld.param.u64 	%rd1, [p_in];
	ld.param.u64 	%rd2, [p_hist];
	ld.param.u64 	%rd3, [p_w];
	ld.param.u64 	%rd4, [p_gated];
	ld.param.u64 	%rd5, [p_res];
	ld.param.u32 	%r1, [p_ch];
	ld.param.u32 	%r2, [p_kern];
	ld.param.u32 	%r3, [p_dil];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ntid.x;
	mov.u32 	%r6, %tid.x;
	mad.lo.u32 	%r7, %r4, %r5, %r6; // ch
	setp.ge.u32 	%p1, %r7, %r1;
	@%p1 bra 	PLEC_EXIT;

	sub.u32 	%r8, %r2, 1;        // kern - 1
	mul.lo.u32 	%r9, %r8, %r3;      // hist_len = (kern - 1) * dil

	// weight row base = (ch * kern) * 4
	mul.wide.u32 	%rd6, %r7, %r2;
	shl.b64 	%rd6, %rd6, 2;
	add.s64 	%rd6, %rd3, %rd6;

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r10, 0;
PLEC_TAP:
	setp.ge.u32 	%p2, %r10, %r8;
	@%p2 bra 	PLEC_CUR;
	// slot = hist_len - (kern - 1 - k) * dil = k * dil
	mul.lo.u32 	%r11, %r10, %r3;
	mad.lo.u32 	%r12, %r11, %r1, %r7;
	mul.wide.u32 	%rd7, %r12, 4;
	add.s64 	%rd8, %rd2, %rd7;
	ld.global.f32 	%f2, [%rd8];
	mul.wide.u32 	%rd9, %r10, 4;
	add.s64 	%rd10, %rd6, %rd9;
	ld.global.f32 	%f3, [%rd10];
	fma.rn.f32 	%f1, %f2, %f3, %f1;
	add.u32 	%r10, %r10, 1;
	bra 	PLEC_TAP;
PLEC_CUR:
	mul.wide.u32 	%rd7, %r7, 4;
	add.s64 	%rd8, %rd1, %rd7;
	ld.global.f32 	%f4, [%rd8]; // cur_in
	mul.wide.u32 	%rd9, %r8, 4;
	add.s64 	%rd10, %rd6, %rd9;
	ld.global.f32 	%f3, [%rd10];
	fma.rn.f32 	%f1, %f4, %f3, %f1;

	// SiLU(acc)
	neg.f32 	%f5, %f1;
	mul.f32 	%f5, %f5, 0f3FB8AA3B;
	max.f32 	%f5, %f5, 0fC2FE0000;
	min.f32 	%f5, %f5, 0f42FE0000;
	ex2.approx.f32 	%f6, %f5;
	add.f32 	%f6, %f6, 0f3F800000;
	rcp.rn.f32 	%f6, %f6;
	mul.f32 	%f7, %f1, %f6;

	// res_hc[ch] += gated[ch] + conv_out
	add.s64 	%rd11, %rd4, %rd7;
	ld.global.f32 	%f8, [%rd11];
	add.s64 	%rd12, %rd5, %rd7;
	ld.global.f32 	%f9, [%rd12];
	add.f32 	%f8, %f8, %f7;
	add.f32 	%f9, %f9, %f8;
	st.global.f32 	[%rd12], %f9;

	// Shift hist left by 1 frame and append cur_in
	setp.eq.u32 	%p3, %r9, 0;
	@%p3 bra 	PLEC_EXIT;
	sub.u32 	%r13, %r9, 1;
	mov.u32 	%r10, 0;
PLEC_SH:
	setp.ge.u32 	%p2, %r10, %r13;
	@%p2 bra 	PLEC_TAIL;
	add.u32 	%r14, %r10, 1;
	mad.lo.u32 	%r15, %r14, %r1, %r7;
	mul.wide.u32 	%rd9, %r15, 4;
	add.s64 	%rd10, %rd2, %rd9;
	ld.global.f32 	%f10, [%rd10];
	mad.lo.u32 	%r15, %r10, %r1, %r7;
	mul.wide.u32 	%rd11, %r15, 4;
	add.s64 	%rd12, %rd2, %rd11;
	st.global.f32 	[%rd12], %f10;
	add.u32 	%r10, %r10, 1;
	bra 	PLEC_SH;
PLEC_TAIL:
	mad.lo.u32 	%r15, %r13, %r1, %r7;
	mul.wide.u32 	%rd11, %r15, 4;
	add.s64 	%rd12, %rd2, %rd11;
	st.global.f32 	[%rd12], %f4;
PLEC_EXIT:
	ret;
}

// 10) q4_gdn_alpha_beta_decay_f32(beta_raw, alpha_raw, alpha_off, dt_bias, ssm_a, beta_out, decay_out, nv)
//     Supports both fused `ba_raw` (`beta_raw == alpha_raw`, `alpha_off = nv`) and
//     separately aligned split `beta_raw`/`alpha_raw` (`alpha_off = 0`).
//     grid = (ceil(nv/32), 1, 1), block = (32, 1, 1).
.visible .entry q4_gdn_alpha_beta_decay_f32(
	.param .u64 p_beta_in,
	.param .u64 p_alpha_in,
	.param .u32 p_alpha_off,
	.param .u64 p_dt,
	.param .u64 p_a,
	.param .u64 p_beta,
	.param .u64 p_decay,
	.param .u32 p_nv
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<8>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<11>;

	ld.param.u64 	%rd1, [p_beta_in];
	ld.param.u64 	%rd10, [p_alpha_in];
	ld.param.u32 	%r7, [p_alpha_off];
	ld.param.u64 	%rd2, [p_dt];
	ld.param.u64 	%rd3, [p_a];
	ld.param.u64 	%rd4, [p_beta];
	ld.param.u64 	%rd5, [p_decay];
	ld.param.u32 	%r1, [p_nv];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd10, %rd10;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;

	mov.u32 	%r2, %ctaid.x;
	mov.u32 	%r3, %ntid.x;
	mov.u32 	%r4, %tid.x;
	mad.lo.u32 	%r5, %r2, %r3, %r4;
	setp.ge.u32 	%p1, %r5, %r1;
	@%p1 bra 	AB_EXIT;

	mul.wide.u32 	%rd6, %r5, 4;
	add.s64 	%rd7, %rd1, %rd6;
	ld.global.f32 	%f1, [%rd7]; // beta_raw

	add.u32 	%r6, %r5, %r7;
	mul.wide.u32 	%rd8, %r6, 4;
	add.s64 	%rd8, %rd10, %rd8;
	ld.global.f32 	%f2, [%rd8]; // alpha_raw

	// beta = sigmoid(beta_raw)
	neg.f32 	%f3, %f1;
	mul.f32 	%f3, %f3, 0f3FB8AA3B;
	max.f32 	%f3, %f3, 0fC2FE0000;
	min.f32 	%f3, %f3, 0f42FE0000;
	ex2.approx.f32 	%f4, %f3;
	add.f32 	%f4, %f4, 0f3F800000;
	rcp.rn.f32 	%f4, %f4;
	add.s64 	%rd9, %rd4, %rd6;
	st.global.f32 	[%rd9], %f4;

	// x = alpha_raw + dt_bias[h]
	add.s64 	%rd7, %rd2, %rd6;
	ld.global.f32 	%f5, [%rd7];
	add.f32 	%f5, %f2, %f5;

	// softplus(x): x > 20 ? x : ln(1 + exp(x))
	setp.gt.f32 	%p2, %f5, 0f41A00000; // 20.0
	mul.f32 	%f6, %f5, 0f3FB8AA3B;
	max.f32 	%f6, %f6, 0fC2FE0000;
	min.f32 	%f6, %f6, 0f42FE0000;
	ex2.approx.f32 	%f7, %f6;
	add.f32 	%f7, %f7, 0f3F800000;
	lg2.approx.f32 	%f7, %f7;
	mul.f32 	%f7, %f7, 0f3F317218; // ln(2)
	selp.f32 	%f8, %f5, %f7, %p2;

	// decay = exp(softplus * ssm_a[h])
	add.s64 	%rd7, %rd3, %rd6;
	ld.global.f32 	%f9, [%rd7];
	mul.f32 	%f10, %f8, %f9;
	mul.f32 	%f10, %f10, 0f3FB8AA3B;
	max.f32 	%f10, %f10, 0fC2FE0000;
	min.f32 	%f10, %f10, 0f42FE0000;
	ex2.approx.f32 	%f11, %f10;
	add.s64 	%rd9, %rd5, %rd6;
	st.global.f32 	[%rd9], %f11;
AB_EXIT:
	ret;
}

// 11) q4_gdn_norm_sigmoid_f32(y, z, w, out, nv, head_dim, eps)
//     Qwen4 GDN output norm: RMSNorm(y, w, eps) * sigmoid(z) (NOT SiLU).
//     grid = (nv, 1, 1), block = (32, 1, 1).
.visible .entry q4_gdn_norm_sigmoid_f32(
	.param .u64 p_y,
	.param .u64 p_z,
	.param .u64 p_w,
	.param .u64 p_out,
	.param .u32 p_nv,
	.param .u32 p_dim,
	.param .f32 p_eps
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<8>;
	.reg .f32 	%f<13>;
	.reg .b64 	%rd<12>;

	ld.param.u64 	%rd1, [p_y];
	ld.param.u64 	%rd2, [p_z];
	ld.param.u64 	%rd3, [p_w];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_nv];
	ld.param.u32 	%r2, [p_dim];
	ld.param.f32 	%f1, [p_eps];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %tid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	NSIG_EXIT;

	mul.wide.u32 	%rd5, %r3, %r2;
	shl.b64 	%rd5, %rd5, 2;
	add.s64 	%rd6, %rd1, %rd5;
	add.s64 	%rd7, %rd2, %rd5;
	add.s64 	%rd8, %rd4, %rd5;

	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r5, %r4;
NSIG_SUM:
	setp.ge.u32 	%p2, %r5, %r2;
	@%p2 bra 	NSIG_SUM_DONE;
	mul.wide.u32 	%rd9, %r5, 4;
	add.s64 	%rd10, %rd6, %rd9;
	ld.global.f32 	%f3, [%rd10];
	fma.rn.f32 	%f2, %f3, %f3, %f2;
	add.u32 	%r5, %r5, 32;
	bra 	NSIG_SUM;
NSIG_SUM_DONE:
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

	cvt.rn.f32.u32 	%f4, %r2;
	rcp.rn.f32 	%f4, %f4;
	fma.rn.f32 	%f2, %f2, %f4, %f1;
	sqrt.rn.f32 	%f2, %f2;
	rcp.rn.f32 	%f5, %f2;

	mov.u32 	%r5, %r4;
NSIG_WR:
	setp.ge.u32 	%p2, %r5, %r2;
	@%p2 bra 	NSIG_EXIT;
	mul.wide.u32 	%rd9, %r5, 4;
	add.s64 	%rd10, %rd6, %rd9;
	ld.global.f32 	%f6, [%rd10];
	add.s64 	%rd10, %rd3, %rd9;
	ld.global.f32 	%f7, [%rd10];
	add.s64 	%rd10, %rd7, %rd9;
	ld.global.f32 	%f8, [%rd10];
	neg.f32 	%f9, %f8;
	mul.f32 	%f9, %f9, 0f3FB8AA3B;
	max.f32 	%f9, %f9, 0fC2FE0000;
	min.f32 	%f9, %f9, 0f42FE0000;
	ex2.approx.f32 	%f10, %f9;
	add.f32 	%f10, %f10, 0f3F800000;
	rcp.rn.f32 	%f10, %f10; // sigmoid(z)
	mul.f32 	%f11, %f6, %f5;
	mul.f32 	%f11, %f11, %f7;
	mul.f32 	%f11, %f11, %f10;
	add.s64 	%rd11, %rd8, %rd9;
	st.global.f32 	[%rd11], %f11;
	add.u32 	%r5, %r5, 32;
	bra 	NSIG_WR;
NSIG_EXIT:
	ret;
}

// 12) q4_qsa_qgate_k_rope_kv_f32(qg_in, k_in, v_in, q_norm, k_norm, rope_cs,
//         q_out, gate_out, k_cache_f16, v_cache_f16, nh, nkv, hd, rope_dim, pos, eps)
//     grid = (nh + nkv, 1, 1), block = (32, 1, 1).
//     ctaid.x < nh: deinterleave [q|gate], RMSNorm Q, NeoX partial RoPE -> q_out, copy gate -> gate_out.
//     ctaid.x >= nh: RMSNorm K, NeoX partial RoPE -> k_cache_f16[pos], V -> v_cache_f16[pos].
.visible .entry q4_qsa_qgate_k_rope_kv_f32(
	.param .u64 p_qg,
	.param .u64 p_kin,
	.param .u64 p_vin,
	.param .u64 p_qn,
	.param .u64 p_kn,
	.param .u64 p_cs,
	.param .u64 p_qout,
	.param .u64 p_gout,
	.param .u64 p_kc,
	.param .u64 p_vc,
	.param .u32 p_nh,
	.param .u32 p_nkv,
	.param .u32 p_hd,
	.param .u32 p_rdim,
	.param .u32 p_pos,
	.param .f32 p_eps
)
{
	.reg .pred 	%p<4>;
	.reg .b16 	%h<4>;
	.reg .b32 	%r<18>;
	.reg .f32 	%f<18>;
	.reg .b64 	%rd<18>;

	ld.param.u64 	%rd1, [p_qg];
	ld.param.u64 	%rd2, [p_kin];
	ld.param.u64 	%rd3, [p_vin];
	ld.param.u64 	%rd4, [p_qn];
	ld.param.u64 	%rd5, [p_kn];
	ld.param.u64 	%rd6, [p_cs];
	ld.param.u64 	%rd7, [p_qout];
	ld.param.u64 	%rd8, [p_gout];
	ld.param.u64 	%rd9, [p_kc];
	ld.param.u64 	%rd10, [p_vc];
	ld.param.u32 	%r1, [p_nh];
	ld.param.u32 	%r2, [p_nkv];
	ld.param.u32 	%r3, [p_hd];
	ld.param.u32 	%r4, [p_rdim];
	ld.param.u32 	%r5, [p_pos];
	ld.param.f32 	%f1, [p_eps];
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
	mov.u32 	%r7, %tid.x;
	add.u32 	%r8, %r1, %r2;
	setp.ge.u32 	%p1, %r6, %r8;
	@%p1 bra 	QRK_EXIT;

	shr.u32 	%r9, %r4, 1; // half_rope = rope_dim / 2
	setp.ge.u32 	%p2, %r6, %r1;
	@%p2 bra 	QRK_KV;

	// --- Q head h = r6 ---
	shl.b32 	%r10, %r3, 1; // 2 * hd
	mul.wide.u32 	%rd11, %r6, %r10;
	shl.b64 	%rd11, %rd11, 2;
	add.s64 	%rd12, %rd1, %rd11; // src_q = qg + h*2*hd

	mul.wide.u32 	%rd13, %r6, %r3;
	shl.b64 	%rd13, %rd13, 2;
	add.s64 	%rd14, %rd7, %rd13; // dst_q
	add.s64 	%rd15, %rd8, %rd13; // dst_gate
	mul.wide.u32 	%rd16, %r3, 4;
	add.s64 	%rd16, %rd12, %rd16; // src_gate

	// RMS over q[0..hd]
	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r11, %r7;
QRK_QSUM:
	setp.ge.u32 	%p3, %r11, %r3;
	@%p3 bra 	QRK_QSUM_DONE;
	mul.wide.u32 	%rd17, %r11, 4;
	add.s64 	%rd11, %rd12, %rd17;
	ld.global.f32 	%f3, [%rd11];
	fma.rn.f32 	%f2, %f3, %f3, %f2;
	// Copy gate[r11] while looping
	add.s64 	%rd11, %rd16, %rd17;
	ld.global.f32 	%f4, [%rd11];
	add.s64 	%rd11, %rd15, %rd17;
	st.global.f32 	[%rd11], %f4;
	add.u32 	%r11, %r11, 32;
	bra 	QRK_QSUM;
QRK_QSUM_DONE:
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

	cvt.rn.f32.u32 	%f5, %r3;
	rcp.rn.f32 	%f5, %f5;
	fma.rn.f32 	%f2, %f2, %f5, %f1;
	sqrt.rn.f32 	%f2, %f2;
	rcp.rn.f32 	%f6, %f2; // inv_rms

	// Rotary pairs (i, i + half_rope)
	mov.u32 	%r11, %r7;
QRK_QROPE:
	setp.ge.u32 	%p3, %r11, %r9;
	@%p3 bra 	QRK_QPASS;
	add.u32 	%r12, %r11, %r9;
	mul.wide.u32 	%rd17, %r11, 4;
	add.s64 	%rd11, %rd12, %rd17;
	ld.global.f32 	%f7, [%rd11];
	add.s64 	%rd11, %rd4, %rd17;
	ld.global.f32 	%f8, [%rd11];
	mul.f32 	%f7, %f7, %f6;
	mul.f32 	%f7, %f7, %f8; // x0

	mul.wide.u32 	%rd13, %r12, 4;
	add.s64 	%rd11, %rd12, %rd13;
	ld.global.f32 	%f9, [%rd11];
	add.s64 	%rd11, %rd4, %rd13;
	ld.global.f32 	%f10, [%rd11];
	mul.f32 	%f9, %f9, %f6;
	mul.f32 	%f9, %f9, %f10; // x1

	shl.b32 	%r13, %r11, 1;
	mul.wide.u32 	%rd11, %r13, 4;
	add.s64 	%rd11, %rd6, %rd11;
	ld.global.f32 	%f11, [%rd11 + 0]; // cos
	ld.global.f32 	%f12, [%rd11 + 4]; // sin

	mul.f32 	%f13, %f7, %f11;
	neg.f32 	%f14, %f9;
	fma.rn.f32 	%f13, %f14, %f12, %f13; // x0*cos - x1*sin
	mul.f32 	%f15, %f7, %f12;
	fma.rn.f32 	%f15, %f9, %f11, %f15;  // x0*sin + x1*cos

	add.s64 	%rd11, %rd14, %rd17;
	st.global.f32 	[%rd11], %f13;
	add.s64 	%rd11, %rd14, %rd13;
	st.global.f32 	[%rd11], %f15;
	add.u32 	%r11, %r11, 32;
	bra 	QRK_QROPE;

	// Pass-through dims [rope_dim..hd]
QRK_QPASS:
	add.u32 	%r11, %r4, %r7;
QRK_QP_LOOP:
	setp.ge.u32 	%p3, %r11, %r3;
	@%p3 bra 	QRK_EXIT;
	mul.wide.u32 	%rd17, %r11, 4;
	add.s64 	%rd11, %rd12, %rd17;
	ld.global.f32 	%f7, [%rd11];
	add.s64 	%rd11, %rd4, %rd17;
	ld.global.f32 	%f8, [%rd11];
	mul.f32 	%f7, %f7, %f6;
	mul.f32 	%f7, %f7, %f8;
	add.s64 	%rd11, %rd14, %rd17;
	st.global.f32 	[%rd11], %f7;
	add.u32 	%r11, %r11, 32;
	bra 	QRK_QP_LOOP;

	// --- KV head kh = r6 - nh ---
QRK_KV:
	sub.u32 	%r14, %r6, %r1; // kh
	mul.wide.u32 	%rd11, %r14, %r3;
	shl.b64 	%rd11, %rd11, 2;
	add.s64 	%rd12, %rd2, %rd11; // src_k
	add.s64 	%rd16, %rd3, %rd11; // src_v

	// cache base offset in elements = (pos * nkv + kh) * hd
	mad.lo.u32 	%r15, %r5, %r2, %r14;
	mul.wide.u32 	%rd13, %r15, %r3;
	shl.b64 	%rd13, %rd13, 1;    // f16 = 2 bytes
	add.s64 	%rd14, %rd9, %rd13;  // dst_kc_f16
	add.s64 	%rd15, %rd10, %rd13; // dst_vc_f16

	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r11, %r7;
QRK_KSUM:
	setp.ge.u32 	%p3, %r11, %r3;
	@%p3 bra 	QRK_KSUM_DONE;
	mul.wide.u32 	%rd17, %r11, 4;
	add.s64 	%rd11, %rd12, %rd17;
	ld.global.f32 	%f3, [%rd11];
	fma.rn.f32 	%f2, %f3, %f3, %f2;
	// Store V to f16 cache while looping
	add.s64 	%rd11, %rd16, %rd17;
	ld.global.f32 	%f4, [%rd11];
	cvt.rn.f16.f32 	%h1, %f4;
	mul.wide.u32 	%rd11, %r11, 2;
	add.s64 	%rd11, %rd15, %rd11;
	st.global.u16 	[%rd11], %h1;
	add.u32 	%r11, %r11, 32;
	bra 	QRK_KSUM;
QRK_KSUM_DONE:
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

	cvt.rn.f32.u32 	%f5, %r3;
	rcp.rn.f32 	%f5, %f5;
	fma.rn.f32 	%f2, %f2, %f5, %f1;
	sqrt.rn.f32 	%f2, %f2;
	rcp.rn.f32 	%f6, %f2;

	mov.u32 	%r11, %r7;
QRK_KROPE:
	setp.ge.u32 	%p3, %r11, %r9;
	@%p3 bra 	QRK_KPASS;
	add.u32 	%r12, %r11, %r9;
	mul.wide.u32 	%rd17, %r11, 4;
	add.s64 	%rd11, %rd12, %rd17;
	ld.global.f32 	%f7, [%rd11];
	add.s64 	%rd11, %rd5, %rd17;
	ld.global.f32 	%f8, [%rd11];
	mul.f32 	%f7, %f7, %f6;
	mul.f32 	%f7, %f7, %f8;

	mul.wide.u32 	%rd13, %r12, 4;
	add.s64 	%rd11, %rd12, %rd13;
	ld.global.f32 	%f9, [%rd11];
	add.s64 	%rd11, %rd5, %rd13;
	ld.global.f32 	%f10, [%rd11];
	mul.f32 	%f9, %f9, %f6;
	mul.f32 	%f9, %f9, %f10;

	shl.b32 	%r13, %r11, 1;
	mul.wide.u32 	%rd11, %r13, 4;
	add.s64 	%rd11, %rd6, %rd11;
	ld.global.f32 	%f11, [%rd11 + 0];
	ld.global.f32 	%f12, [%rd11 + 4];

	mul.f32 	%f13, %f7, %f11;
	neg.f32 	%f14, %f9;
	fma.rn.f32 	%f13, %f14, %f12, %f13;
	mul.f32 	%f15, %f7, %f12;
	fma.rn.f32 	%f15, %f9, %f11, %f15;

	cvt.rn.f16.f32 	%h2, %f13;
	cvt.rn.f16.f32 	%h3, %f15;
	mul.wide.u32 	%rd11, %r11, 2;
	add.s64 	%rd11, %rd14, %rd11;
	st.global.u16 	[%rd11], %h2;
	mul.wide.u32 	%rd11, %r12, 2;
	add.s64 	%rd11, %rd14, %rd11;
	st.global.u16 	[%rd11], %h3;
	add.u32 	%r11, %r11, 32;
	bra 	QRK_KROPE;

QRK_KPASS:
	add.u32 	%r11, %r4, %r7;
QRK_KP_LOOP:
	setp.ge.u32 	%p3, %r11, %r3;
	@%p3 bra 	QRK_EXIT;
	mul.wide.u32 	%rd17, %r11, 4;
	add.s64 	%rd11, %rd12, %rd17;
	ld.global.f32 	%f7, [%rd11];
	add.s64 	%rd11, %rd5, %rd17;
	ld.global.f32 	%f8, [%rd11];
	mul.f32 	%f7, %f7, %f6;
	mul.f32 	%f7, %f7, %f8;
	cvt.rn.f16.f32 	%h2, %f7;
	mul.wide.u32 	%rd11, %r11, 2;
	add.s64 	%rd11, %rd14, %rd11;
	st.global.u16 	[%rd11], %h2;
	add.u32 	%r11, %r11, 32;
	bra 	QRK_KP_LOOP;
QRK_EXIT:
	ret;
}

// 13) q4_qsa_idx_pool_k_f32(k_raw_cache, w_knorm, rope_cs, k_pooled_cache,
//         idx_dim, kpool, block_idx, rope_dim, eps)
//     grid = (1, 1, 1), block = (32, 1, 1).
.visible .entry q4_qsa_idx_pool_k_f32(
	.param .u64 p_raw,
	.param .u64 p_wn,
	.param .u64 p_cs,
	.param .u64 p_out,
	.param .u32 p_dim,
	.param .u32 p_kpool,
	.param .u32 p_bidx,
	.param .u32 p_rdim,
	.param .f32 p_eps
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<14>;
	.reg .f32 	%f<16>;
	.reg .b64 	%rd<12>;
	.shared .align 4 .f32 s_mean[256];

	ld.param.u64 	%rd1, [p_raw];
	ld.param.u64 	%rd2, [p_wn];
	ld.param.u64 	%rd3, [p_cs];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_dim];
	ld.param.u32 	%r2, [p_kpool];
	ld.param.u32 	%r3, [p_bidx];
	ld.param.u32 	%r4, [p_rdim];
	ld.param.f32 	%f1, [p_eps];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r5, %tid.x;
	cvt.rn.f32.u32 	%f2, %r2;
	rcp.rn.f32 	%f2, %f2; // 1 / kpool
	mul.lo.u32 	%r6, %r3, %r2; // first_pos = bidx * kpool
	mov.u32 	%r7, s_mean;

	mov.f32 	%f3, 0f00000000; // sum_sq
	mov.u32 	%r8, %r5;
IDXP_MEAN:
	setp.ge.u32 	%p1, %r8, %r1;
	@%p1 bra 	IDXP_NORM;
	mov.f32 	%f4, 0f00000000;
	mov.u32 	%r9, 0;
IDXP_KLOOP:
	setp.ge.u32 	%p2, %r9, %r2;
	@%p2 bra 	IDXP_KDONE;
	add.u32 	%r10, %r6, %r9;
	mad.lo.u32 	%r11, %r10, %r1, %r8;
	mul.wide.u32 	%rd5, %r11, 4;
	add.s64 	%rd6, %rd1, %rd5;
	ld.global.f32 	%f5, [%rd6];
	add.f32 	%f4, %f4, %f5;
	add.u32 	%r9, %r9, 1;
	bra 	IDXP_KLOOP;
IDXP_KDONE:
	mul.f32 	%f4, %f4, %f2;
	shl.b32 	%r12, %r8, 2;
	add.u32 	%r12, %r7, %r12;
	st.shared.f32 	[%r12], %f4;
	fma.rn.f32 	%f3, %f4, %f4, %f3;
	add.u32 	%r8, %r8, 32;
	bra 	IDXP_MEAN;

IDXP_NORM:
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

	cvt.rn.f32.u32 	%f6, %r1;
	rcp.rn.f32 	%f6, %f6;
	fma.rn.f32 	%f3, %f3, %f6, %f1;
	sqrt.rn.f32 	%f3, %f3;
	rcp.rn.f32 	%f7, %f3; // inv_rms

	mul.wide.u32 	%rd7, %r3, %r1;
	shl.b64 	%rd7, %rd7, 2;
	add.s64 	%rd8, %rd4, %rd7; // dst = k_pooled_cache[bidx]

	shr.u32 	%r13, %r4, 1; // half_rope
	mov.u32 	%r8, %r5;
IDXP_ROPE:
	setp.ge.u32 	%p1, %r8, %r13;
	@%p1 bra 	IDXP_PASS;
	add.u32 	%r9, %r8, %r13;
	shl.b32 	%r12, %r8, 2;
	add.u32 	%r12, %r7, %r12;
	ld.shared.f32 	%f8, [%r12];
	mul.wide.u32 	%rd9, %r8, 4;
	add.s64 	%rd10, %rd2, %rd9;
	ld.global.f32 	%f9, [%rd10];
	mul.f32 	%f8, %f8, %f7;
	mul.f32 	%f8, %f8, %f9; // x0

	shl.b32 	%r12, %r9, 2;
	add.u32 	%r12, %r7, %r12;
	ld.shared.f32 	%f10, [%r12];
	mul.wide.u32 	%rd11, %r9, 4;
	add.s64 	%rd10, %rd2, %rd11;
	ld.global.f32 	%f11, [%rd10];
	mul.f32 	%f10, %f10, %f7;
	mul.f32 	%f10, %f10, %f11; // x1

	shl.b32 	%r12, %r8, 1;
	mul.wide.u32 	%rd10, %r12, 4;
	add.s64 	%rd10, %rd3, %rd10;
	ld.global.f32 	%f12, [%rd10 + 0];
	ld.global.f32 	%f13, [%rd10 + 4];

	mul.f32 	%f14, %f8, %f12;
	neg.f32 	%f15, %f10;
	fma.rn.f32 	%f14, %f15, %f13, %f14;
	mul.f32 	%f15, %f8, %f13;
	fma.rn.f32 	%f15, %f10, %f12, %f15;

	add.s64 	%rd10, %rd8, %rd9;
	st.global.f32 	[%rd10], %f14;
	add.s64 	%rd10, %rd8, %rd11;
	st.global.f32 	[%rd10], %f15;
	add.u32 	%r8, %r8, 32;
	bra 	IDXP_ROPE;

IDXP_PASS:
	add.u32 	%r8, %r4, %r5;
IDXP_PL:
	setp.ge.u32 	%p1, %r8, %r1;
	@%p1 bra 	IDXP_EXIT;
	shl.b32 	%r12, %r8, 2;
	add.u32 	%r12, %r7, %r12;
	ld.shared.f32 	%f8, [%r12];
	mul.wide.u32 	%rd9, %r8, 4;
	add.s64 	%rd10, %rd2, %rd9;
	ld.global.f32 	%f9, [%rd10];
	mul.f32 	%f8, %f8, %f7;
	mul.f32 	%f8, %f8, %f9;
	add.s64 	%rd10, %rd8, %rd9;
	st.global.f32 	[%rd10], %f8;
	add.u32 	%r8, %r8, 32;
	bra 	IDXP_PL;
IDXP_EXIT:
	ret;
}

// 14) q4_qsa_idx_q_norm_rope_f32(q_raw, w_qnorm, rope_cs, q_out, n_idx_h, idx_dim, rope_dim, eps)
//     grid = (n_idx_h, 1, 1), block = (32, 1, 1).
.visible .entry q4_qsa_idx_q_norm_rope_f32(
	.param .u64 p_qin,
	.param .u64 p_wn,
	.param .u64 p_cs,
	.param .u64 p_qout,
	.param .u32 p_nh,
	.param .u32 p_dim,
	.param .u32 p_rdim,
	.param .f32 p_eps
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<12>;
	.reg .f32 	%f<16>;
	.reg .b64 	%rd<12>;

	ld.param.u64 	%rd1, [p_qin];
	ld.param.u64 	%rd2, [p_wn];
	ld.param.u64 	%rd3, [p_cs];
	ld.param.u64 	%rd4, [p_qout];
	ld.param.u32 	%r1, [p_nh];
	ld.param.u32 	%r2, [p_dim];
	ld.param.u32 	%r3, [p_rdim];
	ld.param.f32 	%f1, [p_eps];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %tid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	IDXQ_EXIT;

	mul.wide.u32 	%rd5, %r4, %r2;
	shl.b64 	%rd5, %rd5, 2;
	add.s64 	%rd6, %rd1, %rd5;
	add.s64 	%rd7, %rd4, %rd5;

	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r6, %r5;
IDXQ_SUM:
	setp.ge.u32 	%p2, %r6, %r2;
	@%p2 bra 	IDXQ_SDONE;
	mul.wide.u32 	%rd8, %r6, 4;
	add.s64 	%rd9, %rd6, %rd8;
	ld.global.f32 	%f3, [%rd9];
	fma.rn.f32 	%f2, %f3, %f3, %f2;
	add.u32 	%r6, %r6, 32;
	bra 	IDXQ_SUM;
IDXQ_SDONE:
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

	cvt.rn.f32.u32 	%f4, %r2;
	rcp.rn.f32 	%f4, %f4;
	fma.rn.f32 	%f2, %f2, %f4, %f1;
	sqrt.rn.f32 	%f2, %f2;
	rcp.rn.f32 	%f5, %f2;

	shr.u32 	%r7, %r3, 1;
	mov.u32 	%r6, %r5;
IDXQ_ROPE:
	setp.ge.u32 	%p2, %r6, %r7;
	@%p2 bra 	IDXQ_PASS;
	add.u32 	%r8, %r6, %r7;
	mul.wide.u32 	%rd8, %r6, 4;
	add.s64 	%rd9, %rd6, %rd8;
	ld.global.f32 	%f6, [%rd9];
	add.s64 	%rd9, %rd2, %rd8;
	ld.global.f32 	%f7, [%rd9];
	mul.f32 	%f6, %f6, %f5;
	mul.f32 	%f6, %f6, %f7;

	mul.wide.u32 	%rd10, %r8, 4;
	add.s64 	%rd9, %rd6, %rd10;
	ld.global.f32 	%f8, [%rd9];
	add.s64 	%rd9, %rd2, %rd10;
	ld.global.f32 	%f9, [%rd9];
	mul.f32 	%f8, %f8, %f5;
	mul.f32 	%f8, %f8, %f9;

	shl.b32 	%r9, %r6, 1;
	mul.wide.u32 	%rd9, %r9, 4;
	add.s64 	%rd9, %rd3, %rd9;
	ld.global.f32 	%f10, [%rd9 + 0];
	ld.global.f32 	%f11, [%rd9 + 4];

	mul.f32 	%f12, %f6, %f10;
	neg.f32 	%f13, %f8;
	fma.rn.f32 	%f12, %f13, %f11, %f12;
	mul.f32 	%f14, %f6, %f11;
	fma.rn.f32 	%f14, %f8, %f10, %f14;

	add.s64 	%rd9, %rd7, %rd8;
	st.global.f32 	[%rd9], %f12;
	add.s64 	%rd9, %rd7, %rd10;
	st.global.f32 	[%rd9], %f14;
	add.u32 	%r6, %r6, 32;
	bra 	IDXQ_ROPE;

IDXQ_PASS:
	add.u32 	%r6, %r3, %r5;
IDXQ_PL:
	setp.ge.u32 	%p2, %r6, %r2;
	@%p2 bra 	IDXQ_EXIT;
	mul.wide.u32 	%rd8, %r6, 4;
	add.s64 	%rd9, %rd6, %rd8;
	ld.global.f32 	%f6, [%rd9];
	add.s64 	%rd9, %rd2, %rd8;
	ld.global.f32 	%f7, [%rd9];
	mul.f32 	%f6, %f6, %f5;
	mul.f32 	%f6, %f6, %f7;
	add.s64 	%rd9, %rd7, %rd8;
	st.global.f32 	[%rd9], %f6;
	add.u32 	%r6, %r6, 32;
	bra 	IDXQ_PL;
IDXQ_EXIT:
	ret;
}

// 15) q4_qsa_idx_score_f32(q_normed, k_pooled, scores, n_idx_h, idx_dim, n_blocks, inv_sqrt_d)
//     grid = (n_blocks, 1, 1), block = (32, 1, 1).
.visible .entry q4_qsa_idx_score_f32(
	.param .u64 p_q,
	.param .u64 p_kp,
	.param .u64 p_sc,
	.param .u32 p_nh,
	.param .u32 p_dim,
	.param .u32 p_nb,
	.param .f32 p_scale
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<10>;
	.reg .f32 	%f<8>;
	.reg .b64 	%rd<10>;

	ld.param.u64 	%rd1, [p_q];
	ld.param.u64 	%rd2, [p_kp];
	ld.param.u64 	%rd3, [p_sc];
	ld.param.u32 	%r1, [p_nh];
	ld.param.u32 	%r2, [p_dim];
	ld.param.u32 	%r3, [p_nb];
	ld.param.f32 	%f1, [p_scale];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %tid.x;
	setp.ge.u32 	%p1, %r4, %r3;
	@%p1 bra 	IDXS_EXIT;

	mul.wide.u32 	%rd4, %r4, %r2;
	shl.b64 	%rd4, %rd4, 2;
	add.s64 	%rd5, %rd2, %rd4; // k_pooled[b]

	mov.f32 	%f2, 0f00000000; // total score
	mov.u32 	%r6, 0;
IDXS_HLOOP:
	setp.ge.u32 	%p2, %r6, %r1;
	@%p2 bra 	IDXS_DONE;
	mul.wide.u32 	%rd6, %r6, %r2;
	shl.b64 	%rd6, %rd6, 2;
	add.s64 	%rd7, %rd1, %rd6; // q[h]

	mov.f32 	%f3, 0f00000000;
	mov.u32 	%r7, %r5;
IDXS_DLOOP:
	setp.ge.u32 	%p2, %r7, %r2;
	@%p2 bra 	IDXS_DREDUCE;
	mul.wide.u32 	%rd8, %r7, 4;
	add.s64 	%rd9, %rd7, %rd8;
	ld.global.f32 	%f4, [%rd9];
	add.s64 	%rd9, %rd5, %rd8;
	ld.global.f32 	%f5, [%rd9];
	fma.rn.f32 	%f3, %f4, %f5, %f3;
	add.u32 	%r7, %r7, 32;
	bra 	IDXS_DLOOP;
IDXS_DREDUCE:
	shfl.sync.bfly.b32 	%f6, %f3, 16, 31, -1;
	add.f32 	%f3, %f3, %f6;
	shfl.sync.bfly.b32 	%f6, %f3, 8, 31, -1;
	add.f32 	%f3, %f3, %f6;
	shfl.sync.bfly.b32 	%f6, %f3, 4, 31, -1;
	add.f32 	%f3, %f3, %f6;
	shfl.sync.bfly.b32 	%f6, %f3, 2, 31, -1;
	add.f32 	%f3, %f3, %f6;
	shfl.sync.bfly.b32 	%f6, %f3, 1, 31, -1;
	add.f32 	%f3, %f3, %f6;

	max.f32 	%f3, %f3, 0f00000000;
	fma.rn.f32 	%f2, %f3, %f1, %f2;
	add.u32 	%r6, %r6, 1;
	bra 	IDXS_HLOOP;
IDXS_DONE:
	setp.ne.u32 	%p2, %r5, 0;
	@%p2 bra 	IDXS_EXIT;
	mul.wide.u32 	%rd8, %r4, 4;
	add.s64 	%rd8, %rd3, %rd8;
	st.global.f32 	[%rd8], %f2;
IDXS_EXIT:
	ret;
}

// 16) q4_qsa_attn_gated_f32(q, gate, kc_f16, vc_f16, sel_pos, n_attend, out,
//         nh, nkv, hd, scale, use_sel)
//     Supports head_dim <= 256 (exact 2 dims/thread at hd=256).
//     grid = (nh, 1, 1), block = (128, 1, 1).
.visible .entry q4_qsa_attn_gated_f32(
	.param .u64 p_q,
	.param .u64 p_gate,
	.param .u64 p_kc,
	.param .u64 p_vc,
	.param .u64 p_sel,
	.param .u32 p_natt,
	.param .u64 p_out,
	.param .u32 p_nh,
	.param .u32 p_nkv,
	.param .u32 p_hd,
	.param .f32 p_scale,
	.param .u32 p_usel
)
{
	.reg .pred 	%p<6>;
	.reg .b16 	%h<5>;
	.reg .b32 	%r<18>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<16>;
	.shared .align 4 .f32 s_w[4];

	ld.param.u64 	%rd1, [p_q];
	ld.param.u64 	%rd2, [p_gate];
	ld.param.u64 	%rd3, [p_kc];
	ld.param.u64 	%rd4, [p_vc];
	ld.param.u64 	%rd5, [p_sel];
	ld.param.u32 	%r1, [p_natt];
	ld.param.u64 	%rd6, [p_out];
	ld.param.u32 	%r2, [p_nh];
	ld.param.u32 	%r3, [p_nkv];
	ld.param.u32 	%r4, [p_hd];
	ld.param.f32 	%f1, [p_scale];
	ld.param.u32 	%r5, [p_usel];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;

	mov.u32 	%r6, %ctaid.x; // h
	mov.u32 	%r7, %tid.x;   // 0..127
	setp.ge.u32 	%p1, %r6, %r2;
	@%p1 bra 	QATT_EXIT;

	div.u32 	%r8, %r2, %r3;
	div.u32 	%r9, %r6, %r8; // kh = h / (nh / nkv)

	add.u32 	%r10, %r7, 128;
	setp.lt.u32 	%p2, %r7, %r4;
	setp.lt.u32 	%p3, %r10, %r4;

	// Preload Q[h, tid] and Q[h, tid+128]
	mul.wide.u32 	%rd7, %r6, %r4;
	shl.b64 	%rd7, %rd7, 2;
	add.s64 	%rd8, %rd1, %rd7;
	mov.f32 	%f2, 0f00000000;
	mov.f32 	%f3, 0f00000000;
	mul.wide.u32 	%rd9, %r7, 4;
	add.s64 	%rd10, %rd8, %rd9;
	@%p2 ld.global.f32 	%f2, [%rd10];
	mul.wide.u32 	%rd11, %r10, 4;
	add.s64 	%rd10, %rd8, %rd11;
	@%p3 ld.global.f32 	%f3, [%rd10];

	and.b32 	%r11, %r7, 31; // lane
	shr.u32 	%r12, %r7, 5;  // warp 0..3
	mov.u32 	%r13, s_w;
	shl.b32 	%r14, %r12, 2;
	add.u32 	%r14, %r13, %r14;

	mov.f32 	%f4, 0fFF7FFFFF; // m = -FLT_MAX
	mov.f32 	%f5, 0f00000000; // l = 0
	mov.f32 	%f6, 0f00000000; // acc0
	mov.f32 	%f7, 0f00000000; // acc1

	mov.u32 	%r15, 0;
QATT_LOOP:
	setp.ge.u32 	%p4, %r15, %r1;
	@%p4 bra 	QATT_FINAL;

	mov.u32 	%r16, %r15;
	setp.ne.u32 	%p5, %r5, 0;
	@!%p5 bra 	QATT_GOT_POS;
	mul.wide.u32 	%rd12, %r15, 4;
	add.s64 	%rd12, %rd5, %rd12;
	ld.global.u32 	%r16, [%rd12];
QATT_GOT_POS:
	// kv_off_elems = (pos * nkv + kh) * hd
	mad.lo.u32 	%r17, %r16, %r3, %r9;
	mul.wide.u32 	%rd12, %r17, %r4;
	shl.b64 	%rd12, %rd12, 1;
	add.s64 	%rd13, %rd3, %rd12; // K[pos, kh]
	add.s64 	%rd14, %rd4, %rd12; // V[pos, kh]

	mov.f32 	%f8, 0f00000000;
	mov.f32 	%f9, 0f00000000;
	mul.wide.u32 	%rd15, %r7, 2;
	add.s64 	%rd15, %rd13, %rd15;
	@%p2 ld.global.u16 	%h1, [%rd15];
	@%p2 cvt.f32.f16 	%f8, %h1;
	mul.wide.u32 	%rd15, %r10, 2;
	add.s64 	%rd15, %rd13, %rd15;
	@%p3 ld.global.u16 	%h2, [%rd15];
	@%p3 cvt.f32.f16 	%f9, %h2;

	mul.f32 	%f10, %f2, %f8;
	fma.rn.f32 	%f10, %f3, %f9, %f10;

	shfl.sync.bfly.b32 	%f11, %f10, 16, 31, -1;
	add.f32 	%f10, %f10, %f11;
	shfl.sync.bfly.b32 	%f11, %f10, 8, 31, -1;
	add.f32 	%f10, %f10, %f11;
	shfl.sync.bfly.b32 	%f11, %f10, 4, 31, -1;
	add.f32 	%f10, %f10, %f11;
	shfl.sync.bfly.b32 	%f11, %f10, 2, 31, -1;
	add.f32 	%f10, %f10, %f11;
	shfl.sync.bfly.b32 	%f11, %f10, 1, 31, -1;
	add.f32 	%f10, %f10, %f11;

	setp.eq.u32 	%p5, %r11, 0;
	@%p5 st.shared.f32 	[%r14], %f10;
	bar.sync 	0;

	ld.shared.f32 	%f12, [%r13 + 0];
	ld.shared.f32 	%f13, [%r13 + 4];
	add.f32 	%f12, %f12, %f13;
	ld.shared.f32 	%f13, [%r13 + 8];
	add.f32 	%f12, %f12, %f13;
	ld.shared.f32 	%f13, [%r13 + 12];
	add.f32 	%f12, %f12, %f13;
	mul.f32 	%f12, %f12, %f1; // score = dot * scale

	// Online softmax
	max.f32 	%f14, %f4, %f12; // m_new
	sub.f32 	%f15, %f4, %f14;
	mul.f32 	%f15, %f15, 0f3FB8AA3B;
	max.f32 	%f15, %f15, 0fC2FE0000;
	ex2.approx.f32 	%f16, %f15; // alpha = exp(m - m_new)

	sub.f32 	%f17, %f12, %f14;
	mul.f32 	%f17, %f17, 0f3FB8AA3B;
	max.f32 	%f17, %f17, 0fC2FE0000;
	ex2.approx.f32 	%f18, %f17; // p_w = exp(score - m_new)

	mov.f32 	%f4, %f14;
	fma.rn.f32 	%f5, %f5, %f16, %f18;

	mov.f32 	%f19, 0f00000000;
	mov.f32 	%f20, 0f00000000;
	mul.wide.u32 	%rd15, %r7, 2;
	add.s64 	%rd15, %rd14, %rd15;
	@%p2 ld.global.u16 	%h3, [%rd15];
	@%p2 cvt.f32.f16 	%f19, %h3;
	mul.wide.u32 	%rd15, %r10, 2;
	add.s64 	%rd15, %rd14, %rd15;
	@%p3 ld.global.u16 	%h4, [%rd15];
	@%p3 cvt.f32.f16 	%f20, %h4;

	mul.f32 	%f6, %f6, %f16;
	fma.rn.f32 	%f6, %f18, %f19, %f6;
	mul.f32 	%f7, %f7, %f16;
	fma.rn.f32 	%f7, %f18, %f20, %f7;

	bar.sync 	0;
	add.u32 	%r15, %r15, 1;
	bra 	QATT_LOOP;

QATT_FINAL:
	rcp.rn.f32 	%f21, %f5;
	mul.f32 	%f6, %f6, %f21;
	mul.f32 	%f7, %f7, %f21;

	// Multiply by sigmoid(gate[h, d])
	add.s64 	%rd8, %rd2, %rd7;
	add.s64 	%rd12, %rd6, %rd7;
	@!%p2 bra 	QATT_ST1;
	add.s64 	%rd10, %rd8, %rd9;
	ld.global.f32 	%f22, [%rd10];
	neg.f32 	%f22, %f22;
	mul.f32 	%f22, %f22, 0f3FB8AA3B;
	max.f32 	%f22, %f22, 0fC2FE0000;
	min.f32 	%f22, %f22, 0f42FE0000;
	ex2.approx.f32 	%f23, %f22;
	add.f32 	%f23, %f23, 0f3F800000;
	rcp.rn.f32 	%f23, %f23;
	mul.f32 	%f6, %f6, %f23;
	add.s64 	%rd10, %rd12, %rd9;
	st.global.f32 	[%rd10], %f6;
QATT_ST1:
	@!%p3 bra 	QATT_EXIT;
	add.s64 	%rd10, %rd8, %rd11;
	ld.global.f32 	%f22, [%rd10];
	neg.f32 	%f22, %f22;
	mul.f32 	%f22, %f22, 0f3FB8AA3B;
	max.f32 	%f22, %f22, 0fC2FE0000;
	min.f32 	%f22, %f22, 0f42FE0000;
	ex2.approx.f32 	%f23, %f22;
	add.f32 	%f23, %f23, 0f3F800000;
	rcp.rn.f32 	%f23, %f23;
	mul.f32 	%f7, %f7, %f23;
	add.s64 	%rd10, %rd12, %rd11;
	st.global.f32 	[%rd10], %f7;
QATT_EXIT:
	ret;
}

// 17) q4_moe_swiglu_f32(gate, up, out, n)
//     out[i] = silu(gate[i]) * up[i]. grid = (ceil(n/256), 1, 1), block = (256, 1, 1).
.visible .entry q4_moe_swiglu_f32(
	.param .u64 p_g,
	.param .u64 p_u,
	.param .u64 p_out,
	.param .u32 p_n
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<7>;
	.reg .f32 	%f<7>;
	.reg .b64 	%rd<8>;

	ld.param.u64 	%rd1, [p_g];
	ld.param.u64 	%rd2, [p_u];
	ld.param.u64 	%rd3, [p_out];
	ld.param.u32 	%r1, [p_n];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r2, %ctaid.x;
	mov.u32 	%r3, %ntid.x;
	mov.u32 	%r4, %tid.x;
	mad.lo.u32 	%r5, %r2, %r3, %r4;
	setp.ge.u32 	%p1, %r5, %r1;
	@%p1 bra 	SWG_EXIT;

	mul.wide.u32 	%rd4, %r5, 4;
	add.s64 	%rd5, %rd1, %rd4;
	ld.global.f32 	%f1, [%rd5];
	add.s64 	%rd6, %rd2, %rd4;
	ld.global.f32 	%f2, [%rd6];

	neg.f32 	%f3, %f1;
	mul.f32 	%f3, %f3, 0f3FB8AA3B;
	max.f32 	%f3, %f3, 0fC2FE0000;
	min.f32 	%f3, %f3, 0f42FE0000;
	ex2.approx.f32 	%f4, %f3;
	add.f32 	%f4, %f4, 0f3F800000;
	rcp.rn.f32 	%f4, %f4;
	mul.f32 	%f5, %f1, %f4;
	mul.f32 	%f6, %f5, %f2;

	add.s64 	%rd7, %rd3, %rd4;
	st.global.f32 	[%rd7], %f6;
SWG_EXIT:
	ret;
}

// 18) q4_moe_combine_shexp_f32(down_slots, topk_weights, shexp_out, shexp_gate_scalar, out, hidden, top_k, has_shexp)
//     out[j] = sum_{s=0..top_k-1} topk_weights[s] * down_slots[s*hidden + j]
//            * w_scale + (has_shexp ? sigmoid(shexp_gate_scalar[0]) * shexp_out[j] : 0).
.visible .entry q4_moe_combine_shexp_f32(
	.param .u64 p_slots,
	.param .u64 p_w,
	.param .u64 p_sh,
	.param .u64 p_sg,
	.param .u64 p_out,
	.param .u32 p_hidden,
	.param .u32 p_topk,
	.param .u32 p_has_sh,
	.param .f32 p_wscale
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<10>;
	.reg .f32 	%f<9>;
	.reg .b64 	%rd<12>;

	ld.param.u64 	%rd1, [p_slots];
	ld.param.u64 	%rd2, [p_w];
	ld.param.u64 	%rd3, [p_sh];
	ld.param.u64 	%rd4, [p_sg];
	ld.param.u64 	%rd5, [p_out];
	ld.param.u32 	%r1, [p_hidden];
	ld.param.u32 	%r2, [p_topk];
	ld.param.u32 	%r3, [p_has_sh];
	ld.param.f32 	%f8, [p_wscale];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ntid.x;
	mov.u32 	%r6, %tid.x;
	mad.lo.u32 	%r7, %r4, %r5, %r6;
	setp.ge.u32 	%p1, %r7, %r1;
	@%p1 bra 	MCB_EXIT;

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r8, 0;
MCB_LOOP:
	setp.ge.u32 	%p2, %r8, %r2;
	@%p2 bra 	MCB_SHEXP;
	mul.wide.u32 	%rd6, %r8, 4;
	add.s64 	%rd7, %rd2, %rd6;
	ld.global.f32 	%f2, [%rd7];
	mad.lo.u32 	%r9, %r8, %r1, %r7;
	mul.wide.u32 	%rd8, %r9, 4;
	add.s64 	%rd9, %rd1, %rd8;
	ld.global.f32 	%f3, [%rd9];
	fma.rn.f32 	%f1, %f2, %f3, %f1;
	add.u32 	%r8, %r8, 1;
	bra 	MCB_LOOP;
MCB_SHEXP:
	mul.f32 	%f1, %f1, %f8;
	setp.eq.u32 	%p3, %r3, 0;
	@%p3 bra 	MCB_STORE;
	ld.global.f32 	%f4, [%rd4];
	neg.f32 	%f5, %f4;
	mul.f32 	%f5, %f5, 0f3FB8AA3B;
	max.f32 	%f5, %f5, 0fC2FE0000;
	min.f32 	%f5, %f5, 0f42FE0000;
	ex2.approx.f32 	%f6, %f5;
	add.f32 	%f6, %f6, 0f3F800000;
	rcp.rn.f32 	%f6, %f6;
	mul.wide.u32 	%rd10, %r7, 4;
	add.s64 	%rd11, %rd3, %rd10;
	ld.global.f32 	%f7, [%rd11];
	fma.rn.f32 	%f1, %f6, %f7, %f1;
MCB_STORE:
	mul.wide.u32 	%rd10, %r7, 4;
	add.s64 	%rd11, %rd5, %rd10;
	st.global.f32 	[%rd11], %f1;
MCB_EXIT:
	ret;
}

// 19) q4_fwht_512_mode_f32(x, signs, out, k, batch, flags)
//     Normalized Sylvester FWHT_512 (scale 1/sqrt(512) = 0.0441941738) with
//     bit0 = pre-sign, bit1 = post-sign (for cols=512 TQ1_0 ffn_down_exps).
//     grid = (k / 512, batch, 1), block = (256, 1, 1).
.visible .entry q4_fwht_512_mode_f32(
	.param .u64 p_x,
	.param .u64 p_signs,
	.param .u64 p_out,
	.param .u32 p_k,
	.param .u32 p_batch,
	.param .u32 p_flags
)
{
	.reg .pred 	%p<5>;
	.reg .b32 	%r<18>;
	.reg .f32 	%f<10>;
	.reg .b64 	%rd<10>;
	.shared .align 4 .f32 s_buf[512];

	ld.param.u64 	%rd1, [p_x];
	ld.param.u64 	%rd2, [p_signs];
	ld.param.u64 	%rd3, [p_out];
	ld.param.u32 	%r1, [p_k];
	ld.param.u32 	%r2, [p_batch];
	ld.param.u32 	%r3, [p_flags];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ctaid.y;
	mov.u32 	%r6, %tid.x; // 0..255
	setp.ge.u32 	%p1, %r5, %r2;
	@%p1 bra 	FW5_EXIT;

	shl.b32 	%r7, %r4, 9; // chunk_off = ctaid.x * 512
	add.u32 	%r8, %r7, %r6;
	add.u32 	%r9, %r8, 256;

	mad.lo.u32 	%r10, %r5, %r1, %r8;
	mad.lo.u32 	%r11, %r5, %r1, %r9;
	mul.wide.u32 	%rd4, %r10, 4;
	add.s64 	%rd5, %rd1, %rd4;
	ld.global.f32 	%f1, [%rd5];
	mul.wide.u32 	%rd6, %r11, 4;
	add.s64 	%rd7, %rd1, %rd6;
	ld.global.f32 	%f2, [%rd7];

	and.b32 	%r12, %r3, 1;
	setp.ne.u32 	%p2, %r12, 0;
	@!%p2 bra 	FW5_NO_PRE;
	mul.wide.u32 	%rd8, %r8, 4;
	add.s64 	%rd8, %rd2, %rd8;
	ld.global.f32 	%f3, [%rd8];
	mul.f32 	%f1, %f1, %f3;
	mul.wide.u32 	%rd9, %r9, 4;
	add.s64 	%rd9, %rd2, %rd9;
	ld.global.f32 	%f4, [%rd9];
	mul.f32 	%f2, %f2, %f4;
FW5_NO_PRE:
	mov.u32 	%r13, s_buf;
	shl.b32 	%r14, %r6, 2;
	add.u32 	%r14, %r13, %r14;
	st.shared.f32 	[%r14 + 0], %f1;
	st.shared.f32 	[%r14 + 1024], %f2;
	bar.sync 	0;

	// 9 butterfly stages: stride = 1, 2, 4, 8, 16, 32, 64, 128, 256
	mov.u32 	%r15, 1;
FW5_STAGE:
	setp.gt.u32 	%p3, %r15, 256;
	@%p3 bra 	FW5_STORE;
	// pair index: i0 = ((tid / stride) * 2 * stride) + (tid % stride)
	sub.u32 	%r16, %r15, 1;
	and.b32 	%r12, %r6, %r16;      // lo = tid & (stride - 1)
	not.b32 	%r17, %r16;
	and.b32 	%r17, %r6, %r17;      // hi = tid & ~(stride - 1)
	shl.b32 	%r17, %r17, 1;
	add.u32 	%r17, %r17, %r12;     // i0
	add.u32 	%r16, %r17, %r15;     // i1 = i0 + stride

	shl.b32 	%r17, %r17, 2;
	add.u32 	%r17, %r13, %r17;
	shl.b32 	%r16, %r16, 2;
	add.u32 	%r16, %r13, %r16;
	ld.shared.f32 	%f5, [%r17];
	ld.shared.f32 	%f6, [%r16];
	add.f32 	%f7, %f5, %f6;
	sub.f32 	%f8, %f5, %f6;
	st.shared.f32 	[%r17], %f7;
	st.shared.f32 	[%r16], %f8;
	bar.sync 	0;
	shl.b32 	%r15, %r15, 1;
	bra 	FW5_STAGE;

FW5_STORE:
	ld.shared.f32 	%f1, [%r14 + 0];
	ld.shared.f32 	%f2, [%r14 + 1024];
	mul.f32 	%f1, %f1, 0f3D3504F3; // 1 / sqrt(512)
	mul.f32 	%f2, %f2, 0f3D3504F3;

	and.b32 	%r12, %r3, 2;
	setp.ne.u32 	%p4, %r12, 0;
	@!%p4 bra 	FW5_NO_POST;
	mul.wide.u32 	%rd8, %r8, 4;
	add.s64 	%rd8, %rd2, %rd8;
	ld.global.f32 	%f3, [%rd8];
	mul.f32 	%f1, %f1, %f3;
	mul.wide.u32 	%rd9, %r9, 4;
	add.s64 	%rd9, %rd2, %rd9;
	ld.global.f32 	%f4, [%rd9];
	mul.f32 	%f2, %f2, %f4;
FW5_NO_POST:
	add.s64 	%rd5, %rd3, %rd4;
	st.global.f32 	[%rd5], %f1;
	add.s64 	%rd7, %rd3, %rd6;
	st.global.f32 	[%rd7], %f2;
FW5_EXIT:
	ret;
}

// 20) q4_gdn_step_f32(state, q, k, v, decay, beta, y, nk, nv, head_dim)
//     Qwen4 Gated DeltaNet recurrent step with modulo head mapping `hk = hv % nk`
//     (matching llama.cpp ggml-cuda/gated_delta_net.cu `iq1 = h_idx % neqk1`).
//     Block = (128, 1, 1) (4 warps = 4 rows/block), grid = (ceil(head_dim/4), nv, 1).
.visible .entry q4_gdn_step_f32(
	.param .u64 p_state,
	.param .u64 p_q,
	.param .u64 p_k,
	.param .u64 p_v,
	.param .u64 p_decay,
	.param .u64 p_beta,
	.param .u64 p_y,
	.param .u32 p_nk,
	.param .u32 p_nv,
	.param .u32 p_dim
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<20>;
	.reg .f32 	%f<18>;
	.reg .b64 	%rd<20>;

	ld.param.u64 	%rd1, [p_state];
	ld.param.u64 	%rd2, [p_q];
	ld.param.u64 	%rd3, [p_k];
	ld.param.u64 	%rd4, [p_v];
	ld.param.u64 	%rd5, [p_decay];
	ld.param.u64 	%rd6, [p_beta];
	ld.param.u64 	%rd7, [p_y];
	ld.param.u32 	%r1, [p_nk];
	ld.param.u32 	%r2, [p_nv];
	ld.param.u32 	%r3, [p_dim];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;
	cvta.to.global.u64 	%rd7, %rd7;

	mov.u32 	%r4, %tid.x;
	and.b32 	%r5, %r4, 31;
	shr.u32 	%r6, %r4, 5;
	mov.u32 	%r7, %ctaid.x;
	shl.b32 	%r8, %r7, 2;
	add.u32 	%r8, %r8, %r6; // row
	mov.u32 	%r9, %ctaid.y; // hv

	setp.ge.u32 	%p1, %r9, %r2;
	@%p1 bra 	Q4G_EXIT;
	setp.ge.u32 	%p1, %r8, %r3;
	@%p1 bra 	Q4G_EXIT;

	// Modulo head mapping: hk = hv % nk
	rem.u32 	%r11, %r9, %r1;

	mul.wide.u32 	%rd8, %r9, 4;
	add.s64 	%rd9, %rd5, %rd8;
	ld.global.f32 	%f1, [%rd9];
	add.s64 	%rd9, %rd6, %rd8;
	ld.global.f32 	%f2, [%rd9];
	mad.lo.u32 	%r12, %r9, %r3, %r8;
	mul.wide.u32 	%rd10, %r12, 4;
	add.s64 	%rd11, %rd4, %rd10;
	ld.global.f32 	%f3, [%rd11];

	mul.wide.u32 	%rd12, %r11, %r3;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd13, %rd2, %rd12;
	add.s64 	%rd14, %rd3, %rd12;

	mul.wide.u32 	%rd15, %r12, %r3;
	shl.b64 	%rd15, %rd15, 2;
	add.s64 	%rd16, %rd1, %rd15;

	mov.f32 	%f4, 0f00000000;
	mov.u32 	%r13, %r5;
Q4G_P1:
	setp.ge.u32 	%p2, %r13, %r3;
	@%p2 bra 	Q4G_P1_DONE;
	mul.wide.u32 	%rd17, %r13, 4;
	add.s64 	%rd18, %rd16, %rd17;
	ld.global.f32 	%f5, [%rd18];
	mul.f32 	%f5, %f5, %f1;
	st.global.f32 	[%rd18], %f5;
	add.s64 	%rd19, %rd14, %rd17;
	ld.global.f32 	%f6, [%rd19];
	fma.rn.f32 	%f4, %f5, %f6, %f4;
	add.u32 	%r13, %r13, 32;
	bra 	Q4G_P1;
Q4G_P1_DONE:
	shfl.sync.bfly.b32 	%f7, %f4, 16, 31, -1;
	add.f32 	%f4, %f4, %f7;
	shfl.sync.bfly.b32 	%f7, %f4, 8, 31, -1;
	add.f32 	%f4, %f4, %f7;
	shfl.sync.bfly.b32 	%f7, %f4, 4, 31, -1;
	add.f32 	%f4, %f4, %f7;
	shfl.sync.bfly.b32 	%f7, %f4, 2, 31, -1;
	add.f32 	%f4, %f4, %f7;
	shfl.sync.bfly.b32 	%f7, %f4, 1, 31, -1;
	add.f32 	%f4, %f4, %f7;

	sub.f32 	%f8, %f3, %f4;
	mul.f32 	%f8, %f8, %f2;

	mov.f32 	%f9, 0f00000000;
	mov.u32 	%r13, %r5;
Q4G_P2:
	setp.ge.u32 	%p2, %r13, %r3;
	@%p2 bra 	Q4G_P2_DONE;
	mul.wide.u32 	%rd17, %r13, 4;
	add.s64 	%rd18, %rd16, %rd17;
	ld.global.f32 	%f5, [%rd18];
	add.s64 	%rd19, %rd14, %rd17;
	ld.global.f32 	%f6, [%rd19];
	fma.rn.f32 	%f5, %f6, %f8, %f5;
	st.global.f32 	[%rd18], %f5;
	add.s64 	%rd19, %rd13, %rd17;
	ld.global.f32 	%f10, [%rd19];
	fma.rn.f32 	%f9, %f5, %f10, %f9;
	add.u32 	%r13, %r13, 32;
	bra 	Q4G_P2;
Q4G_P2_DONE:
	shfl.sync.bfly.b32 	%f7, %f9, 16, 31, -1;
	add.f32 	%f9, %f9, %f7;
	shfl.sync.bfly.b32 	%f7, %f9, 8, 31, -1;
	add.f32 	%f9, %f9, %f7;
	shfl.sync.bfly.b32 	%f7, %f9, 4, 31, -1;
	add.f32 	%f9, %f9, %f7;
	shfl.sync.bfly.b32 	%f7, %f9, 2, 31, -1;
	add.f32 	%f9, %f9, %f7;
	shfl.sync.bfly.b32 	%f7, %f9, 1, 31, -1;
	add.f32 	%f9, %f9, %f7;

	setp.eq.u32 	%p3, %r5, 0;
	@!%p3 bra 	Q4G_EXIT;
	add.s64 	%rd11, %rd7, %rd10;
	st.global.f32 	[%rd11], %f9;
Q4G_EXIT:
	ret;
}

// 21) q4_embed_f32(w_f32, tok_ids, out, vocab, hidden, batch)
//     Direct F32 token embedding lookup. grid = (ceil(hidden/256), batch, 1), block = (256, 1, 1).
.visible .entry q4_embed_f32(
	.param .u64 p_w,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u32 p_vocab,
	.param .u32 p_hidden,
	.param .u32 p_batch
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<10>;
	.reg .f32 	%f<2>;
	.reg .b64 	%rd<10>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_ids];
	ld.param.u64 	%rd3, [p_out];
	ld.param.u32 	%r1, [p_vocab];
	ld.param.u32 	%r2, [p_hidden];
	ld.param.u32 	%r3, [p_batch];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ntid.x;
	mov.u32 	%r6, %tid.x;
	mad.lo.u32 	%r7, %r4, %r5, %r6; // col
	mov.u32 	%r8, %ctaid.y;      // batch
	setp.ge.u32 	%p1, %r7, %r2;
	@%p1 bra 	EMBF_EXIT;
	setp.ge.u32 	%p1, %r8, %r3;
	@%p1 bra 	EMBF_EXIT;

	mul.wide.u32 	%rd4, %r8, 4;
	add.s64 	%rd4, %rd2, %rd4;
	ld.global.u32 	%r9, [%rd4];
	setp.ge.u32 	%p2, %r9, %r1;
	@%p2 mov.u32 	%r9, 0;

	mul.wide.u32 	%rd5, %r9, %r2;
	cvt.u64.u32 	%rd6, %r7;
	add.u64 	%rd5, %rd5, %rd6;
	shl.b64 	%rd5, %rd5, 2;
	add.s64 	%rd7, %rd1, %rd5;
	ld.global.f32 	%f1, [%rd7];

	mul.wide.u32 	%rd8, %r8, %r2;
	add.u64 	%rd8, %rd8, %rd6;
	shl.b64 	%rd8, %rd8, 2;
	add.s64 	%rd9, %rd3, %rd8;
	st.global.f32 	[%rd9], %f1;
EMBF_EXIT:
	ret;
}

// 22) q4_mtp_eh_concat_f32(e_norm, h_norm, eh_out, hidden, hc)
//     Builds [hc, 2*hidden] rows `[e_norm ; h_norm[c]]` for `blk.40.nextn.eh_proj`.
//     grid = (ceil((2*hidden)/256), hc, 1), block = (256, 1, 1).
.visible .entry q4_mtp_eh_concat_f32(
	.param .u64 p_e,
	.param .u64 p_h,
	.param .u64 p_out,
	.param .u32 p_hidden,
	.param .u32 p_hc
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<11>;
	.reg .f32 	%f<2>;
	.reg .b64 	%rd<8>;

	ld.param.u64 	%rd1, [p_e];
	ld.param.u64 	%rd2, [p_h];
	ld.param.u64 	%rd3, [p_out];
	ld.param.u32 	%r1, [p_hidden];
	ld.param.u32 	%r2, [p_hc];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.u32 	%r6, %r3, %r4, %r5; // j in 0..2*hidden
	mov.u32 	%r7, %ctaid.y;      // stream c
	shl.b32 	%r8, %r1, 1;
	setp.ge.u32 	%p1, %r6, %r8;
	@%p1 bra 	MTPC_EXIT;
	setp.ge.u32 	%p1, %r7, %r2;
	@%p1 bra 	MTPC_EXIT;

	setp.lt.u32 	%p2, %r6, %r1;
	@%p2 bra 	MTPC_E;
	sub.u32 	%r9, %r6, %r1;
	mad.lo.u32 	%r10, %r7, %r1, %r9;
	mul.wide.u32 	%rd4, %r10, 4;
	add.s64 	%rd5, %rd2, %rd4;
	ld.global.f32 	%f1, [%rd5];
	bra 	MTPC_ST;
MTPC_E:
	mul.wide.u32 	%rd4, %r6, 4;
	add.s64 	%rd5, %rd1, %rd4;
	ld.global.f32 	%f1, [%rd5];
MTPC_ST:
	mad.lo.u32 	%r10, %r7, %r8, %r6;
	mul.wide.u32 	%rd6, %r10, 4;
	add.s64 	%rd7, %rd3, %rd6;
	st.global.f32 	[%rd7], %f1;
MTPC_EXIT:
	ret;
}

// 23) q4_f32_gemm_f32(w, x, y, rows, cols, batch)
//     Batched F32 matrix multiply: y[b, row] = dot(w[row, :], x[b, :]).
//     Exact same warp-butterfly FMA order as q4_f32_gemv_f32.
//     grid = (rows, batch, 1), block = (32, 1, 1).
.visible .entry q4_f32_gemm_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_y,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .u32 p_batch
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<10>;
	.reg .f32 	%f<6>;
	.reg .b64 	%rd<13>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_x];
	ld.param.u64 	%rd3, [p_y];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.u32 	%r7, [p_batch];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r6, %ctaid.y;
	mov.u32 	%r4, %tid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	F32GM_EXIT;
	setp.ge.u32 	%p1, %r6, %r7;
	@%p1 bra 	F32GM_EXIT;

	mul.wide.u32 	%rd4, %r3, %r2;
	shl.b64 	%rd4, %rd4, 2;
	add.s64 	%rd5, %rd1, %rd4;

	mul.wide.u32 	%rd10, %r6, %r2;
	shl.b64 	%rd10, %rd10, 2;
	add.s64 	%rd11, %rd2, %rd10;

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r5, %r4;
F32GM_LOOP:
	setp.ge.u32 	%p2, %r5, %r2;
	@%p2 bra 	F32GM_REDUCE;
	mul.wide.u32 	%rd6, %r5, 4;
	add.s64 	%rd7, %rd5, %rd6;
	ld.global.f32 	%f2, [%rd7];
	add.s64 	%rd8, %rd11, %rd6;
	ld.global.f32 	%f3, [%rd8];
	fma.rn.f32 	%f1, %f2, %f3, %f1;
	add.u32 	%r5, %r5, 32;
	bra 	F32GM_LOOP;
F32GM_REDUCE:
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

	setp.ne.u32 	%p2, %r4, 0;
	@%p2 bra 	F32GM_EXIT;
	mul.wide.u32 	%rd12, %r6, %r1;
	cvt.u64.u32 	%rd9, %r3;
	add.u64 	%rd9, %rd12, %rd9;
	shl.b64 	%rd9, %rd9, 2;
	add.s64 	%rd9, %rd3, %rd9;
	st.global.f32 	[%rd9], %f1;
F32GM_EXIT:
	ret;
}

// 24) q4_copy_words_f32(src, dst, src_off, dst_off, n)
//     Copies n 32-bit words (f32/u32) at arbitrary 4-byte offsets on-stream.
//     grid = (ceil(n / 256), 1, 1), block = (256, 1, 1).
.visible .entry q4_copy_words_f32(
	.param .u64 p_src,
	.param .u64 p_dst,
	.param .u32 p_src_off,
	.param .u32 p_dst_off,
	.param .u32 p_n
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<9>;
	.reg .b64 	%rd<9>;

	ld.param.u64 	%rd1, [p_src];
	ld.param.u64 	%rd2, [p_dst];
	ld.param.u32 	%r1, [p_src_off];
	ld.param.u32 	%r2, [p_dst_off];
	ld.param.u32 	%r3, [p_n];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;

	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ntid.x;
	mov.u32 	%r6, %tid.x;
	mad.lo.u32 	%r7, %r4, %r5, %r6;
	setp.ge.u32 	%p1, %r7, %r3;
	@%p1 bra 	CPW_EXIT;

	cvt.u64.u32 	%rd3, %r1;
	cvt.u64.u32 	%rd4, %r7;
	add.u64 	%rd5, %rd3, %rd4;
	shl.b64 	%rd5, %rd5, 2;
	add.s64 	%rd5, %rd1, %rd5;
	ld.global.b32 	%r8, [%rd5];

	cvt.u64.u32 	%rd6, %r2;
	add.u64 	%rd7, %rd6, %rd4;
	shl.b64 	%rd7, %rd7, 2;
	add.s64 	%rd7, %rd2, %rd7;
	st.global.b32 	[%rd7], %r8;
CPW_EXIT:
	ret;
}
";

/// Declared PTX kernel entry names in [`TEXT`], in exact source order.
pub const ENTRIES: &[&str] = &[
    "q4_f32_gemv_f32",
    "q4_embed_iq4nl_f32",
    "q4_hc_init_f32",
    "q4_hc_norm_f32",
    "q4_hc_split_silu_f32",
    "q4_hc_pre_gated_f32",
    "q4_hc_post_combine_f32",
    "q4_ple_gate_val_f32",
    "q4_ple_dilated_conv_add_f32",
    "q4_gdn_alpha_beta_decay_f32",
    "q4_gdn_norm_sigmoid_f32",
    "q4_qsa_qgate_k_rope_kv_f32",
    "q4_qsa_idx_pool_k_f32",
    "q4_qsa_idx_q_norm_rope_f32",
    "q4_qsa_idx_score_f32",
    "q4_qsa_attn_gated_f32",
    "q4_moe_swiglu_f32",
    "q4_moe_combine_shexp_f32",
    "q4_fwht_512_mode_f32",
    "q4_gdn_step_f32",
    "q4_embed_f32",
    "q4_mtp_eh_concat_f32",
    "q4_f32_gemm_f32",
    "q4_copy_words_f32",
];
