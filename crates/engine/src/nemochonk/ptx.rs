//! Direct CUDA PTX 7.8 (`sm_80`) compute kernels for **`NemoChonk-Nano-95B-A7B`**
//! (`Mistral 5 Preview` / `mistral_large5`).
//!
//! Zero C++, zero `nvcc`, pure safe Rust, audited
//! by `tests/kernel_verify.rs`:
//! - Native register-only **MXFP4** (`E2M1` + `UE8M0` block-32, 1 warp = 1 MX block)
//!   with fused BF16-rounded tanh-clamped squared ReLU (`w1`) and weighted
//!   latent accumulation (`w2`)
//! - Native register-only **MXFP8** (`E4M3FN` + `UE8M0` block-32, 1 warp = 1 MX block)
//! - Vectorized **BF16** and **F32** GEMV
//! - 3-stream Bounded **Wide Residual** fused read+RMSNorm and write
//! - **Gated DeltaProduct (`num_householder = 3`)** causal `conv1d` + SiLU,
//!   rank-3 Householder FP32 recurrence, and `o_norm` (`norm_before_gate = false`)
//! - **NoPE MQA-1** + **DSA Lightning Indexer** (standard LayerNorm `q_input_norm`/
//!   `k_norm`, `ReLU(q . k)` scoring, online-softmax sparse/dense MQA).
#![forbid(unsafe_code)]
#![allow(clippy::doc_markdown, reason = "PTX kernel names and GPU acronyms")]

use core::ffi::CStr;

/// Declared CUDA PTX kernel entry names in [`TEXT`], in exact source order.
pub const ENTRIES: &[&str] = &[
    "nc_bf16_gemv_f32",
    "nc_f32_gemv_f32",
    "nc_mxfp8_gemv_f32",
    "nc_mxfp4_gemv_f32",
    "nc_mxfp4_w2_accum_f32",
    "nc_wide_read_rmsnorm_f32",
    "nc_wide_write_f32",
    "nc_rmsnorm_f32",
    "nc_layernorm_f32",
    "nc_clamped_relu2_f32",
    "nc_gdp_conv1d_silu_f32",
    "nc_gdp_recur_h3_f32",
    "nc_gdp_gated_rmsnorm_f32",
    "nc_dsa_indexer_scores_f32",
    "nc_sdsa_mqa_attn_f32",
    "nc_vec_add_f32",
    "nc_eh_concat_f32",
    "nc_init_streams_f32",
    "nc_store_kv_row_f32",
    "nc_store_idx_k_f32",
];

/// NUL-terminated PTX 7.8 (`sm_80`) source for all 20 `NemoChonk` kernels.
pub const TEXT: &CStr = cr"//
// NemoChonk-Nano-95B-A7B (Mistral 5 Preview) CUDA kernels (PTX ISA 7.8, sm_80+).
//
.version 7.8
.target sm_80
.address_size 64

// 1) nc_bf16_gemv_f32(w_bf16, x_f32, y_f32, rows, cols)
//    One warp per output row. Loads 2 BF16 weights per lane per step (cols % 2 == 0).
//    grid = (rows, 1, 1), block = (32, 1, 1).
.visible .entry nc_bf16_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_y,
	.param .u32 p_rows,
	.param .u32 p_cols
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<14>;
	.reg .f32 	%f<8>;
	.reg .b64 	%rd<12>;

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
	@%p1 bra 	NC_BF16_EXIT;

	// row byte offset = row * cols * 2
	mul.wide.u32 	%rd4, %r3, %r2;
	shl.b64 	%rd4, %rd4, 1;
	add.s64 	%rd5, %rd1, %rd4;

	shr.u32 	%r5, %r2, 1; // pairs = cols / 2
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r6, %r4;
NC_BF16_LOOP:
	setp.ge.u32 	%p2, %r6, %r5;
	@%p2 bra 	NC_BF16_RED;
	mul.wide.u32 	%rd6, %r6, 4;
	add.s64 	%rd7, %rd5, %rd6;
	ld.global.u32 	%r7, [%rd7];
	shl.b32 	%r8, %r7, 16;
	and.b32 	%r9, %r7, 0xffff0000;
	mov.b32 	%f2, %r8;
	mov.b32 	%f3, %r9;
	mul.wide.u32 	%rd8, %r6, 8;
	add.s64 	%rd9, %rd2, %rd8;
	ld.global.v2.f32 	{%f4, %f5}, [%rd9];
	fma.rn.f32 	%f1, %f2, %f4, %f1;
	fma.rn.f32 	%f1, %f3, %f5, %f1;
	add.u32 	%r6, %r6, 32;
	bra 	NC_BF16_LOOP;
NC_BF16_RED:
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

	setp.ne.u32 	%p2, %r4, 0;
	@%p2 bra 	NC_BF16_EXIT;
	mul.wide.u32 	%rd10, %r3, 4;
	add.s64 	%rd10, %rd3, %rd10;
	st.global.f32 	[%rd10], %f1;
NC_BF16_EXIT:
	ret;
}

// 2) nc_f32_gemv_f32(w_f32, x_f32, y_f32, rows, cols)
//    One warp per output row. grid = (rows, 1, 1), block = (32, 1, 1).
.visible .entry nc_f32_gemv_f32(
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
	@%p1 bra 	NC_F32G_EXIT;

	mul.wide.u32 	%rd4, %r3, %r2;
	shl.b64 	%rd4, %rd4, 2;
	add.s64 	%rd5, %rd1, %rd4;

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r5, %r4;
NC_F32G_LOOP:
	setp.ge.u32 	%p2, %r5, %r2;
	@%p2 bra 	NC_F32G_RED;
	mul.wide.u32 	%rd6, %r5, 4;
	add.s64 	%rd7, %rd5, %rd6;
	ld.global.f32 	%f2, [%rd7];
	add.s64 	%rd8, %rd2, %rd6;
	ld.global.f32 	%f3, [%rd8];
	fma.rn.f32 	%f1, %f2, %f3, %f1;
	add.u32 	%r5, %r5, 32;
	bra 	NC_F32G_LOOP;
NC_F32G_RED:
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
	@%p2 bra 	NC_F32G_EXIT;
	mul.wide.u32 	%rd9, %r3, 4;
	add.s64 	%rd9, %rd3, %rd9;
	st.global.f32 	[%rd9], %f1;
NC_F32G_EXIT:
	ret;
}

// 3) nc_mxfp8_gemv_f32(w_u8, scales_u8, x_f32, y_f32, rows, cols)
//    One warp = 1 exact 32-element MXFP8 block. Register-only E4M3FN + UE8M0 decode.
//    grid = (rows, 1, 1), block = (32, 1, 1). cols must be a multiple of 32.
.visible .entry nc_mxfp8_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_s,
	.param .u64 p_x,
	.param .u64 p_y,
	.param .u32 p_rows,
	.param .u32 p_cols
)
{
	.reg .pred 	%p<7>;
	.reg .b32 	%r<26>;
	.reg .f32 	%f<10>;
	.reg .b64 	%rd<14>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_s];
	ld.param.u64 	%rd3, [p_x];
	ld.param.u64 	%rd4, [p_y];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %tid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	NC_MX8_EXIT;

	shr.u32 	%r5, %r2, 5; // n_blocks = cols / 32
	mul.wide.u32 	%rd5, %r3, %r2;
	add.s64 	%rd6, %rd1, %rd5; // w_row base
	mul.wide.u32 	%rd7, %r3, %r5;
	add.s64 	%rd8, %rd2, %rd7; // s_row base

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r6, 0;
NC_MX8_LOOP:
	setp.ge.u32 	%p2, %r6, %r5;
	@%p2 bra 	NC_MX8_RED;

	// UE8M0 scale: e==0 -> 0x00400000, e==0xff -> 0x7fc00000 (NaN), else e << 23
	cvt.u64.u32 	%rd9, %r6;
	add.s64 	%rd9, %rd8, %rd9;
	ld.global.u8 	%r7, [%rd9];
	setp.eq.u32 	%p3, %r7, 0;
	setp.eq.u32 	%p5, %r7, 255;
	shl.b32 	%r8, %r7, 23;
	selp.b32 	%r9, 0x00400000, %r8, %p3;
	selp.b32 	%r9, 0x7fc00000, %r9, %p5;
	mov.b32 	%f2, %r9; // scale

	// Load E4M3FN byte for col = b*32 + tid
	shl.b32 	%r10, %r6, 5;
	add.u32 	%r10, %r10, %r4;
	cvt.u64.u32 	%rd10, %r10;
	add.s64 	%rd11, %rd6, %rd10;
	ld.global.u8 	%r11, [%rd11];

	// Decode E4M3FN -> f32 in registers:
	// sign = (u & 0x80) << 24; exp = (u >> 3) & 0xF; mant = u & 0x7
	// (u & 0x7f) == 0x7f -> qNaN (0x7fc00000)
	and.b32 	%r19, %r11, 0x7f;
	setp.eq.u32 	%p6, %r19, 0x7f;
	and.b32 	%r12, %r11, 0x80;
	shl.b32 	%r12, %r12, 24;
	shr.u32 	%r13, %r11, 3;
	and.b32 	%r13, %r13, 0x0f;
	and.b32 	%r14, %r11, 0x07;
	setp.eq.u32 	%p4, %r13, 0;
	// Normal path: ((exp + 120) << 23) | (mant << 20)
	add.u32 	%r15, %r13, 120;
	shl.b32 	%r15, %r15, 23;
	shl.b32 	%r16, %r14, 20;
	or.b32 	%r17, %r15, %r16;
	mov.b32 	%f3, %r17;
	// Subnormal path: float(mant) * 2^-9 (0x3b000000)
	cvt.rn.f32.u32 	%f4, %r14;
	mul.f32 	%f4, %f4, 0f3b000000;
	selp.f32 	%f5, %f4, %f3, %p4;
	mov.b32 	%r18, %f5;
	or.b32 	%r18, %r18, %r12;
	selp.b32 	%r18, 0x7fc00000, %r18, %p6;
	mov.b32 	%f5, %r18;

	// x[col] * (w_val * scale)
	shl.b64 	%rd12, %rd10, 2;
	add.s64 	%rd12, %rd3, %rd12;
	ld.global.f32 	%f6, [%rd12];
	mul.f32 	%f7, %f5, %f2;
	fma.rn.f32 	%f1, %f7, %f6, %f1;

	add.u32 	%r6, %r6, 1;
	bra 	NC_MX8_LOOP;
NC_MX8_RED:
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

	setp.ne.u32 	%p2, %r4, 0;
	@%p2 bra 	NC_MX8_EXIT;
	mul.wide.u32 	%rd13, %r3, 4;
	add.s64 	%rd13, %rd4, %rd13;
	st.global.f32 	[%rd13], %f1;
NC_MX8_EXIT:
	ret;
}

// 4) nc_mxfp4_gemv_f32(w_u8, scales_u8, x_f32, y_f32, rows, cols, clamp_scale)
//    One warp = 1 exact 32-element MXFP4 block (16 packed bytes + 1 UE8M0 scale).
//    Register-only E2M1 decode (even in low nibble, odd in high nibble).
//    If clamp_scale > 0.0, applies fused BF16-rounded clamped ReLU^2 before store!
//    grid = (rows, 1, 1), block = (32, 1, 1). cols must be a multiple of 32.
.visible .entry nc_mxfp4_gemv_f32(
	.param .u64 p_w,
	.param .u64 p_s,
	.param .u64 p_x,
	.param .u64 p_y,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .f32 p_clamp
)
{
	.reg .pred 	%p<8>;
	.reg .b32 	%r<26>;
	.reg .f32 	%f<16>;
	.reg .b64 	%rd<14>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_s];
	ld.param.u64 	%rd3, [p_x];
	ld.param.u64 	%rd4, [p_y];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.f32 	%f10, [p_clamp];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %tid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	NC_MX4_EXIT;

	shr.u32 	%r5, %r2, 5; // n_blocks = cols / 32
	shr.u32 	%r20, %r2, 1; // w_row_bytes = cols / 2
	mul.wide.u32 	%rd5, %r3, %r20;
	add.s64 	%rd6, %rd1, %rd5;
	mul.wide.u32 	%rd7, %r3, %r5;
	add.s64 	%rd8, %rd2, %rd7;

	shr.u32 	%r21, %r4, 1; // byte within 16-byte block
	and.b32 	%r22, %r4, 1; // 0 = low nibble, 1 = high nibble
	shl.b32 	%r22, %r22, 2; // shift 0 or 4

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r6, 0;
NC_MX4_LOOP:
	setp.ge.u32 	%p2, %r6, %r5;
	@%p2 bra 	NC_MX4_RED;

	// UE8M0 scale: e==0 -> 0x00400000, e==0xff -> 0x7fc00000 (NaN), else e << 23
	cvt.u64.u32 	%rd9, %r6;
	add.s64 	%rd9, %rd8, %rd9;
	ld.global.u8 	%r7, [%rd9];
	setp.eq.u32 	%p3, %r7, 0;
	setp.eq.u32 	%p7, %r7, 255;
	shl.b32 	%r8, %r7, 23;
	selp.b32 	%r9, 0x00400000, %r8, %p3;
	selp.b32 	%r9, 0x7fc00000, %r9, %p7;
	mov.b32 	%f2, %r9;

	// Load packed E2M1 byte at b*16 + (tid >> 1)
	shl.b32 	%r10, %r6, 4;
	add.u32 	%r10, %r10, %r21;
	cvt.u64.u32 	%rd10, %r10;
	add.s64 	%rd11, %rd6, %rd10;
	ld.global.u8 	%r11, [%rd11];
	shr.u32 	%r11, %r11, %r22;
	and.b32 	%r11, %r11, 0x0f;

	// Inline E2M1 decode: sign=(nib&8)<<28, exp=(nib>>1)&3, mant=nib&1
	and.b32 	%r12, %r11, 8;
	shl.b32 	%r12, %r12, 28;
	shr.u32 	%r13, %r11, 1;
	and.b32 	%r13, %r13, 3;
	and.b32 	%r14, %r11, 1;
	setp.eq.u32 	%p4, %r13, 0;
	add.u32 	%r15, %r13, 126;
	shl.b32 	%r15, %r15, 23;
	shl.b32 	%r16, %r14, 22;
	or.b32 	%r17, %r15, %r16;
	// exp==0: mant==0 -> 0.0, mant==1 -> 0.5 (0x3f000000)
	setp.ne.u32 	%p5, %r14, 0;
	selp.b32 	%r18, 0x3f000000, 0, %p5;
	selp.b32 	%r19, %r18, %r17, %p4;
	or.b32 	%r19, %r19, %r12;
	mov.b32 	%f5, %r19;

	// x[b*32 + tid]
	shl.b32 	%r23, %r6, 5;
	add.u32 	%r23, %r23, %r4;
	mul.wide.u32 	%rd12, %r23, 4;
	add.s64 	%rd12, %rd3, %rd12;
	ld.global.f32 	%f6, [%rd12];
	mul.f32 	%f7, %f5, %f2;
	fma.rn.f32 	%f1, %f7, %f6, %f1;

	add.u32 	%r6, %r6, 1;
	bra 	NC_MX4_LOOP;
NC_MX4_RED:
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

	setp.ne.u32 	%p2, %r4, 0;
	@%p2 bra 	NC_MX4_EXIT;

	// Optional fused clamped ReLU^2 if clamp_scale > 0.0
	setp.le.f32 	%p6, %f10, 0f00000000;
	@%p6 bra 	NC_MX4_STORE;
	// If val <= 0.0 -> 0.0
	setp.le.f32 	%p6, %f1, 0f00000000;
	@%p6 bra 	NC_MX4_ZERO;
	// z = val / clamp; e = exp(-2*z); tanh = (1 - e) / (1 + e)
	div.rn.f32 	%f11, %f1, %f10;
	mul.f32 	%f11, %f11, 0fc038aa3b; // -2 * log2(e) = -2.88539008
	ex2.approx.f32 	%f12, %f11;
	sub.f32 	%f13, 0f3f800000, %f12;
	add.f32 	%f14, 0f3f800000, %f12;
	div.rn.f32 	%f13, %f13, %f14;
	mul.f32 	%f15, %f10, %f13;
	// Round to BF16 round-to-nearest-even then square!
	mov.b32 	%r24, %f15;
	shr.u32 	%r25, %r24, 16;
	and.b32 	%r25, %r25, 1;
	add.u32 	%r25, %r25, 0x7fff;
	add.u32 	%r24, %r24, %r25;
	and.b32 	%r24, %r24, 0xffff0000;
	mov.b32 	%f15, %r24;
	mul.f32 	%f1, %f15, %f15;
	bra 	NC_MX4_STORE;
NC_MX4_ZERO:
	mov.f32 	%f1, 0f00000000;
NC_MX4_STORE:
	mul.wide.u32 	%rd13, %r3, 4;
	add.s64 	%rd13, %rd4, %rd13;
	st.global.f32 	[%rd13], %f1;
NC_MX4_EXIT:
	ret;
}

// 5) nc_mxfp4_w2_accum_f32(w2_u8, scales_u8, h_f32, acc_f32, rows, cols, weight, zero_init)
//    Fused MXFP4 w2 @ h with weighted accumulation:
//    if zero_init != 0: acc[row] = weight * dot; else: acc[row] += weight * dot.
//    grid = (rows, 1, 1), block = (32, 1, 1).
.visible .entry nc_mxfp4_w2_accum_f32(
	.param .u64 p_w,
	.param .u64 p_s,
	.param .u64 p_x,
	.param .u64 p_acc,
	.param .u32 p_rows,
	.param .u32 p_cols,
	.param .f32 p_weight,
	.param .u32 p_zero_init
)
{
	.reg .pred 	%p<8>;
	.reg .b32 	%r<25>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<14>;

	ld.param.u64 	%rd1, [p_w];
	ld.param.u64 	%rd2, [p_s];
	ld.param.u64 	%rd3, [p_x];
	ld.param.u64 	%rd4, [p_acc];
	ld.param.u32 	%r1, [p_rows];
	ld.param.u32 	%r2, [p_cols];
	ld.param.f32 	%f10, [p_weight];
	ld.param.u32 	%r24, [p_zero_init];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %tid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	NC_W2A_EXIT;

	shr.u32 	%r5, %r2, 5;
	shr.u32 	%r20, %r2, 1;
	mul.wide.u32 	%rd5, %r3, %r20;
	add.s64 	%rd6, %rd1, %rd5;
	mul.wide.u32 	%rd7, %r3, %r5;
	add.s64 	%rd8, %rd2, %rd7;

	shr.u32 	%r21, %r4, 1;
	and.b32 	%r22, %r4, 1;
	shl.b32 	%r22, %r22, 2;

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r6, 0;
NC_W2A_LOOP:
	setp.ge.u32 	%p2, %r6, %r5;
	@%p2 bra 	NC_W2A_RED;

	cvt.u64.u32 	%rd9, %r6;
	add.s64 	%rd9, %rd8, %rd9;
	ld.global.u8 	%r7, [%rd9];
	setp.eq.u32 	%p3, %r7, 0;
	setp.eq.u32 	%p7, %r7, 255;
	shl.b32 	%r8, %r7, 23;
	selp.b32 	%r9, 0x00400000, %r8, %p3;
	selp.b32 	%r9, 0x7fc00000, %r9, %p7;
	mov.b32 	%f2, %r9;

	shl.b32 	%r10, %r6, 4;
	add.u32 	%r10, %r10, %r21;
	cvt.u64.u32 	%rd10, %r10;
	add.s64 	%rd11, %rd6, %rd10;
	ld.global.u8 	%r11, [%rd11];
	shr.u32 	%r11, %r11, %r22;
	and.b32 	%r11, %r11, 0x0f;

	and.b32 	%r12, %r11, 8;
	shl.b32 	%r12, %r12, 28;
	shr.u32 	%r13, %r11, 1;
	and.b32 	%r13, %r13, 3;
	and.b32 	%r14, %r11, 1;
	setp.eq.u32 	%p4, %r13, 0;
	add.u32 	%r15, %r13, 126;
	shl.b32 	%r15, %r15, 23;
	shl.b32 	%r16, %r14, 22;
	or.b32 	%r17, %r15, %r16;
	setp.ne.u32 	%p5, %r14, 0;
	selp.b32 	%r18, 0x3f000000, 0, %p5;
	selp.b32 	%r19, %r18, %r17, %p4;
	or.b32 	%r19, %r19, %r12;
	mov.b32 	%f5, %r19;

	shl.b32 	%r23, %r6, 5;
	add.u32 	%r23, %r23, %r4;
	mul.wide.u32 	%rd12, %r23, 4;
	add.s64 	%rd12, %rd3, %rd12;
	ld.global.f32 	%f6, [%rd12];
	mul.f32 	%f7, %f5, %f2;
	fma.rn.f32 	%f1, %f7, %f6, %f1;

	add.u32 	%r6, %r6, 1;
	bra 	NC_W2A_LOOP;
NC_W2A_RED:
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

	setp.ne.u32 	%p2, %r4, 0;
	@%p2 bra 	NC_W2A_EXIT;
	mul.wide.u32 	%rd13, %r3, 4;
	add.s64 	%rd13, %rd4, %rd13;
	setp.ne.u32 	%p6, %r24, 0;
	@%p6 bra 	NC_W2A_INIT;
	ld.global.f32 	%f11, [%rd13];
	fma.rn.f32 	%f11, %f10, %f1, %f11;
	st.global.f32 	[%rd13], %f11;
	bra 	NC_W2A_EXIT;
NC_W2A_INIT:
	mul.f32 	%f11, %f10, %f1;
	st.global.f32 	[%rd13], %f11;
NC_W2A_EXIT:
	ret;
}

// 6) nc_wide_read_rmsnorm_f32(streams, read_logit, norm_w, out, dim, num_streams, eps)
//    Fuses wide-residual weighted sum + RMSNorm in one CTA.
//    grid = (1, 1, 1), block = (256, 1, 1).
.visible .entry nc_wide_read_rmsnorm_f32(
	.param .u64 p_streams,
	.param .u64 p_rlogit,
	.param .u64 p_nw,
	.param .u64 p_out,
	.param .u32 p_dim,
	.param .u32 p_ns,
	.param .f32 p_eps
)
{
	.shared .f32 s_red[8];
	.shared .f32 s_fac[8];
	.reg .pred 	%p<4>;
	.reg .b32 	%r<16>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<14>;

	ld.param.u64 	%rd1, [p_streams];
	ld.param.u64 	%rd2, [p_rlogit];
	ld.param.u64 	%rd3, [p_nw];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_dim];
	ld.param.u32 	%r2, [p_ns];
	ld.param.f32 	%f10, [p_eps];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r12, s_fac;
	mov.u32 	%r13, s_red;
	mov.u32 	%r3, %tid.x;
	setp.lt.u32 	%p1, %r3, %r2;
	@!%p1 bra 	NC_WR_SYNC0;
	mul.wide.u32 	%rd5, %r3, 4;
	add.s64 	%rd5, %rd2, %rd5;
	ld.global.f32 	%f1, [%rd5];
	mul.f32 	%f1, %f1, 0fbfb8aa3b; // -log2(e)
	ex2.approx.f32 	%f2, %f1;
	add.f32 	%f2, %f2, 0f3f800000;
	rcp.rn.f32 	%f2, %f2;
	shl.b32 	%r4, %r3, 2;
	add.u32 	%r4, %r12, %r4;
	st.shared.f32 	[%r4], %f2;
NC_WR_SYNC0:
	bar.sync 	0;

	// Pass 1: mix streams -> out (temp) and accumulate sum_sq
	mov.f32 	%f3, 0f00000000;
	mov.u32 	%r5, %r3;
NC_WR_P1:
	setp.ge.u32 	%p1, %r5, %r1;
	@%p1 bra 	NC_WR_REDUCE;
	mov.f32 	%f4, 0f00000000;
	mov.u32 	%r6, 0;
NC_WR_S1:
	setp.ge.u32 	%p2, %r6, %r2;
	@%p2 bra 	NC_WR_S1_END;
	shl.b32 	%r7, %r6, 2;
	add.u32 	%r7, %r12, %r7;
	ld.shared.f32 	%f5, [%r7];
	mul.lo.u32 	%r8, %r6, %r1;
	add.u32 	%r8, %r8, %r5;
	mul.wide.u32 	%rd6, %r8, 4;
	add.s64 	%rd6, %rd1, %rd6;
	ld.global.f32 	%f6, [%rd6];
	fma.rn.f32 	%f4, %f5, %f6, %f4;
	add.u32 	%r6, %r6, 1;
	bra 	NC_WR_S1;
NC_WR_S1_END:
	mul.wide.u32 	%rd7, %r5, 4;
	add.s64 	%rd7, %rd4, %rd7;
	st.global.f32 	[%rd7], %f4;
	fma.rn.f32 	%f3, %f4, %f4, %f3;
	add.u32 	%r5, %r5, 256;
	bra 	NC_WR_P1;

NC_WR_REDUCE:
	shfl.sync.bfly.b32 	%f7, %f3, 16, 31, -1;
	add.f32 	%f3, %f3, %f7;
	shfl.sync.bfly.b32 	%f7, %f3, 8, 31, -1;
	add.f32 	%f3, %f3, %f7;
	shfl.sync.bfly.b32 	%f7, %f3, 4, 31, -1;
	add.f32 	%f3, %f3, %f7;
	shfl.sync.bfly.b32 	%f7, %f3, 2, 31, -1;
	add.f32 	%f3, %f3, %f7;
	shfl.sync.bfly.b32 	%f7, %f3, 1, 31, -1;
	add.f32 	%f3, %f3, %f7;

	and.b32 	%r9, %r3, 31;
	shr.u32 	%r10, %r3, 5;
	setp.eq.u32 	%p2, %r9, 0;
	@!%p2 bra 	NC_WR_SYNC1;
	shl.b32 	%r11, %r10, 2;
	add.u32 	%r11, %r13, %r11;
	st.shared.f32 	[%r11], %f3;
NC_WR_SYNC1:
	bar.sync 	0;

	mov.f32 	%f8, 0f00000000;
	mov.u32 	%r6, 0;
NC_WR_WRED:
	setp.ge.u32 	%p2, %r6, 8;
	@%p2 bra 	NC_WR_P2_INIT;
	shl.b32 	%r7, %r6, 2;
	add.u32 	%r7, %r13, %r7;
	ld.shared.f32 	%f9, [%r7];
	add.f32 	%f8, %f8, %f9;
	add.u32 	%r6, %r6, 1;
	bra 	NC_WR_WRED;

NC_WR_P2_INIT:
	cvt.rn.f32.u32 	%f9, %r1;
	div.rn.f32 	%f8, %f8, %f9;
	add.f32 	%f8, %f8, %f10;
	sqrt.rn.f32 	%f8, %f8;
	rcp.rn.f32 	%f8, %f8; // inv_rms

	mov.u32 	%r5, %r3;
NC_WR_P2:
	setp.ge.u32 	%p1, %r5, %r1;
	@%p1 bra 	NC_WR_EXIT;
	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd9, %rd4, %rd8;
	ld.global.f32 	%f4, [%rd9];
	add.s64 	%rd10, %rd3, %rd8;
	ld.global.f32 	%f5, [%rd10];
	mul.f32 	%f4, %f4, %f8;
	mul.f32 	%f4, %f4, %f5;
	st.global.f32 	[%rd9], %f4;
	add.u32 	%r5, %r5, 256;
	bra 	NC_WR_P2;
NC_WR_EXIT:
	ret;
}

// 7) nc_wide_write_f32(streams, update, write_logit, retention_logit, dim, num_streams, max_forget)
//    grid = (ceil(dim / 256), num_streams, 1), block = (256, 1, 1).
.visible .entry nc_wide_write_f32(
	.param .u64 p_streams,
	.param .u64 p_update,
	.param .u64 p_wlogit,
	.param .u64 p_rlogit,
	.param .u32 p_dim,
	.param .u32 p_ns,
	.param .f32 p_max_forget
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<8>;
	.reg .f32 	%f<10>;
	.reg .b64 	%rd<10>;

	ld.param.u64 	%rd1, [p_streams];
	ld.param.u64 	%rd2, [p_update];
	ld.param.u64 	%rd3, [p_wlogit];
	ld.param.u64 	%rd4, [p_rlogit];
	ld.param.u32 	%r1, [p_dim];
	ld.param.u32 	%r2, [p_ns];
	ld.param.f32 	%f9, [p_max_forget];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %tid.x;
	mad.lo.u32 	%r5, %r3, 256, %r4;
	mov.u32 	%r6, %ctaid.y;
	setp.ge.u32 	%p1, %r5, %r1;
	setp.ge.u32 	%p2, %r6, %r2;
	or.pred 	%p1, %p1, %p2;
	@%p1 bra 	NC_WW_EXIT;

	// write = 2 * sigmoid(w_logit[s])
	mul.wide.u32 	%rd5, %r6, 4;
	add.s64 	%rd6, %rd3, %rd5;
	ld.global.f32 	%f1, [%rd6];
	mul.f32 	%f1, %f1, 0fbfb8aa3b;
	ex2.approx.f32 	%f2, %f1;
	add.f32 	%f2, %f2, 0f3f800000;
	rcp.rn.f32 	%f2, %f2;
	mul.f32 	%f2, %f2, 0f40000000; // 2 * sigmoid(w)

	// retention = 1 - max_forget * sigmoid(-ret_logit[s])
	add.s64 	%rd7, %rd4, %rd5;
	ld.global.f32 	%f3, [%rd7];
	mul.f32 	%f3, %f3, 0f3fb8aa3b; // +log2(e) since sigmoid(-g) = 1 / (1 + exp(g))
	ex2.approx.f32 	%f4, %f3;
	add.f32 	%f4, %f4, 0f3f800000;
	rcp.rn.f32 	%f4, %f4;
	mul.f32 	%f4, %f4, %f9;
	sub.f32 	%f5, 0f3f800000, %f4; // retention

	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd8, %rd2, %rd8;
	ld.global.f32 	%f6, [%rd8]; // update[i]

	mul.lo.u32 	%r7, %r6, %r1;
	add.u32 	%r7, %r7, %r5;
	mul.wide.u32 	%rd9, %r7, 4;
	add.s64 	%rd9, %rd1, %rd9;
	ld.global.f32 	%f7, [%rd9];
	mul.f32 	%f7, %f7, %f5;
	fma.rn.f32 	%f8, %f2, %f6, %f7;
	st.global.f32 	[%rd9], %f8;
NC_WW_EXIT:
	ret;
}

// 8) nc_rmsnorm_f32(x, norm_w, out, dim, eps, round_in_bf16)
//    grid = (1, 1, 1), block = (256, 1, 1).
.visible .entry nc_rmsnorm_f32(
	.param .u64 p_x,
	.param .u64 p_nw,
	.param .u64 p_out,
	.param .u32 p_dim,
	.param .f32 p_eps,
	.param .u32 p_rbf16
)
{
	.shared .f32 s_red[8];
	.reg .pred 	%p<5>;
	.reg .b32 	%r<16>;
	.reg .f32 	%f<9>;
	.reg .b64 	%rd<10>;

	ld.param.u64 	%rd1, [p_x];
	ld.param.u64 	%rd2, [p_nw];
	ld.param.u64 	%rd3, [p_out];
	ld.param.u32 	%r1, [p_dim];
	ld.param.f32 	%f8, [p_eps];
	ld.param.u32 	%r2, [p_rbf16];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r12, s_red;
	mov.u32 	%r3, %tid.x;
	setp.ne.u32 	%p3, %r2, 0;

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r4, %r3;
NC_RN_P1:
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	NC_RN_RED;
	mul.wide.u32 	%rd4, %r4, 4;
	add.s64 	%rd5, %rd1, %rd4;
	ld.global.f32 	%f2, [%rd5];
	@!%p3 bra 	NC_RN_NR1;
	mov.b32 	%r10, %f2;
	and.b32 	%r14, %r10, 0x7fffffff;
	setp.gt.u32 	%p4, %r14, 0x7f800000;
	or.b32 	%r15, %r10, 0x00400000;
	and.b32 	%r15, %r15, 0xffff0000;
	shr.u32 	%r11, %r10, 16;
	and.b32 	%r11, %r11, 1;
	add.u32 	%r11, %r11, 0x7fff;
	add.u32 	%r10, %r10, %r11;
	and.b32 	%r10, %r10, 0xffff0000;
	selp.b32 	%r10, %r15, %r10, %p4;
	mov.b32 	%f2, %r10;
NC_RN_NR1:
	fma.rn.f32 	%f1, %f2, %f2, %f1;
	add.u32 	%r4, %r4, 256;
	bra 	NC_RN_P1;

NC_RN_RED:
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

	and.b32 	%r5, %r3, 31;
	shr.u32 	%r6, %r3, 5;
	setp.eq.u32 	%p2, %r5, 0;
	@!%p2 bra 	NC_RN_SYNC;
	shl.b32 	%r7, %r6, 2;
	add.u32 	%r7, %r12, %r7;
	st.shared.f32 	[%r7], %f1;
NC_RN_SYNC:
	bar.sync 	0;

	mov.f32 	%f4, 0f00000000;
	mov.u32 	%r8, 0;
NC_RN_SUM:
	setp.ge.u32 	%p2, %r8, 8;
	@%p2 bra 	NC_RN_P2_INIT;
	shl.b32 	%r9, %r8, 2;
	add.u32 	%r9, %r12, %r9;
	ld.shared.f32 	%f5, [%r9];
	add.f32 	%f4, %f4, %f5;
	add.u32 	%r8, %r8, 1;
	bra 	NC_RN_SUM;

NC_RN_P2_INIT:
	cvt.rn.f32.u32 	%f5, %r1;
	div.rn.f32 	%f4, %f4, %f5;
	add.f32 	%f4, %f4, %f8;
	sqrt.rn.f32 	%f4, %f4;
	rcp.rn.f32 	%f4, %f4;

	mov.u32 	%r4, %r3;
NC_RN_P2:
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	NC_RN_EXIT;
	mul.wide.u32 	%rd4, %r4, 4;
	add.s64 	%rd5, %rd1, %rd4;
	ld.global.f32 	%f2, [%rd5];
	@!%p3 bra 	NC_RN_NR2;
	mov.b32 	%r10, %f2;
	and.b32 	%r14, %r10, 0x7fffffff;
	setp.gt.u32 	%p4, %r14, 0x7f800000;
	or.b32 	%r15, %r10, 0x00400000;
	and.b32 	%r15, %r15, 0xffff0000;
	shr.u32 	%r11, %r10, 16;
	and.b32 	%r11, %r11, 1;
	add.u32 	%r11, %r11, 0x7fff;
	add.u32 	%r10, %r10, %r11;
	and.b32 	%r10, %r10, 0xffff0000;
	selp.b32 	%r10, %r15, %r10, %p4;
	mov.b32 	%f2, %r10;
NC_RN_NR2:
	add.s64 	%rd6, %rd2, %rd4;
	ld.global.f32 	%f6, [%rd6];
	mul.f32 	%f7, %f2, %f4;
	mul.f32 	%f7, %f7, %f6;
	add.s64 	%rd7, %rd3, %rd4;
	st.global.f32 	[%rd7], %f7;
	add.u32 	%r4, %r4, 256;
	bra 	NC_RN_P2;
NC_RN_EXIT:
	ret;
}

// 9) nc_layernorm_f32(x, w, b, out, dim, eps)
//    Standard LayerNorm with mean subtraction + bias (for DSA indexer q_input_norm & k_norm).
//    grid = (1, 1, 1), block = (256, 1, 1).
.visible .entry nc_layernorm_f32(
	.param .u64 p_x,
	.param .u64 p_w,
	.param .u64 p_b,
	.param .u64 p_out,
	.param .u32 p_dim,
	.param .f32 p_eps
)
{
	.shared .f32 s_m[8];
	.shared .f32 s_v[8];
	.reg .pred 	%p<3>;
	.reg .b32 	%r<14>;
	.reg .f32 	%f<14>;
	.reg .b64 	%rd<10>;

	ld.param.u64 	%rd1, [p_x];
	ld.param.u64 	%rd2, [p_w];
	ld.param.u64 	%rd3, [p_b];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_dim];
	ld.param.f32 	%f13, [p_eps];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r10, s_m;
	mov.u32 	%r11, s_v;
	mov.u32 	%r2, %tid.x;
	and.b32 	%r5, %r2, 31;
	shr.u32 	%r6, %r2, 5;

	// Pass 1: mean
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r3, %r2;
NC_LN_P1:
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	NC_LN_R1;
	mul.wide.u32 	%rd5, %r3, 4;
	add.s64 	%rd6, %rd1, %rd5;
	ld.global.f32 	%f2, [%rd6];
	add.f32 	%f1, %f1, %f2;
	add.u32 	%r3, %r3, 256;
	bra 	NC_LN_P1;
NC_LN_R1:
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
	setp.eq.u32 	%p2, %r5, 0;
	@!%p2 bra 	NC_LN_S1;
	shl.b32 	%r7, %r6, 2;
	add.u32 	%r7, %r10, %r7;
	st.shared.f32 	[%r7], %f1;
NC_LN_S1:
	bar.sync 	0;
	mov.f32 	%f4, 0f00000000;
	mov.u32 	%r8, 0;
NC_LN_M1:
	setp.ge.u32 	%p2, %r8, 8;
	@%p2 bra 	NC_LN_P2_INIT;
	shl.b32 	%r9, %r8, 2;
	add.u32 	%r9, %r10, %r9;
	ld.shared.f32 	%f5, [%r9];
	add.f32 	%f4, %f4, %f5;
	add.u32 	%r8, %r8, 1;
	bra 	NC_LN_M1;
NC_LN_P2_INIT:
	cvt.rn.f32.u32 	%f5, %r1;
	div.rn.f32 	%f4, %f4, %f5; // mean

	// Pass 2: var
	mov.f32 	%f6, 0f00000000;
	mov.u32 	%r3, %r2;
NC_LN_P2:
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	NC_LN_R2;
	mul.wide.u32 	%rd5, %r3, 4;
	add.s64 	%rd6, %rd1, %rd5;
	ld.global.f32 	%f2, [%rd6];
	sub.f32 	%f7, %f2, %f4;
	fma.rn.f32 	%f6, %f7, %f7, %f6;
	add.u32 	%r3, %r3, 256;
	bra 	NC_LN_P2;
NC_LN_R2:
	shfl.sync.bfly.b32 	%f3, %f6, 16, 31, -1;
	add.f32 	%f6, %f6, %f3;
	shfl.sync.bfly.b32 	%f3, %f6, 8, 31, -1;
	add.f32 	%f6, %f6, %f3;
	shfl.sync.bfly.b32 	%f3, %f6, 4, 31, -1;
	add.f32 	%f6, %f6, %f3;
	shfl.sync.bfly.b32 	%f3, %f6, 2, 31, -1;
	add.f32 	%f6, %f6, %f3;
	shfl.sync.bfly.b32 	%f3, %f6, 1, 31, -1;
	add.f32 	%f6, %f6, %f3;
	setp.eq.u32 	%p2, %r5, 0;
	@!%p2 bra 	NC_LN_S2;
	shl.b32 	%r7, %r6, 2;
	add.u32 	%r7, %r11, %r7;
	st.shared.f32 	[%r7], %f6;
NC_LN_S2:
	bar.sync 	0;
	mov.f32 	%f8, 0f00000000;
	mov.u32 	%r8, 0;
NC_LN_V1:
	setp.ge.u32 	%p2, %r8, 8;
	@%p2 bra 	NC_LN_P3_INIT;
	shl.b32 	%r9, %r8, 2;
	add.u32 	%r9, %r11, %r9;
	ld.shared.f32 	%f9, [%r9];
	add.f32 	%f8, %f8, %f9;
	add.u32 	%r8, %r8, 1;
	bra 	NC_LN_V1;
NC_LN_P3_INIT:
	div.rn.f32 	%f8, %f8, %f5;
	add.f32 	%f8, %f8, %f13;
	sqrt.rn.f32 	%f8, %f8;
	rcp.rn.f32 	%f8, %f8; // rstd

	mov.u32 	%r3, %r2;
NC_LN_P3:
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	NC_LN_EXIT;
	mul.wide.u32 	%rd5, %r3, 4;
	add.s64 	%rd6, %rd1, %rd5;
	ld.global.f32 	%f2, [%rd6];
	add.s64 	%rd7, %rd2, %rd5;
	ld.global.f32 	%f10, [%rd7];
	add.s64 	%rd8, %rd3, %rd5;
	ld.global.f32 	%f11, [%rd8];
	sub.f32 	%f7, %f2, %f4;
	mul.f32 	%f7, %f7, %f8;
	fma.rn.f32 	%f12, %f7, %f10, %f11;
	add.s64 	%rd9, %rd4, %rd5;
	st.global.f32 	[%rd9], %f12;
	add.u32 	%r3, %r3, 256;
	bra 	NC_LN_P3;
NC_LN_EXIT:
	ret;
}

// 10) nc_clamped_relu2_f32(x, len, clamp_scale)
//     In-place: relu(bf16(clamp * tanh(x / clamp)))^2.
//     grid = (ceil(len / 256), 1, 1), block = (256, 1, 1).
.visible .entry nc_clamped_relu2_f32(
	.param .u64 p_x,
	.param .u32 p_len,
	.param .f32 p_clamp
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<7>;
	.reg .f32 	%f<8>;
	.reg .b64 	%rd<4>;

	ld.param.u64 	%rd1, [p_x];
	ld.param.u32 	%r1, [p_len];
	ld.param.f32 	%f1, [p_clamp];
	cvta.to.global.u64 	%rd1, %rd1;

	mov.u32 	%r2, %ctaid.x;
	mov.u32 	%r3, %tid.x;
	mad.lo.u32 	%r4, %r2, 256, %r3;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	NC_CR_EXIT;

	mul.wide.u32 	%rd2, %r4, 4;
	add.s64 	%rd3, %rd1, %rd2;
	ld.global.f32 	%f2, [%rd3];
	setp.le.f32 	%p2, %f2, 0f00000000;
	@%p2 bra 	NC_CR_ZERO;
	div.rn.f32 	%f3, %f2, %f1;
	mul.f32 	%f3, %f3, 0fc038aa3b; // -2 * log2(e)
	ex2.approx.f32 	%f4, %f3;
	sub.f32 	%f5, 0f3f800000, %f4;
	add.f32 	%f6, 0f3f800000, %f4;
	div.rn.f32 	%f5, %f5, %f6;
	mul.f32 	%f7, %f1, %f5;
	mov.b32 	%r5, %f7;
	shr.u32 	%r6, %r5, 16;
	and.b32 	%r6, %r6, 1;
	add.u32 	%r6, %r6, 0x7fff;
	add.u32 	%r5, %r5, %r6;
	and.b32 	%r5, %r5, 0xffff0000;
	mov.b32 	%f7, %r5;
	mul.f32 	%f7, %f7, %f7;
	st.global.f32 	[%rd3], %f7;
	bra 	NC_CR_EXIT;
NC_CR_ZERO:
	st.global.f32 	[%rd3], 0f00000000;
NC_CR_EXIT:
	ret;
}

// 11) nc_gdp_conv1d_silu_f32(q_raw, k_raw, v_raw, q_w, k_w, v_w, conv_buf,
//                            q_out, k_out, v_out, q_dim, k_dim, v_dim, kernel)
//     Causal depthwise conv1d + SiLU over [q | k | v], shifting conv_buf in place.
//     grid = (ceil((q_dim + k_dim + v_dim) / 256), 1, 1), block = (256, 1, 1).
.visible .entry nc_gdp_conv1d_silu_f32(
	.param .u64 p_qr,
	.param .u64 p_kr,
	.param .u64 p_vr,
	.param .u64 p_qw,
	.param .u64 p_kw,
	.param .u64 p_vw,
	.param .u64 p_buf,
	.param .u64 p_qo,
	.param .u64 p_ko,
	.param .u64 p_vo,
	.param .u32 p_qd,
	.param .u32 p_kd,
	.param .u32 p_vd,
	.param .u32 p_kern
)
{
	.reg .pred 	%p<5>;
	.reg .b32 	%r<16>;
	.reg .f32 	%f<8>;
	.reg .b64 	%rd<22>;

	ld.param.u64 	%rd1, [p_qr];
	ld.param.u64 	%rd2, [p_kr];
	ld.param.u64 	%rd3, [p_vr];
	ld.param.u64 	%rd4, [p_qw];
	ld.param.u64 	%rd5, [p_kw];
	ld.param.u64 	%rd6, [p_vw];
	ld.param.u64 	%rd7, [p_buf];
	ld.param.u64 	%rd8, [p_qo];
	ld.param.u64 	%rd9, [p_ko];
	ld.param.u64 	%rd10, [p_vo];
	ld.param.u32 	%r1, [p_qd];
	ld.param.u32 	%r2, [p_kd];
	ld.param.u32 	%r3, [p_vd];
	ld.param.u32 	%r4, [p_kern];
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

	add.u32 	%r5, %r1, %r2;
	add.u32 	%r6, %r5, %r3; // conv_dim
	mov.u32 	%r7, %ctaid.x;
	mov.u32 	%r8, %tid.x;
	mad.lo.u32 	%r9, %r7, 256, %r8; // c
	setp.ge.u32 	%p1, %r9, %r6;
	@%p1 bra 	NC_CV_EXIT;

	// Select (raw_ptr, w_ptr, out_ptr, local_idx)
	setp.lt.u32 	%p2, %r9, %r1;
	@%p2 bra 	NC_CV_Q;
	setp.lt.u32 	%p3, %r9, %r5;
	@%p3 bra 	NC_CV_K;
	sub.u32 	%r10, %r9, %r5;
	mov.u64 	%rd11, %rd3;
	mov.u64 	%rd12, %rd6;
	mov.u64 	%rd13, %rd10;
	bra 	NC_CV_RUN;
NC_CV_Q:
	mov.u32 	%r10, %r9;
	mov.u64 	%rd11, %rd1;
	mov.u64 	%rd12, %rd4;
	mov.u64 	%rd13, %rd8;
	bra 	NC_CV_RUN;
NC_CV_K:
	sub.u32 	%r10, %r9, %r1;
	mov.u64 	%rd11, %rd2;
	mov.u64 	%rd12, %rd5;
	mov.u64 	%rd13, %rd9;

NC_CV_RUN:
	// raw_in = raw_ptr[local_idx]
	mul.wide.u32 	%rd14, %r10, 4;
	add.s64 	%rd15, %rd11, %rd14;
	ld.global.f32 	%f1, [%rd15];

	// w_row = w_ptr + local_idx * kernel * 4
	mul.wide.u32 	%rd16, %r10, %r4;
	shl.b64 	%rd16, %rd16, 2;
	add.s64 	%rd16, %rd12, %rd16;

	sub.u32 	%r11, %r4, 1; // hist = kernel - 1
	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r12, 0;
NC_CV_TAP:
	setp.ge.u32 	%p4, %r12, %r11;
	@%p4 bra 	NC_CV_LAST;
	mul.lo.u32 	%r13, %r12, %r6;
	add.u32 	%r13, %r13, %r9;
	mul.wide.u32 	%rd17, %r13, 4;
	add.s64 	%rd17, %rd7, %rd17;
	ld.global.f32 	%f3, [%rd17];
	mul.wide.u32 	%rd18, %r12, 4;
	add.s64 	%rd18, %rd16, %rd18;
	ld.global.f32 	%f4, [%rd18];
	fma.rn.f32 	%f2, %f3, %f4, %f2;
	add.u32 	%r12, %r12, 1;
	bra 	NC_CV_TAP;

NC_CV_LAST:
	mul.wide.u32 	%rd18, %r11, 4;
	add.s64 	%rd18, %rd16, %rd18;
	ld.global.f32 	%f4, [%rd18];
	fma.rn.f32 	%f2, %f1, %f4, %f2;

	// Shift conv_buf[0..hist-1] left by 1, write raw_in to conv_buf[hist-1]
	sub.u32 	%r14, %r11, 1;
	mov.u32 	%r12, 0;
NC_CV_SHIFT:
	setp.ge.u32 	%p4, %r12, %r14;
	@%p4 bra 	NC_CV_PUSH;
	add.u32 	%r15, %r12, 1;
	mul.lo.u32 	%r13, %r15, %r6;
	add.u32 	%r13, %r13, %r9;
	mul.wide.u32 	%rd19, %r13, 4;
	add.s64 	%rd19, %rd7, %rd19;
	ld.global.f32 	%f5, [%rd19];
	mul.lo.u32 	%r13, %r12, %r6;
	add.u32 	%r13, %r13, %r9;
	mul.wide.u32 	%rd20, %r13, 4;
	add.s64 	%rd20, %rd7, %rd20;
	st.global.f32 	[%rd20], %f5;
	add.u32 	%r12, %r12, 1;
	bra 	NC_CV_SHIFT;
NC_CV_PUSH:
	mul.lo.u32 	%r13, %r14, %r6;
	add.u32 	%r13, %r13, %r9;
	mul.wide.u32 	%rd20, %r13, 4;
	add.s64 	%rd20, %rd7, %rd20;
	st.global.f32 	[%rd20], %f1;

	// SiLU(acc) = acc / (1 + exp(-acc))
	mul.f32 	%f6, %f2, 0fbfb8aa3b;
	ex2.approx.f32 	%f6, %f6;
	add.f32 	%f6, %f6, 0f3f800000;
	div.rn.f32 	%f7, %f2, %f6;
	add.s64 	%rd21, %rd13, %rd14;
	st.global.f32 	[%rd21], %f7;
NC_CV_EXIT:
	ret;
}

// 12) nc_gdp_recur_h3_f32(q, k, v, decay_raw, beta_raw, a_log, dt_bias,
//                         ssm, core_out, hv, dk, dv, nhh, has_lb, lb)
//     One warp per (head h, value row r). grid = (hv, dv, 1), block = (32, 1, 1).
//     k is head-major [hv, nhh, dk], v is head-major [hv, nhh, dv], beta is [hv, nhh].
.visible .entry nc_gdp_recur_h3_f32(
	.param .u64 p_q,
	.param .u64 p_k,
	.param .u64 p_v,
	.param .u64 p_dec,
	.param .u64 p_beta,
	.param .u64 p_alog,
	.param .u64 p_dt,
	.param .u64 p_ssm,
	.param .u64 p_out,
	.param .u32 p_hv,
	.param .u32 p_dk,
	.param .u32 p_dv,
	.param .u32 p_nhh,
	.param .u32 p_has_lb,
	.param .f32 p_lb
)
{
	.reg .pred 	%p<7>;
	.reg .b32 	%r<16>;
	.reg .f32 	%f<23>;
	.reg .b64 	%rd<18>;

	ld.param.u64 	%rd1, [p_q];
	ld.param.u64 	%rd2, [p_k];
	ld.param.u64 	%rd3, [p_v];
	ld.param.u64 	%rd4, [p_dec];
	ld.param.u64 	%rd5, [p_beta];
	ld.param.u64 	%rd6, [p_alog];
	ld.param.u64 	%rd7, [p_dt];
	ld.param.u64 	%rd8, [p_ssm];
	ld.param.u64 	%rd9, [p_out];
	ld.param.u32 	%r1, [p_hv];
	ld.param.u32 	%r2, [p_dk];
	ld.param.u32 	%r3, [p_dv];
	ld.param.u32 	%r4, [p_nhh];
	ld.param.u32 	%r5, [p_has_lb];
	ld.param.f32 	%f19, [p_lb];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;
	cvta.to.global.u64 	%rd7, %rd7;
	cvta.to.global.u64 	%rd8, %rd8;
	cvta.to.global.u64 	%rd9, %rd9;

	mov.u32 	%r6, %ctaid.x; // h
	mov.u32 	%r7, %ctaid.y; // r
	mov.u32 	%r8, %tid.x;   // lane 0..31
	setp.ge.u32 	%p1, %r6, %r1;
	setp.ge.u32 	%p2, %r7, %r3;
	or.pred 	%p1, %p1, %p2;
	@%p1 bra 	NC_GDP_EXIT;

	// Compute alpha = exp(-exp(A_log[h]) * softplus(dec[h] + dt_bias[h]))
	mul.wide.u32 	%rd10, %r6, 4;
	add.s64 	%rd11, %rd4, %rd10;
	ld.global.f32 	%f1, [%rd11];
	add.s64 	%rd11, %rd7, %rd10;
	ld.global.f32 	%f2, [%rd11];
	add.f32 	%f1, %f1, %f2; // x = dec + dt_bias
	setp.gt.f32 	%p3, %f1, 0f41a00000; // x > 20.0
	setp.lt.f32 	%p6, %f1, 0fc1200000; // x < -10.0
	mul.f32 	%f20, %f1, 0f3fb8aa3b;
	ex2.approx.f32 	%f20, %f20; // e = exp(x)
	// Small-x branch (x < -10.0): ln(1 + e) = e - 0.5 * e^2 (no FP32 cancellation!)
	mul.f32 	%f21, %f20, 0fbf000000; // -0.5 * e
	fma.rn.f32 	%f22, %f21, %f20, %f20;
	// Mid-x branch (-10.0 <= x <= 20.0): ln(1 + e)
	add.f32 	%f3, %f20, 0f3f800000;
	lg2.approx.f32 	%f3, %f3;
	mul.f32 	%f3, %f3, 0f3f317218; // ln(1 + exp(x))
	selp.f32 	%f3, %f22, %f3, %p6;
	selp.f32 	%f4, %f1, %f3, %p3; // softplus
	add.s64 	%rd11, %rd6, %rd10;
	ld.global.f32 	%f5, [%rd11]; // a_log
	mul.f32 	%f5, %f5, 0f3fb8aa3b;
	ex2.approx.f32 	%f5, %f5; // exp(a_log)
	neg.f32 	%f5, %f5;
	mul.f32 	%f6, %f5, %f4; // log_decay
	setp.ne.u32 	%p4, %r5, 0;
	max.f32 	%f7, %f6, %f19;
	selp.f32 	%f6, %f7, %f6, %p4;
	mul.f32 	%f6, %f6, 0f3fb8aa3b;
	ex2.approx.f32 	%f8, %f6; // alpha

	// Base pointer for S[h, r, 0..dk]
	mul.lo.u32 	%r9, %r6, %r3;
	add.u32 	%r9, %r9, %r7;
	mul.wide.u32 	%rd12, %r9, %r2;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd12, %rd8, %rd12; // s_row_ptr

	// Step 1: S[h, r, :] *= alpha
	mov.u32 	%r10, %r8;
NC_GDP_DEC:
	setp.ge.u32 	%p3, %r10, %r2;
	@%p3 bra 	NC_GDP_HH_INIT;
	mul.wide.u32 	%rd13, %r10, 4;
	add.s64 	%rd13, %rd12, %rd13;
	ld.global.f32 	%f9, [%rd13];
	mul.f32 	%f9, %f9, %f8;
	st.global.f32 	[%rd13], %f9;
	add.u32 	%r10, %r10, 32;
	bra 	NC_GDP_DEC;

NC_GDP_HH_INIT:
	mov.u32 	%r11, 0; // j = 0..nhh
NC_GDP_HH:
	setp.ge.u32 	%p3, %r11, %r4;
	@%p3 bra 	NC_GDP_Q;

	// head-major index hj = h * nhh + j
	mad.lo.u32 	%r12, %r6, %r4, %r11;
	mul.wide.u32 	%rd14, %r12, %r2;
	shl.b64 	%rd14, %rd14, 2;
	add.s64 	%rd14, %rd2, %rd14; // k_ptr

	// L2 norm of k_ptr[0..dk]
	mov.f32 	%f10, 0f00000000;
	mov.u32 	%r10, %r8;
NC_GDP_KN:
	setp.ge.u32 	%p4, %r10, %r2;
	@%p4 bra 	NC_GDP_KNR;
	mul.wide.u32 	%rd13, %r10, 4;
	add.s64 	%rd13, %rd14, %rd13;
	ld.global.f32 	%f9, [%rd13];
	fma.rn.f32 	%f10, %f9, %f9, %f10;
	add.u32 	%r10, %r10, 32;
	bra 	NC_GDP_KN;
NC_GDP_KNR:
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
	add.f32 	%f10, %f10, 0f358637bd; // 1e-6
	sqrt.rn.f32 	%f10, %f10;
	rcp.rn.f32 	%f12, %f10; // k_inv

	// u = dot(S_row, kq)
	mov.f32 	%f13, 0f00000000;
	mov.u32 	%r10, %r8;
NC_GDP_DOT:
	setp.ge.u32 	%p4, %r10, %r2;
	@%p4 bra 	NC_GDP_DOTR;
	mul.wide.u32 	%rd13, %r10, 4;
	add.s64 	%rd15, %rd12, %rd13;
	ld.global.f32 	%f9, [%rd15];
	add.s64 	%rd16, %rd14, %rd13;
	ld.global.f32 	%f14, [%rd16];
	mul.f32 	%f14, %f14, %f12;
	fma.rn.f32 	%f13, %f9, %f14, %f13;
	add.u32 	%r10, %r10, 32;
	bra 	NC_GDP_DOT;
NC_GDP_DOTR:
	shfl.sync.bfly.b32 	%f11, %f13, 16, 31, -1;
	add.f32 	%f13, %f13, %f11;
	shfl.sync.bfly.b32 	%f11, %f13, 8, 31, -1;
	add.f32 	%f13, %f13, %f11;
	shfl.sync.bfly.b32 	%f11, %f13, 4, 31, -1;
	add.f32 	%f13, %f13, %f11;
	shfl.sync.bfly.b32 	%f11, %f13, 2, 31, -1;
	add.f32 	%f13, %f13, %f11;
	shfl.sync.bfly.b32 	%f11, %f13, 1, 31, -1;
	add.f32 	%f13, %f13, %f11;

	// beta = sigmoid(beta_raw[hj]); v_val = v[hj * dv + r]; coeff = (v_val - u) * beta
	mul.wide.u32 	%rd15, %r12, 4;
	add.s64 	%rd15, %rd5, %rd15;
	ld.global.f32 	%f15, [%rd15];
	mul.f32 	%f15, %f15, 0fbfb8aa3b;
	ex2.approx.f32 	%f15, %f15;
	add.f32 	%f15, %f15, 0f3f800000;
	rcp.rn.f32 	%f15, %f15; // beta

	mad.lo.u32 	%r13, %r12, %r3, %r7;
	mul.wide.u32 	%rd16, %r13, 4;
	add.s64 	%rd16, %rd3, %rd16;
	ld.global.f32 	%f16, [%rd16]; // v_val
	sub.f32 	%f16, %f16, %f13;
	mul.f32 	%f16, %f16, %f15; // coeff

	// S_row += coeff * kq
	mov.u32 	%r10, %r8;
NC_GDP_UPD:
	setp.ge.u32 	%p4, %r10, %r2;
	@%p4 bra 	NC_GDP_HH_NEXT;
	mul.wide.u32 	%rd13, %r10, 4;
	add.s64 	%rd15, %rd12, %rd13;
	ld.global.f32 	%f9, [%rd15];
	add.s64 	%rd16, %rd14, %rd13;
	ld.global.f32 	%f14, [%rd16];
	mul.f32 	%f14, %f14, %f12;
	fma.rn.f32 	%f9, %f16, %f14, %f9;
	st.global.f32 	[%rd15], %f9;
	add.u32 	%r10, %r10, 32;
	bra 	NC_GDP_UPD;
NC_GDP_HH_NEXT:
	add.u32 	%r11, %r11, 1;
	bra 	NC_GDP_HH;

NC_GDP_Q:
	// Read output: dot(S_row, L2Norm(q[h]) * rsqrt(dk))
	mul.wide.u32 	%rd14, %r6, %r2;
	shl.b64 	%rd14, %rd14, 2;
	add.s64 	%rd14, %rd1, %rd14; // q_ptr

	mov.f32 	%f10, 0f00000000;
	mov.u32 	%r10, %r8;
NC_GDP_QN:
	setp.ge.u32 	%p4, %r10, %r2;
	@%p4 bra 	NC_GDP_QNR;
	mul.wide.u32 	%rd13, %r10, 4;
	add.s64 	%rd13, %rd14, %rd13;
	ld.global.f32 	%f9, [%rd13];
	fma.rn.f32 	%f10, %f9, %f9, %f10;
	add.u32 	%r10, %r10, 32;
	bra 	NC_GDP_QN;
NC_GDP_QNR:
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
	add.f32 	%f10, %f10, 0f358637bd; // 1e-6
	sqrt.rn.f32 	%f10, %f10;
	cvt.rn.f32.u32 	%f17, %r2;
	sqrt.rn.f32 	%f17, %f17;
	mul.f32 	%f10, %f10, %f17;
	rcp.rn.f32 	%f12, %f10; // q_inv * scale

	mov.f32 	%f18, 0f00000000;
	mov.u32 	%r10, %r8;
NC_GDP_OUT:
	setp.ge.u32 	%p4, %r10, %r2;
	@%p4 bra 	NC_GDP_OUTR;
	mul.wide.u32 	%rd13, %r10, 4;
	add.s64 	%rd15, %rd12, %rd13;
	ld.global.f32 	%f9, [%rd15];
	add.s64 	%rd16, %rd14, %rd13;
	ld.global.f32 	%f14, [%rd16];
	mul.f32 	%f14, %f14, %f12;
	fma.rn.f32 	%f18, %f9, %f14, %f18;
	add.u32 	%r10, %r10, 32;
	bra 	NC_GDP_OUT;
NC_GDP_OUTR:
	shfl.sync.bfly.b32 	%f11, %f18, 16, 31, -1;
	add.f32 	%f18, %f18, %f11;
	shfl.sync.bfly.b32 	%f11, %f18, 8, 31, -1;
	add.f32 	%f18, %f18, %f11;
	shfl.sync.bfly.b32 	%f11, %f18, 4, 31, -1;
	add.f32 	%f18, %f18, %f11;
	shfl.sync.bfly.b32 	%f11, %f18, 2, 31, -1;
	add.f32 	%f18, %f18, %f11;
	shfl.sync.bfly.b32 	%f11, %f18, 1, 31, -1;
	add.f32 	%f18, %f18, %f11;

	setp.ne.u32 	%p5, %r8, 0;
	@%p5 bra 	NC_GDP_EXIT;
	mul.wide.u32 	%rd17, %r9, 4;
	add.s64 	%rd17, %rd9, %rd17;
	st.global.f32 	[%rd17], %f18;
NC_GDP_EXIT:
	ret;
}

// 13) nc_gdp_gated_rmsnorm_f32(core_out, gate, o_norm_w, out, hv, dv, eps)
//     norm_before_gate = FALSE: RMSNorm_per_head(core_out * silu(gate), eps) * o_norm_w.
//     grid = (hv, 1, 1), block = (32, 1, 1).
.visible .entry nc_gdp_gated_rmsnorm_f32(
	.param .u64 p_core,
	.param .u64 p_gate,
	.param .u64 p_nw,
	.param .u64 p_out,
	.param .u32 p_hv,
	.param .u32 p_dv,
	.param .f32 p_eps
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<8>;
	.reg .f32 	%f<11>;
	.reg .b64 	%rd<12>;

	ld.param.u64 	%rd1, [p_core];
	ld.param.u64 	%rd2, [p_gate];
	ld.param.u64 	%rd3, [p_nw];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_hv];
	ld.param.u32 	%r2, [p_dv];
	ld.param.f32 	%f10, [p_eps];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r3, %ctaid.x; // h
	mov.u32 	%r4, %tid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	NC_GN_EXIT;

	mul.lo.u32 	%r5, %r3, %r2;

	// Pass 1: out[h, r] = core * silu(gate) and accumulate sum_sq
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r6, %r4;
NC_GN_P1:
	setp.ge.u32 	%p2, %r6, %r2;
	@%p2 bra 	NC_GN_RED;
	add.u32 	%r7, %r5, %r6;
	mul.wide.u32 	%rd5, %r7, 4;
	add.s64 	%rd6, %rd1, %rd5;
	ld.global.f32 	%f2, [%rd6];
	add.s64 	%rd7, %rd2, %rd5;
	ld.global.f32 	%f3, [%rd7];
	mul.f32 	%f4, %f3, 0fbfb8aa3b;
	ex2.approx.f32 	%f4, %f4;
	add.f32 	%f4, %f4, 0f3f800000;
	div.rn.f32 	%f4, %f3, %f4; // silu(gate)
	mul.f32 	%f5, %f2, %f4; // gated
	add.s64 	%rd8, %rd4, %rd5;
	st.global.f32 	[%rd8], %f5;
	fma.rn.f32 	%f1, %f5, %f5, %f1;
	add.u32 	%r6, %r6, 32;
	bra 	NC_GN_P1;
NC_GN_RED:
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
	cvt.rn.f32.u32 	%f7, %r2;
	div.rn.f32 	%f1, %f1, %f7;
	add.f32 	%f1, %f1, %f10;
	sqrt.rn.f32 	%f1, %f1;
	rcp.rn.f32 	%f8, %f1; // inv_rms

	mov.u32 	%r6, %r4;
NC_GN_P2:
	setp.ge.u32 	%p2, %r6, %r2;
	@%p2 bra 	NC_GN_EXIT;
	add.u32 	%r7, %r5, %r6;
	mul.wide.u32 	%rd5, %r7, 4;
	add.s64 	%rd8, %rd4, %rd5;
	ld.global.f32 	%f5, [%rd8];
	add.s64 	%rd9, %rd3, %rd5;
	ld.global.f32 	%f9, [%rd9];
	mul.f32 	%f5, %f5, %f8;
	mul.f32 	%f5, %f5, %f9;
	st.global.f32 	[%rd8], %f5;
	add.u32 	%r6, %r6, 32;
	bra 	NC_GN_P2;
NC_GN_EXIT:
	ret;
}

// 14) nc_dsa_indexer_scores_f32(idx_q, idx_k_cache, idx_weights, scores_out,
//                               seq_len, n_heads, head_dim, weights_scale)
//     grid = (seq_len, 1, 1), block = (32, 1, 1).
.visible .entry nc_dsa_indexer_scores_f32(
	.param .u64 p_q,
	.param .u64 p_kcache,
	.param .u64 p_w,
	.param .u64 p_out,
	.param .u32 p_seq,
	.param .u32 p_nh,
	.param .u32 p_hd,
	.param .f32 p_wscale
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<10>;
	.reg .f32 	%f<9>;
	.reg .b64 	%rd<12>;

	ld.param.u64 	%rd1, [p_q];
	ld.param.u64 	%rd2, [p_kcache];
	ld.param.u64 	%rd3, [p_w];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_seq];
	ld.param.u32 	%r2, [p_nh];
	ld.param.u32 	%r3, [p_hd];
	ld.param.f32 	%f8, [p_wscale];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r4, %ctaid.x; // pos
	mov.u32 	%r5, %tid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	NC_IDX_EXIT;

	mul.wide.u32 	%rd5, %r4, %r3;
	shl.b64 	%rd5, %rd5, 2;
	add.s64 	%rd5, %rd2, %rd5; // k_pos ptr

	mov.f32 	%f1, 0f00000000; // total score
	mov.u32 	%r6, 0;
NC_IDX_H:
	setp.ge.u32 	%p2, %r6, %r2;
	@%p2 bra 	NC_IDX_STORE;
	mul.wide.u32 	%rd6, %r6, %r3;
	shl.b64 	%rd6, %rd6, 2;
	add.s64 	%rd6, %rd1, %rd6; // q_h ptr

	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r7, %r5;
NC_IDX_D:
	setp.ge.u32 	%p2, %r7, %r3;
	@%p2 bra 	NC_IDX_DR;
	mul.wide.u32 	%rd7, %r7, 4;
	add.s64 	%rd8, %rd6, %rd7;
	ld.global.f32 	%f3, [%rd8];
	add.s64 	%rd9, %rd5, %rd7;
	ld.global.f32 	%f4, [%rd9];
	fma.rn.f32 	%f2, %f3, %f4, %f2;
	add.u32 	%r7, %r7, 32;
	bra 	NC_IDX_D;
NC_IDX_DR:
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

	max.f32 	%f2, %f2, 0f00000000; // ReLU(dot)
	mul.wide.u32 	%rd10, %r6, 4;
	add.s64 	%rd10, %rd3, %rd10;
	ld.global.f32 	%f6, [%rd10];
	mul.f32 	%f7, %f6, %f8;
	fma.rn.f32 	%f1, %f7, %f2, %f1;
	add.u32 	%r6, %r6, 1;
	bra 	NC_IDX_H;

NC_IDX_STORE:
	setp.ne.u32 	%p2, %r5, 0;
	@%p2 bra 	NC_IDX_EXIT;
	mul.wide.u32 	%rd11, %r4, 4;
	add.s64 	%rd11, %rd4, %rd11;
	st.global.f32 	[%rd11], %f1;
NC_IDX_EXIT:
	ret;
}

// 15) nc_sdsa_mqa_attn_f32(q, k_cache, v_cache, topk_ids, out,
//                          n_heads, head_dim, n_sel, use_topk, scale)
//     Online-softmax NoPE MQA-1 over dense (0..n_sel) or sparse topk_ids[0..n_sel].
//     grid = (n_heads, 1, 1), block = (32, 1, 1).
.visible .entry nc_sdsa_mqa_attn_f32(
	.param .u64 p_q,
	.param .u64 p_kc,
	.param .u64 p_vc,
	.param .u64 p_ids,
	.param .u64 p_out,
	.param .u32 p_nh,
	.param .u32 p_hd,
	.param .u32 p_nsel,
	.param .u32 p_use_topk,
	.param .f32 p_scale
)
{
	.reg .pred 	%p<5>;
	.reg .b32 	%r<14>;
	.reg .f32 	%f<16>;
	.reg .b64 	%rd<16>;

	ld.param.u64 	%rd1, [p_q];
	ld.param.u64 	%rd2, [p_kc];
	ld.param.u64 	%rd3, [p_vc];
	ld.param.u64 	%rd4, [p_ids];
	ld.param.u64 	%rd5, [p_out];
	ld.param.u32 	%r1, [p_nh];
	ld.param.u32 	%r2, [p_hd];
	ld.param.u32 	%r3, [p_nsel];
	ld.param.u32 	%r4, [p_use_topk];
	ld.param.f32 	%f15, [p_scale];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;

	mov.u32 	%r5, %ctaid.x; // h
	mov.u32 	%r6, %tid.x;   // lane 0..31
	setp.ge.u32 	%p1, %r5, %r1;
	@%p1 bra 	NC_MQA_EXIT;

	mul.wide.u32 	%rd6, %r5, %r2;
	shl.b64 	%rd6, %rd6, 2;
	add.s64 	%rd7, %rd1, %rd6; // q_h
	add.s64 	%rd8, %rd5, %rd6; // out_h

	// Zero out_h[0..hd]
	mov.u32 	%r7, %r6;
NC_MQA_ZERO:
	setp.ge.u32 	%p2, %r7, %r2;
	@%p2 bra 	NC_MQA_INIT;
	mul.wide.u32 	%rd9, %r7, 4;
	add.s64 	%rd9, %rd8, %rd9;
	st.global.f32 	[%rd9], 0f00000000;
	add.u32 	%r7, %r7, 32;
	bra 	NC_MQA_ZERO;

NC_MQA_INIT:
	mov.f32 	%f1, 0fff800000; // max_l = -inf
	mov.f32 	%f2, 0f00000000; // sum_exp = 0
	setp.ne.u32 	%p4, %r4, 0;
	mov.u32 	%r8, 0; // si = 0..n_sel
NC_MQA_STEP:
	setp.ge.u32 	%p2, %r8, %r3;
	@%p2 bra 	NC_MQA_NORM;

	mov.u32 	%r9, %r8;
	@!%p4 bra 	NC_MQA_GOTPOS;
	mul.wide.u32 	%rd10, %r8, 4;
	add.s64 	%rd10, %rd4, %rd10;
	ld.global.u32 	%r9, [%rd10];
NC_MQA_GOTPOS:
	mul.wide.u32 	%rd11, %r9, %r2;
	shl.b64 	%rd11, %rd11, 2;
	add.s64 	%rd12, %rd2, %rd11; // k_pos
	add.s64 	%rd13, %rd3, %rd11; // v_pos

	// dot(q_h, k_pos)
	mov.f32 	%f3, 0f00000000;
	mov.u32 	%r7, %r6;
NC_MQA_DOT:
	setp.ge.u32 	%p3, %r7, %r2;
	@%p3 bra 	NC_MQA_DOTR;
	mul.wide.u32 	%rd9, %r7, 4;
	add.s64 	%rd14, %rd7, %rd9;
	ld.global.f32 	%f4, [%rd14];
	add.s64 	%rd15, %rd12, %rd9;
	ld.global.f32 	%f5, [%rd15];
	fma.rn.f32 	%f3, %f4, %f5, %f3;
	add.u32 	%r7, %r7, 32;
	bra 	NC_MQA_DOT;
NC_MQA_DOTR:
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

	mul.f32 	%f7, %f3, %f15; // logit
	max.f32 	%f8, %f1, %f7;  // new_max
	sub.f32 	%f9, %f1, %f8;
	mul.f32 	%f9, %f9, 0f3fb8aa3b;
	ex2.approx.f32 	%f9, %f9; // rescale = exp(old_max - new_max)
	sub.f32 	%f10, %f7, %f8;
	mul.f32 	%f10, %f10, 0f3fb8aa3b;
	ex2.approx.f32 	%f10, %f10; // w = exp(logit - new_max)
	fma.rn.f32 	%f2, %f2, %f9, %f10;
	mov.f32 	%f1, %f8;

	// out_h = out_h * rescale + w * v_pos
	mov.u32 	%r7, %r6;
NC_MQA_ACC:
	setp.ge.u32 	%p3, %r7, %r2;
	@%p3 bra 	NC_MQA_NEXT;
	mul.wide.u32 	%rd9, %r7, 4;
	add.s64 	%rd14, %rd8, %rd9;
	ld.global.f32 	%f11, [%rd14];
	add.s64 	%rd15, %rd13, %rd9;
	ld.global.f32 	%f12, [%rd15];
	mul.f32 	%f11, %f11, %f9;
	fma.rn.f32 	%f11, %f10, %f12, %f11;
	st.global.f32 	[%rd14], %f11;
	add.u32 	%r7, %r7, 32;
	bra 	NC_MQA_ACC;
NC_MQA_NEXT:
	add.u32 	%r8, %r8, 1;
	bra 	NC_MQA_STEP;

NC_MQA_NORM:
	rcp.rn.f32 	%f13, %f2;
	mov.u32 	%r7, %r6;
NC_MQA_NLOOP:
	setp.ge.u32 	%p2, %r7, %r2;
	@%p2 bra 	NC_MQA_EXIT;
	mul.wide.u32 	%rd9, %r7, 4;
	add.s64 	%rd14, %rd8, %rd9;
	ld.global.f32 	%f14, [%rd14];
	mul.f32 	%f14, %f14, %f13;
	st.global.f32 	[%rd14], %f14;
	add.u32 	%r7, %r7, 32;
	bra 	NC_MQA_NLOOP;
NC_MQA_EXIT:
	ret;
}

// 16) nc_vec_add_f32(dst, a, b, len): dst[i] = a[i] + b[i]
.visible .entry nc_vec_add_f32(
	.param .u64 p_dst,
	.param .u64 p_a,
	.param .u64 p_b,
	.param .u32 p_len
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<5>;
	.reg .f32 	%f<4>;
	.reg .b64 	%rd<8>;

	ld.param.u64 	%rd1, [p_dst];
	ld.param.u64 	%rd2, [p_a];
	ld.param.u64 	%rd3, [p_b];
	ld.param.u32 	%r1, [p_len];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r2, %ctaid.x;
	mov.u32 	%r3, %tid.x;
	mad.lo.u32 	%r4, %r2, 256, %r3;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	NC_VA_EXIT;

	mul.wide.u32 	%rd4, %r4, 4;
	add.s64 	%rd5, %rd2, %rd4;
	ld.global.f32 	%f1, [%rd5];
	add.s64 	%rd6, %rd3, %rd4;
	ld.global.f32 	%f2, [%rd6];
	add.f32 	%f3, %f1, %f2;
	add.s64 	%rd7, %rd1, %rd4;
	st.global.f32 	[%rd7], %f3;
NC_VA_EXIT:
	ret;
}

// 17) nc_eh_concat_f32(e, h, out, dim): out[0..dim]=e, out[dim..2*dim]=h
.visible .entry nc_eh_concat_f32(
	.param .u64 p_e,
	.param .u64 p_h,
	.param .u64 p_out,
	.param .u32 p_dim
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<6>;
	.reg .f32 	%f<3>;
	.reg .b64 	%rd<9>;

	ld.param.u64 	%rd1, [p_e];
	ld.param.u64 	%rd2, [p_h];
	ld.param.u64 	%rd3, [p_out];
	ld.param.u32 	%r1, [p_dim];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r2, %ctaid.x;
	mov.u32 	%r3, %tid.x;
	mad.lo.u32 	%r4, %r2, 256, %r3;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	NC_EH_EXIT;

	mul.wide.u32 	%rd4, %r4, 4;
	add.s64 	%rd5, %rd1, %rd4;
	ld.global.f32 	%f1, [%rd5];
	add.s64 	%rd6, %rd3, %rd4;
	st.global.f32 	[%rd6], %f1;

	add.s64 	%rd7, %rd2, %rd4;
	ld.global.f32 	%f2, [%rd7];
	add.u32 	%r5, %r1, %r4;
	mul.wide.u32 	%rd8, %r5, 4;
	add.s64 	%rd8, %rd3, %rd8;
	st.global.f32 	[%rd8], %f2;
NC_EH_EXIT:
	ret;
}

// 18) nc_init_streams_f32(emb, streams, dim, num_streams)
.visible .entry nc_init_streams_f32(
	.param .u64 p_emb,
	.param .u64 p_streams,
	.param .u32 p_dim,
	.param .u32 p_ns
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<8>;
	.reg .f32 	%f<2>;
	.reg .b64 	%rd<6>;

	ld.param.u64 	%rd1, [p_emb];
	ld.param.u64 	%rd2, [p_streams];
	ld.param.u32 	%r1, [p_dim];
	ld.param.u32 	%r2, [p_ns];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %tid.x;
	mad.lo.u32 	%r5, %r3, 256, %r4;
	setp.ge.u32 	%p1, %r5, %r1;
	@%p1 bra 	NC_IS_EXIT;

	mul.wide.u32 	%rd3, %r5, 4;
	add.s64 	%rd4, %rd1, %rd3;
	ld.global.f32 	%f1, [%rd4];
	mov.u32 	%r6, 0;
NC_IS_LOOP:
	setp.ge.u32 	%p2, %r6, %r2;
	@%p2 bra 	NC_IS_EXIT;
	mad.lo.u32 	%r7, %r6, %r1, %r5;
	mul.wide.u32 	%rd5, %r7, 4;
	add.s64 	%rd5, %rd2, %rd5;
	st.global.f32 	[%rd5], %f1;
	add.u32 	%r6, %r6, 1;
	bra 	NC_IS_LOOP;
NC_IS_EXIT:
	ret;
}

// 19) nc_store_kv_row_f32(k_in, v_in, k_cache, v_cache, pos, head_dim)
.visible .entry nc_store_kv_row_f32(
	.param .u64 p_k,
	.param .u64 p_v,
	.param .u64 p_kc,
	.param .u64 p_vc,
	.param .u32 p_pos,
	.param .u32 p_hd
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<6>;
	.reg .f32 	%f<3>;
	.reg .b64 	%rd<11>;

	ld.param.u64 	%rd1, [p_k];
	ld.param.u64 	%rd2, [p_v];
	ld.param.u64 	%rd3, [p_kc];
	ld.param.u64 	%rd4, [p_vc];
	ld.param.u32 	%r1, [p_pos];
	ld.param.u32 	%r2, [p_hd];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %tid.x;
	mad.lo.u32 	%r5, %r3, 256, %r4;
	setp.ge.u32 	%p1, %r5, %r2;
	@%p1 bra 	NC_SKV_EXIT;

	mul.wide.u32 	%rd5, %r5, 4;
	add.s64 	%rd6, %rd1, %rd5;
	ld.global.f32 	%f1, [%rd6];
	add.s64 	%rd7, %rd2, %rd5;
	ld.global.f32 	%f2, [%rd7];

	mul.wide.u32 	%rd8, %r1, %r2;
	shl.b64 	%rd8, %rd8, 2;
	add.s64 	%rd8, %rd8, %rd5;
	add.s64 	%rd9, %rd3, %rd8;
	st.global.f32 	[%rd9], %f1;
	add.s64 	%rd10, %rd4, %rd8;
	st.global.f32 	[%rd10], %f2;
NC_SKV_EXIT:
	ret;
}

// 20) nc_store_idx_k_f32(k_in, idx_k_cache, pos, head_dim)
.visible .entry nc_store_idx_k_f32(
	.param .u64 p_k,
	.param .u64 p_kc,
	.param .u32 p_pos,
	.param .u32 p_hd
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<6>;
	.reg .f32 	%f<2>;
	.reg .b64 	%rd<7>;

	ld.param.u64 	%rd1, [p_k];
	ld.param.u64 	%rd2, [p_kc];
	ld.param.u32 	%r1, [p_pos];
	ld.param.u32 	%r2, [p_hd];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %tid.x;
	mad.lo.u32 	%r5, %r3, 256, %r4;
	setp.ge.u32 	%p1, %r5, %r2;
	@%p1 bra 	NC_SIK_EXIT;

	mul.wide.u32 	%rd3, %r5, 4;
	add.s64 	%rd4, %rd1, %rd3;
	ld.global.f32 	%f1, [%rd4];
	mul.wide.u32 	%rd5, %r1, %r2;
	shl.b64 	%rd5, %rd5, 2;
	add.s64 	%rd5, %rd5, %rd3;
	add.s64 	%rd6, %rd2, %rd5;
	st.global.f32 	[%rd6], %f1;
NC_SIK_EXIT:
	ret;
}
";
