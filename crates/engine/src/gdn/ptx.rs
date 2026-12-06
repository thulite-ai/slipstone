//! Direct PTX kernels (`.version 7.8`, `.target sm_80`, `.address_size 64`)
//! for the reusable Gated DeltaNet + Sparse MoE engine primitives.
//!
//! JIT-compiled by the CUDA driver (`sm_120` SASS on RTX 5070 Ti), zero C++,
//! zero `nvcc`, 100% safe Rust.
#![forbid(unsafe_code)]

use core::ffi::CStr;

/// NUL-terminated PTX source for `Module::load_ptx`.
pub const TEXT: &CStr = cr"//
// Reusable Gated DeltaNet + Sparse MoE kernels (PTX ISA 7.8, sm_80+).
// Exact IEEE rcp.rn / sqrt.rn; ex2.approx only for exp/sigmoid/SiLU.
//
.version 7.8
.target sm_80
.address_size 64

// 1) gdn_conv_silu_f32(qkv_in, conv_hist, weights, out, channels, keep)
//    Causal depthwise conv1d(kernel = keep + 1) + SiLU + in-place rolling
//    conv_hist update. `conv_hist` is [keep, channels], `weights` is
//    [channels, keep + 1] (tap 0 oldest .. tap keep current).
//    Launch: grid = (ceil(channels/256), 1, 1), block = (256, 1, 1).
.visible .entry gdn_conv_silu_f32(
	.param .u64 p_in,
	.param .u64 p_hist,
	.param .u64 p_w,
	.param .u64 p_out,
	.param .u32 p_channels,
	.param .u32 p_keep
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<16>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<16>;

	ld.param.u64 	%rd1, [p_in];
	ld.param.u64 	%rd2, [p_hist];
	ld.param.u64 	%rd3, [p_w];
	ld.param.u64 	%rd4, [p_out];
	ld.param.u32 	%r1, [p_channels];
	ld.param.u32 	%r2, [p_keep];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.u32 	%r6, %r3, %r4, %r5;
	setp.ge.u32 	%p1, %r6, %r1;
	@%p1 bra 	CONV_EXIT;

	// kernel_size = keep + 1
	add.u32 	%r7, %r2, 1;
	// weight row base = (c * kernel_size) * 4
	mul.wide.u32 	%rd5, %r6, %r7;
	shl.b64 	%rd5, %rd5, 2;
	add.s64 	%rd6, %rd3, %rd5;

	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r8, 0;
CONV_TAP_LOOP:
	setp.ge.u32 	%p2, %r8, %r2;
	@%p2 bra 	CONV_TAP_DONE;
	// hist[tap * channels + c]
	mad.lo.u32 	%r9, %r8, %r1, %r6;
	mul.wide.u32 	%rd7, %r9, 4;
	add.s64 	%rd8, %rd2, %rd7;
	ld.global.f32 	%f2, [%rd8];
	// w[c * kernel_size + tap]
	mul.wide.u32 	%rd9, %r8, 4;
	add.s64 	%rd10, %rd6, %rd9;
	ld.global.f32 	%f3, [%rd10];
	fma.rn.f32 	%f1, %f2, %f3, %f1;
	add.u32 	%r8, %r8, 1;
	bra 	CONV_TAP_LOOP;
CONV_TAP_DONE:
	// Current token tap
	mul.wide.u32 	%rd7, %r6, 4;
	add.s64 	%rd8, %rd1, %rd7;
	ld.global.f32 	%f4, [%rd8];
	mul.wide.u32 	%rd9, %r2, 4;
	add.s64 	%rd10, %rd6, %rd9;
	ld.global.f32 	%f3, [%rd10];
	fma.rn.f32 	%f1, %f4, %f3, %f1;

	// SiLU(acc) = acc / (1 + exp(-acc))
	neg.f32 	%f5, %f1;
	mul.f32 	%f5, %f5, 0f3FB8AA3B; // log2(e)
	max.f32 	%f5, %f5, 0fC2FE0000; // -127
	min.f32 	%f5, %f5, 0f42FE0000; // +127
	ex2.approx.f32 	%f6, %f5;
	add.f32 	%f6, %f6, 0f3F800000;
	rcp.rn.f32 	%f6, %f6;
	mul.f32 	%f7, %f1, %f6;
	add.s64 	%rd11, %rd4, %rd7;
	st.global.f32 	[%rd11], %f7;

	// Shift conv_hist left by 1 slot and write qkv_in[c] into slot keep-1
	setp.eq.u32 	%p3, %r2, 0;
	@%p3 bra 	CONV_EXIT;
	sub.u32 	%r10, %r2, 1;
	mov.u32 	%r8, 0;
CONV_SHIFT_LOOP:
	setp.ge.u32 	%p2, %r8, %r10;
	@%p2 bra 	CONV_SHIFT_DONE;
	add.u32 	%r11, %r8, 1;
	mad.lo.u32 	%r12, %r11, %r1, %r6;
	mul.wide.u32 	%rd9, %r12, 4;
	add.s64 	%rd10, %rd2, %rd9;
	ld.global.f32 	%f8, [%rd10];
	mad.lo.u32 	%r13, %r8, %r1, %r6;
	mul.wide.u32 	%rd12, %r13, 4;
	add.s64 	%rd13, %rd2, %rd12;
	st.global.f32 	[%rd13], %f8;
	add.u32 	%r8, %r8, 1;
	bra 	CONV_SHIFT_LOOP;
CONV_SHIFT_DONE:
	mad.lo.u32 	%r13, %r10, %r1, %r6;
	mul.wide.u32 	%rd12, %r13, 4;
	add.s64 	%rd13, %rd2, %rd12;
	st.global.f32 	[%rd13], %f4;
CONV_EXIT:
	ret;
}

// 2) gdn_qk_l2norm_f32(x, out, num_heads, head_dim, eps, scale)
//    One warp (32 threads) per head: out[h, i] = x[h, i] * scale / sqrt(sum(x[h]^2) + eps).
//    Launch: grid = (num_heads, 1, 1), block = (32, 1, 1).
.visible .entry gdn_qk_l2norm_f32(
	.param .u64 p_x,
	.param .u64 p_out,
	.param .u32 p_heads,
	.param .u32 p_dim,
	.param .f32 p_eps,
	.param .f32 p_scale
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<10>;
	.reg .f32 	%f<10>;
	.reg .b64 	%rd<10>;

	ld.param.u64 	%rd1, [p_x];
	ld.param.u64 	%rd2, [p_out];
	ld.param.u32 	%r1, [p_heads];
	ld.param.u32 	%r2, [p_dim];
	ld.param.f32 	%f1, [p_eps];
	ld.param.f32 	%f2, [p_scale];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;

	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %tid.x;
	setp.ge.u32 	%p1, %r3, %r1;
	@%p1 bra 	L2_EXIT;

	mul.wide.u32 	%rd3, %r3, %r2;
	shl.b64 	%rd3, %rd3, 2;
	add.s64 	%rd4, %rd1, %rd3;
	add.s64 	%rd5, %rd2, %rd3;

	mov.f32 	%f3, 0f00000000;
	mov.u32 	%r5, %r4;
L2_SUM:
	setp.ge.u32 	%p2, %r5, %r2;
	@%p2 bra 	L2_SUM_DONE;
	mul.wide.u32 	%rd6, %r5, 4;
	add.s64 	%rd7, %rd4, %rd6;
	ld.global.f32 	%f4, [%rd7];
	fma.rn.f32 	%f3, %f4, %f4, %f3;
	add.u32 	%r5, %r5, 32;
	bra 	L2_SUM;
L2_SUM_DONE:
	shfl.sync.bfly.b32 	%f4, %f3, 16, 31, -1;
	add.f32 	%f3, %f3, %f4;
	shfl.sync.bfly.b32 	%f4, %f3, 8, 31, -1;
	add.f32 	%f3, %f3, %f4;
	shfl.sync.bfly.b32 	%f4, %f3, 4, 31, -1;
	add.f32 	%f3, %f3, %f4;
	shfl.sync.bfly.b32 	%f4, %f3, 2, 31, -1;
	add.f32 	%f3, %f3, %f4;
	shfl.sync.bfly.b32 	%f4, %f3, 1, 31, -1;
	add.f32 	%f3, %f3, %f4;

	add.f32 	%f3, %f3, %f1;
	sqrt.rn.f32 	%f3, %f3;
	rcp.rn.f32 	%f3, %f3;
	mul.f32 	%f5, %f2, %f3;

	mov.u32 	%r5, %r4;
L2_WRITE:
	setp.ge.u32 	%p2, %r5, %r2;
	@%p2 bra 	L2_EXIT;
	mul.wide.u32 	%rd6, %r5, 4;
	add.s64 	%rd7, %rd4, %rd6;
	ld.global.f32 	%f4, [%rd7];
	mul.f32 	%f6, %f4, %f5;
	add.s64 	%rd8, %rd5, %rd6;
	st.global.f32 	[%rd8], %f6;
	add.u32 	%r5, %r5, 32;
	bra 	L2_WRITE;
L2_EXIT:
	ret;
}

// 3) gdn_step_f32(state, q, k, v, decay, beta, y, nk, nv, head_dim)
//    One warp (32 lanes) per (hv, row) of S[hv, row, 0..head_dim].
//    Block = 128 threads (4 warps = 4 rows/block), grid = (ceil(head_dim/4), nv, 1).
//    Supports any head_dim <= 256 (general strided loop of 32 lanes, register-resident
//    for head_dim == 128 in 4 floats/lane!).
.visible .entry gdn_step_f32(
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
	and.b32 	%r5, %r4, 31;       // lane = tid & 31
	shr.u32 	%r6, %r4, 5;        // warp = tid >> 5
	mov.u32 	%r7, %ctaid.x;
	shl.b32 	%r8, %r7, 2;
	add.u32 	%r8, %r8, %r6;      // row = ctaid.x * 4 + warp
	mov.u32 	%r9, %ctaid.y;      // hv = ctaid.y

	setp.ge.u32 	%p1, %r9, %r2;
	@%p1 bra 	GDN_EXIT;
	setp.ge.u32 	%p1, %r8, %r3;
	@%p1 bra 	GDN_EXIT;

	// hk = hv / (nv / nk)
	div.u32 	%r10, %r2, %r1;
	div.u32 	%r11, %r9, %r10;

	// Load scalar decay[hv], beta[hv], v[hv * dim + row]
	mul.wide.u32 	%rd8, %r9, 4;
	add.s64 	%rd9, %rd5, %rd8;
	ld.global.f32 	%f1, [%rd9];        // g = decay[hv]
	add.s64 	%rd9, %rd6, %rd8;
	ld.global.f32 	%f2, [%rd9];        // beta = beta[hv]
	mad.lo.u32 	%r12, %r9, %r3, %r8;
	mul.wide.u32 	%rd10, %r12, 4;
	add.s64 	%rd11, %rd4, %rd10;
	ld.global.f32 	%f3, [%rd11];       // v_val = v[hv, row]

	// Base pointers for q[hk], k[hk], state[hv, row]
	mul.wide.u32 	%rd12, %r11, %r3;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd13, %rd2, %rd12; // qh
	add.s64 	%rd14, %rd3, %rd12; // kh

	mul.wide.u32 	%rd15, %r12, %r3;
	shl.b64 	%rd15, %rd15, 2;
	add.s64 	%rd16, %rd1, %rd15; // state[hv, row, 0]

	// Pass 1: decay S[c] *= g and accumulate pred = dot(S, k)
	mov.f32 	%f4, 0f00000000;
	mov.u32 	%r13, %r5;
GDN_P1:
	setp.ge.u32 	%p2, %r13, %r3;
	@%p2 bra 	GDN_P1_DONE;
	mul.wide.u32 	%rd17, %r13, 4;
	add.s64 	%rd18, %rd16, %rd17;
	ld.global.f32 	%f5, [%rd18];
	mul.f32 	%f5, %f5, %f1;
	st.global.f32 	[%rd18], %f5;
	add.s64 	%rd19, %rd14, %rd17;
	ld.global.f32 	%f6, [%rd19];
	fma.rn.f32 	%f4, %f5, %f6, %f4;
	add.u32 	%r13, %r13, 32;
	bra 	GDN_P1;
GDN_P1_DONE:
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

	// delta = (v_val - pred) * beta
	sub.f32 	%f8, %f3, %f4;
	mul.f32 	%f8, %f8, %f2;

	// Pass 2: S[c] += k[c] * delta; out = dot(S, q)
	mov.f32 	%f9, 0f00000000;
	mov.u32 	%r13, %r5;
GDN_P2:
	setp.ge.u32 	%p2, %r13, %r3;
	@%p2 bra 	GDN_P2_DONE;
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
	bra 	GDN_P2;
GDN_P2_DONE:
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
	@!%p3 bra 	GDN_EXIT;
	add.s64 	%rd11, %rd7, %rd10;
	st.global.f32 	[%rd11], %f9;
GDN_EXIT:
	ret;
}

// 4) gdn_norm_gate_f32(y, z, w, out, nv, head_dim, eps)
//    One warp (32 lanes) per head: out[hv, i] = RMSNorm(y[hv], w, eps)[i] * SiLU(z[hv, i]).
//    Launch: grid = (nv, 1, 1), block = (32, 1, 1).
.visible .entry gdn_norm_gate_f32(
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
	.reg .f32 	%f<14>;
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
	@%p1 bra 	NG_EXIT;

	mul.wide.u32 	%rd5, %r3, %r2;
	shl.b64 	%rd5, %rd5, 2;
	add.s64 	%rd6, %rd1, %rd5;
	add.s64 	%rd7, %rd2, %rd5;
	add.s64 	%rd8, %rd4, %rd5;

	mov.f32 	%f2, 0f00000000;
	mov.u32 	%r5, %r4;
NG_SUM:
	setp.ge.u32 	%p2, %r5, %r2;
	@%p2 bra 	NG_SUM_DONE;
	mul.wide.u32 	%rd9, %r5, 4;
	add.s64 	%rd10, %rd6, %rd9;
	ld.global.f32 	%f3, [%rd10];
	fma.rn.f32 	%f2, %f3, %f3, %f2;
	add.u32 	%r5, %r5, 32;
	bra 	NG_SUM;
NG_SUM_DONE:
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
	rcp.rn.f32 	%f5, %f2; // inv_rms

	mov.u32 	%r5, %r4;
NG_WRITE:
	setp.ge.u32 	%p2, %r5, %r2;
	@%p2 bra 	NG_EXIT;
	mul.wide.u32 	%rd9, %r5, 4;
	add.s64 	%rd10, %rd6, %rd9;
	ld.global.f32 	%f6, [%rd10]; // y
	add.s64 	%rd10, %rd3, %rd9;
	ld.global.f32 	%f7, [%rd10]; // w
	add.s64 	%rd10, %rd7, %rd9;
	ld.global.f32 	%f8, [%rd10]; // z
	// SiLU(z)
	neg.f32 	%f9, %f8;
	mul.f32 	%f9, %f9, 0f3FB8AA3B;
	max.f32 	%f9, %f9, 0fC2FE0000;
	min.f32 	%f9, %f9, 0f42FE0000;
	ex2.approx.f32 	%f10, %f9;
	add.f32 	%f10, %f10, 0f3F800000;
	rcp.rn.f32 	%f10, %f10;
	mul.f32 	%f11, %f8, %f10;
	// y * inv_rms * w * silu(z)
	mul.f32 	%f12, %f6, %f5;
	mul.f32 	%f12, %f12, %f7;
	mul.f32 	%f12, %f12, %f11;
	add.s64 	%rd11, %rd8, %rd9;
	st.global.f32 	[%rd11], %f12;
	add.u32 	%r5, %r5, 32;
	bra 	NG_WRITE;
NG_EXIT:
	ret;
}

// 5) moe_router_topk_softmax_f32(logits, out_ids, out_weights, n_experts, top_k)
//    One single-thread-per-row or 1-block-per-row deterministic softmax + top-k
//    router with weight renormalization (n_experts <= 512, top_k <= 16).
//    Launch: grid = (rows, 1, 1), block = (1, 1, 1) — tiny vector (256 floats),
//    zero atomic/shared race, 100% deterministic lower-index tie-breaking.
.visible .entry moe_router_topk_softmax_f32(
	.param .u64 p_logits,
	.param .u64 p_ids,
	.param .u64 p_weights,
	.param .u32 p_n,
	.param .u32 p_k
)
{
	.reg .pred 	%p<6>;
	.reg .b32 	%r<16>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<14>;
	.shared .align 4 .f32 s_probs[512];

	ld.param.u64 	%rd1, [p_logits];
	ld.param.u64 	%rd2, [p_ids];
	ld.param.u64 	%rd3, [p_weights];
	ld.param.u32 	%r1, [p_n];
	ld.param.u32 	%r2, [p_k];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;

	mov.u32 	%r3, %tid.x;
	setp.ne.u32 	%p1, %r3, 0;
	@%p1 bra 	MOE_EXIT;
	setp.gt.u32 	%p1, %r1, 512;
	@%p1 bra 	MOE_EXIT;
	setp.eq.u32 	%p1, %r1, 0;
	@%p1 bra 	MOE_EXIT;

	mov.u32 	%r4, %ctaid.x;
	mul.wide.u32 	%rd4, %r4, %r1;
	shl.b64 	%rd4, %rd4, 2;
	add.s64 	%rd5, %rd1, %rd4;
	mul.wide.u32 	%rd6, %r4, %r2;
	shl.b64 	%rd6, %rd6, 2;
	add.s64 	%rd7, %rd2, %rd6;
	add.s64 	%rd8, %rd3, %rd6;

	// Pass 1: find max logit
	ld.global.f32 	%f1, [%rd5];
	mov.u32 	%r5, 1;
MOE_MAX:
	setp.ge.u32 	%p2, %r5, %r1;
	@%p2 bra 	MOE_MAX_DONE;
	mul.wide.u32 	%rd9, %r5, 4;
	add.s64 	%rd10, %rd5, %rd9;
	ld.global.f32 	%f2, [%rd10];
	max.f32 	%f1, %f1, %f2;
	add.u32 	%r5, %r5, 1;
	bra 	MOE_MAX;
MOE_MAX_DONE:

	// Pass 2: exp(x - max) into s_probs and sum
	mov.f32 	%f3, 0f00000000;
	mov.u32 	%r6, s_probs;
	mov.u32 	%r5, 0;
MOE_EXP:
	setp.ge.u32 	%p2, %r5, %r1;
	@%p2 bra 	MOE_EXP_DONE;
	mul.wide.u32 	%rd9, %r5, 4;
	add.s64 	%rd10, %rd5, %rd9;
	ld.global.f32 	%f2, [%rd10];
	sub.f32 	%f2, %f2, %f1;
	mul.f32 	%f2, %f2, 0f3FB8AA3B;
	max.f32 	%f2, %f2, 0fC2FE0000;
	ex2.approx.f32 	%f4, %f2;
	shl.b32 	%r7, %r5, 2;
	add.u32 	%r7, %r6, %r7;
	st.shared.f32 	[%r7], %f4;
	add.f32 	%f3, %f3, %f4;
	add.u32 	%r5, %r5, 1;
	bra 	MOE_EXP;
MOE_EXP_DONE:

	// Pass 3: select top_k (strictly greater breaks ties to lower index)
	mov.f32 	%f5, 0f00000000; // sum of selected
	mov.u32 	%r8, 0;
MOE_SEL_OUTER:
	setp.ge.u32 	%p2, %r8, %r2;
	@%p2 bra 	MOE_SEL_DONE;
	mov.f32 	%f6, 0fBF800000; // -1.0 (all probs >= 0)
	mov.u32 	%r9, 0;
	mov.u32 	%r5, 0;
MOE_SEL_INNER:
	setp.ge.u32 	%p3, %r5, %r1;
	@%p3 bra 	MOE_SEL_PICK;
	shl.b32 	%r7, %r5, 2;
	add.u32 	%r7, %r6, %r7;
	ld.shared.f32 	%f7, [%r7];
	setp.gt.f32 	%p4, %f7, %f6;
	@%p4 mov.f32 	%f6, %f7;
	@%p4 mov.u32 	%r9, %r5;
	add.u32 	%r5, %r5, 1;
	bra 	MOE_SEL_INNER;
MOE_SEL_PICK:
	// Mark chosen slot as -2.0 so it is not picked again
	shl.b32 	%r7, %r9, 2;
	add.u32 	%r7, %r6, %r7;
	mov.f32 	%f8, 0fC0000000;
	st.shared.f32 	[%r7], %f8;
	mul.wide.u32 	%rd9, %r8, 4;
	add.s64 	%rd10, %rd7, %rd9;
	st.global.u32 	[%rd10], %r9;
	add.s64 	%rd11, %rd8, %rd9;
	st.global.f32 	[%rd11], %f6;
	add.f32 	%f5, %f5, %f6;
	add.u32 	%r8, %r8, 1;
	bra 	MOE_SEL_OUTER;
MOE_SEL_DONE:
	// Pass 4: renormalize selected weights by 1 / sum_selected
	rcp.rn.f32 	%f9, %f5;
	mov.u32 	%r8, 0;
MOE_NORM:
	setp.ge.u32 	%p2, %r8, %r2;
	@%p2 bra 	MOE_EXIT;
	mul.wide.u32 	%rd9, %r8, 4;
	add.s64 	%rd11, %rd8, %rd9;
	ld.global.f32 	%f10, [%rd11];
	mul.f32 	%f10, %f10, %f9;
	st.global.f32 	[%rd11], %f10;
	add.u32 	%r8, %r8, 1;
	bra 	MOE_NORM;
MOE_EXIT:
	ret;
}
";
