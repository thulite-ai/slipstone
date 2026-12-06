//! The Phase 11 module's PTX text: hand-written kernels, PTX ISA 7.8 for
//! `sm_80` and later, JIT-compiled by the driver for the device that loads
//! it. No C++ and no `nvcc`. Tree speculation's verification (each row's
//! position, convolution taps and attended keys along its own ancestor
//! chain), its commit (the accepted path's states, KV rows and tap rows) and
//! the drafter's runner-up.
#![forbid(unsafe_code)]

/// The Phase 11 module's text, NUL-terminated.
pub(super) const TEXT_P11: &core::ffi::CStr = cr"//
// Inkling 2 Phase 11 kernels, hand-written PTX (no C++, no nvcc). PTX ISA 7.8 for sm_80
// and later, JIT-compiled by the driver for the device it runs on. Every launch is checked by
// the typed wrappers in crates/engine/src/inkling2/p11.rs. The only approximate instruction
// is the base-2 exponential of the drafter's shortlist mass (a planner input, never a token).
//
// A tree's layout is 56 words (p11.rs TREE_WORDS): anc_mask[8], pos_off[8] (a row's depth),
// conv_src[8][4] (a row's four convolution inputs, oldest first: a batch row, or -1..-3 the
// state's latest three) and chain[8] (row i's ancestor at depth d in bits 4d..4d+2). The five
// tree kernels below are earlier kernels with only a row's position, a tap's source row and a
// key's cache slot read from it; every other instruction is the source kernel's, in its order,
// so a row on the accepted path computes the decode step's values bit for bit.
//
.version 7.8
.target sm_80
.address_size 64

// qkv_post_tree_f32: qkv_post_tok_f32 (Phase 6p) with the tree layout's substitutions (see the module's head).
.visible .entry qkv_post_tree_f32(
	.param .u64 qpt_proj,
	.param .u64 qpt_q_scale,
	.param .u64 qpt_k_conv,
	.param .u64 qpt_v_conv,
	.param .u64 qpt_k_state,
	.param .u64 qpt_v_state,
	.param .u64 qpt_rel_scale,
	.param .u64 qpt_rel_proj,
	.param .u64 qpt_q_out,
	.param .u64 qpt_k_out,
	.param .u64 qpt_v_out,
	.param .u64 qpt_rel_out,
	.param .u64 qpt_sink_out,
	.param .u64 qpt_taus,
	.param .u64 qpt_cursor,
	.param .u32 qpt_q_off,
	.param .u32 qpt_k_off,
	.param .u32 qpt_v_off,
	.param .u32 qpt_r_off,
	.param .u32 qpt_kt_off,
	.param .u32 qpt_vt_off,
	.param .u32 qpt_s_off,
	.param .u32 qpt_heads,
	.param .u32 qpt_kv_heads,
	.param .u32 qpt_taps,
	.param .u32 qpt_dynamic,
	.param .u32 qpt_range,
	.param .u32 qpt_d_rel,
	.param .u32 qpt_tau_on,
	.param .u32 qpt_tau_len,
	.param .f32 qpt_qk_clip,
	.param .f32 qpt_rel_clip,
	.param .f32 qpt_eps,
	.param .u32 qpt_proj_stride,
	.param .u64 qpt_tree
)
{
	.reg .pred 	%p<32>;
	.reg .b32 	%r<80>;
	.reg .f32 	%f<80>;
	.reg .b64 	%rd<48>;
	.reg .b32 	%r_tid, %r_warp, %r_lane, %r_blk, %r_hb;
	.reg .f32 	%f_qkclip, %f_relclip, %f_eps, %f_tau;
	.reg .b32 	%r_tz, %r_pstride;
	.reg .b64 	%rd_p0, %rd_tz;
	.reg .b64 	%rd_tree, %rd_tt;
	.reg .b32 	%r_tdep;
	.shared .align 4 .f32 qp_red[4];
	.shared .align 4 .f32 qp_v[128];

	ld.param.u64 	%rd1, [qpt_proj];
	cvta.to.global.u64 	%rd1, %rd1;
	ld.param.u64 	%rd2, [qpt_q_scale];
	cvta.to.global.u64 	%rd2, %rd2;
	ld.param.u64 	%rd3, [qpt_k_conv];
	cvta.to.global.u64 	%rd3, %rd3;
	ld.param.u64 	%rd4, [qpt_v_conv];
	cvta.to.global.u64 	%rd4, %rd4;
	ld.param.u64 	%rd5, [qpt_k_state];
	cvta.to.global.u64 	%rd5, %rd5;
	ld.param.u64 	%rd6, [qpt_v_state];
	cvta.to.global.u64 	%rd6, %rd6;
	ld.param.u64 	%rd7, [qpt_rel_scale];
	cvta.to.global.u64 	%rd7, %rd7;
	ld.param.u64 	%rd8, [qpt_rel_proj];
	cvta.to.global.u64 	%rd8, %rd8;
	ld.param.u64 	%rd9, [qpt_q_out];
	cvta.to.global.u64 	%rd9, %rd9;
	ld.param.u64 	%rd10, [qpt_k_out];
	cvta.to.global.u64 	%rd10, %rd10;
	ld.param.u64 	%rd11, [qpt_v_out];
	cvta.to.global.u64 	%rd11, %rd11;
	ld.param.u64 	%rd12, [qpt_rel_out];
	cvta.to.global.u64 	%rd12, %rd12;
	ld.param.u64 	%rd13, [qpt_sink_out];
	cvta.to.global.u64 	%rd13, %rd13;
	ld.param.u64 	%rd14, [qpt_taus];
	cvta.to.global.u64 	%rd14, %rd14;
	ld.param.u64 	%rd15, [qpt_cursor];
	cvta.to.global.u64 	%rd15, %rd15;
	ld.param.u32 	%r1, [qpt_q_off];
	ld.param.u32 	%r2, [qpt_k_off];
	ld.param.u32 	%r3, [qpt_v_off];
	ld.param.u32 	%r4, [qpt_r_off];
	ld.param.u32 	%r5, [qpt_kt_off];
	ld.param.u32 	%r6, [qpt_vt_off];
	ld.param.u32 	%r7, [qpt_s_off];
	ld.param.u32 	%r8, [qpt_heads];
	ld.param.u32 	%r9, [qpt_kv_heads];
	ld.param.u32 	%r10, [qpt_taps];
	ld.param.u32 	%r11, [qpt_dynamic];
	ld.param.u32 	%r12, [qpt_range];
	ld.param.u32 	%r13, [qpt_d_rel];
	ld.param.u32 	%r14, [qpt_tau_on];
	ld.param.u32 	%r15, [qpt_tau_len];
	ld.param.u32 	%r16, [qpt_proj_stride];
	// token t = ctaid.z of the batch: its proj row (t proj_stride floats on) and its outputs.
	ld.param.u32 	%r_pstride, [qpt_proj_stride];
	mov.u32 	%r_tz, %ctaid.z;
	// the tree row's depth: its position past the anchor (pos_off[t]).
	ld.param.u64 	%rd_tree, [qpt_tree];
	cvta.to.global.u64 	%rd_tree, %rd_tree;
	mul.wide.u32 	%rd_tt, %r_tz, 4;
	add.s64 	%rd_tt, %rd_tree, %rd_tt;
	ld.global.u32 	%r_tdep, [%rd_tt+32];
	mov.u64 	%rd_p0, %rd1;
	mul.wide.u32 	%rd_tz, %r_tz, %r_pstride;
	shl.b64 	%rd_tz, %rd_tz, 2;
	add.s64 	%rd1, %rd1, %rd_tz;
	mul.lo.u32 	%r70, %r8, 128;
	mul.wide.u32 	%rd_tz, %r_tz, %r70;
	shl.b64 	%rd_tz, %rd_tz, 2;
	add.s64 	%rd9, %rd9, %rd_tz;
	mul.lo.u32 	%r70, %r9, 128;
	mul.wide.u32 	%rd_tz, %r_tz, %r70;
	shl.b64 	%rd_tz, %rd_tz, 2;
	add.s64 	%rd10, %rd10, %rd_tz;
	add.s64 	%rd11, %rd11, %rd_tz;
	mul.lo.u32 	%r70, %r8, %r12;
	mul.wide.u32 	%rd_tz, %r_tz, %r70;
	shl.b64 	%rd_tz, %rd_tz, 2;
	add.s64 	%rd12, %rd12, %rd_tz;
	mul.wide.u32 	%rd_tz, %r_tz, %r8;
	shl.b64 	%rd_tz, %rd_tz, 2;
	add.s64 	%rd13, %rd13, %rd_tz;
	ld.param.f32 	%f_qkclip, [qpt_qk_clip];
	ld.param.f32 	%f_relclip, [qpt_rel_clip];
	ld.param.f32 	%f_eps, [qpt_eps];
	mov.u32 	%r_blk, %ctaid.x;
	mov.u32 	%r_tid, %tid.x;
	setp.ge.u32 	%p1, %r_tid, 128;
	@%p1 bra 	QPT_END;
	shr.u32 	%r_warp, %r_tid, 5;
	and.b32 	%r_lane, %r_tid, 31;
	// tau at the cursor's position (global layers), else 1.
	mov.f32 	%f_tau, 0f3F800000;
	setp.eq.u32 	%p1, %r14, 0;
	@%p1 bra 	QPT_TAU_DONE;
	ld.global.u32 	%r40, [%rd15];
	add.u32 	%r40, %r40, %r_tdep;
	sub.u32 	%r41, %r15, 1;
	min.u32 	%r40, %r40, %r41;
	mul.wide.u32 	%rd30, %r40, 4;
	add.s64 	%rd30, %rd14, %rd30;
	ld.global.f32 	%f_tau, [%rd30];
QPT_TAU_DONE:
	setp.lt.u32 	%p1, %r_blk, %r8;
	@%p1 bra 	QPT_Q;
	sub.u32 	%r_hb, %r_blk, %r8;
	setp.lt.u32 	%p1, %r_hb, %r9;
	@%p1 bra 	QPT_K;
	sub.u32 	%r_hb, %r_hb, %r9;
	setp.lt.u32 	%p1, %r_hb, %r9;
	@%p1 bra 	QPT_V;
	sub.u32 	%r_hb, %r_hb, %r9;
	setp.lt.u32 	%p1, %r_hb, %r8;
	@%p1 bra 	QPT_REL;
	bra 	QPT_END;
QPT_Q:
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
	@!%p7 bra 	QPT_Q_CLIP_DONE;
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
QPT_Q_CLIP_DONE:
	mul.f32 	%f9, %f9, %f_tau;
	add.s64 	%rd23, %rd9, %rd21;
	st.global.f32 	[%rd23], %f9;
	setp.ne.u32 	%p8, %r_tid, 0;
	@%p8 bra 	QPT_END;
	add.u32 	%r22, %r7, %r_blk;
	mul.wide.u32 	%rd24, %r22, 4;
	add.s64 	%rd24, %rd1, %rd24;
	ld.global.f32 	%f11, [%rd24];
	mul.wide.u32 	%rd25, %r_blk, 4;
	add.s64 	%rd25, %rd13, %rd25;
	st.global.f32 	[%rd25], %f11;
	bra 	QPT_END;
QPT_K:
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
QPT_K_TAP:
	setp.ge.u32 	%p3, %r25, %r10;
	@%p3 bra 	QPT_K_TAP_DONE;
	mad.lo.u32 	%r26, %r25, %r21, %r20;
	mul.wide.u32 	%rd21, %r26, 4;
	add.s64 	%rd22, %rd3, %rd21;
	ld.global.f32 	%f3, [%rd22];
	sub.u32 	%r27, %r24, %r25;
	selp.b32 	%r28, %r27, %r25, %p2;
	@!%p2 bra 	QPT_K_COEF;
	add.u32 	%r29, %r23, %r25;
	mul.wide.u32 	%rd23, %r29, 4;
	add.s64 	%rd23, %rd1, %rd23;
	ld.global.f32 	%f4, [%rd23];
	add.f32 	%f3, %f3, %f4;
QPT_K_COEF:
	mov.f32 	%f5, %f1;
	setp.ge.u32 	%p4, %r28, %r24;
	@%p4 bra 	QPT_K_LAG;
	// the history of token t: lag u = idx + t is a state row below taps - 1, else the raw
	// row of token u - (taps - 1) of this batch.
	// the tree row's input at lag idx: u = conv_src[4 t + idx] + taps - 1 (its ancestor's raw row,
	// or below taps - 1 the state's row), the row's own chain, not the rows before it.
	shl.b32 	%r37, %r_tz, 2;
	add.u32 	%r37, %r37, %r28;
	mul.wide.u32 	%rd_tt, %r37, 4;
	add.s64 	%rd_tt, %rd_tree, %rd_tt;
	ld.global.u32 	%r37, [%rd_tt+64];
	add.u32 	%r37, %r37, %r24;
	setp.ge.u32 	%p13, %r37, %r24;
	@%p13 bra 	QPT_K_RAW;
	mad.lo.u32 	%r30, %r37, %r21, %r20;
	mul.wide.u32 	%rd24, %r30, 4;
	add.s64 	%rd24, %rd5, %rd24;
	ld.global.f32 	%f5, [%rd24];
	bra 	QPT_K_LAG;
QPT_K_RAW:
	sub.u32 	%r38, %r37, %r24;
	mad.lo.u32 	%r39, %r38, %r_pstride, %r2;
	add.u32 	%r39, %r39, %r20;
	mul.wide.u32 	%rd25, %r39, 4;
	add.s64 	%rd25, %rd_p0, %rd25;
	ld.global.f32 	%f5, [%rd25];
QPT_K_LAG:
	fma.rn.f32 	%f2, %f5, %f3, %f2;
	add.u32 	%r25, %r25, 1;
	bra 	QPT_K_TAP;
QPT_K_TAP_DONE:
	add.f32 	%f2, %f2, %f1;
	selp.b32 	%r31, 2, 1, %p2;
	mad.lo.u32 	%r32, %r10, %r31, 1;
	cvt.rn.f32.u32 	%f6, %r32;
	sqrt.rn.f32 	%f7, %f6;
	div.rn.f32 	%f8, 0f3F800000, %f7;
	mul.f32 	%f9, %f2, %f8;
	setp.gt.f32 	%p7, %f_qkclip, 0f00000000;
	@!%p7 bra 	QPT_K_CLIP_DONE;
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
QPT_K_CLIP_DONE:
	mul.wide.u32 	%rd27, %r20, 4;
	add.s64 	%rd27, %rd10, %rd27;
	st.global.f32 	[%rd27], %f9;
	bra 	QPT_END;
QPT_V:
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
QPT_V_TAP:
	setp.ge.u32 	%p3, %r25, %r10;
	@%p3 bra 	QPT_V_TAP_DONE;
	mad.lo.u32 	%r26, %r25, %r21, %r20;
	mul.wide.u32 	%rd21, %r26, 4;
	add.s64 	%rd22, %rd4, %rd21;
	ld.global.f32 	%f3, [%rd22];
	sub.u32 	%r27, %r24, %r25;
	selp.b32 	%r28, %r27, %r25, %p2;
	@!%p2 bra 	QPT_V_COEF;
	add.u32 	%r29, %r23, %r25;
	mul.wide.u32 	%rd23, %r29, 4;
	add.s64 	%rd23, %rd1, %rd23;
	ld.global.f32 	%f4, [%rd23];
	add.f32 	%f3, %f3, %f4;
QPT_V_COEF:
	mov.f32 	%f5, %f1;
	setp.ge.u32 	%p4, %r28, %r24;
	@%p4 bra 	QPT_V_LAG;
	// the history of token t: lag u = idx + t is a state row below taps - 1, else the raw
	// row of token u - (taps - 1) of this batch.
	// the tree row's input at lag idx: u = conv_src[4 t + idx] + taps - 1 (its ancestor's raw row,
	// or below taps - 1 the state's row), the row's own chain, not the rows before it.
	shl.b32 	%r37, %r_tz, 2;
	add.u32 	%r37, %r37, %r28;
	mul.wide.u32 	%rd_tt, %r37, 4;
	add.s64 	%rd_tt, %rd_tree, %rd_tt;
	ld.global.u32 	%r37, [%rd_tt+64];
	add.u32 	%r37, %r37, %r24;
	setp.ge.u32 	%p13, %r37, %r24;
	@%p13 bra 	QPT_V_RAW;
	mad.lo.u32 	%r30, %r37, %r21, %r20;
	mul.wide.u32 	%rd24, %r30, 4;
	add.s64 	%rd24, %rd6, %rd24;
	ld.global.f32 	%f5, [%rd24];
	bra 	QPT_V_LAG;
QPT_V_RAW:
	sub.u32 	%r38, %r37, %r24;
	mad.lo.u32 	%r39, %r38, %r_pstride, %r3;
	add.u32 	%r39, %r39, %r20;
	mul.wide.u32 	%rd25, %r39, 4;
	add.s64 	%rd25, %rd_p0, %rd25;
	ld.global.f32 	%f5, [%rd25];
QPT_V_LAG:
	fma.rn.f32 	%f2, %f5, %f3, %f2;
	add.u32 	%r25, %r25, 1;
	bra 	QPT_V_TAP;
QPT_V_TAP_DONE:
	add.f32 	%f2, %f2, %f1;
	selp.b32 	%r31, 2, 1, %p2;
	mad.lo.u32 	%r32, %r10, %r31, 1;
	cvt.rn.f32.u32 	%f6, %r32;
	sqrt.rn.f32 	%f7, %f6;
	div.rn.f32 	%f8, 0f3F800000, %f7;
	mul.f32 	%f9, %f2, %f8;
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
	bra 	QPT_END;
QPT_REL:
	// v = r[h] scale[h] (d_rel of them), clipL2 by rel_clip, times tau; then the table.
	mov.f32 	%f9, 0f00000000;
	setp.ge.u32 	%p9, %r_tid, %r13;
	@%p9 bra 	QPT_REL_V;
	mad.lo.u32 	%r50, %r_hb, %r13, %r_tid;
	add.u32 	%r51, %r4, %r50;
	mul.wide.u32 	%rd31, %r51, 4;
	add.s64 	%rd31, %rd1, %rd31;
	ld.global.f32 	%f9, [%rd31];
	mul.wide.u32 	%rd32, %r50, 4;
	add.s64 	%rd32, %rd7, %rd32;
	ld.global.f32 	%f12, [%rd32];
	mul.f32 	%f9, %f9, %f12;
QPT_REL_V:
	setp.gt.f32 	%p10, %f_relclip, 0f00000000;
	@!%p10 bra 	QPT_REL_CLIP_DONE;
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
QPT_REL_CLIP_DONE:
	mul.f32 	%f9, %f9, %f_tau;
	mov.u32 	%r52, qp_v;
	shl.b32 	%r53, %r_tid, 2;
	add.u32 	%r52, %r52, %r53;
	st.shared.f32 	[%r52], %f9;
	bar.sync 	0;
	mov.u32 	%r54, %r_tid;
QPT_REL_D:
	setp.ge.u32 	%p11, %r54, %r12;
	@%p11 bra 	QPT_END;
	mov.f32 	%f13, 0f00000000;
	mov.u32 	%r55, 0;
QPT_REL_J:
	setp.ge.u32 	%p12, %r55, %r13;
	@%p12 bra 	QPT_REL_J_DONE;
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
	bra 	QPT_REL_J;
QPT_REL_J_DONE:
	mad.lo.u32 	%r59, %r_hb, %r12, %r54;
	mul.wide.u32 	%rd34, %r59, 4;
	add.s64 	%rd34, %rd12, %rd34;
	st.global.f32 	[%rd34], %f13;
	add.u32 	%r54, %r54, 128;
	bra 	QPT_REL_D;
QPT_END:
	ret;
}

// conv_res_tree_f32: conv_res_tok_f32 (Phase 6p) with the tree layout's substitutions (see the module's head).
.visible .entry conv_res_tree_f32(
	.param .u64 ct_y,
	.param .u64 ct_conv,
	.param .u64 ct_state,
	.param .u64 ct_arena,
	.param .u32 ct_hidden,
	.param .u32 ct_taps,
	.param .u32 ct_part,
	.param .u32 ct_new,
	.param .u32 ct_add,
	.param .u32 ct_y_stride,
	.param .u32 ct_arena_stride,
	.param .u64 ct_tree
)
{
	.reg .pred 	%p<12>;
	.reg .b32 	%r<48>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<24>;
	.reg .b64 	%rd_tree, %rd_tt;

	ld.param.u64 	%rd1, [ct_y];
	ld.param.u64 	%rd2, [ct_conv];
	ld.param.u64 	%rd3, [ct_state];
	ld.param.u64 	%rd4, [ct_arena];
	ld.param.u32 	%r1, [ct_hidden];
	ld.param.u32 	%r2, [ct_taps];
	ld.param.u32 	%r3, [ct_part];
	ld.param.u32 	%r4, [ct_new];
	ld.param.u32 	%r5, [ct_add];
	ld.param.u32 	%r6, [ct_y_stride];
	ld.param.u32 	%r7, [ct_arena_stride];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	ld.param.u64 	%rd_tree, [ct_tree];
	cvta.to.global.u64 	%rd_tree, %rd_tree;
	mov.u32 	%r8, %ctaid.x;
	mov.u32 	%r9, %ctaid.y;
	mov.u32 	%r10, %tid.x;
	shl.b32 	%r11, %r8, 8;
	add.u32 	%r11, %r11, %r10;
	setp.ge.u32 	%p1, %r11, %r1;
	@%p1 bra 	CT_END;
	// y[t][c].
	mad.lo.u32 	%r12, %r9, %r6, %r11;
	mul.wide.u32 	%rd5, %r12, 4;
	add.s64 	%rd5, %rd1, %rd5;
	ld.global.f32 	%f1, [%rd5];
	sub.u32 	%r13, %r2, 1;
	mov.f32 	%f10, 0f00000000;
	mov.u32 	%r14, 0;
CT_TAP:
	setp.ge.u32 	%p2, %r14, %r2;
	@%p2 bra 	CT_TAP_DONE;
	mad.lo.u32 	%r15, %r14, %r1, %r11;
	mul.wide.u32 	%rd6, %r15, 4;
	add.s64 	%rd6, %rd2, %rd6;
	ld.global.f32 	%f11, [%rd6];
	// window[j] = S[t + j]: a state row below taps - 1, else y of token t + j - (taps - 1).
	// the tree row's window[j]: u = conv_src[4 t + j] + taps - 1 (its own chain).
	shl.b32 	%r16, %r9, 2;
	add.u32 	%r16, %r16, %r14;
	mul.wide.u32 	%rd_tt, %r16, 4;
	add.s64 	%rd_tt, %rd_tree, %rd_tt;
	ld.global.u32 	%r16, [%rd_tt+64];
	add.u32 	%r16, %r16, %r13;
	setp.lt.u32 	%p3, %r16, %r13;
	@%p3 bra 	CT_STATE;
	sub.u32 	%r17, %r16, %r13;
	mad.lo.u32 	%r18, %r17, %r6, %r11;
	mul.wide.u32 	%rd7, %r18, 4;
	add.s64 	%rd7, %rd1, %rd7;
	ld.global.f32 	%f12, [%rd7];
	bra 	CT_LAG;
CT_STATE:
	mad.lo.u32 	%r18, %r16, %r1, %r11;
	mul.wide.u32 	%rd7, %r18, 4;
	add.s64 	%rd7, %rd3, %rd7;
	ld.global.f32 	%f12, [%rd7];
CT_LAG:
	fma.rn.f32 	%f10, %f12, %f11, %f10;
	add.u32 	%r14, %r14, 1;
	bra 	CT_TAP;
CT_TAP_DONE:
	add.f32 	%f10, %f10, %f1;
	add.u32 	%r19, %r2, 1;
	cvt.rn.f32.u32 	%f13, %r19;
	sqrt.rn.f32 	%f13, %f13;
	div.rn.f32 	%f13, 0f3F800000, %f13;
	mul.f32 	%f10, %f10, %f13;
	// arena[t] = arena + t arena_stride.
	mul.wide.u32 	%rd8, %r9, %r7;
	shl.b64 	%rd8, %rd8, 2;
	add.s64 	%rd8, %rd4, %rd8;
	setp.eq.u32 	%p4, %r5, 0;
	@%p4 bra 	CT_STORE;
	mad.lo.u32 	%r20, %r3, %r1, %r11;
	mul.wide.u32 	%rd9, %r20, 4;
	add.s64 	%rd9, %rd8, %rd9;
	ld.global.f32 	%f15, [%rd9];
	add.f32 	%f10, %f15, %f10;
CT_STORE:
	mad.lo.u32 	%r21, %r4, %r1, %r11;
	mul.wide.u32 	%rd10, %r21, 4;
	add.s64 	%rd10, %rd8, %rd10;
	st.global.f32 	[%rd10], %f10;
CT_END:
	ret;
}

// rel_attn_decode_q8_splitk_tree_f32: rel_attn_decode_q8_splitk_tok10_f32 (Phase 10) with the tree layout's substitutions (see the module's head).
.visible .entry rel_attn_decode_q8_splitk_tree_f32(
	.param .u64 v8_q,
	.param .u64 v8_k_q,
	.param .u64 v8_k_scales,
	.param .u64 v8_k_biases,
	.param .u64 v8_v_q,
	.param .u64 v8_v_scales,
	.param .u64 v8_v_biases,
	.param .u64 v8_rel,
	.param .u64 v8_part_m,
	.param .u64 v8_part_l,
	.param .u64 v8_part_acc,
	.param .u64 v8_cursor,
	.param .u32 v8_heads,
	.param .u32 v8_group,
	.param .u32 v8_capacity,
	.param .u32 v8_distances,
	.param .u32 v8_window,
	.param .u32 v8_splits,
	.param .f32 v8_scale,
	.param .u32 v8_q_ts,
	.param .u32 v8_rel_ts,
	.param .u32 v8_part_m_ts,
	.param .u32 v8_part_l_ts,
	.param .u32 v8_part_acc_ts,
	.param .u32 v8_zstep,
	.param .u32 v8_ntok,
	.param .u64 v8_tree
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<64>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<64>;
	.reg .b16 	%rs<8>;
	.reg .b32 	%r_lane, %r_warp, %r_tid, %r_g, %r_split, %r_r0, %r_G;
	.reg .pred 	%p_any;
	// a block's pieces (rows times heads) of eight warps' 128 partial sums
	.shared .align 16 .f32 v8_acc[4096];
	.shared .align 4 .f32 v8_m[32];
	.shared .align 4 .f32 v8_l[32];
	.reg .b32 	%len0, %lo0, %hi0, %t0, %pk0;
	.reg .b32 	%tdep0, %tch0, %tbase, %tm0, %tm1;
	.reg .b64 	%rd_tree;
	.reg .pred 	%ptm;
	.reg .pred 	%pv0;
	.reg .b64 	%rq0, %rr0, %rm0, %rl0, %racc0;
	.reg .b32 	%kw00, %vw00, %ks00, %vs00, %kwn00, %vwn00, %ksn00, %vsn00, %dist00;
	.reg .b16 	%kb00, %vb00, %kh00, %vh00, %kbn00, %vbn00, %khn00, %vhn00;
	.reg .f32 	%kd00_<4>, %vd00_<4>, %ksc00, %kbi00, %vsc00, %vbi00;
	.reg .pred 	%pa00, %pb00;
	.reg .b64 	%rdist00;
	.reg .b32 	%kw01, %vw01, %ks01, %vs01, %kwn01, %vwn01, %ksn01, %vsn01, %dist01;
	.reg .b16 	%kb01, %vb01, %kh01, %vh01, %kbn01, %vbn01, %khn01, %vhn01;
	.reg .f32 	%kd01_<4>, %vd01_<4>, %ksc01, %kbi01, %vsc01, %vbi01;
	.reg .pred 	%pa01, %pb01;
	.reg .b64 	%rdist01;
	.reg .f32 	%q00_<4>, %a00_<4>, %m00, %l00;
	.reg .b64 	%rb00;
	.reg .pred 	%ph00;
	.reg .f32 	%s000, %x000, %c000, %mx000, %pr000, %pp000, %w000;
	.reg .b64 	%rbb000;
	.reg .pred 	%pu000, %pc000;
	.reg .f32 	%s010, %x010, %c010, %mx010, %pr010, %pp010, %w010;
	.reg .b64 	%rbb010;
	.reg .pred 	%pu010, %pc010;
	.reg .f32 	%q01_<4>, %a01_<4>, %m01, %l01;
	.reg .b64 	%rb01;
	.reg .pred 	%ph01;
	.reg .f32 	%s001, %x001, %c001, %mx001, %pr001, %pp001, %w001;
	.reg .b64 	%rbb001;
	.reg .pred 	%pu001, %pc001;
	.reg .f32 	%s011, %x011, %c011, %mx011, %pr011, %pp011, %w011;
	.reg .b64 	%rbb011;
	.reg .pred 	%pu011, %pc011;
	.reg .f32 	%q02_<4>, %a02_<4>, %m02, %l02;
	.reg .b64 	%rb02;
	.reg .pred 	%ph02;
	.reg .f32 	%s002, %x002, %c002, %mx002, %pr002, %pp002, %w002;
	.reg .b64 	%rbb002;
	.reg .pred 	%pu002, %pc002;
	.reg .f32 	%s012, %x012, %c012, %mx012, %pr012, %pp012, %w012;
	.reg .b64 	%rbb012;
	.reg .pred 	%pu012, %pc012;
	.reg .f32 	%q03_<4>, %a03_<4>, %m03, %l03;
	.reg .b64 	%rb03;
	.reg .pred 	%ph03;
	.reg .f32 	%s003, %x003, %c003, %mx003, %pr003, %pp003, %w003;
	.reg .b64 	%rbb003;
	.reg .pred 	%pu003, %pc003;
	.reg .f32 	%s013, %x013, %c013, %mx013, %pr013, %pp013, %w013;
	.reg .b64 	%rbb013;
	.reg .pred 	%pu013, %pc013;

	ld.param.u64 	%rd1, [v8_q];
	cvta.to.global.u64 	%rd1, %rd1;
	ld.param.u64 	%rd2, [v8_k_q];
	cvta.to.global.u64 	%rd2, %rd2;
	ld.param.u64 	%rd3, [v8_k_scales];
	cvta.to.global.u64 	%rd3, %rd3;
	ld.param.u64 	%rd4, [v8_k_biases];
	cvta.to.global.u64 	%rd4, %rd4;
	ld.param.u64 	%rd5, [v8_v_q];
	cvta.to.global.u64 	%rd5, %rd5;
	ld.param.u64 	%rd6, [v8_v_scales];
	cvta.to.global.u64 	%rd6, %rd6;
	ld.param.u64 	%rd7, [v8_v_biases];
	cvta.to.global.u64 	%rd7, %rd7;
	ld.param.u64 	%rd8, [v8_rel];
	cvta.to.global.u64 	%rd8, %rd8;
	ld.param.u64 	%rd9, [v8_part_m];
	cvta.to.global.u64 	%rd9, %rd9;
	ld.param.u64 	%rd10, [v8_part_l];
	cvta.to.global.u64 	%rd10, %rd10;
	ld.param.u64 	%rd11, [v8_part_acc];
	cvta.to.global.u64 	%rd11, %rd11;
	ld.param.u64 	%rd12, [v8_cursor];
	cvta.to.global.u64 	%rd12, %rd12;
	ld.param.u32 	%r1, [v8_heads];
	ld.param.u32 	%r2, [v8_group];
	ld.param.u32 	%r3, [v8_capacity];
	ld.param.u32 	%r4, [v8_distances];
	ld.param.u32 	%r5, [v8_window];
	ld.param.u32 	%r6, [v8_splits];
	ld.param.u32 	%r7, [v8_q_ts];
	ld.param.u32 	%r8, [v8_rel_ts];
	ld.param.u32 	%r9, [v8_part_m_ts];
	ld.param.u32 	%r10, [v8_part_l_ts];
	ld.param.u32 	%r11, [v8_part_acc_ts];
	ld.param.u32 	%r12, [v8_zstep];
	ld.param.u32 	%r13, [v8_ntok];
	ld.param.f32 	%f1, [v8_scale];
	mov.u32 	%r_tid, %tid.x;
	and.b32 	%r_lane, %r_tid, 31;
	shr.u32 	%r_warp, %r_tid, 5;
	mov.u32 	%r_split, %ctaid.y;
	mov.u32 	%r_g, %ctaid.z;
	setp.gt.u32 	%p1, %r2, 4;
	@%p1 bra 	V8_END;
	setp.ge.u32 	%p1, %r_split, %r6;
	@%p1 bra 	V8_END;
	div.u32 	%r_G, %r1, %r2;
	setp.ge.u32 	%p1, %r_g, %r_G;
	@%p1 bra 	V8_END;
	mov.u32 	%r14, %ctaid.x;
	mul.lo.u32 	%r_r0, %r14, 1;
	setp.ge.u32 	%p1, %r_r0, %r13;
	@%p1 bra 	V8_END;
	ld.global.u32 	%r15, [%rd12+4];
	// the KV head's first cache row, the lane's scale group and word.
	mul.wide.u32 	%rd40, %r_g, %r3;
	shr.u32 	%r16, %r_lane, 4;
	cvt.u64.u32 	%rd41, %r16;
	cvt.u64.u32 	%rd42, %r_lane;
	// row 0: t = r0 + 0, sequence length cursor[1] + t zstep, its piece lo .. hi of split s.
	add.u32 	%t0, %r_r0, 0;
	setp.lt.u32 	%pv0, %t0, %r13;
	// the tree row: its depth (sequence length cursor[1] + depth zstep) and its ancestors by
	// depth (chain[t], a row a nibble); keys at the anchor's position cursor[1] - 1 and after
	// are read from the ancestor's row, so the row attends its prefix and own chain alone.
	ld.param.u64 	%rd_tree, [v8_tree];
	cvta.to.global.u64 	%rd_tree, %rd_tree;
	mul.wide.u32 	%rd43, %t0, 4;
	add.s64 	%rd43, %rd_tree, %rd43;
	ld.global.u32 	%tdep0, [%rd43+32];
	ld.global.u32 	%tch0, [%rd43+192];
	sub.u32 	%tbase, %r15, 1;
	mad.lo.u32 	%len0, %tdep0, %r12, %r15;
	sub.u32 	%r22, %len0, %r5;
	setp.eq.u32 	%p2, %r5, 0;
	setp.le.u32 	%p3, %len0, %r5;
	or.pred 	%p2, %p2, %p3;
	selp.b32 	%r22, 0, %r22, %p2;
	sub.u32 	%r23, %len0, %r22;
	add.u32 	%r24, %r23, %r6;
	sub.u32 	%r24, %r24, 1;
	div.u32 	%r24, %r24, %r6;
	mad.lo.u32 	%lo0, %r_split, %r24, %r22;
	add.u32 	%hi0, %lo0, %r24;
	min.u32 	%hi0, %hi0, %len0;
	selp.b32 	%hi0, %hi0, 0, %pv0;
	// its q, rel and partial rows (moved by their token strides).
	mul.wide.u32 	%rd43, %t0, %r7;
	shl.b64 	%rd43, %rd43, 2;
	add.s64 	%rq0, %rd1, %rd43;
	mul.wide.u32 	%rd43, %t0, %r8;
	shl.b64 	%rd43, %rd43, 2;
	add.s64 	%rr0, %rd8, %rd43;
	mul.wide.u32 	%rd43, %t0, %r9;
	shl.b64 	%rd43, %rd43, 2;
	add.s64 	%rm0, %rd9, %rd43;
	mul.wide.u32 	%rd43, %t0, %r10;
	shl.b64 	%rd43, %rd43, 2;
	add.s64 	%rl0, %rd10, %rd43;
	mul.wide.u32 	%rd43, %t0, %r11;
	shl.b64 	%rd43, %rd43, 2;
	add.s64 	%racc0, %rd11, %rd43;
	add.u32 	%pk0, %lo0, %r_warp;
	// the first position's words (any position's cache row is in the cache).
	add.u32 	%r28, %pk0, 0;
	// position p at or past the anchor (depth p - anchor below 8): its ancestor's row.
	sub.u32 	%tm0, %r28, %tbase;
	setp.lt.u32 	%ptm, %tm0, 8;
	shl.b32 	%tm0, %tm0, 2;
	shr.u32 	%tm1, %tch0, %tm0;
	and.b32 	%tm1, %tm1, 7;
	add.u32 	%tm1, %tm1, %tbase;
	selp.b32 	%tm1, %tm1, %r28, %ptm;
	rem.u32 	%r27, %tm1, %r3;
	cvt.u64.u32 	%rd47, %r27;
	add.s64 	%rd48, %rd40, %rd47;
	shl.b64 	%rd49, %rd48, 5;
	add.s64 	%rd49, %rd49, %rd42;
	shl.b64 	%rd49, %rd49, 2;
	shl.b64 	%rd50, %rd48, 1;
	add.s64 	%rd50, %rd50, %rd41;
	shl.b64 	%rd50, %rd50, 1;
	add.s64 	%rd51, %rd2, %rd49;
	ld.global.u32 	%kw00, [%rd51];
	add.s64 	%rd52, %rd3, %rd50;
	ld.global.u16 	%kb00, [%rd52];
	add.s64 	%rd53, %rd4, %rd50;
	ld.global.u16 	%kh00, [%rd53];
	add.s64 	%rd56, %rd5, %rd49;
	ld.global.u32 	%vw00, [%rd56];
	add.s64 	%rd57, %rd6, %rd50;
	ld.global.u16 	%vb00, [%rd57];
	add.s64 	%rd58, %rd7, %rd50;
	ld.global.u16 	%vh00, [%rd58];
	add.u32 	%r28, %pk0, 8;
	// position p at or past the anchor (depth p - anchor below 8): its ancestor's row.
	sub.u32 	%tm0, %r28, %tbase;
	setp.lt.u32 	%ptm, %tm0, 8;
	shl.b32 	%tm0, %tm0, 2;
	shr.u32 	%tm1, %tch0, %tm0;
	and.b32 	%tm1, %tm1, 7;
	add.u32 	%tm1, %tm1, %tbase;
	selp.b32 	%tm1, %tm1, %r28, %ptm;
	rem.u32 	%r27, %tm1, %r3;
	cvt.u64.u32 	%rd47, %r27;
	add.s64 	%rd48, %rd40, %rd47;
	shl.b64 	%rd49, %rd48, 5;
	add.s64 	%rd49, %rd49, %rd42;
	shl.b64 	%rd49, %rd49, 2;
	shl.b64 	%rd50, %rd48, 1;
	add.s64 	%rd50, %rd50, %rd41;
	shl.b64 	%rd50, %rd50, 1;
	add.s64 	%rd51, %rd2, %rd49;
	ld.global.u32 	%kw01, [%rd51];
	add.s64 	%rd52, %rd3, %rd50;
	ld.global.u16 	%kb01, [%rd52];
	add.s64 	%rd53, %rd4, %rd50;
	ld.global.u16 	%kh01, [%rd53];
	add.s64 	%rd56, %rd5, %rd49;
	ld.global.u32 	%vw01, [%rd56];
	add.s64 	%rd57, %rd6, %rd50;
	ld.global.u16 	%vb01, [%rd57];
	add.s64 	%rd58, %rd7, %rd50;
	ld.global.u16 	%vh01, [%rd58];
	// row 0, head g group + 0: its q (pre-scaled), elements 4 lane .. 4 lane + 3, and rel row.
	setp.lt.u32 	%ph00, 0, %r2;
	and.pred 	%ph00, %ph00, %pv0;
	mad.lo.u32 	%r25, %r_g, %r2, 0;
	shl.b32 	%r26, %r25, 5;
	add.u32 	%r26, %r26, %r_lane;
	mul.wide.u32 	%rd44, %r26, 16;
	add.s64 	%rd45, %rq0, %rd44;
	mov.f32 	%q00_0, 0f00000000;
	mov.f32 	%q00_1, 0f00000000;
	mov.f32 	%q00_2, 0f00000000;
	mov.f32 	%q00_3, 0f00000000;
	@%ph00 ld.global.v4.f32 	{%q00_0, %q00_1, %q00_2, %q00_3}, [%rd45];
	mul.f32 	%q00_0, %q00_0, %f1;
	mul.f32 	%q00_1, %q00_1, %f1;
	mul.f32 	%q00_2, %q00_2, %f1;
	mul.f32 	%q00_3, %q00_3, %f1;
	mul.wide.u32 	%rd46, %r25, %r4;
	shl.b64 	%rd46, %rd46, 2;
	add.s64 	%rb00, %rr0, %rd46;
	mov.f32 	%m00, 0fFF800000;
	mov.f32 	%l00, 0f00000000;
	mov.f32 	%a00_0, 0f00000000;
	mov.f32 	%a00_1, 0f00000000;
	mov.f32 	%a00_2, 0f00000000;
	mov.f32 	%a00_3, 0f00000000;
	// row 0, head g group + 1: its q (pre-scaled), elements 4 lane .. 4 lane + 3, and rel row.
	setp.lt.u32 	%ph01, 1, %r2;
	and.pred 	%ph01, %ph01, %pv0;
	mad.lo.u32 	%r25, %r_g, %r2, 1;
	shl.b32 	%r26, %r25, 5;
	add.u32 	%r26, %r26, %r_lane;
	mul.wide.u32 	%rd44, %r26, 16;
	add.s64 	%rd45, %rq0, %rd44;
	mov.f32 	%q01_0, 0f00000000;
	mov.f32 	%q01_1, 0f00000000;
	mov.f32 	%q01_2, 0f00000000;
	mov.f32 	%q01_3, 0f00000000;
	@%ph01 ld.global.v4.f32 	{%q01_0, %q01_1, %q01_2, %q01_3}, [%rd45];
	mul.f32 	%q01_0, %q01_0, %f1;
	mul.f32 	%q01_1, %q01_1, %f1;
	mul.f32 	%q01_2, %q01_2, %f1;
	mul.f32 	%q01_3, %q01_3, %f1;
	mul.wide.u32 	%rd46, %r25, %r4;
	shl.b64 	%rd46, %rd46, 2;
	add.s64 	%rb01, %rr0, %rd46;
	mov.f32 	%m01, 0fFF800000;
	mov.f32 	%l01, 0f00000000;
	mov.f32 	%a01_0, 0f00000000;
	mov.f32 	%a01_1, 0f00000000;
	mov.f32 	%a01_2, 0f00000000;
	mov.f32 	%a01_3, 0f00000000;
	// row 0, head g group + 2: its q (pre-scaled), elements 4 lane .. 4 lane + 3, and rel row.
	setp.lt.u32 	%ph02, 2, %r2;
	and.pred 	%ph02, %ph02, %pv0;
	mad.lo.u32 	%r25, %r_g, %r2, 2;
	shl.b32 	%r26, %r25, 5;
	add.u32 	%r26, %r26, %r_lane;
	mul.wide.u32 	%rd44, %r26, 16;
	add.s64 	%rd45, %rq0, %rd44;
	mov.f32 	%q02_0, 0f00000000;
	mov.f32 	%q02_1, 0f00000000;
	mov.f32 	%q02_2, 0f00000000;
	mov.f32 	%q02_3, 0f00000000;
	@%ph02 ld.global.v4.f32 	{%q02_0, %q02_1, %q02_2, %q02_3}, [%rd45];
	mul.f32 	%q02_0, %q02_0, %f1;
	mul.f32 	%q02_1, %q02_1, %f1;
	mul.f32 	%q02_2, %q02_2, %f1;
	mul.f32 	%q02_3, %q02_3, %f1;
	mul.wide.u32 	%rd46, %r25, %r4;
	shl.b64 	%rd46, %rd46, 2;
	add.s64 	%rb02, %rr0, %rd46;
	mov.f32 	%m02, 0fFF800000;
	mov.f32 	%l02, 0f00000000;
	mov.f32 	%a02_0, 0f00000000;
	mov.f32 	%a02_1, 0f00000000;
	mov.f32 	%a02_2, 0f00000000;
	mov.f32 	%a02_3, 0f00000000;
	// row 0, head g group + 3: its q (pre-scaled), elements 4 lane .. 4 lane + 3, and rel row.
	setp.lt.u32 	%ph03, 3, %r2;
	and.pred 	%ph03, %ph03, %pv0;
	mad.lo.u32 	%r25, %r_g, %r2, 3;
	shl.b32 	%r26, %r25, 5;
	add.u32 	%r26, %r26, %r_lane;
	mul.wide.u32 	%rd44, %r26, 16;
	add.s64 	%rd45, %rq0, %rd44;
	mov.f32 	%q03_0, 0f00000000;
	mov.f32 	%q03_1, 0f00000000;
	mov.f32 	%q03_2, 0f00000000;
	mov.f32 	%q03_3, 0f00000000;
	@%ph03 ld.global.v4.f32 	{%q03_0, %q03_1, %q03_2, %q03_3}, [%rd45];
	mul.f32 	%q03_0, %q03_0, %f1;
	mul.f32 	%q03_1, %q03_1, %f1;
	mul.f32 	%q03_2, %q03_2, %f1;
	mul.f32 	%q03_3, %q03_3, %f1;
	mul.wide.u32 	%rd46, %r25, %r4;
	shl.b64 	%rd46, %rd46, 2;
	add.s64 	%rb03, %rr0, %rd46;
	mov.f32 	%m03, 0fFF800000;
	mov.f32 	%l03, 0f00000000;
	mov.f32 	%a03_0, 0f00000000;
	mov.f32 	%a03_1, 0f00000000;
	mov.f32 	%a03_2, 0f00000000;
	mov.f32 	%a03_3, 0f00000000;
V8_LOOP:
	setp.lt.u32 	%p_any, %pk0, %hi0;
	@!%p_any bra 	V8_DONE;
	// row 0, position pk + 0: the next step's words, then its K and V dequantized.
	add.u32 	%r28, %pk0, 0;
	setp.lt.u32 	%pa00, %r28, %hi0;
	// distance seq_len - 1 - p (its bias zero past the table).
	sub.u32 	%dist00, %len0, 1;
	sub.u32 	%dist00, %dist00, %r28;
	setp.lt.u32 	%pb00, %dist00, %r4;
	mul.wide.u32 	%rdist00, %dist00, 4;
	add.u32 	%r28, %r28, 16;
	// position p at or past the anchor (depth p - anchor below 8): its ancestor's row.
	sub.u32 	%tm0, %r28, %tbase;
	setp.lt.u32 	%ptm, %tm0, 8;
	shl.b32 	%tm0, %tm0, 2;
	shr.u32 	%tm1, %tch0, %tm0;
	and.b32 	%tm1, %tm1, 7;
	add.u32 	%tm1, %tm1, %tbase;
	selp.b32 	%tm1, %tm1, %r28, %ptm;
	rem.u32 	%r27, %tm1, %r3;
	cvt.u64.u32 	%rd47, %r27;
	add.s64 	%rd48, %rd40, %rd47;
	shl.b64 	%rd49, %rd48, 5;
	add.s64 	%rd49, %rd49, %rd42;
	shl.b64 	%rd49, %rd49, 2;
	shl.b64 	%rd50, %rd48, 1;
	add.s64 	%rd50, %rd50, %rd41;
	shl.b64 	%rd50, %rd50, 1;
	add.s64 	%rd51, %rd2, %rd49;
	ld.global.u32 	%kwn00, [%rd51];
	add.s64 	%rd52, %rd3, %rd50;
	ld.global.u16 	%kbn00, [%rd52];
	add.s64 	%rd53, %rd4, %rd50;
	ld.global.u16 	%khn00, [%rd53];
	add.s64 	%rd56, %rd5, %rd49;
	ld.global.u32 	%vwn00, [%rd56];
	add.s64 	%rd57, %rd6, %rd50;
	ld.global.u16 	%vbn00, [%rd57];
	add.s64 	%rd58, %rd7, %rd50;
	ld.global.u16 	%vhn00, [%rd58];
	cvt.u32.u16 	%r29, %kb00;
	shl.b32 	%r29, %r29, 16;
	mov.b32 	%ksc00, %r29;
	cvt.u32.u16 	%r30, %kh00;
	shl.b32 	%r30, %r30, 16;
	mov.b32 	%kbi00, %r30;
	cvt.u32.u16 	%r29, %vb00;
	shl.b32 	%r29, %r29, 16;
	mov.b32 	%vsc00, %r29;
	cvt.u32.u16 	%r30, %vh00;
	shl.b32 	%r30, %r30, 16;
	mov.b32 	%vbi00, %r30;
	bfe.u32 	%r31, %kw00, 0, 8;
	cvt.rn.f32.u32 	%kd00_0, %r31;
	fma.rn.f32 	%kd00_0, %ksc00, %kd00_0, %kbi00;
	bfe.u32 	%r36, %vw00, 0, 8;
	cvt.rn.f32.u32 	%vd00_0, %r36;
	fma.rn.f32 	%vd00_0, %vsc00, %vd00_0, %vbi00;
	bfe.u32 	%r31, %kw00, 8, 8;
	cvt.rn.f32.u32 	%kd00_1, %r31;
	fma.rn.f32 	%kd00_1, %ksc00, %kd00_1, %kbi00;
	bfe.u32 	%r36, %vw00, 8, 8;
	cvt.rn.f32.u32 	%vd00_1, %r36;
	fma.rn.f32 	%vd00_1, %vsc00, %vd00_1, %vbi00;
	bfe.u32 	%r31, %kw00, 16, 8;
	cvt.rn.f32.u32 	%kd00_2, %r31;
	fma.rn.f32 	%kd00_2, %ksc00, %kd00_2, %kbi00;
	bfe.u32 	%r36, %vw00, 16, 8;
	cvt.rn.f32.u32 	%vd00_2, %r36;
	fma.rn.f32 	%vd00_2, %vsc00, %vd00_2, %vbi00;
	bfe.u32 	%r31, %kw00, 24, 8;
	cvt.rn.f32.u32 	%kd00_3, %r31;
	fma.rn.f32 	%kd00_3, %ksc00, %kd00_3, %kbi00;
	bfe.u32 	%r36, %vw00, 24, 8;
	cvt.rn.f32.u32 	%vd00_3, %r36;
	fma.rn.f32 	%vd00_3, %vsc00, %vd00_3, %vbi00;
	// row 0, position pk + 8: the next step's words, then its K and V dequantized.
	add.u32 	%r28, %pk0, 8;
	setp.lt.u32 	%pa01, %r28, %hi0;
	// distance seq_len - 1 - p (its bias zero past the table).
	sub.u32 	%dist01, %len0, 1;
	sub.u32 	%dist01, %dist01, %r28;
	setp.lt.u32 	%pb01, %dist01, %r4;
	mul.wide.u32 	%rdist01, %dist01, 4;
	add.u32 	%r28, %r28, 16;
	// position p at or past the anchor (depth p - anchor below 8): its ancestor's row.
	sub.u32 	%tm0, %r28, %tbase;
	setp.lt.u32 	%ptm, %tm0, 8;
	shl.b32 	%tm0, %tm0, 2;
	shr.u32 	%tm1, %tch0, %tm0;
	and.b32 	%tm1, %tm1, 7;
	add.u32 	%tm1, %tm1, %tbase;
	selp.b32 	%tm1, %tm1, %r28, %ptm;
	rem.u32 	%r27, %tm1, %r3;
	cvt.u64.u32 	%rd47, %r27;
	add.s64 	%rd48, %rd40, %rd47;
	shl.b64 	%rd49, %rd48, 5;
	add.s64 	%rd49, %rd49, %rd42;
	shl.b64 	%rd49, %rd49, 2;
	shl.b64 	%rd50, %rd48, 1;
	add.s64 	%rd50, %rd50, %rd41;
	shl.b64 	%rd50, %rd50, 1;
	add.s64 	%rd51, %rd2, %rd49;
	ld.global.u32 	%kwn01, [%rd51];
	add.s64 	%rd52, %rd3, %rd50;
	ld.global.u16 	%kbn01, [%rd52];
	add.s64 	%rd53, %rd4, %rd50;
	ld.global.u16 	%khn01, [%rd53];
	add.s64 	%rd56, %rd5, %rd49;
	ld.global.u32 	%vwn01, [%rd56];
	add.s64 	%rd57, %rd6, %rd50;
	ld.global.u16 	%vbn01, [%rd57];
	add.s64 	%rd58, %rd7, %rd50;
	ld.global.u16 	%vhn01, [%rd58];
	cvt.u32.u16 	%r29, %kb01;
	shl.b32 	%r29, %r29, 16;
	mov.b32 	%ksc01, %r29;
	cvt.u32.u16 	%r30, %kh01;
	shl.b32 	%r30, %r30, 16;
	mov.b32 	%kbi01, %r30;
	cvt.u32.u16 	%r29, %vb01;
	shl.b32 	%r29, %r29, 16;
	mov.b32 	%vsc01, %r29;
	cvt.u32.u16 	%r30, %vh01;
	shl.b32 	%r30, %r30, 16;
	mov.b32 	%vbi01, %r30;
	bfe.u32 	%r31, %kw01, 0, 8;
	cvt.rn.f32.u32 	%kd01_0, %r31;
	fma.rn.f32 	%kd01_0, %ksc01, %kd01_0, %kbi01;
	bfe.u32 	%r36, %vw01, 0, 8;
	cvt.rn.f32.u32 	%vd01_0, %r36;
	fma.rn.f32 	%vd01_0, %vsc01, %vd01_0, %vbi01;
	bfe.u32 	%r31, %kw01, 8, 8;
	cvt.rn.f32.u32 	%kd01_1, %r31;
	fma.rn.f32 	%kd01_1, %ksc01, %kd01_1, %kbi01;
	bfe.u32 	%r36, %vw01, 8, 8;
	cvt.rn.f32.u32 	%vd01_1, %r36;
	fma.rn.f32 	%vd01_1, %vsc01, %vd01_1, %vbi01;
	bfe.u32 	%r31, %kw01, 16, 8;
	cvt.rn.f32.u32 	%kd01_2, %r31;
	fma.rn.f32 	%kd01_2, %ksc01, %kd01_2, %kbi01;
	bfe.u32 	%r36, %vw01, 16, 8;
	cvt.rn.f32.u32 	%vd01_2, %r36;
	fma.rn.f32 	%vd01_2, %vsc01, %vd01_2, %vbi01;
	bfe.u32 	%r31, %kw01, 24, 8;
	cvt.rn.f32.u32 	%kd01_3, %r31;
	fma.rn.f32 	%kd01_3, %ksc01, %kd01_3, %kbi01;
	bfe.u32 	%r36, %vw01, 24, 8;
	cvt.rn.f32.u32 	%vd01_3, %r36;
	fma.rn.f32 	%vd01_3, %vsc01, %vd01_3, %vbi01;
	and.pred 	%pu000, %ph00, %pa00;
	and.pred 	%pc000, %pu000, %pb00;
	mul.f32 	%s000, %q00_0, %kd00_0;
	fma.rn.f32 	%s000, %q00_1, %kd00_1, %s000;
	fma.rn.f32 	%s000, %q00_2, %kd00_2, %s000;
	fma.rn.f32 	%s000, %q00_3, %kd00_3, %s000;
	mov.f32 	%c000, 0f00000000;
	add.s64 	%rbb000, %rb00, %rdist00;
	@%pc000 ld.global.f32 	%c000, [%rbb000];
	and.pred 	%pu001, %ph01, %pa00;
	and.pred 	%pc001, %pu001, %pb00;
	mul.f32 	%s001, %q01_0, %kd00_0;
	fma.rn.f32 	%s001, %q01_1, %kd00_1, %s001;
	fma.rn.f32 	%s001, %q01_2, %kd00_2, %s001;
	fma.rn.f32 	%s001, %q01_3, %kd00_3, %s001;
	mov.f32 	%c001, 0f00000000;
	add.s64 	%rbb001, %rb01, %rdist00;
	@%pc001 ld.global.f32 	%c001, [%rbb001];
	and.pred 	%pu002, %ph02, %pa00;
	and.pred 	%pc002, %pu002, %pb00;
	mul.f32 	%s002, %q02_0, %kd00_0;
	fma.rn.f32 	%s002, %q02_1, %kd00_1, %s002;
	fma.rn.f32 	%s002, %q02_2, %kd00_2, %s002;
	fma.rn.f32 	%s002, %q02_3, %kd00_3, %s002;
	mov.f32 	%c002, 0f00000000;
	add.s64 	%rbb002, %rb02, %rdist00;
	@%pc002 ld.global.f32 	%c002, [%rbb002];
	and.pred 	%pu003, %ph03, %pa00;
	and.pred 	%pc003, %pu003, %pb00;
	mul.f32 	%s003, %q03_0, %kd00_0;
	fma.rn.f32 	%s003, %q03_1, %kd00_1, %s003;
	fma.rn.f32 	%s003, %q03_2, %kd00_2, %s003;
	fma.rn.f32 	%s003, %q03_3, %kd00_3, %s003;
	mov.f32 	%c003, 0f00000000;
	add.s64 	%rbb003, %rb03, %rdist00;
	@%pc003 ld.global.f32 	%c003, [%rbb003];
	and.pred 	%pu010, %ph00, %pa01;
	and.pred 	%pc010, %pu010, %pb01;
	mul.f32 	%s010, %q00_0, %kd01_0;
	fma.rn.f32 	%s010, %q00_1, %kd01_1, %s010;
	fma.rn.f32 	%s010, %q00_2, %kd01_2, %s010;
	fma.rn.f32 	%s010, %q00_3, %kd01_3, %s010;
	mov.f32 	%c010, 0f00000000;
	add.s64 	%rbb010, %rb00, %rdist01;
	@%pc010 ld.global.f32 	%c010, [%rbb010];
	and.pred 	%pu011, %ph01, %pa01;
	and.pred 	%pc011, %pu011, %pb01;
	mul.f32 	%s011, %q01_0, %kd01_0;
	fma.rn.f32 	%s011, %q01_1, %kd01_1, %s011;
	fma.rn.f32 	%s011, %q01_2, %kd01_2, %s011;
	fma.rn.f32 	%s011, %q01_3, %kd01_3, %s011;
	mov.f32 	%c011, 0f00000000;
	add.s64 	%rbb011, %rb01, %rdist01;
	@%pc011 ld.global.f32 	%c011, [%rbb011];
	and.pred 	%pu012, %ph02, %pa01;
	and.pred 	%pc012, %pu012, %pb01;
	mul.f32 	%s012, %q02_0, %kd01_0;
	fma.rn.f32 	%s012, %q02_1, %kd01_1, %s012;
	fma.rn.f32 	%s012, %q02_2, %kd01_2, %s012;
	fma.rn.f32 	%s012, %q02_3, %kd01_3, %s012;
	mov.f32 	%c012, 0f00000000;
	add.s64 	%rbb012, %rb02, %rdist01;
	@%pc012 ld.global.f32 	%c012, [%rbb012];
	and.pred 	%pu013, %ph03, %pa01;
	and.pred 	%pc013, %pu013, %pb01;
	mul.f32 	%s013, %q03_0, %kd01_0;
	fma.rn.f32 	%s013, %q03_1, %kd01_1, %s013;
	fma.rn.f32 	%s013, %q03_2, %kd01_2, %s013;
	fma.rn.f32 	%s013, %q03_3, %kd01_3, %s013;
	mov.f32 	%c013, 0f00000000;
	add.s64 	%rbb013, %rb03, %rdist01;
	@%pc013 ld.global.f32 	%c013, [%rbb013];
	shfl.sync.bfly.b32 	%x000, %s000, 16, 31, -1;
	shfl.sync.bfly.b32 	%x001, %s001, 16, 31, -1;
	shfl.sync.bfly.b32 	%x002, %s002, 16, 31, -1;
	shfl.sync.bfly.b32 	%x003, %s003, 16, 31, -1;
	shfl.sync.bfly.b32 	%x010, %s010, 16, 31, -1;
	shfl.sync.bfly.b32 	%x011, %s011, 16, 31, -1;
	shfl.sync.bfly.b32 	%x012, %s012, 16, 31, -1;
	shfl.sync.bfly.b32 	%x013, %s013, 16, 31, -1;
	add.f32 	%s000, %s000, %x000;
	add.f32 	%s001, %s001, %x001;
	add.f32 	%s002, %s002, %x002;
	add.f32 	%s003, %s003, %x003;
	add.f32 	%s010, %s010, %x010;
	add.f32 	%s011, %s011, %x011;
	add.f32 	%s012, %s012, %x012;
	add.f32 	%s013, %s013, %x013;
	shfl.sync.bfly.b32 	%x000, %s000, 8, 31, -1;
	shfl.sync.bfly.b32 	%x001, %s001, 8, 31, -1;
	shfl.sync.bfly.b32 	%x002, %s002, 8, 31, -1;
	shfl.sync.bfly.b32 	%x003, %s003, 8, 31, -1;
	shfl.sync.bfly.b32 	%x010, %s010, 8, 31, -1;
	shfl.sync.bfly.b32 	%x011, %s011, 8, 31, -1;
	shfl.sync.bfly.b32 	%x012, %s012, 8, 31, -1;
	shfl.sync.bfly.b32 	%x013, %s013, 8, 31, -1;
	add.f32 	%s000, %s000, %x000;
	add.f32 	%s001, %s001, %x001;
	add.f32 	%s002, %s002, %x002;
	add.f32 	%s003, %s003, %x003;
	add.f32 	%s010, %s010, %x010;
	add.f32 	%s011, %s011, %x011;
	add.f32 	%s012, %s012, %x012;
	add.f32 	%s013, %s013, %x013;
	shfl.sync.bfly.b32 	%x000, %s000, 4, 31, -1;
	shfl.sync.bfly.b32 	%x001, %s001, 4, 31, -1;
	shfl.sync.bfly.b32 	%x002, %s002, 4, 31, -1;
	shfl.sync.bfly.b32 	%x003, %s003, 4, 31, -1;
	shfl.sync.bfly.b32 	%x010, %s010, 4, 31, -1;
	shfl.sync.bfly.b32 	%x011, %s011, 4, 31, -1;
	shfl.sync.bfly.b32 	%x012, %s012, 4, 31, -1;
	shfl.sync.bfly.b32 	%x013, %s013, 4, 31, -1;
	add.f32 	%s000, %s000, %x000;
	add.f32 	%s001, %s001, %x001;
	add.f32 	%s002, %s002, %x002;
	add.f32 	%s003, %s003, %x003;
	add.f32 	%s010, %s010, %x010;
	add.f32 	%s011, %s011, %x011;
	add.f32 	%s012, %s012, %x012;
	add.f32 	%s013, %s013, %x013;
	shfl.sync.bfly.b32 	%x000, %s000, 2, 31, -1;
	shfl.sync.bfly.b32 	%x001, %s001, 2, 31, -1;
	shfl.sync.bfly.b32 	%x002, %s002, 2, 31, -1;
	shfl.sync.bfly.b32 	%x003, %s003, 2, 31, -1;
	shfl.sync.bfly.b32 	%x010, %s010, 2, 31, -1;
	shfl.sync.bfly.b32 	%x011, %s011, 2, 31, -1;
	shfl.sync.bfly.b32 	%x012, %s012, 2, 31, -1;
	shfl.sync.bfly.b32 	%x013, %s013, 2, 31, -1;
	add.f32 	%s000, %s000, %x000;
	add.f32 	%s001, %s001, %x001;
	add.f32 	%s002, %s002, %x002;
	add.f32 	%s003, %s003, %x003;
	add.f32 	%s010, %s010, %x010;
	add.f32 	%s011, %s011, %x011;
	add.f32 	%s012, %s012, %x012;
	add.f32 	%s013, %s013, %x013;
	shfl.sync.bfly.b32 	%x000, %s000, 1, 31, -1;
	shfl.sync.bfly.b32 	%x001, %s001, 1, 31, -1;
	shfl.sync.bfly.b32 	%x002, %s002, 1, 31, -1;
	shfl.sync.bfly.b32 	%x003, %s003, 1, 31, -1;
	shfl.sync.bfly.b32 	%x010, %s010, 1, 31, -1;
	shfl.sync.bfly.b32 	%x011, %s011, 1, 31, -1;
	shfl.sync.bfly.b32 	%x012, %s012, 1, 31, -1;
	shfl.sync.bfly.b32 	%x013, %s013, 1, 31, -1;
	add.f32 	%s000, %s000, %x000;
	add.f32 	%s001, %s001, %x001;
	add.f32 	%s002, %s002, %x002;
	add.f32 	%s003, %s003, %x003;
	add.f32 	%s010, %s010, %x010;
	add.f32 	%s011, %s011, %x011;
	add.f32 	%s012, %s012, %x012;
	add.f32 	%s013, %s013, %x013;
	add.f32 	%s000, %s000, %c000;
	max.f32 	%mx000, %m00, %s000;
	sub.f32 	%pr000, %m00, %mx000;
	mul.f32 	%pr000, %pr000, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr000, %pr000;
	sub.f32 	%pp000, %s000, %mx000;
	mul.f32 	%pp000, %pp000, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp000, %pp000;
	@%pu000 mov.f32 	%m00, %mx000;
	@%pu000 fma.rn.f32 	%l00, %l00, %pr000, %pp000;
	mul.f32 	%w000, %vd00_0, %pp000;
	@%pu000 fma.rn.f32 	%a00_0, %a00_0, %pr000, %w000;
	mul.f32 	%w000, %vd00_1, %pp000;
	@%pu000 fma.rn.f32 	%a00_1, %a00_1, %pr000, %w000;
	mul.f32 	%w000, %vd00_2, %pp000;
	@%pu000 fma.rn.f32 	%a00_2, %a00_2, %pr000, %w000;
	mul.f32 	%w000, %vd00_3, %pp000;
	@%pu000 fma.rn.f32 	%a00_3, %a00_3, %pr000, %w000;
	add.f32 	%s001, %s001, %c001;
	max.f32 	%mx001, %m01, %s001;
	sub.f32 	%pr001, %m01, %mx001;
	mul.f32 	%pr001, %pr001, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr001, %pr001;
	sub.f32 	%pp001, %s001, %mx001;
	mul.f32 	%pp001, %pp001, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp001, %pp001;
	@%pu001 mov.f32 	%m01, %mx001;
	@%pu001 fma.rn.f32 	%l01, %l01, %pr001, %pp001;
	mul.f32 	%w001, %vd00_0, %pp001;
	@%pu001 fma.rn.f32 	%a01_0, %a01_0, %pr001, %w001;
	mul.f32 	%w001, %vd00_1, %pp001;
	@%pu001 fma.rn.f32 	%a01_1, %a01_1, %pr001, %w001;
	mul.f32 	%w001, %vd00_2, %pp001;
	@%pu001 fma.rn.f32 	%a01_2, %a01_2, %pr001, %w001;
	mul.f32 	%w001, %vd00_3, %pp001;
	@%pu001 fma.rn.f32 	%a01_3, %a01_3, %pr001, %w001;
	add.f32 	%s002, %s002, %c002;
	max.f32 	%mx002, %m02, %s002;
	sub.f32 	%pr002, %m02, %mx002;
	mul.f32 	%pr002, %pr002, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr002, %pr002;
	sub.f32 	%pp002, %s002, %mx002;
	mul.f32 	%pp002, %pp002, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp002, %pp002;
	@%pu002 mov.f32 	%m02, %mx002;
	@%pu002 fma.rn.f32 	%l02, %l02, %pr002, %pp002;
	mul.f32 	%w002, %vd00_0, %pp002;
	@%pu002 fma.rn.f32 	%a02_0, %a02_0, %pr002, %w002;
	mul.f32 	%w002, %vd00_1, %pp002;
	@%pu002 fma.rn.f32 	%a02_1, %a02_1, %pr002, %w002;
	mul.f32 	%w002, %vd00_2, %pp002;
	@%pu002 fma.rn.f32 	%a02_2, %a02_2, %pr002, %w002;
	mul.f32 	%w002, %vd00_3, %pp002;
	@%pu002 fma.rn.f32 	%a02_3, %a02_3, %pr002, %w002;
	add.f32 	%s003, %s003, %c003;
	max.f32 	%mx003, %m03, %s003;
	sub.f32 	%pr003, %m03, %mx003;
	mul.f32 	%pr003, %pr003, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr003, %pr003;
	sub.f32 	%pp003, %s003, %mx003;
	mul.f32 	%pp003, %pp003, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp003, %pp003;
	@%pu003 mov.f32 	%m03, %mx003;
	@%pu003 fma.rn.f32 	%l03, %l03, %pr003, %pp003;
	mul.f32 	%w003, %vd00_0, %pp003;
	@%pu003 fma.rn.f32 	%a03_0, %a03_0, %pr003, %w003;
	mul.f32 	%w003, %vd00_1, %pp003;
	@%pu003 fma.rn.f32 	%a03_1, %a03_1, %pr003, %w003;
	mul.f32 	%w003, %vd00_2, %pp003;
	@%pu003 fma.rn.f32 	%a03_2, %a03_2, %pr003, %w003;
	mul.f32 	%w003, %vd00_3, %pp003;
	@%pu003 fma.rn.f32 	%a03_3, %a03_3, %pr003, %w003;
	add.f32 	%s010, %s010, %c010;
	max.f32 	%mx010, %m00, %s010;
	sub.f32 	%pr010, %m00, %mx010;
	mul.f32 	%pr010, %pr010, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr010, %pr010;
	sub.f32 	%pp010, %s010, %mx010;
	mul.f32 	%pp010, %pp010, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp010, %pp010;
	@%pu010 mov.f32 	%m00, %mx010;
	@%pu010 fma.rn.f32 	%l00, %l00, %pr010, %pp010;
	mul.f32 	%w010, %vd01_0, %pp010;
	@%pu010 fma.rn.f32 	%a00_0, %a00_0, %pr010, %w010;
	mul.f32 	%w010, %vd01_1, %pp010;
	@%pu010 fma.rn.f32 	%a00_1, %a00_1, %pr010, %w010;
	mul.f32 	%w010, %vd01_2, %pp010;
	@%pu010 fma.rn.f32 	%a00_2, %a00_2, %pr010, %w010;
	mul.f32 	%w010, %vd01_3, %pp010;
	@%pu010 fma.rn.f32 	%a00_3, %a00_3, %pr010, %w010;
	add.f32 	%s011, %s011, %c011;
	max.f32 	%mx011, %m01, %s011;
	sub.f32 	%pr011, %m01, %mx011;
	mul.f32 	%pr011, %pr011, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr011, %pr011;
	sub.f32 	%pp011, %s011, %mx011;
	mul.f32 	%pp011, %pp011, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp011, %pp011;
	@%pu011 mov.f32 	%m01, %mx011;
	@%pu011 fma.rn.f32 	%l01, %l01, %pr011, %pp011;
	mul.f32 	%w011, %vd01_0, %pp011;
	@%pu011 fma.rn.f32 	%a01_0, %a01_0, %pr011, %w011;
	mul.f32 	%w011, %vd01_1, %pp011;
	@%pu011 fma.rn.f32 	%a01_1, %a01_1, %pr011, %w011;
	mul.f32 	%w011, %vd01_2, %pp011;
	@%pu011 fma.rn.f32 	%a01_2, %a01_2, %pr011, %w011;
	mul.f32 	%w011, %vd01_3, %pp011;
	@%pu011 fma.rn.f32 	%a01_3, %a01_3, %pr011, %w011;
	add.f32 	%s012, %s012, %c012;
	max.f32 	%mx012, %m02, %s012;
	sub.f32 	%pr012, %m02, %mx012;
	mul.f32 	%pr012, %pr012, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr012, %pr012;
	sub.f32 	%pp012, %s012, %mx012;
	mul.f32 	%pp012, %pp012, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp012, %pp012;
	@%pu012 mov.f32 	%m02, %mx012;
	@%pu012 fma.rn.f32 	%l02, %l02, %pr012, %pp012;
	mul.f32 	%w012, %vd01_0, %pp012;
	@%pu012 fma.rn.f32 	%a02_0, %a02_0, %pr012, %w012;
	mul.f32 	%w012, %vd01_1, %pp012;
	@%pu012 fma.rn.f32 	%a02_1, %a02_1, %pr012, %w012;
	mul.f32 	%w012, %vd01_2, %pp012;
	@%pu012 fma.rn.f32 	%a02_2, %a02_2, %pr012, %w012;
	mul.f32 	%w012, %vd01_3, %pp012;
	@%pu012 fma.rn.f32 	%a02_3, %a02_3, %pr012, %w012;
	add.f32 	%s013, %s013, %c013;
	max.f32 	%mx013, %m03, %s013;
	sub.f32 	%pr013, %m03, %mx013;
	mul.f32 	%pr013, %pr013, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr013, %pr013;
	sub.f32 	%pp013, %s013, %mx013;
	mul.f32 	%pp013, %pp013, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp013, %pp013;
	@%pu013 mov.f32 	%m03, %mx013;
	@%pu013 fma.rn.f32 	%l03, %l03, %pr013, %pp013;
	mul.f32 	%w013, %vd01_0, %pp013;
	@%pu013 fma.rn.f32 	%a03_0, %a03_0, %pr013, %w013;
	mul.f32 	%w013, %vd01_1, %pp013;
	@%pu013 fma.rn.f32 	%a03_1, %a03_1, %pr013, %w013;
	mul.f32 	%w013, %vd01_2, %pp013;
	@%pu013 fma.rn.f32 	%a03_2, %a03_2, %pr013, %w013;
	mul.f32 	%w013, %vd01_3, %pp013;
	@%pu013 fma.rn.f32 	%a03_3, %a03_3, %pr013, %w013;
	add.u32 	%pk0, %pk0, 16;
	mov.b32 	%kw00, %kwn00;
	mov.b32 	%vw00, %vwn00;
	mov.b16 	%kb00, %kbn00;
	mov.b16 	%kh00, %khn00;
	mov.b16 	%vb00, %vbn00;
	mov.b16 	%vh00, %vhn00;
	mov.b32 	%kw01, %kwn01;
	mov.b32 	%vw01, %vwn01;
	mov.b16 	%kb01, %kbn01;
	mov.b16 	%kh01, %khn01;
	mov.b16 	%vb01, %vbn01;
	mov.b16 	%vh01, %vhn01;
	bra 	V8_LOOP;
V8_DONE:
	// each warp's (m, l) and 128 partial sums of every piece to shared memory.
	mov.u32 	%r37, v8_acc;
	mov.u32 	%r38, v8_m;
	mov.u32 	%r39, v8_l;
	shl.b32 	%r40, %r_tid, 4;
	add.u32 	%r40, %r37, %r40;
	shl.b32 	%r41, %r_warp, 2;
	setp.ne.u32 	%p6, %r_lane, 0;
	st.shared.v4.f32 	[%r40+0], {%a00_0, %a00_1, %a00_2, %a00_3};
	add.u32 	%r42, %r38, %r41;
	@!%p6 st.shared.f32 	[%r42+0], %m00;
	add.u32 	%r43, %r39, %r41;
	@!%p6 st.shared.f32 	[%r43+0], %l00;
	st.shared.v4.f32 	[%r40+4096], {%a01_0, %a01_1, %a01_2, %a01_3};
	add.u32 	%r42, %r38, %r41;
	@!%p6 st.shared.f32 	[%r42+32], %m01;
	add.u32 	%r43, %r39, %r41;
	@!%p6 st.shared.f32 	[%r43+32], %l01;
	st.shared.v4.f32 	[%r40+8192], {%a02_0, %a02_1, %a02_2, %a02_3};
	add.u32 	%r42, %r38, %r41;
	@!%p6 st.shared.f32 	[%r42+64], %m02;
	add.u32 	%r43, %r39, %r41;
	@!%p6 st.shared.f32 	[%r43+64], %l02;
	st.shared.v4.f32 	[%r40+12288], {%a03_0, %a03_1, %a03_2, %a03_3};
	add.u32 	%r42, %r38, %r41;
	@!%p6 st.shared.f32 	[%r42+96], %m03;
	add.u32 	%r43, %r39, %r41;
	@!%p6 st.shared.f32 	[%r43+96], %l03;
	bar.sync 	0;
	// the pieces merged in warp order: threads 128 k .. take piece k, k + 2, ..
	and.b32 	%r44, %r_tid, 127;
	shr.u32 	%r45, %r_tid, 7;
	setp.ne.u32 	%p7, %r45, 0;
	@%p7 bra 	V8_P0;
	@!%ph00 bra 	V8_P0;
	mov.f32 	%f50, 0fFF800000;
	ld.shared.f32 	%f51, [%r38+0];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+4];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+8];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+12];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+16];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+20];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+24];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+28];
	max.f32 	%f50, %f50, %f51;
	setp.eq.f32 	%p8, %f50, 0fFF800000;
	selp.f32 	%f52, 0f00000000, %f50, %p8;
	mov.f32 	%f53, 0f00000000;
	mov.f32 	%f54, 0f00000000;
	shl.b32 	%r46, %r44, 2;
	add.u32 	%r46, %r37, %r46;
	ld.shared.f32 	%f55, [%r38+0];
	ld.shared.f32 	%f56, [%r39+0];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+0];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+4];
	ld.shared.f32 	%f56, [%r39+4];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+512];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+8];
	ld.shared.f32 	%f56, [%r39+8];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+1024];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+12];
	ld.shared.f32 	%f56, [%r39+12];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+1536];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+16];
	ld.shared.f32 	%f56, [%r39+16];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+2048];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+20];
	ld.shared.f32 	%f56, [%r39+20];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+2560];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+24];
	ld.shared.f32 	%f56, [%r39+24];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+3072];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+28];
	ld.shared.f32 	%f56, [%r39+28];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+3584];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	// piece (head splits + split): acc at its 128 + t, m and l by thread 0 of the piece.
	mad.lo.u32 	%r47, %r_g, %r2, 0;
	mad.lo.u32 	%r47, %r47, %r6, %r_split;
	shl.b32 	%r48, %r47, 7;
	add.u32 	%r48, %r48, %r44;
	mul.wide.u32 	%rd59, %r48, 4;
	add.s64 	%rd59, %racc0, %rd59;
	st.global.f32 	[%rd59], %f54;
	setp.ne.u32 	%p9, %r44, 0;
	@%p9 bra 	V8_P0;
	mul.wide.u32 	%rd60, %r47, 4;
	add.s64 	%rd61, %rm0, %rd60;
	st.global.f32 	[%rd61], %f50;
	add.s64 	%rd62, %rl0, %rd60;
	st.global.f32 	[%rd62], %f53;
V8_P0:
	setp.ne.u32 	%p7, %r45, 1;
	@%p7 bra 	V8_P1;
	@!%ph01 bra 	V8_P1;
	mov.f32 	%f50, 0fFF800000;
	ld.shared.f32 	%f51, [%r38+32];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+36];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+40];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+44];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+48];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+52];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+56];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+60];
	max.f32 	%f50, %f50, %f51;
	setp.eq.f32 	%p8, %f50, 0fFF800000;
	selp.f32 	%f52, 0f00000000, %f50, %p8;
	mov.f32 	%f53, 0f00000000;
	mov.f32 	%f54, 0f00000000;
	shl.b32 	%r46, %r44, 2;
	add.u32 	%r46, %r37, %r46;
	ld.shared.f32 	%f55, [%r38+32];
	ld.shared.f32 	%f56, [%r39+32];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+4096];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+36];
	ld.shared.f32 	%f56, [%r39+36];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+4608];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+40];
	ld.shared.f32 	%f56, [%r39+40];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+5120];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+44];
	ld.shared.f32 	%f56, [%r39+44];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+5632];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+48];
	ld.shared.f32 	%f56, [%r39+48];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+6144];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+52];
	ld.shared.f32 	%f56, [%r39+52];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+6656];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+56];
	ld.shared.f32 	%f56, [%r39+56];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+7168];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+60];
	ld.shared.f32 	%f56, [%r39+60];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+7680];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	// piece (head splits + split): acc at its 128 + t, m and l by thread 0 of the piece.
	mad.lo.u32 	%r47, %r_g, %r2, 1;
	mad.lo.u32 	%r47, %r47, %r6, %r_split;
	shl.b32 	%r48, %r47, 7;
	add.u32 	%r48, %r48, %r44;
	mul.wide.u32 	%rd59, %r48, 4;
	add.s64 	%rd59, %racc0, %rd59;
	st.global.f32 	[%rd59], %f54;
	setp.ne.u32 	%p9, %r44, 0;
	@%p9 bra 	V8_P1;
	mul.wide.u32 	%rd60, %r47, 4;
	add.s64 	%rd61, %rm0, %rd60;
	st.global.f32 	[%rd61], %f50;
	add.s64 	%rd62, %rl0, %rd60;
	st.global.f32 	[%rd62], %f53;
V8_P1:
	setp.ne.u32 	%p7, %r45, 0;
	@%p7 bra 	V8_P2;
	@!%ph02 bra 	V8_P2;
	mov.f32 	%f50, 0fFF800000;
	ld.shared.f32 	%f51, [%r38+64];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+68];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+72];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+76];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+80];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+84];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+88];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+92];
	max.f32 	%f50, %f50, %f51;
	setp.eq.f32 	%p8, %f50, 0fFF800000;
	selp.f32 	%f52, 0f00000000, %f50, %p8;
	mov.f32 	%f53, 0f00000000;
	mov.f32 	%f54, 0f00000000;
	shl.b32 	%r46, %r44, 2;
	add.u32 	%r46, %r37, %r46;
	ld.shared.f32 	%f55, [%r38+64];
	ld.shared.f32 	%f56, [%r39+64];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+8192];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+68];
	ld.shared.f32 	%f56, [%r39+68];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+8704];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+72];
	ld.shared.f32 	%f56, [%r39+72];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+9216];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+76];
	ld.shared.f32 	%f56, [%r39+76];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+9728];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+80];
	ld.shared.f32 	%f56, [%r39+80];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+10240];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+84];
	ld.shared.f32 	%f56, [%r39+84];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+10752];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+88];
	ld.shared.f32 	%f56, [%r39+88];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+11264];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+92];
	ld.shared.f32 	%f56, [%r39+92];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+11776];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	// piece (head splits + split): acc at its 128 + t, m and l by thread 0 of the piece.
	mad.lo.u32 	%r47, %r_g, %r2, 2;
	mad.lo.u32 	%r47, %r47, %r6, %r_split;
	shl.b32 	%r48, %r47, 7;
	add.u32 	%r48, %r48, %r44;
	mul.wide.u32 	%rd59, %r48, 4;
	add.s64 	%rd59, %racc0, %rd59;
	st.global.f32 	[%rd59], %f54;
	setp.ne.u32 	%p9, %r44, 0;
	@%p9 bra 	V8_P2;
	mul.wide.u32 	%rd60, %r47, 4;
	add.s64 	%rd61, %rm0, %rd60;
	st.global.f32 	[%rd61], %f50;
	add.s64 	%rd62, %rl0, %rd60;
	st.global.f32 	[%rd62], %f53;
V8_P2:
	setp.ne.u32 	%p7, %r45, 1;
	@%p7 bra 	V8_P3;
	@!%ph03 bra 	V8_P3;
	mov.f32 	%f50, 0fFF800000;
	ld.shared.f32 	%f51, [%r38+96];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+100];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+104];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+108];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+112];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+116];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+120];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+124];
	max.f32 	%f50, %f50, %f51;
	setp.eq.f32 	%p8, %f50, 0fFF800000;
	selp.f32 	%f52, 0f00000000, %f50, %p8;
	mov.f32 	%f53, 0f00000000;
	mov.f32 	%f54, 0f00000000;
	shl.b32 	%r46, %r44, 2;
	add.u32 	%r46, %r37, %r46;
	ld.shared.f32 	%f55, [%r38+96];
	ld.shared.f32 	%f56, [%r39+96];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+12288];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+100];
	ld.shared.f32 	%f56, [%r39+100];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+12800];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+104];
	ld.shared.f32 	%f56, [%r39+104];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+13312];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+108];
	ld.shared.f32 	%f56, [%r39+108];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+13824];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+112];
	ld.shared.f32 	%f56, [%r39+112];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+14336];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+116];
	ld.shared.f32 	%f56, [%r39+116];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+14848];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+120];
	ld.shared.f32 	%f56, [%r39+120];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+15360];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+124];
	ld.shared.f32 	%f56, [%r39+124];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+15872];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	// piece (head splits + split): acc at its 128 + t, m and l by thread 0 of the piece.
	mad.lo.u32 	%r47, %r_g, %r2, 3;
	mad.lo.u32 	%r47, %r47, %r6, %r_split;
	shl.b32 	%r48, %r47, 7;
	add.u32 	%r48, %r48, %r44;
	mul.wide.u32 	%rd59, %r48, 4;
	add.s64 	%rd59, %racc0, %rd59;
	st.global.f32 	[%rd59], %f54;
	setp.ne.u32 	%p9, %r44, 0;
	@%p9 bra 	V8_P3;
	mul.wide.u32 	%rd60, %r47, 4;
	add.s64 	%rd61, %rm0, %rd60;
	st.global.f32 	[%rd61], %f50;
	add.s64 	%rd62, %rl0, %rd60;
	st.global.f32 	[%rd62], %f53;
V8_P3:
V8_END:
	ret;
}

// rel_attn_decode_q4_splitk_tree_f32: rel_attn_decode_q4_splitk_tok10_f32 (Phase 10) with the tree layout's substitutions (see the module's head).
.visible .entry rel_attn_decode_q4_splitk_tree_f32(
	.param .u64 v4_q,
	.param .u64 v4_k_q,
	.param .u64 v4_k_sb,
	.param .u64 v4_v_q,
	.param .u64 v4_v_sb,
	.param .u64 v4_rel,
	.param .u64 v4_part_m,
	.param .u64 v4_part_l,
	.param .u64 v4_part_acc,
	.param .u64 v4_cursor,
	.param .u32 v4_heads,
	.param .u32 v4_group,
	.param .u32 v4_capacity,
	.param .u32 v4_distances,
	.param .u32 v4_window,
	.param .u32 v4_splits,
	.param .f32 v4_scale,
	.param .u32 v4_q_ts,
	.param .u32 v4_rel_ts,
	.param .u32 v4_part_m_ts,
	.param .u32 v4_part_l_ts,
	.param .u32 v4_part_acc_ts,
	.param .u32 v4_zstep,
	.param .u32 v4_ntok,
	.param .u64 v4_tree
)
{
	.reg .pred 	%p<16>;
	.reg .b32 	%r<64>;
	.reg .f32 	%f<64>;
	.reg .b64 	%rd<64>;
	.reg .b16 	%rs<8>;
	.reg .b32 	%r_lane, %r_warp, %r_tid, %r_g, %r_split, %r_r0, %r_G;
	.reg .pred 	%p_any;
	// a block's pieces (rows times heads) of eight warps' 128 partial sums
	.shared .align 16 .f32 v4_acc[4096];
	.shared .align 4 .f32 v4_m[32];
	.shared .align 4 .f32 v4_l[32];
	.reg .b32 	%len0, %lo0, %hi0, %t0, %pk0;
	.reg .b32 	%tdep0, %tch0, %tbase, %tm0, %tm1;
	.reg .b64 	%rd_tree;
	.reg .pred 	%ptm;
	.reg .pred 	%pv0;
	.reg .b64 	%rq0, %rr0, %rm0, %rl0, %racc0;
	.reg .b32 	%kw00, %vw00, %ks00, %vs00, %kwn00, %vwn00, %ksn00, %vsn00, %dist00;
	.reg .f32 	%kd00_<4>, %vd00_<4>, %ksc00, %kbi00, %vsc00, %vbi00;
	.reg .pred 	%pa00, %pb00;
	.reg .b64 	%rdist00;
	.reg .b32 	%kw01, %vw01, %ks01, %vs01, %kwn01, %vwn01, %ksn01, %vsn01, %dist01;
	.reg .f32 	%kd01_<4>, %vd01_<4>, %ksc01, %kbi01, %vsc01, %vbi01;
	.reg .pred 	%pa01, %pb01;
	.reg .b64 	%rdist01;
	.reg .f32 	%q00_<4>, %a00_<4>, %m00, %l00;
	.reg .b64 	%rb00;
	.reg .pred 	%ph00;
	.reg .f32 	%s000, %x000, %c000, %mx000, %pr000, %pp000, %w000;
	.reg .b64 	%rbb000;
	.reg .pred 	%pu000, %pc000;
	.reg .f32 	%s010, %x010, %c010, %mx010, %pr010, %pp010, %w010;
	.reg .b64 	%rbb010;
	.reg .pred 	%pu010, %pc010;
	.reg .f32 	%q01_<4>, %a01_<4>, %m01, %l01;
	.reg .b64 	%rb01;
	.reg .pred 	%ph01;
	.reg .f32 	%s001, %x001, %c001, %mx001, %pr001, %pp001, %w001;
	.reg .b64 	%rbb001;
	.reg .pred 	%pu001, %pc001;
	.reg .f32 	%s011, %x011, %c011, %mx011, %pr011, %pp011, %w011;
	.reg .b64 	%rbb011;
	.reg .pred 	%pu011, %pc011;
	.reg .f32 	%q02_<4>, %a02_<4>, %m02, %l02;
	.reg .b64 	%rb02;
	.reg .pred 	%ph02;
	.reg .f32 	%s002, %x002, %c002, %mx002, %pr002, %pp002, %w002;
	.reg .b64 	%rbb002;
	.reg .pred 	%pu002, %pc002;
	.reg .f32 	%s012, %x012, %c012, %mx012, %pr012, %pp012, %w012;
	.reg .b64 	%rbb012;
	.reg .pred 	%pu012, %pc012;
	.reg .f32 	%q03_<4>, %a03_<4>, %m03, %l03;
	.reg .b64 	%rb03;
	.reg .pred 	%ph03;
	.reg .f32 	%s003, %x003, %c003, %mx003, %pr003, %pp003, %w003;
	.reg .b64 	%rbb003;
	.reg .pred 	%pu003, %pc003;
	.reg .f32 	%s013, %x013, %c013, %mx013, %pr013, %pp013, %w013;
	.reg .b64 	%rbb013;
	.reg .pred 	%pu013, %pc013;

	ld.param.u64 	%rd1, [v4_q];
	cvta.to.global.u64 	%rd1, %rd1;
	ld.param.u64 	%rd2, [v4_k_q];
	cvta.to.global.u64 	%rd2, %rd2;
	ld.param.u64 	%rd3, [v4_k_sb];
	cvta.to.global.u64 	%rd3, %rd3;
	ld.param.u64 	%rd4, [v4_v_q];
	cvta.to.global.u64 	%rd4, %rd4;
	ld.param.u64 	%rd5, [v4_v_sb];
	cvta.to.global.u64 	%rd5, %rd5;
	ld.param.u64 	%rd6, [v4_rel];
	cvta.to.global.u64 	%rd6, %rd6;
	ld.param.u64 	%rd7, [v4_part_m];
	cvta.to.global.u64 	%rd7, %rd7;
	ld.param.u64 	%rd8, [v4_part_l];
	cvta.to.global.u64 	%rd8, %rd8;
	ld.param.u64 	%rd9, [v4_part_acc];
	cvta.to.global.u64 	%rd9, %rd9;
	ld.param.u64 	%rd10, [v4_cursor];
	cvta.to.global.u64 	%rd10, %rd10;
	ld.param.u32 	%r1, [v4_heads];
	ld.param.u32 	%r2, [v4_group];
	ld.param.u32 	%r3, [v4_capacity];
	ld.param.u32 	%r4, [v4_distances];
	ld.param.u32 	%r5, [v4_window];
	ld.param.u32 	%r6, [v4_splits];
	ld.param.u32 	%r7, [v4_q_ts];
	ld.param.u32 	%r8, [v4_rel_ts];
	ld.param.u32 	%r9, [v4_part_m_ts];
	ld.param.u32 	%r10, [v4_part_l_ts];
	ld.param.u32 	%r11, [v4_part_acc_ts];
	ld.param.u32 	%r12, [v4_zstep];
	ld.param.u32 	%r13, [v4_ntok];
	ld.param.f32 	%f1, [v4_scale];
	mov.u32 	%r_tid, %tid.x;
	and.b32 	%r_lane, %r_tid, 31;
	shr.u32 	%r_warp, %r_tid, 5;
	mov.u32 	%r_split, %ctaid.y;
	mov.u32 	%r_g, %ctaid.z;
	setp.gt.u32 	%p1, %r2, 4;
	@%p1 bra 	V4_END;
	setp.ge.u32 	%p1, %r_split, %r6;
	@%p1 bra 	V4_END;
	div.u32 	%r_G, %r1, %r2;
	setp.ge.u32 	%p1, %r_g, %r_G;
	@%p1 bra 	V4_END;
	mov.u32 	%r14, %ctaid.x;
	mul.lo.u32 	%r_r0, %r14, 1;
	setp.ge.u32 	%p1, %r_r0, %r13;
	@%p1 bra 	V4_END;
	ld.global.u32 	%r15, [%rd10+4];
	// the KV head's first cache row, the lane's scale group and word.
	mul.wide.u32 	%rd40, %r_g, %r3;
	shr.u32 	%r16, %r_lane, 4;
	cvt.u64.u32 	%rd41, %r16;
	shr.u32 	%r17, %r_lane, 1;
	cvt.u64.u32 	%rd42, %r17;
	// this lane's four nibbles start at bit 16 (lane % 2).
	and.b32 	%r18, %r_lane, 1;
	shl.b32 	%r18, %r18, 4;
	add.u32 	%r19, %r18, 4;
	add.u32 	%r20, %r18, 8;
	add.u32 	%r21, %r18, 12;
	// row 0: t = r0 + 0, sequence length cursor[1] + t zstep, its piece lo .. hi of split s.
	add.u32 	%t0, %r_r0, 0;
	setp.lt.u32 	%pv0, %t0, %r13;
	// the tree row: its depth (sequence length cursor[1] + depth zstep) and its ancestors by
	// depth (chain[t], a row a nibble); keys at the anchor's position cursor[1] - 1 and after
	// are read from the ancestor's row, so the row attends its prefix and own chain alone.
	ld.param.u64 	%rd_tree, [v4_tree];
	cvta.to.global.u64 	%rd_tree, %rd_tree;
	mul.wide.u32 	%rd43, %t0, 4;
	add.s64 	%rd43, %rd_tree, %rd43;
	ld.global.u32 	%tdep0, [%rd43+32];
	ld.global.u32 	%tch0, [%rd43+192];
	sub.u32 	%tbase, %r15, 1;
	mad.lo.u32 	%len0, %tdep0, %r12, %r15;
	sub.u32 	%r22, %len0, %r5;
	setp.eq.u32 	%p2, %r5, 0;
	setp.le.u32 	%p3, %len0, %r5;
	or.pred 	%p2, %p2, %p3;
	selp.b32 	%r22, 0, %r22, %p2;
	sub.u32 	%r23, %len0, %r22;
	add.u32 	%r24, %r23, %r6;
	sub.u32 	%r24, %r24, 1;
	div.u32 	%r24, %r24, %r6;
	mad.lo.u32 	%lo0, %r_split, %r24, %r22;
	add.u32 	%hi0, %lo0, %r24;
	min.u32 	%hi0, %hi0, %len0;
	selp.b32 	%hi0, %hi0, 0, %pv0;
	// its q, rel and partial rows (moved by their token strides).
	mul.wide.u32 	%rd43, %t0, %r7;
	shl.b64 	%rd43, %rd43, 2;
	add.s64 	%rq0, %rd1, %rd43;
	mul.wide.u32 	%rd43, %t0, %r8;
	shl.b64 	%rd43, %rd43, 2;
	add.s64 	%rr0, %rd6, %rd43;
	mul.wide.u32 	%rd43, %t0, %r9;
	shl.b64 	%rd43, %rd43, 2;
	add.s64 	%rm0, %rd7, %rd43;
	mul.wide.u32 	%rd43, %t0, %r10;
	shl.b64 	%rd43, %rd43, 2;
	add.s64 	%rl0, %rd8, %rd43;
	mul.wide.u32 	%rd43, %t0, %r11;
	shl.b64 	%rd43, %rd43, 2;
	add.s64 	%racc0, %rd9, %rd43;
	add.u32 	%pk0, %lo0, %r_warp;
	// the first position's words (any position's cache row is in the cache).
	add.u32 	%r28, %pk0, 0;
	// position p at or past the anchor (depth p - anchor below 8): its ancestor's row.
	sub.u32 	%tm0, %r28, %tbase;
	setp.lt.u32 	%ptm, %tm0, 8;
	shl.b32 	%tm0, %tm0, 2;
	shr.u32 	%tm1, %tch0, %tm0;
	and.b32 	%tm1, %tm1, 7;
	add.u32 	%tm1, %tm1, %tbase;
	selp.b32 	%tm1, %tm1, %r28, %ptm;
	rem.u32 	%r27, %tm1, %r3;
	cvt.u64.u32 	%rd47, %r27;
	add.s64 	%rd48, %rd40, %rd47;
	shl.b64 	%rd49, %rd48, 4;
	add.s64 	%rd49, %rd49, %rd42;
	shl.b64 	%rd49, %rd49, 2;
	shl.b64 	%rd50, %rd48, 1;
	add.s64 	%rd50, %rd50, %rd41;
	shl.b64 	%rd50, %rd50, 2;
	add.s64 	%rd51, %rd2, %rd49;
	ld.global.u32 	%kw00, [%rd51];
	add.s64 	%rd52, %rd3, %rd50;
	ld.global.u32 	%ks00, [%rd52];
	add.s64 	%rd56, %rd4, %rd49;
	ld.global.u32 	%vw00, [%rd56];
	add.s64 	%rd57, %rd5, %rd50;
	ld.global.u32 	%vs00, [%rd57];
	add.u32 	%r28, %pk0, 8;
	// position p at or past the anchor (depth p - anchor below 8): its ancestor's row.
	sub.u32 	%tm0, %r28, %tbase;
	setp.lt.u32 	%ptm, %tm0, 8;
	shl.b32 	%tm0, %tm0, 2;
	shr.u32 	%tm1, %tch0, %tm0;
	and.b32 	%tm1, %tm1, 7;
	add.u32 	%tm1, %tm1, %tbase;
	selp.b32 	%tm1, %tm1, %r28, %ptm;
	rem.u32 	%r27, %tm1, %r3;
	cvt.u64.u32 	%rd47, %r27;
	add.s64 	%rd48, %rd40, %rd47;
	shl.b64 	%rd49, %rd48, 4;
	add.s64 	%rd49, %rd49, %rd42;
	shl.b64 	%rd49, %rd49, 2;
	shl.b64 	%rd50, %rd48, 1;
	add.s64 	%rd50, %rd50, %rd41;
	shl.b64 	%rd50, %rd50, 2;
	add.s64 	%rd51, %rd2, %rd49;
	ld.global.u32 	%kw01, [%rd51];
	add.s64 	%rd52, %rd3, %rd50;
	ld.global.u32 	%ks01, [%rd52];
	add.s64 	%rd56, %rd4, %rd49;
	ld.global.u32 	%vw01, [%rd56];
	add.s64 	%rd57, %rd5, %rd50;
	ld.global.u32 	%vs01, [%rd57];
	// row 0, head g group + 0: its q (pre-scaled), elements 4 lane .. 4 lane + 3, and rel row.
	setp.lt.u32 	%ph00, 0, %r2;
	and.pred 	%ph00, %ph00, %pv0;
	mad.lo.u32 	%r25, %r_g, %r2, 0;
	shl.b32 	%r26, %r25, 5;
	add.u32 	%r26, %r26, %r_lane;
	mul.wide.u32 	%rd44, %r26, 16;
	add.s64 	%rd45, %rq0, %rd44;
	mov.f32 	%q00_0, 0f00000000;
	mov.f32 	%q00_1, 0f00000000;
	mov.f32 	%q00_2, 0f00000000;
	mov.f32 	%q00_3, 0f00000000;
	@%ph00 ld.global.v4.f32 	{%q00_0, %q00_1, %q00_2, %q00_3}, [%rd45];
	mul.f32 	%q00_0, %q00_0, %f1;
	mul.f32 	%q00_1, %q00_1, %f1;
	mul.f32 	%q00_2, %q00_2, %f1;
	mul.f32 	%q00_3, %q00_3, %f1;
	mul.wide.u32 	%rd46, %r25, %r4;
	shl.b64 	%rd46, %rd46, 2;
	add.s64 	%rb00, %rr0, %rd46;
	mov.f32 	%m00, 0fFF800000;
	mov.f32 	%l00, 0f00000000;
	mov.f32 	%a00_0, 0f00000000;
	mov.f32 	%a00_1, 0f00000000;
	mov.f32 	%a00_2, 0f00000000;
	mov.f32 	%a00_3, 0f00000000;
	// row 0, head g group + 1: its q (pre-scaled), elements 4 lane .. 4 lane + 3, and rel row.
	setp.lt.u32 	%ph01, 1, %r2;
	and.pred 	%ph01, %ph01, %pv0;
	mad.lo.u32 	%r25, %r_g, %r2, 1;
	shl.b32 	%r26, %r25, 5;
	add.u32 	%r26, %r26, %r_lane;
	mul.wide.u32 	%rd44, %r26, 16;
	add.s64 	%rd45, %rq0, %rd44;
	mov.f32 	%q01_0, 0f00000000;
	mov.f32 	%q01_1, 0f00000000;
	mov.f32 	%q01_2, 0f00000000;
	mov.f32 	%q01_3, 0f00000000;
	@%ph01 ld.global.v4.f32 	{%q01_0, %q01_1, %q01_2, %q01_3}, [%rd45];
	mul.f32 	%q01_0, %q01_0, %f1;
	mul.f32 	%q01_1, %q01_1, %f1;
	mul.f32 	%q01_2, %q01_2, %f1;
	mul.f32 	%q01_3, %q01_3, %f1;
	mul.wide.u32 	%rd46, %r25, %r4;
	shl.b64 	%rd46, %rd46, 2;
	add.s64 	%rb01, %rr0, %rd46;
	mov.f32 	%m01, 0fFF800000;
	mov.f32 	%l01, 0f00000000;
	mov.f32 	%a01_0, 0f00000000;
	mov.f32 	%a01_1, 0f00000000;
	mov.f32 	%a01_2, 0f00000000;
	mov.f32 	%a01_3, 0f00000000;
	// row 0, head g group + 2: its q (pre-scaled), elements 4 lane .. 4 lane + 3, and rel row.
	setp.lt.u32 	%ph02, 2, %r2;
	and.pred 	%ph02, %ph02, %pv0;
	mad.lo.u32 	%r25, %r_g, %r2, 2;
	shl.b32 	%r26, %r25, 5;
	add.u32 	%r26, %r26, %r_lane;
	mul.wide.u32 	%rd44, %r26, 16;
	add.s64 	%rd45, %rq0, %rd44;
	mov.f32 	%q02_0, 0f00000000;
	mov.f32 	%q02_1, 0f00000000;
	mov.f32 	%q02_2, 0f00000000;
	mov.f32 	%q02_3, 0f00000000;
	@%ph02 ld.global.v4.f32 	{%q02_0, %q02_1, %q02_2, %q02_3}, [%rd45];
	mul.f32 	%q02_0, %q02_0, %f1;
	mul.f32 	%q02_1, %q02_1, %f1;
	mul.f32 	%q02_2, %q02_2, %f1;
	mul.f32 	%q02_3, %q02_3, %f1;
	mul.wide.u32 	%rd46, %r25, %r4;
	shl.b64 	%rd46, %rd46, 2;
	add.s64 	%rb02, %rr0, %rd46;
	mov.f32 	%m02, 0fFF800000;
	mov.f32 	%l02, 0f00000000;
	mov.f32 	%a02_0, 0f00000000;
	mov.f32 	%a02_1, 0f00000000;
	mov.f32 	%a02_2, 0f00000000;
	mov.f32 	%a02_3, 0f00000000;
	// row 0, head g group + 3: its q (pre-scaled), elements 4 lane .. 4 lane + 3, and rel row.
	setp.lt.u32 	%ph03, 3, %r2;
	and.pred 	%ph03, %ph03, %pv0;
	mad.lo.u32 	%r25, %r_g, %r2, 3;
	shl.b32 	%r26, %r25, 5;
	add.u32 	%r26, %r26, %r_lane;
	mul.wide.u32 	%rd44, %r26, 16;
	add.s64 	%rd45, %rq0, %rd44;
	mov.f32 	%q03_0, 0f00000000;
	mov.f32 	%q03_1, 0f00000000;
	mov.f32 	%q03_2, 0f00000000;
	mov.f32 	%q03_3, 0f00000000;
	@%ph03 ld.global.v4.f32 	{%q03_0, %q03_1, %q03_2, %q03_3}, [%rd45];
	mul.f32 	%q03_0, %q03_0, %f1;
	mul.f32 	%q03_1, %q03_1, %f1;
	mul.f32 	%q03_2, %q03_2, %f1;
	mul.f32 	%q03_3, %q03_3, %f1;
	mul.wide.u32 	%rd46, %r25, %r4;
	shl.b64 	%rd46, %rd46, 2;
	add.s64 	%rb03, %rr0, %rd46;
	mov.f32 	%m03, 0fFF800000;
	mov.f32 	%l03, 0f00000000;
	mov.f32 	%a03_0, 0f00000000;
	mov.f32 	%a03_1, 0f00000000;
	mov.f32 	%a03_2, 0f00000000;
	mov.f32 	%a03_3, 0f00000000;
V4_LOOP:
	setp.lt.u32 	%p_any, %pk0, %hi0;
	@!%p_any bra 	V4_DONE;
	// row 0, position pk + 0: the next step's words, then its K and V dequantized.
	add.u32 	%r28, %pk0, 0;
	setp.lt.u32 	%pa00, %r28, %hi0;
	// distance seq_len - 1 - p (its bias zero past the table).
	sub.u32 	%dist00, %len0, 1;
	sub.u32 	%dist00, %dist00, %r28;
	setp.lt.u32 	%pb00, %dist00, %r4;
	mul.wide.u32 	%rdist00, %dist00, 4;
	add.u32 	%r28, %r28, 16;
	// position p at or past the anchor (depth p - anchor below 8): its ancestor's row.
	sub.u32 	%tm0, %r28, %tbase;
	setp.lt.u32 	%ptm, %tm0, 8;
	shl.b32 	%tm0, %tm0, 2;
	shr.u32 	%tm1, %tch0, %tm0;
	and.b32 	%tm1, %tm1, 7;
	add.u32 	%tm1, %tm1, %tbase;
	selp.b32 	%tm1, %tm1, %r28, %ptm;
	rem.u32 	%r27, %tm1, %r3;
	cvt.u64.u32 	%rd47, %r27;
	add.s64 	%rd48, %rd40, %rd47;
	shl.b64 	%rd49, %rd48, 4;
	add.s64 	%rd49, %rd49, %rd42;
	shl.b64 	%rd49, %rd49, 2;
	shl.b64 	%rd50, %rd48, 1;
	add.s64 	%rd50, %rd50, %rd41;
	shl.b64 	%rd50, %rd50, 2;
	add.s64 	%rd51, %rd2, %rd49;
	ld.global.u32 	%kwn00, [%rd51];
	add.s64 	%rd52, %rd3, %rd50;
	ld.global.u32 	%ksn00, [%rd52];
	add.s64 	%rd56, %rd4, %rd49;
	ld.global.u32 	%vwn00, [%rd56];
	add.s64 	%rd57, %rd5, %rd50;
	ld.global.u32 	%vsn00, [%rd57];
	and.b32 	%r30, %ks00, -65536;
	mov.b32 	%kbi00, %r30;
	shl.b32 	%r29, %ks00, 16;
	mov.b32 	%ksc00, %r29;
	and.b32 	%r30, %vs00, -65536;
	mov.b32 	%vbi00, %r30;
	shl.b32 	%r29, %vs00, 16;
	mov.b32 	%vsc00, %r29;
	bfe.u32 	%r31, %kw00, %r18, 4;
	cvt.rn.f32.u32 	%kd00_0, %r31;
	fma.rn.f32 	%kd00_0, %ksc00, %kd00_0, %kbi00;
	bfe.u32 	%r36, %vw00, %r18, 4;
	cvt.rn.f32.u32 	%vd00_0, %r36;
	fma.rn.f32 	%vd00_0, %vsc00, %vd00_0, %vbi00;
	bfe.u32 	%r31, %kw00, %r19, 4;
	cvt.rn.f32.u32 	%kd00_1, %r31;
	fma.rn.f32 	%kd00_1, %ksc00, %kd00_1, %kbi00;
	bfe.u32 	%r36, %vw00, %r19, 4;
	cvt.rn.f32.u32 	%vd00_1, %r36;
	fma.rn.f32 	%vd00_1, %vsc00, %vd00_1, %vbi00;
	bfe.u32 	%r31, %kw00, %r20, 4;
	cvt.rn.f32.u32 	%kd00_2, %r31;
	fma.rn.f32 	%kd00_2, %ksc00, %kd00_2, %kbi00;
	bfe.u32 	%r36, %vw00, %r20, 4;
	cvt.rn.f32.u32 	%vd00_2, %r36;
	fma.rn.f32 	%vd00_2, %vsc00, %vd00_2, %vbi00;
	bfe.u32 	%r31, %kw00, %r21, 4;
	cvt.rn.f32.u32 	%kd00_3, %r31;
	fma.rn.f32 	%kd00_3, %ksc00, %kd00_3, %kbi00;
	bfe.u32 	%r36, %vw00, %r21, 4;
	cvt.rn.f32.u32 	%vd00_3, %r36;
	fma.rn.f32 	%vd00_3, %vsc00, %vd00_3, %vbi00;
	// row 0, position pk + 8: the next step's words, then its K and V dequantized.
	add.u32 	%r28, %pk0, 8;
	setp.lt.u32 	%pa01, %r28, %hi0;
	// distance seq_len - 1 - p (its bias zero past the table).
	sub.u32 	%dist01, %len0, 1;
	sub.u32 	%dist01, %dist01, %r28;
	setp.lt.u32 	%pb01, %dist01, %r4;
	mul.wide.u32 	%rdist01, %dist01, 4;
	add.u32 	%r28, %r28, 16;
	// position p at or past the anchor (depth p - anchor below 8): its ancestor's row.
	sub.u32 	%tm0, %r28, %tbase;
	setp.lt.u32 	%ptm, %tm0, 8;
	shl.b32 	%tm0, %tm0, 2;
	shr.u32 	%tm1, %tch0, %tm0;
	and.b32 	%tm1, %tm1, 7;
	add.u32 	%tm1, %tm1, %tbase;
	selp.b32 	%tm1, %tm1, %r28, %ptm;
	rem.u32 	%r27, %tm1, %r3;
	cvt.u64.u32 	%rd47, %r27;
	add.s64 	%rd48, %rd40, %rd47;
	shl.b64 	%rd49, %rd48, 4;
	add.s64 	%rd49, %rd49, %rd42;
	shl.b64 	%rd49, %rd49, 2;
	shl.b64 	%rd50, %rd48, 1;
	add.s64 	%rd50, %rd50, %rd41;
	shl.b64 	%rd50, %rd50, 2;
	add.s64 	%rd51, %rd2, %rd49;
	ld.global.u32 	%kwn01, [%rd51];
	add.s64 	%rd52, %rd3, %rd50;
	ld.global.u32 	%ksn01, [%rd52];
	add.s64 	%rd56, %rd4, %rd49;
	ld.global.u32 	%vwn01, [%rd56];
	add.s64 	%rd57, %rd5, %rd50;
	ld.global.u32 	%vsn01, [%rd57];
	and.b32 	%r30, %ks01, -65536;
	mov.b32 	%kbi01, %r30;
	shl.b32 	%r29, %ks01, 16;
	mov.b32 	%ksc01, %r29;
	and.b32 	%r30, %vs01, -65536;
	mov.b32 	%vbi01, %r30;
	shl.b32 	%r29, %vs01, 16;
	mov.b32 	%vsc01, %r29;
	bfe.u32 	%r31, %kw01, %r18, 4;
	cvt.rn.f32.u32 	%kd01_0, %r31;
	fma.rn.f32 	%kd01_0, %ksc01, %kd01_0, %kbi01;
	bfe.u32 	%r36, %vw01, %r18, 4;
	cvt.rn.f32.u32 	%vd01_0, %r36;
	fma.rn.f32 	%vd01_0, %vsc01, %vd01_0, %vbi01;
	bfe.u32 	%r31, %kw01, %r19, 4;
	cvt.rn.f32.u32 	%kd01_1, %r31;
	fma.rn.f32 	%kd01_1, %ksc01, %kd01_1, %kbi01;
	bfe.u32 	%r36, %vw01, %r19, 4;
	cvt.rn.f32.u32 	%vd01_1, %r36;
	fma.rn.f32 	%vd01_1, %vsc01, %vd01_1, %vbi01;
	bfe.u32 	%r31, %kw01, %r20, 4;
	cvt.rn.f32.u32 	%kd01_2, %r31;
	fma.rn.f32 	%kd01_2, %ksc01, %kd01_2, %kbi01;
	bfe.u32 	%r36, %vw01, %r20, 4;
	cvt.rn.f32.u32 	%vd01_2, %r36;
	fma.rn.f32 	%vd01_2, %vsc01, %vd01_2, %vbi01;
	bfe.u32 	%r31, %kw01, %r21, 4;
	cvt.rn.f32.u32 	%kd01_3, %r31;
	fma.rn.f32 	%kd01_3, %ksc01, %kd01_3, %kbi01;
	bfe.u32 	%r36, %vw01, %r21, 4;
	cvt.rn.f32.u32 	%vd01_3, %r36;
	fma.rn.f32 	%vd01_3, %vsc01, %vd01_3, %vbi01;
	and.pred 	%pu000, %ph00, %pa00;
	and.pred 	%pc000, %pu000, %pb00;
	mul.f32 	%s000, %q00_0, %kd00_0;
	fma.rn.f32 	%s000, %q00_1, %kd00_1, %s000;
	fma.rn.f32 	%s000, %q00_2, %kd00_2, %s000;
	fma.rn.f32 	%s000, %q00_3, %kd00_3, %s000;
	mov.f32 	%c000, 0f00000000;
	add.s64 	%rbb000, %rb00, %rdist00;
	@%pc000 ld.global.f32 	%c000, [%rbb000];
	and.pred 	%pu001, %ph01, %pa00;
	and.pred 	%pc001, %pu001, %pb00;
	mul.f32 	%s001, %q01_0, %kd00_0;
	fma.rn.f32 	%s001, %q01_1, %kd00_1, %s001;
	fma.rn.f32 	%s001, %q01_2, %kd00_2, %s001;
	fma.rn.f32 	%s001, %q01_3, %kd00_3, %s001;
	mov.f32 	%c001, 0f00000000;
	add.s64 	%rbb001, %rb01, %rdist00;
	@%pc001 ld.global.f32 	%c001, [%rbb001];
	and.pred 	%pu002, %ph02, %pa00;
	and.pred 	%pc002, %pu002, %pb00;
	mul.f32 	%s002, %q02_0, %kd00_0;
	fma.rn.f32 	%s002, %q02_1, %kd00_1, %s002;
	fma.rn.f32 	%s002, %q02_2, %kd00_2, %s002;
	fma.rn.f32 	%s002, %q02_3, %kd00_3, %s002;
	mov.f32 	%c002, 0f00000000;
	add.s64 	%rbb002, %rb02, %rdist00;
	@%pc002 ld.global.f32 	%c002, [%rbb002];
	and.pred 	%pu003, %ph03, %pa00;
	and.pred 	%pc003, %pu003, %pb00;
	mul.f32 	%s003, %q03_0, %kd00_0;
	fma.rn.f32 	%s003, %q03_1, %kd00_1, %s003;
	fma.rn.f32 	%s003, %q03_2, %kd00_2, %s003;
	fma.rn.f32 	%s003, %q03_3, %kd00_3, %s003;
	mov.f32 	%c003, 0f00000000;
	add.s64 	%rbb003, %rb03, %rdist00;
	@%pc003 ld.global.f32 	%c003, [%rbb003];
	and.pred 	%pu010, %ph00, %pa01;
	and.pred 	%pc010, %pu010, %pb01;
	mul.f32 	%s010, %q00_0, %kd01_0;
	fma.rn.f32 	%s010, %q00_1, %kd01_1, %s010;
	fma.rn.f32 	%s010, %q00_2, %kd01_2, %s010;
	fma.rn.f32 	%s010, %q00_3, %kd01_3, %s010;
	mov.f32 	%c010, 0f00000000;
	add.s64 	%rbb010, %rb00, %rdist01;
	@%pc010 ld.global.f32 	%c010, [%rbb010];
	and.pred 	%pu011, %ph01, %pa01;
	and.pred 	%pc011, %pu011, %pb01;
	mul.f32 	%s011, %q01_0, %kd01_0;
	fma.rn.f32 	%s011, %q01_1, %kd01_1, %s011;
	fma.rn.f32 	%s011, %q01_2, %kd01_2, %s011;
	fma.rn.f32 	%s011, %q01_3, %kd01_3, %s011;
	mov.f32 	%c011, 0f00000000;
	add.s64 	%rbb011, %rb01, %rdist01;
	@%pc011 ld.global.f32 	%c011, [%rbb011];
	and.pred 	%pu012, %ph02, %pa01;
	and.pred 	%pc012, %pu012, %pb01;
	mul.f32 	%s012, %q02_0, %kd01_0;
	fma.rn.f32 	%s012, %q02_1, %kd01_1, %s012;
	fma.rn.f32 	%s012, %q02_2, %kd01_2, %s012;
	fma.rn.f32 	%s012, %q02_3, %kd01_3, %s012;
	mov.f32 	%c012, 0f00000000;
	add.s64 	%rbb012, %rb02, %rdist01;
	@%pc012 ld.global.f32 	%c012, [%rbb012];
	and.pred 	%pu013, %ph03, %pa01;
	and.pred 	%pc013, %pu013, %pb01;
	mul.f32 	%s013, %q03_0, %kd01_0;
	fma.rn.f32 	%s013, %q03_1, %kd01_1, %s013;
	fma.rn.f32 	%s013, %q03_2, %kd01_2, %s013;
	fma.rn.f32 	%s013, %q03_3, %kd01_3, %s013;
	mov.f32 	%c013, 0f00000000;
	add.s64 	%rbb013, %rb03, %rdist01;
	@%pc013 ld.global.f32 	%c013, [%rbb013];
	shfl.sync.bfly.b32 	%x000, %s000, 16, 31, -1;
	shfl.sync.bfly.b32 	%x001, %s001, 16, 31, -1;
	shfl.sync.bfly.b32 	%x002, %s002, 16, 31, -1;
	shfl.sync.bfly.b32 	%x003, %s003, 16, 31, -1;
	shfl.sync.bfly.b32 	%x010, %s010, 16, 31, -1;
	shfl.sync.bfly.b32 	%x011, %s011, 16, 31, -1;
	shfl.sync.bfly.b32 	%x012, %s012, 16, 31, -1;
	shfl.sync.bfly.b32 	%x013, %s013, 16, 31, -1;
	add.f32 	%s000, %s000, %x000;
	add.f32 	%s001, %s001, %x001;
	add.f32 	%s002, %s002, %x002;
	add.f32 	%s003, %s003, %x003;
	add.f32 	%s010, %s010, %x010;
	add.f32 	%s011, %s011, %x011;
	add.f32 	%s012, %s012, %x012;
	add.f32 	%s013, %s013, %x013;
	shfl.sync.bfly.b32 	%x000, %s000, 8, 31, -1;
	shfl.sync.bfly.b32 	%x001, %s001, 8, 31, -1;
	shfl.sync.bfly.b32 	%x002, %s002, 8, 31, -1;
	shfl.sync.bfly.b32 	%x003, %s003, 8, 31, -1;
	shfl.sync.bfly.b32 	%x010, %s010, 8, 31, -1;
	shfl.sync.bfly.b32 	%x011, %s011, 8, 31, -1;
	shfl.sync.bfly.b32 	%x012, %s012, 8, 31, -1;
	shfl.sync.bfly.b32 	%x013, %s013, 8, 31, -1;
	add.f32 	%s000, %s000, %x000;
	add.f32 	%s001, %s001, %x001;
	add.f32 	%s002, %s002, %x002;
	add.f32 	%s003, %s003, %x003;
	add.f32 	%s010, %s010, %x010;
	add.f32 	%s011, %s011, %x011;
	add.f32 	%s012, %s012, %x012;
	add.f32 	%s013, %s013, %x013;
	shfl.sync.bfly.b32 	%x000, %s000, 4, 31, -1;
	shfl.sync.bfly.b32 	%x001, %s001, 4, 31, -1;
	shfl.sync.bfly.b32 	%x002, %s002, 4, 31, -1;
	shfl.sync.bfly.b32 	%x003, %s003, 4, 31, -1;
	shfl.sync.bfly.b32 	%x010, %s010, 4, 31, -1;
	shfl.sync.bfly.b32 	%x011, %s011, 4, 31, -1;
	shfl.sync.bfly.b32 	%x012, %s012, 4, 31, -1;
	shfl.sync.bfly.b32 	%x013, %s013, 4, 31, -1;
	add.f32 	%s000, %s000, %x000;
	add.f32 	%s001, %s001, %x001;
	add.f32 	%s002, %s002, %x002;
	add.f32 	%s003, %s003, %x003;
	add.f32 	%s010, %s010, %x010;
	add.f32 	%s011, %s011, %x011;
	add.f32 	%s012, %s012, %x012;
	add.f32 	%s013, %s013, %x013;
	shfl.sync.bfly.b32 	%x000, %s000, 2, 31, -1;
	shfl.sync.bfly.b32 	%x001, %s001, 2, 31, -1;
	shfl.sync.bfly.b32 	%x002, %s002, 2, 31, -1;
	shfl.sync.bfly.b32 	%x003, %s003, 2, 31, -1;
	shfl.sync.bfly.b32 	%x010, %s010, 2, 31, -1;
	shfl.sync.bfly.b32 	%x011, %s011, 2, 31, -1;
	shfl.sync.bfly.b32 	%x012, %s012, 2, 31, -1;
	shfl.sync.bfly.b32 	%x013, %s013, 2, 31, -1;
	add.f32 	%s000, %s000, %x000;
	add.f32 	%s001, %s001, %x001;
	add.f32 	%s002, %s002, %x002;
	add.f32 	%s003, %s003, %x003;
	add.f32 	%s010, %s010, %x010;
	add.f32 	%s011, %s011, %x011;
	add.f32 	%s012, %s012, %x012;
	add.f32 	%s013, %s013, %x013;
	shfl.sync.bfly.b32 	%x000, %s000, 1, 31, -1;
	shfl.sync.bfly.b32 	%x001, %s001, 1, 31, -1;
	shfl.sync.bfly.b32 	%x002, %s002, 1, 31, -1;
	shfl.sync.bfly.b32 	%x003, %s003, 1, 31, -1;
	shfl.sync.bfly.b32 	%x010, %s010, 1, 31, -1;
	shfl.sync.bfly.b32 	%x011, %s011, 1, 31, -1;
	shfl.sync.bfly.b32 	%x012, %s012, 1, 31, -1;
	shfl.sync.bfly.b32 	%x013, %s013, 1, 31, -1;
	add.f32 	%s000, %s000, %x000;
	add.f32 	%s001, %s001, %x001;
	add.f32 	%s002, %s002, %x002;
	add.f32 	%s003, %s003, %x003;
	add.f32 	%s010, %s010, %x010;
	add.f32 	%s011, %s011, %x011;
	add.f32 	%s012, %s012, %x012;
	add.f32 	%s013, %s013, %x013;
	add.f32 	%s000, %s000, %c000;
	max.f32 	%mx000, %m00, %s000;
	sub.f32 	%pr000, %m00, %mx000;
	mul.f32 	%pr000, %pr000, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr000, %pr000;
	sub.f32 	%pp000, %s000, %mx000;
	mul.f32 	%pp000, %pp000, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp000, %pp000;
	@%pu000 mov.f32 	%m00, %mx000;
	@%pu000 fma.rn.f32 	%l00, %l00, %pr000, %pp000;
	mul.f32 	%w000, %vd00_0, %pp000;
	@%pu000 fma.rn.f32 	%a00_0, %a00_0, %pr000, %w000;
	mul.f32 	%w000, %vd00_1, %pp000;
	@%pu000 fma.rn.f32 	%a00_1, %a00_1, %pr000, %w000;
	mul.f32 	%w000, %vd00_2, %pp000;
	@%pu000 fma.rn.f32 	%a00_2, %a00_2, %pr000, %w000;
	mul.f32 	%w000, %vd00_3, %pp000;
	@%pu000 fma.rn.f32 	%a00_3, %a00_3, %pr000, %w000;
	add.f32 	%s001, %s001, %c001;
	max.f32 	%mx001, %m01, %s001;
	sub.f32 	%pr001, %m01, %mx001;
	mul.f32 	%pr001, %pr001, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr001, %pr001;
	sub.f32 	%pp001, %s001, %mx001;
	mul.f32 	%pp001, %pp001, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp001, %pp001;
	@%pu001 mov.f32 	%m01, %mx001;
	@%pu001 fma.rn.f32 	%l01, %l01, %pr001, %pp001;
	mul.f32 	%w001, %vd00_0, %pp001;
	@%pu001 fma.rn.f32 	%a01_0, %a01_0, %pr001, %w001;
	mul.f32 	%w001, %vd00_1, %pp001;
	@%pu001 fma.rn.f32 	%a01_1, %a01_1, %pr001, %w001;
	mul.f32 	%w001, %vd00_2, %pp001;
	@%pu001 fma.rn.f32 	%a01_2, %a01_2, %pr001, %w001;
	mul.f32 	%w001, %vd00_3, %pp001;
	@%pu001 fma.rn.f32 	%a01_3, %a01_3, %pr001, %w001;
	add.f32 	%s002, %s002, %c002;
	max.f32 	%mx002, %m02, %s002;
	sub.f32 	%pr002, %m02, %mx002;
	mul.f32 	%pr002, %pr002, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr002, %pr002;
	sub.f32 	%pp002, %s002, %mx002;
	mul.f32 	%pp002, %pp002, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp002, %pp002;
	@%pu002 mov.f32 	%m02, %mx002;
	@%pu002 fma.rn.f32 	%l02, %l02, %pr002, %pp002;
	mul.f32 	%w002, %vd00_0, %pp002;
	@%pu002 fma.rn.f32 	%a02_0, %a02_0, %pr002, %w002;
	mul.f32 	%w002, %vd00_1, %pp002;
	@%pu002 fma.rn.f32 	%a02_1, %a02_1, %pr002, %w002;
	mul.f32 	%w002, %vd00_2, %pp002;
	@%pu002 fma.rn.f32 	%a02_2, %a02_2, %pr002, %w002;
	mul.f32 	%w002, %vd00_3, %pp002;
	@%pu002 fma.rn.f32 	%a02_3, %a02_3, %pr002, %w002;
	add.f32 	%s003, %s003, %c003;
	max.f32 	%mx003, %m03, %s003;
	sub.f32 	%pr003, %m03, %mx003;
	mul.f32 	%pr003, %pr003, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr003, %pr003;
	sub.f32 	%pp003, %s003, %mx003;
	mul.f32 	%pp003, %pp003, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp003, %pp003;
	@%pu003 mov.f32 	%m03, %mx003;
	@%pu003 fma.rn.f32 	%l03, %l03, %pr003, %pp003;
	mul.f32 	%w003, %vd00_0, %pp003;
	@%pu003 fma.rn.f32 	%a03_0, %a03_0, %pr003, %w003;
	mul.f32 	%w003, %vd00_1, %pp003;
	@%pu003 fma.rn.f32 	%a03_1, %a03_1, %pr003, %w003;
	mul.f32 	%w003, %vd00_2, %pp003;
	@%pu003 fma.rn.f32 	%a03_2, %a03_2, %pr003, %w003;
	mul.f32 	%w003, %vd00_3, %pp003;
	@%pu003 fma.rn.f32 	%a03_3, %a03_3, %pr003, %w003;
	add.f32 	%s010, %s010, %c010;
	max.f32 	%mx010, %m00, %s010;
	sub.f32 	%pr010, %m00, %mx010;
	mul.f32 	%pr010, %pr010, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr010, %pr010;
	sub.f32 	%pp010, %s010, %mx010;
	mul.f32 	%pp010, %pp010, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp010, %pp010;
	@%pu010 mov.f32 	%m00, %mx010;
	@%pu010 fma.rn.f32 	%l00, %l00, %pr010, %pp010;
	mul.f32 	%w010, %vd01_0, %pp010;
	@%pu010 fma.rn.f32 	%a00_0, %a00_0, %pr010, %w010;
	mul.f32 	%w010, %vd01_1, %pp010;
	@%pu010 fma.rn.f32 	%a00_1, %a00_1, %pr010, %w010;
	mul.f32 	%w010, %vd01_2, %pp010;
	@%pu010 fma.rn.f32 	%a00_2, %a00_2, %pr010, %w010;
	mul.f32 	%w010, %vd01_3, %pp010;
	@%pu010 fma.rn.f32 	%a00_3, %a00_3, %pr010, %w010;
	add.f32 	%s011, %s011, %c011;
	max.f32 	%mx011, %m01, %s011;
	sub.f32 	%pr011, %m01, %mx011;
	mul.f32 	%pr011, %pr011, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr011, %pr011;
	sub.f32 	%pp011, %s011, %mx011;
	mul.f32 	%pp011, %pp011, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp011, %pp011;
	@%pu011 mov.f32 	%m01, %mx011;
	@%pu011 fma.rn.f32 	%l01, %l01, %pr011, %pp011;
	mul.f32 	%w011, %vd01_0, %pp011;
	@%pu011 fma.rn.f32 	%a01_0, %a01_0, %pr011, %w011;
	mul.f32 	%w011, %vd01_1, %pp011;
	@%pu011 fma.rn.f32 	%a01_1, %a01_1, %pr011, %w011;
	mul.f32 	%w011, %vd01_2, %pp011;
	@%pu011 fma.rn.f32 	%a01_2, %a01_2, %pr011, %w011;
	mul.f32 	%w011, %vd01_3, %pp011;
	@%pu011 fma.rn.f32 	%a01_3, %a01_3, %pr011, %w011;
	add.f32 	%s012, %s012, %c012;
	max.f32 	%mx012, %m02, %s012;
	sub.f32 	%pr012, %m02, %mx012;
	mul.f32 	%pr012, %pr012, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr012, %pr012;
	sub.f32 	%pp012, %s012, %mx012;
	mul.f32 	%pp012, %pp012, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp012, %pp012;
	@%pu012 mov.f32 	%m02, %mx012;
	@%pu012 fma.rn.f32 	%l02, %l02, %pr012, %pp012;
	mul.f32 	%w012, %vd01_0, %pp012;
	@%pu012 fma.rn.f32 	%a02_0, %a02_0, %pr012, %w012;
	mul.f32 	%w012, %vd01_1, %pp012;
	@%pu012 fma.rn.f32 	%a02_1, %a02_1, %pr012, %w012;
	mul.f32 	%w012, %vd01_2, %pp012;
	@%pu012 fma.rn.f32 	%a02_2, %a02_2, %pr012, %w012;
	mul.f32 	%w012, %vd01_3, %pp012;
	@%pu012 fma.rn.f32 	%a02_3, %a02_3, %pr012, %w012;
	add.f32 	%s013, %s013, %c013;
	max.f32 	%mx013, %m03, %s013;
	sub.f32 	%pr013, %m03, %mx013;
	mul.f32 	%pr013, %pr013, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pr013, %pr013;
	sub.f32 	%pp013, %s013, %mx013;
	mul.f32 	%pp013, %pp013, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%pp013, %pp013;
	@%pu013 mov.f32 	%m03, %mx013;
	@%pu013 fma.rn.f32 	%l03, %l03, %pr013, %pp013;
	mul.f32 	%w013, %vd01_0, %pp013;
	@%pu013 fma.rn.f32 	%a03_0, %a03_0, %pr013, %w013;
	mul.f32 	%w013, %vd01_1, %pp013;
	@%pu013 fma.rn.f32 	%a03_1, %a03_1, %pr013, %w013;
	mul.f32 	%w013, %vd01_2, %pp013;
	@%pu013 fma.rn.f32 	%a03_2, %a03_2, %pr013, %w013;
	mul.f32 	%w013, %vd01_3, %pp013;
	@%pu013 fma.rn.f32 	%a03_3, %a03_3, %pr013, %w013;
	add.u32 	%pk0, %pk0, 16;
	mov.b32 	%kw00, %kwn00;
	mov.b32 	%vw00, %vwn00;
	mov.b32 	%ks00, %ksn00;
	mov.b32 	%vs00, %vsn00;
	mov.b32 	%kw01, %kwn01;
	mov.b32 	%vw01, %vwn01;
	mov.b32 	%ks01, %ksn01;
	mov.b32 	%vs01, %vsn01;
	bra 	V4_LOOP;
V4_DONE:
	// each warp's (m, l) and 128 partial sums of every piece to shared memory.
	mov.u32 	%r37, v4_acc;
	mov.u32 	%r38, v4_m;
	mov.u32 	%r39, v4_l;
	shl.b32 	%r40, %r_tid, 4;
	add.u32 	%r40, %r37, %r40;
	shl.b32 	%r41, %r_warp, 2;
	setp.ne.u32 	%p6, %r_lane, 0;
	st.shared.v4.f32 	[%r40+0], {%a00_0, %a00_1, %a00_2, %a00_3};
	add.u32 	%r42, %r38, %r41;
	@!%p6 st.shared.f32 	[%r42+0], %m00;
	add.u32 	%r43, %r39, %r41;
	@!%p6 st.shared.f32 	[%r43+0], %l00;
	st.shared.v4.f32 	[%r40+4096], {%a01_0, %a01_1, %a01_2, %a01_3};
	add.u32 	%r42, %r38, %r41;
	@!%p6 st.shared.f32 	[%r42+32], %m01;
	add.u32 	%r43, %r39, %r41;
	@!%p6 st.shared.f32 	[%r43+32], %l01;
	st.shared.v4.f32 	[%r40+8192], {%a02_0, %a02_1, %a02_2, %a02_3};
	add.u32 	%r42, %r38, %r41;
	@!%p6 st.shared.f32 	[%r42+64], %m02;
	add.u32 	%r43, %r39, %r41;
	@!%p6 st.shared.f32 	[%r43+64], %l02;
	st.shared.v4.f32 	[%r40+12288], {%a03_0, %a03_1, %a03_2, %a03_3};
	add.u32 	%r42, %r38, %r41;
	@!%p6 st.shared.f32 	[%r42+96], %m03;
	add.u32 	%r43, %r39, %r41;
	@!%p6 st.shared.f32 	[%r43+96], %l03;
	bar.sync 	0;
	// the pieces merged in warp order: threads 128 k .. take piece k, k + 2, ..
	and.b32 	%r44, %r_tid, 127;
	shr.u32 	%r45, %r_tid, 7;
	setp.ne.u32 	%p7, %r45, 0;
	@%p7 bra 	V4_P0;
	@!%ph00 bra 	V4_P0;
	mov.f32 	%f50, 0fFF800000;
	ld.shared.f32 	%f51, [%r38+0];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+4];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+8];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+12];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+16];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+20];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+24];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+28];
	max.f32 	%f50, %f50, %f51;
	setp.eq.f32 	%p8, %f50, 0fFF800000;
	selp.f32 	%f52, 0f00000000, %f50, %p8;
	mov.f32 	%f53, 0f00000000;
	mov.f32 	%f54, 0f00000000;
	shl.b32 	%r46, %r44, 2;
	add.u32 	%r46, %r37, %r46;
	ld.shared.f32 	%f55, [%r38+0];
	ld.shared.f32 	%f56, [%r39+0];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+0];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+4];
	ld.shared.f32 	%f56, [%r39+4];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+512];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+8];
	ld.shared.f32 	%f56, [%r39+8];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+1024];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+12];
	ld.shared.f32 	%f56, [%r39+12];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+1536];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+16];
	ld.shared.f32 	%f56, [%r39+16];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+2048];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+20];
	ld.shared.f32 	%f56, [%r39+20];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+2560];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+24];
	ld.shared.f32 	%f56, [%r39+24];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+3072];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+28];
	ld.shared.f32 	%f56, [%r39+28];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+3584];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	// piece (head splits + split): acc at its 128 + t, m and l by thread 0 of the piece.
	mad.lo.u32 	%r47, %r_g, %r2, 0;
	mad.lo.u32 	%r47, %r47, %r6, %r_split;
	shl.b32 	%r48, %r47, 7;
	add.u32 	%r48, %r48, %r44;
	mul.wide.u32 	%rd59, %r48, 4;
	add.s64 	%rd59, %racc0, %rd59;
	st.global.f32 	[%rd59], %f54;
	setp.ne.u32 	%p9, %r44, 0;
	@%p9 bra 	V4_P0;
	mul.wide.u32 	%rd60, %r47, 4;
	add.s64 	%rd61, %rm0, %rd60;
	st.global.f32 	[%rd61], %f50;
	add.s64 	%rd62, %rl0, %rd60;
	st.global.f32 	[%rd62], %f53;
V4_P0:
	setp.ne.u32 	%p7, %r45, 1;
	@%p7 bra 	V4_P1;
	@!%ph01 bra 	V4_P1;
	mov.f32 	%f50, 0fFF800000;
	ld.shared.f32 	%f51, [%r38+32];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+36];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+40];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+44];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+48];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+52];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+56];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+60];
	max.f32 	%f50, %f50, %f51;
	setp.eq.f32 	%p8, %f50, 0fFF800000;
	selp.f32 	%f52, 0f00000000, %f50, %p8;
	mov.f32 	%f53, 0f00000000;
	mov.f32 	%f54, 0f00000000;
	shl.b32 	%r46, %r44, 2;
	add.u32 	%r46, %r37, %r46;
	ld.shared.f32 	%f55, [%r38+32];
	ld.shared.f32 	%f56, [%r39+32];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+4096];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+36];
	ld.shared.f32 	%f56, [%r39+36];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+4608];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+40];
	ld.shared.f32 	%f56, [%r39+40];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+5120];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+44];
	ld.shared.f32 	%f56, [%r39+44];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+5632];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+48];
	ld.shared.f32 	%f56, [%r39+48];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+6144];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+52];
	ld.shared.f32 	%f56, [%r39+52];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+6656];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+56];
	ld.shared.f32 	%f56, [%r39+56];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+7168];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+60];
	ld.shared.f32 	%f56, [%r39+60];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+7680];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	// piece (head splits + split): acc at its 128 + t, m and l by thread 0 of the piece.
	mad.lo.u32 	%r47, %r_g, %r2, 1;
	mad.lo.u32 	%r47, %r47, %r6, %r_split;
	shl.b32 	%r48, %r47, 7;
	add.u32 	%r48, %r48, %r44;
	mul.wide.u32 	%rd59, %r48, 4;
	add.s64 	%rd59, %racc0, %rd59;
	st.global.f32 	[%rd59], %f54;
	setp.ne.u32 	%p9, %r44, 0;
	@%p9 bra 	V4_P1;
	mul.wide.u32 	%rd60, %r47, 4;
	add.s64 	%rd61, %rm0, %rd60;
	st.global.f32 	[%rd61], %f50;
	add.s64 	%rd62, %rl0, %rd60;
	st.global.f32 	[%rd62], %f53;
V4_P1:
	setp.ne.u32 	%p7, %r45, 0;
	@%p7 bra 	V4_P2;
	@!%ph02 bra 	V4_P2;
	mov.f32 	%f50, 0fFF800000;
	ld.shared.f32 	%f51, [%r38+64];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+68];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+72];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+76];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+80];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+84];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+88];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+92];
	max.f32 	%f50, %f50, %f51;
	setp.eq.f32 	%p8, %f50, 0fFF800000;
	selp.f32 	%f52, 0f00000000, %f50, %p8;
	mov.f32 	%f53, 0f00000000;
	mov.f32 	%f54, 0f00000000;
	shl.b32 	%r46, %r44, 2;
	add.u32 	%r46, %r37, %r46;
	ld.shared.f32 	%f55, [%r38+64];
	ld.shared.f32 	%f56, [%r39+64];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+8192];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+68];
	ld.shared.f32 	%f56, [%r39+68];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+8704];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+72];
	ld.shared.f32 	%f56, [%r39+72];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+9216];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+76];
	ld.shared.f32 	%f56, [%r39+76];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+9728];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+80];
	ld.shared.f32 	%f56, [%r39+80];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+10240];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+84];
	ld.shared.f32 	%f56, [%r39+84];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+10752];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+88];
	ld.shared.f32 	%f56, [%r39+88];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+11264];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+92];
	ld.shared.f32 	%f56, [%r39+92];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+11776];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	// piece (head splits + split): acc at its 128 + t, m and l by thread 0 of the piece.
	mad.lo.u32 	%r47, %r_g, %r2, 2;
	mad.lo.u32 	%r47, %r47, %r6, %r_split;
	shl.b32 	%r48, %r47, 7;
	add.u32 	%r48, %r48, %r44;
	mul.wide.u32 	%rd59, %r48, 4;
	add.s64 	%rd59, %racc0, %rd59;
	st.global.f32 	[%rd59], %f54;
	setp.ne.u32 	%p9, %r44, 0;
	@%p9 bra 	V4_P2;
	mul.wide.u32 	%rd60, %r47, 4;
	add.s64 	%rd61, %rm0, %rd60;
	st.global.f32 	[%rd61], %f50;
	add.s64 	%rd62, %rl0, %rd60;
	st.global.f32 	[%rd62], %f53;
V4_P2:
	setp.ne.u32 	%p7, %r45, 1;
	@%p7 bra 	V4_P3;
	@!%ph03 bra 	V4_P3;
	mov.f32 	%f50, 0fFF800000;
	ld.shared.f32 	%f51, [%r38+96];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+100];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+104];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+108];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+112];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+116];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+120];
	max.f32 	%f50, %f50, %f51;
	ld.shared.f32 	%f51, [%r38+124];
	max.f32 	%f50, %f50, %f51;
	setp.eq.f32 	%p8, %f50, 0fFF800000;
	selp.f32 	%f52, 0f00000000, %f50, %p8;
	mov.f32 	%f53, 0f00000000;
	mov.f32 	%f54, 0f00000000;
	shl.b32 	%r46, %r44, 2;
	add.u32 	%r46, %r37, %r46;
	ld.shared.f32 	%f55, [%r38+96];
	ld.shared.f32 	%f56, [%r39+96];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+12288];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+100];
	ld.shared.f32 	%f56, [%r39+100];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+12800];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+104];
	ld.shared.f32 	%f56, [%r39+104];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+13312];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+108];
	ld.shared.f32 	%f56, [%r39+108];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+13824];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+112];
	ld.shared.f32 	%f56, [%r39+112];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+14336];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+116];
	ld.shared.f32 	%f56, [%r39+116];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+14848];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+120];
	ld.shared.f32 	%f56, [%r39+120];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+15360];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	ld.shared.f32 	%f55, [%r38+124];
	ld.shared.f32 	%f56, [%r39+124];
	sub.f32 	%f57, %f55, %f52;
	mul.f32 	%f57, %f57, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f57, %f57;
	fma.rn.f32 	%f53, %f56, %f57, %f53;
	ld.shared.f32 	%f58, [%r46+15872];
	fma.rn.f32 	%f54, %f58, %f57, %f54;
	// piece (head splits + split): acc at its 128 + t, m and l by thread 0 of the piece.
	mad.lo.u32 	%r47, %r_g, %r2, 3;
	mad.lo.u32 	%r47, %r47, %r6, %r_split;
	shl.b32 	%r48, %r47, 7;
	add.u32 	%r48, %r48, %r44;
	mul.wide.u32 	%rd59, %r48, 4;
	add.s64 	%rd59, %racc0, %rd59;
	st.global.f32 	[%rd59], %f54;
	setp.ne.u32 	%p9, %r44, 0;
	@%p9 bra 	V4_P3;
	mul.wide.u32 	%rd60, %r47, 4;
	add.s64 	%rd61, %rm0, %rd60;
	st.global.f32 	[%rd61], %f50;
	add.s64 	%rd62, %rl0, %rd60;
	st.global.f32 	[%rd62], %f53;
V4_P3:
V4_END:
	ret;
}

// conv_commit_tree4_f32: conv_commit_src4_f32 (Phase 8) with the tree layout's substitutions (see the module's head).
.visible .entry conv_commit_tree4_f32(
	.param .u64 cs8_src0,
	.param .u64 cs8_state0,
	.param .u32 cs8_ts0,
	.param .u32 cs8_off0,
	.param .u32 cs8_width0,
	.param .u64 cs8_src1,
	.param .u64 cs8_state1,
	.param .u32 cs8_ts1,
	.param .u32 cs8_off1,
	.param .u32 cs8_width1,
	.param .u64 cs8_src2,
	.param .u64 cs8_state2,
	.param .u32 cs8_ts2,
	.param .u32 cs8_off2,
	.param .u32 cs8_width2,
	.param .u64 cs8_src3,
	.param .u64 cs8_state3,
	.param .u32 cs8_ts3,
	.param .u32 cs8_off3,
	.param .u32 cs8_width3,
	.param .u32 cs8_taps,
	.param .u32 cs8_nmax,
	.param .u64 cs8_tail
)
{
	.reg .pred 	%p<8>;
	.reg .b32 	%r<24>;
	.reg .f32 	%f<4>;
	.reg .b64 	%rd<16>;

	mov.u32 	%r1, %ctaid.y;
	setp.ge.u32 	%p1, %r1, 4;
	@%p1 bra 	CS8_END;
	setp.eq.u32 	%p2, %r1, 1;
	setp.eq.u32 	%p3, %r1, 2;
	setp.eq.u32 	%p4, %r1, 3;
	ld.param.u64 	%rd1, [cs8_src0];
	ld.param.u64 	%rd2, [cs8_state0];
	ld.param.u32 	%r2, [cs8_ts0];
	ld.param.u32 	%r12, [cs8_off0];
	ld.param.u32 	%r13, [cs8_width0];
	@%p2 ld.param.u64 	%rd1, [cs8_src1];
	@%p2 ld.param.u64 	%rd2, [cs8_state1];
	@%p2 ld.param.u32 	%r2, [cs8_ts1];
	@%p2 ld.param.u32 	%r12, [cs8_off1];
	@%p2 ld.param.u32 	%r13, [cs8_width1];
	@%p3 ld.param.u64 	%rd1, [cs8_src2];
	@%p3 ld.param.u64 	%rd2, [cs8_state2];
	@%p3 ld.param.u32 	%r2, [cs8_ts2];
	@%p3 ld.param.u32 	%r12, [cs8_off2];
	@%p3 ld.param.u32 	%r13, [cs8_width2];
	@%p4 ld.param.u64 	%rd1, [cs8_src3];
	@%p4 ld.param.u64 	%rd2, [cs8_state3];
	@%p4 ld.param.u32 	%r2, [cs8_ts3];
	@%p4 ld.param.u32 	%r12, [cs8_off3];
	@%p4 ld.param.u32 	%r13, [cs8_width3];
	ld.param.u32 	%r3, [cs8_taps];
	ld.param.u32 	%r4, [cs8_nmax];
	ld.param.u64 	%rd3, [cs8_tail];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	mov.u32 	%r6, %ctaid.x;
	mov.u32 	%r7, %tid.x;
	shl.b32 	%r8, %r6, 8;
	add.u32 	%r8, %r8, %r7;
	setp.ge.u32 	%p1, %r8, %r13;
	@%p1 bra 	CS8_END;
	sub.u32 	%r9, %r3, 1;
	mov.u32 	%r10, 0;
CS8_ROW:
	setp.ge.u32 	%p5, %r10, %r9;
	@%p5 bra 	CS8_END;
	// state row i's source: u = tail[i] + taps - 1 (the accepted path's row, or below taps - 1
	// the state's row); tail[i] at or past nmax writes nothing.
	mul.wide.u32 	%rd7, %r10, 4;
	add.s64 	%rd7, %rd3, %rd7;
	ld.global.u32 	%r11, [%rd7];
	add.u32 	%r11, %r11, %r9;
	setp.lt.u32 	%p6, %r11, %r9;
	@!%p6 bra 	CS8_SRC;
	mad.lo.u32 	%r14, %r11, %r13, %r8;
	mul.wide.u32 	%rd4, %r14, 4;
	add.s64 	%rd4, %rd2, %rd4;
	ld.global.f32 	%f1, [%rd4];
	bra 	CS8_STORE;
CS8_SRC:
	sub.u32 	%r15, %r11, %r9;
	setp.ge.u32 	%p7, %r15, %r4;
	@%p7 bra 	CS8_NEXT;
	mad.lo.u32 	%r16, %r15, %r2, %r12;
	add.u32 	%r16, %r16, %r8;
	mul.wide.u32 	%rd5, %r16, 4;
	add.s64 	%rd5, %rd1, %rd5;
	ld.global.f32 	%f1, [%rd5];
CS8_STORE:
	mad.lo.u32 	%r17, %r10, %r13, %r8;
	mul.wide.u32 	%rd6, %r17, 4;
	add.s64 	%rd6, %rd2, %rd6;
	st.global.f32 	[%rd6], %f1;
CS8_NEXT:
	add.u32 	%r10, %r10, 1;
	bra 	CS8_ROW;
CS8_END:
	ret;
}

// markov_short_top2_f32: markov_short_argmax_f32 (Phase 8) with the tree layout's substitutions (see the module's head).
.visible .entry markov_short_top2_f32(
	.param .u64 ms_w2q,
	.param .u64 ms_w2d,
	.param .u64 ms_bias,
	.param .u64 ms_base,
	.param .u64 ms_latent,
	.param .u64 ms_cand,
	.param .u64 ms_toks,
	.param .u64 ms_tok_logit,
	.param .u32 ms_rows,
	.param .u32 ms_base_off,
	.param .u32 ms_cand_off,
	.param .u32 ms_ncand,
	.param .u32 ms_at,
	.param .u64 ms_top2
)
{
	.reg .pred 	%p<12>;
	.reg .b32 	%r<32>, %r_w, %r_l, %r_h, %r_c, %r_t, %r_tid, %r_magic, %r_hg, %r_j, %r_row, %r_best, %r_ob, %r_w0, %r_w1, %r_w2, %r_w3, %r_u0, %r_u1, %r_u2, %r_u3;
	.reg .b16 	%rs_d;
	.reg .b64 	%rd<16>, %rd_t;
	.reg .f32 	%f_t, %f_q, %f_dot, %f_dd, %f_acc, %f_s, %f_best, %f_ob, %f_x0, %f_x1, %f_x2, %f_x3, %f_x4, %f_x5, %f_x6, %f_x7, %f_x8, %f_x9, %f_x10, %f_x11, %f_x12, %f_x13, %f_x14, %f_x15;
	.shared .align 4 .f32 	ms_val[8];
	.shared .align 4 .u32 	ms_idx[8];
	// MAX_SHORTLIST, one score a candidate
	.shared .align 4 .f32 	ms_sc[1024];
	// MAX_SHORTLIST, one row a candidate
	.shared .align 4 .u32 	ms_sr[1024];
	.reg .b32 	%r_k, %r_r2, %r_a;
	.reg .f32 	%f_s2, %f_z, %f_e;
	.reg .b64 	%rd_top;
	.reg .pred 	%p_k;

	ld.param.u64 	%rd1, [ms_w2q];
	cvta.to.global.u64 	%rd1, %rd1;
	ld.param.u64 	%rd2, [ms_w2d];
	cvta.to.global.u64 	%rd2, %rd2;
	ld.param.u64 	%rd3, [ms_bias];
	cvta.to.global.u64 	%rd3, %rd3;
	ld.param.u64 	%rd4, [ms_base];
	cvta.to.global.u64 	%rd4, %rd4;
	ld.param.u64 	%rd5, [ms_latent];
	cvta.to.global.u64 	%rd5, %rd5;
	ld.param.u64 	%rd6, [ms_cand];
	cvta.to.global.u64 	%rd6, %rd6;
	ld.param.u64 	%rd7, [ms_toks];
	cvta.to.global.u64 	%rd7, %rd7;
	ld.param.u64 	%rd8, [ms_tok_logit];
	cvta.to.global.u64 	%rd8, %rd8;
	ld.param.u32 	%r16, [ms_rows];
	ld.param.u32 	%r17, [ms_base_off];
	ld.param.u32 	%r18, [ms_cand_off];
	ld.param.u32 	%r19, [ms_ncand];
	ld.param.u32 	%r20, [ms_at];
	mov.u32 	%r_c, %ctaid.x;
	setp.ne.u32 	%p1, %r_c, 0;
	@%p1 bra 	MS_END;
	mov.u32 	%r_tid, %tid.x;
	shr.u32 	%r_w, %r_tid, 5;
	and.b32 	%r_l, %r_tid, 31;
	shr.u32 	%r_h, %r_l, 4;
	and.b32 	%r_c, %r_l, 15;
	shl.b32 	%r_hg, %r_w, 1;
	add.u32 	%r_hg, %r_hg, %r_h;
	mov.u32 	%r_magic, 0x4B000000;
	mov.f32 	%f_best, 0fFF800000;
	mov.u32 	%r_best, 0xFFFFFFFF;
	mul.wide.u32 	%rd_t, %r_c, 64;
	add.s64 	%rd_t, %rd5, %rd_t;
	ld.global.v4.f32 	{%f_x0, %f_x1, %f_x2, %f_x3}, [%rd_t];
	ld.global.v4.f32 	{%f_x4, %f_x5, %f_x6, %f_x7}, [%rd_t+16];
	ld.global.v4.f32 	{%f_x8, %f_x9, %f_x10, %f_x11}, [%rd_t+32];
	ld.global.v4.f32 	{%f_x12, %f_x13, %f_x14, %f_x15}, [%rd_t+48];
	// the warp loops while either half has a candidate (the shuffles need all 32 lanes).
	shl.b32 	%r_j, %r_w, 1;
MS_CAND:
	setp.ge.u32 	%p1, %r_j, %r19;
	@%p1 bra 	MS_HALVES;
	add.u32 	%r1, %r_j, %r_h;
	setp.lt.u32 	%p2, %r1, %r19;
	mov.u32 	%r_row, 0xFFFFFFFF;
	add.u32 	%r2, %r1, %r18;
	mul.wide.u32 	%rd_t, %r2, 4;
	add.s64 	%rd_t, %rd6, %rd_t;
	@%p2 ld.global.u32 	%r_row, [%rd_t];
	setp.lt.u32 	%p3, %r_row, %r16;
	and.pred 	%p2, %p2, %p3;
	mov.f32 	%f_dot, 0f00000000;
	@!%p2 bra 	MS_DOT_DONE;
	shl.b32 	%r2, %r_row, 8;
	shl.b32 	%r3, %r_c, 4;
	add.u32 	%r2, %r2, %r3;
	cvt.u64.u32 	%rd_t, %r2;
	add.s64 	%rd_t, %rd1, %rd_t;
	ld.global.nc.v4.u32 	{%r_w0, %r_w1, %r_w2, %r_w3}, [%rd_t];
	shl.b32 	%r2, %r_row, 3;
	shr.u32 	%r3, %r_c, 1;
	add.u32 	%r2, %r2, %r3;
	mul.wide.u32 	%rd_t, %r2, 2;
	add.s64 	%rd_t, %rd2, %rd_t;
	ld.global.nc.u16 	%rs_d, [%rd_t];
	cvt.f32.f16 	%f_dd, %rs_d;
	xor.b32 	%r_u0, %r_w0, 0x80808080;
	prmt.b32 	%r_t, %r_u0, %r_magic, 30016;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	mul.f32 	%f_dot, %f_q, %f_x0;
	prmt.b32 	%r_t, %r_u0, %r_magic, 30017;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x1, %f_dot;
	prmt.b32 	%r_t, %r_u0, %r_magic, 30018;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x2, %f_dot;
	prmt.b32 	%r_t, %r_u0, %r_magic, 30019;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x3, %f_dot;
	xor.b32 	%r_u1, %r_w1, 0x80808080;
	prmt.b32 	%r_t, %r_u1, %r_magic, 30016;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x4, %f_dot;
	prmt.b32 	%r_t, %r_u1, %r_magic, 30017;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x5, %f_dot;
	prmt.b32 	%r_t, %r_u1, %r_magic, 30018;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x6, %f_dot;
	prmt.b32 	%r_t, %r_u1, %r_magic, 30019;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x7, %f_dot;
	xor.b32 	%r_u2, %r_w2, 0x80808080;
	prmt.b32 	%r_t, %r_u2, %r_magic, 30016;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x8, %f_dot;
	prmt.b32 	%r_t, %r_u2, %r_magic, 30017;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x9, %f_dot;
	prmt.b32 	%r_t, %r_u2, %r_magic, 30018;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x10, %f_dot;
	prmt.b32 	%r_t, %r_u2, %r_magic, 30019;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x11, %f_dot;
	xor.b32 	%r_u3, %r_w3, 0x80808080;
	prmt.b32 	%r_t, %r_u3, %r_magic, 30016;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x12, %f_dot;
	prmt.b32 	%r_t, %r_u3, %r_magic, 30017;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x13, %f_dot;
	prmt.b32 	%r_t, %r_u3, %r_magic, 30018;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x14, %f_dot;
	prmt.b32 	%r_t, %r_u3, %r_magic, 30019;
	mov.b32 	%f_q, %r_t;
	sub.f32 	%f_q, %f_q, 0f4B000080;
	fma.rn.f32 	%f_dot, %f_q, %f_x15, %f_dot;
	mul.f32 	%f_dot, %f_dd, %f_dot;
MS_DOT_DONE:
	mov.f32 	%f_acc, %f_dot;
	shfl.sync.bfly.b32 	%f_t, %f_acc, 8, 31, -1;
	add.f32 	%f_acc, %f_acc, %f_t;
	shfl.sync.bfly.b32 	%f_t, %f_acc, 4, 31, -1;
	add.f32 	%f_acc, %f_acc, %f_t;
	shfl.sync.bfly.b32 	%f_t, %f_acc, 2, 31, -1;
	add.f32 	%f_acc, %f_acc, %f_t;
	shfl.sync.bfly.b32 	%f_t, %f_acc, 1, 31, -1;
	add.f32 	%f_acc, %f_acc, %f_t;
	setp.ne.u32 	%p3, %r_c, 0;
	not.pred 	%p10, %p2;
	// a candidate below ncand but past the rows: -inf and no row.
	setp.lt.u32 	%p_k, %r1, %r19;
	and.pred 	%p_k, %p_k, %p10;
	setp.eq.u32 	%p11, %r_c, 0;
	and.pred 	%p_k, %p_k, %p11;
	shl.b32 	%r_k, %r1, 2;
	mov.f32 	%f_e, 0fFF800000;
	mov.u32 	%r_r2, 0xFFFFFFFF;
	mov.u32 	%r_a, ms_sc;
	add.u32 	%r_a, %r_a, %r_k;
	@%p_k st.shared.f32 	[%r_a], %f_e;
	mov.u32 	%r_a, ms_sr;
	add.u32 	%r_a, %r_a, %r_k;
	@%p_k st.shared.u32 	[%r_a], %r_r2;
	or.pred 	%p3, %p3, %p10;
	@%p3 bra 	MS_NEXT;
	mul.wide.u32 	%rd_t, %r_row, 4;
	add.s64 	%rd15, %rd3, %rd_t;
	ld.global.nc.f32 	%f_s, [%rd15];
	add.f32 	%f_s, %f_acc, %f_s;
	add.u32 	%r4, %r_row, %r17;
	mul.wide.u32 	%rd_t, %r4, 4;
	add.s64 	%rd15, %rd4, %rd_t;
	ld.global.f32 	%f_t, [%rd15];
	add.f32 	%f_s, %f_t, %f_s;
	setp.nan.f32 	%p4, %f_s, %f_s;
	selp.f32 	%f_s, 0fFF800000, %f_s, %p4;
	// candidate j's score and row, for the runner-up and the shortlist's mass.
	shl.b32 	%r_k, %r1, 2;
	mov.u32 	%r_a, ms_sc;
	add.u32 	%r_a, %r_a, %r_k;
	st.shared.f32 	[%r_a], %f_s;
	mov.u32 	%r_a, ms_sr;
	add.u32 	%r_a, %r_a, %r_k;
	st.shared.u32 	[%r_a], %r_row;
	setp.gt.f32 	%p5, %f_s, %f_best;
	setp.eq.f32 	%p6, %f_s, %f_best;
	setp.lt.u32 	%p7, %r_row, %r_best;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f_best, %f_s;
	@%p5 mov.u32 	%r_best, %r_row;
MS_NEXT:
	add.u32 	%r_j, %r_j, 16;
	bra 	MS_CAND;
MS_HALVES:
	shfl.sync.idx.b32 	%f_ob, %f_best, 16, 31, -1;
	shfl.sync.idx.b32 	%r_ob, %r_best, 16, 31, -1;
	setp.gt.f32 	%p7, %f_ob, %f_best;
	setp.eq.f32 	%p8, %f_ob, %f_best;
	setp.lt.u32 	%p9, %r_ob, %r_best;
	and.pred 	%p8, %p8, %p9;
	or.pred 	%p7, %p7, %p8;
	@%p7 mov.f32 	%f_best, %f_ob;
	@%p7 mov.u32 	%r_best, %r_ob;
	setp.eq.u32 	%p1, %r_l, 0;
	shl.b32 	%r5, %r_w, 2;
	mov.u32 	%r6, ms_val;
	add.u32 	%r6, %r6, %r5;
	@%p1 st.shared.f32 	[%r6], %f_best;
	mov.u32 	%r6, ms_idx;
	add.u32 	%r6, %r6, %r5;
	@%p1 st.shared.u32 	[%r6], %r_best;
	bar.sync 	0;
	setp.ne.u32 	%p1, %r_tid, 0;
	@%p1 bra 	MS_END;
	ld.shared.f32 	%f_best, [ms_val];
	ld.shared.u32 	%r_best, [ms_idx];
	ld.shared.f32 	%f_ob, [ms_val+4];
	ld.shared.u32 	%r_ob, [ms_idx+4];
	setp.gt.f32 	%p7, %f_ob, %f_best;
	setp.eq.f32 	%p8, %f_ob, %f_best;
	setp.lt.u32 	%p9, %r_ob, %r_best;
	and.pred 	%p8, %p8, %p9;
	or.pred 	%p7, %p7, %p8;
	@%p7 mov.f32 	%f_best, %f_ob;
	@%p7 mov.u32 	%r_best, %r_ob;
	ld.shared.f32 	%f_ob, [ms_val+8];
	ld.shared.u32 	%r_ob, [ms_idx+8];
	setp.gt.f32 	%p7, %f_ob, %f_best;
	setp.eq.f32 	%p8, %f_ob, %f_best;
	setp.lt.u32 	%p9, %r_ob, %r_best;
	and.pred 	%p8, %p8, %p9;
	or.pred 	%p7, %p7, %p8;
	@%p7 mov.f32 	%f_best, %f_ob;
	@%p7 mov.u32 	%r_best, %r_ob;
	ld.shared.f32 	%f_ob, [ms_val+12];
	ld.shared.u32 	%r_ob, [ms_idx+12];
	setp.gt.f32 	%p7, %f_ob, %f_best;
	setp.eq.f32 	%p8, %f_ob, %f_best;
	setp.lt.u32 	%p9, %r_ob, %r_best;
	and.pred 	%p8, %p8, %p9;
	or.pred 	%p7, %p7, %p8;
	@%p7 mov.f32 	%f_best, %f_ob;
	@%p7 mov.u32 	%r_best, %r_ob;
	ld.shared.f32 	%f_ob, [ms_val+16];
	ld.shared.u32 	%r_ob, [ms_idx+16];
	setp.gt.f32 	%p7, %f_ob, %f_best;
	setp.eq.f32 	%p8, %f_ob, %f_best;
	setp.lt.u32 	%p9, %r_ob, %r_best;
	and.pred 	%p8, %p8, %p9;
	or.pred 	%p7, %p7, %p8;
	@%p7 mov.f32 	%f_best, %f_ob;
	@%p7 mov.u32 	%r_best, %r_ob;
	ld.shared.f32 	%f_ob, [ms_val+20];
	ld.shared.u32 	%r_ob, [ms_idx+20];
	setp.gt.f32 	%p7, %f_ob, %f_best;
	setp.eq.f32 	%p8, %f_ob, %f_best;
	setp.lt.u32 	%p9, %r_ob, %r_best;
	and.pred 	%p8, %p8, %p9;
	or.pred 	%p7, %p7, %p8;
	@%p7 mov.f32 	%f_best, %f_ob;
	@%p7 mov.u32 	%r_best, %r_ob;
	ld.shared.f32 	%f_ob, [ms_val+24];
	ld.shared.u32 	%r_ob, [ms_idx+24];
	setp.gt.f32 	%p7, %f_ob, %f_best;
	setp.eq.f32 	%p8, %f_ob, %f_best;
	setp.lt.u32 	%p9, %r_ob, %r_best;
	and.pred 	%p8, %p8, %p9;
	or.pred 	%p7, %p7, %p8;
	@%p7 mov.f32 	%f_best, %f_ob;
	@%p7 mov.u32 	%r_best, %r_ob;
	ld.shared.f32 	%f_ob, [ms_val+28];
	ld.shared.u32 	%r_ob, [ms_idx+28];
	setp.gt.f32 	%p7, %f_ob, %f_best;
	setp.eq.f32 	%p8, %f_ob, %f_best;
	setp.lt.u32 	%p9, %r_ob, %r_best;
	and.pred 	%p8, %p8, %p9;
	or.pred 	%p7, %p7, %p8;
	@%p7 mov.f32 	%f_best, %f_ob;
	@%p7 mov.u32 	%r_best, %r_ob;
	mul.wide.u32 	%rd_t, %r20, 4;
	add.s64 	%rd15, %rd7, %rd_t;
	st.global.u32 	[%rd15], %r_best;
	add.s64 	%rd15, %rd8, %rd_t;
	st.global.f32 	[%rd15], %f_best;
	// the runner-up (the largest after the best by the same order, another row) and the
	// shortlist's mass sum_j e^(s_j - best), into top2[4 at ..]: (row2, best, s2, mass).
	// (a step without another candidate repeats the best row: always a row a next step reads.)
	mov.f32 	%f_s2, 0fFF800000;
	mov.u32 	%r_r2, %r_best;
	mov.f32 	%f_z, 0f00000000;
	mov.u32 	%r_k, 0;
MS_T2:
	setp.ge.u32 	%p1, %r_k, %r19;
	@%p1 bra 	MS_T2_DONE;
	shl.b32 	%r5, %r_k, 2;
	mov.u32 	%r_a, ms_sc;
	add.u32 	%r_a, %r_a, %r5;
	ld.shared.f32 	%f_s, [%r_a];
	mov.u32 	%r_a, ms_sr;
	add.u32 	%r_a, %r_a, %r5;
	ld.shared.u32 	%r_row, [%r_a];
	sub.f32 	%f_e, %f_s, %f_best;
	mul.f32 	%f_e, %f_e, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f_e, %f_e;
	setp.lt.u32 	%p2, %r_row, %r16;
	@%p2 add.f32 	%f_z, %f_z, %f_e;
	setp.ne.u32 	%p3, %r_row, %r_best;
	and.pred 	%p2, %p2, %p3;
	setp.gt.f32 	%p5, %f_s, %f_s2;
	setp.eq.f32 	%p6, %f_s, %f_s2;
	setp.lt.u32 	%p7, %r_row, %r_r2;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	and.pred 	%p5, %p5, %p2;
	@%p5 mov.f32 	%f_s2, %f_s;
	@%p5 mov.u32 	%r_r2, %r_row;
	add.u32 	%r_k, %r_k, 1;
	bra 	MS_T2;
MS_T2_DONE:
	ld.param.u64 	%rd_top, [ms_top2];
	cvta.to.global.u64 	%rd_top, %rd_top;
	mul.wide.u32 	%rd_t, %r20, 16;
	add.s64 	%rd_top, %rd_top, %rd_t;
	st.global.u32 	[%rd_top], %r_r2;
	st.global.f32 	[%rd_top+4], %f_best;
	st.global.f32 	[%rd_top+8], %f_s2;
	st.global.f32 	[%rd_top+12], %f_z;
MS_END:
	ret;
}

// kv_relocate_rows_u32(a0, .., a5, w0, .., w5, narrays, heads, capacity, moves): a verified tree's
// accepted KV rows moved down to contiguous positions, in place, for a cache of narrays (at most
// six) word arrays, array a w_a words a (head, slot) row at ((head capacity + slot) w_a). moves
// is [anchor, count, src_0 .. src_7]: for d < count, in increasing order, row (anchor + src_d) %
// capacity of every head is copied to row (anchor + d) % capacity (src_d >= d, so with each
// thread taking one word of one head's rows through every move in order, a row read is never
// one an earlier move wrote; src_d == d moves nothing). Grid (ceil(heads max w / 256), narrays),
// block 256: ctaid.y picks the array, a thread its head and word.
.visible .entry kv_relocate_rows_u32(
	.param .u64 kr_a0,
	.param .u64 kr_a1,
	.param .u64 kr_a2,
	.param .u64 kr_a3,
	.param .u64 kr_a4,
	.param .u64 kr_a5,
	.param .u32 kr_w0,
	.param .u32 kr_w1,
	.param .u32 kr_w2,
	.param .u32 kr_w3,
	.param .u32 kr_w4,
	.param .u32 kr_w5,
	.param .u32 kr_narrays,
	.param .u32 kr_heads,
	.param .u32 kr_capacity,
	.param .u64 kr_moves
)
{
	.reg .pred 	%p<12>;
	.reg .b32 	%r<32>;
	.reg .b64 	%rd<16>;

	mov.u32 	%r1, %ctaid.y;
	ld.param.u32 	%r2, [kr_narrays];
	setp.ge.u32 	%p1, %r1, %r2;
	@%p1 bra 	KR_END;
	setp.eq.u32 	%p2, %r1, 1;
	setp.eq.u32 	%p3, %r1, 2;
	setp.eq.u32 	%p4, %r1, 3;
	setp.eq.u32 	%p5, %r1, 4;
	setp.eq.u32 	%p6, %r1, 5;
	ld.param.u64 	%rd1, [kr_a0];
	ld.param.u32 	%r3, [kr_w0];
	@%p2 ld.param.u64 	%rd1, [kr_a1];
	@%p2 ld.param.u32 	%r3, [kr_w1];
	@%p3 ld.param.u64 	%rd1, [kr_a2];
	@%p3 ld.param.u32 	%r3, [kr_w2];
	@%p4 ld.param.u64 	%rd1, [kr_a3];
	@%p4 ld.param.u32 	%r3, [kr_w3];
	@%p5 ld.param.u64 	%rd1, [kr_a4];
	@%p5 ld.param.u32 	%r3, [kr_w4];
	@%p6 ld.param.u64 	%rd1, [kr_a5];
	@%p6 ld.param.u32 	%r3, [kr_w5];
	cvta.to.global.u64 	%rd1, %rd1;
	ld.param.u32 	%r4, [kr_heads];
	ld.param.u32 	%r5, [kr_capacity];
	ld.param.u64 	%rd2, [kr_moves];
	cvta.to.global.u64 	%rd2, %rd2;
	setp.eq.u32 	%p1, %r3, 0;
	@%p1 bra 	KR_END;
	// the thread's head g and word j of that head's rows.
	mov.u32 	%r6, %ctaid.x;
	mov.u32 	%r7, %tid.x;
	shl.b32 	%r8, %r6, 8;
	add.u32 	%r8, %r8, %r7;
	div.u32 	%r9, %r8, %r3;
	rem.u32 	%r10, %r8, %r3;
	setp.ge.u32 	%p1, %r9, %r4;
	@%p1 bra 	KR_END;
	ld.global.u32 	%r11, [%rd2];
	ld.global.u32 	%r12, [%rd2+4];
	min.u32 	%r12, %r12, 8;
	mul.lo.u32 	%r13, %r9, %r5;
	mov.u32 	%r14, 0;
KR_MOVE:
	setp.ge.u32 	%p1, %r14, %r12;
	@%p1 bra 	KR_END;
	mul.wide.u32 	%rd3, %r14, 4;
	add.s64 	%rd3, %rd2, %rd3;
	ld.global.u32 	%r15, [%rd3+8];
	setp.eq.u32 	%p7, %r15, %r14;
	@%p7 bra 	KR_NEXT;
	// source row (anchor + src_d) % capacity, destination (anchor + d) % capacity, of head g.
	add.u32 	%r16, %r11, %r15;
	rem.u32 	%r16, %r16, %r5;
	add.u32 	%r16, %r16, %r13;
	add.u32 	%r17, %r11, %r14;
	rem.u32 	%r17, %r17, %r5;
	add.u32 	%r17, %r17, %r13;
	mul.wide.u32 	%rd4, %r16, %r3;
	cvt.u64.u32 	%rd5, %r10;
	add.s64 	%rd4, %rd4, %rd5;
	shl.b64 	%rd4, %rd4, 2;
	add.s64 	%rd4, %rd1, %rd4;
	ld.global.u32 	%r18, [%rd4];
	mul.wide.u32 	%rd6, %r17, %r3;
	add.s64 	%rd6, %rd6, %rd5;
	shl.b64 	%rd6, %rd6, 2;
	add.s64 	%rd6, %rd1, %rd6;
	st.global.u32 	[%rd6], %r18;
KR_NEXT:
	add.u32 	%r14, %r14, 1;
	bra 	KR_MOVE;
KR_END:
	ret;
}

// rows_relocate_f32(buf, ts, off, width, moves): a verified tree's accepted batch rows moved down
// to contiguous rows, in place: for d < count (moves as kv_relocate_rows_u32's, [anchor, count,
// src_0 .. src_7]), in increasing order, buf[d ts + off + c] = buf[src_d ts + off + c] for c <
// width (one thread a column through every move in order, so a row read is never one an earlier
// move wrote). Grid ceil(width / 256), block 256.
.visible .entry rows_relocate_f32(
	.param .u64 rr_buf,
	.param .u32 rr_ts,
	.param .u32 rr_off,
	.param .u32 rr_width,
	.param .u64 rr_moves
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<16>;
	.reg .f32 	%f<2>;
	.reg .b64 	%rd<8>;

	ld.param.u64 	%rd1, [rr_buf];
	cvta.to.global.u64 	%rd1, %rd1;
	ld.param.u32 	%r1, [rr_ts];
	ld.param.u32 	%r2, [rr_off];
	ld.param.u32 	%r3, [rr_width];
	ld.param.u64 	%rd2, [rr_moves];
	cvta.to.global.u64 	%rd2, %rd2;
	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %tid.x;
	shl.b32 	%r6, %r4, 8;
	add.u32 	%r6, %r6, %r5;
	setp.ge.u32 	%p1, %r6, %r3;
	@%p1 bra 	RR_END;
	add.u32 	%r6, %r6, %r2;
	ld.global.u32 	%r7, [%rd2+4];
	min.u32 	%r7, %r7, 8;
	mov.u32 	%r8, 0;
RR_MOVE:
	setp.ge.u32 	%p1, %r8, %r7;
	@%p1 bra 	RR_END;
	mul.wide.u32 	%rd3, %r8, 4;
	add.s64 	%rd3, %rd2, %rd3;
	ld.global.u32 	%r9, [%rd3+8];
	setp.eq.u32 	%p2, %r9, %r8;
	@%p2 bra 	RR_NEXT;
	mad.lo.u32 	%r10, %r9, %r1, %r6;
	mul.wide.u32 	%rd4, %r10, 4;
	add.s64 	%rd4, %rd1, %rd4;
	ld.global.f32 	%f1, [%rd4];
	mad.lo.u32 	%r11, %r8, %r1, %r6;
	mul.wide.u32 	%rd5, %r11, 4;
	add.s64 	%rd5, %rd1, %rd5;
	st.global.f32 	[%rd5], %f1;
RR_NEXT:
	add.u32 	%r8, %r8, 1;
	bra 	RR_MOVE;
RR_END:
	ret;
}
";
