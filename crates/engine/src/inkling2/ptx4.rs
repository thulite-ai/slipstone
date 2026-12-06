//! The Phase 4 module's PTX text: ten hand-written kernels, PTX ISA 7.8
//! for `sm_80` and later, JIT-compiled by the driver for the device that
//! loads it (`sm_120` SASS on an RTX 5070 Ti). No C++ and no `nvcc`.
//!
//! A module of its own, so the Phase 2 and Phase 3 texts (`ptx.rs`) stay
//! byte for byte as reviewed.
#![forbid(unsafe_code)]

/// The Phase 4 module's text, NUL-terminated: the decode building blocks
/// a whole Inkling2 (and `dspark`) step needs beyond Phases 2 and 3.
pub(super) const TEXT_P4: &core::ffi::CStr = cr"//
// Inkling 2 Phase 4 kernels, hand-written PTX (no C++, no nvcc). PTX ISA 7.8 for
// sm_80 and later, JIT-compiled by the driver for the device it runs on. Every launch is
// checked by the typed wrappers in crates/engine/src/inkling2/p4.rs. The only
// approximate instruction is the base-2 exponential (e^v as ex2(v log2 e)); every division, root
// and reciprocal is round-to-nearest.
//
.version 7.8
.target sm_80
.address_size 64

// bf16_embed_lookup_f32(table, ids, out, vocab, hidden, slot): one token's embedding row.
// id = ids[slot] (a device word, so a sampled token feeds the next step with no host copy);
// out[i] = bf16 table[id * hidden + i] widened exactly (bits << 16). An id past vocab reads
// nothing and writes zeros (the wrapper refuses such an id from the host; one the device
// wrote cannot be refused there). One thread per element (block 256).
.visible .entry bf16_embed_lookup_f32(
	.param .u64 emb_table,
	.param .u64 emb_ids,
	.param .u64 emb_out,
	.param .u32 emb_vocab,
	.param .u32 emb_hidden,
	.param .u32 emb_slot
)
{
	.reg .pred 	%p<4>;
	.reg .b16 	%rs<2>;
	.reg .b32 	%r<12>;
	.reg .f32 	%f<2>;
	.reg .b64 	%rd<12>;

	ld.param.u64 	%rd1, [emb_table];
	ld.param.u64 	%rd2, [emb_ids];
	ld.param.u64 	%rd3, [emb_out];
	ld.param.u32 	%r1, [emb_vocab];
	ld.param.u32 	%r2, [emb_hidden];
	ld.param.u32 	%r3, [emb_slot];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ntid.x;
	mov.u32 	%r6, %tid.x;
	mad.lo.u32 	%r7, %r4, %r5, %r6;
	setp.ge.u32 	%p1, %r7, %r2;
	@%p1 bra 	EMB_END;
	mul.wide.u32 	%rd4, %r3, 4;
	add.s64 	%rd5, %rd2, %rd4;
	ld.global.u32 	%r8, [%rd5];
	mov.f32 	%f1, 0f00000000;
	setp.ge.u32 	%p2, %r8, %r1;
	@%p2 bra 	EMB_STORE;
	mul.wide.u32 	%rd6, %r8, %r2;
	cvt.u64.u32 	%rd7, %r7;
	add.s64 	%rd6, %rd6, %rd7;
	shl.b64 	%rd6, %rd6, 1;
	add.s64 	%rd8, %rd1, %rd6;
	ld.global.u16 	%rs1, [%rd8];
	cvt.u32.u16 	%r9, %rs1;
	shl.b32 	%r9, %r9, 16;
	mov.b32 	%f1, %r9;
EMB_STORE:
	mul.wide.u32 	%rd9, %r7, 4;
	add.s64 	%rd10, %rd3, %rd9;
	st.global.f32 	[%rd10], %f1;
EMB_END:
	ret;
}

// attn_res_mix_f32(arena, rows, queries, out, first, n, query_row, hidden, eps, scale,
// normalize): Inkling2's attention across residual blocks for one token (the reference model
// code graph/residual.rs mix_residuals, Go mixResiduals). The n sources (1..=64) are arena rows
// rows[first..first + n] (each hidden floats); the query is row query_row of queries. For each
// source b: r_b = 1 / sqrt(sum(x_b^2) / hidden + eps) (the RMS norm, no weight), the logit
// s_b = scale * r_b * dot(x_b, q) (scale = 1 / sqrt(hidden), so the key is x_b r_b); w =
// softmax(s) (stable: e^(s_b - max s)); out[j] = sum_b w_b x_b[j] (r_b also when normalize, the
// normalized values). One block of 256 threads (grid 1): the 64 logits and coefficients live in
// shared memory, thread 0 runs the softmax.
.visible .entry attn_res_mix_f32(
	.param .u64 mix_arena,
	.param .u64 mix_rows,
	.param .u64 mix_queries,
	.param .u64 mix_out,
	.param .u32 mix_first,
	.param .u32 mix_n,
	.param .u32 mix_query_row,
	.param .u32 mix_hidden,
	.param .f32 mix_eps,
	.param .f32 mix_scale,
	.param .u32 mix_normalize
)
{
	.reg .pred 	%p<6>;
	.reg .b32 	%r<32>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<16>;
	.shared .align 4 .f32 mix_part[16];
	.shared .align 4 .f32 mix_score[64];
	.shared .align 4 .f32 mix_coef[64];

	ld.param.u64 	%rd1, [mix_arena];
	ld.param.u64 	%rd2, [mix_rows];
	ld.param.u64 	%rd3, [mix_queries];
	ld.param.u64 	%rd4, [mix_out];
	ld.param.u32 	%r1, [mix_first];
	ld.param.u32 	%r2, [mix_n];
	ld.param.u32 	%r3, [mix_query_row];
	ld.param.u32 	%r4, [mix_hidden];
	ld.param.f32 	%f1, [mix_eps];
	ld.param.f32 	%f2, [mix_scale];
	ld.param.u32 	%r5, [mix_normalize];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	mov.u32 	%r6, %ctaid.x;
	setp.ne.u32 	%p1, %r6, 0;
	@%p1 bra 	MIX_END;
	setp.eq.u32 	%p1, %r2, 0;
	@%p1 bra 	MIX_END;
	setp.gt.u32 	%p1, %r2, 64;
	@%p1 bra 	MIX_END;
	mov.u32 	%r7, %tid.x;
	mov.u32 	%r8, %ntid.x;
	and.b32 	%r9, %r7, 31;
	shr.u32 	%r10, %r7, 5;
	add.u32 	%r11, %r8, 31;
	shr.u32 	%r11, %r11, 5;
	mul.wide.u32 	%rd5, %r3, %r4;
	shl.b64 	%rd5, %rd5, 2;
	add.s64 	%rd5, %rd3, %rd5;
	mul.wide.u32 	%rd6, %r1, 4;
	add.s64 	%rd6, %rd2, %rd6;
	mov.u32 	%r12, mix_part;
	mov.u32 	%r13, mix_score;
	mov.u32 	%r14, mix_coef;
	cvt.rn.f32.u32 	%f3, %r4;
	setp.eq.u32 	%p5, %r9, 0;
	mov.u32 	%r15, 0;
MIX_BLOCK:
	setp.ge.u32 	%p2, %r15, %r2;
	@%p2 bra 	MIX_SOFTMAX;
	mul.wide.u32 	%rd7, %r15, 4;
	add.s64 	%rd7, %rd6, %rd7;
	ld.global.u32 	%r16, [%rd7];
	mul.wide.u32 	%rd8, %r16, %r4;
	shl.b64 	%rd8, %rd8, 2;
	add.s64 	%rd8, %rd1, %rd8;
	mov.f32 	%f4, 0f00000000;
	mov.f32 	%f5, 0f00000000;
	mov.u32 	%r17, %r7;
MIX_DOT:
	setp.ge.u32 	%p2, %r17, %r4;
	@%p2 bra 	MIX_DOT_DONE;
	mul.wide.u32 	%rd9, %r17, 4;
	add.s64 	%rd10, %rd8, %rd9;
	ld.global.f32 	%f6, [%rd10];
	add.s64 	%rd11, %rd5, %rd9;
	ld.global.f32 	%f7, [%rd11];
	fma.rn.f32 	%f4, %f6, %f6, %f4;
	fma.rn.f32 	%f5, %f6, %f7, %f5;
	add.u32 	%r17, %r17, %r8;
	bra 	MIX_DOT;
MIX_DOT_DONE:
	shfl.sync.bfly.b32 	%f8, %f4, 16, 31, -1;
	add.f32 	%f4, %f4, %f8;
	shfl.sync.bfly.b32 	%f8, %f4, 8, 31, -1;
	add.f32 	%f4, %f4, %f8;
	shfl.sync.bfly.b32 	%f8, %f4, 4, 31, -1;
	add.f32 	%f4, %f4, %f8;
	shfl.sync.bfly.b32 	%f8, %f4, 2, 31, -1;
	add.f32 	%f4, %f4, %f8;
	shfl.sync.bfly.b32 	%f8, %f4, 1, 31, -1;
	add.f32 	%f4, %f4, %f8;
	shfl.sync.bfly.b32 	%f8, %f5, 16, 31, -1;
	add.f32 	%f5, %f5, %f8;
	shfl.sync.bfly.b32 	%f8, %f5, 8, 31, -1;
	add.f32 	%f5, %f5, %f8;
	shfl.sync.bfly.b32 	%f8, %f5, 4, 31, -1;
	add.f32 	%f5, %f5, %f8;
	shfl.sync.bfly.b32 	%f8, %f5, 2, 31, -1;
	add.f32 	%f5, %f5, %f8;
	shfl.sync.bfly.b32 	%f8, %f5, 1, 31, -1;
	add.f32 	%f5, %f5, %f8;
	shl.b32 	%r18, %r10, 3;
	add.u32 	%r18, %r12, %r18;
	@%p5 st.shared.f32 	[%r18], %f4;
	@%p5 st.shared.f32 	[%r18+4], %f5;
	bar.sync 	0;
	setp.ne.u32 	%p3, %r7, 0;
	@%p3 bra 	MIX_BLOCK_WAIT;
	mov.f32 	%f9, 0f00000000;
	mov.f32 	%f10, 0f00000000;
	mov.u32 	%r19, 0;
MIX_SUM:
	setp.ge.u32 	%p4, %r19, %r11;
	@%p4 bra 	MIX_SUM_DONE;
	shl.b32 	%r20, %r19, 3;
	add.u32 	%r20, %r12, %r20;
	ld.shared.f32 	%f11, [%r20];
	ld.shared.f32 	%f12, [%r20+4];
	add.f32 	%f9, %f9, %f11;
	add.f32 	%f10, %f10, %f12;
	add.u32 	%r19, %r19, 1;
	bra 	MIX_SUM;
MIX_SUM_DONE:
	div.rn.f32 	%f13, %f9, %f3;
	add.f32 	%f13, %f13, %f1;
	sqrt.rn.f32 	%f13, %f13;
	rcp.rn.f32 	%f13, %f13;
	mul.f32 	%f14, %f10, %f13;
	mul.f32 	%f14, %f14, %f2;
	shl.b32 	%r21, %r15, 2;
	add.u32 	%r22, %r13, %r21;
	st.shared.f32 	[%r22], %f14;
	add.u32 	%r23, %r14, %r21;
	st.shared.f32 	[%r23], %f13;
MIX_BLOCK_WAIT:
	bar.sync 	0;
	add.u32 	%r15, %r15, 1;
	bra 	MIX_BLOCK;
MIX_SOFTMAX:
	setp.ne.u32 	%p3, %r7, 0;
	@%p3 bra 	MIX_COEF_WAIT;
	ld.shared.f32 	%f15, [%r13];
	mov.u32 	%r19, 1;
MIX_MAX:
	setp.ge.u32 	%p4, %r19, %r2;
	@%p4 bra 	MIX_MAX_DONE;
	shl.b32 	%r20, %r19, 2;
	add.u32 	%r20, %r13, %r20;
	ld.shared.f32 	%f16, [%r20];
	max.f32 	%f15, %f15, %f16;
	add.u32 	%r19, %r19, 1;
	bra 	MIX_MAX;
MIX_MAX_DONE:
	mov.f32 	%f17, 0f00000000;
	mov.u32 	%r19, 0;
MIX_EXP:
	setp.ge.u32 	%p4, %r19, %r2;
	@%p4 bra 	MIX_EXP_DONE;
	shl.b32 	%r20, %r19, 2;
	add.u32 	%r24, %r13, %r20;
	ld.shared.f32 	%f16, [%r24];
	sub.f32 	%f16, %f16, %f15;
	mul.f32 	%f16, %f16, 0f3FB8AA3B;
	ex2.approx.ftz.f32 	%f16, %f16;
	st.shared.f32 	[%r24], %f16;
	add.f32 	%f17, %f17, %f16;
	add.u32 	%r19, %r19, 1;
	bra 	MIX_EXP;
MIX_EXP_DONE:
	setp.ne.u32 	%p4, %r5, 0;
	mov.u32 	%r19, 0;
MIX_NORM:
	setp.ge.u32 	%p3, %r19, %r2;
	@%p3 bra 	MIX_COEF_WAIT;
	shl.b32 	%r20, %r19, 2;
	add.u32 	%r24, %r13, %r20;
	ld.shared.f32 	%f16, [%r24];
	div.rn.f32 	%f16, %f16, %f17;
	add.u32 	%r25, %r14, %r20;
	ld.shared.f32 	%f18, [%r25];
	@%p4 mul.f32 	%f16, %f16, %f18;
	st.shared.f32 	[%r25], %f16;
	add.u32 	%r19, %r19, 1;
	bra 	MIX_NORM;
MIX_COEF_WAIT:
	bar.sync 	0;
	mov.u32 	%r17, %r7;
MIX_OUT:
	setp.ge.u32 	%p2, %r17, %r4;
	@%p2 bra 	MIX_END;
	mul.wide.u32 	%rd9, %r17, 4;
	mov.f32 	%f19, 0f00000000;
	mov.u32 	%r19, 0;
MIX_ACC:
	setp.ge.u32 	%p4, %r19, %r2;
	@%p4 bra 	MIX_ACC_DONE;
	mul.wide.u32 	%rd7, %r19, 4;
	add.s64 	%rd7, %rd6, %rd7;
	ld.global.u32 	%r16, [%rd7];
	mul.wide.u32 	%rd8, %r16, %r4;
	shl.b64 	%rd8, %rd8, 2;
	add.s64 	%rd8, %rd1, %rd8;
	add.s64 	%rd10, %rd8, %rd9;
	ld.global.f32 	%f6, [%rd10];
	shl.b32 	%r20, %r19, 2;
	add.u32 	%r25, %r14, %r20;
	ld.shared.f32 	%f18, [%r25];
	fma.rn.f32 	%f19, %f18, %f6, %f19;
	add.u32 	%r19, %r19, 1;
	bra 	MIX_ACC;
MIX_ACC_DONE:
	add.s64 	%rd12, %rd4, %rd9;
	st.global.f32 	[%rd12], %f19;
	add.u32 	%r17, %r17, %r8;
	bra 	MIX_OUT;
MIX_END:
	ret;
}

// head_rmsnorm_rope_f32(x, out, weight, table, heads, mode, weight_stride, rope_dim, pos, eps,
// clip, tau): the per-head normalizations of a 128-wide head, one block of 128 threads per head
// (thread i owning element i), in this order:
//   mode & 1: RMS norm, v = v / sqrt(sum(v^2) / 128 + eps) (Inkling2's value norm, dspark's
//             Q and K norm);
//   mode & 2: times weight[head * weight_stride + i] (stride 0: one 128 weight for every head,
//             dspark's q_norm and k_norm; stride 128: Inkling2's q_l2_clip_scale [heads, 128]);
//   clip > 0: Inkling2's clipL2 (graph/attention.rs clip_l2_tensors), v = v * min(clip /
//             (sqrt(sum(v^2)) + 1e-6), 1);
//   v = v * tau (Inkling2's log scaling, 1 + alpha ln(max((pos + 1) / floor, 1)), computed by
//             the wrapper in f64: PTX has no exact logarithm and its approximate one is unused; 1 off);
//   rope_dim > 0: NeoX (half-split) rotary embedding of the first rope_dim elements at pos,
//             (a, b) = (v[j], v[j + rope_dim / 2]) -> (a cos - b sin, a sin + b cos), with cos
//             and sin of pos * base^(-2j / rope_dim) read from table[pos][j] (pairs computed on
//             the host in f64; no approximate sine or cosine).
// out may be x (each thread reads its element before any write; the rotation's partner comes
// through shared memory). A block past heads returns at once.
.visible .entry head_rmsnorm_rope_f32(
	.param .u64 hn_x,
	.param .u64 hn_out,
	.param .u64 hn_weight,
	.param .u64 hn_table,
	.param .u32 hn_heads,
	.param .u32 hn_mode,
	.param .u32 hn_weight_stride,
	.param .u32 hn_rope_dim,
	.param .u32 hn_pos,
	.param .f32 hn_eps,
	.param .f32 hn_clip,
	.param .f32 hn_tau
)
{
	.reg .pred 	%p<8>;
	.reg .b32 	%r<28>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<12>;
	.shared .align 4 .f32 hn_part_a[4];
	.shared .align 4 .f32 hn_part_b[4];
	.shared .align 4 .f32 hn_vals[128];

	ld.param.u64 	%rd1, [hn_x];
	ld.param.u64 	%rd2, [hn_out];
	ld.param.u64 	%rd3, [hn_weight];
	ld.param.u64 	%rd4, [hn_table];
	ld.param.u32 	%r1, [hn_heads];
	ld.param.u32 	%r2, [hn_mode];
	ld.param.u32 	%r3, [hn_weight_stride];
	ld.param.u32 	%r4, [hn_rope_dim];
	ld.param.u32 	%r5, [hn_pos];
	ld.param.f32 	%f20, [hn_eps];
	ld.param.f32 	%f21, [hn_clip];
	ld.param.f32 	%f22, [hn_tau];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	mov.u32 	%r6, %ctaid.x;
	setp.ge.u32 	%p1, %r6, %r1;
	@%p1 bra 	HN_END;
	mov.u32 	%r7, %tid.x;
	and.b32 	%r8, %r7, 31;
	shr.u32 	%r9, %r7, 5;
	setp.eq.u32 	%p3, %r8, 0;
	shl.b32 	%r13, %r9, 2;
	shl.b32 	%r10, %r6, 7;
	add.u32 	%r10, %r10, %r7;
	mul.wide.u32 	%rd5, %r10, 4;
	add.s64 	%rd6, %rd1, %rd5;
	ld.global.f32 	%f1, [%rd6];
	and.b32 	%r11, %r2, 1;
	setp.eq.u32 	%p2, %r11, 0;
	@%p2 bra 	HN_NORM_DONE;
	mul.f32 	%f2, %f1, %f1;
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
	mov.u32 	%r12, hn_part_a;
	add.u32 	%r14, %r12, %r13;
	@%p3 st.shared.f32 	[%r14], %f2;
	bar.sync 	0;
	ld.shared.f32 	%f4, [%r12];
	ld.shared.f32 	%f5, [%r12+4];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r12+8];
	add.f32 	%f4, %f4, %f5;
	ld.shared.f32 	%f5, [%r12+12];
	add.f32 	%f4, %f4, %f5;
	div.rn.f32 	%f4, %f4, 0f43000000;
	add.f32 	%f4, %f4, %f20;
	sqrt.rn.f32 	%f4, %f4;
	rcp.rn.f32 	%f4, %f4;
	mul.f32 	%f1, %f1, %f4;
HN_NORM_DONE:
	and.b32 	%r11, %r2, 2;
	setp.eq.u32 	%p2, %r11, 0;
	@%p2 bra 	HN_WEIGHT_DONE;
	mul.lo.u32 	%r15, %r6, %r3;
	add.u32 	%r15, %r15, %r7;
	mul.wide.u32 	%rd7, %r15, 4;
	add.s64 	%rd7, %rd3, %rd7;
	ld.global.f32 	%f6, [%rd7];
	mul.f32 	%f1, %f1, %f6;
HN_WEIGHT_DONE:
	setp.gt.f32 	%p2, %f21, 0f00000000;
	@!%p2 bra 	HN_CLIP_DONE;
	mul.f32 	%f7, %f1, %f1;
	shfl.sync.bfly.b32 	%f3, %f7, 16, 31, -1;
	add.f32 	%f7, %f7, %f3;
	shfl.sync.bfly.b32 	%f3, %f7, 8, 31, -1;
	add.f32 	%f7, %f7, %f3;
	shfl.sync.bfly.b32 	%f3, %f7, 4, 31, -1;
	add.f32 	%f7, %f7, %f3;
	shfl.sync.bfly.b32 	%f3, %f7, 2, 31, -1;
	add.f32 	%f7, %f7, %f3;
	shfl.sync.bfly.b32 	%f3, %f7, 1, 31, -1;
	add.f32 	%f7, %f7, %f3;
	mov.u32 	%r16, hn_part_b;
	add.u32 	%r17, %r16, %r13;
	@%p3 st.shared.f32 	[%r17], %f7;
	bar.sync 	0;
	ld.shared.f32 	%f8, [%r16];
	ld.shared.f32 	%f9, [%r16+4];
	add.f32 	%f8, %f8, %f9;
	ld.shared.f32 	%f9, [%r16+8];
	add.f32 	%f8, %f8, %f9;
	ld.shared.f32 	%f9, [%r16+12];
	add.f32 	%f8, %f8, %f9;
	sqrt.rn.f32 	%f8, %f8;
	add.f32 	%f8, %f8, 0f358637BD;
	div.rn.f32 	%f10, %f21, %f8;
	min.f32 	%f10, %f10, 0f3F800000;
	mul.f32 	%f1, %f1, %f10;
HN_CLIP_DONE:
	mul.f32 	%f1, %f1, %f22;
	setp.eq.u32 	%p2, %r4, 0;
	@%p2 bra 	HN_STORE;
	mov.u32 	%r18, hn_vals;
	shl.b32 	%r19, %r7, 2;
	add.u32 	%r19, %r18, %r19;
	st.shared.f32 	[%r19], %f1;
	bar.sync 	0;
	setp.ge.u32 	%p4, %r7, %r4;
	@%p4 bra 	HN_STORE;
	shr.u32 	%r20, %r4, 1;
	setp.lt.u32 	%p5, %r7, %r20;
	sub.u32 	%r21, %r7, %r20;
	selp.b32 	%r22, %r7, %r21, %p5;
	add.u32 	%r23, %r7, %r20;
	selp.b32 	%r24, %r23, %r21, %p5;
	shl.b32 	%r24, %r24, 2;
	add.u32 	%r24, %r18, %r24;
	ld.shared.f32 	%f11, [%r24];
	mul.wide.u32 	%rd8, %r5, %r20;
	cvt.u64.u32 	%rd9, %r22;
	add.s64 	%rd8, %rd8, %rd9;
	shl.b64 	%rd8, %rd8, 3;
	add.s64 	%rd8, %rd4, %rd8;
	ld.global.v2.f32 	{%f12, %f13}, [%rd8];
	mul.f32 	%f14, %f1, %f12;
	mul.f32 	%f15, %f11, %f13;
	sub.f32 	%f16, %f14, %f15;
	add.f32 	%f17, %f14, %f15;
	selp.f32 	%f1, %f16, %f17, %p5;
HN_STORE:
	add.s64 	%rd10, %rd2, %rd5;
	st.global.f32 	[%rd10], %f1;
HN_END:
	ret;
}

// moe_nvfp4_gemv_f32(packed, scales, gscales, indices, x, y, experts, rows, k, top_k,
// x_stride): Inkling2's routed experts with the choice read on the device, so a MoE layer
// needs no host copy (and a CUDA graph can hold it). Grid (rows, top_k), block 256: block
// (r, s) computes row r of expert e = indices[s] of a stacked NVFP4 bank ([experts, rows, k]:
// packed words [experts, rows, k / 8], E4M3 scales [experts, rows, k / 16], one global scale
// per expert gscales[e]), as nvfp4_e2m1_gemv_f32 does for one matrix: y[s * rows + r] =
// gscales[e] * sum_c e2m1(e, r, c) * e4m3(e, r, c / 16) * x[s * x_stride + c]. x_stride 0
// shares one input (the gate and up projections), k gives each route its own (the down
// projection over the activations). An e past experts writes 0 and reads nothing. A block past
// rows or top_k returns at once; offsets into the bank are 64-bit.
.visible .entry moe_nvfp4_gemv_f32(
	.param .u64 mf_packed,
	.param .u64 mf_scales,
	.param .u64 mf_gscales,
	.param .u64 mf_indices,
	.param .u64 mf_x,
	.param .u64 mf_y,
	.param .u32 mf_experts,
	.param .u32 mf_rows,
	.param .u32 mf_k,
	.param .u32 mf_top_k,
	.param .u32 mf_x_stride
)
{
	.reg .pred 	%p<4>;
	.reg .b16 	%rs<4>;
	.reg .b32 	%r<40>;
	.reg .f32 	%f<24>;
	.reg .b64 	%rd<32>;
	.shared .align 4 .f32 mf_part[32];

	ld.param.u64 	%rd1, [mf_packed];
	ld.param.u64 	%rd2, [mf_scales];
	ld.param.u64 	%rd3, [mf_gscales];
	ld.param.u64 	%rd4, [mf_indices];
	ld.param.u64 	%rd5, [mf_x];
	ld.param.u64 	%rd6, [mf_y];
	ld.param.u32 	%r1, [mf_experts];
	ld.param.u32 	%r2, [mf_rows];
	ld.param.u32 	%r3, [mf_k];
	ld.param.u32 	%r30, [mf_top_k];
	ld.param.u32 	%r31, [mf_x_stride];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	cvta.to.global.u64 	%rd6, %rd6;
	mov.u32 	%r4, %ctaid.x;
	setp.ge.u32 	%p1, %r4, %r2;
	@%p1 bra 	MF_END;
	mov.u32 	%r32, %ctaid.y;
	setp.ge.u32 	%p1, %r32, %r30;
	@%p1 bra 	MF_END;
	mov.u32 	%r5, %tid.x;
	mov.u32 	%r6, %ntid.x;
	mul.wide.u32 	%rd7, %r32, 4;
	add.s64 	%rd7, %rd4, %rd7;
	ld.global.u32 	%r33, [%rd7];
	mad.lo.u32 	%r34, %r32, %r2, %r4;
	mul.wide.u32 	%rd8, %r34, 4;
	add.s64 	%rd8, %rd6, %rd8;
	setp.ge.u32 	%p1, %r33, %r1;
	@%p1 bra 	MF_ZERO;
	mul.wide.u32 	%rd9, %r33, %r2;
	cvt.u64.u32 	%rd10, %r4;
	add.s64 	%rd9, %rd9, %rd10;
	shr.u32 	%r7, %r3, 3;
	cvt.u64.u32 	%rd11, %r7;
	mul.lo.u64 	%rd12, %rd9, %rd11;
	shl.b64 	%rd12, %rd12, 2;
	add.s64 	%rd13, %rd1, %rd12;
	shr.u32 	%r8, %r3, 4;
	cvt.u64.u32 	%rd14, %r8;
	mul.lo.u64 	%rd15, %rd9, %rd14;
	add.s64 	%rd16, %rd2, %rd15;
	mul.wide.u32 	%rd17, %r32, %r31;
	shl.b64 	%rd17, %rd17, 2;
	add.s64 	%rd18, %rd5, %rd17;
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r9, %r5;
MF_LOOP:
	setp.ge.u32 	%p1, %r9, %r7;
	@%p1 bra 	MF_DONE;
	mul.wide.u32 	%rd19, %r9, 4;
	add.s64 	%rd20, %rd13, %rd19;
	ld.global.u32 	%r10, [%rd20];
	shr.u32 	%r11, %r9, 1;
	cvt.u64.u32 	%rd21, %r11;
	add.s64 	%rd22, %rd16, %rd21;
	ld.global.u8 	%rs1, [%rd22];
	cvt.u32.u16 	%r12, %rs1;
	and.b32 	%r12, %r12, 255;
	and.b32 	%r20, %r12, 127;
	and.b32 	%r21, %r12, 128;
	shl.b32 	%r21, %r21, 8;
	shl.b32 	%r22, %r20, 7;
	or.b32 	%r22, %r22, %r21;
	or.b32 	%r23, %r21, 32256;
	setp.eq.u32 	%p2, %r20, 127;
	selp.b32 	%r22, %r23, %r22, %p2;
	cvt.u16.u32 	%rs3, %r22;
	cvt.f32.f16 	%f2, %rs3;
	mul.f32 	%f2, %f2, 0f43800000;
	mul.wide.u32 	%rd23, %r9, 32;
	add.s64 	%rd24, %rd18, %rd23;
	ld.global.v4.f32 	{%f4, %f5, %f6, %f7}, [%rd24];
	ld.global.v4.f32 	{%f8, %f9, %f10, %f11}, [%rd24+16];
	mov.f32 	%f12, 0f00000000;
	bfe.u32 	%r13, %r10, 0, 4;
	and.b32 	%r14, %r13, 8;
	shl.b32 	%r14, %r14, 12;
	and.b32 	%r15, %r13, 7;
	shl.b32 	%r15, %r15, 9;
	or.b32 	%r14, %r14, %r15;
	cvt.u16.u32 	%rs2, %r14;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f4, %f12;
	bfe.u32 	%r13, %r10, 4, 4;
	and.b32 	%r14, %r13, 8;
	shl.b32 	%r14, %r14, 12;
	and.b32 	%r15, %r13, 7;
	shl.b32 	%r15, %r15, 9;
	or.b32 	%r14, %r14, %r15;
	cvt.u16.u32 	%rs2, %r14;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f5, %f12;
	bfe.u32 	%r13, %r10, 8, 4;
	and.b32 	%r14, %r13, 8;
	shl.b32 	%r14, %r14, 12;
	and.b32 	%r15, %r13, 7;
	shl.b32 	%r15, %r15, 9;
	or.b32 	%r14, %r14, %r15;
	cvt.u16.u32 	%rs2, %r14;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f6, %f12;
	bfe.u32 	%r13, %r10, 12, 4;
	and.b32 	%r14, %r13, 8;
	shl.b32 	%r14, %r14, 12;
	and.b32 	%r15, %r13, 7;
	shl.b32 	%r15, %r15, 9;
	or.b32 	%r14, %r14, %r15;
	cvt.u16.u32 	%rs2, %r14;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f7, %f12;
	bfe.u32 	%r13, %r10, 16, 4;
	and.b32 	%r14, %r13, 8;
	shl.b32 	%r14, %r14, 12;
	and.b32 	%r15, %r13, 7;
	shl.b32 	%r15, %r15, 9;
	or.b32 	%r14, %r14, %r15;
	cvt.u16.u32 	%rs2, %r14;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f8, %f12;
	bfe.u32 	%r13, %r10, 20, 4;
	and.b32 	%r14, %r13, 8;
	shl.b32 	%r14, %r14, 12;
	and.b32 	%r15, %r13, 7;
	shl.b32 	%r15, %r15, 9;
	or.b32 	%r14, %r14, %r15;
	cvt.u16.u32 	%rs2, %r14;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f9, %f12;
	bfe.u32 	%r13, %r10, 24, 4;
	and.b32 	%r14, %r13, 8;
	shl.b32 	%r14, %r14, 12;
	and.b32 	%r15, %r13, 7;
	shl.b32 	%r15, %r15, 9;
	or.b32 	%r14, %r14, %r15;
	cvt.u16.u32 	%rs2, %r14;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f10, %f12;
	bfe.u32 	%r13, %r10, 28, 4;
	and.b32 	%r14, %r13, 8;
	shl.b32 	%r14, %r14, 12;
	and.b32 	%r15, %r13, 7;
	shl.b32 	%r15, %r15, 9;
	or.b32 	%r14, %r14, %r15;
	cvt.u16.u32 	%rs2, %r14;
	cvt.f32.f16 	%f13, %rs2;
	mul.f32 	%f13, %f13, 0f46800000;
	fma.rn.f32 	%f12, %f13, %f11, %f12;
	fma.rn.f32 	%f1, %f12, %f2, %f1;
	add.u32 	%r9, %r9, %r6;
	bra 	MF_LOOP;
MF_DONE:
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
	and.b32 	%r24, %r5, 31;
	shr.u32 	%r25, %r5, 5;
	mov.u32 	%r26, mf_part;
	shl.b32 	%r27, %r25, 2;
	add.u32 	%r27, %r26, %r27;
	setp.eq.u32 	%p2, %r24, 0;
	@%p2 st.shared.f32 	[%r27], %f1;
	bar.sync 	0;
	setp.ne.u32 	%p2, %r25, 0;
	@%p2 bra 	MF_WAIT;
	add.u32 	%r28, %r6, 31;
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
MF_WAIT:
	bar.sync 	0;
	setp.ne.u32 	%p1, %r5, 0;
	@%p1 bra 	MF_END;
	ld.shared.f32 	%f16, [%r26];
	mul.wide.u32 	%rd25, %r33, 4;
	add.s64 	%rd25, %rd3, %rd25;
	ld.global.f32 	%f17, [%rd25];
	mul.f32 	%f16, %f16, %f17;
	st.global.f32 	[%rd8], %f16;
	bra 	MF_END;
MF_ZERO:
	setp.ne.u32 	%p1, %r5, 0;
	@%p1 bra 	MF_END;
	mov.f32 	%f18, 0f00000000;
	st.global.f32 	[%rd8], %f18;
MF_END:
	ret;
}

// moe_weighted_accum_f32(down, weights, out, top_k, n): the routed experts' sum,
// out[j] = sum_s weights[s] * down[s * n + j] in route order (fma from 0), the weights read
// on the device (the router's). One thread per element (block 256).
.visible .entry moe_weighted_accum_f32(
	.param .u64 mw_down,
	.param .u64 mw_weights,
	.param .u64 mw_out,
	.param .u32 mw_top_k,
	.param .u32 mw_n
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<12>;
	.reg .f32 	%f<6>;
	.reg .b64 	%rd<12>;

	ld.param.u64 	%rd1, [mw_down];
	ld.param.u64 	%rd2, [mw_weights];
	ld.param.u64 	%rd3, [mw_out];
	ld.param.u32 	%r1, [mw_top_k];
	ld.param.u32 	%r2, [mw_n];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.u32 	%r6, %r3, %r4, %r5;
	setp.ge.u32 	%p1, %r6, %r2;
	@%p1 bra 	MW_END;
	cvt.u64.u32 	%rd4, %r6;
	mov.f32 	%f1, 0f00000000;
	mov.u32 	%r7, 0;
MW_LOOP:
	setp.ge.u32 	%p2, %r7, %r1;
	@%p2 bra 	MW_DONE;
	mul.wide.u32 	%rd5, %r7, 4;
	add.s64 	%rd6, %rd2, %rd5;
	ld.global.f32 	%f2, [%rd6];
	mul.wide.u32 	%rd7, %r7, %r2;
	add.s64 	%rd7, %rd7, %rd4;
	shl.b64 	%rd7, %rd7, 2;
	add.s64 	%rd8, %rd1, %rd7;
	ld.global.f32 	%f3, [%rd8];
	fma.rn.f32 	%f1, %f2, %f3, %f1;
	add.u32 	%r7, %r7, 1;
	bra 	MW_LOOP;
MW_DONE:
	shl.b64 	%rd9, %rd4, 2;
	add.s64 	%rd10, %rd3, %rd9;
	st.global.f32 	[%rd10], %f1;
MW_END:
	ret;
}

// swiglu_f32(gate, up, out, n, sigmoid_only): out = silu(gate) * up, silu(g) = g / (1 + e^-g)
// (dspark's feed-forward, decode/draft.rs swiglu); with sigmoid_only, out = up / (1 + e^-g),
// that is sigmoid(gate) * up (Inkling2's gateAttention, graph/attention.rs gate_attention).
// e^-g as ex2(-g log2 e) and one div.rn: an e^-g that overflows gives g / inf = 0. One thread
// per element (block 256).
.visible .entry swiglu_f32(
	.param .u64 sw_gate,
	.param .u64 sw_up,
	.param .u64 sw_out,
	.param .u32 sw_n,
	.param .u32 sw_sigmoid_only
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<8>;
	.reg .f32 	%f<10>;
	.reg .b64 	%rd<10>;

	ld.param.u64 	%rd1, [sw_gate];
	ld.param.u64 	%rd2, [sw_up];
	ld.param.u64 	%rd3, [sw_out];
	ld.param.u32 	%r1, [sw_n];
	ld.param.u32 	%r2, [sw_sigmoid_only];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.u32 	%r6, %r3, %r4, %r5;
	setp.ge.u32 	%p1, %r6, %r1;
	@%p1 bra 	SW_END;
	mul.wide.u32 	%rd4, %r6, 4;
	add.s64 	%rd5, %rd1, %rd4;
	ld.global.f32 	%f1, [%rd5];
	add.s64 	%rd6, %rd2, %rd4;
	ld.global.f32 	%f2, [%rd6];
	mul.f32 	%f3, %f1, 0fBFB8AA3B;
	ex2.approx.ftz.f32 	%f4, %f3;
	add.f32 	%f5, %f4, 0f3F800000;
	setp.ne.u32 	%p2, %r2, 0;
	selp.f32 	%f6, 0f3F800000, %f1, %p2;
	div.rn.f32 	%f7, %f6, %f5;
	mul.f32 	%f8, %f7, %f2;
	add.s64 	%rd7, %rd3, %rd4;
	st.global.f32 	[%rd7], %f8;
SW_END:
	ret;
}

// logit_softcap_argmax_f32(logits, best_id, best_logit, n, cap): Inkling2's final logit soft
// cap in place (graph/experts.rs softcap_owned: cap * tanh(x / cap) for cap > 0) and the greedy
// choice. tanh(u) = (e^(2u) - 1) / (e^(2u) + 1) with e^(2u) as ex2(2u log2 e) and div.rn, for
// |u| <= 10; past 10 it is +-1 exactly (tanh(10) rounds to 1 in f32), so nothing overflows and
// no approximate tanh is used. The argmax ranks a NaN as -inf and breaks ties to the lower index:
// best_id[0] and best_logit[0] (the capped value). One block of 256 threads (grid 1); a block
// past the first returns at once.
.visible .entry logit_softcap_argmax_f32(
	.param .u64 lc_logits,
	.param .u64 lc_best_id,
	.param .u64 lc_best_logit,
	.param .u32 lc_n,
	.param .f32 lc_cap
)
{
	.reg .pred 	%p<10>;
	.reg .b32 	%r<24>;
	.reg .f32 	%f<16>;
	.reg .b64 	%rd<10>;
	.shared .align 4 .f32 lc_val[32];
	.shared .align 4 .u32 lc_idx[32];

	ld.param.u64 	%rd1, [lc_logits];
	ld.param.u64 	%rd2, [lc_best_id];
	ld.param.u64 	%rd3, [lc_best_logit];
	ld.param.u32 	%r1, [lc_n];
	ld.param.f32 	%f1, [lc_cap];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	mov.u32 	%r2, %ctaid.x;
	setp.ne.u32 	%p1, %r2, 0;
	@%p1 bra 	LC_END;
	mov.u32 	%r3, %tid.x;
	mov.u32 	%r4, %ntid.x;
	setp.gt.f32 	%p2, %f1, 0f00000000;
	mov.f32 	%f2, 0fFF800000;
	mov.u32 	%r5, 0xFFFFFFFF;
	mov.u32 	%r6, %r3;
LC_LOOP:
	setp.ge.u32 	%p1, %r6, %r1;
	@%p1 bra 	LC_LOOP_DONE;
	mul.wide.u32 	%rd4, %r6, 4;
	add.s64 	%rd5, %rd1, %rd4;
	ld.global.f32 	%f3, [%rd5];
	@!%p2 bra 	LC_RANK;
	div.rn.f32 	%f4, %f3, %f1;
	abs.f32 	%f5, %f4;
	setp.gt.f32 	%p3, %f5, 0f41200000;
	@%p3 bra 	LC_BIG;
	mul.f32 	%f6, %f4, 0f4038AA3B;
	ex2.approx.ftz.f32 	%f6, %f6;
	sub.f32 	%f7, %f6, 0f3F800000;
	add.f32 	%f8, %f6, 0f3F800000;
	div.rn.f32 	%f9, %f7, %f8;
	bra 	LC_APPLY;
LC_BIG:
	mov.b32 	%r7, %f4;
	and.b32 	%r7, %r7, 0x80000000;
	or.b32 	%r7, %r7, 0x3F800000;
	mov.b32 	%f9, %r7;
LC_APPLY:
	mul.f32 	%f3, %f9, %f1;
	st.global.f32 	[%rd5], %f3;
LC_RANK:
	setp.nan.f32 	%p4, %f3, %f3;
	selp.f32 	%f10, 0fFF800000, %f3, %p4;
	setp.gt.f32 	%p5, %f10, %f2;
	setp.eq.f32 	%p6, %f10, %f2;
	setp.lt.u32 	%p7, %r6, %r5;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f2, %f10;
	@%p5 mov.u32 	%r5, %r6;
	add.u32 	%r6, %r6, %r4;
	bra 	LC_LOOP;
LC_LOOP_DONE:
	shfl.sync.bfly.b32 	%f11, %f2, 16, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r5, 16, 31, -1;
	setp.gt.f32 	%p5, %f11, %f2;
	setp.eq.f32 	%p6, %f11, %f2;
	setp.lt.u32 	%p7, %r8, %r5;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f2, %f11;
	@%p5 mov.u32 	%r5, %r8;
	shfl.sync.bfly.b32 	%f11, %f2, 8, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r5, 8, 31, -1;
	setp.gt.f32 	%p5, %f11, %f2;
	setp.eq.f32 	%p6, %f11, %f2;
	setp.lt.u32 	%p7, %r8, %r5;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f2, %f11;
	@%p5 mov.u32 	%r5, %r8;
	shfl.sync.bfly.b32 	%f11, %f2, 4, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r5, 4, 31, -1;
	setp.gt.f32 	%p5, %f11, %f2;
	setp.eq.f32 	%p6, %f11, %f2;
	setp.lt.u32 	%p7, %r8, %r5;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f2, %f11;
	@%p5 mov.u32 	%r5, %r8;
	shfl.sync.bfly.b32 	%f11, %f2, 2, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r5, 2, 31, -1;
	setp.gt.f32 	%p5, %f11, %f2;
	setp.eq.f32 	%p6, %f11, %f2;
	setp.lt.u32 	%p7, %r8, %r5;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f2, %f11;
	@%p5 mov.u32 	%r5, %r8;
	shfl.sync.bfly.b32 	%f11, %f2, 1, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r5, 1, 31, -1;
	setp.gt.f32 	%p5, %f11, %f2;
	setp.eq.f32 	%p6, %f11, %f2;
	setp.lt.u32 	%p7, %r8, %r5;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f2, %f11;
	@%p5 mov.u32 	%r5, %r8;
	and.b32 	%r9, %r3, 31;
	shr.u32 	%r10, %r3, 5;
	mov.u32 	%r11, lc_val;
	mov.u32 	%r12, lc_idx;
	shl.b32 	%r13, %r10, 2;
	add.u32 	%r14, %r11, %r13;
	add.u32 	%r15, %r12, %r13;
	setp.eq.u32 	%p8, %r9, 0;
	@%p8 st.shared.f32 	[%r14], %f2;
	@%p8 st.shared.u32 	[%r15], %r5;
	bar.sync 	0;
	setp.ne.u32 	%p1, %r10, 0;
	@%p1 bra 	LC_END;
	add.u32 	%r16, %r4, 31;
	shr.u32 	%r16, %r16, 5;
	setp.lt.u32 	%p9, %r9, %r16;
	shl.b32 	%r17, %r9, 2;
	add.u32 	%r18, %r11, %r17;
	add.u32 	%r19, %r12, %r17;
	mov.f32 	%f2, 0fFF800000;
	mov.u32 	%r5, 0xFFFFFFFF;
	@%p9 ld.shared.f32 	%f2, [%r18];
	@%p9 ld.shared.u32 	%r5, [%r19];
	shfl.sync.bfly.b32 	%f11, %f2, 16, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r5, 16, 31, -1;
	setp.gt.f32 	%p5, %f11, %f2;
	setp.eq.f32 	%p6, %f11, %f2;
	setp.lt.u32 	%p7, %r8, %r5;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f2, %f11;
	@%p5 mov.u32 	%r5, %r8;
	shfl.sync.bfly.b32 	%f11, %f2, 8, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r5, 8, 31, -1;
	setp.gt.f32 	%p5, %f11, %f2;
	setp.eq.f32 	%p6, %f11, %f2;
	setp.lt.u32 	%p7, %r8, %r5;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f2, %f11;
	@%p5 mov.u32 	%r5, %r8;
	shfl.sync.bfly.b32 	%f11, %f2, 4, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r5, 4, 31, -1;
	setp.gt.f32 	%p5, %f11, %f2;
	setp.eq.f32 	%p6, %f11, %f2;
	setp.lt.u32 	%p7, %r8, %r5;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f2, %f11;
	@%p5 mov.u32 	%r5, %r8;
	shfl.sync.bfly.b32 	%f11, %f2, 2, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r5, 2, 31, -1;
	setp.gt.f32 	%p5, %f11, %f2;
	setp.eq.f32 	%p6, %f11, %f2;
	setp.lt.u32 	%p7, %r8, %r5;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f2, %f11;
	@%p5 mov.u32 	%r5, %r8;
	shfl.sync.bfly.b32 	%f11, %f2, 1, 31, -1;
	shfl.sync.bfly.b32 	%r8, %r5, 1, 31, -1;
	setp.gt.f32 	%p5, %f11, %f2;
	setp.eq.f32 	%p6, %f11, %f2;
	setp.lt.u32 	%p7, %r8, %r5;
	and.pred 	%p6, %p6, %p7;
	or.pred 	%p5, %p5, %p6;
	@%p5 mov.f32 	%f2, %f11;
	@%p5 mov.u32 	%r5, %r8;
	setp.ne.u32 	%p1, %r9, 0;
	@%p1 bra 	LC_END;
	st.global.u32 	[%rd2], %r5;
	st.global.f32 	[%rd3], %f2;
LC_END:
	ret;
}

// row_copy_f32(src, dst, n, src_row, dst_row): dst[dst_row * n + i] = src[src_row * n + i],
// a bit-exact copy of one n-float row between two buffers (the residual history's rows, a
// message gate's paired input). Offsets are 64-bit. One thread per element (block 256).
.visible .entry row_copy_f32(
	.param .u64 rc_src,
	.param .u64 rc_dst,
	.param .u32 rc_n,
	.param .u32 rc_src_row,
	.param .u32 rc_dst_row
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<10>;
	.reg .b64 	%rd<12>;

	ld.param.u64 	%rd1, [rc_src];
	ld.param.u64 	%rd2, [rc_dst];
	ld.param.u32 	%r1, [rc_n];
	ld.param.u32 	%r2, [rc_src_row];
	ld.param.u32 	%r3, [rc_dst_row];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	mov.u32 	%r4, %ctaid.x;
	mov.u32 	%r5, %ntid.x;
	mov.u32 	%r6, %tid.x;
	mad.lo.u32 	%r7, %r4, %r5, %r6;
	setp.ge.u32 	%p1, %r7, %r1;
	@%p1 bra 	RC_END;
	cvt.u64.u32 	%rd3, %r7;
	mul.wide.u32 	%rd4, %r2, %r1;
	add.s64 	%rd4, %rd4, %rd3;
	shl.b64 	%rd4, %rd4, 2;
	add.s64 	%rd5, %rd1, %rd4;
	ld.global.b32 	%r8, [%rd5];
	mul.wide.u32 	%rd6, %r3, %r1;
	add.s64 	%rd6, %rd6, %rd3;
	shl.b64 	%rd6, %rd6, 2;
	add.s64 	%rd7, %rd2, %rd6;
	st.global.b32 	[%rd7], %r8;
RC_END:
	ret;
}

// message_gate_f32(input, message, gain, forget, out, n): the loop controller's gate (Go
// messageGate.apply, graph/residual.rs MessageGate::apply, its last line): out = input * (1 -
// tanh(forget)) + message * tanh(gain), over the gate's two expansion projections. tanh as in
// logit_softcap_argmax_f32: (e^(2v) - 1) / (e^(2v) + 1) for |v| <= 10, +-1 past it. One thread
// per element (block 256); out may be input.
.visible .entry message_gate_f32(
	.param .u64 mg_input,
	.param .u64 mg_message,
	.param .u64 mg_gain,
	.param .u64 mg_forget,
	.param .u64 mg_out,
	.param .u32 mg_n
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<10>;
	.reg .f32 	%f<20>;
	.reg .b64 	%rd<14>;

	ld.param.u64 	%rd1, [mg_input];
	ld.param.u64 	%rd2, [mg_message];
	ld.param.u64 	%rd3, [mg_gain];
	ld.param.u64 	%rd4, [mg_forget];
	ld.param.u64 	%rd5, [mg_out];
	ld.param.u32 	%r1, [mg_n];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	cvta.to.global.u64 	%rd5, %rd5;
	mov.u32 	%r2, %ctaid.x;
	mov.u32 	%r3, %ntid.x;
	mov.u32 	%r4, %tid.x;
	mad.lo.u32 	%r5, %r2, %r3, %r4;
	setp.ge.u32 	%p1, %r5, %r1;
	@%p1 bra 	MG_END;
	mul.wide.u32 	%rd6, %r5, 4;
	add.s64 	%rd7, %rd1, %rd6;
	ld.global.f32 	%f1, [%rd7];
	add.s64 	%rd8, %rd2, %rd6;
	ld.global.f32 	%f2, [%rd8];
	add.s64 	%rd9, %rd3, %rd6;
	ld.global.f32 	%f3, [%rd9];
	add.s64 	%rd10, %rd4, %rd6;
	ld.global.f32 	%f4, [%rd10];
	abs.f32 	%f5, %f3;
	setp.gt.f32 	%p2, %f5, 0f41200000;
	mul.f32 	%f6, %f3, 0f4038AA3B;
	ex2.approx.ftz.f32 	%f6, %f6;
	sub.f32 	%f7, %f6, 0f3F800000;
	add.f32 	%f8, %f6, 0f3F800000;
	div.rn.f32 	%f9, %f7, %f8;
	mov.b32 	%r6, %f3;
	and.b32 	%r6, %r6, 0x80000000;
	or.b32 	%r6, %r6, 0x3F800000;
	mov.b32 	%f10, %r6;
	selp.f32 	%f9, %f10, %f9, %p2;
	abs.f32 	%f11, %f4;
	setp.gt.f32 	%p3, %f11, 0f41200000;
	mul.f32 	%f12, %f4, 0f4038AA3B;
	ex2.approx.ftz.f32 	%f12, %f12;
	sub.f32 	%f13, %f12, 0f3F800000;
	add.f32 	%f14, %f12, 0f3F800000;
	div.rn.f32 	%f15, %f13, %f14;
	mov.b32 	%r7, %f4;
	and.b32 	%r7, %r7, 0x80000000;
	or.b32 	%r7, %r7, 0x3F800000;
	mov.b32 	%f16, %r7;
	selp.f32 	%f15, %f16, %f15, %p3;
	sub.f32 	%f17, 0f3F800000, %f15;
	mul.f32 	%f18, %f1, %f17;
	fma.rn.f32 	%f19, %f2, %f9, %f18;
	add.s64 	%rd11, %rd5, %rd6;
	st.global.f32 	[%rd11], %f19;
MG_END:
	ret;
}

// rel_clip_table_f32(r, scale, proj, out, heads, d_rel, range, clip, tau): Inkling2's relative
// position table (graph/attention.rs SelfAttention::forward): per head, v = r[head] * scale[head]
// (wr_du's output [heads, d_rel] times rel_l2_clip_scale [heads, d_rel]), clipL2'd as
// head_rmsnorm_rope_f32 does (clip > 0: v * min(clip / (sqrt(sum(v^2)) + 1e-6), 1)), times tau
// (the global layers' log scaling, 1 otherwise), then out[head * range + d] = sum_j v[j] *
// proj[j * range + d] (rel_logits_proj.proj [d_rel, range]), fma from 0 in j order. One block
// per head (block 256): each thread sums the head's d_rel squares itself (d_rel is small), then
// the threads stride over d. A block past heads returns at once.
.visible .entry rel_clip_table_f32(
	.param .u64 rt_r,
	.param .u64 rt_scale,
	.param .u64 rt_proj,
	.param .u64 rt_out,
	.param .u32 rt_heads,
	.param .u32 rt_d_rel,
	.param .u32 rt_range,
	.param .f32 rt_clip,
	.param .f32 rt_tau
)
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<12>;
	.reg .f32 	%f<12>;
	.reg .b64 	%rd<16>;

	ld.param.u64 	%rd1, [rt_r];
	ld.param.u64 	%rd2, [rt_scale];
	ld.param.u64 	%rd3, [rt_proj];
	ld.param.u64 	%rd4, [rt_out];
	ld.param.u32 	%r1, [rt_heads];
	ld.param.u32 	%r2, [rt_d_rel];
	ld.param.u32 	%r3, [rt_range];
	ld.param.f32 	%f1, [rt_clip];
	ld.param.f32 	%f2, [rt_tau];
	cvta.to.global.u64 	%rd1, %rd1;
	cvta.to.global.u64 	%rd2, %rd2;
	cvta.to.global.u64 	%rd3, %rd3;
	cvta.to.global.u64 	%rd4, %rd4;
	mov.u32 	%r4, %ctaid.x;
	setp.ge.u32 	%p1, %r4, %r1;
	@%p1 bra 	RT_END;
	mov.u32 	%r5, %tid.x;
	mov.u32 	%r6, %ntid.x;
	mul.wide.u32 	%rd5, %r4, %r2;
	shl.b64 	%rd5, %rd5, 2;
	add.s64 	%rd6, %rd1, %rd5;
	add.s64 	%rd7, %rd2, %rd5;
	mov.f32 	%f3, 0f00000000;
	mov.u32 	%r7, 0;
RT_NORM:
	setp.ge.u32 	%p2, %r7, %r2;
	@%p2 bra 	RT_NORM_DONE;
	mul.wide.u32 	%rd8, %r7, 4;
	add.s64 	%rd9, %rd6, %rd8;
	ld.global.f32 	%f4, [%rd9];
	add.s64 	%rd10, %rd7, %rd8;
	ld.global.f32 	%f5, [%rd10];
	mul.f32 	%f4, %f4, %f5;
	fma.rn.f32 	%f3, %f4, %f4, %f3;
	add.u32 	%r7, %r7, 1;
	bra 	RT_NORM;
RT_NORM_DONE:
	mov.f32 	%f6, 0f3F800000;
	setp.gt.f32 	%p3, %f1, 0f00000000;
	@!%p3 bra 	RT_FACTOR;
	sqrt.rn.f32 	%f3, %f3;
	add.f32 	%f3, %f3, 0f358637BD;
	div.rn.f32 	%f6, %f1, %f3;
	min.f32 	%f6, %f6, 0f3F800000;
RT_FACTOR:
	mul.wide.u32 	%rd11, %r4, %r3;
	shl.b64 	%rd11, %rd11, 2;
	add.s64 	%rd11, %rd4, %rd11;
	mov.u32 	%r8, %r5;
RT_LOOP:
	setp.ge.u32 	%p2, %r8, %r3;
	@%p2 bra 	RT_END;
	mov.f32 	%f7, 0f00000000;
	mov.u32 	%r7, 0;
RT_SUM:
	setp.ge.u32 	%p1, %r7, %r2;
	@%p1 bra 	RT_STORE;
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
	bra 	RT_SUM;
RT_STORE:
	mul.wide.u32 	%rd14, %r8, 4;
	add.s64 	%rd14, %rd11, %rd14;
	st.global.f32 	[%rd14], %f7;
	add.u32 	%r8, %r8, %r6;
	bra 	RT_LOOP;
RT_END:
	ret;
}
";
