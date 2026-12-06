//! Direct PTX (ISA 7.8, `sm_80`) kernels for Ternary-Bonsai-2.5-27B
//! (`qwen35` hybrid GDN + Output-Gated Full Attention + Q4_0 KV Cache + MTP).
//!
//! Entries (11):
//! 1. `bonsai_embed_ptq1_f32`          — GPU `PTQ1_0` token embedding lookup (`B` tokens)
//! 2. `bonsai_f32_gemv_b_f32`          — batched `F32` GEMV (`B=1..4`) for `ssm_alpha`/`ssm_beta`
//! 3. `bonsai_gdn_decay_gate_f32`      — `decay = exp(ssm_a * softplus(alpha + dt_bias))`, `beta = sigmoid(beta_raw)`
//! 4. `bonsai_gdn_step_tiled_f32`      — Qwen3.5 tiled GDN recurrence (`hk = hv % nk`)
//! 5. `bonsai_q_split_norm_rope_f32`   — fused Q/gate split + per-head RMSNorm + partial NeoX RoPE (f64 reduced)
//! 6. `bonsai_kv_norm_rope_q4_write_f32` — K RMSNorm + partial NeoX RoPE + direct warp `Q4_0` KV cache store
//! 7. `bonsai_gqa_q4_splitk_f32`       — split-K FlashDecoding directly over `Q4_0` KV cache (`B=1..4`, causal)
//! 8. `bonsai_gqa_combine_gate_f32`    — log-sum-exp split-K merge fused with `* sigmoid(gate)`
//! 9. `bonsai_mtp_concat_norm_f32`     — fused `[RMSNorm(embd, enorm), RMSNorm(h_prev, hnorm)]`
//! 10. `bonsai_argmax_stage1_f32`      — block-level argmax over vocab (`B` rows)
//! 11. `bonsai_argmax_stage2_f32`      — final argmax reduction (`B` token IDs)
//! 20. `bonsai_gqa_combine_gate_v2_f32` — split merge for (21): `m`/`l` staged in shared memory, four partials
//!     per step, fused with `* sigmoid(gate)`
//! 21. `bonsai_gqa_q4_tc_f32`         — tensor-core split-K decoding (f16 `mma.m16n8k16`, f32 sums) with
//!     batch-invariant splits: 32-key chunks dealt round-robin by absolute position
//! 22. `bonsai_map_tok_u32`           — `tok[0] = table[tok[0]]` (a shortlist argmax to its token id)
//! 23. `bonsai_take_max_f32`          — records each row's argmax logit and id, then spends it, so
//!     repeated argmax passes list a row's largest logits for sampling
#![forbid(unsafe_code)]

use std::ffi::CStr;

/// Full PTX ISA 7.8 module source for Bonsai 2.5 attention, GDN, KV, and MTP kernels.
pub const TEXT: &CStr = c"
.version 7.8
.target sm_80
.address_size 64

// ============================================================================
// 1. bonsai_embed_ptq1_f32(w_ptq1, tok_ids, out, hidden, batch)
//    grid = (hidden / 128, batch, 1), block = (128, 1, 1)
// ============================================================================
.visible .entry bonsai_embed_ptq1_f32(
	.param .u64 p_w,
	.param .u64 p_tok,
	.param .u64 p_out,
	.param .u32 p_hidden,
	.param .u32 p_batch
)
{
	.reg .pred %p<6>;
	.reg .b16 %h<2>;
	.reg .b32 %r<24>;
	.reg .b64 %rd<12>;
	.reg .f32 %f<6>;

	ld.param.u64 %rd1, [p_w];
	ld.param.u64 %rd2, [p_tok];
	ld.param.u64 %rd3, [p_out];
	ld.param.u32 %r1, [p_hidden];
	ld.param.u32 %r2, [p_batch];

	mov.u32 %r3, %ctaid.x;   // blk_idx (0..hidden/128)
	mov.u32 %r4, %ctaid.y;   // b (0..batch)
	mov.u32 %r5, %tid.x;     // tid (0..127)
	setp.ge.u32 %p1, %r4, %r2;
	@%p1 bra L_emb_done;

	// tok_id = tok_ids[b]
	mul.wide.u32 %rd4, %r4, 4;
	add.u64 %rd5, %rd2, %rd4;
	ld.global.u32 %r6, [%rd5];

	// n_blocks = hidden >> 7
	shr.u32 %r7, %r1, 7;
	// global block index = tok_id * n_blocks + blk_idx
	mul.wide.u32 %rd6, %r6, %r7;
	cvt.u64.u32 %rd7, %r3;
	add.u64 %rd6, %rd6, %rd7;
	mul.lo.u64 %rd6, %rd6, 28;
	add.u64 %rd8, %rd1, %rd6; // blk_ptr

	// d = f16_to_f32(*(u16*)(blk_ptr + 26))
	ld.global.u16 %h0, [%rd8 + 26];
	cvt.f32.f16 %f0, %h0;

	// Map tid (0..127) -> (byte_off, n)
	setp.lt.u32 %p2, %r5, 80;
	@%p2 bra L_emb_s0;
	setp.lt.u32 %p3, %r5, 120;
	@%p3 bra L_emb_s1;
	// tail: 120..127
	sub.u32 %r8, %r5, 120;
	shr.u32 %r9, %r8, 1;      // n = 0..3
	and.b32 %r10, %r8, 1;     // m = 0..1
	add.u32 %r11, %r10, 24;   // byte_off
	bra L_emb_decode;

L_emb_s0:
	shr.u32 %r9, %r5, 4;      // n = 0..4
	and.b32 %r11, %r5, 15;    // byte_off = 0..15
	bra L_emb_decode;

L_emb_s1:
	sub.u32 %r8, %r5, 80;
	shr.u32 %r9, %r8, 3;      // n = 0..4
	and.b32 %r10, %r8, 7;     // m = 0..7
	add.u32 %r11, %r10, 16;   // byte_off = 16..23

L_emb_decode:
	// pow3 = 1, 3, 9, 27, 81 via loop over n (at most 4 iters)
	mov.u32 %r12, 1;
	mov.u32 %r13, 0;
L_emb_pow:
	setp.ge.u32 %p4, %r13, %r9;
	@%p4 bra L_emb_pow_done;
	mul.lo.u32 %r12, %r12, 3;
	add.u32 %r13, %r13, 1;
	bra L_emb_pow;
L_emb_pow_done:
	cvt.u64.u32 %rd9, %r11;
	add.u64 %rd10, %rd8, %rd9;
	ld.global.u8 %r14, [%rd10];
	mul.lo.u32 %r15, %r14, %r12;
	and.b32 %r15, %r15, 255;
	mul.lo.u32 %r15, %r15, 3;
	shr.u32 %r15, %r15, 8;    // xi in {0, 1, 2}
	sub.s32 %r16, %r15, 1;    // trit in {-1, 0, +1}
	cvt.rn.f32.s32 %f1, %r16;
	mul.f32 %f2, %f1, %f0;

	// out[b * hidden + blk_idx * 128 + tid] = val
	mul.lo.u32 %r17, %r4, %r1;
	shl.b32 %r18, %r3, 7;
	add.u32 %r17, %r17, %r18;
	add.u32 %r17, %r17, %r5;
	mul.wide.u32 %rd11, %r17, 4;
	add.u64 %rd11, %rd3, %rd11;
	st.global.f32 [%rd11], %f2;

L_emb_done:
	ret;
}

// ============================================================================
// 2. bonsai_f32_gemv_b_f32(w_f32, x, y, rows, k, batch)
//    grid = (ceil(rows / 8), ceil(batch / 4), 1), block = (256, 1, 1) (8 warps, 1 warp/row)
//    Supports arbitrary batch >= 1 via grid.y tiles of 4 tokens.
// ============================================================================
.visible .entry bonsai_f32_gemv_b_f32(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_y,
	.param .u32 p_rows,
	.param .u32 p_k,
	.param .u32 p_batch
)
{
	.reg .pred %p<6>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<16>;
	.reg .f32 %f<16>;

	ld.param.u64 %rd1, [p_w];
	ld.param.u64 %rd2, [p_x];
	ld.param.u64 %rd3, [p_y];
	ld.param.u32 %r1, [p_rows];
	ld.param.u32 %r2, [p_k];
	ld.param.u32 %r3, [p_batch];

	mov.u32 %r4, %tid.x;
	shr.u32 %r5, %r4, 5;      // warp_id (0..7)
	and.b32 %r6, %r4, 31;     // lane (0..31)
	mov.u32 %r7, %ctaid.x;
	shl.b32 %r8, %r7, 3;
	add.u32 %r8, %r8, %r5;    // row
	setp.ge.u32 %p1, %r8, %r1;
	@%p1 bra L_f32g_done;

	mov.u32 %r10, %ctaid.y;
	shl.b32 %r10, %r10, 2;    // tok_base
	setp.ge.u32 %p1, %r10, %r3;
	@%p1 bra L_f32g_done;
	sub.u32 %r11, %r3, %r10;  // rem_batch >= 1

	mul.wide.u32 %rd4, %r8, %r2;
	shl.b64 %rd4, %rd4, 2;
	add.u64 %rd5, %rd1, %rd4; // w_row

	mul.wide.u32 %rd6, %r2, 4; // x_stride_bytes
	mul.wide.u32 %rd13, %r10, %r2;
	shl.b64 %rd13, %rd13, 2;
	add.u64 %rd2, %rd2, %rd13; // x[tok_base]

	setp.gt.u32 %p2, %r11, 1;
	setp.gt.u32 %p3, %r11, 2;
	setp.gt.u32 %p4, %r11, 3;

	mov.f32 %f0, 0f00000000;
	mov.f32 %f1, 0f00000000;
	mov.f32 %f2, 0f00000000;
	mov.f32 %f3, 0f00000000;

	mov.u32 %r9, %r6; // col = lane
L_f32g_loop:
	setp.ge.u32 %p5, %r9, %r2;
	@%p5 bra L_f32g_red;

	mul.wide.u32 %rd7, %r9, 4;
	add.u64 %rd8, %rd5, %rd7;
	ld.global.f32 %f4, [%rd8];

	add.u64 %rd9, %rd2, %rd7;
	ld.global.f32 %f5, [%rd9];
	fma.rn.f32 %f0, %f4, %f5, %f0;

	@!%p2 bra L_f32g_next;
	add.u64 %rd9, %rd9, %rd6;
	ld.global.f32 %f6, [%rd9];
	fma.rn.f32 %f1, %f4, %f6, %f1;

	@!%p3 bra L_f32g_next;
	add.u64 %rd9, %rd9, %rd6;
	ld.global.f32 %f7, [%rd9];
	fma.rn.f32 %f2, %f4, %f7, %f2;

	@!%p4 bra L_f32g_next;
	add.u64 %rd9, %rd9, %rd6;
	ld.global.f32 %f8, [%rd9];
	fma.rn.f32 %f3, %f4, %f8, %f3;

L_f32g_next:
	add.u32 %r9, %r9, 32;
	bra L_f32g_loop;

L_f32g_red:
	// Warp butterfly sum for f0..f3
	shfl.sync.bfly.b32 %f9, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f9;
	shfl.sync.bfly.b32 %f9, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f9;
	shfl.sync.bfly.b32 %f9, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f9;
	shfl.sync.bfly.b32 %f9, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f9;
	shfl.sync.bfly.b32 %f9, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f9;

	@!%p2 bra L_f32g_store;
	shfl.sync.bfly.b32 %f9, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f9;
	shfl.sync.bfly.b32 %f9, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f9;
	shfl.sync.bfly.b32 %f9, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f9;
	shfl.sync.bfly.b32 %f9, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f9;
	shfl.sync.bfly.b32 %f9, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f9;

	@!%p3 bra L_f32g_store;
	shfl.sync.bfly.b32 %f9, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f9;
	shfl.sync.bfly.b32 %f9, %f2, 8,  31, 0xffffffff; add.f32 %f2, %f2, %f9;
	shfl.sync.bfly.b32 %f9, %f2, 4,  31, 0xffffffff; add.f32 %f2, %f2, %f9;
	shfl.sync.bfly.b32 %f9, %f2, 2,  31, 0xffffffff; add.f32 %f2, %f2, %f9;
	shfl.sync.bfly.b32 %f9, %f2, 1,  31, 0xffffffff; add.f32 %f2, %f2, %f9;

	@!%p4 bra L_f32g_store;
	shfl.sync.bfly.b32 %f9, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f9;
	shfl.sync.bfly.b32 %f9, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f9;
	shfl.sync.bfly.b32 %f9, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f9;
	shfl.sync.bfly.b32 %f9, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f9;
	shfl.sync.bfly.b32 %f9, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f9;

L_f32g_store:
	setp.ne.u32 %p5, %r6, 0;
	@%p5 bra L_f32g_done;

	mul.wide.u32 %rd14, %r10, %r1;
	shl.b64 %rd14, %rd14, 2;
	mul.wide.u32 %rd10, %r8, 4;
	add.u64 %rd10, %rd10, %rd14;
	add.u64 %rd11, %rd3, %rd10;
	mul.wide.u32 %rd12, %r1, 4; // rows * 4
	st.global.f32 [%rd11], %f0;
	@!%p2 bra L_f32g_done;
	add.u64 %rd11, %rd11, %rd12;
	st.global.f32 [%rd11], %f1;
	@!%p3 bra L_f32g_done;
	add.u64 %rd11, %rd11, %rd12;
	st.global.f32 [%rd11], %f2;
	@!%p4 bra L_f32g_done;
	add.u64 %rd11, %rd11, %rd12;
	st.global.f32 [%rd11], %f3;

L_f32g_done:
	ret;
}

// ============================================================================
// 3. bonsai_gdn_decay_gate_f32(alpha, beta_raw, ssm_a, dt_bias, decay_out, beta_out, nv, batch)
//    grid = (ceil(nv * batch / 128), 1, 1), block = (128, 1, 1)
// ============================================================================
.visible .entry bonsai_gdn_decay_gate_f32(
	.param .u64 p_alpha,
	.param .u64 p_beta_raw,
	.param .u64 p_ssm_a,
	.param .u64 p_dt_bias,
	.param .u64 p_decay,
	.param .u64 p_beta,
	.param .u32 p_nv,
	.param .u32 p_batch
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<14>;
	.reg .f32 %f<16>;

	ld.param.u64 %rd1, [p_alpha];
	ld.param.u64 %rd2, [p_beta_raw];
	ld.param.u64 %rd3, [p_ssm_a];
	ld.param.u64 %rd4, [p_dt_bias];
	ld.param.u64 %rd5, [p_decay];
	ld.param.u64 %rd6, [p_beta];
	ld.param.u32 %r1, [p_nv];
	ld.param.u32 %r2, [p_batch];

	mov.u32 %r3, %ctaid.x;
	mov.u32 %r4, %ntid.x;
	mov.u32 %r5, %tid.x;
	mad.lo.u32 %r6, %r3, %r4, %r5; // idx = b * nv + hv
	mul.lo.u32 %r7, %r1, %r2;
	setp.ge.u32 %p1, %r6, %r7;
	@%p1 bra L_dg_done;

	rem.u32 %r7, %r6, %r1; // hv = idx % nv
	mul.wide.u32 %rd7, %r6, 4;
	mul.wide.u32 %rd8, %r7, 4;

	add.u64 %rd9, %rd1, %rd7;  ld.global.f32 %f0, [%rd9];  // alpha
	add.u64 %rd9, %rd2, %rd7;  ld.global.f32 %f1, [%rd9];  // beta_raw
	add.u64 %rd9, %rd3, %rd8;  ld.global.f32 %f2, [%rd9];  // ssm_a (< 0)
	add.u64 %rd9, %rd4, %rd8;  ld.global.f32 %f3, [%rd9];  // dt_bias

	// u = alpha + dt_bias; softplus(u) = max(u, 0) + ln(1 + exp(-|u|))
	add.f32 %f4, %f0, %f3;
	abs.f32 %f5, %f4;
	neg.f32 %f5, %f5;
	mul.f32 %f6, %f5, 0f3fb8aa3b;          // -|u| * log2(e)
	ex2.approx.f32 %f7, %f6;               // exp(-|u|)
	add.f32 %f7, %f7, 0f3f800000;          // 1 + exp(-|u|)
	lg2.approx.f32 %f8, %f7;
	mul.f32 %f8, %f8, 0f3f317218;          // ln(1 + exp(-|u|))
	max.f32 %f9, %f4, 0f00000000;
	add.f32 %f9, %f9, %f8;                 // softplus(u)

	// decay = exp(ssm_a * softplus(u))
	mul.f32 %f10, %f2, %f9;
	mul.f32 %f10, %f10, 0f3fb8aa3b;
	ex2.approx.f32 %f11, %f10;

	// beta = 1 / (1 + exp(-beta_raw))
	neg.f32 %f12, %f1;
	mul.f32 %f12, %f12, 0f3fb8aa3b;
	ex2.approx.f32 %f13, %f12;
	add.f32 %f13, %f13, 0f3f800000;
	div.rn.f32 %f14, 0f3f800000, %f13;

	add.u64 %rd10, %rd5, %rd7; st.global.f32 [%rd10], %f11;
	add.u64 %rd11, %rd6, %rd7; st.global.f32 [%rd11], %f14;

L_dg_done:
	ret;
}

// ============================================================================
// 4. bonsai_gdn_step_tiled_f32(state, q, k, v, decay, beta, y, nk, nv, head_dim)
//    Exact Qwen3.5 GDN recurrence with tiled head mapping hk = hv % nk.
//    Requires head_dim == 128 (4 elements/lane per warp).
//    grid = (nv, 32, 1), block = (128, 1, 1) -> 4 warps/block = 4 rows/block (32*4 = 128 rows).
// ============================================================================
.visible .entry bonsai_gdn_step_tiled_f32(
	.param .u64 p_state,
	.param .u64 p_q,
	.param .u64 p_k,
	.param .u64 p_v,
	.param .u64 p_decay,
	.param .u64 p_beta,
	.param .u64 p_y,
	.param .u32 p_nk,
	.param .u32 p_nv,
	.param .u32 p_hd
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<16>;
	.reg .f32 %f<28>;

	ld.param.u64 %rd1, [p_state];
	ld.param.u64 %rd2, [p_q];
	ld.param.u64 %rd3, [p_k];
	ld.param.u64 %rd4, [p_v];
	ld.param.u64 %rd5, [p_decay];
	ld.param.u64 %rd6, [p_beta];
	ld.param.u64 %rd7, [p_y];
	ld.param.u32 %r1, [p_nk];
	ld.param.u32 %r2, [p_nv];
	ld.param.u32 %r3, [p_hd];

	mov.u32 %r4, %ctaid.x;   // hv (0..nv-1)
	mov.u32 %r5, %ctaid.y;   // row_blk (0..31)
	mov.u32 %r6, %tid.x;
	shr.u32 %r7, %r6, 5;     // warp (0..3)
	and.b32 %r8, %r6, 31;    // lane (0..31)
	shl.b32 %r9, %r5, 2;
	add.u32 %r9, %r9, %r7;   // row r (0..127)

	setp.ge.u32 %p1, %r4, %r2;
	@%p1 bra L_gdnt_done;
	setp.ge.u32 %p1, %r9, %r3;
	@%p1 bra L_gdnt_done;

	// hk = hv % nk (Qwen3.5 ggml_repeat_4d tiled layout)
	rem.u32 %r10, %r4, %r1;

	// Load decay[hv] and beta[hv]
	mul.wide.u32 %rd8, %r4, 4;
	add.u64 %rd9, %rd5, %rd8; ld.global.f32 %f0, [%rd9]; // g = decay
	add.u64 %rd9, %rd6, %rd8; ld.global.f32 %f1, [%rd9]; // b = beta

	// Load v[hv * 128 + r]
	shl.b32 %r11, %r4, 7;
	add.u32 %r11, %r11, %r9;
	mul.wide.u32 %rd8, %r11, 4;
	add.u64 %rd9, %rd4, %rd8; ld.global.f32 %f2, [%rd9]; // v_val

	// Base pointers for q[hk, lane + {0,32,64,96}] and k[hk, lane + {0,32,64,96}]
	shl.b32 %r12, %r10, 7;
	add.u32 %r12, %r12, %r8;
	mul.wide.u32 %rd10, %r12, 4;
	add.u64 %rd11, %rd2, %rd10; // q_ptr
	add.u64 %rd12, %rd3, %rd10; // k_ptr

	ld.global.f32 %f4,  [%rd11 + 0];
	ld.global.f32 %f5,  [%rd11 + 128];
	ld.global.f32 %f6,  [%rd11 + 256];
	ld.global.f32 %f7,  [%rd11 + 384];

	ld.global.f32 %f8,  [%rd12 + 0];
	ld.global.f32 %f9,  [%rd12 + 128];
	ld.global.f32 %f10, [%rd12 + 256];
	ld.global.f32 %f11, [%rd12 + 384];

	// State row pointer: state[(hv * 128 + r) * 128 + lane]
	shl.b32 %r13, %r11, 7;
	add.u32 %r13, %r13, %r8;
	mul.wide.u32 %rd13, %r13, 4;
	add.u64 %rd14, %rd1, %rd13;

	ld.global.f32 %f12, [%rd14 + 0];
	ld.global.f32 %f13, [%rd14 + 128];
	ld.global.f32 %f14, [%rd14 + 256];
	ld.global.f32 %f15, [%rd14 + 384];

	// 1. Decay state: s *= g
	mul.f32 %f12, %f12, %f0;
	mul.f32 %f13, %f13, %f0;
	mul.f32 %f14, %f14, %f0;
	mul.f32 %f15, %f15, %f0;

	// 2. pred = dot(s, k)
	mul.f32 %f16, %f12, %f8;
	fma.rn.f32 %f16, %f13, %f9, %f16;
	fma.rn.f32 %f16, %f14, %f10, %f16;
	fma.rn.f32 %f16, %f15, %f11, %f16;

	shfl.sync.bfly.b32 %f17, %f16, 16, 31, 0xffffffff; add.f32 %f16, %f16, %f17;
	shfl.sync.bfly.b32 %f17, %f16, 8,  31, 0xffffffff; add.f32 %f16, %f16, %f17;
	shfl.sync.bfly.b32 %f17, %f16, 4,  31, 0xffffffff; add.f32 %f16, %f16, %f17;
	shfl.sync.bfly.b32 %f17, %f16, 2,  31, 0xffffffff; add.f32 %f16, %f16, %f17;
	shfl.sync.bfly.b32 %f17, %f16, 1,  31, 0xffffffff; add.f32 %f16, %f16, %f17;

	// 3. delta = (v - pred) * beta; s += delta * k
	sub.f32 %f18, %f2, %f16;
	mul.f32 %f18, %f18, %f1;

	fma.rn.f32 %f12, %f18, %f8,  %f12;
	fma.rn.f32 %f13, %f18, %f9,  %f13;
	fma.rn.f32 %f14, %f18, %f10, %f14;
	fma.rn.f32 %f15, %f18, %f11, %f15;

	// Store updated state
	st.global.f32 [%rd14 + 0],   %f12;
	st.global.f32 [%rd14 + 128], %f13;
	st.global.f32 [%rd14 + 256], %f14;
	st.global.f32 [%rd14 + 384], %f15;

	// 4. out = dot(s, q)
	mul.f32 %f19, %f12, %f4;
	fma.rn.f32 %f19, %f13, %f5, %f19;
	fma.rn.f32 %f19, %f14, %f6, %f19;
	fma.rn.f32 %f19, %f15, %f7, %f19;

	shfl.sync.bfly.b32 %f20, %f19, 16, 31, 0xffffffff; add.f32 %f19, %f19, %f20;
	shfl.sync.bfly.b32 %f20, %f19, 8,  31, 0xffffffff; add.f32 %f19, %f19, %f20;
	shfl.sync.bfly.b32 %f20, %f19, 4,  31, 0xffffffff; add.f32 %f19, %f19, %f20;
	shfl.sync.bfly.b32 %f20, %f19, 2,  31, 0xffffffff; add.f32 %f19, %f19, %f20;
	shfl.sync.bfly.b32 %f20, %f19, 1,  31, 0xffffffff; add.f32 %f19, %f19, %f20;

	setp.ne.u32 %p1, %r8, 0;
	@%p1 bra L_gdnt_done;
	add.u64 %rd15, %rd7, %rd8; // y[hv * 128 + r]
	st.global.f32 [%rd15], %f19;

L_gdnt_done:
	ret;
}

// ============================================================================
// 5. bonsai_q_split_norm_rope_f32(q_full, q_norm, inv_freq_f64, q_out, gate_out,
//        n_heads, head_dim, rope_dim, pos_base, eps, batch)
//    grid = (n_heads, batch, 1), block = (256, 1, 1) (head_dim == 256, rope_dim <= 256)
//    Fuses Q/gate split, per-head RMSNorm, and partial NeoX RoPE with f64 phase reduction.
// ============================================================================
.visible .entry bonsai_q_split_norm_rope_f32(
	.param .u64 p_qfull,
	.param .u64 p_qnorm,
	.param .u64 p_invf,
	.param .u64 p_qout,
	.param .u64 p_gate,
	.param .u32 p_nheads,
	.param .u32 p_hd,
	.param .u32 p_rdim,
	.param .u64 p_pos_ptr,
	.param .f32 p_eps,
	.param .u32 p_batch
)
{
	.shared .align 4 .f32 sm_q[256];
	.shared .align 4 .f32 sm_w[8];
	.reg .pred %p<5>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<14>;
	.reg .f32 %f<18>;
	.reg .f64 %fd<8>;

	ld.param.u64 %rd1, [p_qfull];
	ld.param.u64 %rd2, [p_qnorm];
	ld.param.u64 %rd3, [p_invf];
	ld.param.u64 %rd4, [p_qout];
	ld.param.u64 %rd5, [p_gate];
	ld.param.u32 %r1, [p_nheads];
	ld.param.u32 %r2, [p_hd];
	ld.param.u32 %r3, [p_rdim];
	ld.param.u64 %rd0, [p_pos_ptr];
	ld.global.u32 %r4, [%rd0];
	ld.param.f32 %f0, [p_eps];
	ld.param.u32 %r5, [p_batch];

	mov.u32 %r6, %ctaid.x; // h
	mov.u32 %r7, %ctaid.y; // b
	mov.u32 %r8, %tid.x;   // d (0..255)
	setp.ge.u32 %p1, %r6, %r1;
	@%p1 bra L_qr_done;
	setp.ge.u32 %p1, %r7, %r5;
	@%p1 bra L_qr_done;

	// src_base = ((b * n_heads + h) * 2 * head_dim)
	mad.lo.u32 %r9, %r7, %r1, %r6; // bh
	mul.lo.u32 %r10, %r9, %r2;     // bh * hd
	shl.b32 %r11, %r10, 1;         // bh * 2 * hd
	add.u32 %r12, %r11, %r8;       // q src idx
	add.u32 %r13, %r12, %r2;       // gate src idx

	mul.wide.u32 %rd6, %r12, 4;
	add.u64 %rd7, %rd1, %rd6;
	ld.global.f32 %f1, [%rd7];     // q_raw

	mul.wide.u32 %rd6, %r13, 4;
	add.u64 %rd7, %rd1, %rd6;
	ld.global.f32 %f2, [%rd7];     // gate_raw

	// Store gate directly
	add.u32 %r14, %r10, %r8;       // dst idx = bh * hd + d
	mul.wide.u32 %rd8, %r14, 4;
	add.u64 %rd9, %rd5, %rd8;
	st.global.f32 [%rd9], %f2;

	// RMSNorm reduction across 256 threads
	mul.f32 %f3, %f1, %f1;
	shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f4;

	shr.u32 %r12, %r8, 5;  // warp (0..7)
	and.b32 %r13, %r8, 31; // lane
	setp.eq.u32 %p2, %r13, 0;
	@!%p2 bra L_qr_sync1;
	mov.u64 %rd10, sm_w;
	mul.wide.u32 %rd11, %r12, 4;
	add.u64 %rd10, %rd10, %rd11;
	st.shared.f32 [%rd10], %f3;
L_qr_sync1:
	bar.sync 0;

	ld.shared.f32 %f5, [sm_w + 0];
	ld.shared.f32 %f6, [sm_w + 4];  add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 8];  add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 12]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 16]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 20]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 24]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 28]; add.f32 %f5, %f5, %f6;

	cvt.rn.f32.u32 %f7, %r2;
	div.rn.f32 %f5, %f5, %f7;
	add.f32 %f5, %f5, %f0;
	sqrt.rn.f32 %f5, %f5;
	div.rn.f32 %f5, 0f3f800000, %f5;

	mul.wide.u32 %rd10, %r8, 4;
	add.u64 %rd11, %rd2, %rd10;
	ld.global.f32 %f8, [%rd11]; // q_norm[d]
	mul.f32 %f9, %f1, %f5;
	mul.f32 %f9, %f9, %f8;

	// Store normed q into sm_q[d]
	mov.u64 %rd12, sm_q;
	add.u64 %rd12, %rd12, %rd10;
	st.shared.f32 [%rd12], %f9;
	bar.sync 0;

	// Partial NeoX RoPE on d < rope_dim (pairs: i and i + half)
	setp.ge.u32 %p3, %r8, %r3;
	@%p3 bra L_qr_write;

	shr.u32 %r12, %r3, 1; // half = rope_dim / 2
	setp.lt.u32 %p4, %r8, %r12;
	selp.u32 %r13, %r8, %r8, %p4;
	@!%p4 sub.u32 %r13, %r8, %r12; // pair index i in 0..half-1

	// theta_f64 = f64(pos_base + b) * inv_freq_f64[i], reduced mod 2*pi in f64
	add.u32 %r15, %r4, %r7;
	cvt.rn.f64.u32 %fd0, %r15;
	mul.wide.u32 %rd12, %r13, 8;
	add.u64 %rd13, %rd3, %rd12;
	ld.global.f64 %fd1, [%rd13];
	mul.rn.f64 %fd2, %fd0, %fd1;
	// inv_2pi = 0.15915494309189533577 = 0d3fc45f306dc9c883
	// two_pi  = 6.28318530717958647693 = 0d401921fb54442d18
	mul.rn.f64 %fd3, %fd2, 0d3fc45f306dc9c883;
	cvt.rni.f64.f64 %fd4, %fd3;
	neg.f64 %fd4, %fd4;
	fma.rn.f64 %fd5, %fd4, 0d401921fb54442d18, %fd2;
	cvt.rn.f32.f64 %f10, %fd5;
	sin.approx.f32 %f11, %f10;
	cos.approx.f32 %f12, %f10;

	mov.u64 %rd12, sm_q;
	mul.wide.u32 %rd13, %r13, 4;
	add.u64 %rd13, %rd12, %rd13;
	ld.shared.f32 %f13, [%rd13]; // q_lo
	add.u32 %r15, %r13, %r12;
	mul.wide.u32 %rd13, %r15, 4;
	add.u64 %rd13, %rd12, %rd13;
	ld.shared.f32 %f14, [%rd13]; // q_hi

	// If d < half: lo * c - hi * s; else: lo * s + hi * c
	mul.f32 %f15, %f13, %f12;
	mul.f32 %f16, %f14, %f11;
	sub.f32 %f15, %f15, %f16;

	mul.f32 %f16, %f13, %f11;
	fma.rn.f32 %f16, %f14, %f12, %f16;

	selp.f32 %f9, %f15, %f16, %p4;

L_qr_write:
	add.u64 %rd9, %rd4, %rd8;
	st.global.f32 [%rd9], %f9;

L_qr_done:
	ret;
}

// ============================================================================
// 6. bonsai_kv_norm_rope_q4_write_f32(k_in, v_in, k_norm, inv_freq_f64,
//        k_cache_q4, v_cache_q4, n_kv_heads, head_dim, rope_dim,
//        pos_base, max_seq, eps, batch)
//    grid = (n_kv_heads, batch, 1), block = (256, 1, 1) (head_dim == 256)
//    Layout of Q4_0 KV cache: [hkv, max_seq, 8 blocks * 18 B = 144 B].
// ============================================================================
.visible .entry bonsai_kv_norm_rope_q4_write_f32(
	.param .u64 p_kin,
	.param .u64 p_vin,
	.param .u64 p_knorm,
	.param .u64 p_invf,
	.param .u64 p_kcache,
	.param .u64 p_vcache,
	.param .u32 p_nkv,
	.param .u32 p_hd,
	.param .u32 p_rdim,
	.param .u64 p_pos_ptr,
	.param .u32 p_maxseq,
	.param .f32 p_eps,
	.param .u32 p_batch
)
{
	.shared .align 4 .f32 sm_k[256];
	.shared .align 4 .f32 sm_w[8];
	.reg .pred %p<6>;
	.reg .b16 %h<4>;
	.reg .b32 %r<22>;
	.reg .b64 %rd<18>;
	.reg .f32 %f<24>;
	.reg .f64 %fd<8>;

	ld.param.u64 %rd1, [p_kin];
	ld.param.u64 %rd2, [p_vin];
	ld.param.u64 %rd3, [p_knorm];
	ld.param.u64 %rd4, [p_invf];
	ld.param.u64 %rd5, [p_kcache];
	ld.param.u64 %rd6, [p_vcache];
	ld.param.u32 %r1, [p_nkv];
	ld.param.u32 %r2, [p_hd];
	ld.param.u32 %r3, [p_rdim];
	ld.param.u64 %rd0, [p_pos_ptr];
	ld.global.u32 %r4, [%rd0];
	ld.param.u32 %r5, [p_maxseq];
	ld.param.f32 %f0, [p_eps];
	ld.param.u32 %r6, [p_batch];

	mov.u32 %r7, %ctaid.x; // hkv
	mov.u32 %r8, %ctaid.y; // b
	mov.u32 %r9, %tid.x;   // d (0..255)
	setp.ge.u32 %p1, %r7, %r1;
	@%p1 bra L_kv_done;
	setp.ge.u32 %p1, %r8, %r6;
	@%p1 bra L_kv_done;

	mad.lo.u32 %r10, %r8, %r1, %r7; // bh
	mad.lo.u32 %r11, %r10, %r2, %r9; // bh * hd + d
	mul.wide.u32 %rd7, %r11, 4;
	add.u64 %rd8, %rd1, %rd7; ld.global.f32 %f1, [%rd8]; // k_raw
	add.u64 %rd8, %rd2, %rd7; ld.global.f32 %f2, [%rd8]; // v_raw

	// RMSNorm on K across 256 threads
	mul.f32 %f3, %f1, %f1;
	shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f4;

	shr.u32 %r12, %r9, 5;  // warp (0..7) = Q4_0 block index within head_dim=256
	and.b32 %r13, %r9, 31; // lane (0..31)
	setp.eq.u32 %p2, %r13, 0;
	@!%p2 bra L_kv_sync1;
	mov.u64 %rd9, sm_w;
	mul.wide.u32 %rd10, %r12, 4;
	add.u64 %rd9, %rd9, %rd10;
	st.shared.f32 [%rd9], %f3;
L_kv_sync1:
	bar.sync 0;

	ld.shared.f32 %f5, [sm_w + 0];
	ld.shared.f32 %f6, [sm_w + 4];  add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 8];  add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 12]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 16]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 20]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 24]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 28]; add.f32 %f5, %f5, %f6;

	cvt.rn.f32.u32 %f7, %r2;
	div.rn.f32 %f5, %f5, %f7;
	add.f32 %f5, %f5, %f0;
	sqrt.rn.f32 %f5, %f5;
	div.rn.f32 %f5, 0f3f800000, %f5;

	mul.wide.u32 %rd9, %r9, 4;
	add.u64 %rd10, %rd3, %rd9;
	ld.global.f32 %f8, [%rd10]; // k_norm[d]
	mul.f32 %f9, %f1, %f5;
	mul.f32 %f9, %f9, %f8;

	mov.u64 %rd11, sm_k;
	add.u64 %rd11, %rd11, %rd9;
	st.shared.f32 [%rd11], %f9;
	bar.sync 0;

	// Partial NeoX RoPE on K
	setp.ge.u32 %p3, %r9, %r3;
	@%p3 bra L_kv_q4;

	shr.u32 %r14, %r3, 1; // half
	setp.lt.u32 %p4, %r9, %r14;
	selp.u32 %r15, %r9, %r9, %p4;
	@!%p4 sub.u32 %r15, %r9, %r14;

	add.u32 %r16, %r4, %r8;
	cvt.rn.f64.u32 %fd0, %r16;
	mul.wide.u32 %rd11, %r15, 8;
	add.u64 %rd12, %rd4, %rd11;
	ld.global.f64 %fd1, [%rd12];
	mul.rn.f64 %fd2, %fd0, %fd1;
	mul.rn.f64 %fd3, %fd2, 0d3fc45f306dc9c883;
	cvt.rni.f64.f64 %fd4, %fd3;
	neg.f64 %fd4, %fd4;
	fma.rn.f64 %fd5, %fd4, 0d401921fb54442d18, %fd2;
	cvt.rn.f32.f64 %f10, %fd5;
	sin.approx.f32 %f11, %f10;
	cos.approx.f32 %f12, %f10;

	mov.u64 %rd11, sm_k;
	mul.wide.u32 %rd12, %r15, 4;
	add.u64 %rd12, %rd11, %rd12;
	ld.shared.f32 %f13, [%rd12];
	add.u32 %r16, %r15, %r14;
	mul.wide.u32 %rd12, %r16, 4;
	add.u64 %rd12, %rd11, %rd12;
	ld.shared.f32 %f14, [%rd12];

	mul.f32 %f15, %f13, %f12;
	mul.f32 %f16, %f14, %f11;
	sub.f32 %f15, %f15, %f16;

	mul.f32 %f16, %f13, %f11;
	fma.rn.f32 %f16, %f14, %f12, %f16;
	selp.f32 %f9, %f15, %f16, %p4;

L_kv_q4:
	// Destination byte offset for [hkv, pos_base + b, warp]:
	// row_idx = hkv * max_seq + (pos_base + b)
	// blk_off = row_idx * 144 + warp * 18
	add.u32 %r16, %r4, %r8; // pos
	mul.wide.u32 %rd13, %r7, %r5;
	cvt.u64.u32 %rd14, %r16;
	add.u64 %rd13, %rd13, %rd14;
	mul.lo.u64 %rd13, %rd13, 144;
	mul.wide.u32 %rd14, %r12, 18;
	add.u64 %rd13, %rd13, %rd14;

	add.u64 %rd15, %rd5, %rd13; // k_blk_ptr
	add.u64 %rd16, %rd6, %rd13; // v_blk_ptr

	// --- Quantize K (%f9) across warp (32 lanes -> 1 Q4_0 block) ---
	abs.f32 %f17, %f9;
	shfl.sync.bfly.b32 %f18, %f17, 16, 31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 8,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 4,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 2,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 1,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	// d = amax / 7.0
	div.rn.f32 %f19, %f17, 0f40e00000;
	cvt.rn.f16.f32 %h0, %f19;
	cvt.f32.f16 %f19, %h0; // quantize using exact stored f16 scale
	setp.gt.f32 %p5, %f19, 0f00000000;
	div.rn.f32 %f20, 0f3f800000, %f19;
	selp.f32 %f20, %f20, 0f00000000, %p5;

	mul.f32 %f21, %f9, %f20;
	add.f32 %f21, %f21, 0f41000000; // + 8.0
	cvt.rni.s32.f32 %r17, %f21;
	max.s32 %r17, %r17, 0;
	min.s32 %r17, %r17, 15;
	shfl.sync.down.b32 %r18, %r17, 16, 31, 0xffffffff;

	@%p2 st.global.u16 [%rd15], %h0;
	setp.lt.u32 %p5, %r13, 16;
	@!%p5 bra L_kv_q4_v;
	shl.b32 %r18, %r18, 4;
	or.b32 %r19, %r17, %r18;
	add.u32 %r20, %r13, 2;
	cvt.u64.u32 %rd17, %r20;
	add.u64 %rd17, %rd15, %rd17;
	st.global.u8 [%rd17], %r19;

L_kv_q4_v:
	// --- Quantize V (%f2) across warp (32 lanes -> 1 Q4_0 block) ---
	abs.f32 %f17, %f2;
	shfl.sync.bfly.b32 %f18, %f17, 16, 31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 8,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 4,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 2,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 1,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	div.rn.f32 %f19, %f17, 0f40e00000;
	cvt.rn.f16.f32 %h1, %f19;
	cvt.f32.f16 %f19, %h1;
	setp.gt.f32 %p5, %f19, 0f00000000;
	div.rn.f32 %f20, 0f3f800000, %f19;
	selp.f32 %f20, %f20, 0f00000000, %p5;

	mul.f32 %f21, %f2, %f20;
	add.f32 %f21, %f21, 0f41000000;
	cvt.rni.s32.f32 %r17, %f21;
	max.s32 %r17, %r17, 0;
	min.s32 %r17, %r17, 15;
	shfl.sync.down.b32 %r18, %r17, 16, 31, 0xffffffff;

	@%p2 st.global.u16 [%rd16], %h1;
	setp.lt.u32 %p5, %r13, 16;
	@!%p5 bra L_kv_done;
	shl.b32 %r18, %r18, 4;
	or.b32 %r19, %r17, %r18;
	add.u32 %r20, %r13, 2;
	cvt.u64.u32 %rd17, %r20;
	add.u64 %rd17, %rd16, %rd17;
	st.global.u8 [%rd17], %r19;

L_kv_done:
	ret;
}

// ============================================================================
// 7. bonsai_gqa_q4_splitk_f32(q, k_cache_q4, v_cache_q4, part_m, part_l, part_o,
//        n_heads, n_kv_heads, head_dim, pos_base, max_seq, scale, n_splits, batch)
//    grid = (n_heads * batch, n_splits, 1), block = (256, 1, 1) (head_dim == 256)
//    Each thread owns dimension tid (0..255). Online softmax over [t_start, t_end).
// ============================================================================
.visible .entry bonsai_gqa_q4_splitk_f32(
	.param .u64 p_q,
	.param .u64 p_kcache,
	.param .u64 p_vcache,
	.param .u64 p_pm,
	.param .u64 p_pl,
	.param .u64 p_po,
	.param .u32 p_nh,
	.param .u32 p_nkv,
	.param .u32 p_hd,
	.param .u64 p_pos_ptr,
	.param .u32 p_maxseq,
	.param .f32 p_scale,
	.param .u32 p_splits,
	.param .u32 p_batch
)
{
	.shared .align 4 .f32 sm_dot[8];
	.reg .pred %p<6>;
	.reg .b16 %h<4>;
	.reg .b32 %r<26>;
	.reg .b64 %rd<18>;
	.reg .f32 %f<24>;

	ld.param.u64 %rd1, [p_q];
	ld.param.u64 %rd2, [p_kcache];
	ld.param.u64 %rd3, [p_vcache];
	ld.param.u64 %rd4, [p_pm];
	ld.param.u64 %rd5, [p_pl];
	ld.param.u64 %rd6, [p_po];
	ld.param.u32 %r1, [p_nh];
	ld.param.u32 %r2, [p_nkv];
	ld.param.u32 %r3, [p_hd];
	ld.param.u64 %rd0, [p_pos_ptr];
	ld.global.u32 %r4, [%rd0];
	ld.param.u32 %r5, [p_maxseq];
	ld.param.f32 %f0, [p_scale];
	ld.param.u32 %r6, [p_splits];
	ld.param.u32 %r7, [p_batch];

	mov.u32 %r8, %ctaid.x;  // bh = b * n_heads + hq
	mov.u32 %r9, %ctaid.y;  // split (0..n_splits-1)
	mov.u32 %r10, %tid.x;   // d (0..255)

	mul.lo.u32 %r11, %r1, %r7;
	setp.ge.u32 %p1, %r8, %r11;
	@%p1 bra L_gqa_done;
	setp.ge.u32 %p1, %r9, %r6;
	@%p1 bra L_gqa_done;

	div.u32 %r12, %r8, %r1;   // b
	rem.u32 %r13, %r8, %r1;   // hq
	div.u32 %r14, %r1, %r2;   // group_size = n_heads / n_kv_heads
	div.u32 %r15, %r13, %r14; // hkv = hq / group_size

	// Causal kv_len for this token = pos_base + b + 1
	add.u32 %r16, %r4, %r12;
	add.u32 %r16, %r16, 1;    // kv_len

	// Split range: chunk = (kv_len + n_splits - 1) / n_splits
	add.u32 %r17, %r16, %r6;
	sub.u32 %r17, %r17, 1;
	div.u32 %r17, %r17, %r6;  // chunk
	mul.lo.u32 %r18, %r9, %r17; // t_start
	add.u32 %r19, %r18, %r17;
	min.u32 %r19, %r19, %r16;   // t_end

	// Load Q[bh * 256 + d] * scale
	shl.b32 %r20, %r8, 8;
	add.u32 %r20, %r20, %r10;
	mul.wide.u32 %rd7, %r20, 4;
	add.u64 %rd8, %rd1, %rd7;
	ld.global.f32 %f1, [%rd8];
	mul.f32 %f1, %f1, %f0; // q_scaled

	// Precompute warp/lane within Q4_0 block
	shr.u32 %r21, %r10, 5; // blk_w (0..7)
	and.b32 %r22, %r10, 31; // lane (0..31)
	and.b32 %r23, %r22, 15; // byte_in_qs (0..15)
	add.u32 %r23, %r23, 2;  // byte_off_in_blk (2..17)
	setp.ge.u32 %p2, %r22, 16; // hi nibble?
	setp.eq.u32 %p3, %r22, 0;  // lane 0?

	// Base pointers for hkv's K and V caches + blk_w * 18
	mul.wide.u32 %rd9, %r15, %r5;
	mul.lo.u64 %rd9, %rd9, 144;
	mul.wide.u32 %rd10, %r21, 18;
	add.u64 %rd9, %rd9, %rd10;
	add.u64 %rd11, %rd2, %rd9; // k_hkv_base
	add.u64 %rd12, %rd3, %rd9; // v_hkv_base
	cvt.u64.u32 %rd13, %r23;   // byte_off_in_blk

	// Online softmax state: m = -inf (-3.4e38), l = 0, acc = 0
	mov.f32 %f2, 0fff7fffff; // -FLT_MAX
	mov.f32 %f3, 0f00000000; // l
	mov.f32 %f4, 0f00000000; // acc

	mov.u32 %r24, %r18; // t = t_start
L_gqa_loop:
	setp.ge.u32 %p4, %r24, %r19;
	@%p4 bra L_gqa_store;

	// Byte offset for token t: t * 144
	mul.wide.u32 %rd14, %r24, 144;
	add.u64 %rd15, %rd11, %rd14; // k_blk_ptr

	// Dequantize K[t, d]
	ld.global.u16 %h0, [%rd15];
	cvt.f32.f16 %f5, %h0;
	add.u64 %rd16, %rd15, %rd13;
	ld.global.u8 %r25, [%rd16];
	shr.u32 %r20, %r25, 4;
	and.b32 %r25, %r25, 15;
	selp.u32 %r25, %r20, %r25, %p2;
	sub.s32 %r25, %r25, 8;
	cvt.rn.f32.s32 %f6, %r25;
	mul.f32 %f6, %f6, %f5; // k_val

	// Partial dot product q_scaled * k_val
	mul.f32 %f7, %f1, %f6;
	shfl.sync.bfly.b32 %f8, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
	shfl.sync.bfly.b32 %f8, %f7, 8,  31, 0xffffffff; add.f32 %f7, %f7, %f8;
	shfl.sync.bfly.b32 %f8, %f7, 4,  31, 0xffffffff; add.f32 %f7, %f7, %f8;
	shfl.sync.bfly.b32 %f8, %f7, 2,  31, 0xffffffff; add.f32 %f7, %f7, %f8;
	shfl.sync.bfly.b32 %f8, %f7, 1,  31, 0xffffffff; add.f32 %f7, %f7, %f8;

	@!%p3 bra L_gqa_sync1;
	mov.u64 %rd15, sm_dot;
	mul.wide.u32 %rd16, %r21, 4;
	add.u64 %rd15, %rd15, %rd16;
	st.shared.f32 [%rd15], %f7;
L_gqa_sync1:
	bar.sync 0;

	ld.shared.f32 %f9,  [sm_dot + 0];
	ld.shared.f32 %f10, [sm_dot + 4];  add.f32 %f9, %f9, %f10;
	ld.shared.f32 %f10, [sm_dot + 8];  add.f32 %f9, %f9, %f10;
	ld.shared.f32 %f10, [sm_dot + 12]; add.f32 %f9, %f9, %f10;
	ld.shared.f32 %f10, [sm_dot + 16]; add.f32 %f9, %f9, %f10;
	ld.shared.f32 %f10, [sm_dot + 20]; add.f32 %f9, %f9, %f10;
	ld.shared.f32 %f10, [sm_dot + 24]; add.f32 %f9, %f9, %f10;
	ld.shared.f32 %f10, [sm_dot + 28]; add.f32 %f9, %f9, %f10;
	bar.sync 0;

	// Online softmax update
	max.f32 %f11, %f2, %f9;               // new_m
	sub.f32 %f12, %f2, %f11;
	mul.f32 %f12, %f12, 0f3fb8aa3b;
	ex2.approx.f32 %f13, %f12;            // alpha = exp(m - new_m)
	sub.f32 %f14, %f9, %f11;
	mul.f32 %f14, %f14, 0f3fb8aa3b;
	ex2.approx.f32 %f15, %f14;            // p = exp(score - new_m)

	fma.rn.f32 %f3, %f3, %f13, %f15;      // l = l * alpha + p
	mov.f32 %f2, %f11;                    // m = new_m

	// Dequantize V[t, d]
	add.u64 %rd15, %rd12, %rd14; // v_blk_ptr
	ld.global.u16 %h1, [%rd15];
	cvt.f32.f16 %f16, %h1;
	add.u64 %rd16, %rd15, %rd13;
	ld.global.u8 %r25, [%rd16];
	shr.u32 %r20, %r25, 4;
	and.b32 %r25, %r25, 15;
	selp.u32 %r25, %r20, %r25, %p2;
	sub.s32 %r25, %r25, 8;
	cvt.rn.f32.s32 %f17, %r25;
	mul.f32 %f17, %f17, %f16; // v_val

	mul.f32 %f4, %f4, %f13;
	fma.rn.f32 %f4, %f15, %f17, %f4; // acc = acc * alpha + p * v_val

	add.u32 %r24, %r24, 1;
	bra L_gqa_loop;

L_gqa_store:
	// idx_s = bh * n_splits + split
	mad.lo.u32 %r20, %r8, %r6, %r9;
	setp.eq.u32 %p5, %r10, 0;
	@!%p5 bra L_gqa_store_o;
	mul.wide.u32 %rd17, %r20, 4;
	add.u64 %rd15, %rd4, %rd17; st.global.f32 [%rd15], %f2; // part_m
	add.u64 %rd15, %rd5, %rd17; st.global.f32 [%rd15], %f3; // part_l

L_gqa_store_o:
	shl.b32 %r25, %r20, 8;
	add.u32 %r25, %r25, %r10;
	mul.wide.u32 %rd17, %r25, 4;
	add.u64 %rd15, %rd6, %rd17;
	st.global.f32 [%rd15], %f4;

L_gqa_done:
	ret;
}

// ============================================================================
// 8. bonsai_gqa_combine_gate_f32(part_m, part_l, part_o, gate, out,
//        n_heads, head_dim, n_splits, batch)
//    grid = (n_heads * batch, 1, 1), block = (256, 1, 1)
//    Combines split-K partials with exact log-sum-exp AND applies * sigmoid(gate).
// ============================================================================
.visible .entry bonsai_gqa_combine_gate_f32(
	.param .u64 p_pm,
	.param .u64 p_pl,
	.param .u64 p_po,
	.param .u64 p_gate,
	.param .u64 p_out,
	.param .u32 p_nh,
	.param .u32 p_hd,
	.param .u32 p_splits,
	.param .u32 p_batch
)
{
	.reg .pred %p<4>;
	.reg .b32 %r<12>;
	.reg .b64 %rd<12>;
	.reg .f32 %f<16>;

	ld.param.u64 %rd1, [p_pm];
	ld.param.u64 %rd2, [p_pl];
	ld.param.u64 %rd3, [p_po];
	ld.param.u64 %rd4, [p_gate];
	ld.param.u64 %rd5, [p_out];
	ld.param.u32 %r1, [p_nh];
	ld.param.u32 %r2, [p_hd];
	ld.param.u32 %r3, [p_splits];
	ld.param.u32 %r4, [p_batch];

	mov.u32 %r5, %ctaid.x; // bh
	mov.u32 %r6, %tid.x;   // d (0..255)
	mul.lo.u32 %r7, %r1, %r4;
	setp.ge.u32 %p1, %r5, %r7;
	@%p1 bra L_comb_done;

	mul.lo.u32 %r8, %r5, %r3; // bh * n_splits

	// Pass 1: find global max m across non-empty splits
	mov.f32 %f0, 0fff7fffff; // m_max
	mov.u32 %r9, 0;
L_comb_max:
	setp.ge.u32 %p2, %r9, %r3;
	@%p2 bra L_comb_acc_init;
	add.u32 %r10, %r8, %r9;
	mul.wide.u32 %rd6, %r10, 4;
	add.u64 %rd7, %rd2, %rd6; ld.global.f32 %f1, [%rd7]; // l_s
	setp.le.f32 %p3, %f1, 0f00000000;
	@%p3 bra L_comb_max_next;
	add.u64 %rd7, %rd1, %rd6; ld.global.f32 %f2, [%rd7]; // m_s
	max.f32 %f0, %f0, %f2;
L_comb_max_next:
	add.u32 %r9, %r9, 1;
	bra L_comb_max;

L_comb_acc_init:
	mov.f32 %f3, 0f00000000; // l_tot
	mov.f32 %f4, 0f00000000; // o_tot
	mov.u32 %r9, 0;
L_comb_acc:
	setp.ge.u32 %p2, %r9, %r3;
	@%p2 bra L_comb_finish;
	add.u32 %r10, %r8, %r9;
	mul.wide.u32 %rd6, %r10, 4;
	add.u64 %rd7, %rd2, %rd6; ld.global.f32 %f1, [%rd7]; // l_s
	setp.le.f32 %p3, %f1, 0f00000000;
	@%p3 bra L_comb_acc_next;
	add.u64 %rd7, %rd1, %rd6; ld.global.f32 %f2, [%rd7]; // m_s
	sub.f32 %f5, %f2, %f0;
	mul.f32 %f5, %f5, 0f3fb8aa3b;
	ex2.approx.f32 %f6, %f5; // w = exp(m_s - m_max)
	fma.rn.f32 %f3, %f1, %f6, %f3;

	shl.b32 %r11, %r10, 8;
	add.u32 %r11, %r11, %r6;
	mul.wide.u32 %rd8, %r11, 4;
	add.u64 %rd9, %rd3, %rd8;
	ld.global.f32 %f7, [%rd9];
	fma.rn.f32 %f4, %f7, %f6, %f4;
L_comb_acc_next:
	add.u32 %r9, %r9, 1;
	bra L_comb_acc;

L_comb_finish:
	div.rn.f32 %f8, %f4, %f3; // attn_out

	// Load gate[bh * 256 + d] and multiply by sigmoid(gate)
	shl.b32 %r11, %r5, 8;
	add.u32 %r11, %r11, %r6;
	mul.wide.u32 %rd10, %r11, 4;
	add.u64 %rd11, %rd4, %rd10;
	ld.global.f32 %f9, [%rd11];
	neg.f32 %f10, %f9;
	mul.f32 %f10, %f10, 0f3fb8aa3b;
	ex2.approx.f32 %f11, %f10;
	add.f32 %f11, %f11, 0f3f800000;
	div.rn.f32 %f12, 0f3f800000, %f11;
	mul.f32 %f13, %f8, %f12;

	add.u64 %rd11, %rd5, %rd10;
	st.global.f32 [%rd11], %f13;

L_comb_done:
	ret;
}

// ============================================================================
// 9. bonsai_mtp_concat_norm_f32(embd, h_prev, enorm, hnorm, out, hidden, eps, batch)
//    grid = (2, batch, 1), block = (256, 1, 1)
//    ctaid.x == 0 -> RMSNorm(embd, enorm) into out[b, 0..hidden]
//    ctaid.x == 1 -> RMSNorm(h_prev, hnorm) into out[b, hidden..2*hidden]
// ============================================================================
.visible .entry bonsai_mtp_concat_norm_f32(
	.param .u64 p_embd,
	.param .u64 p_hprev,
	.param .u64 p_enorm,
	.param .u64 p_hnorm,
	.param .u64 p_out,
	.param .u32 p_hidden,
	.param .f32 p_eps,
	.param .u32 p_batch
)
{
	.shared .align 4 .f32 sm_w[8];
	.reg .pred %p<4>;
	.reg .b32 %r<12>;
	.reg .b64 %rd<14>;
	.reg .f32 %f<10>;

	ld.param.u64 %rd1, [p_embd];
	ld.param.u64 %rd2, [p_hprev];
	ld.param.u64 %rd3, [p_enorm];
	ld.param.u64 %rd4, [p_hnorm];
	ld.param.u64 %rd5, [p_out];
	ld.param.u32 %r1, [p_hidden];
	ld.param.f32 %f0, [p_eps];
	ld.param.u32 %r2, [p_batch];

	mov.u32 %r3, %ctaid.x; // 0 = embd, 1 = h_prev
	mov.u32 %r4, %ctaid.y; // b
	mov.u32 %r5, %tid.x;   // 0..255
	setp.ge.u32 %p1, %r4, %r2;
	@%p1 bra L_mtp_done;

	setp.eq.u32 %p2, %r3, 0;
	selp.b64 %rd6, %rd1, %rd2, %p2; // src_base
	selp.b64 %rd7, %rd3, %rd4, %p2; // w_base

	mul.wide.u32 %rd8, %r4, %r1;
	shl.b64 %rd9, %rd8, 2;
	add.u64 %rd6, %rd6, %rd9; // src_row

	// dst_row = out + (b * 2 * hidden + ctaid.x * hidden) * 4
	cvt.u64.u32 %rd11, %r1;
	mul.wide.u32 %rd12, %r4, %r1;
	shl.b64 %rd12, %rd12, 1;
	@!%p2 add.u64 %rd12, %rd12, %rd11;
	shl.b64 %rd12, %rd12, 2;
	add.u64 %rd10, %rd5, %rd12; // dst_row

	// Pass 1: sum of squares
	mov.f32 %f1, 0f00000000;
	mov.u32 %r6, %r5;
L_mtp_sq:
	setp.ge.u32 %p3, %r6, %r1;
	@%p3 bra L_mtp_red;
	mul.wide.u32 %rd11, %r6, 4;
	add.u64 %rd13, %rd6, %rd11;
	ld.global.f32 %f2, [%rd13];
	fma.rn.f32 %f1, %f2, %f2, %f1;
	add.u32 %r6, %r6, 256;
	bra L_mtp_sq;

L_mtp_red:
	shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f3;
	shfl.sync.bfly.b32 %f3, %f1, 8,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
	shfl.sync.bfly.b32 %f3, %f1, 4,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
	shfl.sync.bfly.b32 %f3, %f1, 2,  31, 0xffffffff; add.f32 %f1, %f1, %f3;
	shfl.sync.bfly.b32 %f3, %f1, 1,  31, 0xffffffff; add.f32 %f1, %f1, %f3;

	shr.u32 %r7, %r5, 5;
	and.b32 %r8, %r5, 31;
	setp.eq.u32 %p3, %r8, 0;
	@!%p3 bra L_mtp_sync1;
	mov.u64 %rd11, sm_w;
	mul.wide.u32 %rd13, %r7, 4;
	add.u64 %rd11, %rd11, %rd13;
	st.shared.f32 [%rd11], %f1;
L_mtp_sync1:
	bar.sync 0;

	ld.shared.f32 %f4, [sm_w + 0];
	ld.shared.f32 %f5, [sm_w + 4];  add.f32 %f4, %f4, %f5;
	ld.shared.f32 %f5, [sm_w + 8];  add.f32 %f4, %f4, %f5;
	ld.shared.f32 %f5, [sm_w + 12]; add.f32 %f4, %f4, %f5;
	ld.shared.f32 %f5, [sm_w + 16]; add.f32 %f4, %f4, %f5;
	ld.shared.f32 %f5, [sm_w + 20]; add.f32 %f4, %f4, %f5;
	ld.shared.f32 %f5, [sm_w + 24]; add.f32 %f4, %f4, %f5;
	ld.shared.f32 %f5, [sm_w + 28]; add.f32 %f4, %f4, %f5;

	cvt.rn.f32.u32 %f6, %r1;
	div.rn.f32 %f4, %f4, %f6;
	add.f32 %f4, %f4, %f0;
	sqrt.rn.f32 %f4, %f4;
	div.rn.f32 %f4, 0f3f800000, %f4; // inv_rms

	// Pass 2: normalize and write
	mov.u32 %r6, %r5;
L_mtp_wr:
	setp.ge.u32 %p3, %r6, %r1;
	@%p3 bra L_mtp_done;
	mul.wide.u32 %rd11, %r6, 4;
	add.u64 %rd13, %rd6, %rd11; ld.global.f32 %f7, [%rd13];
	add.u64 %rd13, %rd7, %rd11; ld.global.f32 %f8, [%rd13];
	mul.f32 %f9, %f7, %f4;
	mul.f32 %f9, %f9, %f8;
	add.u64 %rd13, %rd10, %rd11; st.global.f32 [%rd13], %f9;
	add.u32 %r6, %r6, 256;
	bra L_mtp_wr;

L_mtp_done:
	ret;
}

// ============================================================================
// 10. bonsai_argmax_stage1_f32(logits, blk_val, blk_idx, vocab, batch)
//     grid = (n_blocks=256, batch, 1), block = (256, 1, 1)
//     Deterministic tie-break: lower token index wins.
// ============================================================================
.visible .entry bonsai_argmax_stage1_f32(
	.param .u64 p_logits,
	.param .u64 p_bval,
	.param .u64 p_bidx,
	.param .u32 p_vocab,
	.param .u32 p_batch
)
{
	.shared .align 4 .f32 sm_v[256];
	.shared .align 4 .u32 sm_i[256];
	.reg .pred %p<5>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<10>;
	.reg .f32 %f<6>;

	ld.param.u64 %rd1, [p_logits];
	ld.param.u64 %rd2, [p_bval];
	ld.param.u64 %rd3, [p_bidx];
	ld.param.u32 %r1, [p_vocab];
	ld.param.u32 %r2, [p_batch];

	mov.u32 %r3, %ctaid.x;   // blk
	mov.u32 %r4, %ctaid.y;   // b
	mov.u32 %r5, %tid.x;     // tid (0..255)
	mov.u32 %r6, %nctaid.x;  // n_blocks
	setp.ge.u32 %p1, %r4, %r2;
	@%p1 bra L_am1_done;

	mul.wide.u32 %rd4, %r4, %r1;
	shl.b64 %rd4, %rd4, 2;
	add.u64 %rd5, %rd1, %rd4; // row_logits

	mov.f32 %f0, 0fff7fffff; // best_v = -FLT_MAX
	mov.u32 %r7, 0xffffffff; // best_i

	shl.b32 %r8, %r6, 8;     // stride = n_blocks * 256
	shl.b32 %r9, %r3, 8;
	add.u32 %r9, %r9, %r5;   // i = blk * 256 + tid
L_am1_scan:
	setp.ge.u32 %p2, %r9, %r1;
	@%p2 bra L_am1_red;
	mul.wide.u32 %rd6, %r9, 4;
	add.u64 %rd7, %rd5, %rd6;
	ld.global.f32 %f1, [%rd7];
	setp.gt.f32 %p3, %f1, %f0;
	@%p3 mov.f32 %f0, %f1;
	@%p3 mov.u32 %r7, %r9;
	setp.eq.f32 %p4, %f1, %f0;
	setp.lt.u32 %p3, %r9, %r7;
	and.pred %p3, %p3, %p4;
	@%p3 mov.u32 %r7, %r9;
	add.u32 %r9, %r9, %r8;
	bra L_am1_scan;

L_am1_red:
	mov.u64 %rd6, sm_v;
	mov.u64 %rd7, sm_i;
	mul.wide.u32 %rd8, %r5, 4;
	add.u64 %rd8, %rd6, %rd8;
	st.shared.f32 [%rd8], %f0;
	mul.wide.u32 %rd9, %r5, 4;
	add.u64 %rd9, %rd7, %rd9;
	st.shared.u32 [%rd9], %r7;
	bar.sync 0;

	mov.u32 %r11, 128;
L_am1_tree:
	setp.eq.u32 %p2, %r11, 0;
	@%p2 bra L_am1_write;
	setp.lt.u32 %p3, %r5, %r11;
	@!%p3 bra L_am1_sync;
	add.u32 %r12, %r5, %r11;
	mul.wide.u32 %rd4, %r12, 4;
	add.u64 %rd5, %rd6, %rd4;
	ld.shared.f32 %f2, [%rd5];
	add.u64 %rd5, %rd7, %rd4;
	ld.shared.u32 %r14, [%rd5];
	setp.gt.f32 %p3, %f2, %f0;
	@%p3 mov.f32 %f0, %f2;
	@%p3 mov.u32 %r7, %r14;
	setp.eq.f32 %p4, %f2, %f0;
	setp.lt.u32 %p3, %r14, %r7;
	and.pred %p3, %p3, %p4;
	@%p3 mov.u32 %r7, %r14;
	st.shared.f32 [%rd8], %f0;
	st.shared.u32 [%rd9], %r7;
L_am1_sync:
	bar.sync 0;
	shr.u32 %r11, %r11, 1;
	bra L_am1_tree;

L_am1_write:
	setp.ne.u32 %p2, %r5, 0;
	@%p2 bra L_am1_done;
	mad.lo.u32 %r15, %r4, %r6, %r3;
	mul.wide.u32 %rd8, %r15, 4;
	add.u64 %rd9, %rd2, %rd8; st.global.f32 [%rd9], %f0;
	add.u64 %rd9, %rd3, %rd8; st.global.u32 [%rd9], %r7;

L_am1_done:
	ret;
}

// ============================================================================
// 11. bonsai_argmax_stage2_f32(blk_val, blk_idx, out_ids, n_blocks, batch)
//     grid = (batch, 1, 1), block = (256, 1, 1) (n_blocks <= 256)
// ============================================================================
.visible .entry bonsai_argmax_stage2_f32(
	.param .u64 p_bval,
	.param .u64 p_bidx,
	.param .u64 p_out,
	.param .u32 p_nblk,
	.param .u32 p_batch
)
{
	.shared .align 4 .f32 sm_v[256];
	.shared .align 4 .u32 sm_i[256];
	.reg .pred %p<5>;
	.reg .b32 %r<12>;
	.reg .b64 %rd<10>;
	.reg .f32 %f<4>;

	ld.param.u64 %rd1, [p_bval];
	ld.param.u64 %rd2, [p_bidx];
	ld.param.u64 %rd3, [p_out];
	ld.param.u32 %r1, [p_nblk];
	ld.param.u32 %r2, [p_batch];

	mov.u32 %r3, %ctaid.x; // b
	mov.u32 %r4, %tid.x;   // tid (0..255)
	setp.ge.u32 %p1, %r3, %r2;
	@%p1 bra L_am2_done;

	mov.f32 %f0, 0fff7fffff;
	mov.u32 %r5, 0xffffffff;
	setp.lt.u32 %p2, %r4, %r1;
	@!%p2 bra L_am2_st;
	mad.lo.u32 %r6, %r3, %r1, %r4;
	mul.wide.u32 %rd4, %r6, 4;
	add.u64 %rd5, %rd1, %rd4; ld.global.f32 %f0, [%rd5];
	add.u64 %rd5, %rd2, %rd4; ld.global.u32 %r5, [%rd5];

L_am2_st:
	mov.u64 %rd6, sm_v;
	mov.u64 %rd7, sm_i;
	mul.wide.u32 %rd8, %r4, 4;
	add.u64 %rd8, %rd6, %rd8;
	st.shared.f32 [%rd8], %f0;
	mul.wide.u32 %rd9, %r4, 4;
	add.u64 %rd9, %rd7, %rd9;
	st.shared.u32 [%rd9], %r5;
	bar.sync 0;

	mov.u32 %r8, 128;
L_am2_tree:
	setp.eq.u32 %p2, %r8, 0;
	@%p2 bra L_am2_write;
	setp.lt.u32 %p3, %r4, %r8;
	@!%p3 bra L_am2_sync;
	add.u32 %r9, %r4, %r8;
	mul.wide.u32 %rd4, %r9, 4;
	add.u64 %rd5, %rd6, %rd4;
	ld.shared.f32 %f1, [%rd5];
	add.u64 %rd5, %rd7, %rd4;
	ld.shared.u32 %r11, [%rd5];
	setp.gt.f32 %p3, %f1, %f0;
	@%p3 mov.f32 %f0, %f1;
	@%p3 mov.u32 %r5, %r11;
	setp.eq.f32 %p4, %f1, %f0;
	setp.lt.u32 %p3, %r11, %r5;
	and.pred %p3, %p3, %p4;
	@%p3 mov.u32 %r5, %r11;
	st.shared.f32 [%rd8], %f0;
	st.shared.u32 [%rd9], %r5;
L_am2_sync:
	bar.sync 0;
	shr.u32 %r8, %r8, 1;
	bra L_am2_tree;

L_am2_write:
	setp.ne.u32 %p2, %r4, 0;
	@%p2 bra L_am2_done;
	mul.wide.u32 %rd6, %r3, 4;
	add.u64 %rd7, %rd3, %rd6;
	st.global.u32 [%rd7], %r5;

L_am2_done:
	ret;
}

// ============================================================================
// 12. bonsai_copy_f32(dst, src, dst_off, src_off, n)
//     grid = (ceil(n / 256), 1, 1), block = (256, 1, 1)
// ============================================================================
.visible .entry bonsai_copy_f32(
	.param .u64 p_dst,
	.param .u64 p_src,
	.param .u32 p_doff,
	.param .u32 p_soff,
	.param .u32 p_n
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<8>;
	.reg .f32 %f<2>;

	ld.param.u64 %rd1, [p_dst];
	ld.param.u64 %rd2, [p_src];
	ld.param.u32 %r1, [p_doff];
	ld.param.u32 %r2, [p_soff];
	ld.param.u32 %r3, [p_n];

	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ntid.x;
	mov.u32 %r6, %tid.x;
	mad.lo.u32 %r7, %r4, %r5, %r6;
	setp.ge.u32 %p1, %r7, %r3;
	@%p1 bra L_cp_done;

	add.u32 %r4, %r2, %r7;
	mul.wide.u32 %rd3, %r4, 4;
	add.u64 %rd4, %rd2, %rd3;
	ld.global.f32 %f0, [%rd4];

	add.u32 %r5, %r1, %r7;
	mul.wide.u32 %rd5, %r5, 4;
	add.u64 %rd6, %rd1, %rd5;
	st.global.f32 [%rd6], %f0;

L_cp_done:
	ret;
}

// ============================================================================
// 13. bonsai_zero_f32(dst, n)
//     grid = (ceil(n / 256), 1, 1), block = (256, 1, 1)
// ============================================================================
.visible .entry bonsai_zero_f32(
	.param .u64 p_dst,
	.param .u32 p_n
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<6>;
	.reg .b64 %rd<4>;

	ld.param.u64 %rd1, [p_dst];
	ld.param.u32 %r1, [p_n];

	mov.u32 %r2, %ctaid.x;
	mov.u32 %r3, %ntid.x;
	mov.u32 %r4, %tid.x;
	mad.lo.u32 %r5, %r2, %r3, %r4;
	setp.ge.u32 %p1, %r5, %r1;
	@%p1 bra L_z_done;

	mul.wide.u32 %rd2, %r5, 4;
	add.u64 %rd3, %rd1, %rd2;
	st.global.f32 [%rd3], 0f00000000;

L_z_done:
	ret;
}

// ============================================================================
// 14. bonsai_gdn_alpha_beta_decay_f32(w_alpha, w_beta, x, ssm_a, dt_bias,
//         decay_out, beta_out, nv, k, batch)
//     The ssm_alpha and ssm_beta GEMVs and the decay and beta gates in one
//     launch, 4 value heads and 8 tokens to a CTA: a thread loads its four
//     columns of each head's two weight rows once an iteration and takes them
//     against each token's x, so the weights are read once for 8 tokens and
//     x once for 4 heads. A (head, token) pair's two sums are made in one
//     order whatever the batch: thread j takes columns 4 (j + 256 i) .. + 3 in
//     turn for i = 0, 1, ..; then lanes 16, 8, 4, 2, 1 apart; then the eight
//     warps in turn. A head or token past the end reads the last one's row
//     again and stores nothing. Kernels 24 and 25 are the same sums in the
//     same order with fewer heads and tokens to a CTA, for small batches.
//     grid = (ceil(nv / 4), ceil(batch / 8), 1), block = (256, 1, 1);
//     requires k % 4 == 0.
// ============================================================================
.visible .entry bonsai_gdn_alpha_beta_decay_f32(
	.param .u64 p_wa,
	.param .u64 p_wb,
	.param .u64 p_x,
	.param .u64 p_ssma,
	.param .u64 p_dtb,
	.param .u64 p_dec,
	.param .u64 p_bet,
	.param .u32 p_nv,
	.param .u32 p_k,
	.param .u32 p_batch
)
{
	.shared .align 4 .f32 sm_a[256];
	.shared .align 4 .f32 sm_b[256];
	.reg .pred %p<3>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<34>;
	.reg .f32 %f<128>;

	ld.param.u64 %rd1, [p_wa];
	ld.param.u64 %rd2, [p_wb];
	ld.param.u64 %rd3, [p_x];
	ld.param.u64 %rd4, [p_ssma];
	ld.param.u64 %rd5, [p_dtb];
	ld.param.u64 %rd6, [p_dec];
	ld.param.u64 %rd7, [p_bet];
	ld.param.u32 %r1, [p_nv];
	ld.param.u32 %r2, [p_k];
	ld.param.u32 %r3, [p_batch];

	mov.u32 %r4, %ctaid.x;
	shl.b32 %r4, %r4, 2;  // the CTA's first head
	mov.u32 %r5, %ctaid.y;
	shl.b32 %r5, %r5, 3;  // and first token
	mov.u32 %r6, %tid.x;   // 0..255
	setp.ge.u32 %p1, %r4, %r1;
	@%p1 bra L_abd_done;
	setp.ge.u32 %p1, %r5, %r3;
	@%p1 bra L_abd_done;

	// Row bases (bytes); a head or token past the end takes the last one's row
	sub.u32 %r12, %r1, 1;
	sub.u32 %r13, %r3, 1;
	add.u32 %r14, %r4, 0; min.u32 %r14, %r14, %r12;
	mul.wide.u32 %rd8, %r14, %r2; shl.b64 %rd8, %rd8, 2;
	add.u64 %rd18, %rd1, %rd8; add.u64 %rd19, %rd2, %rd8;
	add.u32 %r14, %r4, 1; min.u32 %r14, %r14, %r12;
	mul.wide.u32 %rd8, %r14, %r2; shl.b64 %rd8, %rd8, 2;
	add.u64 %rd20, %rd1, %rd8; add.u64 %rd21, %rd2, %rd8;
	add.u32 %r14, %r4, 2; min.u32 %r14, %r14, %r12;
	mul.wide.u32 %rd8, %r14, %r2; shl.b64 %rd8, %rd8, 2;
	add.u64 %rd22, %rd1, %rd8; add.u64 %rd23, %rd2, %rd8;
	add.u32 %r14, %r4, 3; min.u32 %r14, %r14, %r12;
	mul.wide.u32 %rd8, %r14, %r2; shl.b64 %rd8, %rd8, 2;
	add.u64 %rd24, %rd1, %rd8; add.u64 %rd25, %rd2, %rd8;
	add.u32 %r14, %r5, 0; min.u32 %r14, %r14, %r13;
	mul.wide.u32 %rd11, %r14, %r2; shl.b64 %rd11, %rd11, 2;
	add.u64 %rd26, %rd3, %rd11;
	add.u32 %r14, %r5, 1; min.u32 %r14, %r14, %r13;
	mul.wide.u32 %rd11, %r14, %r2; shl.b64 %rd11, %rd11, 2;
	add.u64 %rd27, %rd3, %rd11;
	add.u32 %r14, %r5, 2; min.u32 %r14, %r14, %r13;
	mul.wide.u32 %rd11, %r14, %r2; shl.b64 %rd11, %rd11, 2;
	add.u64 %rd28, %rd3, %rd11;
	add.u32 %r14, %r5, 3; min.u32 %r14, %r14, %r13;
	mul.wide.u32 %rd11, %r14, %r2; shl.b64 %rd11, %rd11, 2;
	add.u64 %rd29, %rd3, %rd11;
	add.u32 %r14, %r5, 4; min.u32 %r14, %r14, %r13;
	mul.wide.u32 %rd11, %r14, %r2; shl.b64 %rd11, %rd11, 2;
	add.u64 %rd30, %rd3, %rd11;
	add.u32 %r14, %r5, 5; min.u32 %r14, %r14, %r13;
	mul.wide.u32 %rd11, %r14, %r2; shl.b64 %rd11, %rd11, 2;
	add.u64 %rd31, %rd3, %rd11;
	add.u32 %r14, %r5, 6; min.u32 %r14, %r14, %r13;
	mul.wide.u32 %rd11, %r14, %r2; shl.b64 %rd11, %rd11, 2;
	add.u64 %rd32, %rd3, %rd11;
	add.u32 %r14, %r5, 7; min.u32 %r14, %r14, %r13;
	mul.wide.u32 %rd11, %r14, %r2; shl.b64 %rd11, %rd11, 2;
	add.u64 %rd33, %rd3, %rd11;

	shr.u32 %r7, %r2, 2; // k4 = k / 4
	mov.f32 %f32, 0f00000000; mov.f32 %f33, 0f00000000;
	mov.f32 %f34, 0f00000000; mov.f32 %f35, 0f00000000;
	mov.f32 %f36, 0f00000000; mov.f32 %f37, 0f00000000;
	mov.f32 %f38, 0f00000000; mov.f32 %f39, 0f00000000;
	mov.f32 %f40, 0f00000000; mov.f32 %f41, 0f00000000;
	mov.f32 %f42, 0f00000000; mov.f32 %f43, 0f00000000;
	mov.f32 %f44, 0f00000000; mov.f32 %f45, 0f00000000;
	mov.f32 %f46, 0f00000000; mov.f32 %f47, 0f00000000;
	mov.f32 %f48, 0f00000000; mov.f32 %f49, 0f00000000;
	mov.f32 %f50, 0f00000000; mov.f32 %f51, 0f00000000;
	mov.f32 %f52, 0f00000000; mov.f32 %f53, 0f00000000;
	mov.f32 %f54, 0f00000000; mov.f32 %f55, 0f00000000;
	mov.f32 %f56, 0f00000000; mov.f32 %f57, 0f00000000;
	mov.f32 %f58, 0f00000000; mov.f32 %f59, 0f00000000;
	mov.f32 %f60, 0f00000000; mov.f32 %f61, 0f00000000;
	mov.f32 %f62, 0f00000000; mov.f32 %f63, 0f00000000;
	mov.f32 %f64, 0f00000000; mov.f32 %f65, 0f00000000;
	mov.f32 %f66, 0f00000000; mov.f32 %f67, 0f00000000;
	mov.f32 %f68, 0f00000000; mov.f32 %f69, 0f00000000;
	mov.f32 %f70, 0f00000000; mov.f32 %f71, 0f00000000;
	mov.f32 %f72, 0f00000000; mov.f32 %f73, 0f00000000;
	mov.f32 %f74, 0f00000000; mov.f32 %f75, 0f00000000;
	mov.f32 %f76, 0f00000000; mov.f32 %f77, 0f00000000;
	mov.f32 %f78, 0f00000000; mov.f32 %f79, 0f00000000;
	mov.f32 %f80, 0f00000000; mov.f32 %f81, 0f00000000;
	mov.f32 %f82, 0f00000000; mov.f32 %f83, 0f00000000;
	mov.f32 %f84, 0f00000000; mov.f32 %f85, 0f00000000;
	mov.f32 %f86, 0f00000000; mov.f32 %f87, 0f00000000;
	mov.f32 %f88, 0f00000000; mov.f32 %f89, 0f00000000;
	mov.f32 %f90, 0f00000000; mov.f32 %f91, 0f00000000;
	mov.f32 %f92, 0f00000000; mov.f32 %f93, 0f00000000;
	mov.f32 %f94, 0f00000000; mov.f32 %f95, 0f00000000;
	mov.u32 %r8, %r6;
L_abd_loop:
	setp.ge.u32 %p2, %r8, %r7;
	@%p2 bra L_abd_red;
	mul.wide.u32 %rd13, %r8, 16;
	add.u64 %rd14, %rd18, %rd13; ld.global.nc.v4.f32 {%f96, %f97, %f98, %f99}, [%rd14];
	add.u64 %rd14, %rd19, %rd13; ld.global.nc.v4.f32 {%f100, %f101, %f102, %f103}, [%rd14];
	add.u64 %rd14, %rd20, %rd13; ld.global.nc.v4.f32 {%f104, %f105, %f106, %f107}, [%rd14];
	add.u64 %rd14, %rd21, %rd13; ld.global.nc.v4.f32 {%f108, %f109, %f110, %f111}, [%rd14];
	add.u64 %rd14, %rd22, %rd13; ld.global.nc.v4.f32 {%f112, %f113, %f114, %f115}, [%rd14];
	add.u64 %rd14, %rd23, %rd13; ld.global.nc.v4.f32 {%f116, %f117, %f118, %f119}, [%rd14];
	add.u64 %rd14, %rd24, %rd13; ld.global.nc.v4.f32 {%f120, %f121, %f122, %f123}, [%rd14];
	add.u64 %rd14, %rd25, %rd13; ld.global.nc.v4.f32 {%f124, %f125, %f126, %f127}, [%rd14];
	add.u64 %rd14, %rd26, %rd13; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd14];
	fma.rn.f32 %f32, %f2, %f96, %f32;
	fma.rn.f32 %f32, %f3, %f97, %f32;
	fma.rn.f32 %f32, %f4, %f98, %f32;
	fma.rn.f32 %f32, %f5, %f99, %f32;
	fma.rn.f32 %f33, %f2, %f100, %f33;
	fma.rn.f32 %f33, %f3, %f101, %f33;
	fma.rn.f32 %f33, %f4, %f102, %f33;
	fma.rn.f32 %f33, %f5, %f103, %f33;
	fma.rn.f32 %f48, %f2, %f104, %f48;
	fma.rn.f32 %f48, %f3, %f105, %f48;
	fma.rn.f32 %f48, %f4, %f106, %f48;
	fma.rn.f32 %f48, %f5, %f107, %f48;
	fma.rn.f32 %f49, %f2, %f108, %f49;
	fma.rn.f32 %f49, %f3, %f109, %f49;
	fma.rn.f32 %f49, %f4, %f110, %f49;
	fma.rn.f32 %f49, %f5, %f111, %f49;
	fma.rn.f32 %f64, %f2, %f112, %f64;
	fma.rn.f32 %f64, %f3, %f113, %f64;
	fma.rn.f32 %f64, %f4, %f114, %f64;
	fma.rn.f32 %f64, %f5, %f115, %f64;
	fma.rn.f32 %f65, %f2, %f116, %f65;
	fma.rn.f32 %f65, %f3, %f117, %f65;
	fma.rn.f32 %f65, %f4, %f118, %f65;
	fma.rn.f32 %f65, %f5, %f119, %f65;
	fma.rn.f32 %f80, %f2, %f120, %f80;
	fma.rn.f32 %f80, %f3, %f121, %f80;
	fma.rn.f32 %f80, %f4, %f122, %f80;
	fma.rn.f32 %f80, %f5, %f123, %f80;
	fma.rn.f32 %f81, %f2, %f124, %f81;
	fma.rn.f32 %f81, %f3, %f125, %f81;
	fma.rn.f32 %f81, %f4, %f126, %f81;
	fma.rn.f32 %f81, %f5, %f127, %f81;
	add.u64 %rd14, %rd27, %rd13; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd14];
	fma.rn.f32 %f34, %f2, %f96, %f34;
	fma.rn.f32 %f34, %f3, %f97, %f34;
	fma.rn.f32 %f34, %f4, %f98, %f34;
	fma.rn.f32 %f34, %f5, %f99, %f34;
	fma.rn.f32 %f35, %f2, %f100, %f35;
	fma.rn.f32 %f35, %f3, %f101, %f35;
	fma.rn.f32 %f35, %f4, %f102, %f35;
	fma.rn.f32 %f35, %f5, %f103, %f35;
	fma.rn.f32 %f50, %f2, %f104, %f50;
	fma.rn.f32 %f50, %f3, %f105, %f50;
	fma.rn.f32 %f50, %f4, %f106, %f50;
	fma.rn.f32 %f50, %f5, %f107, %f50;
	fma.rn.f32 %f51, %f2, %f108, %f51;
	fma.rn.f32 %f51, %f3, %f109, %f51;
	fma.rn.f32 %f51, %f4, %f110, %f51;
	fma.rn.f32 %f51, %f5, %f111, %f51;
	fma.rn.f32 %f66, %f2, %f112, %f66;
	fma.rn.f32 %f66, %f3, %f113, %f66;
	fma.rn.f32 %f66, %f4, %f114, %f66;
	fma.rn.f32 %f66, %f5, %f115, %f66;
	fma.rn.f32 %f67, %f2, %f116, %f67;
	fma.rn.f32 %f67, %f3, %f117, %f67;
	fma.rn.f32 %f67, %f4, %f118, %f67;
	fma.rn.f32 %f67, %f5, %f119, %f67;
	fma.rn.f32 %f82, %f2, %f120, %f82;
	fma.rn.f32 %f82, %f3, %f121, %f82;
	fma.rn.f32 %f82, %f4, %f122, %f82;
	fma.rn.f32 %f82, %f5, %f123, %f82;
	fma.rn.f32 %f83, %f2, %f124, %f83;
	fma.rn.f32 %f83, %f3, %f125, %f83;
	fma.rn.f32 %f83, %f4, %f126, %f83;
	fma.rn.f32 %f83, %f5, %f127, %f83;
	add.u64 %rd14, %rd28, %rd13; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd14];
	fma.rn.f32 %f36, %f2, %f96, %f36;
	fma.rn.f32 %f36, %f3, %f97, %f36;
	fma.rn.f32 %f36, %f4, %f98, %f36;
	fma.rn.f32 %f36, %f5, %f99, %f36;
	fma.rn.f32 %f37, %f2, %f100, %f37;
	fma.rn.f32 %f37, %f3, %f101, %f37;
	fma.rn.f32 %f37, %f4, %f102, %f37;
	fma.rn.f32 %f37, %f5, %f103, %f37;
	fma.rn.f32 %f52, %f2, %f104, %f52;
	fma.rn.f32 %f52, %f3, %f105, %f52;
	fma.rn.f32 %f52, %f4, %f106, %f52;
	fma.rn.f32 %f52, %f5, %f107, %f52;
	fma.rn.f32 %f53, %f2, %f108, %f53;
	fma.rn.f32 %f53, %f3, %f109, %f53;
	fma.rn.f32 %f53, %f4, %f110, %f53;
	fma.rn.f32 %f53, %f5, %f111, %f53;
	fma.rn.f32 %f68, %f2, %f112, %f68;
	fma.rn.f32 %f68, %f3, %f113, %f68;
	fma.rn.f32 %f68, %f4, %f114, %f68;
	fma.rn.f32 %f68, %f5, %f115, %f68;
	fma.rn.f32 %f69, %f2, %f116, %f69;
	fma.rn.f32 %f69, %f3, %f117, %f69;
	fma.rn.f32 %f69, %f4, %f118, %f69;
	fma.rn.f32 %f69, %f5, %f119, %f69;
	fma.rn.f32 %f84, %f2, %f120, %f84;
	fma.rn.f32 %f84, %f3, %f121, %f84;
	fma.rn.f32 %f84, %f4, %f122, %f84;
	fma.rn.f32 %f84, %f5, %f123, %f84;
	fma.rn.f32 %f85, %f2, %f124, %f85;
	fma.rn.f32 %f85, %f3, %f125, %f85;
	fma.rn.f32 %f85, %f4, %f126, %f85;
	fma.rn.f32 %f85, %f5, %f127, %f85;
	add.u64 %rd14, %rd29, %rd13; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd14];
	fma.rn.f32 %f38, %f2, %f96, %f38;
	fma.rn.f32 %f38, %f3, %f97, %f38;
	fma.rn.f32 %f38, %f4, %f98, %f38;
	fma.rn.f32 %f38, %f5, %f99, %f38;
	fma.rn.f32 %f39, %f2, %f100, %f39;
	fma.rn.f32 %f39, %f3, %f101, %f39;
	fma.rn.f32 %f39, %f4, %f102, %f39;
	fma.rn.f32 %f39, %f5, %f103, %f39;
	fma.rn.f32 %f54, %f2, %f104, %f54;
	fma.rn.f32 %f54, %f3, %f105, %f54;
	fma.rn.f32 %f54, %f4, %f106, %f54;
	fma.rn.f32 %f54, %f5, %f107, %f54;
	fma.rn.f32 %f55, %f2, %f108, %f55;
	fma.rn.f32 %f55, %f3, %f109, %f55;
	fma.rn.f32 %f55, %f4, %f110, %f55;
	fma.rn.f32 %f55, %f5, %f111, %f55;
	fma.rn.f32 %f70, %f2, %f112, %f70;
	fma.rn.f32 %f70, %f3, %f113, %f70;
	fma.rn.f32 %f70, %f4, %f114, %f70;
	fma.rn.f32 %f70, %f5, %f115, %f70;
	fma.rn.f32 %f71, %f2, %f116, %f71;
	fma.rn.f32 %f71, %f3, %f117, %f71;
	fma.rn.f32 %f71, %f4, %f118, %f71;
	fma.rn.f32 %f71, %f5, %f119, %f71;
	fma.rn.f32 %f86, %f2, %f120, %f86;
	fma.rn.f32 %f86, %f3, %f121, %f86;
	fma.rn.f32 %f86, %f4, %f122, %f86;
	fma.rn.f32 %f86, %f5, %f123, %f86;
	fma.rn.f32 %f87, %f2, %f124, %f87;
	fma.rn.f32 %f87, %f3, %f125, %f87;
	fma.rn.f32 %f87, %f4, %f126, %f87;
	fma.rn.f32 %f87, %f5, %f127, %f87;
	add.u64 %rd14, %rd30, %rd13; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd14];
	fma.rn.f32 %f40, %f2, %f96, %f40;
	fma.rn.f32 %f40, %f3, %f97, %f40;
	fma.rn.f32 %f40, %f4, %f98, %f40;
	fma.rn.f32 %f40, %f5, %f99, %f40;
	fma.rn.f32 %f41, %f2, %f100, %f41;
	fma.rn.f32 %f41, %f3, %f101, %f41;
	fma.rn.f32 %f41, %f4, %f102, %f41;
	fma.rn.f32 %f41, %f5, %f103, %f41;
	fma.rn.f32 %f56, %f2, %f104, %f56;
	fma.rn.f32 %f56, %f3, %f105, %f56;
	fma.rn.f32 %f56, %f4, %f106, %f56;
	fma.rn.f32 %f56, %f5, %f107, %f56;
	fma.rn.f32 %f57, %f2, %f108, %f57;
	fma.rn.f32 %f57, %f3, %f109, %f57;
	fma.rn.f32 %f57, %f4, %f110, %f57;
	fma.rn.f32 %f57, %f5, %f111, %f57;
	fma.rn.f32 %f72, %f2, %f112, %f72;
	fma.rn.f32 %f72, %f3, %f113, %f72;
	fma.rn.f32 %f72, %f4, %f114, %f72;
	fma.rn.f32 %f72, %f5, %f115, %f72;
	fma.rn.f32 %f73, %f2, %f116, %f73;
	fma.rn.f32 %f73, %f3, %f117, %f73;
	fma.rn.f32 %f73, %f4, %f118, %f73;
	fma.rn.f32 %f73, %f5, %f119, %f73;
	fma.rn.f32 %f88, %f2, %f120, %f88;
	fma.rn.f32 %f88, %f3, %f121, %f88;
	fma.rn.f32 %f88, %f4, %f122, %f88;
	fma.rn.f32 %f88, %f5, %f123, %f88;
	fma.rn.f32 %f89, %f2, %f124, %f89;
	fma.rn.f32 %f89, %f3, %f125, %f89;
	fma.rn.f32 %f89, %f4, %f126, %f89;
	fma.rn.f32 %f89, %f5, %f127, %f89;
	add.u64 %rd14, %rd31, %rd13; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd14];
	fma.rn.f32 %f42, %f2, %f96, %f42;
	fma.rn.f32 %f42, %f3, %f97, %f42;
	fma.rn.f32 %f42, %f4, %f98, %f42;
	fma.rn.f32 %f42, %f5, %f99, %f42;
	fma.rn.f32 %f43, %f2, %f100, %f43;
	fma.rn.f32 %f43, %f3, %f101, %f43;
	fma.rn.f32 %f43, %f4, %f102, %f43;
	fma.rn.f32 %f43, %f5, %f103, %f43;
	fma.rn.f32 %f58, %f2, %f104, %f58;
	fma.rn.f32 %f58, %f3, %f105, %f58;
	fma.rn.f32 %f58, %f4, %f106, %f58;
	fma.rn.f32 %f58, %f5, %f107, %f58;
	fma.rn.f32 %f59, %f2, %f108, %f59;
	fma.rn.f32 %f59, %f3, %f109, %f59;
	fma.rn.f32 %f59, %f4, %f110, %f59;
	fma.rn.f32 %f59, %f5, %f111, %f59;
	fma.rn.f32 %f74, %f2, %f112, %f74;
	fma.rn.f32 %f74, %f3, %f113, %f74;
	fma.rn.f32 %f74, %f4, %f114, %f74;
	fma.rn.f32 %f74, %f5, %f115, %f74;
	fma.rn.f32 %f75, %f2, %f116, %f75;
	fma.rn.f32 %f75, %f3, %f117, %f75;
	fma.rn.f32 %f75, %f4, %f118, %f75;
	fma.rn.f32 %f75, %f5, %f119, %f75;
	fma.rn.f32 %f90, %f2, %f120, %f90;
	fma.rn.f32 %f90, %f3, %f121, %f90;
	fma.rn.f32 %f90, %f4, %f122, %f90;
	fma.rn.f32 %f90, %f5, %f123, %f90;
	fma.rn.f32 %f91, %f2, %f124, %f91;
	fma.rn.f32 %f91, %f3, %f125, %f91;
	fma.rn.f32 %f91, %f4, %f126, %f91;
	fma.rn.f32 %f91, %f5, %f127, %f91;
	add.u64 %rd14, %rd32, %rd13; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd14];
	fma.rn.f32 %f44, %f2, %f96, %f44;
	fma.rn.f32 %f44, %f3, %f97, %f44;
	fma.rn.f32 %f44, %f4, %f98, %f44;
	fma.rn.f32 %f44, %f5, %f99, %f44;
	fma.rn.f32 %f45, %f2, %f100, %f45;
	fma.rn.f32 %f45, %f3, %f101, %f45;
	fma.rn.f32 %f45, %f4, %f102, %f45;
	fma.rn.f32 %f45, %f5, %f103, %f45;
	fma.rn.f32 %f60, %f2, %f104, %f60;
	fma.rn.f32 %f60, %f3, %f105, %f60;
	fma.rn.f32 %f60, %f4, %f106, %f60;
	fma.rn.f32 %f60, %f5, %f107, %f60;
	fma.rn.f32 %f61, %f2, %f108, %f61;
	fma.rn.f32 %f61, %f3, %f109, %f61;
	fma.rn.f32 %f61, %f4, %f110, %f61;
	fma.rn.f32 %f61, %f5, %f111, %f61;
	fma.rn.f32 %f76, %f2, %f112, %f76;
	fma.rn.f32 %f76, %f3, %f113, %f76;
	fma.rn.f32 %f76, %f4, %f114, %f76;
	fma.rn.f32 %f76, %f5, %f115, %f76;
	fma.rn.f32 %f77, %f2, %f116, %f77;
	fma.rn.f32 %f77, %f3, %f117, %f77;
	fma.rn.f32 %f77, %f4, %f118, %f77;
	fma.rn.f32 %f77, %f5, %f119, %f77;
	fma.rn.f32 %f92, %f2, %f120, %f92;
	fma.rn.f32 %f92, %f3, %f121, %f92;
	fma.rn.f32 %f92, %f4, %f122, %f92;
	fma.rn.f32 %f92, %f5, %f123, %f92;
	fma.rn.f32 %f93, %f2, %f124, %f93;
	fma.rn.f32 %f93, %f3, %f125, %f93;
	fma.rn.f32 %f93, %f4, %f126, %f93;
	fma.rn.f32 %f93, %f5, %f127, %f93;
	add.u64 %rd14, %rd33, %rd13; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd14];
	fma.rn.f32 %f46, %f2, %f96, %f46;
	fma.rn.f32 %f46, %f3, %f97, %f46;
	fma.rn.f32 %f46, %f4, %f98, %f46;
	fma.rn.f32 %f46, %f5, %f99, %f46;
	fma.rn.f32 %f47, %f2, %f100, %f47;
	fma.rn.f32 %f47, %f3, %f101, %f47;
	fma.rn.f32 %f47, %f4, %f102, %f47;
	fma.rn.f32 %f47, %f5, %f103, %f47;
	fma.rn.f32 %f62, %f2, %f104, %f62;
	fma.rn.f32 %f62, %f3, %f105, %f62;
	fma.rn.f32 %f62, %f4, %f106, %f62;
	fma.rn.f32 %f62, %f5, %f107, %f62;
	fma.rn.f32 %f63, %f2, %f108, %f63;
	fma.rn.f32 %f63, %f3, %f109, %f63;
	fma.rn.f32 %f63, %f4, %f110, %f63;
	fma.rn.f32 %f63, %f5, %f111, %f63;
	fma.rn.f32 %f78, %f2, %f112, %f78;
	fma.rn.f32 %f78, %f3, %f113, %f78;
	fma.rn.f32 %f78, %f4, %f114, %f78;
	fma.rn.f32 %f78, %f5, %f115, %f78;
	fma.rn.f32 %f79, %f2, %f116, %f79;
	fma.rn.f32 %f79, %f3, %f117, %f79;
	fma.rn.f32 %f79, %f4, %f118, %f79;
	fma.rn.f32 %f79, %f5, %f119, %f79;
	fma.rn.f32 %f94, %f2, %f120, %f94;
	fma.rn.f32 %f94, %f3, %f121, %f94;
	fma.rn.f32 %f94, %f4, %f122, %f94;
	fma.rn.f32 %f94, %f5, %f123, %f94;
	fma.rn.f32 %f95, %f2, %f124, %f95;
	fma.rn.f32 %f95, %f3, %f125, %f95;
	fma.rn.f32 %f95, %f4, %f126, %f95;
	fma.rn.f32 %f95, %f5, %f127, %f95;
	add.u32 %r8, %r8, 256;
	bra L_abd_loop;

L_abd_red:
	shfl.sync.bfly.b32 %f2, %f32, 16, 31, 0xffffffff; add.f32 %f32, %f32, %f2; shfl.sync.bfly.b32 %f2, %f32, 8, 31, 0xffffffff; add.f32 %f32, %f32, %f2; shfl.sync.bfly.b32 %f2, %f32, 4, 31, 0xffffffff; add.f32 %f32, %f32, %f2; shfl.sync.bfly.b32 %f2, %f32, 2, 31, 0xffffffff; add.f32 %f32, %f32, %f2; shfl.sync.bfly.b32 %f2, %f32, 1, 31, 0xffffffff; add.f32 %f32, %f32, %f2;
	shfl.sync.bfly.b32 %f2, %f33, 16, 31, 0xffffffff; add.f32 %f33, %f33, %f2; shfl.sync.bfly.b32 %f2, %f33, 8, 31, 0xffffffff; add.f32 %f33, %f33, %f2; shfl.sync.bfly.b32 %f2, %f33, 4, 31, 0xffffffff; add.f32 %f33, %f33, %f2; shfl.sync.bfly.b32 %f2, %f33, 2, 31, 0xffffffff; add.f32 %f33, %f33, %f2; shfl.sync.bfly.b32 %f2, %f33, 1, 31, 0xffffffff; add.f32 %f33, %f33, %f2;
	shfl.sync.bfly.b32 %f2, %f34, 16, 31, 0xffffffff; add.f32 %f34, %f34, %f2; shfl.sync.bfly.b32 %f2, %f34, 8, 31, 0xffffffff; add.f32 %f34, %f34, %f2; shfl.sync.bfly.b32 %f2, %f34, 4, 31, 0xffffffff; add.f32 %f34, %f34, %f2; shfl.sync.bfly.b32 %f2, %f34, 2, 31, 0xffffffff; add.f32 %f34, %f34, %f2; shfl.sync.bfly.b32 %f2, %f34, 1, 31, 0xffffffff; add.f32 %f34, %f34, %f2;
	shfl.sync.bfly.b32 %f2, %f35, 16, 31, 0xffffffff; add.f32 %f35, %f35, %f2; shfl.sync.bfly.b32 %f2, %f35, 8, 31, 0xffffffff; add.f32 %f35, %f35, %f2; shfl.sync.bfly.b32 %f2, %f35, 4, 31, 0xffffffff; add.f32 %f35, %f35, %f2; shfl.sync.bfly.b32 %f2, %f35, 2, 31, 0xffffffff; add.f32 %f35, %f35, %f2; shfl.sync.bfly.b32 %f2, %f35, 1, 31, 0xffffffff; add.f32 %f35, %f35, %f2;
	shfl.sync.bfly.b32 %f2, %f36, 16, 31, 0xffffffff; add.f32 %f36, %f36, %f2; shfl.sync.bfly.b32 %f2, %f36, 8, 31, 0xffffffff; add.f32 %f36, %f36, %f2; shfl.sync.bfly.b32 %f2, %f36, 4, 31, 0xffffffff; add.f32 %f36, %f36, %f2; shfl.sync.bfly.b32 %f2, %f36, 2, 31, 0xffffffff; add.f32 %f36, %f36, %f2; shfl.sync.bfly.b32 %f2, %f36, 1, 31, 0xffffffff; add.f32 %f36, %f36, %f2;
	shfl.sync.bfly.b32 %f2, %f37, 16, 31, 0xffffffff; add.f32 %f37, %f37, %f2; shfl.sync.bfly.b32 %f2, %f37, 8, 31, 0xffffffff; add.f32 %f37, %f37, %f2; shfl.sync.bfly.b32 %f2, %f37, 4, 31, 0xffffffff; add.f32 %f37, %f37, %f2; shfl.sync.bfly.b32 %f2, %f37, 2, 31, 0xffffffff; add.f32 %f37, %f37, %f2; shfl.sync.bfly.b32 %f2, %f37, 1, 31, 0xffffffff; add.f32 %f37, %f37, %f2;
	shfl.sync.bfly.b32 %f2, %f38, 16, 31, 0xffffffff; add.f32 %f38, %f38, %f2; shfl.sync.bfly.b32 %f2, %f38, 8, 31, 0xffffffff; add.f32 %f38, %f38, %f2; shfl.sync.bfly.b32 %f2, %f38, 4, 31, 0xffffffff; add.f32 %f38, %f38, %f2; shfl.sync.bfly.b32 %f2, %f38, 2, 31, 0xffffffff; add.f32 %f38, %f38, %f2; shfl.sync.bfly.b32 %f2, %f38, 1, 31, 0xffffffff; add.f32 %f38, %f38, %f2;
	shfl.sync.bfly.b32 %f2, %f39, 16, 31, 0xffffffff; add.f32 %f39, %f39, %f2; shfl.sync.bfly.b32 %f2, %f39, 8, 31, 0xffffffff; add.f32 %f39, %f39, %f2; shfl.sync.bfly.b32 %f2, %f39, 4, 31, 0xffffffff; add.f32 %f39, %f39, %f2; shfl.sync.bfly.b32 %f2, %f39, 2, 31, 0xffffffff; add.f32 %f39, %f39, %f2; shfl.sync.bfly.b32 %f2, %f39, 1, 31, 0xffffffff; add.f32 %f39, %f39, %f2;
	shfl.sync.bfly.b32 %f2, %f40, 16, 31, 0xffffffff; add.f32 %f40, %f40, %f2; shfl.sync.bfly.b32 %f2, %f40, 8, 31, 0xffffffff; add.f32 %f40, %f40, %f2; shfl.sync.bfly.b32 %f2, %f40, 4, 31, 0xffffffff; add.f32 %f40, %f40, %f2; shfl.sync.bfly.b32 %f2, %f40, 2, 31, 0xffffffff; add.f32 %f40, %f40, %f2; shfl.sync.bfly.b32 %f2, %f40, 1, 31, 0xffffffff; add.f32 %f40, %f40, %f2;
	shfl.sync.bfly.b32 %f2, %f41, 16, 31, 0xffffffff; add.f32 %f41, %f41, %f2; shfl.sync.bfly.b32 %f2, %f41, 8, 31, 0xffffffff; add.f32 %f41, %f41, %f2; shfl.sync.bfly.b32 %f2, %f41, 4, 31, 0xffffffff; add.f32 %f41, %f41, %f2; shfl.sync.bfly.b32 %f2, %f41, 2, 31, 0xffffffff; add.f32 %f41, %f41, %f2; shfl.sync.bfly.b32 %f2, %f41, 1, 31, 0xffffffff; add.f32 %f41, %f41, %f2;
	shfl.sync.bfly.b32 %f2, %f42, 16, 31, 0xffffffff; add.f32 %f42, %f42, %f2; shfl.sync.bfly.b32 %f2, %f42, 8, 31, 0xffffffff; add.f32 %f42, %f42, %f2; shfl.sync.bfly.b32 %f2, %f42, 4, 31, 0xffffffff; add.f32 %f42, %f42, %f2; shfl.sync.bfly.b32 %f2, %f42, 2, 31, 0xffffffff; add.f32 %f42, %f42, %f2; shfl.sync.bfly.b32 %f2, %f42, 1, 31, 0xffffffff; add.f32 %f42, %f42, %f2;
	shfl.sync.bfly.b32 %f2, %f43, 16, 31, 0xffffffff; add.f32 %f43, %f43, %f2; shfl.sync.bfly.b32 %f2, %f43, 8, 31, 0xffffffff; add.f32 %f43, %f43, %f2; shfl.sync.bfly.b32 %f2, %f43, 4, 31, 0xffffffff; add.f32 %f43, %f43, %f2; shfl.sync.bfly.b32 %f2, %f43, 2, 31, 0xffffffff; add.f32 %f43, %f43, %f2; shfl.sync.bfly.b32 %f2, %f43, 1, 31, 0xffffffff; add.f32 %f43, %f43, %f2;
	shfl.sync.bfly.b32 %f2, %f44, 16, 31, 0xffffffff; add.f32 %f44, %f44, %f2; shfl.sync.bfly.b32 %f2, %f44, 8, 31, 0xffffffff; add.f32 %f44, %f44, %f2; shfl.sync.bfly.b32 %f2, %f44, 4, 31, 0xffffffff; add.f32 %f44, %f44, %f2; shfl.sync.bfly.b32 %f2, %f44, 2, 31, 0xffffffff; add.f32 %f44, %f44, %f2; shfl.sync.bfly.b32 %f2, %f44, 1, 31, 0xffffffff; add.f32 %f44, %f44, %f2;
	shfl.sync.bfly.b32 %f2, %f45, 16, 31, 0xffffffff; add.f32 %f45, %f45, %f2; shfl.sync.bfly.b32 %f2, %f45, 8, 31, 0xffffffff; add.f32 %f45, %f45, %f2; shfl.sync.bfly.b32 %f2, %f45, 4, 31, 0xffffffff; add.f32 %f45, %f45, %f2; shfl.sync.bfly.b32 %f2, %f45, 2, 31, 0xffffffff; add.f32 %f45, %f45, %f2; shfl.sync.bfly.b32 %f2, %f45, 1, 31, 0xffffffff; add.f32 %f45, %f45, %f2;
	shfl.sync.bfly.b32 %f2, %f46, 16, 31, 0xffffffff; add.f32 %f46, %f46, %f2; shfl.sync.bfly.b32 %f2, %f46, 8, 31, 0xffffffff; add.f32 %f46, %f46, %f2; shfl.sync.bfly.b32 %f2, %f46, 4, 31, 0xffffffff; add.f32 %f46, %f46, %f2; shfl.sync.bfly.b32 %f2, %f46, 2, 31, 0xffffffff; add.f32 %f46, %f46, %f2; shfl.sync.bfly.b32 %f2, %f46, 1, 31, 0xffffffff; add.f32 %f46, %f46, %f2;
	shfl.sync.bfly.b32 %f2, %f47, 16, 31, 0xffffffff; add.f32 %f47, %f47, %f2; shfl.sync.bfly.b32 %f2, %f47, 8, 31, 0xffffffff; add.f32 %f47, %f47, %f2; shfl.sync.bfly.b32 %f2, %f47, 4, 31, 0xffffffff; add.f32 %f47, %f47, %f2; shfl.sync.bfly.b32 %f2, %f47, 2, 31, 0xffffffff; add.f32 %f47, %f47, %f2; shfl.sync.bfly.b32 %f2, %f47, 1, 31, 0xffffffff; add.f32 %f47, %f47, %f2;
	shfl.sync.bfly.b32 %f2, %f48, 16, 31, 0xffffffff; add.f32 %f48, %f48, %f2; shfl.sync.bfly.b32 %f2, %f48, 8, 31, 0xffffffff; add.f32 %f48, %f48, %f2; shfl.sync.bfly.b32 %f2, %f48, 4, 31, 0xffffffff; add.f32 %f48, %f48, %f2; shfl.sync.bfly.b32 %f2, %f48, 2, 31, 0xffffffff; add.f32 %f48, %f48, %f2; shfl.sync.bfly.b32 %f2, %f48, 1, 31, 0xffffffff; add.f32 %f48, %f48, %f2;
	shfl.sync.bfly.b32 %f2, %f49, 16, 31, 0xffffffff; add.f32 %f49, %f49, %f2; shfl.sync.bfly.b32 %f2, %f49, 8, 31, 0xffffffff; add.f32 %f49, %f49, %f2; shfl.sync.bfly.b32 %f2, %f49, 4, 31, 0xffffffff; add.f32 %f49, %f49, %f2; shfl.sync.bfly.b32 %f2, %f49, 2, 31, 0xffffffff; add.f32 %f49, %f49, %f2; shfl.sync.bfly.b32 %f2, %f49, 1, 31, 0xffffffff; add.f32 %f49, %f49, %f2;
	shfl.sync.bfly.b32 %f2, %f50, 16, 31, 0xffffffff; add.f32 %f50, %f50, %f2; shfl.sync.bfly.b32 %f2, %f50, 8, 31, 0xffffffff; add.f32 %f50, %f50, %f2; shfl.sync.bfly.b32 %f2, %f50, 4, 31, 0xffffffff; add.f32 %f50, %f50, %f2; shfl.sync.bfly.b32 %f2, %f50, 2, 31, 0xffffffff; add.f32 %f50, %f50, %f2; shfl.sync.bfly.b32 %f2, %f50, 1, 31, 0xffffffff; add.f32 %f50, %f50, %f2;
	shfl.sync.bfly.b32 %f2, %f51, 16, 31, 0xffffffff; add.f32 %f51, %f51, %f2; shfl.sync.bfly.b32 %f2, %f51, 8, 31, 0xffffffff; add.f32 %f51, %f51, %f2; shfl.sync.bfly.b32 %f2, %f51, 4, 31, 0xffffffff; add.f32 %f51, %f51, %f2; shfl.sync.bfly.b32 %f2, %f51, 2, 31, 0xffffffff; add.f32 %f51, %f51, %f2; shfl.sync.bfly.b32 %f2, %f51, 1, 31, 0xffffffff; add.f32 %f51, %f51, %f2;
	shfl.sync.bfly.b32 %f2, %f52, 16, 31, 0xffffffff; add.f32 %f52, %f52, %f2; shfl.sync.bfly.b32 %f2, %f52, 8, 31, 0xffffffff; add.f32 %f52, %f52, %f2; shfl.sync.bfly.b32 %f2, %f52, 4, 31, 0xffffffff; add.f32 %f52, %f52, %f2; shfl.sync.bfly.b32 %f2, %f52, 2, 31, 0xffffffff; add.f32 %f52, %f52, %f2; shfl.sync.bfly.b32 %f2, %f52, 1, 31, 0xffffffff; add.f32 %f52, %f52, %f2;
	shfl.sync.bfly.b32 %f2, %f53, 16, 31, 0xffffffff; add.f32 %f53, %f53, %f2; shfl.sync.bfly.b32 %f2, %f53, 8, 31, 0xffffffff; add.f32 %f53, %f53, %f2; shfl.sync.bfly.b32 %f2, %f53, 4, 31, 0xffffffff; add.f32 %f53, %f53, %f2; shfl.sync.bfly.b32 %f2, %f53, 2, 31, 0xffffffff; add.f32 %f53, %f53, %f2; shfl.sync.bfly.b32 %f2, %f53, 1, 31, 0xffffffff; add.f32 %f53, %f53, %f2;
	shfl.sync.bfly.b32 %f2, %f54, 16, 31, 0xffffffff; add.f32 %f54, %f54, %f2; shfl.sync.bfly.b32 %f2, %f54, 8, 31, 0xffffffff; add.f32 %f54, %f54, %f2; shfl.sync.bfly.b32 %f2, %f54, 4, 31, 0xffffffff; add.f32 %f54, %f54, %f2; shfl.sync.bfly.b32 %f2, %f54, 2, 31, 0xffffffff; add.f32 %f54, %f54, %f2; shfl.sync.bfly.b32 %f2, %f54, 1, 31, 0xffffffff; add.f32 %f54, %f54, %f2;
	shfl.sync.bfly.b32 %f2, %f55, 16, 31, 0xffffffff; add.f32 %f55, %f55, %f2; shfl.sync.bfly.b32 %f2, %f55, 8, 31, 0xffffffff; add.f32 %f55, %f55, %f2; shfl.sync.bfly.b32 %f2, %f55, 4, 31, 0xffffffff; add.f32 %f55, %f55, %f2; shfl.sync.bfly.b32 %f2, %f55, 2, 31, 0xffffffff; add.f32 %f55, %f55, %f2; shfl.sync.bfly.b32 %f2, %f55, 1, 31, 0xffffffff; add.f32 %f55, %f55, %f2;
	shfl.sync.bfly.b32 %f2, %f56, 16, 31, 0xffffffff; add.f32 %f56, %f56, %f2; shfl.sync.bfly.b32 %f2, %f56, 8, 31, 0xffffffff; add.f32 %f56, %f56, %f2; shfl.sync.bfly.b32 %f2, %f56, 4, 31, 0xffffffff; add.f32 %f56, %f56, %f2; shfl.sync.bfly.b32 %f2, %f56, 2, 31, 0xffffffff; add.f32 %f56, %f56, %f2; shfl.sync.bfly.b32 %f2, %f56, 1, 31, 0xffffffff; add.f32 %f56, %f56, %f2;
	shfl.sync.bfly.b32 %f2, %f57, 16, 31, 0xffffffff; add.f32 %f57, %f57, %f2; shfl.sync.bfly.b32 %f2, %f57, 8, 31, 0xffffffff; add.f32 %f57, %f57, %f2; shfl.sync.bfly.b32 %f2, %f57, 4, 31, 0xffffffff; add.f32 %f57, %f57, %f2; shfl.sync.bfly.b32 %f2, %f57, 2, 31, 0xffffffff; add.f32 %f57, %f57, %f2; shfl.sync.bfly.b32 %f2, %f57, 1, 31, 0xffffffff; add.f32 %f57, %f57, %f2;
	shfl.sync.bfly.b32 %f2, %f58, 16, 31, 0xffffffff; add.f32 %f58, %f58, %f2; shfl.sync.bfly.b32 %f2, %f58, 8, 31, 0xffffffff; add.f32 %f58, %f58, %f2; shfl.sync.bfly.b32 %f2, %f58, 4, 31, 0xffffffff; add.f32 %f58, %f58, %f2; shfl.sync.bfly.b32 %f2, %f58, 2, 31, 0xffffffff; add.f32 %f58, %f58, %f2; shfl.sync.bfly.b32 %f2, %f58, 1, 31, 0xffffffff; add.f32 %f58, %f58, %f2;
	shfl.sync.bfly.b32 %f2, %f59, 16, 31, 0xffffffff; add.f32 %f59, %f59, %f2; shfl.sync.bfly.b32 %f2, %f59, 8, 31, 0xffffffff; add.f32 %f59, %f59, %f2; shfl.sync.bfly.b32 %f2, %f59, 4, 31, 0xffffffff; add.f32 %f59, %f59, %f2; shfl.sync.bfly.b32 %f2, %f59, 2, 31, 0xffffffff; add.f32 %f59, %f59, %f2; shfl.sync.bfly.b32 %f2, %f59, 1, 31, 0xffffffff; add.f32 %f59, %f59, %f2;
	shfl.sync.bfly.b32 %f2, %f60, 16, 31, 0xffffffff; add.f32 %f60, %f60, %f2; shfl.sync.bfly.b32 %f2, %f60, 8, 31, 0xffffffff; add.f32 %f60, %f60, %f2; shfl.sync.bfly.b32 %f2, %f60, 4, 31, 0xffffffff; add.f32 %f60, %f60, %f2; shfl.sync.bfly.b32 %f2, %f60, 2, 31, 0xffffffff; add.f32 %f60, %f60, %f2; shfl.sync.bfly.b32 %f2, %f60, 1, 31, 0xffffffff; add.f32 %f60, %f60, %f2;
	shfl.sync.bfly.b32 %f2, %f61, 16, 31, 0xffffffff; add.f32 %f61, %f61, %f2; shfl.sync.bfly.b32 %f2, %f61, 8, 31, 0xffffffff; add.f32 %f61, %f61, %f2; shfl.sync.bfly.b32 %f2, %f61, 4, 31, 0xffffffff; add.f32 %f61, %f61, %f2; shfl.sync.bfly.b32 %f2, %f61, 2, 31, 0xffffffff; add.f32 %f61, %f61, %f2; shfl.sync.bfly.b32 %f2, %f61, 1, 31, 0xffffffff; add.f32 %f61, %f61, %f2;
	shfl.sync.bfly.b32 %f2, %f62, 16, 31, 0xffffffff; add.f32 %f62, %f62, %f2; shfl.sync.bfly.b32 %f2, %f62, 8, 31, 0xffffffff; add.f32 %f62, %f62, %f2; shfl.sync.bfly.b32 %f2, %f62, 4, 31, 0xffffffff; add.f32 %f62, %f62, %f2; shfl.sync.bfly.b32 %f2, %f62, 2, 31, 0xffffffff; add.f32 %f62, %f62, %f2; shfl.sync.bfly.b32 %f2, %f62, 1, 31, 0xffffffff; add.f32 %f62, %f62, %f2;
	shfl.sync.bfly.b32 %f2, %f63, 16, 31, 0xffffffff; add.f32 %f63, %f63, %f2; shfl.sync.bfly.b32 %f2, %f63, 8, 31, 0xffffffff; add.f32 %f63, %f63, %f2; shfl.sync.bfly.b32 %f2, %f63, 4, 31, 0xffffffff; add.f32 %f63, %f63, %f2; shfl.sync.bfly.b32 %f2, %f63, 2, 31, 0xffffffff; add.f32 %f63, %f63, %f2; shfl.sync.bfly.b32 %f2, %f63, 1, 31, 0xffffffff; add.f32 %f63, %f63, %f2;
	shfl.sync.bfly.b32 %f2, %f64, 16, 31, 0xffffffff; add.f32 %f64, %f64, %f2; shfl.sync.bfly.b32 %f2, %f64, 8, 31, 0xffffffff; add.f32 %f64, %f64, %f2; shfl.sync.bfly.b32 %f2, %f64, 4, 31, 0xffffffff; add.f32 %f64, %f64, %f2; shfl.sync.bfly.b32 %f2, %f64, 2, 31, 0xffffffff; add.f32 %f64, %f64, %f2; shfl.sync.bfly.b32 %f2, %f64, 1, 31, 0xffffffff; add.f32 %f64, %f64, %f2;
	shfl.sync.bfly.b32 %f2, %f65, 16, 31, 0xffffffff; add.f32 %f65, %f65, %f2; shfl.sync.bfly.b32 %f2, %f65, 8, 31, 0xffffffff; add.f32 %f65, %f65, %f2; shfl.sync.bfly.b32 %f2, %f65, 4, 31, 0xffffffff; add.f32 %f65, %f65, %f2; shfl.sync.bfly.b32 %f2, %f65, 2, 31, 0xffffffff; add.f32 %f65, %f65, %f2; shfl.sync.bfly.b32 %f2, %f65, 1, 31, 0xffffffff; add.f32 %f65, %f65, %f2;
	shfl.sync.bfly.b32 %f2, %f66, 16, 31, 0xffffffff; add.f32 %f66, %f66, %f2; shfl.sync.bfly.b32 %f2, %f66, 8, 31, 0xffffffff; add.f32 %f66, %f66, %f2; shfl.sync.bfly.b32 %f2, %f66, 4, 31, 0xffffffff; add.f32 %f66, %f66, %f2; shfl.sync.bfly.b32 %f2, %f66, 2, 31, 0xffffffff; add.f32 %f66, %f66, %f2; shfl.sync.bfly.b32 %f2, %f66, 1, 31, 0xffffffff; add.f32 %f66, %f66, %f2;
	shfl.sync.bfly.b32 %f2, %f67, 16, 31, 0xffffffff; add.f32 %f67, %f67, %f2; shfl.sync.bfly.b32 %f2, %f67, 8, 31, 0xffffffff; add.f32 %f67, %f67, %f2; shfl.sync.bfly.b32 %f2, %f67, 4, 31, 0xffffffff; add.f32 %f67, %f67, %f2; shfl.sync.bfly.b32 %f2, %f67, 2, 31, 0xffffffff; add.f32 %f67, %f67, %f2; shfl.sync.bfly.b32 %f2, %f67, 1, 31, 0xffffffff; add.f32 %f67, %f67, %f2;
	shfl.sync.bfly.b32 %f2, %f68, 16, 31, 0xffffffff; add.f32 %f68, %f68, %f2; shfl.sync.bfly.b32 %f2, %f68, 8, 31, 0xffffffff; add.f32 %f68, %f68, %f2; shfl.sync.bfly.b32 %f2, %f68, 4, 31, 0xffffffff; add.f32 %f68, %f68, %f2; shfl.sync.bfly.b32 %f2, %f68, 2, 31, 0xffffffff; add.f32 %f68, %f68, %f2; shfl.sync.bfly.b32 %f2, %f68, 1, 31, 0xffffffff; add.f32 %f68, %f68, %f2;
	shfl.sync.bfly.b32 %f2, %f69, 16, 31, 0xffffffff; add.f32 %f69, %f69, %f2; shfl.sync.bfly.b32 %f2, %f69, 8, 31, 0xffffffff; add.f32 %f69, %f69, %f2; shfl.sync.bfly.b32 %f2, %f69, 4, 31, 0xffffffff; add.f32 %f69, %f69, %f2; shfl.sync.bfly.b32 %f2, %f69, 2, 31, 0xffffffff; add.f32 %f69, %f69, %f2; shfl.sync.bfly.b32 %f2, %f69, 1, 31, 0xffffffff; add.f32 %f69, %f69, %f2;
	shfl.sync.bfly.b32 %f2, %f70, 16, 31, 0xffffffff; add.f32 %f70, %f70, %f2; shfl.sync.bfly.b32 %f2, %f70, 8, 31, 0xffffffff; add.f32 %f70, %f70, %f2; shfl.sync.bfly.b32 %f2, %f70, 4, 31, 0xffffffff; add.f32 %f70, %f70, %f2; shfl.sync.bfly.b32 %f2, %f70, 2, 31, 0xffffffff; add.f32 %f70, %f70, %f2; shfl.sync.bfly.b32 %f2, %f70, 1, 31, 0xffffffff; add.f32 %f70, %f70, %f2;
	shfl.sync.bfly.b32 %f2, %f71, 16, 31, 0xffffffff; add.f32 %f71, %f71, %f2; shfl.sync.bfly.b32 %f2, %f71, 8, 31, 0xffffffff; add.f32 %f71, %f71, %f2; shfl.sync.bfly.b32 %f2, %f71, 4, 31, 0xffffffff; add.f32 %f71, %f71, %f2; shfl.sync.bfly.b32 %f2, %f71, 2, 31, 0xffffffff; add.f32 %f71, %f71, %f2; shfl.sync.bfly.b32 %f2, %f71, 1, 31, 0xffffffff; add.f32 %f71, %f71, %f2;
	shfl.sync.bfly.b32 %f2, %f72, 16, 31, 0xffffffff; add.f32 %f72, %f72, %f2; shfl.sync.bfly.b32 %f2, %f72, 8, 31, 0xffffffff; add.f32 %f72, %f72, %f2; shfl.sync.bfly.b32 %f2, %f72, 4, 31, 0xffffffff; add.f32 %f72, %f72, %f2; shfl.sync.bfly.b32 %f2, %f72, 2, 31, 0xffffffff; add.f32 %f72, %f72, %f2; shfl.sync.bfly.b32 %f2, %f72, 1, 31, 0xffffffff; add.f32 %f72, %f72, %f2;
	shfl.sync.bfly.b32 %f2, %f73, 16, 31, 0xffffffff; add.f32 %f73, %f73, %f2; shfl.sync.bfly.b32 %f2, %f73, 8, 31, 0xffffffff; add.f32 %f73, %f73, %f2; shfl.sync.bfly.b32 %f2, %f73, 4, 31, 0xffffffff; add.f32 %f73, %f73, %f2; shfl.sync.bfly.b32 %f2, %f73, 2, 31, 0xffffffff; add.f32 %f73, %f73, %f2; shfl.sync.bfly.b32 %f2, %f73, 1, 31, 0xffffffff; add.f32 %f73, %f73, %f2;
	shfl.sync.bfly.b32 %f2, %f74, 16, 31, 0xffffffff; add.f32 %f74, %f74, %f2; shfl.sync.bfly.b32 %f2, %f74, 8, 31, 0xffffffff; add.f32 %f74, %f74, %f2; shfl.sync.bfly.b32 %f2, %f74, 4, 31, 0xffffffff; add.f32 %f74, %f74, %f2; shfl.sync.bfly.b32 %f2, %f74, 2, 31, 0xffffffff; add.f32 %f74, %f74, %f2; shfl.sync.bfly.b32 %f2, %f74, 1, 31, 0xffffffff; add.f32 %f74, %f74, %f2;
	shfl.sync.bfly.b32 %f2, %f75, 16, 31, 0xffffffff; add.f32 %f75, %f75, %f2; shfl.sync.bfly.b32 %f2, %f75, 8, 31, 0xffffffff; add.f32 %f75, %f75, %f2; shfl.sync.bfly.b32 %f2, %f75, 4, 31, 0xffffffff; add.f32 %f75, %f75, %f2; shfl.sync.bfly.b32 %f2, %f75, 2, 31, 0xffffffff; add.f32 %f75, %f75, %f2; shfl.sync.bfly.b32 %f2, %f75, 1, 31, 0xffffffff; add.f32 %f75, %f75, %f2;
	shfl.sync.bfly.b32 %f2, %f76, 16, 31, 0xffffffff; add.f32 %f76, %f76, %f2; shfl.sync.bfly.b32 %f2, %f76, 8, 31, 0xffffffff; add.f32 %f76, %f76, %f2; shfl.sync.bfly.b32 %f2, %f76, 4, 31, 0xffffffff; add.f32 %f76, %f76, %f2; shfl.sync.bfly.b32 %f2, %f76, 2, 31, 0xffffffff; add.f32 %f76, %f76, %f2; shfl.sync.bfly.b32 %f2, %f76, 1, 31, 0xffffffff; add.f32 %f76, %f76, %f2;
	shfl.sync.bfly.b32 %f2, %f77, 16, 31, 0xffffffff; add.f32 %f77, %f77, %f2; shfl.sync.bfly.b32 %f2, %f77, 8, 31, 0xffffffff; add.f32 %f77, %f77, %f2; shfl.sync.bfly.b32 %f2, %f77, 4, 31, 0xffffffff; add.f32 %f77, %f77, %f2; shfl.sync.bfly.b32 %f2, %f77, 2, 31, 0xffffffff; add.f32 %f77, %f77, %f2; shfl.sync.bfly.b32 %f2, %f77, 1, 31, 0xffffffff; add.f32 %f77, %f77, %f2;
	shfl.sync.bfly.b32 %f2, %f78, 16, 31, 0xffffffff; add.f32 %f78, %f78, %f2; shfl.sync.bfly.b32 %f2, %f78, 8, 31, 0xffffffff; add.f32 %f78, %f78, %f2; shfl.sync.bfly.b32 %f2, %f78, 4, 31, 0xffffffff; add.f32 %f78, %f78, %f2; shfl.sync.bfly.b32 %f2, %f78, 2, 31, 0xffffffff; add.f32 %f78, %f78, %f2; shfl.sync.bfly.b32 %f2, %f78, 1, 31, 0xffffffff; add.f32 %f78, %f78, %f2;
	shfl.sync.bfly.b32 %f2, %f79, 16, 31, 0xffffffff; add.f32 %f79, %f79, %f2; shfl.sync.bfly.b32 %f2, %f79, 8, 31, 0xffffffff; add.f32 %f79, %f79, %f2; shfl.sync.bfly.b32 %f2, %f79, 4, 31, 0xffffffff; add.f32 %f79, %f79, %f2; shfl.sync.bfly.b32 %f2, %f79, 2, 31, 0xffffffff; add.f32 %f79, %f79, %f2; shfl.sync.bfly.b32 %f2, %f79, 1, 31, 0xffffffff; add.f32 %f79, %f79, %f2;
	shfl.sync.bfly.b32 %f2, %f80, 16, 31, 0xffffffff; add.f32 %f80, %f80, %f2; shfl.sync.bfly.b32 %f2, %f80, 8, 31, 0xffffffff; add.f32 %f80, %f80, %f2; shfl.sync.bfly.b32 %f2, %f80, 4, 31, 0xffffffff; add.f32 %f80, %f80, %f2; shfl.sync.bfly.b32 %f2, %f80, 2, 31, 0xffffffff; add.f32 %f80, %f80, %f2; shfl.sync.bfly.b32 %f2, %f80, 1, 31, 0xffffffff; add.f32 %f80, %f80, %f2;
	shfl.sync.bfly.b32 %f2, %f81, 16, 31, 0xffffffff; add.f32 %f81, %f81, %f2; shfl.sync.bfly.b32 %f2, %f81, 8, 31, 0xffffffff; add.f32 %f81, %f81, %f2; shfl.sync.bfly.b32 %f2, %f81, 4, 31, 0xffffffff; add.f32 %f81, %f81, %f2; shfl.sync.bfly.b32 %f2, %f81, 2, 31, 0xffffffff; add.f32 %f81, %f81, %f2; shfl.sync.bfly.b32 %f2, %f81, 1, 31, 0xffffffff; add.f32 %f81, %f81, %f2;
	shfl.sync.bfly.b32 %f2, %f82, 16, 31, 0xffffffff; add.f32 %f82, %f82, %f2; shfl.sync.bfly.b32 %f2, %f82, 8, 31, 0xffffffff; add.f32 %f82, %f82, %f2; shfl.sync.bfly.b32 %f2, %f82, 4, 31, 0xffffffff; add.f32 %f82, %f82, %f2; shfl.sync.bfly.b32 %f2, %f82, 2, 31, 0xffffffff; add.f32 %f82, %f82, %f2; shfl.sync.bfly.b32 %f2, %f82, 1, 31, 0xffffffff; add.f32 %f82, %f82, %f2;
	shfl.sync.bfly.b32 %f2, %f83, 16, 31, 0xffffffff; add.f32 %f83, %f83, %f2; shfl.sync.bfly.b32 %f2, %f83, 8, 31, 0xffffffff; add.f32 %f83, %f83, %f2; shfl.sync.bfly.b32 %f2, %f83, 4, 31, 0xffffffff; add.f32 %f83, %f83, %f2; shfl.sync.bfly.b32 %f2, %f83, 2, 31, 0xffffffff; add.f32 %f83, %f83, %f2; shfl.sync.bfly.b32 %f2, %f83, 1, 31, 0xffffffff; add.f32 %f83, %f83, %f2;
	shfl.sync.bfly.b32 %f2, %f84, 16, 31, 0xffffffff; add.f32 %f84, %f84, %f2; shfl.sync.bfly.b32 %f2, %f84, 8, 31, 0xffffffff; add.f32 %f84, %f84, %f2; shfl.sync.bfly.b32 %f2, %f84, 4, 31, 0xffffffff; add.f32 %f84, %f84, %f2; shfl.sync.bfly.b32 %f2, %f84, 2, 31, 0xffffffff; add.f32 %f84, %f84, %f2; shfl.sync.bfly.b32 %f2, %f84, 1, 31, 0xffffffff; add.f32 %f84, %f84, %f2;
	shfl.sync.bfly.b32 %f2, %f85, 16, 31, 0xffffffff; add.f32 %f85, %f85, %f2; shfl.sync.bfly.b32 %f2, %f85, 8, 31, 0xffffffff; add.f32 %f85, %f85, %f2; shfl.sync.bfly.b32 %f2, %f85, 4, 31, 0xffffffff; add.f32 %f85, %f85, %f2; shfl.sync.bfly.b32 %f2, %f85, 2, 31, 0xffffffff; add.f32 %f85, %f85, %f2; shfl.sync.bfly.b32 %f2, %f85, 1, 31, 0xffffffff; add.f32 %f85, %f85, %f2;
	shfl.sync.bfly.b32 %f2, %f86, 16, 31, 0xffffffff; add.f32 %f86, %f86, %f2; shfl.sync.bfly.b32 %f2, %f86, 8, 31, 0xffffffff; add.f32 %f86, %f86, %f2; shfl.sync.bfly.b32 %f2, %f86, 4, 31, 0xffffffff; add.f32 %f86, %f86, %f2; shfl.sync.bfly.b32 %f2, %f86, 2, 31, 0xffffffff; add.f32 %f86, %f86, %f2; shfl.sync.bfly.b32 %f2, %f86, 1, 31, 0xffffffff; add.f32 %f86, %f86, %f2;
	shfl.sync.bfly.b32 %f2, %f87, 16, 31, 0xffffffff; add.f32 %f87, %f87, %f2; shfl.sync.bfly.b32 %f2, %f87, 8, 31, 0xffffffff; add.f32 %f87, %f87, %f2; shfl.sync.bfly.b32 %f2, %f87, 4, 31, 0xffffffff; add.f32 %f87, %f87, %f2; shfl.sync.bfly.b32 %f2, %f87, 2, 31, 0xffffffff; add.f32 %f87, %f87, %f2; shfl.sync.bfly.b32 %f2, %f87, 1, 31, 0xffffffff; add.f32 %f87, %f87, %f2;
	shfl.sync.bfly.b32 %f2, %f88, 16, 31, 0xffffffff; add.f32 %f88, %f88, %f2; shfl.sync.bfly.b32 %f2, %f88, 8, 31, 0xffffffff; add.f32 %f88, %f88, %f2; shfl.sync.bfly.b32 %f2, %f88, 4, 31, 0xffffffff; add.f32 %f88, %f88, %f2; shfl.sync.bfly.b32 %f2, %f88, 2, 31, 0xffffffff; add.f32 %f88, %f88, %f2; shfl.sync.bfly.b32 %f2, %f88, 1, 31, 0xffffffff; add.f32 %f88, %f88, %f2;
	shfl.sync.bfly.b32 %f2, %f89, 16, 31, 0xffffffff; add.f32 %f89, %f89, %f2; shfl.sync.bfly.b32 %f2, %f89, 8, 31, 0xffffffff; add.f32 %f89, %f89, %f2; shfl.sync.bfly.b32 %f2, %f89, 4, 31, 0xffffffff; add.f32 %f89, %f89, %f2; shfl.sync.bfly.b32 %f2, %f89, 2, 31, 0xffffffff; add.f32 %f89, %f89, %f2; shfl.sync.bfly.b32 %f2, %f89, 1, 31, 0xffffffff; add.f32 %f89, %f89, %f2;
	shfl.sync.bfly.b32 %f2, %f90, 16, 31, 0xffffffff; add.f32 %f90, %f90, %f2; shfl.sync.bfly.b32 %f2, %f90, 8, 31, 0xffffffff; add.f32 %f90, %f90, %f2; shfl.sync.bfly.b32 %f2, %f90, 4, 31, 0xffffffff; add.f32 %f90, %f90, %f2; shfl.sync.bfly.b32 %f2, %f90, 2, 31, 0xffffffff; add.f32 %f90, %f90, %f2; shfl.sync.bfly.b32 %f2, %f90, 1, 31, 0xffffffff; add.f32 %f90, %f90, %f2;
	shfl.sync.bfly.b32 %f2, %f91, 16, 31, 0xffffffff; add.f32 %f91, %f91, %f2; shfl.sync.bfly.b32 %f2, %f91, 8, 31, 0xffffffff; add.f32 %f91, %f91, %f2; shfl.sync.bfly.b32 %f2, %f91, 4, 31, 0xffffffff; add.f32 %f91, %f91, %f2; shfl.sync.bfly.b32 %f2, %f91, 2, 31, 0xffffffff; add.f32 %f91, %f91, %f2; shfl.sync.bfly.b32 %f2, %f91, 1, 31, 0xffffffff; add.f32 %f91, %f91, %f2;
	shfl.sync.bfly.b32 %f2, %f92, 16, 31, 0xffffffff; add.f32 %f92, %f92, %f2; shfl.sync.bfly.b32 %f2, %f92, 8, 31, 0xffffffff; add.f32 %f92, %f92, %f2; shfl.sync.bfly.b32 %f2, %f92, 4, 31, 0xffffffff; add.f32 %f92, %f92, %f2; shfl.sync.bfly.b32 %f2, %f92, 2, 31, 0xffffffff; add.f32 %f92, %f92, %f2; shfl.sync.bfly.b32 %f2, %f92, 1, 31, 0xffffffff; add.f32 %f92, %f92, %f2;
	shfl.sync.bfly.b32 %f2, %f93, 16, 31, 0xffffffff; add.f32 %f93, %f93, %f2; shfl.sync.bfly.b32 %f2, %f93, 8, 31, 0xffffffff; add.f32 %f93, %f93, %f2; shfl.sync.bfly.b32 %f2, %f93, 4, 31, 0xffffffff; add.f32 %f93, %f93, %f2; shfl.sync.bfly.b32 %f2, %f93, 2, 31, 0xffffffff; add.f32 %f93, %f93, %f2; shfl.sync.bfly.b32 %f2, %f93, 1, 31, 0xffffffff; add.f32 %f93, %f93, %f2;
	shfl.sync.bfly.b32 %f2, %f94, 16, 31, 0xffffffff; add.f32 %f94, %f94, %f2; shfl.sync.bfly.b32 %f2, %f94, 8, 31, 0xffffffff; add.f32 %f94, %f94, %f2; shfl.sync.bfly.b32 %f2, %f94, 4, 31, 0xffffffff; add.f32 %f94, %f94, %f2; shfl.sync.bfly.b32 %f2, %f94, 2, 31, 0xffffffff; add.f32 %f94, %f94, %f2; shfl.sync.bfly.b32 %f2, %f94, 1, 31, 0xffffffff; add.f32 %f94, %f94, %f2;
	shfl.sync.bfly.b32 %f2, %f95, 16, 31, 0xffffffff; add.f32 %f95, %f95, %f2; shfl.sync.bfly.b32 %f2, %f95, 8, 31, 0xffffffff; add.f32 %f95, %f95, %f2; shfl.sync.bfly.b32 %f2, %f95, 4, 31, 0xffffffff; add.f32 %f95, %f95, %f2; shfl.sync.bfly.b32 %f2, %f95, 2, 31, 0xffffffff; add.f32 %f95, %f95, %f2; shfl.sync.bfly.b32 %f2, %f95, 1, 31, 0xffffffff; add.f32 %f95, %f95, %f2;

	and.b32 %r9, %r6, 31;
	shr.u32 %r10, %r6, 5;
	setp.eq.u32 %p2, %r9, 0;
	@!%p2 bra L_abd_sync;
	mov.u64 %rd15, sm_a;
	mul.wide.u32 %rd16, %r10, 128;
	add.u64 %rd15, %rd15, %rd16;
	st.shared.f32 [%rd15+0], %f32;
	st.shared.f32 [%rd15+4], %f34;
	st.shared.f32 [%rd15+8], %f36;
	st.shared.f32 [%rd15+12], %f38;
	st.shared.f32 [%rd15+16], %f40;
	st.shared.f32 [%rd15+20], %f42;
	st.shared.f32 [%rd15+24], %f44;
	st.shared.f32 [%rd15+28], %f46;
	st.shared.f32 [%rd15+32], %f48;
	st.shared.f32 [%rd15+36], %f50;
	st.shared.f32 [%rd15+40], %f52;
	st.shared.f32 [%rd15+44], %f54;
	st.shared.f32 [%rd15+48], %f56;
	st.shared.f32 [%rd15+52], %f58;
	st.shared.f32 [%rd15+56], %f60;
	st.shared.f32 [%rd15+60], %f62;
	st.shared.f32 [%rd15+64], %f64;
	st.shared.f32 [%rd15+68], %f66;
	st.shared.f32 [%rd15+72], %f68;
	st.shared.f32 [%rd15+76], %f70;
	st.shared.f32 [%rd15+80], %f72;
	st.shared.f32 [%rd15+84], %f74;
	st.shared.f32 [%rd15+88], %f76;
	st.shared.f32 [%rd15+92], %f78;
	st.shared.f32 [%rd15+96], %f80;
	st.shared.f32 [%rd15+100], %f82;
	st.shared.f32 [%rd15+104], %f84;
	st.shared.f32 [%rd15+108], %f86;
	st.shared.f32 [%rd15+112], %f88;
	st.shared.f32 [%rd15+116], %f90;
	st.shared.f32 [%rd15+120], %f92;
	st.shared.f32 [%rd15+124], %f94;
	mov.u64 %rd15, sm_b;
	add.u64 %rd15, %rd15, %rd16;
	st.shared.f32 [%rd15+0], %f33;
	st.shared.f32 [%rd15+4], %f35;
	st.shared.f32 [%rd15+8], %f37;
	st.shared.f32 [%rd15+12], %f39;
	st.shared.f32 [%rd15+16], %f41;
	st.shared.f32 [%rd15+20], %f43;
	st.shared.f32 [%rd15+24], %f45;
	st.shared.f32 [%rd15+28], %f47;
	st.shared.f32 [%rd15+32], %f49;
	st.shared.f32 [%rd15+36], %f51;
	st.shared.f32 [%rd15+40], %f53;
	st.shared.f32 [%rd15+44], %f55;
	st.shared.f32 [%rd15+48], %f57;
	st.shared.f32 [%rd15+52], %f59;
	st.shared.f32 [%rd15+56], %f61;
	st.shared.f32 [%rd15+60], %f63;
	st.shared.f32 [%rd15+64], %f65;
	st.shared.f32 [%rd15+68], %f67;
	st.shared.f32 [%rd15+72], %f69;
	st.shared.f32 [%rd15+76], %f71;
	st.shared.f32 [%rd15+80], %f73;
	st.shared.f32 [%rd15+84], %f75;
	st.shared.f32 [%rd15+88], %f77;
	st.shared.f32 [%rd15+92], %f79;
	st.shared.f32 [%rd15+96], %f81;
	st.shared.f32 [%rd15+100], %f83;
	st.shared.f32 [%rd15+104], %f85;
	st.shared.f32 [%rd15+108], %f87;
	st.shared.f32 [%rd15+112], %f89;
	st.shared.f32 [%rd15+116], %f91;
	st.shared.f32 [%rd15+120], %f93;
	st.shared.f32 [%rd15+124], %f95;
L_abd_sync:
	bar.sync 0;

	// thread n < 32 finishes head n / 8, token n % 8 of the CTA
	setp.ge.u32 %p2, %r6, 32;
	@%p2 bra L_abd_done;
	shr.u32 %r14, %r6, 3;
	add.u32 %r4, %r4, %r14;  // hv
	and.b32 %r14, %r6, 7;
	add.u32 %r5, %r5, %r14;  // b
	setp.ge.u32 %p2, %r4, %r1;
	@%p2 bra L_abd_done;
	setp.ge.u32 %p2, %r5, %r3;
	@%p2 bra L_abd_done;

	mov.u64 %rd15, sm_a;
	mul.wide.u32 %rd16, %r6, 4;
	add.u64 %rd15, %rd15, %rd16;
	ld.shared.f32 %f0, [%rd15+0];
	ld.shared.f32 %f2, [%rd15+128]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+256]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+384]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+512]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+640]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+768]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+896]; add.f32 %f0, %f0, %f2;

	mov.u64 %rd15, sm_b;
	mul.wide.u32 %rd16, %r6, 4;
	add.u64 %rd15, %rd15, %rd16;
	ld.shared.f32 %f1, [%rd15+0];
	ld.shared.f32 %f2, [%rd15+128]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+256]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+384]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+512]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+640]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+768]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+896]; add.f32 %f1, %f1, %f2;

	mul.wide.u32 %rd13, %r4, 4;
	add.u64 %rd14, %rd4, %rd13; ld.global.nc.f32 %f14, [%rd14]; // ssm_a
	add.u64 %rd14, %rd5, %rd13; ld.global.nc.f32 %f15, [%rd14]; // dt_bias

	// softplus(alpha + dt_bias)
	add.f32 %f16, %f0, %f15;
	abs.f32 %f17, %f16;
	neg.f32 %f17, %f17;
	mul.f32 %f18, %f17, 0f3fb8aa3b;
	ex2.approx.f32 %f19, %f18;
	add.f32 %f19, %f19, 0f3f800000;
	lg2.approx.f32 %f20, %f19;
	mul.f32 %f20, %f20, 0f3f317218;
	max.f32 %f21, %f16, 0f00000000;
	add.f32 %f21, %f21, %f20;

	// decay = exp(ssm_a * softplus)
	mul.f32 %f22, %f14, %f21;
	mul.f32 %f22, %f22, 0f3fb8aa3b;
	ex2.approx.f32 %f23, %f22;

	// beta = sigmoid(beta_raw)
	neg.f32 %f24, %f1;
	mul.f32 %f24, %f24, 0f3fb8aa3b;
	ex2.approx.f32 %f25, %f24;
	add.f32 %f25, %f25, 0f3f800000;
	div.rn.f32 %f26, 0f3f800000, %f25;

	mad.lo.u32 %r11, %r5, %r1, %r4;
	mul.wide.u32 %rd16, %r11, 4;
	add.u64 %rd17, %rd6, %rd16; st.global.f32 [%rd17], %f23;
	add.u64 %rd17, %rd7, %rd16; st.global.f32 [%rd17], %f26;

L_abd_done:
	ret;
}

// ============================================================================
// 15. bonsai_gdn_conv_silu_batch_f32(qkv_b, conv_hist, conv_w, conv_out_b,
//         conv_hist_snap, replay_qkv, channels, batch, rec_mode)
//     A thread a channel, 16 tokens to a CTA along the batch from t0 =
//     16 * ctaid.y: an output is w0 x[t-3] + w1 x[t-2] + w2 x[t-1] + w3 x[t]
//     through the SiLU, so a CTA needs only the three x before its first token,
//     from the history (t0 == 0, or conv_hist_snap when rec_mode == 2) or from
//     the batch's own rows. The CTA holding token 0 alone reads the history and
//     alone stores the new one (the batch's last three rows), so no CTA reads
//     what another writes; with rec_mode == 1 it snapshots the history after
//     token 0 and each token's CTA stores its replay row; with rec_mode == 2 it
//     reads initial history from conv_hist_snap, leaves conv_hist_snap/replay_qkv
//     untouched, and writes the final history to conv_hist.
//     8 then 4 tokens an iteration while that many are left, their loads
//     issued together (a load a token, each waited for, was the kernel's time).
//     grid = (ceil(channels / 256), ceil(batch / 16), 1), block = (256, 1, 1)
// ============================================================================
.visible .entry bonsai_gdn_conv_silu_batch_f32(
	.param .u64 p_qkv,
	.param .u64 p_hist,
	.param .u64 p_w,
	.param .u64 p_out,
	.param .u64 p_hsnap,
	.param .u64 p_rqkv,
	.param .u32 p_c,
	.param .u32 p_batch,
	.param .u32 p_rec
)
{
	.reg .pred %p<6>;
	.reg .b32 %r<14>;
	.reg .b64 %rd<20>;
	.reg .f32 %f<24>;

	ld.param.u64 %rd1, [p_qkv];
	ld.param.u64 %rd2, [p_hist];
	ld.param.u64 %rd3, [p_w];
	ld.param.u64 %rd4, [p_out];
	ld.param.u64 %rd5, [p_hsnap];
	ld.param.u64 %rd6, [p_rqkv];
	ld.param.u32 %r1, [p_c];
	ld.param.u32 %r2, [p_batch];
	ld.param.u32 %r3, [p_rec];

	mov.u32 %r4, %ctaid.x;
	mov.u32 %r5, %ntid.x;
	mov.u32 %r6, %tid.x;
	mad.lo.u32 %r7, %r4, %r5, %r6; // c
	setp.ge.u32 %p1, %r7, %r1;
	@%p1 bra L_cb_done;
	mov.u32 %r10, %ctaid.y;
	mul.lo.u32 %r8, %r10, 16;      // t0, the CTA's first token
	setp.ge.u32 %p1, %r8, %r2;
	@%p1 bra L_cb_done;
	add.u32 %r11, %r8, 16;
	min.u32 %r11, %r11, %r2;         // t1, one past its last

	// Load weights w0..w3 once (v4.f32)
	mul.wide.u32 %rd7, %r7, 16;
	add.u64 %rd8, %rd3, %rd7;
	ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd8];

	mul.wide.u32 %rd9, %r1, 4; // c_bytes
	mul.wide.u32 %rd10, %r7, 4; // c * 4
	add.u64 %rd11, %rd2, %rd10; // conv_hist[0, c]
	mul.wide.u32 %rd16, %r8, %r1; shl.b64 %rd16, %rd16, 2; // t0 rows in bytes
	add.u64 %rd13, %rd1, %rd10; add.u64 %rd13, %rd13, %rd16; // qkv_b[t0, c]
	add.u64 %rd14, %rd4, %rd10; add.u64 %rd14, %rd14, %rd16; // out_b[t0, c]
	add.u64 %rd15, %rd6, %rd10; add.u64 %rd15, %rd15, %rd16; // replay_qkv[t0, c]
	setp.eq.u32 %p3, %r3, 1;
	@%p3 sub.u64 %rd15, %rd15, %rd9;                         // replay_qkv[t0 - 1, c] for RecordSpec only

	// The three x before t0: the history's (or conv_hist_snap's on replay/ping-pong), or the batch's own rows
	setp.eq.u32 %p4, %r8, 0;
	@!%p4 bra L_cb_own;
	add.u64 %rd17, %rd5, %rd10;       // conv_hist_snap[0, c]
	setp.ge.u32 %p3, %r3, 2;          // replay_from_snap (2) or ping_pong (3)?
	selp.u64 %rd12, %rd17, %rd11, %p3;
	ld.global.f32 %f4, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.f32 %f5, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.f32 %f6, [%rd12];
	bra L_cb_go;
L_cb_own:
	sub.u64 %rd12, %rd13, %rd9; ld.global.f32 %f6, [%rd12];
	sub.u64 %rd12, %rd12, %rd9; ld.global.f32 %f5, [%rd12];
	sub.u64 %rd12, %rd12, %rd9; ld.global.f32 %f4, [%rd12];
L_cb_go:
	and.b32 %r12, %r3, 1; setp.ne.u32 %p2, %r12, 0; // record replay_qkv (1 or 3)
	setp.eq.u32 %p4, %r3, 3;                        // ping_pong: also record slot 0
	setp.eq.u32 %p5, %r3, 1;                        // record_spec: snapshot post-t0 to hsnap

L_cb_wide8:
	add.u32 %r9, %r8, 8;
	setp.gt.u32 %p1, %r9, %r11;
	@%p1 bra L_cb_wide4;             // fewer than 8 left
	ld.global.f32 %f16, [%rd13]; add.u64 %rd13, %rd13, %rd9;
	ld.global.f32 %f17, [%rd13]; add.u64 %rd13, %rd13, %rd9;
	ld.global.f32 %f18, [%rd13]; add.u64 %rd13, %rd13, %rd9;
	ld.global.f32 %f19, [%rd13]; add.u64 %rd13, %rd13, %rd9;
	ld.global.f32 %f20, [%rd13]; add.u64 %rd13, %rd13, %rd9;
	ld.global.f32 %f21, [%rd13]; add.u64 %rd13, %rd13, %rd9;
	ld.global.f32 %f22, [%rd13]; add.u64 %rd13, %rd13, %rd9;
	ld.global.f32 %f23, [%rd13]; add.u64 %rd13, %rd13, %rd9;
	setp.ge.u32 %p3, %r8, 1;
	or.pred %p3, %p3, %p4;
	and.pred %p3, %p3, %p2;
	@%p3 st.global.f32 [%rd15], %f16;
	add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f17; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f18; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f19; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f20; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f21; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f22; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f23; add.u64 %rd15, %rd15, %rd9;
	setp.eq.u32 %p3, %r8, 0;
	and.pred %p3, %p3, %p5;
	@!%p3 bra L_cb_conv8;
	add.u64 %rd12, %rd5, %rd10;
	st.global.f32 [%rd12], %f5; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f6; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f16;
L_cb_conv8:
	mul.f32 %f8, %f4, %f0;
	fma.rn.f32 %f8, %f5, %f1, %f8;
	fma.rn.f32 %f8, %f6, %f2, %f8;
	fma.rn.f32 %f8, %f16, %f3, %f8;
	neg.f32 %f9, %f8;
	mul.f32 %f9, %f9, 0f3FB8AA3B;
	max.f32 %f9, %f9, 0fC2FE0000;
	min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9;
	add.f32 %f10, %f10, 0f3F800000;
	rcp.rn.f32 %f10, %f10;
	mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f5, %f0;
	fma.rn.f32 %f8, %f6, %f1, %f8;
	fma.rn.f32 %f8, %f16, %f2, %f8;
	fma.rn.f32 %f8, %f17, %f3, %f8;
	neg.f32 %f9, %f8;
	mul.f32 %f9, %f9, 0f3FB8AA3B;
	max.f32 %f9, %f9, 0fC2FE0000;
	min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9;
	add.f32 %f10, %f10, 0f3F800000;
	rcp.rn.f32 %f10, %f10;
	mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f6, %f0;
	fma.rn.f32 %f8, %f16, %f1, %f8;
	fma.rn.f32 %f8, %f17, %f2, %f8;
	fma.rn.f32 %f8, %f18, %f3, %f8;
	neg.f32 %f9, %f8;
	mul.f32 %f9, %f9, 0f3FB8AA3B;
	max.f32 %f9, %f9, 0fC2FE0000;
	min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9;
	add.f32 %f10, %f10, 0f3F800000;
	rcp.rn.f32 %f10, %f10;
	mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f16, %f0;
	fma.rn.f32 %f8, %f17, %f1, %f8;
	fma.rn.f32 %f8, %f18, %f2, %f8;
	fma.rn.f32 %f8, %f19, %f3, %f8;
	neg.f32 %f9, %f8;
	mul.f32 %f9, %f9, 0f3FB8AA3B;
	max.f32 %f9, %f9, 0fC2FE0000;
	min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9;
	add.f32 %f10, %f10, 0f3F800000;
	rcp.rn.f32 %f10, %f10;
	mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f17, %f0;
	fma.rn.f32 %f8, %f18, %f1, %f8;
	fma.rn.f32 %f8, %f19, %f2, %f8;
	fma.rn.f32 %f8, %f20, %f3, %f8;
	neg.f32 %f9, %f8;
	mul.f32 %f9, %f9, 0f3FB8AA3B;
	max.f32 %f9, %f9, 0fC2FE0000;
	min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9;
	add.f32 %f10, %f10, 0f3F800000;
	rcp.rn.f32 %f10, %f10;
	mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f18, %f0;
	fma.rn.f32 %f8, %f19, %f1, %f8;
	fma.rn.f32 %f8, %f20, %f2, %f8;
	fma.rn.f32 %f8, %f21, %f3, %f8;
	neg.f32 %f9, %f8;
	mul.f32 %f9, %f9, 0f3FB8AA3B;
	max.f32 %f9, %f9, 0fC2FE0000;
	min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9;
	add.f32 %f10, %f10, 0f3F800000;
	rcp.rn.f32 %f10, %f10;
	mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f19, %f0;
	fma.rn.f32 %f8, %f20, %f1, %f8;
	fma.rn.f32 %f8, %f21, %f2, %f8;
	fma.rn.f32 %f8, %f22, %f3, %f8;
	neg.f32 %f9, %f8;
	mul.f32 %f9, %f9, 0f3FB8AA3B;
	max.f32 %f9, %f9, 0fC2FE0000;
	min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9;
	add.f32 %f10, %f10, 0f3F800000;
	rcp.rn.f32 %f10, %f10;
	mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f20, %f0;
	fma.rn.f32 %f8, %f21, %f1, %f8;
	fma.rn.f32 %f8, %f22, %f2, %f8;
	fma.rn.f32 %f8, %f23, %f3, %f8;
	neg.f32 %f9, %f8;
	mul.f32 %f9, %f9, 0f3FB8AA3B;
	max.f32 %f9, %f9, 0fC2FE0000;
	min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9;
	add.f32 %f10, %f10, 0f3F800000;
	rcp.rn.f32 %f10, %f10;
	mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mov.f32 %f4, %f21; mov.f32 %f5, %f22; mov.f32 %f6, %f23;
	mov.u32 %r8, %r9;
	bra L_cb_wide8;

L_cb_wide4:
	add.u32 %r9, %r8, 4;
	setp.gt.u32 %p1, %r9, %r11;
	@%p1 bra L_cb_loop;             // fewer than 4 left
	ld.global.f32 %f16, [%rd13]; add.u64 %rd13, %rd13, %rd9;
	ld.global.f32 %f17, [%rd13]; add.u64 %rd13, %rd13, %rd9;
	ld.global.f32 %f18, [%rd13]; add.u64 %rd13, %rd13, %rd9;
	ld.global.f32 %f19, [%rd13]; add.u64 %rd13, %rd13, %rd9;
	setp.ge.u32 %p3, %r8, 1;
	or.pred %p3, %p3, %p4;
	and.pred %p3, %p3, %p2;
	@%p3 st.global.f32 [%rd15], %f16;
	add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f17; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f18; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f19; add.u64 %rd15, %rd15, %rd9;
	setp.eq.u32 %p3, %r8, 0;
	and.pred %p3, %p3, %p5;
	@!%p3 bra L_cb_conv4;
	add.u64 %rd12, %rd5, %rd10;
	st.global.f32 [%rd12], %f5; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f6; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f16;
L_cb_conv4:
	mul.f32 %f8, %f4, %f0;
	fma.rn.f32 %f8, %f5, %f1, %f8;
	fma.rn.f32 %f8, %f6, %f2, %f8;
	fma.rn.f32 %f8, %f16, %f3, %f8;
	neg.f32 %f9, %f8;
	mul.f32 %f9, %f9, 0f3FB8AA3B;
	max.f32 %f9, %f9, 0fC2FE0000;
	min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9;
	add.f32 %f10, %f10, 0f3F800000;
	rcp.rn.f32 %f10, %f10;
	mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f5, %f0;
	fma.rn.f32 %f8, %f6, %f1, %f8;
	fma.rn.f32 %f8, %f16, %f2, %f8;
	fma.rn.f32 %f8, %f17, %f3, %f8;
	neg.f32 %f9, %f8;
	mul.f32 %f9, %f9, 0f3FB8AA3B;
	max.f32 %f9, %f9, 0fC2FE0000;
	min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9;
	add.f32 %f10, %f10, 0f3F800000;
	rcp.rn.f32 %f10, %f10;
	mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f6, %f0;
	fma.rn.f32 %f8, %f16, %f1, %f8;
	fma.rn.f32 %f8, %f17, %f2, %f8;
	fma.rn.f32 %f8, %f18, %f3, %f8;
	neg.f32 %f9, %f8;
	mul.f32 %f9, %f9, 0f3FB8AA3B;
	max.f32 %f9, %f9, 0fC2FE0000;
	min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9;
	add.f32 %f10, %f10, 0f3F800000;
	rcp.rn.f32 %f10, %f10;
	mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f16, %f0;
	fma.rn.f32 %f8, %f17, %f1, %f8;
	fma.rn.f32 %f8, %f18, %f2, %f8;
	fma.rn.f32 %f8, %f19, %f3, %f8;
	neg.f32 %f9, %f8;
	mul.f32 %f9, %f9, 0f3FB8AA3B;
	max.f32 %f9, %f9, 0fC2FE0000;
	min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9;
	add.f32 %f10, %f10, 0f3F800000;
	rcp.rn.f32 %f10, %f10;
	mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mov.f32 %f4, %f17; mov.f32 %f5, %f18; mov.f32 %f6, %f19;
	mov.u32 %r8, %r9;
	bra L_cb_wide4;

L_cb_loop:
	setp.ge.u32 %p1, %r8, %r11;
	@%p1 bra L_cb_store;

	ld.global.f32 %f7, [%rd13]; // cur

	// Record replay_qkv[t-1, c] when record_spec && t >= 1, or replay_qkv[t, c] when ping_pong
	setp.ge.u32 %p3, %r8, 1;
	or.pred %p3, %p3, %p4;
	and.pred %p3, %p3, %p2;
	@%p3 st.global.f32 [%rd15], %f7;

	// conv + SiLU
	mul.f32 %f8, %f4, %f0;
	fma.rn.f32 %f8, %f5, %f1, %f8;
	fma.rn.f32 %f8, %f6, %f2, %f8;
	fma.rn.f32 %f8, %f7, %f3, %f8;

	neg.f32 %f9, %f8;
	mul.f32 %f9, %f9, 0f3FB8AA3B;
	max.f32 %f9, %f9, 0fC2FE0000;
	min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9;
	add.f32 %f10, %f10, 0f3F800000;
	rcp.rn.f32 %f10, %f10;
	mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11;

	// Shift registers
	mov.f32 %f4, %f5;
	mov.f32 %f5, %f6;
	mov.f32 %f6, %f7;

	// Snapshot post-t0 conv_hist when record_spec && t == 0
	setp.eq.u32 %p3, %r8, 0;
	and.pred %p3, %p3, %p5;
	@!%p3 bra L_cb_next;
	add.u64 %rd12, %rd5, %rd10;
	st.global.f32 [%rd12], %f4; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f5; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f6;

L_cb_next:
	add.u64 %rd13, %rd13, %rd9;
	add.u64 %rd14, %rd14, %rd9;
	add.u64 %rd15, %rd15, %rd9;
	add.u32 %r8, %r8, 1;
	bra L_cb_loop;

L_cb_store:
	// The history after the batch is stored by the CTA that read the old one (the
	// one holding token 0), so no CTA reads what another writes: from its
	// registers if it holds the last token too, else the batch's last three rows.
	setp.ne.u32 %p1, %r10, 0;
	@%p1 bra L_cb_done;
	setp.eq.u32 %p1, %r11, %r2;
	@%p1 bra L_cb_hist;
	sub.u32 %r12, %r2, 3;
	mul.wide.u32 %rd16, %r12, %r1; shl.b64 %rd16, %rd16, 2;
	add.u64 %rd12, %rd1, %rd10; add.u64 %rd12, %rd12, %rd16; // qkv_b[batch - 3, c]
	ld.global.f32 %f4, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.f32 %f5, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.f32 %f6, [%rd12];
L_cb_hist:
	st.global.f32 [%rd11], %f4; add.u64 %rd12, %rd11, %rd9;
	st.global.f32 [%rd12], %f5; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f6;

L_cb_done:
	ret;
}

// ============================================================================
// 16. bonsai_gdn_qk_l2norm_batch_f32(conv_out_b, q_norm_b, k_norm_b,
//         conv_c, nk, head_dim, eps, q_scale, batch)
//     Direct zero-copy Q+K L2 norm from conv_out_b across all batch tokens.
//     A head's column c is written at (c % 8) * 16 + c / 8 of its 128 floats.
//     grid = (2 * nk, batch, 1), block = (32, 1, 1); head_dim == 128.
// ============================================================================
.visible .entry bonsai_gdn_qk_l2norm_batch_f32(
	.param .u64 p_conv,
	.param .u64 p_qn,
	.param .u64 p_kn,
	.param .u32 p_convc,
	.param .u32 p_nk,
	.param .u32 p_hd,
	.param .f32 p_eps,
	.param .f32 p_qscale,
	.param .u32 p_batch
)
{
	.reg .pred %p<3>;
	.reg .b32 %r<14>;
	.reg .b64 %rd<10>;
	.reg .f32 %f<12>;

	ld.param.u64 %rd1, [p_conv];
	ld.param.u64 %rd2, [p_qn];
	ld.param.u64 %rd3, [p_kn];
	ld.param.u32 %r1, [p_convc];
	ld.param.u32 %r2, [p_nk];
	ld.param.u32 %r3, [p_hd];
	ld.param.f32 %f0, [p_eps];
	ld.param.f32 %f1, [p_qscale];
	ld.param.u32 %r4, [p_batch];

	mov.u32 %r5, %ctaid.x; // 0..2*nk-1 (0..nk-1 = Q, nk..2*nk-1 = K)
	mov.u32 %r6, %ctaid.y; // b
	mov.u32 %r7, %tid.x;   // lane 0..31
	shl.b32 %r8, %r2, 1;
	setp.ge.u32 %p1, %r5, %r8;
	@%p1 bra L_qkb_done;
	setp.ge.u32 %p1, %r6, %r4;
	@%p1 bra L_qkb_done;

	setp.lt.u32 %p2, %r5, %r2; // is_q
	sub.u32 %r9, %r5, %r2;
	selp.u32 %r10, %r5, %r9, %p2; // h in 0..nk-1
	selp.f32 %f2, %f1, 0f3f800000, %p2; // scale

	// src = conv_out_b[b * conv_c + (is_q ? 0 : nk*hd) + h * hd + lane]
	mul.lo.u32 %r11, %r2, %r3; // qk_len = nk * hd
	selp.u32 %r12, 0, %r11, %p2;
	mad.lo.u32 %r13, %r6, %r1, %r12;
	mad.lo.u32 %r13, %r10, %r3, %r13;
	add.u32 %r13, %r13, %r7;
	mul.wide.u32 %rd4, %r13, 4;
	add.u64 %rd5, %rd1, %rd4;

	// head_dim == 128 -> 4 floats/lane.
	ld.global.f32 %f3, [%rd5 +   0];
	ld.global.f32 %f4, [%rd5 + 128];
	ld.global.f32 %f5, [%rd5 + 256];
	ld.global.f32 %f6, [%rd5 + 384];

	mul.f32 %f7, %f3, %f3;
	fma.rn.f32 %f7, %f4, %f4, %f7;
	fma.rn.f32 %f7, %f5, %f5, %f7;
	fma.rn.f32 %f7, %f6, %f6, %f7;

	shfl.sync.bfly.b32 %f8, %f7, 16, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
	shfl.sync.bfly.b32 %f8, %f7,  8, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
	shfl.sync.bfly.b32 %f8, %f7,  4, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
	shfl.sync.bfly.b32 %f8, %f7,  2, 31, 0xffffffff; add.f32 %f7, %f7, %f8;
	shfl.sync.bfly.b32 %f8, %f7,  1, 31, 0xffffffff; add.f32 %f7, %f7, %f8;

	add.f32 %f7, %f7, %f0;
	sqrt.rn.f32 %f7, %f7;
	rcp.rn.f32 %f7, %f7;
	mul.f32 %f9, %f2, %f7;

	mul.f32 %f3, %f3, %f9;
	mul.f32 %f4, %f4, %f9;
	mul.f32 %f5, %f5, %f9;
	mul.f32 %f6, %f6, %f9;

	// dst = (is_q ? q_norm_b : k_norm_b)[b * qk_len + h * hd + slot]: the head's column
	// c at slot (c % 8) * 16 + c / 8, so that the recurrence's thread j reads its 16
	// columns j + 8 m as four v4 loads. This lane's columns are lane + 32 i: 4 i on.
	and.b32 %r12, %r7, 7;
	shl.b32 %r12, %r12, 4;
	shr.u32 %r13, %r7, 3;
	add.u32 %r13, %r12, %r13;
	mad.lo.u32 %r12, %r6, %r11, %r13;
	mad.lo.u32 %r12, %r10, %r3, %r12;
	mul.wide.u32 %rd6, %r12, 4;
	selp.u64 %rd7, %rd2, %rd3, %p2;
	add.u64 %rd8, %rd7, %rd6;

	st.global.f32 [%rd8 +  0], %f3;
	st.global.f32 [%rd8 + 16], %f4;
	st.global.f32 [%rd8 + 32], %f5;
	st.global.f32 [%rd8 + 48], %f6;

L_qkb_done:
	ret;
}

// ============================================================================
// 17. bonsai_gdn_step_tiled_batch_f32(state, state_snap, q_b, k_b, conv_out_b,
//         decay_b, beta_b, y_b, conv_c, qk_len, nk, nv, head_dim, batch, rec_mode)
//     Keeps a row of S IN REGISTERS across all `t = 0..batch`: 8 threads to a row,
//     thread j the 16 columns j + 8 m. Loads ssm_state ONCE (or state_snap when
//     rec_mode == 2, skipping slot 0 of decay_b/beta_b so verify buffers are
//     replayed in place), writes state_snap after t==0 (if rec_mode == 1), reads
//     V directly from conv_out_b[t*conv_c + 2*qk_len + ...], stores final
//     ssm_state ONCE.
//     A row's dot (with k, then with q) sums in one fixed order: column c is lane
//     c % 32; a lane's four columns (32 apart) by a product and three fused steps;
//     then lanes 16 apart, 8, 4, 2 and 1. Thread j holds lanes j, j + 8, j + 16 and
//     j + 24, so the sums 16 and 8 apart are between its own registers and three
//     shuffles finish. (With 4 columns a thread, 32 threads a row, it was five
//     shuffles for each dot and 62 instructions a row and token; this is 27, and
//     the bits are the same.)
//     q_b and k_b hold a head's column c at (c % 8) * 16 + c / 8, so a thread's 16
//     are four v4 loads.
//     The snapshot's stores are outside the token loop: the loop runs to an end,
//     which is the first token alone when the state after it is to be kept, then the
//     rest. (As `if t == 0 and recording` in the loop's body, the driver's compiler
//     made them 16 predicated stores issued for every token: 22% of the kernel's
//     time over 128 tokens.)
//     grid = (nv, 8, 1), block = (128, 1, 1); requires head_dim == 128.
// ============================================================================
.visible .entry bonsai_gdn_step_tiled_batch_f32(
	.param .u64 p_state,
	.param .u64 p_ssnap,
	.param .u64 p_qb,
	.param .u64 p_kb,
	.param .u64 p_conv,
	.param .u64 p_decb,
	.param .u64 p_betb,
	.param .u64 p_yb,
	.param .u32 p_convc,
	.param .u32 p_qklen,
	.param .u32 p_nk,
	.param .u32 p_nv,
	.param .u32 p_hd,
	.param .u32 p_batch,
	.param .u32 p_rec
)
{
	.reg .pred %p<5>;
	.reg .b32 %r<19>;
	.reg .b64 %rd<26>;
	.reg .f32 %f<48>;

	ld.param.u64 %rd1, [p_state];
	ld.param.u64 %rd2, [p_ssnap];
	ld.param.u64 %rd3, [p_qb];
	ld.param.u64 %rd4, [p_kb];
	ld.param.u64 %rd5, [p_conv];
	ld.param.u64 %rd6, [p_decb];
	ld.param.u64 %rd7, [p_betb];
	ld.param.u64 %rd8, [p_yb];
	ld.param.u32 %r1, [p_convc];
	ld.param.u32 %r2, [p_qklen];
	ld.param.u32 %r3, [p_nk];
	ld.param.u32 %r4, [p_nv];
	ld.param.u32 %r5, [p_hd];
	ld.param.u32 %r6, [p_batch];
	ld.param.u32 %r7, [p_rec];

	mov.u32 %r8,  %ctaid.x; // hv
	mov.u32 %r9,  %ctaid.y; // row_blk (0..7)
	mov.u32 %r10, %tid.x;
	shr.u32 %r11, %r10, 3;  // the row in the CTA (0..15): 8 threads, 4 rows a warp
	and.b32 %r12, %r10, 7;  // j: the thread's columns are j + 8 m
	shl.b32 %r13, %r9, 4;
	add.u32 %r13, %r13, %r11; // row r (0..127)

	setp.ge.u32 %p1, %r8, %r4;
	@%p1 bra L_gb_done;
	setp.ge.u32 %p1, %r13, %r5;
	@%p1 bra L_gb_done;

	// hk = hv % nk
	rem.u32 %r14, %r8, %r3;
	// hv * 128 + r
	shl.b32 %r15, %r8, 7;
	add.u32 %r15, %r15, %r13;

	// State row offset = ((hv * 128 + r) * 128 + j) * 4; column j + 8 m is 32 m bytes on.
	shl.b32 %r16, %r15, 7;
	add.u32 %r16, %r16, %r12;
	mul.wide.u32 %rd9, %r16, 4;
	add.u64 %rd10, %rd1, %rd9; // state ptr (always written at end)
	add.u64 %rd11, %rd2, %rd9; // state_snap ptr
	setp.eq.u32 %p3, %r7, 2;   // replay_from_snap?
	selp.u64 %rd12, %rd11, %rd10, %p3;

	ld.global.f32 %f16, [%rd12 +   0];
	ld.global.f32 %f17, [%rd12 +  32];
	ld.global.f32 %f18, [%rd12 +  64];
	ld.global.f32 %f19, [%rd12 +  96];
	ld.global.f32 %f20, [%rd12 + 128];
	ld.global.f32 %f21, [%rd12 + 160];
	ld.global.f32 %f22, [%rd12 + 192];
	ld.global.f32 %f23, [%rd12 + 224];
	ld.global.f32 %f24, [%rd12 + 256];
	ld.global.f32 %f25, [%rd12 + 288];
	ld.global.f32 %f26, [%rd12 + 320];
	ld.global.f32 %f27, [%rd12 + 352];
	ld.global.f32 %f28, [%rd12 + 384];
	ld.global.f32 %f29, [%rd12 + 416];
	ld.global.f32 %f30, [%rd12 + 448];
	ld.global.f32 %f31, [%rd12 + 480];

	// Per-token pointer bases & strides
	shl.b32 %r16, %r14, 7;
	shl.b32 %r17, %r12, 4;
	add.u32 %r16, %r16, %r17; // hk * 128 + j * 16: the thread's 16 of q and of k
	mul.wide.u32 %rd12, %r16, 4;
	add.u64 %rd13, %rd3, %rd12; // q_ptr
	add.u64 %rd14, %rd4, %rd12; // k_ptr
	mul.wide.u32 %rd15, %r2, 4; // qk_stride = qk_len * 4

	shl.b32 %r16, %r2, 1;
	add.u32 %r16, %r16, %r15; // 2*qk_len + hv*128 + r
	mul.wide.u32 %rd16, %r16, 4;
	add.u64 %rd17, %rd5, %rd16; // v_ptr in conv_out_b
	mul.wide.u32 %rd18, %r1, 4; // conv_stride = conv_c * 4

	mul.wide.u32 %rd19, %r8, 4;
	add.u64 %rd20, %rd6, %rd19; // decay_ptr
	add.u64 %rd21, %rd7, %rd19; // beta_ptr
	mul.wide.u32 %rd22, %r4, 4; // nv_stride = nv * 4
	@%p3 add.u64 %rd20, %rd20, %rd22; // skip slot 0 on replay_from_snap
	@%p3 add.u64 %rd21, %rd21, %rd22;

	mul.wide.u32 %rd23, %r15, 4;
	add.u64 %rd24, %rd8, %rd23; // y_ptr
	shl.b32 %r16, %r4, 7;       // d_inner = nv * 128
	mul.wide.u32 %rd25, %r16, 4; // y_stride = d_inner * 4

	setp.eq.u32 %p2, %r7, 1;
	setp.eq.u32 %p4, %r12, 0;   // the row's thread that stores y
	mov.u32 %r17, 0;
	// The loop's end: the first token alone when the state after it is to be kept.
	min.u32 %r18, %r6, 1;
	selp.u32 %r18, %r18, %r6, %p2;
L_gb_loop:
	setp.ge.u32 %p1, %r17, %r18;
	@%p1 bra L_gb_part;

	ld.global.f32 %f0, [%rd20]; // decay
	ld.global.f32 %f1, [%rd21]; // beta
	ld.global.f32 %f2, [%rd17]; // v

	ld.global.v4.f32 {%f32, %f33, %f34, %f35}, [%rd14 +  0];  // k of columns j + 8 m, m = 0..3, then 4 a go
	ld.global.v4.f32 {%f36, %f37, %f38, %f39}, [%rd14 + 16];
	ld.global.v4.f32 {%f40, %f41, %f42, %f43}, [%rd14 + 32];
	ld.global.v4.f32 {%f44, %f45, %f46, %f47}, [%rd14 + 48];

	mul.f32 %f16, %f16, %f0;
	mul.f32 %f17, %f17, %f0;
	mul.f32 %f18, %f18, %f0;
	mul.f32 %f19, %f19, %f0;
	mul.f32 %f20, %f20, %f0;
	mul.f32 %f21, %f21, %f0;
	mul.f32 %f22, %f22, %f0;
	mul.f32 %f23, %f23, %f0;
	mul.f32 %f24, %f24, %f0;
	mul.f32 %f25, %f25, %f0;
	mul.f32 %f26, %f26, %f0;
	mul.f32 %f27, %f27, %f0;
	mul.f32 %f28, %f28, %f0;
	mul.f32 %f29, %f29, %f0;
	mul.f32 %f30, %f30, %f0;
	mul.f32 %f31, %f31, %f0;

	// S k. Lane j + 8 a is columns m = a, a + 4, a + 8, a + 12; %f8..%f11 are a = 0..3.
	mul.f32 %f8, %f16, %f32;
	mul.f32 %f9, %f17, %f33;
	mul.f32 %f10, %f18, %f34;
	mul.f32 %f11, %f19, %f35;
	fma.rn.f32 %f8, %f20, %f36, %f8;
	fma.rn.f32 %f9, %f21, %f37, %f9;
	fma.rn.f32 %f10, %f22, %f38, %f10;
	fma.rn.f32 %f11, %f23, %f39, %f11;
	fma.rn.f32 %f8, %f24, %f40, %f8;
	fma.rn.f32 %f9, %f25, %f41, %f9;
	fma.rn.f32 %f10, %f26, %f42, %f10;
	fma.rn.f32 %f11, %f27, %f43, %f11;
	fma.rn.f32 %f8, %f28, %f44, %f8;
	fma.rn.f32 %f9, %f29, %f45, %f9;
	fma.rn.f32 %f10, %f30, %f46, %f10;
	fma.rn.f32 %f11, %f31, %f47, %f11;
	add.f32 %f8, %f8, %f10;  // lanes 16 apart
	add.f32 %f9, %f9, %f11;
	add.f32 %f8, %f8, %f9;   // lanes 8 apart
	shfl.sync.bfly.b32 %f12, %f8, 4, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f12;

	sub.f32 %f3, %f2, %f8;
	mul.f32 %f3, %f3, %f1;

	fma.rn.f32 %f16, %f3, %f32, %f16;
	fma.rn.f32 %f17, %f3, %f33, %f17;
	fma.rn.f32 %f18, %f3, %f34, %f18;
	fma.rn.f32 %f19, %f3, %f35, %f19;
	fma.rn.f32 %f20, %f3, %f36, %f20;
	fma.rn.f32 %f21, %f3, %f37, %f21;
	fma.rn.f32 %f22, %f3, %f38, %f22;
	fma.rn.f32 %f23, %f3, %f39, %f23;
	fma.rn.f32 %f24, %f3, %f40, %f24;
	fma.rn.f32 %f25, %f3, %f41, %f25;
	fma.rn.f32 %f26, %f3, %f42, %f26;
	fma.rn.f32 %f27, %f3, %f43, %f27;
	fma.rn.f32 %f28, %f3, %f44, %f28;
	fma.rn.f32 %f29, %f3, %f45, %f29;
	fma.rn.f32 %f30, %f3, %f46, %f30;
	fma.rn.f32 %f31, %f3, %f47, %f31;

	// S q, the same way; q four columns at a time.
	ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd13 +  0];
	mul.f32 %f8, %f16, %f4;
	mul.f32 %f9, %f17, %f5;
	mul.f32 %f10, %f18, %f6;
	mul.f32 %f11, %f19, %f7;
	ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd13 + 16];
	fma.rn.f32 %f8, %f20, %f4, %f8;
	fma.rn.f32 %f9, %f21, %f5, %f9;
	fma.rn.f32 %f10, %f22, %f6, %f10;
	fma.rn.f32 %f11, %f23, %f7, %f11;
	ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd13 + 32];
	fma.rn.f32 %f8, %f24, %f4, %f8;
	fma.rn.f32 %f9, %f25, %f5, %f9;
	fma.rn.f32 %f10, %f26, %f6, %f10;
	fma.rn.f32 %f11, %f27, %f7, %f11;
	ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd13 + 48];
	fma.rn.f32 %f8, %f28, %f4, %f8;
	fma.rn.f32 %f9, %f29, %f5, %f9;
	fma.rn.f32 %f10, %f30, %f6, %f10;
	fma.rn.f32 %f11, %f31, %f7, %f11;
	add.f32 %f8, %f8, %f10;  // lanes 16 apart
	add.f32 %f9, %f9, %f11;
	add.f32 %f8, %f8, %f9;   // lanes 8 apart
	shfl.sync.bfly.b32 %f12, %f8, 4, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f12;

	@%p4 st.global.f32 [%rd24], %f8;

	add.u64 %rd13, %rd13, %rd15;
	add.u64 %rd14, %rd14, %rd15;
	add.u64 %rd17, %rd17, %rd18;
	add.u64 %rd20, %rd20, %rd22;
	add.u64 %rd21, %rd21, %rd22;
	add.u64 %rd24, %rd24, %rd25;
	add.u32 %r17, %r17, 1;
	bra L_gb_loop;

L_gb_part:
	// The loop's end is reached: every token is done, or the first is and the state
	// after it is to be kept (never before a token has been worked).
	setp.ne.u32 %p3, %r17, 0;
	and.pred %p3, %p3, %p2;
	@!%p3 bra L_gb_store;
	st.global.f32 [%rd11 +   0], %f16;
	st.global.f32 [%rd11 +  32], %f17;
	st.global.f32 [%rd11 +  64], %f18;
	st.global.f32 [%rd11 +  96], %f19;
	st.global.f32 [%rd11 + 128], %f20;
	st.global.f32 [%rd11 + 160], %f21;
	st.global.f32 [%rd11 + 192], %f22;
	st.global.f32 [%rd11 + 224], %f23;
	st.global.f32 [%rd11 + 256], %f24;
	st.global.f32 [%rd11 + 288], %f25;
	st.global.f32 [%rd11 + 320], %f26;
	st.global.f32 [%rd11 + 352], %f27;
	st.global.f32 [%rd11 + 384], %f28;
	st.global.f32 [%rd11 + 416], %f29;
	st.global.f32 [%rd11 + 448], %f30;
	st.global.f32 [%rd11 + 480], %f31;
	setp.ne.u32 %p2, %r12, %r12; // kept: not again
	mov.u32 %r18, %r6;           // now the rest of the tokens
	bra L_gb_loop;

L_gb_store:
	st.global.f32 [%rd10 +   0], %f16;
	st.global.f32 [%rd10 +  32], %f17;
	st.global.f32 [%rd10 +  64], %f18;
	st.global.f32 [%rd10 +  96], %f19;
	st.global.f32 [%rd10 + 128], %f20;
	st.global.f32 [%rd10 + 160], %f21;
	st.global.f32 [%rd10 + 192], %f22;
	st.global.f32 [%rd10 + 224], %f23;
	st.global.f32 [%rd10 + 256], %f24;
	st.global.f32 [%rd10 + 288], %f25;
	st.global.f32 [%rd10 + 320], %f26;
	st.global.f32 [%rd10 + 352], %f27;
	st.global.f32 [%rd10 + 384], %f28;
	st.global.f32 [%rd10 + 416], %f29;
	st.global.f32 [%rd10 + 448], %f30;
	st.global.f32 [%rd10 + 480], %f31;

L_gb_done:
	ret;
}

// ============================================================================
// 18. bonsai_gdn_norm_gate_batch_f32(y_b, z_b, w, out_b, nv, head_dim, eps, batch)
//     Batched RMSNorm(y) * w * silu(z) across all (hv, tok) in ONE launch.
//     grid = (nv, batch, 1), block = (32, 1, 1); requires head_dim == 128.
// ============================================================================
.visible .entry bonsai_gdn_norm_gate_batch_f32(
	.param .u64 p_y,
	.param .u64 p_z,
	.param .u64 p_w,
	.param .u64 p_out,
	.param .u32 p_nv,
	.param .u32 p_hd,
	.param .f32 p_eps,
	.param .u32 p_batch
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<10>;
	.reg .b64 %rd<10>;
	.reg .f32 %f<20>;

	ld.param.u64 %rd1, [p_y];
	ld.param.u64 %rd2, [p_z];
	ld.param.u64 %rd3, [p_w];
	ld.param.u64 %rd4, [p_out];
	ld.param.u32 %r1, [p_nv];
	ld.param.u32 %r2, [p_hd];
	ld.param.f32 %f0, [p_eps];
	ld.param.u32 %r3, [p_batch];

	mov.u32 %r4, %ctaid.x; // hv
	mov.u32 %r5, %ctaid.y; // b
	mov.u32 %r6, %tid.x;   // lane 0..31
	setp.ge.u32 %p1, %r4, %r1;
	@%p1 bra L_ngb_done;
	setp.ge.u32 %p1, %r5, %r3;
	@%p1 bra L_ngb_done;

	mad.lo.u32 %r7, %r5, %r1, %r4; // b * nv + hv
	mul.lo.u32 %r8, %r7, %r2;      // * hd
	add.u32 %r8, %r8, %r6;         // + lane
	mul.wide.u32 %rd5, %r8, 4;
	add.u64 %rd6, %rd1, %rd5; // y
	add.u64 %rd7, %rd2, %rd5; // z
	add.u64 %rd8, %rd4, %rd5; // out
	mul.wide.u32 %rd9, %r6, 4;
	add.u64 %rd9, %rd3, %rd9; // w[lane]

	ld.global.f32 %f1, [%rd6 +   0];
	ld.global.f32 %f2, [%rd6 + 128];
	ld.global.f32 %f3, [%rd6 + 256];
	ld.global.f32 %f4, [%rd6 + 384];

	mul.f32 %f5, %f1, %f1;
	fma.rn.f32 %f5, %f2, %f2, %f5;
	fma.rn.f32 %f5, %f3, %f3, %f5;
	fma.rn.f32 %f5, %f4, %f4, %f5;

	shfl.sync.bfly.b32 %f6, %f5, 16, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
	shfl.sync.bfly.b32 %f6, %f5,  8, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
	shfl.sync.bfly.b32 %f6, %f5,  4, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
	shfl.sync.bfly.b32 %f6, %f5,  2, 31, 0xffffffff; add.f32 %f5, %f5, %f6;
	shfl.sync.bfly.b32 %f6, %f5,  1, 31, 0xffffffff; add.f32 %f5, %f5, %f6;

	cvt.rn.f32.u32 %f7, %r2;
	rcp.rn.f32 %f7, %f7;
	fma.rn.f32 %f5, %f5, %f7, %f0;
	sqrt.rn.f32 %f5, %f5;
	rcp.rn.f32 %f8, %f5; // inv_rms

	// 4 elements unrolled
	ld.global.nc.f32 %f9,  [%rd9 +   0]; ld.global.f32 %f10, [%rd7 +   0];
	neg.f32 %f11, %f10; mul.f32 %f11, %f11, 0f3FB8AA3B; max.f32 %f11, %f11, 0fC2FE0000; min.f32 %f11, %f11, 0f42FE0000;
	ex2.approx.f32 %f12, %f11; add.f32 %f12, %f12, 0f3F800000; rcp.rn.f32 %f12, %f12; mul.f32 %f13, %f10, %f12;
	mul.f32 %f14, %f1, %f8; mul.f32 %f14, %f14, %f9; mul.f32 %f14, %f14, %f13; st.global.f32 [%rd8 +   0], %f14;

	ld.global.nc.f32 %f9,  [%rd9 + 128]; ld.global.f32 %f10, [%rd7 + 128];
	neg.f32 %f11, %f10; mul.f32 %f11, %f11, 0f3FB8AA3B; max.f32 %f11, %f11, 0fC2FE0000; min.f32 %f11, %f11, 0f42FE0000;
	ex2.approx.f32 %f12, %f11; add.f32 %f12, %f12, 0f3F800000; rcp.rn.f32 %f12, %f12; mul.f32 %f13, %f10, %f12;
	mul.f32 %f14, %f2, %f8; mul.f32 %f14, %f14, %f9; mul.f32 %f14, %f14, %f13; st.global.f32 [%rd8 + 128], %f14;

	ld.global.nc.f32 %f9,  [%rd9 + 256]; ld.global.f32 %f10, [%rd7 + 256];
	neg.f32 %f11, %f10; mul.f32 %f11, %f11, 0f3FB8AA3B; max.f32 %f11, %f11, 0fC2FE0000; min.f32 %f11, %f11, 0f42FE0000;
	ex2.approx.f32 %f12, %f11; add.f32 %f12, %f12, 0f3F800000; rcp.rn.f32 %f12, %f12; mul.f32 %f13, %f10, %f12;
	mul.f32 %f14, %f3, %f8; mul.f32 %f14, %f14, %f9; mul.f32 %f14, %f14, %f13; st.global.f32 [%rd8 + 256], %f14;

	ld.global.nc.f32 %f9,  [%rd9 + 384]; ld.global.f32 %f10, [%rd7 + 384];
	neg.f32 %f11, %f10; mul.f32 %f11, %f11, 0f3FB8AA3B; max.f32 %f11, %f11, 0fC2FE0000; min.f32 %f11, %f11, 0f42FE0000;
	ex2.approx.f32 %f12, %f11; add.f32 %f12, %f12, 0f3F800000; rcp.rn.f32 %f12, %f12; mul.f32 %f13, %f10, %f12;
	mul.f32 %f14, %f4, %f8; mul.f32 %f14, %f14, %f9; mul.f32 %f14, %f14, %f13; st.global.f32 [%rd8 + 384], %f14;

L_ngb_done:
	ret;
}

// ============================================================================
// 19. bonsai_mtp_chain_tok_u32(tok_ids, dst_slot, src_tok, mtp_tok,
//         mtp_pos_dev, pos_dev, pos_delta)
//     Zero-sync GPU token chaining for fused 3x-draft + B=4-verify CUDA graph.
//     grid = (1, 1, 1), block = (1, 1, 1).
// ============================================================================
.visible .entry bonsai_mtp_chain_tok_u32(
	.param .u64 p_tok_ids,
	.param .u32 p_dst_slot,
	.param .u64 p_src_tok,
	.param .u64 p_mtp_tok,
	.param .u64 p_mtp_pos,
	.param .u64 p_pos_dev,
	.param .u32 p_delta
)
{
	.reg .u32 %r<6>;
	.reg .u64 %rd<8>;

	ld.param.u64 %rd1, [p_tok_ids];
	ld.param.u32 %r1,  [p_dst_slot];
	ld.param.u64 %rd2, [p_src_tok];
	ld.param.u64 %rd3, [p_mtp_tok];
	ld.param.u64 %rd4, [p_mtp_pos];
	ld.param.u64 %rd5, [p_pos_dev];
	ld.param.u32 %r2,  [p_delta];

	ld.global.u32 %r3, [%rd2];       // tok = src_tok[0]
	mul.wide.u32 %rd6, %r1, 4;
	add.u64 %rd6, %rd1, %rd6;
	st.global.u32 [%rd6], %r3;       // tok_ids[dst_slot] = tok
	st.global.u32 [%rd3], %r3;       // mtp_tok[0] = tok

	ld.global.u32 %r4, [%rd5];       // pos = pos_dev[0]
	add.u32 %r5, %r4, %r2;           // pos + delta
	st.global.u32 [%rd4], %r5;       // mtp_pos_dev[0] = pos + delta
	ret;
}

// ============================================================================
// 20. bonsai_gqa_combine_gate_v2_f32(part_m, part_l, part_o, gate, out,
//        n_heads, head_dim, n_splits, batch)
//    grid = (n_heads * batch, 1, 1), block = (256, 1, 1); n_splits <= 512 and a
//    multiple of 4. Stages each split's m and l in shared memory, then merges the
//    partials four at a time (independent loads) and applies * sigmoid(gate).
// ============================================================================
.visible .entry bonsai_gqa_combine_gate_v2_f32(
	.param .u64 p_pm,
	.param .u64 p_pl,
	.param .u64 p_po,
	.param .u64 p_gate,
	.param .u64 p_out,
	.param .u32 p_nh,
	.param .u32 p_hd,
	.param .u32 p_splits,
	.param .u32 p_batch
)
{
	.shared .align 4 .f32 sm_cm[512];
	.shared .align 4 .f32 sm_cl[512];
	.reg .pred %p<8>;
	.reg .b32 %r<20>;
	.reg .b64 %rd<20>;
	.reg .f32 %f<40>;

	ld.param.u64 %rd1, [p_pm];
	ld.param.u64 %rd2, [p_pl];
	ld.param.u64 %rd3, [p_po];
	ld.param.u64 %rd4, [p_gate];
	ld.param.u64 %rd5, [p_out];
	ld.param.u32 %r1, [p_nh];
	ld.param.u32 %r2, [p_hd];
	ld.param.u32 %r3, [p_splits];
	ld.param.u32 %r4, [p_batch];

	mov.u32 %r5, %ctaid.x;
	mov.u32 %r6, %tid.x;
	mul.lo.u32 %r7, %r1, %r4;
	setp.ge.u32 %p1, %r5, %r7;
	@%p1 bra L_c2_done;
	mul.lo.u32 %r8, %r5, %r3;            // base = bh * n_splits

	// Stage m and l for every split.
	mov.u32 %r9, %r6;
L_c2_stage:
	setp.ge.u32 %p2, %r9, %r3;
	@%p2 bra L_c2_staged;
	add.u32 %r10, %r8, %r9;
	mul.wide.u32 %rd6, %r10, 4;
	add.u64 %rd7, %rd1, %rd6; ld.global.f32 %f1, [%rd7];
	add.u64 %rd7, %rd2, %rd6; ld.global.f32 %f2, [%rd7];
	mul.wide.u32 %rd8, %r9, 4;
	mov.u64 %rd9, sm_cm; add.u64 %rd9, %rd9, %rd8; st.shared.f32 [%rd9], %f1;
	mov.u64 %rd9, sm_cl; add.u64 %rd9, %rd9, %rd8; st.shared.f32 [%rd9], %f2;
	add.u32 %r9, %r9, 256;
	bra L_c2_stage;
L_c2_staged:
	bar.sync 0;

	// m_max over non-empty splits.
	mov.f32 %f0, 0fff7fffff;
	mov.u32 %r9, 0;
	mov.u64 %rd10, sm_cm;
	mov.u64 %rd11, sm_cl;
L_c2_max:
	setp.ge.u32 %p2, %r9, %r3;
	@%p2 bra L_c2_acc0;
	mul.wide.u32 %rd8, %r9, 4;
	add.u64 %rd9, %rd11, %rd8; ld.shared.f32 %f1, [%rd9];
	add.u64 %rd9, %rd10, %rd8; ld.shared.f32 %f2, [%rd9];
	setp.gt.f32 %p3, %f1, 0f00000000;
	max.f32 %f3, %f0, %f2;
	selp.f32 %f0, %f3, %f0, %p3;
	add.u32 %r9, %r9, 1;
	bra L_c2_max;

L_c2_acc0:
	mov.f32 %f4, 0f00000000;             // l_tot
	mov.f32 %f5, 0f00000000;             // o_tot
	mov.u32 %r9, 0;
L_c2_acc:
	setp.ge.u32 %p2, %r9, %r3;
	@%p2 bra L_c2_finish;
	// Four independent partial loads first.
	add.u32 %r10, %r8, %r9;
	shl.b32 %r11, %r10, 8;
	add.u32 %r11, %r11, %r6;
	mul.wide.u32 %rd12, %r11, 4;
	add.u64 %rd12, %rd3, %rd12;
	ld.global.f32 %f10, [%rd12];
	ld.global.f32 %f11, [%rd12+1024];
	ld.global.f32 %f12, [%rd12+2048];
	ld.global.f32 %f13, [%rd12+3072];
	mul.wide.u32 %rd8, %r9, 4;
	add.u64 %rd13, %rd11, %rd8;
	add.u64 %rd14, %rd10, %rd8;
	ld.shared.f32 %f20, [%rd13];  ld.shared.f32 %f24, [%rd14];
	ld.shared.f32 %f21, [%rd13+4];  ld.shared.f32 %f25, [%rd14+4];
	ld.shared.f32 %f22, [%rd13+8];  ld.shared.f32 %f26, [%rd14+8];
	ld.shared.f32 %f23, [%rd13+12]; ld.shared.f32 %f27, [%rd14+12];
	// w_s = l_s > 0 ? exp(m_s - m_max) : 0
	sub.f32 %f28, %f24, %f0; mul.f32 %f28, %f28, 0f3fb8aa3b; ex2.approx.f32 %f28, %f28;
	sub.f32 %f29, %f25, %f0; mul.f32 %f29, %f29, 0f3fb8aa3b; ex2.approx.f32 %f29, %f29;
	sub.f32 %f30, %f26, %f0; mul.f32 %f30, %f30, 0f3fb8aa3b; ex2.approx.f32 %f30, %f30;
	sub.f32 %f31, %f27, %f0; mul.f32 %f31, %f31, 0f3fb8aa3b; ex2.approx.f32 %f31, %f31;
	setp.gt.f32 %p4, %f20, 0f00000000; selp.f32 %f28, %f28, 0f00000000, %p4;
	setp.gt.f32 %p5, %f21, 0f00000000; selp.f32 %f29, %f29, 0f00000000, %p5;
	setp.gt.f32 %p6, %f22, 0f00000000; selp.f32 %f30, %f30, 0f00000000, %p6;
	setp.gt.f32 %p7, %f23, 0f00000000; selp.f32 %f31, %f31, 0f00000000, %p7;
	fma.rn.f32 %f4, %f20, %f28, %f4;
	fma.rn.f32 %f5, %f10, %f28, %f5;
	fma.rn.f32 %f4, %f21, %f29, %f4;
	fma.rn.f32 %f5, %f11, %f29, %f5;
	fma.rn.f32 %f4, %f22, %f30, %f4;
	fma.rn.f32 %f5, %f12, %f30, %f5;
	fma.rn.f32 %f4, %f23, %f31, %f4;
	fma.rn.f32 %f5, %f13, %f31, %f5;
	add.u32 %r9, %r9, 4;
	bra L_c2_acc;

L_c2_finish:
	div.rn.f32 %f6, %f5, %f4;
	shl.b32 %r12, %r5, 8;
	add.u32 %r12, %r12, %r6;
	mul.wide.u32 %rd15, %r12, 4;
	add.u64 %rd16, %rd4, %rd15;
	ld.global.f32 %f7, [%rd16];
	neg.f32 %f8, %f7;
	mul.f32 %f8, %f8, 0f3fb8aa3b;
	ex2.approx.f32 %f8, %f8;
	add.f32 %f8, %f8, 0f3f800000;
	div.rn.f32 %f9, 0f3f800000, %f8;
	mul.f32 %f6, %f6, %f9;
	add.u64 %rd16, %rd5, %rd15;
	st.global.f32 [%rd16], %f6;

L_c2_done:
	ret;
}

// ============================================================================
// 21. bonsai_gqa_q4_tc_f32(q, k_cache_q4, v_cache_q4, part_m, part_l, part_o,
//        n_heads, n_kv_heads, max_seq, pos_ptr, scale, n_splits, batch)
//    grid = (n_kv_heads, n_splits, ceil(6 * batch / 64)),
//    block = (32 * min(4, ceil(6 * batch / 16)), 1, 1)
//    Tensor-core split-K decoding: a KV head's 6 * batch query rows (row r is
//    query head r % 6 of token r / 6), 64 to a block and 16 to a warp, walk
//    16-key tiles staged raw in shared memory (cp.async, double-buffered); K
//    and V fragments are dequantized from the Q4_0 nibbles to f16 in registers,
//    S = Q K^T and O += P V on mma.m16n8k16 with f32 sums. Split s takes the
//    32-key chunks s, s + n_splits, ... by absolute position, so a row's result
//    is the same at every batch size. Four warps to a block, not three: a block
//    of three leaves one of an SM's four issue paths idle. Writes one partial
//    per row and split (m in natural units) for (20).
// ============================================================================
.visible .entry bonsai_gqa_q4_tc_f32(
	.param .u64 p_q, .param .u64 p_kcache, .param .u64 p_vcache,
	.param .u64 p_pm, .param .u64 p_pl, .param .u64 p_po,
	.param .u32 p_nh, .param .u32 p_nkv, .param .u32 p_maxseq,
	.param .u64 p_pos_ptr, .param .f32 p_scale, .param .u32 p_splits, .param .u32 p_batch
)
	.maxntid 128, 1, 1
	.minnctapersm 2
{
	.shared .align 16 .b8 sm_tc[9216];
	.shared .align 16 .b8 sm_k16[8448];
	.shared .align 16 .b8 sm_v16[8448];
	.reg .f32 %fo<128>;
	.reg .f32 %f<24>;
	.reg .pred %p<14>;
	.reg .b32 %r<174>;
	.reg .b64 %rd<12>;
	ld.param.u64 %rd0, [p_q]; ld.param.u64 %rd1, [p_kcache]; ld.param.u64 %rd2, [p_vcache];
	ld.param.u32 %r0, [p_nh]; ld.param.u32 %r2, [p_maxseq]; ld.param.u64 %rd6, [p_pos_ptr];
	ld.param.f32 %f0, [p_scale]; ld.param.u32 %r3, [p_splits]; ld.param.u32 %r4, [p_batch];
	ld.global.u32 %r5, [%rd6];
	mov.u32 %r7, %ctaid.y; mov.u32 %r9, %tid.x;
	setp.le.u32 %p4, %r4, 10; mov.u32 %r19, %ctaid.x; mov.u32 %r20, %ctaid.z;
	selp.u32 %r6, %r19, %r20, %p4; selp.u32 %r8, %r20, %r19, %p4;
	shr.u32 %r10, %r9, 5; and.b32 %r11, %r9, 31; and.b32 %r12, %r11, 3; shr.u32 %r13, %r11, 2;
	add.u32 %r15, %r5, %r4; mul.lo.u32 %r17, %r7, 32; sub.u32 %r16, %r3, 1; mul.lo.u32 %r16, %r16, 32;
	shl.b32 %r21, %r8, 6; mul.lo.u32 %r22, %r4, 6;
	add.u32 %r19, %r21, 63; sub.u32 %r20, %r22, 1; min.u32 %r19, %r19, %r20; div.u32 %r19, %r19, 6;
	add.u32 %r18, %r5, %r19; add.u32 %r18, %r18, 1; min.u32 %r18, %r18, %r15;
	setp.ge.u32 %p9, %r21, %r22; selp.u32 %r18, 0, %r18, %p9;
	add.u32 %r19, %r21, 64; setp.le.u32 %p11, %r19, %r22;
	shl.b32 %r19, %r10, 4; add.u32 %r19, %r19, %r21; setp.lt.u32 %p12, %r19, %r22;
	add.u32 %r23, %r19, %r13; setp.lt.u32 %p0, %r23, %r22;
	div.u32 %r24, %r23, 6; rem.u32 %r25, %r23, 6;
	mul.lo.u32 %r27, %r24, %r0; mad.lo.u32 %r27, %r6, 6, %r27; add.u32 %r27, %r27, %r25;
	add.u32 %r28, %r5, %r24; add.u32 %r28, %r28, 1; selp.u32 %r28, %r28, 0, %p0;
	shl.b32 %r29, %r10, 4; add.u32 %r29, %r29, %r13; add.u32 %r29, %r29, 8; add.u32 %r29, %r29, %r21; setp.lt.u32 %p1, %r29, %r22;
	div.u32 %r30, %r29, 6; rem.u32 %r31, %r29, 6;
	mul.lo.u32 %r33, %r30, %r0; mad.lo.u32 %r33, %r6, 6, %r33; add.u32 %r33, %r33, %r31;
	add.u32 %r34, %r5, %r30; add.u32 %r34, %r34, 1; selp.u32 %r34, %r34, 0, %p1;
	mul.f32 %f1, %f0, 0f3fb8aa3b;
	shl.b32 %r19, %r27, 8; shl.b32 %r20, %r12, 2; add.u32 %r19, %r19, %r20; mul.wide.u32 %rd7, %r19, 4; add.u64 %rd10, %rd7, %rd0;
	shl.b32 %r19, %r33, 8; add.u32 %r19, %r19, %r20; mul.wide.u32 %rd7, %r19, 4; add.u64 %rd11, %rd7, %rd0;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+0];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r35, %f3, %f2; cvt.rn.f16x2.f32 %r37, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+0];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r36, %f3, %f2; cvt.rn.f16x2.f32 %r38, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+64];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r39, %f3, %f2; cvt.rn.f16x2.f32 %r41, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+64];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r40, %f3, %f2; cvt.rn.f16x2.f32 %r42, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+128];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r43, %f3, %f2; cvt.rn.f16x2.f32 %r45, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+128];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r44, %f3, %f2; cvt.rn.f16x2.f32 %r46, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+192];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r47, %f3, %f2; cvt.rn.f16x2.f32 %r49, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+192];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r48, %f3, %f2; cvt.rn.f16x2.f32 %r50, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+256];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r51, %f3, %f2; cvt.rn.f16x2.f32 %r53, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+256];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r52, %f3, %f2; cvt.rn.f16x2.f32 %r54, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+320];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r55, %f3, %f2; cvt.rn.f16x2.f32 %r57, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+320];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r56, %f3, %f2; cvt.rn.f16x2.f32 %r58, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+384];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r59, %f3, %f2; cvt.rn.f16x2.f32 %r61, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+384];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r60, %f3, %f2; cvt.rn.f16x2.f32 %r62, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+448];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r63, %f3, %f2; cvt.rn.f16x2.f32 %r65, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+448];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r64, %f3, %f2; cvt.rn.f16x2.f32 %r66, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+512];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r67, %f3, %f2; cvt.rn.f16x2.f32 %r69, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+512];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r68, %f3, %f2; cvt.rn.f16x2.f32 %r70, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+576];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r71, %f3, %f2; cvt.rn.f16x2.f32 %r73, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+576];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r72, %f3, %f2; cvt.rn.f16x2.f32 %r74, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+640];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r75, %f3, %f2; cvt.rn.f16x2.f32 %r77, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+640];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r76, %f3, %f2; cvt.rn.f16x2.f32 %r78, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+704];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r79, %f3, %f2; cvt.rn.f16x2.f32 %r81, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+704];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r80, %f3, %f2; cvt.rn.f16x2.f32 %r82, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+768];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r83, %f3, %f2; cvt.rn.f16x2.f32 %r85, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+768];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r84, %f3, %f2; cvt.rn.f16x2.f32 %r86, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+832];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r87, %f3, %f2; cvt.rn.f16x2.f32 %r89, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+832];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r88, %f3, %f2; cvt.rn.f16x2.f32 %r90, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+896];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r91, %f3, %f2; cvt.rn.f16x2.f32 %r93, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+896];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r92, %f3, %f2; cvt.rn.f16x2.f32 %r94, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+960];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r95, %f3, %f2; cvt.rn.f16x2.f32 %r97, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+960];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r96, %f3, %f2; cvt.rn.f16x2.f32 %r98, %f5, %f4;
	mov.f32 %fo0, 0f00000000;
	mov.f32 %fo1, 0f00000000;
	mov.f32 %fo2, 0f00000000;
	mov.f32 %fo3, 0f00000000;
	mov.f32 %fo4, 0f00000000;
	mov.f32 %fo5, 0f00000000;
	mov.f32 %fo6, 0f00000000;
	mov.f32 %fo7, 0f00000000;
	mov.f32 %fo8, 0f00000000;
	mov.f32 %fo9, 0f00000000;
	mov.f32 %fo10, 0f00000000;
	mov.f32 %fo11, 0f00000000;
	mov.f32 %fo12, 0f00000000;
	mov.f32 %fo13, 0f00000000;
	mov.f32 %fo14, 0f00000000;
	mov.f32 %fo15, 0f00000000;
	mov.f32 %fo16, 0f00000000;
	mov.f32 %fo17, 0f00000000;
	mov.f32 %fo18, 0f00000000;
	mov.f32 %fo19, 0f00000000;
	mov.f32 %fo20, 0f00000000;
	mov.f32 %fo21, 0f00000000;
	mov.f32 %fo22, 0f00000000;
	mov.f32 %fo23, 0f00000000;
	mov.f32 %fo24, 0f00000000;
	mov.f32 %fo25, 0f00000000;
	mov.f32 %fo26, 0f00000000;
	mov.f32 %fo27, 0f00000000;
	mov.f32 %fo28, 0f00000000;
	mov.f32 %fo29, 0f00000000;
	mov.f32 %fo30, 0f00000000;
	mov.f32 %fo31, 0f00000000;
	mov.f32 %fo32, 0f00000000;
	mov.f32 %fo33, 0f00000000;
	mov.f32 %fo34, 0f00000000;
	mov.f32 %fo35, 0f00000000;
	mov.f32 %fo36, 0f00000000;
	mov.f32 %fo37, 0f00000000;
	mov.f32 %fo38, 0f00000000;
	mov.f32 %fo39, 0f00000000;
	mov.f32 %fo40, 0f00000000;
	mov.f32 %fo41, 0f00000000;
	mov.f32 %fo42, 0f00000000;
	mov.f32 %fo43, 0f00000000;
	mov.f32 %fo44, 0f00000000;
	mov.f32 %fo45, 0f00000000;
	mov.f32 %fo46, 0f00000000;
	mov.f32 %fo47, 0f00000000;
	mov.f32 %fo48, 0f00000000;
	mov.f32 %fo49, 0f00000000;
	mov.f32 %fo50, 0f00000000;
	mov.f32 %fo51, 0f00000000;
	mov.f32 %fo52, 0f00000000;
	mov.f32 %fo53, 0f00000000;
	mov.f32 %fo54, 0f00000000;
	mov.f32 %fo55, 0f00000000;
	mov.f32 %fo56, 0f00000000;
	mov.f32 %fo57, 0f00000000;
	mov.f32 %fo58, 0f00000000;
	mov.f32 %fo59, 0f00000000;
	mov.f32 %fo60, 0f00000000;
	mov.f32 %fo61, 0f00000000;
	mov.f32 %fo62, 0f00000000;
	mov.f32 %fo63, 0f00000000;
	mov.f32 %fo64, 0f00000000;
	mov.f32 %fo65, 0f00000000;
	mov.f32 %fo66, 0f00000000;
	mov.f32 %fo67, 0f00000000;
	mov.f32 %fo68, 0f00000000;
	mov.f32 %fo69, 0f00000000;
	mov.f32 %fo70, 0f00000000;
	mov.f32 %fo71, 0f00000000;
	mov.f32 %fo72, 0f00000000;
	mov.f32 %fo73, 0f00000000;
	mov.f32 %fo74, 0f00000000;
	mov.f32 %fo75, 0f00000000;
	mov.f32 %fo76, 0f00000000;
	mov.f32 %fo77, 0f00000000;
	mov.f32 %fo78, 0f00000000;
	mov.f32 %fo79, 0f00000000;
	mov.f32 %fo80, 0f00000000;
	mov.f32 %fo81, 0f00000000;
	mov.f32 %fo82, 0f00000000;
	mov.f32 %fo83, 0f00000000;
	mov.f32 %fo84, 0f00000000;
	mov.f32 %fo85, 0f00000000;
	mov.f32 %fo86, 0f00000000;
	mov.f32 %fo87, 0f00000000;
	mov.f32 %fo88, 0f00000000;
	mov.f32 %fo89, 0f00000000;
	mov.f32 %fo90, 0f00000000;
	mov.f32 %fo91, 0f00000000;
	mov.f32 %fo92, 0f00000000;
	mov.f32 %fo93, 0f00000000;
	mov.f32 %fo94, 0f00000000;
	mov.f32 %fo95, 0f00000000;
	mov.f32 %fo96, 0f00000000;
	mov.f32 %fo97, 0f00000000;
	mov.f32 %fo98, 0f00000000;
	mov.f32 %fo99, 0f00000000;
	mov.f32 %fo100, 0f00000000;
	mov.f32 %fo101, 0f00000000;
	mov.f32 %fo102, 0f00000000;
	mov.f32 %fo103, 0f00000000;
	mov.f32 %fo104, 0f00000000;
	mov.f32 %fo105, 0f00000000;
	mov.f32 %fo106, 0f00000000;
	mov.f32 %fo107, 0f00000000;
	mov.f32 %fo108, 0f00000000;
	mov.f32 %fo109, 0f00000000;
	mov.f32 %fo110, 0f00000000;
	mov.f32 %fo111, 0f00000000;
	mov.f32 %fo112, 0f00000000;
	mov.f32 %fo113, 0f00000000;
	mov.f32 %fo114, 0f00000000;
	mov.f32 %fo115, 0f00000000;
	mov.f32 %fo116, 0f00000000;
	mov.f32 %fo117, 0f00000000;
	mov.f32 %fo118, 0f00000000;
	mov.f32 %fo119, 0f00000000;
	mov.f32 %fo120, 0f00000000;
	mov.f32 %fo121, 0f00000000;
	mov.f32 %fo122, 0f00000000;
	mov.f32 %fo123, 0f00000000;
	mov.f32 %fo124, 0f00000000;
	mov.f32 %fo125, 0f00000000;
	mov.f32 %fo126, 0f00000000;
	mov.f32 %fo127, 0f00000000;
	mov.f32 %f6, 0fff7fffff; mov.f32 %f7, 0fff7fffff; mov.f32 %f8, 0f00000000; mov.f32 %f9, 0f00000000;
	mov.b32 %r99, 0x000F000F; mov.b32 %r100, 0x64006400; mov.b32 %r101, 0x64086408;
	mov.u32 %r102, sm_tc;
	mul.wide.u32 %rd8, %r6, %r2; mul.lo.u64 %rd8, %rd8, 144; add.u64 %rd9, %rd8, %rd2; add.u64 %rd8, %rd8, %rd1;
	mov.u32 %r140, sm_k16; mov.u32 %r141, sm_v16;
	and.b32 %r19, %r9, 15;
	and.b32 %r20, %r10, 1; shl.b32 %r20, %r20, 2;
	shr.u32 %r165, %r11, 4; shl.b32 %r165, %r165, 1; or.b32 %r20, %r20, %r165;
	shr.u32 %r165, %r10, 1; or.b32 %r20, %r20, %r165;
	setp.ge.u32 %p10, %r10, 2;
	mul.lo.u32 %r142, %r19, 144; mad.lo.u32 %r142, %r20, 18, %r142;
	mul.lo.u32 %r19, %r19, 528; shl.b32 %r20, %r20, 6; add.u32 %r19, %r19, %r20;
	add.u32 %r143, %r140, %r19; add.u32 %r144, %r141, %r19;
	and.b32 %r19, %r11, 7; shr.u32 %r20, %r11, 4; shl.b32 %r20, %r20, 3; add.u32 %r19, %r19, %r20;
	shr.u32 %r20, %r11, 3; and.b32 %r20, %r20, 1; shl.b32 %r20, %r20, 4; mad.lo.u32 %r145, %r19, 528, %r140; add.u32 %r145, %r145, %r20;
	and.b32 %r19, %r11, 15; shr.u32 %r20, %r11, 4; shl.b32 %r20, %r20, 4; mad.lo.u32 %r146, %r19, 528, %r141; add.u32 %r146, %r146, %r20;
	mul.hi.u32 %r19, %r9, 0x38e38e39; shr.u32 %r19, %r19, 1;
	mul.lo.u32 %r20, %r19, 9; sub.u32 %r20, %r9, %r20; shl.b32 %r20, %r20, 4; or.b32 %r166, %r19, %r20;
	add.u32 %r19, %r9, 128; setp.ge.u32 %p4, %r19, 144; selp.u32 %r20, 144, 0, %p4; sub.u32 %r20, %r19, %r20;
	mul.hi.u32 %r19, %r20, 0x38e38e39; shr.u32 %r19, %r19, 1;
	mul.lo.u32 %r108, %r19, 9; sub.u32 %r108, %r20, %r108;
	shl.b32 %r19, %r19, 8; or.b32 %r166, %r166, %r19; shl.b32 %r108, %r108, 12; or.b32 %r166, %r166, %r108;
	selp.u32 %r19, 0x01000000, 0, %p4; or.b32 %r166, %r166, %r19;
	add.u32 %r20, %r9, 112; mul.hi.u32 %r19, %r20, 0x38e38e39; shr.u32 %r19, %r19, 1;
	mul.lo.u32 %r108, %r19, 9; sub.u32 %r108, %r20, %r108;
	shl.b32 %r19, %r19, 16; or.b32 %r166, %r166, %r19; shl.b32 %r108, %r108, 20; or.b32 %r166, %r166, %r108;
	setp.lt.u32 %p4, %r9, 32; selp.u32 %r19, 0x02000000, 0, %p4; or.b32 %r166, %r166, %r19;
	sub.u32 %r106, %r18, 1; mov.u32 %r103, %r17; mov.u32 %r104, %r102;
	setp.ge.u32 %p2, %r103, %r18; @%p2 bra LF32_tc_store;
	shl.b32 %r111, %r9, 4; add.u32 %r111, %r111, %r104;
	and.b32 %r109, %r166, 15; add.u32 %r109, %r109, %r103; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	and.b32 %r108, %r166, 0xF0; mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; add.u64 %rd10, %rd10, %rd8;
	cp.async.cg.shared.global [%r111+0], [%rd10], 16, %r110;
	bfe.u32 %r109, %r166, 8, 4; add.u32 %r109, %r109, %r103; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	bfe.u32 %r108, %r166, 12, 4; shl.b32 %r108, %r108, 4; and.b32 %r107, %r166, 0x01000000; setp.ne.u32 %p4, %r107, 0;
	mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; selp.u64 %rd11, %rd9, %rd8, %p4; add.u64 %rd10, %rd10, %rd11;
	cp.async.cg.shared.global [%r111+2048], [%rd10], 16, %r110;
	and.b32 %r107, %r166, 0x02000000; setp.eq.u32 %p4, %r107, 0; @%p4 bra LF32_pro_e;
	bfe.u32 %r109, %r166, 16, 4; add.u32 %r109, %r109, %r103; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	bfe.u32 %r108, %r166, 20, 4; shl.b32 %r108, %r108, 4; mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; add.u64 %rd10, %rd10, %rd9;
	cp.async.cg.shared.global [%r111+4096], [%rd10], 16, %r110;
LF32_pro_e:
	cp.async.commit_group;
LF32_tc_loop:
	add.u32 %r112, %r103, 16; and.b32 %r19, %r112, 31; setp.eq.u32 %p2, %r19, 0; @%p2 add.u32 %r112, %r112, %r16;
	setp.eq.u32 %p2, %r104, %r102; add.u32 %r105, %r102, 4608; selp.u32 %r105, %r105, %r102, %p2;
	setp.ge.u32 %p2, %r112, %r18; @%p2 bra LF32_tc_nopf;
	shl.b32 %r111, %r9, 4; add.u32 %r111, %r111, %r105;
	and.b32 %r109, %r166, 15; add.u32 %r109, %r109, %r112; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	and.b32 %r108, %r166, 0xF0; mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; add.u64 %rd10, %rd10, %rd8;
	cp.async.cg.shared.global [%r111+0], [%rd10], 16, %r110;
	bfe.u32 %r109, %r166, 8, 4; add.u32 %r109, %r109, %r112; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	bfe.u32 %r108, %r166, 12, 4; shl.b32 %r108, %r108, 4; and.b32 %r107, %r166, 0x01000000; setp.ne.u32 %p4, %r107, 0;
	mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; selp.u64 %rd11, %rd9, %rd8, %p4; add.u64 %rd10, %rd10, %rd11;
	cp.async.cg.shared.global [%r111+2048], [%rd10], 16, %r110;
	and.b32 %r107, %r166, 0x02000000; setp.eq.u32 %p4, %r107, 0; @%p4 bra LF32_pf_e;
	bfe.u32 %r109, %r166, 16, 4; add.u32 %r109, %r109, %r112; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	bfe.u32 %r108, %r166, 20, 4; shl.b32 %r108, %r108, 4; mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; add.u64 %rd10, %rd10, %rd9;
	cp.async.cg.shared.global [%r111+4096], [%rd10], 16, %r110;
LF32_pf_e:
	cp.async.commit_group;
	cp.async.wait_group 1; bra LF32_tc_ready;
LF32_tc_nopf:
	cp.async.wait_group 0;
LF32_tc_ready:
	bar.sync 0;
	add.u32 %r128, %r104, %r142;
	@%p10 bra LF32_odd_k;
	ld.shared.u32 %r123, [%r128+0]; ld.shared.u32 %r167, [%r128+4]; ld.shared.u32 %r168, [%r128+8]; ld.shared.u32 %r169, [%r128+12]; ld.shared.u32 %r170, [%r128+16];
	prmt.b32 %r120, %r123, %r123, 0x1010;
	prmt.b32 %r171, %r123, %r167, 0x5432; prmt.b32 %r167, %r167, %r168, 0x5432; prmt.b32 %r168, %r168, %r169, 0x5432; prmt.b32 %r169, %r169, %r170, 0x5432;
	mov.b32 %r170, %r169; mov.b32 %r169, %r168; mov.b32 %r168, %r167; mov.b32 %r167, %r171; bra LF32_dec_k;
LF32_odd_k:
	ld.shared.u16 %r123, [%r128+0]; prmt.b32 %r120, %r123, %r123, 0x1010;
	ld.shared.u32 %r167, [%r128+2]; ld.shared.u32 %r168, [%r128+6]; ld.shared.u32 %r169, [%r128+10]; ld.shared.u32 %r170, [%r128+14];
LF32_dec_k:
	prmt.b32 %r122, %r167, %r167, 0x3120;
	lop3.b32 %r148, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r148, %r148, %r101; mul.rn.f16x2 %r148, %r148, %r120;
	shr.b32 %r152, %r122, 8; lop3.b32 %r152, %r152, %r99, %r100, 0xEA; sub.rn.f16x2 %r152, %r152, %r101; mul.rn.f16x2 %r152, %r152, %r120;
	shr.b32 %r156, %r122, 4; lop3.b32 %r156, %r156, %r99, %r100, 0xEA; sub.rn.f16x2 %r156, %r156, %r101; mul.rn.f16x2 %r156, %r156, %r120;
	shr.b32 %r160, %r122, 12; lop3.b32 %r160, %r160, %r99, %r100, 0xEA; sub.rn.f16x2 %r160, %r160, %r101; mul.rn.f16x2 %r160, %r160, %r120;
	prmt.b32 %r122, %r168, %r168, 0x3120;
	lop3.b32 %r149, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r149, %r149, %r101; mul.rn.f16x2 %r149, %r149, %r120;
	shr.b32 %r153, %r122, 8; lop3.b32 %r153, %r153, %r99, %r100, 0xEA; sub.rn.f16x2 %r153, %r153, %r101; mul.rn.f16x2 %r153, %r153, %r120;
	shr.b32 %r157, %r122, 4; lop3.b32 %r157, %r157, %r99, %r100, 0xEA; sub.rn.f16x2 %r157, %r157, %r101; mul.rn.f16x2 %r157, %r157, %r120;
	shr.b32 %r161, %r122, 12; lop3.b32 %r161, %r161, %r99, %r100, 0xEA; sub.rn.f16x2 %r161, %r161, %r101; mul.rn.f16x2 %r161, %r161, %r120;
	prmt.b32 %r122, %r169, %r169, 0x3120;
	lop3.b32 %r150, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r150, %r150, %r101; mul.rn.f16x2 %r150, %r150, %r120;
	shr.b32 %r154, %r122, 8; lop3.b32 %r154, %r154, %r99, %r100, 0xEA; sub.rn.f16x2 %r154, %r154, %r101; mul.rn.f16x2 %r154, %r154, %r120;
	shr.b32 %r158, %r122, 4; lop3.b32 %r158, %r158, %r99, %r100, 0xEA; sub.rn.f16x2 %r158, %r158, %r101; mul.rn.f16x2 %r158, %r158, %r120;
	shr.b32 %r162, %r122, 12; lop3.b32 %r162, %r162, %r99, %r100, 0xEA; sub.rn.f16x2 %r162, %r162, %r101; mul.rn.f16x2 %r162, %r162, %r120;
	prmt.b32 %r122, %r170, %r170, 0x3120;
	lop3.b32 %r151, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r151, %r151, %r101; mul.rn.f16x2 %r151, %r151, %r120;
	shr.b32 %r155, %r122, 8; lop3.b32 %r155, %r155, %r99, %r100, 0xEA; sub.rn.f16x2 %r155, %r155, %r101; mul.rn.f16x2 %r155, %r155, %r120;
	shr.b32 %r159, %r122, 4; lop3.b32 %r159, %r159, %r99, %r100, 0xEA; sub.rn.f16x2 %r159, %r159, %r101; mul.rn.f16x2 %r159, %r159, %r120;
	shr.b32 %r163, %r122, 12; lop3.b32 %r163, %r163, %r99, %r100, 0xEA; sub.rn.f16x2 %r163, %r163, %r101; mul.rn.f16x2 %r163, %r163, %r120;
	st.shared.v4.b32 [%r143+0],  {%r148, %r149, %r150, %r151};
	st.shared.v4.b32 [%r143+16], {%r152, %r153, %r154, %r155};
	st.shared.v4.b32 [%r143+32], {%r156, %r157, %r158, %r159};
	st.shared.v4.b32 [%r143+48], {%r160, %r161, %r162, %r163};
	add.u32 %r128, %r104, %r142; add.u32 %r128, %r128, 2304;
	@%p10 bra LF32_odd_v;
	ld.shared.u32 %r123, [%r128+0]; ld.shared.u32 %r167, [%r128+4]; ld.shared.u32 %r168, [%r128+8]; ld.shared.u32 %r169, [%r128+12]; ld.shared.u32 %r170, [%r128+16];
	prmt.b32 %r120, %r123, %r123, 0x1010;
	prmt.b32 %r171, %r123, %r167, 0x5432; prmt.b32 %r167, %r167, %r168, 0x5432; prmt.b32 %r168, %r168, %r169, 0x5432; prmt.b32 %r169, %r169, %r170, 0x5432;
	mov.b32 %r170, %r169; mov.b32 %r169, %r168; mov.b32 %r168, %r167; mov.b32 %r167, %r171; bra LF32_dec_v;
LF32_odd_v:
	ld.shared.u16 %r123, [%r128+0]; prmt.b32 %r120, %r123, %r123, 0x1010;
	ld.shared.u32 %r167, [%r128+2]; ld.shared.u32 %r168, [%r128+6]; ld.shared.u32 %r169, [%r128+10]; ld.shared.u32 %r170, [%r128+14];
LF32_dec_v:
	prmt.b32 %r122, %r167, %r167, 0x3120;
	lop3.b32 %r148, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r148, %r148, %r101; mul.rn.f16x2 %r148, %r148, %r120;
	shr.b32 %r149, %r122, 8; lop3.b32 %r149, %r149, %r99, %r100, 0xEA; sub.rn.f16x2 %r149, %r149, %r101; mul.rn.f16x2 %r149, %r149, %r120;
	shr.b32 %r152, %r122, 4; lop3.b32 %r152, %r152, %r99, %r100, 0xEA; sub.rn.f16x2 %r152, %r152, %r101; mul.rn.f16x2 %r152, %r152, %r120;
	shr.b32 %r153, %r122, 12; lop3.b32 %r153, %r153, %r99, %r100, 0xEA; sub.rn.f16x2 %r153, %r153, %r101; mul.rn.f16x2 %r153, %r153, %r120;
	prmt.b32 %r122, %r168, %r168, 0x3120;
	lop3.b32 %r150, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r150, %r150, %r101; mul.rn.f16x2 %r150, %r150, %r120;
	shr.b32 %r151, %r122, 8; lop3.b32 %r151, %r151, %r99, %r100, 0xEA; sub.rn.f16x2 %r151, %r151, %r101; mul.rn.f16x2 %r151, %r151, %r120;
	shr.b32 %r154, %r122, 4; lop3.b32 %r154, %r154, %r99, %r100, 0xEA; sub.rn.f16x2 %r154, %r154, %r101; mul.rn.f16x2 %r154, %r154, %r120;
	shr.b32 %r155, %r122, 12; lop3.b32 %r155, %r155, %r99, %r100, 0xEA; sub.rn.f16x2 %r155, %r155, %r101; mul.rn.f16x2 %r155, %r155, %r120;
	st.shared.v4.b32 [%r144+0],      {%r148, %r149, %r150, %r151};
	st.shared.v4.b32 [%r144+32], {%r152, %r153, %r154, %r155};
	prmt.b32 %r122, %r169, %r169, 0x3120;
	lop3.b32 %r148, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r148, %r148, %r101; mul.rn.f16x2 %r148, %r148, %r120;
	shr.b32 %r149, %r122, 8; lop3.b32 %r149, %r149, %r99, %r100, 0xEA; sub.rn.f16x2 %r149, %r149, %r101; mul.rn.f16x2 %r149, %r149, %r120;
	shr.b32 %r152, %r122, 4; lop3.b32 %r152, %r152, %r99, %r100, 0xEA; sub.rn.f16x2 %r152, %r152, %r101; mul.rn.f16x2 %r152, %r152, %r120;
	shr.b32 %r153, %r122, 12; lop3.b32 %r153, %r153, %r99, %r100, 0xEA; sub.rn.f16x2 %r153, %r153, %r101; mul.rn.f16x2 %r153, %r153, %r120;
	prmt.b32 %r122, %r170, %r170, 0x3120;
	lop3.b32 %r150, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r150, %r150, %r101; mul.rn.f16x2 %r150, %r150, %r120;
	shr.b32 %r151, %r122, 8; lop3.b32 %r151, %r151, %r99, %r100, 0xEA; sub.rn.f16x2 %r151, %r151, %r101; mul.rn.f16x2 %r151, %r151, %r120;
	shr.b32 %r154, %r122, 4; lop3.b32 %r154, %r154, %r99, %r100, 0xEA; sub.rn.f16x2 %r154, %r154, %r101; mul.rn.f16x2 %r154, %r154, %r120;
	shr.b32 %r155, %r122, 12; lop3.b32 %r155, %r155, %r99, %r100, 0xEA; sub.rn.f16x2 %r155, %r155, %r101; mul.rn.f16x2 %r155, %r155, %r120;
	st.shared.v4.b32 [%r144+16],      {%r148, %r149, %r150, %r151};
	st.shared.v4.b32 [%r144+48], {%r152, %r153, %r154, %r155};
	bar.sync 0;
	@!%p12 bra LF32_fast_skip_mma;
	mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000; mov.f32 %f12, 0f00000000; mov.f32 %f13, 0f00000000;
	mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000; mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000;
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+0];
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+32];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r35, %r36, %r37, %r38}, {%r124, %r125}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r35, %r36, %r37, %r38}, {%r126, %r127}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+64];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r39, %r40, %r41, %r42}, {%r134, %r135}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r39, %r40, %r41, %r42}, {%r136, %r137}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+96];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r43, %r44, %r45, %r46}, {%r124, %r125}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r43, %r44, %r45, %r46}, {%r126, %r127}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+128];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r47, %r48, %r49, %r50}, {%r134, %r135}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r47, %r48, %r49, %r50}, {%r136, %r137}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+160];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r51, %r52, %r53, %r54}, {%r124, %r125}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r51, %r52, %r53, %r54}, {%r126, %r127}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+192];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r55, %r56, %r57, %r58}, {%r134, %r135}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r55, %r56, %r57, %r58}, {%r136, %r137}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+224];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r59, %r60, %r61, %r62}, {%r124, %r125}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r59, %r60, %r61, %r62}, {%r126, %r127}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+256];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r63, %r64, %r65, %r66}, {%r134, %r135}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r63, %r64, %r65, %r66}, {%r136, %r137}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+288];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r67, %r68, %r69, %r70}, {%r124, %r125}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r67, %r68, %r69, %r70}, {%r126, %r127}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+320];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r71, %r72, %r73, %r74}, {%r134, %r135}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r71, %r72, %r73, %r74}, {%r136, %r137}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+352];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r75, %r76, %r77, %r78}, {%r124, %r125}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r75, %r76, %r77, %r78}, {%r126, %r127}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+384];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r79, %r80, %r81, %r82}, {%r134, %r135}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r79, %r80, %r81, %r82}, {%r136, %r137}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+416];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r83, %r84, %r85, %r86}, {%r124, %r125}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r83, %r84, %r85, %r86}, {%r126, %r127}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+448];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r87, %r88, %r89, %r90}, {%r134, %r135}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r87, %r88, %r89, %r90}, {%r136, %r137}, {%f14, %f15, %f16, %f17};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+480];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r91, %r92, %r93, %r94}, {%r124, %r125}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r91, %r92, %r93, %r94}, {%r126, %r127}, {%f14, %f15, %f16, %f17};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f10, %f11, %f12, %f13}, {%r95, %r96, %r97, %r98}, {%r134, %r135}, {%f10, %f11, %f12, %f13};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f14, %f15, %f16, %f17}, {%r95, %r96, %r97, %r98}, {%r136, %r137}, {%f14, %f15, %f16, %f17};
	add.u32 %r129, %r103, 16; setp.le.u32 %p7, %r129, %r5; and.pred %p7, %p7, %p11;
	@%p7 bra LF32_cskip_done;
	shl.b32 %r129, %r12, 1; add.u32 %r129, %r129, %r103;
	setp.lt.u32 %p7, %r129, %r28; selp.f32 %f10, %f10, 0fff800000, %p7;
	add.u32 %r108, %r129, 1; setp.lt.u32 %p7, %r108, %r28; selp.f32 %f11, %f11, 0fff800000, %p7;
	setp.lt.u32 %p7, %r129, %r34; selp.f32 %f12, %f12, 0fff800000, %p7;
	add.u32 %r108, %r129, 1; setp.lt.u32 %p7, %r108, %r34; selp.f32 %f13, %f13, 0fff800000, %p7;
	add.u32 %r108, %r129, 8; setp.lt.u32 %p7, %r108, %r28; selp.f32 %f14, %f14, 0fff800000, %p7;
	add.u32 %r108, %r129, 9; setp.lt.u32 %p7, %r108, %r28; selp.f32 %f15, %f15, 0fff800000, %p7;
	add.u32 %r108, %r129, 8; setp.lt.u32 %p7, %r108, %r34; selp.f32 %f16, %f16, 0fff800000, %p7;
	add.u32 %r108, %r129, 9; setp.lt.u32 %p7, %r108, %r34; selp.f32 %f17, %f17, 0fff800000, %p7;
LF32_cskip_done:
	max.f32 %f18, %f10, %f11; max.f32 %f18, %f18, %f14; max.f32 %f18, %f18, %f15;
	shfl.sync.bfly.b32 %f19, %f18, 1, 31, 0xffffffff; max.f32 %f18, %f18, %f19;
	shfl.sync.bfly.b32 %f19, %f18, 2, 31, 0xffffffff; max.f32 %f18, %f18, %f19;
	max.f32 %f20, %f6, %f18;
	sub.f32 %f21, %f6, %f20; ex2.approx.ftz.f32 %f21, %f21; mov.f32 %f6, %f20;
	sub.f32 %f10, %f10, %f20; ex2.approx.ftz.f32 %f10, %f10;
	sub.f32 %f11, %f11, %f20; ex2.approx.ftz.f32 %f11, %f11;
	sub.f32 %f14, %f14, %f20; ex2.approx.ftz.f32 %f14, %f14;
	sub.f32 %f15, %f15, %f20; ex2.approx.ftz.f32 %f15, %f15;
	mul.f32 %f8, %f8, %f21; add.f32 %f8, %f8, %f10; add.f32 %f8, %f8, %f11; add.f32 %f8, %f8, %f14; add.f32 %f8, %f8, %f15;
	max.f32 %f18, %f12, %f13; max.f32 %f18, %f18, %f16; max.f32 %f18, %f18, %f17;
	shfl.sync.bfly.b32 %f19, %f18, 1, 31, 0xffffffff; max.f32 %f18, %f18, %f19;
	shfl.sync.bfly.b32 %f19, %f18, 2, 31, 0xffffffff; max.f32 %f18, %f18, %f19;
	max.f32 %f20, %f7, %f18;
	sub.f32 %f22, %f7, %f20; ex2.approx.ftz.f32 %f22, %f22; mov.f32 %f7, %f20;
	sub.f32 %f12, %f12, %f20; ex2.approx.ftz.f32 %f12, %f12;
	sub.f32 %f13, %f13, %f20; ex2.approx.ftz.f32 %f13, %f13;
	sub.f32 %f16, %f16, %f20; ex2.approx.ftz.f32 %f16, %f16;
	sub.f32 %f17, %f17, %f20; ex2.approx.ftz.f32 %f17, %f17;
	mul.f32 %f9, %f9, %f22; add.f32 %f9, %f9, %f12; add.f32 %f9, %f9, %f13; add.f32 %f9, %f9, %f16; add.f32 %f9, %f9, %f17;
	cvt.rn.f16x2.f32 %r130, %f11, %f10; cvt.rn.f16x2.f32 %r131, %f13, %f12;
	cvt.rn.f16x2.f32 %r132, %f15, %f14; cvt.rn.f16x2.f32 %r133, %f17, %f16;
	setp.eq.f32 %p7, %f21, 0f3f800000; setp.eq.f32 %p8, %f22, 0f3f800000; and.pred %p7, %p7, %p8;
	vote.sync.all.pred %p7, %p7, 0xffffffff; @%p7 bra LF32_skip_resc;
	mul.f32 %fo0, %fo0, %f21; mul.f32 %fo1, %fo1, %f21; mul.f32 %fo2, %fo2, %f22; mul.f32 %fo3, %fo3, %f22;
	mul.f32 %fo4, %fo4, %f21; mul.f32 %fo5, %fo5, %f21; mul.f32 %fo6, %fo6, %f22; mul.f32 %fo7, %fo7, %f22;
	mul.f32 %fo8, %fo8, %f21; mul.f32 %fo9, %fo9, %f21; mul.f32 %fo10, %fo10, %f22; mul.f32 %fo11, %fo11, %f22;
	mul.f32 %fo12, %fo12, %f21; mul.f32 %fo13, %fo13, %f21; mul.f32 %fo14, %fo14, %f22; mul.f32 %fo15, %fo15, %f22;
	mul.f32 %fo16, %fo16, %f21; mul.f32 %fo17, %fo17, %f21; mul.f32 %fo18, %fo18, %f22; mul.f32 %fo19, %fo19, %f22;
	mul.f32 %fo20, %fo20, %f21; mul.f32 %fo21, %fo21, %f21; mul.f32 %fo22, %fo22, %f22; mul.f32 %fo23, %fo23, %f22;
	mul.f32 %fo24, %fo24, %f21; mul.f32 %fo25, %fo25, %f21; mul.f32 %fo26, %fo26, %f22; mul.f32 %fo27, %fo27, %f22;
	mul.f32 %fo28, %fo28, %f21; mul.f32 %fo29, %fo29, %f21; mul.f32 %fo30, %fo30, %f22; mul.f32 %fo31, %fo31, %f22;
	mul.f32 %fo32, %fo32, %f21; mul.f32 %fo33, %fo33, %f21; mul.f32 %fo34, %fo34, %f22; mul.f32 %fo35, %fo35, %f22;
	mul.f32 %fo36, %fo36, %f21; mul.f32 %fo37, %fo37, %f21; mul.f32 %fo38, %fo38, %f22; mul.f32 %fo39, %fo39, %f22;
	mul.f32 %fo40, %fo40, %f21; mul.f32 %fo41, %fo41, %f21; mul.f32 %fo42, %fo42, %f22; mul.f32 %fo43, %fo43, %f22;
	mul.f32 %fo44, %fo44, %f21; mul.f32 %fo45, %fo45, %f21; mul.f32 %fo46, %fo46, %f22; mul.f32 %fo47, %fo47, %f22;
	mul.f32 %fo48, %fo48, %f21; mul.f32 %fo49, %fo49, %f21; mul.f32 %fo50, %fo50, %f22; mul.f32 %fo51, %fo51, %f22;
	mul.f32 %fo52, %fo52, %f21; mul.f32 %fo53, %fo53, %f21; mul.f32 %fo54, %fo54, %f22; mul.f32 %fo55, %fo55, %f22;
	mul.f32 %fo56, %fo56, %f21; mul.f32 %fo57, %fo57, %f21; mul.f32 %fo58, %fo58, %f22; mul.f32 %fo59, %fo59, %f22;
	mul.f32 %fo60, %fo60, %f21; mul.f32 %fo61, %fo61, %f21; mul.f32 %fo62, %fo62, %f22; mul.f32 %fo63, %fo63, %f22;
	mul.f32 %fo64, %fo64, %f21; mul.f32 %fo65, %fo65, %f21; mul.f32 %fo66, %fo66, %f22; mul.f32 %fo67, %fo67, %f22;
	mul.f32 %fo68, %fo68, %f21; mul.f32 %fo69, %fo69, %f21; mul.f32 %fo70, %fo70, %f22; mul.f32 %fo71, %fo71, %f22;
	mul.f32 %fo72, %fo72, %f21; mul.f32 %fo73, %fo73, %f21; mul.f32 %fo74, %fo74, %f22; mul.f32 %fo75, %fo75, %f22;
	mul.f32 %fo76, %fo76, %f21; mul.f32 %fo77, %fo77, %f21; mul.f32 %fo78, %fo78, %f22; mul.f32 %fo79, %fo79, %f22;
	mul.f32 %fo80, %fo80, %f21; mul.f32 %fo81, %fo81, %f21; mul.f32 %fo82, %fo82, %f22; mul.f32 %fo83, %fo83, %f22;
	mul.f32 %fo84, %fo84, %f21; mul.f32 %fo85, %fo85, %f21; mul.f32 %fo86, %fo86, %f22; mul.f32 %fo87, %fo87, %f22;
	mul.f32 %fo88, %fo88, %f21; mul.f32 %fo89, %fo89, %f21; mul.f32 %fo90, %fo90, %f22; mul.f32 %fo91, %fo91, %f22;
	mul.f32 %fo92, %fo92, %f21; mul.f32 %fo93, %fo93, %f21; mul.f32 %fo94, %fo94, %f22; mul.f32 %fo95, %fo95, %f22;
	mul.f32 %fo96, %fo96, %f21; mul.f32 %fo97, %fo97, %f21; mul.f32 %fo98, %fo98, %f22; mul.f32 %fo99, %fo99, %f22;
	mul.f32 %fo100, %fo100, %f21; mul.f32 %fo101, %fo101, %f21; mul.f32 %fo102, %fo102, %f22; mul.f32 %fo103, %fo103, %f22;
	mul.f32 %fo104, %fo104, %f21; mul.f32 %fo105, %fo105, %f21; mul.f32 %fo106, %fo106, %f22; mul.f32 %fo107, %fo107, %f22;
	mul.f32 %fo108, %fo108, %f21; mul.f32 %fo109, %fo109, %f21; mul.f32 %fo110, %fo110, %f22; mul.f32 %fo111, %fo111, %f22;
	mul.f32 %fo112, %fo112, %f21; mul.f32 %fo113, %fo113, %f21; mul.f32 %fo114, %fo114, %f22; mul.f32 %fo115, %fo115, %f22;
	mul.f32 %fo116, %fo116, %f21; mul.f32 %fo117, %fo117, %f21; mul.f32 %fo118, %fo118, %f22; mul.f32 %fo119, %fo119, %f22;
	mul.f32 %fo120, %fo120, %f21; mul.f32 %fo121, %fo121, %f21; mul.f32 %fo122, %fo122, %f22; mul.f32 %fo123, %fo123, %f22;
	mul.f32 %fo124, %fo124, %f21; mul.f32 %fo125, %fo125, %f21; mul.f32 %fo126, %fo126, %f22; mul.f32 %fo127, %fo127, %f22;
LF32_skip_resc:
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+0];
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+32];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo0, %fo1, %fo2, %fo3}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%fo0, %fo1, %fo2, %fo3};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo4, %fo5, %fo6, %fo7}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%fo4, %fo5, %fo6, %fo7};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+64];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo8, %fo9, %fo10, %fo11}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%fo8, %fo9, %fo10, %fo11};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo12, %fo13, %fo14, %fo15}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%fo12, %fo13, %fo14, %fo15};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+96];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo16, %fo17, %fo18, %fo19}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%fo16, %fo17, %fo18, %fo19};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo20, %fo21, %fo22, %fo23}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%fo20, %fo21, %fo22, %fo23};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+128];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo24, %fo25, %fo26, %fo27}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%fo24, %fo25, %fo26, %fo27};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo28, %fo29, %fo30, %fo31}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%fo28, %fo29, %fo30, %fo31};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+160];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo32, %fo33, %fo34, %fo35}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%fo32, %fo33, %fo34, %fo35};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo36, %fo37, %fo38, %fo39}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%fo36, %fo37, %fo38, %fo39};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+192];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo40, %fo41, %fo42, %fo43}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%fo40, %fo41, %fo42, %fo43};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo44, %fo45, %fo46, %fo47}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%fo44, %fo45, %fo46, %fo47};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+224];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo48, %fo49, %fo50, %fo51}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%fo48, %fo49, %fo50, %fo51};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo52, %fo53, %fo54, %fo55}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%fo52, %fo53, %fo54, %fo55};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+256];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo56, %fo57, %fo58, %fo59}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%fo56, %fo57, %fo58, %fo59};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo60, %fo61, %fo62, %fo63}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%fo60, %fo61, %fo62, %fo63};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+288];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo64, %fo65, %fo66, %fo67}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%fo64, %fo65, %fo66, %fo67};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo68, %fo69, %fo70, %fo71}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%fo68, %fo69, %fo70, %fo71};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+320];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo72, %fo73, %fo74, %fo75}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%fo72, %fo73, %fo74, %fo75};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo76, %fo77, %fo78, %fo79}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%fo76, %fo77, %fo78, %fo79};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+352];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo80, %fo81, %fo82, %fo83}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%fo80, %fo81, %fo82, %fo83};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo84, %fo85, %fo86, %fo87}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%fo84, %fo85, %fo86, %fo87};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+384];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo88, %fo89, %fo90, %fo91}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%fo88, %fo89, %fo90, %fo91};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo92, %fo93, %fo94, %fo95}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%fo92, %fo93, %fo94, %fo95};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+416];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo96, %fo97, %fo98, %fo99}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%fo96, %fo97, %fo98, %fo99};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo100, %fo101, %fo102, %fo103}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%fo100, %fo101, %fo102, %fo103};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+448];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo104, %fo105, %fo106, %fo107}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%fo104, %fo105, %fo106, %fo107};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo108, %fo109, %fo110, %fo111}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%fo108, %fo109, %fo110, %fo111};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+480];
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo112, %fo113, %fo114, %fo115}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%fo112, %fo113, %fo114, %fo115};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo116, %fo117, %fo118, %fo119}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%fo116, %fo117, %fo118, %fo119};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo120, %fo121, %fo122, %fo123}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%fo120, %fo121, %fo122, %fo123};
	mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo124, %fo125, %fo126, %fo127}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%fo124, %fo125, %fo126, %fo127};
LF32_fast_skip_mma:
	bar.sync 0;
	mov.u32 %r103, %r112; mov.u32 %r104, %r105; setp.lt.u32 %p2, %r103, %r18; @%p2 bra LF32_tc_loop;
LF32_tc_store:
	@!%p12 bra LF32_tc_skip_2;
	ld.param.u64 %rd3, [p_pm]; ld.param.u64 %rd4, [p_pl]; ld.param.u64 %rd5, [p_po];
	shfl.sync.bfly.b32 %f19, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f19;
	shfl.sync.bfly.b32 %f19, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f19;
	shfl.sync.bfly.b32 %f19, %f9, 1, 31, 0xffffffff; add.f32 %f9, %f9, %f19;
	shfl.sync.bfly.b32 %f19, %f9, 2, 31, 0xffffffff; add.f32 %f9, %f9, %f19;
	setp.eq.u32 %p8, %r12, 0;
	@!%p0 bra LF32_tc_skip_0;
	mad.lo.u32 %r164, %r27, %r3, %r7; mul.wide.u32 %rd7, %r164, 4;
	mul.f32 %f23, %f6, 0f3f317218; add.u64 %rd10, %rd3, %rd7; @%p8 st.global.f32 [%rd10], %f23;
	add.u64 %rd10, %rd4, %rd7; @%p8 st.global.f32 [%rd10], %f8;
	shl.b32 %r19, %r164, 8; shl.b32 %r20, %r12, 1; add.u32 %r19, %r19, %r20; mul.wide.u32 %rd7, %r19, 4; add.u64 %rd7, %rd7, %rd5;
	st.global.v2.f32 [%rd7+0], {%fo0, %fo1};
	st.global.v2.f32 [%rd7+32], {%fo4, %fo5};
	st.global.v2.f32 [%rd7+64], {%fo8, %fo9};
	st.global.v2.f32 [%rd7+96], {%fo12, %fo13};
	st.global.v2.f32 [%rd7+128], {%fo16, %fo17};
	st.global.v2.f32 [%rd7+160], {%fo20, %fo21};
	st.global.v2.f32 [%rd7+192], {%fo24, %fo25};
	st.global.v2.f32 [%rd7+224], {%fo28, %fo29};
	st.global.v2.f32 [%rd7+256], {%fo32, %fo33};
	st.global.v2.f32 [%rd7+288], {%fo36, %fo37};
	st.global.v2.f32 [%rd7+320], {%fo40, %fo41};
	st.global.v2.f32 [%rd7+352], {%fo44, %fo45};
	st.global.v2.f32 [%rd7+384], {%fo48, %fo49};
	st.global.v2.f32 [%rd7+416], {%fo52, %fo53};
	st.global.v2.f32 [%rd7+448], {%fo56, %fo57};
	st.global.v2.f32 [%rd7+480], {%fo60, %fo61};
	st.global.v2.f32 [%rd7+512], {%fo64, %fo65};
	st.global.v2.f32 [%rd7+544], {%fo68, %fo69};
	st.global.v2.f32 [%rd7+576], {%fo72, %fo73};
	st.global.v2.f32 [%rd7+608], {%fo76, %fo77};
	st.global.v2.f32 [%rd7+640], {%fo80, %fo81};
	st.global.v2.f32 [%rd7+672], {%fo84, %fo85};
	st.global.v2.f32 [%rd7+704], {%fo88, %fo89};
	st.global.v2.f32 [%rd7+736], {%fo92, %fo93};
	st.global.v2.f32 [%rd7+768], {%fo96, %fo97};
	st.global.v2.f32 [%rd7+800], {%fo100, %fo101};
	st.global.v2.f32 [%rd7+832], {%fo104, %fo105};
	st.global.v2.f32 [%rd7+864], {%fo108, %fo109};
	st.global.v2.f32 [%rd7+896], {%fo112, %fo113};
	st.global.v2.f32 [%rd7+928], {%fo116, %fo117};
	st.global.v2.f32 [%rd7+960], {%fo120, %fo121};
	st.global.v2.f32 [%rd7+992], {%fo124, %fo125};
LF32_tc_skip_0:
	@!%p1 bra LF32_tc_skip_2;
	mad.lo.u32 %r164, %r33, %r3, %r7; mul.wide.u32 %rd7, %r164, 4;
	mul.f32 %f23, %f7, 0f3f317218; add.u64 %rd10, %rd3, %rd7; @%p8 st.global.f32 [%rd10], %f23;
	add.u64 %rd10, %rd4, %rd7; @%p8 st.global.f32 [%rd10], %f9;
	shl.b32 %r19, %r164, 8; shl.b32 %r20, %r12, 1; add.u32 %r19, %r19, %r20; mul.wide.u32 %rd7, %r19, 4; add.u64 %rd7, %rd7, %rd5;
	st.global.v2.f32 [%rd7+0], {%fo2, %fo3};
	st.global.v2.f32 [%rd7+32], {%fo6, %fo7};
	st.global.v2.f32 [%rd7+64], {%fo10, %fo11};
	st.global.v2.f32 [%rd7+96], {%fo14, %fo15};
	st.global.v2.f32 [%rd7+128], {%fo18, %fo19};
	st.global.v2.f32 [%rd7+160], {%fo22, %fo23};
	st.global.v2.f32 [%rd7+192], {%fo26, %fo27};
	st.global.v2.f32 [%rd7+224], {%fo30, %fo31};
	st.global.v2.f32 [%rd7+256], {%fo34, %fo35};
	st.global.v2.f32 [%rd7+288], {%fo38, %fo39};
	st.global.v2.f32 [%rd7+320], {%fo42, %fo43};
	st.global.v2.f32 [%rd7+352], {%fo46, %fo47};
	st.global.v2.f32 [%rd7+384], {%fo50, %fo51};
	st.global.v2.f32 [%rd7+416], {%fo54, %fo55};
	st.global.v2.f32 [%rd7+448], {%fo58, %fo59};
	st.global.v2.f32 [%rd7+480], {%fo62, %fo63};
	st.global.v2.f32 [%rd7+512], {%fo66, %fo67};
	st.global.v2.f32 [%rd7+544], {%fo70, %fo71};
	st.global.v2.f32 [%rd7+576], {%fo74, %fo75};
	st.global.v2.f32 [%rd7+608], {%fo78, %fo79};
	st.global.v2.f32 [%rd7+640], {%fo82, %fo83};
	st.global.v2.f32 [%rd7+672], {%fo86, %fo87};
	st.global.v2.f32 [%rd7+704], {%fo90, %fo91};
	st.global.v2.f32 [%rd7+736], {%fo94, %fo95};
	st.global.v2.f32 [%rd7+768], {%fo98, %fo99};
	st.global.v2.f32 [%rd7+800], {%fo102, %fo103};
	st.global.v2.f32 [%rd7+832], {%fo106, %fo107};
	st.global.v2.f32 [%rd7+864], {%fo110, %fo111};
	st.global.v2.f32 [%rd7+896], {%fo114, %fo115};
	st.global.v2.f32 [%rd7+928], {%fo118, %fo119};
	st.global.v2.f32 [%rd7+960], {%fo122, %fo123};
	st.global.v2.f32 [%rd7+992], {%fo126, %fo127};
LF32_tc_skip_2:
	ret;
}

// ============================================================================
// 22. bonsai_map_tok_u32(tok, table)
//     tok[0] = table[tok[0]]: turns the argmax over a shortlist of output rows
//     into the token id that row belongs to, on the device, so a chain of MTP
//     drafts needs no host step. The caller bounds tok[0] by the table's length
//     (it is an argmax over exactly that many rows).
//     grid = (1, 1, 1), block = (1, 1, 1).
// ============================================================================
.visible .entry bonsai_map_tok_u32(
	.param .u64 p_tok,
	.param .u64 p_table
)
{
	.reg .u32 %r<3>;
	.reg .u64 %rd<4>;

	ld.param.u64 %rd1, [p_tok];
	ld.param.u64 %rd2, [p_table];
	ld.global.u32 %r1, [%rd1];       // slot = tok[0]
	mul.wide.u32 %rd3, %r1, 4;
	add.u64 %rd3, %rd2, %rd3;
	ld.global.u32 %r2, [%rd3];       // table[slot]
	st.global.u32 [%rd1], %r2;
	ret;
}

// ============================================================================
// 23. bonsai_take_max_f32(logits, ids, vals, taken, vocab, stride, slot)
//     For row r = ctaid.x, with id = ids[r] (the argmax a launch before this
//     one left there): vals[r*stride + slot] = logits[r*vocab + id],
//     taken[r*stride + slot] = id, then logits[r*vocab + id] = -inf, so the
//     next argmax finds the row's next largest. Run `k` times between argmax
//     launches it lists each row's `k` largest logits, largest first, for
//     sampling on the host. The caller bounds ids[r] by `vocab` (it is an
//     argmax over that many logits).
//     grid = (batch, 1, 1), block = (1, 1, 1).
// ============================================================================
.visible .entry bonsai_take_max_f32(
	.param .u64 p_logits,
	.param .u64 p_ids,
	.param .u64 p_vals,
	.param .u64 p_taken,
	.param .u32 p_vocab,
	.param .u32 p_stride,
	.param .u32 p_slot
)
{
	.reg .u32 %r<7>;
	.reg .u64 %rd<10>;
	.reg .f32 %f<3>;

	ld.param.u64 %rd1, [p_logits];
	ld.param.u64 %rd2, [p_ids];
	ld.param.u64 %rd3, [p_vals];
	ld.param.u64 %rd4, [p_taken];
	ld.param.u32 %r1, [p_vocab];
	ld.param.u32 %r2, [p_stride];
	ld.param.u32 %r3, [p_slot];
	mov.u32 %r4, %ctaid.x;           // row
	mul.wide.u32 %rd5, %r4, 4;
	add.u64 %rd5, %rd2, %rd5;
	ld.global.u32 %r5, [%rd5];       // id = ids[row]
	mul.wide.u32 %rd6, %r4, %r1;     // row * vocab
	cvt.u64.u32 %rd7, %r5;
	add.u64 %rd6, %rd6, %rd7;
	shl.b64 %rd6, %rd6, 2;
	add.u64 %rd6, %rd1, %rd6;        // &logits[row*vocab + id]
	ld.global.f32 %f1, [%rd6];
	mad.lo.u32 %r6, %r4, %r2, %r3;   // row*stride + slot
	mul.wide.u32 %rd8, %r6, 4;
	add.u64 %rd9, %rd3, %rd8;
	st.global.f32 [%rd9], %f1;
	add.u64 %rd9, %rd4, %rd8;
	st.global.u32 [%rd9], %r5;
	mov.f32 %f2, 0fFF800000;         // -inf
	st.global.f32 [%rd6], %f2;
	ret;
}

// ============================================================================
// 24. bonsai_gdn_alpha_beta_decay_1x1_f32(w_alpha, w_beta, x, ssm_a,
//         dt_bias, decay_out, beta_out, nv, k, batch)
//     Kernel 14 with one value head and one token to a CTA: the same sums in the
//     same order, so the same bits. The launcher picks the shape by the batch.
//     grid = (nv, batch, 1), block = (256, 1, 1);
//     requires k % 4 == 0.
// ============================================================================
.visible .entry bonsai_gdn_alpha_beta_decay_1x1_f32(
	.param .u64 p_wa,
	.param .u64 p_wb,
	.param .u64 p_x,
	.param .u64 p_ssma,
	.param .u64 p_dtb,
	.param .u64 p_dec,
	.param .u64 p_bet,
	.param .u32 p_nv,
	.param .u32 p_k,
	.param .u32 p_batch
)
{
	.shared .align 4 .f32 sm_a[8];
	.shared .align 4 .f32 sm_b[8];
	.reg .pred %p<3>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<21>;
	.reg .f32 %f<42>;

	ld.param.u64 %rd1, [p_wa];
	ld.param.u64 %rd2, [p_wb];
	ld.param.u64 %rd3, [p_x];
	ld.param.u64 %rd4, [p_ssma];
	ld.param.u64 %rd5, [p_dtb];
	ld.param.u64 %rd6, [p_dec];
	ld.param.u64 %rd7, [p_bet];
	ld.param.u32 %r1, [p_nv];
	ld.param.u32 %r2, [p_k];
	ld.param.u32 %r3, [p_batch];

	mov.u32 %r4, %ctaid.x;
	shl.b32 %r4, %r4, 0;  // the CTA's first head
	mov.u32 %r5, %ctaid.y;
	shl.b32 %r5, %r5, 0;  // and first token
	mov.u32 %r6, %tid.x;   // 0..255
	setp.ge.u32 %p1, %r4, %r1;
	@%p1 bra L_abd1x1_done;
	setp.ge.u32 %p1, %r5, %r3;
	@%p1 bra L_abd1x1_done;

	// Row bases (bytes); a head or token past the end takes the last one's row
	sub.u32 %r12, %r1, 1;
	sub.u32 %r13, %r3, 1;
	add.u32 %r14, %r4, 0; min.u32 %r14, %r14, %r12;
	mul.wide.u32 %rd8, %r14, %r2; shl.b64 %rd8, %rd8, 2;
	add.u64 %rd18, %rd1, %rd8; add.u64 %rd19, %rd2, %rd8;
	add.u32 %r14, %r5, 0; min.u32 %r14, %r14, %r13;
	mul.wide.u32 %rd11, %r14, %r2; shl.b64 %rd11, %rd11, 2;
	add.u64 %rd20, %rd3, %rd11;

	shr.u32 %r7, %r2, 2; // k4 = k / 4
	mov.f32 %f32, 0f00000000; mov.f32 %f33, 0f00000000;
	mov.u32 %r8, %r6;
L_abd1x1_loop:
	setp.ge.u32 %p2, %r8, %r7;
	@%p2 bra L_abd1x1_red;
	mul.wide.u32 %rd13, %r8, 16;
	add.u64 %rd14, %rd18, %rd13; ld.global.nc.v4.f32 {%f34, %f35, %f36, %f37}, [%rd14];
	add.u64 %rd14, %rd19, %rd13; ld.global.nc.v4.f32 {%f38, %f39, %f40, %f41}, [%rd14];
	add.u64 %rd14, %rd20, %rd13; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd14];
	fma.rn.f32 %f32, %f2, %f34, %f32;
	fma.rn.f32 %f32, %f3, %f35, %f32;
	fma.rn.f32 %f32, %f4, %f36, %f32;
	fma.rn.f32 %f32, %f5, %f37, %f32;
	fma.rn.f32 %f33, %f2, %f38, %f33;
	fma.rn.f32 %f33, %f3, %f39, %f33;
	fma.rn.f32 %f33, %f4, %f40, %f33;
	fma.rn.f32 %f33, %f5, %f41, %f33;
	add.u32 %r8, %r8, 256;
	bra L_abd1x1_loop;

L_abd1x1_red:
	shfl.sync.bfly.b32 %f2, %f32, 16, 31, 0xffffffff; add.f32 %f32, %f32, %f2; shfl.sync.bfly.b32 %f2, %f32, 8, 31, 0xffffffff; add.f32 %f32, %f32, %f2; shfl.sync.bfly.b32 %f2, %f32, 4, 31, 0xffffffff; add.f32 %f32, %f32, %f2; shfl.sync.bfly.b32 %f2, %f32, 2, 31, 0xffffffff; add.f32 %f32, %f32, %f2; shfl.sync.bfly.b32 %f2, %f32, 1, 31, 0xffffffff; add.f32 %f32, %f32, %f2;
	shfl.sync.bfly.b32 %f2, %f33, 16, 31, 0xffffffff; add.f32 %f33, %f33, %f2; shfl.sync.bfly.b32 %f2, %f33, 8, 31, 0xffffffff; add.f32 %f33, %f33, %f2; shfl.sync.bfly.b32 %f2, %f33, 4, 31, 0xffffffff; add.f32 %f33, %f33, %f2; shfl.sync.bfly.b32 %f2, %f33, 2, 31, 0xffffffff; add.f32 %f33, %f33, %f2; shfl.sync.bfly.b32 %f2, %f33, 1, 31, 0xffffffff; add.f32 %f33, %f33, %f2;

	and.b32 %r9, %r6, 31;
	shr.u32 %r10, %r6, 5;
	setp.eq.u32 %p2, %r9, 0;
	@!%p2 bra L_abd1x1_sync;
	mov.u64 %rd15, sm_a;
	mul.wide.u32 %rd16, %r10, 4;
	add.u64 %rd15, %rd15, %rd16;
	st.shared.f32 [%rd15+0], %f32;
	mov.u64 %rd15, sm_b;
	add.u64 %rd15, %rd15, %rd16;
	st.shared.f32 [%rd15+0], %f33;
L_abd1x1_sync:
	bar.sync 0;

	// thread n < 1 finishes head n / 1, token n % 1 of the CTA
	setp.ge.u32 %p2, %r6, 1;
	@%p2 bra L_abd1x1_done;
	shr.u32 %r14, %r6, 0;
	add.u32 %r4, %r4, %r14;  // hv
	and.b32 %r14, %r6, 0;
	add.u32 %r5, %r5, %r14;  // b
	setp.ge.u32 %p2, %r4, %r1;
	@%p2 bra L_abd1x1_done;
	setp.ge.u32 %p2, %r5, %r3;
	@%p2 bra L_abd1x1_done;

	mov.u64 %rd15, sm_a;
	mul.wide.u32 %rd16, %r6, 4;
	add.u64 %rd15, %rd15, %rd16;
	ld.shared.f32 %f0, [%rd15+0];
	ld.shared.f32 %f2, [%rd15+4]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+8]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+12]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+16]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+20]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+24]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+28]; add.f32 %f0, %f0, %f2;

	mov.u64 %rd15, sm_b;
	mul.wide.u32 %rd16, %r6, 4;
	add.u64 %rd15, %rd15, %rd16;
	ld.shared.f32 %f1, [%rd15+0];
	ld.shared.f32 %f2, [%rd15+4]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+8]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+12]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+16]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+20]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+24]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+28]; add.f32 %f1, %f1, %f2;

	mul.wide.u32 %rd13, %r4, 4;
	add.u64 %rd14, %rd4, %rd13; ld.global.nc.f32 %f14, [%rd14]; // ssm_a
	add.u64 %rd14, %rd5, %rd13; ld.global.nc.f32 %f15, [%rd14]; // dt_bias

	// softplus(alpha + dt_bias)
	add.f32 %f16, %f0, %f15;
	abs.f32 %f17, %f16;
	neg.f32 %f17, %f17;
	mul.f32 %f18, %f17, 0f3fb8aa3b;
	ex2.approx.f32 %f19, %f18;
	add.f32 %f19, %f19, 0f3f800000;
	lg2.approx.f32 %f20, %f19;
	mul.f32 %f20, %f20, 0f3f317218;
	max.f32 %f21, %f16, 0f00000000;
	add.f32 %f21, %f21, %f20;

	// decay = exp(ssm_a * softplus)
	mul.f32 %f22, %f14, %f21;
	mul.f32 %f22, %f22, 0f3fb8aa3b;
	ex2.approx.f32 %f23, %f22;

	// beta = sigmoid(beta_raw)
	neg.f32 %f24, %f1;
	mul.f32 %f24, %f24, 0f3fb8aa3b;
	ex2.approx.f32 %f25, %f24;
	add.f32 %f25, %f25, 0f3f800000;
	div.rn.f32 %f26, 0f3f800000, %f25;

	mad.lo.u32 %r11, %r5, %r1, %r4;
	mul.wide.u32 %rd16, %r11, 4;
	add.u64 %rd17, %rd6, %rd16; st.global.f32 [%rd17], %f23;
	add.u64 %rd17, %rd7, %rd16; st.global.f32 [%rd17], %f26;

L_abd1x1_done:
	ret;
}

// ============================================================================
// 25. bonsai_gdn_alpha_beta_decay_2x4_f32(w_alpha, w_beta, x, ssm_a,
//         dt_bias, decay_out, beta_out, nv, k, batch)
//     Kernel 14 with 2 value heads and 4 tokens to a CTA: the same sums in the
//     same order, so the same bits. The launcher picks the shape by the batch.
//     grid = (ceil(nv / 2), ceil(batch / 4), 1), block = (256, 1, 1);
//     requires k % 4 == 0.
// ============================================================================
.visible .entry bonsai_gdn_alpha_beta_decay_2x4_f32(
	.param .u64 p_wa,
	.param .u64 p_wb,
	.param .u64 p_x,
	.param .u64 p_ssma,
	.param .u64 p_dtb,
	.param .u64 p_dec,
	.param .u64 p_bet,
	.param .u32 p_nv,
	.param .u32 p_k,
	.param .u32 p_batch
)
{
	.shared .align 4 .f32 sm_a[64];
	.shared .align 4 .f32 sm_b[64];
	.reg .pred %p<3>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<26>;
	.reg .f32 %f<64>;

	ld.param.u64 %rd1, [p_wa];
	ld.param.u64 %rd2, [p_wb];
	ld.param.u64 %rd3, [p_x];
	ld.param.u64 %rd4, [p_ssma];
	ld.param.u64 %rd5, [p_dtb];
	ld.param.u64 %rd6, [p_dec];
	ld.param.u64 %rd7, [p_bet];
	ld.param.u32 %r1, [p_nv];
	ld.param.u32 %r2, [p_k];
	ld.param.u32 %r3, [p_batch];

	mov.u32 %r4, %ctaid.x;
	shl.b32 %r4, %r4, 1;  // the CTA's first head
	mov.u32 %r5, %ctaid.y;
	shl.b32 %r5, %r5, 2;  // and first token
	mov.u32 %r6, %tid.x;   // 0..255
	setp.ge.u32 %p1, %r4, %r1;
	@%p1 bra L_abd2x4_done;
	setp.ge.u32 %p1, %r5, %r3;
	@%p1 bra L_abd2x4_done;

	// Row bases (bytes); a head or token past the end takes the last one's row
	sub.u32 %r12, %r1, 1;
	sub.u32 %r13, %r3, 1;
	add.u32 %r14, %r4, 0; min.u32 %r14, %r14, %r12;
	mul.wide.u32 %rd8, %r14, %r2; shl.b64 %rd8, %rd8, 2;
	add.u64 %rd18, %rd1, %rd8; add.u64 %rd19, %rd2, %rd8;
	add.u32 %r14, %r4, 1; min.u32 %r14, %r14, %r12;
	mul.wide.u32 %rd8, %r14, %r2; shl.b64 %rd8, %rd8, 2;
	add.u64 %rd20, %rd1, %rd8; add.u64 %rd21, %rd2, %rd8;
	add.u32 %r14, %r5, 0; min.u32 %r14, %r14, %r13;
	mul.wide.u32 %rd11, %r14, %r2; shl.b64 %rd11, %rd11, 2;
	add.u64 %rd22, %rd3, %rd11;
	add.u32 %r14, %r5, 1; min.u32 %r14, %r14, %r13;
	mul.wide.u32 %rd11, %r14, %r2; shl.b64 %rd11, %rd11, 2;
	add.u64 %rd23, %rd3, %rd11;
	add.u32 %r14, %r5, 2; min.u32 %r14, %r14, %r13;
	mul.wide.u32 %rd11, %r14, %r2; shl.b64 %rd11, %rd11, 2;
	add.u64 %rd24, %rd3, %rd11;
	add.u32 %r14, %r5, 3; min.u32 %r14, %r14, %r13;
	mul.wide.u32 %rd11, %r14, %r2; shl.b64 %rd11, %rd11, 2;
	add.u64 %rd25, %rd3, %rd11;

	shr.u32 %r7, %r2, 2; // k4 = k / 4
	mov.f32 %f32, 0f00000000; mov.f32 %f33, 0f00000000;
	mov.f32 %f34, 0f00000000; mov.f32 %f35, 0f00000000;
	mov.f32 %f36, 0f00000000; mov.f32 %f37, 0f00000000;
	mov.f32 %f38, 0f00000000; mov.f32 %f39, 0f00000000;
	mov.f32 %f40, 0f00000000; mov.f32 %f41, 0f00000000;
	mov.f32 %f42, 0f00000000; mov.f32 %f43, 0f00000000;
	mov.f32 %f44, 0f00000000; mov.f32 %f45, 0f00000000;
	mov.f32 %f46, 0f00000000; mov.f32 %f47, 0f00000000;
	mov.u32 %r8, %r6;
L_abd2x4_loop:
	setp.ge.u32 %p2, %r8, %r7;
	@%p2 bra L_abd2x4_red;
	mul.wide.u32 %rd13, %r8, 16;
	add.u64 %rd14, %rd18, %rd13; ld.global.nc.v4.f32 {%f48, %f49, %f50, %f51}, [%rd14];
	add.u64 %rd14, %rd19, %rd13; ld.global.nc.v4.f32 {%f52, %f53, %f54, %f55}, [%rd14];
	add.u64 %rd14, %rd20, %rd13; ld.global.nc.v4.f32 {%f56, %f57, %f58, %f59}, [%rd14];
	add.u64 %rd14, %rd21, %rd13; ld.global.nc.v4.f32 {%f60, %f61, %f62, %f63}, [%rd14];
	add.u64 %rd14, %rd22, %rd13; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd14];
	fma.rn.f32 %f32, %f2, %f48, %f32;
	fma.rn.f32 %f32, %f3, %f49, %f32;
	fma.rn.f32 %f32, %f4, %f50, %f32;
	fma.rn.f32 %f32, %f5, %f51, %f32;
	fma.rn.f32 %f33, %f2, %f52, %f33;
	fma.rn.f32 %f33, %f3, %f53, %f33;
	fma.rn.f32 %f33, %f4, %f54, %f33;
	fma.rn.f32 %f33, %f5, %f55, %f33;
	fma.rn.f32 %f40, %f2, %f56, %f40;
	fma.rn.f32 %f40, %f3, %f57, %f40;
	fma.rn.f32 %f40, %f4, %f58, %f40;
	fma.rn.f32 %f40, %f5, %f59, %f40;
	fma.rn.f32 %f41, %f2, %f60, %f41;
	fma.rn.f32 %f41, %f3, %f61, %f41;
	fma.rn.f32 %f41, %f4, %f62, %f41;
	fma.rn.f32 %f41, %f5, %f63, %f41;
	add.u64 %rd14, %rd23, %rd13; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd14];
	fma.rn.f32 %f34, %f2, %f48, %f34;
	fma.rn.f32 %f34, %f3, %f49, %f34;
	fma.rn.f32 %f34, %f4, %f50, %f34;
	fma.rn.f32 %f34, %f5, %f51, %f34;
	fma.rn.f32 %f35, %f2, %f52, %f35;
	fma.rn.f32 %f35, %f3, %f53, %f35;
	fma.rn.f32 %f35, %f4, %f54, %f35;
	fma.rn.f32 %f35, %f5, %f55, %f35;
	fma.rn.f32 %f42, %f2, %f56, %f42;
	fma.rn.f32 %f42, %f3, %f57, %f42;
	fma.rn.f32 %f42, %f4, %f58, %f42;
	fma.rn.f32 %f42, %f5, %f59, %f42;
	fma.rn.f32 %f43, %f2, %f60, %f43;
	fma.rn.f32 %f43, %f3, %f61, %f43;
	fma.rn.f32 %f43, %f4, %f62, %f43;
	fma.rn.f32 %f43, %f5, %f63, %f43;
	add.u64 %rd14, %rd24, %rd13; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd14];
	fma.rn.f32 %f36, %f2, %f48, %f36;
	fma.rn.f32 %f36, %f3, %f49, %f36;
	fma.rn.f32 %f36, %f4, %f50, %f36;
	fma.rn.f32 %f36, %f5, %f51, %f36;
	fma.rn.f32 %f37, %f2, %f52, %f37;
	fma.rn.f32 %f37, %f3, %f53, %f37;
	fma.rn.f32 %f37, %f4, %f54, %f37;
	fma.rn.f32 %f37, %f5, %f55, %f37;
	fma.rn.f32 %f44, %f2, %f56, %f44;
	fma.rn.f32 %f44, %f3, %f57, %f44;
	fma.rn.f32 %f44, %f4, %f58, %f44;
	fma.rn.f32 %f44, %f5, %f59, %f44;
	fma.rn.f32 %f45, %f2, %f60, %f45;
	fma.rn.f32 %f45, %f3, %f61, %f45;
	fma.rn.f32 %f45, %f4, %f62, %f45;
	fma.rn.f32 %f45, %f5, %f63, %f45;
	add.u64 %rd14, %rd25, %rd13; ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd14];
	fma.rn.f32 %f38, %f2, %f48, %f38;
	fma.rn.f32 %f38, %f3, %f49, %f38;
	fma.rn.f32 %f38, %f4, %f50, %f38;
	fma.rn.f32 %f38, %f5, %f51, %f38;
	fma.rn.f32 %f39, %f2, %f52, %f39;
	fma.rn.f32 %f39, %f3, %f53, %f39;
	fma.rn.f32 %f39, %f4, %f54, %f39;
	fma.rn.f32 %f39, %f5, %f55, %f39;
	fma.rn.f32 %f46, %f2, %f56, %f46;
	fma.rn.f32 %f46, %f3, %f57, %f46;
	fma.rn.f32 %f46, %f4, %f58, %f46;
	fma.rn.f32 %f46, %f5, %f59, %f46;
	fma.rn.f32 %f47, %f2, %f60, %f47;
	fma.rn.f32 %f47, %f3, %f61, %f47;
	fma.rn.f32 %f47, %f4, %f62, %f47;
	fma.rn.f32 %f47, %f5, %f63, %f47;
	add.u32 %r8, %r8, 256;
	bra L_abd2x4_loop;

L_abd2x4_red:
	shfl.sync.bfly.b32 %f2, %f32, 16, 31, 0xffffffff; add.f32 %f32, %f32, %f2; shfl.sync.bfly.b32 %f2, %f32, 8, 31, 0xffffffff; add.f32 %f32, %f32, %f2; shfl.sync.bfly.b32 %f2, %f32, 4, 31, 0xffffffff; add.f32 %f32, %f32, %f2; shfl.sync.bfly.b32 %f2, %f32, 2, 31, 0xffffffff; add.f32 %f32, %f32, %f2; shfl.sync.bfly.b32 %f2, %f32, 1, 31, 0xffffffff; add.f32 %f32, %f32, %f2;
	shfl.sync.bfly.b32 %f2, %f33, 16, 31, 0xffffffff; add.f32 %f33, %f33, %f2; shfl.sync.bfly.b32 %f2, %f33, 8, 31, 0xffffffff; add.f32 %f33, %f33, %f2; shfl.sync.bfly.b32 %f2, %f33, 4, 31, 0xffffffff; add.f32 %f33, %f33, %f2; shfl.sync.bfly.b32 %f2, %f33, 2, 31, 0xffffffff; add.f32 %f33, %f33, %f2; shfl.sync.bfly.b32 %f2, %f33, 1, 31, 0xffffffff; add.f32 %f33, %f33, %f2;
	shfl.sync.bfly.b32 %f2, %f34, 16, 31, 0xffffffff; add.f32 %f34, %f34, %f2; shfl.sync.bfly.b32 %f2, %f34, 8, 31, 0xffffffff; add.f32 %f34, %f34, %f2; shfl.sync.bfly.b32 %f2, %f34, 4, 31, 0xffffffff; add.f32 %f34, %f34, %f2; shfl.sync.bfly.b32 %f2, %f34, 2, 31, 0xffffffff; add.f32 %f34, %f34, %f2; shfl.sync.bfly.b32 %f2, %f34, 1, 31, 0xffffffff; add.f32 %f34, %f34, %f2;
	shfl.sync.bfly.b32 %f2, %f35, 16, 31, 0xffffffff; add.f32 %f35, %f35, %f2; shfl.sync.bfly.b32 %f2, %f35, 8, 31, 0xffffffff; add.f32 %f35, %f35, %f2; shfl.sync.bfly.b32 %f2, %f35, 4, 31, 0xffffffff; add.f32 %f35, %f35, %f2; shfl.sync.bfly.b32 %f2, %f35, 2, 31, 0xffffffff; add.f32 %f35, %f35, %f2; shfl.sync.bfly.b32 %f2, %f35, 1, 31, 0xffffffff; add.f32 %f35, %f35, %f2;
	shfl.sync.bfly.b32 %f2, %f36, 16, 31, 0xffffffff; add.f32 %f36, %f36, %f2; shfl.sync.bfly.b32 %f2, %f36, 8, 31, 0xffffffff; add.f32 %f36, %f36, %f2; shfl.sync.bfly.b32 %f2, %f36, 4, 31, 0xffffffff; add.f32 %f36, %f36, %f2; shfl.sync.bfly.b32 %f2, %f36, 2, 31, 0xffffffff; add.f32 %f36, %f36, %f2; shfl.sync.bfly.b32 %f2, %f36, 1, 31, 0xffffffff; add.f32 %f36, %f36, %f2;
	shfl.sync.bfly.b32 %f2, %f37, 16, 31, 0xffffffff; add.f32 %f37, %f37, %f2; shfl.sync.bfly.b32 %f2, %f37, 8, 31, 0xffffffff; add.f32 %f37, %f37, %f2; shfl.sync.bfly.b32 %f2, %f37, 4, 31, 0xffffffff; add.f32 %f37, %f37, %f2; shfl.sync.bfly.b32 %f2, %f37, 2, 31, 0xffffffff; add.f32 %f37, %f37, %f2; shfl.sync.bfly.b32 %f2, %f37, 1, 31, 0xffffffff; add.f32 %f37, %f37, %f2;
	shfl.sync.bfly.b32 %f2, %f38, 16, 31, 0xffffffff; add.f32 %f38, %f38, %f2; shfl.sync.bfly.b32 %f2, %f38, 8, 31, 0xffffffff; add.f32 %f38, %f38, %f2; shfl.sync.bfly.b32 %f2, %f38, 4, 31, 0xffffffff; add.f32 %f38, %f38, %f2; shfl.sync.bfly.b32 %f2, %f38, 2, 31, 0xffffffff; add.f32 %f38, %f38, %f2; shfl.sync.bfly.b32 %f2, %f38, 1, 31, 0xffffffff; add.f32 %f38, %f38, %f2;
	shfl.sync.bfly.b32 %f2, %f39, 16, 31, 0xffffffff; add.f32 %f39, %f39, %f2; shfl.sync.bfly.b32 %f2, %f39, 8, 31, 0xffffffff; add.f32 %f39, %f39, %f2; shfl.sync.bfly.b32 %f2, %f39, 4, 31, 0xffffffff; add.f32 %f39, %f39, %f2; shfl.sync.bfly.b32 %f2, %f39, 2, 31, 0xffffffff; add.f32 %f39, %f39, %f2; shfl.sync.bfly.b32 %f2, %f39, 1, 31, 0xffffffff; add.f32 %f39, %f39, %f2;
	shfl.sync.bfly.b32 %f2, %f40, 16, 31, 0xffffffff; add.f32 %f40, %f40, %f2; shfl.sync.bfly.b32 %f2, %f40, 8, 31, 0xffffffff; add.f32 %f40, %f40, %f2; shfl.sync.bfly.b32 %f2, %f40, 4, 31, 0xffffffff; add.f32 %f40, %f40, %f2; shfl.sync.bfly.b32 %f2, %f40, 2, 31, 0xffffffff; add.f32 %f40, %f40, %f2; shfl.sync.bfly.b32 %f2, %f40, 1, 31, 0xffffffff; add.f32 %f40, %f40, %f2;
	shfl.sync.bfly.b32 %f2, %f41, 16, 31, 0xffffffff; add.f32 %f41, %f41, %f2; shfl.sync.bfly.b32 %f2, %f41, 8, 31, 0xffffffff; add.f32 %f41, %f41, %f2; shfl.sync.bfly.b32 %f2, %f41, 4, 31, 0xffffffff; add.f32 %f41, %f41, %f2; shfl.sync.bfly.b32 %f2, %f41, 2, 31, 0xffffffff; add.f32 %f41, %f41, %f2; shfl.sync.bfly.b32 %f2, %f41, 1, 31, 0xffffffff; add.f32 %f41, %f41, %f2;
	shfl.sync.bfly.b32 %f2, %f42, 16, 31, 0xffffffff; add.f32 %f42, %f42, %f2; shfl.sync.bfly.b32 %f2, %f42, 8, 31, 0xffffffff; add.f32 %f42, %f42, %f2; shfl.sync.bfly.b32 %f2, %f42, 4, 31, 0xffffffff; add.f32 %f42, %f42, %f2; shfl.sync.bfly.b32 %f2, %f42, 2, 31, 0xffffffff; add.f32 %f42, %f42, %f2; shfl.sync.bfly.b32 %f2, %f42, 1, 31, 0xffffffff; add.f32 %f42, %f42, %f2;
	shfl.sync.bfly.b32 %f2, %f43, 16, 31, 0xffffffff; add.f32 %f43, %f43, %f2; shfl.sync.bfly.b32 %f2, %f43, 8, 31, 0xffffffff; add.f32 %f43, %f43, %f2; shfl.sync.bfly.b32 %f2, %f43, 4, 31, 0xffffffff; add.f32 %f43, %f43, %f2; shfl.sync.bfly.b32 %f2, %f43, 2, 31, 0xffffffff; add.f32 %f43, %f43, %f2; shfl.sync.bfly.b32 %f2, %f43, 1, 31, 0xffffffff; add.f32 %f43, %f43, %f2;
	shfl.sync.bfly.b32 %f2, %f44, 16, 31, 0xffffffff; add.f32 %f44, %f44, %f2; shfl.sync.bfly.b32 %f2, %f44, 8, 31, 0xffffffff; add.f32 %f44, %f44, %f2; shfl.sync.bfly.b32 %f2, %f44, 4, 31, 0xffffffff; add.f32 %f44, %f44, %f2; shfl.sync.bfly.b32 %f2, %f44, 2, 31, 0xffffffff; add.f32 %f44, %f44, %f2; shfl.sync.bfly.b32 %f2, %f44, 1, 31, 0xffffffff; add.f32 %f44, %f44, %f2;
	shfl.sync.bfly.b32 %f2, %f45, 16, 31, 0xffffffff; add.f32 %f45, %f45, %f2; shfl.sync.bfly.b32 %f2, %f45, 8, 31, 0xffffffff; add.f32 %f45, %f45, %f2; shfl.sync.bfly.b32 %f2, %f45, 4, 31, 0xffffffff; add.f32 %f45, %f45, %f2; shfl.sync.bfly.b32 %f2, %f45, 2, 31, 0xffffffff; add.f32 %f45, %f45, %f2; shfl.sync.bfly.b32 %f2, %f45, 1, 31, 0xffffffff; add.f32 %f45, %f45, %f2;
	shfl.sync.bfly.b32 %f2, %f46, 16, 31, 0xffffffff; add.f32 %f46, %f46, %f2; shfl.sync.bfly.b32 %f2, %f46, 8, 31, 0xffffffff; add.f32 %f46, %f46, %f2; shfl.sync.bfly.b32 %f2, %f46, 4, 31, 0xffffffff; add.f32 %f46, %f46, %f2; shfl.sync.bfly.b32 %f2, %f46, 2, 31, 0xffffffff; add.f32 %f46, %f46, %f2; shfl.sync.bfly.b32 %f2, %f46, 1, 31, 0xffffffff; add.f32 %f46, %f46, %f2;
	shfl.sync.bfly.b32 %f2, %f47, 16, 31, 0xffffffff; add.f32 %f47, %f47, %f2; shfl.sync.bfly.b32 %f2, %f47, 8, 31, 0xffffffff; add.f32 %f47, %f47, %f2; shfl.sync.bfly.b32 %f2, %f47, 4, 31, 0xffffffff; add.f32 %f47, %f47, %f2; shfl.sync.bfly.b32 %f2, %f47, 2, 31, 0xffffffff; add.f32 %f47, %f47, %f2; shfl.sync.bfly.b32 %f2, %f47, 1, 31, 0xffffffff; add.f32 %f47, %f47, %f2;

	and.b32 %r9, %r6, 31;
	shr.u32 %r10, %r6, 5;
	setp.eq.u32 %p2, %r9, 0;
	@!%p2 bra L_abd2x4_sync;
	mov.u64 %rd15, sm_a;
	mul.wide.u32 %rd16, %r10, 32;
	add.u64 %rd15, %rd15, %rd16;
	st.shared.f32 [%rd15+0], %f32;
	st.shared.f32 [%rd15+4], %f34;
	st.shared.f32 [%rd15+8], %f36;
	st.shared.f32 [%rd15+12], %f38;
	st.shared.f32 [%rd15+16], %f40;
	st.shared.f32 [%rd15+20], %f42;
	st.shared.f32 [%rd15+24], %f44;
	st.shared.f32 [%rd15+28], %f46;
	mov.u64 %rd15, sm_b;
	add.u64 %rd15, %rd15, %rd16;
	st.shared.f32 [%rd15+0], %f33;
	st.shared.f32 [%rd15+4], %f35;
	st.shared.f32 [%rd15+8], %f37;
	st.shared.f32 [%rd15+12], %f39;
	st.shared.f32 [%rd15+16], %f41;
	st.shared.f32 [%rd15+20], %f43;
	st.shared.f32 [%rd15+24], %f45;
	st.shared.f32 [%rd15+28], %f47;
L_abd2x4_sync:
	bar.sync 0;

	// thread n < 8 finishes head n / 4, token n % 4 of the CTA
	setp.ge.u32 %p2, %r6, 8;
	@%p2 bra L_abd2x4_done;
	shr.u32 %r14, %r6, 2;
	add.u32 %r4, %r4, %r14;  // hv
	and.b32 %r14, %r6, 3;
	add.u32 %r5, %r5, %r14;  // b
	setp.ge.u32 %p2, %r4, %r1;
	@%p2 bra L_abd2x4_done;
	setp.ge.u32 %p2, %r5, %r3;
	@%p2 bra L_abd2x4_done;

	mov.u64 %rd15, sm_a;
	mul.wide.u32 %rd16, %r6, 4;
	add.u64 %rd15, %rd15, %rd16;
	ld.shared.f32 %f0, [%rd15+0];
	ld.shared.f32 %f2, [%rd15+32]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+64]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+96]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+128]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+160]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+192]; add.f32 %f0, %f0, %f2;
	ld.shared.f32 %f2, [%rd15+224]; add.f32 %f0, %f0, %f2;

	mov.u64 %rd15, sm_b;
	mul.wide.u32 %rd16, %r6, 4;
	add.u64 %rd15, %rd15, %rd16;
	ld.shared.f32 %f1, [%rd15+0];
	ld.shared.f32 %f2, [%rd15+32]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+64]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+96]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+128]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+160]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+192]; add.f32 %f1, %f1, %f2;
	ld.shared.f32 %f2, [%rd15+224]; add.f32 %f1, %f1, %f2;

	mul.wide.u32 %rd13, %r4, 4;
	add.u64 %rd14, %rd4, %rd13; ld.global.nc.f32 %f14, [%rd14]; // ssm_a
	add.u64 %rd14, %rd5, %rd13; ld.global.nc.f32 %f15, [%rd14]; // dt_bias

	// softplus(alpha + dt_bias)
	add.f32 %f16, %f0, %f15;
	abs.f32 %f17, %f16;
	neg.f32 %f17, %f17;
	mul.f32 %f18, %f17, 0f3fb8aa3b;
	ex2.approx.f32 %f19, %f18;
	add.f32 %f19, %f19, 0f3f800000;
	lg2.approx.f32 %f20, %f19;
	mul.f32 %f20, %f20, 0f3f317218;
	max.f32 %f21, %f16, 0f00000000;
	add.f32 %f21, %f21, %f20;

	// decay = exp(ssm_a * softplus)
	mul.f32 %f22, %f14, %f21;
	mul.f32 %f22, %f22, 0f3fb8aa3b;
	ex2.approx.f32 %f23, %f22;

	// beta = sigmoid(beta_raw)
	neg.f32 %f24, %f1;
	mul.f32 %f24, %f24, 0f3fb8aa3b;
	ex2.approx.f32 %f25, %f24;
	add.f32 %f25, %f25, 0f3f800000;
	div.rn.f32 %f26, 0f3f800000, %f25;

	mad.lo.u32 %r11, %r5, %r1, %r4;
	mul.wide.u32 %rd16, %r11, 4;
	add.u64 %rd17, %rd6, %rd16; st.global.f32 [%rd17], %f23;
	add.u64 %rd17, %rd7, %rd16; st.global.f32 [%rd17], %f26;

L_abd2x4_done:
	ret;
}

// ============================================================================
// 26. bonsai_gdn_wy_prep_tf32_f32(q_b, k_b, conv_out_b, decay_b, beta_b,
//                                 wy_aw, wy_av, wy_p, wy_g,
//                                 conv_c, qk_len, nk, nv, batch)
//     Stage 1 of 2-stage chunkwise WY TF32 Tensor Core GDN prefill (chunk=32).
//     grid = (nv, ceil(batch/32), 1), block = (128, 1, 1)
// ============================================================================
.visible .entry bonsai_gdn_wy_prep_tf32_f32(
	.param .u64 p_qb,
	.param .u64 p_kb,
	.param .u64 p_conv,
	.param .u64 p_decb,
	.param .u64 p_betb,
	.param .u64 p_aw,
	.param .u64 p_av,
	.param .u64 p_p,
	.param .u64 p_g,
	.param .u32 p_convc,
	.param .u32 p_qklen,
	.param .u32 p_nk,
	.param .u32 p_nv,
	.param .u32 p_batch
)
	.maxntid 128, 1, 1
{
	// 30,720 B total SMEM (<= 33,280 B -> 3 CTAs/SM on sm_120: 210 CTAs/wave!)
	.shared .align 16 .f32 sm_K[4224];   // 32 x 132 (16,896 B)
	.shared .align 16 .f32 sm_B[2176];   // 32 x  68 ( 8,704 B, stride 272 B)
	.shared .align 16 .f32 sm_T[1152];   // 32 x  36 ( 4,608 B, stride 144 B)
	.shared .align 16 .f32 sm_sc[128];   //            (   512 B)
	.reg .pred %p<10>;
	.reg .b32 %r<48>;
	.reg .b32 %ra<4>, %rb<2>;
	.reg .b64 %rd<18>;
	.reg .f32 %fc<16>, %ft<16>;

	ld.param.u64 %rd0, [p_qb];
	ld.param.u64 %rd1, [p_kb];
	ld.param.u64 %rd2, [p_conv];
	ld.param.u64 %rd3, [p_decb];
	ld.param.u64 %rd4, [p_betb];
	ld.param.u32 %r0, [p_convc];
	ld.param.u32 %r1, [p_qklen];
	ld.param.u32 %r2, [p_nk];
	ld.param.u32 %r3, [p_nv];
	ld.param.u32 %r4, [p_batch];
	mov.u32 %r5, %ctaid.x;
	mov.u32 %r6, %ctaid.y;
	mov.u32 %r7, %tid.x;
	shl.b32 %r31, %r6, 5;
	setp.ge.u32 %p0, %r5, %r3; @%p0 bra LO_done;
	setp.ge.u32 %p0, %r31, %r4; @%p0 bra LO_done;

	shr.u32 %r8, %r7, 5;        // warp 0..3
	and.b32 %r9, %r7, 31;       // lane 0..31
	shr.u32 %r10, %r8, 1;       // row_half 0..1
	and.b32 %r11, %r8, 1;       // col_half 0..1
	shr.u32 %r12, %r9, 2;       // g_row 0..7
	and.b32 %r13, %r9, 3;       // g_col 0..3
	rem.u32 %r14, %r5, %r2;     // hk = hv % nk
	mov.u32 %r15, %nctaid.y;
	mad.lo.u32 %r15, %r5, %r15, %r6; // chunk_flat
	mov.u32 %r16, sm_K;
	mov.u32 %r17, sm_B;
	mov.u32 %r19, sm_T;
	mov.u32 %r21, sm_sc;

	// Warp 0: load decay/beta + prefix sum log2(decay) + write g_out
	setp.lt.u32 %p1, %r7, 32;
	@!%p1 bra LO_ldk;
	add.u32 %r32, %r31, %r7;
	setp.lt.u32 %p2, %r32, %r4;
	mov.f32 %ft0, 0f3f800000; mov.f32 %ft1, 0f00000000;
	@!%p2 bra LO_sc_st;
	mad.lo.u32 %r33, %r32, %r3, %r5; mul.wide.u32 %rd9, %r33, 4;
	add.u64 %rd10, %rd3, %rd9; ld.global.nc.f32 %ft0, [%rd10];
	add.u64 %rd10, %rd4, %rd9; ld.global.nc.f32 %ft1, [%rd10];
LO_sc_st:
	shl.b32 %r34, %r7, 2; add.u32 %r35, %r21, %r34;
	st.shared.f32 [%r35 + 0], %ft0; st.shared.f32 [%r35 + 128], %ft1;
	max.f32 %ft2, %ft0, 0f00800000; lg2.approx.f32 %ft2, %ft2;
	setp.le.f32 %p3, %ft0, 0f00000000; selp.f32 %ft2, 0fc3160000, %ft2, %p3;
	shfl.sync.up.b32 %ft3|%p4, %ft2, 1, 0, 0xffffffff; @%p4 add.f32 %ft2, %ft2, %ft3;
	shfl.sync.up.b32 %ft3|%p4, %ft2, 2, 0, 0xffffffff; @%p4 add.f32 %ft2, %ft2, %ft3;
	shfl.sync.up.b32 %ft3|%p4, %ft2, 4, 0, 0xffffffff; @%p4 add.f32 %ft2, %ft2, %ft3;
	shfl.sync.up.b32 %ft3|%p4, %ft2, 8, 0, 0xffffffff; @%p4 add.f32 %ft2, %ft2, %ft3;
	shfl.sync.up.b32 %ft3|%p4, %ft2, 16, 0, 0xffffffff; @%p4 add.f32 %ft2, %ft2, %ft3;
	st.shared.f32 [%r35 + 256], %ft2;
	ex2.approx.f32 %ft4, %ft2;
	st.shared.f32 [%r35 + 384], %ft4;
	shfl.sync.idx.b32 %ft5, %ft2, 31, 31, 0xffffffff;
	sub.f32 %ft5, %ft5, %ft2; ex2.approx.f32 %ft5, %ft5;
	setp.eq.u32 %p3, %r7, 31; selp.f32 %ft5, 0f3f800000, %ft5, %p3;
	ld.param.u64 %rd9, [p_g];
	shl.b32 %r36, %r15, 6; add.u32 %r36, %r36, %r7;
	mul.wide.u32 %rd10, %r36, 4; add.u64 %rd9, %rd9, %rd10;
	st.global.f32 [%rd9 + 0], %ft4;
	st.global.f32 [%rd9 + 128], %ft5;

LO_ldk:
	// Unpermute col = ((tid & 15) << 3) | (tid >> 4) -> 0..127
	and.b32 %r22, %r7, 15; shl.b32 %r22, %r22, 3; shr.u32 %r33, %r7, 4; or.b32 %r22, %r22, %r33;
	shl.b32 %r33, %r14, 7; add.u32 %r33, %r33, %r7;
	mad.lo.u32 %r34, %r31, %r1, %r33; mul.wide.u32 %rd9, %r34, 4;
	add.u64 %rd14, %rd0, %rd9;  // q_ptr_base (saved for Q pass 1!)
	add.u64 %rd11, %rd1, %rd9;  // k_ptr
	mul.wide.u32 %rd12, %r1, 4; // qk_row_stride
	shl.b32 %r35, %r22, 2; add.u32 %r36, %r16, %r35; // sm_K + col*4
	add.u32 %r37, %r17, %r35;                         // sm_B + col*4 (valid if col < 64)
	setp.lt.u32 %p5, %r22, 64;                        // col in 0..63
	mov.u64 %rd10, %rd14;
	mov.u32 %r38, 0;
LO_ldk_loop:
	setp.ge.u32 %p1, %r38, 32; @%p1 bra LO_ldk_end;
	add.u32 %r39, %r31, %r38; setp.lt.u32 %p2, %r39, %r4;
	mov.f32 %ft1, 0f00000000;
	@%p2 ld.global.nc.f32 %ft1, [%rd11];
	st.shared.f32 [%r36], %ft1;
	and.pred %p3, %p2, %p5;
	mov.f32 %ft0, 0f00000000;
	@%p3 ld.global.nc.f32 %ft0, [%rd10];
	@%p5 st.shared.f32 [%r37], %ft0;
	add.u64 %rd10, %rd10, %rd12; add.u64 %rd11, %rd11, %rd12;
	add.u32 %r36, %r36, 528; add.u32 %r37, %r37, 272; add.u32 %r38, %r38, 1;
	bra LO_ldk_loop;
LO_ldk_end:
	bar.sync 0;

	// Q@K^T pass 0 (cols 0..63): SKIP upper-triangular warp (r10==0 && r11==1).
	mov.f32 %fc0, 0f00000000; mov.f32 %fc1, 0f00000000; mov.f32 %fc2, 0f00000000; mov.f32 %fc3, 0f00000000;
	mov.f32 %fc4, 0f00000000; mov.f32 %fc5, 0f00000000; mov.f32 %fc6, 0f00000000; mov.f32 %fc7, 0f00000000;
	shl.b32 %r32, %r10, 4; shl.b32 %r33, %r11, 4;
	setp.eq.u32 %p6, %r8, 1; // warp 1 = (row_half=0, col_half=1) strictly upper-tri!
	@%p6 bra LO_qk_p0_end;
	mov.u32 %r35, 0;
LO_qk_p0:
	setp.ge.u32 %p1, %r35, 64; @%p1 bra LO_qk_p0_end;
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 272, %r17;
	add.u32 %r37, %r35, %r13; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 2176];
	ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 2192];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	add.u32 %r36, %r33, %r12; mad.lo.u32 %r36, %r36, 528, %r16; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft4, [%r36 + 0]; ld.shared.f32 %ft5, [%r36 + 16];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r36 + 4224]; ld.shared.f32 %ft5, [%r36 + 4240];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	add.u32 %r35, %r35, 8; bra LO_qk_p0;
LO_qk_p0_end:
	bar.sync 0;

	// Load Q pass 1 (cols 64..127 -> sm_B[0..63])
	setp.ge.u32 %p5, %r22, 64;
	@!%p5 bra LO_ldq1_end;
	sub.u32 %r35, %r22, 64; shl.b32 %r35, %r35, 2; add.u32 %r37, %r17, %r35;
	mov.u64 %rd10, %rd14;
	mov.u32 %r38, 0;
LO_ldq1_loop:
	setp.ge.u32 %p1, %r38, 32; @%p1 bra LO_ldq1_end;
	add.u32 %r39, %r31, %r38; setp.lt.u32 %p2, %r39, %r4;
	mov.f32 %ft0, 0f00000000;
	@%p2 ld.global.nc.f32 %ft0, [%rd10];
	st.shared.f32 [%r37], %ft0;
	add.u64 %rd10, %rd10, %rd12; add.u32 %r37, %r37, 272; add.u32 %r38, %r38, 1;
	bra LO_ldq1_loop;
LO_ldq1_end:
	bar.sync 0;

	// Q@K^T pass 1 (cols 64..127)
	@%p6 bra LO_qk_store_zero;
	mov.u32 %r35, 0;
LO_qk_p1:
	setp.ge.u32 %p1, %r35, 64; @%p1 bra LO_qk_p1_end;
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 272, %r17;
	add.u32 %r37, %r35, %r13; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 2176];
	ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 2192];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	add.u32 %r36, %r33, %r12; mad.lo.u32 %r36, %r36, 528, %r16; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft4, [%r36 + 256]; ld.shared.f32 %ft5, [%r36 + 272];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r36 + 4480]; ld.shared.f32 %ft5, [%r36 + 4496];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	add.u32 %r35, %r35, 8; bra LO_qk_p1;
LO_qk_p1_end:
	add.u32 %r38, %r32, %r12; add.u32 %r39, %r38, 8;
	shl.b32 %r40, %r38, 2; add.u32 %r40, %r21, %r40;
	ld.shared.f32 %ft8, [%r40 + 256]; ld.shared.f32 %ft9, [%r40 + 288];
	ld.param.u64 %rd9, [p_p]; shl.b32 %r44, %r15, 10; mul.wide.u32 %rd10, %r44, 4; add.u64 %rd9, %rd9, %rd10;
	shl.b32 %r41, %r13, 1; add.u32 %r41, %r41, %r33;
	add.u32 %r42, %r41, 1; shl.b32 %r43, %r41, 2; add.u32 %r43, %r21, %r43;
	ld.shared.f32 %ft10, [%r43 + 256]; ld.shared.f32 %ft11, [%r43 + 260];
	setp.le.u32 %p1, %r41, %r38; sub.f32 %ft0, %ft8, %ft10; ex2.approx.f32 %ft0, %ft0; setp.eq.u32 %p2, %r41, %r38; selp.f32 %ft0, 0f3f800000, %ft0, %p2; mul.f32 %fc0, %fc0, %ft0; selp.f32 %fc0, %fc0, 0f00000000, %p1;
	setp.le.u32 %p1, %r42, %r38; sub.f32 %ft0, %ft8, %ft11; ex2.approx.f32 %ft0, %ft0; setp.eq.u32 %p2, %r42, %r38; selp.f32 %ft0, 0f3f800000, %ft0, %p2; mul.f32 %fc1, %fc1, %ft0; selp.f32 %fc1, %fc1, 0f00000000, %p1;
	setp.le.u32 %p1, %r41, %r39; sub.f32 %ft0, %ft9, %ft10; ex2.approx.f32 %ft0, %ft0; setp.eq.u32 %p2, %r41, %r39; selp.f32 %ft0, 0f3f800000, %ft0, %p2; mul.f32 %fc2, %fc2, %ft0; selp.f32 %fc2, %fc2, 0f00000000, %p1;
	setp.le.u32 %p1, %r42, %r39; sub.f32 %ft0, %ft9, %ft11; ex2.approx.f32 %ft0, %ft0; setp.eq.u32 %p2, %r42, %r39; selp.f32 %ft0, 0f3f800000, %ft0, %p2; mul.f32 %fc3, %fc3, %ft0; selp.f32 %fc3, %fc3, 0f00000000, %p1;
	shl.b32 %r45, %r38, 5; add.u32 %r45, %r45, %r41; mul.wide.u32 %rd10, %r45, 4; add.u64 %rd10, %rd9, %rd10;
	st.global.v2.f32 [%rd10 + 0], {%fc0, %fc1}; st.global.v2.f32 [%rd10 + 1024], {%fc2, %fc3};
	add.u32 %r41, %r41, 8; add.u32 %r42, %r41, 1; shl.b32 %r43, %r41, 2; add.u32 %r43, %r21, %r43;
	ld.shared.f32 %ft10, [%r43 + 256]; ld.shared.f32 %ft11, [%r43 + 260];
	setp.le.u32 %p1, %r41, %r38; sub.f32 %ft0, %ft8, %ft10; ex2.approx.f32 %ft0, %ft0; setp.eq.u32 %p2, %r41, %r38; selp.f32 %ft0, 0f3f800000, %ft0, %p2; mul.f32 %fc4, %fc4, %ft0; selp.f32 %fc4, %fc4, 0f00000000, %p1;
	setp.le.u32 %p1, %r42, %r38; sub.f32 %ft0, %ft8, %ft11; ex2.approx.f32 %ft0, %ft0; setp.eq.u32 %p2, %r42, %r38; selp.f32 %ft0, 0f3f800000, %ft0, %p2; mul.f32 %fc5, %fc5, %ft0; selp.f32 %fc5, %fc5, 0f00000000, %p1;
	setp.le.u32 %p1, %r41, %r39; sub.f32 %ft0, %ft9, %ft10; ex2.approx.f32 %ft0, %ft0; setp.eq.u32 %p2, %r41, %r39; selp.f32 %ft0, 0f3f800000, %ft0, %p2; mul.f32 %fc6, %fc6, %ft0; selp.f32 %fc6, %fc6, 0f00000000, %p1;
	setp.le.u32 %p1, %r42, %r39; sub.f32 %ft0, %ft9, %ft11; ex2.approx.f32 %ft0, %ft0; setp.eq.u32 %p2, %r42, %r39; selp.f32 %ft0, 0f3f800000, %ft0, %p2; mul.f32 %fc7, %fc7, %ft0; selp.f32 %fc7, %fc7, 0f00000000, %p1;
	add.u64 %rd10, %rd10, 32;
	st.global.v2.f32 [%rd10 + 0], {%fc4, %fc5}; st.global.v2.f32 [%rd10 + 1024], {%fc6, %fc7};
	bra LO_kk_start;

LO_qk_store_zero:
	// Warp 1 (strictly upper-tri): write 0.0 directly to p_p and sm_T.
	add.u32 %r38, %r32, %r12;
	ld.param.u64 %rd9, [p_p]; shl.b32 %r44, %r15, 10; mul.wide.u32 %rd10, %r44, 4; add.u64 %rd9, %rd9, %rd10;
	shl.b32 %r41, %r13, 1; add.u32 %r41, %r41, %r33;
	shl.b32 %r45, %r38, 5; add.u32 %r45, %r45, %r41; mul.wide.u32 %rd10, %r45, 4; add.u64 %rd10, %rd9, %rd10;
	st.global.v2.f32 [%rd10 + 0], {%fc0, %fc1}; st.global.v2.f32 [%rd10 + 1024], {%fc2, %fc3};
	st.global.v2.f32 [%rd10 + 32], {%fc4, %fc5}; st.global.v2.f32 [%rd10 + 1056], {%fc6, %fc7};
	mad.lo.u32 %r36, %r38, 144, %r19; shl.b32 %r37, %r41, 2; add.u32 %r36, %r36, %r37;
	st.shared.f32 [%r36 + 0], %fc0; st.shared.f32 [%r36 + 4], %fc1;
	st.shared.f32 [%r36 + 1152], %fc2; st.shared.f32 [%r36 + 1156], %fc3;
	st.shared.f32 [%r36 + 32], %fc4; st.shared.f32 [%r36 + 36], %fc5;
	st.shared.f32 [%r36 + 1184], %fc6; st.shared.f32 [%r36 + 1188], %fc7;
	bra LO_kk_done;

LO_kk_start:
	mov.f32 %fc0, 0f00000000; mov.f32 %fc1, 0f00000000; mov.f32 %fc2, 0f00000000; mov.f32 %fc3, 0f00000000;
	mov.f32 %fc4, 0f00000000; mov.f32 %fc5, 0f00000000; mov.f32 %fc6, 0f00000000; mov.f32 %fc7, 0f00000000;
	mov.u32 %r35, 0;
LO_kk_loop:
	setp.ge.u32 %p1, %r35, 128; @%p1 bra LO_kk_end;
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 528, %r16;
	add.u32 %r37, %r35, %r13; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 4224];
	ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 4240];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	add.u32 %r36, %r33, %r12; mad.lo.u32 %r36, %r36, 528, %r16; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft4, [%r36 + 0]; ld.shared.f32 %ft5, [%r36 + 16];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r36 + 4224]; ld.shared.f32 %ft5, [%r36 + 4240];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	add.u32 %r35, %r35, 8; bra LO_kk_loop;
LO_kk_end:
	ld.shared.f32 %ft12, [%r40 + 128]; ld.shared.f32 %ft13, [%r40 + 160];
	shl.b32 %r41, %r13, 1; add.u32 %r41, %r41, %r33;
	add.u32 %r42, %r41, 1; shl.b32 %r43, %r41, 2; add.u32 %r43, %r21, %r43;
	ld.shared.f32 %ft10, [%r43 + 256]; ld.shared.f32 %ft11, [%r43 + 260];
	setp.lt.u32 %p1, %r41, %r38; setp.eq.u32 %p2, %r41, %r38; sub.f32 %ft0, %ft8, %ft10; ex2.approx.f32 %ft0, %ft0; mul.f32 %ft0, %ft0, %ft12; mul.f32 %fc0, %fc0, %ft0; selp.f32 %fc0, %fc0, 0f00000000, %p1; selp.f32 %fc0, 0f3f800000, %fc0, %p2;
	setp.lt.u32 %p1, %r42, %r38; setp.eq.u32 %p2, %r42, %r38; sub.f32 %ft0, %ft8, %ft11; ex2.approx.f32 %ft0, %ft0; mul.f32 %ft0, %ft0, %ft12; mul.f32 %fc1, %fc1, %ft0; selp.f32 %fc1, %fc1, 0f00000000, %p1; selp.f32 %fc1, 0f3f800000, %fc1, %p2;
	setp.lt.u32 %p1, %r41, %r39; setp.eq.u32 %p2, %r41, %r39; sub.f32 %ft0, %ft9, %ft10; ex2.approx.f32 %ft0, %ft0; mul.f32 %ft0, %ft0, %ft13; mul.f32 %fc2, %fc2, %ft0; selp.f32 %fc2, %fc2, 0f00000000, %p1; selp.f32 %fc2, 0f3f800000, %fc2, %p2;
	setp.lt.u32 %p1, %r42, %r39; setp.eq.u32 %p2, %r42, %r39; sub.f32 %ft0, %ft9, %ft11; ex2.approx.f32 %ft0, %ft0; mul.f32 %ft0, %ft0, %ft13; mul.f32 %fc3, %fc3, %ft0; selp.f32 %fc3, %fc3, 0f00000000, %p1; selp.f32 %fc3, 0f3f800000, %fc3, %p2;
	mad.lo.u32 %r36, %r38, 144, %r19; shl.b32 %r37, %r41, 2; add.u32 %r36, %r36, %r37;
	st.shared.f32 [%r36 + 0], %fc0; st.shared.f32 [%r36 + 4], %fc1; st.shared.f32 [%r36 + 1152], %fc2; st.shared.f32 [%r36 + 1156], %fc3;
	add.u32 %r41, %r41, 8; add.u32 %r42, %r41, 1; shl.b32 %r43, %r41, 2; add.u32 %r43, %r21, %r43;
	ld.shared.f32 %ft10, [%r43 + 256]; ld.shared.f32 %ft11, [%r43 + 260];
	setp.lt.u32 %p1, %r41, %r38; setp.eq.u32 %p2, %r41, %r38; sub.f32 %ft0, %ft8, %ft10; ex2.approx.f32 %ft0, %ft0; mul.f32 %ft0, %ft0, %ft12; mul.f32 %fc4, %fc4, %ft0; selp.f32 %fc4, %fc4, 0f00000000, %p1; selp.f32 %fc4, 0f3f800000, %fc4, %p2;
	setp.lt.u32 %p1, %r42, %r38; setp.eq.u32 %p2, %r42, %r38; sub.f32 %ft0, %ft8, %ft11; ex2.approx.f32 %ft0, %ft0; mul.f32 %ft0, %ft0, %ft12; mul.f32 %fc5, %fc5, %ft0; selp.f32 %fc5, %fc5, 0f00000000, %p1; selp.f32 %fc5, 0f3f800000, %fc5, %p2;
	setp.lt.u32 %p1, %r41, %r39; setp.eq.u32 %p2, %r41, %r39; sub.f32 %ft0, %ft9, %ft10; ex2.approx.f32 %ft0, %ft0; mul.f32 %ft0, %ft0, %ft13; mul.f32 %fc6, %fc6, %ft0; selp.f32 %fc6, %fc6, 0f00000000, %p1; selp.f32 %fc6, 0f3f800000, %fc6, %p2;
	setp.lt.u32 %p1, %r42, %r39; setp.eq.u32 %p2, %r42, %r39; sub.f32 %ft0, %ft9, %ft11; ex2.approx.f32 %ft0, %ft0; mul.f32 %ft0, %ft0, %ft13; mul.f32 %fc7, %fc7, %ft0; selp.f32 %fc7, %fc7, 0f00000000, %p1; selp.f32 %fc7, 0f3f800000, %fc7, %p2;
	st.shared.f32 [%r36 + 32], %fc4; st.shared.f32 [%r36 + 36], %fc5; st.shared.f32 [%r36 + 1184], %fc6; st.shared.f32 [%r36 + 1188], %fc7;

LO_kk_done:
	bar.sync 0;
	// Invert 16x16 diagonal blocks of sm_T (warps 0,1)
	setp.lt.u32 %p1, %r8, 2; @!%p1 bra LO_inv16_done;
	shl.b32 %r32, %r8, 4; mov.u32 %r33, 1;
LO_inv16_i:
	setp.ge.u32 %p2, %r33, 16; @%p2 bra LO_inv16_done;
	setp.lt.u32 %p3, %r9, %r33; @!%p3 bra LO_inv16_sync;
	add.u32 %r34, %r32, %r33; add.u32 %r35, %r32, %r9;
	mov.f32 %ft0, 0f00000000;
	mad.lo.u32 %r36, %r34, 144, %r19; shl.b32 %r37, %r35, 2; add.u32 %r38, %r36, %r37;
	mad.lo.u32 %r39, %r35, 144, %r19; add.u32 %r39, %r39, %r37;
	mov.u32 %r40, %r9;
LO_inv16_m:
	setp.ge.u32 %p4, %r40, %r33; @%p4 bra LO_inv16_st;
	ld.shared.f32 %ft1, [%r38]; ld.shared.f32 %ft2, [%r39]; fma.rn.f32 %ft0, %ft1, %ft2, %ft0;
	add.u32 %r38, %r38, 4; add.u32 %r39, %r39, 144; add.u32 %r40, %r40, 1; bra LO_inv16_m;
LO_inv16_st:
	neg.f32 %ft0, %ft0; add.u32 %r38, %r36, %r37; st.shared.f32 [%r38], %ft0;
LO_inv16_sync:
	bar.warp.sync 0xffffffff; add.u32 %r33, %r33, 1; bra LO_inv16_i;
LO_inv16_done:
	bar.sync 0;

	// T10 = -T11 @ L10 @ T00 (uses sm_B[0..2303] as 16x16 temp)
	setp.lt.u32 %p1, %r8, 2; @!%p1 bra LO_t10_s1;
	mov.f32 %fc0, 0f00000000; mov.f32 %fc1, 0f00000000; mov.f32 %fc2, 0f00000000; mov.f32 %fc3, 0f00000000;
	mov.u32 %r32, 16; shl.b32 %r33, %r8, 3;
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19; add.u32 %r37, %r13, 16; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152]; ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	add.u32 %r36, %r13, 16; mad.lo.u32 %r36, %r36, 144, %r19; add.u32 %r37, %r33, %r12; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft4, [%r36 + 0]; ld.shared.f32 %ft5, [%r36 + 576]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19; add.u32 %r37, %r13, 24; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152]; ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	add.u32 %r36, %r13, 24; mad.lo.u32 %r36, %r36, 144, %r19; add.u32 %r37, %r33, %r12; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft4, [%r36 + 0]; ld.shared.f32 %ft5, [%r36 + 576]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	neg.f32 %fc0, %fc0; neg.f32 %fc1, %fc1; neg.f32 %fc2, %fc2; neg.f32 %fc3, %fc3;
	mad.lo.u32 %r36, %r12, 144, %r17; shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, %r33; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	st.shared.f32 [%r36 + 0], %fc0; st.shared.f32 [%r36 + 4], %fc1; st.shared.f32 [%r36 + 1152], %fc2; st.shared.f32 [%r36 + 1156], %fc3;
LO_t10_s1:
	bar.sync 0;
	setp.lt.u32 %p1, %r8, 2; @!%p1 bra LO_t10_s2;
	mov.f32 %fc0, 0f00000000; mov.f32 %fc1, 0f00000000; mov.f32 %fc2, 0f00000000; mov.f32 %fc3, 0f00000000;
	shl.b32 %r33, %r8, 3;
	mad.lo.u32 %r36, %r12, 144, %r17; shl.b32 %r37, %r13, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152]; ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	mad.lo.u32 %r36, %r13, 144, %r19; add.u32 %r37, %r33, %r12; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft4, [%r36 + 0]; ld.shared.f32 %ft5, [%r36 + 576]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	mad.lo.u32 %r36, %r12, 144, %r17; add.u32 %r37, %r13, 8; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152]; ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	add.u32 %r36, %r13, 8; mad.lo.u32 %r36, %r36, 144, %r19; add.u32 %r37, %r33, %r12; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft4, [%r36 + 0]; ld.shared.f32 %ft5, [%r36 + 576]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	add.u32 %r36, %r12, 16; mad.lo.u32 %r36, %r36, 144, %r19; shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, %r33; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	st.shared.f32 [%r36 + 0], %fc0; st.shared.f32 [%r36 + 4], %fc1; st.shared.f32 [%r36 + 1152], %fc2; st.shared.f32 [%r36 + 1156], %fc3;
LO_t10_s2:
	bar.sync 0;

	// A_v = T @ (V * beta) in TWO 64-col passes (vectorized ld.global.nc.v4.f32 + st.shared.v4.f32!)
	ld.param.u64 %rd9, [p_av]; shl.b32 %r44, %r15, 12; mul.wide.u32 %rd10, %r44, 4; add.u64 %rd9, %rd9, %rd10;
	shl.b32 %r23, %r1, 1; shl.b32 %r24, %r5, 7; add.u32 %r23, %r23, %r24; // v_col0 = 2*qklen + hv*128
	shr.u32 %r25, %r7, 4; // v_row0 = tid >> 4 (0..7)
	and.b32 %r26, %r7, 15; shl.b32 %r26, %r26, 2; // v_col_in64 = (tid & 15) * 4 (0..60)
	mul.wide.u32 %rd12, %r0, 32; // 8 * convc * 4 B
	mov.u32 %r27, 0; // pass = 0 (cols 0..63), 1 (cols 64..127)
LO_av_pass:
	shl.b32 %r28, %r27, 6; // col_base = 0 or 64
	add.u32 %r29, %r23, %r28; add.u32 %r29, %r29, %r26;
	add.u32 %r30, %r31, %r25;
	mad.lo.u32 %r34, %r30, %r0, %r29; mul.wide.u32 %rd11, %r34, 4; add.u64 %rd11, %rd2, %rd11;
	mad.lo.u32 %r36, %r25, 272, %r17; shl.b32 %r37, %r26, 2; add.u32 %r36, %r36, %r37;
	mov.u32 %r38, 0;
LO_ldv4:
	add.u32 %r39, %r30, %r38; setp.lt.u32 %p2, %r39, %r4;
	mov.f32 %ft0, 0f00000000; mov.f32 %ft1, 0f00000000; mov.f32 %ft2, 0f00000000; mov.f32 %ft3, 0f00000000;
	@%p2 ld.global.nc.v4.f32 {%ft0, %ft1, %ft2, %ft3}, [%rd11];
	add.u32 %r40, %r25, %r38; shl.b32 %r40, %r40, 2; add.u32 %r40, %r21, %r40;
	ld.shared.f32 %ft4, [%r40 + 128];
	mul.f32 %ft0, %ft0, %ft4; mul.f32 %ft1, %ft1, %ft4; mul.f32 %ft2, %ft2, %ft4; mul.f32 %ft3, %ft3, %ft4;
	st.shared.v4.f32 [%r36], {%ft0, %ft1, %ft2, %ft3};
	add.u64 %rd11, %rd11, %rd12; add.u32 %r36, %r36, 2176; add.u32 %r38, %r38, 8;
	setp.lt.u32 %p1, %r38, 32; @%p1 bra LO_ldv4;
	bar.sync 0;

	// Compute 32x64 tile: row_half=r10 (16 rows), col_half=r11 (32 cols = 4 x m16n8k8)
	shl.b32 %r32, %r10, 4;
	shl.b32 %r33, %r11, 5; // 0 or 32 inside sm_B[32 x 68]
	mov.f32 %fc0, 0f00000000; mov.f32 %fc1, 0f00000000; mov.f32 %fc2, 0f00000000; mov.f32 %fc3, 0f00000000;
	mov.f32 %fc4, 0f00000000; mov.f32 %fc5, 0f00000000; mov.f32 %fc6, 0f00000000; mov.f32 %fc7, 0f00000000;
	mov.f32 %fc8, 0f00000000; mov.f32 %fc9, 0f00000000; mov.f32 %fc10, 0f00000000; mov.f32 %fc11, 0f00000000;
	mov.f32 %fc12, 0f00000000; mov.f32 %fc13, 0f00000000; mov.f32 %fc14, 0f00000000; mov.f32 %fc15, 0f00000000;
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19; shl.b32 %r37, %r13, 2; add.u32 %r36, %r36, %r37;
	mad.lo.u32 %r41, %r13, 272, %r17; add.u32 %r37, %r33, %r12; shl.b32 %r37, %r37, 2; add.u32 %r41, %r41, %r37;
	mov.u32 %r38, 0;
LO_av_k:
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152];
	ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	ld.shared.f32 %ft4, [%r41 + 0];  ld.shared.f32 %ft5, [%r41 + 1088]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r41 + 32]; ld.shared.f32 %ft5, [%r41 + 1120]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r41 + 64]; ld.shared.f32 %ft5, [%r41 + 1152]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r41 + 96]; ld.shared.f32 %ft5, [%r41 + 1184]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	add.u32 %r36, %r36, 32; add.u32 %r41, %r41, 2176; add.u32 %r38, %r38, 8;
	setp.lt.u32 %p1, %r38, 32; @%p1 bra LO_av_k;

	add.u32 %r34, %r32, %r12; shl.b32 %r34, %r34, 7;
	add.u32 %r34, %r34, %r28; add.u32 %r34, %r34, %r33; shl.b32 %r35, %r13, 1; add.u32 %r34, %r34, %r35;
	mul.wide.u32 %rd10, %r34, 4; add.u64 %rd10, %rd9, %rd10;
	st.global.v2.f32 [%rd10 + 0], {%fc0, %fc1};   st.global.v2.f32 [%rd10 + 4096], {%fc2, %fc3};
	st.global.v2.f32 [%rd10 + 32], {%fc4, %fc5};  st.global.v2.f32 [%rd10 + 4128], {%fc6, %fc7};
	st.global.v2.f32 [%rd10 + 64], {%fc8, %fc9};  st.global.v2.f32 [%rd10 + 4160], {%fc10, %fc11};
	st.global.v2.f32 [%rd10 + 96], {%fc12, %fc13}; st.global.v2.f32 [%rd10 + 4192], {%fc14, %fc15};
	bar.sync 0;
	add.u32 %r27, %r27, 1; setp.lt.u32 %p1, %r27, 2; @%p1 bra LO_av_pass;

	// Scale columns of sm_T by beta * g_cum
	and.b32 %r32, %r7, 31; shl.b32 %r33, %r32, 2; add.u32 %r34, %r21, %r33;
	ld.shared.f32 %ft0, [%r34 + 128]; ld.shared.f32 %ft1, [%r34 + 384]; mul.f32 %ft0, %ft0, %ft1;
	shl.b32 %r35, %r8, 3; mad.lo.u32 %r36, %r35, 144, %r19; add.u32 %r36, %r36, %r33;
	ld.shared.f32 %ft2, [%r36 + 0];    mul.f32 %ft2, %ft2, %ft0; st.shared.f32 [%r36 + 0], %ft2;
	ld.shared.f32 %ft2, [%r36 + 144];  mul.f32 %ft2, %ft2, %ft0; st.shared.f32 [%r36 + 144], %ft2;
	ld.shared.f32 %ft2, [%r36 + 288];  mul.f32 %ft2, %ft2, %ft0; st.shared.f32 [%r36 + 288], %ft2;
	ld.shared.f32 %ft2, [%r36 + 432];  mul.f32 %ft2, %ft2, %ft0; st.shared.f32 [%r36 + 432], %ft2;
	ld.shared.f32 %ft2, [%r36 + 576];  mul.f32 %ft2, %ft2, %ft0; st.shared.f32 [%r36 + 576], %ft2;
	ld.shared.f32 %ft2, [%r36 + 720];  mul.f32 %ft2, %ft2, %ft0; st.shared.f32 [%r36 + 720], %ft2;
	ld.shared.f32 %ft2, [%r36 + 864];  mul.f32 %ft2, %ft2, %ft0; st.shared.f32 [%r36 + 864], %ft2;
	ld.shared.f32 %ft2, [%r36 + 1008]; mul.f32 %ft2, %ft2, %ft0; st.shared.f32 [%r36 + 1008], %ft2;
	bar.sync 0;

	// A_w = T_scaled @ sm_K (2 rolled passes of 32 cols per warp!)
	ld.param.u64 %rd9, [p_aw]; shl.b32 %r44, %r15, 12; mul.wide.u32 %rd10, %r44, 4; add.u64 %rd9, %rd9, %rd10;
	shl.b32 %r32, %r10, 4;
	mov.u32 %r27, 0;
LO_aw_pass:
	shl.b32 %r33, %r11, 6; shl.b32 %r28, %r27, 5; add.u32 %r33, %r33, %r28;
	mov.f32 %fc0, 0f00000000; mov.f32 %fc1, 0f00000000; mov.f32 %fc2, 0f00000000; mov.f32 %fc3, 0f00000000;
	mov.f32 %fc4, 0f00000000; mov.f32 %fc5, 0f00000000; mov.f32 %fc6, 0f00000000; mov.f32 %fc7, 0f00000000;
	mov.f32 %fc8, 0f00000000; mov.f32 %fc9, 0f00000000; mov.f32 %fc10, 0f00000000; mov.f32 %fc11, 0f00000000;
	mov.f32 %fc12, 0f00000000; mov.f32 %fc13, 0f00000000; mov.f32 %fc14, 0f00000000; mov.f32 %fc15, 0f00000000;
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19; shl.b32 %r37, %r13, 2; add.u32 %r36, %r36, %r37;
	mad.lo.u32 %r41, %r13, 528, %r16; add.u32 %r37, %r33, %r12; shl.b32 %r37, %r37, 2; add.u32 %r41, %r41, %r37;
	mov.u32 %r38, 0;
LO_aw_k:
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152];
	ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	ld.shared.f32 %ft4, [%r41 + 0];  ld.shared.f32 %ft5, [%r41 + 2112]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r41 + 32]; ld.shared.f32 %ft5, [%r41 + 2144]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r41 + 64]; ld.shared.f32 %ft5, [%r41 + 2176]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r41 + 96]; ld.shared.f32 %ft5, [%r41 + 2208]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	add.u32 %r36, %r36, 32; add.u32 %r41, %r41, 4224; add.u32 %r38, %r38, 8;
	setp.lt.u32 %p1, %r38, 32; @%p1 bra LO_aw_k;

	add.u32 %r34, %r32, %r12; shl.b32 %r34, %r34, 7;
	add.u32 %r34, %r34, %r33; shl.b32 %r35, %r13, 1; add.u32 %r34, %r34, %r35;
	mul.wide.u32 %rd10, %r34, 4; add.u64 %rd10, %rd9, %rd10;
	st.global.v2.f32 [%rd10 + 0], {%fc0, %fc1};   st.global.v2.f32 [%rd10 + 4096], {%fc2, %fc3};
	st.global.v2.f32 [%rd10 + 32], {%fc4, %fc5};  st.global.v2.f32 [%rd10 + 4128], {%fc6, %fc7};
	st.global.v2.f32 [%rd10 + 64], {%fc8, %fc9};  st.global.v2.f32 [%rd10 + 4160], {%fc10, %fc11};
	st.global.v2.f32 [%rd10 + 96], {%fc12, %fc13}; st.global.v2.f32 [%rd10 + 4192], {%fc14, %fc15};
	add.u32 %r27, %r27, 1; setp.lt.u32 %p1, %r27, 2; @%p1 bra LO_aw_pass;

LO_done:
	ret;
}

// ============================================================================
// 27. bonsai_gdn_wy_state_tf32_f32(state, q_b, k_b, wy_aw, wy_av, wy_p, wy_g,
//                                  y_b, qk_len, nk, nv, batch)
//     Stage 2 of 2-stage chunkwise WY TF32 Tensor Core GDN prefill (chunk=32).
//     grid = (nv, 4, 1), block = (128, 1, 1); keeps 32x128 S tile in registers.
// ============================================================================
.visible .entry bonsai_gdn_wy_state_tf32_f32(
	.param .u64 p_state,
	.param .u64 p_qb,
	.param .u64 p_kb,
	.param .u64 p_aw,
	.param .u64 p_av,
	.param .u64 p_p,
	.param .u64 p_g,
	.param .u64 p_yb,
	.param .u32 p_qklen,
	.param .u32 p_nk,
	.param .u32 p_nv,
	.param .u32 p_batch
)
{
	.shared .align 16 .f32 sm_A[4224];
	.shared .align 16 .f32 sm_U[1152];
	.shared .align 16 .f32 sm_Y[1152];
	.shared .align 16 .f32 sm_g[64];
	.reg .pred %p<6>;
	.reg .b32 %r<48>;
	.reg .b32 %ra<4>, %rb<2>, %rs<32>;
	.reg .b64 %rd<18>;
	.reg .f32 %fs<32>, %fc<16>, %ft<10>;
	ld.param.u64 %rd0, [p_state];
	ld.param.u64 %rd1, [p_qb];
	ld.param.u64 %rd2, [p_kb];
	ld.param.u64 %rd3, [p_aw];
	ld.param.u64 %rd4, [p_av];
	ld.param.u64 %rd5, [p_p];
	ld.param.u64 %rd6, [p_g];
	ld.param.u64 %rd15, [p_yb];
	ld.param.u32 %r1, [p_qklen];
	ld.param.u32 %r2, [p_nk];
	ld.param.u32 %r3, [p_nv];
	ld.param.u32 %r4, [p_batch];
	mov.u32 %r5, %ctaid.x;
	mov.u32 %r6, %ctaid.y;
	mov.u32 %r7, %tid.x;
	setp.ge.u32 %p0, %r5, %r3; @%p0 bra L_p2_done;
	setp.eq.u32 %p0, %r4, 0; @%p0 bra L_p2_done;
	shr.u32 %r8, %r7, 5; and.b32 %r9, %r7, 31;
	shr.u32 %r10, %r8, 1; and.b32 %r11, %r8, 1;
	shr.u32 %r12, %r9, 2; and.b32 %r13, %r9, 3;
	rem.u32 %r14, %r5, %r2;
	shl.b32 %r15, %r6, 5;
	add.u32 %r16, %r4, 31; shr.u32 %r16, %r16, 5;
	mul.lo.u32 %r17, %r5, %r16;
	mov.u32 %r18, sm_A;
	mov.u32 %r19, sm_U;
	mov.u32 %r20, sm_Y;
	mov.u32 %r21, sm_g;
	shl.b32 %r22, %r10, 4; add.u32 %r22, %r22, %r15; add.u32 %r22, %r22, %r12;
	shl.b32 %r23, %r5, 7; add.u32 %r23, %r23, %r22; shl.b32 %r23, %r23, 7;
	shl.b32 %r24, %r11, 6; shl.b32 %r25, %r13, 1; add.u32 %r23, %r23, %r24; add.u32 %r23, %r23, %r25;
	mul.wide.u32 %rd7, %r23, 4; add.u64 %rd7, %rd0, %rd7; add.u64 %rd8, %rd7, 4096;
	ld.global.v2.f32 {%fs0, %fs1}, [%rd7 + 0];
	ld.global.v2.f32 {%fs2, %fs3}, [%rd8 + 0];
	ld.global.v2.f32 {%fs4, %fs5}, [%rd7 + 32];
	ld.global.v2.f32 {%fs6, %fs7}, [%rd8 + 32];
	ld.global.v2.f32 {%fs8, %fs9}, [%rd7 + 64];
	ld.global.v2.f32 {%fs10, %fs11}, [%rd8 + 64];
	ld.global.v2.f32 {%fs12, %fs13}, [%rd7 + 96];
	ld.global.v2.f32 {%fs14, %fs15}, [%rd8 + 96];
	ld.global.v2.f32 {%fs16, %fs17}, [%rd7 + 128];
	ld.global.v2.f32 {%fs18, %fs19}, [%rd8 + 128];
	ld.global.v2.f32 {%fs20, %fs21}, [%rd7 + 160];
	ld.global.v2.f32 {%fs22, %fs23}, [%rd8 + 160];
	ld.global.v2.f32 {%fs24, %fs25}, [%rd7 + 192];
	ld.global.v2.f32 {%fs26, %fs27}, [%rd8 + 192];
	ld.global.v2.f32 {%fs28, %fs29}, [%rd7 + 224];
	ld.global.v2.f32 {%fs30, %fs31}, [%rd8 + 224];
	shl.b32 %r26, %r12, 2; shr.u32 %r27, %r13, 1; add.u32 %r28, %r26, %r27; add.u32 %r29, %r28, 2;
	and.b32 %r30, %r13, 1; setp.ne.u32 %p5, %r30, 0;
	mov.u32 %r31, 0;
L_p2_chunk:
	setp.ge.u32 %p0, %r31, %r16; @%p0 bra L_p2_store_S;
	shl.b32 %r41, %r31, 5;
	add.u32 %r42, %r17, %r31;
	setp.lt.u32 %p1, %r7, 64;
	@!%p1 bra L_p2_ldq;
	shl.b32 %r32, %r42, 6; add.u32 %r32, %r32, %r7; mul.wide.u32 %rd9, %r32, 4; add.u64 %rd9, %rd6, %rd9;
	ld.global.nc.f32 %ft0, [%rd9]; shl.b32 %r33, %r7, 2; add.u32 %r33, %r21, %r33; st.shared.f32 [%r33], %ft0;
L_p2_ldq:
	and.b32 %r32, %r9, 3; shl.b32 %r32, %r32, 5; shr.u32 %r33, %r9, 2; or.b32 %r32, %r32, %r33;
	shl.b32 %r33, %r14, 7; shl.b32 %r34, %r9, 2; add.u32 %r33, %r33, %r34;
	add.u32 %r39, %r41, %r8; mad.lo.u32 %r34, %r39, %r1, %r33;
	mul.wide.u32 %rd9, %r34, 4; add.u64 %rd10, %rd1, %rd9; mul.wide.u32 %rd12, %r1, 16;
	mad.lo.u32 %r36, %r8, 528, %r18; shl.b32 %r35, %r32, 2; add.u32 %r36, %r36, %r35;
	mov.u32 %r38, 0;
L_p2_ldq_loop:
	setp.ge.u32 %p1, %r38, 32; @%p1 bra L_p2_ldq_end;
	add.u32 %r39, %r41, %r8; add.u32 %r39, %r39, %r38; setp.lt.u32 %p2, %r39, %r4;
	mov.f32 %ft0, 0f00000000; mov.f32 %ft1, 0f00000000; mov.f32 %ft2, 0f00000000; mov.f32 %ft3, 0f00000000;
	@%p2 ld.global.nc.v4.f32 {%ft0, %ft1, %ft2, %ft3}, [%rd10];
	st.shared.f32 [%r36 +  0], %ft0; st.shared.f32 [%r36 + 32], %ft1;
	st.shared.f32 [%r36 + 64], %ft2; st.shared.f32 [%r36 + 96], %ft3;
	add.u64 %rd10, %rd10, %rd12; add.u32 %r36, %r36, 2112; add.u32 %r38, %r38, 4; bra L_p2_ldq_loop;
L_p2_ldq_end:
	// Vectorized av load: 128 threads = 16 t-rows (tid>>3) x 8 v4-cols (tid&7)*4 -> 2 passes.
	and.b32 %r32, %r7, 7; shl.b32 %r32, %r32, 2; // v_off in 0..28 (step 4)
	shr.u32 %r33, %r7, 3;                        // t0 in 0..15
	shl.b32 %r34, %r42, 12; shl.b32 %r35, %r33, 7; add.u32 %r34, %r34, %r35; add.u32 %r34, %r34, %r15; add.u32 %r34, %r34, %r32;
	mul.wide.u32 %rd9, %r34, 4; add.u64 %rd10, %rd4, %rd9;
	ld.global.nc.v4.f32 {%ft0, %ft1, %ft2, %ft3}, [%rd10 + 0];
	ld.global.nc.v4.f32 {%ft4, %ft5, %ft6, %ft7}, [%rd10 + 8192];
	// sm_U[v_off, t] has stride 36 floats = 144 B per v.
	mad.lo.u32 %r36, %r32, 144, %r19; shl.b32 %r37, %r33, 2; add.u32 %r36, %r36, %r37;
	st.shared.f32 [%r36 +   0], %ft0; st.shared.f32 [%r36 +  64], %ft4;
	st.shared.f32 [%r36 + 144], %ft1; st.shared.f32 [%r36 + 208], %ft5;
	st.shared.f32 [%r36 + 288], %ft2; st.shared.f32 [%r36 + 352], %ft6;
	st.shared.f32 [%r36 + 432], %ft3; st.shared.f32 [%r36 + 496], %ft7;
	bar.sync 0;
	mov.f32 %fc0, 0f00000000;
	mov.f32 %fc1, 0f00000000;
	mov.f32 %fc2, 0f00000000;
	mov.f32 %fc3, 0f00000000;
	mov.f32 %fc4, 0f00000000;
	mov.f32 %fc5, 0f00000000;
	mov.f32 %fc6, 0f00000000;
	mov.f32 %fc7, 0f00000000;
	mov.f32 %fc8, 0f00000000;
	mov.f32 %fc9, 0f00000000;
	mov.f32 %fc10, 0f00000000;
	mov.f32 %fc11, 0f00000000;
	mov.f32 %fc12, 0f00000000;
	mov.f32 %fc13, 0f00000000;
	mov.f32 %fc14, 0f00000000;
	mov.f32 %fc15, 0f00000000;
	shl.b32 %r32, %r11, 6; mad.lo.u32 %r44, %r12, 528, %r18; add.u32 %r45, %r32, %r13; shl.b32 %r45, %r45, 2; add.u32 %r44, %r44, %r45;
	shfl.sync.idx.b32 %ft0, %fs0, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft1, %fs1, %r28, 31, 0xffffffff; selp.f32 %ft0, %ft1, %ft0, %p5;
	shfl.sync.idx.b32 %ft2, %fs2, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft3, %fs3, %r28, 31, 0xffffffff; selp.f32 %ft2, %ft3, %ft2, %p5;
	shfl.sync.idx.b32 %ft4, %fs0, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft5, %fs1, %r29, 31, 0xffffffff; selp.f32 %ft4, %ft5, %ft4, %p5;
	shfl.sync.idx.b32 %ft6, %fs2, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft7, %fs3, %r29, 31, 0xffffffff; selp.f32 %ft6, %ft7, %ft6, %p5;
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft2; cvt.rna.tf32.f32 %ra2, %ft4; cvt.rna.tf32.f32 %ra3, %ft6;
	mov.b32 %rs0, %ra0; mov.b32 %rs1, %ra1; mov.b32 %rs2, %ra2; mov.b32 %rs3, %ra3;
	ld.shared.f32 %ft4, [%r44 + 0]; ld.shared.f32 %ft5, [%r44 + 16];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4224]; ld.shared.f32 %ft5, [%r44 + 4240];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8448]; ld.shared.f32 %ft5, [%r44 + 8464];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12672]; ld.shared.f32 %ft5, [%r44 + 12688];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	shfl.sync.idx.b32 %ft0, %fs4, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft1, %fs5, %r28, 31, 0xffffffff; selp.f32 %ft0, %ft1, %ft0, %p5;
	shfl.sync.idx.b32 %ft2, %fs6, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft3, %fs7, %r28, 31, 0xffffffff; selp.f32 %ft2, %ft3, %ft2, %p5;
	shfl.sync.idx.b32 %ft4, %fs4, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft5, %fs5, %r29, 31, 0xffffffff; selp.f32 %ft4, %ft5, %ft4, %p5;
	shfl.sync.idx.b32 %ft6, %fs6, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft7, %fs7, %r29, 31, 0xffffffff; selp.f32 %ft6, %ft7, %ft6, %p5;
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft2; cvt.rna.tf32.f32 %ra2, %ft4; cvt.rna.tf32.f32 %ra3, %ft6;
	mov.b32 %rs4, %ra0; mov.b32 %rs5, %ra1; mov.b32 %rs6, %ra2; mov.b32 %rs7, %ra3;
	ld.shared.f32 %ft4, [%r44 + 32]; ld.shared.f32 %ft5, [%r44 + 48];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4256]; ld.shared.f32 %ft5, [%r44 + 4272];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8480]; ld.shared.f32 %ft5, [%r44 + 8496];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12704]; ld.shared.f32 %ft5, [%r44 + 12720];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	shfl.sync.idx.b32 %ft0, %fs8, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft1, %fs9, %r28, 31, 0xffffffff; selp.f32 %ft0, %ft1, %ft0, %p5;
	shfl.sync.idx.b32 %ft2, %fs10, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft3, %fs11, %r28, 31, 0xffffffff; selp.f32 %ft2, %ft3, %ft2, %p5;
	shfl.sync.idx.b32 %ft4, %fs8, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft5, %fs9, %r29, 31, 0xffffffff; selp.f32 %ft4, %ft5, %ft4, %p5;
	shfl.sync.idx.b32 %ft6, %fs10, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft7, %fs11, %r29, 31, 0xffffffff; selp.f32 %ft6, %ft7, %ft6, %p5;
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft2; cvt.rna.tf32.f32 %ra2, %ft4; cvt.rna.tf32.f32 %ra3, %ft6;
	mov.b32 %rs8, %ra0; mov.b32 %rs9, %ra1; mov.b32 %rs10, %ra2; mov.b32 %rs11, %ra3;
	ld.shared.f32 %ft4, [%r44 + 64]; ld.shared.f32 %ft5, [%r44 + 80];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4288]; ld.shared.f32 %ft5, [%r44 + 4304];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8512]; ld.shared.f32 %ft5, [%r44 + 8528];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12736]; ld.shared.f32 %ft5, [%r44 + 12752];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	shfl.sync.idx.b32 %ft0, %fs12, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft1, %fs13, %r28, 31, 0xffffffff; selp.f32 %ft0, %ft1, %ft0, %p5;
	shfl.sync.idx.b32 %ft2, %fs14, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft3, %fs15, %r28, 31, 0xffffffff; selp.f32 %ft2, %ft3, %ft2, %p5;
	shfl.sync.idx.b32 %ft4, %fs12, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft5, %fs13, %r29, 31, 0xffffffff; selp.f32 %ft4, %ft5, %ft4, %p5;
	shfl.sync.idx.b32 %ft6, %fs14, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft7, %fs15, %r29, 31, 0xffffffff; selp.f32 %ft6, %ft7, %ft6, %p5;
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft2; cvt.rna.tf32.f32 %ra2, %ft4; cvt.rna.tf32.f32 %ra3, %ft6;
	mov.b32 %rs12, %ra0; mov.b32 %rs13, %ra1; mov.b32 %rs14, %ra2; mov.b32 %rs15, %ra3;
	ld.shared.f32 %ft4, [%r44 + 96]; ld.shared.f32 %ft5, [%r44 + 112];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4320]; ld.shared.f32 %ft5, [%r44 + 4336];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8544]; ld.shared.f32 %ft5, [%r44 + 8560];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12768]; ld.shared.f32 %ft5, [%r44 + 12784];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	shfl.sync.idx.b32 %ft0, %fs16, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft1, %fs17, %r28, 31, 0xffffffff; selp.f32 %ft0, %ft1, %ft0, %p5;
	shfl.sync.idx.b32 %ft2, %fs18, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft3, %fs19, %r28, 31, 0xffffffff; selp.f32 %ft2, %ft3, %ft2, %p5;
	shfl.sync.idx.b32 %ft4, %fs16, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft5, %fs17, %r29, 31, 0xffffffff; selp.f32 %ft4, %ft5, %ft4, %p5;
	shfl.sync.idx.b32 %ft6, %fs18, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft7, %fs19, %r29, 31, 0xffffffff; selp.f32 %ft6, %ft7, %ft6, %p5;
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft2; cvt.rna.tf32.f32 %ra2, %ft4; cvt.rna.tf32.f32 %ra3, %ft6;
	mov.b32 %rs16, %ra0; mov.b32 %rs17, %ra1; mov.b32 %rs18, %ra2; mov.b32 %rs19, %ra3;
	ld.shared.f32 %ft4, [%r44 + 128]; ld.shared.f32 %ft5, [%r44 + 144];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4352]; ld.shared.f32 %ft5, [%r44 + 4368];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8576]; ld.shared.f32 %ft5, [%r44 + 8592];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12800]; ld.shared.f32 %ft5, [%r44 + 12816];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	shfl.sync.idx.b32 %ft0, %fs20, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft1, %fs21, %r28, 31, 0xffffffff; selp.f32 %ft0, %ft1, %ft0, %p5;
	shfl.sync.idx.b32 %ft2, %fs22, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft3, %fs23, %r28, 31, 0xffffffff; selp.f32 %ft2, %ft3, %ft2, %p5;
	shfl.sync.idx.b32 %ft4, %fs20, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft5, %fs21, %r29, 31, 0xffffffff; selp.f32 %ft4, %ft5, %ft4, %p5;
	shfl.sync.idx.b32 %ft6, %fs22, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft7, %fs23, %r29, 31, 0xffffffff; selp.f32 %ft6, %ft7, %ft6, %p5;
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft2; cvt.rna.tf32.f32 %ra2, %ft4; cvt.rna.tf32.f32 %ra3, %ft6;
	mov.b32 %rs20, %ra0; mov.b32 %rs21, %ra1; mov.b32 %rs22, %ra2; mov.b32 %rs23, %ra3;
	ld.shared.f32 %ft4, [%r44 + 160]; ld.shared.f32 %ft5, [%r44 + 176];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4384]; ld.shared.f32 %ft5, [%r44 + 4400];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8608]; ld.shared.f32 %ft5, [%r44 + 8624];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12832]; ld.shared.f32 %ft5, [%r44 + 12848];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	shfl.sync.idx.b32 %ft0, %fs24, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft1, %fs25, %r28, 31, 0xffffffff; selp.f32 %ft0, %ft1, %ft0, %p5;
	shfl.sync.idx.b32 %ft2, %fs26, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft3, %fs27, %r28, 31, 0xffffffff; selp.f32 %ft2, %ft3, %ft2, %p5;
	shfl.sync.idx.b32 %ft4, %fs24, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft5, %fs25, %r29, 31, 0xffffffff; selp.f32 %ft4, %ft5, %ft4, %p5;
	shfl.sync.idx.b32 %ft6, %fs26, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft7, %fs27, %r29, 31, 0xffffffff; selp.f32 %ft6, %ft7, %ft6, %p5;
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft2; cvt.rna.tf32.f32 %ra2, %ft4; cvt.rna.tf32.f32 %ra3, %ft6;
	mov.b32 %rs24, %ra0; mov.b32 %rs25, %ra1; mov.b32 %rs26, %ra2; mov.b32 %rs27, %ra3;
	ld.shared.f32 %ft4, [%r44 + 192]; ld.shared.f32 %ft5, [%r44 + 208];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4416]; ld.shared.f32 %ft5, [%r44 + 4432];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8640]; ld.shared.f32 %ft5, [%r44 + 8656];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12864]; ld.shared.f32 %ft5, [%r44 + 12880];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	shfl.sync.idx.b32 %ft0, %fs28, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft1, %fs29, %r28, 31, 0xffffffff; selp.f32 %ft0, %ft1, %ft0, %p5;
	shfl.sync.idx.b32 %ft2, %fs30, %r28, 31, 0xffffffff; shfl.sync.idx.b32 %ft3, %fs31, %r28, 31, 0xffffffff; selp.f32 %ft2, %ft3, %ft2, %p5;
	shfl.sync.idx.b32 %ft4, %fs28, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft5, %fs29, %r29, 31, 0xffffffff; selp.f32 %ft4, %ft5, %ft4, %p5;
	shfl.sync.idx.b32 %ft6, %fs30, %r29, 31, 0xffffffff; shfl.sync.idx.b32 %ft7, %fs31, %r29, 31, 0xffffffff; selp.f32 %ft6, %ft7, %ft6, %p5;
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft2; cvt.rna.tf32.f32 %ra2, %ft4; cvt.rna.tf32.f32 %ra3, %ft6;
	mov.b32 %rs28, %ra0; mov.b32 %rs29, %ra1; mov.b32 %rs30, %ra2; mov.b32 %rs31, %ra3;
	ld.shared.f32 %ft4, [%r44 + 224]; ld.shared.f32 %ft5, [%r44 + 240];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4448]; ld.shared.f32 %ft5, [%r44 + 4464];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8672]; ld.shared.f32 %ft5, [%r44 + 8688];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12896]; ld.shared.f32 %ft5, [%r44 + 12912];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	shl.b32 %r32, %r10, 4; setp.eq.u32 %p1, %r11, 0; @!%p1 bra L_p2_y0_w1;
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r20;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 0; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	st.shared.v2.f32 [%r36 + 0], {%fc0, %fc1}; st.shared.v2.f32 [%r36 + 1152], {%fc2, %fc3};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r20;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 8; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	st.shared.v2.f32 [%r36 + 0], {%fc4, %fc5}; st.shared.v2.f32 [%r36 + 1152], {%fc6, %fc7};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r20;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 16; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	st.shared.v2.f32 [%r36 + 0], {%fc8, %fc9}; st.shared.v2.f32 [%r36 + 1152], {%fc10, %fc11};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r20;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 24; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	st.shared.v2.f32 [%r36 + 0], {%fc12, %fc13}; st.shared.v2.f32 [%r36 + 1152], {%fc14, %fc15};
L_p2_y0_w1:
	bar.sync 0;
	setp.eq.u32 %p1, %r11, 1; @!%p1 bra L_p2_y0_done;
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r20;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 0; shl.b32 %r38, %r37, 2;
	add.u32 %r39, %r21, %r38; ld.shared.f32 %ft6, [%r39 + 0]; ld.shared.f32 %ft7, [%r39 + 4];
	add.u32 %r36, %r36, %r38;
	ld.shared.v2.f32 {%ft0, %ft1}, [%r36 + 0]; add.f32 %ft0, %ft0, %fc0; add.f32 %ft1, %ft1, %fc1; mul.f32 %ft0, %ft0, %ft6; mul.f32 %ft1, %ft1, %ft7; st.shared.v2.f32 [%r36 + 0], {%ft0, %ft1};
	ld.shared.v2.f32 {%ft2, %ft3}, [%r36 + 1152]; add.f32 %ft2, %ft2, %fc2; add.f32 %ft3, %ft3, %fc3; mul.f32 %ft2, %ft2, %ft6; mul.f32 %ft3, %ft3, %ft7; st.shared.v2.f32 [%r36 + 1152], {%ft2, %ft3};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r20;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 8; shl.b32 %r38, %r37, 2;
	add.u32 %r39, %r21, %r38; ld.shared.f32 %ft6, [%r39 + 0]; ld.shared.f32 %ft7, [%r39 + 4];
	add.u32 %r36, %r36, %r38;
	ld.shared.v2.f32 {%ft0, %ft1}, [%r36 + 0]; add.f32 %ft0, %ft0, %fc4; add.f32 %ft1, %ft1, %fc5; mul.f32 %ft0, %ft0, %ft6; mul.f32 %ft1, %ft1, %ft7; st.shared.v2.f32 [%r36 + 0], {%ft0, %ft1};
	ld.shared.v2.f32 {%ft2, %ft3}, [%r36 + 1152]; add.f32 %ft2, %ft2, %fc6; add.f32 %ft3, %ft3, %fc7; mul.f32 %ft2, %ft2, %ft6; mul.f32 %ft3, %ft3, %ft7; st.shared.v2.f32 [%r36 + 1152], {%ft2, %ft3};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r20;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 16; shl.b32 %r38, %r37, 2;
	add.u32 %r39, %r21, %r38; ld.shared.f32 %ft6, [%r39 + 0]; ld.shared.f32 %ft7, [%r39 + 4];
	add.u32 %r36, %r36, %r38;
	ld.shared.v2.f32 {%ft0, %ft1}, [%r36 + 0]; add.f32 %ft0, %ft0, %fc8; add.f32 %ft1, %ft1, %fc9; mul.f32 %ft0, %ft0, %ft6; mul.f32 %ft1, %ft1, %ft7; st.shared.v2.f32 [%r36 + 0], {%ft0, %ft1};
	ld.shared.v2.f32 {%ft2, %ft3}, [%r36 + 1152]; add.f32 %ft2, %ft2, %fc10; add.f32 %ft3, %ft3, %fc11; mul.f32 %ft2, %ft2, %ft6; mul.f32 %ft3, %ft3, %ft7; st.shared.v2.f32 [%r36 + 1152], {%ft2, %ft3};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r20;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 24; shl.b32 %r38, %r37, 2;
	add.u32 %r39, %r21, %r38; ld.shared.f32 %ft6, [%r39 + 0]; ld.shared.f32 %ft7, [%r39 + 4];
	add.u32 %r36, %r36, %r38;
	ld.shared.v2.f32 {%ft0, %ft1}, [%r36 + 0]; add.f32 %ft0, %ft0, %fc12; add.f32 %ft1, %ft1, %fc13; mul.f32 %ft0, %ft0, %ft6; mul.f32 %ft1, %ft1, %ft7; st.shared.v2.f32 [%r36 + 0], {%ft0, %ft1};
	ld.shared.v2.f32 {%ft2, %ft3}, [%r36 + 1152]; add.f32 %ft2, %ft2, %fc14; add.f32 %ft3, %ft3, %fc15; mul.f32 %ft2, %ft2, %ft6; mul.f32 %ft3, %ft3, %ft7; st.shared.v2.f32 [%r36 + 1152], {%ft2, %ft3};
L_p2_y0_done:
	bar.sync 0;
	and.b32 %r32, %r7, 31; shl.b32 %r32, %r32, 2;
	shr.u32 %r33, %r7, 5;
	shl.b32 %r34, %r42, 12; shl.b32 %r35, %r33, 7; add.u32 %r34, %r34, %r35; add.u32 %r34, %r34, %r32;
	mul.wide.u32 %rd9, %r34, 4; add.u64 %rd10, %rd3, %rd9;
	mad.lo.u32 %r36, %r33, 528, %r18; shl.b32 %r37, %r32, 2; add.u32 %r36, %r36, %r37;
	ld.global.nc.v4.f32 {%ft0,%ft1,%ft2,%ft3}, [%rd10 + 0];
	st.shared.v4.f32 [%r36 + 0], {%ft0,%ft1,%ft2,%ft3};
	ld.global.nc.v4.f32 {%ft0,%ft1,%ft2,%ft3}, [%rd10 + 2048];
	st.shared.v4.f32 [%r36 + 2112], {%ft0,%ft1,%ft2,%ft3};
	ld.global.nc.v4.f32 {%ft0,%ft1,%ft2,%ft3}, [%rd10 + 4096];
	st.shared.v4.f32 [%r36 + 4224], {%ft0,%ft1,%ft2,%ft3};
	ld.global.nc.v4.f32 {%ft0,%ft1,%ft2,%ft3}, [%rd10 + 6144];
	st.shared.v4.f32 [%r36 + 6336], {%ft0,%ft1,%ft2,%ft3};
	ld.global.nc.v4.f32 {%ft0,%ft1,%ft2,%ft3}, [%rd10 + 8192];
	st.shared.v4.f32 [%r36 + 8448], {%ft0,%ft1,%ft2,%ft3};
	ld.global.nc.v4.f32 {%ft0,%ft1,%ft2,%ft3}, [%rd10 + 10240];
	st.shared.v4.f32 [%r36 + 10560], {%ft0,%ft1,%ft2,%ft3};
	ld.global.nc.v4.f32 {%ft0,%ft1,%ft2,%ft3}, [%rd10 + 12288];
	st.shared.v4.f32 [%r36 + 12672], {%ft0,%ft1,%ft2,%ft3};
	ld.global.nc.v4.f32 {%ft0,%ft1,%ft2,%ft3}, [%rd10 + 14336];
	st.shared.v4.f32 [%r36 + 14784], {%ft0,%ft1,%ft2,%ft3};
	bar.sync 0;
	mov.f32 %fc0, 0f00000000;
	mov.f32 %fc1, 0f00000000;
	mov.f32 %fc2, 0f00000000;
	mov.f32 %fc3, 0f00000000;
	mov.f32 %fc4, 0f00000000;
	mov.f32 %fc5, 0f00000000;
	mov.f32 %fc6, 0f00000000;
	mov.f32 %fc7, 0f00000000;
	mov.f32 %fc8, 0f00000000;
	mov.f32 %fc9, 0f00000000;
	mov.f32 %fc10, 0f00000000;
	mov.f32 %fc11, 0f00000000;
	mov.f32 %fc12, 0f00000000;
	mov.f32 %fc13, 0f00000000;
	mov.f32 %fc14, 0f00000000;
	mov.f32 %fc15, 0f00000000;
	shl.b32 %r32, %r11, 6; mad.lo.u32 %r44, %r12, 528, %r18; add.u32 %r45, %r32, %r13; shl.b32 %r45, %r45, 2; add.u32 %r44, %r44, %r45;
	mov.b32 %ra0, %rs0; mov.b32 %ra1, %rs1; mov.b32 %ra2, %rs2; mov.b32 %ra3, %rs3;
	ld.shared.f32 %ft4, [%r44 + 0]; ld.shared.f32 %ft5, [%r44 + 16];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4224]; ld.shared.f32 %ft5, [%r44 + 4240];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8448]; ld.shared.f32 %ft5, [%r44 + 8464];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12672]; ld.shared.f32 %ft5, [%r44 + 12688];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	mov.b32 %ra0, %rs4; mov.b32 %ra1, %rs5; mov.b32 %ra2, %rs6; mov.b32 %ra3, %rs7;
	ld.shared.f32 %ft4, [%r44 + 32]; ld.shared.f32 %ft5, [%r44 + 48];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4256]; ld.shared.f32 %ft5, [%r44 + 4272];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8480]; ld.shared.f32 %ft5, [%r44 + 8496];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12704]; ld.shared.f32 %ft5, [%r44 + 12720];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	mov.b32 %ra0, %rs8; mov.b32 %ra1, %rs9; mov.b32 %ra2, %rs10; mov.b32 %ra3, %rs11;
	ld.shared.f32 %ft4, [%r44 + 64]; ld.shared.f32 %ft5, [%r44 + 80];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4288]; ld.shared.f32 %ft5, [%r44 + 4304];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8512]; ld.shared.f32 %ft5, [%r44 + 8528];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12736]; ld.shared.f32 %ft5, [%r44 + 12752];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	mov.b32 %ra0, %rs12; mov.b32 %ra1, %rs13; mov.b32 %ra2, %rs14; mov.b32 %ra3, %rs15;
	ld.shared.f32 %ft4, [%r44 + 96]; ld.shared.f32 %ft5, [%r44 + 112];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4320]; ld.shared.f32 %ft5, [%r44 + 4336];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8544]; ld.shared.f32 %ft5, [%r44 + 8560];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12768]; ld.shared.f32 %ft5, [%r44 + 12784];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	mov.b32 %ra0, %rs16; mov.b32 %ra1, %rs17; mov.b32 %ra2, %rs18; mov.b32 %ra3, %rs19;
	ld.shared.f32 %ft4, [%r44 + 128]; ld.shared.f32 %ft5, [%r44 + 144];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4352]; ld.shared.f32 %ft5, [%r44 + 4368];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8576]; ld.shared.f32 %ft5, [%r44 + 8592];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12800]; ld.shared.f32 %ft5, [%r44 + 12816];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	mov.b32 %ra0, %rs20; mov.b32 %ra1, %rs21; mov.b32 %ra2, %rs22; mov.b32 %ra3, %rs23;
	ld.shared.f32 %ft4, [%r44 + 160]; ld.shared.f32 %ft5, [%r44 + 176];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4384]; ld.shared.f32 %ft5, [%r44 + 4400];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8608]; ld.shared.f32 %ft5, [%r44 + 8624];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12832]; ld.shared.f32 %ft5, [%r44 + 12848];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	mov.b32 %ra0, %rs24; mov.b32 %ra1, %rs25; mov.b32 %ra2, %rs26; mov.b32 %ra3, %rs27;
	ld.shared.f32 %ft4, [%r44 + 192]; ld.shared.f32 %ft5, [%r44 + 208];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4416]; ld.shared.f32 %ft5, [%r44 + 4432];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8640]; ld.shared.f32 %ft5, [%r44 + 8656];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12864]; ld.shared.f32 %ft5, [%r44 + 12880];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	mov.b32 %ra0, %rs28; mov.b32 %ra1, %rs29; mov.b32 %ra2, %rs30; mov.b32 %ra3, %rs31;
	ld.shared.f32 %ft4, [%r44 + 224]; ld.shared.f32 %ft5, [%r44 + 240];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r44 + 4448]; ld.shared.f32 %ft5, [%r44 + 4464];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	ld.shared.f32 %ft4, [%r44 + 8672]; ld.shared.f32 %ft5, [%r44 + 8688];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc8,%fc9,%fc10,%fc11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc8,%fc9,%fc10,%fc11};
	ld.shared.f32 %ft4, [%r44 + 12896]; ld.shared.f32 %ft5, [%r44 + 12912];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc12,%fc13,%fc14,%fc15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc12,%fc13,%fc14,%fc15};
	shl.b32 %r32, %r10, 4; setp.eq.u32 %p1, %r11, 0; @!%p1 bra L_p2_u_w1;
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 0; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.v2.f32 {%ft0, %ft1}, [%r36 + 0]; sub.f32 %ft0, %ft0, %fc0; sub.f32 %ft1, %ft1, %fc1; st.shared.v2.f32 [%r36 + 0], {%ft0, %ft1};
	ld.shared.v2.f32 {%ft2, %ft3}, [%r36 + 1152]; sub.f32 %ft2, %ft2, %fc2; sub.f32 %ft3, %ft3, %fc3; st.shared.v2.f32 [%r36 + 1152], {%ft2, %ft3};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 8; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.v2.f32 {%ft0, %ft1}, [%r36 + 0]; sub.f32 %ft0, %ft0, %fc4; sub.f32 %ft1, %ft1, %fc5; st.shared.v2.f32 [%r36 + 0], {%ft0, %ft1};
	ld.shared.v2.f32 {%ft2, %ft3}, [%r36 + 1152]; sub.f32 %ft2, %ft2, %fc6; sub.f32 %ft3, %ft3, %fc7; st.shared.v2.f32 [%r36 + 1152], {%ft2, %ft3};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 16; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.v2.f32 {%ft0, %ft1}, [%r36 + 0]; sub.f32 %ft0, %ft0, %fc8; sub.f32 %ft1, %ft1, %fc9; st.shared.v2.f32 [%r36 + 0], {%ft0, %ft1};
	ld.shared.v2.f32 {%ft2, %ft3}, [%r36 + 1152]; sub.f32 %ft2, %ft2, %fc10; sub.f32 %ft3, %ft3, %fc11; st.shared.v2.f32 [%r36 + 1152], {%ft2, %ft3};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 24; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.v2.f32 {%ft0, %ft1}, [%r36 + 0]; sub.f32 %ft0, %ft0, %fc12; sub.f32 %ft1, %ft1, %fc13; st.shared.v2.f32 [%r36 + 0], {%ft0, %ft1};
	ld.shared.v2.f32 {%ft2, %ft3}, [%r36 + 1152]; sub.f32 %ft2, %ft2, %fc14; sub.f32 %ft3, %ft3, %fc15; st.shared.v2.f32 [%r36 + 1152], {%ft2, %ft3};
L_p2_u_w1:
	bar.sync 0;
	setp.eq.u32 %p1, %r11, 1; @!%p1 bra L_p2_u_done;
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 0; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.v2.f32 {%ft0, %ft1}, [%r36 + 0]; sub.f32 %ft0, %ft0, %fc0; sub.f32 %ft1, %ft1, %fc1; st.shared.v2.f32 [%r36 + 0], {%ft0, %ft1};
	ld.shared.v2.f32 {%ft2, %ft3}, [%r36 + 1152]; sub.f32 %ft2, %ft2, %fc2; sub.f32 %ft3, %ft3, %fc3; st.shared.v2.f32 [%r36 + 1152], {%ft2, %ft3};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 8; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.v2.f32 {%ft0, %ft1}, [%r36 + 0]; sub.f32 %ft0, %ft0, %fc4; sub.f32 %ft1, %ft1, %fc5; st.shared.v2.f32 [%r36 + 0], {%ft0, %ft1};
	ld.shared.v2.f32 {%ft2, %ft3}, [%r36 + 1152]; sub.f32 %ft2, %ft2, %fc6; sub.f32 %ft3, %ft3, %fc7; st.shared.v2.f32 [%r36 + 1152], {%ft2, %ft3};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 16; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.v2.f32 {%ft0, %ft1}, [%r36 + 0]; sub.f32 %ft0, %ft0, %fc8; sub.f32 %ft1, %ft1, %fc9; st.shared.v2.f32 [%r36 + 0], {%ft0, %ft1};
	ld.shared.v2.f32 {%ft2, %ft3}, [%r36 + 1152]; sub.f32 %ft2, %ft2, %fc10; sub.f32 %ft3, %ft3, %fc11; st.shared.v2.f32 [%r36 + 1152], {%ft2, %ft3};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, 24; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.v2.f32 {%ft0, %ft1}, [%r36 + 0]; sub.f32 %ft0, %ft0, %fc12; sub.f32 %ft1, %ft1, %fc13; st.shared.v2.f32 [%r36 + 0], {%ft0, %ft1};
	ld.shared.v2.f32 {%ft2, %ft3}, [%r36 + 1152]; sub.f32 %ft2, %ft2, %fc14; sub.f32 %ft3, %ft3, %fc15; st.shared.v2.f32 [%r36 + 1152], {%ft2, %ft3};
L_p2_u_done:
	bar.sync 0;
	and.b32 %r32, %r7, 7; shl.b32 %r32, %r32, 2;
	shr.u32 %r33, %r7, 3;
	shl.b32 %r34, %r42, 10; shl.b32 %r35, %r33, 5; add.u32 %r34, %r34, %r35; add.u32 %r34, %r34, %r32;
	mul.wide.u32 %rd9, %r34, 4; add.u64 %rd10, %rd5, %rd9;
	mad.lo.u32 %r36, %r33, 144, %r18; shl.b32 %r37, %r32, 2; add.u32 %r36, %r36, %r37;
	ld.global.nc.v4.f32 {%ft0,%ft1,%ft2,%ft3}, [%rd10 + 0]; st.shared.v4.f32 [%r36 + 0], {%ft0,%ft1,%ft2,%ft3};
	ld.global.nc.v4.f32 {%ft0,%ft1,%ft2,%ft3}, [%rd10 + 2048]; st.shared.v4.f32 [%r36 + 2304], {%ft0,%ft1,%ft2,%ft3};
	bar.sync 0;
	shl.b32 %r32, %r10, 4; shl.b32 %r33, %r11, 4;
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r20;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, %r33;
	shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %fc0, [%r36 + 0]; ld.shared.f32 %fc1, [%r36 + 4];
	ld.shared.f32 %fc2, [%r36 + 1152]; ld.shared.f32 %fc3, [%r36 + 1156];
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r20;
	shl.b32 %r37, %r13, 1; add.u32 %r37, %r37, %r33;
	add.u32 %r37, %r37, 8;
	shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %fc4, [%r36 + 0]; ld.shared.f32 %fc5, [%r36 + 4];
	ld.shared.f32 %fc6, [%r36 + 1152]; ld.shared.f32 %fc7, [%r36 + 1156];
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19; add.u32 %r37, %r13, 0; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152]; ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	add.u32 %r36, %r33, %r12; mad.lo.u32 %r36, %r36, 144, %r18; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft4, [%r36 + 0]; ld.shared.f32 %ft5, [%r36 + 16]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r36 + 1152]; ld.shared.f32 %ft5, [%r36 + 1168]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19; add.u32 %r37, %r13, 8; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152]; ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	add.u32 %r36, %r33, %r12; mad.lo.u32 %r36, %r36, 144, %r18; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft4, [%r36 + 0]; ld.shared.f32 %ft5, [%r36 + 16]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r36 + 1152]; ld.shared.f32 %ft5, [%r36 + 1168]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19; add.u32 %r37, %r13, 16; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152]; ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	add.u32 %r36, %r33, %r12; mad.lo.u32 %r36, %r36, 144, %r18; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft4, [%r36 + 0]; ld.shared.f32 %ft5, [%r36 + 16]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r36 + 1152]; ld.shared.f32 %ft5, [%r36 + 1168]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19; add.u32 %r37, %r13, 24; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152]; ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	add.u32 %r36, %r33, %r12; mad.lo.u32 %r36, %r36, 144, %r18; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft4, [%r36 + 0]; ld.shared.f32 %ft5, [%r36 + 16]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc0,%fc1,%fc2,%fc3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc0,%fc1,%fc2,%fc3};
	ld.shared.f32 %ft4, [%r36 + 1152]; ld.shared.f32 %ft5, [%r36 + 1168]; cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fc4,%fc5,%fc6,%fc7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fc4,%fc5,%fc6,%fc7};
	shl.b32 %r34, %r3, 7; shl.b32 %r35, %r5, 7; add.u32 %r35, %r35, %r15; add.u32 %r35, %r35, %r32; add.u32 %r35, %r35, %r12;
	shl.b32 %r36, %r13, 1; add.u32 %r36, %r36, %r33;
	add.u32 %r36, %r36, %r41; add.u32 %r37, %r36, 1;
	setp.lt.u32 %p1, %r36, %r4; setp.lt.u32 %p2, %r37, %r4;
	mad.lo.u32 %r38, %r36, %r34, %r35; mul.wide.u32 %rd9, %r38, 4; add.u64 %rd10, %rd15, %rd9;
	@%p1 st.global.f32 [%rd10 + 0], %fc0; @%p1 st.global.f32 [%rd10 + 32], %fc2;
	mul.wide.u32 %rd11, %r34, 4; add.u64 %rd10, %rd10, %rd11;
	@%p2 st.global.f32 [%rd10 + 0], %fc1; @%p2 st.global.f32 [%rd10 + 32], %fc3;
	shl.b32 %r36, %r13, 1; add.u32 %r36, %r36, %r33;
	add.u32 %r36, %r36, 8;
	add.u32 %r36, %r36, %r41; add.u32 %r37, %r36, 1;
	setp.lt.u32 %p1, %r36, %r4; setp.lt.u32 %p2, %r37, %r4;
	mad.lo.u32 %r38, %r36, %r34, %r35; mul.wide.u32 %rd9, %r38, 4; add.u64 %rd10, %rd15, %rd9;
	@%p1 st.global.f32 [%rd10 + 0], %fc4; @%p1 st.global.f32 [%rd10 + 32], %fc6;
	mul.wide.u32 %rd11, %r34, 4; add.u64 %rd10, %rd10, %rd11;
	@%p2 st.global.f32 [%rd10 + 0], %fc5; @%p2 st.global.f32 [%rd10 + 32], %fc7;
	bar.sync 0;
	and.b32 %r32, %r9, 3; shl.b32 %r32, %r32, 5; shr.u32 %r33, %r9, 2; or.b32 %r32, %r32, %r33;
	shl.b32 %r33, %r14, 7; shl.b32 %r34, %r9, 2; add.u32 %r33, %r33, %r34;
	add.u32 %r39, %r41, %r8; mad.lo.u32 %r34, %r39, %r1, %r33;
	mul.wide.u32 %rd9, %r34, 4; add.u64 %rd10, %rd2, %rd9; mul.wide.u32 %rd12, %r1, 16;
	mad.lo.u32 %r36, %r8, 528, %r18; shl.b32 %r35, %r32, 2; add.u32 %r36, %r36, %r35;
	shl.b32 %r40, %r8, 2; add.u32 %r40, %r21, %r40;
	mov.u32 %r38, 0;
L_p2_ldk_loop:
	setp.ge.u32 %p1, %r38, 32; @%p1 bra L_p2_ldk_end;
	add.u32 %r39, %r41, %r8; add.u32 %r39, %r39, %r38; setp.lt.u32 %p2, %r39, %r4;
	mov.f32 %ft0, 0f00000000; mov.f32 %ft1, 0f00000000; mov.f32 %ft2, 0f00000000; mov.f32 %ft3, 0f00000000;
	@%p2 ld.global.nc.v4.f32 {%ft0, %ft1, %ft2, %ft3}, [%rd10];
	ld.shared.f32 %ft4, [%r40 + 128];
	mul.f32 %ft0, %ft0, %ft4; mul.f32 %ft1, %ft1, %ft4; mul.f32 %ft2, %ft2, %ft4; mul.f32 %ft3, %ft3, %ft4;
	st.shared.f32 [%r36 +  0], %ft0; st.shared.f32 [%r36 + 32], %ft1;
	st.shared.f32 [%r36 + 64], %ft2; st.shared.f32 [%r36 + 96], %ft3;
	add.u64 %rd10, %rd10, %rd12; add.u32 %r36, %r36, 2112; add.u32 %r40, %r40, 16; add.u32 %r38, %r38, 4; bra L_p2_ldk_loop;
L_p2_ldk_end:
	ld.shared.f32 %ft9, [%r21 + 124];
	bar.sync 0;
	mul.f32 %fs0, %fs0, %ft9;
	mul.f32 %fs1, %fs1, %ft9;
	mul.f32 %fs2, %fs2, %ft9;
	mul.f32 %fs3, %fs3, %ft9;
	mul.f32 %fs4, %fs4, %ft9;
	mul.f32 %fs5, %fs5, %ft9;
	mul.f32 %fs6, %fs6, %ft9;
	mul.f32 %fs7, %fs7, %ft9;
	mul.f32 %fs8, %fs8, %ft9;
	mul.f32 %fs9, %fs9, %ft9;
	mul.f32 %fs10, %fs10, %ft9;
	mul.f32 %fs11, %fs11, %ft9;
	mul.f32 %fs12, %fs12, %ft9;
	mul.f32 %fs13, %fs13, %ft9;
	mul.f32 %fs14, %fs14, %ft9;
	mul.f32 %fs15, %fs15, %ft9;
	mul.f32 %fs16, %fs16, %ft9;
	mul.f32 %fs17, %fs17, %ft9;
	mul.f32 %fs18, %fs18, %ft9;
	mul.f32 %fs19, %fs19, %ft9;
	mul.f32 %fs20, %fs20, %ft9;
	mul.f32 %fs21, %fs21, %ft9;
	mul.f32 %fs22, %fs22, %ft9;
	mul.f32 %fs23, %fs23, %ft9;
	mul.f32 %fs24, %fs24, %ft9;
	mul.f32 %fs25, %fs25, %ft9;
	mul.f32 %fs26, %fs26, %ft9;
	mul.f32 %fs27, %fs27, %ft9;
	mul.f32 %fs28, %fs28, %ft9;
	mul.f32 %fs29, %fs29, %ft9;
	mul.f32 %fs30, %fs30, %ft9;
	mul.f32 %fs31, %fs31, %ft9;
	shl.b32 %r32, %r10, 4; mad.lo.u32 %r44, %r13, 528, %r18; shl.b32 %r45, %r11, 6; add.u32 %r45, %r45, %r12; shl.b32 %r45, %r45, 2; add.u32 %r44, %r44, %r45;
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19; add.u32 %r37, %r13, 0; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152]; ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	ld.shared.f32 %ft4, [%r44 + 0]; ld.shared.f32 %ft5, [%r44 + 2112];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs0,%fs1,%fs2,%fs3};
	ld.shared.f32 %ft4, [%r44 + 32]; ld.shared.f32 %ft5, [%r44 + 2144];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs4,%fs5,%fs6,%fs7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs4,%fs5,%fs6,%fs7};
	ld.shared.f32 %ft4, [%r44 + 64]; ld.shared.f32 %ft5, [%r44 + 2176];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs8,%fs9,%fs10,%fs11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs8,%fs9,%fs10,%fs11};
	ld.shared.f32 %ft4, [%r44 + 96]; ld.shared.f32 %ft5, [%r44 + 2208];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs12,%fs13,%fs14,%fs15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs12,%fs13,%fs14,%fs15};
	ld.shared.f32 %ft4, [%r44 + 128]; ld.shared.f32 %ft5, [%r44 + 2240];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs16,%fs17,%fs18,%fs19}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs16,%fs17,%fs18,%fs19};
	ld.shared.f32 %ft4, [%r44 + 160]; ld.shared.f32 %ft5, [%r44 + 2272];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs20,%fs21,%fs22,%fs23}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs20,%fs21,%fs22,%fs23};
	ld.shared.f32 %ft4, [%r44 + 192]; ld.shared.f32 %ft5, [%r44 + 2304];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs24,%fs25,%fs26,%fs27}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs24,%fs25,%fs26,%fs27};
	ld.shared.f32 %ft4, [%r44 + 224]; ld.shared.f32 %ft5, [%r44 + 2336];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs28,%fs29,%fs30,%fs31}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs28,%fs29,%fs30,%fs31};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19; add.u32 %r37, %r13, 8; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152]; ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	ld.shared.f32 %ft4, [%r44 + 4224]; ld.shared.f32 %ft5, [%r44 + 6336];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs0,%fs1,%fs2,%fs3};
	ld.shared.f32 %ft4, [%r44 + 4256]; ld.shared.f32 %ft5, [%r44 + 6368];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs4,%fs5,%fs6,%fs7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs4,%fs5,%fs6,%fs7};
	ld.shared.f32 %ft4, [%r44 + 4288]; ld.shared.f32 %ft5, [%r44 + 6400];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs8,%fs9,%fs10,%fs11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs8,%fs9,%fs10,%fs11};
	ld.shared.f32 %ft4, [%r44 + 4320]; ld.shared.f32 %ft5, [%r44 + 6432];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs12,%fs13,%fs14,%fs15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs12,%fs13,%fs14,%fs15};
	ld.shared.f32 %ft4, [%r44 + 4352]; ld.shared.f32 %ft5, [%r44 + 6464];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs16,%fs17,%fs18,%fs19}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs16,%fs17,%fs18,%fs19};
	ld.shared.f32 %ft4, [%r44 + 4384]; ld.shared.f32 %ft5, [%r44 + 6496];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs20,%fs21,%fs22,%fs23}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs20,%fs21,%fs22,%fs23};
	ld.shared.f32 %ft4, [%r44 + 4416]; ld.shared.f32 %ft5, [%r44 + 6528];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs24,%fs25,%fs26,%fs27}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs24,%fs25,%fs26,%fs27};
	ld.shared.f32 %ft4, [%r44 + 4448]; ld.shared.f32 %ft5, [%r44 + 6560];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs28,%fs29,%fs30,%fs31}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs28,%fs29,%fs30,%fs31};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19; add.u32 %r37, %r13, 16; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152]; ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	ld.shared.f32 %ft4, [%r44 + 8448]; ld.shared.f32 %ft5, [%r44 + 10560];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs0,%fs1,%fs2,%fs3};
	ld.shared.f32 %ft4, [%r44 + 8480]; ld.shared.f32 %ft5, [%r44 + 10592];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs4,%fs5,%fs6,%fs7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs4,%fs5,%fs6,%fs7};
	ld.shared.f32 %ft4, [%r44 + 8512]; ld.shared.f32 %ft5, [%r44 + 10624];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs8,%fs9,%fs10,%fs11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs8,%fs9,%fs10,%fs11};
	ld.shared.f32 %ft4, [%r44 + 8544]; ld.shared.f32 %ft5, [%r44 + 10656];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs12,%fs13,%fs14,%fs15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs12,%fs13,%fs14,%fs15};
	ld.shared.f32 %ft4, [%r44 + 8576]; ld.shared.f32 %ft5, [%r44 + 10688];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs16,%fs17,%fs18,%fs19}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs16,%fs17,%fs18,%fs19};
	ld.shared.f32 %ft4, [%r44 + 8608]; ld.shared.f32 %ft5, [%r44 + 10720];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs20,%fs21,%fs22,%fs23}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs20,%fs21,%fs22,%fs23};
	ld.shared.f32 %ft4, [%r44 + 8640]; ld.shared.f32 %ft5, [%r44 + 10752];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs24,%fs25,%fs26,%fs27}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs24,%fs25,%fs26,%fs27};
	ld.shared.f32 %ft4, [%r44 + 8672]; ld.shared.f32 %ft5, [%r44 + 10784];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs28,%fs29,%fs30,%fs31}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs28,%fs29,%fs30,%fs31};
	add.u32 %r36, %r32, %r12; mad.lo.u32 %r36, %r36, 144, %r19; add.u32 %r37, %r13, 24; shl.b32 %r37, %r37, 2; add.u32 %r36, %r36, %r37;
	ld.shared.f32 %ft0, [%r36 + 0]; ld.shared.f32 %ft1, [%r36 + 1152]; ld.shared.f32 %ft2, [%r36 + 16]; ld.shared.f32 %ft3, [%r36 + 1168];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	ld.shared.f32 %ft4, [%r44 + 12672]; ld.shared.f32 %ft5, [%r44 + 14784];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs0,%fs1,%fs2,%fs3};
	ld.shared.f32 %ft4, [%r44 + 12704]; ld.shared.f32 %ft5, [%r44 + 14816];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs4,%fs5,%fs6,%fs7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs4,%fs5,%fs6,%fs7};
	ld.shared.f32 %ft4, [%r44 + 12736]; ld.shared.f32 %ft5, [%r44 + 14848];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs8,%fs9,%fs10,%fs11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs8,%fs9,%fs10,%fs11};
	ld.shared.f32 %ft4, [%r44 + 12768]; ld.shared.f32 %ft5, [%r44 + 14880];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs12,%fs13,%fs14,%fs15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs12,%fs13,%fs14,%fs15};
	ld.shared.f32 %ft4, [%r44 + 12800]; ld.shared.f32 %ft5, [%r44 + 14912];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs16,%fs17,%fs18,%fs19}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs16,%fs17,%fs18,%fs19};
	ld.shared.f32 %ft4, [%r44 + 12832]; ld.shared.f32 %ft5, [%r44 + 14944];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs20,%fs21,%fs22,%fs23}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs20,%fs21,%fs22,%fs23};
	ld.shared.f32 %ft4, [%r44 + 12864]; ld.shared.f32 %ft5, [%r44 + 14976];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs24,%fs25,%fs26,%fs27}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs24,%fs25,%fs26,%fs27};
	ld.shared.f32 %ft4, [%r44 + 12896]; ld.shared.f32 %ft5, [%r44 + 15008];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fs28,%fs29,%fs30,%fs31}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fs28,%fs29,%fs30,%fs31};
	bar.sync 0;
	add.u32 %r31, %r31, 1; bra L_p2_chunk;
L_p2_store_S:
	st.global.v2.f32 [%rd7 + 0], {%fs0, %fs1};
	st.global.v2.f32 [%rd8 + 0], {%fs2, %fs3};
	st.global.v2.f32 [%rd7 + 32], {%fs4, %fs5};
	st.global.v2.f32 [%rd8 + 32], {%fs6, %fs7};
	st.global.v2.f32 [%rd7 + 64], {%fs8, %fs9};
	st.global.v2.f32 [%rd8 + 64], {%fs10, %fs11};
	st.global.v2.f32 [%rd7 + 96], {%fs12, %fs13};
	st.global.v2.f32 [%rd8 + 96], {%fs14, %fs15};
	st.global.v2.f32 [%rd7 + 128], {%fs16, %fs17};
	st.global.v2.f32 [%rd8 + 128], {%fs18, %fs19};
	st.global.v2.f32 [%rd7 + 160], {%fs20, %fs21};
	st.global.v2.f32 [%rd8 + 160], {%fs22, %fs23};
	st.global.v2.f32 [%rd7 + 192], {%fs24, %fs25};
	st.global.v2.f32 [%rd8 + 192], {%fs26, %fs27};
	st.global.v2.f32 [%rd7 + 224], {%fs28, %fs29};
	st.global.v2.f32 [%rd8 + 224], {%fs30, %fs31};
L_p2_done:
	ret;
}

// ============================================================================
// 28. bonsai_gqa_q4_tc_f16pc_f32(q, k_cache_q4, v_cache_q4, part_m, part_l, part_o,
//                                nh, nkv, max_seq, pos_ptr, scale, splits, batch)
//     Grid: (ceil(6*batch/64), splits, nkv), Block: (128, 1, 1) — L2-friendly KV reuse.
//     3-CTA/SM (168 regs, 0 spills, 26112 B smem): 1-register 26-bit packed cp.async
//     descriptors (zero div9/loop in hot path), 1-branch causal fast-path skip,
//     vote-gated log2-space overflow shfl skip, warp-parity Q4_0 unpack, pipelined
//     ldmatrix.x4 / ldmatrix.x4.trans + full-rate mma.f16.f16.f16.f16.
//     Unified across all batches (B = 1..=256) with bitwise batch-invariant splits.
// ============================================================================
.visible .entry bonsai_gqa_q4_tc_f16pc_f32(
	.param .u64 p_q, .param .u64 p_kcache, .param .u64 p_vcache,
	.param .u64 p_pm, .param .u64 p_pl, .param .u64 p_po,
	.param .u32 p_nh, .param .u32 p_nkv, .param .u32 p_maxseq,
	.param .u64 p_pos_ptr, .param .f32 p_scale, .param .u32 p_splits, .param .u32 p_batch
)
	.maxntid 128, 1, 1
	.minnctapersm 3
{
	.shared .align 16 .b8 sm_tc[9216];
	.shared .align 16 .b8 sm_k16[8448];
	.shared .align 16 .b8 sm_v16[8448];
	.reg .b32 %ro<64>;
	.reg .f32 %f<24>;
	.reg .b16 %h<4>;
	.reg .pred %p<14>;
	.reg .b32 %r<174>;
	.reg .b64 %rd<12>;
	ld.param.u64 %rd0, [p_q]; ld.param.u64 %rd1, [p_kcache]; ld.param.u64 %rd2, [p_vcache];
	ld.param.u32 %r0, [p_nh]; ld.param.u32 %r2, [p_maxseq]; ld.param.u64 %rd6, [p_pos_ptr];
	ld.param.f32 %f0, [p_scale]; ld.param.u32 %r3, [p_splits]; ld.param.u32 %r4, [p_batch];
	ld.global.u32 %r5, [%rd6];
	mov.u32 %r7, %ctaid.y; mov.u32 %r9, %tid.x;
	setp.le.u32 %p4, %r4, 10; mov.u32 %r19, %ctaid.x; mov.u32 %r20, %ctaid.z;
	selp.u32 %r6, %r19, %r20, %p4; selp.u32 %r8, %r20, %r19, %p4;
	shr.u32 %r10, %r9, 5; and.b32 %r11, %r9, 31; and.b32 %r12, %r11, 3; shr.u32 %r13, %r11, 2;
	add.u32 %r15, %r5, %r4; mul.lo.u32 %r17, %r7, 32; sub.u32 %r16, %r3, 1; mul.lo.u32 %r16, %r16, 32;
	shl.b32 %r21, %r8, 6; mul.lo.u32 %r22, %r4, 6;
	add.u32 %r19, %r21, 63; sub.u32 %r20, %r22, 1; min.u32 %r19, %r19, %r20; div.u32 %r19, %r19, 6;
	add.u32 %r18, %r5, %r19; add.u32 %r18, %r18, 1; min.u32 %r18, %r18, %r15;
	setp.ge.u32 %p9, %r21, %r22; selp.u32 %r18, 0, %r18, %p9;
	add.u32 %r19, %r21, 64; setp.le.u32 %p11, %r19, %r22;
	shl.b32 %r23, %r10, 4; add.u32 %r23, %r23, %r13; add.u32 %r23, %r23, %r21; setp.lt.u32 %p0, %r23, %r22;
	div.u32 %r24, %r23, 6; rem.u32 %r25, %r23, 6;
	mul.lo.u32 %r27, %r24, %r0; mad.lo.u32 %r27, %r6, 6, %r27; add.u32 %r27, %r27, %r25;
	add.u32 %r28, %r5, %r24; add.u32 %r28, %r28, 1; selp.u32 %r28, %r28, 0, %p0;
	shl.b32 %r29, %r10, 4; add.u32 %r29, %r29, %r13; add.u32 %r29, %r29, 8; add.u32 %r29, %r29, %r21; setp.lt.u32 %p1, %r29, %r22;
	div.u32 %r30, %r29, 6; rem.u32 %r31, %r29, 6;
	mul.lo.u32 %r33, %r30, %r0; mad.lo.u32 %r33, %r6, 6, %r33; add.u32 %r33, %r33, %r31;
	add.u32 %r34, %r5, %r30; add.u32 %r34, %r34, 1; selp.u32 %r34, %r34, 0, %p1;
	mul.f32 %f1, %f0, 0f3fb8aa3b;
	shl.b32 %r19, %r27, 8; shl.b32 %r20, %r12, 2; add.u32 %r19, %r19, %r20; mul.wide.u32 %rd7, %r19, 4; add.u64 %rd10, %rd7, %rd0;
	shl.b32 %r19, %r33, 8; add.u32 %r19, %r19, %r20; mul.wide.u32 %rd7, %r19, 4; add.u64 %rd11, %rd7, %rd0;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+0];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r35, %f3, %f2; cvt.rn.f16x2.f32 %r37, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+0];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r36, %f3, %f2; cvt.rn.f16x2.f32 %r38, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+64];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r39, %f3, %f2; cvt.rn.f16x2.f32 %r41, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+64];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r40, %f3, %f2; cvt.rn.f16x2.f32 %r42, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+128];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r43, %f3, %f2; cvt.rn.f16x2.f32 %r45, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+128];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r44, %f3, %f2; cvt.rn.f16x2.f32 %r46, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+192];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r47, %f3, %f2; cvt.rn.f16x2.f32 %r49, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+192];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r48, %f3, %f2; cvt.rn.f16x2.f32 %r50, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+256];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r51, %f3, %f2; cvt.rn.f16x2.f32 %r53, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+256];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r52, %f3, %f2; cvt.rn.f16x2.f32 %r54, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+320];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r55, %f3, %f2; cvt.rn.f16x2.f32 %r57, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+320];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r56, %f3, %f2; cvt.rn.f16x2.f32 %r58, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+384];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r59, %f3, %f2; cvt.rn.f16x2.f32 %r61, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+384];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r60, %f3, %f2; cvt.rn.f16x2.f32 %r62, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+448];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r63, %f3, %f2; cvt.rn.f16x2.f32 %r65, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+448];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r64, %f3, %f2; cvt.rn.f16x2.f32 %r66, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+512];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r67, %f3, %f2; cvt.rn.f16x2.f32 %r69, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+512];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r68, %f3, %f2; cvt.rn.f16x2.f32 %r70, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+576];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r71, %f3, %f2; cvt.rn.f16x2.f32 %r73, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+576];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r72, %f3, %f2; cvt.rn.f16x2.f32 %r74, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+640];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r75, %f3, %f2; cvt.rn.f16x2.f32 %r77, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+640];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r76, %f3, %f2; cvt.rn.f16x2.f32 %r78, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+704];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r79, %f3, %f2; cvt.rn.f16x2.f32 %r81, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+704];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r80, %f3, %f2; cvt.rn.f16x2.f32 %r82, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+768];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r83, %f3, %f2; cvt.rn.f16x2.f32 %r85, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+768];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r84, %f3, %f2; cvt.rn.f16x2.f32 %r86, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+832];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r87, %f3, %f2; cvt.rn.f16x2.f32 %r89, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+832];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r88, %f3, %f2; cvt.rn.f16x2.f32 %r90, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+896];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r91, %f3, %f2; cvt.rn.f16x2.f32 %r93, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+896];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r92, %f3, %f2; cvt.rn.f16x2.f32 %r94, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+960];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r95, %f3, %f2; cvt.rn.f16x2.f32 %r97, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p1 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd11+960];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r96, %f3, %f2; cvt.rn.f16x2.f32 %r98, %f5, %f4;
	mov.b32 %ro0, 0;
	mov.b32 %ro1, 0;
	mov.b32 %ro2, 0;
	mov.b32 %ro3, 0;
	mov.b32 %ro4, 0;
	mov.b32 %ro5, 0;
	mov.b32 %ro6, 0;
	mov.b32 %ro7, 0;
	mov.b32 %ro8, 0;
	mov.b32 %ro9, 0;
	mov.b32 %ro10, 0;
	mov.b32 %ro11, 0;
	mov.b32 %ro12, 0;
	mov.b32 %ro13, 0;
	mov.b32 %ro14, 0;
	mov.b32 %ro15, 0;
	mov.b32 %ro16, 0;
	mov.b32 %ro17, 0;
	mov.b32 %ro18, 0;
	mov.b32 %ro19, 0;
	mov.b32 %ro20, 0;
	mov.b32 %ro21, 0;
	mov.b32 %ro22, 0;
	mov.b32 %ro23, 0;
	mov.b32 %ro24, 0;
	mov.b32 %ro25, 0;
	mov.b32 %ro26, 0;
	mov.b32 %ro27, 0;
	mov.b32 %ro28, 0;
	mov.b32 %ro29, 0;
	mov.b32 %ro30, 0;
	mov.b32 %ro31, 0;
	mov.b32 %ro32, 0;
	mov.b32 %ro33, 0;
	mov.b32 %ro34, 0;
	mov.b32 %ro35, 0;
	mov.b32 %ro36, 0;
	mov.b32 %ro37, 0;
	mov.b32 %ro38, 0;
	mov.b32 %ro39, 0;
	mov.b32 %ro40, 0;
	mov.b32 %ro41, 0;
	mov.b32 %ro42, 0;
	mov.b32 %ro43, 0;
	mov.b32 %ro44, 0;
	mov.b32 %ro45, 0;
	mov.b32 %ro46, 0;
	mov.b32 %ro47, 0;
	mov.b32 %ro48, 0;
	mov.b32 %ro49, 0;
	mov.b32 %ro50, 0;
	mov.b32 %ro51, 0;
	mov.b32 %ro52, 0;
	mov.b32 %ro53, 0;
	mov.b32 %ro54, 0;
	mov.b32 %ro55, 0;
	mov.b32 %ro56, 0;
	mov.b32 %ro57, 0;
	mov.b32 %ro58, 0;
	mov.b32 %ro59, 0;
	mov.b32 %ro60, 0;
	mov.b32 %ro61, 0;
	mov.b32 %ro62, 0;
	mov.b32 %ro63, 0;
	mov.f32 %f6, 0fff7fffff; mov.f32 %f7, 0fff7fffff; mov.f32 %f8, 0f00000000; mov.f32 %f9, 0f00000000;
	mov.b32 %r99, 0x000F000F; mov.b32 %r100, 0x64006400; mov.b32 %r101, 0x64086408;
	mov.u32 %r102, sm_tc;
	mul.wide.u32 %rd8, %r6, %r2; mul.lo.u64 %rd8, %rd8, 144; add.u64 %rd9, %rd8, %rd2; add.u64 %rd8, %rd8, %rd1;
	mov.u32 %r140, sm_k16; mov.u32 %r141, sm_v16;
	and.b32 %r19, %r9, 15;
	and.b32 %r20, %r10, 1; shl.b32 %r20, %r20, 2;
	shr.u32 %r165, %r11, 4; shl.b32 %r165, %r165, 1; or.b32 %r20, %r20, %r165;
	shr.u32 %r165, %r10, 1; or.b32 %r20, %r20, %r165;
	setp.ge.u32 %p10, %r10, 2;
	mul.lo.u32 %r142, %r19, 144; mad.lo.u32 %r142, %r20, 18, %r142;
	mul.lo.u32 %r19, %r19, 528; shl.b32 %r20, %r20, 6; add.u32 %r19, %r19, %r20;
	add.u32 %r143, %r140, %r19; add.u32 %r144, %r141, %r19;
	and.b32 %r19, %r11, 7; shr.u32 %r20, %r11, 4; shl.b32 %r20, %r20, 3; add.u32 %r19, %r19, %r20;
	shr.u32 %r20, %r11, 3; and.b32 %r20, %r20, 1; shl.b32 %r20, %r20, 4; mad.lo.u32 %r145, %r19, 528, %r140; add.u32 %r145, %r145, %r20;
	and.b32 %r19, %r11, 15; shr.u32 %r20, %r11, 4; shl.b32 %r20, %r20, 4; mad.lo.u32 %r146, %r19, 528, %r141; add.u32 %r146, %r146, %r20;
	mul.hi.u32 %r19, %r9, 0x38e38e39; shr.u32 %r19, %r19, 1;
	mul.lo.u32 %r20, %r19, 9; sub.u32 %r20, %r9, %r20; shl.b32 %r20, %r20, 4; or.b32 %r166, %r19, %r20;
	add.u32 %r19, %r9, 128; setp.ge.u32 %p4, %r19, 144; selp.u32 %r20, 144, 0, %p4; sub.u32 %r20, %r19, %r20;
	mul.hi.u32 %r19, %r20, 0x38e38e39; shr.u32 %r19, %r19, 1;
	mul.lo.u32 %r108, %r19, 9; sub.u32 %r108, %r20, %r108;
	shl.b32 %r19, %r19, 8; or.b32 %r166, %r166, %r19; shl.b32 %r108, %r108, 12; or.b32 %r166, %r166, %r108;
	selp.u32 %r19, 0x01000000, 0, %p4; or.b32 %r166, %r166, %r19;
	add.u32 %r20, %r9, 112; mul.hi.u32 %r19, %r20, 0x38e38e39; shr.u32 %r19, %r19, 1;
	mul.lo.u32 %r108, %r19, 9; sub.u32 %r108, %r20, %r108;
	shl.b32 %r19, %r19, 16; or.b32 %r166, %r166, %r19; shl.b32 %r108, %r108, 20; or.b32 %r166, %r166, %r108;
	setp.lt.u32 %p4, %r9, 32; selp.u32 %r19, 0x02000000, 0, %p4; or.b32 %r166, %r166, %r19;
	sub.u32 %r106, %r18, 1; mov.u32 %r103, %r17; mov.u32 %r104, %r102;
	setp.ge.u32 %p2, %r103, %r18; @%p2 bra L_tc_store;
	shl.b32 %r111, %r9, 4; add.u32 %r111, %r111, %r104;
	and.b32 %r109, %r166, 15; add.u32 %r109, %r109, %r103; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	and.b32 %r108, %r166, 0xF0; mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; add.u64 %rd10, %rd10, %rd8;
	cp.async.cg.shared.global [%r111+0], [%rd10], 16, %r110;
	bfe.u32 %r109, %r166, 8, 4; add.u32 %r109, %r109, %r103; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	bfe.u32 %r108, %r166, 12, 4; shl.b32 %r108, %r108, 4; and.b32 %r107, %r166, 0x01000000; setp.ne.u32 %p4, %r107, 0;
	mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; selp.u64 %rd11, %rd9, %rd8, %p4; add.u64 %rd10, %rd10, %rd11;
	cp.async.cg.shared.global [%r111+2048], [%rd10], 16, %r110;
	and.b32 %r107, %r166, 0x02000000; setp.eq.u32 %p4, %r107, 0; @%p4 bra L_pro_e;
	bfe.u32 %r109, %r166, 16, 4; add.u32 %r109, %r109, %r103; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	bfe.u32 %r108, %r166, 20, 4; shl.b32 %r108, %r108, 4; mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; add.u64 %rd10, %rd10, %rd9;
	cp.async.cg.shared.global [%r111+4096], [%rd10], 16, %r110;
L_pro_e:
	cp.async.commit_group;
L_tc_loop:
	add.u32 %r112, %r103, 16; and.b32 %r19, %r112, 31; setp.eq.u32 %p2, %r19, 0; @%p2 add.u32 %r112, %r112, %r16;
	setp.eq.u32 %p2, %r104, %r102; add.u32 %r105, %r102, 4608; selp.u32 %r105, %r105, %r102, %p2;
	setp.ge.u32 %p2, %r112, %r18; @%p2 bra L_tc_nopf;
	shl.b32 %r111, %r9, 4; add.u32 %r111, %r111, %r105;
	and.b32 %r109, %r166, 15; add.u32 %r109, %r109, %r112; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	and.b32 %r108, %r166, 0xF0; mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; add.u64 %rd10, %rd10, %rd8;
	cp.async.cg.shared.global [%r111+0], [%rd10], 16, %r110;
	bfe.u32 %r109, %r166, 8, 4; add.u32 %r109, %r109, %r112; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	bfe.u32 %r108, %r166, 12, 4; shl.b32 %r108, %r108, 4; and.b32 %r107, %r166, 0x01000000; setp.ne.u32 %p4, %r107, 0;
	mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; selp.u64 %rd11, %rd9, %rd8, %p4; add.u64 %rd10, %rd10, %rd11;
	cp.async.cg.shared.global [%r111+2048], [%rd10], 16, %r110;
	and.b32 %r107, %r166, 0x02000000; setp.eq.u32 %p4, %r107, 0; @%p4 bra L_pf_e;
	bfe.u32 %r109, %r166, 16, 4; add.u32 %r109, %r109, %r112; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	bfe.u32 %r108, %r166, 20, 4; shl.b32 %r108, %r108, 4; mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; add.u64 %rd10, %rd10, %rd9;
	cp.async.cg.shared.global [%r111+4096], [%rd10], 16, %r110;
L_pf_e:
	cp.async.commit_group;
	cp.async.wait_group 1; bra L_tc_ready;
L_tc_nopf:
	cp.async.wait_group 0;
L_tc_ready:
	bar.sync 0;
	add.u32 %r128, %r104, %r142;
	@%p10 bra L_odd_k;
	ld.shared.u32 %r123, [%r128+0]; ld.shared.u32 %r167, [%r128+4]; ld.shared.u32 %r168, [%r128+8]; ld.shared.u32 %r169, [%r128+12]; ld.shared.u32 %r170, [%r128+16];
	prmt.b32 %r120, %r123, %r123, 0x1010;
	prmt.b32 %r171, %r123, %r167, 0x5432; prmt.b32 %r167, %r167, %r168, 0x5432; prmt.b32 %r168, %r168, %r169, 0x5432; prmt.b32 %r169, %r169, %r170, 0x5432;
	mov.b32 %r170, %r169; mov.b32 %r169, %r168; mov.b32 %r168, %r167; mov.b32 %r167, %r171; bra L_dec_k;
L_odd_k:
	ld.shared.u16 %r123, [%r128+0]; prmt.b32 %r120, %r123, %r123, 0x1010;
	ld.shared.u32 %r167, [%r128+2]; ld.shared.u32 %r168, [%r128+6]; ld.shared.u32 %r169, [%r128+10]; ld.shared.u32 %r170, [%r128+14];
L_dec_k:
	prmt.b32 %r122, %r167, %r167, 0x3120;
	lop3.b32 %r148, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r148, %r148, %r101; mul.rn.f16x2 %r148, %r148, %r120;
	shr.b32 %r152, %r122, 8; lop3.b32 %r152, %r152, %r99, %r100, 0xEA; sub.rn.f16x2 %r152, %r152, %r101; mul.rn.f16x2 %r152, %r152, %r120;
	shr.b32 %r156, %r122, 4; lop3.b32 %r156, %r156, %r99, %r100, 0xEA; sub.rn.f16x2 %r156, %r156, %r101; mul.rn.f16x2 %r156, %r156, %r120;
	shr.b32 %r160, %r122, 12; lop3.b32 %r160, %r160, %r99, %r100, 0xEA; sub.rn.f16x2 %r160, %r160, %r101; mul.rn.f16x2 %r160, %r160, %r120;
	prmt.b32 %r122, %r168, %r168, 0x3120;
	lop3.b32 %r149, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r149, %r149, %r101; mul.rn.f16x2 %r149, %r149, %r120;
	shr.b32 %r153, %r122, 8; lop3.b32 %r153, %r153, %r99, %r100, 0xEA; sub.rn.f16x2 %r153, %r153, %r101; mul.rn.f16x2 %r153, %r153, %r120;
	shr.b32 %r157, %r122, 4; lop3.b32 %r157, %r157, %r99, %r100, 0xEA; sub.rn.f16x2 %r157, %r157, %r101; mul.rn.f16x2 %r157, %r157, %r120;
	shr.b32 %r161, %r122, 12; lop3.b32 %r161, %r161, %r99, %r100, 0xEA; sub.rn.f16x2 %r161, %r161, %r101; mul.rn.f16x2 %r161, %r161, %r120;
	prmt.b32 %r122, %r169, %r169, 0x3120;
	lop3.b32 %r150, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r150, %r150, %r101; mul.rn.f16x2 %r150, %r150, %r120;
	shr.b32 %r154, %r122, 8; lop3.b32 %r154, %r154, %r99, %r100, 0xEA; sub.rn.f16x2 %r154, %r154, %r101; mul.rn.f16x2 %r154, %r154, %r120;
	shr.b32 %r158, %r122, 4; lop3.b32 %r158, %r158, %r99, %r100, 0xEA; sub.rn.f16x2 %r158, %r158, %r101; mul.rn.f16x2 %r158, %r158, %r120;
	shr.b32 %r162, %r122, 12; lop3.b32 %r162, %r162, %r99, %r100, 0xEA; sub.rn.f16x2 %r162, %r162, %r101; mul.rn.f16x2 %r162, %r162, %r120;
	prmt.b32 %r122, %r170, %r170, 0x3120;
	lop3.b32 %r151, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r151, %r151, %r101; mul.rn.f16x2 %r151, %r151, %r120;
	shr.b32 %r155, %r122, 8; lop3.b32 %r155, %r155, %r99, %r100, 0xEA; sub.rn.f16x2 %r155, %r155, %r101; mul.rn.f16x2 %r155, %r155, %r120;
	shr.b32 %r159, %r122, 4; lop3.b32 %r159, %r159, %r99, %r100, 0xEA; sub.rn.f16x2 %r159, %r159, %r101; mul.rn.f16x2 %r159, %r159, %r120;
	shr.b32 %r163, %r122, 12; lop3.b32 %r163, %r163, %r99, %r100, 0xEA; sub.rn.f16x2 %r163, %r163, %r101; mul.rn.f16x2 %r163, %r163, %r120;
	st.shared.v4.b32 [%r143+0],  {%r148, %r149, %r150, %r151};
	st.shared.v4.b32 [%r143+16], {%r152, %r153, %r154, %r155};
	st.shared.v4.b32 [%r143+32], {%r156, %r157, %r158, %r159};
	st.shared.v4.b32 [%r143+48], {%r160, %r161, %r162, %r163};
	add.u32 %r128, %r104, %r142; add.u32 %r128, %r128, 2304;
	@%p10 bra L_odd_v;
	ld.shared.u32 %r123, [%r128+0]; ld.shared.u32 %r167, [%r128+4]; ld.shared.u32 %r168, [%r128+8]; ld.shared.u32 %r169, [%r128+12]; ld.shared.u32 %r170, [%r128+16];
	prmt.b32 %r120, %r123, %r123, 0x1010;
	prmt.b32 %r171, %r123, %r167, 0x5432; prmt.b32 %r167, %r167, %r168, 0x5432; prmt.b32 %r168, %r168, %r169, 0x5432; prmt.b32 %r169, %r169, %r170, 0x5432;
	mov.b32 %r170, %r169; mov.b32 %r169, %r168; mov.b32 %r168, %r167; mov.b32 %r167, %r171; bra L_dec_v;
L_odd_v:
	ld.shared.u16 %r123, [%r128+0]; prmt.b32 %r120, %r123, %r123, 0x1010;
	ld.shared.u32 %r167, [%r128+2]; ld.shared.u32 %r168, [%r128+6]; ld.shared.u32 %r169, [%r128+10]; ld.shared.u32 %r170, [%r128+14];
L_dec_v:
	prmt.b32 %r122, %r167, %r167, 0x3120;
	lop3.b32 %r148, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r148, %r148, %r101; mul.rn.f16x2 %r148, %r148, %r120;
	shr.b32 %r149, %r122, 8; lop3.b32 %r149, %r149, %r99, %r100, 0xEA; sub.rn.f16x2 %r149, %r149, %r101; mul.rn.f16x2 %r149, %r149, %r120;
	shr.b32 %r152, %r122, 4; lop3.b32 %r152, %r152, %r99, %r100, 0xEA; sub.rn.f16x2 %r152, %r152, %r101; mul.rn.f16x2 %r152, %r152, %r120;
	shr.b32 %r153, %r122, 12; lop3.b32 %r153, %r153, %r99, %r100, 0xEA; sub.rn.f16x2 %r153, %r153, %r101; mul.rn.f16x2 %r153, %r153, %r120;
	prmt.b32 %r122, %r168, %r168, 0x3120;
	lop3.b32 %r150, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r150, %r150, %r101; mul.rn.f16x2 %r150, %r150, %r120;
	shr.b32 %r151, %r122, 8; lop3.b32 %r151, %r151, %r99, %r100, 0xEA; sub.rn.f16x2 %r151, %r151, %r101; mul.rn.f16x2 %r151, %r151, %r120;
	shr.b32 %r154, %r122, 4; lop3.b32 %r154, %r154, %r99, %r100, 0xEA; sub.rn.f16x2 %r154, %r154, %r101; mul.rn.f16x2 %r154, %r154, %r120;
	shr.b32 %r155, %r122, 12; lop3.b32 %r155, %r155, %r99, %r100, 0xEA; sub.rn.f16x2 %r155, %r155, %r101; mul.rn.f16x2 %r155, %r155, %r120;
	st.shared.v4.b32 [%r144+0],      {%r148, %r149, %r150, %r151};
	st.shared.v4.b32 [%r144+32], {%r152, %r153, %r154, %r155};
	prmt.b32 %r122, %r169, %r169, 0x3120;
	lop3.b32 %r148, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r148, %r148, %r101; mul.rn.f16x2 %r148, %r148, %r120;
	shr.b32 %r149, %r122, 8; lop3.b32 %r149, %r149, %r99, %r100, 0xEA; sub.rn.f16x2 %r149, %r149, %r101; mul.rn.f16x2 %r149, %r149, %r120;
	shr.b32 %r152, %r122, 4; lop3.b32 %r152, %r152, %r99, %r100, 0xEA; sub.rn.f16x2 %r152, %r152, %r101; mul.rn.f16x2 %r152, %r152, %r120;
	shr.b32 %r153, %r122, 12; lop3.b32 %r153, %r153, %r99, %r100, 0xEA; sub.rn.f16x2 %r153, %r153, %r101; mul.rn.f16x2 %r153, %r153, %r120;
	prmt.b32 %r122, %r170, %r170, 0x3120;
	lop3.b32 %r150, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r150, %r150, %r101; mul.rn.f16x2 %r150, %r150, %r120;
	shr.b32 %r151, %r122, 8; lop3.b32 %r151, %r151, %r99, %r100, 0xEA; sub.rn.f16x2 %r151, %r151, %r101; mul.rn.f16x2 %r151, %r151, %r120;
	shr.b32 %r154, %r122, 4; lop3.b32 %r154, %r154, %r99, %r100, 0xEA; sub.rn.f16x2 %r154, %r154, %r101; mul.rn.f16x2 %r154, %r154, %r120;
	shr.b32 %r155, %r122, 12; lop3.b32 %r155, %r155, %r99, %r100, 0xEA; sub.rn.f16x2 %r155, %r155, %r101; mul.rn.f16x2 %r155, %r155, %r120;
	st.shared.v4.b32 [%r144+16],      {%r148, %r149, %r150, %r151};
	st.shared.v4.b32 [%r144+48], {%r152, %r153, %r154, %r155};
	bar.sync 0;
	mov.b32 %r148, 0; mov.b32 %r149, 0; mov.b32 %r150, 0; mov.b32 %r151, 0;
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+0];
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+32];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r35, %r36, %r37, %r38}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r35, %r36, %r37, %r38}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+64];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r39, %r40, %r41, %r42}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r39, %r40, %r41, %r42}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+96];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r43, %r44, %r45, %r46}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r43, %r44, %r45, %r46}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+128];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r47, %r48, %r49, %r50}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r47, %r48, %r49, %r50}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+160];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r51, %r52, %r53, %r54}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r51, %r52, %r53, %r54}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+192];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r55, %r56, %r57, %r58}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r55, %r56, %r57, %r58}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+224];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r59, %r60, %r61, %r62}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r59, %r60, %r61, %r62}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+256];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r63, %r64, %r65, %r66}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r63, %r64, %r65, %r66}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+288];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r67, %r68, %r69, %r70}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r67, %r68, %r69, %r70}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+320];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r71, %r72, %r73, %r74}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r71, %r72, %r73, %r74}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+352];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r75, %r76, %r77, %r78}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r75, %r76, %r77, %r78}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+384];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r79, %r80, %r81, %r82}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r79, %r80, %r81, %r82}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+416];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r83, %r84, %r85, %r86}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r83, %r84, %r85, %r86}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+448];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r87, %r88, %r89, %r90}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r87, %r88, %r89, %r90}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+480];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r91, %r92, %r93, %r94}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r91, %r92, %r93, %r94}, {%r126, %r127}, {%r150, %r151};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r95, %r96, %r97, %r98}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r95, %r96, %r97, %r98}, {%r136, %r137}, {%r150, %r151};
	mov.b32 {%h0, %h1}, %r148; cvt.f32.f16 %f10, %h0; cvt.f32.f16 %f11, %h1;
	mov.b32 {%h0, %h1}, %r149; cvt.f32.f16 %f12, %h0; cvt.f32.f16 %f13, %h1;
	mov.b32 {%h0, %h1}, %r150; cvt.f32.f16 %f14, %h0; cvt.f32.f16 %f15, %h1;
	mov.b32 {%h0, %h1}, %r151; cvt.f32.f16 %f16, %h0; cvt.f32.f16 %f17, %h1;
	add.u32 %r129, %r103, 16; setp.le.u32 %p7, %r129, %r5; and.pred %p7, %p7, %p11;
	@%p7 bra L_cskip_done;
	shl.b32 %r129, %r12, 1; add.u32 %r129, %r129, %r103;
	setp.lt.u32 %p7, %r129, %r28; selp.f32 %f10, %f10, 0fff800000, %p7;
	add.u32 %r108, %r129, 1; setp.lt.u32 %p7, %r108, %r28; selp.f32 %f11, %f11, 0fff800000, %p7;
	setp.lt.u32 %p7, %r129, %r34; selp.f32 %f12, %f12, 0fff800000, %p7;
	add.u32 %r108, %r129, 1; setp.lt.u32 %p7, %r108, %r34; selp.f32 %f13, %f13, 0fff800000, %p7;
	add.u32 %r108, %r129, 8; setp.lt.u32 %p7, %r108, %r28; selp.f32 %f14, %f14, 0fff800000, %p7;
	add.u32 %r108, %r129, 9; setp.lt.u32 %p7, %r108, %r28; selp.f32 %f15, %f15, 0fff800000, %p7;
	add.u32 %r108, %r129, 8; setp.lt.u32 %p7, %r108, %r34; selp.f32 %f16, %f16, 0fff800000, %p7;
	add.u32 %r108, %r129, 9; setp.lt.u32 %p7, %r108, %r34; selp.f32 %f17, %f17, 0fff800000, %p7;
L_cskip_done:
	max.f32 %f18, %f10, %f11; max.f32 %f18, %f18, %f14; max.f32 %f18, %f18, %f15;
	shfl.sync.bfly.b32 %f19, %f18, 1, 31, 0xffffffff; max.f32 %f18, %f18, %f19;
	shfl.sync.bfly.b32 %f19, %f18, 2, 31, 0xffffffff; max.f32 %f18, %f18, %f19;
	max.f32 %f20, %f6, %f18;
	setp.ge.f32 %p7, %f8, 0f43000000; vote.sync.any.pred %p8, %p7, 0xffffffff; @!%p8 bra L_no_ovf0;
	add.f32 %f23, %f20, 0f40000000; selp.f32 %f20, %f23, %f20, %p7;
	shfl.sync.bfly.b32 %f19, %f20, 1, 31, 0xffffffff; max.f32 %f20, %f20, %f19;
	shfl.sync.bfly.b32 %f19, %f20, 2, 31, 0xffffffff; max.f32 %f20, %f20, %f19;
L_no_ovf0:
	sub.f32 %f21, %f6, %f20; ex2.approx.ftz.f32 %f21, %f21; mov.f32 %f6, %f20;
	sub.f32 %f10, %f10, %f20; ex2.approx.ftz.f32 %f10, %f10;
	sub.f32 %f11, %f11, %f20; ex2.approx.ftz.f32 %f11, %f11;
	sub.f32 %f14, %f14, %f20; ex2.approx.ftz.f32 %f14, %f14;
	sub.f32 %f15, %f15, %f20; ex2.approx.ftz.f32 %f15, %f15;
	mul.f32 %f8, %f8, %f21; add.f32 %f8, %f8, %f10; add.f32 %f8, %f8, %f11; add.f32 %f8, %f8, %f14; add.f32 %f8, %f8, %f15;
	max.f32 %f18, %f12, %f13; max.f32 %f18, %f18, %f16; max.f32 %f18, %f18, %f17;
	shfl.sync.bfly.b32 %f19, %f18, 1, 31, 0xffffffff; max.f32 %f18, %f18, %f19;
	shfl.sync.bfly.b32 %f19, %f18, 2, 31, 0xffffffff; max.f32 %f18, %f18, %f19;
	max.f32 %f20, %f7, %f18;
	setp.ge.f32 %p7, %f9, 0f43000000; vote.sync.any.pred %p8, %p7, 0xffffffff; @!%p8 bra L_no_ovf1;
	add.f32 %f23, %f20, 0f40000000; selp.f32 %f20, %f23, %f20, %p7;
	shfl.sync.bfly.b32 %f19, %f20, 1, 31, 0xffffffff; max.f32 %f20, %f20, %f19;
	shfl.sync.bfly.b32 %f19, %f20, 2, 31, 0xffffffff; max.f32 %f20, %f20, %f19;
L_no_ovf1:
	sub.f32 %f22, %f7, %f20; ex2.approx.ftz.f32 %f22, %f22; mov.f32 %f7, %f20;
	sub.f32 %f12, %f12, %f20; ex2.approx.ftz.f32 %f12, %f12;
	sub.f32 %f13, %f13, %f20; ex2.approx.ftz.f32 %f13, %f13;
	sub.f32 %f16, %f16, %f20; ex2.approx.ftz.f32 %f16, %f16;
	sub.f32 %f17, %f17, %f20; ex2.approx.ftz.f32 %f17, %f17;
	mul.f32 %f9, %f9, %f22; add.f32 %f9, %f9, %f12; add.f32 %f9, %f9, %f13; add.f32 %f9, %f9, %f16; add.f32 %f9, %f9, %f17;
	cvt.rn.f16x2.f32 %r130, %f11, %f10; cvt.rn.f16x2.f32 %r131, %f13, %f12;
	cvt.rn.f16x2.f32 %r132, %f15, %f14; cvt.rn.f16x2.f32 %r133, %f17, %f16;
	setp.eq.f32 %p7, %f21, 0f3f800000; setp.eq.f32 %p8, %f22, 0f3f800000; and.pred %p7, %p7, %p8;
	vote.sync.all.pred %p7, %p7, 0xffffffff; @%p7 bra L_skip_resc;
	cvt.rn.f16x2.f32 %r148, %f21, %f21; cvt.rn.f16x2.f32 %r149, %f22, %f22;
	mul.rn.f16x2 %ro0, %ro0, %r148; mul.rn.f16x2 %ro1, %ro1, %r149;
	mul.rn.f16x2 %ro2, %ro2, %r148; mul.rn.f16x2 %ro3, %ro3, %r149;
	mul.rn.f16x2 %ro4, %ro4, %r148; mul.rn.f16x2 %ro5, %ro5, %r149;
	mul.rn.f16x2 %ro6, %ro6, %r148; mul.rn.f16x2 %ro7, %ro7, %r149;
	mul.rn.f16x2 %ro8, %ro8, %r148; mul.rn.f16x2 %ro9, %ro9, %r149;
	mul.rn.f16x2 %ro10, %ro10, %r148; mul.rn.f16x2 %ro11, %ro11, %r149;
	mul.rn.f16x2 %ro12, %ro12, %r148; mul.rn.f16x2 %ro13, %ro13, %r149;
	mul.rn.f16x2 %ro14, %ro14, %r148; mul.rn.f16x2 %ro15, %ro15, %r149;
	mul.rn.f16x2 %ro16, %ro16, %r148; mul.rn.f16x2 %ro17, %ro17, %r149;
	mul.rn.f16x2 %ro18, %ro18, %r148; mul.rn.f16x2 %ro19, %ro19, %r149;
	mul.rn.f16x2 %ro20, %ro20, %r148; mul.rn.f16x2 %ro21, %ro21, %r149;
	mul.rn.f16x2 %ro22, %ro22, %r148; mul.rn.f16x2 %ro23, %ro23, %r149;
	mul.rn.f16x2 %ro24, %ro24, %r148; mul.rn.f16x2 %ro25, %ro25, %r149;
	mul.rn.f16x2 %ro26, %ro26, %r148; mul.rn.f16x2 %ro27, %ro27, %r149;
	mul.rn.f16x2 %ro28, %ro28, %r148; mul.rn.f16x2 %ro29, %ro29, %r149;
	mul.rn.f16x2 %ro30, %ro30, %r148; mul.rn.f16x2 %ro31, %ro31, %r149;
	mul.rn.f16x2 %ro32, %ro32, %r148; mul.rn.f16x2 %ro33, %ro33, %r149;
	mul.rn.f16x2 %ro34, %ro34, %r148; mul.rn.f16x2 %ro35, %ro35, %r149;
	mul.rn.f16x2 %ro36, %ro36, %r148; mul.rn.f16x2 %ro37, %ro37, %r149;
	mul.rn.f16x2 %ro38, %ro38, %r148; mul.rn.f16x2 %ro39, %ro39, %r149;
	mul.rn.f16x2 %ro40, %ro40, %r148; mul.rn.f16x2 %ro41, %ro41, %r149;
	mul.rn.f16x2 %ro42, %ro42, %r148; mul.rn.f16x2 %ro43, %ro43, %r149;
	mul.rn.f16x2 %ro44, %ro44, %r148; mul.rn.f16x2 %ro45, %ro45, %r149;
	mul.rn.f16x2 %ro46, %ro46, %r148; mul.rn.f16x2 %ro47, %ro47, %r149;
	mul.rn.f16x2 %ro48, %ro48, %r148; mul.rn.f16x2 %ro49, %ro49, %r149;
	mul.rn.f16x2 %ro50, %ro50, %r148; mul.rn.f16x2 %ro51, %ro51, %r149;
	mul.rn.f16x2 %ro52, %ro52, %r148; mul.rn.f16x2 %ro53, %ro53, %r149;
	mul.rn.f16x2 %ro54, %ro54, %r148; mul.rn.f16x2 %ro55, %ro55, %r149;
	mul.rn.f16x2 %ro56, %ro56, %r148; mul.rn.f16x2 %ro57, %ro57, %r149;
	mul.rn.f16x2 %ro58, %ro58, %r148; mul.rn.f16x2 %ro59, %ro59, %r149;
	mul.rn.f16x2 %ro60, %ro60, %r148; mul.rn.f16x2 %ro61, %ro61, %r149;
	mul.rn.f16x2 %ro62, %ro62, %r148; mul.rn.f16x2 %ro63, %ro63, %r149;
L_skip_resc:
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+0];
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+32];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro0, %ro1}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%ro0, %ro1};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro2, %ro3}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%ro2, %ro3};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+64];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro4, %ro5}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%ro4, %ro5};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro6, %ro7}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%ro6, %ro7};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+96];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro8, %ro9}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%ro8, %ro9};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro10, %ro11}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%ro10, %ro11};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+128];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro12, %ro13}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%ro12, %ro13};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro14, %ro15}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%ro14, %ro15};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+160];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro16, %ro17}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%ro16, %ro17};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro18, %ro19}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%ro18, %ro19};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+192];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro20, %ro21}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%ro20, %ro21};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro22, %ro23}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%ro22, %ro23};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+224];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro24, %ro25}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%ro24, %ro25};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro26, %ro27}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%ro26, %ro27};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+256];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro28, %ro29}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%ro28, %ro29};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro30, %ro31}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%ro30, %ro31};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+288];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro32, %ro33}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%ro32, %ro33};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro34, %ro35}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%ro34, %ro35};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+320];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro36, %ro37}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%ro36, %ro37};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro38, %ro39}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%ro38, %ro39};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+352];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro40, %ro41}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%ro40, %ro41};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro42, %ro43}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%ro42, %ro43};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+384];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro44, %ro45}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%ro44, %ro45};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro46, %ro47}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%ro46, %ro47};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+416];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro48, %ro49}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%ro48, %ro49};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro50, %ro51}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%ro50, %ro51};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+448];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro52, %ro53}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%ro52, %ro53};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro54, %ro55}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%ro54, %ro55};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+480];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro56, %ro57}, {%r130, %r131, %r132, %r133}, {%r124, %r125}, {%ro56, %ro57};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro58, %ro59}, {%r130, %r131, %r132, %r133}, {%r126, %r127}, {%ro58, %ro59};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro60, %ro61}, {%r130, %r131, %r132, %r133}, {%r134, %r135}, {%ro60, %ro61};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro62, %ro63}, {%r130, %r131, %r132, %r133}, {%r136, %r137}, {%ro62, %ro63};
	bar.sync 0;
	mov.u32 %r103, %r112; mov.u32 %r104, %r105; setp.lt.u32 %p2, %r103, %r18; @%p2 bra L_tc_loop;
L_tc_store:
	ld.param.u64 %rd3, [p_pm]; ld.param.u64 %rd4, [p_pl]; ld.param.u64 %rd5, [p_po];
	shfl.sync.bfly.b32 %f19, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f19;
	shfl.sync.bfly.b32 %f19, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f19;
	shfl.sync.bfly.b32 %f19, %f9, 1, 31, 0xffffffff; add.f32 %f9, %f9, %f19;
	shfl.sync.bfly.b32 %f19, %f9, 2, 31, 0xffffffff; add.f32 %f9, %f9, %f19;
	setp.eq.u32 %p8, %r12, 0;
	@!%p0 bra L_tc_skip_0;
	mad.lo.u32 %r164, %r27, %r3, %r7; mul.wide.u32 %rd7, %r164, 4;
	mul.f32 %f23, %f6, 0f3f317218; add.u64 %rd10, %rd3, %rd7; @%p8 st.global.f32 [%rd10], %f23;
	add.u64 %rd10, %rd4, %rd7; @%p8 st.global.f32 [%rd10], %f8;
	shl.b32 %r19, %r164, 8; shl.b32 %r20, %r12, 1; add.u32 %r19, %r19, %r20; mul.wide.u32 %rd7, %r19, 4; add.u64 %rd7, %rd7, %rd5;
	mov.b32 {%h0, %h1}, %ro0; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+0], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro2; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+32], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro4; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+64], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro6; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+96], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro8; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+128], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro10; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+160], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro12; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+192], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro14; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+224], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro16; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+256], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro18; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+288], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro20; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+320], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro22; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+352], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro24; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+384], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro26; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+416], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro28; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+448], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro30; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+480], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro32; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+512], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro34; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+544], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro36; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+576], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro38; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+608], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro40; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+640], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro42; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+672], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro44; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+704], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro46; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+736], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro48; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+768], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro50; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+800], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro52; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+832], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro54; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+864], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro56; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+896], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro58; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+928], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro60; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+960], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro62; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+992], {%f2, %f3};
L_tc_skip_0:
	@!%p1 bra L_tc_skip_2;
	mad.lo.u32 %r164, %r33, %r3, %r7; mul.wide.u32 %rd7, %r164, 4;
	mul.f32 %f23, %f7, 0f3f317218; add.u64 %rd10, %rd3, %rd7; @%p8 st.global.f32 [%rd10], %f23;
	add.u64 %rd10, %rd4, %rd7; @%p8 st.global.f32 [%rd10], %f9;
	shl.b32 %r19, %r164, 8; shl.b32 %r20, %r12, 1; add.u32 %r19, %r19, %r20; mul.wide.u32 %rd7, %r19, 4; add.u64 %rd7, %rd7, %rd5;
	mov.b32 {%h0, %h1}, %ro1; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+0], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro3; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+32], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro5; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+64], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro7; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+96], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro9; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+128], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro11; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+160], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro13; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+192], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro15; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+224], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro17; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+256], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro19; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+288], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro21; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+320], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro23; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+352], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro25; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+384], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro27; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+416], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro29; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+448], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro31; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+480], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro33; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+512], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro35; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+544], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro37; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+576], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro39; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+608], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro41; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+640], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro43; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+672], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro45; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+704], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro47; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+736], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro49; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+768], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro51; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+800], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro53; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+832], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro55; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+864], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro57; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+896], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro59; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+928], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro61; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+960], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro63; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+992], {%f2, %f3};
L_tc_skip_2:
	ret;
}

// ============================================================================
// 29. bonsai_gdn_alpha_beta_decay_tf32_f32(x, w_alpha, w_beta, ssm_a, dt_bias,
//                                          decay_out, beta_out, hid, nv, batch)
//     Double-buffered cp.async.cg + XOR-swizzled TF32 Tensor Core prefill gate
//     kernel (grid = (ceil(nv / 8), ceil(batch / 16), 1), block = (128, 1, 1);
//     38 regs, 0 spills, 16,384 B smem). Dispatched for wide prefill (>= 65).
// ============================================================================
.visible .entry bonsai_gdn_alpha_beta_decay_tf32_f32(
	.param .u64 p_x,
	.param .u64 p_wa,
	.param .u64 p_wb,
	.param .u64 p_ssma,
	.param .u64 p_dt,
	.param .u64 p_dec,
	.param .u64 p_bet,
	.param .u32 p_hid,
	.param .u32 p_nv,
	.param .u32 p_batch
)
{
	.shared .align 16 .b8 sm_abd[16384];
	.reg .pred %p<8>;
	.reg .b32 %r<44>;
	.reg .b32 %ra<4>, %rb<2>;
	.reg .b64 %rd<18>;
	.reg .f32 %fa<4>, %fb<4>, %ft<16>;
	ld.param.u64 %rd0, [p_x];
	ld.param.u64 %rd1, [p_wa];
	ld.param.u64 %rd2, [p_wb];
	ld.param.u64 %rd3, [p_ssma];
	ld.param.u64 %rd4, [p_dt];
	ld.param.u64 %rd5, [p_dec];
	ld.param.u64 %rd6, [p_bet];
	ld.param.u32 %r0, [p_hid];
	ld.param.u32 %r1, [p_nv];
	ld.param.u32 %r2, [p_batch];
	mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 3;
	mov.u32 %r4, %ctaid.y; shl.b32 %r4, %r4, 4;
	mov.u32 %r5, %tid.x;
	setp.ge.u32 %p0, %r3, %r1; @%p0 bra L_abdt_done;
	setp.ge.u32 %p0, %r4, %r2; @%p0 bra L_abdt_done;
	shr.u32 %r6, %r5, 5; and.b32 %r7, %r5, 31;
	shr.u32 %r8, %r7, 2; and.b32 %r9, %r7, 3;
	mov.u32 %r10, sm_abd;
	and.b32 %r11, %r5, 15;
	shr.u32 %r12, %r5, 4;
	shl.b32 %r13, %r11, 2;
	add.u32 %r14, %r4, %r12; setp.lt.u32 %p1, %r14, %r2;
	sub.u32 %r15, %r2, 1; min.u32 %r14, %r14, %r15;
	mad.lo.u32 %r14, %r14, %r0, %r13; mul.wide.u32 %rd7, %r14, 4; add.u64 %rd7, %rd0, %rd7;
	add.u32 %r14, %r4, %r12; add.u32 %r14, %r14, 8; setp.lt.u32 %p2, %r14, %r2;
	min.u32 %r14, %r14, %r15;
	mad.lo.u32 %r14, %r14, %r0, %r13; mul.wide.u32 %rd8, %r14, 4; add.u64 %rd8, %rd0, %rd8;
	add.u32 %r14, %r3, %r12; setp.lt.u32 %p3, %r14, %r1;
	sub.u32 %r15, %r1, 1; min.u32 %r14, %r14, %r15;
	mad.lo.u32 %r14, %r14, %r0, %r13; mul.wide.u32 %rd9, %r14, 4;
	add.u64 %rd10, %rd1, %rd9; add.u64 %rd11, %rd2, %rd9;
	xor.b32 %r16, %r11, %r12; shl.b32 %r16, %r16, 4;
	shl.b32 %r17, %r12, 8; add.u32 %r18, %r17, %r16;
	shl.b32 %r19, %r6, 2;
	shl.b32 %r20, %r8, 8; shl.b32 %r21, %r9, 2; add.u32 %r20, %r20, %r21;
	add.u32 %r22, %r19, 0; xor.b32 %r22, %r22, %r8; shl.b32 %r22, %r22, 4; add.u32 %r24, %r20, %r22;
	add.u32 %r22, %r19, 1; xor.b32 %r22, %r22, %r8; shl.b32 %r22, %r22, 4; add.u32 %r25, %r20, %r22;
	add.u32 %r22, %r19, 2; xor.b32 %r22, %r22, %r8; shl.b32 %r22, %r22, 4; add.u32 %r26, %r20, %r22;
	add.u32 %r22, %r19, 3; xor.b32 %r22, %r22, %r8; shl.b32 %r22, %r22, 4; add.u32 %r27, %r20, %r22;
	mov.f32 %fa0, 0f00000000; mov.f32 %fb0, 0f00000000;
	mov.f32 %fa1, 0f00000000; mov.f32 %fb1, 0f00000000;
	mov.f32 %fa2, 0f00000000; mov.f32 %fb2, 0f00000000;
	mov.f32 %fa3, 0f00000000; mov.f32 %fb3, 0f00000000;
	add.u32 %r28, %r0, 63; shr.u32 %r28, %r28, 6;
	setp.eq.u32 %p0, %r28, 0; @%p0 bra L_abdt_red;
	mov.u32 %r29, 0;
	mov.u32 %r35, %r10;
	add.u32 %r30, %r29, %r13; setp.lt.u32 %p4, %r30, %r0;
	and.pred %p5, %p1, %p4; selp.u32 %r31, 16, 0, %p5;
	and.pred %p6, %p2, %p4; selp.u32 %r32, 16, 0, %p6;
	and.pred %p7, %p3, %p4; selp.u32 %r33, 16, 0, %p7;
	mul.wide.u32 %rd12, %r29, 4;
	add.u32 %r34, %r35, %r18;
	add.u64 %rd13, %rd7, %rd12;  cp.async.cg.shared.global [%r34 + 0],    [%rd13], 16, %r31;
	add.u64 %rd13, %rd8, %rd12;  cp.async.cg.shared.global [%r34 + 2048], [%rd13], 16, %r32;
	add.u64 %rd13, %rd10, %rd12; cp.async.cg.shared.global [%r34 + 4096], [%rd13], 16, %r33;
	add.u64 %rd13, %rd11, %rd12; cp.async.cg.shared.global [%r34 + 6144], [%rd13], 16, %r33;
	cp.async.commit_group;
L_abdt_loop:
	add.u32 %r36, %r29, 64;
	setp.eq.u32 %p0, %r35, %r10; add.u32 %r37, %r10, 8192; selp.u32 %r37, %r37, %r10, %p0;
	setp.lt.u32 %p0, %r36, %r0; @!%p0 bra L_abdt_nopf;
	add.u32 %r30, %r36, %r13; setp.lt.u32 %p4, %r30, %r0;
	and.pred %p5, %p1, %p4; selp.u32 %r31, 16, 0, %p5;
	and.pred %p6, %p2, %p4; selp.u32 %r32, 16, 0, %p6;
	and.pred %p7, %p3, %p4; selp.u32 %r33, 16, 0, %p7;
	mul.wide.u32 %rd12, %r36, 4;
	add.u32 %r34, %r37, %r18;
	add.u64 %rd13, %rd7, %rd12;  cp.async.cg.shared.global [%r34 + 0],    [%rd13], 16, %r31;
	add.u64 %rd13, %rd8, %rd12;  cp.async.cg.shared.global [%r34 + 2048], [%rd13], 16, %r32;
	add.u64 %rd13, %rd10, %rd12; cp.async.cg.shared.global [%r34 + 4096], [%rd13], 16, %r33;
	add.u64 %rd13, %rd11, %rd12; cp.async.cg.shared.global [%r34 + 6144], [%rd13], 16, %r33;
	cp.async.commit_group;
	cp.async.wait_group 1; bra L_abdt_ready;
L_abdt_nopf:
	cp.async.wait_group 0;
L_abdt_ready:
	bar.sync 0;
	add.u32 %r38, %r35, %r24; add.u32 %r39, %r35, %r25;
	ld.shared.f32 %ft0, [%r38 + 0];    ld.shared.f32 %ft1, [%r38 + 2048];
	ld.shared.f32 %ft2, [%r39 + 0];    ld.shared.f32 %ft3, [%r39 + 2048];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	ld.shared.f32 %ft4, [%r38 + 4096]; ld.shared.f32 %ft5, [%r39 + 4096];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa0,%fa1,%fa2,%fa3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa0,%fa1,%fa2,%fa3};
	ld.shared.f32 %ft6, [%r38 + 6144]; ld.shared.f32 %ft7, [%r39 + 6144];
	cvt.rna.tf32.f32 %rb0, %ft6; cvt.rna.tf32.f32 %rb1, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb0,%fb1,%fb2,%fb3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fb0,%fb1,%fb2,%fb3};
	add.u32 %r38, %r35, %r26; add.u32 %r39, %r35, %r27;
	ld.shared.f32 %ft0, [%r38 + 0];    ld.shared.f32 %ft1, [%r38 + 2048];
	ld.shared.f32 %ft2, [%r39 + 0];    ld.shared.f32 %ft3, [%r39 + 2048];
	cvt.rna.tf32.f32 %ra0, %ft0; cvt.rna.tf32.f32 %ra1, %ft1; cvt.rna.tf32.f32 %ra2, %ft2; cvt.rna.tf32.f32 %ra3, %ft3;
	ld.shared.f32 %ft4, [%r38 + 4096]; ld.shared.f32 %ft5, [%r39 + 4096];
	cvt.rna.tf32.f32 %rb0, %ft4; cvt.rna.tf32.f32 %rb1, %ft5;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa0,%fa1,%fa2,%fa3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa0,%fa1,%fa2,%fa3};
	ld.shared.f32 %ft6, [%r38 + 6144]; ld.shared.f32 %ft7, [%r39 + 6144];
	cvt.rna.tf32.f32 %rb0, %ft6; cvt.rna.tf32.f32 %rb1, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb0,%fb1,%fb2,%fb3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fb0,%fb1,%fb2,%fb3};
	bar.sync 0;
	mov.u32 %r29, %r36; mov.u32 %r35, %r37;
	setp.lt.u32 %p0, %r29, %r0; @%p0 bra L_abdt_loop;
L_abdt_red:
	bar.sync 0;
	shl.b32 %r30, %r6, 9; shl.b32 %r31, %r8, 5; shl.b32 %r32, %r9, 3;
	add.u32 %r30, %r30, %r31; add.u32 %r30, %r30, %r32; add.u32 %r30, %r30, %r10;
	st.shared.v2.f32 [%r30 + 0],    {%fa0, %fa1}; st.shared.v2.f32 [%r30 + 256],  {%fa2, %fa3};
	st.shared.v2.f32 [%r30 + 2048], {%fb0, %fb1}; st.shared.v2.f32 [%r30 + 2304], {%fb2, %fb3};
	bar.sync 0;
	shr.u32 %r31, %r5, 3; and.b32 %r32, %r5, 7;
	add.u32 %r33, %r4, %r31; add.u32 %r34, %r3, %r32;
	setp.ge.u32 %p0, %r33, %r2; @%p0 bra L_abdt_done;
	setp.ge.u32 %p0, %r34, %r1; @%p0 bra L_abdt_done;
	shl.b32 %r30, %r5, 2; add.u32 %r30, %r10, %r30;
	ld.shared.f32 %ft0, [%r30 + 0];    ld.shared.f32 %ft1, [%r30 + 512];  add.f32 %ft0, %ft0, %ft1;
	ld.shared.f32 %ft1, [%r30 + 1024]; add.f32 %ft0, %ft0, %ft1; ld.shared.f32 %ft1, [%r30 + 1536]; add.f32 %ft0, %ft0, %ft1;
	ld.shared.f32 %ft2, [%r30 + 2048]; ld.shared.f32 %ft3, [%r30 + 2560]; add.f32 %ft2, %ft2, %ft3;
	ld.shared.f32 %ft3, [%r30 + 3072]; add.f32 %ft2, %ft2, %ft3; ld.shared.f32 %ft3, [%r30 + 3584]; add.f32 %ft2, %ft2, %ft3;
	mul.wide.u32 %rd12, %r34, 4;
	add.u64 %rd13, %rd3, %rd12; ld.global.nc.f32 %ft4, [%rd13];
	add.u64 %rd13, %rd4, %rd12; ld.global.nc.f32 %ft5, [%rd13];
	add.f32 %ft6, %ft0, %ft5; abs.f32 %ft7, %ft6; neg.f32 %ft7, %ft7;
	mul.f32 %ft8, %ft7, 0f3fb8aa3b; ex2.approx.f32 %ft9, %ft8;
	add.f32 %ft9, %ft9, 0f3f800000; lg2.approx.f32 %ft10, %ft9; mul.f32 %ft10, %ft10, 0f3f317218;
	max.f32 %ft11, %ft6, 0f00000000; add.f32 %ft11, %ft11, %ft10;
	mul.f32 %ft12, %ft4, %ft11; mul.f32 %ft12, %ft12, 0f3fb8aa3b; ex2.approx.f32 %ft13, %ft12;
	neg.f32 %ft14, %ft2; mul.f32 %ft14, %ft14, 0f3fb8aa3b; ex2.approx.f32 %ft15, %ft14;
	add.f32 %ft15, %ft15, 0f3f800000; div.rn.f32 %ft15, 0f3f800000, %ft15;
	mad.lo.u32 %r35, %r33, %r1, %r34; mul.wide.u32 %rd12, %r35, 4;
	add.u64 %rd13, %rd5, %rd12; st.global.f32 [%rd13], %ft13;
	add.u64 %rd13, %rd6, %rd12; st.global.f32 [%rd13], %ft15;
L_abdt_done:
	ret;
}


// ============================================================================
// 30. bonsai_gdn_abd_m64_n48_sk(x, w_alpha, w_beta, part, hid, nv, batch)
//     Split-K TF32 Tensor Core prefill gate GEMM (M=64, N=48 all heads,
//     6 warps = 192t, K_tile=32 double-buffered cp.async.cg, 100 regs, 0 spills).
//     grid = (ceil(batch / 64), sk, 1), block = (192, 1, 1); requires nv <= 48.
// ============================================================================
.visible .entry bonsai_gdn_abd_m64_n48_sk(
	.param .u64 p_x, .param .u64 p_wa, .param .u64 p_wb, .param .u64 p_part,
	.param .u32 p_hid, .param .u32 p_nv, .param .u32 p_batch
)
	.maxntid 192, 1, 1
{
	.shared .align 16 .b8 sm_buf[40960];
	.reg .pred %p<12>;
	.reg .b32 %r<48>;
	.reg .b32 %ra<4>, %rb<2>;
	.reg .b64 %rd<18>;
	.reg .f32 %fa<16>, %fb<16>, %ft<10>;
	ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_wa]; ld.param.u64 %rd2, [p_wb]; ld.param.u64 %rd3, [p_part];
	ld.param.u32 %r0, [p_hid]; ld.param.u32 %r1, [p_nv]; ld.param.u32 %r2, [p_batch];
	mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 6;
	mov.u32 %r4, %ctaid.y; mov.u32 %r5, %nctaid.y;
	mov.u32 %r6, %tid.x;
	setp.ge.u32 %p0, %r3, %r2; @%p0 bra L_done;
	shr.u32 %r7, %r6, 5; and.b32 %r8, %r6, 31;
	shr.u32 %r9, %r8, 2; and.b32 %r10, %r8, 3;
	add.u32 %r11, %r0, 31; shr.u32 %r11, %r11, 5;
	add.u32 %r12, %r11, %r5; sub.u32 %r12, %r12, 1; div.u32 %r12, %r12, %r5;
	mul.lo.u32 %r13, %r4, %r12; add.u32 %r14, %r13, %r12; min.u32 %r14, %r14, %r11;
	shl.b32 %r13, %r13, 5; shl.b32 %r14, %r14, 5; min.u32 %r14, %r14, %r0;
	mov.f32 %fa0, 0f00000000; mov.f32 %fb0, 0f00000000;
	mov.f32 %fa1, 0f00000000; mov.f32 %fb1, 0f00000000;
	mov.f32 %fa2, 0f00000000; mov.f32 %fb2, 0f00000000;
	mov.f32 %fa3, 0f00000000; mov.f32 %fb3, 0f00000000;
	mov.f32 %fa4, 0f00000000; mov.f32 %fb4, 0f00000000;
	mov.f32 %fa5, 0f00000000; mov.f32 %fb5, 0f00000000;
	mov.f32 %fa6, 0f00000000; mov.f32 %fb6, 0f00000000;
	mov.f32 %fa7, 0f00000000; mov.f32 %fb7, 0f00000000;
	mov.f32 %fa8, 0f00000000; mov.f32 %fb8, 0f00000000;
	mov.f32 %fa9, 0f00000000; mov.f32 %fb9, 0f00000000;
	mov.f32 %fa10, 0f00000000; mov.f32 %fb10, 0f00000000;
	mov.f32 %fa11, 0f00000000; mov.f32 %fb11, 0f00000000;
	mov.f32 %fa12, 0f00000000; mov.f32 %fb12, 0f00000000;
	mov.f32 %fa13, 0f00000000; mov.f32 %fb13, 0f00000000;
	mov.f32 %fa14, 0f00000000; mov.f32 %fb14, 0f00000000;
	mov.f32 %fa15, 0f00000000; mov.f32 %fb15, 0f00000000;
	setp.ge.u32 %p0, %r13, %r14; @%p0 bra L_store;
	mov.u32 %r15, sm_buf;
	shr.u32 %r16, %r6, 3; and.b32 %r17, %r6, 7;
	shl.b32 %r18, %r17, 2;
	and.b32 %r19, %r16, 7; xor.b32 %r19, %r19, %r17; shl.b32 %r19, %r19, 4;
	shl.b32 %r20, %r16, 7; add.u32 %r20, %r20, %r19;
	sub.u32 %r21, %r1, 1;
	setp.lt.u32 %p1, %r16, %r1; min.u32 %r22, %r16, %r21;
	mad.lo.u32 %r22, %r22, %r0, %r18; mul.wide.u32 %rd4, %r22, 4;
	add.u64 %rd5, %rd1, %rd4; add.u64 %rd6, %rd2, %rd4;
	add.u32 %r23, %r16, 24; setp.lt.u32 %p2, %r23, %r1; min.u32 %r23, %r23, %r21;
	mad.lo.u32 %r23, %r23, %r0, %r18; mul.wide.u32 %rd4, %r23, 4;
	add.u64 %rd7, %rd1, %rd4; add.u64 %rd8, %rd2, %rd4;
	sub.u32 %r21, %r2, 1;
	add.u32 %r22, %r3, %r16; setp.lt.u32 %p3, %r22, %r2; min.u32 %r22, %r22, %r21;
	mad.lo.u32 %r22, %r22, %r0, %r18; mul.wide.u32 %rd9, %r22, 4; add.u64 %rd9, %rd0, %rd9;
	add.u32 %r22, %r3, %r16; add.u32 %r22, %r22, 24; setp.lt.u32 %p4, %r22, %r2; min.u32 %r22, %r22, %r21;
	mad.lo.u32 %r22, %r22, %r0, %r18; mul.wide.u32 %rd10, %r22, 4; add.u64 %rd10, %rd0, %rd10;
	add.u32 %r22, %r3, %r16; add.u32 %r22, %r22, 48; setp.lt.u32 %p5, %r22, %r2; min.u32 %r22, %r22, %r21;
	setp.lt.u32 %p6, %r6, 128; and.pred %p5, %p5, %p6;
	mad.lo.u32 %r22, %r22, %r0, %r18; mul.wide.u32 %rd11, %r22, 4; add.u64 %rd11, %rd0, %rd11;
	shl.b32 %r22, %r9, 7; shl.b32 %r23, %r10, 2; add.u32 %r22, %r22, %r23;
	xor.b32 %r23, %r9, 0; shl.b32 %r23, %r23, 4; add.u32 %r24, %r22, %r23;
	xor.b32 %r23, %r9, 1; shl.b32 %r23, %r23, 4; add.u32 %r25, %r22, %r23;
	xor.b32 %r23, %r9, 2; shl.b32 %r23, %r23, 4; add.u32 %r26, %r22, %r23;
	xor.b32 %r23, %r9, 3; shl.b32 %r23, %r23, 4; add.u32 %r27, %r22, %r23;
	xor.b32 %r23, %r9, 4; shl.b32 %r23, %r23, 4; add.u32 %r28, %r22, %r23;
	xor.b32 %r23, %r9, 5; shl.b32 %r23, %r23, 4; add.u32 %r29, %r22, %r23;
	xor.b32 %r23, %r9, 6; shl.b32 %r23, %r23, 4; add.u32 %r30, %r22, %r23;
	xor.b32 %r23, %r9, 7; shl.b32 %r23, %r23, 4; add.u32 %r31, %r22, %r23;
	shl.b32 %r32, %r7, 10;
	mov.u32 %r40, %r13; mov.u32 %r41, %r15;
	add.u32 %r33, %r40, %r18; setp.lt.u32 %p7, %r33, %r0;
	and.pred %p8, %p1, %p7; selp.u32 %r34, 16, 0, %p8;
	and.pred %p8, %p2, %p7; selp.u32 %r35, 16, 0, %p8;
	and.pred %p8, %p3, %p7; selp.u32 %r36, 16, 0, %p8;
	and.pred %p8, %p4, %p7; selp.u32 %r37, 16, 0, %p8;
	and.pred %p8, %p5, %p7; selp.u32 %r38, 16, 0, %p8;
	mul.wide.u32 %rd12, %r40, 4;
	add.u32 %r39, %r41, %r20;
	add.u64 %rd13, %rd9, %rd12;  cp.async.cg.shared.global [%r39 + 0],    [%rd13], 16, %r36;
	add.u64 %rd13, %rd10, %rd12; cp.async.cg.shared.global [%r39 + 3072], [%rd13], 16, %r37;
	@%p6 add.u64 %rd13, %rd11, %rd12; @%p6 cp.async.cg.shared.global [%r39 + 6144], [%rd13], 16, %r38;
	add.u64 %rd13, %rd5, %rd12;  cp.async.cg.shared.global [%r39 + 8192],        [%rd13], 16, %r34;
	add.u64 %rd13, %rd7, %rd12;  cp.async.cg.shared.global [%r39 + 11264], [%rd13], 16, %r35;
	add.u64 %rd13, %rd6, %rd12;  cp.async.cg.shared.global [%r39 + 14336], [%rd13], 16, %r34;
	add.u64 %rd13, %rd8, %rd12;  cp.async.cg.shared.global [%r39 + 17408], [%rd13], 16, %r35;
	cp.async.commit_group;
	cp.async.wait_group 0; bar.sync 0;
L_loop:
	add.u32 %r42, %r40, 32;
	setp.eq.u32 %p0, %r41, %r15; add.u32 %r43, %r15, 20480; selp.u32 %r43, %r43, %r15, %p0;
	setp.lt.u32 %p9, %r42, %r14; @!%p9 bra L_nopf;
	add.u32 %r33, %r42, %r18; setp.lt.u32 %p7, %r33, %r0;
	and.pred %p8, %p1, %p7; selp.u32 %r34, 16, 0, %p8;
	and.pred %p8, %p2, %p7; selp.u32 %r35, 16, 0, %p8;
	and.pred %p8, %p3, %p7; selp.u32 %r36, 16, 0, %p8;
	and.pred %p8, %p4, %p7; selp.u32 %r37, 16, 0, %p8;
	and.pred %p8, %p5, %p7; selp.u32 %r38, 16, 0, %p8;
	mul.wide.u32 %rd12, %r42, 4;
	add.u32 %r39, %r43, %r20;
	add.u64 %rd13, %rd9, %rd12;  cp.async.cg.shared.global [%r39 + 0],    [%rd13], 16, %r36;
	add.u64 %rd13, %rd10, %rd12; cp.async.cg.shared.global [%r39 + 3072], [%rd13], 16, %r37;
	@%p6 add.u64 %rd13, %rd11, %rd12; @%p6 cp.async.cg.shared.global [%r39 + 6144], [%rd13], 16, %r38;
	add.u64 %rd13, %rd5, %rd12;  cp.async.cg.shared.global [%r39 + 8192],        [%rd13], 16, %r34;
	add.u64 %rd13, %rd7, %rd12;  cp.async.cg.shared.global [%r39 + 11264], [%rd13], 16, %r35;
	add.u64 %rd13, %rd6, %rd12;  cp.async.cg.shared.global [%r39 + 14336], [%rd13], 16, %r34;
	add.u64 %rd13, %rd8, %rd12;  cp.async.cg.shared.global [%r39 + 17408], [%rd13], 16, %r35;
	cp.async.commit_group;
L_nopf:
	add.u32 %r44, %r41, %r32;
	add.u32 %r45, %r44, %r24; add.u32 %r46, %r44, %r25;
	ld.shared.f32 %ft0, [%r45 + 8192];        ld.shared.f32 %ft1, [%r46 + 8192];
	ld.shared.f32 %ft2, [%r45 + 14336]; ld.shared.f32 %ft3, [%r46 + 14336];
	cvt.rna.tf32.f32 %rb0, %ft0; cvt.rna.tf32.f32 %rb1, %ft1;
	add.u32 %r39, %r41, %r24; add.u32 %r47, %r41, %r25;
	ld.shared.f32 %ft4, [%r39 + 0];      ld.shared.f32 %ft5, [%r39 + 1024];
	ld.shared.f32 %ft6, [%r47 + 0];      ld.shared.f32 %ft7, [%r47 + 1024];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa0,%fa1,%fa2,%fa3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa0,%fa1,%fa2,%fa3};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb0,%fb1,%fb2,%fb3}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb0,%fb1,%fb2,%fb3};
	ld.shared.f32 %ft4, [%r39 + 2048];      ld.shared.f32 %ft5, [%r39 + 3072];
	ld.shared.f32 %ft6, [%r47 + 2048];      ld.shared.f32 %ft7, [%r47 + 3072];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa4,%fa5,%fa6,%fa7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa4,%fa5,%fa6,%fa7};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb4,%fb5,%fb6,%fb7}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb4,%fb5,%fb6,%fb7};
	ld.shared.f32 %ft4, [%r39 + 4096];      ld.shared.f32 %ft5, [%r39 + 5120];
	ld.shared.f32 %ft6, [%r47 + 4096];      ld.shared.f32 %ft7, [%r47 + 5120];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa8,%fa9,%fa10,%fa11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa8,%fa9,%fa10,%fa11};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb8,%fb9,%fb10,%fb11}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb8,%fb9,%fb10,%fb11};
	ld.shared.f32 %ft4, [%r39 + 6144];      ld.shared.f32 %ft5, [%r39 + 7168];
	ld.shared.f32 %ft6, [%r47 + 6144];      ld.shared.f32 %ft7, [%r47 + 7168];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa12,%fa13,%fa14,%fa15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa12,%fa13,%fa14,%fa15};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb12,%fb13,%fb14,%fb15}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb12,%fb13,%fb14,%fb15};
	add.u32 %r45, %r44, %r26; add.u32 %r46, %r44, %r27;
	ld.shared.f32 %ft0, [%r45 + 8192];        ld.shared.f32 %ft1, [%r46 + 8192];
	ld.shared.f32 %ft2, [%r45 + 14336]; ld.shared.f32 %ft3, [%r46 + 14336];
	cvt.rna.tf32.f32 %rb0, %ft0; cvt.rna.tf32.f32 %rb1, %ft1;
	add.u32 %r39, %r41, %r26; add.u32 %r47, %r41, %r27;
	ld.shared.f32 %ft4, [%r39 + 0];      ld.shared.f32 %ft5, [%r39 + 1024];
	ld.shared.f32 %ft6, [%r47 + 0];      ld.shared.f32 %ft7, [%r47 + 1024];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa0,%fa1,%fa2,%fa3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa0,%fa1,%fa2,%fa3};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb0,%fb1,%fb2,%fb3}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb0,%fb1,%fb2,%fb3};
	ld.shared.f32 %ft4, [%r39 + 2048];      ld.shared.f32 %ft5, [%r39 + 3072];
	ld.shared.f32 %ft6, [%r47 + 2048];      ld.shared.f32 %ft7, [%r47 + 3072];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa4,%fa5,%fa6,%fa7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa4,%fa5,%fa6,%fa7};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb4,%fb5,%fb6,%fb7}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb4,%fb5,%fb6,%fb7};
	ld.shared.f32 %ft4, [%r39 + 4096];      ld.shared.f32 %ft5, [%r39 + 5120];
	ld.shared.f32 %ft6, [%r47 + 4096];      ld.shared.f32 %ft7, [%r47 + 5120];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa8,%fa9,%fa10,%fa11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa8,%fa9,%fa10,%fa11};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb8,%fb9,%fb10,%fb11}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb8,%fb9,%fb10,%fb11};
	ld.shared.f32 %ft4, [%r39 + 6144];      ld.shared.f32 %ft5, [%r39 + 7168];
	ld.shared.f32 %ft6, [%r47 + 6144];      ld.shared.f32 %ft7, [%r47 + 7168];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa12,%fa13,%fa14,%fa15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa12,%fa13,%fa14,%fa15};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb12,%fb13,%fb14,%fb15}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb12,%fb13,%fb14,%fb15};
	add.u32 %r45, %r44, %r28; add.u32 %r46, %r44, %r29;
	ld.shared.f32 %ft0, [%r45 + 8192];        ld.shared.f32 %ft1, [%r46 + 8192];
	ld.shared.f32 %ft2, [%r45 + 14336]; ld.shared.f32 %ft3, [%r46 + 14336];
	cvt.rna.tf32.f32 %rb0, %ft0; cvt.rna.tf32.f32 %rb1, %ft1;
	add.u32 %r39, %r41, %r28; add.u32 %r47, %r41, %r29;
	ld.shared.f32 %ft4, [%r39 + 0];      ld.shared.f32 %ft5, [%r39 + 1024];
	ld.shared.f32 %ft6, [%r47 + 0];      ld.shared.f32 %ft7, [%r47 + 1024];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa0,%fa1,%fa2,%fa3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa0,%fa1,%fa2,%fa3};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb0,%fb1,%fb2,%fb3}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb0,%fb1,%fb2,%fb3};
	ld.shared.f32 %ft4, [%r39 + 2048];      ld.shared.f32 %ft5, [%r39 + 3072];
	ld.shared.f32 %ft6, [%r47 + 2048];      ld.shared.f32 %ft7, [%r47 + 3072];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa4,%fa5,%fa6,%fa7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa4,%fa5,%fa6,%fa7};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb4,%fb5,%fb6,%fb7}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb4,%fb5,%fb6,%fb7};
	ld.shared.f32 %ft4, [%r39 + 4096];      ld.shared.f32 %ft5, [%r39 + 5120];
	ld.shared.f32 %ft6, [%r47 + 4096];      ld.shared.f32 %ft7, [%r47 + 5120];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa8,%fa9,%fa10,%fa11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa8,%fa9,%fa10,%fa11};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb8,%fb9,%fb10,%fb11}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb8,%fb9,%fb10,%fb11};
	ld.shared.f32 %ft4, [%r39 + 6144];      ld.shared.f32 %ft5, [%r39 + 7168];
	ld.shared.f32 %ft6, [%r47 + 6144];      ld.shared.f32 %ft7, [%r47 + 7168];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa12,%fa13,%fa14,%fa15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa12,%fa13,%fa14,%fa15};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb12,%fb13,%fb14,%fb15}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb12,%fb13,%fb14,%fb15};
	add.u32 %r45, %r44, %r30; add.u32 %r46, %r44, %r31;
	ld.shared.f32 %ft0, [%r45 + 8192];        ld.shared.f32 %ft1, [%r46 + 8192];
	ld.shared.f32 %ft2, [%r45 + 14336]; ld.shared.f32 %ft3, [%r46 + 14336];
	cvt.rna.tf32.f32 %rb0, %ft0; cvt.rna.tf32.f32 %rb1, %ft1;
	add.u32 %r39, %r41, %r30; add.u32 %r47, %r41, %r31;
	ld.shared.f32 %ft4, [%r39 + 0];      ld.shared.f32 %ft5, [%r39 + 1024];
	ld.shared.f32 %ft6, [%r47 + 0];      ld.shared.f32 %ft7, [%r47 + 1024];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa0,%fa1,%fa2,%fa3}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa0,%fa1,%fa2,%fa3};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb0,%fb1,%fb2,%fb3}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb0,%fb1,%fb2,%fb3};
	ld.shared.f32 %ft4, [%r39 + 2048];      ld.shared.f32 %ft5, [%r39 + 3072];
	ld.shared.f32 %ft6, [%r47 + 2048];      ld.shared.f32 %ft7, [%r47 + 3072];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa4,%fa5,%fa6,%fa7}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa4,%fa5,%fa6,%fa7};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb4,%fb5,%fb6,%fb7}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb4,%fb5,%fb6,%fb7};
	ld.shared.f32 %ft4, [%r39 + 4096];      ld.shared.f32 %ft5, [%r39 + 5120];
	ld.shared.f32 %ft6, [%r47 + 4096];      ld.shared.f32 %ft7, [%r47 + 5120];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa8,%fa9,%fa10,%fa11}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa8,%fa9,%fa10,%fa11};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb8,%fb9,%fb10,%fb11}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb8,%fb9,%fb10,%fb11};
	ld.shared.f32 %ft4, [%r39 + 6144];      ld.shared.f32 %ft5, [%r39 + 7168];
	ld.shared.f32 %ft6, [%r47 + 6144];      ld.shared.f32 %ft7, [%r47 + 7168];
	cvt.rna.tf32.f32 %ra0, %ft4; cvt.rna.tf32.f32 %ra1, %ft5; cvt.rna.tf32.f32 %ra2, %ft6; cvt.rna.tf32.f32 %ra3, %ft7;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fa12,%fa13,%fa14,%fa15}, {%ra0,%ra1,%ra2,%ra3}, {%rb0,%rb1}, {%fa12,%fa13,%fa14,%fa15};
	cvt.rna.tf32.f32 %r34, %ft2; cvt.rna.tf32.f32 %r35, %ft3;
	mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%fb12,%fb13,%fb14,%fb15}, {%ra0,%ra1,%ra2,%ra3}, {%r34,%r35}, {%fb12,%fb13,%fb14,%fb15};
	@!%p9 bra L_store;
	cp.async.wait_group 0; bar.sync 0;
	mov.u32 %r40, %r42; mov.u32 %r41, %r43;
	bra L_loop;
L_store:
	shl.b32 %r16, %r7, 3; shl.b32 %r17, %r10, 1; add.u32 %r16, %r16, %r17;
	setp.lt.u32 %p1, %r16, %r1; add.u32 %r17, %r16, 1; setp.lt.u32 %p2, %r17, %r1;
	mul.lo.u32 %r18, %r4, %r2;
	add.u32 %r19, %r3, %r9; add.u32 %r19, %r19, 0; setp.lt.u32 %p3, %r19, %r2;
	add.u32 %r20, %r18, %r19; mul.lo.u32 %r20, %r20, 96; add.u32 %r20, %r20, %r16;
	mul.wide.u32 %rd4, %r20, 4; add.u64 %rd4, %rd3, %rd4;
	and.pred %p4, %p3, %p1; and.pred %p5, %p3, %p2;
	@%p4 st.global.f32 [%rd4+0],   %fa0; @%p5 st.global.f32 [%rd4+4],   %fa1;
	@%p4 st.global.f32 [%rd4+192], %fb0; @%p5 st.global.f32 [%rd4+196], %fb1;
	add.u32 %r19, %r3, %r9; add.u32 %r19, %r19, 8; setp.lt.u32 %p3, %r19, %r2;
	add.u32 %r20, %r18, %r19; mul.lo.u32 %r20, %r20, 96; add.u32 %r20, %r20, %r16;
	mul.wide.u32 %rd4, %r20, 4; add.u64 %rd4, %rd3, %rd4;
	and.pred %p4, %p3, %p1; and.pred %p5, %p3, %p2;
	@%p4 st.global.f32 [%rd4+0],   %fa2; @%p5 st.global.f32 [%rd4+4],   %fa3;
	@%p4 st.global.f32 [%rd4+192], %fb2; @%p5 st.global.f32 [%rd4+196], %fb3;
	add.u32 %r19, %r3, %r9; add.u32 %r19, %r19, 16; setp.lt.u32 %p3, %r19, %r2;
	add.u32 %r20, %r18, %r19; mul.lo.u32 %r20, %r20, 96; add.u32 %r20, %r20, %r16;
	mul.wide.u32 %rd4, %r20, 4; add.u64 %rd4, %rd3, %rd4;
	and.pred %p4, %p3, %p1; and.pred %p5, %p3, %p2;
	@%p4 st.global.f32 [%rd4+0],   %fa4; @%p5 st.global.f32 [%rd4+4],   %fa5;
	@%p4 st.global.f32 [%rd4+192], %fb4; @%p5 st.global.f32 [%rd4+196], %fb5;
	add.u32 %r19, %r3, %r9; add.u32 %r19, %r19, 24; setp.lt.u32 %p3, %r19, %r2;
	add.u32 %r20, %r18, %r19; mul.lo.u32 %r20, %r20, 96; add.u32 %r20, %r20, %r16;
	mul.wide.u32 %rd4, %r20, 4; add.u64 %rd4, %rd3, %rd4;
	and.pred %p4, %p3, %p1; and.pred %p5, %p3, %p2;
	@%p4 st.global.f32 [%rd4+0],   %fa6; @%p5 st.global.f32 [%rd4+4],   %fa7;
	@%p4 st.global.f32 [%rd4+192], %fb6; @%p5 st.global.f32 [%rd4+196], %fb7;
	add.u32 %r19, %r3, %r9; add.u32 %r19, %r19, 32; setp.lt.u32 %p3, %r19, %r2;
	add.u32 %r20, %r18, %r19; mul.lo.u32 %r20, %r20, 96; add.u32 %r20, %r20, %r16;
	mul.wide.u32 %rd4, %r20, 4; add.u64 %rd4, %rd3, %rd4;
	and.pred %p4, %p3, %p1; and.pred %p5, %p3, %p2;
	@%p4 st.global.f32 [%rd4+0],   %fa8; @%p5 st.global.f32 [%rd4+4],   %fa9;
	@%p4 st.global.f32 [%rd4+192], %fb8; @%p5 st.global.f32 [%rd4+196], %fb9;
	add.u32 %r19, %r3, %r9; add.u32 %r19, %r19, 40; setp.lt.u32 %p3, %r19, %r2;
	add.u32 %r20, %r18, %r19; mul.lo.u32 %r20, %r20, 96; add.u32 %r20, %r20, %r16;
	mul.wide.u32 %rd4, %r20, 4; add.u64 %rd4, %rd3, %rd4;
	and.pred %p4, %p3, %p1; and.pred %p5, %p3, %p2;
	@%p4 st.global.f32 [%rd4+0],   %fa10; @%p5 st.global.f32 [%rd4+4],   %fa11;
	@%p4 st.global.f32 [%rd4+192], %fb10; @%p5 st.global.f32 [%rd4+196], %fb11;
	add.u32 %r19, %r3, %r9; add.u32 %r19, %r19, 48; setp.lt.u32 %p3, %r19, %r2;
	add.u32 %r20, %r18, %r19; mul.lo.u32 %r20, %r20, 96; add.u32 %r20, %r20, %r16;
	mul.wide.u32 %rd4, %r20, 4; add.u64 %rd4, %rd3, %rd4;
	and.pred %p4, %p3, %p1; and.pred %p5, %p3, %p2;
	@%p4 st.global.f32 [%rd4+0],   %fa12; @%p5 st.global.f32 [%rd4+4],   %fa13;
	@%p4 st.global.f32 [%rd4+192], %fb12; @%p5 st.global.f32 [%rd4+196], %fb13;
	add.u32 %r19, %r3, %r9; add.u32 %r19, %r19, 56; setp.lt.u32 %p3, %r19, %r2;
	add.u32 %r20, %r18, %r19; mul.lo.u32 %r20, %r20, 96; add.u32 %r20, %r20, %r16;
	mul.wide.u32 %rd4, %r20, 4; add.u64 %rd4, %rd3, %rd4;
	and.pred %p4, %p3, %p1; and.pred %p5, %p3, %p2;
	@%p4 st.global.f32 [%rd4+0],   %fa14; @%p5 st.global.f32 [%rd4+4],   %fa15;
	@%p4 st.global.f32 [%rd4+192], %fb14; @%p5 st.global.f32 [%rd4+196], %fb15;
L_done:
	ret;
}

// ============================================================================
// 31. bonsai_gdn_abd_reduce_f32(part, ssm_a, dt_bias, decay, beta, nv, batch, sk)
//     Fused split-K reduce + softplus + exp + sigmoid (34 regs, 0 spills).
//     grid = (ceil(batch * nv / 128), 1, 1), block = (128, 1, 1).
// ============================================================================
.visible .entry bonsai_gdn_abd_reduce_f32(
	.param .u64 p_part, .param .u64 p_ssma, .param .u64 p_dt,
	.param .u64 p_dec, .param .u64 p_bet,
	.param .u32 p_nv, .param .u32 p_batch, .param .u32 p_sk
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<10>;
	.reg .b64 %rd<10>;
	.reg .f32 %f<16>;
	ld.param.u64 %rd0, [p_part]; ld.param.u64 %rd1, [p_ssma]; ld.param.u64 %rd2, [p_dt];
	ld.param.u64 %rd3, [p_dec]; ld.param.u64 %rd4, [p_bet];
	ld.param.u32 %r0, [p_nv]; ld.param.u32 %r1, [p_batch]; ld.param.u32 %r2, [p_sk];
	mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 7; mov.u32 %r4, %tid.x; add.u32 %r3, %r3, %r4;
	mul.lo.u32 %r5, %r1, %r0; setp.ge.u32 %p0, %r3, %r5; @%p0 bra L_r_done;
	div.u32 %r6, %r3, %r0; rem.u32 %r7, %r3, %r0;
	mul.lo.u32 %r8, %r6, 96; add.u32 %r8, %r8, %r7;
	mul.wide.u32 %rd5, %r8, 4; add.u64 %rd5, %rd0, %rd5;
	mul.lo.u32 %r9, %r1, 96; mul.wide.u32 %rd6, %r9, 4;
	mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;
	mov.u32 %r9, 0;
L_r_loop:
	ld.global.nc.f32 %f2, [%rd5+0]; add.f32 %f0, %f0, %f2;
	ld.global.nc.f32 %f3, [%rd5+192]; add.f32 %f1, %f1, %f3;
	add.u64 %rd5, %rd5, %rd6; add.u32 %r9, %r9, 1;
	setp.lt.u32 %p0, %r9, %r2; @%p0 bra L_r_loop;
	mul.wide.u32 %rd7, %r7, 4;
	add.u64 %rd8, %rd1, %rd7; ld.global.nc.f32 %f4, [%rd8];
	add.u64 %rd8, %rd2, %rd7; ld.global.nc.f32 %f5, [%rd8];
	add.f32 %f6, %f0, %f5; abs.f32 %f7, %f6; neg.f32 %f7, %f7;
	mul.f32 %f8, %f7, 0f3fb8aa3b; ex2.approx.f32 %f9, %f8;
	add.f32 %f9, %f9, 0f3f800000; lg2.approx.f32 %f10, %f9; mul.f32 %f10, %f10, 0f3f317218;
	max.f32 %f11, %f6, 0f00000000; add.f32 %f11, %f11, %f10;
	mul.f32 %f12, %f4, %f11; mul.f32 %f12, %f12, 0f3fb8aa3b; ex2.approx.f32 %f13, %f12;
	neg.f32 %f14, %f1; mul.f32 %f14, %f14, 0f3fb8aa3b; ex2.approx.f32 %f15, %f14;
	add.f32 %f15, %f15, 0f3f800000; div.rn.f32 %f15, 0f3f800000, %f15;
	mul.wide.u32 %rd7, %r3, 4;
	add.u64 %rd8, %rd3, %rd7; st.global.f32 [%rd8], %f13;
	add.u64 %rd8, %rd4, %rd7; st.global.f32 [%rd8], %f15;
L_r_done:
	ret;
}


// ============================================================================
// 32. bonsai_gdn_splitk_conv_silu_batch_f32(part, conv_hist, conv_w, out,
//         conv_hist_snap, replay_qkv, channels, batch, rec_mode, sk)
//     Fused Split-K reduction + causal conv1d(k=4) + SiLU + optional spec
//     snapshot/replay recording. Bit-for-bit identical to splitk_reduce +
//     bonsai_gdn_conv_silu_batch_f32.
// ============================================================================
.visible .entry bonsai_gdn_splitk_conv_silu_batch_f32(
	.param .u64 p_part, .param .u64 p_hist, .param .u64 p_w, .param .u64 p_out,
	.param .u64 p_hsnap, .param .u64 p_rqkv,
	.param .u32 p_c, .param .u32 p_batch, .param .u32 p_rec, .param .u32 p_sk
)
{
	.reg .pred %p<7>;
	.reg .b32 %r<18>;
	.reg .b64 %rd<26>;
	.reg .f32 %f<36>;

	ld.param.u64 %rd1, [p_part]; ld.param.u64 %rd2, [p_hist]; ld.param.u64 %rd3, [p_w];
	ld.param.u64 %rd4, [p_out];  ld.param.u64 %rd5, [p_hsnap]; ld.param.u64 %rd6, [p_rqkv];
	ld.param.u32 %r1, [p_c]; ld.param.u32 %r2, [p_batch]; ld.param.u32 %r3, [p_rec]; ld.param.u32 %r15, [p_sk];

	mov.u32 %r4, %ctaid.x; mov.u32 %r5, %ntid.x; mov.u32 %r6, %tid.x;
	mad.lo.u32 %r7, %r4, %r5, %r6;
	setp.ge.u32 %p1, %r7, %r1; @%p1 bra LSC_done;
	mov.u32 %r10, %ctaid.y; mul.lo.u32 %r8, %r10, 16;
	setp.ge.u32 %p1, %r8, %r2; @%p1 bra LSC_done;
	add.u32 %r11, %r8, 16; min.u32 %r11, %r11, %r2;

	mul.wide.u32 %rd7, %r7, 16; add.u64 %rd8, %rd3, %rd7;
	ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd8];

	mul.wide.u32 %rd9, %r1, 4;                         // c_bytes
	mul.wide.u32 %rd10, %r7, 4;                        // c * 4
	mul.lo.u32 %r16, %r2, %r1; mul.wide.u32 %rd20, %r16, 4; // slice_stride = batch * c * 4
	add.u64 %rd11, %rd2, %rd10;
	mul.wide.u32 %rd16, %r8, %r1; shl.b64 %rd16, %rd16, 2;
	add.u64 %rd13, %rd1, %rd10; add.u64 %rd13, %rd13, %rd16;
	add.u64 %rd14, %rd4, %rd10; add.u64 %rd14, %rd14, %rd16;
	add.u64 %rd15, %rd6, %rd10; add.u64 %rd15, %rd15, %rd16;
	setp.eq.u32 %p3, %r3, 1; @%p3 sub.u64 %rd15, %rd15, %rd9;

	setp.eq.u32 %p4, %r8, 0; @!%p4 bra LSC_own;
	add.u64 %rd17, %rd5, %rd10; setp.ge.u32 %p3, %r3, 2; selp.u64 %rd12, %rd17, %rd11, %p3;
	ld.global.f32 %f4, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.f32 %f5, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.f32 %f6, [%rd12];
	bra LSC_go;
LSC_own:
	sub.u64 %rd18, %rd13, %rd9; sub.u64 %rd18, %rd18, %rd9; sub.u64 %rd18, %rd18, %rd9; // part[t0-3, c]
	mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000;
	mov.u32 %r17, 0;
LSC_own_sk:
	setp.ge.u32 %p5, %r17, %r15; @%p5 bra LSC_go;
	add.u64 %rd12, %rd18, %rd9; add.u64 %rd19, %rd12, %rd9;
	ld.global.nc.f32 %f24, [%rd18]; ld.global.nc.f32 %f25, [%rd12]; ld.global.nc.f32 %f26, [%rd19];
	add.f32 %f4, %f4, %f24; add.f32 %f5, %f5, %f25; add.f32 %f6, %f6, %f26;
	add.u64 %rd18, %rd18, %rd20; add.u32 %r17, %r17, 1; bra LSC_own_sk;
LSC_go:
	and.b32 %r12, %r3, 1; setp.ne.u32 %p2, %r12, 0; // record replay_qkv (1 or 3)
	setp.eq.u32 %p4, %r3, 3;                        // ping_pong: also record slot 0
	setp.eq.u32 %p6, %r3, 1;                        // record_spec: snapshot post-t0 to hsnap

LSC_wide8:
	add.u32 %r9, %r8, 8; setp.gt.u32 %p1, %r9, %r11; @%p1 bra LSC_wide4;
	// Sum sk slices for 8 tokens -> %f16..%f23 (fast-path sk=2 and sk=4!)
	setp.eq.u32 %p5, %r15, 2; @%p5 bra LSC_w8_sk2;
	setp.eq.u32 %p5, %r15, 4; @%p5 bra LSC_w8_sk4;
	mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000; mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000;
	mov.f32 %f20, 0f00000000; mov.f32 %f21, 0f00000000; mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000;
	mov.u64 %rd18, %rd13; mov.u32 %r17, 0;
LSC_w8_gen:
	setp.ge.u32 %p5, %r17, %r15; @%p5 bra LSC_w8_lddone;
	mov.u64 %rd12, %rd18;
	ld.global.nc.f32 %f24, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f25, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f26, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f27, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f28, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f29, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f30, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f31, [%rd12];
	add.f32 %f16, %f16, %f24; add.f32 %f17, %f17, %f25; add.f32 %f18, %f18, %f26; add.f32 %f19, %f19, %f27;
	add.f32 %f20, %f20, %f28; add.f32 %f21, %f21, %f29; add.f32 %f22, %f22, %f30; add.f32 %f23, %f23, %f31;
	add.u64 %rd18, %rd18, %rd20; add.u32 %r17, %r17, 1; bra LSC_w8_gen;
LSC_w8_sk2:
	mov.u64 %rd12, %rd13; add.u64 %rd18, %rd13, %rd20;
	ld.global.nc.f32 %f16, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f17, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f18, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f19, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f20, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f21, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f22, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f23, [%rd12];
	ld.global.nc.f32 %f24, [%rd18]; add.u64 %rd18, %rd18, %rd9;
	ld.global.nc.f32 %f25, [%rd18]; add.u64 %rd18, %rd18, %rd9;
	ld.global.nc.f32 %f26, [%rd18]; add.u64 %rd18, %rd18, %rd9;
	ld.global.nc.f32 %f27, [%rd18]; add.u64 %rd18, %rd18, %rd9;
	ld.global.nc.f32 %f28, [%rd18]; add.u64 %rd18, %rd18, %rd9;
	ld.global.nc.f32 %f29, [%rd18]; add.u64 %rd18, %rd18, %rd9;
	ld.global.nc.f32 %f30, [%rd18]; add.u64 %rd18, %rd18, %rd9;
	ld.global.nc.f32 %f31, [%rd18];
	add.f32 %f16, %f16, %f24; add.f32 %f17, %f17, %f25; add.f32 %f18, %f18, %f26; add.f32 %f19, %f19, %f27;
	add.f32 %f20, %f20, %f28; add.f32 %f21, %f21, %f29; add.f32 %f22, %f22, %f30; add.f32 %f23, %f23, %f31;
	add.f32 %f16, %f16, 0f00000000; add.f32 %f17, %f17, 0f00000000; add.f32 %f18, %f18, 0f00000000; add.f32 %f19, %f19, 0f00000000;
	add.f32 %f20, %f20, 0f00000000; add.f32 %f21, %f21, 0f00000000; add.f32 %f22, %f22, 0f00000000; add.f32 %f23, %f23, 0f00000000;
	bra LSC_w8_lddone;
LSC_w8_sk4:
	mov.u64 %rd12, %rd13; add.u64 %rd18, %rd13, %rd20; add.u64 %rd19, %rd18, %rd20; add.u64 %rd21, %rd19, %rd20;
	ld.global.nc.f32 %f16, [%rd12]; add.u64 %rd12, %rd12, %rd9; ld.global.nc.f32 %f17, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f18, [%rd12]; add.u64 %rd12, %rd12, %rd9; ld.global.nc.f32 %f19, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f20, [%rd12]; add.u64 %rd12, %rd12, %rd9; ld.global.nc.f32 %f21, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f22, [%rd12]; add.u64 %rd12, %rd12, %rd9; ld.global.nc.f32 %f23, [%rd12];
	ld.global.nc.f32 %f24, [%rd18]; add.u64 %rd18, %rd18, %rd9; ld.global.nc.f32 %f25, [%rd18]; add.u64 %rd18, %rd18, %rd9;
	ld.global.nc.f32 %f26, [%rd18]; add.u64 %rd18, %rd18, %rd9; ld.global.nc.f32 %f27, [%rd18]; add.u64 %rd18, %rd18, %rd9;
	ld.global.nc.f32 %f28, [%rd18]; add.u64 %rd18, %rd18, %rd9; ld.global.nc.f32 %f29, [%rd18]; add.u64 %rd18, %rd18, %rd9;
	ld.global.nc.f32 %f30, [%rd18]; add.u64 %rd18, %rd18, %rd9; ld.global.nc.f32 %f31, [%rd18];
	add.f32 %f16, %f16, %f24; add.f32 %f17, %f17, %f25; add.f32 %f18, %f18, %f26; add.f32 %f19, %f19, %f27;
	add.f32 %f20, %f20, %f28; add.f32 %f21, %f21, %f29; add.f32 %f22, %f22, %f30; add.f32 %f23, %f23, %f31;
	ld.global.nc.f32 %f24, [%rd19]; add.u64 %rd19, %rd19, %rd9; ld.global.nc.f32 %f25, [%rd19]; add.u64 %rd19, %rd19, %rd9;
	ld.global.nc.f32 %f26, [%rd19]; add.u64 %rd19, %rd19, %rd9; ld.global.nc.f32 %f27, [%rd19]; add.u64 %rd19, %rd19, %rd9;
	ld.global.nc.f32 %f28, [%rd19]; add.u64 %rd19, %rd19, %rd9; ld.global.nc.f32 %f29, [%rd19]; add.u64 %rd19, %rd19, %rd9;
	ld.global.nc.f32 %f30, [%rd19]; add.u64 %rd19, %rd19, %rd9; ld.global.nc.f32 %f31, [%rd19];
	add.f32 %f16, %f16, %f24; add.f32 %f17, %f17, %f25; add.f32 %f18, %f18, %f26; add.f32 %f19, %f19, %f27;
	add.f32 %f20, %f20, %f28; add.f32 %f21, %f21, %f29; add.f32 %f22, %f22, %f30; add.f32 %f23, %f23, %f31;
	ld.global.nc.f32 %f24, [%rd21]; add.u64 %rd21, %rd21, %rd9; ld.global.nc.f32 %f25, [%rd21]; add.u64 %rd21, %rd21, %rd9;
	ld.global.nc.f32 %f26, [%rd21]; add.u64 %rd21, %rd21, %rd9; ld.global.nc.f32 %f27, [%rd21]; add.u64 %rd21, %rd21, %rd9;
	ld.global.nc.f32 %f28, [%rd21]; add.u64 %rd21, %rd21, %rd9; ld.global.nc.f32 %f29, [%rd21]; add.u64 %rd21, %rd21, %rd9;
	ld.global.nc.f32 %f30, [%rd21]; add.u64 %rd21, %rd21, %rd9; ld.global.nc.f32 %f31, [%rd21];
	add.f32 %f16, %f16, %f24; add.f32 %f17, %f17, %f25; add.f32 %f18, %f18, %f26; add.f32 %f19, %f19, %f27;
	add.f32 %f20, %f20, %f28; add.f32 %f21, %f21, %f29; add.f32 %f22, %f22, %f30; add.f32 %f23, %f23, %f31;
	add.f32 %f16, %f16, 0f00000000; add.f32 %f17, %f17, 0f00000000; add.f32 %f18, %f18, 0f00000000; add.f32 %f19, %f19, 0f00000000;
	add.f32 %f20, %f20, 0f00000000; add.f32 %f21, %f21, 0f00000000; add.f32 %f22, %f22, 0f00000000; add.f32 %f23, %f23, 0f00000000;
LSC_w8_lddone:
	shl.b64 %rd18, %rd9, 3; add.u64 %rd13, %rd13, %rd18;
	setp.ge.u32 %p3, %r8, 1; or.pred %p3, %p3, %p4; and.pred %p3, %p3, %p2;
	@%p3 st.global.f32 [%rd15], %f16; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f17; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f18; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f19; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f20; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f21; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f22; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f23; add.u64 %rd15, %rd15, %rd9;
	setp.eq.u32 %p3, %r8, 0; and.pred %p3, %p3, %p6; @!%p3 bra LSC_conv8;
	add.u64 %rd12, %rd5, %rd10;
	st.global.f32 [%rd12], %f5; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f6; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f16;
LSC_conv8:
	mul.f32 %f8, %f4, %f0; fma.rn.f32 %f8, %f5, %f1, %f8; fma.rn.f32 %f8, %f6, %f2, %f8; fma.rn.f32 %f8, %f16, %f3, %f8;
	neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; max.f32 %f9, %f9, 0fC2FE0000; min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 0f3F800000; rcp.rn.f32 %f10, %f10; mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f5, %f0; fma.rn.f32 %f8, %f6, %f1, %f8; fma.rn.f32 %f8, %f16, %f2, %f8; fma.rn.f32 %f8, %f17, %f3, %f8;
	neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; max.f32 %f9, %f9, 0fC2FE0000; min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 0f3F800000; rcp.rn.f32 %f10, %f10; mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f6, %f0; fma.rn.f32 %f8, %f16, %f1, %f8; fma.rn.f32 %f8, %f17, %f2, %f8; fma.rn.f32 %f8, %f18, %f3, %f8;
	neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; max.f32 %f9, %f9, 0fC2FE0000; min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 0f3F800000; rcp.rn.f32 %f10, %f10; mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f16, %f0; fma.rn.f32 %f8, %f17, %f1, %f8; fma.rn.f32 %f8, %f18, %f2, %f8; fma.rn.f32 %f8, %f19, %f3, %f8;
	neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; max.f32 %f9, %f9, 0fC2FE0000; min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 0f3F800000; rcp.rn.f32 %f10, %f10; mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f17, %f0; fma.rn.f32 %f8, %f18, %f1, %f8; fma.rn.f32 %f8, %f19, %f2, %f8; fma.rn.f32 %f8, %f20, %f3, %f8;
	neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; max.f32 %f9, %f9, 0fC2FE0000; min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 0f3F800000; rcp.rn.f32 %f10, %f10; mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f18, %f0; fma.rn.f32 %f8, %f19, %f1, %f8; fma.rn.f32 %f8, %f20, %f2, %f8; fma.rn.f32 %f8, %f21, %f3, %f8;
	neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; max.f32 %f9, %f9, 0fC2FE0000; min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 0f3F800000; rcp.rn.f32 %f10, %f10; mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f19, %f0; fma.rn.f32 %f8, %f20, %f1, %f8; fma.rn.f32 %f8, %f21, %f2, %f8; fma.rn.f32 %f8, %f22, %f3, %f8;
	neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; max.f32 %f9, %f9, 0fC2FE0000; min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 0f3F800000; rcp.rn.f32 %f10, %f10; mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f20, %f0; fma.rn.f32 %f8, %f21, %f1, %f8; fma.rn.f32 %f8, %f22, %f2, %f8; fma.rn.f32 %f8, %f23, %f3, %f8;
	neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; max.f32 %f9, %f9, 0fC2FE0000; min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 0f3F800000; rcp.rn.f32 %f10, %f10; mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mov.f32 %f4, %f21; mov.f32 %f5, %f22; mov.f32 %f6, %f23;
	mov.u32 %r8, %r9; bra LSC_wide8;

LSC_wide4:
	add.u32 %r9, %r8, 4; setp.gt.u32 %p1, %r9, %r11; @%p1 bra LSC_loop;
	mov.f32 %f16, 0f00000000; mov.f32 %f17, 0f00000000; mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000;
	mov.u64 %rd18, %rd13; mov.u32 %r17, 0;
LSC_w4_gen:
	setp.ge.u32 %p5, %r17, %r15; @%p5 bra LSC_w4_lddone;
	mov.u64 %rd12, %rd18;
	ld.global.nc.f32 %f24, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f25, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f26, [%rd12]; add.u64 %rd12, %rd12, %rd9;
	ld.global.nc.f32 %f27, [%rd12];
	add.f32 %f16, %f16, %f24; add.f32 %f17, %f17, %f25; add.f32 %f18, %f18, %f26; add.f32 %f19, %f19, %f27;
	add.u64 %rd18, %rd18, %rd20; add.u32 %r17, %r17, 1; bra LSC_w4_gen;
LSC_w4_lddone:
	shl.b64 %rd18, %rd9, 2; add.u64 %rd13, %rd13, %rd18;
	setp.ge.u32 %p3, %r8, 1; or.pred %p3, %p3, %p4; and.pred %p3, %p3, %p2;
	@%p3 st.global.f32 [%rd15], %f16; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f17; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f18; add.u64 %rd15, %rd15, %rd9;
	@%p2 st.global.f32 [%rd15], %f19; add.u64 %rd15, %rd15, %rd9;
	setp.eq.u32 %p3, %r8, 0; and.pred %p3, %p3, %p6; @!%p3 bra LSC_conv4;
	add.u64 %rd12, %rd5, %rd10;
	st.global.f32 [%rd12], %f5; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f6; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f16;
LSC_conv4:
	mul.f32 %f8, %f4, %f0; fma.rn.f32 %f8, %f5, %f1, %f8; fma.rn.f32 %f8, %f6, %f2, %f8; fma.rn.f32 %f8, %f16, %f3, %f8;
	neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; max.f32 %f9, %f9, 0fC2FE0000; min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 0f3F800000; rcp.rn.f32 %f10, %f10; mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f5, %f0; fma.rn.f32 %f8, %f6, %f1, %f8; fma.rn.f32 %f8, %f16, %f2, %f8; fma.rn.f32 %f8, %f17, %f3, %f8;
	neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; max.f32 %f9, %f9, 0fC2FE0000; min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 0f3F800000; rcp.rn.f32 %f10, %f10; mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f6, %f0; fma.rn.f32 %f8, %f16, %f1, %f8; fma.rn.f32 %f8, %f17, %f2, %f8; fma.rn.f32 %f8, %f18, %f3, %f8;
	neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; max.f32 %f9, %f9, 0fC2FE0000; min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 0f3F800000; rcp.rn.f32 %f10, %f10; mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mul.f32 %f8, %f16, %f0; fma.rn.f32 %f8, %f17, %f1, %f8; fma.rn.f32 %f8, %f18, %f2, %f8; fma.rn.f32 %f8, %f19, %f3, %f8;
	neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; max.f32 %f9, %f9, 0fC2FE0000; min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 0f3F800000; rcp.rn.f32 %f10, %f10; mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11; add.u64 %rd14, %rd14, %rd9;
	mov.f32 %f4, %f17; mov.f32 %f5, %f18; mov.f32 %f6, %f19;
	mov.u32 %r8, %r9; bra LSC_wide4;

LSC_loop:
	setp.ge.u32 %p1, %r8, %r11; @%p1 bra LSC_store;
	mov.f32 %f7, 0f00000000; mov.u64 %rd18, %rd13; mov.u32 %r17, 0;
LSC_l_sk:
	setp.ge.u32 %p5, %r17, %r15; @%p5 bra LSC_l_go;
	ld.global.nc.f32 %f24, [%rd18]; add.f32 %f7, %f7, %f24;
	add.u64 %rd18, %rd18, %rd20; add.u32 %r17, %r17, 1; bra LSC_l_sk;
LSC_l_go:
	setp.ge.u32 %p3, %r8, 1; or.pred %p3, %p3, %p4; and.pred %p3, %p3, %p2; @%p3 st.global.f32 [%rd15], %f7;
	mul.f32 %f8, %f4, %f0; fma.rn.f32 %f8, %f5, %f1, %f8; fma.rn.f32 %f8, %f6, %f2, %f8; fma.rn.f32 %f8, %f7, %f3, %f8;
	neg.f32 %f9, %f8; mul.f32 %f9, %f9, 0f3FB8AA3B; max.f32 %f9, %f9, 0fC2FE0000; min.f32 %f9, %f9, 0f42FE0000;
	ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 0f3F800000; rcp.rn.f32 %f10, %f10; mul.f32 %f11, %f8, %f10;
	st.global.f32 [%rd14], %f11;
	mov.f32 %f4, %f5; mov.f32 %f5, %f6; mov.f32 %f6, %f7;
	setp.eq.u32 %p3, %r8, 0; and.pred %p3, %p3, %p6; @!%p3 bra LSC_next;
	add.u64 %rd12, %rd5, %rd10;
	st.global.f32 [%rd12], %f4; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f5; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f6;
LSC_next:
	add.u64 %rd13, %rd13, %rd9; add.u64 %rd14, %rd14, %rd9; add.u64 %rd15, %rd15, %rd9;
	add.u32 %r8, %r8, 1; bra LSC_loop;

LSC_store:
	setp.ne.u32 %p1, %r10, 0; @%p1 bra LSC_done;
	setp.eq.u32 %p1, %r11, %r2; @%p1 bra LSC_hist;
	sub.u32 %r12, %r2, 3; mul.wide.u32 %rd16, %r12, %r1; shl.b64 %rd16, %rd16, 2;
	add.u64 %rd18, %rd1, %rd10; add.u64 %rd18, %rd18, %rd16;
	mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000; mov.f32 %f6, 0f00000000;
	mov.u32 %r17, 0;
LSC_st_sk:
	setp.ge.u32 %p5, %r17, %r15; @%p5 bra LSC_hist;
	add.u64 %rd12, %rd18, %rd9; add.u64 %rd19, %rd12, %rd9;
	ld.global.nc.f32 %f24, [%rd18]; ld.global.nc.f32 %f25, [%rd12]; ld.global.nc.f32 %f26, [%rd19];
	add.f32 %f4, %f4, %f24; add.f32 %f5, %f5, %f25; add.f32 %f6, %f6, %f26;
	add.u64 %rd18, %rd18, %rd20; add.u32 %r17, %r17, 1; bra LSC_st_sk;
LSC_hist:
	st.global.f32 [%rd11], %f4; add.u64 %rd12, %rd11, %rd9;
	st.global.f32 [%rd12], %f5; add.u64 %rd12, %rd12, %rd9;
	st.global.f32 [%rd12], %f6;
LSC_done:
	ret;
}

// ============================================================================
// 33. bonsai_gdn_step_tiled_batch_v4(state, state_snap, q_b, k_b, conv_out_b,
//         decay_b, beta_b, y_b, conv_c, qk_len, nk, nv, hd, batch, rec_mode)
//     Coalesced 4x LDG.128/STG.128 GDN recurrence with double-buffered 2 KiB
//     cooperative sm_k/sm_q (1 bar.sync per token!), 3-shfl in-reg reduction
//     (4x fewer shfls), and Ping-Pong rec_mode == 3 (reads state_snap, writes
//     state, no extra 151 MB snap write). Dispatched for ALL batch >= 1 so
//     plain decode, rollback replay, and speculative verify share exact bits.
// ============================================================================
.visible .entry bonsai_gdn_step_tiled_batch_v4(
	.param .u64 p_state, .param .u64 p_ssnap, .param .u64 p_qb, .param .u64 p_kb,
	.param .u64 p_conv, .param .u64 p_decb, .param .u64 p_betb, .param .u64 p_yb,
	.param .u32 p_convc, .param .u32 p_qklen, .param .u32 p_nk, .param .u32 p_nv,
	.param .u32 p_hd, .param .u32 p_batch, .param .u32 p_rec
)
	.maxntid 128, 1, 1
{
	.shared .align 16 .f32 sm_k[256];
	.shared .align 16 .f32 sm_q[256];
	.reg .pred %p<6>;
	.reg .b32 %r<32>;
	.reg .b64 %rd<26>;
	.reg .f32 %f<48>;

	ld.param.u64 %rd1, [p_state]; ld.param.u64 %rd2, [p_ssnap];
	ld.param.u64 %rd3, [p_qb];    ld.param.u64 %rd4, [p_kb];
	ld.param.u64 %rd5, [p_conv];  ld.param.u64 %rd6, [p_decb];
	ld.param.u64 %rd7, [p_betb];  ld.param.u64 %rd8, [p_yb];
	ld.param.u32 %r1, [p_convc];  ld.param.u32 %r2, [p_qklen];
	ld.param.u32 %r3, [p_nk];     ld.param.u32 %r4, [p_nv];
	ld.param.u32 %r5, [p_hd];     ld.param.u32 %r6, [p_batch];
	ld.param.u32 %r7, [p_rec];

	mov.u32 %r8, %ctaid.x; mov.u32 %r9, %ctaid.y; mov.u32 %r10, %tid.x;
	shr.u32 %r11, %r10, 3; and.b32 %r12, %r10, 7;
	shl.b32 %r13, %r9, 4; add.u32 %r13, %r13, %r11;
	setp.ge.u32 %p1, %r8, %r4;  @%p1 bra GV4_done;
	setp.ge.u32 %p1, %r13, %r5; @%p1 bra GV4_done;

	rem.u32 %r14, %r8, %r3;
	shl.b32 %r15, %r8, 7; add.u32 %r15, %r15, %r13;

	// Coalesced LDG.128 state row offset: ((hv*128 + r)*128 + 4*j) * 4; +128B per m=0..3.
	shl.b32 %r16, %r15, 7; shl.b32 %r19, %r12, 2; add.u32 %r16, %r16, %r19;
	mul.wide.u32 %rd9, %r16, 4;
	add.u64 %rd10, %rd1, %rd9; add.u64 %rd11, %rd2, %rd9;
	setp.ge.u32 %p3, %r7, 2; selp.u64 %rd12, %rd11, %rd10, %p3;

	// 4x coalesced 128-bit loads = ONE exact 128 B cache line per group of 8 threads.
	ld.global.v4.f32 {%f16, %f17, %f18, %f19}, [%rd12 +   0];
	ld.global.v4.f32 {%f20, %f21, %f22, %f23}, [%rd12 + 128];
	ld.global.v4.f32 {%f24, %f25, %f26, %f27}, [%rd12 + 256];
	ld.global.v4.f32 {%f28, %f29, %f30, %f31}, [%rd12 + 384];

	// Cooperative CTA load of permuted q_b/k_b: tid (0..127) reads slot tid -> un-permuted col (tid&15)*8 + (tid>>4).
	shl.b32 %r16, %r14, 7; add.u32 %r16, %r16, %r10;
	mul.wide.u32 %rd12, %r16, 4;
	add.u64 %rd13, %rd3, %rd12; add.u64 %rd14, %rd4, %rd12;
	mul.wide.u32 %rd15, %r2, 4;
	and.b32 %r20, %r10, 15; shl.b32 %r20, %r20, 3; shr.u32 %r21, %r10, 4; or.b32 %r20, %r20, %r21;
	shl.b32 %r20, %r20, 2; // byte offset in sm_k / sm_q for store
	mov.u32 %r22, sm_k; add.u32 %r23, %r22, %r20;
	mov.u32 %r24, sm_q; add.u32 %r25, %r24, %r20;
	shl.b32 %r20, %r12, 4; // j * 16 B for v4 load
	add.u32 %r22, %r22, %r20; // sm_k + j*16
	add.u32 %r24, %r24, %r20; // sm_q + j*16

	shl.b32 %r16, %r2, 1; add.u32 %r16, %r16, %r15; mul.wide.u32 %rd16, %r16, 4;
	add.u64 %rd17, %rd5, %rd16; mul.wide.u32 %rd18, %r1, 4;
	mul.wide.u32 %rd19, %r8, 4; add.u64 %rd20, %rd6, %rd19; add.u64 %rd21, %rd7, %rd19;
	mul.wide.u32 %rd22, %r4, 4;
	setp.eq.u32 %p3, %r7, 2;
	@%p3 add.u64 %rd20, %rd20, %rd22; @%p3 add.u64 %rd21, %rd21, %rd22;
	mul.wide.u32 %rd23, %r15, 4; add.u64 %rd24, %rd8, %rd23;
	shl.b32 %r16, %r4, 7; mul.wide.u32 %rd25, %r16, 4;

	setp.eq.u32 %p2, %r7, 1; setp.eq.u32 %p4, %r12, 0;
	mov.u32 %r17, 0;
	mov.u32 %r26, 0; // double-buffer byte toggle: 0 or 512
	min.u32 %r18, %r6, 1; selp.u32 %r18, %r18, %r6, %p2;
GV4_loop:
	setp.ge.u32 %p1, %r17, %r18; @%p1 bra GV4_part;

	ld.global.nc.f32 %f3, [%rd14]; ld.global.nc.f32 %f4, [%rd13];
	add.u32 %r27, %r23, %r26; add.u32 %r28, %r25, %r26;
	st.shared.f32 [%r27], %f3; st.shared.f32 [%r28], %f4;
	ld.global.nc.f32 %f0, [%rd20]; ld.global.nc.f32 %f1, [%rd21]; ld.global.nc.f32 %f2, [%rd17];
	bar.sync 0;

	add.u32 %r29, %r22, %r26; add.u32 %r30, %r24, %r26;
	ld.shared.v4.f32 {%f32, %f33, %f34, %f35}, [%r29 +   0];
	ld.shared.v4.f32 {%f36, %f37, %f38, %f39}, [%r29 + 128];
	ld.shared.v4.f32 {%f40, %f41, %f42, %f43}, [%r29 + 256];
	ld.shared.v4.f32 {%f44, %f45, %f46, %f47}, [%r29 + 384];

	mul.f32 %f16, %f16, %f0; mul.f32 %f17, %f17, %f0; mul.f32 %f18, %f18, %f0; mul.f32 %f19, %f19, %f0;
	mul.f32 %f20, %f20, %f0; mul.f32 %f21, %f21, %f0; mul.f32 %f22, %f22, %f0; mul.f32 %f23, %f23, %f0;
	mul.f32 %f24, %f24, %f0; mul.f32 %f25, %f25, %f0; mul.f32 %f26, %f26, %f0; mul.f32 %f27, %f27, %f0;
	mul.f32 %f28, %f28, %f0; mul.f32 %f29, %f29, %f0; mul.f32 %f30, %f30, %f0; mul.f32 %f31, %f31, %f0;

	// Reduce 4 in-reg elements FIRST, then ONLY 3 shfls (4x fewer shfls!)
	mul.f32 %f8,  %f16, %f32; mul.f32 %f9,  %f17, %f33; mul.f32 %f10, %f18, %f34; mul.f32 %f11, %f19, %f35;
	fma.rn.f32 %f8,  %f20, %f36, %f8;  fma.rn.f32 %f9,  %f21, %f37, %f9;
	fma.rn.f32 %f10, %f22, %f38, %f10; fma.rn.f32 %f11, %f23, %f39, %f11;
	fma.rn.f32 %f8,  %f24, %f40, %f8;  fma.rn.f32 %f9,  %f25, %f41, %f9;
	fma.rn.f32 %f10, %f26, %f42, %f10; fma.rn.f32 %f11, %f27, %f43, %f11;
	fma.rn.f32 %f8,  %f28, %f44, %f8;  fma.rn.f32 %f9,  %f29, %f45, %f9;
	fma.rn.f32 %f10, %f30, %f46, %f10; fma.rn.f32 %f11, %f31, %f47, %f11;
	add.f32 %f8, %f8, %f10; add.f32 %f9, %f9, %f11; add.f32 %f8, %f8, %f9;
	shfl.sync.bfly.b32 %f12, %f8, 4, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f12;

	sub.f32 %f3, %f2, %f8; mul.f32 %f3, %f3, %f1;
	fma.rn.f32 %f16, %f3, %f32, %f16; fma.rn.f32 %f17, %f3, %f33, %f17; fma.rn.f32 %f18, %f3, %f34, %f18; fma.rn.f32 %f19, %f3, %f35, %f19;
	fma.rn.f32 %f20, %f3, %f36, %f20; fma.rn.f32 %f21, %f3, %f37, %f21; fma.rn.f32 %f22, %f3, %f38, %f22; fma.rn.f32 %f23, %f3, %f39, %f23;
	fma.rn.f32 %f24, %f3, %f40, %f24; fma.rn.f32 %f25, %f3, %f41, %f25; fma.rn.f32 %f26, %f3, %f42, %f26; fma.rn.f32 %f27, %f3, %f43, %f27;
	fma.rn.f32 %f28, %f3, %f44, %f28; fma.rn.f32 %f29, %f3, %f45, %f29; fma.rn.f32 %f30, %f3, %f46, %f30; fma.rn.f32 %f31, %f3, %f47, %f31;

	ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%r30 +   0];
	mul.f32 %f8, %f16, %f4; mul.f32 %f9, %f17, %f5; mul.f32 %f10, %f18, %f6; mul.f32 %f11, %f19, %f7;
	ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%r30 + 128];
	fma.rn.f32 %f8, %f20, %f4, %f8; fma.rn.f32 %f9, %f21, %f5, %f9; fma.rn.f32 %f10, %f22, %f6, %f10; fma.rn.f32 %f11, %f23, %f7, %f11;
	ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%r30 + 256];
	fma.rn.f32 %f8, %f24, %f4, %f8; fma.rn.f32 %f9, %f25, %f5, %f9; fma.rn.f32 %f10, %f26, %f6, %f10; fma.rn.f32 %f11, %f27, %f7, %f11;
	ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%r30 + 384];
	fma.rn.f32 %f8, %f28, %f4, %f8; fma.rn.f32 %f9, %f29, %f5, %f9; fma.rn.f32 %f10, %f30, %f6, %f10; fma.rn.f32 %f11, %f31, %f7, %f11;
	add.f32 %f8, %f8, %f10; add.f32 %f9, %f9, %f11; add.f32 %f8, %f8, %f9;
	shfl.sync.bfly.b32 %f12, %f8, 4, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	@%p4 st.global.f32 [%rd24], %f8;

	add.u64 %rd13, %rd13, %rd15; add.u64 %rd14, %rd14, %rd15;
	add.u64 %rd17, %rd17, %rd18; add.u64 %rd20, %rd20, %rd22;
	add.u64 %rd21, %rd21, %rd22; add.u64 %rd24, %rd24, %rd25;
	add.u32 %r17, %r17, 1;
	xor.b32 %r26, %r26, 512; // double-buffer toggle -> NO trailing bar.sync needed!
	bra GV4_loop;

GV4_part:
	setp.ne.u32 %p3, %r17, 0; and.pred %p3, %p3, %p2; @!%p3 bra GV4_store;
	st.global.v4.f32 [%rd11 +   0], {%f16, %f17, %f18, %f19};
	st.global.v4.f32 [%rd11 + 128], {%f20, %f21, %f22, %f23};
	st.global.v4.f32 [%rd11 + 256], {%f24, %f25, %f26, %f27};
	st.global.v4.f32 [%rd11 + 384], {%f28, %f29, %f30, %f31};
	setp.ne.u32 %p2, %r12, %r12; mov.u32 %r18, %r6; bra GV4_loop;

GV4_store:
	st.global.v4.f32 [%rd10 +   0], {%f16, %f17, %f18, %f19};
	st.global.v4.f32 [%rd10 + 128], {%f20, %f21, %f22, %f23};
	st.global.v4.f32 [%rd10 + 256], {%f24, %f25, %f26, %f27};
	st.global.v4.f32 [%rd10 + 384], {%f28, %f29, %f30, %f31};
GV4_done:
	ret;
}

// ============================================================================
// 34 & 35. Fused Split-K Q split/norm/RoPE & KV norm/RoPE/Q4_0 cache write
//     (bit-exact with bonsai_splitk_reduce_f32 + base kernels; eliminates
//     all 48/32 standalone splitk_reduce launches in FullAttn layers).
// ============================================================================
.visible .entry bonsai_splitk_q_split_norm_rope_f32(
	.param .u64 p_qfull,
	.param .u64 p_qnorm,
	.param .u64 p_invf,
	.param .u64 p_qout,
	.param .u64 p_gate,
	.param .u32 p_nheads,
	.param .u32 p_hd,
	.param .u32 p_rdim,
	.param .u64 p_pos_ptr,
	.param .f32 p_eps,
	.param .u32 p_batch,
	.param .u32 p_sk
)
{
	.shared .align 4 .f32 sm_q[256];
	.shared .align 4 .f32 sm_w[8];
	.reg .pred %p<6>;
	.reg .b32 %r<20>;
	.reg .b64 %rd<18>;
	.reg .f32 %f<20>;
	.reg .f64 %fd<8>;

	ld.param.u64 %rd1, [p_qfull];
	ld.param.u64 %rd2, [p_qnorm];
	ld.param.u64 %rd3, [p_invf];
	ld.param.u64 %rd4, [p_qout];
	ld.param.u64 %rd5, [p_gate];
	ld.param.u32 %r1, [p_nheads];
	ld.param.u32 %r2, [p_hd];
	ld.param.u32 %r3, [p_rdim];
	ld.param.u64 %rd0, [p_pos_ptr];
	ld.global.u32 %r4, [%rd0];
	ld.param.f32 %f0, [p_eps];
	ld.param.u32 %r5, [p_batch];
	ld.param.u32 %r16, [p_sk];

	mov.u32 %r6, %ctaid.x; // h
	mov.u32 %r7, %ctaid.y; // b
	mov.u32 %r8, %tid.x;   // d (0..255)
	setp.ge.u32 %p1, %r6, %r1;
	@%p1 bra L_qr_done;
	setp.ge.u32 %p1, %r7, %r5;
	@%p1 bra L_qr_done;

	// src_base = ((b * n_heads + h) * 2 * head_dim)
	mad.lo.u32 %r9, %r7, %r1, %r6; // bh
	mul.lo.u32 %r10, %r9, %r2;     // bh * hd
	shl.b32 %r11, %r10, 1;         // bh * 2 * hd
	add.u32 %r12, %r11, %r8;       // q src idx
	add.u32 %r13, %r12, %r2;       // gate src idx

	mul.lo.u32 %r17, %r5, %r1; mul.lo.u32 %r17, %r17, %r2; shl.b32 %r17, %r17, 1;
	mul.wide.u32 %rd14, %r17, 4; // slice_stride_bytes = batch * n_heads * 2 * hd * 4
	mul.wide.u32 %rd6, %r12, 4; add.u64 %rd15, %rd1, %rd6;
	mul.wide.u32 %rd6, %r13, 4; add.u64 %rd16, %rd1, %rd6;
	mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.u32 %r18, 0;
L_qr_sk:
	setp.ge.u32 %p5, %r18, %r16; @%p5 bra L_qr_sk_done;
	ld.global.nc.f32 %f18, [%rd15]; add.f32 %f1, %f1, %f18;
	ld.global.nc.f32 %f19, [%rd16]; add.f32 %f2, %f2, %f19;
	add.u64 %rd15, %rd15, %rd14; add.u64 %rd16, %rd16, %rd14;
	add.u32 %r18, %r18, 1; bra L_qr_sk;
L_qr_sk_done:

	// Store gate directly
	add.u32 %r14, %r10, %r8;       // dst idx = bh * hd + d
	mul.wide.u32 %rd8, %r14, 4;
	add.u64 %rd9, %rd5, %rd8;
	st.global.f32 [%rd9], %f2;

	// RMSNorm reduction across 256 threads
	mul.f32 %f3, %f1, %f1;
	shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f4;

	shr.u32 %r12, %r8, 5;  // warp (0..7)
	and.b32 %r13, %r8, 31; // lane
	setp.eq.u32 %p2, %r13, 0;
	@!%p2 bra L_qr_sync1;
	mov.u64 %rd10, sm_w;
	mul.wide.u32 %rd11, %r12, 4;
	add.u64 %rd10, %rd10, %rd11;
	st.shared.f32 [%rd10], %f3;
L_qr_sync1:
	bar.sync 0;

	ld.shared.f32 %f5, [sm_w + 0];
	ld.shared.f32 %f6, [sm_w + 4];  add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 8];  add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 12]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 16]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 20]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 24]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 28]; add.f32 %f5, %f5, %f6;

	cvt.rn.f32.u32 %f7, %r2;
	div.rn.f32 %f5, %f5, %f7;
	add.f32 %f5, %f5, %f0;
	sqrt.rn.f32 %f5, %f5;
	div.rn.f32 %f5, 0f3f800000, %f5;

	mul.wide.u32 %rd10, %r8, 4;
	add.u64 %rd11, %rd2, %rd10;
	ld.global.f32 %f8, [%rd11]; // q_norm[d]
	mul.f32 %f9, %f1, %f5;
	mul.f32 %f9, %f9, %f8;

	// Store normed q into sm_q[d]
	mov.u64 %rd12, sm_q;
	add.u64 %rd12, %rd12, %rd10;
	st.shared.f32 [%rd12], %f9;
	bar.sync 0;

	// Partial NeoX RoPE on d < rope_dim (pairs: i and i + half)
	setp.ge.u32 %p3, %r8, %r3;
	@%p3 bra L_qr_write;

	shr.u32 %r12, %r3, 1; // half = rope_dim / 2
	setp.lt.u32 %p4, %r8, %r12;
	selp.u32 %r13, %r8, %r8, %p4;
	@!%p4 sub.u32 %r13, %r8, %r12; // pair index i in 0..half-1

	// theta_f64 = f64(pos_base + b) * inv_freq_f64[i], reduced mod 2*pi in f64
	add.u32 %r15, %r4, %r7;
	cvt.rn.f64.u32 %fd0, %r15;
	mul.wide.u32 %rd12, %r13, 8;
	add.u64 %rd13, %rd3, %rd12;
	ld.global.f64 %fd1, [%rd13];
	mul.rn.f64 %fd2, %fd0, %fd1;
	// inv_2pi = 0.15915494309189533577 = 0d3fc45f306dc9c883
	// two_pi  = 6.28318530717958647693 = 0d401921fb54442d18
	mul.rn.f64 %fd3, %fd2, 0d3fc45f306dc9c883;
	cvt.rni.f64.f64 %fd4, %fd3;
	neg.f64 %fd4, %fd4;
	fma.rn.f64 %fd5, %fd4, 0d401921fb54442d18, %fd2;
	cvt.rn.f32.f64 %f10, %fd5;
	sin.approx.f32 %f11, %f10;
	cos.approx.f32 %f12, %f10;

	mov.u64 %rd12, sm_q;
	mul.wide.u32 %rd13, %r13, 4;
	add.u64 %rd13, %rd12, %rd13;
	ld.shared.f32 %f13, [%rd13]; // q_lo
	add.u32 %r15, %r13, %r12;
	mul.wide.u32 %rd13, %r15, 4;
	add.u64 %rd13, %rd12, %rd13;
	ld.shared.f32 %f14, [%rd13]; // q_hi

	// If d < half: lo * c - hi * s; else: lo * s + hi * c
	mul.f32 %f15, %f13, %f12;
	mul.f32 %f16, %f14, %f11;
	sub.f32 %f15, %f15, %f16;

	mul.f32 %f16, %f13, %f11;
	fma.rn.f32 %f16, %f14, %f12, %f16;

	selp.f32 %f9, %f15, %f16, %p4;

L_qr_write:
	add.u64 %rd9, %rd4, %rd8;
	st.global.f32 [%rd9], %f9;

L_qr_done:
	ret;
}
.visible .entry bonsai_splitk_kv_norm_rope_q4_write_f32(
	.param .u64 p_kin,
	.param .u64 p_vin,
	.param .u64 p_knorm,
	.param .u64 p_invf,
	.param .u64 p_kcache,
	.param .u64 p_vcache,
	.param .u32 p_nkv,
	.param .u32 p_hd,
	.param .u32 p_rdim,
	.param .u64 p_pos_ptr,
	.param .u32 p_maxseq,
	.param .f32 p_eps,
	.param .u32 p_batch,
	.param .u32 p_sk
)
{
	.shared .align 4 .f32 sm_k[256];
	.shared .align 4 .f32 sm_w[8];
	.reg .pred %p<7>;
	.reg .b16 %h<4>;
	.reg .b32 %r<26>;
	.reg .b64 %rd<22>;
	.reg .f32 %f<26>;
	.reg .f64 %fd<8>;

	ld.param.u64 %rd1, [p_kin];
	ld.param.u64 %rd2, [p_vin];
	ld.param.u64 %rd3, [p_knorm];
	ld.param.u64 %rd4, [p_invf];
	ld.param.u64 %rd5, [p_kcache];
	ld.param.u64 %rd6, [p_vcache];
	ld.param.u32 %r1, [p_nkv];
	ld.param.u32 %r2, [p_hd];
	ld.param.u32 %r3, [p_rdim];
	ld.param.u64 %rd0, [p_pos_ptr];
	ld.global.u32 %r4, [%rd0];
	ld.param.u32 %r5, [p_maxseq];
	ld.param.f32 %f0, [p_eps];
	ld.param.u32 %r6, [p_batch];
	ld.param.u32 %r22, [p_sk];

	mov.u32 %r7, %ctaid.x; // hkv
	mov.u32 %r8, %ctaid.y; // b
	mov.u32 %r9, %tid.x;   // d (0..255)
	setp.ge.u32 %p1, %r7, %r1;
	@%p1 bra L_kv_done;
	setp.ge.u32 %p1, %r8, %r6;
	@%p1 bra L_kv_done;

	mad.lo.u32 %r10, %r8, %r1, %r7; // bh
	mad.lo.u32 %r11, %r10, %r2, %r9; // bh * hd + d
	mul.lo.u32 %r23, %r6, %r1; mul.lo.u32 %r23, %r23, %r2;
	mul.wide.u32 %rd18, %r23, 4; // slice_stride_bytes = batch * n_kv * hd * 4
	mul.wide.u32 %rd7, %r11, 4;
	add.u64 %rd19, %rd1, %rd7; add.u64 %rd20, %rd2, %rd7;
	mov.f32 %f1, 0f00000000; mov.f32 %f2, 0f00000000; mov.u32 %r24, 0;
L_kv_sk:
	setp.ge.u32 %p6, %r24, %r22; @%p6 bra L_kv_sk_done;
	ld.global.nc.f32 %f24, [%rd19]; add.f32 %f1, %f1, %f24;
	ld.global.nc.f32 %f25, [%rd20]; add.f32 %f2, %f2, %f25;
	add.u64 %rd19, %rd19, %rd18; add.u64 %rd20, %rd20, %rd18;
	add.u32 %r24, %r24, 1; bra L_kv_sk;
L_kv_sk_done:

	// RMSNorm on K across 256 threads
	mul.f32 %f3, %f1, %f1;
	shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f4;

	shr.u32 %r12, %r9, 5;  // warp (0..7) = Q4_0 block index within head_dim=256
	and.b32 %r13, %r9, 31; // lane (0..31)
	setp.eq.u32 %p2, %r13, 0;
	@!%p2 bra L_kv_sync1;
	mov.u64 %rd9, sm_w;
	mul.wide.u32 %rd10, %r12, 4;
	add.u64 %rd9, %rd9, %rd10;
	st.shared.f32 [%rd9], %f3;
L_kv_sync1:
	bar.sync 0;

	ld.shared.f32 %f5, [sm_w + 0];
	ld.shared.f32 %f6, [sm_w + 4];  add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 8];  add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 12]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 16]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 20]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 24]; add.f32 %f5, %f5, %f6;
	ld.shared.f32 %f6, [sm_w + 28]; add.f32 %f5, %f5, %f6;

	cvt.rn.f32.u32 %f7, %r2;
	div.rn.f32 %f5, %f5, %f7;
	add.f32 %f5, %f5, %f0;
	sqrt.rn.f32 %f5, %f5;
	div.rn.f32 %f5, 0f3f800000, %f5;

	mul.wide.u32 %rd9, %r9, 4;
	add.u64 %rd10, %rd3, %rd9;
	ld.global.f32 %f8, [%rd10]; // k_norm[d]
	mul.f32 %f9, %f1, %f5;
	mul.f32 %f9, %f9, %f8;

	mov.u64 %rd11, sm_k;
	add.u64 %rd11, %rd11, %rd9;
	st.shared.f32 [%rd11], %f9;
	bar.sync 0;

	// Partial NeoX RoPE on K
	setp.ge.u32 %p3, %r9, %r3;
	@%p3 bra L_kv_q4;

	shr.u32 %r14, %r3, 1; // half
	setp.lt.u32 %p4, %r9, %r14;
	selp.u32 %r15, %r9, %r9, %p4;
	@!%p4 sub.u32 %r15, %r9, %r14;

	add.u32 %r16, %r4, %r8;
	cvt.rn.f64.u32 %fd0, %r16;
	mul.wide.u32 %rd11, %r15, 8;
	add.u64 %rd12, %rd4, %rd11;
	ld.global.f64 %fd1, [%rd12];
	mul.rn.f64 %fd2, %fd0, %fd1;
	mul.rn.f64 %fd3, %fd2, 0d3fc45f306dc9c883;
	cvt.rni.f64.f64 %fd4, %fd3;
	neg.f64 %fd4, %fd4;
	fma.rn.f64 %fd5, %fd4, 0d401921fb54442d18, %fd2;
	cvt.rn.f32.f64 %f10, %fd5;
	sin.approx.f32 %f11, %f10;
	cos.approx.f32 %f12, %f10;

	mov.u64 %rd11, sm_k;
	mul.wide.u32 %rd12, %r15, 4;
	add.u64 %rd12, %rd11, %rd12;
	ld.shared.f32 %f13, [%rd12];
	add.u32 %r16, %r15, %r14;
	mul.wide.u32 %rd12, %r16, 4;
	add.u64 %rd12, %rd11, %rd12;
	ld.shared.f32 %f14, [%rd12];

	mul.f32 %f15, %f13, %f12;
	mul.f32 %f16, %f14, %f11;
	sub.f32 %f15, %f15, %f16;

	mul.f32 %f16, %f13, %f11;
	fma.rn.f32 %f16, %f14, %f12, %f16;
	selp.f32 %f9, %f15, %f16, %p4;

L_kv_q4:
	// Destination byte offset for [hkv, pos_base + b, warp]:
	// row_idx = hkv * max_seq + (pos_base + b)
	// blk_off = row_idx * 144 + warp * 18
	add.u32 %r16, %r4, %r8; // pos
	mul.wide.u32 %rd13, %r7, %r5;
	cvt.u64.u32 %rd14, %r16;
	add.u64 %rd13, %rd13, %rd14;
	mul.lo.u64 %rd13, %rd13, 144;
	mul.wide.u32 %rd14, %r12, 18;
	add.u64 %rd13, %rd13, %rd14;

	add.u64 %rd15, %rd5, %rd13; // k_blk_ptr
	add.u64 %rd16, %rd6, %rd13; // v_blk_ptr

	// --- Quantize K (%f9) across warp (32 lanes -> 1 Q4_0 block) ---
	abs.f32 %f17, %f9;
	shfl.sync.bfly.b32 %f18, %f17, 16, 31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 8,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 4,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 2,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 1,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	// d = amax / 7.0
	div.rn.f32 %f19, %f17, 0f40e00000;
	cvt.rn.f16.f32 %h0, %f19;
	cvt.f32.f16 %f19, %h0; // quantize using exact stored f16 scale
	setp.gt.f32 %p5, %f19, 0f00000000;
	div.rn.f32 %f20, 0f3f800000, %f19;
	selp.f32 %f20, %f20, 0f00000000, %p5;

	mul.f32 %f21, %f9, %f20;
	add.f32 %f21, %f21, 0f41000000; // + 8.0
	cvt.rni.s32.f32 %r17, %f21;
	max.s32 %r17, %r17, 0;
	min.s32 %r17, %r17, 15;
	shfl.sync.down.b32 %r18, %r17, 16, 31, 0xffffffff;

	@%p2 st.global.u16 [%rd15], %h0;
	setp.lt.u32 %p5, %r13, 16;
	@!%p5 bra L_kv_q4_v;
	shl.b32 %r18, %r18, 4;
	or.b32 %r19, %r17, %r18;
	add.u32 %r20, %r13, 2;
	cvt.u64.u32 %rd17, %r20;
	add.u64 %rd17, %rd15, %rd17;
	st.global.u8 [%rd17], %r19;

L_kv_q4_v:
	// --- Quantize V (%f2) across warp (32 lanes -> 1 Q4_0 block) ---
	abs.f32 %f17, %f2;
	shfl.sync.bfly.b32 %f18, %f17, 16, 31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 8,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 4,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 2,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	shfl.sync.bfly.b32 %f18, %f17, 1,  31, 0xffffffff; max.f32 %f17, %f17, %f18;
	div.rn.f32 %f19, %f17, 0f40e00000;
	cvt.rn.f16.f32 %h1, %f19;
	cvt.f32.f16 %f19, %h1;
	setp.gt.f32 %p5, %f19, 0f00000000;
	div.rn.f32 %f20, 0f3f800000, %f19;
	selp.f32 %f20, %f20, 0f00000000, %p5;

	mul.f32 %f21, %f2, %f20;
	add.f32 %f21, %f21, 0f41000000;
	cvt.rni.s32.f32 %r17, %f21;
	max.s32 %r17, %r17, 0;
	min.s32 %r17, %r17, 15;
	shfl.sync.down.b32 %r18, %r17, 16, 31, 0xffffffff;

	@%p2 st.global.u16 [%rd16], %h1;
	setp.lt.u32 %p5, %r13, 16;
	@!%p5 bra L_kv_done;
	shl.b32 %r18, %r18, 4;
	or.b32 %r19, %r17, %r18;
	add.u32 %r20, %r13, 2;
	cvt.u64.u32 %rd17, %r20;
	add.u64 %rd17, %rd16, %rd17;
	st.global.u8 [%rd17], %r19;

L_kv_done:
	ret;
}

// ============================================================================
// 36. bonsai_embed_ptq1_fwht_inv_f32(w, tok, signs, out, hidden, batch)
//     Fused PTQ1_0 embedding unpack + 1024-pt inverse FWHT + signs.
//     Bit-exact with bonsai_embed_ptq1_f32 + fwht_1024_sign_f32(Inverse).
//     Grid: (hidden / 1024, batch, 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry bonsai_embed_ptq1_fwht_inv_f32(
	.param .u64 p_w,
	.param .u64 p_tok,
	.param .u64 p_signs,
	.param .u64 p_out,
	.param .u32 p_hidden,
	.param .u32 p_batch
) {
	.shared .align 16 .f32 smem[1024];
	.reg .pred %p<8>;
	.reg .b16 %h<2>;
	.reg .b32 %r<34>;
	.reg .b64 %rd<14>;
	.reg .f32 %f<16>;

	ld.param.u64 %rd0, [p_w];
	ld.param.u64 %rd1, [p_tok];
	ld.param.u64 %rd2, [p_signs];
	ld.param.u64 %rd3, [p_out];
	ld.param.u32 %r0, [p_hidden];
	ld.param.u32 %r1, [p_batch];

	mov.u32 %r2, %ctaid.x;
	mov.u32 %r3, %ctaid.y;
	mov.u32 %r4, %tid.x;
	setp.ge.u32 %p0, %r3, %r1;
	@%p0 bra EF_EXIT;

	mul.wide.u32 %rd4, %r3, 4;
	add.u64 %rd4, %rd1, %rd4;
	ld.global.u32 %r5, [%rd4];

	shr.u32 %r6, %r0, 7;
	shl.b32 %r7, %r2, 3;
	mul.wide.u32 %rd5, %r5, %r6;
	cvt.u64.u32 %rd6, %r7;
	add.u64 %rd5, %rd5, %rd6;

	mov.u32 %r8, 0;
EF_DEC_LOOP:
	setp.ge.u32 %p1, %r8, 4;
	@%p1 bra EF_DEC_DONE;
	shl.b32 %r9, %r8, 8;
	add.u32 %r9, %r9, %r4;
	shr.u32 %r10, %r9, 7;
	and.b32 %r11, %r9, 127;

	cvt.u64.u32 %rd7, %r10;
	add.u64 %rd7, %rd5, %rd7;
	mul.lo.u64 %rd7, %rd7, 28;
	add.u64 %rd8, %rd0, %rd7;
	ld.global.nc.u16 %h0, [%rd8 + 26];
	cvt.f32.f16 %f0, %h0;

	setp.lt.u32 %p2, %r11, 80;
	@%p2 bra EF_S0;
	setp.lt.u32 %p3, %r11, 120;
	@%p3 bra EF_S1;
	sub.u32 %r12, %r11, 120;
	shr.u32 %r13, %r12, 1;
	and.b32 %r14, %r12, 1;
	add.u32 %r15, %r14, 24;
	bra EF_TRIT;
EF_S0:
	shr.u32 %r13, %r11, 4;
	and.b32 %r15, %r11, 15;
	bra EF_TRIT;
EF_S1:
	sub.u32 %r12, %r11, 80;
	shr.u32 %r13, %r12, 3;
	and.b32 %r14, %r12, 7;
	add.u32 %r15, %r14, 16;
EF_TRIT:
	mov.u32 %r16, 1;
	mov.u32 %r17, 0;
EF_POW:
	setp.ge.u32 %p4, %r17, %r13;
	@%p4 bra EF_POW_DONE;
	mul.lo.u32 %r16, %r16, 3;
	add.u32 %r17, %r17, 1;
	bra EF_POW;
EF_POW_DONE:
	cvt.u64.u32 %rd9, %r15;
	add.u64 %rd9, %rd8, %rd9;
	ld.global.nc.u8 %r18, [%rd9];
	mul.lo.u32 %r18, %r18, %r16;
	and.b32 %r18, %r18, 255;
	mul.lo.u32 %r18, %r18, 3;
	shr.u32 %r18, %r18, 8;
	sub.s32 %r18, %r18, 1;
	cvt.rn.f32.s32 %f1, %r18;
	mul.f32 %f1, %f1, %f0;

	mov.u64 %rd10, smem;
	mul.wide.u32 %rd11, %r9, 4;
	add.u64 %rd10, %rd10, %rd11;
	st.shared.f32 [%rd10], %f1;

	add.u32 %r8, %r8, 1;
	bra EF_DEC_LOOP;
EF_DEC_DONE:
	bar.sync 0;

	mov.u32 %r19, 1;
EF_STAGE:
	setp.ge.u32 %p4, %r19, 1024;
	@%p4 bra EF_STAGE_DONE;
	sub.u32 %r20, %r19, 1;
	not.b32 %r21, %r20;

	and.b32 %r22, %r4, %r20;
	and.b32 %r23, %r4, %r21;
	shl.b32 %r23, %r23, 1;
	add.u32 %r24, %r23, %r22;
	add.u32 %r25, %r24, %r19;
	mov.u64 %rd10, smem;
	mul.wide.u32 %rd11, %r24, 4; add.u64 %rd11, %rd10, %rd11;
	mul.wide.u32 %rd12, %r25, 4; add.u64 %rd12, %rd10, %rd12;
	ld.shared.f32 %f2, [%rd11]; ld.shared.f32 %f3, [%rd12];
	add.f32 %f4, %f2, %f3; sub.f32 %f5, %f2, %f3;
	st.shared.f32 [%rd11], %f4; st.shared.f32 [%rd12], %f5;

	add.u32 %r26, %r4, 256;
	and.b32 %r22, %r26, %r20;
	and.b32 %r23, %r26, %r21;
	shl.b32 %r23, %r23, 1;
	add.u32 %r24, %r23, %r22;
	add.u32 %r25, %r24, %r19;
	mul.wide.u32 %rd11, %r24, 4; add.u64 %rd11, %rd10, %rd11;
	mul.wide.u32 %rd12, %r25, 4; add.u64 %rd12, %rd10, %rd12;
	ld.shared.f32 %f6, [%rd11]; ld.shared.f32 %f7, [%rd12];
	add.f32 %f8, %f6, %f7; sub.f32 %f9, %f6, %f7;
	st.shared.f32 [%rd11], %f8; st.shared.f32 [%rd12], %f9;

	bar.sync 0;
	shl.b32 %r19, %r19, 1;
	bra EF_STAGE;
EF_STAGE_DONE:

	shl.b32 %r27, %r2, 10;
	mul.lo.u32 %r28, %r3, %r0;
	mov.f32 %f10, 0f3D000000;
	mov.u32 %r8, 0;
EF_STORE:
	setp.ge.u32 %p5, %r8, 4;
	@%p5 bra EF_EXIT;
	shl.b32 %r9, %r8, 8;
	add.u32 %r9, %r9, %r4;
	mov.u64 %rd10, smem;
	mul.wide.u32 %rd11, %r9, 4; add.u64 %rd11, %rd10, %rd11;
	ld.shared.f32 %f11, [%rd11];
	mul.f32 %f11, %f11, %f10;
	add.u32 %r29, %r27, %r9;
	mul.wide.u32 %rd12, %r29, 4; add.u64 %rd12, %rd2, %rd12;
	ld.global.nc.f32 %f12, [%rd12];
	mul.f32 %f11, %f11, %f12;
	add.u32 %r30, %r28, %r29;
	mul.wide.u32 %rd13, %r30, 4; add.u64 %rd13, %rd3, %rd13;
	st.global.f32 [%rd13], %f11;
	add.u32 %r8, %r8, 1;
	bra EF_STORE;
EF_EXIT:
	ret;
}

// ============================================================================
// 37. bonsai_mtp_concat_norm_quant_q4_f32(embd, hprev, enorm, hnorm, out_q4,
//         hidden, eps, batch)
//     Fused dual RMSNorm + concat + Q4_0 activation quant for hidden == 5120.
//     Grid: (2, batch, 1), Block: (512, 1, 1) (36 regs, 0 spills).
// ============================================================================
.visible .entry bonsai_mtp_concat_norm_quant_q4_f32(
	.param .u64 p_embd,
	.param .u64 p_hprev,
	.param .u64 p_enorm,
	.param .u64 p_hnorm,
	.param .u64 p_outq4,
	.param .u32 p_hidden,
	.param .f32 p_eps,
	.param .u32 p_batch
) {
	.shared .align 16 .f32 sm_w[16];
	.reg .pred %p<6>;
	.reg .b32 %r<16>;
	.reg .s32 %rs<2>;
	.reg .b64 %rd<14>;
	.reg .f32 %f<18>, %fv<10>;

	ld.param.u64 %rd0, [p_embd];
	ld.param.u64 %rd1, [p_hprev];
	ld.param.u64 %rd2, [p_enorm];
	ld.param.u64 %rd3, [p_hnorm];
	ld.param.u64 %rd4, [p_outq4];
	ld.param.u32 %r0, [p_hidden];
	ld.param.f32 %f0, [p_eps];
	ld.param.u32 %r1, [p_batch];

	mov.u32 %r2, %ctaid.x;
	mov.u32 %r3, %ctaid.y;
	mov.u32 %r4, %tid.x;
	setp.ge.u32 %p0, %r3, %r1;
	@%p0 bra MCQ_EXIT;

	setp.eq.u32 %p1, %r2, 0;
	selp.b64 %rd5, %rd0, %rd1, %p1;
	selp.b64 %rd6, %rd2, %rd3, %p1;

	mul.wide.u32 %rd7, %r3, %r0;
	shl.b64 %rd7, %rd7, 2;
	add.u64 %rd5, %rd5, %rd7;

	shr.u32 %r5, %r4, 5;
	and.b32 %r6, %r4, 31;
	mul.lo.u32 %r7, %r5, 10;
	shl.b32 %r8, %r7, 5;
	add.u32 %r8, %r8, %r6;
	mul.wide.u32 %rd8, %r8, 4;
	add.u64 %rd9, %rd5, %rd8;

	ld.global.nc.f32 %fv0, [%rd9 +   0]; ld.global.nc.f32 %fv1, [%rd9 + 128];
	ld.global.nc.f32 %fv2, [%rd9 + 256]; ld.global.nc.f32 %fv3, [%rd9 + 384];
	ld.global.nc.f32 %fv4, [%rd9 + 512]; ld.global.nc.f32 %fv5, [%rd9 + 640];
	ld.global.nc.f32 %fv6, [%rd9 + 768]; ld.global.nc.f32 %fv7, [%rd9 + 896];
	ld.global.nc.f32 %fv8, [%rd9 +1024]; ld.global.nc.f32 %fv9, [%rd9 +1152];

	mov.f32 %f1, 0f00000000;
	fma.rn.f32 %f1, %fv0, %fv0, %f1; fma.rn.f32 %f1, %fv1, %fv1, %f1;
	fma.rn.f32 %f1, %fv2, %fv2, %f1; fma.rn.f32 %f1, %fv3, %fv3, %f1;
	fma.rn.f32 %f1, %fv4, %fv4, %f1; fma.rn.f32 %f1, %fv5, %fv5, %f1;
	fma.rn.f32 %f1, %fv6, %fv6, %f1; fma.rn.f32 %f1, %fv7, %fv7, %f1;
	fma.rn.f32 %f1, %fv8, %fv8, %f1; fma.rn.f32 %f1, %fv9, %fv9, %f1;

	shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
	shfl.sync.bfly.b32 %f2, %f1,  8, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
	shfl.sync.bfly.b32 %f2, %f1,  4, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
	shfl.sync.bfly.b32 %f2, %f1,  2, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
	shfl.sync.bfly.b32 %f2, %f1,  1, 31, 0xffffffff; add.f32 %f1, %f1, %f2;
	setp.eq.u32 %p2, %r6, 0;
	@!%p2 bra MCQ_S1;
	mov.u64 %rd10, sm_w; mul.wide.u32 %rd11, %r5, 4; add.u64 %rd10, %rd10, %rd11;
	st.shared.f32 [%rd10], %f1;
MCQ_S1:
	bar.sync 0;

	mov.u64 %rd10, sm_w;
	ld.shared.f32 %f3, [%rd10+ 0]; ld.shared.f32 %f4, [%rd10+ 4]; add.f32 %f3, %f3, %f4;
	ld.shared.f32 %f4, [%rd10+ 8]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+12]; add.f32 %f3, %f3, %f4;
	ld.shared.f32 %f4, [%rd10+16]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+20]; add.f32 %f3, %f3, %f4;
	ld.shared.f32 %f4, [%rd10+24]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+28]; add.f32 %f3, %f3, %f4;
	ld.shared.f32 %f4, [%rd10+32]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+36]; add.f32 %f3, %f3, %f4;
	ld.shared.f32 %f4, [%rd10+40]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+44]; add.f32 %f3, %f3, %f4;
	ld.shared.f32 %f4, [%rd10+48]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+52]; add.f32 %f3, %f3, %f4;
	ld.shared.f32 %f4, [%rd10+56]; add.f32 %f3, %f3, %f4; ld.shared.f32 %f4, [%rd10+60]; add.f32 %f3, %f3, %f4;
	cvt.rn.f32.u32 %f5, %r0;
	div.rn.f32 %f3, %f3, %f5;
	add.f32 %f3, %f3, %f0;
	sqrt.rn.f32 %f3, %f3;
	div.rn.f32 %f3, 0f3f800000, %f3;

	add.u64 %rd10, %rd6, %rd8;
	@!%p1 add.u32 %r7, %r7, 160;
	mad.lo.u32 %r9, %r7, %r1, %r3;
	mul.wide.u32 %rd11, %r9, 36;
	add.u64 %rd11, %rd4, %rd11;
	mul.wide.u32 %rd12, %r1, 36;
	cvt.u64.u32 %rd13, %r6;
	mov.f32 %f10, 0f42FE0000;

	ld.global.nc.f32 %f6, [%rd10 + 0]; mul.f32 %f7, %fv0, %f3; mul.f32 %f7, %f7, %f6;
	abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
	div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

	ld.global.nc.f32 %f6, [%rd10 + 128]; mul.f32 %f7, %fv1, %f3; mul.f32 %f7, %f7, %f6;
	abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
	div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

	ld.global.nc.f32 %f6, [%rd10 + 256]; mul.f32 %f7, %fv2, %f3; mul.f32 %f7, %f7, %f6;
	abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
	div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

	ld.global.nc.f32 %f6, [%rd10 + 384]; mul.f32 %f7, %fv3, %f3; mul.f32 %f7, %f7, %f6;
	abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
	div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

	ld.global.nc.f32 %f6, [%rd10 + 512]; mul.f32 %f7, %fv4, %f3; mul.f32 %f7, %f7, %f6;
	abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
	div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

	ld.global.nc.f32 %f6, [%rd10 + 640]; mul.f32 %f7, %fv5, %f3; mul.f32 %f7, %f7, %f6;
	abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
	div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

	ld.global.nc.f32 %f6, [%rd10 + 768]; mul.f32 %f7, %fv6, %f3; mul.f32 %f7, %f7, %f6;
	abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
	div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

	ld.global.nc.f32 %f6, [%rd10 + 896]; mul.f32 %f7, %fv7, %f3; mul.f32 %f7, %f7, %f6;
	abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
	div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

	ld.global.nc.f32 %f6, [%rd10 + 1024]; mul.f32 %f7, %fv8, %f3; mul.f32 %f7, %f7, %f6;
	abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
	div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11; add.u64 %rd11, %rd11, %rd12;

	ld.global.nc.f32 %f6, [%rd10 + 1152]; mul.f32 %f7, %fv9, %f3; mul.f32 %f7, %f7, %f6;
	abs.f32 %f8, %f7; shfl.sync.bfly.b32 %f9, %f8, 16, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 8, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 4, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 2, 31, 0xffffffff; max.f32 %f8, %f8, %f9; shfl.sync.bfly.b32 %f9, %f8, 1, 31, 0xffffffff; max.f32 %f8, %f8, %f9;
	div.rn.f32 %f11, %f8, %f10; setp.gt.f32 %p3, %f8, 0f00000000; mov.f32 %f12, 0f00000000; @%p3 div.rn.f32 %f12, %f10, %f8; mul.f32 %f13, %f7, %f12; cvt.rni.s32.f32 %rs0, %f13; max.s32 %rs0, %rs0, -127; min.s32 %rs0, %rs0, 127; add.u64 %rd7, %rd11, %rd13; st.global.s8 [%rd7], %rs0; @%p2 st.global.f32 [%rd11 + 32], %f11;

MCQ_EXIT:
	ret;
}

// ============================================================================
// 38. bonsai_gqa_combine_gate_quant_q4_f32(part_m, part_l, part_o, gate,
//         out_q4, n_heads, head_dim, n_splits, batch)
//     Fused GQA split-K combine + sigmoid gate + Q4_0 quant (head_dim == 256).
//     Bit-exact with bonsai_gqa_combine_gate_v2_f32 + quantize_x_q4_f32.
//     Grid: (n_heads * batch, 1, 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry bonsai_gqa_combine_gate_quant_q4_f32(
	.param .u64 p_pm,
	.param .u64 p_pl,
	.param .u64 p_po,
	.param .u64 p_gate,
	.param .u64 p_outq4,
	.param .u32 p_nh,
	.param .u32 p_hd,
	.param .u32 p_splits,
	.param .u32 p_batch
) {
	.shared .align 4 .f32 sm_cm[512];
	.shared .align 4 .f32 sm_cl[512];
	.reg .pred %p<10>;
	.reg .b32 %r<24>;
	.reg .s32 %rs<2>;
	.reg .b64 %rd<20>;
	.reg .f32 %f<42>;

	ld.param.u64 %rd1, [p_pm];
	ld.param.u64 %rd2, [p_pl];
	ld.param.u64 %rd3, [p_po];
	ld.param.u64 %rd4, [p_gate];
	ld.param.u64 %rd5, [p_outq4];
	ld.param.u32 %r1, [p_nh];
	ld.param.u32 %r2, [p_hd];
	ld.param.u32 %r3, [p_splits];
	ld.param.u32 %r4, [p_batch];

	mov.u32 %r5, %ctaid.x;
	mov.u32 %r6, %tid.x;
	mul.lo.u32 %r7, %r1, %r4;
	setp.ge.u32 %p1, %r5, %r7;
	@%p1 bra GCQ_DONE;
	mul.lo.u32 %r8, %r5, %r3;

	mov.u32 %r9, %r6;
GCQ_STAGE:
	setp.ge.u32 %p2, %r9, %r3;
	@%p2 bra GCQ_STAGED;
	add.u32 %r10, %r8, %r9;
	mul.wide.u32 %rd6, %r10, 4;
	add.u64 %rd7, %rd1, %rd6; ld.global.f32 %f1, [%rd7];
	add.u64 %rd7, %rd2, %rd6; ld.global.f32 %f2, [%rd7];
	mul.wide.u32 %rd8, %r9, 4;
	mov.u64 %rd9, sm_cm; add.u64 %rd9, %rd9, %rd8; st.shared.f32 [%rd9], %f1;
	mov.u64 %rd9, sm_cl; add.u64 %rd9, %rd9, %rd8; st.shared.f32 [%rd9], %f2;
	add.u32 %r9, %r9, 256;
	bra GCQ_STAGE;
GCQ_STAGED:
	bar.sync 0;

	mov.f32 %f0, 0fff7fffff;
	mov.u32 %r9, 0;
	mov.u64 %rd10, sm_cm;
	mov.u64 %rd11, sm_cl;
GCQ_MAX:
	setp.ge.u32 %p2, %r9, %r3;
	@%p2 bra GCQ_ACC0;
	mul.wide.u32 %rd8, %r9, 4;
	add.u64 %rd9, %rd11, %rd8; ld.shared.f32 %f1, [%rd9];
	add.u64 %rd9, %rd10, %rd8; ld.shared.f32 %f2, [%rd9];
	setp.gt.f32 %p3, %f1, 0f00000000;
	max.f32 %f3, %f0, %f2;
	selp.f32 %f0, %f3, %f0, %p3;
	add.u32 %r9, %r9, 1;
	bra GCQ_MAX;

GCQ_ACC0:
	mov.f32 %f4, 0f00000000;
	mov.f32 %f5, 0f00000000;
	mov.u32 %r9, 0;
GCQ_ACC:
	setp.ge.u32 %p2, %r9, %r3;
	@%p2 bra GCQ_FIN;
	add.u32 %r10, %r8, %r9;
	shl.b32 %r11, %r10, 8;
	add.u32 %r11, %r11, %r6;
	mul.wide.u32 %rd12, %r11, 4;
	add.u64 %rd12, %rd3, %rd12;
	ld.global.f32 %f10, [%rd12];
	ld.global.f32 %f11, [%rd12+1024];
	ld.global.f32 %f12, [%rd12+2048];
	ld.global.f32 %f13, [%rd12+3072];
	mul.wide.u32 %rd8, %r9, 4;
	add.u64 %rd13, %rd11, %rd8;
	add.u64 %rd14, %rd10, %rd8;
	ld.shared.f32 %f20, [%rd13];    ld.shared.f32 %f24, [%rd14];
	ld.shared.f32 %f21, [%rd13+4];  ld.shared.f32 %f25, [%rd14+4];
	ld.shared.f32 %f22, [%rd13+8];  ld.shared.f32 %f26, [%rd14+8];
	ld.shared.f32 %f23, [%rd13+12]; ld.shared.f32 %f27, [%rd14+12];
	sub.f32 %f28, %f24, %f0; mul.f32 %f28, %f28, 0f3fb8aa3b; ex2.approx.f32 %f28, %f28;
	sub.f32 %f29, %f25, %f0; mul.f32 %f29, %f29, 0f3fb8aa3b; ex2.approx.f32 %f29, %f29;
	sub.f32 %f30, %f26, %f0; mul.f32 %f30, %f30, 0f3fb8aa3b; ex2.approx.f32 %f30, %f30;
	sub.f32 %f31, %f27, %f0; mul.f32 %f31, %f31, 0f3fb8aa3b; ex2.approx.f32 %f31, %f31;
	setp.gt.f32 %p4, %f20, 0f00000000; selp.f32 %f28, %f28, 0f00000000, %p4;
	setp.gt.f32 %p5, %f21, 0f00000000; selp.f32 %f29, %f29, 0f00000000, %p5;
	setp.gt.f32 %p6, %f22, 0f00000000; selp.f32 %f30, %f30, 0f00000000, %p6;
	setp.gt.f32 %p7, %f23, 0f00000000; selp.f32 %f31, %f31, 0f00000000, %p7;
	fma.rn.f32 %f4, %f20, %f28, %f4; fma.rn.f32 %f5, %f10, %f28, %f5;
	fma.rn.f32 %f4, %f21, %f29, %f4; fma.rn.f32 %f5, %f11, %f29, %f5;
	fma.rn.f32 %f4, %f22, %f30, %f4; fma.rn.f32 %f5, %f12, %f30, %f5;
	fma.rn.f32 %f4, %f23, %f31, %f4; fma.rn.f32 %f5, %f13, %f31, %f5;
	add.u32 %r9, %r9, 4;
	bra GCQ_ACC;

GCQ_FIN:
	div.rn.f32 %f6, %f5, %f4;
	shl.b32 %r12, %r5, 8;
	add.u32 %r12, %r12, %r6;
	mul.wide.u32 %rd15, %r12, 4;
	add.u64 %rd16, %rd4, %rd15;
	ld.global.f32 %f7, [%rd16];
	neg.f32 %f8, %f7; mul.f32 %f8, %f8, 0f3fb8aa3b; ex2.approx.f32 %f8, %f8;
	add.f32 %f8, %f8, 0f3f800000; div.rn.f32 %f9, 0f3f800000, %f8;
	mul.f32 %f6, %f6, %f9;

	abs.f32 %f32, %f6;
	shfl.sync.bfly.b32 %f33, %f32, 16, 31, 0xffffffff; max.f32 %f32, %f32, %f33;
	shfl.sync.bfly.b32 %f33, %f32,  8, 31, 0xffffffff; max.f32 %f32, %f32, %f33;
	shfl.sync.bfly.b32 %f33, %f32,  4, 31, 0xffffffff; max.f32 %f32, %f32, %f33;
	shfl.sync.bfly.b32 %f33, %f32,  2, 31, 0xffffffff; max.f32 %f32, %f32, %f33;
	shfl.sync.bfly.b32 %f33, %f32,  1, 31, 0xffffffff; max.f32 %f32, %f32, %f33;
	mov.f32 %f34, 0f42FE0000;
	div.rn.f32 %f35, %f32, %f34;
	setp.gt.f32 %p8, %f32, 0f00000000;
	mov.f32 %f36, 0f00000000;
	@%p8 div.rn.f32 %f36, %f34, %f32;
	mul.f32 %f37, %f6, %f36;
	cvt.rni.s32.f32 %rs0, %f37;
	max.s32 %rs0, %rs0, -127;
	min.s32 %rs0, %rs0, 127;

	div.u32 %r13, %r5, %r1;
	rem.u32 %r14, %r5, %r1;
	shl.b32 %r15, %r14, 3;
	shr.u32 %r16, %r6, 5;
	add.u32 %r17, %r15, %r16;
	and.b32 %r18, %r6, 31;
	mad.lo.u32 %r19, %r17, %r4, %r13;
	mul.wide.u32 %rd17, %r19, 36;
	add.u64 %rd17, %rd5, %rd17;
	cvt.u64.u32 %rd18, %r18;
	add.u64 %rd18, %rd17, %rd18;
	st.global.s8 [%rd18], %rs0;
	setp.eq.u32 %p9, %r18, 0;
	@%p9 st.global.f32 [%rd17 + 32], %f35;

GCQ_DONE:
	ret;
}

// ============================================================================
// 39. bonsai_argmax_stage2_map_chain_u32(bval, bidx, ids, tok_ids, dst_slot,
//         mtp_tok, mtp_pos, pos_dev, delta, nblk)
//     Fused argmax stage 2 (batch=1) + shortlist id map + MTP token/pos chain.
//     Grid: (1, 1, 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry bonsai_argmax_stage2_map_chain_u32(
	.param .u64 p_bval,
	.param .u64 p_bidx,
	.param .u64 p_ids,
	.param .u64 p_tok_ids,
	.param .u32 p_dst_slot,
	.param .u64 p_mtp_tok,
	.param .u64 p_mtp_pos,
	.param .u64 p_pos_dev,
	.param .u32 p_delta,
	.param .u32 p_nblk
) {
	.shared .align 4 .f32 sm_v[256];
	.shared .align 4 .u32 sm_i[256];
	.reg .pred %p<5>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<14>;
	.reg .f32 %f<4>;

	ld.param.u64 %rd1, [p_bval];
	ld.param.u64 %rd2, [p_bidx];
	ld.param.u64 %rd3, [p_ids];
	ld.param.u64 %rd4, [p_tok_ids];
	ld.param.u32 %r1,  [p_dst_slot];
	ld.param.u64 %rd5, [p_mtp_tok];
	ld.param.u64 %rd6, [p_mtp_pos];
	ld.param.u64 %rd7, [p_pos_dev];
	ld.param.u32 %r2,  [p_delta];
	ld.param.u32 %r3,  [p_nblk];

	mov.u32 %r4, %tid.x;
	mov.f32 %f0, 0fff7fffff;
	mov.u32 %r5, 0xffffffff;
	setp.lt.u32 %p1, %r4, %r3;
	@!%p1 bra AMC_ST;
	mul.wide.u32 %rd8, %r4, 4;
	add.u64 %rd9, %rd1, %rd8; ld.global.f32 %f0, [%rd9];
	add.u64 %rd9, %rd2, %rd8; ld.global.u32 %r5, [%rd9];
AMC_ST:
	mov.u64 %rd10, sm_v; mov.u64 %rd11, sm_i;
	mul.wide.u32 %rd8, %r4, 4;
	add.u64 %rd12, %rd10, %rd8; st.shared.f32 [%rd12], %f0;
	add.u64 %rd13, %rd11, %rd8; st.shared.u32 [%rd13], %r5;
	bar.sync 0;

	mov.u32 %r8, 128;
AMC_TREE:
	setp.eq.u32 %p1, %r8, 0;
	@%p1 bra AMC_WRITE;
	setp.lt.u32 %p2, %r4, %r8;
	@!%p2 bra AMC_SYNC;
	add.u32 %r9, %r4, %r8;
	mul.wide.u32 %rd8, %r9, 4;
	add.u64 %rd9, %rd10, %rd8; ld.shared.f32 %f1, [%rd9];
	add.u64 %rd9, %rd11, %rd8; ld.shared.u32 %r11, [%rd9];
	setp.gt.f32 %p2, %f1, %f0;
	@%p2 mov.f32 %f0, %f1;
	@%p2 mov.u32 %r5, %r11;
	setp.eq.f32 %p3, %f1, %f0;
	setp.lt.u32 %p2, %r11, %r5;
	and.pred %p2, %p2, %p3;
	@%p2 mov.u32 %r5, %r11;
	st.shared.f32 [%rd12], %f0;
	st.shared.u32 [%rd13], %r5;
AMC_SYNC:
	bar.sync 0;
	shr.u32 %r8, %r8, 1;
	bra AMC_TREE;

AMC_WRITE:
	setp.ne.u32 %p1, %r4, 0;
	@%p1 bra AMC_DONE;
	mul.wide.u32 %rd8, %r5, 4;
	add.u64 %rd9, %rd3, %rd8;
	ld.global.u32 %r12, [%rd9];
	mul.wide.u32 %rd8, %r1, 4;
	add.u64 %rd9, %rd4, %rd8;
	st.global.u32 [%rd9], %r12;
	st.global.u32 [%rd5], %r12;
	ld.global.u32 %r13, [%rd7];
	add.u32 %r13, %r13, %r2;
	st.global.u32 [%rd6], %r13;
AMC_DONE:
	ret;
}

// ============================================================================
// 40. bonsai_gdn_step_tiled_batch_v5(state, state_snap, conv_out_b, decay_b,
//         beta_b, y_b, conv_c, qk_len, nk, nv, hd, eps, q_scale, batch, rec_mode)
//     Fuses bit-exact Q/K L2-norm directly from conv_out_b into the double-buffered
//     sm_k/sm_q cooperative load (Warp 0 normalizes K, Warp 1 normalizes Q), plus
//     rec_mode == 4 (PingPongNoY) skipping Q norm, S*q, and y_b stores on rollback.
//     Grid: (nv, 8, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry bonsai_gdn_step_tiled_batch_v5(
	.param .u64 p_state, .param .u64 p_ssnap, .param .u64 p_conv,
	.param .u64 p_decb, .param .u64 p_betb, .param .u64 p_yb,
	.param .u32 p_convc, .param .u32 p_qklen, .param .u32 p_nk, .param .u32 p_nv,
	.param .u32 p_hd, .param .f32 p_eps, .param .f32 p_qscale, .param .u32 p_batch, .param .u32 p_rec
)
	.maxntid 128, 1, 1
{
	.shared .align 16 .f32 sm_k[256];
	.shared .align 16 .f32 sm_q[256];
	.reg .pred %p<10>;
	.reg .b32 %r<36>;
	.reg .b64 %rd<26>;
	.reg .f32 %f<56>;

	ld.param.u64 %rd1, [p_state]; ld.param.u64 %rd2, [p_ssnap];
	ld.param.u64 %rd5, [p_conv];  ld.param.u64 %rd6, [p_decb];
	ld.param.u64 %rd7, [p_betb];  ld.param.u64 %rd8, [p_yb];
	ld.param.u32 %r1, [p_convc];  ld.param.u32 %r2, [p_qklen];
	ld.param.u32 %r3, [p_nk];     ld.param.u32 %r4, [p_nv];
	ld.param.u32 %r5, [p_hd];     ld.param.f32 %f48, [p_eps];
	ld.param.f32 %f49, [p_qscale]; ld.param.u32 %r6, [p_batch];
	ld.param.u32 %r7, [p_rec];

	mov.u32 %r8, %ctaid.x; mov.u32 %r9, %ctaid.y; mov.u32 %r10, %tid.x;
	shr.u32 %r11, %r10, 3; and.b32 %r12, %r10, 7;
	shl.b32 %r13, %r9, 4; add.u32 %r13, %r13, %r11;
	setp.ge.u32 %p1, %r8, %r4;  @%p1 bra GV5_done;
	setp.ge.u32 %p1, %r13, %r5; @%p1 bra GV5_done;

	rem.u32 %r14, %r8, %r3;
	shl.b32 %r15, %r8, 7; add.u32 %r15, %r15, %r13;

	shl.b32 %r16, %r15, 7; shl.b32 %r19, %r12, 2; add.u32 %r16, %r16, %r19;
	mul.wide.u32 %rd9, %r16, 4;
	add.u64 %rd10, %rd1, %rd9; add.u64 %rd11, %rd2, %rd9;
	setp.ge.u32 %p3, %r7, 2; selp.u64 %rd12, %rd11, %rd10, %p3;

	ld.global.v4.f32 {%f16, %f17, %f18, %f19}, [%rd12 +   0];
	ld.global.v4.f32 {%f20, %f21, %f22, %f23}, [%rd12 + 128];
	ld.global.v4.f32 {%f24, %f25, %f26, %f27}, [%rd12 + 256];
	ld.global.v4.f32 {%f28, %f29, %f30, %f31}, [%rd12 + 384];

	shr.u32 %r31, %r10, 5;
	and.b32 %r32, %r10, 31;
	setp.eq.u32 %p5, %r31, 0;
	setp.eq.u32 %p6, %r31, 1;
	setp.eq.u32 %p7, %r7, 4;
	not.pred %p8, %p7;
	and.pred %p6, %p6, %p8;
	or.pred %p9, %p5, %p6;

	shl.b32 %r16, %r14, 7;
	add.u32 %r16, %r16, %r32;
	selp.u32 %r33, %r2, 0, %p5;
	add.u32 %r16, %r16, %r33;
	mul.wide.u32 %rd12, %r16, 4;
	add.u64 %rd13, %rd5, %rd12;
	selp.f32 %f50, 0f3f800000, %f49, %p5;

	shl.b32 %r20, %r32, 2;
	mov.u32 %r22, sm_k;
	mov.u32 %r24, sm_q;
	selp.u32 %r23, %r22, %r24, %p5;
	add.u32 %r23, %r23, %r20;

	shl.b32 %r20, %r12, 4;
	add.u32 %r22, %r22, %r20;
	add.u32 %r24, %r24, %r20;

	shl.b32 %r16, %r2, 1; add.u32 %r16, %r16, %r15; mul.wide.u32 %rd16, %r16, 4;
	add.u64 %rd17, %rd5, %rd16; mul.wide.u32 %rd18, %r1, 4;
	mul.wide.u32 %rd19, %r8, 4; add.u64 %rd20, %rd6, %rd19; add.u64 %rd21, %rd7, %rd19;
	mul.wide.u32 %rd22, %r4, 4;
	setp.eq.u32 %p3, %r7, 2;
	@%p3 add.u64 %rd20, %rd20, %rd22; @%p3 add.u64 %rd21, %rd21, %rd22;
	mul.wide.u32 %rd23, %r15, 4; add.u64 %rd24, %rd8, %rd23;
	shl.b32 %r16, %r4, 7; mul.wide.u32 %rd25, %r16, 4;

	setp.eq.u32 %p2, %r7, 1; setp.eq.u32 %p4, %r12, 0;
	mov.u32 %r17, 0;
	mov.u32 %r26, 0;
	min.u32 %r18, %r6, 1; selp.u32 %r18, %r18, %r6, %p2;

	@%p7 bra GV5_replay_loop;

GV5_loop:
	setp.ge.u32 %p1, %r17, %r18; @%p1 bra GV5_part;

	ld.global.nc.f32 %f0, [%rd20]; ld.global.nc.f32 %f1, [%rd21]; ld.global.nc.f32 %f2, [%rd17];
	@!%p9 bra GV5_after_norm;
	ld.global.nc.f32 %f51, [%rd13 +   0];
	ld.global.nc.f32 %f52, [%rd13 + 128];
	ld.global.nc.f32 %f53, [%rd13 + 256];
	ld.global.nc.f32 %f54, [%rd13 + 384];
	mul.f32 %f3, %f51, %f51;
	fma.rn.f32 %f3, %f52, %f52, %f3;
	fma.rn.f32 %f3, %f53, %f53, %f3;
	fma.rn.f32 %f3, %f54, %f54, %f3;
	shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3,  8, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3,  4, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3,  2, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3,  1, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	add.f32 %f3, %f3, %f48;
	sqrt.rn.f32 %f3, %f3;
	rcp.rn.f32 %f3, %f3;
	mul.f32 %f3, %f50, %f3;
	mul.f32 %f51, %f51, %f3; mul.f32 %f52, %f52, %f3; mul.f32 %f53, %f53, %f3; mul.f32 %f54, %f54, %f3;
	add.u32 %r27, %r23, %r26;
	st.shared.f32 [%r27 +   0], %f51;
	st.shared.f32 [%r27 + 128], %f52;
	st.shared.f32 [%r27 + 256], %f53;
	st.shared.f32 [%r27 + 384], %f54;
GV5_after_norm:
	bar.sync 0;

	add.u32 %r29, %r22, %r26; add.u32 %r30, %r24, %r26;
	ld.shared.v4.f32 {%f32, %f33, %f34, %f35}, [%r29 +   0];
	ld.shared.v4.f32 {%f36, %f37, %f38, %f39}, [%r29 + 128];
	ld.shared.v4.f32 {%f40, %f41, %f42, %f43}, [%r29 + 256];
	ld.shared.v4.f32 {%f44, %f45, %f46, %f47}, [%r29 + 384];

	mul.f32 %f16, %f16, %f0; mul.f32 %f17, %f17, %f0; mul.f32 %f18, %f18, %f0; mul.f32 %f19, %f19, %f0;
	mul.f32 %f20, %f20, %f0; mul.f32 %f21, %f21, %f0; mul.f32 %f22, %f22, %f0; mul.f32 %f23, %f23, %f0;
	mul.f32 %f24, %f24, %f0; mul.f32 %f25, %f25, %f0; mul.f32 %f26, %f26, %f0; mul.f32 %f27, %f27, %f0;
	mul.f32 %f28, %f28, %f0; mul.f32 %f29, %f29, %f0; mul.f32 %f30, %f30, %f0; mul.f32 %f31, %f31, %f0;

	mul.f32 %f8,  %f16, %f32; mul.f32 %f9,  %f17, %f33; mul.f32 %f10, %f18, %f34; mul.f32 %f11, %f19, %f35;
	fma.rn.f32 %f8,  %f20, %f36, %f8;  fma.rn.f32 %f9,  %f21, %f37, %f9;
	fma.rn.f32 %f10, %f22, %f38, %f10; fma.rn.f32 %f11, %f23, %f39, %f11;
	fma.rn.f32 %f8,  %f24, %f40, %f8;  fma.rn.f32 %f9,  %f25, %f41, %f9;
	fma.rn.f32 %f10, %f26, %f42, %f10; fma.rn.f32 %f11, %f27, %f43, %f11;
	fma.rn.f32 %f8,  %f28, %f44, %f8;  fma.rn.f32 %f9,  %f29, %f45, %f9;
	fma.rn.f32 %f10, %f30, %f46, %f10; fma.rn.f32 %f11, %f31, %f47, %f11;
	add.f32 %f8, %f8, %f10; add.f32 %f9, %f9, %f11; add.f32 %f8, %f8, %f9;
	shfl.sync.bfly.b32 %f12, %f8, 4, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f12;

	sub.f32 %f3, %f2, %f8; mul.f32 %f3, %f3, %f1;
	fma.rn.f32 %f16, %f3, %f32, %f16; fma.rn.f32 %f17, %f3, %f33, %f17; fma.rn.f32 %f18, %f3, %f34, %f18; fma.rn.f32 %f19, %f3, %f35, %f19;
	fma.rn.f32 %f20, %f3, %f36, %f20; fma.rn.f32 %f21, %f3, %f37, %f21; fma.rn.f32 %f22, %f3, %f38, %f22; fma.rn.f32 %f23, %f3, %f39, %f23;
	fma.rn.f32 %f24, %f3, %f40, %f24; fma.rn.f32 %f25, %f3, %f41, %f25; fma.rn.f32 %f26, %f3, %f42, %f26; fma.rn.f32 %f27, %f3, %f43, %f27;
	fma.rn.f32 %f28, %f3, %f44, %f28; fma.rn.f32 %f29, %f3, %f45, %f29; fma.rn.f32 %f30, %f3, %f46, %f30; fma.rn.f32 %f31, %f3, %f47, %f31;

	ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%r30 +   0];
	mul.f32 %f8, %f16, %f4; mul.f32 %f9, %f17, %f5; mul.f32 %f10, %f18, %f6; mul.f32 %f11, %f19, %f7;
	ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%r30 + 128];
	fma.rn.f32 %f8, %f20, %f4, %f8; fma.rn.f32 %f9, %f21, %f5, %f9; fma.rn.f32 %f10, %f22, %f6, %f10; fma.rn.f32 %f11, %f23, %f7, %f11;
	ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%r30 + 256];
	fma.rn.f32 %f8, %f24, %f4, %f8; fma.rn.f32 %f9, %f25, %f5, %f9; fma.rn.f32 %f10, %f26, %f6, %f10; fma.rn.f32 %f11, %f27, %f7, %f11;
	ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%r30 + 384];
	fma.rn.f32 %f8, %f28, %f4, %f8; fma.rn.f32 %f9, %f29, %f5, %f9; fma.rn.f32 %f10, %f30, %f6, %f10; fma.rn.f32 %f11, %f31, %f7, %f11;
	add.f32 %f8, %f8, %f10; add.f32 %f9, %f9, %f11; add.f32 %f8, %f8, %f9;
	shfl.sync.bfly.b32 %f12, %f8, 4, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	@%p4 st.global.f32 [%rd24], %f8;

	add.u64 %rd13, %rd13, %rd18; add.u64 %rd17, %rd17, %rd18;
	add.u64 %rd20, %rd20, %rd22; add.u64 %rd21, %rd21, %rd22;
	add.u64 %rd24, %rd24, %rd25;
	add.u32 %r17, %r17, 1;
	xor.b32 %r26, %r26, 512;
	bra GV5_loop;

GV5_part:
	setp.ne.u32 %p3, %r17, 0; and.pred %p3, %p3, %p2; @!%p3 bra GV5_store;
	st.global.v4.f32 [%rd11 +   0], {%f16, %f17, %f18, %f19};
	st.global.v4.f32 [%rd11 + 128], {%f20, %f21, %f22, %f23};
	st.global.v4.f32 [%rd11 + 256], {%f24, %f25, %f26, %f27};
	st.global.v4.f32 [%rd11 + 384], {%f28, %f29, %f30, %f31};
	setp.ne.u32 %p2, %r12, %r12; mov.u32 %r18, %r6; bra GV5_loop;

GV5_replay_loop:
	setp.ge.u32 %p1, %r17, %r6; @%p1 bra GV5_store;

	ld.global.nc.f32 %f0, [%rd20]; ld.global.nc.f32 %f1, [%rd21]; ld.global.nc.f32 %f2, [%rd17];
	@!%p5 bra GV5_after_knorm;
	ld.global.nc.f32 %f51, [%rd13 +   0];
	ld.global.nc.f32 %f52, [%rd13 + 128];
	ld.global.nc.f32 %f53, [%rd13 + 256];
	ld.global.nc.f32 %f54, [%rd13 + 384];
	mul.f32 %f3, %f51, %f51;
	fma.rn.f32 %f3, %f52, %f52, %f3;
	fma.rn.f32 %f3, %f53, %f53, %f3;
	fma.rn.f32 %f3, %f54, %f54, %f3;
	shfl.sync.bfly.b32 %f4, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3,  8, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3,  4, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3,  2, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	shfl.sync.bfly.b32 %f4, %f3,  1, 31, 0xffffffff; add.f32 %f3, %f3, %f4;
	add.f32 %f3, %f3, %f48;
	sqrt.rn.f32 %f3, %f3;
	rcp.rn.f32 %f3, %f3;
	mul.f32 %f51, %f51, %f3; mul.f32 %f52, %f52, %f3; mul.f32 %f53, %f53, %f3; mul.f32 %f54, %f54, %f3;
	add.u32 %r27, %r23, %r26;
	st.shared.f32 [%r27 +   0], %f51;
	st.shared.f32 [%r27 + 128], %f52;
	st.shared.f32 [%r27 + 256], %f53;
	st.shared.f32 [%r27 + 384], %f54;
GV5_after_knorm:
	bar.sync 0;

	add.u32 %r29, %r22, %r26;
	ld.shared.v4.f32 {%f32, %f33, %f34, %f35}, [%r29 +   0];
	ld.shared.v4.f32 {%f36, %f37, %f38, %f39}, [%r29 + 128];
	ld.shared.v4.f32 {%f40, %f41, %f42, %f43}, [%r29 + 256];
	ld.shared.v4.f32 {%f44, %f45, %f46, %f47}, [%r29 + 384];

	mul.f32 %f16, %f16, %f0; mul.f32 %f17, %f17, %f0; mul.f32 %f18, %f18, %f0; mul.f32 %f19, %f19, %f0;
	mul.f32 %f20, %f20, %f0; mul.f32 %f21, %f21, %f0; mul.f32 %f22, %f22, %f0; mul.f32 %f23, %f23, %f0;
	mul.f32 %f24, %f24, %f0; mul.f32 %f25, %f25, %f0; mul.f32 %f26, %f26, %f0; mul.f32 %f27, %f27, %f0;
	mul.f32 %f28, %f28, %f0; mul.f32 %f29, %f29, %f0; mul.f32 %f30, %f30, %f0; mul.f32 %f31, %f31, %f0;

	mul.f32 %f8,  %f16, %f32; mul.f32 %f9,  %f17, %f33; mul.f32 %f10, %f18, %f34; mul.f32 %f11, %f19, %f35;
	fma.rn.f32 %f8,  %f20, %f36, %f8;  fma.rn.f32 %f9,  %f21, %f37, %f9;
	fma.rn.f32 %f10, %f22, %f38, %f10; fma.rn.f32 %f11, %f23, %f39, %f11;
	fma.rn.f32 %f8,  %f24, %f40, %f8;  fma.rn.f32 %f9,  %f25, %f41, %f9;
	fma.rn.f32 %f10, %f26, %f42, %f10; fma.rn.f32 %f11, %f27, %f43, %f11;
	fma.rn.f32 %f8,  %f28, %f44, %f8;  fma.rn.f32 %f9,  %f29, %f45, %f9;
	fma.rn.f32 %f10, %f30, %f46, %f10; fma.rn.f32 %f11, %f31, %f47, %f11;
	add.f32 %f8, %f8, %f10; add.f32 %f9, %f9, %f11; add.f32 %f8, %f8, %f9;
	shfl.sync.bfly.b32 %f12, %f8, 4, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f12;
	shfl.sync.bfly.b32 %f12, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f12;

	sub.f32 %f3, %f2, %f8; mul.f32 %f3, %f3, %f1;
	fma.rn.f32 %f16, %f3, %f32, %f16; fma.rn.f32 %f17, %f3, %f33, %f17; fma.rn.f32 %f18, %f3, %f34, %f18; fma.rn.f32 %f19, %f3, %f35, %f19;
	fma.rn.f32 %f20, %f3, %f36, %f20; fma.rn.f32 %f21, %f3, %f37, %f21; fma.rn.f32 %f22, %f3, %f38, %f22; fma.rn.f32 %f23, %f3, %f39, %f23;
	fma.rn.f32 %f24, %f3, %f40, %f24; fma.rn.f32 %f25, %f3, %f41, %f25; fma.rn.f32 %f26, %f3, %f42, %f26; fma.rn.f32 %f27, %f3, %f43, %f27;
	fma.rn.f32 %f28, %f3, %f44, %f28; fma.rn.f32 %f29, %f3, %f45, %f29; fma.rn.f32 %f30, %f3, %f46, %f30; fma.rn.f32 %f31, %f3, %f47, %f31;

	add.u64 %rd13, %rd13, %rd18; add.u64 %rd17, %rd17, %rd18;
	add.u64 %rd20, %rd20, %rd22; add.u64 %rd21, %rd21, %rd22;
	add.u32 %r17, %r17, 1;
	xor.b32 %r26, %r26, 512;
	bra GV5_replay_loop;

GV5_store:
	st.global.v4.f32 [%rd10 +   0], {%f16, %f17, %f18, %f19};
	st.global.v4.f32 [%rd10 + 128], {%f20, %f21, %f22, %f23};
	st.global.v4.f32 [%rd10 + 256], {%f24, %f25, %f26, %f27};
	st.global.v4.f32 [%rd10 + 384], {%f28, %f29, %f30, %f31};
GV5_done:
	ret;
}

// =============================================================================
// 41. bonsai_gqa_q4_tc_f16pc_b1_f32: Dedicated B == 1 Q4_0 GQA split-K kernel
//     (4 warps cooperate on cp.async + Q4->FP16 dequant; only warp 0 holds Q/O
//     and runs QK^T/softmax/PV for the 6 query heads -> 32 O regs, 0 spills on
//     sm_80 and sm_120, 100% bitwise identical to bonsai_gqa_q4_tc_f16pc_f32).
// =============================================================================
.visible .entry bonsai_gqa_q4_tc_f16pc_b1_f32(
	.param .u64 p_q, .param .u64 p_kcache, .param .u64 p_vcache,
	.param .u64 p_pm, .param .u64 p_pl, .param .u64 p_po,
	.param .u32 p_nh, .param .u32 p_nkv, .param .u32 p_maxseq,
	.param .u64 p_pos_ptr, .param .f32 p_scale, .param .u32 p_splits, .param .u32 p_batch
)
	.maxntid 128, 1, 1
{
	.shared .align 16 .b8 sm_tc[9216];
	.shared .align 16 .b8 sm_k16[8448];
	.shared .align 16 .b8 sm_v16[8448];
	.reg .b32 %ro<32>;
	.reg .f32 %f<24>;
	.reg .b16 %h<4>;
	.reg .pred %p<14>;
	.reg .b32 %r<175>;
	.reg .b64 %rd<12>;
	ld.param.u64 %rd0, [p_q]; ld.param.u64 %rd1, [p_kcache]; ld.param.u64 %rd2, [p_vcache];
	ld.param.u32 %r2, [p_maxseq]; ld.param.u64 %rd6, [p_pos_ptr];
	ld.param.f32 %f0, [p_scale]; ld.param.u32 %r3, [p_splits];
	ld.global.u32 %r5, [%rd6];
	mov.u32 %r6, %ctaid.x; mov.u32 %r7, %ctaid.y; mov.u32 %r9, %tid.x;
	shr.u32 %r10, %r9, 5; setp.eq.u32 %p12, %r10, 0; and.b32 %r11, %r9, 31; and.b32 %r12, %r11, 3; shr.u32 %r13, %r11, 2;
	add.u32 %r18, %r5, 1; mul.lo.u32 %r17, %r7, 32; sub.u32 %r16, %r3, 1; mul.lo.u32 %r16, %r16, 32;
	setp.lt.u32 %p0, %r13, 6;
	mad.lo.u32 %r27, %r6, 6, %r13;
	selp.u32 %r28, %r18, 0, %p0;
	mul.f32 %f1, %f0, 0f3fb8aa3b;
	mov.b32 %r172, 0;
	@!%p12 bra LB1_b1_after_q;
	shl.b32 %r19, %r27, 8; shl.b32 %r20, %r12, 2; add.u32 %r19, %r19, %r20; mul.wide.u32 %rd7, %r19, 4; add.u64 %rd10, %rd7, %rd0;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+0];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r35, %f3, %f2; cvt.rn.f16x2.f32 %r37, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+64];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r39, %f3, %f2; cvt.rn.f16x2.f32 %r41, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+128];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r43, %f3, %f2; cvt.rn.f16x2.f32 %r45, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+192];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r47, %f3, %f2; cvt.rn.f16x2.f32 %r49, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+256];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r51, %f3, %f2; cvt.rn.f16x2.f32 %r53, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+320];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r55, %f3, %f2; cvt.rn.f16x2.f32 %r57, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+384];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r59, %f3, %f2; cvt.rn.f16x2.f32 %r61, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+448];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r63, %f3, %f2; cvt.rn.f16x2.f32 %r65, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+512];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r67, %f3, %f2; cvt.rn.f16x2.f32 %r69, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+576];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r71, %f3, %f2; cvt.rn.f16x2.f32 %r73, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+640];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r75, %f3, %f2; cvt.rn.f16x2.f32 %r77, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+704];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r79, %f3, %f2; cvt.rn.f16x2.f32 %r81, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+768];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r83, %f3, %f2; cvt.rn.f16x2.f32 %r85, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+832];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r87, %f3, %f2; cvt.rn.f16x2.f32 %r89, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+896];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r91, %f3, %f2; cvt.rn.f16x2.f32 %r93, %f5, %f4;
	mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
	@%p0 ld.global.nc.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10+960];
	mul.f32 %f2, %f2, %f1; mul.f32 %f3, %f3, %f1; mul.f32 %f4, %f4, %f1; mul.f32 %f5, %f5, %f1;
	cvt.rn.f16x2.f32 %r95, %f3, %f2; cvt.rn.f16x2.f32 %r97, %f5, %f4;
LB1_b1_after_q:
	mov.b32 %ro0, 0;
	mov.b32 %ro1, 0;
	mov.b32 %ro2, 0;
	mov.b32 %ro3, 0;
	mov.b32 %ro4, 0;
	mov.b32 %ro5, 0;
	mov.b32 %ro6, 0;
	mov.b32 %ro7, 0;
	mov.b32 %ro8, 0;
	mov.b32 %ro9, 0;
	mov.b32 %ro10, 0;
	mov.b32 %ro11, 0;
	mov.b32 %ro12, 0;
	mov.b32 %ro13, 0;
	mov.b32 %ro14, 0;
	mov.b32 %ro15, 0;
	mov.b32 %ro16, 0;
	mov.b32 %ro17, 0;
	mov.b32 %ro18, 0;
	mov.b32 %ro19, 0;
	mov.b32 %ro20, 0;
	mov.b32 %ro21, 0;
	mov.b32 %ro22, 0;
	mov.b32 %ro23, 0;
	mov.b32 %ro24, 0;
	mov.b32 %ro25, 0;
	mov.b32 %ro26, 0;
	mov.b32 %ro27, 0;
	mov.b32 %ro28, 0;
	mov.b32 %ro29, 0;
	mov.b32 %ro30, 0;
	mov.b32 %ro31, 0;
	mov.f32 %f6, 0fff7fffff; mov.f32 %f8, 0f00000000;
	mov.b32 %r99, 0x000F000F; mov.b32 %r100, 0x64006400; mov.b32 %r101, 0x64086408;
	mov.u32 %r102, sm_tc;
	mul.wide.u32 %rd8, %r6, %r2; mul.lo.u64 %rd8, %rd8, 144; add.u64 %rd9, %rd8, %rd2; add.u64 %rd8, %rd8, %rd1;
	mov.u32 %r140, sm_k16; mov.u32 %r141, sm_v16;
	and.b32 %r19, %r9, 15;
	and.b32 %r20, %r10, 1; shl.b32 %r20, %r20, 2;
	shr.u32 %r165, %r11, 4; shl.b32 %r165, %r165, 1; or.b32 %r20, %r20, %r165;
	shr.u32 %r165, %r10, 1; or.b32 %r20, %r20, %r165;
	setp.ge.u32 %p10, %r10, 2;
	mul.lo.u32 %r142, %r19, 144; mad.lo.u32 %r142, %r20, 18, %r142;
	mul.lo.u32 %r19, %r19, 528; shl.b32 %r20, %r20, 6; add.u32 %r19, %r19, %r20;
	add.u32 %r143, %r140, %r19; add.u32 %r144, %r141, %r19;
	and.b32 %r19, %r11, 7; shr.u32 %r20, %r11, 4; shl.b32 %r20, %r20, 3; add.u32 %r19, %r19, %r20;
	shr.u32 %r20, %r11, 3; and.b32 %r20, %r20, 1; shl.b32 %r20, %r20, 4; mad.lo.u32 %r145, %r19, 528, %r140; add.u32 %r145, %r145, %r20;
	and.b32 %r19, %r11, 15; shr.u32 %r20, %r11, 4; shl.b32 %r20, %r20, 4; mad.lo.u32 %r146, %r19, 528, %r141; add.u32 %r146, %r146, %r20;
	mul.hi.u32 %r19, %r9, 0x38e38e39; shr.u32 %r19, %r19, 1;
	mul.lo.u32 %r20, %r19, 9; sub.u32 %r20, %r9, %r20; shl.b32 %r20, %r20, 4; or.b32 %r166, %r19, %r20;
	add.u32 %r19, %r9, 128; setp.ge.u32 %p4, %r19, 144; selp.u32 %r20, 144, 0, %p4; sub.u32 %r20, %r19, %r20;
	mul.hi.u32 %r19, %r20, 0x38e38e39; shr.u32 %r19, %r19, 1;
	mul.lo.u32 %r108, %r19, 9; sub.u32 %r108, %r20, %r108;
	shl.b32 %r19, %r19, 8; or.b32 %r166, %r166, %r19; shl.b32 %r108, %r108, 12; or.b32 %r166, %r166, %r108;
	selp.u32 %r19, 0x01000000, 0, %p4; or.b32 %r166, %r166, %r19;
	add.u32 %r20, %r9, 112; mul.hi.u32 %r19, %r20, 0x38e38e39; shr.u32 %r19, %r19, 1;
	mul.lo.u32 %r108, %r19, 9; sub.u32 %r108, %r20, %r108;
	shl.b32 %r19, %r19, 16; or.b32 %r166, %r166, %r19; shl.b32 %r108, %r108, 20; or.b32 %r166, %r166, %r108;
	setp.lt.u32 %p4, %r9, 32; selp.u32 %r19, 0x02000000, 0, %p4; or.b32 %r166, %r166, %r19;
	sub.u32 %r106, %r18, 1; mov.u32 %r103, %r17; mov.u32 %r104, %r102;
	setp.ge.u32 %p2, %r103, %r18; @%p2 bra LB1_tc_store;
	shl.b32 %r111, %r9, 4; add.u32 %r111, %r111, %r104;
	and.b32 %r109, %r166, 15; add.u32 %r109, %r109, %r103; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	and.b32 %r108, %r166, 0xF0; mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; add.u64 %rd10, %rd10, %rd8;
	cp.async.cg.shared.global [%r111+0], [%rd10], 16, %r110;
	bfe.u32 %r109, %r166, 8, 4; add.u32 %r109, %r109, %r103; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	bfe.u32 %r108, %r166, 12, 4; shl.b32 %r108, %r108, 4; and.b32 %r107, %r166, 0x01000000; setp.ne.u32 %p4, %r107, 0;
	mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; selp.u64 %rd11, %rd9, %rd8, %p4; add.u64 %rd10, %rd10, %rd11;
	cp.async.cg.shared.global [%r111+2048], [%rd10], 16, %r110;
	and.b32 %r107, %r166, 0x02000000; setp.eq.u32 %p4, %r107, 0; @%p4 bra LB1_pro_e;
	bfe.u32 %r109, %r166, 16, 4; add.u32 %r109, %r109, %r103; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	bfe.u32 %r108, %r166, 20, 4; shl.b32 %r108, %r108, 4; mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; add.u64 %rd10, %rd10, %rd9;
	cp.async.cg.shared.global [%r111+4096], [%rd10], 16, %r110;
LB1_pro_e:
	cp.async.commit_group;
LB1_tc_loop:
	add.u32 %r112, %r103, 16; and.b32 %r19, %r112, 31; setp.eq.u32 %p2, %r19, 0; @%p2 add.u32 %r112, %r112, %r16;
	setp.eq.u32 %p2, %r104, %r102; add.u32 %r105, %r102, 4608; selp.u32 %r105, %r105, %r102, %p2;
	setp.ge.u32 %p2, %r112, %r18; @%p2 bra LB1_tc_nopf;
	shl.b32 %r111, %r9, 4; add.u32 %r111, %r111, %r105;
	and.b32 %r109, %r166, 15; add.u32 %r109, %r109, %r112; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	and.b32 %r108, %r166, 0xF0; mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; add.u64 %rd10, %rd10, %rd8;
	cp.async.cg.shared.global [%r111+0], [%rd10], 16, %r110;
	bfe.u32 %r109, %r166, 8, 4; add.u32 %r109, %r109, %r112; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	bfe.u32 %r108, %r166, 12, 4; shl.b32 %r108, %r108, 4; and.b32 %r107, %r166, 0x01000000; setp.ne.u32 %p4, %r107, 0;
	mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; selp.u64 %rd11, %rd9, %rd8, %p4; add.u64 %rd10, %rd10, %rd11;
	cp.async.cg.shared.global [%r111+2048], [%rd10], 16, %r110;
	and.b32 %r107, %r166, 0x02000000; setp.eq.u32 %p4, %r107, 0; @%p4 bra LB1_pf_e;
	bfe.u32 %r109, %r166, 16, 4; add.u32 %r109, %r109, %r112; setp.lt.u32 %p3, %r109, %r18; selp.u32 %r110, 16, 0, %p3; min.u32 %r109, %r109, %r106;
	bfe.u32 %r108, %r166, 20, 4; shl.b32 %r108, %r108, 4; mul.wide.u32 %rd10, %r109, 144; cvt.u64.u32 %rd7, %r108; add.u64 %rd10, %rd10, %rd7; add.u64 %rd10, %rd10, %rd9;
	cp.async.cg.shared.global [%r111+4096], [%rd10], 16, %r110;
LB1_pf_e:
	cp.async.commit_group;
	cp.async.wait_group 1; bra LB1_tc_ready;
LB1_tc_nopf:
	cp.async.wait_group 0;
LB1_tc_ready:
	bar.sync 0;
	add.u32 %r128, %r104, %r142;
	@%p10 bra LB1_odd_k;
	ld.shared.u32 %r123, [%r128+0]; ld.shared.u32 %r167, [%r128+4]; ld.shared.u32 %r168, [%r128+8]; ld.shared.u32 %r169, [%r128+12]; ld.shared.u32 %r170, [%r128+16];
	prmt.b32 %r120, %r123, %r123, 0x1010;
	prmt.b32 %r171, %r123, %r167, 0x5432; prmt.b32 %r167, %r167, %r168, 0x5432; prmt.b32 %r168, %r168, %r169, 0x5432; prmt.b32 %r169, %r169, %r170, 0x5432;
	mov.b32 %r170, %r169; mov.b32 %r169, %r168; mov.b32 %r168, %r167; mov.b32 %r167, %r171; bra LB1_dec_k;
LB1_odd_k:
	ld.shared.u16 %r123, [%r128+0]; prmt.b32 %r120, %r123, %r123, 0x1010;
	ld.shared.u32 %r167, [%r128+2]; ld.shared.u32 %r168, [%r128+6]; ld.shared.u32 %r169, [%r128+10]; ld.shared.u32 %r170, [%r128+14];
LB1_dec_k:
	prmt.b32 %r122, %r167, %r167, 0x3120;
	lop3.b32 %r148, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r148, %r148, %r101; mul.rn.f16x2 %r148, %r148, %r120;
	shr.b32 %r152, %r122, 8; lop3.b32 %r152, %r152, %r99, %r100, 0xEA; sub.rn.f16x2 %r152, %r152, %r101; mul.rn.f16x2 %r152, %r152, %r120;
	shr.b32 %r156, %r122, 4; lop3.b32 %r156, %r156, %r99, %r100, 0xEA; sub.rn.f16x2 %r156, %r156, %r101; mul.rn.f16x2 %r156, %r156, %r120;
	shr.b32 %r160, %r122, 12; lop3.b32 %r160, %r160, %r99, %r100, 0xEA; sub.rn.f16x2 %r160, %r160, %r101; mul.rn.f16x2 %r160, %r160, %r120;
	prmt.b32 %r122, %r168, %r168, 0x3120;
	lop3.b32 %r149, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r149, %r149, %r101; mul.rn.f16x2 %r149, %r149, %r120;
	shr.b32 %r153, %r122, 8; lop3.b32 %r153, %r153, %r99, %r100, 0xEA; sub.rn.f16x2 %r153, %r153, %r101; mul.rn.f16x2 %r153, %r153, %r120;
	shr.b32 %r157, %r122, 4; lop3.b32 %r157, %r157, %r99, %r100, 0xEA; sub.rn.f16x2 %r157, %r157, %r101; mul.rn.f16x2 %r157, %r157, %r120;
	shr.b32 %r161, %r122, 12; lop3.b32 %r161, %r161, %r99, %r100, 0xEA; sub.rn.f16x2 %r161, %r161, %r101; mul.rn.f16x2 %r161, %r161, %r120;
	prmt.b32 %r122, %r169, %r169, 0x3120;
	lop3.b32 %r150, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r150, %r150, %r101; mul.rn.f16x2 %r150, %r150, %r120;
	shr.b32 %r154, %r122, 8; lop3.b32 %r154, %r154, %r99, %r100, 0xEA; sub.rn.f16x2 %r154, %r154, %r101; mul.rn.f16x2 %r154, %r154, %r120;
	shr.b32 %r158, %r122, 4; lop3.b32 %r158, %r158, %r99, %r100, 0xEA; sub.rn.f16x2 %r158, %r158, %r101; mul.rn.f16x2 %r158, %r158, %r120;
	shr.b32 %r162, %r122, 12; lop3.b32 %r162, %r162, %r99, %r100, 0xEA; sub.rn.f16x2 %r162, %r162, %r101; mul.rn.f16x2 %r162, %r162, %r120;
	prmt.b32 %r122, %r170, %r170, 0x3120;
	lop3.b32 %r151, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r151, %r151, %r101; mul.rn.f16x2 %r151, %r151, %r120;
	shr.b32 %r155, %r122, 8; lop3.b32 %r155, %r155, %r99, %r100, 0xEA; sub.rn.f16x2 %r155, %r155, %r101; mul.rn.f16x2 %r155, %r155, %r120;
	shr.b32 %r159, %r122, 4; lop3.b32 %r159, %r159, %r99, %r100, 0xEA; sub.rn.f16x2 %r159, %r159, %r101; mul.rn.f16x2 %r159, %r159, %r120;
	shr.b32 %r163, %r122, 12; lop3.b32 %r163, %r163, %r99, %r100, 0xEA; sub.rn.f16x2 %r163, %r163, %r101; mul.rn.f16x2 %r163, %r163, %r120;
	st.shared.v4.b32 [%r143+0],  {%r148, %r149, %r150, %r151};
	st.shared.v4.b32 [%r143+16], {%r152, %r153, %r154, %r155};
	st.shared.v4.b32 [%r143+32], {%r156, %r157, %r158, %r159};
	st.shared.v4.b32 [%r143+48], {%r160, %r161, %r162, %r163};
	add.u32 %r128, %r104, %r142; add.u32 %r128, %r128, 2304;
	@%p10 bra LB1_odd_v;
	ld.shared.u32 %r123, [%r128+0]; ld.shared.u32 %r167, [%r128+4]; ld.shared.u32 %r168, [%r128+8]; ld.shared.u32 %r169, [%r128+12]; ld.shared.u32 %r170, [%r128+16];
	prmt.b32 %r120, %r123, %r123, 0x1010;
	prmt.b32 %r171, %r123, %r167, 0x5432; prmt.b32 %r167, %r167, %r168, 0x5432; prmt.b32 %r168, %r168, %r169, 0x5432; prmt.b32 %r169, %r169, %r170, 0x5432;
	mov.b32 %r170, %r169; mov.b32 %r169, %r168; mov.b32 %r168, %r167; mov.b32 %r167, %r171; bra LB1_dec_v;
LB1_odd_v:
	ld.shared.u16 %r123, [%r128+0]; prmt.b32 %r120, %r123, %r123, 0x1010;
	ld.shared.u32 %r167, [%r128+2]; ld.shared.u32 %r168, [%r128+6]; ld.shared.u32 %r169, [%r128+10]; ld.shared.u32 %r170, [%r128+14];
LB1_dec_v:
	prmt.b32 %r122, %r167, %r167, 0x3120;
	lop3.b32 %r148, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r148, %r148, %r101; mul.rn.f16x2 %r148, %r148, %r120;
	shr.b32 %r149, %r122, 8; lop3.b32 %r149, %r149, %r99, %r100, 0xEA; sub.rn.f16x2 %r149, %r149, %r101; mul.rn.f16x2 %r149, %r149, %r120;
	shr.b32 %r152, %r122, 4; lop3.b32 %r152, %r152, %r99, %r100, 0xEA; sub.rn.f16x2 %r152, %r152, %r101; mul.rn.f16x2 %r152, %r152, %r120;
	shr.b32 %r153, %r122, 12; lop3.b32 %r153, %r153, %r99, %r100, 0xEA; sub.rn.f16x2 %r153, %r153, %r101; mul.rn.f16x2 %r153, %r153, %r120;
	prmt.b32 %r122, %r168, %r168, 0x3120;
	lop3.b32 %r150, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r150, %r150, %r101; mul.rn.f16x2 %r150, %r150, %r120;
	shr.b32 %r151, %r122, 8; lop3.b32 %r151, %r151, %r99, %r100, 0xEA; sub.rn.f16x2 %r151, %r151, %r101; mul.rn.f16x2 %r151, %r151, %r120;
	shr.b32 %r154, %r122, 4; lop3.b32 %r154, %r154, %r99, %r100, 0xEA; sub.rn.f16x2 %r154, %r154, %r101; mul.rn.f16x2 %r154, %r154, %r120;
	shr.b32 %r155, %r122, 12; lop3.b32 %r155, %r155, %r99, %r100, 0xEA; sub.rn.f16x2 %r155, %r155, %r101; mul.rn.f16x2 %r155, %r155, %r120;
	st.shared.v4.b32 [%r144+0],      {%r148, %r149, %r150, %r151};
	st.shared.v4.b32 [%r144+32], {%r152, %r153, %r154, %r155};
	prmt.b32 %r122, %r169, %r169, 0x3120;
	lop3.b32 %r148, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r148, %r148, %r101; mul.rn.f16x2 %r148, %r148, %r120;
	shr.b32 %r149, %r122, 8; lop3.b32 %r149, %r149, %r99, %r100, 0xEA; sub.rn.f16x2 %r149, %r149, %r101; mul.rn.f16x2 %r149, %r149, %r120;
	shr.b32 %r152, %r122, 4; lop3.b32 %r152, %r152, %r99, %r100, 0xEA; sub.rn.f16x2 %r152, %r152, %r101; mul.rn.f16x2 %r152, %r152, %r120;
	shr.b32 %r153, %r122, 12; lop3.b32 %r153, %r153, %r99, %r100, 0xEA; sub.rn.f16x2 %r153, %r153, %r101; mul.rn.f16x2 %r153, %r153, %r120;
	prmt.b32 %r122, %r170, %r170, 0x3120;
	lop3.b32 %r150, %r122, %r99, %r100, 0xEA; sub.rn.f16x2 %r150, %r150, %r101; mul.rn.f16x2 %r150, %r150, %r120;
	shr.b32 %r151, %r122, 8; lop3.b32 %r151, %r151, %r99, %r100, 0xEA; sub.rn.f16x2 %r151, %r151, %r101; mul.rn.f16x2 %r151, %r151, %r120;
	shr.b32 %r154, %r122, 4; lop3.b32 %r154, %r154, %r99, %r100, 0xEA; sub.rn.f16x2 %r154, %r154, %r101; mul.rn.f16x2 %r154, %r154, %r120;
	shr.b32 %r155, %r122, 12; lop3.b32 %r155, %r155, %r99, %r100, 0xEA; sub.rn.f16x2 %r155, %r155, %r101; mul.rn.f16x2 %r155, %r155, %r120;
	st.shared.v4.b32 [%r144+16],      {%r148, %r149, %r150, %r151};
	st.shared.v4.b32 [%r144+48], {%r152, %r153, %r154, %r155};
	bar.sync 0;
	@!%p12 bra LB1_b1_skip_mma;
	mov.b32 %r148, 0; mov.b32 %r149, 0; mov.b32 %r150, 0; mov.b32 %r151, 0;
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+0];
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+32];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r35, %r172, %r37, %r172}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r35, %r172, %r37, %r172}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+64];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r39, %r172, %r41, %r172}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r39, %r172, %r41, %r172}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+96];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r43, %r172, %r45, %r172}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r43, %r172, %r45, %r172}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+128];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r47, %r172, %r49, %r172}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r47, %r172, %r49, %r172}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+160];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r51, %r172, %r53, %r172}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r51, %r172, %r53, %r172}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+192];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r55, %r172, %r57, %r172}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r55, %r172, %r57, %r172}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+224];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r59, %r172, %r61, %r172}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r59, %r172, %r61, %r172}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+256];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r63, %r172, %r65, %r172}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r63, %r172, %r65, %r172}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+288];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r67, %r172, %r69, %r172}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r67, %r172, %r69, %r172}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+320];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r71, %r172, %r73, %r172}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r71, %r172, %r73, %r172}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+352];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r75, %r172, %r77, %r172}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r75, %r172, %r77, %r172}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+384];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r79, %r172, %r81, %r172}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r79, %r172, %r81, %r172}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+416];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r83, %r172, %r85, %r172}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r83, %r172, %r85, %r172}, {%r126, %r127}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r145+448];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r87, %r172, %r89, %r172}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r87, %r172, %r89, %r172}, {%r136, %r137}, {%r150, %r151};
	ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r145+480];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r91, %r172, %r93, %r172}, {%r124, %r125}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r91, %r172, %r93, %r172}, {%r126, %r127}, {%r150, %r151};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r148, %r149}, {%r95, %r172, %r97, %r172}, {%r134, %r135}, {%r148, %r149};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r150, %r151}, {%r95, %r172, %r97, %r172}, {%r136, %r137}, {%r150, %r151};
	mov.b32 {%h0, %h1}, %r148; cvt.f32.f16 %f10, %h0; cvt.f32.f16 %f11, %h1;
	mov.b32 {%h0, %h1}, %r150; cvt.f32.f16 %f14, %h0; cvt.f32.f16 %f15, %h1;
	shl.b32 %r129, %r12, 1; add.u32 %r129, %r129, %r103;
	setp.lt.u32 %p7, %r129, %r28; selp.f32 %f10, %f10, 0fff800000, %p7;
	add.u32 %r108, %r129, 1; setp.lt.u32 %p7, %r108, %r28; selp.f32 %f11, %f11, 0fff800000, %p7;
	add.u32 %r108, %r129, 8; setp.lt.u32 %p7, %r108, %r28; selp.f32 %f14, %f14, 0fff800000, %p7;
	add.u32 %r108, %r129, 9; setp.lt.u32 %p7, %r108, %r28; selp.f32 %f15, %f15, 0fff800000, %p7;
	max.f32 %f18, %f10, %f11; max.f32 %f18, %f18, %f14; max.f32 %f18, %f18, %f15;
	shfl.sync.bfly.b32 %f19, %f18, 1, 31, 0xffffffff; max.f32 %f18, %f18, %f19;
	shfl.sync.bfly.b32 %f19, %f18, 2, 31, 0xffffffff; max.f32 %f18, %f18, %f19;
	max.f32 %f20, %f6, %f18;
	setp.ge.f32 %p7, %f8, 0f43000000; vote.sync.any.pred %p8, %p7, 0xffffffff; @!%p8 bra LB1_no_ovf0;
	add.f32 %f23, %f20, 0f40000000; selp.f32 %f20, %f23, %f20, %p7;
	shfl.sync.bfly.b32 %f19, %f20, 1, 31, 0xffffffff; max.f32 %f20, %f20, %f19;
	shfl.sync.bfly.b32 %f19, %f20, 2, 31, 0xffffffff; max.f32 %f20, %f20, %f19;
LB1_no_ovf0:
	sub.f32 %f21, %f6, %f20; ex2.approx.ftz.f32 %f21, %f21; mov.f32 %f6, %f20;
	sub.f32 %f10, %f10, %f20; ex2.approx.ftz.f32 %f10, %f10;
	sub.f32 %f11, %f11, %f20; ex2.approx.ftz.f32 %f11, %f11;
	sub.f32 %f14, %f14, %f20; ex2.approx.ftz.f32 %f14, %f14;
	sub.f32 %f15, %f15, %f20; ex2.approx.ftz.f32 %f15, %f15;
	mul.f32 %f8, %f8, %f21; add.f32 %f8, %f8, %f10; add.f32 %f8, %f8, %f11; add.f32 %f8, %f8, %f14; add.f32 %f8, %f8, %f15;
	cvt.rn.f16x2.f32 %r130, %f11, %f10;
	cvt.rn.f16x2.f32 %r132, %f15, %f14;
	setp.eq.f32 %p7, %f21, 0f3f800000; vote.sync.all.pred %p7, %p7, 0xffffffff; @%p7 bra LB1_skip_resc;
	cvt.rn.f16x2.f32 %r148, %f21, %f21;
	mul.rn.f16x2 %ro0, %ro0, %r148;
	mul.rn.f16x2 %ro1, %ro1, %r148;
	mul.rn.f16x2 %ro2, %ro2, %r148;
	mul.rn.f16x2 %ro3, %ro3, %r148;
	mul.rn.f16x2 %ro4, %ro4, %r148;
	mul.rn.f16x2 %ro5, %ro5, %r148;
	mul.rn.f16x2 %ro6, %ro6, %r148;
	mul.rn.f16x2 %ro7, %ro7, %r148;
	mul.rn.f16x2 %ro8, %ro8, %r148;
	mul.rn.f16x2 %ro9, %ro9, %r148;
	mul.rn.f16x2 %ro10, %ro10, %r148;
	mul.rn.f16x2 %ro11, %ro11, %r148;
	mul.rn.f16x2 %ro12, %ro12, %r148;
	mul.rn.f16x2 %ro13, %ro13, %r148;
	mul.rn.f16x2 %ro14, %ro14, %r148;
	mul.rn.f16x2 %ro15, %ro15, %r148;
	mul.rn.f16x2 %ro16, %ro16, %r148;
	mul.rn.f16x2 %ro17, %ro17, %r148;
	mul.rn.f16x2 %ro18, %ro18, %r148;
	mul.rn.f16x2 %ro19, %ro19, %r148;
	mul.rn.f16x2 %ro20, %ro20, %r148;
	mul.rn.f16x2 %ro21, %ro21, %r148;
	mul.rn.f16x2 %ro22, %ro22, %r148;
	mul.rn.f16x2 %ro23, %ro23, %r148;
	mul.rn.f16x2 %ro24, %ro24, %r148;
	mul.rn.f16x2 %ro25, %ro25, %r148;
	mul.rn.f16x2 %ro26, %ro26, %r148;
	mul.rn.f16x2 %ro27, %ro27, %r148;
	mul.rn.f16x2 %ro28, %ro28, %r148;
	mul.rn.f16x2 %ro29, %ro29, %r148;
	mul.rn.f16x2 %ro30, %ro30, %r148;
	mul.rn.f16x2 %ro31, %ro31, %r148;
LB1_skip_resc:
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+0];
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+32];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro0, %r173}, {%r130, %r172, %r132, %r172}, {%r124, %r125}, {%ro0, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro1, %r173}, {%r130, %r172, %r132, %r172}, {%r126, %r127}, {%ro1, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+64];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro2, %r173}, {%r130, %r172, %r132, %r172}, {%r134, %r135}, {%ro2, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro3, %r173}, {%r130, %r172, %r132, %r172}, {%r136, %r137}, {%ro3, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+96];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro4, %r173}, {%r130, %r172, %r132, %r172}, {%r124, %r125}, {%ro4, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro5, %r173}, {%r130, %r172, %r132, %r172}, {%r126, %r127}, {%ro5, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+128];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro6, %r173}, {%r130, %r172, %r132, %r172}, {%r134, %r135}, {%ro6, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro7, %r173}, {%r130, %r172, %r132, %r172}, {%r136, %r137}, {%ro7, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+160];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro8, %r173}, {%r130, %r172, %r132, %r172}, {%r124, %r125}, {%ro8, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro9, %r173}, {%r130, %r172, %r132, %r172}, {%r126, %r127}, {%ro9, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+192];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro10, %r173}, {%r130, %r172, %r132, %r172}, {%r134, %r135}, {%ro10, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro11, %r173}, {%r130, %r172, %r132, %r172}, {%r136, %r137}, {%ro11, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+224];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro12, %r173}, {%r130, %r172, %r132, %r172}, {%r124, %r125}, {%ro12, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro13, %r173}, {%r130, %r172, %r132, %r172}, {%r126, %r127}, {%ro13, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+256];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro14, %r173}, {%r130, %r172, %r132, %r172}, {%r134, %r135}, {%ro14, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro15, %r173}, {%r130, %r172, %r132, %r172}, {%r136, %r137}, {%ro15, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+288];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro16, %r173}, {%r130, %r172, %r132, %r172}, {%r124, %r125}, {%ro16, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro17, %r173}, {%r130, %r172, %r132, %r172}, {%r126, %r127}, {%ro17, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+320];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro18, %r173}, {%r130, %r172, %r132, %r172}, {%r134, %r135}, {%ro18, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro19, %r173}, {%r130, %r172, %r132, %r172}, {%r136, %r137}, {%ro19, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+352];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro20, %r173}, {%r130, %r172, %r132, %r172}, {%r124, %r125}, {%ro20, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro21, %r173}, {%r130, %r172, %r132, %r172}, {%r126, %r127}, {%ro21, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+384];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro22, %r173}, {%r130, %r172, %r132, %r172}, {%r134, %r135}, {%ro22, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro23, %r173}, {%r130, %r172, %r132, %r172}, {%r136, %r137}, {%ro23, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+416];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro24, %r173}, {%r130, %r172, %r132, %r172}, {%r124, %r125}, {%ro24, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro25, %r173}, {%r130, %r172, %r132, %r172}, {%r126, %r127}, {%ro25, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r124, %r125, %r126, %r127}, [%r146+448];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro26, %r173}, {%r130, %r172, %r132, %r172}, {%r134, %r135}, {%ro26, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro27, %r173}, {%r130, %r172, %r132, %r172}, {%r136, %r137}, {%ro27, %r172};
	ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%r134, %r135, %r136, %r137}, [%r146+480];
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro28, %r173}, {%r130, %r172, %r132, %r172}, {%r124, %r125}, {%ro28, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro29, %r173}, {%r130, %r172, %r132, %r172}, {%r126, %r127}, {%ro29, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro30, %r173}, {%r130, %r172, %r132, %r172}, {%r134, %r135}, {%ro30, %r172};
	mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%ro31, %r173}, {%r130, %r172, %r132, %r172}, {%r136, %r137}, {%ro31, %r172};
	LB1_b1_skip_mma:
	bar.sync 0;
	mov.u32 %r103, %r112; mov.u32 %r104, %r105; setp.lt.u32 %p2, %r103, %r18; @%p2 bra LB1_tc_loop;
LB1_tc_store:
	@!%p12 bra LB1_b1_exit;
	ld.param.u64 %rd3, [p_pm]; ld.param.u64 %rd4, [p_pl]; ld.param.u64 %rd5, [p_po];
	shfl.sync.bfly.b32 %f19, %f8, 1, 31, 0xffffffff; add.f32 %f8, %f8, %f19;
	shfl.sync.bfly.b32 %f19, %f8, 2, 31, 0xffffffff; add.f32 %f8, %f8, %f19;
	setp.eq.u32 %p8, %r12, 0;
	@!%p0 bra LB1_tc_skip_0;
	mad.lo.u32 %r164, %r27, %r3, %r7; mul.wide.u32 %rd7, %r164, 4;
	mul.f32 %f23, %f6, 0f3f317218; add.u64 %rd10, %rd3, %rd7; @%p8 st.global.f32 [%rd10], %f23;
	add.u64 %rd10, %rd4, %rd7; @%p8 st.global.f32 [%rd10], %f8;
	shl.b32 %r19, %r164, 8; shl.b32 %r20, %r12, 1; add.u32 %r19, %r19, %r20; mul.wide.u32 %rd7, %r19, 4; add.u64 %rd7, %rd7, %rd5;
	mov.b32 {%h0, %h1}, %ro0; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+0], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro1; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+32], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro2; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+64], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro3; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+96], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro4; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+128], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro5; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+160], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro6; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+192], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro7; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+224], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro8; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+256], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro9; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+288], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro10; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+320], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro11; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+352], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro12; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+384], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro13; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+416], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro14; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+448], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro15; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+480], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro16; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+512], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro17; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+544], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro18; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+576], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro19; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+608], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro20; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+640], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro21; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+672], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro22; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+704], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro23; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+736], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro24; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+768], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro25; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+800], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro26; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+832], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro27; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+864], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro28; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+896], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro29; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+928], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro30; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+960], {%f2, %f3};
	mov.b32 {%h0, %h1}, %ro31; cvt.f32.f16 %f2, %h0; cvt.f32.f16 %f3, %h1; st.global.v2.f32 [%rd7+992], {%f2, %f3};
LB1_tc_skip_0:
LB1_b1_exit:
	ret;
}

// ============================================================================
// 42. bonsai_topk_stage1_f32(logits, cand_val, cand_idx, vocab, batch, k)
//     Non-destructive single-pass Stage-1 exact top-k over contiguous 2048-elem
//     slices (8 logits/thread loaded once into registers; 32 regs sm_80 /
//     37 regs sm_120, 0 spills). Deterministic tie-break: higher f32 wins,
//     equal f32 -> lower token index wins.
//     Grid: (ceil(vocab / 2048), batch, 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry bonsai_topk_stage1_f32(
	.param .u64 p_logits,
	.param .u64 p_cval,
	.param .u64 p_cidx,
	.param .u32 p_vocab,
	.param .u32 p_batch,
	.param .u32 p_k
)
{
	.shared .align 4 .f32 sm_v[8];
	.shared .align 4 .u32 sm_i[8];
	.shared .align 4 .u32 sm_win[1];
	.reg .pred %p<6>;
	.reg .b32 %r<24>;
	.reg .b64 %rd<12>;
	.reg .f32 %f<8>, %fv<8>;

	ld.param.u64 %rd1, [p_logits];
	ld.param.u64 %rd2, [p_cval];
	ld.param.u64 %rd3, [p_cidx];
	ld.param.u32 %r1, [p_vocab];
	ld.param.u32 %r2, [p_batch];
	ld.param.u32 %r3, [p_k];

	mov.u32 %r4, %ctaid.x;   // cta
	mov.u32 %r5, %ctaid.y;   // row
	mov.u32 %r6, %tid.x;     // tid (0..255)
	mov.u32 %r7, %nctaid.x;  // n_blocks
	setp.ge.u32 %p0, %r5, %r2;
	@%p0 bra L_TK1_EXIT;

	shr.u32 %r8, %r6, 5;     // warp (0..7)
	and.b32 %r9, %r6, 31;    // lane (0..31)
	shl.b32 %r10, %r4, 11;
	add.u32 %r10, %r10, %r6; // base = cta * 2048 + tid

	mul.wide.u32 %rd4, %r5, %r1;
	shl.b64 %rd4, %rd4, 2;
	add.u64 %rd5, %rd1, %rd4; // row_logits

	mov.u32 %r11, 0;
	mov.f32 %f0, 0fff800000;
	mov.u32 %r12, 0xffffffff;
	mov.f32 %fv0, 0fff800000; mov.f32 %fv1, 0fff800000;
	mov.f32 %fv2, 0fff800000; mov.f32 %fv3, 0fff800000;
	mov.f32 %fv4, 0fff800000; mov.f32 %fv5, 0fff800000;
	mov.f32 %fv6, 0fff800000; mov.f32 %fv7, 0fff800000;

	mov.u32 %r13, %r10;
	setp.lt.u32 %p1, %r13, %r1; @!%p1 bra L_TK1_L1;
	mul.wide.u32 %rd6, %r13, 4; add.u64 %rd7, %rd5, %rd6; ld.global.nc.f32 %fv0, [%rd7];
	or.b32 %r11, %r11, 1;
	setp.gt.f32 %p2, %fv0, %f0; setp.eq.f32 %p3, %fv0, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv0; @%p2 mov.u32 %r12, %r13;
L_TK1_L1:
	add.u32 %r13, %r10, 256;
	setp.lt.u32 %p1, %r13, %r1; @!%p1 bra L_TK1_L2;
	mul.wide.u32 %rd6, %r13, 4; add.u64 %rd7, %rd5, %rd6; ld.global.nc.f32 %fv1, [%rd7];
	or.b32 %r11, %r11, 2;
	setp.gt.f32 %p2, %fv1, %f0; setp.eq.f32 %p3, %fv1, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv1; @%p2 mov.u32 %r12, %r13;
L_TK1_L2:
	add.u32 %r13, %r10, 512;
	setp.lt.u32 %p1, %r13, %r1; @!%p1 bra L_TK1_L3;
	mul.wide.u32 %rd6, %r13, 4; add.u64 %rd7, %rd5, %rd6; ld.global.nc.f32 %fv2, [%rd7];
	or.b32 %r11, %r11, 4;
	setp.gt.f32 %p2, %fv2, %f0; setp.eq.f32 %p3, %fv2, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv2; @%p2 mov.u32 %r12, %r13;
L_TK1_L3:
	add.u32 %r13, %r10, 768;
	setp.lt.u32 %p1, %r13, %r1; @!%p1 bra L_TK1_L4;
	mul.wide.u32 %rd6, %r13, 4; add.u64 %rd7, %rd5, %rd6; ld.global.nc.f32 %fv3, [%rd7];
	or.b32 %r11, %r11, 8;
	setp.gt.f32 %p2, %fv3, %f0; setp.eq.f32 %p3, %fv3, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv3; @%p2 mov.u32 %r12, %r13;
L_TK1_L4:
	add.u32 %r13, %r10, 1024;
	setp.lt.u32 %p1, %r13, %r1; @!%p1 bra L_TK1_L5;
	mul.wide.u32 %rd6, %r13, 4; add.u64 %rd7, %rd5, %rd6; ld.global.nc.f32 %fv4, [%rd7];
	or.b32 %r11, %r11, 16;
	setp.gt.f32 %p2, %fv4, %f0; setp.eq.f32 %p3, %fv4, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv4; @%p2 mov.u32 %r12, %r13;
L_TK1_L5:
	add.u32 %r13, %r10, 1280;
	setp.lt.u32 %p1, %r13, %r1; @!%p1 bra L_TK1_L6;
	mul.wide.u32 %rd6, %r13, 4; add.u64 %rd7, %rd5, %rd6; ld.global.nc.f32 %fv5, [%rd7];
	or.b32 %r11, %r11, 32;
	setp.gt.f32 %p2, %fv5, %f0; setp.eq.f32 %p3, %fv5, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv5; @%p2 mov.u32 %r12, %r13;
L_TK1_L6:
	add.u32 %r13, %r10, 1536;
	setp.lt.u32 %p1, %r13, %r1; @!%p1 bra L_TK1_L7;
	mul.wide.u32 %rd6, %r13, 4; add.u64 %rd7, %rd5, %rd6; ld.global.nc.f32 %fv6, [%rd7];
	or.b32 %r11, %r11, 64;
	setp.gt.f32 %p2, %fv6, %f0; setp.eq.f32 %p3, %fv6, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv6; @%p2 mov.u32 %r12, %r13;
L_TK1_L7:
	add.u32 %r13, %r10, 1792;
	setp.lt.u32 %p1, %r13, %r1; @!%p1 bra L_TK1_LDONE;
	mul.wide.u32 %rd6, %r13, 4; add.u64 %rd7, %rd5, %rd6; ld.global.nc.f32 %fv7, [%rd7];
	or.b32 %r11, %r11, 128;
	setp.gt.f32 %p2, %fv7, %f0; setp.eq.f32 %p3, %fv7, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv7; @%p2 mov.u32 %r12, %r13;
L_TK1_LDONE:

	mad.lo.u32 %r14, %r5, %r7, %r4;
	mul.lo.u32 %r14, %r14, %r3;
	mul.wide.u32 %rd8, %r14, 4;
	add.u64 %rd9, %rd2, %rd8;
	add.u64 %rd10, %rd3, %rd8;

	mov.u32 %r15, 0;
L_TK1_SLOT:
	setp.ge.u32 %p0, %r15, %r3;
	@%p0 bra L_TK1_EXIT;

	mov.f32 %f1, %f0;
	mov.u32 %r16, %r12;

	shfl.sync.bfly.b32 %f2, %f1, 16, 31, 0xffffffff; shfl.sync.bfly.b32 %r17, %r16, 16, 31, 0xffffffff;
	setp.gt.f32 %p1, %f2, %f1; setp.eq.f32 %p2, %f2, %f1; setp.lt.u32 %p3, %r17, %r16; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f1, %f2; @%p1 mov.u32 %r16, %r17;

	shfl.sync.bfly.b32 %f2, %f1, 8, 31, 0xffffffff; shfl.sync.bfly.b32 %r17, %r16, 8, 31, 0xffffffff;
	setp.gt.f32 %p1, %f2, %f1; setp.eq.f32 %p2, %f2, %f1; setp.lt.u32 %p3, %r17, %r16; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f1, %f2; @%p1 mov.u32 %r16, %r17;

	shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff; shfl.sync.bfly.b32 %r17, %r16, 4, 31, 0xffffffff;
	setp.gt.f32 %p1, %f2, %f1; setp.eq.f32 %p2, %f2, %f1; setp.lt.u32 %p3, %r17, %r16; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f1, %f2; @%p1 mov.u32 %r16, %r17;

	shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff; shfl.sync.bfly.b32 %r17, %r16, 2, 31, 0xffffffff;
	setp.gt.f32 %p1, %f2, %f1; setp.eq.f32 %p2, %f2, %f1; setp.lt.u32 %p3, %r17, %r16; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f1, %f2; @%p1 mov.u32 %r16, %r17;

	shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff; shfl.sync.bfly.b32 %r17, %r16, 1, 31, 0xffffffff;
	setp.gt.f32 %p1, %f2, %f1; setp.eq.f32 %p2, %f2, %f1; setp.lt.u32 %p3, %r17, %r16; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f1, %f2; @%p1 mov.u32 %r16, %r17;

	setp.eq.u32 %p1, %r9, 0;
	@!%p1 bra L_TK1_S1;
	shl.b32 %r18, %r8, 2;
	mov.u32 %r19, sm_v; add.u32 %r19, %r19, %r18; st.shared.f32 [%r19], %f1;
	mov.u32 %r19, sm_i; add.u32 %r19, %r19, %r18; st.shared.u32 [%r19], %r16;
L_TK1_S1:
	bar.sync 0;

	setp.ne.u32 %p1, %r8, 0;
	@%p1 bra L_TK1_S2;
	mov.f32 %f1, 0fff800000;
	mov.u32 %r16, 0xffffffff;
	setp.lt.u32 %p2, %r9, 8;
	@!%p2 bra L_TK1_W0R;
	shl.b32 %r18, %r9, 2;
	mov.u32 %r19, sm_v; add.u32 %r19, %r19, %r18; ld.shared.f32 %f1, [%r19];
	mov.u32 %r19, sm_i; add.u32 %r19, %r19, %r18; ld.shared.u32 %r16, [%r19];
L_TK1_W0R:
	shfl.sync.bfly.b32 %f2, %f1, 4, 31, 0xffffffff; shfl.sync.bfly.b32 %r17, %r16, 4, 31, 0xffffffff;
	setp.gt.f32 %p1, %f2, %f1; setp.eq.f32 %p2, %f2, %f1; setp.lt.u32 %p3, %r17, %r16; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f1, %f2; @%p1 mov.u32 %r16, %r17;

	shfl.sync.bfly.b32 %f2, %f1, 2, 31, 0xffffffff; shfl.sync.bfly.b32 %r17, %r16, 2, 31, 0xffffffff;
	setp.gt.f32 %p1, %f2, %f1; setp.eq.f32 %p2, %f2, %f1; setp.lt.u32 %p3, %r17, %r16; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f1, %f2; @%p1 mov.u32 %r16, %r17;

	shfl.sync.bfly.b32 %f2, %f1, 1, 31, 0xffffffff; shfl.sync.bfly.b32 %r17, %r16, 1, 31, 0xffffffff;
	setp.gt.f32 %p1, %f2, %f1; setp.eq.f32 %p2, %f2, %f1; setp.lt.u32 %p3, %r17, %r16; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f1, %f2; @%p1 mov.u32 %r16, %r17;

	setp.ne.u32 %p1, %r9, 0;
	@%p1 bra L_TK1_S2;
	st.shared.u32 [sm_win], %r16;
	mul.wide.u32 %rd6, %r15, 4;
	add.u64 %rd7, %rd9, %rd6; st.global.f32 [%rd7], %f1;
	add.u64 %rd7, %rd10, %rd6; st.global.u32 [%rd7], %r16;
L_TK1_S2:
	bar.sync 0;

	add.u32 %r15, %r15, 1;
	setp.ge.u32 %p0, %r15, %r3;
	@%p0 bra L_TK1_EXIT;

	ld.shared.u32 %r18, [sm_win];
	and.b32 %r19, %r18, 255;
	setp.eq.u32 %p1, %r19, %r6;
	setp.ne.u32 %p2, %r18, 0xffffffff;
	and.pred %p1, %p1, %p2;
	@!%p1 bra L_TK1_SLOT;

	sub.u32 %r20, %r18, %r10;
	shr.u32 %r20, %r20, 8;
	mov.u32 %r21, 1;
	shl.b32 %r21, %r21, %r20;
	not.b32 %r21, %r21;
	and.b32 %r11, %r11, %r21;

	mov.f32 %f0, 0fff800000;
	mov.u32 %r12, 0xffffffff;

	and.b32 %r22, %r11, 1; setp.ne.u32 %p1, %r22, 0; @!%p1 bra L_TK1_R1;
	mov.u32 %r13, %r10;
	setp.gt.f32 %p2, %fv0, %f0; setp.eq.f32 %p3, %fv0, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv0; @%p2 mov.u32 %r12, %r13;
L_TK1_R1:
	and.b32 %r22, %r11, 2; setp.ne.u32 %p1, %r22, 0; @!%p1 bra L_TK1_R2;
	add.u32 %r13, %r10, 256;
	setp.gt.f32 %p2, %fv1, %f0; setp.eq.f32 %p3, %fv1, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv1; @%p2 mov.u32 %r12, %r13;
L_TK1_R2:
	and.b32 %r22, %r11, 4; setp.ne.u32 %p1, %r22, 0; @!%p1 bra L_TK1_R3;
	add.u32 %r13, %r10, 512;
	setp.gt.f32 %p2, %fv2, %f0; setp.eq.f32 %p3, %fv2, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv2; @%p2 mov.u32 %r12, %r13;
L_TK1_R3:
	and.b32 %r22, %r11, 8; setp.ne.u32 %p1, %r22, 0; @!%p1 bra L_TK1_R4;
	add.u32 %r13, %r10, 768;
	setp.gt.f32 %p2, %fv3, %f0; setp.eq.f32 %p3, %fv3, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv3; @%p2 mov.u32 %r12, %r13;
L_TK1_R4:
	and.b32 %r22, %r11, 16; setp.ne.u32 %p1, %r22, 0; @!%p1 bra L_TK1_R5;
	add.u32 %r13, %r10, 1024;
	setp.gt.f32 %p2, %fv4, %f0; setp.eq.f32 %p3, %fv4, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv4; @%p2 mov.u32 %r12, %r13;
L_TK1_R5:
	and.b32 %r22, %r11, 32; setp.ne.u32 %p1, %r22, 0; @!%p1 bra L_TK1_R6;
	add.u32 %r13, %r10, 1280;
	setp.gt.f32 %p2, %fv5, %f0; setp.eq.f32 %p3, %fv5, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv5; @%p2 mov.u32 %r12, %r13;
L_TK1_R6:
	and.b32 %r22, %r11, 64; setp.ne.u32 %p1, %r22, 0; @!%p1 bra L_TK1_R7;
	add.u32 %r13, %r10, 1536;
	setp.gt.f32 %p2, %fv6, %f0; setp.eq.f32 %p3, %fv6, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv6; @%p2 mov.u32 %r12, %r13;
L_TK1_R7:
	and.b32 %r22, %r11, 128; setp.ne.u32 %p1, %r22, 0; @!%p1 bra L_TK1_SLOT;
	add.u32 %r13, %r10, 1792;
	setp.gt.f32 %p2, %fv7, %f0; setp.eq.f32 %p3, %fv7, %f0; setp.lt.u32 %p4, %r13, %r12; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %fv7; @%p2 mov.u32 %r12, %r13;
	bra L_TK1_SLOT;

L_TK1_EXIT:
	ret;
}

// ============================================================================
// 43. bonsai_topk_stage2_f32(cand_val, cand_idx, out_val, out_idx, am_out,
//                            n_cand, batch, k)
//     Reduces n_blocks * k candidates per row to the exact global top-k (also
//     writing am_out[row] = out_idx[row * k]; 32 regs sm_80 / 40 regs sm_120,
//     0 spills). Grid: (batch, 1, 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry bonsai_topk_stage2_f32(
	.param .u64 p_cval,
	.param .u64 p_cidx,
	.param .u64 p_oval,
	.param .u64 p_oidx,
	.param .u64 p_amout,
	.param .u32 p_ncand,
	.param .u32 p_batch,
	.param .u32 p_k
)
{
	.shared .align 4 .f32 sm_v[8];
	.shared .align 4 .u32 sm_i[8];
	.shared .align 4 .u32 sm_p[8];
	.reg .pred %p<6>;
	.reg .b32 %r<24>;
	.reg .b64 %rd<14>;
	.reg .f32 %f<6>;

	ld.param.u64 %rd1, [p_cval];
	ld.param.u64 %rd2, [p_cidx];
	ld.param.u64 %rd3, [p_oval];
	ld.param.u64 %rd4, [p_oidx];
	ld.param.u64 %rd5, [p_amout];
	ld.param.u32 %r1, [p_ncand];
	ld.param.u32 %r2, [p_batch];
	ld.param.u32 %r3, [p_k];

	mov.u32 %r4, %ctaid.x;   // row
	mov.u32 %r5, %tid.x;     // tid (0..255)
	setp.ge.u32 %p0, %r4, %r2;
	@%p0 bra L_TK2_EXIT;

	shr.u32 %r6, %r5, 5;     // warp
	and.b32 %r7, %r5, 31;    // lane

	mul.wide.u32 %rd6, %r4, %r1;
	shl.b64 %rd6, %rd6, 2;
	add.u64 %rd7, %rd1, %rd6; // row_cval
	add.u64 %rd8, %rd2, %rd6; // row_cidx

	mul.wide.u32 %rd9, %r4, %r3;
	shl.b64 %rd9, %rd9, 2;
	add.u64 %rd10, %rd3, %rd9; // row_oval
	add.u64 %rd11, %rd4, %rd9; // row_oidx

	mov.u32 %r8, 0;
L_TK2_SLOT:
	setp.ge.u32 %p0, %r8, %r3;
	@%p0 bra L_TK2_EXIT;

	mov.f32 %f0, 0fff800000;
	mov.u32 %r9, 0xffffffff;
	mov.u32 %r10, 0xffffffff;

	mov.u32 %r11, %r5;
L_TK2_SCAN:
	setp.ge.u32 %p1, %r11, %r1;
	@%p1 bra L_TK2_RED;
	mul.wide.u32 %rd12, %r11, 4;
	add.u64 %rd13, %rd8, %rd12;
	ld.global.u32 %r12, [%rd13];
	setp.eq.u32 %p2, %r12, 0xffffffff;
	@%p2 bra L_TK2_NEXT;
	add.u64 %rd13, %rd7, %rd12;
	ld.global.f32 %f1, [%rd13];
	setp.gt.f32 %p2, %f1, %f0;
	setp.eq.f32 %p3, %f1, %f0;
	setp.lt.u32 %p4, %r12, %r9;
	and.pred %p3, %p3, %p4;
	or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %f1;
	@%p2 mov.u32 %r9, %r12;
	@%p2 mov.u32 %r10, %r11;
L_TK2_NEXT:
	add.u32 %r11, %r11, 256;
	bra L_TK2_SCAN;

L_TK2_RED:
	shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 16, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 16, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 8, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 8, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 4, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 4, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 2, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 2, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 1, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 1, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	setp.eq.u32 %p1, %r7, 0;
	@!%p1 bra L_TK2_S1;
	shl.b32 %r14, %r6, 2;
	mov.u32 %r15, sm_v; add.u32 %r15, %r15, %r14; st.shared.f32 [%r15], %f0;
	mov.u32 %r15, sm_i; add.u32 %r15, %r15, %r14; st.shared.u32 [%r15], %r9;
	mov.u32 %r15, sm_p; add.u32 %r15, %r15, %r14; st.shared.u32 [%r15], %r10;
L_TK2_S1:
	bar.sync 0;

	setp.ne.u32 %p1, %r6, 0;
	@%p1 bra L_TK2_S2;
	mov.f32 %f0, 0fff800000;
	mov.u32 %r9, 0xffffffff;
	mov.u32 %r10, 0xffffffff;
	setp.lt.u32 %p2, %r7, 8;
	@!%p2 bra L_TK2_W0R;
	shl.b32 %r14, %r7, 2;
	mov.u32 %r15, sm_v; add.u32 %r15, %r15, %r14; ld.shared.f32 %f0, [%r15];
	mov.u32 %r15, sm_i; add.u32 %r15, %r15, %r14; ld.shared.u32 %r9, [%r15];
	mov.u32 %r15, sm_p; add.u32 %r15, %r15, %r14; ld.shared.u32 %r10, [%r15];
L_TK2_W0R:
	shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 4, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 4, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 2, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 2, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 1, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 1, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	setp.ne.u32 %p1, %r7, 0;
	@%p1 bra L_TK2_S2;
	mul.wide.u32 %rd12, %r8, 4;
	add.u64 %rd13, %rd10, %rd12; st.global.f32 [%rd13], %f0;
	add.u64 %rd13, %rd11, %rd12; st.global.u32 [%rd13], %r9;
	setp.eq.u32 %p2, %r8, 0;
	@!%p2 bra L_TK2_MARK;
	mul.wide.u32 %rd12, %r4, 4;
	add.u64 %rd13, %rd5, %rd12; st.global.u32 [%rd13], %r9;
L_TK2_MARK:
	setp.ne.u32 %p2, %r10, 0xffffffff;
	@!%p2 bra L_TK2_S2;
	mul.wide.u32 %rd12, %r10, 4;
	add.u64 %rd13, %rd8, %rd12;
	mov.u32 %r16, 0xffffffff;
	st.global.u32 [%rd13], %r16;
	membar.cta;
L_TK2_S2:
	bar.sync 0;
	add.u32 %r8, %r8, 1;
	bra L_TK2_SLOT;

L_TK2_EXIT:
	ret;
}

// ============================================================================
// 44. bonsai_draft_topk_sample_chain_f32(
//         cand_val, cand_idx, shortlist_ids, out_prob, out_id,
//         tok_ids, dst_slot, mtp_tok, mtp_pos_dev, pos_dev,
//         seed_dev, params_dev, n_cand, k)
//     Fused Stage-2 top-k + shortlist vocab mapping + exact filtered softmax Q
//     (top_p -> min_p -> temp) + domain-separated 64-bit SplitMix64 draw +
//     MTP draft chain update. Emits exact normalized f32 draft probs `out_prob`
//     and mapped vocab ids `out_id` for lossless Leviathan/Chen verification.
//     Grid: (1, 1, 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry bonsai_draft_topk_sample_chain_f32(
	.param .u64 p_cval,
	.param .u64 p_cidx,
	.param .u64 p_ids,
	.param .u64 p_oprob,
	.param .u64 p_oid,
	.param .u64 p_tok_ids,
	.param .u32 p_dst_slot,
	.param .u64 p_mtp_tok,
	.param .u64 p_mtp_pos,
	.param .u64 p_pos_dev,
	.param .u64 p_seed_dev,
	.param .u64 p_params_dev,
	.param .u32 p_ncand,
	.param .u32 p_k
)
{
	.shared .align 4 .f32 sm_v[8];
	.shared .align 4 .u32 sm_i[8];
	.shared .align 4 .u32 sm_p[8];
	.shared .align 4 .f32 sm_ov[64];
	.shared .align 4 .u32 sm_oi[64];
	.shared .align 4 .f32 sm_w[64];
	.reg .pred %p<6>;
	.reg .b32 %r<26>;
	.reg .b64 %rd<22>;
	.reg .f32 %f<14>;
	.reg .f64 %fd<8>;

	ld.param.u64 %rd1, [p_cval];
	ld.param.u64 %rd2, [p_cidx];
	ld.param.u64 %rd3, [p_ids];
	ld.param.u64 %rd4, [p_oprob];
	ld.param.u64 %rd5, [p_oid];
	ld.param.u32 %r1, [p_ncand];
	ld.param.u32 %r3, [p_k];

	mov.u32 %r5, %tid.x;
	shr.u32 %r6, %r5, 5;     // warp
	and.b32 %r7, %r5, 31;    // lane

	// ---- Phase 1: Stage-2 top-k selection into sm_ov[0..k], sm_oi[0..k] ----
	mov.u32 %r8, 0;
L_DS_SLOT:
	setp.ge.u32 %p0, %r8, %r3;
	@%p0 bra L_DS_SAMPLE;

	mov.f32 %f0, 0fff800000;
	mov.u32 %r9, 0xffffffff;
	mov.u32 %r10, 0xffffffff;

	mov.u32 %r11, %r5;
L_DS_SCAN:
	setp.ge.u32 %p1, %r11, %r1;
	@%p1 bra L_DS_RED;
	mul.wide.u32 %rd12, %r11, 4;
	add.u64 %rd13, %rd2, %rd12;
	ld.global.u32 %r12, [%rd13];
	setp.eq.u32 %p2, %r12, 0xffffffff;
	@%p2 bra L_DS_NEXT;
	add.u64 %rd13, %rd1, %rd12;
	ld.global.f32 %f1, [%rd13];
	setp.gt.f32 %p2, %f1, %f0;
	setp.eq.f32 %p3, %f1, %f0;
	setp.lt.u32 %p4, %r12, %r9;
	and.pred %p3, %p3, %p4;
	or.pred %p2, %p2, %p3;
	@%p2 mov.f32 %f0, %f1;
	@%p2 mov.u32 %r9, %r12;
	@%p2 mov.u32 %r10, %r11;
L_DS_NEXT:
	add.u32 %r11, %r11, 256;
	bra L_DS_SCAN;

L_DS_RED:
	shfl.sync.bfly.b32 %f1, %f0, 16, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 16, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 16, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	shfl.sync.bfly.b32 %f1, %f0, 8, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 8, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 8, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 4, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 4, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 2, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 2, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 1, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 1, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	setp.eq.u32 %p1, %r7, 0;
	@!%p1 bra L_DS_S1;
	shl.b32 %r14, %r6, 2;
	mov.u32 %r15, sm_v; add.u32 %r15, %r15, %r14; st.shared.f32 [%r15], %f0;
	mov.u32 %r15, sm_i; add.u32 %r15, %r15, %r14; st.shared.u32 [%r15], %r9;
	mov.u32 %r15, sm_p; add.u32 %r15, %r15, %r14; st.shared.u32 [%r15], %r10;
L_DS_S1:
	bar.sync 0;

	setp.ne.u32 %p1, %r6, 0;
	@%p1 bra L_DS_S2;
	mov.f32 %f0, 0fff800000;
	mov.u32 %r9, 0xffffffff;
	mov.u32 %r10, 0xffffffff;
	setp.lt.u32 %p2, %r7, 8;
	@!%p2 bra L_DS_W0R;
	shl.b32 %r14, %r7, 2;
	mov.u32 %r15, sm_v; add.u32 %r15, %r15, %r14; ld.shared.f32 %f0, [%r15];
	mov.u32 %r15, sm_i; add.u32 %r15, %r15, %r14; ld.shared.u32 %r9, [%r15];
	mov.u32 %r15, sm_p; add.u32 %r15, %r15, %r14; ld.shared.u32 %r10, [%r15];
L_DS_W0R:
	shfl.sync.bfly.b32 %f1, %f0, 4, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 4, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 4, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	shfl.sync.bfly.b32 %f1, %f0, 2, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 2, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 2, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	shfl.sync.bfly.b32 %f1, %f0, 1, 31, 0xffffffff; shfl.sync.bfly.b32 %r12, %r9, 1, 31, 0xffffffff; shfl.sync.bfly.b32 %r13, %r10, 1, 31, 0xffffffff;
	setp.gt.f32 %p1, %f1, %f0; setp.eq.f32 %p2, %f1, %f0; setp.lt.u32 %p3, %r12, %r9; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
	@%p1 mov.f32 %f0, %f1; @%p1 mov.u32 %r9, %r12; @%p1 mov.u32 %r10, %r13;

	setp.ne.u32 %p1, %r7, 0;
	@%p1 bra L_DS_S2;
	// Map row index %r9 -> vocab token id via shortlist_ids
	mov.u32 %r17, 0;
	setp.ne.u32 %p2, %r9, 0xffffffff;
	@!%p2 bra L_DS_MSTORE;
	mul.wide.u32 %rd12, %r9, 4;
	add.u64 %rd13, %rd3, %rd12;
	ld.global.nc.u32 %r17, [%rd13];
L_DS_MSTORE:
	shl.b32 %r14, %r8, 2;
	mov.u32 %r15, sm_ov; add.u32 %r15, %r15, %r14; st.shared.f32 [%r15], %f0;
	mov.u32 %r15, sm_oi; add.u32 %r15, %r15, %r14; st.shared.u32 [%r15], %r17;
	setp.ne.u32 %p2, %r10, 0xffffffff;
	@!%p2 bra L_DS_S2;
	mul.wide.u32 %rd12, %r10, 4;
	add.u64 %rd13, %rd2, %rd12;
	mov.u32 %r16, 0xffffffff;
	st.global.u32 [%rd13], %r16;
	membar.cta;
L_DS_S2:
	bar.sync 0;
	add.u32 %r8, %r8, 1;
	bra L_DS_SLOT;

	// ---- Phase 2: tid == 0 filters (top_p -> min_p -> temp), normalizes Q, draws d ~ Q, chains ----
L_DS_SAMPLE:
	setp.ne.u32 %p0, %r5, 0;
	@%p0 bra L_DS_EXIT;

	ld.param.u64 %rd6, [p_tok_ids];
	ld.param.u32 %r18, [p_dst_slot];
	ld.param.u64 %rd7, [p_mtp_tok];
	ld.param.u64 %rd8, [p_mtp_pos];
	ld.param.u64 %rd9, [p_pos_dev];
	ld.param.u64 %rd10, [p_seed_dev];
	ld.param.u64 %rd11, [p_params_dev];

	ld.global.nc.f32 %f2, [%rd11+0];   // temp
	ld.global.nc.f32 %f3, [%rd11+4];   // top_p
	ld.global.nc.f32 %f4, [%rd11+8];   // min_p_ln
	ld.global.nc.f32 %f5, [%rd11+12];  // min_p

	ld.shared.f32 %f6, [sm_ov+0];      // top logit
	mov.u32 %r19, %r3;                 // kept = k

	// 2a. top_p filter at heat = 1.0 (if top_p < 1.0)
	setp.lt.f32 %p1, %f3, 0f3f800000;
	@!%p1 bra L_DS_MINP;
	mov.f32 %f7, 0f00000000;           // sum_w = 0
	mov.u32 %r20, 0;
L_DS_TP1:
	setp.ge.u32 %p2, %r20, %r19;
	@%p2 bra L_DS_TP2_INIT;
	shl.b32 %r14, %r20, 2;
	mov.u32 %r15, sm_ov; add.u32 %r15, %r15, %r14; ld.shared.f32 %f8, [%r15];
	sub.f32 %f8, %f8, %f6;
	mul.f32 %f8, %f8, 0f3fb8aa3b;      // * log2(e)
	ex2.approx.ftz.f32 %f8, %f8;
	mov.u32 %r15, sm_w; add.u32 %r15, %r15, %r14; st.shared.f32 [%r15], %f8;
	add.f32 %f7, %f7, %f8;
	add.u32 %r20, %r20, 1;
	bra L_DS_TP1;
L_DS_TP2_INIT:
	mul.f32 %f9, %f3, %f7;             // goal = top_p * sum_w
	mov.f32 %f10, 0f00000000;          // run = 0
	mov.u32 %r20, 0;
L_DS_TP2:
	setp.ge.u32 %p2, %r20, %r19;
	@%p2 bra L_DS_MINP;
	shl.b32 %r14, %r20, 2;
	mov.u32 %r15, sm_w; add.u32 %r15, %r15, %r14; ld.shared.f32 %f8, [%r15];
	add.f32 %f10, %f10, %f8;
	add.u32 %r20, %r20, 1;
	setp.lt.f32 %p2, %f10, %f9;
	@%p2 bra L_DS_TP2;
	mov.u32 %r19, %r20;                // kept = j + 1

	// 2b. min_p filter (if min_p > 0.0)
L_DS_MINP:
	setp.gt.f32 %p1, %f5, 0f00000000;
	@!%p1 bra L_DS_TEMP;
	add.f32 %f9, %f6, %f4;             // floor = top + ln(min_p)
	mov.u32 %r20, 0;
L_DS_MP:
	setp.ge.u32 %p2, %r20, %r19;
	@%p2 bra L_DS_MP_DONE;
	shl.b32 %r14, %r20, 2;
	mov.u32 %r15, sm_ov; add.u32 %r15, %r15, %r14; ld.shared.f32 %f8, [%r15];
	setp.lt.f32 %p2, %f8, %f9;
	@%p2 bra L_DS_MP_DONE;
	add.u32 %r20, %r20, 1;
	bra L_DS_MP;
L_DS_MP_DONE:
	max.u32 %r19, %r20, 1;

	// 2c. Temperature weights + normalized f32 Q written to out_prob[0..k], out_id[0..k]
L_DS_TEMP:
	div.rn.f32 %f11, 0f3fb8aa3b, %f2;  // log2(e) / temp
	mov.f32 %f7, 0f00000000;           // sum_t = 0
	mov.u32 %r20, 0;
L_DS_T1:
	setp.ge.u32 %p2, %r20, %r19;
	@%p2 bra L_DS_NORM;
	shl.b32 %r14, %r20, 2;
	mov.u32 %r15, sm_ov; add.u32 %r15, %r15, %r14; ld.shared.f32 %f8, [%r15];
	sub.f32 %f8, %f8, %f6;
	mul.f32 %f8, %f8, %f11;
	ex2.approx.ftz.f32 %f8, %f8;
	mov.u32 %r15, sm_w; add.u32 %r15, %r15, %r14; st.shared.f32 [%r15], %f8;
	add.f32 %f7, %f7, %f8;
	add.u32 %r20, %r20, 1;
	bra L_DS_T1;

L_DS_NORM:
	div.rn.f32 %f12, 0f3f800000, %f7;  // inv_sum = 1.0 / sum_t
	mov.f64 %fd0, 0d0000000000000000;  // sum_q (exact f64 sum of stored f32 probs)
	sub.u32 %r14, %r18, 1;
	mul.lo.u32 %r14, %r14, %r3;
	mul.wide.u32 %rd12, %r14, 4;
	add.u64 %rd4, %rd4, %rd12;
	add.u64 %rd5, %rd5, %rd12;
	mov.u32 %r20, 0;
L_DS_STORE_Q:
	setp.ge.u32 %p2, %r20, %r3;
	@%p2 bra L_DS_RNG;
	shl.b32 %r14, %r20, 2;
	mov.u32 %r15, sm_oi; add.u32 %r15, %r15, %r14; ld.shared.u32 %r21, [%r15];
	mul.wide.u32 %rd12, %r20, 4;
	add.u64 %rd13, %rd5, %rd12;
	st.global.u32 [%rd13], %r21;
	mov.f32 %f13, 0f00000000;
	setp.lt.u32 %p3, %r20, %r19;
	@!%p3 bra L_DS_ST_P;
	mov.u32 %r15, sm_w; add.u32 %r15, %r15, %r14; ld.shared.f32 %f8, [%r15];
	mul.rn.f32 %f13, %f8, %f12;
	st.shared.f32 [%r15], %f13;
	cvt.f64.f32 %fd1, %f13;
	add.rn.f64 %fd0, %fd0, %fd1;
L_DS_ST_P:
	add.u64 %rd13, %rd4, %rd12;
	st.global.f32 [%rd13], %f13;
	add.u32 %r20, %r20, 1;
	bra L_DS_STORE_Q;

	// 2d. Exact 64-bit SplitMix64 uniform(seed ^ 0x1111222233334444, base_pos + dst_slot)
L_DS_RNG:
	ld.global.u32 %r22, [%rd9];        // base_pos
	add.u32 %r23, %r22, %r18;          // target_pos = base_pos + dst_slot
	cvt.u64.u32 %rd14, %r23;
	add.u64 %rd14, %rd14, 1;           // pos + 1
	mul.lo.u64 %rd14, %rd14, 0x9e3779b97f4a7c15;
	ld.global.u64 %rd15, [%rd10];      // seed
	xor.b64 %rd15, %rd15, 0x1111222233334444;
	xor.b64 %rd16, %rd15, %rd14;       // z
	shr.u64 %rd17, %rd16, 30;
	xor.b64 %rd16, %rd16, %rd17;
	mul.lo.u64 %rd16, %rd16, 0xbf58476d1ce4e5b9;
	shr.u64 %rd17, %rd16, 27;
	xor.b64 %rd16, %rd16, %rd17;
	mul.lo.u64 %rd16, %rd16, 0x94d049bb133111eb;
	shr.u64 %rd17, %rd16, 31;
	xor.b64 %rd16, %rd16, %rd17;
	shr.u64 %rd16, %rd16, 11;
	cvt.rn.f64.u64 %fd2, %rd16;
	mul.rn.f64 %fd2, %fd2, 0d3ca0000000000000; // u in [0, 1) (exact * 2^-53)

	// 2e. Walk exact CDF of stored f32 probs in f64 to draw index in 0..kept
	mul.rn.f64 %fd3, %fd2, %fd0;       // aim = u * sum_q
	mov.f64 %fd4, 0d0000000000000000;  // run = 0
	mov.u32 %r20, 0;
	sub.u32 %r24, %r19, 1;             // kept - 1
	mov.u32 %r25, %r24;                // picked = kept - 1
L_DS_DRAW:
	setp.ge.u32 %p2, %r20, %r19;
	@%p2 bra L_DS_CHAIN;
	shl.b32 %r14, %r20, 2;
	mov.u32 %r15, sm_w; add.u32 %r15, %r15, %r14; ld.shared.f32 %f8, [%r15];
	cvt.f64.f32 %fd1, %f8;
	add.rn.f64 %fd4, %fd4, %fd1;
	setp.lt.f64 %p2, %fd3, %fd4;
	@%p2 mov.u32 %r25, %r20;
	@%p2 bra L_DS_CHAIN;
	add.u32 %r20, %r20, 1;
	bra L_DS_DRAW;

	// 2f. Chain drawn token -> tok_ids[dst_slot], mtp_tok[0], mtp_pos_dev[0]
L_DS_CHAIN:
	shl.b32 %r14, %r25, 2;
	mov.u32 %r15, sm_oi; add.u32 %r15, %r15, %r14; ld.shared.u32 %r21, [%r15];
	mul.wide.u32 %rd12, %r18, 4;
	add.u64 %rd13, %rd6, %rd12;
	st.global.u32 [%rd13], %r21;
	st.global.u32 [%rd7], %r21;
	st.global.u32 [%rd8], %r23;

L_DS_EXIT:
	ret;
}
";
