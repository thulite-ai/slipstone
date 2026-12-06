//! Phase 6's turbo decode step for [`super::Inkling2CudaEngine`]: the same
//! plan, residual schedule, caches and cursor as Phase 5's persistent
//! graph, in about fifteen launches a visit instead of about sixty.
//!
//! - One input stage (`input_stage_f32`) per attention input set and per
//!   feed-forward input: the residual mix (or the partial row) and the RMS
//!   norm in one block a row; on the loop's later passes four launches
//!   (`gate_mix_f32`, `gate_down_f32`, `gate_apply_f32`,
//!   `rows_rmsnorm_f32`) put the loop controller's gate between them with
//!   its weights read across the device. A layer whose three attention
//!   inputs are one (a local layer off the loop's later passes: one norm,
//!   one query) runs one row.
//! - The attention projections fused by format into at most two matrices
//!   (rows grouped by the input they read), one GEMV each, into one output
//!   buffer at fixed offsets.
//! - The query, K and V post-processing, the relative table and the sink
//!   in one launch (`qkv_post_f32`); the KV append and split-K stage one
//!   are Phase 5's; stage two and the attention gate fused.
//! - The output projection with its convolution and residual, written into
//!   the arena row; the experts' gate, up and activation in one launch over
//!   the relaid-out low-bit bank; the down rows, weighted sum, convolution
//!   and residual in another; the head with its soft cap and argmax.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "offsets and row counts summed from shapes check_layer and validate bound first"
)]

use super::super::p6::{
    ConvResidual, GateOperands, GateScratch, HeadParts, InputStage, LowBitBank6, ProjMatrix,
    ProjRef, QkvPost, Segments,
};
use super::{
    AfterAttn, AttnIn, Bf16Matrix, Context, CursorAttention, DevProj, DeviceSlice, EngineKernels,
    EngineOptions, GatesDev, HEAD_DIM, HostProj, Inkling2ArchConfig, Inkling2CudaEngine,
    Inkling2DeviceWeights, Inkling2LayerHost, Inkling2P6Kernels, LayerDev, LayerForm, Q8HostMatrix,
    Q8Matrix, RESIDUAL_EPSILON, Refusal, Stage, Stream, TokenSource, bad, layer_common,
};

#[path = "engine6p.rs"]
pub(super) mod engine6p;

impl DevProj {
    const fn r(&self) -> ProjRef<'_> {
        match self {
            DevProj::Q8(m) => ProjRef::Q8(m),
            DevProj::Bf16(m) => ProjRef::Bf16(m),
        }
    }
}

/// The output slots of a layer's fused projections, in order.
pub(super) const SLOT_Q: usize = 0;
pub(super) const SLOT_K: usize = 1;
pub(super) const SLOT_V: usize = 2;
pub(super) const SLOT_R: usize = 3;
pub(super) const SLOT_KT: usize = 4;
pub(super) const SLOT_VT: usize = 5;
pub(super) const SLOT_SINK: usize = 6;
pub(super) const SLOT_GATE: usize = 7;

/// One fused projection: its matrix, the ends of its rows reading input 0
/// and inputs 0 to 1, and its first output row.
#[derive(Debug)]
struct FusedGroup {
    m: ProjMatrix,
    ends: [usize; 2],
    yoff: usize,
}

/// A layer in the turbo step's form.
#[derive(Debug)]
pub(super) struct TurboDev {
    groups: Vec<FusedGroup>,
    /// Output offsets of q, k, v, r, k taps, v taps, sink and gate.
    offsets: [usize; 8],
    /// Output rows of every group.
    rows: usize,
    /// The three attention input norms, stacked `[3, hidden]`.
    norm3: DeviceSlice<f32>,
    /// One norm and one query for all three inputs.
    uniform: bool,
    /// Projected K and V taps (a global layer).
    dynamic: bool,
    w13: LowBitBank6,
    w2: LowBitBank6,
}

/// Upload layer `l` in the turbo step's form.
pub(super) fn layer_up_turbo(
    ctx: &Context,
    k6: &Inkling2P6Kernels,
    stream: &Stream,
    cfg: &Inkling2ArchConfig,
    l: &Inkling2LayerHost,
) -> Result<LayerDev, Refusal> {
    let h = cfg.hidden;
    let (e, f) = (cfg.num_experts, cfg.expert_ffn);
    let b = l
        .lowbit
        .as_ref()
        .ok_or_else(|| bad("the turbo step reads low-bit experts only"))?;
    let w13 = LowBitBank6::upload(ctx, k6, stream, b.bits, (e, 2 * f, h), &b.w13_qw, &b.w13_sb)?;
    let w2 = LowBitBank6::upload(ctx, k6, stream, b.bits, (e, h, f), &b.w2_qw, &b.w2_sb)?;
    let sink = HostProj::Bf16(l.w_sink.clone());
    let k_taps = l.k_taps.clone().map(HostProj::Bf16);
    let v_taps = l.v_taps.clone().map(HostProj::Bf16);
    // (slot, input, matrix), by input: the q input's rows, then k's, v's.
    let members: [(usize, usize, Option<&HostProj>); 8] = [
        (SLOT_Q, 0, Some(&l.wq)),
        (SLOT_GATE, 0, Some(&l.w_gate)),
        (SLOT_R, 0, Some(&l.wr)),
        (SLOT_SINK, 0, Some(&sink)),
        (SLOT_K, 1, Some(&l.wk)),
        (SLOT_KT, 1, k_taps.as_ref()),
        (SLOT_V, 2, Some(&l.wv)),
        (SLOT_VT, 2, v_taps.as_ref()),
    ];
    let mut offsets = [0_usize; 8];
    let mut groups = Vec::with_capacity(2);
    let mut yoff = 0;
    for q8 in [true, false] {
        let mine: Vec<(usize, usize, &HostProj)> = members
            .iter()
            .filter_map(|&(slot, input, p)| {
                p.filter(|p| matches!(p, HostProj::Q8(_)) == q8)
                    .map(|p| (slot, input, p))
            })
            .collect();
        if mine.is_empty() {
            continue;
        }
        let mut rows = 0;
        let mut ends = [0_usize; 2];
        for &(slot, input, p) in &mine {
            let (r, k) = p.dims();
            if k != h {
                return Err(bad("a fused projection not over the hidden width"));
            }
            offsets[slot] = yoff + rows;
            rows += r;
            if input == 0 {
                ends[0] = rows;
            }
            if input <= 1 {
                ends[1] = rows;
            }
        }
        let m = if q8 {
            let (mut q, mut s, mut bi) = (Vec::new(), Vec::new(), Vec::new());
            for (_, _, p) in &mine {
                if let HostProj::Q8(m) = p {
                    q.extend_from_slice(m.q());
                    s.extend_from_slice(m.scales());
                    bi.extend_from_slice(m.biases());
                }
            }
            ProjMatrix::Q8(Q8Matrix::upload(
                ctx,
                &Q8HostMatrix::new(rows, h, q, s, bi)?,
            )?)
        } else {
            let mut bits = Vec::with_capacity(rows * h);
            for (_, _, p) in &mine {
                if let HostProj::Bf16(m) = p {
                    bits.extend_from_slice(&m.bits);
                }
            }
            ProjMatrix::Bf16(Bf16Matrix::upload(ctx, rows, h, &bits)?)
        };
        groups.push(FusedGroup { m, ends, yoff });
        yoff += rows;
    }
    let n = &l.attn_norm;
    let uniform = n[0] == n[1]
        && n[1] == n[2]
        && l.attn_query
            .as_ref()
            .is_none_or(|q| q[..h] == q[h..2 * h] && q[h..2 * h] == q[2 * h..]);
    let norm3 = DeviceSlice::upload(ctx, &[n[0].as_slice(), &n[1], &n[2]].concat())?;
    let messages = match &l.messages {
        Some((q, g)) => {
            let cat = |pick: fn(&super::GateHost) -> &super::Bf16Host| -> Vec<u16> {
                g.iter()
                    .flat_map(|g| pick(g).bits.iter().copied())
                    .collect()
            };
            Some((
                DeviceSlice::upload(ctx, q)?,
                GatesDev::Stacked {
                    down: DeviceSlice::upload(ctx, &cat(|g| &g.down))?,
                    gain: DeviceSlice::upload(ctx, &cat(|g| &g.gain))?,
                    forget: DeviceSlice::upload(ctx, &cat(|g| &g.forget))?,
                },
            ))
        }
        None => None,
    };
    let form = LayerForm::Turbo(Box::new(TurboDev {
        groups,
        offsets,
        rows: yoff,
        norm3,
        uniform,
        dynamic: l.k_taps.is_some(),
        w13,
        w2,
    }));
    layer_common(ctx, l, form, messages)
}

/// The turbo step's buffers beyond Phase 5's.
#[derive(Debug)]
pub(super) struct TurboScratch {
    /// Every fused projection's outputs.
    proj: DeviceSlice<f32>,
    /// The three attention inputs, normed.
    in3: DeviceSlice<f32>,
    /// The head's first argmax stage.
    head: HeadParts,
    /// The gated inputs' intermediate rows.
    gate: GateScratch,
}

impl TurboScratch {
    /// The turbo step's buffers when `weights` are in its form (and none
    /// otherwise).
    pub(super) fn for_weights(
        ctx: &Context,
        cfg: &Inkling2ArchConfig,
        weights: &Inkling2DeviceWeights,
        kernels: &EngineKernels,
        opts: EngineOptions,
    ) -> Result<Option<TurboScratch>, Refusal> {
        let mut rows = 0;
        let mut turbo = 0;
        for l in &weights.layers {
            if let LayerForm::Turbo(t) = &l.form {
                rows = rows.max(t.rows);
                turbo += 1;
            }
        }
        if turbo == 0 {
            return Ok(None);
        }
        if turbo != weights.layers.len() {
            return Err(bad("weights with layers of both forms"));
        }
        if !opts.cursor {
            return Err(bad("the turbo step runs in the cursor mode only"));
        }
        if kernels.k6.is_none() {
            return Err(bad("the turbo step needs the Phase 6 kernels"));
        }
        Ok(Some(TurboScratch {
            proj: DeviceSlice::zeroed(ctx, rows)?,
            in3: DeviceSlice::zeroed(ctx, 3 * cfg.hidden)?,
            head: HeadParts::new(ctx, weights.head_rows)?,
            gate: GateScratch::new(ctx, 3, cfg.hidden, cfg.gate_rank)?,
        }))
    }
}

impl Inkling2CudaEngine {
    /// A decode step's layer input: Phase 9's kernels (`n` 1 of the batched
    /// form, each output Phase 6's) when the engine loaded them, else Phase
    /// 6's own.
    fn turbo_input(
        &self,
        k6: &Inkling2P6Kernels,
        stream: &Stream,
        input: InputStage<'_>,
        gate: Option<GateOperands<'_>>,
        t: &TurboScratch,
    ) -> Result<(), Refusal> {
        let (h, al) = (self.cfg.hidden, self.arena.len());
        let out_ts = input.blocks * h;
        match (&self.kernels.kp, &self.kernels.k9, gate) {
            (Some(kp), Some(k9), Some(g)) => {
                let (xm, c) = t.gate.parts();
                let (xm, c) = ((xm, xm.len()), (c, c.len()));
                kp.gated_input_tok_by(Some(k9.gate_mix9()), stream, input, g, xm, c, 1, al, out_ts)
            }
            (Some(kp), Some(k9), None) => {
                kp.input_stage_tok_by(Some(k9.input_stage9()), stream, input, 1, al, out_ts)
            }
            (_, _, Some(g)) => k6.gated_input(stream, input, g, &t.gate),
            (_, _, None) => k6.input_stage(stream, input),
        }
    }

    /// Queue one turbo decode step (the cursor mode's: no position in any
    /// launch), as [`Inkling2CudaEngine::record_step`] does Phase 5's.
    pub(super) fn record_turbo(
        &self,
        stream: &Stream,
        from: TokenSource,
        mark: &mut dyn FnMut(Stage) -> Result<(), Refusal>,
        t: &TurboScratch,
    ) -> Result<(), Refusal> {
        let k6 = self
            .kernels
            .k6
            .as_ref()
            .ok_or_else(|| bad("the turbo step needs the Phase 6 kernels"))?;
        let (k2, k4, k5) = (&self.kernels.k2, &self.kernels.k4, &self.kernels.k5);
        let (s, w, cfg) = (&self.s, &*self.weights, &self.cfg);
        let (cur, taus) = self
            .cursor
            .as_ref()
            .map(|(c, t)| (c, t))
            .ok_or_else(|| bad("the turbo step runs in the cursor mode only"))?;
        let h = cfg.hidden;
        let (heads, kvh) = (cfg.num_q_heads, cfg.num_kv_heads);
        let norm = cfg.normalize_residual_values;
        let taps = cfg.conv_taps;
        let scale = (1.0 / (HEAD_DIM as f64).sqrt()) as f32;
        mark(Stage::Embed)?;
        self.record_embed(stream, from)?;
        for (vi, (op, vs)) in self.sched.visits.iter().zip(&self.visits).enumerate() {
            let l = &w.layers[op.visit.layer];
            let LayerForm::Turbo(td) = &l.form else {
                return Err(bad("separate (Phase 4) weights run Phase 5's step"));
            };
            let gates = match (op.messages, &l.messages) {
                (Some(span), Some((queries, GatesDev::Stacked { down, gain, forget }))) => {
                    Some((span, queries, down, gain, forget))
                }
                (None, _) => None,
                (Some(_), _) => return Err(bad("a loop pass on a layer with no stacked gates")),
            };
            let gate_at = |g0: usize| {
                gates.map(|(span, queries, down, gain, forget)| GateOperands {
                    queries,
                    mix: (span.first, span.n),
                    g0,
                    down,
                    gain,
                    forget,
                    gates: 4,
                    rank: cfg.gate_rank,
                })
            };
            let uniform = td.uniform && gates.is_none();
            let (mix, part_row) = match op.attn_in {
                AttnIn::Partial(r) => ((0, 0), r),
                AttnIn::Mix(span) => ((span.first, span.n), 0),
            };
            let input = InputStage {
                arena: &self.arena,
                rows: &self.rows,
                queries: l.attn_query.as_ref().unwrap_or(&td.norm3),
                q0: 0,
                mix,
                part_row,
                norm: &td.norm3,
                out: &t.in3,
                blocks: if uniform { 1 } else { 3 },
                hidden: h,
                eps: cfg.norm_eps,
                mix_eps: RESIDUAL_EPSILON,
                normalize: norm,
            };
            if let Some(g) = gate_at(0) {
                mark(Stage::Controller)?;
                self.turbo_input(k6, stream, input, Some(g), t)?;
            } else {
                mark(Stage::Mix)?;
                self.turbo_input(k6, stream, input, None, t)?;
            }
            mark(Stage::ProjQkv)?;
            let offsets = if uniform { [0, 0, 0] } else { [0, h, 2 * h] };
            for g in &td.groups {
                let seg = Segments {
                    ends: g.ends,
                    offsets,
                };
                k6.gemv3(stream, &g.m, &t.in3, seg, &t.proj, g.yoff)?;
            }
            mark(Stage::Norm)?;
            let local = op.visit.local;
            let range = cfg.rel_range(local);
            let rel = if local { &s.rel_local } else { &s.rel_global };
            let o = td.offsets;
            k6.qkv_post(
                stream,
                QkvPost {
                    proj: &t.proj,
                    offsets: [
                        o[SLOT_Q],
                        o[SLOT_K],
                        o[SLOT_V],
                        o[SLOT_R],
                        o[SLOT_KT],
                        o[SLOT_VT],
                        o[SLOT_SINK],
                    ],
                    q_scale: &l.q_scale,
                    k_conv: &l.k_conv,
                    v_conv: &l.v_conv,
                    k_state: &vs.k_state,
                    v_state: &vs.v_state,
                    rel_scale: &l.rel_scale,
                    rel_proj: &l.rel_proj,
                    q_out: &s.q,
                    k_out: &s.k_conv,
                    v_out: &s.v_conv,
                    rel_out: rel,
                    sink_out: &s.sink,
                    tau: (!local).then_some((taus, cur)),
                    cursor: cur,
                    taus,
                    heads,
                    kv_heads: kvh,
                    taps,
                    dynamic: td.dynamic,
                    range,
                    d_rel: cfg.rel_dim,
                    qk_clip: cfg.qk_clip,
                    rel_clip: cfg.rel_clip,
                    eps: cfg.norm_eps,
                },
            )?;
            mark(Stage::Attention)?;
            let cache = vs.cache.as_ref();
            k5.kv_append_cursor(stream, &s.k_conv, &s.v_conv, cache, cur)?;
            if let Some((tk, tv)) = self.trace.get(vi) {
                k4.row_copy(stream, &s.k_conv, 0, tk, 0, kvh * HEAD_DIM)?;
                k4.row_copy(stream, &s.v_conv, 0, tv, 0, kvh * HEAD_DIM)?;
            }
            let split = if local {
                &self.split
            } else {
                &self.split_global
            };
            let cs = CursorAttention {
                heads,
                kv_heads: kvh,
                capacity: vs.capacity,
                distances: range,
                scale,
                window: vs.window,
            };
            k5.rel_attn_splitk_cursor_stage_one(
                stream, &s.q, cache, rel, &s.sink, &s.attn, split, cs, cur,
            )?;
            k6.attn_merge_gate(stream, split, &s.sink, &t.proj, o[SLOT_GATE], &s.gated)?;
            mark(Stage::ProjO)?;
            let (part, new, add) = match op.after {
                AfterAttn::Boundary { new } => (new, new, false),
                AfterAttn::Add { partial, new } => (partial, new, true),
            };
            k6.gemv_conv_res(
                stream,
                l.wo.r(),
                &s.gated,
                ConvResidual {
                    conv: &l.attn_conv,
                    state: &vs.attn_state,
                    arena: &self.arena,
                    taps,
                    part,
                    new,
                    add,
                },
            )?;
            let input = InputStage {
                arena: &self.arena,
                rows: &self.rows,
                queries: &l.ffn_query,
                q0: 0,
                mix: (op.ffn_mix.first, op.ffn_mix.n),
                part_row: 0,
                norm: &l.ffn_norm,
                out: &s.ffn_h,
                blocks: 1,
                hidden: h,
                eps: cfg.norm_eps,
                mix_eps: RESIDUAL_EPSILON,
                normalize: norm,
            };
            if let Some(g) = gate_at(3) {
                mark(Stage::Controller)?;
                self.turbo_input(k6, stream, input, Some(g), t)?;
            } else {
                mark(Stage::Mix)?;
                self.turbo_input(k6, stream, input, None, t)?;
            }
            mark(Stage::Router)?;
            k6.gemv3(
                stream,
                &l.router,
                &s.ffn_h,
                Segments::one(),
                &s.router_logits,
                0,
            )?;
            mark(Stage::Situ)?;
            k2.moe_router_topk(
                stream,
                &s.router_logits,
                l.router_bias.as_ref(),
                &s.topk_idx,
                &s.topk_w,
                cfg.route_scale,
            )?;
            mark(Stage::MoeW13)?;
            k6.moe_w13_situ(
                stream,
                &td.w13,
                &s.topk_idx,
                &s.ffn_h,
                &s.act,
                cfg.gate_cap,
                cfg.up_cap,
            )?;
            mark(Stage::MoeW2)?;
            k6.moe_w2_conv_res(
                stream,
                &td.w2,
                (&s.topk_idx, &s.topk_w),
                &s.act,
                &s.down_out,
                ConvResidual {
                    conv: &l.ffn_conv,
                    state: &vs.ffn_state,
                    arena: &self.arena,
                    taps,
                    part: op.ffn_partial,
                    new: op.ffn_new,
                    add: true,
                },
            )?;
        }
        self.record_turbo_tail(stream, mark, t)
    }

    /// The step's end after its visits: the final mix and norm of the
    /// arena, the head, its soft cap and the greedy choice.
    pub(super) fn record_turbo_tail(
        &self,
        stream: &Stream,
        mark: &mut dyn FnMut(Stage) -> Result<(), Refusal>,
        t: &TurboScratch,
    ) -> Result<(), Refusal> {
        let k6 = self
            .kernels
            .k6
            .as_ref()
            .ok_or_else(|| bad("the turbo step needs the Phase 6 kernels"))?;
        let (s, w, cfg) = (&self.s, &*self.weights, &self.cfg);
        let (h, norm) = (cfg.hidden, cfg.normalize_residual_values);
        mark(Stage::Mix)?;
        self.turbo_input(
            k6,
            stream,
            InputStage {
                arena: &self.arena,
                rows: &self.rows,
                queries: &w.output_query,
                q0: 0,
                mix: (self.sched.final_mix.first, self.sched.final_mix.n),
                part_row: 0,
                norm: &w.output_norm,
                out: &s.hid,
                blocks: 1,
                hidden: h,
                eps: cfg.norm_eps,
                mix_eps: RESIDUAL_EPSILON,
                normalize: norm,
            },
            None,
            t,
        )?;
        mark(Stage::Head)?;
        k6.head_argmax(
            stream,
            w.lm_head.r(),
            &s.hid,
            &self.logits,
            &t.head,
            (&self.best_id, &self.best_logit),
            cfg.final_logit_softcapping,
        )
    }
}
