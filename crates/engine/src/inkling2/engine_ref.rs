//! The engines' independent CPU references: each stage an `f64` reference
//! of [`super::reference`] or [`super::reference4`] (written from
//! the reference model code, not from the PTX), the values between stages
//! held as the `f32` the device holds, and the step's bookkeeping (the
//! residual blocks, the loop's prelude and previous pass, the caches)
//! written again here from `graph/model.rs` and `decode/draft.rs` rather
//! than shared with [`super::engine`].
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::integer_division,
    reason = "an oracle over a configuration Inkling2ArchConfig::validate bounds first"
)]

use std::io::{Read, Seek};

use super::engine::{
    Bf16Host, HostCaches, HostProj, Inkling2ArchConfig, Inkling2HostWeights, KvPrecision, KvRows,
    LowBitLayerHost,
};
use super::p5::Q4HostRows;
use super::reference::{self, AttentionShape};
use super::reference4::{self, HeadNormRef};
use super::reference5;
use super::{GgmlType, GgufFile, HEAD_DIM, Q8HostMatrix, RESIDUAL_EPSILON, SituParams};
use crate::Refusal;

fn bad(detail: impl Into<String>) -> Refusal {
    super::shape("engine reference", detail)
}

fn proj(p: &HostProj, x: &[f32]) -> Result<Vec<f32>, Refusal> {
    match p {
        HostProj::Q8(m) => reference::q8_0_gemv(m, x),
        HostProj::Bf16(m) => bf16(m, x),
    }
}

fn bf16(m: &Bf16Host, x: &[f32]) -> Result<Vec<f32>, Refusal> {
    reference::bf16_gemv(&m.bits, m.rows, m.k, x)
}

fn empty_cache(kv_heads: usize, capacity: usize) -> Result<Q8HostMatrix, Refusal> {
    let rows = kv_heads * capacity;
    let groups = rows * HEAD_DIM / super::Q8_GROUP;
    Q8HostMatrix::new(
        rows,
        HEAD_DIM,
        vec![0; rows * HEAD_DIM],
        vec![0; groups],
        vec![0; groups],
    )
}

/// Bytes (quants, scales and biases) where two `q8_0` matrices of one shape
/// differ; `usize::MAX` for shapes that differ.
#[must_use]
pub fn q8_byte_diff(a: &Q8HostMatrix, b: &Q8HostMatrix) -> usize {
    if a.q().len() != b.q().len() || a.scales().len() != b.scales().len() {
        return usize::MAX;
    }
    let q = a.q().iter().zip(b.q()).filter(|(x, y)| x != y).count();
    let s = a
        .scales()
        .iter()
        .zip(b.scales())
        .filter(|(x, y)| x != y)
        .count();
    let bi = a
        .biases()
        .iter()
        .zip(b.biases())
        .filter(|(x, y)| x != y)
        .count();
    q + s + bi
}

/// A decoded step: the capped logits, the greedy token and its logit.
pub type Decoded = (Vec<f32>, u32, f32);

/// What a synced step saw, per visit (or layer): the reference's own K and
/// V rows (before the quantization), and the cache bytes where its own
/// append differs from the adopted cache's.
#[derive(Debug, Default, Clone)]
pub struct KvSync {
    /// The reference's own K and V rows.
    pub kv: KvRows,
    /// Bytes its own append differs from the adopted cache by.
    pub flips: Vec<usize>,
}

/// Append `k`, `v` to the cache pair, then (when `adopt` holds the other
/// engine's caches after the same append) count the bytes they differ by
/// and take them, so a quantization step that lands either side of a
/// rounding edge does not carry into later steps.
fn append_synced(
    k_cache: &mut Q8HostMatrix,
    v_cache: &mut Q8HostMatrix,
    kv: (&[f32], &[f32]),
    at: (usize, usize, usize),
    adopt: Option<(&Q8HostMatrix, &Q8HostMatrix)>,
    sync: &mut KvSync,
) -> Result<(), Refusal> {
    let (kvh, capacity, pos) = at;
    let (kc, vc) = reference::kv_append(k_cache, v_cache, kv.0, kv.1, kvh, capacity, pos)?;
    sync.kv.push((kv.0.to_vec(), kv.1.to_vec()));
    if let Some((gk, gv)) = adopt {
        sync.flips
            .push(q8_byte_diff(&kc, gk).saturating_add(q8_byte_diff(&vc, gv)));
        *k_cache = gk.clone();
        *v_cache = gv.clone();
    } else {
        sync.flips.push(0);
        *k_cache = kc;
        *v_cache = vc;
    }
    Ok(())
}

struct RefVisit {
    k: Q8HostMatrix,
    v: Q8HostMatrix,
    /// A global visit's q4 caches (Phase 5), in place of `k` and `v`.
    q4: Option<(Q4HostRows, Q4HostRows)>,
    capacity: usize,
    window: usize,
    k_state: Vec<f32>,
    v_state: Vec<f32>,
    attn_state: Vec<f32>,
    ffn_state: Vec<f32>,
}

/// Words (quants and scales) where two q4 row sets of one shape differ;
/// `usize::MAX` for shapes that differ.
fn q4_word_diff(a: &Q4HostRows, b: &Q4HostRows) -> usize {
    if a.words().len() != b.words().len() || a.scale_words().len() != b.scale_words().len() {
        return usize::MAX;
    }
    let q = a
        .words()
        .iter()
        .zip(b.words())
        .filter(|(x, y)| x != y)
        .count();
    let s = a
        .scale_words()
        .iter()
        .zip(b.scale_words())
        .filter(|(x, y)| x != y)
        .count();
    q + s
}

/// The routed experts over low-bit banks (Phase 5), each expert's w13 one
/// matrix of `2 ffn` rows, gate rows first: the gate and up projections of
/// every route (`[top_k, ffn]` each), from [`reference5::lowbit_gemv`].
fn lowbit_gate_up(
    b: &LowBitLayerHost,
    idx: &[u32],
    x: &[f32],
    (f, h): (usize, usize),
) -> Result<(Vec<f32>, Vec<f32>), Refusal> {
    let (mut g, mut u) = (
        Vec::with_capacity(idx.len() * f),
        Vec::with_capacity(idx.len() * f),
    );
    for &e in idx {
        let m = b.expert(true, e as usize, 2 * f, h)?;
        let y = reference5::lowbit_gemv(&m, x)?;
        g.extend_from_slice(&y[..f]);
        u.extend_from_slice(&y[f..]);
    }
    Ok((g, u))
}

/// The low-bit down projection: route `s`'s expert w2 times its row of
/// `act` (`[top_k, ffn]`), `[top_k, hidden]`.
fn lowbit_down(
    b: &LowBitLayerHost,
    idx: &[u32],
    act: &[f32],
    (f, h): (usize, usize),
) -> Result<Vec<f32>, Refusal> {
    let mut y = Vec::with_capacity(idx.len() * h);
    for (s, &e) in idx.iter().enumerate() {
        let m = b.expert(false, e as usize, h, f)?;
        y.extend(reference5::lowbit_gemv(&m, &act[s * f..(s + 1) * f])?);
    }
    Ok(y)
}

/// The looped Inkling2 decoder in `f64` stages, one token per step.
pub struct Inkling2RefEngine<'w> {
    cfg: Inkling2ArchConfig,
    w: &'w Inkling2HostWeights,
    visits: Vec<RefVisit>,
    pos: usize,
}

impl core::fmt::Debug for Inkling2RefEngine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Inkling2RefEngine(pos {})", self.pos)
    }
}

/// `mix_residuals` of `blocks` then `partial` by `query`.
fn mix(
    blocks: &[Vec<f32>],
    partial: &[f32],
    query: &[f32],
    normalize: bool,
) -> Result<Vec<f32>, Refusal> {
    let mut sources: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
    sources.push(partial);
    reference4::attn_res_mix(&sources, query, normalize)
}

/// Go `messageGate.apply` (the separate projections).
fn message_gate(
    g: &super::engine::GateHost,
    input: &[f32],
    message: &[f32],
) -> Result<Vec<f32>, Refusal> {
    let h = input.len();
    let mut pair = input.to_vec();
    pair.extend_from_slice(message);
    let normed = reference::rmsnorm(&pair, &vec![1.0; h], h, RESIDUAL_EPSILON)?;
    let compressed = bf16(&g.down, &normed)?;
    let gain = bf16(&g.gain, &compressed)?;
    let forget = bf16(&g.forget, &compressed)?;
    reference4::message_gate(input, message, &gain, &forget)
}

impl<'w> Inkling2RefEngine<'w> {
    /// A reference at position 0.
    ///
    /// # Errors
    ///
    /// As [`Inkling2ArchConfig::validate`].
    pub fn new(
        cfg: &Inkling2ArchConfig,
        w: &'w Inkling2HostWeights,
    ) -> Result<Inkling2RefEngine<'w>, Refusal> {
        Inkling2RefEngine::with_global_kv(cfg, w, KvPrecision::Q8)
    }

    /// A reference at position 0 whose global visits keep `global_kv`
    /// caches (each q4 row quantized as [`Q4HostRows::quantize`], attended
    /// dequantized by [`reference5::rel_attn_decode_rows`]).
    ///
    /// # Errors
    ///
    /// As [`Inkling2ArchConfig::validate`].
    pub fn with_global_kv(
        cfg: &Inkling2ArchConfig,
        w: &'w Inkling2HostWeights,
        global_kv: KvPrecision,
    ) -> Result<Inkling2RefEngine<'w>, Refusal> {
        cfg.validate()?;
        let tail = cfg.conv_taps - 1;
        let kvw = cfg.num_kv_heads * HEAD_DIM;
        let mut visits = Vec::new();
        for v in cfg.plan()? {
            let capacity = if v.local {
                cfg.sliding_window
            } else {
                cfg.kv_capacity
            };
            let q4 = if !v.local && global_kv == KvPrecision::Q4 {
                let rows = cfg.num_kv_heads * capacity;
                let empty = || {
                    Q4HostRows::new(
                        rows,
                        vec![0; rows * super::p5::Q4_KV_WORDS],
                        vec![0; rows * HEAD_DIM / super::p5::Q4_KV_GROUP],
                    )
                };
                Some((empty()?, empty()?))
            } else {
                None
            };
            visits.push(RefVisit {
                k: empty_cache(cfg.num_kv_heads, if q4.is_some() { 1 } else { capacity })?,
                v: empty_cache(cfg.num_kv_heads, if q4.is_some() { 1 } else { capacity })?,
                q4,
                capacity,
                window: if v.local { cfg.sliding_window } else { 0 },
                k_state: vec![0.0; tail * kvw],
                v_state: vec![0.0; tail * kvw],
                attn_state: vec![0.0; tail * cfg.hidden],
                ffn_state: vec![0.0; tail * cfg.hidden],
            });
        }
        Ok(Inkling2RefEngine {
            cfg: cfg.clone(),
            w,
            visits,
            pos: 0,
        })
    }

    /// Visit `v`'s K and V caches.
    #[must_use]
    pub fn cache(&self, v: usize) -> Option<(&Q8HostMatrix, &Q8HostMatrix)> {
        self.visits
            .get(v)
            .filter(|c| c.q4.is_none())
            .map(|c| (&c.k, &c.v))
    }

    /// Decode `token`: the capped logits, the greedy token and its logit.
    ///
    /// # Errors
    ///
    /// `Shape` for a full global cache; as the stage references.
    pub fn step(&mut self, token: u32) -> Result<(Vec<f32>, u32, f32), Refusal> {
        self.step_synced(token, None).map(|(out, _)| out)
    }

    /// [`Inkling2RefEngine::step`], adopting `adopt`'s caches (each visit's,
    /// after this step's append) once its own append is counted against
    /// them; the step's own K and V rows and the byte counts come back.
    ///
    /// # Errors
    ///
    /// As [`Inkling2RefEngine::step`]; `Shape` for a cache list of another
    /// length.
    pub fn step_synced(
        &mut self,
        token: u32,
        adopt: Option<&[(Q8HostMatrix, Q8HostMatrix)]>,
    ) -> Result<(Decoded, KvSync), Refusal> {
        let any: Option<Vec<HostCaches>> = adopt.map(|a| {
            a.iter()
                .map(|(k, v)| HostCaches::Q8(k.clone(), v.clone()))
                .collect()
        });
        self.step_adopting(token, any.as_deref())
    }

    /// [`Inkling2RefEngine::step_synced`] over caches of either precision
    /// (each visit's of its own: `q8_0` or q4), as
    /// [`super::engine::Inkling2CudaEngine::caches_any`] reads them; a q4
    /// visit's count is of words.
    ///
    /// # Errors
    ///
    /// As [`Inkling2RefEngine::step_synced`]; `Shape` for an adopted cache
    /// of another precision than the visit's.
    pub fn step_adopting(
        &mut self,
        token: u32,
        adopt: Option<&[HostCaches]>,
    ) -> Result<(Decoded, KvSync), Refusal> {
        if adopt.is_some_and(|a| a.len() != self.visits.len()) {
            return Err(bad("adopted caches: one pair a visit"));
        }
        let mut sync = KvSync::default();
        let cfg = self.cfg.clone();
        let w = self.w;
        let h = cfg.hidden;
        let norm = cfg.normalize_residual_values;
        let pos = self.pos;
        let embedded = reference4::embed_lookup(&w.embed.bits, cfg.vocab_size, h, token)?;
        let mut partial = reference::rmsnorm(&embedded, &w.embed_norm, h, cfg.norm_eps)?;
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut prelude: Option<(Vec<Vec<f32>>, Vec<f32>)> = None;
        let mut previous: Vec<Vec<f32>> = Vec::new();
        let plan = cfg.plan()?;
        for (i, visit) in plan.iter().enumerate() {
            // graph/model.rs forward_inner: the loop's first layer keeps the
            // prelude on pass 0, and on later passes restarts from it with
            // the previous pass's blocks (after the prelude's) as messages.
            if cfg.loops() && visit.layer == cfg.loop_start {
                if visit.pass == 0 {
                    prelude = Some((blocks.clone(), partial.clone()));
                } else {
                    let (pb, pp) = prelude.clone().ok_or_else(|| bad("pass before prelude"))?;
                    previous = blocks[pb.len() + 1..].to_vec();
                    previous.push(partial.clone());
                    blocks = pb;
                    partial = pp;
                }
            }
            let l = &w.layers[visit.layer];
            let messages: Option<Vec<Vec<f32>>> = if visit.pass > 0 {
                let (queries, _) = l.messages.as_ref().ok_or_else(|| bad("no messages"))?;
                let (last, rest) = previous.split_last().ok_or_else(|| bad("no previous"))?;
                Some(
                    (0..4)
                        .map(|m| mix(rest, last, &queries[m * h..(m + 1) * h], true))
                        .collect::<Result<_, _>>()?,
                )
            } else {
                None
            };
            // decoderLayer.forward: the inputs.
            let mut inputs = [partial.clone(), partial.clone(), partial.clone()];
            if let (false, Some(q)) = (blocks.is_empty(), &l.attn_query) {
                for (idx, input) in inputs.iter_mut().enumerate() {
                    *input = mix(&blocks, &partial, &q[idx * h..(idx + 1) * h], norm)?;
                }
            }
            for (idx, input) in inputs.iter_mut().enumerate() {
                if let (Some(m), Some((_, gates))) = (&messages, &l.messages) {
                    *input = message_gate(&gates[idx], input, &m[idx])?;
                }
                *input = reference::rmsnorm(input, &l.attn_norm[idx], h, cfg.norm_eps)?;
            }
            let [q_in, k_in, v_in] = &inputs;
            let vs = &mut self.visits[i];
            // selfAttention.forward.
            let (heads, kvh) = (cfg.num_q_heads, cfg.num_kv_heads);
            let q = proj(&l.wq, q_in)?;
            let k = proj(&l.wk, k_in)?;
            let v = proj(&l.wv, v_in)?;
            // graph/conv.rs: projected taps on a global layer, a fixed
            // convolution on a local one.
            let taps_k = l.k_taps.as_ref().map(|m| bf16(m, k_in)).transpose()?;
            let k = reference::short_conv(
                &k,
                &l.k_conv,
                taps_k.as_deref().map(|t| (t, kvh)),
                &mut vs.k_state,
                cfg.conv_taps,
            )?;
            let taps_v = l.v_taps.as_ref().map(|m| bf16(m, v_in)).transpose()?;
            let v = reference::short_conv(
                &v,
                &l.v_conv,
                taps_v.as_deref().map(|t| (t, kvh)),
                &mut vs.v_state,
                cfg.conv_taps,
            )?;
            let tau = if visit.local {
                1.0
            } else {
                reference4::log_scale(cfg.log_alpha, cfg.log_floor, pos)
            };
            let q = reference4::head_norm(
                &q,
                HeadNormRef {
                    rmsnorm: false,
                    eps: 0.0,
                    weight: Some((&l.q_scale, true)),
                    clip: cfg.qk_clip,
                    tau,
                    rope: None,
                },
            )?;
            let k = reference4::head_norm(
                &k,
                HeadNormRef {
                    rmsnorm: false,
                    eps: 0.0,
                    weight: None,
                    clip: cfg.qk_clip,
                    tau: 1.0,
                    rope: None,
                },
            )?;
            let v = reference4::head_norm(
                &v,
                HeadNormRef {
                    rmsnorm: true,
                    eps: cfg.norm_eps,
                    weight: None,
                    clip: 0.0,
                    tau: 1.0,
                    rope: None,
                },
            )?;
            // graph/attention.rs: r = wr_du x, clip_l2 with
            // rel_l2_clip_scale and tau, times rel_logits_proj.
            let range = if visit.local {
                cfg.sliding_window
            } else {
                cfg.rel_distances
            };
            let rel = reference4::rel_clip_table(
                &proj(&l.wr, q_in)?,
                &l.rel_scale,
                &l.rel_proj,
                (heads, cfg.rel_dim, range),
                cfg.rel_clip,
                tau,
            )?;
            let sink = bf16(&l.w_sink, q_in)?;
            let window = vs.window;
            if window == 0 && pos >= vs.capacity {
                return Err(bad("global cache full"));
            }
            let shape = AttentionShape {
                heads,
                kv_heads: kvh,
                seq_len: pos + 1,
                capacity: vs.capacity,
                distances: range,
                scale: (1.0 / (HEAD_DIM as f64).sqrt()) as f32,
            };
            let theirs = adopt.and_then(|a| a.get(i));
            let attended = if let Some((k4, v4)) = &mut vs.q4 {
                let (kc, vc) = reference5::kv_append_q4(k4, v4, &k, &v, kvh, vs.capacity, pos)?;
                sync.kv.push((k.clone(), v.clone()));
                match theirs {
                    Some(HostCaches::Q4(gk, gv)) => {
                        sync.flips
                            .push(q4_word_diff(&kc, gk).saturating_add(q4_word_diff(&vc, gv)));
                        *k4 = gk.clone();
                        *v4 = gv.clone();
                    }
                    Some(HostCaches::Q8(..)) => {
                        return Err(bad("an adopted q8_0 cache for a q4 visit"));
                    }
                    None => {
                        sync.flips.push(0);
                        *k4 = kc;
                        *v4 = vc;
                    }
                }
                reference5::rel_attn_decode_rows(
                    &q,
                    &k4.dequantize(),
                    &v4.dequantize(),
                    &rel,
                    &sink,
                    shape,
                    window,
                )?
            } else {
                let adopted = match theirs {
                    Some(HostCaches::Q8(gk, gv)) => Some((gk, gv)),
                    Some(HostCaches::Q4(..)) => {
                        return Err(bad("an adopted q4 cache for a q8_0 visit"));
                    }
                    None => None,
                };
                append_synced(
                    &mut vs.k,
                    &mut vs.v,
                    (&k, &v),
                    (kvh, vs.capacity, pos),
                    adopted,
                    &mut sync,
                )?;
                reference::rel_attn_decode_window(&q, &vs.k, &vs.v, &rel, &sink, shape, window)?
            };
            let gate = proj(&l.w_gate, q_in)?;
            let gated = reference4::swiglu(&gate, &attended, true)?;
            let o = proj(&l.wo, &gated)?;
            let o =
                reference::short_conv(&o, &l.attn_conv, None, &mut vs.attn_state, cfg.conv_taps)?;
            // residualStream.afterAttention.
            if visit.layer % cfg.attn_res_block_size == 0 {
                blocks.push(partial);
                partial = o;
            } else {
                partial = reference::residual_add(&partial, &o, 1.0)?;
            }
            let mut ffn_in = mix(&blocks, &partial, &l.ffn_query, norm)?;
            if let (Some(m), Some((_, gates))) = (&messages, &l.messages) {
                ffn_in = message_gate(&gates[3], &ffn_in, &m[3])?;
            }
            let x = reference::rmsnorm(&ffn_in, &l.ffn_norm, h, cfg.norm_eps)?;
            // routedExperts.forward.
            let logits = bf16(&l.router, &x)?;
            let (idx, wts) = reference::moe_router_topk(
                &logits,
                l.router_bias.as_deref(),
                cfg.top_k,
                cfg.route_scale,
            )?;
            let (f, lowbit) = (cfg.expert_ffn, l.lowbit.as_ref());
            let (g, u) = match lowbit {
                Some(b) => lowbit_gate_up(b, &idx, &x, (f, h))?,
                None => (
                    reference4::moe_nvfp4_gemv(&l.gate_bank, &idx, &x, false)?,
                    reference4::moe_nvfp4_gemv(&l.up_bank, &idx, &x, false)?,
                ),
            };
            let act = reference::situ_act(
                &g,
                &u,
                SituParams {
                    gate_cap: cfg.gate_cap,
                    up_cap: cfg.up_cap,
                    score: 1.0,
                },
            )?;
            let down = match lowbit {
                Some(b) => lowbit_down(b, &idx, &act, (f, h))?,
                None => reference4::moe_nvfp4_gemv(&l.down_bank, &idx, &act, true)?,
            };
            let ffn = reference4::moe_weighted_accum(&down, &wts, h)?;
            let ffn =
                reference::short_conv(&ffn, &l.ffn_conv, None, &mut vs.ffn_state, cfg.conv_taps)?;
            partial = reference::residual_add(&partial, &ffn, 1.0)?;
        }
        let mixed = mix(&blocks, &partial, &w.output_query, norm)?;
        let hidden = reference::rmsnorm(&mixed, &w.output_norm, h, cfg.norm_eps)?;
        let logits = proj(&w.lm_head, &hidden)?;
        self.pos += 1;
        Ok((
            reference4::logit_softcap_argmax(&logits, cfg.final_logit_softcapping),
            sync,
        ))
    }
}

/// An f16 decoded in `f64` from its definition (apart from the crate's
/// decoder).
fn f16_f64(bits: u16) -> f64 {
    let e = i32::from((bits >> 10) & 0x1f);
    let m = f64::from(bits & 0x3ff);
    let mag = match e {
        0 => m * 2.0_f64.powi(-24),
        0x1f => f64::NAN,
        e => (1.0 + m / 1024.0) * 2.0_f64.powi(e - 15),
    };
    if bits & 0x8000 == 0 { mag } else { -mag }
}

/// `y = W x` in `f64` from a GGUF `Q8_0` tensor's raw `block_q8_0` bytes
/// (`rows x k`), decoded here.
fn raw_q8_0_gemv(raw: &[u8], rows: usize, k: usize, x: &[f32]) -> Result<Vec<f32>, Refusal> {
    let row_bytes = k / 32 * 34;
    if raw.len() != rows * row_bytes || x.len() != k {
        return Err(bad("raw Q8_0 shapes"));
    }
    Ok(raw
        .chunks_exact(row_bytes)
        .map(|row| {
            let mut acc = 0.0_f64;
            for (b, block) in row.as_chunks::<34>().0.iter().enumerate() {
                let d = f16_f64(u16::from_le_bytes([block[0], block[1]]));
                for (j, &q) in block[2..].iter().enumerate() {
                    acc += d * f64::from(q.cast_signed()) * f64::from(x[b * 32 + j]);
                }
            }
            acc as f32
        })
        .collect())
}

struct RawMatrix {
    raw: Vec<u8>,
    rows: usize,
    k: usize,
}

struct RefDsparkLayer {
    attn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    m: [RawMatrix; 7],
    k: Q8HostMatrix,
    v: Q8HostMatrix,
    capacity: usize,
    window: usize,
}

/// The `dspark` drafter in `f64` stages, read from the GGUF's raw bytes.
pub struct DsparkRefEngine {
    cfg: super::engine::DsparkConfig,
    layers: Vec<RefDsparkLayer>,
    output_norm: Vec<f32>,
    pos: usize,
}

impl core::fmt::Debug for DsparkRefEngine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "DsparkRefEngine(pos {})", self.pos)
    }
}

impl DsparkRefEngine {
    /// Read the drafter's tensors' raw bytes from `file`.
    ///
    /// # Errors
    ///
    /// `Shape` for a tensor missing or of another type; as the reads.
    pub fn from_gguf<R: Read + Seek>(
        file: &mut GgufFile<R>,
        cfg: &super::engine::DsparkConfig,
    ) -> Result<DsparkRefEngine, Refusal> {
        let floats = |file: &mut GgufFile<R>, name: &str| -> Result<Vec<f32>, Refusal> {
            if file.tensor(name)?.ggml_type() != GgmlType::F32 {
                return Err(bad(format!("{name} is not F32")));
            }
            Ok(file
                .read_tensor_bytes(name)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect())
        };
        let matrix = |file: &mut GgufFile<R>, name: &str| -> Result<RawMatrix, Refusal> {
            let t = file.tensor(name)?;
            if t.ggml_type() != GgmlType::Q8_0 {
                return Err(bad(format!("{name} is not Q8_0")));
            }
            let (rows, k) = t.matrix();
            Ok(RawMatrix {
                raw: file.read_tensor_bytes(name)?,
                rows: usize::try_from(rows).map_err(|_| Refusal::Size)?,
                k: usize::try_from(k).map_err(|_| Refusal::Size)?,
            })
        };
        let mut layers = Vec::new();
        for l in 0..cfg.layers {
            let b = format!("blk.{l}.");
            let capacity = cfg.capacity(l);
            let local = cfg.local.get(l).copied().unwrap_or(false);
            layers.push(RefDsparkLayer {
                attn_norm: floats(file, &format!("{b}attn_norm.weight"))?,
                q_norm: floats(file, &format!("{b}attn_q_norm.weight"))?,
                k_norm: floats(file, &format!("{b}attn_k_norm.weight"))?,
                ffn_norm: floats(file, &format!("{b}ffn_norm.weight"))?,
                m: [
                    matrix(file, &format!("{b}attn_q.weight"))?,
                    matrix(file, &format!("{b}attn_k.weight"))?,
                    matrix(file, &format!("{b}attn_v.weight"))?,
                    matrix(file, &format!("{b}attn_output.weight"))?,
                    matrix(file, &format!("{b}ffn_gate.weight"))?,
                    matrix(file, &format!("{b}ffn_up.weight"))?,
                    matrix(file, &format!("{b}ffn_down.weight"))?,
                ],
                k: empty_cache(cfg.kv_heads, capacity)?,
                v: empty_cache(cfg.kv_heads, capacity)?,
                capacity,
                window: if local { cfg.window } else { 0 },
            });
        }
        Ok(DsparkRefEngine {
            cfg: cfg.clone(),
            output_norm: floats(file, "output_norm.weight")?,
            layers,
            pos: 0,
        })
    }

    /// Layer `l`'s K and V caches.
    #[must_use]
    pub fn cache(&self, l: usize) -> Option<(&Q8HostMatrix, &Q8HostMatrix)> {
        self.layers.get(l).map(|c| (&c.k, &c.v))
    }

    /// The next position's forward on `x`: every layer's output, then the
    /// normed hidden state.
    ///
    /// # Errors
    ///
    /// `Shape` for another width or a full cache; as the references.
    pub fn step(&mut self, x: &[f32]) -> Result<Vec<Vec<f32>>, Refusal> {
        self.step_synced(x, None).map(|(out, _)| out)
    }

    /// [`DsparkRefEngine::step`], adopting `adopt`'s caches (each layer's,
    /// after this step's append) once its own append is counted against
    /// them.
    ///
    /// # Errors
    ///
    /// As [`DsparkRefEngine::step`]; `Shape` for a cache list of another
    /// length.
    pub fn step_synced(
        &mut self,
        x: &[f32],
        adopt: Option<&[(Q8HostMatrix, Q8HostMatrix)]>,
    ) -> Result<(Vec<Vec<f32>>, KvSync), Refusal> {
        if adopt.is_some_and(|a| a.len() != self.layers.len()) {
            return Err(bad("adopted caches: one pair a layer"));
        }
        let mut sync = KvSync::default();
        let c = self.cfg.clone();
        let pos = self.pos;
        let mut outs = Vec::with_capacity(c.layers + 1);
        let mut x = x.to_vec();
        let g = |m: &RawMatrix, v: &[f32]| raw_q8_0_gemv(&m.raw, m.rows, m.k, v);
        for (li, layer) in self.layers.iter_mut().enumerate() {
            if layer.window == 0 && pos >= layer.capacity {
                return Err(bad("cache full"));
            }
            let h = reference::rmsnorm(&x, &layer.attn_norm, c.hidden, c.eps)?;
            let qk = |w: &[f32], v: &[f32]| {
                reference4::head_norm(
                    v,
                    HeadNormRef {
                        rmsnorm: true,
                        eps: c.eps,
                        weight: Some((w, false)),
                        clip: 0.0,
                        tau: 1.0,
                        rope: Some((c.rope_dim, pos, f64::from(c.rope_base))),
                    },
                )
            };
            let q = qk(&layer.q_norm, &g(&layer.m[0], &h)?)?;
            let k = qk(&layer.k_norm, &g(&layer.m[1], &h)?)?;
            let v = g(&layer.m[2], &h)?;
            append_synced(
                &mut layer.k,
                &mut layer.v,
                (&k, &v),
                (c.kv_heads, layer.capacity, pos),
                adopt.and_then(|a| a.get(li)).map(|(k, v)| (k, v)),
                &mut sync,
            )?;
            let shape = AttentionShape {
                heads: c.heads,
                kv_heads: c.kv_heads,
                seq_len: pos + 1,
                capacity: layer.capacity,
                distances: 1,
                scale: (1.0 / (HEAD_DIM as f64).sqrt()) as f32,
            };
            // No relative bias and no sink: a zero table and a sink of
            // -inf (the device's -1e30 weighs e^(-1e30 - m) = 0 in f64 too).
            let attended = reference::rel_attn_decode_window(
                &q,
                &layer.k,
                &layer.v,
                &vec![0.0; c.heads],
                &vec![f32::NEG_INFINITY; c.heads],
                shape,
                layer.window,
            )?;
            let o = g(&layer.m[3], &attended)?;
            let r = reference::residual_add(&x, &o, 1.0)?;
            let h2 = reference::rmsnorm(&r, &layer.ffn_norm, c.hidden, c.eps)?;
            let a = reference4::swiglu(&g(&layer.m[4], &h2)?, &g(&layer.m[5], &h2)?, false)?;
            let d = g(&layer.m[6], &a)?;
            x = reference::residual_add(&r, &d, 1.0)?;
            outs.push(x.clone());
        }
        outs.push(reference::rmsnorm(&x, &self.output_norm, c.hidden, c.eps)?);
        self.pos += 1;
        Ok((outs, sync))
    }
}
