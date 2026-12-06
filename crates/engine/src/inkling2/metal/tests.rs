//! The Metal engine on the device against the crate's `f64` references:
//! each kernel family, and whole forward passes of the live gate's model
//! (one row a pass, a batched block, a rewound draft, a prefill chunk) step
//! for step against [`Inkling2RefEngine`], with both global cache
//! precisions; one command buffer's result bit for bit repeatable.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::print_stderr,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::integer_division,
    clippy::doc_markdown,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    reason = "device tests over fixed synthetic shapes"
)]

use super::super::engine::{
    HostCaches, HostProj, Inkling2ArchConfig, Inkling2HostWeights, KvPrecision, LowBitLayerHost,
    Noise,
};
use super::super::engine_ref::Inkling2RefEngine;
use super::super::p5::{LowBitHostMatrix, LowBits, Q4HostRows};
use super::super::reference;
use super::super::{Q8HostMatrix, bf16_to_f32};
use super::engine::{Inkling2MetalEngine, MetalKernels, MetalOptions, go, put_f32, pw, read_f32};
use super::{MIN_CHUNK, SPLIT_BUDGET, msl, params as prm};
use crate::ffi::metal::{Arg, Device};

fn to_q8(p: &HostProj) -> HostProj {
    match p {
        HostProj::Q8(m) => HostProj::Q8(m.clone()),
        HostProj::Bf16(b) => {
            let f: Vec<f32> = b.bits.iter().map(|&x| bf16_to_f32(x)).collect();
            HostProj::Q8(Q8HostMatrix::quantize(b.rows, b.k, &f).unwrap())
        }
    }
}

/// The gate model's synthetic weights in the forms the Metal engine takes:
/// every projection and the head `q8_0`, the experts `bits` banks.
fn weights(cfg: &Inkling2ArchConfig, bits: LowBits) -> Inkling2HostWeights {
    let mut w = Inkling2HostWeights::synthetic(cfg, 7).unwrap();
    let mut n = Noise(99);
    let (h, f) = (cfg.hidden, cfg.expert_ffn);
    for l in &mut w.layers {
        for p in [
            &mut l.wq,
            &mut l.wk,
            &mut l.wv,
            &mut l.wo,
            &mut l.wr,
            &mut l.w_gate,
        ] {
            *p = to_q8(p);
        }
        let w13: Vec<LowBitHostMatrix> = (0..cfg.num_experts)
            .map(|_| {
                LowBitHostMatrix::quantize_rtn(bits, 2 * f, h, &n.dense(2 * f, h, 2.5)).unwrap()
            })
            .collect();
        let w2: Vec<LowBitHostMatrix> = (0..cfg.num_experts)
            .map(|_| LowBitHostMatrix::quantize_rtn(bits, h, f, &n.dense(h, f, 1.5)).unwrap())
            .collect();
        l.lowbit = Some(LowBitLayerHost::stack(&w13, &w2).unwrap());
        l.gate_bank.clear();
        l.up_bank.clear();
        l.down_bank.clear();
    }
    w.lm_head = to_q8(&w.lm_head);
    w
}

fn device() -> Device {
    Device::open().expect("a Metal device")
}

/// The largest absolute difference.
/// The largest absolute difference; a NaN or an infinity on either side is
/// infinitely far (`f32::max` alone would skip a NaN and pass it).
fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let d = (x - y).abs();
            if d.is_finite() { d } else { f32::INFINITY }
        })
        .fold(0.0_f32, f32::max)
}

fn capped(raw: &[f32], cap: f32) -> Vec<f32> {
    raw.iter()
        .map(|&x| (f64::from(cap) * (f64::from(x) / f64::from(cap)).tanh()) as f32)
        .collect()
}

/// The margin between the best and second-best capped logits.
fn margin(l: &[f32]) -> f32 {
    let mut v = l.to_vec();
    v.sort_by(|a, b| b.total_cmp(a));
    v[0] - v[1]
}

/// Logits within this of the reference's (soft-capped at 30, the f32
/// accumulations and the cache quantizations' rounding edges).
const LOGIT_TOL: f32 = 2e-2;

/// Logits within this of the reference's when it adopts the engine's caches
/// each step (only the step's own f32 rounding differs).
const ADOPTED_TOL: f32 = 2e-3;

#[test]
fn every_entry_has_a_pipeline_and_a_32_wide_simd_group() {
    assert_eq!(MetalKernels::names(), msl::ENTRIES);
    let dev = device();
    let k = MetalKernels::load(&dev).unwrap();
    assert_eq!(k.q8_gemv_r1.execution_width, 32);
    assert!(k.attn_split.max_threads >= 128);
    assert!(k.moe_w13.max_threads >= 256);
}

/// The Metal engine's caches after position `pos` in the reference's
/// shapes (rings of the window, global caches of the capacity), for
/// [`Inkling2RefEngine::step_adopting`].
fn adopted(m: &Inkling2MetalEngine, cfg: &Inkling2ArchConfig, pos: usize) -> Vec<HostCaches> {
    let kvh = cfg.num_kv_heads;
    (0..m.visits())
        .map(|v| {
            let (kb, vb, cap, q4) = m.cache_bytes(v);
            let local = cap != cfg.kv_capacity;
            let rcap = if local {
                cfg.sliding_window
            } else {
                cfg.kv_capacity
            };
            let lo = if local {
                (pos + 1).saturating_sub(rcap)
            } else {
                0
            };
            let words = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
            let half = |b: &[u8], at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
            if q4 {
                let mk = |b: &[u8]| {
                    let (mut q, mut sb) =
                        (vec![0_u32; kvh * rcap * 16], vec![0_u32; kvh * rcap * 2]);
                    for h in 0..kvh {
                        for p in lo..=pos {
                            let (src, dst) = (h * cap + p % cap, h * rcap + p % rcap);
                            for j in 0..16 {
                                q[dst * 16 + j] = words(b, (src * 16 + j) * 4);
                            }
                            for j in 0..2 {
                                sb[dst * 2 + j] = words(b, kvh * cap * 64 + (src * 2 + j) * 4);
                            }
                        }
                    }
                    Q4HostRows::new(kvh * rcap, q, sb).unwrap()
                };
                HostCaches::Q4(mk(&kb), mk(&vb))
            } else {
                let mk = |b: &[u8]| {
                    let rows = kvh * rcap;
                    let (mut q, mut sc, mut bi) = (
                        vec![0_u8; rows * 128],
                        vec![0_u16; rows * 2],
                        vec![0_u16; rows * 2],
                    );
                    let total = kvh * cap;
                    for h in 0..kvh {
                        for p in lo..=pos {
                            let (src, dst) = (h * cap + p % cap, h * rcap + p % rcap);
                            q[dst * 128..dst * 128 + 128]
                                .copy_from_slice(&b[src * 128..src * 128 + 128]);
                            for j in 0..2 {
                                sc[dst * 2 + j] = half(b, total * 128 + (src * 2 + j) * 2);
                                bi[dst * 2 + j] =
                                    half(b, total * 128 + total * 4 + (src * 2 + j) * 2);
                            }
                        }
                    }
                    Q8HostMatrix::new(rows, 128, q, sc, bi).unwrap()
                };
                HostCaches::Q8(mk(&kb), mk(&vb))
            }
        })
        .collect()
}

fn decode_parity(global_q4: bool, bits: LowBits) {
    let cfg = Inkling2ArchConfig::gate_model();
    let w = weights(&cfg, bits);
    let kv = if global_q4 {
        KvPrecision::Q4
    } else {
        KvPrecision::Q8
    };
    let mut r = Inkling2RefEngine::with_global_kv(&cfg, &w, kv).unwrap();
    let opts = MetalOptions {
        max_rows: 16,
        global_q4,
        ..MetalOptions::default()
    };
    let mut m = Inkling2MetalEngine::new(device(), &cfg, &w, opts).unwrap();
    let tokens: Vec<u32> = (0..24).map(|i| (i * 37 + 5) % 1000).collect();
    let mut worst_all = 0.0_f32;
    let mut flips = 0;
    for (i, &t) in tokens.iter().enumerate() {
        let s = m.forward(&[t], false).unwrap();
        let caches = adopted(&m, &cfg, i);
        let ((rl, rt, _), sync) = r.step_adopting(t, Some(&caches)).unwrap();
        flips += sync.flips.iter().sum::<usize>();
        let ml = capped(&m.logits(0).unwrap(), cfg.final_logit_softcapping);
        let d = worst(&rl, &ml);
        worst_all = worst_all.max(d);
        assert!(d < ADOPTED_TOL, "step {i}: logits differ by {d}");
        if margin(&rl) > 2.0 * ADOPTED_TOL {
            assert_eq!(s.tokens[0], rt, "step {i}");
        }
    }
    // Each visit appends 2 kv heads x 2 rows a step; a flip is a level on a
    // rounding edge, a handful at most.
    let appended = tokens.len() * m.visits() * 2 * cfg.num_kv_heads * 128;
    assert!(
        flips * 1000 < appended,
        "{flips} of {appended} cache elements differ"
    );
    eprintln!(
        "decode parity (q4 {global_q4}, {bits:?}): worst {worst_all:e}, {flips} flipped of {appended}"
    );
}

#[test]
fn decode_steps_match_the_reference_q4_global() {
    decode_parity(true, LowBits::Q3);
}

#[test]
fn decode_steps_match_the_reference_q8_global_q2_experts() {
    decode_parity(false, LowBits::Q2);
}

#[test]
fn batched_rows_match_decode_steps_and_rewind_undoes_rows() {
    let cfg = Inkling2ArchConfig::gate_model();
    let w = weights(&cfg, LowBits::Q3);
    let opts = MetalOptions {
        max_rows: 16,
        global_q4: true,
        ..MetalOptions::default()
    };
    let mut r = Inkling2RefEngine::with_global_kv(&cfg, &w, KvPrecision::Q4).unwrap();
    let mut m = Inkling2MetalEngine::new(device(), &cfg, &w, opts).unwrap();
    // A prompt of 9 tokens as one pass, then a block of 5 of which 2 are
    // kept, then a block of 6 kept whole: every kept row against the
    // reference's steps.
    let prompt: Vec<u32> = (0..9).map(|i| (i * 53 + 11) % 1000).collect();
    let s = m.forward(&prompt, true).unwrap();
    for (i, &t) in prompt.iter().enumerate() {
        let (rl, rt, _) = r.step(t).unwrap();
        let ml = capped(&m.logits(i).unwrap(), cfg.final_logit_softcapping);
        let d = worst(&rl, &ml);
        assert!(d < LOGIT_TOL, "prompt row {i}: {d}");
        if margin(&rl) > 2.0 * LOGIT_TOL {
            assert_eq!(s.tokens[i], rt, "prompt row {i}");
        }
    }
    let block: Vec<u32> = vec![17, 400, 3, 900, 64];
    m.forward(&block, true).unwrap();
    m.rewind(2).unwrap();
    for &t in &block[..2] {
        r.step(t).unwrap();
    }
    assert_eq!(m.pos(), 11);
    let next: Vec<u32> = vec![71, 72, 73, 74, 75, 76];
    m.forward(&next, true).unwrap();
    for (i, &t) in next.iter().enumerate() {
        let (rl, _, _) = r.step(t).unwrap();
        let ml = capped(&m.logits(i).unwrap(), cfg.final_logit_softcapping);
        let d = worst(&rl, &ml);
        // A q4 level on a rounding edge can flip either side (the next
        // test holds these rows to the Metal decode steps bit for bit).
        assert!(d < 10.0 * LOGIT_TOL, "after rewind, row {i}: {d}");
    }
    // A last-row-only chunk past the sliding window ring's first wrap.
    let chunk: Vec<u32> = (0..12).map(|i| (i * 7 + 2) % 1000).collect();
    let s = m.forward(&chunk, false).unwrap();
    let mut last = None;
    for &t in &chunk {
        last = Some(r.step(t).unwrap());
    }
    let (rl, rt, _) = last.unwrap();
    let ml = capped(&m.logits(0).unwrap(), cfg.final_logit_softcapping);
    assert!(worst(&rl, &ml) < LOGIT_TOL);
    if margin(&rl) > 2.0 * LOGIT_TOL {
        assert_eq!(s.tokens[0], rt);
    }
}

#[test]
fn one_command_buffer_is_bit_for_bit_repeatable_and_a_checkpoint_resumes() {
    let cfg = Inkling2ArchConfig::gate_model();
    let w = weights(&cfg, LowBits::Q3);
    let mut m = Inkling2MetalEngine::new(device(), &cfg, &w, MetalOptions::default()).unwrap();
    let tokens: Vec<u32> = (0..20).map(|i| (i * 31 + 1) % 1000).collect();
    let mut runs = Vec::new();
    let mut cp = None;
    for _ in 0..2 {
        m.reset().unwrap();
        let mut logits = Vec::new();
        for (i, &t) in tokens.iter().enumerate() {
            m.forward(&[t], false).unwrap();
            logits.push(m.logits(0).unwrap());
            if i == 9 && cp.is_none() {
                cp = Some(m.checkpoint().unwrap());
            }
        }
        runs.push(logits);
    }
    assert_eq!(runs[0], runs[1], "two runs of one command stream differ");
    let cp = cp.unwrap();
    m.restore(&cp).unwrap();
    assert_eq!(m.pos(), 10);
    for (i, &t) in tokens[10..].iter().enumerate() {
        m.forward(&[t], false).unwrap();
        assert_eq!(m.logits(0).unwrap(), runs[0][10 + i], "resumed step {i}");
    }
}

/// The kv_post kernel's cache bytes equal the host quantizers' exactly for
/// rows it is given (no convolution: one tap of weight 0, so each row's
/// value is x / sqrt(2) before its norm).
#[test]
fn the_cache_append_quantizes_as_the_host_does() {
    let dev = device();
    let k = MetalKernels::load(&dev).unwrap();
    let mut n = Noise(5);
    let (kvh, rows, cap) = (2, 3, 8);
    let ch = kvh * 128;
    for q4 in [false, true] {
        let proj = n.vec(rows * 2 * ch, 3.0);
        let proj_b = put_f32(&dev, &proj).unwrap();
        let zeros = put_f32(&dev, &vec![0.0; ch * 4]).unwrap();
        let ext_k = dev.buffer(4 * ch * (rows + 4)).unwrap();
        let ext_v = dev.buffer(4 * ch * (rows + 4)).unwrap();
        let bytes = kvh * cap * if q4 { 72 } else { 136 };
        let kc = dev.buffer(bytes).unwrap();
        let vc = dev.buffer(bytes).unwrap();
        let w = prm::kv_post(
            kvh,
            rows,
            2 * ch,
            (0, ch),
            1,
            (0, 0),
            false,
            1,
            cap,
            2,
            q4,
            0.0,
            1e-6,
            rows,
        );
        let mut b = dev.batch().unwrap();
        go(
            &mut b,
            &k.kv_post,
            [kvh as u32, 2, 1],
            128,
            &[
                Arg::Buffer(&proj_b),
                Arg::Buffer(&zeros),
                Arg::Buffer(&zeros),
                Arg::Buffer(&zeros),
                Arg::Buffer(&zeros),
                Arg::Buffer(&zeros),
                Arg::Buffer(&ext_k),
                Arg::Buffer(&ext_v),
                Arg::Buffer(&kc),
                Arg::Buffer(&vc),
                pw(&w),
            ],
        )
        .unwrap();
        b.finish().unwrap();
        let mut got = vec![0_u8; bytes];
        kc.download(&mut got).unwrap();
        for row in 0..rows {
            for h in 0..kvh {
                let x: Vec<f32> = (0..128)
                    .map(|i| proj[row * 2 * ch + h * 128 + i] / 2.0_f32.sqrt())
                    .collect();
                let slot = h * cap + (2 + row) % cap;
                let total = kvh * cap;
                if q4 {
                    let want = Q4HostRows::quantize(1, &x).unwrap();
                    for (j, &word) in want.words().iter().enumerate() {
                        let o = (slot * 16 + j) * 4;
                        assert_eq!(u32::from_le_bytes(got[o..o + 4].try_into().unwrap()), word);
                    }
                    for (j, &word) in want.scale_words().iter().enumerate() {
                        let o = total * 64 + (slot * 2 + j) * 4;
                        assert_eq!(u32::from_le_bytes(got[o..o + 4].try_into().unwrap()), word);
                    }
                } else {
                    let want = Q8HostMatrix::quantize(1, 128, &x).unwrap();
                    assert_eq!(&got[slot * 128..slot * 128 + 128], want.q());
                    for j in 0..2 {
                        let o = total * 128 + (slot * 2 + j) * 2;
                        assert_eq!(u16::from_le_bytes([got[o], got[o + 1]]), want.scales()[j]);
                        let o = total * 128 + total * 4 + (slot * 2 + j) * 2;
                        assert_eq!(u16::from_le_bytes([got[o], got[o + 1]]), want.biases()[j]);
                    }
                }
            }
        }
    }
}

/// The q8_0 and BF16 matrix-vector kernels against the `f64` references,
/// one row of x and eight.
#[test]
fn the_gemv_kernels_match_their_references() {
    let dev = device();
    let k = MetalKernels::load(&dev).unwrap();
    let mut n = Noise(3);
    let (rows, kk) = (40, 256);
    let wf = n.dense(rows, kk, 2.0);
    let q8 = Q8HostMatrix::quantize(rows, kk, &wf).unwrap();
    let bf = n.bf16(rows, kk, 2.0);
    for nb in [1_usize, 3, 8, 11] {
        let x = n.vec(nb * kk, 1.0);
        let xb = put_f32(&dev, &x).unwrap();
        let y8 = dev.buffer(4 * nb * rows).unwrap();
        let yb = dev.buffer(4 * nb * rows).unwrap();
        let qd = super::engine::Q8Dev::stack(&dev, &[&q8]).unwrap();
        let bfb = super::engine::put_u16(&dev, &bf.bits).unwrap();
        let p = prm::gemv(rows, kk, nb, kk, rows, (rows, rows), 0, 0, 0);
        let mut b = dev.batch().unwrap();
        let (r8, rb) = if nb == 1 {
            (&k.q8_gemv_r1, &k.bf16_gemv_r1)
        } else {
            (&k.q8_gemv_r8, &k.bf16_gemv_r8)
        };
        let xa = Arg::Buffer(&xb);
        let (q8_grid, q8_block) = if nb == 1 {
            ([rows.div_ceil(32) as u32, 1, 1], 256)
        } else {
            ([rows.div_ceil(64) as u32, 1, 1], 256)
        };
        let bf16_grid = [rows.div_ceil(8) as u32, 1, 1];
        go(
            &mut b,
            r8,
            q8_grid,
            q8_block,
            &[
                Arg::BufferOffset(&qd.buf, 0),
                qd.s_arg(),
                qd.b_arg(),
                xa,
                xa,
                xa,
                Arg::Buffer(&y8),
                pw(&p),
            ],
        )
        .unwrap();
        go(
            &mut b,
            rb,
            bf16_grid,
            256,
            &[Arg::Buffer(&bfb), xa, xa, xa, Arg::Buffer(&yb), pw(&p)],
        )
        .unwrap();
        b.finish().unwrap();
        for j in 0..nb {
            let xr = &x[j * kk..(j + 1) * kk];
            let want8 = reference::q8_0_gemv(&q8, xr).unwrap();
            let wantb = reference::bf16_gemv(&bf.bits, rows, kk, xr).unwrap();
            let got8 = read_f32(&y8, j * rows, rows).unwrap();
            let gotb = read_f32(&yb, j * rows, rows).unwrap();
            assert!(worst(&want8, &got8) < 1e-4, "q8 nb {nb}");
            assert!(worst(&wantb, &gotb) < 1e-4, "bf16 nb {nb}");
        }
    }
}

/// One layer, stage by stage, against the reference functions (a local and
/// a global layer), so a whole-step difference names its stage.
#[test]
fn one_layer_stages_match_the_references() {
    use super::super::reference4::{self, HeadNormRef};
    for local in [true, false] {
        let mut cfg = Inkling2ArchConfig::gate_model();
        cfg.num_layers = 1;
        cfg.loop_count = 1;
        cfg.sliding_window_pattern = vec![local];
        cfg.attn_res_block_size = 1;
        let w = weights(&cfg, LowBits::Q3);
        let opts = MetalOptions {
            max_rows: 4,
            global_q4: false,
            ..MetalOptions::default()
        };
        let mut m = Inkling2MetalEngine::new(device(), &cfg, &w, opts).unwrap();
        let mut r = Inkling2RefEngine::with_global_kv(&cfg, &w, KvPrecision::Q8).unwrap();
        let tok = 77_u32;
        m.forward(&[tok], false).unwrap();
        let (rl, _, _) = r.step(tok).unwrap();
        let h = cfg.hidden;
        let l = &w.layers[0];
        let emb = reference4::embed_lookup(&w.embed.bits, cfg.vocab_size, h, tok).unwrap();
        let p0 = reference::rmsnorm(&emb, &w.embed_norm, h, cfg.norm_eps).unwrap();
        eprintln!(
            "[local {local}] slot0 {:e}",
            worst(&p0, &m.slot_row(0, 0).unwrap())
        );
        let x = reference::rmsnorm(&p0, &l.attn_norm[0], h, cfg.norm_eps).unwrap();
        let qkv = read_f32(m.scratch("qkv"), 0, h).unwrap();
        eprintln!("  input {:e}", worst(&x, &qkv));
        let q8 = |p: &HostProj| match p {
            HostProj::Q8(m) => m.clone(),
            HostProj::Bf16(_) => panic!(),
        };
        let (pr, br) = m.proj_widths();
        let proj = read_f32(m.scratch("proj"), 0, pr).unwrap();
        let heads = cfg.num_q_heads;
        let qw = heads * 128;
        let hr = heads * cfg.rel_dim;
        let kvw = cfg.num_kv_heads * 128;
        let q = reference::q8_0_gemv(&q8(&l.wq), &x).unwrap();
        let rr = reference::q8_0_gemv(&q8(&l.wr), &x).unwrap();
        let g = reference::q8_0_gemv(&q8(&l.w_gate), &x).unwrap();
        let k = reference::q8_0_gemv(&q8(&l.wk), &x).unwrap();
        let v = reference::q8_0_gemv(&q8(&l.wv), &x).unwrap();
        eprintln!(
            "  q {:e} r {:e} gate {:e} k {:e} v {:e}",
            worst(&q, &proj[..qw]),
            worst(&rr, &proj[qw..qw + hr]),
            worst(&g, &proj[qw + hr..2 * qw + hr]),
            worst(&k, &proj[2 * qw + hr..2 * qw + hr + kvw]),
            worst(&v, &proj[2 * qw + hr + kvw..pr])
        );
        let bfo = read_f32(m.scratch("bfo"), 0, br).unwrap();
        let sink = reference::bf16_gemv(&l.w_sink.bits, heads, h, &x).unwrap();
        eprintln!("  sink {:e}", worst(&sink, &bfo[..heads]));
        let tau = if local {
            1.0
        } else {
            reference4::log_scale(cfg.log_alpha, cfg.log_floor, 0)
        };
        let qn = reference4::head_norm(
            &q,
            HeadNormRef {
                rmsnorm: false,
                eps: 0.0,
                weight: Some((&l.q_scale, true)),
                clip: cfg.qk_clip,
                tau,
                rope: None,
            },
        )
        .unwrap();
        eprintln!(
            "  qn {:e}",
            worst(&qn, &read_f32(m.scratch("qn"), 0, qw).unwrap())
        );
        let range = cfg.rel_range(local);
        let rel = reference4::rel_clip_table(
            &rr,
            &l.rel_scale,
            &l.rel_proj,
            (heads, cfg.rel_dim, range),
            cfg.rel_clip,
            tau,
        )
        .unwrap();
        eprintln!(
            "  rel {:e}",
            worst(&rel, &read_f32(m.scratch("rel"), 0, heads * range).unwrap())
        );
        let o = read_f32(m.scratch("o"), 0, h).unwrap();
        let gated = read_f32(m.scratch("gated"), 0, qw).unwrap();
        let ro = reference::q8_0_gemv(&q8(&l.wo), &gated).unwrap();
        eprintln!("  wo(gated) {:e}", worst(&ro, &o));
        let xf = read_f32(m.scratch("xffn"), 0, h).unwrap();
        let logits = reference::bf16_gemv(&l.router.bits, cfg.num_experts, h, &xf).unwrap();
        eprintln!(
            "  router {:e}",
            worst(
                &logits,
                &read_f32(m.scratch("rlog"), 0, cfg.num_experts).unwrap()
            )
        );
        let ml = capped(&m.logits(0).unwrap(), cfg.final_logit_softcapping);
        eprintln!("  logits {:e}", worst(&rl, &ml));
        assert!(worst(&rl, &ml) < 1e-3);
        assert!(worst(&qn, &read_f32(m.scratch("qn"), 0, qw).unwrap()) < 1e-4);
    }
}

#[test]
fn every_plan_shape_matches_the_reference() {
    let full = Inkling2ArchConfig::gate_model();
    let mut shapes = Vec::new();
    for (layers, loops, block) in [(2, 1, 2), (2, 1, 1), (3, 1, 2), (6, 1, 2), (6, 2, 2)] {
        let mut c = full.clone();
        c.num_layers = layers;
        c.loop_count = loops;
        c.sliding_window_pattern = full.sliding_window_pattern[..layers].to_vec();
        c.attn_res_block_size = block;
        shapes.push(c);
    }
    for cfg in shapes {
        let w = weights(&cfg, LowBits::Q3);
        let opts = MetalOptions {
            max_rows: 4,
            global_q4: false,
            ..MetalOptions::default()
        };
        let mut m = Inkling2MetalEngine::new(device(), &cfg, &w, opts).unwrap();
        let mut r = Inkling2RefEngine::with_global_kv(&cfg, &w, KvPrecision::Q8).unwrap();
        let mut ds = Vec::new();
        // The reference adopts the engine's caches each step, so a level on
        // a quantization rounding edge (another f32 summation order rounds
        // a K or V row across it) is not taken for a plan shape's error.
        for (i, t) in [77_u32, 5, 300].into_iter().enumerate() {
            m.forward(&[t], false).unwrap();
            let caches = adopted(&m, &cfg, i);
            let ((rl, _, _), _) = r.step_adopting(t, Some(&caches)).unwrap();
            ds.push(worst(
                &rl,
                &capped(&m.logits(0).unwrap(), cfg.final_logit_softcapping),
            ));
        }
        eprintln!(
            "layers {} loops {} block {}: {ds:?}",
            cfg.num_layers, cfg.loop_count, cfg.attn_res_block_size
        );
        assert!(ds.iter().all(|&d| d < 1e-3), "{ds:?}");
    }
}

#[test]
fn rewound_batches_equal_metal_decode_steps() {
    let cfg = Inkling2ArchConfig::gate_model();
    let w = weights(&cfg, LowBits::Q3);
    let opts = MetalOptions {
        max_rows: 16,
        global_q4: true,
        ..MetalOptions::default()
    };
    let mut a = Inkling2MetalEngine::new(device(), &cfg, &w, opts).unwrap();
    let mut d = Inkling2MetalEngine::new(device(), &cfg, &w, opts).unwrap();
    let prompt: Vec<u32> = (0..9).map(|i| (i * 53 + 11) % 1000).collect();
    a.forward(&prompt, true).unwrap();
    let block: Vec<u32> = vec![17, 400, 3, 900, 64];
    a.forward(&block, true).unwrap();
    a.rewind(2).unwrap();
    let next: Vec<u32> = vec![71, 72, 73, 74, 75, 76];
    a.forward(&next, true).unwrap();
    let mut kept = prompt.clone();
    kept.extend_from_slice(&block[..2]);
    for &t in &kept {
        d.forward(&[t], false).unwrap();
    }
    for (i, &t) in next.iter().enumerate() {
        d.forward(&[t], false).unwrap();
        assert_eq!(a.logits(i).unwrap(), d.logits(0).unwrap(), "row {i}");
    }
}

/// A prefill chunk longer than a verified block takes the tiled matrix
/// products; its last row against the reference's steps and the Metal
/// decode steps (not bit for bit: another summation order).
#[test]
fn a_tiled_prefill_chunk_matches_the_steps() {
    // A chunk of more than MAX_LOGIT_ROWS rows takes the tiled products,
    // whose f32 sums differ from the GEMVs' (~5e-6) and so put a few more
    // cache elements on the other side of a q8 or q4 rounding edge; over 40
    // positions of 8 visits such flips grow (the proven decode steps differ
    // from the reference by up to ~10 there). So the reference steps
    // through the chunk's positions adopting the engine's caches, as in
    // `decode_parity`, and every chunk's last row is held to it.
    let full = Inkling2ArchConfig::gate_model();
    let mut shapes = Vec::new();
    for (layers, loops) in [(3, 1), (6, 2)] {
        let mut c = full.clone();
        c.num_layers = layers;
        c.loop_count = loops;
        c.sliding_window_pattern = full.sliding_window_pattern[..layers].to_vec();
        c.kv_capacity = 128;
        shapes.push(c);
    }
    for (cfg, global_q4, mu) in [
        (&shapes[0], false, false),
        (&shapes[1], false, false),
        (&shapes[1], true, false),
        (&shapes[0], false, true),
        (&shapes[1], true, true),
    ] {
        let w = weights(cfg, LowBits::Q3);
        let opts = MetalOptions {
            max_rows: 64,
            global_q4,
            matrix_units: mu,
        };
        let kv = if global_q4 {
            KvPrecision::Q4
        } else {
            KvPrecision::Q8
        };
        let mut a = Inkling2MetalEngine::new(device(), cfg, &w, opts).unwrap();
        assert_eq!(
            a.matrix_units(),
            mu,
            "the M6 compiles the matrix-unit kernels"
        );
        let mut r = Inkling2RefEngine::with_global_kv(cfg, &w, kv).unwrap();
        // 40 rows (a partial pair tile), then 64 (the capacity), then a step.
        let prompt: Vec<u32> = (0..105).map(|i| (i * 29 + 3) % 1000).collect();
        let (mut ds, mut flips, mut pos) = (Vec::new(), 0, 0);
        for chunk in [&prompt[..40], &prompt[40..104], &prompt[104..]] {
            let s = a.forward(chunk, false).unwrap();
            let mut last = None;
            for &t in chunk {
                let caches = adopted(&a, cfg, pos);
                let (d, sync) = r.step_adopting(t, Some(&caches)).unwrap();
                flips += sync.flips.iter().sum::<usize>();
                last = Some(d);
                pos += 1;
            }
            let (rl, rt, _) = last.unwrap();
            ds.push(worst(
                &rl,
                &capped(&a.logits(0).unwrap(), cfg.final_logit_softcapping),
            ));
            if margin(&rl) > 2.0 * ADOPTED_TOL {
                assert_eq!(s.tokens[0], rt);
            }
        }
        let appended = prompt.len() * a.visits() * 2 * cfg.num_kv_heads * 128;
        eprintln!(
            "tiled chunk, {} visits, q4 {global_q4}, matrix units {mu}: {ds:?}, {flips} flipped of {appended}",
            a.visits()
        );
        // The matrix units' half tiles (11-bit products, f32 sums) move
        // logits by ~1e-2 and put a few percent of the cache elements on
        // the other side of a rounding edge; the f32 tiles only the sums'
        // order.
        let (tol, per) = if mu { (0.1, 10) } else { (ADOPTED_TOL, 1000) };
        assert!(ds.iter().all(|&d| d < tol), "{ds:?}");
        assert!(
            flips * per < appended,
            "{flips} of {appended} cache elements differ"
        );
    }
}

#[test]
fn the_tiled_kernels_match_the_references() {
    let dev = device();
    let k = MetalKernels::load(&dev).unwrap();
    let mut n = Noise(13);
    for (rows, kk, nb) in [
        (64_usize, 128_usize, 32_usize),
        (40, 256, 40),
        (130, 64, 70),
    ] {
        let wf = n.dense(rows, kk, 2.0);
        let q8 = Q8HostMatrix::quantize(rows, kk, &wf).unwrap();
        let bf = n.bf16(rows, kk, 2.0);
        let x = n.vec(nb * kk, 1.0);
        let xb = put_f32(&dev, &x).unwrap();
        let y8 = dev.buffer(4 * nb * rows).unwrap();
        let yb = dev.buffer(4 * nb * rows).unwrap();
        let y8m = dev.buffer(4 * nb * rows).unwrap();
        let ybm = dev.buffer(4 * nb * rows).unwrap();
        let mk = super::engine::MppKernels::load(&dev).unwrap();
        let qd = super::engine::Q8Dev::stack(&dev, &[&q8]).unwrap();
        let bfb = super::engine::put_u16(&dev, &bf.bits).unwrap();
        let p = prm::gemv(rows, kk, nb, kk, rows, (rows, rows), 0, 0, 0);
        let xa = Arg::Buffer(&xb);
        let mut b = dev.batch().unwrap();
        let grid = [rows.div_ceil(64) as u32, nb.div_ceil(32) as u32, 1];
        go(
            &mut b,
            &k.q8_gemm,
            grid,
            128,
            &[
                Arg::BufferOffset(&qd.buf, 0),
                qd.s_arg(),
                qd.b_arg(),
                xa,
                xa,
                xa,
                Arg::Buffer(&y8),
                pw(&p),
            ],
        )
        .unwrap();
        go(
            &mut b,
            &k.bf16_gemm,
            grid,
            128,
            &[Arg::Buffer(&bfb), xa, xa, xa, Arg::Buffer(&yb), pw(&p)],
        )
        .unwrap();
        let ybm8 = dev.buffer(4 * nb * rows).unwrap();
        let grid_q8_mpp = [rows.div_ceil(128) as u32, nb.div_ceil(64) as u32, 1];
        let grid_bf16_mpp = [rows.div_ceil(64) as u32, nb.div_ceil(32) as u32, 1];
        let grid_bf16_mpp_8sg = [rows.div_ceil(128) as u32, nb.div_ceil(64) as u32, 1];
        go(
            &mut b,
            &mk.q8_mpp,
            grid_q8_mpp,
            256,
            &[
                Arg::BufferOffset(&qd.buf, 0),
                qd.s_arg(),
                qd.b_arg(),
                xa,
                xa,
                xa,
                Arg::Buffer(&y8m),
                pw(&p),
            ],
        )
        .unwrap();
        go(
            &mut b,
            &mk.bf16_mpp,
            grid_bf16_mpp,
            128,
            &[Arg::Buffer(&bfb), xa, xa, xa, Arg::Buffer(&ybm), pw(&p)],
        )
        .unwrap();
        go(
            &mut b,
            &mk.bf16_mpp_8sg,
            grid_bf16_mpp_8sg,
            256,
            &[Arg::Buffer(&bfb), xa, xa, xa, Arg::Buffer(&ybm8), pw(&p)],
        )
        .unwrap();
        b.finish().unwrap();
        // The matrix units' half tiles against the f32 tiles, relative to
        // the largest value.
        let rel = |a: &crate::ffi::metal::Buffer, b: &crate::ffi::metal::Buffer| {
            let (x, y) = (
                read_f32(a, 0, nb * rows).unwrap(),
                read_f32(b, 0, nb * rows).unwrap(),
            );
            worst(&x, &y) / x.iter().fold(0.0_f32, |m, v| m.max(v.abs()))
        };
        let (m8, mb, mb8) = (rel(&y8, &y8m), rel(&yb, &ybm), rel(&yb, &ybm8));
        eprintln!(
            "matrix units {rows}x{kk} nb {nb}: q8 {m8:e} bf16 {mb:e} bf16_8sg {mb8:e} of the largest"
        );
        assert!(m8 < 2e-3 && mb < 2e-3 && mb8 < 2e-3);
        let (mut w8, mut wb) = (0.0_f32, 0.0_f32);
        for j in 0..nb {
            let xr = &x[j * kk..(j + 1) * kk];
            w8 = w8.max(worst(
                &reference::q8_0_gemv(&q8, xr).unwrap(),
                &read_f32(&y8, j * rows, rows).unwrap(),
            ));
            wb = wb.max(worst(
                &reference::bf16_gemv(&bf.bits, rows, kk, xr).unwrap(),
                &read_f32(&yb, j * rows, rows).unwrap(),
            ));
        }
        eprintln!("tiled {rows}x{kk} nb {nb}: q8 {w8:e} bf16 {wb:e}");
        assert!(w8 < 1e-3 && wb < 1e-3);
    }
}

#[test]
fn the_grouped_expert_products_agree_tiled_and_not() {
    use super::engine::BankDev;
    let dev = device();
    let k = MetalKernels::load(&dev).unwrap();
    let mut n = Noise(21);
    for (experts, f, h, top_k, rows, skew) in [
        (4_usize, 128_usize, 256_usize, 2_usize, 40_usize, false),
        (16, 256, 512, 4, 40, false),
        (16, 256, 512, 4, 100, true),
        (16, 256, 512, 4, 64, true),
    ] {
        let w13: Vec<LowBitHostMatrix> = (0..experts)
            .map(|_| {
                LowBitHostMatrix::quantize_rtn(LowBits::Q3, 2 * f, h, &n.dense(2 * f, h, 2.5))
                    .unwrap()
            })
            .collect();
        let w2: Vec<LowBitHostMatrix> = (0..experts)
            .map(|_| {
                LowBitHostMatrix::quantize_rtn(LowBits::Q3, h, f, &n.dense(h, f, 1.5)).unwrap()
            })
            .collect();
        let st = LowBitLayerHost::stack(&w13, &w2).unwrap();
        let b13 = BankDev::planes(&dev, LowBits::Q3, &st.w13_qw, &st.w13_sb).unwrap();
        let b2 = BankDev::planes(&dev, LowBits::Q3, &st.w2_qw, &st.w2_sb).unwrap();
        let pairs = rows * top_k;
        // Each row's experts distinct (as the router's); skewed, every row has
        // expert 3, so its segment takes all rows (several pair tiles).
        let idx: Vec<u32> = (0..pairs)
            .map(|i| {
                let (b, j) = (i / top_k, i % top_k);
                let first = if skew { 3 } else { b * 7 % experts };
                ((first + j * (1 + b % 3)) % experts) as u32
            })
            .collect();
        let x = n.vec(rows * h, 1.0);
        let xb = put_f32(&dev, &x).unwrap();
        let idxb = super::engine::put_u32(&dev, &idx).unwrap();
        let order = dev.buffer(4 * pairs).unwrap();
        let rank = dev.buffer(4 * pairs).unwrap();
        let seg = dev.buffer(4 * (3 * experts + 1)).unwrap();
        let act = [
            dev.buffer(4 * pairs * f).unwrap(),
            dev.buffer(4 * pairs * f).unwrap(),
        ];
        let y = [
            dev.buffer(4 * pairs * h).unwrap(),
            dev.buffer(4 * pairs * h).unwrap(),
        ];
        let mut b = dev.batch().unwrap();
        let w = prm::bucket(pairs, experts);
        go(
            &mut b,
            &k.moe_bucket,
            [1, 1, 1],
            256,
            &[
                Arg::Buffer(&idxb),
                Arg::Buffer(&order),
                Arg::Buffer(&seg),
                Arg::Buffer(&rank),
                pw(&w),
            ],
        )
        .unwrap();
        let p13 = prm::moe(
            f,
            h,
            (b13.h_off, b13.s_off),
            true,
            top_k,
            experts,
            h,
            false,
            f,
            (4.0, 25.0),
        );
        let p2 = prm::moe(
            h,
            f,
            (b2.h_off, b2.s_off),
            true,
            top_k,
            experts,
            f,
            true,
            h,
            (0.0, 0.0),
        );
        let s = experts as u32;
        let mt = rows.div_ceil(32) as u32;
        for (i, tiled) in [false, true].into_iter().enumerate() {
            let a13 = [
                Arg::Buffer(&b13.buf),
                Arg::Buffer(&xb),
                Arg::Buffer(&order),
                Arg::Buffer(&seg),
                Arg::Buffer(&act[i]),
                pw(&p13),
            ];
            let a2 = [
                Arg::Buffer(&b2.buf),
                Arg::Buffer(&act[i]),
                Arg::Buffer(&order),
                Arg::Buffer(&seg),
                Arg::Buffer(&y[i]),
                pw(&p2),
            ];
            if tiled {
                go(&mut b, &k.moe_w13_gemm, [(f / 32) as u32, mt, s], 128, &a13).unwrap();
                go(&mut b, &k.moe_w2_gemm, [(h / 64) as u32, mt, s], 128, &a2).unwrap();
            } else {
                go(&mut b, &k.moe_w13, [f.div_ceil(32) as u32, s, 1], 256, &a13).unwrap();
                go(&mut b, &k.moe_w2, [h.div_ceil(64) as u32, s, 1], 256, &a2).unwrap();
            }
        }
        let act_r2 = dev.buffer(4 * pairs * f).unwrap();
        go(
            &mut b,
            &k.moe_w13_r2,
            [f.div_ceil(64) as u32, s, 1],
            256,
            &[
                Arg::Buffer(&b13.buf),
                Arg::Buffer(&xb),
                Arg::Buffer(&order),
                Arg::Buffer(&seg),
                Arg::Buffer(&act_r2),
                pw(&p13),
            ],
        )
        .unwrap();
        b.finish().unwrap();
        let act0 = read_f32(&act[0], 0, pairs * f).unwrap();
        let act_r2_v = read_f32(&act_r2, 0, pairs * f).unwrap();
        assert_eq!(act0, act_r2_v, "moe_w13_r2 must match moe_w13 bit-for-bit");
        let da = worst(&act0, &read_f32(&act[1], 0, pairs * f).unwrap());
        let dy = worst(
            &read_f32(&y[0], 0, pairs * h).unwrap(),
            &read_f32(&y[1], 0, pairs * h).unwrap(),
        );
        // And the gemv path against the f64 reference for pair 0.
        let e0 = idx[0] as usize;
        let g = super::super::reference5::lowbit_gemv(&w13[e0], &x[..h]).unwrap();
        let want: Vec<f32> = (0..f)
            .map(|r| {
                reference::situ_act(
                    &[g[r]],
                    &[g[f + r]],
                    super::super::SituParams {
                        gate_cap: 4.0,
                        up_cap: 25.0,
                        score: 1.0,
                    },
                )
                .unwrap()[0]
            })
            .collect();
        let dr = worst(&want, &read_f32(&act[0], 0, f).unwrap());
        eprintln!(
            "moe {experts}x{f}x{h} top {top_k} rows {rows}: tiled vs gemv act {da:e} y {dy:e}; gemv vs reference {dr:e}"
        );
        assert!(da < 1e-3 && dy < 1e-3 && dr < 1e-3);
    }
}

#[test]
fn query_tiled_attention_matches_the_split_kernel() {
    let dev = device();
    let k = MetalKernels::load(&dev).unwrap();
    let mut n = Noise(31);
    let bf = |v: f32| (v.to_bits() >> 16) as u16;
    // (heads, kvh, cap, window, rows, pos0, q4)
    for (heads, kvh, cap, window, rows, pos0, q4) in [
        (
            6_usize, 2_usize, 2048_usize, 0_usize, 40_usize, 1500_usize, true,
        ),
        (6, 2, 1064, 1000, 64, 1800, false),
        (8, 2, 640, 0, 33, 7, false),
        (6, 2, 1064, 1000, 17, 2900, true),
    ] {
        // The relative table's extent, Inkling 2 Mini's (rel_extent).
        let range = 1 << 10;
        let total = kvh * cap;
        let cache = |n: &mut Noise| -> Vec<u8> {
            let mut b = Vec::new();
            if q4 {
                b.extend((0..total * 64).map(|_| (n.next_u64() & 0xff) as u8));
                for _ in 0..total * 2 {
                    let w = u32::from(bf(0.02 + n.uniform(0.01)))
                        | (u32::from(bf(-0.15 + n.uniform(0.05))) << 16);
                    b.extend_from_slice(&w.to_le_bytes());
                }
            } else {
                b.extend((0..total * 128).map(|_| (n.next_u64() & 0xff) as u8));
                for _ in 0..total * 2 {
                    b.extend_from_slice(&bf(0.004 + n.uniform(0.002)).to_le_bytes());
                }
                for _ in 0..total * 2 {
                    b.extend_from_slice(&bf(-0.5 + n.uniform(0.1)).to_le_bytes());
                }
            }
            b
        };
        let (kb, vb) = (cache(&mut n), cache(&mut n));
        let kc = dev.buffer(kb.len()).unwrap();
        kc.upload(&kb).unwrap();
        let vc = dev.buffer(vb.len()).unwrap();
        vc.upload(&vb).unwrap();
        let qw = heads * 128;
        // The query scratch holds 64 rows (the tile reads whole tiles).
        let mut qv = n.vec(rows * qw, 3.0);
        qv.resize(64 * qw, 0.0);
        let qb = put_f32(&dev, &qv).unwrap();
        let f16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let mant = bits & 0x007f_ffff;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7c00
            } else {
                sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
            }
        };
        let qhv: Vec<u16> = qv.iter().map(|&v| f16(v)).collect();
        let qhb = super::engine::put_u16(&dev, &qhv).unwrap();
        let relb = put_f32(&dev, &n.vec(rows * heads * range, 0.5)).unwrap();
        let sink = put_f32(&dev, &n.vec(rows * heads, 1.0)).unwrap();
        let gate = put_f32(&dev, &n.vec(rows * qw, 2.0)).unwrap();
        let part = dev.buffer(4 * (SPLIT_BUDGET + rows) * heads * 132).unwrap();
        let outs = [
            dev.buffer(4 * rows * qw).unwrap(),
            dev.buffer(4 * rows * qw).unwrap(),
            dev.buffer(4 * rows * qw).unwrap(),
        ];
        let mk = super::engine::MppKernels::load(&dev).unwrap();
        let grp = heads / kvh;
        let last_seq = pos0 + rows;
        let scale = (1.0 / (128.0_f64).sqrt()) as f32;
        let mut b = dev.batch().unwrap();
        for (i, flash) in [false, true, true].into_iter().enumerate() {
            let units = i == 2 && grp <= 3;
            let tile = match (flash, units) {
                (true, true) => 64,
                (true, false) => 8 * (8 / grp).max(1),
                _ => 1,
            };
            let span = if window > 0 {
                last_seq.min(window + tile - 1)
            } else {
                last_seq
            };
            let max_splits = (SPLIT_BUDGET / rows).max(1);
            let mut chunk = MIN_CHUNK.max(span.div_ceil(max_splits));
            if flash {
                let block = if units { 32 } else { 16 };
                chunk = chunk.div_ceil(block) * block;
            }
            let nsplit = span.div_ceil(chunk).max(1);
            let w = prm::attn(
                heads, kvh, cap, window, range, rows, pos0, chunk, nsplit, scale, q4, qw,
            );
            let args = [
                Arg::Buffer(if units { &qhb } else { &qb }),
                Arg::Buffer(&kc),
                Arg::Buffer(&vc),
                Arg::Buffer(&relb),
                Arg::Buffer(&part),
                pw(&w),
            ];
            if units {
                let grid = [rows.div_ceil(tile) as u32, nsplit as u32, kvh as u32];
                go(&mut b, &mk.attn_mpp, grid, (128 * grp) as u32, &args).unwrap();
            } else if flash {
                let grid = [nsplit as u32, kvh as u32, rows.div_ceil(tile) as u32];
                go(
                    &mut b,
                    &k.attn_flash,
                    grid,
                    (tile / 8 * grp * 32) as u32,
                    &args,
                )
                .unwrap();
            } else {
                go(
                    &mut b,
                    &k.attn_split,
                    [nsplit as u32, kvh as u32, rows as u32],
                    128,
                    &args,
                )
                .unwrap();
            }
            let w = prm::combine(heads, rows, nsplit, (heads, 0), (qw, 0));
            go(
                &mut b,
                &k.attn_combine_gate,
                [heads as u32, rows as u32, 1],
                128,
                &[
                    Arg::Buffer(&part),
                    Arg::Buffer(&sink),
                    Arg::Buffer(&gate),
                    Arg::Buffer(&outs[i]),
                    pw(&w),
                ],
            )
            .unwrap();
        }
        b.finish().unwrap();
        let o0 = read_f32(&outs[0], 0, rows * qw).unwrap();
        let d = worst(&o0, &read_f32(&outs[1], 0, rows * qw).unwrap());
        let du = worst(&o0, &read_f32(&outs[2], 0, rows * qw).unwrap());
        let big = o0.iter().fold(0.0_f32, |a, v| a.max(v.abs()));
        eprintln!(
            "attention {heads}/{kvh} cap {cap} window {window} rows {rows} pos0 {pos0} q4 {q4}: tiled vs split {d:e}, matrix units {du:e} (largest {big:e})"
        );
        assert!(d < 1e-4 * big, "{d}");
        assert!(du < 1e-2 * big, "{du}");
    }
}

/// A structured answer decoded by verified rounds (the schema's forced
/// tokens drafted, every row's greedy token taken when the guide allows
/// it) is token for token the answer of one `AnswerGuide::pick` a pass:
/// over a vocabulary of letters where the small test model's greedy token often
/// fits a string (fewer logits read back), and over one where each forced
/// point has a single legal token (the forced drafts kept).
#[test]
fn a_guided_decode_by_verified_rounds_is_one_pick_a_pass() {
    use super::super::schema::{AnswerGuide, CompiledSchema};
    use super::super::schema_fast::VocabIndex;
    use super::speculate::{DraftLen, DraftModel, GuidedStats, guided_steps, speculate_guided};
    use slipstone_text::go_json;
    use std::sync::Arc;
    let cfg = Inkling2ArchConfig::gate_model();
    let w = weights(&cfg, LowBits::Q3);
    let opts = MetalOptions {
        max_rows: 16,
        global_q4: true,
        ..MetalOptions::default()
    };
    let mut a = Inkling2MetalEngine::new(device(), &cfg, &w, opts).unwrap();
    let mut b = Inkling2MetalEngine::new(device(), &cfg, &w, opts).unwrap();
    let end = 3_u32;
    let width = a.head_rows();
    let is_eos = |t: u32| t == end;
    // Each of `words` and of `bytes` once, at every fifth id; `end` the end
    // token (no bytes); the other ids `filler`'s piece. Every piece
    // distinct, as a tokenizer's are: a forced draft's token is then the
    // one the guide's pick takes.
    let vocabulary = |words: &[&[u8]], bytes: &[u8], filler: fn(usize) -> String| {
        let mut special: Vec<Vec<u8>> = words.iter().map(|w| w.to_vec()).collect();
        special.extend(bytes.iter().map(|&b| vec![b]));
        (0..width)
            .map(|i| {
                if i == end as usize {
                    Vec::new()
                } else if let Some(piece) = special.get(i / 5).filter(|_| i % 5 == 0) {
                    piece.clone()
                } else {
                    filler(i).into_bytes()
                }
            })
            .collect::<Vec<Vec<u8>>>()
    };
    let prompt: Vec<u32> = (0..9).map(|i| (i * 53 + 11) % 1000).collect();
    let mut decode = |pieces: &[Vec<u8>], schema: &str, max: usize| {
        let index = VocabIndex::with_width(pieces, width, is_eos).unwrap();
        let compiled = Arc::new(CompiledSchema::compile(&go_json::parse(schema).unwrap()).unwrap());
        a.reset().unwrap();
        b.reset().unwrap();
        let mut ga = AnswerGuide::new(&compiled, &[], true, "").unwrap();
        let mut gb = ga.clone();
        a.forward(&prompt, false).unwrap();
        let (want, ws) =
            guided_steps(&mut a, (&mut ga, pieces), max, &is_eos, &mut |_| true).unwrap();
        let first = b.forward(&prompt, false).unwrap().tokens[0];
        let mut model = DraftModel::default();
        let (got, gs) = speculate_guided(
            (&mut b, None),
            (first, &mut gb, &index),
            (max, DraftLen::Fixed(1)),
            &mut model,
            &is_eos,
            &mut |_| true,
        )
        .unwrap();
        eprintln!(
            "guided max {max}: {} tokens, steps {} readbacks; verified rounds {} ({} forced), {} drafted {} kept, {} readbacks",
            want.len(),
            ws.readbacks,
            gs.rounds,
            gs.forced_rounds,
            gs.drafted,
            gs.accepted,
            gs.readbacks
        );
        let shown: Vec<String> = want
            .iter()
            .map(|&t| String::from_utf8_lossy(&pieces[t as usize]).into_owned())
            .collect();
        eprintln!("  answer {shown:?}");
        assert_eq!(got, want, "max {max} under {schema:?}");
        (ws, gs)
    };
    let letters = vocabulary(
        &[
            b"{\"", b"\":", b"\"a\"", b"\"n\"", b"\":\"", b",\"", b"\"}", b"}", b"ab", b" x",
            b"\"", b",",
        ],
        b"abcdefghijklmnopqrstuvwxyz0123456789 {}\":,",
        // Four digits or more: a string's or an integer's next piece.
        |i| (i + 1000).to_string(),
    );
    let string_and_integer = r#"{"type":"object","properties":{"a":{"type":"string"},"n":{"type":"integer"}},"required":["a","n"],"additionalProperties":false}"#;
    for max in [40_usize, 12] {
        let (ws, gs): (GuidedStats, GuidedStats) = decode(&letters, string_and_integer, max);
        assert!(gs.forced_rounds > 0);
        assert!(gs.readbacks < ws.readbacks);
    }
    // No `#` piece fits a boolean; the object's opening is one token and `rue` (or
    // `alse`) the only way on after `t` (or `f`).
    let single = vocabulary(&[b"{\"b\":", b"t", b"rue", b"f", b"alse", b"}"], b"", |i| {
        format!("#{i}")
    });
    let boolean = r#"{"type":"object","properties":{"b":{"type":"boolean"}},"required":["b"],"additionalProperties":false}"#;
    let (_, gs) = decode(&single, boolean, 12);
    assert!(gs.forced_rounds > 0 && gs.accepted > 0);
    // Fixed-length array of shared-prefix enums: each item accepts a
    // two-token forced draft (`head`, `_`) and lands on an 8-way constrained
    // pick at row `j = 2`, followed by later rounds that depend on rewinding
    // the engine to `1 + j`.
    let chained = vocabulary(
        &[
            b"[\"", b"head", b"_", b"0", b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"\",\"", b"\"]",
        ],
        b"",
        |i| format!("#{i}"),
    );
    let chained_schema = r#"{"type":"array","minItems":4,"maxItems":4,"items":{"enum":["head_0","head_1","head_2","head_3","head_4","head_5","head_6","head_7"]}}"#;
    let (_, gs) = decode(&chained, chained_schema, 32);
    assert!(gs.forced_rounds >= 4 && gs.accepted >= 8);
}

/// The greedy head on the device picks `schema_fast::greedy_token`'s token
/// from the raw logits (the speculative guide's exactness rests on it):
/// only finite logits, the highest, +0.0 before -0.0, ties to the lower id,
/// across chunk and SIMD-group seams; 0 when nothing is finite.
#[test]
fn the_greedy_head_follows_the_guides_greedy_rule() {
    use super::super::schema_fast::greedy_token;
    let dev = device();
    let k = MetalKernels::load(&dev).unwrap();
    let mut n = Noise(43);
    let (len, chunk) = (5_000_usize, 2048_usize);
    let nchunks = len.div_ceil(chunk);
    let mut rows: Vec<Vec<f32>> = Vec::new();
    let mut base = n.vec(len, 4.0);
    rows.push(base.clone());
    // A tie across a chunk seam: the lower id wins.
    base[4_100] = 50.0;
    base[300] = 50.0;
    rows.push(base.clone());
    // Larger non-finite values never count; NaN neither.
    base[10] = f32::INFINITY;
    base[11] = f32::NAN;
    base[2_049] = 60.0;
    base[2_050] = f32::NAN;
    rows.push(base.clone());
    // Only zeros at the top: +0.0 after -0.0 in id order still wins.
    let mut z = vec![-1.0_f32; len];
    z[7] = -0.0;
    z[3_333] = 0.0;
    z[4_999] = -0.0;
    rows.push(z);
    // Nothing finite: token 0.
    rows.push(vec![f32::NEG_INFINITY; len]);
    let nb = rows.len();
    let flat: Vec<f32> = rows.iter().flatten().copied().collect();
    let lb = put_f32(&dev, &flat).unwrap();
    let bv = dev.buffer(4 * nb * nchunks).unwrap();
    let bi = dev.buffer(4 * nb * nchunks).unwrap();
    let toks = dev.buffer(4 * nb).unwrap();
    let vals = dev.buffer(4 * nb).unwrap();
    let w = prm::argmax(len, nb, chunk, nchunks, 30.0, len);
    let mut b = dev.batch().unwrap();
    go(
        &mut b,
        &k.argmax_chunks,
        [nchunks as u32, nb as u32, 1],
        256,
        &[Arg::Buffer(&lb), Arg::Buffer(&bv), Arg::Buffer(&bi), pw(&w)],
    )
    .unwrap();
    go(
        &mut b,
        &k.argmax_final,
        [nb as u32, 1, 1],
        32,
        &[
            Arg::Buffer(&bv),
            Arg::Buffer(&bi),
            Arg::Buffer(&toks),
            Arg::Buffer(&vals),
            pw(&w),
        ],
    )
    .unwrap();
    b.finish().unwrap();
    let got = super::engine::read_u32(&toks, 0, nb).unwrap();
    for (r, row) in rows.iter().enumerate() {
        assert_eq!(got[r], greedy_token(row).unwrap_or(0), "row {r}");
    }
    assert_eq!(got[1], 300);
    assert_eq!(got[2], 2_049);
    assert_eq!(got[3], 3_333);
}

/// A decode step's and a verified block's attention (`attn_rows`, every
/// row of the pass in one threadgroup a split): against the split kernel
/// for the block, and each row of the block bit for bit its own one-row
/// pass (the splits whole chunks of the cache, so a row's partials never
/// depend on the pass), over q4 and q8 caches, global and windowed, the
/// window's start and the chunk's edges inside the block.
#[test]
fn shared_row_attention_matches_the_split_kernel_and_each_rows_own_pass() {
    use super::engine::rows_split;
    let dev = device();
    let k = MetalKernels::load(&dev).unwrap();
    let mut n = Noise(41);
    let bf = |v: f32| (v.to_bits() >> 16) as u16;
    // (heads, kvh, cap, window, rows, pos0, q4)
    for (heads, kvh, cap, window, rows, pos0, q4) in [
        (
            6_usize,
            2_usize,
            40_000_usize,
            0_usize,
            5_usize,
            1_597_usize,
            true,
        ),
        (6, 2, 1_064, 1_000, 8, 1_795, false),
        (8, 2, 640, 0, 3, 7, false),
        (6, 2, 1_064, 1_000, 16, 2_914, true),
        (6, 2, 40_000, 0, 1, 33, true),
    ] {
        let range = 1 << 10;
        let total = kvh * cap;
        let cache = |n: &mut Noise| -> Vec<u8> {
            let mut b = Vec::new();
            if q4 {
                b.extend((0..total * 64).map(|_| (n.next_u64() & 0xff) as u8));
                for _ in 0..total * 2 {
                    let w = u32::from(bf(0.02 + n.uniform(0.01)))
                        | (u32::from(bf(-0.15 + n.uniform(0.05))) << 16);
                    b.extend_from_slice(&w.to_le_bytes());
                }
            } else {
                b.extend((0..total * 128).map(|_| (n.next_u64() & 0xff) as u8));
                for _ in 0..total * 2 {
                    b.extend_from_slice(&bf(0.004 + n.uniform(0.002)).to_le_bytes());
                }
                for _ in 0..total * 2 {
                    b.extend_from_slice(&bf(-0.5 + n.uniform(0.1)).to_le_bytes());
                }
            }
            b
        };
        let (kb, vb) = (cache(&mut n), cache(&mut n));
        let kc = dev.buffer(kb.len()).unwrap();
        kc.upload(&kb).unwrap();
        let vc = dev.buffer(vb.len()).unwrap();
        vc.upload(&vb).unwrap();
        let qw = heads * 128;
        let qb = put_f32(&dev, &n.vec(rows * qw, 3.0)).unwrap();
        let relb = put_f32(&dev, &n.vec(rows * heads * range, 0.5)).unwrap();
        let sink = put_f32(&dev, &n.vec(rows * heads, 1.0)).unwrap();
        let gate = put_f32(&dev, &n.vec(rows * qw, 2.0)).unwrap();
        let part = dev
            .buffer(4 * (SPLIT_BUDGET + 16 * 520) * heads * 132)
            .unwrap();
        let grp = heads / kvh;
        let scale = (1.0 / (128.0_f64).sqrt()) as f32;
        let combine = |b: &mut crate::ffi::metal::CommandBatch<'_>,
                       r: usize,
                       at_row: usize,
                       nsplit: usize,
                       out: &crate::ffi::metal::Buffer| {
            let w = prm::combine(heads, r, nsplit, (heads, 0), (qw, 0));
            go(
                b,
                &k.attn_combine_gate,
                [heads as u32, r as u32, 1],
                128,
                &[
                    Arg::Buffer(&part),
                    super::engine::at(&sink, at_row * heads),
                    super::engine::at(&gate, at_row * qw),
                    Arg::Buffer(out),
                    pw(&w),
                ],
            )
            .unwrap();
        };
        // The split kernel over the block.
        let split_out = dev.buffer(4 * rows * qw).unwrap();
        let span = if window > 0 {
            (pos0 + rows).min(window)
        } else {
            pos0 + rows
        };
        let chunk = MIN_CHUNK.max(span.div_ceil((SPLIT_BUDGET / rows).max(1)));
        let nsplit = span.div_ceil(chunk).max(1);
        let w = prm::attn(
            heads, kvh, cap, window, range, rows, pos0, chunk, nsplit, scale, q4, qw,
        );
        let mut b = dev.batch().unwrap();
        go(
            &mut b,
            &k.attn_split,
            [nsplit as u32, kvh as u32, rows as u32],
            128,
            &[
                Arg::Buffer(&qb),
                Arg::Buffer(&kc),
                Arg::Buffer(&vc),
                Arg::Buffer(&relb),
                Arg::Buffer(&part),
                pw(&w),
            ],
        )
        .unwrap();
        combine(&mut b, rows, 0, nsplit, &split_out);
        b.finish().unwrap();
        // attn_rows over the block, then over each row alone.
        let shared = |r: usize, first: usize| {
            let out = dev.buffer(4 * r * qw).unwrap();
            let (chunk, nsplit, threads) = rows_split(cap, window, pos0 + first, r, grp).unwrap();
            let w = prm::attn(
                heads,
                kvh,
                cap,
                window,
                range,
                r,
                pos0 + first,
                chunk,
                nsplit,
                scale,
                q4,
                qw,
            );
            let mut b = dev.batch().unwrap();
            go(
                &mut b,
                &k.attn_rows,
                [nsplit as u32, kvh as u32, 1],
                threads as u32,
                &[
                    super::engine::at(&qb, first * qw),
                    Arg::Buffer(&kc),
                    Arg::Buffer(&vc),
                    super::engine::at(&relb, first * heads * range),
                    Arg::Buffer(&part),
                    pw(&w),
                ],
            )
            .unwrap();
            combine(&mut b, r, first, nsplit, &out);
            b.finish().unwrap();
            read_f32(&out, 0, r * qw).unwrap()
        };
        let block = shared(rows, 0);
        let want = read_f32(&split_out, 0, rows * qw).unwrap();
        let big = want.iter().fold(0.0_f32, |a, v| a.max(v.abs()));
        let d = worst(&want, &block);
        eprintln!(
            "shared rows {heads}/{kvh} cap {cap} window {window} rows {rows} pos0 {pos0} q4 {q4}: vs split {d:e} (largest {big:e})"
        );
        assert!(d < 1e-4 * big, "{d}");
        for r in 0..rows {
            let own = shared(1, r);
            assert_eq!(
                own,
                block[r * qw..(r + 1) * qw],
                "row {r} alone differs from its block's"
            );
        }
    }
}

/// The matrix units' grouped expert products against the f32 tiles', at a
/// small shape and Inkling 2 Mini's own (128 experts, 1152 x 2304, top 8,
/// 256 rows): `half` tiles, f32 sums, so within ~1e-3 of the largest value.
#[test]
fn the_matrix_unit_expert_products_match_the_f32_tiles() {
    use super::engine::{BankDev, MppKernels};
    let dev = device();
    let k = MetalKernels::load(&dev).unwrap();
    let mk = match MppKernels::load(&dev) {
        Ok(m) => m,
        Err(e) => panic!("mpp: {e:?}"),
    };
    let mut n = Noise(41);
    for (experts, f, h, top_k, rows) in [
        (16_usize, 256_usize, 512_usize, 4_usize, 100_usize),
        (128, 1152, 2304, 8, 256),
    ] {
        let w13: Vec<LowBitHostMatrix> = (0..experts)
            .map(|_| {
                LowBitHostMatrix::quantize_rtn(LowBits::Q3, 2 * f, h, &n.dense(2 * f, h, 2.5))
                    .unwrap()
            })
            .collect();
        let w2: Vec<LowBitHostMatrix> = (0..experts)
            .map(|_| {
                LowBitHostMatrix::quantize_rtn(LowBits::Q3, h, f, &n.dense(h, f, 1.5)).unwrap()
            })
            .collect();
        let st = LowBitLayerHost::stack(&w13, &w2).unwrap();
        let b13 = BankDev::planes(&dev, LowBits::Q3, &st.w13_qw, &st.w13_sb).unwrap();
        let b2 = BankDev::planes(&dev, LowBits::Q3, &st.w2_qw, &st.w2_sb).unwrap();
        let pairs = rows * top_k;
        let idx: Vec<u32> = (0..pairs)
            .map(|i| {
                let (b, j) = (i / top_k, i % top_k);
                ((b * 7 % experts + j * (1 + b % 5)) % experts) as u32
            })
            .collect();
        let x = n.vec(rows * h, 1.0);
        let xb = put_f32(&dev, &x).unwrap();
        let idxb = super::engine::put_u32(&dev, &idx).unwrap();
        let order = dev.buffer(4 * pairs).unwrap();
        let rank = dev.buffer(4 * pairs).unwrap();
        let seg = dev.buffer(4 * (3 * experts + 1)).unwrap();
        let act = [
            dev.buffer(4 * pairs * f).unwrap(),
            dev.buffer(4 * pairs * f).unwrap(),
        ];
        let y = [
            dev.buffer(4 * pairs * h).unwrap(),
            dev.buffer(4 * pairs * h).unwrap(),
        ];
        let mut b = dev.batch().unwrap();
        let w = prm::bucket(pairs, experts);
        go(
            &mut b,
            &k.moe_bucket,
            [1, 1, 1],
            256,
            &[
                Arg::Buffer(&idxb),
                Arg::Buffer(&order),
                Arg::Buffer(&seg),
                Arg::Buffer(&rank),
                pw(&w),
            ],
        )
        .unwrap();
        b.finish().unwrap();
        let p13 = prm::moe(
            f,
            h,
            (b13.h_off, b13.s_off),
            true,
            top_k,
            experts,
            h,
            false,
            f,
            (4.0, 25.0),
        );
        let p2 = prm::moe(
            h,
            f,
            (b2.h_off, b2.s_off),
            true,
            top_k,
            experts,
            f,
            true,
            h,
            (0.0, 0.0),
        );
        let s = experts as u32;
        let mut times = Vec::new();
        for i in 0..2 {
            let mt13 = rows.div_ceil(if i == 0 { 32 } else { 64 }) as u32;
            let mt2 = rows.div_ceil(32) as u32;
            let a13 = [
                Arg::Buffer(&b13.buf),
                Arg::Buffer(&xb),
                Arg::Buffer(&order),
                Arg::Buffer(&seg),
                Arg::Buffer(&act[i]),
                pw(&p13),
            ];
            let a2 = [
                Arg::Buffer(&b2.buf),
                Arg::Buffer(&act[i]),
                Arg::Buffer(&order),
                Arg::Buffer(&seg),
                Arg::Buffer(&y[i]),
                pw(&p2),
            ];
            let (p13k, g13x, t13, p2k) = if i == 0 {
                (&k.moe_w13_gemm, (f / 32) as u32, 128, &k.moe_w2_gemm)
            } else {
                (&mk.moe_w13_mpp, f.div_ceil(64) as u32, 256, &mk.moe_w2_mpp)
            };
            let mut best = f64::MAX;
            for _ in 0..5 {
                let mut b = dev.batch().unwrap();
                go(&mut b, p13k, [g13x, mt13, s], t13, &a13).unwrap();
                go(&mut b, p2k, [(h / 64) as u32, mt2, s], 128, &a2).unwrap();
                best = best.min(b.finish().unwrap());
            }
            times.push(best);
        }
        let ra = read_f32(&act[0], 0, pairs * f).unwrap();
        let ry = read_f32(&y[0], 0, pairs * h).unwrap();
        let da = worst(&ra, &read_f32(&act[1], 0, pairs * f).unwrap());
        let dy = worst(&ry, &read_f32(&y[1], 0, pairs * h).unwrap());
        let (ba, by) = (
            ra.iter().fold(0.0_f32, |a, v| a.max(v.abs())),
            ry.iter().fold(0.0_f32, |a, v| a.max(v.abs())),
        );
        eprintln!(
            "mpp {experts}x{f}x{h} top {top_k} rows {rows}: simdgroup {:.3} ms, mpp {:.3} ms; act {da:e} of {ba:e}, y {dy:e} of {by:e}",
            times[0] * 1e3,
            times[1] * 1e3
        );
        assert!(
            da < 1e-3 * ba && dy < 1e-3 * by,
            "{da} of {ba}, {dy} of {by}"
        );
    }
}
