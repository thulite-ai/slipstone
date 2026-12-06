//! The engine suite: the execution plan and the residual schedule as known
//! answers, the configuration's refusals, the safetensors binding round
//! trip over shards in the checkpoint's own names and layouts (and its
//! refusals), and (on a host with CUDA) a small looped engine loaded from
//! those shards against the `f64` reference engine.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::integer_division,
    reason = "test fixtures over small constant shapes"
)]

use std::fmt::Write as _;
use std::io::Cursor;
use std::rc::Rc;

use super::super::engine_ref::Inkling2RefEngine;
use super::super::weights::SafetensorsShard;
use super::*;

/// A visit's resolved arena rows: (messages, attention input, the after
/// step as (boundary, partial or none, new), FFN mix, FFN partial, FFN new).
type Resolved = (
    Option<Vec<u32>>,
    Vec<u32>,
    (bool, Option<usize>, usize),
    Vec<u32>,
    usize,
    usize,
);

fn rows(s: &Schedule, span: Span) -> Vec<u32> {
    s.rows[span.first..span.first + span.n].to_vec()
}

fn resolve(s: &Schedule) -> Vec<Resolved> {
    s.visits
        .iter()
        .map(|v| {
            let attn = match v.attn_in {
                AttnIn::Partial(p) => vec![u32::try_from(p).unwrap()],
                AttnIn::Mix(span) => rows(s, span),
            };
            let after = match v.after {
                AfterAttn::Boundary { new } => (true, None, new),
                AfterAttn::Add { partial, new } => (false, Some(partial), new),
            };
            (
                v.messages.map(|m| rows(s, m)),
                attn,
                after,
                rows(s, v.ffn_mix),
                v.ffn_partial,
                v.ffn_new,
            )
        })
        .collect()
}

#[test]
fn the_gate_model_plans_eight_visits_and_its_schedule_is_known() {
    let cfg = Inkling2ArchConfig::gate_model();
    cfg.validate().unwrap();
    let plan: Vec<(usize, usize, bool)> = cfg
        .plan()
        .unwrap()
        .iter()
        .map(|v| (v.layer, v.pass, v.local))
        .collect();
    assert_eq!(
        plan,
        [
            (0, 0, true),
            (1, 0, false),
            (2, 0, true),
            (3, 0, false),
            (2, 1, true),
            (3, 1, false),
            (4, 0, true),
            (5, 0, false),
        ]
    );
    let s = schedule(&cfg, &cfg.plan().unwrap()).unwrap();
    // Worked by hand from graph/model.rs: row 0 the embedding, blocks of
    // two layers, the loop's second pass restarting from the prelude
    // (blocks [0], partial 4) with the first pass's last partial (row 8)
    // as its only message source.
    let want: Vec<Resolved> = vec![
        (None, vec![0], (true, None, 1), vec![0, 1], 1, 2),
        (None, vec![0, 2], (false, Some(2), 3), vec![0, 3], 3, 4),
        (None, vec![0, 4], (true, None, 5), vec![0, 4, 5], 5, 6),
        (
            None,
            vec![0, 4, 6],
            (false, Some(6), 7),
            vec![0, 4, 7],
            7,
            8,
        ),
        (
            Some(vec![8]),
            vec![0, 4],
            (true, None, 9),
            vec![0, 4, 9],
            9,
            10,
        ),
        (
            Some(vec![8]),
            vec![0, 4, 10],
            (false, Some(10), 11),
            vec![0, 4, 11],
            11,
            12,
        ),
        (
            None,
            vec![0, 4, 12],
            (true, None, 13),
            vec![0, 4, 12, 13],
            13,
            14,
        ),
        (
            None,
            vec![0, 4, 12, 14],
            (false, Some(14), 15),
            vec![0, 4, 12, 15],
            15,
            16,
        ),
    ];
    assert_eq!(resolve(&s), want);
    assert_eq!(rows(&s, s.final_mix), [0, 4, 12, 16]);
    assert_eq!(s.arena_rows, 17);
}

#[test]
fn plans_without_a_loop_and_with_three_passes() {
    let mut cfg = Inkling2ArchConfig::gate_model();
    cfg.loop_count = 1;
    let plan: Vec<usize> = cfg.plan().unwrap().iter().map(|v| v.layer).collect();
    assert_eq!(plan, [0, 1, 2, 3, 4, 5]);
    assert!(!cfg.loop_layer(2));
    cfg.loop_count = 3;
    let plan: Vec<(usize, usize)> = cfg
        .plan()
        .unwrap()
        .iter()
        .map(|v| (v.layer, v.pass))
        .collect();
    assert_eq!(
        plan,
        [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (2, 1),
            (3, 1),
            (2, 2),
            (3, 2),
            (4, 0),
            (5, 0)
        ]
    );
    let s = schedule(&cfg, &cfg.plan().unwrap()).unwrap();
    let r = resolve(&s);
    // The third pass restarts from the prelude too, with the second pass's
    // last partial as its message.
    assert_eq!(r[6].0, Some(vec![12]));
    assert_eq!(r[6].1, [0, 4]);
}

#[test]
fn configs_out_of_range_are_refused_by_field() {
    let refuse = |f: &dyn Fn(&mut Inkling2ArchConfig), what: &str| {
        let mut cfg = Inkling2ArchConfig::gate_model();
        f(&mut cfg);
        let e = format!("{:?}", cfg.validate().unwrap_err());
        assert!(e.contains(what), "{e} lacks {what}");
    };
    refuse(&|c| c.hidden = 100, "hidden");
    refuse(&|c| c.head_dim = 64, "head_dim");
    refuse(&|c| c.num_kv_heads = 3, "query heads a multiple");
    refuse(
        &|c| {
            c.sliding_window_pattern.pop();
        },
        "pattern",
    );
    refuse(&|c| c.top_k = 17, "top_k");
    refuse(&|c| c.expert_ffn = 100, "expert_ffn");
    refuse(&|c| c.gate_rank = 12, "gate_rank");
    refuse(&|c| c.sliding_window = 0, "sliding window");
    refuse(&|c| c.loop_start = 1, "whole residual blocks");
    refuse(
        &|c| c.normalize_residual_values = false,
        "normalized values",
    );
    refuse(&|c| c.loop_end = 7, "loop");
    refuse(
        &|c| {
            c.loop_count = 40;
        },
        "63 visits",
    );
}

/// A tiny looped model whose checkpoint the round trip writes: three layers
/// looping 1..3 twice, blocks of one layer, 64 wide.
fn tiny() -> Inkling2ArchConfig {
    Inkling2ArchConfig {
        hidden: 64,
        num_layers: 3,
        loop_start: 1,
        loop_end: 3,
        loop_count: 2,
        num_q_heads: 2,
        num_kv_heads: 1,
        head_dim: HEAD_DIM,
        sliding_window: 2,
        sliding_window_pattern: vec![true, false, true],
        conv_taps: 3,
        num_experts: 4,
        top_k: 2,
        expert_ffn: 32,
        attn_res_block_size: 1,
        final_logit_softcapping: 30.0,
        vocab_size: 32,
        kv_capacity: 16,
        rel_distances: 4,
        rel_dim: 3,
        rel_clip: 1.0,
        gate_rank: 8,
        norm_eps: 1e-6,
        qk_clip: 5.0,
        log_floor: 2.0,
        log_alpha: 0.5,
        route_scale: 2.0,
        gate_cap: 8.0,
        up_cap: 8.0,
        normalize_residual_values: true,
        splits: 2,
    }
}

/// The NVFP4 outer denominator in the tiny checkpoint (6 * 448, as the
/// publisher's banks).
const DEN: f32 = 2688.0;

/// Tensors in a checkpoint's names, split over two shards by turns.
#[derive(Default, Clone)]
struct Writer {
    tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
}

impl Writer {
    fn put(&mut self, name: &str, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) {
        self.tensors
            .push((name.to_owned(), dtype, shape.to_vec(), bytes));
    }

    fn f32s(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        assert_eq!(shape.iter().product::<usize>(), v.len(), "{name}");
        self.put(
            name,
            "F32",
            shape,
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
    }

    fn bf16(&mut self, name: &str, m: &Bf16Host) {
        self.put(
            name,
            "BF16",
            &[m.rows, m.k],
            m.bits.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
    }

    /// A copy with tensor `name` changed by `f` (which must find it).
    fn with(
        &self,
        name: &str,
        f: impl Fn(&mut (String, &'static str, Vec<usize>, Vec<u8>)),
    ) -> Writer {
        let mut w = self.clone();
        let entry = w.tensors.iter_mut().find(|e| e.0 == name).unwrap();
        f(entry);
        w
    }

    /// The binding's refusal of this checkpoint, as text.
    fn refusal(&self, cfg: &Inkling2ArchConfig) -> String {
        format!(
            "{:?}",
            Inkling2HostWeights::from_safetensors(cfg, &mut self.shards(None)).unwrap_err()
        )
    }

    fn shards(&self, drop_name: Option<&str>) -> Vec<SafetensorsShard<Cursor<Vec<u8>>>> {
        (0..2)
            .map(|part| {
                let mut header = String::from("{");
                let mut data = Vec::new();
                for (i, (name, dtype, shape, bytes)) in self.tensors.iter().enumerate() {
                    if i % 2 != part || drop_name == Some(name.as_str()) {
                        continue;
                    }
                    if header.len() > 1 {
                        header.push(',');
                    }
                    let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
                    let _ = write!(
                        header,
                        "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                        dims.join(","),
                        data.len(),
                        data.len() + bytes.len()
                    );
                    data.extend_from_slice(bytes);
                }
                header.push('}');
                let mut file = (header.len() as u64).to_le_bytes().to_vec();
                file.extend_from_slice(header.as_bytes());
                file.extend_from_slice(&data);
                SafetensorsShard::from_reader(Cursor::new(file)).unwrap()
            })
            .collect()
    }
}

/// What the round trip wrote for one layer, to check the binding against.
struct SourceLayer {
    local: bool,
    attn_norm: [Vec<f32>; 3],
    attn_query: Option<Vec<f32>>,
    wr: Bf16Host,
    rel_scale: Vec<f32>,
    rel_proj: Vec<f32>,
    /// `k_sconv` as written: `weight` `[kv_width, 1, taps]` on a local
    /// layer, `static_w` `[taps, kv_width]` on a global one.
    k_conv: Vec<f32>,
    attn_conv: Vec<f32>,
    w13: Vec<u8>,
    amax: Vec<f32>,
}

/// What the round trip wrote.
struct Source {
    writer: Writer,
    layers: Vec<SourceLayer>,
    cross: (Vec<f32>, Vec<f32>),
}

fn nvfp4(
    w: &mut Writer,
    n: &mut Noise,
    name: &str,
    shape: (usize, usize, usize),
) -> (Vec<u8>, Vec<f32>) {
    let (e, rows, k) = shape;
    let packed: Vec<u8> = (0..e * rows * k / 2)
        .map(|_| (n.next_u64() & 0xff) as u8)
        .collect();
    // E4M3 scales of 0.5 to 1.0 (0x30..=0x38): no NaN codes.
    let scales: Vec<u8> = (0..e * rows * k / 16)
        .map(|_| 0x30 + (n.next_u64() % 9) as u8)
        .collect();
    // Outer scales amax / DEN of about 0.01 to 0.02: weights of order 0.1.
    let amax: Vec<f32> = (0..e)
        .map(|_| (0.015 + f64::from(n.uniform(0.005))) as f32 * DEN)
        .collect();
    w.put(name, "U8", &[e, rows, k / 2], packed.clone());
    w.put(
        &format!("{name}_scale"),
        "F8_E4M3",
        &[e, rows, k / 16],
        scales,
    );
    w.f32s(&format!("{name}_amax"), &[e], &amax);
    w.f32s(&format!("{name}_outer_scale_denominator"), &[1], &[DEN]);
    (packed, amax)
}

/// The tiny model's checkpoint in `graph/weights.rs`'s names and layouts:
/// local layers (0 and 2) with `attn_norm`, a `[hidden]` residual query,
/// fixed `k_sconv` / `v_sconv` weights and a window-wide relative
/// projection; the global layer (1) with the three input norms, a `[3,
/// hidden]` query, projected convolutions and a `rel_extent`-wide one.
fn write_tiny(cfg: &Inkling2ArchConfig) -> Source {
    let mut n = Noise(0x7E57_0000_0000_0001);
    let mut w = Writer::default();
    let h = cfg.hidden;
    let (heads, kvh, taps) = (cfg.num_q_heads, cfg.num_kv_heads, cfg.conv_taps);
    let (qw, kvw) = (heads * HEAD_DIM, kvh * HEAD_DIM);
    let (e, f, r) = (cfg.num_experts, cfg.expert_ffn, cfg.gate_rank);
    let d_rel = cfg.rel_dim;
    let p = "model.llm.";
    let rows = 2 * (cfg.loop_end - cfg.loop_start);
    let cross = (n.vec(rows * h, 1.0), n.vec(rows * h, 1.0));
    w.f32s(
        &format!("{p}middle_cycle_cross_pass_queries"),
        &[rows, h],
        &cross.0,
    );
    w.f32s(
        &format!("{p}middle_cycle_cross_pass_kv_queries"),
        &[rows, h],
        &cross.1,
    );
    w.bf16(&format!("{p}embed.weight"), &n.bf16(cfg.vocab_size, h, 8.0));
    w.f32s(&format!("{p}embed_norm.weight"), &[h], &n.ones(h, 0.1));
    w.f32s(&format!("{p}attn_res.output_query"), &[h], &n.vec(h, 1.0));
    w.f32s(&format!("{p}norm.weight"), &[h], &n.ones(h, 0.1));
    w.bf16(
        &format!("{p}unembed.weight"),
        &n.bf16(cfg.vocab_size, h, 4.0),
    );
    let mut layers = Vec::new();
    for i in 0..cfg.num_layers {
        let local = cfg.local(i);
        let l = format!("{p}layers.{i}.");
        let a = format!("{l}attn.");
        let attn_norm = if local {
            let one = n.ones(h, 0.1);
            w.f32s(&format!("{l}attn_norm.weight"), &[h], &one);
            [one.clone(), one.clone(), one]
        } else {
            let mut norm = |which: &str| {
                let v = n.ones(h, 0.1);
                w.f32s(&format!("{l}{which}_input_norm.weight"), &[h], &v);
                v
            };
            [norm("q"), norm("k"), norm("v")]
        };
        let attn_query = (i > 0).then(|| {
            let shape: &[usize] = if local { &[h] } else { &[3, h] };
            let q = n.vec(shape.iter().product(), 1.0);
            w.f32s(&format!("{p}attn_res.attn_queries.{}", i - 1), shape, &q);
            q
        });
        w.bf16(&format!("{a}wq_du.weight"), &n.bf16(qw, h, 1.0));
        w.bf16(&format!("{a}wk_dv.weight"), &n.bf16(kvw, h, 1.0));
        w.bf16(&format!("{a}wv_dv.weight"), &n.bf16(kvw, h, 1.0));
        w.bf16(&format!("{a}wo_ud.weight"), &n.bf16(h, qw, 1.0));
        let wr = n.bf16(heads * d_rel, h, 2.0);
        w.bf16(&format!("{a}wr_du.weight"), &wr);
        let rel_scale = n.ones(heads * d_rel, 0.5);
        w.f32s(
            &format!("{a}rel_l2_clip_scale"),
            &[heads, d_rel],
            &rel_scale,
        );
        let range = if local {
            cfg.sliding_window
        } else {
            cfg.rel_distances
        };
        let rel_proj = n.vec(d_rel * range, 0.5);
        w.f32s(
            &format!("{a}rel_logits_proj.proj"),
            &[d_rel, range],
            &rel_proj,
        );
        w.bf16(&format!("{a}attn_sink_proj.weight"), &n.bf16(heads, h, 1.0));
        w.bf16(&format!("{a}gate_attn.weight"), &n.bf16(qw, h, 1.0));
        w.f32s(
            &format!("{a}q_l2_clip_scale"),
            &[heads, HEAD_DIM],
            &n.ones(qw, 0.2),
        );
        let mut k_conv = Vec::new();
        for kv in ["k", "v"] {
            let conv = n.vec(taps * kvw, 0.4);
            if local {
                w.f32s(&format!("{a}{kv}_sconv.weight"), &[kvw, 1, taps], &conv);
            } else {
                w.f32s(&format!("{a}{kv}_sconv.static_w"), &[taps, kvw], &conv);
                w.bf16(
                    &format!("{a}{kv}_sconv.weight_proj"),
                    &n.bf16(kvh * taps, h, 0.3),
                );
            }
            if kv == "k" {
                k_conv = conv;
            }
        }
        let attn_conv = n.vec(h * taps, 0.4);
        w.f32s(&format!("{l}attn_sconv.weight"), &[h, 1, taps], &attn_conv);
        w.f32s(
            &format!("{l}mlp_sconv.weight"),
            &[h, 1, taps],
            &n.vec(h * taps, 0.4),
        );
        w.f32s(
            &format!("{p}attn_res.mlp_queries.{i}"),
            &[h],
            &n.vec(h, 1.0),
        );
        w.f32s(&format!("{l}mlp_norm.weight"), &[h], &n.ones(h, 0.1));
        w.bf16(&format!("{l}mlp.gate.weight"), &n.bf16(e, h, 2.0));
        if i == 1 {
            w.f32s(&format!("{l}mlp.gate.bias"), &[e], &n.vec(e, 0.1));
        }
        let (w13, amax) = nvfp4(
            &mut w,
            &mut n,
            &format!("{l}mlp.experts.w13_weight"),
            (e, 2 * f, h),
        );
        nvfp4(
            &mut w,
            &mut n,
            &format!("{l}mlp.experts.w2_weight"),
            (e, h, f),
        );
        if cfg.loop_layer(i) {
            for name in ["attn", "k", "v", "mlp"] {
                let stem = format!("{l}controllers.{name}.");
                w.bf16(&format!("{stem}down_weight"), &n.bf16(r, 2 * h, 1.0));
                w.bf16(&format!("{stem}gain_weight"), &n.bf16(h, r, 1.0));
                w.bf16(&format!("{stem}forget_weight"), &n.bf16(h, r, 1.0));
            }
        }
        layers.push(SourceLayer {
            local,
            attn_norm,
            attn_query,
            wr,
            rel_scale,
            rel_proj,
            k_conv,
            attn_conv,
            w13,
            amax,
        });
    }
    Source {
        writer: w,
        layers,
        cross,
    }
}

#[test]
fn the_safetensors_binding_reads_local_and_global_layers() {
    let cfg = tiny();
    cfg.validate().unwrap();
    assert_eq!(cfg.sliding_window_pattern, [true, false, true]);
    let src = write_tiny(&cfg);
    let mut shards = src.writer.shards(None);
    let hw = Inkling2HostWeights::from_safetensors(&cfg, &mut shards).unwrap();
    check_shapes(&cfg, &hw).unwrap();
    let (h, taps) = (cfg.hidden, cfg.conv_taps);
    let kvw = cfg.num_kv_heads * HEAD_DIM;
    for (i, (l, s)) in hw.layers.iter().zip(&src.layers).enumerate() {
        assert_eq!(s.local, cfg.local(i));
        // The input norms and the residual query: a local layer's one of
        // each serves q, k and v.
        assert_eq!(l.attn_norm, s.attn_norm, "layer {i}");
        match (&l.attn_query, &s.attn_query) {
            (Some(got), Some(q)) if s.local => {
                assert_eq!(q.len(), h);
                assert_eq!(*got, q.repeat(3));
            }
            (Some(got), Some(q)) => {
                assert_eq!(q.len(), 3 * h);
                assert_eq!(got, q);
            }
            (None, None) => assert_eq!(i, 0),
            _ => panic!("layer {i}: attn_query"),
        }
        // K's convolution: a local layer's fixed [kv_width, 1, taps]
        // transposed to [taps, kv_width] and no projected taps; a global
        // layer's static_w as stored with its projection.
        assert_eq!(l.k_taps.is_none(), s.local, "layer {i}");
        assert_eq!(l.v_taps.is_none(), s.local, "layer {i}");
        if s.local {
            for t in 0..taps {
                for c in 0..kvw {
                    assert_eq!(l.k_conv[t * kvw + c], s.k_conv[c * taps + t]);
                }
            }
        } else {
            assert_eq!(l.k_conv, s.k_conv);
        }
        for t in 0..taps {
            for c in 0..h {
                assert_eq!(l.attn_conv[t * h + c], s.attn_conv[c * taps + t]);
            }
        }
        // The relative path as stored: wr_du, rel_l2_clip_scale, and a
        // projection the window wide on a local layer, rel_extent on a
        // global one.
        assert_eq!(l.wr, HostProj::Bf16(s.wr.clone()));
        assert_eq!(l.rel_scale, s.rel_scale);
        assert_eq!(l.rel_proj, s.rel_proj);
        assert_eq!(
            l.rel_proj.len(),
            cfg.rel_dim
                * if s.local {
                    cfg.sliding_window
                } else {
                    cfg.rel_distances
                }
        );
        // w13 interleaves its rows (gate the even, up the odd,
        // graph/experts.rs split_gate_up); each expert's outer scale is
        // amax / denominator, nothing more.
        let f = cfg.expert_ffn;
        let per = 2 * f * h / 2;
        let row = h / 2;
        for (x, (g, u)) in l.gate_bank.iter().zip(&l.up_bank).enumerate() {
            let words = |m: &Nvfp4HostMatrix| -> Vec<u8> {
                m.packed().iter().flat_map(|w| w.to_le_bytes()).collect()
            };
            let bytes = &s.w13[x * per..(x + 1) * per];
            let rows_of = |parity: usize| -> Vec<u8> {
                (parity..2 * f)
                    .step_by(2)
                    .flat_map(|r| bytes[r * row..(r + 1) * row].iter().copied())
                    .collect()
            };
            assert_eq!(words(g), rows_of(0));
            assert_eq!(words(u), rows_of(1));
            assert_ne!(words(g), bytes[..per / 2], "not the first half");
            let gs = (f64::from(s.amax[x]) / f64::from(DEN)) as f32;
            assert_eq!(g.global_scale(), gs);
            assert_eq!(u.global_scale(), gs);
            assert!((0.01..=0.02).contains(&gs), "{gs}");
        }
        assert_eq!(l.router_bias.is_some(), i == 1);
        // Loop layers take cross-pass query rows 2 (i - start) and the next
        // (attn, mlp) and two kv rows (k, v).
        assert_eq!(l.messages.is_some(), cfg.loop_layer(i));
        if let Some((q, _)) = &l.messages {
            let row = 2 * (i - cfg.loop_start);
            assert_eq!(q[..h], src.cross.0[row * h..(row + 1) * h]);
            assert_eq!(q[h..3 * h], src.cross.1[row * h..(row + 2) * h]);
            assert_eq!(q[3 * h..], src.cross.0[(row + 1) * h..(row + 2) * h]);
        }
    }
    // One expert's scale exactly: amax 30 over the denominator 2688.
    let one = src
        .writer
        .with("model.llm.layers.1.mlp.experts.w2_weight_amax", |e| {
            let mut v = 30.0_f32.to_le_bytes().to_vec();
            v.extend_from_slice(&e.3[4..]);
            e.3 = v;
        });
    let hw1 = Inkling2HostWeights::from_safetensors(&cfg, &mut one.shards(None)).unwrap();
    assert_eq!(
        hw1.layers[1].down_bank[0].global_scale(),
        (30.0_f64 / 2688.0) as f32
    );
}

#[test]
fn the_safetensors_binding_refuses_by_name() {
    let cfg = tiny();
    let src = write_tiny(&cfg);
    let w = &src.writer;
    // A missing tensor and one of another dtype.
    let mut short = w.shards(Some("model.llm.layers.2.mlp_norm.weight"));
    let e = format!(
        "{:?}",
        Inkling2HostWeights::from_safetensors(&cfg, &mut short).unwrap_err()
    );
    assert!(e.contains("layers.2.mlp_norm.weight is missing"), "{e}");
    let e = w
        .with("model.llm.norm.weight", |t| {
            t.1 = "U8";
            t.2 = vec![t.3.len()];
        })
        .refusal(&cfg);
    assert!(e.contains("model.llm.norm.weight: U8"), "{e}");
    // A local layer named as a global one, and a global as a local one.
    let e = w
        .with("model.llm.layers.0.attn_norm.weight", |t| {
            t.0 = String::from("model.llm.layers.0.q_input_norm.weight");
        })
        .refusal(&cfg);
    assert!(e.contains("layers.0.attn_norm.weight is missing"), "{e}");
    let e = w
        .with("model.llm.layers.1.attn.k_sconv.static_w", |t| {
            t.0 = String::from("model.llm.layers.1.attn.k_sconv.weight");
        })
        .refusal(&cfg);
    assert!(
        e.contains("layers.1.attn.k_sconv.static_w is missing"),
        "{e}"
    );
    // A local layer's [3, hidden] query, and its relative projection at
    // rel_extent instead of the window.
    let e = w
        .with("model.llm.attn_res.attn_queries.1", |t| {
            t.2 = vec![3, cfg.hidden];
            t.3 = t.3.repeat(3);
        })
        .refusal(&cfg);
    assert!(e.contains("attn_res.attn_queries.1: F32 [3, 64]"), "{e}");
    let e = w
        .with("model.llm.layers.0.attn.rel_logits_proj.proj", |t| {
            t.2 = vec![cfg.rel_dim, cfg.rel_distances];
            t.3 = t.3.repeat(2);
        })
        .refusal(&cfg);
    assert!(
        e.contains("rel_logits_proj.proj: F32 [3, 4], expected F32 [3, 2]"),
        "{e}"
    );
    // A missing rel_l2_clip_scale.
    let mut short = w.shards(Some("model.llm.layers.1.attn.rel_l2_clip_scale"));
    let e = format!(
        "{:?}",
        Inkling2HostWeights::from_safetensors(&cfg, &mut short).unwrap_err()
    );
    assert!(e.contains("rel_l2_clip_scale is missing"), "{e}");
    // An outer scale denominator of 0, below 0, NaN or infinite, and an amax
    // that is NaN or negative.
    let den = "model.llm.layers.1.mlp.experts.w13_weight_outer_scale_denominator";
    for bad in [0.0_f32, -2688.0, f32::NAN, f32::INFINITY] {
        let e = w
            .with(den, |t| t.3 = bad.to_le_bytes().to_vec())
            .refusal(&cfg);
        assert!(
            e.contains("w13_weight_outer_scale_denominator: not finite and positive"),
            "{bad}: {e}"
        );
    }
    let amax = "model.llm.layers.2.mlp.experts.w2_weight_amax";
    for bad in [f32::NAN, -1.0] {
        let e = w
            .with(amax, |t| t.3[4..8].copy_from_slice(&bad.to_le_bytes()))
            .refusal(&cfg);
        assert!(e.contains("w2_weight_amax[1]: not finite"), "{bad}: {e}");
    }
}

/// The tiny checkpoint's engine against the reference engine for six
/// tokens (its own greedy tokens fed back on the device), within 1e-4 on
/// every logit with the reference attending over the device's caches, and
/// the K and V rows the caches quantize within 1e-4. Skips on a host
/// without CUDA.
#[test]
fn a_looped_engine_from_safetensors_matches_the_reference() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let cfg = tiny();
    let src = write_tiny(&cfg);
    let hw = Inkling2HostWeights::from_safetensors(&cfg, &mut src.writer.shards(None)).unwrap();
    {
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kernels = Rc::new(EngineKernels::load(&ctx).unwrap());
        let mut gpu = Inkling2CudaEngine::load_from_safetensors(
            &ctx,
            kernels,
            &cfg,
            &mut src.writer.shards(None),
        )
        .unwrap();
        gpu.enable_trace(&ctx).unwrap();
        let mut cpu = Inkling2RefEngine::new(&cfg, &hw).unwrap();
        let mut token = 5;
        let mut seen = Vec::new();
        for step in 0..6 {
            let out = if step == 0 {
                gpu.step_token(&s, token).unwrap()
            } else {
                gpu.step_previous(&s).unwrap()
            };
            let traced = gpu.traced_kv(&s).unwrap();
            let caches = gpu.caches(&s).unwrap();
            let ((want, id, _), sync) = cpu.step_synced(token, Some(&caches)).unwrap();
            assert_eq!(out.token, id, "step {step}");
            let err = out
                .logits
                .iter()
                .zip(&want)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
                .fold(0.0, f64::max);
            assert!(err <= 1e-4, "step {step}: logits max_abs {err:e}");
            for ((gk, gv), (rk, rv)) in traced.iter().zip(&sync.kv) {
                for (a, b) in gk.iter().chain(gv).zip(rk.iter().chain(rv)) {
                    assert!((a - b).abs() <= 1e-4, "step {step}: K/V {a} vs {b}");
                }
            }
            seen.push(out.token);
            token = id;
        }
        assert_eq!(gpu.position(), 6);
        eprintln!("tiny looped engine tokens {seen:?}");
    }
}
