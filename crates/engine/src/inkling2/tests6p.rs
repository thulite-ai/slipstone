//! The Phase 6 prefill kernels on the device: the module's form (its
//! entries, ISA, target and exponentials, the decode texts untouched), the
//! tiled GEMMs against `f64` dot products, and the batched prefill of the
//! turbo engine against the same prompt stepped token by token.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "test fixtures over small constant shapes"
)]

use super::p5::{LowBitHostMatrix, LowBits};
use super::{
    Bf16Matrix, DeviceSlice, INKLING2_P6_PTX, INKLING2_P6P_PTX, Inkling2P6pKernels, P6P_ENTRIES,
    Q8HostMatrix, Q8Matrix, bf16_to_f32, engine, f32_to_bf16,
};

fn hex(bytes: &[u8]) -> String {
    use core::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// The module's form: its 23 entries, ISA 7.8 for `sm_80`, the base-2
/// exponential its only approximate instruction; and the decode step's
/// Phase 6 text exactly as the turbo commit left it (the prefill is a
/// module of its own).
#[test]
fn p6p_ptx_is_isa_7_8_sm_80_with_only_ex2_approx() {
    let text = INKLING2_P6P_PTX.text();
    assert!(text.contains("\n.version 7.8\n.target sm_80\n.address_size 64\n"));
    assert_eq!(text.matches(".visible .entry ").count(), P6P_ENTRIES.len());
    for l in text.lines().filter(|l| !l.trim_start().starts_with("//")) {
        if l.contains(".approx") {
            assert!(l.contains("ex2.approx.ftz.f32"), "{l}");
        }
    }
    let p6 = INKLING2_P6_PTX.text();
    assert_eq!(p6.len(), 217_915);
    assert_eq!(
        hex(&crate::sha256::sha256(p6.as_bytes())),
        "b81f429db5e3ad3830f5ee4452f93995ddc2cc918970925b279ea90a28d8c3bf"
    );
}

/// The tiled GEMMs (`q8_0` and BF16) against `f64` dot products of the
/// dequantized weights: rows past a tile, tokens past a tile, strided and
/// offset inputs and outputs. Skips on a host without CUDA.
#[test]
fn p6p_gemms_match_f64_dot_products() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    {
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kp = Inkling2P6pKernels::load(&ctx).unwrap();
        let mut n = engine::Noise(0x6e33_0001);
        let (rows, k, ntok) = (300, 256, 70);
        let (x_ts, x_off, y_ts, y_off) = (k + 8, 4, rows + 13, 5);
        let x: Vec<f32> = n.vec(ntok * x_ts, 1.0);
        let xd = DeviceSlice::upload(&ctx, &x).unwrap();
        let w = n.dense(rows, k, 2.0);
        let q8 = Q8HostMatrix::quantize(rows, k, &w).unwrap();
        let wq: Vec<f64> = q8.dequantize();
        let bits: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
        let wb: Vec<f64> = bits.iter().map(|&b| f64::from(bf16_to_f32(b))).collect();
        let dq = Q8Matrix::upload(&ctx, &q8).unwrap();
        let db = Bf16Matrix::upload(&ctx, rows, k, &bits).unwrap();
        for (fmt, want_w) in [("q8", &wq), ("bf16", &wb)] {
            let (row0, nrows) = (17, rows - 17);
            let y = DeviceSlice::<f32>::zeroed(&ctx, ntok * y_ts).unwrap();
            if fmt == "q8" {
                kp.gemm(
                    &s,
                    &dq,
                    (row0, nrows),
                    (&xd, x_ts, x_off),
                    (&y, y_ts, y_off),
                    ntok,
                )
            } else {
                kp.gemm(
                    &s,
                    &db,
                    (row0, nrows),
                    (&xd, x_ts, x_off),
                    (&y, y_ts, y_off),
                    ntok,
                )
            }
            .unwrap();
            let got = y.read_on(&s).unwrap();
            let mut worst = 0.0_f64;
            for t in 0..ntok {
                for r in 0..nrows {
                    let want: f64 = (0..k)
                        .map(|c| want_w[(row0 + r) * k + c] * f64::from(x[t * x_ts + x_off + c]))
                        .sum();
                    let g = f64::from(got[t * y_ts + y_off + r]);
                    worst = worst.max((g - want).abs() / (1.0 + want.abs()));
                }
                // Outside the written rows the output stays zero.
                assert!(got[t * y_ts..t * y_ts + y_off].iter().all(|&v| v == 0.0));
            }
            eprintln!("gemm {fmt}: max scaled error {worst:e}");
            assert!(worst < 1e-5, "gemm {fmt}: {worst:e}");
        }
        // A tile past the matrix, a stride not a multiple of 4: refused.
        let y = DeviceSlice::<f32>::zeroed(&ctx, ntok * y_ts).unwrap();
        assert!(
            kp.gemm(&s, &dq, (0, rows + 1), (&xd, x_ts, 0), (&y, y_ts, 0), ntok)
                .is_err()
        );
        assert!(
            kp.gemm(&s, &dq, (0, rows), (&xd, x_ts + 1, 0), (&y, y_ts, 0), ntok)
                .is_err()
        );
        assert!(
            kp.gemm(&s, &dq, (0, rows), (&xd, x_ts, 0), (&y, y_ts, 0), ntok + 1)
                .is_err()
        );
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// Low-bit expert banks for every layer (as `tests_engine6` draws them).
pub(super) fn lowbit_layers(
    cfg: &engine::Inkling2ArchConfig,
    hw: &mut engine::Inkling2HostWeights,
) {
    let (f, h) = (cfg.expert_ffn, cfg.hidden);
    let mut n = engine::Noise(0x0005_10b1);
    for (l, layer) in hw.layers.iter_mut().enumerate() {
        let bits = if cfg.loop_layer(l) {
            LowBits::Q3
        } else {
            LowBits::Q2
        };
        let (mut w13, mut w2) = (Vec::new(), Vec::new());
        for _ in 0..cfg.num_experts {
            let mut gate_up = n.dense(f, h, 2.5);
            gate_up.extend(n.dense(f, h, 2.5));
            w13.push(LowBitHostMatrix::quantize_rtn(bits, 2 * f, h, &gate_up).unwrap());
            w2.push(LowBitHostMatrix::quantize_rtn(bits, h, f, &n.dense(h, f, 1.5)).unwrap());
        }
        layer.lowbit = Some(engine::LowBitLayerHost::stack(&w13, &w2).unwrap());
    }
}

/// `gate_attn` and `wr_du` as `q8_0` (as `--attn-quant q8` writes them).
fn q8_attention(hw: &mut engine::Inkling2HostWeights) {
    for l in &mut hw.layers {
        for p in [&mut l.w_gate, &mut l.wr] {
            if let engine::HostProj::Bf16(m) = p {
                let w: Vec<f32> = m.bits.iter().map(|&b| bf16_to_f32(b)).collect();
                *p = engine::HostProj::Q8(Q8HostMatrix::quantize(m.rows, m.k, &w).unwrap());
            }
        }
    }
}

fn max_err(a: &[f32], b: &[f32]) -> (f64, f64) {
    let err = a
        .iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
        .fold(0.0, f64::max);
    let top = b.iter().fold(0.0_f64, |m, v| m.max(f64::from(*v).abs()));
    (err, top)
}

/// The turbo engine's batched prefill (5 tokens a step: two steps by the
/// captured prefill graph, then a 3-token step eagerly) against the same
/// 13-token prompt stepped token by token by a turbo engine without it, on
/// the small test model (window 4, so the batch spans the window; the loop's
/// gated inputs; dynamic convolutions): the last token's choice equal and
/// its logits within 1e-3 of the largest; an eager prefill bit for bit the
/// graph's; then 6 decode steps on both (the states and caches the prefill
/// left), a second 7-token prompt prefilled mid-sequence, and 4 more
/// steps, every choice equal and every logit row within 1e-3. Both the BF16
/// and the `q8_0` attention groupings, q4 and `q8_0` global caches, by Phase
/// 6's f32 prefill; Phase 10's tensor-core prefill's graph bit for bit its
/// eager launches. No live allocation after. Skips on a host without CUDA.
#[test]
fn batched_prefill_matches_the_turbo_decode_steps() {
    use engine::{
        EngineKernels, EngineOptions, Inkling2ArchConfig, Inkling2CudaEngine,
        Inkling2DeviceWeights, Inkling2HostWeights, KvPrecision,
    };
    use std::rc::Rc;
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let cfg = Inkling2ArchConfig::gate_model();
    let mut noise = engine::Noise(0x9f1e_0006);
    let mut prompt = |len: usize| -> Vec<u32> {
        (0..len)
            .map(|_| (noise.next_u64() % cfg.vocab_size as u64) as u32)
            .collect()
    };
    let (first, second) = (prompt(13), prompt(7));
    // Phase 6's f32 prefill (Phase 10's module off), then Phase 10's
    // tensor-core prefill: its graph bit for bit its eager launches and its
    // logits finite (the small test model's drawn weights grow its f16 roundings
    // to the largest logit's size within the plan's visits: the decode
    // comparison is the f32 prefill's; tests7 checks the tensor-core
    // prefill's first visit against the decode steps').
    for (q8_attn, kv, tc) in [
        (false, KvPrecision::Q4, false),
        (true, KvPrecision::Q8, false),
        (false, KvPrecision::Q4, true),
        (true, KvPrecision::Q8, true),
    ] {
        let mut hw = Inkling2HostWeights::synthetic(&cfg, 0x5eed_0006).unwrap();
        lowbit_layers(&cfg, &mut hw);
        if q8_attn {
            q8_attention(&mut hw);
        }
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let mut loaded = EngineKernels::load_turbo(&ctx).unwrap();
        assert!(loaded.k10.is_some());
        if !tc {
            loaded.k10 = None;
        }
        let kernels = Rc::new(loaded);
        let k6 = kernels.k6.as_ref().unwrap();
        let weights =
            Rc::new(Inkling2DeviceWeights::upload_turbo(&ctx, k6, &cfg, &hw, true).unwrap());
        let base = EngineOptions::persistent(kv, 3);
        let opts = base.with_prefill(5);
        // The prefill needs the turbo plan and its kernels.
        assert!(
            Inkling2CudaEngine::with_options(
                &ctx,
                Rc::new(EngineKernels::load(&ctx).unwrap()),
                &cfg,
                Rc::clone(&weights),
                opts,
            )
            .is_err()
        );
        let new = |o| {
            Inkling2CudaEngine::with_options(
                &ctx,
                Rc::clone(&kernels),
                &cfg,
                Rc::clone(&weights),
                o,
            )
            .unwrap()
        };
        let (mut fast, mut eager_fast, mut slow) = (new(opts), new(opts), new(base));
        assert_eq!(fast.prefill_tokens(), 5);
        assert_eq!(slow.prefill_tokens(), 0);
        assert!(slow.prefill(&s, None, &first, true).is_err());
        let pgraph = fast.capture_prefill(&s).unwrap();
        let fgraph = fast.capture_persistent(&s).unwrap();
        let sgraph = slow.capture_persistent(&s).unwrap();
        let by_batch = fast.prefill(&s, Some(&pgraph), &first, true).unwrap();
        let by_eager = eager_fast.prefill(&s, None, &first, true).unwrap();
        assert_eq!(by_batch.token, by_eager.token);
        assert!(
            by_batch
                .logits
                .iter()
                .zip(&by_eager.logits)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "the prefill graph against its eager launches"
        );
        assert!(by_batch.logits.iter().all(|v| v.is_finite()));
        if tc {
            drop((
                fast, eager_fast, slow, pgraph, fgraph, sgraph, weights, kernels, s, ctx,
            ));
            continue;
        }
        let mut by_steps = None;
        for &t in &first {
            by_steps = Some(slow.step_persistent(&s, &sgraph, t, true).unwrap());
        }
        let by_steps = by_steps.unwrap();
        assert_eq!(fast.position(), first.len());
        assert_eq!(slow.position(), first.len());
        let (err, top) = max_err(&by_batch.logits, &by_steps.logits);
        eprintln!("q8 attention {q8_attn}: prefill logits within {err:e} (largest {top})");
        assert_eq!(by_batch.token, by_steps.token);
        assert!(err <= 1e-3 * (1.0 + top), "prefill: {err:e}");
        let mut worst = err;
        let (mut tf, mut ts) = (by_batch.token, by_steps.token);
        let decode = |fast: &mut Inkling2CudaEngine,
                      slow: &mut Inkling2CudaEngine,
                      steps: usize,
                      tf: &mut u32,
                      ts: &mut u32| {
            let mut worst = 0.0_f64;
            for step in 0..steps {
                let a = fast.step_persistent(&s, &fgraph, *tf, true).unwrap();
                let b = slow.step_persistent(&s, &sgraph, *ts, true).unwrap();
                let (err, top) = max_err(&a.logits, &b.logits);
                assert_eq!(a.token, b.token, "decode step {step}");
                assert!(err <= 1e-3 * (1.0 + top), "decode step {step}: {err:e}");
                worst = worst.max(err);
                (*tf, *ts) = (a.token, b.token);
            }
            worst
        };
        worst = worst.max(decode(&mut fast, &mut slow, 6, &mut tf, &mut ts));
        // A second prompt mid-sequence: one full step by the graph, then 2
        // tokens eagerly.
        let a = fast.prefill(&s, Some(&pgraph), &second, true).unwrap();
        let mut b = None;
        for &t in &second {
            b = Some(slow.step_persistent(&s, &sgraph, t, true).unwrap());
        }
        let b = b.unwrap();
        let (err, top) = max_err(&a.logits, &b.logits);
        assert_eq!(a.token, b.token);
        assert!(err <= 1e-3 * (1.0 + top), "second prefill: {err:e}");
        worst = worst.max(err);
        (tf, ts) = (a.token, b.token);
        worst = worst.max(decode(&mut fast, &mut slow, 4, &mut tf, &mut ts));
        assert_eq!(fast.position(), slow.position());
        eprintln!("q8 attention {q8_attn}: prefill and decode within {worst:e}");
        drop((
            fast, eager_fast, slow, pgraph, fgraph, sgraph, weights, kernels, s, ctx,
        ));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}
