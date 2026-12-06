//! The Phase 6 turbo engine against its `f64` reference: fused attention
//! projections (the BF16 and the `q8_0` checkpoints' groupings), relaid-out
//! low-bit experts, the stacked controller gates, and one persistent CUDA
//! graph replayed at every position, bit for bit as the eager turbo step.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    reason = "test fixtures over small constant shapes"
)]

use super::p5::{LowBitHostMatrix, LowBits};
use super::{Q8HostMatrix, bf16_to_f32, engine, engine_ref};

/// Low-bit expert banks for every layer of `cfg`, as the synthetic NVFP4
/// banks are drawn (gate and up gain 2.5, down 1.5): the loop's layers
/// `q3`, the rest `q2` (the hybrid scheme's split).
fn lowbit_layers(cfg: &engine::Inkling2ArchConfig, hw: &mut engine::Inkling2HostWeights) {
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

/// The turbo engine on the small test model (6 layers, the loop twice: 8
/// visits), once over the synthetic weights (q8 `wq`, `wk`, `wv`, BF16
/// gate, relative and sink rows: two fused groups) with q4 global caches,
/// once with the gate and relative rows `q8_0` too and `q8_0` global
/// caches. ONE persistent graph replayed for 16 steps autoregressively
/// against the `f64` reference adopting the device's caches: every token
/// equal, every K/V row within 1e-4 and every logit within 1e-5 of the largest; a second engine stepping
/// eagerly matches the graph bit for bit. Skips on a host without CUDA.
#[test]
fn turbo_engine_replays_one_persistent_graph_against_the_reference() {
    use engine::{
        EngineKernels, EngineOptions, Inkling2ArchConfig, Inkling2CudaEngine,
        Inkling2DeviceWeights, Inkling2HostWeights, KvPrecision,
    };
    use engine_ref::Inkling2RefEngine;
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
    for (q8_attn, kv) in [(false, KvPrecision::Q4), (true, KvPrecision::Q8)] {
        let mut hw = Inkling2HostWeights::synthetic(&cfg, 0x5eed_0006).unwrap();
        lowbit_layers(&cfg, &mut hw);
        if q8_attn {
            q8_attention(&mut hw);
        }
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kernels = Rc::new(EngineKernels::load_turbo(&ctx).unwrap());
        let k6 = kernels.k6.as_ref().unwrap();
        let weights =
            Rc::new(Inkling2DeviceWeights::upload_turbo(&ctx, k6, &cfg, &hw, true).unwrap());
        assert!(weights.is_turbo());
        // The turbo form runs the cursor mode only, and Phase 5's kernels
        // alone cannot run it.
        assert!(
            Inkling2CudaEngine::with_options(
                &ctx,
                Rc::clone(&kernels),
                &cfg,
                Rc::clone(&weights),
                EngineOptions::p4(),
            )
            .is_err()
        );
        assert!(
            Inkling2CudaEngine::with_options(
                &ctx,
                Rc::new(EngineKernels::load(&ctx).unwrap()),
                &cfg,
                Rc::clone(&weights),
                EngineOptions::persistent(kv, 3),
            )
            .is_err()
        );
        let opts = EngineOptions::persistent(kv, 3);
        let mut gpu = Inkling2CudaEngine::with_options(
            &ctx,
            Rc::clone(&kernels),
            &cfg,
            Rc::clone(&weights),
            opts,
        )
        .unwrap();
        gpu.enable_trace(&ctx).unwrap();
        let graph = gpu.capture_persistent(&s).unwrap();
        let mut eager =
            Inkling2CudaEngine::with_options(&ctx, Rc::clone(&kernels), &cfg, weights, opts)
                .unwrap();
        let mut cpu = Inkling2RefEngine::with_global_kv(&cfg, &hw, kv).unwrap();
        let (mut token, mut seen) = (17_u32, Vec::new());
        let (mut graph_vs_eager, mut worst) = (0, 0.0_f64);
        for step in 0..16 {
            let out = gpu.step_persistent(&s, &graph, token, true).unwrap();
            let by_eager = eager.step_eager(&s, token, true).unwrap();
            graph_vs_eager += usize::from(
                out.token != by_eager.token
                    || out
                        .logits
                        .iter()
                        .zip(&by_eager.logits)
                        .any(|(a, b)| a.to_bits() != b.to_bits()),
            );
            let traced = gpu.traced_kv(&s).unwrap();
            let caches = gpu.caches_any(&s).unwrap();
            let ((want, id, _), sync) = cpu.step_adopting(token, Some(&caches)).unwrap();
            assert_eq!(out.token, id, "q8 attention {q8_attn}, step {step}");
            let err = out
                .logits
                .iter()
                .zip(&want)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
                .fold(0.0, f64::max);
            worst = worst.max(err);
            let top = want.iter().fold(0.0_f64, |m, v| m.max(f64::from(*v).abs()));
            // f32 rounding scales with the logits (about 20 here): within
            // 1e-5 of the largest (Phase 5's engine, 8.3e-5 at most, is in
            // the same class).
            assert!(
                err <= 1e-5 * (1.0 + top),
                "step {step}: logits max_abs {err:e} (largest {top})"
            );
            for ((gk, gv), (rk, rv)) in traced.iter().zip(&sync.kv) {
                for (a, b) in gk.iter().chain(gv).zip(rk.iter().chain(rv)) {
                    assert!((a - b).abs() <= 1e-4, "step {step}: K/V {a} vs {b}");
                }
            }
            seen.push(out.token);
            token = id;
        }
        assert_eq!(graph_vs_eager, 0, "graph against eager");
        assert_eq!(gpu.position(), 16);
        let distinct = seen.iter().collect::<std::collections::BTreeSet<_>>().len();
        assert!(distinct > 1, "a degenerate decode: {seen:?}");
        eprintln!(
            "turbo engine (q8 attention {q8_attn}) tokens {seen:?} ({distinct} distinct), \
             logits within {worst:e}, one graph"
        );
        drop((gpu, eager, graph, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}
