//! The Phase 5 engine against its `f64` reference: low-bit expert banks,
//! q4 global caches, the embedding in host memory, and one persistent CUDA
//! graph replayed at every position.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "test fixtures over small constant shapes"
)]

use super::p5::{LowBitHostMatrix, LowBits};
use super::{engine, engine_ref};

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

/// The Phase 5 engine on the small test model (6 layers, the loop twice: 8
/// visits): `q3` and `q2` expert banks, q4 global caches, the embedding in
/// host memory (each step uploads one row), the position from the 8-byte
/// cursor. ONE persistent graph is captured and replayed for 16 steps
/// autoregressively against the `f64` reference adopting the device's
/// caches: every token equal, every logit and K/V row within 1e-4. A
/// second engine on the same weights steps eagerly and must match the
/// graph bit for bit. Skips on a host without CUDA.
#[test]
fn p5_engine_replays_one_persistent_graph_against_the_reference() {
    use engine::{
        EngineKernels, EngineOptions, HostCaches, Inkling2ArchConfig, Inkling2CudaEngine,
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
    let mut hw = Inkling2HostWeights::synthetic(&cfg, 0x5eed_0005).unwrap();
    lowbit_layers(&cfg, &mut hw);
    {
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kernels = Rc::new(EngineKernels::load(&ctx).unwrap());
        let weights = Rc::new(Inkling2DeviceWeights::upload_as(&ctx, &cfg, &hw, true).unwrap());
        let opts = EngineOptions::persistent(KvPrecision::Q4, 3);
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
            Inkling2CudaEngine::with_options(&ctx, kernels, &cfg, weights, opts).unwrap();
        let mut cpu = Inkling2RefEngine::with_global_kv(&cfg, &hw, KvPrecision::Q4).unwrap();
        let (mut token, mut seen, mut q4_visits) = (17_u32, Vec::new(), 0);
        let mut graph_vs_eager = 0;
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
            q4_visits = caches
                .iter()
                .filter(|c| matches!(c, HostCaches::Q4(..)))
                .count();
            let ((want, id, _), sync) = cpu.step_adopting(token, Some(&caches)).unwrap();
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
        assert_eq!(graph_vs_eager, 0, "graph against eager");
        assert_eq!(
            q4_visits, 4,
            "the small test model's global visits keep q4 caches"
        );
        assert_eq!(gpu.position(), 16);
        let distinct = seen.iter().collect::<std::collections::BTreeSet<_>>().len();
        assert!(distinct > 1, "a degenerate decode: {seen:?}");
        eprintln!("P5 engine tokens {seen:?} ({distinct} distinct), one graph");
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}
