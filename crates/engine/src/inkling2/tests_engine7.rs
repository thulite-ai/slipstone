//! The batched verification against the decode steps on the small test model
//! (low-bit experts, the turbo plan, the cursor mode): every verified row's
//! logits and greedy token bit for bit the decode step's for that token,
//! and after a commit of the first `m` rows every later step (verified or
//! decoded) bit for bit a run that decoded only those `m`; the sliding
//! rings hold a window and a batch; the experts' kernels switched between
//! commits; the refusals. And, when `SLIPSTONE_TEST_INKLING_DIR` and
//! `SLIPSTONE_TEST_DSPARK_GGUF` name the real model and drafter, a Rust prompt decoded
//! greedily, shadowed and speculatively (fixed and adaptive lengths): every
//! token the same, and the drafter's acceptance above a floor a broken
//! drafter cannot reach; the shortlist selector against the whole
//! vocabulary's; the drafter's checkpoints; structured answers (a one-field
//! reply schema and a multi-field one, with thinking) decoded
//! speculatively under their guide, every token the reference's picks
//! over every step's logits. Skips on a host without CUDA.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "test fixtures over small constant shapes"
)]

use std::rc::Rc;

use super::super::super::super::super::engine::Noise;
use super::super::super::super::super::p7::MAX_BATCH_ROWS;
use super::super::super::super::super::tests6p::lowbit_layers;
use super::super::super::super::{
    EngineKernels, EngineOptions, Inkling2ArchConfig, Inkling2CudaEngine, Inkling2DeviceWeights,
    Inkling2HostWeights, KvPrecision,
};
use super::Verifier;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn verify_is_the_decode_steps_bit_for_bit() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let cfg = Inkling2ArchConfig::gate_model();
    let mut noise = Noise(0x0007_0e07);
    let mut draw = |n: usize| -> Vec<u32> {
        (0..n)
            .map(|_| (noise.next_u64() % cfg.vocab_size as u64) as u32)
            .collect()
    };
    let prompt = draw(11);
    // The tokens stepped after the prompt: arbitrary (not greedy), so a
    // row's logits depend on every earlier row's.
    let xs = draw(20);
    // Phase 8's experts and commit (the default) and Phase 7's.
    for (host_embedding, p7) in [(true, false), (false, false), (false, true)] {
        let mut hw = Inkling2HostWeights::synthetic(&cfg, 0x5eed_0e07).unwrap();
        lowbit_layers(&cfg, &mut hw);
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kernels = Rc::new(EngineKernels::load_speculative(&ctx).unwrap());
        let k6 = kernels.k6.as_ref().unwrap();
        let weights = Rc::new(
            Inkling2DeviceWeights::upload_turbo(&ctx, k6, &cfg, &hw, host_embedding).unwrap(),
        );
        let base = EngineOptions::persistent(KvPrecision::Q4, 3);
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
        // Too short a prefill step: its rings would not hold a batch.
        let short = new(base.with_prefill(MAX_BATCH_ROWS - 1));
        assert!(Verifier::new(&ctx, &short).is_err());
        drop(short);
        assert!(Verifier::new(&ctx, &new(base)).is_err());
        let mut e = new(base.with_prefill(MAX_BATCH_ROWS));
        // Every ring holds its window and a batch, so a batch never
        // overwrites a position one of its own rows attends.
        let mut rings = 0;
        for v in &e.visits {
            if v.window > 0 {
                assert!(v.capacity >= v.window + MAX_BATCH_ROWS);
                rings += 1;
            }
        }
        assert!(rings > 0);
        let mut ver = Verifier::new(&ctx, &e).unwrap();
        ver.use_p7_experts(p7);
        assert_eq!(ver.runs_p8_experts(&e), !p7);
        let graph = e.capture_persistent(&s).unwrap();
        let head = e.weights.head_rows;

        // The reference: the prompt, then every token of xs stepped.
        e.prefill(&s, None, &prompt, false).unwrap();
        let p0 = e.position();
        let mut want = Vec::new();
        for &x in &xs {
            want.push(e.step_persistent(&s, &graph, x, true).unwrap());
        }

        // Rounds of (rows verified, rows kept, by the graph): every row a
        // decode step's, every commit as those steps leave the engine.
        e.reset(&s).unwrap();
        e.prefill(&s, None, &prompt, false).unwrap();
        assert_eq!(e.position(), p0);
        let mut at = 0;
        for (n, m, by_graph) in [
            (8, 3, true),
            (5, 5, false),
            (1, 1, true),
            (3, 1, true),
            (8, 2, true),
        ] {
            let ids = &xs[at..at + n];
            let best = ver.verify(&e, &s, ids, by_graph).unwrap();
            let logits = ver.logits(&s).unwrap();
            for t in 0..n {
                assert_eq!(best[t], want[at + t].token, "row {t} of {n} at {at}");
                assert_eq!(
                    bits(&logits[t * head..(t + 1) * head]),
                    bits(&want[at + t].logits),
                    "logits row {t} of {n} at {at} (host embedding {host_embedding}, p7 {p7})"
                );
            }
            assert!(ver.verify(&e, &s, ids, by_graph).is_err());
            assert!(ver.commit(&mut e, &s, n + 1).is_err());
            assert!(ver.commit(&mut e, &s, 0).is_err());
            ver.commit(&mut e, &s, m).unwrap();
            at += m;
            assert_eq!(e.position(), p0 + at);
            assert!(ver.commit(&mut e, &s, 1).is_err());
        }
        // Decode steps after the commits continue the reference exactly.
        while at < xs.len() {
            let out = e.step_persistent(&s, &graph, xs[at], true).unwrap();
            assert_eq!(out.token, want[at].token);
            assert_eq!(bits(&out.logits), bits(&want[at].logits), "step {at}");
            at += 1;
        }
        assert!(ver.verify(&e, &s, &[], false).is_err());
        assert!(ver.verify(&e, &s, &xs[..=MAX_BATCH_ROWS], false).is_err());
        let past = u32::try_from(cfg.vocab_size).unwrap();
        assert!(ver.verify(&e, &s, &[past], false).is_err());
        eprintln!("verified rows bit for bit (host embedding {host_embedding}, p7 {p7})");
        drop((ver, e, graph, weights, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// One verifier through its life with the experts' kernels switched from
/// Phase 8's to Phase 7's and back between commits: every verified row and
/// every commit (its graph recaptured for the new choice) bit for bit the
/// decode steps, and the decode steps after the last commit too.
#[test]
fn switching_the_experts_keeps_the_commits_bit_for_bit() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let cfg = Inkling2ArchConfig::gate_model();
    let mut noise = Noise(0x0007_5e17);
    let mut draw = |n: usize| -> Vec<u32> {
        (0..n)
            .map(|_| (noise.next_u64() % cfg.vocab_size as u64) as u32)
            .collect()
    };
    let prompt = draw(9);
    let xs = draw(20);
    {
        let mut hw = Inkling2HostWeights::synthetic(&cfg, 0x5eed_5e17).unwrap();
        lowbit_layers(&cfg, &mut hw);
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kernels = Rc::new(EngineKernels::load_speculative(&ctx).unwrap());
        let k6 = kernels.k6.as_ref().unwrap();
        let weights =
            Rc::new(Inkling2DeviceWeights::upload_turbo(&ctx, k6, &cfg, &hw, false).unwrap());
        let opts = EngineOptions::persistent(KvPrecision::Q4, 3).with_prefill(MAX_BATCH_ROWS);
        let mut e = Inkling2CudaEngine::with_options(
            &ctx,
            Rc::clone(&kernels),
            &cfg,
            Rc::clone(&weights),
            opts,
        )
        .unwrap();
        let graph = e.capture_persistent(&s).unwrap();
        let head = e.weights.head_rows;
        e.prefill(&s, None, &prompt, false).unwrap();
        let p0 = e.position();
        let want: Vec<_> = xs
            .iter()
            .map(|&x| e.step_persistent(&s, &graph, x, true).unwrap())
            .collect();

        e.reset(&s).unwrap();
        e.prefill(&s, None, &prompt, false).unwrap();
        let mut ver = Verifier::new(&ctx, &e).unwrap();
        let mut at = 0;
        // (Phase 7's experts, rows verified, rows kept): each switch after
        // a commit by the other choice's graph.
        for (p7, n, m) in [
            (false, 8, 3),
            (true, 5, 2),
            (true, 4, 4),
            (false, 6, 3),
            (true, 3, 1),
            (false, 2, 2),
        ] {
            ver.use_p7_experts(p7);
            assert_eq!(ver.runs_p8_experts(&e), !p7);
            let ids = &xs[at..at + n];
            let best = ver.verify(&e, &s, ids, true).unwrap();
            let logits = ver.logits(&s).unwrap();
            for t in 0..n {
                assert_eq!(
                    best[t],
                    want[at + t].token,
                    "row {t} of {n} at {at}, p7 {p7}"
                );
                assert_eq!(
                    bits(&logits[t * head..(t + 1) * head]),
                    bits(&want[at + t].logits),
                    "logits row {t} of {n} at {at}, p7 {p7}"
                );
            }
            ver.commit(&mut e, &s, m).unwrap();
            at += m;
            assert_eq!(e.position(), p0 + at);
        }
        // A switch between a verification and its commit discards the
        // batch: the commit is refused, nothing moves, and the steps after
        // are the plain decode's.
        for p7 in [true, false] {
            ver.verify(&e, &s, &xs[at..at + 3], true).unwrap();
            ver.use_p7_experts(p7);
            let err = ver.commit(&mut e, &s, 2).unwrap_err();
            assert!(err.to_string().contains("of a batch of 0"), "{err}");
            assert_eq!(e.position(), p0 + at);
        }
        while at < xs.len() {
            let out = e.step_persistent(&s, &graph, xs[at], true).unwrap();
            assert_eq!(out.token, want[at].token);
            assert_eq!(bits(&out.logits), bits(&want[at].logits), "step {at}");
            at += 1;
        }
        drop((ver, e, graph, weights, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// A reset right after work still queued on the engine's non-blocking
/// stream (as a speculative run's last commit was; here replays of the
/// decode step, each writing every convolution state, none waited for):
/// the reset's zeros land after that work, so the decode from position 0
/// is bit for bit a fresh engine's.
#[test]
fn a_reset_waits_for_the_work_queued_on_its_stream() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let cfg = Inkling2ArchConfig::gate_model();
    let mut noise = Noise(0x0007_4e5e);
    let xs: Vec<u32> = (0..12)
        .map(|_| (noise.next_u64() % cfg.vocab_size as u64) as u32)
        .collect();
    {
        let mut hw = Inkling2HostWeights::synthetic(&cfg, 0x5eed_4e5e).unwrap();
        lowbit_layers(&cfg, &mut hw);
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kernels = Rc::new(EngineKernels::load_speculative(&ctx).unwrap());
        let k6 = kernels.k6.as_ref().unwrap();
        let weights =
            Rc::new(Inkling2DeviceWeights::upload_turbo(&ctx, k6, &cfg, &hw, false).unwrap());
        let mut e = Inkling2CudaEngine::with_options(
            &ctx,
            Rc::clone(&kernels),
            &cfg,
            Rc::clone(&weights),
            EngineOptions::persistent(KvPrecision::Q4, 3),
        )
        .unwrap();
        let graph = e.capture_persistent(&s).unwrap();
        let want: Vec<_> = xs
            .iter()
            .map(|&x| e.step_persistent(&s, &graph, x, true).unwrap())
            .collect();
        for round in 0..3 {
            for _ in 0..512 {
                graph.launch(&s).unwrap();
            }
            e.reset(&s).unwrap();
            for (i, &x) in xs.iter().enumerate() {
                let out = e.step_persistent(&s, &graph, x, true).unwrap();
                assert_eq!(out.token, want[i].token, "round {round} step {i}");
                assert_eq!(
                    bits(&out.logits),
                    bits(&want[i].logits),
                    "logits, round {round} step {i}"
                );
            }
        }
        drop((e, graph, weights, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// The real model and drafter, when `SLIPSTONE_TEST_INKLING_DIR` and
/// `SLIPSTONE_TEST_DSPARK_GGUF` name them: greedy, shadowed and speculative decoding
/// of one Rust prompt give the same tokens, and three-token drafts are
/// accepted at least a quarter of the time (MEASURED live: about half; a
/// drafter with a swapped or wrong tensor accepts next to none).
#[test]
fn speculation_on_the_real_model_is_greedy_and_accepts() {
    use super::super::super::super::super::GgufFile;
    use super::super::super::super::dspark::{DraftOptions, DsparkDrafter};
    use super::super::super::super::speculate::{DraftLen, shadow, speculate};
    use slipstone_text::api::Message;
    use slipstone_text::renderers::render_with_renderer;
    use slipstone_text::tokenizer::{TokenizerConfig, load_from_bytes_with_config};
    let (Some(dir), Some(gguf)) = (
        std::env::var_os("SLIPSTONE_TEST_INKLING_DIR"),
        std::env::var_os("SLIPSTONE_TEST_DSPARK_GGUF"),
    ) else {
        eprintln!("SLIPSTONE_TEST_INKLING_DIR or SLIPSTONE_TEST_DSPARK_GGUF unset: skipped");
        return;
    };
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let read = |n: &str| std::fs::read(dir.join(n)).unwrap();
    let config = read("config.json");
    let tc = TokenizerConfig {
        tokenizer_config_json: read("tokenizer_config.json"),
        generation_config_json: read("generation_config.json"),
        special_tokens_map_json: read("special_tokens_map.json"),
        config_json: config.clone(),
    };
    let tok = load_from_bytes_with_config(&read("tokenizer.json"), Some(&tc)).unwrap();
    let msg = Message {
        role: "user".to_owned(),
        content: "Write a concise Rust function is_prime(n: u64) -> bool without external crates."
            .to_owned(),
        ..Message::default()
    };
    let rendered = render_with_renderer("inkling2", &[msg], &[], None, false).unwrap();
    let prompt: Vec<u32> = tok
        .encode(&rendered, tok.add_bos())
        .iter()
        .map(|&i| u32::try_from(i).unwrap())
        .collect();
    let eos = |t: u32| tok.is_eos(i32::try_from(t).unwrap());
    let max = 160;
    let (cfg, _) =
        Inkling2ArchConfig::from_config_json(&String::from_utf8(config).unwrap(), 8192, 4).unwrap();
    {
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kernels = Rc::new(EngineKernels::load_speculative(&ctx).unwrap());
        let k6 = kernels.k6.as_ref().unwrap();
        let weights = Rc::new(
            Inkling2DeviceWeights::load_blackwell_turbo(&ctx, k6, &cfg, &dir, &mut |_| {}).unwrap(),
        );
        let mut e = Inkling2CudaEngine::with_options(
            &ctx,
            Rc::clone(&kernels),
            &cfg,
            Rc::clone(&weights),
            EngineOptions::persistent(KvPrecision::Q4, 16).with_prefill(256),
        )
        .unwrap();
        let graph = e.capture_persistent(&s).unwrap();
        let pgraph = e.capture_prefill(&s).unwrap();
        let mut file = GgufFile::open(std::path::Path::new(&gguf)).unwrap();
        let mut d = DsparkDrafter::load(
            &ctx,
            Rc::clone(&kernels),
            Rc::clone(&weights),
            &mut file,
            (8192, DraftOptions::default()),
        )
        .unwrap();
        let mut v = Verifier::new(&ctx, &e).unwrap();
        // Greedy decoding, one persistent step a token.
        e.reset(&s).unwrap();
        let mut next = e.prefill(&s, Some(&pgraph), &prompt, false).unwrap().token;
        let mut greedy = Vec::new();
        while greedy.len() < max {
            greedy.push(next);
            if eos(next) || greedy.len() == max {
                break;
            }
            next = e.step_persistent(&s, &graph, next, false).unwrap().token;
        }
        let sh = shadow(
            &mut e,
            &mut d,
            &s,
            (&graph, Some(&pgraph)),
            &prompt,
            max,
            3,
            &eos,
        )
        .unwrap();
        assert_eq!(sh.tokens, greedy, "shadowed");
        for len in [
            DraftLen::Fixed(3),
            DraftLen::Fixed(7),
            DraftLen::Adaptive(7),
        ] {
            let a = speculate(
                &mut e,
                &mut d,
                &mut v,
                &s,
                (&graph, Some(&pgraph)),
                &prompt,
                max,
                len,
                &eos,
            )
            .unwrap();
            assert_eq!(a.tokens, greedy, "{len:?}");
            eprintln!(
                "{len:?}: {:.1}% of {} drafts, {:.2} tokens a round, lengths {:?}",
                100.0 * a.rate(),
                a.drafted,
                a.per_round(),
                a.lengths
            );
            if len == DraftLen::Fixed(3) {
                assert!(a.rate() >= 0.25, "acceptance {}", a.rate());
            }
        }
        assert!(sh.rate() >= 0.25, "shadowed acceptance {}", sh.rate());
        drop((v, d, e, graph, pgraph, weights, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// A checkpoint at a prompt's end, restored after decode steps have moved
/// every sliding ring past it, then the rest of a longer prompt prefilled:
/// the next token, its logits and the decode steps after it bit for bit a
/// cold prefill of the longer prompt (the same batch boundaries), with the
/// drafter's modules loaded or with Phase 8's alone beside the turbo ones.
/// An empty checkpoint and an engine without the copy kernels are refused.
#[test]
fn checkpoints_restore_the_prefix_bit_for_bit() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let cfg = Inkling2ArchConfig::gate_model();
    let mut noise = Noise(0x0008_c4e1);
    let mut draw = |n: usize| -> Vec<u32> {
        (0..n)
            .map(|_| (noise.next_u64() % cfg.vocab_size as u64) as u32)
            .collect()
    };
    let (a_len, extra) = (3 * MAX_BATCH_ROWS, 2 * MAX_BATCH_ROWS + 3);
    let long = draw(a_len + extra);
    let wander = draw(cfg.sliding_window + 2 * MAX_BATCH_ROWS);
    {
        let mut hw = Inkling2HostWeights::synthetic(&cfg, 0x5eed_0e08).unwrap();
        lowbit_layers(&cfg, &mut hw);
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kernels = Rc::new(EngineKernels::load_speculative(&ctx).unwrap());
        let k6 = kernels.k6.as_ref().unwrap();
        let weights =
            Rc::new(Inkling2DeviceWeights::upload_turbo(&ctx, k6, &cfg, &hw, true).unwrap());
        let opts = EngineOptions::persistent(KvPrecision::Q4, 3).with_prefill(MAX_BATCH_ROWS);
        let mut e = Inkling2CudaEngine::with_options(
            &ctx,
            Rc::clone(&kernels),
            &cfg,
            Rc::clone(&weights),
            opts,
        )
        .unwrap();
        let graph = e.capture_persistent(&s).unwrap();

        // The reference: the long prompt cold, then four steps.
        let want = e.prefill(&s, None, &long, true).unwrap();
        let mut want_steps = Vec::new();
        let mut t = want.token;
        for _ in 0..4 {
            let o = e.step_persistent(&s, &graph, t, true).unwrap();
            t = o.token;
            want_steps.push(o);
        }

        // The prefix, its checkpoint, then steps past every ring.
        let mut cp = e.checkpoint(&ctx).unwrap();
        assert!(cp.device_bytes() > 0);
        assert!(
            e.restore_checkpoint(&s, &cp).is_err(),
            "an empty checkpoint"
        );
        e.reset(&s).unwrap();
        e.prefill(&s, None, &long[..a_len], false).unwrap();
        e.save_checkpoint(&s, &mut cp).unwrap();
        assert_eq!(cp.position(), Some(a_len));
        for &w in &wander {
            e.step_persistent(&s, &graph, w, false).unwrap();
        }
        assert_eq!(e.position(), a_len + wander.len());
        e.restore_checkpoint(&s, &cp).unwrap();
        assert_eq!(e.position(), a_len);
        let got = e.prefill(&s, None, &long[a_len..], true).unwrap();
        assert_eq!(got.token, want.token);
        assert_eq!(
            bits(&got.logits),
            bits(&want.logits),
            "the restored prefill's logits"
        );
        let mut t = got.token;
        for (i, w) in want_steps.iter().enumerate() {
            let o = e.step_persistent(&s, &graph, t, true).unwrap();
            assert_eq!(o.token, w.token, "step {i}");
            assert_eq!(bits(&o.logits), bits(&w.logits), "step {i}");
            t = o.token;
        }
        // A second restore of the same checkpoint holds as well.
        e.restore_checkpoint(&s, &cp).unwrap();
        let again = e.prefill(&s, None, &long[a_len..], true).unwrap();
        assert_eq!(bits(&again.logits), bits(&want.logits));

        // An engine without Phase 8's copy has no checkpoints to take.
        let turbo = Rc::new(EngineKernels::load_turbo(&ctx).unwrap());
        let mut plain = Inkling2CudaEngine::with_options(
            &ctx,
            turbo,
            &cfg,
            Rc::clone(&weights),
            EngineOptions::persistent(KvPrecision::Q4, 3),
        )
        .unwrap();
        let mut pcp = plain.checkpoint(&ctx).unwrap();
        assert!(plain.save_checkpoint(&s, &mut pcp).is_err());
        assert!(plain.restore_checkpoint(&s, &cp).is_err());
        drop((plain, pcp));
        // With Phase 8 alone beside the turbo modules (plain decoding with
        // a warm prefix) it has.
        let served = Rc::new(EngineKernels::load_turbo_with_p8(&ctx).unwrap());
        assert!(served.k7.is_none() && served.k8.is_some());
        let mut warm = Inkling2CudaEngine::with_options(
            &ctx,
            served,
            &cfg,
            Rc::clone(&weights),
            EngineOptions::persistent(KvPrecision::Q4, 3).with_prefill(MAX_BATCH_ROWS),
        )
        .unwrap();
        let wgraph = warm.capture_persistent(&s).unwrap();
        warm.prefill(&s, None, &long[..a_len], false).unwrap();
        let mut wcp = warm.checkpoint(&ctx).unwrap();
        warm.save_checkpoint(&s, &mut wcp).unwrap();
        for &w in &wander {
            warm.step_persistent(&s, &wgraph, w, false).unwrap();
        }
        warm.restore_checkpoint(&s, &wcp).unwrap();
        let wgot = warm.prefill(&s, None, &long[a_len..], true).unwrap();
        assert_eq!(bits(&wgot.logits), bits(&want.logits), "without Phase 7");
        drop((wgraph, warm, wcp));
        drop((cp, e, graph, weights, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// The host-memory pool's checkpoints ([`crate::inkling2::ram_cache`]):
/// the engine's state downloaded straight into a slot's words at a
/// prompt's end, restored after decode steps moved every sliding ring past
/// it, then the rest of a longer prompt prefilled: the next token, its
/// logits and the decode steps after it bit for bit a cold prefill's, with
/// no device allocation for the checkpoint. A slot's evicted words are
/// reused; words of another shape and a position past the capacity are
/// refused.
#[test]
fn host_checkpoints_restore_the_prefix_bit_for_bit() {
    use crate::inkling2::ram_cache::{RamLayout, RamLimits, RamPrefixPool};
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let cfg = Inkling2ArchConfig::gate_model();
    let mut noise = Noise(0x0012_a4c1);
    let mut draw = |n: usize| -> Vec<u32> {
        (0..n)
            .map(|_| (noise.next_u64() % cfg.vocab_size as u64) as u32)
            .collect()
    };
    let (a_len, extra) = (3 * MAX_BATCH_ROWS, 2 * MAX_BATCH_ROWS + 3);
    let long = draw(a_len + extra);
    let other = draw(a_len + 5);
    let wander = draw(cfg.sliding_window + 2 * MAX_BATCH_ROWS);
    {
        let mut hw = Inkling2HostWeights::synthetic(&cfg, 0x5eed_0e12).unwrap();
        lowbit_layers(&cfg, &mut hw);
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kernels = Rc::new(EngineKernels::load_speculative(&ctx).unwrap());
        let k6 = kernels.k6.as_ref().unwrap();
        let weights =
            Rc::new(Inkling2DeviceWeights::upload_turbo(&ctx, k6, &cfg, &hw, true).unwrap());
        let opts = EngineOptions::persistent(KvPrecision::Q4, 3).with_prefill(MAX_BATCH_ROWS);
        let mut e = Inkling2CudaEngine::with_options(
            &ctx,
            Rc::clone(&kernels),
            &cfg,
            Rc::clone(&weights),
            opts,
        )
        .unwrap();
        let graph = e.capture_persistent(&s).unwrap();

        // The reference: the long prompt cold, then four steps.
        let want = e.prefill(&s, None, &long, true).unwrap();
        let mut want_steps = Vec::new();
        let mut t = want.token;
        for _ in 0..4 {
            let o = e.step_persistent(&s, &graph, t, true).unwrap();
            t = o.token;
            want_steps.push(o);
        }

        let lens = e.state_word_lens().unwrap();
        assert!(!lens.is_empty() && lens.iter().all(|&n| n > 0));
        let layout = RamLayout::new(lens.clone(), None).unwrap();
        let limits = RamLimits {
            max_slots: 1,
            max_bytes: 1 << 30,
        };
        let mut pool = RamPrefixPool::new(limits, layout).unwrap();
        let held = ctx.live_allocations();

        // The prefix, its host checkpoint, then steps past every ring.
        e.reset(&s).unwrap();
        let plan = pool.plan_restore(&long);
        assert_eq!(plan.slot, None);
        e.prefill(&s, None, &long[..a_len], false).unwrap();
        pool.record_prefill(&long[..a_len]);
        let slot = pool
            .store_with(e.position(), false, |w, _| {
                e.download_state(&s, w).map(|_| ())
            })
            .unwrap();
        assert_eq!(ctx.live_allocations(), held, "no device checkpoint");
        for &w in &wander {
            e.step_persistent(&s, &graph, w, false).unwrap();
        }
        pool.record_stepped(&wander);
        let plan = pool.plan_restore(&long);
        assert_eq!((plan.slot, plan.from), (Some(slot), a_len));
        let up = pool.take_for_upload(slot).unwrap();
        e.upload_state(&s, up.engine, up.pos).unwrap();
        assert_eq!(e.position(), a_len);
        let got = e.prefill(&s, None, &long[a_len..], true).unwrap();
        assert_eq!(got.token, want.token);
        assert_eq!(
            bits(&got.logits),
            bits(&want.logits),
            "the restored prefill's logits"
        );
        let mut t = got.token;
        for (i, w) in want_steps.iter().enumerate() {
            let o = e.step_persistent(&s, &graph, t, true).unwrap();
            assert_eq!(o.token, w.token, "step {i}");
            assert_eq!(bits(&o.logits), bits(&w.logits), "step {i}");
            t = o.token;
        }

        // Another prompt evicts the slot into its own reused words; the
        // first prompt then restores nothing.
        e.reset(&s).unwrap();
        pool.invalidate_live();
        e.prefill(&s, None, &other, false).unwrap();
        pool.record_prefill(&other);
        pool.store_with(e.position(), false, |w, _| {
            e.download_state(&s, w).map(|_| ())
        })
        .unwrap();
        assert_eq!(pool.len(), 1);
        assert_eq!(pool.plan_restore(&long).slot, None);

        // Words of another shape, and a position past the capacity.
        let mut short: Vec<Vec<u32>> = lens.iter().map(|&n| vec![0; n]).collect();
        short.pop();
        assert!(e.download_state(&s, &mut short).is_err(), "a buffer short");
        assert!(e.upload_state(&s, &short, 1).is_err(), "a buffer short");
        let mut long_words: Vec<Vec<u32>> = lens.iter().map(|&n| vec![0; n]).collect();
        long_words[0].push(0);
        assert!(
            e.download_state(&s, &mut long_words).is_err(),
            "a word long"
        );
        let fine: Vec<Vec<u32>> = lens.iter().map(|&n| vec![0; n]).collect();
        assert!(
            e.upload_state(&s, &fine, cfg.kv_capacity + 1).is_err(),
            "past the capacity"
        );
        drop((pool, e, graph, weights, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// The real engine's and drafter's host checkpoints (Inkling 2 Mini's
/// ~118 MiB of state) through the pool at a prompt's end, restored after
/// more than the drafter's widest window of further rows and a round at
/// another anchor: the drafted tokens and the engine's next prefill logits
/// bit for bit the fresh run's, and the copies' milliseconds over PCIe.
#[test]
fn real_host_checkpoints_restore_bit_for_bit() {
    use super::super::super::super::GgufFile;
    use super::super::super::super::dspark::{DraftOptions, DsparkDrafter};
    use super::super::super::super::speculate::prefill_flushed;
    use crate::inkling2::ram_cache::{RamLayout, RamLimits, RamPrefixPool};
    use std::time::Instant;
    let Some((dir, gguf, prompt, cfg)) = real_model() else {
        return;
    };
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
        let kernels = Rc::new(EngineKernels::load_speculative(&ctx).unwrap());
        let k6 = kernels.k6.as_ref().unwrap();
        let weights = Rc::new(
            Inkling2DeviceWeights::load_blackwell_turbo(&ctx, k6, &cfg, &dir, &mut |_| {}).unwrap(),
        );
        let mut e = Inkling2CudaEngine::with_options(
            &ctx,
            Rc::clone(&kernels),
            &cfg,
            Rc::clone(&weights),
            EngineOptions::persistent(KvPrecision::Q4, 16).with_prefill(256),
        )
        .unwrap();
        let pgraph = e.capture_prefill(&s).unwrap();
        let mut file = GgufFile::open(&gguf).unwrap();
        let mut d = DsparkDrafter::load(
            &ctx,
            Rc::clone(&kernels),
            Rc::clone(&weights),
            &mut file,
            (8192, DraftOptions::default()),
        )
        .unwrap();
        let n = (d.spec().block - 1).min(MAX_BATCH_ROWS - 1);
        let rows = e.tap_rows(&d.spec().taps).unwrap();
        let layout = RamLayout::new(
            e.state_word_lens().unwrap(),
            Some(d.state_word_lens().unwrap()),
        )
        .unwrap();
        let mib = layout.slot_bytes(0, true).unwrap() as f64 / f64::from(1 << 20);
        let mut pool = RamPrefixPool::new(RamLimits::default(), layout).unwrap();
        let tail: Vec<u32> = prompt.iter().copied().take(5).collect();

        let anchor = prefill_flushed(&mut e, &mut d, &s, (Some(&pgraph), &prompt), rows).unwrap();
        pool.record_prefill(&prompt);
        let mut save_ms = Vec::new();
        for _ in 0..3 {
            let t = Instant::now();
            pool.store_with(e.position(), true, |ew, dw| {
                e.download_state(&s, ew)?;
                d.download_state(&s, dw.unwrap())?;
                Ok::<(), crate::Refusal>(())
            })
            .unwrap();
            save_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        assert_eq!(pool.len(), 1, "the same prefix replaced in place");
        let feat = d.feature(&s).unwrap();
        let want = d
            .round(&s, e.decode_taps(rows), (0, anchor, n), true)
            .unwrap()
            .tokens;
        let want_tail = e.prefill(&s, Some(&pgraph), &tail, true).unwrap();
        // The engine back at the prompt's end beside the drafter.
        {
            let up = pool.take_for_upload(0).unwrap();
            e.upload_state(&s, up.engine, up.pos).unwrap();
        }

        // Past every window, then the restores.
        let wander: Vec<u32> = prompt
            .iter()
            .copied()
            .cycle()
            .take(d.context_rows() + 3 * MAX_BATCH_ROWS)
            .collect();
        prefill_flushed(&mut e, &mut d, &s, (Some(&pgraph), &wander), rows).unwrap();
        d.round(&s, e.decode_taps(rows), (0, prompt[1], n), true)
            .unwrap();
        let mut restore_ms = Vec::new();
        for _ in 0..3 {
            pool.record_prefill(&prompt);
            let mut longer = prompt.clone();
            longer.extend_from_slice(&tail);
            let plan = pool.plan_restore(&longer);
            let t = Instant::now();
            let up = pool.take_for_upload(plan.slot.unwrap()).unwrap();
            e.upload_state(&s, up.engine, up.pos).unwrap();
            d.upload_state(&s, up.drafter.unwrap(), up.pos).unwrap();
            restore_ms.push(t.elapsed().as_secs_f64() * 1000.0);
            assert_eq!((e.position(), d.position()), (prompt.len(), prompt.len()));
            assert_eq!(bits(&d.feature(&s).unwrap()), bits(&feat), "the feature");
            let got = d
                .round(&s, e.decode_taps(rows), (0, anchor, n), true)
                .unwrap()
                .tokens;
            assert_eq!(got, want, "the drafted tokens");
            let got_tail = e.prefill(&s, Some(&pgraph), &tail, true).unwrap();
            assert_eq!(got_tail.token, want_tail.token);
            assert_eq!(bits(&got_tail.logits), bits(&want_tail.logits), "the tail");
        }
        eprintln!(
            "host checkpoint of {mib:.1} MiB at {}: saved in {save_ms:.1?} ms, restored in {restore_ms:.1?} ms",
            prompt.len()
        );
        drop((pool, d, file, e, pgraph, weights, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
    assert_eq!(cuda.live_pinned(), (0, 0));
}

/// An image's rows in the batched prefill: rows equal to the normed
/// embedding of the tokens they replace (the prefill's own norm kernel on
/// the same rows) give the plain prompt's logits bit for bit (the rows
/// enter layer 0 as the arena's rows, the embedding norm not run on them);
/// the token ids under the rows change
/// nothing, bit for bit; a prefill split inside the image (the rest from a
/// position in its rows, the same batch boundaries) is the whole one's bit
/// for bit; other rows change the logits; cleared images give the plain
/// prompt's bits again; malformed images are refused.
#[test]
fn image_rows_take_their_positions_in_the_prefill() {
    use crate::inkling2::engine::ImageRows;
    use crate::inkling2::p12::Inkling2P12Kernels;
    use crate::inkling2::{DeviceSlice, reference4};
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let cfg = Inkling2ArchConfig::gate_model();
    let h = cfg.hidden;
    let mut noise = Noise(0x0012_1a6e);
    let mut draw = |n: usize| -> Vec<u32> {
        (0..n)
            .map(|_| (noise.next_u64() % cfg.vocab_size as u64) as u32)
            .collect()
    };
    let n = MAX_BATCH_ROWS;
    let prompt = draw(3 * n + 5);
    // The image takes positions 5 .. 17: across two batch boundaries.
    let (start, count) = (5, 12);
    {
        let mut hw = Inkling2HostWeights::synthetic(&cfg, 0x5eed_0e1a).unwrap();
        lowbit_layers(&cfg, &mut hw);
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kernels = Rc::new(EngineKernels::load_speculative(&ctx).unwrap());
        let k12 = Rc::new(Inkling2P12Kernels::load(&ctx).unwrap());
        let k6 = kernels.k6.as_ref().unwrap();
        let weights =
            Rc::new(Inkling2DeviceWeights::upload_turbo(&ctx, k6, &cfg, &hw, true).unwrap());
        let opts = EngineOptions::persistent(KvPrecision::Q4, 3).with_prefill(n);
        let mut e = Inkling2CudaEngine::with_options(
            &ctx,
            Rc::clone(&kernels),
            &cfg,
            Rc::clone(&weights),
            opts,
        )
        .unwrap();
        let pgraph = e.capture_prefill(&s).unwrap();
        let want = e.prefill(&s, Some(&pgraph), &prompt, true).unwrap();

        // The rows the arena holds for the replaced tokens: their embedded
        // rows through the prefill's own norm kernel. (A host norm in f64
        // differs in the last bits, and the small test model's low-bit experts and
        // q4 caches turn that into other routes: no tolerance holds.)
        let mut embedded = Vec::new();
        for &t in &prompt[start..start + count] {
            embedded
                .extend(reference4::embed_lookup(&hw.embed.bits, cfg.vocab_size, h, t).unwrap());
        }
        let normed = {
            let kp = kernels.kp.as_ref().unwrap();
            let x = DeviceSlice::upload(&ctx, &embedded).unwrap();
            let y = DeviceSlice::<f32>::zeroed(&ctx, count * h).unwrap();
            kp.rmsnorm_tok(
                &s,
                (&x, h),
                &weights.embed_norm,
                (&y, h),
                cfg.norm_eps,
                count,
            )
            .unwrap();
            y.read_on(&s).unwrap()
        };
        let image = |rows: &[f32]| {
            vec![ImageRows {
                start,
                rows: DeviceSlice::upload(&ctx, rows).unwrap(),
                count,
            }]
        };
        let under = |id: u32| {
            let mut p = prompt.clone();
            for t in &mut p[start..start + count] {
                *t = id;
            }
            p
        };
        let run = |e: &mut Inkling2CudaEngine, p: &[u32], split: Option<usize>| {
            e.reset(&s).unwrap();
            match split {
                Some(at) => {
                    e.prefill(&s, Some(&pgraph), &p[..at], false).unwrap();
                    e.prefill(&s, Some(&pgraph), &p[at..], true).unwrap()
                }
                None => e.prefill(&s, Some(&pgraph), p, true).unwrap(),
            }
        };
        e.set_images(Rc::clone(&k12), image(&normed)).unwrap();
        let a = run(&mut e, &under(1), None);
        assert_eq!(a.token, want.token, "the plain prompt's choice");
        assert_eq!(
            bits(&a.logits),
            bits(&want.logits),
            "the plain prompt's logits"
        );
        let b = run(&mut e, &under(7), None);
        assert_eq!(bits(&b.logits), bits(&a.logits), "the ids under the rows");
        let c = run(&mut e, &under(1), Some(n));
        assert_eq!(bits(&c.logits), bits(&a.logits), "split inside the image");
        let other: Vec<f32> = normed.iter().map(|v| -v).collect();
        e.set_images(Rc::clone(&k12), image(&other)).unwrap();
        let d = run(&mut e, &under(1), None);
        assert_ne!(bits(&d.logits), bits(&a.logits), "other rows");
        e.clear_images(&s).unwrap();
        let back = run(&mut e, &prompt, None);
        assert_eq!(bits(&back.logits), bits(&want.logits), "no images");

        // Refused: rows of another count, overlapping images, an image past
        // the capacity or past the positions.
        let rows = |c: usize| DeviceSlice::upload(&ctx, &vec![0.0_f32; c * h]).unwrap();
        let im = |start: usize, c: usize, r: usize| ImageRows {
            start,
            rows: rows(r),
            count: c,
        };
        assert!(e.set_images(Rc::clone(&k12), vec![im(0, 3, 2)]).is_err());
        assert!(
            e.set_images(Rc::clone(&k12), vec![im(0, 3, 3), im(2, 2, 2)])
                .is_err()
        );
        assert!(
            e.set_images(Rc::clone(&k12), vec![im(cfg.kv_capacity - 1, 2, 2)])
                .is_err()
        );
        // An end past the positions is refused, not wrapped to the start.
        assert!(
            e.set_images(Rc::clone(&k12), vec![im(usize::MAX - 1, 2, 2)])
                .is_err()
        );
        e.clear_images(&s).unwrap();
        drop((e, pgraph, weights, k12, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// The real model's directory, the drafter's GGUF, a rendered Rust prompt
/// and the model's shape at an 8,192-token context, when
/// `SLIPSTONE_TEST_INKLING_DIR` and `SLIPSTONE_TEST_DSPARK_GGUF` name them.
fn real_model() -> Option<(
    std::path::PathBuf,
    std::path::PathBuf,
    Vec<u32>,
    Inkling2ArchConfig,
)> {
    use slipstone_text::api::Message;
    use slipstone_text::renderers::render_with_renderer;
    use slipstone_text::tokenizer::{TokenizerConfig, load_from_bytes_with_config};
    let (Some(dir), Some(gguf)) = (
        std::env::var_os("SLIPSTONE_TEST_INKLING_DIR"),
        std::env::var_os("SLIPSTONE_TEST_DSPARK_GGUF"),
    ) else {
        eprintln!("SLIPSTONE_TEST_INKLING_DIR or SLIPSTONE_TEST_DSPARK_GGUF unset: skipped");
        return None;
    };
    let dir = std::path::PathBuf::from(dir);
    let read = |n: &str| std::fs::read(dir.join(n)).unwrap();
    let config = read("config.json");
    let tc = TokenizerConfig {
        tokenizer_config_json: read("tokenizer_config.json"),
        generation_config_json: read("generation_config.json"),
        special_tokens_map_json: read("special_tokens_map.json"),
        config_json: config.clone(),
    };
    let tok = load_from_bytes_with_config(&read("tokenizer.json"), Some(&tc)).unwrap();
    let msg = Message {
        role: "user".to_owned(),
        content: "Write a concise Rust function is_prime(n: u64) -> bool without external crates."
            .to_owned(),
        ..Message::default()
    };
    let rendered = render_with_renderer("inkling2", &[msg], &[], None, false).unwrap();
    let prompt: Vec<u32> = tok
        .encode(&rendered, tok.add_bos())
        .iter()
        .map(|&i| u32::try_from(i).unwrap())
        .collect();
    let (cfg, _) =
        Inkling2ArchConfig::from_config_json(&String::from_utf8(config).unwrap(), 8192, 4).unwrap();
    Some((dir, std::path::PathBuf::from(gguf), prompt, cfg))
}

/// The real drafter with its default shortlist beside one scoring the
/// whole vocabulary, over rounds of seven drafted steps at several anchors
/// (by graph and eagerly): the head's rows bit for bit the same, every
/// step's token from that step's own shortlist, and the whole
/// vocabulary's choice wherever that shortlist holds it (with the tokens
/// before it the same) — at least one such step past the first choosing a
/// token outside step 0's shortlist, so a selector reading step 0's
/// shortlist at every step cannot pass.
#[test]
fn the_shortlist_selector_reads_each_steps_own_shortlist() {
    use super::super::super::super::GgufFile;
    use super::super::super::super::dspark::{DraftOptions, DsparkDrafter};
    use super::super::super::super::speculate::prefill_flushed;
    let Some((dir, gguf, prompt, cfg)) = real_model() else {
        return;
    };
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
        let kernels = Rc::new(EngineKernels::load_speculative(&ctx).unwrap());
        let k6 = kernels.k6.as_ref().unwrap();
        let weights = Rc::new(
            Inkling2DeviceWeights::load_blackwell_turbo(&ctx, k6, &cfg, &dir, &mut |_| {}).unwrap(),
        );
        let mut e = Inkling2CudaEngine::with_options(
            &ctx,
            Rc::clone(&kernels),
            &cfg,
            Rc::clone(&weights),
            EngineOptions::persistent(KvPrecision::Q4, 16).with_prefill(256),
        )
        .unwrap();
        let pgraph = e.capture_prefill(&s).unwrap();
        let load = |opts| {
            let mut file = GgufFile::open(&gguf).unwrap();
            DsparkDrafter::load(
                &ctx,
                Rc::clone(&kernels),
                Rc::clone(&weights),
                &mut file,
                (8192, opts),
            )
            .unwrap()
        };
        let mut d = load(DraftOptions::default());
        let mut full = load(DraftOptions {
            shortlist: 0,
            ..DraftOptions::default()
        });
        let short = DraftOptions::default().shortlist;
        assert!(short > 0);
        let vocab = d.spec().vocab;
        let n = (d.spec().block - 1).min(MAX_BATCH_ROWS - 1);
        assert!(n >= 3, "a block of {}", d.spec().block);
        let rows = e.tap_rows(&d.spec().taps).unwrap();
        e.reset(&s).unwrap();
        let anchor = prefill_flushed(&mut e, &mut d, &s, (Some(&pgraph), &prompt), rows).unwrap();
        e.reset(&s).unwrap();
        let again = prefill_flushed(&mut e, &mut full, &s, (Some(&pgraph), &prompt), rows).unwrap();
        assert_eq!(anchor, again);
        let anchors = [
            anchor,
            prompt[prompt.len() - 1],
            prompt[prompt.len() / 2],
            prompt[prompt.len() / 3],
            prompt[1],
            anchor,
        ];
        let mut live = 0;
        for (r, &a) in anchors.iter().enumerate() {
            let by_graph = r % 2 == 0;
            let got = d
                .round(&s, e.decode_taps(rows), (0, a, n), by_graph)
                .unwrap()
                .tokens;
            let want = full
                .round(&s, e.decode_taps(rows), (0, a, n), by_graph)
                .unwrap()
                .tokens;
            let (_, lg) = d.last_block(&s).unwrap();
            let (_, lw) = full.last_block(&s).unwrap();
            assert_eq!(
                bits(&lg[..n * vocab]),
                bits(&lw[..n * vocab]),
                "the head's rows, round {r}"
            );
            let cand = d.shortlists(&s).unwrap();
            let list = |i: usize| &cand[i * short..(i + 1) * short];
            for i in 1..n {
                assert_ne!(
                    list(i),
                    list(0),
                    "round {r}: step {i}'s shortlist is step 0's"
                );
            }
            let mut same = true;
            for i in 0..n {
                assert!(
                    list(i).contains(&got[i]),
                    "round {r} step {i}: {} outside its shortlist",
                    got[i]
                );
                if same && list(i).contains(&want[i]) {
                    assert_eq!(got[i], want[i], "round {r} step {i}");
                    if i > 0 && !list(0).contains(&want[i]) {
                        live += 1;
                    }
                }
                same &= got[i] == want[i];
            }
            eprintln!("round {r}: shortlist {got:?}, whole vocabulary {want:?}");
        }
        assert!(
            live > 0,
            "no step past the first chose a token outside step 0's shortlist"
        );
        eprintln!("{live} steps past the first chose outside step 0's shortlist");
        drop((full, d, e, pgraph, weights, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// The real drafter's checkpoint at a prompt's end, restored after more
/// than its widest window of further rows flushed and a round at another
/// anchor: its position, feature, drafted tokens, block rows and head
/// logits bit for bit the fresh run's at that point (by graph, then
/// eagerly after a second restore). An empty checkpoint is refused.
#[test]
fn drafter_checkpoints_restore_bit_for_bit() {
    use super::super::super::super::GgufFile;
    use super::super::super::super::dspark::{DraftOptions, DsparkDrafter};
    use super::super::super::super::speculate::prefill_flushed;
    let Some((dir, gguf, prompt, cfg)) = real_model() else {
        return;
    };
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
        let kernels = Rc::new(EngineKernels::load_speculative(&ctx).unwrap());
        let k6 = kernels.k6.as_ref().unwrap();
        let weights = Rc::new(
            Inkling2DeviceWeights::load_blackwell_turbo(&ctx, k6, &cfg, &dir, &mut |_| {}).unwrap(),
        );
        let mut e = Inkling2CudaEngine::with_options(
            &ctx,
            Rc::clone(&kernels),
            &cfg,
            Rc::clone(&weights),
            EngineOptions::persistent(KvPrecision::Q4, 16).with_prefill(256),
        )
        .unwrap();
        let pgraph = e.capture_prefill(&s).unwrap();
        let mut file = GgufFile::open(&gguf).unwrap();
        let mut d = DsparkDrafter::load(
            &ctx,
            Rc::clone(&kernels),
            Rc::clone(&weights),
            &mut file,
            (8192, DraftOptions::default()),
        )
        .unwrap();
        let (h, vocab) = (cfg.hidden, d.spec().vocab);
        let n = (d.spec().block - 1).min(MAX_BATCH_ROWS - 1);
        let rows = e.tap_rows(&d.spec().taps).unwrap();
        let widest = d.context_rows();
        assert!(widest < usize::MAX, "a drafter window over every position");

        // The fresh run: the prompt, then a round at its anchor.
        e.reset(&s).unwrap();
        d.reset();
        let anchor = prefill_flushed(&mut e, &mut d, &s, (Some(&pgraph), &prompt), rows).unwrap();
        let at = d.position();
        let feat = d.feature(&s).unwrap();
        let want = d
            .round(&s, e.decode_taps(rows), (0, anchor, n), true)
            .unwrap()
            .tokens;
        let (xw, lw) = d.last_block(&s).unwrap();

        // Its checkpoint, refused empty, then taken.
        let mut cp = d.checkpoint(&ctx).unwrap();
        assert!(cp.device_bytes() > 0);
        assert_eq!(cp.position(), None);
        assert!(
            d.restore_checkpoint(&s, &cp).is_err(),
            "an empty checkpoint"
        );
        d.save_checkpoint(&s, &mut cp).unwrap();
        assert_eq!(cp.position(), Some(at));
        let mut ecp = e.checkpoint(&ctx).unwrap();
        e.save_checkpoint(&s, &mut ecp).unwrap();

        // Past every window: more rows flushed, a round at another anchor.
        let wander: Vec<u32> = prompt
            .iter()
            .copied()
            .cycle()
            .take(widest + 3 * MAX_BATCH_ROWS)
            .collect();
        prefill_flushed(&mut e, &mut d, &s, (Some(&pgraph), &wander), rows).unwrap();
        assert_eq!(d.position(), at + wander.len());
        d.round(&s, e.decode_taps(rows), (0, prompt[1], n), true)
            .unwrap();
        assert_ne!(
            bits(&d.feature(&s).unwrap()),
            bits(&feat),
            "the feature moved"
        );

        for by_graph in [true, false] {
            e.restore_checkpoint(&s, &ecp).unwrap();
            d.restore_checkpoint(&s, &cp).unwrap();
            assert_eq!(d.position(), at);
            assert_eq!(bits(&d.feature(&s).unwrap()), bits(&feat), "the feature");
            let got = d
                .round(&s, e.decode_taps(rows), (0, anchor, n), by_graph)
                .unwrap()
                .tokens;
            assert_eq!(got, want, "the drafted tokens (by graph {by_graph})");
            let (xg, lg) = d.last_block(&s).unwrap();
            assert_eq!(
                bits(&xg[..(n + 1) * h]),
                bits(&xw[..(n + 1) * h]),
                "the block's rows (by graph {by_graph})"
            );
            assert_eq!(
                bits(&lg[..n * vocab]),
                bits(&lw[..n * vocab]),
                "the head's logits (by graph {by_graph})"
            );
        }
        eprintln!(
            "drafter checkpoint at {at} restored after {} rows: {want:?}",
            wander.len()
        );
        drop((ecp, cp, d, file, e, pgraph, weights, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// Structured answers on the real model: a one-field reply schema and a
/// multi-field schema, each at low effort (a thought, then the object),
/// decoded a step at a time by [`AnswerGuide::pick`] over every step's
/// logits (the reference), then speculatively under the guide
/// ([`speculate_guided_from`], fixed and adaptive lengths): every token
/// the same, the first logits bit for bit, the answer whole, and most of
/// the reference's logit reads not made.
///
/// [`AnswerGuide::pick`]: super::super::super::super::super::schema::AnswerGuide::pick
/// [`speculate_guided_from`]: super::super::super::super::speculate::speculate_guided_from
#[test]
fn structured_speculation_on_the_real_model_is_the_references_picks() {
    use super::super::super::super::super::GgufFile;
    use super::super::super::super::super::schema::{AnswerGuide, Constraint as _};
    use super::super::super::super::super::schema_fast::{SpeculativeGuide, VocabIndex};
    use super::super::super::super::super::serve::parse_turn;
    use super::super::super::super::dspark::{DraftOptions, DsparkDrafter};
    use super::super::super::super::speculate::{
        DraftLen, prefill_flushed_with, speculate_guided_from,
    };
    use slipstone_text::tokenizer::{TokenizerConfig, load_from_bytes_with_config};
    let Some((dir, gguf, _, cfg)) = real_model() else {
        return;
    };
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let read = |n: &str| std::fs::read(dir.join(n)).unwrap();
    let tc = TokenizerConfig {
        tokenizer_config_json: read("tokenizer_config.json"),
        generation_config_json: read("generation_config.json"),
        special_tokens_map_json: read("special_tokens_map.json"),
        config_json: read("config.json"),
    };
    let tok = load_from_bytes_with_config(&read("tokenizer.json"), Some(&tc)).unwrap();
    let eos = |t: u32| tok.is_eos(i32::try_from(t).unwrap());
    let pieces: Vec<Vec<u8>> = (0..tok.vocabulary().values.len())
        .map(|i| {
            let id = i32::try_from(i).unwrap();
            if tok.is_eos(id) {
                Vec::new()
            } else {
                tok.decode_bytes(&[id])
            }
        })
        .collect();
    let index = VocabIndex::new(&pieces, eos).unwrap();
    let user = |q: &str| {
        format!(r#"[{{"role":"user","content":[{{"type":"input_text","text":"{q}"}}]}}]"#)
    };
    let reply = r#""text":{"format":{"type":"json_schema","name":"conversation_reply_v1","schema":{"type":"object","properties":{"slot_0":{"type":"string","description":"The assistant reply to the conversation message."}},"required":["slot_0"],"additionalProperties":false},"strict":true}}"#;
    let multi = r#""text":{"format":{"type":"json_schema","name":"facts","schema":{"type":"object","properties":{"city":{"type":"string"},"product":{"type":"integer"},"facts":{"type":"array","items":{"type":"string"},"maxItems":3},"sure":{"type":"boolean"}},"required":["city","product","facts","sure"],"additionalProperties":false},"strict":true}}"#;
    let asks = [
        (
            reply,
            user(
                "What is the capital of France, and what is 17 * 23? Answer in one short sentence that gives both.",
            ),
        ),
        (
            multi,
            user(
                "Name the capital of France, compute 17 * 23, and give two short facts about the city.",
            ),
        ),
    ];
    let max = 400;
    {
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kernels = Rc::new(EngineKernels::load_speculative(&ctx).unwrap());
        let k6 = kernels.k6.as_ref().unwrap();
        let weights = Rc::new(
            Inkling2DeviceWeights::load_blackwell_turbo(&ctx, k6, &cfg, &dir, &mut |_| {}).unwrap(),
        );
        let mut e = Inkling2CudaEngine::with_options(
            &ctx,
            Rc::clone(&kernels),
            &cfg,
            Rc::clone(&weights),
            EngineOptions::persistent(KvPrecision::Q4, 16).with_prefill(256),
        )
        .unwrap();
        let graph = e.capture_persistent(&s).unwrap();
        let pgraph = e.capture_prefill(&s).unwrap();
        let mut file = GgufFile::open(&gguf).unwrap();
        let mut d = DsparkDrafter::load(
            &ctx,
            Rc::clone(&kernels),
            Rc::clone(&weights),
            &mut file,
            (8192, DraftOptions::default()),
        )
        .unwrap();
        let mut v = Verifier::new(&ctx, &e).unwrap();
        let rows = e.tap_rows(&d.spec().taps).unwrap();
        for (format, input) in &asks {
            let body = format!(
                r#"{{"model":"m","stream":true,"store":false,"max_output_tokens":{max},"reasoning":{{"effort":"low"}},{format},"input":{input}}}"#
            );
            let turn = parse_turn(body.as_bytes(), "m", 1 << 14).unwrap();
            let text = turn.render().unwrap();
            let prompt: Vec<u32> = tok
                .encode(&text, tok.add_bos())
                .iter()
                .map(|&i| u32::try_from(i).unwrap())
                .collect();
            let schema = turn.schema.as_ref().unwrap();
            let guide = || {
                AnswerGuide::new(schema, &turn.tool_names, turn.suppress_thinking(), &text).unwrap()
            };
            // The reference: a pick over every step's logits.
            e.reset(&s).unwrap();
            let first = e.prefill(&s, Some(&pgraph), &prompt, true).unwrap().logits;
            let mut g = guide();
            let mut want = Vec::new();
            let mut logits = first.clone();
            let t0 = std::time::Instant::now();
            while want.len() < max {
                let t = g.pick(&logits, &pieces, eos).unwrap();
                want.push(t);
                if eos(t) || want.len() == max {
                    break;
                }
                logits = e.step_persistent(&s, &graph, t, true).unwrap().logits;
            }
            let ref_s = t0.elapsed().as_secs_f64();
            assert!(
                want.last().is_some_and(|&t| eos(t)),
                "the reference ends whole"
            );
            assert!(g.is_complete());
            for len in [DraftLen::Fixed(3), DraftLen::Adaptive(7)] {
                e.reset(&s).unwrap();
                d.reset();
                v.discard();
                let out =
                    prefill_flushed_with(&mut e, &mut d, &s, (Some(&pgraph), &prompt), rows, true)
                        .unwrap();
                assert_eq!(bits(&out.logits), bits(&first), "the first logits");
                let mut sg = SpeculativeGuide::new(guide());
                let mut got = Vec::new();
                let (acc, rec) = speculate_guided_from(
                    (&mut e, &mut d, &mut v),
                    &s,
                    &graph,
                    &out.logits,
                    (max, len),
                    (&mut sg, &index),
                    &eos,
                    &mut |ts| {
                        got.extend_from_slice(ts);
                        true
                    },
                )
                .unwrap();
                assert_eq!(got, want, "{len:?}: the reference's tokens");
                assert_eq!(acc.tokens, want);
                assert!(sg.guide().is_complete());
                assert_eq!(e.position(), prompt.len() + want.len() - 1, "{len:?}");
                assert_eq!(rec.decided, want.len());
                assert!(
                    rec.reads * 2 < rec.decided,
                    "{len:?}: {} reads for {} tokens",
                    rec.reads,
                    rec.decided
                );
                let answer = String::from_utf8_lossy(
                    &want
                        .iter()
                        .flat_map(|&t| pieces[t as usize].clone())
                        .collect::<Vec<u8>>(),
                )
                .into_owned();
                eprintln!(
                    "{len:?}: {} tokens, {} reads ({:.1}% saved), {:.2} tokens a round, {:.1} tok/s against the reference's {:.1}, pick max {:.3} ms, {} forced; {answer:?}",
                    want.len(),
                    rec.reads,
                    100.0 * rec.saved(),
                    acc.per_round(),
                    acc.decode_tok_s(),
                    (want.len() - 1) as f64 / ref_s,
                    rec.pick_ms_max,
                    rec.forced
                );
            }
        }
        drop((v, d, e, graph, pgraph, weights, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}
