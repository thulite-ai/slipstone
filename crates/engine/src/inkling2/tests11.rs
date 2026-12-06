//! The Phase 11 kernels and tree speculation on the device: the module's
//! form (its entries, ISA, target, the base-2 exponential its only
//! approximate instruction, single returns, the Phase 8 and Phase 10 texts
//! untouched); on the small test model (low-bit experts, the turbo plan, the
//! cursor mode, q4 and `q8_0` global caches beside its sliding rings),
//! every verified tree row's logits and greedy token bit for bit the decode
//! steps along that row's own path, and after each commit (a branch's path,
//! the main path's prefix, a chain's) every later row and decode step bit
//! for bit a run that decoded only the kept path (the KV rows relocated and
//! the convolution states set from the path); the drafter's runner-up
//! selector's top choice bit for bit Phase 8's; the refusals. And, when
//! `SLIPSTONE_TEST_INKLING_DIR` and `SLIPSTONE_TEST_DSPARK_GGUF` name the real model and
//! drafter, a Rust prompt decoded greedily and by tree speculation: every
//! token the same, with trees verified and branches won. Skips on a host
//! without CUDA.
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

use super::super::engine::{
    EngineKernels, EngineOptions, Inkling2ArchConfig, Inkling2CudaEngine, Inkling2DeviceWeights,
    Inkling2HostWeights, KvPrecision, Noise, Verifier,
};
use super::super::tests6p::lowbit_layers;
use super::super::tree::{DraftTree, TreeCommit, verify_tree};
use super::super::{INKLING2_P8_PTX, INKLING2_P10_PTX, MAX_BATCH_ROWS};
use super::{INKLING2_P11_PTX, P11_ENTRIES, is_chain, is_prefix, move_words, tree_words};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn hex(bytes: &[u8]) -> String {
    use core::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// The module's form: its entries, ISA 7.8 for `sm_80`, the base-2
/// exponential its only approximate instruction, one `ret` an entry, no
/// tensor-core instruction; and the Phase 8 and Phase 10 texts (the tree
/// kernels' sources) exactly as Step H left them.
#[test]
fn p11_ptx_is_isa_7_8_sm_80_with_only_ex2_approx() {
    let text = INKLING2_P11_PTX.text();
    assert!(text.contains("\n.version 7.8\n.target sm_80\n.address_size 64\n"));
    assert_eq!(text.matches(".visible .entry ").count(), P11_ENTRIES.len());
    assert_eq!(text.matches("\tret;").count(), P11_ENTRIES.len());
    assert!(!text.contains("\texit;"));
    for e in &P11_ENTRIES {
        assert!(
            text.contains(&format!(".visible .entry {}(", e.name)),
            "{}",
            e.name
        );
    }
    for l in text.lines().filter(|l| !l.trim_start().starts_with("//")) {
        if l.contains(".approx") {
            assert!(l.contains("ex2.approx.ftz.f32"), "{l}");
        }
        assert!(!l.contains("mma."), "{l}");
    }
    for (t, len, sha) in [
        (
            INKLING2_P8_PTX.text(),
            245_382,
            "9fb522c4f08ba1b24190fda4d014efe626a7c07b3db46939a606c06055c49d1e",
        ),
        (
            INKLING2_P10_PTX.text(),
            520_889,
            "84f49ab44ac8acd5d3771ebe32bfc358ea13d04cb21b7b7220bccfc2e0fb2bf0",
        ),
    ] {
        assert_eq!(t.len(), len);
        assert_eq!(hex(&crate::sha256::sha256(t.as_bytes())), sha);
    }
}

/// A tree's nodes from the anchor to `i`.
fn path(tree: &DraftTree, i: usize) -> Vec<usize> {
    let mut p = vec![i];
    while let Some(q) = tree.parent(p[p.len() - 1]) {
        p.push(q);
    }
    p.reverse();
    p
}

/// The target's choices that walk `tree` down to `leaf` (each node on the
/// path choosing its child there, every other node its own verified
/// choice, the leaf a token no node carries), and the commit
/// [`verify_tree`] makes of them.
fn commit_to(tree: &DraftTree, leaf: usize, best: &[u32]) -> TreeCommit {
    let p = path(tree, leaf);
    let mut choice = best.to_vec();
    for w in p.windows(2) {
        choice[w[0]] = tree.token(w[1]).unwrap();
    }
    choice[leaf] = u32::MAX;
    let c = verify_tree(tree, &choice).unwrap();
    assert_eq!(c.accepted_rows, p, "the walk to {leaf}");
    c
}

/// Every verified tree row's logits bit for bit the decode step's along
/// its own path, and every commit (a branch's path, a main path's prefix,
/// a chain's, the anchor alone) leaving the engine as decode steps of only
/// the kept tokens would: the next rounds' rows and the decode steps after
/// the last commit bit for bit the reference's. Over q4 and `q8_0` global
/// caches and the small test model's sliding rings (window 4, so the ring holds a
/// window and a batch, and every relocated row lands over slots the
/// window's earlier rows used), by graph and eagerly.
#[test]
fn tree_rows_and_commits_are_the_paths_decode_steps_bit_for_bit() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let cfg = Inkling2ArchConfig::gate_model();
    let mut noise = Noise(0x0011_7ee5);
    let vocab = cfg.vocab_size as u64;
    let mut draw = |n: usize| -> Vec<u32> {
        let mut v: Vec<u32> = Vec::with_capacity(n);
        while v.len() < n {
            let t = (noise.next_u64() % vocab) as u32;
            if !v.contains(&t) {
                v.push(t);
            }
        }
        v
    };
    let prompt = draw(11);
    // (parents, the leaf kept, by the graph): main path first, as
    // `plan_main_first` lays a round out, and the general shapes.
    let rounds: [(&[Option<usize>], usize, bool); 7] = [
        // A branch at depth 1 continued, the branch kept.
        (
            &[
                None,
                Some(0),
                Some(1),
                Some(2),
                Some(3),
                Some(0),
                Some(5),
                Some(6),
            ],
            7,
            true,
        ),
        // A branch at depth 2, the main path's prefix kept (nothing moves).
        (
            &[None, Some(0), Some(1), Some(2), Some(1), Some(4)],
            2,
            true,
        ),
        // The same shape again, its branch kept (the cached graph).
        (
            &[None, Some(0), Some(1), Some(2), Some(1), Some(4)],
            5,
            true,
        ),
        // A wide tree, a middle branch kept, eagerly.
        (
            &[
                None,
                Some(0),
                Some(1),
                Some(1),
                Some(3),
                Some(3),
                Some(5),
                Some(2),
            ],
            6,
            false,
        ),
        // A chain (the linear verification), part kept.
        (&[None, Some(0), Some(1), Some(2)], 2, true),
        // A branch, the anchor alone kept.
        (&[None, Some(0), Some(0), Some(2)], 0, true),
        // A branch at depth 1 alone, its one node kept.
        (&[None, Some(0), Some(1), Some(0)], 3, true),
    ];
    let trees: Vec<(DraftTree, usize, bool)> = rounds
        .iter()
        .map(|&(parents, leaf, by_graph)| {
            let t = DraftTree::from_parents(&draw(parents.len()), parents).unwrap();
            (t, leaf, by_graph)
        })
        .collect();
    let tail = draw(6);
    for global in [KvPrecision::Q4, KvPrecision::Q8] {
        let mut hw = Inkling2HostWeights::synthetic(&cfg, 0x5eed_7ee5).unwrap();
        lowbit_layers(&cfg, &mut hw);
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kernels = Rc::new(EngineKernels::load_speculative(&ctx).unwrap());
        let k6 = kernels.k6.as_ref().unwrap();
        let weights =
            Rc::new(Inkling2DeviceWeights::upload_turbo(&ctx, k6, &cfg, &hw, false).unwrap());
        let opts = EngineOptions::persistent(global, 3).with_prefill(MAX_BATCH_ROWS);
        let mut e = Inkling2CudaEngine::with_options(
            &ctx,
            Rc::clone(&kernels),
            &cfg,
            Rc::clone(&weights),
            opts,
        )
        .unwrap();
        let graph = e.capture_persistent(&s).unwrap();
        let mut ver = Verifier::new(&ctx, &e).unwrap();
        assert!(ver.runs_trees(&e));
        // The reference: the prompt, then `steps` decoded; the logits of
        // the last step.
        let decoded = |e: &mut Inkling2CudaEngine, steps: &[u32]| -> Vec<Vec<f32>> {
            e.reset(&s).unwrap();
            e.prefill(&s, None, &prompt, false).unwrap();
            steps
                .iter()
                .map(|&x| e.step_persistent(&s, &graph, x, true).unwrap().logits)
                .collect()
        };
        let mut kept: Vec<u32> = Vec::new();
        let mut want_rows = Vec::new();
        for (tree, leaf, _) in &trees {
            // Each node's row: the decode step of its own path's last
            // token after everything kept so far.
            let rows: Vec<Vec<f32>> = (0..tree.len())
                .map(|i| {
                    let mut steps = kept.clone();
                    steps.extend(path(tree, i).iter().map(|&j| tree.token(j).unwrap()));
                    decoded(&mut e, &steps).pop().unwrap()
                })
                .collect();
            want_rows.push(rows);
            kept.extend(path(tree, *leaf).iter().map(|&j| tree.token(j).unwrap()));
        }
        let mut steps = kept.clone();
        steps.extend(&tail);
        let want_tail = decoded(&mut e, &steps).split_off(kept.len());

        e.reset(&s).unwrap();
        e.prefill(&s, None, &prompt, false).unwrap();
        let p0 = e.position();
        let mut at = 0;
        for ((tree, leaf, by_graph), want) in trees.iter().zip(&want_rows) {
            let head = want[0].len();
            let best = ver.verify_tree(&e, &s, tree, *by_graph).unwrap();
            let logits = ver.logits(&s).unwrap();
            for i in 0..tree.len() {
                assert_eq!(
                    bits(&logits[i * head..(i + 1) * head]),
                    bits(&want[i]),
                    "row {i} of {:?} ({global:?}, graph {by_graph})",
                    (0..tree.len()).map(|j| tree.parent(j)).collect::<Vec<_>>()
                );
            }
            assert!(ver.verify_tree(&e, &s, tree, *by_graph).is_err());
            let c = commit_to(tree, *leaf, &best);
            assert_eq!(
                is_prefix(&c),
                (0..c.kept()).eq(c.accepted_rows.iter().copied())
            );
            ver.commit_tree(&mut e, &s, &c).unwrap();
            at += c.kept();
            assert_eq!(e.position(), p0 + at);
            assert!(ver.commit_tree(&mut e, &s, &c).is_err());
            eprintln!(
                "{global:?}: a tree of {} rows (chain {}), path {:?} kept: rows bit for bit",
                tree.len(),
                is_chain(tree),
                c.accepted_rows
            );
        }
        // Decode steps after the last commit continue the reference.
        for (x, want) in tail.iter().zip(&want_tail) {
            let out = e.step_persistent(&s, &graph, *x, true).unwrap();
            assert_eq!(
                bits(&out.logits),
                bits(want),
                "{global:?} step after the trees"
            );
        }
        // A commit of rows past the batch, and after a discard, refused.
        let (tree, _, _) = &trees[0];
        let best = ver.verify_tree(&e, &s, tree, true).unwrap();
        let mut c = commit_to(tree, 7, &best);
        c.accepted_rows.push(MAX_BATCH_ROWS);
        assert!(ver.commit_tree(&mut e, &s, &c).is_err());
        ver.discard();
        let c = commit_to(tree, 0, &[0; 8]);
        assert!(ver.commit_tree(&mut e, &s, &c).is_err());
        // A tree on a verifier copying synchronously, refused.
        ver.use_staging(false);
        assert!(!ver.runs_trees(&e));
        assert!(ver.verify_tree(&e, &s, tree, true).is_err());
        ver.use_staging(true);
        drop((ver, e, graph, weights, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// The layout and move words: a chain's ancestors are its own rows by
/// depth; a branch's read the main path's rows below the split; moves keep
/// sources at or past their destinations and refuse the rest.
#[test]
fn tree_words_name_each_rows_ancestors() {
    let parents = [
        None,
        Some(0),
        Some(1),
        Some(2),
        Some(3),
        Some(1),
        Some(5),
        Some(6),
    ];
    let tree = DraftTree::from_parents(&[1, 2, 3, 4, 5, 6, 7, 8], &parents).unwrap();
    let w = tree_words(&tree.layout());
    let chain = |i: usize| w[super::super::tree::LAYOUT_WORDS + i];
    assert_eq!(chain(0), 0);
    assert_eq!(chain(4), 0x0004_3210);
    // Row 7 at depth 4: the anchor, row 1, then its own branch 5, 6, 7.
    assert_eq!(chain(7), 0x0007_6510);
    let line = DraftTree::linear(1, &[2, 3, 4]).unwrap();
    let lw = tree_words(&line.layout());
    for i in 0..4 {
        let want: u32 = (0..=i).map(|d| (d as u32) << (4 * d)).sum();
        assert_eq!(lw[super::super::tree::LAYOUT_WORDS + i], want);
    }
    let c = commit_to(&tree, 7, &[0; 8]);
    let m = move_words(100, &c).unwrap();
    assert_eq!(&m[..7], &[100, 5, 0, 1, 5, 6, 7]);
    assert_eq!(&m[7..], &[5, 6, 7]);
    let bad = TreeCommit {
        kv_moves: vec![(0, 0), (0, 1)],
        ..c.clone()
    };
    assert!(move_words(100, &bad).is_err());
    let none = TreeCommit {
        kv_moves: Vec::new(),
        ..c
    };
    assert!(move_words(100, &none).is_err());
}

/// The real model and drafter, when `SLIPSTONE_TEST_INKLING_DIR` and
/// `SLIPSTONE_TEST_DSPARK_GGUF` name them: a Rust prompt decoded greedily and by tree
/// speculation (fixed and adaptive lengths, the default tree settings and a
/// ratio of 0, branching wherever the runner-up differs): every token the
/// same, trees verified, and at least one branch won over the runs; and
/// tree rounds that never branch drafting exactly the linear rounds'
/// drafts (the runner-up selector's top choices Phase 8's).
#[test]
fn tree_speculation_on_the_real_model_is_greedy() {
    use super::super::GgufFile;
    use super::super::engine::dspark::{DraftOptions, DsparkDrafter, TreeSettings};
    use super::super::engine::speculate::{DraftLen, speculate};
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
        content: "Write a small LRU cache in Rust with get and put, no external crates.".to_owned(),
        ..Message::default()
    };
    let rendered = render_with_renderer("inkling2", &[msg], &[], None, false).unwrap();
    let prompt: Vec<u32> = tok
        .encode(&rendered, tok.add_bos())
        .iter()
        .map(|&i| u32::try_from(i).unwrap())
        .collect();
    let eos = |t: u32| tok.is_eos(i32::try_from(t).unwrap());
    let max = 192;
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
        assert!(v.runs_trees(&e));
        assert!(d.runs_trees());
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
        let mut wins = 0;
        for (settings, len) in [
            (TreeSettings::default(), DraftLen::Adaptive(7)),
            (
                TreeSettings {
                    min_ratio: 0.0,
                    ..TreeSettings::default()
                },
                DraftLen::Fixed(5),
            ),
            (
                TreeSettings {
                    min_ratio: 0.0,
                    max_split_depth: 1,
                },
                DraftLen::Fixed(3),
            ),
        ] {
            d.use_tree(Some(settings)).unwrap();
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
            assert_eq!(a.tokens, greedy, "{settings:?} {len:?}");
            assert!(a.tree_rounds > 0, "{settings:?} {len:?}: no tree verified");
            wins += a.branch_wins;
            eprintln!(
                "{settings:?} {len:?}: {:.1}% of {} drafts, {:.2} tokens a round; {} of {} rounds trees, {} branch wins ({} tokens)",
                100.0 * a.rate(),
                a.drafted,
                a.per_round(),
                a.tree_rounds,
                a.rounds,
                a.branch_wins,
                a.branch_tokens
            );
        }
        assert!(wins > 0, "no branch won");
        // The runner-up selector's top choices are Phase 8's: tree rounds
        // that never branch draft, accept and histogram exactly as linear
        // rounds do.
        let mut runs = Vec::new();
        for settings in [
            None,
            Some(TreeSettings {
                min_ratio: f32::MAX,
                ..TreeSettings::default()
            }),
        ] {
            d.use_tree(settings).unwrap();
            let a = speculate(
                &mut e,
                &mut d,
                &mut v,
                &s,
                (&graph, Some(&pgraph)),
                &prompt,
                max,
                DraftLen::Fixed(3),
                &eos,
            )
            .unwrap();
            assert_eq!(a.tokens, greedy, "{settings:?}");
            assert_eq!(a.tree_rounds, 0);
            runs.push((a.rounds, a.drafted, a.accepted, a.histogram));
        }
        assert_eq!(runs[0], runs[1], "the top-2 selector's drafts");
        // Bad settings refused, linear drafts again.
        for bad in [f32::NAN, -0.5, f32::INFINITY] {
            let t = TreeSettings {
                min_ratio: bad,
                ..TreeSettings::default()
            };
            assert!(d.use_tree(Some(t)).is_err());
        }
        for depth in [0, 3] {
            let t = TreeSettings {
                max_split_depth: depth,
                ..TreeSettings::default()
            };
            assert!(d.use_tree(Some(t)).is_err());
        }
        d.use_tree(None).unwrap();
        assert_eq!(d.tree_settings(), None);
        drop((v, d, e, graph, pgraph, weights, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}
