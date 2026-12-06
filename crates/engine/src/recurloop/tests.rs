//! Synthetic parity, schema, and refusal tests. No external files.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "fixture checks compare deterministic f32 schedules"
)]

use super::num::{self, causal_gqa, hc_coeff, hc_mix, normalize_qk, rope_adjacent};
use super::{
    DeclaredTensor, DecodeMode, DecodeSchedule, KvArena, KvSection, PackedWeights, RecurloopConfig,
    RecurloopError, RecurloopParams, RecurloopReference, WeightPrecision, fixed_bytes,
    record_stage_probe, slot_index, tensor_schema, validate_schema,
};
use crate::trace::{CheckpointMeta, LayerRef, TraceError, TraceSink};

const TOL: f32 = 1e-5;

fn params(passes: usize, iters: usize, depth: usize, heads: usize, kv: usize) -> RecurloopParams {
    let dim = 8;
    RecurloopParams {
        vocab_size: 32,
        hidden_size: heads * dim,
        mlp_size: Some(heads * dim * 2),
        stage_depth: depth,
        num_heads: heads,
        num_kv_heads: kv,
        head_dim: Some(dim),
        max_position_embeddings: 16,
        core_iterations: iters,
        passes,
        norm_eps: None,
        hc_norm_eps: None,
        feedback_alpha: None,
        eos_token_id: Some(1),
        tie_word_embeddings: true,
    }
}

fn cfg(passes: usize, iters: usize, depth: usize, heads: usize, kv: usize) -> RecurloopConfig {
    RecurloopConfig::try_new(&params(passes, iters, depth, heads, kv)).unwrap()
}

fn model(
    passes: usize,
    iters: usize,
    depth: usize,
    heads: usize,
    kv: usize,
) -> (RecurloopConfig, RecurloopReference) {
    let config = cfg(passes, iters, depth, heads, kv);
    let reference = RecurloopReference::synthetic(&config, 42).unwrap();
    (config, reference)
}

fn max_abs(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

fn assert_steps_close(got: &[super::StepResult], expect: &[super::StepResult]) {
    assert_eq!(got.len(), expect.len());
    for (step, oracle) in got.iter().zip(expect) {
        assert_eq!(step.position, oracle.position);
        assert_eq!(step.token, oracle.token);
        assert!(
            max_abs(&step.logits, &oracle.logits) < TOL,
            "logits at {}",
            step.position
        );
        assert!(
            max_abs(&step.hidden, &oracle.hidden) < TOL,
            "hidden at {}",
            step.position
        );
        assert_eq!(step.lane_hiddens.len(), oracle.lane_hiddens.len());
        for (lane, (got_h, exp_h)) in step
            .lane_hiddens
            .iter()
            .zip(&oracle.lane_hiddens)
            .enumerate()
        {
            assert!(
                max_abs(got_h, exp_h) < TOL,
                "lane {lane} hidden at {}",
                step.position
            );
        }
        for (lane, (got_l, exp_l)) in step.lane_logits.iter().zip(&oracle.lane_logits).enumerate() {
            assert!(
                max_abs(got_l, exp_l) < TOL,
                "lane {lane} logits at {}",
                step.position
            );
        }
    }
}

fn run_incremental(
    reference: &RecurloopReference,
    config: &RecurloopConfig,
    mode: DecodeMode,
    prompt: &[u32],
    generated: &[u32],
) -> Vec<super::StepResult> {
    let mut cache = KvArena::try_new(config, mode, config.max_position_embeddings).unwrap();
    let mut steps = reference.prefill(&mut cache, prompt).unwrap();
    for &token in generated {
        steps.push(reference.decode_one(&mut cache, token).unwrap());
    }
    steps
}

#[test]
fn rejects_malformed_shapes() {
    let mut bad = params(2, 8, 2, 8, 8);
    bad.passes = 0;
    assert!(matches!(
        RecurloopConfig::try_new(&bad).unwrap_err(),
        RecurloopError::InvalidParam { name: "passes", .. }
    ));
    let mut bad = params(2, 8, 2, 8, 8);
    bad.core_iterations = 0;
    assert!(matches!(
        RecurloopConfig::try_new(&bad).unwrap_err(),
        RecurloopError::InvalidParam {
            name: "core_iterations",
            ..
        }
    ));
    let mut bad = params(2, 8, 2, 8, 8);
    bad.stage_depth = 0;
    assert!(matches!(
        RecurloopConfig::try_new(&bad).unwrap_err(),
        RecurloopError::InvalidParam {
            name: "stage_depth",
            ..
        }
    ));
    let bad = params(2, 8, 2, 8, 3);
    assert!(matches!(
        RecurloopConfig::try_new(&bad).unwrap_err(),
        RecurloopError::InvalidParam {
            name: "num_kv_heads",
            ..
        }
    ));
    let mut bad = params(2, 8, 2, 4, 4);
    bad.head_dim = Some(7);
    bad.hidden_size = 28;
    assert!(matches!(
        RecurloopConfig::try_new(&bad).unwrap_err(),
        RecurloopError::InvalidParam {
            name: "head_dim",
            ..
        }
    ));
    let mut bad = params(2, 8, 2, 4, 4);
    bad.hidden_size = 16;
    assert!(matches!(
        RecurloopConfig::try_new(&bad).unwrap_err(),
        RecurloopError::InvalidParam {
            name: "hidden_size",
            ..
        }
    ));
    let mut bad = params(2, 8, 2, 4, 4);
    bad.eos_token_id = Some(32);
    assert!(matches!(
        RecurloopConfig::try_new(&bad).unwrap_err(),
        RecurloopError::InvalidParam {
            name: "eos_token_id",
            ..
        }
    ));
    let mut bad = params(2, 8, 2, 4, 4);
    bad.norm_eps = Some(0.0);
    assert!(RecurloopConfig::try_new(&bad).is_err());
    let mut bad = params(2, 8, 2, 4, 4);
    bad.norm_eps = Some(f32::NAN);
    assert!(RecurloopConfig::try_new(&bad).is_err());
    let mut bad = params(2, 8, 2, 4, 4);
    bad.max_position_embeddings = 0;
    assert!(RecurloopConfig::try_new(&bad).is_err());
    let mut bad = params(2, 8, 2, 4, 4);
    bad.mlp_size = Some(0);
    assert!(RecurloopConfig::try_new(&bad).is_err());
    let mut bad = params(1, 1, 1, 4, 4);
    bad.core_iterations = usize::MAX;
    assert!(matches!(
        RecurloopConfig::try_new(&bad).unwrap_err(),
        RecurloopError::Overflow { .. }
    ));
}

#[test]
fn estimate_refuses_capacity_and_overflow() {
    let config = cfg(2, 8, 2, 4, 4);
    let err = config
        .estimate_kv_bytes(0, DecodeMode::Cached, 2)
        .unwrap_err();
    assert!(matches!(err, RecurloopError::Capacity { capacity: 0, .. }));
    let err = config
        .estimate_kv_bytes(17, DecodeMode::FullPrefixParallelKv, 2)
        .unwrap_err();
    assert!(matches!(
        err,
        RecurloopError::Capacity {
            capacity: 17,
            max_position_embeddings: 16
        }
    ));
    assert!(matches!(
        config
            .estimate_kv_bytes(8, DecodeMode::Cached, 0)
            .unwrap_err(),
        RecurloopError::InvalidParam {
            name: "elem_bytes",
            ..
        }
    ));
    assert!(matches!(
        config
            .estimate_kv_bytes(8, DecodeMode::FullPrefixParallelKv, u64::MAX)
            .unwrap_err(),
        RecurloopError::Overflow { .. }
    ));
    assert!(KvArena::try_new(&config, DecodeMode::Cached, 17).is_err());
}

#[test]
fn memory_table_matches_published_widths() {
    let cases = [
        (1024, 2, 2048, 8, 512_u64, 41_943_040_u64, 83_886_080_u64),
        (1536, 4, 4096, 12, 512, 125_829_120, 251_658_240),
        (2048, 8, 8192, 16, 8192, 5_368_709_120, 10_737_418_240),
    ];
    for (width, depth, ctx, heads, capacity, cached, full) in cases {
        let config = RecurloopConfig::try_new(&RecurloopParams {
            vocab_size: 32_768,
            hidden_size: width,
            mlp_size: Some(width * 4),
            stage_depth: depth,
            num_heads: heads,
            num_kv_heads: heads,
            head_dim: Some(128),
            max_position_embeddings: ctx,
            core_iterations: 8,
            passes: 2,
            norm_eps: Some(1e-5),
            hc_norm_eps: Some(1e-6),
            feedback_alpha: Some(0.3),
            eos_token_id: Some(1),
            tie_word_embeddings: true,
        })
        .unwrap();
        assert_eq!(
            config
                .estimate_kv_bytes(capacity, DecodeMode::Cached, 2)
                .unwrap(),
            cached
        );
        assert_eq!(
            config
                .estimate_kv_bytes(capacity, DecodeMode::FullPrefixParallelKv, 2)
                .unwrap(),
            full
        );
    }
    let full_mha = 10_737_418_240_u64;
    assert_eq!(full_mha, 10 * 1024 * 1024 * 1024);
    let gqa = RecurloopConfig::try_new(&RecurloopParams {
        vocab_size: 32_768,
        hidden_size: 2048,
        mlp_size: Some(8192),
        stage_depth: 8,
        num_heads: 16,
        num_kv_heads: 4,
        head_dim: Some(128),
        max_position_embeddings: 8192,
        core_iterations: 8,
        passes: 2,
        norm_eps: None,
        hc_norm_eps: None,
        feedback_alpha: None,
        eos_token_id: None,
        tie_word_embeddings: true,
    })
    .unwrap();
    let gqa_bytes = gqa
        .estimate_kv_bytes(8192, DecodeMode::FullPrefixParallelKv, 2)
        .unwrap();
    assert_eq!(gqa_bytes * 4, full_mha);
    assert_eq!(gqa_bytes, 2_684_354_560);
}

#[test]
fn schema_counts_shapes_and_rejects_a_bad_manifest() {
    let expect = [(2, 154), (4, 298), (8, 586)];
    for (depth, count) in expect {
        let width = depth * 512;
        let config = RecurloopConfig::try_new(&RecurloopParams {
            vocab_size: 32_768,
            hidden_size: width,
            mlp_size: None,
            stage_depth: depth,
            num_heads: width.checked_div(128).unwrap(),
            num_kv_heads: width.checked_div(128).unwrap(),
            head_dim: None,
            max_position_embeddings: depth * 1024,
            core_iterations: 8,
            passes: 2,
            norm_eps: None,
            hc_norm_eps: None,
            feedback_alpha: None,
            eos_token_id: None,
            tie_word_embeddings: true,
        })
        .unwrap();
        let specs = tensor_schema(&config).unwrap();
        assert_eq!(specs.len(), count);
        let freqs = specs
            .iter()
            .find(|spec| spec.name == "base.freqs_cis")
            .unwrap();
        assert_eq!(
            freqs.shape,
            vec![1, config.max_position_embeddings, 1, 64, 2]
        );
        assert!(specs.iter().all(|spec| spec.name != "base.lm_head.weight"));
        let declared = specs
            .iter()
            .map(|spec| DeclaredTensor {
                name: spec.name.as_str(),
                shape: spec.shape.as_slice(),
            })
            .collect::<Vec<_>>();
        validate_schema(&config, &declared).unwrap();
    }
    let config = cfg(2, 1, 1, 4, 4);
    let mut specs = tensor_schema(&config).unwrap();
    let declared = specs
        .iter()
        .map(|spec| DeclaredTensor {
            name: spec.name.as_str(),
            shape: spec.shape.as_slice(),
        })
        .collect::<Vec<_>>();
    let mut missing = declared.clone();
    missing.pop();
    assert!(validate_schema(&config, &missing).is_err());
    let mut extra = declared.clone();
    extra.push(DeclaredTensor {
        name: "base.extra",
        shape: &[1],
    });
    assert!(validate_schema(&config, &extra).is_err());
    let dup = vec![declared[0], declared[0]];
    assert!(validate_schema(&config, &dup).is_err());
    specs[0].shape = vec![3, 3];
    let wrong = specs
        .iter()
        .map(|spec| DeclaredTensor {
            name: spec.name.as_str(),
            shape: spec.shape.as_slice(),
        })
        .collect::<Vec<_>>();
    assert!(validate_schema(&config, &wrong).is_err());

    let mut untied = params(1, 1, 1, 4, 4);
    untied.tie_word_embeddings = false;
    let untied = RecurloopConfig::try_new(&untied).unwrap();
    let specs = tensor_schema(&untied).unwrap();
    assert!(specs.iter().any(|spec| spec.name == "base.lm_head.weight"));

    let gqa = cfg(2, 8, 1, 8, 2);
    let specs = tensor_schema(&gqa).unwrap();
    let key = specs
        .iter()
        .find(|spec| spec.name == "base.transformer.prelude.0.attn.c_k.weight")
        .unwrap();
    let query = specs
        .iter()
        .find(|spec| spec.name == "base.transformer.prelude.0.attn.c_q.weight")
        .unwrap();
    assert_eq!(key.shape, vec![16, 64]);
    assert_eq!(query.shape, vec![64, 64]);
    let wide = RecurloopConfig::try_new(&RecurloopParams {
        vocab_size: 32_768,
        hidden_size: 2048,
        mlp_size: Some(8192),
        stage_depth: 8,
        num_heads: 16,
        num_kv_heads: 4,
        head_dim: Some(128),
        max_position_embeddings: 8192,
        core_iterations: 8,
        passes: 2,
        norm_eps: None,
        hc_norm_eps: None,
        feedback_alpha: None,
        eos_token_id: None,
        tie_word_embeddings: true,
    })
    .unwrap();
    let specs = tensor_schema(&wide).unwrap();
    assert_eq!(specs.len(), 586);
    let key = specs
        .iter()
        .find(|spec| spec.name == "base.transformer.core_block.7.attn.c_v.weight")
        .unwrap();
    assert_eq!(key.shape, vec![512, 2048]);
}

#[test]
fn slots_are_unique_and_lanes_do_not_alias() {
    let config = cfg(3, 4, 2, 4, 4);
    assert_eq!(config.slots_per_lane().unwrap(), (1 + 4 + 1) * 2);
    let mut seen = Vec::new();
    for block in 0..2 {
        seen.push(slot_index(&config, KvSection::Prelude, block).unwrap());
        for iter in 0..4 {
            seen.push(slot_index(&config, KvSection::Core(iter), block).unwrap());
        }
        seen.push(slot_index(&config, KvSection::Coda, block).unwrap());
    }
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), config.slots_per_lane().unwrap());
    assert!(slot_index(&config, KvSection::Core(4), 0).is_err());
    assert!(slot_index(&config, KvSection::Prelude, 2).is_err());

    let mut cache = KvArena::try_new(&config, DecodeMode::FullPrefixParallelKv, 8).unwrap();
    cache.audit_lanes().unwrap();
    assert!(cache.copy_lane_kv(1, 1).is_err());
    cache.copy_lane_kv(1, 0).unwrap();
    assert!(cache.scale_k(3, 0, 0, 1.0).is_err());
    assert!(cache.scale_k(0, 0, 8, 1.0).is_err());
    assert!(cache.hidden(0, 0).is_err());
    let other = KvArena::try_new(&config, DecodeMode::Cached, 8).unwrap();
    assert!(cache.restore(&other).is_err());
}

#[test]
fn full_prefix_matches_pass_major_recompute() {
    let prompt = [3_u32, 4, 5];
    let generated = [6_u32, 7];
    for passes in [1_usize, 2, 3] {
        for iters in [1_usize, 4, 8] {
            let (config, reference) = model(passes, iters, 1, 4, 4);
            let got = run_incremental(
                &reference,
                &config,
                DecodeMode::FullPrefixParallelKv,
                &prompt,
                &generated,
            );
            let mut all = prompt.to_vec();
            all.extend_from_slice(&generated);
            let expect = reference.recompute_full_prefix(&all).unwrap();
            assert_steps_close(&got, &expect);
        }
    }
    let (config, reference) = model(2, 2, 2, 4, 4);
    let prompt = [3_u32, 4, 5];
    let generated = [6_u32, 8];
    let got = run_incremental(
        &reference,
        &config,
        DecodeMode::FullPrefixParallelKv,
        &prompt,
        &generated,
    );
    let expect = reference.recompute_full_prefix(&[3, 4, 5, 6, 8]).unwrap();
    assert_steps_close(&got, &expect);
}

#[test]
fn cached_matches_rolling_recompute() {
    let prompt = [3_u32, 4, 5];
    let generated = [6_u32, 7];
    for passes in [1_usize, 2, 3] {
        for iters in [1_usize, 4, 8] {
            let (config, reference) = model(passes, iters, 1, 4, 4);
            let got = run_incremental(&reference, &config, DecodeMode::Cached, &prompt, &generated);
            let mut all = prompt.to_vec();
            all.extend_from_slice(&generated);
            let expect = reference.recompute_cached(&all, prompt.len()).unwrap();
            assert_steps_close(&got, &expect);
        }
    }
}

#[test]
fn chunked_full_prefix_matches_one_prefill() {
    let (config, reference) = model(2, 2, 1, 4, 4);
    let mut chunked = KvArena::try_new(&config, DecodeMode::FullPrefixParallelKv, 16).unwrap();
    let mut once = KvArena::try_new(&config, DecodeMode::FullPrefixParallelKv, 16).unwrap();
    let first = reference.prefill(&mut chunked, &[3, 4]).unwrap();
    let second = reference.prefill(&mut chunked, &[5, 6]).unwrap();
    let whole = reference.prefill(&mut once, &[3, 4, 5, 6]).unwrap();
    let mut joined = first;
    joined.extend(second);
    assert_steps_close(&joined, &whole);
    assert_eq!(chunked.cursor(), 4);
}

#[test]
fn eos_zeros_feedback_and_keeps_attention() {
    let (config, reference) = model(2, 2, 1, 4, 4);
    let embed = {
        let token = 5_u32;
        let huge = vec![9.0_f32; config.hidden_size];
        let plain = reference
            .second_stream(token, Some(&huge), 0, Some(4), true)
            .unwrap();
        let after_eos = reference
            .second_stream(token, Some(&huge), 2, Some(1), true)
            .unwrap();
        let live = reference
            .second_stream(token, Some(&huge), 2, Some(4), true)
            .unwrap();
        assert_eq!(plain, after_eos);
        assert!(max_abs(&plain, &live) > 1e-4);
        plain
    };
    assert_eq!(embed.len(), config.hidden_size);

    let mut cache = KvArena::try_new(&config, DecodeMode::FullPrefixParallelKv, 16).unwrap();
    reference.prefill(&mut cache, &[4, 1]).unwrap();
    let fork = cache.fork();
    let clean = reference.decode_one(&mut cache, 5).unwrap();
    let mut masked = fork.fork();
    for lane in 0..masked.lanes() {
        for pos in 0..masked.cursor() {
            masked
                .write_hidden(lane, pos, &vec![50.0; config.hidden_size])
                .unwrap();
        }
    }
    let ignored = reference.decode_one(&mut masked, 5).unwrap();
    assert_eq!(clean.logits, ignored.logits);
    assert_eq!(clean.hidden, ignored.hidden);

    let mut attended = fork;
    for lane in 0..attended.lanes() {
        for slot in 0..attended.slots() {
            attended.scale_k(lane, slot, 0, 0.0).unwrap();
        }
    }
    let changed = reference.decode_one(&mut attended, 5).unwrap();
    assert!(max_abs(&clean.logits, &changed.logits) > 1e-5);

    let with_early = reference.recompute_full_prefix(&[4, 1, 5]).unwrap();
    let other_early = reference.recompute_full_prefix(&[7, 1, 5]).unwrap();
    assert!(max_abs(&with_early[2].logits, &other_early[2].logits) > 1e-5);
    let _ = embed;
}

#[test]
fn grouped_query_matches_and_uses_one_quarter_of_the_bank() {
    let (config, reference) = model(2, 8, 1, 8, 2);
    let mha = cfg(2, 8, 1, 8, 8);
    let gqa_bytes = config
        .estimate_kv_bytes(16, DecodeMode::FullPrefixParallelKv, 2)
        .unwrap();
    let mha_bytes = mha
        .estimate_kv_bytes(16, DecodeMode::FullPrefixParallelKv, 2)
        .unwrap();
    assert_eq!(gqa_bytes * 4, mha_bytes);
    let prompt = [3_u32, 4, 5];
    let generated = [6_u32];
    for mode in [DecodeMode::Cached, DecodeMode::FullPrefixParallelKv] {
        let got = run_incremental(&reference, &config, mode, &prompt, &generated);
        let expect = match mode {
            DecodeMode::Cached => reference.recompute_cached(&[3, 4, 5, 6], 3).unwrap(),
            DecodeMode::FullPrefixParallelKv => {
                reference.recompute_full_prefix(&[3, 4, 5, 6]).unwrap()
            }
        };
        assert_steps_close(&got, &expect);
    }
}

#[test]
fn empty_and_single_token_prompts_match() {
    for mode in [DecodeMode::Cached, DecodeMode::FullPrefixParallelKv] {
        let (config, reference) = model(2, 2, 1, 4, 4);
        let empty = run_incremental(&reference, &config, mode, &[], &[6, 7]);
        let expect = match mode {
            DecodeMode::Cached => reference.recompute_cached(&[6, 7], 0).unwrap(),
            DecodeMode::FullPrefixParallelKv => reference.recompute_full_prefix(&[6, 7]).unwrap(),
        };
        assert_steps_close(&empty, &expect);
        let one = run_incremental(&reference, &config, mode, &[6], &[]);
        let expect = match mode {
            DecodeMode::Cached => reference.recompute_cached(&[6], 1).unwrap(),
            DecodeMode::FullPrefixParallelKv => reference.recompute_full_prefix(&[6]).unwrap(),
        };
        assert_steps_close(&one, &expect);
        assert_eq!(one.len(), 1);
    }
}

#[test]
fn repeated_runs_are_identical() {
    let (_config, reference) = model(2, 4, 1, 4, 4);
    let tokens = [3_u32, 4, 1, 5, 6];
    let first = reference.recompute_full_prefix(&tokens).unwrap();
    let second = reference.recompute_full_prefix(&tokens).unwrap();
    assert_steps_close(&first, &second);
    for (a, b) in first.iter().zip(&second) {
        assert_eq!(a.logits, b.logits);
        assert_eq!(a.hidden, b.hidden);
    }
    let cached_a = reference.recompute_cached(&tokens, 3).unwrap();
    let cached_b = reference.recompute_cached(&tokens, 3).unwrap();
    assert_eq!(
        cached_a
            .iter()
            .map(|step| step.logits.clone())
            .collect::<Vec<_>>(),
        cached_b
            .iter()
            .map(|step| step.logits.clone())
            .collect::<Vec<_>>()
    );
}

#[test]
fn fork_and_reset_keep_prefix_state() {
    let (config, reference) = model(2, 2, 1, 4, 4);
    let mut cache = KvArena::try_new(&config, DecodeMode::FullPrefixParallelKv, 16).unwrap();
    reference.prefill(&mut cache, &[3, 4]).unwrap();
    let mut branch = cache.fork();
    let left = reference.decode_one(&mut cache, 5).unwrap();
    let right = reference.decode_one(&mut branch, 6).unwrap();
    assert_eq!(branch.cursor(), 3);
    assert_eq!(cache.cursor(), 3);
    assert_ne!(cache.tokens().last(), branch.tokens().last());
    let left_oracle = reference.recompute_full_prefix(&[3, 4, 5]).unwrap();
    let right_oracle = reference.recompute_full_prefix(&[3, 4, 6]).unwrap();
    assert!(max_abs(&left.logits, &left_oracle[2].logits) < TOL);
    assert!(max_abs(&right.logits, &right_oracle[2].logits) < TOL);

    cache.reset();
    assert_eq!(cache.cursor(), 0);
    let again = reference.prefill(&mut cache, &[3, 4, 5]).unwrap();
    assert_steps_close(&again, &left_oracle);
    let mut cached = KvArena::try_new(&config, DecodeMode::Cached, 16).unwrap();
    reference.prefill(&mut cached, &[3, 4]).unwrap();
    assert!(reference.prefill(&mut cached, &[5]).is_err());
    cached.reset();
    reference.prefill(&mut cached, &[3, 4]).unwrap();
    assert_eq!(cached.cursor(), 2);
}

#[test]
fn lane_write_does_not_change_another_lane() {
    let (config, reference) = model(2, 1, 1, 4, 4);
    let mut cache = KvArena::try_new(&config, DecodeMode::FullPrefixParallelKv, 8).unwrap();
    reference.prefill(&mut cache, &[3, 4, 5]).unwrap();
    let before = cache.read_k(0, 0, 0).unwrap();
    assert!(before.iter().any(|value| *value != 0.0));
    cache.scale_k(1, 0, 0, 0.0).unwrap();
    assert_eq!(cache.read_k(0, 0, 0).unwrap(), before);
    assert!(
        cache
            .read_k(1, 0, 0)
            .unwrap()
            .iter()
            .all(|value| *value == 0.0)
    );
}

#[test]
fn rope_and_grouped_query_attention_match_a_direct_definition() {
    let mut row = [1.0_f32, 0.0];
    rope_adjacent(1, 2, &[0.0, 1.0], &mut row);
    assert!((row[0] - 0.0).abs() < 1e-6);
    assert!((row[1] - 1.0).abs() < 1e-6);

    let q = [0.2_f32, 0.0, 0.0, 0.2, 0.1, -0.1, -0.2, 0.2];
    let v = [1.0_f32, 2.0, 3.0, 4.0];
    let k = [0.5_f32, 0.0, -0.5, 0.25];
    let out = causal_gqa(&q, &k, &v, 4, 2, 2);
    assert_eq!(out, vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);

    let q = [1.0_f32, 0.0, 0.0, 1.0];
    let k = [1.0_f32, 0.0, 0.0, 1.0];
    let v = [2.0_f32, 0.0, 0.0, 3.0];
    let got = causal_gqa(&q, &k, &v, 2, 1, 2);
    let scale = 1.0 / 2.0_f64.sqrt();
    let sum = 1.0 + (-scale).exp();
    let w_lo = ((-scale).exp()) / sum;
    let w_hi = 1.0 / sum;
    let expect = [
        num::narrow(2.0 * w_hi),
        num::narrow(3.0 * w_lo),
        num::narrow(2.0 * w_lo),
        num::narrow(3.0 * w_hi),
    ];
    assert!(max_abs(&got, &expect) < 1e-5);
}

#[test]
fn f32_qk_norm_and_hc_rope_stay_in_f32() {
    let mut head = [0.001_f32, 0.0];
    normalize_qk(&mut head, 1, 2);
    let with_epsilon = qk_component(0.001, f32::EPSILON);
    let with_model_eps = qk_component(0.001, 1e-5);
    assert_eq!(head[0].to_bits(), with_epsilon.to_bits());
    assert_eq!(head[1].to_bits(), 0.0_f32.to_bits());
    assert!((with_epsilon - 1.270_811_9).abs() < 1e-6);
    assert!((with_model_eps - 0.308_606_7).abs() < 1e-6);
    assert_ne!(head[0].to_bits(), with_model_eps.to_bits());

    let cos = narrow_trig(0.017_f64.cos());
    let sin = narrow_trig(0.017_f64.sin());
    let x0 = 0.017_f32;
    let x1 = 0.5_f32;
    let mut row = [x0, x1];
    rope_adjacent(1, 2, &[cos, sin], &mut row);
    let staged0 = x0 * cos - x1 * sin;
    let staged1 = x0 * sin + x1 * cos;
    let wide0 = (f64::from(x0) * f64::from(cos) - f64::from(x1) * f64::from(sin)) as f32;
    assert_eq!(row[0].to_bits(), staged0.to_bits());
    assert_eq!(row[1].to_bits(), staged1.to_bits());
    assert_ne!(row[0].to_bits(), wide0.to_bits());

    let coeff = hc_coeff(1.0, 0.3, 3.0);
    let coeff_f32 = 1.0_f32 + 0.3_f32 * 3.0_f32.tanh();
    let coeff_f64 = (1.0_f64 + 0.3_f64 * 3.0_f64.tanh()) as f32;
    assert_eq!(coeff.to_bits(), coeff_f32.to_bits());
    assert_ne!(coeff.to_bits(), coeff_f64.to_bits());

    let a0 = std::hint::black_box(0.1_f32);
    let h0 = std::hint::black_box(0.1_f32);
    let a1 = std::hint::black_box(0.3_f32);
    let h1 = std::hint::black_box(0.3_f32);
    let mixed = hc_mix(a0, h0, a1, h1);
    let mixed_f32 = a0 * h0 + a1 * h1;
    let mixed_f64 = (f64::from(a0) * f64::from(h0) + f64::from(a1) * f64::from(h1)) as f32;
    assert_eq!(mixed.to_bits(), mixed_f32.to_bits());
    assert_ne!(mixed.to_bits(), mixed_f64.to_bits());
}

fn qk_component(value: f32, eps: f32) -> f32 {
    let square = f64::from(value) * f64::from(value);
    let rms = (square / 2.0 + f64::from(eps)).sqrt();
    (f64::from(value) / rms) as f32
}

fn narrow_trig(value: f64) -> f32 {
    value as f32
}

#[test]
fn cached_decode_refuses_a_mismatched_arena_without_moving_the_cursor() {
    let (config, reference) = model(2, 1, 1, 4, 4);
    let other = cfg(2, 2, 1, 4, 4);
    assert_ne!(
        config.slots_per_lane().unwrap(),
        other.slots_per_lane().unwrap()
    );
    let mut cache = KvArena::try_new(&other, DecodeMode::Cached, 8).unwrap();
    let before = cache.fork();
    assert!(reference.prefill(&mut cache, &[3, 4]).is_err());
    assert_eq!(cache.cursor(), before.cursor());
    assert_eq!(cache.tokens(), before.tokens());
    assert!(reference.decode_one(&mut cache, 3).is_err());
    assert_eq!(cache.cursor(), before.cursor());
    assert_eq!(cache.tokens(), before.tokens());
    assert_eq!(
        cache.read_k(0, 0, 0).unwrap(),
        before.read_k(0, 0, 0).unwrap()
    );
}

#[test]
fn restore_refuses_same_slot_count_with_a_different_stage_layout() {
    let wide = cfg(2, 1, 2, 4, 4);
    let deep = cfg(2, 4, 1, 4, 4);
    assert_eq!(wide.slots_per_lane().unwrap(), 6);
    assert_eq!(deep.slots_per_lane().unwrap(), 6);
    let wide_model = RecurloopReference::synthetic(&wide, 3).unwrap();
    let deep_model = RecurloopReference::synthetic(&deep, 3).unwrap();
    let mut source = KvArena::try_new(&wide, DecodeMode::FullPrefixParallelKv, 8).unwrap();
    wide_model.prefill(&mut source, &[3, 4]).unwrap();
    assert_eq!(source.cursor(), 2);
    let snapshot = source.fork();
    let mut destination = KvArena::try_new(&deep, DecodeMode::FullPrefixParallelKv, 8).unwrap();
    let before = destination.fork();
    assert!(destination.restore(&snapshot).is_err());
    assert_eq!(destination.cursor(), before.cursor());
    assert_eq!(destination.tokens(), before.tokens());
    assert_eq!(
        destination.read_k(0, 0, 0).unwrap(),
        before.read_k(0, 0, 0).unwrap()
    );
    let source_k = source.read_k(0, 0, 0).unwrap();
    assert!(deep_model.decode_one(&mut source, 5).is_err());
    assert_eq!(source.cursor(), 2);
    assert_eq!(source.read_k(0, 0, 0).unwrap(), source_k);
    assert!(deep_model.prefill(&mut source, &[5]).is_err());
    assert_eq!(source.cursor(), 2);
}

#[test]
fn injected_initial_state_matches_both_schedules() {
    let (config, plain) = model(2, 2, 1, 4, 4);
    let mut injected = plain.clone();
    let width = config.passes * config.max_position_embeddings * config.hidden_size;
    let mut bank = vec![0.0_f32; width];
    for pass in 0..config.passes {
        for pos in 0..config.max_position_embeddings {
            let row = (pass * config.max_position_embeddings + pos) * config.hidden_size;
            for dim in 0..config.hidden_size {
                let signed = (dim % 2) as f32 * 2.0 - 1.0;
                bank[row + dim] = signed * (0.35 + 0.05 * pass as f32 + 0.01 * pos as f32);
            }
        }
    }
    let mut idle = KvArena::try_new(&config, DecodeMode::Cached, 4).unwrap();
    let previous = injected.initial_state().to_vec();
    assert!(
        injected
            .set_initial_state(&mut idle, &bank[..bank.len() - 1])
            .is_err()
    );
    assert!(
        injected
            .set_initial_state(&mut idle, &vec![f32::NAN; width])
            .is_err()
    );
    assert_eq!(injected.initial_state(), previous.as_slice());
    assert_eq!(idle.cursor(), 0);
    injected.set_initial_state(&mut idle, &bank).unwrap();
    assert_eq!(injected.initial_state(), bank.as_slice());

    let prompt = [3_u32, 4, 5];
    let generated = [6_u32, 7];
    let tokens = [3_u32, 4, 5, 6, 7];
    let full = run_incremental(
        &injected,
        &config,
        DecodeMode::FullPrefixParallelKv,
        &prompt,
        &generated,
    );
    let full_oracle = injected.recompute_full_prefix(&tokens).unwrap();
    assert_steps_close(&full, &full_oracle);
    let cached = run_incremental(&injected, &config, DecodeMode::Cached, &prompt, &generated);
    let cached_oracle = injected.recompute_cached(&tokens, prompt.len()).unwrap();
    assert_steps_close(&cached, &cached_oracle);

    let plain_full = run_incremental(
        &plain,
        &config,
        DecodeMode::FullPrefixParallelKv,
        &prompt,
        &generated,
    );
    assert!(
        max_abs(
            &full.last().unwrap().logits,
            &plain_full.last().unwrap().logits
        ) > 1e-3
    );
    let plain_cached = run_incremental(&plain, &config, DecodeMode::Cached, &prompt, &generated);
    assert!(
        max_abs(
            &cached.last().unwrap().logits,
            &plain_cached.last().unwrap().logits
        ) > 1e-3
    );
}

fn explicit_bank(config: &RecurloopConfig, origin: f32) -> Vec<f32> {
    let width = config.passes * config.max_position_embeddings * config.hidden_size;
    let mut bank = vec![0.0_f32; width];
    for pass in 0..config.passes {
        for pos in 0..config.max_position_embeddings {
            let row = (pass * config.max_position_embeddings + pos) * config.hidden_size;
            for dim in 0..config.hidden_size {
                let signed = if dim % 2 == 0 { 1.0 } else { -1.0 };
                bank[row + dim] = signed * (origin + 0.05 * pass as f32 + 0.01 * pos as f32);
            }
        }
    }
    bank
}

#[test]
fn set_initial_state_refuses_a_live_cache_until_reset() {
    let (config, mut model) = model(2, 1, 1, 4, 4);
    let mut cache = KvArena::try_new(&config, DecodeMode::Cached, 8).unwrap();
    let prompt = [3_u32, 4, 5];
    let previous = model.prefill(&mut cache, &prompt).unwrap();
    let mut twin_cache = cache.fork();
    let twin = model.clone();
    let state = model.initial_state().to_vec();
    let cursor = cache.cursor();
    let tokens = cache.tokens().to_vec();
    let k = cache.read_k(0, 0, 0).unwrap();
    let replacement = explicit_bank(&config, 0.35);
    assert_ne!(replacement, state);
    assert!(model.set_initial_state(&mut cache, &replacement).is_err());
    assert_eq!(model.initial_state(), state.as_slice());
    assert_eq!(cache.cursor(), cursor);
    assert_eq!(cache.tokens(), tokens.as_slice());
    assert_eq!(cache.read_k(0, 0, 0).unwrap(), k);

    let got = model.decode_one(&mut cache, 6).unwrap();
    let expect = twin.decode_one(&mut twin_cache, 6).unwrap();
    assert!(max_abs(&got.logits, &expect.logits) < TOL);
    assert!(max_abs(&got.hidden, &expect.hidden) < TOL);

    cache.reset();
    assert_eq!(cache.cursor(), 0);
    model.set_initial_state(&mut cache, &replacement).unwrap();
    assert_eq!(model.initial_state(), replacement.as_slice());
    let replay = model.prefill(&mut cache, &prompt).unwrap();
    let mut fresh = twin.clone();
    let mut fresh_cache = KvArena::try_new(&config, DecodeMode::Cached, 8).unwrap();
    fresh
        .set_initial_state(&mut fresh_cache, &replacement)
        .unwrap();
    let oracle = fresh.prefill(&mut fresh_cache, &prompt).unwrap();
    assert_steps_close(&replay, &oracle);
    assert!(
        max_abs(
            &replay.last().unwrap().logits,
            &previous.last().unwrap().logits
        ) > 1e-3
    );
}

#[test]
fn restore_refuses_a_snapshot_from_a_different_initial_state() {
    let (config, mut model) = model(2, 1, 1, 4, 4);
    let mut cache = KvArena::try_new(&config, DecodeMode::FullPrefixParallelKv, 8).unwrap();
    let original = model.initial_state().to_vec();
    let replacement = explicit_bank(&config, 0.35);
    assert_ne!(original, replacement);
    model.prefill(&mut cache, &[3, 4]).unwrap();
    let snapshot = cache.fork();
    assert_eq!(snapshot.cursor(), 2);
    cache.reset();
    model.set_initial_state(&mut cache, &replacement).unwrap();
    let k = cache.read_k(0, 0, 0).unwrap();
    assert!(cache.restore(&snapshot).is_err());
    assert_eq!(cache.cursor(), 0);
    assert_eq!(cache.tokens(), &[] as &[u32]);
    assert_eq!(cache.read_k(0, 0, 0).unwrap(), k);
    assert_eq!(model.initial_state(), replacement.as_slice());

    model.set_initial_state(&mut cache, &original).unwrap();
    cache.restore(&snapshot).unwrap();
    assert_eq!(cache.cursor(), snapshot.cursor());
    assert_eq!(cache.tokens(), snapshot.tokens());
    assert_eq!(
        cache.read_k(0, 0, 0).unwrap(),
        snapshot.read_k(0, 0, 0).unwrap()
    );
}

#[test]
fn decode_refuses_a_full_cache_and_a_bad_token() {
    let (config, reference) = model(1, 1, 1, 4, 4);
    let mut cache = KvArena::try_new(&config, DecodeMode::Cached, 1).unwrap();
    reference.decode_one(&mut cache, 3).unwrap();
    assert!(reference.decode_one(&mut cache, 4).is_err());
    assert!(reference.prefill(&mut cache, &[5]).is_err());
    let mut fresh = KvArena::try_new(&config, DecodeMode::FullPrefixParallelKv, 2).unwrap();
    assert!(reference.prefill(&mut fresh, &[99]).is_err());
    assert_eq!(fresh.cursor(), 0);
}

#[test]
fn probe_matches_the_sampled_logits() {
    let (config, reference) = model(2, 2, 1, 4, 4);
    let mut cache = KvArena::try_new(&config, DecodeMode::FullPrefixParallelKv, 8).unwrap();
    let (step, probe) = reference.decode_one_probed(&mut cache, 3).unwrap();
    assert_eq!(probe.logits, step.logits);
    assert_eq!(probe.hidden, step.hidden);
    assert_eq!(probe.router_alpha.len(), 6);
    assert_eq!(probe.router_beta.len(), 2);
    assert_eq!(probe.router_y.len(), config.hidden_size * 3);
    assert_eq!(probe.q.len(), config.hidden_size);
    assert_eq!(probe.k.len(), config.num_kv_heads * config.head_dim);
    assert_eq!(probe.j0.len(), config.hidden_size);
    assert_eq!(probe.j1.len(), config.hidden_size);
    assert_eq!(probe.core_first_s0.len(), config.hidden_size);
    assert_eq!(probe.core_last_s1.len(), config.hidden_size);
    assert_eq!(probe.coda_s0.len(), config.hidden_size);
    assert_eq!(probe.coda_s1.len(), config.hidden_size);
    assert!(probe.router_alpha.iter().all(|value| value.is_finite()));
    assert_eq!(probe.loopcd_s0, [] as [f32; 0]);
    assert_eq!(probe.loopcd_extrap, [] as [f32; 0]);
    assert_eq!(probe.loopcd_out, [] as [f32; 0]);
}

struct CapturedRecord {
    token_pos: u32,
    pass_index: u32,
    layer: LayerRef,
    stage: String,
    layout: String,
    shape: Vec<u32>,
}

#[derive(Default)]
struct CaptureSink {
    records: Vec<CapturedRecord>,
}

impl TraceSink for CaptureSink {
    fn record(&mut self, meta: CheckpointMeta<'_>, _values: &[f32]) -> Result<(), TraceError> {
        self.records.push(CapturedRecord {
            token_pos: meta.token_pos,
            pass_index: meta.pass_index,
            layer: meta.layer,
            stage: meta.stage.to_owned(),
            layout: meta.layout.to_owned(),
            shape: meta.shape.to_vec(),
        });
        Ok(())
    }

    fn record_f64(&mut self, meta: CheckpointMeta<'_>, values: &[f64]) -> Result<(), TraceError> {
        let narrowed: Vec<f32> = values.iter().map(|&v| v as f32).collect();
        self.record(meta, &narrowed)
    }
}

#[test]
fn loopcd_config_validation_and_digest_isolation() {
    let base = cfg(2, 3, 2, 4, 2);
    for bad_omega in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.001, 1.001] {
        assert!(base.clone().with_loopcd(bad_omega, None).is_err());
    }
    for bad_eps in [0.0, -1e-6, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(base.clone().with_loopcd(0.15, Some(bad_eps)).is_err());
    }

    let zero_pos = base.clone().with_loopcd(0.0, None).unwrap();
    let zero_neg = base.clone().with_loopcd(-0.0, None).unwrap();
    assert!(!zero_pos.loopcd_active());
    assert!(!zero_neg.loopcd_active());

    let ref_base = RecurloopReference::synthetic(&base, 7).unwrap();
    let ref_zero = RecurloopReference::synthetic(&zero_pos, 7).unwrap();
    let p_base = PackedWeights::pack(&ref_base, WeightPrecision::Bf16).unwrap();
    let p_zero = PackedWeights::pack(&ref_zero, WeightPrecision::Bf16).unwrap();
    assert_eq!(p_base.checkpoint_digest(), p_zero.checkpoint_digest());
    assert_eq!(
        fixed_bytes(&base, WeightPrecision::Bf16).unwrap(),
        fixed_bytes(&zero_pos, WeightPrecision::Bf16).unwrap()
    );

    // T == 1 keeps LoopCD and PromptSplit inactive, preserving byte-identical digest & scratch.
    let t1 = cfg(2, 1, 2, 4, 2);
    let t1_both = t1
        .clone()
        .with_loopcd(0.5, Some(1e-5))
        .unwrap()
        .with_schedule(DecodeSchedule::PromptSplit)
        .unwrap();
    assert!(!t1_both.loopcd_active());
    assert!(!t1_both.prompt_split_active());
    let p_t1 = PackedWeights::pack(
        &RecurloopReference::synthetic(&t1, 7).unwrap(),
        WeightPrecision::Bf16,
    )
    .unwrap();
    let p_t1_both = PackedWeights::pack(
        &RecurloopReference::synthetic(&t1_both, 7).unwrap(),
        WeightPrecision::Bf16,
    )
    .unwrap();
    assert_eq!(p_t1.checkpoint_digest(), p_t1_both.checkpoint_digest());
    assert_eq!(
        fixed_bytes(&t1, WeightPrecision::Bf16).unwrap(),
        fixed_bytes(&t1_both, WeightPrecision::Bf16).unwrap()
    );

    // Active LoopCD changes digest/CacheKey and adds exactly 2 * passes * d * 4 scratch bytes.
    let cd = base.clone().with_loopcd(0.15, None).unwrap();
    assert!(cd.loopcd_active());
    let p_cd = PackedWeights::pack(
        &RecurloopReference::synthetic(&cd, 7).unwrap(),
        WeightPrecision::Bf16,
    )
    .unwrap();
    assert_ne!(p_base.checkpoint_digest(), p_cd.checkpoint_digest());
    assert_ne!(
        p_base.cache_key(DecodeMode::Cached, 8),
        p_cd.cache_key(DecodeMode::Cached, 8)
    );
    let delta_bytes = fixed_bytes(&cd, WeightPrecision::Bf16).unwrap()
        - fixed_bytes(&base, WeightPrecision::Bf16).unwrap();
    assert_eq!(delta_bytes, (2 * base.passes * base.hidden_size * 4) as u64);

    // Active PromptSplit changes digest/CacheKey without growing scratch.
    let ps = base
        .clone()
        .with_schedule(DecodeSchedule::PromptSplit)
        .unwrap();
    assert!(ps.prompt_split_active());
    let p_ps = PackedWeights::pack(
        &RecurloopReference::synthetic(&ps, 7).unwrap(),
        WeightPrecision::Bf16,
    )
    .unwrap();
    assert_ne!(p_base.checkpoint_digest(), p_ps.checkpoint_digest());
    assert_eq!(
        fixed_bytes(&ps, WeightPrecision::Bf16).unwrap(),
        fixed_bytes(&base, WeightPrecision::Bf16).unwrap()
    );
}

#[test]
fn loopcd_stream_handles_extreme_ieee_754_rows() {
    // Huge finite inputs whose extrapolation overflows f32 still produce finite RMS-matched out.
    let (extrap, out) =
        num::loopcd_stream(&[f32::MAX, -f32::MAX], &[-f32::MAX, f32::MAX], 0.5, 1e-6);
    assert_eq!(extrap, [f32::INFINITY, f32::NEG_INFINITY]);
    assert_eq!(out, [f32::MAX, -f32::MAX]);

    // Mixed-scale cancellation: lane 0 cancels to 0, lane 1 scales by 2^200 cleanly.
    let s = f32::from_bits(1);
    let big = f32::from_bits((127 + 126) << 23);
    let (extrap, out) = num::loopcd_stream(&[big, s], &[3.0 * big, 0.0], 0.5, s);
    assert_eq!(extrap[0], 0.0);
    assert_eq!(out[0], 0.0);
    let expect_lane1 = 1.5_f32 * f32::from_bits((127 + 51) << 23);
    assert_eq!(out[1].to_bits(), expect_lane1.to_bits());

    // e == 0 everywhere returns exact zero (eps prevents 0/0).
    let (extrap, out) = num::loopcd_stream(&[1.0, -2.0, 0.5], &[3.0, -6.0, 1.5], 0.5, 1e-6);
    assert_eq!(extrap, [0.0, 0.0, 0.0]);
    assert_eq!(out, [0.0, 0.0, 0.0]);

    // Denormals stay finite and exact under both default and minimal eps.
    let den = [s, -s, f32::from_bits(2), 0.0];
    let (e_den, o_den) = num::loopcd_stream(&den, &[0.0; 4], 0.5, 1e-6);
    assert!(e_den.iter().all(|v| v.is_finite()));
    assert!(o_den.iter().all(|v| v.is_finite()));
    let (e_min, o_min) = num::loopcd_stream(&den, &[0.0; 4], 0.5, s);
    assert!(e_min.iter().all(|v| v.is_finite()));
    assert!(o_min.iter().all(|v| v.is_finite()));

    // Codex 1a: near-max cancellation stays finite f32::MAX (never overflows to +Inf).
    let p114 = f32::from_bits((127 + 114) << 23);
    let (_, out_1a) = num::loopcd_stream(&[f32::MAX, 0.0], &[p114, 0.0], 0.75, 1e-6);
    assert_eq!(out_1a[0].to_bits(), f32::MAX.to_bits());
    assert_eq!(out_1a[1], 0.0);

    // Codex 1b: 60-bit gap rounds to -2^60 in f64 -> exact 0.0 after extrapolation.
    let p60 = f32::from_bits((127 + 60) << 23);
    let m60 = f32::from_bits((127 - 60) << 23);
    let (e_1b, out_1b) = num::loopcd_stream(&[1.0, 0.0], &[p60, 0.0], m60, s);
    assert_eq!(e_1b, [0.0, 0.0]);
    assert_eq!(out_1b, [0.0, 0.0]);

    // Codex 1c: signed zero preserved when m = -0.0, r = +0.0.
    let (e_1c, out_1c) = num::loopcd_stream(&[-0.0, 1.0], &[0.0, 1.0], 0.5, 1e-6);
    assert_eq!(e_1c[0].to_bits(), 0x8000_0000);
    assert_eq!(out_1c[0].to_bits(), 0x8000_0000);

    // Codex 2: one infinite element in r leaves huge finite sibling extrapolation finite.
    let p127 = f32::from_bits((127 + 127) << 23);
    let (e_2, out_2) = num::loopcd_stream(&[p127, 1.0], &[-f32::MAX, f32::INFINITY], 0.125, 1e-6);
    assert!(e_2[0].is_finite() && (e_2[0] - 2.339_441_2e38).abs() < 1.0e33);
    assert_eq!(e_2[1], f32::NEG_INFINITY);
    assert_eq!(out_2[0].to_bits(), 0);
    assert!(out_2[1].is_nan());

    // Codex 5: documented f64 rounding contract preserves exact -2^-25 residual at omega=f32(1/3).
    let third = 1.0_f32 / 3.0_f32;
    let (e_5, out_5) = num::loopcd_stream(&[1.0; 3], &[4.0; 3], third, 1e-6);
    let neg_2_m25 = -f32::from_bits((127 - 25) << 23);
    assert_eq!(e_5, [neg_2_m25; 3]);
    assert!((out_5[0] + 2.980_233_7e-5).abs() < 1.0e-9);

    // Near-cancellation binary64 midpoint tie: m=[1 + 3*2^-13, 0], r=[2^30, 0], omega=m[0]*2^-30.
    let m_tie = 1.0_f32 + 3.0_f32 * f32::from_bits((127 - 13) << 23);
    let r_tie = f32::from_bits((127 + 30) << 23);
    let om_tie = m_tie * f32::from_bits((127 - 30) << 23);
    let (e_tie, _) = num::loopcd_stream(&[m_tie, 0.0], &[r_tie, 0.0], om_tie, 1e-6);
    assert_eq!(e_tie[0].to_bits(), 0x3080_1802);

    // Non-finite inputs propagate without masking.
    let (_, nan_out) = num::loopcd_stream(&[f32::NAN, 1.0], &[0.0, 0.0], 0.5, 1e-6);
    assert!(nan_out.iter().all(|v| v.is_nan()));
    let (_, inf_out) = num::loopcd_stream(&[f32::INFINITY, 1.0], &[0.0, 0.0], 0.5, 1e-6);
    assert!(inf_out.iter().all(|v| v.is_nan()));
}

#[test]
fn loopcd_reference_gates_zero_t1_and_active_probes() {
    let prompt = [3_u32, 4, 5];
    let generated = [6_u32, 7];
    let tokens = [3_u32, 4, 5, 6, 7];

    // Gate 1A(a): omega = 0.0 and -0.0 are bit-identical to default config.
    let base_cfg = cfg(2, 3, 2, 4, 2);
    let base_model = RecurloopReference::synthetic(&base_cfg, 19).unwrap();
    for omega in [0.0_f32, -0.0_f32] {
        let zero_cfg = base_cfg.clone().with_loopcd(omega, None).unwrap();
        let zero_model = RecurloopReference::synthetic(&zero_cfg, 19).unwrap();
        for mode in [DecodeMode::FullPrefixParallelKv, DecodeMode::Cached] {
            let mut c_base = KvArena::try_new(&base_cfg, mode, 16).unwrap();
            let mut c_zero = KvArena::try_new(&zero_cfg, mode, 16).unwrap();
            let pre_base = base_model.prefill(&mut c_base, &prompt).unwrap();
            let pre_zero = zero_model.prefill(&mut c_zero, &prompt).unwrap();
            assert_eq!(pre_base, pre_zero);
            let (s_base, p_base) = base_model.decode_one_probed(&mut c_base, 6).unwrap();
            let (s_zero, p_zero) = zero_model.decode_one_probed(&mut c_zero, 6).unwrap();
            assert_eq!(s_base, s_zero);
            assert_eq!(p_base, p_zero);
            assert_eq!(p_zero.loopcd_out, [] as [f32; 0]);
        }
    }

    // Gate 1A(b): T = 1 with omega = 0.5 is bit-identical to T = 1 plain.
    let t1_cfg = cfg(2, 1, 2, 4, 2);
    let t1_cd_cfg = t1_cfg.clone().with_loopcd(0.5, None).unwrap();
    let t1_model = RecurloopReference::synthetic(&t1_cfg, 23).unwrap();
    let t1_cd_model = RecurloopReference::synthetic(&t1_cd_cfg, 23).unwrap();
    let mut c1 = KvArena::try_new(&t1_cfg, DecodeMode::FullPrefixParallelKv, 8).unwrap();
    let mut c2 = KvArena::try_new(&t1_cd_cfg, DecodeMode::FullPrefixParallelKv, 8).unwrap();
    assert_eq!(
        t1_model.prefill(&mut c1, &prompt).unwrap(),
        t1_cd_model.prefill(&mut c2, &prompt).unwrap()
    );
    assert_eq!(
        t1_model.decode_one_probed(&mut c1, 6).unwrap(),
        t1_cd_model.decode_one_probed(&mut c2, 6).unwrap()
    );

    // Active T = 3, omega = 0.15: uniform prefill+decode matches full & cached recompute,
    // and probe records exact [2, d] loopcd.{s0,extrap,out}.
    let cd_cfg = base_cfg.clone().with_loopcd(0.15, None).unwrap();
    let cd_model = RecurloopReference::synthetic(&cd_cfg, 19).unwrap();
    let inc_full = run_incremental(
        &cd_model,
        &cd_cfg,
        DecodeMode::FullPrefixParallelKv,
        &prompt,
        &generated,
    );
    let oracle_full = cd_model.recompute_full_prefix(&tokens).unwrap();
    assert_steps_close(&inc_full, &oracle_full);

    let inc_cached = run_incremental(&cd_model, &cd_cfg, DecodeMode::Cached, &prompt, &generated);
    let oracle_cached = cd_model.recompute_cached(&tokens, prompt.len()).unwrap();
    assert_steps_close(&inc_cached, &oracle_cached);

    let plain_full = base_model.recompute_full_prefix(&tokens).unwrap();
    assert!(
        max_abs(
            &inc_full.last().unwrap().logits,
            &plain_full.last().unwrap().logits
        ) > 1e-4
    );

    let mut cache = KvArena::try_new(&cd_cfg, DecodeMode::FullPrefixParallelKv, 16).unwrap();
    cd_model.prefill(&mut cache, &prompt).unwrap();
    let (_step, probe) = cd_model.decode_one_probed(&mut cache, 6).unwrap();
    let d = cd_cfg.hidden_size;
    assert_eq!(probe.loopcd_s0.len(), 2 * d);
    assert_eq!(probe.loopcd_extrap.len(), 2 * d);
    assert_eq!(probe.loopcd_out.len(), 2 * d);
    assert_eq!(&probe.loopcd_s0[..d], probe.core_first_s0.as_slice());
    assert_eq!(&probe.loopcd_s0[d..], probe.core_first_s1.as_slice());
    let (e0, o0) = num::loopcd_stream(
        &probe.core_last_s0,
        &probe.core_first_s0,
        cd_cfg.loopcd_omega,
        cd_cfg.loopcd_eps,
    );
    let (e1, o1) = num::loopcd_stream(
        &probe.core_last_s1,
        &probe.core_first_s1,
        cd_cfg.loopcd_omega,
        cd_cfg.loopcd_eps,
    );
    assert_eq!(&probe.loopcd_extrap[..d], e0.as_slice());
    assert_eq!(&probe.loopcd_extrap[d..], e1.as_slice());
    assert_eq!(&probe.loopcd_out[..d], o0.as_slice());
    assert_eq!(&probe.loopcd_out[d..], o1.as_slice());

    let mut sink = CaptureSink::default();
    record_stage_probe(&mut sink, &cd_cfg, 3, 1, &probe).unwrap();
    assert_eq!(sink.records.len(), 20);
    let loopcd_records: Vec<_> = sink
        .records
        .iter()
        .filter(|r| r.stage.starts_with("loopcd."))
        .collect();
    assert_eq!(loopcd_records.len(), 3);
    for (rec, name) in loopcd_records
        .iter()
        .zip(["loopcd.s0", "loopcd.extrap", "loopcd.out"])
    {
        assert_eq!(rec.token_pos, 3);
        assert_eq!(rec.pass_index, 1);
        assert_eq!(
            rec.layer,
            LayerRef::Core {
                iter: (cd_cfg.core_iterations - 1) as u32,
                block: (cd_cfg.stage_depth - 1) as u32,
            }
        );
        assert_eq!(rec.stage, name);
        assert_eq!(rec.layout, "[stream,d]");
        assert_eq!(rec.shape, vec![2_u32, d as u32]);
    }
}

#[test]
fn kv_copy_slot_rows_checked_api_and_lane_isolation() {
    let config = cfg(2, 3, 2, 4, 2);
    let mut arena = KvArena::try_new(&config, DecodeMode::FullPrefixParallelKv, 8).unwrap();
    let width = config.num_kv_heads * config.head_dim;
    let src = slot_index(&config, KvSection::Core(0), 0).unwrap();
    let dst = slot_index(&config, KvSection::Core(1), 0).unwrap();
    for pos in 0..4 {
        let k_row: Vec<f32> = (0..width).map(|i| 10.0 * pos as f32 + i as f32).collect();
        let v_row: Vec<f32> = (0..width).map(|i| -5.0 * pos as f32 - i as f32).collect();
        arena.write_k(0, src, pos, &k_row).unwrap();
        arena.write_v(0, src, pos, &v_row).unwrap();
        let sentinel = vec![99.0_f32; width];
        arena.write_k(0, dst, pos, &sentinel).unwrap();
        arena.write_v(0, dst, pos, &sentinel).unwrap();
        arena.write_k(1, dst, pos, &sentinel).unwrap();
        arena.write_v(1, dst, pos, &sentinel).unwrap();
    }

    // Refusals: dst == src, bad lane, bad slots, reversed or out-of-range rows.
    assert!(arena.copy_slot_rows(0, src, src, 0..3).is_err());
    assert!(arena.copy_slot_rows(2, dst, src, 0..3).is_err());
    assert!(arena.copy_slot_rows(0, 999, src, 0..3).is_err());
    assert!(arena.copy_slot_rows(0, dst, 999, 0..3).is_err());
    assert!(arena.copy_slot_rows(0, dst, src, 0..9).is_err());
    #[allow(clippy::reversed_empty_ranges, reason = "explicitly checking refusal")]
    let reversed = arena.copy_slot_rows(0, dst, src, 3..1);
    assert!(reversed.is_err());

    // Empty range is a no-op.
    arena.copy_slot_rows(0, dst, src, 2..2).unwrap();
    assert_eq!(arena.read_k(0, dst, 0).unwrap(), vec![99.0_f32; width]);

    // Copy rows 0..3 on lane 0 only; row 3 and lane 1 stay untouched.
    arena.copy_slot_rows(0, dst, src, 0..3).unwrap();
    for pos in 0..3 {
        assert_eq!(
            arena.read_k(0, dst, pos).unwrap(),
            arena.read_k(0, src, pos).unwrap()
        );
        assert_eq!(
            arena.read_v(0, dst, pos).unwrap(),
            arena.read_v(0, src, pos).unwrap()
        );
    }
    assert_eq!(arena.read_k(0, dst, 3).unwrap(), vec![99.0_f32; width]);
    assert_eq!(arena.read_k(1, dst, 0).unwrap(), vec![99.0_f32; width]);
    arena.audit_lanes().unwrap();
}

#[test]
fn prompt_split_gates_t1_role_distinction_and_multiturn_refork() {
    let prompt = [3_u32, 4, 5];
    let generated = [6_u32, 7];
    let tokens = [3_u32, 4, 5, 6, 7];

    // Gate 1B(a): T = 1 PromptSplit is bit-identical to Uniform in both modes.
    let t1 = cfg(2, 1, 2, 4, 2);
    let t1_ps = t1
        .clone()
        .with_schedule(DecodeSchedule::PromptSplit)
        .unwrap();
    let m_u = RecurloopReference::synthetic(&t1, 31).unwrap();
    let m_ps = RecurloopReference::synthetic(&t1_ps, 31).unwrap();
    for mode in [DecodeMode::Cached, DecodeMode::FullPrefixParallelKv] {
        let mut c_u = KvArena::try_new(&t1, mode, 16).unwrap();
        let mut c_ps = KvArena::try_new(&t1_ps, mode, 16).unwrap();
        assert_eq!(
            m_u.prefill(&mut c_u, &prompt).unwrap(),
            m_ps.prefill(&mut c_ps, &prompt).unwrap()
        );
        assert_eq!(
            m_u.decode_one_probed(&mut c_u, 6).unwrap(),
            m_ps.decode_one_probed(&mut c_ps, 6).unwrap()
        );
    }

    // Active T = 3 PromptSplit + LoopCD: copy-fork exactness, Cached recompute match,
    // explicit scheduler role (seq_len == 1 prefill vs decode_one), and MLX multi-turn re-fork.
    let ps_cd_cfg = cfg(2, 3, 2, 4, 2)
        .with_loopcd(0.15, None)
        .unwrap()
        .with_schedule(DecodeSchedule::PromptSplit)
        .unwrap();
    let model = RecurloopReference::synthetic(&ps_cd_cfg, 37).unwrap();

    // Cached incremental matches recompute_cached exactly under PromptSplit + LoopCD.
    let cached_inc = run_incremental(&model, &ps_cd_cfg, DecodeMode::Cached, &prompt, &generated);
    let cached_oracle = model.recompute_cached(&tokens, prompt.len()).unwrap();
    assert_steps_close(&cached_inc, &cached_oracle);

    // Explicit scheduler role: 1-token prefill at pos=1 runs T=1 (prompt role), whereas
    // decode_one at pos=1 runs T=3 + LoopCD (generated role).
    let mut c_pre1 = KvArena::try_new(&ps_cd_cfg, DecodeMode::FullPrefixParallelKv, 16).unwrap();
    let mut c_dec1 = KvArena::try_new(&ps_cd_cfg, DecodeMode::FullPrefixParallelKv, 16).unwrap();
    model.prefill(&mut c_pre1, &[3]).unwrap();
    model.prefill(&mut c_dec1, &[3]).unwrap();
    let step_pre1 = model.prefill(&mut c_pre1, &[4]).unwrap().pop().unwrap();
    let step_dec1 = model.decode_one(&mut c_dec1, 4).unwrap();
    assert!(max_abs(&step_pre1.logits, &step_dec1.logits) > 1e-4);
    let s0 = slot_index(&ps_cd_cfg, KvSection::Core(0), 0).unwrap();
    let s1 = slot_index(&ps_cd_cfg, KvSection::Core(1), 0).unwrap();
    let s2 = slot_index(&ps_cd_cfg, KvSection::Core(2), 0).unwrap();
    // 1-token prefill copied Core(0) into Core(1..3); decode_one computed distinct Core(1).
    assert_eq!(
        c_pre1.read_k(0, s1, 1).unwrap(),
        c_pre1.read_k(0, s0, 1).unwrap()
    );
    assert_ne!(
        c_dec1.read_k(0, s1, 1).unwrap(),
        c_dec1.read_k(0, s0, 1).unwrap()
    );

    // Multi-turn MLX re-fork in FullPrefixParallelKv:
    let mut mt = KvArena::try_new(&ps_cd_cfg, DecodeMode::FullPrefixParallelKv, 16).unwrap();
    model.prefill(&mut mt, &[3, 4]).unwrap();
    for lane in 0..mt.lanes() {
        for pos in 0..2 {
            assert_eq!(
                mt.read_k(lane, s1, pos).unwrap(),
                mt.read_k(lane, s0, pos).unwrap()
            );
            assert_eq!(
                mt.read_k(lane, s2, pos).unwrap(),
                mt.read_k(lane, s0, pos).unwrap()
            );
            assert_eq!(
                mt.read_v(lane, s1, pos).unwrap(),
                mt.read_v(lane, s0, pos).unwrap()
            );
            assert_eq!(
                mt.read_v(lane, s2, pos).unwrap(),
                mt.read_v(lane, s0, pos).unwrap()
            );
        }
    }
    // Generated token at pos=2 has distinct Core(1) vs Core(0).
    let (_gen_step, gen_probe) = model.decode_one_probed(&mut mt, 5).unwrap();
    assert_eq!(gen_probe.loopcd_out.len(), 2 * ps_cd_cfg.hidden_size);
    assert_ne!(mt.read_k(0, s1, 2).unwrap(), mt.read_k(0, s0, 2).unwrap());

    // Turn 2 prefill re-forks 0..cursor (including pos=2!) from Core(0) -> Core(1..3).
    model.prefill(&mut mt, &[6, 7]).unwrap();
    assert_eq!(mt.cursor(), 5);
    for lane in 0..mt.lanes() {
        for pos in 0..5 {
            assert_eq!(
                mt.read_k(lane, s1, pos).unwrap(),
                mt.read_k(lane, s0, pos).unwrap()
            );
            assert_eq!(
                mt.read_k(lane, s2, pos).unwrap(),
                mt.read_k(lane, s0, pos).unwrap()
            );
            assert_eq!(
                mt.read_v(lane, s1, pos).unwrap(),
                mt.read_v(lane, s0, pos).unwrap()
            );
            assert_eq!(
                mt.read_v(lane, s2, pos).unwrap(),
                mt.read_v(lane, s0, pos).unwrap()
            );
        }
    }

    // Empty prefill after a generated token does NOT mutate Core(1) at pos=5.
    model.decode_one(&mut mt, 8).unwrap();
    let k_gen5_before = mt.read_k(0, s1, 5).unwrap();
    assert_ne!(k_gen5_before, mt.read_k(0, s0, 5).unwrap());
    model.prefill(&mut mt, &[]).unwrap();
    assert_eq!(mt.read_k(0, s1, 5).unwrap(), k_gen5_before);
}

#[test]
fn cpu_arena_refuses_cross_schedule_and_empty_prefill_stays_unbound() {
    let base = cfg(2, 3, 2, 4, 2);
    let ps = base
        .clone()
        .with_schedule(DecodeSchedule::PromptSplit)
        .unwrap();
    let cd = base.clone().with_loopcd(0.15, None).unwrap();

    let m_base = RecurloopReference::synthetic(&base, 41).unwrap();
    let m_ps = RecurloopReference::synthetic(&ps, 41).unwrap();
    let m_cd = RecurloopReference::synthetic(&cd, 41).unwrap();

    // Prefill a Uniform arena, then confirm same-seed PromptSplit and LoopCD models refuse it.
    let mut a_base = KvArena::try_new(&base, DecodeMode::FullPrefixParallelKv, 8).unwrap();
    m_base.prefill(&mut a_base, &[3, 4]).unwrap();
    assert!(m_ps.decode_one(&mut a_base, 5).is_err());
    assert!(m_ps.prefill(&mut a_base, &[5]).is_err());
    assert!(m_cd.decode_one(&mut a_base, 5).is_err());

    // KvArena::restore refuses cross-schedule and cross-LoopCD snapshots.
    let mut a_ps = KvArena::try_new(&ps, DecodeMode::FullPrefixParallelKv, 8).unwrap();
    let mut a_cd = KvArena::try_new(&cd, DecodeMode::FullPrefixParallelKv, 8).unwrap();
    assert!(a_ps.restore(&a_base).is_err());
    assert!(a_cd.restore(&a_base).is_err());
    assert_eq!(a_ps.cursor(), 0);
    assert_eq!(a_cd.cursor(), 0);

    // T == 1 and omega == 0 keep arenas compatible (no-op controls).
    let t1 = cfg(2, 1, 2, 4, 2);
    let t1_both = t1
        .clone()
        .with_loopcd(0.5, None)
        .unwrap()
        .with_schedule(DecodeSchedule::PromptSplit)
        .unwrap();
    let m_t1 = RecurloopReference::synthetic(&t1, 41).unwrap();
    let m_t1_both = RecurloopReference::synthetic(&t1_both, 41).unwrap();
    let mut a_t1 = KvArena::try_new(&t1, DecodeMode::FullPrefixParallelKv, 8).unwrap();
    m_t1.prefill(&mut a_t1, &[3, 4]).unwrap();
    m_t1_both.decode_one(&mut a_t1, 5).unwrap();
    assert_eq!(a_t1.cursor(), 3);

    // Empty prefill on a fresh arena leaves it unbound in both modes.
    for mode in [DecodeMode::FullPrefixParallelKv, DecodeMode::Cached] {
        let mut fresh = KvArena::try_new(&base, mode, 8).unwrap();
        assert_eq!(m_base.prefill(&mut fresh, &[]).unwrap(), []);
        assert_eq!(fresh.cursor(), 0);
        assert!(fresh.initial_fingerprint().is_none());
    }
}
