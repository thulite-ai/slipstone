//! The Metal engine on the device against the FP32 reference and the
//! reference run on the dequantized checkpoint: single kernels, stage probes,
//! both decode schedules at both weight precisions, grouped-query attention,
//! horizontal feedback and its end-of-sequence mask, forks, snapshots and
//! resets, and every admission refusal. Tests that need a device return
//! early on a machine without a Metal 4 GPU.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::print_stderr,
    clippy::cast_possible_wrap,
    reason = "device checks compare GPU tensors with the FP32 reference"
)]

use super::super::packing::scratch_map;
use super::super::{
    DecodeMode, DecodeSchedule, KvArena, KvSection, PackedWeights, RecurloopConfig, RecurloopError,
    RecurloopParams, RecurloopReference, StepResult, WeightPrecision, cache_bytes, fixed_bytes,
};
use super::super::{num, slot_index};
use super::{
    ADD, AXIS_THREADS, AXPY_GAIN, Arg, BF16_GEMV, COPY, COPY_SPAN, DECAY, EMBED_BF16, EMBED_Q8,
    FILL, FILL_CHUNK, GATHER, GEMV_RIGHT, GQA, HC_MIX, HC_WRITE, HEAD_RMS, KV_COPY_SLOT, KV_WRITE,
    LAYERNORM, LOOPCD, LaunchDims, MUL_VEC, Mem, Q8_GEMV, RMS_SCALAR, RMSNORM, ROPE,
    RecurloopMetal, SCALE_SPAN, SIGMOID_MUL, SQRELU, TANH_AFFINE, admit_fixed, admit_grid,
    admit_layout, cover, fill_chunks, gemv_dims, kv_element_index, kv_span_elems, launch_extent,
    msl, one_thread, put_f32, split_u64,
};
use crate::ffi::metal::Device;

const BUDGET: u64 = 256 * 1024 * 1024;

/// Set to `1` on a machine that must run the device tests (a Metal CI
/// runner, the Apple test host): a missing or pre-Metal-4 device then
/// fails each test instead of skipping it.
const REQUIRE_METAL: &str = "SLIPSTONE_REQUIRE_METAL";

/// A Metal 4 device, or `None` (the test then returns early, unless
/// [`REQUIRE_METAL`] is `1`, which turns the skip into a failure).
fn require_device() -> Option<Device> {
    let required = std::env::var_os(REQUIRE_METAL).is_some_and(|value| value == "1");
    let skip = |why: String| {
        assert!(!required, "{REQUIRE_METAL}=1 but {why}");
        eprintln!("{why}: skipped");
        None
    };
    let dev = match Device::open() {
        Ok(dev) => dev,
        Err(err) => return skip(format!("no Metal device ({err})")),
    };
    match dev.words() {
        Ok(words) if words.metal_family >= 4 => {}
        Ok(words) => return skip(format!("Metal family {}", words.metal_family)),
        Err(err) => return skip(format!("no Metal words ({err})")),
    }
    if let Ok(name) = dev.name() {
        eprintln!("recurloop metal device {name} ({})", dev.math());
    }
    Some(dev)
}

/// An engine on a device of its own.
fn engine(
    reference: &RecurloopReference,
    precision: WeightPrecision,
    budget: u64,
) -> RecurloopMetal {
    RecurloopMetal::open(Device::open().unwrap(), reference, precision, budget).unwrap()
}

fn mha(passes: usize, iters: usize) -> (RecurloopConfig, RecurloopReference) {
    let cfg = RecurloopConfig::try_new(&RecurloopParams {
        vocab_size: 64,
        hidden_size: 128,
        mlp_size: Some(256),
        stage_depth: 2,
        num_heads: 1,
        num_kv_heads: 1,
        head_dim: Some(128),
        max_position_embeddings: 32,
        core_iterations: iters,
        passes,
        norm_eps: None,
        hc_norm_eps: None,
        feedback_alpha: None,
        eos_token_id: Some(1),
        tie_word_embeddings: true,
    })
    .unwrap();
    let reference = RecurloopReference::synthetic(&cfg, 11).unwrap();
    (cfg, reference)
}

fn gqa() -> (RecurloopConfig, RecurloopReference) {
    let cfg = RecurloopConfig::try_new(&RecurloopParams {
        vocab_size: 64,
        hidden_size: 512,
        mlp_size: Some(512),
        stage_depth: 2,
        num_heads: 4,
        num_kv_heads: 1,
        head_dim: Some(128),
        max_position_embeddings: 16,
        core_iterations: 2,
        passes: 2,
        norm_eps: None,
        hc_norm_eps: None,
        feedback_alpha: None,
        eos_token_id: Some(1),
        tie_word_embeddings: true,
    })
    .unwrap();
    let reference = RecurloopReference::synthetic(&cfg, 13).unwrap();
    (cfg, reference)
}

fn untied() -> (RecurloopConfig, RecurloopReference) {
    let cfg = RecurloopConfig::try_new(&RecurloopParams {
        vocab_size: 96,
        hidden_size: 256,
        mlp_size: Some(384),
        stage_depth: 1,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: Some(64),
        max_position_embeddings: 16,
        core_iterations: 3,
        passes: 3,
        norm_eps: None,
        hc_norm_eps: None,
        feedback_alpha: Some(0.45),
        eos_token_id: Some(2),
        tie_word_embeddings: false,
    })
    .unwrap();
    let reference = RecurloopReference::synthetic(&cfg, 17).unwrap();
    (cfg, reference)
}

fn drift(got: &[f32], expect: &[f32]) -> (f32, f32, f32) {
    assert_eq!(got.len(), expect.len());
    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut left = 0.0_f64;
    let mut right = 0.0_f64;
    for (&g, &e) in got.iter().zip(expect) {
        let abs = (g - e).abs();
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(abs / e.abs().max(1.0e-8));
        dot += f64::from(g) * f64::from(e);
        left += f64::from(g) * f64::from(g);
        right += f64::from(e) * f64::from(e);
    }
    let cosine = if left == 0.0 && right == 0.0 {
        1.0
    } else {
        (dot / (left.sqrt() * right.sqrt())) as f32
    };
    (max_abs, max_rel, cosine)
}

/// `(fp32 cosine, fp32 max abs, dequantized cosine, dequantized max abs)`:
/// the CUDA engine's limits.
fn parity_limits(precision: WeightPrecision) -> (f32, f32, f32, f32) {
    match precision {
        WeightPrecision::Bf16 => (0.999_98, 1.0e-2, 0.999_999, 2.0e-6),
        WeightPrecision::Q8_0 => (0.999_85, 3.0e-2, 0.999_999, 2.0e-6),
    }
}

fn report(tag: &str, got: &[f32], expect: &[f32], min_cos: f32, max_abs_limit: f32) {
    let (abs, rel, cos) = drift(got, expect);
    eprintln!("recurloop metal {tag} max_abs={abs:.8e} max_rel={rel:.8e} cosine={cos:.8}");
    assert!(
        got.iter().all(|value| value.is_finite()),
        "{tag} non-finite"
    );
    assert!(
        cos >= min_cos && abs <= max_abs_limit,
        "{tag} max_abs={abs:.8e} max_rel={rel:.8e} cosine={cos:.8}"
    );
}

fn kind(precision: WeightPrecision) -> &'static str {
    match precision {
        WeightPrecision::Bf16 => "bf16",
        WeightPrecision::Q8_0 => "q8",
    }
}

fn mode_tag(mode: DecodeMode) -> &'static str {
    match mode {
        DecodeMode::Cached => "cached",
        DecodeMode::FullPrefixParallelKv => "full",
    }
}

fn dequant(reference: &RecurloopReference, precision: WeightPrecision) -> RecurloopReference {
    let packed = PackedWeights::pack(reference, precision).unwrap();
    let mut oracle = reference.clone();
    oracle.replace_weights(packed.dequantize().unwrap());
    oracle
}

fn run_gpu(
    engine: &RecurloopMetal,
    mode: DecodeMode,
    prompt: &[u32],
    generated: &[u32],
) -> Vec<StepResult> {
    let capacity = engine.config().max_position_embeddings.min(32);
    let mut cache = engine.try_cache(mode, capacity).unwrap();
    let mut steps = engine.prefill(&mut cache, prompt).unwrap();
    for &token in generated {
        steps.push(engine.decode_one(&mut cache, token).unwrap());
    }
    steps
}

fn run_cpu(
    reference: &RecurloopReference,
    mode: DecodeMode,
    prompt: &[u32],
    generated: &[u32],
) -> Vec<StepResult> {
    let mut all = prompt.to_vec();
    all.extend_from_slice(generated);
    match mode {
        DecodeMode::Cached => reference.recompute_cached(&all, prompt.len()).unwrap(),
        DecodeMode::FullPrefixParallelKv => reference.recompute_full_prefix(&all).unwrap(),
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Distance in representable floats (0 for `0.0` and `-0.0`).
fn ulp_gap(a: f32, b: f32) -> u64 {
    let ordered = |v: f32| {
        let raw = i64::from(v.to_bits());
        if raw & 0x8000_0000 == 0 {
            raw
        } else {
            -(raw & 0x7fff_ffff)
        }
    };
    ordered(a).abs_diff(ordered(b))
}

/// A buffer of the engine's device holding `values`.
fn upload(engine: &RecurloopMetal, values: &[f32]) -> Mem {
    let mem = Mem::alloc(
        &engine.device,
        &engine.ledger,
        values.len().max(1) * 4,
        engine.max_buffer,
    )
    .unwrap();
    put_f32(&mem.buf, 0, values).unwrap();
    mem
}

fn scratch(engine: &RecurloopMetal, n: usize) -> Mem {
    Mem::alloc(
        &engine.device,
        &engine.ledger,
        n.max(1) * 4,
        engine.max_buffer,
    )
    .unwrap()
}

/// Queue one dispatch and commit it.
fn launch(engine: &RecurloopMetal, kernel: usize, dims: LaunchDims, args: &[Arg<'_>]) {
    engine.dispatch(kernel, dims, args).unwrap();
    engine.sync().unwrap();
}

#[test]
fn kernel_indices_name_their_entries() {
    let named = [
        (BF16_GEMV, "rr_bf16_gemv_f32"),
        (Q8_GEMV, "rr_q8_gemv_f32"),
        (GEMV_RIGHT, "rr_gemv_right_f32"),
        (LAYERNORM, "rr_layernorm_f32"),
        (RMSNORM, "rr_rmsnorm_f32"),
        (RMS_SCALAR, "rr_rms_scalar_f32"),
        (ROPE, "rr_rope_f32"),
        (HEAD_RMS, "rr_head_rms_f32"),
        (KV_WRITE, "rr_kv_write_f32"),
        (GQA, "rr_causal_gqa_f32"),
        (SQRELU, "rr_sqrelu_f32"),
        (DECAY, "rr_decay_f32"),
        (TANH_AFFINE, "rr_tanh_affine_f32"),
        (HC_MIX, "rr_hc_mix_f32"),
        (HC_WRITE, "rr_hc_write_f32"),
        (SIGMOID_MUL, "rr_sigmoid_mul_f32"),
        (AXPY_GAIN, "rr_axpy_gain_f32"),
        (ADD, "rr_add_f32"),
        (MUL_VEC, "rr_mul_vec_f32"),
        (EMBED_BF16, "rr_embed_bf16"),
        (EMBED_Q8, "rr_embed_q8"),
        (GATHER, "rr_gather_f32"),
        (FILL, "rr_fill_f32"),
        (COPY, "rr_copy_f32"),
        (SCALE_SPAN, "rr_scale_span_f32"),
        (LOOPCD, "rr_loopcd_f32"),
        (COPY_SPAN, "rr_copy_span_f32"),
        (KV_COPY_SLOT, "rr_kv_copy_slot_f32"),
    ];
    assert_eq!(named.len(), msl::ENTRIES.len());
    for (index, name) in named {
        assert_eq!(msl::ENTRIES[index].name, name);
    }
}

#[test]
fn bf16_and_q8_gemv_match_dequantized_rows() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = mha(1, 1);
    for precision in [WeightPrecision::Bf16, WeightPrecision::Q8_0] {
        let engine = engine(&reference, precision, BUDGET);
        let width = engine.config().hidden_size;
        let vocab = engine.config().vocab_size;
        let x: Vec<f32> = (0..width).map(|i| ((i % 7) as f32) * 0.05 - 0.1).collect();
        engine
            .write_elems(&engine.act, u64::from(engine.map.s0), &x)
            .unwrap();
        engine
            .gemv(
                engine.host.embed,
                engine.map.s0,
                engine.map.logits,
                width as u32,
                vocab as u32,
                1,
            )
            .unwrap();
        let got = engine
            .read_elems(&engine.act, u64::from(engine.map.logits), vocab as u64)
            .unwrap();
        let matrix = engine.host.unpack_matrix(engine.host.embed).unwrap();
        let expect: Vec<f32> = (0..vocab)
            .map(|row| {
                let mut acc = 0.0_f64;
                for (col, &input) in x.iter().enumerate() {
                    acc += f64::from(matrix[row * width + col]) * f64::from(input);
                }
                acc as f32
            })
            .collect();
        report(
            &format!("{}-gemv", kind(precision)),
            &got,
            &expect,
            0.999_999,
            1.0e-6,
        );
    }
}

#[test]
fn stage_probes_track_the_fp32_reference() {
    if require_device().is_none() {
        return;
    }
    let (cfg, reference) = mha(2, 2);
    for precision in [WeightPrecision::Bf16, WeightPrecision::Q8_0] {
        let engine = engine(&reference, precision, BUDGET);
        let oracle = dequant(&reference, precision);
        for mode in [DecodeMode::FullPrefixParallelKv, DecodeMode::Cached] {
            let mut cache = engine.try_cache(mode, 16).unwrap();
            let mut cpu_cache = KvArena::try_new(&cfg, mode, 16).unwrap();
            let mut oracle_cache = KvArena::try_new(&cfg, mode, 16).unwrap();
            // A second token so attention spans two positions and feedback runs.
            engine.decode_one(&mut cache, 3).unwrap();
            reference.decode_one(&mut cpu_cache, 3).unwrap();
            oracle.decode_one(&mut oracle_cache, 3).unwrap();
            let (step, probe) = engine.decode_one_probed(&mut cache, 4).unwrap();
            let (cpu_step, cpu_probe) = reference.decode_one_probed(&mut cpu_cache, 4).unwrap();
            let (_oracle_step, oracle_probe) =
                oracle.decode_one_probed(&mut oracle_cache, 4).unwrap();
            let tag = format!("{}-{}", kind(precision), mode_tag(mode));
            let fields = [
                (
                    "router-alpha",
                    &probe.router_alpha,
                    &cpu_probe.router_alpha,
                    &oracle_probe.router_alpha,
                ),
                (
                    "router-beta",
                    &probe.router_beta,
                    &cpu_probe.router_beta,
                    &oracle_probe.router_beta,
                ),
                (
                    "router-y",
                    &probe.router_y,
                    &cpu_probe.router_y,
                    &oracle_probe.router_y,
                ),
                (
                    "router-s0",
                    &probe.router_s0,
                    &cpu_probe.router_s0,
                    &oracle_probe.router_s0,
                ),
                (
                    "router-s1",
                    &probe.router_s1,
                    &cpu_probe.router_s1,
                    &oracle_probe.router_s1,
                ),
                ("q", &probe.q, &cpu_probe.q, &oracle_probe.q),
                ("k", &probe.k, &cpu_probe.k, &oracle_probe.k),
                ("j0", &probe.j0, &cpu_probe.j0, &oracle_probe.j0),
                ("j1", &probe.j1, &cpu_probe.j1, &oracle_probe.j1),
                (
                    "core-first-s0",
                    &probe.core_first_s0,
                    &cpu_probe.core_first_s0,
                    &oracle_probe.core_first_s0,
                ),
                (
                    "core-first-s1",
                    &probe.core_first_s1,
                    &cpu_probe.core_first_s1,
                    &oracle_probe.core_first_s1,
                ),
                (
                    "core-last-s0",
                    &probe.core_last_s0,
                    &cpu_probe.core_last_s0,
                    &oracle_probe.core_last_s0,
                ),
                (
                    "core-last-s1",
                    &probe.core_last_s1,
                    &cpu_probe.core_last_s1,
                    &oracle_probe.core_last_s1,
                ),
                (
                    "coda-s0",
                    &probe.coda_s0,
                    &cpu_probe.coda_s0,
                    &oracle_probe.coda_s0,
                ),
                (
                    "coda-s1",
                    &probe.coda_s1,
                    &cpu_probe.coda_s1,
                    &oracle_probe.coda_s1,
                ),
                (
                    "hidden",
                    &probe.hidden,
                    &cpu_probe.hidden,
                    &oracle_probe.hidden,
                ),
            ];
            let (fp32_cos, fp32_abs, deq_cos, deq_abs) = parity_limits(precision);
            for (name, got, fp32, deq) in fields {
                assert!(!got.is_empty(), "{tag} probe {name} is empty");
                report(&format!("{tag}-fp32-{name}"), got, fp32, fp32_cos, fp32_abs);
                report(&format!("{tag}-dequant-{name}"), got, deq, deq_cos, deq_abs);
            }
            report(
                &format!("{tag}-fp32-logits"),
                &step.logits,
                &cpu_step.logits,
                fp32_cos,
                fp32_abs,
            );
            report(
                &format!("{tag}-dequant-logits"),
                &probe.logits,
                &oracle_probe.logits,
                deq_cos,
                deq_abs,
            );
            assert_eq!(probe.logits, step.logits);
        }
    }
}

#[test]
fn schedules_match_token_by_token_and_recompute() {
    if require_device().is_none() {
        return;
    }
    let prompt = [3_u32, 4, 5];
    let generated = [6_u32, 7];
    let cases = [
        (WeightPrecision::Bf16, 1_usize, 1_usize, DecodeMode::Cached),
        (WeightPrecision::Bf16, 2, 2, DecodeMode::Cached),
        (
            WeightPrecision::Bf16,
            2,
            1,
            DecodeMode::FullPrefixParallelKv,
        ),
        (
            WeightPrecision::Bf16,
            2,
            8,
            DecodeMode::FullPrefixParallelKv,
        ),
        (WeightPrecision::Q8_0, 1, 1, DecodeMode::Cached),
        (WeightPrecision::Q8_0, 2, 2, DecodeMode::Cached),
        (
            WeightPrecision::Q8_0,
            2,
            1,
            DecodeMode::FullPrefixParallelKv,
        ),
        (
            WeightPrecision::Q8_0,
            2,
            8,
            DecodeMode::FullPrefixParallelKv,
        ),
    ];
    for (precision, passes, iters, mode) in cases {
        let (_cfg, reference) = mha(passes, iters);
        let engine = engine(&reference, precision, BUDGET);
        let got = run_gpu(&engine, mode, &prompt, &generated);
        let again = run_gpu(&engine, mode, &prompt, &generated);
        let cpu = run_cpu(&reference, mode, &prompt, &generated);
        let oracle = dequant(&reference, precision);
        let deq = run_cpu(&oracle, mode, &prompt, &generated);
        let tag = format!("{}-{}-k{passes}-t{iters}", kind(precision), mode_tag(mode));
        let (fp32_cos, fp32_abs, deq_cos, deq_abs) = parity_limits(precision);
        assert_eq!(got.len(), prompt.len() + generated.len());
        for (index, ((step, other), (fp32, dequant_step))) in
            got.iter().zip(&again).zip(cpu.iter().zip(&deq)).enumerate()
        {
            assert_eq!(step.position, fp32.position);
            assert_eq!(step.token, fp32.token);
            assert_eq!(
                bits(&step.logits),
                bits(&other.logits),
                "{tag}-rerun-{index}"
            );
            report(
                &format!("{tag}-fp32-{index}"),
                &step.logits,
                &fp32.logits,
                fp32_cos,
                fp32_abs,
            );
            report(
                &format!("{tag}-dequant-{index}"),
                &step.logits,
                &dequant_step.logits,
                deq_cos,
                deq_abs,
            );
            report(
                &format!("{tag}-dequant-hidden-{index}"),
                &step.hidden,
                &dequant_step.hidden,
                deq_cos,
                deq_abs,
            );
            assert_eq!(step.lane_hiddens.len(), dequant_step.lane_hiddens.len());
            for (lane, (got_lane, want_lane)) in step
                .lane_hiddens
                .iter()
                .zip(&dequant_step.lane_hiddens)
                .enumerate()
            {
                report(
                    &format!("{tag}-dequant-lane{lane}-{index}"),
                    got_lane,
                    want_lane,
                    deq_cos,
                    deq_abs,
                );
            }
        }
    }
}

#[test]
fn grouped_query_and_untied_heads_match_the_reference() {
    if require_device().is_none() {
        return;
    }
    let prompt = [3_u32, 4, 5];
    let generated = [6_u32, 9];
    for (name, (_cfg, reference)) in [("gqa", gqa()), ("untied", untied())] {
        for precision in [WeightPrecision::Bf16, WeightPrecision::Q8_0] {
            let engine = engine(&reference, precision, BUDGET);
            let oracle = dequant(&reference, precision);
            for mode in [DecodeMode::Cached, DecodeMode::FullPrefixParallelKv] {
                let got = run_gpu(&engine, mode, &prompt, &generated);
                let fp32 = run_cpu(&reference, mode, &prompt, &generated);
                let deq = run_cpu(&oracle, mode, &prompt, &generated);
                let tag = format!("{}-{name}-{}", kind(precision), mode_tag(mode));
                let (fp32_cos, fp32_abs, deq_cos, deq_abs) = parity_limits(precision);
                for index in 0..got.len() {
                    report(
                        &format!("{tag}-fp32-{index}"),
                        &got[index].logits,
                        &fp32[index].logits,
                        fp32_cos,
                        fp32_abs,
                    );
                    report(
                        &format!("{tag}-dequant-{index}"),
                        &got[index].logits,
                        &deq[index].logits,
                        deq_cos,
                        deq_abs,
                    );
                }
            }
        }
    }
}

#[test]
fn eos_in_a_prompt_masks_feedback_like_the_reference() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = mha(2, 2);
    let prompt = [4_u32, 1, 5, 6];
    let generated = [1_u32, 7];
    for precision in [WeightPrecision::Bf16, WeightPrecision::Q8_0] {
        let engine = engine(&reference, precision, BUDGET);
        let oracle = dequant(&reference, precision);
        for mode in [DecodeMode::Cached, DecodeMode::FullPrefixParallelKv] {
            let got = run_gpu(&engine, mode, &prompt, &generated);
            let deq = run_cpu(&oracle, mode, &prompt, &generated);
            let fp32 = run_cpu(&reference, mode, &prompt, &generated);
            let tag = format!("{}-eos-{}", kind(precision), mode_tag(mode));
            let (fp32_cos, fp32_abs, deq_cos, deq_abs) = parity_limits(precision);
            for index in 0..got.len() {
                report(
                    &format!("{tag}-fp32-{index}"),
                    &got[index].logits,
                    &fp32[index].logits,
                    fp32_cos,
                    fp32_abs,
                );
                report(
                    &format!("{tag}-dequant-{index}"),
                    &got[index].logits,
                    &deq[index].logits,
                    deq_cos,
                    deq_abs,
                );
            }
        }
    }
}

#[test]
fn lanes_and_slots_keep_distinct_sentinels() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = mha(2, 2);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let mut cache = engine
        .try_cache(DecodeMode::FullPrefixParallelKv, 8)
        .unwrap();
    let width = cache.kv_width().unwrap();
    for lane in 0..cache.lanes() {
        for slot in 0..cache.slots() {
            for pos in 0..4 {
                let mark = (lane * 1_000 + slot * 10 + pos) as f32 + 0.25;
                engine
                    .write_k(&mut cache, lane, slot, pos, &vec![mark; width])
                    .unwrap();
            }
        }
    }
    for lane in 0..cache.lanes() {
        for slot in 0..cache.slots() {
            for pos in 0..4 {
                let mark = (lane * 1_000 + slot * 10 + pos) as f32 + 0.25;
                let got = engine.read_k(&cache, lane, slot, pos).unwrap();
                assert!(
                    got.iter().all(|&value| value == mark),
                    "lane {lane} slot {slot} pos {pos}"
                );
            }
        }
    }
    let before = engine.read_k(&cache, 0, 0, 0).unwrap();
    engine.scale_k(&mut cache, 1, 0, 0, 0.0).unwrap();
    assert_eq!(engine.read_k(&cache, 0, 0, 0).unwrap(), before);
    assert!(
        engine
            .read_k(&cache, 1, 0, 0)
            .unwrap()
            .iter()
            .all(|&value| value == 0.0)
    );
    let lanes = cache.lanes();
    let slots = cache.slots();
    let capacity = cache.capacity();
    assert!(matches!(
        engine.scale_k(&mut cache, lanes, 0, 0, 1.0),
        Err(RecurloopError::OutOfRange { what: "lane", .. })
    ));
    assert!(matches!(
        engine.scale_k(&mut cache, 0, slots, 0, 1.0),
        Err(RecurloopError::OutOfRange { what: "slot", .. })
    ));
    assert!(matches!(
        engine.read_k(&cache, 0, 0, capacity),
        Err(RecurloopError::OutOfRange {
            what: "position",
            ..
        })
    ));
    assert!(engine.read_hidden(&cache, 0, 0).is_err());
    assert!(engine.write_k(&mut cache, 0, 0, 0, &[1.0]).is_err());
}

#[test]
fn eos_masks_feedback_and_keeps_attention() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = mha(2, 2);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let mut cache = engine
        .try_cache(DecodeMode::FullPrefixParallelKv, 16)
        .unwrap();
    engine.prefill(&mut cache, &[4, 1]).unwrap();
    let fork = engine.fork(&cache).unwrap();
    let clean = engine.decode_one(&mut cache, 5).unwrap();
    let mut masked = engine.fork(&fork).unwrap();
    let width = masked.hidden;
    let lanes = masked.lanes();
    let cursor = masked.cursor();
    for lane in 0..lanes {
        for pos in 0..cursor {
            engine
                .write_hidden(&mut masked, lane, pos, &vec![50.0; width])
                .unwrap();
        }
    }
    let ignored = engine.decode_one(&mut masked, 5).unwrap();
    assert_eq!(clean.logits, ignored.logits);
    assert_eq!(clean.hidden, ignored.hidden);
    let mut attended = fork;
    for lane in 0..attended.lanes() {
        for slot in 0..attended.slots() {
            engine.scale_k(&mut attended, lane, slot, 0, 0.0).unwrap();
        }
    }
    let changed = engine.decode_one(&mut attended, 5).unwrap();
    let (abs, _rel, _cos) = drift(&clean.logits, &changed.logits);
    eprintln!("recurloop metal eos-attention max_abs={abs:.8e}");
    assert!(abs > 1.0e-5, "scaling keys left logits unchanged");
    // Without the end-of-sequence token the same hiddens do change the step.
    let mut plain = engine
        .try_cache(DecodeMode::FullPrefixParallelKv, 16)
        .unwrap();
    engine.prefill(&mut plain, &[4, 3]).unwrap();
    let mut poisoned = engine.fork(&plain).unwrap();
    for lane in 0..lanes {
        for pos in 0..2 {
            engine
                .write_hidden(&mut poisoned, lane, pos, &vec![50.0; width])
                .unwrap();
        }
    }
    let honest = engine.decode_one(&mut plain, 5).unwrap();
    let fed = engine.decode_one(&mut poisoned, 5).unwrap();
    let (abs, _rel, _cos) = drift(&honest.logits, &fed.logits);
    eprintln!("recurloop metal feedback-reaches-logits max_abs={abs:.8e}");
    assert!(abs > 1.0e-5, "feedback hiddens left logits unchanged");
}

#[test]
fn fork_restore_reset_and_initial_state() {
    if require_device().is_none() {
        return;
    }
    let (cfg, reference) = mha(2, 1);
    let mut engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let mut cache = engine
        .try_cache(DecodeMode::FullPrefixParallelKv, 16)
        .unwrap();
    engine.prefill(&mut cache, &[3, 4]).unwrap();
    let snapshot = engine.fork(&cache).unwrap();
    let mut branch = engine.fork(&cache).unwrap();
    let left = engine.decode_one(&mut cache, 5).unwrap();
    let right = engine.decode_one(&mut branch, 6).unwrap();
    assert_eq!(cache.cursor(), 3);
    assert_eq!(branch.cursor(), 3);
    assert_ne!(cache.tokens().last(), branch.tokens().last());
    assert_ne!(left.logits, right.logits);
    let fresh = run_gpu(&engine, DecodeMode::FullPrefixParallelKv, &[3, 4, 5], &[]);
    assert_eq!(bits(&left.logits), bits(&fresh[2].logits));

    let width = cfg.passes * cfg.max_position_embeddings * cfg.hidden_size;
    let replacement: Vec<f32> = (0..width)
        .map(|i| if i % 2 == 0 { 0.2 } else { -0.15 })
        .collect();
    let kept = engine.read_k(&cache, 0, 0, 0).unwrap();
    let cursor = cache.cursor();
    assert!(engine.set_initial_state(&mut cache, &replacement).is_err());
    assert_eq!(cache.cursor(), cursor);
    assert_eq!(engine.read_k(&cache, 0, 0, 0).unwrap(), kept);

    engine.reset(&mut cache).unwrap();
    assert_eq!(cache.cursor(), 0);
    assert_eq!(cache.tokens(), []);
    assert!(
        engine
            .read_k(&cache, 0, 0, 0)
            .unwrap()
            .iter()
            .all(|&v| v == 0.0)
    );
    let key_before = engine.cache_key(DecodeMode::FullPrefixParallelKv, 16);
    // The snapshot and the branch still hold live cursors.
    assert!(engine.set_initial_state(&mut cache, &replacement).is_err());
    assert_eq!(
        engine.cache_key(DecodeMode::FullPrefixParallelKv, 16),
        key_before
    );
    assert_eq!(cache.cursor(), 0);
    engine.restore(&mut cache, &snapshot).unwrap();
    assert_eq!(cache.cursor(), snapshot.cursor());
    assert_eq!(cache.tokens(), snapshot.tokens());
    assert_eq!(
        engine.read_k(&cache, 0, 0, 0).unwrap(),
        engine.read_k(&snapshot, 0, 0, 0).unwrap()
    );
    let restored = engine.decode_one(&mut cache, 5).unwrap();
    assert_eq!(bits(&restored.logits), bits(&left.logits));

    engine.reset(&mut cache).unwrap();
    let replay = engine.prefill(&mut cache, &[3, 4, 5]).unwrap();
    assert_eq!(bits(&replay[2].logits), bits(&fresh[2].logits));
}

#[test]
fn host_snapshots_restore_bit_exactly() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = mha(2, 2);
    for precision in [WeightPrecision::Bf16, WeightPrecision::Q8_0] {
        let engine = engine(&reference, precision, BUDGET);
        let other = self::engine(&reference, precision, BUDGET);
        for mode in [DecodeMode::Cached, DecodeMode::FullPrefixParallelKv] {
            let mut cache = engine.try_cache(mode, 12).unwrap();
            engine.prefill(&mut cache, &[3, 4, 5]).unwrap();
            let shot = engine.capture(&cache).unwrap();
            assert_eq!(shot.cursor(), 3);
            assert_eq!(shot.tokens(), [3, 4, 5]);
            assert_eq!(shot.cache_key(), cache.cache_key());
            let first = engine.decode_one(&mut cache, 6).unwrap();
            let second = engine.decode_one(&mut cache, 7).unwrap();
            // Back onto the same cache, after it moved on.
            engine.restore_snapshot(&mut cache, &shot).unwrap();
            assert_eq!(cache.cursor(), 3);
            let again = engine.decode_one(&mut cache, 6).unwrap();
            assert_eq!(bits(&again.logits), bits(&first.logits));
            assert_eq!(bits(&again.hidden), bits(&first.hidden));
            // Onto a fresh cache of another engine with the same key.
            let mut moved = other.try_cache(mode, 12).unwrap();
            other.restore_snapshot(&mut moved, &shot).unwrap();
            let there = other.decode_one(&mut moved, 6).unwrap();
            let next = other.decode_one(&mut moved, 7).unwrap();
            assert_eq!(bits(&there.logits), bits(&first.logits));
            assert_eq!(bits(&next.logits), bits(&second.logits));
            for lane in 0..cache.lanes() {
                for pos in 0..3 {
                    assert_eq!(
                        bits(&engine.read_hidden(&cache, lane, pos).unwrap()),
                        bits(&other.read_hidden(&moved, lane, pos).unwrap())
                    );
                }
            }
            eprintln!(
                "recurloop metal {}-{} snapshot restore bit-exact",
                kind(precision),
                mode_tag(mode)
            );
        }
    }
}

#[test]
fn a_step_is_one_command_buffer() {
    if require_device().is_none() {
        return;
    }
    let (cfg, reference) = mha(3, 2);
    let engine = engine(&reference, WeightPrecision::Q8_0, BUDGET);
    for mode in [DecodeMode::Cached, DecodeMode::FullPrefixParallelKv] {
        let mut cache = engine.try_cache(mode, 8).unwrap();
        let (commits, encoded) = engine.command_stats();
        engine.prefill(&mut cache, &[3, 4]).unwrap();
        let (after, after_encoded) = engine.command_stats();
        let steps = match mode {
            DecodeMode::Cached => 2 * cfg.passes as u64,
            DecodeMode::FullPrefixParallelKv => 2,
        };
        assert_eq!(after - commits, steps, "{} prefill", mode_tag(mode));
        let (commits, _) = engine.command_stats();
        engine.decode_one(&mut cache, 5).unwrap();
        let (after_step, step_encoded) = engine.command_stats();
        assert_eq!(after_step - commits, 1, "{} decode", mode_tag(mode));
        let per_step = step_encoded - after_encoded;
        eprintln!(
            "recurloop metal {} step dispatches={per_step} prefill dispatches={}",
            mode_tag(mode),
            after_encoded - encoded
        );
        assert!(per_step > 100, "a step encoded only {per_step} dispatches");
    }
}

#[test]
fn vram_and_capacity_refusal_allocate_nothing() {
    if require_device().is_none() {
        return;
    }
    let (cfg, reference) = mha(2, 8);
    let err = RecurloopMetal::open(
        Device::open().unwrap(),
        &reference,
        WeightPrecision::Bf16,
        1,
    )
    .unwrap_err();
    assert!(matches!(err, RecurloopError::Vram { .. }), "{err:?}");
    let fixed = fixed_bytes(&cfg, WeightPrecision::Q8_0).unwrap();
    let engine = engine(&reference, WeightPrecision::Q8_0, fixed);
    let held = engine.live_buffers();
    assert_eq!(held, 3);
    let err = engine
        .try_cache(DecodeMode::Cached, cfg.max_position_embeddings + 1)
        .unwrap_err();
    assert!(matches!(err, RecurloopError::Capacity { .. }), "{err:?}");
    assert_eq!(engine.live_buffers(), held);
    let err = engine.try_cache(DecodeMode::Cached, 0).unwrap_err();
    assert!(matches!(err, RecurloopError::Capacity { .. }), "{err:?}");
    let err = engine
        .try_cache(DecodeMode::FullPrefixParallelKv, 8)
        .unwrap_err();
    assert!(matches!(err, RecurloopError::Vram { .. }), "{err:?}");
    assert_eq!(engine.live_buffers(), held);
    let wide = self::engine(&reference, WeightPrecision::Bf16, BUDGET);
    let mut cache = wide.try_cache(DecodeMode::Cached, 1).unwrap();
    wide.decode_one(&mut cache, 3).unwrap();
    let err = wide.decode_one(&mut cache, 4).unwrap_err();
    assert!(matches!(err, RecurloopError::OutOfRange { .. }), "{err:?}");
    assert_eq!(cache.cursor(), 1);
}

#[test]
fn bad_inputs_are_refused_before_any_dispatch() {
    if require_device().is_none() {
        return;
    }
    // A width that Q8_0 cannot block is refused before a buffer exists.
    let (narrow_cfg, narrow) = seeded_width(8, 42);
    let err = RecurloopMetal::open(
        Device::open().unwrap(),
        &narrow,
        WeightPrecision::Q8_0,
        BUDGET,
    )
    .unwrap_err();
    assert!(
        matches!(err, RecurloopError::InvalidParam { .. }),
        "{err:?}"
    );
    assert_eq!(narrow_cfg.hidden_size, 8);
    let (cfg, reference) = seeded(42, 1);
    let mut engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let mut cache = engine.try_cache(DecodeMode::Cached, 4).unwrap();
    let (commits, _) = engine.command_stats();
    let vocab = cfg.vocab_size as u32;
    let err = engine.decode_one(&mut cache, vocab).unwrap_err();
    assert!(matches!(err, RecurloopError::Shape { .. }), "{err:?}");
    let err = engine.prefill(&mut cache, &[3, vocab]).unwrap_err();
    assert!(matches!(err, RecurloopError::Shape { .. }), "{err:?}");
    let long = vec![3_u32; cfg.max_position_embeddings + 1];
    let err = engine.prefill(&mut cache, &long).unwrap_err();
    assert!(matches!(err, RecurloopError::Capacity { .. }), "{err:?}");
    let err = engine.prefill(&mut cache, &[3; 5]).unwrap_err();
    assert!(matches!(err, RecurloopError::OutOfRange { .. }), "{err:?}");
    assert_eq!(engine.command_stats().0, commits);
    assert_eq!(cache.cursor(), 0);
    let err = engine.set_initial_state(&mut cache, &[0.0; 3]).unwrap_err();
    assert!(matches!(err, RecurloopError::Shape { .. }), "{err:?}");
    // A cached prompt runs once.
    engine.prefill(&mut cache, &[3]).unwrap();
    let err = engine.prefill(&mut cache, &[4]).unwrap_err();
    assert!(matches!(err, RecurloopError::Shape { .. }), "{err:?}");
    // A launch past the grid or with the wrong arguments queues nothing.
    let err = engine
        .dispatch(
            FILL,
            LaunchDims {
                grid: [u32::MAX, 1, 1],
                block: [128, 1, 1],
            },
            &[
                engine.act.arg(),
                Arg::U32(1),
                Arg::U32(0),
                Arg::U32(0),
                Arg::F32(0.0),
            ],
        )
        .unwrap_err();
    assert!(
        matches!(
            err,
            RecurloopError::Overflow {
                what: "launch grid x"
            }
        ),
        "{err:?}"
    );
    let err = engine
        .dispatch(
            FILL,
            LaunchDims {
                grid: [1, 1, 1],
                block: [4096, 1, 1],
            },
            &[
                engine.act.arg(),
                Arg::U32(1),
                Arg::U32(0),
                Arg::U32(0),
                Arg::F32(0.0),
            ],
        )
        .unwrap_err();
    assert!(matches!(err, RecurloopError::Overflow { .. }), "{err:?}");
    let err = engine
        .dispatch(FILL, cover(1, 1), &[engine.act.arg(), Arg::U32(1)])
        .unwrap_err();
    assert!(matches!(err, RecurloopError::Device { .. }), "{err:?}");
    let err = engine
        .dispatch(
            FILL,
            cover(1, 1),
            &[
                engine.act.arg(),
                Arg::U32(1),
                Arg::U32(0),
                Arg::U32(0),
                Arg::U32(0),
            ],
        )
        .unwrap_err();
    assert!(matches!(err, RecurloopError::Device { .. }), "{err:?}");
    assert!(engine.queue.borrow().is_empty());
}

#[test]
fn cross_checkpoint_restore_and_decode_are_refused() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, left_ref) = seeded(42, 1);
    let (_cfg, right_ref) = seeded(43, 1);
    let left = engine(&left_ref, WeightPrecision::Bf16, BUDGET);
    let right = engine(&right_ref, WeightPrecision::Bf16, BUDGET);
    assert_ne!(
        left.cache_key(DecodeMode::Cached, 4),
        right.cache_key(DecodeMode::Cached, 4)
    );
    let mut src = left.try_cache(DecodeMode::Cached, 4).unwrap();
    left.prefill(&mut src, &[3]).unwrap();
    let snap = left.fork(&src).unwrap();
    let shot = left.capture(&src).unwrap();
    let mut fresh = right.try_cache(DecodeMode::Cached, 4).unwrap();
    let allocs = right.live_buffers();
    let zeros = right.read_k(&fresh, 0, 0, 0).unwrap();
    assert!(right.restore(&mut fresh, &snap).is_err());
    assert!(right.restore_snapshot(&mut fresh, &shot).is_err());
    assert_eq!(fresh.cursor(), 0);
    assert_eq!(right.read_k(&fresh, 0, 0, 0).unwrap(), zeros);
    assert_eq!(right.live_buffers(), allocs);
    let cursor = src.cursor();
    assert!(right.decode_one(&mut src, 4).is_err());
    assert!(right.prefill(&mut src, &[4]).is_err());
    assert!(right.fork(&src).is_err());
    assert_eq!(src.cursor(), cursor);
    let mut own = right.try_cache(DecodeMode::Cached, 4).unwrap();
    right.prefill(&mut own, &[3]).unwrap();
    assert!(right.decode_one(&mut own, 4).is_ok());
}

#[test]
fn q8_refuses_a_bf16_cache() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let bf16 = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let q8 = engine(&reference, WeightPrecision::Q8_0, BUDGET);
    assert_ne!(
        bf16.cache_key(DecodeMode::Cached, 4),
        q8.cache_key(DecodeMode::Cached, 4)
    );
    let mut src = bf16.try_cache(DecodeMode::Cached, 4).unwrap();
    bf16.prefill(&mut src, &[3]).unwrap();
    let cursor = src.cursor();
    assert!(q8.prefill(&mut src, &[4]).is_err());
    assert!(q8.decode_one(&mut src, 4).is_err());
    assert!(q8.fork(&src).is_err());
    assert_eq!(src.cursor(), cursor);
    let mut fresh = q8.try_cache(DecodeMode::Cached, 4).unwrap();
    let zeros = q8.read_k(&fresh, 0, 0, 0).unwrap();
    assert!(q8.restore(&mut fresh, &src).is_err());
    assert!(
        q8.restore_snapshot(&mut fresh, &bf16.capture(&src).unwrap())
            .is_err()
    );
    assert_eq!(fresh.cursor(), 0);
    assert_eq!(q8.read_k(&fresh, 0, 0, 0).unwrap(), zeros);
}

fn seeded(seed: u64, eos: u32) -> (RecurloopConfig, RecurloopReference) {
    let cfg = RecurloopConfig::try_new(&RecurloopParams {
        vocab_size: 32,
        hidden_size: 32,
        mlp_size: Some(64),
        stage_depth: 1,
        num_heads: 1,
        num_kv_heads: 1,
        head_dim: Some(32),
        max_position_embeddings: 8,
        core_iterations: 1,
        passes: 1,
        norm_eps: None,
        hc_norm_eps: None,
        feedback_alpha: None,
        eos_token_id: Some(eos),
        tie_word_embeddings: true,
    })
    .unwrap();
    let reference = RecurloopReference::synthetic(&cfg, seed).unwrap();
    (cfg, reference)
}

fn seeded_width(width: usize, seed: u64) -> (RecurloopConfig, RecurloopReference) {
    let cfg = RecurloopConfig::try_new(&RecurloopParams {
        vocab_size: 16,
        hidden_size: width,
        mlp_size: Some(2 * width),
        stage_depth: 1,
        num_heads: 1,
        num_kv_heads: 1,
        head_dim: Some(width),
        max_position_embeddings: 4,
        core_iterations: 1,
        passes: 1,
        norm_eps: None,
        hc_norm_eps: None,
        feedback_alpha: None,
        eos_token_id: Some(1),
        tie_word_embeddings: true,
    })
    .unwrap();
    let reference = RecurloopReference::synthetic(&cfg, seed).unwrap();
    (cfg, reference)
}

fn replacement_bank(cfg: &RecurloopConfig) -> Vec<f32> {
    let width = cfg.passes * cfg.max_position_embeddings * cfg.hidden_size;
    (0..width)
        .map(|i| if i % 2 == 0 { 0.2 } else { -0.15 })
        .collect()
}

#[test]
fn live_cursor_blocks_bank_replacement_on_every_cache() {
    if require_device().is_none() {
        return;
    }
    let (cfg, reference) = seeded(42, 1);
    let mut engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let mut live = engine.try_cache(DecodeMode::Cached, 4).unwrap();
    let mut empty = engine.try_cache(DecodeMode::Cached, 4).unwrap();
    engine.decode_one(&mut live, 3).unwrap();
    let key = engine.cache_key(DecodeMode::Cached, 4);
    let kept = engine.read_k(&live, 0, 0, 0).unwrap();
    let cursor = live.cursor();
    assert!(
        engine
            .set_initial_state(&mut empty, &replacement_bank(&cfg))
            .is_err()
    );
    assert_eq!(engine.cache_key(DecodeMode::Cached, 4), key);
    assert_eq!(live.cursor(), cursor);
    assert_eq!(empty.cursor(), 0);
    assert_eq!(engine.read_k(&live, 0, 0, 0).unwrap(), kept);
    let gpu = engine.decode_one(&mut live, 4).unwrap();
    let mut replay = engine.try_cache(DecodeMode::Cached, 4).unwrap();
    engine.decode_one(&mut replay, 3).unwrap();
    let second = engine.decode_one(&mut replay, 4).unwrap();
    assert_eq!(gpu.logits, second.logits);
    assert_eq!(gpu.hidden, second.hidden);
}

#[test]
fn old_bank_snapshot_does_not_restore_into_a_fresh_cache() {
    if require_device().is_none() {
        return;
    }
    let (cfg, reference) = seeded(42, 1);
    let mut engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let mut cache = engine.try_cache(DecodeMode::Cached, 4).unwrap();
    engine.prefill(&mut cache, &[3]).unwrap();
    let shot = engine.capture(&cache).unwrap();
    assert_eq!(shot.cursor(), 1);
    engine.reset(&mut cache).unwrap();
    let replacement = replacement_bank(&cfg);
    engine.set_initial_state(&mut cache, &replacement).unwrap();
    let mut cpu = reference.clone();
    let mut arena = KvArena::try_new(&cfg, DecodeMode::Cached, 4).unwrap();
    cpu.set_initial_state(&mut arena, &replacement).unwrap();
    let fresh_engine = self::engine(&cpu, WeightPrecision::Bf16, BUDGET);
    assert_eq!(
        engine.cache_key(DecodeMode::Cached, 4),
        fresh_engine.cache_key(DecodeMode::Cached, 4)
    );
    let mut fresh = engine.try_cache(DecodeMode::Cached, 4).unwrap();
    let zeros = engine.read_k(&fresh, 0, 0, 0).unwrap();
    let allocs = engine.live_buffers();
    assert!(engine.restore_snapshot(&mut fresh, &shot).is_err());
    assert_eq!(fresh.cursor(), 0);
    assert_eq!(fresh.tokens(), []);
    assert_eq!(engine.read_k(&fresh, 0, 0, 0).unwrap(), zeros);
    assert_eq!(engine.live_buffers(), allocs);
    // The replacement bank decodes like the reference installed with it.
    let step = engine.decode_one(&mut fresh, 3).unwrap();
    let want = run_cpu(
        &dequant(&cpu, WeightPrecision::Bf16),
        DecodeMode::Cached,
        &[3],
        &[],
    );
    let (_, _, deq_cos, deq_abs) = parity_limits(WeightPrecision::Bf16);
    report(
        "replacement-bank",
        &step.logits,
        &want[0].logits,
        deq_cos,
        deq_abs,
    );
}

#[test]
fn exact_fit_budget_counts_every_cache_and_fork() {
    if require_device().is_none() {
        return;
    }
    let (cfg, reference) = seeded(42, 1);
    let fixed = fixed_bytes(&cfg, WeightPrecision::Bf16).unwrap();
    let cache = cache_bytes(&cfg, DecodeMode::Cached, 4).unwrap();
    let budget = fixed + cache;
    let engine = engine(&reference, WeightPrecision::Bf16, budget);
    let before = engine.live_buffers();
    let first = engine.try_cache(DecodeMode::Cached, 4).unwrap();
    let held = engine.live_buffers();
    assert_eq!(held, before + 3);
    let err = engine.fork(&first).unwrap_err();
    assert!(matches!(err, RecurloopError::Vram { .. }), "{err:?}");
    assert_eq!(engine.live_buffers(), held);
    let err = engine.try_cache(DecodeMode::Cached, 4).unwrap_err();
    assert!(matches!(err, RecurloopError::Vram { .. }), "{err:?}");
    assert_eq!(engine.live_buffers(), held);
    drop(first);
    assert_eq!(engine.live_buffers(), before);
    let again = engine.try_cache(DecodeMode::Cached, 4).unwrap();
    assert_eq!(engine.live_buffers(), held);
    drop(again);
}

#[test]
fn large_finite_initial_state_matches_the_reference() {
    if require_device().is_none() {
        return;
    }
    let (cfg, mut reference) = seeded(42, 1);
    let mut bank = reference.initial_state().to_vec();
    for (i, value) in bank.iter_mut().enumerate() {
        *value = if i % 2 == 0 { 1.0e20 } else { -1.0e20 };
    }
    let mut arena = KvArena::try_new(&cfg, DecodeMode::Cached, 4).unwrap();
    reference.set_initial_state(&mut arena, &bank).unwrap();
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let mut cache = engine.try_cache(DecodeMode::Cached, 4).unwrap();
    let step = engine.decode_one(&mut cache, 3).unwrap();
    let cpu = run_cpu(&reference, DecodeMode::Cached, &[3], &[]);
    assert!(step.logits.iter().any(|value| *value != 0.0));
    assert!(cpu[0].logits.iter().any(|value| value.abs() > 0.1));
    report("large-init", &step.logits, &cpu[0].logits, 0.999_98, 1.0e-2);
}

#[test]
fn kv_element_index_does_not_wrap_at_2_pow_32() {
    let slots = 16_777_216_u64;
    let capacity = 8_u64;
    let width = 32_u64;
    let lane0 = kv_element_index(0, 0, 0, 0, slots, capacity, width).unwrap();
    let lane1 = kv_element_index(1, 0, 0, 0, slots, capacity, width).unwrap();
    assert_eq!(lane0, 0);
    assert_eq!(lane1, 1_u64 << 32);
    assert!(kv_element_index(u64::MAX, 0, 0, 0, 2, 1, 1).is_err());
    assert!(kv_span_elems(u64::MAX, 2, 1, 1).is_err());
    let elems = kv_span_elems(2, slots, capacity, width).unwrap();
    assert_eq!(elems, lane1 * 2);
}

#[test]
fn admission_refuses_u32_launch_counts_before_allocation() {
    let two32 = 1_u64 << 32;
    assert_eq!(kv_span_elems(1, two32, 1, 2).unwrap(), 2 * two32);
    let err = admit_layout(1, two32, 1, 2, 32).unwrap_err();
    assert!(
        matches!(
            err,
            RecurloopError::Overflow {
                what: "slots per lane"
            }
        ),
        "{err:?}"
    );
    for (lanes, slots, capacity, width, hidden) in [
        (two32, 1, 1, 1, 1),
        (1, 1, two32, 1, 1),
        (1, 1, 1, two32, 1),
        (1, 1, 1, 1, two32),
    ] {
        let err = admit_layout(lanes, slots, capacity, width, hidden).unwrap_err();
        assert!(matches!(err, RecurloopError::Overflow { .. }), "{err:?}");
    }
    let edge = admit_layout(1, 1, 1 << 16, 1, 1 << 16).unwrap();
    assert_eq!(edge.hidden as u64, two32);
    let err = admit_layout(2, 1, 1 << 16, 1, 1 << 16).unwrap_err();
    assert!(
        matches!(
            err,
            RecurloopError::Overflow {
                what: "hidden storage"
            }
        ),
        "{err:?}"
    );
    let wide = admit_layout(1, u64::from(u32::MAX), 1, 2, 1).unwrap();
    assert_eq!(wide.kv as u64, 2 * (two32 - 1));
    for len in [
        0,
        1,
        u64::from(FILL_CHUNK),
        two32,
        two32 + 5,
        wide.kv as u64,
    ] {
        let mut next = 0_u64;
        for (off, n) in fill_chunks(len) {
            assert_eq!(off, next);
            assert!((1..=FILL_CHUNK).contains(&n));
            let (lo, hi) = split_u64(off);
            assert_eq!((u64::from(hi) << 32) | u64::from(lo), off);
            next += u64::from(n);
        }
        assert_eq!(next, len);
    }
    assert_eq!(split_u64(two32), (0, 1));
}

#[test]
fn a_same_key_cache_from_another_engine_is_refused() {
    if require_device().is_none() {
        return;
    }
    let (cfg, reference) = seeded(42, 1);
    let owner = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let mut other = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let key = owner.cache_key(DecodeMode::Cached, 4);
    assert_eq!(other.cache_key(DecodeMode::Cached, 4), key);
    let mut live = owner.try_cache(DecodeMode::Cached, 4).unwrap();
    owner.decode_one(&mut live, 3).unwrap();
    let mut empty = owner.try_cache(DecodeMode::Cached, 4).unwrap();
    let kept = owner.read_k(&live, 0, 0, 0).unwrap();
    let zeros = owner.read_k(&empty, 0, 0, 0).unwrap();
    let shot = owner.capture(&live).unwrap();
    let allocs = other.live_buffers();
    assert!(
        other
            .set_initial_state(&mut empty, &replacement_bank(&cfg))
            .is_err()
    );
    assert_eq!(other.cache_key(DecodeMode::Cached, 4), key);
    assert!(other.decode_one(&mut live, 4).is_err());
    assert!(other.decode_one(&mut empty, 3).is_err());
    assert!(other.prefill(&mut empty, &[3]).is_err());
    assert!(other.fork(&live).is_err());
    assert!(other.capture(&live).is_err());
    assert!(other.reset(&mut live).is_err());
    assert!(other.read_k(&live, 0, 0, 0).is_err());
    assert!(other.write_k(&mut empty, 0, 0, 0, &kept).is_err());
    assert!(other.scale_k(&mut live, 0, 0, 0, 2.0).is_err());
    assert!(other.read_hidden(&live, 0, 0).is_err());
    assert!(other.restore_snapshot(&mut empty, &shot).is_err());
    assert!(other.restore(&mut empty, &live).is_err());
    assert_eq!(other.live_buffers(), allocs);
    let mut mine = other.try_cache(DecodeMode::Cached, 4).unwrap();
    let mine_zeros = other.read_k(&mine, 0, 0, 0).unwrap();
    assert!(other.restore(&mut mine, &live).is_err());
    assert_eq!(mine.cursor(), 0);
    assert_eq!(other.read_k(&mine, 0, 0, 0).unwrap(), mine_zeros);
    assert_eq!(live.cursor(), 1);
    assert_eq!(empty.cursor(), 0);
    assert_eq!(empty.tokens(), []);
    assert_eq!(owner.read_k(&live, 0, 0, 0).unwrap(), kept);
    assert_eq!(owner.read_k(&empty, 0, 0, 0).unwrap(), zeros);
    other.restore_snapshot(&mut mine, &shot).unwrap();
    assert_eq!(mine.cursor(), 1);
    let moved = other.decode_one(&mut mine, 4).unwrap();
    let stayed = owner.decode_one(&mut live, 4).unwrap();
    assert_eq!(moved.logits, stayed.logits);
    assert_eq!(moved.hidden, stayed.hidden);
    owner.decode_one(&mut empty, 3).unwrap();
    assert_eq!(empty.cursor(), 1);
}

#[test]
fn norms_keep_epsilon_on_constant_large_rows() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let near = 1.0e21_f32;
    let next = f32::from_bits(near.to_bits() + 1);
    let rows: [f32; 10] = [
        near, near, -near, -near, 3.0e38, 3.0e38, near, next, 1.0, 2.0,
    ];
    let eps = 1.0e-6_f32;
    let x = upload(&engine, &rows);
    let w = upload(&engine, &[1.0, 1.0]);
    let b = upload(&engine, &[0.125, -0.25]);
    let y = scratch(&engine, rows.len());
    let layernorm = |x: &Mem, y: &Mem, batch: u32, eps: f32| {
        launch(
            &engine,
            LAYERNORM,
            one_thread(batch, 1),
            &[
                x.arg(),
                w.arg(),
                b.arg(),
                y.arg(),
                Arg::U32(2),
                Arg::U32(batch),
                Arg::U32(0),
                Arg::U32(0),
                Arg::U32(0),
                Arg::U32(0),
                Arg::F32(eps),
            ],
        );
        engine.read_all(y).unwrap()
    };
    let out = layernorm(&x, &y, 5, eps);
    eprintln!("recurloop metal layernorm rows {out:?}");
    assert!(out.iter().all(|value| value.is_finite()), "{out:?}");
    for row in 0..3 {
        assert_eq!(out[2 * row], 0.125, "row {row}: {out:?}");
        assert_eq!(out[2 * row + 1], -0.25, "row {row}: {out:?}");
    }
    let half_gap = (f64::from(next) - f64::from(near)) / 2.0;
    let expect = half_gap / (half_gap * half_gap + f64::from(eps)).sqrt();
    assert!(
        (f64::from(out[6]) - (0.125 - expect)).abs() < 1.0e-6,
        "{out:?}"
    );
    assert!(
        (f64::from(out[7]) - (-0.25 + expect)).abs() < 1.0e-6,
        "{out:?}"
    );
    let small = 0.5 / (0.25 + f64::from(eps)).sqrt();
    assert!(
        (f64::from(out[8]) - (0.125 - small)).abs() < 1.0e-6,
        "{out:?}"
    );
    assert!(
        (f64::from(out[9]) - (-0.25 + small)).abs() < 1.0e-6,
        "{out:?}"
    );
    let four = 4.0_f32;
    let four_next = f32::from_bits(four.to_bits() + 1);
    let gap = upload(&engine, &[four, four_next]);
    let gap_out = scratch(&engine, 2);
    let got = layernorm(&gap, &gap_out, 1, eps);
    let half = (f64::from(four_next) - f64::from(four)) / 2.0;
    let scaled = half / (half * half + f64::from(eps)).sqrt();
    assert!(scaled < 1.0e-3, "{scaled}");
    assert!(
        (f64::from(got[0]) - (0.125 - scaled)).abs() < 1.0e-6,
        "{got:?} {scaled}"
    );
    assert!(
        (f64::from(got[1]) - (-0.25 + scaled)).abs() < 1.0e-6,
        "{got:?} {scaled}"
    );
    let three = upload(&engine, &[near, near, near]);
    let w3 = upload(&engine, &[1.0, 1.0, 1.0]);
    let b3 = upload(&engine, &[0.125, -0.25, 0.5]);
    let three_out = scratch(&engine, 3);
    launch(
        &engine,
        LAYERNORM,
        one_thread(1, 1),
        &[
            three.arg(),
            w3.arg(),
            b3.arg(),
            three_out.arg(),
            Arg::U32(3),
            Arg::U32(1),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
            Arg::F32(eps),
        ],
    );
    assert_eq!(engine.read_all(&three_out).unwrap(), [0.125, -0.25, 0.5]);
    let top = upload(&engine, &[3.0e38, 3.0e38]);
    let top_out = scratch(&engine, 2);
    let tiny = layernorm(&top, &top_out, 1, f32::from_bits(1));
    assert_eq!(tiny, [0.125, -0.25]);
    let pair = upload(&engine, &[near, near]);
    let rms_out = scratch(&engine, 2);
    launch(
        &engine,
        RMSNORM,
        one_thread(1, 1),
        &[
            pair.arg(),
            w.arg(),
            rms_out.arg(),
            Arg::U32(2),
            Arg::U32(1),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
            Arg::F32(0.5),
            Arg::F32(eps),
        ],
    );
    let rms = engine.read_all(&rms_out).unwrap();
    assert!(
        rms.iter().all(|value| (value - 1.0).abs() < 1.0e-6),
        "{rms:?}"
    );
    let scalar_in = upload(&engine, &[near, near, 0.0, 0.0]);
    let scalar_out = scratch(&engine, 2);
    launch(
        &engine,
        RMS_SCALAR,
        one_thread(2, 1),
        &[
            scalar_in.arg(),
            scalar_out.arg(),
            Arg::U32(2),
            Arg::U32(2),
            Arg::U32(0),
            Arg::U32(0),
            Arg::F32(0.5),
            Arg::F32(eps),
        ],
    );
    let scalar = engine.read_all(&scalar_out).unwrap();
    assert!(((scalar[0] / near) - 1.0).abs() < 1.0e-6, "{scalar:?}");
    assert!(
        ((scalar[1] / eps.sqrt()) - 1.0).abs() < 1.0e-6,
        "{scalar:?}"
    );
    let head = upload(&engine, &[near, near]);
    launch(
        &engine,
        HEAD_RMS,
        one_thread(1, 1),
        &[
            head.arg(),
            Arg::U32(1),
            Arg::U32(2),
            Arg::U32(1),
            Arg::U32(0),
            Arg::F32(f32::EPSILON),
        ],
    );
    let head = engine.read_all(&head).unwrap();
    assert!(
        head.iter().all(|value| (value - 1.0).abs() < 1.0e-6),
        "{head:?}"
    );
}

fn ln_launch(
    engine: &RecurloopMetal,
    rows: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Vec<f32> {
    let n = weight.len();
    let batch = u32::try_from(rows.len() / n).unwrap();
    let x = upload(engine, rows);
    let w = upload(engine, weight);
    let b = upload(engine, bias);
    let y = scratch(engine, rows.len());
    launch(
        engine,
        LAYERNORM,
        one_thread(batch, 1),
        &[
            x.arg(),
            w.arg(),
            b.arg(),
            y.arg(),
            Arg::U32(u32::try_from(n).unwrap()),
            Arg::U32(batch),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
            Arg::F32(eps),
        ],
    );
    engine.read_all(&y).unwrap()
}

#[test]
fn layernorm_matches_the_f64_reference_on_extreme_rows() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let near = 1.0e21_f32;
    let rows: [[f32; 2]; 8] = [
        [f32::from_bits(0x6258_d717), f32::from_bits(0x6258_d718)],
        [f32::MAX, -f32::MAX],
        [near, near],
        [-near, -near],
        [3.0e38, 3.0e38],
        [near, f32::from_bits(near.to_bits() + 1)],
        [-f32::MAX, -f32::MAX],
        [f32::MIN_POSITIVE, -f32::from_bits(1)],
    ];
    let eps = 1.0e-6_f32;
    let weight = [1.0_f32, 1.0];
    let bias = [0.125_f32, -0.25];
    let flat: Vec<f32> = rows.iter().flatten().copied().collect();
    let out = ln_launch(&engine, &flat, &weight, &bias, eps);
    eprintln!("recurloop metal layernorm extreme rows {out:?}");
    // One ULP apart near 1e21: an f32 rescale by 1/max would round both to
    // 1.0 and return the bias; the power-of-two scale keeps the gap.
    assert_eq!(out[0..2], [-0.875, 0.75], "{out:?}");
    assert_eq!(out[2..4], [1.125, -1.25], "{out:?}");
    for row in 2..5 {
        assert_eq!(out[2 * row..2 * row + 2], bias, "row {row}: {out:?}");
    }
    assert_eq!(out[12..14], bias, "{out:?}");
    for (row, values) in rows.iter().enumerate() {
        let expect = num::layer_norm(values, &weight, &bias, eps);
        assert_eq!(
            bits(&out[2 * row..2 * row + 2]),
            bits(&expect),
            "row {row}: {out:?} {expect:?}"
        );
    }
    let weight7 = [0.5_f32, -2.0, 3.25, 1.0e-3, -7.5, 1.0, 0.0];
    let bias7 = [0.0_f32, 1.0, -1.0, 1.0e3, 0.5, -0.125, 2.0];
    let wide: [f32; 14] = [
        1.0e21, -3.0e-7, 4.5, 1.0e21, -2.0e30, 7.0, 0.0, 3.0e38, -3.0e38, 1.0, -1.0, 1.0e-30, 6.0,
        -6.0,
    ];
    let got = ln_launch(&engine, &wide, &weight7, &bias7, eps);
    let mut exact = 0_usize;
    for row in 0..2 {
        let cols = 7 * row..7 * row + 7;
        let expect = num::layer_norm(&wide[cols.clone()], &weight7, &bias7, eps);
        let bound = ln_bounds(&wide[cols.clone()], &weight7, &bias7, eps);
        for (col, ((&g, &e), &b)) in got[cols].iter().zip(&expect).zip(&bound).enumerate() {
            let err = (f64::from(g) - f64::from(e)).abs();
            assert!(err <= b, "row {row} col {col}: {g} vs {e} (bound {b})");
            exact += usize::from(g.to_bits() == e.to_bits());
        }
    }
    eprintln!("recurloop metal layernorm mixed rows bit-exact {exact}/14");
    // Random widths and magnitudes stay inside the same bound.
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut worst = 0.0_f64;
    let mut same = 0_usize;
    let mut total = 0_usize;
    for n in [3_usize, 31, 128, 509] {
        let mut row = Vec::with_capacity(4 * n);
        for _ in 0..4 * n {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let unit = (seed >> 40) as f32 / (1_u64 << 24) as f32 - 0.5;
            let scale = [1.0e-3_f32, 1.0, 37.0, 1.0e12][(seed & 3) as usize];
            row.push(unit * scale + 0.75 * scale);
        }
        let weight: Vec<f32> = (0..n).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
        let bias: Vec<f32> = (0..n).map(|i| (i % 3) as f32 * 0.125 - 0.125).collect();
        let got = ln_launch(&engine, &row, &weight, &bias, eps);
        for r in 0..4 {
            let cols = r * n..(r + 1) * n;
            let expect = num::layer_norm(&row[cols.clone()], &weight, &bias, eps);
            let bound = ln_bounds(&row[cols.clone()], &weight, &bias, eps);
            for ((&g, &e), &b) in got[cols].iter().zip(&expect).zip(&bound) {
                let err = (f64::from(g) - f64::from(e)).abs();
                worst = worst.max(err / b);
                same += usize::from(g.to_bits() == e.to_bits());
                total += 1;
            }
        }
    }
    eprintln!(
        "recurloop metal layernorm random rows worst {worst:.3} of the bound, bit-exact {same}/{total}"
    );
    assert!(worst <= 1.0, "{worst}");
}

/// Per element, four `f32` roundings of the terms the affine step adds:
/// `4 * EPSILON * (|w * t| + |b|)` with `t` the f64 normalized value, plus
/// the smallest normal float for rows whose terms underflow.
fn ln_bounds(x: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| (f64::from(v) - mean) * (f64::from(v) - mean))
        .sum::<f64>()
        / n;
    let inv = 1.0 / (var + f64::from(eps)).sqrt();
    x.iter()
        .zip(weight)
        .zip(bias)
        .map(|((&v, &w), &b)| {
            let t = (f64::from(v) - mean) * inv;
            4.0 * f64::from(f32::EPSILON) * ((f64::from(w) * t).abs() + f64::from(b).abs())
                + f64::from(f32::MIN_POSITIVE)
        })
        .collect()
}

fn tiny_cfg(passes: usize) -> RecurloopConfig {
    tiny_cfg_at(passes, 1)
}

fn tiny_cfg_at(passes: usize, positions: usize) -> RecurloopConfig {
    RecurloopConfig::try_new(&RecurloopParams {
        vocab_size: 8,
        hidden_size: 2,
        mlp_size: Some(2),
        stage_depth: 1,
        num_heads: 1,
        num_kv_heads: 1,
        head_dim: Some(2),
        max_position_embeddings: positions,
        core_iterations: 1,
        passes,
        norm_eps: None,
        hc_norm_eps: None,
        feedback_alpha: None,
        eos_token_id: Some(1),
        tie_word_embeddings: true,
    })
    .unwrap()
}

fn bank_of(cfg: &RecurloopConfig, policy: DecodeMode, capacity: usize) -> u64 {
    let kv = (cfg.num_kv_heads * cfg.head_dim) as u64;
    admit_layout(
        cfg.kv_lanes(policy) as u64,
        cfg.slots_per_lane().unwrap() as u64,
        capacity as u64,
        kv,
        cfg.hidden_size as u64,
    )
    .unwrap()
    .bank()
}

#[test]
fn grid_admission_counts_threads_per_axis() {
    let limits = [AXIS_THREADS; 3];
    let full = DecodeMode::FullPrefixParallelKv;
    // Past CUDA's 65,535 blocks in grid y: Metal takes the lanes.
    let over = tiny_cfg(65_536);
    let extent = launch_extent(&over, 65_536, bank_of(&over, full, 1)).unwrap();
    // The widest x launch clears a KV bank: 65,536 lanes, 3 slots, width 2.
    assert_eq!(extent, [cover_rows(65_536 * 3 * 2), 65_536, 1]);
    assert_eq!(extent[0], 393_216);
    admit_grid(extent, limits).unwrap();
    let err = admit_grid(extent, [AXIS_THREADS, 65_535, AXIS_THREADS]).unwrap_err();
    assert!(
        matches!(
            err,
            RecurloopError::Overflow {
                what: "launch grid y"
            }
        ),
        "{err:?}"
    );
    // A product's 32 threads per vocabulary row pass 2^32 threads on x.
    let vocab = RecurloopConfig::try_new(&RecurloopParams {
        vocab_size: 1 << 27,
        hidden_size: 2,
        mlp_size: Some(2),
        stage_depth: 1,
        num_heads: 1,
        num_kv_heads: 1,
        head_dim: Some(2),
        max_position_embeddings: 1,
        core_iterations: 1,
        passes: 1,
        norm_eps: None,
        hc_norm_eps: None,
        feedback_alpha: None,
        eos_token_id: Some(1),
        tie_word_embeddings: true,
    })
    .unwrap();
    let extent = launch_extent(&vocab, 1, 2).unwrap();
    assert_eq!(extent[0], 1_u64 << 32);
    let err = admit_grid(extent, limits).unwrap_err();
    assert!(
        matches!(
            err,
            RecurloopError::Overflow {
                what: "launch grid x"
            }
        ),
        "{err:?}"
    );
    for (need, what) in [
        ([AXIS_THREADS + 1, 1, 1], "launch grid x"),
        ([1, 1, AXIS_THREADS + 1], "launch grid z"),
    ] {
        let err = admit_grid(need, limits).unwrap_err();
        assert!(
            matches!(err, RecurloopError::Overflow { what: got } if got == what),
            "{err:?}"
        );
    }
    let (wide, _) = gqa();
    assert_eq!(launch_extent(&wide, 2, 0).unwrap(), [512 * 32, 2, 1]);
    assert_eq!(
        launch_extent(&wide, 1_000, 0).unwrap(),
        [512 * 1_000, 1_000, 1]
    );
}

/// [`super::cover_threads`] for a flattened span of `n` elements.
fn cover_rows(n: u64) -> u64 {
    super::cover_threads(n)
}

/// 65,537 lanes, past CUDA's 65,535 blocks in grid y and past `u16::MAX`
/// as a lane index, over two positions: the second step gathers each
/// lane's committed hidden into the next lane (rows 1..=65,536).
#[test]
fn full_prefix_lanes_past_cuda_grid_y_decode_on_metal() {
    if require_device().is_none() {
        return;
    }
    let full = DecodeMode::FullPrefixParallelKv;
    let lanes = 65_537_usize;
    let wide = tiny_cfg_at(lanes, 2);
    let reference = RecurloopReference::synthetic(&wide, 7).unwrap();
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let mut cache = engine.try_cache(full, 2).unwrap();
    let first = engine.decode_one(&mut cache, 3).unwrap();
    let mut poked = engine.fork(&cache).unwrap();
    let steps = [first, engine.decode_one(&mut cache, 5).unwrap()];
    assert_eq!(cache.cursor(), 2);
    let cpu = run_cpu(
        &dequant(&reference, WeightPrecision::Bf16),
        full,
        &[3, 5],
        &[],
    );
    let (_, _, deq_cos, deq_abs) = parity_limits(WeightPrecision::Bf16);
    for (pos, (step, want)) in steps.iter().zip(&cpu).enumerate() {
        assert_eq!(step.lane_hiddens.len(), lanes);
        report(
            &format!("lanes-65537-pos{pos}-logits"),
            &step.logits,
            &want.logits,
            deq_cos,
            deq_abs,
        );
        for lane in [0, 1, 65_535, 65_536] {
            report(
                &format!("lanes-65537-pos{pos}-lane{lane}"),
                &step.lane_hiddens[lane],
                &want.lane_hiddens[lane],
                deq_cos,
                deq_abs,
            );
        }
    }
    // The last lane's committed hidden is the one past u16::MAX.
    let last = engine.read_hidden(&cache, lanes - 1, 1).unwrap();
    assert_eq!(bits(&last), bits(&steps[1].lane_hiddens[lanes - 1]));
    // The gather into row 65,536 reads lane 65,535's position-0 hidden: a
    // different hidden there moves lane 65,536 and leaves lane 65,535.
    let width = wide.hidden_size;
    engine
        .write_hidden(&mut poked, lanes - 2, 0, &vec![4.0; width])
        .unwrap();
    let moved = engine.decode_one(&mut poked, 5).unwrap();
    assert_eq!(
        bits(&moved.lane_hiddens[lanes - 2]),
        bits(&steps[1].lane_hiddens[lanes - 2])
    );
    assert_ne!(
        bits(&moved.lane_hiddens[lanes - 1]),
        bits(&steps[1].lane_hiddens[lanes - 1]),
        "the feedback gather did not reach lane 65,536"
    );
}

#[test]
fn every_launch_fits_the_admitted_grid_extent() {
    if require_device().is_none() {
        return;
    }
    for (cfg, reference) in [mha(3, 2), gqa()] {
        let mut engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
        let device = engine.grid;
        for policy in [DecodeMode::Cached, DecodeMode::FullPrefixParallelKv] {
            let capacity = 4;
            let lanes = cfg.kv_lanes(policy) as u64;
            let extent = launch_extent(&cfg, lanes, bank_of(&cfg, policy, capacity)).unwrap();
            // Every launch below is checked against exactly this extent.
            engine.grid = extent;
            let mut cache = engine.try_cache(policy, capacity).unwrap();
            engine.prefill(&mut cache, &[3, 1, 5]).unwrap();
            engine.decode_one_probed(&mut cache, 4).unwrap();
            let copy = engine.fork(&cache).unwrap();
            engine.reset(&mut cache).unwrap();
            engine.restore(&mut cache, &copy).unwrap();
            engine.scale_k(&mut cache, 0, 0, 0, 2.0).unwrap();
            assert_eq!(cache.cursor(), 4);
            drop(copy);
            drop(cache);
            for axis in 0..3 {
                let mut tight = engine.grid;
                tight[axis] -= 1;
                let saved = engine.grid;
                engine.grid = tight;
                let before = engine.live_buffers();
                let err = engine.try_cache(policy, capacity).unwrap_err();
                assert!(matches!(err, RecurloopError::Overflow { .. }), "{err:?}");
                assert_eq!(engine.live_buffers(), before);
                engine.grid = saved;
            }
        }
        engine.grid = device;
    }
}

/// The compensated dot product's bound (Ogita, Rump and Oishi's Dot2): one
/// rounding of the exact value plus `gamma(2n)^2` of the summed term
/// magnitudes, `2n` covering the lane butterfly's merges, plus a margin for
/// the `f64` sum the reference takes.
fn dot2_bound(exact: f64, terms: f64, n: usize) -> f64 {
    let u = f64::from(f32::EPSILON) / 2.0;
    let nu = 2.0 * n as f64 * u;
    let gamma = nu / (1.0 - nu);
    u * exact.abs() + gamma * gamma * terms + terms * 2.0_f64.powi(-44)
}

/// Deterministic values in `+-[0.5, 2)` with full `f32` mantissas.
fn full_mantissas(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = (state >> 40) as f32 / (1_u64 << 24) as f32;
            let sign = if state & (1 << 20) == 0 { 1.0 } else { -1.0 };
            sign * (0.5 + 1.5 * unit)
        })
        .collect()
}

/// Each row's last term cancels the `f32` rounding of the others' sum, so the
/// exact result is that rounding's residue, below one `f32` ulp of the
/// terms. A plain `f32` sum misses it by more than the residue; the pair
/// sum must land inside the Dot2 bound. Both the 32-lane BF16 row (pairs
/// merged by the butterfly) and the one-thread right product are held to it.
#[test]
fn compensated_dot_products_survive_cancellation() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let mut plain_misses = 0_usize;

    // BF16 row against four batch vectors; the last weight is 1.
    let k = 96_usize;
    let batch = 4_usize;
    let mut w: Vec<u32> = full_mantissas(7, k)
        .iter()
        .map(|value| value.to_bits() >> 16)
        .collect();
    w[k - 1] = 0x3F80;
    let wf: Vec<f64> = w
        .iter()
        .map(|&b| f64::from(f32::from_bits(b << 16)))
        .collect();
    let packed: Vec<f32> = w
        .chunks(2)
        .map(|pair| f32::from_bits(pair[0] | (pair[1] << 16)))
        .collect();
    let mut x = Vec::with_capacity(k * batch);
    let mut want = Vec::with_capacity(batch);
    for b in 0..batch {
        let mut row = full_mantissas(100 + b as u64, k);
        let partial: f64 = (0..k - 1).map(|j| wf[j] * f64::from(row[j])).sum();
        row[k - 1] = -(partial as f32);
        let terms: f64 = (0..k).map(|j| (wf[j] * f64::from(row[j])).abs()).sum();
        let plain = (0..k).fold(0.0_f32, |acc, j| acc + (wf[j] as f32) * row[j]);
        want.push((partial + f64::from(row[k - 1]), terms, plain));
        x.extend_from_slice(&row);
    }
    let wm = upload(&engine, &packed);
    let xm = upload(&engine, &x);
    let ym = scratch(&engine, batch);
    launch(
        &engine,
        BF16_GEMV,
        gemv_dims(1, batch as u32),
        &[
            wm.arg(),
            xm.arg(),
            ym.arg(),
            Arg::U32(1),
            Arg::U32(k as u32),
            Arg::U32(batch as u32),
            Arg::U32(k as u32),
            Arg::U32(1),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
        ],
    );
    let got = engine.read_all(&ym).unwrap();
    for (b, &(exact, terms, plain)) in want.iter().enumerate() {
        let bound = dot2_bound(exact, terms, k);
        let err = (f64::from(got[b]) - exact).abs();
        eprintln!(
            "recurloop metal dot2 bf16 batch {b}: exact {exact:e} err {err:e} bound {bound:e}"
        );
        assert!(err <= bound, "bf16 batch {b}: {err:e} > {bound:e}");
        plain_misses += usize::from((f64::from(plain) - exact).abs() > bound);
    }

    // Right product: x is shared, so each column's last weight cancels.
    let rows = 96_usize;
    let cols = 4_usize;
    let mut xr = full_mantissas(300, rows);
    xr[rows - 1] = 1.0;
    let mut wr = full_mantissas(301, rows * cols);
    let mut want = Vec::with_capacity(cols);
    for col in 0..cols {
        let term = |r: usize, wr: &[f32]| f64::from(xr[r]) * f64::from(wr[r * cols + col]);
        let partial: f64 = (0..rows - 1).map(|r| term(r, &wr)).sum();
        wr[(rows - 1) * cols + col] = -(partial as f32);
        let terms: f64 = (0..rows).map(|r| term(r, &wr).abs()).sum();
        let plain = (0..rows).fold(0.0_f32, |acc, r| acc + xr[r] * wr[r * cols + col]);
        want.push((
            partial + f64::from(wr[(rows - 1) * cols + col]),
            terms,
            plain,
        ));
    }
    let wm = upload(&engine, &wr);
    let xm = upload(&engine, &xr);
    let ym = scratch(&engine, cols);
    launch(
        &engine,
        GEMV_RIGHT,
        one_thread(cols as u32, 1),
        &[
            wm.arg(),
            xm.arg(),
            ym.arg(),
            Arg::U32(rows as u32),
            Arg::U32(cols as u32),
            Arg::U32(1),
            Arg::U32(rows as u32),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
        ],
    );
    let got = engine.read_all(&ym).unwrap();
    for (col, &(exact, terms, plain)) in want.iter().enumerate() {
        let bound = dot2_bound(exact, terms, rows);
        let err = (f64::from(got[col]) - exact).abs();
        eprintln!(
            "recurloop metal dot2 right col {col}: exact {exact:e} err {err:e} bound {bound:e}"
        );
        assert!(err <= bound, "right col {col}: {err:e} > {bound:e}");
        plain_misses += usize::from((f64::from(plain) - exact).abs() > bound);
    }
    // The case has teeth: a plain f32 sum fails the same bound.
    eprintln!("recurloop metal dot2 plain f32 misses {plain_misses}/8");
    assert!(
        plain_misses > 0,
        "the cancellation rows do not separate the sums"
    );
}

#[test]
fn single_kernels_match_their_host_forms() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    // RoPE: the adjacent-pair rotation in f32, bit for bit.
    let heads = 3_usize;
    let dim = 8_usize;
    let x: Vec<f32> = (0..heads * dim)
        .map(|i| (i as f32 * 0.37).sin() * 3.0)
        .collect();
    let freq: Vec<f32> = (0..dim / 2)
        .flat_map(|j| {
            let angle = 0.3 * (j as f32 + 1.0);
            [angle.cos(), angle.sin()]
        })
        .collect();
    let xm = upload(&engine, &x);
    let fm = upload(&engine, &freq);
    launch(
        &engine,
        ROPE,
        one_thread(heads as u32, 1),
        &[
            xm.arg(),
            fm.arg(),
            Arg::U32(heads as u32),
            Arg::U32(dim as u32),
            Arg::U32(1),
            Arg::U32(0),
            Arg::U32(0),
        ],
    );
    // Metal may fuse one product of each pair into an fma (the PTX does), so
    // each element is held to one f32 rounding of its two terms, the bound
    // both the fused and the unfused form meet, around the f64 rotation.
    let got = engine.read_all(&xm).unwrap();
    let mut exact = 0_usize;
    for head in 0..heads {
        for pair in 0..dim / 2 {
            let (c, s) = (f64::from(freq[2 * pair]), f64::from(freq[2 * pair + 1]));
            let at = head * dim + 2 * pair;
            let (x0, x1) = (f64::from(x[at]), f64::from(x[at + 1]));
            for (offset, want, terms) in [
                (0, x0 * c - x1 * s, (x0 * c).abs() + (x1 * s).abs()),
                (1, x0 * s + x1 * c, (x0 * s).abs() + (x1 * c).abs()),
            ] {
                let err = (f64::from(got[at + offset]) - want).abs();
                let bound = f64::from(f32::EPSILON) * terms;
                assert!(err <= bound, "rope {at}+{offset}: {err} > {bound}");
                exact += usize::from(got[at + offset] == want as f32);
            }
        }
    }
    eprintln!(
        "recurloop metal rope correctly rounded {exact}/{}",
        heads * dim
    );
    // Router coefficients: base + scale * tanh(raw).
    let raw = [-3.0_f32, -0.25, 0.0, 0.5, 2.0, 9.0];
    let base = [0.1_f32, -0.2, 0.3];
    let rm = upload(&engine, &raw);
    let bm = upload(&engine, &base);
    let om = scratch(&engine, raw.len());
    launch(
        &engine,
        TANH_AFFINE,
        one_thread(3, 2),
        &[
            rm.arg(),
            bm.arg(),
            om.arg(),
            Arg::U32(3),
            Arg::U32(2),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
            Arg::F32(0.75),
        ],
    );
    let got = engine.read_all(&om).unwrap();
    for (i, (&g, &r)) in got.iter().zip(&raw).enumerate() {
        let e = num::hc_coeff(base[i % 3], 0.75, r);
        assert!(ulp_gap(g, e) <= 4, "tanh {i}: {g} vs {e}");
    }
    // Sigmoid gate times carry against the f64 logistic.
    let gate = [-80.0_f32, -4.0, -0.5, 0.0, 0.5, 4.0, 80.0, 1.0e-3];
    let carried = [2.0_f32, -1.5, 0.25, 3.0, -0.75, 1.0, 5.0, -2.0];
    let gm = upload(&engine, &gate);
    let cm = upload(&engine, &carried);
    let pm = scratch(&engine, gate.len());
    launch(
        &engine,
        SIGMOID_MUL,
        cover(gate.len() as u32, 1),
        &[
            cm.arg(),
            gm.arg(),
            pm.arg(),
            Arg::U32(gate.len() as u32),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
        ],
    );
    let got = engine.read_all(&pm).unwrap();
    for (i, ((&g, &c), &s)) in got.iter().zip(&carried).zip(&gate).enumerate() {
        let e = (f64::from(c) * num::sigmoid(f64::from(s))) as f32;
        assert!(ulp_gap(g, e) <= 4, "sigmoid {i}: {g} vs {e}");
    }
    // Squared ReLU, in place. At 2e19 the square passes f32::MAX and half
    // of it does not: the kernel halves first and returns 2e38.
    let pre = [-2.0_f32, -0.0, 0.0, 0.5, 3.0, 1.0e19, 2.0e19, 2.6e19];
    let sm = upload(&engine, &pre);
    launch(
        &engine,
        SQRELU,
        cover(pre.len() as u32, 1),
        &[
            sm.arg(),
            sm.arg(),
            Arg::U32(pre.len() as u32),
            Arg::U32(0),
            Arg::U32(0),
        ],
    );
    let got = engine.read_all(&sm).unwrap();
    let want: Vec<f32> = pre
        .iter()
        .map(|&v| {
            let r = f64::from(v).max(0.0);
            (0.5 * r * r) as f32
        })
        .collect();
    assert_eq!(bits(&got), bits(&want));
    assert!(got.iter().all(|value| value.is_finite()), "{got:?}");
    assert!((got[6] / 2.0e38 - 1.0).abs() < 1.0e-6, "{got:?}");
    // Attention over three positions against the f64 host form.
    let cache_dim = 4_usize;
    let time = 3_usize;
    let q: Vec<f32> = (0..2 * cache_dim).map(|i| 0.3 - i as f32 * 0.1).collect();
    let k: Vec<f32> = (0..time * cache_dim)
        .map(|i| (i as f32 * 0.7).cos())
        .collect();
    let v: Vec<f32> = (0..time * cache_dim)
        .map(|i| (i as f32 * 0.4).sin() * 2.0)
        .collect();
    let qm = upload(&engine, &q);
    let km = upload(&engine, &k);
    let vm = upload(&engine, &v);
    let out = scratch(&engine, 2 * cache_dim);
    let scale = 1.0 / (cache_dim as f32).sqrt();
    launch(
        &engine,
        GQA,
        one_thread(2, 1),
        &[
            qm.arg(),
            km.arg(),
            vm.arg(),
            out.arg(),
            Arg::U32(2),
            Arg::U32(1),
            Arg::U32(cache_dim as u32),
            Arg::U32(time as u32),
            Arg::U32(time as u32),
            Arg::U32(1),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(2),
            Arg::U32(1),
            Arg::U32(0),
            Arg::U32(0),
            Arg::F32(scale),
        ],
    );
    let got = engine.read_all(&out).unwrap();
    let want = num::causal_gqa(&q, &k, &v, 2, 1, cache_dim);
    report("single-gqa", &got, &want, 0.999_999_9, 1.0e-6);
}

/// Whether `err` is the refusal of a cache a failed bank write marked.
fn marked(err: &RecurloopError) -> bool {
    matches!(err, RecurloopError::Device { detail } if detail.contains("incomplete"))
}

/// A reset whose clears cannot be issued (a one-thread grid refuses every
/// fill launch) fails after it has dropped the cursor and marked the cache.
/// Every call that would read or extend the banks then refuses it, a
/// tainted cache is no restore source, and a reset or a restore that lands
/// makes it whole: it then replays bit for bit like a fresh cache.
#[test]
fn a_failed_reset_refuses_the_cache_until_a_clean_reset() {
    if require_device().is_none() {
        return;
    }
    let (cfg, reference) = mha(2, 1);
    let mut engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let full = DecodeMode::FullPrefixParallelKv;
    let mut cache = engine.try_cache(full, 8).unwrap();
    engine.prefill(&mut cache, &[3, 4]).unwrap();
    let shot = engine.fork(&cache).unwrap();
    let fresh = run_gpu(&engine, full, &[3, 4, 5], &[]);
    let device_grid = engine.grid;
    let fail_reset = |engine: &mut RecurloopMetal, cache: &mut super::MetalCache| {
        engine.grid = [1, 1, 1];
        let err = engine.reset(cache).unwrap_err();
        engine.grid = device_grid;
        assert!(matches!(err, RecurloopError::Overflow { .. }), "{err:?}");
        assert!(cache.needs_reset());
        assert_eq!(cache.cursor(), 0);
        assert_eq!(cache.tokens(), []);
    };
    fail_reset(&mut engine, &mut cache);
    let held = engine.live_buffers();
    let kv = vec![1.0_f32; cfg.num_kv_heads * cfg.head_dim];
    let hidden = vec![1.0_f32; cfg.hidden_size];
    for (call, err) in [
        ("decode", engine.decode_one(&mut cache, 5).unwrap_err()),
        (
            "probed decode",
            engine.decode_one_probed(&mut cache, 5).unwrap_err(),
        ),
        ("prefill", engine.prefill(&mut cache, &[3]).unwrap_err()),
        ("fork", engine.fork(&cache).unwrap_err()),
        ("capture", engine.capture(&cache).unwrap_err()),
        (
            "scale_k",
            engine.scale_k(&mut cache, 0, 0, 0, 2.0).unwrap_err(),
        ),
        ("read_k", engine.read_k(&cache, 0, 0, 0).unwrap_err()),
        (
            "write_k",
            engine.write_k(&mut cache, 0, 0, 0, &kv).unwrap_err(),
        ),
        ("read_hidden", engine.read_hidden(&cache, 0, 0).unwrap_err()),
        (
            "write_hidden",
            engine.write_hidden(&mut cache, 0, 0, &hidden).unwrap_err(),
        ),
        (
            "set_initial_state",
            engine
                .set_initial_state(&mut cache, &replacement_bank(&cfg))
                .unwrap_err(),
        ),
    ] {
        assert!(marked(&err), "{call}: {err:?}");
    }
    let mut other = engine.try_cache(full, 8).unwrap();
    let err = engine.restore(&mut other, &cache).unwrap_err();
    assert!(marked(&err), "restore from a marked cache: {err:?}");
    assert_eq!(other.cursor(), 0);
    assert!(!other.needs_reset());
    drop(other);
    assert_eq!(engine.live_buffers(), held, "a refusal allocated");
    assert!(cache.needs_reset());

    engine.reset(&mut cache).unwrap();
    assert!(!cache.needs_reset());
    for slot in 0..cache.slots() {
        let row = engine.read_k(&cache, 1, slot, 1).unwrap();
        assert!(row.iter().all(|&value| value == 0.0), "slot {slot}");
    }
    let replay = engine.prefill(&mut cache, &[3, 4, 5]).unwrap();
    assert_eq!(bits(&replay[2].logits), bits(&fresh[2].logits));

    // A restore overwrites every bank, so one that lands clears the mark.
    fail_reset(&mut engine, &mut cache);
    engine.restore(&mut cache, &shot).unwrap();
    assert!(!cache.needs_reset());
    assert_eq!(cache.cursor(), 2);
    assert_eq!(cache.tokens(), [3, 4]);
    let resumed = engine.decode_one(&mut cache, 5).unwrap();
    assert_eq!(bits(&resumed.logits), bits(&fresh[2].logits));
    // So does a host snapshot.
    let host = engine.capture(&shot).unwrap();
    fail_reset(&mut engine, &mut cache);
    engine.restore_snapshot(&mut cache, &host).unwrap();
    assert!(!cache.needs_reset());
    let again = engine.decode_one(&mut cache, 5).unwrap();
    assert_eq!(bits(&again.logits), bits(&fresh[2].logits));
}

/// `x . w` in f64, rounded once: the reference's product for one row.
fn dot_f64(w: &[f32], x: &[f32]) -> f32 {
    num::narrow(
        w.iter()
            .zip(x)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum(),
    )
}

/// Each product kernel on one 64-column row against four inputs whose
/// products leave f32: 2^127 at columns 0 and 32 against weights 1 and -2
/// passes `f32::MAX` on its partial sum and lands on -2^127; a sum past f32
/// is +Inf; an infinite input decides the sum; and 2^127 + 2^127 + 1.5 -
/// 2^128 leaves exactly 1.5 (a sequential f64 sum loses the 1.5 at 2^128).
/// The bf16 and `Q8_0` rows run on 32 lanes (columns 0 and 32 share lane 0),
/// the right product on one thread. The first three are the f64
/// reference's results; every kernel returns all four bit for bit.
#[test]
fn products_past_f32_with_a_finite_sum_stay_finite() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let k = 64_usize;
    let big = f32::from_bits(254 << 23);
    assert_eq!(f64::from(big), 2.0_f64.powi(127));
    let mut w = vec![0.0_f32; k];
    w[0] = 1.0;
    w[1] = 1.0;
    w[2] = 0.5;
    w[32] = -2.0;
    let mut rows = vec![vec![0.0_f32; k]; 4];
    rows[0][0] = big;
    rows[0][32] = big;
    rows[1][0] = big;
    rows[1][32] = -big;
    rows[2][0] = f32::INFINITY;
    rows[2][32] = big;
    rows[3][0] = big;
    rows[3][1] = big;
    rows[3][2] = 3.0;
    rows[3][32] = big;
    let want = [-big, f32::INFINITY, f32::INFINITY, 1.5];
    let sequential: Vec<f32> = rows.iter().map(|x| dot_f64(&w, x)).collect();
    assert_eq!(sequential, [-big, f32::INFINITY, f32::INFINITY, 0.0]);
    let batch = rows.len() as u32;
    let x: Vec<f32> = rows.iter().flatten().copied().collect();
    let xm = upload(&engine, &x);

    // bf16: two weights per word, little end first.
    let halves: Vec<u32> = w.iter().map(|value| value.to_bits() >> 16).collect();
    let bf16: Vec<f32> = halves
        .chunks(2)
        .map(|pair| f32::from_bits(pair[0] | (pair[1] << 16)))
        .collect();
    // Q8_0: two blocks with scale 2^-6 (f16 0x2400); 64, 32 and -128 are
    // 1, 0.5 and -2 exactly.
    let mut q8 = [0_u8; 68];
    q8[0..2].copy_from_slice(&0x2400_u16.to_le_bytes());
    q8[2] = 64;
    q8[3] = 64;
    q8[4] = 32;
    q8[34..36].copy_from_slice(&0x2400_u16.to_le_bytes());
    q8[36] = (-128_i8).to_le_bytes()[0];
    let q8: Vec<f32> = q8
        .chunks(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect();
    for (tag, kernel, packed) in [("bf16", BF16_GEMV, &bf16), ("q8", Q8_GEMV, &q8)] {
        let wm = upload(&engine, packed);
        let ym = scratch(&engine, rows.len());
        launch(
            &engine,
            kernel,
            gemv_dims(1, batch),
            &[
                wm.arg(),
                xm.arg(),
                ym.arg(),
                Arg::U32(1),
                Arg::U32(k as u32),
                Arg::U32(batch),
                Arg::U32(k as u32),
                Arg::U32(1),
                Arg::U32(0),
                Arg::U32(0),
                Arg::U32(0),
            ],
        );
        let got = engine.read_all(&ym).unwrap();
        eprintln!("recurloop metal {tag} gemv past f32 {got:?}");
        assert_eq!(bits(&got), bits(&want), "{tag}: {got:?} vs {want:?}");
    }
    let wm = upload(&engine, &w);
    let ym = scratch(&engine, rows.len());
    launch(
        &engine,
        GEMV_RIGHT,
        one_thread(1, batch),
        &[
            wm.arg(),
            xm.arg(),
            ym.arg(),
            Arg::U32(k as u32),
            Arg::U32(1),
            Arg::U32(batch),
            Arg::U32(k as u32),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
        ],
    );
    let got = engine.read_all(&ym).unwrap();
    eprintln!("recurloop metal right gemv past f32 {got:?}");
    assert_eq!(bits(&got), bits(&want), "right: {got:?} vs {want:?}");
}

/// Attention on finite keys whose dot products with the query pass
/// `f32::MAX` (1e40 and 2e40 for head 0, a tie between two keys at 2e40 in
/// the second case) against the f64 host form: the winning key takes all
/// the weight, a tie splits it, and no score becomes Inf - Inf.
#[test]
fn attention_on_finite_keys_past_the_f32_dot_range_matches_f64() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let dim = 4_usize;
    let q = [1.0e20_f32, 1.0e20, -3.0e19, 0.5, 0.3, -0.2, 0.1, 0.05];
    let keys: [[f32; 4]; 4] = [
        [1.0e20, 0.0, 0.0, 0.0],
        [1.0e20, 1.0e20, 0.0, 0.0],
        [-1.0e20, 0.0, 0.0, 1.0],
        [1.0e20, 1.0e20, 0.0, 0.0],
    ];
    for time in [3_usize, 4] {
        let k: Vec<f32> = keys[..time].iter().flatten().copied().collect();
        let v: Vec<f32> = (0..time * dim)
            .map(|i| (i as f32 * 0.4).sin() * 2.0)
            .collect();
        let qm = upload(&engine, &q);
        let km = upload(&engine, &k);
        let vm = upload(&engine, &v);
        let out = scratch(&engine, 2 * dim);
        launch(
            &engine,
            GQA,
            one_thread(2, 1),
            &[
                qm.arg(),
                km.arg(),
                vm.arg(),
                out.arg(),
                Arg::U32(2),
                Arg::U32(1),
                Arg::U32(dim as u32),
                Arg::U32(time as u32),
                Arg::U32(time as u32),
                Arg::U32(1),
                Arg::U32(0),
                Arg::U32(0),
                Arg::U32(2),
                Arg::U32(1),
                Arg::U32(0),
                Arg::U32(0),
                Arg::F32(1.0 / (dim as f32).sqrt()),
            ],
        );
        let got = engine.read_all(&out).unwrap();
        let want = num::causal_gqa(&q, &k, &v, 2, 1, dim);
        eprintln!("recurloop metal huge-key gqa time {time}: {got:?} vs {want:?}");
        assert!(got.iter().all(|value| value.is_finite()), "{got:?}");
        assert_eq!(bits(&got), bits(&want), "time {time}");
    }
}

/// A key written through `write_k` with every element 1e38 and the
/// query's sign: its dot product with the head-normalized query (at least
/// sqrt(128) * 1e38) passes `f32::MAX`, so the step used to turn into NaN.
/// It now attends like the reference run on the same edited arena, where
/// that position takes all the weight and the negated key none.
#[test]
fn keys_past_the_f32_dot_range_decode_like_the_reference() {
    if require_device().is_none() {
        return;
    }
    let (cfg, reference) = mha(1, 2);
    let precision = WeightPrecision::Bf16;
    let oracle = dequant(&reference, precision);
    let engine = engine(&reference, precision, BUDGET);
    let mode = DecodeMode::Cached;
    let mut cache = engine.try_cache(mode, 8).unwrap();
    let mut arena = KvArena::try_new(&cfg, mode, 8).unwrap();
    engine.prefill(&mut cache, &[3, 4]).unwrap();
    oracle.prefill(&mut arena, &[3, 4]).unwrap();
    // The first attention's query at the next position, from a fork.
    let mut plain_cache = engine.fork(&cache).unwrap();
    let (plain, probe) = engine.decode_one_probed(&mut plain_cache, 5).unwrap();
    let key: Vec<f32> = probe.q[..cfg.head_dim]
        .iter()
        .map(|&q| if q < 0.0 { -1.0e38 } else { 1.0e38 })
        .collect();
    let neg: Vec<f32> = key.iter().map(|value| -value).collect();
    let slot = slot_index(&cfg, KvSection::Prelude, 0).unwrap();
    for (pos, row) in [(0, &key), (1, &neg)] {
        engine.write_k(&mut cache, 0, slot, pos, row).unwrap();
        arena.write_k(0, slot, pos, row).unwrap();
    }
    let gpu = engine.decode_one(&mut cache, 5).unwrap();
    let cpu = oracle.decode_one(&mut arena, 5).unwrap();
    let (_, _, deq_cos, deq_abs) = parity_limits(precision);
    report(
        "huge-keys-logits",
        &gpu.logits,
        &cpu.logits,
        deq_cos,
        deq_abs,
    );
    report(
        "huge-keys-hidden",
        &gpu.hidden,
        &cpu.hidden,
        deq_cos,
        deq_abs,
    );
    let (moved, _, _) = drift(&gpu.logits, &plain.logits);
    eprintln!("recurloop metal huge-keys moved logits by {moved:.8e}");
    assert!(moved > 1.0e-5, "the edited keys left the step unchanged");
}

/// RMS and layer norms on rows of 2^-75 at the smallest admitted epsilon
/// (2^-149): the squares (2^-150) underflow f32 and epsilon is subnormal,
/// yet the reference gives mean(x^2) + eps = 3 * 2^-150 and 1/sqrt(3). The
/// kernels scale the row by 2^75 and epsilon by 2^150 (to exactly 2), and
/// match the reference to the last bit on those rows and within one unit
/// in the last place on the others.
#[test]
fn norms_keep_the_variance_of_tiny_rows_at_the_smallest_epsilon() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let tiny = f32::from_bits(52 << 23);
    let sub = f32::from_bits(1);
    let eps = sub;
    assert_eq!(f64::from(tiny), 2.0_f64.powi(-75));
    let third = (1.0_f64 / 3.0_f64.sqrt()) as f32;
    let check = |tag: &str, got: &[f32], want: &[f32], exact: usize| {
        eprintln!("recurloop metal tiny {tag} {got:?} vs {want:?}");
        for (i, (&g, &e)) in got.iter().zip(want).enumerate() {
            assert!(g.is_finite(), "{tag} {i}: {g}");
            if i < exact {
                assert_eq!(g.to_bits(), e.to_bits(), "{tag} {i}: {g} vs {e}");
            } else {
                assert!(ulp_gap(g, e) <= 1, "{tag} {i}: {g} vs {e}");
            }
        }
    };
    let rows: [[f32; 2]; 5] = [
        [tiny, tiny],
        [tiny, -tiny],
        [sub, 0.0],
        [1.0e-30, 2.0e-30],
        [3.0, -4.0],
    ];
    let flat: Vec<f32> = rows.iter().flatten().copied().collect();
    let ones = [1.0_f32, 1.0];
    let n = 2_u32;
    let batch = rows.len() as u32;

    let x = upload(&engine, &flat);
    let w = upload(&engine, &ones);
    let y = scratch(&engine, flat.len());
    launch(
        &engine,
        RMSNORM,
        one_thread(batch, 1),
        &[
            x.arg(),
            w.arg(),
            y.arg(),
            Arg::U32(n),
            Arg::U32(batch),
            Arg::U32(1),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
            Arg::F32(0.5),
            Arg::F32(eps),
        ],
    );
    let got = engine.read_all(&y).unwrap();
    let want: Vec<f32> = rows
        .iter()
        .flat_map(|row| num::rms_weighted(row, &ones, eps))
        .collect();
    assert_eq!(want[..4], [third, third, third, -third]);
    check("rmsnorm", &got, &want, 4);

    let heads = upload(&engine, &flat);
    launch(
        &engine,
        HEAD_RMS,
        one_thread(batch, 1),
        &[
            heads.arg(),
            Arg::U32(batch),
            Arg::U32(n),
            Arg::U32(1),
            Arg::U32(0),
            Arg::F32(eps),
        ],
    );
    let got = engine.read_all(&heads).unwrap();
    let mut want = flat.clone();
    num::rms_heads(&mut want, rows.len(), 2, eps);
    check("head rms", &got, &want, 4);

    let scalar = scratch(&engine, rows.len());
    launch(
        &engine,
        RMS_SCALAR,
        one_thread(batch, 1),
        &[
            x.arg(),
            scalar.arg(),
            Arg::U32(n),
            Arg::U32(batch),
            Arg::U32(0),
            Arg::U32(0),
            Arg::F32(0.5),
            Arg::F32(eps),
        ],
    );
    let got = engine.read_all(&scalar).unwrap();
    let want: Vec<f32> = rows
        .iter()
        .map(|row| num::narrow(num::rms(row, eps)))
        .collect();
    check("rms scalar", &got, &want, 0);

    let ln_rows: [[f32; 2]; 4] = [
        [tiny, -tiny],
        [tiny, tiny],
        [3.0 * tiny, -tiny],
        [sub, -sub],
    ];
    let ln_flat: Vec<f32> = ln_rows.iter().flatten().copied().collect();
    let zeros = [0.0_f32, 0.0];
    let got = ln_launch(&engine, &ln_flat, &ones, &zeros, eps);
    let want: Vec<f32> = ln_rows
        .iter()
        .flat_map(|row| num::layer_norm(row, &ones, &zeros, eps))
        .collect();
    assert_eq!(want[..2], [third, -third]);
    check("layernorm", &got, &want, 2);
    let bias = [0.125_f32, -0.25];
    let got = ln_launch(&engine, &ln_flat, &ones, &bias, eps);
    let want: Vec<f32> = ln_rows
        .iter()
        .flat_map(|row| num::layer_norm(row, &ones, &bias, eps))
        .collect();
    check("layernorm biased", &got, &want, 0);
}

/// Open admits each fixed buffer from the layout math before the host
/// copy: the admitted lengths are exactly what packing produces, a limit
/// one byte under the widest buffer refuses, and a checkpoint whose bf16
/// embedding alone is 128 GiB is refused from its shape, with nothing
/// packed or allocated.
#[test]
fn fixed_buffers_are_admitted_from_the_config_before_packing() {
    let (cfg, reference) = seeded(42, 1);
    for precision in [WeightPrecision::Bf16, WeightPrecision::Q8_0] {
        let lens = admit_fixed(&cfg, precision, u64::MAX).unwrap();
        let host = PackedWeights::pack(&reference, precision).unwrap();
        assert_eq!(lens.packed, host.packed.len());
        assert_eq!(lens.retained, host.retained.len() * 4);
        assert_eq!(lens.act, scratch_map(&cfg).unwrap().len as usize * 4);
        let widest = lens.packed.max(lens.retained).max(lens.act) as u64;
        assert_eq!(admit_fixed(&cfg, precision, widest).unwrap(), lens);
        let err = admit_fixed(&cfg, precision, widest - 1).unwrap_err();
        assert!(
            matches!(
                err,
                RecurloopError::Overflow {
                    what: "metal buffer length"
                }
            ),
            "{err:?}"
        );
    }
    let huge = RecurloopConfig::try_new(&RecurloopParams {
        vocab_size: 1 << 24,
        hidden_size: 4096,
        mlp_size: Some(4096),
        stage_depth: 1,
        num_heads: 32,
        num_kv_heads: 32,
        head_dim: Some(128),
        max_position_embeddings: 4,
        core_iterations: 1,
        passes: 1,
        norm_eps: None,
        hc_norm_eps: None,
        feedback_alpha: None,
        eos_token_id: Some(1),
        tie_word_embeddings: true,
    })
    .unwrap();
    let err = admit_fixed(&huge, WeightPrecision::Bf16, 1 << 36).unwrap_err();
    assert!(
        matches!(
            err,
            RecurloopError::Overflow {
                what: "metal buffer length"
            }
        ),
        "{err:?}"
    );
    // Retained tensors past u32::MAX elements are refused the same way.
    let banked = tiny_cfg_at(65_536, 65_536);
    let err = admit_fixed(&banked, WeightPrecision::Bf16, u64::MAX).unwrap_err();
    assert!(
        matches!(
            err,
            RecurloopError::Overflow {
                what: "retained span"
            }
        ),
        "{err:?}"
    );
}

/// 2^k as an `f32` (exact for every k from -149 to 127).
fn pow2(k: i32) -> f32 {
    num::narrow(2.0_f64.powi(k))
}

/// A bf16 row of `w` (each exact in bf16), two weights per word.
fn bf16_words(w: &[f32]) -> Vec<f32> {
    let halves: Vec<u32> = w.iter().map(|value| value.to_bits() >> 16).collect();
    halves
        .chunks(2)
        .map(|pair| f32::from_bits(pair[0] | (pair[1] << 16)))
        .collect()
}

/// A `Q8_0` row of `k` columns (a multiple of 64, so the blocks fill whole
/// words): every block has the f16 scale `scale`, column i the signed byte
/// `quants[i]` (0 past its end).
fn q8_words(k: usize, scale: u16, quants: &[i8]) -> Vec<f32> {
    let mut bytes = vec![0_u8; k / 32 * 34];
    for block in bytes.chunks_mut(34) {
        block[..2].copy_from_slice(&scale.to_le_bytes());
    }
    for (col, &q) in quants.iter().enumerate() {
        bytes[col / 32 * 34 + 2 + col % 32] = q.to_le_bytes()[0];
    }
    bytes
        .chunks(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect()
}

/// One packed weight row's dot product with each of `rows` (`k` columns
/// each) on the 32-lane bf16 or `Q8_0` kernel.
fn row_dots(
    engine: &RecurloopMetal,
    kernel: usize,
    packed: &[f32],
    rows: &[Vec<f32>],
    k: usize,
) -> Vec<f32> {
    let batch = rows.len() as u32;
    let x: Vec<f32> = rows.iter().flatten().copied().collect();
    let wm = upload(engine, packed);
    let xm = upload(engine, &x);
    let ym = scratch(engine, rows.len());
    launch(
        engine,
        kernel,
        gemv_dims(1, batch),
        &[
            wm.arg(),
            xm.arg(),
            ym.arg(),
            Arg::U32(1),
            Arg::U32(k as u32),
            Arg::U32(batch),
            Arg::U32(k as u32),
            Arg::U32(1),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
        ],
    );
    engine.read_all(&ym).unwrap()
}

/// The one-thread right product of the column `w` with each of `rows`.
fn right_dots(engine: &RecurloopMetal, w: &[f32], rows: &[Vec<f32>]) -> Vec<f32> {
    let k = w.len();
    let batch = rows.len() as u32;
    let x: Vec<f32> = rows.iter().flatten().copied().collect();
    let wm = upload(engine, w);
    let xm = upload(engine, &x);
    let ym = scratch(engine, rows.len());
    launch(
        engine,
        GEMV_RIGHT,
        one_thread(1, batch),
        &[
            wm.arg(),
            xm.arg(),
            ym.arg(),
            Arg::U32(k as u32),
            Arg::U32(1),
            Arg::U32(batch),
            Arg::U32(k as u32),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
        ],
    );
    engine.read_all(&ym).unwrap()
}

/// Unit weights against -3 * 2^103 and `f32::MAX` at columns 0 and 1
/// (lanes 0 and 1 of a 32-lane row): the sum 2^128 - 5 * 2^103 rounds to
/// 2^128 - 2^105. In the butterfly's last merge the even lanes take
/// `two_sum(-3 * 2^103, MAX)`, whose `s - a` rounds up past `f32::MAX` and
/// leaves a NaN carry, and the odd lanes take `two_sum(MAX, -3 * 2^103)`
/// cleanly, so half the simdgroup took the second look while the other
/// half had returned and the second look shuffled with lanes that had
/// left. Every lane now takes the same branch, and each kernel returns the
/// f64 reference's sum bit for bit in either column order.
#[test]
fn a_nan_carry_in_some_lanes_sends_every_lane_to_the_second_look() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let k = 64_usize;
    let small = -3.0 * pow2(103);
    let mut rows = vec![vec![0.0_f32; k]; 2];
    rows[0][0] = small;
    rows[0][1] = f32::MAX;
    rows[1][0] = f32::MAX;
    rows[1][1] = small;
    let ones = vec![1.0_f32; k];
    let want = f32::from_bits(0x7F7F_FFFE);
    assert_eq!(f64::from(want), 2.0_f64.powi(128) - 2.0_f64.powi(105));
    for row in &rows {
        assert_eq!(dot_f64(&ones, row).to_bits(), want.to_bits());
    }
    // Q8_0: scale 1 (f16 0x3C00) and byte 1 in every column.
    let q8 = q8_words(k, 0x3C00, &[1; 64]);
    for (tag, kernel, packed) in [("bf16", BF16_GEMV, bf16_words(&ones)), ("q8", Q8_GEMV, q8)] {
        let got = row_dots(&engine, kernel, &packed, &rows, k);
        eprintln!("recurloop metal {tag} lane-split carry {got:?}");
        assert_eq!(bits(&got), [want.to_bits(); 2], "{tag}: {got:?}");
    }
    let got = right_dots(&engine, &ones, &rows);
    eprintln!("recurloop metal right lane-split carry {got:?}");
    assert_eq!(bits(&got), [want.to_bits(); 2], "right: {got:?}");
}

/// Products past f32 whose largest terms cancel exactly and leave a term
/// far below them: 2^127 * 2^127 - 2^127 * 2^127 + 2^127 * 2^-126 = 2 on
/// the bf16 row and the right product, and 2^21 * 2^127 - 2^21 * 2^127 +
/// 2^21 * 2^-140 = 2^-119 (a subnormal activation) on all three kernels.
/// Scaling both factors of every term by the largest product's shift used
/// to flush the small term to 0. Each product is now split exactly into
/// its mantissas and exponent and summed band by band, so the band that
/// cancels leaves the small term the sum, as the f64 reference does.
#[test]
fn products_that_cancel_past_f32_leave_the_small_terms() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let k = 64_usize;
    let big = pow2(127);
    let mut wa = vec![0.0_f32; k];
    wa[..3].copy_from_slice(&[big, -big, big]);
    let mut xa = vec![0.0_f32; k];
    xa[..3].copy_from_slice(&[big, big, pow2(-126)]);
    let mut wb = vec![0.0_f32; k];
    wb[..3].copy_from_slice(&[pow2(21); 3]);
    let mut xb = vec![0.0_f32; k];
    xb[..3].copy_from_slice(&[big, -big, pow2(-140)]);
    assert!(xb[2].is_subnormal());
    let tiny = pow2(-119);
    assert_eq!(dot_f64(&wa, &xa), 2.0);
    assert_eq!(dot_f64(&wb, &xb), tiny);
    for (tag, w, x, want) in [("A", &wa, &xa, 2.0_f32), ("B", &wb, &xb, tiny)] {
        let rows = [x.clone()];
        let got = row_dots(&engine, BF16_GEMV, &bf16_words(w), &rows, k);
        eprintln!("recurloop metal bf16 cancelling {tag} {got:?}");
        assert_eq!(bits(&got), [want.to_bits()], "bf16 {tag}: {got:?}");
        let got = right_dots(&engine, w, &rows);
        eprintln!("recurloop metal right cancelling {tag} {got:?}");
        assert_eq!(bits(&got), [want.to_bits()], "right {tag}: {got:?}");
    }
    // Q8_0: scale 2^15 (f16 0x7800) times byte 64 is 2^21.
    let q8 = q8_words(k, 0x7800, &[64, 64, 64]);
    let got = row_dots(&engine, Q8_GEMV, &q8, &[xb.clone()], k);
    eprintln!("recurloop metal q8 cancelling B {got:?}");
    assert_eq!(bits(&got), [tiny.to_bits()], "q8 B: {got:?}");
}

/// One weighted (`has` 1) or unweighted (`has` 0) RMS norm launch over
/// rows of `weight.len()` values.
fn rms_launch(
    engine: &RecurloopMetal,
    rows: &[f32],
    weight: &[f32],
    has: u32,
    inv_n: f32,
    eps: f32,
) -> Vec<f32> {
    let n = weight.len();
    let batch = u32::try_from(rows.len() / n).unwrap();
    let x = upload(engine, rows);
    let w = upload(engine, weight);
    let y = scratch(engine, rows.len());
    launch(
        engine,
        RMSNORM,
        one_thread(batch, 1),
        &[
            x.arg(),
            w.arg(),
            y.arg(),
            Arg::U32(n as u32),
            Arg::U32(batch),
            Arg::U32(has),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(0),
            Arg::F32(inv_n),
            Arg::F32(eps),
        ],
    );
    engine.read_all(&y).unwrap()
}

/// Norms of rows whose largest value scales the rest out of f32, against
/// large weights, at eps = 2^-149. The RMS of [2^127, 2^-23, 0, 0] is
/// 2^126: with weight 2^127 on the second value its output is 2^-22, which
/// scaling the row by 2^-127 before the weight rounded to 0, and unweighted
/// (and per head) it is 2^-149, not 0. Rows of 2^-75 still give
/// 1/sqrt(3). `LayerNorm` of [2^126, -2^126, 2^-23, 0] with weight 2^127
/// on the third value gives 3 * 2^-23.5: centring the row at 2^-126 lost
/// the mean (2^-25), and its deviation, kept exact at 2^-4, would round
/// away again at the variance scale of 2^-122. The RMS outputs match the
/// f64 reference bit for bit, the layer norms within one unit in the last
/// place.
#[test]
fn norms_keep_small_values_of_huge_rows_against_large_weights() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let eps = f32::from_bits(1);
    let row = [pow2(127), pow2(-23), 0.0, 0.0];
    let weight = [1.0, pow2(127), 1.0, 1.0];
    let weighted = num::rms_weighted(&row, &weight, eps);
    assert_eq!(weighted, [2.0, pow2(-22), 0.0, 0.0]);
    let plain = num::normalize(&row, eps);
    assert_eq!(plain, [2.0, pow2(-149), 0.0, 0.0]);
    for (has, want) in [(1, &weighted), (0, &plain)] {
        let got = rms_launch(&engine, &row, &weight, has, 0.25, eps);
        eprintln!("recurloop metal rmsnorm huge row has {has}: {got:?} vs {want:?}");
        assert_eq!(bits(&got), bits(want), "has {has}: {got:?} vs {want:?}");
    }
    let heads = upload(&engine, &row);
    launch(
        &engine,
        HEAD_RMS,
        one_thread(1, 1),
        &[
            heads.arg(),
            Arg::U32(1),
            Arg::U32(4),
            Arg::U32(1),
            Arg::U32(0),
            Arg::F32(eps),
        ],
    );
    let got = engine.read_all(&heads).unwrap();
    eprintln!("recurloop metal head rms huge row: {got:?}");
    assert_eq!(bits(&got), bits(&plain), "head rms: {got:?}");

    let tiny = pow2(-75);
    let third = (1.0_f64 / 3.0_f64.sqrt()) as f32;
    let want = num::rms_weighted(&[tiny, tiny], &[1.0, 1.0], eps);
    assert_eq!(want, [third, third]);
    let got = rms_launch(&engine, &[tiny, tiny], &[1.0, 1.0], 1, 0.5, eps);
    eprintln!("recurloop metal rmsnorm tiny row: {got:?}");
    assert_eq!(bits(&got), bits(&want), "tiny: {got:?}");

    let ln_row = [pow2(126), -pow2(126), pow2(-23), 0.0];
    let ln_weight = [1.0, 1.0, pow2(127), 1.0];
    for bias in [[0.0_f32; 4], [0.125, -0.25, 0.0, 0.5]] {
        let want = num::layer_norm(&ln_row, &ln_weight, &bias, eps);
        let third_out = 3.0 * 2.0_f64.powf(-23.5);
        assert!(
            (f64::from(want[2]) / third_out - 1.0).abs() < 1.0e-6,
            "{want:?}"
        );
        let got = ln_launch(&engine, &ln_row, &ln_weight, &bias, eps);
        eprintln!("recurloop metal layernorm huge row bias {bias:?}: {got:?} vs {want:?}");
        for (i, (&g, &e)) in got.iter().zip(&want).enumerate() {
            assert!(ulp_gap(g, e) <= 1, "layernorm {i}: {g} vs {e}");
        }
    }
}

/// One query head over `time` keys of one KV head, at scale 1/sqrt(dim).
fn gqa_launch(
    engine: &RecurloopMetal,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dim: usize,
    time: usize,
) -> Vec<f32> {
    let qm = upload(engine, q);
    let km = upload(engine, k);
    let vm = upload(engine, v);
    let out = scratch(engine, dim);
    launch(
        engine,
        GQA,
        one_thread(1, 1),
        &[
            qm.arg(),
            km.arg(),
            vm.arg(),
            out.arg(),
            Arg::U32(1),
            Arg::U32(1),
            Arg::U32(dim as u32),
            Arg::U32(time as u32),
            Arg::U32(time as u32),
            Arg::U32(1),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(1),
            Arg::U32(1),
            Arg::U32(0),
            Arg::U32(0),
            Arg::F32(1.0 / (dim as f32).sqrt()),
        ],
    );
    engine.read_all(&out).unwrap()
}

/// Attention where two keys' dot products with the query round to one
/// float but differ below it. The query [1, 1, 1, 1] against [2^127,
/// 2^127, 0, 0] and [2^127, 2^127, 2^103, 0] gives 2^128 and 2^128 +
/// 2^103 (a wide head; the scores differ by 2^102), and against [2^99,
/// 2^99, 0, 0] and [2^99, 2^99, 2^75, 0] gives 2^100 and 2^100 + 2^75
/// (finite). The reference gives the second key all the weight in both,
/// where single-float scores tied the keys at one half each. Both orders
/// of the keys are run, and every output matches the f64 host form bit
/// for bit.
#[test]
fn attention_keeps_gaps_below_one_float_of_the_dot_product() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let dim = 4_usize;
    let q = [1.0_f32; 4];
    let v: Vec<f32> = (0..2 * dim)
        .map(|i| (i as f32 * 0.4).sin() * 2.0 + 0.25)
        .collect();
    for e in [127, 99] {
        let lose = [pow2(e), pow2(e), 0.0, 0.0];
        let win = [pow2(e), pow2(e), pow2(e - 24), 0.0];
        for (first, keys) in [(false, [lose, win]), (true, [win, lose])] {
            let k: Vec<f32> = keys.iter().flatten().copied().collect();
            let want = num::causal_gqa(&q, &k, &v, 1, 1, dim);
            let winner = if first { &v[..dim] } else { &v[dim..] };
            assert_eq!(bits(&want), bits(winner), "2^{e}: the reference splits");
            let got = gqa_launch(&engine, &q, &k, &v, dim, 2);
            eprintln!("recurloop metal gqa 2^{e} winner first {first}: {got:?} vs {want:?}");
            assert_eq!(bits(&got), bits(&want), "2^{e} winner first {first}");
        }
    }
}

/// A wide head whose small keys sit far above the best key's scale. The
/// query [1, 1, 1, 1] against keys whose dot products are 2^-20, -1 and
/// -2^128: the last leaves f32 and marks the head wide, the first is the
/// best (kept at 2^-138), and taking -1 at that scale overflowed to -Inf,
/// so the second key got weight 0. Each gap is now a wide sum at the
/// larger one's scale, -1 - 2^-20 stays finite, and the second key gets
/// exp(-1/2 - 2^-21) / (1 + exp(-1/2 - 2^-21)), about 0.37754056, within
/// one unit in the last place of the f64 host form (the softmax is taken
/// in f32) in either key order.
#[test]
fn wide_attention_keeps_the_gap_of_a_key_above_the_best_keys_scale() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let dim = 4_usize;
    let q = [1.0_f32; 4];
    let keys: [[f32; 4]; 3] = [
        [pow2(-20), 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [-pow2(127), -pow2(127), 0.0, 0.0],
    ];
    // Value row t is the unit vector of key t, so the output is the weights.
    let unit = |t: usize| -> [f32; 4] {
        let mut row = [0.0_f32; 4];
        row[t] = 1.0;
        row
    };
    for order in [[0_usize, 1, 2], [2, 1, 0]] {
        let k: Vec<f32> = order.iter().flat_map(|&t| keys[t]).collect();
        let v: Vec<f32> = order.iter().flat_map(|&t| unit(t)).collect();
        let want = num::causal_gqa(&q, &k, &v, 1, 1, dim);
        assert!(
            (f64::from(want[1]) - 0.377_540_56).abs() < 1.0e-7,
            "{want:?}"
        );
        assert_eq!(want[2], 0.0);
        let got = gqa_launch(&engine, &q, &k, &v, dim, 3);
        eprintln!(
            "recurloop metal wide gqa order {order:?}: {got:?} ({:08x?}) vs {want:?} ({:08x?})",
            bits(&got),
            bits(&want)
        );
        for (i, (&g, &e)) in got.iter().zip(&want).enumerate() {
            assert!(ulp_gap(g, e) <= 1, "order {order:?} weight {i}: {g} vs {e}");
        }
    }
}

/// Wide sums whose result is a subnormal on a tie. The bf16 weights
/// [2^127, 2^127, 2^-126, 2^-126] against [2^127, -2^127, 2^-24, 2^-49]
/// (zero past column 3 of 64) give 2^254 - 2^254 + 2^-150 + 2^-175: the
/// first pass overflows, the bands keep 2^-150 + 2^-175, above the tie
/// between 0 and 2^-149, and rounding the high part alone returned 0. The
/// low part now breaks a tie, so the sum is 2^-149 (bits 1), as in the f64
/// reference; 2^-150 - 2^-175 is 0, 2^-150 and 3 * 2^-150 alone tie to
/// even (0 and bits 2), 3 * 2^-150 - 2^-175 is bits 1 and the negated
/// first row is bits `0x8000_0001`. The bf16 row and the right product take
/// those rows; the `Q8_0` row (scale 2^-6, bytes 65, 65, 1, 1) takes the
/// same cases at 2^-150 +- 2^-155 beside 65/64 * `f32::MAX`.
#[test]
fn wide_sums_round_a_subnormal_tie_by_the_low_part() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let k = 64_usize;
    let want_bits = [1_u32, 0, 0, 2, 1, 0x8000_0001];
    let cases = |big: f32, tie: f32, low: f32| -> Vec<Vec<f32>> {
        [
            (tie, low),
            (tie, -low),
            (tie, 0.0),
            (3.0 * tie, 0.0),
            (3.0 * tie, -low),
            (-tie, -low),
        ]
        .iter()
        .map(|&(a, b)| {
            let mut row = vec![0.0_f32; k];
            row[..4].copy_from_slice(&[big, -big, a, b]);
            row
        })
        .collect()
    };
    let check = |tag: &str, w: &[f32], rows: &[Vec<f32>], got: &[f32]| {
        let want: Vec<u32> = rows.iter().map(|x| dot_f64(w, x).to_bits()).collect();
        assert_eq!(want, want_bits, "{tag}: the f64 reference");
        eprintln!("recurloop metal {tag} subnormal ties {:08x?}", bits(got));
        assert_eq!(bits(got), want_bits, "{tag}: {got:?}");
    };
    let big = pow2(127);
    let mut w = vec![0.0_f32; k];
    w[..4].copy_from_slice(&[big, big, pow2(-126), pow2(-126)]);
    let rows = cases(big, pow2(-24), pow2(-49));
    check(
        "bf16",
        &w,
        &rows,
        &row_dots(&engine, BF16_GEMV, &bf16_words(&w), &rows, k),
    );
    check("right", &w, &rows, &right_dots(&engine, &w, &rows));
    // Q8_0: scale 2^-6 (f16 0x2400); 65 and 1 are 65/64 and 2^-6.
    let mut wq = vec![0.0_f32; k];
    wq[..4].copy_from_slice(&[65.0 * pow2(-6), 65.0 * pow2(-6), pow2(-6), pow2(-6)]);
    let rows = cases(f32::MAX, pow2(-144), pow2(-149));
    let q8 = q8_words(k, 0x2400, &[65, 65, 1, 1]);
    check("q8", &wq, &rows, &row_dots(&engine, Q8_GEMV, &q8, &rows, k));
}

/// `LayerNorm` of rows whose small values the row's one scale cannot hold,
/// at eps = 2^-149 with weight 2^127 on the small value. [2^127, -2^127,
/// 2^-145, 0] is scaled by 2^-5 to centre without overflow, which rounded
/// 2^-145 to 0; its mean is 2^-147 and the third output 3 * 2^-146.5,
/// bits `0x11`. [2^122, -2^122, 2^-149, 0] keeps its scale, but its mean
/// (2^-151) rounds away there, so the third value centred to 2^-149, not
/// 3 * 2^-151 (bits `0x2d` for `0x22`), and the fourth, also weighted
/// 2^127, to 0 for bits `0x8000_000b`. Both rows now take the wide path
/// and match the f64 reference bit for bit.
#[test]
fn layernorm_keeps_values_the_row_scale_rounds() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let eps = f32::from_bits(1);
    let bias = [0.0_f32; 4];
    let cases = [
        (
            [pow2(127), -pow2(127), pow2(-145), 0.0],
            [1.0, 1.0, pow2(127), 1.0],
            [0x3FB5_04F3_u32, 0xBFB5_04F3, 0x11, 0x8000_0000],
        ),
        (
            [pow2(122), -pow2(122), pow2(-149), 0.0],
            [1.0, 1.0, pow2(127), pow2(127)],
            [0x3FB5_04F3, 0xBFB5_04F3, 0x22, 0x8000_000B],
        ),
    ];
    for (row, weight, want_bits) in cases {
        let want = num::layer_norm(&row, &weight, &bias, eps);
        assert_eq!(bits(&want), want_bits, "the f64 reference of {row:?}");
        let got = ln_launch(&engine, &row, &weight, &bias, eps);
        eprintln!(
            "recurloop metal layernorm small in {row:?}: {:08x?}",
            bits(&got)
        );
        assert_eq!(bits(&got), want_bits, "{row:?}: {got:?}");
    }
    // 8-lane cancellation where plain q2 rounds 3s/4 to s, making all 6 small
    // deviations round to 0.0f unless the guard catches huge/subnormal rows:
    // [2^121, -2^121, s, s, s, s, s, s] with s = eps = 2^-149, w[2..8] = 2^127.
    let s = pow2(-149);
    let row8 = [pow2(121), -pow2(121), s, s, s, s, s, s];
    let w8 = [
        1.0,
        1.0,
        pow2(127),
        pow2(127),
        pow2(127),
        pow2(127),
        pow2(127),
        pow2(127),
    ];
    let b8 = [0.0_f32; 8];
    let want8 = num::layer_norm(&row8, &w8, &b8, eps);
    let got8 = ln_launch(&engine, &row8, &w8, &b8, eps);
    assert_eq!(bits(&got8), bits(&want8), "row8: {got8:?} vs {want8:?}");
    assert_eq!(bits(&got8)[2..8], [0x0000_0020_u32; 6]);
}

fn loopcd_launch(
    engine: &RecurloopMetal,
    m: &[f32],
    r: &[f32],
    n: usize,
    omega: f32,
    eps: f32,
    alias_y_to_m: bool,
) -> (Vec<f32>, Vec<f32>) {
    let len = m.len();
    let batch = (len / n) as u32;
    let slots = if alias_y_to_m { 3 } else { 4 };
    let mut host = vec![0.0_f32; len * slots];
    host[..len].copy_from_slice(m);
    host[len..2 * len].copy_from_slice(r);
    let buf = upload(engine, &host);
    let moff = 0_u32;
    let roff = len as u32;
    let eoff = (2 * len) as u32;
    let yoff = if alias_y_to_m { moff } else { (3 * len) as u32 };
    launch(
        engine,
        LOOPCD,
        one_thread(batch, 1),
        &[
            buf.arg(),
            Arg::U32(n as u32),
            Arg::U32(batch),
            Arg::U32(moff),
            Arg::U32(roff),
            Arg::U32(eoff),
            Arg::U32(yoff),
            Arg::F32(omega),
            Arg::F32(eps),
        ],
    );
    let out = engine.read_all(&buf).unwrap();
    let e_out = out[2 * len..3 * len].to_vec();
    let y_out = if alias_y_to_m {
        out[..len].to_vec()
    } else {
        out[3 * len..4 * len].to_vec()
    };
    (e_out, y_out)
}

#[test]
fn loopcd_kernel_matches_f64_reference_on_extreme_rows() {
    if require_device().is_none() {
        return;
    }
    let (_cfg, reference) = seeded(42, 1);
    let engine = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let s = pow2(-149);

    // 1. Batched non-power-of-two finite rows (disjoint & in-place y_out == m).
    let n = 7_usize;
    let m_rows: Vec<f32> = (0..3 * n)
        .map(|i| ((i as f32) * 0.73).sin() * 2.5 - 0.125)
        .collect();
    let r_rows: Vec<f32> = (0..3 * n)
        .map(|i| ((i as f32) * 1.19).cos() * 1.75 + 0.25)
        .collect();
    for alias in [false, true] {
        for omega in [0.15_f32, 0.5, 1.0] {
            let (ge, gy) = loopcd_launch(&engine, &m_rows, &r_rows, n, omega, 1.0e-6, alias);
            for row in 0..3 {
                let sl = row * n..(row + 1) * n;
                let (we, wy) =
                    num::loopcd_stream(&m_rows[sl.clone()], &r_rows[sl.clone()], omega, 1.0e-6);
                assert_eq!(
                    bits(&ge[sl.clone()]),
                    bits(&we),
                    "alias={alias} omega={omega} row={row} e"
                );
                assert_eq!(
                    bits(&gy[sl.clone()]),
                    bits(&wy),
                    "alias={alias} omega={omega} row={row} y"
                );
            }
        }
    }

    // 2. Huge overflowing extrapolation still yields exact finite RMS-matched output.
    for alias in [false, true] {
        let m = [f32::MAX, -f32::MAX];
        let r = [-f32::MAX, f32::MAX];
        let (we, wy) = num::loopcd_stream(&m, &r, 0.5, 1.0e-6);
        let (ge, gy) = loopcd_launch(&engine, &m, &r, 2, 0.5, 1.0e-6, alias);
        assert_eq!(bits(&ge), bits(&we), "huge extrap alias={alias}");
        assert_eq!(
            bits(&gy),
            bits(&wy),
            "huge out alias={alias}: {gy:?} vs {wy:?}"
        );
    }

    // 3. Mixed-scale cancellation: [2^126, 2^-149] vs [3*2^126, 0] at omega=0.5, eps=2^-149.
    let m_mix = [pow2(126), s];
    let r_mix = [3.0 * pow2(126), 0.0];
    let (we, wy) = num::loopcd_stream(&m_mix, &r_mix, 0.5, s);
    let (ge, gy) = loopcd_launch(&engine, &m_mix, &r_mix, 2, 0.5, s, true);
    assert_eq!(bits(&ge), bits(&we), "mixed extrap: {ge:?} vs {we:?}");
    assert_eq!(bits(&gy), bits(&wy), "mixed cancel out: {gy:?} vs {wy:?}");

    // 4. Tiny omega against huge r preserves small m (bit-exact with f64).
    let m_tiny_om = [pow2(-25), 1.0];
    let r_tiny_om = [pow2(127), 0.0];
    let (we, wy) = num::loopcd_stream(&m_tiny_om, &r_tiny_om, s, 1.0e-6);
    let (ge, gy) = loopcd_launch(&engine, &m_tiny_om, &r_tiny_om, 2, s, 1.0e-6, false);
    assert_eq!(bits(&ge), bits(&we), "tiny omega e");
    assert_eq!(bits(&gy), bits(&wy), "tiny omega y");

    // 5. Subnormals and e == 0 rows (bit-exact with f64).
    for eps in [1.0e-6_f32, s] {
        let m_sub = [s, -s, f32::from_bits(2), 0.0];
        let r_sub = [0.0; 4];
        let (we, wy) = num::loopcd_stream(&m_sub, &r_sub, 0.5, eps);
        let (ge, gy) = loopcd_launch(&engine, &m_sub, &r_sub, 4, 0.5, eps, false);
        assert_eq!(bits(&ge), bits(&we), "subnormal extrap eps={eps:e}");
        assert_eq!(bits(&gy), bits(&wy), "subnormal y eps={eps:e}");
    }
    let (ge0, gy0) = loopcd_launch(&engine, &[1.0, -2.0], &[3.0, -6.0], 2, 0.5, 1.0e-6, true);
    assert_eq!(ge0, [0.0, 0.0]);
    assert_eq!(gy0, [0.0, 0.0]);

    // 6. Codex numerical edge regressions (Findings 1a, 1b, 1c, 2, and 5):
    // 1a: [f32::MAX, 0], r=[2^114, 0], omega=0.75 -> finite f32::MAX (never +Inf).
    for alias in [false, true] {
        let m = [f32::MAX, 0.0];
        let r = [pow2(114), 0.0];
        let (we, wy) = num::loopcd_stream(&m, &r, 0.75, 1.0e-6);
        let (ge, gy) = loopcd_launch(&engine, &m, &r, 2, 0.75, 1.0e-6, alias);
        assert_eq!(bits(&ge), bits(&we), "1a extrap alias={alias}");
        assert_eq!(
            bits(&gy),
            bits(&wy),
            "1a out alias={alias}: {gy:?} vs {wy:?}"
        );
    }
    // 1b: [1, 0], r=[2^60, 0], omega=2^-60, eps=2^-149 -> exact 0.0 matching f64 53-bit rounding.
    let (we_1b, wy_1b) = num::loopcd_stream(&[1.0, 0.0], &[pow2(60), 0.0], pow2(-60), s);
    let (ge_1b, gy_1b) = loopcd_launch(
        &engine,
        &[1.0, 0.0],
        &[pow2(60), 0.0],
        2,
        pow2(-60),
        s,
        true,
    );
    assert_eq!(bits(&ge_1b), bits(&we_1b), "1b extrap");
    assert_eq!(bits(&gy_1b), bits(&wy_1b), "1b out: {gy_1b:?} vs {wy_1b:?}");
    // 1c: signed zero preserved (-0.0 vs +0.0).
    for (m_z, r_z, om_z) in [
        ([-0.0_f32, 1.0], [0.0_f32, 1.0], 0.5_f32),
        ([-0.0_f32, 1.0], [-0.0_f32, 1.0], 0.5_f32),
        ([-0.0_f32, 1.0], [1.0_f32, 1.0], 0.0_f32),
    ] {
        let (we_z, wy_z) = num::loopcd_stream(&m_z, &r_z, om_z, 1.0e-6);
        let (ge_z, gy_z) = loopcd_launch(&engine, &m_z, &r_z, 2, om_z, 1.0e-6, false);
        assert_eq!(bits(&ge_z), bits(&we_z), "1c extrap {m_z:?}/{r_z:?}");
        assert_eq!(bits(&gy_z), bits(&wy_z), "1c out {m_z:?}/{r_z:?}");
    }
    // 2: one infinite r element must not overflow a huge finite sibling's subtraction.
    for (m_nf, r_nf, om_nf) in [
        ([pow2(127), 1.0], [-f32::MAX, f32::INFINITY], 0.125_f32),
        ([f32::MAX, 1.0], [-f32::MAX, f32::INFINITY], 0.5_f32),
    ] {
        let (we_nf, wy_nf) = num::loopcd_stream(&m_nf, &r_nf, om_nf, 1.0e-6);
        let (ge_nf, gy_nf) = loopcd_launch(&engine, &m_nf, &r_nf, 2, om_nf, 1.0e-6, false);
        assert_eq!(bits(&ge_nf), bits(&we_nf), "2 extrap {m_nf:?}");
        assert_eq!(gy_nf[0].to_bits(), wy_nf[0].to_bits(), "2 out[0] {m_nf:?}");
        assert!(gy_nf[1].is_nan() && wy_nf[1].is_nan(), "2 out[1] {m_nf:?}");
    }
    // 5: documented f64 residual on m=[1,1,1], r=[4,4,4], omega=f32(1/3).
    let third = 1.0_f32 / 3.0_f32;
    let (we_5, wy_5) = num::loopcd_stream(&[1.0; 3], &[4.0; 3], third, 1.0e-6);
    let (ge_5, gy_5) = loopcd_launch(&engine, &[1.0; 3], &[4.0; 3], 3, third, 1.0e-6, true);
    assert_eq!(bits(&ge_5), bits(&we_5), "5 extrap");
    assert_eq!(bits(&gy_5), bits(&wy_5), "5 out");
    // Round 2 near-cancellation midpoint tie: m=[1 + 3*2^-13, 0], r=[2^30, 0], omega=m[0]*2^-30.
    // A 48-bit pair double-rounds to 0x30801800; exact binary64 produces 0x30801802.
    let m_tie = 1.0_f32 + 3.0_f32 * pow2(-13);
    let om_tie = m_tie * pow2(-30);
    let (we_tie, wy_tie) = num::loopcd_stream(&[m_tie, 0.0], &[pow2(30), 0.0], om_tie, 1.0e-6);
    let (ge_tie, gy_tie) = loopcd_launch(
        &engine,
        &[m_tie, 0.0],
        &[pow2(30), 0.0],
        2,
        om_tie,
        1.0e-6,
        true,
    );
    assert_eq!(we_tie[0].to_bits(), 0x3080_1802);
    assert_eq!(bits(&ge_tie), bits(&we_tie), "near-cancel midpoint tie e");
    assert_eq!(bits(&gy_tie), bits(&wy_tie), "near-cancel midpoint tie y");

    // 7. Non-finite propagation without masking.
    let (_, gy_nan) = loopcd_launch(
        &engine,
        &[f32::NAN, 1.0],
        &[0.0, 0.0],
        2,
        0.5,
        1.0e-6,
        false,
    );
    assert!(gy_nan.iter().all(|v| v.is_nan()), "{gy_nan:?}");
    let (ge_inf, gy_inf) = loopcd_launch(
        &engine,
        &[1.0, pow2(127)],
        &[f32::INFINITY, 0.0],
        2,
        0.5,
        1.0e-6,
        false,
    );
    assert_eq!(ge_inf[0], f32::NEG_INFINITY);
    assert!(gy_inf[0].is_nan());
    assert_eq!(gy_inf[1], 0.0);

    // 7. Direct KV_COPY_SLOT smoke test: dst == src guard + multi-lane multi-row copy.
    let kv_buf = upload(&engine, &[1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
    launch(
        &engine,
        KV_COPY_SLOT,
        cover(2, 1),
        &[
            kv_buf.arg(),
            Arg::U32(0),
            Arg::U32(1),
            Arg::U32(0),
            Arg::U32(0),
            Arg::U32(2),
            Arg::U32(2),
            Arg::U32(2),
            Arg::U32(2),
            Arg::U32(1),
        ],
    );
    assert_eq!(
        engine.read_all(&kv_buf).unwrap(),
        [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn loopcd_and_prompt_split_match_dequantized_reference_on_metal() {
    if require_device().is_none() {
        return;
    }
    let prompt = [3_u32, 4, 5];
    let generated = [6_u32, 7];

    // Gates 1A(a), 1A(b), 1B(a) on Metal 4:
    // T = 3, omega = 0.0 is bit-identical to default; T = 1 with omega = 0.5 + PromptSplit
    // is bit-identical to T = 1 plain.
    for (iters, omega, sched) in [
        (3_usize, 0.0_f32, DecodeSchedule::Uniform),
        (1, 0.5, DecodeSchedule::PromptSplit),
    ] {
        let (plain_cfg, plain_ref) = mha(2, iters);
        let alt_cfg = plain_cfg
            .clone()
            .with_loopcd(omega, None)
            .unwrap()
            .with_schedule(sched)
            .unwrap();
        let alt_ref = RecurloopReference::synthetic(&alt_cfg, 11).unwrap();
        let eng_plain = engine(&plain_ref, WeightPrecision::Bf16, BUDGET);
        let eng_alt = engine(&alt_ref, WeightPrecision::Bf16, BUDGET);
        let mut c_plain = eng_plain
            .try_cache(DecodeMode::FullPrefixParallelKv, 16)
            .unwrap();
        let mut c_alt = eng_alt
            .try_cache(DecodeMode::FullPrefixParallelKv, 16)
            .unwrap();
        assert_eq!(
            eng_plain.prefill(&mut c_plain, &prompt).unwrap(),
            eng_alt.prefill(&mut c_alt, &prompt).unwrap()
        );
        assert_eq!(
            eng_plain.decode_one_probed(&mut c_plain, 6).unwrap(),
            eng_alt.decode_one_probed(&mut c_alt, 6).unwrap()
        );
    }

    // Active LoopCD (Uniform) + Active LoopCD + PromptSplit across Bf16 & Q8_0 and both modes.
    let (base_cfg, _) = mha(2, 3);
    for sched in [DecodeSchedule::Uniform, DecodeSchedule::PromptSplit] {
        let cfg = base_cfg
            .clone()
            .with_loopcd(0.15, None)
            .unwrap()
            .with_schedule(sched)
            .unwrap();
        let reference = RecurloopReference::synthetic(&cfg, 19).unwrap();
        for precision in [WeightPrecision::Bf16, WeightPrecision::Q8_0] {
            let oracle = dequant(&reference, precision);
            let (_, _, deq_cos, deq_abs) = parity_limits(precision);
            let eng = engine(&reference, precision, BUDGET);
            for mode in [DecodeMode::Cached, DecodeMode::FullPrefixParallelKv] {
                let mut g_cache = eng.try_cache(mode, 16).unwrap();
                let mut c_cache = KvArena::try_new(&cfg, mode, 16).unwrap();
                let g_pre = eng.prefill(&mut g_cache, &prompt).unwrap();
                let c_pre = oracle.prefill(&mut c_cache, &prompt).unwrap();
                for (i, (gs, cs)) in g_pre.iter().zip(&c_pre).enumerate() {
                    report(
                        &format!("{sched:?}-{}-{}-pre-{i}", kind(precision), mode_tag(mode)),
                        &gs.logits,
                        &cs.logits,
                        deq_cos,
                        deq_abs,
                    );
                }
                if sched == DecodeSchedule::PromptSplit {
                    let s0 = slot_index(&cfg, KvSection::Core(0), 0).unwrap();
                    let s1 = slot_index(&cfg, KvSection::Core(1), 0).unwrap();
                    let s2 = slot_index(&cfg, KvSection::Core(2), 0).unwrap();
                    for lane in 0..g_cache.lanes() {
                        for pos in 0..prompt.len() {
                            assert_eq!(
                                eng.read_k(&g_cache, lane, s1, pos).unwrap(),
                                eng.read_k(&g_cache, lane, s0, pos).unwrap()
                            );
                            assert_eq!(
                                eng.read_k(&g_cache, lane, s2, pos).unwrap(),
                                eng.read_k(&g_cache, lane, s0, pos).unwrap()
                            );
                        }
                    }
                }
                // Unprobed decode step stays a single command buffer even with LoopCD active.
                let (before_commits, _) = eng.command_stats();
                let g0 = eng.decode_one(&mut g_cache, generated[0]).unwrap();
                let (after_commits, _) = eng.command_stats();
                assert_eq!(after_commits - before_commits, 1);
                let c0 = oracle.decode_one(&mut c_cache, generated[0]).unwrap();
                report(
                    &format!("{sched:?}-{}-{}-dec0", kind(precision), mode_tag(mode)),
                    &g0.logits,
                    &c0.logits,
                    deq_cos,
                    deq_abs,
                );
                // Probed decode step verifies loopcd.{s0,extrap,out} <= 1e-6.
                let (g1, gp1) = eng.decode_one_probed(&mut g_cache, generated[1]).unwrap();
                let (c1, cp1) = oracle
                    .decode_one_probed(&mut c_cache, generated[1])
                    .unwrap();
                assert_eq!(gp1.loopcd_s0.len(), 2 * cfg.hidden_size);
                report("loopcd.s0", &gp1.loopcd_s0, &cp1.loopcd_s0, deq_cos, 1.0e-6);
                report(
                    "loopcd.extrap",
                    &gp1.loopcd_extrap,
                    &cp1.loopcd_extrap,
                    deq_cos,
                    1.0e-6,
                );
                report(
                    "loopcd.out",
                    &gp1.loopcd_out,
                    &cp1.loopcd_out,
                    deq_cos,
                    1.0e-6,
                );
                report(
                    &format!("{sched:?}-{}-{}-dec1", kind(precision), mode_tag(mode)),
                    &g1.logits,
                    &c1.logits,
                    deq_cos,
                    deq_abs,
                );
                // Multi-turn MLX re-fork in FullPrefixParallelKv + PromptSplit.
                if sched == DecodeSchedule::PromptSplit && mode == DecodeMode::FullPrefixParallelKv
                {
                    eng.prefill(&mut g_cache, &[8, 9]).unwrap();
                    oracle.prefill(&mut c_cache, &[8, 9]).unwrap();
                    let s0 = slot_index(&cfg, KvSection::Core(0), 0).unwrap();
                    let s1 = slot_index(&cfg, KvSection::Core(1), 0).unwrap();
                    for pos in 0..g_cache.cursor() {
                        assert_eq!(
                            eng.read_k(&g_cache, 0, s1, pos).unwrap(),
                            eng.read_k(&g_cache, 0, s0, pos).unwrap()
                        );
                    }
                    let (gm, gpm) = eng.decode_one_probed(&mut g_cache, 10).unwrap();
                    let (cm, cpm) = oracle.decode_one_probed(&mut c_cache, 10).unwrap();
                    report(
                        "multiturn-loopcd.out",
                        &gpm.loopcd_out,
                        &cpm.loopcd_out,
                        deq_cos,
                        1.0e-6,
                    );
                    report("multiturn-logits", &gm.logits, &cm.logits, deq_cos, deq_abs);
                }
            }
        }
    }
}

#[test]
fn failed_prompt_split_prefill_taints_metal_cache_until_reset() {
    if require_device().is_none() {
        return;
    }
    let (base_cfg, _) = mha(2, 3);
    let cfg = base_cfg.with_schedule(DecodeSchedule::PromptSplit).unwrap();
    let reference = RecurloopReference::synthetic(&cfg, 29).unwrap();
    let mut eng = engine(&reference, WeightPrecision::Bf16, BUDGET);
    let saved_grid = eng.grid;

    for mode in [DecodeMode::FullPrefixParallelKv, DecodeMode::Cached] {
        let mut cache = eng.try_cache(mode, 16).unwrap();
        // Empty prefill on a fresh cache succeeds and leaves it untainted.
        assert_eq!(eng.prefill(&mut cache, &[]).unwrap(), []);
        assert!(!cache.needs_reset());
        assert_eq!(cache.cursor(), 0);

        // 1. Early grid refusal during Prompt-Split prefill taints the cache.
        eng.grid = [1, 1, 1];
        let err = eng.prefill(&mut cache, &[3, 4]).unwrap_err();
        assert!(matches!(err, RecurloopError::Overflow { .. }), "{err:?}");
        assert!(cache.needs_reset(), "{mode:?}: cache must be tainted");
        eng.grid = saved_grid;
        assert!(marked(&eng.decode_one(&mut cache, 5).unwrap_err()));
        assert!(marked(&eng.prefill(&mut cache, &[5]).unwrap_err()));
        assert!(marked(&eng.read_k(&cache, 0, 0, 0).unwrap_err()));
        assert!(marked(&eng.fork(&cache).unwrap_err()));
        eng.reset(&mut cache).unwrap();
        assert!(!cache.needs_reset());

        // 2. Post-write copy failure: every prompt token runs on GPU and writes
        // Core(0) KV (advancing cursor to 2 in FullPrefixParallelKv), then
        // copy_prompt_core_slots fails before Core(1..T) is populated.
        assert_eq!(eng.pipes.len(), KV_COPY_SLOT + 1);
        let copy_pipe = eng.pipes.pop().unwrap();
        let err = eng.prefill(&mut cache, &[3, 4]).unwrap_err();
        eng.pipes.push(copy_pipe);
        assert!(matches!(err, RecurloopError::Device { .. }), "{err:?}");
        if mode == DecodeMode::FullPrefixParallelKv {
            assert_eq!(cache.cursor(), 2);
        } else {
            assert_eq!(cache.cursor(), 0);
        }
        assert!(
            cache.needs_reset(),
            "{mode:?}: post-write copy failure must stay tainted"
        );
        assert!(marked(&eng.decode_one(&mut cache, 5).unwrap_err()));
        assert!(marked(&eng.prefill(&mut cache, &[5]).unwrap_err()));
        assert!(marked(&eng.read_k(&cache, 0, 0, 0).unwrap_err()));
        assert!(marked(&eng.fork(&cache).unwrap_err()));

        // Reset clears the taint and restores full usability.
        eng.reset(&mut cache).unwrap();
        assert!(!cache.needs_reset());
        eng.prefill(&mut cache, &[3, 4]).unwrap();
        eng.decode_one(&mut cache, 5).unwrap();
        assert_eq!(cache.cursor(), 3);
    }
}
