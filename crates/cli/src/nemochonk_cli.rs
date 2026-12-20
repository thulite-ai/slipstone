//! CLI entry points for `slipstone run`, `slipstone serve`, and `slipstone bench`
//! on **`NemoChonk-Nano-95B-A7B`** (`Mistral 5 Preview` / `mistral_large5`)
//! safetensors checkpoint directories (`params.json` + `tekken.json` +
//! `consolidated.safetensors.index.json` + shards) on NVIDIA CUDA PTX and
//! Apple Silicon Metal 4 MSL.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::too_many_lines,
    reason = "CLI flag parsing and benchmark formatting over bounded slices"
)]

use std::io::{self, Read as _, Write as _};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use slipstone_engine::gdn::bonsai_sample::SampleParams;
use slipstone_engine::inkling2::serve::{
    self as wire, Control, ServeConfig, ServeQueue, ShutdownWatcher, serve_shared_with_embedder,
};
use slipstone_engine::nemochonk::serve::{
    DEFAULT_NEMOCHONK_DRAFT_LEN, DEFAULT_NEMOCHONK_PREFIX_RAM_MIB, DEFAULT_NEMOCHONK_PREFIX_SLOTS,
    MAX_NEMOCHONK_DRAFT_LEN, NemoChonkBackend, NemoChonkServeModel, NemoChonkServeOpts,
    step_speculative_greedy_lossless,
};
use slipstone_engine::nemochonk::tekken::{ReasoningEffort, TekkenTokenizer, tok_id};
use slipstone_engine::sampling::{History, SamplingOptions};
use slipstone_engine::scan::ScanPolicy;
use slipstone_engine::x402::X402CliBuilder;

use crate::embed_cli::EmbedCoHostBuilder;

/// Default context window for `slipstone run` / `bench` on `NemoChonk-Nano-95B-A7B`.
const DEFAULT_RUN_CTX: usize = 4096;

/// Default context window for `slipstone serve` on `NemoChonk-Nano-95B-A7B`.
const DEFAULT_SERVE_CTX: usize = 16_384;

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best_i = 0_usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    u32::try_from(best_i).unwrap_or(0)
}

#[cfg(target_os = "linux")]
fn open_backend(
    model_dir: &Path,
    ctx_size: usize,
    use_mxfp8: bool,
    expert_vram_mib: usize,
    load_mtp: bool,
    cuda_driver: Option<&Path>,
) -> Result<
    (
        slipstone_engine::nemochonk::serve::NemoChonkCudaBackend,
        u64,
        String,
    ),
    String,
> {
    use slipstone_engine::ffi::cuda::Cuda;
    use slipstone_engine::nemochonk::cuda::{NemoChonkCudaEngine, NemoChonkCudaOpts};
    use slipstone_engine::nemochonk::serve::NemoChonkCudaBackend;

    let dpath = cuda_driver.map_or_else(slipstone_engine::loader::driver_path, Path::to_path_buf);
    let cuda = Cuda::load_hardened(&dpath)
        .map_err(|e| format!("hardened CUDA driver open ({}): {e}", dpath.display()))?;
    let dev = cuda.device(0).map_err(|e| format!("CUDA device 0: {e}"))?;
    let dev_name = dev.name().unwrap_or_else(|_| "CUDA GPU".to_owned());
    let total_mem = dev.total_memory().unwrap_or(0) as u64;
    let ctx = dev.context().map_err(|e| format!("CUDA context: {e}"))?;
    let tokenizer = TekkenTokenizer::from_file(&model_dir.join("tekken.json"))
        .map_err(|e| format!("load Tekken v15 tokenizer: {e}"))?;
    let engine = NemoChonkCudaEngine::load_dir(
        ctx,
        model_dir,
        NemoChonkCudaOpts {
            max_ctx: ctx_size,
            use_mxfp8_spine: use_mxfp8,
            expert_vram_mib,
            load_mtp,
        },
    )
    .map_err(|e| format!("load NemoChonk CUDA engine: {e}"))?;
    let used_bytes = engine.vram_used_bytes();
    Ok((
        NemoChonkCudaBackend {
            engine,
            tokenizer,
            used_bytes,
        },
        total_mem,
        format!("CUDA ({dev_name})"),
    ))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn open_backend(
    model_dir: &Path,
    ctx_size: usize,
    use_mxfp8: bool,
    expert_vram_mib: usize,
    load_mtp: bool,
    _cuda_driver: Option<&Path>,
) -> Result<
    (
        slipstone_engine::nemochonk::serve::NemoChonkMetalBackend,
        u64,
        String,
    ),
    String,
> {
    use slipstone_engine::ffi::metal::Device;
    use slipstone_engine::nemochonk::metal::{NemoChonkMetalEngine, NemoChonkMetalOpts};
    use slipstone_engine::nemochonk::serve::NemoChonkMetalBackend;

    let dev = Device::open().map_err(|e| format!("Metal device open: {e}"))?;
    let dev_name = dev.name().unwrap_or_else(|_| "Apple Silicon".to_owned());
    let total_mem = dev.words().map_or(0, |w| w.working_set);
    let tokenizer = TekkenTokenizer::from_file(&model_dir.join("tekken.json"))
        .map_err(|e| format!("load Tekken v15 tokenizer: {e}"))?;
    let engine = NemoChonkMetalEngine::load_dir(
        dev,
        model_dir,
        NemoChonkMetalOpts {
            max_ctx: ctx_size,
            use_mxfp8_spine: use_mxfp8,
            expert_vram_mib,
            load_mtp,
        },
    )
    .map_err(|e| format!("load NemoChonk Metal engine: {e}"))?;
    Ok((
        NemoChonkMetalBackend { engine, tokenizer },
        total_mem,
        format!("Metal 4 ({dev_name})"),
    ))
}

#[cfg(not(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))))]
pub(crate) fn dispatch(
    command: &str,
    _args: &[String],
    _out_json: Option<&str>,
    _scan_policy: ScanPolicy,
) -> ExitCode {
    eprintln!(
        "slipstone {command}: NemoChonk-Nano-95B-A7B requires Linux CUDA or Apple Silicon Metal 4"
    );
    ExitCode::from(2)
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
pub(crate) fn dispatch(
    command: &str,
    args: &[String],
    out_json: Option<&str>,
    _scan_policy: ScanPolicy,
) -> ExitCode {
    match command {
        "run" => run_cmd(args),
        "serve" => serve_cmd(args),
        "bench" => bench_cmd(args, out_json),
        _ => {
            eprintln!(
                "slipstone {command}: unsupported for NemoChonk-Nano-95B-A7B (use run, serve, bench, or scan)"
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn run_cmd(args: &[String]) -> ExitCode {
    let mut model_dir: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut system: Option<String> = None;
    let mut cuda_driver: Option<PathBuf> = None;
    let mut max_tokens: usize = 512;
    let mut ctx_size: usize = DEFAULT_RUN_CTX;
    let mut effort = ReasoningEffort::None;
    let mut use_mxfp8 = true;
    let mut expert_vram_mib: usize = 0;
    let mut load_mtp = false;
    let mut draft_len: Option<usize> = None;
    let mut sample = false;
    let mut seed: u64 = 1;

    let mut i = 0;
    while let Some(a_str) = args.get(i) {
        let a = a_str.as_str();
        let next = |i: &mut usize, flag: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        let res: Result<(), String> = match a {
            "--checkpoint" | "--model" => {
                next(&mut i, a).map(|v| model_dir = Some(PathBuf::from(v)))
            }
            "--prompt" => next(&mut i, a).map(|v| prompt = Some(v)),
            "--system" => next(&mut i, a).map(|v| system = Some(v)),
            "--cuda-driver" => next(&mut i, a).map(|v| cuda_driver = Some(PathBuf::from(v))),
            "--max-tokens" => next(&mut i, a).and_then(|v| {
                v.parse()
                    .map(|n| max_tokens = n)
                    .map_err(|_| format!("invalid --max-tokens {v:?}"))
            }),
            "--ctx-size" => next(&mut i, a).and_then(|v| {
                v.parse()
                    .map(|n| ctx_size = n)
                    .map_err(|_| format!("invalid --ctx-size {v:?}"))
            }),
            "--expert-vram-mib" => next(&mut i, a).and_then(|v| {
                v.parse()
                    .map(|n| expert_vram_mib = n)
                    .map_err(|_| format!("invalid --expert-vram-mib {v:?}"))
            }),
            "--no-mxfp8" => {
                use_mxfp8 = false;
                Ok(())
            }
            "--think" => {
                next(&mut i, a).and_then(|v| ReasoningEffort::parse(&v).map(|e| effort = e))
            }
            "--mtp" => {
                load_mtp = true;
                Ok(())
            }
            "--no-mtp" => {
                load_mtp = false;
                Ok(())
            }
            "--draft-len" => next(&mut i, a).and_then(|v| {
                v.parse::<usize>()
                    .ok()
                    .filter(|&n| n <= MAX_NEMOCHONK_DRAFT_LEN)
                    .map(|n| draft_len = Some(n))
                    .ok_or_else(|| {
                        format!(
                            "invalid --draft-len {v:?} (expected 0..={MAX_NEMOCHONK_DRAFT_LEN})"
                        )
                    })
            }),
            "--sample" => {
                sample = true;
                Ok(())
            }
            "--seed" => next(&mut i, a).and_then(|v| {
                v.parse()
                    .map(|n| seed = n)
                    .map_err(|_| format!("invalid --seed {v:?}"))
            }),
            other => Err(format!("unknown flag {other:?}")),
        };
        if let Err(e) = res {
            eprintln!("slipstone run: {e}");
            return ExitCode::from(2);
        }
        i += 1;
    }

    let Some(dir) = model_dir else {
        eprintln!("slipstone run: --model is required");
        return ExitCode::from(2);
    };
    let Some(user_prompt) = prompt else {
        eprintln!("slipstone run: --prompt is required");
        return ExitCode::from(2);
    };

    let t_load = Instant::now();
    let (mut backend, _tot_mem, label) = match open_backend(
        &dir,
        ctx_size,
        use_mxfp8,
        expert_vram_mib,
        load_mtp,
        cuda_driver.as_deref(),
    ) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("slipstone run: {e}");
            return ExitCode::from(2);
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();

    let prompt_ids =
        backend
            .tokenizer()
            .render_single_turn(system.as_deref(), &user_prompt, effort);
    if prompt_ids.is_empty() || prompt_ids.len() >= ctx_size {
        eprintln!(
            "slipstone run: prompt tokens ({}) exceed ctx_size ({ctx_size})",
            prompt_ids.len()
        );
        return ExitCode::from(2);
    }

    let base_sample = if sample {
        Some(SampleParams {
            temp: 0.7,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.0,
        })
    } else {
        None
    };
    let sampler = SamplingOptions::default().resolve(base_sample, seed);
    let plain_greedy = sampler.plain_greedy();
    let eff_draft_len = if load_mtp && backend.has_mtp() && plain_greedy {
        draft_len.unwrap_or(DEFAULT_NEMOCHONK_DRAFT_LEN)
    } else {
        0
    };

    let Some((&last_prompt_tok, prefix_toks)) = prompt_ids.split_last() else {
        eprintln!("slipstone run: empty prompt");
        return ExitCode::from(2);
    };
    let t_pre = Instant::now();
    for &id in prefix_toks {
        if let Err(e) = backend.prefill_token(id) {
            eprintln!("slipstone run: prefill error: {e}");
            return ExitCode::from(1);
        }
    }
    let mut last_logits = match backend.step(last_prompt_tok) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("slipstone run: prefill final step error: {e}");
            return ExitCode::from(1);
        }
    };
    let pre_s = t_pre.elapsed().as_secs_f64();

    let mut history = History::new(&prompt_ids, &[]);
    let mut gen_count = 0_usize;
    let mut spec_drafted = 0_usize;
    let mut spec_accepted = 0_usize;
    let t_gen = Instant::now();
    let stdout = io::stdout();
    let mut out_lock = stdout.lock();
    let stderr = io::stderr();
    let mut err_lock = stderr.lock();
    let mut in_think = false;
    let mut next_greedy = argmax_f32(&last_logits);
    let mut step = 0_usize;

    let mut write_tok = |id: u32, tok: &TekkenTokenizer, in_think: &mut bool| {
        if id == tok_id::THINK_START {
            *in_think = true;
            return;
        }
        if id == tok_id::THINK_END {
            if *in_think {
                let _ = err_lock.write_all(b"\n");
                let _ = err_lock.flush();
            }
            *in_think = false;
            return;
        }
        let piece = tok.decode_bytes(&[id], true);
        if *in_think {
            let _ = err_lock.write_all(&piece);
            let _ = err_lock.flush();
        } else {
            let _ = out_lock.write_all(&piece);
            let _ = out_lock.flush();
        }
    };

    while gen_count < max_tokens && backend.pos() < ctx_size {
        if eff_draft_len > 0 {
            if next_greedy == tok_id::EOS {
                break;
            }
            let room = max_tokens
                .saturating_sub(gen_count)
                .min(ctx_size.saturating_sub(backend.pos()));
            let d = eff_draft_len.min(room.saturating_sub(1));
            let (emitted, next_tok, proposed, accepted) =
                match step_speculative_greedy_lossless(&mut backend, next_greedy, d, tok_id::EOS) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("\nslipstone run: speculative error: {e}");
                        return ExitCode::from(1);
                    }
                };
            spec_drafted += proposed;
            spec_accepted += accepted;
            let mut stopped = false;
            for &id in &emitted {
                if id == tok_id::EOS {
                    stopped = true;
                    break;
                }
                write_tok(id, backend.tokenizer(), &mut in_think);
                history.push(id);
                gen_count += 1;
                if gen_count >= max_tokens {
                    break;
                }
            }
            if stopped {
                break;
            }
            next_greedy = next_tok;
            continue;
        }

        let chosen = if plain_greedy {
            next_greedy
        } else {
            let scores = history.penalize(&sampler, &last_logits);
            sampler.pick_scores(&scores, step as u64)
        };
        step += 1;
        if chosen == tok_id::EOS {
            break;
        }
        write_tok(chosen, backend.tokenizer(), &mut in_think);
        history.push(chosen);
        gen_count += 1;
        if gen_count >= max_tokens || backend.pos() >= ctx_size {
            break;
        }
        last_logits = match backend.step(chosen) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("\nslipstone run: decode error: {e}");
                return ExitCode::from(1);
            }
        };
        next_greedy = argmax_f32(&last_logits);
    }

    let gen_s = t_gen.elapsed().as_secs_f64();
    let _ = out_lock.write_all(b"\n");
    let _ = out_lock.flush();
    drop(err_lock);
    let st = backend.expert_cache_stats();
    let hit_pct = 100.0 * (st.hits as f64) / ((st.hits + st.misses).max(1) as f64);
    eprintln!(
        "\n[nemochonk {label}] load={load_s:.2}s prefill={} toks ({:.2} tok/s) decode={gen_count} toks ({:.2} tok/s) expert_lru={}/{} ({hit_pct:.1}% hit, {:.2} GiB I/O){}",
        prompt_ids.len(),
        (prompt_ids.len() as f64) / pre_s.max(1e-6),
        (gen_count as f64) / gen_s.max(1e-6),
        st.resident_slots,
        st.capacity_slots,
        (st.bytes_transferred as f64) / (1024.0 * 1024.0 * 1024.0),
        if spec_drafted > 0 {
            format!(
                " mtp={spec_accepted}/{spec_drafted} ({:.1}% accept)",
                100.0 * (spec_accepted as f64) / (spec_drafted as f64)
            )
        } else {
            String::new()
        }
    );
    ExitCode::SUCCESS
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn serve_cmd(args: &[String]) -> ExitCode {
    let mut model_dir: Option<PathBuf> = None;
    let mut cuda_driver: Option<PathBuf> = None;
    let mut listen_str = "127.0.0.1:8080".to_owned();
    let mut allow_remote = false;
    let mut api_key: Option<String> = None;
    let mut alias = "nemochonk-nano-95b".to_owned();
    let mut ctx_size: usize = DEFAULT_SERVE_CTX;
    let mut max_output_tokens: usize = 4096;
    let mut thinking_cap: Option<usize> = Some(14_336);
    let mut deterministic = false;
    let mut use_mxfp8 = true;
    let mut expert_vram_mib: usize = 0;
    let mut load_mtp = false;
    let mut draft_len: Option<usize> = None;
    let mut prefix_slots: usize = DEFAULT_NEMOCHONK_PREFIX_SLOTS;
    let mut prefix_ram_mib: usize = DEFAULT_NEMOCHONK_PREFIX_RAM_MIB;
    let mut public_system_cache = false;
    let mut use_sample = false;
    let mut presence_penalty: f32 = 0.0;
    let mut seed: Option<u64> = None;
    let mut max_queue: usize = 8;
    let mut queue_timeout = Duration::from_secs(60);
    let mut max_sessions: usize = 0;
    let mut stdin_shutdown = false;
    let mut embed_builder = EmbedCoHostBuilder::default();
    let mut x402 = X402CliBuilder::default();

    let mut it = args.iter();
    while let Some(a_str) = it.next() {
        let a = a_str.as_str();
        let mut need = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match x402.take_flag(a, &mut need) {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) => {
                eprintln!("slipstone serve: {e}");
                return ExitCode::from(2);
            }
        }
        match embed_builder.take_flag(a, &mut need) {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) => {
                eprintln!("slipstone serve: {e}");
                return ExitCode::from(2);
            }
        }
        let res: Result<(), String> = match a {
            "--checkpoint" | "--model" => need().map(|v| model_dir = Some(PathBuf::from(v))),
            "--cuda-driver" => need().map(|v| cuda_driver = Some(PathBuf::from(v))),
            "--listen" | "--bind" => need().map(|v| listen_str = v),
            "--allow-remote" => {
                allow_remote = true;
                Ok(())
            }
            "--api-key" => need().map(|v| api_key = Some(v)),
            "--alias" => need().map(|v| alias = v),
            "--ctx-size" => need().and_then(|v| {
                v.parse()
                    .map(|n| ctx_size = n)
                    .map_err(|_| format!("invalid --ctx-size {v:?}"))
            }),
            "--max-output-tokens" => need().and_then(|v| {
                v.parse()
                    .map(|n| max_output_tokens = n)
                    .map_err(|_| format!("invalid --max-output-tokens {v:?}"))
            }),
            "--thinking-cap" => need().and_then(|v| {
                v.parse::<usize>()
                    .map(|n| thinking_cap = if n == 0 { None } else { Some(n) })
                    .map_err(|_| format!("invalid --thinking-cap {v:?}"))
            }),
            "--expert-vram-mib" => need().and_then(|v| {
                v.parse()
                    .map(|n| expert_vram_mib = n)
                    .map_err(|_| format!("invalid --expert-vram-mib {v:?}"))
            }),
            "--no-mxfp8" => {
                use_mxfp8 = false;
                Ok(())
            }
            "--deterministic" => {
                deterministic = true;
                Ok(())
            }
            "--mtp" => {
                load_mtp = true;
                Ok(())
            }
            "--no-mtp" => {
                load_mtp = false;
                Ok(())
            }
            "--draft-len" => need().and_then(|v| {
                v.parse::<usize>()
                    .ok()
                    .filter(|&n| n <= MAX_NEMOCHONK_DRAFT_LEN)
                    .map(|n| draft_len = Some(n))
                    .ok_or_else(|| {
                        format!(
                            "invalid --draft-len {v:?} (expected 0..={MAX_NEMOCHONK_DRAFT_LEN})"
                        )
                    })
            }),
            "--prefix-slots" => need().and_then(|v| {
                v.parse()
                    .map(|n| prefix_slots = n)
                    .map_err(|_| format!("invalid --prefix-slots {v:?}"))
            }),
            "--prefix-ram-mib" => need().and_then(|v| {
                v.parse()
                    .map(|n| prefix_ram_mib = n)
                    .map_err(|_| format!("invalid --prefix-ram-mib {v:?}"))
            }),
            "--public-system-cache" => {
                public_system_cache = true;
                Ok(())
            }
            "--sample" => {
                use_sample = true;
                Ok(())
            }
            "--presence-penalty" => need().and_then(|v| {
                v.parse::<f32>()
                    .ok()
                    .filter(|x| x.is_finite() && (-2.0..=2.0).contains(x))
                    .map(|x| presence_penalty = x)
                    .ok_or_else(|| format!("invalid --presence-penalty {v:?}"))
            }),
            "--seed" => need().and_then(|v| {
                v.parse()
                    .map(|n| seed = Some(n))
                    .map_err(|_| format!("invalid --seed {v:?}"))
            }),
            "--max-queue" => need().and_then(|v| {
                v.parse::<usize>()
                    .ok()
                    .filter(|&n| n <= 32)
                    .map(|n| max_queue = n)
                    .ok_or_else(|| format!("invalid --max-queue {v:?} (expected 0..=32)"))
            }),
            "--queue-timeout-s" | "--queue-timeout-secs" => need().and_then(|v| {
                v.parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=3600).contains(&n))
                    .map(|n| queue_timeout = Duration::from_secs(n))
                    .ok_or_else(|| format!("invalid --queue-timeout-s {v:?} (expected 1..=3600)"))
            }),
            "--max-sessions" => need().and_then(|v| {
                v.parse::<usize>()
                    .ok()
                    .filter(|&n| n <= 256)
                    .map(|n| max_sessions = n)
                    .ok_or_else(|| format!("invalid --max-sessions {v:?} (expected 0..=256)"))
            }),
            "--stdin-shutdown" => {
                stdin_shutdown = true;
                Ok(())
            }
            other => Err(format!("unknown flag {other:?}")),
        };
        if let Err(e) = res {
            eprintln!("slipstone serve: {e}");
            return ExitCode::from(2);
        }
    }

    let Some(dir) = model_dir else {
        eprintln!("slipstone serve: --model is required");
        return ExitCode::from(2);
    };
    if ctx_size < 64 {
        eprintln!("slipstone serve: --ctx-size must be >= 64");
        return ExitCode::from(2);
    }
    if max_output_tokens == 0 {
        eprintln!("slipstone serve: --max-output-tokens must be >= 1");
        return ExitCode::from(2);
    }

    let listen = match wire::listen_address(&listen_str, allow_remote) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("slipstone serve: {e}");
            return ExitCode::from(2);
        }
    };
    let env_key = std::env::var_os("SLIPSTONE_API_KEY");
    let resolved_key = match wire::resolve_api_key(api_key, env_key.as_deref()) {
        Ok(k) => k,
        Err(e) => {
            eprintln!("slipstone serve: {e}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = wire::remote_needs_key(listen, resolved_key.as_deref()) {
        eprintln!("slipstone serve: {e}");
        return ExitCode::from(2);
    }
    let x402_cfg = match x402.build_from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("slipstone serve: {e}");
            return ExitCode::from(2);
        }
    };
    let embed_opts = match embed_builder.build() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("slipstone serve: {e}");
            return ExitCode::from(2);
        }
    };

    let t_load = Instant::now();
    let (backend, total_gpu_bytes, backend_label) = match open_backend(
        &dir,
        ctx_size,
        use_mxfp8,
        expert_vram_mib,
        load_mtp && !deterministic,
        cuda_driver.as_deref(),
    ) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("slipstone serve: {e}");
            return ExitCode::from(2);
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();

    let rec_sample = if use_sample {
        Some(SampleParams {
            temp: 0.7,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.0,
        })
    } else {
        None
    };

    let eff_draft_len = if load_mtp && backend.has_mtp() && !deterministic {
        draft_len.unwrap_or(DEFAULT_NEMOCHONK_DRAFT_LEN)
    } else {
        0
    };
    let speculative = eff_draft_len > 0;

    let opts = NemoChonkServeOpts {
        thinking_cap,
        deterministic,
        draft_len: eff_draft_len,
        prefix_slots,
        prefix_ram_mib,
        public_system_cache,
        sample: rec_sample,
        presence_penalty,
        seed,
        base_digest: None,
        total_gpu_bytes,
    };

    let mut cfg = ServeConfig {
        alias: alias.clone(),
        ctx_size,
        max_output_tokens,
        speculative,
        api_key: resolved_key,
        max_queue,
        queue_timeout,
        max_sessions,
        deterministic,
        public_system_cache,
        x402: x402_cfg,
        ..ServeConfig::default()
    };

    let mut embedder = match embed_opts {
        Some(eo) => match eo.load_into_config(&mut cfg) {
            Ok(m) => Some(m),
            Err(e) => {
                eprintln!("slipstone serve: failed to load --embed-model: {e}");
                return ExitCode::from(2);
            }
        },
        None => None,
    };

    let lru_cap = backend.expert_cache_stats().capacity_slots;
    let mut model = NemoChonkServeModel::new(backend, opts);

    let listener = match TcpListener::bind(listen) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("slipstone serve: bind {listen}: {e}");
            return ExitCode::from(2);
        }
    };
    let bound = listener.local_addr().unwrap_or(listen);
    eprintln!(
        "slipstone {} NemoChonk-Nano-95B-A7B server listening on http://{bound} (alias={alias}, ctx={ctx_size}, backend={backend_label}, loaded={load_s:.2}s, expert_lru_slots={lru_cap}, prefix_slots={prefix_slots}, prefix_ram_mib={prefix_ram_mib}{})",
        env!("CARGO_PKG_VERSION"),
        if speculative {
            format!(", mtp=draft_len:{eff_draft_len}")
        } else {
            String::new()
        }
    );

    let (tx, rx) = mpsc::channel();
    let _signals = match ShutdownWatcher::spawn(tx.clone()) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("slipstone serve: signal watcher failed: {e}");
            return ExitCode::from(2);
        }
    };
    if stdin_shutdown {
        let tx_stdin = tx.clone();
        let _ = std::thread::Builder::new()
            .name("serve-stdin".to_owned())
            .spawn(move || {
                let mut buf = [0_u8; 64];
                while let Ok(n) = io::stdin().read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                }
                let _ = tx_stdin.send(Control::Shutdown);
            });
    }

    let queue = Arc::new(ServeQueue::new(cfg.max_queue));
    match serve_shared_with_embedder(
        listener,
        &cfg,
        &mut model,
        embedder.as_deref_mut(),
        (tx, rx),
        &queue,
    ) {
        Ok(stats) => {
            eprintln!(
                "slipstone serve stopped: {} completed, {} refused, {} cancelled",
                stats.generations, stats.refused, stats.cancelled
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("slipstone serve: {e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn bench_cmd(args: &[String], out_json: Option<&str>) -> ExitCode {
    let mut model_dir: Option<PathBuf> = None;
    let mut cuda_driver: Option<PathBuf> = None;
    let mut ctx_size: usize = DEFAULT_RUN_CTX;
    let mut gen_tokens: usize = 64;
    let mut use_mxfp8 = true;
    let mut expert_vram_mib: usize = 0;
    let mut load_mtp = false;
    let mut draft_len: Option<usize> = None;

    let mut i = 0;
    while let Some(a_str) = args.get(i) {
        let a = a_str.as_str();
        let next = |i: &mut usize, flag: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        let res: Result<(), String> = match a {
            "--checkpoint" | "--model" => {
                next(&mut i, a).map(|v| model_dir = Some(PathBuf::from(v)))
            }
            "--cuda-driver" => next(&mut i, a).map(|v| cuda_driver = Some(PathBuf::from(v))),
            "--ctx-size" => next(&mut i, a).and_then(|v| {
                v.parse()
                    .map(|n| ctx_size = n)
                    .map_err(|_| format!("invalid --ctx-size {v:?}"))
            }),
            "--max-tokens" => next(&mut i, a).and_then(|v| {
                v.parse()
                    .map(|n| gen_tokens = n)
                    .map_err(|_| format!("invalid --max-tokens {v:?}"))
            }),
            "--expert-vram-mib" => next(&mut i, a).and_then(|v| {
                v.parse()
                    .map(|n| expert_vram_mib = n)
                    .map_err(|_| format!("invalid --expert-vram-mib {v:?}"))
            }),
            "--no-mxfp8" => {
                use_mxfp8 = false;
                Ok(())
            }
            "--mtp" => {
                load_mtp = true;
                Ok(())
            }
            "--draft-len" => next(&mut i, a).and_then(|v| {
                v.parse::<usize>()
                    .ok()
                    .filter(|&n| n <= MAX_NEMOCHONK_DRAFT_LEN)
                    .map(|n| draft_len = Some(n))
                    .ok_or_else(|| {
                        format!(
                            "invalid --draft-len {v:?} (expected 0..={MAX_NEMOCHONK_DRAFT_LEN})"
                        )
                    })
            }),
            other => Err(format!("unknown flag {other:?}")),
        };
        if let Err(e) = res {
            eprintln!("slipstone bench: {e}");
            return ExitCode::from(2);
        }
        i += 1;
    }

    let Some(dir) = model_dir else {
        eprintln!("slipstone bench: --model is required");
        return ExitCode::from(2);
    };
    if gen_tokens == 0 {
        eprintln!("slipstone bench: --max-tokens must be >= 1");
        return ExitCode::from(2);
    }

    let t_load = Instant::now();
    let (mut backend, _tot_mem, label) = match open_backend(
        &dir,
        ctx_size,
        use_mxfp8,
        expert_vram_mib,
        load_mtp,
        cuda_driver.as_deref(),
    ) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("slipstone bench: {e}");
            return ExitCode::from(2);
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();

    let prompt_ids = backend.tokenizer().render_single_turn(
        Some("You are a systems programming expert."),
        "Write a concise Rust function implementing a lock-free ring buffer index helper with wrap-around masking.",
        ReasoningEffort::None,
    );
    if prompt_ids
        .len()
        .checked_add(gen_tokens)
        .and_then(|n| n.checked_add(4))
        .is_none_or(|n| n >= ctx_size)
    {
        eprintln!("slipstone bench: prompt + gen_tokens exceeds ctx_size");
        return ExitCode::from(2);
    }

    let eff_draft_len = if load_mtp && backend.has_mtp() {
        draft_len.unwrap_or(DEFAULT_NEMOCHONK_DRAFT_LEN)
    } else {
        0
    };

    let Some((&last_prompt_tok, prefix_toks)) = prompt_ids.split_last() else {
        eprintln!("slipstone bench: empty prompt");
        return ExitCode::from(2);
    };
    let t_pre = Instant::now();
    for &id in prefix_toks {
        if let Err(e) = backend.prefill_token(id) {
            eprintln!("slipstone bench: prefill error: {e}");
            return ExitCode::from(1);
        }
    }
    let first_logits = match backend.step(last_prompt_tok) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("slipstone bench: prefill final step error: {e}");
            return ExitCode::from(1);
        }
    };
    let pre_s = t_pre.elapsed().as_secs_f64();

    // Measure decode steps with consistent EOS handling and 1:1 token-to-step accounting.
    let t_dec = Instant::now();
    let mut next_tok = argmax_f32(&first_logits);
    let mut generated = Vec::with_capacity(gen_tokens);
    let mut spec_drafted = 0_usize;
    let mut spec_accepted = 0_usize;
    while generated.len() < gen_tokens && backend.pos() < ctx_size {
        if next_tok == tok_id::EOS {
            break;
        }
        if eff_draft_len > 0 {
            let room = gen_tokens
                .saturating_sub(generated.len())
                .min(ctx_size.saturating_sub(backend.pos()));
            let d = eff_draft_len.min(room.saturating_sub(1));
            let (emitted, nxt, proposed, accepted) =
                match step_speculative_greedy_lossless(&mut backend, next_tok, d, tok_id::EOS) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("slipstone bench: speculative error: {e}");
                        return ExitCode::from(1);
                    }
                };
            spec_drafted += proposed;
            spec_accepted += accepted;
            let mut stopped = false;
            for &id in &emitted {
                if id == tok_id::EOS {
                    stopped = true;
                    break;
                }
                generated.push(id);
                if generated.len() >= gen_tokens {
                    break;
                }
            }
            if stopped {
                break;
            }
            next_tok = nxt;
        } else {
            generated.push(next_tok);
            let lg = match backend.step(next_tok) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("slipstone bench: decode error: {e}");
                    return ExitCode::from(1);
                }
            };
            next_tok = argmax_f32(&lg);
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let prefill_tps = (prompt_ids.len() as f64) / pre_s.max(1e-6);
    let decode_tps = (generated.len() as f64) / dec_s.max(1e-6);
    let st = backend.expert_cache_stats();
    let hit_rate = (st.hits as f64) / ((st.hits + st.misses).max(1) as f64);
    let text = backend.tokenizer().decode_lossy(&generated, true);
    let check_ok = !generated.is_empty() && !text.trim().is_empty();

    println!("| Metric | Value |");
    println!("|---|---|");
    println!("| Backend | {label} |");
    println!("| Model | {} |", dir.display());
    println!("| Load | {load_s:.2} s |");
    println!(
        "| Prefill | {} tok in {pre_s:.2} s ({prefill_tps:.2} tok/s) |",
        prompt_ids.len()
    );
    println!(
        "| Decode | {} tok in {dec_s:.2} s ({decode_tps:.2} tok/s) |",
        generated.len()
    );
    println!(
        "| Expert LRU | {}/{} slots, {:.1}% hits ({}/{}), {:.2} GiB I/O |",
        st.resident_slots,
        st.capacity_slots,
        hit_rate * 100.0,
        st.hits,
        st.hits + st.misses,
        (st.bytes_transferred as f64) / (1024.0 * 1024.0 * 1024.0)
    );
    if spec_drafted > 0 {
        println!(
            "| MTP Depth-3 | {spec_accepted}/{spec_drafted} accepted ({:.1}%) |",
            100.0 * (spec_accepted as f64) / (spec_drafted as f64)
        );
    }
    println!(
        "| Check (non-empty output) | {} |",
        if check_ok { "PASS" } else { "FAIL" }
    );

    if let Some(out_path) = out_json {
        let json = format!(
            "{{\n  \"architecture\": \"mistral_large5\",\n  \"backend\": \"{}\",\n  \"model\": \"{}\",\n  \"load_s\": {load_s:.4},\n  \"prompt_tokens\": {},\n  \"prefill_tok_s\": {prefill_tps:.4},\n  \"decode_tokens\": {},\n  \"decode_tok_s\": {decode_tps:.4},\n  \"expert_lru_capacity\": {},\n  \"expert_lru_resident\": {},\n  \"expert_lru_hit_rate\": {hit_rate:.6},\n  \"expert_io_bytes\": {},\n  \"mtp_drafted\": {spec_drafted},\n  \"mtp_accepted\": {spec_accepted},\n  \"passed\": {check_ok}\n}}\n",
            escape_json_str(&label),
            escape_json_str(&dir.display().to_string()),
            prompt_ids.len(),
            generated.len(),
            st.capacity_slots,
            st.resident_slots,
            st.bytes_transferred,
        );
        if let Err(e) = std::fs::write(out_path, json) {
            eprintln!("slipstone bench: write {out_path}: {e}");
            return ExitCode::from(1);
        }
    }
    if check_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
