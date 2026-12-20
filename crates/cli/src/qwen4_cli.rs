//! CLI entry points for `slipstone run`, `slipstone serve`, and `slipstone bench`
//! on **`Qwen4-35B-A3B`** and **`Thulite 35B-A3B`** (`general.architecture == "qwen4exp"`)
//! split GGUFs with zero-VRAM host `pread` PLE Engram, optional `0700` `SLIPENGR`
//! Sovereign Engram Overlays (`--engram-overlay`), live embedded `blk.40` MTP
//! speculative decoding (`--mtp`, `--draft-len`), scope-isolated RAM prefix caching
//! (`--prefix-slots`, `--prefix-ram-mib`, `--public-system-cache`), and hot-swap
//! QSA LoRA (`--adapter-dir`) on both NVIDIA CUDA and Apple Silicon Metal 4.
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
use slipstone_engine::gdn::bonsai_tok::BonsaiTokenizer;
use slipstone_engine::inkling2::serve::{
    self as wire, Control, ServeConfig, ServeQueue, ShutdownWatcher, serve_shared_with_embedder,
};
use slipstone_engine::qwen4::serve::{
    DEFAULT_QWEN4_DRAFT_LEN, DEFAULT_QWEN4_PREFIX_RAM_MIB, DEFAULT_QWEN4_PREFIX_SLOTS,
    MAX_QWEN4_DRAFT_LEN, Qwen4Backend, Qwen4ServeModel, Qwen4ServeOpts,
    render_qwen4_single_turn_segments,
};
use slipstone_engine::sampling::{History, SamplingOptions};
use slipstone_engine::scan::ScanPolicy;
use slipstone_engine::x402::X402CliBuilder;

use crate::embed_cli::EmbedCoHostBuilder;

/// Default context window for `slipstone run` / `bench` on `Qwen4-35B-A3B`.
const DEFAULT_RUN_CTX: usize = 4096;

/// Default context window for `slipstone serve` on `Qwen4-35B-A3B`.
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

#[cfg(target_os = "linux")]
fn open_backend(
    model_path: &Path,
    ctx_size: usize,
    engram_overlay: Option<&Path>,
    load_mtp: bool,
    cuda_driver: Option<&Path>,
    compute_digest: bool,
) -> Result<
    (
        slipstone_engine::qwen4::serve::Qwen4CudaBackend,
        u64,
        String,
    ),
    String,
> {
    use slipstone_engine::ffi::cuda::Cuda;
    use slipstone_engine::qwen4::cuda::Qwen4CudaEngine;
    use slipstone_engine::qwen4::serve::Qwen4CudaBackend;

    let dpath = cuda_driver.map_or_else(slipstone_engine::loader::driver_path, Path::to_path_buf);
    let cuda = Cuda::load_hardened(&dpath)
        .map_err(|e| format!("hardened CUDA driver open ({}): {e}", dpath.display()))?;
    let dev = cuda.device(0).map_err(|e| format!("CUDA device 0: {e}"))?;
    let dev_name = dev.name().unwrap_or_else(|_| "CUDA GPU".to_owned());
    let total_mem = dev.total_memory().unwrap_or(0) as u64;
    let ctx = dev.context().map_err(|e| format!("CUDA context: {e}"))?;
    let tokenizer =
        BonsaiTokenizer::from_gguf(model_path).map_err(|e| format!("load Qwen4 tokenizer: {e}"))?;
    let engine = if compute_digest {
        Qwen4CudaEngine::load_for_serve(&ctx, model_path, ctx_size, engram_overlay, load_mtp)
    } else {
        Qwen4CudaEngine::load_with_opts(&ctx, model_path, ctx_size, engram_overlay, load_mtp)
    }
    .map_err(|e| format!("load Qwen4 CUDA engine: {e}"))?;
    Ok((
        Qwen4CudaBackend { engine, tokenizer },
        total_mem,
        format!("CUDA ({dev_name})"),
    ))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn open_backend(
    model_path: &Path,
    ctx_size: usize,
    engram_overlay: Option<&Path>,
    load_mtp: bool,
    _cuda_driver: Option<&Path>,
    compute_digest: bool,
) -> Result<
    (
        slipstone_engine::qwen4::serve::Qwen4MetalBackend,
        u64,
        String,
    ),
    String,
> {
    use slipstone_engine::ffi::metal::Device;
    use slipstone_engine::qwen4::metal::Qwen4MetalEngine;
    use slipstone_engine::qwen4::serve::Qwen4MetalBackend;

    let dev = Device::open().map_err(|e| format!("Metal device open: {e}"))?;
    let dev_name = dev.name().unwrap_or_else(|_| "Apple Silicon".to_owned());
    let total_mem = dev.words().map_or(0, |w| w.working_set);
    let tokenizer =
        BonsaiTokenizer::from_gguf(model_path).map_err(|e| format!("load Qwen4 tokenizer: {e}"))?;
    let engine = if compute_digest {
        Qwen4MetalEngine::load_for_serve(dev, model_path, ctx_size, engram_overlay, load_mtp)
    } else {
        Qwen4MetalEngine::load_with_opts(dev, model_path, ctx_size, engram_overlay, load_mtp)
    }
    .map_err(|e| format!("load Qwen4 Metal engine: {e}"))?;
    Ok((
        Qwen4MetalBackend { engine, tokenizer },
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
    eprintln!("slipstone {command}: Qwen4-35B-A3B requires Linux CUDA or Apple Silicon Metal 4");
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
                "slipstone {command}: unsupported for Qwen4-35B-A3B (use run, serve, bench, or scan)"
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn run_cmd(args: &[String]) -> ExitCode {
    let mut gguf: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut engram_overlay: Option<PathBuf> = None;
    let mut cuda_driver: Option<PathBuf> = None;
    let mut max_tokens: usize = 512;
    let mut ctx_size: usize = DEFAULT_RUN_CTX;
    let mut think_effort = "off".to_owned();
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
            "--gguf" | "--model" => next(&mut i, a).map(|v| gguf = Some(PathBuf::from(v))),
            "--prompt" => next(&mut i, a).map(|v| prompt = Some(v)),
            "--engram-overlay" => next(&mut i, a).map(|v| engram_overlay = Some(PathBuf::from(v))),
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
            "--think" => next(&mut i, a).and_then(|v| match v.as_str() {
                "none" | "off" | "low" | "minimal" | "medium" | "high" | "xhigh" => {
                    think_effort = v;
                    Ok(())
                }
                _ => Err(format!(
                    "invalid --think {v:?} (expected none, off, low, minimal, medium, high, or xhigh)"
                )),
            }),
            "--mtp" => {
                load_mtp = true;
                Ok(())
            }
            "--draft-len" => next(&mut i, a).and_then(|v| {
                v.parse::<usize>()
                    .ok()
                    .filter(|&n| n <= MAX_QWEN4_DRAFT_LEN)
                    .map(|n| draft_len = Some(n))
                    .ok_or_else(|| {
                        format!(
                            "invalid --draft-len {v:?} (expected 0..={MAX_QWEN4_DRAFT_LEN})"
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

    let Some(model_path) = gguf else {
        eprintln!("slipstone run: --model is required");
        return ExitCode::from(2);
    };
    let Some(user_prompt) = prompt else {
        eprintln!("slipstone run: --prompt is required");
        return ExitCode::from(2);
    };

    let t_load = Instant::now();
    let (mut backend, _tot_mem, label) = match open_backend(
        &model_path,
        ctx_size,
        engram_overlay.as_deref(),
        load_mtp,
        cuda_driver.as_deref(),
        false,
    ) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("slipstone run: {e}");
            return ExitCode::from(2);
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();

    let segs = render_qwen4_single_turn_segments(&user_prompt, &think_effort);
    let prompt_ids = backend.tokenizer().encode_segments(&segs);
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
            top_p: 0.8,
            top_k: 20,
            min_p: 0.0,
        })
    } else {
        None
    };
    let sampler = SamplingOptions::default().resolve(base_sample, seed);
    let need_logits = !sampler.plain_greedy();
    let eff_draft_len = if load_mtp && backend.has_mtp() && !need_logits {
        draft_len.unwrap_or(DEFAULT_QWEN4_DRAFT_LEN)
    } else {
        0
    };
    let prime_mtp = eff_draft_len > 0;

    let t_pre = Instant::now();
    let (mut next_tok, mut last_logits) =
        match backend.prefill_tokens(&prompt_ids, need_logits, prime_mtp) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("slipstone run: prefill error: {e}");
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
    let sp = backend.tokenizer().special;

    let mut step = 0_usize;
    while gen_count < max_tokens && backend.pos() < ctx_size {
        let chosen = if need_logits {
            if let Some(ref lg) = last_logits {
                let scores = history.penalize(&sampler, lg);
                sampler.pick_scores(&scores, step as u64)
            } else {
                next_tok
            }
        } else {
            next_tok
        };
        step = step.saturating_add(1);
        if chosen == sp.im_end || chosen == sp.endoftext {
            break;
        }
        let piece = backend.tokenizer().decode_bytes(&[chosen]);
        let _ = out_lock.write_all(&piece);
        let _ = out_lock.flush();
        history.push(chosen);
        gen_count += 1;
        if gen_count >= max_tokens || backend.pos() >= ctx_size {
            break;
        }
        let round_d = eff_draft_len
            .min(max_tokens.saturating_sub(gen_count + 1))
            .min(ctx_size.saturating_sub(backend.pos() + 1));
        if round_d > 0 {
            match backend.step_speculative_greedy(chosen, round_d, &[sp.im_end, sp.endoftext]) {
                Ok((chunk, drafted, accepted)) => {
                    spec_drafted = spec_drafted.saturating_add(drafted);
                    spec_accepted = spec_accepted.saturating_add(accepted);
                    if let Some((&next_pred, accepted_prefix)) = chunk.split_last() {
                        let mut stopped = false;
                        for &acc in accepted_prefix {
                            if acc == sp.im_end || acc == sp.endoftext {
                                stopped = true;
                                break;
                            }
                            let p = backend.tokenizer().decode_bytes(&[acc]);
                            let _ = out_lock.write_all(&p);
                            let _ = out_lock.flush();
                            history.push(acc);
                            gen_count += 1;
                            if gen_count >= max_tokens {
                                stopped = true;
                                break;
                            }
                        }
                        if stopped {
                            break;
                        }
                        next_tok = next_pred;
                        last_logits = None;
                    }
                }
                Err(e) => {
                    eprintln!("\nslipstone run: speculative decode error: {e}");
                    return ExitCode::from(1);
                }
            }
        } else {
            match backend.step_token(chosen, need_logits) {
                Ok((arg, lg)) => {
                    next_tok = arg;
                    last_logits = lg;
                }
                Err(e) => {
                    eprintln!("\nslipstone run: decode error: {e}");
                    return ExitCode::from(1);
                }
            }
        }
    }
    let _ = writeln!(out_lock);
    let gen_s = t_gen.elapsed().as_secs_f64().max(1e-6);
    if spec_drafted > 0 {
        eprintln!(
            "[qwen4exp {label}] load={load_s:.2}s prefill={} tok ({:.1} tok/s) decode={gen_count} tok ({:.1} tok/s) spec={spec_accepted}/{spec_drafted} ({:.1}%)",
            prompt_ids.len(),
            prompt_ids.len() as f64 / pre_s.max(1e-6),
            gen_count as f64 / gen_s,
            100.0 * (spec_accepted as f64) / (spec_drafted as f64),
        );
    } else {
        eprintln!(
            "[qwen4exp {label}] load={load_s:.2}s prefill={} tok ({:.1} tok/s) decode={gen_count} tok ({:.1} tok/s)",
            prompt_ids.len(),
            prompt_ids.len() as f64 / pre_s.max(1e-6),
            gen_count as f64 / gen_s,
        );
    }
    ExitCode::SUCCESS
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn serve_cmd(args: &[String]) -> ExitCode {
    let mut gguf: Option<PathBuf> = None;
    let mut engram_overlay: Option<PathBuf> = None;
    let mut cuda_driver: Option<PathBuf> = None;
    let mut listen_str = "127.0.0.1:8080".to_owned();
    let mut allow_remote = false;
    let mut api_key: Option<String> = None;
    let mut alias = "qwen4-35b-a3b".to_owned();
    let mut ctx_size: usize = DEFAULT_SERVE_CTX;
    let mut max_output_tokens: usize = 4096;
    let mut thinking_cap: Option<usize> = Some(14_336);
    let mut deterministic = false;
    let mut load_mtp = false;
    let mut draft_len: Option<usize> = None;
    let mut prefix_slots: usize = DEFAULT_QWEN4_PREFIX_SLOTS;
    let mut prefix_ram_mib: usize = DEFAULT_QWEN4_PREFIX_RAM_MIB;
    let mut public_system_cache = false;
    let mut use_sample = false;
    let mut presence_penalty: f32 = 0.0;
    let mut seed: Option<u64> = None;
    let mut adapter_dir: Option<PathBuf> = None;
    let mut max_adapters: usize = slipstone_engine::lora::DEFAULT_MAX_ADAPTERS;
    let mut max_queue: usize = wire::DEFAULT_MAX_QUEUE;
    let mut queue_timeout = wire::DEFAULT_QUEUE_TIMEOUT;
    let mut max_sessions: usize = 0;
    let mut stdin_shutdown = false;
    let mut x402 = X402CliBuilder::default();
    let mut embed_builder = EmbedCoHostBuilder::default();

    let mut it = args.iter();
    while let Some(a) = it.next() {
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
        let res: Result<(), String> = match a.as_str() {
            "--gguf" | "--model" => need().map(|v| gguf = Some(PathBuf::from(v))),
            "--engram-overlay" => need().map(|v| engram_overlay = Some(PathBuf::from(v))),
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
            "--deterministic" => {
                deterministic = true;
                Ok(())
            }
            "--mtp" => {
                load_mtp = true;
                Ok(())
            }
            "--draft-len" => need().and_then(|v| {
                v.parse::<usize>()
                    .ok()
                    .filter(|&n| n <= MAX_QWEN4_DRAFT_LEN)
                    .map(|n| draft_len = Some(n))
                    .ok_or_else(|| {
                        format!("invalid --draft-len {v:?} (expected 0..={MAX_QWEN4_DRAFT_LEN})")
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
                    .filter(|p| p.is_finite() && (-2.0..=2.0).contains(p))
                    .map(|p| presence_penalty = p)
                    .ok_or_else(|| {
                        format!(
                            "invalid --presence-penalty {v:?} (expected finite float in -2.0..=2.0)"
                        )
                    })
            }),
            "--seed" => need().and_then(|v| {
                v.parse()
                    .map(|s| seed = Some(s))
                    .map_err(|_| format!("invalid --seed {v:?}"))
            }),
            "--adapter-dir" => need().map(|v| adapter_dir = Some(PathBuf::from(v))),
            "--max-adapters" => need().and_then(|v| {
                slipstone_engine::lora::parse_max_adapters(&v).map(|n| max_adapters = n)
            }),
            "--max-queue" => need().and_then(|v| wire::parse_max_queue(&v).map(|n| max_queue = n)),
            "--queue-timeout-s" => need().and_then(|v| {
                v.parse::<u64>()
                    .map(|s| queue_timeout = Duration::from_secs(s.clamp(1, 3600)))
                    .map_err(|_| format!("invalid --queue-timeout-s {v:?}"))
            }),
            "--max-sessions" => need().and_then(|v| {
                v.parse()
                    .map(|n| max_sessions = n)
                    .map_err(|_| format!("invalid --max-sessions {v:?}"))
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

    let Some(model_path) = gguf else {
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
        &model_path,
        ctx_size,
        engram_overlay.as_deref(),
        load_mtp && !deterministic,
        cuda_driver.as_deref(),
        true,
    ) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("slipstone serve: {e}");
            return ExitCode::from(2);
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();
    let base_digest = backend.engine.model_fingerprint();

    let rec_sample = if use_sample {
        Some(SampleParams {
            temp: 0.7,
            top_p: 0.8,
            top_k: 20,
            min_p: 0.0,
        })
    } else {
        None
    };

    let eff_draft_len = if load_mtp && backend.has_mtp() && !deterministic {
        draft_len.unwrap_or(DEFAULT_QWEN4_DRAFT_LEN)
    } else {
        0
    };
    let speculative = eff_draft_len > 0;

    let opts = Qwen4ServeOpts {
        thinking_cap,
        deterministic,
        draft_len: eff_draft_len,
        prefix_slots,
        prefix_ram_mib,
        public_system_cache,
        sample: rec_sample,
        presence_penalty,
        seed,
        base_digest,
        total_gpu_bytes,
        adapter_dir,
        max_adapters,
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

    let mut model = match Qwen4ServeModel::new(backend, opts) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("slipstone serve: {e}");
            return ExitCode::from(2);
        }
    };

    let listener = match TcpListener::bind(listen) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("slipstone serve: bind {listen}: {e}");
            return ExitCode::from(2);
        }
    };
    let bound = listener.local_addr().unwrap_or(listen);
    eprintln!(
        "slipstone {} Qwen4-35B-A3B server listening on http://{bound} (alias={alias}, ctx={ctx_size}, backend={backend_label}, loaded={load_s:.2}s, prefix_slots={prefix_slots}, prefix_ram_mib={prefix_ram_mib}{})",
        env!("CARGO_PKG_VERSION"),
        if speculative {
            format!(", mtp=draft_len:{eff_draft_len}")
        } else if load_mtp && !deterministic {
            ", mtp=loaded".to_owned()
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
    let mut gguf: Option<PathBuf> = None;
    let mut engram_overlay: Option<PathBuf> = None;
    let mut cuda_driver: Option<PathBuf> = None;
    let mut ctx_size: usize = DEFAULT_RUN_CTX;
    let mut gen_tokens: usize = 64;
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
            "--gguf" | "--model" => next(&mut i, a).map(|v| gguf = Some(PathBuf::from(v))),
            "--engram-overlay" => next(&mut i, a).map(|v| engram_overlay = Some(PathBuf::from(v))),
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
            "--mtp" => {
                load_mtp = true;
                Ok(())
            }
            "--draft-len" => next(&mut i, a).and_then(|v| {
                v.parse::<usize>()
                    .ok()
                    .filter(|&n| n <= MAX_QWEN4_DRAFT_LEN)
                    .map(|n| draft_len = Some(n))
                    .ok_or_else(|| {
                        format!("invalid --draft-len {v:?} (expected 0..={MAX_QWEN4_DRAFT_LEN})")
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

    let Some(model_path) = gguf else {
        eprintln!("slipstone bench: --model is required");
        return ExitCode::from(2);
    };

    let t_load = Instant::now();
    let (mut backend, _tot_mem, label) = match open_backend(
        &model_path,
        ctx_size,
        engram_overlay.as_deref(),
        load_mtp,
        cuda_driver.as_deref(),
        false,
    ) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("slipstone bench: {e}");
            return ExitCode::from(2);
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();

    let segs = render_qwen4_single_turn_segments(
        "Write a concise, idiomatic pure-safe Rust function that computes an iterative binary search over a sorted slice.",
        "off",
    );
    let prompt_ids = backend.tokenizer().encode_segments(&segs);

    let eff_draft_len = if load_mtp && backend.has_mtp() {
        draft_len.unwrap_or(DEFAULT_QWEN4_DRAFT_LEN)
    } else {
        0
    };
    let prime_mtp = eff_draft_len > 0;

    let t_pre = Instant::now();
    let (mut next_tok, _) = match backend.prefill_tokens(&prompt_ids, false, prime_mtp) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("slipstone bench: prefill error: {e}");
            return ExitCode::from(1);
        }
    };
    let pre_s = t_pre.elapsed().as_secs_f64().max(1e-6);

    let t_gen = Instant::now();
    let mut generated = 0_usize;
    let mut spec_drafted = 0_usize;
    let mut spec_accepted = 0_usize;
    let sp = backend.tokenizer().special;
    while generated < gen_tokens && backend.pos() < ctx_size {
        if next_tok == sp.im_end || next_tok == sp.endoftext {
            break;
        }
        let round_d = eff_draft_len
            .min(gen_tokens.saturating_sub(generated + 1))
            .min(ctx_size.saturating_sub(backend.pos() + 1));
        if round_d > 0 {
            match backend.step_speculative_greedy(next_tok, round_d, &[sp.im_end, sp.endoftext]) {
                Ok((chunk, drafted, accepted)) => {
                    spec_drafted = spec_drafted.saturating_add(drafted);
                    spec_accepted = spec_accepted.saturating_add(accepted);
                    if let Some((&next_pred, accepted_prefix)) = chunk.split_last() {
                        let mut stopped = false;
                        for &acc in accepted_prefix {
                            if acc == sp.im_end || acc == sp.endoftext {
                                stopped = true;
                                break;
                            }
                            generated += 1;
                            if generated >= gen_tokens {
                                stopped = true;
                                break;
                            }
                        }
                        if stopped {
                            break;
                        }
                        generated += 1;
                        next_tok = next_pred;
                    }
                }
                Err(e) => {
                    eprintln!("slipstone bench: speculative decode error: {e}");
                    return ExitCode::from(1);
                }
            }
        } else {
            match backend.step_token(next_tok, false) {
                Ok((pred, _)) => {
                    generated += 1;
                    next_tok = pred;
                }
                Err(e) => {
                    eprintln!("slipstone bench: decode error: {e}");
                    return ExitCode::from(1);
                }
            }
        }
    }
    let gen_s = t_gen.elapsed().as_secs_f64().max(1e-6);
    let pre_tps = prompt_ids.len() as f64 / pre_s;
    let dec_tps = generated as f64 / gen_s;
    let vram_mib = backend.used_gpu_bytes() as f64 / (1024.0 * 1024.0);
    let accept_rate = if spec_drafted > 0 {
        (spec_accepted as f64) / (spec_drafted as f64)
    } else {
        0.0
    };

    if spec_drafted > 0 {
        println!(
            "Qwen4-35B-A3B bench ({label}): load={load_s:.2}s vram={vram_mib:.1} MiB prefill={} tok ({pre_tps:.1} tok/s) decode={generated} tok ({dec_tps:.1} tok/s) spec={spec_accepted}/{spec_drafted} ({:.1}%)",
            prompt_ids.len(),
            accept_rate * 100.0
        );
    } else {
        println!(
            "Qwen4-35B-A3B bench ({label}): load={load_s:.2}s vram={vram_mib:.1} MiB prefill={} tok ({pre_tps:.1} tok/s) decode={generated} tok ({dec_tps:.1} tok/s)",
            prompt_ids.len()
        );
    }

    if let Some(out_path) = out_json {
        let json = format!(
            "{{\n  \"architecture\": \"qwen4exp\",\n  \"backend\": \"{}\",\n  \"load_s\": {load_s:.4},\n  \"vram_mib\": {vram_mib:.2},\n  \"prompt_tokens\": {},\n  \"prefill_tok_s\": {pre_tps:.2},\n  \"decode_tokens\": {generated},\n  \"decode_tok_s\": {dec_tps:.2},\n  \"speculative\": {},\n  \"draft_len\": {eff_draft_len},\n  \"spec_drafted\": {spec_drafted},\n  \"spec_accepted\": {spec_accepted},\n  \"spec_accept_rate\": {accept_rate:.4}\n}}\n",
            escape_json_str(&label),
            prompt_ids.len(),
            eff_draft_len > 0,
        );
        if let Err(e) = std::fs::write(out_path, json) {
            eprintln!("slipstone bench: write {out_path}: {e}");
            return ExitCode::from(1);
        }
    }
    ExitCode::SUCCESS
}
