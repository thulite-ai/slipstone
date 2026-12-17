//! CLI entry points for `slipstone run`, `slipstone serve`, and `slipstone bench`
//! on **Nanbeige4.3-3B / Thulite 3B** parameter-free looped Transformer GGUFs
//! (`general.architecture == "nanbeige"`) with optional **`DFlash2`** speculative
//! drafters (`--draft-gguf`) on both NVIDIA CUDA and Apple Silicon Metal 4.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::too_many_lines,
    reason = "CLI flag parsing and benchmark formatting over bounded slices"
)]

use std::fs::File;
use std::io::{self, Read as _, Write as _};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use slipstone_engine::Refusal;
use slipstone_engine::inkling2::serve::{
    self as wire, Control, ServeConfig, ServeQueue, ShutdownWatcher, serve_shared_with_embedder,
};
use slipstone_engine::nanbeige::NanbeigeKvQuant;
use slipstone_engine::nanbeige::serve::{NanbeigeBackend, NanbeigeServeModel, NanbeigeServeOpts};
use slipstone_engine::sampling::History;
use slipstone_engine::scan::ScanPolicy;
use slipstone_engine::x402::X402CliBuilder;

use crate::embed_cli::EmbedCoHostBuilder;
use crate::scan_cli;

/// Default context window for `slipstone run` / `bench` on Nanbeige4.3-3B.
const DEFAULT_RUN_CTX: usize = 16_384;

/// Default context window for `slipstone serve` on Nanbeige4.3-3B.
const DEFAULT_SERVE_CTX: usize = 32_768;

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
    draft_path: Option<&Path>,
    ctx_size: usize,
    kv_quant: NanbeigeKvQuant,
    cuda_driver: Option<&Path>,
    compute_fingerprint: bool,
) -> Result<
    (
        slipstone_engine::nanbeige::serve::NanbeigeCudaBackend,
        u64,
        String,
    ),
    String,
> {
    use slipstone_engine::ffi::cuda::Cuda;
    use slipstone_engine::nanbeige::cuda::{DFlash2CudaDrafter, NanbeigeCudaEngine};
    use slipstone_engine::nanbeige::serve::NanbeigeCudaBackend;

    let dpath = cuda_driver.map_or_else(slipstone_engine::loader::driver_path, Path::to_path_buf);
    let cuda = Cuda::load_hardened(&dpath)
        .map_err(|e| format!("hardened CUDA driver open ({}): {e}", dpath.display()))?;
    let dev = cuda.device(0).map_err(|e| format!("CUDA device 0: {e}"))?;
    let dev_name = dev.name().unwrap_or_else(|_| "CUDA GPU".to_owned());
    let total_mem = dev.total_memory().unwrap_or(0) as u64;
    let ctx = dev.context().map_err(|e| format!("CUDA context: {e}"))?;
    let stream = ctx.stream().map_err(|e| format!("CUDA stream: {e}"))?;
    let engine = NanbeigeCudaEngine::load_with_options(
        &ctx,
        model_path,
        ctx_size,
        kv_quant,
        compute_fingerprint,
    )
    .map_err(|e| format!("load Nanbeige CUDA engine: {e}"))?;
    let drafter = match draft_path {
        Some(dp) => Some(
            DFlash2CudaDrafter::load(&ctx, dp, engine.config(), ctx_size)
                .map_err(|e| format!("load DFlash2 CUDA drafter: {e}"))?,
        ),
        None => None,
    };
    Ok((
        NanbeigeCudaBackend {
            engine,
            drafter,
            stream,
        },
        total_mem,
        format!("CUDA ({dev_name})"),
    ))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn open_backend(
    model_path: &Path,
    draft_path: Option<&Path>,
    ctx_size: usize,
    kv_quant: NanbeigeKvQuant,
    _cuda_driver: Option<&Path>,
    compute_fingerprint: bool,
) -> Result<
    (
        slipstone_engine::nanbeige::serve::NanbeigeMetalBackend,
        u64,
        String,
    ),
    String,
> {
    use slipstone_engine::ffi::metal::Device;
    use slipstone_engine::nanbeige::metal::{DFlash2MetalDrafter, NanbeigeMetalEngine};
    use slipstone_engine::nanbeige::serve::NanbeigeMetalBackend;

    let dev = Device::open().map_err(|e| format!("Metal device open: {e}"))?;
    let dev_name = dev.name().unwrap_or_else(|_| "Apple Silicon".to_owned());
    let total_mem = dev.words().map_or(0, |w| w.working_set);
    let engine = NanbeigeMetalEngine::load_with_options(
        dev,
        model_path,
        ctx_size,
        kv_quant,
        compute_fingerprint,
    )
    .map_err(|e| format!("load Nanbeige Metal engine: {e}"))?;
    let drafter = match draft_path {
        Some(dp) => Some(
            DFlash2MetalDrafter::load(engine.device(), dp, engine.config(), ctx_size)
                .map_err(|e| format!("load DFlash2 Metal drafter: {e}"))?,
        ),
        None => None,
    };
    Ok((
        NanbeigeMetalBackend { engine, drafter },
        total_mem,
        format!("Metal 4 ({dev_name})"),
    ))
}

#[cfg(not(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))))]
pub(crate) fn dispatch(
    command: &str,
    _args: &[String],
    _out: Option<&str>,
    _scan_policy: ScanPolicy,
) -> ExitCode {
    eprintln!(
        "slipstone {command}: Nanbeige requires a GPU backend (Linux CUDA or Apple Silicon Metal 4)"
    );
    ExitCode::from(2)
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
pub(crate) fn dispatch(
    command: &str,
    args: &[String],
    out: Option<&str>,
    scan_policy: ScanPolicy,
) -> ExitCode {
    match command {
        "run" => run_cmd(args, scan_policy),
        "serve" => serve_cmd(args, scan_policy),
        "bench" => bench_cmd(args, out, scan_policy),
        "check" => {
            eprintln!(
                "slipstone check: covers Inkling 2 Mini servers; use `slipstone bench` for Nanbeige"
            );
            ExitCode::from(2)
        }
        other => {
            eprintln!("slipstone {other}: unsupported command for Nanbeige model");
            ExitCode::from(2)
        }
    }
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn parse_usize(flag: &str, v: &str) -> Result<usize, String> {
    v.parse::<usize>()
        .map_err(|_| format!("{flag}: invalid integer {v:?}"))
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn parse_u64(flag: &str, v: &str) -> Result<u64, String> {
    v.parse::<u64>()
        .map_err(|_| format!("{flag}: invalid integer {v:?}"))
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn parse_f32(flag: &str, v: &str) -> Result<f32, String> {
    v.parse::<f32>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("{flag}: invalid number {v:?}"))
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn parse_kv_quant(v: &str) -> Result<NanbeigeKvQuant, String> {
    NanbeigeKvQuant::parse(v).map_err(|e| format!("--kv-quant: {e}"))
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn run_cmd(args: &[String], scan_policy: ScanPolicy) -> ExitCode {
    let mut gguf: Option<PathBuf> = None;
    let mut draft_gguf: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut system: Option<String> = None;
    let mut max_tokens: usize = 512;
    let mut think_level = String::from("medium");
    let mut ctx_size: usize = DEFAULT_RUN_CTX;
    let mut kv_quant = NanbeigeKvQuant::F16;
    let mut use_sample = false;
    let mut sampled_draft = false;
    let mut early_loop_draft = false;
    let mut seed: Option<u64> = None;
    let mut deterministic = false;
    let mut cuda_driver: Option<PathBuf> = None;

    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut need = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        let res: Result<(), String> = match a.as_str() {
            "--gguf" | "--model" => need().map(|v| gguf = Some(PathBuf::from(v))),
            "--draft-gguf" => need().map(|v| draft_gguf = Some(PathBuf::from(v))),
            "--prompt" => need().map(|v| prompt = Some(v)),
            "--system" => need().map(|v| system = Some(v)),
            "--max-tokens" => need()
                .and_then(|v| parse_usize("--max-tokens", &v))
                .map(|n| max_tokens = n),
            "--think" => need().map(|v| think_level = v),
            "--ctx-size" => need()
                .and_then(|v| parse_usize("--ctx-size", &v))
                .map(|n| ctx_size = n),
            "--kv-quant" => need()
                .and_then(|v| parse_kv_quant(&v))
                .map(|q| kv_quant = q),
            "--sample" => {
                use_sample = true;
                Ok(())
            }
            "--sampled-draft" => {
                sampled_draft = true;
                Ok(())
            }
            "--early-loop-draft" => {
                early_loop_draft = true;
                Ok(())
            }
            "--seed" => need()
                .and_then(|v| parse_u64("--seed", &v))
                .map(|s| seed = Some(s)),
            "--deterministic" => {
                deterministic = true;
                Ok(())
            }
            "--cuda-driver" => need().map(|v| cuda_driver = Some(PathBuf::from(v))),
            other => Err(format!("unknown flag for Nanbeige run: {other:?}")),
        };
        if let Err(e) = res {
            eprintln!("slipstone run: {e}");
            return ExitCode::from(2);
        }
    }

    let Some(model_path) = gguf else {
        eprintln!("slipstone run: --model <nanbeige.gguf> is required");
        return ExitCode::from(2);
    };
    let Some(prompt_text) = prompt else {
        eprintln!("slipstone run: --prompt \"...\" is required");
        return ExitCode::from(2);
    };
    if ctx_size < 64 {
        eprintln!("slipstone run: --ctx-size must be >= 64");
        return ExitCode::from(2);
    }
    if let Some(ref dp) = draft_gguf
        && let Err(code) = scan_cli::preflight_model(dp, scan_policy)
    {
        return code;
    }

    let enable_thinking = !think_level.eq_ignore_ascii_case("none");
    let t_load = Instant::now();
    let (mut backend, _total_mem, backend_label) = match open_backend(
        &model_path,
        draft_gguf.as_deref(),
        ctx_size,
        kv_quant,
        cuda_driver.as_deref(),
        false,
    ) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("slipstone run: {e}");
            return ExitCode::from(2);
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();
    eprintln!(
        "nanbeige: loaded in {load_s:.2}s via {backend_label} ({} physical x {} loops = {} KV layers, kv={}, {:.2} GiB GPU mem{})",
        backend.config().n_layers,
        backend.config().num_loops,
        backend.config().total_layers(),
        backend.kv_quant().as_str(),
        backend.used_gpu_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        if backend.has_drafter() {
            if sampled_draft {
                ", DFlash2 sampled enabled"
            } else {
                ", DFlash2 enabled"
            }
        } else if early_loop_draft && backend.supports_early_loop_spec() {
            ", early-loop self-spec enabled"
        } else {
            ""
        }
    );

    let prompt_ids =
        backend
            .tokenizer()
            .encode_single_turn(system.as_deref(), &prompt_text, enable_thinking);
    let sampler = if use_sample {
        let d = backend.config().sampling;
        let params = slipstone_engine::gdn::bonsai_sample::SampleParams {
            temp: d.temperature,
            top_p: d.top_p,
            top_k: d.top_k,
            min_p: 0.0,
        };
        slipstone_engine::sampling::SamplingOptions::default()
            .resolve(Some(params), seed.unwrap_or(0x517C_C1B7_2722_0A95))
    } else {
        slipstone_engine::sampling::SamplingOptions::default().resolve(None, 0)
    };
    let plain_greedy = sampler.plain_greedy();
    let use_dflash2 = backend.has_drafter() && !deterministic && (plain_greedy || sampled_draft);
    let use_early_loop = early_loop_draft
        && !use_dflash2
        && !deterministic
        && plain_greedy
        && backend.supports_early_loop_spec();
    let t_prefill = Instant::now();
    let first_greedy = match if use_dflash2 {
        backend.prefill_with_dflash2(&prompt_ids)
    } else {
        backend.prefill(&prompt_ids, deterministic)
    } {
        Ok(tok) => tok,
        Err(e) => {
            eprintln!("slipstone run: prefill failed: {e}");
            return ExitCode::from(2);
        }
    };
    let mut history = History::new(&prompt_ids, &[]);
    let first = if plain_greedy {
        first_greedy
    } else {
        let logits = match backend.read_last_logits() {
            Ok(l) => l,
            Err(e) => {
                eprintln!("slipstone run: read_last_logits failed: {e}");
                return ExitCode::from(2);
            }
        };
        let scores = history.penalize(&sampler, &logits);
        sampler.pick_scores(&scores, backend.pos() as u64)
    };
    let prefill_s = t_prefill.elapsed().as_secs_f64();

    let mut generated = Vec::with_capacity(max_tokens);
    let mut drafted_total = 0_usize;
    let mut accepted_total = 0_usize;
    let mut early_draft: Option<u32> = None;
    let t_decode = Instant::now();

    if max_tokens > 0 && !backend.tokenizer().is_stop(first) {
        generated.push(first);
        history.push(first);
        let mut cur = first;
        while generated.len() < max_tokens && backend.pos() + 1 < backend.ctx_cap() {
            if use_dflash2 && max_tokens - generated.len() >= 2 {
                let step = if plain_greedy {
                    backend.step_dflash2_greedy(cur)
                } else {
                    backend.step_dflash2_sampled(cur, &sampler, &history)
                };
                match step {
                    Ok((toks, nd, na)) => {
                        drafted_total += nd;
                        accepted_total += na;
                        let mut stopped = false;
                        for &t in &toks {
                            if backend.tokenizer().is_stop(t) {
                                stopped = true;
                                break;
                            }
                            generated.push(t);
                            history.push(t);
                            cur = t;
                            if generated.len() >= max_tokens {
                                stopped = true;
                                break;
                            }
                        }
                        if stopped {
                            break;
                        }
                    }
                    Err(e) => {
                        eprintln!("slipstone run: DFlash2 decode failed: {e}");
                        return ExitCode::from(2);
                    }
                }
            } else if use_early_loop && backend.pos() + 2 <= backend.ctx_cap() {
                let draft = match early_draft.take() {
                    Some(d) => d,
                    None => match backend.early_loop_prime(cur) {
                        Ok(d) => d,
                        Err(e) => {
                            eprintln!("slipstone run: early-loop prime failed: {e}");
                            return ExitCode::from(2);
                        }
                    },
                };
                match backend.early_loop_step(draft) {
                    Ok((verified, next_draft, accepted)) => {
                        drafted_total += 1;
                        if accepted {
                            accepted_total += 1;
                            early_draft = Some(next_draft);
                        }
                        if backend.tokenizer().is_stop(verified) {
                            break;
                        }
                        generated.push(verified);
                        history.push(verified);
                        cur = verified;
                    }
                    Err(e) => {
                        eprintln!("slipstone run: early-loop step failed: {e}");
                        return ExitCode::from(2);
                    }
                }
            } else {
                match backend.step_decode(cur) {
                    Ok(t_greedy) => {
                        let t = if plain_greedy {
                            t_greedy
                        } else {
                            let logits = match backend.read_last_logits() {
                                Ok(l) => l,
                                Err(e) => {
                                    eprintln!("slipstone run: read_last_logits failed: {e}");
                                    return ExitCode::from(2);
                                }
                            };
                            let scores = history.penalize(&sampler, &logits);
                            sampler.pick_scores(&scores, backend.pos() as u64)
                        };
                        if backend.tokenizer().is_stop(t) {
                            break;
                        }
                        generated.push(t);
                        history.push(t);
                        cur = t;
                    }
                    Err(e) => {
                        eprintln!("slipstone run: decode failed: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
        }
    }
    let decode_s = t_decode.elapsed().as_secs_f64();
    let full = backend.tokenizer().decode(&generated, true);

    // Split `<think>...</think>` onto stderr so stdout gets the clean answer.
    if enable_thinking && let Some((think, answer)) = full.split_once("</think>") {
        let think_clean = think.trim();
        if !think_clean.is_empty() {
            eprintln!("[thinking]\n{think_clean}\n[/thinking]");
        }
        println!("{}", answer.trim_start());
    } else {
        println!("{full}");
    }

    let prefill_tps = prompt_ids.len() as f64 / prefill_s.max(1e-9);
    let decode_toks = generated.len().saturating_sub(1);
    let decode_tps = if decode_toks > 0 {
        decode_toks as f64 / decode_s.max(1e-9)
    } else {
        0.0
    };
    if drafted_total > 0 {
        let spec_label = if use_dflash2 { "DFlash2" } else { "early-loop" };
        eprintln!(
            "timings: prompt={} tok ({prefill_tps:.1} tok/s), generated={} tok ({decode_tps:.1} tok/s), {spec_label} accepted={accepted_total}/{drafted_total} ({:.1}%)",
            prompt_ids.len(),
            generated.len(),
            100.0 * accepted_total as f64 / drafted_total as f64
        );
    } else {
        eprintln!(
            "timings: prompt={} tok ({prefill_tps:.1} tok/s), generated={} tok ({decode_tps:.1} tok/s)",
            prompt_ids.len(),
            generated.len()
        );
    }
    ExitCode::SUCCESS
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn serve_cmd(args: &[String], scan_policy: ScanPolicy) -> ExitCode {
    let mut gguf: Option<PathBuf> = None;
    let mut draft_gguf: Option<PathBuf> = None;
    let mut listen_str = String::from("127.0.0.1:8080");
    let mut allow_remote = false;
    let mut api_key: Option<String> = None;
    let mut alias = String::from("nanbeige4.3-3b");
    let mut ctx_size: usize = DEFAULT_SERVE_CTX;
    let mut kv_quant = NanbeigeKvQuant::F16;
    let mut max_output_tokens: Option<usize> = None;
    let mut thinking_cap: Option<usize> = Some(14_336);
    let mut use_recommended_sample = false;
    let mut sampled_draft = false;
    let mut early_loop_draft = false;
    let mut presence_penalty: f32 = 0.0;
    let mut seed: Option<u64> = None;
    let mut prefix_slots: usize = 4;
    let mut prefix_ram_mib: usize = 1024;
    let mut public_system_cache = false;
    let mut prefix_timing_floor_ms: u64 = 0;
    let mut deterministic = false;
    let mut max_queue: usize = 8;
    let mut queue_timeout = Duration::from_secs(60);
    let mut max_sessions: usize = 0;
    let mut soft_reset_watermark: usize = 0;
    let mut soft_reset_keep_tail: usize = 0;
    let mut adapter_dir: Option<PathBuf> = None;
    let mut max_adapters: usize = slipstone_engine::lora::DEFAULT_MAX_ADAPTERS;
    let mut stdin_shutdown = false;
    let mut cuda_driver: Option<PathBuf> = None;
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
            "--draft-gguf" => need().map(|v| draft_gguf = Some(PathBuf::from(v))),
            "--listen" | "--bind" => need().map(|v| listen_str = v),
            "--allow-remote" => {
                allow_remote = true;
                Ok(())
            }
            "--api-key" => need().map(|v| api_key = Some(v)),
            "--alias" => need().map(|v| alias = v),
            "--ctx-size" => need()
                .and_then(|v| parse_usize("--ctx-size", &v))
                .map(|n| ctx_size = n),
            "--kv-quant" => need()
                .and_then(|v| parse_kv_quant(&v))
                .map(|q| kv_quant = q),
            "--max-output-tokens" => need()
                .and_then(|v| parse_usize("--max-output-tokens", &v))
                .map(|n| max_output_tokens = Some(n)),
            "--thinking-cap" => need()
                .and_then(|v| parse_usize("--thinking-cap", &v))
                .map(|n| thinking_cap = if n == 0 { None } else { Some(n) }),
            "--sample" => {
                use_recommended_sample = true;
                Ok(())
            }
            "--sampled-draft" => {
                sampled_draft = true;
                Ok(())
            }
            "--early-loop-draft" => {
                early_loop_draft = true;
                Ok(())
            }
            "--presence-penalty" => need()
                .and_then(|v| parse_f32("--presence-penalty", &v))
                .and_then(|p| {
                    if (-2.0..=2.0).contains(&p) {
                        Ok(p)
                    } else {
                        Err("--presence-penalty must be in -2.0..=2.0".to_owned())
                    }
                })
                .map(|p| presence_penalty = p),
            "--seed" => need()
                .and_then(|v| parse_u64("--seed", &v))
                .map(|s| seed = Some(s)),
            "--prefix-slots" => need()
                .and_then(|v| parse_usize("--prefix-slots", &v))
                .map(|n| prefix_slots = n),
            "--prefix-ram-mib" => need()
                .and_then(|v| parse_usize("--prefix-ram-mib", &v))
                .map(|n| prefix_ram_mib = n),
            "--public-system-cache" => {
                public_system_cache = true;
                Ok(())
            }
            "--prefix-timing-floor-ms" => need()
                .and_then(|v| parse_u64("--prefix-timing-floor-ms", &v))
                .and_then(|ms| {
                    if ms <= 60_000 {
                        Ok(ms)
                    } else {
                        Err("--prefix-timing-floor-ms must be 0..=60000".to_owned())
                    }
                })
                .map(|ms| prefix_timing_floor_ms = ms),
            "--deterministic" => {
                deterministic = true;
                Ok(())
            }
            "--max-queue" => need()
                .and_then(|v| parse_usize("--max-queue", &v))
                .and_then(|n| {
                    if n <= 32 {
                        Ok(n)
                    } else {
                        Err("--max-queue must be 0..=32".to_owned())
                    }
                })
                .map(|n| max_queue = n),
            "--queue-timeout-s" => need()
                .and_then(|v| parse_u64("--queue-timeout-s", &v))
                .and_then(|s| {
                    if (1..=3600).contains(&s) {
                        Ok(s)
                    } else {
                        Err("--queue-timeout-s must be 1..=3600".to_owned())
                    }
                })
                .map(|s| queue_timeout = Duration::from_secs(s)),
            "--max-sessions" => need()
                .and_then(|v| parse_usize("--max-sessions", &v))
                .and_then(|n| {
                    if n <= 256 {
                        Ok(n)
                    } else {
                        Err("--max-sessions must be 0..=256".to_owned())
                    }
                })
                .map(|n| max_sessions = n),
            "--soft-reset-watermark" => need()
                .and_then(|v| parse_usize("--soft-reset-watermark", &v))
                .map(|n| soft_reset_watermark = n),
            "--soft-reset-keep-tail" => need()
                .and_then(|v| parse_usize("--soft-reset-keep-tail", &v))
                .map(|n| soft_reset_keep_tail = n),
            "--adapter-dir" => need().and_then(|v| {
                if v.is_empty() {
                    Err("--adapter-dir: empty path".to_owned())
                } else {
                    adapter_dir = Some(PathBuf::from(v));
                    Ok(())
                }
            }),
            "--max-adapters" => need()
                .and_then(|v| slipstone_engine::lora::parse_max_adapters(&v))
                .map(|n| max_adapters = n),
            "--stdin-shutdown" => {
                stdin_shutdown = true;
                Ok(())
            }
            "--cuda-driver" => need().map(|v| cuda_driver = Some(PathBuf::from(v))),
            other => Err(format!("unknown flag for Nanbeige serve: {other:?}")),
        };
        if let Err(e) = res {
            eprintln!("slipstone serve: {e}");
            return ExitCode::from(2);
        }
    }

    let Some(model_path) = gguf else {
        eprintln!("slipstone serve: --model <nanbeige.gguf> is required");
        return ExitCode::from(2);
    };
    if ctx_size < 64 {
        eprintln!("slipstone serve: --ctx-size must be >= 64");
        return ExitCode::from(2);
    }
    let max_output_tokens = match max_output_tokens {
        Some(n) if n == 0 || n > ctx_size => {
            eprintln!("slipstone serve: --max-output-tokens must be 1..={ctx_size}");
            return ExitCode::from(2);
        }
        Some(n) => n,
        None => 8192_usize.min(ctx_size),
    };
    if let Err(e) = wire::validate_soft_reset(
        soft_reset_watermark,
        soft_reset_keep_tail,
        ctx_size,
        max_sessions,
        false,
    ) {
        eprintln!("slipstone serve: {e}");
        return ExitCode::from(2);
    }
    if let Some(ref dp) = draft_gguf
        && let Err(code) = scan_cli::preflight_model(dp, scan_policy)
    {
        return code;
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
    let adapter_store = match adapter_dir.clone() {
        Some(dir) => match slipstone_engine::lora::LoraAdapterStore::open(dir, max_adapters) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("slipstone serve: --adapter-dir: {e}");
                return ExitCode::from(2);
            }
        },
        None => None,
    };

    let t_load = Instant::now();
    let (backend, total_gpu_bytes, backend_label) = match open_backend(
        &model_path,
        draft_gguf.as_deref(),
        ctx_size,
        kv_quant,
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
    let base_digest = backend.model_fingerprint();

    let rec_sample = if use_recommended_sample {
        let d = backend.config().sampling;
        Some(slipstone_engine::gdn::bonsai_sample::SampleParams {
            temp: d.temperature,
            top_p: d.top_p,
            top_k: d.top_k,
            min_p: 0.0,
        })
    } else {
        None
    };

    let opts = NanbeigeServeOpts {
        thinking_cap,
        prefix_slots,
        prefix_ram_mib,
        public_system_cache,
        deterministic,
        sample: rec_sample,
        presence_penalty,
        seed,
        base_digest,
        total_gpu_bytes,
        adapter_dir,
        max_adapters,
        sampled_draft,
        early_loop_draft,
    };

    let mut cfg = ServeConfig {
        alias: alias.clone(),
        ctx_size,
        max_output_tokens,
        speculative: (backend.has_drafter()
            || (early_loop_draft && backend.supports_early_loop_spec()))
            && !deterministic,
        api_key: resolved_key,
        max_queue,
        queue_timeout,
        max_sessions,
        soft_reset_watermark,
        soft_reset_keep_tail,
        public_system_cache,
        prefix_timing_floor_ms,
        deterministic,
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

    let listener = match TcpListener::bind(listen) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("slipstone serve: bind {listen}: {e}");
            return ExitCode::from(2);
        }
    };
    let bound = listener.local_addr().unwrap_or(listen);
    eprintln!(
        "slipstone {} Nanbeige server listening on http://{bound} (alias={alias}, ctx={ctx_size}, kv={}, backend={backend_label}, loaded={load_s:.2}s{})",
        env!("CARGO_PKG_VERSION"),
        backend.kv_quant().as_str(),
        if backend.has_drafter() {
            if sampled_draft {
                ", DFlash2=sampled"
            } else {
                ", DFlash2=on"
            }
        } else if early_loop_draft && backend.supports_early_loop_spec() {
            ", early-loop=on"
        } else {
            ""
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
    let mut model = NanbeigeServeModel::with_adapter_store(backend, opts, adapter_store);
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
fn bench_cmd(args: &[String], out_json: Option<&str>, scan_policy: ScanPolicy) -> ExitCode {
    let mut gguf: Option<PathBuf> = None;
    let mut draft_gguf: Option<PathBuf> = None;
    let mut ctx_size: usize = 4096;
    let mut kv_quant = NanbeigeKvQuant::F16;
    let mut sampled_draft = false;
    let mut early_loop_draft = false;
    let mut max_tokens: usize = 128;
    let mut cuda_driver: Option<PathBuf> = None;
    let mut out_path = out_json.map(PathBuf::from);

    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut need = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        let res: Result<(), String> = match a.as_str() {
            "--gguf" | "--model" => need().map(|v| gguf = Some(PathBuf::from(v))),
            "--draft-gguf" => need().map(|v| draft_gguf = Some(PathBuf::from(v))),
            "--ctx-size" => need()
                .and_then(|v| parse_usize("--ctx-size", &v))
                .map(|n| ctx_size = n),
            "--kv-quant" => need()
                .and_then(|v| parse_kv_quant(&v))
                .map(|q| kv_quant = q),
            "--sampled-draft" => {
                sampled_draft = true;
                Ok(())
            }
            "--early-loop-draft" => {
                early_loop_draft = true;
                Ok(())
            }
            "--max-tokens" => need()
                .and_then(|v| parse_usize("--max-tokens", &v))
                .map(|n| max_tokens = n),
            "--out" => need().map(|v| out_path = Some(PathBuf::from(v))),
            "--cuda-driver" => need().map(|v| cuda_driver = Some(PathBuf::from(v))),
            other => Err(format!("unknown flag for Nanbeige bench: {other:?}")),
        };
        if let Err(e) = res {
            eprintln!("slipstone bench: {e}");
            return ExitCode::from(2);
        }
    }

    let Some(model_path) = gguf else {
        eprintln!("slipstone bench: --model <nanbeige.gguf> is required");
        return ExitCode::from(2);
    };
    if ctx_size < 64 {
        eprintln!("slipstone bench: --ctx-size must be >= 64");
        return ExitCode::from(2);
    }
    if max_tokens == 0 {
        eprintln!("slipstone bench: --max-tokens must be >= 1");
        return ExitCode::from(2);
    }
    if let Some(ref dp) = draft_gguf
        && let Err(code) = scan_cli::preflight_model(dp, scan_policy)
    {
        return code;
    }

    let t_load = Instant::now();
    let (mut backend, _total_mem, backend_label) = match open_backend(
        &model_path,
        draft_gguf.as_deref(),
        ctx_size,
        kv_quant,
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

    let prompt_ids = backend.tokenizer().encode_single_turn(
        None,
        "Write a short Rust function to compute fibonacci.",
        false,
    );

    // 1. Standalone prefill + decode
    let tp0 = Instant::now();
    let first = match backend.prefill(&prompt_ids, false) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("slipstone bench: prefill failed: {e}");
            return ExitCode::from(2);
        }
    };
    let prefill_s = tp0.elapsed().as_secs_f64();
    let mut standalone = vec![first];
    let td0 = Instant::now();
    let mut cur = first;
    for _ in 1..max_tokens {
        if backend.pos() + 1 >= backend.ctx_cap() {
            break;
        }
        match backend.step_decode(cur) {
            Ok(t) => {
                standalone.push(t);
                cur = t;
                if backend.tokenizer().is_stop(t) {
                    break;
                }
            }
            Err(e) => {
                eprintln!("slipstone bench: decode failed: {e}");
                return ExitCode::from(2);
            }
        }
    }
    let decode_s = td0.elapsed().as_secs_f64();
    let prefill_tps = prompt_ids.len() as f64 / prefill_s.max(1e-9);
    let standalone_tps = (standalone.len().saturating_sub(1)) as f64 / decode_s.max(1e-9);

    // 2. Lossless KV snapshot parity check
    backend.reset();
    let snap_ok = (|| -> Result<bool, Refusal> {
        let Some((&last_tok, prefix)) = prompt_ids.split_last() else {
            return Ok(false);
        };
        let _ = backend.prefill(prefix, false)?;
        let snap = backend.export_kv_snapshot()?;
        backend.reset();
        backend.import_kv_snapshot(&snap)?;
        let next = backend.step_decode(last_tok)?;
        Ok(next == first)
    })()
    .unwrap_or(false);

    // 3. Optional DFlash2 lossless parity & throughput check
    let mut dflash2_tps = 0.0_f64;
    let mut dflash2_accept_pct = 0.0_f64;
    let mut dflash2_exact = true;
    if backend.has_drafter() {
        backend.reset();
        let d_first = match backend.prefill_with_dflash2(&prompt_ids) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("slipstone bench: DFlash2 prefill failed: {e}");
                return ExitCode::from(2);
            }
        };
        if d_first != first {
            dflash2_exact = false;
        }
        let mut spec = vec![d_first];
        let mut anchor = d_first;
        let mut drafted = 0_usize;
        let mut accepted = 0_usize;
        let ts0 = Instant::now();
        while spec.len() < standalone.len() {
            match backend.step_dflash2_greedy(anchor) {
                Ok((emitted, nd, na)) => {
                    drafted += nd;
                    accepted += na;
                    let mut stop = false;
                    for &t in &emitted {
                        spec.push(t);
                        anchor = t;
                        if backend.tokenizer().is_stop(t) || spec.len() >= standalone.len() {
                            stop = true;
                            break;
                        }
                    }
                    if stop {
                        break;
                    }
                }
                Err(e) => {
                    eprintln!("slipstone bench: DFlash2 decode failed: {e}");
                    return ExitCode::from(2);
                }
            }
        }
        let spec_s = ts0.elapsed().as_secs_f64();
        dflash2_tps = (spec.len().saturating_sub(1)) as f64 / spec_s.max(1e-9);
        dflash2_accept_pct = if drafted > 0 {
            100.0 * accepted as f64 / drafted as f64
        } else {
            0.0
        };
        if spec.get(..standalone.len()) != Some(standalone.as_slice()) {
            dflash2_exact = false;
        }
    }

    // 4. Optional sampled DFlash2 (Leviathan/Chen) throughput & acceptance check
    let mut dflash2_sampled_tps = 0.0_f64;
    let mut dflash2_sampled_accept_pct = 0.0_f64;
    if backend.has_drafter() && sampled_draft {
        let d = backend.config().sampling;
        let params = slipstone_engine::gdn::bonsai_sample::SampleParams {
            temp: d.temperature.max(0.6),
            top_p: d.top_p,
            top_k: d.top_k,
            min_p: 0.0,
        };
        let sampler = slipstone_engine::sampling::SamplingOptions::default()
            .resolve(Some(params), 0x0000_0000_0000_002A);
        backend.reset();
        let _ = match backend.prefill_with_dflash2(&prompt_ids) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("slipstone bench: DFlash2 sampled prefill failed: {e}");
                return ExitCode::from(2);
            }
        };
        let mut hist = History::new(&prompt_ids, &[]);
        let first_logits = match backend.read_last_logits() {
            Ok(l) => l,
            Err(e) => {
                eprintln!("slipstone bench: read_last_logits failed: {e}");
                return ExitCode::from(2);
            }
        };
        let scores = hist.penalize(&sampler, &first_logits);
        let first_s = sampler.pick_scores(&scores, backend.pos() as u64);
        let mut s_toks = vec![first_s];
        hist.push(first_s);
        let mut anchor = first_s;
        let mut drafted = 0_usize;
        let mut accepted = 0_usize;
        let ts0 = Instant::now();
        while s_toks.len() < max_tokens && backend.pos() + 1 < backend.ctx_cap() {
            match backend.step_dflash2_sampled(anchor, &sampler, &hist) {
                Ok((emitted, nd, na)) => {
                    drafted += nd;
                    accepted += na;
                    let mut stop = false;
                    for &t in &emitted {
                        s_toks.push(t);
                        hist.push(t);
                        anchor = t;
                        if backend.tokenizer().is_stop(t) || s_toks.len() >= max_tokens {
                            stop = true;
                            break;
                        }
                    }
                    if stop {
                        break;
                    }
                }
                Err(e) => {
                    eprintln!("slipstone bench: DFlash2 sampled decode failed: {e}");
                    return ExitCode::from(2);
                }
            }
        }
        let spec_s = ts0.elapsed().as_secs_f64();
        dflash2_sampled_tps = (s_toks.len().saturating_sub(1)) as f64 / spec_s.max(1e-9);
        dflash2_sampled_accept_pct = if drafted > 0 {
            100.0 * accepted as f64 / drafted as f64
        } else {
            0.0
        };
    }

    // 5. Optional zero-weight pipelined early-loop self-speculation parity & throughput check
    let mut early_loop_tps = 0.0_f64;
    let mut early_loop_accept_pct = 0.0_f64;
    let mut early_loop_exact = true;
    let run_early_loop = early_loop_draft && backend.supports_early_loop_spec();
    if run_early_loop {
        // Warm up CUDA graphs once before timing steady-state throughput.
        backend.reset();
        let w_first = match backend.prefill(&prompt_ids, false) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("slipstone bench: early-loop warmup prefill failed: {e}");
                return ExitCode::from(2);
            }
        };
        if backend.pos() + 2 <= backend.ctx_cap()
            && let Ok(w_draft) = backend.early_loop_prime(w_first)
        {
            let _ = backend.early_loop_step(w_draft);
        }

        backend.reset();
        let e_first = match backend.prefill(&prompt_ids, false) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("slipstone bench: early-loop prefill failed: {e}");
                return ExitCode::from(2);
            }
        };
        if e_first != first {
            early_loop_exact = false;
        }
        let mut e_toks = vec![e_first];
        let mut drafted = 0_usize;
        let mut accepted = 0_usize;
        let te0 = Instant::now();
        let mut cur_tok = e_first;
        let mut draft_opt: Option<u32> = None;
        while e_toks.len() < standalone.len() && backend.pos() + 2 <= backend.ctx_cap() {
            let draft = match draft_opt.take() {
                Some(d) => d,
                None => match backend.early_loop_prime(cur_tok) {
                    Ok(d) => d,
                    Err(e) => {
                        eprintln!("slipstone bench: early-loop prime failed: {e}");
                        return ExitCode::from(2);
                    }
                },
            };
            match backend.early_loop_step(draft) {
                Ok((verified, next_draft, ok)) => {
                    drafted += 1;
                    if ok {
                        accepted += 1;
                        draft_opt = Some(next_draft);
                    }
                    e_toks.push(verified);
                    cur_tok = verified;
                    if backend.tokenizer().is_stop(verified) {
                        break;
                    }
                }
                Err(e) => {
                    eprintln!("slipstone bench: early-loop step failed: {e}");
                    return ExitCode::from(2);
                }
            }
        }
        let early_s = te0.elapsed().as_secs_f64();
        early_loop_tps = (e_toks.len().saturating_sub(1)) as f64 / early_s.max(1e-9);
        early_loop_accept_pct = if drafted > 0 {
            100.0 * accepted as f64 / drafted as f64
        } else {
            0.0
        };
        if e_toks != standalone {
            early_loop_exact = false;
        }
    }

    let all_ok = snap_ok && dflash2_exact && early_loop_exact;
    println!("| Metric | Value |");
    println!("| --- | --- |");
    println!("| Backend | {backend_label} |");
    println!(
        "| Architecture | nanbeige ({} x {} loops = {} KV layers) |",
        backend.config().n_layers,
        backend.config().num_loops,
        backend.config().total_layers()
    );
    println!("| KV cache | {} |", backend.kv_quant().as_str());
    println!("| Load time | {load_s:.2} s |");
    println!(
        "| GPU memory | {:.2} GiB |",
        backend.used_gpu_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "| Prefill | {prefill_tps:.1} tok/s ({} tok) |",
        prompt_ids.len()
    );
    println!(
        "| Standalone decode | {standalone_tps:.1} tok/s ({} tok) |",
        standalone.len()
    );
    println!(
        "| KV snapshot parity | {} |",
        if snap_ok { "PASS" } else { "FAIL" }
    );
    if backend.has_drafter() {
        println!(
            "| DFlash2 decode | {dflash2_tps:.1} tok/s ({:.2}x, accept {dflash2_accept_pct:.1}%) |",
            dflash2_tps / standalone_tps.max(1e-9)
        );
        println!(
            "| DFlash2 lossless parity | {} |",
            if dflash2_exact { "PASS" } else { "FAIL" }
        );
        if sampled_draft {
            println!(
                "| DFlash2 sampled decode | {dflash2_sampled_tps:.1} tok/s ({:.2}x, accept {dflash2_sampled_accept_pct:.1}%) |",
                dflash2_sampled_tps / standalone_tps.max(1e-9)
            );
        }
    }
    if run_early_loop {
        println!(
            "| Early-loop self-spec | {early_loop_tps:.1} tok/s ({:.2}x, accept {early_loop_accept_pct:.1}%) |",
            early_loop_tps / standalone_tps.max(1e-9)
        );
        println!(
            "| Early-loop lossless parity | {} |",
            if early_loop_exact { "PASS" } else { "FAIL" }
        );
    }

    if let Some(ref p) = out_path {
        let escaped_backend = escape_json_str(&backend_label);
        let kv_str = backend.kv_quant().as_str();
        let json = format!(
            "{{\n  \"backend\": \"{escaped_backend}\",\n  \"kv_quant\": \"{kv_str}\",\n  \"load_s\": {load_s:.4},\n  \"gpu_bytes\": {},\n  \"prefill_tok_s\": {prefill_tps:.2},\n  \"standalone_decode_tok_s\": {standalone_tps:.2},\n  \"kv_snapshot_parity\": {snap_ok},\n  \"dflash2_enabled\": {},\n  \"dflash2_decode_tok_s\": {dflash2_tps:.2},\n  \"dflash2_accept_pct\": {dflash2_accept_pct:.2},\n  \"dflash2_lossless_parity\": {dflash2_exact},\n  \"dflash2_sampled_enabled\": {},\n  \"dflash2_sampled_decode_tok_s\": {dflash2_sampled_tps:.2},\n  \"dflash2_sampled_accept_pct\": {dflash2_sampled_accept_pct:.2},\n  \"early_loop_enabled\": {run_early_loop},\n  \"early_loop_decode_tok_s\": {early_loop_tps:.2},\n  \"early_loop_accept_pct\": {early_loop_accept_pct:.2},\n  \"early_loop_lossless_parity\": {early_loop_exact},\n  \"pass\": {all_ok}\n}}\n",
            backend.used_gpu_bytes(),
            backend.has_drafter(),
            backend.has_drafter() && sampled_draft
        );
        if let Err(e) = File::create(p).and_then(|mut f| f.write_all(json.as_bytes())) {
            eprintln!("slipstone bench: write {}: {e}", p.display());
            return ExitCode::from(2);
        }
    }

    if all_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
