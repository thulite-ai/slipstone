//! Apple Silicon Metal 4 CLI runner (`run`, `bench`, `serve`) for
//! **Ternary-Bonsai-2.5-27B** (`PTQ1_0` GGUF).
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::print_stderr,
    clippy::print_stdout,
    clippy::too_many_lines,
    reason = "CLI argument parsing, progress display, and streaming output"
)]

use std::io::{self, BufRead as _, Write as _};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use slipstone_engine::Refusal;
use slipstone_engine::ffi::metal::Device;
use slipstone_engine::gdn::bonsai_metal::{BonsaiMetalEngine, BonsaiMetalServeModel};
use slipstone_engine::gdn::bonsai_sample::SampleParams;
use slipstone_engine::gdn::bonsai_serve::BonsaiServeOpts;
use slipstone_engine::gdn::bonsai_tok::BonsaiTokenizer;
use slipstone_engine::inkling2::serve::{self as wire, Control, ServeConfig};
use slipstone_engine::sampling::{History, SamplingOptions};
use slipstone_text::renderers::PromptSegment;

const USAGE_RUN: &str = "slipstone run --model <gguf> --prompt \"...\" [--system \"...\"] [--think none|low|medium|high|xhigh] [--max-tokens 8192] [--ctx-size 32768] [--sample] [--seed N]";
const USAGE_BENCH: &str =
    "slipstone bench --model <gguf> [--ctx-size 32768] [--max-tokens 64] [--out <json>]";
const USAGE_SERVE: &str = "slipstone serve --model <gguf> [--bind 127.0.0.1:8080] [--allow-remote] [--api-key <key>] [--alias bonsai-2.5-27b] [--ctx-size 65536] [--max-output-tokens 24576] [--thinking-cap 14336] [--sample] [--seed N] [--system-suffix \"...\"] [--prefix-slots 4] [--max-queue 8] [--queue-timeout-s 60] [--max-sessions 0] [--stdin-shutdown]";

struct RunOpts {
    gguf: PathBuf,
    prompt: String,
    system: Option<String>,
    think: String,
    max_tokens: usize,
    ctx_size: usize,
    sample: Option<SampleParams>,
    seed: Option<u64>,
}

struct BenchOpts {
    gguf: PathBuf,
    ctx_size: usize,
    max_tokens: usize,
    out: Option<String>,
}

#[derive(Debug)]
struct ServerOpts {
    gguf: PathBuf,
    alias: String,
    listen: SocketAddr,
    api_key: Option<String>,
    ctx_size: usize,
    max_output_tokens: usize,
    stdin_shutdown: bool,
    max_queue: usize,
    queue_timeout: Duration,
    max_sessions: usize,
    serve: BonsaiServeOpts,
}

fn parse_run(args: &[String]) -> Result<RunOpts, String> {
    let mut gguf: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut system: Option<String> = None;
    let mut think = "medium".to_owned();
    let mut max_tokens = 8_192_usize;
    let mut ctx_size = 32_768_usize;
    let mut sample: Option<SampleParams> = None;
    let mut seed: Option<u64> = None;
    let mut i = 0_usize;
    while i < args.len() {
        let flag = args.get(i).map_or("", String::as_str);
        let next = || -> Result<&str, String> {
            args.get(i + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("{flag}: needs a value"))
        };
        match flag {
            "--gguf" | "--checkpoint" => {
                gguf = Some(PathBuf::from(next()?));
                i += 2;
            }
            "--prompt" => {
                prompt = Some(next()?.to_owned());
                i += 2;
            }
            "--system" => {
                system = Some(next()?.to_owned());
                i += 2;
            }
            "--think" => {
                next()?.clone_into(&mut think);
                i += 2;
            }
            "--max-tokens" => {
                max_tokens = next()?
                    .parse()
                    .map_err(|_| "--max-tokens: integer".to_owned())?;
                i += 2;
            }
            "--ctx-size" => {
                ctx_size = next()?
                    .parse()
                    .map_err(|_| "--ctx-size: integer".to_owned())?;
                i += 2;
            }
            "--sample" => {
                sample.get_or_insert(SampleParams::MODEL);
                i += 1;
            }
            "--seed" => {
                seed = Some(next()?.parse().map_err(|_| "--seed: integer".to_owned())?);
                i += 2;
            }
            other => return Err(format!("unknown option {other:?}")),
        }
    }
    Ok(RunOpts {
        gguf: gguf.ok_or_else(|| "missing --model <gguf>".to_owned())?,
        prompt: prompt.ok_or_else(|| "missing --prompt \"...\"".to_owned())?,
        system,
        think,
        max_tokens,
        ctx_size,
        sample,
        seed,
    })
}

fn parse_bench(args: &[String]) -> Result<BenchOpts, String> {
    let mut gguf: Option<PathBuf> = None;
    let mut ctx_size = 32_768_usize;
    let mut max_tokens = 64_usize;
    let mut out: Option<String> = None;
    let mut i = 0_usize;
    while i < args.len() {
        let flag = args.get(i).map_or("", String::as_str);
        let next = || -> Result<&str, String> {
            args.get(i + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("{flag}: needs a value"))
        };
        match flag {
            "--gguf" | "--checkpoint" => {
                gguf = Some(PathBuf::from(next()?));
                i += 2;
            }
            "--ctx-size" => {
                ctx_size = next()?
                    .parse()
                    .map_err(|_| "--ctx-size: integer".to_owned())?;
                i += 2;
            }
            "--max-tokens" => {
                max_tokens = next()?
                    .parse()
                    .map_err(|_| "--max-tokens: integer".to_owned())?;
                i += 2;
            }
            "--out" => {
                out = Some(next()?.to_owned());
                i += 2;
            }
            other => return Err(format!("unknown option {other:?}")),
        }
    }
    Ok(BenchOpts {
        gguf: gguf.ok_or_else(|| "missing --model <gguf>".to_owned())?,
        ctx_size,
        max_tokens,
        out,
    })
}

fn parse_serve(args: &[String], env_key: Option<&std::ffi::OsStr>) -> Result<ServerOpts, String> {
    let mut gguf: Option<PathBuf> = None;
    let mut alias: Option<String> = None;
    let mut listen = "127.0.0.1:8080".to_owned();
    let mut allow_remote = false;
    let mut api_key = None;
    let mut ctx_size = 65_536_usize;
    let mut max_output_tokens = 24_576_usize;
    let mut stdin_shutdown = false;
    let mut max_queue = wire::DEFAULT_MAX_QUEUE;
    let mut queue_timeout = wire::DEFAULT_QUEUE_TIMEOUT;
    let mut max_sessions = 0_usize;
    let mut serve = BonsaiServeOpts::default();
    let mut i = 0_usize;
    while i < args.len() {
        let flag = args.get(i).map_or("", String::as_str);
        let next = || -> Result<&str, String> {
            args.get(i + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("{flag}: needs a value"))
        };
        match flag {
            "--gguf" | "--checkpoint" => {
                gguf = Some(PathBuf::from(next()?));
                i += 2;
            }
            "--alias" => {
                alias = Some(next()?.to_owned());
                i += 2;
            }
            "--listen" => {
                next()?.clone_into(&mut listen);
                i += 2;
            }
            "--allow-remote" => {
                allow_remote = true;
                i += 1;
            }
            "--api-key" => {
                api_key = Some(wire::api_key(next()?)?);
                i += 2;
            }
            "--ctx-size" => {
                ctx_size = next()?
                    .parse()
                    .map_err(|_| "--ctx-size: integer".to_owned())?;
                i += 2;
            }
            "--max-output-tokens" => {
                max_output_tokens = next()?
                    .parse()
                    .map_err(|_| "--max-output-tokens: integer".to_owned())?;
                i += 2;
            }
            "--thinking-cap" => {
                let v: usize = next()?
                    .parse()
                    .map_err(|_| "--thinking-cap: integer".to_owned())?;
                serve.thinking_cap = if v == 0 { None } else { Some(v) };
                i += 2;
            }
            "--system-suffix" => {
                serve.system_suffix = Some(next()?.to_owned());
                i += 2;
            }
            "--prefix-slots" => {
                serve.prefix_slots = next()?
                    .parse()
                    .map_err(|_| "--prefix-slots: integer".to_owned())?;
                i += 2;
            }
            "--prefix-ram-mib" => {
                serve.prefix_ram_mib = next()?
                    .parse()
                    .map_err(|_| "--prefix-ram-mib: integer".to_owned())?;
                i += 2;
            }
            "--plain-reply" => {
                serve.plain_reply = true;
                i += 1;
            }
            "--sample" => {
                serve.sample.get_or_insert(SampleParams::MODEL);
                i += 1;
            }
            "--temp" => {
                serve.sample.get_or_insert(SampleParams::MODEL).temp =
                    next()?.parse().map_err(|_| "--temp: number".to_owned())?;
                i += 2;
            }
            "--top-k" => {
                serve.sample.get_or_insert(SampleParams::MODEL).top_k =
                    next()?.parse().map_err(|_| "--top-k: integer".to_owned())?;
                i += 2;
            }
            "--top-p" => {
                serve.sample.get_or_insert(SampleParams::MODEL).top_p =
                    next()?.parse().map_err(|_| "--top-p: number".to_owned())?;
                i += 2;
            }
            "--min-p" => {
                serve.sample.get_or_insert(SampleParams::MODEL).min_p =
                    next()?.parse().map_err(|_| "--min-p: number".to_owned())?;
                i += 2;
            }
            "--seed" => {
                serve.seed = Some(next()?.parse().map_err(|_| "--seed: integer".to_owned())?);
                i += 2;
            }
            "--greedy-answer" => {
                serve.greedy_answer = true;
                i += 1;
            }
            "--no-effort-note" => {
                serve.effort_note = false;
                i += 1;
            }
            "--max-queue" => {
                max_queue = wire::parse_max_queue(next()?)?;
                i += 2;
            }
            "--queue-timeout-s" => {
                queue_timeout = wire::parse_queue_timeout(next()?)?;
                i += 2;
            }
            "--max-sessions" => {
                max_sessions = wire::parse_max_sessions(next()?)?;
                i += 2;
            }
            "--stdin-shutdown" => {
                stdin_shutdown = true;
                i += 1;
            }
            other => return Err(format!("unknown option {other:?}")),
        }
    }
    let gguf = gguf.ok_or_else(|| "missing --model <gguf>".to_owned())?;
    let alias = alias.unwrap_or_else(|| "bonsai-2.5-27b".to_owned());
    if serve.sample.is_some_and(|p| !p.valid()) {
        return Err(
            "sampling: --temp over 0, --top-k 1..=64, --top-p in (0, 1], --min-p in [0, 1]"
                .to_owned(),
        );
    }
    let listen = wire::listen_address(&listen, allow_remote)?;
    let api_key = wire::resolve_api_key(api_key, env_key)?;
    wire::remote_needs_key(listen, api_key.as_deref())?;
    Ok(ServerOpts {
        gguf,
        alias,
        listen,
        api_key,
        ctx_size,
        max_output_tokens,
        stdin_shutdown,
        max_queue,
        queue_timeout,
        max_sessions,
        serve,
    })
}

fn verify_vocab_match(engine: &BonsaiMetalEngine, tok: &BonsaiTokenizer) -> Result<(), Refusal> {
    if tok.vocab_size() != engine.config().vocab_size {
        return Err(Refusal::Loader {
            check: "bonsai metal vocab",
            detail: format!(
                "tokenizer vocab ({}) disagrees with GGUF output.weight rows ({})",
                tok.vocab_size(),
                engine.config().vocab_size
            ),
        });
    }
    Ok(())
}

fn fresh_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos() as u64)
}

fn do_run(o: &RunOpts) -> Result<(), Refusal> {
    let dev = Device::open()?;
    let t0 = Instant::now();
    let mut engine = BonsaiMetalEngine::load(dev, &o.gguf, o.ctx_size)?;
    let tok = BonsaiTokenizer::from_gguf(&o.gguf)?;
    verify_vocab_match(&engine, &tok)?;
    let load_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "bonsai-metal: loaded {:.2} GiB in {load_s:.2}s (ctx {})",
        engine.gpu_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        o.ctx_size
    );

    let no_think = matches!(o.think.as_str(), "none" | "minimal" | "false");
    let mut segs: Vec<PromptSegment> = Vec::with_capacity(8);
    if let Some(sys) = &o.system {
        segs.push(PromptSegment::Control("<|im_start|>system\n".to_owned()));
        segs.push(PromptSegment::Text(sys.trim().to_owned()));
        segs.push(PromptSegment::Control("<|im_end|>\n".to_owned()));
    }
    segs.push(PromptSegment::Control("<|im_start|>user\n".to_owned()));
    segs.push(PromptSegment::Text(o.prompt.trim().to_owned()));
    segs.push(PromptSegment::Control(if no_think {
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".to_owned()
    } else {
        "<|im_end|>\n<|im_start|>assistant\n<think>\n".to_owned()
    }));
    let prompt_ids = tok.encode_segments(&segs);
    if prompt_ids.len() >= o.ctx_size {
        return Err(Refusal::Loader {
            check: "bonsai metal run",
            detail: format!(
                "prompt ({} tokens) reaches --ctx-size ({})",
                prompt_ids.len(),
                o.ctx_size
            ),
        });
    }

    let t_pre = Instant::now();
    let mut next = engine.prefill(&prompt_ids)?;
    let pre_s = t_pre.elapsed().as_secs_f64();

    let sampler = o
        .sample
        .map(|p| SamplingOptions::default().resolve(Some(p), o.seed.unwrap_or_else(fresh_seed)));
    let mut history = History::new(&prompt_ids, &[]);
    let mut logits = vec![0.0_f32; engine.config().vocab_size];
    if let Some(samp) = sampler.as_ref() {
        engine.read_logits(&mut logits)?;
        let scores = history.penalize(samp, &logits);
        next = samp.pick_scores(&scores, engine.pos() as u64);
    }

    let sp = tok.special;
    let mut in_think = !no_think;
    let mut emitted = 0_usize;
    let mut decode_steps = 0_usize;
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    let t_dec = Instant::now();

    while emitted < o.max_tokens {
        if next == sp.im_end || next == sp.endoftext {
            break;
        }
        let bytes = tok.decode_bytes(&[next]);
        if next == sp.think_close {
            in_think = false;
        } else if in_think {
            let _ = stderr.write_all(&bytes);
            let _ = stderr.flush();
        } else if stdout.write_all(&bytes).is_err() || stdout.flush().is_err() {
            break;
        }
        emitted += 1;
        history.push(next);
        if emitted >= o.max_tokens || engine.pos() + 1 >= engine.max_seq() {
            break;
        }
        next = engine.step_plain(next)?;
        decode_steps += 1;
        if let Some(samp) = sampler.as_ref() {
            engine.read_logits(&mut logits)?;
            let scores = history.penalize(samp, &logits);
            next = samp.pick_scores(&scores, engine.pos() as u64);
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let _ = writeln!(stdout);
    let dec_tps = if decode_steps > 0 {
        decode_steps as f64 / dec_s.max(1e-6)
    } else {
        0.0
    };
    eprintln!(
        "bonsai-metal: prefill {} tok in {:.2}s ({:.1} tok/s) | decode {} steps ({} tok) in {:.2}s ({:.2} tok/s)",
        prompt_ids.len(),
        pre_s,
        prompt_ids.len() as f64 / pre_s.max(1e-6),
        decode_steps,
        emitted,
        dec_s,
        dec_tps,
    );
    Ok(())
}

fn do_bench(o: &BenchOpts) -> Result<(String, bool), Refusal> {
    let dev = Device::open()?;
    let t0 = Instant::now();
    let mut engine = BonsaiMetalEngine::load(dev, &o.gguf, o.ctx_size)?;
    let tok = BonsaiTokenizer::from_gguf(&o.gguf)?;
    verify_vocab_match(&engine, &tok)?;
    let load_s = t0.elapsed().as_secs_f64();

    let prompt_ids = tok.encode(
        "<|im_start|>user\nWrite a concise Rust function is_prime(n: u64) -> bool.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    let t_pre = Instant::now();
    let mut next = engine.prefill(&prompt_ids)?;
    let pre_s = t_pre.elapsed().as_secs_f64();

    let sp = tok.special;
    let mut out_ids = Vec::with_capacity(o.max_tokens);
    let mut decode_steps = 0_usize;
    let t_dec = Instant::now();
    while out_ids.len() < o.max_tokens {
        if next == sp.im_end || next == sp.endoftext {
            break;
        }
        out_ids.push(next);
        if out_ids.len() >= o.max_tokens || engine.pos() + 1 >= engine.max_seq() {
            break;
        }
        next = engine.step_plain(next)?;
        decode_steps += 1;
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let pre_tps = prompt_ids.len() as f64 / pre_s.max(1e-6);
    let dec_tps = if decode_steps > 0 {
        decode_steps as f64 / dec_s.max(1e-6)
    } else {
        0.0
    };
    let text = tok.decode(&out_ids);
    let pass = !text.trim().is_empty();
    let json = format!(
        "{{\"backend\":\"metal4\",\"model\":\"bonsai-2.5-27b\",\"ctx_size\":{},\"gpu_bytes\":{},\"load_s\":{load_s:.3},\"prompt_tokens\":{},\"prefill_tok_s\":{pre_tps:.2},\"generated_tokens\":{},\"decode_steps\":{decode_steps},\"decode_tok_s\":{dec_tps:.2},\"pass\":{pass}}}",
        o.ctx_size,
        engine.gpu_bytes(),
        prompt_ids.len(),
        out_ids.len(),
    );
    Ok((json, pass))
}

fn do_serve(o: &ServerOpts) -> Result<(), Refusal> {
    let dev = Device::open()?;
    let t0 = Instant::now();
    let engine = BonsaiMetalEngine::load(dev, &o.gguf, o.ctx_size)?;
    let tok = BonsaiTokenizer::from_gguf(&o.gguf)?;
    verify_vocab_match(&engine, &tok)?;
    eprintln!(
        "bonsai-metal serve: loaded {} @ {} ctx in {:.2}s ({:.2} GiB GPU)",
        o.alias,
        o.ctx_size,
        t0.elapsed().as_secs_f64(),
        engine.gpu_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    let mut model = BonsaiMetalServeModel::new(engine, tok, o.serve.clone());
    let cfg = ServeConfig {
        alias: o.alias.clone(),
        fast_alias: None,
        ctx_size: o.ctx_size,
        max_output_tokens: o.max_output_tokens,
        speculative: false,
        vision: false,
        max_queue: o.max_queue,
        queue_timeout: o.queue_timeout,
        max_sessions: o.max_sessions,
        think_budget: slipstone_text::think_budget::ThinkBudgetConfig::default(),
        api_key: o.api_key.clone(),
    };
    let listener = TcpListener::bind(o.listen).map_err(|e| Refusal::Loader {
        check: "bonsai metal serve",
        detail: format!("listen {}: {e}", o.listen),
    })?;
    let (tx, rx) = mpsc::channel::<Control>();
    if o.stdin_shutdown {
        let tx_shut = tx.clone();
        let _ = std::thread::Builder::new()
            .name("stdin-shutdown".to_owned())
            .spawn(move || {
                let stdin = io::stdin();
                let mut line = String::new();
                while let Ok(n) = stdin.lock().read_line(&mut line) {
                    if n == 0 {
                        break;
                    }
                    line.clear();
                }
                let _ = tx_shut.send(Control::Shutdown);
            });
    }
    eprintln!("bonsai-metal serve: listening on http://{}", o.listen);
    let signals = wire::ShutdownWatcher::spawn(tx.clone()).map_err(|e| Refusal::Loader {
        check: "bonsai metal serve",
        detail: format!("signals: {e}"),
    })?;
    let res = wire::serve(listener, &cfg, &mut model, (tx, rx));
    drop(signals);
    let _stats = res.map_err(|e| Refusal::Loader {
        check: "bonsai metal serve",
        detail: e.to_string(),
    })?;
    Ok(())
}

pub(crate) fn run_main(args: &[String]) -> ExitCode {
    match parse_run(args) {
        Ok(o) => match do_run(&o) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("slipstone run: refused: {e}");
                ExitCode::from(2)
            }
        },
        Err(e) => {
            eprintln!("slipstone run: {e}\nusage: {USAGE_RUN}");
            ExitCode::from(2)
        }
    }
}

pub(crate) fn bench_main(args: &[String]) -> ExitCode {
    match parse_bench(args) {
        Ok(o) => crate::report::emit(do_bench(&o), o.out.as_deref()),
        Err(e) => {
            eprintln!("slipstone bench: {e}\nusage: {USAGE_BENCH}");
            ExitCode::from(2)
        }
    }
}

pub(crate) fn serve_main(args: &[String]) -> ExitCode {
    let env_key = std::env::var_os(wire::API_KEY_ENV);
    match parse_serve(args, env_key.as_deref()) {
        Ok(o) => match do_serve(&o) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("slipstone serve: refused: {e}");
                ExitCode::from(2)
            }
        },
        Err(e) => {
            eprintln!("slipstone serve: {e}\nusage: {USAGE_SERVE}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "unit test assertions")]

    use super::*;

    fn strings(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn metal_bonsai_serve_parser_validates_flags_and_max_sessions() {
        let o = parse_serve(
            &strings(&[
                "--gguf",
                "m.gguf",
                "--alias",
                "bonsai-m6",
                "--ctx-size",
                "32768",
                "--max-sessions",
                "16",
                "--sample",
            ]),
            None,
        )
        .unwrap();
        assert_eq!(o.alias, "bonsai-m6");
        assert_eq!(o.ctx_size, 32_768);
        assert_eq!(o.max_sessions, 16);
        assert!(o.serve.sample.is_some());

        assert!(
            parse_serve(
                &strings(&["--gguf", "m.gguf", "--max-sessions", "257"]),
                None
            )
            .unwrap_err()
            .contains("--max-sessions")
        );
    }
}
