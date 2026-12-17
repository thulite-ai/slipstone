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
use slipstone_text::renderers::PromptSegment;

const USAGE_RUN: &str = "slipstone run --model <gguf> --prompt \"...\" [--system \"...\"] [--think none|low|medium|high|xhigh] [--max-tokens 8192] [--ctx-size 32768] [--draft-len 7] [--draft-adapt|--no-draft-adapt] [--no-mtp] [--sample] [--sampled-draft] [--tree-draft] [--seed N]";
const USAGE_BENCH: &str = "slipstone bench --model <gguf> [--ctx-size 32768] [--max-tokens 64] [--draft-len 7] [--sampled-draft] [--tree-draft] [--no-mtp] [--out <json>]";
const USAGE_SERVE: &str = "slipstone serve --model <gguf> [--bind 127.0.0.1:8080] [--allow-remote] [--api-key <key>] [--alias bonsai-2.5-27b] [--ctx-size 65536] [--max-output-tokens 24576] [--thinking-cap 14336] [--draft-len 7] [--draft-adapt|--no-draft-adapt] [--no-mtp] [--sample] [--sampled-draft] [--tree-draft] [--presence-penalty 0] [--seed N] [--system-suffix \"...\"] [--prefix-slots 4] [--prefix-ram-mib 2048] [--prefix-codec none|lossless|balanced|compact] [--snapshot-dir <dir>] [--snapshot-dir-mib 4096] [--max-queue 8] [--queue-timeout-s 60] [--max-sessions 0] [--soft-reset-watermark 0] [--soft-reset-keep-tail 0] [--x402-facilitator <url> --x402-network <id> --x402-asset <addr> --x402-pay-to <addr> [--x402-asset-name <name>] [--x402-asset-version <ver>] [--x402-amount N] [--x402-amount-per-1k-tokens N] [--x402-scheme exact] [--x402-timeout-s 5] [--x402-settle-timeout-s 30] [--x402-max-timeout-s 120]] [--stdin-shutdown]";

#[derive(Debug)]
struct RunOpts {
    gguf: PathBuf,
    prompt: String,
    system: Option<String>,
    think: String,
    max_tokens: usize,
    ctx_size: usize,
    draft_len: usize,
    draft_adapt: bool,
    sample: Option<SampleParams>,
    sampled_draft: bool,
    tree_draft: bool,
    seed: Option<u64>,
}

#[derive(Debug)]
struct BenchOpts {
    gguf: PathBuf,
    ctx_size: usize,
    max_tokens: usize,
    draft_len: usize,
    sampled_draft: bool,
    tree_draft: bool,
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
    soft_reset_watermark: usize,
    soft_reset_keep_tail: usize,
    public_system_cache: bool,
    prefix_timing_floor_ms: u64,
    x402: Option<slipstone_engine::x402::X402Config>,
    embed: Option<crate::embed_cli::EmbedCoHostOpts>,
    serve: BonsaiServeOpts,
}

fn parse_run(args: &[String]) -> Result<RunOpts, String> {
    let mut gguf: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut system: Option<String> = None;
    let mut think = "medium".to_owned();
    let mut max_tokens = 8_192_usize;
    let mut ctx_size = 32_768_usize;
    let mut draft_len = 7_usize;
    let mut draft_adapt = true;
    let mut sample: Option<SampleParams> = None;
    let mut sampled_draft = false;
    let mut tree_draft = false;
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
            "--draft-len" => {
                draft_len = next()?
                    .parse()
                    .map_err(|_| "--draft-len: integer".to_owned())?;
                if draft_len > 7 {
                    return Err("--draft-len: must be 0..=7".to_owned());
                }
                i += 2;
            }
            "--draft-adapt" => {
                draft_adapt = true;
                i += 1;
            }
            "--no-draft-adapt" => {
                draft_adapt = false;
                i += 1;
            }
            "--no-mtp" => {
                draft_len = 0;
                i += 1;
            }
            "--sample" => {
                sample.get_or_insert(SampleParams::MODEL);
                i += 1;
            }
            "--sampled-draft" => {
                sampled_draft = true;
                i += 1;
            }
            "--tree-draft" => {
                tree_draft = true;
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
        draft_len,
        draft_adapt,
        sample,
        sampled_draft,
        tree_draft,
        seed,
    })
}

fn parse_bench(args: &[String]) -> Result<BenchOpts, String> {
    let mut gguf: Option<PathBuf> = None;
    let mut ctx_size = 32_768_usize;
    let mut max_tokens = 64_usize;
    let mut draft_len = 7_usize;
    let mut sampled_draft = false;
    let mut tree_draft = false;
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
            "--draft-len" => {
                draft_len = next()?
                    .parse()
                    .map_err(|_| "--draft-len: integer".to_owned())?;
                if draft_len > 7 {
                    return Err("--draft-len: must be 0..=7".to_owned());
                }
                i += 2;
            }
            "--sampled-draft" => {
                sampled_draft = true;
                i += 1;
            }
            "--tree-draft" => {
                tree_draft = true;
                i += 1;
            }
            "--no-mtp" => {
                draft_len = 0;
                i += 1;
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
        draft_len,
        sampled_draft,
        tree_draft,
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
    let mut soft_reset_watermark = 0_usize;
    let mut soft_reset_keep_tail = 0_usize;
    let mut public_system_cache = false;
    let mut prefix_timing_floor_ms = 0_u64;
    let mut x402 = slipstone_engine::x402::X402CliBuilder::default();
    let mut embed = crate::embed_cli::EmbedCoHostBuilder::default();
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
            "--prefix-codec" => {
                let raw = next()?;
                serve.prefix_codec = slipstone_engine::snapshot::SnapshotCodec::parse(raw)
                    .ok_or_else(|| {
                        "--prefix-codec: must be none, lossless, balanced, or compact".to_owned()
                    })?;
                i += 2;
            }
            "--snapshot-dir" => {
                let dir = next()?;
                if dir.is_empty() {
                    return Err("--snapshot-dir: empty path".to_owned());
                }
                serve.snapshot_dir = Some(PathBuf::from(dir));
                i += 2;
            }
            "--snapshot-dir-mib" => {
                serve.snapshot_dir_mib = next()?
                    .parse()
                    .map_err(|_| "--snapshot-dir-mib: integer".to_owned())?;
                i += 2;
            }
            "--adapter-dir" => {
                let dir = next()?;
                if dir.is_empty() {
                    return Err("--adapter-dir: empty path".to_owned());
                }
                serve.adapter_dir = Some(PathBuf::from(dir));
                i += 2;
            }
            "--max-adapters" => {
                serve.max_adapters = slipstone_engine::lora::parse_max_adapters(next()?)?;
                i += 2;
            }
            "--plain-reply" => {
                serve.plain_reply = true;
                i += 1;
            }
            "--draft-len" => {
                let v: usize = next()?
                    .parse()
                    .map_err(|_| "--draft-len: integer".to_owned())?;
                if v > 7 {
                    return Err("--draft-len: must be 0..=7".to_owned());
                }
                serve.draft_len = v;
                i += 2;
            }
            "--draft-adapt" => {
                serve.draft_adapt = true;
                i += 1;
            }
            "--no-draft-adapt" => {
                serve.draft_adapt = false;
                i += 1;
            }
            "--no-mtp" => {
                serve.draft_len = 0;
                i += 1;
            }
            "--sample" => {
                serve.sample.get_or_insert(SampleParams::MODEL);
                i += 1;
            }
            "--sampled-draft" => {
                serve.sampled_draft = true;
                i += 1;
            }
            "--tree-draft" => {
                serve.tree_draft = true;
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
            "--presence-penalty" => {
                let p: f32 = next()?
                    .parse()
                    .map_err(|_| "--presence-penalty: number".to_owned())?;
                if !p.is_finite() || !(-2.0..=2.0).contains(&p) {
                    return Err("--presence-penalty: number in -2.0..=2.0".to_owned());
                }
                serve.presence_penalty = p;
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
            "--soft-reset-watermark" => {
                soft_reset_watermark = wire::parse_soft_reset_watermark(next()?)?;
                i += 2;
            }
            "--soft-reset-keep-tail" => {
                soft_reset_keep_tail = wire::parse_soft_reset_keep_tail(next()?)?;
                i += 2;
            }
            "--public-system-cache" => {
                public_system_cache = true;
                i += 1;
            }
            "--prefix-timing-floor-ms" => {
                prefix_timing_floor_ms = wire::parse_prefix_timing_floor_ms(next()?)?;
                i += 2;
            }
            "--deterministic" => {
                serve.deterministic = true;
                serve.draft_adapt = false;
                serve.draft_len = 0;
                i += 1;
            }
            "--stdin-shutdown" => {
                stdin_shutdown = true;
                i += 1;
            }
            other => {
                let mut taken = 1_usize;
                let mut next_val = || {
                    let v = args
                        .get(i + taken)
                        .cloned()
                        .ok_or_else(|| format!("missing value for {other}"))?;
                    taken += 1;
                    Ok(v)
                };
                if x402.take_flag(other, &mut next_val)? || embed.take_flag(other, &mut next_val)? {
                    i += taken;
                } else {
                    return Err(format!("unknown option {other:?}"));
                }
            }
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
    if serve.deterministic {
        serve.draft_adapt = false;
        serve.draft_len = 0;
        serve.tree_draft = false;
        serve.sampled_draft = false;
    }
    if serve.deterministic
        && matches!(
            serve.prefix_codec,
            slipstone_engine::snapshot::SnapshotCodec::Balanced
                | slipstone_engine::snapshot::SnapshotCodec::Compact
        )
    {
        return Err(
            "--deterministic cannot be combined with lossy --prefix-codec (use none or lossless)"
                .to_owned(),
        );
    }
    wire::validate_soft_reset(
        soft_reset_watermark,
        soft_reset_keep_tail,
        ctx_size,
        max_sessions,
        false,
    )?;
    let listen = wire::listen_address(&listen, allow_remote)?;
    let api_key = wire::resolve_api_key(api_key, env_key)?;
    wire::remote_needs_key(listen, api_key.as_deref())?;
    let x402 = x402.build_from_env()?;
    let embed = embed.build()?;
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
        soft_reset_watermark,
        soft_reset_keep_tail,
        public_system_cache,
        prefix_timing_floor_ms,
        x402,
        embed,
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
    let mut engine =
        BonsaiMetalEngine::load_with_options(dev, &o.gguf, o.ctx_size, o.draft_len > 0)?;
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

    let seed = o.seed.unwrap_or_else(fresh_seed);
    engine.set_sampler(o.sample.map(|p| (p, seed)))?;
    engine.set_sampled_draft(o.sampled_draft);
    engine.set_tree_draft(o.tree_draft);

    let t_pre = Instant::now();
    let mut next = engine.prefill(&prompt_ids)?;
    let pre_s = t_pre.elapsed().as_secs_f64();

    let sp = tok.special;
    let mut in_think = !no_think;
    let mut emitted = 0_usize;
    let mut decode_steps = 0_usize;
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    let t_dec = Instant::now();

    let use_mtp = engine.has_mtp() && o.draft_len > 0;
    let mut emit_tok = |tok_id: u32| -> bool {
        let bytes = tok.decode_bytes(&[tok_id]);
        if tok_id == sp.think_close {
            in_think = false;
            true
        } else if in_think {
            let _ = stderr.write_all(&bytes);
            let _ = stderr.flush();
            true
        } else {
            stdout.write_all(&bytes).is_ok() && stdout.flush().is_ok()
        }
    };

    while emitted < o.max_tokens {
        if next == sp.im_end || next == sp.endoftext {
            break;
        }
        if !emit_tok(next) {
            break;
        }
        emitted += 1;
        if emitted >= o.max_tokens || engine.pos() + 1 >= engine.max_seq() {
            break;
        }
        if use_mtp {
            let max_k = o
                .draft_len
                .min(o.max_tokens.saturating_sub(emitted).saturating_sub(1))
                .min(engine.max_seq().saturating_sub(engine.pos() + 2));
            if max_k > 0 {
                let chunk = if o.draft_adapt {
                    engine.step_mtp_auto(next, max_k, None)?
                } else {
                    engine.step_mtp(next, max_k)?
                };
                let n_accept = chunk.len().saturating_sub(1);
                let mut stopped = false;
                for &tok_i in chunk.iter().take(n_accept) {
                    decode_steps += 1;
                    if tok_i == sp.im_end || tok_i == sp.endoftext {
                        stopped = true;
                        break;
                    }
                    if !emit_tok(tok_i) {
                        stopped = true;
                        break;
                    }
                    emitted += 1;
                }
                if stopped {
                    break;
                }
                decode_steps += 1;
                next = *chunk.last().ok_or(Refusal::Size)?;
                continue;
            }
        }
        next = engine.step_plain(next)?;
        decode_steps += 1;
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let _ = writeln!(stdout);
    let dec_tps = if decode_steps > 0 {
        decode_steps as f64 / dec_s.max(1e-6)
    } else {
        0.0
    };
    let ms = engine.mtp_stats();
    if ms.rounds > 0 {
        let acc_pct = 100.0 * ms.accepted as f64 / ms.drafted.max(1) as f64;
        let tok_rd = ms.emitted as f64 / ms.rounds as f64;
        let tree_active = o.tree_draft && use_mtp;
        let (acc_label, tree_note) = if tree_active {
            (
                "walked-level accept",
                format!(", twig_alt={}", engine.tree_alt_branches()),
            )
        } else {
            ("accept", String::new())
        };
        eprintln!(
            "bonsai-metal: prefill {} tok in {:.2}s ({:.1} tok/s) | decode {} tok in {:.2}s ({:.2} tok/s, MTP {tok_rd:.2} tok/rd, {acc_pct:.1}% {acc_label}{tree_note})",
            prompt_ids.len(),
            pre_s,
            prompt_ids.len() as f64 / pre_s.max(1e-6),
            emitted,
            dec_s,
            dec_tps,
        );
    } else {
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
    }
    Ok(())
}

fn do_bench(o: &BenchOpts) -> Result<(String, bool), Refusal> {
    let dev = Device::open()?;
    let t0 = Instant::now();
    let mut engine =
        BonsaiMetalEngine::load_with_options(dev, &o.gguf, o.ctx_size, o.draft_len > 0)?;
    let tok = BonsaiTokenizer::from_gguf(&o.gguf)?;
    verify_vocab_match(&engine, &tok)?;
    let load_s = t0.elapsed().as_secs_f64();

    let prompt_ids = tok.encode(
        "<|im_start|>user\nWrite a concise Rust function is_prime(n: u64) -> bool.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
    let sp = tok.special;

    // 1. Plain B = 1 reference run.
    let t_pre = Instant::now();
    let mut next = engine.prefill(&prompt_ids)?;
    let pre_s = t_pre.elapsed().as_secs_f64();

    let mut plain_ids = Vec::with_capacity(o.max_tokens);
    let mut plain_steps = 0_usize;
    let t_dec = Instant::now();
    while plain_ids.len() < o.max_tokens {
        if next == sp.im_end || next == sp.endoftext {
            break;
        }
        plain_ids.push(next);
        if plain_ids.len() >= o.max_tokens || engine.pos() + 1 >= engine.max_seq() {
            break;
        }
        next = engine.step_plain(next)?;
        plain_steps += 1;
    }
    let plain_s = t_dec.elapsed().as_secs_f64();
    let pre_tps = prompt_ids.len() as f64 / pre_s.max(1e-6);
    let plain_tps = if plain_steps > 0 {
        plain_steps as f64 / plain_s.max(1e-6)
    } else {
        0.0
    };

    // 2. Native blk.64 MTP speculative run + empirical token comparison vs plain.
    let mut mtp_rounds = 0_usize;
    let mut mtp_tps: Option<f64> = None;
    let mut mtp_parity: Option<bool> = None;
    let mut mtp_match_prefix: Option<usize> = None;
    let mut mtp_accept_rate: Option<f64> = None;
    let mut mtp_tok_per_round: Option<f64> = None;
    let mut tree_alt_branches = 0_usize;
    let mtp_enabled = engine.has_mtp() && o.draft_len > 0;
    if mtp_enabled {
        engine.reset()?;
        engine.reset_mtp_stats();
        engine.set_tree_draft(o.tree_draft);
        let mut cur = engine.prefill(&prompt_ids)?;
        let mut mtp_ids = Vec::with_capacity(o.max_tokens);
        let mut mtp_steps = 0_usize;
        let t_mtp = Instant::now();
        while mtp_ids.len() < o.max_tokens {
            if cur == sp.im_end || cur == sp.endoftext {
                break;
            }
            mtp_ids.push(cur);
            if mtp_ids.len() >= o.max_tokens || engine.pos() + 1 >= engine.max_seq() {
                break;
            }
            let max_k = o
                .draft_len
                .min(o.max_tokens.saturating_sub(mtp_ids.len()).saturating_sub(1))
                .min(engine.max_seq().saturating_sub(engine.pos() + 2));
            let chunk = if max_k > 0 {
                engine.step_mtp(cur, max_k)?
            } else {
                vec![engine.step_plain(cur)?]
            };
            let n_accept = chunk.len().saturating_sub(1);
            let mut hit_eos = false;
            for &tok_i in chunk.iter().take(n_accept) {
                mtp_steps += 1;
                if tok_i == sp.im_end || tok_i == sp.endoftext {
                    hit_eos = true;
                    break;
                }
                mtp_ids.push(tok_i);
            }
            if hit_eos {
                break;
            }
            mtp_steps += 1;
            cur = *chunk.last().ok_or(Refusal::Size)?;
        }
        let mtp_s = t_mtp.elapsed().as_secs_f64();
        let ms = engine.mtp_stats();
        tree_alt_branches = engine.tree_alt_branches();
        mtp_rounds = ms.rounds;
        if ms.rounds > 0 {
            mtp_tps = Some(if mtp_steps > 0 {
                mtp_steps as f64 / mtp_s.max(1e-6)
            } else {
                0.0
            });
            mtp_accept_rate = Some(if ms.drafted > 0 {
                ms.accepted as f64 / ms.drafted as f64
            } else {
                0.0
            });
            mtp_tok_per_round = Some(ms.emitted as f64 / ms.rounds as f64);
            mtp_match_prefix = Some(
                mtp_ids
                    .iter()
                    .zip(&plain_ids)
                    .take_while(|(a, b)| a == b)
                    .count(),
            );
            mtp_parity = Some(mtp_ids == plain_ids);
        }
    }

    let mut sampled_mtp: Option<(f64, f64, f64)> = None;
    if o.sampled_draft && engine.has_mtp() && o.draft_len > 0 {
        engine.reset()?;
        engine.set_sampler(Some((SampleParams::MODEL, 42)))?;
        engine.set_sampled_draft(true);
        engine.set_tree_draft(o.tree_draft);
        let before = engine.mtp_stats();
        let mut cur = engine.prefill(&prompt_ids)?;
        let mut s_emitted = 0_usize;
        let mut s_steps = 0_usize;
        let t_s = Instant::now();
        while s_emitted < o.max_tokens {
            if cur == sp.im_end || cur == sp.endoftext {
                break;
            }
            s_emitted += 1;
            if s_emitted >= o.max_tokens || engine.pos() + 1 >= engine.max_seq() {
                break;
            }
            let max_k = o
                .draft_len
                .min(o.max_tokens.saturating_sub(s_emitted).saturating_sub(1))
                .min(engine.max_seq().saturating_sub(engine.pos() + 2));
            let chunk = if max_k > 0 {
                engine.step_mtp(cur, max_k)?
            } else {
                vec![engine.step_plain(cur)?]
            };
            let n_accept = chunk.len().saturating_sub(1);
            let mut hit_eos = false;
            for &tok_i in chunk.iter().take(n_accept) {
                s_steps += 1;
                if tok_i == sp.im_end || tok_i == sp.endoftext {
                    hit_eos = true;
                    break;
                }
                s_emitted += 1;
            }
            if hit_eos {
                break;
            }
            s_steps += 1;
            cur = *chunk.last().ok_or(Refusal::Size)?;
        }
        let s_elapsed = t_s.elapsed().as_secs_f64();
        let sampled_mtp_tps = if s_steps > 0 {
            s_steps as f64 / s_elapsed.max(1e-6)
        } else {
            0.0
        };
        let after = engine.mtp_stats();
        let d_drafted = after.drafted - before.drafted;
        let d_accepted = after.accepted - before.accepted;
        let d_rounds = after.rounds - before.rounds;
        let d_emitted = after.emitted - before.emitted;
        let sampled_accept_rate = if d_drafted > 0 {
            d_accepted as f64 / d_drafted as f64
        } else {
            0.0
        };
        sampled_mtp = if d_rounds > 0 {
            let sampled_tok_per_round = d_emitted as f64 / d_rounds as f64;
            Some((sampled_mtp_tps, sampled_accept_rate, sampled_tok_per_round))
        } else {
            None
        };
        engine.set_sampler(None)?;
        engine.set_sampled_draft(false);
    }

    let text = tok.decode(&plain_ids);
    // Batched FP16-staged verify can differ from plain FP32 at near-ties late in
    // long generations, so full `mtp_parity` is informative while a leading-prefix
    // floor still catches rollback or MTP state regressions.
    let min_prefix = plain_ids.len().min(16);
    let mtp_ok = !mtp_enabled
        || plain_ids.len() < 4
        || (mtp_rounds > 0 && mtp_match_prefix.unwrap_or(0) >= min_prefix);
    let pass = !text.trim().is_empty() && mtp_ok;
    let fmt_opt_f2 = |v: Option<f64>| v.map_or_else(|| "null".to_owned(), |x| format!("{x:.2}"));
    let fmt_opt_f4 = |v: Option<f64>| v.map_or_else(|| "null".to_owned(), |x| format!("{x:.4}"));
    let fmt_opt_bool = |v: Option<bool>| v.map_or_else(|| "null".to_owned(), |b| b.to_string());
    let fmt_opt_usize = |v: Option<usize>| v.map_or_else(|| "null".to_owned(), |n| n.to_string());
    let sampled_fields = if o.sampled_draft {
        match sampled_mtp {
            Some((tps, acc, tpr)) => format!(
                ",\"sampled_mtp_tok_s\":{tps:.2},\"sampled_accept_rate\":{acc:.4},\"sampled_tok_per_round\":{tpr:.2}"
            ),
            None => ",\"sampled_mtp_tok_s\":null,\"sampled_accept_rate\":null,\"sampled_tok_per_round\":null".to_owned(),
        }
    } else {
        String::new()
    };
    let tree_active = o.tree_draft && mtp_enabled;
    let tree_fields = if tree_active {
        format!(",\"tree_draft\":true,\"tree_alt_branches\":{tree_alt_branches}")
    } else if o.tree_draft {
        ",\"tree_draft\":false".to_owned()
    } else {
        String::new()
    };
    let json = format!(
        "{{\"backend\":\"metal4\",\"mpp\":{},\"model\":\"bonsai-2.5-27b\",\"ctx_size\":{},\"gpu_bytes\":{},\"load_s\":{load_s:.3},\"prompt_tokens\":{},\"prefill_tok_s\":{pre_tps:.2},\"generated_tokens\":{},\"plain_tok_s\":{plain_tps:.2},\"mtp_rounds\":{mtp_rounds},\"mtp_tok_s\":{},\"mtp_accept_rate\":{},\"mtp_tok_per_round\":{},\"mtp_match_prefix\":{},\"mtp_parity\":{}{tree_fields}{sampled_fields},\"pass\":{pass}}}",
        engine.has_mpp(),
        o.ctx_size,
        engine.gpu_bytes(),
        prompt_ids.len(),
        plain_ids.len(),
        fmt_opt_f2(mtp_tps),
        fmt_opt_f4(mtp_accept_rate),
        fmt_opt_f2(mtp_tok_per_round),
        fmt_opt_usize(mtp_match_prefix),
        fmt_opt_bool(mtp_parity),
    );
    Ok((json, pass))
}

fn do_serve(o: &ServerOpts) -> Result<(), Refusal> {
    if let Some(dir) = &o.serve.snapshot_dir {
        slipstone_engine::snapshot::SnapshotDiskStore::preflight_dir(dir).map_err(|e| {
            Refusal::Loader {
                check: "bonsai metal serve",
                detail: format!("--snapshot-dir: {e}"),
            }
        })?;
    }
    let dev = Device::open()?;
    let t0 = Instant::now();
    let engine =
        BonsaiMetalEngine::load_with_options(dev, &o.gguf, o.ctx_size, o.serve.draft_len > 0)?;
    let tok = BonsaiTokenizer::from_gguf(&o.gguf)?;
    verify_vocab_match(&engine, &tok)?;
    let speculative = engine.has_mtp() && o.serve.draft_len > 0;
    eprintln!(
        "bonsai-metal serve: loaded {} @ {} ctx in {:.2}s ({:.2} GiB GPU, mpp={}, mtp={}, tree_draft={})",
        o.alias,
        o.ctx_size,
        t0.elapsed().as_secs_f64(),
        engine.gpu_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        engine.has_mpp(),
        speculative,
        speculative && o.serve.tree_draft,
    );
    let mut model = BonsaiMetalServeModel::try_new(engine, tok, o.serve.clone()).map_err(|e| {
        Refusal::Loader {
            check: "bonsai metal serve",
            detail: e,
        }
    })?;
    let mut cfg = ServeConfig {
        alias: o.alias.clone(),
        fast_alias: None,
        ctx_size: o.ctx_size,
        max_output_tokens: o.max_output_tokens,
        speculative,
        vision: false,
        max_queue: o.max_queue,
        queue_timeout: o.queue_timeout,
        max_sessions: o.max_sessions,
        soft_reset_watermark: o.soft_reset_watermark,
        soft_reset_keep_tail: o.soft_reset_keep_tail,
        think_budget: slipstone_text::think_budget::ThinkBudgetConfig::default(),
        api_key: o.api_key.clone(),
        x402: o.x402.clone(),
        public_system_cache: o.public_system_cache,
        prefix_timing_floor_ms: o.prefix_timing_floor_ms,
        deterministic: o.serve.deterministic,
        ..ServeConfig::default()
    };
    let mut embedder = match &o.embed {
        Some(eo) => Some(
            eo.load_into_config(&mut cfg)
                .map_err(|detail| Refusal::Loader {
                    check: "bonsai metal serve",
                    detail,
                })?,
        ),
        None => None,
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
    let queue = std::sync::Arc::new(wire::ServeQueue::new(cfg.max_queue));
    let res = wire::serve_shared_with_embedder(
        listener,
        &cfg,
        &mut model,
        embedder.as_deref_mut(),
        (tx, rx),
        &queue,
    );
    drop(signals);
    drop(embedder);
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
                "--soft-reset-watermark",
                "16384",
                "--soft-reset-keep-tail",
                "4096",
                "--sample",
            ]),
            None,
        )
        .unwrap();
        assert_eq!(o.alias, "bonsai-m6");
        assert_eq!(o.ctx_size, 32_768);
        assert_eq!(o.max_sessions, 16);
        assert_eq!(o.soft_reset_watermark, 16_384);
        assert_eq!(o.soft_reset_keep_tail, 4_096);
        assert!(o.serve.sample.is_some());

        assert!(
            parse_serve(
                &strings(&["--gguf", "m.gguf", "--soft-reset-watermark", "8192"]),
                None
            )
            .unwrap_err()
            .contains("--max-sessions")
        );

        assert!(
            parse_serve(
                &strings(&["--gguf", "m.gguf", "--max-sessions", "257"]),
                None
            )
            .unwrap_err()
            .contains("--max-sessions")
        );

        let o_mtp = parse_serve(
            &strings(&[
                "--gguf",
                "m.gguf",
                "--draft-len",
                "5",
                "--no-draft-adapt",
                "--sample",
                "--sampled-draft",
                "--tree-draft",
            ]),
            None,
        )
        .unwrap();
        assert_eq!(o_mtp.serve.draft_len, 5);
        assert!(!o_mtp.serve.draft_adapt);
        assert!(o_mtp.serve.sample.is_some());
        assert!(o_mtp.serve.sampled_draft);
        assert!(o_mtp.serve.tree_draft);

        let o_run_tree = parse_run(&strings(&[
            "--gguf",
            "m.gguf",
            "--prompt",
            "hi",
            "--tree-draft",
        ]))
        .unwrap();
        assert!(o_run_tree.tree_draft);

        let o_bench_tree = parse_bench(&strings(&["--gguf", "m.gguf", "--tree-draft"])).unwrap();
        assert!(o_bench_tree.tree_draft);

        let o_no_mtp = parse_serve(&strings(&["--gguf", "m.gguf", "--no-mtp"]), None).unwrap();
        assert_eq!(o_no_mtp.serve.draft_len, 0);

        assert!(
            parse_serve(&strings(&["--gguf", "m.gguf", "--draft-len", "8"]), None)
                .unwrap_err()
                .contains("--draft-len")
        );

        let o_snap = parse_serve(
            &strings(&[
                "--gguf",
                "m.gguf",
                "--prefix-codec",
                "balanced",
                "--snapshot-dir",
                "/tmp/slipstone-snaps",
                "--snapshot-dir-mib",
                "1024",
            ]),
            None,
        )
        .unwrap();
        assert_eq!(
            o_snap.serve.prefix_codec,
            slipstone_engine::snapshot::SnapshotCodec::Balanced
        );
        assert_eq!(
            o_snap.serve.snapshot_dir,
            Some(PathBuf::from("/tmp/slipstone-snaps"))
        );
        assert_eq!(o_snap.serve.snapshot_dir_mib, 1024);

        assert!(
            parse_serve(
                &strings(&["--gguf", "m.gguf", "--prefix-codec", "invalid"]),
                None
            )
            .unwrap_err()
            .contains("--prefix-codec")
        );
        assert!(
            parse_serve(&strings(&["--gguf", "m.gguf", "--snapshot-dir", ""]), None)
                .unwrap_err()
                .contains("--snapshot-dir")
        );

        assert!(o_snap.x402.is_none());
        let o_x402 = parse_serve(
            &strings(&[
                "--gguf",
                "m.gguf",
                "--x402-facilitator",
                "http://127.0.0.1:4020",
                "--x402-network",
                "eip155:8453",
                "--x402-asset",
                "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
                "--x402-pay-to",
                "0x1111111111111111111111111111111111111111",
                "--x402-amount",
                "200",
            ]),
            None,
        )
        .unwrap();
        assert_eq!(o_x402.x402.as_ref().unwrap().amount, 200);
        assert!(
            parse_serve(
                &strings(&[
                    "--gguf",
                    "m.gguf",
                    "--x402-facilitator",
                    "http://127.0.0.1:4020"
                ]),
                None
            )
            .is_err()
        );
    }

    #[test]
    fn metal_bonsai_run_and_bench_parsers_validate_mtp_flags() {
        let r = parse_run(&strings(&[
            "--gguf",
            "m.gguf",
            "--prompt",
            "hi",
            "--draft-len",
            "4",
            "--no-draft-adapt",
        ]))
        .unwrap();
        assert_eq!(r.draft_len, 4);
        assert!(!r.draft_adapt);

        let r_off = parse_run(&strings(&[
            "--gguf", "m.gguf", "--prompt", "hi", "--no-mtp",
        ]))
        .unwrap();
        assert_eq!(r_off.draft_len, 0);

        assert!(
            parse_run(&strings(&[
                "--gguf",
                "m.gguf",
                "--prompt",
                "hi",
                "--draft-len",
                "9"
            ]))
            .unwrap_err()
            .contains("--draft-len")
        );

        let b = parse_bench(&strings(&["--gguf", "m.gguf", "--draft-len", "6"])).unwrap();
        assert_eq!(b.draft_len, 6);
        let b_off = parse_bench(&strings(&["--gguf", "m.gguf", "--no-mtp"])).unwrap();
        assert_eq!(b_off.draft_len, 0);
    }

    #[test]
    fn metal_bonsai_parse_serve_validates_presence_penalty() {
        let ok = parse_serve(
            &strings(&["--gguf", "loyal-6gb.gguf", "--presence-penalty", "1.5"]),
            None,
        )
        .unwrap();
        assert!((ok.serve.presence_penalty - 1.5).abs() < 1e-6);

        for bad in ["2.1", "-2.1", "NaN", "inf", "abc"] {
            assert!(
                parse_serve(
                    &strings(&["--gguf", "loyal-6gb.gguf", "--presence-penalty", bad]),
                    None,
                )
                .is_err(),
                "expected --presence-penalty {bad} to fail"
            );
        }
    }
}
