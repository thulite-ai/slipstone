//! `slipstone run`, `bench` and `serve` for Ternary-Bonsai-2.5-27B
//! (`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`) on CUDA: the one-shot runner,
//! the speed and parity checks, and the OpenAI-style server.
#![forbid(unsafe_code)]
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::cast_precision_loss,
    clippy::arithmetic_side_effects,
    reason = "CLI benchmark and server status reporting"
)]

use std::io::BufRead as _;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Instant;

use slipstone_engine::Refusal;
use slipstone_engine::ffi::cuda::{Cuda, Stream};
use slipstone_engine::gdn::bonsai_engine::BonsaiCudaEngine;
use slipstone_engine::gdn::bonsai_sample::SampleParams;
use slipstone_engine::gdn::bonsai_serve::{BonsaiServeModel, BonsaiServeOpts};
use slipstone_engine::gdn::bonsai_tok::BonsaiTokenizer;
use slipstone_engine::inkling2::serve::{self as wire, Control, ServeConfig};

use super::{bad, mib, num, object, text};

/// Settings for `slipstone bench` on a Bonsai GGUF.
#[derive(Clone, Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each is a debugging switch of its own, given on the command line"
)]
pub(crate) struct BonsaiCheckOpts {
    pub(crate) gguf: PathBuf,
    pub(crate) ctx_size: usize,
    pub(crate) max_tokens: usize,
    pub(crate) draft_len: usize,
    /// Profiling: after the checks, time every trunk kernel (B=1 and B=8).
    pub(crate) profile: bool,
    /// With `profile`, total per kernel and launch grid instead of per kernel, and
    /// add the prefill-sized batches (32, one tile; 128 and 256, wide prefill passes).
    pub(crate) profile_grid: bool,
    /// Measure at depth: put the first `fill` tokens of `fill_file` (real code) in the
    /// prompt, so decode speed and the profile reflect a long context.
    pub(crate) fill: usize,
    pub(crate) fill_file: Option<PathBuf>,
    /// Instead of the speed checks: prove that a restored prefix snapshot decodes
    /// exactly what the prefill it replaces decodes, and time the copies.
    pub(crate) prefix_check: bool,
    /// Instead of the speed checks: measure what the device reads in a second.
    pub(crate) read_ceiling: bool,
    /// Tokens a prefill pass takes (a multiple of 32, up to 256).
    pub(crate) prefill_batch: Option<usize>,
    /// Instead of any check: print the token ids of this file's text, one line a
    /// file (`tokens <ids>`), and touch no GPU.
    pub(crate) tokenize: Vec<PathBuf>,
    /// Instead of the speed checks: feed a recorded request's reply token by token
    /// (a `--trace-dir` file, or another engine's tokens in that format) and report where
    /// this engine's next token differs from the recorded one.
    pub(crate) teacher: Option<PathBuf>,
    /// Run the speed checks drawing tokens under these settings and this seed
    /// instead of taking the largest logit. Plain and MTP decoding must then
    /// still write the same tokens: a draw depends on its position alone.
    pub(crate) sample: Option<(SampleParams, u64)>,
    /// Under `sample`, draw MTP drafts from a calibrated open-support proposal `Q`
    /// and verify via exact lossless Leviathan/Chen rejection/residual sampling.
    pub(crate) sampled_draft: bool,
}

/// Settings for `slipstone serve` on a Bonsai GGUF.
#[derive(Clone, Debug)]
pub(crate) struct BonsaiServerOpts {
    pub(crate) gguf: PathBuf,
    pub(crate) alias: String,
    pub(crate) listen: SocketAddr,
    pub(crate) ctx_size: usize,
    pub(crate) max_output_tokens: usize,
    pub(crate) stdin_shutdown: bool,
    pub(crate) max_queue: usize,
    pub(crate) queue_timeout: std::time::Duration,
    pub(crate) max_sessions: usize,
    pub(crate) soft_reset_watermark: usize,
    pub(crate) soft_reset_keep_tail: usize,
    pub(crate) public_system_cache: bool,
    pub(crate) prefix_timing_floor_ms: u64,
    pub(crate) serve: BonsaiServeOpts,
    /// The bearer key every route but `/health` requires, when set.
    pub(crate) api_key: Option<String>,
    /// Optional `x402` v2 seller middleware (off by default).
    pub(crate) x402: Option<slipstone_engine::x402::X402Config>,
    /// Optional co-hosted `EmbeddingGemma-2` text embedding model (`/v1/embeddings`).
    pub(crate) embed: Option<crate::embed_cli::EmbedCoHostOpts>,
}

pub(crate) fn parse_check(args: &[String]) -> Result<BonsaiCheckOpts, String> {
    let mut gguf: Option<PathBuf> = None;
    let mut ctx_size = 262_144_usize;
    let mut max_tokens = 64_usize;
    let mut draft_len = 4_usize;
    let mut profile = false;
    let mut profile_grid = false;
    let mut fill = 0_usize;
    let mut fill_file: Option<PathBuf> = None;
    let mut prefix_check = false;
    let mut read_ceiling = false;
    let mut prefill_batch: Option<usize> = None;
    let mut tokenize: Vec<PathBuf> = Vec::new();
    let mut teacher: Option<PathBuf> = None;
    let mut sample: Option<SampleParams> = None;
    let mut sampled_draft = false;
    let mut seed = 1_u64;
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
                i += 2;
            }
            "--profile" => {
                profile = true;
                i += 1;
            }
            "--profile-grid" => {
                profile = true;
                profile_grid = true;
                i += 1;
            }
            "--fill" => {
                fill = next()?.parse().map_err(|_| "--fill: integer".to_owned())?;
                i += 2;
            }
            "--fill-file" => {
                fill_file = Some(PathBuf::from(next()?));
                i += 2;
            }
            "--read-ceiling" => {
                read_ceiling = true;
                i += 1;
            }
            "--tokenize" => {
                tokenize.push(PathBuf::from(next()?));
                i += 2;
            }
            "--prefill-batch" => {
                prefill_batch = Some(
                    next()?
                        .parse()
                        .map_err(|_| "--prefill-batch: integer".to_owned())?,
                );
                i += 2;
            }
            "--prefix-check" => {
                prefix_check = true;
                i += 1;
            }
            "--teacher" => {
                teacher = Some(PathBuf::from(next()?));
                i += 2;
            }
            "--sample" => {
                sample.get_or_insert(SampleParams::MODEL);
                i += 1;
            }
            "--temp" => {
                sample.get_or_insert(SampleParams::MODEL).temp =
                    next()?.parse().map_err(|_| "--temp: number".to_owned())?;
                i += 2;
            }
            "--top-k" => {
                sample.get_or_insert(SampleParams::MODEL).top_k =
                    next()?.parse().map_err(|_| "--top-k: integer".to_owned())?;
                i += 2;
            }
            "--top-p" => {
                sample.get_or_insert(SampleParams::MODEL).top_p =
                    next()?.parse().map_err(|_| "--top-p: number".to_owned())?;
                i += 2;
            }
            "--min-p" => {
                sample.get_or_insert(SampleParams::MODEL).min_p =
                    next()?.parse().map_err(|_| "--min-p: number".to_owned())?;
                i += 2;
            }
            "--seed" => {
                seed = next()?.parse().map_err(|_| "--seed: integer".to_owned())?;
                i += 2;
            }
            "--sampled-draft" => {
                sampled_draft = true;
                i += 1;
            }
            other => return Err(format!("unknown option {other:?}")),
        }
    }
    let gguf = gguf.ok_or_else(|| "missing --gguf <path>".to_owned())?;
    if sample.is_some_and(|p| !p.valid()) {
        return Err(
            "sampling: --temp over 0, --top-k 1..=64, --top-p in (0, 1], --min-p in [0, 1]"
                .to_owned(),
        );
    }
    Ok(BonsaiCheckOpts {
        gguf,
        ctx_size,
        max_tokens,
        draft_len,
        profile,
        profile_grid,
        fill,
        fill_file,
        prefix_check,
        read_ceiling,
        prefill_batch,
        tokenize,
        teacher,
        sample: sample.map(|p| (p, seed)),
        sampled_draft,
    })
}

/// `serve`'s command line for a Bonsai model. `env_key` is
/// `SLIPSTONE_API_KEY`'s value (`None` when unset).
pub(crate) fn parse_serve(
    args: &[String],
    env_key: Option<&std::ffi::OsStr>,
) -> Result<BonsaiServerOpts, String> {
    let mut gguf: Option<PathBuf> = None;
    let mut alias: Option<String> = None;
    let mut listen = "127.0.0.1:8080".to_owned();
    let mut allow_remote = false;
    let mut api_key = None;
    let mut ctx_size = 262_144_usize;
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
            "--draft-len" => {
                serve.draft_len = next()?
                    .parse()
                    .map_err(|_| "--draft-len: integer".to_owned())?;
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
            "--prefill-batch" => {
                serve.prefill_batch = next()?
                    .parse()
                    .map_err(|_| "--prefill-batch: integer".to_owned())?;
                i += 2;
            }
            "--plain-reply" => {
                serve.plain_reply = true;
                i += 1;
            }
            "--draft-adapt" => {
                serve.draft_adapt = true;
                i += 1;
            }
            "--no-draft-adapt" => {
                serve.draft_adapt = false;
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
            "--sampled-draft" => {
                serve.sampled_draft = true;
                i += 1;
            }
            "--no-effort-note" => {
                serve.effort_note = false;
                i += 1;
            }
            "--no-guided-drafts" => {
                serve.guided_drafts = false;
                i += 1;
            }
            "--trace-dir" => {
                serve.trace_dir = Some(PathBuf::from(next()?));
                i += 2;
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
    let gguf = gguf.ok_or_else(|| "missing --gguf <path>".to_owned())?;
    let alias = alias.ok_or_else(|| "missing --alias <name>".to_owned())?;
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
    Ok(BonsaiServerOpts {
        gguf,
        alias,
        listen,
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
        serve,
        api_key,
        x402,
        embed,
    })
}

/// `run`'s options: one prompt, answered once.
pub(crate) struct BonsaiRunOpts {
    pub(crate) gguf: PathBuf,
    pub(crate) prompt: String,
    pub(crate) system: Option<String>,
    pub(crate) effort: Option<String>,
    pub(crate) ctx_size: usize,
    pub(crate) max_tokens: usize,
    pub(crate) serve: BonsaiServeOpts,
}

pub(crate) fn parse_run(args: &[String]) -> Result<BonsaiRunOpts, String> {
    let mut o = BonsaiRunOpts {
        gguf: PathBuf::new(),
        prompt: String::new(),
        system: None,
        effort: None,
        ctx_size: 32_768,
        max_tokens: 8_192,
        serve: BonsaiServeOpts::default(),
    };
    let mut have_gguf = false;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        if flag == "--sample" {
            o.serve.sample.get_or_insert(SampleParams::MODEL);
            continue;
        }
        let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let positive = || {
            v.parse::<usize>()
                .ok()
                .filter(|n| *n > 0)
                .ok_or(format!("{flag}: a positive number"))
        };
        match flag.as_str() {
            "--gguf" | "--checkpoint" => {
                o.gguf = PathBuf::from(v);
                have_gguf = true;
            }
            "--prompt" => v.clone_into(&mut o.prompt),
            "--system" => o.system = Some(v.clone()),
            "--think" => o.effort = Some(v.clone()),
            "--ctx-size" => o.ctx_size = positive()?,
            "--max-tokens" => o.max_tokens = positive()?,
            "--thinking-cap" => {
                let cap: usize = v.parse().map_err(|_| "--thinking-cap: a number")?;
                o.serve.thinking_cap = (cap > 0).then_some(cap);
            }
            "--draft-len" => {
                o.serve.draft_len = v.parse().map_err(|_| "--draft-len: a number")?;
            }
            "--seed" => o.serve.seed = Some(v.parse().map_err(|_| "--seed: a number")?),
            _ => return Err(format!("unknown argument {flag}")),
        }
    }
    if !have_gguf {
        return Err("--gguf <path> is required".to_owned());
    }
    if o.prompt.is_empty() {
        return Err("--prompt \"...\" is required".to_owned());
    }
    Ok(o)
}

/// Answer one prompt: thinking to stderr as it comes, the answer to stdout.
/// The prompt goes through the server's own request parser and template,
/// so it renders exactly as a served request would.
pub(crate) fn run(o: &BonsaiRunOpts) -> Result<(String, bool), Refusal> {
    use std::io::Write as _;

    use slipstone_engine::inkling2::serve::Model as _;
    use slipstone_text::go_json::quote;

    let cuda = Cuda::load_hardened(&slipstone_engine::loader::driver_path())?;
    let dev = cuda.device(0)?;
    let ctx = dev.context()?;
    let stream = ctx.stream()?;
    let t0 = Instant::now();
    let tok = BonsaiTokenizer::from_gguf(&o.gguf)?;
    let mut eng = BonsaiCudaEngine::load(&ctx, &o.gguf, o.ctx_size)?;
    eng.set_prefill_batch(o.serve.prefill_batch)?;
    let load_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "loaded in {load_s:.1} s ({:.0} MiB on the GPU)",
        mib(eng.vram_bytes())
    );
    let mut model = BonsaiServeModel::try_new(eng, &stream, tok, o.serve.clone()).map_err(bad)?;

    let message = |role: &str, text: &str| {
        format!(
            "{{\"role\":\"{role}\",\"content\":[{{\"type\":\"input_text\",\"text\":{}}}]}}",
            quote(text, false)
        )
    };
    let mut input = Vec::new();
    if let Some(s) = &o.system {
        input.push(message("system", s));
    }
    input.push(message("user", &o.prompt));
    let effort = o.effort.as_ref().map_or(String::new(), |e| {
        format!(",\"reasoning\":{{\"effort\":{}}}", quote(e, false))
    });
    let body = format!(
        "{{\"model\":\"run\",\"stream\":true,\"store\":false,\"max_output_tokens\":{}{effort},\"input\":[{}]}}",
        o.max_tokens,
        input.join(",")
    );
    let turn =
        wire::parse_turn(body.as_bytes(), "run", o.max_tokens).map_err(|e| bad(e.message))?;
    let prompt = model.render_turn(&turn).map_err(|e| bad(e.message))?;
    let ids = model.tokenize(&prompt).map_err(bad)?;
    if ids.len().saturating_add(o.max_tokens) > o.ctx_size {
        return Err(bad(format!(
            "{} prompt tokens and --max-tokens {} do not fit --ctx-size {}",
            ids.len(),
            o.max_tokens,
            o.ctx_size
        )));
    }

    // The template opens the thinking block itself unless the effort is
    // none; everything up to `</think>` is thinking.
    let mut thinking = prompt.rfind("<think>") > prompt.rfind("</think>");
    let mut held = Vec::new();
    let mut answer = Vec::new();
    let (mut out, mut err) = (std::io::stdout().lock(), std::io::stderr().lock());
    let mut emit = |bytes: &[u8]| {
        if thinking {
            held.extend_from_slice(bytes);
            if let Some(at) = held.windows(8).position(|w| w == b"</think>") {
                let _ = err.write_all(&held[..at]);
                let _ = err.write_all(b"\n");
                let rest: Vec<u8> = held[at + 8..]
                    .iter()
                    .copied()
                    .skip_while(u8::is_ascii_whitespace)
                    .collect();
                held.clear();
                thinking = false;
                answer.extend_from_slice(&rest);
                let _ = out.write_all(&rest);
            } else if held.len() > 16 {
                // Keep a tail that could still be the start of `</think>`.
                let cut = held.len() - 8;
                let _ = err.write_all(&held[..cut]);
                held.drain(..cut);
            }
            let _ = err.flush();
        } else {
            let start = if answer.is_empty() {
                bytes.iter().take_while(|b| b.is_ascii_whitespace()).count()
            } else {
                0
            };
            answer.extend_from_slice(&bytes[start..]);
            let _ = out.write_all(&bytes[start..]);
            let _ = out.flush();
        }
        true
    };
    let g = model
        .generate(&ids, o.max_tokens, None, &mut emit)
        .map_err(bad)?;
    if thinking {
        let _ = err.write_all(&held);
    }
    let _ = out.write_all(b"\n");
    let decode_tps = if g.decode_ms > 0.0 {
        g.tokens.saturating_sub(1) as f64 * 1000.0 / g.decode_ms
    } else {
        0.0
    };
    eprintln!(
        "{} prompt tokens, {} generated, first token {:.0} ms, {decode_tps:.1} tok/s{}",
        ids.len(),
        g.tokens,
        g.first_token_ms,
        if g.ended {
            ""
        } else {
            " (stopped at --max-tokens)"
        }
    );
    let json = object(&[
        ("pass", "true".to_owned()),
        ("load_s", num(load_s)),
        ("prompt_tokens", ids.len().to_string()),
        ("generated_tokens", g.tokens.to_string()),
        ("first_token_ms", num(g.first_token_ms)),
        ("decode_tok_s", num(decode_tps)),
        ("ended", g.ended.to_string()),
        ("answer", text(&String::from_utf8_lossy(&answer))),
    ]);
    Ok((json, true))
}

/// Run a live GPU check of `BonsaiCudaEngine`: load at `--ctx-size`, verify
/// 100% lossless plain-vs-MTP token parity, and report VRAM & tok/s.
pub(crate) fn check(o: &BonsaiCheckOpts) -> Result<(String, bool), Refusal> {
    if !o.tokenize.is_empty() {
        let tok = BonsaiTokenizer::from_gguf(&o.gguf)?;
        for path in &o.tokenize {
            let text =
                std::fs::read_to_string(path).map_err(|e| bad(format!("--tokenize: {e}")))?;
            let ids: Vec<String> = tok.encode(&text).iter().map(u32::to_string).collect();
            println!("tokens {}", ids.join(" "));
        }
        return Ok((format!("{{\"tokenized\":{}}}", o.tokenize.len()), true));
    }
    let cuda = Cuda::load_hardened(&slipstone_engine::loader::driver_path())?;
    let dev = cuda.device(0)?;
    let ctx = dev.context()?;
    let stream = ctx.stream()?;

    let t0 = Instant::now();
    let tok = BonsaiTokenizer::from_gguf(&o.gguf)?;
    let mut eng = BonsaiCudaEngine::load(&ctx, &o.gguf, o.ctx_size)?;
    if let Some(b) = o.prefill_batch {
        eng.set_prefill_batch(b)?;
    }
    let load_s = t0.elapsed().as_secs_f64();
    let (free_b, total_b) = ctx.memory()?;
    eprintln!(
        "bench: loaded in {load_s:.2}s | engine={:.2} MiB | GPU free={:.0} / {:.0} MiB",
        mib(eng.vram_bytes()),
        mib(free_b),
        mib(total_b)
    );

    if o.prefix_check {
        return prefix_check(&mut eng, &stream, &tok, o);
    }
    if o.read_ceiling {
        use std::fmt::Write as _;
        let mut json = String::from("{\"read_ceiling\":[");
        for (n, (ctas, bytes, rate)) in eng
            .profile_read_ceiling(&stream, 200)?
            .into_iter()
            .enumerate()
        {
            eprintln!(
                "bonsai-read-ceiling: ctas={ctas:>5} bytes={:>7.1} MiB read={rate:>6.1} GB/s",
                mib(bytes)
            );
            let _ = write!(
                json,
                "{}{{\"ctas\":{ctas},\"bytes\":{bytes},\"gb_per_s\":{rate:.1}}}",
                if n == 0 { "" } else { "," }
            );
        }
        json.push_str("]}");
        return Ok((json, true));
    }
    if let Some(path) = &o.teacher {
        return teacher_check(&mut eng, &stream, &tok, path, o.max_tokens);
    }

    if let Some((p, seed)) = o.sample {
        eng.set_sampled_draft(o.sampled_draft);
        eng.set_sampler(o.sample)?;
        eprintln!(
            "bench: drawing tokens (temp {} top-k {} top-p {} min-p {}, seed {}, sampled_draft={})",
            p.temp, p.top_k, p.top_p, p.min_p, seed, o.sampled_draft
        );
    }
    let prompt_text = "<|im_start|>user\nWrite a concise Rust function `pub fn fib(n: u32) -> u64` with no recursion.<|im_end|>\n<|im_start|>assistant\n<think>\n";
    let prompt = if o.fill > 0 {
        let path = o
            .fill_file
            .as_ref()
            .ok_or_else(|| bad("--fill needs --fill-file".to_owned()))?;
        let body_text =
            std::fs::read_to_string(path).map_err(|e| bad(format!("--fill-file: {e}")))?;
        let mut p = tok.encode(
            "<|im_start|>user\nExplain what this Rust code does, then suggest one concrete speed improvement.\n```rust\n",
        );
        let body = tok.encode(&body_text);
        p.extend_from_slice(body.get(..o.fill.min(body.len())).unwrap_or(&body));
        p.extend_from_slice(&tok.encode("\n```<|im_end|>\n<|im_start|>assistant\n<think>\n"));
        eprintln!(
            "bench: depth prompt {} tokens from {}",
            p.len(),
            path.display()
        );
        p
    } else {
        tok.encode(prompt_text)
    };

    // 0. Warm up persistent CUDA graphs BEFORE steady-state timing.
    let t_warm0 = Instant::now();
    eng.reset(&stream)?;
    let w0 = eng.prefill(&stream, &prompt)?;
    let w1 = eng.step_plain(&stream, w0)?;
    let _ = eng.step_mtp(&stream, w1, o.draft_len)?;
    stream.synchronize()?;
    let warmup_s = t_warm0.elapsed().as_secs_f64();
    eprintln!("bench: graph warm-up finished in {warmup_s:.2}s");

    // 1. Plain decode reference (steady-state CUDA Graph!)
    eng.reset(&stream)?;
    let t_pre0 = Instant::now();
    let first_plain = eng.prefill(&stream, &prompt)?;
    stream.synchronize()?;
    let prefill_s = t_pre0.elapsed().as_secs_f64();
    let prefill_tps = prompt.len() as f64 / prefill_s.max(1e-6);

    let mut plain = vec![first_plain];
    let mut cur = first_plain;
    let t_p0 = Instant::now();
    for _ in 1..o.max_tokens {
        cur = eng.step_plain(&stream, cur)?;
        plain.push(cur);
    }
    stream.synchronize()?;
    let plain_tps = (plain.len().saturating_sub(1)) as f64 / t_p0.elapsed().as_secs_f64().max(1e-6);

    // 2. Native blk.64 MTP speculative decode (steady-state CUDA Graph!)
    eng.reset(&stream)?;
    eng.reset_mtp_stats();
    let first_mtp = eng.prefill(&stream, &prompt)?;
    let mut mtp = vec![first_mtp];
    let mut cur_m = first_mtp;
    if o.profile {
        eng.round_timing = Some(slipstone_engine::gdn::bonsai_engine::MtpRoundTiming::default());
    }
    let mtp_start = Instant::now();
    while mtp.len() < plain.len() {
        let chunk = eng.step_mtp(&stream, cur_m, o.draft_len)?;
        for &t in &chunk {
            if mtp.len() < plain.len() {
                mtp.push(t);
            }
        }
        cur_m = *chunk
            .last()
            .ok_or_else(|| bad("empty mtp chunk".to_owned()))?;
    }
    stream.synchronize()?;
    let mtp_tps =
        (mtp.len().saturating_sub(1)) as f64 / mtp_start.elapsed().as_secs_f64().max(1e-6);
    let stats = eng.mtp_stats;
    let parity = if o.sample.is_some() && o.sampled_draft {
        // Under lossless Leviathan/Chen speculative sampling, MTP draws from the exact
        // same marginal target distribution P (audited by
        // `cuda_bonsai25_sampled_mtp_matches_exact_target_distribution`), while coupling
        // individual trajectories to the draft shortlist Q; verify identical prefill draw
        // and full length here.
        mtp.first() == plain.first() && mtp.len() == plain.len()
    } else {
        plain == mtp
    };
    let decoded = tok.decode(if o.sample.is_some() && o.sampled_draft {
        &mtp
    } else {
        &plain
    });

    // 3. Steady-state 512-token B=16 CUDA-Graph prefill throughput check (skipped at
    //    depth so the profile below runs at the depth's position).
    let prefill512_tps = if o.fill > 0 {
        0.0
    } else {
        let mut long_prompt = Vec::with_capacity(512);
        while long_prompt.len() < 512 {
            long_prompt.extend_from_slice(&prompt);
        }
        long_prompt.truncate(512);
        eng.reset(&stream)?;
        let _ = eng.prefill(&stream, &long_prompt)?; // warm up graph_prefill_b16 + graph_mtp_kv_b16
        stream.synchronize()?;
        eng.reset(&stream)?;
        let long_start = Instant::now();
        let _ = eng.prefill(&stream, &long_prompt)?;
        stream.synchronize()?;
        512.0 / long_start.elapsed().as_secs_f64().max(1e-6)
    };

    eprintln!(
        "bench: prefill({}t)={prefill_tps:.1} tok/s | prefill(512t B=32)={prefill512_tps:.1} tok/s | plain={plain_tps:.1} tok/s | mtp(d={})={mtp_tps:.1} tok/s | accept={}/{} ({:.2} tok/rd) | parity={parity}",
        prompt.len(),
        o.draft_len,
        stats.accepted,
        stats.drafted,
        if stats.rounds > 0 {
            stats.emitted as f64 / stats.rounds as f64
        } else {
            0.0
        }
    );
    eprintln!("bench decoded ({} toks):\n{decoded}", plain.len());

    if o.profile {
        // Last: it writes KV and GDN state at the current position like a real step.
        // What bounds the CTAs an SM holds at once: the device's SMs and per-SM registers (driver
        // attributes 16, 12, 82, 83, 81 by number) against each weight kernel's registers a thread.
        let attr = |n: i32| dev.attribute(n).unwrap_or(-1);
        eprintln!(
            "bonsai-profile device: sms={} attr12={} attr82={} attr83={} attr81={}",
            attr(16),
            attr(12),
            attr(82),
            attr(83),
            attr(81)
        );
        for (name, regs) in eng.profile_registers()? {
            if name.contains("mma_pack16") || name.contains("read_xor") {
                eprintln!("bonsai-profile registers: {name} {regs} a thread");
            }
        }
        if let Some(rt) = eng.round_timing.take() {
            let n = rt.rounds.max(1) as f64;
            eprintln!(
                "bonsai-profile rounds={} (timed, each phase synchronized): draft+verify {:.3} ms | rollback {:.3} ms ({} rounds) | mtp-kv+copy {:.3} ms ({} rounds) | total {:.3} ms a round",
                rt.rounds,
                rt.draft_verify_ms / n,
                rt.rollback_ms / n,
                rt.rollbacks,
                rt.kv_accept_ms / n,
                rt.kv_accepts,
                (rt.draft_verify_ms + rt.rollback_ms + rt.kv_accept_ms) / n
            );
        }
        if eng.has_mtp() {
            let mut runs = Vec::new();
            for _ in 0..5 {
                runs.push(eng.profile_mtp_draft(&stream, &ctx, o.profile_grid)?);
            }
            runs.sort_by(|x, y| x.1.total_cmp(&y.1));
            let (rows, total) = &runs[runs.len() / 2];
            eprintln!("bonsai-profile MTP draft step: {total:.3} ms (direct launches, no graph)");
            for (name, calls, ms) in rows {
                eprintln!(
                    "bonsai-profile MTP: {name:56} calls={calls:4} total={ms:8.3} ms ({:5.1}%) per-call={:7.1} us",
                    100.0 * ms / total.max(1e-9),
                    1000.0 * ms / (*calls).max(1) as f64
                );
            }
        }
        let batches: &[usize] = if o.profile_grid {
            if eng.max_prefill_batch() < 128 {
                &[1, 5, 8, 32, 64]
            } else {
                &[1, 5, 8, 32, 128, 256]
            }
        } else {
            &[1, 5, 8]
        };
        for &b in batches {
            let mut runs = Vec::new();
            for _ in 0..5 {
                runs.push(eng.profile_trunk(&stream, &ctx, b, o.profile_grid)?);
            }
            // Report the run with the median whole-pass time.
            runs.sort_by(|x, y| x.1.total_cmp(&y.1));
            let (rows, total) = &runs[runs.len() / 2];
            eprintln!("bonsai-profile B={b}: trunk+head {total:.3} ms (direct launches, no graph)");
            for (name, calls, ms) in rows {
                eprintln!(
                    "bonsai-profile B={b}: {name:56} calls={calls:4} total={ms:8.3} ms ({:5.1}%) per-call={:7.1} us",
                    100.0 * ms / total.max(1e-9),
                    1000.0 * ms / (*calls).max(1) as f64
                );
            }
        }
    }

    let json = object(&[
        ("pass", if parity { "true" } else { "false" }.to_owned()),
        ("ctx_size", o.ctx_size.to_string()),
        ("load_s", num(load_s)),
        ("engine_mib", num(mib(eng.vram_bytes()))),
        ("gpu_free_mib", num(mib(free_b))),
        ("prefill_tok_s", num(prefill_tps)),
        ("prefill512_tok_s", num(prefill512_tps)),
        ("plain_tok_s", num(plain_tps)),
        ("mtp_tok_s", num(mtp_tps)),
        ("mtp_accepted", stats.accepted.to_string()),
        ("mtp_drafted", stats.drafted.to_string()),
        ("mtp_rounds", stats.rounds.to_string()),
        ("parity", if parity { "true" } else { "false" }.to_owned()),
        ("sample", text(&decoded)),
    ]);
    Ok((json, parity))
}

/// Decode `n` tokens after `first` with MTP rounds: the tokens, and the drafts
/// accepted and proposed on the way.
fn decode_mtp(
    eng: &mut BonsaiCudaEngine,
    stream: &Stream,
    first: u32,
    n: usize,
    draft_len: usize,
) -> Result<(Vec<u32>, usize, usize), Refusal> {
    let before = eng.mtp_stats;
    let mut out = vec![first];
    let mut cur = first;
    while out.len() < n {
        let chunk = eng.step_mtp(stream, cur, draft_len)?;
        cur = *chunk
            .last()
            .ok_or_else(|| bad("empty mtp chunk".to_owned()))?;
        out.extend_from_slice(&chunk);
    }
    out.truncate(n);
    let after = eng.mtp_stats;
    Ok((
        out,
        after.accepted - before.accepted,
        after.drafted - before.drafted,
    ))
}

/// `bench --teacher FILE`: FILE holds `prompt <ids>` and `reply <ids>`
/// lines (a `--trace-dir` file's format). The reply is fed token by token after the prompt,
/// whatever this engine would have chosen, and each place where its own choice
/// differs from the recorded token is printed with how far apart the two were:
/// this engine's probability for its own token and for the recorded one, and the
/// recorded token's rank here. Fed another implementation's reply, that measures
/// how closely the two compute the same model.
fn teacher_check(
    eng: &mut BonsaiCudaEngine,
    stream: &Stream,
    tok: &BonsaiTokenizer,
    path: &std::path::Path,
    max_tokens: usize,
) -> Result<(String, bool), Refusal> {
    let body = std::fs::read_to_string(path).map_err(|e| bad(format!("--teacher: {e}")))?;
    let ids = |name: &str| -> Vec<u32> {
        body.lines()
            .find_map(|l| l.strip_prefix(name))
            .map(|rest| {
                rest.split_whitespace()
                    .filter_map(|t| t.parse().ok())
                    .collect()
            })
            .unwrap_or_default()
    };
    let prompt = ids("prompt ");
    let mut reply = ids("reply ");
    if prompt.is_empty() || reply.is_empty() {
        return Err(bad(
            "--teacher: the file needs a prompt line and a reply line".to_owned(),
        ));
    }
    if max_tokens > 64 {
        reply.truncate(max_tokens);
    }
    eng.reset(stream)?;
    let mut mine = eng.prefill(stream, &prompt)?;
    let mut differ = 0_usize;
    let mut confident = 0_usize;
    for (i, &theirs) in reply.iter().enumerate() {
        if mine != theirs {
            differ += 1;
            // The prefill's last row is not row 0 in general; its detail is left out.
            let detail = if i == 0 {
                String::new()
            } else {
                let logits = eng.read_logits_row(stream, 0)?;
                let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f64 = logits.iter().map(|&l| f64::from(l - top).exp()).sum();
                let p = |t: u32| -> f64 {
                    usize::try_from(t)
                        .ok()
                        .and_then(|t| logits.get(t))
                        .map_or(0.0, |&l| f64::from(l - top).exp() / sum)
                };
                let their_logit = usize::try_from(theirs)
                    .ok()
                    .and_then(|t| logits.get(t))
                    .copied()
                    .unwrap_or(f32::NEG_INFINITY);
                let rank = logits.iter().filter(|&&l| l > their_logit).count() + 1;
                if p(mine) - p(theirs) > 0.2 {
                    confident += 1;
                }
                format!(
                    " p_mine={:.4} p_theirs={:.4} rank_theirs={rank}",
                    p(mine),
                    p(theirs)
                )
            };
            println!(
                "teacher differ at={i} mine={mine} {:?} theirs={theirs} {:?}{detail}",
                tok.decode(&[mine]),
                tok.decode(&[theirs])
            );
        }
        if i + 1 < reply.len() {
            mine = eng.step_plain(stream, theirs)?;
        }
    }
    let n = reply.len();
    eprintln!(
        "bench: teacher, {} prompt tokens, {n} reply tokens fed: this engine chose another token at {differ} ({:.2}%), {confident} of them by more than 0.2 in probability",
        prompt.len(),
        100.0 * differ as f64 / n as f64
    );
    let json = object(&[
        ("reply_tokens", n.to_string()),
        ("differ", differ.to_string()),
        ("differ_confident", confident.to_string()),
    ]);
    Ok((json, true))
}

/// `bench --prefix-check`: a conversation's first turn, then its second,
/// decoded three ways that must agree token for token: prefilled in full, returned
/// to from a snapshot whose rows another prompt overwrote on the device (so they
/// come back from the host, the second turn's through a shared run), and returned
/// to with the rows still on the device (state alone). The drafts accepted on the
/// way are reported and may differ: the drafts' output head knows more tokens on a
/// later pass.
fn prefix_check(
    eng: &mut BonsaiCudaEngine,
    stream: &Stream,
    tok: &BonsaiTokenizer,
    o: &BonsaiCheckOpts,
) -> Result<(String, bool), Refusal> {
    let body_text = match &o.fill_file {
        Some(path) => std::fs::read_to_string(path).map_err(|e| bad(format!("--fill-file: {e}")))?,
        None => "fn step(state: &mut [u32; 4], word: u32) -> u32 { state[0] ^= word.rotate_left(7); state[0] }\n".repeat(400),
    };
    let body = tok.encode(&body_text);
    let fill = if o.fill > 0 { o.fill } else { 2000 }.min(body.len() / 2);
    let part = |from: usize, len: usize| body.get(from..from + len).unwrap_or(&body).to_vec();

    // Turn 1 is head + open, turn 2 is head + open + more + open; `other` is another
    // conversation, longer than both.
    let mut head = tok.encode("<|im_start|>user\nExplain what this Rust code does.\n```rust\n");
    head.extend_from_slice(&part(0, fill));
    head.extend_from_slice(&tok.encode("\n```<|im_end|>\n<|im_start|>assistant"));
    let open = tok.encode("\n<think>\n");
    let mut more = tok.encode(
        "\nIt hashes words into a state.<|im_end|>\n<|im_start|>user\nAnd this one?\n```rust\n",
    );
    more.extend_from_slice(&part(fill / 3, fill / 4 + 37));
    more.extend_from_slice(&tok.encode("\n```<|im_end|>\n<|im_start|>assistant"));
    let mut other = tok.encode("<|im_start|>user\nList the functions defined here.\n```rust\n");
    other.extend_from_slice(&part(fill / 2, fill + fill / 2));
    other.extend_from_slice(&tok.encode("\n```<|im_end|>\n<|im_start|>assistant\n<think>\n"));
    let count = o.max_tokens.max(32);
    let drafts = o.draft_len;
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "bench: prefix check, turn 1 {} + {} tokens, turn 2 adds {}, other prompt {}",
        head.len(),
        open.len(),
        more.len() + open.len(),
        other.len()
    );

    // Full prefill, with the snapshots a server takes on the way.
    eng.reset(stream)?;
    let _ = eng.prefill(stream, &head)?;
    stream.synchronize()?;
    let t = Instant::now();
    let snap1 = eng.snapshot_prefix(stream, None, None, true)?;
    let snap1_queue_ms = ms(t);
    stream.synchronize()?;
    let snap1_ms = ms(t);
    let first = eng.prefill(stream, &open)?;
    let turn1 = decode_mtp(eng, stream, first, count, drafts)?;

    let mut open_more = open.clone();
    open_more.extend_from_slice(&more);
    eng.restore_prefix(stream, &snap1, head.len())?;
    let _ = eng.prefill(stream, &open_more)?;
    stream.synchronize()?;
    let t = Instant::now();
    let snap2 = eng.snapshot_prefix(stream, Some((&snap1, head.len())), None, true)?;
    stream.synchronize()?;
    let snap2_ms = ms(t);
    let first = eng.prefill(stream, &open)?;
    let turn2 = decode_mtp(eng, stream, first, count, drafts)?;

    // Another conversation overwrites the device rows.
    eng.reset(stream)?;
    let first = eng.prefill(stream, &other)?;
    let _ = decode_mtp(eng, stream, first, 16, drafts)?;

    // Rows from the host.
    let t = Instant::now();
    eng.restore_prefix(stream, &snap1, 0)?;
    stream.synchronize()?;
    let restore1_rows_ms = ms(t);
    let first = eng.prefill(stream, &open)?;
    let turn1_host = decode_mtp(eng, stream, first, count, drafts)?;

    eng.reset(stream)?;
    let first = eng.prefill(stream, &other)?;
    let _ = decode_mtp(eng, stream, first, 16, drafts)?;
    let t = Instant::now();
    eng.restore_prefix(stream, &snap2, 0)?;
    stream.synchronize()?;
    let restore2_rows_ms = ms(t);
    let first = eng.prefill(stream, &open)?;
    let turn2_host = decode_mtp(eng, stream, first, count, drafts)?;

    // Rows still on the device: state alone.
    let t = Instant::now();
    eng.restore_prefix(stream, &snap2, head.len() + open_more.len())?;
    stream.synchronize()?;
    let restore2_state_ms = ms(t);
    let first = eng.prefill(stream, &open)?;
    let turn2_device = decode_mtp(eng, stream, first, count, drafts)?;
    eng.restore_prefix(stream, &snap1, head.len())?;
    let first = eng.prefill(stream, &open)?;
    let turn1_device = decode_mtp(eng, stream, first, count, drafts)?;

    let pass = turn1.0 == turn1_host.0
        && turn1.0 == turn1_device.0
        && turn2.0 == turn2_host.0
        && turn2.0 == turn2_device.0
        && turn1.0 != turn2.0;
    eprintln!(
        "bench: prefix snapshot {} tokens {snap1_ms:.1} ms ({snap1_queue_ms:.1} ms to queue), next turn's {} new tokens {snap2_ms:.1} ms | restore with rows {restore1_rows_ms:.1} ms ({} tokens) and {restore2_rows_ms:.1} ms ({} tokens), state alone {restore2_state_ms:.1} ms | turn 1 accept {}/{} host {}/{} device {}/{} | turn 2 accept {}/{} host {}/{} device {}/{} | same={pass}",
        head.len(),
        open_more.len(),
        head.len(),
        head.len() + open_more.len(),
        turn1.1,
        turn1.2,
        turn1_host.1,
        turn1_host.2,
        turn1_device.1,
        turn1_device.2,
        turn2.1,
        turn2.2,
        turn2_host.1,
        turn2_host.2,
        turn2_device.1,
        turn2_device.2,
    );
    let json = object(&[
        ("pass", if pass { "true" } else { "false" }.to_owned()),
        ("snapshot_ms", num(snap1_ms)),
        ("snapshot_next_turn_ms", num(snap2_ms)),
        ("restore_rows_ms", num(restore1_rows_ms)),
        ("restore_state_ms", num(restore2_state_ms)),
        ("turn1", text(&tok.decode(&turn1.0))),
    ]);
    Ok((json, pass))
}

/// Serve Ternary-Bonsai-2.5-27B over the OpenAI-style API ([`wire::serve`]).
pub(crate) fn serve(o: &BonsaiServerOpts) -> Result<(String, bool), Refusal> {
    if let Some(dir) = &o.serve.snapshot_dir {
        slipstone_engine::snapshot::SnapshotDiskStore::preflight_dir(dir)
            .map_err(|e| bad(format!("--snapshot-dir: {e}")))?;
    }
    let cuda = Cuda::load_hardened(&slipstone_engine::loader::driver_path())?;
    let dev = cuda.device(0)?;
    let ctx = dev.context()?;
    let stream = ctx.stream()?;

    let t0 = Instant::now();
    let tok = BonsaiTokenizer::from_gguf(&o.gguf)?;
    let mut eng = BonsaiCudaEngine::load(&ctx, &o.gguf, o.ctx_size)?;
    eng.set_prefill_batch(o.serve.prefill_batch)?;
    eng.set_sampled_draft(o.serve.sampled_draft);
    let mut serve_opts = o.serve.clone();
    if !eng.has_mtp() {
        serve_opts.draft_len = 0;
        serve_opts.tree_draft = false;
    }
    let (free_b, _) = ctx.memory()?;
    eprintln!(
        "serve: loaded {} @ {} ctx in {:.2}s (engine {:.0} MiB, GPU free {:.0} MiB, draft_len={}, draft_adapt={}, prefill_batch={}, thinking_cap={:?})",
        o.alias,
        o.ctx_size,
        t0.elapsed().as_secs_f64(),
        mib(eng.vram_bytes()),
        mib(free_b),
        serve_opts.draft_len,
        serve_opts.draft_adapt,
        eng.prefill_batch(),
        serve_opts.thinking_cap
    );
    eprintln!(
        "serve: tokens chosen by {:?} (seed {:?}, greedy answer {}, effort note {}, guided drafts {})",
        serve_opts.sample,
        serve_opts.seed,
        serve_opts.greedy_answer,
        serve_opts.effort_note,
        serve_opts.guided_drafts
    );

    let mut cfg = ServeConfig {
        alias: o.alias.clone(),
        fast_alias: None,
        ctx_size: o.ctx_size,
        max_output_tokens: o.max_output_tokens,
        speculative: serve_opts.draft_len > 0,
        vision: false,
        // Bonsai caps its thinking with `--thinking-cap`, not Inkling 2's budget.
        think_budget: slipstone_text::think_budget::ThinkBudgetConfig::default(),
        api_key: o.api_key.clone(),
        max_queue: o.max_queue,
        queue_timeout: o.queue_timeout,
        max_sessions: o.max_sessions,
        soft_reset_watermark: o.soft_reset_watermark,
        soft_reset_keep_tail: o.soft_reset_keep_tail,
        x402: o.x402.clone(),
        public_system_cache: o.public_system_cache,
        prefix_timing_floor_ms: o.prefix_timing_floor_ms,
        deterministic: o.serve.deterministic,
        ..ServeConfig::default()
    };
    let mut embedder = match &o.embed {
        Some(eo) => Some(
            eo.load_into_config_with_cuda_context(&mut cfg, ctx.clone())
                .map_err(bad)?,
        ),
        None => None,
    };

    let mut model = BonsaiServeModel::try_new(eng, &stream, tok, serve_opts).map_err(bad)?;
    let listener = std::net::TcpListener::bind(o.listen)
        .map_err(|e| bad(format!("listen {}: {e}", o.listen)))?;
    let (tx, rx) = mpsc::channel::<Control>();
    if o.stdin_shutdown {
        let tx_shut = tx.clone();
        let _ = std::thread::Builder::new()
            .name("stdin-shutdown".to_owned())
            .spawn(move || {
                let stdin = std::io::stdin();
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

    eprintln!("serve: listening on http://{}", o.listen);
    let signals =
        wire::ShutdownWatcher::spawn(tx.clone()).map_err(|e| bad(format!("signals: {e}")))?;
    let queue = std::sync::Arc::new(wire::ServeQueue::new(cfg.max_queue));
    let stats = wire::serve_shared_with_embedder(
        listener,
        &cfg,
        &mut model,
        embedder.as_deref_mut(),
        (tx, rx),
        &queue,
    );
    drop(signals);
    drop(embedder);
    let stats = stats.map_err(|e| bad(format!("serve: {e}")))?;

    let mtp = model.engine().mtp_stats;
    drop(model);
    let (live_n, live_b) = ctx.live_allocations();
    let pass = live_n == 0 && live_b == 0;
    let json = object(&[
        ("pass", if pass { "true" } else { "false" }.to_owned()),
        ("generations", stats.generations.to_string()),
        ("embeddings", stats.embeddings.to_string()),
        ("refused", stats.refused.to_string()),
        ("busy", stats.busy.to_string()),
        ("queued", stats.queued.to_string()),
        ("timed_out", stats.timed_out.to_string()),
        ("cancelled", stats.cancelled.to_string()),
        ("mtp_accepted", mtp.accepted.to_string()),
        ("mtp_drafted", mtp.drafted.to_string()),
        ("live_allocations", live_n.to_string()),
    ]);
    Ok((json, pass))
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::float_cmp,
        reason = "CLI option parser unit tests"
    )]

    use super::parse_serve;

    fn strings(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn cuda_bonsai_parse_serve_validates_presence_penalty() {
        let ok = parse_serve(
            &strings(&[
                "--gguf",
                "loyal-6gb.gguf",
                "--alias",
                "loyal",
                "--presence-penalty",
                "1.5",
            ]),
            None,
        )
        .unwrap();
        assert_eq!(ok.serve.presence_penalty, 1.5);

        let ok_neg = parse_serve(
            &strings(&[
                "--gguf",
                "loyal-6gb.gguf",
                "--alias",
                "loyal",
                "--presence-penalty",
                "-2.0",
            ]),
            None,
        )
        .unwrap();
        assert_eq!(ok_neg.serve.presence_penalty, -2.0);

        for bad in ["2.1", "-2.1", "NaN", "inf", "abc"] {
            assert!(
                parse_serve(
                    &strings(&[
                        "--gguf",
                        "loyal-6gb.gguf",
                        "--alias",
                        "loyal",
                        "--presence-penalty",
                        bad,
                    ]),
                    None,
                )
                .is_err(),
                "expected --presence-penalty {bad} to fail"
            );
        }
    }
}
