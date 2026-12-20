//! `slipstone`: run, serve and benchmark NemoChonk-Nano-95B-A7B, Qwen4-35B-A3B,
//! Nanbeige4.3-3B, Loyal 6GB, Ternary-Bonsai-2.5-27B, Inkling 2 Mini, and
//! EmbeddingGemma-2 on NVIDIA CUDA, Apple Silicon Metal 4, and CPU SIMD.
//!
//! This file only reads the command and the model path and hands the rest
//! to the backend's runner in its own spelling: `--model` becomes
//! `--checkpoint` (an Inkling checkpoint directory) or `--gguf` (a Bonsai
//! file), `--bind` becomes `--listen`, and `serve` gets the model's default
//! alias when it is not given. The server's key is the runners' own
//! business: each serve parser reads `--api-key` from its parsed options
//! and falls back to `SLIPSTONE_API_KEY` (refusing a set but empty or
//! invalid value), and refuses a non-loopback `--bind` without a key.
#![forbid(unsafe_code)]

use std::path::Path;
use std::process::ExitCode;

#[cfg(target_os = "linux")]
mod cuda;
mod doctor;
mod embed_cli;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "metal/run.rs"]
mod metal;
mod nanbeige_cli;
mod nemochonk_cli;
mod qwen4_cli;
mod repack;
#[cfg_attr(
    not(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))),
    allow(dead_code, reason = "only the GPU runners report through it")
)]
mod report;
mod scan_cli;
mod trace_cli;

const HELP: &str = "\
slipstone runs NemoChonk-Nano-95B-A7B (Mistral 5 Preview MXFP4 Shortcut MoE),
Qwen4-35B-A3B / Thulite 35B-A3B (MoE + Engram), Nanbeige4.3-3B (looped + DFlash2),
Loyal 6GB, Ternary-Bonsai-2.5-27B, Inkling 2 Mini, and EmbeddingGemma-2 on
NVIDIA CUDA, Apple Silicon Metal 4, and CPU SIMD.

usage:
  slipstone run    --model <path> --prompt \"...\"
  slipstone serve  (--model <path> | --embed-model <dir>) [--bind 127.0.0.1:8080] [--allow-remote] [--api-key <key>]
  slipstone embed  --model <dir> --input \"...\" [--dimensions N] [--device auto|cpu|cuda|metal]
  slipstone bench  --model <path> [--out <json>]
  slipstone check  --model <dir> [--bind 127.0.0.1:8080]
  slipstone repack (--src <ollama-manifest-or-blob> | --hf <dir>) --out <dir>
  slipstone doctor [--cuda-driver <path>]
  slipstone scan   <path> [--expect-template-sha256 <hex>] [--strict] [--out <json>]
  slipstone trace  <record|compare|inspect> ...

<path> is a Qwen4/Nanbeige/Bonsai/Loyal .gguf file, a NemoChonk-Nano-95B-A7B
safetensors directory (params.json + tekken.json), or an Inkling 2 Mini
checkpoint directory made by `slipstone repack`.

`slipstone help <command>` lists a command's flags.
";

const HELP_RUN: &str = "\
slipstone run --model <path> --prompt \"...\" [--max-tokens N] [--think LEVEL]

Answers one prompt. The answer goes to stdout; thinking and timings go to
stderr.

  --model <path>    Qwen4/Nanbeige/Bonsai/Loyal .gguf, NemoChonk safetensors dir, or Inkling checkpoint dir
  --draft-gguf <p>  Nanbeige: optional official DFlash2 block-diffusion drafter GGUF
  --engram-overlay <p>  Qwen4: optional 0700 SLIPENGR Sovereign Engram Overlay file
  --mtp             Qwen4/NemoChonk: enable embedded native MTP speculative decoding
  --expert-vram-mib N   NemoChonk: GPU Expert LRU cache budget in MiB (`0` = auto-size)
  --no-mxfp8        NemoChonk: keep spine projections in BF16 instead of MXFP8
  --prompt \"...\"    the user message
  --max-tokens N    longest answer, in tokens
  --think LEVEL     none, low, medium, high, max or xhigh (Metal Bonsai `run`
                    toggles thinking off for `none` and on otherwise)
  --ctx-size N      context window (default 32768 Bonsai, 131072 Inkling CUDA,
                    262144 Inkling Metal, 16384 Nanbeige, 4096 Qwen4/NemoChonk)
  --kv-quant MODE   Nanbeige: KV cache precision (`f16` default or `q8_0` ~47% smaller)
  --draft-len N     speculative MTP draft length (Bonsai 0..=7 default 7; Qwen4 0..=4 default 1; NemoChonk 0..=3 default 3 with --mtp)
  --no-draft-adapt  Bonsai (Metal): keep fixed --draft-len instead of adapting
  --no-mtp          Bonsai (Metal): skip loading blk.64 MTP weights and KV cache
  --sample          Bonsai/Nanbeige: enable model-recommended sampling
  --sampled-draft   Bonsai (Metal) / Nanbeige: Leviathan/Chen sampled verification
  --early-loop-draft Nanbeige: zero-weight pipelined early-loop self-speculation (2-loop)
  --tree-draft      Bonsai (Metal): Twig-8A tree verification (8 nodes, depth <= 4)
  --scan-policy M   opt-in pre-flight metadata supply-chain scan (`off`, `warn`,
                    `strict`; default `off`; `strict` blocks High/Critical)
  --out <json>      Inkling: also write the result as JSON
";

const HELP_SERVE: &str = "\
slipstone serve --model <path> [--bind 127.0.0.1:8080] [--allow-remote] [--api-key <key>]

Serves an OpenAI-style API on one GPU, with one active generation and a
bounded FIFO for waiting requests:

  GET  /health                 open, even with a key
  GET  /v1/stats               live telemetry (memory, latency, cache, spec)
  GET  /v1/models
  POST /v1/responses           streaming only (stream: true; store: true needs --max-sessions)
  POST /v1/chat/completions    streaming SSE or one JSON reply
  POST /v1/embeddings          OpenAI-compatible text embeddings (when --embed-model is set)

  --model <path>        Qwen4/Nanbeige/Bonsai/Loyal .gguf, NemoChonk safetensors dir, or Inkling checkpoint dir
  --engram-overlay <p>  Qwen4: optional 0700 SLIPENGR Sovereign Engram Overlay file
  --mtp                 Qwen4/NemoChonk: enable embedded native MTP speculative decoding
  --expert-vram-mib N   NemoChonk: GPU Expert LRU cache budget in MiB (`0` = auto-size)
  --no-mxfp8            NemoChonk: keep spine projections in BF16 instead of MXFP8
  --embed-model <dir>   EmbeddingGemma-2 Hugging Face directory (standalone or co-hosted)
  --embed-alias <name>  public alias for /v1/embeddings (default directory name)
  --embed-device MODE   embedding device (`auto`, `cpu`, `cuda`, `metal`; default `auto`)
  --embed-max-tokens N  per-input token cap for /v1/embeddings (4 to 32768, default 8192)
  --bind <addr:port>    where to listen (default 127.0.0.1:8080)
  --allow-remote        allow an address other than loopback (requires a key)
  --api-key <key>       require `Authorization: Bearer <key>` (16 to 512 bytes
                        of printable ASCII, no spaces); SLIPSTONE_API_KEY sets
                        it without putting it on the command line
  --alias <name>        model name clients send (default bonsai-2.5-27b,
                        inkling-2-mini, nanbeige4.3-3b, qwen4-35b-a3b, or
                        nemochonk-nano-95b; requests with another name get 404)
  --ctx-size N          context window (default 262144 CUDA / Inkling Metal,
                        65536 Bonsai Metal, 32768 Nanbeige, 16384 Qwen4/NemoChonk;
                        use 196608 for Inkling on 16 GB CUDA)
  --kv-quant MODE       Nanbeige: KV cache precision (`f16` default or `q8_0` ~47% smaller)
  --max-output-tokens N longest reply
  --thinking-cap N      Bonsai/Nanbeige/Qwen4/NemoChonk: thinking token cap
                        (`0` = unlimited; default 14336 on Bonsai/Qwen4/NemoChonk)
  --draft-gguf <gguf>   Nanbeige: official DFlash2 drafter GGUF; Inkling: dspark drafter GGUF
  --dflash2-dir <dir>   Inkling (Metal): the DFlash2 speculative drafter folder
  --dflash2-softcap F   Inkling (Metal): DFlash2 softcap (30.0 for public build)
  --draft <mode>        Inkling (Metal): dflash2, dspark, lookup or none
  --max-rows N          Inkling (Metal): prefill chunk rows (default 128)
  --mmproj <gguf>       Inkling: the vision tower GGUF, for image inputs
  --draft-len N         speculative draft length (Bonsai 0..=7 default 7;
                        Qwen4 0..=4 default 1 with --mtp; NemoChonk 0..=3 default 3
                        with --mtp; Inkling 1..=7 or `auto` on Metal)
  --draft-adapt         Bonsai: adapt MTP draft length (on by default;
                        --no-draft-adapt keeps a fixed draft length)
  --no-mtp              Bonsai (Metal): skip loading blk.64 MTP weights and KV
  --sample              Bonsai/Loyal: default to the model's recommended
                        sampling when a request omits sampling fields
                        (per-request sampling fields apply either way)
  --presence-penalty F  Bonsai/Loyal: server-default presence_penalty (-2.0..=2.0,
                        default 0.0; e.g. 1.5 for Loyal 6GB tool calls)
  --sampled-draft       Bonsai/Nanbeige: Leviathan/Chen sampled speculative verification
  --early-loop-draft    Nanbeige: zero-weight pipelined early-loop self-speculation (2-loop)
  --tree-draft          Bonsai (Metal): Twig-8A tree verification (8 nodes, depth <= 4)
  --prefix-slots N      Bonsai/Nanbeige/Qwen4/NemoChonk: scope-isolated RAM prefix cache slots (default 4)
  --prefix-ram-mib N    Bonsai/Nanbeige/Qwen4/NemoChonk: RAM cap in MiB for prefix snapshots
                        (default 2048 Bonsai, 1024 Nanbeige/Qwen4/NemoChonk)
  --prefix-codec MODE   Bonsai: .slipsnap prefix compression (`none`, `lossless`,
                        `balanced`, `compact`; default `none`)
  --snapshot-dir <dir>  Bonsai: optional directory for 0600 .slipsnap disk hibernation
  --snapshot-dir-mib N  Bonsai: disk budget in MiB for --snapshot-dir (default 4096)
  --adapter-dir <dir>   Bonsai/Nanbeige/Qwen4: optional 0700 directory for hot-swap LoRA adapters
  --max-adapters N      Bonsai/Nanbeige/Qwen4: resident LoRA adapters cached in RAM (1 to 64, default 8)
  --public-system-cache Bonsai/Nanbeige/Qwen4/NemoChonk: opt-in public system-prompt-only prefix cache tier for
                        X-Slipstone-Cache-Policy: public-system-only
  --prefix-timing-floor-ms N  Bonsai/Nanbeige: pad fast prefix-cache TTFT up to N ms (0 to 60000;
                        redacts cached_tokens in client usage while active)
  --deterministic       Bonsai/Nanbeige/Qwen4/NemoChonk: single-token SamePath deterministic mode (disables
                        speculation and lossy snapshots; emits X-Slipstone-Deterministic)
  --max-queue N         waiting requests allowed (0 to 32, default 8)
  --queue-timeout-s S   seconds a request may wait (1 to 3600, default 60)
  --max-sessions N      stored /v1/responses token-ID sessions (0 to 256, default 0)
  --soft-reset-watermark N  opt-in /v1/responses context rollover watermark in tokens
                        (0 = off; requires --max-sessions > 0; < --ctx-size)
  --soft-reset-keep-tail N  target recent-turn tail tokens kept past preserved
                        system/BOS prefix on rollover (default watermark / 2)
  --x402-facilitator U  optional x402 v2 loopback facilitator URL
                        (http://127.0.0.1:<port>[/base] or [::1]; off by default;
                        SLIPSTONE_X402_FACILITATOR_TOKEN adds a Bearer token)
  --x402-network ID     x402 v2 CAIP-2 EVM network (eip155:<chain-id>)
  --x402-asset ADDR     x402 v2 ERC-3009 asset contract (0x<40-hex>)
  --x402-asset-name S   x402 v2 EIP-712 domain name (default `USD Coin`)
  --x402-asset-version S  x402 v2 EIP-712 domain version (default `2`)
  --x402-pay-to ADDR    x402 v2 seller recipient address (0x<40-hex>)
  --x402-amount N       x402 v2 flat atomic units per request
  --x402-amount-per-1k-tokens N  x402 v2 surcharge per 1,000 max_output_tokens
  --x402-scheme NAME    x402 v2 scheme (default exact)
  --x402-timeout-s S    facilitator /verify timeout (1 to 60, default 5)
  --x402-settle-timeout-s S  facilitator /settle timeout (1 to 120, default 30)
  --x402-max-timeout-s S  advertised maxTimeoutSeconds (5 to 3600, default 120)
  --stdin-shutdown      exit when stdin closes
  --scan-policy MODE    opt-in pre-flight metadata supply-chain scan (`off`, `warn`,
                        `strict`; default `off`; `strict` blocks High/Critical)

Reasoning effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`) is set per request
in the HTTP JSON body (`reasoning_effort` on chat, `reasoning.effort` on
responses). Speculative drafters preserve the verifier's target distribution
(with `--sampled-draft`, the realized sequence for a fixed seed depends on draft
acceptance; on Metal, batched FP16-staged verify can differ from plain FP32 at
near-ties). Passing an unrecognized flag prints the backend's full usage line,
tuning flags included.

The server speaks plain HTTP. Put it behind TLS before you let anything off
your own machine reach it (see docs/deploy.md).
";

const HELP_EMBED: &str = "\
slipstone embed --model <dir> --input \"...\" [--input \"...\"] [--dimensions N]

Computes L2-normalized text embeddings with EmbeddingGemma-2 on CUDA PTX,
Apple Silicon Metal 4 MSL, or runtime-dispatched CPU SIMD (AVX-512 / NEON).
Emits OpenAI-compatible JSON to stdout and timings to stderr.

  --model <dir>            EmbeddingGemma-2 Hugging Face directory (config.json,
                           tokenizer.json, model.safetensors)
  --alias <name>           model name in JSON output (default directory name)
  --input \"...\"            input text (repeat up to 64 times for batching)
  --stdin                  also read one input text from stdin
  --dimensions N           Matryoshka truncation (1 to 768) + L2 re-normalization
  --encoding-format MODE   `float` (default) or `base64` (packed LE f32)
  --device MODE            `auto` (default), `cpu`, `cuda`, or `metal`
  --max-tokens N           per-input token ceiling (4 to 32768, default 8192)
  --scan-policy MODE       pre-flight metadata scan (`off`, `warn`, `strict`)
  --out <json>             also write the JSON response to a file
";

const HELP_BENCH: &str = "\
slipstone bench --model <path> [--out <json>]

Loads the model, runs the built-in prompts and prints a Markdown table of
the timings and checks. `--out` writes the full JSON. Exit 0 when every
check passed, 1 when one failed, 2 when the run was refused.

  NemoChonk (CUDA/Metal): 95B-A7B MXFP4 Shortcut MoE prefill/decode speed, GPU
    Expert LRU cache hit rate (`--expert-vram-mib`, `--no-mxfp8`), and optional
    lossless Depth-3 MTP (`--mtp`, `--draft-len 0..=3`).
  Qwen4 (CUDA/Metal): batched prefill and decode speed, optional embedded blk.40
    MTP speculation (`--mtp`, `--draft-len 0..=4` default 1; `--out` JSON includes
    `speculative`, `draft_len`, `spec_drafted`, `spec_accepted`, `spec_accept_rate`).
  Nanbeige (CUDA/Metal): looped Transformer prefill/decode, KV snapshot parity
    (`--kv-quant f16|q8_0`), optional DFlash2 speculative speedup (`--draft-gguf`,
    `--sampled-draft`), and zero-weight early-loop self-speculation (`--early-loop-draft`).
  Bonsai (CUDA/Metal): prefill and decode speed, parity checks, and
    speculative MTP acceptance (`--sampled-draft`, and `--tree-draft` on Metal).
  Inkling (CUDA): the three-prompt suite; --speculative-suite with
    --draft-gguf for the drafter.
  Inkling (Metal): prompts, long-prompt prefill and needle recall; --profile
    times one forward pass, --vision runs the image prompts.
  --scan-policy MODE: opt-in pre-flight metadata scan (`off`, `warn`, `strict`).
";

const HELP_CHECK: &str = "\
slipstone check --model <dir> [--bind 127.0.0.1:8080] [--alias inkling-2-mini] [--out <json>]

Checks a running Inkling 2 Mini `slipstone serve` on this machine: request
refusals, streaming events, tool calls, structured output, thinking levels
and a long-context needle. Start the server without --api-key for it.
";

const HELP_REPACK: &str = "\
slipstone repack (--src <path> | --hf <dir>) --out <dir> [--attn-quant q8|bf16] [--threads N]

Makes the Inkling 2 Mini checkpoint directory the engines load.

  --src <path>           an Ollama manifest or model blob of the NVFP4 release
  --hf <dir>             a Hugging Face download: config.json, the tokenizer files
                         and the model's .safetensors (with its index when sharded)
  --out <dir>            the new checkpoint directory: it must not exist yet, and it
                         appears only once the whole checkpoint is written
  --attn-quant q8|bf16   attention projection quantization (default q8, required by
                         Metal 4 and supported on CUDA)
  --upgrade-from <dir>   reuse an older checkpoint's unchanged files

Inputs must be regular files: symbolic links are refused (`hf download
--local-dir` writes regular files).
";

const HELP_DOCTOR: &str = "\
slipstone doctor [--cuda-driver <path>] [--out <json>]

Reports what slipstone would run on: on Linux, the CUDA driver it would open
(path, size, SHA-256, version; set SLIPSTONE_CUDA_DRIVER or pass --cuda-driver
to override the search list), each GPU's name, compute capability and memory,
and whether a tiny smoke kernel compiles and runs. On Apple Silicon: the Metal
device, GPU family (Metal 4 required), unified memory, working-set size and
kernel math mode. Exit 0 when a GPU backend is usable (CPU-only `slipstone
trace` still runs when doctor exits 1).
";

fn help(topic: Option<&str>) -> ExitCode {
    let text = match topic {
        None => HELP,
        Some("run") => HELP_RUN,
        Some("serve") => HELP_SERVE,
        Some("embed") => HELP_EMBED,
        Some("bench") => HELP_BENCH,
        Some("check") => HELP_CHECK,
        Some("repack") => HELP_REPACK,
        Some("doctor") => HELP_DOCTOR,
        Some("scan") => scan_cli::HELP,
        Some("trace") => trace_cli::HELP,
        Some(other) => {
            eprintln!("slipstone: no command {other:?}\n\n{HELP}");
            return ExitCode::from(2);
        }
    };
    print!("{text}");
    ExitCode::SUCCESS
}

/// What a `--model` path holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Model {
    /// A Ternary-Bonsai-2.5-27B or Loyal 6GB (`qwen35`) `.gguf` file.
    Bonsai,
    /// A Nanbeige4.3-3B / Thulite 3B (`nanbeige` looped Transformer) `.gguf` file.
    Nanbeige,
    /// A Qwen4-35B-A3B / Thulite 35B-A3B (`qwen4exp` Sparse MoE + PLE Engram) split `.gguf`.
    Qwen4,
    /// A Mistral 5 Preview / NemoChonk-Nano-95B-A7B safetensors checkpoint directory.
    NemoChonk,
    /// An Inkling 2 Mini checkpoint directory from `slipstone repack`.
    Inkling,
}

impl Model {
    fn alias(self) -> &'static str {
        match self {
            Model::Bonsai => "bonsai-2.5-27b",
            Model::Nanbeige => "nanbeige4.3-3b",
            Model::Qwen4 => "qwen4-35b-a3b",
            Model::NemoChonk => "nemochonk-nano-95b",
            Model::Inkling => "inkling-2-mini",
        }
    }
}

fn model_kind(path: &Path) -> Result<Model, String> {
    if path.is_file() {
        return if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            if let Ok(gguf) = slipstone_engine::inkling2::weights::GgufFile::open(path) {
                match gguf.meta_str("general.architecture") {
                    Some("nanbeige") => return Ok(Model::Nanbeige),
                    Some("qwen4exp") => return Ok(Model::Qwen4),
                    _ => {}
                }
            }
            Ok(Model::Bonsai)
        } else {
            Err(format!(
                "--model {}: not a .gguf file or a checkpoint directory",
                path.display()
            ))
        };
    }
    if path.is_dir() {
        if slipstone_engine::nemochonk::config::is_nemochonk_dir(path) {
            return Ok(Model::NemoChonk);
        }
        return if path.join("globals.safetensors").is_file() {
            Ok(Model::Inkling)
        } else {
            Err(format!(
                "--model {}: no globals.safetensors or NemoChonk params.json here; make the checkpoint with `slipstone repack` first",
                path.display()
            ))
        };
    }
    Err(format!(
        "--model {}: no such file or directory",
        path.display()
    ))
}

/// A command line in a runner's spelling.
#[derive(Debug)]
struct Line {
    /// The runner's arguments.
    args: Vec<String>,
    /// The model's kind, when `--model` was given.
    model: Option<Model>,
    /// `--out`, when the dispatcher writes it (Bonsai's bench).
    #[cfg_attr(
        not(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))),
        allow(dead_code, reason = "only GPU runners' Bonsai bench reads it")
    )]
    out: Option<String>,
    /// Original `--model` path for pre-flight supply-chain scanning.
    model_path: Option<String>,
    /// `--scan-policy` for pre-flight scanning (`off` by default).
    scan_policy: slipstone_engine::scan::ScanPolicy,
}

fn has(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

/// Rewrite `args` (after the command) for the runner: see the file doc.
fn rewrite(command: &str, args: &[String]) -> Result<Line, String> {
    let mut out = Vec::with_capacity(args.len().saturating_add(4));
    let mut model = None;
    let mut model_path = None;
    let mut scan_policy = slipstone_engine::scan::ScanPolicy::Off;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model" | "--checkpoint" | "--gguf" => {
                let v = it.next().ok_or_else(|| format!("{a} needs a value"))?;
                if model_path.is_some() {
                    return Err("give the model once".to_owned());
                }
                let kind = model_kind(Path::new(v))?;
                model = Some(kind);
                model_path = Some(v.clone());
            }
            "--bind" | "--listen" => {
                let v = it.next().ok_or_else(|| format!("{a} needs a value"))?;
                out.extend(["--listen".to_owned(), v.clone()]);
            }
            "--scan-policy" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--scan-policy needs off, warn, or strict".to_owned())?;
                scan_policy = slipstone_engine::scan::ScanPolicy::parse(v)
                    .ok_or_else(|| format!("--scan-policy {v:?}: expected off, warn, or strict"))?;
            }
            _ => out.push(a.clone()),
        }
    }
    let needs_model = matches!(command, "run" | "serve" | "bench" | "check");
    let (Some(kind), Some(path)) = (model, model_path) else {
        return if needs_model {
            Err("--model <path> is required".to_owned())
        } else {
            Ok(Line {
                args: out,
                model: None,
                out: None,
                model_path: None,
                scan_policy,
            })
        };
    };
    let flag = match kind {
        Model::Bonsai | Model::Nanbeige | Model::Qwen4 => "--gguf",
        Model::Inkling | Model::NemoChonk => "--checkpoint",
    };
    let orig_path = path.clone();
    out.splice(0..0, [flag.to_owned(), path]);
    if matches!(command, "serve" | "check") && !has(&out, "--alias") {
        out.extend(["--alias".to_owned(), kind.alias().to_owned()]);
    }
    let mut dispatcher_out = None;
    if matches!(
        kind,
        Model::Bonsai | Model::Nanbeige | Model::Qwen4 | Model::NemoChonk
    ) && command == "bench"
        && let Some(i) = out.iter().position(|a| a == "--out")
    {
        let v = out
            .get(i.saturating_add(1))
            .cloned()
            .ok_or("--out needs a value")?;
        out.drain(i..i.saturating_add(2));
        dispatcher_out = Some(v);
    }
    Ok(Line {
        args: out,
        model: Some(kind),
        out: dispatcher_out,
        model_path: Some(orig_path),
        scan_policy,
    })
}

/// Hand `line` to the CUDA runner.
#[cfg(target_os = "linux")]
fn backend(command: &str, mut line: Line) -> ExitCode {
    let mode: Option<&str> = match (command, line.model) {
        ("run", Some(Model::Bonsai)) => Some("bonsai-run"),
        ("serve", Some(Model::Bonsai)) => Some("bonsai-serve"),
        ("bench", Some(Model::Bonsai)) => Some("bonsai-check"),
        ("check", Some(Model::Bonsai)) => {
            eprintln!(
                "slipstone check: covers Inkling 2 Mini servers; use `slipstone bench` for Bonsai"
            );
            return ExitCode::from(2);
        }
        ("serve", _) => Some("serve"),
        ("check", _) => Some("serve-check"),
        ("bench", _) => {
            const SUITES: [&str; 5] = [
                "--benchmark-suite",
                "--speculative-suite",
                "--acceptance",
                "--prefill-check",
                "--prefill-profile",
            ];
            if !SUITES.iter().any(|s| has(&line.args, s)) {
                line.args.push("--benchmark-suite".to_owned());
            }
            None
        }
        _ => None,
    };
    let mut argv = Vec::with_capacity(line.args.len().saturating_add(1));
    argv.extend(mode.map(str::to_owned));
    argv.append(&mut line.args);
    if let Some(out) = line.out {
        argv.extend(["--out".to_owned(), out]);
    }
    cuda::main(&argv)
}

/// Hand `line` to the Metal runner.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn backend(command: &str, mut line: Line) -> ExitCode {
    if line.model == Some(Model::Bonsai) {
        let mode = match command {
            "run" => "bonsai-run",
            "serve" => "bonsai-serve",
            "bench" => "bonsai-bench",
            _ => {
                eprintln!(
                    "slipstone check: covers Inkling 2 Mini servers; use `slipstone bench` for Bonsai"
                );
                return ExitCode::from(2);
            }
        };
        let mut argv = vec![mode.to_owned()];
        argv.append(&mut line.args);
        if let Some(out) = line.out {
            argv.extend(["--out".to_owned(), out]);
        }
        return metal::main(&argv);
    }
    let take = |args: &mut Vec<String>, flag: &str| {
        let at = args.iter().position(|a| a == flag);
        at.map(|i| args.remove(i)).is_some()
    };
    let mode = match command {
        "run" => "run",
        "serve" => "serve",
        "check" => "serve-check",
        _ if take(&mut line.args, "--profile") => "profile",
        _ if take(&mut line.args, "--vision") => "vision",
        _ => "bench",
    };
    let mut argv = vec![mode.to_owned()];
    argv.append(&mut line.args);
    metal::main(&argv)
}

#[cfg(not(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))))]
fn backend(command: &str, _line: Line) -> ExitCode {
    eprintln!(
        "slipstone {command}: this build has no GPU backend (Linux with CUDA, or an Apple Silicon Mac)"
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((command, rest)) = args.split_first() else {
        eprint!("{HELP}");
        return ExitCode::from(2);
    };
    match command.as_str() {
        // The CUDA loader check runs itself again under each loader variable.
        #[cfg(target_os = "linux")]
        "--expect-loader-refusal" => cuda::main(&args),
        "-h" | "--help" => help(None),
        "help" => help(rest.first().map(String::as_str)),
        "-V" | "--version" => {
            println!("slipstone {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        "repack" if has(rest, "--help") || has(rest, "-h") => help(Some("repack")),
        "repack" => repack::main(rest),
        "doctor" if has(rest, "--help") || has(rest, "-h") => help(Some("doctor")),
        "doctor" => doctor::main(rest),
        "embed" if has(rest, "--help") || has(rest, "-h") => help(Some("embed")),
        "embed" => embed_cli::main(rest),
        "scan" => scan_cli::main(rest),
        "trace" => trace_cli::main(rest),
        c @ ("run" | "serve" | "bench" | "check") => {
            if has(rest, "--help") || has(rest, "-h") {
                return help(Some(c));
            }
            if c == "serve"
                && !has(rest, "--model")
                && !has(rest, "--checkpoint")
                && !has(rest, "--gguf")
                && has(rest, "--embed-model")
            {
                return embed_cli::serve_standalone(rest);
            }
            match rewrite(c, rest) {
                Ok(line) => {
                    if c != "check"
                        && let Some(mp) = &line.model_path
                        && let Err(code) =
                            scan_cli::preflight_model(Path::new(mp), line.scan_policy)
                    {
                        return code;
                    }
                    if c == "serve" {
                        match embed_cli::extract_embed_model_path(rest) {
                            Ok(Some(ep)) => {
                                if let Err(code) = scan_cli::preflight_model(&ep, line.scan_policy)
                                {
                                    return code;
                                }
                            }
                            Ok(None) => {}
                            Err(e) => {
                                eprintln!("slipstone serve: {e}\n(see `slipstone help serve`)");
                                return ExitCode::from(2);
                            }
                        }
                    }
                    if line.model == Some(Model::Nanbeige) {
                        return nanbeige_cli::dispatch(
                            c,
                            &line.args,
                            line.out.as_deref(),
                            line.scan_policy,
                        );
                    }
                    if line.model == Some(Model::Qwen4) {
                        return qwen4_cli::dispatch(
                            c,
                            &line.args,
                            line.out.as_deref(),
                            line.scan_policy,
                        );
                    }
                    if line.model == Some(Model::NemoChonk) {
                        return nemochonk_cli::dispatch(
                            c,
                            &line.args,
                            line.out.as_deref(),
                            line.scan_policy,
                        );
                    }
                    backend(c, line)
                }
                Err(e) => {
                    eprintln!("slipstone {c}: {e}\n(see `slipstone help {c}`)");
                    ExitCode::from(2)
                }
            }
        }
        other => {
            eprintln!("slipstone: no command {other:?}\n\n{HELP}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test assertions")]
mod tests {
    use super::{Model, rewrite};

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_owned()).collect()
    }

    /// A scratch `.gguf` file and checkpoint directory for the model checks.
    fn models(tag: &str) -> (std::path::PathBuf, String, String) {
        let root = std::env::temp_dir().join(format!("slipstone-cli-{tag}-{}", std::process::id()));
        let ck = root.join("ck");
        std::fs::create_dir_all(&ck).unwrap();
        std::fs::write(ck.join("globals.safetensors"), b"").unwrap();
        let gguf = root.join("m.gguf");
        std::fs::write(&gguf, b"").unwrap();
        let s = |p: std::path::PathBuf| p.to_str().unwrap().to_owned();
        (root, s(gguf), s(ck))
    }

    #[test]
    fn model_and_bind_become_the_runners_flags() {
        let (root, gguf, ck) = models("rewrite");
        let l = rewrite(
            "serve",
            &strings(&["--model", &gguf, "--bind", "127.0.0.1:9000"]),
        )
        .unwrap();
        assert_eq!(l.model, Some(Model::Bonsai));
        assert_eq!(
            l.args,
            strings(&[
                "--gguf",
                &gguf,
                "--listen",
                "127.0.0.1:9000",
                "--alias",
                "bonsai-2.5-27b"
            ])
        );
        let l = rewrite("serve", &strings(&["--model", &ck, "--alias", "mine"])).unwrap();
        assert_eq!(l.args, strings(&["--checkpoint", &ck, "--alias", "mine"]));
        // The key passes through untouched: the runner's parser reads it
        // (and SLIPSTONE_API_KEY) from its parsed options.
        let l = rewrite("serve", &strings(&["--model", &ck, "--api-key", "k2"])).unwrap();
        assert_eq!(
            l.args,
            strings(&[
                "--checkpoint",
                &ck,
                "--api-key",
                "k2",
                "--alias",
                "inkling-2-mini"
            ])
        );
        // run gets no alias.
        let l = rewrite("run", &strings(&["--model", &ck, "--prompt", "hi"])).unwrap();
        assert_eq!(l.args, strings(&["--checkpoint", &ck, "--prompt", "hi"]));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn bonsai_bench_out_is_the_dispatchers() {
        let (root, gguf, ck) = models("bench");
        let l = rewrite("bench", &strings(&["--model", &gguf, "--out", "r.json"])).unwrap();
        assert_eq!(l.args, strings(&["--gguf", &gguf]));
        assert_eq!(l.out.as_deref(), Some("r.json"));
        let l = rewrite("bench", &strings(&["--model", &ck, "--out", "r.json"])).unwrap();
        assert_eq!(l.args, strings(&["--checkpoint", &ck, "--out", "r.json"]));
        assert_eq!(l.out, None);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn model_paths_are_checked() {
        let (root, _, ck) = models("paths");
        assert!(
            rewrite("run", &strings(&["--prompt", "hi"]))
                .unwrap_err()
                .contains("--model")
        );
        let missing = root.join("missing");
        let e = rewrite("run", &strings(&["--model", missing.to_str().unwrap()])).unwrap_err();
        assert!(e.contains("no such file"), "{e}");
        let empty = root.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        let e = rewrite("run", &strings(&["--model", empty.to_str().unwrap()])).unwrap_err();
        assert!(e.contains("slipstone repack"), "{e}");
        let e = rewrite("run", &strings(&["--model", &ck, "--model", &ck])).unwrap_err();
        assert!(e.contains("once"), "{e}");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn help_text_matches_supported_flags() {
        assert!(!super::HELP_SERVE.contains("--reasoning-effort"));
        assert!(super::HELP_SERVE.contains("16 to 512 bytes"));
        assert!(super::HELP_SERVE.contains("--dflash2-softcap"));
        assert!(super::HELP_SERVE.contains("--max-sessions"));
        assert!(super::HELP_SERVE.contains("--soft-reset-watermark"));
        assert!(super::HELP_SERVE.contains("--soft-reset-keep-tail"));
        assert!(super::HELP_SERVE.contains("--prefix-codec"));
        assert!(super::HELP_SERVE.contains("--snapshot-dir"));
        assert!(super::HELP_SERVE.contains("--x402-facilitator"));
        assert!(super::HELP_SERVE.contains("--x402-amount-per-1k-tokens"));
        assert!(super::HELP_SERVE.contains("--scan-policy"));
        assert!(super::HELP.contains("slipstone scan"));
        assert!(super::HELP_DOCTOR.contains("SLIPSTONE_CUDA_DRIVER"));
    }

    #[test]
    fn nanbeige_gguf_auto_detects_architecture() {
        let root = std::env::temp_dir().join(format!("slipstone-cli-nb-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let nb = root.join("nanbeige.gguf");
        // Minimal valid GGUF v3 header with 1 KV (`general.architecture = "nanbeige"`).
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3_u32.to_le_bytes()); // version
        buf.extend_from_slice(&0_u64.to_le_bytes()); // n_tensors
        buf.extend_from_slice(&1_u64.to_le_bytes()); // n_kv
        let key = b"general.architecture";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&8_u32.to_le_bytes()); // GGUF_TYPE_STRING
        let val = b"nanbeige";
        buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
        buf.extend_from_slice(val);
        std::fs::write(&nb, &buf).unwrap();

        let l = rewrite("serve", &strings(&["--model", nb.to_str().unwrap()])).unwrap();
        assert_eq!(l.model, Some(Model::Nanbeige));
        assert_eq!(
            l.args,
            strings(&["--gguf", nb.to_str().unwrap(), "--alias", "nanbeige4.3-3b"])
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn qwen4_gguf_auto_detects_architecture() {
        let root = std::env::temp_dir().join(format!("slipstone-cli-q4-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let q4 = root.join("qwen4.gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3_u32.to_le_bytes());
        buf.extend_from_slice(&0_u64.to_le_bytes());
        buf.extend_from_slice(&1_u64.to_le_bytes());
        let key = b"general.architecture";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&8_u32.to_le_bytes());
        let val = b"qwen4exp";
        buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
        buf.extend_from_slice(val);
        std::fs::write(&q4, &buf).unwrap();

        let l = rewrite("serve", &strings(&["--model", q4.to_str().unwrap()])).unwrap();
        assert_eq!(l.model, Some(Model::Qwen4));
        assert_eq!(
            l.args,
            strings(&["--gguf", q4.to_str().unwrap(), "--alias", "qwen4-35b-a3b"])
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn nemochonk_dir_auto_detects_architecture() {
        let root = std::env::temp_dir().join(format!("slipstone-cli-nc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            root.join("params.json"),
            r#"{
              "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
              "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
              "tied_embeddings": false, "max_position_embeddings": 1048576,
              "nope": "nope", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
              "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
              "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6, "fp8_kv_cache": true},
              "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768, "shortcut_moe_pos1": true, "use_load_balancing_bias": true, "router_bias_space": "score"},
              "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true},
              "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
              "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
              "converted": {"PackMxfp4RoutedExperts": true}
            }"#,
        )
        .unwrap();
        std::fs::write(root.join("tekken.json"), b"{}").unwrap();
        std::fs::write(root.join("consolidated.safetensors.index.json"), b"{}").unwrap();

        let l = rewrite("serve", &strings(&["--model", root.to_str().unwrap()])).unwrap();
        assert_eq!(l.model, Some(Model::NemoChonk));
        assert_eq!(
            l.args,
            strings(&[
                "--checkpoint",
                root.to_str().unwrap(),
                "--alias",
                "nemochonk-nano-95b"
            ])
        );
        std::fs::remove_dir_all(root).unwrap();
    }
}
