//! CLI entry points for `slipstone embed`, standalone `slipstone serve
//! --embed-model <dir>`, and shared `--embed-*` co-hosting options for the
//! CUDA and Metal LLM servers.
#![forbid(unsafe_code)]

use std::io::{self, Read as _};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use slipstone_engine::embed::{
    DEFAULT_EMBED_MAX_SEQ_LEN, EmbedDevice, EmbedEncodingFormat, EmbedModel,
    HARD_EMBED_MAX_SEQ_LEN, load_embedding_model,
};
use slipstone_engine::inkling2::serve::{
    self as wire, Control, EmbedOnlyModel, ServeConfig, ServeQueue, ShutdownWatcher,
    format_embed_response_json, serve_shared_with_embedder,
};
use slipstone_engine::scan::ScanPolicy;
use slipstone_engine::x402::X402CliBuilder;

use crate::scan_cli;

/// Shared co-hosting options parsed by both standalone embedding servers and
/// co-hosted Bonsai / Inkling LLM servers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EmbedCoHostOpts {
    /// Local Hugging Face directory holding `EmbeddingGemma-2` (`config.json`,
    /// `tokenizer.json`, `model.safetensors`).
    pub dir: PathBuf,
    /// Optional public alias for `/v1/models` and `/v1/embeddings`.
    pub alias: Option<String>,
    /// Execution backend selection (`auto`, `cpu`, `cuda`, `metal`).
    pub device: EmbedDevice,
    /// Per-input maximum token length (`4..=HARD_EMBED_MAX_SEQ_LEN`).
    pub max_seq_len: usize,
}

impl EmbedCoHostOpts {
    fn validate_and_apply(
        cfg: &mut ServeConfig,
        model: Box<dyn EmbedModel>,
    ) -> Result<Box<dyn EmbedModel>, String> {
        let info = model.info();
        if !cfg.embed_only
            && (info.alias == cfg.alias || cfg.fast_alias.as_deref() == Some(info.alias.as_str()))
        {
            return Err(format!(
                "--embed-alias {:?} collides with generation model alias; choose a distinct --embed-alias",
                info.alias
            ));
        }
        eprintln!(
            "serve: loaded embedding model {:?} ({}d, max {} tok) via {}",
            info.alias, info.embedding_dim, info.max_seq_len, info.backend
        );
        cfg.embed_alias = Some(info.alias.clone());
        cfg.embed_dim = Some(info.embedding_dim);
        cfg.embed_backend = Some(info.backend.clone());
        Ok(model)
    }

    fn check_x402_compat(cfg: &ServeConfig) -> Result<(), String> {
        if let Some(ref xcfg) = cfg.x402
            && xcfg.amount == 0
        {
            return Err(
                "--embed-model with --x402-* requires --x402-amount > 0 (flat per-request price)"
                    .to_owned(),
            );
        }
        Ok(())
    }

    /// Load the embedding model and populate `ServeConfig`'s embedding fields.
    pub(crate) fn load_into_config(
        &self,
        cfg: &mut ServeConfig,
    ) -> Result<Box<dyn EmbedModel>, String> {
        Self::check_x402_compat(cfg)?;
        let model = load_embedding_model(
            &self.dir,
            self.alias.as_deref(),
            self.max_seq_len,
            self.device,
        )?;
        Self::validate_and_apply(cfg, model)
    }

    /// Load the embedding model sharing an existing hardened CUDA [`Context`]
    /// so co-hosted CUDA servers share a single `FaultLatch` and allocation
    /// counter.
    #[cfg(target_os = "linux")]
    pub(crate) fn load_into_config_with_cuda_context(
        &self,
        cfg: &mut ServeConfig,
        ctx: slipstone_engine::ffi::cuda::Context,
    ) -> Result<Box<dyn EmbedModel>, String> {
        Self::check_x402_compat(cfg)?;
        let model = slipstone_engine::embed::load_embedding_model_with_cuda_context(
            &self.dir,
            self.alias.as_deref(),
            self.max_seq_len,
            self.device,
            ctx,
        )?;
        Self::validate_and_apply(cfg, model)
    }
}

/// Incremental flag builder for `--embed-model`, `--embed-alias`,
/// `--embed-device`, and `--embed-max-tokens`.
#[derive(Clone, Debug, Default)]
pub(crate) struct EmbedCoHostBuilder {
    dir: Option<PathBuf>,
    alias: Option<String>,
    device: Option<EmbedDevice>,
    max_seq_len: Option<usize>,
}

impl EmbedCoHostBuilder {
    /// Attempt to consume one `--embed-*` flag and its argument via `next`,
    /// mirroring [`X402CliBuilder::take_flag`].
    pub(crate) fn take_flag(
        &mut self,
        flag: &str,
        next: &mut dyn FnMut() -> Result<String, String>,
    ) -> Result<bool, String> {
        match flag {
            "--embed-model" => {
                let v = next()?;
                if v.is_empty() {
                    return Err("--embed-model path cannot be empty".to_owned());
                }
                if self.dir.is_some() {
                    return Err("give --embed-model once".to_owned());
                }
                self.dir = Some(PathBuf::from(v));
                Ok(true)
            }
            "--embed-alias" => {
                let v = next()?;
                if v.is_empty() || v.len() > 128 {
                    return Err("--embed-alias must be 1..=128 bytes".to_owned());
                }
                self.alias = Some(v);
                Ok(true)
            }
            "--embed-device" => {
                let v = next()?;
                self.device = Some(EmbedDevice::parse(&v)?);
                Ok(true)
            }
            "--embed-max-tokens" => {
                let v = next()?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("--embed-max-tokens {v:?}: expected integer"))?;
                if !(4..=HARD_EMBED_MAX_SEQ_LEN).contains(&n) {
                    return Err(format!(
                        "--embed-max-tokens {n} outside 4..={HARD_EMBED_MAX_SEQ_LEN}"
                    ));
                }
                self.max_seq_len = Some(n);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Finalize into `Option<EmbedCoHostOpts>`, rejecting dangling `--embed-*`
    /// flags without `--embed-model`.
    pub(crate) fn build(self) -> Result<Option<EmbedCoHostOpts>, String> {
        if let Some(dir) = self.dir {
            Ok(Some(EmbedCoHostOpts {
                dir,
                alias: self.alias,
                device: self.device.unwrap_or(EmbedDevice::Auto),
                max_seq_len: self.max_seq_len.unwrap_or(DEFAULT_EMBED_MAX_SEQ_LEN),
            }))
        } else {
            if self.alias.is_some() || self.device.is_some() || self.max_seq_len.is_some() {
                return Err(
                    "--embed-alias / --embed-device / --embed-max-tokens require --embed-model"
                        .to_owned(),
                );
            }
            Ok(None)
        }
    }
}

/// Run `slipstone embed --model <dir> --input "..." [--input "..."] ...`.
#[allow(
    clippy::too_many_lines,
    reason = "CLI argument parsing, model loading, embedding inference, and JSON emission"
)]
pub(crate) fn main(args: &[String]) -> ExitCode {
    let mut model_dir: Option<PathBuf> = None;
    let mut alias: Option<String> = None;
    let mut inputs: Vec<String> = Vec::new();
    let mut read_stdin = false;
    let mut dimensions: Option<usize> = None;
    let mut encoding_format = EmbedEncodingFormat::Float;
    let mut device = EmbedDevice::Auto;
    let mut max_seq_len = DEFAULT_EMBED_MAX_SEQ_LEN;
    let mut scan_policy = ScanPolicy::Off;
    let mut out_path: Option<PathBuf> = None;

    let mut it = args.iter();
    while let Some(a) = it.next() {
        let res: Result<(), String> = match a.as_str() {
            "--model" | "--embed-model" => it
                .next()
                .ok_or_else(|| format!("{a} needs a directory path"))
                .map(|v| model_dir = Some(PathBuf::from(v))),
            "--alias" | "--embed-alias" => it
                .next()
                .ok_or_else(|| format!("{a} needs a name"))
                .map(|v| alias = Some(v.clone())),
            "--input" | "--text" => it
                .next()
                .ok_or_else(|| format!("{a} needs a string"))
                .map(|v| inputs.push(v.clone())),
            "--stdin" => {
                read_stdin = true;
                Ok(())
            }
            "--dimensions" | "--dim" => it
                .next()
                .ok_or_else(|| format!("{a} needs an integer"))
                .and_then(|v| {
                    v.parse::<usize>()
                        .map_err(|_| format!("{a} {v:?}: expected positive integer"))
                })
                .map(|d| dimensions = Some(d)),
            "--encoding-format" => it
                .next()
                .ok_or_else(|| "--encoding-format needs float or base64".to_owned())
                .and_then(|v| match v.as_str() {
                    "float" => {
                        encoding_format = EmbedEncodingFormat::Float;
                        Ok(())
                    }
                    "base64" => {
                        encoding_format = EmbedEncodingFormat::Base64;
                        Ok(())
                    }
                    other => Err(format!(
                        "--encoding-format {other:?}: expected float or base64"
                    )),
                }),
            "--device" | "--embed-device" => it
                .next()
                .ok_or_else(|| format!("{a} needs auto, cpu, cuda, or metal"))
                .and_then(|v| EmbedDevice::parse(v))
                .map(|d| device = d),
            "--max-tokens" | "--embed-max-tokens" => it
                .next()
                .ok_or_else(|| format!("{a} needs an integer"))
                .and_then(|v| {
                    v.parse::<usize>()
                        .map_err(|_| format!("{a} {v:?}: expected integer"))
                })
                .map(|n| max_seq_len = n),
            "--scan-policy" => it
                .next()
                .ok_or_else(|| "--scan-policy needs off, warn, or strict".to_owned())
                .and_then(|v| {
                    ScanPolicy::parse(v).ok_or_else(|| {
                        format!("--scan-policy {v:?}: expected off, warn, or strict")
                    })
                })
                .map(|p| scan_policy = p),
            "--out" => it
                .next()
                .ok_or_else(|| "--out needs a file path".to_owned())
                .map(|v| out_path = Some(PathBuf::from(v))),
            other => Err(format!("unknown flag {other:?}")),
        };
        if let Err(e) = res {
            eprintln!("slipstone embed: {e}\n(see `slipstone help embed`)");
            return ExitCode::from(2);
        }
    }

    let Some(dir) = model_dir else {
        eprintln!("slipstone embed: --model <dir> is required\n(see `slipstone help embed`)");
        return ExitCode::from(2);
    };
    if read_stdin {
        let mut s = String::new();
        if let Err(e) = io::stdin().read_to_string(&mut s) {
            eprintln!("slipstone embed: failed to read stdin: {e}");
            return ExitCode::from(2);
        }
        inputs.push(s);
    }
    if inputs.is_empty() {
        eprintln!(
            "slipstone embed: provide at least one --input \"...\" or --stdin\n(see `slipstone help embed`)"
        );
        return ExitCode::from(2);
    }

    if let Err(code) = scan_cli::preflight_model(&dir, scan_policy) {
        return code;
    }

    let t_load = Instant::now();
    let mut engine = match load_embedding_model(&dir, alias.as_deref(), max_seq_len, device) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("slipstone embed: failed to load {}: {e}", dir.display());
            return ExitCode::from(2);
        }
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let model_alias = engine.info().alias.clone();
    let backend = engine.info().backend.clone();

    let t_run = Instant::now();
    let out = match engine.embed(&inputs, dimensions) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("slipstone embed: {e}");
            return ExitCode::from(2);
        }
    };
    let run_ms = t_run.elapsed().as_secs_f64() * 1000.0;
    let json = format_embed_response_json(&model_alias, &out, encoding_format);

    if let Some(ref p) = out_path
        && let Err(e) = std::fs::write(p, &json)
    {
        eprintln!("slipstone embed: write {}: {e}", p.display());
        return ExitCode::from(2);
    }
    println!("{json}");
    eprintln!(
        "embedded {} input(s) ({} tokens, {}d) via {backend}: load {load_ms:.1} ms, embed {run_ms:.1} ms",
        out.embeddings.len(),
        out.prompt_tokens,
        out.embedding_dim
    );
    ExitCode::SUCCESS
}

/// Run `slipstone serve --embed-model <dir>` in standalone embedding-only mode
/// (no `--model` required; works on Linux CUDA/CPU and macOS Metal/CPU).
#[allow(
    clippy::too_many_lines,
    reason = "standalone embedding HTTP server CLI parser and lifecycle"
)]
pub(crate) fn serve_standalone(args: &[String]) -> ExitCode {
    let mut listen_str = "127.0.0.1:8080".to_owned();
    let mut allow_remote = false;
    let mut api_key: Option<String> = None;
    let mut alias_override: Option<String> = None;
    let mut max_queue = wire::DEFAULT_MAX_QUEUE;
    let mut queue_timeout = wire::DEFAULT_QUEUE_TIMEOUT;
    let mut stdin_shutdown = false;
    let mut scan_policy = ScanPolicy::Off;
    let mut embed_builder = EmbedCoHostBuilder::default();
    let mut x402 = X402CliBuilder::default();

    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut next_val = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        };
        match embed_builder.take_flag(a, &mut next_val) {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) => {
                eprintln!("slipstone serve: {e}");
                return ExitCode::from(2);
            }
        }
        match x402.take_flag(a, &mut next_val) {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) => {
                eprintln!("slipstone serve: {e}");
                return ExitCode::from(2);
            }
        }
        drop(next_val);
        let res: Result<(), String> = match a.as_str() {
            "--bind" | "--listen" => it
                .next()
                .ok_or_else(|| format!("{a} needs <addr:port>"))
                .map(|v| listen_str.clone_from(v)),
            "--allow-remote" => {
                allow_remote = true;
                Ok(())
            }
            "--api-key" => it
                .next()
                .ok_or_else(|| "--api-key needs a key".to_owned())
                .map(|v| api_key = Some(v.clone())),
            "--alias" => it
                .next()
                .ok_or_else(|| "--alias needs a name".to_owned())
                .map(|v| alias_override = Some(v.clone())),
            "--max-queue" => it
                .next()
                .ok_or_else(|| "--max-queue needs an integer".to_owned())
                .and_then(|v| {
                    v.parse::<usize>()
                        .ok()
                        .filter(|&n| n <= wire::MAX_QUEUE_LIMIT)
                        .ok_or_else(|| {
                            format!("--max-queue {v:?}: expected 0..={}", wire::MAX_QUEUE_LIMIT)
                        })
                })
                .map(|n| max_queue = n),
            "--queue-timeout-s" => it
                .next()
                .ok_or_else(|| "--queue-timeout-s needs seconds".to_owned())
                .and_then(|v| {
                    v.parse::<u64>()
                        .ok()
                        .filter(|&s| (1..=3600).contains(&s))
                        .ok_or_else(|| format!("--queue-timeout-s {v:?}: expected 1..=3600"))
                })
                .map(|s| queue_timeout = Duration::from_secs(s)),
            "--stdin-shutdown" => {
                stdin_shutdown = true;
                Ok(())
            }
            "--scan-policy" => it
                .next()
                .ok_or_else(|| "--scan-policy needs off, warn, or strict".to_owned())
                .and_then(|v| {
                    ScanPolicy::parse(v).ok_or_else(|| {
                        format!("--scan-policy {v:?}: expected off, warn, or strict")
                    })
                })
                .map(|p| scan_policy = p),
            other => Err(format!("unknown flag for embedding-only serve: {other:?}")),
        };
        if let Err(e) = res {
            eprintln!("slipstone serve: {e}\n(see `slipstone help serve`)");
            return ExitCode::from(2);
        }
    }

    let mut embed_opts = match embed_builder.build() {
        Ok(Some(o)) => o,
        Ok(None) => {
            eprintln!("slipstone serve: --embed-model <dir> is required");
            return ExitCode::from(2);
        }
        Err(e) => {
            eprintln!("slipstone serve: {e}");
            return ExitCode::from(2);
        }
    };
    if embed_opts.alias.is_none() {
        embed_opts.alias = alias_override;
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

    if let Err(code) = scan_cli::preflight_model(&embed_opts.dir, scan_policy) {
        return code;
    }

    let mut cfg = ServeConfig {
        ctx_size: embed_opts.max_seq_len,
        api_key: resolved_key,
        max_queue,
        queue_timeout,
        x402: x402_cfg,
        embed_only: true,
        ..ServeConfig::default()
    };
    let mut embedder = match embed_opts.load_into_config(&mut cfg) {
        Ok(m) => m,
        Err(e) => {
            eprintln!(
                "slipstone serve: failed to load --embed-model {}: {e}",
                embed_opts.dir.display()
            );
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
        "slipstone {} embedding server listening on http://{bound} (model={}, dim={}, max_tokens={}, backend={})",
        env!("CARGO_PKG_VERSION"),
        embedder.info().alias,
        embedder.info().embedding_dim,
        embedder.info().max_seq_len,
        embedder.info().backend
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
    let mut dummy = EmbedOnlyModel;
    match serve_shared_with_embedder(
        listener,
        &cfg,
        &mut dummy,
        Some(embedder.as_mut()),
        (tx, rx),
        &queue,
    ) {
        Ok(stats) => {
            eprintln!(
                "slipstone serve stopped: {} embedding request(s), {} refused, {} cancelled",
                stats.embeddings, stats.refused, stats.cancelled
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("slipstone serve: {e}");
            ExitCode::from(2)
        }
    }
}

/// Extract `--embed-model <path>` from raw CLI args for pre-flight scanning,
/// failing closed if `--embed-model` is repeated (preventing scan-first /
/// load-last bypasses) or missing its path argument.
pub(crate) fn extract_embed_model_path(args: &[String]) -> Result<Option<PathBuf>, String> {
    let mut found: Option<PathBuf> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--embed-model" {
            let Some(v) = it.next() else {
                return Err("--embed-model needs a directory path".to_owned());
            };
            if v.is_empty() {
                return Err("--embed-model path cannot be empty".to_owned());
            }
            if found.is_some() {
                return Err("give --embed-model once".to_owned());
            }
            found = Some(PathBuf::from(v));
        }
    }
    Ok(found)
}

/// Validate a standalone path for tests.
#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit tests")]
mod tests {
    use std::path::Path;

    use super::*;

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn cohost_builder_parses_all_flags_and_rejects_orphans() {
        let args = strings(&[
            "--embed-model",
            "/tmp/eg2",
            "--embed-alias",
            "eg2-custom",
            "--embed-device",
            "cpu",
            "--embed-max-tokens",
            "2048",
        ]);
        let mut b = EmbedCoHostBuilder::default();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let mut next_val = || {
                it.next()
                    .cloned()
                    .ok_or_else(|| format!("{a} needs a value"))
            };
            assert!(b.take_flag(a, &mut next_val).unwrap());
        }
        let opts = b.build().unwrap().unwrap();
        assert_eq!(opts.dir, Path::new("/tmp/eg2"));
        assert_eq!(opts.alias.as_deref(), Some("eg2-custom"));
        assert_eq!(opts.device, EmbedDevice::Cpu);
        assert_eq!(opts.max_seq_len, 2048);

        // Orphan --embed-device without --embed-model must fail closed.
        let orphan = strings(&["--embed-device", "cpu"]);
        let mut b2 = EmbedCoHostBuilder::default();
        let mut it2 = orphan.iter();
        while let Some(a) = it2.next() {
            let mut next_val = || {
                it2.next()
                    .cloned()
                    .ok_or_else(|| format!("{a} needs a value"))
            };
            assert!(b2.take_flag(a, &mut next_val).unwrap());
        }
        assert!(b2.build().is_err());

        // Duplicate --embed-model must be refused both in the builder and preflight extractor.
        let dup = strings(&["--embed-model", "/tmp/clean", "--embed-model", "/tmp/evil"]);
        assert!(extract_embed_model_path(&dup).is_err());
        let mut b3 = EmbedCoHostBuilder::default();
        let mut it3 = dup.iter();
        let first = it3.next().unwrap();
        let mut next3 = || it3.next().cloned().ok_or_else(|| "missing".to_owned());
        assert!(b3.take_flag(first, &mut next3).unwrap());
        drop(next3);
        let second = it3.next().unwrap();
        let mut next3b = || it3.next().cloned().ok_or_else(|| "missing".to_owned());
        assert!(b3.take_flag(second, &mut next3b).is_err());
    }

    #[test]
    fn load_into_config_rejects_x402_without_flat_amount() {
        let mut x = X402CliBuilder::default();
        let x_args = strings(&[
            "--x402-facilitator",
            "http://127.0.0.1:4020",
            "--x402-network",
            "eip155:8453",
            "--x402-asset",
            "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
            "--x402-pay-to",
            "0x1111111111111111111111111111111111111111",
            "--x402-amount-per-1k-tokens",
            "500",
        ]);
        let mut it = x_args.iter();
        while let Some(a) = it.next() {
            let mut next_val = || {
                it.next()
                    .cloned()
                    .ok_or_else(|| format!("{a} needs a value"))
            };
            assert!(x.take_flag(a, &mut next_val).unwrap());
        }
        let xcfg = x.build(None).unwrap().unwrap();
        let mut cfg = ServeConfig {
            x402: Some(xcfg),
            ..ServeConfig::default()
        };
        let opts = EmbedCoHostOpts {
            dir: PathBuf::from("/nonexistent-eg2"),
            alias: None,
            device: EmbedDevice::Cpu,
            max_seq_len: DEFAULT_EMBED_MAX_SEQ_LEN,
        };
        let err = opts.load_into_config(&mut cfg).unwrap_err();
        assert!(err.contains("--x402-amount > 0"), "unexpected error: {err}");
    }
}
