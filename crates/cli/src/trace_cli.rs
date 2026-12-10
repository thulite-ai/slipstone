#![forbid(unsafe_code)]

//! CPU-only inspection and comparison of numerical traces.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;

use slipstone_engine::recurloop::{
    DEFAULT_LOOPCD_OMEGA, DecodeMode, DecodeSchedule, KvArena, PackedWeights, RecurloopConfig,
    RecurloopParams, RecurloopReference, WeightPrecision, record_stage_probe,
};
use slipstone_engine::sha256::Sha256;
use slipstone_engine::trace::{
    CheckpointRecord, ComparePolicy, NanPolicy, TraceError, TraceHeader, TraceReader, TraceWriter,
    compare_files, digest_hex, escape_markdown_cell, format_json, format_markdown,
};
use slipstone_text::go_json::quote;

pub(crate) const HELP: &str = "\
slipstone trace record --model recurloop-synthetic --backend cpu|cuda|metal
    [--precision f32|bf16|q8_0] [--mode full-prefix|cached]
    [--core-iterations <T>] [--loopcd-omega <f32>] [--loopcd-eps <f32>]
    [--schedule uniform|prompt-split] [--prompt-len <n>]
    [--seed <u64>] [--tokens <id,id,...>] --out <file.sliptrace>
slipstone trace compare <ref.sliptrace> <cand.sliptrace> [--abs <f64>] [--rel <f64>]
    [--min-cosine <f64>] [--nan-policy reject|match] [--allow-config-mismatch]
    [--allow-token-mismatch] [--json] [--out <path>]
slipstone trace inspect <file.sliptrace> [--json]

Record, inspect, and compare numerical traces. `record` captures all 17
per-token Recurloop stage probes (plus 3 `loopcd.*` probes when LoopCD-Hidden
is active) into a .sliptrace file for cross-backend parity checks (CPU FP32,
NVIDIA CUDA PTX, Apple Silicon Metal 4 MSL). `compare` runs
entirely on the CPU with defaults --abs 1e-4, --rel 1e-3, --nan-policy reject.
--min-cosine sets an optional floor from -1 to 1. Config digests and forced
tokens must match unless waived. --json selects JSON output; --out also writes
the selected format to a file.

Exit 0 on success, 1 on numeric divergence or structural mismatch, and 2
on usage, invalid trace data, or I/O errors.
";

const DEFAULT_TRACE_SEED: u64 = 0x534C_4950_5354_4F4E;
const DEFAULT_TRACE_TOKENS: &[u32] = &[3, 7, 1, 11, 2, 5];
const DEFAULT_TRACE_CORE_ITERS: usize = 3;
#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
const RECORD_DEVICE_BUDGET: u64 = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecordBackend {
    Cpu,
    Cuda,
    Metal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecordPrecision {
    F32,
    Bf16,
    Q8_0,
}

impl RecordPrecision {
    const fn label(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8_0",
        }
    }

    const fn packed(self) -> Option<WeightPrecision> {
        match self {
            Self::F32 => None,
            Self::Bf16 => Some(WeightPrecision::Bf16),
            Self::Q8_0 => Some(WeightPrecision::Q8_0),
        }
    }
}

#[derive(Debug)]
struct RecordArgs<'a> {
    backend: RecordBackend,
    precision: RecordPrecision,
    mode: DecodeMode,
    core_iterations: usize,
    loopcd_omega: f32,
    loopcd_eps: Option<f32>,
    schedule: DecodeSchedule,
    prompt_len: usize,
    seed: u64,
    tokens: Vec<u32>,
    out: &'a str,
}

#[derive(Debug)]
struct CompareArgs<'a> {
    reference: &'a str,
    candidate: &'a str,
    policy: ComparePolicy,
    json: bool,
    out: Option<&'a str>,
}

#[derive(Debug)]
enum Command<'a> {
    Help,
    Record(RecordArgs<'a>),
    Compare(CompareArgs<'a>),
    Inspect { path: &'a str, json: bool },
}

fn parse(args: &[String]) -> Result<Command<'_>, String> {
    if args
        .iter()
        .any(|arg| matches!(arg.as_str(), "-h" | "--help"))
    {
        return Ok(Command::Help);
    }
    match args {
        [command, flags @ ..] if command == "record" => parse_record(flags).map(Command::Record),
        [command, reference, candidate, flags @ ..]
            if command == "compare"
                && !reference.starts_with("--")
                && !candidate.starts_with("--") =>
        {
            parse_compare(reference, candidate, flags).map(Command::Compare)
        }
        [command, path, flags @ ..] if command == "inspect" && !path.starts_with("--") => {
            let json = match flags {
                [] => false,
                [flag] if flag == "--json" => true,
                _ => return Err("inspect accepts only --json after the trace path".to_owned()),
            };
            Ok(Command::Inspect { path, json })
        }
        [command, ..] if command == "compare" => Err("compare requires two trace paths".to_owned()),
        [command, ..] if command == "inspect" => Err("inspect requires a trace path".to_owned()),
        [command, ..] => Err(format!("unknown trace command {command:?}")),
        [] => Err("expected record, compare or inspect".to_owned()),
    }
}

fn parse_seed(raw: &str) -> Result<u64, String> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|_| format!("--seed expects u64, got {raw:?}"))
    } else {
        raw.parse::<u64>()
            .map_err(|_| format!("--seed expects u64, got {raw:?}"))
    }
}

fn parse_tokens(raw: &str) -> Result<Vec<u32>, String> {
    let mut tokens = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return Err(format!("--tokens contains an empty entry in {raw:?}"));
        }
        let id = trimmed
            .parse::<u32>()
            .map_err(|_| format!("--tokens expects u32 IDs, got {trimmed:?}"))?;
        tokens.push(id);
    }
    if tokens.is_empty() {
        return Err("--tokens cannot be empty".to_owned());
    }
    Ok(tokens)
}

fn parse_backend(raw: &str) -> Result<RecordBackend, String> {
    match raw {
        "cpu" => Ok(RecordBackend::Cpu),
        "cuda" => Ok(RecordBackend::Cuda),
        "metal" => Ok(RecordBackend::Metal),
        other => Err(format!(
            "unknown --backend {other:?}; use cpu, cuda, or metal"
        )),
    }
}

fn parse_precision(raw: &str) -> Result<RecordPrecision, String> {
    match raw {
        "f32" => Ok(RecordPrecision::F32),
        "bf16" => Ok(RecordPrecision::Bf16),
        "q8_0" => Ok(RecordPrecision::Q8_0),
        other => Err(format!(
            "unknown --precision {other:?}; use f32, bf16, or q8_0"
        )),
    }
}

fn parse_mode(raw: &str) -> Result<DecodeMode, String> {
    match raw {
        "full-prefix" => Ok(DecodeMode::FullPrefixParallelKv),
        "cached" => Ok(DecodeMode::Cached),
        other => Err(format!(
            "unknown --mode {other:?}; use full-prefix or cached"
        )),
    }
}

fn parse_schedule(raw: &str) -> Result<DecodeSchedule, String> {
    match raw {
        "uniform" => Ok(DecodeSchedule::Uniform),
        "prompt-split" => Ok(DecodeSchedule::PromptSplit),
        other => Err(format!(
            "unknown --schedule {other:?}; use uniform or prompt-split"
        )),
    }
}

fn next_val<'a>(flag: &str, iter: &mut impl Iterator<Item = &'a str>) -> Result<&'a str, String> {
    iter.next()
        .filter(|v| !v.starts_with("--"))
        .ok_or_else(|| format!("{flag} needs a value"))
}

fn parse_record<'a>(flags: &'a [String]) -> Result<RecordArgs<'a>, String> {
    let mut model: Option<&'a str> = None;
    let mut backend: Option<RecordBackend> = None;
    let mut precision = RecordPrecision::Bf16;
    let mut mode = DecodeMode::FullPrefixParallelKv;
    let mut core_iterations = DEFAULT_TRACE_CORE_ITERS;
    let mut loopcd_omega = DEFAULT_LOOPCD_OMEGA;
    let mut loopcd_eps: Option<f32> = None;
    let mut schedule = DecodeSchedule::Uniform;
    let mut prompt_len = 0_usize;
    let mut seed = DEFAULT_TRACE_SEED;
    let mut tokens: Option<Vec<u32>> = None;
    let mut out: Option<&'a str> = None;
    let mut iter = flags.iter().map(String::as_str);
    while let Some(flag) = iter.next() {
        match flag {
            "--model" => model = Some(next_val(flag, &mut iter)?),
            "--backend" => backend = Some(parse_backend(next_val(flag, &mut iter)?)?),
            "--precision" => precision = parse_precision(next_val(flag, &mut iter)?)?,
            "--mode" => mode = parse_mode(next_val(flag, &mut iter)?)?,
            "--core-iterations" => {
                let val = next_val(flag, &mut iter)?;
                core_iterations = val
                    .parse::<usize>()
                    .map_err(|_| format!("--core-iterations expects usize, got {val:?}"))?;
            }
            "--loopcd-omega" => {
                let val = next_val(flag, &mut iter)?;
                loopcd_omega = val
                    .parse::<f32>()
                    .map_err(|_| format!("--loopcd-omega expects f32, got {val:?}"))?;
            }
            "--loopcd-eps" => {
                let val = next_val(flag, &mut iter)?;
                loopcd_eps = Some(
                    val.parse::<f32>()
                        .map_err(|_| format!("--loopcd-eps expects f32, got {val:?}"))?,
                );
            }
            "--schedule" => schedule = parse_schedule(next_val(flag, &mut iter)?)?,
            "--prompt-len" => {
                let val = next_val(flag, &mut iter)?;
                prompt_len = val
                    .parse::<usize>()
                    .map_err(|_| format!("--prompt-len expects usize, got {val:?}"))?;
            }
            "--seed" => seed = parse_seed(next_val(flag, &mut iter)?)?,
            "--tokens" => tokens = Some(parse_tokens(next_val(flag, &mut iter)?)?),
            "--out" => out = Some(next_val(flag, &mut iter)?),
            other => return Err(format!("unknown record flag {other:?}")),
        }
    }
    match model {
        Some("recurloop-synthetic") => {}
        Some(other) => {
            return Err(format!(
                "unsupported --model {other:?}; currently supported: recurloop-synthetic"
            ));
        }
        None => return Err("record requires --model recurloop-synthetic".to_owned()),
    }
    let backend = backend.ok_or_else(|| "record requires --backend cpu|cuda|metal".to_owned())?;
    let out = out.ok_or_else(|| "record requires --out <file.sliptrace>".to_owned())?;
    if backend != RecordBackend::Cpu && precision == RecordPrecision::F32 {
        return Err("GPU backends require --precision bf16 or q8_0".to_owned());
    }
    let tokens = tokens.unwrap_or_else(|| DEFAULT_TRACE_TOKENS.to_vec());
    if prompt_len >= tokens.len() {
        return Err(format!(
            "--prompt-len {prompt_len} must be strictly less than token count {}",
            tokens.len()
        ));
    }
    Ok(RecordArgs {
        backend,
        precision,
        mode,
        core_iterations,
        loopcd_omega,
        loopcd_eps,
        schedule,
        prompt_len,
        seed,
        tokens,
        out,
    })
}

fn parse_compare<'a>(
    reference: &'a str,
    candidate: &'a str,
    flags: &'a [String],
) -> Result<CompareArgs<'a>, String> {
    let mut args = CompareArgs {
        reference,
        candidate,
        policy: ComparePolicy::default(),
        json: false,
        out: None,
    };
    let mut flags = flags.iter().map(String::as_str);
    while let Some(flag) = flags.next() {
        let value = |flags: &mut dyn Iterator<Item = &'a str>| {
            flags
                .next()
                .filter(|value| !value.starts_with("--"))
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        let number = |value: &str| {
            value
                .parse::<f64>()
                .map_err(|_| format!("{flag} expects a number, got {value:?}"))
        };
        match flag {
            "--abs" => args.policy.abs_tol = number(value(&mut flags)?)?,
            "--rel" => args.policy.rel_tol = number(value(&mut flags)?)?,
            "--min-cosine" => args.policy.min_cosine = Some(number(value(&mut flags)?)?),
            "--nan-policy" => {
                args.policy.nan_policy = match value(&mut flags)? {
                    "reject" => NanPolicy::RejectAny,
                    "match" => NanPolicy::MatchExact,
                    other => {
                        return Err(format!("unknown NaN policy {other:?}; use reject or match"));
                    }
                };
            }
            "--allow-config-mismatch" => args.policy.require_same_config_digest = false,
            "--allow-token-mismatch" => args.policy.require_same_tokens = false,
            "--json" => args.json = true,
            "--out" => args.out = Some(value(&mut flags)?),
            other => return Err(format!("unknown compare flag {other:?}")),
        }
    }
    args.policy.validate().map_err(|e| e.to_string())?;
    Ok(args)
}

#[derive(Debug, Default)]
struct InspectStats {
    min: Option<f64>,
    max: Option<f64>,
    rms: Option<f64>,
    nan: u32,
    inf: u32,
}

impl InspectStats {
    #[allow(
        clippy::arithmetic_side_effects,
        reason = "finite f32 inputs and the checkpoint size limit bound the f64 sum"
    )]
    fn from_values(values: &[f32]) -> Self {
        let mut stats = Self::default();
        let mut squares = 0.0;
        let mut finite = 0_u32;
        for &value in values {
            if value.is_finite() {
                let value = f64::from(value);
                stats.min = Some(stats.min.map_or(value, |min| min.min(value)));
                stats.max = Some(stats.max.map_or(value, |max| max.max(value)));
                squares = value.mul_add(value, squares);
                finite += 1;
            } else if value.is_nan() {
                stats.nan += 1;
            } else {
                stats.inf += 1;
            }
        }
        if finite != 0 {
            stats.rms = Some((squares / f64::from(finite)).sqrt());
        }
        stats
    }
}

fn write_inspect_header(out: &mut impl Write, header: &TraceHeader, json: bool) -> io::Result<()> {
    let digest = digest_hex(&header.config_digest);
    if json {
        write!(
            out,
            r#"{{"header":{{"model_id":{},"backend":{},"weight_precision":{},"input_tokens":{:?},"config_digest":"{digest}"}},"checkpoints":["#,
            quote(&header.model_id, true),
            quote(&header.backend, true),
            quote(&header.weight_precision, true),
            header.input_tokens
        )
    } else {
        writeln!(
            out,
            "Model {:?}\nBackend {:?}\nWeight precision {:?}\nForced tokens {:?}\nConfig SHA-256 {digest}\n",
            header.model_id, header.backend, header.weight_precision, header.input_tokens
        )?;
        writeln!(
            out,
            "| Seq | Token pos | Pass | Layer | Stage | Layout | Dtype | Shape | Min | Max | RMS | NaN | Inf |\n|---:|---:|---:|---|---|---|---|---|---:|---:|---:|---:|---:|"
        )
    }
}

fn write_inspect_record(
    out: &mut impl Write,
    record: &CheckpointRecord,
    json: bool,
) -> io::Result<()> {
    let stats = InspectStats::from_values(&record.values);
    let number = |value: Option<f64>| {
        value.map_or_else(
            || if json { "null" } else { "n/a" }.to_owned(),
            |v| v.to_string(),
        )
    };
    if json {
        if record.seq_index != 0 {
            out.write_all(b",")?;
        }
        write!(
            out,
            r#"{{"seq_index":{},"token_pos":{},"pass_index":{},"layer":{},"stage":{},"layout":{},"dtype":"{}","shape":{:?},"min":{},"max":{},"rms":{},"nan_count":{},"inf_count":{}}}"#,
            record.seq_index,
            record.token_pos,
            record.pass_index,
            quote(&record.layer.to_string(), true),
            quote(&record.stage, true),
            quote(&record.layout, true),
            record.dtype,
            record.shape,
            number(stats.min),
            number(stats.max),
            number(stats.rms),
            stats.nan,
            stats.inf
        )
    } else {
        let cell = escape_markdown_cell;
        writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} | {} | {:?} | {} | {} | {} | {} | {} |",
            record.seq_index,
            record.token_pos,
            record.pass_index,
            record.layer,
            cell(&record.stage),
            cell(&record.layout),
            record.dtype,
            record.shape,
            number(stats.min),
            number(stats.max),
            number(stats.rms),
            stats.nan,
            stats.inf
        )
    }
}

fn inspect(input: impl io::Read, json: bool, out: &mut impl Write) -> Result<(), TraceError> {
    let mut reader = TraceReader::open(input)?;
    write_inspect_header(out, reader.header(), json)?;
    let mut count = 0_u32;
    while let Some(record) = reader.next_record()? {
        write_inspect_record(out, &record, json)?;
        count = count.saturating_add(1);
    }
    if json {
        out.write_all(b"]}\n")?;
    } else {
        writeln!(out, "\n{count} checkpoints")?;
    }
    Ok(())
}

fn same_file(output: &Path, input: &Path) -> io::Result<bool> {
    let output = match output.canonicalize() {
        Ok(output) => output,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error),
    };
    let input = input.canonicalize()?;
    if output == input {
        return Ok(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let output = output.metadata()?;
        let input = input.metadata()?;
        Ok(output.dev() == input.dev() && output.ino() == input.ino())
    }
    #[cfg(not(unix))]
    Ok(false)
}

fn save_report(path: &str, args: &CompareArgs<'_>, report: &str) -> Result<(), String> {
    let output = Path::new(path);
    let result = (|| {
        if same_file(output, Path::new(args.reference))?
            || same_file(output, Path::new(args.candidate))?
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "output is a trace input",
            ));
        }
        fs::write(output, report)
    })();
    result.map_err(|error| format!("--out {path:?}: {error}"))
}

fn synthetic_recurloop_config(args: &RecordArgs<'_>) -> Result<RecurloopConfig, String> {
    RecurloopConfig::try_new(&RecurloopParams {
        vocab_size: 256,
        hidden_size: 128,
        mlp_size: Some(256),
        stage_depth: 2,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: Some(32),
        max_position_embeddings: 64,
        core_iterations: args.core_iterations,
        passes: 2,
        norm_eps: None,
        hc_norm_eps: None,
        feedback_alpha: None,
        eos_token_id: None,
        tie_word_embeddings: true,
    })
    .and_then(|cfg| cfg.with_loopcd(args.loopcd_omega, args.loopcd_eps))
    .and_then(|cfg| cfg.with_schedule(args.schedule))
    .map_err(|error| error.to_string())
}

fn recurloop_trace_digest(
    cfg: &RecurloopConfig,
    seed: u64,
    mode: DecodeMode,
    prompt_len: usize,
    packed_digest: Option<[u8; 32]>,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"slipstone.recurloop.trace.v1\0");
    let mode_tag: &[u8] = match mode {
        DecodeMode::FullPrefixParallelKv => b"full-prefix\0",
        DecodeMode::Cached => b"cached\0",
    };
    hasher.update(mode_tag);
    if let Some(digest) = packed_digest {
        hasher.update(b"packed\0");
        hasher.update(&digest);
    } else {
        hasher.update(b"f32\0");
        hasher.update(&seed.to_le_bytes());
        for dim in [
            cfg.vocab_size,
            cfg.hidden_size,
            cfg.mlp_size,
            cfg.stage_depth,
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.max_position_embeddings,
            cfg.core_iterations,
            cfg.passes,
        ] {
            hasher.update(&(dim as u64).to_le_bytes());
        }
        if cfg.loopcd_active() {
            hasher.update(b"loopcd\0");
            hasher.update(&cfg.loopcd_omega.to_le_bytes());
            hasher.update(&cfg.loopcd_eps.to_le_bytes());
        }
        if cfg.prompt_split_active() {
            hasher.update(b"prompt-split\0");
        }
    }
    if prompt_len > 0 {
        hasher.update(b"prompt-len\0");
        hasher.update(&(prompt_len as u64).to_le_bytes());
    }
    hasher.finalize()
}

fn record_recurloop(args: &RecordArgs<'_>, out: &mut impl Write) -> Result<(), String> {
    let cfg = synthetic_recurloop_config(args)?;
    if args.tokens.len() > cfg.max_position_embeddings {
        return Err(format!(
            "--tokens length {} exceeds max_position_embeddings {}",
            args.tokens.len(),
            cfg.max_position_embeddings
        ));
    }
    for &tok in &args.tokens {
        if (tok as usize) >= cfg.vocab_size {
            return Err(format!(
                "token id {tok} is outside synthetic vocabulary 0..{}",
                cfg.vocab_size
            ));
        }
    }
    let base = RecurloopReference::synthetic(&cfg, args.seed).map_err(|e| e.to_string())?;
    let (oracle, packed_digest) = match (args.backend, args.precision.packed()) {
        (RecordBackend::Cpu, Some(prec)) => {
            let (deq, digest) = base.dequantized(prec).map_err(|e| e.to_string())?;
            (Some(deq), Some(digest))
        }
        (RecordBackend::Cpu, None) => (Some(base.clone()), None),
        (_, Some(prec)) => {
            let packed = PackedWeights::pack(&base, prec).map_err(|e| e.to_string())?;
            (None, Some(packed.checkpoint_digest()))
        }
        (_, None) => return Err("GPU backends require --precision bf16 or q8_0".to_owned()),
    };
    let backend_name = match args.backend {
        RecordBackend::Cpu => "cpu-fp32",
        RecordBackend::Cuda => "cuda-ptx",
        RecordBackend::Metal => "metal4-msl",
    };
    let config_digest =
        recurloop_trace_digest(&cfg, args.seed, args.mode, args.prompt_len, packed_digest);
    let header = TraceHeader {
        model_id: "recurloop-synthetic".to_owned(),
        backend: backend_name.to_owned(),
        weight_precision: args.precision.label().to_owned(),
        input_tokens: args.tokens.clone(),
        config_digest,
    };
    let pass_index = u32::try_from(cfg.passes.saturating_sub(1))
        .map_err(|_| "passes index overflows u32".to_owned())?;
    let capacity = args.tokens.len().max(1);
    let probes = match args.backend {
        RecordBackend::Cpu => {
            record_recurloop_cpu(&cfg, oracle.as_ref().unwrap_or(&base), args, capacity)?
        }
        RecordBackend::Cuda => record_recurloop_cuda(&base, args, capacity)?,
        RecordBackend::Metal => record_recurloop_metal(&base, args, capacity)?,
    };
    let file = File::create(args.out).map_err(|e| format!("--out {:?}: {e}", args.out))?;
    let write_res = (|| -> Result<u32, String> {
        let mut writer =
            TraceWriter::new(BufWriter::new(file), &header).map_err(|e| e.to_string())?;
        for (offset, probe) in probes.iter().enumerate() {
            let pos = args
                .prompt_len
                .checked_add(offset)
                .ok_or_else(|| "token position overflows usize".to_owned())?;
            let token_pos =
                u32::try_from(pos).map_err(|_| "token position overflows u32".to_owned())?;
            record_stage_probe(&mut writer, &cfg, token_pos, pass_index, probe)
                .map_err(|e| e.to_string())?;
        }
        writer.finish().map_err(|e| e.to_string())
    })();
    let count = match write_res {
        Ok(count) => count,
        Err(error) => {
            let _ = fs::remove_file(args.out);
            return Err(error);
        }
    };
    let hex = digest_hex(&config_digest);
    let short_hex = hex.get(..16).unwrap_or(&hex);
    writeln!(
        out,
        "recorded {count} checkpoints ({} tokens, {backend_name}, {}, digest {short_hex}...) -> {}",
        probes.len(),
        args.precision.label(),
        args.out
    )
    .map_err(|e| e.to_string())
}

fn record_recurloop_cpu(
    cfg: &RecurloopConfig,
    model: &RecurloopReference,
    args: &RecordArgs<'_>,
    capacity: usize,
) -> Result<Vec<slipstone_engine::recurloop::StageProbe>, String> {
    let mut cache = KvArena::try_new(cfg, args.mode, capacity).map_err(|e| e.to_string())?;
    let (prompt, decode) = args.tokens.split_at(args.prompt_len);
    if !prompt.is_empty() {
        model
            .prefill(&mut cache, prompt)
            .map_err(|e| e.to_string())?;
    }
    let mut probes = Vec::with_capacity(decode.len());
    for &tok in decode {
        let (_step, probe) = model
            .decode_one_probed(&mut cache, tok)
            .map_err(|e| e.to_string())?;
        probes.push(probe);
    }
    Ok(probes)
}

#[cfg(target_os = "linux")]
fn record_recurloop_cuda(
    base: &RecurloopReference,
    args: &RecordArgs<'_>,
    capacity: usize,
) -> Result<Vec<slipstone_engine::recurloop::StageProbe>, String> {
    use slipstone_engine::ffi::cuda::Cuda;
    use slipstone_engine::recurloop::RecurloopCuda;

    let prec = args
        .precision
        .packed()
        .ok_or_else(|| "CUDA backend requires --precision bf16 or q8_0".to_owned())?;
    let cuda = Cuda::load_hardened(&slipstone_engine::loader::driver_path())
        .map_err(|e| format!("CUDA driver: {e}"))?;
    let dev = cuda.device(0).map_err(|e| format!("CUDA device 0: {e}"))?;
    let ctx = dev.context().map_err(|e| format!("CUDA context: {e}"))?;
    let engine =
        RecurloopCuda::open(&ctx, base, prec, RECORD_DEVICE_BUDGET).map_err(|e| e.to_string())?;
    let mut cache = engine
        .try_cache(args.mode, capacity)
        .map_err(|e| e.to_string())?;
    let (prompt, decode) = args.tokens.split_at(args.prompt_len);
    if !prompt.is_empty() {
        engine
            .prefill(&mut cache, prompt)
            .map_err(|e| e.to_string())?;
    }
    let mut probes = Vec::with_capacity(decode.len());
    for &tok in decode {
        let (_step, probe) = engine
            .decode_one_probed(&mut cache, tok)
            .map_err(|e| e.to_string())?;
        probes.push(probe);
    }
    Ok(probes)
}

#[cfg(not(target_os = "linux"))]
fn record_recurloop_cuda(
    _base: &RecurloopReference,
    _args: &RecordArgs<'_>,
    _capacity: usize,
) -> Result<Vec<slipstone_engine::recurloop::StageProbe>, String> {
    Err("CUDA recording is only available on Linux".to_owned())
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn record_recurloop_metal(
    base: &RecurloopReference,
    args: &RecordArgs<'_>,
    capacity: usize,
) -> Result<Vec<slipstone_engine::recurloop::StageProbe>, String> {
    use slipstone_engine::ffi::metal::Device;
    use slipstone_engine::recurloop::RecurloopMetal;

    let prec = args
        .precision
        .packed()
        .ok_or_else(|| "Metal backend requires --precision bf16 or q8_0".to_owned())?;
    let dev = Device::open().map_err(|e| format!("Metal device: {e}"))?;
    let engine =
        RecurloopMetal::open(dev, base, prec, RECORD_DEVICE_BUDGET).map_err(|e| e.to_string())?;
    let mut cache = engine
        .try_cache(args.mode, capacity)
        .map_err(|e| e.to_string())?;
    let (prompt, decode) = args.tokens.split_at(args.prompt_len);
    if !prompt.is_empty() {
        engine
            .prefill(&mut cache, prompt)
            .map_err(|e| e.to_string())?;
    }
    let mut probes = Vec::with_capacity(decode.len());
    for &tok in decode {
        let (_step, probe) = engine
            .decode_one_probed(&mut cache, tok)
            .map_err(|e| e.to_string())?;
        probes.push(probe);
    }
    Ok(probes)
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn record_recurloop_metal(
    _base: &RecurloopReference,
    _args: &RecordArgs<'_>,
    _capacity: usize,
) -> Result<Vec<slipstone_engine::recurloop::StageProbe>, String> {
    Err("Metal recording is only available on Apple Silicon macOS".to_owned())
}

fn run(args: &[String], out: &mut impl Write) -> Result<u8, String> {
    match parse(args)? {
        Command::Help => out
            .write_all(HELP.as_bytes())
            .map_err(|error| error.to_string())?,
        Command::Record(args) => record_recurloop(&args, out)?,
        Command::Inspect { path, json } => {
            let file = File::open(path).map_err(|error| format!("{path:?}: {error}"))?;
            match inspect(BufReader::new(file), json, out) {
                // The reader of a pipe (`| head`) closed it early: stop quietly,
                // as other command-line tools do, instead of reporting the
                // input path with "Broken pipe".
                Err(TraceError::Io(error)) if error.kind() == io::ErrorKind::BrokenPipe => {}
                result => result.map_err(|error| format!("{path:?}: {error}"))?,
            }
        }
        Command::Compare(args) => {
            let report = compare_files(args.reference, args.candidate, &args.policy)
                .map_err(|error| error.to_string())?;
            let rendered = if args.json {
                format_json(&report)
            } else {
                format_markdown(&report)
            };
            if let Some(path) = args.out {
                save_report(path, &args, &rendered)?;
            }
            out.write_all(rendered.as_bytes())
                .map_err(|error| error.to_string())?;
            return Ok(u8::from(!report.passed()));
        }
    }
    Ok(0)
}

pub(crate) fn main(args: &[String]) -> ExitCode {
    let mut stdout = io::stdout().lock();
    // `inspect` stops quietly when its reader closes the pipe (see `run`); the
    // final flush of what it had buffered must not turn that into an error.
    let inspecting = args.first().is_some_and(|command| command == "inspect");
    match run(args, &mut stdout).and_then(|code| {
        match stdout.flush() {
            Err(error) if inspecting && error.kind() == io::ErrorKind::BrokenPipe => {}
            result => result.map_err(|error| error.to_string())?,
        }
        Ok(code)
    }) {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            eprintln!("slipstone trace: {error}\n(see `slipstone help trace`)");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "test fixture and assertion failures should fail the test"
)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    use slipstone_engine::trace::{CheckpointMeta, LayerRef, TraceDtype, TraceWriter};
    use slipstone_text::go_json;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|arg| (*arg).to_owned()).collect()
    }

    struct FixtureDir(PathBuf);

    impl FixtureDir {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("slipstone-trace-{name}-{}", std::process::id()));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }

        fn path(&self, name: &str) -> String {
            self.0.join(name).into_os_string().into_string().unwrap()
        }

        fn trace(&self, name: &str, stage: &str, values: &[f32; 4]) -> String {
            let header = TraceHeader {
                model_id: "test \"model\"".to_owned(),
                backend: "cpu-fp32".to_owned(),
                weight_precision: "bf16".to_owned(),
                input_tokens: vec![7, 5],
                config_digest: [0xaa; 32],
            };
            let path = self.path(name);
            let mut writer = TraceWriter::new(File::create(&path).unwrap(), header).unwrap();
            writer
                .record(
                    CheckpointMeta {
                        token_pos: 1,
                        pass_index: 0,
                        layer: LayerRef::Layer(2),
                        stage,
                        layout: "row_major",
                        dtype: TraceDtype::Bf16,
                        shape: &[2, 2],
                    },
                    values,
                )
                .unwrap();
            assert_eq!(writer.finish().unwrap(), 1);
            path
        }
    }

    impl Drop for FixtureDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn trace_flags_set_policy_and_validate_arguments() {
        let flags = strings(&[
            "compare",
            "ref",
            "cand",
            "--abs",
            "0.125",
            "--rel",
            "0.25",
            "--min-cosine",
            "-0.5",
            "--nan-policy",
            "match",
            "--allow-config-mismatch",
            "--allow-token-mismatch",
            "--json",
            "--out",
            "report.json",
        ]);
        let Command::Compare(args) = parse(&flags).unwrap() else {
            unreachable!();
        };
        assert_eq!(
            args.policy,
            ComparePolicy {
                abs_tol: 0.125,
                rel_tol: 0.25,
                min_cosine: Some(-0.5),
                nan_policy: NanPolicy::MatchExact,
                require_same_config_digest: false,
                require_same_tokens: false,
            }
        );
        assert!(args.json);
        assert_eq!(args.out, Some("report.json"));
        for bad in [
            &["inspect"][..],
            &["inspect", "file", "--abs", "0"],
            &["compare", "ref", "--json"],
            &["compare", "ref", "cand", "--unknown"],
            &["compare", "ref", "cand", "--out", "--json"],
            &["compare", "ref", "cand", "--rel", "NaN"],
            &["compare", "ref", "cand", "--abs", "-1"],
            &["compare", "ref", "cand", "--min-cosine", "2"],
            &["compare", "ref", "cand", "--nan-policy", "maybe"],
        ] {
            assert!(parse(&strings(bad)).is_err(), "{bad:?}");
        }
        assert!(matches!(
            parse(&strings(&["compare", "--help"])),
            Ok(Command::Help)
        ));
    }

    #[test]
    fn inspect_displays_header_shape_dtype_and_finite_stats() {
        let fixtures = FixtureDir::new("inspect");
        let path = fixtures.trace(
            "example.sliptrace",
            "hc_mix",
            &[-3.0, 3.0, f32::NAN, f32::INFINITY],
        );
        let mut out = Vec::new();
        assert_eq!(run(&strings(&["inspect", &path]), &mut out).unwrap(), 0);
        let markdown = String::from_utf8(out).unwrap();
        assert!(markdown.contains("Backend \"cpu-fp32\""));
        assert!(markdown.contains("Forced tokens [7, 5]"));
        assert!(markdown.contains(&format!("Config SHA-256 {}", "aa".repeat(32))));
        assert!(markdown.contains(
            "layer[2] | \"hc\\_mix\" | \"row\\_major\" | bf16 | [2, 2] | -3 | 3 | 3 | 1 | 1 |"
        ));

        let mut out = Vec::new();
        assert_eq!(
            run(&strings(&["inspect", &path, "--json"]), &mut out).unwrap(),
            0
        );
        let json = String::from_utf8(out).unwrap();
        assert!(go_json::parse(&json).is_ok());
        assert!(json.contains(r#""model_id":"test \"model\"""#));
        assert!(json.contains(r#""layout":"row_major","dtype":"bf16","shape":[2, 2],"min":-3,"max":3,"rms":3,"nan_count":1,"inf_count":1"#));
    }

    struct FailingWriter(io::ErrorKind);

    impl Write for FailingWriter {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(self.0))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn inspect_stops_quietly_when_the_output_pipe_closes() {
        let fixtures = FixtureDir::new("inspect-pipe");
        let path = fixtures.trace("example.sliptrace", "hc_mix", &[1.0, 2.0, 3.0, 4.0]);
        for json in [false, true] {
            let args = if json {
                strings(&["inspect", &path, "--json"])
            } else {
                strings(&["inspect", &path])
            };
            let mut closed = FailingWriter(io::ErrorKind::BrokenPipe);
            assert_eq!(run(&args, &mut closed).unwrap(), 0);
        }
        // Any other write failure is still an error that names the input.
        let mut full = FailingWriter(io::ErrorKind::StorageFull);
        let error = run(&strings(&["inspect", &path]), &mut full).unwrap_err();
        assert!(error.contains("example.sliptrace"), "{error}");
        // So is a missing or invalid input.
        let mut closed = FailingWriter(io::ErrorKind::BrokenPipe);
        assert!(
            run(
                &strings(&["inspect", &fixtures.path("missing.sliptrace")]),
                &mut closed
            )
            .is_err()
        );
    }

    #[test]
    fn compare_pass_divergence_and_structure_have_distinct_reports() {
        let fixtures = FixtureDir::new("compare");
        let reference = fixtures.trace("reference.sliptrace", "hc_mix", &[1.0; 4]);
        let matching = fixtures.trace("matching.sliptrace", "hc_mix", &[1.0; 4]);
        let diverging = fixtures.trace("diverging.sliptrace", "hc_mix", &[1.0, 1.0, 2.0, 1.0]);
        let structural = fixtures.trace("structural.sliptrace", "ffn_out", &[1.0; 4]);
        let output = fixtures.path("report.json");
        let mut out = Vec::new();
        let pass = strings(&["compare", &reference, &matching, "--json", "--out", &output]);
        assert_eq!(run(&pass, &mut out).unwrap(), 0);
        assert_eq!(fs::read(&output).unwrap(), out);
        let json = String::from_utf8(out).unwrap();
        assert!(go_json::parse(&json).is_ok());
        assert!(json.contains(r#""passed":true"#));

        let mut out = Vec::new();
        let fail = strings(&["compare", &reference, &diverging, "--out", &output]);
        assert_eq!(run(&fail, &mut out).unwrap(), 1);
        assert_eq!(fs::read(&output).unwrap(), out);
        let markdown = String::from_utf8(out).unwrap();
        assert!(markdown.contains("**FAIL**"));
        assert!(markdown.contains("layer[2], stage \"hc\\_mix\", flat index 2, coords [1, 0]"));
        assert!(markdown.contains("ref 1, cand 2, abs_err 1, rel_err 1"));

        let mut out = Vec::new();
        assert_eq!(
            run(&strings(&["compare", &reference, &structural]), &mut out).unwrap(),
            1
        );
        assert!(
            String::from_utf8(out)
                .unwrap()
                .contains("Structural mismatch at checkpoint 0 in stage")
        );
    }

    #[test]
    fn bad_input_and_output_paths_report_errors() {
        let fixtures = FixtureDir::new("errors");
        let path = fixtures.trace("reference.sliptrace", "hc_mix", &[1.0; 4]);
        let source = fs::read(&path).unwrap();
        let missing = fixtures.path("missing.sliptrace");
        let truncated = fixtures.path("truncated.sliptrace");
        fs::write(&truncated, source.split_last().unwrap().1).unwrap();
        assert!(run(&strings(&["compare", &path, &missing]), &mut Vec::new()).is_err());
        assert!(
            run(
                &strings(&["inspect", &truncated, "--json"]),
                &mut Vec::new()
            )
            .is_err()
        );
        assert!(
            run(
                &strings(&["compare", &path, &path, "--out", &path]),
                &mut Vec::new()
            )
            .is_err()
        );
        assert_eq!(fs::read(&path).unwrap(), source);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "end-to-end record, inspect, and compare coverage"
    )]
    fn record_recurloop_cpu_roundtrips_through_inspect_and_compare() {
        let fixtures = FixtureDir::new("record-recurloop");
        let bf16_a = fixtures.path("cpu-bf16-a.sliptrace");
        let bf16_b = fixtures.path("cpu-bf16-b.sliptrace");
        let q8 = fixtures.path("cpu-q8.sliptrace");
        let f32_path = fixtures.path("cpu-f32.sliptrace");

        let mut out = Vec::new();
        assert_eq!(
            run(
                &strings(&[
                    "record",
                    "--model",
                    "recurloop-synthetic",
                    "--backend",
                    "cpu",
                    "--precision",
                    "bf16",
                    "--tokens",
                    "3,7,1,5",
                    "--out",
                    &bf16_a,
                ]),
                &mut out,
            )
            .unwrap(),
            0
        );
        let summary = String::from_utf8(out).unwrap();
        assert!(summary.contains("recorded 68 checkpoints (4 tokens, cpu-fp32, bf16"));

        assert_eq!(
            run(
                &strings(&[
                    "record",
                    "--model",
                    "recurloop-synthetic",
                    "--backend",
                    "cpu",
                    "--precision",
                    "bf16",
                    "--tokens",
                    "3,7,1,5",
                    "--out",
                    &bf16_b,
                ]),
                &mut Vec::new(),
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(
                &strings(&[
                    "record",
                    "--model",
                    "recurloop-synthetic",
                    "--backend",
                    "cpu",
                    "--precision",
                    "q8_0",
                    "--tokens",
                    "3,7,1,5",
                    "--out",
                    &q8,
                ]),
                &mut Vec::new(),
            )
            .unwrap(),
            0
        );
        assert_eq!(
            run(
                &strings(&[
                    "record",
                    "--model",
                    "recurloop-synthetic",
                    "--backend",
                    "cpu",
                    "--precision",
                    "f32",
                    "--tokens",
                    "3,7,1,5",
                    "--out",
                    &f32_path,
                ]),
                &mut Vec::new(),
            )
            .unwrap(),
            0
        );

        let mut inspect_out = Vec::new();
        assert_eq!(
            run(&strings(&["inspect", &bf16_a, "--json"]), &mut inspect_out).unwrap(),
            0
        );
        let inspect_json = String::from_utf8(inspect_out).unwrap();
        assert!(go_json::parse(&inspect_json).is_ok());
        assert!(inspect_json.contains(r#""model_id":"recurloop-synthetic""#));
        assert!(inspect_json.contains(r#""stage":"hc_attn_router_alpha""#));
        assert!(inspect_json.contains(r#""stage":"logits""#));

        // Identical CPU runs pass exact comparison.
        let mut cmp_ok = Vec::new();
        assert_eq!(
            run(
                &strings(&["compare", &bf16_a, &bf16_b, "--abs", "0", "--rel", "0"]),
                &mut cmp_ok,
            )
            .unwrap(),
            0
        );
        assert!(String::from_utf8(cmp_ok).unwrap().contains("**PASS**"));

        // Different precisions fail closed on config_digest without waiver.
        let mut cmp_digest = Vec::new();
        assert_eq!(
            run(&strings(&["compare", &bf16_a, &q8]), &mut cmp_digest).unwrap(),
            1
        );
        assert!(
            String::from_utf8(cmp_digest)
                .unwrap()
                .contains("config_digest")
        );

        // Waiving config digest between f32 and bf16 pinpoints quantization drift at tight tol.
        let mut cmp_drift = Vec::new();
        assert_eq!(
            run(
                &strings(&[
                    "compare",
                    &f32_path,
                    &bf16_a,
                    "--allow-config-mismatch",
                    "--abs",
                    "1e-7",
                    "--rel",
                    "1e-7",
                ]),
                &mut cmp_drift,
            )
            .unwrap(),
            1
        );
        assert!(String::from_utf8(cmp_drift).unwrap().contains("**FAIL**"));

        // GPU backend rejects raw f32.
        assert!(
            run(
                &strings(&[
                    "record",
                    "--model",
                    "recurloop-synthetic",
                    "--backend",
                    "cuda",
                    "--precision",
                    "f32",
                    "--out",
                    &bf16_a,
                ]),
                &mut Vec::new(),
            )
            .is_err()
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "covers Gates 1A(a), 1A(b), 1B(a), active LoopCD/Prompt-Split, and CLI refusals"
    )]
    fn record_loopcd_and_prompt_split_gates() {
        let fixtures = FixtureDir::new("record-loopcd-ps");
        let base_t3 = fixtures.path("base-t3.sliptrace");
        let zero_t3 = fixtures.path("zero-t3.sliptrace");
        let cd_t3 = fixtures.path("cd-t3.sliptrace");
        let t1_plain = fixtures.path("t1-plain.sliptrace");
        let t1_cd_ps = fixtures.path("t1-cd-ps.sliptrace");
        let ps_t3 = fixtures.path("ps-t3.sliptrace");
        let unif_p2 = fixtures.path("unif-p2.sliptrace");

        // Gate 1A(a): --loopcd-omega 0 is byte-identical to omitted --loopcd-omega.
        for (path, extra) in [
            (&base_t3, &[][..]),
            (&zero_t3, &["--loopcd-omega", "0"][..]),
        ] {
            let mut argv = vec![
                "record",
                "--model",
                "recurloop-synthetic",
                "--backend",
                "cpu",
                "--precision",
                "bf16",
                "--tokens",
                "3,7,1,5",
                "--out",
                path,
            ];
            argv.extend_from_slice(extra);
            assert_eq!(run(&strings(&argv), &mut Vec::new()).unwrap(), 0);
        }
        assert_eq!(fs::read(&base_t3).unwrap(), fs::read(&zero_t3).unwrap());

        // Gate 1A(b) + Gate 1B(a): T=1 with active omega and prompt-split is byte-identical
        // to T=1 plain with the same --prompt-len.
        for (path, extra) in [
            (
                &t1_plain,
                &["--core-iterations", "1", "--prompt-len", "2"][..],
            ),
            (
                &t1_cd_ps,
                &[
                    "--core-iterations",
                    "1",
                    "--loopcd-omega",
                    "0.5",
                    "--schedule",
                    "prompt-split",
                    "--prompt-len",
                    "2",
                ][..],
            ),
        ] {
            let mut argv = vec![
                "record",
                "--model",
                "recurloop-synthetic",
                "--backend",
                "cpu",
                "--precision",
                "bf16",
                "--tokens",
                "3,7,1,5",
                "--out",
                path,
            ];
            argv.extend_from_slice(extra);
            assert_eq!(run(&strings(&argv), &mut Vec::new()).unwrap(), 0);
        }
        assert_eq!(fs::read(&t1_plain).unwrap(), fs::read(&t1_cd_ps).unwrap());

        // Active LoopCD emits 20 checkpoints/token (17 + 3 loopcd.*) and changes config_digest.
        let mut cd_out = Vec::new();
        assert_eq!(
            run(
                &strings(&[
                    "record",
                    "--model",
                    "recurloop-synthetic",
                    "--backend",
                    "cpu",
                    "--precision",
                    "bf16",
                    "--core-iterations",
                    "3",
                    "--loopcd-omega",
                    "0.15",
                    "--tokens",
                    "3,7,1,5",
                    "--out",
                    &cd_t3,
                ]),
                &mut cd_out,
            )
            .unwrap(),
            0
        );
        assert!(
            String::from_utf8(cd_out)
                .unwrap()
                .contains("recorded 80 checkpoints (4 tokens")
        );
        let mut insp = Vec::new();
        assert_eq!(
            run(&strings(&["inspect", &cd_t3, "--json"]), &mut insp).unwrap(),
            0
        );
        let insp_json = String::from_utf8(insp).unwrap();
        assert!(insp_json.contains(r#""stage":"loopcd.s0","layout":"[stream,d]""#));
        assert!(insp_json.contains(r#""stage":"loopcd.extrap","layout":"[stream,d]""#));
        assert!(insp_json.contains(r#""stage":"loopcd.out","layout":"[stream,d]""#));

        // Compare refuses CD-on vs CD-off on config_digest.
        let mut cmp_cd = Vec::new();
        assert_eq!(
            run(&strings(&["compare", &base_t3, &cd_t3]), &mut cmp_cd).unwrap(),
            1
        );
        assert!(String::from_utf8(cmp_cd).unwrap().contains("config_digest"));

        // Active Prompt-Split with --prompt-len 2 records positions 2 and 3, and diverges
        // from Uniform with --prompt-len 2 under --allow-config-mismatch.
        for (path, sched) in [(&unif_p2, "uniform"), (&ps_t3, "prompt-split")] {
            let mut rec_out = Vec::new();
            assert_eq!(
                run(
                    &strings(&[
                        "record",
                        "--model",
                        "recurloop-synthetic",
                        "--backend",
                        "cpu",
                        "--precision",
                        "f32",
                        "--core-iterations",
                        "3",
                        "--schedule",
                        sched,
                        "--prompt-len",
                        "2",
                        "--tokens",
                        "3,7,1,5",
                        "--out",
                        path,
                    ]),
                    &mut rec_out,
                )
                .unwrap(),
                0
            );
            assert!(
                String::from_utf8(rec_out)
                    .unwrap()
                    .contains("recorded 34 checkpoints (2 tokens")
            );
        }
        let mut cmp_ps_digest = Vec::new();
        assert_eq!(
            run(&strings(&["compare", &unif_p2, &ps_t3]), &mut cmp_ps_digest).unwrap(),
            1
        );
        assert!(
            String::from_utf8(cmp_ps_digest)
                .unwrap()
                .contains("config_digest")
        );

        // Invalid flags are refused cleanly.
        for bad in [
            &["--loopcd-omega", "-0.1"][..],
            &["--loopcd-omega", "1.5"][..],
            &["--loopcd-omega", "NaN"][..],
            &["--loopcd-eps", "0"][..],
            &["--core-iterations", "0"][..],
            &["--schedule", "bad"][..],
            &["--prompt-len", "4"][..],
        ] {
            let mut argv = vec![
                "record",
                "--model",
                "recurloop-synthetic",
                "--backend",
                "cpu",
                "--tokens",
                "3,7,1,5",
                "--out",
                &base_t3,
            ];
            argv.extend_from_slice(bad);
            assert!(run(&strings(&argv), &mut Vec::new()).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn inspect_markdown_escapes_c1_bidi_and_link_syntax_in_stage_and_layout() {
        let mut trace_bytes = Vec::new();
        let header = TraceHeader {
            model_id: "test".to_owned(),
            backend: "cpu".to_owned(),
            weight_precision: "f32".to_owned(),
            config_digest: [1; 32],
            input_tokens: vec![1],
        };
        {
            let mut writer = TraceWriter::new(&mut trace_bytes, &header).unwrap();
            let hostile = "s\u{009b}31m\u{202e}[click](http://x)*em*";
            writer
                .record(
                    CheckpointMeta {
                        token_pos: 0,
                        pass_index: 0,
                        layer: LayerRef::Layer(0),
                        stage: hostile,
                        layout: hostile,
                        dtype: TraceDtype::F32,
                        shape: &[1],
                    },
                    &[1.0],
                )
                .unwrap();
            writer.finish().unwrap();
        }
        let mut md = Vec::new();
        inspect(trace_bytes.as_slice(), false, &mut md).unwrap();
        let text = String::from_utf8(md).unwrap();
        assert!(!text.contains('\u{009b}'));
        assert!(!text.contains('\u{202e}'));
        assert!(!text.contains("[click](http://x)"));
        assert!(text.contains("\\u009b"));
        assert!(text.contains("\\u202e"));
        assert!(text.contains("&#91;click&#93;&#40;http://x&#41;"));
    }
}
