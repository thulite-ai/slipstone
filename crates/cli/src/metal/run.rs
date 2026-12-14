//! The Metal runner's modes (`run`, `bench`, `profile`, `serve`, `check`, `vision`).
#![forbid(unsafe_code)]
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::indexing_slicing,
    clippy::many_single_char_names,
    reason = "a command-line runner over one model's fixed shapes: it prints its progress and report; short names for one exchange's fetch and judge"
)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

use slipstone_engine::Refusal;
use slipstone_engine::ffi::metal::Device;
use slipstone_engine::inkling2::engine::Inkling2ArchConfig;
use slipstone_engine::inkling2::metal::MAX_LOGIT_ROWS;
use slipstone_engine::inkling2::metal::dflash2::{
    MetalDFlash2Drafter, MetalDFlash2Options, prefill_dflash2, speculate_dflash2,
};
use slipstone_engine::inkling2::metal::dspark::{DsparkMetal, DsparkMetalOptions};
use slipstone_engine::inkling2::metal::engine::{Inkling2MetalEngine, MetalOptions};
use slipstone_engine::inkling2::metal::speculate::{
    DraftLen, DraftModel, SpecStats, prefill_flushed, speculate,
};
use slipstone_text::api::{Message, ThinkSetting, ThinkValue};
use slipstone_text::parsers::Inkling2Parser;
use slipstone_text::renderers::render_with_renderer;
use slipstone_text::tokenizer::{
    Tokenizer, TokenizerConfig, flush_valid_utf8_prefix, load_from_bytes_with_config,
};

pub(crate) mod bonsai;
pub(crate) mod images;
pub(crate) mod serve;
pub(crate) mod vision_bench;

const PROMPT_FACTS: &str = "What is the capital of France, and what is 17 * 23? Answer briefly.";
const PROMPT_RUST: &str =
    "Write a concise Rust function is_prime(n: u64) -> bool without external crates.";
const PROMPT_MATH: &str =
    "A train leaves at 3:40 PM and travels 245 km at 70 km/h. When does it arrive? Show the steps.";
const PROMPT_LRU: &str = "Implement an LRU cache in Rust without external crates: a struct LruCache<K, V> with new(capacity), get(&mut self, key) -> Option<&V> and put(&mut self, key, value), using a HashMap and a doubly linked list over a Vec of nodes. Include a short test.";
/// The needle: a code the model can only know from the prompt.
const NEEDLE_CODE: &str = "COBALT-4829-ZEPHYR";
/// Tokens a needle answer may take (its thinking, then the answer).
const NEEDLE_TOKENS: usize = 384;
/// The default global capacity: 256 Ki positions.
const DEFAULT_CTX: usize = 1 << 18;

pub(crate) fn bad(detail: impl Into<String>) -> Refusal {
    Refusal::Loader {
        check: "metal run",
        detail: detail.into(),
    }
}

/// The tokenizer and the checkpoint's config text.
pub(crate) struct Text {
    pub(crate) tokenizer: Tokenizer,
    pub(crate) config: String,
}

fn read(dir: &Path, name: &str) -> Result<Vec<u8>, Refusal> {
    std::fs::read(dir.join(name)).map_err(|e| bad(format!("{name}: {e}")))
}

pub(crate) fn load_text(dir: &Path) -> Result<Text, Refusal> {
    let config = read(dir, "config.json")?;
    let tc = TokenizerConfig {
        tokenizer_config_json: read(dir, "tokenizer_config.json")?,
        generation_config_json: read(dir, "generation_config.json")?,
        special_tokens_map_json: read(dir, "special_tokens_map.json")?,
        config_json: config.clone(),
    };
    let tokenizer = load_from_bytes_with_config(&read(dir, "tokenizer.json")?, Some(&tc))
        .map_err(|e| bad(format!("tokenizer: {}", e.0)))?;
    let config = String::from_utf8(config).map_err(|_| bad("config.json: not UTF-8"))?;
    Ok(Text { tokenizer, config })
}

fn think_value(think: Option<&str>) -> Option<ThinkValue> {
    think.map(|t| ThinkValue {
        value: Some(match t {
            "true" => ThinkSetting::Bool(true),
            "false" => ThinkSetting::Bool(false),
            other => ThinkSetting::String(other.to_owned()),
        }),
    })
}

/// The prompt as Ollama renders and tokenizes it.
fn encode(t: &Text, prompt: &str, think: Option<&ThinkValue>) -> Result<Vec<u32>, Refusal> {
    let msg = Message {
        role: "user".to_owned(),
        content: prompt.to_owned(),
        ..Message::default()
    };
    let rendered = render_with_renderer("inkling2", &[msg], &[], think, false)
        .map_err(|e| bad(format!("render: {}", e.0)))?;
    t.tokenizer
        .encode(&rendered, t.tokenizer.add_bos())
        .iter()
        .map(|&i| u32::try_from(i).map_err(|_| bad(format!("token {i}"))))
        .collect()
}

/// Generated tokens' (raw, content, thinking) text, parsed as Ollama does.
pub(crate) fn texts(
    t: &Text,
    tokens: &[u32],
    think: Option<&ThinkValue>,
) -> (String, String, String) {
    let mut parser = Inkling2Parser::default();
    parser.init(&[], think);
    let mut buf = Vec::new();
    let (mut raw, mut content, mut thinking) = (String::new(), String::new(), String::new());
    for &tok in tokens {
        let piece = t.tokenizer.decode_bytes(&[tok.cast_signed()]);
        let is_special = !piece.is_empty() && t.tokenizer.is_special_id(tok.cast_signed());
        if is_special {
            if !buf.is_empty() {
                let dangling = String::from_utf8_lossy(&buf).into_owned();
                buf.clear();
                raw.push_str(&dangling);
                let (c, th, _) = parser
                    .add_token(&dangling, false, false)
                    .unwrap_or_else(|(r, _)| r);
                content.push_str(&c);
                thinking.push_str(&th);
            }
            let special = String::from_utf8_lossy(&piece);
            raw.push_str(&special);
            let (c, th, _) = parser
                .add_token(&special, true, false)
                .unwrap_or_else(|(r, _)| r);
            content.push_str(&c);
            thinking.push_str(&th);
        } else {
            buf.extend(piece);
            let chunk = flush_valid_utf8_prefix(&mut buf);
            raw.push_str(&chunk);
            let (c, th, _) = parser
                .add_token(&chunk, false, false)
                .unwrap_or_else(|(r, _)| r);
            content.push_str(&c);
            thinking.push_str(&th);
        }
    }
    let mut tail = flush_valid_utf8_prefix(&mut buf);
    if !buf.is_empty() {
        tail.push_str(&String::from_utf8_lossy(&buf));
        buf.clear();
    }
    raw.push_str(&tail);
    let (c, th, _) = parser
        .add_token(&tail, false, true)
        .unwrap_or_else(|(r, _)| r);
    content.push_str(&c);
    thinking.push_str(&th);
    (raw, content, thinking)
}

/// `n` deterministic filler sentences.
fn filler(n: usize) -> Vec<String> {
    const SUBJECTS: [&str; 8] = [
        "The archivist",
        "A gardener",
        "The ferry captain",
        "An old clockmaker",
        "The night baker",
        "A surveyor",
        "The librarian",
        "A beekeeper",
    ];
    const VERBS: [&str; 8] = [
        "recorded",
        "counted",
        "painted",
        "measured",
        "repaired",
        "catalogued",
        "described",
        "collected",
    ];
    const OBJECTS: [&str; 8] = [
        "the river stones",
        "seventeen lanterns",
        "a row of copper bells",
        "the northern hedges",
        "two hundred maps",
        "the harbor tides",
        "a box of letters",
        "the winter apples",
    ];
    const PLACES: [&str; 8] = [
        "near the mill",
        "by the east gate",
        "under the bridge",
        "in the market square",
        "beside the chapel",
        "at the lighthouse",
        "on the hill road",
        "in the old orchard",
    ];
    let mut x: u64 = 0x2545_f491_4f6c_dd1d;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let pick = |shift: u32| (x >> shift) as usize % 8;
            format!(
                "{} {} {} {} on day {}.",
                SUBJECTS[pick(0)],
                VERBS[pick(8)],
                OBJECTS[pick(16)],
                PLACES[pick(24)],
                i % 365 + 1
            )
        })
        .collect()
}

/// Exactly `n` tokens of filler (no chat template).
fn filler_ids(t: &Text, n: usize) -> Result<Vec<u32>, Refusal> {
    let text = filler(n / 8 + 16).join(" ");
    let ids = t.tokenizer.encode(&text, t.tokenizer.add_bos());
    if ids.len() < n {
        return Err(bad(format!("filler of {} tokens, not {n}", ids.len())));
    }
    ids[..n]
        .iter()
        .map(|&i| u32::try_from(i).map_err(|_| bad(format!("token {i}"))))
        .collect()
}

/// The needle prompt of at most `n` tokens: filler with the code's sentence
/// at the middle, then the question.
pub(crate) fn needle_prompt(
    t: &Text,
    n: usize,
    think: Option<&ThinkValue>,
) -> Result<Vec<u32>, Refusal> {
    let question =
        "What is the secret code mentioned in the text above? Answer with the code only.";
    let build = |sentences: usize| -> Result<Vec<u32>, Refusal> {
        let mut body = filler(sentences);
        body.insert(
            sentences / 2,
            format!("Remember this carefully: the secret code is {NEEDLE_CODE}."),
        );
        encode(t, &format!("{}\n\n{question}", body.join(" ")), think)
    };
    let probe = build(256)?.len();
    let rate = (probe as f64 / 256.0).max(1.0);
    let mut sentences = ((n as f64 * 0.995) / rate) as usize;
    loop {
        let ids = build(sentences)?;
        if ids.len() <= n {
            return Ok(ids);
        }
        let over = ids.len() - n;
        sentences = sentences.saturating_sub((over as f64 / rate) as usize + 1);
        if sentences == 0 {
            return Err(bad("no needle prompt fits"));
        }
    }
}

pub(crate) fn num(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        format!("\"{v}\"")
    }
}

pub(crate) fn text(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A JSON object from its fields (each value already JSON).
pub(crate) fn obj(fields: &[(&str, String)]) -> String {
    let body: Vec<String> = fields
        .iter()
        .map(|(k, v)| format!("{}: {v}", text(k)))
        .collect();
    format!("{{{}}}", body.join(", "))
}

/// This process's resident size, bytes (`ps -o rss=`).
pub(crate) fn rss_bytes() -> u64 {
    let pid = std::process::id().to_string();
    Command::new("/bin/ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map_or(0, |kb| kb << 10)
}

/// The system's swap in use, bytes (`sysctl -n vm.swapusage`'s `used`).
pub(crate) fn swap_used() -> u64 {
    let out = Command::new("/usr/sbin/sysctl")
        .args(["-n", "vm.swapusage"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .unwrap_or_default();
    let used = out
        .split("used = ")
        .nth(1)
        .and_then(|r| r.split_whitespace().next())
        .unwrap_or("0M");
    let (n, unit) = used.split_at(used.len().saturating_sub(1));
    let v: f64 = n.parse().unwrap_or(0.0);
    let scale = match unit {
        "G" => 1024.0 * 1024.0 * 1024.0,
        "M" => 1024.0 * 1024.0,
        "K" => 1024.0,
        _ => 1.0,
    };
    (v * scale) as u64
}

/// The parsed command line.
#[derive(Debug, Clone)]
pub(crate) struct Args {
    pub(crate) checkpoint: PathBuf,
    pub(crate) prompt: String,
    pub(crate) max_tokens: usize,
    pub(crate) ctx: usize,
    pub(crate) max_rows: usize,
    pub(crate) think: Option<String>,
    pub(crate) prefill: Vec<usize>,
    pub(crate) needles: Vec<usize>,
    pub(crate) out: Option<String>,
    pub(crate) draft_len: usize,
    /// `--draft-len auto`: the dspark draft length chosen a round at a time.
    pub(crate) draft_auto: bool,
    /// The `dspark` drafter GGUF (`--draft-gguf`).
    pub(crate) draft_gguf: Option<PathBuf>,
    /// The NVFP4 `DFlash2` drafter folder (`--dflash2-dir`).
    pub(crate) dflash2_dir: Option<PathBuf>,
    /// Override `DFlash2` `final_logit_softcapping` (`--dflash2-softcap`, default `0.0`; `config` keeps `config.json`).
    pub(crate) dflash2_softcap: Option<f32>,
    /// `profile`'s pass sizes (`--profile-rows`; default 1, 8 and the
    /// row capacity).
    pub(crate) profile_rows: Vec<usize>,
    /// `profile`'s context before each pass (`--profile-pos`; default 64).
    pub(crate) profile_pos: usize,
    pub(crate) exact_prefill: bool,
    /// The suite parts to run (`prompts`, `prefill`, `needles`).
    pub(crate) suites: Vec<String>,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        checkpoint: PathBuf::new(),
        prompt: PROMPT_FACTS.to_owned(),
        max_tokens: 256,
        ctx: DEFAULT_CTX,
        max_rows: 128,
        think: None,
        // benchmark prompt lengths, 4 Ki, 32 Ki and 64 Ki tokens
        prefill: vec![4_096, 32_768, 65_536],
        needles: vec![32_768, 65_536],
        out: None,
        draft_len: 7,
        draft_auto: false,
        draft_gguf: None,
        dflash2_dir: None,
        dflash2_softcap: Some(0.0),
        profile_rows: Vec::new(),
        profile_pos: 64,
        exact_prefill: false,
        suites: vec![
            "prompts".to_owned(),
            "prefill".to_owned(),
            "needles".to_owned(),
        ],
    };
    let list = |v: &str| -> Result<Vec<usize>, String> {
        v.split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<usize>().map_err(|e| format!("{s}: {e}")))
            .collect()
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{flag} needs a value"));
        let n = |v: String| v.parse::<usize>().map_err(|e| format!("{flag}: {e}"));
        match flag.as_str() {
            "--checkpoint" => a.checkpoint = PathBuf::from(value()?),
            "--prompt" => {
                // The suite's prompts by name, else the text itself.
                let v = value()?;
                a.prompt = match v.as_str() {
                    "facts" => PROMPT_FACTS.to_owned(),
                    "rust" => PROMPT_RUST.to_owned(),
                    "math" => PROMPT_MATH.to_owned(),
                    "lru" => PROMPT_LRU.to_owned(),
                    _ => v,
                };
            }
            "--max-tokens" => a.max_tokens = n(value()?)?,
            "--ctx-size" => a.ctx = n(value()?)?,
            "--max-rows" => a.max_rows = n(value()?)?,
            "--think" => a.think = Some(value()?),
            "--prefill" => a.prefill = list(&value()?)?,
            "--needles" => a.needles = list(&value()?)?,
            "--out" => a.out = Some(value()?),
            "--draft-len" => {
                let v = value()?;
                if v == "auto" {
                    a.draft_auto = true;
                    a.draft_len = 7;
                } else {
                    a.draft_len = n(v)?;
                }
            }
            "--draft-gguf" => a.draft_gguf = Some(PathBuf::from(value()?)),
            "--dflash2-dir" => a.dflash2_dir = Some(PathBuf::from(value()?)),
            "--dflash2-softcap" => {
                let v = value()?;
                a.dflash2_softcap = if v == "config" {
                    None
                } else {
                    Some(v.parse::<f32>().map_err(|e| format!("{flag}: {e}"))?)
                };
            }
            "--profile-rows" => a.profile_rows = list(&value()?)?,
            "--profile-pos" => a.profile_pos = n(value()?)?,
            "--exact-prefill" => a.exact_prefill = true,
            "--suites" => a.suites = value()?.split(',').map(str::to_owned).collect(),
            other => return Err(format!("unknown flag {other}")),
        }
    }
    if a.checkpoint.as_os_str().is_empty() {
        return Err("--checkpoint <dir> is required".to_owned());
    }
    if a.draft_len == 0 || a.draft_len >= MAX_LOGIT_ROWS {
        return Err("--draft-len in 1..=15 or auto".to_owned());
    }
    if (a.draft_gguf.is_some() || a.dflash2_dir.is_some()) && a.draft_len > 7 {
        return Err(
            "--draft-len in 1..=7 or auto with --draft-gguf / --dflash2-dir (the block's 8 rows)"
                .to_owned(),
        );
    }
    Ok(a)
}

/// The engine and the text, loaded.
pub(crate) struct Loaded {
    pub(crate) engine: Inkling2MetalEngine,
    pub(crate) drafter: Option<DsparkMetal>,
    pub(crate) dflash2: Option<MetalDFlash2Drafter>,
    pub(crate) text: Text,
    pub(crate) load_s: f64,
}

pub(crate) fn load(a: &Args) -> Result<Loaded, Refusal> {
    let t0 = Instant::now();
    let text = load_text(&a.checkpoint)?;
    let (cfg, _) = Inkling2ArchConfig::from_config_json(&text.config, a.ctx, 1)?;
    let dev = Device::open()?;
    eprintln!(
        "device {} ({}), loading {}",
        dev.name()?,
        dev.math(),
        a.checkpoint.display()
    );
    let opts = MetalOptions {
        max_rows: a.max_rows,
        global_q4: true,
        matrix_units: !a.exact_prefill,
    };
    let engine = Inkling2MetalEngine::load_blackwell(dev, &cfg, &a.checkpoint, opts, &mut |i| {
        eprint!("\rlayer {i:2}");
    })?;
    eprintln!(
        "\rprefill chunks on the {}",
        if engine.matrix_units() {
            "matrix units (half tiles)"
        } else {
            "f32 simdgroup matrices"
        }
    );
    eprintln!(
        "\rloaded in {:.1} s: weights {:.2} GiB, KV {:.2} GiB at {} positions",
        t0.elapsed().as_secs_f64(),
        engine.weight_bytes() as f64 / f64::from(1_u32 << 30),
        engine.kv_bytes() as f64 / f64::from(1_u32 << 30),
        a.ctx
    );
    let drafter = match &a.draft_gguf {
        Some(path) => {
            let t = Instant::now();
            let d = DsparkMetal::open(&engine, path, DsparkMetalOptions::default())?;
            let (tensors, bytes) = d.uploaded();
            let k = d.kinds();
            eprintln!(
                "dspark {}: {tensors} tensors, {:.0} MiB of projections (q8_0 {}, q4_K {}, q6_K {}, f32 {}), rings {:.0} MiB, in {:.1} s",
                path.display(),
                bytes as f64 / f64::from(1_u32 << 20),
                k[0],
                k[1],
                k[2],
                k[3],
                d.kv_bytes() as f64 / f64::from(1_u32 << 20),
                t.elapsed().as_secs_f64()
            );
            Some(d)
        }
        None => None,
    };
    let dflash2 = match &a.dflash2_dir {
        Some(dir) => {
            let t = Instant::now();
            let df = MetalDFlash2Drafter::open(
                &engine,
                dir,
                MetalDFlash2Options {
                    softcap: a.dflash2_softcap,
                },
            )?;
            eprintln!(
                "dflash2 {}: {:.1} MiB weights, {:.1} MiB rings, softcap {:.1}, in {:.1} s",
                dir.display(),
                df.weight_bytes() as f64 / f64::from(1_u32 << 20),
                df.kv_bytes() as f64 / f64::from(1_u32 << 20),
                df.softcap(),
                t.elapsed().as_secs_f64()
            );
            Some(df)
        }
        None => None,
    };
    Ok(Loaded {
        engine,
        drafter,
        dflash2,
        text,
        load_s: t0.elapsed().as_secs_f64(),
    })
}

/// One greedy generation's figures.
#[derive(Debug, Clone, Default)]
pub(crate) struct Gen {
    pub(crate) prompt_tokens: usize,
    pub(crate) tokens: Vec<u32>,
    pub(crate) prefill_s: f64,
    pub(crate) decode_s: f64,
    pub(crate) ended: bool,
    pub(crate) rounds: usize,
}

impl Gen {
    pub(crate) fn decode_tps(&self) -> f64 {
        (self.tokens.len().saturating_sub(1)) as f64 / self.decode_s.max(1e-9)
    }

    pub(crate) fn prefill_tps(&self) -> f64 {
        self.prompt_tokens as f64 / self.prefill_s.max(1e-9)
    }
}

/// Greedy decoding from position 0: one token a pass.
pub(crate) fn greedy(
    e: &mut Inkling2MetalEngine,
    tok: &Tokenizer,
    prompt: &[u32],
    max: usize,
) -> Result<Gen, Refusal> {
    e.reset()?;
    let t0 = Instant::now();
    let first = e.prefill(prompt)?.ok_or_else(|| bad("an empty prompt"))?;
    let prefill_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let mut g = Gen {
        prompt_tokens: prompt.len(),
        prefill_s,
        ..Gen::default()
    };
    let mut next = first;
    loop {
        g.tokens.push(next);
        if tok.is_eos(next.cast_signed()) {
            g.ended = true;
            break;
        }
        if g.tokens.len() >= max {
            break;
        }
        next = e.forward(&[next], false)?.tokens[0];
        g.rounds += 1;
    }
    g.decode_s = t1.elapsed().as_secs_f64();
    Ok(g)
}

/// Decoding by verified blocks from position 0: each round runs the next
/// token and `draft`'s guess at the ones after it as ONE pass, keeps the
/// guesses the pass's own greedy tokens agree with plus its next token, and
/// rewinds the rest. The tokens are greedy decoding's whatever `draft`
/// guesses.
pub(crate) fn verified(
    e: &mut Inkling2MetalEngine,
    tok: &Tokenizer,
    prompt: &[u32],
    max: usize,
    k: usize,
    draft: &mut dyn FnMut(&[u32], usize) -> Vec<u32>,
) -> Result<(Gen, usize), Refusal> {
    e.reset()?;
    let t0 = Instant::now();
    let first = e.prefill(prompt)?.ok_or_else(|| bad("an empty prompt"))?;
    let prefill_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let mut g = Gen {
        prompt_tokens: prompt.len(),
        prefill_s,
        ..Gen::default()
    };
    let mut accepted = 0;
    let mut history: Vec<u32> = prompt.to_vec();
    let mut next = first;
    'outer: loop {
        g.tokens.push(next);
        history.push(next);
        if tok.is_eos(next.cast_signed()) {
            g.ended = true;
            break;
        }
        if g.tokens.len() >= max {
            break;
        }
        let room = (max - g.tokens.len()).min(k);
        let guess: Vec<u32> = draft(&history, room).into_iter().take(room).collect();
        let mut rows = vec![next];
        rows.extend_from_slice(&guess);
        let s = e.forward(&rows, true)?;
        g.rounds += 1;
        let mut j = 0;
        while j < guess.len() && guess[j] == s.tokens[j] {
            j += 1;
        }
        e.rewind(1 + j)?;
        accepted += j;
        for &t in &guess[..j] {
            g.tokens.push(t);
            history.push(t);
            if tok.is_eos(t.cast_signed()) {
                g.ended = true;
                break 'outer;
            }
            if g.tokens.len() >= max {
                break 'outer;
            }
        }
        next = s.tokens[j];
    }
    g.decode_s = t1.elapsed().as_secs_f64();
    Ok((g, accepted))
}

/// Decoding by the `dspark` drafter's rounds from position 0 (each draft
/// verified as one pass, the agreeing prefix kept): greedy decoding's
/// tokens and the rounds' figures.
pub(crate) fn drafted(
    e: &mut Inkling2MetalEngine,
    d: &mut DsparkMetal,
    tok: &Tokenizer,
    prompt: &[u32],
    max: usize,
    len: DraftLen,
) -> Result<(Gen, SpecStats), Refusal> {
    e.reset()?;
    d.reset();
    let t0 = Instant::now();
    let first = prefill_flushed(e, d, prompt)?.ok_or_else(|| bad("an empty prompt"))?;
    let prefill_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let mut model = DraftModel::default();
    let eos = |t: u32| tok.is_eos(t.cast_signed());
    let (tokens, st) = speculate((e, d), first, (max, len), &mut model, &eos, &mut |_| true)?;
    let g = Gen {
        prompt_tokens: prompt.len(),
        ended: tokens.last().is_some_and(|&t| eos(t)),
        tokens,
        prefill_s,
        decode_s: t1.elapsed().as_secs_f64(),
        rounds: st.rounds,
    };
    Ok((g, st))
}

/// Decoding by the `DFlash2` drafter's rounds from position 0 (each draft
/// verified as one pass, the agreeing prefix kept): greedy decoding's
/// tokens and the rounds' figures.
pub(crate) fn drafted_dflash2(
    e: &mut Inkling2MetalEngine,
    df: &mut MetalDFlash2Drafter,
    tok: &Tokenizer,
    prompt: &[u32],
    max: usize,
    len: DraftLen,
) -> Result<(Gen, SpecStats), Refusal> {
    e.reset()?;
    df.reset();
    let t0 = Instant::now();
    let first = prefill_dflash2(e, df, prompt)?.ok_or_else(|| bad("an empty prompt"))?;
    let prefill_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let mut model = DraftModel::default();
    let eos = |t: u32| tok.is_eos(t.cast_signed());
    let (tokens, st) =
        speculate_dflash2((e, df), first, (max, len), &mut model, &eos, &mut |_| true)?;
    let g = Gen {
        prompt_tokens: prompt.len(),
        ended: tokens.last().is_some_and(|&t| eos(t)),
        tokens,
        prefill_s,
        decode_s: t1.elapsed().as_secs_f64(),
        rounds: st.rounds,
    };
    Ok((g, st))
}

/// The draft length `a` asks for.
pub(crate) const fn draft_len(a: &Args) -> DraftLen {
    if a.draft_auto {
        DraftLen::Adaptive { max: 7 }
    } else {
        DraftLen::Fixed(a.draft_len)
    }
}

/// A speculative decode's figures as JSON fields.
pub(crate) fn spec_fields(
    prefix: &str,
    g: &Gen,
    st: &SpecStats,
    same: Option<bool>,
) -> Vec<(String, String)> {
    let r = st.rounds.max(1) as f64;
    let drafted_rounds = (st.rounds - st.plain).max(1) as f64;
    let mut f = vec![
        (format!("{prefix}_tok_s"), num(g.decode_tps())),
        (format!("{prefix}_rounds"), st.rounds.to_string()),
        (format!("{prefix}_plain_steps"), st.plain.to_string()),
        (format!("{prefix}_drafted"), st.drafted.to_string()),
        (format!("{prefix}_accepted"), st.accepted.to_string()),
        (format!("{prefix}_acceptance"), num(st.acceptance())),
        (
            format!("{prefix}_tokens_a_round"),
            num(g.tokens.len() as f64 / r),
        ),
        (
            format!("{prefix}_draft_ms_round"),
            num(st.draft_s * 1e3 / drafted_rounds),
        ),
        (
            format!("{prefix}_verify_ms_round"),
            num(st.verify_s * 1e3 / r),
        ),
        (
            format!("{prefix}_rounds_by_len"),
            format!(
                "[{}]",
                st.by_len
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        ),
    ];
    if let Some(s) = same {
        f.push((format!("{prefix}_tokens_same_as_greedy"), s.to_string()));
    }
    f
}

/// Prompt lookup: the tokens that followed the latest earlier occurrence of
/// the history's last `n` tokens (longest `n` first), up to `k`.
pub(crate) fn lookup_draft(history: &[u32], k: usize) -> Vec<u32> {
    for n in (2..=4).rev() {
        if history.len() <= n {
            continue;
        }
        let tail = &history[history.len() - n..];
        let end = history.len() - n;
        if let Some(at) = (0..end).rev().find(|&i| &history[i..i + n] == tail) {
            let from = at + n;
            return history[from..(from + k).min(history.len())].to_vec();
        }
    }
    Vec::new()
}

fn report(result: Result<(String, bool), Refusal>, out: Option<&str>) -> ExitCode {
    crate::report::emit(result, out)
}

fn run_one(a: &Args) -> Result<(String, bool), Refusal> {
    let mut l = load(a)?;
    let think = think_value(a.think.as_deref());
    let ids = encode(&l.text, &a.prompt, think.as_ref())?;
    let g = greedy(&mut l.engine, &l.text.tokenizer, &ids, a.max_tokens)?;
    let (_, content, thinking) = texts(&l.text, &g.tokens, think.as_ref());
    if !thinking.is_empty() {
        eprintln!("{thinking}\n");
    }
    println!("{content}");
    Ok((
        obj(&[
            ("prompt_tokens", g.prompt_tokens.to_string()),
            ("tokens", g.tokens.len().to_string()),
            ("prefill_tok_s", num(g.prefill_tps())),
            ("decode_tok_s", num(g.decode_tps())),
            ("ended", g.ended.to_string()),
            ("answer", text(&content)),
        ]),
        true,
    ))
}

fn profile(a: &Args) -> Result<(String, bool), Refusal> {
    let mut l = load(a)?;
    let ids = encode(&l.text, &a.prompt, None)?;
    let mut out = Vec::new();
    let sizes = if a.profile_rows.is_empty() {
        vec![1, 8, a.max_rows]
    } else {
        a.profile_rows.clone()
    };
    for rows in sizes {
        l.engine.reset()?;
        let at = a.profile_pos.max(1);
        let mut pre = ids.clone();
        while pre.len() < rows + at {
            pre.extend_from_slice(&ids);
        }
        l.engine.prefill(&pre[..at])?;
        let t0 = Instant::now();
        let s = l
            .engine
            .forward(&pre[at..at + rows], rows <= MAX_LOGIT_ROWS)?;
        let wall = t0.elapsed().as_secs_f64();
        l.engine.rewind(0)?;
        let prof = l
            .engine
            .profile(&pre[at..at + rows], rows <= MAX_LOGIT_ROWS)?;
        let total: f64 = prof.iter().map(|p| p.1).sum();
        let mut routes = l.engine.last_routes(rows)?;
        let pairs = routes.len();
        routes.sort_unstable();
        routes.dedup();
        eprintln!(
            "rows {rows} at {at}: wall {:.2} ms, gpu {:.2} ms, profiled sum {:.2} ms; last visit {} experts for {pairs} routes",
            wall * 1e3,
            s.gpu_seconds * 1e3,
            total * 1e3,
            routes.len()
        );
        for (n, t, c) in &prof {
            eprintln!("  {n:20} {:8.3} ms  x{c}", t * 1e3);
        }
        out.push(obj(&[
            ("rows", rows.to_string()),
            ("pos", at.to_string()),
            ("last_visit_experts", routes.len().to_string()),
            ("last_visit_routes", pairs.to_string()),
            ("wall_ms", num(wall * 1e3)),
            ("gpu_ms", num(s.gpu_seconds * 1e3)),
            (
                "kernels",
                format!(
                    "[{}]",
                    prof.iter()
                        .map(|(n, t, c)| obj(&[
                            ("kernel", text(n)),
                            ("ms", num(t * 1e3)),
                            ("dispatches", c.to_string())
                        ]))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ),
        ]));
    }
    if let Some(d) = l.drafter.as_mut() {
        // A drafter round after the prompt: timed whole, then each kernel.
        l.engine.reset()?;
        d.reset();
        let first =
            prefill_flushed(&mut l.engine, d, &ids)?.ok_or_else(|| bad("an empty prompt"))?;
        let mut whole = Vec::new();
        for n in 1..=7 {
            let before = d.position();
            let t0 = Instant::now();
            let r = d.round(&l.engine, (0, first, n))?;
            let wall = t0.elapsed().as_secs_f64();
            // Back to the prompt's end (a round moves to its block).
            d.reset();
            d.skip(before);
            eprintln!(
                "dspark round n={n}: wall {:.2} ms, gpu {:.2} ms",
                wall * 1e3,
                r.gpu_seconds * 1e3
            );
            whole.push(obj(&[
                ("draft_len", n.to_string()),
                ("wall_ms", num(wall * 1e3)),
                ("gpu_ms", num(r.gpu_seconds * 1e3)),
            ]));
        }
        let prof = d.profile_round(&l.engine, (0, first, 7))?;
        let total: f64 = prof.iter().map(|p| p.1).sum();
        eprintln!("dspark round n=7 profiled sum {:.2} ms", total * 1e3);
        for (n, t, c) in &prof {
            eprintln!("  {n:20} {:8.3} ms  x{c}", t * 1e3);
        }
        out.push(obj(&[
            ("dspark_rounds", format!("[{}]", whole.join(", "))),
            (
                "dspark_kernels",
                format!(
                    "[{}]",
                    prof.iter()
                        .map(|(n, t, c)| obj(&[
                            ("kernel", text(n)),
                            ("ms", num(t * 1e3)),
                            ("dispatches", c.to_string())
                        ]))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ),
        ]));
    }
    if let Some(df) = l.dflash2.as_mut() {
        l.engine.reset()?;
        df.reset();
        let first =
            prefill_dflash2(&mut l.engine, df, &ids)?.ok_or_else(|| bad("an empty prompt"))?;
        let anchor = l.engine.pos();
        let t0 = Instant::now();
        let (_, gpu_s) = df.draft_block(&l.engine, first, anchor)?;
        let wall = t0.elapsed().as_secs_f64();
        eprintln!(
            "dflash2 draft block (7 slots): wall {:.2} ms, gpu {:.2} ms",
            wall * 1e3,
            gpu_s * 1e3
        );
        let prof = df.profile_round(&l.engine, first, anchor)?;
        let total: f64 = prof.iter().map(|p| p.1).sum();
        eprintln!("dflash2 round profiled sum {:.2} ms", total * 1e3);
        for (n, t, c) in &prof {
            eprintln!("  {n:20} {:8.3} ms  x{c}", t * 1e3);
        }
        out.push(obj(&[
            ("dflash2_wall_ms", num(wall * 1e3)),
            ("dflash2_gpu_ms", num(gpu_s * 1e3)),
            (
                "dflash2_kernels",
                format!(
                    "[{}]",
                    prof.iter()
                        .map(|(n, t, c)| obj(&[
                            ("kernel", text(n)),
                            ("ms", num(t * 1e3)),
                            ("dispatches", c.to_string())
                        ]))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ),
        ]));
    }
    Ok((format!("[{}]", out.join(", ")), true))
}

fn gen_json(name: &str, g: &Gen, content: &str, extra: &[(&str, String)]) -> String {
    let mut f = vec![
        ("name", text(name)),
        ("prompt_tokens", g.prompt_tokens.to_string()),
        ("tokens", g.tokens.len().to_string()),
        ("prefill_s", num(g.prefill_s)),
        ("prefill_tok_s", num(g.prefill_tps())),
        ("decode_tok_s", num(g.decode_tps())),
        ("ended", g.ended.to_string()),
        ("answer", text(content)),
    ];
    f.extend(extra.iter().cloned());
    obj(&f)
}

fn bench(a: &Args) -> Result<(String, bool), Refusal> {
    let swap0 = swap_used();
    let mut l = load(a)?;
    let think = think_value(a.think.as_deref());
    let tok = &l.text.tokenizer;
    let mut pass = true;
    let mut fields: Vec<(&str, String)> = vec![
        ("device", text(&l.engine.device().name()?)),
        ("ctx_size", a.ctx.to_string()),
        ("max_rows", a.max_rows.to_string()),
        ("load_s", num(l.load_s)),
        ("weight_bytes", l.engine.weight_bytes().to_string()),
        ("kv_bytes", l.engine.kv_bytes().to_string()),
        (
            "draft",
            a.dflash2_dir
                .as_ref()
                .or(a.draft_gguf.as_ref())
                .map_or_else(|| text("lookup"), |p| text(&p.display().to_string())),
        ),
        (
            "draft_len",
            if a.draft_auto {
                text("auto")
            } else {
                a.draft_len.to_string()
            },
        ),
    ];
    // Plain decode, then the same answer by verified blocks (prompt lookup
    // and the plain answer itself as the guesses): token for token.
    let mut prompts = Vec::new();
    let want = |s: &str| a.suites.iter().any(|x| x == s);
    for (name, p, max) in [
        ("facts", PROMPT_FACTS, 256),
        ("rust_is_prime", PROMPT_RUST, 384),
        ("math", PROMPT_MATH, 384),
        ("rust_lru", PROMPT_LRU, 512),
    ] {
        if !want("prompts") {
            break;
        }
        let ids = encode(&l.text, p, think.as_ref())?;
        let g = greedy(&mut l.engine, tok, &ids, max)?;
        let (_, content, _) = texts(&l.text, &g.tokens, think.as_ref());
        eprintln!(
            "{name}: {} tokens, prefill {:.0} tok/s, decode {:.1} tok/s",
            g.tokens.len(),
            g.prefill_tps(),
            g.decode_tps()
        );
        let (lk, acc_l) = verified(
            &mut l.engine,
            tok,
            &ids,
            max,
            a.draft_len,
            &mut lookup_draft,
        )?;
        let plain = g.tokens.clone();
        let mut oracle = |h: &[u32], k: usize| -> Vec<u32> {
            let at = h.len() - ids.len();
            plain
                .get(at..(at + k).min(plain.len()))
                .unwrap_or_default()
                .to_vec()
        };
        let (or, acc_o) = verified(&mut l.engine, tok, &ids, max, a.draft_len, &mut oracle)?;
        let same_l = lk.tokens == g.tokens;
        let same_o = or.tokens == g.tokens;
        pass &= same_l && same_o;
        eprintln!(
            "  verified: lookup {:.1} tok/s ({} of {} guesses kept, same {same_l}), oracle {:.1} tok/s (same {same_o})",
            lk.decode_tps(),
            acc_l,
            lk.rounds * a.draft_len,
            or.decode_tps()
        );
        let mut extra: Vec<(String, String)> = vec![
            ("lookup_tok_s".to_owned(), num(lk.decode_tps())),
            ("lookup_accepted".to_owned(), acc_l.to_string()),
            ("lookup_rounds".to_owned(), lk.rounds.to_string()),
            (
                "lookup_tokens_same_as_greedy".to_owned(),
                same_l.to_string(),
            ),
            ("oracle_tok_s".to_owned(), num(or.decode_tps())),
            ("oracle_accepted".to_owned(), acc_o.to_string()),
            (
                "oracle_tokens_same_as_greedy".to_owned(),
                same_o.to_string(),
            ),
        ];
        if let Some(d) = l.drafter.as_mut() {
            // The dspark drafter's rounds: the run's own length, then each
            // fixed length of the sweep (when asked).
            let (dg, st) = drafted(&mut l.engine, d, tok, &ids, max, draft_len(a))?;
            let same = dg.tokens == g.tokens;
            pass &= same;
            eprintln!(
                "  dspark: {:.1} tok/s, {} of {} drafted kept ({:.1}%), {:.2} tokens a round, draft {:.2} ms, verify {:.2} ms a round, same {same}",
                dg.decode_tps(),
                st.accepted,
                st.drafted,
                100.0 * st.acceptance(),
                dg.tokens.len() as f64 / st.rounds.max(1) as f64,
                st.draft_s * 1e3 / (st.rounds - st.plain).max(1) as f64,
                st.verify_s * 1e3 / st.rounds.max(1) as f64
            );
            extra.extend(spec_fields("dspark", &dg, &st, Some(same)));
            if want("sweep") {
                let mut sweep = Vec::new();
                for n in 1..=7 {
                    let (sg, sst) = drafted(&mut l.engine, d, tok, &ids, max, DraftLen::Fixed(n))?;
                    let same = sg.tokens == g.tokens;
                    pass &= same;
                    eprintln!(
                        "  sweep n={n}: {:.1} tok/s, acceptance {:.1}%, verify {:.2} ms, draft {:.2} ms, same {same}",
                        sg.decode_tps(),
                        100.0 * sst.acceptance(),
                        sst.verify_s * 1e3 / sst.rounds.max(1) as f64,
                        sst.draft_s * 1e3 / (sst.rounds - sst.plain).max(1) as f64
                    );
                    let mut f = vec![("draft_len".to_owned(), n.to_string())];
                    f.extend(spec_fields("fixed", &sg, &sst, Some(same)));
                    let refs: Vec<(&str, String)> =
                        f.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
                    sweep.push(obj(&refs));
                }
                extra.push(("sweep".to_owned(), format!("[{}]", sweep.join(", "))));
            }
        }
        if let Some(df) = l.dflash2.as_mut() {
            let (dg, st) = drafted_dflash2(&mut l.engine, df, tok, &ids, max, draft_len(a))?;
            let same = dg.tokens == g.tokens;
            pass &= same;
            eprintln!(
                "  dflash2: {:.1} tok/s, {} of {} drafted kept ({:.1}%), {:.2} tokens a round, draft {:.2} ms, verify {:.2} ms a round, same {same}",
                dg.decode_tps(),
                st.accepted,
                st.drafted,
                100.0 * st.acceptance(),
                dg.tokens.len() as f64 / st.rounds.max(1) as f64,
                st.draft_s * 1e3 / (st.rounds - st.plain).max(1) as f64,
                st.verify_s * 1e3 / st.rounds.max(1) as f64
            );
            extra.extend(spec_fields("dflash2", &dg, &st, Some(same)));
            if want("sweep") {
                let mut sweep = Vec::new();
                for n in 1..=7 {
                    let (sg, sst) =
                        drafted_dflash2(&mut l.engine, df, tok, &ids, max, DraftLen::Fixed(n))?;
                    let same = sg.tokens == g.tokens;
                    pass &= same;
                    eprintln!(
                        "  dflash2 sweep n={n}: {:.1} tok/s, acceptance {:.1}%, verify {:.2} ms, draft {:.2} ms, same {same}",
                        sg.decode_tps(),
                        100.0 * sst.acceptance(),
                        sst.verify_s * 1e3 / sst.rounds.max(1) as f64,
                        sst.draft_s * 1e3 / (sst.rounds - sst.plain).max(1) as f64
                    );
                    let mut f = vec![("draft_len".to_owned(), n.to_string())];
                    f.extend(spec_fields("fixed", &sg, &sst, Some(same)));
                    let refs: Vec<(&str, String)> =
                        f.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
                    sweep.push(obj(&refs));
                }
                extra.push((
                    "dflash2_sweep".to_owned(),
                    format!("[{}]", sweep.join(", ")),
                ));
            }
        }
        let refs: Vec<(&str, String)> =
            extra.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        prompts.push(gen_json(name, &g, &content, &refs));
    }
    fields.push(("prompts", format!("[{}]", prompts.join(", "))));
    // Prefill speed.
    let mut pre = Vec::new();
    for &n in &a.prefill {
        if !want("prefill") || n + 8 > a.ctx {
            continue;
        }
        let ids = filler_ids(&l.text, n)?;
        l.engine.reset()?;
        let t0 = Instant::now();
        l.engine.prefill(&ids)?;
        let s = t0.elapsed().as_secs_f64();
        eprintln!("prefill {n}: {s:.2} s, {:.0} tok/s", n as f64 / s);
        pre.push(obj(&[
            ("tokens", n.to_string()),
            ("seconds", num(s)),
            ("tok_s", num(n as f64 / s)),
        ]));
    }
    fields.push(("prefill", format!("[{}]", pre.join(", "))));
    // Needles.
    let mut needles = Vec::new();
    for &n in &a.needles {
        // The prompt is n - NEEDLE_TOKENS tokens, the answer at most
        // NEEDLE_TOKENS more: n positions in all.
        if !want("needles") || n > a.ctx || n <= NEEDLE_TOKENS {
            continue;
        }
        let ids = needle_prompt(&l.text, n - NEEDLE_TOKENS, think.as_ref())?;
        let swap_before = swap_used();
        // By DFlash2 or dspark when loaded, else by prompt lookup.
        let (g, acc, spec) = if let Some(df) = l.dflash2.as_mut() {
            let (g, st) =
                drafted_dflash2(&mut l.engine, df, tok, &ids, NEEDLE_TOKENS, draft_len(a))?;
            let acc = st.accepted;
            let f = spec_fields("dflash2", &g, &st, None);
            (g, acc, f)
        } else if let Some(d) = l.drafter.as_mut() {
            let (g, st) = drafted(&mut l.engine, d, tok, &ids, NEEDLE_TOKENS, draft_len(a))?;
            let acc = st.accepted;
            let f = spec_fields("dspark", &g, &st, None);
            (g, acc, f)
        } else {
            let (g, acc) = verified(
                &mut l.engine,
                tok,
                &ids,
                NEEDLE_TOKENS,
                a.draft_len,
                &mut lookup_draft,
            )?;
            (g, acc, Vec::new())
        };
        let swap_after = swap_used();
        let (_, content, _) = texts(&l.text, &g.tokens, think.as_ref());
        let found = content.contains(NEEDLE_CODE);
        pass &= found;
        eprintln!(
            "needle {n}: prompt {} tokens in {:.1} s ({:.0} tok/s), decode {:.1} tok/s, found {found}, rss {:.2} GiB",
            g.prompt_tokens,
            g.prefill_s,
            g.prefill_tps(),
            g.decode_tps(),
            rss_bytes() as f64 / f64::from(1_u32 << 30)
        );
        let mut extra: Vec<(&str, String)> = vec![
            ("found", found.to_string()),
            ("accepted", acc.to_string()),
            ("rss_bytes", rss_bytes().to_string()),
            (
                "swap_delta_bytes",
                (i128::from(swap_after) - i128::from(swap_before)).to_string(),
            ),
        ];
        extra.extend(spec.iter().map(|(k, v)| (k.as_str(), v.clone())));
        needles.push(gen_json(&format!("needle_{n}"), &g, &content, &extra));
    }
    fields.push(("needles", format!("[{}]", needles.join(", "))));
    fields.push(("rss_bytes", rss_bytes().to_string()));
    fields.push((
        "swap_delta_bytes",
        (i128::from(swap_used()) - i128::from(swap0)).to_string(),
    ));
    fields.push(("pass", pass.to_string()));
    Ok((obj(&fields), pass))
}

pub(crate) fn main(args: &[String]) -> ExitCode {
    let Some((mode, rest)) = args.split_first() else {
        eprintln!("usage: slipstone run|bench|serve|check --model <dir> ...");
        return ExitCode::from(2);
    };
    match mode.as_str() {
        "run" | "bench" | "profile" => match parse(rest) {
            Ok(a) => match mode.as_str() {
                // The answer is already on stdout; the JSON only to --out.
                "run" => match run_one(&a) {
                    Ok((json, _)) => match &a.out {
                        Some(path) => match std::fs::write(path, format!("{json}\n")) {
                            Ok(()) => ExitCode::SUCCESS,
                            Err(e) => {
                                eprintln!("slipstone: --out {path}: {e}");
                                ExitCode::from(2)
                            }
                        },
                        None => ExitCode::SUCCESS,
                    },
                    Err(e) => {
                        eprintln!("slipstone: refused: {e}");
                        ExitCode::from(2)
                    }
                },
                "profile" => report(profile(&a), a.out.as_deref()),
                _ => report(bench(&a), a.out.as_deref()),
            },
            Err(e) => {
                eprintln!("{e}");
                ExitCode::from(2)
            }
        },
        "serve" => serve::serve_main(rest),
        "serve-check" => serve::check_main(rest),
        "vision" => vision_bench::vision_main(rest),
        "bonsai-run" => bonsai::run_main(rest),
        "bonsai-bench" => bonsai::bench_main(rest),
        "bonsai-serve" => bonsai::serve_main(rest),
        other => {
            eprintln!("unknown mode {other}");
            ExitCode::from(2)
        }
    }
}
