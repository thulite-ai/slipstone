//! The CUDA runner for Inkling 2 Mini: a checkpoint from `slipstone repack`
//! on an NVIDIA GPU, every launch direct PTX through the hardened
//! driver open.
//!
//! The prompt is rendered and tokenized exactly as Ollama does
//! (`slipstone-text`'s Inkling 2 renderer, tokenizer and output
//! parser), then each prompt token and each generated token is one replay
//! of ONE persistent whole-model CUDA graph (all 48 layer visits, the final
//! mix, norm, `q8_0` head, soft cap and argmax), captured once and fed an
//! 8-byte cursor and one 4,608-byte embedding row a step; the embedding
//! stays in host memory, global visits keep q4 caches and sliding-window
//! visits `q8_0` rings. Greedy decoding, to the end-of-sampling token or
//! `--max-tokens`.
//!
//! `slipstone run --model <dir> [--ctx-size N] [--max-tokens N]
//! [--prompt "..."] [--think none|low|medium|high|...] [--splits N]
//! [--global-splits N] [--engine turbo|p5] [--prefill N] [--profile N]
//! [--benchmark-suite] [--draft-gguf <gguf> [--draft-len 1..7] [--acceptance]
//! [--speculative-suite | --speculative-quick | --speculative-needles]
//! [--draft-shortlist 0..1024]
//! [--phase7-baseline | --phase8-baseline]] [--prefill-profile]
//! [--phase6-prefill] [--phase7-attention] [--out <json>]`.
//!
//! `--engine turbo` (the default) runs Phase 6's fused step (about a dozen
//! launches a layer visit), `--engine p5` Phase 5's. With turbo a prompt is
//! prefilled `--prefill` tokens a batched step (default 256; 0: one decode
//! step a token). `--profile N` times N eager steps by CUDA events, stage
//! by stage. `--prefill-profile` prefills 4,096, 32,768 and 65,536 filler
//! tokens (those within the context), each with its last step eager between
//! CUDA events, stage by stage. The batched prefill runs its `q8`
//! projections and experts on the tensor cores (Phase 10);
//! `--phase6-prefill` runs Phase 6's f32 GEMMs instead (the step before).
//! The speculative verification's attention reads each KV head's cache
//! once for its query heads (Phase 10); `--phase7-attention` runs Phase 7's
//! (a block a query head) instead.
//! `--max-tokens` defaults to 1,536 with `--benchmark-suite` and 512
//! otherwise. `slipstone bench --model <dir>` is `run` with
//! `--benchmark-suite` unless another suite flag is given.
//!
//! The numbered stages ("Phase 5", "Phase 10") name the engine generation a
//! kernel set came from (`p5.rs`, `ptx10.rs`); the flags that pick an older
//! stage exist for before-and-after measurements.
//!
//! `--benchmark-suite` runs three prompts (a fact-and-arithmetic answer, a
//! Rust function, and one decoded twice: eagerly, then by graph replays,
//! every token and logit compared), measures prompt and decode speed and
//! the weight bandwidth they imply, profiles the decode step, compares the
//! batched prefill of a 4,096-token prompt with its decode steps, times
//! the prefill of 4,096, 32,768 and 65,536 tokens, asks for a needle
//! (`COBALT-4829-ZEPHYR`) in the middle of 32,768 and 65,536 tokens, sizes
//! the device memory at 131,072 and 262,144 positions and the largest
//! global capacity that fits (at least 400,000 to pass), re-runs
//! itself under `LD_LIBRARY_PATH`, `LD_PRELOAD` and `LD_AUDIT` (each must be
//! refused), and checks that every device allocation is freed.
//!
//! `--draft-gguf` loads the `dspark` drafter beside the turbo engine.
//! `--acceptance` shadows greedy decoding with it (what speculation would
//! accept); `--speculative-suite` decodes speculatively (a drafted block a
//! round, verified in one batched step bit for bit the decode steps, the
//! draft length adaptive up to `--draft-len`, default 7): the facts and Rust
//! prompts (their answers and every token against greedy), a long Rust
//! answer and an arithmetic one against llama.cpp's speculative 191 and 173
//! tok/s, the verification's stage profile and graph time a batch size, a
//! fixed-length sweep (3, 5, 7), the needle at 32,768 and 65,536 tokens, the
//! device memory with the drafter and the largest context that fits with
//! it, the loader refusals and the teardown. `--speculative-needles` runs
//! only the warm-up, the verification timings and the needles.
//! `--speculative-quick` runs only
//! the profile and the four prompts. The drafter runs Phase 8's head over
//! its drafted rows and a shortlist of `--draft-shortlist` candidates a
//! step (default 64; 0 the whole vocabulary), the verification Phase 8's
//! experts and commit and Phase 9's projections and layer inputs;
//! `--phase7-baseline` runs
//! Phase 7's drafter and verification instead, `--phase8-baseline` the
//! verification without Phase 9's (the same tokens), for the
//! before-and-after figures.
//!
//! `slipstone serve --model <dir> [--draft-gguf <gguf>] [--draft-len N]
//! [--bind 127.0.0.1:8080] [--allow-remote] [--api-key <key>] [--alias
//! <alias>] [--ctx-size 262144] [--max-output-tokens 16384] [--prefill 256]
//! [--mmproj <gguf>] [--structured fast|reference|ab] [--stdin-shutdown]`
//! serves the model over the OpenAI-style API (`inkling2::serve`), with
//! the warm prefix kept in host checkpoints and, with `--mmproj`, the
//! vision tower taking `input_image` parts; `slipstone check --model <dir>
//! [--bind <addr>] [--needle-tokens N] [--check-vision] [--out <json>]` is
//! its live check (`run/serve.rs`).
//!
//! Exit 0 done (with a suite, a served teardown or a check: passed), 1 a
//! suite, teardown or check failed, 2 refused.
#![forbid(unsafe_code)]
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::indexing_slicing,
    clippy::float_cmp,
    reason = "a command-line runner over one model's fixed shapes: it prints its progress and report"
)]

use std::process::ExitCode;

#[cfg(target_os = "linux")]
mod run {
    use std::fmt::Write as _;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::rc::Rc;
    use std::time::Instant;

    use slipstone_engine::Refusal;
    use slipstone_engine::ffi::cuda::{Context, Cuda, GraphExec, Stream};
    use slipstone_engine::inkling2::GgufFile;
    use slipstone_engine::inkling2::engine::dspark::{DraftOptions, DsparkDrafter, TreeSettings};
    use slipstone_engine::inkling2::engine::speculate::{Acceptance, DraftLen, shadow, speculate};
    use slipstone_engine::inkling2::engine::{
        EngineKernels, EngineOptions, Inkling2ArchConfig, Inkling2CudaEngine,
        Inkling2DeviceWeights, KvPrecision, Stage, Verifier,
    };
    use slipstone_engine::loader::{driver_path, hex};
    use slipstone_text::api::{Message, ThinkSetting, ThinkValue};
    use slipstone_text::parsers::Inkling2Parser;
    use slipstone_text::renderers::render_with_renderer;
    use slipstone_text::tokenizer::{
        Tokenizer, TokenizerConfig, flush_valid_utf8_prefix, load_from_bytes_with_config,
    };

    pub(crate) mod bonsai;
    pub(crate) mod serve;

    /// A JSON object's fields, in order.
    type Fields = Vec<(&'static str, String)>;

    /// The benchmark suite's prompts.
    const PROMPT_FACTS: &str =
        "What is the capital of France, and what is 17 * 23? Answer briefly.";
    const PROMPT_RUST: &str =
        "Write a concise Rust function is_prime(n: u64) -> bool without external crates.";
    const PROMPT_PARITY: &str = "Explain in two sentences why the sky is blue.";
    const PROMPT_MATH: &str = "A train leaves at 3:40 PM and travels 245 km at 70 km/h. When does it arrive? Show the steps.";
    const PROMPT_LRU: &str = "Implement an LRU cache in Rust without external crates: a struct LruCache<K, V> with new(capacity), get(&mut self, key) -> Option<&V> and put(&mut self, key, value), using a HashMap and a doubly linked list over a Vec of nodes. Include a short test.";
    /// Tokens the LRU prompt generates (a long coding answer).
    const LRU_TOKENS: usize = 512;
    /// llama.cpp's speculative decode on the same card and model with the
    /// same drafter: coding and math tok/s.
    const LLAMA_SPEC_CODING: f64 = 191.0;
    const LLAMA_SPEC_MATH: f64 = 173.0;
    /// The draft-length sweep's fixed lengths.
    const SWEEP: [usize; 3] = [3, 5, 7];
    /// Tokens the parity prompt decodes, eagerly and by graph.
    const PARITY_TOKENS: usize = 48;
    /// The device-memory probes' global capacities.
    const PROBES: [usize; 2] = [131_072, 262_144];
    /// Device memory left free when sizing the largest capacity (the
    /// driver's own working set and the desktop's).
    const HEADROOM: usize = 384 << 20;
    /// The largest capacity is a multiple of this.
    // a round step for the reported capacity, not a page
    const CAPACITY_STEP: usize = 4_096;
    /// The prefill benchmark's prompt lengths (tokens).
    // benchmark prompt lengths, 4 Ki, 32 Ki and 64 Ki tokens
    const PREFILL_LENGTHS: [usize; 3] = [4_096, 32_768, 65_536];
    /// The needle benchmark's prompt lengths (tokens).
    const NEEDLE_LENGTHS: [usize; 2] = [32_768, 65_536];
    /// The `--prefill-check` prompt lengths: short, around the
    /// 1024-position window ring's wrap and past it.
    const PREFILL_CHECK_LENGTHS: [usize; 9] =
        // prompt lengths a check runs (1024 is the model's window)
        [64, 256, 512, 1_024, 1_279, 1_281, 1_536, 2_048, 4_096];
    /// The needle: a code the model can only know from the prompt.
    const NEEDLE_CODE: &str = "COBALT-4829-ZEPHYR";
    /// Tokens a needle answer may take (its thinking, then the answer).
    const NEEDLE_TOKENS: usize = 384;
    /// The largest global capacity the suite asks for.
    const TARGET_CAPACITY: usize = 400_000;
    /// llama.cpp on the same RTX 5070 Ti and model: decode
    /// tok/s (low, high), prefill tok/s and its context.
    const LLAMA_DECODE: (f64, f64) = (90.0, 98.0);
    const LLAMA_PREFILL: f64 = 564.0;
    const LLAMA_CONTEXT: usize = 262_144;

    /// `n` filler sentences, the same for a given `n` (a deterministic mix
    /// of subjects, verbs, objects and places).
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

    /// Exactly `n` prompt tokens of filler text (no chat template).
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

    /// The needle prompt of at most `n` tokens: filler with the code's
    /// sentence at the middle, then the question; (its token ids, the
    /// sentences, the needle's sentence index).
    fn needle_prompt(
        t: &Text,
        n: usize,
        think: Option<&ThinkValue>,
    ) -> Result<(Vec<u32>, usize, usize), Refusal> {
        let question =
            "What is the secret code mentioned in the text above? Answer with the code only.";
        let build = |sentences: usize| -> Result<(Vec<u32>, usize), Refusal> {
            let mut body = filler(sentences);
            let at = sentences / 2;
            body.insert(
                at,
                format!("Remember this carefully: the secret code is {NEEDLE_CODE}."),
            );
            let prompt = format!("{}\n\n{question}", body.join(" "));
            Ok((encode(t, &prompt, think)?.1, at))
        };
        // Sentences from a measured tokens-a-sentence rate, then shrunk
        // until the prompt fits (within about 1% of n).
        let probe = build(256)?.0.len();
        let rate = (probe as f64 / 256.0).max(1.0);
        let mut sentences = ((n as f64 * 0.995) / rate) as usize;
        loop {
            let (ids, at) = build(sentences)?;
            if ids.len() <= n {
                return Ok((ids, sentences, at));
            }
            let over = ids.len() - n;
            sentences = sentences.saturating_sub((over as f64 / rate) as usize + 1);
            if sentences == 0 {
                return Err(bad("no needle prompt fits"));
            }
        }
    }

    fn bad(detail: impl Into<String>) -> Refusal {
        Refusal::Loader {
            check: "run",
            detail: detail.into(),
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
                '\t' => out.push_str("\\t"),
                c if u32::from(c) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", u32::from(c));
                }
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    pub(crate) fn object(fields: &[(&str, String)]) -> String {
        let body: Vec<String> = fields
            .iter()
            .map(|(k, v)| format!("{}: {v}", text(k)))
            .collect();
        format!("{{{}}}", body.join(", "))
    }

    fn array(items: &[String]) -> String {
        format!("[{}]", items.join(", "))
    }

    fn mib(b: usize) -> f64 {
        b as f64 / f64::from(1_u32 << 20)
    }

    /// What the command line asked for.
    #[derive(Clone)]
    #[allow(clippy::struct_excessive_bools, reason = "the command line's switches")]
    pub(crate) struct Args {
        pub(crate) checkpoint: PathBuf,
        pub(crate) ctx_size: usize,
        pub(crate) max_tokens: usize,
        pub(crate) prompt: Option<String>,
        pub(crate) think: Option<String>,
        pub(crate) splits: u32,
        pub(crate) global_splits: u32,
        pub(crate) suite: bool,
        pub(crate) out: Option<String>,
        pub(crate) profile: usize,
        /// Phase 6's turbo step (fused kernels), else Phase 5's.
        pub(crate) turbo: bool,
        /// Tokens a batched prefill step takes (turbo only; 0: decode steps).
        pub(crate) prefill: usize,
        /// Compare the batched prefill with decode steps over prompt lengths.
        pub(crate) prefill_check: bool,
        /// The global visits' cache precision (q4 by default).
        pub(crate) global_kv: KvPrecision,
        /// Write the last prompt token's logits (f32, little-endian) here.
        pub(crate) dump_logits: Option<String>,
        /// The `dspark` drafter's GGUF.
        pub(crate) draft_gguf: Option<PathBuf>,
        /// Tokens the drafter proposes a round (1 to 7).
        pub(crate) draft_len: usize,
        /// Measure the drafter's acceptance beside greedy decoding.
        pub(crate) acceptance: bool,
        /// Run the speculative suite (parity, speed, sweep, needles, memory).
        pub(crate) spec_suite: bool,
        /// Only the suite's verification profile and its four prompts.
        pub(crate) spec_quick: bool,
        /// Run only the speculative suite's needles (after its warm-up and
        /// verification timings).
        pub(crate) spec_needles: bool,
        /// The drafter selector's shortlist (0: the whole vocabulary).
        pub(crate) draft_shortlist: usize,
        /// Run Phase 7's drafter and verification experts (the baseline).
        pub(crate) phase7: bool,
        /// Run Phase 8's drafter and verification, without Phase 9's (the
        /// step before).
        pub(crate) phase8: bool,
        /// Time the batched prefill stage by stage at three lengths.
        pub(crate) prefill_profile: bool,
        /// Run Phase 6's prefill GEMMs, without Phase 10's (the step before).
        pub(crate) phase6_prefill: bool,
        /// Run Phase 7's verification attention, without Phase 10's.
        pub(crate) phase7_attention: bool,
        /// Copy the rounds' words by Phase 7's synchronous uploads and reads
        /// (no pinned staging, no drafter lane): Step H's rounds.
        pub(crate) sync_staging: bool,
        /// Stage the words but run the drafter's rounds on the engine's
        /// stream (no overlap with the commit).
        pub(crate) no_lane: bool,
        /// Draft trees (`--tree`): off by default, measured no faster
        /// over every row.
        pub(crate) tree_draft: bool,
        /// Draft linear chains (no trees, the default): wins over `--tree`.
        pub(crate) linear_draft: bool,
        /// The trees' settings (`--tree-ratio`, `--tree-depth`).
        pub(crate) tree: TreeSettings,
    }

    /// The tokenizer and the checkpoint's shape.
    struct Text {
        tokenizer: Tokenizer,
        config: String,
    }

    fn read(dir: &Path, name: &str) -> Result<Vec<u8>, Refusal> {
        std::fs::read(dir.join(name)).map_err(|e| bad(format!("{name}: {e}")))
    }

    fn load_text(dir: &Path) -> Result<Text, Refusal> {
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
    fn encode(
        t: &Text,
        prompt: &str,
        think: Option<&ThinkValue>,
    ) -> Result<(String, Vec<u32>), Refusal> {
        let msg = Message {
            role: "user".to_owned(),
            content: prompt.to_owned(),
            ..Message::default()
        };
        let rendered = render_with_renderer("inkling2", &[msg], &[], think, false)
            .map_err(|e| bad(format!("render: {}", e.0)))?;
        let ids = t.tokenizer.encode(&rendered, t.tokenizer.add_bos());
        let ids = ids
            .iter()
            .map(|&i| u32::try_from(i).map_err(|_| bad(format!("token {i}"))))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((rendered, ids))
    }

    /// How one prompt's steps run.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        Graph,
        Eager,
    }

    /// One prompt's generation.
    struct Generation {
        prompt_tokens: usize,
        tokens: Vec<u32>,
        logits: Vec<Vec<f32>>,
        raw: String,
        content: String,
        thinking: String,
        prefill_s: f64,
        decode_s: f64,
        stopped_on_eos: bool,
    }

    impl Generation {
        fn decode_tok_s(&self) -> f64 {
            let n = self.tokens.len().saturating_sub(1);
            if n == 0 || self.decode_s == 0.0 {
                0.0
            } else {
                n as f64 / self.decode_s
            }
        }

        fn prefill_tok_s(&self) -> f64 {
            if self.prefill_s == 0.0 {
                0.0
            } else {
                self.prompt_tokens as f64 / self.prefill_s
            }
        }
    }

    struct Runner<'a> {
        stream: &'a Stream,
        engine: Inkling2CudaEngine,
        graph: GraphExec,
        /// The batched prefill's graph, when the engine has one.
        pgraph: Option<GraphExec>,
        /// Prefill a prompt in batched steps (else one decode step a token).
        batched: bool,
        text: &'a Text,
    }

    impl Runner<'_> {
        fn step(
            &mut self,
            mode: Mode,
            token: u32,
            logits: bool,
        ) -> Result<(u32, Vec<f32>), Refusal> {
            let out = match mode {
                Mode::Graph => {
                    self.engine
                        .step_persistent(self.stream, &self.graph, token, logits)?
                }
                Mode::Eager => self.engine.step_eager(self.stream, token, logits)?,
            };
            Ok((out.token, out.logits))
        }

        /// Prefill `ids`, then decode greedily up to `max` tokens (each
        /// step's input the previous step's token), keeping every logit row
        /// when `keep_logits` is set.
        fn generate(
            &mut self,
            ids: &[u32],
            max: usize,
            mode: Mode,
            keep_logits: bool,
            think: Option<&ThinkValue>,
            stop_on_eos: bool,
        ) -> Result<Generation, Refusal> {
            self.engine.reset(self.stream)?;
            let (last, head) = ids.split_last().ok_or_else(|| bad("an empty prompt"))?;
            let t0 = Instant::now();
            let (mut next, row) = if self.batched && self.engine.prefill_tokens() > 0 {
                let g = match mode {
                    Mode::Graph => self.pgraph.as_ref(),
                    Mode::Eager => None,
                };
                let out = self.engine.prefill(self.stream, g, ids, keep_logits)?;
                (out.token, out.logits)
            } else {
                for &id in head {
                    self.step(mode, id, false)?;
                }
                self.step(mode, *last, keep_logits)?
            };
            let prefill_s = t0.elapsed().as_secs_f64();
            let mut logits = Vec::new();
            if keep_logits {
                logits.push(row);
            }
            let mut tokens = Vec::new();
            let mut stopped_on_eos = false;
            let t1 = Instant::now();
            while tokens.len() < max {
                tokens.push(next);
                if stop_on_eos && self.text.tokenizer.is_eos(next as i32) {
                    stopped_on_eos = true;
                    break;
                }
                if tokens.len() == max {
                    break;
                }
                let (t, row) = self.step(mode, next, keep_logits)?;
                if keep_logits {
                    logits.push(row);
                }
                next = t;
            }
            let decode_s = t1.elapsed().as_secs_f64();
            let (raw, content, thinking) = texts(self.text, &tokens, think);
            Ok(Generation {
                prompt_tokens: ids.len(),
                tokens,
                logits,
                raw,
                content,
                thinking,
                prefill_s,
                decode_s,
                stopped_on_eos,
            })
        }
    }

    /// Generated tokens' text: (raw, content, thinking), parsed as Ollama
    /// does.
    fn texts(t: &Text, tokens: &[u32], think: Option<&ThinkValue>) -> (String, String, String) {
        let mut parser = Inkling2Parser::default();
        parser.init(&[], think);
        let mut buf = Vec::new();
        let (mut raw, mut content, mut thinking) = (String::new(), String::new(), String::new());
        for &tok in tokens {
            let piece = t.tokenizer.decode_bytes(&[tok as i32]);
            let is_special = !piece.is_empty() && t.tokenizer.is_special_id(tok as i32);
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

    /// The decode step's stage profile: the facts prompt prefilled, then
    /// `steps` eager steps each timed by CUDA events at every stage change
    /// (the mean of each stage's milliseconds over the steps).
    fn profile(r: &mut Runner<'_>, ctx: &Context, steps: usize) -> Result<String, Refusal> {
        let (_, ids) = encode(r.text, PROMPT_FACTS, None)?;
        r.engine.reset(r.stream)?;
        let mut next = 0;
        for &id in &ids {
            next = r.step(Mode::Graph, id, false)?.0;
        }
        let mut sum: Vec<(Stage, f64)> = Stage::ALL.iter().map(|s| (*s, 0.0)).collect();
        for _ in 0..steps {
            let (out, times) = r.engine.step_profiled(ctx, r.stream, next)?;
            for ((_, acc), (_, ms)) in sum.iter_mut().zip(&times) {
                *acc += ms;
            }
            next = out.token;
        }
        let n = steps.max(1) as f64;
        let total: f64 = sum.iter().map(|(_, ms)| ms / n).sum();
        let mut rows = Vec::new();
        for (stage, ms) in &sum {
            let ms = ms / n;
            eprintln!(
                "  {:24} {ms:8.3} ms  {:5.1}%",
                stage.name(),
                100.0 * ms / total
            );
            rows.push(object(&[("stage", text(stage.name())), ("ms", num(ms))]));
        }
        eprintln!(
            "  {:24} {total:8.3} ms (profiled eager step, {steps} steps)",
            "total"
        );
        Ok(object(&[
            ("steps", steps.to_string()),
            ("total_ms", num(total)),
            ("stages", array(&rows)),
        ]))
    }

    /// The batched prefill of filler prompts at each of [`PREFILL_LENGTHS`]
    /// within the context, its last step eager between CUDA events at each
    /// stage: the seconds, tok/s and the step's stage milliseconds.
    fn prefill_profile(r: &mut Runner<'_>, ctx: &Context, a: &Args) -> Result<String, Refusal> {
        let mut rows = Vec::new();
        for n in PREFILL_LENGTHS {
            if n + 1 > a.ctx_size || r.engine.prefill_tokens() == 0 {
                continue;
            }
            let ids = filler_ids(r.text, n)?;
            r.engine.reset(r.stream)?;
            let t0 = Instant::now();
            let (out, stages) =
                r.engine
                    .prefill_profiled(ctx, r.stream, r.pgraph.as_ref(), &ids)?;
            let secs = t0.elapsed().as_secs_f64();
            let total: f64 = stages.iter().map(|(_, ms)| ms).sum();
            eprintln!(
                "prefill profile {n} tokens: {secs:.2} s, {:.0} tok/s, first token {}; last step {total:.2} ms:",
                n as f64 / secs,
                out.token
            );
            let mut parts = Vec::new();
            for (stage, ms) in &stages {
                eprintln!("  {stage:28} {ms:8.3} ms");
                parts.push(object(&[("stage", text(stage)), ("ms", num(*ms))]));
            }
            rows.push(object(&[
                ("prompt_tokens", n.to_string()),
                ("seconds", num(secs)),
                ("tokens_per_s", num(n as f64 / secs)),
                ("first_token", out.token.to_string()),
                ("last_step_ms", num(total)),
                ("last_step_stages", array(&parts)),
            ]));
        }
        Ok(array(&rows))
    }

    /// The batched prefill against decode steps over filler prompts of
    /// several lengths (around the sliding-window ring's wrap): the last
    /// prompt token's logits (the largest difference, over all and over the
    /// stepped run's 32 highest) and the first 8 generated tokens.
    fn prefill_check(r: &mut Runner<'_>) -> Result<String, Refusal> {
        let mut rows = Vec::new();
        for n in PREFILL_CHECK_LENGTHS {
            let ids = filler_ids(r.text, n)?;
            let batched = r.generate(&ids, 8, Mode::Graph, true, None, false)?;
            r.batched = false;
            let stepped = r.generate(&ids, 8, Mode::Graph, true, None, false)?;
            r.batched = true;
            let (bl, sl) = (&batched.logits[0], &stepped.logits[0]);
            let mut order: Vec<usize> = (0..sl.len()).collect();
            order.sort_by(|&i, &j| sl[j].total_cmp(&sl[i]));
            let diff = |i: usize| (f64::from(bl[i]) - f64::from(sl[i])).abs();
            let all = (0..sl.len()).map(diff).fold(0.0, f64::max);
            let top = order[..32].iter().map(|&i| diff(i)).fold(0.0, f64::max);
            let same = batched.tokens == stepped.tokens;
            eprintln!(
                "prefill check {n}: logits max diff {all:.3e} (top 32: {top:.3e}, largest {:.2}); 8 tokens same {same}; {:.0} against {:.0} tok/s",
                sl[order[0]],
                batched.prefill_tok_s(),
                stepped.prefill_tok_s()
            );
            rows.push(object(&[
                ("prompt_tokens", n.to_string()),
                ("logits_max_abs_diff", num(all)),
                ("top32_max_abs_diff", num(top)),
                ("largest_logit", num(f64::from(sl[order[0]]))),
                ("eight_tokens_same", same.to_string()),
            ]));
        }
        Ok(array(&rows))
    }

    fn generation_json(g: &Generation, weight_bytes: f64) -> String {
        let tps = g.decode_tok_s();
        object(&[
            ("prompt_tokens", g.prompt_tokens.to_string()),
            ("generated_tokens", g.tokens.len().to_string()),
            ("stopped_on_end_of_sampling", g.stopped_on_eos.to_string()),
            ("content", text(&g.content)),
            ("thinking", text(&g.thinking)),
            ("raw", text(&g.raw)),
            ("prefill_seconds", num(g.prefill_s)),
            ("prefill_tokens_per_s", num(g.prefill_tok_s())),
            ("decode_seconds", num(g.decode_s)),
            ("decode_tokens_per_s", num(tps)),
            (
                "decode_ms_per_token",
                num(if tps > 0.0 { 1000.0 / tps } else { 0.0 }),
            ),
            ("decode_weight_gb_per_s", num(tps * weight_bytes / 1e9)),
        ])
    }

    /// The child's half of the loader-refusal check.
    pub(crate) fn expect_refusal() -> u8 {
        match Cuda::load_hardened(&driver_path()) {
            Err(Refusal::Loader { check, detail }) => {
                println!("{check}: {detail}");
                3
            }
            Err(other) => {
                println!("other refusal: {other}");
                4
            }
            Ok(_) => {
                println!("opened");
                5
            }
        }
    }

    /// Re-run with each loader variable set: the open must refuse each, and
    /// the runner itself must exit 2 under `LD_LIBRARY_PATH=/usr/lib`.
    fn loader_refusals(a: &Args) -> Result<(String, bool), Refusal> {
        let me = std::env::current_exe().map_err(|e| bad(e.to_string()))?;
        let mut items = Vec::new();
        let mut all = true;
        for (var, value) in [
            ("LD_LIBRARY_PATH", "/usr/lib"),
            ("LD_PRELOAD", ""),
            ("LD_AUDIT", ""),
        ] {
            let out = Command::new(&me)
                .arg("--expect-loader-refusal")
                .env_remove("LD_LIBRARY_PATH")
                .env_remove("LD_PRELOAD")
                .env_remove("LD_AUDIT")
                .env(var, value)
                .output()
                .map_err(|e| bad(e.to_string()))?;
            let said = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            let ok = out.status.code() == Some(3) && said.contains(var);
            all &= ok;
            eprintln!("loader refuses {var}={value:?}: {ok} ({said})");
            items.push(object(&[
                ("variable", text(var)),
                ("value", text(value)),
                ("exit", out.status.code().unwrap_or(-1).to_string()),
                ("message", text(&said)),
                ("refused", ok.to_string()),
            ]));
        }
        let whole = Command::new(&me)
            .args(["run", "--model"])
            .arg(&a.checkpoint)
            .arg("--max-tokens")
            .arg("1")
            .env_remove("LD_PRELOAD")
            .env_remove("LD_AUDIT")
            .env("LD_LIBRARY_PATH", "/usr/lib")
            .output()
            .map_err(|e| bad(e.to_string()))?;
        let code = whole.status.code().unwrap_or(-1);
        let said = String::from_utf8_lossy(&whole.stderr).trim().to_owned();
        eprintln!("runner under LD_LIBRARY_PATH=/usr/lib: exit {code} ({said})");
        all &= code == 2;
        items.push(object(&[
            ("variable", text("LD_LIBRARY_PATH (the runner itself)")),
            ("value", text("/usr/lib")),
            ("exit", code.to_string()),
            ("message", text(&said)),
            ("refused", (code == 2).to_string()),
        ]));
        Ok((array(&items), all))
    }

    fn engine_at(
        ctx: &Context,
        kernels: &Rc<EngineKernels>,
        cfg: &Inkling2ArchConfig,
        weights: &Rc<Inkling2DeviceWeights>,
        a: &Args,
    ) -> Result<Inkling2CudaEngine, Refusal> {
        Inkling2CudaEngine::with_options(
            ctx,
            Rc::clone(kernels),
            cfg,
            Rc::clone(weights),
            EngineOptions::persistent(a.global_kv, a.global_splits).with_prefill(a.prefill),
        )
    }

    /// A runner over `engine`: its decode graph and (with the batched
    /// prefill) its prefill graph captured.
    fn runner<'a>(
        stream: &'a Stream,
        engine: Inkling2CudaEngine,
        text: &'a Text,
    ) -> Result<Runner<'a>, Refusal> {
        let graph = engine.capture_persistent(stream)?;
        let pgraph = if engine.prefill_tokens() > 0 {
            Some(engine.capture_prefill(stream)?)
        } else {
            None
        };
        Ok(Runner {
            stream,
            engine,
            graph,
            pgraph,
            batched: true,
            text,
        })
    }

    fn with_capacity(cfg: &Inkling2ArchConfig, capacity: usize) -> Inkling2ArchConfig {
        let mut c = cfg.clone();
        c.kv_capacity = capacity;
        c
    }

    /// The `dspark` drafter of `--draft-gguf` beside `weights`, its caches
    /// sized for `capacity` positions.
    fn drafter(
        ctx: &Context,
        kernels: &Rc<EngineKernels>,
        weights: &Rc<Inkling2DeviceWeights>,
        path: &Path,
        (capacity, opts): (usize, DraftOptions),
    ) -> Result<DsparkDrafter, Refusal> {
        let mut file = GgufFile::open(path).map_err(|e| bad(format!("{}: {e}", path.display())))?;
        DsparkDrafter::load(
            ctx,
            Rc::clone(kernels),
            Rc::clone(weights),
            &mut file,
            (capacity, opts),
        )
    }

    /// The drafter's and verifier's choices the command line asks for: the
    /// phases' kernels, and the rounds' staging and lane.
    pub(crate) fn choose(a: &Args, d: &mut DsparkDrafter, v: &mut Verifier) -> Result<(), Refusal> {
        v.use_p7_experts(a.phase7);
        v.use_p9(!(a.phase7 || a.phase8));
        v.use_p10_attention(!(a.phase7 || a.phase8 || a.phase7_attention));
        v.use_staging(!a.sync_staging);
        d.use_staging(!a.sync_staging);
        d.use_lane(!(a.sync_staging || a.no_lane));
        d.use_tree((a.tree_draft && !a.linear_draft).then_some(a.tree))
    }

    /// The drafter's options the command line asks for: Phase 7's with
    /// `--phase7-baseline`, else the drafted rows' head and the shortlist.
    pub(crate) fn draft_options(a: &Args) -> DraftOptions {
        if a.phase7 {
            DraftOptions::p7()
        } else {
            DraftOptions {
                shortlist: a.draft_shortlist,
                ..DraftOptions::default()
            }
        }
    }

    /// The drafter's acceptance beside greedy decoding of the facts, Rust
    /// and arithmetic prompts: each generated plainly, then shadowed (the
    /// same greedy steps, a drafted block a round, [`shadow`]); the tokens
    /// must be the same.
    fn acceptance(
        ctx: &Context,
        kernels: &Rc<EngineKernels>,
        weights: &Rc<Inkling2DeviceWeights>,
        a: &Args,
        r: &mut Runner<'_>,
    ) -> Result<(String, bool), Refusal> {
        let path = a
            .draft_gguf
            .as_ref()
            .ok_or_else(|| bad("--acceptance needs --draft-gguf"))?;
        let loaded = Instant::now();
        let mut d = drafter(ctx, kernels, weights, path, (a.ctx_size, draft_options(a)))?;
        let (tensors, bytes) = d.uploaded();
        eprintln!(
            "drafter: {tensors} tensors, {:.0} MiB weights, {:.0} MiB caches, windows {:?}, in {:.1} s",
            mib(bytes),
            mib(d.kv_bytes()),
            d.windows(),
            loaded.elapsed().as_secs_f64()
        );
        let mut rows = Vec::new();
        let mut all_same = true;
        for (name, prompt) in [
            ("facts", PROMPT_FACTS),
            ("rust", PROMPT_RUST),
            ("math", PROMPT_MATH),
        ] {
            let (_, ids) = encode(r.text, prompt, None)?;
            let plain = r.generate(&ids, a.max_tokens, Mode::Graph, false, None, true)?;
            let tok = &r.text.tokenizer;
            let s = shadow(
                &mut r.engine,
                &mut d,
                r.stream,
                (&r.graph, r.pgraph.as_ref()),
                &ids,
                a.max_tokens,
                a.draft_len,
                &|t| tok.is_eos(t as i32),
            )?;
            let same = s.tokens == plain.tokens;
            all_same &= same;
            eprintln!(
                "acceptance {name}: {:.1}% of {} drafts, {:.2} tokens a round over {} rounds, draft {:.2} ms a round ({:.2} ms on the device); {:?}; tokens same {same}",
                100.0 * s.rate(),
                s.drafted,
                s.per_round(),
                s.rounds,
                s.draft_ms(),
                s.draft_device_ms(),
                s.histogram
            );
            rows.push(object(&[
                ("prompt", text(name)),
                ("generated_tokens", s.tokens.len().to_string()),
                ("draft_len", a.draft_len.to_string()),
                ("rounds", s.rounds.to_string()),
                ("drafted", s.drafted.to_string()),
                ("accepted", s.accepted.to_string()),
                ("acceptance_rate", num(s.rate())),
                ("tokens_per_round", num(s.per_round())),
                (
                    "accepted_histogram",
                    array(&s.histogram.map(|h| h.to_string())),
                ),
                ("draft_ms_per_round", num(s.draft_ms())),
                ("draft_device_ms_per_round", num(s.draft_device_ms())),
                ("plain_decode_tokens_per_s", num(plain.decode_tok_s())),
                ("tokens_same_as_greedy", same.to_string()),
            ]));
        }
        let profile = d.profile_block(ctx, r.stream, (0, a.draft_len))?;
        let total: f64 = profile.iter().map(|(_, ms)| ms).sum();
        for (stage, ms) in &profile {
            eprintln!("  draft {stage:26} {ms:8.3} ms {:5.1}%", 100.0 * ms / total);
        }
        eprintln!("  draft {:26} {total:8.3} ms (one eager block)", "total");
        drop(d);
        Ok((array(&rows), all_same))
    }

    fn first_line(s: &str, n: usize) -> String {
        s.chars().take(n).collect::<String>().replace('\n', " ")
    }

    pub(crate) fn run(a: &Args) -> Result<(String, bool), Refusal> {
        let started = Instant::now();
        let (refusals, refusals_pass) = if a.suite || a.spec_suite {
            loader_refusals(a)?
        } else {
            (String::from("[]"), true)
        };
        let cuda = Cuda::load_hardened(&driver_path())?;
        let identity = cuda
            .identity()
            .ok_or(Refusal::Nil { call: "identity" })?
            .clone();
        eprintln!(
            "driver {} sha256 {}",
            identity.path.display(),
            hex(&identity.sha256)
        );
        let text_side = load_text(&a.checkpoint)?;
        let (cfg, unpadded) =
            Inkling2ArchConfig::from_config_json(&text_side.config, a.ctx_size, a.splits)?;
        let think = think_value(a.think.as_deref());
        let mut fields: Vec<(&str, String)> = Vec::new();
        let mut pass = refusals_pass;
        {
            let device = cuda.device(0)?;
            let name = device.name()?;
            let (major, minor) = device.compute_capability()?;
            let ctx = device.context()?;
            let stream = ctx.stream()?;
            let (free0, total) = ctx.memory()?;
            let jit = Instant::now();
            let mut loaded = if a.draft_gguf.is_some() {
                EngineKernels::load_speculative(&ctx)?
            } else if a.turbo {
                EngineKernels::load_turbo(&ctx)?
            } else {
                EngineKernels::load(&ctx)?
            };
            if a.phase6_prefill {
                loaded.k10 = None;
            }
            let kernels = Rc::new(loaded);
            let jit_ms = jit.elapsed().as_secs_f64() * 1000.0;
            let mut spills = 0;
            if let Some(k6) = &kernels.k6 {
                for f in k6.functions() {
                    spills += f.local_bytes()?;
                }
            }
            for f in kernels.k5.functions() {
                spills += f.local_bytes()?;
            }
            for f in kernels.k4.functions() {
                spills += f.local_bytes()?;
            }
            if let Some(kp) = &kernels.kp {
                for f in kp.functions() {
                    spills += f.local_bytes()?;
                }
            }
            if let Some(k7) = &kernels.k7 {
                for f in k7.functions() {
                    spills += f.local_bytes()?;
                }
            }
            for f in kernels.k3.functions() {
                spills += f.local_bytes()?;
            }
            for f in kernels.k2.functions() {
                spills += f.local_bytes()?;
            }
            eprintln!(
                "{name} sm_{major}{minor}: {} MiB free of {} MiB; PTX JIT {jit_ms:.0} ms, {spills} local bytes",
                free0 >> 20,
                total >> 20
            );
            let loaded = Instant::now();
            let mut progress = |l: usize| {
                eprintln!(
                    "[{:6.1} s] layer {l} uploaded",
                    loaded.elapsed().as_secs_f64()
                );
            };
            let weights = Rc::new(match &kernels.k6 {
                Some(k6) => Inkling2DeviceWeights::load_blackwell_turbo(
                    &ctx,
                    k6,
                    &cfg,
                    &a.checkpoint,
                    &mut progress,
                )?,
                None => {
                    Inkling2DeviceWeights::load_blackwell(&ctx, &cfg, &a.checkpoint, &mut progress)?
                }
            });
            let load_s = loaded.elapsed().as_secs_f64();
            let (free_w, _) = ctx.memory()?;
            let parts = weights.parts();
            let visits = cfg.plan()?.len();
            // Bytes a decode step reads from its weights: each visit its
            // layer's shared tensors and top_k of its experts' banks, then
            // the whole head (the KV reads are left out: small at these
            // lengths).
            let per_layer_shared = parts.shared as f64 / cfg.num_layers as f64;
            let per_expert = parts.experts as f64 / (cfg.num_layers * cfg.num_experts) as f64;
            let weight_bytes = visits as f64 * (per_layer_shared + cfg.top_k as f64 * per_expert)
                + parts.head as f64;
            eprintln!(
                "weights in {load_s:.1} s: experts {:.0} MiB, shared {:.0} MiB, head {:.0} MiB, embed host {:.0} MiB; {:.2} GB read a token",
                mib(parts.experts),
                mib(parts.shared),
                mib(parts.head),
                mib(parts.embed_host),
                weight_bytes / 1e9
            );
            let engine = engine_at(&ctx, &kernels, &cfg, &weights, a)?;
            let (free_e, _) = ctx.memory()?;
            let (kv_ring, kv_global) = engine.kv_bytes();
            let captured = Instant::now();
            let r = runner(&stream, engine, &text_side)?;
            let capture_ms = captured.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "engine at {} positions: KV rings {:.0} MiB, global q4 {:.0} MiB; {} MiB free; graph captured in {capture_ms:.0} ms",
                a.ctx_size,
                mib(kv_ring),
                mib(kv_global),
                free_e >> 20
            );
            fields.push(("device", text(&name)));
            fields.push(("compute_capability", text(&format!("{major}.{minor}"))));
            fields.push(("driver_sha256", text(&hex(&identity.sha256))));
            fields.push(("checkpoint", text(&a.checkpoint.display().to_string())));
            fields.push(("unpadded_vocab", unpadded.to_string()));
            fields.push(("layer_visits", visits.to_string()));
            fields.push(("ptx_jit_ms", num(jit_ms)));
            fields.push(("ptx_local_bytes_all_phases", spills.to_string()));
            fields.push(("weights_load_seconds", num(load_s)));
            fields.push(("graph_capture_ms", num(capture_ms)));
            fields.push(("ctx_size", a.ctx_size.to_string()));
            fields.push((
                "engine",
                text(if a.turbo {
                    "phase 6 turbo (fused kernels, persistent graph)"
                } else {
                    "phase 5 (persistent graph)"
                }),
            ));
            fields.push((
                "vram_mib",
                object(&[
                    ("total", num(mib(total))),
                    ("free_at_start", num(mib(free0))),
                    ("experts_q3", num(mib(parts.experts))),
                    ("shared_bf16", num(mib(parts.shared))),
                    ("head_q8_0", num(mib(parts.head))),
                    ("embed_device", num(mib(parts.embed_device))),
                    ("weights_measured", num(mib(free0.saturating_sub(free_w)))),
                    ("kv_swa_q8_rings", num(mib(kv_ring))),
                    ("kv_global_q4", num(mib(kv_global))),
                    ("engine_measured", num(mib(free_w.saturating_sub(free_e)))),
                    ("free_after_engine", num(mib(free_e))),
                ]),
            ));
            fields.push(("embed_host_mib", num(mib(parts.embed_host))));
            fields.push(("weight_bytes_per_token", num(weight_bytes)));
            let mut r = r;
            if let Some(p) = &a.prompt {
                let (rendered, ids) = encode(&text_side, p, think.as_ref())?;
                let keep = a.dump_logits.is_some();
                let g = r.generate(&ids, a.max_tokens, Mode::Graph, keep, think.as_ref(), true)?;
                if let (Some(path), Some(row)) = (&a.dump_logits, g.logits.first()) {
                    let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                    std::fs::write(path, bytes).map_err(|e| bad(format!("{path}: {e}")))?;
                }
                if !g.thinking.is_empty() {
                    eprintln!("{}\n", g.thinking);
                }
                println!("{}", g.content);
                eprintln!(
                    "{} prompt tokens at {:.1} tok/s; {} generated at {:.2} tok/s",
                    g.prompt_tokens,
                    g.prefill_tok_s(),
                    g.tokens.len(),
                    g.decode_tok_s()
                );
                fields.push(("prompt", text(p)));
                fields.push(("rendered_prompt", text(&rendered)));
                fields.push(("generation", generation_json(&g, weight_bytes)));
            }
            if a.profile > 0 {
                let p = profile(&mut r, &ctx, a.profile)?;
                fields.push(("decode_profile", p));
            }
            if a.prefill_check {
                fields.push(("prefill_check", prefill_check(&mut r)?));
            }
            if a.prefill_profile {
                fields.push(("prefill_profile", prefill_profile(&mut r, &ctx, a)?));
            }
            if a.acceptance {
                let (s, ok) = acceptance(&ctx, &kernels, &weights, a, &mut r)?;
                fields.push(("acceptance", s));
                pass &= ok;
            }
            if a.spec_suite {
                let (s, ok) = spec_suite(&ctx, &kernels, &cfg, &weights, a, r, think.as_ref())?;
                fields.extend(s);
                pass &= ok;
            } else if a.suite {
                let (s, ok) = suite(
                    &ctx,
                    &kernels,
                    &cfg,
                    &weights,
                    a,
                    r,
                    think.as_ref(),
                    weight_bytes,
                )?;
                fields.extend(s);
                pass &= ok;
            } else {
                drop(r);
            }
        }
        let (live, live_bytes) = cuda.live_allocations();
        let poisoned = cuda.is_poisoned();
        eprintln!("after drop: {live} live allocations, {live_bytes} bytes; poisoned {poisoned}");
        let teardown = live == 0 && live_bytes == 0 && !poisoned;
        pass &= teardown;
        fields.push(("loader_refusals", refusals));
        fields.push(("live_allocations_after", live.to_string()));
        fields.push(("live_bytes_after", live_bytes.to_string()));
        fields.push(("driver_poisoned", poisoned.to_string()));
        fields.push(("teardown_pass", teardown.to_string()));
        fields.push(("wall_seconds", num(started.elapsed().as_secs_f64())));
        fields.push(("pass", pass.to_string()));
        Ok((object(&fields), pass))
    }

    /// One speculative generation's figures beside its plain greedy run.
    fn spec_json(
        name: &str,
        s: &Acceptance,
        plain: &Generation,
        len: DraftLen,
        reference: f64,
    ) -> Fields {
        let tps = s.decode_tok_s();
        let plain_tps = plain.decode_tok_s();
        let (policy, n) = match len {
            DraftLen::Fixed(n) => ("fixed", n),
            DraftLen::Adaptive(n) => ("adaptive", n),
        };
        vec![
            ("prompt", text(name)),
            ("draft_policy", text(policy)),
            ("draft_len_max", n.to_string()),
            ("prompt_tokens", plain.prompt_tokens.to_string()),
            ("generated_tokens", s.tokens.len().to_string()),
            (
                "tokens_same_as_greedy",
                (s.tokens == plain.tokens).to_string(),
            ),
            ("rounds", s.rounds.to_string()),
            ("drafted", s.drafted.to_string()),
            ("accepted", s.accepted.to_string()),
            ("acceptance_rate", num(s.rate())),
            ("mean_tokens_per_round", num(s.per_round())),
            ("mean_accepted_per_round", num(s.per_round() - 1.0)),
            (
                "accepted_histogram",
                array(&s.histogram.map(|h| h.to_string())),
            ),
            (
                "draft_len_histogram",
                array(&s.lengths.map(|h| h.to_string())),
            ),
            ("draft_ms_per_round", num(s.draft_ms())),
            ("draft_device_ms_per_round", num(s.draft_device_ms())),
            ("verify_ms_per_round", num(s.target_ms())),
            ("verify_device_ms_per_round", num(s.target_device_ms().0)),
            ("commit_device_ms_per_round", num(s.target_device_ms().1)),
            ("tree_rounds", s.tree_rounds.to_string()),
            ("branch_wins", s.branch_wins.to_string()),
            ("branch_tokens", s.branch_tokens.to_string()),
            ("plain_steps", s.lengths[0].to_string()),
            (
                "plain_step_ms",
                num(if s.lengths[0] > 0 {
                    1000.0 * s.plain_s / s.lengths[0] as f64
                } else {
                    0.0
                }),
            ),
            ("prefill_seconds", num(s.prefill_s)),
            ("decode_seconds", num(s.decode_s)),
            ("speculative_tokens_per_s", num(tps)),
            ("greedy_tokens_per_s", num(plain_tps)),
            (
                "multiplier_over_greedy",
                num(if plain_tps > 0.0 {
                    tps / plain_tps
                } else {
                    0.0
                }),
            ),
            ("llama_cpp_speculative_tokens_per_s", num(reference)),
            ("over_llama_cpp", num(tps / reference)),
            ("beats_llama_cpp", (tps > reference).to_string()),
        ]
    }

    fn spec_line(name: &str, s: &Acceptance, plain: &Generation, reference: f64) {
        eprintln!(
            "speculative {name}: {:.1} tok/s (greedy {:.1}, x{:.2}; llama.cpp {reference:.0}, x{:.2}); {} tokens same {}; {:.1}% of {} drafts, {:.2} tokens a round, draft {:.2} ms ({:.2} device), verify {:.2} ms ({:.2} device, commit {:.3}); lengths {:?}; tree {} of {} rounds branched, {} branch wins ({} tokens)",
            s.decode_tok_s(),
            plain.decode_tok_s(),
            s.decode_tok_s() / plain.decode_tok_s().max(1e-9),
            s.decode_tok_s() / reference,
            s.tokens.len(),
            s.tokens == plain.tokens,
            100.0 * s.rate(),
            s.drafted,
            s.per_round(),
            s.draft_ms(),
            s.draft_device_ms(),
            s.target_ms(),
            s.target_device_ms().0,
            s.target_device_ms().1,
            s.lengths,
            s.tree_rounds,
            s.rounds,
            s.branch_wins,
            s.branch_tokens
        );
    }

    /// The speculative suite: the drafter and the batched verification
    /// beside the engine, then every prompt decoded greedily and
    /// speculatively (the tokens must be the same): the facts and Rust
    /// prompts (their answers checked), a long Rust answer and the
    /// arithmetic prompt against llama.cpp's speculative speeds, the
    /// draft-length sweep, the needle at 32,768 and 65,536 tokens, the
    /// device memory at the run's context with the drafter, and the largest
    /// context that fits with it.
    #[allow(
        clippy::too_many_arguments,
        clippy::many_single_char_names,
        reason = "the suite's one call site passes the run's pieces"
    )]
    fn spec_suite(
        ctx: &Context,
        kernels: &Rc<EngineKernels>,
        cfg: &Inkling2ArchConfig,
        weights: &Rc<Inkling2DeviceWeights>,
        a: &Args,
        mut r: Runner<'_>,
        think: Option<&ThinkValue>,
    ) -> Result<(Fields, bool), Refusal> {
        let path = a
            .draft_gguf
            .as_ref()
            .ok_or_else(|| bad("--speculative-suite needs --draft-gguf"))?;
        let mut out = Vec::new();
        let mut pass = true;
        let (free_r, total) = ctx.memory()?;
        let loaded = Instant::now();
        let mut d = drafter(ctx, kernels, weights, path, (a.ctx_size, draft_options(a)))?;
        let mut v = Verifier::new(ctx, &r.engine)?;
        choose(a, &mut d, &mut v)?;
        let (free_dv, _) = ctx.memory()?;
        let (tensors, bytes) = d.uploaded();
        eprintln!(
            "drafter: {tensors} tensors, {:.0} MiB weights, {:.0} MiB caches, windows {:?}; drafter and verifier {:.0} MiB in {:.1} s; {} MiB of {} MiB used at {} positions",
            mib(bytes),
            mib(d.kv_bytes()),
            d.windows(),
            mib(free_r.saturating_sub(free_dv)),
            loaded.elapsed().as_secs_f64(),
            total.saturating_sub(free_dv) >> 20,
            total >> 20,
            a.ctx_size
        );
        out.push((
            "dspark_vram_mib",
            object(&[
                ("ctx_size", a.ctx_size.to_string()),
                ("drafter_weights", num(mib(bytes))),
                ("drafter_caches", num(mib(d.kv_bytes()))),
                (
                    "drafter_and_verifier_measured",
                    num(mib(free_r.saturating_sub(free_dv))),
                ),
                ("device_total", num(mib(total))),
                (
                    "device_used_with_dspark",
                    num(mib(total.saturating_sub(free_dv))),
                ),
                ("device_free_with_dspark", num(mib(free_dv))),
                (
                    "fits_16_gib",
                    (total.saturating_sub(free_dv) <= 16 << 30).to_string(),
                ),
            ]),
        ));
        let stream = r.stream;
        let tokenizer = &r.text.tokenizer;
        let eos = |t: u32| tokenizer.is_eos(t as i32);
        let adaptive = DraftLen::Adaptive(a.draft_len);
        // Warm-up: every graph a run may use captured (each fixed length
        // and the adaptive choice, the facts prompt).
        let (_, ids) = encode(r.text, PROMPT_FACTS, think)?;
        let warm = Instant::now();
        for len in [
            DraftLen::Fixed(1),
            DraftLen::Fixed(2),
            DraftLen::Fixed(3),
            DraftLen::Fixed(4),
            DraftLen::Fixed(5),
            DraftLen::Fixed(6),
            DraftLen::Fixed(7),
            adaptive,
        ] {
            if len.max() <= a.draft_len.max(SWEEP[2]) {
                speculate(
                    &mut r.engine,
                    &mut d,
                    &mut v,
                    stream,
                    (&r.graph, r.pgraph.as_ref()),
                    &ids,
                    96,
                    len,
                    &eos,
                )?;
            }
        }
        eprintln!(
            "warm-up (graphs captured) in {:.1} s",
            warm.elapsed().as_secs_f64()
        );
        // The verification's stages at batch sizes 1, 4 and 8 (eager, CUDA
        // events, after the warm-up's last generation), beside the decode
        // step's.
        let mut vprof = Vec::new();
        for b in [1, 4, 8] {
            let stages = v.profile(ctx, &r.engine, stream, &ids[..b])?;
            let total: f64 = stages.iter().map(|(_, ms)| ms).sum();
            for (stage, ms) in &stages {
                eprintln!(
                    "  verify {b} {stage:34} {ms:8.3} ms {:5.1}%",
                    100.0 * ms / total
                );
            }
            eprintln!(
                "  verify {b} {:34} {total:8.3} ms (one eager verification)",
                "total"
            );
            let rows: Vec<String> = stages
                .iter()
                .map(|(stage, ms)| object(&[("stage", text(stage)), ("ms", num(*ms))]))
                .collect();
            vprof.push(object(&[
                ("batch", b.to_string()),
                ("total_ms", num(total)),
                ("stages", array(&rows)),
            ]));
        }
        out.push(("verify_profile", array(&vprof)));
        // Each batch size's verification graph, replayed (device ms).
        let mut vgraph = Vec::new();
        let mut line = String::from("verify graph ms by batch:");
        for b in 1..=8 {
            let ms = v.time_graph(ctx, &r.engine, stream, &ids[..b], 20)?;
            let _ = write!(line, " {b}: {ms:.2}");
            vgraph.push(object(&[("batch", b.to_string()), ("device_ms", num(ms))]));
        }
        eprintln!("{line}");
        out.push(("verify_graph_ms", array(&vgraph)));
        out.push(("decode_profile", profile(&mut r, ctx, 16)?));
        let mut rows = Vec::new();
        let mut all_same = true;
        let mut facts_tokens = Vec::new();
        let mut checks = Vec::new();
        let mut speeds = Vec::new();
        for (name, prompt, max, reference) in [
            ("facts", PROMPT_FACTS, a.max_tokens, LLAMA_SPEC_CODING),
            (
                "rust_is_prime",
                PROMPT_RUST,
                a.max_tokens,
                LLAMA_SPEC_CODING,
            ),
            ("rust_lru", PROMPT_LRU, LRU_TOKENS, LLAMA_SPEC_CODING),
            ("math", PROMPT_MATH, a.max_tokens, LLAMA_SPEC_MATH),
        ]
        .into_iter()
        .filter(|_| !a.spec_needles)
        {
            let (_, ids) = encode(r.text, prompt, think)?;
            let plain = r.generate(&ids, max, Mode::Graph, false, think, true)?;
            let s = speculate(
                &mut r.engine,
                &mut d,
                &mut v,
                stream,
                (&r.graph, r.pgraph.as_ref()),
                &ids,
                max,
                adaptive,
                &eos,
            )?;
            spec_line(name, &s, &plain, reference);
            let same = s.tokens == plain.tokens;
            all_same &= same;
            let (_, content, _) = texts(r.text, &s.tokens, think);
            match name {
                "facts" => {
                    let l = content.to_lowercase();
                    let ok = l.contains("paris") && l.contains("391");
                    eprintln!(
                        "prompt 1 (speculative): {:?} -> paris and 391: {ok}",
                        first_line(&content, 200)
                    );
                    checks.push(("prompt_1_paris_and_391", ok));
                    facts_tokens.clone_from(&s.tokens);
                }
                "rust_is_prime" => {
                    let ok = content.contains("fn is_prime") && content.contains("-> bool");
                    eprintln!("prompt 2 (speculative): fn is_prime present: {ok}");
                    checks.push(("prompt_2_fn_is_prime", ok));
                }
                _ => {}
            }
            if name != "facts" {
                speeds.push((name, s.decode_tok_s(), reference));
            }
            let mut row = spec_json(name, &s, &plain, adaptive, reference);
            row.push(("content", text(&content)));
            rows.push(object(&row));
        }
        for (name, ok) in &checks {
            pass &= ok;
            out.push((name, ok.to_string()));
        }
        pass &= all_same;
        out.push(("speculative", array(&rows)));
        if a.spec_quick {
            out.push(("quick", "true".to_owned()));
            return Ok((out, pass));
        }
        // The draft-length sweep (fixed lengths) on the coding and math prompts.
        let mut sweep = Vec::new();
        for (name, prompt, max, reference) in [
            (
                "rust_is_prime",
                PROMPT_RUST,
                a.max_tokens,
                LLAMA_SPEC_CODING,
            ),
            ("rust_lru", PROMPT_LRU, LRU_TOKENS, LLAMA_SPEC_CODING),
            ("math", PROMPT_MATH, a.max_tokens, LLAMA_SPEC_MATH),
        ]
        .into_iter()
        .filter(|_| !a.spec_needles)
        {
            let (_, ids) = encode(r.text, prompt, think)?;
            let plain = r.generate(&ids, max, Mode::Graph, false, think, true)?;
            for n in SWEEP {
                let len = DraftLen::Fixed(n);
                let s = speculate(
                    &mut r.engine,
                    &mut d,
                    &mut v,
                    stream,
                    (&r.graph, r.pgraph.as_ref()),
                    &ids,
                    max,
                    len,
                    &eos,
                )?;
                spec_line(&format!("{name} (draft {n})"), &s, &plain, reference);
                all_same &= s.tokens == plain.tokens;
                sweep.push(object(&spec_json(name, &s, &plain, len, reference)));
            }
        }
        pass &= all_same;
        out.push(("draft_len_sweep", array(&sweep)));
        // The needle in the middle of 32,768 and 65,536 tokens.
        let mut needles = Vec::new();
        for n in NEEDLE_LENGTHS {
            if n + NEEDLE_TOKENS > a.ctx_size {
                pass = false;
                continue;
            }
            let (ids, sentences, at) = needle_prompt(r.text, n, think)?;
            let plain = r.generate(&ids, NEEDLE_TOKENS, Mode::Graph, false, think, true)?;
            let s = speculate(
                &mut r.engine,
                &mut d,
                &mut v,
                stream,
                (&r.graph, r.pgraph.as_ref()),
                &ids,
                NEEDLE_TOKENS,
                adaptive,
                &eos,
            )?;
            let name = format!("needle_{n}");
            spec_line(&name, &s, &plain, LLAMA_SPEC_CODING);
            let mut graph_ms = Vec::new();
            if a.spec_needles {
                // The verification at the needle's length: each batch
                // size's graph and a batch of 4's attention stages.
                let mut line = format!("verify graph ms by batch after the needle {n}:");
                for b in 1..=8 {
                    let ms = v.time_graph(ctx, &r.engine, stream, &ids[..b], 20)?;
                    let _ = write!(line, " {b}: {ms:.2}");
                    graph_ms.push(num(ms));
                }
                eprintln!("{line}");
                for (stage, ms) in v.profile(ctx, &r.engine, stream, &ids[..4])? {
                    eprintln!("  needle {n} verify 4 {stage:34} {ms:8.3} ms");
                }
            }
            let (_, content, _) = texts(r.text, &s.tokens, think);
            let found = content.contains(NEEDLE_CODE);
            let same = s.tokens == plain.tokens;
            eprintln!(
                "needle at {} tokens (sentence {at} of {sentences}): {:?} -> found {found}, same {same}; speculative prefill {:.0} tok/s",
                ids.len(),
                first_line(&content, 120),
                ids.len() as f64 / s.prefill_s.max(1e-9)
            );
            pass &= found && same;
            all_same &= same;
            speeds.push((
                if n == NEEDLE_LENGTHS[0] {
                    "needle_32k"
                } else {
                    "needle_64k"
                },
                s.decode_tok_s(),
                LLAMA_SPEC_CODING,
            ));
            let mut row = spec_json(&name, &s, &plain, adaptive, LLAMA_SPEC_CODING);
            row.push(("answer", text(&content)));
            if !graph_ms.is_empty() {
                row.push(("verify_graph_ms_by_batch", array(&graph_ms)));
            }
            row.push(("found_in_answer", found.to_string()));
            row.push(("needle", text(NEEDLE_CODE)));
            row.push((
                "speculative_prefill_tokens_per_s",
                num(ids.len() as f64 / s.prefill_s.max(1e-9)),
            ));
            needles.push(object(&row));
        }
        out.push(("needle", array(&needles)));
        out.push(("all_tokens_same_as_greedy", all_same.to_string()));
        if a.spec_needles {
            out.push(("needles_only", "true".to_owned()));
            return Ok((out, pass));
        }
        let summary: Vec<String> = speeds
            .iter()
            .map(|(name, tps, reference)| {
                object(&[
                    ("prompt", text(name)),
                    ("speculative_tokens_per_s", num(*tps)),
                    ("llama_cpp_speculative_tokens_per_s", num(*reference)),
                    ("over_llama_cpp", num(tps / reference)),
                    ("beats_llama_cpp", (tps > reference).to_string()),
                ])
            })
            .collect();
        out.push(("against_llama_cpp_speculative", array(&summary)));
        // The largest context with the drafter and the verification: an
        // engine, its graphs, a drafter and a verifier at each probe's
        // capacity (the running ones dropped first), the slope a position
        // and the fixed part, then the largest allocated and run.
        let text_side = r.text;
        drop((d, v, r));
        let (free_alone, _) = ctx.memory()?;
        let mut used = Vec::new();
        let mut probes = Vec::new();
        for capacity in PROBES {
            let (before, _) = ctx.memory()?;
            let e = engine_at(ctx, kernels, &with_capacity(cfg, capacity), weights, a)?;
            let rr = runner(stream, e, text_side)?;
            let dd = drafter(ctx, kernels, weights, path, (capacity, draft_options(a)))?;
            let mut vv = Verifier::new(ctx, &rr.engine)?;
            vv.use_p7_experts(a.phase7);
            vv.use_p9(!(a.phase7 || a.phase8));
            vv.use_p10_attention(!(a.phase7 || a.phase8 || a.phase7_attention));
            let (after, _) = ctx.memory()?;
            drop((vv, dd, rr));
            let took = before.saturating_sub(after);
            used.push(took);
            eprintln!(
                "with dspark, capacity {capacity}: engine, graphs, drafter and verifier {:.0} MiB, {} MiB left",
                mib(took),
                after >> 20
            );
            probes.push(object(&[
                ("capacity", capacity.to_string()),
                ("engine_graphs_drafter_verifier_mib", num(mib(took))),
                ("free_mib_left", num(mib(after))),
            ]));
        }
        out.push(("dspark_vram_probes", array(&probes)));
        let per_position = (used[1] - used[0]) as f64 / (PROBES[1] - PROBES[0]) as f64;
        let fixed = used[0] as f64 - per_position * PROBES[0] as f64;
        let room = free_alone.saturating_sub(HEADROOM) as f64 - fixed;
        let max_capacity = ((room / per_position) as usize / CAPACITY_STEP) * CAPACITY_STEP;
        eprintln!(
            "with dspark: {per_position:.1} bytes a position, {:.0} MiB fixed: largest capacity {max_capacity}",
            fixed / f64::from(1_u32 << 20)
        );
        let e = engine_at(ctx, kernels, &with_capacity(cfg, max_capacity), weights, a)?;
        let mut rb = runner(stream, e, text_side)?;
        let mut db = drafter(
            ctx,
            kernels,
            weights,
            path,
            (max_capacity, draft_options(a)),
        )?;
        let mut vb = Verifier::new(ctx, &rb.engine)?;
        choose(a, &mut db, &mut vb)?;
        let (free_big, _) = ctx.memory()?;
        let (_, ids) = encode(text_side, PROMPT_FACTS, think)?;
        let sb = speculate(
            &mut rb.engine,
            &mut db,
            &mut vb,
            stream,
            (&rb.graph, rb.pgraph.as_ref()),
            &ids,
            a.max_tokens,
            adaptive,
            &eos,
        )?;
        let big_same = sb.tokens == facts_tokens;
        eprintln!(
            "with dspark at {max_capacity} positions ({} MiB free): prompt 1 speculative again, same tokens: {big_same}, {:.1} tok/s",
            free_big >> 20,
            sb.decode_tok_s()
        );
        drop((vb, db, rb));
        let fits = max_capacity >= PROBES[1];
        pass &= fits && big_same;
        out.push((
            "max_context_with_dspark",
            object(&[
                ("global_capacity", max_capacity.to_string()),
                ("bytes_per_position_measured", num(per_position)),
                ("fixed_mib", num(fixed / f64::from(1_u32 << 20))),
                ("headroom_mib", num(mib(HEADROOM))),
                ("free_mib_at_max", num(mib(free_big))),
                ("prompt_1_same_tokens_at_max", big_same.to_string()),
                (
                    "prompt_1_speculative_tokens_per_s_at_max",
                    num(sb.decode_tok_s()),
                ),
                ("fits_262144", fits.to_string()),
                (
                    "over_llama_cpp_262144",
                    num(max_capacity as f64 / LLAMA_CONTEXT as f64),
                ),
            ]),
        ));
        Ok((out, pass))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the suite's one call site passes the run's pieces"
    )]
    fn suite(
        ctx: &Context,
        kernels: &Rc<EngineKernels>,
        cfg: &Inkling2ArchConfig,
        weights: &Rc<Inkling2DeviceWeights>,
        a: &Args,
        mut r: Runner<'_>,
        think: Option<&ThinkValue>,
        weight_bytes: f64,
    ) -> Result<(Fields, bool), Refusal> {
        let mut out = Vec::new();
        let mut pass = true;
        // Prompt 1: facts and arithmetic.
        let (_, ids) = encode(r.text, PROMPT_FACTS, think)?;
        let g1 = r.generate(&ids, a.max_tokens, Mode::Graph, false, think, true)?;
        let answer = g1.content.to_lowercase();
        let facts_ok = answer.contains("paris") && answer.contains("391");
        eprintln!(
            "prompt 1 ({:.2} tok/s): {:?} -> paris and 391: {facts_ok}",
            g1.decode_tok_s(),
            first_line(&g1.content, 200)
        );
        pass &= facts_ok;
        out.push((
            "prompt_1",
            object(&[
                ("prompt", text(PROMPT_FACTS)),
                ("generation", generation_json(&g1, weight_bytes)),
                ("paris_and_391", facts_ok.to_string()),
            ]),
        ));
        // Prompt 2: a Rust function.
        let (_, ids) = encode(r.text, PROMPT_RUST, think)?;
        let g2 = r.generate(&ids, a.max_tokens, Mode::Graph, false, think, true)?;
        let has_fn = g2.content.contains("fn is_prime") && g2.content.contains("-> bool");
        eprintln!(
            "prompt 2 ({:.2} tok/s): fn is_prime present: {has_fn}",
            g2.decode_tok_s()
        );
        pass &= has_fn && g2.stopped_on_eos;
        out.push((
            "prompt_2",
            object(&[
                ("prompt", text(PROMPT_RUST)),
                ("generation", generation_json(&g2, weight_bytes)),
                ("names_fn_is_prime", has_fn.to_string()),
            ]),
        ));
        // Prompt 3: eager against the persistent graph, every logit.
        let (_, ids) = encode(r.text, PROMPT_PARITY, think)?;
        let eager = r.generate(&ids, PARITY_TOKENS, Mode::Eager, true, think, false)?;
        let graph = r.generate(&ids, PARITY_TOKENS, Mode::Graph, true, think, false)?;
        let token_mismatches = eager
            .tokens
            .iter()
            .zip(&graph.tokens)
            .filter(|(x, y)| x != y)
            .count()
            + eager.tokens.len().abs_diff(graph.tokens.len());
        let mut logit_rows_differing = 0;
        let mut max_diff = 0.0_f64;
        for (x, y) in eager.logits.iter().zip(&graph.logits) {
            let mut differs = x.len() != y.len();
            for (p, q) in x.iter().zip(y) {
                if p.to_bits() != q.to_bits() {
                    differs = true;
                    max_diff = max_diff.max((f64::from(*p) - f64::from(*q)).abs());
                }
            }
            logit_rows_differing += usize::from(differs);
        }
        // Timing without the logit reads: the same prompt, eager and graph.
        let eager_t = r.generate(&ids, PARITY_TOKENS, Mode::Eager, false, think, false)?;
        let graph_t = r.generate(&ids, PARITY_TOKENS, Mode::Graph, false, think, false)?;
        let same_timed = eager_t.tokens == graph_t.tokens && eager_t.tokens == eager.tokens;
        let parity_ok = token_mismatches == 0 && logit_rows_differing == 0 && same_timed;
        eprintln!(
            "prompt 3: {} tokens, {token_mismatches} token and {logit_rows_differing} logit-row mismatches (max {max_diff:e}); eager {:.2} tok/s, graph {:.2} tok/s",
            eager.tokens.len(),
            eager_t.decode_tok_s(),
            graph_t.decode_tok_s()
        );
        pass &= parity_ok;
        let tps = |g: &Generation| g.decode_tok_s();
        out.push((
            "prompt_3_parity",
            object(&[
                ("prompt", text(PROMPT_PARITY)),
                ("tokens_compared", eager.tokens.len().to_string()),
                ("logit_rows_compared", eager.logits.len().to_string()),
                ("token_mismatches", token_mismatches.to_string()),
                ("logit_rows_not_bit_equal", logit_rows_differing.to_string()),
                ("max_abs_logit_diff", num(max_diff)),
                ("persistent_graphs_captured", "1".to_owned()),
                ("eager_text", text(&eager.raw)),
                ("graph_text", text(&graph.raw)),
                ("eager_tokens_per_s", num(tps(&eager_t))),
                ("graph_tokens_per_s", num(tps(&graph_t))),
                ("eager_ms_per_token", num(1000.0 / tps(&eager_t))),
                ("graph_ms_per_token", num(1000.0 / tps(&graph_t))),
                ("graph_prefill_tokens_per_s", num(graph_t.prefill_tok_s())),
                (
                    "eager_weight_gb_per_s",
                    num(tps(&eager_t) * weight_bytes / 1e9),
                ),
                (
                    "graph_weight_gb_per_s",
                    num(tps(&graph_t) * weight_bytes / 1e9),
                ),
                ("pass", parity_ok.to_string()),
            ]),
        ));
        // The decode step's profile, stage by stage (eager, CUDA events).
        out.push(("decode_profile", profile(&mut r, ctx, 32)?));
        // The batched prefill against the same prompt's decode steps.
        let ids = filler_ids(r.text, PREFILL_LENGTHS[0])?;
        let batched = r.generate(&ids, 8, Mode::Graph, true, think, false)?;
        r.batched = false;
        let stepped = r.generate(&ids, 8, Mode::Graph, true, think, false)?;
        r.batched = true;
        let mut prefill_max_diff = 0.0_f64;
        let mut prefill_top = 0.0_f64;
        if let (Some(a), Some(b)) = (batched.logits.first(), stepped.logits.first()) {
            for (x, y) in a.iter().zip(b) {
                prefill_max_diff = prefill_max_diff.max((f64::from(*x) - f64::from(*y)).abs());
                prefill_top = prefill_top.max(f64::from(*y).abs());
            }
        }
        let same_first = batched.tokens.first() == stepped.tokens.first();
        let same_all = batched.tokens == stepped.tokens;
        // The real model's logits move by about 1 between any two exact
        // implementations (Phase 5 against Phase 6 decode steps: 1.52 at a
        // 30-token prompt; near-tied expert choices among 128 amplify f32
        // rounding), so the gate is the choice the prefill feeds; the
        // synthetic model's test holds the logits within 1e-3.
        let prefill_parity = same_first;
        eprintln!(
            "prefill parity ({} tokens): batched {:.0} tok/s against steps {:.0} tok/s; first token same {same_first}, 8 same {same_all}; logits within {prefill_max_diff:e} (largest {prefill_top:.1})",
            ids.len(),
            batched.prefill_tok_s(),
            stepped.prefill_tok_s()
        );
        pass &= prefill_parity;
        out.push((
            "prefill_parity",
            object(&[
                ("prompt_tokens", ids.len().to_string()),
                ("batched_tokens_per_s", num(batched.prefill_tok_s())),
                ("stepped_tokens_per_s", num(stepped.prefill_tok_s())),
                ("first_token_same", same_first.to_string()),
                ("eight_tokens_same", same_all.to_string()),
                ("last_prompt_logits_max_abs_diff", num(prefill_max_diff)),
                ("largest_logit", num(prefill_top)),
                ("pass", prefill_parity.to_string()),
            ]),
        ));
        // Prefill speed at three lengths (one generated token each).
        let mut speeds = Vec::new();
        let mut prefill_4k = 0.0;
        for n in PREFILL_LENGTHS {
            if n + 1 > a.ctx_size {
                continue;
            }
            let ids = filler_ids(r.text, n)?;
            let g = r.generate(&ids, 1, Mode::Graph, false, think, false)?;
            eprintln!(
                "prefill {n} tokens: {:.2} s, {:.0} tok/s",
                g.prefill_s,
                g.prefill_tok_s()
            );
            if n == PREFILL_LENGTHS[0] {
                prefill_4k = g.prefill_tok_s();
            }
            speeds.push(object(&[
                ("prompt_tokens", n.to_string()),
                ("seconds", num(g.prefill_s)),
                ("tokens_per_s", num(g.prefill_tok_s())),
                (
                    "against_llama_cpp_564",
                    num(g.prefill_tok_s() / LLAMA_PREFILL),
                ),
            ]));
        }
        out.push(("prefill_speed", array(&speeds)));
        // The needle in the middle of 32,768 and 65,536 tokens.
        let mut needles = Vec::new();
        let mut needles_ok = true;
        for n in NEEDLE_LENGTHS {
            if n + NEEDLE_TOKENS > a.ctx_size {
                needles_ok = false;
                continue;
            }
            let (ids, sentences, at) = needle_prompt(r.text, n, think)?;
            let g = r.generate(&ids, NEEDLE_TOKENS, Mode::Graph, false, think, true)?;
            let found = g.content.contains(NEEDLE_CODE);
            let in_thinking = g.thinking.contains(NEEDLE_CODE);
            eprintln!(
                "needle at {} tokens (sentence {at} of {sentences}): {:?} -> found {found}; prefill {:.0} tok/s",
                ids.len(),
                first_line(&g.content, 120),
                g.prefill_tok_s()
            );
            needles_ok &= found;
            needles.push(object(&[
                ("target_tokens", n.to_string()),
                ("prompt_tokens", ids.len().to_string()),
                ("needle", text(NEEDLE_CODE)),
                ("needle_sentence", at.to_string()),
                ("sentences", sentences.to_string()),
                ("answer", text(&g.content)),
                ("raw", text(&g.raw)),
                ("found_in_answer", found.to_string()),
                ("found_in_thinking", in_thinking.to_string()),
                ("prefill_tokens_per_s", num(g.prefill_tok_s())),
                ("decode_tokens_per_s", num(g.decode_tok_s())),
            ]));
        }
        pass &= needles_ok;
        out.push(("needle", array(&needles)));
        let decode = tps(&graph_t);
        out.push((
            "against_llama_cpp",
            object(&[
                ("llama_cpp_decode_tokens_per_s_low", num(LLAMA_DECODE.0)),
                ("llama_cpp_decode_tokens_per_s_high", num(LLAMA_DECODE.1)),
                ("llama_cpp_prefill_tokens_per_s", num(LLAMA_PREFILL)),
                ("llama_cpp_max_context", LLAMA_CONTEXT.to_string()),
                ("decode_tokens_per_s", num(decode)),
                ("decode_over_llama_cpp_high", num(decode / LLAMA_DECODE.1)),
                ("prefill_4096_tokens_per_s", num(prefill_4k)),
                ("prefill_over_llama_cpp", num(prefill_4k / LLAMA_PREFILL)),
                ("decode_beats", (decode > LLAMA_DECODE.1).to_string()),
                ("prefill_beats", (prefill_4k > LLAMA_PREFILL).to_string()),
            ]),
        ));
        // Device memory: the running engine and its graph dropped first, an
        // engine and its graph at each probe's capacity, then the largest
        // capacity that fits (the probes' slope a position, their
        // difference's intercept the fixed part), allocated and run.
        let (stream, text_side) = (r.stream, r.text);
        drop(r);
        let (free_alone, _) = ctx.memory()?;
        // The probes at the default prefill step, and at a 64-token step
        // (less scratch, shorter rings) when the default falls short.
        let mut steps = vec![a.prefill];
        let mut chosen = None;
        let mut all_probes = Vec::new();
        while let Some(chunk) = steps.pop() {
            let ac = Args {
                prefill: chunk,
                ..a.clone()
            };
            let mut used = Vec::new();
            for capacity in PROBES {
                let (before, _) = ctx.memory()?;
                let e = engine_at(ctx, kernels, &with_capacity(cfg, capacity), weights, &ac)?;
                let (ring, global) = e.kv_bytes();
                let rr = runner(stream, e, text_side)?;
                let (after, _) = ctx.memory()?;
                drop(rr);
                let took = before.saturating_sub(after);
                used.push(took);
                eprintln!(
                    "prefill step {chunk}, capacity {capacity}: global q4 {:.0} MiB, rings {:.0} MiB, engine and graphs {:.0} MiB, {} MiB left",
                    mib(global),
                    mib(ring),
                    mib(took),
                    after >> 20
                );
                all_probes.push(object(&[
                    ("prefill_step", chunk.to_string()),
                    ("capacity", capacity.to_string()),
                    ("kv_global_q4_mib", num(mib(global))),
                    ("kv_swa_q8_rings_mib", num(mib(ring))),
                    ("engine_and_graphs_mib", num(mib(took))),
                    ("free_mib_left", num(mib(after))),
                ]));
            }
            let per_position = (used[1] - used[0]) as f64 / (PROBES[1] - PROBES[0]) as f64;
            let fixed = used[0] as f64 - per_position * PROBES[0] as f64;
            let room = free_alone.saturating_sub(HEADROOM) as f64 - fixed;
            let max_capacity = ((room / per_position) as usize / CAPACITY_STEP) * CAPACITY_STEP;
            eprintln!(
                "prefill step {chunk}: {per_position:.1} bytes a position, {:.0} MiB fixed: largest capacity {max_capacity} ({} MiB headroom)",
                fixed / f64::from(1_u32 << 20),
                HEADROOM >> 20
            );
            chosen = Some((ac, max_capacity, per_position, fixed));
            if max_capacity < TARGET_CAPACITY && chunk > 64 {
                steps.push(64);
            }
        }
        out.push(("vram_probes", array(&all_probes)));
        let Some((ac, max_capacity, per_position, fixed)) = chosen else {
            return Err(bad("no capacity probe ran"));
        };
        let a = &ac;
        let capacity_fits = max_capacity >= PROBES[1];
        let big = engine_at(ctx, kernels, &with_capacity(cfg, max_capacity), weights, a)?;
        let (_, big_global) = big.kv_bytes();
        let mut rb = runner(stream, big, text_side)?;
        let (free_big, _) = ctx.memory()?;
        let (_, ids) = encode(text_side, PROMPT_FACTS, think)?;
        let gb = rb.generate(&ids, a.max_tokens, Mode::Graph, false, think, true)?;
        let big_same = gb.tokens == g1.tokens;
        eprintln!(
            "at {max_capacity} positions ({} MiB free): prompt 1 again, same tokens: {big_same}",
            free_big >> 20
        );
        drop(rb);
        pass &= capacity_fits && big_same && max_capacity >= TARGET_CAPACITY;
        out.push((
            "max_context",
            object(&[
                ("global_capacity", max_capacity.to_string()),
                ("prefill_step_at_max", a.prefill.to_string()),
                ("kv_global_q4_mib", num(mib(big_global))),
                ("bytes_per_position_measured", num(per_position)),
                (
                    "fixed_engine_and_graph_mib",
                    num(fixed / f64::from(1_u32 << 20)),
                ),
                ("headroom_mib", num(mib(HEADROOM))),
                ("free_mib_at_max", num(mib(free_big))),
                ("prompt_1_same_tokens_at_max", big_same.to_string()),
                (
                    "prompt_1_decode_tokens_per_s_at_max",
                    num(gb.decode_tok_s()),
                ),
                ("fits_262144", capacity_fits.to_string()),
                ("fits_400000", (max_capacity >= TARGET_CAPACITY).to_string()),
                (
                    "over_llama_cpp_262144",
                    num(max_capacity as f64 / LLAMA_CONTEXT as f64),
                ),
            ]),
        ));
        Ok((out, pass))
    }
}

#[cfg(target_os = "linux")]
fn parse(args: &[String]) -> Result<run::Args, String> {
    let mut a = run::Args {
        checkpoint: std::path::PathBuf::new(),
        ctx_size: 131_072,
        max_tokens: 0,
        prompt: None,
        think: None,
        splits: 4,
        global_splits: 16,
        suite: false,
        out: None,
        profile: 0,
        turbo: true,
        prefill: 256,
        prefill_check: false,
        global_kv: slipstone_engine::inkling2::engine::KvPrecision::Q4,
        dump_logits: None,
        draft_gguf: None,
        draft_len: 7,
        acceptance: false,
        spec_suite: false,
        spec_quick: false,
        spec_needles: false,
        draft_shortlist: slipstone_engine::inkling2::engine::dspark::DEFAULT_SHORTLIST,
        phase7: false,
        phase8: false,
        prefill_profile: false,
        phase6_prefill: false,
        phase7_attention: false,
        sync_staging: false,
        no_lane: false,
        tree_draft: false,
        linear_draft: false,
        tree: slipstone_engine::inkling2::engine::dspark::TreeSettings::default(),
    };
    let mut have_checkpoint = false;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        if flag == "--benchmark-suite" {
            a.suite = true;
            continue;
        }
        if flag == "--prefill-check" {
            a.prefill_check = true;
            continue;
        }
        if flag == "--acceptance" {
            a.acceptance = true;
            continue;
        }
        if flag == "--speculative-suite" {
            a.spec_suite = true;
            continue;
        }
        if flag == "--speculative-quick" {
            a.spec_suite = true;
            a.spec_quick = true;
            continue;
        }
        if flag == "--speculative-needles" {
            a.spec_suite = true;
            a.spec_needles = true;
            continue;
        }
        if flag == "--phase7-baseline" {
            a.phase7 = true;
            continue;
        }
        if flag == "--phase8-baseline" {
            a.phase8 = true;
            continue;
        }
        if flag == "--prefill-profile" {
            a.prefill_profile = true;
            continue;
        }
        if flag == "--phase6-prefill" {
            a.phase6_prefill = true;
            continue;
        }
        if flag == "--phase7-attention" {
            a.phase7_attention = true;
            continue;
        }
        if flag == "--sync-staging" {
            a.sync_staging = true;
            continue;
        }
        if flag == "--no-lane" {
            a.no_lane = true;
            continue;
        }
        if flag == "--linear-draft" {
            a.linear_draft = true;
            continue;
        }
        if flag == "--tree" {
            a.tree_draft = true;
            continue;
        }
        let value = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let count = |v: &str| -> Result<usize, String> {
            v.parse()
                .ok()
                .filter(|n| *n > 0)
                .ok_or_else(|| format!("{flag}: a positive number"))
        };
        match flag.as_str() {
            "--checkpoint" => {
                a.checkpoint = std::path::PathBuf::from(value);
                have_checkpoint = true;
            }
            "--ctx-size" => a.ctx_size = count(value)?,
            "--max-tokens" => a.max_tokens = count(value)?,
            "--prompt" => a.prompt = Some(value.clone()),
            "--think" => a.think = Some(value.clone()),
            "--splits" => a.splits = u32::try_from(count(value)?).map_err(|e| e.to_string())?,
            "--global-splits" => {
                a.global_splits = u32::try_from(count(value)?).map_err(|e| e.to_string())?;
            }
            "--out" => a.out = Some(value.clone()),
            "--dump-logits" => a.dump_logits = Some(value.clone()),
            "--draft-gguf" => a.draft_gguf = Some(std::path::PathBuf::from(value)),
            "--draft-len" => {
                a.draft_len = count(value)?;
                if a.draft_len > 7 {
                    return Err("--draft-len: 1 to 7".to_owned());
                }
            }
            "--profile" => a.profile = count(value)?,
            "--tree-ratio" => {
                a.tree.min_ratio = value
                    .parse::<f32>()
                    .ok()
                    .filter(|r| r.is_finite() && *r >= 0.0)
                    .ok_or_else(|| "--tree-ratio: a number at least 0".to_owned())?;
            }
            "--tree-depth" => {
                a.tree.max_split_depth = count(value)?;
                if a.tree.max_split_depth > 2 {
                    return Err("--tree-depth: 1 or 2".to_owned());
                }
            }
            "--draft-shortlist" => {
                a.draft_shortlist = value
                    .parse()
                    .ok()
                    .filter(|n| *n <= slipstone_engine::inkling2::MAX_SHORTLIST)
                    .ok_or_else(|| {
                        format!(
                            "--draft-shortlist: 0 to {}",
                            slipstone_engine::inkling2::MAX_SHORTLIST
                        )
                    })?;
            }
            "--global-kv" => {
                a.global_kv = match value.as_str() {
                    "q4" => slipstone_engine::inkling2::engine::KvPrecision::Q4,
                    "q8" => slipstone_engine::inkling2::engine::KvPrecision::Q8,
                    _ => return Err("--global-kv: q4 or q8".to_owned()),
                };
            }
            "--prefill" => {
                a.prefill = value
                    .parse()
                    .map_err(|_| "--prefill: a number of tokens".to_owned())?;
            }
            "--engine" => {
                a.turbo = match value.as_str() {
                    "turbo" => true,
                    "p5" => false,
                    _ => return Err("--engine: turbo or p5".to_owned()),
                };
            }
            _ => return Err(format!("unknown argument {flag}")),
        }
    }
    if !have_checkpoint {
        return Err("--checkpoint is required".to_owned());
    }
    // The suite's generations run long enough to finish their answers.
    if a.max_tokens == 0 {
        a.max_tokens = if a.suite || a.spec_suite { 1536 } else { 512 };
    }
    if !a.turbo {
        a.prefill = 0;
    }
    if a.acceptance && (a.draft_gguf.is_none() || !a.turbo || a.prefill == 0) {
        return Err("--acceptance needs --draft-gguf and the turbo engine's prefill".to_owned());
    }
    if a.spec_suite && (a.draft_gguf.is_none() || !a.turbo || a.prefill < 8 || a.suite) {
        return Err(
            "--speculative-suite needs --draft-gguf, the turbo engine's prefill (8 or more) and no --benchmark-suite"
                .to_owned(),
        );
    }
    if a.prompt.is_none()
        && !a.suite
        && !a.spec_suite
        && a.profile == 0
        && !a.prefill_check
        && !a.prefill_profile
        && !a.acceptance
    {
        a.prompt = Some("Hello! Who are you?".to_owned());
    }
    Ok(a)
}

/// `serve`'s command line: its own flags, the rest as the runner's.
/// `env_key` is `SLIPSTONE_API_KEY`'s value (`None` when unset).
#[cfg(target_os = "linux")]
fn parse_serve(
    args: &[String],
    env_key: Option<&std::ffi::OsStr>,
) -> Result<(run::Args, run::serve::ServeOpts), String> {
    use slipstone_engine::inkling2::serve as wire;

    let mut alias = None;
    let mut listen = "127.0.0.1:8080".to_owned();
    let mut max_output_tokens = 16_384;
    let mut stdin_shutdown = false;
    let mut max_queue = wire::DEFAULT_MAX_QUEUE;
    let mut queue_timeout = wire::DEFAULT_QUEUE_TIMEOUT;
    let mut max_sessions = 0_usize;
    let mut soft_reset_watermark = 0_usize;
    let mut soft_reset_keep_tail = 0_usize;
    let mut prefix_timing_floor_ms = 0_u64;
    let mut ram = slipstone_engine::inkling2::ram_cache::RamLimits::default();
    let mut mmproj = None;
    let mut structured = run::serve::Structured::Fast;
    let mut think_max_fraction: Option<String> = None;
    let mut think_reserve_tokens: Option<String> = None;
    let mut allow_remote = false;
    let mut api_key = None;
    let mut x402 = slipstone_engine::x402::X402CliBuilder::default();
    let mut embed = crate::embed_cli::EmbedCoHostBuilder::default();
    let mut rest = Vec::new();
    let mut ctx_given = false;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--stdin-shutdown" => stdin_shutdown = true,
            "--allow-remote" => allow_remote = true,
            "--max-queue" => {
                max_queue = wire::parse_max_queue(it.next().ok_or("--max-queue needs a value")?)?;
            }
            "--queue-timeout-s" => {
                queue_timeout =
                    wire::parse_queue_timeout(it.next().ok_or("--queue-timeout-s needs a value")?)?;
            }
            "--max-sessions" => {
                max_sessions =
                    wire::parse_max_sessions(it.next().ok_or("--max-sessions needs a value")?)?;
            }
            "--soft-reset-watermark" => {
                soft_reset_watermark = wire::parse_soft_reset_watermark(
                    it.next().ok_or("--soft-reset-watermark needs a value")?,
                )?;
            }
            "--soft-reset-keep-tail" => {
                soft_reset_keep_tail = wire::parse_soft_reset_keep_tail(
                    it.next().ok_or("--soft-reset-keep-tail needs a value")?,
                )?;
            }
            "--public-system-cache" => {
                return Err(
                    "serve: --public-system-cache is only supported on Bonsai models".to_owned(),
                );
            }
            "--prefix-timing-floor-ms" => {
                prefix_timing_floor_ms = wire::parse_prefix_timing_floor_ms(
                    it.next().ok_or("--prefix-timing-floor-ms needs a value")?,
                )?;
            }
            "--deterministic" => {
                return Err("serve: --deterministic is only supported on Bonsai models".to_owned());
            }
            "--api-key" => {
                let v = it.next().ok_or("--api-key needs a value")?;
                api_key = Some(slipstone_engine::inkling2::serve::api_key(v)?);
            }
            "--mmproj" => {
                let v = it.next().ok_or("--mmproj needs a value")?;
                mmproj = Some(std::path::PathBuf::from(v));
            }
            "--structured" => {
                let v = it.next().ok_or("--structured needs a value")?;
                structured = run::serve::Structured::parse(v)?;
            }
            "--think-max-fraction" => {
                let v = it.next().ok_or("--think-max-fraction needs a value")?;
                think_max_fraction = Some(v.clone());
            }
            "--think-reserve-tokens" => {
                let v = it.next().ok_or("--think-reserve-tokens needs a value")?;
                think_reserve_tokens = Some(v.clone());
            }
            "--linear-draft" | "--tree" => rest.push(flag.clone()),
            "--alias"
            | "--listen"
            | "--max-output-tokens"
            | "--ram-cache-slots"
            | "--ram-cache-mib" => {
                let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
                let positive = || {
                    v.parse::<usize>()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or(format!("{flag}: a positive number"))
                };
                match flag.as_str() {
                    "--alias" => alias = Some(v.clone()),
                    "--listen" => v.clone_into(&mut listen),
                    "--ram-cache-slots" => ram.max_slots = positive()?,
                    "--ram-cache-mib" => {
                        ram.max_bytes = positive()?
                            .checked_mul(1 << 20)
                            .ok_or("--ram-cache-mib: too large")?;
                    }
                    _ => {
                        max_output_tokens = v
                            .parse()
                            .ok()
                            .filter(|n| *n > 0)
                            .ok_or("--max-output-tokens: a positive number")?;
                    }
                }
            }
            "--checkpoint" | "--draft-gguf" | "--draft-len" | "--ctx-size" | "--prefill"
            | "--draft-shortlist" | "--splits" | "--global-splits" | "--out" | "--tree-ratio"
            | "--tree-depth" => {
                ctx_given |= flag == "--ctx-size";
                let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
                rest.extend([flag.clone(), v.clone()]);
            }
            _ => {
                let mut next = || {
                    it.next()
                        .cloned()
                        .ok_or_else(|| format!("{flag} needs a value"))
                };
                if !x402.take_flag(flag.as_str(), &mut next)?
                    && !embed.take_flag(flag.as_str(), &mut next)?
                {
                    return Err(format!("serve: unknown argument {flag}"));
                }
            }
        }
    }
    if !ctx_given {
        rest.extend(["--ctx-size".to_owned(), "262144".to_owned()]);
    }
    let mut a = parse(&rest)?;
    a.prompt = None;
    if a.prefill < 8 {
        return Err("serve: --prefill of 8 or more (the batched prefill)".to_owned());
    }
    let alias = alias
        .filter(|s| !s.is_empty() && s.len() <= 128)
        .ok_or("serve: --alias is required")?;
    let listen = slipstone_engine::inkling2::serve::listen_address(&listen, allow_remote)?;
    let api_key = slipstone_engine::inkling2::serve::resolve_api_key(api_key, env_key)?;
    slipstone_engine::inkling2::serve::remote_needs_key(listen, api_key.as_deref())?;
    let think_budget = slipstone_engine::inkling2::serve::resolve_think_budget(
        think_max_fraction.as_deref(),
        think_reserve_tokens.as_deref(),
    )?;
    wire::validate_soft_reset(
        soft_reset_watermark,
        soft_reset_keep_tail,
        a.ctx_size,
        max_sessions,
        false,
    )?;
    let x402 = x402.build_from_env()?;
    let embed = embed.build()?;
    Ok((
        a,
        run::serve::ServeOpts {
            alias,
            listen,
            max_output_tokens,
            stdin_shutdown,
            max_queue,
            queue_timeout,
            max_sessions,
            soft_reset_watermark,
            soft_reset_keep_tail,
            prefix_timing_floor_ms,
            ram,
            mmproj,
            structured,
            think_budget,
            api_key,
            x402,
            embed,
        },
    ))
}

/// `check`'s command line.
#[cfg(target_os = "linux")]
fn parse_check(args: &[String]) -> Result<(run::serve::CheckOpts, Option<String>), String> {
    let mut listen = "127.0.0.1:8080".to_owned();
    let mut alias = None;
    let mut checkpoint = None;
    let mut needle_tokens = 32_768;
    let mut vision = false;
    let mut out = None;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        if flag == "--check-vision" {
            vision = true;
            continue;
        }
        let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--listen" => v.clone_into(&mut listen),
            "--alias" => alias = Some(v.clone()),
            "--checkpoint" => checkpoint = Some(std::path::PathBuf::from(v)),
            "--needle-tokens" => {
                needle_tokens = v
                    .parse()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or("--needle-tokens: a positive number")?;
            }
            "--out" => out = Some(v.clone()),
            _ => return Err(format!("unknown argument {flag}")),
        }
    }
    Ok((
        run::serve::CheckOpts {
            listen: slipstone_engine::inkling2::serve::loopback_listen(&listen)?,
            alias: alias.ok_or("--alias is required")?,
            checkpoint,
            needle_tokens,
            vision,
        },
        out,
    ))
}

/// Print a report (and write it to `out`); the exit code for `pass`.
#[cfg(target_os = "linux")]
fn report(
    result: Result<(String, bool), slipstone_engine::Refusal>,
    out: Option<&str>,
) -> ExitCode {
    crate::report::emit(result, out)
}

/// `SLIPSTONE_API_KEY`'s value, `None` when unset (an empty or invalid
/// value is refused by the serve parsers, never read as unset).
fn api_key_env() -> Option<std::ffi::OsString> {
    std::env::var_os(slipstone_engine::inkling2::serve::API_KEY_ENV)
}

/// A refused command line: the reason and the command's usage.
fn usage(command: &str, e: &str, usage: &str) -> ExitCode {
    eprintln!("slipstone {command}: {e}\nusage: {usage}");
    ExitCode::from(2)
}

const USAGE_SERVE: &str = "slipstone serve --model <dir> [--bind 127.0.0.1:8080] [--allow-remote] [--api-key <key>] [--alias inkling-2-mini] [--ctx-size 262144] [--max-output-tokens 16384] [--draft-gguf <gguf>] [--draft-len N] [--tree [--tree-ratio R] [--tree-depth D]] [--linear-draft] [--prefill 256] [--ram-cache-slots 16] [--ram-cache-mib 2048] [--mmproj <gguf>] [--structured fast|reference|ab] [--think-max-fraction F] [--think-reserve-tokens N] [--max-queue 8] [--queue-timeout-s 60] [--max-sessions 0] [--soft-reset-watermark 0] [--soft-reset-keep-tail 0] [--x402-facilitator <url> --x402-network <id> --x402-asset <addr> --x402-pay-to <addr> [--x402-asset-name <name>] [--x402-asset-version <ver>] [--x402-amount N] [--x402-amount-per-1k-tokens N] [--x402-scheme exact] [--x402-timeout-s 5] [--x402-settle-timeout-s 30] [--x402-max-timeout-s 120]] [--stdin-shutdown]";
const USAGE_BONSAI_SERVE: &str = "slipstone serve --model <gguf> [--bind 127.0.0.1:8080] [--allow-remote] [--api-key <key>] [--alias bonsai-2.5-27b] [--ctx-size 262144] [--max-output-tokens 24576] [--draft-len 7] [--draft-adapt|--no-draft-adapt] [--prefill-batch 256] [--thinking-cap 14336] [--sample] [--sampled-draft] [--presence-penalty 0] [--seed N] [--system-suffix \"...\"] [--prefix-slots 4] [--prefix-ram-mib 2048] [--prefix-codec none|lossless|balanced|compact] [--snapshot-dir <dir>] [--snapshot-dir-mib 4096] [--max-queue 8] [--queue-timeout-s 60] [--max-sessions 0] [--soft-reset-watermark 0] [--soft-reset-keep-tail 0] [--x402-facilitator <url> --x402-network <id> --x402-asset <addr> --x402-pay-to <addr> [--x402-asset-name <name>] [--x402-asset-version <ver>] [--x402-amount N] [--x402-amount-per-1k-tokens N] [--x402-scheme exact] [--x402-timeout-s 5] [--x402-settle-timeout-s 30] [--x402-max-timeout-s 120]] [--stdin-shutdown]";
const USAGE_BONSAI_BENCH: &str = "slipstone bench --model <gguf> [--ctx-size 262144] [--max-tokens 64] [--draft-len 4] [--sample] [--seed 1] [--prefix-check] [--out <json>]";
const USAGE_BONSAI_RUN: &str = "slipstone run --model <gguf> --prompt \"...\" [--system \"...\"] [--think none|low|medium|high|xhigh] [--max-tokens 8192] [--ctx-size 32768] [--thinking-cap 14336] [--sample] [--seed N]";
const USAGE_RUN: &str = "slipstone run --model <dir> [--prompt \"...\"] [--max-tokens N] [--think LEVEL] [--ctx-size N] [--out <json>]  |  slipstone bench --model <dir> [--draft-gguf <gguf> [--draft-len 1..7] [--tree [--tree-ratio R] [--tree-depth 1..2]] [--linear-draft] [--acceptance] [--speculative-suite]] [--out <json>]";

/// The CUDA runner: `args` are its own arguments (no program name), the
/// first naming the mode (`serve`, `serve-check`, `bonsai-run`,
/// `bonsai-serve`, `bonsai-check`) or, for the Inkling runner, a flag.
pub(crate) fn main(args: &[String]) -> ExitCode {
    let rest = args.get(1..).unwrap_or_default();
    match args.first().map(String::as_str) {
        Some("--expect-loader-refusal") => ExitCode::from(run::expect_refusal()),
        Some("serve") => match parse_serve(rest, api_key_env().as_deref()) {
            Ok((a, o)) => report(run::serve::serve(&a, &o), a.out.as_deref()),
            Err(e) => usage("serve", &e, USAGE_SERVE),
        },
        Some("serve-check") => match parse_check(rest) {
            Ok((o, out)) => report(run::serve::check(&o), out.as_deref()),
            Err(e) => usage(
                "check",
                &e,
                "slipstone check --model <dir> [--bind 127.0.0.1:8080] [--alias inkling-2-mini] [--needle-tokens 32768] [--check-vision] [--out <json>]",
            ),
        },
        Some("bonsai-run") => match run::bonsai::parse_run(rest) {
            Ok(o) => match run::bonsai::run(&o) {
                Ok(_) => ExitCode::SUCCESS,
                Err(refusal) => {
                    eprintln!("slipstone: refused: {refusal}");
                    ExitCode::from(2)
                }
            },
            Err(e) => usage("run", &e, USAGE_BONSAI_RUN),
        },
        Some("bonsai-check") => {
            let (rest, out) = take_out(rest);
            match out.and_then(|out| run::bonsai::parse_check(&rest).map(|o| (o, out))) {
                Ok((o, out)) => report(run::bonsai::check(&o), out.as_deref()),
                Err(e) => usage("bench", &e, USAGE_BONSAI_BENCH),
            }
        }
        Some("bonsai-serve") => match run::bonsai::parse_serve(rest, api_key_env().as_deref()) {
            Ok(o) => report(run::bonsai::serve(&o), None),
            Err(e) => usage("serve", &e, USAGE_BONSAI_SERVE),
        },
        _ => inkling(args),
    }
}

/// `args` without `--out <path>`, and the path.
fn take_out(args: &[String]) -> (Vec<String>, Result<Option<String>, String>) {
    let mut rest = Vec::with_capacity(args.len());
    let mut out = Ok(None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--out" {
            out = it
                .next()
                .cloned()
                .map(Some)
                .ok_or_else(|| "--out needs a value".to_owned());
        } else {
            rest.push(a.clone());
        }
    }
    (rest, out)
}

/// The Inkling runner: one prompt, or a suite (`bench`).
fn inkling(args: &[String]) -> ExitCode {
    let a = match parse(args) {
        Ok(a) => a,
        Err(e) => return usage("run", &e, USAGE_RUN),
    };
    match run::run(&a) {
        Ok((json, pass)) => {
            if let Some(path) = &a.out
                && let Err(e) = std::fs::write(path, format!("{json}\n"))
            {
                eprintln!("slipstone: --out {path}: {e}");
                return ExitCode::from(2);
            }
            if a.suite || a.spec_suite {
                print!("{}", crate::report::markdown(&json));
                eprintln!("result: {}", if pass { "PASS" } else { "FAIL" });
                if !pass {
                    return ExitCode::from(1);
                }
            }
            ExitCode::SUCCESS
        }
        Err(refusal) => {
            eprintln!("slipstone: refused: {refusal}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test assertions")]
mod tests {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt as _;

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_owned()).collect()
    }

    /// Inkling's and Bonsai's serve parsers, giving the key and the
    /// address each settled on.
    fn both(args: &[&str], env: Option<&OsStr>) -> [Result<(String, Option<String>), String>; 2] {
        let mut inkling = strings(&["--checkpoint", "ck"]);
        inkling.extend(strings(args));
        let mut bonsai = strings(&["--gguf", "m.gguf"]);
        bonsai.extend(strings(args));
        [
            super::parse_serve(&inkling, env).map(|(_, o)| (o.listen.to_string(), o.api_key)),
            super::run::bonsai::parse_serve(&bonsai, env)
                .map(|o| (o.listen.to_string(), o.api_key)),
        ]
    }

    #[test]
    fn both_cuda_serve_parsers_validate_queue_settings() {
        let opts = [
            "--alias",
            "m",
            "--max-queue",
            "0",
            "--queue-timeout-s",
            "17",
            "--max-sessions",
            "16",
        ];
        let mut inkling = strings(&["--checkpoint", "ck"]);
        inkling.extend(strings(&opts));
        let mut bonsai = strings(&["--gguf", "m.gguf"]);
        bonsai.extend(strings(&opts));
        let (_, inkling) = super::parse_serve(&inkling, None).unwrap();
        let bonsai = super::run::bonsai::parse_serve(&bonsai, None).unwrap();
        assert_eq!(
            (
                inkling.max_queue,
                inkling.queue_timeout.as_secs(),
                inkling.max_sessions,
            ),
            (0, 17, 16)
        );
        assert_eq!(
            (
                bonsai.max_queue,
                bonsai.queue_timeout.as_secs(),
                bonsai.max_sessions,
            ),
            (0, 17, 16)
        );
        for (flag, value) in [
            ("--max-queue", "-1"),
            ("--max-queue", "33"),
            ("--queue-timeout-s", "0"),
            ("--queue-timeout-s", "1.5"),
            ("--max-sessions", "-1"),
            ("--max-sessions", "257"),
            ("--soft-reset-watermark", "-1"),
            ("--soft-reset-keep-tail", "-1"),
        ] {
            for result in both(&["--alias", "m", flag, value], None) {
                assert!(result.unwrap_err().contains(flag));
            }
        }
        // Soft reset flags fail closed when max-sessions is 0 or keep-tail >= watermark.
        for result in both(&["--alias", "m", "--soft-reset-watermark", "4096"], None) {
            assert!(result.unwrap_err().contains("--max-sessions"));
        }
        for result in both(
            &[
                "--alias",
                "m",
                "--max-sessions",
                "4",
                "--soft-reset-watermark",
                "4096",
                "--soft-reset-keep-tail",
                "4096",
            ],
            None,
        ) {
            assert!(result.unwrap_err().contains("--soft-reset-keep-tail"));
        }
        // Valid soft-reset combination succeeds on both CUDA serve parsers.
        for result in both(
            &[
                "--alias",
                "m",
                "--max-sessions",
                "4",
                "--soft-reset-watermark",
                "8192",
                "--soft-reset-keep-tail",
                "4096",
            ],
            None,
        ) {
            assert!(result.is_ok());
        }
    }

    #[test]
    fn serve_keys_come_from_parsed_options_and_remote_binds_need_one() {
        let local = "127.0.0.1:8080".to_owned();
        let flag_key = "sk-test-flag-key-01";
        let env_key = "sk-test-env-key-001";
        let key = |k: &str| Ok((local.clone(), Some(k.to_owned())));
        for r in both(&["--alias", "m", "--api-key", flag_key], None) {
            assert_eq!(r, key(flag_key));
        }
        for r in both(&["--alias", "m"], Some(OsStr::new(env_key))) {
            assert_eq!(r, key(env_key));
        }
        // The flag wins over the environment.
        for r in both(
            &["--alias", "m", "--api-key", flag_key],
            Some(OsStr::new(env_key)),
        ) {
            assert_eq!(r, key(flag_key));
        }
        // An option's value that spells `--api-key` is that option's
        // value, not the flag: the environment's key still applies.
        for r in both(&["--alias", "--api-key"], Some(OsStr::new(env_key))) {
            assert_eq!(r, key(env_key));
        }
        // A set but empty, non-Unicode, short or unprintable variable is refused,
        // never read as unset, even beside a flag.
        for env in [&b""[..], b"\xff\xfe", b"two words", b"too-short"] {
            for r in both(&["--alias", "m"], Some(OsStr::from_bytes(env))) {
                let e = r.unwrap_err();
                assert!(e.contains("SLIPSTONE_API_KEY"), "{env:?}: {e}");
            }
            for r in both(
                &["--alias", "m", "--api-key", flag_key],
                Some(OsStr::from_bytes(env)),
            ) {
                assert!(r.is_err(), "{env:?}");
            }
        }
        // A non-loopback address needs a key; loopback does not.
        for r in both(
            &["--alias", "m", "--listen", "0.0.0.0:8080", "--allow-remote"],
            None,
        ) {
            let e = r.unwrap_err();
            assert!(e.contains("needs --api-key"), "{e}");
        }
        for r in both(
            &[
                "--alias",
                "m",
                "--listen",
                "0.0.0.0:8080",
                "--allow-remote",
                "--api-key",
                flag_key,
            ],
            None,
        ) {
            assert_eq!(
                r,
                Ok(("0.0.0.0:8080".to_owned(), Some(flag_key.to_owned())))
            );
        }
        for r in both(
            &["--alias", "m", "--listen", "[::]:8080", "--allow-remote"],
            Some(OsStr::new(env_key)),
        ) {
            assert_eq!(r, Ok(("[::]:8080".to_owned(), Some(env_key.to_owned()))));
        }
        for r in both(
            &[
                "--alias",
                "m",
                "--listen",
                "127.0.0.1:9000",
                "--allow-remote",
            ],
            None,
        ) {
            assert_eq!(r, Ok(("127.0.0.1:9000".to_owned(), None)));
        }
    }

    #[test]
    fn documented_serve_commands_parse() {
        let s = |v: &[&str]| -> Vec<String> { v.iter().map(|x| (*x).to_owned()).collect() };
        // Documented Inkling CUDA 16 GB quickstart (with optional drafter + mmproj).
        assert!(
            super::parse_serve(
                &s(&[
                    "--checkpoint",
                    "/tmp/inkling",
                    "--alias",
                    "inkling-2-mini",
                    "--ctx-size",
                    "196608",
                    "--draft-gguf",
                    "/tmp/dspark.gguf",
                    "--mmproj",
                    "/tmp/mmproj.gguf",
                ]),
                None,
            )
            .is_ok()
        );
        // Documented Bonsai CUDA 16 GB quickstart (with sampled MTP + prefix cache + .slipsnap).
        let bonsai_ok = super::run::bonsai::parse_serve(
            &s(&[
                "--gguf",
                "/tmp/bonsai.gguf",
                "--alias",
                "bonsai-2.5-27b",
                "--sample",
                "--sampled-draft",
                "--prefix-slots",
                "4",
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
            bonsai_ok.serve.prefix_codec,
            slipstone_engine::snapshot::SnapshotCodec::Balanced
        );
        assert_eq!(
            bonsai_ok.serve.snapshot_dir.as_deref(),
            Some(std::path::Path::new("/tmp/slipstone-snaps"))
        );
        assert_eq!(bonsai_ok.serve.snapshot_dir_mib, 1024);
        assert!(
            super::run::bonsai::parse_serve(
                &s(&[
                    "--gguf",
                    "/tmp/bonsai.gguf",
                    "--alias",
                    "bonsai-2.5-27b",
                    "--prefix-codec",
                    "invalid",
                ]),
                None,
            )
            .is_err()
        );
        assert!(bonsai_ok.x402.is_none());
        // Optional x402 v2 flags parse cleanly on both CUDA Inkling and CUDA Bonsai,
        // and reject remote facilitator URLs.
        let (_, inkling_x402) = super::parse_serve(
            &s(&[
                "--checkpoint",
                "/tmp/inkling",
                "--alias",
                "inkling-2-mini",
                "--x402-facilitator",
                "http://127.0.0.1:4020/v2",
                "--x402-network",
                "eip155:8453",
                "--x402-asset",
                "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
                "--x402-pay-to",
                "0x1111111111111111111111111111111111111111",
                "--x402-amount",
                "500",
            ]),
            None,
        )
        .unwrap();
        let ix = inkling_x402.x402.unwrap();
        assert_eq!(ix.amount, 500);
        assert_eq!(ix.facilitator_base_path, "/v2");

        let bonsai_x402 = super::run::bonsai::parse_serve(
            &s(&[
                "--gguf",
                "/tmp/bonsai.gguf",
                "--alias",
                "bonsai-2.5-27b",
                "--x402-facilitator",
                "http://[::1]:4020",
                "--x402-network",
                "eip155:8453",
                "--x402-asset",
                "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
                "--x402-pay-to",
                "0x1111111111111111111111111111111111111111",
                "--x402-amount-per-1k-tokens",
                "250",
            ]),
            None,
        )
        .unwrap();
        assert_eq!(
            bonsai_x402
                .x402
                .as_ref()
                .unwrap()
                .required_amount(1000)
                .unwrap(),
            250
        );
        assert!(
            super::run::bonsai::parse_serve(
                &s(&[
                    "--gguf",
                    "/tmp/bonsai.gguf",
                    "--alias",
                    "bonsai-2.5-27b",
                    "--x402-facilitator",
                    "https://facilitator.example.com",
                    "--x402-network",
                    "eip155:8453",
                    "--x402-asset",
                    "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
                    "--x402-pay-to",
                    "0x1111111111111111111111111111111111111111",
                    "--x402-amount",
                    "500",
                ]),
                None,
            )
            .is_err()
        );
        // --reasoning-effort is an HTTP request field, not a serve CLI flag.
        assert!(
            super::parse_serve(
                &s(&[
                    "--checkpoint",
                    "/tmp/inkling",
                    "--alias",
                    "inkling-2-mini",
                    "--reasoning-effort",
                    "low",
                ]),
                None,
            )
            .is_err()
        );
    }
}
