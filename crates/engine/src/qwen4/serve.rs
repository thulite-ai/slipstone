//! Unified OpenAI HTTP serving [`Model`] adapter for **`Qwen4-35B-A3B`** and
//! **`Thulite 35B-A3B`** (`general.architecture = "qwen4exp"`) across both
//! NVIDIA CUDA PTX and Apple Silicon Metal 4 MSL.
//!
//! Plugs directly into [`crate::inkling2::serve::serve_shared_with_embedder`],
//! providing:
//! - `/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/v1/stats`, `/health`
//! - Prefix-preserving `Qwen4` ChatML rendering with untrusted-text special-token
//!   isolation (`BonsaiTokenizer::encode_segments`)
//! - `<think>...</think>` reasoning split & thinking budget cap
//! - XML `<tool_call><function=...>` tool declarations & responses
//! - Exact `f64` `logprobs` / `top_logprobs`, host sampling, and JSON-schema `AnswerGuide`
//! - `Vosti` / `SamePath` `--deterministic` execution mode
//! - `<1 ms` hot-swap `0700` QSA LoRA adapters (`X-Slipstone-Adapter`, `--adapter-dir`)
//! - `/v1/responses` `store: true` / `previous_response_id` token-ID session resumption
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::missing_errors_doc,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "chat template rendering and streaming decode over bounded token slices"
)]

use std::path::PathBuf;
use std::time::Instant;

use slipstone_text::api::ThinkBudgetFrame;
use slipstone_text::renderers::PromptSegment;
use slipstone_text::think_budget::ThinkBudgetConfig;

use super::config::Qwen4Config;
use crate::Refusal;
use crate::gdn::bonsai_sample::SampleParams;
use crate::gdn::bonsai_serve::{
    BonsaiServeOpts, join_segments, render_delta_segments_with, render_system_segments,
    render_turn_segments,
};
use crate::gdn::bonsai_tok::BonsaiTokenizer;
use crate::inkling2::schema::AnswerGuide;
use crate::inkling2::serve::{
    Generated, HttpError, Model, PromptDialect, StreamSinkEvent, Turn,
};
use crate::lora::{LoraAdapter, LoraAdapterStore, validate_adapter_selector};
use crate::sampling::{
    History, SamplingOptions, compute_token_logprob, sample_guided_scores,
};

/// Serving configuration options for [`Qwen4ServeModel`].
#[derive(Clone, Debug)]
pub struct Qwen4ServeOpts {
    /// Optional thinking token cap (e.g. `Some(14336)`).
    pub thinking_cap: Option<usize>,
    /// `Vosti` / `SamePath` deterministic execution mode.
    pub deterministic: bool,
    /// Optional default sampling parameters (`None` = greedy).
    pub sample: Option<SampleParams>,
    /// Server-default OpenAI `presence_penalty` (`-2.0..=2.0`, default `0.0`).
    pub presence_penalty: f32,
    /// Optional fixed RNG seed for sampled requests.
    pub seed: Option<u64>,
    /// Base GGUF SHA-256 fingerprint for `X-Slipstone-Base-Digest`.
    pub base_digest: Option<[u8; 32]>,
    /// Total GPU VRAM / unified memory bytes reported to `/v1/stats`.
    pub total_gpu_bytes: u64,
    /// Optional `0700` content-addressed directory of hot-swap QSA LoRA adapters (`--adapter-dir`).
    pub adapter_dir: Option<PathBuf>,
    /// Maximum resident LoRA adapters cached in RAM (`--max-adapters`, default `8`).
    pub max_adapters: usize,
}

impl Default for Qwen4ServeOpts {
    fn default() -> Self {
        Self {
            thinking_cap: Some(14_336),
            deterministic: false,
            sample: None,
            presence_penalty: 0.0,
            seed: None,
            base_digest: None,
            total_gpu_bytes: 0,
            adapter_dir: None,
            max_adapters: crate::lora::DEFAULT_MAX_ADAPTERS,
        }
    }
}

/// Platform-neutral backend trait implemented by CUDA and Metal 4 Qwen4 engines.
pub trait Qwen4Backend {
    /// Validated model configuration.
    fn config(&self) -> &Qwen4Config;
    /// Qwen4 BPE tokenizer (`ignore_merges = true`).
    fn tokenizer(&self) -> &BonsaiTokenizer;
    /// Configured maximum context window.
    fn ctx_cap(&self) -> usize;
    /// Current sequence position.
    fn pos(&self) -> usize;
    /// GPU VRAM / unified memory used by model weights & state in bytes.
    fn used_gpu_bytes(&self) -> u64;
    /// Whether embedded `blk.40` native MTP weights are loaded.
    fn has_mtp(&self) -> bool;
    /// Reset all recurrent, PLE conv, KV, and QSA indexer caches.
    fn reset(&mut self) -> Result<(), Refusal>;
    /// Execute one forward token step, returning `(argmax_token_id, optional_logits)`.
    fn step_token(
        &mut self,
        token_id: u32,
        need_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), Refusal>;
    /// Bind a validated `SLIPSTONE-LORA-SEAM` adapter onto QSA layers.
    fn install_lora_adapter(&mut self, adapter: &LoraAdapter) -> Result<(), Refusal>;
    /// Clear active QSA LoRA adapters (physically zeroizing device buffers).
    fn clear_lora(&mut self);
}

/// NVIDIA CUDA PTX [`Qwen4Backend`] wrapper.
#[cfg(target_os = "linux")]
pub struct Qwen4CudaBackend {
    /// Loaded CUDA engine.
    pub engine: super::cuda::Qwen4CudaEngine,
    /// Qwen4 tokenizer.
    pub tokenizer: BonsaiTokenizer,
}

#[cfg(target_os = "linux")]
impl std::fmt::Debug for Qwen4CudaBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4CudaBackend")
            .field("engine", &self.engine)
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "linux")]
impl Qwen4Backend for Qwen4CudaBackend {
    fn config(&self) -> &Qwen4Config {
        self.engine.config()
    }
    fn tokenizer(&self) -> &BonsaiTokenizer {
        &self.tokenizer
    }
    fn ctx_cap(&self) -> usize {
        self.engine.ctx_limit()
    }
    fn pos(&self) -> usize {
        self.engine.pos()
    }
    fn used_gpu_bytes(&self) -> u64 {
        self.engine.used_vram_bytes()
    }
    fn has_mtp(&self) -> bool {
        self.engine.has_mtp()
    }
    fn reset(&mut self) -> Result<(), Refusal> {
        self.engine.reset()
    }
    fn step_token(
        &mut self,
        token_id: u32,
        need_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), Refusal> {
        self.engine.step_token(token_id, need_logits)
    }
    fn install_lora_adapter(&mut self, adapter: &LoraAdapter) -> Result<(), Refusal> {
        self.engine.install_lora_adapter(adapter)
    }
    fn clear_lora(&mut self) {
        self.engine.clear_lora();
    }
}

/// Apple Silicon Metal 4 MSL [`Qwen4Backend`] wrapper.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub struct Qwen4MetalBackend {
    /// Loaded Metal 4 engine.
    pub engine: super::metal::Qwen4MetalEngine,
    /// Qwen4 tokenizer.
    pub tokenizer: BonsaiTokenizer,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl std::fmt::Debug for Qwen4MetalBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4MetalBackend")
            .field("engine", &self.engine)
            .finish_non_exhaustive()
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Qwen4Backend for Qwen4MetalBackend {
    fn config(&self) -> &Qwen4Config {
        self.engine.config()
    }
    fn tokenizer(&self) -> &BonsaiTokenizer {
        &self.tokenizer
    }
    fn ctx_cap(&self) -> usize {
        self.engine.ctx_limit()
    }
    fn pos(&self) -> usize {
        self.engine.pos()
    }
    fn used_gpu_bytes(&self) -> u64 {
        self.engine.used_vram_bytes()
    }
    fn has_mtp(&self) -> bool {
        self.engine.has_mtp()
    }
    fn reset(&mut self) -> Result<(), Refusal> {
        self.engine.reset()
    }
    fn step_token(
        &mut self,
        token_id: u32,
        need_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), Refusal> {
        self.engine.step_token(token_id, need_logits)
    }
    fn install_lora_adapter(&mut self, adapter: &LoraAdapter) -> Result<(), Refusal> {
        self.engine.install_lora_adapter(adapter)
    }
    fn clear_lora(&mut self) {
        self.engine.clear_lora();
    }
}

fn http_err(status: u16, code: &'static str, msg: impl Into<String>) -> HttpError {
    HttpError {
        status,
        code,
        message: msg.into(),
    }
}

/// Exact prefix length when `prefix` is a verbatim prefix of `full`.
fn exact_prefix_len(prefix: &[u32], full: &[u32]) -> Option<usize> {
    if prefix.len() <= full.len() && full.starts_with(prefix) {
        Some(prefix.len())
    } else {
        None
    }
}

/// Unified HTTP serving [`Model`] over any [`Qwen4Backend`].
pub struct Qwen4ServeModel<B: Qwen4Backend> {
    backend: B,
    opts: Qwen4ServeOpts,
    render_opts: BonsaiServeOpts,
    vocab_pieces: Vec<Vec<u8>>,
    sampling: SamplingOptions,
    deterministic: bool,
    logprobs_top_k: Option<usize>,
    request_counter: u64,
    last_generated: Vec<u32>,
    last_generated_valid: bool,
    adapter_store: Option<LoraAdapterStore>,
    active_adapter: Option<(String, [u8; 32])>,
}

impl<B: Qwen4Backend> std::fmt::Debug for Qwen4ServeModel<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4ServeModel")
            .field("ctx_cap", &self.backend.ctx_cap())
            .field("pos", &self.backend.pos())
            .field("deterministic", &self.deterministic)
            .finish_non_exhaustive()
    }
}

impl<B: Qwen4Backend> Qwen4ServeModel<B> {
    /// Construct a new serving model wrapping `backend`.
    ///
    /// # Errors
    /// Returns an error string if `--adapter-dir` is configured but fails `0700`
    /// ownership/permission checks.
    pub fn new(backend: B, opts: Qwen4ServeOpts) -> Result<Self, String> {
        let adapter_store = match &opts.adapter_dir {
            Some(dir) => Some(LoraAdapterStore::open(dir.clone(), opts.max_adapters)?),
            None => None,
        };
        let render_opts = BonsaiServeOpts {
            thinking_cap: opts.thinking_cap,
            sample: opts.sample,
            presence_penalty: opts.presence_penalty,
            seed: opts.seed,
            deterministic: opts.deterministic,
            effort_note: false,
            ..BonsaiServeOpts::default()
        };
        let deterministic = opts.deterministic;
        let vocab_len = backend.config().vocab_size;
        let tok = backend.tokenizer();
        let vocab_pieces: Vec<Vec<u8>> = (0..vocab_len)
            .map(|id| {
                let tid = id as u32;
                if tok.is_special_id(tid) {
                    Vec::new()
                } else {
                    tok.decode_bytes(&[tid])
                }
            })
            .collect();
        Ok(Self {
            backend,
            opts,
            render_opts,
            vocab_pieces,
            sampling: SamplingOptions::default(),
            deterministic,
            logprobs_top_k: None,
            request_counter: 0,
            last_generated: Vec::new(),
            last_generated_valid: false,
            adapter_store,
            active_adapter: None,
        })
    }

    fn is_stop_token(&self, id: u32) -> bool {
        let sp = &self.backend.tokenizer().special;
        id == sp.im_end || id == sp.endoftext
    }

    fn resolve_seed(&mut self) -> u64 {
        self.request_counter = self.request_counter.wrapping_add(1);
        if self.deterministic {
            self.opts.seed.unwrap_or(0)
        } else {
            self.opts.seed.unwrap_or_else(|| {
                0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(self.request_counter)
            })
        }
    }

    fn emit_token_event(
        &self,
        tok_id: u32,
        logits: Option<&[f32]>,
        sink: &mut dyn FnMut(StreamSinkEvent<'_>) -> bool,
    ) -> bool {
        let tok = self.backend.tokenizer();
        let is_special = Some(tok.is_special_id(tok_id));
        let bytes = tok.decode_bytes(&[tok_id]);
        if let Some(top_k) = self.logprobs_top_k
            && let Some(ls) = logits
        {
            let lp = compute_token_logprob(ls, tok_id, top_k, |id| tok.decode_bytes(&[id]));
            return sink(StreamSinkEvent::TokenLogprob(&bytes, is_special, &lp));
        }
        sink(StreamSinkEvent::Token(&bytes, is_special))
    }
}

impl<B: Qwen4Backend> Model for Qwen4ServeModel<B> {
    fn dialect(&self) -> PromptDialect {
        PromptDialect::Qwen35
    }

    fn render_turn(&self, turn: &Turn) -> Result<String, HttpError> {
        let (segs, _) = render_turn_segments(&self.render_opts, turn);
        Ok(join_segments(&segs))
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.backend.tokenizer().encode(text))
    }

    fn tokenize_turn(&self, turn: &Turn, _rendered: &str) -> Result<Vec<u32>, String> {
        let (segs, _) = render_turn_segments(&self.render_opts, turn);
        Ok(self.backend.tokenizer().encode_segments(&segs))
    }

    fn system_prefix_len(&self, turn: &Turn, prompt_tokens: &[u32]) -> Option<usize> {
        let (sys_segs, _, _) = render_system_segments(&self.render_opts, turn);
        if sys_segs.is_empty() {
            return None;
        }
        let sys_toks = self.backend.tokenizer().encode_segments(&sys_segs);
        if sys_toks.len() < 16 {
            return None;
        }
        exact_prefix_len(&sys_toks, prompt_tokens)
    }

    fn session_prefix_len(&self, turn: &Turn, prompt_tokens: &[u32]) -> Option<usize> {
        let (sys_segs, _, _) = render_system_segments(&self.render_opts, turn);
        if sys_segs.is_empty() {
            return Some(0);
        }
        let sys_toks = self.backend.tokenizer().encode_segments(&sys_segs);
        exact_prefix_len(&sys_toks, prompt_tokens)
    }

    fn supports_adapters(&self) -> bool {
        self.adapter_store.is_some()
    }

    fn base_digest(&self) -> Option<[u8; 32]> {
        self.opts.base_digest
    }

    fn resolve_adapter(&mut self, selector: Option<&str>) -> Result<Option<[u8; 32]>, HttpError> {
        let Some(sel) = selector else {
            if self.active_adapter.is_some() {
                self.backend.clear_lora();
                self.active_adapter = None;
            }
            return Ok(None);
        };
        if !validate_adapter_selector(sel) {
            return Err(http_err(
                400,
                "invalid_adapter",
                format!("invalid X-Slipstone-Adapter selector {sel:?}"),
            ));
        }
        if let Some((ref cur_name, cur_dig)) = self.active_adapter
            && cur_name == sel
        {
            return Ok(Some(cur_dig));
        }
        let Some(store) = self.adapter_store.as_mut() else {
            return Err(http_err(
                501,
                "adapter_unsupported",
                "server started without --adapter-dir",
            ));
        };
        let adapter = store.resolve(sel).map_err(|e| {
            if e.contains("not found") || e.contains("no such") {
                http_err(404, "adapter_not_found", e)
            } else {
                http_err(400, "invalid_adapter", e)
            }
        })?;
        let digest = adapter.digest;
        self.backend
            .install_lora_adapter(adapter)
            .map_err(|e| http_err(400, "incompatible_adapter", format!("{e}")))?;
        self.active_adapter = Some((sel.to_owned(), digest));
        Ok(Some(digest))
    }

    fn loaded_adapters(&self) -> usize {
        self.adapter_store
            .as_ref()
            .map_or(0, LoraAdapterStore::loaded_count)
    }

    fn supports_deterministic(&self) -> bool {
        true
    }

    fn set_deterministic(&mut self, enabled: bool) {
        self.deterministic = self.opts.deterministic || enabled;
    }

    fn supports_logprobs(&self) -> bool {
        true
    }

    fn set_logprobs_request(&mut self, top_k: Option<usize>) {
        self.logprobs_top_k = top_k;
    }

    fn set_sampling(&mut self, sampling: &SamplingOptions) {
        self.sampling = *sampling;
    }

    fn supports_token_sessions(&self) -> bool {
        true
    }

    fn last_generated_tokens(&self) -> Option<&[u32]> {
        self.last_generated_valid
            .then_some(self.last_generated.as_slice())
    }

    fn tokenize_delta_for_session(
        &self,
        need_end_sampling: bool,
        after_system_only: bool,
        turn: &Turn,
    ) -> Result<(String, Vec<u32>, Option<usize>), HttpError> {
        let close = need_end_sampling && !after_system_only;
        let (segs, _) = render_delta_segments_with(&self.render_opts, turn, close)?;
        let text = join_segments(&segs);
        let tokens = self.backend.tokenizer().encode_segments(&segs);
        let offset = if close {
            let close_segs = [PromptSegment::Control("<|im_end|>\n".to_owned())];
            let close_toks = self.backend.tokenizer().encode_segments(&close_segs);
            exact_prefix_len(&close_toks, &tokens)
        } else {
            Some(0)
        };
        Ok((text, tokens, offset))
    }

    fn gpu_memory(&self) -> Option<(u64, u64)> {
        Some((self.backend.used_gpu_bytes(), self.opts.total_gpu_bytes))
    }

    fn generate(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: Option<&mut AnswerGuide>,
        emit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Generated, String> {
        self.generate_cancellable(prompt, max, guide, None, &mut |ev| match ev {
            StreamSinkEvent::Poll => true,
            StreamSinkEvent::Token(b, _)
            | StreamSinkEvent::TokenLogprob(b, _, _)
            | StreamSinkEvent::WrapBytes(b) => emit(b),
        })
    }

    fn generate_with_think(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: Option<&mut AnswerGuide>,
        think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        emit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Generated, String> {
        self.generate_cancellable(prompt, max, guide, think, &mut |ev| match ev {
            StreamSinkEvent::Poll => true,
            StreamSinkEvent::Token(b, _)
            | StreamSinkEvent::TokenLogprob(b, _, _)
            | StreamSinkEvent::WrapBytes(b) => emit(b),
        })
    }

    fn generate_with_tokens(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: Option<&mut AnswerGuide>,
        think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        emit: &mut dyn FnMut(&[u8], Option<bool>) -> bool,
    ) -> Result<Generated, String> {
        self.generate_cancellable(prompt, max, guide, think, &mut |ev| match ev {
            StreamSinkEvent::Poll => true,
            StreamSinkEvent::Token(b, sp) | StreamSinkEvent::TokenLogprob(b, sp, _) => {
                emit(b, sp)
            }
            StreamSinkEvent::WrapBytes(b) => emit(b, Some(false)),
        })
    }

    fn generate_cancellable(
        &mut self,
        prompt: &[u32],
        max: usize,
        mut guide: Option<&mut AnswerGuide>,
        think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        sink: &mut dyn FnMut(StreamSinkEvent<'_>) -> bool,
    ) -> Result<Generated, String> {
        let t0 = Instant::now();
        self.last_generated.clear();
        self.last_generated_valid = false;
        if prompt.is_empty() {
            return Err("empty prompt".to_owned());
        }
        let ctx_cap = self.backend.ctx_cap();
        if prompt.len() >= ctx_cap {
            return Err(format!(
                "prompt length {} reaches context capacity {ctx_cap}",
                prompt.len()
            ));
        }

        self.backend.reset().map_err(|e| format!("reset: {e}"))?;

        let seed = self.resolve_seed();
        let (sampler, _) = self.render_opts.resolve_sampler(self.sampling, seed);
        let need_logits = !sampler.plain_greedy()
            || guide.is_some()
            || self.logprobs_top_k.is_some();

        // Prefill prompt tokens with disconnect polling every 4 tokens.
        let mut last_arg = 0_u32;
        let mut last_logits: Option<Vec<f32>> = None;
        for (i, &tid) in prompt.iter().enumerate() {
            if i > 0 && i % 4 == 0 && !sink(StreamSinkEvent::Poll) {
                return Ok(Generated {
                    cached_tokens: 0,
                    first_token_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    tokens: 0,
                    decode_ms: 0.0,
                    ended: false,
                });
            }
            let is_last = i + 1 == prompt.len();
            let (pred, lg) = self
                .backend
                .step_token(tid, is_last && need_logits)
                .map_err(|e| format!("prefill step {i}: {e}"))?;
            last_arg = pred;
            if is_last {
                last_logits = lg;
            }
        }

        let first_token_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_decode = Instant::now();
        let mut history = History::new(prompt, &[]);
        let mut generated = 0_usize;
        let mut ended = false;

        // Track thinking budget when enabled.
        let think_cap = match think {
            Some((_, cfg)) if cfg.enabled => {
                let frac_cap = if cfg.has_fraction && cfg.max_fraction > 0.0 {
                    ((max as f64) * cfg.max_fraction).floor() as usize
                } else {
                    max
                };
                let res_cap = if cfg.reserve_tokens > 0 {
                    max.saturating_sub(cfg.reserve_tokens as usize)
                } else {
                    max
                };
                Some(frac_cap.min(res_cap))
            }
            _ => self.opts.thinking_cap,
        };
        let think_open_id = self.backend.tokenizer().special.think_open;
        let think_close_id = self.backend.tokenizer().special.think_close;
        // Detect if prompt ended inside `<think>` (e.g. `<|im_start|>assistant\n<think>\n`)
        // without a matching `</think>` after it.
        let mut in_think = prompt
            .iter()
            .rposition(|&t| t == think_open_id || t == think_close_id)
            .is_some_and(|idx| prompt[idx] == think_open_id);
        let mut think_tokens = 0_usize;
        let close_text = think
            .map(|(f, _)| f.force_close.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("\n</think>\n\n");
        let close_seq = self.backend.tokenizer().encode(close_text);
        let mut sink_alive = true;

        for step in 0..max {
            if self.backend.pos() >= ctx_cap || generated >= max {
                break;
            }

            // Pick next token (guided only after thinking closes, else sampled or greedy).
            let chosen = if !in_think
                && let Some(g) = guide.as_deref_mut()
            {
                let lg = last_logits
                    .as_deref()
                    .ok_or_else(|| "missing logits for guided generation".to_owned())?;
                let scores = history.penalize(&sampler, lg);
                let sp = self.backend.tokenizer().special;
                let is_eos = |id: u32| id == sp.im_end || id == sp.endoftext;
                sample_guided_scores(
                    g,
                    &scores,
                    &self.vocab_pieces,
                    is_eos,
                    &sampler,
                    self.backend.pos() as u64,
                )
                .ok_or_else(|| "JSON schema guide allows zero vocabulary tokens".to_owned())?
            } else if !sampler.plain_greedy() {
                let lg = last_logits
                    .as_deref()
                    .ok_or_else(|| "missing logits for sampling".to_owned())?;
                let scores = history.penalize(&sampler, lg);
                sampler.pick_scores(&scores, step as u64)
            } else {
                last_arg
            };

            if self.is_stop_token(chosen) {
                ended = true;
                break;
            }

            self.last_generated.push(chosen);
            history.push(chosen);
            generated += 1;

            if !self.emit_token_event(chosen, last_logits.as_deref(), sink) {
                sink_alive = false;
                break;
            }
            if generated >= max || self.backend.pos() >= ctx_cap {
                break;
            }

            if chosen == think_open_id {
                in_think = true;
            } else if in_think {
                if chosen == think_close_id {
                    in_think = false;
                } else {
                    think_tokens += 1;
                    if let Some(cap) = think_cap
                        && think_tokens >= cap
                    {
                        in_think = false;
                        // Feed current token then force-close thinking cleanly.
                        let _ = self
                            .backend
                            .step_token(chosen, false)
                            .map_err(|e| format!("decode step: {e}"))?;
                        let mut forced_last = (0_u32, None);
                        for (ci, &ctok) in close_seq.iter().enumerate() {
                            if self.backend.pos() >= ctx_cap || generated >= max {
                                break;
                            }
                            self.last_generated.push(ctok);
                            history.push(ctok);
                            generated += 1;
                            if !self.emit_token_event(ctok, None, sink) {
                                self.last_generated_valid = false;
                                return Ok(Generated {
                                    cached_tokens: 0,
                                    first_token_ms,
                                    tokens: generated,
                                    decode_ms: t_decode.elapsed().as_secs_f64() * 1000.0,
                                    ended: false,
                                });
                            }
                            let last_c = ci + 1 == close_seq.len() || generated >= max;
                            forced_last = self
                                .backend
                                .step_token(ctok, last_c && need_logits)
                                .map_err(|e| format!("think-close step: {e}"))?;
                        }
                        last_arg = forced_last.0;
                        last_logits = forced_last.1;
                        continue;
                    }
                }
            }

            let (pred, lg) = self
                .backend
                .step_token(chosen, need_logits)
                .map_err(|e| format!("decode step {step}: {e}"))?;
            last_arg = pred;
            last_logits = lg;
        }

        self.last_generated_valid = sink_alive || ended;
        Ok(Generated {
            cached_tokens: 0,
            first_token_ms,
            tokens: generated,
            decode_ms: t_decode.elapsed().as_secs_f64() * 1000.0,
            ended,
        })
    }
}
