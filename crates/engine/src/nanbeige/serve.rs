//! Unified HTTP serving [`Model`] adapter for **Nanbeige4.3-3B / Thulite 3B**
//! and **`DFlash2`** across both NVIDIA CUDA PTX and Apple Silicon Metal 4 MSL.
//!
//! Plugs directly into [`crate::inkling2::serve::serve`], providing:
//! - `/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/v1/stats`, `/health`
//! - Exact `Nanbeige4.3-3B` ChatML rendering with untrusted-text special-token isolation
//! - `<think>...</think>` reasoning split & thinking budget cap (`reasoning_effort`)
//! - XML `<tool_call><function=...>` tool declarations & responses
//! - Scoped lossless KV prefix cache (`X-Slipstone-Scope`, `X-Slipstone-Cache-Policy`)
//! - Lossless `DFlash2` block-diffusion speculative decoding (greedy fast path)
//! - Exact `f64` `logprobs` / `top_logprobs`, host sampling, and JSON-schema `AnswerGuide`
//! - `Vosti` / `SamePath` `--deterministic` execution mode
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

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::time::Instant;

use slipstone_text::api::{Message, ThinkBudgetFrame, Tool};
use slipstone_text::go_json::{self, Json};
use slipstone_text::renderers::PromptSegment;
use slipstone_text::think_budget::ThinkBudgetConfig;

use super::config::NanbeigeConfig;
use super::tok::NanbeigeTokenizer;
use super::{NanbeigeKvQuant, NanbeigeKvSnapshot};
use crate::Refusal;
use crate::inkling2::schema::AnswerGuide;
use crate::inkling2::serve::{
    CachePolicy, Generated, HttpError, Model, PromptDialect, SpeculativeStats, StreamSinkEvent,
    Turn, effective_execution_scope, public_system_scope_digest,
};
use crate::sampling::{
    History, Sampler, SamplingOptions, compute_token_logprob, sample_guided_scores,
};
use crate::snapshot::SnapshotCacheStats;

/// Default Nanbeige system prompt (non-tool conversations), matching official GGUF template.
const DEFAULT_SYS_CHAT: &str = "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。";

/// Default Nanbeige system prompt (tool-calling conversations), matching official GGUF template.
const DEFAULT_SYS_TOOLS: &str = "你是一位工具函数调用专家，你会得到一个问题和一组可能的工具函数。根据问题，你需要进行一个或多个函数/工具调用以实现目的，请尽量尝试探索通过工具解决问题。\n如果没有一个函数可以使用，请直接使用自然语言回复用户。\n如果给定的问题缺少函数所需的参数，请使用自然语言进行提问，向用户询问必要信息。\n如果调用结果已经足够回答用户问题，请对历史结果进行总结，使用自然语言回复用户。";

const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";

const TOOLS_TAIL_XML: &str = "\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call><|im_end|>\n";

/// Serving configuration options for [`NanbeigeServeModel`].
#[derive(Clone, Debug)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent CLI-mirrored serving flags"
)]
pub struct NanbeigeServeOpts {
    /// Optional thinking token cap (e.g. `Some(14336)`). When reached while
    /// inside `<think>`, injects `\n</think>\n\n` so the model emits its answer.
    pub thinking_cap: Option<usize>,
    /// Maximum warm lossless KV prefix snapshots kept in host RAM (default `4`).
    pub prefix_slots: usize,
    /// Host RAM ceiling in MiB for warm KV prefix snapshots (default `1024`).
    pub prefix_ram_mib: usize,
    /// Allow `X-Slipstone-Cache-Policy: public-system-only` shared system tier.
    pub public_system_cache: bool,
    /// `Vosti` / `SamePath` single-token deterministic execution mode.
    pub deterministic: bool,
    /// Optional default sampling parameters (from `--sample`; `None` = greedy).
    pub sample: Option<crate::gdn::bonsai_sample::SampleParams>,
    /// Server-default OpenAI `presence_penalty` (`-2.0..=2.0`, default `0.0`).
    pub presence_penalty: f32,
    /// Optional fixed RNG seed for sampled requests.
    pub seed: Option<u64>,
    /// Base GGUF SHA-256 fingerprint for `X-Slipstone-Base-Digest`.
    pub base_digest: Option<[u8; 32]>,
    /// Total GPU VRAM / unified memory bytes reported to `/v1/stats`.
    pub total_gpu_bytes: u64,
    /// Optional `0700` content-addressed directory of hot-swap LoRA adapters (`--adapter-dir`).
    pub adapter_dir: Option<std::path::PathBuf>,
    /// Maximum resident LoRA adapters cached in RAM (`--max-adapters`, default `8`).
    pub max_adapters: usize,
    /// Enable lossless sampled DFlash2 speculative decoding (`--sampled-draft`)
    /// via exact full-vocabulary `f64` Leviathan/Chen rejection sampling.
    pub sampled_draft: bool,
    /// Enable zero-weight pipelined early-loop self-speculative decoding
    /// (`--early-loop-draft`, `arXiv:2612.25599`) on 2-loop models when no
    /// external DFlash2 drafter is active.
    pub early_loop_draft: bool,
}

impl Default for NanbeigeServeOpts {
    fn default() -> Self {
        Self {
            thinking_cap: Some(14_336),
            prefix_slots: 4,
            prefix_ram_mib: 1024,
            public_system_cache: false,
            deterministic: false,
            sample: None,
            presence_penalty: 0.0,
            seed: None,
            base_digest: None,
            total_gpu_bytes: 0,
            adapter_dir: None,
            max_adapters: crate::lora::DEFAULT_MAX_ADAPTERS,
            sampled_draft: false,
            early_loop_draft: false,
        }
    }
}

/// Platform-neutral backend trait implemented by CUDA and Metal 4 Nanbeige engines.
pub trait NanbeigeBackend {
    /// Model architecture config.
    fn config(&self) -> &NanbeigeConfig;
    /// SentencePiece GGUF tokenizer.
    fn tokenizer(&self) -> &NanbeigeTokenizer;
    /// Configured KV sequence capacity.
    fn ctx_cap(&self) -> usize;
    /// Active KV cache storage precision (`F16` or `Q8_0`).
    fn kv_quant(&self) -> NanbeigeKvQuant {
        NanbeigeKvQuant::F16
    }
    /// Current KV sequence position.
    fn pos(&self) -> usize;
    /// GPU memory used by target + drafter in bytes.
    fn used_gpu_bytes(&self) -> u64;
    /// Whether an official DFlash2 drafter is attached.
    fn has_drafter(&self) -> bool;
    /// Whether this backend supports zero-weight pipelined early-loop self-speculation.
    fn supports_early_loop_spec(&self) -> bool {
        false
    }
    /// Prime Loop 0 for `token` at `self.pos()`, returning the early-loop draft token.
    fn early_loop_prime(&mut self, _token: u32) -> Result<u32, Refusal> {
        Err(crate::inkling2::shape(
            "nanbeige_early_loop",
            "early-loop self-speculation unsupported by this backend",
        ))
    }
    /// Execute one pipelined `B = 2` dual-loop step -> `(verified_token, next_draft, accepted)`.
    fn early_loop_step(&mut self, _draft_token: u32) -> Result<(u32, u32, bool), Refusal> {
        Err(crate::inkling2::shape(
            "nanbeige_early_loop",
            "early-loop self-speculation unsupported by this backend",
        ))
    }
    /// Optional inode-pinned base GGUF SHA-256 fingerprint.
    fn model_fingerprint(&self) -> Option<[u8; 32]> {
        None
    }
    /// Whether a hot-swap LoRA adapter is currently bound to this backend.
    fn has_active_lora(&self) -> bool {
        false
    }
    /// Content SHA-256 digest of the currently active LoRA adapter, if any.
    fn active_lora_digest(&self) -> Option<[u8; 32]> {
        None
    }
    /// Detach and zeroize any active hot-swap LoRA adapter.
    fn clear_active_lora(&mut self) {}
    /// Validate and bind a hot-swap LoRA adapter onto the backend device.
    fn set_active_lora(&mut self, _adapter: &crate::lora::LoraAdapter) -> Result<(), Refusal> {
        Err(crate::inkling2::shape(
            "nanbeige_lora",
            "hot-swap LoRA unsupported by this backend",
        ))
    }
    /// Reset target KV position to 0.
    fn reset(&mut self);
    /// Truncate target KV position back to `new_pos`.
    fn truncate(&mut self, new_pos: usize);
    /// Prefill `tokens` (standard batched or single-token deterministic) returning greedy next token.
    fn prefill(&mut self, tokens: &[u32], deterministic: bool) -> Result<u32, Refusal>;
    /// Prefill `tokens` while injecting target hidden taps into the attached DFlash2 drafter.
    fn prefill_with_dflash2(&mut self, tokens: &[u32]) -> Result<u32, Refusal>;
    /// Single-token target decode returning greedy next token.
    fn step_decode(&mut self, token: u32) -> Result<u32, Refusal>;
    /// One lossless greedy DFlash2 speculative decode round -> `(emitted, drafted, accepted)`.
    fn step_dflash2_greedy(
        &mut self,
        anchor_token: u32,
    ) -> Result<(Vec<u32>, usize, usize), Refusal>;
    /// One lossless sampled DFlash2 speculative decode round (exact `f64`
    /// Leviathan/Chen rejection sampling) -> `(emitted, drafted, accepted)`.
    fn step_dflash2_sampled(
        &mut self,
        anchor_token: u32,
        sampler: &Sampler,
        history: &History,
    ) -> Result<(Vec<u32>, usize, usize), Refusal> {
        let _ = self.step_decode(anchor_token)?;
        let logits = self.read_last_logits()?;
        let scores = history.penalize(sampler, &logits);
        let next = sampler.pick_scores(&scores, self.pos() as u64);
        Ok((vec![next], 0, 0))
    }
    /// Read the most recently computed single-token logits (`[vocab]`).
    fn read_last_logits(&self) -> Result<Vec<f32>, Refusal>;
    /// Export lossless FP16 KV snapshot for `0..self.pos()`.
    fn export_kv_snapshot(&self) -> Result<NanbeigeKvSnapshot, Refusal>;
    /// Import lossless FP16 KV snapshot into GPU KV cache.
    fn import_kv_snapshot(&mut self, snap: &NanbeigeKvSnapshot) -> Result<(), Refusal>;
    /// Import the first `copy_len <= snap.seq_len` positions of a lossless FP16 KV snapshot.
    fn import_kv_snapshot_prefix(
        &mut self,
        snap: &NanbeigeKvSnapshot,
        copy_len: usize,
    ) -> Result<(), Refusal> {
        self.import_kv_snapshot(snap)?;
        self.truncate(copy_len);
        Ok(())
    }
}

/// CUDA backend wrapper implementing [`NanbeigeBackend`].
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct NanbeigeCudaBackend {
    /// Target looped Transformer engine.
    pub engine: super::cuda::NanbeigeCudaEngine,
    /// Optional official DFlash2 speculative drafter.
    pub drafter: Option<super::cuda::DFlash2CudaDrafter>,
    /// Dedicated CUDA execution stream.
    pub stream: crate::ffi::cuda::Stream,
}

#[cfg(target_os = "linux")]
impl NanbeigeBackend for NanbeigeCudaBackend {
    fn config(&self) -> &NanbeigeConfig {
        self.engine.config()
    }
    fn tokenizer(&self) -> &NanbeigeTokenizer {
        self.engine.tokenizer()
    }
    fn ctx_cap(&self) -> usize {
        self.engine.ctx_cap()
    }
    fn kv_quant(&self) -> NanbeigeKvQuant {
        self.engine.kv_quant()
    }
    fn pos(&self) -> usize {
        self.engine.pos()
    }
    fn used_gpu_bytes(&self) -> u64 {
        let d = self
            .drafter
            .as_ref()
            .map_or(0, super::cuda::DFlash2CudaDrafter::vram_bytes);
        self.engine.vram_bytes().saturating_add(d) as u64
    }
    fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }
    fn supports_early_loop_spec(&self) -> bool {
        self.engine.supports_early_loop_spec()
    }
    fn early_loop_prime(&mut self, token: u32) -> Result<u32, Refusal> {
        self.engine.early_loop_prime(token, &self.stream)
    }
    fn early_loop_step(&mut self, draft_token: u32) -> Result<(u32, u32, bool), Refusal> {
        self.engine.early_loop_step(draft_token, &self.stream)
    }
    fn model_fingerprint(&self) -> Option<[u8; 32]> {
        self.engine.model_fingerprint()
    }
    fn has_active_lora(&self) -> bool {
        self.engine.has_active_lora()
    }
    fn active_lora_digest(&self) -> Option<[u8; 32]> {
        self.engine.active_lora_digest()
    }
    fn clear_active_lora(&mut self) {
        if self.engine.has_active_lora() {
            let _ = self.stream.synchronize();
            self.engine.clear_active_lora();
        }
    }
    fn set_active_lora(&mut self, adapter: &crate::lora::LoraAdapter) -> Result<(), Refusal> {
        if self.engine.active_lora_digest() != Some(adapter.digest) {
            let _ = self.stream.synchronize();
        }
        self.engine.set_active_lora(adapter)
    }
    fn reset(&mut self) {
        self.engine.reset();
    }
    fn truncate(&mut self, new_pos: usize) {
        self.engine.truncate(new_pos);
    }
    fn prefill(&mut self, tokens: &[u32], deterministic: bool) -> Result<u32, Refusal> {
        if deterministic {
            let mut last = 0_u32;
            for &t in tokens {
                last = self.engine.step_decode(t, &self.stream)?;
            }
            Ok(last)
        } else {
            self.engine.prefill(tokens, &self.stream)
        }
    }
    fn prefill_with_dflash2(&mut self, tokens: &[u32]) -> Result<u32, Refusal> {
        if let Some(ref mut d) = self.drafter {
            self.engine.prefill_with_dflash2(tokens, d, &self.stream)
        } else {
            self.engine.prefill(tokens, &self.stream)
        }
    }
    fn step_decode(&mut self, token: u32) -> Result<u32, Refusal> {
        self.engine.step_decode(token, &self.stream)
    }
    fn step_dflash2_greedy(
        &mut self,
        anchor_token: u32,
    ) -> Result<(Vec<u32>, usize, usize), Refusal> {
        if let Some(ref mut d) = self.drafter {
            self.engine
                .step_dflash2_greedy(anchor_token, d, &self.stream)
        } else {
            let tok = self.engine.step_decode(anchor_token, &self.stream)?;
            Ok((vec![tok], 0, 0))
        }
    }
    fn step_dflash2_sampled(
        &mut self,
        anchor_token: u32,
        sampler: &Sampler,
        history: &History,
    ) -> Result<(Vec<u32>, usize, usize), Refusal> {
        if let Some(ref mut d) = self.drafter {
            self.engine
                .step_dflash2_sampled(anchor_token, d, sampler, history, &self.stream)
        } else {
            let _ = self.engine.step_decode(anchor_token, &self.stream)?;
            let logits = self.engine.read_last_logits(&self.stream)?;
            let scores = history.penalize(sampler, &logits);
            let next = sampler.pick_scores(&scores, self.engine.pos() as u64);
            Ok((vec![next], 0, 0))
        }
    }
    fn read_last_logits(&self) -> Result<Vec<f32>, Refusal> {
        self.engine.read_last_logits(&self.stream)
    }
    fn export_kv_snapshot(&self) -> Result<NanbeigeKvSnapshot, Refusal> {
        self.engine.export_kv_snapshot(&self.stream)
    }
    fn import_kv_snapshot(&mut self, snap: &NanbeigeKvSnapshot) -> Result<(), Refusal> {
        self.engine.import_kv_snapshot(snap, &self.stream)
    }
    fn import_kv_snapshot_prefix(
        &mut self,
        snap: &NanbeigeKvSnapshot,
        copy_len: usize,
    ) -> Result<(), Refusal> {
        self.engine
            .import_kv_snapshot_prefix(snap, copy_len, &self.stream)
    }
}

/// Apple Silicon Metal 4 backend wrapper implementing [`NanbeigeBackend`].
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[derive(Debug)]
pub struct NanbeigeMetalBackend {
    /// Target looped Transformer Metal engine.
    pub engine: super::metal::NanbeigeMetalEngine,
    /// Optional official DFlash2 Metal drafter.
    pub drafter: Option<super::metal::DFlash2MetalDrafter>,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl NanbeigeBackend for NanbeigeMetalBackend {
    fn config(&self) -> &NanbeigeConfig {
        self.engine.config()
    }
    fn tokenizer(&self) -> &NanbeigeTokenizer {
        self.engine.tokenizer()
    }
    fn ctx_cap(&self) -> usize {
        self.engine.ctx_cap()
    }
    fn kv_quant(&self) -> NanbeigeKvQuant {
        self.engine.kv_quant()
    }
    fn pos(&self) -> usize {
        self.engine.pos()
    }
    fn used_gpu_bytes(&self) -> u64 {
        let d = self
            .drafter
            .as_ref()
            .map_or(0, super::metal::DFlash2MetalDrafter::vram_bytes);
        self.engine.vram_bytes().saturating_add(d) as u64
    }
    fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }
    fn supports_early_loop_spec(&self) -> bool {
        self.engine.supports_early_loop_spec()
    }
    fn early_loop_prime(&mut self, token: u32) -> Result<u32, Refusal> {
        self.engine.early_loop_prime(token)
    }
    fn early_loop_step(&mut self, draft_token: u32) -> Result<(u32, u32, bool), Refusal> {
        self.engine.early_loop_step(draft_token)
    }
    fn model_fingerprint(&self) -> Option<[u8; 32]> {
        self.engine.model_fingerprint()
    }
    fn has_active_lora(&self) -> bool {
        self.engine.has_active_lora()
    }
    fn active_lora_digest(&self) -> Option<[u8; 32]> {
        self.engine.active_lora_digest()
    }
    fn clear_active_lora(&mut self) {
        self.engine.clear_active_lora();
    }
    fn set_active_lora(&mut self, adapter: &crate::lora::LoraAdapter) -> Result<(), Refusal> {
        self.engine.set_active_lora(adapter)
    }
    fn reset(&mut self) {
        self.engine.reset();
    }
    fn truncate(&mut self, new_pos: usize) {
        self.engine.truncate(new_pos);
    }
    fn prefill(&mut self, tokens: &[u32], deterministic: bool) -> Result<u32, Refusal> {
        if deterministic {
            let mut last = 0_u32;
            for &t in tokens {
                last = self.engine.step_decode(t)?;
            }
            Ok(last)
        } else {
            self.engine.prefill(tokens)
        }
    }
    fn prefill_with_dflash2(&mut self, tokens: &[u32]) -> Result<u32, Refusal> {
        if let Some(ref mut d) = self.drafter {
            self.engine.prefill_with_dflash2(tokens, d)
        } else {
            self.engine.prefill(tokens)
        }
    }
    fn step_decode(&mut self, token: u32) -> Result<u32, Refusal> {
        self.engine.step_decode(token)
    }
    fn step_dflash2_greedy(
        &mut self,
        anchor_token: u32,
    ) -> Result<(Vec<u32>, usize, usize), Refusal> {
        if let Some(ref mut d) = self.drafter {
            self.engine.step_dflash2_greedy(anchor_token, d)
        } else {
            let tok = self.engine.step_decode(anchor_token)?;
            Ok((vec![tok], 0, 0))
        }
    }
    fn step_dflash2_sampled(
        &mut self,
        anchor_token: u32,
        sampler: &Sampler,
        history: &History,
    ) -> Result<(Vec<u32>, usize, usize), Refusal> {
        if let Some(ref mut d) = self.drafter {
            self.engine
                .step_dflash2_sampled(anchor_token, d, sampler, history)
        } else {
            let _ = self.engine.step_decode(anchor_token)?;
            let logits = self.engine.read_last_logits()?;
            let scores = history.penalize(sampler, &logits);
            let next = sampler.pick_scores(&scores, self.engine.pos() as u64);
            Ok((vec![next], 0, 0))
        }
    }
    fn read_last_logits(&self) -> Result<Vec<f32>, Refusal> {
        self.engine.read_last_logits()
    }
    fn export_kv_snapshot(&self) -> Result<NanbeigeKvSnapshot, Refusal> {
        self.engine.export_kv_snapshot()
    }
    fn import_kv_snapshot(&mut self, snap: &NanbeigeKvSnapshot) -> Result<(), Refusal> {
        self.engine.import_kv_snapshot(snap)
    }
    fn import_kv_snapshot_prefix(
        &mut self,
        snap: &NanbeigeKvSnapshot,
        copy_len: usize,
    ) -> Result<(), Refusal> {
        self.engine.import_kv_snapshot_prefix(snap, copy_len)
    }
}

// ---------------------------------------------------------------------------
// ChatML rendering matching Nanbeige4.3-3B's official tokenizer.chat_template
// ---------------------------------------------------------------------------

fn py_string(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn py_json(v: &Json, out: &mut String) {
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Number(n) => out.push_str(n),
        Json::String(s) => py_string(s, out),
        Json::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json(item, out);
            }
            out.push(']');
        }
        Json::Object(members) => {
            out.push('{');
            for (i, (name, item)) in members.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_string(name, out);
                out.push_str(": ");
                py_json(item, out);
            }
            out.push('}');
        }
    }
}

fn tool_json(tool: &Tool, doc: Option<&str>, out: &mut String) {
    if let Some(Ok(sent)) = doc.map(go_json::parse) {
        py_json(&sent, out);
        return;
    }
    out.push_str("{\"type\": \"function\", \"function\": {\"name\": ");
    py_string(&tool.function.name, out);
    if !tool.function.description.is_empty() {
        out.push_str(", \"description\": ");
        py_string(&tool.function.description, out);
    }
    out.push_str(", \"parameters\": ");
    if let Ok(raw) = tool.function.parameters.marshal_json()
        && let Ok(parsed) = go_json::parse(&raw)
    {
        py_json(&parsed, out);
    } else {
        out.push_str("{}");
    }
    out.push_str("}}");
}

fn render_system_segments(turn: &Turn) -> Vec<PromptSegment> {
    let mut segs = Vec::new();
    let first_sys = turn
        .messages
        .first()
        .filter(|m| matches!(m.role.as_str(), "system" | "developer"));

    segs.push(PromptSegment::Control("<|im_start|>system\n".to_owned()));
    if !turn.tools.is_empty() {
        if let Some(sys) = first_sys {
            segs.push(PromptSegment::Text(format!("{}\n\n", sys.content)));
        } else {
            segs.push(PromptSegment::Text(DEFAULT_SYS_TOOLS.to_owned()));
        }
        let mut tool_block = String::from(TOOLS_HEAD);
        for (i, t) in turn.tools.iter().enumerate() {
            tool_block.push('\n');
            tool_json(
                t,
                turn.tool_docs.get(i).map(String::as_str),
                &mut tool_block,
            );
        }
        segs.push(PromptSegment::Text(tool_block));
        segs.push(PromptSegment::Control(TOOLS_TAIL_XML.to_owned()));
    } else if let Some(sys) = first_sys {
        segs.push(PromptSegment::Text(sys.content.clone()));
        segs.push(PromptSegment::Control("<|im_end|>\n".to_owned()));
    } else {
        segs.push(PromptSegment::Text(DEFAULT_SYS_CHAT.to_owned()));
        segs.push(PromptSegment::Control("<|im_end|>\n".to_owned()));
    }
    segs
}

fn render_message_segments(msgs: &[Message], start_idx: usize, segs: &mut Vec<PromptSegment>) {
    let mut i = start_idx;
    while i < msgs.len() {
        let m = &msgs[i];
        match m.role.as_str() {
            "system" | "developer" => {
                // Non-initial system/developer messages rendered as plain user-style framing
                // or skipped if already rendered at index 0.
                if i > 0 {
                    segs.push(PromptSegment::Control("<|im_start|>system\n".to_owned()));
                    segs.push(PromptSegment::Text(m.content.clone()));
                    segs.push(PromptSegment::Control("<|im_end|>\n".to_owned()));
                }
            }
            "assistant" => {
                let (think, content) =
                    crate::gdn::bonsai_serve::split_inline_think(&m.thinking, &m.content);
                segs.push(PromptSegment::Control(
                    "<|im_start|>assistant\n<think>\n".to_owned(),
                ));
                if !think.is_empty() {
                    segs.push(PromptSegment::Text(think.to_owned()));
                }
                segs.push(PromptSegment::Control("\n</think>\n\n".to_owned()));
                if !content.is_empty() {
                    segs.push(PromptSegment::Text(content.to_owned()));
                }
                for (tc_idx, tc) in m.tool_calls.iter().enumerate() {
                    let prefix = if tc_idx == 0 {
                        if content.is_empty() {
                            "<tool_call>\n<function="
                        } else {
                            "\n\n<tool_call>\n<function="
                        }
                    } else {
                        "\n<tool_call>\n<function="
                    };
                    segs.push(PromptSegment::Control(prefix.to_owned()));
                    segs.push(PromptSegment::Text(tc.function.name.clone()));
                    segs.push(PromptSegment::Control(">\n".to_owned()));
                    if let Ok(raw) = tc.function.arguments.marshal_json()
                        && let Ok(Json::Object(ref entries)) = go_json::parse(&raw)
                    {
                        for (k, v) in entries {
                            segs.push(PromptSegment::Control("<parameter=".to_owned()));
                            segs.push(PromptSegment::Text(k.clone()));
                            segs.push(PromptSegment::Control(">\n".to_owned()));
                            let v_str = match v {
                                Json::String(s) => s.clone(),
                                other => {
                                    let mut buf = String::new();
                                    py_json(other, &mut buf);
                                    buf
                                }
                            };
                            segs.push(PromptSegment::Text(v_str));
                            segs.push(PromptSegment::Control("\n</parameter>\n".to_owned()));
                        }
                    }
                    segs.push(PromptSegment::Control(
                        "</function>\n</tool_call>".to_owned(),
                    ));
                }
                segs.push(PromptSegment::Control("<|im_end|>\n".to_owned()));
            }
            "tool" => {
                // Group consecutive tool responses inside one `<|im_start|>user ... <|im_end|>\n`.
                segs.push(PromptSegment::Control("<|im_start|>user".to_owned()));
                while i < msgs.len() && msgs[i].role == "tool" {
                    segs.push(PromptSegment::Control("\n<tool_response>\n".to_owned()));
                    segs.push(PromptSegment::Text(msgs[i].content.clone()));
                    segs.push(PromptSegment::Control("\n</tool_response>".to_owned()));
                    i += 1;
                }
                segs.push(PromptSegment::Control("<|im_end|>\n".to_owned()));
                continue;
            }
            other => {
                segs.push(PromptSegment::Control(format!("<|im_start|>{other}\n")));
                segs.push(PromptSegment::Text(m.content.clone()));
                segs.push(PromptSegment::Control("<|im_end|>\n".to_owned()));
            }
        }
        i += 1;
    }
}

fn enable_thinking_for_turn(turn: &Turn) -> bool {
    !matches!(turn.effort.as_deref(), Some("none"))
}

fn render_turn_segments(turn: &Turn) -> Vec<PromptSegment> {
    let mut segs = render_system_segments(turn);
    let skip_first = turn
        .messages
        .first()
        .is_some_and(|m| matches!(m.role.as_str(), "system" | "developer"));
    render_message_segments(&turn.messages, usize::from(skip_first), &mut segs);
    if enable_thinking_for_turn(turn) {
        segs.push(PromptSegment::Control(
            "<|im_start|>assistant\n<think>\n".to_owned(),
        ));
    } else {
        segs.push(PromptSegment::Control(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n".to_owned(),
        ));
    }
    segs
}

fn join_segments(segs: &[PromptSegment]) -> String {
    let total: usize = segs.iter().map(|s| s.as_str().len()).sum();
    let mut out = String::with_capacity(total);
    for s in segs {
        out.push_str(s.as_str());
    }
    out
}

// ---------------------------------------------------------------------------
// Scoped KV prefix snapshot cache entry
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct PrefixSlot {
    scope: [u8; 32],
    tokens: Vec<u32>,
    snap: NanbeigeKvSnapshot,
    bytes: usize,
}

/// Complete HTTP serving [`Model`] for Nanbeige4.3-3B + optional DFlash2 drafter.
pub struct NanbeigeServeModel<B: NanbeigeBackend> {
    backend: B,
    opts: NanbeigeServeOpts,
    prefix_cache: VecDeque<PrefixSlot>,
    prefix_ram_bytes: usize,
    cache_hits: u64,
    cache_misses: u64,
    cached_tokens_total: u64,
    spec_drafted: u64,
    spec_accepted: u64,
    spec_rounds: u64,
    scope_digest: [u8; 32],
    cache_policy: CachePolicy,
    system_prefix_hint: Option<usize>,
    deterministic: bool,
    sampling: SamplingOptions,
    logprobs_top_k: Option<usize>,
    next_seed: u64,
    last_generated: Vec<u32>,
    last_generated_valid: bool,
    /// Tracks exact committed tokens in the live DFlash2 drafter KV cache (when valid).
    drafter_live_tokens: Vec<u32>,
    /// Execution scope that owns [`Self::drafter_live_tokens`] (`None` if unowned / invalid).
    drafter_live_scope: Option<[u8; 32]>,
    /// Cached vocabulary byte pieces for JSON-schema guided decoding.
    vocab_pieces: Vec<Vec<u8>>,
    /// Optional fail-closed `0700` hot-swap LoRA adapter store (`--adapter-dir`).
    adapter_store: Option<crate::lora::LoraAdapterStore>,
}

impl<B: NanbeigeBackend> core::fmt::Debug for NanbeigeServeModel<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NanbeigeServeModel")
            .field("ctx_cap", &self.backend.ctx_cap())
            .field("pos", &self.backend.pos())
            .field("has_drafter", &self.backend.has_drafter())
            .field("prefix_entries", &self.prefix_cache.len())
            .field("adapters_enabled", &self.adapter_store.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: NanbeigeBackend> NanbeigeServeModel<B> {
    /// Construct a new serving wrapper around `backend` (without `--adapter-dir`).
    #[must_use]
    pub fn new(backend: B, opts: NanbeigeServeOpts) -> Self {
        Self::with_adapter_store(backend, opts, None)
    }

    /// Construct a new serving wrapper around `backend`, validating and opening
    /// `opts.adapter_dir` fail-closed when configured.
    ///
    /// # Errors
    /// Returns a reason if `opts.adapter_dir` fails `0700` ownership/mode checks.
    pub fn try_new(backend: B, opts: NanbeigeServeOpts) -> Result<Self, String> {
        let adapter_store = match opts.adapter_dir.clone() {
            Some(dir) => Some(
                crate::lora::LoraAdapterStore::open(dir, opts.max_adapters)
                    .map_err(|e| format!("--adapter-dir: {e}"))?,
            ),
            None => None,
        };
        Ok(Self::with_adapter_store(backend, opts, adapter_store))
    }

    /// Construct a new serving wrapper around `backend` with a pre-opened
    /// [`crate::lora::LoraAdapterStore`].
    #[must_use]
    pub fn with_adapter_store(
        backend: B,
        opts: NanbeigeServeOpts,
        adapter_store: Option<crate::lora::LoraAdapterStore>,
    ) -> Self {
        let deterministic = opts.deterministic;
        let vocab_pieces = backend.tokenizer().vocab_piece_bytes();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0_u64, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
        let pid = u64::from(std::process::id());
        let mut init_seed = nanos ^ pid.rotate_left(17) ^ 0x9E37_79B9_7F4A_7C15;
        init_seed = (init_seed ^ (init_seed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        init_seed = (init_seed ^ (init_seed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        init_seed ^= init_seed >> 31;
        Self {
            backend,
            opts,
            prefix_cache: VecDeque::new(),
            prefix_ram_bytes: 0,
            cache_hits: 0,
            cache_misses: 0,
            cached_tokens_total: 0,
            spec_drafted: 0,
            spec_accepted: 0,
            spec_rounds: 0,
            scope_digest: [0_u8; 32],
            cache_policy: CachePolicy::Private,
            system_prefix_hint: None,
            deterministic,
            sampling: SamplingOptions::default(),
            logprobs_top_k: None,
            next_seed: init_seed,
            last_generated: Vec::new(),
            last_generated_valid: false,
            drafter_live_tokens: Vec::new(),
            drafter_live_scope: None,
            vocab_pieces,
            adapter_store,
        }
    }

    fn clear_drafter_live(&mut self) {
        self.drafter_live_tokens.clear();
        self.drafter_live_scope = None;
    }

    fn effective_scope(&self) -> Option<[u8; 32]> {
        let adapter_digest = self.backend.active_lora_digest();
        match self.cache_policy {
            CachePolicy::Bypass => None,
            CachePolicy::PublicSystemOnly => {
                if self.opts.public_system_cache {
                    let base =
                        effective_execution_scope(public_system_scope_digest(), self.deterministic);
                    Some(crate::lora::effective_adapter_scope(base, adapter_digest))
                } else {
                    None
                }
            }
            CachePolicy::Private => {
                let base = effective_execution_scope(self.scope_digest, self.deterministic);
                Some(crate::lora::effective_adapter_scope(base, adapter_digest))
            }
        }
    }

    fn should_export_prefix(&self, scope: [u8; 32], tokens: &[u32]) -> bool {
        if self.opts.prefix_slots == 0 || self.opts.prefix_ram_mib == 0 || tokens.len() < 16 {
            return false;
        }
        let cap_bytes = self.opts.prefix_ram_mib.saturating_mul(1024 * 1024);
        let Some(need_bytes) = self
            .backend
            .config()
            .kv_cache_bytes_for(tokens.len(), self.backend.kv_quant())
        else {
            return false;
        };
        if need_bytes > cap_bytes {
            return false;
        }
        !self
            .prefix_cache
            .iter()
            .any(|s| s.scope == scope && s.tokens.starts_with(tokens))
    }

    /// Prefill `tokens` in bounded chunks, polling `sink` for client disconnect
    /// between chunks so long prompts cancel promptly without holding the model.
    fn prefill_chunked(
        &mut self,
        tokens: &[u32],
        dflash2_active: bool,
        eff_scope: Option<[u8; 32]>,
        sink: &mut dyn FnMut(StreamSinkEvent<'_>) -> bool,
    ) -> Result<Option<u32>, String> {
        const PREFILL_POLL_CHUNK: usize = 64;
        let mut last = 0_u32;
        let mut off = 0_usize;
        while off < tokens.len() {
            if off > 0 && !sink(StreamSinkEvent::Poll) {
                self.clear_drafter_live();
                return Ok(None);
            }
            let end = (off + PREFILL_POLL_CHUNK).min(tokens.len());
            let chunk = &tokens[off..end];
            if dflash2_active {
                let live_len = self.backend.pos();
                let prev_prefix = self
                    .drafter_live_tokens
                    .get(..live_len)
                    .unwrap_or(&[])
                    .to_vec();
                self.clear_drafter_live();
                let res = self
                    .backend
                    .prefill_with_dflash2(chunk)
                    .map_err(|e| format!("nanbeige prefill_with_dflash2 failed: {e}"))?;
                self.drafter_live_tokens = prev_prefix;
                self.drafter_live_tokens.extend_from_slice(chunk);
                self.drafter_live_scope = eff_scope;
                last = res;
            } else {
                self.clear_drafter_live();
                last = self
                    .backend
                    .prefill(chunk, self.deterministic)
                    .map_err(|e| format!("nanbeige prefill failed: {e}"))?;
            }
            off = end;
        }
        Ok(Some(last))
    }

    fn find_best_prefix(
        &mut self,
        scope: [u8; 32],
        prompt: &[u32],
        max_len: usize,
    ) -> Option<(usize, usize)> {
        let mut best_idx = None;
        let mut best_len = 0_usize;
        for (idx, slot) in self.prefix_cache.iter().enumerate() {
            if slot.scope != scope {
                continue;
            }
            let cap = slot.tokens.len().min(max_len);
            let lcp = slot.tokens[..cap]
                .iter()
                .zip(prompt[..cap].iter())
                .take_while(|(a, b)| a == b)
                .count();
            if lcp >= 16 && lcp > best_len {
                best_len = lcp;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            // Move to back (MRU).
            if let Some(slot) = self.prefix_cache.remove(idx) {
                self.prefix_cache.push_back(slot);
                return Some((self.prefix_cache.len() - 1, best_len));
            }
        }
        None
    }

    fn save_prefix_slot(&mut self, scope: [u8; 32], tokens: Vec<u32>, snap: NanbeigeKvSnapshot) {
        if self.opts.prefix_slots == 0 || self.opts.prefix_ram_mib == 0 || tokens.len() < 16 {
            return;
        }
        let cap_bytes = self.opts.prefix_ram_mib.saturating_mul(1024 * 1024);
        let bytes = snap.k_bytes.len().saturating_add(snap.v_bytes.len());
        if bytes > cap_bytes {
            return;
        }
        // Replace identical or strictly shorter prefixes in the same scope so
        // post-generation full-turn snapshots upgrade the turn's prompt slot
        // in place instead of consuming two slots per concurrent agent.
        let mut idx = 0_usize;
        while idx < self.prefix_cache.len() {
            if self.prefix_cache[idx].scope == scope
                && tokens.starts_with(&self.prefix_cache[idx].tokens)
                && let Some(old) = self.prefix_cache.remove(idx)
            {
                self.prefix_ram_bytes = self.prefix_ram_bytes.saturating_sub(old.bytes);
            } else {
                idx += 1;
            }
        }
        while self.prefix_cache.len() >= self.opts.prefix_slots
            || self.prefix_ram_bytes.saturating_add(bytes) > cap_bytes
        {
            let Some(evicted) = self.prefix_cache.pop_front() else {
                break;
            };
            self.prefix_ram_bytes = self.prefix_ram_bytes.saturating_sub(evicted.bytes);
        }
        self.prefix_ram_bytes = self.prefix_ram_bytes.saturating_add(bytes);
        self.prefix_cache.push_back(PrefixSlot {
            scope,
            tokens,
            snap,
            bytes,
        });
    }

    fn resolve_sampler(&mut self) -> Sampler {
        let seed = self.opts.seed.unwrap_or_else(|| {
            if self.deterministic {
                0x517C_C1B7_2722_0A95
            } else {
                // Deterministic SplitMix64 counter increment per request when unseeded.
                let z = self.next_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                self.next_seed = z;
                let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
        });
        let mut req = self.sampling;
        if req.presence_penalty.is_none() && self.opts.presence_penalty != 0.0 {
            req.presence_penalty = Some(self.opts.presence_penalty);
        }
        req.resolve(self.opts.sample, seed)
    }

    fn pick_token(
        &self,
        logits: &[f32],
        sampler: &Sampler,
        history: &History,
        guide: Option<&mut AnswerGuide>,
    ) -> Result<u32, String> {
        let scores = history.penalize(sampler, logits);
        let pos = u64::try_from(self.backend.pos()).map_err(|_| "position past u64".to_owned())?;
        let tok = self.backend.tokenizer();
        if let Some(g) = guide {
            let is_eos = |id: u32| tok.is_stop(id);
            return sample_guided_scores(g, &scores, &self.vocab_pieces, is_eos, sampler, pos)
                .ok_or_else(|| "JSON schema guide allows zero vocabulary tokens".to_owned());
        }
        Ok(sampler.pick_scores(&scores, pos))
    }

    fn emit_one_tok(
        tok: &NanbeigeTokenizer,
        logprobs_top_k: Option<usize>,
        tok_id: u32,
        is_first_piece: bool,
        logits: Option<&[f32]>,
        sink: &mut dyn FnMut(StreamSinkEvent<'_>) -> bool,
    ) -> bool {
        let is_stop = tok.is_stop(tok_id);
        let is_special = Some(tok.is_special(tok_id));
        let bytes = if is_stop {
            Vec::new()
        } else {
            tok.decode_token_bytes(tok_id, false, is_first_piece)
        };
        if let Some(top_k) = logprobs_top_k
            && let Some(ls) = logits
        {
            let lp = compute_token_logprob(ls, tok_id, top_k, |id| {
                tok.decode_token_bytes(id, false, false)
            });
            return sink(StreamSinkEvent::TokenLogprob(&bytes, is_special, &lp));
        }
        sink(StreamSinkEvent::Token(&bytes, is_special))
    }
}

impl<B: NanbeigeBackend> Model for NanbeigeServeModel<B> {
    fn dialect(&self) -> PromptDialect {
        PromptDialect::Qwen35
    }

    fn render_turn(&self, turn: &Turn) -> Result<String, HttpError> {
        Ok(join_segments(&render_turn_segments(turn)))
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.backend.tokenizer().encode(text, true))
    }

    fn tokenize_turn(&self, turn: &Turn, _rendered: &str) -> Result<Vec<u32>, String> {
        Ok(self
            .backend
            .tokenizer()
            .encode_segments(&render_turn_segments(turn)))
    }

    fn system_prefix_len(&self, turn: &Turn, prompt_tokens: &[u32]) -> Option<usize> {
        let sys_toks = self
            .backend
            .tokenizer()
            .encode_segments(&render_system_segments(turn));
        if sys_toks.len() >= 16 && prompt_tokens.starts_with(&sys_toks) {
            Some(sys_toks.len())
        } else {
            None
        }
    }

    fn session_prefix_len(&self, turn: &Turn, prompt_tokens: &[u32]) -> Option<usize> {
        let sys_toks = self
            .backend
            .tokenizer()
            .encode_segments(&render_system_segments(turn));
        if prompt_tokens.starts_with(&sys_toks) {
            Some(sys_toks.len())
        } else {
            None
        }
    }

    fn set_system_prefix_hint(&mut self, prefix_len: Option<usize>) {
        self.system_prefix_hint = prefix_len;
    }

    fn supports_scope_isolation(&self) -> bool {
        true
    }

    fn set_scope_digest(&mut self, scope_digest: [u8; 32]) {
        self.scope_digest = scope_digest;
    }

    fn supports_cache_policy(&self) -> bool {
        true
    }

    fn set_cache_policy(&mut self, policy: CachePolicy) {
        self.cache_policy = policy;
    }

    fn base_digest(&self) -> Option<[u8; 32]> {
        self.opts
            .base_digest
            .or_else(|| self.backend.model_fingerprint())
    }

    fn supports_adapters(&self) -> bool {
        self.adapter_store.is_some()
    }

    fn resolve_adapter(&mut self, selector: Option<&str>) -> Result<Option<[u8; 32]>, HttpError> {
        let prev = self.backend.active_lora_digest();
        let Some(sel) = selector else {
            if prev.is_some() {
                self.backend.clear_active_lora();
                self.clear_drafter_live();
            }
            return Ok(None);
        };
        let Some(store) = self.adapter_store.as_mut() else {
            return Err(HttpError {
                status: 501,
                code: "adapter_unsupported",
                message: "X-Slipstone-Adapter requires --adapter-dir".to_owned(),
            });
        };
        let adapter = store.resolve(sel).map_err(|e| {
            let status = if e.contains("not found") { 404 } else { 400 };
            let code = if status == 404 {
                "adapter_not_found"
            } else {
                "bad_adapter"
            };
            HttpError {
                status,
                code,
                message: e,
            }
        })?;
        let digest = adapter.digest;
        self.backend
            .set_active_lora(adapter)
            .map_err(|e| HttpError {
                status: 400,
                code: "bad_adapter",
                message: format!("adapter incompatible with base model: {e}"),
            })?;
        if prev != Some(digest) {
            self.clear_drafter_live();
        }
        Ok(Some(digest))
    }

    fn loaded_adapters(&self) -> usize {
        self.adapter_store
            .as_ref()
            .map_or(0, crate::lora::LoraAdapterStore::loaded_count)
    }

    fn supports_deterministic(&self) -> bool {
        true
    }

    fn set_deterministic(&mut self, enabled: bool) {
        self.deterministic = enabled;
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

    fn tokenize_delta(
        &self,
        need_end_sampling: bool,
        turn: &Turn,
    ) -> Result<(String, Vec<u32>), HttpError> {
        let mut segs = Vec::new();
        if need_end_sampling {
            segs.push(PromptSegment::Control("<|im_end|>\n".to_owned()));
        }
        render_message_segments(&turn.messages, 0, &mut segs);
        if enable_thinking_for_turn(turn) {
            segs.push(PromptSegment::Control(
                "<|im_start|>assistant\n<think>\n".to_owned(),
            ));
        } else {
            segs.push(PromptSegment::Control(
                "<|im_start|>assistant\n<think>\n\n</think>\n\n".to_owned(),
            ));
        }
        let text = join_segments(&segs);
        let toks = self.backend.tokenizer().encode_segments(&segs);
        Ok((text, toks))
    }

    fn tokenize_delta_for_session(
        &self,
        _need_end_sampling: bool,
        after_system_only: bool,
        turn: &Turn,
    ) -> Result<(String, Vec<u32>, Option<usize>), HttpError> {
        // `last_generated` never includes the EOS stop token (`<|im_end|>`), so
        // every follow-up turn after an assistant reply closes that turn with
        // `<|im_end|>\n` unless soft context rollover reset directly to the
        // already-closed system prefix (`after_system_only == true`).
        let close = !after_system_only;
        let (text, toks) = self.tokenize_delta(close, turn)?;
        if !close {
            return Ok((text, toks, Some(0)));
        }
        let close_toks = self.backend.tokenizer().encode("<|im_end|>\n", true);
        let offset = crate::inkling2::serve::exact_prefix_len(&close_toks, &toks);
        Ok((text, toks, offset))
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

    fn generate_cancellable(
        &mut self,
        prompt: &[u32],
        max: usize,
        mut guide: Option<&mut AnswerGuide>,
        think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        sink: &mut dyn FnMut(StreamSinkEvent<'_>) -> bool,
    ) -> Result<Generated, String> {
        if prompt.is_empty() {
            return Err("empty prompt".to_owned());
        }
        let ctx_cap = self.backend.ctx_cap();
        if prompt.len() >= ctx_cap {
            return Err(format!(
                "prompt length {} exceeds context capacity {ctx_cap}",
                prompt.len()
            ));
        }

        self.last_generated.clear();
        self.last_generated_valid = false;
        let t_start = Instant::now();
        let sampler = self.resolve_sampler();
        let plain_greedy = sampler.plain_greedy();
        let want_dflash2 = self.backend.has_drafter()
            && !self.backend.has_active_lora()
            && !self.deterministic
            && guide.is_none()
            && self.logprobs_top_k.is_none()
            && (plain_greedy || self.opts.sampled_draft);

        // 1. Scoped prefix-cache lookup (leave >= 1 tail token to compute next logits).
        let eff_scope = self.effective_scope();
        let max_cached = match self.cache_policy {
            CachePolicy::PublicSystemOnly => self
                .system_prefix_hint
                .unwrap_or(0)
                .min(prompt.len().saturating_sub(1)),
            CachePolicy::Private => prompt.len().saturating_sub(1),
            CachePolicy::Bypass => 0,
        };
        let mut cached_tokens = 0_usize;
        self.backend.reset();
        if let Some(scope) = eff_scope
            && max_cached >= 16
            && let Some((slot_idx, matched_len)) = self.find_best_prefix(scope, prompt, max_cached)
            && let Some(slot) = self.prefix_cache.remove(slot_idx)
        {
            let import_res = self
                .backend
                .import_kv_snapshot_prefix(&slot.snap, matched_len);
            self.prefix_cache.push_back(slot);
            import_res.map_err(|e| format!("prefix snapshot restore failed: {e}"))?;
            cached_tokens = matched_len;
            self.cache_hits = self.cache_hits.saturating_add(1);
            self.cached_tokens_total = self
                .cached_tokens_total
                .saturating_add(cached_tokens as u64);
        } else {
            self.cache_misses = self.cache_misses.saturating_add(1);
        }

        if !sink(StreamSinkEvent::Poll) {
            return Ok(Generated {
                cached_tokens,
                first_token_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                tokens: 0,
                decode_ms: 0.0,
                ended: false,
            });
        }

        // Check whether live DFlash2 drafter KV still belongs to this exact
        // execution scope and matches `prompt[..cached_tokens]` (never share
        // drafter state across distinct `X-Slipstone-Scope` tenants).
        let mut dflash2_active = want_dflash2
            && (cached_tokens == 0
                || (eff_scope.is_some()
                    && self.drafter_live_scope == eff_scope
                    && self.drafter_live_tokens.len() >= cached_tokens
                    && self.drafter_live_tokens[..cached_tokens] == prompt[..cached_tokens]));
        if !dflash2_active {
            self.clear_drafter_live();
        }

        // 2. Prefill uncached prompt tail in cancellable chunks. When
        // `PublicSystemOnly` is active and the system prefix extends past
        // `cached_tokens`, split prefill at `sys_len` so the shared system
        // prefix slot is populated without ever caching tenant user tokens.
        let sys_split = match self.cache_policy {
            CachePolicy::PublicSystemOnly if eff_scope.is_some() && self.opts.prefix_slots > 0 => {
                self.system_prefix_hint
                    .filter(|&n| n >= 16 && n > cached_tokens && n < prompt.len())
            }
            _ => None,
        };
        let mut prefill_pos = cached_tokens;
        if let Some(split_at) = sys_split {
            let sys_chunk = &prompt[prefill_pos..split_at];
            if self
                .prefill_chunked(sys_chunk, dflash2_active, eff_scope, sink)?
                .is_none()
            {
                return Ok(Generated {
                    cached_tokens,
                    first_token_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                    tokens: 0,
                    decode_ms: 0.0,
                    ended: false,
                });
            }
            if let Some(scope) = eff_scope
                && self.should_export_prefix(scope, &prompt[..split_at])
                && let Ok(snap) = self.backend.export_kv_snapshot()
            {
                self.save_prefix_slot(scope, prompt[..split_at].to_vec(), snap);
            }
            prefill_pos = split_at;
        }

        let tail = &prompt[prefill_pos..];
        let Some(first_greedy) = self.prefill_chunked(tail, dflash2_active, eff_scope, sink)?
        else {
            return Ok(Generated {
                cached_tokens,
                first_token_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                tokens: 0,
                decode_ms: 0.0,
                ended: false,
            });
        };

        // Optionally save warm private prefix snapshot at full prompt boundary
        // (checking RAM ceiling BEFORE allocating/downloading GPU KV buffers).
        if self.cache_policy == CachePolicy::Private
            && let Some(scope) = eff_scope
            && self.should_export_prefix(scope, prompt)
            && let Ok(snap) = self.backend.export_kv_snapshot()
        {
            self.save_prefix_slot(scope, prompt.to_vec(), snap);
        }

        let mut committed_tokens = prompt.to_vec();

        if max == 0 {
            self.last_generated_valid = true;
            return Ok(Generated {
                cached_tokens,
                first_token_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                tokens: 0,
                decode_ms: 0.0,
                ended: false,
            });
        }

        let think_open_id = self.backend.tokenizer().special.think_open;
        let think_close_id = self.backend.tokenizer().special.think_close;
        // Detect if prompt ended inside `<think>` (without a matching `</think>` after it).
        let mut in_think = prompt
            .iter()
            .rposition(|&t| t == think_open_id || t == think_close_id)
            .is_some_and(|idx| prompt[idx] == think_open_id);
        let effective_think_cap = think
            .and_then(|(_, c)| {
                if !c.enabled {
                    return None;
                }
                let reserve = usize::try_from(c.reserve_tokens).unwrap_or(0);
                let by_reserve = max.saturating_sub(reserve);
                let cap = if c.has_fraction {
                    let by_frac = ((max as f64) * c.max_fraction).floor().max(0.0) as usize;
                    by_frac.min(by_reserve)
                } else {
                    by_reserve
                };
                Some(cap)
            })
            .or(self.opts.thinking_cap);

        // 3. Pick first token (plain-greedy fast path or host sampling/penalties/guide/logprobs).
        let need_logits = !plain_greedy || guide.is_some() || self.logprobs_top_k.is_some();
        let mut history = History::new(prompt, &[]);
        let first_logits = if need_logits {
            Some(
                self.backend
                    .read_last_logits()
                    .map_err(|e| format!("read_last_logits failed: {e}"))?,
            )
        } else {
            None
        };
        let mut cur_tok = if let Some(ref ls) = first_logits {
            let active_guide = if in_think { None } else { guide.as_deref_mut() };
            self.pick_token(ls, &sampler, &history, active_guide)?
        } else {
            first_greedy
        };

        let first_token_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let t_decode = Instant::now();
        let mut think_tokens_used = 0_usize;

        let mut emitted_count = 0_usize;
        let mut ended = false;

        // Helper closure to record & emit one token without borrowing `self`.
        let tok_ref = self.backend.tokenizer().clone();
        let lp_k = self.logprobs_top_k;
        let mut push_and_emit = |tid: u32,
                                 logits_opt: Option<&[f32]>,
                                 in_think_ref: &mut bool,
                                 think_used: &mut usize,
                                 emitted_ref: &mut usize,
                                 ended_ref: &mut bool,
                                 hist: &mut History,
                                 last_gen: &mut Vec<u32>|
         -> bool {
            if tok_ref.is_stop(tid) {
                *ended_ref = true;
                return false;
            }
            if tid == think_close_id {
                *in_think_ref = false;
            } else if *in_think_ref {
                *think_used = think_used.saturating_add(1);
            }
            let is_first = *emitted_ref == 0;
            *emitted_ref = emitted_ref.saturating_add(1);
            hist.push(tid);
            last_gen.push(tid);
            Self::emit_one_tok(&tok_ref, lp_k, tid, is_first, logits_opt, sink)
        };

        // Emit first token.
        let keep_going = push_and_emit(
            cur_tok,
            first_logits.as_deref(),
            &mut in_think,
            &mut think_tokens_used,
            &mut emitted_count,
            &mut ended,
            &mut history,
            &mut self.last_generated,
        );
        if !keep_going || emitted_count >= max || self.backend.pos() + 1 >= ctx_cap {
            self.last_generated_valid = keep_going || ended;
            return Ok(Generated {
                cached_tokens,
                first_token_ms,
                tokens: emitted_count,
                decode_ms: t_decode.elapsed().as_secs_f64() * 1000.0,
                ended,
            });
        }

        let think_close_text = think
            .map(|(f, _)| f.force_close.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("\n</think>\n\n");

        // 4. Main decode loop: DFlash2 speculative rounds, zero-weight early-loop
        //    self-speculation, or exact single-token steps.
        let early_loop_active = self.opts.early_loop_draft
            && self.backend.supports_early_loop_spec()
            && !dflash2_active
            && !self.deterministic
            && guide.is_none()
            && self.logprobs_top_k.is_none()
            && plain_greedy;
        let mut early_draft: Option<u32> = None;
        let mut sink_alive = true;
        while emitted_count < max && self.backend.pos() + 1 < ctx_cap {
            // Check thinking cap enforcement.
            if in_think
                && let Some(cap) = effective_think_cap
                && think_tokens_used >= cap
            {
                let close_seq = self.backend.tokenizer().encode(think_close_text, true);
                in_think = false;
                dflash2_active = false;
                early_draft = None;
                self.clear_drafter_live();
                // Feed `cur_tok` + closing tokens sequentially.
                let mut feed = Vec::with_capacity(1 + close_seq.len());
                feed.push(cur_tok);
                feed.extend_from_slice(&close_seq);
                for &ct in &close_seq {
                    if emitted_count >= max {
                        break;
                    }
                    let cont = push_and_emit(
                        ct,
                        None,
                        &mut in_think,
                        &mut think_tokens_used,
                        &mut emitted_count,
                        &mut ended,
                        &mut history,
                        &mut self.last_generated,
                    );
                    if !cont {
                        sink_alive = ended;
                        self.last_generated_valid = sink_alive;
                        return Ok(Generated {
                            cached_tokens,
                            first_token_ms,
                            tokens: emitted_count,
                            decode_ms: t_decode.elapsed().as_secs_f64() * 1000.0,
                            ended,
                        });
                    }
                }
                if emitted_count >= max || self.backend.pos() + feed.len() >= ctx_cap {
                    break;
                }
                let next_greedy = self
                    .backend
                    .prefill(&feed, self.deterministic)
                    .map_err(|e| format!("think-close prefill failed: {e}"))?;
                committed_tokens.extend_from_slice(&feed);
                let next_logits = if need_logits {
                    Some(
                        self.backend
                            .read_last_logits()
                            .map_err(|e| format!("read_last_logits failed: {e}"))?,
                    )
                } else {
                    None
                };
                cur_tok = if let Some(ref ls) = next_logits {
                    let active_guide = if in_think { None } else { guide.as_deref_mut() };
                    self.pick_token(ls, &sampler, &history, active_guide)?
                } else {
                    next_greedy
                };
                let cont = push_and_emit(
                    cur_tok,
                    next_logits.as_deref(),
                    &mut in_think,
                    &mut think_tokens_used,
                    &mut emitted_count,
                    &mut ended,
                    &mut history,
                    &mut self.last_generated,
                );
                if !cont {
                    sink_alive = ended;
                    break;
                }
                continue;
            }

            // Step down from DFlash2 to single-token exact control in the last 16
            // tokens before an active thinking cap so the cap is never overshot.
            let near_think_cap = in_think
                && effective_think_cap
                    .is_some_and(|cap| think_tokens_used.saturating_add(16) > cap);
            if near_think_cap && dflash2_active {
                dflash2_active = false;
                self.clear_drafter_live();
            }
            if dflash2_active && max.saturating_sub(emitted_count) >= 2 {
                let step_res = if plain_greedy {
                    self.backend.step_dflash2_greedy(cur_tok)
                } else {
                    self.backend
                        .step_dflash2_sampled(cur_tok, &sampler, &history)
                };
                let (round_toks, nd, na) = match step_res {
                    Ok(r) => r,
                    Err(e) => {
                        self.clear_drafter_live();
                        return Err(format!("dflash2 decode failed: {e}"));
                    }
                };
                committed_tokens.push(cur_tok);
                if nd > 0 {
                    self.spec_rounds = self.spec_rounds.saturating_add(1);
                    self.spec_drafted = self.spec_drafted.saturating_add(nd as u64);
                    self.spec_accepted = self.spec_accepted.saturating_add(na as u64);
                    // Sync live drafter token record (`cur_tok` + accepted draft prefix).
                    self.drafter_live_tokens.push(cur_tok);
                    for &t in &round_toks[..na] {
                        self.drafter_live_tokens.push(t);
                        committed_tokens.push(t);
                    }
                } else {
                    // Drafter fell back to single-token decode (near ctx_cap).
                    dflash2_active = false;
                    self.clear_drafter_live();
                }

                let mut stopped = false;
                for &nt in &round_toks {
                    cur_tok = nt;
                    let cont = push_and_emit(
                        nt,
                        None,
                        &mut in_think,
                        &mut think_tokens_used,
                        &mut emitted_count,
                        &mut ended,
                        &mut history,
                        &mut self.last_generated,
                    );
                    if !cont {
                        sink_alive = ended;
                        stopped = true;
                        break;
                    }
                    if emitted_count >= max {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
            } else if early_loop_active && !near_think_cap && self.backend.pos() + 2 <= ctx_cap {
                let draft = match early_draft.take() {
                    Some(d) => d,
                    None => self
                        .backend
                        .early_loop_prime(cur_tok)
                        .map_err(|e| format!("nanbeige early_loop_prime failed: {e}"))?,
                };
                let (verified, next_draft, accepted) = self
                    .backend
                    .early_loop_step(draft)
                    .map_err(|e| format!("nanbeige early_loop_step failed: {e}"))?;
                self.clear_drafter_live();
                committed_tokens.push(cur_tok);
                self.spec_rounds = self.spec_rounds.saturating_add(1);
                self.spec_drafted = self.spec_drafted.saturating_add(1);
                if accepted {
                    self.spec_accepted = self.spec_accepted.saturating_add(1);
                    early_draft = Some(next_draft);
                }
                cur_tok = verified;
                let cont = push_and_emit(
                    cur_tok,
                    None,
                    &mut in_think,
                    &mut think_tokens_used,
                    &mut emitted_count,
                    &mut ended,
                    &mut history,
                    &mut self.last_generated,
                );
                if !cont {
                    sink_alive = ended;
                    break;
                }
            } else {
                // Only clear the primed draft here (do not kill `early_loop_active`)
                // so a transient `near_think_cap` pause resumes early-loop for the answer.
                early_draft = None;
                let next_greedy = self
                    .backend
                    .step_decode(cur_tok)
                    .map_err(|e| format!("nanbeige step_decode failed: {e}"))?;
                committed_tokens.push(cur_tok);
                self.clear_drafter_live();
                let next_logits = if need_logits {
                    Some(
                        self.backend
                            .read_last_logits()
                            .map_err(|e| format!("read_last_logits failed: {e}"))?,
                    )
                } else {
                    None
                };
                cur_tok = if let Some(ref ls) = next_logits {
                    let active_guide = if in_think { None } else { guide.as_deref_mut() };
                    self.pick_token(ls, &sampler, &history, active_guide)?
                } else {
                    next_greedy
                };
                let cont = push_and_emit(
                    cur_tok,
                    next_logits.as_deref(),
                    &mut in_think,
                    &mut think_tokens_used,
                    &mut emitted_count,
                    &mut ended,
                    &mut history,
                    &mut self.last_generated,
                );
                if !cont {
                    sink_alive = ended;
                    break;
                }
            }
        }

        // Upgrade the turn's private KV prefix snapshot to cover BOTH prompt
        // and generated reply so multi-turn follow-ups and interleaved swarms
        // hit ~100% KV prefix reuse without evicting sibling agents.
        if self.cache_policy == CachePolicy::Private
            && sink_alive
            && committed_tokens.len() > prompt.len()
            && committed_tokens.len() == self.backend.pos()
            && let Some(scope) = eff_scope
            && self.should_export_prefix(scope, &committed_tokens)
            && let Ok(snap) = self.backend.export_kv_snapshot()
        {
            self.save_prefix_slot(scope, committed_tokens, snap);
        }

        self.last_generated_valid = sink_alive;
        Ok(Generated {
            cached_tokens,
            first_token_ms,
            tokens: emitted_count,
            decode_ms: t_decode.elapsed().as_secs_f64() * 1000.0,
            ended,
        })
    }

    fn speculative_stats(&self) -> Option<SpeculativeStats> {
        if self.backend.has_drafter()
            || (self.opts.early_loop_draft && self.backend.supports_early_loop_spec())
        {
            Some(SpeculativeStats {
                drafted: self.spec_drafted,
                accepted: self.spec_accepted,
                rounds: self.spec_rounds,
            })
        } else {
            None
        }
    }

    fn gpu_memory(&self) -> Option<(u64, u64)> {
        let used = self.backend.used_gpu_bytes();
        let total = self.opts.total_gpu_bytes.max(used);
        Some((used, total))
    }

    fn snapshot_stats(&self) -> Option<SnapshotCacheStats> {
        let bytes = u64::try_from(self.prefix_ram_bytes).unwrap_or(u64::MAX);
        Some(SnapshotCacheStats {
            codec: crate::snapshot::SnapshotCodec::Lossless,
            ram_entries: self.prefix_cache.len(),
            ram_bytes: bytes,
            ram_uncompressed_bytes: bytes,
            disk_entries: 0,
            disk_bytes: 0,
            ram_hits: self.cache_hits,
            disk_hits: 0,
            disk_write_errors: 0,
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "unit tests with controlled mock backend"
)]
mod tests {
    use super::*;
    use crate::nanbeige::config::NanbeigeSamplingDefaults;

    struct MockNanbeigeBackend {
        cfg: NanbeigeConfig,
        tok: NanbeigeTokenizer,
        ctx_cap: usize,
        kv_quant: NanbeigeKvQuant,
        pos: usize,
        has_drafter: bool,
        import_calls: usize,
        prefill_tokens_total: usize,
        prefill_dflash_calls: usize,
        dflash_step_calls: usize,
        dflash_sampled_step_calls: usize,
        early_prime_calls: usize,
        early_step_calls: usize,
        early_primed_pos: Option<usize>,
        /// Optional queued drafts for early-loop tests (lets tests inject mismatches).
        early_draft_queue: VecDeque<u32>,
        next_tok: u32,
        logits: Vec<f32>,
        active_lora: Option<[u8; 32]>,
    }

    impl MockNanbeigeBackend {
        fn new(has_drafter: bool) -> Self {
            let mut vocab = vec![
                "<unk>".to_owned(),
                "<|im_start|>".to_owned(),
                "<|im_end|>".to_owned(),
                "a".to_owned(),
                "b".to_owned(),
                "c".to_owned(),
                "d".to_owned(),
                "e".to_owned(),
            ];
            let mut types = vec![2, 3, 3, 1, 1, 1, 1, 1];
            for b in 0..=255_u8 {
                vocab.push(format!("<0x{b:02X}>"));
                types.push(6);
            }
            let scores = vec![0.0_f32; vocab.len()];
            let vocab_len = vocab.len();
            let tok = NanbeigeTokenizer::from_parts_for_test(vocab, scores, types);
            let cfg = NanbeigeConfig {
                model_name: "mock".to_owned(),
                n_layers: 22,
                num_loops: 2,
                skip_loop_final_norm: false,
                hidden_size: 3072,
                ffn_size: 10_752,
                n_heads: 48,
                n_kv_heads: 8,
                head_dim: 128,
                rope_dim: 128,
                rope_theta: 120_000_000.0,
                rms_norm_eps: 1e-6,
                vocab_size: vocab_len,
                max_context_length: 65_536,
                tie_word_embeddings: false,
                sampling: NanbeigeSamplingDefaults::default(),
            };
            let mut logits = vec![-10.0_f32; vocab_len];
            logits[3] = 5.0; // 'a'
            logits[4] = 4.5; // 'b'
            Self {
                cfg,
                tok,
                ctx_cap: 4096,
                kv_quant: NanbeigeKvQuant::F16,
                pos: 0,
                has_drafter,
                import_calls: 0,
                prefill_tokens_total: 0,
                prefill_dflash_calls: 0,
                dflash_step_calls: 0,
                dflash_sampled_step_calls: 0,
                early_prime_calls: 0,
                early_step_calls: 0,
                early_primed_pos: None,
                early_draft_queue: VecDeque::new(),
                next_tok: 3,
                logits,
                active_lora: None,
            }
        }
    }

    impl NanbeigeBackend for MockNanbeigeBackend {
        fn config(&self) -> &NanbeigeConfig {
            &self.cfg
        }
        fn tokenizer(&self) -> &NanbeigeTokenizer {
            &self.tok
        }
        fn ctx_cap(&self) -> usize {
            self.ctx_cap
        }
        fn kv_quant(&self) -> NanbeigeKvQuant {
            self.kv_quant
        }
        fn pos(&self) -> usize {
            self.pos
        }
        fn used_gpu_bytes(&self) -> u64 {
            1024
        }
        fn has_drafter(&self) -> bool {
            self.has_drafter
        }
        fn supports_early_loop_spec(&self) -> bool {
            self.cfg.num_loops == 2
        }
        fn early_loop_prime(&mut self, _token: u32) -> Result<u32, Refusal> {
            self.early_prime_calls += 1;
            self.early_primed_pos = Some(self.pos);
            Ok(self.early_draft_queue.pop_front().unwrap_or(self.next_tok))
        }
        fn early_loop_step(&mut self, draft_token: u32) -> Result<(u32, u32, bool), Refusal> {
            if self.early_primed_pos != Some(self.pos) {
                return Err(crate::inkling2::shape("mock_early_loop", "not primed"));
            }
            self.early_primed_pos = None;
            self.early_step_calls += 1;
            self.pos += 1;
            let verified = self.next_tok;
            let ok = verified == draft_token;
            let next_draft = self.early_draft_queue.pop_front().unwrap_or(self.next_tok);
            self.early_primed_pos = ok.then_some(self.pos);
            Ok((verified, next_draft, ok))
        }
        fn has_active_lora(&self) -> bool {
            self.active_lora.is_some()
        }
        fn active_lora_digest(&self) -> Option<[u8; 32]> {
            self.active_lora
        }
        fn clear_active_lora(&mut self) {
            self.active_lora = None;
        }
        fn set_active_lora(&mut self, adapter: &crate::lora::LoraAdapter) -> Result<(), Refusal> {
            for p in &adapter.pairs {
                if p.layer >= self.cfg.n_layers {
                    return Err(crate::inkling2::shape(
                        "mock_lora",
                        format!("layer {} out of bounds", p.layer),
                    ));
                }
                let (exp_in, exp_out) = match p.target {
                    crate::lora::LoraTarget::QProj => (self.cfg.hidden_size, self.cfg.q_width()),
                    crate::lora::LoraTarget::KProj | crate::lora::LoraTarget::VProj => {
                        (self.cfg.hidden_size, self.cfg.kv_width())
                    }
                    crate::lora::LoraTarget::OProj => (self.cfg.q_width(), self.cfg.hidden_size),
                    crate::lora::LoraTarget::GateProj | crate::lora::LoraTarget::UpProj => {
                        (self.cfg.hidden_size, self.cfg.ffn_size)
                    }
                    crate::lora::LoraTarget::DownProj => (self.cfg.ffn_size, self.cfg.hidden_size),
                    other => {
                        return Err(crate::inkling2::shape(
                            "mock_lora",
                            format!("unsupported target {}", other.tag()),
                        ));
                    }
                };
                if p.in_dim != exp_in || p.out_dim != exp_out {
                    return Err(crate::inkling2::shape("mock_lora", "shape mismatch"));
                }
            }
            self.active_lora = Some(adapter.digest);
            Ok(())
        }
        fn reset(&mut self) {
            self.pos = 0;
        }
        fn truncate(&mut self, new_pos: usize) {
            self.pos = self.pos.min(new_pos);
        }
        fn prefill(&mut self, tokens: &[u32], _deterministic: bool) -> Result<u32, Refusal> {
            self.pos += tokens.len();
            self.prefill_tokens_total += tokens.len();
            Ok(self.next_tok)
        }
        fn prefill_with_dflash2(&mut self, tokens: &[u32]) -> Result<u32, Refusal> {
            self.pos += tokens.len();
            self.prefill_tokens_total += tokens.len();
            self.prefill_dflash_calls += 1;
            Ok(self.next_tok)
        }
        fn step_decode(&mut self, _token: u32) -> Result<u32, Refusal> {
            self.pos += 1;
            Ok(self.next_tok)
        }
        fn step_dflash2_greedy(
            &mut self,
            _anchor_token: u32,
        ) -> Result<(Vec<u32>, usize, usize), Refusal> {
            self.dflash_step_calls += 1;
            self.pos += 2;
            Ok((vec![self.next_tok, self.next_tok], 2, 1))
        }
        fn step_dflash2_sampled(
            &mut self,
            _anchor_token: u32,
            sampler: &Sampler,
            history: &History,
        ) -> Result<(Vec<u32>, usize, usize), Refusal> {
            self.dflash_sampled_step_calls += 1;
            let scores = history.penalize(sampler, &self.logits);
            let t0 = sampler.pick_scores(&scores, (self.pos + 1) as u64);
            let mut h2 = history.clone();
            h2.push(t0);
            let scores2 = h2.penalize(sampler, &self.logits);
            let t1 = sampler.pick_scores(&scores2, (self.pos + 2) as u64);
            self.pos += 2;
            Ok((vec![t0, t1], 2, 1))
        }
        fn read_last_logits(&self) -> Result<Vec<f32>, Refusal> {
            Ok(self.logits.clone())
        }
        fn export_kv_snapshot(&self) -> Result<NanbeigeKvSnapshot, Refusal> {
            // Allocate minimal valid marker bytes; real backends allocate `kv_cache_bytes_for`.
            Ok(NanbeigeKvSnapshot {
                seq_len: self.pos,
                total_layers: self.cfg.total_layers(),
                kv_width: self.cfg.kv_width(),
                kv_quant: self.kv_quant,
                k_bytes: vec![0_u8; self.pos],
                v_bytes: vec![0_u8; self.pos],
            })
        }
        fn import_kv_snapshot(&mut self, snap: &NanbeigeKvSnapshot) -> Result<(), Refusal> {
            if snap.kv_quant != self.kv_quant {
                return Err(crate::inkling2::shape("mock_snapshot", "kv_quant mismatch"));
            }
            self.import_calls += 1;
            self.pos = snap.seq_len;
            Ok(())
        }
        fn import_kv_snapshot_prefix(
            &mut self,
            snap: &NanbeigeKvSnapshot,
            copy_len: usize,
        ) -> Result<(), Refusal> {
            if snap.kv_quant != self.kv_quant {
                return Err(crate::inkling2::shape("mock_snapshot", "kv_quant mismatch"));
            }
            self.import_calls += 1;
            self.pos = copy_len.min(snap.seq_len);
            Ok(())
        }
    }

    // Separate counting wrapper using Cell so `export_kv_snapshot(&self)` and
    // `read_last_logits(&self)` record exact call counts cleanly.
    struct CountingBackend {
        inner: MockNanbeigeBackend,
        exports: std::cell::Cell<usize>,
        reads: std::cell::Cell<usize>,
    }

    impl CountingBackend {
        fn new(has_drafter: bool) -> Self {
            Self {
                inner: MockNanbeigeBackend::new(has_drafter),
                exports: std::cell::Cell::new(0),
                reads: std::cell::Cell::new(0),
            }
        }
    }

    impl NanbeigeBackend for CountingBackend {
        fn config(&self) -> &NanbeigeConfig {
            self.inner.config()
        }
        fn tokenizer(&self) -> &NanbeigeTokenizer {
            self.inner.tokenizer()
        }
        fn ctx_cap(&self) -> usize {
            self.inner.ctx_cap()
        }
        fn kv_quant(&self) -> NanbeigeKvQuant {
            self.inner.kv_quant()
        }
        fn pos(&self) -> usize {
            self.inner.pos()
        }
        fn used_gpu_bytes(&self) -> u64 {
            self.inner.used_gpu_bytes()
        }
        fn has_drafter(&self) -> bool {
            self.inner.has_drafter()
        }
        fn supports_early_loop_spec(&self) -> bool {
            self.inner.supports_early_loop_spec()
        }
        fn early_loop_prime(&mut self, token: u32) -> Result<u32, Refusal> {
            self.inner.early_loop_prime(token)
        }
        fn early_loop_step(&mut self, draft_token: u32) -> Result<(u32, u32, bool), Refusal> {
            self.inner.early_loop_step(draft_token)
        }
        fn reset(&mut self) {
            self.inner.reset();
        }
        fn truncate(&mut self, new_pos: usize) {
            self.inner.truncate(new_pos);
        }
        fn prefill(&mut self, tokens: &[u32], det: bool) -> Result<u32, Refusal> {
            self.inner.prefill(tokens, det)
        }
        fn prefill_with_dflash2(&mut self, tokens: &[u32]) -> Result<u32, Refusal> {
            self.inner.prefill_with_dflash2(tokens)
        }
        fn step_decode(&mut self, token: u32) -> Result<u32, Refusal> {
            self.inner.step_decode(token)
        }
        fn step_dflash2_greedy(&mut self, a: u32) -> Result<(Vec<u32>, usize, usize), Refusal> {
            self.inner.step_dflash2_greedy(a)
        }
        fn step_dflash2_sampled(
            &mut self,
            a: u32,
            sampler: &Sampler,
            history: &History,
        ) -> Result<(Vec<u32>, usize, usize), Refusal> {
            self.inner.step_dflash2_sampled(a, sampler, history)
        }
        fn read_last_logits(&self) -> Result<Vec<f32>, Refusal> {
            self.reads.set(self.reads.get() + 1);
            self.inner.read_last_logits()
        }
        fn export_kv_snapshot(&self) -> Result<NanbeigeKvSnapshot, Refusal> {
            self.exports.set(self.exports.get() + 1);
            self.inner.export_kv_snapshot()
        }
        fn import_kv_snapshot(&mut self, snap: &NanbeigeKvSnapshot) -> Result<(), Refusal> {
            self.inner.import_kv_snapshot(snap)
        }
        fn import_kv_snapshot_prefix(
            &mut self,
            snap: &NanbeigeKvSnapshot,
            copy_len: usize,
        ) -> Result<(), Refusal> {
            self.inner.import_kv_snapshot_prefix(snap, copy_len)
        }
    }

    #[test]
    fn prefix_snapshot_ram_cap_checked_before_export_and_skips_duplicates() {
        // 1 MiB ceiling holds at most ~5 tokens at 180,224 B/token (44 * 1024 * 4 B),
        // so a 20-token prompt (~3.44 MiB) MUST skip export BEFORE allocating GPU->host buffers.
        let opts = NanbeigeServeOpts {
            prefix_slots: 4,
            prefix_ram_mib: 1,
            ..NanbeigeServeOpts::default()
        };
        let mut model = NanbeigeServeModel::new(CountingBackend::new(false), opts);
        let prompt = vec![3_u32; 20];
        let _ = model
            .generate_cancellable(&prompt, 1, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(
            model.backend.exports.get(),
            0,
            "oversized prompt must never call export_kv_snapshot"
        );

        // With 16 MiB cap, first request exports once; identical second request hits
        // cache AND skips redundant re-export.
        let opts_ok = NanbeigeServeOpts {
            prefix_slots: 4,
            prefix_ram_mib: 16,
            ..NanbeigeServeOpts::default()
        };
        let mut model2 = NanbeigeServeModel::new(CountingBackend::new(false), opts_ok);
        let _ = model2
            .generate_cancellable(&prompt, 1, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(model2.backend.exports.get(), 1);
        let gen2 = model2
            .generate_cancellable(&prompt, 1, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(gen2.cached_tokens, 19);
        assert_eq!(
            model2.backend.exports.get(),
            1,
            "identical cached (scope, tokens) must not re-export"
        );
    }

    #[test]
    fn dflash2_live_state_is_isolated_across_scopes() {
        let opts = NanbeigeServeOpts {
            prefix_slots: 4,
            prefix_ram_mib: 64,
            ..NanbeigeServeOpts::default()
        };
        let mut model = NanbeigeServeModel::new(CountingBackend::new(true), opts);
        let scope_a = [0xAA_u8; 32];
        let scope_b = [0xBB_u8; 32];
        let shared_prefix = vec![3_u32; 20];

        // 1. Tenant B populates its own cache slot for `shared_prefix`.
        model.set_scope_digest(scope_b);
        let _ = model
            .generate_cancellable(&shared_prefix, 1, None, None, &mut |_| true)
            .unwrap();

        // 2. Tenant A runs a request with the EXACT same prefix (filling live drafter KV).
        model.set_scope_digest(scope_a);
        let mut prompt_a = shared_prefix.clone();
        prompt_a.push(4);
        let _ = model
            .generate_cancellable(&prompt_a, 1, None, None, &mut |_| true)
            .unwrap();

        // 3. Tenant B probes `shared_prefix + [5]` hitting its own cache slot.
        //    DFlash2 MUST NOT reuse Tenant A's live drafter state!
        let before_dflash_prefill = model.backend.inner.prefill_dflash_calls;
        let before_dflash_step = model.backend.inner.dflash_step_calls;
        model.set_scope_digest(scope_b);
        let mut prompt_b = shared_prefix;
        prompt_b.push(5);
        let out = model
            .generate_cancellable(&prompt_b, 4, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(out.cached_tokens, 20);
        assert_eq!(
            model.backend.inner.prefill_dflash_calls, before_dflash_prefill,
            "Tenant B must not reuse Tenant A's live drafter KV"
        );
        assert_eq!(
            model.backend.inner.dflash_step_calls, before_dflash_step,
            "DFlash2 must not run for Tenant B after another tenant owned live drafter KV"
        );
    }

    #[test]
    fn greedy_request_with_penalties_reads_logits_and_disables_dflash2() {
        let opts = NanbeigeServeOpts {
            prefix_slots: 0,
            presence_penalty: 1.5,
            ..NanbeigeServeOpts::default()
        };
        let mut model = NanbeigeServeModel::new(CountingBackend::new(true), opts);
        // Prompt contains token 3 ('a'), whose raw logit is 5.0 vs token 4 ('b') at 4.5.
        // With presence_penalty = 1.5, token 3 drops to 3.5 so token 4 MUST be picked!
        let prompt = vec![3_u32; 20];
        let mut emitted = Vec::new();
        let _ = model
            .generate_cancellable(&prompt, 3, None, None, &mut |ev| {
                if let StreamSinkEvent::Token(b, _) = ev {
                    emitted.extend_from_slice(b);
                }
                true
            })
            .unwrap();
        assert_eq!(
            model.backend.inner.dflash_step_calls, 0,
            "penalized greedy request must disable DFlash2"
        );
        assert!(
            model.backend.reads.get() >= 3,
            "penalized greedy request must read back logits"
        );
        assert_eq!(
            model.last_generated,
            vec![3, 4, 3],
            "OpenAI presence_penalty=1.5 must penalize generated token 3 below token 4 on step 2"
        );
        assert_eq!(emitted, b"aba");
    }

    #[test]
    fn long_prefill_polls_cancellation_per_chunk_and_clears_drafter_state() {
        let opts = NanbeigeServeOpts {
            prefix_slots: 0,
            ..NanbeigeServeOpts::default()
        };
        let mut model = NanbeigeServeModel::new(CountingBackend::new(true), opts);
        let prompt = vec![3_u32; 256];
        let mut polls = 0_usize;
        let out = model
            .generate_cancellable(&prompt, 4, None, None, &mut |ev| {
                if matches!(ev, StreamSinkEvent::Poll) {
                    polls += 1;
                    // Allow initial poll (1), cancel on first inter-chunk poll (2).
                    return polls < 2;
                }
                true
            })
            .unwrap();
        assert_eq!(out.tokens, 0);
        assert_eq!(
            model.backend.inner.prefill_tokens_total, 64,
            "prefill must stop after first 64-token chunk on disconnect"
        );
        assert_eq!(model.drafter_live_tokens, Vec::<u32>::new());
        assert!(model.drafter_live_scope.is_none());
    }

    #[test]
    fn hot_swap_lora_isolates_prefix_cache_disables_dflash2_and_validates_errors() {
        use std::fs;
        use std::os::unix::fs::PermissionsExt as _;

        // Without --adapter-dir, X-Slipstone-Adapter returns 501 adapter_unsupported.
        let mut no_lora =
            NanbeigeServeModel::new(MockNanbeigeBackend::new(true), NanbeigeServeOpts::default());
        assert!(!no_lora.supports_adapters());
        let err = no_lora.resolve_adapter(Some("alpha")).unwrap_err();
        assert_eq!(err.status, 501);
        assert_eq!(err.code, "adapter_unsupported");

        // Build a strict 0700 adapter directory with two real PEFT safetensors adapters.
        let tmp = std::env::temp_dir().join(format!(
            "slipstone-nanbeige-lora-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o700)).unwrap();

        let write_peft = |name: &str,
                          rank: usize,
                          fill: f32,
                          target_name: &str,
                          in_d: usize,
                          out_d: usize| {
            let dir = tmp.join(name);
            fs::create_dir_all(&dir).unwrap();
            let cfg_json = format!(
                "{{\"peft_type\":\"LORA\",\"r\":{rank},\"lora_alpha\":{rank},\"target_modules\":[\"{target_name}\"]}}"
            );
            fs::write(dir.join("adapter_config.json"), cfg_json).unwrap();
            let a_vals = vec![fill; rank * in_d];
            let b_vals = vec![fill * 0.5; out_d * rank];
            let a_bytes: Vec<u8> = a_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = b_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let a_name =
                format!("base_model.model.model.layers.0.self_attn.{target_name}.lora_A.weight");
            let b_name =
                format!("base_model.model.model.layers.0.self_attn.{target_name}.lora_B.weight");
            let hdr = format!(
                "{{\"{a_name}\":{{\"dtype\":\"F32\",\"shape\":[{rank},{in_d}],\"data_offsets\":[0,{}]}},\"{b_name}\":{{\"dtype\":\"F32\",\"shape\":[{out_d},{rank}],\"data_offsets\":[{},{}]}}}}",
                a_bytes.len(),
                a_bytes.len(),
                a_bytes.len() + b_bytes.len()
            );
            let mut st = Vec::new();
            st.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            st.extend_from_slice(hdr.as_bytes());
            st.extend_from_slice(&a_bytes);
            st.extend_from_slice(&b_bytes);
            fs::write(dir.join("adapter_model.safetensors"), st).unwrap();
        };

        // Nanbeige mock config: hidden=3072, kv_width=1024.
        write_peft("alpha", 4, 0.01, "k_proj", 3072, 1024);
        write_peft("beta", 4, 0.02, "k_proj", 3072, 1024);
        write_peft("badshape", 4, 0.01, "k_proj", 3072, 512);

        let opts = NanbeigeServeOpts {
            prefix_slots: 8,
            prefix_ram_mib: 64,
            adapter_dir: Some(tmp.clone()),
            max_adapters: 4,
            ..NanbeigeServeOpts::default()
        };
        let mut model = NanbeigeServeModel::try_new(MockNanbeigeBackend::new(true), opts).unwrap();
        assert!(model.supports_adapters());
        assert_eq!(model.loaded_adapters(), 0);

        let prompt = vec![3_u32; 24];
        model.set_scope_digest([0x11; 32]);

        // 1. Base request caches prefix and uses DFlash2.
        assert_eq!(model.resolve_adapter(None).unwrap(), None);
        let g1 = model.generate(&prompt, 4, None, &mut |_| true).unwrap();
        assert_eq!(g1.cached_tokens, 0);
        assert!(model.backend.dflash_step_calls > 0);
        let base_df_calls = model.backend.dflash_step_calls;

        // 2. Switching to adapter `alpha` MUST miss base prefix cache and disable DFlash2.
        let dig_a = model.resolve_adapter(Some("alpha")).unwrap().unwrap();
        assert_eq!(model.loaded_adapters(), 1);
        assert_eq!(model.backend.active_lora, Some(dig_a));
        let g2 = model.generate(&prompt, 4, None, &mut |_| true).unwrap();
        assert_eq!(
            g2.cached_tokens, 0,
            "adapter alpha must never hydrate from base prefix cache"
        );
        assert_eq!(
            model.backend.dflash_step_calls, base_df_calls,
            "DFlash2 must stay disabled while LoRA adapter is active"
        );

        // 3. Second request with `alpha` hits `alpha`'s own prefix cache.
        assert_eq!(model.resolve_adapter(Some("alpha")).unwrap(), Some(dig_a));
        let g3 = model.generate(&prompt, 4, None, &mut |_| true).unwrap();
        assert!(g3.cached_tokens >= 16);

        // 4. Switching to `beta` misses `alpha`'s prefix cache.
        let dig_b = model.resolve_adapter(Some("beta")).unwrap().unwrap();
        assert_ne!(dig_a, dig_b);
        let g4 = model.generate(&prompt, 4, None, &mut |_| true).unwrap();
        assert_eq!(
            g4.cached_tokens, 0,
            "adapter beta must never hydrate from adapter alpha prefix cache"
        );

        // 5. Missing adapter -> 404; incompatible shape -> 400.
        let e404 = model.resolve_adapter(Some("does-not-exist")).unwrap_err();
        assert_eq!(e404.status, 404);
        assert_eq!(e404.code, "adapter_not_found");
        let e400 = model.resolve_adapter(Some("badshape")).unwrap_err();
        assert_eq!(e400.status, 400);
        assert_eq!(e400.code, "bad_adapter");

        // 6. Switching back to base (None) clears LoRA, hits base prefix cache,
        // and safely avoids stale drafter KV on the restored prefix; a fresh base
        // prompt immediately re-enables DFlash2.
        assert_eq!(model.resolve_adapter(None).unwrap(), None);
        assert!(model.backend.active_lora.is_none());
        let g5 = model.generate(&prompt, 4, None, &mut |_| true).unwrap();
        assert!(g5.cached_tokens >= 16);
        assert_eq!(model.backend.dflash_step_calls, base_df_calls);
        let fresh_prompt = vec![4_u32; 24];
        let g6 = model
            .generate(&fresh_prompt, 4, None, &mut |_| true)
            .unwrap();
        assert_eq!(g6.cached_tokens, 0);
        assert!(model.backend.dflash_step_calls > base_df_calls);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn sampled_dflash2_and_q8_0_kv_snapshot_guard() {
        let prompt = vec![3_u32; 20];

        // 1. Without `--sampled-draft`, temperature > 0 stays on single-token decode.
        let mut off_model = NanbeigeServeModel::new(
            CountingBackend::new(true),
            NanbeigeServeOpts {
                prefix_slots: 0,
                sampled_draft: false,
                seed: Some(7),
                ..NanbeigeServeOpts::default()
            },
        );
        off_model.set_sampling(&SamplingOptions {
            temperature: Some(0.8),
            top_p: Some(0.95),
            ..SamplingOptions::default()
        });
        let _ = off_model
            .generate_cancellable(&prompt, 5, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(off_model.backend.inner.dflash_step_calls, 0);
        assert_eq!(off_model.backend.inner.dflash_sampled_step_calls, 0);

        // 2. With `--sampled-draft`, temperature > 0 dispatches `step_dflash2_sampled`
        //    (and never `step_dflash2_greedy`) and records speculative stats.
        let mut on_model = NanbeigeServeModel::new(
            CountingBackend::new(true),
            NanbeigeServeOpts {
                prefix_slots: 0,
                sampled_draft: true,
                seed: Some(7),
                ..NanbeigeServeOpts::default()
            },
        );
        on_model.set_sampling(&SamplingOptions {
            temperature: Some(0.8),
            top_p: Some(0.95),
            ..SamplingOptions::default()
        });
        let g = on_model
            .generate_cancellable(&prompt, 5, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(g.tokens, 5);
        assert_eq!(on_model.backend.inner.dflash_step_calls, 0);
        assert!(on_model.backend.inner.dflash_sampled_step_calls > 0);
        assert!(on_model.spec_rounds > 0);

        // 3. `logprobs` and `--deterministic` still disable sampled DFlash2.
        let prev_sampled = on_model.backend.inner.dflash_sampled_step_calls;
        on_model.set_logprobs_request(Some(5));
        let _ = on_model
            .generate_cancellable(&prompt, 4, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(
            on_model.backend.inner.dflash_sampled_step_calls,
            prev_sampled
        );
        on_model.set_logprobs_request(None);
        on_model.set_deterministic(true);
        let _ = on_model
            .generate_cancellable(&prompt, 4, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(
            on_model.backend.inner.dflash_sampled_step_calls,
            prev_sampled
        );

        // 4. Q8_0 KV cache uses `kv_cache_bytes_for` (~53.1% of FP16) in RAM cap
        //    check: 20 tokens = 3.44 MiB FP16 vs 1.83 MiB Q8_0, so a 2 MiB ceiling
        //    blocks FP16 export but allows Q8_0 export!
        let mut f16_be = CountingBackend::new(false);
        f16_be.inner.kv_quant = NanbeigeKvQuant::F16;
        let mut m_f16 = NanbeigeServeModel::new(
            f16_be,
            NanbeigeServeOpts {
                prefix_slots: 4,
                prefix_ram_mib: 2,
                ..NanbeigeServeOpts::default()
            },
        );
        let _ = m_f16
            .generate_cancellable(&prompt, 1, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(m_f16.backend.exports.get(), 0);

        let mut q8_be = CountingBackend::new(false);
        q8_be.inner.kv_quant = NanbeigeKvQuant::Q8_0;
        let mut m_q8 = NanbeigeServeModel::new(
            q8_be,
            NanbeigeServeOpts {
                prefix_slots: 4,
                prefix_ram_mib: 2,
                ..NanbeigeServeOpts::default()
            },
        );
        let _ = m_q8
            .generate_cancellable(&prompt, 1, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(m_q8.backend.exports.get(), 1);

        // 5. Importing a Q8_0 snapshot into an FP16 backend fails closed.
        let q8_snap = m_q8.backend.export_kv_snapshot().unwrap();
        assert_eq!(q8_snap.kv_quant, NanbeigeKvQuant::Q8_0);
        assert!(m_f16.backend.import_kv_snapshot(&q8_snap).is_err());
    }

    #[test]
    fn inline_think_replay_and_interleaved_four_agent_post_gen_kv_cache_hit() {
        // 1. Multi-turn inline `<think>...</think>` replay is byte-exact prefix-preserving.
        let make_msg = |role: &str, thinking: &str, content: &str| Message {
            role: role.to_owned(),
            content: content.to_owned(),
            thinking: thinking.to_owned(),
            ..Message::default()
        };
        let t1 = Turn {
            messages: vec![
                make_msg("system", "", "You are a Rust agent."),
                make_msg("user", "", "Fix the bug."),
            ],
            ..Turn::default()
        };
        let r1 = join_segments(&render_turn_segments(&t1));
        let t2_inline = Turn {
            messages: vec![
                make_msg("system", "", "You are a Rust agent."),
                make_msg("user", "", "Fix the bug."),
                make_msg(
                    "assistant",
                    "",
                    "<think>\nInspect line 42.\n</think>\n\nFixed!",
                ),
                make_msg("user", "", "Run cargo test."),
            ],
            ..Turn::default()
        };
        let t2_split = Turn {
            messages: vec![
                make_msg("system", "", "You are a Rust agent."),
                make_msg("user", "", "Fix the bug."),
                make_msg("assistant", "Inspect line 42.", "Fixed!"),
                make_msg("user", "", "Run cargo test."),
            ],
            ..Turn::default()
        };
        let r2_inline = join_segments(&render_turn_segments(&t2_inline));
        let r2_split = join_segments(&render_turn_segments(&t2_split));
        assert_eq!(r2_inline, r2_split);
        assert!(r2_inline.starts_with(&r1));

        // 2. Interleaved 4-agent swarm with `prefix_slots = 4` caches BOTH Turn 1
        //    prompt AND generated reply in-place (1 slot per agent, zero thrashing).
        let opts = NanbeigeServeOpts {
            prefix_slots: 4,
            prefix_ram_mib: 128,
            ..NanbeigeServeOpts::default()
        };
        let mut model = NanbeigeServeModel::new(CountingBackend::new(false), opts);
        let mut prompts = Vec::new();
        for agent in 0_u8..4 {
            let scope = [agent + 1; 32];
            model.set_scope_digest(scope);
            let mut p = vec![3_u32; 20];
            p[19] = u32::from(agent) + 4;
            let g1 = model
                .generate_cancellable(&p, 5, None, None, &mut |_| true)
                .unwrap();
            assert_eq!(g1.cached_tokens, 0);
            assert_eq!(g1.tokens, 5);
            prompts.push((scope, p));
        }
        assert_eq!(
            model.prefix_cache.len(),
            4,
            "4 agents must occupy exactly 4 upgraded post-generation slots"
        );
        // Round 2: every agent sends Turn 1 prompt + committed reply (4 tokens) + user delta.
        for (scope, mut p) in prompts {
            model.set_scope_digest(scope);
            p.extend_from_slice(&[3, 3, 3, 3, 5, 6]);
            let g2 = model
                .generate_cancellable(&p, 2, None, None, &mut |_| true)
                .unwrap();
            assert_eq!(
                g2.cached_tokens, 24,
                "interleaved agent Turn 2 must hit ALL 20 prompt + 4 committed reply tokens"
            );
        }
    }

    #[test]
    fn early_loop_self_spec_serve_dispatch_and_guards() {
        let prompt = vec![3_u32; 20];
        let mut model = NanbeigeServeModel::new(
            CountingBackend::new(false),
            NanbeigeServeOpts {
                prefix_slots: 0,
                early_loop_draft: true,
                ..NanbeigeServeOpts::default()
            },
        );
        let g = model
            .generate_cancellable(&prompt, 6, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(g.tokens, 6);
        // 1 prime + 5 pipelined steps (all 5 accepted since mock draft == next_tok).
        assert_eq!(model.backend.inner.early_prime_calls, 1);
        assert_eq!(model.backend.inner.early_step_calls, 5);
        let stats = model.speculative_stats().unwrap();
        assert_eq!(stats.rounds, 5);
        assert_eq!(stats.drafted, 5);
        assert_eq!(stats.accepted, 5);

        // Deterministic mode, logprobs, and sampling all disable early-loop self-spec.
        let prev_steps = model.backend.inner.early_step_calls;
        model.set_deterministic(true);
        let _ = model
            .generate_cancellable(&prompt, 4, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(model.backend.inner.early_step_calls, prev_steps);
        model.set_deterministic(false);

        model.set_logprobs_request(Some(5));
        let _ = model
            .generate_cancellable(&prompt, 4, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(model.backend.inner.early_step_calls, prev_steps);
        model.set_logprobs_request(None);

        model.set_sampling(&SamplingOptions {
            temperature: Some(0.7),
            ..SamplingOptions::default()
        });
        let _ = model
            .generate_cancellable(&prompt, 4, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(model.backend.inner.early_step_calls, prev_steps);

        // When a DFlash2 drafter is attached, DFlash2 takes precedence over early-loop.
        let mut with_df = NanbeigeServeModel::new(
            CountingBackend::new(true),
            NanbeigeServeOpts {
                prefix_slots: 0,
                early_loop_draft: true,
                ..NanbeigeServeOpts::default()
            },
        );
        let _ = with_df
            .generate_cancellable(&prompt, 5, None, None, &mut |_| true)
            .unwrap();
        assert!(with_df.backend.inner.dflash_step_calls > 0);
        assert_eq!(with_df.backend.inner.early_step_calls, 0);
    }

    #[test]
    fn early_loop_reject_reprime_and_committed_tokens() {
        let prompt = vec![3_u32; 20];
        let mut backend = CountingBackend::new(false);
        // Step 1 prime returns wrong draft (4 != 3 -> rejected -> forces re-prime),
        // Step 2 re-prime returns correct draft (3 == 3 -> accepted, next_draft = 4 -> rejected on step 3),
        // Step 4 re-prime returns correct draft (3 == 3 -> accepted).
        backend.inner.early_draft_queue.extend([4, 3, 4, 3, 3]);
        let mut model = NanbeigeServeModel::new(
            backend,
            NanbeigeServeOpts {
                prefix_slots: 2,
                prefix_ram_mib: 64,
                early_loop_draft: true,
                ..NanbeigeServeOpts::default()
            },
        );
        let scope = [9_u8; 32];
        model.set_scope_digest(scope);
        let g1 = model
            .generate_cancellable(&prompt, 5, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(g1.tokens, 5);
        // 4 early-loop steps after prefill's first token:
        // step 1: prime(4) -> reject -> re-prime
        // step 2: prime(3) -> accept (next_draft = 4)
        // step 3: draft(4) -> reject -> re-prime
        // step 4: prime(3) -> accept
        assert_eq!(model.backend.inner.early_prime_calls, 3);
        assert_eq!(model.backend.inner.early_step_calls, 4);
        let stats = model.speculative_stats().unwrap();
        assert_eq!(stats.rounds, 4);
        assert_eq!(stats.drafted, 4);
        assert_eq!(stats.accepted, 2);

        // Post-generation KV snapshot must record exact `committed_tokens` (20 prompt + 4 committed).
        let mut turn2 = prompt;
        turn2.extend_from_slice(&[3, 3, 3, 3, 5, 6]);
        let g2 = model
            .generate_cancellable(&turn2, 2, None, None, &mut |_| true)
            .unwrap();
        assert_eq!(
            g2.cached_tokens, 24,
            "Turn 2 must hit ALL 20 prompt + 4 committed reply tokens after early-loop rejections"
        );
    }
}
