//! Full pure-Rust Apple Silicon Metal 4 inference engine and HTTP server model
//! for **Ternary-Bonsai-2.5-27B** (`qwen35` hybrid 48× Gated DeltaNet + 16×
//! Output-Gated Full Attention + `PTQ1_0` ternary weights + `FWHT_1024`
//! Hadamard rotations + `Q4_0` KV cache up to `262,144` context).
//!
//! Zero C/C++, zero Xcode, zero external crates, `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "model dimensions are validated once at GGUF load; layer math follows qwen35 spec"
)]

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::fs::File;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use slipstone_text::api::ThinkBudgetFrame;
use slipstone_text::think_budget::ThinkBudgetConfig;

use super::bonsai_engine::{DraftRows, MtpStats};
use super::bonsai_sample::{MAX_TOP_K, SampleParams, pick, uniform, verify_speculative_step};
use super::bonsai_serve::{
    BonsaiServeOpts, SlotWrap, blank, is_white, join_segments, opens_call,
    render_delta_segments_with, render_system_segments, render_turn, render_turn_segments,
};
use super::bonsai_tok::BonsaiTokenizer;
use super::metal::{
    ARGMAX_STAGE1_BLOCKS, BONSAI_KV_Q4_ROW_BYTES, GdnMetalKernels, MAX_METAL_BATCH,
    TOPK_STAGE1_ELEMS, rope_cos_sin_batch_bytes, rope_cos_sin_bytes, rope_cos_sin_positions_bytes,
};
use super::ptq1::{
    BonsaiConfig, BonsaiGguf, EmbedWeightFormat, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_PTQ1_0,
    GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_TQ1_0, HadamardSignMode,
    HeadWeightFormat, PTQ1_0_BLOCK_BYTES, QK_PTQ1_0, TrunkLinearFormat, repack_tq1_0_to_ptq1_0,
};
use super::twig::{
    DEFAULT_TWIG_NODES, MAX_TWIG_LEVEL_WIDTH, NO_CHILD, TwigDraftLevel, TwigTree,
    sampled_retry_seed, verify_twig_deterministic, verify_twig_sampled,
};
use crate::Refusal;
use crate::ffi::metal::{Buffer, CommandBatch, Device};
use crate::inkling2::schema::{AnswerGuide, Constraint as _};
use crate::inkling2::schema_fast::Advance as _;
use crate::inkling2::serve::{
    CachePolicy, Generated, HttpError, Model, PromptDialect, SpeculativeStats, StreamSinkEvent,
    Turn, effective_execution_scope, public_system_scope_digest,
};
use crate::inkling2::shape;
use crate::sampling::{History, PenalizedLogits, Sampler, SamplingOptions, sample_guided_scores};

/// Maximum GQA split-K partitions encoded per single-token full-attention step on Metal.
const MAX_GQA_SPLITS: usize = 32;

/// Maximum GQA split-K partitions encoded per batched prefill/verify step (`B > 1`).
const MAX_GQA_SPLITS_BATCH: usize = 8;

/// Maximum native `blk.64` MTP drafts per speculative round on Metal (`B = 1 + 7 = 8`).
pub const MAX_METAL_DRAFT_LEN: usize = 7;

/// Maximum verify batch width (`1` target + `MAX_METAL_DRAFT_LEN` drafts = `8`,
/// matching both linear `k <= 7` and the default Metal 4 `Twig-8A` tree with zero
/// extra trunk scratch overhead).
const MAX_VERIFY_BATCH: usize = 1 + MAX_METAL_DRAFT_LEN;

/// Metadata for rewinding the most recent speculative round (linear or `Twig` tree).
#[derive(Clone, Debug)]
struct LastRound {
    base_pos: usize,
    win_nodes: Vec<usize>,
}

/// Hot vocabulary rows cached in the MTP drafts' compact output head (`37 MiB`).
const DRAFT_HEAD_ROWS: usize = 32_768;

fn upload_raw(
    dev: &Device,
    gguf: &BonsaiGguf,
    f: &mut File,
    name: &str,
    expected_type: u32,
    expected_dims: &[usize],
    total_bytes: &mut usize,
) -> Result<Buffer, Refusal> {
    let entry = gguf
        .tensors
        .get(name)
        .ok_or_else(|| shape("bonsai_metal_load", format!("missing tensor {name}")))?;
    if entry.ggml_type != expected_type {
        return Err(shape(
            "bonsai_metal_load",
            format!(
                "tensor {name}: expected ggml_type {expected_type}, got {}",
                entry.ggml_type
            ),
        ));
    }
    if entry.dims != expected_dims {
        return Err(shape(
            "bonsai_metal_load",
            format!(
                "tensor {name}: expected dims {expected_dims:?}, got {:?}",
                entry.dims
            ),
        ));
    }
    let bytes = gguf.read_raw(f, name)?;
    let buf = dev.buffer(bytes.len())?;
    buf.upload(&bytes)?;
    *total_bytes = total_bytes.saturating_add(buf.bytes());
    Ok(buf)
}

fn upload_f32_slice(dev: &Device, xs: &[f32], total_bytes: &mut usize) -> Result<Buffer, Refusal> {
    let mut bytes = Vec::with_capacity(xs.len().checked_mul(4).ok_or(Refusal::Size)?);
    for &v in xs {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let buf = dev.buffer(bytes.len())?;
    buf.upload(&bytes)?;
    *total_bytes = total_bytes.saturating_add(buf.bytes());
    Ok(buf)
}

fn alloc_buf(dev: &Device, bytes: usize, total_bytes: &mut usize) -> Result<Buffer, Refusal> {
    let buf = dev.buffer(bytes)?;
    *total_bytes = total_bytes.saturating_add(buf.bytes());
    Ok(buf)
}

fn alloc_zeroed(dev: &Device, bytes: usize, total_bytes: &mut usize) -> Result<Buffer, Refusal> {
    let buf = alloc_buf(dev, bytes, total_bytes)?;
    buf.zero()?;
    Ok(buf)
}

fn upload_f32_or_f16(
    dev: &Device,
    gguf: &BonsaiGguf,
    f: &mut File,
    name: &str,
    expected_dims: &[usize],
    total_bytes: &mut usize,
) -> Result<Buffer, Refusal> {
    let entry = gguf
        .tensors
        .get(name)
        .ok_or_else(|| shape("bonsai_metal_load", format!("missing tensor {name}")))?;
    if entry.dims != expected_dims {
        return Err(shape(
            "bonsai_metal_load",
            format!(
                "tensor {name}: expected dims {expected_dims:?}, got {:?}",
                entry.dims
            ),
        ));
    }
    match entry.ggml_type {
        GGML_TYPE_F32 => upload_raw(
            dev,
            gguf,
            f,
            name,
            GGML_TYPE_F32,
            expected_dims,
            total_bytes,
        ),
        GGML_TYPE_F16 => {
            let vals = gguf.read_f32_or_f16(f, name)?;
            upload_f32_slice(dev, &vals, total_bytes)
        }
        other => Err(shape(
            "bonsai_metal_load",
            format!("tensor {name}: expected F32 or F16, got ggml_type {other}"),
        )),
    }
}

/// Native F32 or F16 storage for GDN `ssm_alpha`/`ssm_beta` projections.
enum SsmGateWeights {
    F32 { alpha: Buffer, beta: Buffer },
    F16 { alpha: Buffer, beta: Buffer },
}

fn upload_ssm_gates(
    dev: &Device,
    gguf: &BonsaiGguf,
    f: &mut File,
    alpha_name: &str,
    beta_name: &str,
    expected_dims: &[usize],
    total_bytes: &mut usize,
) -> Result<SsmGateWeights, Refusal> {
    let a_ty = gguf
        .tensors
        .get(alpha_name)
        .ok_or_else(|| shape("bonsai_metal_load", format!("missing tensor {alpha_name}")))?
        .ggml_type;
    let b_ty = gguf
        .tensors
        .get(beta_name)
        .ok_or_else(|| shape("bonsai_metal_load", format!("missing tensor {beta_name}")))?
        .ggml_type;
    if a_ty == GGML_TYPE_F16 && b_ty == GGML_TYPE_F16 {
        Ok(SsmGateWeights::F16 {
            alpha: upload_raw(
                dev,
                gguf,
                f,
                alpha_name,
                GGML_TYPE_F16,
                expected_dims,
                total_bytes,
            )?,
            beta: upload_raw(
                dev,
                gguf,
                f,
                beta_name,
                GGML_TYPE_F16,
                expected_dims,
                total_bytes,
            )?,
        })
    } else {
        Ok(SsmGateWeights::F32 {
            alpha: upload_f32_or_f16(dev, gguf, f, alpha_name, expected_dims, total_bytes)?,
            beta: upload_f32_or_f16(dev, gguf, f, beta_name, expected_dims, total_bytes)?,
        })
    }
}

fn upload_trunk_linear(
    dev: &Device,
    gguf: &BonsaiGguf,
    f: &mut File,
    name: &str,
    fmt: TrunkLinearFormat,
    expected_dims: &[usize],
    total_bytes: &mut usize,
) -> Result<Buffer, Refusal> {
    match fmt {
        TrunkLinearFormat::Ptq1_0 => upload_raw(
            dev,
            gguf,
            f,
            name,
            GGML_TYPE_PTQ1_0,
            expected_dims,
            total_bytes,
        ),
        TrunkLinearFormat::Tq1_0 => {
            let entry = gguf.tensors.get(name).ok_or_else(|| {
                shape("bonsai_metal_load", format!("missing TQ1_0 tensor {name}"))
            })?;
            if entry.ggml_type != GGML_TYPE_TQ1_0 {
                return Err(shape(
                    "bonsai_metal_load",
                    format!("expected TQ1_0 tensor {name}"),
                ));
            }
            if entry.dims != expected_dims {
                return Err(shape(
                    "bonsai_metal_load",
                    format!(
                        "tensor {name}: expected dims {expected_dims:?}, got {:?}",
                        entry.dims
                    ),
                ));
            }
            let k = *entry
                .dims
                .first()
                .ok_or_else(|| shape("bonsai_metal_load", "missing k dim"))?;
            let rows = *entry
                .dims
                .get(1)
                .ok_or_else(|| shape("bonsai_metal_load", "missing rows dim"))?;
            let raw = gguf.read_raw(f, name)?;
            let repacked = repack_tq1_0_to_ptq1_0(&raw, rows, k)?;
            let buf = dev.buffer(repacked.len())?;
            buf.upload(&repacked)?;
            *total_bytes = total_bytes.saturating_add(buf.bytes());
            Ok(buf)
        }
    }
}

struct GdnLayerWeights {
    attn_norm: Buffer,
    attn_qkv: Buffer,
    attn_gate: Buffer,
    ssm_gates: SsmGateWeights,
    ssm_a: Buffer,
    ssm_dt_bias: Buffer,
    ssm_conv1d: Buffer,
    ssm_norm: Buffer,
    ssm_out: Buffer,
    post_attn_norm: Buffer,
    ffn_gate: Buffer,
    ffn_up: Buffer,
    ffn_down: Buffer,
}

struct FullAttnLayerWeights {
    attn_norm: Buffer,
    attn_q: Buffer,
    attn_k: Buffer,
    attn_v: Buffer,
    attn_q_norm: Buffer,
    attn_k_norm: Buffer,
    attn_output: Buffer,
    post_attn_norm: Buffer,
    ffn_gate: Buffer,
    ffn_up: Buffer,
    ffn_down: Buffer,
}

enum TrunkLayer {
    Gdn {
        w: GdnLayerWeights,
        gdn_idx: usize,
    },
    FullAttn {
        w: FullAttnLayerWeights,
        attn_idx: usize,
    },
}

impl TrunkLayer {
    const fn attn_norm(&self) -> &Buffer {
        match self {
            Self::Gdn { w, .. } => &w.attn_norm,
            Self::FullAttn { w, .. } => &w.attn_norm,
        }
    }

    const fn post_attn_norm(&self) -> &Buffer {
        match self {
            Self::Gdn { w, .. } => &w.post_attn_norm,
            Self::FullAttn { w, .. } => &w.post_attn_norm,
        }
    }

    const fn ffn_gate(&self) -> &Buffer {
        match self {
            Self::Gdn { w, .. } => &w.ffn_gate,
            Self::FullAttn { w, .. } => &w.ffn_gate,
        }
    }

    const fn ffn_up(&self) -> &Buffer {
        match self {
            Self::Gdn { w, .. } => &w.ffn_up,
            Self::FullAttn { w, .. } => &w.ffn_up,
        }
    }

    const fn ffn_down(&self) -> &Buffer {
        match self {
            Self::Gdn { w, .. } => &w.ffn_down,
            Self::FullAttn { w, .. } => &w.ffn_down,
        }
    }
}

struct MtpWeights {
    enorm: Buffer,
    hnorm: Buffer,
    eh_proj: Buffer,
    attn_norm: Buffer,
    attn_q: Buffer,
    attn_k: Buffer,
    attn_v: Buffer,
    attn_q_norm: Buffer,
    attn_k_norm: Buffer,
    attn_output: Buffer,
    post_attn_norm: Buffer,
    ffn_gate: Buffer,
    ffn_up: Buffer,
    ffn_down: Buffer,
    shared_head_norm: Buffer,
}

struct MetalDraftHead {
    w: Buffer,
    ids: Buffer,
    logits: Buffer,
    row_bytes: usize,
    rows: DraftRows,
}

struct MtpState {
    w: MtpWeights,
    kv: Q4KvLayer,
    head: MetalDraftHead,
}

/// Adaptive MTP draft-length policy calibrated to Apple Silicon timings.
///
/// Compares plain `B = 1` decode against batched `B = 1 + k` verify rounds
/// (using Metal 4 MPP timings when `has_mpp` is true and more conservative
/// MSL 3.2 `simdgroup_half8x8` timings on pre-M5 GPUs) so high-acceptance
/// regions run deep chains while low-acceptance regions drop cleanly back to
/// `B = 1` (with periodic probing to recover).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetalDraftPolicy {
    accept: [f32; MAX_METAL_DRAFT_LEN],
    plain_streak: u32,
    verify_base_ms: f32,
    draft_step_ms: f32,
}

impl MetalDraftPolicy {
    const PRIOR: f32 = 0.80;
    const STEP: f32 = 1.0 / 16.0;
    /// Plain `B = 1` decode baseline (ms on Apple M6).
    const PLAIN_MS: f32 = 61.0;
    /// Metal 4 MPP `B = 2..=8` trunk verify base time (ms on Apple M6).
    const VERIFY_BASE_MS_MPP: f32 = 74.0;
    /// Marginal cost of one `blk.64` `Q4_0` draft + `B = 1 + k` MPP verify step (ms).
    const DRAFT_STEP_MS_MPP: f32 = 7.8;
    /// Conservative MSL 3.2 `simdgroup_half8x8` fallback verify base time (ms).
    const VERIFY_BASE_MS_SGH: f32 = 160.0;
    /// Marginal cost of one `blk.64` draft + `B = 1 + k` fallback verify step (ms).
    const DRAFT_STEP_MS_SGH: f32 = 10.0;
    /// Expected ping-pong GDN rollback + MTP KV refresh cost on partial accept (ms).
    const ROLLBACK_MS: f32 = 2.5;
    /// Re-probe speculation after this many consecutive plain steps.
    const PROBE_EVERY: u32 = 16;

    /// Construct a policy calibrated for Metal 4 MPP (`has_mpp = true`) or the
    /// MSL 3.2 `simdgroup_half8x8` fallback (`has_mpp = false`).
    #[must_use]
    pub const fn for_backend(has_mpp: bool) -> Self {
        Self {
            accept: [Self::PRIOR; MAX_METAL_DRAFT_LEN],
            plain_streak: 0,
            verify_base_ms: if has_mpp {
                Self::VERIFY_BASE_MS_MPP
            } else {
                Self::VERIFY_BASE_MS_SGH
            },
            draft_step_ms: if has_mpp {
                Self::DRAFT_STEP_MS_MPP
            } else {
                Self::DRAFT_STEP_MS_SGH
            },
        }
    }

    /// Pick the draft count in `0..=max` maximizing expected tokens per ms.
    #[must_use]
    pub fn pick(&self, max: usize) -> usize {
        let cap = max.min(MAX_METAL_DRAFT_LEN);
        if cap == 0 {
            return 0;
        }
        let mut best_k = 0_usize;
        let mut best_rate = 1.0_f32 / Self::PLAIN_MS;
        let mut chain = 1.0_f32;
        let mut tokens = 1.0_f32;
        for (i, &q) in self.accept.iter().enumerate().take(cap) {
            let k = i + 1;
            chain *= q;
            tokens += chain;
            let time = self.verify_base_ms
                + self.draft_step_ms * k as f32
                + Self::ROLLBACK_MS * (1.0 - chain);
            let rate = tokens / time;
            if rate > best_rate {
                best_k = k;
                best_rate = rate;
            }
        }
        if best_k == 0 && self.plain_streak >= Self::PROBE_EVERY {
            return cap.min(4);
        }
        best_k
    }

    /// Update the chain acceptance estimates after a round (`drafted` proposed, `accepted` kept).
    pub fn observe(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            self.plain_streak = self.plain_streak.saturating_add(1);
            return;
        }
        self.plain_streak = 0;
        for (i, q) in self.accept.iter_mut().enumerate() {
            if i < accepted {
                *q += Self::STEP * (1.0 - *q);
            } else if i == accepted && i < drafted {
                *q -= Self::STEP * *q;
            } else {
                *q += (Self::STEP / 8.0) * (Self::PRIOR - *q);
            }
        }
    }
}

impl Default for MetalDraftPolicy {
    fn default() -> Self {
        Self::for_backend(true)
    }
}

struct GdnLayerState {
    conv_hist0: Buffer,
    conv_hist1: Option<Buffer>,
    ssm_state0: Buffer,
    ssm_state1: Option<Buffer>,
    replay_qkv: Option<Buffer>,
    replay_decay: Option<Buffer>,
    replay_beta: Option<Buffer>,
}

impl GdnLayerState {
    fn conv(&self, bank: usize) -> Result<&Buffer, Refusal> {
        if bank == 0 {
            Ok(&self.conv_hist0)
        } else {
            self.conv_hist1
                .as_ref()
                .ok_or_else(|| shape("bonsai_metal_gdn", "secondary GDN conv bank requires MTP"))
        }
    }

    fn ssm(&self, bank: usize) -> Result<&Buffer, Refusal> {
        if bank == 0 {
            Ok(&self.ssm_state0)
        } else {
            self.ssm_state1
                .as_ref()
                .ok_or_else(|| shape("bonsai_metal_gdn", "secondary GDN ssm bank requires MTP"))
        }
    }

    fn replay_qkv(&self) -> Result<&Buffer, Refusal> {
        self.replay_qkv
            .as_ref()
            .ok_or_else(|| shape("bonsai_metal_gdn", "GDN replay_qkv requires MTP"))
    }

    fn replay_decay(&self) -> Result<&Buffer, Refusal> {
        self.replay_decay
            .as_ref()
            .ok_or_else(|| shape("bonsai_metal_gdn", "GDN replay_decay requires MTP"))
    }

    fn replay_beta(&self) -> Result<&Buffer, Refusal> {
        self.replay_beta
            .as_ref()
            .ok_or_else(|| shape("bonsai_metal_gdn", "GDN replay_beta requires MTP"))
    }
}

struct Q4KvLayer {
    k: Buffer,
    v: Buffer,
}

struct Scratch {
    tok_ids_buf: Buffer,  // [MAX_VERIFY_BATCH] u32
    rope_cs: Buffer,      // [MAX_METAL_BATCH, rope_dim/2] float2
    h: Buffer,            // [MAX_METAL_BATCH, 5120] f32
    norm_x: Buffer,       // [MAX_METAL_BATCH, 5120] f32
    rot_x: Buffer,        // [MAX_METAL_BATCH, 5120] f32
    proj_out: Buffer,     // [MAX_METAL_BATCH, 5120] f32
    gdn_qkv: Buffer,      // [MAX_METAL_BATCH, 10240] f32
    gdn_conv: Buffer,     // [MAX_METAL_BATCH, 10240] f32
    gdn_q_norm: Buffer,   // [MAX_METAL_BATCH, 2048] f32
    gdn_k_norm: Buffer,   // [MAX_METAL_BATCH, 2048] f32
    gdn_z: Buffer,        // [MAX_METAL_BATCH, 6144] f32
    gdn_decay: Buffer,    // [MAX_METAL_BATCH, 48] f32
    gdn_beta: Buffer,     // [MAX_METAL_BATCH, 48] f32
    gdn_y: Buffer,        // [MAX_METAL_BATCH, 6144] f32
    gdn_ng: Buffer,       // [MAX_METAL_BATCH, 6144] f32
    rot_6144: Buffer,     // [MAX_METAL_BATCH, 6144] f32
    q_full: Buffer,       // [MAX_METAL_BATCH, 12288] f32
    q_buf: Buffer,        // [MAX_METAL_BATCH, 6144] f32
    gate_buf: Buffer,     // [MAX_METAL_BATCH, 6144] f32
    k_raw: Buffer,        // [MAX_METAL_BATCH, 1024] f32
    v_raw: Buffer,        // [MAX_METAL_BATCH, 1024] f32
    part_m: Buffer,       // [MAX_METAL_BATCH, 24 * MAX_GQA_SPLITS_BATCH] f32
    part_l: Buffer,       // [MAX_METAL_BATCH, 24 * MAX_GQA_SPLITS_BATCH] f32
    part_o: Buffer,       // [MAX_METAL_BATCH, 24 * MAX_GQA_SPLITS_BATCH * 256] f32
    attn_out: Buffer,     // [MAX_METAL_BATCH, 6144] f32
    ffn_mid: Buffer,      // [MAX_METAL_BATCH, 17408] f32
    rot_17408: Buffer,    // [MAX_METAL_BATCH, 17408] f32
    h_nextn: Buffer,      // [MAX_METAL_BATCH, 5120] f32
    pending_h: Buffer,    // [5120] f32
    mtp_embd: Buffer,     // [MAX_METAL_BATCH, 5120] f32
    mtp_h_in: Buffer,     // [MAX_METAL_BATCH, 5120] f32
    mtp_concat: Buffer,   // [MAX_METAL_BATCH, 10240] f32
    mtp_h: Buffer,        // [MAX_METAL_BATCH, 5120] f32
    mtp_h_out: Buffer,    // [5120] f32
    mtp_h_tree: Buffer,   // [MAX_VERIFY_BATCH, 5120] f32
    logits: Buffer,       // [MAX_VERIFY_BATCH, vocab] f32
    am_val: Buffer,       // [MAX_VERIFY_BATCH * ARGMAX_STAGE1_BLOCKS] f32
    am_idx: Buffer,       // [MAX_VERIFY_BATCH * ARGMAX_STAGE1_BLOCKS] u32
    am_out: Buffer,       // [MAX_VERIFY_BATCH] u32
    topk_cand_v: Buffer,  // [MAX_VERIFY_BATCH * topk_blocks * MAX_TOP_K] f32
    topk_cand_i: Buffer,  // [MAX_VERIFY_BATCH * topk_blocks * MAX_TOP_K] u32
    topk_val: Buffer,     // [MAX_VERIFY_BATCH * MAX_TOP_K] f32
    topk_id: Buffer,      // [MAX_VERIFY_BATCH * MAX_TOP_K] u32
    draft_q_prob: Buffer, // [MAX_VERIFY_BATCH * MAX_TOP_K] f32
    draft_q_id: Buffer,   // [MAX_VERIFY_BATCH * MAX_TOP_K] u32
    logits_raw: RefCell<Vec<u8>>,
}

/// Saved recurrent GDN states + active `Q4_0` KV rows (+ optional MTP KV & `pending_h`)
/// at a sequence prefix.
#[derive(Debug)]
pub struct BonsaiMetalSnapshot {
    pos: usize,
    model_tag: u64,
    hidden: usize,
    num_kv_heads: usize,
    has_mtp: bool,
    gdn_conv: Vec<Vec<u8>>,
    gdn_ssm: Vec<Vec<u8>>,
    kv_k: Vec<Vec<u8>>,
    kv_v: Vec<Vec<u8>>,
    pending_h: Vec<u8>,
    mtp_kv_k: Vec<u8>,
    mtp_kv_v: Vec<u8>,
}

impl BonsaiMetalSnapshot {
    /// Committed token count captured by this snapshot.
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Total host bytes held by this snapshot.
    #[must_use]
    pub fn bytes(&self) -> usize {
        let sum = |vv: &[Vec<u8>]| vv.iter().map(Vec::len).sum::<usize>();
        sum(&self.gdn_conv)
            + sum(&self.gdn_ssm)
            + sum(&self.kv_k)
            + sum(&self.kv_v)
            + self.pending_h.len()
            + self.mtp_kv_k.len()
            + self.mtp_kv_v.len()
    }
}

struct MetalLoraPairGpu {
    layer: usize,
    target: crate::lora::LoraTarget,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
    a: Buffer,
    b: Buffer,
}

struct MetalLoraGpu {
    digest: [u8; 32],
    pairs: Vec<MetalLoraPairGpu>,
    scratch_h: Buffer,
    ffn_gate_tmp: Option<Buffer>,
    ffn_up_tmp: Option<Buffer>,
}

impl MetalLoraGpu {
    fn find(&self, layer: usize, target: crate::lora::LoraTarget) -> Option<&MetalLoraPairGpu> {
        self.pairs
            .binary_search_by_key(&(layer, target), |p| (p.layer, p.target))
            .ok()
            .and_then(|idx| self.pairs.get(idx))
    }

    fn has_ffn_gate_or_up(&self, layer: usize) -> bool {
        self.find(layer, crate::lora::LoraTarget::GateProj)
            .is_some()
            || self.find(layer, crate::lora::LoraTarget::UpProj).is_some()
    }

    fn zeroize(&self) {
        let zero_buf = |buf: &Buffer| {
            let n = buf.bytes();
            if n > 0 {
                let zeros = vec![0_u8; n];
                let _ = buf.upload(&zeros);
            }
        };
        for p in &self.pairs {
            zero_buf(&p.a);
            zero_buf(&p.b);
        }
        zero_buf(&self.scratch_h);
    }
}

/// Pure-Rust Apple Silicon Metal 4 engine for `qwen35` 27B ternary models
/// (`Ternary-Bonsai-2.5-27B` `PTQ1_0` and `LoyalAI/loyal-6gb` `TQ1_0`/`Q2_K`/`Q3_K`).
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent runtime engine toggles and GGUF rotation metadata flags"
)]
pub struct BonsaiMetalEngine {
    device: Device,
    kernels: GdnMetalKernels,
    cfg: BonsaiConfig,
    trunk_format: TrunkLinearFormat,
    embed_format: EmbedWeightFormat,
    head_format: HeadWeightFormat,
    embed_inverse_rotated: bool,
    trunk_rotated: bool,
    head_rotated: bool,
    model_tag: u64,
    model_fingerprint: [u8; 32],
    max_seq: usize,
    pos: usize,
    /// Active ping-pong bank (`0` or `1`) holding committed GDN recurrent states.
    gdn_bank: usize,
    /// Set when a Metal batch faults or is cancelled mid-step so recurrent
    /// state cannot be silently reused without an explicit `reset` or `restore_prefix`.
    dirty: bool,
    token_embd: Buffer,
    output_norm: Buffer,
    output_w: Buffer,
    signs_5120: Buffer,
    signs_6144: Buffer,
    signs_17408: Buffer,
    layers: Vec<TrunkLayer>,
    gdn_states: Vec<GdnLayerState>,
    attn_kv: Vec<Q4KvLayer>,
    mtp: Option<MtpState>,
    scratch: Scratch,
    mtp_stats: MtpStats,
    draft_policy: MetalDraftPolicy,
    sampler: Option<(SampleParams, u64)>,
    sampled_draft: bool,
    /// Strictly monotonic retry epoch incremented on `rewind_round`, `reset`, and
    /// `restore_raw` so a persisting `DraftHead` never shares sampled RNG streams
    /// across revisited sequence positions with the same request seed.
    sampled_retry_epoch: u64,
    tree_draft: bool,
    tree_alt_branches: usize,
    last_row: usize,
    valid_logits_rows: usize,
    last_round: Option<LastRound>,
    active_lora: Option<MetalLoraGpu>,
    deterministic: bool,
    gpu_bytes: usize,
}

impl core::fmt::Debug for BonsaiMetalEngine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BonsaiMetalEngine")
            .field("max_seq", &self.max_seq)
            .field("pos", &self.pos)
            .field("gpu_bytes", &self.gpu_bytes)
            .finish_non_exhaustive()
    }
}

impl BonsaiMetalEngine {
    /// Load `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` directly onto Metal 4 with
    /// a `Q4_0` KV cache sized for `max_seq` tokens (up to `262,144`), loading
    /// the native `blk.64` MTP head whenever present.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on GGUF validation error, OOM, or Metal load failure.
    pub fn load(device: Device, gguf_path: &Path, max_seq: usize) -> Result<Self, Refusal> {
        Self::load_with_options(device, gguf_path, max_seq, true)
    }

    /// Load `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` directly onto Metal 4 with
    /// optional `blk.64` MTP loading (`enable_mtp = false` skips `blk.64` weights,
    /// MTP KV cache, and the 32K-row draft head to save GPU memory).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on GGUF validation error, OOM, or Metal load failure.
    pub fn load_with_options(
        device: Device,
        gguf_path: &Path,
        max_seq: usize,
        enable_mtp: bool,
    ) -> Result<Self, Refusal> {
        let (gguf, mut f, gguf_stamp) = BonsaiGguf::open_with_file(gguf_path)?;
        let cfg = gguf.cfg.clone();
        if max_seq == 0 || max_seq > cfg.context_length {
            return Err(shape(
                "bonsai_metal_load",
                "max_seq must be in 1..=context_length",
            ));
        }
        if cfg.hidden != 5120
            || cfg.ffn_dim != 17408
            || cfg.vocab_size == 0
            || cfg.trunk_layers == 0
            || cfg.full_attn_interval == 0
            || cfg.num_q_heads != 24
            || cfg.num_kv_heads != 4
            || cfg.head_dim != 256
            || cfg.rope_dim == 0
            || cfg.rope_dim > cfg.head_dim
            || !cfg.rope_dim.is_multiple_of(2)
            || !cfg.rms_norm_eps.is_finite()
            || cfg.rms_norm_eps <= 0.0
            || !cfg.rope_freq_base.is_finite()
            || cfg.rope_freq_base <= 0.0
            || cfg.ssm_group_count != 16
            || cfg.ssm_time_step_rank != 48
            || cfg.ssm_state_size != 128
            || cfg.ssm_conv_kernel != 4
            || cfg.ssm_inner_size != 6144
        {
            return Err(shape(
                "bonsai_metal_load",
                "unexpected Bonsai 2.5 architecture dimensions or hyperparameters",
            ));
        }

        let kernels = GdnMetalKernels::compile(&device)?;
        let mut gpu_bytes = 0_usize;

        let trunk_format = gguf.trunk_linear_format()?;
        let embed_format = gguf.embed_weight_format()?;
        let head_format = gguf.head_weight_format()?;
        let mp = format!("blk.{}", cfg.trunk_layers);
        let will_load_mtp = enable_mtp
            && cfg.mtp_layers > 0
            && gguf
                .tensors
                .contains_key(&format!("{mp}.nextn.eh_proj.weight"));
        if will_load_mtp
            && (embed_format != EmbedWeightFormat::Ptq1_0
                || head_format != HeadWeightFormat::Ptq1_0)
        {
            return Err(shape(
                "bonsai_metal_load",
                "MTP speculative head currently requires PTQ1_0 token_embd.weight and output.weight",
            ));
        }

        let embed_inverse_rotated = cfg.inverse_weights.contains("token_embd.weight");
        let head_rotated = cfg.rotated_weights.contains("output.weight");
        if embed_format == EmbedWeightFormat::Ptq1_0
            && (!embed_inverse_rotated || cfg.hadamard_sign_mode != HadamardSignMode::Explicit)
        {
            return Err(shape(
                "bonsai_metal_load",
                "PTQ1_0 embeddings require inverse-rotated weights with explicit pre-Hadamard signs",
            ));
        }
        let mut rotated_trunk_count = 0_usize;
        let mut total_trunk_linear = 0_usize;
        for il in 0..cfg.trunk_layers {
            let is_full = (il + 1).is_multiple_of(cfg.full_attn_interval);
            let names: &[&str] = if is_full {
                &[
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "ffn_gate.weight",
                    "ffn_up.weight",
                    "ffn_down.weight",
                ]
            } else {
                &[
                    "attn_qkv.weight",
                    "attn_gate.weight",
                    "ssm_out.weight",
                    "ffn_gate.weight",
                    "ffn_up.weight",
                    "ffn_down.weight",
                ]
            };
            for suffix in names {
                total_trunk_linear += 1;
                if cfg.rotated_weights.contains(&format!("blk.{il}.{suffix}")) {
                    rotated_trunk_count += 1;
                }
            }
        }
        let trunk_rotated = if rotated_trunk_count == total_trunk_linear {
            true
        } else if rotated_trunk_count == 0 {
            false
        } else {
            return Err(shape(
                "bonsai_metal_load",
                "mixed rotated/unrotated trunk linear projections are unsupported",
            ));
        };

        let hid = cfg.hidden;
        let ffn = cfg.ffn_dim;
        let vocab = cfg.vocab_size;
        let conv_c = 2 * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size;
        let d_inner = cfg.ssm_inner_size;
        let q_full_dim = cfg.num_q_heads * 2 * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;

        let token_embd = upload_raw(
            &device,
            &gguf,
            &mut f,
            "token_embd.weight",
            match embed_format {
                EmbedWeightFormat::Ptq1_0 => GGML_TYPE_PTQ1_0,
                EmbedWeightFormat::Q2K => GGML_TYPE_Q2_K,
            },
            &[hid, vocab],
            &mut gpu_bytes,
        )?;
        let output_norm = upload_f32_or_f16(
            &device,
            &gguf,
            &mut f,
            "output_norm.weight",
            &[hid],
            &mut gpu_bytes,
        )?;
        let output_w = upload_raw(
            &device,
            &gguf,
            &mut f,
            "output.weight",
            match head_format {
                HeadWeightFormat::Ptq1_0 => GGML_TYPE_PTQ1_0,
                HeadWeightFormat::Q3K => GGML_TYPE_Q3_K,
            },
            &[hid, vocab],
            &mut gpu_bytes,
        )?;

        let need_signs = cfg.hadamard_sign_mode != HadamardSignMode::Identity
            && (trunk_rotated || head_rotated || embed_inverse_rotated);
        let load_signs = |width: usize,
                          msg: &'static str,
                          bytes: &mut usize|
         -> Result<(Vec<f32>, Buffer), Refusal> {
            if let Some(vals) = cfg.signs_by_width.get(&width).filter(|v| v.len() == width) {
                let buf = upload_f32_slice(&device, vals, bytes)?;
                Ok((vals.clone(), buf))
            } else if !need_signs {
                let ones = vec![1.0_f32; width];
                let buf = upload_f32_slice(&device, &ones, bytes)?;
                Ok((ones, buf))
            } else {
                Err(shape("bonsai_metal_load", msg))
            }
        };
        let (s5120_vec, signs_5120) = load_signs(
            5120,
            "missing or invalid 5120 Hadamard signs",
            &mut gpu_bytes,
        )?;
        let (_s6144_vec, signs_6144) = load_signs(
            6144,
            "missing or invalid 6144 Hadamard signs",
            &mut gpu_bytes,
        )?;
        let (_s17408_vec, signs_17408) = load_signs(
            17408,
            "missing or invalid 17408 Hadamard signs",
            &mut gpu_bytes,
        )?;

        // Compute a lightweight FNV-1a model identity tag over architecture, RoPE/norm
        // hyperparameters, weight formats, Hadamard signs, and a slice of `output_norm`
        // weights so `restore_prefix` refuses snapshots taken from different checkpoints.
        let mut model_tag = 0xcbf2_9ce4_8422_2325_u64;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                model_tag ^= u64::from(b);
                model_tag = model_tag.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&(cfg.vocab_size as u64).to_le_bytes());
        mix(&(cfg.trunk_layers as u64).to_le_bytes());
        mix(&(cfg.hidden as u64).to_le_bytes());
        mix(&(cfg.rope_dim as u64).to_le_bytes());
        mix(&cfg.rope_freq_base.to_bits().to_le_bytes());
        mix(&cfg.rms_norm_eps.to_bits().to_le_bytes());
        mix(&[
            match trunk_format {
                TrunkLinearFormat::Ptq1_0 => 1,
                TrunkLinearFormat::Tq1_0 => 2,
            },
            match embed_format {
                EmbedWeightFormat::Ptq1_0 => 1,
                EmbedWeightFormat::Q2K => 2,
            },
            match head_format {
                HeadWeightFormat::Ptq1_0 => 1,
                HeadWeightFormat::Q3K => 2,
            },
            match cfg.hadamard_sign_mode {
                HadamardSignMode::Identity => 0,
                HadamardSignMode::Explicit => 1,
                HadamardSignMode::ExplicitPost => 2,
            },
            u8::from(embed_inverse_rotated),
            u8::from(trunk_rotated),
            u8::from(head_rotated),
        ]);
        for &v in s5120_vec.iter().take(64) {
            mix(&v.to_bits().to_le_bytes());
        }
        let mut norm_head = [0_u8; 64];
        output_norm.download_at(0, &mut norm_head)?;
        mix(&norm_head);

        let keep = cfg.ssm_conv_kernel - 1;
        let kv_layer_bytes = cfg
            .num_kv_heads
            .checked_mul(max_seq)
            .and_then(|n| n.checked_mul(BONSAI_KV_Q4_ROW_BYTES))
            .ok_or(Refusal::Size)?;

        let mut layers = Vec::with_capacity(cfg.trunk_layers);
        let mut gdn_states = Vec::new();
        let mut attn_kv = Vec::new();

        for il in 0..cfg.trunk_layers {
            let is_full = (il + 1).is_multiple_of(cfg.full_attn_interval);
            let p = format!("blk.{il}");
            if is_full {
                let attn_idx = attn_kv.len();
                let w = FullAttnLayerWeights {
                    attn_norm: upload_f32_or_f16(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_norm.weight"),
                        &[hid],
                        &mut gpu_bytes,
                    )?,
                    attn_q: upload_trunk_linear(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_q.weight"),
                        trunk_format,
                        &[hid, q_full_dim],
                        &mut gpu_bytes,
                    )?,
                    attn_k: upload_trunk_linear(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_k.weight"),
                        trunk_format,
                        &[hid, kv_dim],
                        &mut gpu_bytes,
                    )?,
                    attn_v: upload_trunk_linear(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_v.weight"),
                        trunk_format,
                        &[hid, kv_dim],
                        &mut gpu_bytes,
                    )?,
                    attn_q_norm: upload_f32_or_f16(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_q_norm.weight"),
                        &[cfg.head_dim],
                        &mut gpu_bytes,
                    )?,
                    attn_k_norm: upload_f32_or_f16(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_k_norm.weight"),
                        &[cfg.head_dim],
                        &mut gpu_bytes,
                    )?,
                    attn_output: upload_trunk_linear(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_output.weight"),
                        trunk_format,
                        &[d_inner, hid],
                        &mut gpu_bytes,
                    )?,
                    post_attn_norm: upload_f32_or_f16(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.post_attention_norm.weight"),
                        &[hid],
                        &mut gpu_bytes,
                    )?,
                    ffn_gate: upload_trunk_linear(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_gate.weight"),
                        trunk_format,
                        &[hid, ffn],
                        &mut gpu_bytes,
                    )?,
                    ffn_up: upload_trunk_linear(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_up.weight"),
                        trunk_format,
                        &[hid, ffn],
                        &mut gpu_bytes,
                    )?,
                    ffn_down: upload_trunk_linear(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_down.weight"),
                        trunk_format,
                        &[ffn, hid],
                        &mut gpu_bytes,
                    )?,
                };
                attn_kv.push(Q4KvLayer {
                    k: alloc_buf(&device, kv_layer_bytes, &mut gpu_bytes)?,
                    v: alloc_buf(&device, kv_layer_bytes, &mut gpu_bytes)?,
                });
                layers.push(TrunkLayer::FullAttn { w, attn_idx });
            } else {
                let gdn_idx = gdn_states.len();
                let w = GdnLayerWeights {
                    attn_norm: upload_f32_or_f16(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_norm.weight"),
                        &[hid],
                        &mut gpu_bytes,
                    )?,
                    attn_qkv: upload_trunk_linear(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_qkv.weight"),
                        trunk_format,
                        &[hid, conv_c],
                        &mut gpu_bytes,
                    )?,
                    attn_gate: upload_trunk_linear(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_gate.weight"),
                        trunk_format,
                        &[hid, d_inner],
                        &mut gpu_bytes,
                    )?,
                    ssm_gates: upload_ssm_gates(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_alpha.weight"),
                        &format!("{p}.ssm_beta.weight"),
                        &[hid, cfg.ssm_time_step_rank],
                        &mut gpu_bytes,
                    )?,
                    ssm_a: upload_f32_or_f16(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_a"),
                        &[cfg.ssm_time_step_rank],
                        &mut gpu_bytes,
                    )?,
                    ssm_dt_bias: upload_f32_or_f16(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_dt.bias"),
                        &[cfg.ssm_time_step_rank],
                        &mut gpu_bytes,
                    )?,
                    ssm_conv1d: upload_f32_or_f16(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_conv1d.weight"),
                        &[cfg.ssm_conv_kernel, conv_c],
                        &mut gpu_bytes,
                    )?,
                    ssm_norm: upload_f32_or_f16(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_norm.weight"),
                        &[cfg.ssm_state_size],
                        &mut gpu_bytes,
                    )?,
                    ssm_out: upload_trunk_linear(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_out.weight"),
                        trunk_format,
                        &[d_inner, hid],
                        &mut gpu_bytes,
                    )?,
                    post_attn_norm: upload_f32_or_f16(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.post_attention_norm.weight"),
                        &[hid],
                        &mut gpu_bytes,
                    )?,
                    ffn_gate: upload_trunk_linear(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_gate.weight"),
                        trunk_format,
                        &[hid, ffn],
                        &mut gpu_bytes,
                    )?,
                    ffn_up: upload_trunk_linear(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_up.weight"),
                        trunk_format,
                        &[hid, ffn],
                        &mut gpu_bytes,
                    )?,
                    ffn_down: upload_trunk_linear(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_down.weight"),
                        trunk_format,
                        &[ffn, hid],
                        &mut gpu_bytes,
                    )?,
                };
                let ssm_bytes =
                    cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
                let conv_bytes = keep * conv_c * 4;
                gdn_states.push(GdnLayerState {
                    conv_hist0: alloc_zeroed(&device, conv_bytes, &mut gpu_bytes)?,
                    conv_hist1: if will_load_mtp {
                        Some(alloc_zeroed(&device, conv_bytes, &mut gpu_bytes)?)
                    } else {
                        None
                    },
                    ssm_state0: alloc_zeroed(&device, ssm_bytes, &mut gpu_bytes)?,
                    ssm_state1: if will_load_mtp {
                        Some(alloc_zeroed(&device, ssm_bytes, &mut gpu_bytes)?)
                    } else {
                        None
                    },
                    replay_qkv: if will_load_mtp {
                        Some(alloc_buf(
                            &device,
                            MAX_VERIFY_BATCH * conv_c * 4,
                            &mut gpu_bytes,
                        )?)
                    } else {
                        None
                    },
                    replay_decay: if will_load_mtp {
                        Some(alloc_buf(
                            &device,
                            MAX_VERIFY_BATCH * cfg.ssm_time_step_rank * 4,
                            &mut gpu_bytes,
                        )?)
                    } else {
                        None
                    },
                    replay_beta: if will_load_mtp {
                        Some(alloc_buf(
                            &device,
                            MAX_VERIFY_BATCH * cfg.ssm_time_step_rank * 4,
                            &mut gpu_bytes,
                        )?)
                    } else {
                        None
                    },
                });
                layers.push(TrunkLayer::Gdn { w, gdn_idx });
            }
        }

        // Load optional native blk.64 Q4_0 MTP head + compact 32K DraftHead.
        let mtp = if will_load_mtp {
            let mtp_w = MtpWeights {
                enorm: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.nextn.enorm.weight"),
                    GGML_TYPE_F32,
                    &[hid],
                    &mut gpu_bytes,
                )?,
                hnorm: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.nextn.hnorm.weight"),
                    GGML_TYPE_F32,
                    &[hid],
                    &mut gpu_bytes,
                )?,
                eh_proj: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.nextn.eh_proj.weight"),
                    GGML_TYPE_Q4_0,
                    &[2 * hid, hid],
                    &mut gpu_bytes,
                )?,
                attn_norm: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_norm.weight"),
                    GGML_TYPE_F32,
                    &[hid],
                    &mut gpu_bytes,
                )?,
                attn_q: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_q.weight"),
                    GGML_TYPE_Q4_0,
                    &[hid, q_full_dim],
                    &mut gpu_bytes,
                )?,
                attn_k: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_k.weight"),
                    GGML_TYPE_Q4_0,
                    &[hid, kv_dim],
                    &mut gpu_bytes,
                )?,
                attn_v: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_v.weight"),
                    GGML_TYPE_Q4_0,
                    &[hid, kv_dim],
                    &mut gpu_bytes,
                )?,
                attn_q_norm: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_q_norm.weight"),
                    GGML_TYPE_F32,
                    &[cfg.head_dim],
                    &mut gpu_bytes,
                )?,
                attn_k_norm: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_k_norm.weight"),
                    GGML_TYPE_F32,
                    &[cfg.head_dim],
                    &mut gpu_bytes,
                )?,
                attn_output: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_output.weight"),
                    GGML_TYPE_Q4_0,
                    &[d_inner, hid],
                    &mut gpu_bytes,
                )?,
                post_attn_norm: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.post_attention_norm.weight"),
                    GGML_TYPE_F32,
                    &[hid],
                    &mut gpu_bytes,
                )?,
                ffn_gate: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.ffn_gate.weight"),
                    GGML_TYPE_Q4_0,
                    &[hid, ffn],
                    &mut gpu_bytes,
                )?,
                ffn_up: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.ffn_up.weight"),
                    GGML_TYPE_Q4_0,
                    &[hid, ffn],
                    &mut gpu_bytes,
                )?,
                ffn_down: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.ffn_down.weight"),
                    GGML_TYPE_Q4_0,
                    &[ffn, hid],
                    &mut gpu_bytes,
                )?,
                shared_head_norm: upload_raw(
                    &device,
                    &gguf,
                    &mut f,
                    &format!("{mp}.nextn.shared_head_norm.weight"),
                    GGML_TYPE_F32,
                    &[hid],
                    &mut gpu_bytes,
                )?,
            };
            let mtp_kv = Q4KvLayer {
                k: alloc_buf(&device, kv_layer_bytes, &mut gpu_bytes)?,
                v: alloc_buf(&device, kv_layer_bytes, &mut gpu_bytes)?,
            };
            let head_rows = DraftRows::new(vocab, DRAFT_HEAD_ROWS);
            let n_head = head_rows.tok_of.len();
            let row_bytes = (hid / QK_PTQ1_0) * PTQ1_0_BLOCK_BYTES;
            let head_bytes = n_head * row_bytes;
            let mut init_w = vec![0_u8; head_bytes];
            output_w.download_at(0, &mut init_w)?;
            let head_w = alloc_buf(&device, head_bytes, &mut gpu_bytes)?;
            head_w.upload(&init_w)?;
            let mut init_ids = Vec::with_capacity(n_head * 4);
            for &id in &head_rows.tok_of {
                init_ids.extend_from_slice(&id.to_le_bytes());
            }
            let head_ids = alloc_buf(&device, n_head * 4, &mut gpu_bytes)?;
            head_ids.upload(&init_ids)?;
            let head_logits =
                alloc_buf(&device, MAX_TWIG_LEVEL_WIDTH * n_head * 4, &mut gpu_bytes)?;
            Some(MtpState {
                w: mtp_w,
                kv: mtp_kv,
                head: MetalDraftHead {
                    w: head_w,
                    ids: head_ids,
                    logits: head_logits,
                    row_bytes,
                    rows: head_rows,
                },
            })
        } else {
            None
        };

        let mb = MAX_METAL_BATCH;
        // Hash the exact same open GGUF file descriptor used for header + tensor reads
        // (eliminates pathname-swap races and keeps OS page cache warm).
        let model_fingerprint = gguf.fingerprint_sha256_file(&mut f, &gguf_stamp)?;
        drop(f);

        let rope_bytes = mb * (cfg.rope_dim / 2) * 8;
        let rope_cs = alloc_buf(&device, rope_bytes, &mut gpu_bytes)?;
        let gqa_part_slots = (mb * MAX_GQA_SPLITS_BATCH).max(MAX_GQA_SPLITS);
        let scratch = Scratch {
            tok_ids_buf: alloc_zeroed(&device, MAX_VERIFY_BATCH * 4, &mut gpu_bytes)?,
            rope_cs,
            h: alloc_buf(&device, mb * hid * 4, &mut gpu_bytes)?,
            norm_x: alloc_buf(&device, mb * hid * 4, &mut gpu_bytes)?,
            rot_x: alloc_buf(&device, mb * hid * 4, &mut gpu_bytes)?,
            proj_out: alloc_buf(&device, mb * hid * 4, &mut gpu_bytes)?,
            gdn_qkv: alloc_buf(&device, mb * conv_c * 4, &mut gpu_bytes)?,
            gdn_conv: alloc_buf(&device, mb * conv_c * 4, &mut gpu_bytes)?,
            gdn_q_norm: alloc_buf(
                &device,
                mb * cfg.ssm_group_count * cfg.ssm_state_size * 4,
                &mut gpu_bytes,
            )?,
            gdn_k_norm: alloc_buf(
                &device,
                mb * cfg.ssm_group_count * cfg.ssm_state_size * 4,
                &mut gpu_bytes,
            )?,
            gdn_z: alloc_buf(&device, mb * d_inner * 4, &mut gpu_bytes)?,
            gdn_decay: alloc_buf(&device, mb * cfg.ssm_time_step_rank * 4, &mut gpu_bytes)?,
            gdn_beta: alloc_buf(&device, mb * cfg.ssm_time_step_rank * 4, &mut gpu_bytes)?,
            gdn_y: alloc_buf(&device, mb * d_inner * 4, &mut gpu_bytes)?,
            gdn_ng: alloc_buf(&device, mb * d_inner * 4, &mut gpu_bytes)?,
            rot_6144: alloc_buf(&device, mb * d_inner * 4, &mut gpu_bytes)?,
            q_full: alloc_buf(&device, mb * q_full_dim * 4, &mut gpu_bytes)?,
            q_buf: alloc_buf(&device, mb * d_inner * 4, &mut gpu_bytes)?,
            gate_buf: alloc_buf(&device, mb * d_inner * 4, &mut gpu_bytes)?,
            k_raw: alloc_buf(&device, mb * kv_dim * 4, &mut gpu_bytes)?,
            v_raw: alloc_buf(&device, mb * kv_dim * 4, &mut gpu_bytes)?,
            part_m: alloc_buf(
                &device,
                cfg.num_q_heads * gqa_part_slots * 4,
                &mut gpu_bytes,
            )?,
            part_l: alloc_buf(
                &device,
                cfg.num_q_heads * gqa_part_slots * 4,
                &mut gpu_bytes,
            )?,
            part_o: alloc_buf(
                &device,
                cfg.num_q_heads * gqa_part_slots * cfg.head_dim * 4,
                &mut gpu_bytes,
            )?,
            attn_out: alloc_buf(&device, mb * d_inner * 4, &mut gpu_bytes)?,
            ffn_mid: alloc_buf(&device, mb * ffn * 4, &mut gpu_bytes)?,
            rot_17408: alloc_buf(&device, mb * ffn * 4, &mut gpu_bytes)?,
            h_nextn: alloc_buf(&device, mb * hid * 4, &mut gpu_bytes)?,
            pending_h: alloc_zeroed(&device, hid * 4, &mut gpu_bytes)?,
            mtp_embd: alloc_buf(&device, mb * hid * 4, &mut gpu_bytes)?,
            mtp_h_in: alloc_buf(&device, mb * hid * 4, &mut gpu_bytes)?,
            mtp_concat: alloc_buf(&device, mb * 2 * hid * 4, &mut gpu_bytes)?,
            mtp_h: alloc_buf(&device, mb * hid * 4, &mut gpu_bytes)?,
            mtp_h_out: alloc_buf(&device, hid * 4, &mut gpu_bytes)?,
            mtp_h_tree: alloc_buf(&device, MAX_VERIFY_BATCH * hid * 4, &mut gpu_bytes)?,
            logits: alloc_buf(&device, MAX_VERIFY_BATCH * vocab * 4, &mut gpu_bytes)?,
            am_val: alloc_buf(
                &device,
                MAX_VERIFY_BATCH * ARGMAX_STAGE1_BLOCKS * 4,
                &mut gpu_bytes,
            )?,
            am_idx: alloc_buf(
                &device,
                MAX_VERIFY_BATCH * ARGMAX_STAGE1_BLOCKS * 4,
                &mut gpu_bytes,
            )?,
            am_out: alloc_buf(&device, MAX_VERIFY_BATCH * 4, &mut gpu_bytes)?,
            topk_cand_v: alloc_buf(
                &device,
                MAX_VERIFY_BATCH * vocab.div_ceil(TOPK_STAGE1_ELEMS) * MAX_TOP_K * 4,
                &mut gpu_bytes,
            )?,
            topk_cand_i: alloc_buf(
                &device,
                MAX_VERIFY_BATCH * vocab.div_ceil(TOPK_STAGE1_ELEMS) * MAX_TOP_K * 4,
                &mut gpu_bytes,
            )?,
            topk_val: alloc_buf(&device, MAX_VERIFY_BATCH * MAX_TOP_K * 4, &mut gpu_bytes)?,
            topk_id: alloc_buf(&device, MAX_VERIFY_BATCH * MAX_TOP_K * 4, &mut gpu_bytes)?,
            draft_q_prob: alloc_buf(&device, MAX_VERIFY_BATCH * MAX_TOP_K * 4, &mut gpu_bytes)?,
            draft_q_id: alloc_buf(&device, MAX_VERIFY_BATCH * MAX_TOP_K * 4, &mut gpu_bytes)?,
            logits_raw: RefCell::new(vec![0_u8; vocab * 4]),
        };

        let has_mpp = kernels.has_mpp();
        Ok(Self {
            device,
            kernels,
            cfg,
            trunk_format,
            embed_format,
            head_format,
            embed_inverse_rotated,
            trunk_rotated,
            head_rotated,
            model_tag,
            model_fingerprint,
            max_seq,
            pos: 0,
            gdn_bank: 0,
            dirty: false,
            token_embd,
            output_norm,
            output_w,
            signs_5120,
            signs_6144,
            signs_17408,
            layers,
            gdn_states,
            attn_kv,
            mtp,
            scratch,
            mtp_stats: MtpStats::default(),
            draft_policy: MetalDraftPolicy::for_backend(has_mpp),
            sampler: None,
            sampled_draft: false,
            sampled_retry_epoch: 0,
            tree_draft: false,
            tree_alt_branches: 0,
            last_row: 0,
            valid_logits_rows: 0,
            last_round: None,
            active_lora: None,
            deterministic: false,
            gpu_bytes,
        })
    }

    /// Enable or disable `SamePath` / `Vosti` deterministic single-token FP32 prefill
    /// invariance so cold prefill and any prefix-cache split produce bit-identical logits.
    pub const fn set_deterministic(&mut self, enabled: bool) {
        self.deterministic = enabled;
    }

    /// Whether `SamePath` deterministic execution is active.
    #[must_use]
    pub const fn is_deterministic(&self) -> bool {
        self.deterministic
    }

    /// Whether a hot-swap LoRA adapter is currently bound to this engine.
    #[must_use]
    pub const fn has_active_lora(&self) -> bool {
        self.active_lora.is_some()
    }

    /// Content digest of the currently active Metal `LoRA` adapter, if any.
    #[must_use]
    pub fn active_lora_digest(&self) -> Option<[u8; 32]> {
        self.active_lora.as_ref().map(|l| l.digest)
    }

    /// Overwrite active GPU LoRA buffers with zeros and unbind the adapter
    /// without mutating immutable base weights.
    pub fn clear_active_lora(&mut self) {
        if let Some(lora) = self.active_lora.take() {
            lora.zeroize();
        }
    }

    /// Validate and upload a hot-swap [`crate::lora::LoraAdapter`] onto Metal
    /// shared memory (no-op if the same content digest is already bound).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal::Shape`] if any pair references an out-of-range layer
    /// or mismatched projection dimensions, or [`Refusal::Metal`] on allocation
    /// failure.
    pub fn set_active_lora(&mut self, adapter: &crate::lora::LoraAdapter) -> Result<(), Refusal> {
        if self
            .active_lora
            .as_ref()
            .is_some_and(|cur| cur.digest == adapter.digest)
        {
            return Ok(());
        }
        let hid = self.cfg.hidden;
        let ffn = self.cfg.ffn_dim;
        let conv_c = 10_240_usize;
        let d_inner = self.cfg.ssm_inner_size;
        let q_full_dim = self.cfg.num_q_heads * 2 * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;

        let mut needs_ffn_tmp = false;
        let mut gpu_pairs = Vec::with_capacity(adapter.pairs.len());
        for pair in &adapter.pairs {
            let Some(layer) = self.layers.get(pair.layer) else {
                return Err(shape(
                    "bonsai_metal_lora",
                    format!(
                        "layer {} out of bounds (n_layers={})",
                        pair.layer,
                        self.layers.len()
                    ),
                ));
            };
            let (exp_in, exp_out) = match (layer, pair.target) {
                (TrunkLayer::Gdn { .. }, crate::lora::LoraTarget::InProjQkv) => (hid, conv_c),
                (TrunkLayer::Gdn { .. }, crate::lora::LoraTarget::InProjZ) => (hid, d_inner),
                (TrunkLayer::Gdn { .. }, crate::lora::LoraTarget::OutProj)
                | (TrunkLayer::FullAttn { .. }, crate::lora::LoraTarget::OProj) => (d_inner, hid),
                (TrunkLayer::FullAttn { .. }, crate::lora::LoraTarget::QProj) => (hid, q_full_dim),
                (TrunkLayer::FullAttn { .. }, crate::lora::LoraTarget::KProj)
                | (TrunkLayer::FullAttn { .. }, crate::lora::LoraTarget::VProj) => (hid, kv_dim),
                (_, crate::lora::LoraTarget::GateProj | crate::lora::LoraTarget::UpProj) => {
                    needs_ffn_tmp = true;
                    (hid, ffn)
                }
                (_, crate::lora::LoraTarget::DownProj) => (ffn, hid),
                _ => {
                    return Err(shape(
                        "bonsai_metal_lora",
                        format!(
                            "layer {} target {} incompatible with block type",
                            pair.layer,
                            pair.target.tag()
                        ),
                    ));
                }
            };
            if pair.in_dim != exp_in || pair.out_dim != exp_out {
                return Err(shape(
                    "bonsai_metal_lora",
                    format!(
                        "layer {} {} shape [{}x{}] != expected [{}x{}]",
                        pair.layer,
                        pair.target.tag(),
                        pair.in_dim,
                        pair.out_dim,
                        exp_in,
                        exp_out
                    ),
                ));
            }
            let a_bytes: Vec<u8> = pair.a.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = pair.b.iter().flat_map(|v| v.to_le_bytes()).collect();
            let a_buf = self.device.buffer(a_bytes.len())?;
            a_buf.upload(&a_bytes)?;
            let b_buf = self.device.buffer(b_bytes.len())?;
            b_buf.upload(&b_bytes)?;
            gpu_pairs.push(MetalLoraPairGpu {
                layer: pair.layer,
                target: pair.target,
                rank: pair.rank,
                in_dim: pair.in_dim,
                out_dim: pair.out_dim,
                scale: pair.scale,
                a: a_buf,
                b: b_buf,
            });
        }
        let scratch_h = self
            .device
            .buffer(MAX_METAL_BATCH * crate::lora::MAX_LORA_RANK * 4)?;
        let (ffn_gate_tmp, ffn_up_tmp) = if needs_ffn_tmp {
            let nbytes = MAX_METAL_BATCH * ffn * 4;
            (
                Some(self.device.buffer(nbytes)?),
                Some(self.device.buffer(nbytes)?),
            )
        } else {
            (None, None)
        };
        self.clear_active_lora();
        self.active_lora = Some(MetalLoraGpu {
            digest: adapter.digest,
            pairs: gpu_pairs,
            scratch_h,
            ffn_gate_tmp,
            ffn_up_tmp,
        });
        Ok(())
    }

    fn maybe_apply_lora(
        &self,
        batch: &mut CommandBatch<'_>,
        layer: usize,
        target: crate::lora::LoraTarget,
        x: &Buffer,
        y: &Buffer,
        n_tokens: usize,
    ) -> Result<(), Refusal> {
        let Some(lora) = &self.active_lora else {
            return Ok(());
        };
        let Some(pair) = lora.find(layer, target) else {
            return Ok(());
        };
        self.kernels.encode_lora_add_f32(
            batch,
            x,
            &pair.a,
            &pair.b,
            &lora.scratch_h,
            y,
            n_tokens,
            pair.in_dim,
            pair.out_dim,
            pair.rank,
            pair.scale,
        )
    }

    /// Validated model configuration.
    #[must_use]
    pub const fn config(&self) -> &BonsaiConfig {
        &self.cfg
    }

    /// Whether the native `blk.64` `Q4_0` MTP speculative drafter is loaded.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Whether Metal 4 matrix-unit (`mpp::tensor_ops::matmul2d`) pipelines are active.
    #[must_use]
    pub const fn has_mpp(&self) -> bool {
        self.kernels.has_mpp()
    }

    /// Configure device-side sampling (`None` = greedy argmax; `Some((params, seed))`
    /// runs exact `bonsai_top_k` on GPU and deterministic position-seeded draws).
    ///
    /// # Errors
    ///
    /// `Shape` if `params` is invalid (`!params.valid()`).
    pub fn set_sampler(&mut self, sampler: Option<(SampleParams, u64)>) -> Result<(), Refusal> {
        if let Some((p, _)) = sampler
            && !p.valid()
        {
            return Err(shape("bonsai_metal_sampler", "invalid sampling parameters"));
        }
        self.sampler = sampler;
        Ok(())
    }

    /// Enable or disable Leviathan/Chen sampled MTP drafting (`0.80 * temp`
    /// open-support proposal `Q` with exact rejection/residual verification
    /// preserving the batched verifier's target distribution) whenever
    /// a device sampler is active.
    pub const fn set_sampled_draft(&mut self, enabled: bool) {
        self.sampled_draft = enabled;
    }

    /// Enable or disable `Twig` factorized token-level tree speculative
    /// verification (branches top-2 children per level over up to 16 nodes with
    /// zero extra GDN state buffers and exact target-distribution preservation).
    pub const fn set_tree_draft(&mut self, enabled: bool) {
        self.tree_draft = enabled;
    }

    /// Whether `Twig` tree speculative verification is enabled.
    #[must_use]
    pub const fn tree_draft(&self) -> bool {
        self.tree_draft
    }

    /// Cumulative speculative rounds where a `Twig` alternate (non-primary) branch
    /// rescued a rejected primary draft.
    #[must_use]
    pub const fn tree_alt_branches(&self) -> usize {
        self.tree_alt_branches
    }

    /// Cumulative speculative decoding counters since engine load (preserved
    /// across [`Self::reset`] so server telemetry stays cumulative across cold
    /// turns; call [`Self::reset_mtp_stats`] to zero explicitly).
    #[must_use]
    pub const fn mtp_stats(&self) -> MtpStats {
        self.mtp_stats
    }

    /// Zero the cumulative speculative decoding counters.
    pub fn reset_mtp_stats(&mut self) {
        self.mtp_stats = MtpStats::default();
        self.tree_alt_branches = 0;
    }

    /// Row index in `scratch.logits` produced for the most recently returned token.
    #[must_use]
    pub const fn last_row(&self) -> usize {
        self.last_row
    }

    /// Current sequence position (number of committed tokens).
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Context length allocated for this engine.
    #[must_use]
    pub const fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Total GPU buffer bytes allocated by weights, states, KV cache, and scratch.
    #[must_use]
    pub const fn gpu_bytes(&self) -> usize {
        self.gpu_bytes
    }

    /// Exact host byte count a prefix snapshot at `pos` tokens will consume.
    #[must_use]
    pub fn snapshot_bytes_for(&self, pos: usize) -> usize {
        let gdn_bytes: usize = self
            .gdn_states
            .iter()
            .map(|st| st.conv_hist0.bytes().saturating_add(st.ssm_state0.bytes()))
            .sum();
        let kv_layers = self.attn_kv.len() + usize::from(self.mtp.is_some());
        let kv_per_tok = kv_layers
            .saturating_mul(2)
            .saturating_mul(self.cfg.num_kv_heads)
            .saturating_mul(BONSAI_KV_Q4_ROW_BYTES);
        let pending_bytes = if self.mtp.is_some() {
            self.scratch.pending_h.bytes()
        } else {
            0
        };
        gdn_bytes
            .saturating_add(pending_bytes)
            .saturating_add(kv_per_tok.saturating_mul(pos))
    }

    /// Reset sequence position to `0` and zero all 48 GDN recurrent states + `pending_h`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] if a Metal command buffer is still in flight.
    pub fn reset(&mut self) -> Result<(), Refusal> {
        for st in &self.gdn_states {
            st.conv_hist0.zero()?;
            st.ssm_state0.zero()?;
        }
        self.scratch.pending_h.zero()?;
        self.gdn_bank = 0;
        self.pos = 0;
        self.dirty = false;
        self.last_row = 0;
        self.valid_logits_rows = 0;
        self.last_round = None;
        self.sampled_retry_epoch = self.sampled_retry_epoch.wrapping_add(1);
        Ok(())
    }

    fn ensure_clean(&self, op: &'static str) -> Result<(), Refusal> {
        if self.dirty {
            return Err(shape(
                op,
                "engine state invalidated by earlier fault or cancellation; call reset() or restore_prefix()",
            ));
        }
        Ok(())
    }

    fn encode_embed_host(
        &self,
        batch: &mut CommandBatch<'_>,
        tok_ids: &[u32],
        out: &Buffer,
    ) -> Result<(), Refusal> {
        let hid = self.cfg.hidden;
        let vocab = self.cfg.vocab_size;
        match self.embed_format {
            EmbedWeightFormat::Ptq1_0 => {
                if let [single] = tok_ids {
                    self.kernels.encode_embed_ptq1_fwht_inv(
                        batch,
                        &self.token_embd,
                        &self.signs_5120,
                        out,
                        *single,
                        vocab,
                        hid,
                    )
                } else {
                    self.kernels.encode_embed_ptq1_fwht_inv_b(
                        batch,
                        &self.token_embd,
                        &self.signs_5120,
                        out,
                        tok_ids,
                        vocab,
                        hid,
                    )
                }
            }
            EmbedWeightFormat::Q2K => {
                self.kernels.encode_embed_q2_k_b(
                    batch,
                    &self.token_embd,
                    out,
                    tok_ids,
                    vocab,
                    hid,
                )?;
                if self.embed_inverse_rotated {
                    let inv_mode = match self.cfg.hadamard_sign_mode {
                        HadamardSignMode::Identity => HadamardSignMode::Identity,
                        HadamardSignMode::Explicit => HadamardSignMode::ExplicitPost,
                        HadamardSignMode::ExplicitPost => HadamardSignMode::Explicit,
                    };
                    self.kernels.encode_fwht_1024_mode_b(
                        batch,
                        out,
                        &self.signs_5120,
                        &self.scratch.rot_x,
                        hid,
                        tok_ids.len(),
                        inv_mode,
                        None,
                    )?;
                    self.kernels.encode_copy_f32(
                        batch,
                        out,
                        &self.scratch.rot_x,
                        0,
                        0,
                        tok_ids.len() * hid,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Original trunk quantization format stored in the GGUF file (`TQ1_0` checkpoints
    /// are losslessly bit-exact repacked into `PTQ1_0` at load time for fused SwiGLU and
    /// Metal 4 MPP32 Tensor Core acceleration).
    #[must_use]
    pub const fn trunk_format(&self) -> TrunkLinearFormat {
        self.trunk_format
    }

    fn encode_trunk_linear(
        &self,
        batch: &mut CommandBatch<'_>,
        w: &Buffer,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
        k: usize,
        bs: usize,
    ) -> Result<(), Refusal> {
        // Both native `PTQ1_0` and bit-exact repacked `TQ1_0 -> PTQ1_0` trunk weights
        // execute the fast `PTQ1_0` GEMV / Metal 4 MPP32 GEMM pipeline.
        if bs == 1 {
            self.kernels.encode_ptq1_0_gemv(batch, w, x, y, rows, k)
        } else {
            self.kernels
                .encode_ptq1_0_gemm_b(batch, w, x, y, rows, k, bs)
        }
    }

    fn encode_trunk_ffn_swiglu(
        &self,
        batch: &mut CommandBatch<'_>,
        layer_idx: usize,
        layer: &TrunkLayer,
        x_in: &Buffer,
        bs: usize,
    ) -> Result<(), Refusal> {
        let hid = self.cfg.hidden;
        let ffn = self.cfg.ffn_dim;
        if let Some(lora) = self
            .active_lora
            .as_ref()
            .filter(|l| l.has_ffn_gate_or_up(layer_idx))
            && let (Some(g_tmp), Some(u_tmp)) = (&lora.ffn_gate_tmp, &lora.ffn_up_tmp)
        {
            self.encode_trunk_linear(batch, layer.ffn_gate(), x_in, g_tmp, ffn, hid, bs)?;
            self.maybe_apply_lora(
                batch,
                layer_idx,
                crate::lora::LoraTarget::GateProj,
                &self.scratch.norm_x,
                g_tmp,
                bs,
            )?;
            self.encode_trunk_linear(batch, layer.ffn_up(), x_in, u_tmp, ffn, hid, bs)?;
            self.maybe_apply_lora(
                batch,
                layer_idx,
                crate::lora::LoraTarget::UpProj,
                &self.scratch.norm_x,
                u_tmp,
                bs,
            )?;
            self.kernels
                .encode_swiglu(batch, g_tmp, u_tmp, &self.scratch.ffn_mid, bs * ffn)
        } else if bs == 1 {
            self.kernels.encode_ptq1_0_gemv_swiglu(
                batch,
                layer.ffn_gate(),
                layer.ffn_up(),
                x_in,
                &self.scratch.ffn_mid,
                ffn,
                hid,
            )
        } else {
            self.kernels.encode_ptq1_0_gemm_swiglu_b(
                batch,
                layer.ffn_gate(),
                layer.ffn_up(),
                x_in,
                &self.scratch.ffn_mid,
                ffn,
                hid,
                bs,
            )
        }
    }

    fn encode_ssm_gates(
        &self,
        batch: &mut CommandBatch<'_>,
        w: &GdnLayerWeights,
        norm_x: &Buffer,
        decay_out: &Buffer,
        beta_out: &Buffer,
        nv: usize,
        hid: usize,
        bs: usize,
    ) -> Result<(), Refusal> {
        match &w.ssm_gates {
            SsmGateWeights::F32 { alpha, beta } => {
                if bs == 1 {
                    self.kernels.encode_gdn_alpha_beta_decay(
                        batch,
                        alpha,
                        beta,
                        norm_x,
                        &w.ssm_a,
                        &w.ssm_dt_bias,
                        decay_out,
                        beta_out,
                        nv,
                        hid,
                    )
                } else {
                    self.kernels.encode_gdn_alpha_beta_decay_b(
                        batch,
                        alpha,
                        beta,
                        norm_x,
                        &w.ssm_a,
                        &w.ssm_dt_bias,
                        decay_out,
                        beta_out,
                        nv,
                        hid,
                        bs,
                    )
                }
            }
            SsmGateWeights::F16 { alpha, beta } => self.kernels.encode_gdn_alpha_beta_decay_f16_b(
                batch,
                alpha,
                beta,
                norm_x,
                &w.ssm_a,
                &w.ssm_dt_bias,
                decay_out,
                beta_out,
                nv,
                hid,
                bs,
            ),
        }
    }

    fn encode_head_linear(&self, batch: &mut CommandBatch<'_>, bs: usize) -> Result<(), Refusal> {
        let hid = self.cfg.hidden;
        let head_in = if self.head_rotated {
            self.kernels.encode_fwht_1024_mode_b(
                batch,
                &self.scratch.h_nextn,
                &self.signs_5120,
                &self.scratch.rot_x,
                hid,
                bs,
                self.cfg.hadamard_sign_mode,
                None,
            )?;
            &self.scratch.rot_x
        } else {
            &self.scratch.h_nextn
        };
        match self.head_format {
            HeadWeightFormat::Ptq1_0 => {
                if bs == 1 {
                    self.kernels.encode_ptq1_0_gemv(
                        batch,
                        &self.output_w,
                        head_in,
                        &self.scratch.logits,
                        self.cfg.vocab_size,
                        hid,
                    )
                } else {
                    self.kernels.encode_ptq1_0_gemm_b(
                        batch,
                        &self.output_w,
                        head_in,
                        &self.scratch.logits,
                        self.cfg.vocab_size,
                        hid,
                        bs,
                    )
                }
            }
            HeadWeightFormat::Q3K => self.kernels.encode_q3_k_gemv_b(
                batch,
                &self.output_w,
                head_in,
                &self.scratch.logits,
                self.cfg.vocab_size,
                hid,
                bs,
            ),
        }
    }

    /// Encode one token forward pass through all 64 trunk layers (+ optional LM
    /// head and deterministic GPU argmax) into `batch`.
    fn encode_token(
        &self,
        batch: &mut CommandBatch<'_>,
        tok_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<(), Refusal> {
        let hid = self.cfg.hidden;
        let ffn = self.cfg.ffn_dim;
        let eps = self.cfg.rms_norm_eps;
        let conv_c = 10_240_usize;
        let d_inner = self.cfg.ssm_inner_size; // 6144
        let nk = self.cfg.ssm_group_count; // 16
        let nv = self.cfg.ssm_time_step_rank; // 48
        let ssm_hd = self.cfg.ssm_state_size; // 128
        let q_scale = 1.0_f32 / (ssm_hd as f32).sqrt();
        let keep = self.cfg.ssm_conv_kernel - 1;
        let rope_cs =
            rope_cos_sin_bytes(self.cfg.rope_dim, pos, f64::from(self.cfg.rope_freq_base));
        let seq_len = pos + 1;
        let n_splits = seq_len.div_ceil(64).clamp(1, MAX_GQA_SPLITS);

        self.encode_embed_host(batch, &[tok_id], &self.scratch.h)?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if layer_idx == 0 {
                self.kernels.encode_rmsnorm(
                    batch,
                    &self.scratch.h,
                    layer.attn_norm(),
                    &self.scratch.norm_x,
                    1,
                    hid,
                    eps,
                )?;
            } else {
                self.kernels.encode_residual_rmsnorm(
                    batch,
                    &self.scratch.h,
                    &self.scratch.proj_out,
                    layer.attn_norm(),
                    &self.scratch.norm_x,
                    1,
                    hid,
                    eps,
                )?;
            }
            let x_in = if self.trunk_rotated {
                self.kernels.encode_fwht_1024_mode_b(
                    batch,
                    &self.scratch.norm_x,
                    &self.signs_5120,
                    &self.scratch.rot_x,
                    hid,
                    1,
                    self.cfg.hadamard_sign_mode,
                    None,
                )?;
                &self.scratch.rot_x
            } else {
                &self.scratch.norm_x
            };

            match layer {
                TrunkLayer::Gdn { w, gdn_idx } => {
                    let st = self.gdn_states.get(*gdn_idx).ok_or(Refusal::Size)?;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_qkv,
                        x_in,
                        &self.scratch.gdn_qkv,
                        conv_c,
                        hid,
                        1,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::InProjQkv,
                        &self.scratch.norm_x,
                        &self.scratch.gdn_qkv,
                        1,
                    )?;
                    let bank = self.gdn_bank;
                    self.kernels.encode_conv_silu(
                        batch,
                        &self.scratch.gdn_qkv,
                        st.conv(bank)?,
                        &w.ssm_conv1d,
                        &self.scratch.gdn_conv,
                        conv_c,
                        keep,
                    )?;
                    self.encode_ssm_gates(
                        batch,
                        w,
                        &self.scratch.norm_x,
                        &self.scratch.gdn_decay,
                        &self.scratch.gdn_beta,
                        nv,
                        hid,
                        1,
                    )?;
                    let qk_bytes = nk * ssm_hd * 4;
                    self.kernels.encode_qk_l2norm_pair_b(
                        batch,
                        &self.scratch.gdn_conv,
                        &self.scratch.gdn_q_norm,
                        &self.scratch.gdn_k_norm,
                        nk,
                        ssm_hd,
                        conv_c,
                        1,
                        eps,
                        q_scale,
                    )?;
                    self.kernels.encode_gdn_step_v_offset(
                        batch,
                        st.ssm(bank)?,
                        &self.scratch.gdn_q_norm,
                        &self.scratch.gdn_k_norm,
                        &self.scratch.gdn_conv,
                        qk_bytes * 2,
                        &self.scratch.gdn_decay,
                        &self.scratch.gdn_beta,
                        &self.scratch.gdn_y,
                        nk,
                        nv,
                        ssm_hd,
                        true,
                    )?;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_gate,
                        x_in,
                        &self.scratch.gdn_z,
                        d_inner,
                        hid,
                        1,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::InProjZ,
                        &self.scratch.norm_x,
                        &self.scratch.gdn_z,
                        1,
                    )?;
                    self.kernels.encode_norm_gate(
                        batch,
                        &self.scratch.gdn_y,
                        &self.scratch.gdn_z,
                        &w.ssm_norm,
                        &self.scratch.gdn_ng,
                        nv,
                        ssm_hd,
                        eps,
                    )?;
                    let ssm_in = if self.trunk_rotated {
                        self.kernels.encode_fwht_1024_mode_b(
                            batch,
                            &self.scratch.gdn_ng,
                            &self.signs_6144,
                            &self.scratch.rot_6144,
                            d_inner,
                            1,
                            self.cfg.hadamard_sign_mode,
                            self.cfg.gdn_v_grouped.then_some((ssm_hd, nk, nv / nk)),
                        )?;
                        &self.scratch.rot_6144
                    } else {
                        &self.scratch.gdn_ng
                    };
                    self.encode_trunk_linear(
                        batch,
                        &w.ssm_out,
                        ssm_in,
                        &self.scratch.proj_out,
                        hid,
                        d_inner,
                        1,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::OutProj,
                        &self.scratch.gdn_ng,
                        &self.scratch.proj_out,
                        1,
                    )?;
                }
                TrunkLayer::FullAttn { w, attn_idx } => {
                    let kv = self.attn_kv.get(*attn_idx).ok_or(Refusal::Size)?;
                    let q_full_dim = self.cfg.num_q_heads * 2 * self.cfg.head_dim;
                    let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_q,
                        x_in,
                        &self.scratch.q_full,
                        q_full_dim,
                        hid,
                        1,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::QProj,
                        &self.scratch.norm_x,
                        &self.scratch.q_full,
                        1,
                    )?;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_k,
                        x_in,
                        &self.scratch.k_raw,
                        kv_dim,
                        hid,
                        1,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::KProj,
                        &self.scratch.norm_x,
                        &self.scratch.k_raw,
                        1,
                    )?;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_v,
                        x_in,
                        &self.scratch.v_raw,
                        kv_dim,
                        hid,
                        1,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::VProj,
                        &self.scratch.norm_x,
                        &self.scratch.v_raw,
                        1,
                    )?;
                    self.kernels.encode_bonsai_q_split_norm_rope(
                        batch,
                        &self.scratch.q_full,
                        &w.attn_q_norm,
                        &self.scratch.q_buf,
                        &self.scratch.gate_buf,
                        &rope_cs,
                        self.cfg.num_q_heads,
                        self.cfg.head_dim,
                        self.cfg.rope_dim,
                        eps,
                    )?;
                    self.kernels.encode_kv_norm_rope_q4_write(
                        batch,
                        &self.scratch.k_raw,
                        &self.scratch.v_raw,
                        &w.attn_k_norm,
                        &kv.k,
                        &kv.v,
                        &rope_cs,
                        self.cfg.num_kv_heads,
                        self.cfg.head_dim,
                        self.cfg.rope_dim,
                        pos,
                        self.max_seq,
                        eps,
                    )?;
                    self.kernels.encode_gqa_q4_gated(
                        batch,
                        &self.scratch.q_buf,
                        &kv.k,
                        &kv.v,
                        &self.scratch.gate_buf,
                        &self.scratch.part_m,
                        &self.scratch.part_l,
                        &self.scratch.part_o,
                        &self.scratch.attn_out,
                        self.cfg.num_q_heads,
                        self.cfg.num_kv_heads,
                        self.cfg.head_dim,
                        seq_len,
                        self.max_seq,
                        n_splits,
                    )?;
                    let o_in = if self.trunk_rotated {
                        self.kernels.encode_fwht_1024_mode_b(
                            batch,
                            &self.scratch.attn_out,
                            &self.signs_6144,
                            &self.scratch.rot_6144,
                            d_inner,
                            1,
                            self.cfg.hadamard_sign_mode,
                            None,
                        )?;
                        &self.scratch.rot_6144
                    } else {
                        &self.scratch.attn_out
                    };
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_output,
                        o_in,
                        &self.scratch.proj_out,
                        hid,
                        d_inner,
                        1,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::OProj,
                        &self.scratch.attn_out,
                        &self.scratch.proj_out,
                        1,
                    )?;
                }
            }

            // Fused attention residual add + post_attn_norm + Dense SwiGLU FFN
            self.kernels.encode_residual_rmsnorm(
                batch,
                &self.scratch.h,
                &self.scratch.proj_out,
                layer.post_attn_norm(),
                &self.scratch.norm_x,
                1,
                hid,
                eps,
            )?;
            let ffn_in = if self.trunk_rotated {
                self.kernels.encode_fwht_1024_mode_b(
                    batch,
                    &self.scratch.norm_x,
                    &self.signs_5120,
                    &self.scratch.rot_x,
                    hid,
                    1,
                    self.cfg.hadamard_sign_mode,
                    None,
                )?;
                &self.scratch.rot_x
            } else {
                &self.scratch.norm_x
            };
            self.encode_trunk_ffn_swiglu(batch, layer_idx, layer, ffn_in, 1)?;
            let down_in = if self.trunk_rotated {
                self.kernels.encode_fwht_1024_mode_b(
                    batch,
                    &self.scratch.ffn_mid,
                    &self.signs_17408,
                    &self.scratch.rot_17408,
                    ffn,
                    1,
                    self.cfg.hadamard_sign_mode,
                    None,
                )?;
                &self.scratch.rot_17408
            } else {
                &self.scratch.ffn_mid
            };
            self.encode_trunk_linear(
                batch,
                layer.ffn_down(),
                down_in,
                &self.scratch.proj_out,
                hid,
                ffn,
                1,
            )?;
            self.maybe_apply_lora(
                batch,
                layer_idx,
                crate::lora::LoraTarget::DownProj,
                &self.scratch.ffn_mid,
                &self.scratch.proj_out,
                1,
            )?;
        }

        // Always produce post-output_norm `h_nextn` so `blk.64` MTP KV & `pending_h` stay warm.
        self.kernels.encode_residual_rmsnorm(
            batch,
            &self.scratch.h,
            &self.scratch.proj_out,
            &self.output_norm,
            &self.scratch.h_nextn,
            1,
            hid,
            eps,
        )?;
        if self.mtp.is_some() {
            self.encode_mtp_kv_only_b1(batch, tok_id, pos, &rope_cs)?;
            self.kernels.encode_copy_f32(
                batch,
                &self.scratch.pending_h,
                &self.scratch.h_nextn,
                0,
                0,
                hid,
            )?;
        }
        if compute_logits {
            self.encode_head_linear(batch, 1)?;
            if let Some((params, _)) = self.sampler {
                self.kernels.encode_top_k_b(
                    batch,
                    &self.scratch.logits,
                    &self.scratch.topk_cand_v,
                    &self.scratch.topk_cand_i,
                    &self.scratch.topk_val,
                    &self.scratch.topk_id,
                    &self.scratch.am_out,
                    self.cfg.vocab_size,
                    1,
                    params.top_k,
                )?;
            } else {
                self.kernels.encode_argmax(
                    batch,
                    &self.scratch.logits,
                    &self.scratch.am_val,
                    &self.scratch.am_idx,
                    &self.scratch.am_out,
                    self.cfg.vocab_size,
                )?;
            }
        }
        Ok(())
    }

    /// Encode single-token `blk.64` MTP KV-only update at `pos` using `scratch.pending_h`.
    fn encode_mtp_kv_only_b1(
        &self,
        batch: &mut CommandBatch<'_>,
        tok_id: u32,
        pos: usize,
        rope_cs: &[u8],
    ) -> Result<(), Refusal> {
        let Some(mtp) = &self.mtp else {
            return Ok(());
        };
        let hid = self.cfg.hidden;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        self.kernels.encode_embed_ptq1_fwht_inv(
            batch,
            &self.token_embd,
            &self.signs_5120,
            &self.scratch.mtp_embd,
            tok_id,
            self.cfg.vocab_size,
            hid,
        )?;
        self.kernels.encode_mtp_concat_norm(
            batch,
            &self.scratch.mtp_embd,
            &self.scratch.pending_h,
            &mtp.w.enorm,
            &mtp.w.hnorm,
            &self.scratch.mtp_concat,
            hid,
            eps,
        )?;
        self.kernels.encode_q4_0_gemv(
            batch,
            &mtp.w.eh_proj,
            &self.scratch.mtp_concat,
            &self.scratch.mtp_h,
            hid,
            2 * hid,
        )?;
        self.kernels.encode_rmsnorm(
            batch,
            &self.scratch.mtp_h,
            &mtp.w.attn_norm,
            &self.scratch.norm_x,
            1,
            hid,
            eps,
        )?;
        self.kernels.encode_q4_0_gemv(
            batch,
            &mtp.w.attn_k,
            &self.scratch.norm_x,
            &self.scratch.k_raw,
            kv_dim,
            hid,
        )?;
        self.kernels.encode_q4_0_gemv(
            batch,
            &mtp.w.attn_v,
            &self.scratch.norm_x,
            &self.scratch.v_raw,
            kv_dim,
            hid,
        )?;
        self.kernels.encode_kv_norm_rope_q4_write(
            batch,
            &self.scratch.k_raw,
            &self.scratch.v_raw,
            &mtp.w.attn_k_norm,
            &mtp.kv.k,
            &mtp.kv.v,
            rope_cs,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            self.cfg.rope_dim,
            pos,
            self.max_seq,
            eps,
        )
    }

    /// Encode batched `blk.64` MTP KV-only update for `bs` tokens at `pos0..pos0 + bs`,
    /// reading token embeddings from `tok_src` and previous hidden states from `h_prev_buf`.
    fn encode_mtp_kv_only_b(
        &self,
        batch: &mut CommandBatch<'_>,
        host_toks: Option<&[u32]>,
        dev_tok_off: usize,
        h_prev_buf: &Buffer,
        rope_buf: &Buffer,
        pos0: usize,
        bs: usize,
    ) -> Result<(), Refusal> {
        let Some(mtp) = &self.mtp else {
            return Ok(());
        };
        let hid = self.cfg.hidden;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        if let Some(toks) = host_toks {
            self.kernels.encode_embed_ptq1_fwht_inv_b(
                batch,
                &self.token_embd,
                &self.signs_5120,
                &self.scratch.mtp_embd,
                toks,
                self.cfg.vocab_size,
                hid,
            )?;
        } else {
            self.kernels.encode_embed_ptq1_fwht_inv_dev(
                batch,
                &self.token_embd,
                &self.signs_5120,
                &self.scratch.mtp_embd,
                &self.scratch.tok_ids_buf,
                self.cfg.vocab_size,
                hid,
                dev_tok_off,
                bs,
            )?;
        }
        self.kernels.encode_mtp_concat_norm_b(
            batch,
            &self.scratch.mtp_embd,
            h_prev_buf,
            &mtp.w.enorm,
            &mtp.w.hnorm,
            &self.scratch.mtp_concat,
            hid,
            bs,
            eps,
        )?;
        self.kernels.encode_q4_0_gemm_b(
            batch,
            &mtp.w.eh_proj,
            &self.scratch.mtp_concat,
            &self.scratch.mtp_h,
            hid,
            2 * hid,
            bs,
        )?;
        self.kernels.encode_rmsnorm(
            batch,
            &self.scratch.mtp_h,
            &mtp.w.attn_norm,
            &self.scratch.norm_x,
            bs,
            hid,
            eps,
        )?;
        self.kernels.encode_q4_0_gemm_b(
            batch,
            &mtp.w.attn_k,
            &self.scratch.norm_x,
            &self.scratch.k_raw,
            kv_dim,
            hid,
            bs,
        )?;
        self.kernels.encode_q4_0_gemm_b(
            batch,
            &mtp.w.attn_v,
            &self.scratch.norm_x,
            &self.scratch.v_raw,
            kv_dim,
            hid,
            bs,
        )?;
        self.kernels.encode_kv_norm_rope_q4_write_buf(
            batch,
            &self.scratch.k_raw,
            &self.scratch.v_raw,
            &mtp.w.attn_k_norm,
            &mtp.kv.k,
            &mtp.kv.v,
            rope_buf,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            self.cfg.rope_dim,
            pos0,
            self.max_seq,
            bs,
            eps,
        )
    }

    /// Encode one GPU-chained `blk.64` `Q4_0` MTP draft step (`step = 0..k_draft`):
    /// reads `tok_ids_buf[step]`, predicts next draft token via `DraftHead`, and
    /// writes it directly into `tok_ids_buf[step + 1]` on GPU (zero CPU sync!).
    fn encode_mtp_draft_step(
        &self,
        batch: &mut CommandBatch<'_>,
        step: usize,
        step_pos: usize,
        base_pos: usize,
    ) -> Result<(), Refusal> {
        let mtp = self.mtp.as_ref().ok_or(Refusal::Size)?;
        let hid = self.cfg.hidden;
        let ffn = self.cfg.ffn_dim;
        let d_inner = self.cfg.ssm_inner_size;
        let q_full_dim = self.cfg.num_q_heads * 2 * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let seq_len = step_pos + 1;
        let n_splits = seq_len.div_ceil(64).clamp(1, MAX_GQA_SPLITS);
        let rope_cs = rope_cos_sin_bytes(
            self.cfg.rope_dim,
            step_pos,
            f64::from(self.cfg.rope_freq_base),
        );
        let (h_src, h_dst) = if step == 0 {
            (&self.scratch.pending_h, &self.scratch.mtp_h_out)
        } else if step % 2 == 1 {
            (&self.scratch.mtp_h_out, &self.scratch.mtp_h_in)
        } else {
            (&self.scratch.mtp_h_in, &self.scratch.mtp_h_out)
        };

        self.kernels.encode_embed_ptq1_fwht_inv_dev(
            batch,
            &self.token_embd,
            &self.signs_5120,
            &self.scratch.mtp_embd,
            &self.scratch.tok_ids_buf,
            self.cfg.vocab_size,
            hid,
            step,
            1,
        )?;
        self.kernels.encode_mtp_concat_norm(
            batch,
            &self.scratch.mtp_embd,
            h_src,
            &mtp.w.enorm,
            &mtp.w.hnorm,
            &self.scratch.mtp_concat,
            hid,
            eps,
        )?;
        self.kernels.encode_q4_0_gemv(
            batch,
            &mtp.w.eh_proj,
            &self.scratch.mtp_concat,
            &self.scratch.mtp_h,
            hid,
            2 * hid,
        )?;
        self.kernels.encode_rmsnorm(
            batch,
            &self.scratch.mtp_h,
            &mtp.w.attn_norm,
            &self.scratch.norm_x,
            1,
            hid,
            eps,
        )?;
        self.kernels.encode_q4_0_gemv(
            batch,
            &mtp.w.attn_q,
            &self.scratch.norm_x,
            &self.scratch.q_full,
            q_full_dim,
            hid,
        )?;
        self.kernels.encode_q4_0_gemv(
            batch,
            &mtp.w.attn_k,
            &self.scratch.norm_x,
            &self.scratch.k_raw,
            kv_dim,
            hid,
        )?;
        self.kernels.encode_q4_0_gemv(
            batch,
            &mtp.w.attn_v,
            &self.scratch.norm_x,
            &self.scratch.v_raw,
            kv_dim,
            hid,
        )?;
        self.kernels.encode_bonsai_q_split_norm_rope(
            batch,
            &self.scratch.q_full,
            &mtp.w.attn_q_norm,
            &self.scratch.q_buf,
            &self.scratch.gate_buf,
            &rope_cs,
            self.cfg.num_q_heads,
            self.cfg.head_dim,
            self.cfg.rope_dim,
            eps,
        )?;
        self.kernels.encode_kv_norm_rope_q4_write(
            batch,
            &self.scratch.k_raw,
            &self.scratch.v_raw,
            &mtp.w.attn_k_norm,
            &mtp.kv.k,
            &mtp.kv.v,
            &rope_cs,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            self.cfg.rope_dim,
            step_pos,
            self.max_seq,
            eps,
        )?;
        self.kernels.encode_gqa_q4_gated(
            batch,
            &self.scratch.q_buf,
            &mtp.kv.k,
            &mtp.kv.v,
            &self.scratch.gate_buf,
            &self.scratch.part_m,
            &self.scratch.part_l,
            &self.scratch.part_o,
            &self.scratch.attn_out,
            self.cfg.num_q_heads,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            seq_len,
            self.max_seq,
            n_splits,
        )?;
        self.kernels.encode_q4_0_gemv(
            batch,
            &mtp.w.attn_output,
            &self.scratch.attn_out,
            &self.scratch.proj_out,
            hid,
            d_inner,
        )?;
        self.kernels.encode_residual_rmsnorm(
            batch,
            &self.scratch.mtp_h,
            &self.scratch.proj_out,
            &mtp.w.post_attn_norm,
            &self.scratch.norm_x,
            1,
            hid,
            eps,
        )?;
        self.kernels.encode_q4_0_gemv_swiglu(
            batch,
            &mtp.w.ffn_gate,
            &mtp.w.ffn_up,
            &self.scratch.norm_x,
            &self.scratch.ffn_mid,
            ffn,
            hid,
        )?;
        self.kernels.encode_q4_0_gemv(
            batch,
            &mtp.w.ffn_down,
            &self.scratch.ffn_mid,
            &self.scratch.proj_out,
            hid,
            ffn,
        )?;
        self.kernels.encode_residual_rmsnorm(
            batch,
            &self.scratch.mtp_h,
            &self.scratch.proj_out,
            &mtp.w.shared_head_norm,
            h_dst,
            1,
            hid,
            eps,
        )?;
        self.kernels.encode_fwht_1024_hadamard(
            batch,
            h_dst,
            Some(&self.signs_5120),
            &self.scratch.rot_x,
            hid,
            false,
            None,
        )?;
        let n_head = mtp.head.rows.tok_of.len();
        self.kernels.encode_ptq1_0_gemv(
            batch,
            &mtp.head.w,
            &self.scratch.rot_x,
            &mtp.head.logits,
            n_head,
            hid,
        )?;
        if self.sampled_draft
            && let Some((params, seed)) = self.sampler
        {
            // Calibrated open-support proposal Q: matches CUDA (0.80x temp, top_p=1, min_p=0);
            // exact target distribution P is preserved identically by `verify_speculative_step`.
            let q_temp = (params.temp * 0.80).max(1e-4);
            let round_seed = sampled_retry_seed(seed, self.sampled_retry_epoch);
            self.kernels.encode_draft_topk_sample_chain(
                batch,
                &mtp.head.logits,
                &self.scratch.topk_cand_v,
                &self.scratch.topk_cand_i,
                &mtp.head.ids,
                &self.scratch.draft_q_prob,
                &self.scratch.draft_q_id,
                &self.scratch.tok_ids_buf,
                n_head,
                params.top_k.min(n_head),
                step + 1,
                base_pos,
                round_seed,
                q_temp,
            )
        } else {
            self.kernels.encode_argmax_map_chain(
                batch,
                &mtp.head.logits,
                &self.scratch.am_val,
                &self.scratch.am_idx,
                &mtp.head.ids,
                &self.scratch.tok_ids_buf,
                n_head,
                step + 1,
            )
        }
    }

    /// Encode one batched `blk.64` `Q4_0` tree-drafting level (`1 <= m <= 4`
    /// contiguous parents sharing logical depth `level.depth`), writing top-2
    /// greedy or without-replacement sampled children directly into `tok_ids_buf`
    /// (and `draft_q_prob`/`draft_q_id` when sampled) with zero CPU sync.
    fn encode_mtp_draft_tree_level(
        &self,
        batch: &mut CommandBatch<'_>,
        level: &TwigDraftLevel,
        base_pos: usize,
    ) -> Result<(), Refusal> {
        let mtp = self.mtp.as_ref().ok_or(Refusal::Size)?;
        let hid = self.cfg.hidden;
        let ffn = self.cfg.ffn_dim;
        let d_inner = self.cfg.ssm_inner_size;
        let q_full_dim = self.cfg.num_q_heads * 2 * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let m = level.parent_count;
        let start = level.parent_start;
        let depth = level.depth as usize;
        if m == 0 || m > MAX_TWIG_LEVEL_WIDTH {
            return Err(shape("bonsai_metal_twig", "invalid draft level width"));
        }
        let step_pos = base_pos.checked_add(depth).ok_or(Refusal::Size)?;
        let kv_write_pos = base_pos.checked_add(start).ok_or(Refusal::Size)?;
        let kv_end = kv_write_pos.checked_add(m).ok_or(Refusal::Size)?;
        let n_splits = kv_end.div_ceil(64).clamp(1, MAX_GQA_SPLITS_BATCH);
        let rope_positions = vec![step_pos; m];
        let rope_cs = rope_cos_sin_positions_bytes(
            self.cfg.rope_dim,
            &rope_positions,
            f64::from(self.cfg.rope_freq_base),
        );

        self.kernels.encode_embed_ptq1_fwht_inv_dev(
            batch,
            &self.token_embd,
            &self.signs_5120,
            &self.scratch.mtp_embd,
            &self.scratch.tok_ids_buf,
            self.cfg.vocab_size,
            hid,
            start,
            m,
        )?;
        let h_src = if depth == 0 {
            if start != 0 || m != 1 {
                return Err(shape(
                    "bonsai_metal_twig",
                    "depth 0 must contain only root node 0",
                ));
            }
            &self.scratch.pending_h
        } else {
            let mut gp_idx = Vec::with_capacity(m);
            for &gp in level.parent_of_parent.iter().take(m) {
                gp_idx.push(gp as usize);
            }
            self.kernels.encode_gather_rows_f32(
                batch,
                &self.scratch.mtp_h_in,
                &self.scratch.mtp_h_tree,
                hid,
                MAX_VERIFY_BATCH,
                &gp_idx,
            )?;
            &self.scratch.mtp_h_in
        };
        self.kernels.encode_mtp_concat_norm_b(
            batch,
            &self.scratch.mtp_embd,
            h_src,
            &mtp.w.enorm,
            &mtp.w.hnorm,
            &self.scratch.mtp_concat,
            hid,
            m,
            eps,
        )?;
        self.kernels.encode_q4_0_gemm_b(
            batch,
            &mtp.w.eh_proj,
            &self.scratch.mtp_concat,
            &self.scratch.mtp_h,
            hid,
            2 * hid,
            m,
        )?;
        self.kernels.encode_rmsnorm(
            batch,
            &self.scratch.mtp_h,
            &mtp.w.attn_norm,
            &self.scratch.norm_x,
            m,
            hid,
            eps,
        )?;
        self.kernels.encode_q4_0_gemm_b(
            batch,
            &mtp.w.attn_q,
            &self.scratch.norm_x,
            &self.scratch.q_full,
            q_full_dim,
            hid,
            m,
        )?;
        self.kernels.encode_q4_0_gemm_b(
            batch,
            &mtp.w.attn_k,
            &self.scratch.norm_x,
            &self.scratch.k_raw,
            kv_dim,
            hid,
            m,
        )?;
        self.kernels.encode_q4_0_gemm_b(
            batch,
            &mtp.w.attn_v,
            &self.scratch.norm_x,
            &self.scratch.v_raw,
            kv_dim,
            hid,
            m,
        )?;
        self.kernels.encode_bonsai_q_split_norm_rope_b(
            batch,
            &self.scratch.q_full,
            &mtp.w.attn_q_norm,
            &self.scratch.q_buf,
            &self.scratch.gate_buf,
            &rope_cs,
            self.cfg.num_q_heads,
            self.cfg.head_dim,
            self.cfg.rope_dim,
            m,
            eps,
        )?;
        self.kernels.encode_kv_norm_rope_q4_write_b(
            batch,
            &self.scratch.k_raw,
            &self.scratch.v_raw,
            &mtp.w.attn_k_norm,
            &mtp.kv.k,
            &mtp.kv.v,
            &rope_cs,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            self.cfg.rope_dim,
            kv_write_pos,
            self.max_seq,
            m,
            eps,
        )?;
        self.kernels.encode_gqa_q4_tree_gated(
            batch,
            &self.scratch.q_buf,
            &mtp.kv.k,
            &mtp.kv.v,
            &self.scratch.gate_buf,
            &self.scratch.part_m,
            &self.scratch.part_l,
            &self.scratch.part_o,
            &self.scratch.attn_out,
            self.cfg.num_q_heads,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            base_pos,
            kv_end,
            self.max_seq,
            n_splits,
            level.parent_anc_mask.get(..m).ok_or(Refusal::Size)?,
        )?;
        self.kernels.encode_q4_0_gemm_b(
            batch,
            &mtp.w.attn_output,
            &self.scratch.attn_out,
            &self.scratch.proj_out,
            hid,
            d_inner,
            m,
        )?;
        self.kernels.encode_residual_rmsnorm(
            batch,
            &self.scratch.mtp_h,
            &self.scratch.proj_out,
            &mtp.w.post_attn_norm,
            &self.scratch.norm_x,
            m,
            hid,
            eps,
        )?;
        if m == 1 {
            self.kernels.encode_q4_0_gemv_swiglu(
                batch,
                &mtp.w.ffn_gate,
                &mtp.w.ffn_up,
                &self.scratch.norm_x,
                &self.scratch.ffn_mid,
                ffn,
                hid,
            )?;
        } else {
            self.kernels.encode_q4_0_gemm_b(
                batch,
                &mtp.w.ffn_gate,
                &self.scratch.norm_x,
                &self.scratch.ffn_mid,
                ffn,
                hid,
                m,
            )?;
            self.kernels.encode_q4_0_gemm_b(
                batch,
                &mtp.w.ffn_up,
                &self.scratch.norm_x,
                &self.scratch.rot_17408,
                ffn,
                hid,
                m,
            )?;
            self.kernels.encode_swiglu(
                batch,
                &self.scratch.ffn_mid,
                &self.scratch.rot_17408,
                &self.scratch.ffn_mid,
                m * ffn,
            )?;
        }
        self.kernels.encode_q4_0_gemm_b(
            batch,
            &mtp.w.ffn_down,
            &self.scratch.ffn_mid,
            &self.scratch.proj_out,
            hid,
            ffn,
            m,
        )?;
        self.kernels.encode_residual_rmsnorm(
            batch,
            &self.scratch.mtp_h,
            &self.scratch.proj_out,
            &mtp.w.shared_head_norm,
            &self.scratch.norm_x,
            m,
            hid,
            eps,
        )?;
        self.kernels.encode_copy_f32(
            batch,
            &self.scratch.mtp_h_tree,
            &self.scratch.norm_x,
            start * hid,
            0,
            m * hid,
        )?;
        self.kernels.encode_fwht_1024_hadamard_b(
            batch,
            &self.scratch.norm_x,
            Some(&self.signs_5120),
            &self.scratch.rot_x,
            hid,
            m,
            false,
            None,
        )?;
        let n_head = mtp.head.rows.tok_of.len();
        self.kernels.encode_ptq1_0_gemm_b(
            batch,
            &mtp.head.w,
            &self.scratch.rot_x,
            &mtp.head.logits,
            n_head,
            hid,
            m,
        )?;
        let mut children = Vec::with_capacity(m);
        let mut any_second = false;
        for (&raw_c1, &raw_c2) in level.child1.iter().zip(level.child2.iter()).take(m) {
            let c1 = raw_c1 as usize;
            let c2 = if raw_c2 == NO_CHILD {
                None
            } else {
                any_second = true;
                Some(raw_c2 as usize)
            };
            children.push((c1, c2));
        }
        if self.sampled_draft
            && let Some((params, seed)) = self.sampler
        {
            let q_temp = (params.temp * 0.80).max(1e-4);
            let round_seed = sampled_retry_seed(seed, self.sampled_retry_epoch);
            self.kernels.encode_draft_tree_select_b(
                batch,
                &mtp.head.logits,
                &self.scratch.topk_cand_v,
                &self.scratch.topk_cand_i,
                &mtp.head.ids,
                &self.scratch.draft_q_prob,
                &self.scratch.draft_q_id,
                &self.scratch.tok_ids_buf,
                n_head,
                params.top_k.min(n_head),
                &children,
                base_pos,
                round_seed,
                true,
                q_temp,
            )
        } else {
            let k = if any_second { 2 } else { 1 };
            self.kernels.encode_draft_tree_select_b(
                batch,
                &mtp.head.logits,
                &self.scratch.topk_cand_v,
                &self.scratch.topk_cand_i,
                &mtp.head.ids,
                &self.scratch.draft_q_prob,
                &self.scratch.draft_q_id,
                &self.scratch.tok_ids_buf,
                n_head,
                k,
                &children,
                base_pos,
                0,
                false,
                1.0,
            )
        }
    }

    /// Encode a single-pass `Twig` tree-verification trunk forward pass over all
    /// `tree.n_nodes` (`<= 16`) drafted tokens in `tok_ids_buf[0..n]`.
    ///
    /// Expects `self.scratch.rope_cs` to already hold per-node depth RoPE pairs
    /// for `[base_pos + tree.depths[i]]`. Leaves committed GDN bank `self.gdn_bank`
    /// completely untouched (read-only) while recording `replay_qkv/decay/beta`.
    fn encode_tree_trunk(
        &self,
        batch: &mut CommandBatch<'_>,
        tree: &TwigTree,
        base_pos: usize,
    ) -> Result<(), Refusal> {
        let hid = self.cfg.hidden;
        let ffn = self.cfg.ffn_dim;
        let eps = self.cfg.rms_norm_eps;
        let conv_c = 10_240_usize;
        let d_inner = self.cfg.ssm_inner_size;
        let nk = self.cfg.ssm_group_count;
        let nv = self.cfg.ssm_time_step_rank;
        let ssm_hd = self.cfg.ssm_state_size;
        let q_scale = 1.0_f32 / (ssm_hd as f32).sqrt();
        let keep = self.cfg.ssm_conv_kernel - 1;
        let bs = tree.n_nodes();
        let parents = tree.parents();
        let anc_masks = tree.anc_masks();
        let rope_buf = &self.scratch.rope_cs;
        let kv_end = base_pos.checked_add(bs).ok_or(Refusal::Size)?;
        let n_splits = kv_end.div_ceil(64).clamp(1, MAX_GQA_SPLITS_BATCH);
        let bank = self.gdn_bank;

        self.kernels.encode_embed_ptq1_fwht_inv_dev(
            batch,
            &self.token_embd,
            &self.signs_5120,
            &self.scratch.h,
            &self.scratch.tok_ids_buf,
            self.cfg.vocab_size,
            hid,
            0,
            bs,
        )?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if layer_idx == 0 {
                self.kernels.encode_rmsnorm(
                    batch,
                    &self.scratch.h,
                    layer.attn_norm(),
                    &self.scratch.norm_x,
                    bs,
                    hid,
                    eps,
                )?;
            } else {
                self.kernels.encode_residual_rmsnorm(
                    batch,
                    &self.scratch.h,
                    &self.scratch.proj_out,
                    layer.attn_norm(),
                    &self.scratch.norm_x,
                    bs,
                    hid,
                    eps,
                )?;
            }
            let x_in = if self.trunk_rotated {
                self.kernels.encode_fwht_1024_mode_b(
                    batch,
                    &self.scratch.norm_x,
                    &self.signs_5120,
                    &self.scratch.rot_x,
                    hid,
                    bs,
                    self.cfg.hadamard_sign_mode,
                    None,
                )?;
                &self.scratch.rot_x
            } else {
                &self.scratch.norm_x
            };

            match layer {
                TrunkLayer::Gdn { w, gdn_idx } => {
                    let st = self.gdn_states.get(*gdn_idx).ok_or(Refusal::Size)?;
                    let replay_qkv = st.replay_qkv()?;
                    let replay_decay = st.replay_decay()?;
                    let replay_beta = st.replay_beta()?;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_qkv,
                        x_in,
                        replay_qkv,
                        conv_c,
                        hid,
                        bs,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::InProjQkv,
                        &self.scratch.norm_x,
                        replay_qkv,
                        bs,
                    )?;
                    self.kernels.encode_conv_silu_tree(
                        batch,
                        replay_qkv,
                        st.conv(bank)?,
                        &w.ssm_conv1d,
                        &self.scratch.gdn_conv,
                        conv_c,
                        keep,
                        parents,
                    )?;
                    self.encode_ssm_gates(
                        batch,
                        w,
                        &self.scratch.norm_x,
                        replay_decay,
                        replay_beta,
                        nv,
                        hid,
                        bs,
                    )?;
                    self.kernels.encode_qk_l2norm_pair_b(
                        batch,
                        &self.scratch.gdn_conv,
                        &self.scratch.gdn_q_norm,
                        &self.scratch.gdn_k_norm,
                        nk,
                        ssm_hd,
                        conv_c,
                        bs,
                        eps,
                        q_scale,
                    )?;
                    self.kernels.encode_gdn_step_tree(
                        batch,
                        st.ssm(bank)?,
                        &self.scratch.gdn_q_norm,
                        &self.scratch.gdn_k_norm,
                        &self.scratch.gdn_conv,
                        conv_c,
                        2 * nk * ssm_hd,
                        replay_decay,
                        replay_beta,
                        &self.scratch.gdn_y,
                        nk,
                        nv,
                        ssm_hd,
                        parents,
                        true,
                    )?;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_gate,
                        x_in,
                        &self.scratch.gdn_z,
                        d_inner,
                        hid,
                        bs,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::InProjZ,
                        &self.scratch.norm_x,
                        &self.scratch.gdn_z,
                        bs,
                    )?;
                    self.kernels.encode_norm_gate_b(
                        batch,
                        &self.scratch.gdn_y,
                        &self.scratch.gdn_z,
                        &w.ssm_norm,
                        &self.scratch.gdn_ng,
                        nv,
                        ssm_hd,
                        bs,
                        eps,
                    )?;
                    let ssm_in = if self.trunk_rotated {
                        self.kernels.encode_fwht_1024_mode_b(
                            batch,
                            &self.scratch.gdn_ng,
                            &self.signs_6144,
                            &self.scratch.rot_6144,
                            d_inner,
                            bs,
                            self.cfg.hadamard_sign_mode,
                            self.cfg.gdn_v_grouped.then_some((ssm_hd, nk, nv / nk)),
                        )?;
                        &self.scratch.rot_6144
                    } else {
                        &self.scratch.gdn_ng
                    };
                    self.encode_trunk_linear(
                        batch,
                        &w.ssm_out,
                        ssm_in,
                        &self.scratch.proj_out,
                        hid,
                        d_inner,
                        bs,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::OutProj,
                        &self.scratch.gdn_ng,
                        &self.scratch.proj_out,
                        bs,
                    )?;
                }
                TrunkLayer::FullAttn { w, attn_idx } => {
                    let kv = self.attn_kv.get(*attn_idx).ok_or(Refusal::Size)?;
                    let q_full_dim = self.cfg.num_q_heads * 2 * self.cfg.head_dim;
                    let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_q,
                        x_in,
                        &self.scratch.q_full,
                        q_full_dim,
                        hid,
                        bs,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::QProj,
                        &self.scratch.norm_x,
                        &self.scratch.q_full,
                        bs,
                    )?;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_k,
                        x_in,
                        &self.scratch.k_raw,
                        kv_dim,
                        hid,
                        bs,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::KProj,
                        &self.scratch.norm_x,
                        &self.scratch.k_raw,
                        bs,
                    )?;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_v,
                        x_in,
                        &self.scratch.v_raw,
                        kv_dim,
                        hid,
                        bs,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::VProj,
                        &self.scratch.norm_x,
                        &self.scratch.v_raw,
                        bs,
                    )?;
                    self.kernels.encode_bonsai_q_split_norm_rope_buf(
                        batch,
                        &self.scratch.q_full,
                        &w.attn_q_norm,
                        &self.scratch.q_buf,
                        &self.scratch.gate_buf,
                        rope_buf,
                        self.cfg.num_q_heads,
                        self.cfg.head_dim,
                        self.cfg.rope_dim,
                        bs,
                        eps,
                    )?;
                    self.kernels.encode_kv_norm_rope_q4_write_buf(
                        batch,
                        &self.scratch.k_raw,
                        &self.scratch.v_raw,
                        &w.attn_k_norm,
                        &kv.k,
                        &kv.v,
                        rope_buf,
                        self.cfg.num_kv_heads,
                        self.cfg.head_dim,
                        self.cfg.rope_dim,
                        base_pos,
                        self.max_seq,
                        bs,
                        eps,
                    )?;
                    self.kernels.encode_gqa_q4_tree_gated(
                        batch,
                        &self.scratch.q_buf,
                        &kv.k,
                        &kv.v,
                        &self.scratch.gate_buf,
                        &self.scratch.part_m,
                        &self.scratch.part_l,
                        &self.scratch.part_o,
                        &self.scratch.attn_out,
                        self.cfg.num_q_heads,
                        self.cfg.num_kv_heads,
                        self.cfg.head_dim,
                        base_pos,
                        kv_end,
                        self.max_seq,
                        n_splits,
                        anc_masks,
                    )?;
                    let o_in = if self.trunk_rotated {
                        self.kernels.encode_fwht_1024_mode_b(
                            batch,
                            &self.scratch.attn_out,
                            &self.signs_6144,
                            &self.scratch.rot_6144,
                            d_inner,
                            bs,
                            self.cfg.hadamard_sign_mode,
                            None,
                        )?;
                        &self.scratch.rot_6144
                    } else {
                        &self.scratch.attn_out
                    };
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_output,
                        o_in,
                        &self.scratch.proj_out,
                        hid,
                        d_inner,
                        bs,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::OProj,
                        &self.scratch.attn_out,
                        &self.scratch.proj_out,
                        bs,
                    )?;
                }
            }

            self.kernels.encode_residual_rmsnorm(
                batch,
                &self.scratch.h,
                &self.scratch.proj_out,
                layer.post_attn_norm(),
                &self.scratch.norm_x,
                bs,
                hid,
                eps,
            )?;
            let ffn_in = if self.trunk_rotated {
                self.kernels.encode_fwht_1024_mode_b(
                    batch,
                    &self.scratch.norm_x,
                    &self.signs_5120,
                    &self.scratch.rot_x,
                    hid,
                    bs,
                    self.cfg.hadamard_sign_mode,
                    None,
                )?;
                &self.scratch.rot_x
            } else {
                &self.scratch.norm_x
            };
            self.encode_trunk_ffn_swiglu(batch, layer_idx, layer, ffn_in, bs)?;
            let down_in = if self.trunk_rotated {
                self.kernels.encode_fwht_1024_mode_b(
                    batch,
                    &self.scratch.ffn_mid,
                    &self.signs_17408,
                    &self.scratch.rot_17408,
                    ffn,
                    bs,
                    self.cfg.hadamard_sign_mode,
                    None,
                )?;
                &self.scratch.rot_17408
            } else {
                &self.scratch.ffn_mid
            };
            self.encode_trunk_linear(
                batch,
                layer.ffn_down(),
                down_in,
                &self.scratch.proj_out,
                hid,
                ffn,
                bs,
            )?;
            self.maybe_apply_lora(
                batch,
                layer_idx,
                crate::lora::LoraTarget::DownProj,
                &self.scratch.ffn_mid,
                &self.scratch.proj_out,
                bs,
            )?;
        }

        self.kernels.encode_residual_rmsnorm(
            batch,
            &self.scratch.h,
            &self.scratch.proj_out,
            &self.output_norm,
            &self.scratch.h_nextn,
            bs,
            hid,
            eps,
        )?;
        self.encode_head_linear(batch, bs)?;
        if let Some((params, _)) = self.sampler {
            self.kernels.encode_top_k_b(
                batch,
                &self.scratch.logits,
                &self.scratch.topk_cand_v,
                &self.scratch.topk_cand_i,
                &self.scratch.topk_val,
                &self.scratch.topk_id,
                &self.scratch.am_out,
                self.cfg.vocab_size,
                bs,
                params.top_k,
            )?;
        } else {
            self.kernels.encode_argmax_b(
                batch,
                &self.scratch.logits,
                &self.scratch.am_val,
                &self.scratch.am_idx,
                &self.scratch.am_out,
                self.cfg.vocab_size,
                bs,
            )?;
        }
        Ok(())
    }

    /// Encode a batched trunk pass (`2 <= bs <= MAX_METAL_BATCH`) for either
    /// prefill (`host_toks = Some(...)`, `compute_logits = false`, `record_spec = false`)
    /// or MTP verify (`host_toks = None`, reads `tok_ids_buf[0..bs]`, `compute_logits = true`,
    /// `record_spec = true`).
    fn encode_batch_trunk(
        &self,
        batch: &mut CommandBatch<'_>,
        host_toks: Option<&[u32]>,
        pos0: usize,
        bs: usize,
        compute_logits: bool,
        record_spec: bool,
    ) -> Result<(), Refusal> {
        let hid = self.cfg.hidden;
        let ffn = self.cfg.ffn_dim;
        let eps = self.cfg.rms_norm_eps;
        let conv_c = 10_240_usize;
        let d_inner = self.cfg.ssm_inner_size; // 6144
        let nk = self.cfg.ssm_group_count; // 16
        let nv = self.cfg.ssm_time_step_rank; // 48
        let ssm_hd = self.cfg.ssm_state_size; // 128
        let q_scale = 1.0_f32 / (ssm_hd as f32).sqrt();
        let keep = self.cfg.ssm_conv_kernel - 1;
        let rope_buf = &self.scratch.rope_cs;
        let rope_bytes = rope_cos_sin_batch_bytes(
            self.cfg.rope_dim,
            pos0,
            bs,
            f64::from(self.cfg.rope_freq_base),
        );
        rope_buf.upload_at(0, &rope_bytes)?;
        let max_seq_in_batch = pos0 + bs;
        let n_splits = max_seq_in_batch.div_ceil(64).clamp(1, MAX_GQA_SPLITS_BATCH);
        if record_spec && self.mtp.is_none() {
            return Err(shape(
                "bonsai_metal_batch",
                "speculative recording requires MTP",
            ));
        }
        let bank = self.gdn_bank;
        let dst_bank = if record_spec { bank ^ 1 } else { bank };

        if let Some(tok_ids) = host_toks {
            self.encode_embed_host(batch, tok_ids, &self.scratch.h)?;
        } else {
            self.kernels.encode_embed_ptq1_fwht_inv_dev(
                batch,
                &self.token_embd,
                &self.signs_5120,
                &self.scratch.h,
                &self.scratch.tok_ids_buf,
                self.cfg.vocab_size,
                hid,
                0,
                bs,
            )?;
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if layer_idx == 0 {
                self.kernels.encode_rmsnorm(
                    batch,
                    &self.scratch.h,
                    layer.attn_norm(),
                    &self.scratch.norm_x,
                    bs,
                    hid,
                    eps,
                )?;
            } else {
                self.kernels.encode_residual_rmsnorm(
                    batch,
                    &self.scratch.h,
                    &self.scratch.proj_out,
                    layer.attn_norm(),
                    &self.scratch.norm_x,
                    bs,
                    hid,
                    eps,
                )?;
            }
            let x_in = if self.trunk_rotated {
                self.kernels.encode_fwht_1024_mode_b(
                    batch,
                    &self.scratch.norm_x,
                    &self.signs_5120,
                    &self.scratch.rot_x,
                    hid,
                    bs,
                    self.cfg.hadamard_sign_mode,
                    None,
                )?;
                &self.scratch.rot_x
            } else {
                &self.scratch.norm_x
            };

            match layer {
                TrunkLayer::Gdn { w, gdn_idx } => {
                    let st = self.gdn_states.get(*gdn_idx).ok_or(Refusal::Size)?;
                    let qkv_dst = if record_spec {
                        st.replay_qkv()?
                    } else {
                        &self.scratch.gdn_qkv
                    };
                    let (dec_dst, beta_dst) = if record_spec {
                        (st.replay_decay()?, st.replay_beta()?)
                    } else {
                        (&self.scratch.gdn_decay, &self.scratch.gdn_beta)
                    };
                    self.encode_trunk_linear(batch, &w.attn_qkv, x_in, qkv_dst, conv_c, hid, bs)?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::InProjQkv,
                        &self.scratch.norm_x,
                        qkv_dst,
                        bs,
                    )?;
                    self.kernels.encode_conv_silu_b(
                        batch,
                        qkv_dst,
                        st.conv(bank)?,
                        st.conv(dst_bank)?,
                        &w.ssm_conv1d,
                        &self.scratch.gdn_conv,
                        conv_c,
                        keep,
                        bs,
                    )?;
                    self.encode_ssm_gates(
                        batch,
                        w,
                        &self.scratch.norm_x,
                        dec_dst,
                        beta_dst,
                        nv,
                        hid,
                        bs,
                    )?;
                    self.kernels.encode_qk_l2norm_pair_b(
                        batch,
                        &self.scratch.gdn_conv,
                        &self.scratch.gdn_q_norm,
                        &self.scratch.gdn_k_norm,
                        nk,
                        ssm_hd,
                        conv_c,
                        bs,
                        eps,
                        q_scale,
                    )?;
                    self.kernels.encode_gdn_step_b(
                        batch,
                        st.ssm(bank)?,
                        st.ssm(dst_bank)?,
                        &self.scratch.gdn_q_norm,
                        &self.scratch.gdn_k_norm,
                        &self.scratch.gdn_conv,
                        conv_c,
                        2 * nk * ssm_hd,
                        dec_dst,
                        beta_dst,
                        &self.scratch.gdn_y,
                        nk,
                        nv,
                        ssm_hd,
                        bs,
                        true,
                        true,
                    )?;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_gate,
                        x_in,
                        &self.scratch.gdn_z,
                        d_inner,
                        hid,
                        bs,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::InProjZ,
                        &self.scratch.norm_x,
                        &self.scratch.gdn_z,
                        bs,
                    )?;
                    self.kernels.encode_norm_gate_b(
                        batch,
                        &self.scratch.gdn_y,
                        &self.scratch.gdn_z,
                        &w.ssm_norm,
                        &self.scratch.gdn_ng,
                        nv,
                        ssm_hd,
                        bs,
                        eps,
                    )?;
                    let ssm_in = if self.trunk_rotated {
                        self.kernels.encode_fwht_1024_mode_b(
                            batch,
                            &self.scratch.gdn_ng,
                            &self.signs_6144,
                            &self.scratch.rot_6144,
                            d_inner,
                            bs,
                            self.cfg.hadamard_sign_mode,
                            self.cfg.gdn_v_grouped.then_some((ssm_hd, nk, nv / nk)),
                        )?;
                        &self.scratch.rot_6144
                    } else {
                        &self.scratch.gdn_ng
                    };
                    self.encode_trunk_linear(
                        batch,
                        &w.ssm_out,
                        ssm_in,
                        &self.scratch.proj_out,
                        hid,
                        d_inner,
                        bs,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::OutProj,
                        &self.scratch.gdn_ng,
                        &self.scratch.proj_out,
                        bs,
                    )?;
                }
                TrunkLayer::FullAttn { w, attn_idx } => {
                    let kv = self.attn_kv.get(*attn_idx).ok_or(Refusal::Size)?;
                    let q_full_dim = self.cfg.num_q_heads * 2 * self.cfg.head_dim;
                    let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_q,
                        x_in,
                        &self.scratch.q_full,
                        q_full_dim,
                        hid,
                        bs,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::QProj,
                        &self.scratch.norm_x,
                        &self.scratch.q_full,
                        bs,
                    )?;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_k,
                        x_in,
                        &self.scratch.k_raw,
                        kv_dim,
                        hid,
                        bs,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::KProj,
                        &self.scratch.norm_x,
                        &self.scratch.k_raw,
                        bs,
                    )?;
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_v,
                        x_in,
                        &self.scratch.v_raw,
                        kv_dim,
                        hid,
                        bs,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::VProj,
                        &self.scratch.norm_x,
                        &self.scratch.v_raw,
                        bs,
                    )?;
                    self.kernels.encode_bonsai_q_split_norm_rope_buf(
                        batch,
                        &self.scratch.q_full,
                        &w.attn_q_norm,
                        &self.scratch.q_buf,
                        &self.scratch.gate_buf,
                        rope_buf,
                        self.cfg.num_q_heads,
                        self.cfg.head_dim,
                        self.cfg.rope_dim,
                        bs,
                        eps,
                    )?;
                    self.kernels.encode_kv_norm_rope_q4_write_buf(
                        batch,
                        &self.scratch.k_raw,
                        &self.scratch.v_raw,
                        &w.attn_k_norm,
                        &kv.k,
                        &kv.v,
                        rope_buf,
                        self.cfg.num_kv_heads,
                        self.cfg.head_dim,
                        self.cfg.rope_dim,
                        pos0,
                        self.max_seq,
                        bs,
                        eps,
                    )?;
                    self.kernels.encode_gqa_q4_gated_b(
                        batch,
                        &self.scratch.q_buf,
                        &kv.k,
                        &kv.v,
                        &self.scratch.gate_buf,
                        &self.scratch.part_m,
                        &self.scratch.part_l,
                        &self.scratch.part_o,
                        &self.scratch.attn_out,
                        self.cfg.num_q_heads,
                        self.cfg.num_kv_heads,
                        self.cfg.head_dim,
                        pos0,
                        self.max_seq,
                        n_splits,
                        bs,
                    )?;
                    let o_in = if self.trunk_rotated {
                        self.kernels.encode_fwht_1024_mode_b(
                            batch,
                            &self.scratch.attn_out,
                            &self.signs_6144,
                            &self.scratch.rot_6144,
                            d_inner,
                            bs,
                            self.cfg.hadamard_sign_mode,
                            None,
                        )?;
                        &self.scratch.rot_6144
                    } else {
                        &self.scratch.attn_out
                    };
                    self.encode_trunk_linear(
                        batch,
                        &w.attn_output,
                        o_in,
                        &self.scratch.proj_out,
                        hid,
                        d_inner,
                        bs,
                    )?;
                    self.maybe_apply_lora(
                        batch,
                        layer_idx,
                        crate::lora::LoraTarget::OProj,
                        &self.scratch.attn_out,
                        &self.scratch.proj_out,
                        bs,
                    )?;
                }
            }

            self.kernels.encode_residual_rmsnorm(
                batch,
                &self.scratch.h,
                &self.scratch.proj_out,
                layer.post_attn_norm(),
                &self.scratch.norm_x,
                bs,
                hid,
                eps,
            )?;
            let ffn_in = if self.trunk_rotated {
                self.kernels.encode_fwht_1024_mode_b(
                    batch,
                    &self.scratch.norm_x,
                    &self.signs_5120,
                    &self.scratch.rot_x,
                    hid,
                    bs,
                    self.cfg.hadamard_sign_mode,
                    None,
                )?;
                &self.scratch.rot_x
            } else {
                &self.scratch.norm_x
            };
            self.encode_trunk_ffn_swiglu(batch, layer_idx, layer, ffn_in, bs)?;
            let down_in = if self.trunk_rotated {
                self.kernels.encode_fwht_1024_mode_b(
                    batch,
                    &self.scratch.ffn_mid,
                    &self.signs_17408,
                    &self.scratch.rot_17408,
                    ffn,
                    bs,
                    self.cfg.hadamard_sign_mode,
                    None,
                )?;
                &self.scratch.rot_17408
            } else {
                &self.scratch.ffn_mid
            };
            self.encode_trunk_linear(
                batch,
                layer.ffn_down(),
                down_in,
                &self.scratch.proj_out,
                hid,
                ffn,
                bs,
            )?;
            self.maybe_apply_lora(
                batch,
                layer_idx,
                crate::lora::LoraTarget::DownProj,
                &self.scratch.ffn_mid,
                &self.scratch.proj_out,
                bs,
            )?;
        }

        // Always compute final post-output_norm hidden states for MTP KV / verify.
        self.kernels.encode_residual_rmsnorm(
            batch,
            &self.scratch.h,
            &self.scratch.proj_out,
            &self.output_norm,
            &self.scratch.h_nextn,
            bs,
            hid,
            eps,
        )?;
        if !record_spec && self.mtp.is_some() {
            // Build mtp_h_in[0..bs]: row 0 = pending_h, rows 1..bs = h_nextn[0..bs - 1].
            self.kernels.encode_copy_f32(
                batch,
                &self.scratch.mtp_h_in,
                &self.scratch.pending_h,
                0,
                0,
                hid,
            )?;
            if bs > 1 {
                self.kernels.encode_copy_f32(
                    batch,
                    &self.scratch.mtp_h_in,
                    &self.scratch.h_nextn,
                    hid,
                    0,
                    (bs - 1) * hid,
                )?;
            }
            self.encode_mtp_kv_only_b(
                batch,
                host_toks,
                0,
                &self.scratch.mtp_h_in,
                rope_buf,
                pos0,
                bs,
            )?;
            self.kernels.encode_copy_f32(
                batch,
                &self.scratch.pending_h,
                &self.scratch.h_nextn,
                0,
                (bs - 1) * hid,
                hid,
            )?;
        }
        if compute_logits {
            self.encode_head_linear(batch, bs)?;
            if let Some((params, _)) = self.sampler {
                self.kernels.encode_top_k_b(
                    batch,
                    &self.scratch.logits,
                    &self.scratch.topk_cand_v,
                    &self.scratch.topk_cand_i,
                    &self.scratch.topk_val,
                    &self.scratch.topk_id,
                    &self.scratch.am_out,
                    self.cfg.vocab_size,
                    bs,
                    params.top_k,
                )?;
            } else {
                self.kernels.encode_argmax_b(
                    batch,
                    &self.scratch.logits,
                    &self.scratch.am_val,
                    &self.scratch.am_idx,
                    &self.scratch.am_out,
                    self.cfg.vocab_size,
                    bs,
                )?;
            }
        }
        Ok(())
    }

    /// Replay `1 + n_accept` GDN recurrent steps across all 48 GDN layers from
    /// untouched pre-round `src_bank` into `src_bank ^ 1` (zero GEMVs!).
    fn encode_rollback_gdn_and_replay(
        &self,
        batch: &mut CommandBatch<'_>,
        n_accept: usize,
        src_bank: usize,
    ) -> Result<(), Refusal> {
        let conv_c = 10_240_usize;
        let nk = self.cfg.ssm_group_count;
        let nv = self.cfg.ssm_time_step_rank;
        let ssm_hd = self.cfg.ssm_state_size;
        let eps = self.cfg.rms_norm_eps;
        let q_scale = 1.0_f32 / (ssm_hd as f32).sqrt();
        let keep = self.cfg.ssm_conv_kernel - 1;
        let replay_len = 1 + n_accept;
        let dst_bank = src_bank ^ 1;

        for layer in &self.layers {
            if let TrunkLayer::Gdn { w, gdn_idx } = layer {
                let st = self.gdn_states.get(*gdn_idx).ok_or(Refusal::Size)?;
                self.kernels.encode_conv_silu_b(
                    batch,
                    st.replay_qkv()?,
                    st.conv(src_bank)?,
                    st.conv(dst_bank)?,
                    &w.ssm_conv1d,
                    &self.scratch.gdn_conv,
                    conv_c,
                    keep,
                    replay_len,
                )?;
                self.kernels.encode_qk_l2norm_pair_b(
                    batch,
                    &self.scratch.gdn_conv,
                    &self.scratch.gdn_q_norm,
                    &self.scratch.gdn_k_norm,
                    nk,
                    ssm_hd,
                    conv_c,
                    replay_len,
                    eps,
                    q_scale,
                )?;
                self.kernels.encode_gdn_step_b(
                    batch,
                    st.ssm(src_bank)?,
                    st.ssm(dst_bank)?,
                    &self.scratch.gdn_q_norm,
                    &self.scratch.gdn_k_norm,
                    &self.scratch.gdn_conv,
                    conv_c,
                    2 * nk * ssm_hd,
                    st.replay_decay()?,
                    st.replay_beta()?,
                    &self.scratch.gdn_y,
                    nk,
                    nv,
                    ssm_hd,
                    replay_len,
                    true,
                    false,
                )?;
            }
        }
        Ok(())
    }

    /// Commit an arbitrary winning tree path `win_nodes[0..path_len]` across all
    /// 48 GDN layers from untouched pre-round `src_bank` into `src_bank ^ 1` (zero GEMVs!).
    fn encode_rollback_gdn_path(
        &self,
        batch: &mut CommandBatch<'_>,
        win_nodes: &[usize],
        src_bank: usize,
    ) -> Result<(), Refusal> {
        let conv_c = 10_240_usize;
        let nk = self.cfg.ssm_group_count;
        let nv = self.cfg.ssm_time_step_rank;
        let ssm_hd = self.cfg.ssm_state_size;
        let eps = self.cfg.rms_norm_eps;
        let q_scale = 1.0_f32 / (ssm_hd as f32).sqrt();
        let keep = self.cfg.ssm_conv_kernel - 1;
        let path_len = win_nodes.len();
        let dst_bank = src_bank ^ 1;

        for layer in &self.layers {
            if let TrunkLayer::Gdn { w, gdn_idx } = layer {
                let st = self.gdn_states.get(*gdn_idx).ok_or(Refusal::Size)?;
                self.kernels.encode_conv_silu_path(
                    batch,
                    st.replay_qkv()?,
                    st.conv(src_bank)?,
                    st.conv(dst_bank)?,
                    &w.ssm_conv1d,
                    &self.scratch.gdn_conv,
                    conv_c,
                    keep,
                    win_nodes,
                )?;
                self.kernels.encode_qk_l2norm_pair_b(
                    batch,
                    &self.scratch.gdn_conv,
                    &self.scratch.gdn_q_norm,
                    &self.scratch.gdn_k_norm,
                    nk,
                    ssm_hd,
                    conv_c,
                    path_len,
                    eps,
                    q_scale,
                )?;
                self.kernels.encode_gdn_step_path(
                    batch,
                    st.ssm(src_bank)?,
                    st.ssm(dst_bank)?,
                    &self.scratch.gdn_k_norm,
                    &self.scratch.gdn_conv,
                    conv_c,
                    2 * nk * ssm_hd,
                    st.replay_decay()?,
                    st.replay_beta()?,
                    nk,
                    nv,
                    ssm_hd,
                    win_nodes,
                    true,
                )?;
            }
        }
        Ok(())
    }

    /// Ensure every token in `tokens` has a hot row in the compact `DraftHead`,
    /// copying newly seen rows directly from unified `output_w` (zero duplicate host copy).
    fn note_tokens(&mut self, tokens: &[u32]) -> Result<(), Refusal> {
        let Some(mtp) = self.mtp.as_mut() else {
            return Ok(());
        };
        let row_bytes = mtp.head.row_bytes;
        let mut row_buf = vec![0_u8; row_bytes];
        for &tok in tokens {
            if let Some(row) = mtp.head.rows.touch(tok) {
                let src_off = (tok as usize).checked_mul(row_bytes).ok_or(Refusal::Size)?;
                self.output_w.download_at(src_off, &mut row_buf)?;
                mtp.head.w.upload_at(row * row_bytes, &row_buf)?;
                mtp.head.ids.upload_at(row * 4, &tok.to_le_bytes())?;
            }
        }
        Ok(())
    }

    fn read_argmax_rows(&self, rows: usize) -> Result<Vec<u32>, Refusal> {
        let mut raw = vec![0_u8; rows * 4];
        self.scratch.am_out.download_at(0, &mut raw)?;
        let mut out = Vec::with_capacity(rows);
        for chunk in raw.as_chunks::<4>().0 {
            let winner = u32::from_le_bytes(*chunk);
            if (winner as usize) >= self.cfg.vocab_size {
                return Err(shape(
                    "bonsai_metal_argmax",
                    format!(
                        "argmax returned invalid token id {winner} (all-NaN logits or vocab overflow)"
                    ),
                ));
            }
            out.push(winner);
        }
        Ok(out)
    }

    fn read_topk_rows(&self, rows: usize, k: usize) -> Result<(Vec<f32>, Vec<u32>), Refusal> {
        let n = rows.checked_mul(k).ok_or(Refusal::Size)?;
        let mut raw_v = vec![0_u8; n * 4];
        let mut raw_i = vec![0_u8; n * 4];
        self.scratch.topk_val.download_at(0, &mut raw_v)?;
        self.scratch.topk_id.download_at(0, &mut raw_i)?;
        let vals: Vec<f32> = raw_v
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let mut ids = Vec::with_capacity(n);
        for chunk in raw_i.as_chunks::<4>().0 {
            let id = u32::from_le_bytes(*chunk);
            if (id as usize) >= self.cfg.vocab_size {
                return Err(shape(
                    "bonsai_metal_topk",
                    format!("top_k returned invalid token id {id}"),
                ));
            }
            ids.push(id);
        }
        Ok((vals, ids))
    }

    fn read_chosen_rows(&self, rows: usize, first_pos: usize) -> Result<Vec<u32>, Refusal> {
        let Some((params, seed)) = self.sampler else {
            return self.read_argmax_rows(rows);
        };
        let k = params.top_k;
        let (all_vals, all_ids) = self.read_topk_rows(rows, k)?;
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let vals = all_vals.get(r * k..(r + 1) * k).ok_or(Refusal::Size)?;
            let ids = all_ids.get(r * k..(r + 1) * k).ok_or(Refusal::Size)?;
            let pos = u64::try_from(first_pos + r).map_err(|_| Refusal::Size)?;
            let at = pick(&params, vals, uniform(seed, pos));
            out.push(*ids.get(at).ok_or(Refusal::Size)?);
        }
        Ok(out)
    }

    fn read_chosen(&self, pos: usize) -> Result<u32, Refusal> {
        self.read_chosen_rows(1, pos)?
            .first()
            .copied()
            .ok_or(Refusal::Size)
    }

    /// Prefill `tokens` starting at `self.pos` using batched `B = 32` Metal 4 MPP
    /// passes and return the greedy next token predicted after the final prompt token.
    ///
    /// # Errors
    ///
    /// `Shape` if `tokens` is empty, out of vocabulary, overflows `max_seq`, or
    /// the engine is dirty; `Metal` on GPU fault.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32, Refusal> {
        self.prefill_cancellable(tokens, &mut || false)?
            .ok_or_else(|| shape("bonsai_metal_prefill", "unexpected cancellation"))
    }

    /// Batched `B = 32` prefill that polls `cancelled()` between chunks.
    ///
    /// Returns `Ok(None)` if `cancelled()` returned `true` (leaving the engine
    /// marked dirty until [`Self::reset`] or [`Self::restore_prefix`]).
    ///
    /// # Errors
    ///
    /// `Shape` on invalid tokens, overflow, or dirty state; `Metal` on GPU fault.
    pub fn prefill_cancellable(
        &mut self,
        tokens: &[u32],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Option<u32>, Refusal> {
        self.ensure_clean("bonsai_metal_prefill")?;
        if tokens.is_empty() {
            return Err(shape("bonsai_metal_prefill", "empty prompt"));
        }
        if self.pos + tokens.len() > self.max_seq {
            return Err(shape("bonsai_metal_prefill", "context length exceeded"));
        }
        for &tok in tokens {
            if (tok as usize) >= self.cfg.vocab_size {
                return Err(shape("bonsai_metal_prefill", "token id out of vocab"));
            }
        }
        self.note_tokens(tokens)?;
        self.last_round = None;
        self.valid_logits_rows = 0;

        self.dirty = true;
        let max_chunk = if self.deterministic {
            1
        } else {
            MAX_METAL_BATCH
        };
        let body_len = tokens.len() - 1;
        let mut offset = 0_usize;
        while offset < body_len {
            if cancelled() {
                return Ok(None);
            }
            let chunk_len = (body_len - offset).min(max_chunk);
            let chunk = tokens
                .get(offset..offset + chunk_len)
                .ok_or(Refusal::Size)?;
            let mut batch = self.device.batch()?;
            if let [single] = chunk {
                self.encode_token(&mut batch, *single, self.pos + offset, false)?;
            } else {
                self.encode_batch_trunk(
                    &mut batch,
                    Some(chunk),
                    self.pos + offset,
                    chunk_len,
                    false,
                    false,
                )?;
            }
            offset += chunk_len;
            if offset == body_len {
                if cancelled() {
                    let _ = batch.finish();
                    return Ok(None);
                }
                let last_tok = *tokens.last().ok_or(Refusal::Size)?;
                self.encode_token(&mut batch, last_tok, self.pos + body_len, true)?;
                batch.finish()?;
                self.pos += tokens.len();
                self.last_row = 0;
                self.valid_logits_rows = 1;
                self.dirty = false;
                let next = self.read_chosen(self.pos)?;
                self.note_tokens(&[next])?;
                return Ok(Some(next));
            }
            batch.finish()?;
        }
        if cancelled() {
            return Ok(None);
        }
        let mut batch = self.device.batch()?;
        let last_tok = *tokens.last().ok_or(Refusal::Size)?;
        self.encode_token(&mut batch, last_tok, self.pos + body_len, true)?;
        batch.finish()?;
        self.pos += tokens.len();
        self.last_row = 0;
        self.valid_logits_rows = 1;
        self.dirty = false;
        let next = self.read_chosen(self.pos)?;
        self.note_tokens(&[next])?;
        Ok(Some(next))
    }

    /// Batched `B = 32` prefill for prefix-snapshot boundaries (skips LM head).
    ///
    /// Returns `Ok(false)` if cancelled mid-prefill.
    ///
    /// # Errors
    ///
    /// `Shape` on invalid tokens, overflow, or dirty state; `Metal` on GPU fault.
    pub fn prefill_no_logits_cancellable(
        &mut self,
        tokens: &[u32],
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<bool, Refusal> {
        self.ensure_clean("bonsai_metal_prefill")?;
        if tokens.is_empty() {
            return Ok(true);
        }
        if self.pos + tokens.len() > self.max_seq {
            return Err(shape("bonsai_metal_prefill", "context length exceeded"));
        }
        for &tok in tokens {
            if (tok as usize) >= self.cfg.vocab_size {
                return Err(shape("bonsai_metal_prefill", "token id out of vocab"));
            }
        }
        self.note_tokens(tokens)?;
        self.last_round = None;
        self.valid_logits_rows = 0;

        self.dirty = true;
        let max_chunk = if self.deterministic {
            1
        } else {
            MAX_METAL_BATCH
        };
        let mut offset = 0_usize;
        while offset < tokens.len() {
            if cancelled() {
                return Ok(false);
            }
            let chunk_len = (tokens.len() - offset).min(max_chunk);
            let chunk = tokens
                .get(offset..offset + chunk_len)
                .ok_or(Refusal::Size)?;
            let mut batch = self.device.batch()?;
            if let [single] = chunk {
                self.encode_token(&mut batch, *single, self.pos + offset, false)?;
            } else {
                self.encode_batch_trunk(
                    &mut batch,
                    Some(chunk),
                    self.pos + offset,
                    chunk_len,
                    false,
                    false,
                )?;
            }
            batch.finish()?;
            offset += chunk_len;
        }
        self.pos += tokens.len();
        self.dirty = false;
        Ok(true)
    }

    /// Run one plain single-token decode step for `tok`, returning the greedy next
    /// token ID and leaving row `0` logits available via [`Self::read_logits`].
    ///
    /// # Errors
    ///
    /// `Shape` on out-of-range token, dirty state, or context overflow; `Metal` on GPU fault.
    pub fn step_plain(&mut self, tok: u32) -> Result<u32, Refusal> {
        self.ensure_clean("bonsai_metal_step")?;
        if (tok as usize) >= self.cfg.vocab_size {
            return Err(shape("bonsai_metal_step", "token id out of vocab"));
        }
        if self.pos + 1 > self.max_seq {
            return Err(shape("bonsai_metal_step", "context length exceeded"));
        }
        self.last_round = None;
        self.valid_logits_rows = 0;
        self.dirty = true;
        let mut batch = self.device.batch()?;
        self.encode_token(&mut batch, tok, self.pos, true)?;
        batch.finish()?;
        self.pos += 1;
        self.last_row = 0;
        self.valid_logits_rows = 1;
        self.dirty = false;
        let next = self.read_chosen(self.pos)?;
        self.note_tokens(&[next])?;
        Ok(next)
    }

    /// Native `blk.64` `Q4_0` MTP speculative decode step (`n_draft` in `0..=7`),
    /// preserving the batched verifier's target distribution.
    ///
    /// # Errors
    ///
    /// `Shape` on invalid token/state/overflow; `Metal` on GPU fault.
    pub fn step_mtp(&mut self, tok: u32, n_draft: usize) -> Result<Vec<u32>, Refusal> {
        self.step_mtp_until(tok, n_draft, None)
    }

    /// [`Self::step_mtp_until`] with the draft count in `0..=max_draft` selected
    /// adaptively by [`MetalDraftPolicy`].
    ///
    /// # Errors
    ///
    /// As [`Self::step_mtp_until`].
    pub fn step_mtp_auto(
        &mut self,
        tok: u32,
        max_draft: usize,
        stop_tok: Option<u32>,
    ) -> Result<Vec<u32>, Refusal> {
        let cap = if self.tree_draft {
            // `TwigTree::bonsai_default` (`Twig-8A`) has maximum depth 4.
            max_draft.min(4)
        } else {
            max_draft.min(MAX_METAL_DRAFT_LEN)
        };
        let k = self.draft_policy.pick(cap);
        let before = self.mtp_stats;
        let out = self.step_mtp_until(tok, k, stop_tok)?;
        let drafted = self.mtp_stats.drafted - before.drafted;
        if drafted > 0 && stop_tok.is_none_or(|s| out.last() != Some(&s)) {
            self.draft_policy
                .observe(drafted, self.mtp_stats.accepted - before.accepted);
        }
        Ok(out)
    }

    /// Native `blk.64` `Q4_0` MTP speculative decode step (preserving the
    /// batched verifier's target distribution) that halts acceptance immediately
    /// if `stop_tok` (e.g. `</think>`) is emitted so the caller can transition
    /// cleanly to schema-guided decoding with exact KV/GDN alignment.
    ///
    /// # Errors
    ///
    /// `Shape` on out-of-range token, dirty state, or context overflow; `Metal` on GPU fault.
    pub fn step_mtp_until(
        &mut self,
        tok: u32,
        n_draft: usize,
        stop_tok: Option<u32>,
    ) -> Result<Vec<u32>, Refusal> {
        self.ensure_clean("bonsai_metal_mtp")?;
        if (tok as usize) >= self.cfg.vocab_size {
            return Err(shape("bonsai_metal_mtp", "token id out of vocab"));
        }
        let avail = self.max_seq.saturating_sub(self.pos);
        if avail == 0 {
            return Err(shape("bonsai_metal_mtp", "context length exceeded"));
        }
        let k_draft = if self.mtp.is_some() && !self.has_active_lora() && !self.deterministic {
            n_draft
                .min(MAX_METAL_DRAFT_LEN)
                .min(avail.saturating_sub(1))
        } else {
            0
        };
        if k_draft == 0 {
            return Ok(vec![self.step_plain(tok)?]);
        }
        if self.tree_draft
            && self.mtp.as_ref().is_some_and(|m| {
                (self.sampled_draft && self.sampler.is_some()) || m.head.rows.tok_of.len() >= 2
            })
        {
            return self.step_mtp_twig_until(tok, k_draft, stop_tok);
        }

        let hid = self.cfg.hidden;
        let base_pos = self.pos;
        let n_rows = 1 + k_draft;
        let bank = self.gdn_bank;

        self.valid_logits_rows = 0;
        self.dirty = true;
        self.scratch.tok_ids_buf.upload_at(0, &tok.to_le_bytes())?;

        // Phase 1+2: GPU-chained `k_draft` blk.64 draft steps + `B = 1 + k_draft`
        // trunk verify + LM head + batched argmax/top-k in ONE Metal command buffer.
        let mut batch = self.device.batch()?;
        for step in 0..k_draft {
            self.encode_mtp_draft_step(&mut batch, step, base_pos + step, base_pos)?;
        }
        self.encode_batch_trunk(&mut batch, None, base_pos, n_rows, true, true)?;
        batch.finish()?;

        // Read back the drafted token chain and verify (Leviathan/Chen sampled or deterministic).
        let mut tok_raw = vec![0_u8; n_rows * 4];
        self.scratch.tok_ids_buf.download_at(0, &mut tok_raw)?;
        let tok_all: Vec<u32> = tok_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let drafts = tok_all.get(1..=k_draft).ok_or(Refusal::Size)?;

        let mut emitted = Vec::with_capacity(n_rows);
        let mut n_accept = 0_usize;
        if self.sampled_draft
            && let Some((params, seed)) = self.sampler
        {
            let round_seed = sampled_retry_seed(seed, self.sampled_retry_epoch);
            let k = params.top_k;
            let draft_k = self
                .mtp
                .as_ref()
                .map_or(k, |m| k.min(m.head.rows.tok_of.len()));
            let (all_vals, all_ids) = self.read_topk_rows(n_rows, k)?;
            let n_d = k_draft.checked_mul(draft_k).ok_or(Refusal::Size)?;
            let mut raw_qp = vec![0_u8; n_d * 4];
            let mut raw_qi = vec![0_u8; n_d * 4];
            self.scratch.draft_q_prob.download_at(0, &mut raw_qp)?;
            self.scratch.draft_q_id.download_at(0, &mut raw_qi)?;
            let dq_probs: Vec<f32> = raw_qp
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let dq_ids: Vec<u32> = raw_qi
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            let mut hit_stop = false;
            for (i, &d_tok) in drafts.iter().enumerate() {
                let t_vals = all_vals.get(i * k..(i + 1) * k).ok_or(Refusal::Size)?;
                let t_ids = all_ids.get(i * k..(i + 1) * k).ok_or(Refusal::Size)?;
                let q_p = dq_probs
                    .get(i * draft_k..(i + 1) * draft_k)
                    .ok_or(Refusal::Size)?;
                let q_i = dq_ids
                    .get(i * draft_k..(i + 1) * draft_k)
                    .ok_or(Refusal::Size)?;
                let pos_u = u64::try_from(base_pos + 1 + i).map_err(|_| Refusal::Size)?;
                let (v_tok, acc) = verify_speculative_step(
                    &params,
                    (t_vals, t_ids),
                    d_tok,
                    (q_p, q_i),
                    round_seed,
                    pos_u,
                );
                emitted.push(v_tok);
                if stop_tok == Some(v_tok) {
                    hit_stop = true;
                    break;
                }
                if acc {
                    n_accept += 1;
                } else {
                    break;
                }
            }
            if !hit_stop && n_accept == k_draft {
                let t_vals = all_vals
                    .get(k_draft * k..(k_draft + 1) * k)
                    .ok_or(Refusal::Size)?;
                let t_ids = all_ids
                    .get(k_draft * k..(k_draft + 1) * k)
                    .ok_or(Refusal::Size)?;
                let pos_u = u64::try_from(base_pos + 1 + k_draft).map_err(|_| Refusal::Size)?;
                let at = pick(&params, t_vals, uniform(round_seed, pos_u));
                emitted.push(*t_ids.get(at).ok_or(Refusal::Size)?);
            }
        } else {
            let verified = self.read_chosen_rows(n_rows, base_pos + 1)?;
            let mut hit_stop = false;
            for (i, &d_tok) in drafts.iter().enumerate() {
                let v_tok = *verified.get(i).ok_or(Refusal::Size)?;
                emitted.push(v_tok);
                if stop_tok == Some(v_tok) {
                    hit_stop = true;
                    break;
                }
                if v_tok == d_tok {
                    n_accept += 1;
                } else {
                    break;
                }
            }
            if !hit_stop && n_accept == k_draft {
                let bonus = *verified.get(k_draft).ok_or(Refusal::Size)?;
                emitted.push(bonus);
            }
        }

        // Phase 3: Roll back GDN state ONLY if partial accept, refresh blk.64 KV for
        // accepted drafts with TRUE trunk h_nextn[0..n_accept], and update pending_h.
        let mut post = self.device.batch()?;
        if n_accept < k_draft {
            self.encode_rollback_gdn_and_replay(&mut post, n_accept, bank)?;
        }
        if n_accept > 0 {
            let rope_buf = &self.scratch.rope_cs;
            let acc_rope = rope_cos_sin_batch_bytes(
                self.cfg.rope_dim,
                base_pos + 1,
                n_accept,
                f64::from(self.cfg.rope_freq_base),
            );
            rope_buf.upload_at(0, &acc_rope)?;
            self.encode_mtp_kv_only_b(
                &mut post,
                None,
                1,
                &self.scratch.h_nextn,
                rope_buf,
                base_pos + 1,
                n_accept,
            )?;
        }
        self.kernels.encode_copy_f32(
            &mut post,
            &self.scratch.pending_h,
            &self.scratch.h_nextn,
            0,
            n_accept * hid,
            hid,
        )?;
        post.finish()?;

        self.gdn_bank = bank ^ 1;
        self.pos += 1 + n_accept;
        self.dirty = false;
        self.note_tokens(&emitted)?;
        self.mtp_stats.rounds += 1;
        self.mtp_stats.drafted += k_draft;
        self.mtp_stats.accepted += n_accept;
        self.mtp_stats.emitted += emitted.len();
        self.last_row = emitted.len().saturating_sub(1);
        self.valid_logits_rows = emitted.len();
        self.last_round = Some(LastRound {
            base_pos,
            win_nodes: (0..=n_accept).collect(),
        });
        Ok(emitted)
    }

    /// `Twig` factorized token-level tree speculative decode step over up to 16
    /// drafted nodes (depth `<= 7`, top-2 branching) with zero extra GDN state
    /// copies and exact target-distribution preservation.
    fn step_mtp_twig_until(
        &mut self,
        tok: u32,
        max_depth: usize,
        stop_tok: Option<u32>,
    ) -> Result<Vec<u32>, Refusal> {
        let base_pos = self.pos;
        let avail = self.max_seq.saturating_sub(base_pos);
        let tree = TwigTree::bonsai_default(
            max_depth.min(MAX_METAL_DRAFT_LEN),
            avail.min(DEFAULT_TWIG_NODES),
        );
        self.step_mtp_with_tree(tok, &tree, stop_tok)
    }

    fn step_mtp_with_tree(
        &mut self,
        tok: u32,
        tree: &TwigTree,
        stop_tok: Option<u32>,
    ) -> Result<Vec<u32>, Refusal> {
        let base_pos = self.pos;
        if tree.n_nodes() <= 1 || tree.draft_levels().is_empty() {
            return Ok(vec![self.step_plain(tok)?]);
        }
        if tree.n_nodes() > MAX_VERIFY_BATCH {
            return Err(shape(
                "bonsai_metal_twig",
                format!(
                    "tree has {} nodes, exceeds MAX_VERIFY_BATCH={MAX_VERIFY_BATCH}",
                    tree.n_nodes()
                ),
            ));
        }

        let hid = self.cfg.hidden;
        let n_nodes = tree.n_nodes();
        let bank = self.gdn_bank;

        let tree_positions: Vec<usize> = tree
            .depths()
            .iter()
            .map(|&d| base_pos + d as usize)
            .collect();
        let tree_rope = rope_cos_sin_positions_bytes(
            self.cfg.rope_dim,
            &tree_positions,
            f64::from(self.cfg.rope_freq_base),
        );

        self.valid_logits_rows = 0;
        self.dirty = true;
        self.scratch.tok_ids_buf.upload_at(0, &tok.to_le_bytes())?;
        self.scratch.rope_cs.upload_at(0, &tree_rope)?;

        // Phase 1+2: batched `blk.64` tree levels + single-pass `B = n_nodes`
        // factorized GDN + tree-masked Q4 Flash-SDPA trunk + LM head in ONE batch.
        let mut batch = self.device.batch()?;
        for level in tree.draft_levels() {
            self.encode_mtp_draft_tree_level(&mut batch, level, base_pos)?;
        }
        self.encode_tree_trunk(&mut batch, tree, base_pos)?;
        batch.finish()?;

        // Read back all drafted tokens across the tree and verify on host.
        let mut tok_raw = vec![0_u8; n_nodes * 4];
        self.scratch.tok_ids_buf.download_at(0, &mut tok_raw)?;
        let draft_tokens: Vec<u32> = tok_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        for &d_tok in &draft_tokens {
            if (d_tok as usize) >= self.cfg.vocab_size {
                return Err(shape("bonsai_metal_twig", "draft token id out of vocab"));
            }
        }

        let res = if self.sampled_draft
            && let Some((params, seed)) = self.sampler
        {
            let round_seed = sampled_retry_seed(seed, self.sampled_retry_epoch);
            let k = params.top_k;
            let draft_k = self
                .mtp
                .as_ref()
                .map_or(k, |m| k.min(m.head.rows.tok_of.len()));
            let (all_vals, all_ids) = self.read_topk_rows(n_nodes, k)?;
            let n_d = n_nodes.checked_mul(draft_k).ok_or(Refusal::Size)?;
            let mut raw_qp = vec![0_u8; n_d * 4];
            let mut raw_qi = vec![0_u8; n_d * 4];
            self.scratch.draft_q_prob.download_at(0, &mut raw_qp)?;
            self.scratch.draft_q_id.download_at(0, &mut raw_qi)?;
            let dq_probs: Vec<f32> = raw_qp
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let dq_ids: Vec<u32> = raw_qi
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            verify_twig_sampled(
                tree,
                &params,
                &draft_tokens,
                &all_vals,
                &all_ids,
                k,
                &dq_probs,
                &dq_ids,
                draft_k,
                round_seed,
                base_pos,
                stop_tok,
            )
        } else {
            let chosen = if let Some((params, seed)) = self.sampler {
                let k = params.top_k;
                let (all_vals, all_ids) = self.read_topk_rows(n_nodes, k)?;
                let mut out = Vec::with_capacity(n_nodes);
                for (u, &d_u32) in tree.depths().iter().enumerate() {
                    let vals = all_vals.get(u * k..(u + 1) * k).ok_or(Refusal::Size)?;
                    let ids = all_ids.get(u * k..(u + 1) * k).ok_or(Refusal::Size)?;
                    let depth = d_u32 as usize;
                    let pos = u64::try_from(base_pos + 1 + depth).map_err(|_| Refusal::Size)?;
                    let at = pick(&params, vals, uniform(seed, pos));
                    out.push(*ids.get(at).ok_or(Refusal::Size)?);
                }
                out
            } else {
                self.read_argmax_rows(n_nodes)?
            };
            verify_twig_deterministic(tree, &draft_tokens, &chosen, stop_tok)
        };

        if res.emitted.len() != res.win_nodes.len() || res.win_nodes.len() != 1 + res.n_accept {
            return Err(shape(
                "bonsai_metal_twig",
                "twig verification returned inconsistent winning path",
            ));
        }

        // Phase 3: compact 16 full-attention KV caches, commit 48 GDN states along
        // `win_nodes` (`bank -> bank ^ 1`, zero GEMVs), refresh `blk.64` KV with true
        // trunk `h_nextn[win_nodes[..n_accept]]`, and update `pending_h`.
        let mut post = self.device.batch()?;
        for kv in &self.attn_kv {
            self.kernels.encode_kv_compact_q4(
                &mut post,
                &kv.k,
                &kv.v,
                self.cfg.num_kv_heads,
                BONSAI_KV_Q4_ROW_BYTES,
                base_pos,
                self.max_seq,
                &res.win_nodes,
            )?;
        }
        self.encode_rollback_gdn_path(&mut post, &res.win_nodes, bank)?;
        if res.n_accept > 0 {
            let win_toks: Vec<u32> = res
                .win_nodes
                .iter()
                .skip(1)
                .map(|&node| draft_tokens.get(node).copied().ok_or(Refusal::Size))
                .collect::<Result<_, _>>()?;
            let h_prev_idx = res.win_nodes.get(..res.n_accept).ok_or(Refusal::Size)?;
            self.kernels.encode_gather_rows_f32(
                &mut post,
                &self.scratch.mtp_h_in,
                &self.scratch.h_nextn,
                hid,
                MAX_VERIFY_BATCH,
                h_prev_idx,
            )?;
            let acc_rope = rope_cos_sin_batch_bytes(
                self.cfg.rope_dim,
                base_pos + 1,
                res.n_accept,
                f64::from(self.cfg.rope_freq_base),
            );
            self.scratch.rope_cs.upload_at(0, &acc_rope)?;
            self.encode_mtp_kv_only_b(
                &mut post,
                Some(&win_toks),
                0,
                &self.scratch.mtp_h_in,
                &self.scratch.rope_cs,
                base_pos + 1,
                res.n_accept,
            )?;
        }
        let last_win_node = *res.win_nodes.last().ok_or(Refusal::Size)?;
        self.kernels.encode_copy_f32(
            &mut post,
            &self.scratch.pending_h,
            &self.scratch.h_nextn,
            0,
            last_win_node * hid,
            hid,
        )?;
        post.finish()?;

        self.gdn_bank = bank ^ 1;
        self.pos += 1 + res.n_accept;
        self.dirty = false;
        self.note_tokens(&res.emitted)?;
        self.mtp_stats.rounds += 1;
        self.mtp_stats.drafted += res.path_drafted;
        self.mtp_stats.accepted += res.n_accept;
        self.mtp_stats.emitted += res.emitted.len();
        if res.took_alt_branch {
            self.tree_alt_branches = self.tree_alt_branches.saturating_add(1);
        }
        self.last_row = res.n_accept;
        self.valid_logits_rows = res.win_nodes.len();
        self.last_round = Some(LastRound {
            base_pos,
            win_nodes: res.win_nodes,
        });
        Ok(res.emitted)
    }

    /// Rewind the tail of the most recent MTP draft round so only the first
    /// `keep` (`<= kept`) drafts stay committed (for exact early stop/EOS/guide
    /// alignment without disturbing trunk KV or GDN state).
    ///
    /// # Errors
    ///
    /// `Shape` if no draft round is active or `keep > kept`; `Metal` on GPU fault.
    pub fn rewind_round(&mut self, keep: usize) -> Result<(), Refusal> {
        self.ensure_clean("bonsai_metal_rewind")?;
        let Some(lr) = self.last_round.clone() else {
            return Err(shape("bonsai_metal_rewind", "no draft round to rewind"));
        };
        let kept = lr.win_nodes.len().saturating_sub(1);
        if keep > kept {
            return Err(shape(
                "bonsai_metal_rewind",
                "keep exceeds accepted draft count",
            ));
        }
        if keep < kept {
            let src_bank = self.gdn_bank ^ 1;
            let hid = self.cfg.hidden;
            let keep_path = lr.win_nodes.get(..=keep).ok_or(Refusal::Size)?;
            let target_node = *keep_path.last().ok_or(Refusal::Size)?;
            self.valid_logits_rows = 0;
            self.dirty = true;
            let mut batch = self.device.batch()?;
            self.encode_rollback_gdn_path(&mut batch, keep_path, src_bank)?;
            self.kernels.encode_copy_f32(
                &mut batch,
                &self.scratch.pending_h,
                &self.scratch.h_nextn,
                0,
                target_node * hid,
                hid,
            )?;
            batch.finish()?;
            self.pos = lr.base_pos + 1 + keep;
            self.mtp_stats.accepted = self.mtp_stats.accepted.saturating_sub(kept - keep);
            self.mtp_stats.emitted = self.mtp_stats.emitted.saturating_sub(kept - keep);
            self.sampled_retry_epoch = self.sampled_retry_epoch.wrapping_add(1);
            self.last_round = Some(LastRound {
                base_pos: lr.base_pos,
                win_nodes: keep_path.to_vec(),
            });
            self.dirty = false;
        }
        self.last_row = keep;
        self.valid_logits_rows = keep + 1;
        Ok(())
    }

    /// Copy the most recent step's full vocabulary logits (`vocab_size` floats,
    /// from row [`Self::last_row`]) from unified GPU memory into `out`.
    ///
    /// # Errors
    ///
    /// `Shape` if `out.len() != vocab_size`; `Metal` on readback error.
    pub fn read_logits(&self, out: &mut [f32]) -> Result<(), Refusal> {
        self.read_logits_row(self.last_row, out)
    }

    /// Copy vocabulary logits for row `row` (`0..self.valid_logits_rows`) of
    /// the last trunk pass from unified GPU memory into `out`.
    ///
    /// # Errors
    ///
    /// `Shape` if the engine is dirty, no valid logits exist for `row`, or
    /// `out.len() != vocab_size`; `Metal` on readback error.
    pub fn read_logits_row(&self, row: usize, out: &mut [f32]) -> Result<(), Refusal> {
        self.ensure_clean("bonsai_metal_logits")?;
        if row >= self.valid_logits_rows || row >= MAX_VERIFY_BATCH {
            return Err(shape(
                "bonsai_metal_logits",
                "logits row unavailable for current engine state",
            ));
        }
        let phys_row = self
            .last_round
            .as_ref()
            .and_then(|lr| lr.win_nodes.get(row).copied())
            .unwrap_or(row);
        if phys_row >= MAX_VERIFY_BATCH {
            return Err(shape(
                "bonsai_metal_logits",
                "physical logits row out of bounds",
            ));
        }
        if out.len() != self.cfg.vocab_size {
            return Err(shape("bonsai_metal_logits", "output slice length mismatch"));
        }
        let mut raw = self.scratch.logits_raw.borrow_mut();
        let row_bytes = self.cfg.vocab_size * 4;
        self.scratch
            .logits
            .download_at(phys_row * row_bytes, &mut raw)?;
        for (dst, chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*chunk);
        }
        Ok(())
    }

    /// Snapshot all 48 GDN recurrent states, active `Q4_0` KV cache rows `0..self.pos`,
    /// and (when loaded) `blk.64` MTP KV + `pending_h` for warm multi-turn prefix reuse.
    ///
    /// # Errors
    ///
    /// `Shape` if the engine is dirty; `Metal` on readback error.
    pub fn snapshot_prefix(&self) -> Result<BonsaiMetalSnapshot, Refusal> {
        self.ensure_clean("bonsai_metal_snapshot")?;
        let bank = self.gdn_bank;
        let mut gdn_conv = Vec::with_capacity(self.gdn_states.len());
        let mut gdn_ssm = Vec::with_capacity(self.gdn_states.len());
        for st in &self.gdn_states {
            let conv = st.conv(bank)?;
            let mut c = vec![0_u8; conv.bytes()];
            conv.download(&mut c)?;
            gdn_conv.push(c);
            let ssm = st.ssm(bank)?;
            let mut s = vec![0_u8; ssm.bytes()];
            ssm.download(&mut s)?;
            gdn_ssm.push(s);
        }
        let row_bytes = self.pos * BONSAI_KV_Q4_ROW_BYTES;
        let head_stride = self.max_seq * BONSAI_KV_Q4_ROW_BYTES;
        let nkv = self.cfg.num_kv_heads;
        let mut kv_k = Vec::with_capacity(self.attn_kv.len());
        let mut kv_v = Vec::with_capacity(self.attn_kv.len());
        for kv in &self.attn_kv {
            let mut kb = vec![0_u8; nkv * row_bytes];
            let mut vb = vec![0_u8; nkv * row_bytes];
            for h in 0..nkv {
                if row_bytes > 0 {
                    let dst = h * row_bytes..(h + 1) * row_bytes;
                    let ks = kb.get_mut(dst.clone()).ok_or(Refusal::Size)?;
                    kv.k.download_at(h * head_stride, ks)?;
                    let vs = vb.get_mut(dst).ok_or(Refusal::Size)?;
                    kv.v.download_at(h * head_stride, vs)?;
                }
            }
            kv_k.push(kb);
            kv_v.push(vb);
        }
        let (pending_h, mtp_kv_k, mtp_kv_v) = if let Some(mtp) = &self.mtp {
            let mut ph = vec![0_u8; self.scratch.pending_h.bytes()];
            self.scratch.pending_h.download(&mut ph)?;
            let mut mk = vec![0_u8; nkv * row_bytes];
            let mut mv = vec![0_u8; nkv * row_bytes];
            for h in 0..nkv {
                if row_bytes > 0 {
                    let dst = h * row_bytes..(h + 1) * row_bytes;
                    let ks = mk.get_mut(dst.clone()).ok_or(Refusal::Size)?;
                    mtp.kv.k.download_at(h * head_stride, ks)?;
                    let vs = mv.get_mut(dst).ok_or(Refusal::Size)?;
                    mtp.kv.v.download_at(h * head_stride, vs)?;
                }
            }
            (ph, mk, mv)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        Ok(BonsaiMetalSnapshot {
            pos: self.pos,
            model_tag: self.model_tag,
            hidden: self.cfg.hidden,
            num_kv_heads: self.cfg.num_kv_heads,
            has_mtp: self.mtp.is_some(),
            gdn_conv,
            gdn_ssm,
            kv_k,
            kv_v,
            pending_h,
            mtp_kv_k,
            mtp_kv_v,
        })
    }

    /// Restore a prefix snapshot taken by [`Self::snapshot_prefix`].
    ///
    /// Validates every shape, inner payload byte length, and MTP compatibility
    /// before mutating GPU buffers, and keeps the engine marked dirty if any
    /// upload fails mid-restore.
    ///
    /// # Errors
    ///
    /// `Shape` on snapshot mismatch; `Metal` on upload failure.
    pub fn restore_prefix(&mut self, snap: &BonsaiMetalSnapshot) -> Result<(), Refusal> {
        let row_bytes = snap
            .pos
            .checked_mul(BONSAI_KV_Q4_ROW_BYTES)
            .ok_or(Refusal::Size)?;
        let nkv = self.cfg.num_kv_heads;
        let expected_kv_bytes = nkv.checked_mul(row_bytes).ok_or(Refusal::Size)?;
        if snap.pos > self.max_seq
            || snap.model_tag != self.model_tag
            || snap.hidden != self.cfg.hidden
            || snap.num_kv_heads != nkv
            || snap.has_mtp != self.mtp.is_some()
            || snap.gdn_conv.len() != self.gdn_states.len()
            || snap.gdn_ssm.len() != self.gdn_states.len()
            || snap.kv_k.len() != self.attn_kv.len()
            || snap.kv_v.len() != self.attn_kv.len()
        {
            return Err(shape("bonsai_metal_restore", "snapshot incompatible"));
        }
        for (i, st) in self.gdn_states.iter().enumerate() {
            let c = snap.gdn_conv.get(i).ok_or(Refusal::Size)?;
            let s = snap.gdn_ssm.get(i).ok_or(Refusal::Size)?;
            if c.len() != st.conv_hist0.bytes() || s.len() != st.ssm_state0.bytes() {
                return Err(shape(
                    "bonsai_metal_restore",
                    "snapshot GDN state byte length mismatch",
                ));
            }
        }
        for i in 0..self.attn_kv.len() {
            let kb = snap.kv_k.get(i).ok_or(Refusal::Size)?;
            let vb = snap.kv_v.get(i).ok_or(Refusal::Size)?;
            if kb.len() != expected_kv_bytes || vb.len() != expected_kv_bytes {
                return Err(shape(
                    "bonsai_metal_restore",
                    "snapshot KV cache byte length mismatch",
                ));
            }
        }
        if self.mtp.is_some() {
            if snap.pending_h.len() != self.scratch.pending_h.bytes()
                || snap.mtp_kv_k.len() != expected_kv_bytes
                || snap.mtp_kv_v.len() != expected_kv_bytes
            {
                return Err(shape(
                    "bonsai_metal_restore",
                    "snapshot MTP payload byte length mismatch",
                ));
            }
        } else if !snap.pending_h.is_empty()
            || !snap.mtp_kv_k.is_empty()
            || !snap.mtp_kv_v.is_empty()
        {
            return Err(shape(
                "bonsai_metal_restore",
                "unexpected MTP payload in non-MTP snapshot",
            ));
        }

        // Keep engine dirty until every GPU upload completes cleanly.
        self.dirty = true;
        self.valid_logits_rows = 0;
        self.last_round = None;

        for (i, st) in self.gdn_states.iter().enumerate() {
            let c = snap.gdn_conv.get(i).ok_or(Refusal::Size)?;
            let s = snap.gdn_ssm.get(i).ok_or(Refusal::Size)?;
            st.conv_hist0.upload(c)?;
            st.ssm_state0.upload(s)?;
        }
        let head_stride = self.max_seq * BONSAI_KV_Q4_ROW_BYTES;
        for (i, kv) in self.attn_kv.iter().enumerate() {
            let kb = snap.kv_k.get(i).ok_or(Refusal::Size)?;
            let vb = snap.kv_v.get(i).ok_or(Refusal::Size)?;
            for h in 0..nkv {
                if row_bytes > 0 {
                    let src = h * row_bytes..(h + 1) * row_bytes;
                    let ks = kb.get(src.clone()).ok_or(Refusal::Size)?;
                    kv.k.upload_at(h * head_stride, ks)?;
                    let vs = vb.get(src).ok_or(Refusal::Size)?;
                    kv.v.upload_at(h * head_stride, vs)?;
                }
            }
        }
        if let Some(mtp) = &self.mtp {
            self.scratch.pending_h.upload(&snap.pending_h)?;
            for h in 0..nkv {
                if row_bytes > 0 {
                    let src = h * row_bytes..(h + 1) * row_bytes;
                    let ks = snap.mtp_kv_k.get(src.clone()).ok_or(Refusal::Size)?;
                    mtp.kv.k.upload_at(h * head_stride, ks)?;
                    let vs = snap.mtp_kv_v.get(src).ok_or(Refusal::Size)?;
                    mtp.kv.v.upload_at(h * head_stride, vs)?;
                }
            }
        }
        self.gdn_bank = 0;
        self.pos = snap.pos;
        self.dirty = false;
        self.last_row = 0;
        self.valid_logits_rows = 0;
        self.last_round = None;
        self.sampled_retry_epoch = self.sampled_retry_epoch.wrapping_add(1);
        Ok(())
    }

    /// Canonical 32-byte SHA-256 checkpoint fingerprint shared across Metal and CUDA.
    #[must_use]
    pub const fn model_fingerprint(&self) -> [u8; 32] {
        self.model_fingerprint
    }

    /// Canonical `.slipsnap` layout descriptor for this engine.
    #[must_use]
    pub fn snapshot_layout(&self) -> crate::snapshot::SnapshotLayout {
        let conv_keep = self.cfg.ssm_conv_kernel.saturating_sub(1);
        let conv_dim = self
            .cfg
            .ssm_group_count
            .saturating_mul(self.cfg.ssm_state_size)
            .saturating_mul(2)
            .saturating_add(self.cfg.ssm_inner_size);
        crate::snapshot::SnapshotLayout {
            hidden: u32::try_from(self.cfg.hidden).unwrap_or(u32::MAX),
            num_gdn_layers: u32::try_from(self.gdn_states.len()).unwrap_or(u32::MAX),
            gdn_conv_dim: u32::try_from(conv_dim).unwrap_or(u32::MAX),
            gdn_conv_keep: u32::try_from(conv_keep).unwrap_or(u32::MAX),
            gdn_num_v_heads: u32::try_from(self.cfg.ssm_time_step_rank).unwrap_or(u32::MAX),
            gdn_head_dim: u32::try_from(self.cfg.ssm_state_size).unwrap_or(u32::MAX),
            num_attn_layers: u32::try_from(self.attn_kv.len()).unwrap_or(u32::MAX),
            num_kv_heads: u32::try_from(self.cfg.num_kv_heads).unwrap_or(u32::MAX),
            attn_head_dim: u32::try_from(self.cfg.head_dim).unwrap_or(u32::MAX),
            kv_dtype: crate::snapshot::KV_DTYPE_Q4_0,
            has_mtp: self.mtp.is_some(),
        }
    }

    /// Download the committed prefix `0..self.pos` into a backend-agnostic
    /// [`crate::snapshot::RawBonsaiSnapshot`] ready for `.slipsnap` encoding.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] if the engine is dirty, `tokens.len() != self.pos`,
    /// or GPU readback fails.
    pub fn snapshot_raw(
        &self,
        tokens: &[u32],
        scope_digest: [u8; 32],
    ) -> Result<crate::snapshot::RawBonsaiSnapshot, Refusal> {
        if tokens.len() != self.pos {
            return Err(shape(
                "bonsai_metal_snapshot_raw",
                "tokens length != engine pos",
            ));
        }
        let snap = self.snapshot_prefix()?;
        Ok(crate::snapshot::RawBonsaiSnapshot {
            model_fingerprint_sha256: self.model_fingerprint,
            scope_digest,
            tokens: tokens.to_vec(),
            layout: self.snapshot_layout(),
            gdn_conv: snap.gdn_conv,
            gdn_ssm: snap.gdn_ssm,
            kv_k: snap.kv_k,
            kv_v: snap.kv_v,
            pending_h: snap.pending_h,
            mtp_kv_k: snap.mtp_kv_k,
            mtp_kv_v: snap.mtp_kv_v,
        })
    }

    /// Restore a verified [`crate::snapshot::RawBonsaiSnapshot`] onto Metal GPU buffers.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on fingerprint, layout, or length mismatch, or Metal upload error.
    pub fn restore_raw(&mut self, raw: &crate::snapshot::RawBonsaiSnapshot) -> Result<(), Refusal> {
        if raw.model_fingerprint_sha256 != self.model_fingerprint
            || raw.layout != self.snapshot_layout()
        {
            return Err(shape(
                "bonsai_metal_restore_raw",
                "snapshot fingerprint or layout mismatch",
            ));
        }
        let snap = BonsaiMetalSnapshot {
            pos: raw.tokens.len(),
            model_tag: self.model_tag,
            hidden: self.cfg.hidden,
            num_kv_heads: self.cfg.num_kv_heads,
            has_mtp: self.mtp.is_some(),
            gdn_conv: raw.gdn_conv.clone(),
            gdn_ssm: raw.gdn_ssm.clone(),
            kv_k: raw.kv_k.clone(),
            kv_v: raw.kv_v.clone(),
            pending_h: raw.pending_h.clone(),
            mtp_kv_k: raw.mtp_kv_k.clone(),
            mtp_kv_v: raw.mtp_kv_v.clone(),
        };
        self.restore_prefix(&snap)
    }
}

enum CachedMetalPayload {
    Raw(BonsaiMetalSnapshot),
    Compressed(Box<crate::snapshot::CompressedSnapshot>),
}

impl CachedMetalPayload {
    fn pos(&self) -> usize {
        match self {
            Self::Raw(s) => s.pos(),
            Self::Compressed(c) => c.header.pos as usize,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Raw(s) => s.bytes(),
            Self::Compressed(c) => c.bytes.len(),
        }
    }

    fn uncompressed_bytes(&self) -> usize {
        match self {
            Self::Raw(s) => s.bytes(),
            Self::Compressed(c) => c.uncompressed_bytes,
        }
    }
}

struct CachedMetalPrefix {
    scope_digest: [u8; 32],
    tokens: Vec<u32>,
    payload: CachedMetalPayload,
}

/// Choose the next token under optional sampler, history penalties, and
/// schema guide. When `guide` is `Some`, this function has **sole ownership**
/// of advancing the guide (never call `guide.advance` again for the returned
/// token!). Returns `(chosen_token, opened_tool_call)`.
#[allow(
    clippy::too_many_arguments,
    reason = "pure token-selection helper shared with unit tests"
)]
fn select_next_token<F>(
    raw_greedy: u32,
    mut read_logits: F,
    vocab_pieces: &[Vec<u8>],
    white_toks: &[u32],
    is_eos: impl Fn(u32) -> bool,
    tool_call_open: u32,
    calls_allowed: bool,
    answer_begun: bool,
    pos: u64,
    sampler: &Sampler,
    history: &History,
    guide: Option<&mut AnswerGuide>,
    force_greedy: bool,
) -> Result<(u32, bool), String>
where
    F: FnMut() -> Result<Vec<f32>, String>,
{
    let greedy_sampler = SamplingOptions::default().resolve(None, 0);
    let active = if force_greedy {
        &greedy_sampler
    } else {
        sampler
    };

    // Fast unguided greedy path: zero GPU->host logits readback.
    if guide.is_none() && active.plain_greedy() {
        return Ok((raw_greedy, false));
    }

    // Guided + greedy fast path: check tool-call escape first, then check if
    // the model's own greedy token fits the schema before reading 1 MB logits.
    if let Some(g) = guide {
        if active.plain_greedy() {
            if opens_call(calls_allowed, answer_begun, raw_greedy, tool_call_open) {
                return Ok((raw_greedy, true));
            }
            let own = vocab_pieces
                .get(raw_greedy as usize)
                .map_or(&[][..], Vec::as_slice);
            if !is_eos(raw_greedy)
                && !own.is_empty()
                && (answer_begun || !blank(own))
                && g.can_advance_bytes(own)
            {
                let _ = g.advance(own);
                return Ok((raw_greedy, false));
            }
        }
        let mut logits = read_logits()?;
        // For sampled/penalized turns, check whether the model's own unguided
        // draw opens a tool call before applying the JSON schema mask.
        if !active.plain_greedy() && calls_allowed && !answer_begun {
            let unguided_scores = history.penalize(active, &logits);
            let own_draw = active.pick_scores(&unguided_scores, pos);
            if opens_call(calls_allowed, answer_begun, own_draw, tool_call_open) {
                return Ok((own_draw, true));
            }
        }
        if !answer_begun {
            for &t in white_toks {
                if let Some(l) = usize::try_from(t).ok().and_then(|idx| logits.get_mut(idx)) {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
        let scores = if active.plain_greedy() {
            PenalizedLogits::raw(&logits)
        } else {
            history.penalize(active, &logits)
        };
        let chosen = sample_guided_scores(g, &scores, vocab_pieces, is_eos, active, pos)
            .ok_or_else(|| "schema guide allowed no token".to_owned())?;
        return Ok((chosen, false));
    }

    // Unguided sampled / penalized path.
    let logits = read_logits()?;
    let scores = history.penalize(active, &logits);
    Ok((active.pick_scores(&scores, pos), false))
}

/// [`Model`] implementation backed by [`BonsaiMetalEngine`] and [`BonsaiTokenizer`]
/// for `slipstone serve` on Apple Silicon Metal 4.
pub struct BonsaiMetalServeModel {
    engine: BonsaiMetalEngine,
    tok: BonsaiTokenizer,
    vocab_pieces: Vec<Vec<u8>>,
    /// Per-token bytes visible to JSON Schema guidance: empty for every special/control
    /// token so non-EOS control IDs (e.g. `</think>`) can never be selected as JSON bytes.
    guided_pieces: Vec<Vec<u8>>,
    white_toks: Vec<u32>,
    turn_open: Vec<u32>,
    opts: BonsaiServeOpts,
    prefix_cache: VecDeque<CachedMetalPrefix>,
    system_prefix_hint: Option<usize>,
    /// Opaque 32-byte isolation scope digest for the upcoming request.
    current_scope: [u8; 32],
    /// Prefix-cache policy for the upcoming request (`X-Slipstone-Cache-Policy`).
    cache_policy: CachePolicy,
    /// Isolation scope digest owning `device_tokens` on GPU.
    device_scope: [u8; 32],
    /// Cumulative in-RAM prefix snapshot hits.
    ram_hits: u64,
    /// Optional fail-closed `.slipsnap` disk hibernation store (`--snapshot-dir`).
    disk_store: Option<crate::snapshot::SnapshotDiskStore>,
    /// Optional fail-closed `0700` hot-swap LoRA adapter store (`--adapter-dir`).
    adapter_store: Option<crate::lora::LoraAdapterStore>,
    /// Tokens currently committed in the live Metal engine (for zero-restore continuation).
    device_tokens: Vec<u32>,
    plain_slot: RefCell<Option<String>>,
    calls_allowed: Cell<bool>,
    sampling: SamplingOptions,
    logprobs_k: Option<usize>,
    logits_buf: Vec<f32>,
    last_tokens: Vec<u32>,
    last_tokens_valid: bool,
}

impl core::fmt::Debug for BonsaiMetalServeModel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BonsaiMetalServeModel")
            .field("engine", &self.engine)
            .field("opts", &self.opts)
            .field("cached_prefixes", &self.prefix_cache.len())
            .finish_non_exhaustive()
    }
}

impl BonsaiMetalServeModel {
    /// Wrap a loaded [`BonsaiMetalEngine`] and [`BonsaiTokenizer`] for HTTP serving,
    /// failing closed if `--snapshot-dir` cannot be opened or fails ownership/mode checks.
    ///
    /// # Errors
    ///
    /// Returns a human-readable reason if `--snapshot-dir` initialization fails.
    pub fn try_new(
        engine: BonsaiMetalEngine,
        tok: BonsaiTokenizer,
        opts: BonsaiServeOpts,
    ) -> Result<Self, String> {
        if !opts.presence_penalty.is_finite() || !(-2.0..=2.0).contains(&opts.presence_penalty) {
            return Err("--presence-penalty: number in -2.0..=2.0".to_owned());
        }
        let disk_store = match opts.snapshot_dir.clone() {
            Some(dir) => {
                let cap = u64::try_from(opts.snapshot_dir_mib)
                    .unwrap_or(u64::MAX)
                    .saturating_mul(1024 * 1024);
                let store = crate::snapshot::SnapshotDiskStore::open(
                    dir,
                    cap,
                    engine.model_fingerprint(),
                    engine.snapshot_layout(),
                )
                .map_err(|e| format!("--snapshot-dir: {e}"))?;
                Some(store)
            }
            None => None,
        };
        let adapter_store = match opts.adapter_dir.clone() {
            Some(dir) => Some(
                crate::lora::LoraAdapterStore::open(dir, opts.max_adapters)
                    .map_err(|e| format!("--adapter-dir: {e}"))?,
            ),
            None => None,
        };
        Self::build(engine, tok, opts, disk_store, adapter_store)
    }

    /// Wrap a loaded [`BonsaiMetalEngine`] and [`BonsaiTokenizer`] for HTTP serving
    /// without disk persistence (for in-process callers; CLI `serve` uses [`Self::try_new`]).
    ///
    /// # Errors
    ///
    /// Returns a human-readable reason if `opts.presence_penalty` is not finite
    /// or outside `-2.0..=2.0`.
    pub fn new(
        engine: BonsaiMetalEngine,
        tok: BonsaiTokenizer,
        opts: BonsaiServeOpts,
    ) -> Result<Self, String> {
        Self::build(engine, tok, opts, None, None)
    }

    fn build(
        engine: BonsaiMetalEngine,
        tok: BonsaiTokenizer,
        opts: BonsaiServeOpts,
        disk_store: Option<crate::snapshot::SnapshotDiskStore>,
        adapter_store: Option<crate::lora::LoraAdapterStore>,
    ) -> Result<Self, String> {
        if !opts.presence_penalty.is_finite() || !(-2.0..=2.0).contains(&opts.presence_penalty) {
            return Err("--presence-penalty: number in -2.0..=2.0".to_owned());
        }
        let vocab_size = tok.vocab_size();
        let vocab_pieces: Vec<Vec<u8>> = (0..vocab_size)
            .map(|id| tok.decode_bytes(&[id as u32]))
            .collect();
        let guided_pieces: Vec<Vec<u8>> = vocab_pieces
            .iter()
            .enumerate()
            .map(|(id, piece)| {
                if tok.is_special_id(id as u32) {
                    Vec::new()
                } else {
                    piece.clone()
                }
            })
            .collect();
        let white_toks = vocab_pieces
            .iter()
            .enumerate()
            .filter(|(_, piece)| is_white(piece))
            .filter_map(|(id, _)| u32::try_from(id).ok())
            .collect();
        let turn_open = tok.encode("<|im_start|>assistant");
        Ok(Self {
            logits_buf: vec![0.0_f32; engine.config().vocab_size],
            engine,
            tok,
            vocab_pieces,
            guided_pieces,
            white_toks,
            turn_open,
            opts,
            prefix_cache: VecDeque::new(),
            system_prefix_hint: None,
            current_scope: [0_u8; 32],
            cache_policy: CachePolicy::Private,
            device_scope: [0_u8; 32],
            ram_hits: 0,
            disk_store,
            adapter_store,
            device_tokens: Vec::new(),
            plain_slot: RefCell::new(None),
            calls_allowed: Cell::new(false),
            sampling: SamplingOptions::default(),
            logprobs_k: None,
            last_tokens: Vec::new(),
            last_tokens_valid: false,
        })
    }

    /// Borrow the underlying Metal engine.
    #[must_use]
    pub const fn engine(&self) -> &BonsaiMetalEngine {
        &self.engine
    }

    fn piece(&self, id: u32) -> &[u8] {
        self.vocab_pieces
            .get(id as usize)
            .map_or(&[], Vec::as_slice)
    }

    fn fresh_seed(&self) -> u64 {
        self.opts.seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(1, |d| d.as_nanos() as u64)
        })
    }

    fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
        a.iter().zip(b).take_while(|(x, y)| x == y).count()
    }

    fn stable_len(&self, prompt: &[u32]) -> usize {
        let n = self.turn_open.len();
        if n == 0 || prompt.len() < n {
            return prompt.len();
        }
        let last = prompt.len() - n;
        (last.saturating_sub(16)..=last)
            .rev()
            .find(|&i| prompt.get(i..i + n) == Some(self.turn_open.as_slice()))
            .map_or(prompt.len(), |i| i + n)
    }

    fn capture_logprob(
        &mut self,
        chosen: u32,
        top_k: usize,
    ) -> Result<crate::sampling::TokenLogprob, String> {
        self.engine
            .read_logits(&mut self.logits_buf)
            .map_err(|e| format!("read_logits: {e}"))?;
        let pieces = &self.vocab_pieces;
        Ok(crate::sampling::compute_token_logprob(
            &self.logits_buf,
            chosen,
            top_k,
            |id| pieces.get(id as usize).cloned().unwrap_or_default(),
        ))
    }

    fn select_token(
        &mut self,
        raw_greedy: u32,
        sampler: &Sampler,
        history: &History,
        guide: Option<&mut AnswerGuide>,
        calls_allowed: bool,
        answer_begun: bool,
        force_greedy: bool,
    ) -> Result<(u32, bool), String> {
        let pos = u64::try_from(self.engine.pos()).map_err(|_| "position past u64".to_owned())?;
        let sp = self.tok.special;
        let is_eos = |id: u32| id == sp.im_end || id == sp.endoftext;
        let engine = &self.engine;
        let logits_buf = &mut self.logits_buf;
        select_next_token(
            raw_greedy,
            || {
                engine
                    .read_logits(logits_buf)
                    .map_err(|e| format!("read_logits: {e}"))?;
                Ok(logits_buf.clone())
            },
            &self.guided_pieces,
            &self.white_toks,
            is_eos,
            sp.tool_call_open,
            calls_allowed,
            answer_begun,
            pos,
            sampler,
            history,
            guide,
            force_greedy,
        )
    }

    fn save_prefix_snapshot(
        &mut self,
        scope_digest: [u8; 32],
        prefix: &[u32],
        protect_len: Option<usize>,
        allow_disk: bool,
    ) {
        let write_disk = allow_disk && self.disk_store.is_some();
        if (self.opts.prefix_slots == 0 && !write_disk) || prefix.len() < 16 {
            return;
        }
        if self
            .prefix_cache
            .iter()
            .any(|c| c.scope_digest == scope_digest && c.tokens == prefix)
        {
            return;
        }

        let use_compressed_ram = self.opts.prefix_codec != crate::snapshot::SnapshotCodec::None;
        let max_bytes = self.opts.prefix_ram_mib.saturating_mul(1024 * 1024);
        let is_protected = |c: &CachedMetalPrefix| {
            c.scope_digest == scope_digest
                && protect_len
                    .is_some_and(|plen| c.tokens.len() == plen && prefix.starts_with(&c.tokens))
        };

        if use_compressed_ram || write_disk {
            if let Ok(raw) = self.engine.snapshot_raw(prefix, scope_digest)
                && let Ok(comp) =
                    crate::snapshot::encode_slipsnap(&raw, self.opts.prefix_codec.wire_profile())
            {
                if write_disk
                    && let Some(store) = &mut self.disk_store
                    && store.save(&comp).is_err()
                {
                    store.record_write_error();
                }
                if use_compressed_ram && self.opts.prefix_slots > 0 && max_bytes > 0 {
                    let need_bytes = comp.bytes.len();
                    if need_bytes > max_bytes {
                        return;
                    }
                    let protected_count =
                        self.prefix_cache.iter().filter(|c| is_protected(c)).count();
                    let protected_bytes: usize = self
                        .prefix_cache
                        .iter()
                        .filter(|c| is_protected(c))
                        .map(|c| c.payload.bytes())
                        .sum();
                    if protected_count >= self.opts.prefix_slots
                        || protected_bytes.saturating_add(need_bytes) > max_bytes
                    {
                        return;
                    }
                    while self.prefix_cache.len() >= self.opts.prefix_slots
                        || self
                            .prefix_cache
                            .iter()
                            .map(|c| c.payload.bytes())
                            .sum::<usize>()
                            .saturating_add(need_bytes)
                            > max_bytes
                    {
                        let Some(victim) = self.prefix_cache.iter().position(|c| !is_protected(c))
                        else {
                            return;
                        };
                        let _ = self.prefix_cache.remove(victim);
                    }
                    self.prefix_cache.push_back(CachedMetalPrefix {
                        scope_digest,
                        tokens: prefix.to_vec(),
                        payload: CachedMetalPayload::Compressed(Box::new(comp)),
                    });
                }
            }
            if use_compressed_ram {
                return;
            }
        }

        if self.opts.prefix_slots == 0 || max_bytes == 0 {
            return;
        }
        let need_bytes = self.engine.snapshot_bytes_for(self.engine.pos());
        if need_bytes > max_bytes {
            return;
        }
        let protected_count = self.prefix_cache.iter().filter(|c| is_protected(c)).count();
        let protected_bytes: usize = self
            .prefix_cache
            .iter()
            .filter(|c| is_protected(c))
            .map(|c| c.payload.bytes())
            .sum();
        // Never evict a system-prefix snapshot saved earlier in the same request
        // just to cache the full single-turn prompt; `device_tokens` already keeps
        // the live conversation warm on GPU.
        if protected_count >= self.opts.prefix_slots
            || protected_bytes.saturating_add(need_bytes) > max_bytes
        {
            return;
        }
        // Evict oldest unprotected entries BEFORE allocating/downloading the new snapshot.
        while self.prefix_cache.len() >= self.opts.prefix_slots
            || self
                .prefix_cache
                .iter()
                .map(|c| c.payload.bytes())
                .sum::<usize>()
                .saturating_add(need_bytes)
                > max_bytes
        {
            let Some(victim) = self.prefix_cache.iter().position(|c| !is_protected(c)) else {
                return;
            };
            let _ = self.prefix_cache.remove(victim);
        }
        if let Ok(snap) = self.engine.snapshot_prefix() {
            self.prefix_cache.push_back(CachedMetalPrefix {
                scope_digest,
                tokens: prefix.to_vec(),
                payload: CachedMetalPayload::Raw(snap),
            });
        }
    }
}

impl Model for BonsaiMetalServeModel {
    fn dialect(&self) -> PromptDialect {
        PromptDialect::Qwen35
    }

    fn render_turn(&self, turn: &Turn) -> Result<String, HttpError> {
        let (prompt, slot) = render_turn(&self.opts, turn);
        *self.plain_slot.borrow_mut() = slot;
        self.calls_allowed.set(!turn.tools.is_empty());
        Ok(prompt)
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.tok.encode(text))
    }

    fn tokenize_turn(&self, turn: &Turn, _rendered: &str) -> Result<Vec<u32>, String> {
        let (segs, _) = render_turn_segments(&self.opts, turn);
        Ok(self.tok.encode_segments(&segs))
    }

    fn system_prefix_len(&self, turn: &Turn, prompt_tokens: &[u32]) -> Option<usize> {
        let (system, _, _) = render_system_segments(&self.opts, turn);
        crate::inkling2::serve::verified_prefix_len(
            &self.tok.encode_segments(&system),
            prompt_tokens,
        )
    }

    fn session_prefix_len(&self, turn: &Turn, prompt_tokens: &[u32]) -> Option<usize> {
        let (system, _, _) = render_system_segments(&self.opts, turn);
        if system.is_empty() {
            return Some(0);
        }
        crate::inkling2::serve::exact_prefix_len(&self.tok.encode_segments(&system), prompt_tokens)
            .filter(|&n| n < prompt_tokens.len())
    }

    fn set_system_prefix_hint(&mut self, len: Option<usize>) {
        self.system_prefix_hint = len;
    }

    fn supports_scope_isolation(&self) -> bool {
        true
    }

    fn set_scope_digest(&mut self, scope_digest: [u8; 32]) {
        self.current_scope = scope_digest;
    }

    fn supports_cache_policy(&self) -> bool {
        true
    }

    fn set_cache_policy(&mut self, policy: CachePolicy) {
        self.cache_policy = policy;
    }

    fn supports_adapters(&self) -> bool {
        self.adapter_store.is_some()
    }

    fn base_digest(&self) -> Option<[u8; 32]> {
        Some(self.engine.model_fingerprint())
    }

    fn resolve_adapter(&mut self, selector: Option<&str>) -> Result<Option<[u8; 32]>, HttpError> {
        let Some(sel) = selector else {
            self.engine.clear_active_lora();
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
        self.engine
            .set_active_lora(adapter)
            .map_err(|e| HttpError {
                status: 400,
                code: "bad_adapter",
                message: format!("adapter incompatible with base model: {e}"),
            })?;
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
        self.opts.deterministic = enabled;
        self.engine.set_deterministic(enabled);
    }

    fn supports_logprobs(&self) -> bool {
        true
    }

    fn set_logprobs_request(&mut self, top_k: Option<usize>) {
        self.logprobs_k = top_k;
    }

    fn set_sampling(&mut self, opts: &SamplingOptions) {
        self.sampling = *opts;
    }

    fn supports_token_sessions(&self) -> bool {
        true
    }

    fn last_generated_tokens(&self) -> Option<&[u32]> {
        self.last_tokens_valid
            .then_some(self.last_tokens.as_slice())
    }

    fn speculative_stats(&self) -> Option<SpeculativeStats> {
        let s = self.engine.mtp_stats();
        (s.rounds > 0).then_some(SpeculativeStats {
            drafted: u64::try_from(s.drafted).unwrap_or(u64::MAX),
            accepted: u64::try_from(s.accepted).unwrap_or(u64::MAX),
            rounds: u64::try_from(s.rounds).unwrap_or(u64::MAX),
        })
    }

    fn snapshot_stats(&self) -> Option<crate::snapshot::SnapshotCacheStats> {
        let ram_bytes: usize = self.prefix_cache.iter().map(|c| c.payload.bytes()).sum();
        let ram_uncompressed: usize = self
            .prefix_cache
            .iter()
            .map(|c| c.payload.uncompressed_bytes())
            .sum();
        Some(crate::snapshot::SnapshotCacheStats {
            codec: self.opts.prefix_codec,
            ram_entries: self.prefix_cache.len(),
            ram_bytes: u64::try_from(ram_bytes).unwrap_or(u64::MAX),
            ram_uncompressed_bytes: u64::try_from(ram_uncompressed).unwrap_or(u64::MAX),
            ram_hits: self.ram_hits,
            disk_entries: self
                .disk_store
                .as_ref()
                .map_or(0, crate::snapshot::SnapshotDiskStore::entries),
            disk_bytes: self
                .disk_store
                .as_ref()
                .map_or(0, crate::snapshot::SnapshotDiskStore::total_bytes),
            disk_hits: self
                .disk_store
                .as_ref()
                .map_or(0, crate::snapshot::SnapshotDiskStore::hits),
            disk_write_errors: self
                .disk_store
                .as_ref()
                .map_or(0, crate::snapshot::SnapshotDiskStore::write_errors),
        })
    }

    fn tokenize_delta(
        &self,
        _need_end_sampling: bool,
        turn: &Turn,
    ) -> Result<(String, Vec<u32>), HttpError> {
        let (text, tokens, _) = self.tokenize_delta_for_session(true, false, turn)?;
        Ok((text, tokens))
    }

    fn tokenize_delta_for_session(
        &self,
        _need_end_sampling: bool,
        after_system_only: bool,
        turn: &Turn,
    ) -> Result<(String, Vec<u32>, Option<usize>), HttpError> {
        let close_prev = !after_system_only;
        let (segs, slot) = render_delta_segments_with(&self.opts, turn, close_prev)?;
        *self.plain_slot.borrow_mut() = slot;
        self.calls_allowed.set(!turn.tools.is_empty());
        let text = join_segments(&segs);
        let tokens = self.tok.encode_segments(&segs);
        let turn_start_offset = if close_prev {
            let close_ids = self.tok.encode("<|im_end|>\n");
            crate::inkling2::serve::exact_prefix_len(&close_ids, &tokens)
        } else {
            Some(0)
        };
        Ok((text, tokens, turn_start_offset))
    }

    fn generate(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: Option<&mut AnswerGuide>,
        emit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Generated, String> {
        self.generate_with_tokens(prompt, max, guide, None, &mut |bytes, _| emit(bytes))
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
            StreamSinkEvent::Token(bytes, is_special)
            | StreamSinkEvent::TokenLogprob(bytes, is_special, _) => emit(bytes, is_special),
            StreamSinkEvent::WrapBytes(bytes) => emit(bytes, Some(false)),
        })
    }

    fn generate_cancellable(
        &mut self,
        prompt: &[u32],
        max: usize,
        guide: Option<&mut AnswerGuide>,
        _think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        sink: &mut dyn FnMut(StreamSinkEvent<'_>) -> bool,
    ) -> Result<Generated, String> {
        self.last_tokens.clear();
        self.last_tokens_valid = false;
        let system_prefix = self.system_prefix_hint.take();
        if prompt.is_empty() {
            return Err("empty prompt".to_owned());
        }
        let max_seq = self.engine.max_seq();
        if prompt.len() >= max_seq {
            return Err(format!(
                "prompt ({} tokens) reaches context limit ({max_seq})",
                prompt.len()
            ));
        }
        let t0 = Instant::now();

        // 1. Enforce `X-Slipstone-Cache-Policy` (`SafeKV` / `PromptPeek` defense):
        //    - `Bypass`: never read or write RAM/disk/live prefix state.
        //    - `PublicSystemOnly`: domain-separated `PUBLIC_SYSTEM_SCOPE` capped
        //      strictly at the verified `system_prefix` boundary (no user turns).
        //    - `Private`: strict per-`X-Slipstone-Scope` live/RAM/disk reuse.
        let det = self.opts.deterministic;
        self.engine.set_deterministic(det);
        let policy = self.cache_policy;
        let track_live = policy == CachePolicy::Private;
        let base_req_scope = match policy {
            CachePolicy::PublicSystemOnly => crate::lora::effective_adapter_scope(
                public_system_scope_digest(),
                self.engine.active_lora_digest(),
            ),
            CachePolicy::Private | CachePolicy::Bypass => self.current_scope,
        };
        let req_scope = effective_execution_scope(base_req_scope, det);
        let max_cache_len = match policy {
            CachePolicy::Private => prompt.len().saturating_sub(1),
            CachePolicy::PublicSystemOnly => system_prefix
                .unwrap_or(0)
                .min(prompt.len().saturating_sub(1)),
            CachePolicy::Bypass => 0,
        };
        let stable = self.stable_len(prompt);
        let live_reusable = track_live
            && !self.engine.dirty
            && self.device_scope == req_scope
            && !self.device_tokens.is_empty()
            && self.device_tokens.len() == self.engine.pos()
            && self.device_tokens.len() <= max_cache_len
            && self.device_tokens.len() < prompt.len()
            && prompt.starts_with(&self.device_tokens);
        let live_len = if live_reusable {
            self.device_tokens.len()
        } else {
            0
        };

        let mut best_idx = None;
        let mut best_len = 0_usize;
        if max_cache_len > 0 {
            for (idx, entry) in self.prefix_cache.iter().enumerate() {
                if entry.scope_digest != req_scope {
                    continue;
                }
                let cp = Self::common_prefix_len(&entry.tokens, prompt);
                if cp == entry.tokens.len()
                    && cp == entry.payload.pos()
                    && cp <= max_cache_len
                    && cp < prompt.len()
                    && cp > best_len
                {
                    best_len = cp;
                    best_idx = Some(idx);
                }
            }
        }

        let best_in_mem = live_len.max(best_len);
        let expected_profile = self.opts.prefix_codec.wire_profile();
        let mut disk_cands = Vec::new();
        if self.disk_store.is_some() && max_cache_len > 0 {
            if let Some(sp) = system_prefix {
                disk_cands.push(sp);
            }
            if policy == CachePolicy::Private {
                let tn = self.turn_open.len();
                if tn > 0 && prompt.len() >= tn {
                    for (i, win) in prompt.windows(tn).enumerate() {
                        if win == self.turn_open.as_slice() {
                            disk_cands.push(i + tn);
                        }
                    }
                }
            }
            disk_cands.sort_unstable();
            disk_cands.dedup();
            disk_cands.reverse();
        }
        let mut disk_hit: Option<(usize, crate::snapshot::RawBonsaiSnapshot)> = None;
        if let Some(store) = &mut self.disk_store {
            for cand in disk_cands {
                if cand > best_in_mem
                    && cand <= max_cache_len
                    && cand < prompt.len()
                    && cand >= 16
                    && let Some(prefix_slice) = prompt.get(..cand)
                    && let Some((_hdr, raw, _bytes)) =
                        store.load_for_prefix(&req_scope, expected_profile, prefix_slice)
                {
                    disk_hit = Some((cand, raw));
                    break;
                }
            }
        }

        let cached_tokens = if let Some((reused, raw)) = disk_hit {
            self.engine
                .restore_raw(&raw)
                .map_err(|e| format!("restore_raw(disk): {e}"))?;
            self.device_tokens.clear();
            if track_live {
                self.device_tokens.extend_from_slice(&raw.tokens);
                self.device_scope = req_scope;
            } else {
                self.device_scope = [0_u8; 32];
            }
            reused
        } else if live_reusable && live_len >= best_len {
            live_len
        } else if let Some(idx) = best_idx {
            let entry = self
                .prefix_cache
                .remove(idx)
                .ok_or_else(|| "prefix cache index".to_owned())?;
            let restore_res = match &entry.payload {
                CachedMetalPayload::Raw(snap) => self.engine.restore_prefix(snap),
                CachedMetalPayload::Compressed(comp) => crate::snapshot::decode_slipsnap(
                    &comp.bytes,
                    &self.engine.model_fingerprint(),
                    self.engine.snapshot_layout(),
                    &req_scope,
                )
                .map_err(|e| Refusal::Shape {
                    kernel: "bonsai_metal_restore_compressed",
                    detail: e.to_string(),
                })
                .and_then(|(_hdr, raw)| self.engine.restore_raw(&raw)),
            };
            restore_res.map_err(|e| format!("restore_prefix: {e}"))?;
            let reused = entry.payload.pos();
            self.device_tokens.clear();
            if track_live {
                self.device_tokens.extend_from_slice(&entry.tokens);
                self.device_scope = req_scope;
            } else {
                self.device_scope = [0_u8; 32];
            }
            self.prefix_cache.push_back(entry);
            self.ram_hits = self.ram_hits.saturating_add(1);
            reused
        } else {
            self.engine.reset().map_err(|e| format!("reset: {e}"))?;
            self.device_tokens.clear();
            self.device_scope = if track_live { req_scope } else { [0_u8; 32] };
            0
        };

        // 2. Prefill the remaining prompt in batched B=32 chunks, saving the
        //    system-prefix boundary and (in `Private` mode only) the stable
        //    conversation boundary (polling disconnect between chunks).
        let mut marks = match policy {
            CachePolicy::Private => [system_prefix.unwrap_or(0), stable],
            CachePolicy::PublicSystemOnly => [system_prefix.unwrap_or(0), 0],
            CachePolicy::Bypass => [0, 0],
        };
        marks.sort_unstable();
        let mut from = cached_tokens;
        let mut cancelled = false;
        let mut check_cancel = || -> bool {
            if !cancelled && !sink(StreamSinkEvent::Poll) {
                cancelled = true;
            }
            cancelled
        };
        for mark in marks {
            if mark <= from || mark >= prompt.len() {
                continue;
            }
            let head = prompt
                .get(from..mark)
                .ok_or_else(|| "prefix slice out of bounds".to_owned())?;
            let ok = self
                .engine
                .prefill_no_logits_cancellable(head, &mut check_cancel)
                .map_err(|e| format!("prefill: {e}"))?;
            if !ok {
                self.device_tokens.clear();
                return Ok(Generated {
                    tokens: 0,
                    cached_tokens,
                    first_token_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    decode_ms: 0.0,
                    ended: false,
                });
            }
            if track_live {
                self.device_tokens.extend_from_slice(head);
            }
            let protect = system_prefix.filter(|&sp_len| mark != sp_len);
            self.save_prefix_snapshot(
                req_scope,
                prompt.get(..mark).unwrap_or(prompt),
                protect,
                true,
            );
            from = mark;
        }
        let sp = self.tok.special;
        let mut in_think = prompt.last().copied() == Some(sp.think_open)
            || prompt
                .windows(2)
                .last()
                .is_some_and(|w| w.first().copied() == Some(sp.think_open));
        let req = self.sampling;
        let seed = req
            .seed
            .or(self.opts.seed)
            .unwrap_or_else(|| if det { 0 } else { self.fresh_seed() });
        let (sampler, greedy_answer) = self.opts.resolve_sampler(req, seed);
        let logprobs_k = self.logprobs_k;
        let host_only = det
            || logprobs_k.is_some()
            || (!sampler.plain_greedy() && sampler.device_params().is_none());
        let dev_sampler = sampler.device_params().map(|p| (p, seed));
        // Match CUDA: wrap only when both a plain-reply slot and a schema guide exist.
        let mut wrap = match (self.plain_slot.borrow_mut().take(), guide.is_some()) {
            (Some(slot), true) => Some(SlotWrap::new(slot)),
            _ => None,
        };
        let used_wrap = wrap.is_some();
        self.last_tokens_valid = !used_wrap;
        let mut wrapped = Vec::new();
        let mut guide = if wrap.is_some() { None } else { guide };
        let first_guide_active = guide.is_some() && !in_think;
        let first_force_greedy = greedy_answer && !in_think;
        let first_dev_sampler = if !host_only && !first_guide_active && !first_force_greedy {
            dev_sampler
        } else {
            None
        };
        self.engine
            .set_sampler(first_dev_sampler)
            .map_err(|e| format!("set_sampler: {e}"))?;
        self.engine.set_sampled_draft(self.opts.sampled_draft);
        self.engine
            .set_tree_draft(self.opts.tree_draft && self.engine.has_mtp());

        let suffix = prompt
            .get(from..)
            .ok_or_else(|| "suffix slice out of bounds".to_owned())?;
        let Some(raw_first) = self
            .engine
            .prefill_cancellable(suffix, &mut check_cancel)
            .map_err(|e| format!("prefill: {e}"))?
        else {
            self.device_tokens.clear();
            return Ok(Generated {
                tokens: 0,
                cached_tokens,
                first_token_ms: t0.elapsed().as_secs_f64() * 1000.0,
                decode_ms: 0.0,
                ended: false,
            });
        };
        if track_live {
            self.device_tokens.extend_from_slice(suffix);
            if stable == prompt.len() {
                self.save_prefix_snapshot(req_scope, prompt, system_prefix, true);
            }
        }
        let first_token_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_dec = Instant::now();

        let mut history = History::new(prompt, &[]);
        let mut think_toks = 0_usize;
        let cap_close_ids = self.tok.encode("\n</think>");
        let mut answer_begun = false;

        let mut emitted = 0_usize;
        let mut ended = false;
        let mut sink_alive = true;
        let is_eos = |id: u32| id == sp.im_end || id == sp.endoftext;
        let calls_allowed = self.calls_allowed.get();

        // Pick first token: device already drew when !host_only && !first_guide_active.
        let (mut cur_tok, opened_call) = if host_only || first_guide_active {
            self.select_token(
                raw_first,
                &sampler,
                &history,
                if in_think { None } else { guide.as_deref_mut() },
                calls_allowed,
                answer_begun,
                first_force_greedy,
            )?
        } else {
            (raw_first, false)
        };
        if opened_call {
            guide = None;
        }
        let mut cur_lp = match logprobs_k {
            Some(k) if !is_eos(cur_tok) => Some(self.capture_logprob(cur_tok, k)?),
            _ => None,
        };

        while emitted < max {
            if is_eos(cur_tok) {
                ended = true;
                break;
            }
            let answering = wrap.as_ref().is_some_and(SlotWrap::started);
            let closed_think = !answering && cur_tok == sp.think_close;
            if !answering {
                if cur_tok == sp.think_open {
                    in_think = true;
                } else if closed_think {
                    in_think = false;
                } else if in_think {
                    think_toks += 1;
                }
            }

            let piece = self.piece(cur_tok).to_vec();
            if guide.is_some() && !in_think && !closed_think {
                answer_begun |= !blank(&piece);
            }
            emitted += 1;
            self.last_tokens.push(cur_tok);
            history.push(cur_tok);

            let alive = match wrap.as_mut() {
                Some(w) if !in_think && !closed_think => {
                    wrapped.clear();
                    w.push(&piece, &mut wrapped);
                    if emitted >= max {
                        w.finish(&mut wrapped);
                        wrap = None;
                    }
                    match cur_lp.as_ref() {
                        Some(lp) => sink(StreamSinkEvent::TokenLogprob(&wrapped, Some(false), lp)),
                        None => sink(StreamSinkEvent::Token(&wrapped, Some(false))),
                    }
                }
                _ => {
                    let sp_flag = Some(self.tok.is_special_id(cur_tok));
                    match cur_lp.as_ref() {
                        Some(lp) => sink(StreamSinkEvent::TokenLogprob(&piece, sp_flag, lp)),
                        None => sink(StreamSinkEvent::Token(&piece, sp_flag)),
                    }
                }
            };
            if !alive {
                sink_alive = false;
                break;
            }

            if in_think
                && let Some(cap) = self.opts.thinking_cap
                && think_toks >= cap
                && emitted.saturating_add(cap_close_ids.len()) <= max
                && self.engine.pos().saturating_add(cap_close_ids.len()) < max_seq
            {
                in_think = false;
                let mut last_injected = cur_tok;
                for &cid in &cap_close_ids {
                    let cp = self.piece(cid).to_vec();
                    emitted += 1;
                    self.last_tokens.push(cid);
                    history.push(cid);
                    if !sink(StreamSinkEvent::Token(
                        &cp,
                        Some(self.tok.is_special_id(cid)),
                    )) {
                        if used_wrap {
                            self.last_tokens.clear();
                            self.last_tokens_valid = false;
                        }
                        return Ok(Generated {
                            tokens: emitted,
                            cached_tokens,
                            first_token_ms,
                            decode_ms: t_dec.elapsed().as_secs_f64() * 1000.0,
                            ended: false,
                        });
                    }
                    let _ = self
                        .engine
                        .step_plain(last_injected)
                        .map_err(|e| format!("cap step: {e}"))?;
                    if track_live {
                        self.device_tokens.push(last_injected);
                    }
                    last_injected = cid;
                }
                cur_tok = last_injected;
            }

            if emitted >= max || self.engine.pos() + 1 >= max_seq {
                break;
            }
            let force_greedy = greedy_answer && !in_think;
            let guide_active_now = guide.is_some() && !in_think;
            let step_dev_sampler = if !host_only && !guide_active_now && !force_greedy {
                dev_sampler
            } else {
                None
            };
            self.engine
                .set_sampler(step_dev_sampler)
                .map_err(|e| format!("set_sampler: {e}"))?;
            let max_k = if self.engine.has_mtp()
                && !det
                && !self.engine.has_active_lora()
                && self.opts.draft_len > 0
                && !host_only
                && !guide_active_now
            {
                let mut cap_k = self
                    .opts
                    .draft_len
                    .min(MAX_METAL_DRAFT_LEN)
                    .min(max.saturating_sub(emitted).saturating_sub(1))
                    .min(max_seq.saturating_sub(self.engine.pos() + 2));
                if in_think && let Some(cap) = self.opts.thinking_cap {
                    cap_k = cap_k.min(cap.saturating_sub(think_toks).saturating_sub(1));
                }
                cap_k
            } else {
                0
            };
            if max_k > 0 {
                // Halt speculative verification immediately at any thinking boundary so
                // neither `DraftHead` nor sampled RNG draws ever speculate past a flip.
                let answering_now = wrap.as_ref().is_some_and(SlotWrap::started);
                let stop_tok = if answering_now {
                    None
                } else {
                    Some(if in_think {
                        sp.think_close
                    } else {
                        sp.think_open
                    })
                };
                let chunk = if self.opts.draft_adapt {
                    self.engine
                        .step_mtp_auto(cur_tok, max_k, stop_tok)
                        .map_err(|e| format!("step_mtp_auto: {e}"))?
                } else {
                    self.engine
                        .step_mtp_until(cur_tok, max_k, stop_tok)
                        .map_err(|e| format!("step_mtp_until: {e}"))?
                };
                let n_accept = chunk.len().saturating_sub(1);
                let mut early_stop = false;
                let mut mode_switch = false;
                for (i, &tok_i) in chunk.iter().take(n_accept).enumerate() {
                    if is_eos(tok_i) {
                        self.engine
                            .rewind_round(i)
                            .map_err(|e| format!("rewind_round: {e}"))?;
                        if track_live {
                            self.device_tokens.push(cur_tok);
                            if let Some(kept) = chunk.get(..i) {
                                self.device_tokens.extend_from_slice(kept);
                            }
                        }
                        ended = true;
                        early_stop = true;
                        break;
                    }
                    let answering_i = wrap.as_ref().is_some_and(SlotWrap::started);
                    let flips_think = !answering_i
                        && ((tok_i == sp.think_open && !in_think)
                            || (tok_i == sp.think_close && in_think));
                    if flips_think {
                        self.engine
                            .rewind_round(i)
                            .map_err(|e| format!("rewind_round: {e}"))?;
                        if track_live {
                            self.device_tokens.push(cur_tok);
                            if let Some(kept) = chunk.get(..i) {
                                self.device_tokens.extend_from_slice(kept);
                            }
                        }
                        cur_tok = tok_i;
                        mode_switch = true;
                        break;
                    }
                    let closed_i = !answering_i && tok_i == sp.think_close;
                    if !answering_i && in_think && tok_i != sp.think_open {
                        think_toks += 1;
                    }
                    let piece_i = self.piece(tok_i).to_vec();
                    emitted += 1;
                    self.last_tokens.push(tok_i);
                    history.push(tok_i);
                    let alive_i = match wrap.as_mut() {
                        Some(w) if !in_think && !closed_i => {
                            wrapped.clear();
                            w.push(&piece_i, &mut wrapped);
                            if emitted >= max {
                                w.finish(&mut wrapped);
                                wrap = None;
                            }
                            sink(StreamSinkEvent::Token(&wrapped, Some(false)))
                        }
                        _ => sink(StreamSinkEvent::Token(
                            &piece_i,
                            Some(self.tok.is_special_id(tok_i)),
                        )),
                    };
                    if !alive_i {
                        self.engine
                            .rewind_round(i)
                            .map_err(|e| format!("rewind_round: {e}"))?;
                        if track_live {
                            self.device_tokens.push(cur_tok);
                            if let Some(kept) = chunk.get(..i) {
                                self.device_tokens.extend_from_slice(kept);
                            }
                        }
                        sink_alive = false;
                        early_stop = true;
                        break;
                    }
                }
                if early_stop {
                    break;
                }
                if mode_switch {
                    continue;
                }
                if track_live {
                    self.device_tokens.push(cur_tok);
                    if let Some(accepted) = chunk.get(..n_accept) {
                        self.device_tokens.extend_from_slice(accepted);
                    }
                }
                cur_tok = *chunk.last().ok_or_else(|| "empty MTP chunk".to_owned())?;
                continue;
            }

            let raw_next = self
                .engine
                .step_plain(cur_tok)
                .map_err(|e| format!("step_plain: {e}"))?;
            if track_live {
                self.device_tokens.push(cur_tok);
            }
            let (next_tok, opened_call) = if host_only || guide_active_now {
                self.select_token(
                    raw_next,
                    &sampler,
                    &history,
                    if in_think { None } else { guide.as_deref_mut() },
                    calls_allowed,
                    answer_begun,
                    force_greedy,
                )?
            } else {
                (raw_next, false)
            };
            if opened_call {
                guide = None;
            }
            cur_lp = match logprobs_k {
                Some(k) if !is_eos(next_tok) => Some(self.capture_logprob(next_tok, k)?),
                _ => None,
            };
            cur_tok = next_tok;
        }

        if sink_alive
            && let Some(mut w) = wrap
            && !in_think
        {
            wrapped.clear();
            w.finish(&mut wrapped);
            if !wrapped.is_empty() {
                let _ = sink(StreamSinkEvent::WrapBytes(&wrapped));
            }
        }
        if used_wrap {
            self.last_tokens.clear();
            self.last_tokens_valid = false;
        }
        if track_live
            && sink_alive
            && !used_wrap
            && self.device_tokens.len() > prompt.len()
            && self.device_tokens.len() == self.engine.pos()
        {
            let full_tokens = self.device_tokens.clone();
            // RAM-only (`allow_disk = false`): disk lookup queries turn boundaries,
            // so full-turn replies must not evict loadable `.slipsnap` files on disk.
            self.save_prefix_snapshot(req_scope, &full_tokens, system_prefix, false);
        }
        Ok(Generated {
            tokens: emitted,
            cached_tokens,
            first_token_ms,
            decode_ms: t_dec.elapsed().as_secs_f64() * 1000.0,
            ended,
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, reason = "unit and real-GGUF tests")]

    use std::path::PathBuf;
    use std::sync::Arc;

    use super::*;
    use crate::inkling2::schema::{AnswerGuide, CompiledSchema};

    #[test]
    fn guided_selection_advances_schema_once_and_allows_tool_call_escape() {
        // Vocab: 0="{\"a\":\"", 1="a", 2="\"}", 3="<tool_call>", 4="<|im_end|>", 5=" "
        let vocab: Vec<Vec<u8>> = vec![
            b"{\"a\":\"".to_vec(),
            b"a".to_vec(),
            b"\"}".to_vec(),
            b"<tool_call>".to_vec(),
            b"<|im_end|>".to_vec(),
            b" ".to_vec(),
        ];
        let white_toks = vec![5_u32];
        let is_eos = |id: u32| id == 4;
        let schema_json = slipstone_text::go_json::parse(
            r#"{"type":"object","properties":{"a":{"type":"string","const":"aa"}},"required":["a"],"additionalProperties":false}"#,
        )
        .unwrap();
        let schema = Arc::new(CompiledSchema::compile(&schema_json).unwrap());
        let mut guide = AnswerGuide::new(&schema, &[], false, "").unwrap();
        let greedy = SamplingOptions::default().resolve(None, 0);
        let history = History::new(&[], &[]);

        // Emit `{"a":"`, then `a`, then `a`, then `"}`, then EOS.
        // Before the double-advance fix, emitting `a` once consumed both `a`s!
        let mut out = Vec::new();
        let mut answer_begun = false;
        let steps = [
            (0_u32, vec![10.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            (1_u32, vec![0.0, 10.0, 0.0, 0.0, 0.0, 0.0]),
            (1_u32, vec![0.0, 10.0, 0.0, 0.0, 0.0, 0.0]),
            (2_u32, vec![0.0, 0.0, 10.0, 0.0, 0.0, 0.0]),
            (4_u32, vec![0.0, 0.0, 0.0, 0.0, 10.0, 0.0]),
        ];
        for (pos, (raw, logits)) in steps.into_iter().enumerate() {
            let (chosen, opened) = select_next_token(
                raw,
                || Ok(logits.clone()),
                &vocab,
                &white_toks,
                is_eos,
                3,
                false,
                answer_begun,
                pos as u64,
                &greedy,
                &history,
                Some(&mut guide),
                true,
            )
            .unwrap();
            assert!(!opened);
            if is_eos(chosen) {
                break;
            }
            let piece = vocab.get(chosen as usize).unwrap();
            answer_begun |= !blank(piece);
            out.extend_from_slice(piece);
        }
        assert_eq!(std::str::from_utf8(&out).unwrap(), r#"{"a":"aa"}"#);

        // Tool-call escape before answer_begun must bypass the JSON schema guide!
        let schema2_json = slipstone_text::go_json::parse(
            r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}"#,
        )
        .unwrap();
        let schema2 = Arc::new(CompiledSchema::compile(&schema2_json).unwrap());
        let mut guide2 = AnswerGuide::new(&schema2, &[], false, "").unwrap();
        let (chosen, opened) = select_next_token(
            3,
            || Ok(vec![0.0, 0.0, 0.0, 10.0, 0.0, 0.0]),
            &vocab,
            &white_toks,
            is_eos,
            3,
            true,
            false,
            0,
            &greedy,
            &history,
            Some(&mut guide2),
            true,
        )
        .unwrap();
        assert_eq!(chosen, 3);
        assert!(opened);
    }

    #[test]
    fn guided_selection_blocks_non_eos_special_control_tokens() {
        // Token 3 is masked (`guided_pieces[3] = []`) just like `</think>` in
        // `BonsaiMetalServeModel::new`, so schema guidance must never pick it
        // as JSON string bytes even when it holds the highest logit.
        let guided_pieces: Vec<Vec<u8>> = vec![
            b"{\"a\":\"".to_vec(),
            b"ok".to_vec(),
            b"\"}".to_vec(),
            Vec::new(), // masked special control token e.g. `</think>`
            Vec::new(), // EOS (`<|im_end|>`)
        ];
        let is_eos = |id: u32| id == 4;
        let schema_json = slipstone_text::go_json::parse(
            r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}"#,
        )
        .unwrap();
        let schema = Arc::new(CompiledSchema::compile(&schema_json).unwrap());
        let mut guide = AnswerGuide::new(&schema, &[], false, "").unwrap();
        let greedy = SamplingOptions::default().resolve(None, 0);
        let history = History::new(&[], &[]);

        // Open `{"a":"` first.
        let (t0, _) = select_next_token(
            0,
            || Ok(vec![10.0, 0.0, 0.0, 0.0, 0.0]),
            &guided_pieces,
            &[],
            is_eos,
            99,
            false,
            false,
            0,
            &greedy,
            &history,
            Some(&mut guide),
            true,
        )
        .unwrap();
        assert_eq!(t0, 0);

        // Inside the JSON string, special token 3 has the largest logit (50.0),
        // yet must be skipped in favor of real text token 1 (`"ok"`).
        let (t1, _) = select_next_token(
            3,
            || Ok(vec![-5.0, 4.0, 1.0, 50.0, -5.0]),
            &guided_pieces,
            &[],
            is_eos,
            99,
            false,
            true,
            1,
            &greedy,
            &history,
            Some(&mut guide),
            true,
        )
        .unwrap();
        assert_eq!(t1, 1);

        // Same check under non-greedy sampling.
        let sampled = SamplingOptions {
            temperature: Some(0.8),
            ..SamplingOptions::default()
        }
        .resolve(None, 7);
        let (t2, _) = select_next_token(
            3,
            || Ok(vec![-50.0, -50.0, 10.0, 100.0, -50.0]),
            &guided_pieces,
            &[],
            is_eos,
            99,
            false,
            true,
            2,
            &sampled,
            &history,
            Some(&mut guide),
            false,
        )
        .unwrap();
        assert_eq!(t2, 2);

        // Once the JSON object is complete, EOS token 4 is permitted even though its guided piece is empty.
        let (t3, _) = select_next_token(
            4,
            || Ok(vec![0.0, 0.0, 0.0, 100.0, 5.0]),
            &guided_pieces,
            &[],
            is_eos,
            99,
            false,
            true,
            3,
            &greedy,
            &history,
            Some(&mut guide),
            true,
        )
        .unwrap();
        assert_eq!(t3, 4);
    }

    #[test]
    fn metal_draft_policy_adapts_and_probes() {
        let mut pol = MetalDraftPolicy::default();
        assert_eq!(pol.pick(0), 0);
        assert!(pol.pick(7) >= 5, "default prior should draft deep chain");
        // Perfect 7/7 acceptance reaches full k = 7.
        for _ in 0..32 {
            pol.observe(7, 7);
        }
        assert_eq!(pol.pick(7), 7);
        // Consistent rejection at the 7th slot trims k down to 6.
        for _ in 0..32 {
            pol.observe(7, 6);
        }
        assert_eq!(pol.pick(7), 6);
        // Sustained zero acceptance drops back to k = 0 (plain B = 1).
        for _ in 0..64 {
            pol.observe(4, 0);
        }
        assert_eq!(pol.pick(7), 0);
        // Periodic probing triggers after PROBE_EVERY plain steps.
        for _ in 0..MetalDraftPolicy::PROBE_EVERY {
            pol.observe(0, 0);
        }
        assert!(pol.pick(7) > 0);

        // Non-MPP fallback policy drops back to plain decode sooner on mediocre acceptance.
        let mut pol_mpp = MetalDraftPolicy::for_backend(true);
        let mut pol_sgh = MetalDraftPolicy::for_backend(false);
        for _ in 0..32 {
            pol_mpp.observe(4, 1);
            pol_sgh.observe(4, 1);
        }
        assert!(pol_sgh.pick(7) <= pol_mpp.pick(7));
        assert_eq!(pol_sgh.pick(7), 0);
    }

    #[test]
    #[ignore = "needs Apple Silicon Metal 4 GPU and SLIPSTONE_TEST_BONSAI_GGUF"]
    fn metal4_bonsai25_mtp_rewind_and_snapshot_roundtrip() {
        let Some(path) = std::env::var_os("SLIPSTONE_TEST_BONSAI_GGUF") else {
            return;
        };
        let path = PathBuf::from(path);
        let dev = Device::open().unwrap();
        let mut engine = BonsaiMetalEngine::load(dev, &path, 2048).unwrap();
        assert!(engine.has_mtp());
        let tok = BonsaiTokenizer::from_gguf(&path).unwrap();
        let prompt = tok.encode(
            "<|im_start|>user\nWrite a concise Rust function is_prime(n: u64) -> bool.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        );

        // 1. Fresh load rejects read_logits before any logits-producing pass.
        let mut logits_a = vec![0.0_f32; engine.config().vocab_size];
        let mut logits_b = vec![0.0_f32; engine.config().vocab_size];
        assert!(engine.read_logits(&mut logits_a).is_err());

        // 2. Prefill prompt, step to a multi-token accepted MTP round, snapshot right before
        //    that round, rewind `keep = 1`, run a sampled MTP round, then restore the snapshot
        //    and verify a fresh `step_plain` replay matches the rewound logits & next token.
        let mut cur_tok = engine.prefill(&prompt).unwrap();
        assert!(engine.read_logits_row(1, &mut logits_a).is_err());

        let mut snap = engine.snapshot_prefix().unwrap();
        let mut pre_round_tok = cur_tok;
        let mut chunk = Vec::new();
        for _ in 0..8 {
            snap = engine.snapshot_prefix().unwrap();
            pre_round_tok = cur_tok;
            chunk = engine.step_mtp_until(cur_tok, 7, None).unwrap();
            if chunk.len() >= 3 {
                break;
            }
            cur_tok = *chunk.last().unwrap();
        }
        assert!(
            chunk.len() >= 3,
            "expected an MTP round with >= 2 accepted drafts within 8 rounds, got len {}",
            chunk.len()
        );
        let keep = 1_usize;
        engine.rewind_round(keep).unwrap();
        assert_eq!(engine.pos(), snap.pos() + 1 + keep);
        engine.read_logits(&mut logits_a).unwrap();
        assert!(engine.read_logits_row(keep + 1, &mut logits_b).is_err());

        // Step ONE identical decode step forward from the rewound state to prove
        // recurrent GDN + KV + MTP state after rewind drives the next step cleanly.
        let s_tok = *chunk.get(keep).unwrap();
        let next_after_rewind = engine.step_plain(s_tok).unwrap();
        let mut next_logits_rewind = vec![0.0_f32; engine.config().vocab_size];
        engine.read_logits(&mut next_logits_rewind).unwrap();

        // Sampled MTP round exercises GPU top-k + 24-bit integer CDF + Leviathan/Chen verify.
        engine.set_sampler(Some((SampleParams::MODEL, 77))).unwrap();
        engine.set_sampled_draft(true);
        let s_chunk = engine.step_mtp(next_after_rewind, 5).unwrap();
        assert_ne!(s_chunk.len(), 0);
        engine.set_sampler(None).unwrap();
        engine.set_sampled_draft(false);

        // Restore prefix snapshot and replay pre_round_tok + chunk[..keep] via step_plain.
        engine.restore_prefix(&snap).unwrap();
        assert_eq!(engine.pos(), snap.pos());
        assert!(engine.read_logits(&mut logits_b).is_err());
        let mut cur = engine.step_plain(pre_round_tok).unwrap();
        for &t in chunk.iter().take(keep) {
            assert_eq!(cur, t);
            cur = engine.step_plain(t).unwrap();
        }
        engine.read_logits(&mut logits_b).unwrap();
        let max_diff = logits_a
            .iter()
            .zip(&logits_b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 0.05,
            "rewind_round logits drifted too far from fresh plain replay: max_diff={max_diff}"
        );
        assert_eq!(cur, s_tok);

        // Run the exact same subsequent step from the restored + replayed state.
        // Note: `rewind_round` replays `pre_round_tok` + `chunk[..keep]` inside the batched
        // FP16-staged MPP verification pass, whereas `step_plain` uses FP32 B=1 GEMV; over
        // 64 layers + 248K LM head that produces small (< 0.25) FP16-vs-FP32 logit noise
        // while keeping cosine > 0.9999 and the exact same argmax token.
        let next_after_restore = engine.step_plain(cur).unwrap();
        let mut next_logits_restore = vec![0.0_f32; engine.config().vocab_size];
        engine.read_logits(&mut next_logits_restore).unwrap();
        assert_eq!(next_after_rewind, next_after_restore);
        let next_diff = next_logits_rewind
            .iter()
            .zip(&next_logits_restore)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&a, &b) in next_logits_rewind.iter().zip(&next_logits_restore) {
            let (a, b) = (f64::from(a), f64::from(b));
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let cosine = dot / (na.sqrt() * nb.sqrt());
        assert!(
            next_diff < 0.25 && cosine > 0.9999,
            "subsequent-step logits after rewind_round drifted from restored replay: next_diff={next_diff} cosine={cosine}"
        );

        // Verify a second `restore_prefix(&snap)` + identical `step_plain` replay is bit-exact.
        engine.restore_prefix(&snap).unwrap();
        let mut cur_exact = engine.step_plain(pre_round_tok).unwrap();
        for &t in chunk.iter().take(keep) {
            assert_eq!(cur_exact, t);
            cur_exact = engine.step_plain(t).unwrap();
        }
        let next_exact = engine.step_plain(cur_exact).unwrap();
        let mut next_logits_exact = vec![0.0_f32; engine.config().vocab_size];
        engine.read_logits(&mut next_logits_exact).unwrap();
        assert_eq!(next_exact, next_after_restore);
        assert_eq!(
            next_logits_exact, next_logits_restore,
            "restore_prefix + step_plain replay must be bit-exact"
        );
    }

    #[test]
    #[ignore = "needs Apple Silicon Metal 4 GPU and SLIPSTONE_TEST_BONSAI_GGUF"]
    fn metal4_bonsai25_real_gguf_loads_and_generates() {
        let Some(path) = std::env::var_os("SLIPSTONE_TEST_BONSAI_GGUF") else {
            return;
        };
        let path = PathBuf::from(path);
        let dev = Device::open().unwrap();
        let t0 = Instant::now();
        let mut engine = BonsaiMetalEngine::load(dev, &path, 2048).unwrap();
        let load_s = t0.elapsed().as_secs_f64();
        let tok = BonsaiTokenizer::from_gguf(&path).unwrap();
        let prompt = tok.encode(
            "<|im_start|>user\nReply with exactly one word: ok<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        );
        let t_pre = Instant::now();
        let mut next = engine.prefill(&prompt).unwrap();
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
        let mut out = vec![next];
        let t_dec = Instant::now();
        for _ in 0..15 {
            if next == tok.special.im_end || next == tok.special.endoftext {
                break;
            }
            next = engine.step_plain(next).unwrap();
            out.push(next);
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let text = tok.decode(&out);
        eprintln!(
            "Bonsai 2.5 Metal 4: loaded {:.2} GiB in {load_s:.2}s | prefill {} tok in {pre_ms:.1} ms | {} tok in {:.2}s ({:.2} tok/s) | ids={out:?} | text={text:?}",
            engine.gpu_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            prompt.len(),
            out.len(),
            dec_s,
            out.len() as f64 / dec_s.max(1e-6),
        );
        assert_ne!(text.trim(), "");
    }

    #[test]
    #[ignore = "needs Apple Silicon Metal 4 GPU and SLIPSTONE_TEST_BONSAI_GGUF"]
    fn metal4_bonsai25_slipsnap_sinkstate_kvtc_roundtrip_and_fidelity() {
        use std::fmt::Write as _;
        let Some(path) = std::env::var_os("SLIPSTONE_TEST_BONSAI_GGUF") else {
            return;
        };
        let path = PathBuf::from(path);
        let dev = Device::open().unwrap();
        let mut engine = BonsaiMetalEngine::load(dev, &path, 8192).unwrap();
        let tok = BonsaiTokenizer::from_gguf(&path).unwrap();

        // Build a ~4K-token haystack with a unique mid-context needle, split at a
        // prefix boundary BEFORE the question so `.slipsnap` restores the whole haystack.
        let needle_code = "THULITE-QUARTZ-7931";
        let mut haystack = String::from(
            "<|im_start|>system\nYou read logs and answer concisely.<|im_end>\n<|im_start|>user\n",
        );
        for i in 0..160 {
            if i == 80 {
                let _ = writeln!(
                    haystack,
                    "Log line {i:03}: audit override code is {needle_code} for vault 4."
                );
            } else {
                let _ = writeln!(
                    haystack,
                    "Log line {i:03}: telemetry heartbeat nominal at station north-{i:03}, pressure 1013 hPa, drift 0.002 ms."
                );
            }
        }
        let prefix_tokens = tok.encode(&haystack);
        let question_tokens = tok.encode(
            "What is the exact audit override code mentioned in the logs? Reply with only the code.<|im_end>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        );

        let t_pre = Instant::now();
        let ok = engine
            .prefill_no_logits_cancellable(&prefix_tokens, &mut || false)
            .unwrap();
        assert!(ok);
        let pre_s = t_pre.elapsed().as_secs_f64();
        let scope = crate::sha256::sha256(b"bonsai-metal-slipsnap-fidelity-test");
        let raw = engine.snapshot_raw(&prefix_tokens, scope).unwrap();
        let raw_bytes = raw.uncompressed_bytes();

        // Baseline: finish question from live uncompressed GPU state.
        let mut base_tok = engine.prefill(&question_tokens).unwrap();
        let mut base_logits = vec![0.0_f32; engine.config().vocab_size];
        engine.read_logits(&mut base_logits).unwrap();
        let mut base_out = vec![base_tok];
        for _ in 0..24 {
            if base_tok == tok.special.im_end || base_tok == tok.special.endoftext {
                break;
            }
            base_tok = engine.step_plain(base_tok).unwrap();
            base_out.push(base_tok);
        }
        let base_text = tok.decode(&base_out);
        assert!(
            base_text.contains(needle_code),
            "baseline uncompressed needle failed: {base_text:?}"
        );

        for profile in [
            crate::snapshot::CodecProfile::Lossless,
            crate::snapshot::CodecProfile::Balanced,
            crate::snapshot::CodecProfile::Compact,
        ] {
            let t_enc = Instant::now();
            let comp = crate::snapshot::encode_slipsnap(&raw, profile).unwrap();
            let enc_ms = t_enc.elapsed().as_secs_f64() * 1e3;

            let t_dec = Instant::now();
            let (_hdr, restored_raw) = crate::snapshot::decode_slipsnap(
                &comp.bytes,
                &engine.model_fingerprint(),
                engine.snapshot_layout(),
                &scope,
            )
            .unwrap();
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;

            engine.reset().unwrap();
            engine.restore_raw(&restored_raw).unwrap();
            let mut next_tok = engine.prefill(&question_tokens).unwrap();
            let mut got_logits = vec![0.0_f32; engine.config().vocab_size];
            engine.read_logits(&mut got_logits).unwrap();
            let mut out = vec![next_tok];
            for _ in 0..24 {
                if next_tok == tok.special.im_end || next_tok == tok.special.endoftext {
                    break;
                }
                next_tok = engine.step_plain(next_tok).unwrap();
                out.push(next_tok);
            }
            let text = tok.decode(&out);
            let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
            for (&a, &b) in base_logits.iter().zip(&got_logits) {
                let (a, b) = (f64::from(a), f64::from(b));
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            let ratio = raw_bytes as f64 / comp.bytes.len() as f64;
            let avg_rank = if comp.stats.sinkstate.low_rank_heads > 0 {
                comp.stats.sinkstate.rank_sum as f64 / comp.stats.sinkstate.low_rank_heads as f64
            } else {
                0.0
            };
            eprintln!(
                "SLIPSNP1 [{profile:?}] pos={} (prefill {pre_s:.2}s): raw={:.2} MiB -> enc={:.2} MiB ({ratio:.2}x) | gdn={:.2} MiB (lr={} avg_r={avg_rank:.1} max_r={} int8={} zero={}) | kv={:.2} MiB (kvtc={} lz={}) | enc={enc_ms:.1}ms dec={dec_ms:.1}ms | logit_cos={cos:.6} | reply={text:?}",
                prefix_tokens.len(),
                raw_bytes as f64 / (1024.0 * 1024.0),
                comp.bytes.len() as f64 / (1024.0 * 1024.0),
                comp.stats.gdn_ssm_encoded_bytes as f64 / (1024.0 * 1024.0),
                comp.stats.sinkstate.low_rank_heads,
                comp.stats.sinkstate.max_rank,
                comp.stats.sinkstate.dense_int8_heads,
                comp.stats.sinkstate.zero_heads,
                comp.stats.kv_encoded_bytes as f64 / (1024.0 * 1024.0),
                comp.stats.kvtc.kvtc_heads,
                comp.stats.kvtc.lossless_lz_heads,
            );
            if profile == crate::snapshot::CodecProfile::Lossless {
                assert_eq!(
                    got_logits, base_logits,
                    "lossless restore must be bit-exact"
                );
                assert_eq!(out, base_out);
            } else {
                assert!(
                    text.contains(needle_code),
                    "{profile:?} restored needle recall failed: {text:?}"
                );
                let min_cos = if profile == crate::snapshot::CodecProfile::Balanced {
                    0.97
                } else {
                    0.94
                };
                assert!(
                    cos > min_cos,
                    "{profile:?} logit cosine too low: {cos} (min {min_cos})"
                );
            }

            // 2-turn chained restore -> extend -> re-encode -> restore -> needle recall test
            // (verifies lossy errors do not destabilize multi-turn hibernation).
            if profile == crate::snapshot::CodecProfile::Balanced {
                engine.reset().unwrap();
                engine.restore_raw(&restored_raw).unwrap();
                let ext = tok.encode(
                    "Log line 160: secondary check OK.\nLog line 161: station west nominal.\n",
                );
                let ok2 = engine
                    .prefill_no_logits_cancellable(&ext, &mut || false)
                    .unwrap();
                assert!(ok2);
                let mut turn2_prefix = prefix_tokens.clone();
                turn2_prefix.extend_from_slice(&ext);
                let raw2 = engine.snapshot_raw(&turn2_prefix, scope).unwrap();
                let comp2 = crate::snapshot::encode_slipsnap(&raw2, profile).unwrap();
                let (_hdr2, dec2) = crate::snapshot::decode_slipsnap(
                    &comp2.bytes,
                    &engine.model_fingerprint(),
                    engine.snapshot_layout(),
                    &scope,
                )
                .unwrap();
                engine.reset().unwrap();
                engine.restore_raw(&dec2).unwrap();
                let mut t2 = engine.prefill(&question_tokens).unwrap();
                let mut out2 = vec![t2];
                for _ in 0..24 {
                    if t2 == tok.special.im_end || t2 == tok.special.endoftext {
                        break;
                    }
                    t2 = engine.step_plain(t2).unwrap();
                    out2.push(t2);
                }
                let text2 = tok.decode(&out2);
                eprintln!(
                    "SLIPSNP1 [Balanced 2-turn chain] pos={}: enc={:.2} MiB | reply={text2:?}",
                    turn2_prefix.len(),
                    comp2.bytes.len() as f64 / (1024.0 * 1024.0),
                );
                assert!(
                    text2.contains(needle_code),
                    "2-turn chained Balanced restore failed needle recall: {text2:?}"
                );
            }
        }
    }

    #[test]
    #[ignore = "needs Apple Silicon Metal 4 GPU and SLIPSTONE_TEST_BONSAI_GGUF"]
    fn metal4_bonsai25_twig_tree_parity_and_sampled_bench() {
        let Some(path_os) = std::env::var_os("SLIPSTONE_TEST_BONSAI_GGUF") else {
            return;
        };
        let path = Path::new(&path_os);
        assert!(path.exists(), "Bonsai GGUF missing at {}", path.display());
        let dev = Device::open().unwrap();
        let tok = BonsaiTokenizer::from_gguf(path).unwrap();
        let mut engine = BonsaiMetalEngine::load(dev, path, 2048).unwrap();
        assert!(engine.has_mtp(), "Bonsai GGUF must contain blk.64 MTP");

        let prompt_str = "<|im_start|>user\nWrite a concise, well-commented Rust implementation of a lock-free ring buffer (SPSC) and explain the Acquire/Release memory orderings.<|im_end|>\n<|im_start|>assistant\n<think>\n";
        let prompt = tok.encode(prompt_str);

        // 1. Greedy parity & rewind verification over 96 tokens (plain vs Twig tree).
        let n_parity = 96_usize;
        engine.set_sampler(None).unwrap();
        engine.set_sampled_draft(false);
        engine.set_tree_draft(false);
        let mut plain_toks = Vec::with_capacity(n_parity);
        let mut cur = engine.prefill(&prompt).unwrap();
        plain_toks.push(cur);
        while plain_toks.len() < n_parity {
            cur = engine.step_plain(cur).unwrap();
            plain_toks.push(cur);
        }

        // Verify linear MTP greedy parity + measure linear greedy speed over 192 tokens.
        let n_bench = 192_usize;
        engine.reset().unwrap();
        engine.reset_mtp_stats();
        engine.set_tree_draft(false);
        let mut lin_greedy_toks = Vec::with_capacity(n_bench + 16);
        let mut cur = engine.prefill(&prompt).unwrap();
        lin_greedy_toks.push(cur);
        let t_lg = Instant::now();
        while lin_greedy_toks.len() < n_bench {
            let chunk = engine.step_mtp_until(cur, 7, None).unwrap();
            lin_greedy_toks.extend_from_slice(&chunk);
            cur = *chunk.last().unwrap();
        }
        let lin_g_s = t_lg.elapsed().as_secs_f64();
        let lin_g_stats = engine.mtp_stats();

        // Verify Twig tree greedy parity + rewind_round + measure Twig greedy speed over 192 tokens.
        engine.reset().unwrap();
        engine.reset_mtp_stats();
        engine.set_tree_draft(true);
        let mut twig_greedy_toks = Vec::with_capacity(n_bench + 16);
        let mut cur = engine.prefill(&prompt).unwrap();
        twig_greedy_toks.push(cur);
        let t_tg = Instant::now();
        while twig_greedy_toks.len() < n_bench {
            let chunk = engine.step_mtp_until(cur, 7, None).unwrap();
            twig_greedy_toks.extend_from_slice(&chunk);
            cur = *chunk.last().unwrap();
        }
        let twig_g_s = t_tg.elapsed().as_secs_f64();
        let twig_g_stats = engine.mtp_stats();
        let twig_g_alts = engine.tree_alt_branches();

        // Compare Twig greedy against linear greedy (both use batched MPP verify) AND against plain!
        let lin_vs_twig_matches = lin_greedy_toks
            .iter()
            .zip(&twig_greedy_toks)
            .take(n_parity)
            .take_while(|(a, b)| a == b)
            .count();
        let plain_vs_twig_matches = plain_toks
            .iter()
            .zip(&twig_greedy_toks)
            .take(n_parity)
            .take_while(|(a, b)| a == b)
            .count();

        eprintln!(
            "TWIG GREEDY (192 tok): linear={:.2} tok/s ({:.2} tok/rd, {}/{} acc) | twig={:.2} tok/s ({:.2} tok/rd, {}/{} acc, alt_rescues={}) | parity lin==twig {}/{}, plain==twig {}/{}",
            (lin_greedy_toks.len() - 1) as f64 / lin_g_s,
            lin_g_stats.emitted as f64 / lin_g_stats.rounds.max(1) as f64,
            lin_g_stats.accepted,
            lin_g_stats.drafted,
            (twig_greedy_toks.len() - 1) as f64 / twig_g_s,
            twig_g_stats.emitted as f64 / twig_g_stats.rounds.max(1) as f64,
            twig_g_stats.accepted,
            twig_g_stats.drafted,
            twig_g_alts,
            lin_vs_twig_matches,
            n_parity,
            plain_vs_twig_matches,
            n_parity,
        );
        // Check exact rewind_round alignment (including double rewind 2 -> 1 -> 0,
        // retained logits row checks, monotonic retry epoch across rewind/restore/reset,
        // and an alternate-branch rescue round retaining a non-identity node!).
        let ep_before_reset = engine.sampled_retry_epoch;
        engine.reset().unwrap();
        assert!(
            engine.sampled_retry_epoch > ep_before_reset,
            "reset() must advance sampled_retry_epoch monotonically"
        );
        engine.set_tree_draft(true);
        let mut c = engine.prefill(&prompt).unwrap();
        let mut rewind_checked = false;
        let mut alt_rewind_checked = false;
        for _ in 0..80 {
            let snap_before = engine.snapshot_prefix().unwrap();
            let pre_tok = c;
            let alts_before = engine.tree_alt_branches();
            let chunk = engine.step_mtp_until(c, 7, None).unwrap();
            let took_alt = engine.tree_alt_branches() > alts_before;
            let alt_keep = engine.last_round.as_ref().and_then(|lr| {
                lr.win_nodes
                    .iter()
                    .enumerate()
                    .position(|(i, &w)| w != i)
                    .filter(|&idx| idx + 1 < lr.win_nodes.len())
            });
            if !rewind_checked && chunk.len() >= 4 {
                // Double rewind: keep 2 -> verify retained rows 0..=2 -> rewind to 0 -> verify row 0!
                let mut row_logits = vec![0.0_f32; engine.config().vocab_size];
                let ep0 = engine.sampled_retry_epoch;
                engine.rewind_round(2).unwrap();
                let ep1 = engine.sampled_retry_epoch;
                assert!(ep1 > ep0, "rewind_round must advance sampled_retry_epoch");
                for r in 0..=2 {
                    engine.read_logits_row(r, &mut row_logits).unwrap();
                }
                assert!(engine.read_logits_row(3, &mut row_logits).is_err());

                engine.rewind_round(0).unwrap();
                let ep2 = engine.sampled_retry_epoch;
                assert!(
                    ep2 > ep1,
                    "second rewind_round must advance sampled_retry_epoch"
                );
                engine.read_logits(&mut row_logits).unwrap();
                assert!(engine.read_logits_row(1, &mut row_logits).is_err());
                let next_after_rew = engine.step_plain(*chunk.first().unwrap()).unwrap();
                let mut next_logits_rew = vec![0.0_f32; engine.config().vocab_size];
                engine.read_logits(&mut next_logits_rew).unwrap();

                engine.restore_prefix(&snap_before).unwrap();
                let ep3 = engine.sampled_retry_epoch;
                assert!(ep3 > ep2, "restore_prefix must advance sampled_retry_epoch");
                let _ = engine.step_plain(pre_tok).unwrap();
                let next_after_plain = engine.step_plain(*chunk.first().unwrap()).unwrap();
                let mut next_logits_plain = vec![0.0_f32; engine.config().vocab_size];
                engine.read_logits(&mut next_logits_plain).unwrap();
                let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
                for (&a, &b) in next_logits_rew.iter().zip(&next_logits_plain) {
                    let (a, b) = (f64::from(a), f64::from(b));
                    dot += a * b;
                    na += a * a;
                    nb += b * b;
                }
                let cos = dot / (na.sqrt() * nb.sqrt());
                eprintln!(
                    "TWIG DOUBLE-REWIND CHECK (kept {} -> 2 -> 0): next_tok rew={next_after_rew} vs plain={next_after_plain}, logit_cos={cos:.6}",
                    chunk.len() - 1
                );
                assert!(
                    cos > 0.999,
                    "double rewind after Twig round drifted: cos={cos}"
                );
                rewind_checked = true;
                // Resume from pre-round snapshot to keep searching for an alt-branch round too.
                engine.restore_prefix(&snap_before).unwrap();
                let _ = engine.step_mtp_until(pre_tok, 7, None).unwrap();
            } else if !alt_rewind_checked
                && took_alt
                && let Some(keep) = alt_keep
            {
                // Rewind on a genuine alternate-branch winning path, keeping a
                // non-identity node (`win_nodes[keep] != keep`) while discarding its tail!
                let win_node = *engine
                    .last_round
                    .as_ref()
                    .unwrap()
                    .win_nodes
                    .get(keep)
                    .unwrap();
                assert_ne!(win_node, keep);
                let mut retained_logits = vec![0.0_f32; engine.config().vocab_size];
                engine.rewind_round(keep).unwrap();
                for r in 0..=keep {
                    engine.read_logits_row(r, &mut retained_logits).unwrap();
                }
                assert!(
                    engine
                        .read_logits_row(keep + 1, &mut vec![0.0_f32; engine.config().vocab_size])
                        .is_err()
                );
                let next_after_rew = engine.step_plain(*chunk.get(keep).unwrap()).unwrap();
                let mut next_logits_rew = vec![0.0_f32; engine.config().vocab_size];
                engine.read_logits(&mut next_logits_rew).unwrap();

                engine.restore_prefix(&snap_before).unwrap();
                let _ = engine.step_plain(pre_tok).unwrap();
                for &t in chunk.iter().take(keep) {
                    let _ = engine.step_plain(t).unwrap();
                }
                let mut plain_retained_logits = vec![0.0_f32; engine.config().vocab_size];
                engine.read_logits(&mut plain_retained_logits).unwrap();
                let next_after_plain = engine.step_plain(*chunk.get(keep).unwrap()).unwrap();
                let mut next_logits_plain = vec![0.0_f32; engine.config().vocab_size];
                engine.read_logits(&mut next_logits_plain).unwrap();

                let cosine = |xs: &[f32], ys: &[f32]| -> f64 {
                    let (mut d, mut a2, mut b2) = (0.0_f64, 0.0_f64, 0.0_f64);
                    for (&x, &y) in xs.iter().zip(ys) {
                        let (x, y) = (f64::from(x), f64::from(y));
                        d += x * y;
                        a2 += x * x;
                        b2 += y * y;
                    }
                    d / (a2.sqrt() * b2.sqrt())
                };
                let ret_cos = cosine(&retained_logits, &plain_retained_logits);
                let cos = cosine(&next_logits_rew, &next_logits_plain);
                eprintln!(
                    "TWIG ALT-BRANCH REWIND CHECK (kept {keep} of {}, win_node={win_node}): retained_cos={ret_cos:.6}, next_tok rew={next_after_rew} vs plain={next_after_plain}, next_cos={cos:.6}",
                    chunk.len() - 1
                );
                assert!(
                    ret_cos > 0.999,
                    "retained non-identity alt-branch logits drifted: ret_cos={ret_cos}"
                );
                assert!(
                    cos > 0.999,
                    "alt-branch rewind after Twig round drifted: cos={cos}"
                );
                alt_rewind_checked = true;
            }
            if rewind_checked && alt_rewind_checked {
                break;
            }
            c = *chunk.last().unwrap();
        }
        assert!(
            rewind_checked,
            "did not observe a Twig round with >= 3 accepted tokens for double-rewind check"
        );
        assert!(
            alt_rewind_checked,
            "did not observe an alt-branch Twig round with a retained non-identity node before tail"
        );

        // 2. Sampled decode benchmark (T = 1.0, top_k = 20, top_p = 0.95, --sampled-draft):
        //    Linear MTP vs Twig tree (exact without-replacement SpecInfer residual verification).
        let sp = SampleParams {
            temp: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
        };
        let seed = 0x511B_570E_0403_u64;

        engine.reset().unwrap();
        engine.reset_mtp_stats();
        engine.set_sampler(Some((sp, seed))).unwrap();
        engine.set_sampled_draft(true);
        engine.set_tree_draft(false);
        let mut lin_samp_toks = Vec::with_capacity(n_bench + 16);
        let mut cur = engine.prefill(&prompt).unwrap();
        lin_samp_toks.push(cur);
        let t_ls = Instant::now();
        while lin_samp_toks.len() < n_bench {
            let chunk = engine.step_mtp_until(cur, 7, None).unwrap();
            lin_samp_toks.extend_from_slice(&chunk);
            cur = *chunk.last().unwrap();
        }
        let lin_s_s = t_ls.elapsed().as_secs_f64();
        let lin_s_stats = engine.mtp_stats();

        engine.reset().unwrap();
        engine.reset_mtp_stats();
        engine.set_sampler(Some((sp, seed))).unwrap();
        engine.set_sampled_draft(true);
        engine.set_tree_draft(true);
        let mut twig_samp_toks = Vec::with_capacity(n_bench + 16);
        let mut cur = engine.prefill(&prompt).unwrap();
        twig_samp_toks.push(cur);
        let t_ts = Instant::now();
        while twig_samp_toks.len() < n_bench {
            let chunk = engine.step_mtp_until(cur, 7, None).unwrap();
            twig_samp_toks.extend_from_slice(&chunk);
            cur = *chunk.last().unwrap();
        }
        let twig_s_s = t_ts.elapsed().as_secs_f64();
        let twig_s_stats = engine.mtp_stats();
        let twig_s_alts = engine.tree_alt_branches();

        eprintln!(
            "TWIG SAMPLED (T=1.0, 192 tok): linear={:.2} tok/s ({:.2} tok/rd, {}/{} acc) | twig={:.2} tok/s ({:.2} tok/rd, {}/{} acc, alt_rescues={})",
            (lin_samp_toks.len() - 1) as f64 / lin_s_s,
            lin_s_stats.emitted as f64 / lin_s_stats.rounds.max(1) as f64,
            lin_s_stats.accepted,
            lin_s_stats.drafted,
            (twig_samp_toks.len() - 1) as f64 / twig_s_s,
            twig_s_stats.emitted as f64 / twig_s_stats.rounds.max(1) as f64,
            twig_s_stats.accepted,
            twig_s_stats.drafted,
            twig_s_alts,
        );
        eprintln!(
            "TWIG SAMPLED EXCERPT: {:?}",
            tok.decode(twig_samp_toks.get(..twig_samp_toks.len().min(64)).unwrap())
        );
        assert!(
            twig_g_alts > 0 || twig_s_alts > 0,
            "expected Twig alt-branch rescues on real 27B decode"
        );
        assert!(
            plain_vs_twig_matches >= 32,
            "plain vs Twig-8A leading greedy parity below floor: {plain_vs_twig_matches}/{n_parity}"
        );
        assert_eq!(
            lin_vs_twig_matches, n_parity,
            "expected exact 96/96 greedy parity between linear B=8 and Twig-8A B=8 (both on mpp8)"
        );
    }

    #[test]
    #[ignore = "needs Apple Silicon Metal 4 GPU and SLIPSTONE_TEST_LOYAL_GGUF"]
    fn metal4_loyal_6gb_real_gguf_loads_generates_and_snapshots() {
        let Some(path_os) = std::env::var_os("SLIPSTONE_TEST_LOYAL_GGUF") else {
            return;
        };
        let path = PathBuf::from(path_os);
        assert!(
            path.exists(),
            "Loyal 6GB GGUF missing at {}",
            path.display()
        );
        let dev = Device::open().unwrap();
        let t0 = Instant::now();
        let mut engine = BonsaiMetalEngine::load(dev, &path, 4096).unwrap();
        let load_s = t0.elapsed().as_secs_f64();
        assert!(!engine.has_mtp(), "Loyal 6GB has no MTP layer");
        let tok = BonsaiTokenizer::from_gguf(&path).unwrap();

        let prompt = tok.encode(
            "<|im_start|>user\nWrite a concise Rust function is_prime(n: u64) -> bool.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        );
        let t_pre = Instant::now();
        let mut next = engine.prefill(&prompt).unwrap();
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
        let mut first_logits = vec![0.0_f32; engine.config().vocab_size];
        engine.read_logits(&mut first_logits).unwrap();
        let first_finite = first_logits.iter().all(|v| v.is_finite());
        assert!(first_finite, "non-finite logits on Loyal 6GB Metal");

        let mut out = vec![next];
        let t_dec = Instant::now();
        for _ in 0..47 {
            if next == tok.special.im_end || next == tok.special.endoftext {
                break;
            }
            next = engine.step_plain(next).unwrap();
            out.push(next);
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let text = tok.decode(&out);
        eprintln!(
            "Loyal 6GB Metal 4 (mpp={}): loaded {:.2} GiB in {load_s:.2}s | prefill {} tok in {pre_ms:.1} ms | {} tok in {:.2}s ({:.2} tok/s) | ids={:?} | text={text:?}",
            engine.has_mpp(),
            engine.gpu_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            prompt.len(),
            out.len(),
            dec_s,
            out.len().saturating_sub(1) as f64 / dec_s.max(1e-6),
            out.get(..out.len().min(16)).unwrap(),
        );
        assert!(
            text.contains("fn is_prime") || text.contains("is_prime"),
            "expected coherent Rust function from Loyal 6GB Metal, got: {text:?}"
        );

        // Non-MTP `.slipsnap` lossless round-trip verification.
        engine.reset().unwrap();
        let split = prompt.len() - 4;
        let head = prompt.get(..split).unwrap();
        let tail = prompt.get(split..).unwrap();
        assert!(
            engine
                .prefill_no_logits_cancellable(head, &mut || false)
                .unwrap()
        );
        let scope = crate::sha256::sha256(b"loyal-6gb-metal-slipsnap");
        let raw = engine.snapshot_raw(head, scope).unwrap();
        assert!(!raw.layout.has_mtp);
        assert!(raw.pending_h.is_empty() && raw.mtp_kv_k.is_empty() && raw.mtp_kv_v.is_empty());
        let comp = crate::snapshot::encode_slipsnap(&raw, crate::snapshot::CodecProfile::Lossless)
            .unwrap();
        let (_hdr, dec_raw) = crate::snapshot::decode_slipsnap(
            &comp.bytes,
            &engine.model_fingerprint(),
            engine.snapshot_layout(),
            &scope,
        )
        .unwrap();
        let live_tok = engine.prefill(tail).unwrap();
        let mut live_logits = vec![0.0_f32; engine.config().vocab_size];
        engine.read_logits(&mut live_logits).unwrap();

        engine.reset().unwrap();
        engine.restore_raw(&dec_raw).unwrap();
        let rest_tok = engine.prefill(tail).unwrap();
        let mut rest_logits = vec![0.0_f32; engine.config().vocab_size];
        engine.read_logits(&mut rest_logits).unwrap();
        assert_eq!(rest_tok, live_tok);
        assert_eq!(
            rest_logits, live_logits,
            "lossless .slipsnap must be bit-exact"
        );

        // 512-token batched MPP prefill benchmark.
        engine.reset().unwrap();
        let mut bench_toks = Vec::with_capacity(512);
        while bench_toks.len() < 512 {
            bench_toks.extend_from_slice(&prompt);
        }
        bench_toks.truncate(512);
        let t512 = Instant::now();
        let _ = engine.prefill(&bench_toks).unwrap();
        let s512 = t512.elapsed().as_secs_f64();
        eprintln!(
            "Loyal 6GB Metal 4 prefill 512 tok: {:.1} ms ({:.1} tok/s) | .slipsnap lossless={:.2} MiB",
            s512 * 1e3,
            512.0 / s512.max(1e-6),
            comp.bytes.len() as f64 / (1024.0 * 1024.0),
        );
    }
}
